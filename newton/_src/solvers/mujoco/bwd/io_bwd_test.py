# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for backward workspace allocation and reuse."""

import dataclasses
import weakref

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data
from mujoco_warp._src import smooth, warp_util

from .. import diff
from . import io_bwd, mjw
from .types_bwd import BackwardContext, BackwardFields, ModelInfo, SavedFwdKinematics, SavedIntegration, SavedStep


def _step_contexts(tape: wp.Tape) -> list[BackwardContext]:
    """Return step workspaces in forward order, skipping other tape entries."""
    steps = [step for _, step in diff.recorded_states(tape) if isinstance(step, SavedStep)]
    return [step.context for step in reversed(steps)]


class ContextTest(parameterized.TestCase):
    @parameterized.parameters(ModelInfo, BackwardContext, SavedIntegration, SavedStep, SavedFwdKinematics)
    def test_docstring_order(self, mjw_class):
        """Tests that docstring attribute order matches class attribute order."""
        attributes = mjw_class.__doc__.split("Attributes:")[1].splitlines()
        names = [line.strip().split(":")[0] for line in attributes if ":" in line]
        self.assertListEqual(names, [field.name for field in dataclasses.fields(mjw_class)])

    @parameterized.parameters(1, 2)
    def test_saved_step_arrays(self, nworld):
        """The backward view shares the input and output arrays without copying."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .2">
            <joint name="s" type="slide"/>
            <geom size=".05" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="s" dyntype="filterexact" dynprm=".1"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        d.qvel.assign(np.array([[0.1], [-0.2]], dtype=np.float32)[:nworld])
        d.ctrl.assign(np.array([[0.3], [-0.4]], dtype=np.float32)[:nworld])
        out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        _, step = next(diff.recorded_states(tape))

        inputs = ("time", "qpos", "qvel", "act", "ctrl")
        for name in diff._FIELDS[mjw.Data]:
            src, dst = diff.get(d, name), diff.get(out, name)
            self.assertIs(diff.get(step.d_in, name), src, name)
            self.assertIs(diff.get(step.d_out, name), dst, name)
            self.assertIs(diff.get(step.d_bwd, name), src if name in inputs else dst, name)

    @parameterized.parameters(0, 1)
    def test_replay_lifetime(self, reset):
        """Replaying into shared buffers updates each live recording of those bindings."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".05" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="slide" damping="4 2 0"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nconmax=0, njmax=0)
        tapes = (wp.Tape(), wp.Tape())
        for tape in tapes:
            with tape:
                mjw.step(m, d, out)
        records = [weakref.ref(state) for tape in tapes for _, state in diff.recorded_states(tape)]
        matrices = [record().integration.Q for record in records]
        other = dataclasses.replace(d, qvel=wp.full_like(d.qvel, 2.0))
        mjw.step(m, other, out)
        # Sharing qacc alone does not identify a recorded output.
        mjw.euler(m, dataclasses.replace(out, qvel=wp.clone(out.qvel)))
        for record, matrix in zip(records, matrices, strict=True):
            self.assertIs(record().integration.Q, matrix)

        mjw.euler(m=m, d=out)
        for record, matrix in zip(records, matrices, strict=True):
            self.assertIsNot(record().integration.Q, matrix)

        d.qvel.fill_(3.0)
        mjw.step(m, d, out)
        for tape in tapes:
            # v' = v (1 + 2 h |v|) / (1 + h (4 + 4 |v|))
            tape.zero()
            tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
            np.testing.assert_allclose(d.qvel.grad.numpy(), 35.0 / 54.0, atol=1e-6)
        tapes[reset].reset()
        self.assertIsNone(records[reset]())
        d.qvel.zero_()
        mjw.step(m, d, out)
        remaining = tapes[1 - reset]
        remaining.zero()
        remaining.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0 / 1.2, atol=1e-6)
        remaining.reset()
        self.assertIsNone(records[1 - reset]())

    @parameterized.parameters("body_mass", "body_inertia", "body_ipos", "body_iquat")
    def test_model_info(self, parameter):
        """Tapes share topology, while the requested derivatives determine their scratch."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="slider" type="slide"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slider"/>
        </actuator>
      </mujoco>
      """,
            nworld=2,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=d.nworld, nconmax=0, njmax=0)
        m.dof_armature.requires_grad = True
        m.dof_damping.requires_grad = True
        with wp.Tape() as first:
            mjw.step(m, d, out)
        first.backward()
        field = vars(m)[parameter]
        field.requires_grad = True
        with self.assertRaisesRegex(RuntimeError, "before recording"):
            first.backward()
        with wp.Tape() as second:
            mjw.step(m, d, out)
        second.backward()
        (a,) = _step_contexts(first)
        (b,) = _step_contexts(second)
        self.assertIs(a.model_info, b.model_info)
        self.assertIsNotNone(a.model_info.actuator)
        self.assertNotEqual(a.lam.ptr, b.lam.ptr)
        self.assertEqual(a.adj_cdof is None, d.qpos.device.is_cuda)
        self.assertEqual(b.adj_cdof is None, d.qpos.device.is_cuda)
        self.assertIsNone(a.adj_cinert)
        self.assertIsNone(a.adj_cfrc_body)
        self.assertEqual(b.adj_cinert.shape, d.cinert.shape)
        self.assertEqual(b.adj_cfrc_body.shape, d.cfrc_int.shape)

        field.requires_grad = False
        with wp.Tape() as third:
            mjw.step(m, d, out)
        third.backward()
        (c,) = _step_contexts(third)
        self.assertIs(c.model_info, a.model_info)
        self.assertEqual(c.adj_cdof is None, d.qpos.device.is_cuda)
        self.assertIsNone(c.adj_cinert)
        self.assertIsNone(c.adj_cfrc_body)

    @parameterized.parameters(1, 2)
    def test_retained_geometry_replay(self, nworld):
        """Replay preserves static geom poses that ordinary kinematics deliberately skips."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 .1" pos=".2 -.1 .03" euler="13 -7 23"/>
          <body pos="1 .2 .4" euler="11 19 -17">
            <geom type="box" size=".1 .2 .3"/>
          </body>
          <body pos="0 0 1">
            <freejoint/>
            <geom size=".15"/>
          </body>
          <body mocap="true" pos="-1 0 .2" euler="2 7 11">
            <geom type="box" size=".1 .2 .3"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        qpos = d.qpos.numpy().copy()
        if nworld == 2:
            position = qpos[1].astype(float)
            mujoco.mj_integratePos(mjm, position, np.linspace(-0.3, 0.4, m.nv), 0.1)
            qpos[1] = position
        d.qpos.assign(qpos)
        smooth.kinematics(m, d)
        original_pos, original_quat = d.geom_xpos.numpy().copy(), d.geom_xquat.numpy().copy()
        d.qpos.requires_grad = True
        grad = d.qpos.grad
        grad.fill_(0.25)

        def allocate():
            bc = io_bwd.create_context(m, d)
            io_bwd.reset(m, bc)
            io_bwd.replay_kinematics(m, d, d, bc)
            return bc

        bc = allocate()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                bc = allocate()
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(bc.adj_qvel.numpy(), 0.0)
        # A previous use of these buffers may have had different static poses.
        for pose in (bc.xpos, bc.xquat, bc.geom_xpos, bc.geom_xquat):
            pose.fill_(wp.inf)
        replay = io_bwd.replay_kinematics(m, d, io_bwd.solver_data(d, bc), bc)
        self.assertIs(replay.M, d.M)
        self.assertIs(replay.efc.J, d.efc.J)
        self.assertIsNot(replay.efc.force, d.efc.force)
        self.assertIsNot(replay.efc.state, d.efc.state)
        bc.qpos.fill_(wp.inf)
        self.assertIs(d.qpos.grad, grad)
        np.testing.assert_array_equal(d.qpos.numpy(), qpos)
        np.testing.assert_array_equal(grad.numpy(), 0.25)
        positions, rotations = replay.geom_xpos.numpy(), replay.geom_xquat.numpy()
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:] = qpos[world]
            mujoco.mj_kinematics(mjm, native)
            np.testing.assert_allclose(positions[world], native.geom_xpos, rtol=1e-5, atol=1e-5)
            for geomid in range(m.ngeom):
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, rotations[world, geomid].astype(float))
                np.testing.assert_allclose(rotation, native.geom_xmat[geomid], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(d.geom_xpos.numpy(), original_pos)
        np.testing.assert_array_equal(d.geom_xquat.numpy(), original_quat)
        if nworld == 2:
            self.assertFalse(np.allclose(*positions))

    def _slider(self, nworld, integrator="Euler"):
        """Creates a slider with analytical rollout derivatives and heterogeneous worlds."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".1" gravity="0 0 0" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
            <site pos=".1 .2 .3"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        d.qvel.assign(np.array([[0.2], [-0.3]], np.float32)[:nworld])
        d.ctrl.assign(np.array([[0.4], [-0.6]], np.float32)[:nworld])
        return mjm, m, d

    @parameterized.parameters(1, 2)
    def test_control_callback_with_shared_buffer(self, nworld):
        """A control callback must not write through the output into the input."""
        mjm, m, d = self._slider(nworld)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        held = dataclasses.replace(out, ctrl=d.ctrl)
        ctrl = d.ctrl.numpy().copy()

        def control(_, data):
            data.ctrl.fill_(0.875)

        # A shared read-only control is valid until the callback is enabled.
        mjw.step(m, d, held)
        np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)
        m.callback.control = control
        out.qvel.fill_(wp.inf)
        out.time.fill_(-1.0)
        with self.assertRaisesRegex(ValueError, "distinct ctrl"):
            mjw.step(m, d, held)
        np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)
        np.testing.assert_array_equal(out.time.numpy(), -1.0)
        np.testing.assert_array_equal(out.qvel.numpy(), np.inf)

        # Independent storage allows the control callback to update just the output.
        out.ctrl.fill_(wp.inf)
        mjw.step(m, d, out)
        np.testing.assert_array_equal(out.ctrl.numpy(), 0.875)
        np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)

        m.opt.disableflags |= mjw.DisableBit.ACTUATION
        mjw.step(m, d, held)
        np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)
        velocity = held.qvel.numpy()
        np.testing.assert_array_equal(velocity, d.qvel.numpy())
        if nworld == 2:
            self.assertFalse(np.allclose(*velocity))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), capture_forward=(False, True))
    def test_shared_rollout(self, nworld, integrator, capture_forward):
        """Reuse scratch across steps, repeated reverses and both CUDA graph layouts."""
        mjm, m, d = self._slider(nworld, integrator)
        mjw.step(m, d)
        inputs = [a.numpy().copy() for a in (d.qpos, d.qvel, d.ctrl)]
        mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
        for state in (mid, out):
            state.qpos.fill_(wp.inf)
            state.qvel.fill_(wp.inf)
        scale = np.array([1.0, -0.7], np.float32)[:nworld]
        seed = wp.array(scale[:, None, None] * np.array([1.0, 0.0, 0.0], np.float32), dtype=wp.vec3)

        def record():
            with wp.Tape() as tape:
                if capture_forward:
                    mjw.fwd_kinematics(m, d)
                    _, fk = next(diff.recorded_states(tape))
                    self.assertFalse(hasattr(fk, "context"))
                mjw.step(m, d, mid)
                mjw.step(m, mid, out)
                mjw.fwd_kinematics(m, out)
            first, second = _step_contexts(tape)
            self.assertIs(first, second)
            return tape, first

        def reverse(tape):
            tape.zero()
            tape.backward(grads={out.site_xpos: seed})

        tape, bc = record()
        reverse(tape)
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                if capture_forward:
                    tape, bc = record()
                reverse(tape)
            wp.capture_launch(capture.graph)
        self.assertIsNone(bc.solver_ctx)
        for _ in range(2):
            for a in (bc.adj_qpos, bc.adj_qvel, bc.res_qpos, bc.res_qvel, d.qvel.grad):
                a.fill_(wp.inf)
            if d.qpos.device.is_cuda:
                wp.capture_launch(capture.graph)
            else:
                reverse(tape)
            for a, factor in ((d.qpos, 1.0), (d.qvel, 0.2), (d.ctrl, 0.015)):
                np.testing.assert_allclose(a.grad.numpy()[:, 0], factor * scale, rtol=1e-5, atol=1e-5)
        for a, value in zip((d.qpos, d.qvel, d.ctrl), inputs, strict=True):
            np.testing.assert_array_equal(a.numpy(), value)
        for w in range(nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:], native.qvel[:], native.ctrl[:] = [value[w] for value in inputs]
            mujoco.mj_step(mjm, native, 2)
            mujoco.mj_kinematics(mjm, native)
            np.testing.assert_allclose(out.site_xpos.numpy()[w], native.site_xpos, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qpos.numpy()))

    def test_interleaved_contexts(self):
        """Share scratch only when both model and batch layout agree."""
        mjm, m, d = self._slider(1)
        other = dataclasses.replace(m)
        mid, single, out = [mjw.make_data(mjm, nconmax=0, njmax=0) for _ in range(3)]
        batch, dst = [mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0) for _ in range(2)]
        batch.qvel.assign(np.array([[0.2], [-0.4]], np.float32))
        with wp.Tape() as tape:
            mjw.step(m, d, mid)
            mjw.step(other, d, single)
            mjw.step(m, batch, dst)
            mjw.step(m=m, d=mid, d_out=out)
        first, second, third, last = _step_contexts(tape)
        self.assertIs(first, last)
        self.assertIsNot(first, second)
        self.assertIsNot(first, third)
        seed = wp.array([[3.0], [-4.0]], dtype=float)
        tape.backward(
            grads={out.qvel: wp.ones_like(out.qvel), single.qvel: wp.full_like(single.qvel, 2.0), dst.qvel: seed}
        )
        np.testing.assert_allclose(d.qvel.grad.numpy(), 3.0, atol=1e-6)
        np.testing.assert_allclose(d.ctrl.grad.numpy(), 0.2, atol=1e-6)
        np.testing.assert_allclose(batch.qvel.grad.numpy(), [[3.0], [-4.0]], atol=1e-6)

    @parameterized.parameters(False, True)
    def test_compact_buffers(self, retain_mass):
        """Share workspaces across nonadjacent steps with optional per-step mass matrices."""
        mjm, m, d = self._slider(1)
        a, b, c = [mjw.make_data(mjm, nconmax=0, njmax=0) for _ in range(3)]
        fields = BackwardFields.STEP_SAVED + (("M",) if retain_mass else ())
        compact = dataclasses.replace(a, **{name: getattr(c, name) for name in fields})
        with wp.Tape() as tape:
            mjw.step(m, d, a)
            mjw.step(m, a, b)
            for invalid in (
                dataclasses.replace(c, M=a.M),
                dataclasses.replace(c, qfrc_smooth=a.qfrc_smooth, qfrc_applied=a.qfrc_applied),
                dataclasses.replace(c, qfrc_smooth=a.qvel),
                dataclasses.replace(c, qfrc_smooth=a.qfrc_smooth, xfrc_applied=a.xfrc_applied),
                dataclasses.replace(compact, qacc=a.qacc),
                dataclasses.replace(compact, actuator_force=a.actuator_force),
                dataclasses.replace(compact, qvel=a.qpos),
            ):
                with self.assertRaisesRegex(ValueError, "earlier states"):
                    mjw.step(m, b, invalid)
            with self.assertRaisesRegex(ValueError, "distinct"):
                mjw.step(m, a, compact)
            self.assertIsNone(c.qpos.grad)
            self.assertFalse(any(s.shared_fields for _, s in diff.recorded_states(tape)))
            mjw.step(m, b, compact)
        first, second, third = reversed([s for _, s in diff.recorded_states(tape)])
        self.assertIs(first.context, second.context)
        self.assertIs(first.context, third.context)
        self.assertIn("cvel", first.shared_fields)
        self.assertEqual("M" in first.shared_fields, not retain_mass)
        self.assertFalse(second.shared_fields)
        self.assertEqual(third.shared_fields, first.shared_fields)

    @parameterized.parameters(1, 2)
    def test_workspace(self, nworld):
        """Only a tape's recorded callbacks keep its scratch alive."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
            batch_sizes={"body_mass": nworld},
        )
        m.body_mass.requires_grad = True
        m.dof_solref.requires_grad = True
        a, b = [mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16) for _ in range(2)]
        with wp.Tape() as tape:
            mjw.step(m, d, a)
            (bc,) = _step_contexts(tape)
            self.assertIsInstance(bc, BackwardContext)
            self.assertIsNone(bc.adj_qpos)
            self.assertIsNone(bc.lam)
            mjw.fwd_kinematics(m, a)
            mjw.step(m, a, b)
            self.assertIs(_step_contexts(tape)[-1], bc)

        tape.backward(grads={b.qvel: wp.ones_like(b.qvel, requires_grad=False)})
        position, lam = bc.adj_qpos, bc.lam
        tape.zero()
        tape.backward(grads={b.qpos: wp.ones_like(b.qpos, requires_grad=False)})
        self.assertIs(bc.adj_qpos, position)
        self.assertIs(bc.lam, lam)
        self.assertEqual(bc.adj_cinert.shape, (nworld, m.nbody))
        self.assertEqual(set(vars(bc)), {f.name for f in dataclasses.fields(bc)})
        sizes = {**vars(m), **vars(d), "qld_total": d.qLD.shape[1]}
        for f in dataclasses.fields(bc):
            value = vars(bc)[f.name]
            if isinstance(value, wp.array):
                self.assertTrue(warp_util.is_array_spec(f.type), f.name)
                shape = tuple(
                    actual if dim == "*" else sizes[dim] for actual, dim in zip(value.shape, f.type.shape, strict=True)
                )
                self.assertEqual(value.shape, shape, f.name)
                self.assertEqual(value.dtype, f.type.dtype, f.name)
                self.assertFalse(value.requires_grad, f.name)

        other = io_bwd._get_context(m, d, bc.model_info, ())
        self.assertEqual(other.layout, bc.layout)
        io_bwd.prepare(m, d, other)
        self.assertIsNot(bc, other)
        self.assertNotEqual(bc.lam.ptr, other.lam.ptr)
        ref = weakref.ref(bc)
        del bc
        self.assertIsNotNone(ref())
        tape.reset()
        self.assertIsNone(ref())


if __name__ == "__main__":
    wp.init()
    absltest.main()
