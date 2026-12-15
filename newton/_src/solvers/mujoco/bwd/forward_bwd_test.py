# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for step and forward kinematics adjoints."""

import dataclasses
import inspect
from itertools import pairwise

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data
from mujoco_warp._src import forward, smooth
from mujoco_warp._src.types import OverflowType

from .. import diff
from . import forward_bwd, mjw
from .types_bwd import BackwardFields


def _arrays(obj):
    for name, a in vars(obj).items():
        if isinstance(a, wp.array) and a.size:
            yield name, a
        elif dataclasses.is_dataclass(a):
            for child, x in _arrays(a):
                yield f"{name}.{child}", x


@wp.kernel(enable_backward=True)
def _site_loss(
    # In:
    sites: wp.array2d[wp.vec3],
    # Out:
    loss_out: wp.array[float],
):
    w = wp.tid()
    x = sites[w, 0][0]
    loss_out[w] = x * x


@wp.struct
class _Sites:
    xpos: wp.array2d[wp.vec3]


@wp.struct
class _Observation:
    sites: _Sites
    scale: float


@wp.kernel(enable_backward=True)
def _observation_loss(
    # In:
    observation: _Observation,
    # Out:
    loss_out: wp.array[float],
):
    w = wp.tid()
    x = observation.sites.xpos[w, 0][0]
    loss_out[w] = observation.scale * x * x


@wp.kernel(enable_backward=True)
def _set_command(
    # In:
    command: wp.array2d[float],
    # Data out:
    ctrl_out: wp.array2d[float],
):
    w = wp.tid()
    ctrl_out[w, 0] = command[w, 0]


@wp.kernel(enable_backward=True)
def _loss(
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    site_xpos_in: wp.array2d[wp.vec3],
    # Out:
    loss_out: wp.array[float],
):
    w = wp.tid()
    p = site_xpos_in[w, 0]
    value = qpos_in[w, 0] * qvel_in[w, 0] + p[0] + 0.3 * p[2]
    wp.atomic_add(loss_out, 0, value)  # kernel_analyzer: ignore[atomic]


class ForwardTest(parameterized.TestCase):
    """Damped integration preserves local control authority and saturation."""

    def setUp(self):
        super().setUp()
        saved_rules = diff.RULES.copy()
        self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

    @parameterized.product(nworld=(1, 2), layout=((7, False), (7, True), (35, False)))
    def test_integration_solve(self, nworld, layout):
        """The saved integration matrix Q gives the same acceleration as a fresh block solve."""
        size, mixed = layout
        link = '<body pos=".12 0 0"><joint armature=".5" damping=".2"/><geom size=".04" mass=".3" contype="0" conaffinity="0"/>'
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <worldbody>
          <replicate count="2" offset="0 0 1">{link * size}{"</body>" * size}</replicate>
          {link + "</body>" if mixed else ""}
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            qpos_noise=0.1,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        self.assertTrue(any(tile.elemid.size for tile in m.M_tiles))
        self.assertEqual(any(not tile.elemid.size for tile in m.M_tiles), mixed)
        d.qvel.assign(np.random.default_rng(12).normal(size=d.qvel.shape).astype(np.float32))
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        _, step = next(diff.recorded_states(tape))
        integration = step.integration
        rhs = wp.clone(out.efc.Ma)
        expected = wp.empty_like(d.qvel)
        # An independent step may reuse any unreferenced scratch.
        mjw.step(m, d)
        smooth.factor_solve_i(m, d, integration.Q, d.qLD, d.qLDiagInv, expected, rhs, store_factor=False)
        np.testing.assert_array_equal(integration.qacc_step.numpy(), expected.numpy())
        if nworld == 2:
            self.assertFalse(np.allclose(*expected.numpy()))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
    def test_compact_diagonal(self, nworld, integrator):
        """A coupled velocity solve keeps only the diagonal that differs from the mass matrix."""
        if not wp.get_device().is_cuda:
            self.skipTest("Compact integration uses CUDA tiles.")
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" jacobian="sparse"/>
        <worldbody>
          <body>
            <joint type="slide" axis="1 0 0" damping=".4"/>
            <joint type="slide" axis=".2 0 1" damping=".7"/>
            <geom size=".1" mass=".6"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=8,
        )
        self.assertGreater(m.nC, m.nv)
        d.qvel.assign(np.array([[0.1, 0.3], [-0.4, 0.2]], np.float32)[:nworld])
        seed = wp.array(np.array([[0.3, -0.2], [-0.1, 0.7]], np.float32)[:nworld])

        def run(compact):
            states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=8) for _ in range(3)]
            if compact:
                for name in BackwardFields.STEP_JACOBIAN:
                    setattr(states[3].efc, name, getattr(states[1].efc, name))
            with wp.Tape() as tape:
                for src, dst in pairwise(states):
                    mjw.step(m, src, dst)
            _, last = next(diff.recorded_states(tape))
            self.assertEqual(last.compact, compact)
            tape.zero()
            tape.backward(grads={states[-1].qvel: seed})
            return last.integration.Q.numpy().copy(), d.qvel.grad.numpy().copy()

        full, expected = run(False)
        diagonal, actual = run(True)
        self.assertEqual(diagonal.shape, (nworld, m.nv))
        np.testing.assert_array_equal(diagonal, full[:, m.M_rowadr.numpy() + m.M_rownnz.numpy() - 1])
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), nv=(33, 36, 40))
    def test_single_block_advance(self, nworld, nv):
        """Compare acceleration cotangents with a dense velocity solve on branched trees."""
        link = '<body pos=".12 0 0"><joint armature=".03" damping=".4"/><geom size=".04" mass=".3" contype="0" conaffinity="0"/>'
        branch = link * 9 + "</body>" * 9
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" integrator="implicitfast"/>
        <worldbody>{link * (nv - 27)}{branch * 3}{"</body>" * (nv - 27)}</worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            qpos_noise=0.1,
            qvel_noise=0.15,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        self.assertEqual([tile.size for tile in m.M_tiles], [nv])
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        _, step = next(diff.recorded_states(tape))
        seed = np.random.default_rng(42).normal(size=d.qvel.shape).astype(np.float32)
        tape.backward(grads={out.qvel: wp.array(seed)})
        actual = step.context.adj_efc_Ma.numpy()
        row, col = m.M_hinit_i.numpy(), m.M_colind.numpy()
        packed, dt = step.integration.Q.numpy(), m.opt.timestep.numpy()[0]
        for w in range(nworld):
            q = np.zeros((nv, nv))
            q[row, col] = q[col, row] = packed[w]
            rhs = seed[w].astype(float) * dt
            residual = q @ actual[w] - rhs
            scale = np.linalg.norm(q) * np.linalg.norm(actual[w]) + np.linalg.norm(rhs)
            self.assertLess(np.linalg.norm(residual) / scale, 2e-7)
            np.testing.assert_allclose(actual[w], np.linalg.solve(q, rhs), rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), mixed=(False, True))
    def test_signed_diagonal(self, nworld, mixed):
        """After capture a control may change the sign of a compact velocity block."""
        chain = """
      <body pos="1 0 0">
        <joint/><geom size=".1" mass="1"/>
        <body pos=".5 0 0"><joint/><geom size=".1" mass="1"/></body>
      </body>
    """
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option gravity="0 0 0" integrator="implicitfast" timestep=".01"/>
        <worldbody>
          <body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body>
          {chain if mixed else ""}
        </worldbody>
        <actuator><general joint="j" gaintype="affine" gainprm="1 0 150"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        self.assertEqual(m.nC > m.nv, mixed)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        m.dof_armature.requires_grad = True
        d.qvel.fill_(0.01)
        d.ctrl.fill_(0.1)
        weights = np.zeros(d.qvel.shape, np.float32)
        weights[:, 0] = 1
        seed = wp.array(weights)

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        if d.qvel.device.is_cuda:
            with wp.ScopedCapture() as graph:
                run()
        u = np.array([1.0, 0.5], np.float32)[:nworld]
        d.ctrl.assign(u[:, None])
        # A zero-weight world must not contaminate the shared armature gradient.
        if nworld == 2:
            weights[0, 0] = 0.0
            seed.assign(weights)
        if d.qvel.device.is_cuda:
            wp.capture_launch(graph.graph)
        else:
            run()

        # v_next = v + dt * u * (1 + 150 * v) / (1 + armature - 150 * dt * u).
        q = 1.0 - 1.5 * u
        np.testing.assert_array_equal(out.overflow.numpy(), 0)
        np.testing.assert_allclose(out.qvel.numpy()[:, 0], 0.01 + 0.025 * u / q, atol=1e-6)
        np.testing.assert_allclose(d.qvel.grad.numpy()[:, 0], weights[:, 0] / q, atol=1e-6)
        np.testing.assert_allclose(d.ctrl.grad.numpy()[:, 0], 0.025 * weights[:, 0] / q**2, atol=1e-6)
        np.testing.assert_allclose(
            m.dof_armature.grad.numpy()[0, 0], -np.sum(0.025 * weights[:, 0] * u / q**2), atol=1e-6
        )

    @parameterized.product(
        nworld=(1, 2), integrator=("Euler", "implicitfast"), forces=("zero", "sparse", "dense", "force", "torque")
    )
    def test_applied_wrench_gradients(self, nworld, integrator, forces):
        """Wrench and pose VJPs include welded descendants and stay within each body tree."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".003" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <default>
          <geom size=".05" mass="1" contype="0" conaffinity="0"/>
          <joint damping=".03"/>
        </default>
        <worldbody>
          <body pos=".2 -.1 .3" euler="15 -20 10">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 .1 0"/>
            <body name="fixed" pos=".3 .1 0">
              <geom pos=".05 -.02 .03"/>
              <body pos=".2 -.1 .1">
                <joint type="ball"/>
                <geom type="box" size=".07 .05 .09"/>
              </body>
            </body>
            <body pos="-.1 .2 .1">
              <joint type="slide" axis="1 0 0"/>
              <geom/>
            </body>
          </body>
          <body name="free" pos="1 0 .5" euler="20 10 -15">
            <freejoint/>
            <geom type="box" size=".08 .1 .12"/>
          </body>
          <body pos="-1 0 0"><geom/></body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        rng = np.random.default_rng(19)
        qpos = d.qpos.numpy()
        for world in range(nworld):
            position = qpos[world].astype(float)
            mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2)
            qpos[world] = position
        qvel = rng.normal(size=(nworld, m.nv)).astype(np.float32) * 0.2
        wrench = rng.normal(size=(nworld, m.nbody, 6)).astype(np.float32) * 0.3
        if forces == "zero":
            wrench.fill(0.0)
        elif forces == "sparse":
            keep = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, name) for name in ("fixed", "free")]
            wrench[:, [body for body in range(m.nbody) if body not in keep]] = 0.0
        elif forces == "force":
            wrench[:, :, 3:] = 0.0
        elif forces == "torque":
            wrench[:, :, :3] = 0.0
        seed = rng.normal(size=(nworld, m.nv)).astype(np.float32)
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        d.xfrc_applied.assign(wrench)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        out.qvel.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        d.xfrc_applied.grad.fill_(wp.spatial_vector(0.25))
        d.qpos.grad.fill_(0.125)
        tape.backward(grads={out.qvel: wp.array(seed)})
        wrench_grad = d.xfrc_applied.grad.numpy() - 0.25
        position_grad = d.qpos.grad.numpy() - 0.125
        for world in range(nworld):
            native = mujoco.MjData(mjm)

            def evaluate(position, applied, native=native, world=world):
                mujoco.mj_resetData(mjm, native)
                native.qpos[:], native.qvel[:], native.xfrc_applied[:] = position, qvel[world], applied
                mujoco.mj_step(mjm, native)
                return seed[world] @ native.qvel

            evaluate(qpos[world], wrench[world])
            np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
            expected = np.empty((m.nbody, 6))
            for index in np.ndindex(expected.shape):
                values = []
                for sign in (-1, 1):
                    applied = wrench[world].astype(float)
                    applied[index] += sign * 1e-6
                    values.append(evaluate(qpos[world], applied))
                expected[index] = (values[1] - values[0]) / 2e-6
            np.testing.assert_allclose(wrench_grad[world], expected, rtol=1e-5, atol=1e-5)
            for direction in np.eye(m.nv):
                values, positions = [], []
                for sign in (-1, 1):
                    position = qpos[world].astype(float)
                    mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
                    positions.append(position)
                    values.append(evaluate(position, wrench[world]))
                tangent = (positions[1] - positions[0]) / 2e-6
                np.testing.assert_allclose(
                    position_grad[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5
                )
        # Force derivatives remain meaningful even when no force is currently applied.
        self.assertGreater(np.linalg.norm(wrench_grad), 1e-3)
        if nworld == 2:
            self.assertFalse(np.allclose(*wrench_grad))
            self.assertFalse(np.allclose(*out.qvel.numpy()))
        if forces == "sparse" and wp.get_device().is_cuda:
            # Capture with zero wrenches, then change the loaded bodies without recapturing.
            d.xfrc_applied.zero_()
            cotangent = wp.array(seed)
            with wp.ScopedCapture() as capture:
                mjw.step(m, d, out)
                tape.zero()
                tape.backward(grads={out.qvel: cotangent})
            wp.capture_launch(capture.graph)
            unloaded = d.qpos.grad.numpy().copy()
            d.xfrc_applied.assign(wrench)
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(d.qpos.grad.numpy(), position_grad, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(d.xfrc_applied.grad.numpy(), wrench_grad, rtol=1e-5, atol=1e-5)
            d.xfrc_applied.zero_()
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(d.qpos.grad.numpy(), unloaded, rtol=1e-5, atol=1e-5)
            self.assertFalse(np.allclose(position_grad, unloaded))

    def test_benchmark_api_registry(self):
        """Keep the installed benchmark on its original functions."""
        import mujoco_warp
        from mujoco_warp import testspeed

        for name in ("step", "fwd_kinematics"):
            self.assertIs(testspeed._FUNCS[name], getattr(mujoco_warp, name))
            self.assertIsNot(testspeed._FUNCS[name], getattr(mjw, name))
        self.assertEqual(testspeed._FUNCTION.default, "step")

    @parameterized.parameters(1, 2)
    def test_changing_pose_seeds(self, nworld):
        """A captured backward can alternate zero and nonzero pose gradients per world."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" solver="Newton"/>
        <worldbody>
          <body>
            <joint axis="0 0 1"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
            <site pos=".3 0 0"/>
          </body>
          <body mocap="true" pos="0 0 1"/>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        angle = np.array([0.4, -0.2], np.float32)[:nworld]
        d.qpos.assign(angle[:, None])
        seeds = {field: wp.zeros_like(field) for field in (out.site_xpos, out.xpos, out.xquat)}
        with wp.Tape() as tape:
            mjw.step(m, d, out)

        def backward():
            tape.zero()
            tape.backward(grads=seeds)

        backward()
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                backward()
        for field, cotangent in seeds.items():
            for scale in (1.0, 0.0, 1e-12, 0.0):
                seed = np.zeros_like(field.numpy())
                value = scale * np.array([1.0, 0.0], np.float32)[:nworld]
                if field is out.site_xpos:
                    seed[:, 0, 1] = value
                    expected = 0.3 * np.cos(angle) * value
                elif field is out.xquat:
                    seed[:, 1, 3] = value
                    expected = 0.5 * np.cos(0.5 * angle) * value
                else:
                    seed[:, 2, 0] = value
                    expected = np.zeros_like(value)
                cotangent.assign(seed)
                if wp.get_device().is_cuda:
                    wp.capture_launch(capture.graph)
                else:
                    backward()
                np.testing.assert_allclose(d.qpos.grad.numpy()[:, 0], expected, rtol=1e-5, atol=0.0)
                np.testing.assert_array_equal(d.mocap_pos.grad.numpy()[:, 0, 0], value if field is out.xpos else 0.0)

    @parameterized.parameters("active", "zero_capacity", "contact_disabled", "constraint_disabled")
    def test_contactfilter_support(self, case):
        """Contact filters are rejected only when the forward collision stage can call them."""
        nconmax = 0 if case == "zero_capacity" else 2
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" solver="Newton"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 1">
            <joint type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nconmax=nconmax,
            njmax=2,
        )
        out = mjw.make_data(mjm, nconmax=nconmax, njmax=2)
        out.qpos.fill_(wp.inf)
        d.qvel.fill_(0.3)
        called = []

        def contactfilter(model, data):
            called.append((model, data))

        # Install the callback after fixed model metadata has been cached.
        self.assertEmpty(forward_bwd._step_supported(m, d, out))
        m.callback.contactfilter = contactfilter
        if case == "active":
            with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "contactfilter"):
                mjw.step(m, d, out)
            self.assertEmpty(tape.launches)
            self.assertIsNone(d.qpos.grad)
            np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)
        else:
            if case == "contact_disabled":
                m.opt.disableflags |= mjw.DisableBit.CONTACT
            elif case == "constraint_disabled":
                m.opt.disableflags |= mjw.DisableBit.CONSTRAINT
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
            np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(out.qvel.numpy(), 0.3, rtol=1e-5, atol=1e-5)
            if case != "zero_capacity":
                m.opt.disableflags = 0
                with wp.Tape(), self.assertRaisesRegex(NotImplementedError, "contactfilter"):
                    mjw.step(m, d, out)
        self.assertEmpty(called)

    @parameterized.parameters("actuator_zero", "actuator_changed", "passive_changed")
    def test_gravcomp_support(self, case):
        """Actuator-routed gravcomp is rejected independently of mutable body parameters."""
        actuator = case != "passive_changed"
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option solver="Newton"/>
        <worldbody>
          <body gravcomp="1">
            <joint name="slide" type="slide" actuatorgravcomp="{str(actuator).lower()}"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" forcerange="-.5 .5"/>
        </actuator>
      </mujoco>
      """,
            nconmax=0,
            njmax=0,
        )
        # Retain MuJoCo's compiled gravcomp bookkeeping, but warm the cache at zero compensation.
        m.body_gravcomp.zero_()
        mjm.body_gravcomp[:] = 0.0
        if not actuator:
            forward_bwd._model_info(m)
        if case != "actuator_zero":
            gravcomp = m.body_gravcomp.numpy()
            gravcomp[0, 1] = 1.0
            m.body_gravcomp.assign(gravcomp)
            mjm.body_gravcomp[1] = 1.0
        out = mjw.make_data(mjm, nconmax=0, njmax=0)
        out.qpos.fill_(wp.inf)
        if actuator:
            with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "jnt_actgravcomp"):
                mjw.step(m, d, out)
            self.assertEmpty(tape.launches)
            self.assertIsNone(d.qpos.grad)
            np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)
        else:
            d.qvel.fill_(0.3)
            d.ctrl.fill_(0.2)
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
            np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
            native = mujoco.MjData(mjm)
            native.qvel[:], native.ctrl[:] = d.qvel.numpy()[0], d.ctrl.numpy()[0]
            mujoco.mj_step(mjm, native)
            np.testing.assert_allclose(out.qvel.numpy()[0], native.qvel, rtol=1e-5, atol=1e-5)

    def test_public_api(self):
        """Check the original forward bindings and the local out-of-place signature."""
        self.assertIs(mjw.fwd_kinematics.__wrapped__, forward.fwd_kinematics)
        self.assertEqual(tuple(inspect.signature(mjw.step).parameters), ("m", "d", "d_out"))
        self.assertEqual(tuple(inspect.signature(mjw.fwd_kinematics).parameters), ("m", "d"))
        self.assertFalse(hasattr(mjw, "BackwardContext"))
        self.assertFalse(hasattr(mjw, "create_backward_context"))
        mjm, _, m, d = test_data.fixture(xml="<mujoco/>", nconmax=0, njmax=0)
        out = mjw.make_data(mjm, nconmax=0, njmax=0)
        with self.assertRaisesRegex(TypeError, "bc"):
            mjw.step(m, d, out, bc=None)
        with self.assertRaisesRegex(TypeError, "bc"):
            mjw.fwd_kinematics(m, d, bc=None)

    @parameterized.parameters(
        "gravity", "zero_gravity_comp", "actuator_groups", "speculative", "noslip", "friction_mixing", "solver"
    )
    def test_unsupported_step(self, case):
        """Reject unsupported configurations before recording or updating state."""
        actuator_gravity = case in ("gravity", "zero_gravity_comp")
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09" gravcomp="1">
            <joint name="s" type="slide" actuatorgravcomp="{str(actuator_gravity).lower()}"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <actuator><motor joint="s" forcerange="-.5 .5"/></actuator>
      </mujoco>
      """,
            nconmax=4,
            njmax=8,
        )
        if actuator_gravity:
            if case == "zero_gravity_comp":
                m.body_gravcomp.zero_()
            reason = "jnt_actgravcomp"
        elif case == "actuator_groups":
            m.opt.disableactuator = 1
            reason = "actuator groups"
        elif case == "speculative":
            m.opt.enableflags |= mjw.EnableBit.SPECULATIVE
            reason = "speculative"
        elif case == "noslip":
            m.opt.enableflags |= mjw.EnableBit.PRIMALNOSLIP
            reason = "noslip"
        elif case == "friction_mixing":
            m.opt.fricmix = mjw.FricMix.GEOMETRIC
            m.geom_friction.requires_grad = True
            reason = "friction mixing"
        else:
            m.opt.solver = mjw.SolverType.CG
            reason = "Newton"
        out = mjw.make_data(mjm, nconmax=4, njmax=8)
        initial = d.qpos.numpy().copy()
        with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
            mjw.step(m, d, out)
        self.assertEmpty(tape.launches)
        self.assertIsNone(d.qpos.grad)
        np.testing.assert_array_equal(d.qpos.numpy(), initial)

    @parameterized.parameters("enable", "disable")
    def test_sleep_unsupported(self, island):
        """Reject sleep before recording a step or kinematics, regardless of island discovery."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option><flag sleep="enable" island="{island}"/></option>
        <worldbody><body><joint/><geom size=".1"/></body></worldbody>
      </mujoco>
      """,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nconmax=0, njmax=0)
        with wp.Tape() as tape:
            with self.assertRaisesRegex(NotImplementedError, "sleep"):
                mjw.step(m, d, out)
            with self.assertRaisesRegex(NotImplementedError, "sleep"):
                mjw.fwd_kinematics(m, d)
        self.assertEmpty(tape.launches)
        self.assertIsNone(d.qpos.grad)

    def test_deterministic_atomics(self):
        """Repeating the same pullback gives identical reductions into shared model parameters."""
        if not wp.get_device().is_cuda:
            self.skipTest("Requires concurrent floating-point atomics.")
        nworld = 128
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option integrator="implicitfast"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint name="z" type="slide" damping=".3" stiffness="5" frictionloss=".01"/>
            <joint type="slide" axis="1 0 0"/>
            <geom type="capsule" size=".1 .12" euler="0 90 0" mass=".6"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="z"/>
          <motor joint="z" gear="2"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
            qvel_noise=0.05,
        )
        m.opt.deterministic = mjw.DeterminismType.ATOMICS
        params = (m.body_mass, m.jnt_stiffness, m.dof_damping, m.dof_armature, m.dof_frictionloss)
        for param in params:
            param.requires_grad = True
        rng = np.random.default_rng(42)
        d.qpos.assign(rng.uniform(-0.004, 0.004, d.qpos.shape).astype(np.float32))
        out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        seed = wp.array(rng.normal(size=out.qvel.shape).astype(np.float32))

        def reverse():
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        reverse()
        with wp.ScopedCapture() as capture:
            reverse()
        arrays = (d.qpos, d.qvel, d.ctrl, *params)
        expected = [a.grad.numpy().copy() for a in arrays]
        for grad in expected:
            self.assertGreater(np.linalg.norm(grad), 0.0)
        for _ in range(3):
            for a in arrays:
                a.grad.fill_(wp.inf)
            wp.capture_launch(capture.graph)
            for a, grad in zip(arrays, expected, strict=True):
                np.testing.assert_array_equal(a.grad.numpy(), grad)


class StateTest(parameterized.TestCase):
    @parameterized.parameters(1, 2)
    def test_step_out_of_place_disabled_sensors(self, nworld):
        """Disabled sensors retain the input measurement while history still advances."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".01">
          <flag sensor="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="j" nsample="4" delay=".02"/>
        </sensor>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        readings = np.array([[2.0], [-3.0]], dtype=np.float32)[:nworld]
        d.sensordata.assign(readings)
        d.qpos.assign(readings * 0.1)
        out.sensordata.fill_(wp.inf)
        out.history.fill_(wp.inf)
        mjw.step(m, d, out)
        np.testing.assert_array_equal(d.sensordata.numpy(), readings)
        qpos, history = d.qpos.numpy(), d.history.numpy()
        sensors, next_history = out.sensordata.numpy(), out.history.numpy()
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:] = qpos[world]
            native.sensordata[:] = readings[world]
            native.history[:] = history[world]
            mujoco.mj_step(mjm, native)
            np.testing.assert_array_equal(sensors[world], native.sensordata)
            np.testing.assert_allclose(next_history[world], native.history, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*sensors))

    @parameterized.product(
        nworld=(1, 2), integrator=("Euler", "implicitfast", "discrete"), mode=("contacts", "warmstart")
    )
    def test_step_out_of_place(self, nworld, integrator, mode):
        """Fresh and reused outputs retain inputs to skipped forward stages."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" solver="Newton" cone="elliptic"
                iterations="{1 if mode == "warmstart" else 50}" tolerance="1e-10"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .09">
            <freejoint/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=8,
        )
        qvel = np.array([[0.2, -0.1, -0.3, 0.1, 0.2, -0.1], [-0.3, 0.2, -0.1, -0.2, 0.1, 0.3]], np.float32)[:nworld]
        warmstart = np.array([[1, 2, -3, 4, -5, 6], [-2, 3, -4, 5, 6, -1]], np.float32)[:nworld]
        # A capped solve makes the result depend on the copied warmstart.
        m.opt.warn_overflow &= ~OverflowType.ITERATIONS
        current = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=4, njmax=8)
        target = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
        for state in (d, current):
            state.qvel.assign(qvel)
            m.opt.run_qacc_smooth = True
            mjw.forward(m, state)
            state.qacc_warmstart.assign(warmstart)
        m.opt.run_collision_detection = mode != "contacts"
        m.opt.run_qacc_smooth = mode != "warmstart"
        fields = ("qpos", "qvel", "qacc", "qacc_warmstart", "qacc_smooth", "time")
        if mode == "warmstart":
            fields += ("qLD", "qLDiagInv")
            if integrator == "discrete":
                fields += ("qHLD", "qHDiagInv")
        for name in fields:
            vars(target)[name].fill_(wp.inf)

        for step_index in range(3):
            fresh = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
            for name in fields:
                vars(fresh)[name].fill_(wp.inf)
            before = {name: vars(current)[name].numpy().copy() for name in fields}
            if step_index == 1:
                with wp.ScopedCapture() as capture:
                    mjw.step(m, current, fresh)
                    mjw.step(m, current, target)
                wp.capture_launch(capture.graph)
            else:
                mjw.step(m, current, fresh)
                mjw.step(m, current, target)
            for name in fields:
                np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
            # Passing d as d_out is also an in-place step.
            mjw.step(m, d, d if step_index == 1 else None)
            for result in (fresh, target):
                for name in (*fields, "solver_niter", "nacon", "nefc"):
                    np.testing.assert_allclose(
                        vars(result)[name].numpy(), vars(d)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name
                    )
                np.testing.assert_array_equal(result.overflow.numpy() & ~int(OverflowType.ITERATIONS), 0)
            if step_index == 0 and mode == "contacts":
                # The first frozen contact set is also the one generated by MuJoCo at this state.
                for world in range(nworld):
                    mujoco.mj_resetData(mjm, mjd)
                    mjd.qvel[:] = qvel[world]
                    mjd.qacc_warmstart[:] = warmstart[world]
                    mujoco.mj_step(mjm, mjd)
                    for name in ("qpos", "qvel"):
                        np.testing.assert_allclose(
                            vars(d)[name].numpy()[world], getattr(mjd, name), rtol=1e-5, atol=1e-5
                        )
            current, target = target, current
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qvel.numpy()))

    @parameterized.product(
        nworld=(1, 2),
        integrator=("Euler", "implicitfast", "discrete"),
        broadphase=(mjw.BroadphaseType.NXN, mjw.BroadphaseType.SAP_TILE),
    )
    def test_step_out_of_place_sleep(self, nworld, integrator, broadphase):
        """Out-of-place steps preserve sleeping caches and wake on applied forces."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" sleep_tolerance=".01">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .099" euler="0 0 30">
            <joint type="slide" axis="1 0 0" damping=".1"/>
            <inertial pos=".02 .01 .03" euler="10 20 30" mass="1" diaginertia=".01 .02 .03"/>
            <geom pos=".01 .02 0" size=".1"/>
            <site name="tip" pos=".1 .2 .3" euler="20 30 40"/>
            <site pos=".2 0 0"/>
            <site pos=".3 0 0"/>
            <site pos=".4 0 0"/>
            <site pos=".5 0 0"/>
          </body>
          <body pos="1 0 1">
            <joint type="slide" axis="1 0 0" damping=".2"/>
            <geom size=".1" mass="2"/>
          </body>
        </worldbody>
        <sensor>
          <framepos objtype="site" objname="tip"/>
          <framelinvel objtype="site" objname="tip"/>
          <accelerometer site="tip"/>
        </sensor>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=8,
            overrides={"opt.broadphase": broadphase},
        )
        qvel = np.array([[0, 0.2], [0, -0.3]], np.float32)[:nworld]
        current = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=4, njmax=8)
        target = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
        for state in (d, current):
            state.qvel.assign(qvel)
        references = [mujoco.MjData(mjm) for _ in range(nworld)]
        for world, reference in enumerate(references):
            reference.qvel[:] = qvel[world]
        fields = (
            "qpos",
            "qvel",
            "qacc",
            "time",
            "xpos",
            "xquat",
            "xipos",
            "xiquat",
            "xanchor",
            "xaxis",
            "geom_xpos",
            "geom_xquat",
            "site_xpos",
            "site_xquat",
            "subtree_com",
            "cdof",
            "cinert",
            "crb",
            "M",
            "cvel",
            "cdof_dot",
            "qfrc_bias",
            "cacc",
            "cfrc_int",
            "sensordata",
            "tree_asleep",
            "tree_awake",
            "body_awake",
            "nv_awake",
            "nacon",
            "nefc",
        )
        for step_index in range(20):
            force = np.zeros((nworld, mjm.nv), np.float32)
            if step_index >= 15:
                force[:, 0] = np.array([1, -2], np.float32)[:nworld]
            d.qfrc_applied.assign(force)
            current.qfrc_applied.assign(force)
            fresh = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
            fresh.qpos.fill_(wp.inf)
            fresh.qvel.fill_(wp.inf)
            before = {name: vars(current)[name].numpy().copy() for name in fields}
            if step_index in (14, 15):
                with wp.ScopedCapture() as capture:
                    mjw.step(m, current, fresh)
                    mjw.step(m, current, target)
                wp.capture_launch(capture.graph)
            else:
                mjw.step(m, current, fresh)
                mjw.step(m, current, target)
            for name in fields:
                np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
            mjw.step(m, d)
            for result in (fresh, target):
                for name in fields:
                    np.testing.assert_allclose(
                        vars(result)[name].numpy(), vars(d)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name
                    )
                np.testing.assert_array_equal(result.overflow.numpy(), 0)
            for world, reference in enumerate(references):
                reference.qfrc_applied[:] = force[world]
                mujoco.mj_step(mjm, reference)
                for name in ("qpos", "qvel", "sensordata"):
                    np.testing.assert_allclose(
                        vars(d)[name].numpy()[world], getattr(reference, name), rtol=1e-5, atol=1e-5
                    )
            if step_index in (14, 15):
                np.testing.assert_array_equal(d.tree_awake.numpy()[:, 0], int(step_index == 15))
                np.testing.assert_array_equal(d.nacon.numpy(), nworld if step_index == 15 else 0)
                if step_index == 15:
                    self.assertTrue(np.all(d.nefc.numpy() > 0))
            current, target = target, current
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qpos.numpy()))

    @parameterized.product(nworld=(1, 2), solver=("CG", "Newton"))
    def test_step_out_of_place_ipc(self, nworld, solver):
        """Fresh and reused outputs preserve IPC contact history across steps."""
        mjm, _, m, reference = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".004" gravity="4 0 -9.81" integrator="discrete" solver="{solver}" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 .1" condim="3" friction=".8 .005 .0001"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".05 .05 1" radius=".004" mass=".09" pos="0 0 .0045">
            <contact selfcollide="none" condim="3" friction=".8 .005 .0001"/>
            <elasticity young="1e3" poisson=".3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=32,
            njmax=64,
        )
        if nworld == 2:
            qvel = reference.qvel.numpy()
            qvel[1, 0::3] = 0.5
            reference.qvel.assign(qvel)
        for _ in range(10):
            mjw.step(m, reference)
        self.assertGreater(float(reference.flexvert_lambda.numpy().max()), 0.0)

        current = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=64)
        for name, value in _arrays(reference):
            wp.copy(diff.get(current, name), value)
        target = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=64)
        fields = ("qpos", "qvel", "flexvert_lambda", "flexvert_conage")
        for step_index in range(3):
            fresh = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=64)
            fresh.qpos.fill_(wp.inf)
            fresh.qvel.fill_(wp.inf)
            before = {name: vars(current)[name].numpy().copy() for name in fields}
            if step_index == 1:
                with wp.ScopedCapture() as capture:
                    mjw.step(m, current, fresh)
                    mjw.step(m, current, target)
                wp.capture_launch(capture.graph)
            else:
                mjw.step(m, current, fresh)
                mjw.step(m, current, target)
            for name in fields:
                np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
            mjw.step(m, reference)
            for result in (fresh, target):
                for name in fields:
                    np.testing.assert_allclose(
                        vars(result)[name].numpy(), vars(reference)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name
                    )
                np.testing.assert_array_equal(result.overflow.numpy(), 0)
            current, target = target, current
        if nworld == 2:
            self.assertFalse(np.allclose(*reference.qvel.numpy()))

    def test_retained_storage(self):
        """Reject incompatible and overlapping state buffers before they can be written."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody>
      </mujoco>
      """,
            nworld=2,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0)
        storage = wp.ones((3, 1), dtype=float)
        d.qpos = storage[:2]
        d.qvel.requires_grad = True
        existing = d.qvel.grad
        existing.fill_(0.25)
        with wp.Tape() as tape:
            with self.assertRaisesRegex(NotImplementedError, "separate d_out"):
                mjw.step(m, d)
            with self.assertRaisesRegex(NotImplementedError, "separate d_out"):
                mjw.step(m, d, d)
            with self.assertRaisesRegex(ValueError, "distinct qpos"):
                mjw.step(m, d, dataclasses.replace(out, qpos=storage[1:]))
            with self.assertRaisesRegex(ValueError, "distinct qvel"):
                mjw.step(m, d, dataclasses.replace(out, qvel=d.qpos))
            with self.assertRaisesRegex(ValueError, "distinct qvel"):
                mjw.step(m, d, dataclasses.replace(out, qvel=out.qpos))
            with self.assertRaisesRegex(ValueError, "matching nworld"):
                mjw.step(m, d, dataclasses.replace(out, nworld=1))
            with self.assertRaisesRegex(ValueError, "distinct dynamics"):
                mjw.step(m, d, dataclasses.replace(out, M=d.M))
        self.assertEmpty(tape.launches)
        self.assertEmpty(tape.gradients)
        self.assertIs(d.qvel.grad, existing)
        np.testing.assert_array_equal(existing.numpy(), 0.25)
        for data in (d, out):
            for name, field in _arrays(data):
                if field is not d.qvel:
                    self.assertIsNone(field.grad, name)
        np.testing.assert_array_equal(d.qpos.numpy(), 1.0)
        np.testing.assert_array_equal(d.time.numpy(), 0.0)
        np.testing.assert_array_equal(out.time.numpy(), 0.0)

    @parameterized.parameters(1, 2)
    def test_disjoint_state_views(self, nworld):
        """Interleaved input and output columns have overlapping bounds but distinct elements."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        initial = np.arange(nworld, dtype=np.float32)
        storage = wp.array(np.column_stack([initial, np.full_like(initial, np.inf)]), requires_grad=True)
        d.qpos, out.qpos = storage[:, :1], storage[:, 1:]
        d.qvel.fill_(0.5)
        seed = np.array([[1.0], [-2.0]], dtype=np.float32)[:nworld]
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qpos: wp.array(seed)})
        np.testing.assert_array_equal(d.qpos.numpy()[:, 0], initial)
        np.testing.assert_allclose(out.qpos.numpy()[:, 0], initial + 0.005, atol=1e-6)
        np.testing.assert_allclose(d.qpos.grad.numpy(), seed, atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

    @parameterized.parameters(1, 2)
    def test_shared_input(self, nworld):
        """Two rollouts from the same input accumulate seeds and consume their own outputs."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="2"/></body></worldbody>
        <actuator><motor joint="j" gear="2"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        a, b = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
        d.qpos.assign(np.arange(nworld, dtype=np.float32)[:, None])
        d.ctrl.fill_(0.25)
        tape = wp.Tape()
        attributes = set(vars(tape))
        with tape:
            mjw.step(m, d, a)
            with self.assertRaisesRegex(ValueError, "earlier states"):
                mjw.step(m, d, dataclasses.replace(b, qvel=a.qvel))
            self.assertIsNone(b.qpos.grad)
            mjw.step(m, d, b)
            with self.assertRaisesRegex(ValueError, "earlier states"):
                mjw.step(m, a, b)
            with self.assertRaisesRegex(ValueError, "earlier states"):
                mjw.step(m, b, d)
        self.assertEqual(set(vars(tape)), attributes)
        self.assertLen(tape.launches, 2)
        second, first = (state for _, state in diff.recorded_states(tape))
        self.assertIs(first.context, second.context)
        self.assertIs(first.d_bwd.qpos, d.qpos)
        self.assertIs(first.d_bwd.M, a.M)
        self.assertIs(first.d_bwd.efc.J, a.efc.J)
        self.assertIs(first.d_bwd.qacc, a.qacc)
        seed = np.array([[2.0], [-1.0]], dtype=np.float32)[:nworld]
        for scale in (1.0, 0.0, -3.0):
            tape.zero()
            tape.backward(
                grads={
                    a.qvel: wp.array(seed * scale),
                    b.qvel: wp.array(seed * (2 * scale)),
                    b.ctrl: wp.array(seed * scale),
                }
            )
            np.testing.assert_allclose(d.qvel.grad.numpy(), 3 * seed * scale)
            np.testing.assert_allclose(d.ctrl.grad.numpy(), 1.03 * seed * scale, rtol=1e-6)
            np.testing.assert_allclose(d.qfrc_applied.grad.numpy(), 0.015 * seed * scale, rtol=1e-6)
            for out in (a, b):
                for arr in (out.qpos, out.qvel, out.ctrl, out.qfrc_applied, out.xfrc_applied):
                    np.testing.assert_array_equal(arr.grad.numpy(), 0)
        if nworld == 2:
            self.assertFalse(np.allclose(*d.ctrl.grad.numpy()))

    @parameterized.parameters(1, 2)
    def test_saved_kinematics(self, nworld):
        """Later calls may change the pose buffers before a recorded loss is differentiated."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco><worldbody>
        <body pos="0 0 1"><joint axis="0 0 1"/><geom size=".1"/>
          <body pos=".3 0 0"><joint axis="0 1 0"/><geom size=".05"/><site pos=".2 .1 .3"/></body>
        </body>
      </worldbody></mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        q = np.array([[0.4, -0.6], [-0.3, 0.7]], dtype=np.float32)[:nworld]
        d.qpos.assign(q)
        d.site_xpos.fill_(wp.vec3(wp.inf))
        with wp.Tape() as tape:
            mjw.fwd_kinematics(m, d)
        for a in (d.qfrc_applied, d.xfrc_applied):
            self.assertIsNone(a.grad)
        _, rule = next(diff.recorded_states(tape))
        self.assertIsNone(rule.context.solver_ctx)
        self.assertIsNot(rule.d_bwd.xpos, d.xpos)
        self.assertIsNot(rule.d_bwd.xquat, d.xquat)
        d.qpos.zero_()
        mjw.fwd_kinematics(m, d)
        seed = np.array([[0.6, -0.4, 0.3], [0.2, 0.1, -0.7]], dtype=np.float32)[:nworld]
        tape.backward(grads={d.site_xpos: wp.array(seed[:, None], dtype=wp.vec3)})
        actual = d.qpos.grad.numpy()
        for w in range(nworld):
            mjd.qpos[:] = q[w]
            mujoco.mj_forward(mjm, mjd)
            jac = np.zeros((3, m.nv))
            mujoco.mj_jacSite(mjm, mjd, jac, None, 0)
            np.testing.assert_allclose(actual[w], seed[w] @ jac, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))
        np.testing.assert_array_equal(d.site_xpos.grad.numpy(), 0)

    @parameterized.product(nworld=(1, 2), refresh_first=(False, True), struct=(False, True))
    def test_site_view_before_refresh(self, nworld, refresh_first, struct):
        """A native site loss keeps its own value and pose Jacobian across a later refresh."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody>
          <body>
            <joint/>
            <geom size=".1" mass="1"/>
            <site/>
            <site pos="1 0 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        qpos = np.array([0.3, -0.4], np.float32)[:nworld]
        d.qpos.assign(qpos[:, None])
        d.qvel.fill_(50.0)
        other = dataclasses.replace(out, qpos=wp.full_like(d.qpos, 1.2))
        loss = wp.empty(nworld, requires_grad=True)
        seed = wp.ones(nworld)

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
                if refresh_first:
                    mjw.fwd_kinematics(m, out)
                sites = out.site_xpos[:, 1:]
                if struct:
                    obs = _Observation()
                    obs.sites.xpos = sites
                    obs.scale = 1.0
                    wp.launch(_observation_loss, nworld, inputs=[obs], outputs=[loss])
                else:
                    wp.launch(_site_loss, nworld, inputs=[sites], outputs=[loss])
                mjw.fwd_kinematics(m, other if refresh_first else out)
                if struct:
                    self.assertIs(obs.sites.xpos, sites)
            tape.zero()
            tape.backward(grads={loss: seed})

        run()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()
            qpos = qpos + 0.15
            d.qpos.assign(qpos[:, None])
            wp.capture_launch(capture.graph)
        dt = 0.01 if refresh_first else 0.0
        angle = qpos + 50.0 * dt
        np.testing.assert_allclose(loss.numpy(), np.cos(angle) ** 2, atol=1e-6)
        np.testing.assert_allclose(d.qpos.grad.numpy()[:, 0], -np.sin(2 * angle), atol=1e-6)
        np.testing.assert_allclose(d.qvel.grad.numpy()[:, 0], -dt * np.sin(2 * angle), atol=1e-6)
        if refresh_first:
            np.testing.assert_array_equal(other.qpos.grad.numpy(), 0.0)
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), steps=(1, 2, 4, 7))
    def test_pose_loss(self, nworld, integrator, steps):
        """Backpropagate through the ordinary public API, including the terminal FK."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".006" integrator="{integrator}" solver="Newton" iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="elbow" axis="0 1 0" armature=".2" damping=".17" stiffness=".3"/>
            <geom type="capsule" fromto="0 0 0 .25 0 0" size=".02" mass=".5"/>
            <site pos=".25 0 0"/>
          </body>
        </worldbody>
        <actuator><position joint="elbow" kp="4" kv=".25"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        state = np.array([[0.43, -0.3, 0.11], [-0.2, 0.1, 0.4]], np.float32)[:nworld]
        fields = (d.qpos, d.qvel, d.ctrl)
        for i, f in enumerate(fields):
            f.assign(state[:, i : i + 1].copy())
        loss = wp.zeros(1, requires_grad=True)
        states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(steps)]
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
            d = states[-1]
            mjw.fwd_kinematics(m, d)
            wp.launch(_loss, nworld, inputs=[d.qpos, d.qvel, d.site_xpos], outputs=[loss])
        expected = {k: a.numpy().tobytes() for k, a in _arrays(d)}
        tape.backward(loss=loss)
        self.assertEqual(expected, {k: a.numpy().tobytes() for k, a in _arrays(d)})
        actual = np.concatenate([f.grad.numpy() for f in fields], axis=1)

        def evaluate(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0] = x
            mujoco.mj_step(mjm, mjd, nstep=steps)
            mujoco.mj_forward(mjm, mjd)
            p = mjd.site_xpos[0]
            return mjd.qpos[0] * mjd.qvel[0] + p[0] + 0.3 * p[2]

        for w in range(nworld):
            x = state[w].astype(float)
            reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(3) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))
        tape.zero()
        for f in fields:
            np.testing.assert_array_equal(f.grad.numpy(), 0.0)
        tape.backward(loss=loss)
        np.testing.assert_allclose(
            np.concatenate([f.grad.numpy() for f in fields], axis=1), actual, rtol=1e-5, atol=1e-5
        )

    @parameterized.product(nworld=(1, 2), steps=(3, 7, 17), compact=(False, True), refresh=(False, True))
    def test_intermediate_loss(self, nworld, steps, compact, refresh):
        """An intervening loss reads cached poses. Two held controls keep separate gradients."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option integrator="implicitfast" gravity="0 0 0" timestep=".005"/>
        <worldbody>
          <body><joint name="j" axis="0 1 0" armature=".1"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03" mass=".5"/>
            <site pos=".2 0 .1"/>
          </body>
        </worldbody>
        <actuator><position joint="j" kp="3" kv=".2"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        state = np.array([[0.4, 0.21, -0.3, 0.17], [-0.3, 0.15, 0.11, 0.23]], np.float32)[:nworld]
        d.qpos.assign(state[:, :1].copy())
        d.qvel.assign(state[:, 1:2].copy())
        ctrl = [wp.array(state[:, i : i + 1].copy()) for i in (2, 3)]
        split = steps // 2
        loss = wp.zeros(1, requires_grad=True)
        states = [d]
        for i in range(steps):
            if compact and 2 <= i < steps - 1:
                work = states[-2]
                states.append(
                    dataclasses.replace(work, **{k: wp.empty_like(vars(work)[k]) for k in BackwardFields.STEP_SAVED})
                )
            else:
                states.append(mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0))
        out = states[-1]

        def run():
            with wp.Tape() as tape:
                for i in range(steps):
                    src = dataclasses.replace(states[i], ctrl=ctrl[int(i >= split)])
                    dst = states[i + 1]
                    mjw.step(m, src, dst)
                    if i == split - 1:
                        if refresh:
                            mjw.fwd_kinematics(m, dst)
                        wp.launch(_loss, nworld, inputs=[dst.qpos, dst.qvel, dst.site_xpos], outputs=[loss])
                mjw.fwd_kinematics(m, out)
                wp.launch(_loss, nworld, inputs=[out.qpos, out.qvel, out.site_xpos], outputs=[loss])
            tape.zero()
            tape.backward(loss=loss)

        run()
        if d.qpos.device.is_cuda and steps == 7:
            with wp.ScopedCapture() as capture:
                run()
            for _ in range(2):
                d.qpos.assign(state[:, :1].copy())
                d.qvel.assign(state[:, 1:2].copy())
                loss.zero_()
                wp.capture_launch(capture.graph)
        actual = np.column_stack([a.grad.numpy() for a in (d.qpos, d.qvel, *ctrl)])

        def evaluate(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0] = x[:3]
            mujoco.mj_step(mjm, mjd, nstep=split)
            if refresh:
                mujoco.mj_kinematics(mjm, mjd)
            intermediate = mjd.qpos[0] * mjd.qvel[0] + mjd.site_xpos[0, 0] + 0.3 * mjd.site_xpos[0, 2]
            mjd.ctrl[0] = x[3]
            mujoco.mj_step(mjm, mjd, nstep=steps - split)
            mujoco.mj_forward(mjm, mjd)
            return intermediate + mjd.qpos[0] * mjd.qvel[0] + mjd.site_xpos[0, 0] + 0.3 * mjd.site_xpos[0, 2]

        for w in range(nworld):
            x = state[w].astype(float)
            reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(4) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.parameters(1, 2)
    def test_fixed_geom_after_pose_refresh(self, nworld):
        """A pose refresh must differentiate the fixed plane used by the original step."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <body pos="0 0 .09">
            <joint type="slide"/>
            <geom size=".1" condim="1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=2,
            njmax=4,
        )
        # Fixed geoms are initialized once per Data. Only the input has a tilted floor.
        quat = d.geom_xquat.numpy().copy()
        quat[0, 0] = (np.cos(np.pi / 6), 0, np.sin(np.pi / 6), 0)
        d.geom_xquat.assign(quat)
        height = np.array([[0.0], [0.04]], np.float32)[:nworld]
        d.qpos.assign(height)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=2, njmax=4)
        seed = wp.ones_like(out.qvel)

        def velocity(q):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[0] = q
            mujoco.mj_step(mjm, mjd)
            return mjd.qvel[0]

        expected = [velocity(q) for q in height[:, 0]]
        deriv = [(velocity(q + 1e-6) - velocity(q - 1e-6)) / 2e-6 for q in height[:, 0].astype(float)]

        def run(refresh):
            with wp.Tape() as tape:
                mjw.step(m, d, out)
                if refresh:
                    mjw.fwd_kinematics(m, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        for refresh in (False, True):
            out.qvel.fill_(wp.inf)
            run(refresh)
            if d.qpos.device.is_cuda:
                with wp.ScopedCapture() as capture:
                    run(refresh)
                out.qvel.fill_(wp.inf)
                d.qpos.grad.fill_(wp.inf)
                wp.capture_launch(capture.graph)
            np.testing.assert_allclose(out.qvel.numpy()[:, 0], expected, rtol=1e-5, atol=1e-6)
            grad = d.qpos.grad.numpy()[:, 0].copy()
            np.testing.assert_allclose(grad, deriv, rtol=1e-5, atol=1e-6)
            if nworld == 2:
                self.assertNotEqual(grad[0], grad[1])

    @parameterized.product(nworld=(1, 2), refresh=(False, True), retain_poses=(False, True))
    def test_compact_pose_backward(self, nworld, refresh, retain_poses):
        """A second backward pass must read the same site position in a nonlinear loss."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".1"/>
        <worldbody>
          <body>
            <joint type="slide" axis="1 0 0"/>
            <geom size=".1" mass="1"/>
            <site pos=".1 0 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        velocity = np.array([1.0, -0.25], np.float32)[:nworld]
        d.qvel.assign(velocity[:, None])
        a, b, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(3)]
        fields = BackwardFields.STEP_SAVED
        if retain_poses:
            fields += BackwardFields.KINEMATICS_SCRATCH
        c = dataclasses.replace(a, **{name: wp.clone(getattr(a, name)) for name in fields})
        loss = wp.empty(nworld, requires_grad=True)
        seed = wp.ones(nworld)
        with wp.Tape() as tape:
            mjw.step(m, d, a)
            mjw.step(m, a, b)
            mjw.step(m, b, c)
            if refresh:
                mjw.fwd_kinematics(m, c)
            wp.launch(_site_loss, nworld, inputs=[c.site_xpos], outputs=[loss])
            mjw.step(m, c, out)

        def reverse():
            tape.zero()
            tape.backward(grads={loss: seed})

        dt = 0.3 if refresh else 0.2
        x = 0.1 + dt * velocity
        np.testing.assert_allclose(loss.numpy(), x**2, atol=1e-6)
        reverse()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                reverse()
            wp.capture_launch(capture.graph)
        else:
            reverse()
        np.testing.assert_allclose(d.qpos.grad.numpy()[:, 0], 2 * x, atol=1e-6)
        np.testing.assert_allclose(d.qvel.grad.numpy()[:, 0], 2 * x * dt, atol=1e-6)
        np.testing.assert_allclose(c.site_xpos.numpy()[:, 0, 0], x, atol=1e-6)

    @parameterized.product(nworld=(1, 2), writer=("kernel", "copy"), integrator=("Euler", "implicitfast"))
    def test_next_control(self, nworld, writer, integrator):
        """A new command in the output buffer must not change the previous step's clamp."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".01" gravity="0 0 0"/>
        <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator><motor joint="slide" ctrlrange="-1 1"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
        controls = np.array([[0.32, 2.0], [-2.0, -0.45]], np.float32)[:nworld]
        d.ctrl.assign(controls[:, :1].copy())
        command = wp.array(controls[:, 1:].copy(), requires_grad=True)
        seed = wp.ones_like(out.qvel)

        def run():
            command.grad.zero_()
            with wp.Tape() as tape:
                mjw.step(m, d, mid)
                if writer == "kernel":
                    wp.launch(_set_command, nworld, inputs=[command], outputs=[mid.ctrl])
                else:
                    wp.copy(mid.ctrl, command)
                mjw.step(m, mid, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()
            wp.capture_launch(capture.graph)
        actual = np.column_stack([d.ctrl.grad.numpy(), command.grad.numpy()])
        np.testing.assert_allclose(actual, 0.01 * (np.abs(controls) < 1.0), atol=1e-7)
        for w in range(nworld):
            mujoco.mj_resetData(mjm, mjd)
            for control in controls[w]:
                mjd.ctrl[0] = control
                mujoco.mj_step(mjm, mjd)
            np.testing.assert_allclose(out.qvel.numpy()[w], mjd.qvel, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))


class CheckpointTest(parameterized.TestCase):
    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), save_solution=(False, True))
    def test_restored_velocity(self, nworld, integrator, save_solution):
        """An untaped replay changes the damping matrix and integration acceleration."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".05" gravity="0 0 0"/>
        <worldbody><body><joint type="slide" damping="4 2 0"/><geom size=".1" mass="1"/></body></worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"dof_damping": nworld},
        )
        m.dof_damping.requires_grad = True
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        seed = wp.ones_like(out.qvel)
        d.qvel.fill_(0.25)
        with wp.Tape() as tape:
            mjw.step(m, d, out)

        if save_solution:
            solution = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
            mjw.step(m, d, solution)
            integrate = mjw.euler if integrator == "Euler" else mjw.implicit

        def replay():
            if save_solution:
                wp.copy(out.time, d.time)
                wp.copy(out.qpos, d.qpos)
                wp.copy(out.qvel, d.qvel)
                wp.copy(out.qacc, solution.qacc)
                wp.copy(out.efc.Ma, solution.efc.Ma)
                integrate(m, out)
            else:
                mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        replay()
        if d.qvel.device.is_cuda:
            with wp.ScopedCapture() as capture:
                replay()

        def velocity(v, damping):
            mujoco.mj_resetData(mjm, mjd)
            mjm.dof_damping[0] = damping
            mjd.qvel[0] = v
            mujoco.mj_step(mjm, mjd)
            return mjd.qvel[0]

        for sign in (1, -1):
            vels = sign * np.array([[3.0], [-2.0]], np.float32)[:nworld]
            d.qvel.assign(vels)
            if save_solution:
                mjw.step(m, d, solution)
            if d.qvel.device.is_cuda:
                wp.capture_launch(capture.graph)
            else:
                replay()
            actual = np.column_stack([out.qvel.numpy(), d.qvel.grad.numpy(), m.dof_damping.grad.numpy()])
            for w, v in enumerate(vels[:, 0].astype(float)):
                h = 1e-6
                dv = (velocity(v + h, 4.0) - velocity(v - h, 4.0)) / (2 * h)
                db = (velocity(v, 4.0 + h) - velocity(v, 4.0 - h)) / (2 * h)
                np.testing.assert_allclose(actual[w], [velocity(v, 4.0), dv, db], rtol=1e-5, atol=1e-5)
            if nworld == 2:
                self.assertFalse(np.allclose(*actual))

    @parameterized.parameters(1, 2)
    def test_restored_control(self, nworld):
        """A new control changes the implicitfast velocity slope of an affine actuator."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option integrator="implicitfast" timestep=".05" gravity="0 0 0"/>
        <worldbody><body><joint type="slide" name="j"/><geom size=".1" mass="1"/></body></worldbody>
        <actuator><general joint="j" gaintype="affine" gainprm="1 0 -5"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        d.qvel.fill_(0.1)
        d.ctrl.fill_(1.0)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        ctrl = np.array([[4.0], [0.0]], np.float32)[:nworld]
        d.ctrl.assign(ctrl)
        mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        # v' = (v + h u) / (1 + 5 h u)
        denom = 1.0 + 0.25 * ctrl
        np.testing.assert_allclose(out.qvel.numpy(), (0.1 + 0.05 * ctrl) / denom, atol=1e-6)
        np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0 / denom, atol=1e-6)
        np.testing.assert_allclose(d.ctrl.grad.numpy(), 0.025 / denom**2, atol=1e-6)

    @parameterized.parameters(1, 2)
    def test_checkpoint_replay(self, nworld):
        """One recorded step differentiates a sequence of restored states, also in a CUDA graph."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".1" gravity="0 0 0" solver="Newton"/>
        <worldbody>
          <body>
            <joint axis="0 0 1" armature=".1" damping=".1 .02 0"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
            <site pos=".5 0 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        initial = np.array([[0.3, 1.5], [-0.6, -1.2]], dtype=np.float32)[:nworld]
        d.qpos.assign(initial[:, :1].copy())
        d.qvel.assign(initial[:, 1:].copy())

        def forward():
            mjw.step(m, d, out)
            mjw.fwd_kinematics(m, out)

        with wp.Tape() as tape:
            forward()
        qbar, vbar = wp.zeros_like(d.qpos, requires_grad=False), wp.zeros_like(d.qvel, requires_grad=False)
        seed = wp.full_like(out.site_xpos, wp.vec3(1.0, 0.0, 0.0), requires_grad=False)

        def replay():
            forward()
            tape.zero()
            tape.backward(grads={out.qpos: qbar, out.qvel: vbar, out.site_xpos: seed})
            wp.copy(qbar, d.qpos.grad)
            wp.copy(vbar, d.qvel.grad)

        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                replay()

        checkpoints = []
        for _ in range(4):
            checkpoints.append((wp.clone(d.qpos, requires_grad=False), wp.clone(d.qvel, requires_grad=False)))
            forward()
            wp.copy(d.qpos, out.qpos)
            wp.copy(d.qvel, out.qvel)
        for qpos, qvel in reversed(checkpoints):
            wp.copy(d.qpos, qpos)
            wp.copy(d.qvel, qvel)
            if wp.get_device().is_cuda:
                wp.capture_launch(capture.graph)
            else:
                replay()

        def loss(qpos, qvel):
            native = mujoco.MjData(mjm)
            native.qpos[0], native.qvel[0] = qpos, qvel
            total = 0.0
            for _ in checkpoints:
                mujoco.mj_step(mjm, native)
                mujoco.mj_kinematics(mjm, native)
                total += native.site_xpos[0, 0]
            return total

        gradient = np.column_stack((qbar.numpy(), vbar.numpy()))
        for world, state in enumerate(initial):
            for i, delta in enumerate(1e-6 * np.eye(2)):
                expected = (loss(*(state + delta)) - loss(*(state - delta))) / 2e-6
                np.testing.assert_allclose(gradient[world, i], expected, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*gradient))

    @parameterized.product(
        nworld=(1, 3), integrator=("Euler", "implicitfast"), cone=("pyramidal", "elliptic"), save_solution=(False, True)
    )
    def test_step_from_checkpoint(self, nworld, integrator, cone, save_solution):
        """Restore a recorded step with or without the solver result."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option cone="{cone}" integrator="{integrator}" timestep=".005" iterations="1" ls_iterations="2"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .08">
            <joint name="slider" type="slide" axis="1 0 0" damping=".4"/>
            <joint type="slide" damping=".4"/>
            <geom size=".1" mass="1"/>
            <site pos="0 0 .2"/>
          </body>
          <body pos=".5 0 .09">
            <freejoint/>
            <geom type="box" size=".1 .06 .1" mass=".5"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slider" dyntype="filter" dynprm=".05" gainprm="2"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=8,
            njmax=64,
        )
        m.opt.warn_overflow &= ~int(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)
        out, replay = [mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=64) for _ in range(2)]
        sig = mjw.State.INTEGRATION
        checkpoint = wp.empty((nworld, mujoco.mj_stateSize(mjm, sig)), dtype=float)
        rng = np.random.default_rng(42)
        grads = {
            name: wp.array(rng.normal(size=vars(out)[name].shape).astype(np.float32))
            for name in ("qpos", "qvel", "qacc", "act", "act_dot")
        }
        inputs = (d.qpos, d.qvel, d.act, d.ctrl, d.qfrc_applied, d.xfrc_applied)

        def reverse(tape, dst):
            tape.zero()
            tape.backward(grads={vars(dst)[name]: value for name, value in grads.items()})

        # Record the ordinary step once. Each checkpoint refreshes its forward data.
        with wp.Tape() as tape:
            mjw.step(m, d, replay)

        def restore():
            mjw.set_state(m, d, checkpoint, sig)
            replay.solver_niter.fill_(-1)
            if save_solution:
                # Restore both ends of the recorded step using only the public forward stages.
                mjw.set_state(m, replay, checkpoint, sig)
                wp.copy(replay.qacc, qacc)
                wp.copy(replay.efc.Ma, efc_Ma)
                mjw.fwd_position(m, replay, factorize=False)
                mjw.fwd_velocity(m, replay)
                mjw.fwd_actuation(m, replay)
                integrate(m, replay)
            else:
                mjw.step(m, d, replay)
            reverse(tape, replay)

        mjw.get_state(m, d, checkpoint, sig)
        mjw.step(m, d, out)
        integrate = mjw.euler if integrator == "Euler" else mjw.implicit
        qacc = wp.clone(out.qacc, requires_grad=False)
        efc_Ma = wp.clone(out.efc.Ma, requires_grad=False)
        restore()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as graph:
                restore()
        for sign in (-1, 1):
            d.ctrl.fill_(0.4 * sign)
            d.act.fill_(0.2 * sign)
            d.qvel.assign(rng.normal(size=d.qvel.shape, scale=0.1).astype(np.float32))
            mjw.get_state(m, d, checkpoint, sig)
            with wp.Tape() as full:
                mjw.step(m, d, out)
            reverse(full, out)
            wp.copy(qacc, out.qacc)
            wp.copy(efc_Ma, out.efc.Ma)
            expected = [a.grad.numpy().copy() for a in inputs]
            for a in inputs:
                a.grad.fill_(wp.inf)

            # Overwrite the inputs as an in-place rollout would.
            mjw.step(m, d)
            d.ctrl.zero_()
            if d.qpos.device.is_cuda:
                wp.capture_launch(graph.graph)
            else:
                restore()
            if save_solution:
                np.testing.assert_array_equal(replay.solver_niter.numpy(), -1)
            else:
                np.testing.assert_array_equal(replay.solver_niter.numpy(), out.solver_niter.numpy())
            for name in ("qpos", "qvel", "act", "act_dot", "qacc", "qacc_warmstart", "time"):
                np.testing.assert_array_equal(vars(replay)[name].numpy(), vars(out)[name].numpy(), err_msg=name)
            for a, grad in zip(inputs, expected, strict=True):
                np.testing.assert_allclose(a.grad.numpy(), grad, atol=1e-4, rtol=1e-4)
        if nworld > 1:
            self.assertFalse(np.allclose(*d.qvel.grad.numpy()[:2]))

    @parameterized.parameters(1, 2)
    def test_explicit_step_from_solution(self, nworld):
        """A checkpoint loader can write the solver result directly to the recorded buffers."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"><flag eulerdamp="disable"/></option>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="2"/></body></worldbody>
        <actuator><motor joint="j"/></actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        with wp.Tape(), self.assertRaisesRegex(NotImplementedError, "euler"):
            mjw.euler(m, out)
        with wp.Tape(), self.assertRaisesRegex(NotImplementedError, "implicit"):
            mjw.implicit(m, out)

        velocity = np.array([[0.2], [-0.1]], np.float32)[:nworld]
        force = np.array([[0.4], [-0.6]], np.float32)[:nworld]
        d.qvel.assign(velocity)
        d.ctrl.assign(force)
        out.qacc.assign(force / 2)
        out.efc.Ma.assign(force)
        wp.copy(out.qvel, d.qvel)
        wp.copy(out.ctrl, d.ctrl)
        mjw.fwd_position(m, out, factorize=False)
        mjw.fwd_velocity(m, out)
        mjw.fwd_actuation(m, out)
        mjw.euler(m, out)

        tape.zero()
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        np.testing.assert_allclose(out.qvel.numpy(), velocity + 0.005 * force, atol=1e-6)
        np.testing.assert_allclose(d.ctrl.grad.numpy(), 0.005, atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qvel.numpy()))

    @parameterized.product(nworld=(1, 2), substeps=(1, 4))
    def test_window_replay(self, nworld, substeps):
        """Two reusable graphs match a single tape through all controls and substeps."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".005" integrator="implicitfast" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="j" damping=".25" armature=".03"/>
            <geom size=".1" pos=".15 0 0" mass=".5"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="j" kp="20" kv=".4" forcerange="-4 4"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
        )
        commands = np.array([0.1, 0.5, -0.05, 0.12, -0.14], dtype=np.float32)
        controls = wp.array(np.stack([commands, -0.8 * commands], axis=1)[:, :nworld, None], requires_grad=True)
        n = controls.shape[0]

        def buffers(count):
            return [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(count)]

        # Reference with all steps on one tape, holding each control for several substeps.
        states = [d, *buffers(n * substeps)]
        with wp.Tape() as full:
            for i, out in enumerate(states[1:]):
                src = dataclasses.replace(states[i], ctrl=controls[i // substeps])
                mjw.step(m, src, out)
        grad_qpos_final = wp.array(np.array([[1.0], [-0.7]], np.float32)[:nworld])
        grad_qvel_final = wp.array(np.array([[0.2], [-0.1]], np.float32)[:nworld])
        full.backward(grads={states[-1].qpos: grad_qpos_final, states[-1].qvel: grad_qvel_final})
        expected = [a.grad.numpy().copy() for a in (d.qpos, d.qvel, controls)]
        terminal = [a.numpy().copy() for a in (states[-1].qpos, states[-1].qvel)]
        full.reset()
        del states

        window = buffers(substeps + 1)
        first, last = window[0], window[-1]
        sig = mjw.State.TIME | mjw.State.QPOS | mjw.State.QVEL | mjw.State.WARMSTART
        history = wp.empty((n, nworld, mujoco.mj_stateSize(mjm, sig)), dtype=float)
        state = wp.empty_like(history[0])
        grad_qpos, grad_qvel = wp.zeros_like(first.qpos), wp.zeros_like(first.qvel)

        def forward():
            mjw.get_state(m, first, state, sig)
            for _ in range(substeps):
                mjw.step(m, first)

        def reverse():
            mjw.set_state(m, first, state, sig)
            with wp.Tape() as tape:
                for src, dst in pairwise(window):
                    mjw.step(m, src, dst)
            tape.zero()
            tape.backward(grads={last.qpos: grad_qpos, last.qvel: grad_qvel})

        forward()
        reverse()
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as fwd:
                forward()
            with wp.ScopedCapture() as bwd:
                reverse()

        for t in range(n):
            wp.copy(first.ctrl, controls[t])
            if d.qpos.device.is_cuda:
                wp.capture_launch(fwd.graph)
            else:
                forward()
            wp.copy(history[t], state)
        for field, value in zip((first.qpos, first.qvel), terminal, strict=True):
            np.testing.assert_allclose(field.numpy(), value, rtol=1e-5, atol=1e-6)

        controls.grad.fill_(wp.inf)
        wp.copy(grad_qpos, grad_qpos_final)
        wp.copy(grad_qvel, grad_qvel_final)
        for t in reversed(range(n)):
            wp.copy(state, history[t])
            wp.copy(first.ctrl, controls[t])
            if d.qpos.device.is_cuda:
                wp.capture_launch(bwd.graph)
            else:
                reverse()
            wp.copy(grad_qpos, first.qpos.grad)
            wp.copy(grad_qvel, first.qvel.grad)
            wp.copy(controls.grad[t], first.ctrl.grad)

        for field, value in zip((grad_qpos, grad_qvel, controls.grad), expected, strict=True):
            np.testing.assert_allclose(field.numpy(), value, rtol=1e-5, atol=1e-6)
        self.assertGreater(np.linalg.norm(controls.grad.numpy()[0]), 0)
        if nworld == 2:
            self.assertFalse(np.allclose(*grad_qpos.numpy()))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), contact=(False, True))
    def test_checkpoint_step(self, nworld, integrator, contact):
        """Checkpoint replay uses the original solver result without running Newton again."""
        kwargs = {"nworld": nworld, "nconmax": 4 if contact else 0, "njmax": 16 if contact else 0}
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option solver="Newton" integrator="{integrator}" timestep=".005" cone="pyramidal"/>
        <worldbody>
          {'<geom type="plane" size="1 1 .1"/>' if contact else ""}
          <body pos="0 0 .09">
            <joint type="free" damping=".05"/>
            <geom size=".1" mass=".7"/>
            <inertial pos=".02 -.01 0" diaginertia=".02 .03 .04" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            **kwargs,
        )
        rng = np.random.default_rng(19)
        d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32) * 0.2)
        out = mjw.make_data(mjm, **kwargs)
        m.dof_armature.requires_grad = True
        m.dof_damping.requires_grad = True
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        seeds = [wp.array(rng.normal(size=x.shape), dtype=float) for x in (out.qpos, out.qvel)]
        tape.backward(grads=dict(zip((out.qpos, out.qvel), seeds, strict=True)))
        inputs = (d.qpos, d.qvel, m.dof_armature, m.dof_damping)
        expected = [x.grad.numpy().copy() for x in inputs]
        tape.zero()

        replay = mjw.make_data(mjm, **kwargs)
        with wp.Tape() as replay_tape:
            mjw.step(m, d, replay)
        wp.copy(replay.qpos, d.qpos)
        wp.copy(replay.qvel, d.qvel)
        wp.copy(replay.time, d.time)
        wp.copy(replay.efc.Ma, out.efc.Ma)
        wp.copy(replay.qacc, out.qacc_warmstart)
        replay.solver_niter.fill_(-1)
        mjw.step1(m, replay)
        mjw.fwd_actuation(m, replay)
        integrate = mjw.euler if integrator == "Euler" else mjw.implicit
        integrate(m, replay)
        replay_tape.zero()
        replay_tape.backward(grads=dict(zip((replay.qpos, replay.qvel), seeds, strict=True)))
        np.testing.assert_array_equal(replay.xpos.grad.numpy(), 0.0)
        np.testing.assert_array_equal(replay.solver_niter.numpy(), -1)
        np.testing.assert_array_equal(replay.efc.Ma.numpy(), out.efc.Ma.numpy())
        for field in ("qpos", "qvel", "qacc"):
            np.testing.assert_array_equal(getattr(replay, field).numpy(), getattr(out, field).numpy())
        for x, reference in zip(inputs, expected, strict=True):
            np.testing.assert_allclose(x.grad.numpy(), reference, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*d.qvel.grad.numpy()))


if __name__ == "__main__":
    wp.init()
    absltest.main()
