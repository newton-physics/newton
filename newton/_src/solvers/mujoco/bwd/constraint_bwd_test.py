# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for contact and joint-constraint adjoints."""

import dataclasses
from itertools import pairwise

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data

from .. import diff
from . import collision_primitive_bwd, constraint_bwd, forward_bwd, io_bwd, mjw, solver_bwd
from .types_bwd import BackwardFields


class ConstraintAdjointTest(parameterized.TestCase):
    """Converged constraint derivatives agree with native finite differences."""

    def setUp(self):
        super().setUp()
        saved_rules = diff.RULES.copy()
        self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

    def _check_gradient(self, mjm, m, d, field):
        out = mjw.make_data(
            mjm,
            nworld=d.nworld,
            naconmax=d.naconmax,
            njmax=d.njmax,
            njmax_nnz=d.efc.J.shape[2] if m.is_sparse else None,
        )
        out.qvel.fill_(wp.inf)
        seed = (
            np.linspace(0.2, 0.8, m.nv, dtype=np.float32)[None] * np.arange(1, d.nworld + 1, dtype=np.float32)[:, None]
        )
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        forces, states = out.efc.force.numpy().copy(), out.efc.state.numpy().copy()
        grads = {out.qvel: wp.array(seed)}

        def backward():
            tape.zero()
            tape.backward(grads=grads)

        backward()
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                backward()
            vars(d)[field].grad.fill_(wp.inf)
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(out.efc.force.numpy(), forces)
        np.testing.assert_array_equal(out.efc.state.numpy(), states)
        actual = vars(d)[field].grad.numpy()
        qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
        next_qvel = out.qvel.numpy()
        expected = np.zeros((d.nworld, m.nv))
        projected = np.zeros_like(expected)
        for world in range(d.nworld):
            native = mujoco.MjData(mjm)
            native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
            mujoco.mj_step(mjm, native)
            np.testing.assert_allclose(next_qvel[world], native.qvel, rtol=1e-5, atol=1e-5)
            for column, direction in enumerate(np.eye(m.nv)):
                values, positions = [], []
                for sign in (-1, 1):
                    mujoco.mj_resetData(mjm, native)
                    native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
                    if field == "qpos":
                        mujoco.mj_integratePos(mjm, native.qpos, direction, sign * 1e-6)
                    else:
                        native.qvel[column] += sign * 1e-6
                    positions.append(native.qpos.copy())
                    mujoco.mj_step(mjm, native)
                    values.append(seed[world] @ native.qvel)
                expected[world, column] = (values[1] - values[0]) / 2e-6
                projected[world, column] = (
                    actual[world] @ ((positions[1] - positions[0]) / 2e-6) if field == "qpos" else actual[world, column]
                )
        np.testing.assert_allclose(projected, expected, rtol=1e-5, atol=1e-5)
        if d.nworld == 2:
            self.assertFalse(np.allclose(*actual))
            self.assertFalse(np.allclose(*out.qvel.numpy()))
        return out

    @parameterized.product(nworld=(1, 2), layout=("sparse", "dense"))
    def test_ball_limit_and_equality(self, nworld, layout):
        """Scatter a rotating limit axis and a nonlinear equality into their own qpos coordinates."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <compiler angle="radian"/>
        <option jacobian="{layout}" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="ball" limited="true" range="0 .25"/>
            <geom size=".12" mass=".7"/>
          </body>
          <body pos="1 0 0">
            <joint name="a" type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
          <body pos="2 0 0">
            <joint name="b" type="slide" axis="0 1 0"/>
            <geom size=".1" mass=".5"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="a" joint2="b" polycoef=".01 .6 .4 -.2 .1"/>
        </equality>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=8,
        )
        rng = np.random.default_rng(481)
        qpos = d.qpos.numpy().astype(float)
        for w, x in enumerate(qpos):
            mujoco.mj_integratePos(mjm, x, np.array([0.23, -0.12, 0.15, 0.057, 0.08]), 1.0 + 0.1 * w)
        d.qpos.assign(qpos.astype(np.float32))
        d.qvel.assign(rng.normal(size=d.qvel.shape, scale=0.08).astype(np.float32))
        mjw.forward(m, d)
        d.qacc.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
        seed = rng.normal(size=d.qvel.shape).astype(np.float32)
        bc = io_bwd.create_context(m, d)
        io_bwd.reset(m, bc)
        bc.lam.assign(seed)
        replay = io_bwd.solver_data(d, bc)
        solver_bwd._prepare_rows(m, replay, bc)
        constraint_bwd.constraint_backward(m, replay, bc)
        aq, av = bc.res_qpos.numpy(), bc.res_qvel.numpy()
        qpos, qvel, qacc = (a.numpy().astype(float) for a in (d.qpos, d.qvel, d.qacc))
        for w in range(nworld):
            for direction in np.eye(m.nv):
                velocity = rng.normal(size=m.nv)
                values, positions = [], []
                for h in (-1e-6, 1e-6):
                    mjd.qpos[:], mjd.qvel[:], mjd.qacc[:] = qpos[w], qvel[w] + h * velocity, qacc[w]
                    mujoco.mj_integratePos(mjm, mjd.qpos, direction, h)
                    positions.append(mjd.qpos.copy())
                    mujoco.mj_inverse(mjm, mjd)
                    self.assertEqual(mjd.nefc, 2)
                    values.append(-seed[w] @ mjd.qfrc_constraint)
                actual = aq[w] @ ((positions[1] - positions[0]) / 2e-6) + av[w] @ velocity
                np.testing.assert_allclose(actual, (values[1] - values[0]) / 2e-6, rtol=2e-5, atol=1e-4)
        if nworld == 2:
            self.assertFalse(np.allclose(*av))

    @parameterized.product(nworld=(1, 2), mocap=(False, True))
    def test_empty_contact_pairs(self, nworld, mocap):
        """An empty pair list does not select the projection path or its scratch."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="slide" damping="1"/>
            <geom size=".05" mass="1"/>
          </body>
          {'<body mocap="true"><site/></body>' if mocap else ""}
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=8,
        )
        self.assertEmpty(collision_primitive_bwd.primitive_pairs(m))
        self.assertGreater(d.naconmax, 0)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
        v = np.array([[-1.0], [0.2]], dtype=np.float32)[:nworld]
        d.qvel.assign(v)
        out.qvel.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        _, step = next(diff.recorded_states(tape))
        project = d.qpos.device.is_cuda and not mocap
        self.assertEqual(constraint_bwd.use_contact_projection(m, d), project)
        self.assertEqual(step.context.adj_contact_pos is None, project)
        np.testing.assert_array_equal(out.nacon.numpy(), 0)
        np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0 / 1.01, atol=1e-6)
        for worldid in range(nworld):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qvel[:] = v[worldid]
            mujoco.mj_step(mjm, mjd)
            np.testing.assert_allclose(out.qvel.numpy()[worldid], mjd.qvel, atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*out.qvel.numpy()))

    @parameterized.product(nworld=(1, 2), jacobian=("dense", "sparse"))
    def test_fixed_tendon_friction(self, nworld, jacobian):
        """Tendon friction contributes a velocity derivative only on the sticking branch."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option jacobian="{jacobian}" timestep=".005" gravity="0 0 0" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint name="j" type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t">
            <joint joint="j" coef=".8"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=8,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=8)
        velocity = np.array([0.001, 0.5], np.float32)[:nworld]
        d.qvel.assign(velocity[:, None])
        seed = wp.ones_like(out.qvel)

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        if d.qvel.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()
        m.tendon_frictionloss.fill_(1.0)
        mjm.tendon_frictionloss[:] = 1.0
        if d.qvel.device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            run()
        np.testing.assert_array_equal(out.nf.numpy(), 1)
        actual = d.qvel.grad.numpy()[:, 0]
        for w in range(nworld):
            values = []
            for eps in (-1e-6, 1e-6):
                mujoco.mj_resetData(mjm, mjd)
                mjd.qvel[0] = float(velocity[w]) + eps
                mujoco.mj_step(mjm, mjd)
                values.append(mjd.qvel[0])
            np.testing.assert_allclose(actual[w], (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-6)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.parameters(1, 2)
    def test_island_friction(self, nworld):
        """Read both sparse and dense groups in an island-ordered Jacobian."""
        # Two full 32-DOF groups and a short dense group exceed the world solver cutoff.
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" solver="Newton" jacobian="sparse" tolerance="1e-12"/>
        <worldbody>
          <replicate count="73" offset=".2 0 0">
            <body>
              <joint type="slide" axis="1 0 0" frictionloss="1"/>
              <geom size=".05" mass="1" contype="0" conaffinity="0"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=80,
            njmax_nnz=384,
        )
        velocities = np.linspace(0.0001, 0.0004, m.nv, dtype=np.float32)[None, :]
        d.qvel.assign(velocities * np.array([[1.0], [-2.0]], dtype=np.float32)[:nworld])
        out = self._check_gradient(mjm, m, d, "qvel")
        self.assertTrue(out.island_order)
        nnz = out.efc.J_rownnz.numpy()[0, : out.nefc.numpy()[0]]
        self.assertTrue(np.any(nnz == 0))
        self.assertTrue(np.any(nnz > 0))

        # Deterministic row ordering switches to the world solver with the same model and sizes.
        other = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=80, njmax_nnz=384)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
            m.opt.deterministic = mjw.DeterminismType.CONSTRAINT
            mjw.step(m, d, other)
        self.assertTrue(out.island_order)
        self.assertFalse(other.island_order)
        self.assertLen({id(s.context) for _, s in diff.recorded_states(tape)}, 2)
        tape.zero()
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel), other.qvel: wp.full_like(other.qvel, -1.0)})
        np.testing.assert_allclose(d.qvel.grad.numpy(), 0.0, atol=1e-5)

    @parameterized.product(
        nworld=(1, 2),
        integration=(("Euler", "dense"), ("implicitfast", "sparse")),
        contact=(("pyramidal", 3), ("elliptic", 3), ("elliptic", 4), ("elliptic", 6)),
    )
    def test_contact_velocity(self, nworld, integration, contact):
        """Contact velocity gradients match native finite differences across friction cones."""
        integrator, jacobian = integration
        cone, condim = contact
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" integrator="{integrator}" cone="{cone}" jacobian="{jacobian}"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" friction=".6 .02 .03" condim="{condim}"/>
          <body pos="0 0 .19">
            <freejoint/>
            <geom type="sphere" size=".2" mass="1" friction=".6 .02 .03" condim="{condim}"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=2,
            njmax=8,
        )
        d.qvel.assign(
            np.array([[0.6, 0.2, -0.3, 0.1, 0.2, 0.3], [-0.4, 0.3, -0.2, -0.2, 0.1, -0.1]], np.float32)[:nworld]
        )
        self._check_gradient(mjm, m, d, "qvel")

    @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
    def test_contact_position(self, nworld, cone):
        """Contacts between siblings and across free roots both contribute to the position VJP."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" cone="{cone}" iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <inertial pos=".02 0 .04" mass="2" diaginertia=".2 .3 .4"/>
            <body pos="0 .2 0">
              <joint axis="0 0 1"/>
              <geom pos="0 -.2 0" size=".2" mass="1"/>
            </body>
            <body pos=".37 -.1 .02">
              <joint axis="0 0 1"/>
              <geom pos="0 .2 0" size=".2" mass="1"/>
            </body>
          </body>
          <body pos=".73 .02 1.13">
            <freejoint/>
            <geom pos=".01 .01 -.01" size=".2" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        d.qvel.assign(np.random.default_rng(31).normal(0.0, 0.2, size=(nworld, m.nv)).astype(np.float32))
        out = self._check_gradient(mjm, m, d, "qpos")
        self.assertEqual(out.nacon.numpy()[0], 2 * nworld)

    @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
    def test_contact_scratch_reuse(self, nworld, cone):
        """Replay with active, separating and missing contacts and poisoned capacity tails."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" cone="{cone}"/>
        <worldbody>
          <body mocap="true" pos="2 0 0"><site/></body>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09"><joint type="slide"/><geom size=".1" mass="1"/></body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=8,
            njmax=16,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        (bc,) = (s.context for _, s in diff.recorded_states(tape))
        seed = wp.array(np.array([[1.0], [-0.5]], np.float32)[:nworld])

        def run():
            mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                run()
        for height, velocity in ((0.0, -0.2), (0.0, 2.0), (0.1, 0.0), (0.0, -0.2)):
            d.qpos.assign(np.array([[height], [0.1 - height]], np.float32)[:nworld])
            d.qvel.assign(np.array([[velocity], [-0.1]], np.float32)[:nworld])
            for buf in (bc.adj_contact_pos, bc.adj_contact_frame, bc.adj_efc_pos):
                buf.fill_(wp.nan)
            if wp.get_device().is_cuda:
                wp.capture_launch(capture.graph)
            else:
                run()
            count = out.nacon.numpy()[0]
            self.assertEqual(count, int(height == 0.0) if nworld == 1 else 1)
            for buf in (bc.adj_contact_pos, bc.adj_contact_frame):
                self.assertTrue(np.isfinite(buf.numpy()[:count]).all())
                self.assertTrue(np.isnan(buf.numpy()[count:]).all())
            if velocity > 0:
                self.assertEqual(bc.adj_efc_pos.numpy()[0, out.contact.efc_address.numpy()[0, 0]], 0.0)
            self.assertTrue(np.isfinite(d.qpos.grad.numpy()).all())
            self.assertTrue(np.isfinite(d.qvel.grad.numpy()).all())
            if nworld == 2:
                self.assertFalse(np.allclose(*d.qvel.grad.numpy()))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), unsupported_collision=(False, True))
    def test_joint_equality(self, nworld, integrator, unsupported_collision):
        """Joint equality gradients match native finite differences."""
        collision = 'contype="1" conaffinity="1"' if unsupported_collision else 'contype="0" conaffinity="0"'
        first_geom, second_geom = ("capsule", "cylinder") if unsupported_collision else ("sphere", "sphere")
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" integrator="{integrator}" gravity="0 0 0"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint name="j0" type="slide"/>
            <geom type="{first_geom}" size=".1 .2" mass="1" {collision}/>
          </body>
          <body pos="1 0 0">
            <joint name="j1" type="slide"/>
            <geom type="{second_geom}" size=".1 .2" mass="1.4" {collision}/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="j0" joint2="j1" polycoef="0 .8 .2 0 0"/>
        </equality>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=2,
        )
        d.qpos.assign(np.array([[0.2, -0.1], [-0.1, 0.3]], np.float32)[:nworld])
        d.qvel.assign(np.array([[0.3, -0.2], [-0.4, 0.2]], np.float32)[:nworld])
        # Unsupported contact pairs cannot participate when contact capacity is zero.
        self.assertEqual(d.naconmax, 0)
        self.assertGreater(d.njmax, 0)
        self._check_gradient(mjm, m, d, "qpos")

    @parameterized.parameters(1, 2)
    def test_ball_limit(self, nworld):
        """Ball joint limit gradients match native finite differences."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <compiler angle="radian"/>
        <option timestep=".005" solver="Newton" jacobian="sparse"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint type="ball" limited="true" range="0 .4" damping=".1"/>
            <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=2,
        )
        qpos = d.qpos.numpy()
        for world in range(nworld):
            rotation = qpos[world].astype(float)
            mujoco.mju_quatIntegrate(rotation, np.array([0.3, -0.4, 0.5]), 0.65 + 0.1 * world)
            qpos[world] = rotation
        d.qpos.assign(qpos)
        d.qvel.assign(np.array([[0.3, -0.2, 0.4], [-0.2, 0.4, -0.3]], np.float32)[:nworld])
        for field in ("qpos", "qvel"):
            self._check_gradient(mjm, m, d, field)

    @parameterized.parameters(1, 2)
    def test_dof_friction(self, nworld):
        """State gradients through DOF friction match native finite differences."""
        mjm, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option timestep=".005" solver="Newton" jacobian="dense"
                gravity="0 0 0" iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint type="slide" frictionloss="1"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body pos="1 0 0">
            <joint type="slide" frictionloss=".5"/>
            <geom size=".1" mass="1.4" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=2,
        )
        d.qvel.assign(np.array([[0.0005, 0.5], [-0.0003, -0.7]], np.float32)[:nworld])
        self._check_gradient(mjm, m, d, "qvel")
        qvel = d.qvel.numpy()
        # Check the native active set: one quadratic (sticking) row and one saturated row.
        for world in range(nworld):
            native = mujoco.MjData(mjm)
            native.qvel[:] = qvel[world]
            mujoco.mj_step(mjm, native)
            self.assertEqual(native.efc_state[0], mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
            self.assertNotEqual(native.efc_state[1], mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)

    @parameterized.product(
        layout=((1, 1, "dense"), (2, 1, "sparse"), (2, 2, "dense")),
        case=("limit", "friction_stick", "friction_slide", "equality", "geom_friction", "pair_friction"),
    )
    def test_constraint_parameters(self, layout, case):
        """Compare shared and per-world constraint parameters against CPU step perturbations."""
        nworld, model_worlds, jacobian = layout
        fields = {
            "limit": ("jnt_solref", "jnt_solimp"),
            "friction_stick": ("dof_solref", "dof_solimp"),
            "friction_slide": ("dof_frictionloss",),
            "equality": ("eq_solref", "eq_solimp"),
            "geom_friction": ("geom_friction",),
            "pair_friction": ("pair_friction",),
        }[case]
        contact = case.endswith("_friction")
        joint = "<freejoint/>" if contact else '<joint name="j0" type="slide" limited="true" range="-.1 .1"/>'
        pair = (
            '<pair geom1="floor" geom2="ball" condim="6" friction=".6 .4 .03 .02 .01"/>'
            if case == "pair_friction"
            else ""
        )
        equality = '<joint joint1="j0" joint2="j1" polycoef="0 .8 .2 0 0" solref=".03 1" solimp=".7 .9 .05 .4 2"/>'
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" cone="elliptic" jacobian="{jacobian}"
                gravity="0 0 {0 if case.startswith("friction") else -9.81}"
                iterations="100" tolerance="1e-12"/>
        <default>
          <joint solreflimit=".03 1" solimplimit=".7 .9 .05 .4 2"
                 solreffriction=".03 1" solimpfriction=".7 .9 .05 .4 2"
                 frictionloss="{1 if case.startswith("friction") else 0}"/>
        </default>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 .1" friction=".8 .02 .04" condim="6"
                contype="{int(contact)}" conaffinity="{int(contact)}"/>
          <body pos="0 0 .19">
            {joint}
            <geom name="ball" size=".2" mass="1" friction=".6 .05 .02" condim="6"
                  contype="{int(contact)}" conaffinity="{int(contact)}"/>
          </body>
          <body pos="1 0 0">
            <joint name="j1" type="slide"/>
            <geom size=".1" mass="1.4" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <contact>{pair}</contact>
        <equality>{equality if case == "equality" else ""}</equality>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=2 if contact else 0,
            njmax=12,
            batch_sizes=dict.fromkeys(fields, model_worlds),
        )
        qpos = d.qpos.numpy().copy()
        if case == "limit":
            qpos[:, 0] = [0.115, -0.135][:nworld]
        elif case == "equality":
            qpos[:] = np.array([[0.03, 0.02], [-0.025, 0.01]])[:nworld]
        elif contact and nworld == 2:
            qpos[1, 2] -= 0.004
        d.qpos.assign(qpos)
        qvel = np.linspace(0.2, 0.8, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
        if case == "friction_stick":
            qvel *= 0.001
        d.qvel.assign(qvel)
        for name in fields:
            field = vars(m)[name]
            if model_worlds == 2:
                values = field.numpy()
                values[1] *= 1.03
                field.assign(values)
            field.requires_grad = True
        seed = np.linspace(-0.3, 0.7, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
        out = mjw.make_data(mjm, nworld=nworld, naconmax=d.naconmax, njmax=d.njmax)
        out.qvel.fill_(wp.inf)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        for name in fields:
            vars(m)[name].grad.fill_(0.125)
        tape.backward(grads={out.qvel: wp.array(seed)})
        parameters = {name: vars(m)[name].numpy().astype(float) for name in fields}

        next_qvel = out.qvel.numpy()

        def reference(check_forward=False):
            loss = 0.0
            for world in range(nworld):
                for name in fields:
                    getattr(mjm, name)[:] = parameters[name][world % model_worlds]
                native = mujoco.MjData(mjm)
                native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
                mujoco.mj_step(mjm, native)
                self.assertGreater(native.nefc, 0)
                if check_forward:
                    np.testing.assert_allclose(next_qvel[world], native.qvel, rtol=5e-5 if contact else 1e-5, atol=1e-5)
                loss += seed[world] @ native.qvel
            return loss

        reference(check_forward=True)
        for name in fields:
            expected = np.zeros_like(parameters[name])
            for index in np.ndindex(expected.shape):
                original = parameters[name][index]
                values = []
                for sign in (-1, 1):
                    parameters[name][index] = original + sign * 1e-6
                    values.append(reference())
                parameters[name][index] = original
                expected[index] = (values[1] - values[0]) / 2e-6
            self.assertGreater(np.linalg.norm(expected), 1e-7, msg=name)
            np.testing.assert_allclose(vars(m)[name].grad.numpy() - 0.125, expected, rtol=2e-4, atol=1e-5, err_msg=name)

    @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"), separate=(False, True))
    def test_contact_chains(self, nworld, cone, separate):
        """Include self-contact and contact with either a fixed object or another free body."""
        if separate:
            other = """
        <body pos=".9 -.02 .03"><freejoint/><geom pos=".011 .01 0"/></body>
        <body pos="1.1 0 0"><freejoint/><geom/></body>
      """
            base = ""
        else:
            other = '<geom pos=".9 -.02 .03"/>'
            base = '<body pos="1.09 0 0"><joint type="slide" axis="1 0 0"/><geom/></body>'
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option cone="{cone}" jacobian="sparse" gravity="0 0 0"/>
        <default><geom type="sphere" size=".1" mass=".7" condim="6"/></default>
        <worldbody>
          <body euler="{"13 10 20" if separate else "0 0 0"}">
            <freejoint/>
            <geom contype="0" conaffinity="0"/>
            <body pos="-.1 0 0"><joint type="{"ball" if separate else "hinge"}"/><geom pos=".007 .02 .01"/></body>
            <body pos=".1 0 0"><joint axis="0 1 0"/><geom pos="-.004 0 -.01"/></body>
            {base}
          </body>
          {other}
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=8,
            njmax=48,
        )
        rng = np.random.default_rng(438)
        qpos = d.qpos.numpy().astype(float)
        qvel = rng.normal(scale=0.02, size=d.qvel.shape).astype(np.float32)
        for x in qpos:
            mujoco.mj_integratePos(mjm, x, rng.normal(size=m.nv), 1e-3)
        d.qpos.assign(qpos.astype(np.float32))
        d.qvel.assign(qvel)
        mjw.forward(m, d)
        self.assertEqual(d.nacon.numpy()[0], 2 * nworld)
        qpos = d.qpos.numpy().astype(float)
        qacc = rng.normal(size=d.qacc.shape).astype(np.float32)
        d.qacc.assign(qacc)
        bc = io_bwd.create_context(m, d)
        io_bwd.reset(m, bc)
        state = io_bwd.solver_data(d, bc)
        solver_bwd._prepare_rows(m, state, bc)
        seed = rng.normal(size=d.qvel.shape).astype(np.float32)
        bc.lam.assign(seed)
        constraint_bwd.constraint_backward(m, state, bc)
        aq, av = bc.res_qpos.numpy(), bc.res_qvel.numpy()
        # Use identical geometry constants in both models. Float32 rounding of
        # offsets changes the penetration and the small torque about the base.
        # MuJoCo evaluates the perturbed poses and inverse dynamics in double.
        mjm.body_pos[:] = m.body_pos.numpy()[0]
        mjm.geom_pos[:] = m.geom_pos.numpy()[0]
        mjm.geom_size[:] = m.geom_size.numpy()[0]
        for w in range(nworld):
            for velocity in (False, True):
                for direction in np.eye(m.nv):
                    values, positions = [], []
                    for sign in (-1, 1):
                        mjd.qpos[:], mjd.qvel[:], mjd.qacc[:] = qpos[w], qvel[w], qacc[w]
                        if velocity:
                            mjd.qvel[:] += sign * 1e-6 * direction
                        else:
                            mujoco.mj_integratePos(mjm, mjd.qpos, direction, sign * 1e-6)
                        positions.append(mjd.qpos.copy())
                        mujoco.mj_inverse(mjm, mjd)
                        values.append(-seed[w] @ mjd.qfrc_constraint)
                    actual = av[w] @ direction if velocity else aq[w] @ ((positions[1] - positions[0]) / 2e-6)
                    np.testing.assert_allclose(actual, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=2e-4)
        if nworld == 2:
            self.assertFalse(np.allclose(*aq))

    @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"), integrator=("Euler", "implicitfast"))
    def test_free_base_quaternion_scale(self, nworld, cone, integrator):
        """Rescaling a free joint quaternion preserves contact motion and rescales its gradient."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option timestep=".004" cone="{cone}" integrator="{integrator}" iterations="40" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .095">
            <freejoint/>
            <geom size=".1" mass=".5"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=2,
            njmax=8,
        )
        out = mjw.make_data(mjm, nworld=nworld, nconmax=2, njmax=8)
        qpos = d.qpos.numpy().copy()
        qpos[:, 3:7] = 0.5
        qvel = np.array([[0.12, 0.03, -0.45, 0.8, 0.73, 0.03], [-0.2, 0.1, -0.3, 0.25, -0.6, 0.1]], np.float32)[:nworld]
        d.qpos.assign(qpos)
        d.qvel.assign(qvel)
        seed = wp.array(np.tile(np.array([0.3, -0.2, 0.04, 0.05, -0.27, 0.11], np.float32), (nworld, 1)))

        def run():
            with wp.Tape() as tape:
                mjw.step(m, d, out)
            tape.zero()
            tape.backward(grads={out.qvel: seed})

        run()
        dq, dv = d.qpos.grad.numpy().copy(), d.qvel.grad.numpy().copy()
        self.assertGreater(np.linalg.norm(dq[:, 3:7]), 1e-4)
        if d.qpos.device.is_cuda:
            with wp.ScopedCapture() as capture:
                run()

        scale = np.array([2.0, -0.5], np.float32)[:nworld, None]
        qpos[:, 3:7] *= scale
        d.qpos.assign(qpos)
        out.qvel.fill_(wp.inf)
        if d.qpos.device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            run()
        for w in range(nworld):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:], mjd.qvel[:] = qpos[w], qvel[w]
            mujoco.mj_step(mjm, mjd)
            self.assertGreater(mjd.nefc, 0)
            np.testing.assert_allclose(out.qvel.numpy()[w], mjd.qvel, rtol=1e-5, atol=1e-5)
        # For L(s*q) = L(q), the chain rule gives s * grad L(s*q) = grad L(q).
        grad = d.qpos.grad.numpy().copy()
        grad[:, 3:7] *= scale
        np.testing.assert_allclose(grad, dq, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(d.qvel.grad.numpy(), dv, rtol=1e-5, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*grad))

    @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"), layout=("dense", "sparse"))
    def test_frozen_solution(self, nworld, cone, layout):
        """Differentiate -lambda.T @ qfrc_constraint at a fixed acceleration."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option cone="{cone}" jacobian="{layout}" solver="Newton" iterations="50" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint type="slide" axis="0 0 1"/>
            <joint axis="0 1 0" frictionloss=".3"/>
            <geom size=".1" pos=".02 0 0" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        d.qvel.assign(np.array([[-0.2, 0.5], [0.3, -0.2]], np.float32)[:nworld])
        mjw.forward(m, d)
        bc = io_bwd.create_context(m, d)
        state = io_bwd.solver_data(d, bc)
        solver_bwd._prepare_rows(m, state, bc)
        seed = np.random.default_rng(5).normal(size=d.qvel.shape).astype(np.float32)
        bc.lam.assign(seed)
        io_bwd.reset(m, bc)
        constraint_bwd.constraint_backward(m, state, bc)
        qpos, qvel, qacc = d.qpos.numpy(), d.qvel.numpy(), d.qacc.numpy()
        for name, field in (("qpos", bc.res_qpos), ("qvel", bc.res_qvel)):
            actual = field.numpy()
            for w in range(nworld):
                for i in range(m.nv):
                    values = []
                    for sign in (-1, 1):
                        mjd.qpos[:], mjd.qvel[:], mjd.qacc[:] = qpos[w], qvel[w], qacc[w]
                        getattr(mjd, name)[i] += sign * 1e-6
                        mujoco.mj_inverse(mjm, mjd)
                        values.append(-seed[w] @ mjd.qfrc_constraint)
                    np.testing.assert_allclose(actual[w, i], (values[1] - values[0]) / 2e-6, atol=1e-4, rtol=1e-5)
            if nworld == 2:
                self.assertFalse(np.allclose(*actual))

    @parameterized.product(
        nworld=(1, 2),
        cone=("pyramidal", "elliptic"),
        integrator=("Euler", "implicitfast"),
        storage=(
            ("sparse", "full"),
            ("sparse", "compact"),
            ("sparse", "replay"),
            ("sparse", "retain_dynamics"),
            ("dense", "full"),
            ("dense", "replay"),
            ("dense", "retain_dynamics"),
        ),
    )
    def test_contact_rollout(self, nworld, cone, integrator, storage):
        """Differentiate a held servo and loaded sliding contact across four substeps."""
        jacobian, layout = storage
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option cone="{cone}" integrator="{integrator}" jacobian="{jacobian}" timestep=".002"
                iterations="100" ls_iterations="100" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" friction=".6 .005 .0001"/>
          <body pos="0 0 .096">
            <joint name="x" type="slide" axis="1 0 0" damping=".2"/>
            <joint type="slide" damping=".3" stiffness=".4"/>
            <geom size=".1" mass=".5" friction=".5 .005 .0001"/>
            <site pos="0 0 .1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="x" kp="12" kv=".7"/>
        </actuator>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        state = np.array(
            [[0.04, 0, 0.11, -0.03, 0.16, 0.04, 0.1], [-0.12, 0.001, -0.06, -0.08, -0.2, -0.07, 0.14]], np.float32
        )[:nworld]
        inputs = d.qpos, d.qvel, d.ctrl, d.qfrc_applied
        for a, v in zip(inputs, np.split(state, [2, 4, 5], axis=1), strict=True):
            a.assign(v.copy())
        seed = np.array([[0.13, -0.27, 0.19, 0.38], [-0.11, 0.18, -0.21, 0.08]], np.float32)[:nworld]
        states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16) for _ in range(4)]
        share_jacobian = layout == "compact" and solver_bwd.use_tiled_solve(m, d)
        if share_jacobian:
            # Exercise the same partial storage as a compact rollout, including contact scratch.
            fields, rows, contacts = io_bwd.compact_fields(m, forward_bwd._model_info(m))

            def keep(work, current, names):
                return dataclasses.replace(work, **{k: getattr(current, k) for k in names})

            first, third = states[1], states[3]
            states[3] = dataclasses.replace(
                keep(first, third, fields),
                efc=keep(first.efc, third.efc, rows),
                contact=keep(first.contact, third.contact, contacts),
            )
        elif layout in ("replay", "retain_dynamics"):
            # Steps one and three reuse the constraint workspace. Retaining dynamics
            # skips the corresponding forward stages when reconstructing the rows.
            fields = BackwardFields.STEP_SAVED
            if layout == "retain_dynamics":
                fields += (*BackwardFields.STEP_OPTIONAL, "contact")
            states[3] = dataclasses.replace(states[1], **{name: getattr(states[3], name) for name in fields})
        for out in states[1:]:
            if jacobian == "sparse" and layout != "compact":
                out.ctrl = d.ctrl
                out.qfrc_applied = d.qfrc_applied
                out.xfrc_applied = d.xfrc_applied
        with wp.Tape() as tape:
            for src, dst in pairwise(states):
                mjw.step(m, src, dst)
            if layout == "compact":
                contexts = set()
                for index, step in diff.recorded_states(tape):
                    contexts.add(id(step.context))
                    self.assertFalse(step.replay_poses)
                    self.assertEqual(step.compact, share_jacobian and index in (0, 2))
                self.assertLen(contexts, 1)
            mjw.fwd_kinematics(m, states[-1])
        d = states[-1]
        self.assertEqual(int(d.nacon.numpy()[0]), nworld)
        grads = {a: wp.array(x.copy()) for a, x in zip((d.qpos, d.qvel), np.split(seed, 2, axis=1), strict=True)}
        tape.backward(grads=grads)
        actual = np.column_stack([a.grad.numpy() for a in inputs])
        if layout != "full":
            if share_jacobian:
                # Append an unseeded step sharing the entire constraint workspace of
                # step one. Its replay must remember the scratch overwritten by step three.
                extra = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16)
                fields = (*BackwardFields.STEP_SAVED, *BackwardFields.STEP_OPTIONAL, "contact")
                with tape:
                    mjw.step(m, d, keep(states[1], extra, fields))
                first = next(step for index, step in diff.recorded_states(tape) if index == 0)
                self.assertFalse(first.compact)
                self.assertIn("geom_xpos", first.shared_fields)
                states[1].contact.solref.fill_(wp.vec2(wp.nan))
            for a in inputs:
                a.grad.fill_(wp.inf)
            if d.qpos.device.is_cuda:
                with wp.ScopedCapture() as capture:
                    tape.zero()
                    tape.backward(grads=grads)
                wp.capture_launch(capture.graph)
            else:
                tape.zero()
                tape.backward(grads=grads)
            np.testing.assert_allclose(np.column_stack([a.grad.numpy() for a in inputs]), actual, rtol=1e-5, atol=1e-6)
        result = np.column_stack([d.qpos.numpy(), d.qvel.numpy()])

        def evolve(x):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:], mjd.qfrc_applied[:] = np.split(x, [2, 4, 5])
            mujoco.mj_step(mjm, mjd, nstep=4)
            return np.concatenate([mjd.qpos, mjd.qvel])

        for w in range(nworld):
            x = state[w].astype(float)
            np.testing.assert_allclose(result[w], evolve(x), atol=1e-5, rtol=1e-5)
            reference = [seed[w] @ (evolve(x + h) - evolve(x - h)) / 2e-6 for h in np.eye(7) * 1e-6]
            np.testing.assert_allclose(actual[w], reference, rtol=1e-4, atol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.parameters(1, 2)
    def test_saved_contact_inputs(self, nworld):
        """Moving a mocap object after a taped step preserves its original moment arm."""
        mjm, mjd, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option gravity="0 0 0" jacobian="sparse" tolerance="1e-12" iterations="80"/>
        <worldbody>
          <body mocap="true" pos="0 0 .5">
            <geom size=".1" pos=".04 .02 .01"/>
          </body>
          <body pos=".23 .04 .51">
            <joint type="slide" axis="1 0 0" frictionloss=".03"/>
            <geom size=".1" mass=".4"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        vel = np.array([[0.001], [-0.002]], np.float32)[:nworld]
        d.qvel.assign(vel)
        origin = d.mocap_pos.numpy().copy()
        if nworld == 2:
            origin[1, 0, 1] += 0.005
            d.mocap_pos.assign(origin)
        out = mjw.make_data(mjm, nworld=nworld, naconmax=d.naconmax, njmax=d.njmax)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        self.assertEqual(int(out.nacon.numpy()[0]), nworld)
        _, step = next(diff.recorded_states(tape))
        self.assertNotEqual(d.dof_frictionadr.ptr, step.d_bwd.dof_frictionadr.ptr)
        # Rebinding a nested field must leave the recorded Jacobian and contacts intact.
        out.efc.J = wp.zeros_like(out.efc.J)
        out.contact.pos = wp.zeros_like(out.contact.pos)
        d.mocap_pos.fill_(wp.vec3(0.3, 0.2, 0.1))
        d.dof_frictionadr.fill_(-1)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        position = d.mocap_pos.grad.numpy()[:, 0]
        orientation = d.mocap_quat.grad.numpy()[:, 0]
        for w in range(nworld):
            for rotational in (False, True):
                for direction in np.eye(3):
                    values, rotations = [], []
                    for h in (-1.0e-6, 1.0e-6):
                        mujoco.mj_resetData(mjm, mjd)
                        mjd.qvel[:] = vel[w]
                        mjd.mocap_pos[:] = origin[w]
                        if rotational:
                            mujoco.mju_quatIntegrate(mjd.mocap_quat[0], direction, h)
                        else:
                            mjd.mocap_pos[0] += direction * h
                        rotations.append(mjd.mocap_quat[0].copy())
                        mujoco.mj_step(mjm, mjd)
                        values.append(mjd.qvel[0])
                    actual = (
                        orientation[w] @ ((rotations[1] - rotations[0]) / 2e-6)
                        if rotational
                        else position[w] @ direction
                    )
                    np.testing.assert_allclose(actual, (values[1] - values[0]) / 2e-6, atol=1.0e-5, rtol=1.0e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*orientation))


if __name__ == "__main__":
    wp.init()
    absltest.main()
