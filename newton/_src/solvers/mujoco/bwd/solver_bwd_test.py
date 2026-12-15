# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Tests for constraint solver adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest, parameterized
from mujoco_warp import test_data
from mujoco_warp._src import solver
from mujoco_warp._src.types import SolverContext

from . import forward_bwd, io_bwd, mjw, solver_bwd


class SolverTest(parameterized.TestCase):
    """Adjoint Hessian solves preserve padded and sparse layouts."""

    @parameterized.product(nworld=(1, 2), capacity=(0, 8), jacobian=("dense", "sparse"))
    def test_mass_and_contact(self, nworld, capacity, jacobian):
        """The same solve handles a free world and a world with a coupled contact row."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option solver="Newton" cone="pyramidal" jacobian="{jacobian}">
          <flag contact="{"enable" if capacity else "disable"}"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <body pos=".1 .2 .09">
            <freejoint/>
            <inertial pos=".05 .02 .03" mass="1.2" diaginertia=".1 .2 .2"/>
            <geom size=".1" condim="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            njmax=capacity,
            nconmax=capacity,
        )
        if nworld == 2:
            qpos = d.qpos.numpy().copy()
            qpos[1, 2] += 1.0
            d.qpos.assign(qpos)
        mjw.forward(m, d)
        forces = d.efc.force.numpy().copy()
        states = d.efc.state.numpy().copy()
        bc = io_bwd.create_context(m, d)
        replay = io_bwd.solver_data(d, bc)
        rhs = np.random.default_rng(42).normal(size=d.qvel.shape).astype(np.float32)
        bc.lam.fill_(wp.nan)
        solver_bwd.solve_backward(m, replay, wp.array(rhs), bc)
        actual = bc.lam.numpy()
        for w in range(nworld):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:] = d.qpos.numpy()[w]
            mujoco.mj_forward(mjm, mjd)
            h = np.empty((m.nv, m.nv))
            mujoco.mj_fullM(mjm, mjd, h)
            if capacity and w == 0:
                self.assertEqual(mjd.nefc, 1)
                j = mjd.efc_J.reshape(1, m.nv)
                h += j.T @ (mjd.efc_D[:, None] * j)
            np.testing.assert_allclose(actual[w], np.linalg.solve(h, rhs[w]), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(d.efc.force.numpy(), forces)
        np.testing.assert_array_equal(d.efc.state.numpy(), states)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    @parameterized.product(
        nworld=(1, 2),
        layout=(
            (4, "dense", "elliptic"),
            (4, "sparse", "elliptic"),
            (4, "sparse", "pyramidal"),
            (19, "sparse", "pyramidal"),
            (33, "sparse", "pyramidal"),
            (40, "sparse", "pyramidal"),
            (60, "dense", "elliptic"),
            (64, "sparse", "elliptic"),
            (129, "sparse", "elliptic"),
        ),
    )
    def test_solve_backward(self, nworld, layout):
        """The adjoint solve handles padding, sparse layouts, and reused workspaces."""
        nv, jacobian, cone = layout
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option solver="Newton" cone="{cone}" jacobian="{jacobian}" gravity="0 0 0"/>
        <worldbody>
          <replicate count="{nv}" offset=".2 0 0">
            <body>
              <joint type="slide" axis="1 0 0" armature=".2" frictionloss="1"/>
              <geom size=".05" mass="1" contype="0" conaffinity="0"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=nv,
        )
        qvel = np.zeros((nworld, nv), np.float32)
        if nworld == 2:
            qvel[1, ::2] = 0.1
        d.qvel.assign(qvel)
        mjw.forward(m, d)
        diagonal = []
        for velocity in qvel:
            mujoco.mj_resetData(mjm, mjd)
            mjd.qvel[:] = velocity
            mujoco.mj_forward(mjm, mjd)
            self.assertEqual(mjd.nefc, nv)
            quadratic = mjd.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
            diagonal.append(1.2 + mjd.efc_D * quadratic)
        diagonal = np.stack(diagonal)
        bc = io_bwd.create_context(m, d)
        if not solver_bwd.use_tiled_solve(m, d):
            self.assertIs(bc.lam, bc.solver_ctx.search)
        replay = io_bwd.solver_data(d, bc)
        rhs = np.tile(np.linspace(-0.3, 0.7, nv, dtype=np.float32), (nworld, 1))
        if nworld == 2:
            rhs[1] *= -2
        for scale in (1.0, -0.5):
            bc.solver_ctx.done.fill_(True)
            if isinstance(bc.solver_ctx, SolverContext):
                bc.solver_ctx.grad.fill_(wp.nan)
            bc.lam.fill_(wp.inf)
            solver_bwd.solve_backward(m, replay, wp.array(scale * rhs, dtype=float), bc)
            actual = bc.lam.numpy()
            np.testing.assert_allclose(actual, scale * rhs / diagonal, rtol=1e-5, atol=1e-5)
            if nworld == 2:
                self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), nv=(32, 40))
    def test_articulated_mass(self, nworld, nv):
        """A fully coupled chain spans multiple batches of packed inertia entries."""
        link = """
      <body pos=".04 0 .02">
        <joint axis="0 1 0" damping=".6" armature=".5" frictionloss="1"/>
        <geom size=".015" mass=".05" contype="0" conaffinity="0"/>
    """
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="implicitfast" jacobian="sparse" gravity="0 0 0">
          <flag island="disable"/>
        </option>
        <worldbody>{link * nv}{"</body>" * nv}</worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=nv,
        )
        rng = np.random.default_rng(7)
        qpos = rng.normal(size=d.qpos.shape, scale=0.15).astype(np.float32)
        seed = rng.normal(size=d.qvel.shape).astype(np.float32)
        direct = rng.normal(size=d.qacc.shape, scale=0.01).astype(np.float32)
        d.qpos.assign(qpos)
        out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=nv)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.array(seed), out.qacc: wp.array(direct)})
        self.assertGreater(m.nC, 512)
        actual = d.qfrc_applied.grad.numpy()
        for w in range(nworld):
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:] = qpos[w]
            mujoco.mj_forward(mjm, mjd)
            self.assertEqual(mjd.nefc, nv)
            np.testing.assert_array_equal(mjd.efc_state, mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
            mass = np.empty((nv, nv))
            mujoco.mj_fullM(mjm, mjd, mass)
            # Each friction row has unit Jacobian and is in the quadratic region.
            h = mjm.opt.timestep
            Q = mass + h * np.diag(mjm.dof_damping)
            H = mass + np.diag(mjd.efc_D)
            y = np.linalg.solve(Q.T, h * seed[w].astype(float))
            expected = np.linalg.solve(H, mass.T @ y + direct[w])
            np.testing.assert_allclose(actual[w], expected, rtol=1e-5, atol=1e-7)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))

    def _check_compact_solve(self, m, d, rhs, bc):
        """The saved row inputs suffice even when every shared column is overwritten."""
        bc.model_info = forward_bwd._model_info(m)
        rows = bc.solver_ctx.Jaref, d.efc.force, d.efc.state
        target = [a.numpy().copy() for a in rows]
        lam = bc.lam.numpy().copy()
        for a in (d.efc.J, d.efc.vel, d.efc.frictionloss, d.efc.pos, d.efc.margin, bc.lam):
            a.fill_(wp.nan)
        for a in (d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind):
            a.zero_()
        for a in rows:
            a.fill_(-123)
        solver_bwd.noncontact_jacobian(m, d)
        solver_bwd._tiled_solve(m, d, rhs, bc, assemble_jacobian=True)
        np.testing.assert_allclose(bc.lam.numpy(), lam, rtol=1e-5, atol=1e-5)
        counts = np.minimum(d.nefc.numpy(), d.njmax)
        for array, expected in zip(rows, target, strict=True):
            actual = array.numpy()
            for w, n in enumerate(counts):
                np.testing.assert_array_equal(actual[w, :n], expected[w, :n])

    @parameterized.parameters(
        ("free", "hinge", True),
        ("free", "slide", True),
        ("free", "ball", False),
        ("free", "free", False),
        ("hinge", "free", False),
    )
    def test_compact_joint_layout(self, first, second, free_then_scalar):
        """The free-joint column split depends on joint order, even across separate moving trees."""
        _, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option jacobian="sparse" cone="pyramidal">
          <flag island="disable"/>
        </option>
        <worldbody>
          <body>
            <joint type="{first}"/>
            <geom size=".1" mass="1"/>
          </body>
          <body pos=".19 0 0">
            <joint type="{second}"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=1,
            nconmax=2,
            njmax=8,
            qvel_noise=0.1,
        )
        self.assertEqual(m.ntree, 2)
        self.assertEqual(forward_bwd._model_info(m).free_then_scalar, free_then_scalar)
        mjw.forward(m, d)
        self.assertGreater(d.nefc.numpy()[0], 0)
        bc = io_bwd.create_context(m, d)
        state = io_bwd.solver_data(d, bc)
        rhs = wp.array(np.random.default_rng(19).normal(size=d.qvel.shape).astype(np.float32))
        solver_bwd._tiled_solve(m, state, rhs, bc)
        self._check_compact_solve(m, state, rhs, bc)

    @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
    def test_compact_free_base(self, nworld, cone):
        """A two-sided limit can leave too few rows for a free-base contact."""
        capacity = 2 + (6 if cone == "pyramidal" else 4)
        _, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <compiler angle="radian"/>
        <option cone="{cone}" jacobian="sparse">
          <flag island="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="4"/>
          <body pos="0 0 .2">
            <freejoint/>
            <inertial pos=".01 .02 0" mass="1" diaginertia=".1 .2 .2"/>
            <body>
              <joint axis="0 1 0" armature=".1" frictionloss=".1" range="-.01 .01" margin=".03"/>
              <geom pos=".1 0 0" size=".1" mass=".3" condim="4"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            qvel_noise=0.1,
            nconmax=2,
            njmax=capacity,
        )
        m.opt.warn_overflow &= ~int(mjw.OverflowType.NEFC)
        qpos = d.qpos.numpy().copy()
        qpos[:, 2] = 0.095
        qpos[:, 7] = [0.08, 0.005][:nworld]
        d.qpos.assign(qpos)
        mjw.forward(m, d)
        np.testing.assert_array_equal(d.nefc.numpy(), [capacity, capacity + 1][:nworld])
        if nworld == 2:
            self.assertTrue(d.overflow.numpy()[1] & int(mjw.OverflowType.NEFC))
            np.testing.assert_array_equal(d.efc.type.numpy()[1, 3:], -1)
        bc = io_bwd.create_context(m, d)
        state = io_bwd.solver_data(d, bc)
        rhs = wp.array(np.random.default_rng(17).normal(size=d.qvel.shape).astype(np.float32))
        solver_bwd._tiled_solve(m, state, rhs, bc)
        self._check_compact_solve(m, state, rhs, bc)

    @parameterized.product(nworld=(1, 2), condim=(3, 4, 6))
    def test_sparse_elliptic_tiles(self, nworld, condim):
        """The middle cone uses coupled rows, including a contact across a tile boundary."""
        _, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option cone="elliptic" jacobian="sparse" solver="Newton">
          <flag island="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="0 0 .1" condim="{condim}"/>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss=".1"/>
            <geom size=".05" mass=".3"/>
          </body>
          <replicate count="6" offset=".4 0 0">
            <body pos="0 0 .098">
              <freejoint/>
              <geom size=".1" mass=".5" condim="{condim}"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            njmax=48,
            nconmax=8,
        )
        rng = np.random.default_rng(12)
        velocity = rng.normal(size=d.qvel.shape, scale=0.01).astype(np.float32)
        velocity[:, 1::6] += np.array([1.2, -1.7], np.float32)[:nworld, None]
        d.qvel.assign(velocity)
        mjw.forward(m, d)
        d.qacc.zero_()
        bc = io_bwd.create_context(m, d)
        state = io_bwd.solver_data(d, bc)
        ctx = solver.create_solver_context(m, d)
        ctx.done.zero_()
        ctx.Jaref = bc.solver_ctx.Jaref
        rhs = wp.array(rng.normal(size=d.qvel.shape).astype(np.float32))
        solver_bwd._prepare_rows(m, state, bc)
        wp.launch(solver_bwd._load_rhs, dim=(d.nworld, m.nv_pad), inputs=[m.nv, rhs], outputs=[ctx.grad])
        solver.solve_hessian(m, state, ctx)
        reference = ctx.search.numpy().copy()
        nrows = 6 * condim + 1
        np.testing.assert_array_equal(d.nefc.numpy(), nrows)
        states = state.efc.state.numpy()[:, :nrows].copy()
        self.assertTrue(np.all(states[:, 1:] == mujoco.mjtConstraintState.mjCNSTRSTATE_CONE))
        forces = state.efc.force.numpy()[:, :nrows].copy()
        bc.lam.fill_(wp.nan)
        ctx.Jaref.fill_(wp.nan)
        state.efc.force.fill_(wp.nan)
        state.efc.state.fill_(-1)
        solver_bwd._tiled_solve(m, state, rhs, bc)
        np.testing.assert_array_equal(state.efc.state.numpy()[:, :nrows], states)
        np.testing.assert_allclose(state.efc.force.numpy()[:, :nrows], forces, atol=1e-5, rtol=1e-5)
        actual = bc.lam.numpy()
        np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=1e-5)
        if nworld == 2:
            self.assertFalse(np.allclose(*actual))
        self._check_compact_solve(m, state, rhs, bc)

    @parameterized.parameters(1, 2)
    def test_sparse_pyramidal_rows(self, nworld):
        """Fused row evaluation matches the solver for equality, friction and contact rows."""
        _, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <option solver="Newton" cone="pyramidal" jacobian="sparse">
          <flag island="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint type="slide" axis="1 0 0" frictionloss=".5"/>
            <joint type="slide" name="height"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="height"/>
        </equality>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=4,
            njmax=16,
        )
        d.qvel.assign(np.array([[0.01, -0.3], [-0.5, 0.1]], np.float32)[:nworld])
        mjw.forward(m, d)
        self.assertFalse(d.island_order)
        bc = io_bwd.create_context(m, d)
        replay = io_bwd.solver_data(d, bc)
        ctx = solver.create_solver_context(m, d)
        ctx.Jaref = bc.solver_ctx.Jaref
        ctx.done.zero_()
        solver._init_jaref(m, replay, ctx)
        solver._update_efc_force(m, replay, ctx)
        arrays = (ctx.Jaref, replay.efc.force, replay.efc.state)
        expected = [a.numpy().copy() for a in arrays]
        for a in arrays:
            a.fill_(-123)
        ctx.done.fill_(True)
        solver_bwd._prepare_rows(m, replay, bc)
        np.testing.assert_array_equal(d.nefc.numpy(), 6)
        actual = [a.numpy()[:, :6] for a in arrays]
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value, reference[:, :6])
        if nworld == 2:
            self.assertFalse(np.allclose(*actual[1]))

        rhs = wp.array(np.array([[0.12, 0.34], [-0.05, 0.1]], np.float32)[:nworld])
        wp.launch(solver_bwd._load_rhs, dim=(d.nworld, m.nv_pad), inputs=[m.nv, rhs], outputs=[ctx.grad])
        ctx.done.zero_()
        solver.solve_hessian(m, replay, ctx)
        expected_lam = ctx.search.numpy().copy()
        bc.lam.fill_(wp.nan)
        for a in arrays:
            a.fill_(-123)
        solver_bwd._tiled_solve(m, replay, rhs, bc)
        np.testing.assert_allclose(bc.lam.numpy(), expected_lam, rtol=1e-5, atol=1e-5)
        for array, reference in zip(arrays, expected, strict=True):
            np.testing.assert_allclose(array.numpy()[:, :6], reference[:, :6], rtol=1e-5, atol=1e-5)
        self._check_compact_solve(m, replay, rhs, bc)

    @parameterized.parameters(1, 2)
    def test_compact_noncontact_rows(self, nworld):
        """Check both sides of a joint limit, a ball limit, nonlinear equality and tendon friction."""
        _, _, m, d = test_data.fixture(
            xml="""
      <mujoco>
        <compiler angle="radian"/>
        <option jacobian="sparse" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="ball" limited="true" range="0 .2"/>
            <geom size=".1"/>
          </body>
          <body pos="1 0 0">
            <joint name="a" type="slide" limited="true" range="-.01 .01" margin=".03"/>
            <geom size=".1"/>
          </body>
          <body pos="2 0 0">
            <joint name="b" frictionloss=".1"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed frictionloss=".1">
            <joint joint="a" coef=".8"/>
            <joint joint="b" coef="-.4"/>
          </fixed>
        </tendon>
        <equality>
          <joint joint1="a" joint2="b" polycoef=".01 .6 .4 -.2 .1"/>
        </equality>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=12,
        )
        qpos = np.array([[0.98, 0.2, 0, 0, 0.005, -0.3], [0.99, 0, -0.15, 0, -0.06, 0.2]], np.float32)[:nworld]
        qpos[:, :4] /= np.linalg.norm(qpos[:, :4], axis=1, keepdims=True)
        d.qpos.assign(qpos)
        d.qvel.assign(np.random.default_rng(39).normal(size=d.qvel.shape).astype(np.float32))
        mjw.forward(m, d)
        np.testing.assert_array_equal(d.nl.numpy(), [3, 2][:nworld])
        np.testing.assert_array_equal(d.ne.numpy(), 1)
        np.testing.assert_array_equal(d.nf.numpy(), 2)
        names = ("pos", "margin", "vel", "frictionloss", "J_rownnz", "J_rowadr", "J", "J_colind")
        expected = {k: getattr(d.efc, k).numpy().copy() for k in names}
        for name in names:
            getattr(d.efc, name).fill_(-1 if name in ("J_rownnz", "J_rowadr", "J_colind") else wp.nan)
        solver_bwd.noncontact_jacobian(m, d)
        actual = {k: getattr(d.efc, k).numpy() for k in names}
        for w, n in enumerate(d.nefc.numpy()):
            for name in ("pos", "margin", "vel", "frictionloss", "J_rownnz"):
                np.testing.assert_allclose(
                    actual[name][w, :n], expected[name][w, :n], rtol=1e-6, atol=1e-6, err_msg=name
                )
            for r in range(n):
                i, j = actual["J_rowadr"][w, r], expected["J_rowadr"][w, r]
                count = expected["J_rownnz"][w, r]
                for name in ("J", "J_colind"):
                    np.testing.assert_array_equal(
                        actual[name][w, 0, i : i + count], expected[name][w, 0, j : j + count]
                    )

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), disable_eulerdamp=(False, True))
    def test_acceleration_cotangent(self, nworld, integrator, disable_eulerdamp):
        """One multiplier gives both the force and parameter VJPs, plus the direct integration terms."""
        mjm, mjd, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="slide" damping="8"/>
            <geom size=".02" mass=".5"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=0,
            batch_sizes={"dof_armature": nworld, "dof_damping": nworld},
        )
        if disable_eulerdamp:
            m.opt.disableflags |= mjw.DisableBit.EULERDAMP
            mjm.opt.disableflags |= int(mjw.DisableBit.EULERDAMP)
        damping = np.array([[8.0], [17.0]], np.float32)[:nworld]
        m.dof_damping.assign(damping)
        m.dof_damping.requires_grad = True
        m.dof_armature.requires_grad = True
        d.qfrc_applied.fill_(1.0)
        d.qvel.fill_(0.04)
        out = mjw.make_data(mjm, nworld=nworld, naconmax=d.naconmax, njmax=d.njmax)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        dt = mjm.opt.timestep
        mass = mjm.body_mass[1]
        uses_velocity_solve = integrator == "implicitfast" or not disable_eulerdamp
        qvel, qacc = out.qvel.numpy(), out.qacc.numpy()
        for w in range(nworld):
            mjm.dof_damping[0] = damping[w, 0]
            mujoco.mj_resetData(mjm, mjd)
            mjd.qvel[0] = 0.04
            mjd.qfrc_applied[0] = 1.0
            mujoco.mj_step(mjm, mjd)
            np.testing.assert_allclose(qvel[w], mjd.qvel, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(qacc[w], mjd.qacc, rtol=1e-5, atol=1e-5)
        # Here H = M and Q * a_int = M * a = force - damping * v.
        Q = mass + (dt * damping if uses_velocity_solve else np.zeros_like(damping))
        force = 1.0 - damping * 0.04
        a, a_int = force / mass, force / Q
        for direct in (0.0, 0.25):
            tape.zero()
            tape.backward(grads={out.qvel: wp.ones_like(out.qvel), out.qacc: wp.full_like(out.qacc, direct)})
            lam = dt / Q + direct / mass
            armature_grad = -lam * a
            damping_grad = -lam * 0.04
            if uses_velocity_solve:
                armature_grad += dt / Q * (a - a_int)
                damping_grad -= dt / Q * (dt * a_int)
            actual = d.qfrc_applied.grad.numpy()
            np.testing.assert_allclose(actual, lam, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0 - damping * lam, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(m.dof_armature.grad.numpy(), armature_grad, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(m.dof_damping.grad.numpy(), damping_grad, rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(out.qacc.grad.numpy(), 0.0)
            if nworld == 2 and uses_velocity_solve:
                self.assertFalse(np.allclose(*actual))

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), njmax=(0, 8))
    def test_stiff_damping(self, nworld, integrator, njmax):
        """Recover the small mass term of a damped, coupled pair of sliders."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".005" gravity="0 0 0" jacobian="sparse"/>
        <worldbody>
          <body>
            <joint type="slide" damping="1"/>
            <geom size=".02" mass=".04"/>
            <body pos="0 0 .1">
              <joint type="slide" damping="1"/>
              <geom size=".02" mass=".02"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=njmax,
            batch_sizes={"dof_damping": nworld},
        )
        damping = np.array([[100000, 0.2], [1, 1000000]], dtype=np.float32)[:nworld]
        m.dof_damping.assign(damping)
        d.qfrc_applied.fill_(1.0)
        out = mjw.make_data(mjm, nworld=nworld, naconmax=d.naconmax, njmax=d.njmax)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})

        mass = np.array([[0.06, 0.02], [0.02, 0.02]])
        dt = mjm.opt.timestep
        for w in range(nworld):
            Q = mass + dt * np.diag(damping[w].astype(float))
            force_grad = np.linalg.solve(Q, dt * np.ones(2))
            np.testing.assert_allclose(d.qfrc_applied.grad.numpy()[w], force_grad, rtol=2e-5, atol=1e-10)
            np.testing.assert_allclose(d.qvel.grad.numpy()[w], 1 - damping[w] * force_grad, rtol=1e-5, atol=1e-6)

    @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
    def test_stiff_damping_with_friction(self, nworld, integrator):
        """The integrated velocity seeds the active friction row through M / Q."""
        mjm, _, m, d = test_data.fixture(
            xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".005" gravity="0 0 0" jacobian="sparse"/>
        <worldbody>
          <body>
            <joint type="slide" damping="1" frictionloss="3"/>
            <geom size=".02" mass=".02"/>
          </body>
        </worldbody>
      </mujoco>
      """,
            nworld=nworld,
            nconmax=0,
            njmax=1,
            batch_sizes={"dof_damping": nworld},
        )
        damping = np.array([[100000.0], [1.0]], dtype=np.float32)[:nworld]
        m.dof_damping.assign(damping)
        d.qfrc_applied.fill_(0.1)
        out = mjw.make_data(mjm, nworld=nworld, naconmax=d.naconmax, njmax=d.njmax)
        with wp.Tape() as tape:
            mjw.step(m, d, out)
        tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
        np.testing.assert_array_equal(out.nefc.numpy(), 1)
        np.testing.assert_array_equal(out.efc.state.numpy()[:, 0], mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
        mass = mjm.body_mass[1]
        dt = mjm.opt.timestep
        H = mass + out.efc.D.numpy()[:, :1]
        Q = mass + dt * damping
        np.testing.assert_allclose(d.qfrc_applied.grad.numpy(), dt * mass / (Q * H), rtol=1e-5, atol=1e-12)


if __name__ == "__main__":
    wp.init()
    absltest.main()
