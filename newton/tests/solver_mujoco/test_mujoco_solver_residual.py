# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``SOLVER_RESIDUAL`` observable of :class:`~newton.solvers.SolverMuJoCo`."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires

RESIDUAL = newton.solvers.SolverBase.ObservableKind.SOLVER_RESIDUAL
DT = 1.0 / 60.0


def _box_stack_builder() -> newton.ModelBuilder:
    """Three boxes above the ground, the lowest one tilted, so contacts change the active set."""
    builder = newton.ModelBuilder()
    for i in range(3):
        q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3 if i == 0 else 0.0)
        body = builder.add_body(xform=wp.transform(p=wp.vec3(0.05 * i, 0.0, 0.3 + 0.5 * i), q=q))
        builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
        builder.joint_qd[6 * i + 2] = -1.0  # fall toward the ground
    return builder


def _build_model(world_count: int = 1, *, falling: bool = False) -> newton.Model:
    builder = newton.ModelBuilder()
    for _ in range(world_count):
        if falling:
            builder.add_world(_free_box_builder())
        else:
            builder.add_world(_box_stack_builder())
    builder.add_ground_plane()
    return builder.finalize()


def _free_box_builder() -> newton.ModelBuilder:
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 5.0)))
    builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
    return builder


def _build_chain_model(*, high: bool = False) -> newton.Model:
    """A position-controlled three-link arm that falls onto the ground; ``high`` starts it well above it."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    parent = -1
    joints = []
    for i in range(3):
        link = builder.add_link(xform=wp.transform(p=wp.vec3(0.5 * i, 0.0, 5.0 if high else 0.4), q=wp.quat_identity()))
        builder.add_shape_box(link, hx=0.25, hy=0.05, hz=0.05)
        if parent < 0:
            joints.append(builder.add_joint_free(link))
        else:
            joints.append(
                builder.add_joint_revolute(
                    parent,
                    link,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(p=wp.vec3(0.25, 0.0, 0.0), q=wp.quat_identity()),
                    child_xform=wp.transform(p=wp.vec3(-0.25, 0.0, 0.0), q=wp.quat_identity()),
                    target_ke=150.0,
                    target_kd=5.0,
                )
            )
        parent = link
    builder.add_articulation(joints)
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    world.add_world(builder)
    world.add_ground_plane()
    return world.finalize()


def _make_solver(model: newton.Model, **kwargs) -> SolverMuJoCo:
    options = {"iterations": 100, "tolerance": 1.0e-14, "ls_iterations": 50, "integrator": "euler"}
    options.update(kwargs)
    return SolverMuJoCo(model, **options)


def _first_step_residual(model: newton.Model, solver: SolverMuJoCo) -> np.ndarray:
    observables = solver.observables({RESIDUAL})
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    solver.step(state_in, state_out, model.control(), None, DT, observables=observables)
    return observables.solver_residual.numpy()


@requires(*MUJOCO_MODULES)
class TestMuJoCoSolverResidual(unittest.TestCase):
    def test_matches_float64_recomputation(self):
        """The device value equals the residual recomputed in float64 from the same MuJoCo data.

        Runs several steps with the default warm start, where MuJoCo Warp does not compute ``qacc_smooth``
        and the residual must therefore be evaluated from ``qfrc_smooth``. The actuated arm makes
        ``qacc_smooth`` change from step to step, so a stale ``qacc_smooth`` would be detected.
        """
        for name, model, kwargs in (
            ("box stack", _build_model(), {}),
            ("actuated arm", _build_chain_model(), {"cone": "elliptic"}),
        ):
            for iterations in (1, 100):
                with self.subTest(scene=name, iterations=iterations):
                    solver = _make_solver(model, iterations=iterations, **kwargs)
                    self._assert_matches_float64(model, solver, steps=40 if name == "actuated arm" else 8)

    def _assert_matches_float64(self, model, solver, steps):
        import mujoco
        import mujoco_warp

        observables = solver.observables({RESIDUAL})
        state_in, state_out, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        mj_model = solver.mj_model
        mj_data = mujoco.MjData(mj_model)
        constrained = 0
        for _ in range(steps):
            solver.step(state_in, state_out, control, None, DT, observables=observables)
            state_in, state_out = state_out, state_in
            mujoco_warp.get_data_into(mj_data, mj_model, solver.mjw_data)
            m_qacc = np.zeros(mj_model.nv)
            mujoco.mj_mulM(mj_model, mj_data, m_qacc, mj_data.qacc)
            r = m_qacc - mj_data.qfrc_smooth - mj_data.qfrc_constraint
            trace = mj_data.M[mj_model.M_rowadr + mj_model.M_rownnz - 1].sum()
            expected = np.linalg.norm(r) / trace
            # The device evaluates in float32, whose rounding noise is about 5e-7 here (measured), so only
            # an unconverged solve, far above that floor, is compared tightly.
            value = float(observables.solver_residual.numpy()[0])
            self.assertAlmostEqual(value, expected, delta=max(0.05 * expected, 2.0e-6))
            constrained += int(mj_data.nefc > 0)
        self.assertGreater(constrained, 0)

    def test_decreases_with_solver_iterations(self):
        """Decrease the residual as the solver iteration budget grows."""
        model = _build_model()
        capped = _first_step_residual(model, _make_solver(model, iterations=1))[0]
        converged = _first_step_residual(model, _make_solver(model, iterations=100))[0]
        self.assertGreater(capped, 1.0e-3)
        # MuJoCo Warp computes in float32, so the converged value stops near 1e-5 or below.
        self.assertLess(converged, 1.0e-4)
        self.assertGreater(capped, 100.0 * converged)

    def test_zero_without_constraints(self):
        """A world without constraints reports zero up to floating-point rounding."""
        for name, model in (
            ("free box", _build_model(falling=True)),
            ("articulated arm", _build_chain_model(high=True)),
        ):
            for use_cpu, bound in ((False, 1.0e-5), (True, 1.0e-12)):
                with self.subTest(scene=name, use_mujoco_cpu=use_cpu):
                    residual = _first_step_residual(model, _make_solver(model, use_mujoco_cpu=use_cpu, cone="elliptic"))
                    self.assertTrue(np.all(residual >= 0.0))
                    self.assertLess(float(residual.max()), bound)

    def test_reports_per_world(self):
        """Report one residual per world in that world's entry."""
        model = _build_model(world_count=3)
        residual = _first_step_residual(model, _make_solver(model, iterations=1))
        self.assertEqual(residual.shape, (4,))
        self.assertEqual(residual[3], 0.0)  # global world simulates no dynamics
        self.assertTrue(np.all(residual[:3] > 1.0e-3))
        np.testing.assert_allclose(residual[:3], residual[0], rtol=0.05)

    def test_unsupported_configurations(self):
        """Reject the residual for integrators other than Euler and implicitfast."""
        model = _build_model()
        for use_cpu in (False, True):
            with self.subTest(use_mujoco_cpu=use_cpu, integrator="euler"):
                self.assertIn(RESIDUAL, _make_solver(model, use_mujoco_cpu=use_cpu).supported_observables)
            with self.subTest(use_mujoco_cpu=use_cpu, integrator="implicitfast"):
                solver = _make_solver(model, use_mujoco_cpu=use_cpu, integrator="implicitfast")
                self.assertIn(RESIDUAL, solver.supported_observables)
            for integrator in ("rk4", "implicit"):
                with self.subTest(use_mujoco_cpu=use_cpu, integrator=integrator):
                    solver = _make_solver(model, use_mujoco_cpu=use_cpu, integrator=integrator)
                    self.assertNotIn(RESIDUAL, solver.supported_observables)
                    with self.assertRaises(ValueError):
                        solver.observables({RESIDUAL})

    def test_unsupported_with_sleeping(self):
        """Reject the residual when sleeping is enabled, which zeroes ``qacc`` after the solve."""
        model = _build_model()
        solver = _make_solver(model, enable_sleeping=True, solver="newton")
        self.assertNotIn(RESIDUAL, solver.supported_observables)
        with self.assertRaises(ValueError):
            solver.observables({RESIDUAL})
        self.assertIn(RESIDUAL, _make_solver(model, solver="newton").supported_observables)

    def test_cpu_backend_matches_mujoco_statistic(self):
        """On the CPU backend, one iteration leaves MuJoCo's own final gradient statistic as the residual."""
        model = _build_model()
        solver = _make_solver(model, iterations=1, use_mujoco_cpu=True)
        residual = _first_step_residual(model, solver)
        data = solver.mj_data
        self.assertGreater(data.nefc, 0)
        niter = int(data.solver_niter[0])
        self.assertEqual(niter, 1)
        reference = float(data.solver[niter - 1].gradient)
        self.assertEqual(residual.shape, (model.world_count + 1,))
        self.assertEqual(residual[1], 0.0)
        self.assertGreater(reference, 0.1)  # genuinely unconverged
        # MuJoCo scales by a constant, the residual by the current trace of M: close for free bodies.
        self.assertAlmostEqual(float(residual[0]) / reference, 1.0, delta=0.02)

        converged = _first_step_residual(model, _make_solver(model, iterations=100, use_mujoco_cpu=True))
        self.assertLess(converged[0], 1.0e-9)

    def test_articulated_actuated_chain_on_both_backends(self):
        """Velocity-dependent actuators and implicit integration leave a converged solve at its floor."""
        # MuJoCo Warp's float32 floor is about 1e-3 for this light arm; unconverged solves read far above 1.
        for use_cpu, bound in ((True, 1.0e-9), (False, 1.0e-2)):
            for integrator in ("euler", "implicitfast"):
                with self.subTest(use_mujoco_cpu=use_cpu, integrator=integrator):
                    model = _build_chain_model()
                    solver = _make_solver(model, use_mujoco_cpu=use_cpu, integrator=integrator, cone="elliptic")
                    observables = solver.observables({RESIDUAL})
                    state_in, state_out, control = model.state(), model.state(), model.control()
                    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
                    values = []
                    for _ in range(40):
                        solver.step(state_in, state_out, control, None, 1.0 / 120.0, observables=observables)
                        state_in, state_out = state_out, state_in
                        values.append(float(observables.solver_residual.numpy()[0]))
                    self.assertTrue(np.all(np.isfinite(values)))
                    self.assertLess(max(values), bound)

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, "CUDA graph capture requires a CUDA device")
    def test_graph_capture(self):
        """Write the residual when the step is replayed from a CUDA graph."""
        with wp.ScopedDevice("cuda:0"):
            model = _build_model()
            expected = _first_step_residual(model, _make_solver(model, iterations=1))[0]

            solver = _make_solver(model, iterations=1)
            observables = solver.observables({RESIDUAL})
            state_in, state_out = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
            control = model.control()
            solver.step(state_in, state_out, control, None, DT, observables=observables)  # warm up outside capture
            solver.reset(state_in)
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
            with wp.ScopedCapture() as capture:
                solver.step(state_in, state_out, control, None, DT, observables=observables)
            observables.solver_residual.zero_()
            wp.capture_launch(capture.graph)
            captured = observables.solver_residual.numpy()[0]
        self.assertGreater(captured, 1.0e-3)
        self.assertAlmostEqual(float(captured) / float(expected), 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
