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


def _build_model(world_count: int = 1, *, fall_speeds: tuple[float, ...] | None = None) -> newton.Model:
    """Box-stack worlds; ``fall_speeds`` sets each world's initial downward speed (default 1 m/s)."""
    builder = newton.ModelBuilder()
    for i in range(world_count):
        world = _box_stack_builder()
        if fall_speeds is not None:
            for j in range(3):
                world.joint_qd[6 * j + 2] = -fall_speeds[i]
        builder.add_world(world)
    builder.add_ground_plane()
    return builder.finalize()


def _build_chain_model(*, height: float = 0.12) -> newton.Model:
    """A position-controlled three-link arm that falls onto the ground from ``height``; the arm touches down at about step 8 at ``DT``."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    parent = -1
    joints = []
    for i in range(3):
        link = builder.add_link(xform=wp.transform(p=wp.vec3(0.5 * i, 0.0, height), q=wp.quat_identity()))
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


def _sim_time(solver: SolverMuJoCo) -> float:
    """Simulation time of the native MuJoCo data (first world on MuJoCo Warp)."""
    return float(solver.mj_data.time) if solver.use_mujoco_cpu else float(solver.mjw_data.time.numpy()[0])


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
            peaks = {}
            for iterations in (1, 100):
                with self.subTest(scene=name, iterations=iterations):
                    solver = _make_solver(model, iterations=iterations, **kwargs)
                    peaks[iterations] = self._assert_matches_float64(model, solver, steps=12)
            with self.subTest(scene=name, check="decreases with iterations"):
                # MuJoCo Warp computes in float32, so the converged value stops near 1e-5 or below.
                self.assertGreater(peaks[1], 1.0e-3)
                self.assertGreater(peaks[1], 10.0 * peaks[100])

    def _assert_matches_float64(self, model, solver, steps):
        import mujoco
        import mujoco_warp

        observables = solver.observables({RESIDUAL})
        state_in, state_out, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        mj_model = solver.mj_model
        mj_data = mujoco.MjData(mj_model)
        constrained = 0
        peak = 0.0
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
            peak = max(peak, value)
        self.assertGreater(constrained, 0)
        return peak

    def test_zero_without_constraints(self):
        """A world without constraints reports zero up to floating-point rounding."""
        model = _build_chain_model(height=5.0)
        for use_cpu, bound in ((False, 1.0e-5), (True, 1.0e-12)):
            with self.subTest(use_mujoco_cpu=use_cpu):
                residual = _first_step_residual(model, _make_solver(model, use_mujoco_cpu=use_cpu, cone="elliptic"))
                self.assertTrue(np.all(residual >= 0.0))
                self.assertLess(float(residual.max()), bound)

    def test_reports_per_world(self):
        """Report one residual per world in that world's entry, independent of the other worlds."""
        speeds = (1.0, 0.5, 0.2)
        residual = _first_step_residual(
            _build_model(3, fall_speeds=speeds), _make_solver(_build_model(3, fall_speeds=speeds), iterations=1)
        )
        self.assertEqual(residual.shape, (4,))
        self.assertEqual(residual[3], 0.0)  # global world simulates no dynamics
        self.assertTrue(np.all(residual[:3] > 1.0e-3))
        for i, speed in enumerate(speeds):
            single = _build_model(1, fall_speeds=(speed,))
            expected = _first_step_residual(single, _make_solver(single, iterations=1))[0]
            self.assertAlmostEqual(float(residual[i]), float(expected), delta=0.05 * float(expected))
        self.assertGreater(abs(residual[1] - residual[0]), 0.1 * residual[0])  # worlds differ

    def test_unsupported_configurations(self):
        """Reject the residual for other integrators, noslip and sleeping."""
        model = _build_model()
        for use_cpu in (False, True):
            for name, kwargs in (("euler", {}), ("implicitfast", {"integrator": "implicitfast"})):
                with self.subTest(use_mujoco_cpu=use_cpu, config=name):
                    solver = _make_solver(model, use_mujoco_cpu=use_cpu, **kwargs)
                    self.assertIn(RESIDUAL, solver.supported_observables)
            unsupported = {
                "rk4": {"integrator": "rk4"},
                "implicit": {"integrator": "implicit"},
                "noslip": {"noslip_iterations": 1},
            }
            if not use_cpu:
                unsupported["sleeping"] = {"enable_sleeping": True, "solver": "newton"}
            for name, kwargs in unsupported.items():
                with self.subTest(use_mujoco_cpu=use_cpu, config=name):
                    solver = _make_solver(model, use_mujoco_cpu=use_cpu, **kwargs)
                    self.assertNotIn(RESIDUAL, solver.supported_observables)
                    with self.assertRaises(ValueError):
                        solver.observables({RESIDUAL})
        self.assertIn(RESIDUAL, _make_solver(model, solver="newton").supported_observables)

    def test_step_rejects_options_changed_after_allocation(self):
        """Raise before advancing if noslip is enabled after the residual was allocated, so a retry takes one step."""
        for use_cpu in (True, False):
            with self.subTest(use_mujoco_cpu=use_cpu):
                model = _build_model()
                solver = _make_solver(model, use_mujoco_cpu=use_cpu)
                observables = solver.observables({RESIDUAL})
                opt = solver.mj_model.opt if use_cpu else solver.mjw_model.opt
                state_in, state_out, control = model.state(), model.state(), model.control()

                opt.noslip_iterations = 1
                with self.assertRaisesRegex(ValueError, "noslip_iterations"):
                    solver.step(state_in, state_out, control, None, DT, observables=observables)
                self.assertEqual(_sim_time(solver), 0.0)  # nothing advanced
                opt.noslip_iterations = 0
                solver.step(state_in, state_out, control, None, DT, observables=observables)
                self.assertAlmostEqual(_sim_time(solver), DT, places=5)

    def test_no_scratch_on_cpu_backend(self):
        """Do not allocate the MuJoCo Warp scratch array on the C backend."""
        model = _build_model()
        solver = _make_solver(model, use_mujoco_cpu=True)
        solver.observables({RESIDUAL})
        self.assertIsNone(solver._mjw_residual_m_qacc)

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

    def test_implicitfast_actuated_chain_on_both_backends(self):
        """Velocity-dependent actuators and implicit integration leave a converged solve at its floor."""
        # MuJoCo Warp's float32 floor is about 1e-3 for this light arm; unconverged solves read far above 1.
        for use_cpu, bound in ((True, 1.0e-9), (False, 1.0e-2)):
            with self.subTest(use_mujoco_cpu=use_cpu):
                model = _build_chain_model()
                solver = _make_solver(model, use_mujoco_cpu=use_cpu, integrator="implicitfast", cone="elliptic")
                observables = solver.observables({RESIDUAL})
                state_in, state_out, control = model.state(), model.state(), model.control()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
                values = []
                constrained = 0
                for _ in range(12):
                    solver.step(state_in, state_out, control, None, DT, observables=observables)
                    state_in, state_out = state_out, state_in
                    values.append(float(observables.solver_residual.numpy()[0]))
                    nefc = solver.mj_data.nefc if use_cpu else int(solver.mjw_data.nefc.numpy()[0])
                    constrained += int(nefc > 0)
                self.assertGreater(constrained, 0)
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
