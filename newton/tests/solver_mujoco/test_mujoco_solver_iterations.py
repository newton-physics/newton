# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``SOLVER_ITERATIONS`` observable of :class:`~newton.solvers.SolverMuJoCo`."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires

ITERATIONS = newton.solvers.SolverBase.ObservableKind.SOLVER_ITERATIONS
DT = 1.0 / 60.0


def _box_stack_builder() -> newton.ModelBuilder:
    """Three boxes above the ground, the lowest one tilted, so contacts are active."""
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
            world = newton.ModelBuilder()
            body = world.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 5.0)))
            world.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
            builder.add_world(world)
        else:
            builder.add_world(_box_stack_builder())
    builder.add_ground_plane()
    return builder.finalize()


def _step(solver, model, observables, steps):
    state_in, state_out, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    for _ in range(steps):
        solver.step(state_in, state_out, control, None, DT, observables=observables)
        state_in, state_out = state_out, state_in


@requires(*MUJOCO_MODULES)
class TestMuJoCoSolverIterations(unittest.TestCase):
    def test_reports_per_world_counts(self):
        """Report MuJoCo Warp's per-world iteration counts, with the global entry left at zero."""
        model = _build_model(world_count=3)
        solver = SolverMuJoCo(model, iterations=20, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()
        self.assertEqual(values.shape, (model.world_count + 1,))
        np.testing.assert_array_equal(values[: model.world_count], solver.mjw_data.solver_niter.numpy())
        self.assertEqual(values[-1], 0)
        self.assertTrue(np.all(values[: model.world_count] <= 20))
        self.assertGreater(values[: model.world_count].max(), 0)

    def test_budget_limits_the_count(self):
        """Report at most one iteration when the solver budget is one iteration."""
        model = _build_model(world_count=2)
        solver = SolverMuJoCo(model, iterations=1, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()[: model.world_count]
        self.assertLessEqual(values.max(), 1)
        self.assertEqual(values.max(), 1)  # the stack is in contact, so the solver runs

    def test_world_without_constraints(self):
        """Report at most one iteration on MuJoCo Warp and none on the C backend for an unconstrained world."""
        model = _build_model(falling=True)
        for use_cpu, expected_max in ((False, 1), (True, 0)):
            with self.subTest(use_mujoco_cpu=use_cpu):
                solver = SolverMuJoCo(model, use_mujoco_cpu=use_cpu, iterations=20, ls_iterations=50)
                observables = solver.observables({ITERATIONS})
                _step(solver, model, observables, steps=3)
                self.assertEqual(solver.mjw_data.nefc.numpy().max() if not use_cpu else solver.mj_data.nefc, 0)
                self.assertEqual(int(observables.solver_iterations.numpy().max()), expected_max)

    def test_model_without_worlds_reports_in_global_entry(self):
        """Report in the final entry for a model built without ``begin_world``."""
        builder = _box_stack_builder()
        builder.add_ground_plane()
        model = builder.finalize()
        solver = SolverMuJoCo(model, iterations=20, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()
        self.assertEqual(values[0], 0)
        self.assertEqual(values[-1], solver.mjw_data.solver_niter.numpy()[0])
        self.assertGreater(values[-1], 0)

    def test_cpu_backend_matches_mujoco(self):
        """Report the C backend's own iteration count."""
        model = _build_model(world_count=1)
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, iterations=20)
        observables = solver.observables({ITERATIONS})
        _step(solver, model, observables, steps=15)
        values = observables.solver_iterations.numpy()
        self.assertEqual(values.shape, (model.world_count + 1,))
        self.assertEqual(values[0], int(solver.mj_data.solver_niter[0]))
        self.assertGreater(values[0], 0)
        self.assertEqual(values[1], 0)

    def test_noslip_iterations_are_counted(self):
        """Count the noslip iterations in the reported value on both backends."""
        model = _build_model(world_count=1)
        for use_cpu in (False, True):
            maxima = {}
            for noslip in (0, 10):
                solver = SolverMuJoCo(
                    model, use_mujoco_cpu=use_cpu, iterations=20, ls_iterations=50, noslip_iterations=noslip
                )
                observables = solver.observables({ITERATIONS})
                counts = []
                state_in, state_out, control = model.state(), model.state(), model.control()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
                for _ in range(10):
                    solver.step(state_in, state_out, control, None, DT, observables=observables)
                    state_in, state_out = state_out, state_in
                    counts.append(int(observables.solver_iterations.numpy()[0]))
                maxima[noslip] = max(counts)
            with self.subTest(use_mujoco_cpu=use_cpu):
                self.assertGreater(maxima[10], maxima[0])

    def test_cpu_backend_reports_the_largest_island_count(self):
        """Report the largest per-island count, not the first island's, on the C backend."""
        builder = newton.ModelBuilder()
        world = newton.ModelBuilder()
        for i, tilt in enumerate((0.8, 0.3)):  # two separate stacks, so two islands
            q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt)
            body = world.add_body(xform=wp.transform(p=wp.vec3(3.0 * i, 0.0, 0.27), q=q))
            world.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
        builder.add_world(world)
        builder.add_ground_plane()
        model = builder.finalize()
        solver = SolverMuJoCo(model, use_mujoco_cpu=True, iterations=50, ls_iterations=50)
        observables = solver.observables({ITERATIONS})
        state_in, state_out, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        differing = 0
        for _ in range(20):
            solver.step(state_in, state_out, control, None, DT, observables=observables)
            state_in, state_out = state_out, state_in
            data = solver.mj_data
            islands = int(data.nisland)
            expected = int(data.solver_niter[: max(1, islands)].max())
            self.assertEqual(int(observables.solver_iterations.numpy()[0]), expected)
            differing += int(islands >= 2 and int(data.solver_niter[0]) != expected)
        self.assertGreater(differing, 0, "the scene should have steps where island 0 is not the largest")

    @unittest.skipUnless(wp.get_cuda_device_count() > 0, "CUDA graph capture requires a CUDA device")
    def test_graph_capture(self):
        """Write the count when the step is replayed from a CUDA graph."""
        with wp.ScopedDevice("cuda:0"):
            model = _build_model(world_count=2)
            solver = SolverMuJoCo(model, iterations=20, ls_iterations=50)
            observables = solver.observables({ITERATIONS})
            state_in, state_out, control = model.state(), model.state(), model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
            solver.step(state_in, state_out, control, None, DT, observables=observables)  # warm up outside capture
            with wp.ScopedCapture() as capture:
                solver.step(state_in, state_out, control, None, DT, observables=observables)
            observables.solver_iterations.zero_()
            wp.capture_launch(capture.graph)
            values = observables.solver_iterations.numpy()
        np.testing.assert_array_equal(values[: model.world_count], solver.mjw_data.solver_niter.numpy())

    def test_unsupported_by_other_solvers(self):
        """Reject the observable for a solver that does not provide it."""
        model = _build_model()
        with self.assertRaises(ValueError):
            newton.solvers.SolverXPBD(model).observables({ITERATIONS})


if __name__ == "__main__":
    unittest.main(verbosity=2)
