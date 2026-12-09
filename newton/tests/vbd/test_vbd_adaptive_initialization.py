# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the adaptive initial guess of the VBD particle iteration."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import NewtonTestCase, add_function_test, get_cuda_test_devices, get_test_devices

_DT = 1.0 / 600.0
_GRAVITY = 9.81


def _sheet(builder, height):
    """Add a 4 x 4 cell cloth sheet of 16 cm with stiff membrane and 1 g particles."""
    builder.add_cloth_grid(
        pos=wp.vec3(-0.08, -0.08, height),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.04,
        cell_y=0.04,
        mass=0.001,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-3,
        particle_radius=0.003,
    )


def test_adaptive_initialization_keeps_free_fall_exact(test, device):
    """With two iterations a stiff sheet still falls exactly like the implicit-Euler point mass.

    The first step has no velocity history and starts at the inertial target; every later step of a
    free fall carries the full gravity, so the adaptive guess equals the inertial target, which is the
    minimizer of a rigid translation.
    """
    # Start at zero height: float32 positions near 1 m would round the step-to-step velocities.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    # Disabled (the default), the solver keeps no velocity history.
    test.assertIsNone(newton.solvers.SolverVBD(model, iterations=2).particle_qd_prev_step)
    solver = newton.solvers.SolverVBD(model, iterations=2, particle_adaptive_initialization=True)
    state_in, state_out = model.state(), model.state()
    steps = 60
    for _ in range(steps):
        solver.step(state_in, state_out, None, None, _DT)
        state_in, state_out = state_out, state_in
    z = state_in.particle_q.numpy()[:, 2].astype(np.float64)
    drop = _GRAVITY * _DT * _DT * steps * (steps + 1) / 2
    np.testing.assert_allclose(z, -drop, rtol=1.0e-4)


def test_adaptive_initialization_restarts_after_reset(test, device):
    """After ``reset()`` the first step starts at the inertial target, not from stale history.

    The sheet rests weightless, which leaves a history with no acceleration. Gravity is then switched
    on. Without a reset of the history, the first step would start without the new gravity and, with
    one iteration, fall short of the inertial target.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_adaptive_initialization=True)
    state_in, state_out = model.state(), model.state()
    for _ in range(5):
        solver.step(state_in, state_out, None, None, _DT)
        state_in, state_out = state_out, state_in
    z_rest = state_in.particle_q.numpy()[:, 2].astype(np.float64)
    np.testing.assert_allclose(z_rest, 0.0, atol=1.0e-9)

    model.set_gravity((0.0, 0.0, -_GRAVITY))
    solver.reset(state_in, flags=0)
    solver.step(state_in, state_out, None, None, _DT)
    z = state_out.particle_q.numpy()[:, 2].astype(np.float64)
    np.testing.assert_allclose(z, -_GRAVITY * _DT * _DT, rtol=1.0e-5)


def test_adaptive_initialization_follows_time_step_changes(test, device):
    """A falling sheet stays on the implicit-Euler trajectory when the time step changes.

    The previous acceleration is measured over the previous time step. Measured over the new one, a
    doubled step would see half the gravity and start the iteration short of the inertial target.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_adaptive_initialization=True)
    state_in, state_out = model.state(), model.state()
    z, vz = 0.0, 0.0
    for dt in [_DT] * 20 + [2.0 * _DT] * 20:
        solver.step(state_in, state_out, None, None, dt)
        state_in, state_out = state_out, state_in
        vz -= _GRAVITY * dt
        z += vz * dt
    np.testing.assert_allclose(state_in.particle_q.numpy()[:, 2].astype(np.float64), z, rtol=1.0e-4)


def test_adaptive_initialization_restores_history_on_coupling_restart(test, device):
    """A coupling iteration that repeats a step starts from the velocity history of its first pass."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_adaptive_initialization=True)
    state_in, state_out = model.state(), model.state()
    for _ in range(5):
        solver.step(state_in, state_out, None, None, _DT)
        state_in, state_out = state_out, state_in

    q_start = wp.clone(state_in.particle_q)
    qd_start = wp.clone(state_in.particle_qd)
    results = []
    for restart in (False, True):
        state_in.particle_q.assign(q_start)
        state_in.particle_qd.assign(qd_start)
        solver.coupling_notify_input_state_update(
            state_in, newton.StateFlags.PARTICLE_Q | newton.StateFlags.PARTICLE_QD, iteration_restart=restart, dt=_DT
        )
        solver.step(state_in, state_out, None, None, _DT)
        results.append(state_out.particle_q.numpy().astype(np.float64))
    np.testing.assert_array_equal(results[1], results[0])
    # Both passes start at the inertial target: the sheet falls by the full gravity step.
    expected = q_start.numpy()[:, 2] + qd_start.numpy()[:, 2] * _DT - _GRAVITY * _DT * _DT
    np.testing.assert_allclose(results[1][:, 2], expected, rtol=0.0, atol=1.0e-7)


def test_adaptive_initialization_replays_time_step_in_graph(test, device):
    """A captured step pairs the velocity history with its own time step on every replay.

    The sheet falls at ``dt``, then a step at ``dt / 2`` is captured and replayed. A time step kept on
    the host would stay at the capture-time ``dt`` and start the second replay short of the target.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_adaptive_initialization=True)
    state_0, state_1 = model.state(), model.state()
    z, vz = 0.0, 0.0
    for _ in range(10):
        solver.step(state_0, state_1, None, None, _DT)
        state_0, state_1 = state_1, state_0
        vz -= _GRAVITY * _DT
        z += vz * _DT
    half = 0.5 * _DT
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_0, state_1, None, None, half)
        solver.step(state_1, state_0, None, None, half)
    for _ in range(5):
        wp.capture_launch(capture.graph)
        for _ in range(2):
            vz -= _GRAVITY * half
            z += vz * half
    np.testing.assert_allclose(state_0.particle_q.numpy()[:, 2].astype(np.float64), z, rtol=1.0e-4)


def test_adaptive_initialization_rejects_late_enable_during_capture(test, device):
    """Enabling the option after construction requires an uncaptured step before graph capture."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=1)
    solver.particle_adaptive_initialization = True
    state_0, state_1 = model.state(), model.state()
    with test.assertRaisesRegex(RuntimeError, "before graph capture"):
        with wp.ScopedCapture(device=device):
            solver.step(state_0, state_1, None, None, _DT)
    # An uncaptured step allocates the history; later steps can be captured.
    solver.step(state_0, state_1, None, None, _DT)
    test.assertIsNotNone(solver.particle_qd_prev_step)


def test_adaptive_initialization_resolves_friction_creep(test, device):
    """A sheet on an incline creeps at the speed of the regularized friction law with five iterations.

    Below the friction limit, the smoothed Coulomb friction of VBD gives a tangential force
    ``mu f_n (2 x - x^2)`` at the slip ``x = u / (friction_epsilon dt)``. A sheet on an incline of angle
    ``theta`` therefore creeps at ``friction_epsilon (1 - sqrt(1 - tan(theta) / mu))``. The inertial
    initial guess starts every step ``dt^2 g`` inside the support; with five iterations the friction
    resists lifting the sheet back and the creep comes out about three times too slow (0.86 mm/s
    instead of 2.62 mm/s). The adaptive guess starts the resting sheet at rest and resolves the law.
    The incline is modelled by tilting gravity over a level ground plane.
    """
    theta = np.radians(20.0)
    mu = 0.8
    friction_epsilon = 1.0e-2
    builder = newton.ModelBuilder(gravity=(_GRAVITY * np.sin(theta), 0.0, -_GRAVITY * np.cos(theta)))
    _sheet(builder, 0.0031)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu, ke=1.0e4, kd=0.0))
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_mu = mu
    solver = newton.solvers.SolverVBD(
        model, iterations=5, friction_epsilon=friction_epsilon, particle_adaptive_initialization=True
    )
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.002)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    settle, measure = 300, 150
    x_start = None
    for step in range(settle + measure):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, _DT)
        state_in, state_out = state_out, state_in
        if step == settle - 1:
            x_start = state_in.particle_q.numpy().astype(np.float64)
    x_end = state_in.particle_q.numpy().astype(np.float64)

    creep = (x_end[:, 0] - x_start[:, 0]) / (measure * _DT)
    expected = friction_epsilon * (1.0 - np.sqrt(1.0 - np.tan(theta) / mu))
    np.testing.assert_allclose(creep, expected, rtol=0.01)
    # The sheet stays on the incline and does not move sideways.
    np.testing.assert_allclose(x_end[:, 1] - x_start[:, 1], 0.0, atol=1.0e-6)


class TestVBDAdaptiveInitialization(NewtonTestCase):
    def setUp(self):
        self.allowOutputRegex(r"^Module .* load on device .*\n?", stream="stdout")


for fn in (
    test_adaptive_initialization_keeps_free_fall_exact,
    test_adaptive_initialization_restarts_after_reset,
    test_adaptive_initialization_follows_time_step_changes,
    test_adaptive_initialization_restores_history_on_coupling_restart,
    test_adaptive_initialization_resolves_friction_creep,
):
    add_function_test(TestVBDAdaptiveInitialization, fn.__name__, fn, devices=get_test_devices())

for fn in (
    test_adaptive_initialization_replays_time_step_in_graph,
    test_adaptive_initialization_rejects_late_enable_during_capture,
):
    add_function_test(TestVBDAdaptiveInitialization, fn.__name__, fn, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main()
