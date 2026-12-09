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


def _sheet(builder, height, cells=4, tri_ke=1.0e3):
    """Add a square cloth sheet of 16 cm and 25 g with ``cells`` x ``cells`` cells."""
    builder.add_cloth_grid(
        pos=wp.vec3(-0.08, -0.08, height),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=cells,
        dim_y=cells,
        cell_x=0.16 / cells,
        cell_y=0.16 / cells,
        mass=0.025 / (cells + 1) ** 2,
        tri_ke=tri_ke,
        tri_ka=tri_ke,
        tri_kd=1.0e-3,
        particle_radius=0.003,
    )


def _resting_sheet(device, iterations):
    """Return a sheet that rests on a ground plane, with its solver and contacts, after 200 steps."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0031)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, ke=1.0e4, kd=0.0))
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=iterations, particle_adaptive_initialization=True)
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.002)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    for _ in range(200):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, _DT)
        state_in, state_out = state_out, state_in
    return model, solver, pipeline, contacts, state_in, state_out


def test_adaptive_initialization_keeps_free_fall_exact(test, device):
    """With two iterations a sheet still falls exactly like the implicit-Euler point mass.

    Nothing supports a falling sheet, so every step starts at the inertial target, which is the
    minimizer of a rigid translation.
    """
    # Start at zero height: float32 positions near 1 m would round the step-to-step velocities.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    # Disabled (the default), the solver keeps no support force.
    test.assertIsNone(newton.solvers.SolverVBD(model, iterations=2)._particle_support_force)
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
    """After ``reset()`` the first step starts at the inertial target, not from a stale support.

    The sheet rests on the ground, so its support carries all of gravity. The ground is then removed
    and the solver reset; its first step must match a solver without the option. With the stale
    support, the first unsupported step would start without gravity and fall short.
    """
    model, solver, _pipeline, _contacts, state_in, state_out = _resting_sheet(device, iterations=1)
    reference = newton.solvers.SolverVBD(model, iterations=1)
    ref_in, ref_out = model.state(), model.state()
    ref_in.particle_q.assign(state_in.particle_q)
    ref_in.particle_qd.assign(state_in.particle_qd)
    reference.step(ref_in, ref_out, None, None, _DT)

    solver.reset(state_in, flags=0)
    solver.step(state_in, state_out, None, None, _DT)
    np.testing.assert_array_equal(state_out.particle_q.numpy(), ref_out.particle_q.numpy())


def test_adaptive_initialization_without_iterations(test, device):
    """Steps with zero iterations keep the inertial start and forget the support.

    The sheet rests on the ground, then steps without contacts and without iterations, where the
    initial guess is the result; then with iterations again. A stale support would keep gravity out
    of every zero-iteration step and of the first step after them.
    """
    model, solver, _pipeline, _contacts, state_in, state_out = _resting_sheet(device, iterations=1)
    reference = newton.solvers.SolverVBD(model, iterations=1)
    ref_in, ref_out = model.state(), model.state()
    ref_in.particle_q.assign(state_in.particle_q)
    ref_in.particle_qd.assign(state_in.particle_qd)
    for iterations in (0, 0, 0, 1, 1):
        solver.iterations = iterations
        reference.iterations = iterations
        solver.step(state_in, state_out, None, None, _DT)
        reference.step(ref_in, ref_out, None, None, _DT)
        state_in, state_out = state_out, state_in
        ref_in, ref_out = ref_out, ref_in
    np.testing.assert_array_equal(state_in.particle_q.numpy(), ref_in.particle_q.numpy())


def test_adaptive_initialization_releases_resting_sheet(test, device):
    """A resting sheet falls freely once its support is removed.

    An initial guess estimated from the previous step's acceleration starts a resting particle without
    gravity; a truncated solve then recovers only part of it, and the next estimate is just as small,
    so the released sheet stalls (0.85 of the free-fall distance here, about none for a 33 x 33
    sheet). The support force goes to zero with the support, so the sheet starts falling one step later.
    """
    _model, solver, _pipeline, _contacts, state_in, state_out = _resting_sheet(device, iterations=5)
    z_start = state_in.particle_q.numpy()[:, 2].astype(np.float64).mean()
    steps = 150
    for _ in range(steps):
        solver.step(state_in, state_out, None, None, _DT)
        state_in, state_out = state_out, state_in
    fall = z_start - state_in.particle_q.numpy()[:, 2].astype(np.float64).mean()
    free_fall = _GRAVITY * _DT * _DT * steps * (steps + 1) / 2
    test.assertGreater(fall / free_fall, 0.98)
    test.assertLess(fall / free_fall, 1.0)


def test_adaptive_initialization_matches_inertial_start_without_support(test, device):
    """Without contacts the option changes nothing: a pinned sheet released, and a swinging sheet.

    A sheet hangs from two pinned corners and is released; another, pinned along one edge, swings down
    from horizontal. Their elastic forces hold them, which is no support, so every step starts at the
    inertial target exactly as with the option off. An estimate from the previous acceleration instead
    slowed the released sheet to 0.6 of its fall and let the swinging sheet rise 15 cm above its start.
    """
    results = {}
    for adaptive in (False, True):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
        _sheet(builder, 0.0, cells=8, tri_ke=1.0e5)
        _sheet(builder, 0.5, cells=8, tri_ke=1.0e4)
        builder.color()
        model = builder.finalize(device=device)
        mass, inv_mass = model.particle_mass.numpy(), model.particle_inv_mass.numpy()
        released = [0, 8]  # two corners of the first sheet
        edge = list(range(81, 90))  # first row of the second sheet stays pinned
        pinned_mass, pinned_inv_mass = mass.copy(), inv_mass.copy()
        pinned_mass[released + edge] = 0.0
        pinned_inv_mass[released + edge] = 0.0
        model.particle_mass.assign(pinned_mass)
        model.particle_inv_mass.assign(pinned_inv_mass)
        solver = newton.solvers.SolverVBD(model, iterations=5, particle_adaptive_initialization=adaptive)
        state_in, state_out = model.state(), model.state()
        trajectory = []
        for step in range(600):
            if step == 300:
                mass[edge], inv_mass[edge] = 0.0, 0.0
                model.particle_mass.assign(mass)
                model.particle_inv_mass.assign(inv_mass)
            solver.step(state_in, state_out, None, None, _DT)
            state_in, state_out = state_out, state_in
            trajectory.append(state_in.particle_q.numpy().astype(np.float64))
        results[adaptive] = np.stack(trajectory)
    np.testing.assert_allclose(results[True], results[False], rtol=0.0, atol=1.0e-6)


def test_adaptive_initialization_follows_time_step_changes(test, device):
    """A falling sheet stays on the implicit-Euler trajectory when the time step changes."""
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


def test_adaptive_initialization_restores_support_on_coupling_restart(test, device):
    """A coupling iteration that repeats a step starts from the support force of its first pass.

    Between the passes, a force-only proxy notification (as a coupled solver sends for a particle
    proxy) must not replace the support that the restart restores.
    """
    _model, solver, pipeline, contacts, state_in, state_out = _resting_sheet(device, iterations=1)
    q_start = wp.clone(state_in.particle_q)
    qd_start = wp.clone(state_in.particle_qd)
    results = []
    for restart in (False, True):
        state_in.particle_q.assign(q_start)
        state_in.particle_qd.assign(qd_start)
        solver.coupling_notify_input_state_update(
            state_in, newton.StateFlags.PARTICLE_Q | newton.StateFlags.PARTICLE_QD, iteration_restart=restart, dt=_DT
        )
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, _DT)
        results.append(state_out.particle_q.numpy().astype(np.float64))
        solver.coupling_notify_input_state_update(state_in, newton.StateFlags.PARTICLE_F, dt=_DT)
    np.testing.assert_array_equal(results[1], results[0])


def test_adaptive_initialization_replays_time_step_in_graph(test, device):
    """A falling sheet stays on the implicit-Euler trajectory in a captured graph with a new time step."""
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
    # An uncaptured step allocates the support force; later steps can be captured.
    solver.step(state_0, state_1, None, None, _DT)
    test.assertIsNotNone(solver._particle_support_force)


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
    test_adaptive_initialization_without_iterations,
    test_adaptive_initialization_releases_resting_sheet,
    test_adaptive_initialization_matches_inertial_start_without_support,
    test_adaptive_initialization_follows_time_step_changes,
    test_adaptive_initialization_restores_support_on_coupling_restart,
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
