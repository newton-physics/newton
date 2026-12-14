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


def _sheet(builder, height, cells=4, tri_ke=1.0e3, springs=False):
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
        add_springs=springs,
        spring_ke=1.0e3,
    )


def _resting_sheet(device, iterations, cells=4):
    """Return a sheet that rests on a ground plane, with its solver and contacts, after 200 steps."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0031, cells=cells)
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
    """Predict a prescribed push, then recover full free fall when the same contact buffer empties."""
    # Start at zero height: float32 positions near 1 m would round the step-to-step velocities.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.01)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model, iterations=2, particle_adaptive_initialization=True, integrate_with_external_rigid_solver=True
    )
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.002)
    contacts = pipeline.contacts()

    # An external solver prescribes both poses of a dynamic body. Moving
    # through a 0.1 mm gap must lift the initial iterate above its start.
    state_in, state_out = model.state(), model.state()
    state_in.body_q.fill_(wp.transform(wp.vec3(0.0, 0.0, -0.0131), wp.quat_identity()))
    state_out.body_q.fill_(wp.transform(wp.vec3(0.0, 0.0, -0.0121), wp.quat_identity()))
    pipeline.collide(state_in, contacts)
    test.assertGreater(contacts.soft_contact_count.numpy()[0], 0)
    solver._refresh_body_particle_contact_state(contacts, True)
    solver._initialize_particles(state_in, state_out, contacts, _DT)
    test.assertGreater(state_in.particle_q.numpy()[:, 2].min(), 0.0)

    # Reset to the original sheet with the box far below. This exercises
    # the predictor with allocated storage and no active contacts.
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    test.assertEqual(contacts.soft_contact_count.numpy()[0], 0)
    steps = 60
    for _ in range(steps):
        solver.step(state_in, state_out, None, contacts, _DT)
        state_in, state_out = state_out, state_in
    z = state_in.particle_q.numpy()[:, 2].astype(np.float64)
    drop = _GRAVITY * _DT * _DT * steps * (steps + 1) / 2
    np.testing.assert_allclose(z, -drop, rtol=1.0e-4)


def test_adaptive_initialization_releases_resting_sheet(test, device):
    """A lightly iterated sheet settles, then gets the full gravity kick immediately on release."""
    model, solver, pipeline, contacts, state_in, state_out = _resting_sheet(device, iterations=1)
    for _ in range(12):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, _DT)
        state_in, state_out = state_out, state_in
        np.testing.assert_allclose(state_in.particle_qd.numpy()[:, 2], 0.0, atol=1.0e-5)

    # Zero iterations must keep the unmodified inertial result even with active contacts.
    ref_in = model.state()
    ref_in.particle_q.assign(state_in.particle_q)
    ref_in.particle_qd.assign(state_in.particle_qd)
    solver.iterations = 0
    solver.step(ref_in, state_out, None, contacts, _DT)
    np.testing.assert_array_equal(state_out.particle_q.numpy(), solver.inertia.numpy())
    solver.iterations = 1

    reference = newton.solvers.SolverVBD(model, iterations=1)
    ref_out = model.state()
    ref_in.particle_q.assign(state_in.particle_q)
    ref_in.particle_qd.assign(state_in.particle_qd)
    reference.step(ref_in, ref_out, None, None, _DT)
    solver.step(state_in, state_out, None, None, _DT)
    np.testing.assert_array_equal(state_out.particle_q.numpy(), ref_out.particle_q.numpy())
    np.testing.assert_allclose(state_out.particle_qd.numpy()[:, 2], -_DT * _GRAVITY, atol=1.0e-5)


def test_adaptive_initialization_matches_inertial_start_without_support(test, device):
    """A spring-loaded sheet must start at the inertial target as soon as its pins release."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0, springs=True)
    builder.add_ground_plane(height=-1.0)
    builder.color()
    model = builder.finalize(device=device)
    mass, inv_mass = model.particle_mass.numpy().copy(), model.particle_inv_mass.numpy().copy()
    pinned_mass, pinned_inv_mass = mass.copy(), inv_mass.copy()
    pinned_mass[:5], pinned_inv_mass[:5] = 0.0, 0.0
    model.particle_mass.assign(pinned_mass)
    model.particle_inv_mass.assign(pinned_inv_mass)
    solver = newton.solvers.SolverVBD(model, iterations=5, particle_adaptive_initialization=True)
    state_in, state_out = model.state(), model.state()
    for _ in range(60):
        solver.step(state_in, state_out, None, None, _DT)
        state_in, state_out = state_out, state_in
    model.particle_mass.assign(mass)
    model.particle_inv_mass.assign(inv_mass)
    # Inspect the initial iterate directly. Comparing long spring trajectories
    # would also measure differences in the order of force accumulation.
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_in, contacts)
    test.assertGreater(contacts.soft_contact_max, 0)
    test.assertEqual(contacts.soft_contact_count.numpy()[0], 0)
    solver._initialize_particles(state_in, state_out, contacts, _DT)
    np.testing.assert_array_equal(state_in.particle_q.numpy(), solver.inertia.numpy())


def test_adaptive_initialization_preserves_self_contact_momentum(test, device):
    """Internal contact can separate two compressed layers without supporting their weight."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0, cells=2)
    _sheet(builder, 0.03, cells=2)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=1,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        particle_adaptive_initialization=True,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.003,
        particle_self_contact_gap=0.002,
    )
    state_in, state_out = model.state(), model.state()
    x = state_in.particle_q.numpy().copy()
    half = len(x) // 2
    x[half:, 2] = 0.0029
    state_in.particle_q.assign(x)
    solver._collision_detection_penetration_free(state_in)
    solver._initialize_particles(state_in, state_out, None, _DT)
    expected = solver.particle_displacements.numpy().copy()
    state_in.particle_q.assign(x)
    solver._initialize_particles(state_in, state_out, None, _DT)
    np.testing.assert_array_equal(solver.particle_displacements.numpy(), expected)
    dz = state_in.particle_q.numpy()[:, 2] - x[:, 2]
    free = -_GRAVITY * _DT * _DT
    test.assertAlmostEqual(float(dz.mean()), free, delta=1.0e-9)
    test.assertGreater(float(dz[half:].mean() - dz[:half].mean()), 1.0e-6)
    np.testing.assert_allclose(solver.inertia.numpy()[:, 2] - x[:, 2], free, atol=1.0e-9)


def test_adaptive_initialization_replays_release_in_graph(test, device):
    """Replay the same graph with the plane present, then with an empty contact list."""
    _model, solver, pipeline, contacts, state_in, state_out = _resting_sheet(device, iterations=5, cells=16)
    q, qd = wp.clone(state_in.particle_q), wp.clone(state_in.particle_qd)
    pipeline.collide(state_in, contacts)
    # Compare the 17x17 sheet's resting speed from the same settled state.
    solver.particle_adaptive_initialization = False
    solver.step(state_in, state_out, None, contacts, _DT)
    reference_speed = np.linalg.norm(state_out.particle_qd.numpy()[:, 2])
    state_in.particle_q.assign(q)
    state_in.particle_qd.assign(qd)
    solver.particle_adaptive_initialization = True
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_in, state_out, None, contacts, _DT)
    for supported in (True, False):
        if not supported:
            contacts.soft_contact_count.zero_()
        state_in.particle_q.assign(q)
        state_in.particle_qd.assign(qd)
        solver.step(state_in, state_out, None, contacts, _DT)
        expected = state_out.particle_q.numpy().copy()
        state_in.particle_q.assign(q)
        state_in.particle_qd.assign(qd)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(state_out.particle_q.numpy(), expected)
        if supported:
            test.assertLessEqual(np.linalg.norm(state_out.particle_qd.numpy()[:, 2]), reference_speed)
        expected_vz = 0.0 if supported else -_GRAVITY * _DT
        np.testing.assert_allclose(state_out.particle_qd.numpy()[:, 2], expected_vz, atol=1.0e-5)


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
    test_adaptive_initialization_releases_resting_sheet,
    test_adaptive_initialization_matches_inertial_start_without_support,
    test_adaptive_initialization_preserves_self_contact_momentum,
    test_adaptive_initialization_resolves_friction_creep,
):
    add_function_test(TestVBDAdaptiveInitialization, fn.__name__, fn, devices=get_test_devices())

add_function_test(
    TestVBDAdaptiveInitialization,
    "test_adaptive_initialization_replays_release_in_graph",
    test_adaptive_initialization_replays_release_in_graph,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
