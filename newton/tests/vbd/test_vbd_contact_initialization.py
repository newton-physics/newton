# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the contact-based initial guess of the VBD particle iteration."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import NewtonTestCase, add_function_test, get_cuda_test_devices, get_test_devices

_DT = 1.0 / 600.0
_GRAVITY = 9.81


def _sheet(builder, height, cells=4):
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
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-3,
        particle_radius=0.003,
    )


def _sheet_on_plane(device, cells=4):
    """Return the sheet and contacts used to test rest and release."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0031, cells=cells)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, ke=1.0e4, kd=0.0))
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.002)
    contacts = pipeline.contacts()
    return model, pipeline, contacts, model.state(), model.state()


def _advance(solver, pipeline, contacts, state_in, state_out, steps):
    """Advance the sheet, refreshing contacts on each step."""
    for _ in range(steps):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, _DT)
        state_in, state_out = state_out, state_in
    return state_in, state_out


def test_contact_initialization_keeps_free_fall_exact(test, device):
    """Predict a prescribed push, then recover full free fall when the same contact buffer empties."""
    # Start at zero height: float32 positions near 1 m would round the step-to-step velocities.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.01)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model, iterations=2, particle_contact_initialization=True, integrate_with_external_rigid_solver=True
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


def test_contact_initialization_follows_kinematic_body(test, device):
    """Predict the push of a kinematic box that VBD moves, but leave a two-way dynamic box to the solve."""
    for kinematic in (True, False):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
        _sheet(builder, 0.0)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()), is_kinematic=kinematic)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.01)
        builder.color()
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(model, iterations=2, particle_contact_initialization=True)
        pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.002)
        contacts = pipeline.contacts()

        # VBD moves its own bodies from the previous pose to the input pose.
        # Moving through a 0.1 mm gap lifts the initial iterate above its start.
        state_in, state_out = model.state(), model.state()
        solver.body_q_prev.fill_(wp.transform(wp.vec3(0.0, 0.0, -0.0131), wp.quat_identity()))
        state_in.body_q.fill_(wp.transform(wp.vec3(0.0, 0.0, -0.0121), wp.quat_identity()))
        pipeline.collide(state_in, contacts)
        test.assertGreater(contacts.soft_contact_count.numpy()[0], 0)
        solver._refresh_body_particle_contact_state(contacts, True)
        solver._initialize_particles(state_in, state_out, contacts, _DT)
        lowest = state_in.particle_q.numpy()[:, 2].min()
        if kinematic:
            test.assertGreater(lowest, 0.0)
        else:
            test.assertAlmostEqual(lowest, -_GRAVITY * _DT * _DT, delta=1.0e-9)


def test_contact_initialization_releases_resting_sheet(test, device):
    """A lightly iterated sheet settles, then gets the full gravity kick immediately on release."""
    model, pipeline, contacts, state_in, state_out = _sheet_on_plane(device)
    solver = newton.solvers.SolverVBD(model, iterations=1, particle_contact_initialization=True)
    state_in, state_out = _advance(solver, pipeline, contacts, state_in, state_out, steps=200)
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


def test_contact_initialization_supports_overhang(test, device):
    """Friction must carry tension from the unsupported half of a sheet over a table edge."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    nx, ny, cell = 32, 8, 0.01
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5 * nx * cell, -0.5 * ny * cell, 0.0031),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=nx,
        dim_y=ny,
        cell_x=cell,
        cell_y=cell,
        mass=0.05 / ((nx + 1) * (ny + 1)),
        tri_ke=1.0e4,
        tri_ka=1.0e4,
        tri_kd=1.0e-3,
        edge_ke=1.0e-3,
        particle_radius=0.003,
    )
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(-0.5, 0.0, -0.05), wp.quat_identity()),
        hx=0.5,
        hy=0.5,
        hz=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, ke=1.0e4, kd=0.0),
    )
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_mu = 0.8
    solver = newton.solvers.SolverVBD(model, iterations=5, particle_contact_initialization=True)
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.002)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    x = state_in.particle_q.numpy()[:, 0].copy()
    supported_end = x == x.min()
    state_in, _ = _advance(solver, pipeline, contacts, state_in, state_out, steps=180)

    # The free end must fall, while the end on the table moves less than one cell.
    q = state_in.particle_q.numpy()
    test.assertLess(q[x == x.max(), 2].mean(), -0.1)
    test.assertLess(abs((q[supported_end, 0] - x[supported_end]).mean()), cell)


def test_contact_initialization_preserves_self_contact_momentum(test, device):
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
        particle_contact_initialization=True,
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

    # Make the lower sheet kinematic. A common lateral speed produces no slip,
    # and reaching the same support height from below must give the same load.
    flags = model.particle_flags.numpy().copy()
    flags[:half] |= int(newton.ParticleFlags.KINEMATIC)
    model.particle_flags.assign(flags)
    control = model.control()
    control.particle_target_q.assign(x)

    def predict_on_support(speed):
        start = x.copy()
        start[:half, 0] -= speed * _DT
        start[:half, 2] -= speed * _DT
        velocity = np.zeros_like(x)
        velocity[half:, 0] = speed
        state_in.particle_q.assign(start)
        state_in.particle_qd.assign(velocity)
        solver._apply_particle_kinematic_prologue(state_in, control)
        solver._collision_detection_penetration_free(state_in)
        solver._initialize_particles(state_in, state_out, None, _DT)
        return solver.particle_displacements.numpy().copy()

    resting = predict_on_support(0.0)
    moving = predict_on_support(0.1)
    np.testing.assert_array_equal(moving[:half], 0.0)
    np.testing.assert_allclose(moving[half:, 0], 0.1 * _DT, atol=1.0e-8)
    np.testing.assert_allclose(moving[half:, 2], resting[half:, 2], atol=1.0e-8)


def test_contact_initialization_keeps_overflowed_edge_pairs(test, device):
    """Each stored self-contact candidate gets one predictor row, even when an edge list overflows."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    _sheet(builder, 0.0, cells=8)
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, -0.1, 0.002),
        rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5),
        vel=wp.vec3(0.0),
        dim_x=8,
        dim_y=8,
        cell_x=0.02,
        cell_y=0.02,
        mass=0.025 / 81,
        particle_radius=0.003,
    )
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=1,
        particle_contact_initialization=True,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.003,
        particle_self_contact_gap=0.002,
        particle_edge_contact_buffer_size=2,
    )
    state = model.state()
    solver._collision_detection_penetration_free(state)

    info = solver.trimesh_collision_info
    pairs = info.edge_colliding_edges.numpy().reshape(-1, 2)[:, 1]
    offsets = info.edge_colliding_edges_offsets.numpy()
    counts = np.minimum(info.edge_colliding_edges_count.numpy(), info.edge_colliding_edges_buffer_sizes.numpy())
    stored = {(e, int(f)) for e in range(model.edge_count) for f in pairs[offsets[e] : offsets[e] + counts[e]]}
    unique = {(min(e, f), max(e, f)) for e, f in stored if e != f}
    # The scene must keep a pair that only the higher edge index stores.
    test.assertTrue(any((f, e) not in stored for e, f in stored if e > f))
    vertex_counts = np.minimum(
        info.vertex_colliding_triangles_count.numpy(), info.vertex_colliding_triangles_buffer_sizes.numpy()
    )

    # A wide margin turns every stored candidate into a row.
    predictor = solver._contact_predictor
    predictor.buffer.count.zero_()
    predictor.buffer.degree.zero_()
    predictor.inverse_mass.assign(model.particle_inv_mass)
    solver.particle_self_contact_margin = 1.0
    predictor.collect_self_contacts(solver, state.particle_q)
    test.assertEqual(int(predictor.buffer.count.numpy()[0]), int(vertex_counts.sum()) + len(unique))


def test_contact_initialization_replays_release_in_graph(test, device):
    """Replay the same graph with the plane present, then with an empty contact list."""
    model, pipeline, contacts, state_in, state_out = _sheet_on_plane(device, cells=16)
    solver = newton.solvers.SolverVBD(model, iterations=5)
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, _DT)
    solver.particle_contact_initialization = True
    # An allocation recorded in the graph is invalid for an eager step
    # before replay, even with Warp's stream-ordered memory pool.
    with test.assertRaisesRegex(RuntimeError, "before graph capture"):
        with wp.ScopedCapture(device=device):
            solver.step(state_out, state_in, None, contacts, _DT)

    # Eager steps allocate the predictor and settle the sheet before capture.
    state_in, state_out = _advance(solver, pipeline, contacts, state_out, state_in, steps=200)
    # An existing predictor must also grow its buffers outside capture.
    larger = newton.Contacts(0, contacts.soft_contact_max + 1, device=device)
    with test.assertRaisesRegex(RuntimeError, "before graph capture"):
        with wp.ScopedCapture(device=device):
            solver.step(state_in, state_out, None, larger, _DT)

    q, qd = wp.clone(state_in.particle_q), wp.clone(state_in.particle_qd)
    pipeline.collide(state_in, contacts)
    # Compare the 17x17 sheet's resting speed from the same settled state.
    solver.particle_contact_initialization = False
    solver.step(state_in, state_out, None, contacts, _DT)
    reference_speed = np.linalg.norm(state_out.particle_qd.numpy()[:, 2])
    state_in.particle_q.assign(q)
    state_in.particle_qd.assign(qd)
    solver.particle_contact_initialization = True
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


def test_contact_initialization_resolves_friction_creep(test, device):
    """A sheet on an incline creeps at the speed of the regularized friction law with five iterations.

    Below the friction limit, the smoothed Coulomb friction of VBD gives a tangential force
    ``mu f_n (2 x - x^2)`` at the slip ``x = u / (friction_epsilon dt)``. A sheet on an incline of angle
    ``theta`` therefore creeps at ``friction_epsilon (1 - sqrt(1 - tan(theta) / mu))``. The inertial
    initial guess starts every step ``dt^2 g`` inside the support; with five iterations the friction
    resists lifting the sheet back and the creep comes out about three times too slow (0.86 mm/s
    instead of 2.62 mm/s). The contact prediction starts the resting sheet at rest and resolves the law.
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
        model, iterations=5, friction_epsilon=friction_epsilon, particle_contact_initialization=True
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


class TestVBDContactInitialization(NewtonTestCase):
    def setUp(self):
        self.allowOutputRegex(r"^Module .* load on device .*\n?", stream="stdout")


for fn in (
    test_contact_initialization_keeps_free_fall_exact,
    test_contact_initialization_follows_kinematic_body,
    test_contact_initialization_releases_resting_sheet,
    test_contact_initialization_supports_overhang,
    test_contact_initialization_preserves_self_contact_momentum,
    test_contact_initialization_keeps_overflowed_edge_pairs,
    test_contact_initialization_resolves_friction_creep,
):
    add_function_test(TestVBDContactInitialization, fn.__name__, fn, devices=get_test_devices())

add_function_test(
    TestVBDContactInitialization,
    "test_contact_initialization_replays_release_in_graph",
    test_contact_initialization_replays_release_in_graph,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
