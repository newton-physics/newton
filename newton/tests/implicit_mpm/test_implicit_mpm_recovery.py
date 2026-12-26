# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import add_critical_strain_offset
from newton._src.solvers.implicit_mpm.rasterized_collisions import stabilize_collider_velocity
from newton.solvers import SolverImplicitMPM
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

wp.set_module_options({"enable_backward": False})

_PARTICLE_RADIUS = 0.1


def _config(voxel_size, **options):
    """Short P0 solve with particle contacts, shared by the tests to compile one solver configuration."""
    defaults = {
        "strain_basis": "P0",
        "collider_basis": "pic8",
        "solver": "jacobi",
        "max_iterations": 1,
        "tolerance": 0.0,
        "warmstart_mode": "none",
        "air_drag": 1.0e-6,
    }
    return SolverImplicitMPM.Config(voxel_size=voxel_size, **{**defaults, **options})


def test_contact_target(test, device):
    """Correct penetration and preserve separated contacts and tangential collider motion."""
    with wp.ScopedDevice(device):
        sdf = wp.array([-0.02, 0.05, 0.0, -0.02], dtype=float, device=device)
        normals = wp.array([(0, 0, 1)] * 3 + [(0, 0, 0)], dtype=wp.vec3, device=device)
        velocity = wp.array([(0.2, -0.3, 0.1)] * 4, dtype=wp.vec3, device=device)
        wp.launch(stabilize_collider_velocity, dim=4, inputs=[0.1, 0.25, sdf, normals, velocity], device=device)
        np.testing.assert_allclose(
            velocity.numpy(),
            [(0.2, -0.3, 0.15), (0.2, -0.3, 0.1), (0.2, -0.3, 0.1), (0.2, -0.3, 0.1)],
            atol=1.0e-7,
        )


def _make_contact_solver(device, height, velocity, recovery_time):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle(pos=(0.5, 0.5, height), vel=velocity, mass=1.0, radius=_PARTICLE_RADIUS)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    model = builder.finalize(device=device)
    return model, SolverImplicitMPM(model, config=_config(1.0, collider_recovery_time=recovery_time))


def test_contact_recovery_truncated(test, device):
    """Push a penetrating particle back to its radius from the surface over one-iteration P0 steps."""
    with wp.ScopedDevice(device):
        model, solver = _make_contact_solver(device, _PARTICLE_RADIUS - 0.02, (0.0, 0.0, 0.0), 0.35)
        state = model.state()
        for _ in range(8):
            solver.step(state, state, None, None, 0.1)
        height = state.particle_q.numpy()[0, 2]
        test.assertGreater(height, _PARTICLE_RADIUS - 0.003)
        test.assertLess(height, _PARTICLE_RADIUS + 0.03)


def test_grid_contact_recovery(test, device):
    """Push a particle sunk below the ground back up with grid collider bases, and only with recovery."""
    with wp.ScopedDevice(device):
        model = _make_contact_solver(device, -0.02, (0.0, 0.0, 0.0), None)[0]
        for collider_basis in ("S2", "Q1"):
            for recovery_time in (None, 0.35):
                with test.subTest(collider_basis=collider_basis, recovery_time=recovery_time):
                    config = _config(0.1, collider_basis=collider_basis, collider_recovery_time=recovery_time)
                    solver = SolverImplicitMPM(model, config=config)
                    state = model.state()
                    for _ in range(5):
                        solver.step(state, state, None, None, 0.1)
                    height = float(state.particle_q.numpy()[0, 2])
                    if recovery_time is None:
                        test.assertAlmostEqual(height, -0.02, delta=1.0e-5)
                    else:
                        test.assertGreater(height, -0.003)
                        test.assertLess(height, 0.03)


def test_grid_contact_recovery_bounded(test, device):
    """Keep S2 contact recovery outward and below the deepest particle's, with shape functions of both signs."""
    dt, recovery_time, deepest = 0.05, 0.1, 0.05
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        # One particle at the cell center, where the S2 corner functions are negative, one shallower near a corner
        for pos in ((0.55, 0.55, -deepest), (0.505, 0.505, -0.002)):
            builder.add_particle(pos=pos, vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
        model = builder.finalize(device=device)
        targets = []
        for time in (None, recovery_time):
            solver = SolverImplicitMPM(model, config=_config(0.1, collider_basis="S2", collider_recovery_time=time))
            rasterize = solver._rasterize_colliders

            # Contact targets are step temporaries, so read them once rasterization has applied the recovery
            def rasterize_and_record(state_in, step_dt, last_step_data, scratch, *args, rasterize=rasterize):
                rasterize(state_in, step_dt, last_step_data, scratch, *args)
                count = scratch.collider_node_count
                # CPU arrays share memory with the step temporaries, so keep copies
                targets.append(
                    (
                        scratch.collider_velocity.numpy()[:count].copy(),
                        scratch.collider_normal_field.dof_values.numpy()[:count].copy(),
                    )
                )

            solver._rasterize_colliders = rasterize_and_record
            state = model.state()
            solver.step(state, state, None, None, dt)
        (velocity, normals), (recovered, _) = targets
        correction = np.einsum("ij,ij->i", recovered - velocity, normals)
        bound = -np.expm1(-dt / recovery_time) * deepest / dt
        test.assertGreater(correction.max(), 0.0)
        test.assertGreaterEqual(correction.min(), -1.0e-6)
        test.assertLessEqual(correction.max(), bound * (1.0 + 1.0e-4))


def test_predictive_contact_truncated(test, device):
    """Stop an approaching particle with its center the larger of one radius and 0.25 voxel out, in one P0 iteration."""
    with wp.ScopedDevice(device):
        model, solver = _make_contact_solver(device, _PARTICLE_RADIUS + 0.6, (0.2, 0.0, -10.0), 0.35)
        state = model.state()
        solver.step(state, state, None, None, 0.1)
        test.assertAlmostEqual(float(state.particle_q.numpy()[0, 2]), max(_PARTICLE_RADIUS, 0.25), delta=2.0e-5)
        test.assertAlmostEqual(float(state.particle_qd.numpy()[0, 0]), 0.2, delta=2.0e-3)


def test_project_outside_keeps_particle_radius(test, device):
    """Project penetrating particles to one radius from collider surfaces with particle contacts only."""
    with wp.ScopedDevice(device):
        model = _make_contact_solver(device, -0.05, (0.0, 0.0, 0.0), None)[0]
        # Projection lets particles sink up to the default threshold of 0.01 voxel
        threshold = 0.01
        for collider_basis, height in (("pic8", _PARTICLE_RADIUS - threshold), ("S2", -threshold)):
            with test.subTest(collider_basis=collider_basis):
                solver = SolverImplicitMPM(model, config=_config(1.0, collider_basis=collider_basis))
                state = model.state()
                solver.project_outside(state, state, 0.1)
                test.assertAlmostEqual(float(state.particle_q.numpy()[0, 2]), height, delta=1.0e-5)


def test_captured_query_follows_radius_growth(test, device):
    """Reach collider surfaces within a radius grown after capture with particle contacts."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_particle(pos=(0.5, 0.5, 0.2), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.01)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
        model = builder.finalize(device=device)
        voxel_size = 0.1
        solver = SolverImplicitMPM(model, config=_config(voxel_size))
        state = model.state()
        # The surface lies beyond the initial query distance, a cell diagonal plus the radius
        solver.project_outside(state, state, 0.1)
        test.assertAlmostEqual(float(state.particle_q.numpy()[0, 2]), 0.2, delta=1.0e-6)
        with wp.ScopedCapture() as capture:
            solver.project_outside(state, state, 0.1)

        model.particle_radius.fill_(0.25)
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        wp.capture_launch(capture.graph)
        # Projection lets particles sink up to the default threshold of 0.01 voxel
        test.assertAlmostEqual(float(state.particle_q.numpy()[0, 2]), 0.25 - 0.01 * voxel_size, delta=1.0e-5)


def test_sdf_gradient_normals_particle_contacts(test, device):
    """Give particles beside a box wall normals from the collider distance gradient, pointing out of the wall."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        for y in (0.3, 0.5, 0.7):
            builder.add_particle(pos=(0.45, y, 0.5), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.02)
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(1.0, 0.5, 0.5), wp.quat_identity()), hx=0.5, hy=2.0, hz=2.0
        )
        model = builder.finalize(device=device)
        config = _config(0.1, collider_normal_from_sdf_gradient=True)
        solver = SolverImplicitMPM(model, config=config)
        state = model.state()
        apply_transform = solver._apply_strain_basis_transform
        normals = []

        def capture_normals(scratch, basis_transform, stress_transform):
            normals.append(scratch.collider_normal_field.dof_values.numpy().copy())
            apply_transform(scratch, basis_transform, stress_transform)

        solver._apply_strain_basis_transform = capture_normals
        solver.step(state, state, None, None, 0.01)
        np.testing.assert_allclose(normals[0], np.tile((-1.0, 0.0, 0.0), (3, 1)), atol=1.0e-3)


def _capture_contacts(solver):
    """Record the contact positions, normals, gaps and world offsets the solve uses at each step."""
    apply_transform = solver._apply_strain_basis_transform
    contacts = []

    def capture(scratch, basis_transform, stress_transform):
        offsets = scratch.collider_environment_offsets
        contacts.append(
            (
                scratch.collider_position_field.dof_values.numpy().copy(),
                scratch.collider_normal_field.dof_values.numpy().copy(),
                scratch.collider_distance_field.dof_values.numpy().copy(),
                None if offsets is None else offsets.numpy().copy(),
            )
        )
        apply_transform(scratch, basis_transform, stress_transform)

    solver._apply_strain_basis_transform = capture
    return contacts


def test_sdf_gradient_blocks_nearest_face_at_corner(test, device):
    """Block straight motion into the nearest face of a corner between the floor and a wall thinner than a cell."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        radius = 0.02
        for x in np.linspace(0.42, 0.468, 7):
            for y in np.linspace(0.025, 0.07, 4):
                builder.add_particle(pos=(x, y, 0.5), vel=(0.0, 0.0, 0.0), mass=1.0, radius=radius)
        # The wall spans x in [0.49, 0.51], a fifth of a cell, and stands on the floor at y = 0
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.5, 1.0, 0.5), wp.quat_identity()), hx=0.01, hy=1.0, hz=2.0
        )
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.5, -0.5, 0.5), wp.quat_identity()), hx=2.0, hy=0.5, hz=2.0
        )
        model = builder.finalize(device=device)
        # Keep the contacts of every particle, including those behind others
        solver = SolverImplicitMPM(
            model,
            config=_config(
                0.1,
                collider_basis="pic",
                collider_normal_from_sdf_gradient=True,
                collider_contact_shielding=False,
            ),
        )
        contacts = _capture_contacts(solver)
        state = model.state()
        solver.step(state, state, None, None, 0.01)
        positions, normals, gaps, _offsets = contacts[0]
        wall_gaps = 0.49 - positions[:, 0] - radius
        floor_gaps = positions[:, 1] - radius
        test.assertTrue(np.all(np.linalg.norm(normals, axis=1) > 0.5))
        np.testing.assert_array_less(gaps, np.minimum(wall_gaps, floor_gaps) + 1.0e-5)
        # Moving straight into the nearest face by its distance leaves the contact's half-space
        nearest = np.where(wall_gaps < floor_gaps, wall_gaps * -normals[:, 0], floor_gaps * normals[:, 1])
        np.testing.assert_array_less(gaps, nearest + 1.0e-5)


def test_sdf_gradient_normals_separate_worlds(test, device):
    """Give each world's particles the normal and gap of their own world's collider, at identical positions."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        radius = 0.02
        # Both worlds hold the same particles at x = 0.45. The wall face is at x = 0.50 on their +x side in world 0,
        # and closer, at x = 0.41 on their -x side, in world 1.
        for wall_x in (0.51, 0.40):
            world = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverImplicitMPM.register_custom_attributes(world)
            for y in (0.3, 0.5, 0.7):
                world.add_particle(pos=(0.45, y, 0.5), vel=(0.0, 0.0, 0.0), mass=1.0, radius=radius)
            world.add_shape_box(
                -1, xform=wp.transform(wp.vec3(wall_x, 0.5, 0.5), wp.quat_identity()), hx=0.01, hy=2.0, hz=2.0
            )
            builder.add_world(world)
        model = builder.finalize(device=device)
        solver = SolverImplicitMPM(
            model, config=_config(0.1, collider_normal_from_sdf_gradient=True, separate_worlds=True)
        )
        contacts = _capture_contacts(solver)
        state = model.state()
        solver.step(state, state, None, None, 0.01)
        _positions, normals, gaps, offsets = contacts[0]
        test.assertIsNotNone(offsets)
        for world_index, (normal, gap) in enumerate((((-1.0, 0.0, 0.0), 0.03), ((1.0, 0.0, 0.0), 0.02))):
            begin, end = offsets[world_index], offsets[world_index + 1]
            test.assertEqual(end - begin, 3)
            np.testing.assert_allclose(normals[begin:end], np.tile(normal, (3, 1)), atol=1.0e-3)
            np.testing.assert_allclose(gaps[begin:end], gap, atol=1.0e-4)


def test_contact_shielding_keeps_binding_contacts(test, device):
    """Deactivate a contact behind a particle closer to the floor, unless it approaches faster than its gap allows.

    The approach counts the step's applied forces: a particle at rest that a force pushes into the floor keeps its
    contact.
    """
    with wp.ScopedDevice(device):
        radius = 0.01
        # (initial fall speed, downward force on the unit-mass particle, contact shielded)
        for fall_speed, push, shielded in ((0.0, 0.0, True), (5.0, 0.0, False), (0.0, 500.0, False)):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverImplicitMPM.register_custom_attributes(builder)
            builder.add_ground_plane()
            # The upper particle's path to the floor crosses the lower one, a diameter below it
            builder.add_particle(pos=(0.55, 0.55, 0.011), vel=(0.0, 0.0, 0.0), mass=1.0, radius=radius)
            builder.add_particle(pos=(0.55, 0.55, 0.031), vel=(0.0, 0.0, -fall_speed), mass=1.0, radius=radius)
            model = builder.finalize(device=device)
            solver = SolverImplicitMPM(model, config=_config(0.1))
            contacts = _capture_contacts(solver)
            state = model.state()
            state.particle_f.assign(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -push]], dtype=np.float32))
            solver.step(state, state, None, None, 0.01)
            positions, normals, _gaps, _offsets = contacts[0]
            active = np.linalg.norm(normals, axis=1) > 0.5
            test.assertEqual(len(positions), 2)
            test.assertTrue(active[np.argmin(positions[:, 2])])
            test.assertEqual(active[np.argmax(positions[:, 2])], not shielded)


def test_capped_contacts_rank_eligible_particles(test, device):
    """Give the contact slots of a full "pic2" cell to the particles that can touch the floor this step.

    Inactive particles rank last, after particles outside the contact band, and approach counts the step's applied
    forces: a particle at rest that a force pushes into the floor outranks particles falling from beyond the band.
    """
    with wp.ScopedDevice(device):
        # (position, velocity, radius, active, force) per particle; all share the cell spanning z in [0.1, 0.2]
        inactive_resting = [((x, 0.52, 0.11), (0.0, 0.0, 0.0), 0.07, False, 0.0) for x in (0.51, 0.53)]
        out_of_band = [((x, 0.52, 0.195), (0.0, 0.0, -5.0), 0.001, True, 0.0) for x in (0.51, 0.53)]
        for others, particle in (
            (inactive_resting, ((0.52, 0.52, 0.17), (0.0, 0.0, -10.0), 0.03, True, 0.0)),
            (out_of_band, ((0.52, 0.52, 0.11), (0.0, 0.0, 0.0), 0.05, True, 500.0)),
        ):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverImplicitMPM.register_custom_attributes(builder)
            builder.add_ground_plane(height=0.05)
            forces = []
            for position, velocity, radius, active, force in (*others, particle):
                flags = newton.ParticleFlags.ACTIVE if active else 0
                builder.add_particle(pos=position, vel=velocity, mass=1.0, radius=radius, flags=flags)
                forces.append((0.0, 0.0, -force))
            model = builder.finalize(device=device)
            solver = SolverImplicitMPM(
                model, config=_config(0.1, collider_basis="pic2", collider_contact_shielding=False)
            )
            contacts = _capture_contacts(solver)
            state = model.state()
            state.particle_f.assign(np.array(forces, dtype=np.float32))
            solver.step(state, state, None, None, 0.01)
            positions, normals, _gaps, _offsets = contacts[0]
            node = np.flatnonzero(np.linalg.norm(positions - particle[0], axis=1) < 1.0e-6)
            test.assertEqual(len(node), 1)
            test.assertGreater(np.linalg.norm(normals[node[0]]), 0.5)


def test_sdf_gradient_gap_at_convex_edge(test, device):
    """Keep reconstructed particle contact gaps within the closest-point distance near a convex box edge."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        radius = 0.02
        # The box edge runs along z at x = y = 0.5, and the particle moves diagonally toward it
        builder.add_particle(pos=(0.48, 0.48, 0.5), vel=(2.0, 2.0, 0.0), mass=1.0, radius=radius)
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(1.0, 1.0, 0.5), wp.quat_identity()), hx=0.5, hy=0.5, hz=2.0
        )
        model = builder.finalize(device=device)
        solver = SolverImplicitMPM(model, config=_config(0.1, collider_normal_from_sdf_gradient=True))
        contacts = _capture_contacts(solver)
        state = model.state()
        solver.step(state, state, None, None, 0.01)
        _positions, normals, gaps, _offsets = contacts[0]
        test.assertGreater(np.linalg.norm(normals[0]), 0.5)
        test.assertLessEqual(gaps[0], 0.02 * np.sqrt(2.0) - radius + 1.0e-5)
        # The particle surface stays outside the box
        x, y = state.particle_q.numpy()[0, :2]
        test.assertGreaterEqual(np.hypot(max(0.5 - x, 0.0), max(0.5 - y, 0.0)), radius - 1.0e-4)


def _make_volume_solver(device, recovery_time, *, target=1.0):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    # A block of four voxels per axis, packed at 1.2 times its volume, wider than the 3-voxel density kernel
    spacing = 0.5
    volume = 1.2 * spacing**3
    coordinates = np.arange(8) * spacing + 0.25
    positions = np.array(np.meshgrid(coordinates, coordinates, coordinates)).reshape(3, -1).T
    for position in positions:
        builder.add_particle(
            pos=position, vel=(0.0, 0.0, 0.0), mass=1000.0 * volume, radius=0.5 * volume ** (1.0 / 3.0)
        )
    model = builder.finalize(device=device)
    config = _config(1.0, max_iterations=3, volume_recovery_time=recovery_time, volume_recovery_target=target)
    return model, SolverImplicitMPM(model, config=config)


def test_volume_recovery_truncated(test, device):
    """Expand overpacked material with a short P0 solve."""
    with wp.ScopedDevice(device):
        # 0.19 s at dt = 0.02 s corrects about a tenth of the overpacking per step
        model, solver = _make_volume_solver(device, 0.19)
        state = model.state()
        initial_extent = np.prod(np.ptp(state.particle_q.numpy(), axis=0))
        for _ in range(10):
            solver.step(state, state, None, None, 0.02)
        positions = state.particle_q.numpy()
        test.assertTrue(np.isfinite(positions).all())
        test.assertGreater(np.prod(np.ptp(positions, axis=0)), 1.03 * initial_extent)


def _first_density_offset(solver, state):
    """Most compressive density strain offset of one step."""
    build_offset = solver._build_density_strain_offset
    captured = []

    def capture_offset(*args):
        build_offset(*args)
        captured.append(float(args[1].unilateral_strain_offset.numpy().min()))

    solver._build_density_strain_offset = capture_offset
    solver.step(state, state, None, None, 0.02)
    return captured[0]


def test_volume_recovery_offsets(test, device):
    """Push material packed above the target fraction apart, measuring volumes scaled by det(F_e)."""
    with wp.ScopedDevice(device):
        model, solver = _make_volume_solver(device, 0.19)
        overpacked = _first_density_offset(solver, model.state())
        test.assertLess(overpacked, 0.0)

        # Elastic compression offsets the reference overpacking
        state = model.state()
        state.mpm.particle_elastic_strain.fill_(wp.mat33(np.eye(3) * (1.0 / 1.2) ** (1.0 / 3.0)))
        test.assertGreater(_first_density_offset(solver, state), 0.1 * overpacked)

        # Material packed below the target fraction is left alone
        model, solver = _make_volume_solver(device, 0.19, target=1.3)
        test.assertEqual(_first_density_offset(solver, model.state()), 0.0)


def test_density_offset_bounded_in_p1d_modes(test, device):
    """Sample density offsets at the strain quadrature, so they stay bounded in nearly singular P1d modes.

    A close particle pair sunk below the ground fills a solid cell that reads as overpacked. Its
    second P1d mode has a tiny mass, which an offset integrated over the whole cell would overwhelm.
    """
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_ground_plane()
        spacing = 0.25
        volume = 1.2 * spacing**3
        xz = np.arange(16) * spacing + 0.5 * spacing
        y = np.arange(10) * spacing + 0.5 * spacing
        positions = np.array(np.meshgrid(xz, y, xz, indexing="ij")).reshape(3, -1).T
        positions = np.vstack((positions, [(2.0, -0.1, 2.0), (2.02, -0.1, 2.0)]))
        for position in positions:
            builder.add_particle(
                pos=position, vel=(0.0, 0.0, 0.0), mass=1000.0 * volume, radius=0.5 * volume ** (1.0 / 3.0)
            )
        model = builder.finalize(device=device)
        solver = SolverImplicitMPM(model, config=_config(1.0, strain_basis="P1d", volume_recovery_time=0.07))
        apply_transform = solver._apply_strain_basis_transform
        ratios = []

        def capture_ratio(scratch, basis_transform, stress_transform):
            apply_transform(scratch, basis_transform, stress_transform)
            offset = scratch.unilateral_strain_offset.numpy()
            mass = scratch.strain_node_particle_volume.numpy()
            active = mass > 0.0
            ratios.append(float(np.max(np.abs(offset[active]) / mass[active])))

        solver._apply_strain_basis_transform = capture_ratio
        solver.step(model.state(), model.state(), None, None, 0.02)
        test.assertGreater(ratios[0], 0.0)
        test.assertLess(ratios[0], 0.5)


def test_critical_offset_modes(test, device):
    """Rotate critical packing bounds into the strain modes, then keep the nonnegative part of each mode."""
    with wp.ScopedDevice(device):
        critical = wp.array([0.1, 0.3, -0.1, 0.2], dtype=float)
        # One element of two nodes, with modes mixing them into their sum and difference
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        eigenvectors = wp.array([[[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]]] * 2, dtype=float)
        offsets = wp.full(4, value=-0.05, dtype=float)
        wp.launch(add_critical_strain_offset, dim=4, inputs=[eigenvectors, critical, offsets])
        np.testing.assert_allclose(
            offsets.numpy(), [0.4 * inv_sqrt2 - 0.05, -0.05, 0.1 * inv_sqrt2 - 0.05, -0.05], atol=1.0e-6
        )

        # An untransformed basis clamps the bounds node by node
        offsets = wp.zeros(4, dtype=float)
        wp.launch(add_critical_strain_offset, dim=4, inputs=[wp.empty((0, 0, 0), dtype=float), critical, offsets])
        np.testing.assert_allclose(offsets.numpy(), [0.1, 0.3, 0.0, 0.2], atol=1.0e-7)


def _critical_bound_fraction(device, spacing):
    """Fraction of occupied P0 cells with an active critical bound in a closed 0.6 m box of 0.2 m voxels."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_ground_plane()
    # Walls and a lid close the box on the grid's cell faces
    for center, half in (
        ((-0.1, 0.3, 0.3), (0.1, 0.5, 0.5)),
        ((0.7, 0.3, 0.3), (0.1, 0.5, 0.5)),
        ((0.3, -0.1, 0.3), (0.5, 0.1, 0.5)),
        ((0.3, 0.7, 0.3), (0.5, 0.1, 0.5)),
        ((0.3, 0.3, 0.7), (0.5, 0.5, 0.1)),
    ):
        builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(*center), wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2]
        )
    count = round(0.6 / spacing)
    builder.add_particle_grid(
        pos=wp.vec3(0.5 * spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=count,
        dim_y=count,
        dim_z=count,
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=1.0,
        jitter=0.0,
        radius_mean=0.05,
    )
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(model, config=_config(0.2, critical_fraction=0.6))
    apply_transform = solver._apply_strain_basis_transform
    fractions = []

    def capture_bounds(scratch, basis_transform, stress_transform):
        bound = scratch.critical_strain_offset.numpy()
        occupied = scratch.strain_node_particle_volume.numpy() > 0.0
        fractions.append(float(np.mean(bound[occupied] > 0.0)))
        apply_transform(scratch, basis_transform, stress_transform)

    solver._apply_strain_basis_transform = capture_bounds
    solver.step(model.state(), model.state(), None, None, 0.01)
    return fractions[0]


def test_critical_fraction_against_walls(test, device):
    """Measure packing against the space outside colliders: flag loose material, and no packed cells at walls."""
    with wp.ScopedDevice(device):
        # Particles of 0.1 m fill the box at 0.1 m spacing, and an eighth of it at 0.2 m
        test.assertEqual(_critical_bound_fraction(device, 0.1), 0.0)
        test.assertEqual(_critical_bound_fraction(device, 0.2), 1.0)


def test_recovery_config_validation(test, device):
    """Reject invalid recovery fractions, gaps, and unsupported combinations."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.1)
        model = builder.finalize(device=device)
        for options in (
            {"volume_recovery_time": float("nan")},
            {"volume_recovery_time": 0.0},
            {"volume_recovery_time": -0.1},
            {"volume_recovery_target": 0.0},
            {"volume_recovery_target": float("inf")},
            {"critical_fraction_measurement": "box"},
            {"collider_recovery_time": float("inf")},
            {"collider_recovery_time": 0.0},
        ):
            with test.subTest(options=options), test.assertRaises(ValueError):
                SolverImplicitMPM(model, config=SolverImplicitMPM.Config(**options))


class TestImplicitMPMRecovery(unittest.TestCase):
    pass


for function in (
    test_contact_target,
    test_contact_recovery_truncated,
    test_grid_contact_recovery,
    test_grid_contact_recovery_bounded,
    test_predictive_contact_truncated,
    test_project_outside_keeps_particle_radius,
    test_sdf_gradient_normals_particle_contacts,
    test_sdf_gradient_blocks_nearest_face_at_corner,
    test_contact_shielding_keeps_binding_contacts,
    test_capped_contacts_rank_eligible_particles,
    test_sdf_gradient_gap_at_convex_edge,
    test_volume_recovery_truncated,
    test_volume_recovery_offsets,
    test_density_offset_bounded_in_p1d_modes,
    test_critical_offset_modes,
    test_critical_fraction_against_walls,
    test_recovery_config_validation,
):
    add_function_test(TestImplicitMPMRecovery, function.__name__, function, devices=get_test_devices(mode="basic"))

add_function_test(
    TestImplicitMPMRecovery,
    test_captured_query_follows_radius_growth.__name__,
    test_captured_query_follows_radius_growth,
    devices=get_cuda_test_devices(mode="basic"),
)

# Sparse grids with separate worlds build their per-world volumes on CUDA devices
add_function_test(
    TestImplicitMPMRecovery,
    test_sdf_gradient_normals_separate_worlds.__name__,
    test_sdf_gradient_normals_separate_worlds,
    devices=get_cuda_test_devices(mode="basic"),
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
