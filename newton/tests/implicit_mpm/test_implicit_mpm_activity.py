# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Protect captured sleeping, compact particle identity, and fail-closed capacity handling."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.implicit_mpm.implicit_mpm_model import ImplicitMPMModel
from newton._src.solvers.implicit_mpm.particle_activity import ParticleActivity
from newton._src.solvers.implicit_mpm.solver_implicit_mpm import (
    _require_conditional_allocations,
    _UnsupportedConditionalAllocations,
)
from newton.solvers import SolverImplicitMPM
from newton.tests.unittest_utils import add_function_test, get_selected_cuda_test_devices

HISTORY_FIELDS = ("particle_qd_grad", "particle_Jp", "particle_stress", "particle_elastic_strain", "particle_transform")


def _make_scene(device, *, worlds=1, collider=False, particle_bases=False, colored_contacts=False):
    """Build a small heterogeneous bed whose logical and spatial particle orders differ."""
    local = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(local)
    locations = [(x, y, z) for x in range(24) for y in range(2) for z in range(2)]
    order = np.random.default_rng(17).permutation(len(locations))
    if colored_contacts:
        # Keep a forced contact at the last eligible ID, beyond a compact pool's last slot.
        contact_slot = int(np.flatnonzero(order == locations.index((12, 0, 0)))[0])
        order[-1], order[contact_slot] = order[contact_slot], order[-1]
    for index in order:
        x, y, z = locations[index]
        local.add_particle(
            pos=(0.0125 + 0.025 * x, 0.0125 + 0.025 * y, 0.0125 + 0.025 * z),
            vel=(0.0, 0.0, 0.0),
            mass=0.0075 + 0.0025 * (index % 4),
            radius=0.01 + 0.001 * (index % 3),
            custom_attributes={
                "mpm:young_modulus": 8000.0 + 1500.0 * (index % 5),
                "mpm:poisson_ratio": 0.15 + 0.02 * (index % 4),
                "mpm:yield_pressure": 1.0e7,
                "mpm:yield_stress": 1.0e7,
                "mpm:tensile_yield_ratio": 1.0,
            },
        )
    local.add_particle(pos=(0.2625, 0.0125, 0.0125), vel=(0.0, 0.0, 0.0), mass=1000.0, radius=0.0125, flags=0)
    local.add_ground_plane(height=-0.05)
    if collider:
        body = local.add_body(xform=wp.transform(wp.vec3(2.0, 0.025, 0.025), wp.quat_identity()), is_kinematic=True)
        local.add_shape_sphere(body, radius=0.025, cfg=local.ShapeConfig(density=0.0))
    if worlds > 1:
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(builder)
        for _ in range(worlds):
            builder.add_world(local)
    else:
        builder = local
    model = builder.finalize(device=device)

    def make_solver(*, collider_velocity_mode="forward", velocity_basis=None):
        solver = SolverImplicitMPM(
            model,
            SolverImplicitMPM.Config(
                grid_type="sparse",
                voxel_size=0.05,
                max_active_cell_count=512,
                velocity_basis=velocity_basis or ("B2" if particle_bases else "Q1"),
                strain_basis="pic8" if particle_bases else "P0",
                collider_basis="pic8" if particle_bases or colored_contacts else "Q1",
                max_iterations=5,
                tolerance=0.0,
                warmstart_mode="particles",
                separate_worlds=worlds > 1,
                reuse_grid_topology=True,
                collider_velocity_mode=collider_velocity_mode,
            ),
            enable_timers=False,
        )
        solver.set_particle_sleeping(
            sleep_time=0.02,
            collider_margin=0.025,
            velocity_threshold=0.1,
            strain_threshold=1.0e6,
            stress_threshold=1.0e6,
            collider_lookahead=0.0,
        )
        return solver

    return model, make_solver


def _snapshot(state):
    return {
        "particle_q": state.particle_q.numpy().copy(),
        "particle_qd": state.particle_qd.numpy().copy(),
        **{name: getattr(state.mpm, name).numpy().copy() for name in HISTORY_FIELDS},
    }


def _assert_state(state, expected, *, mask=slice(None), exact=True):
    for name, values in expected.items():
        array = getattr(state, name) if name in ("particle_q", "particle_qd") else getattr(state.mpm, name)
        if exact:
            np.testing.assert_array_equal(array.numpy()[mask], values[mask])
        else:
            np.testing.assert_allclose(array.numpy()[mask], values[mask], rtol=2.0e-4, atol=2.0e-5)


def _require_capture(test, device):
    if not wp.is_mempool_enabled(device):
        test.skipTest("CUDA graph capture requires the Warp memory pool")
    if not wp.is_conditional_graph_supported():
        test.skipTest("Guarded MPM requires CUDA conditional graphs")
    try:
        _require_conditional_allocations(wp.get_device(device).alias)
    except _UnsupportedConditionalAllocations as error:
        test.skipTest(str(error))


def test_activity_request_safety(test, device):
    """Exercise classification edge cases without requiring CUDA capture support."""
    local = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(local)
    for x in (0.0975, 0.1125, 0.2025, 0.4025):
        local.add_particle(pos=(x, 0.0125, 0.0125), vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.01)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(2):
        builder.add_world(local)
    model = builder.finalize(device=device)
    mpm = ImplicitMPMModel(model, SolverImplicitMPM.Config(voxel_size=0.05, separate_worlds=True))
    base_material_flags = wp.clone(mpm.material_particle_flags)
    base_density = wp.clone(mpm.particle_density)

    def make_activity(*, prescribed=False, **parameters):
        mpm.particle_flags.assign(model.particle_flags)
        mpm.material_particle_flags.assign(base_material_flags)
        mpm.particle_density.assign(base_density)
        if prescribed:
            material_flags = base_material_flags.numpy()
            material_flags[0] = 0
            mpm.material_particle_flags.assign(material_flags)
        activity = ParticleActivity(
            model,
            mpm,
            voxel_size=0.05,
            patch_size=0.1,
            velocity_threshold=0.01,
            strain_threshold=0.1,
            stress_threshold=0.05,
            sleep_time=0.0,
            collider_margin=0.0,
            collider_lookahead=0.0,
            **parameters,
        )
        return activity, model.state()

    def update(activity, state, dt=0.005):
        activity.update(state, dt, mpm.collider, None, True)

    # A prescribed particle remains classified awake even at rest. Its actual
    # translation or affine motion, rather than that mode, must retain support.
    for affine in (False, True):
        activity, state = make_activity(prescribed=True, planning_interval=4)
        if affine:
            gradients = np.zeros((model.particle_count, 3, 3), dtype=np.float32)
            gradients[0, 0, 0] = 0.2
            state.mpm.particle_qd_grad.assign(gradients)
        else:
            velocities = np.zeros((model.particle_count, 3), dtype=np.float32)
            velocities[0, 0] = -0.02  # Sweep away from the stationary neighbor.
            state.particle_qd.assign(velocities)
        for _ in range(4):
            update(activity, state)
            np.testing.assert_array_equal(activity.activity.numpy(), [2, 1, 0, 0, 0, 0, 0, 0])
        state.particle_qd.zero_()
        state.mpm.particle_qd_grad.zero_()
        update(activity, state)
        np.testing.assert_array_equal(activity.activity.numpy(), [2, 0, 0, 0, 0, 0, 0, 0])
        update(activity, state)
        np.testing.assert_array_equal(activity.activity.numpy(), [2, 0, 0, 0, 0, 0, 0, 0])

    # The next tick falls between planning passes. A force must wake previously
    # sleeping dynamic material even with zero translation and affine motion.
    forces = np.zeros((model.particle_count, 3), dtype=np.float32)
    forces[1, 0] = 0.001
    state.particle_f.assign(forces)
    update(activity, state)
    np.testing.assert_array_equal(activity.activity.numpy(), [2, 2, 1, 0, 0, 0, 0, 0])

    # Both planning and urgent per-tick sweeps must fail conservatively within
    # the particle's world when a finite velocity's displacement overflows.
    for interval, min_count in ((1, 1), (4, 1), (1, 2)):
        activity, state = make_activity(planning_interval=interval, min_moving_particles=min_count)
        update(activity, state)
        velocities = np.zeros((model.particle_count, 3), dtype=np.float32)
        velocities[0, 0] = 1.0e19
        dt = 20.0
        if min_count > 1:
            # Exercise count-gated transport separately from urgent spill motion.
            positions = state.particle_q.numpy()
            positions[1] = positions[0]
            state.particle_q.assign(positions)
            velocities[:2, 0] = 0.02
            dt = 1.0e22
        state.particle_qd.assign(velocities)
        update(activity, state, dt=dt)
        np.testing.assert_array_equal(activity.activity.numpy(), [2, 2, 2, 2, 0, 0, 0, 0])

    # At two-voxel patch size, B2 and B3 particles at x=1.95h and 4.05h
    # share node 3h despite being two patches apart; the latter is support.
    activity, state = make_activity(support_radius=2)
    forces = np.zeros((model.particle_count, 3), dtype=np.float32)
    forces[0, 0] = 0.001
    state.particle_f.assign(forces)
    update(activity, state)
    np.testing.assert_array_equal(activity.activity.numpy(), [2, 1, 1, 0, 0, 0, 0, 0])


def test_captured_sleep_support_and_dirty_wake(test, device):
    """Retain B-spline support and dormant history through captured collider wakes."""
    _require_capture(test, device)
    model, make_solver = _make_scene(device, collider=True)
    solver, state = make_solver(velocity_basis="B2"), model.state()
    positions = model.particle_q.numpy()
    flags, masses = model.particle_flags.numpy().copy(), model.particle_mass.numpy().copy()
    materials = {name: getattr(model.mpm, name).numpy().copy() for name in ("young_modulus", "poisson_ratio")}
    eligible = (flags & int(newton.ParticleFlags.ACTIVE)) != 0
    force = np.zeros((model.particle_count, 3), dtype=np.float32)
    source = np.flatnonzero(eligible & (positions[:, 0] > 0.075) & (positions[:, 0] < 0.1))[0]
    support = np.flatnonzero(eligible & (positions[:, 0] > 0.2) & (positions[:, 0] < 0.225))[0]
    # Moving away keeps transport sweeps from waking the two-patch support target.
    force[source, 0] = -0.003
    state.particle_f.assign(force)
    for _ in range(5):
        solver.step(state, state, None, None, 0.005)
    test.assertEqual(solver.particle_activity.numpy()[support], 1)
    test.assertGreater(np.linalg.norm(state.mpm.particle_stress.numpy()), 1.0e-6)
    state.clear_forces()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, state, None, None, 0.005)
    graph = capture.graph
    pointers = (state.particle_q.ptr, state.particle_qd.ptr, state.mpm.particle_Jp.ptr, solver.step_status.ptr)
    for _ in range(10):
        wp.capture_launch(graph)
    np.testing.assert_array_equal(solver.particle_activity.numpy()[eligible], 0)
    test.assertEqual(solver._scratchpad.grid.cell_grid.get_active_stats().voxel_count, 0)
    frozen = _snapshot(state)
    grains = solver.sample_render_grains(state, grains_per_particle=2)
    frozen_grains = grains.numpy().copy()
    solver.update_render_grains(state, state, grains, dt=0.005)
    np.testing.assert_array_equal(grains.numpy(), frozen_grains)
    for _ in range(3):
        wp.capture_launch(graph)
    _assert_state(state, frozen)
    # Out-of-place output starts with fresh buffers and must inherit dormant history.
    copied = model.state()
    solver.step(state, copied, None, None, 0.005)
    _assert_state(copied, frozen)

    # With zero optional lookahead, the current step still sweeps to x=0.4.
    # Neither the current sphere at x=0.8 nor its previous pose touches the bed.
    state.body_q.assign([wp.transform(wp.vec3(0.8, 0.025, 0.025), wp.quat_identity())])
    state.body_qd.assign([wp.spatial_vector(-80.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
    wp.capture_launch(graph)
    test.assertTrue(np.any(solver.particle_activity.numpy()[eligible & (positions[:, 0] > 0.45)] == 2))
    # Enter the SDF query band to exercise the resulting contact response.
    state.body_q.assign([wp.transform(wp.vec3(0.55, 0.025, 0.025), wp.quat_identity())])
    state.body_qd.assign([wp.spatial_vector(-0.5, 0.0, 0.0, 0.0, 0.0, 0.0)])
    for _ in range(3):
        wp.capture_launch(graph)
    modes = solver.particle_activity.numpy()
    test.assertTrue(np.any(modes[eligible & (positions[:, 0] > 0.45)] == 2))
    test.assertTrue(np.any(modes == 1))
    remote = eligible & (positions[:, 0] < 0.1)
    np.testing.assert_array_equal(modes[remote], 0)
    _assert_state(state, frozen, mask=remote)
    test.assertGreater(np.linalg.norm(state.particle_qd.numpy()[positions[:, 0] > 0.3]), 1.0e-6)
    test.assertGreater(solver._scratchpad.grid.cell_grid.get_active_stats().voxel_count, 0)
    test.assertEqual(
        pointers, (state.particle_q.ptr, state.particle_qd.ptr, state.mpm.particle_Jp.ptr, solver.step_status.ptr)
    )
    np.testing.assert_array_equal(model.particle_flags.numpy(), flags)
    np.testing.assert_array_equal(model.particle_mass.numpy(), masses)
    for name, values in materials.items():
        np.testing.assert_array_equal(getattr(model.mpm, name).numpy(), values)
    solver.check_sparse_grid_rebuild_status()
    with wp.ScopedCapture(device=device) as reset_capture:
        solver.reset(state, flags=0)
    wp.capture_launch(reset_capture.graph)
    wp.capture_launch(graph)
    np.testing.assert_array_equal(solver.particle_activity.numpy()[eligible], 2)
    test.assertEqual(int(solver.step_status.numpy()[0]), 0)

    # Backward mode must ignore stale prescribed velocity and follow pose motion.
    backward = make_solver(collider_velocity_mode="backward", velocity_basis="B3")
    backward_state = model.state()
    backward_state.body_q.assign([wp.transform(wp.vec3(1.2, 0.025, 0.025), wp.quat_identity())])
    backward_state.particle_f.assign(force)
    for _ in range(5):
        backward.step(backward_state, backward_state, None, None, 0.005)
    test.assertEqual(backward.particle_activity.numpy()[support], 1)
    backward_state.clear_forces()
    for _ in range(10):
        backward.step(backward_state, backward_state, None, None, 0.005)
    np.testing.assert_array_equal(backward.particle_activity.numpy()[eligible], 0)
    backward_state.body_q.assign([wp.transform(wp.vec3(0.8, 0.025, 0.025), wp.quat_identity())])
    backward_state.body_qd.assign([wp.spatial_vector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
    with wp.ScopedCapture(device=device) as backward_capture:
        backward.step(backward_state, backward_state, None, None, 0.005)
    wp.capture_launch(backward_capture.graph)
    test.assertTrue(np.any(backward.particle_activity.numpy()[eligible & (positions[:, 0] > 0.45)] == 2))
    backward.check_sparse_grid_rebuild_status()


def test_working_set_equivalence(test, device, *, particle_bases=False, page_size=0, colored_contacts=False):
    """Match full sleeping storage when compact evaluation changes IDs across overlapping worlds."""
    _require_capture(test, device)
    model, make_solver = _make_scene(device, worlds=2, particle_bases=particle_bases, colored_contacts=colored_contacts)
    variants = 3 if page_size else 2
    solvers, states = [make_solver() for _ in range(variants)], [model.state() for _ in range(variants)]
    positions, worlds = model.particle_q.numpy(), model.particle_world.numpy()
    flags, masses = model.particle_flags.numpy().copy(), model.particle_mass.numpy().copy()
    eligible = (flags & int(newton.ParticleFlags.ACTIVE)) != 0
    targets = [
        np.flatnonzero(eligible & (worlds == world) & (positions[:, 0] > x) & (positions[:, 0] < x + 0.05))[0]
        for world, x in ((0, 0.25), (1, 0.5), (1, 0.1))
    ]
    if page_size:
        # Logical pages intentionally contain spatially distant particles. One
        # lane must sleep while its distant page neighbor remains awake.
        for first in np.flatnonzero(eligible & (worlds == 1) & (positions[:, 0] > 0.45)):
            same_page = np.arange(model.particle_count) // page_size == first // page_size
            neighbors = np.flatnonzero(same_page & eligible & (worlds == 1) & (positions[:, 0] < 0.2))
            if len(neighbors):
                targets[1], targets[2] = first, neighbors[0]
                break
        else:
            test.fail("The scene must contain distant active IDs in one logical page")
    force = np.zeros((model.particle_count, 3), dtype=np.float32)
    force[targets[:2], 0] = 0.0003
    if particle_bases or colored_contacts:
        mesh = wp.Mesh(
            points=wp.array(
                [(-2.0, -2.0, 0.02), (2.0, -2.0, 0.02), (2.0, 2.0, 0.02), (-2.0, 2.0, 0.02)],
                dtype=wp.vec3,
                device=device,
            ),
            indices=wp.array([0, 1, 2, 0, 2, 3], dtype=int, device=device),
            velocities=wp.zeros(4, dtype=wp.vec3, device=device),
        )
        contact = eligible & (positions[:, 0] > 0.2) & (positions[:, 0] < 0.4) & (positions[:, 2] < 0.02)
        force[contact, 0], force[contact, 2] = 0.002, -0.01
        for solver in solvers:
            solver.setup_collider(collider_meshes=[mesh], collider_friction=[0.3])
    for solver, state in zip(solvers, states, strict=True):
        state.mpm.particle_Jp.assign(np.linspace(0.73, 0.97, model.particle_count, dtype=np.float32))
        state.particle_f.assign(force)
        for _ in range(10):
            solver.step(state, state, None, None, 0.005)
    reference, compact = solvers[0], solvers[-1]
    capacity = 192 if particle_bases or colored_contacts else 160
    for index, (solver, state) in enumerate(zip(solvers[1:], states[1:], strict=True), start=1):
        variant_page_size = page_size if index == len(solvers) - 1 else 0
        variant_capacity = (
            ((model.particle_count + page_size - 1) // page_size) * page_size if variant_page_size else capacity
        )
        solver.set_particle_working_set(
            state, particle_capacity=variant_capacity, page_size=variant_page_size, max_active_cell_count=128
        )
    if not page_size:
        test.assertLess(compact.particle_working_set_capacity, model.particle_count)
    if particle_bases or colored_contacts:
        for solver in solvers:
            solver._last_step_data.ws_impulse_field.dof_values.zero_()
    graphs = []
    for solver, state in zip(solvers, states, strict=True):
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, state, None, None, 0.005)
        graphs.append(capture.graph)
    for step in range(10 if page_size else 6):
        if step == 2:
            force[targets[1], 0], force[targets[2], 1] = 0.0, -0.0003
            for state in states:
                state.particle_f.assign(force)
        frozen = _snapshot(states[-1])
        for graph in graphs:
            wp.capture_launch(graph)
        if colored_contacts and step == 0:
            scratch = compact._scratchpad
            rows = np.flatnonzero(np.diff(scratch.collider_matrix.offsets.numpy()) > 0)
            nodes = scratch._collision_space_restriction.space_partition.space_node_indices().numpy()[rows]
            contact_ids = scratch.collision_pic.cell_particle_indices.numpy()[nodes]
            test.assertTrue(np.any(contact_ids >= compact.particle_working_set_capacity))
        for state in states[1:]:
            _assert_state(state, _snapshot(states[0]), exact=False)
        modes = compact.particle_activity.numpy()
        np.testing.assert_array_equal(modes, reference.particle_activity.numpy())
        _assert_state(states[-1], frozen, mask=modes != 2)
    if page_size:
        test.assertEqual(targets[1] // page_size, targets[2] // page_size)
        test.assertEqual(modes[targets[1]], 0)
        test.assertEqual(modes[targets[2]], 2)
    test.assertTrue(np.any(compact.particle_activity.numpy() == 1))
    for solver in solvers:
        solver.check_sparse_grid_rebuild_status()
    if particle_bases or colored_contacts:
        impulses = [solver._last_step_data.ws_impulse_field.dof_values.numpy() for solver in solvers]
        for values in impulses:
            test.assertEqual(values.shape, (model.particle_count, 3))
            test.assertGreater(np.linalg.norm(values, axis=1).max(), 1.0e-8)
            np.testing.assert_array_equal(values[~eligible], 0.0)
        np.testing.assert_allclose(impulses[1], impulses[0], rtol=2.0e-4, atol=2.0e-5)
    np.testing.assert_array_equal(model.particle_flags.numpy(), flags)
    np.testing.assert_array_equal(model.particle_mass.numpy(), masses)


def test_captured_overflow_reset(test, device, *, grid_overflow=False):
    """Freeze the full state on either capacity fault until an explicit captured reset."""
    _require_capture(test, device)
    model, make_solver = _make_scene(device, worlds=1 if grid_overflow else 2)
    solver, state = make_solver(), model.state()
    for _ in range(10):
        solver.step(state, state, None, None, 0.005)
    eligible = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
    np.testing.assert_array_equal(solver.particle_activity.numpy()[eligible], 0)
    state.mpm.particle_Jp.fill_(0.81)
    state.mpm.particle_qd_grad.fill_(wp.mat33(0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1))
    page_size = 0 if grid_overflow else 8
    solver.set_particle_working_set(
        state,
        particle_capacity=model.particle_count if grid_overflow else page_size,
        page_size=page_size,
        max_active_cell_count=1 if grid_overflow else 512,
    )
    solver.step(state, state, None, None, 0.005)
    test.assertEqual(int(solver.step_status.numpy()[0]), 0)
    previous = _snapshot(state)
    grains = solver.sample_render_grains(state, grains_per_particle=2)
    previous_grains = grains.numpy().copy()
    with wp.ScopedCapture(device=device) as step_capture:
        solver.step(state, state, None, None, 0.005)
        solver.update_particle_frames(state, state, 0.005)
        solver.update_render_grains(state, state, grains, 0.005)
    graph = step_capture.graph
    force = np.zeros((model.particle_count, 3), dtype=np.float32)
    force[eligible, 0] = 0.0001
    state.particle_f.assign(force)
    wp.capture_launch(graph)
    test.assertNotEqual(int(solver.step_status.numpy()[0]), 0)
    with test.assertRaises(RuntimeError):
        solver.check_sparse_grid_rebuild_status()
    _assert_state(state, previous)
    np.testing.assert_array_equal(grains.numpy(), previous_grains)
    copied = model.state()
    solver.update_particle_frames(state, copied, 0.005)
    np.testing.assert_array_equal(copied.mpm.particle_transform.numpy(), previous["particle_transform"])
    state.clear_forces()
    wp.capture_launch(graph)
    test.assertNotEqual(int(solver.step_status.numpy()[0]), 0)
    _assert_state(state, previous)
    np.testing.assert_array_equal(grains.numpy(), previous_grains)
    reset_mask = None if grid_overflow else wp.zeros(model.world_count + 1, dtype=wp.bool, device=device)
    with wp.ScopedCapture(device=device) as reset_capture:
        solver.reset(state, world_mask=reset_mask, flags=0)
    if reset_mask is not None:
        wp.capture_launch(reset_capture.graph)
        test.assertNotEqual(int(solver.step_status.numpy()[0]), 0)
        _assert_state(state, previous)
        selected_worlds = np.zeros(model.world_count + 1, dtype=bool)
        selected_worlds[0] = True
        reset_mask.assign(selected_worlds)
    wp.capture_launch(reset_capture.graph)
    test.assertEqual(int(solver.step_status.numpy()[0]), 0)
    np.testing.assert_array_equal(solver.particle_activity.numpy()[eligible], 2)
    if reset_mask is not None:
        # The reset changes no active ID: the same oversized population must
        # be rejected again, rather than reusing an empty pool as valid.
        wp.capture_launch(graph)
        test.assertNotEqual(int(solver.step_status.numpy()[0]), 0)
        with test.assertRaises(RuntimeError):
            solver.check_particle_working_set_status()
        _assert_state(state, previous)
    del graph, step_capture, reset_capture
    capacity = ((model.particle_count + page_size - 1) // page_size) * page_size if page_size else model.particle_count
    solver.set_particle_working_set(state, particle_capacity=capacity, page_size=page_size, max_active_cell_count=512)
    state.particle_f.assign(force)
    solver.step(state, state, None, None, 0.005)
    with wp.ScopedCapture(device=device) as recovered:
        solver.step(state, state, None, None, 0.005)
    wp.capture_launch(recovered.graph)
    solver.check_sparse_grid_rebuild_status()
    test.assertEqual(int(solver.step_status.numpy()[0]), 0)
    test.assertGreater(np.linalg.norm(state.particle_qd.numpy()[eligible]), 0.0)


def test_material_change_retains_velocity_partition(test, device):
    """Refresh material and eligibility used by an already captured adaptive step."""
    _require_capture(test, device)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for x in (0.0125, 0.0375):
        builder.add_particle(
            pos=(x, 0.0125, 0.0125),
            vel=(0.0, 0.0, 0.0),
            mass=0.01,
            radius=0.01,
            custom_attributes={"mpm:young_modulus": 1.0e15},
        )
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(
        model,
        SolverImplicitMPM.Config(
            voxel_size=0.05,
            max_active_cell_count=128,
            velocity_basis="Q1",
            strain_basis="P0",
            collider_basis="Q1",
            max_iterations=5,
            warmstart_mode="none",
            reuse_grid_topology=True,
        ),
    )
    state = model.state()
    solver.set_particle_sleeping(sleep_time=1.0)
    solver.step(state, state, None, None, 0.005)
    state.particle_f.assign(np.array([[0.001, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32))
    with wp.ScopedCapture(device=device) as step_capture:
        solver.step(state, state, None, None, 0.005)
    with wp.ScopedCapture(device=device) as refresh_capture:
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
    model.mpm.young_modulus.fill_(1.0e4)
    wp.capture_launch(refresh_capture.graph)
    wp.capture_launch(step_capture.graph)
    solver.check_sparse_grid_rebuild_status()
    test.assertTrue(np.isfinite(state.mpm.particle_stress.numpy()).all())
    test.assertGreater(np.linalg.norm(state.mpm.particle_stress.numpy()), 1.0e-6)

    flags = model.particle_flags.numpy()
    flags[0] &= ~int(newton.ParticleFlags.ACTIVE)
    model.particle_flags.assign(flags)
    position = state.particle_q.numpy()[0].copy()
    wp.capture_launch(refresh_capture.graph)
    wp.capture_launch(step_capture.graph)
    solver.check_sparse_grid_rebuild_status()
    test.assertEqual(int(solver.particle_activity.numpy()[0]), 0)
    np.testing.assert_array_equal(state.particle_q.numpy()[0], position)


def test_streaming_recycles_only_leaving_sites(test, device):
    """Keep overlapping sand and recycle the leaving strip across an anchor move."""
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    body = builder.add_body(is_kinematic=True)
    for i, x in enumerate((-0.225, -0.125, -0.025, 0.075, 0.175, 0.275)):
        corner = 0.05 * (i % 2)
        builder.add_particle(pos=(x, corner, 0.025 + corner), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.025)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(grid_type="dense", voxel_size=0.05))
    state = model.state()
    surface = wp.Mesh(
        points=wp.array(
            [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)], dtype=wp.vec3, device=device
        ),
        indices=wp.array([0, 1, 2, 0, 2, 3], dtype=int, device=device),
    )
    pool_args = {
        "body_indices": [body],
        "size": (0.4, 0.4),
        "margin": 0.1,
        "tile_size": 0.1,
        "surface_mesh": surface,
        "world_origins": [(0.0, 0.0, 0.0)],
        "spawn_heights": [0.0],
    }
    pool = solver.set_particle_streaming(state, **pool_args)
    pool.update(state)
    np.testing.assert_array_equal(model.particle_mass.numpy(), [0, 1, 1, 1, 1, 0])

    velocity = np.ones((6, 3), dtype=np.float32)
    state.particle_qd.assign(velocity)
    state.mpm.particle_Jp.fill_(0.7)
    if wp.get_device(device).is_cuda and wp.is_conditional_graph_supported():
        with wp.ScopedCapture(device=device) as capture:
            pool.update(state)
            pool.post_step(state)
    else:
        capture = None
    state.body_q.assign(np.array([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    if capture is not None:
        wp.capture_launch(capture.graph)
    else:
        pool.update(state)
        pool.post_step(state)
    pool.check_status()
    np.testing.assert_allclose(state.particle_q.numpy()[:, 0], [0.375, -0.125, -0.025, 0.075, 0.175, 0.275])
    np.testing.assert_array_equal(model.particle_mass.numpy(), [0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(state.particle_qd.numpy()[2:5], velocity[2:5])
    np.testing.assert_allclose(state.mpm.particle_Jp.numpy()[2:5], 0.7)
    np.testing.assert_allclose(state.mpm.particle_Jp.numpy()[[0, 1, 5]], 1.0)

    del capture
    with test.subTest("public controller type"):
        test.assertIsInstance(pool, newton.solvers.ParticleStreaming)
    with test.subTest("canonical world mask"):
        pool.reset(wp.array([False, True], dtype=wp.bool, device=device))
        pool.update(state)
        np.testing.assert_allclose(state.mpm.particle_Jp.numpy()[2:5], 0.7)
        pool.reset(wp.array([True, False], dtype=wp.bool, device=device))
        pool.update(state)
        np.testing.assert_array_equal(state.mpm.particle_Jp.numpy(), np.ones(6, dtype=np.float32))

    solver.set_particle_streaming(state, body_indices=None)
    np.testing.assert_array_equal(model.particle_mass.numpy(), np.ones(6, dtype=np.float32))

    with test.subTest("masses after a density change"):
        # disabling the pool restores the mass of the new density with its inverse
        pool = solver.set_particle_streaming(state, **pool_args)
        pool.set_dynamic_particle_density(
            wp.array([3000.0], dtype=float, device=device), wp.array([True], dtype=wp.bool, device=device)
        )
        solver.set_particle_streaming(state, body_indices=None)
        mass, inv_mass = model.particle_mass.numpy(), model.particle_inv_mass.numpy()
        test.assertFalse(np.isclose(mass, 1.0).any())
        np.testing.assert_allclose(mass * inv_mass, 1.0, rtol=1.0e-6)

    with test.subTest("fixed grid"):
        fixed = SolverImplicitMPM(model, SolverImplicitMPM.Config(grid_type="fixed", voxel_size=0.05))
        with test.assertRaisesRegex(ValueError, "non-fixed grid"):
            fixed.set_particle_streaming(state, **pool_args)


def test_cached_streaming_restores_left_sand(test, device):
    """Sand that a cached pool leaves comes back with its history; newly reached ground is generated."""
    tile, depth, radius = 0.2, 0.1, 0.025
    lattice = np.arange(radius, tile, 2.0 * radius)
    template = np.array([(x, y, z) for x in lattice for y in lattice for z in (-0.075, -0.025)], dtype=np.float32)
    tiles_per_pool, spare = 16, 1.5

    def sort_rows(positions):
        """Order whole positions, so that a particle is compared with itself whatever slot it returns to."""
        return positions[np.lexsort(np.round(positions, 4).T[::-1])]

    def make_pool(properties=None, **settings):
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        body = builder.add_body(is_kinematic=True)
        for i in range(int(spare * tiles_per_pool * len(template))):
            position = tuple(template[i % len(template)] + (0.0, 0.0, depth))
            builder.add_particle(pos=position, vel=(0.0, 0.0, 0.0), mass=1.0, radius=radius)
        builder.add_ground_plane()
        model = builder.finalize(device=device)
        solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(grid_type="sparse", voxel_size=0.05))
        state = model.state()
        corners = [(-2.0, -2.0, depth), (2.0, -2.0, depth), (2.0, 2.0, depth), (-2.0, 2.0, depth)]
        surface = wp.Mesh(
            points=wp.array(corners, dtype=wp.vec3, device=device),
            indices=wp.array([0, 1, 2, 0, 2, 3], dtype=int, device=device),
        )
        cache = {
            "depth": depth,
            "tile_template": template,
            "tile_radius": radius,
            "max_cached_particles_per_world": 4 * tiles_per_pool * len(template),
            "max_visited_tiles_per_world": 64,
            "settle_time_s": 0.05,
            "settle_speed": 1.0,
            "settle_dt": 0.005,
        }
        if properties is not None:
            cache["cache_property"] = properties
        arguments = {
            "body_indices": [[body]],
            "size": (0.4, 0.4),
            "margin": 0.2,
            "tile_size": tile,
            "surface_mesh": surface,
            "world_origins": [(0.0, 0.0, 0.0)],
            "particle_cache": cache,
        }
        arguments.update(settings)
        pool = solver.set_particle_streaming(state, **arguments)
        return model, state, pool

    with test.subTest("rejected settings"):
        # a pool of 0.9 m is four and a half tiles wide
        with test.assertRaisesRegex(ValueError, "whole number of tiles"):
            make_pool(margin=0.25)
        # a row of anchors is padded at its end only
        with test.assertRaisesRegex(ValueError, "at the end only"):
            make_pool(body_indices=[[0, -1, 0]])

    model, state, pool = make_pool()
    test.assertIsInstance(pool, newton.solvers.CachedParticleStreaming)
    # no pool is placed before the first update
    test.assertEqual(pool.sand_tiles(0).shape, (0, 2))

    def loaded():
        return (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0

    def move(x):
        state.body_q.assign(np.array([[x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        pool.update(state)
        pool.post_step(state)
        pool.check_status()

    move(0.0)
    test.assertEqual(int(loaded().sum()), tiles_per_pool * len(template))
    # only the window carries mass; the ring is kinematic
    test.assertEqual(int((model.particle_mass.numpy() > 0.0).sum()), 4 * len(template))

    def window():
        return model.particle_mass.numpy() > 0.0

    # mark the window's sand, move so that half of it leaves the pool, and come back
    state.mpm.particle_Jp.assign(np.where(window(), 0.7, 1.0).astype(np.float32))
    revision = pool.resting_revision
    move(2.0 * tile)
    marked = np.isclose(state.mpm.particle_Jp.numpy(), 0.7)
    test.assertEqual(int((marked & loaded()).sum()), 2 * len(template))
    with test.subTest("sand that is not simulated"):
        # the eight tiles the pool left are saved, and twelve tiles form the ring around the window
        test.assertGreater(pool.resting_revision, revision)
        positions, radii = pool.resting_particles(0)
        test.assertEqual(positions.shape[0], (8 + 12) * len(template))
        test.assertEqual(radii.shape[0], positions.shape[0])
        x = positions.numpy()[:, 0]
        test.assertTrue(np.all((x > -2.0 * tile) & (x < 4.0 * tile)))
        # none of it lies in the dynamic window, which is now centered two tiles along x
        y = positions.numpy()[:, 1]
        test.assertFalse(np.any((np.abs(x - 2.0 * tile) < tile) & (np.abs(y) < tile)))
        test.assertIs(pool.solver.particle_streaming, pool)
        # the sixteen tiles under the pool and the eight it left hold sand
        tiles = pool.sand_tiles(0)
        test.assertEqual(tiles.shape, (24, 2))
        test.assertEqual((int(tiles[:, 0].min()), int(tiles[:, 0].max())), (-2, 3))
        test.assertEqual((int(tiles[:, 1].min()), int(tiles[:, 1].max())), (-2, 1))
        # the template's top layer is 0.025 m below the surface, and a particle is 0.025 m in radius
        test.assertAlmostEqual(pool.untouched_sand_height, 0.0, delta=0.01)
    test.assertFalse((marked & window()).any())
    move(0.0)
    marked = np.isclose(state.mpm.particle_Jp.numpy(), 0.7)
    np.testing.assert_array_equal(marked & loaded(), window())
    test.assertEqual(int(loaded().sum()), tiles_per_pool * len(template))

    # a reset forgets the history
    pool.reset()
    move(0.0)
    test.assertFalse(np.isclose(state.mpm.particle_Jp.numpy()[loaded()], 0.7).any())
    test.assertEqual(int(window().sum()), 4 * len(template))

    with test.subTest("jump farther than the pool"):
        # every tile of the pool leaves at once and a whole new pool is generated; jumping back restores it
        model, state, pool = make_pool()
        move(0.0)
        state.mpm.particle_Jp.assign(np.where(window(), 0.7, 1.0).astype(np.float32))
        before = sort_rows(state.particle_q.numpy()[window()])
        move(6.0 * tile)
        test.assertEqual(int(loaded().sum()), tiles_per_pool * len(template))
        test.assertEqual(int(window().sum()), 4 * len(template))
        test.assertFalse(np.isclose(state.mpm.particle_Jp.numpy()[loaded()], 0.7).any())
        test.assertEqual(pool.particle_cache.cached_particle_counts, (tiles_per_pool * len(template),))
        np.testing.assert_allclose(state.particle_q.numpy()[loaded()][:, 0].mean(), 6.0 * tile, atol=1.0e-3)
        move(0.0)
        np.testing.assert_array_equal(np.isclose(state.mpm.particle_Jp.numpy(), 0.7) & loaded(), window())
        np.testing.assert_allclose(sort_rows(state.particle_q.numpy()[window()]), before, atol=1.0e-6)
        test.assertEqual(pool.particle_cache.cached_particle_counts, (tiles_per_pool * len(template),))

    with test.subTest("selected properties"):
        # only the stress is kept in the store: sand that left the pool returns with its stress and position,
        # and with the default plastic volume ratio
        model, state, pool = make_pool(["particle_stress"])
        test.assertEqual(pool.particle_cache.saved.plastic.shape[0], 0)
        test.assertGreater(pool.particle_cache.saved.stress.shape[0], 0)
        move(0.0)
        stress = np.where(window()[:, None, None], 3.0 * np.eye(3), 0.0).astype(np.float32)
        state.mpm.particle_stress.assign(stress)
        state.mpm.particle_Jp.assign(np.where(window(), 0.7, 1.0).astype(np.float32))
        move(2.0 * tile)
        move(0.0)
        np.testing.assert_allclose(state.mpm.particle_stress.numpy()[window()][:, 0, 0], 3.0)
        # half of the window stayed in the pool's ring, the other half came back from the store
        plastic = state.mpm.particle_Jp.numpy()[window()]
        test.assertEqual(int(np.isclose(plastic, 0.7).sum()), 2 * len(template))
        test.assertEqual(int(np.isclose(plastic, 1.0).sum()), 2 * len(template))
        with test.assertRaisesRegex(ValueError, "Unknown cached particle properties"):
            make_pool(["velocity"])


def test_streaming_places_sand_on_each_worlds_shapes(test, device):
    """With surface shapes, each world's pool rests on the test bed of its own world."""
    tile, radius = 0.2, 0.025
    lattice = np.arange(radius, tile, 2.0 * radius)
    template = np.array([(x, y, z) for x in lattice for y in lattice for z in (0.025, 0.075)], dtype=np.float32)
    origins, tops = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)], [0.3, 0.6]
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    anchors, beds = [], []
    for origin, top in zip(origins, tops, strict=True):
        world = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(world)
        world.add_body(xform=wp.transform(origin, wp.quat_identity()), is_kinematic=True)
        world.add_shape_box(
            -1, xform=wp.transform((origin[0], origin[1], top - 0.1), wp.quat_identity()), hx=1.0, hy=1.0, hz=0.1
        )
        for i in range(24 * len(template)):
            world.add_particle(pos=tuple(template[i % len(template)]), vel=(0.0, 0.0, 0.0), mass=1.0, radius=radius)
        anchors.append(builder.body_count)
        beds.append(builder.shape_count)
        builder.add_world(world)
    model = builder.finalize(device=device)
    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(grid_type="sparse", voxel_size=0.05))
    state = model.state()
    pool = solver.set_particle_streaming(
        state,
        body_indices=[[anchor] for anchor in anchors],
        size=(0.4, 0.4),
        margin=0.2,
        tile_size=tile,
        surface_shapes=beds,
        world_origins=origins,
        particle_cache={
            "depth": 0.1,
            "tile_template": template,
            "tile_radius": radius,
            "max_cached_particles_per_world": 64 * len(template),
            "max_visited_tiles_per_world": 64,
            "settle_time_s": 0.05,
            "settle_speed": 1.0,
            "settle_dt": 0.005,
        },
    )
    pool.update(state)
    pool.check_status()
    test.assertEqual(len({mesh.id for mesh in pool.surface_meshes}), 2)
    loaded = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
    worlds, q = model.particle_world.numpy(), state.particle_q.numpy()
    highest = []
    for world, (origin, top) in enumerate(zip(origins, tops, strict=True)):
        sand = q[loaded & (worlds == world)]
        test.assertEqual(len(sand), 16 * len(template))
        # the sand lies in the layer on its own bed's top
        test.assertTrue(np.all((sand[:, 2] > top) & (sand[:, 2] < top + 0.1)))
        np.testing.assert_allclose(sand[:, 0].mean(), origin[0], atol=1.0e-3)
        highest.append(sand[:, 2].max())
    np.testing.assert_allclose(highest[1] - highest[0], tops[1] - tops[0], atol=1.0e-5)
    with test.assertRaisesRegex(ValueError, "either the streaming surface mesh or the shapes"):
        solver.set_particle_streaming(state, body_indices=None)
        solver.set_particle_streaming(state, body_indices=[[a] for a in anchors], world_origins=origins)


class TestImplicitMPMActivity(unittest.TestCase):
    """Exercise graph replay through public sleeping, working-set, and reset APIs."""


add_function_test(
    TestImplicitMPMActivity,
    "test_activity_request_safety",
    test_activity_request_safety,
    devices=["cpu"],
    check_output=False,
)

add_function_test(
    TestImplicitMPMActivity,
    "test_streaming_recycles_only_leaving_sites",
    test_streaming_recycles_only_leaving_sites,
    devices=["cpu", *get_selected_cuda_test_devices(mode="basic")],
    check_output=False,
)

add_function_test(
    TestImplicitMPMActivity,
    "test_cached_streaming_restores_left_sand",
    test_cached_streaming_restores_left_sand,
    devices=get_selected_cuda_test_devices(mode="basic"),
    check_output=False,
)

add_function_test(
    TestImplicitMPMActivity,
    "test_streaming_places_sand_on_each_worlds_shapes",
    test_streaming_places_sand_on_each_worlds_shapes,
    devices=get_selected_cuda_test_devices(mode="basic"),
    check_output=False,
)

for function in (
    test_captured_sleep_support_and_dirty_wake,
    test_working_set_equivalence,
    test_captured_overflow_reset,
    test_material_change_retains_velocity_partition,
):
    add_function_test(
        TestImplicitMPMActivity,
        function.__name__,
        function,
        devices=get_selected_cuda_test_devices(mode="basic"),
        check_output=False,
    )
add_function_test(
    TestImplicitMPMActivity,
    "test_working_set_pages",
    test_working_set_equivalence,
    devices=get_selected_cuda_test_devices(mode="basic"),
    page_size=8,
    check_output=False,
)
add_function_test(
    TestImplicitMPMActivity,
    "test_working_set_point_bases",
    test_working_set_equivalence,
    devices=get_selected_cuda_test_devices(mode="basic"),
    particle_bases=True,
    check_output=False,
)
add_function_test(
    TestImplicitMPMActivity,
    "test_grid_overflow_reset",
    test_captured_overflow_reset,
    devices=get_selected_cuda_test_devices(mode="basic"),
    grid_overflow=True,
    check_output=False,
)

add_function_test(
    TestImplicitMPMActivity,
    "test_working_set_colored_contacts",
    test_working_set_equivalence,
    devices=get_selected_cuda_test_devices(mode="basic"),
    colored_contacts=True,
    check_output=False,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
