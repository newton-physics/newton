# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM
from newton.solvers.experimental.mpm_activity import (
    ParticleSleeping,
    ParticleStreaming,
    ParticleStreamingCached,
    surface_meshes_from_shapes,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_sleeping(test, device):
    """Match a fully awake step, then preserve sleeping and support state across replay and reset."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for x in (0.02, 0.12, 0.42):
        builder.add_particle((x, 0.025, 0.025), (0.001, 0.0, 0.0), mass=1.0, radius=0.02)
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(ValueError, "dense"):
        ParticleSleeping(model, SolverImplicitMPM.Config(grid_type="dense"))
    cfg = SolverImplicitMPM.Config(voxel_size=0.05, max_active_cell_count=32, collider_basis="Q1", max_iterations=2)
    state, reference = model.state(), model.state()
    solver = SolverImplicitMPM(model, cfg)
    dt = 0.001
    sleeping = ParticleSleeping(model, cfg, sleep_time=2 * dt)
    wake = wp.ones(3, dtype=wp.bool, device=device)
    step_flags = wp.empty_like(model.particle_flags)
    step_mass = wp.empty_like(model.particle_mass)

    def step():
        sleeping.pre_step(state, dt, wake=wake)
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        step_flags.assign(solver._mpm_model.particle_flags)
        step_mass.assign(model.particle_mass)
        solver.step(state, state, None, None, dt)
        sleeping.post_step(state)
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)

    solver.step(reference, reference, None, None, dt)
    solver.reset(state)
    step()
    np.testing.assert_array_equal(state.particle_q.numpy(), reference.particle_q.numpy())
    np.testing.assert_array_equal(state.particle_qd.numpy(), reference.particle_qd.numpy())
    capture = None
    if wp.get_device(device).is_cuda and wp.is_mempool_enabled(device) and wp.is_conditional_graph_supported():
        with wp.ScopedCapture(device=device) as capture:
            step()

    def replay():
        if capture is not None:
            wp.capture_launch(capture.graph)
        else:
            step()

    wake.assign(np.array([True, False, False]))
    replay()
    np.testing.assert_array_equal(step_flags.numpy(), [1, 1, 1])
    sleeping.reset()
    state.mpm.particle_qd_grad.fill_(wp.mat33(np.eye(3)))
    state.mpm.particle_stress.fill_(wp.mat33(np.eye(3)))
    fields = (
        state.particle_q,
        state.particle_qd,
        state.mpm.particle_qd_grad,
        state.mpm.particle_stress,
        state.mpm.particle_elastic_strain,
        state.mpm.particle_Jp,
    )
    before = [a.numpy().copy() for a in fields]
    replay()
    np.testing.assert_array_equal(step_flags.numpy(), [1, 1, 0])
    np.testing.assert_array_equal(step_mass.numpy(), [1, 0, 1])
    np.testing.assert_array_equal(model.particle_flags.numpy(), [1, 1, 1])
    np.testing.assert_array_equal(solver._mpm_model.particle_flags.numpy(), [1, 1, 1])
    np.testing.assert_array_equal(model.particle_mass.numpy(), [1, 1, 1])
    np.testing.assert_array_equal(model.particle_inv_mass.numpy(), [1, 1, 1])
    for a, values in zip(fields, before, strict=True):
        np.testing.assert_array_equal(a.numpy()[1:], values[1:])

    # Wake the distant particle by force alone, including during captured replay.
    wake.zero_()
    state.particle_qd.zero_()
    forces = np.zeros((3, 3), dtype=np.float32)
    forces[2, 0] = 10.0
    state.particle_f.assign(forces)
    replay()
    test.assertGreater(state.particle_q.numpy()[2, 0], before[0][2, 0])
    state.particle_f.zero_()
    sleeping.reset()
    state.particle_qd.fill_(wp.vec3(1.0, 0.0, 0.0))
    replay()
    np.testing.assert_array_equal(step_flags.numpy(), [1, 1, 1])
    solver.check_sparse_grid_rebuild_status()

    # A direct request keeps the other occupants awake even after the requester leaves.
    sleeping.reset()
    state.particle_qd.zero_()
    positions = model.particle_q.numpy().copy()
    positions[1, 0] = 0.04
    state.particle_q.assign(positions)
    wake.assign(np.array([True, False, False]))
    sleeping.pre_step(state, dt, wake=wake)
    sleeping.post_step(state)
    positions[0, 0] = 0.42
    state.particle_q.assign(positions)
    for expected in (1, 1, 0):
        sleeping.pre_step(state, dt, wake=wake)
        test.assertEqual(model.particle_flags.numpy()[1], expected)
        sleeping.post_step(state)


def test_wake_column(test, device):
    """Wake material above a disturbed patch without spreading across the bed or jumping a gap."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    for x, z in ((0, 0), (0, 1), (0, 2), (0, 4), (1, 2), (2, 2)):
        builder.add_particle((x + 0.5, 0.5, z + 0.5), (0.0, 0.0, 0.0), mass=1.0, radius=0.1)
    model = builder.finalize(device=device)
    state = model.state()
    cfg = SolverImplicitMPM.Config(voxel_size=0.5, velocity_basis="Q1", collider_basis="Q1")
    sleeping = ParticleSleeping(model, cfg, sleep_time=0.0)
    wake = wp.array([True, False, False, False, False, False], dtype=wp.bool, device=device)
    for mass in (1.0, 2.0):
        # Density edits between steps must survive temporary support pinning.
        model.particle_mass.fill_(mass)
        model.particle_inv_mass.fill_(1.0 / mass)
        sleeping.pre_step(state, 0.002, wake=wake)
        np.testing.assert_array_equal(model.particle_flags.numpy(), [1, 1, 1, 0, 1, 0])
        np.testing.assert_array_equal(model.particle_mass.numpy(), [mass, mass, mass, mass, 0, mass])
        sleeping.post_step(state)
        np.testing.assert_array_equal(model.particle_mass.numpy(), mass)
        np.testing.assert_array_equal(model.particle_inv_mass.numpy(), 1.0 / mass)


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
    cfg = SolverImplicitMPM.Config(voxel_size=0.05, max_active_cell_count=64, collider_basis="Q1", max_iterations=2)
    solver = SolverImplicitMPM(model, cfg)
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
    pool = ParticleStreaming(model, cfg, **pool_args)
    pool.pre_step(state)
    np.testing.assert_array_equal(model.particle_mass.numpy(), [0, 1, 1, 1, 1, 0])
    # Both grains remain inside the new window, but only the second template site stays dynamic.
    positions = state.particle_q.numpy().copy()
    positions[1:3, 0] = [0.025, 0.05]
    state.particle_q.assign(positions)
    state.mpm.particle_Jp.fill_(0.7)
    # The rightmost ring site becomes dynamic without wrapping.
    selected = wp.array([True], dtype=wp.bool, device=device)
    pool.set_dynamic_particle_density(wp.array([4000.0], dtype=float, device=device), selected)
    state.body_q.assign(np.array([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    pool.pre_step(state)
    np.testing.assert_allclose(state.particle_q.numpy()[:, 0], [0.375, -0.125, 0.05, 0.075, 0.175, 0.275])
    np.testing.assert_allclose(model.particle_mass.numpy(), [0, 0, 0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(state.mpm.particle_Jp.numpy(), [1, 1, 0.7, 0.7, 0.7, 1])
    solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
    solver.step(state, state, None, None, 0.001)
    pool.post_step(state)
    pool.check_status()
    pool.restore()

    sleeping = ParticleSleeping(model, cfg)
    pool = ParticleStreaming(model, cfg, sleeping=sleeping, **pool_args)

    def step():
        pool.pre_step(state)
        sleeping.pre_step(state, 0.001)
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        solver.step(state, state, None, None, 0.001)
        sleeping.post_step(state)
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
        pool.post_step(state)

    step()
    capture = None
    if wp.get_device(device).is_cuda and wp.is_mempool_enabled(device) and wp.is_conditional_graph_supported():
        with wp.ScopedCapture(device=device) as capture:
            step()
    state.body_q.assign(np.array([[0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    if capture is None:
        step()
    else:
        wp.capture_launch(capture.graph)
    pool.check_status()
    solver.check_sparse_grid_rebuild_status()
    x = state.particle_q.numpy()[:, 0]
    test.assertTrue(np.all((x > 0.4) & (x < 1.0)))
    np.testing.assert_allclose(model.particle_mass.numpy(), [0, 0, 0.5, 0.5, 0.5, 0.5])
    state.mpm.particle_Jp.fill_(0.7)
    pool.reset(wp.array([False, True], dtype=wp.bool, device=device))
    pool.pre_step(state)
    np.testing.assert_allclose(state.mpm.particle_Jp.numpy(), [1, 1, 0.7, 0.7, 0.7, 0.7])
    pool.reset(wp.array([True, False], dtype=wp.bool, device=device))
    pool.pre_step(state)
    np.testing.assert_array_equal(state.mpm.particle_Jp.numpy(), np.ones(6))
    # Detach before post_step with a density change while support particles are pinned.
    sleeping.reset()
    wake = wp.array([False, False, False, True, False, False], dtype=wp.bool, device=device)
    sleeping.pre_step(state, 0.001, wake=wake)
    test.assertEqual(model.particle_mass.numpy()[2], 0.0)
    pool.set_dynamic_particle_density(wp.array([8000.0], dtype=float, device=device), selected)
    pool.restore()
    np.testing.assert_allclose(model.particle_mass.numpy(), 1.0)
    np.testing.assert_allclose(model.particle_inv_mass.numpy(), 1.0)

    with test.subTest("mesh exactly fits the pool at float32 precision"):
        square = wp.Mesh(
            points=wp.array(surface.points.numpy() * 0.35, dtype=wp.vec3, device=device), indices=surface.indices
        )
        exact = dict(pool_args, size=(0.5, 0.5), surface_mesh=[square])
        with test.assertRaisesRegex(ValueError, "contain"):
            ParticleStreaming(model, cfg, **dict(exact, size=(0.501, 0.5)))
        pool = ParticleStreaming(model, cfg, **exact)
        pool.set_dynamic_particle_density(
            wp.array([4000.0], dtype=float, device=device), wp.array([True], dtype=wp.bool, device=device)
        )
        pool.pre_step(state)
        pool.check_status()
        np.testing.assert_allclose(model.particle_mass.numpy(), [0.5] * 5 + [0.0])
        pool.restore()
        np.testing.assert_allclose(model.particle_inv_mass.numpy(), 2.0)

    with test.subTest("retry only missed reset sites"):
        # The sloping edge leaves a hole at the wrapped site (0.575, 0).
        pool_args["surface_mesh"] = wp.Mesh(
            points=wp.array(
                [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.08, 1.0, 0.0), (-1.0, 1.0, 0.0)], dtype=wp.vec3, device=device
            ),
            indices=surface.indices,
        )
        state.body_q.assign(model.body_q)
        pool = ParticleStreaming(model, cfg, **pool_args)
        pool.pre_step(state)
        pool.check_status()
        state.mpm.particle_Jp.fill_(0.7)
        pool.reset()
        state.body_q.assign(np.array([[0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        pool.pre_step(state)
        with test.assertRaisesRegex(RuntimeError, "surface mesh"):
            pool.check_status()
        state.mpm.particle_Jp.fill_(0.8)
        state.body_q.assign(model.body_q)
        pool.pre_step(state)
        pool.check_status()
        pool.restore()
        np.testing.assert_allclose(state.mpm.particle_Jp.numpy()[[2, 4]], [1.0, 0.8])

    with test.subTest("wrap below ten micrometers"):
        model.particle_q.assign(model.particle_q.numpy() * 1.0e-5)
        pool_args.update(size=(4.0e-6, 4.0e-6), margin=1.0e-6, tile_size=1.0e-6, surface_mesh=surface)
        pool = ParticleStreaming(model, cfg, **pool_args)
        pool.pre_step(state)
        state.body_q.assign(np.array([[1.0e-6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        pool.pre_step(state)
        pool.check_status()
        np.testing.assert_allclose(state.particle_q.numpy()[0, 0], 3.75e-6, rtol=1.0e-6)
        pool.restore()


def test_cached_streaming_restores_left_sand(test, device):
    """Restore the sand a cached pool left with its history and generate newly reached ground."""
    tile, depth, radius = 0.2, 0.1, 0.025
    lattice = np.arange(radius, tile, 2.0 * radius)
    template = np.array([(x, y, z) for x in lattice for y in lattice for z in (-0.075, -0.025)], dtype=np.float32)
    tiles_per_pool, spare = 16, 1.5

    def sort_rows(positions):
        """Order whole positions, so that a particle is compared with itself whatever slot it returns to."""
        return positions[np.lexsort(np.round(positions, 4).T[::-1])]

    def make_pool(properties=None, *, gravity=-9.81, **settings):
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        body = builder.add_body(is_kinematic=True)
        for i in range(int(spare * tiles_per_pool * len(template))):
            position = tuple(template[i % len(template)] + (0.0, 0.0, depth))
            builder.add_particle(pos=position, vel=(0.0, 0.0, 0.0), mass=1.0, radius=radius)
        builder.add_ground_plane()
        model = builder.finalize(device=device)
        model.set_gravity((0.0, 0.0, gravity))
        config = SolverImplicitMPM.Config(grid_type="sparse", voxel_size=0.05)
        state = model.state()
        corners = [(-2.0, -2.0, depth), (2.0, -2.0, depth), (2.0, 2.0, depth), (-2.0, 2.0, depth)]
        surface = wp.Mesh(
            points=wp.array(corners, dtype=wp.vec3, device=device),
            indices=wp.array([0, 1, 2, 0, 2, 3], dtype=int, device=device),
        )
        arguments = {
            "body_indices": [[body]],
            "size": (0.4, 0.4),
            "margin": 0.2,
            "tile_size": tile,
            "surface_mesh": surface,
            "world_origins": [(0.0, 0.0, 0.0)],
            "tile_template": template,
            "tile_radius": radius,
            "max_cached_particles_per_world": 4 * tiles_per_pool * len(template),
            "max_visited_tiles_per_world": 64,
            "settle_time_s": 0.05,
            "settle_speed": 1.0,
            "settle_dt": 0.005,
            "cache_property": properties,
        }
        arguments.update(settings)
        return model, state, ParticleStreamingCached(model, config, **arguments)

    with test.subTest("rejected settings"):
        # a pool of 0.9 m is four and a half tiles wide
        with test.assertRaisesRegex(ValueError, "whole number of tiles"):
            make_pool(margin=0.25)
        # a row of anchors is padded at its end only
        with test.assertRaisesRegex(ValueError, "at the end only"):
            make_pool(body_indices=[[0, -1, 0]])
        with test.assertRaisesRegex(ValueError, "at least one tracked body"):
            make_pool(body_indices=[[]])
        with test.assertRaisesRegex(ValueError, "Settling time"):
            make_pool(settle_dt=0.0)
        with test.assertRaisesRegex(ValueError, "tile radius"):
            make_pool(tile_radius=0.0)
        # the part of this rectangle that lies on the surface mesh is narrower than the pool
        with test.assertRaisesRegex(ValueError, "within the world's surface mesh"):
            make_pool(world_bounds=[(1.5, -0.5, 2.5, 0.5)])

    model, state, pool = make_pool()
    # no pool is placed before the first update
    test.assertEqual(pool.visited_tiles(0).shape, (0, 2))

    def loaded():
        return (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0

    def move(x):
        state.body_q.assign(np.array([[x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        pool.pre_step(state)
        pool.post_step(state)
        pool.check_status()

    move(0.0)
    test.assertEqual(int(loaded().sum()), tiles_per_pool * len(template))
    # only the window carries mass; the ring is kinematic
    test.assertEqual(int((model.particle_mass.numpy() > 0.0).sum()), 4 * len(template))

    def window():
        return model.particle_mass.numpy() > 0.0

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
        # the sixteen tiles under the pool and the eight it left hold sand
        tiles = pool.visited_tiles(0)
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
        mask = wp.ones(1, dtype=wp.bool, device=device)
        pool.set_dynamic_particle_density(wp.array([2000.0], dtype=float, device=device), mask)
        for invalid in (np.nan, 1.0e-36):
            pool.set_dynamic_particle_density(wp.array([invalid], dtype=float, device=device), mask)
        move(0.0)
        np.testing.assert_allclose(model.particle_mass.numpy()[window()], 2000.0 * (2.0 * radius) ** 3)
        np.testing.assert_array_equal(np.isclose(state.mpm.particle_Jp.numpy(), 0.7) & loaded(), window())
        np.testing.assert_allclose(sort_rows(state.particle_q.numpy()[window()]), before, atol=1.0e-6)
        test.assertEqual(pool.particle_cache.cached_particle_counts, (tiles_per_pool * len(template),))

        # Excavate an entire tile. The renderer must keep hiding its untouched surface, even when empty.
        q = state.particle_q.numpy().copy()
        q[window() & (q[:, 0] < 0) & (q[:, 1] < 0), 0] += tile
        state.particle_q.assign(q)
        move(6.0 * tile)
        test.assertTrue(np.any((pool.visited_tiles(0) == (-1, -1)).all(axis=1)))
        move(0.0)
        test.assertEqual(int(loaded().sum()), tiles_per_pool * len(template))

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

    with test.subTest("forces of reused slots"):
        model, state, pool = make_pool()
        move(0.0)
        state.particle_f.fill_(wp.vec3(1.0, 0.0, 0.0))
        move(6.0 * tile)
        np.testing.assert_array_equal(state.particle_f.numpy()[loaded()], 0.0)

    with test.subTest("world bounds"):
        # the only tile-aligned pool inside this rectangle spans 0.2 m to 1.0 m along x
        model, state, pool = make_pool(world_bounds=[(0.1, -0.5, 1.1, 0.5)])
        move(0.0)
        x = state.particle_q.numpy()[loaded()][:, 0]
        test.assertGreaterEqual(float(x.min()), 0.2)
        test.assertLessEqual(float(x.max()), 1.0)

    with test.subTest("odd window follows a continuous anchor in the world's tile grid"):
        model, state, pool = make_pool(size=(tile, tile), world_origins=[(0.05, 0.0, 0.0)])
        for x in (0.149, 0.151):
            move(x)
            test.assertAlmostEqual(float(pool.patch_centers.numpy()[0, 0, 0]), 0.15, places=6)
            test.assertAlmostEqual(float(state.particle_q.numpy()[loaded(), 0].mean()), 0.15, delta=1.0e-3)

    with test.subTest("failed saves preserve particles and report overflow until reset"):
        model, state, pool = make_pool(max_cached_particles_per_world=1)
        move(0.0)
        with test.assertRaisesRegex(RuntimeError, "particle cache capacity"):
            move(6.0 * tile)
        test.assertEqual(
            int(loaded().sum()) + pool.particle_cache.cached_particle_counts[0], tiles_per_pool * len(template)
        )
        with test.assertRaises(RuntimeError):
            pool.check_status()
        pool.reset()
        move(0.0)
        test.assertEqual(int(loaded().sum()), tiles_per_pool * len(template))

    with test.subTest("visited tile capacity"):
        model, state, pool = make_pool(max_visited_tiles_per_world=1)
        with test.assertRaisesRegex(RuntimeError, "visited tile capacity"):
            move(0.0)

    with test.subTest("whole tiles on slot exhaustion"):
        model, state, pool = make_pool(size=(0.6, 0.6), tile_template=template[:-1])
        for _ in range(2):
            with test.assertRaisesRegex(RuntimeError, "simulation slots"):
                move(0.0)
            test.assertEqual(int(loaded().sum()) % (len(template) - 1), 0)

    with test.subTest("single layer"):
        # one layer of particles has no height to lose when it settles
        single = template[template[:, 2] > -0.05]
        model, state, pool = make_pool(tile_template=single, gravity=0.0)
        move(0.0)
        test.assertEqual(int(loaded().sum()), tiles_per_pool * len(single))
        np.testing.assert_allclose(state.mpm.particle_stress.numpy()[loaded()], 0.0, atol=1.0e-5)

    with test.subTest("solver steps"):
        # the solver follows the paged masses, radii and flags through the notification, also in a captured graph
        model, state, pool = make_pool()
        pool.pre_step(state)
        solver = SolverImplicitMPM(
            model, SolverImplicitMPM.Config(grid_type="sparse", voxel_size=0.05, max_active_cell_count=4096)
        )

        def step():
            pool.pre_step(state)
            solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
            solver.step(state, state, None, None, 0.005)
            pool.post_step(state)

        initial_height = state.particle_q.numpy()[window(), 2].mean()
        step()
        test.assertLess(state.particle_q.numpy()[window(), 2].mean(), initial_height)
        graph = None
        if wp.get_device(device).is_cuda and wp.is_mempool_enabled(device) and wp.is_conditional_graph_supported():
            with wp.ScopedCapture(device) as capture:
                step()
            graph = capture.graph
        state.mpm.particle_Jp.assign(np.where(window(), 0.7, 1.0).astype(np.float32))
        for x in (2.0 * tile, 0.0):
            state.body_q.assign(np.array([[x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
            for _ in range(5):
                if graph is None:
                    step()
                else:
                    wp.capture_launch(graph)
        pool.check_status()
        test.assertTrue(np.isfinite(state.particle_q.numpy()[loaded()]).all())
        marked = np.isclose(state.mpm.particle_Jp.numpy(), 0.7, atol=0.05)
        np.testing.assert_array_equal(marked & loaded(), window())


def test_streaming_places_sand_on_each_worlds_shapes(test, device):
    """Place each world's pool on the surface shapes of its own world."""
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
    state = model.state()
    args = {
        "model": model,
        "config": SolverImplicitMPM.Config(grid_type="sparse", voxel_size=0.05),
        "size": (0.4, 0.4),
        "margin": 0.2,
        "tile_size": tile,
        "surface_mesh": surface_meshes_from_shapes(model, beds),
        "world_origins": origins,
        "tile_template": template,
        "tile_radius": radius,
        "max_cached_particles_per_world": 64 * len(template),
        "max_visited_tiles_per_world": 64,
        "settle_time_s": 0.05,
        "settle_speed": 1.0,
        "settle_dt": 0.005,
    }
    with test.subTest("anchor from another world"), test.assertRaisesRegex(ValueError, "own world"):
        ParticleStreamingCached(body_indices=anchors[::-1], **args)
    pool = ParticleStreamingCached(body_indices=anchors, **args)
    friction = model.mpm.friction.numpy().copy()
    friction[0] += 0.1
    model.mpm.friction.assign(friction)
    with test.subTest("mixed material in one world"), test.assertRaisesRegex(ValueError, "friction"):
        ParticleStreamingCached(body_indices=anchors, **args)
    model.mpm.friction.fill_(float(friction[1]))
    pool.pre_step(state)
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
    with test.assertRaisesRegex(ValueError, "at least one valid shape index"):
        surface_meshes_from_shapes(model, [])


class TestMPMActivity(unittest.TestCase):
    """Exercise standalone activity helpers with real implicit MPM steps."""


add_function_test(
    TestMPMActivity, "test_wake_column", test_wake_column, devices=get_test_devices(mode="basic"), check_output=False
)
add_function_test(
    TestMPMActivity, "test_sleeping", test_sleeping, devices=get_test_devices(mode="basic"), check_output=False
)
add_function_test(
    TestMPMActivity,
    "test_streaming_recycles_only_leaving_sites",
    test_streaming_recycles_only_leaving_sites,
    devices=get_test_devices(mode="basic"),
    check_output=False,
)
add_function_test(
    TestMPMActivity,
    "test_cached_streaming_restores_left_sand",
    test_cached_streaming_restores_left_sand,
    devices=get_test_devices(mode="basic"),
    check_output=False,
)
add_function_test(
    TestMPMActivity,
    "test_streaming_places_sand_on_each_worlds_shapes",
    test_streaming_places_sand_on_each_worlds_shapes,
    devices=get_test_devices(mode="basic"),
    check_output=False,
)
