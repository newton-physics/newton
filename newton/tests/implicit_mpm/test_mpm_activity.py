# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM
from newton.solvers.experimental.mpm_activity import ParticleSleeping, ParticleStreaming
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
