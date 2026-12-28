# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM
from newton.solvers.experimental.mpm_activity import ParticleSleeping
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


class TestMPMActivity(unittest.TestCase):
    """Exercise standalone activity helpers with real implicit MPM steps."""


add_function_test(
    TestMPMActivity, "test_wake_column", test_wake_column, devices=get_test_devices(mode="basic"), check_output=False
)
add_function_test(
    TestMPMActivity, "test_sleeping", test_sleeping, devices=get_test_devices(mode="basic"), check_output=False
)
