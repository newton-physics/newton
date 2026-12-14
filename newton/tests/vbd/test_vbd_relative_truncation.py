# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise relative motion at VBD self-contact checkpoints."""

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import MODULE_LOAD_OUTPUT_RE, NewtonTestCase, add_function_test, get_test_devices

_DT = 1.0 / 600.0
_GAP = 0.0008


def _add_sheet(builder, height):
    builder.add_cloth_grid(
        pos=wp.vec3(-0.08, -0.08, height),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=2,
        dim_y=2,
        cell_x=0.08,
        cell_y=0.08,
        mass=0.025 / 9,
        particle_radius=0.003,
    )


def _sheets(device, heights, ground=False):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for height in heights:
        _add_sheet(builder, height)
    if ground:
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
    return _make_solver(builder, device)


def _make_solver(builder, device):
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_mu = 0.0
    solver = newton.solvers.SolverVBD(
        model,
        iterations=1,
        particle_enable_self_contact=True,
        particle_self_contact_relative_truncation=True,
        particle_self_contact_margin=_GAP,
        particle_self_contact_gap=_GAP,
        collision_frequency_type={
            newton.solvers.SolverBase.CollisionSlot.SOFT_SELF_CONTACT: newton.solvers.SolverBase.CollisionFrequencyType.PRE_INIT
        },
    )
    return model, solver


def test_cofalling_layers(test, device):
    """Preserve common ballistic motion beyond the detection radius without allowing layers to swap."""
    model, solver = _sheets(device, (0.0, 0.03))
    state, other = model.state(), model.state()
    bounds = solver._relative_truncation.upper
    np.testing.assert_allclose(np.sort(bounds.numpy()[:, 2]), [0.0, 0.03])
    x = state.particle_q.numpy().copy()
    half = len(x) // 2
    v = state.particle_qd.numpy().copy()
    for approaching in (False, True):
        with test.subTest(opposite_velocities=approaching):
            x[half:, 2] = 0.004 if approaching else _GAP
            state.particle_q.assign(x)
            v[:, 2] = -2.0
            if approaching:
                v[:half, 2] = 2.0
            state.particle_qd.assign(v)
            solver.rebuild_bvh(state)
            np.testing.assert_allclose(np.sort(bounds.numpy()[:, 2]), x[::half, 2])
            solver.step(state, other, None, None, _DT)
            z = other.particle_q.numpy()[:, 2]
            if approaching:
                test.assertGreater(np.min(z[half:] - z[:half]), 0.0)
            else:
                np.testing.assert_allclose(z - x[:, 2], (-2.0 - 9.81 * _DT) * _DT, atol=2e-7)


def test_mixed_world_component(test, device):
    """A global sheet connected to a local one must still collide with other worlds."""
    builder = newton.ModelBuilder()
    for height in (0.03, 0.004):
        builder.begin_world()
        _add_sheet(builder, height)
        builder.end_world()
    start = builder.particle_count
    _add_sheet(builder, 0.0)
    builder.add_spring(0, start, 1.0e3, 0.0, 0.0)
    model, solver = _make_solver(builder, device)
    state = model.state()
    solver._collision_detection_penetration_free(state)
    # Move both connected sheets up and the second world's sheet down.
    d = np.zeros((model.particle_count, 3), dtype=np.float32)
    d[:, 2] = 0.003
    other_world = model.particle_world.numpy() == 1
    d[other_world, 2] = -0.003
    solver.particle_displacements.assign(d)
    solver._penetration_free_truncation(state, None)
    z = state.particle_q.numpy()[:, 2]
    test.assertGreater(np.min(z[other_world]), np.max(z[start:]))


def test_independent_motion(test, device):
    """Keep a free sheet moving when another sheet touches the table."""
    model, solver = _sheets(device, (0.003, 0.2), ground=True)
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.0015)
    contacts = pipeline.contacts()
    state, other = model.state(), model.state()
    v = state.particle_qd.numpy().copy()
    half = len(v) // 2
    v[:half, 0] = -1.0
    # Cancel the first gravity kick so the sliding sheet is undeformed at release.
    v[:half, 2] = 9.81 * _DT
    v[half:] = (1.2, 0.0, -0.6)
    state.particle_qd.assign(v)
    pipeline.collide(state, contacts)
    test.assertGreater(contacts.soft_contact_count.numpy()[0], 0)
    solver.step(state, other, None, contacts, _DT)
    velocity = other.particle_qd.numpy()
    v[half:, 2] -= 9.81 * _DT
    np.testing.assert_allclose(velocity[half:], v[half:], atol=2e-5)
    np.testing.assert_allclose(velocity[:half, :2], v[:half, :2], atol=2e-5)
    mass = model.particle_mass.numpy()
    test.assertAlmostEqual(mass @ velocity[:, 0], mass @ v[:, 0], delta=1e-6)

    # Removing the table frees the normal motion in the very next step.
    v[:, 2] = -1.0
    other.particle_qd.assign(v)
    solver.step(other, state, None, None, _DT)
    np.testing.assert_allclose(state.particle_qd.numpy()[:, 2], -1.0 - 9.81 * _DT, atol=2e-5)


def test_free_rotation(test, device):
    """Pass a rigid turn through truncation while keeping the world-space displacement history."""
    model, solver = _sheets(device, (0.0,))
    state = model.state()
    x = state.particle_q.numpy().copy()
    angle = 0.08
    c, s = np.cos(angle), np.sin(angle)
    target = x @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    solver._collision_detection_penetration_free(state)
    solver.particle_displacements.assign((target - x).astype(np.float32))
    solver._penetration_free_truncation(state, None)
    np.testing.assert_allclose(state.particle_q.numpy(), target, atol=1e-7)
    np.testing.assert_allclose(solver.particle_displacements.numpy(), target - x, atol=1e-7)

    # A locally rigid anchor must not exempt the other end of a deforming sheet.
    target[-1, 2] += 0.03
    solver.particle_displacements.assign((target - x).astype(np.float32))
    solver._penetration_free_truncation(state, None)
    test.assertLess(np.max(np.abs(state.particle_q.numpy()[:, 2])), _GAP)


class TestVBDRelativeTruncation(NewtonTestCase):
    def setUp(self):
        self.allowOutputRegex(MODULE_LOAD_OUTPUT_RE, stream="stdout")


for test_fn in (test_cofalling_layers, test_mixed_world_component, test_independent_motion, test_free_rotation):
    add_function_test(TestVBDRelativeTruncation, test_fn.__name__, test_fn, devices=get_test_devices())
