# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check bottle material scaling, fluid boundaries, and liquid reconstruction."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.examples.multiphysics._bottle import (
    BottleFluid,
    BottleSurface,
    _coupled_density_corrections,
    _coupled_density_multipliers,
    _coupled_shell_contacts,
    _mesh_boundary_flags,
    _sample_density_boundary,
    _sample_shell_contacts,
)
from newton.examples.multiphysics._bottle_coupling import BottleCoupling
from newton.examples.multiphysics.example_franka_bottle_squeeze import (
    _BOTTLE_CENTER,
    _BOTTLE_HEIGHT,
    _bottle_mesh,
    _bottle_radius,
    _pet_bending_properties,
    _water_samples,
)
from newton.solvers import SolverVBD
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices


def test_water_xpbd_pressure_history(test, device):
    """Converge isolated compliant pressure and preserve its captured neighbor grid."""
    points = wp.array([[-16.0, -16.0, -10.0], [16.0, -16.0, -10.0], [0.0, 16.0, -10.0]], dtype=wp.vec3, device=device)
    fluid = BottleFluid(
        [[0.0, 0.0, 0.0]],
        1.0 / 2.6,
        points,
        [0, 1, 2],
        floor=-20.0,
        mouth_height=20.0,
        iterations=3,
        bulk_modulus=100.0,
        device=device,
    )
    # An isolated over-dense sample has no positional gradient. Finite
    # compliance must still admit a well-defined pressure equilibrium.
    fluid.volume = 1.1 * 64.0 * np.pi * fluid.h**3 / 315.0
    dt = 0.01
    fluid.step(points, dt)
    np.testing.assert_allclose(fluid.densities.numpy(), [1.1], atol=1.0e-6)
    test.assertLess(float(fluid.multipliers.numpy()[0]), 0.0)
    np.testing.assert_allclose(
        fluid.densities.numpy() - 1.0 + (fluid.compliance / dt**2) * fluid.multipliers.numpy(), 0.0, atol=1.0e-6
    )
    test.assertLess(float(abs(fluid.multiplier_deltas.numpy()[0])), 1.0e-6)

    if wp.get_device(device).is_cuda:
        velocity, inverse_mass = wp.zeros_like(points), wp.zeros(3, dtype=float, device=device)
        with wp.ScopedCapture(device=device) as capture:
            fluid.step_two_way(points, velocity, inverse_mass, dt)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(fluid.densities.numpy(), [1.1], atol=1.0e-6)
        test.assertLess(float(fluid.multipliers.numpy()[0]), 0.0)
        # Rebuilding an unrelated float32 grid must not change the captured
        # fluid grid descriptor. Keep both the grid and its point alive.
        unrelated_positions = wp.array([[1000.0, 1000.0, 1000.0]], dtype=wp.vec3, device=device)
        unrelated_grid = wp.HashGrid(64, 64, 64, device=device)
        unrelated_grid.build(unrelated_positions, 10.0)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(fluid.densities.numpy(), [1.1], atol=1.0e-6)
        test.assertLess(float(fluid.multipliers.numpy()[0]), 0.0)


def test_water_xpbd_resting_bottle(test, device):
    """Keep resting water contained over repeated fluid substeps."""
    vertices, triangles = _bottle_mesh(32, 28)
    shell = wp.array(100.0 * (vertices + _BOTTLE_CENTER), dtype=wp.vec3, device=device)
    positions, spacing = _water_samples(4096, seed=42)
    fluid = BottleFluid(
        positions,
        spacing,
        shell,
        triangles,
        floor=76.0,
        mouth_height=100.0 * (_BOTTLE_CENTER[2] + _BOTTLE_HEIGHT),
        iterations=8,
        device=device,
    )
    test.assertEqual(fluid.compliance, 0.0)
    for _ in range(120):
        fluid.step(shell, 1.0 / 480.0)
    settled = fluid.positions.numpy() * 0.01
    heights = settled[:, 2] - _BOTTLE_CENTER[2]
    radii = np.linalg.norm(settled[:, :2] - _BOTTLE_CENTER[:2], axis=1)
    test.assertTrue(np.isfinite(settled).all())
    test.assertLessEqual(float(np.max(radii - _bottle_radius(heights))), 0.001)
    test.assertLess(float(heights.max()), _BOTTLE_HEIGHT)
    np.testing.assert_array_equal(fluid.inside_bottle.numpy(), np.ones(len(positions), dtype=np.int32))


def test_water_xpbd_moving_mouth(test, device):
    """Release water through the displaced opening below its initial height."""
    vertices, triangles = _bottle_mesh(32, 28)
    initial = 100.0 * (vertices + _BOTTLE_CENTER)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(0.1), -np.sin(0.1)], [0.0, np.sin(0.1), np.cos(0.1)]])
    mouth = initial[-32:].mean(axis=0)
    deformed = (initial - mouth) @ rotation.T + mouth - [0.0, 0.0, 0.5]
    center = deformed[-32:].mean(axis=0)
    normal = rotation[:, 2]
    positions = center + np.array([-0.2, 0.2])[:, None] * normal
    fluid = BottleFluid(
        positions,
        0.25,
        wp.array(initial, dtype=wp.vec3, device=device),
        triangles,
        floor=76.0,
        mouth_height=float(mouth[2]),
        iterations=2,
        device=device,
    )
    endpoint = wp.array(deformed, dtype=wp.vec3, device=device)
    fluid.step(endpoint, 1.0e-5)
    np.testing.assert_array_equal(fluid.shell_previous.numpy(), initial.astype(np.float32))
    np.testing.assert_array_equal(fluid.shell_points.numpy(), endpoint.numpy())
    np.testing.assert_array_equal(fluid.inside_bottle.numpy(), [1, 0])


def test_water_xpbd_substep_reset(test, device):
    """Discard previous substep multipliers while preserving fluid state."""
    points = wp.array([[-16.0, -16.0, -10.0], [16.0, -16.0, -10.0], [0.0, 16.0, -10.0]], dtype=wp.vec3, device=device)
    positions = np.stack(np.meshgrid(*([np.arange(4) * 0.35] * 3), indexing="ij"), axis=-1).reshape(-1, 3)
    options = {"floor": -20.0, "mouth_height": 20.0, "iterations": 4, "device": device, "bulk_modulus": 100.0}
    fresh = BottleFluid(positions, 1.0, points, [0, 1, 2], **options)
    reused = BottleFluid(positions, 1.0, points, [0, 1, 2], **options)
    reused.multipliers.fill_(-100.0)
    fresh.step(points, 0.01)
    reused.step(points, 0.01)
    np.testing.assert_allclose(reused.positions.numpy(), fresh.positions.numpy(), atol=1.0e-6)
    np.testing.assert_allclose(reused.velocities.numpy(), fresh.velocities.numpy(), atol=1.0e-6)
    np.testing.assert_allclose(reused.multipliers.numpy(), fresh.multipliers.numpy(), atol=1.0e-6)
    test.assertTrue(np.any(fresh.multipliers.numpy() < 0.0))


def test_water_shell_contact(test, device):
    """Block slow and fast wall crossings on both sides, but leave openings clear."""
    points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    mass, dt = 2.0, 0.05

    def contact(
        previous,
        target,
        inverse_mass,
        *,
        floor=-10.0,
        contained=False,
        mouth_height=10.0,
        mouth_plane=None,
        iterations=1,
    ):
        count = len(target)
        q = wp.array(target, dtype=wp.vec3, device=device)
        inside = wp.full(count, int(contained), dtype=int, device=device)
        plane = wp.array(
            [mouth_plane if mouth_plane is not None else (0.0, 0.0, 1.0, -mouth_height)], dtype=wp.vec4, device=device
        )
        boundary_flags = wp.array(_mesh_boundary_flags(indices.numpy(), len(points)), dtype=wp.uint8, device=device)
        faces = wp.empty(count, dtype=int, device=device)
        weights, gradients = (
            wp.empty(count, dtype=wp.vec3, device=device),
            wp.empty(count, dtype=wp.vec3, device=device),
        )
        gaps, load = wp.empty(count, dtype=float, device=device), wp.zeros(len(points), dtype=float, device=device)
        shell_delta, reaction = wp.zeros_like(points), wp.zeros_like(points)
        old = wp.array(previous, dtype=wp.vec3, device=device)
        inverse_mass = wp.array(inverse_mass, dtype=float, device=device)
        for _ in range(iterations):
            load.zero_()
            wp.launch(
                _sample_shell_contacts,
                count,
                inputs=[
                    mesh.id,
                    indices,
                    boundary_flags,
                    points,
                    old,
                    q,
                    inside,
                    plane,
                    0.1,
                    1.0,
                    faces,
                    weights,
                    gradients,
                    gaps,
                    load,
                ],
                device=device,
            )
            wp.launch(
                _coupled_shell_contacts,
                count,
                inputs=[
                    indices,
                    q,
                    inside,
                    plane,
                    0.1,
                    floor,
                    inverse_mass,
                    mass,
                    dt,
                    faces,
                    weights,
                    gradients,
                    gaps,
                    load,
                    shell_delta,
                    reaction,
                ],
                device=device,
            )
        return q.numpy(), shell_delta.numpy(), reaction.numpy(), inside.numpy()

    # Two wall sides, crossings beyond the proximity search, an open triangle
    # boundary, and proximity-only contact without crossing the wall.
    start = [[0.2, 0.2, z] for z in (0.3, -0.3, 0.3, -0.3)]
    start += [[0.8, 0.8, 0.3], [0.8, 0.8, -0.3], [0.2, 0.2, 0.3], [0.2, 0.2, -0.3]]
    target = np.array(
        [[*p[:2], z] for p, z in zip(start, (-0.05, 0.05, -2.0, 2.0, -0.05, 0.05, 0.02, -0.02), strict=True)],
        dtype=np.float32,
    )
    # Frictionless ray contact must retain travel tangent to the wall.
    target[:4, :2] = [[0.35, 0.25], [0.25, 0.35], [0.3, 0.25], [0.25, 0.3]]
    q, *_ = contact(start, target, np.zeros(3))
    expected = target.copy()
    expected[[0, 1, 2, 3, 6, 7], 2] = [0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
    np.testing.assert_allclose(q, expected, atol=1.0e-6)

    # Continuous wall contact must cancel a predicted escape above the mouth.
    q, _, _, inside = contact([[0.2, 0.2, -0.3]], [[0.2, 0.2, 2.0]], np.zeros(3), contained=True, mouth_height=0.5)
    np.testing.assert_allclose(q, [[0.2, 0.2, -0.1]], atol=1.0e-6)
    np.testing.assert_array_equal(inside, [1])

    # A center can pass the open rim below the mean-plane radius guard.
    # Its next physical step on the exterior face must not pull it back in.
    previous, inside = [[0.5, 0.05, -0.1]], np.array([1], dtype=np.int32)
    for target in ([[0.5, -0.09, 0.12]], [[0.5, 0.05, 0.2]]):
        q, dq, reaction, inside = contact(
            previous,
            target,
            np.zeros(3),
            contained=bool(inside[0]),
            mouth_plane=(0.0, -1.0, 0.0, 0.0),
        )
        np.testing.assert_allclose(q, target, atol=1.0e-7)
        np.testing.assert_array_equal(dq, np.zeros((3, 3)))
        np.testing.assert_array_equal(reaction, np.zeros((3, 3)))
        np.testing.assert_array_equal(inside, [0])
        previous = q

    # Clear finite-edge and corner contacts release the contained flag even
    # while the center remains within the mean-plane radius guard.
    target = np.array([[0.5, -0.09, 0.09], [-0.06, -0.06, 0.09]], dtype=np.float32)
    q, dq, reaction, inside = contact(
        [[0.5, -0.09, 0.08], [-0.06, -0.06, 0.08]],
        target,
        np.zeros(3),
        contained=True,
        mouth_plane=(0.0, -1.0, 0.0, 0.0),
    )
    np.testing.assert_array_equal(q, target)
    np.testing.assert_array_equal(dq, np.zeros((3, 3)))
    np.testing.assert_array_equal(reaction, np.zeros((3, 3)))
    np.testing.assert_array_equal(inside, [0, 0])

    # Clearance on the side below the local opening must not release water.
    target = np.array([[0.5, -0.09, 0.09]], dtype=np.float32)
    q, _, reaction, inside = contact(
        [[0.5, -0.09, 0.08]],
        target,
        np.zeros(3),
        contained=True,
        mouth_plane=(0.0, 1.0, 0.0, 0.0),
    )
    np.testing.assert_array_equal(q, target)
    np.testing.assert_array_equal(reaction, np.zeros((3, 3)))
    np.testing.assert_array_equal(inside, [1])

    # A genuine overlap with that open edge must still be resolved.
    q, _, _, inside = contact(
        [[0.5, -0.08, -0.08]],
        [[0.5, -0.06, -0.06]],
        np.zeros(3),
        contained=True,
        mouth_plane=(0.0, -1.0, 0.0, 0.0),
    )
    np.testing.assert_allclose(q, [[0.5, -0.1 / np.sqrt(2.0), -0.1 / np.sqrt(2.0)]], atol=1.0e-6)
    np.testing.assert_array_equal(inside, [1])

    # Compare actual participant motion with reported frictionless reactions.
    initial = np.array([[0.2, 0.2, 0.3]], dtype=np.float32)
    target = np.array([[0.35, 0.25, -0.05]], dtype=np.float32)
    shell_masses = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    for finite in (False, True):
        with test.subTest(finite_shell=finite):
            q, dq, reaction, _ = contact(initial, target, 1.0 / shell_masses if finite else np.zeros(3))
            np.testing.assert_allclose(q[:, :2], target[:, :2], atol=1.0e-6)
            fluid_impulse = mass * (q - target) / dt
            np.testing.assert_allclose(fluid_impulse.sum(0) + reaction.sum(0), 0.0, atol=2.0e-6)
            torque = np.cross(q, fluid_impulse).sum(0)
            torque += np.cross(points.numpy() + dq, reaction).sum(0)
            np.testing.assert_allclose(torque, 0.0, atol=2.0e-6)
            if finite:
                test.assertLess(float(q[0, 2]), 0.1)
                test.assertGreater(float(np.linalg.norm(dq)), 0.0)
                np.testing.assert_allclose(shell_masses[:, None] * dq / dt, reaction, atol=2.0e-6)
            else:
                np.testing.assert_allclose(q[:, 2], [0.1], atol=1.0e-6)
                np.testing.assert_array_equal(dq, np.zeros_like(dq))

    q, dq, reaction, _ = contact([[2.0, 2.0, 0.3]], [[2.0, 2.0, -2.0]], 1.0 / shell_masses, floor=0.0)
    np.testing.assert_allclose(q, [[2.0, 2.0, 0.1]], atol=1.0e-6)
    np.testing.assert_array_equal(dq, np.zeros((3, 3)))
    np.testing.assert_array_equal(reaction, np.zeros((3, 3)))

    # Eight distinct, symmetric contacts share one triangle. Their symmetric
    # reaction translates the free wall; independent diagonal solves overshoot.
    angle = 2.0 * np.pi * np.arange(8) / 8.0
    target = np.column_stack(
        (1.0 / 3.0 + 0.02 * np.cos(angle), 1.0 / 3.0 + 0.02 * np.sin(angle), np.full(8, -0.05))
    ).astype(np.float32)
    initial = target.copy()
    initial[:, 2] = 0.3
    q, dq, reaction, _ = contact(initial, target, np.full(3, 3.0 / mass))
    np.testing.assert_allclose(dq[:, 2], dq[:, 2].mean(), atol=2.0e-6)
    np.testing.assert_allclose(q[:, 2] - dq[:, 2].mean(), 0.1, atol=2.0e-6)
    np.testing.assert_allclose(q[:, :2], target[:, :2], atol=1.0e-6)
    fluid_impulse = mass * (q - target) / dt
    np.testing.assert_allclose(fluid_impulse.sum(0) + reaction.sum(0), 0.0, atol=1.0e-5)
    np.testing.assert_allclose((mass / 3.0) * dq / dt, reaction, atol=1.0e-5)
    torque = np.cross(q, fluid_impulse).sum(0) + np.cross(points.numpy() + dq, reaction).sum(0)
    np.testing.assert_allclose(torque, 0.0, atol=1.0e-5)

    # A boundary vertex also belongs to faces whose incident edges are
    # interior. The middle fan face must still leave that corner clear.
    points = wp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.3, 0.0], [0.7, 0.7, 0.0], [0.0, 1.0, 0.0]],
        dtype=wp.vec3,
        device=device,
    )
    indices = wp.array([0, 2, 3, 0, 1, 2, 0, 3, 4], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    target = np.array([[-0.06, -0.06, 0.09]], dtype=np.float32)
    q, _, reaction, _ = contact(
        [[-0.06, -0.06, 0.08]], target, np.zeros(5), contained=True, mouth_plane=(0.0, -1.0, 0.0, 0.0)
    )
    np.testing.assert_array_equal(q, target)
    np.testing.assert_array_equal(reaction, np.zeros((5, 3)))

    # Inside water transfers support through PET, even when corner contact
    # temporarily leaves it within the external floor's contact radius.
    points = wp.array(
        [[0.0, -4.0, 0.08], [0.0, 4.0, 0.08], [-7.0, -4.0, 0.08], [0.0, -4.0, 4.0]], dtype=wp.vec3, device=device
    )
    indices = wp.array([0, 2, 1, 0, 1, 3], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    previous, target = [[-0.11, 0.0, 0.23]], np.array([[0.4, 0.0, 0.02]], dtype=np.float32)
    far = contact(previous, target, np.zeros(4), contained=True, iterations=3)
    near = contact(previous, target, np.zeros(4), floor=0.0, contained=True, iterations=3)
    np.testing.assert_allclose(near[0], [[-0.1, 0.0, 0.18]], atol=2.0e-6)
    for actual, expected in zip(near, far, strict=True):
        np.testing.assert_allclose(actual, expected, atol=2.0e-6)


def test_water_boundary_density(test, device):
    """Check the wall density field across face interiors and finite features."""
    points = wp.array([[-16.0, -16.0, 0.0], [16.0, -16.0, 0.0], [0.0, 16.0, 0.0]], dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    samples = np.array(
        [
            [-4.0, 0.0, 0.05],
            [0.0, 0.0, 0.25],
            [4.0, 0.0, 0.9],
            [0.0, -16.101, 0.25],
            [0.0, -16.099, 0.25],
            [8.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    distances = np.concatenate((samples[:3, 2], np.hypot(samples[3:5, 1] + 16.0, samples[3:5, 2]), [0.0]))
    count = len(samples)
    positions = wp.array(samples, dtype=wp.vec3, device=device)
    grid = wp.HashGrid(16, 16, 16, device=device)
    grid.build(positions, 1.0)
    densities = wp.empty(count, dtype=float, device=device)
    gradients = wp.empty(count, dtype=wp.vec3, device=device)
    volume = 0.001
    wp.launch(
        _sample_density_boundary,
        count,
        inputs=[
            grid.id,
            positions,
            mesh.id,
            1.0,
            volume,
            indices,
            densities,
            gradients,
            wp.empty(count, dtype=int, device=device),
            wp.empty_like(gradients),
            wp.zeros(3, dtype=float, device=device),
            wp.empty_like(gradients),
            wp.empty_like(densities),
        ],
        device=device,
    )
    # Independently integrate spherical caps of Poly6 with Gaussian quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    expected = []
    for distance in distances:
        z = 0.5 * (1.0 - distance) * nodes + 0.5 * (1.0 + distance)
        cap = 315.0 / 256.0 * (1.0 - z * z) ** 4
        expected.append(0.5 * (1.0 - distance) * np.dot(weights, cap))
    r2 = np.sum((samples[:, None] - samples[None, :]) ** 2, axis=2)
    expected = np.asarray(expected) + volume * 315.0 / (64.0 * np.pi) * (np.maximum(1.0 - r2, 0.0) ** 3).sum(axis=1)
    density, gradient = densities.numpy(), gradients.numpy()
    np.testing.assert_allclose(density, expected, atol=2.0e-7)
    np.testing.assert_allclose(gradient[:3, :2], 0.0, atol=1.0e-6)
    # Crossing the old tangential cutoff must not switch wall pressure off.
    test.assertLess(abs(float(density[3] - density[4])), 0.001)
    derivative = (density[3] - density[4]) / (samples[3, 1] - samples[4, 1])
    np.testing.assert_allclose(derivative, gradient[3:5, 1].mean(), atol=2.0e-4)
    test.assertTrue(np.all(gradient[:5, 2] < 0.0))
    np.testing.assert_array_equal(gradient[5], np.zeros(3))


def test_water_shell_pressure(test, device):
    """Conserve applied pressure and stabilize constraints sharing physical DOFs."""
    vertices = np.array([[-16.0, -16.0, 0.0], [16.0, -16.0, 0.0], [0.0, 16.0, 0.0]], dtype=np.float32)
    points = wp.array(vertices, dtype=wp.vec3, device=device)
    indices = wp.array([0, 1, 2], dtype=int, device=device)
    mesh = wp.Mesh(points=points, indices=indices)
    mass, dt = 2.0, 0.05

    def project(initial, volume, inverse_mass, compliance=0.0, history=None):
        count = len(initial)
        positions = wp.array(initial, dtype=wp.vec3, device=device)
        grid = wp.HashGrid(8, 8, 8, device=device)
        grid.build(positions, 1.0)
        inverse_mass = wp.array(inverse_mass, dtype=float, device=device)
        multipliers = wp.zeros(count, dtype=float, device=device) if history is None else history
        increments, densities = wp.empty_like(multipliers), wp.empty_like(multipliers)
        gradients, weights, self_gradients = (wp.empty_like(positions) for _ in range(3))
        faces = wp.empty(count, dtype=int, device=device)
        boundary_load = wp.zeros(3, dtype=float, device=device)
        fluid_load = wp.empty_like(multipliers)
        corrections = wp.empty_like(positions)
        shell_corrections, impulses = wp.zeros_like(points), wp.zeros_like(points)
        wp.launch(
            _sample_density_boundary,
            count,
            inputs=[
                grid.id,
                positions,
                mesh.id,
                1.0,
                volume,
                indices,
                densities,
                gradients,
                faces,
                weights,
                boundary_load,
                self_gradients,
                fluid_load,
            ],
            device=device,
        )
        wp.launch(
            _coupled_density_multipliers,
            count,
            inputs=[
                grid.id,
                positions,
                indices,
                inverse_mass,
                boundary_load,
                self_gradients,
                fluid_load,
                mass,
                1.0,
                volume,
                compliance,
                multipliers,
                increments,
                densities,
                gradients,
                faces,
                weights,
            ],
            device=device,
        )
        wp.launch(
            _coupled_density_corrections,
            count,
            inputs=[
                grid.id,
                positions,
                increments,
                gradients,
                faces,
                weights,
                indices,
                inverse_mass,
                mass,
                1.0,
                volume,
                dt,
                corrections,
                shell_corrections,
                impulses,
            ],
            device=device,
        )
        return (
            corrections.numpy(),
            shell_corrections.numpy(),
            impulses.numpy(),
            densities.numpy(),
            multipliers,
            increments.numpy(),
        )

    def check_balance(initial, delta, shell_delta, reaction, shell_masses, atol=2.0e-6):
        fluid_impulse = mass * delta / dt
        np.testing.assert_allclose(fluid_impulse.sum(0) + reaction.sum(0), 0.0, atol=atol)
        torque = np.cross(initial + delta, fluid_impulse).sum(0)
        torque += np.cross(vertices + shell_delta, reaction).sum(0)
        np.testing.assert_allclose(torque, 0.0, atol=3.0e-5)
        if shell_masses is not None:
            # Infer momentum from actual displacements, independently of the reaction buffer.
            np.testing.assert_allclose(shell_masses[:, None] * shell_delta / dt, reaction, atol=atol)
        else:
            np.testing.assert_array_equal(shell_delta, np.zeros_like(vertices))

    initial = np.array([[0.0, 0.0, -0.5]], dtype=np.float32)
    shell_masses = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    displacement = {}
    # A singleton isolates wall pressure. Larger volume activates clipping;
    # compliance exercises an unclipped pressure response.
    for volume, compliance in ((0.63, 0.0), (1.0, 0.0), (1.0, 2.0)):
        for finite in (False, True):
            with test.subTest(volume=volume, compliance=compliance, finite_shell=finite):
                inverse_mass = 1.0 / shell_masses if finite else np.zeros(3)
                delta, shell_delta, reaction, density, _, _ = project(initial, volume, inverse_mass, compliance)
                test.assertGreater(float(density[0]), 1.0)
                test.assertLess(float(delta[0, 2]), 0.0)
                check_balance(initial, delta, shell_delta, reaction, shell_masses if finite else None)
                displacement[volume, compliance, finite] = float(np.linalg.norm(delta[0]))
                if volume == 1.0 and compliance == 0.0:
                    test.assertAlmostEqual(displacement[volume, compliance, finite], 0.2, places=6)
    test.assertLess(displacement[0.63, 0.0, True], displacement[0.63, 0.0, False])
    test.assertLess(displacement[1.0, 2.0, True], displacement[1.0, 0.0, True])

    edge_sample = np.array([[0.0, -16.2, 0.25]], dtype=np.float32)
    delta, shell_delta, reaction, _, _, _ = project(edge_sample, 1.0, 1.0 / shell_masses)
    test.assertGreater(float(np.linalg.norm(delta)), 0.0)
    check_balance(edge_sample, delta, shell_delta, reaction, shell_masses)

    # Unloading within the same substep must release previously accumulated pressure.
    inverse_mass = 1.0 / shell_masses
    _, _, _, _, history, _ = project(initial, 0.63, inverse_mass)
    compressed = float(history.numpy()[0])
    test.assertLess(compressed, 0.0)
    _, _, _, density, history, increment = project(initial, 0.001, inverse_mass, history=history)
    test.assertLess(float(density[0]), 1.0)
    np.testing.assert_allclose(history.numpy(), [0.0], atol=1.0e-6)
    np.testing.assert_allclose(increment, [-compressed], atol=1.0e-6)

    # Coincident samples isolate pressure rows sharing the same shell DOFs;
    # there are no fluid-pair gradients. Symmetric shell masses permit translation.
    cloud = np.repeat(initial, 8, axis=0)
    shell_masses = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    delta, shell_delta, reaction, density, _, _ = project(cloud, 0.078, 1.0 / shell_masses)
    test.assertTrue(np.all(density > 1.0))
    test.assertGreater(float(np.linalg.norm(shell_delta)), 0.0)
    test.assertLess(float(np.linalg.norm(shell_delta, axis=1).max()), 0.2)
    check_balance(cloud, delta, shell_delta, reaction, shell_masses, atol=1.0e-5)

    # Distinct samples away from the wall isolate shared fluid DOFs. A mildly
    # compressed cube must reduce density error without expanding past rest.
    cloud = np.array(np.meshgrid(*([[-0.25, 0.25]] * 3)), dtype=np.float32).reshape(3, -1).T
    cloud[:, 2] -= 3.0
    volume = 0.265
    delta, shell_delta, reaction, density, _, _ = project(cloud, volume, np.zeros(3))
    r2 = np.sum((cloud[:, None] + delta[:, None] - cloud[None, :] - delta[None, :]) ** 2, axis=2)
    corrected_density = volume * 315.0 / (64.0 * np.pi) * np.maximum(1.0 - r2, 0.0) ** 3
    corrected_density = corrected_density.sum(axis=1)
    test.assertTrue(np.all(density > 1.0))
    test.assertTrue(np.all(corrected_density >= 1.0 - 2.0e-6))
    test.assertLess(float(np.max(np.abs(corrected_density - 1.0))), float(np.max(np.abs(density - 1.0))))
    np.testing.assert_array_equal(reaction, np.zeros_like(vertices))
    check_balance(cloud, delta, shell_delta, reaction, None, atol=1.0e-5)

    # Underfilled close neighbors have no density pressure. Their short-range
    # regularization must separate them using only internal, central forces.
    pair = np.array([[-0.1, 0.0, -3.0], [0.1, 0.0, -3.0]], dtype=np.float32)
    delta, shell_delta, reaction, density, history, _ = project(pair, 0.1, np.zeros(3))
    test.assertTrue(np.all(density < 1.0))
    np.testing.assert_array_equal(history.numpy(), np.zeros(2))
    corrected_pair = pair + delta
    test.assertGreater(float(np.linalg.norm(corrected_pair[1] - corrected_pair[0])), 0.2 + 1.0e-5)
    np.testing.assert_array_equal(reaction, np.zeros_like(vertices))
    check_balance(pair, delta, shell_delta, reaction, None)


def test_water_shell_coupling(test, device):
    """Retry one physical interval and replay actual finite-mass coupling."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=[[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]],
        indices=[0, 1, 2],
        density=1.0,
        tri_ke=100.0,
        tri_ka=100.0,
        tri_kd=0.0,
        edge_ke=0.0,
        edge_kd=0.0,
    )
    builder.particle_mass[:] = [0.0, 1.0e-6, 2.0e-6]
    builder.color()
    model = builder.finalize(device=device)
    initial = np.array([[0.0, 0.0, -0.08], [4.0, 0.0, -0.08]], dtype=np.float32)
    water = BottleFluid(
        initial, 0.1, model.particle_q, [0, 1, 2], floor=-10.0, mouth_height=100.0, iterations=2, device=device
    )
    physical_mass = model.particle_mass.numpy().copy()
    solver = BottleCoupling(model, water, vbd_options={"iterations": 4, "particle_enable_self_contact": True})
    test.assertEqual(solver.vbd_solver.model.particle_count, 3)
    np.testing.assert_array_equal(model.particle_mass.numpy(), physical_mass)
    np.testing.assert_array_equal(solver.view("shell").particle_mass.numpy(), physical_mass)
    snapshots = []
    dt = 0.001
    for capture in (False, wp.get_device(device).is_cuda):
        state_0, state_1 = model.state(), model.state()
        # Physical state is caller-owned; reset only native solver history.
        water.positions.assign(initial)
        water.velocities.zero_()
        water.inside_bottle.fill_(1)
        solver.reset(state_0)
        np.testing.assert_array_equal(state_0.particle_q.numpy(), model.particle_q.numpy())
        np.testing.assert_array_equal(state_0.particle_qd.numpy(), np.zeros((3, 3)))
        np.testing.assert_array_equal(water.positions.numpy(), initial)
        # Only the first sample impacts PET. The isolated second sample checks
        # that coupling retries never advance gravity multiple times.
        velocity = np.array([[0.0, 0.0, 40.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        water.velocities.assign(velocity)
        if capture:
            with wp.ScopedCapture(device=device) as captured:
                for _ in range(2):
                    state_0.clear_forces()
                    solver.step(state_0, state_1, None, None, dt)
                    state_0, state_1 = state_1, state_0
            np.testing.assert_array_equal(water.positions.numpy(), initial)
            np.testing.assert_array_equal(water.velocities.numpy(), velocity)
            for _ in range(2):
                wp.capture_launch(captured.graph)
        else:
            for _ in range(4):
                state_0.clear_forces()
                solver.step(state_0, state_1, None, None, dt)
                state_0, state_1 = state_1, state_0
        q = state_0.particle_q.numpy()
        np.testing.assert_array_equal(q[0], model.particle_q.numpy()[0])
        test.assertGreater(float(np.linalg.norm(q[1:] - model.particle_q.numpy()[1:])), 1.0e-5)
        np.testing.assert_allclose(water.positions.numpy()[1], [4.0, 0.0, -0.08 - 981.0 * dt**2 * 10.0], atol=2.0e-6)
        np.testing.assert_allclose(water.velocities.numpy()[1], [0.0, 0.0, -981.0 * dt * 4.0], atol=2.0e-4)
        snapshot = (q, state_0.particle_qd.numpy(), water.positions.numpy(), water.velocities.numpy())
        test.assertTrue(all(np.isfinite(array).all() for array in snapshot))
        snapshots.append(snapshot)
    for eager, replayed in zip(snapshots[0], snapshots[1], strict=True):
        np.testing.assert_allclose(replayed, eager, atol=2.0e-6)

    # With no fluid contact, proxies must retain source motion from an
    # external PET force; this adapter does not reintegrate that force.
    state_0, state_1 = model.state(), model.state()
    water.positions.assign(np.array([[4.0, 0.0, -0.08], [5.0, 0.0, -0.08]], dtype=np.float32))
    water.velocities.zero_()
    water.inside_bottle.fill_(1)
    solver.reset(state_0)
    force = np.zeros((3, 3), dtype=np.float32)
    force[:, 2] = 10.0 * model.particle_mass.numpy()
    state_0.particle_f.assign(force)
    solver.step(state_0, state_1, None, None, dt)
    test.assertGreater(float(np.linalg.norm(state_1.particle_qd.numpy()[1:])), 0.001)
    np.testing.assert_array_equal(water.shell_impulses.numpy(), np.zeros((3, 3)))
    np.testing.assert_allclose(water.shell_points.numpy(), state_1.particle_q.numpy(), atol=2.0e-6)
    np.testing.assert_allclose(water.shell_velocities.numpy(), state_1.particle_qd.numpy(), atol=2.0e-6)


@wp.kernel
def _surface_signs(mesh: wp.uint64, vertices: wp.array[wp.vec3], signs: wp.array[float]):
    i = wp.tid()
    # Independent ray-based classification checks the rendered mesh itself.
    query = wp.mesh_query_point(mesh, vertices[i], 1.0)
    signs[i] = query.sign


def _make_water_surface(positions, spacing, device, *, deformed=False, neck_lift=0.0):
    vertices, triangles = _bottle_mesh(32, 28)
    if deformed:
        zs = np.unique(vertices[:, 2])
        factors = np.interp(zs, [0.0, 0.086, 0.11, 0.116, 0.127, 0.14, 0.21], [1.0, 1.0, 0.35, 0.7, 0.4, 1.0, 1.0])
        vertices[:, 0] *= np.interp(vertices[:, 2], zs, factors)
        positions = positions.copy()
        positions[:, 0] = _BOTTLE_CENTER[0] + (positions[:, 0] - _BOTTLE_CENTER[0]) * np.interp(
            positions[:, 2] - _BOTTLE_CENTER[2], zs, factors
        )
    if neck_lift:
        vertices[:, 2] += neck_lift * np.clip((vertices[:, 2] - 0.16) / 0.05, 0.0, 1.0)
        positions = positions.copy()
        positions[:, 2] += neck_lift * np.clip((positions[:, 2] - _BOTTLE_CENTER[2] - 0.16) / 0.05, 0.0, 1.0)
    shell = wp.array(vertices + _BOTTLE_CENTER, dtype=wp.vec3, device=device)
    surface = BottleSurface(
        shell,
        triangles,
        segments=32,
        spacing=spacing,
        voxel_size=0.0015,
        margin=0.0005,
        floor=0.76,
        max_grid_cells=1_000_000,
        device=device,
    )
    particles = wp.array(positions, dtype=wp.vec3, device=device)
    radii = wp.full(len(positions), (3.0 * spacing**3 / (4.0 * np.pi)) ** (1.0 / 3.0), device=device)
    vertices, indices, normals = surface.extract(particles, radii)
    return vertices.numpy(), indices.numpy(), normals.numpy(), surface


def test_water_surface_containment(test, device):
    """Keep reconstructed liquid within the resting wall, sharp folds, and a raised neck."""
    positions, spacing = _water_samples(4096, seed=42)
    xy = np.arange(-0.007, 0.008, 0.0025)
    z = np.arange(0.190, 0.201, 0.0025)
    neck_water = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3) + _BOTTLE_CENTER
    for deformed, neck_lift in ((False, 0.0), (True, 0.0), (False, 0.03)):
        with test.subTest(deformed=deformed, neck_lift=neck_lift):
            water = np.concatenate((0.01 * positions, neck_water)) if neck_lift else 0.01 * positions
            vertices, indices, normals, surface = _make_water_surface(
                water, 0.01 * spacing, device, deformed=deformed, neck_lift=neck_lift
            )
            signs = wp.empty(len(vertices), dtype=float, device=device)
            wp.launch(
                _surface_signs,
                len(vertices),
                inputs=[surface.mesh.id, wp.array(vertices, dtype=wp.vec3, device=device), signs],
                device=device,
            )
            test.assertGreater(len(indices), 0)
            test.assertTrue(np.all(signs.numpy() < 0.0))
            test.assertTrue(np.isfinite(normals).all())
            test.assertGreaterEqual(float(vertices[:, 2].min()), 0.76 - 1.0e-5)
            if neck_lift:
                test.assertGreater(float(vertices[:, 2].max()), _BOTTLE_CENTER[2] + _BOTTLE_HEIGHT)
            elif not deformed:
                heights = vertices[:, 2] - _BOTTLE_CENTER[2]
                body = (heights > 0.025) & (heights < 0.15)
                gap = _bottle_radius(heights[body]) - np.linalg.norm(vertices[body, :2] - _BOTTLE_CENTER[:2], axis=1)
                test.assertGreater(np.count_nonzero(body), 0)
                test.assertGreaterEqual(float(gap.min()), 0.0002)


def test_water_surface_open_mouth_and_spill(test, device):
    """Preserve a jet above the open neck and real exterior droplets."""
    positions, spacing = _water_samples(4096, seed=42)
    spacing *= 0.01
    xy = np.arange(-0.0045, 0.005, 0.003)
    z = np.arange(0.194, 0.223, 0.003)
    jet = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3) + _BOTTLE_CENTER
    cloud = np.stack(np.meshgrid(xy, xy, xy, indexing="ij"), axis=-1).reshape(-1, 3)
    cloud += _BOTTLE_CENTER + np.array([0.049, 0.0, 0.025])
    particles = np.concatenate((0.01 * positions, jet, cloud))
    vertices, _, _, _ = _make_water_surface(particles, spacing, device)
    test.assertGreater(float(vertices[:, 2].max()), _BOTTLE_CENTER[2] + _BOTTLE_HEIGHT + 0.005)
    exterior = (vertices[:, 0] > _BOTTLE_CENTER[0] + 0.041) & (vertices[:, 2] < _BOTTLE_CENTER[2] + _BOTTLE_HEIGHT)
    test.assertGreater(np.count_nonzero(exterior), 10)


class TestBottleSqueeze(unittest.TestCase):
    def test_bottle_open_neck(self):
        """Make the neck the only boundary and orient the bottom outwards."""
        vertices, triangles = _bottle_mesh(32, 28)
        edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        boundary_edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertEqual(np.count_nonzero(counts == 1), 32)
        self.assertTrue(np.all(counts <= 2))
        self.assertTrue(np.all(vertices[boundary_edges[counts == 1], 2] == vertices[:, 2].max()))
        bottom = triangles[np.all(vertices[triangles, 2] == 0.0, axis=1)]
        normals = np.cross(
            vertices[bottom[:, 1]] - vertices[bottom[:, 0]], vertices[bottom[:, 2]] - vertices[bottom[:, 0]]
        )
        self.assertTrue(np.all(normals[:, 2] < 0.0))

    def test_pet_units_and_refinement(self):
        """Scale hinge stiffness and yield angles with thickness and dual width."""
        values = []
        for width, thickness in ((1.0, 0.0003), (0.5, 0.0003), (1.0, 0.0012)):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            for p in [[0.0, width, 0.0], [0.0, -width, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]:
                builder.add_particle(wp.vec3(p), wp.vec3(0.0), 1.0)
            builder.add_edge(0, 1, 2, 3)
            yields = _pet_bending_properties(builder, thickness=thickness)
            stiffness = builder.edge_bending_properties[0][0]
            values.append((stiffness, yields[0]))
        rigidity_cm = 3.0e9 * 0.0003**3 / (12.0 * (1.0 - 0.38**2)) * 100.0**2
        self.assertAlmostEqual(values[0][0], rigidity_cm / (2.0 / 3.0))
        self.assertAlmostEqual(values[0][1], 2.0 * 55.0e6 / (3.0e9 * 0.0003) / 100.0 * (2.0 / 3.0), places=6)
        np.testing.assert_allclose(values[1], [2.0 * values[0][0], 0.5 * values[0][1]])
        np.testing.assert_allclose(values[2], [64.0 * values[0][0], 0.25 * values[0][1]])


for function in (
    test_water_xpbd_pressure_history,
    test_water_xpbd_substep_reset,
    test_water_xpbd_moving_mouth,
    test_water_shell_contact,
    test_water_boundary_density,
    test_water_shell_pressure,
    test_water_shell_coupling,
    test_water_xpbd_resting_bottle,
    test_water_surface_containment,
    test_water_surface_open_mouth_and_spill,
):
    add_function_test(TestBottleSqueeze, function.__name__, function, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
