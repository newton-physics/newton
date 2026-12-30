# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
import weakref

import numpy as np
import warp as wp

import newton
from newton import GeoType, Heightfield
from newton._src.geometry.raycast import (
    map_ray_to_local,
    ray_intersect_box,
    ray_intersect_mesh,
    ray_intersect_shape,
    raycast_kernel,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices


class TestRaycast(unittest.TestCase):
    pass


@wp.kernel
def kernel_test_geom(
    out_t: wp.array[float],
    out_n: wp.array[wp.vec3],
    geom_to_world: wp.transform,
    size: wp.vec3,
    geomtype: int,
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    mesh_id: wp.handle,
):
    """Dispatch to the ray-shape or ray-mesh routine and write hit distance + normal."""
    tid = wp.tid()
    if geomtype == GeoType.MESH or geomtype == GeoType.CONVEX_MESH or geomtype == GeoType.HFIELD:
        ray_origin_local, ray_direction_local = map_ray_to_local(geom_to_world, ray_origin, ray_direction, size)
        t, n_local, _u, _v, _f = ray_intersect_mesh(
            ray_origin_local, ray_direction_local, size, mesh_id, False, 1.0e6, -1
        )
        n = wp.vec3(0.0)
        if t >= 0.0:
            n = wp.normalize(wp.transform_vector(geom_to_world, n_local))
    else:
        t, n = ray_intersect_shape(geom_to_world, size, geomtype, ray_origin, ray_direction, False)
    out_t[tid] = t
    out_n[tid] = n


@wp.kernel
def kernel_test_mesh(
    out_t: wp.array[float],
    geom_to_world: wp.transform,
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    size: wp.vec3,
    mesh_id: wp.handle,
):
    tid = wp.tid()
    ray_origin_local, ray_direction_local = map_ray_to_local(geom_to_world, ray_origin, ray_direction, size)
    t, _n, _u, _v, _f = ray_intersect_mesh(ray_origin_local, ray_direction_local, size, mesh_id, False, 1.0e6, -1)
    out_t[tid] = t


def test_ray_intersect_sphere(test: TestRaycast, device: str):
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    geom_to_world = wp.transform_identity()
    size = wp.vec3(1.0, 0.0, 0.0)  # r
    direction = wp.vec3(1.0, 0.0, 0.0)

    cases = [
        ("hit", wp.vec3(-2.0, 0.0, 0.0), 1.0),
        ("miss", wp.vec3(-2.0, 2.0, 0.0), -1.0),
        ("inside", wp.vec3(0.0, 0.0, 0.0), 1.0),
    ]

    for name, origin, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, geom_to_world, size, GeoType.SPHERE, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-5)


@wp.kernel
def kernel_test_box_normal(
    out_t: wp.array[float],
    out_n: wp.array[wp.vec3],
    origin: wp.vec3,
    direction: wp.vec3,
    size: wp.vec3,
):
    tid = wp.tid()
    t, n = ray_intersect_box(origin, direction, size)
    out_t[tid] = t
    out_n[tid] = n


def test_ray_intersect_box_edge_normal(test: TestRaycast, device: str):
    """Verify ray-box edge hits return the normal of one adjacent entry face."""
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    size = wp.vec3(0.30, 0.24, 0.04)
    # Ray that hits the edge shared by the -y and +z faces; previously returned a zero normal.
    origin = wp.vec3(5.050293260982222, -1.8969020617206513, 7.960762088902726)
    direction = wp.vec3(-0.530973067765775, 0.17350523356487588, -0.8294356727516604)
    wp.launch(kernel_test_box_normal, dim=1, inputs=[out_t, out_n, origin, direction, size], device=device)
    t = out_t.numpy()[0]
    n = out_n.numpy()[0]
    test.assertGreaterEqual(t, 0.0)
    # The ray travels in +y and -z, so it enters through the -y or +z face.
    expected_normals = (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    test.assertTrue(
        any(np.allclose(n, expected, atol=1e-5) for expected in expected_normals),
        f"Expected a -y or +z face normal at the box edge, got {n}",
    )


def test_ray_intersect_box(test: TestRaycast, device: str):
    """Check box hit distances and outward normals at faces, edges, and corners."""
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    size = wp.vec3(1.0, 1.0, 1.0)  # half-extents
    x = wp.vec3(1.0, 0.0, 0.0)
    diagonal = wp.normalize(wp.vec3(1.0, 1.0, 0.0))

    identity = wp.transform_identity()
    rot_45_z = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 4.0))
    rot_30_z = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 6.0))
    c30, s30 = np.cos(np.pi / 6.0), np.sin(np.pi / 6.0)

    # (name, xform, origin, direction, expected distance, expected normal or None)
    cases = [
        ("hit", identity, wp.vec3(-2.0, 0.0, 0.0), x, 1.0, (-1.0, 0.0, 0.0)),
        ("miss", identity, wp.vec3(-2.0, 2.0, 0.0), x, -1.0, None),
        ("inside", identity, wp.vec3(0.0, 0.0, 0.0), x, 1.0, (1.0, 0.0, 0.0)),
        ("rotated_edge", rot_45_z, wp.vec3(-2.0, 0.0, 0.0), x, 2.0 - np.sqrt(2.0), None),
        ("rotated", rot_30_z, wp.vec3(-3.0, 0.0, 0.0), x, 3.0 - 1.0 / c30, (-c30, -s30, 0.0)),
        # An exact corner hit takes the normal of one face, not a blend of the two.
        ("corner", identity, wp.vec3(-2.0, -2.0, 0.0), diagonal, np.sqrt(2.0), (-1.0, 0.0, 0.0)),
    ]

    for name, xform, origin, direction, expected, normal in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, xform, size, GeoType.BOX, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-5)
            if normal is not None:
                np.testing.assert_allclose(out_n.numpy()[0], normal, atol=1e-5)

    # Float32 edge hits from #5056: the slab hit survives, but reconstructing
    # the face from a second division and strict bounds can reject every face.
    size_np = np.array([0.30, 0.24, 0.04], dtype=np.float32)
    edge_cases = [
        ([5.0502934, -1.8969021, 7.960762], [-0.5309731, 0.17350523, -0.82943565]),
        ([-5.8391385, 1.4568362, -0.88245], [0.9651539, -0.20853564, 0.15808512]),
        ([-1.3642906, 3.376525, 2.7550356], [0.3311514, -0.7545974, -0.5664993]),
        # An interior ray exercises the far slab rather than the near slab.
        ([-0.015038496, -0.034916792, 0.014108458], [0.06421096, 0.9935398, 0.09357114]),
    ]
    for index, (origin, ray_direction) in enumerate(edge_cases):
        with test.subTest(edge=index):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[
                    out_t,
                    out_n,
                    identity,
                    wp.vec3(*size_np),
                    GeoType.BOX,
                    wp.vec3(*origin),
                    wp.vec3(*ray_direction),
                    0,
                ],
                device=device,
            )
            distance = float(out_t.numpy()[0])
            normal = out_n.numpy()[0]
            test.assertGreaterEqual(distance, 0.0)
            test.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, delta=1e-6)
            point = np.array(origin, dtype=np.float32) + distance * np.array(ray_direction, dtype=np.float32)
            np.testing.assert_array_less(np.abs(point), size_np + 2e-6)
            active = np.abs(normal) > 0.0
            np.testing.assert_allclose(np.abs(point[active]), size_np[active], atol=2e-6, rtol=0)
            test.assertTrue(np.all(normal[active] * point[active] > 0.0))

    # Rescaling a ray changes its hit parameter, not its hit face. Include a
    # scale whose squared direction length overflows float32.
    for direction_scale in (1.0, 1e8, 1e20):
        for inside in (False, True):
            origin = wp.vec3(0.0) if inside else wp.vec3(2.0, 1.5, 0.0)
            direction_sign = 1.0 if inside else -1.0
            with test.subTest(direction_scale=direction_scale, inside=inside):
                wp.launch(
                    kernel_test_geom,
                    dim=1,
                    inputs=[
                        out_t,
                        out_n,
                        identity,
                        size,
                        GeoType.BOX,
                        origin,
                        wp.vec3(direction_sign * direction_scale, direction_sign * 0.6 * direction_scale, 0.0),
                        0,
                    ],
                    device=device,
                )
                test.assertAlmostEqual(float(out_t.numpy()[0]) * direction_scale, 1.0, delta=2e-6)
                np.testing.assert_allclose(out_n.numpy()[0], [1.0, 0.0, 0.0], atol=1e-6)

    with test.subTest(thin_x_slab=True):
        # Both X faces round to the same float32 hit distance, but the ray enters through +X.
        thin_size = wp.vec3(5e-7, 1.0, 100.0)
        origin = wp.vec3(20.0, 0.5, 0.0)
        direction = wp.vec3(-0.75, 0.0, 0.6614378)
        wp.launch(
            kernel_test_geom,
            dim=1,
            inputs=[out_t, out_n, identity, thin_size, GeoType.BOX, origin, direction, 0],
            device=device,
        )
        test.assertAlmostEqual(float(out_t.numpy()[0]), 20.0 / 0.75, delta=1e-5)
        np.testing.assert_array_equal(out_n.numpy()[0], [1.0, 0.0, 0.0])

    with test.subTest(anisotropic_near_tie=True):
        wp.launch(
            kernel_test_geom,
            dim=1,
            inputs=[out_t, out_n, identity, size, GeoType.BOX, wp.vec3(0.0, 0.9999995, 0.0), wp.vec3(1e8, 1.0, 0.0), 0],
            device=device,
        )
        np.testing.assert_allclose(out_n.numpy()[0], [1.0, 0.0, 0.0], atol=1e-6)

    with test.subTest(small_direction=True):
        wp.launch(
            kernel_test_geom,
            dim=1,
            inputs=[
                out_t,
                out_n,
                identity,
                size,
                GeoType.BOX,
                wp.vec3(1.0 + 2**-23, 0.0, 0.0),
                wp.vec3(-(2**-22), 1.0, 0.0),
                0,
            ],
            device=device,
        )
        test.assertAlmostEqual(float(out_t.numpy()[0]), 0.5, delta=1e-6)
        np.testing.assert_allclose(out_n.numpy()[0], [1.0, 0.0, 0.0], atol=1e-6)


def test_ray_intersect_capsule(test: TestRaycast, device: str):
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    geom_to_world = wp.transform_identity()
    size = wp.vec3(0.5, 1.0, 0.0)  # r, h

    # (name, origin, direction, expected)
    cases = [
        ("hit_cylinder", wp.vec3(-2.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), 1.5),
        ("hit_cap", wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.0, 1.0), 0.5),
        ("miss", wp.vec3(-2.0, 2.0, 0.0), wp.vec3(1.0, 0.0, 0.0), -1.0),
    ]

    for name, origin, direction, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, geom_to_world, size, GeoType.CAPSULE, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-5)


def test_ray_intersect_cylinder(test: TestRaycast, device: str):
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    geom_to_world = wp.transform_identity()
    size = wp.vec3(0.5, 1.0, 0.0)  # r, h

    # A side hit within EPSILON of a cap still has a radial normal.
    cases = [
        ("hit_body", wp.vec3(-2.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), 1.5, (-1, 0, 0)),
        ("near_rim", wp.vec3(-2.0, 0.0, 1.0 - 2.0**-22), wp.vec3(1.0, 0.0, 0.0), 1.5, (-1, 0, 0)),
        ("bottom", wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.0, 1.0), 1.0, (0, 0, -1)),
        ("top", wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0), 1.0, (0, 0, 1)),
        ("miss", wp.vec3(-2.0, 2.0, 0.0), wp.vec3(1.0, 0.0, 0.0), -1.0, (0, 0, 0)),
    ]

    for name, origin, direction, expected, normal in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, geom_to_world, size, GeoType.CYLINDER, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-5)
            np.testing.assert_array_equal(out_n.numpy()[0], normal)


def test_ray_intersect_barrel_cylinder(test: TestRaycast, device: str):
    """Intersect barrel-cylinder sides, caps, and interior rays."""
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    geom_to_world = wp.transform_identity()
    radius = 0.5
    half_height = 1.0
    barrel_radius = 2.0
    equator_radius = radius + barrel_radius - np.sqrt(barrel_radius**2 - half_height**2)
    off_equator_z = 0.5
    off_equator_radius = (
        radius + np.sqrt(barrel_radius**2 - off_equator_z**2) - np.sqrt(barrel_radius**2 - half_height**2)
    )
    oblique_z = 0.35
    oblique_radius = radius + np.sqrt(barrel_radius**2 - oblique_z**2) - np.sqrt(barrel_radius**2 - half_height**2)
    size = wp.vec3(radius, half_height, barrel_radius)

    cases = [
        ("side", wp.vec3(-2.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), 2.0 - equator_radius),
        (
            "off_equator_side",
            wp.vec3(-2.0, 0.0, off_equator_z),
            wp.vec3(1.0, 0.0, 0.0),
            2.0 - off_equator_radius,
        ),
        (
            "oblique_side",
            wp.vec3(-oblique_radius - 0.75, 0.0, oblique_z + 0.15),
            wp.vec3(1.0, 0.0, -0.2),
            0.75,
        ),
        ("cap", wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.0, 1.0), 1.0),
        ("cap_before_side", wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.2, 0.0, 1.0), 1.0),
        ("inside", wp.vec3(0.0), wp.vec3(1.0, 0.0, 0.0), equator_radius),
        ("miss", wp.vec3(-2.0, 2.0, 0.0), wp.vec3(1.0, 0.0, 0.0), -1.0),
    ]

    for name, origin, direction, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, geom_to_world, size, GeoType.CYLINDER, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=2.0e-4)

    # When barrel_radius == half_height the side is tangent to the disk,
    # including the sphere limit where the rim shrinks to a point.
    for end_radius, origin, direction in (
        (radius, wp.vec3(-2.0, 0.0, half_height), wp.vec3(1.0, 0.0, 0.0)),
        (0.0, wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0)),
    ):
        size = wp.vec3(end_radius, half_height, half_height)
        wp.launch(
            kernel_test_geom,
            dim=1,
            inputs=[out_t, out_n, geom_to_world, size, GeoType.CYLINDER, origin, direction, 0],
            device=device,
        )
        np.testing.assert_array_equal(out_n.numpy()[0], (0, 0, 1))


def test_ray_intersect_cone(test: TestRaycast, device: str):
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    geom_to_world = wp.transform_identity()
    size = wp.vec3(1.0, 1.0, 0.0)  # r, h (total height = 2*h)

    # (name, origin, direction, expected, delta)
    cases = [
        ("hit_body", wp.vec3(-2.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), 1.5, 1e-3),
        ("hit_base", wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.0, 1.0), 1.0, 1e-3),  # base at z=-1
        ("hit_tip", wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0), 1.0, 1e-3),  # tip at z=+1
        ("miss", wp.vec3(-2.0, 2.0, 0.0), wp.vec3(1.0, 0.0, 0.0), -1.0, 1e-5),
    ]

    for name, origin, direction, expected, delta in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, geom_to_world, size, GeoType.CONE, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=delta)


def test_ray_intersect_ellipsoid(test: TestRaycast, device: str):
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    geom_to_world = wp.transform_identity()
    size = wp.vec3(1.0, 0.5, 0.5)  # semi-axes; non-uniform to exercise ellipsoid-specific logic
    direction = wp.vec3(1.0, 0.0, 0.0)

    cases = [
        ("hit", wp.vec3(-3.0, 0.0, 0.0), 2.0),
        ("miss", wp.vec3(-3.0, 1.0, 0.0), -1.0),
        ("inside", wp.vec3(0.0, 0.0, 0.0), 1.0),
    ]

    for name, origin, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, geom_to_world, size, GeoType.ELLIPSOID, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-5)


def test_ray_intersect_plane(test: TestRaycast, device: str):
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)

    identity = wp.transform_identity()
    infinite = wp.vec3(0.0, 0.0, 0.0)  # unbounded plane

    # Transforms for non-identity cases.
    xform_z3 = wp.transform(wp.vec3(0.0, 0.0, 3.0), wp.quat_identity())
    xform_rot_x = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi / 2.0))

    # (name, xform, size, origin, direction, expected)
    cases = [
        ("hit_from_above", identity, infinite, wp.vec3(0.0, 0.0, 4.0), wp.vec3(3.0, 0.0, -4.0), 1.0),  # 3-4-5 triple
        ("parallel_miss", identity, infinite, wp.vec3(0.0, 0.0, 2.0), wp.vec3(1.0, 0.0, 0.0), -1.0),
        ("backward_miss", identity, infinite, wp.vec3(0.0, 0.0, 5.0), wp.vec3(0.0, 0.0, 1.0), -1.0),
        ("translated_plane", xform_z3, infinite, wp.vec3(0.0, 0.0, 7.0), wp.vec3(3.0, 0.0, -4.0), 1.0),
        # Finite planes: hit point (3, 0, 0) lies outside the half-extent.
        (
            "finite_miss_half_extent",
            identity,
            wp.vec3(4.0, 4.0, 0.0),
            wp.vec3(0.0, 0.0, 4.0),
            wp.vec3(3.0, 0.0, -4.0),
            -1.0,
        ),
        ("finite_miss_x", identity, wp.vec3(2.0, 2.0, 0.0), wp.vec3(0.0, 0.0, 4.0), wp.vec3(3.0, 0.0, -4.0), -1.0),
        # Hit at (0, 3, 0) lies outside half-extent 1 in y.
        ("finite_miss_y", identity, wp.vec3(10.0, 2.0, 0.0), wp.vec3(0.0, 0.0, 4.0), wp.vec3(0.0, 3.0, -4.0), -1.0),
        ("hit_from_below", identity, infinite, wp.vec3(0.0, 0.0, -4.0), wp.vec3(0.0, 3.0, 4.0), 1.0),
        ("rotated_plane", xform_rot_x, infinite, wp.vec3(0.0, -5.0, 0.0), wp.vec3(0.0, 1.0, 0.0), 5.0),
        ("axial_hit", identity, infinite, wp.vec3(0.0, 0.0, 5.0), wp.vec3(0.0, 0.0, -1.0), 5.0),
    ]

    for name, xform, size, origin, direction, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, xform, size, GeoType.PLANE, origin, direction, 0],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-5)


def test_ray_intersect_mesh(test: TestRaycast, device: str):
    """Test mesh raycasting using a simple quad made of two triangles."""
    out_t = wp.zeros(1, dtype=float, device=device)

    vertices = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32).flatten()
    with wp.ScopedDevice(device):
        mesh = newton.Mesh(vertices, indices, compute_inertia=False)
        mesh_id = mesh.finalize(device=device)

    xform = wp.transform_identity()
    size = wp.vec3(1.0, 1.0, 1.0)  # no scaling

    # Angled ray: (-2, 0, 1) + t*(1, 0, -0.5) hits the quad at (0, 0, 0).
    angled_dir = wp.normalize(wp.vec3(1.0, 0.0, -0.5))
    angled_expected = 2.0 * wp.sqrt(1.0**2 + 0.5**2)  # pre-normalize length * t=2

    # (name, origin, direction, expected, delta)
    cases = [
        ("hit_from_above", wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0), 2.0, 1e-3),
        ("hit_from_below", wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.0, 1.0), 2.0, 1e-3),
        ("miss_outside_bounds", wp.vec3(2.0, 2.0, 2.0), wp.vec3(0.0, 0.0, -1.0), -1.0, 1e-5),
        ("hit_angled", wp.vec3(-2.0, 0.0, 1.0), angled_dir, angled_expected, 1e-3),
    ]

    for name, origin, direction, expected, delta in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_mesh,
                dim=1,
                inputs=[out_t, xform, origin, direction, size, mesh_id],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=delta)


def test_mesh_ray_intersect(test: TestRaycast, device: str):
    """Test mesh raycasting through the ray_intersect_mesh interface."""
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)

    vertices = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.int32)
    with wp.ScopedDevice(device):
        mesh = newton.Mesh(vertices, indices, compute_inertia=False)
        mesh_id = mesh.finalize(device=device)

    xform = wp.transform_identity()
    size = wp.vec3(1.0, 1.0, 1.0)

    cases = [
        ("hit", wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0), 2.0),
    ]

    for name, origin, direction, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, xform, size, GeoType.MESH, origin, direction, mesh_id],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-3)


def test_convex_hull_ray_intersect_via_geom(test: TestRaycast, device: str):
    """Test convex hull raycasting through the ray_intersect_mesh interface."""
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)

    vertices = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.int32)
    with wp.ScopedDevice(device):
        mesh = newton.Mesh(vertices, indices, compute_inertia=False)
        mesh_id = mesh.finalize(device=device)

    xform = wp.transform_identity()
    size = wp.vec3(1.0, 1.0, 1.0)

    cases = [
        ("hit", wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0), 2.0),
    ]

    for name, origin, direction, expected in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, xform, size, GeoType.CONVEX_MESH, origin, direction, mesh_id],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=1e-3)


def _hfield_mesh(device: str, data: np.ndarray, hx: float, hy: float, min_z: float, max_z: float) -> wp.Mesh:
    """Build a ``wp.Mesh`` from raw heightfield data the same way the builder does.

    Uses the same triangulation (two CCW triangles per cell) so test results are
    directly comparable to collision-kernel behaviour.
    """
    nrow, ncol = data.shape
    d_min, d_max = float(data.min()), float(data.max())
    normalized = (data - d_min) / (d_max - d_min) if d_max > d_min else np.zeros_like(data)

    z_range = max_z - min_z
    dx = 2.0 * hx / (ncol - 1)
    dy = 2.0 * hy / (nrow - 1)

    verts = np.empty((nrow * ncol, 3), dtype=np.float32)
    for r in range(nrow):
        for c in range(ncol):
            idx = r * ncol + c
            verts[idx] = [-hx + c * dx, -hy + r * dy, min_z + float(normalized[r, c]) * z_range]

    indices = np.empty((nrow - 1) * (ncol - 1) * 6, dtype=np.int32)
    i = 0
    for r in range(nrow - 1):
        for c in range(ncol - 1):
            v00, v10 = r * ncol + c, r * ncol + (c + 1)
            v01, v11 = (r + 1) * ncol + c, (r + 1) * ncol + (c + 1)
            indices[i : i + 6] = [v00, v10, v11, v00, v11, v01]
            i += 6

    with wp.ScopedDevice(device):
        points = wp.array(verts, dtype=wp.vec3)
        idx_arr = wp.array(indices, dtype=wp.int32)
        return wp.Mesh(points=points, velocities=wp.zeros_like(points), indices=idx_arr)


def test_ray_intersect_heightfield(test: TestRaycast, device: str):
    """Heightfield raycasts via wp.Mesh BVH query. Regression for issue #2412."""
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    identity = wp.transform_identity()

    # 1) Flat heightfield at z=1 on a 3x3 grid over [-2, 2]^2.
    flat = np.full((3, 3), 1.0, dtype=np.float32)
    mesh_flat = _hfield_mesh(device, flat, hx=2.0, hy=2.0, min_z=1.0, max_z=1.0)

    # 2) Tilted 2x2 cell: corner (1,1) raised to z=1, the rest at z=0 over [-1, 1]^2.
    tilt = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    mesh_tilt = _hfield_mesh(device, tilt, hx=1.0, hy=1.0, min_z=0.0, max_z=1.0)

    # Translated flat heightfield (shifted +2 in z) to exercise geom_to_world.
    xform_shift_z = wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())

    size = wp.vec3(1.0, 1.0, 1.0)
    # (name, xform, mesh, origin, direction, expected_t, delta)
    cases = [
        (
            "flat_hit_from_above",
            identity,
            mesh_flat,
            wp.vec3(0.0, 0.0, 5.0),
            wp.vec3(0.0, 0.0, -1.0),
            4.0,
            1e-4,
        ),
        (
            "tilt_hit_sloped_face",
            identity,
            mesh_tilt,
            wp.vec3(0.5, -0.5, 2.0),
            wp.vec3(0.0, 0.0, -1.0),
            # analytic: triangle (p00=(-1,-1,0), p10=(1,-1,0), p11=(1,1,1)) contains
            # XY=(0.5,-0.5); plane z at that XY is 0.25, so t = 2.0 - 0.25.
            1.75,
            1e-4,
        ),
        (
            "miss_outside_extent",
            identity,
            mesh_flat,
            wp.vec3(5.0, 5.0, 5.0),
            wp.vec3(0.0, 0.0, -1.0),
            -1.0,
            1e-5,
        ),
        (
            "miss_parallel_above",
            identity,
            mesh_flat,
            wp.vec3(0.0, 0.0, 5.0),
            wp.vec3(1.0, 0.0, 0.0),
            -1.0,
            1e-5,
        ),
        (
            "translated_flat_hit",
            xform_shift_z,
            mesh_flat,
            wp.vec3(0.0, 0.0, 6.0),
            wp.vec3(0.0, 0.0, -1.0),
            3.0,  # surface now at z=3
            1e-4,
        ),
    ]

    for name, xform, mesh, origin, direction, expected, delta in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, xform, size, GeoType.HFIELD, origin, direction, mesh.id],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected, delta=delta)


def test_ray_intersect_heightfield_normals(test: TestRaycast, device: str):
    """Validate surface normals returned for HFIELD hits via wp.Mesh query.

    For a flat heightfield the normal is exactly world +Z. For the tilted
    (p00, p10, p11) triangle with p11 raised to z=1 over a [-1, 1]^2 cell, the
    plane normal is proportional to ``(0, -1, 2)`` -- we check the unit-length
    version.
    """
    out_t = wp.zeros(1, dtype=float, device=device)
    out_n = wp.zeros(1, dtype=wp.vec3, device=device)
    identity = wp.transform_identity()

    flat = np.full((3, 3), 1.0, dtype=np.float32)
    mesh_flat = _hfield_mesh(device, flat, hx=2.0, hy=2.0, min_z=1.0, max_z=1.0)
    tilt = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    mesh_tilt = _hfield_mesh(device, tilt, hx=1.0, hy=1.0, min_z=0.0, max_z=1.0)

    sqrt5 = float(np.sqrt(5.0))
    size = wp.vec3(1.0, 1.0, 1.0)
    # (name, mesh, origin, direction, expected_t, expected_normal)
    cases = [
        (
            "flat_normal_z",
            mesh_flat,
            wp.vec3(0.0, 0.0, 5.0),
            wp.vec3(0.0, 0.0, -1.0),
            4.0,
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ),
        (
            "sloped_normal",
            mesh_tilt,
            wp.vec3(0.5, -0.5, 2.0),
            wp.vec3(0.0, 0.0, -1.0),
            1.75,
            np.array([0.0, -1.0 / sqrt5, 2.0 / sqrt5], dtype=np.float32),
        ),
    ]

    for name, mesh, origin, direction, expected_t, expected_n in cases:
        with test.subTest(name):
            wp.launch(
                kernel_test_geom,
                dim=1,
                inputs=[out_t, out_n, identity, size, GeoType.HFIELD, origin, direction, mesh.id],
                device=device,
            )
            test.assertAlmostEqual(out_t.numpy()[0], expected_t, delta=1e-4)
            got_n = out_n.numpy()[0]
            # Normal must be unit length (ray_intersect_mesh normalises it).
            test.assertAlmostEqual(float(np.linalg.norm(got_n)), 1.0, delta=1e-4)
            # Match the analytic normal component-wise.
            for axis, expected_val in enumerate(expected_n):
                test.assertAlmostEqual(float(got_n[axis]), float(expected_val), delta=1e-4)


def test_ray_intersect_heightfield_scaled(test: TestRaycast, device: str):
    """Per-instance ``scale`` on ``add_shape_heightfield`` is honored by the raycast.

    Exercises the full ``ModelBuilder -> finalize -> raycast_kernel`` pipeline.
    A ray at ``x=1.5`` (outside the unit-scale extent ``[-1, 1]`` but inside the
    scaled extent ``[-2, 2]``) must hit on the scaled instance and miss on the
    unscaled one. The scaled instance must also hit at the correctly scaled z.
    """
    # ``min_z = max_z = 1`` pins the flat surface at local z=1 regardless of
    # the Heightfield constructor's elevation normalization.
    flat = np.ones((3, 3), dtype=np.float32)
    hf = Heightfield(data=flat, nrow=3, ncol=3, hx=1.0, hy=1.0, min_z=1.0, max_z=1.0)

    builder_scaled = newton.ModelBuilder()
    builder_scaled.add_shape_heightfield(heightfield=hf, scale=(2.0, 2.0, 2.0))
    model_scaled = builder_scaled.finalize(device=device)
    state_scaled = model_scaled.state()

    builder_unscaled = newton.ModelBuilder()
    builder_unscaled.add_shape_heightfield(heightfield=hf)
    model_unscaled = builder_unscaled.finalize(device=device)
    state_unscaled = model_unscaled.state()

    def cast(model, state, origin, direction):
        min_dist = wp.array([1.0e10], dtype=float, device=device)
        min_index = wp.array([-1], dtype=int, device=device)
        min_body_index = wp.array([-1], dtype=int, device=device)
        lock = wp.array([0], dtype=wp.int32, device=device)
        empty_world = wp.array([], dtype=int, device=device)
        empty_offsets = wp.array([], dtype=wp.vec3, device=device)
        empty_mask = wp.array([], dtype=int, device=device)
        wp.launch(
            raycast_kernel,
            dim=model.shape_count,
            inputs=[
                state.body_q,
                model.shape_body,
                model.shape_transform,
                model.shape_type,
                model.shape_scale,
                model.shape_source_ptr,
                origin,
                direction,
                lock,
            ],
            outputs=[
                min_dist,
                min_index,
                min_body_index,
                empty_world,
                empty_offsets,
                empty_mask,
                wp.array([], dtype=wp.bool, device=device),
                wp.array([], dtype=wp.int32, device=device),
            ],
            device=device,
        )
        dist = float(min_dist.numpy()[0])
        return dist if dist < 1.0e10 else -1.0

    direction = wp.vec3(0.0, 0.0, -1.0)

    # Inside scaled extent [-2, 2] at x=1.5 but outside unit extent [-1, 1].
    with test.subTest("scaled_hit_outside_unit_extent"):
        t_scaled = cast(model_scaled, state_scaled, wp.vec3(1.5, 0.0, 5.0), direction)
        test.assertAlmostEqual(t_scaled, 3.0, delta=1e-4)  # mesh z=1 * scale_z=2 → surface at 2; 5-2=3
    with test.subTest("unscaled_miss_outside_unit_extent"):
        t_unscaled = cast(model_unscaled, state_unscaled, wp.vec3(1.5, 0.0, 5.0), direction)
        test.assertAlmostEqual(t_unscaled, -1.0, delta=1e-5)

    # Center ray confirms the scaled z-range: hit at z=2 vs z=1 unscaled.
    with test.subTest("scaled_center_z"):
        t_scaled_center = cast(model_scaled, state_scaled, wp.vec3(0.0, 0.0, 5.0), direction)
        test.assertAlmostEqual(t_scaled_center, 3.0, delta=1e-4)
    with test.subTest("unscaled_center_z"):
        t_unscaled_center = cast(model_unscaled, state_unscaled, wp.vec3(0.0, 0.0, 5.0), direction)
        test.assertAlmostEqual(t_unscaled_center, 4.0, delta=1e-4)


def _make_intersection_model(device: str):
    builder = newton.ModelBuilder()
    builder.begin_world()
    sphere_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_sphere(body=sphere_body, radius=0.5)

    box_body = builder.add_body(xform=wp.transform(wp.vec3(3.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(body=box_body, hx=0.5, hy=0.5, hz=0.5)
    builder.end_world()

    return builder.finalize(device=device)


def test_intersect_ray(test: TestRaycast, device: str, backend: str = "warp"):
    model = _make_intersection_model(device)
    if backend == "optix":
        model.bvh_build_shapes(model.state(), backend="optix")

    origins = wp.array(
        np.array(
            [
                [-2.0, 0.0, 0.0],
                [3.0, 0.0, 2.0],
                [0.0, 2.0, 0.0],
            ],
            dtype=np.float32,
        ),
        dtype=wp.vec3,
        device=device,
    )
    directions = wp.array(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        dtype=wp.vec3,
        device=device,
    )
    worlds = wp.array(np.array([0, 0, 0], dtype=np.int32), dtype=wp.int32, device=device)

    out_dist = wp.empty(shape=3, dtype=float, device=device)
    out_shape_id = wp.empty(shape=3, dtype=wp.int32, device=device)
    out_normal = wp.empty(shape=3, dtype=wp.vec3, device=device)
    newton.intersect_ray(
        model,
        backend=backend,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        out_dist=out_dist,
        out_shape_id=out_shape_id,
        out_normal=out_normal,
    )

    np.testing.assert_allclose(out_dist.numpy(), np.array([1.5, 1.5, -1.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_array_equal(out_shape_id.numpy(), np.array([0, 1, -1], dtype=np.int32))
    np.testing.assert_allclose(
        out_normal.numpy(),
        np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-5,
    )

    # Lowering the box takes effect after a refit.
    state = model.state()
    body_q = state.body_q.numpy()
    body_q[1, 2] = -1.0
    state.body_q.assign(body_q)
    model.bvh_refit_shapes(state, backend=backend)
    newton.intersect_ray(
        model, backend=backend, ray_origins=origins, ray_directions=directions, ray_worlds=worlds, out_dist=out_dist
    )
    np.testing.assert_allclose(out_dist.numpy(), np.array([1.5, 2.5, -1.0], dtype=np.float32), atol=1e-5)

    if backend == "optix":
        # A shape that leaves its world's cell is hidden and flagged instead of reaching another world's cell.
        test.assertEqual(model.optix_shapes.out_of_cell.numpy()[0], 0)
        body_q[1, 0] = 100.0
        state.body_q.assign(body_q)
        model.bvh_refit_shapes(state, backend="optix")
        shapes = model.optix_shapes
        masks = shapes.instances.numpy()["visibility_mask"]
        np.testing.assert_array_equal(masks[np.argsort(shapes.instance_shapes.numpy())], [1, 0])
        test.assertEqual(shapes.out_of_cell.numpy()[0], 1)
        old_shapes = weakref.ref(shapes)
        del shapes

        # A larger extent leaves room for the move.
        model.bvh_build_shapes(state, backend="optix", optix_extent=200.0)
        test.assertIsNone(old_shapes(), "A cached raycast kernel retained the previous OptiX shapes")
        far = wp.array([[100.0, 0.0, 2.0]], dtype=wp.vec3, device=device)
        newton.intersect_ray(
            model,
            backend=backend,
            ray_origins=far,
            ray_directions=directions[1:2],
            ray_worlds=worlds[:1],
            out_dist=out_dist,
        )
        np.testing.assert_allclose(out_dist.numpy()[0], 2.5, atol=1e-4)
        test.assertEqual(model.optix_shapes.out_of_cell.numpy()[0], 0)


@wp.kernel
def _copy_ray_count_for_test(source: wp.array[wp.int32], count: wp.array[wp.int32]):
    count[0] = source[0]


def _assert_intersect_ray_count(
    model, origins, directions, worlds, expected_dist, expected_shape, expected_normal, device
):
    """Check counted rays and untouched outputs for ordinary launches and captured replays."""
    count = wp.zeros(1, dtype=wp.int32, device=device)
    n = len(expected_dist)
    out_dist = wp.full(n, 99.0, dtype=float, device=device)
    out_shape = wp.full(n, 99, dtype=wp.int32, device=device)
    out_normal = wp.full(n, wp.vec3(99.0), dtype=wp.vec3, device=device)

    def cast():
        newton.intersect_ray(
            model,
            ray_origins=origins,
            ray_directions=directions,
            ray_worlds=worlds,
            ray_count=count,
            out_dist=out_dist,
            out_shape_id=out_shape,
            out_normal=out_normal,
        )

    def check(cast_rays):
        dist = np.full_like(expected_dist, 99.0)
        shape = np.full_like(expected_shape, 99)
        normal = np.full_like(expected_normal, 99.0)
        dist[:cast_rays] = expected_dist[:cast_rays]
        shape[:cast_rays] = expected_shape[:cast_rays]
        normal[:cast_rays] = expected_normal[:cast_rays]
        np.testing.assert_allclose(out_dist.numpy(), dist, atol=1e-5)
        np.testing.assert_array_equal(out_shape.numpy(), shape)
        np.testing.assert_allclose(out_normal.numpy(), normal, atol=1e-5)

    def exercise(launch, count_input):
        for cast_rays in (0, 3, n, 2):
            count_input.fill_(cast_rays)
            out_dist.fill_(99.0)
            out_shape.fill_(99)
            out_normal.fill_(wp.vec3(99.0))
            launch()
            check(cast_rays)

    exercise(cast, count)
    if wp.get_device(device).is_cuda:
        count_input = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(_copy_ray_count_for_test, dim=1, inputs=[count_input], outputs=[count], device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.launch(_copy_ray_count_for_test, dim=1, inputs=[count_input], outputs=[count], device=device)
            cast()
        exercise(lambda: wp.capture_launch(capture.graph), count_input)

    # Counted casts may request just one output channel.
    count.fill_(3)
    out_shape.fill_(99)
    newton.intersect_ray(
        model,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        ray_count=count,
        out_shape_id=out_shape,
    )
    expected = np.full_like(expected_shape, 99)
    expected[:3] = expected_shape[:3]
    np.testing.assert_array_equal(out_shape.numpy(), expected)


def test_intersect_ray_count(test: TestRaycast, device: str):
    """Cast a device-controlled prefix without changing outputs beyond it."""
    model = _make_intersection_model(device)
    origins = wp.array(
        [[-2.0, 0.0, 0.0], [3.0, 0.0, 2.0], [0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [3.0, 0.0, 2.0]],
        dtype=wp.vec3,
        device=device,
    )
    directions = wp.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=wp.vec3,
        device=device,
    )
    worlds = wp.zeros(5, dtype=wp.int32, device=device)
    expected_dist = np.array([1.5, 1.5, -1.0, 1.5, 1.5], dtype=np.float32)
    expected_shape = np.array([0, 1, -1, 0, 1], dtype=np.int32)
    expected_normal = np.array([[-1, 0, 0], [0, 0, 1], [0, 0, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32)
    _assert_intersect_ray_count(
        model, origins, directions, worlds, expected_dist, expected_shape, expected_normal, device
    )

    with test.assertRaisesRegex(ValueError, "OptiX.*ray_count"):
        newton.intersect_ray(
            model,
            backend="optix",
            ray_origins=origins,
            ray_directions=directions,
            ray_worlds=worlds,
            ray_count=wp.zeros(1, dtype=wp.int32, device=device),
        )


def test_intersect_ray_distant_shapes(test: TestRaycast, device: str):
    """Exercise the old 1e9 cutoff, sub-ULP radii, cap misses, and a nearby cap on a long capsule."""
    builder = newton.ModelBuilder()
    far = 2.0**31
    radius = 2.0**26
    for add_shape in (builder.add_shape_capsule, builder.add_shape_cylinder):
        for r in (radius, 1.0):
            builder.begin_world()
            add_shape(-1, radius=r, half_height=r)
            builder.end_world()
    builder.begin_world()
    builder.add_shape_capsule(-1, radius=1.0, half_height=far - 256.0)
    builder.end_world()
    model = builder.finalize(device=device)

    # A unit radius is smaller than one float32 ULP at this distance. The
    # large radius gives a representable entry distance distinct from the center.
    origins = [(-far, 0.0, 0.0)] * 4 + [(-far, 0.875, 1.75), (0.0, 0.0, -far), (0.0, 0.0, 0.0)]
    directions = [(1.0, 0.0, 0.0)] * 5 + [(0.0, 0.0, 1.0)] * 2
    dist = wp.empty(len(origins), dtype=float, device=device)
    normal = wp.empty(len(origins), dtype=wp.vec3, device=device)
    newton.intersect_ray(
        model,
        ray_origins=wp.array(origins, dtype=wp.vec3, device=device),
        ray_directions=wp.array(directions, dtype=wp.vec3, device=device),
        ray_worlds=wp.array([0, 1, 2, 3, 1, 4, 4], dtype=wp.int32, device=device),
        out_dist=dist,
        out_normal=normal,
    )
    test.assertEqual(dist.numpy().tolist(), [far - radius, far, far - radius, far, -1.0, 255.0, far - 256.0])
    expected = [(-1.0, 0.0, 0.0)] * 4 + [(0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)]
    np.testing.assert_array_equal(normal.numpy(), expected)


def test_intersect_ray_distant_side_normals(test: TestRaycast, device: str):
    """A ray can approach the side of a long shape while moving away from its center."""
    builder = newton.ModelBuilder()
    far = 2.0**31
    half_height = 4.0 * far
    z = 2.0**60
    translated = wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
    raised = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    rotated = wp.transform(wp.vec3(0.0), wp.quat(0.5, 0.5, 0.5, 0.5))
    tiny = 2.0**-48
    offset = wp.transform(wp.vec3(0.75 * tiny, -0.75 * tiny, 0.0), wp.quat_identity())
    for add_shape, radius, height, pose in (
        (builder.add_shape_capsule, 1.0, half_height, None),
        (builder.add_shape_cylinder, 1.0, half_height, None),
        (builder.add_shape_cylinder, 2.0**-10, far - 256.0, None),
        (builder.add_shape_cylinder, 2.0**25, 1.0, translated),
        (builder.add_shape_capsule, 1.0, 2.0**56, None),
        (builder.add_shape_cylinder, 1.0, 2.0**56, None),
        (builder.add_shape_cylinder, 1.0, far, raised),
        (builder.add_shape_cylinder, 1.0, 1.0, rotated),
        (builder.add_shape_cylinder, tiny, half_height, offset),
    ):
        builder.begin_world()
        add_shape(-1, radius=radius, half_height=height, xform=pose)
        builder.end_world()
    model = builder.finalize(device=device)

    dx = np.sqrt(0.75)
    dz = np.sqrt(0.5)
    # World, origin, direction, expected distance and normal.
    cases = [
        (0, (-far, 0, 2 * far), (0.5, 0, dx), 2 * far, (-1, 0, 0)),
        (1, (-far, 0, 2 * far), (0.5, 0, dx), 2 * far, (-1, 0, 0)),
        # The side hit is below the top, but its height rounds to the cap.
        (1, (-dx * far, 0, half_height - 0.5 * far), (dx, 0, 0.5), far, (-1, 0, 0)),
        # This nearly axial ray reaches the side only after passing the top disk.
        (2, (-(2**20), 0, 16), (2.0**-11, 0, 1.0 - 2.0**-23), -1.0, (0, 0, 0)),
        # A shared world translation must not obscure a nearby cap.
        (3, (2**24, 0, z), (dx, 0, 0.5), 2.0, (0, 0, 1)),
        # From inside a very tall shape the side is only one unit away.
        (4, (0.5, 0, 2**55), (0.5, 0, dx), 1.0, (1, 0, 0)),
        (5, (0.5, 0, 2**55), (0.5, 0, -dx), 1.0, (1, 0, 0)),
        # Outside the expanded box, the large axial offset must not obscure a short entry distance.
        (4, (3, 0, 2**55), (-0.5, 0, dx), 4.0, (1, 0, 0)),
        (5, (3, 0, 2**55), (-0.5, 0, dx), 4.0, (1, 0, 0)),
        # The origin is one unit below the cap even though float32 rounds its local Z to far.
        (6, (0, 0, far), (0, 0, 1), 1.0, (0, 0, 1)),
        # The rotated cylinder has its axis along world X.
        (7, (0, 0, -far), (0, 0, 1), far, (0, 0, -1)),
        # Inside the bounding sphere, a diagonal ray still misses the thin side by a sub-ULP offset.
        (8, (-0.5 * far, -0.5 * far, -dz * far), (0.5, 0.5, dz), -1.0, (0, 0, 0)),
        (8, (-0.5 * far, -0.5 * far, 0.5 * half_height), (0.5, 0.5, dz), -1.0, (0, 0, 0)),
        # The same miss must survive a transverse crossing time that rounds in float32.
        (8, (-2 * far, -2 * far, 0), (0.6, 0.6, np.sqrt(0.28)), -1.0, (0, 0, 0)),
    ]
    worlds, origins, directions, distances, normals = zip(*cases, strict=True)
    dist = wp.empty(len(cases), dtype=float, device=device)
    normal = wp.empty(len(cases), dtype=wp.vec3, device=device)
    newton.intersect_ray(
        model,
        ray_origins=wp.array(origins, dtype=wp.vec3, device=device),
        ray_directions=wp.array(directions, dtype=wp.vec3, device=device),
        ray_worlds=wp.array(worlds, dtype=wp.int32, device=device),
        out_dist=dist,
        out_normal=normal,
    )
    test.assertEqual(dist.numpy().tolist(), list(distances))
    np.testing.assert_array_equal(normal.numpy(), normals)


def test_intersect_ray_world_planes(test: TestRaycast, device: str, backend: str = "warp"):
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.25 * np.pi)

    def cast(worlds, x, direction=(0.0, 0.0, -1.0)):
        """Cast a ray from ``(x, 0, 1)`` in world 0 of a model with rotated planes ``(z, size)``."""
        builder = newton.ModelBuilder()
        for planes in worlds:
            builder.begin_world()
            for z, size in planes:
                builder.add_shape_plane(xform=wp.transform(wp.vec3(0.0, 0.0, z), rotation), width=size, length=size)
            builder.end_world()
        model = builder.finalize(device=device)
        if backend == "optix":
            model.bvh_build_shapes(model.state(), backend="optix")
        out_dist = wp.empty(1, dtype=float, device=device)
        out_shape_id = wp.empty(1, dtype=wp.int32, device=device)
        newton.intersect_ray(
            model,
            backend=backend,
            ray_origins=wp.array([[x, 0.0, 1.0]], dtype=wp.vec3, device=device),
            ray_directions=wp.array([direction], dtype=wp.vec3, device=device),
            ray_worlds=wp.array([0], dtype=wp.int32, device=device),
            out_dist=out_dist,
            out_shape_id=out_shape_id,
        )
        return out_dist.numpy()[0], out_shape_id.numpy()[0]

    # An off-center hit on a finite plane.
    np.testing.assert_allclose(cast([[(0.0, 4.0)]], 1.5), (1.0, 0), atol=1e-5)
    # World 1's infinite plane must not occlude world 0's.
    np.testing.assert_allclose(cast([[(-0.5, 0.0)], [(0.0, 0.0)]], 0.9), (1.5, 0), atol=1e-5)
    # A shallow ray hits an infinite per-world plane far outside the world's shapes.
    pitch = np.radians(5.0)
    hit = cast([[(0.0, 0.0)], [(0.0, 0.0)]], 0.0, (np.cos(pitch), 0.0, -np.sin(pitch)))
    np.testing.assert_allclose(hit, (1.0 / np.sin(pitch), 0), rtol=1e-5)


def _make_global_world_model(device: str):
    """Two worlds each with a sphere, plus a global-world box shared by both."""
    builder = newton.ModelBuilder()

    # Global world (-1): box at the origin, accessible from every world.
    global_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    global_box = builder.add_shape_box(body=global_body, hx=0.5, hy=0.5, hz=0.5)

    builder.begin_world()
    body0 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 5.0, 0.0), wp.quat_identity()))
    sphere0 = builder.add_shape_sphere(body=body0, radius=0.5)
    builder.end_world()

    builder.begin_world()
    body1 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 10.0, 0.0), wp.quat_identity()))
    sphere1 = builder.add_shape_sphere(body=body1, radius=0.5)
    builder.end_world()

    return builder.finalize(device=device), global_box, sphere0, sphere1


def test_intersect_ray_global_world(test: TestRaycast, device: str, backend: str = "warp"):
    model, global_box, sphere0, sphere1 = _make_global_world_model(device)
    if backend == "optix":
        model.bvh_build_shapes(model.state(), backend="optix")

    # Rays fired along -y toward each world's sphere and the global box.
    origins = wp.array(
        np.array(
            [
                [0.0, 5.0, 5.0],  # world 0 sphere
                [0.0, 10.0, 5.0],  # world 1 sphere
                [0.0, 0.0, 5.0],  # global box, queried from world 0
                [0.0, 0.0, 5.0],  # global box, queried from world -1
                [0.0, 10.0, 5.0],  # world 1 sphere is invisible from world 0
            ],
            dtype=np.float32,
        ),
        dtype=wp.vec3,
        device=device,
    )
    directions = wp.array(
        np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (5, 1)),
        dtype=wp.vec3,
        device=device,
    )
    worlds = wp.array(np.array([0, 1, 0, -1, 0], dtype=np.int32), dtype=wp.int32, device=device)

    out_dist = wp.empty(shape=5, dtype=float, device=device)
    out_shape_id = wp.empty(shape=5, dtype=wp.int32, device=device)
    out_normal = wp.empty(shape=5, dtype=wp.vec3, device=device)
    newton.intersect_ray(
        model,
        backend=backend,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        enable_global_world=True,
        out_dist=out_dist,
        out_shape_id=out_shape_id,
        out_normal=out_normal,
    )

    np.testing.assert_allclose(out_dist.numpy(), np.array([4.5, 4.5, 4.5, 4.5, -1.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_array_equal(
        out_shape_id.numpy(), np.array([sphere0, sphere1, global_box, global_box, -1], dtype=np.int32)
    )


def test_intersect_ray_heightfield_uses_finalize_bvh(test: TestRaycast, device: str, backend: str = "warp"):
    builder = newton.ModelBuilder()
    heightfield = Heightfield(data=np.zeros((2, 2), dtype=np.float32), nrow=2, ncol=2, hx=1.0, hy=1.0)
    shape_id = builder.add_shape_heightfield(heightfield=heightfield)
    model = builder.finalize(device=device)
    if backend == "optix":
        model.bvh_build_shapes(model.state(), backend="optix")

    test.assertEqual(model.bvh_shape_count_enabled, 1)

    origins = wp.array(np.array([[0.0, 0.0, 2.0]], dtype=np.float32), dtype=wp.vec3, device=device)
    directions = wp.array(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), dtype=wp.vec3, device=device)
    worlds = wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=device)
    out_dist = wp.empty(shape=1, dtype=float, device=device)
    out_shape_id = wp.empty(shape=1, dtype=wp.int32, device=device)

    newton.intersect_ray(
        model,
        backend=backend,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        out_dist=out_dist,
        out_shape_id=out_shape_id,
    )

    np.testing.assert_allclose(out_dist.numpy(), np.array([2.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_array_equal(out_shape_id.numpy(), np.array([shape_id], dtype=np.int32))


def test_intersect_ray_heightfield_flat_at_min_z(test: TestRaycast, device: str):
    """Rays from above hit terrain that is flat at ``min_z`` with a +Z normal (issue #4452)."""
    # Left half flat at min_z, right half bumpy.
    elevation = np.zeros((8, 8), dtype=np.float32)
    elevation[:, 4:] = np.random.default_rng(0).uniform(0.2, 1.0, (8, 4))
    builder = newton.ModelBuilder()
    shape_id = builder.add_shape_heightfield(
        heightfield=Heightfield(elevation, nrow=8, ncol=8, hx=0.5, hy=0.5, min_z=0.0, max_z=0.2)
    )
    model = builder.finalize(device=device)

    # Vertical rays onto the flat cells, x in [-0.5, -1/14].
    xs, ys = np.meshgrid(np.linspace(-0.45, -0.1, 10), np.linspace(-0.45, 0.45, 10))
    origins = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=1).astype(np.float32)
    n = len(origins)
    out_dist = wp.empty(n, dtype=float, device=device)
    out_shape_id = wp.empty(n, dtype=wp.int32, device=device)
    out_normal = wp.empty(n, dtype=wp.vec3, device=device)
    newton.intersect_ray(
        model,
        ray_origins=wp.array(origins, dtype=wp.vec3, device=device),
        ray_directions=wp.array(np.tile([0.0, 0.0, -1.0], (n, 1)), dtype=wp.vec3, device=device),
        ray_worlds=wp.full(n, -1, dtype=wp.int32, device=device),
        out_dist=out_dist,
        out_shape_id=out_shape_id,
        out_normal=out_normal,
    )

    np.testing.assert_array_equal(out_shape_id.numpy(), np.full(n, shape_id, dtype=np.int32))
    np.testing.assert_allclose(out_dist.numpy(), np.ones(n, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(out_normal.numpy(), np.tile([0.0, 0.0, 1.0], (n, 1)), atol=1e-5)


def test_intersect_ray_includes_collision_shapes_on_request(test: TestRaycast, device: str):
    """Include collision-only shapes in the shape BVH when requested."""
    builder = newton.ModelBuilder()
    visible_cfg = newton.ModelBuilder.ShapeConfig(
        is_visible=True, has_shape_collision=False, has_particle_collision=False
    )
    shape_collision_cfg = newton.ModelBuilder.ShapeConfig(
        is_visible=False, has_shape_collision=True, has_particle_collision=False
    )
    particle_collision_cfg = newton.ModelBuilder.ShapeConfig(
        is_visible=False, has_shape_collision=False, has_particle_collision=True
    )
    visible_shape = builder.add_shape_sphere(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), cfg=visible_cfg
    )
    shape_collision = builder.add_shape_sphere(
        body=-1, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()), cfg=shape_collision_cfg
    )
    particle_collision = builder.add_shape_sphere(
        body=-1, xform=wp.transform(wp.vec3(4.0, 0.0, 0.0), wp.quat_identity()), cfg=particle_collision_cfg
    )
    model = builder.finalize(device=device)

    test.assertEqual(model.bvh_shape_count_enabled, 1)
    np.testing.assert_array_equal(model.bvh_shape_enabled.numpy()[:1], np.array([visible_shape]))

    model.bvh_build_shapes(
        model,
        shape_flags=newton.ShapeFlags.VISIBLE | newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES,
    )

    test.assertEqual(model.bvh_shape_count_enabled, 3)
    np.testing.assert_array_equal(
        np.sort(model.bvh_shape_enabled.numpy()[:3]),
        np.array([visible_shape, shape_collision, particle_collision]),
    )

    origins = wp.array(
        np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [4.0, 0.0, 2.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    directions = wp.array(np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (3, 1)), dtype=wp.vec3, device=device)
    worlds = wp.array(np.full(3, -1, dtype=np.int32), dtype=wp.int32, device=device)
    out_shape_id = wp.empty(shape=3, dtype=wp.int32, device=device)
    newton.intersect_ray(
        model,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        out_shape_id=out_shape_id,
    )

    np.testing.assert_array_equal(out_shape_id.numpy(), np.array([visible_shape, shape_collision, particle_collision]))


devices = get_test_devices()
add_function_test(TestRaycast, "test_ray_intersect_plane", test_ray_intersect_plane, devices=devices)
add_function_test(TestRaycast, "test_ray_intersect_sphere", test_ray_intersect_sphere, devices=devices)
add_function_test(TestRaycast, "test_ray_intersect_box", test_ray_intersect_box, devices=devices)
add_function_test(
    TestRaycast, "test_ray_intersect_box_edge_normal", test_ray_intersect_box_edge_normal, devices=devices
)
add_function_test(TestRaycast, "test_ray_intersect_capsule", test_ray_intersect_capsule, devices=devices)
add_function_test(TestRaycast, "test_ray_intersect_cylinder", test_ray_intersect_cylinder, devices=devices)
add_function_test(
    TestRaycast, "test_ray_intersect_barrel_cylinder", test_ray_intersect_barrel_cylinder, devices=devices
)
add_function_test(TestRaycast, "test_ray_intersect_cone", test_ray_intersect_cone, devices=devices)
add_function_test(TestRaycast, "test_ray_intersect_ellipsoid", test_ray_intersect_ellipsoid, devices=devices)
add_function_test(TestRaycast, "test_ray_intersect_mesh", test_ray_intersect_mesh, devices=devices)
add_function_test(TestRaycast, "test_mesh_ray_intersect", test_mesh_ray_intersect, devices=devices)
add_function_test(
    TestRaycast, "test_convex_hull_ray_intersect_via_geom", test_convex_hull_ray_intersect_via_geom, devices=devices
)
add_function_test(
    TestRaycast,
    "test_ray_intersect_heightfield",
    test_ray_intersect_heightfield,
    devices=devices,
)
add_function_test(
    TestRaycast,
    "test_ray_intersect_heightfield_normals",
    test_ray_intersect_heightfield_normals,
    devices=devices,
)
add_function_test(
    TestRaycast,
    "test_ray_intersect_heightfield_scaled",
    test_ray_intersect_heightfield_scaled,
    devices=devices,
)
add_function_test(TestRaycast, "test_intersect_ray", test_intersect_ray, devices=devices)
add_function_test(TestRaycast, "test_intersect_ray_count", test_intersect_ray_count, devices=devices)
add_function_test(TestRaycast, "test_intersect_ray_distant_shapes", test_intersect_ray_distant_shapes, devices=devices)
add_function_test(
    TestRaycast, "test_intersect_ray_distant_side_normals", test_intersect_ray_distant_side_normals, devices=devices
)
for test_func in (
    test_intersect_ray,
    test_intersect_ray_global_world,
    test_intersect_ray_heightfield_uses_finalize_bvh,
    test_intersect_ray_world_planes,
):
    add_function_test(
        TestRaycast,
        f"{test_func.__name__}_optix",
        test_func,
        devices=[d for d in devices if d.is_cuda],
        requires=("warp_optix",),
        backend="optix",
    )
add_function_test(TestRaycast, "test_intersect_ray_global_world", test_intersect_ray_global_world, devices=devices)
add_function_test(TestRaycast, "test_intersect_ray_world_planes", test_intersect_ray_world_planes, devices=devices)
add_function_test(
    TestRaycast,
    "test_intersect_ray_includes_collision_shapes_on_request",
    test_intersect_ray_includes_collision_shapes_on_request,
    devices=devices,
)
add_function_test(
    TestRaycast,
    "test_intersect_ray_heightfield_uses_finalize_bvh",
    test_intersect_ray_heightfield_uses_finalize_bvh,
    devices=devices,
)
add_function_test(
    TestRaycast,
    "test_intersect_ray_heightfield_flat_at_min_z",
    test_intersect_ray_heightfield_flat_at_min_z,
    devices=devices,
)


def test_intersect_ray_skips_transparent_shapes_but_keeps_requested_colliders(test: TestRaycast, device: str):
    """A zero-opacity shape is dropped by the VISIBLE mask but kept when selected through a collision flag."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(is_visible=True, has_shape_collision=True, has_particle_collision=False)
    solid = builder.add_shape_sphere(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), cfg=cfg, opacity=1.0
    )
    transparent = builder.add_shape_sphere(
        body=-1, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()), cfg=cfg, opacity=0.0
    )
    model = builder.finalize(device=device)

    test.assertEqual(model.bvh_shape_count_enabled, 1)
    np.testing.assert_array_equal(model.bvh_shape_enabled.numpy()[:1], np.array([solid]))

    model.bvh_build_shapes(model, shape_flags=newton.ShapeFlags.COLLIDE_SHAPES)

    test.assertEqual(model.bvh_shape_count_enabled, 2)
    np.testing.assert_array_equal(np.sort(model.bvh_shape_enabled.numpy()[:2]), np.array([solid, transparent]))

    origins = wp.array(np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]], dtype=np.float32), dtype=wp.vec3, device=device)
    directions = wp.array(np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (2, 1)), dtype=wp.vec3, device=device)
    worlds = wp.array(np.full(2, -1, dtype=np.int32), dtype=wp.int32, device=device)
    out_shape_id = wp.empty(shape=2, dtype=wp.int32, device=device)
    newton.intersect_ray(
        model,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        out_shape_id=out_shape_id,
    )

    np.testing.assert_array_equal(out_shape_id.numpy(), np.array([solid, transparent]))


def test_intersect_ray_misses_when_no_shape_is_selected(test: TestRaycast, device: str):
    """An empty shape selection is a valid BVH, so every ray reports the documented miss."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(is_visible=True, has_shape_collision=False, has_particle_collision=False)
    builder.add_shape_sphere(body=-1, xform=wp.transform_identity(), cfg=cfg, opacity=0.0)
    model = builder.finalize(device=device)

    test.assertEqual(model.bvh_shape_count_enabled, 0)

    origins = wp.array(np.array([[0.0, 0.0, 2.0]], dtype=np.float32), dtype=wp.vec3, device=device)
    directions = wp.array(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), dtype=wp.vec3, device=device)
    worlds = wp.array(np.array([-1], dtype=np.int32), dtype=wp.int32, device=device)
    out_dist = wp.full(shape=1, value=5.0, dtype=float, device=device)
    out_shape_id = wp.full(shape=1, value=7, dtype=wp.int32, device=device)
    out_normal = wp.full(shape=1, value=wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=device)
    newton.intersect_ray(
        model,
        ray_origins=origins,
        ray_directions=directions,
        ray_worlds=worlds,
        out_dist=out_dist,
        out_shape_id=out_shape_id,
        out_normal=out_normal,
    )

    np.testing.assert_array_equal(out_dist.numpy(), np.array([-1.0], dtype=np.float32))
    np.testing.assert_array_equal(out_shape_id.numpy(), np.array([-1], dtype=np.int32))
    np.testing.assert_array_equal(out_normal.numpy(), np.zeros((1, 3), dtype=np.float32))

    origins = wp.array([[0.0, 0.0, 2.0]] * 5, dtype=wp.vec3, device=device)
    directions = wp.array([[0.0, 0.0, -1.0]] * 5, dtype=wp.vec3, device=device)
    worlds = wp.full(5, -1, dtype=wp.int32, device=device)
    _assert_intersect_ray_count(
        model,
        origins,
        directions,
        worlds,
        np.full(5, -1.0, dtype=np.float32),
        np.full(5, -1, dtype=np.int32),
        np.zeros((5, 3), dtype=np.float32),
        device,
    )


add_function_test(
    TestRaycast,
    "test_intersect_ray_skips_transparent_shapes_but_keeps_requested_colliders",
    test_intersect_ray_skips_transparent_shapes_but_keeps_requested_colliders,
    devices=devices,
)
add_function_test(
    TestRaycast,
    "test_intersect_ray_misses_when_no_shape_is_selected",
    test_intersect_ray_misses_when_no_shape_is_selected,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
