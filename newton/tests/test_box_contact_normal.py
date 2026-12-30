# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cover contact normals and footprints for convex shapes."""

import gc
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry.collision_core import post_process_minkowski_only
from newton._src.geometry.contact_data import ContactData
from newton._src.geometry.multicontact import (
    EPS,
    IncrementalPlaneTracker,
    _SamplePoints,
    add_contact_feature_point,
    create_build_manifold,
    trim_all_in_place,
    update_incremental_plane_tracker,
)
from newton._src.geometry.support_function import GenericShapeData, SupportMapDataProvider, support_map
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices, requires


def test_box_contact_nearby_face(test, device, *, split=False):
    """Use the nearby slab face for primitive and convex-mesh partners in either order."""
    half = (0.0126257, 0.0126257, 0.0252514)
    mesh = newton.Mesh.create_box(*half, duplicate_vertices=False, compute_inertia=False)
    rotations = (wp.quat_identity(), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7))
    builder = newton.ModelBuilder()
    cases = []
    # One world per case keeps the pairs independent while sharing a single collide call.
    for thickness, use_mesh, swap, rotation, tilt, height in product(
        (0.03, 1.0), (False, True), (False, True), rotations, (0.0, 0.17), (0.2326, 0.22, 0.216, 0.2552494)
    ):
        builder.begin_world()
        frame = wp.transform(wp.vec3(0.0), rotation)
        table_pose = frame * wp.transform(wp.vec3(0.585, 0.0, 0.23 - thickness / 2), wp.quat_identity())
        object_pose = frame * wp.transform(
            wp.vec3(0.735, -0.35, height), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), tilt)
        )
        body = builder.add_body(xform=object_pose)
        table_shape = object_shape = -1
        for is_table in (False, True) if swap else (True, False):
            if is_table:
                table_shape = builder.add_shape_box(
                    body=-1,
                    xform=table_pose,
                    hx=0.3675,
                    hy=0.61,
                    hz=thickness / 2,
                    cfg=builder.ShapeConfig(gap=0.01),
                )
            elif use_mesh:
                object_shape = builder.add_shape_convex_hull(body=body, mesh=mesh, cfg=builder.ShapeConfig(gap=0.001))
            else:
                object_shape = builder.add_shape_box(
                    body=body, hx=half[0], hy=half[1], hz=half[2], cfg=builder.ShapeConfig(gap=0.001)
                )
        builder.end_world()
        cases.append(
            (table_shape, object_shape, table_pose, object_pose, thickness, use_mesh, swap, rotation, tilt, height)
        )
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]
    points = [contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count]]
    matched = 0
    for table_shape, object_shape, table_pose, object_pose, thickness, use_mesh, swap, rotation, tilt, height in cases:
        with test.subTest(thickness=thickness, mesh=use_mesh, swap=swap, rotation=rotation, tilt=tilt, height=height):
            pair = np.minimum(shape0, shape1) == min(table_shape, object_shape)
            pair &= np.maximum(shape0, shape1) == max(table_shape, object_shape)
            indices = np.flatnonzero(pair)
            matched += len(indices)
            test.assertGreater(len(indices), 0)
            upward = np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, 1.0)))
            signs = np.where(shape0[indices] == table_shape, 1.0, -1.0)
            np.testing.assert_allclose(normals[indices], signs[:, None] * upward, atol=1.0e-4)
            depths = []
            for i in indices:
                table_side = 0 if shape0[i] == table_shape else 1
                table_point = points[table_side][i]
                object_local = points[1 - table_side][i]
                object_point = np.asarray(wp.transform_point(object_pose, wp.vec3(object_local)))
                table_local = np.asarray(wp.transform_point(wp.transform_inverse(table_pose), wp.vec3(table_point)))
                test.assertAlmostEqual(float(table_local[2]), thickness / 2, delta=1.0e-5)
                test.assertLessEqual(abs(float(np.max(np.abs(object_local) - half))), 1.0e-5)
                depths.append(float(np.dot(table_point - object_point, upward)))
            expected_depth = 0.23 - height + half[2] * np.cos(tilt) + half[0] * np.sin(tilt)
            test.assertAlmostEqual(max(depths), expected_depth, delta=1.0e-5)
    # Contacts between worlds would belong to no case.
    test.assertEqual(matched, count)


class TestBoxContactNormal(unittest.TestCase):
    pass


@requires("scipy")
def test_box_mesh_minimum_depth(test, device):
    """Match an independent Minkowski hull for oblique and edge contacts."""
    from scipy.spatial import ConvexHull

    vertices = np.array([[-0.4, -0.3, -0.2], [0.6, -0.2, -0.25], [0.15, 0.7, -0.3], [0.05, 0.1, 0.7]])
    hull = ConvexHull(vertices)
    mesh = newton.Mesh(vertices, hull.simplices.flatten(), compute_inertia=False)
    half = np.array([0.45, 0.35, 0.3])
    corners = np.array(list(product(*[(-value, value) for value in half])))
    rotations = (wp.quat_identity(), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, -1.0, 0.5)), 0.39))
    for position, rotation, swap in product(
        ((0.35, 0.15, 0.2), (0.2, 0.25, 0.3), (0.55, 0.2, 0.2)), rotations, (False, True)
    ):
        with test.subTest(position=position, rotation=rotation, swap=swap):
            partner = np.array([wp.quat_rotate(rotation, wp.vec3(vertex)) for vertex in vertices]) + position
            difference = (corners[:, None] - partner[None, :]).reshape(-1, 3)
            planes = ConvexHull(difference).equations
            closest = planes[np.argmax(planes[:, 3])]
            expected_depth = -closest[3]
            test.assertGreater(expected_depth, 0.0)
            expected_normal = closest[:3]
            builder = newton.ModelBuilder()
            pose = wp.transform(wp.vec3(position), rotation)
            body = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
            box_shape = -1
            for is_box in (False, True) if swap else (True, False):
                if is_box:
                    box_shape = builder.add_shape_box(body=-1, hx=half[0], hy=half[1], hz=half[2])
                else:
                    builder.add_shape_convex_hull(body=body, mesh=mesh, cfg=builder.ShapeConfig(density=0.0))
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            normals = contacts.rigid_contact_normal.numpy()[:count]
            signs = np.where(shape0 == box_shape, 1.0, -1.0)
            np.testing.assert_allclose(normals, signs[:, None] * expected_normal, atol=1.0e-4)
            points = [contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count]]
            depths = []
            for i in range(count):
                side = 0 if shape0[i] == box_shape else 1
                box_point = points[side][i]
                local = points[1 - side][i]
                mesh_point = np.asarray(wp.transform_point(pose, wp.vec3(local)))
                test.assertLessEqual(abs(float(np.max(np.abs(box_point) - half))), 1.0e-5)
                test.assertLessEqual(abs(float(np.max(hull.equations[:, :3] @ local + hull.equations[:, 3]))), 1.0e-5)
                depths.append(np.dot(box_point - mesh_point, expected_normal))
            test.assertAlmostEqual(max(depths), expected_depth, delta=1.0e-5)


add_function_test(
    TestBoxContactNormal, "test_box_mesh_minimum_depth", test_box_mesh_minimum_depth, devices=get_test_devices()
)


@requires("scipy")
def test_box_mesh_minimum_depth_split(test, device):
    """Check the cooperative axis search against the independent hull oracle."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0):
        test_box_mesh_minimum_depth(test, device)


add_function_test(
    TestBoxContactNormal,
    "test_box_mesh_minimum_depth_split",
    test_box_mesh_minimum_depth_split,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestBoxContactNormal, "test_box_contact_nearby_face", test_box_contact_nearby_face, devices=get_test_devices()
)


def test_box_contact_nearby_face_split(test, device):
    """Use the nearby slab face through the split CUDA collision kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0):
        test_box_contact_nearby_face(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_box_contact_nearby_face_split",
    test_box_contact_nearby_face_split,
    devices=get_cuda_test_devices(),
)


def test_box_contact_split_reuse(test, device):
    """Reuse captured box work across overlap, separation, and empty queues."""
    half = (0.0126257, 0.0126257, 0.0252514)
    for use_mesh in (False, True):
        builder = newton.ModelBuilder()
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0.585, 0.0, 0.215)),
            hx=0.3675,
            hy=0.61,
            hz=0.015,
            cfg=builder.ShapeConfig(gap=0.01),
        )
        body = builder.add_body(xform=wp.transform(wp.vec3(0.735, -0.35, 0.2326)))
        if use_mesh:
            builder.add_shape_convex_hull(
                body, mesh=newton.Mesh.create_box(*half, duplicate_vertices=False), cfg=builder.ShapeConfig(gap=0.001)
            )
        else:
            builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=builder.ShapeConfig(gap=0.001))
        model = builder.finalize(device)
        with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0):
            pipeline = newton.CollisionPipeline(model, broad_phase="sap")
        state = model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        # Cyclic GC can destroy SDF textures from earlier scenes during capture.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedCapture(device=device) as capture:
                pipeline.collide(state, contacts)
        finally:
            if gc_was_enabled:
                gc.enable()
        poses = state.body_q.numpy()
        for height in (0.2326, 0.256, 0.27, 0.2326):
            with test.subTest(mesh=use_mesh, height=height):
                poses[body, 2] = height
                state.body_q.assign(poses)
                wp.capture_launch(capture.graph)
                count = int(contacts.rigid_contact_count.numpy()[0])
                if height == 0.27:
                    test.assertEqual(count, 0)
                    np.testing.assert_array_equal(pipeline.narrow_phase.split_gjk_work_count.numpy(), (0, 0))
                    continue
                test.assertGreater(count, 0)
                normals = contacts.rigid_contact_normal.numpy()[:count]
                # Normalizing a submillimeter GJK gap amplifies float32
                # cancellation in the world-space witness subtraction.
                normal_tolerance = 3.0e-4 if height == 0.256 else 1.0e-4
                np.testing.assert_allclose(
                    normals, np.broadcast_to((0.0, 0.0, 1.0), normals.shape), atol=normal_tolerance
                )
                table = contacts.rigid_contact_point0.numpy()[:count]
                partner = contacts.rigid_contact_point1.numpy()[:count] + poses[body, :3]
                depth = np.sum((table - partner) * normals, axis=1)
                np.testing.assert_allclose(depth, 0.23 - height + half[2], atol=1.0e-5)


add_function_test(
    TestBoxContactNormal, "test_box_contact_split_reuse", test_box_contact_split_reuse, devices=get_cuda_test_devices()
)


def test_convex_contact_near_plate_end(test, device, *, split=False):
    """Keep shallow convex contacts on the nearby plate face in either shape order."""
    builder = newton.ModelBuilder()
    cases = []
    frame_rotations = (wp.quat_identity(), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7))
    for plate, partner, swap, rotation, thickness, distance, penetration in product(
        ("box", "hull"),
        ("hull", "cylinder", "cone", "ellipsoid"),
        (False, True),
        frame_rotations,
        (0.01, 0.6),
        (0.04, 0.6),
        (0.002, 0.004),
    ):
        builder.begin_world()
        frame = wp.transform(wp.vec3(0.0), rotation)
        plate_pose = frame * wp.transform(wp.vec3(0.0, 0.0, -thickness / 2), wp.quat_identity())
        body = builder.add_body(
            xform=frame * wp.transform(wp.vec3(0.6 - distance, 0.0, 0.005 - penetration), wp.quat_identity())
        )
        plate_shape = -1
        for is_plate in (False, True) if swap else (True, False):
            if is_plate:
                if plate == "box":
                    plate_shape = builder.add_shape_box(-1, xform=plate_pose, hx=0.6, hy=0.15, hz=thickness / 2)
                else:
                    plate_shape = builder.add_shape_convex_hull(
                        -1,
                        xform=plate_pose,
                        mesh=newton.Mesh.create_box(0.6, 0.15, thickness / 2, duplicate_vertices=False),
                    )
            elif partner == "hull":
                builder.add_shape_convex_hull(
                    body, mesh=newton.Mesh.create_box(0.025, 0.015, 0.005, duplicate_vertices=False)
                )
            elif partner == "cylinder":
                builder.add_shape_cylinder(
                    body,
                    xform=wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.pi / 2)),
                    radius=0.005,
                    half_height=0.025,
                )
            elif partner == "cone":
                builder.add_shape_cone(body, radius=0.02, half_height=0.005)
            else:
                builder.add_shape_ellipsoid(body, rx=0.025, ry=0.015, rz=0.005)
        builder.end_world()
        cases.append((plate_shape, body, rotation, penetration, (plate, partner, swap, thickness, distance)))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", deterministic=wp.DeterministicMode.RUN_TO_RUN)
    test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
    state = model.state()
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]
    point0 = contacts.rigid_contact_point0.numpy()[:count]
    point1 = contacts.rigid_contact_point1.numpy()[:count]
    poses = state.body_q.numpy()
    for plate_shape, body, rotation, penetration, description in cases:
        with test.subTest(case=description, rotation=rotation, penetration=penetration):
            mask = (shape0 == plate_shape) | (shape1 == plate_shape)
            test.assertTrue(np.any(mask))
            signs = np.where(shape0[mask] == plate_shape, 1.0, -1.0)
            upward = np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, 1.0)))
            np.testing.assert_allclose(normals[mask], signs[:, None] * upward, atol=1.0e-3)
            partner0 = shape0[mask] != plate_shape
            world0, world1 = point0[mask].copy(), point1[mask].copy()
            pose = wp.transform(wp.vec3(*poses[body, :3]), wp.quat(*poses[body, 3:]))
            for i in range(len(world0)):
                if partner0[i]:
                    world0[i] = np.asarray(wp.transform_point(pose, wp.vec3(world0[i])))
                else:
                    world1[i] = np.asarray(wp.transform_point(pose, wp.vec3(world1[i])))
            depths = np.sum((world0 - world1) * normals[mask], axis=1)
            np.testing.assert_allclose(depths, penetration, atol=2.0e-5)
    if device.is_cuda:
        # Cyclic GC can destroy SDF textures from earlier scenes during capture.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedCapture(device=device) as capture:
                pipeline.collide(state, contacts)
        finally:
            if gc_was_enabled:
                gc.enable()
        for lift in (0.3, 0.0):
            lifted = poses.copy()
            for _plate_shape, body, rotation, _penetration, _description in cases:
                lifted[body, :3] += lift * np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, 1.0)))
            state.body_q.assign(lifted)
            wp.capture_launch(capture.graph)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0 if lift else count)
            if not lift:
                np.testing.assert_allclose(contacts.rigid_contact_normal.numpy()[:count], normals, atol=1.0e-5)


add_function_test(
    TestBoxContactNormal,
    "test_convex_contact_near_plate_end",
    test_convex_contact_near_plate_end,
    devices=get_test_devices(),
)


def test_convex_contact_near_plate_end_split(test, device):
    """Check plate-end contacts through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_convex_contact_near_plate_end(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_convex_contact_near_plate_end_split",
    test_convex_contact_near_plate_end_split,
    devices=get_cuda_test_devices(),
)


def test_small_convex_contact_footprint(test, device, *, split=False):
    """Preserve both sides of submillimeter contact faces in either shape order."""
    for scale, geometry, swap in product(
        (1.0, 10.0), ("box", "square", "cylinder_face", "cylinder_edge"), (False, True)
    ):
        with test.subTest(scale=scale, geometry=geometry, swap=swap):
            builder = newton.ModelBuilder()
            if geometry == "square" and scale == 1.0:
                # The 0.8 mm square has a valid axial moment of about 9.9e-13 kg m^2.
                builder.inertia_absolute_tolerance = 1.0e-13
            cylinder = geometry.startswith("cylinder")
            phase = wp.pi / 64 if geometry == "cylinder_face" else 0.0
            rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -wp.pi / 2)
            rotation *= wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), phase)
            radius = 0.00725 * scale
            half_width = radius * np.sin(phase) if cylinder else 0.0004 * scale
            half_height = half_width if geometry == "square" else 0.024375 * scale
            bottom = radius * np.cos(phase) if cylinder else radius
            pose = wp.transform(wp.vec3(0.585, -0.22, 0.23 + bottom - 1.0e-5 * scale), rotation)
            body = builder.add_body(xform=pose)
            mesh = (
                newton.Mesh.create_cylinder(radius, half_height, up_axis=newton.Axis.Z, segments=64)
                if cylinder
                else newton.Mesh.create_box(half_width, radius, half_height, duplicate_vertices=False)
            )
            for is_table in (False, True) if swap else (True, False):
                if is_table:
                    table_shape = builder.add_shape_box(
                        -1, xform=wp.transform(wp.vec3(0.585, 0.0, 0.215)), hx=0.3675, hy=0.61, hz=0.015
                    )
                else:
                    builder.add_shape_convex_hull(body, mesh=mesh)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            if geometry == "cylinder_edge":
                test.assertEqual(count, 2)
            else:
                test.assertGreaterEqual(count, 4)
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            point0 = contacts.rigid_contact_point0.numpy()[:count]
            point1 = contacts.rigid_contact_point1.numpy()[:count]
            object_points = np.where((shape0 == table_shape)[:, None], point1, point0)
            world_points = np.array([wp.transform_point(pose, wp.vec3(p)) for p in object_points])
            # The complete footprint must bracket the center of mass on both axes.
            np.testing.assert_allclose(
                [world_points[:, 0].min(), world_points[:, 0].max()],
                [0.585 - half_width, 0.585 + half_width],
                atol=max(2.0e-6 * scale, 1.1e-5 if geometry == "cylinder_edge" else 0.0),
                rtol=0.0,
            )
            np.testing.assert_allclose(
                [world_points[:, 1].min(), world_points[:, 1].max()],
                [-0.22 - half_height, -0.22 + half_height],
                atol=2.0e-6 * scale,
                rtol=0.0,
            )
            np.testing.assert_allclose(world_points[:, 2], 0.23 - 1.0e-5 * scale, atol=2.0e-6 * scale)


add_function_test(
    TestBoxContactNormal,
    "test_small_convex_contact_footprint",
    test_small_convex_contact_footprint,
    devices=get_test_devices(),
)


def test_small_convex_contact_footprint_split(test, device):
    """Preserve small contact faces through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0):
        test_small_convex_contact_footprint(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_small_convex_contact_footprint_split",
    test_small_convex_contact_footprint_split,
    devices=get_cuda_test_devices(),
)


def test_capsule_box_edge_contact(test, device, *, split=False):
    """Keep one capsule endpoint contact and preserve an overlapping segment."""
    # Regression for #4756, resolved by the GJK convergence changes in #4771.
    for center_x, expected_x in ((-0.075, [-0.05]), (-0.025, [-0.05, 0.0])):
        with test.subTest(center_x=center_x):
            builder = newton.ModelBuilder()
            rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi)
            builder.add_shape_capsule(
                -1,
                xform=wp.transform((center_x, 0.0, 0.012), rotation),
                radius=0.012,
                half_height=0.025,
            )
            box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.074 - 1.0e-5), wp.quat_identity()))
            box_shape = builder.add_shape_box(box, hx=0.05, hy=0.08, hz=0.05)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertEqual(count, len(expected_x))
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            point0 = contacts.rigid_contact_point0.numpy()[:count]
            point1 = contacts.rigid_contact_point1.numpy()[:count]
            box_points = np.where((shape0 == box_shape)[:, None], point0, point1)
            np.testing.assert_allclose(np.sort(box_points[:, 0]), expected_x, atol=1.0e-5, rtol=0.0)
            np.testing.assert_allclose(box_points[:, 1], 0.0, atol=1.0e-5, rtol=0.0)
            np.testing.assert_allclose(box_points[:, 2], -0.05, atol=1.0e-5, rtol=0.0)


add_function_test(
    TestBoxContactNormal,
    "test_capsule_box_edge_contact",
    test_capsule_box_edge_contact,
    devices=get_test_devices(),
)


def test_capsule_box_edge_contact_split(test, device):
    """Check capsule endpoint and segment contacts through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_capsule_box_edge_contact(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_capsule_box_edge_contact_split",
    test_capsule_box_edge_contact_split,
    devices=get_cuda_test_devices(),
)


def test_capsule_cylinder_tangent_contact(test, device, *, split=False):
    """Use a single contact where a capsule is tangent to a straight cylinder's side."""
    rotations = (wp.quat_identity(), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7))
    for swap, rotation, angle in product((False, True), rotations, (wp.pi / 2, wp.pi / 6, wp.pi / 12)):
        with test.subTest(swap=swap, rotation=rotation, angle=angle):
            radius, capsule_radius, overlap = 0.025, 0.003, 0.0001
            frame = wp.transform(wp.vec3(0.585, -0.22, 0.046), rotation)
            capsule_pose = frame * wp.transform(
                wp.vec3(0.0, radius + capsule_radius - overlap, 0.0),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle),
            )
            builder = newton.ModelBuilder()
            body = builder.add_body(xform=capsule_pose)
            for is_cylinder in (False, True) if swap else (True, False):
                if is_cylinder:
                    cylinder_shape = builder.add_shape_cylinder(-1, xform=frame, radius=radius, half_height=0.00465)
                else:
                    builder.add_shape_capsule(body, radius=capsule_radius, half_height=0.0075)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
            cylinder_first = int(contacts.rigid_contact_shape0.numpy()[0]) == cylinder_shape
            normal = contacts.rigid_contact_normal.numpy()[0]
            expected_normal = np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 1.0, 0.0)))
            np.testing.assert_allclose(normal, expected_normal if cylinder_first else -expected_normal, atol=1.0e-4)
            point0, point1 = contacts.rigid_contact_point0.numpy()[0], contacts.rigid_contact_point1.numpy()[0]
            cylinder_point = point0 if cylinder_first else point1
            capsule_point = point1 if cylinder_first else point0
            # Oblique crossings amplify axial error in the deepest GJK witness.
            witness_tolerance = 1.0e-5 if angle == wp.pi / 2 else 1.0e-4
            np.testing.assert_allclose(
                cylinder_point, np.asarray(wp.transform_point(frame, wp.vec3(0.0, radius, 0.0))), atol=witness_tolerance
            )
            # The capsule's radius is stored as a separate friction-anchor offset.
            np.testing.assert_allclose(capsule_point[[0, 2]], [0.0, 0.0], atol=witness_tolerance)
            offset0, offset1 = contacts.rigid_contact_offset0.numpy()[0], contacts.rigid_contact_offset1.numpy()[0]
            capsule_offset = offset1 if cylinder_first else offset0
            np.testing.assert_allclose(capsule_offset, [0.0, -capsule_radius, 0.0], atol=1.0e-6)


add_function_test(
    TestBoxContactNormal,
    "test_capsule_cylinder_tangent_contact",
    test_capsule_cylinder_tangent_contact,
    devices=get_test_devices(),
)


def test_capsule_cylinder_tangent_contact_split(test, device):
    """Check tangent capsule-cylinder contacts through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_capsule_cylinder_tangent_contact(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_capsule_cylinder_tangent_contact_split",
    test_capsule_cylinder_tangent_contact_split,
    devices=get_cuda_test_devices(),
)


def test_resized_primitive_contact(test, device, *, split=False):
    """Keep shallow contact normals after resizing either primitive at runtime."""
    for resized, swap in product(("box", "cylinder"), (False, True)):
        with test.subTest(resized=resized, swap=swap):
            builder = newton.ModelBuilder()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.63, 0.0, 0.049)))
            for is_box in (False, True) if swap else (True, False):
                if is_box:
                    box = builder.add_shape_box(
                        -1,
                        hx=0.6 / 1.05 if resized == "box" else 0.6,
                        hy=0.15,
                        hz=0.025,
                        cfg=builder.ShapeConfig(gap=0.0),
                    )
                else:
                    cylinder = builder.add_shape_cylinder(
                        body,
                        xform=wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.pi / 2)),
                        radius=0.025 / 1.05 if resized == "cylinder" else 0.025,
                        half_height=0.05,
                        cfg=builder.ShapeConfig(gap=0.0),
                    )
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            state, contacts = model.state(), pipeline.contacts()
            for factor in (1.0, 0.5, 1.0):
                scales = model.shape_scale.numpy()
                scales[box, 0] = 0.6 * factor if resized == "box" else 0.6
                scales[cylinder, 0] = 0.025 * factor if resized == "cylinder" else 0.025
                model.shape_scale.assign(scales)
                pipeline.collide(state, contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                if factor == 0.5:
                    test.assertEqual(count, 0)
                    continue
                test.assertGreater(count, 0)
                shape0 = contacts.rigid_contact_shape0.numpy()[:count]
                normals = contacts.rigid_contact_normal.numpy()[:count]
                expected = np.where((shape0 == box)[:, None], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
                np.testing.assert_allclose(normals, expected, atol=1.0e-4)


add_function_test(
    TestBoxContactNormal, "test_resized_primitive_contact", test_resized_primitive_contact, devices=get_test_devices()
)


def test_resized_primitive_contact_split(test, device):
    """Check runtime primitive resizing through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_resized_primitive_contact(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_resized_primitive_contact_split",
    test_resized_primitive_contact_split,
    devices=get_cuda_test_devices(),
)


@wp.struct
class _ManifoldWriterData:
    contacts: wp.array[ContactData]
    count: wp.array[int]


@wp.func
def _write_manifold_contact(contact: ContactData, writer: _ManifoldWriterData, slot: int):
    index = wp.atomic_add(writer.count, 0, 1)
    writer.contacts[index] = contact


_build_cylinder_manifold = create_build_manifold(support_map, _write_manifold_contact, post_process_minkowski_only)


@wp.kernel(enable_backward=False)
def _cylinder_manifold_kernel(axial_error: float, swap: bool, cap: bool, writer: _ManifoldWriterData):
    shape_a = GenericShapeData()
    shape_a.shape_type = int(newton.GeoType.CYLINDER)
    shape_a.scale = wp.vec3(0.025, 0.05, 0.0)
    shape_b = shape_a
    shape_b.scale = wp.vec3(0.003, 0.0075, 0.0)
    if swap:
        shape_a.scale = wp.vec3(0.003, 0.0075, 0.0)
        shape_b.scale = wp.vec3(0.025, 0.05, 0.0)
    sign = -1.0 if swap else 1.0
    position = wp.vec3(sign * 0.0279, 0.0, 0.0)
    point_a = wp.vec3(sign * shape_a.scale[0], 0.0, 0.0)
    point_b = position - wp.vec3(sign * shape_b.scale[0], 0.0, 0.0)
    normal = wp.normalize(wp.vec3(sign, sign * 0.006, axial_error))
    if cap:
        position = wp.vec3(0.001, 0.0, 0.0574)
        point_a = wp.vec3(0.001, 0.0, shape_a.scale[1])
        point_b = position - wp.vec3(0.0, 0.0, shape_b.scale[1])
        normal = wp.vec3(0.0, 0.0, 1.0)
    _build_cylinder_manifold(
        shape_a,
        shape_b,
        wp.quat_identity(),
        wp.vec3(0.0),
        wp.quat_identity(),
        position,
        point_a,
        point_b,
        normal,
        SupportMapDataProvider(),
        writer,
        ContactData(),
    )


def test_parallel_cylinder_manifold_normal_error(test, device):
    """Preserve side endpoints under normal error while retaining cylinder cap faces."""
    with wp.ScopedDevice(device):
        writer = _ManifoldWriterData()
        writer.contacts = wp.empty(5, dtype=ContactData)
        writer.count = wp.zeros(1, dtype=int)
        for error, swap, cap in product((0.0, 5.0e-5, -2.0e-4, 1.0e-3), (False, True), (False, True)):
            with test.subTest(error=error, swap=swap, cap=cap):
                writer.count.zero_()
                wp.launch(_cylinder_manifold_kernel, 1, inputs=[error, swap, cap, writer])
                count = int(writer.count.numpy()[0])
                if cap:
                    test.assertGreaterEqual(count, 3)
                else:
                    test.assertEqual(count, 2)
                    points = writer.contacts.numpy()["contact_point_center"][:count]
                    np.testing.assert_allclose(np.sort(points[:, 2]), [-0.0075, 0.0075], atol=1.0e-5)


add_function_test(
    TestBoxContactNormal,
    "test_parallel_cylinder_manifold_normal_error",
    test_parallel_cylinder_manifold_normal_error,
    devices=get_test_devices(),
)


def test_parallel_cylinder_contact_endpoints(test, device, *, split=False):
    """Retain both endpoints and the exact side normal of the contact line between parallel cylinders."""
    # Rotated scenes, such as Y-up, leave a rounding-level cross product between the shared axes.
    rotations = (
        wp.quat_identity(),
        wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * wp.pi),
        wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7),
    )
    for swap, rotation in product((False, True), rotations):
        with test.subTest(swap=swap, rotation=rotation):
            frame = wp.transform(wp.vec3(0.0), rotation)
            builder = newton.ModelBuilder()
            body = builder.add_body(xform=frame * wp.transform(wp.vec3(0.0279, 0.0, 0.0)))
            for is_large in (False, True) if swap else (True, False):
                if is_large:
                    large = builder.add_shape_cylinder(-1, xform=frame, radius=0.025, half_height=0.05)
                else:
                    builder.add_shape_cylinder(body, radius=0.003, half_height=0.0075)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertEqual(count, 2)
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            point0 = contacts.rigid_contact_point0.numpy()[:count]
            point1 = contacts.rigid_contact_point1.numpy()[:count]
            points = np.where((shape0 == large)[:, None], point1, point0)
            np.testing.assert_allclose(np.sort(points[:, 2]), [-0.0075, 0.0075], atol=1.0e-5)
            # The normal points from shape 0 to shape 1 along the frame's x axis.
            side = np.asarray(wp.quat_rotate(rotation, wp.vec3(1.0, 0.0, 0.0)))
            normals = contacts.rigid_contact_normal.numpy()[:count]
            expected = np.where((shape0 == large)[:, None], side, -side)
            np.testing.assert_allclose(normals, expected, atol=1.0e-6)


add_function_test(
    TestBoxContactNormal,
    "test_parallel_cylinder_contact_endpoints",
    test_parallel_cylinder_contact_endpoints,
    devices=get_test_devices(),
)


def test_parallel_cylinder_contact_endpoints_split(test, device):
    """Retain parallel-cylinder endpoints through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_parallel_cylinder_contact_endpoints(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_parallel_cylinder_contact_endpoints_split",
    test_parallel_cylinder_contact_endpoints_split,
    devices=get_cuda_test_devices(),
)


def test_nearly_parallel_cylinder_line_contact(test, device, *, split=False):
    """Span the whole side line of round sides touching cylinders or ridges, with axes tilted or twisted slightly.

    Standing bottles touch along their sides with axes a fraction of a degree
    apart. A single point, or points that move along the side from pose to
    pose, leave the bottles without support against rocking. A capsule side
    on a convex-hull ridge curves with its full radius, although the narrow
    phase collides its core.
    """
    radius, half_height = 0.03, 0.06
    poses = []
    for twist, tilt in product((-0.4, -0.1, 0.1, 0.4), (-0.2, 0.0, 0.2)):
        rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.radians(twist))) * wp.quat_from_axis_angle(
            wp.vec3(0.0, 1.0, 0.0), float(np.radians(tilt))
        )
        poses.append((rotation, tilt == 0.0))
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.002)
    # A box hull turned 45 degrees about its z axis has a sharp ridge along z at +x.
    ridge = newton.Mesh.create_box(0.05, 0.05, 0.1, duplicate_vertices=False, compute_inertia=False)
    ridge_xform = wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.25 * np.pi))
    ridge_x = 0.05 * np.sqrt(2.0)
    cases = []
    for support, side in (("cylinder", "cylinder"), ("ridge", "cylinder"), ("ridge", "capsule")):
        support_x = radius if support == "cylinder" else ridge_x
        for rotation, untilted in poses:
            # A tilted side meets a sharp ridge only at its end rim.
            if support == "ridge" and not untilted:
                continue
            origin = wp.vec3(0.0, float(len(cases)), 0.0)
            a = builder.add_body(xform=wp.transform(origin))
            b = builder.add_body(xform=wp.transform(origin + wp.vec3(support_x + radius - 2.0e-4, 0.0, 0.0), rotation))
            if support == "cylinder":
                shape_a = builder.add_shape_cylinder(a, radius=radius, half_height=half_height, cfg=cfg)
            else:
                shape_a = builder.add_shape_convex_hull(a, xform=ridge_xform, mesh=ridge, cfg=cfg)
            add_side = builder.add_shape_cylinder if side == "cylinder" else builder.add_shape_capsule
            shape_b = add_side(b, radius=radius, half_height=half_height, cfg=cfg)
            cases.append(((support, side), rotation, shape_a, shape_b))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
    state, contacts = model.state(), pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    point0 = contacts.rigid_contact_point0.numpy()[:count]
    point1 = contacts.rigid_contact_point1.numpy()[:count]
    for kinds, rotation, a, b in cases:
        with test.subTest(kinds=kinds, rotation=rotation):
            rows = np.flatnonzero((shape0 == a) | (shape0 == b))
            test.assertGreaterEqual(len(rows), 2)
            # Heights of the witnesses along the round side, in its body frame.
            heights = np.where(shape0[rows] == b, point0[rows, 2], point1[rows, 2])
            test.assertTrue(np.all((shape0[rows] == b) | (shape1[rows] == b)))
            np.testing.assert_allclose([heights.min(), heights.max()], [-half_height, half_height], atol=2.0e-3)


add_function_test(
    TestBoxContactNormal,
    "test_nearly_parallel_cylinder_line_contact",
    test_nearly_parallel_cylinder_line_contact,
    devices=get_test_devices(),
)


def test_nearly_parallel_cylinder_line_contact_split(test, device):
    """Span nearly parallel cylinder sides through the split CUDA kernels."""
    if not device.is_cuda:
        test.skipTest("Split collision kernels run only on CUDA")
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_nearly_parallel_cylinder_line_contact(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_nearly_parallel_cylinder_line_contact_split",
    test_nearly_parallel_cylinder_line_contact_split,
    devices=get_test_devices(),
)


def test_crossed_cylinders_of_unequal_radii_keep_witnesses_on_surfaces(test, device):
    """Keep the witnesses of a thin cylinder crossing a thick one on the thin cylinder.

    The side contacts spread along the axes while the curved surfaces stay
    within EPS of each other, which is millimeters for a meter-radius side.
    The thin side's witnesses must stay on its surface rather than on its
    tangent plane that far from its line, in either shape order.
    """
    thick, thin, half_height = 1.0, 0.001, 0.3
    rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.radians(1.0)))
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.002)
    thin_shapes = []
    for i, thin_first in enumerate((False, True)):
        origin = wp.vec3(0.0, 4.0 * float(i), 0.0)
        thick_body = builder.add_body(xform=wp.transform(origin))
        thin_body = builder.add_body(xform=wp.transform(origin + wp.vec3(thick + thin - 1.0e-5, 0.0, 0.0), rotation))
        bodies = ((thin_body, thin), (thick_body, thick)) if thin_first else ((thick_body, thick), (thin_body, thin))
        shapes = [builder.add_shape_cylinder(body, radius=r, half_height=half_height, cfg=cfg) for body, r in bodies]
        thin_shapes.append(shapes[0] if thin_first else shapes[1])
    # A short tilted side can project past the rim of its wider neighbor.
    short_height = 0.003
    wide_body = builder.add_body(xform=wp.transform((0.0, 8.0, 0.0)))
    tilted_body = builder.add_body(
        xform=wp.transform((0.3300916, 8.0, 0.001691345), wp.quat_rpy(0.03251672, -0.01040992, 0.0))
    )
    wide = builder.add_shape_cylinder(wide_body, radius=0.3, half_height=short_height, cfg=cfg)
    builder.add_shape_cylinder(tilted_body, radius=0.03, half_height=short_height, cfg=cfg)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    state, contacts = model.state(), pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    point0 = contacts.rigid_contact_point0.numpy()[:count]
    point1 = contacts.rigid_contact_point1.numpy()[:count]
    for thin_shape in thin_shapes:
        with test.subTest(thin_shape=thin_shape):
            rows = np.flatnonzero((shape0 == thin_shape) | (shape1 == thin_shape))
            test.assertGreaterEqual(len(rows), 1)
            # Witnesses are in the body frame, which is the thin cylinder's frame.
            witnesses = np.where((shape0[rows] == thin_shape)[:, None], point0[rows], point1[rows])
            np.testing.assert_array_less(np.hypot(witnesses[:, 0], witnesses[:, 1]), thin + 2.0e-5)
    rows = np.flatnonzero((shape0 == wide) | (shape1 == wide))
    test.assertGreater(len(rows), 0)
    wide_points = np.where((shape0[rows] == wide)[:, None], point0[rows], point1[rows])
    np.testing.assert_array_less(np.abs(wide_points[:, 2]), short_height + 1.0e-5)


add_function_test(
    TestBoxContactNormal,
    "test_crossed_cylinders_of_unequal_radii_keep_witnesses_on_surfaces",
    test_crossed_cylinders_of_unequal_radii_keep_witnesses_on_surfaces,
    devices=get_test_devices(),
)


def test_squat_cylinder_side_contact(test, device, *, split=False):
    """Touch squat upright cylinders on their sides, not through their caps.

    Their enclosing boxes overlap least along the axis, so that bound must
    not replace the side normal of a shallow overlap with a cap normal. The
    last pair is a recorded pair of standing bottles that was launched apart.
    """
    radius, half_height = 0.0305, 0.008
    poses = []
    parallel = set()
    for i, (gap, yaw, heading, tilt) in enumerate(
        product((-1.0e-4, 0.0, 1.0e-3), np.radians((0.0, 20.65, 45.0)), np.radians((0.0, 32.0, 60.0)), (0.0, 0.0035))
    ):
        origin = wp.vec3(0.0, float(i), 0.0)
        offset = (2.0 * radius + gap) * wp.vec3(float(np.cos(heading)), float(np.sin(heading)), 0.0)
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw)) * wp.quat_from_axis_angle(
            wp.vec3(1.0, 0.0, 0.0), float(tilt)
        )
        poses.append((wp.transform(origin), wp.transform(origin + offset, rotation)))
        if tilt == 0.0:
            parallel.add(i)
    poses.append(
        (
            wp.transform((9.600569, -0.0588529, 0.9499933), (-1.4556537e-05, -1.9978555e-05, -0.05258074, 0.9986168)),
            wp.transform((9.655416, -0.03215848, 0.9499909), (-3.155017e-05, 4.4591347e-06, -0.2307867, 0.9730044)),
        )
    )
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.002)
    # Bodies stand on their bottom caps, like bottles.
    shape_xform = wp.transform((0.0, 0.0, half_height), wp.quat_identity())
    pairs = []
    for pose_pair in poses:
        pairs.append(
            tuple(
                builder.add_shape_cylinder(
                    builder.add_body(xform=pose), xform=shape_xform, radius=radius, half_height=half_height, cfg=cfg
                )
                for pose in pose_pair
            )
        )
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
    state, contacts = model.state(), pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]
    points = (contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count])
    shape_body = model.shape_body.numpy()
    body_q = state.body_q.numpy()

    def to_world(shape, point):
        return np.asarray(wp.transform_point(wp.transform(*np.split(body_q[shape_body[shape]], [3])), wp.vec3(*point)))

    for i, (a, b) in enumerate(pairs):
        with test.subTest(pair=i):
            rows = np.flatnonzero((shape0 == a) | (shape0 == b))
            test.assertGreater(len(rows), 0)
            centers = [to_world(s, (0.0, 0.0, half_height)) for s in (a, b)]
            lateral = (centers[1] - centers[0])[:2]
            expected = np.append(lateral / np.linalg.norm(lateral), 0.0)
            gap = np.linalg.norm(lateral) - 2.0 * radius
            if i in parallel:
                test.assertEqual(len(rows), 2)
            for k in rows:
                other = a + b - shape0[k]
                sign = 1.0 if shape0[k] == a else -1.0
                # Parallel sides have an analytic normal. Tilted sides use iterative refinement.
                np.testing.assert_allclose(sign * normals[k], expected, atol=1.0e-6 if i in parallel else 0.02)
                distance = np.dot(to_world(other, points[1][k]) - to_world(shape0[k], points[0][k]), normals[k])
                test.assertAlmostEqual(float(distance), gap, delta=5.0e-5)


add_function_test(
    TestBoxContactNormal,
    "test_squat_cylinder_side_contact",
    test_squat_cylinder_side_contact,
    devices=get_test_devices(),
)


def test_squat_cylinder_side_contact_split(test, device):
    """Touch squat cylinder sides through the split CUDA kernels."""
    if not device.is_cuda:
        test.skipTest("Split collision kernels run only on CUDA")
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0):
        test_squat_cylinder_side_contact(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_squat_cylinder_side_contact_split",
    test_squat_cylinder_side_contact_split,
    devices=get_test_devices(),
)


@requires("scipy")
def test_convex_support_edge_under_yaw(test, device):
    """Keep both ends of a resting edge when a tilted support sample reaches a raised vertex."""
    vertices = list(product((-0.005, 0.005), (-0.005, 0.005), (0.005, 0.010)))
    vertices.extend([(-0.001, 0.0, 0.0), (0.001, 0.0, 0.0), (0.002, 0.0006, 0.000038)])
    hull = newton.Mesh(np.array(vertices), [0, 1, 2], compute_inertia=False).compute_convex_hull()
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.0, margin=0.0)
    cases = []
    for yaw, swap in product((26.05, 26.15), (False, True)):
        builder.begin_world()
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(np.radians(yaw)))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -1.0e-5), rotation))
        for is_hull in (swap, not swap):
            if is_hull:
                shape = builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
            else:
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(0.0, 0.0, -0.025), wp.quat_identity()),
                    hx=0.025,
                    hy=0.025,
                    hz=0.025,
                    cfg=cfg,
                )
        cases.append((yaw, swap, shape))
        builder.end_world()

    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    point0 = contacts.rigid_contact_point0.numpy()[:count]
    point1 = contacts.rigid_contact_point1.numpy()[:count]
    for yaw, swap, shape in cases:
        with test.subTest(yaw=yaw, swap=swap):
            # Only the 2 mm edge penetrates. The adjacent vertex clears the box by 28 micrometers.
            points = np.concatenate((point0[shape0 == shape], point1[shape1 == shape]))
            test.assertGreaterEqual(len(points), 2)
            np.testing.assert_allclose([points[:, 0].min(), points[:, 0].max()], [-0.001, 0.001], atol=1.0e-6)
            np.testing.assert_allclose(points[:, 1:], 0.0, atol=1.0e-6)


add_function_test(
    TestBoxContactNormal,
    "test_convex_support_edge_under_yaw",
    test_convex_support_edge_under_yaw,
    devices=get_test_devices(),
)


@requires("scipy")
def test_tilted_convex_edge_endpoints(test, device):
    """Both penetrating endpoints must be sampled in either shape order."""
    slab_vertices = list(product((-0.02, 0.02), (-0.02, 0.02), (-0.01, 0.0)))
    slab = newton.Mesh(np.array(slab_vertices), [0, 1, 2], compute_inertia=False).compute_convex_hull()
    vertices = list(product((-0.005, 0.005), (-0.005, 0.005), (0.006, 0.010)))
    edge = [(-0.001, 0.0, 0.0), (0.001, 0.0, 65.0e-6)]
    # Slab first, the original queries already find both ends of this gentler edge.
    # Extra queries pick up a third vertex 25 micrometers above the slab and lose the edge.
    beveled = [(0.004, 0.0003, 125.0e-6), (-0.001, 0.0, 0.0), (0.001, 0.0, 30.0e-6)]
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.0, margin=0.0)
    cases = []
    for feature, rotated, orders in (
        (edge, False, (False, True)),
        (edge, True, (False, True)),
        (beveled, False, (False,)),
    ):
        # Change the local frame while keeping the world-space edge fixed.
        rotation = wp.quat(0.0, 0.0, 1.0, 0.0) if rotated else wp.quat_identity()
        local = np.array(vertices + feature) * ([-1, -1, 1] if rotated else [1, 1, 1])
        tip = newton.Mesh(local, [0, 1, 2], compute_inertia=False).compute_convex_hull()
        for swap in orders:
            builder.begin_world()
            base = builder.add_body(is_kinematic=True)
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -100.0e-6), rotation))
            for is_tip in (swap, not swap):
                if is_tip:
                    shape = builder.add_shape_convex_hull(body, mesh=tip, cfg=cfg)
                else:
                    builder.add_shape_convex_hull(base, mesh=slab, cfg=cfg)
            cases.append((rotated, swap, shape, local[-2:]))
            builder.end_world()

    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=False)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    point0 = contacts.rigid_contact_point0.numpy()[:count]
    point1 = contacts.rigid_contact_point1.numpy()[:count]
    for rotated, swap, shape, endpoints in cases:
        with test.subTest(rotated=rotated, swap=swap, rise=endpoints[1, 2]):
            points = np.concatenate((point0[shape0 == shape], point1[shape1 == shape]))
            test.assertGreaterEqual(len(points), 2)
            for endpoint in endpoints:
                test.assertLess(np.min(np.linalg.norm(points - endpoint, axis=1)), 1.0e-6)


add_function_test(
    TestBoxContactNormal,
    "test_tilted_convex_edge_endpoints",
    test_tilted_convex_edge_endpoints,
    devices=get_test_devices(),
)


def test_crossed_plank_sliver_contact(test, device, *, split=False):
    """Collapse the sliver left by crossed planks to a line contact.

    The poses come from a resting Kapla arena: the upper plank overlaps the
    lower one only in a submillimeter strip. Four near-coincident points on
    that strip destabilized the arena's stacks; two points span the line.
    """
    half_extents = (0.004, 0.04995, 0.0125)
    poses = (
        wp.transform(wp.vec3(3.999465227, 0.065413751, 0.025), wp.quat(0.0, 0.0, -0.700978637, 0.713182271)),
        wp.transform(wp.vec3(3.944724798, 0.100316644, 0.05), wp.quat(0.0, 0.0, 0.012709575, 0.999919295)),
    )
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.01)
    builder.add_shape_box(-1, xform=poses[0], hx=half_extents[0], hy=half_extents[1], hz=half_extents[2], cfg=cfg)
    body = builder.add_body(xform=poses[1])
    builder.add_shape_box(body, hx=half_extents[0], hy=half_extents[1], hz=half_extents[2], cfg=cfg)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertEqual(count, 2)
    points = contacts.rigid_contact_point1.numpy()[:count]
    test.assertGreater(float(np.linalg.norm(points[1] - points[0])), 1.0e-3)


add_function_test(
    TestBoxContactNormal,
    "test_crossed_plank_sliver_contact",
    test_crossed_plank_sliver_contact,
    devices=get_test_devices(),
)


def test_crossed_plank_sliver_contact_split(test, device):
    """Collapse crossed-plank slivers through the split CUDA kernels."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0):
        test_crossed_plank_sliver_contact(test, device, split=True)


add_function_test(
    TestBoxContactNormal,
    "test_crossed_plank_sliver_contact_split",
    test_crossed_plank_sliver_contact_split,
    devices=get_cuda_test_devices(),
)


def test_near_parallel_plank_edge_contact(test, device):
    """Keep a line contact between nearly parallel plank edges.

    Neighboring planks in a resting Kapla arena touch along vertical edges
    whose normal is far from every face, so both sampled features are
    lines. Simulated edges are never parallel to float precision: a 0.1
    degree crossing must still give contacts spread along the edges, while
    a steep crossing keeps the single deepest contact.
    """
    hx, hy, hz = 0.004, 0.04995, 0.0125
    yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3)
    pose_a = wp.transform(wp.vec3(3.95, 0.07, 0.05), yaw)
    corner = wp.transform_point(pose_a, wp.vec3(hx, hy, 0.0))
    normal = wp.quat_rotate(yaw, wp.normalize(wp.vec3(1.0, 1.0, 0.0)))
    flipped = yaw * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(wp.pi + np.radians(5.0)))
    for crossing, expected_spread in ((np.radians(0.1), True), (np.radians(30.0), False)):
        with test.subTest(crossing=crossing):
            # Rotate plank B about the normal through its touching corner.
            rotation = wp.quat_from_axis_angle(normal, float(crossing)) * flipped
            corner_b = corner + 1.0e-4 * normal
            pose_b = wp.transform(corner_b - wp.quat_rotate(rotation, wp.vec3(hx, hy, 0.0)), rotation)
            builder = newton.ModelBuilder()
            cfg = newton.ModelBuilder.ShapeConfig(gap=0.01)
            builder.add_shape_box(-1, xform=pose_a, hx=hx, hy=hy, hz=hz, cfg=cfg)
            body = builder.add_body(xform=pose_b)
            builder.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=cfg)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            normals = contacts.rigid_contact_normal.numpy()[:count]
            np.testing.assert_allclose(np.abs(normals @ np.asarray(normal)), 1.0, atol=1.0e-3)
            # Static-shape points are world positions on plank A's edge.
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            points = np.where(
                (shape0 == 0)[:, None],
                contacts.rigid_contact_point0.numpy()[:count],
                contacts.rigid_contact_point1.numpy()[:count],
            )
            spread = float(np.ptp(points[:, 2]))
            if expected_spread:
                test.assertGreaterEqual(count, 2)
                test.assertGreater(spread, 5.0e-3)
                # Allow four float32 ulps at the scene's 4 m offset; the small
                # crossing angle amplifies projected error into band length.
                band_half_length = (EPS + 4.0 * np.spacing(np.float32(4.0))) / np.sin(crossing)
                np.testing.assert_allclose(points[:, 2], 0.05, rtol=0.0, atol=band_half_length)
            else:
                test.assertEqual(count, 1)


add_function_test(
    TestBoxContactNormal,
    "test_near_parallel_plank_edge_contact",
    test_near_parallel_plank_edge_contact,
    devices=get_test_devices(),
)


@wp.kernel(enable_backward=False)
def _trim_lines_kernel(trim: wp.array[wp.vec2], loop: wp.array[wp.vec2], count: wp.array[int]):
    count[0] = trim_all_in_place(trim, 2, loop, 2, 0.0, 0.0)


def test_offset_line_contacts_across_parallel_threshold(test, device):
    """Keep offset line contacts continuous across the parallel-line threshold.

    Normal error can offset projected supporting lines by more than EPS. The
    parallel branch tolerates this offset, so a crossing just above its angle
    threshold must keep the overlap too, while a steep crossing outside the
    overlap still collapses to the single deepest contact.
    """
    length, offset = 0.1, 20.0 * EPS
    trim = wp.array([wp.vec2(0.0, 0.0), wp.vec2(length, 0.0)], dtype=wp.vec2, device=device)
    for rise, expected in ((0.0, 2), (1.0e-5 * length, 2), (length, 0)):
        with test.subTest(rise=rise):
            loop = wp.array([wp.vec2(0.0, offset), wp.vec2(length, offset + rise)], dtype=wp.vec2, device=device)
            count = wp.zeros(1, dtype=int, device=device)
            wp.launch(_trim_lines_kernel, 1, inputs=[trim, loop], outputs=[count], device=device)
            test.assertEqual(int(count.numpy()[0]), expected)
            if expected == 2:
                np.testing.assert_allclose(loop.numpy()[:, 0], [0.0, length], atol=1.0e-7)


add_function_test(
    TestBoxContactNormal,
    "test_offset_line_contacts_across_parallel_threshold",
    test_offset_line_contacts_across_parallel_threshold,
    devices=get_test_devices(),
)


@wp.kernel(enable_backward=False)
def _contact_feature_duplicates_kernel(counts: wp.array[int], segment: wp.array[wp.vec3]):
    projected = wp.zeros(shape=(5,), dtype=wp.vec2)
    points = _SamplePoints()
    count = int(0)
    for i in range(3):
        point = wp.vec3(float(i), float(i % 2), 0.0)
        count, added = add_contact_feature_point(projected, points, count, wp.vec2(point[0], point[1]), point, EPS)
        if added:
            points[count - 1] = point
    # Revisit both the reference and a non-reference vertex with the captured projection-rounding error.
    for i in range(2):
        point = points[i]
        count, added = add_contact_feature_point(
            projected, points, count, wp.vec2(point[0], point[1] + 1.52587890625e-5), point, EPS
        )
        if added:
            points[count - 1] = point
        counts[i] = count
    # A different 3D point with the same projection must still be merged.
    count, _ = add_contact_feature_point(projected, points, count, wp.vec2(0.0), wp.vec3(0.0, 0.0, 1.0), EPS)
    counts[2] = count
    tracker = IncrementalPlaneTracker()
    tracker = update_incremental_plane_tracker(tracker, wp.vec3(-20.0, 0.0, 0.0), 0)
    tracker = update_incremental_plane_tracker(tracker, wp.vec3(0.0, 160.0, 0.0), 1)
    tracker = update_incremental_plane_tracker(tracker, wp.vec3(-20.0, 0.0, 0.0), 2)
    segment[0] = tracker.previous_point - tracker.reference_point


def test_contact_feature_duplicates(test, device):
    """Merge repeated support vertices without losing the existing line segment."""
    counts = wp.zeros(3, dtype=int, device=device)
    segment = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(_contact_feature_duplicates_kernel, 1, outputs=[counts, segment], device=device)
    with test.subTest(feature="support identity"):
        np.testing.assert_array_equal(counts.numpy(), [3, 3, 3])
    with test.subTest(feature="line segment"):
        np.testing.assert_array_equal(segment.numpy(), [[20.0, 160.0, 0.0]])


add_function_test(
    TestBoxContactNormal, "test_contact_feature_duplicates", test_contact_feature_duplicates, devices=get_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
