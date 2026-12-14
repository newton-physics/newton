# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check signed near contacts and convex collisions with non-hull source triangles."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry.penetration import _box_triangle_depth
from newton._src.geometry.support_function import _CONVEX_HULL_VALID
from newton.tests.test_convex_contact_witness import (
    _create_witness_kernel,
    _failed_distance_query,
    _unconverged_distance_query,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires


def _contacts(
    test,
    device,
    half,
    vertices,
    indices,
    pose,
    scale,
    *,
    swap=False,
    split=False,
    margin=0.0,
    triangle=False,
    hull_box=False,
    ground=None,
    reduce=True,
):
    """Return physical witnesses and box-to-mesh normals through the public pipeline.

    With ``hull_box``, the static box is an eight-corner convex hull instead of a box primitive.
    ``ground`` is the static box's pose (identity by default). ``reduce`` selects the
    contact-reduction path or the direct one.
    """
    ground = wp.transform_identity() if ground is None else ground
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)))
    cfg = builder.ShapeConfig(margin=margin, gap=1.0e-3, density=0.0)
    mesh = newton.Mesh(vertices, np.asarray(indices, dtype=np.int32).ravel(), compute_inertia=False)
    box_index = -1
    for box in (False, True) if swap else (True, False):
        if box and hull_box:
            hull = newton.Mesh.create_box(
                *half, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
            )
            box_index = builder.add_shape_convex_hull(-1, xform=ground, mesh=hull, cfg=cfg)
        elif box:
            box_index = builder.add_shape_box(-1, xform=ground, hx=half[0], hy=half[1], hz=half[2], cfg=cfg)
        elif triangle:
            builder.add_shape_mesh(body, mesh=mesh, scale=scale, cfg=cfg)
        else:
            builder.add_shape_convex_hull(body, mesh=mesh, scale=scale, cfg=cfg)
    model = builder.finalize(device)
    threshold = 0 if split else 10**9
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", threshold):
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=reduce)
    test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    normals = contacts.rigid_contact_normal.numpy()[:count]
    points0 = contacts.rigid_contact_point0.numpy()[:count]
    points1 = contacts.rigid_contact_point1.numpy()[:count]
    box_points, mesh_points, directions = [], [], []
    for i in range(count):
        box_first = shape0[i] == box_index
        box_points.append(points0[i] if box_first else points1[i])
        local = points1[i] if box_first else points0[i]
        mesh_points.append(np.asarray(wp.transform_point(pose, wp.vec3(local))))
        directions.append(normals[i] if box_first else -normals[i])
    return np.asarray(box_points), np.asarray(mesh_points), np.asarray(directions)


@requires("scipy")
def test_refinement_signed_separation(test, device):
    """Preserve physical gaps and normal direction inside the inflated contact envelope."""
    from scipy.spatial import ConvexHull

    half = np.array([0.000514290446477979, 0.0020610823604064504, 0.0014347418727108845])
    scale = np.array([0.0003197908223699861, 0.002374501846244661, 0.002116659093001135])
    position = np.array([3.049481617882759e-06, 0.0035338771424738916, 0.0023541224223130363])
    rotation = wp.quat(0.040956851094961166, 0.37573423981666565, -0.8881269693374634, 0.2614895701408386)
    vertices = np.random.default_rng(31415).normal(size=(18, 3)).astype(np.float32)
    hull = ConvexHull(vertices)
    corners = np.array(list(product(*[(-value, value) for value in half])))
    partner = np.array([wp.quat_rotate(rotation, wp.vec3(vertex * scale)) for vertex in vertices]) + position
    planes = ConvexHull((corners[:, None] - partner[None, :]).reshape(-1, 3)).equations
    plane = planes[np.argmax(planes[:, 3])]
    expected_normal, gap = plane[:3], plane[3]
    for split, swap, shift in product(
        (False, True) if device.is_cuda else (False,), (False, True), (0.0, -gap, -2.0 * gap)
    ):
        with test.subTest(split=split, swap=swap, shift=shift):
            pose = wp.transform(wp.vec3(position + shift * expected_normal), rotation)
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                hull.simplices,
                pose,
                scale,
                swap=swap,
                split=split,
                margin=1.0e-5,
            )
            test.assertTrue(np.all(np.isfinite(normals)))
            # Check actual shape surfaces independently of the reported normal/depth.
            # Ordinary portal controls use the default 10 micrometre MPR tolerance.
            surface_tolerance = 2.0e-6 if shift == 0.0 else 1.0e-5
            np.testing.assert_allclose(np.max(np.abs(pa) - half, axis=1), 0.0, atol=surface_tolerance)
            local = np.array([wp.transform_point(wp.transform_inverse(pose), wp.vec3(point)) for point in pb])
            scaled_normals = hull.equations[:, :3] / scale
            lengths = np.linalg.norm(scaled_normals, axis=1)
            surface = (local @ scaled_normals.T + hull.equations[:, 3]) / lengths
            np.testing.assert_allclose(np.max(surface, axis=1), 0.0, atol=surface_tolerance)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1.0e-5)
            test.assertGreater(float(np.min(normals @ expected_normal)), 0.99)
            depths = np.sum((pa - pb) * normals, axis=1)
            np.testing.assert_allclose(depths, -(gap + shift), atol=1.0e-5)
            if shift == 0.0:
                test.assertTrue(np.all(depths < 0.0))
            elif shift == -2.0 * gap:
                test.assertTrue(np.all(depths > 0.0))

    # A near-touching box-hull pair can have a valid portal but an uncertified
    # GJK shortcut. Keep the portal witnesses and depth when that query fails.
    vertices = np.array(list(product((-0.5, 0.5), repeat=3)), dtype=np.float32)
    indices = ConvexHull(vertices).simplices
    pose = wp.transform(wp.vec3(1.000001, 0.0, 0.49), wp.quat_identity())
    expected_gap = float(pose.p[0]) - 1.0
    for split, swap in product((False, True) if device.is_cuda else (False,), (False, True)):
        with test.subTest(shortcut_fallback=True, split=split, swap=swap):
            pa, pb, normals = _contacts(
                test, device, np.full(3, 0.5), vertices, indices, pose, np.ones(3), split=split, swap=swap
            )
            np.testing.assert_allclose(normals, np.tile([1.0, 0.0, 0.0], (len(normals), 1)), atol=1.0e-5)
            np.testing.assert_allclose(pa[:, 0], 0.5, atol=1.0e-6)
            np.testing.assert_allclose(pb[:, 0], 0.5 + expected_gap, atol=1.0e-6)
            np.testing.assert_allclose(np.sum((pa - pb) * normals, axis=1), -expected_gap, atol=1.0e-6)


@requires("scipy")
def test_refinement_source_topology(test, device):
    """Keep correct contacts when the same support vertices have concave or incomplete triangles."""
    from scipy.spatial import ConvexHull

    vertices = np.array(
        [
            [-0.4000000059604645, -0.30000001192092896, -0.20000000298023224],
            [0.6000000238418579, -0.20000000298023224, -0.25],
            [0.15000000596046448, 0.699999988079071, -0.30000001192092896],
            [0.05000000074505806, 0.10000000149011612, 0.699999988079071],
            [0.10916666686534882, 0.07041666656732559, -0.1431249976158142],
            [0.09083333611488342, -0.03958333283662796, 0.04020833224058151],
            [0.008333333767950535, 0.12541666626930237, 0.031041666865348816],
            [0.19166666269302368, 0.14374999701976776, 0.02187499962747097],
        ],
        dtype=np.float32,
    )
    hull = ConvexHull(vertices)
    half = np.array([0.45, 0.35, 0.3])
    pose = wp.transform(
        wp.vec3([-0.5678544640541077, -0.4294249415397644, -0.5421493649482727]),
        wp.quat([-0.7031238079071045, 0.21531128883361816, 0.2050347626209259, -0.6459246873855591]),
    )
    partner = np.array([wp.transform_point(pose, wp.vec3(vertex)) for vertex in vertices])
    corners = np.array(list(product(*[(-value, value) for value in half])))
    planes = ConvexHull((corners[:, None] - partner[None, :]).reshape(-1, 3)).equations
    plane = planes[np.argmax(planes[:, 3])]
    topologies = (
        hull.simplices,
        np.array(
            [
                [2, 1, 4],
                [1, 0, 4],
                [0, 2, 4],
                [3, 1, 5],
                [1, 0, 5],
                [0, 3, 5],
                [3, 2, 6],
                [2, 0, 6],
                [0, 3, 6],
                [3, 2, 7],
                [2, 1, 7],
                [1, 3, 7],
            ]
        ),
        hull.simplices[:1],
    )
    for split, swap, index in product(
        (False, True) if device.is_cuda else (False,), (False, True), range(len(topologies))
    ):
        with test.subTest(split=split, swap=swap, topology=index):
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                topologies[index],
                pose,
                np.ones(3),
                swap=swap,
                split=split,
            )
            test.assertGreater(float(np.min(normals @ plane[:3])), 0.99)
            test.assertAlmostEqual(float(np.max(np.sum((pa - pb) * normals, axis=1))), -plane[3], delta=1.0e-5)


@requires("scipy")
def test_refinement_failed_query_separation(test, device, *, unconverged=False):
    """Leave a separated pair unresolved when every refinement distance query fails."""
    from scipy.spatial import ConvexHull

    half = np.array([0.000514290446477979, 0.0020610823604064504, 0.0014347418727108845])
    scale = np.array([0.0003197908223699861, 0.002374501846244661, 0.002116659093001135])
    vertices = [
        np.array(list(product(*[(-value, value) for value in half])), dtype=np.float32),
        (np.random.default_rng(31415).normal(size=(18, 3)).astype(np.float32) * scale).astype(np.float32),
    ]
    meshes = [
        wp.Mesh(
            points=wp.array(points, dtype=wp.vec3, device=device),
            indices=wp.array(ConvexHull(points).simplices.ravel(), dtype=int, device=device),
        )
        for points in vertices
    ]
    kernel = _create_witness_kernel(_unconverged_distance_query if unconverged else _failed_distance_query)
    hit = wp.zeros(1, dtype=int, device=device)
    points = wp.zeros(3, dtype=wp.vec3, device=device)
    depth = wp.zeros(1, dtype=float, device=device)
    for budget in (0, 1, 2, 30):
        with test.subTest(iterations=budget):
            wp.launch(
                kernel,
                dim=1,
                inputs=[
                    meshes[0].id,
                    meshes[1].id,
                    wp.quat(0.040956851094961166, 0.37573423981666565, -0.8881269693374634, 0.2614895701408386),
                    wp.vec3(3.049481617882759e-06, 0.0035338771424738916, 0.0023541224223130363),
                    budget,
                    0.0002,
                ],
                outputs=[hit, points, depth],
                device=device,
            )
            test.assertEqual(int(hit.numpy()[0]), 0)


@requires("scipy")
def test_refinement_unconverged_query_separation(test, device):
    """Reject uncertified distance witnesses for physically separated inflated shapes."""
    test_refinement_failed_query_separation(test, device, unconverged=True)


def test_refinement_triangle_box_depth(test, device):
    """Resolve a small triangle on a wide box through the nearest supporting face."""
    half = np.array([10.0, 10.0, 0.5])
    vertices = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.01, 0.0, 0.0]], dtype=np.float32)
    # At the edge, the initial portal can exit sideways by 0.1 m instead of
    # through the top by 0.02 m. Include a shallow contact as a control.
    for position, swap in product(((9.9, 0.1, 0.48), (0.3, 0.2, 0.4999)), (False, True)):
        with test.subTest(position=position, swap=swap):
            pose = wp.transform(wp.vec3(position), wp.quat_identity())
            pa, pb, normals = _contacts(
                test, device, half, vertices, [0, 1, 2], pose, np.ones(3), swap=swap, triangle=True
            )
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-5)
            depths = np.sum((pa - pb) * normals, axis=1)
            np.testing.assert_allclose(depths, half[2] - position[2], atol=1.0e-5)
            np.testing.assert_allclose(pa[:, 2], half[2], atol=1.0e-5)
            local = pb - position
            np.testing.assert_allclose(local[:, 2], 0.0, atol=1.0e-5)
            test.assertGreaterEqual(float(np.min(local[:, :2])), -1.0e-5)
            test.assertLessEqual(float(np.max(np.sum(local[:, :2], axis=1))), 0.01 + 1.0e-5)


def test_refinement_triangle_box_seam(test, device):
    """Keep seam contacts on the mesh front side with the expected normals and depth."""
    half = np.array([0.085, 0.03, 0.005])
    height, pitch = 0.002, 0.1
    vertices = np.array([[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.2, 0.2, 0.0], [-0.2, 0.2, 0.0]], dtype=np.float32)
    box_pose = wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch))
    expected_depth = half[0] * np.sin(pitch) + half[2] * np.cos(pitch) - height
    # Besides the mesh face, a triangle's seam can contact the tilted box edge.
    # Its normal is perpendicular to the diagonal and the box's rotated X edge.
    edge_normal = wp.normalize(wp.vec3(-np.sin(pitch), np.sin(pitch), -np.cos(pitch)))
    frames = (
        wp.transform_identity(),
        wp.transform(wp.vec3(0.3, -0.2, 0.4), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.4, 0.2)), 0.35)),
    )
    # Reverse shape insertion while also rotating the scene, so the front side
    # cannot accidentally be inferred from world Z or contact shape order.
    for swap, frame in enumerate(frames):
        with test.subTest(swap=bool(swap)):
            pose = wp.transform_multiply(frame, box_pose)
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                [0, 1, 2, 0, 2, 3],
                frame,
                np.ones(3),
                swap=bool(swap),
                triangle=True,
                ground=pose,
            )
            rotation = wp.transform_get_rotation(frame)
            expected_normals = np.array(
                [
                    wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, -1.0)),
                    wp.quat_rotate(rotation, edge_normal),
                ]
            )
            error = np.linalg.norm(normals[:, None, :] - expected_normals[None, :, :], axis=2)
            np.testing.assert_allclose(np.min(error, axis=1), 0.0, atol=1.0e-5)
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), expected_depth, delta=1.0e-5)
            local_mesh = np.array([wp.transform_point(wp.transform_inverse(frame), wp.vec3(point)) for point in pb])
            np.testing.assert_allclose(local_mesh[:, 2], 0.0, atol=1.0e-5)
            local_box = np.array([wp.transform_point(wp.transform_inverse(pose), wp.vec3(point)) for point in pa])
            np.testing.assert_allclose(np.max(np.abs(local_box) - half, axis=1), 0.0, atol=1.0e-5)


def test_refinement_triangle_box_tilted_rest(test, device):
    """Keep a slightly tilted mesh resting on a wide box at its true depth.

    A side triangle of the mesh dips below the box's top face. Lifting it out is the
    shallow way to separate the pair, but that direction leans a little toward the
    triangle's front side, and the next front-side exit crosses the whole box.
    """
    half = np.array([0.075, 0.125, 0.04])
    side, depth, tilt = 0.01, 0.0005, -0.02
    cube = newton.Mesh.create_box(
        side, side, side, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
    )
    vertices = np.asarray(cube.vertices, dtype=np.float32)
    for axis, swap in product(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.6, 0.8, 0.0)), (False, True)):
        with test.subTest(axis=axis, swap=swap):
            rotation = wp.quat_from_axis_angle(wp.vec3(axis), tilt)
            lowest = min(float(wp.quat_rotate(rotation, wp.vec3(vertex))[2]) for vertex in vertices)
            pose = wp.transform(wp.vec3(-0.02, 0.03, half[2] - depth - lowest), rotation)
            pa, pb, normals = _contacts(
                test, device, half, vertices, cube.indices, pose, np.ones(3), swap=swap, triangle=True
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), depth, delta=1.0e-5)
            # Every contact pushes the mesh up out of the top face, within the tilt.
            test.assertGreater(float(np.min(normals[:, 2])), np.cos(2.0 * tilt))
            np.testing.assert_allclose(pa[:, 2], half[2], atol=1.0e-5)


def test_refinement_triangle_thin_box_face(test, device):
    """Keep a thin box's contact shallow when a triangle is nearly parallel to its face.

    The triangle tilts 0.7 mrad from the box's +x face and dips 0.8 um into it. The +x axis
    leans behind the triangle, and its part in the triangle's plane runs along the box's 2 m length.
    """
    half = np.array([0.0007, 2.0, 0.1])
    vertices = np.array(
        [[0.0006992, -0.999, -0.05], [0.0006992, -0.999, 0.05], [0.0007006, -1.001, -0.05]], dtype=np.float32
    )
    for swap in (False, True):
        with test.subTest(swap=swap):
            pa, pb, normals = _contacts(
                test, device, half, vertices, [0, 1, 2], wp.transform_identity(), np.ones(3), swap=swap, triangle=True
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), 8.0e-7, delta=1.0e-6)
            np.testing.assert_allclose(normals, np.tile([1.0, 0.0, 0.0], (len(normals), 1)), atol=1.0e-3)


def test_refinement_triangle_box_tilted_face(test, device):
    """Keep a box's contact shallow when a triangle tilted 23 degrees off its face dips into it.

    The triangle's front faces away from the box, so the front-side exit crosses the box's
    28 mm thickness, but the box can slide off the 1 mm triangle along the triangle's plane.
    Lowered by 0.2 mm the triangle lies entirely inside the box and still slides out.
    """
    half = np.array([0.1, 0.4, 0.0139])
    vertices = np.array(
        [[-0.00907, 0.14372, 0.0139], [-0.00903, 0.144, 0.01401], [-0.00937, 0.14382, 0.01387]], dtype=np.float32
    )
    for lowered, swap in product((0.0, 2.0e-4), (False, True)):
        with test.subTest(lowered=lowered, swap=swap):
            pose = wp.transform(wp.vec3(0.0, 0.0, -lowered), wp.quat_identity())
            pa, pb, normals = _contacts(
                test, device, half, vertices, [0, 1, 2], pose, np.ones(3), swap=swap, triangle=True
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), 3.0e-5 + lowered, delta=1.0e-6)
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-3)


def test_refinement_triangle_inside_wide_box(test, device):
    """Keep a thin mesh pressed below a wide box's top face at its true depth.

    The mesh's upper triangles lie inside the box and face its top face, tilted
    5 degrees toward the box's center a third of a meter to the side. The center
    is then in front of their planes although the box reaches 45 mm behind them
    and 5 mm in front, and their only front-side exit crosses the box. The frame
    the mesh is authored in must not matter: turned in its own frame, the same
    plate has much looser local bounds.
    """
    half = np.array([0.55, 0.7, 0.025])
    depth, tilt = 0.0075, float(np.radians(5.0))
    frames = (
        wp.quat_identity(),
        wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.radians(45.0))),
        wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.4, -0.7)), float(np.radians(33.0))),
    )
    for (hx, hy), offset, frame, swap in product(
        ((0.006, 0.006), (0.006, 0.055)), ((-0.12, 0.31), (0.3, -0.45)), frames, (False, True)
    ):
        with test.subTest(plate=(hx, hy), offset=offset, frame=tuple(frame), swap=swap):
            plate = newton.Mesh.create_box(
                hx, hy, 0.001, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
            )
            # Lean the plate's upper face toward the box's center.
            toward = -np.array(offset) / np.linalg.norm(offset)
            rotation = wp.quat_from_axis_angle(wp.vec3(float(-toward[1]), float(toward[0]), 0.0), tilt)
            lowest = min(float(wp.quat_rotate(rotation, wp.vec3(vertex))[2]) for vertex in plate.vertices)
            # The same plate in the world, with its vertices turned in the mesh's frame.
            vertices = np.array([wp.quat_rotate(frame, wp.vec3(vertex)) for vertex in plate.vertices], dtype=np.float32)
            pose = wp.transform(
                wp.vec3(offset[0], offset[1], half[2] - depth - lowest), rotation * wp.quat_inverse(frame)
            )
            pa, pb, normals = _contacts(
                test, device, half, vertices, plate.indices, pose, np.ones(3), swap=swap, triangle=True
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), depth, delta=1.0e-5)
            # Every contact pushes the mesh up out of the top face.
            test.assertGreater(float(np.min(normals[:, 2])), np.cos(2.0 * tilt))
            np.testing.assert_allclose(pa[:, 2], half[2], atol=1.0e-5)


def test_refinement_triangle_inside_box_keeps_contact(test, device):
    """Keep a contact for a closed mesh whose only candidate triangle looks out of the box.

    A sliver tetrahedron has its near face inside a wide box, 5.5 to 6.5 mm below
    the top face, and its apex just above that face, on the line from the box's
    center through the near face. Seen from the center, the near face hides the
    three others, so it is the only triangle the midphase keeps, and as a
    one-sided triangle it leaves the box only through the bottom. The mesh leaves
    through the top face, and the pair must keep a contact that pushes it there.
    """
    half = np.array([0.55, 0.7, 0.025])
    tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.radians(5.0)))
    near = np.array(
        [
            wp.quat_rotate(tilt, wp.vec3(*corner))
            for corner in ((-0.006, -0.006, 0.0), (0.006, -0.006, 0.0), (0.0, 0.006, 0.0))
        ]
    ) + np.array([-0.33, 0.0, 0.019])
    vertices = np.vstack([near, 1.35 * near.mean(axis=0)]).astype(np.float32)
    test.assertGreater(float(vertices[3, 2]), half[2])
    indices = [0, 1, 2, 1, 0, 3, 2, 1, 3, 0, 2, 3]
    # The two triangle contact kernels, with and without contact reduction, each reverse the triangle.
    for swap, reduce in product((False, True), (True, False)):
        with test.subTest(swap=swap, reduce=reduce):
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                indices,
                wp.transform_identity(),
                np.ones(3),
                swap=swap,
                triangle=True,
                reduce=reduce,
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), half[2] - float(np.min(vertices[:3, 2])), delta=1.0e-5)
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-3)


def test_refinement_thin_box_on_ground_patch(test, device):
    """Keep pushing a thin box up out of a small open ground patch under its low end.

    The box is tilted 0.1 rad and its low end has sunk through the patch by more
    than its thickness, so the patch's triangles look at the box's upper face and
    the whole patch could leave through that face with less travel than it takes
    to push the box back up. The box came from the front of the patch all the
    same, and every contact must send it back: the patch reaches past the box's
    sides, or lies behind the box's center, or both.
    """
    half = np.array([0.085, 0.03, 0.005])
    height, pitch = 0.002, 0.1
    box_pose = wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch))
    lowest = half[0] * np.sin(pitch) + half[2] * np.cos(pitch) - height
    # Patch bounds, and the least depth of the deepest contact: the box's lowest
    # corner where the patch reaches under it, 0.5 mm less where it ends 5 mm short.
    for (x0, x1, y, deepest), swap in product(
        (
            (-0.03, 0.1, 0.04, lowest - 2.0e-5),  # past the box's sides and behind its center
            (0.02, 0.1, 0.04, lowest - 2.0e-5),  # past the box's sides, not behind its center
            (-0.03, 0.08, 0.025, lowest - 6.0e-4),  # within the box's sides, behind its center
        ),
        (False, True),
    ):
        with test.subTest(patch=(x0, x1, y), swap=swap):
            vertices = np.array([[x0, -y, 0.0], [x1, -y, 0.0], [x1, y, 0.0], [x0, y, 0.0]], dtype=np.float32)
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                [0, 1, 2, 0, 2, 3],
                wp.transform_identity(),
                np.ones(3),
                swap=swap,
                triangle=True,
                ground=box_pose,
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertGreater(float(np.max(depths)), deepest)
            test.assertLess(float(np.max(depths)), lowest + 2.0e-5)
            # Every contact pushes the box up: its normal points from the box down to the patch.
            test.assertLess(float(np.max(normals[:, 2])), -0.9)


def test_refinement_triangle_inside_box_far_from_origin(test, device):
    """Keep a triangle resting inside a box when both are a kilometer from the origin.

    The triangle's depth is measured from world coordinates, which round by 0.1 mm
    at 1024 m, and the reach of its mesh into the box from the mesh's local frame.
    The two differ by more than they do at the origin, where the triangle keeps
    its front-side contact.
    """
    half = np.array([1.0, 1.0, 0.1])
    vertices = np.array([[0.99, -0.2, 0.07999], [-0.99, 0.0, 0.07999], [0.99, 0.2, 0.07999]], dtype=np.float32)
    for height, swap in product((0.0, 1024.0), (False, True)):
        with test.subTest(height=height, swap=swap):
            pose = wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity())
            pa, pb, normals = _contacts(
                test, device, half, vertices, [0, 1, 2], pose, np.ones(3), swap=swap, triangle=True, ground=pose
            )
            spacing = float(np.spacing(np.float32(height + 1.0)))
            depths = np.sum((pa - pb) * normals, axis=1)
            np.testing.assert_allclose(depths, half[2] - 0.07999, atol=1.0e-5 + 4.0 * spacing)
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-3)


@wp.kernel(enable_backward=False)
def _mesh_triangle_box_depth_kernel(
    half: wp.vec3, first: wp.vec3, second: wp.vec3, third: wp.vec3, result: wp.array[wp.vec4]
):
    depth, direction = _box_triangle_depth(half, first, second, third, True)
    result[0] = wp.vec4(direction[0], direction[1], direction[2], depth)


def test_refinement_zero_area_triangle_box_depth(test, device):
    """Resolve a mesh triangle without area at a box face through that face, in any vertex order.

    The triangle was captured in the frame of a wide box from a mesh with duplicated
    vertices: a segment 0.02 to 0.24 mm below the top face. With fused multiply-adds
    the cross product of its two equal edges is not zero but rounding noise along +z
    alone, which made the segment a triangle facing the top face exactly, and its only
    front-side exit crossed the box.
    """
    half = wp.vec3(0.55, 0.7, 0.025)
    low = wp.vec3(-0.126405776, 0.311390579, 0.0247639418)
    high = wp.vec3(-0.126712084, 0.31161353, 0.0249829292)
    # A needle 0.1 um wide across the top face: its angle is almost zero at one
    # vertex and a right angle at another, so every vertex has to come first once.
    tip = wp.vec3(0.30, 0.0, 0.019)
    base = wp.vec3(0.37, 0.0, 0.026)
    side = wp.vec3(0.37, 1.0e-7, 0.026)
    result = wp.zeros(1, dtype=wp.vec4, device=device)
    for lowest, triangle in (
        (low, (high, low, low)),
        (low, (low, high, low)),
        (low, (high, high, low)),
        (tip, (tip, base, side)),
        (tip, (base, side, tip)),
        (tip, (side, tip, base)),
    ):
        with test.subTest(triangle=triangle):
            wp.launch(_mesh_triangle_box_depth_kernel, dim=1, inputs=[half, *triangle], outputs=[result], device=device)
            direction_depth = result.numpy()[0]
            np.testing.assert_allclose(direction_depth[:3], [0.0, 0.0, 1.0], atol=1.0e-6)
            test.assertAlmostEqual(float(direction_depth[3]), half[2] - lowest[2], delta=1.0e-6)


def test_refinement_zero_area_triangle_contact(test, device):
    """Keep the contact of a mesh triangle without area, in any vertex order.

    The same captured segment through the public pipeline. With fused
    multiply-adds, the midphase's winding test saw a rounding-noise normal that
    pointed away from the box's center in one of the three orders and culled the
    segment before the narrow phase could treat it as two-sided. The midphase
    reads unscaled vertices, so a triangle that the mesh's scale flattens must be
    classified with that scale.
    """
    half = np.array([0.55, 0.7, 0.025])
    vertices = np.array(
        [[-0.126712084, 0.31161353, 0.0249829292], [-0.126405776, 0.311390579, 0.0247639418]], dtype=np.float32
    )
    for order, swap, reduce in product(((0, 1, 1), (1, 1, 0), (1, 0, 1)), (False, True), (True, False)):
        with test.subTest(order=order, swap=swap, reduce=reduce):
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                order,
                wp.transform_identity(),
                np.ones(3),
                swap=swap,
                triangle=True,
                reduce=reduce,
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), half[2] - float(vertices[1, 2]), delta=1.0e-6)
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-3)
    # A triangle that only the mesh's scale flattens to a needle across the top face
    # is the same triangle as one authored flat, and must get the same contact.
    needle = np.array([[0.30, 0.0, 0.019], [0.37, 1.0, 0.026], [0.37, 0.0, 0.026]], dtype=np.float32)
    flatten = np.array([1.0, 1.0e-7, 1.0])
    for (points, scale), order, swap in product(
        ((needle, flatten), ((needle * flatten).astype(np.float32), np.ones(3))),
        ((0, 1, 2), (1, 2, 0), (2, 0, 1)),
        (False, True),
    ):
        with test.subTest(scale=tuple(float(s) for s in scale), order=order, swap=swap):
            pa, pb, normals = _contacts(
                test, device, half, points, order, wp.transform_identity(), scale, swap=swap, triangle=True
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), half[2] - float(needle[0, 2]), delta=1.0e-6)
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-3)
    # Scaled vertex by vertex, as the narrow phase scales it, this triangle has no
    # area: its two y coordinates, one float32 step apart at 1000, both become 5.
    # Scaling its edges instead, or fusing the scaling into the subtraction of the
    # vertices, leaves it an area and a winding to cull it by.
    far = np.array([[0.0, 1000.0, 1.376], [0.02, 1000.0, 1.376], [0.02, 1000.0000610351562, 1.376]], dtype=np.float32)
    squash = np.array([1.0, 0.005, 1.0])
    box_pose = wp.transform(wp.vec3(0.01, 5.0, 1.36), wp.quat_identity())
    small = np.array([0.5, 0.5, 0.025])
    for order, swap in product(((0, 1, 2), (1, 2, 0), (2, 0, 1)), (False, True)):
        with test.subTest(squashed=order, swap=swap):
            pa, pb, normals = _contacts(
                test,
                device,
                small,
                far,
                order,
                wp.transform_identity(),
                squash,
                swap=swap,
                triangle=True,
                ground=box_pose,
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), 1.36 + small[2] - 1.376, delta=2.0e-6)
            np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(normals), 1)), atol=1.0e-3)


def test_refinement_triangle_above_wide_ground(test, device):
    """Report the true gap for a small triangle hovering above a wide ground.

    The witness points sum support coordinates hundreds of meters long, so a
    normal rebuilt from them tilted by a few degrees for a millimeter gap. The
    manifold then measured depth along that normal to a far ground corner and
    reported contacts meters deep, launching objects resting on the ground.
    The split GJK/MPR kernels take only generic convex pairs, so they see the
    triangle as a flat convex hull.
    """
    # Mesh triangles captured from assets resting on a wide ground, relative to its top face [m].
    cases = {
        "toaster": (
            [
                [-0.116287656, 0.057376586, 0.000993134],
                [-0.116287656, 0.058698855, 0.000993129],
                [-0.115889244, 0.058659613, 0.000993134],
            ],
            np.array([500.0, 500.0, 5.0]),
        ),
        "hammer": (
            [
                [-1.2480534e-02, 2.1553008e-01, 1.3521127e-04],
                [-6.1373673e-03, 2.0449370e-01, 1.2469478e-04],
                [-1.2529907e-02, 2.0449370e-01, 1.2479909e-04],
            ],
            np.array([50.0, 50.0, 1.0]),
        ),
    }
    level = wp.transform_identity()
    tilted = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.4, 0.0)), 0.35))
    # (mesh triangle, split kernels, hull_box, swap, ground): the mesh path sweeps both
    # ground shapes and insertion orders; the flat-hull paths and the tilted ground run once.
    variants = [(True, False, hull_box, swap, level) for hull_box, swap in product((False, True), (False, True))]
    variants += [(False, split, False, False, level) for split in ((False, True) if device.is_cuda else (False,))]
    variants.append((True, False, True, True, tilted))
    for (name, (points, half)), (mesh, split, hull_box, swap, ground) in product(cases.items(), variants):
        with test.subTest(triangle=name, mesh=mesh, split=split, hull_box=hull_box, swap=swap, tilted=ground != level):
            vertices = np.array(points, dtype=np.float32)
            pose = wp.transform_multiply(ground, wp.transform(wp.vec3(0.0, 0.0, half[2]), wp.quat_identity()))
            pa, pb, normals = _contacts(
                test,
                device,
                half,
                vertices,
                [0, 1, 2],
                pose,
                np.ones(3),
                swap=swap,
                split=split,
                triangle=mesh,
                hull_box=hull_box,
                ground=ground,
            )
            up = np.array(wp.quat_rotate(ground.q, wp.vec3(0.0, 0.0, 1.0)))
            np.testing.assert_allclose(normals, np.tile(up, (len(normals), 1)), atol=1.0e-4)
            # Witness sums round at the ground's float32 spacing; on a tilted ground
            # part of that rounding lies along the normal.
            slack = 1.0e-5 + 2.0 * float(np.spacing(np.float32(np.max(half))))
            gaps = np.sum((pb - pa) * normals, axis=1)
            test.assertGreaterEqual(float(np.min(gaps)), float(np.min(vertices[:, 2])) - slack)
            test.assertLessEqual(float(np.max(gaps)), float(np.max(vertices[:, 2])) + slack)


def test_refinement_resting_box_stack(test, device):
    """Report face contacts for centered, nearly aligned resting cubes.

    Centered support ties make MPR's region tests evaluate to float32 noise and
    accept a sliver portal that misses the origin ray, which used to report a
    single tilted contact 0.155 m deep.
    """
    lower = wp.transform(
        wp.vec3(-1.2568341e-03, -4.8650557e-04, 1.2503407e00),
        wp.quat(1.9415199e-04, -4.9863686e-04, 2.3975765e-05, 9.9999988e-01),
    )
    upper = wp.transform(
        wp.vec3(-1.7543929e-03, -6.8072625e-04, 1.7503396e00),
        wp.quat(1.9580426e-04, -4.9785688e-04, 2.5186999e-05, 9.9999988e-01),
    )
    for split, swap in product((False, True) if device.is_cuda else (False,), (False, True)):
        with test.subTest(split=split, swap=swap):
            builder = newton.ModelBuilder()
            for pose in (upper, lower) if swap else (lower, upper):
                body = builder.add_body(xform=pose)
                builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25)
            model = builder.finalize(device)
            threshold = 0 if split else 10**9
            with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", threshold):
                pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreaterEqual(count, 4)
            body_q = state.body_q.numpy()
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            shape1 = contacts.rigid_contact_shape1.numpy()[:count]
            points0 = contacts.rigid_contact_point0.numpy()[:count]
            points1 = contacts.rigid_contact_point1.numpy()[:count]
            normals = contacts.rigid_contact_normal.numpy()[:count]
            for i in range(count):
                pa = np.asarray(wp.transform_point(wp.transform(*body_q[shape0[i]]), wp.vec3(points0[i])))
                pb = np.asarray(wp.transform_point(wp.transform(*body_q[shape1[i]]), wp.vec3(points1[i])))
                # Normals point from shape 0 to shape 1, so the lower cube decides the sign.
                up = 1.0 if body_q[shape0[i]][2] < body_q[shape1[i]][2] else -1.0
                test.assertGreater(float(normals[i][2] * up), 0.99)
                test.assertAlmostEqual(float(np.dot(pb - pa, normals[i])), 0.0, delta=1.0e-4)


def _sphere_points(count, seed):
    """Return ``count`` distinct points on a unit sphere, all of them hull vertices."""
    points = np.random.default_rng(seed).normal(size=(count, 3))
    return (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)


@requires("scipy")
def test_refinement_box_hull_depth(test, device):
    """Match box-hull depths to a brute-force Minkowski-difference minimum.

    Covers the serial and the block-cooperative Gauss-map certificates, hulls
    with and without support acceleration, and non-uniform and mirroring
    scales, which reverse the stored face orientation.
    """
    from scipy.spatial import ConvexHull

    half = np.array([0.5, 0.4, 0.3])
    corners = np.array(list(product(*[(-value, value) for value in half])))
    scales = (np.array([0.4, 0.4, 0.4]), np.array([0.5, 0.3, 0.2]), np.array([-0.4, 0.3, 0.25]))
    rng = np.random.default_rng(4792)
    poses = []
    for _ in range(6):
        rotation = rng.normal(size=4)
        rotation /= np.linalg.norm(rotation)
        poses.append(wp.transform(wp.vec3(rng.uniform(-0.45, 0.45, size=3)), wp.quat(*rotation)))
    # Hulls below the acceleration vertex threshold use the exhaustive support
    # scan; larger ones get support lookup tables and hill-climbing walks.
    for vertex_count, split, swap in product((24, 300), (False, True) if device.is_cuda else (False,), (False, True)):
        with test.subTest(vertices=vertex_count, split=split, swap=swap):
            vertices = _sphere_points(vertex_count, vertex_count)
            mesh = newton.Mesh(vertices, ConvexHull(vertices).simplices.astype(np.int32).ravel(), compute_inertia=False)
            builder = newton.ModelBuilder()
            cfg = builder.ShapeConfig(margin=0.0, gap=1.0e-3, density=0.0)
            cases = []
            for case, (scale, pose) in enumerate(product(scales, poses)):
                # Space the cases apart so only each box and its hull touch.
                offset = np.array([4.0 * case, 0.0, 0.0])
                world = wp.transform(wp.vec3(np.asarray(pose.p) + offset), pose.q)
                body = builder.add_body(xform=world, mass=1.0, inertia=wp.mat33(np.eye(3)))
                box_xform = wp.transform(wp.vec3(offset), wp.quat_identity())
                shapes = {}
                for box in (False, True) if swap else (True, False):
                    if box:
                        shapes["box"] = builder.add_shape_box(
                            -1, xform=box_xform, hx=half[0], hy=half[1], hz=half[2], cfg=cfg
                        )
                    else:
                        shapes["hull"] = builder.add_shape_convex_hull(body, mesh=mesh, scale=scale, cfg=cfg)
                partner = np.array([wp.transform_point(pose, wp.vec3(vertex * scale)) for vertex in vertices])
                minkowski = ConvexHull((corners[:, None] - partner[None, :]).reshape(-1, 3))
                points = minkowski.points[minkowski.vertices]
                depth = -float(np.max(minkowski.equations[:, 3]))
                if depth > 1.0e-3:
                    cases.append((shapes["box"], shapes["hull"], body, offset, points, depth))
            test.assertGreater(len(cases), 10)
            model = builder.finalize(device)
            # Every hull must carry verified topology so the exact scan can run.
            support = model._shape_support_data.numpy()
            for _box, hull, *_rest in cases:
                test.assertNotEqual(int(support[hull][3]) & int(_CONVEX_HULL_VALID), 0)
            threshold = 0 if split else 10**9
            with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", threshold):
                pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
            test.assertEqual(pipeline.narrow_phase.split_gjk_mpr, split)
            test.assertEqual(pipeline.narrow_phase.convex_support_acceleration, vertex_count >= 256)
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            shape1 = contacts.rigid_contact_shape1.numpy()[:count]
            points0 = contacts.rigid_contact_point0.numpy()[:count]
            points1 = contacts.rigid_contact_point1.numpy()[:count]
            normals = contacts.rigid_contact_normal.numpy()[:count]
            body_q = state.body_q.numpy()
            for box, hull, body, offset, minkowski_points, depth in cases:
                pair = np.flatnonzero(((shape0 == box) & (shape1 == hull)) | ((shape0 == hull) & (shape1 == box)))
                test.assertGreater(len(pair), 0)
                pose = wp.transform(*body_q[body])
                depths = []
                for i in pair:
                    box_first = shape0[i] == box
                    box_point = (points0[i] if box_first else points1[i]) - offset
                    local = points1[i] if box_first else points0[i]
                    hull_point = np.asarray(wp.transform_point(pose, wp.vec3(local))) - offset
                    normal = normals[i] if box_first else -normals[i]
                    depths.append(float(np.dot(box_point - hull_point, normal)))
                    # The reported normal must attain the minimum too, which
                    # tolerates ties between equally shallow axes.
                    test.assertAlmostEqual(float(np.max(minkowski_points @ normal)), depth, delta=1.0e-4)
                test.assertAlmostEqual(max(depths), depth, delta=1.0e-4)


class TestConvexRefinementRegressions(unittest.TestCase):
    pass


for function in (
    test_refinement_signed_separation,
    test_refinement_source_topology,
    test_refinement_failed_query_separation,
    test_refinement_unconverged_query_separation,
    test_refinement_triangle_box_depth,
    test_refinement_triangle_box_seam,
    test_refinement_triangle_box_tilted_rest,
    test_refinement_triangle_thin_box_face,
    test_refinement_triangle_box_tilted_face,
    test_refinement_triangle_inside_wide_box,
    test_refinement_triangle_inside_box_keeps_contact,
    test_refinement_thin_box_on_ground_patch,
    test_refinement_triangle_inside_box_far_from_origin,
    test_refinement_zero_area_triangle_box_depth,
    test_refinement_zero_area_triangle_contact,
    test_refinement_triangle_above_wide_ground,
    test_refinement_resting_box_stack,
    test_refinement_box_hull_depth,
):
    add_function_test(TestConvexRefinementRegressions, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
