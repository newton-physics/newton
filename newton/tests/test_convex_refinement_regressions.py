# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check signed near contacts and convex collisions with non-hull source triangles."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry.support_function import _CONVEX_HULL_VALID, GenericShapeData, triangle_seam_normal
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
    gap=1.0e-3,
    triangle=False,
    hull_box=False,
    ground=None,
):
    """Return physical witnesses and box-to-mesh normals through the public pipeline.

    With ``hull_box``, the static box is an eight-corner convex hull instead of a box primitive.
    ``ground`` is the static box's pose (identity by default).
    """
    ground = wp.transform_identity() if ground is None else ground
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=pose, mass=1.0, inertia=wp.mat33(np.eye(3)))
    cfg = builder.ShapeConfig(margin=margin, gap=gap, density=0.0)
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
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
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
    shape_gap, margin = 1.0e-3, 1.0e-5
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
                margin=margin,
                gap=shape_gap,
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
            # A tilted hull can contribute neighboring vertices within the contact gap.
            # The Minkowski reference gives the depth of its closest witness.
            np.testing.assert_allclose(pa - pb, depths[:, None] * normals, atol=surface_tolerance)
            test.assertGreaterEqual(float(np.min(depths)), -2.0 * (shape_gap + margin) - surface_tolerance)
            np.testing.assert_allclose(np.max(depths), -(gap + shift), atol=1.0e-5)
            if shift == 0.0:
                test.assertTrue(np.all(depths < 0.0))
            elif shift == -2.0 * gap:
                test.assertGreater(float(np.max(depths)), 0.0)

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
            expected_normals = np.array([wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, -1.0))])
            error = np.linalg.norm(normals[:, None, :] - expected_normals[None, :, :], axis=2)
            np.testing.assert_allclose(np.min(error, axis=1), 0.0, atol=1.0e-5)
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), expected_depth, delta=1.0e-5)
            local_mesh = np.array([wp.transform_point(wp.transform_inverse(frame), wp.vec3(point)) for point in pb])
            np.testing.assert_allclose(local_mesh[:, 2], 0.0, atol=1.0e-5)
            local_box = np.array([wp.transform_point(wp.transform_inverse(pose), wp.vec3(point)) for point in pa])
            np.testing.assert_allclose(np.max(np.abs(local_box) - half, axis=1), 0.0, atol=1.0e-5)

    # A tilt baked into float32 vertices must keep the same internal seams.
    rotation = wp.quat_rpy(0.0, 0.2, 0.0)
    grid = [wp.quat_rotate(rotation, wp.vec3(i * 0.1, j * 0.1, 0.0)) for i in range(7) for j in range(7)]
    faces = [[i, i + 7, i + 8, i, i + 8, i + 1] for i in range(42) if i % 7 < 6]
    _, _, normals = _contacts(
        test,
        device,
        np.full(3, 0.05),
        np.asarray(grid),
        faces,
        wp.transform_identity(),
        np.ones(3),
        triangle=True,
        ground=wp.transform(wp.quat_rotate(rotation, wp.vec3(0.5, 0.25, 0.049)), rotation),
    )
    np.testing.assert_allclose(normals @ np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, -1.0))), 1.0, atol=1e-5)

    # A single triangle's diagonal is a real boundary, not an internal seam.
    # A nearby box at the plane's height must still see its lateral normal.
    for indices in ([0, 1, 2], [0, 1, 2, 0, 2, 3]):
        for mirrored in (False, True):
            with test.subTest(boundary=len(indices) == 3, mirrored=mirrored):
                scale = np.array([-1.0 if mirrored else 1.0, 1.0, 1.0])
                center = np.array([-0.1005, 0.0, 0.0 if len(indices) == 3 else 0.04998])
                center *= scale
                _, _, normals = _contacts(
                    test,
                    device,
                    np.full(3, 0.05),
                    vertices,
                    indices,
                    wp.transform_identity(),
                    scale,
                    triangle=True,
                    ground=wp.transform(wp.vec3(center), wp.quat_identity()),
                )
                if len(indices) == 3:
                    test.assertGreater(float(np.max(np.linalg.norm(normals[:, :2], axis=1))), 0.9)
                else:
                    np.testing.assert_allclose(normals[:, :2], 0.0, atol=2.0e-5)

    # Joining a sloped neighbor creates a physical crease, not a smooth seam.
    creased = vertices.copy()
    creased[3, 2] = -0.2
    _, _, normals = _contacts(
        test,
        device,
        np.full(3, 0.05),
        creased,
        [0, 1, 2, 0, 2, 3],
        wp.transform_identity(),
        np.ones(3),
        triangle=True,
        ground=wp.transform(wp.vec3(-0.1005, 0.0, 0.0), wp.quat_identity()),
    )
    test.assertGreater(float(np.max(np.linalg.norm(normals[:, :2], axis=1))), 0.1)


def test_refinement_sphere_on_scaled_mesh_crease(test, device):
    """Keep sphere contacts on creases amplified by nonuniform mesh scale."""
    mesh = newton.Mesh(
        [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, -1.0e-7), (0.0, -1.0, -1.0e-7)],
        [0, 1, 2, 1, 0, 3],
        compute_inertia=False,
    )
    builder = newton.ModelBuilder()
    pairs = []
    for i, scale in enumerate(((1.0, 1.0, 1.0), (1.0, 1.0, 1.0e7), (-1.0, 1.0, 1.0e7))):
        x = 3.0 * i
        mesh_shape = builder.add_shape_mesh(-1, xform=wp.transform((x, 0.0, 0.0)), mesh=mesh, scale=scale)
        body = builder.add_body(xform=wp.transform((x, 0.0, 0.112)))
        sphere = builder.add_shape_sphere(body, radius=0.12)
        pairs.append((mesh_shape, sphere))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    for mesh_shape, sphere in pairs:
        with test.subTest(mesh_shape=mesh_shape):
            test.assertTrue(
                np.any(((shape0 == mesh_shape) & (shape1 == sphere)) | ((shape1 == mesh_shape) & (shape0 == sphere)))
            )

    # Changing scale and local bounds after finalize must give the same
    # contact as the second instance, which started at that scale.
    original, scaled = pairs[0][0], pairs[1][0]
    for array in (
        model.shape_scale,
        model.shape_collision_radius,
        model.shape_collision_aabb_lower,
        model.shape_collision_aabb_upper,
    ):
        data = array.numpy().copy()
        data[original] = data[scaled]
        array.assign(data)
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertIn(
        original,
        np.concatenate((contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count])),
    )


def _bottle_heel_hull():
    """Return the beveled bottle-heel hull of the bottling-plant products."""
    angles = np.arange(21) * (2.0 * np.pi / 21)
    vertices = np.array(
        [
            (radius * np.cos(angle), radius * np.sin(angle), z)
            for radius, z in ((0.025605, 0.0), (0.028303897, 0.0015), (0.030505, 0.016))
            for angle in angles
        ],
        dtype=np.float32,
    )
    return newton.Mesh(vertices, [0, 1, 2], compute_inertia=False).compute_convex_hull()


@requires("scipy")
def test_refinement_triangle_hull_seam_support(test, device):
    """Retain near-face support for a beveled hull crossing a flat mesh seam."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=0.0, gap=0.002)
    # Retain the factory-scale coordinates: world-transform roundoff contributes
    # to the nearly vertical portal normal at the seam.
    belt = newton.Mesh(
        np.array(
            [
                [1.2278625, 0.04005, 0.005],
                [1.2278625, -0.04005, 0.005],
                [2.0464375, -0.04005, 0.005],
                [2.0464375, 0.04005, 0.005],
            ],
            dtype=np.float32,
        ),
        [0, 1, 2, 0, 2, 3],
        compute_inertia=False,
    )
    builder.add_shape_mesh(
        -1,
        mesh=belt,
        cfg=cfg,
        xform=wp.transform(wp.vec3(54.5125, 28.616438, 0.945), wp.quat(0, 0, -0.70710677, 0.70710677)),
    )
    hull = _bottle_heel_hull()
    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(54.5123558, 26.8382854, 0.949995875),
            wp.quat(-0.0002334115, 0.0003483940, 0.991417944, 0.130729795),
        ),
        mass=1.0,
        inertia=wp.mat33(np.eye(3)),
    )
    builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    contacts, state = pipeline.contacts(), model.state()
    poses = state.body_q.numpy()
    for offset in (-0.003, 0.0, 0.003):
        with test.subTest(offset=offset):
            poses[body, 1] = 26.8382854 + offset
            state.body_q.assign(poses)
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0, "flat seam removed the hull's support")
            normals = contacts.rigid_contact_normal.numpy()[:count]
            test.assertTrue(np.all(normals[:, 2] > 0.9999))


@requires("scipy")
def test_refinement_triangle_hull_tilted_seam_support(test, device):
    """Support a tilted hull whose witnesses lie on coplanar seams of every triangle.

    Each triangle under the heel reports its witness on a shared internal edge,
    with a normal a few milliradians off vertical. Rejecting those seam normals
    removed all of the heel's contacts and let a pasteuriser bottle sink 16 mm.
    """
    builder = newton.ModelBuilder()
    # Two deck strips, triangulated like the factory's process decks.
    deck = newton.Mesh(
        np.array(
            [[x, y, 0.95] for x in (4.4, 4.5, 4.6) for y in (37.23, 39.57)],
            dtype=np.float32,
        ),
        [0, 2, 1, 1, 2, 3, 2, 4, 3, 3, 4, 5],
        compute_inertia=False,
    )
    builder.add_shape_mesh(-1, mesh=deck, cfg=builder.ShapeConfig(density=0.0, gap=0.001))
    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(4.4745235, 38.8095512, 0.9500155),
            wp.quat(4.538547e-05, 6.589243e-04, -8.697915e-05, 0.99999982),
        ),
        mass=1.0,
        inertia=wp.mat33(np.eye(3)),
    )
    builder.add_shape_convex_hull(body, mesh=_bottle_heel_hull(), cfg=builder.ShapeConfig(density=0.0, gap=0.002))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0, "coplanar seams removed the heel's support")
    normals = contacts.rigid_contact_normal.numpy()[:count]
    test.assertTrue(np.all(np.abs(normals[:, 2]) > 0.9999))


@requires("scipy")
def test_refinement_triangle_hull_chamfer_seam(test, device):
    """Keep a heel straddling two chamfered belts on their top faces.

    The heel's witness on a chamfer strip's internal diagonal lies at the
    strip's crease with the top face. The chamfer plane does not continue
    past that crease, so the contact must not take the chamfer's normal.
    """
    builder = newton.ModelBuilder()
    profile = [(-0.0413, -0.005), (-0.0413, 0.0038), (-0.04, 0.005), (0.04, 0.005), (0.0413, 0.0038), (0.0413, -0.005)]
    bar = newton.Mesh(
        np.array([(x, y, z) for x in (0.0, 0.748) for y, z in profile], dtype=np.float32),
        [0, 1, 2],
        compute_inertia=False,
    ).compute_convex_hull()
    for y in (38.3575, 38.4425):
        builder.add_shape_mesh(
            -1,
            mesh=bar,
            xform=wp.transform(wp.vec3(43.4605, y, 0.945), wp.quat_identity()),
            cfg=builder.ShapeConfig(density=0.0, gap=0.002),
        )
    body = builder.add_body(
        xform=wp.transform(wp.vec3(43.80, 38.4, 0.94999), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.eye(3)),
    )
    builder.add_shape_convex_hull(body, mesh=_bottle_heel_hull(), cfg=builder.ShapeConfig(density=0.0, gap=0.002))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    contacts, state = pipeline.contacts(), model.state()
    poses = state.body_q.numpy()
    for offset in (-0.012, -0.004, 0.0, 0.004, 0.012):
        with test.subTest(offset=offset):
            poses[body, 1] = 38.4 + offset
            state.body_q.assign(poses)
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0, "belt tops lost the heel's support")
            normals = contacts.rigid_contact_normal.numpy()[:count]
            test.assertTrue(np.all(np.abs(normals[:, 2]) > 0.9999), f"chamfer normals {normals.round(3).tolist()}")


@requires("scipy")
def test_refinement_triangle_hull_rim_on_seam(test, device):
    """Keep the face normal where a heel's rim just crosses a coplanar seam.

    The triangle past the seam overlaps the rim by a 0.1 mm sliver. The witness
    of its leaning normal lies inside that sliver, beyond the on-edge tolerance,
    so the lean along the belt survived and pushed the heel back.
    """
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=0.0, gap=0.001)
    # Two flat belt sections meeting at x = 0, across the heel's travel.
    top = newton.Mesh(
        np.array([(x, y, 0.005) for x in (-0.748, 0.0, 0.748) for y in (-0.04005, 0.04005)], dtype=np.float32),
        [1, 2, 3, 1, 0, 2, 3, 2, 4, 3, 4, 5],
        compute_inertia=False,
    )
    origin = wp.vec3(43.4605, 38.3575, 0.945)
    builder.add_shape_mesh(-1, mesh=top, cfg=cfg, xform=wp.transform(origin, wp.quat_identity()))
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    builder.add_shape_convex_hull(body, mesh=_bottle_heel_hull(), cfg=cfg)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    contacts, state = pipeline.contacts(), model.state()
    poses = state.body_q.numpy()
    for dx, yaw in ((-0.0255, 0.1), (-0.0255, 0.2), (0.0255, 0.0)):
        with test.subTest(dx=dx, yaw=yaw):
            q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
            poses[body] = (origin[0] + dx, origin[1], origin[2] + 0.005 - 1.0e-5, *q)
            state.body_q.assign(poses)
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            normals = contacts.rigid_contact_normal.numpy()[:count]
            test.assertGreater(float(np.min(normals[:, 2])), 0.9999, normals)


@wp.kernel(enable_backward=False)
def _sliver_seam_normal_kernel(on_seam: wp.array[int], face: wp.array[wp.vec3]):
    geom = GenericShapeData()
    geom.scale = wp.vec3(10.0, 0.0, 0.0)
    geom.auxiliary = wp.vec3(10.0, 0.001, 0.0)
    geom.smooth_edges = 1
    seam, normal = triangle_seam_normal(
        geom, wp.vec3(5.0, 0.0, 0.0), wp.normalize(wp.vec3(0.0, -1.0, 1.0)), wp.vec3(5.0, 0.0, 1.0)
    )
    on_seam[0] = int(seam)
    face[0] = normal


def test_refinement_triangle_sliver_seam_normal(test, device):
    """Resolve the seam of a sliver triangle whose float32 Gram determinant cancels to zero."""
    on_seam = wp.zeros(1, dtype=int, device=device)
    face = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(_sliver_seam_normal_kernel, dim=1, outputs=[on_seam, face], device=device)
    test.assertEqual(int(on_seam.numpy()[0]), 1)
    np.testing.assert_allclose(face.numpy()[0], [0.0, 0.0, 1.0], atol=1.0e-6)


def test_refinement_triangle_capsule_sunk_across_seam(test, device):
    """Push a capsule sunk through a flat two-triangle mesh out along the face.

    The capsule stands on the internal diagonal. Each triangle's shallowest
    exit leans across that seam, while the capsule reaches deeper below the
    face. Its deepest point lies over the triangles, so the face supports it.
    """
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=0.0, margin=0.0, gap=0.0)
    ground = newton.Mesh(
        np.array([(-5.0, -5.0, 0.0), (5.0, -5.0, 0.0), (5.0, 5.0, 0.0), (-5.0, 5.0, 0.0)], dtype=np.float32),
        [0, 1, 2, 0, 2, 3],
        compute_inertia=False,
    )
    builder.add_shape_mesh(-1, mesh=ground, cfg=cfg)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3))
    )
    builder.add_shape_capsule(body, radius=0.05, half_height=0.15, cfg=cfg)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0, "coplanar seam rejected the sunk capsule's contacts")
    normals = contacts.rigid_contact_normal.numpy()[:count]
    test.assertGreater(float(np.min(np.abs(normals[:, 2]))), 0.9999, normals)


def test_refinement_triangle_board_across_strand_side(test, device):
    """Keep a board crossing a belt strand's free end from a deep side-face contact.

    A pallet's bottom deck board lies across a narrow chain strand (a box mesh),
    sunk 0.04 mm into its top face, and its rear edge sits on the strand's end.
    The witness on the strand's side face lands where that face's diagonal seam
    meets the end corner. The board's far end lies 80 mm beyond the side face
    and projects onto it, but the board also reaches past the side face's top
    edge, a crease, so the side face does not support it there. A side-face
    contact 80 mm deep pushed full pallets sideways off a wrap-line conveyor.
    """
    builder = newton.ModelBuilder()
    box = newton.Mesh.create_box(0.5, compute_inertia=False)
    strand = newton.Mesh(box.vertices, box.indices, compute_inertia=False)
    builder.add_shape_mesh(
        -1,
        mesh=strand,
        xform=wp.transform(wp.vec3(0.0, -0.5375, 0.48), wp.quat_identity()),
        scale=(1.8596, 0.036, 0.04),
        cfg=builder.ShapeConfig(density=0.0, gap=0.01, margin=0.0),
    )
    # Pallet pose one step before the kick in a full pallet's crossing.
    pallet = wp.transform(
        wp.vec3(0.5296056, -1.4537889e-05, 0.4998623),
        wp.normalize(wp.quat(-1.0956683e-06, -8.50166e-06, 5.773905e-05, 1.0)),
    )
    board = builder.add_body(
        xform=wp.transform_multiply(pallet, wp.transform(wp.vec3(0.4497, 0.0, 0.0101), wp.quat_identity())),
        mass=1.0,
        inertia=wp.mat33(np.eye(3)),
    )
    builder.add_shape_box(board, hx=0.05, hy=0.6, hz=0.01, cfg=builder.ShapeConfig(density=0.0, gap=0.001, margin=0.0))
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0, "the strand lost the board's support")
    normals = contacts.rigid_contact_normal.numpy()[:count]
    points0 = contacts.rigid_contact_point0.numpy()[:count]
    points1 = contacts.rigid_contact_point1.numpy()[:count]
    shape_body = model.shape_body.numpy()
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    pose = state.body_q.numpy()

    def world(shape, point):
        body = shape_body[shape]
        if body < 0:
            return point
        return np.asarray(wp.transform_point(wp.transform(pose[body, :3], pose[body, 3:]), wp.vec3(point)))

    depths = [
        float(np.dot(normals[k], world(shape1[k], points1[k]) - world(shape0[k], points0[k]))) for k in range(count)
    ]
    # Honest contacts here are the 0.04 mm top-face sink and sub-millimetre end-cap slivers.
    test.assertGreater(min(depths), -0.002, (normals, depths))


def test_refinement_triangle_hull_finite_edge(test, device):
    """Resolve a shallow edge overlap while retaining genuine side contacts."""
    for closed in (False, True):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(gap=0.0, margin=0.0, density=0.0)
        # The edge runs along Y through the origin. An isolated triangle
        # prevents contacts on the adjacent top face from masking a lost hit.
        if closed:
            frame = wp.transform_identity()
            scale = (1.0, 1.0, 1.0)
            mesh = newton.Mesh.create_box(0.5, 0.5, 0.25, duplicate_vertices=False, compute_inertia=False)
            mesh_pose = wp.transform((-0.5, 0.0, -0.25), wp.quat_identity())
        else:
            mesh = newton.Mesh([(0, 0.5, 0), (0, 0.5, -2), (0, -0.5, 0)], [0, 2, 1], compute_inertia=False)
            frame = wp.transform((0.23, -0.4, 0.12), wp.quat_rpy(0.2, -0.5, 0.3))
            mesh_pose = frame
            scale = (1.0, -2.0, 0.5)
        builder.add_shape_mesh(-1, mesh=mesh, xform=mesh_pose, scale=scale, cfg=cfg)
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        if closed:
            # A thin disk has enough vertices to exercise accelerated hull support.
            hull = newton.Mesh.create_cylinder(0.05, 0.005, up_axis=newton.Axis.Z, segments=128, compute_inertia=False)
            builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
        else:
            # Store the box in an oblique frame. Its bottom normal is no
            # longer an axis of the shape, even though the world box is unchanged.
            box = newton.Mesh.create_box(0.05, 0.02, 0.005, duplicate_vertices=False, compute_inertia=False)
            basis = wp.quat_rpy(0.4, -0.6, 0.8)
            scale = (2.0, 1.0, 0.5)
            vertices = np.array([wp.quat_rotate_inv(basis, wp.vec3(v)) for v in box.vertices]) / scale
            hull = newton.Mesh(vertices, box.indices, compute_inertia=False)
            builder.add_shape_convex_hull(
                body, mesh=hull, xform=wp.transform(wp.vec3(0.0), basis), scale=scale, cfg=cfg
            )
        model = builder.finalize(device)
        state = model.state()
        up, side = wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0)
        level = wp.quat_identity()
        cases = [
            ((0.031, 0.1, 0.003), level, up, 0.002),  # 2 mm up vs. 19 mm sideways.
            ((0.031, 0.1, 0.006), level, up, 0.0),  # 1 mm clear.
        ]
        if not closed:
            cases.append(((0.048, 0.1, -0.2), level, side, 0.002))  # Side impact far from the edge.
            cases.append(((0.049, 0.1, 0.003), level, side, 0.001))  # Shortest exit is sideways.
            # Rotate about the edge to preserve its depth below the hull's bottom
            # face. At 30 degrees neither triangle axis finds this short exit.
            # At -1 degree the bottom normal leans just behind the triangle.
            for angle, x, depth in ((30.0, 0.047, 0.002), (-1.0, 0.03, 0.003)):
                tilt = wp.quat_rpy(0.0, angle * np.pi / 180.0, 0.0)
                cases.append((wp.quat_rotate(tilt, wp.vec3(x, 0.0, 0.005 - depth)), tilt, up, depth))

        frame_up = np.asarray(wp.transform_vector(frame, up))
        frame_side = np.asarray(wp.transform_vector(frame, side))
        for reduce in (False, True):
            pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=reduce)
            if closed:
                test.assertTrue(pipeline.narrow_phase.convex_support_acceleration)
            contacts = pipeline.contacts()
            for position, rotation, direction, depth in cases:
                with test.subTest(closed=closed, reduce=reduce, position=position):
                    pose = wp.transform_multiply(frame, wp.transform(position, rotation))
                    state.body_q.assign(wp.array([pose], dtype=wp.transform, device=device))
                    pipeline.collide(state, contacts)
                    count = int(contacts.rigid_contact_count.numpy()[0])
                    if depth == 0.0:
                        test.assertEqual(count, 0)
                        continue
                    test.assertGreater(count, 0)
                    normals = contacts.rigid_contact_normal.numpy()[:count]
                    surface_points = contacts.rigid_contact_point0.numpy()[:count]
                    local_hull_points = contacts.rigid_contact_point1.numpy()[:count]
                    hull_points = np.array([wp.transform_point(pose, wp.vec3(p)) for p in local_hull_points])
                    expected = np.asarray(wp.transform_vector(pose, direction))
                    np.testing.assert_allclose(normals, np.broadcast_to(expected, normals.shape), atol=2.0e-3)
                    np.testing.assert_allclose(
                        np.sum((surface_points - hull_points) * normals, axis=1), depth, atol=2.0e-5
                    )
                    relative = surface_points - np.asarray(frame.p)
                    if direction[2] == 1.0:
                        np.testing.assert_allclose(relative @ frame_up, 0.0, atol=2.0e-5)
                        np.testing.assert_allclose(local_hull_points[:, 2], -0.005, atol=2.0e-5)
                    if not closed or direction[0] == 1.0:
                        np.testing.assert_allclose(relative @ frame_side, 0.0, atol=2.0e-5)

    # Extend the isolated wall past the rim. The two half-edges above z=0
    # cover the long edge below it, so neither side offers a vertical exit.
    vertices = [(0, -1, -1), (0, 1, 0), (0, -1, 0), (0, 0, 0), (0, 0, 1)]
    for split, double_sided in ((True, False), (True, True), (False, True)):
        with test.subTest(split=split, double_sided=double_sided):
            faces = [(0, 1, 2)] + ([(2, 3, 4), (3, 1, 4)] if split else [(2, 1, 4)])
            hull, wall, normals = _contacts(
                test,
                device,
                (0.05, 0.02, 0.005),
                vertices,
                faces + [face[::-1] for face in faces] if double_sided else faces,
                wp.transform((-0.031, -0.1, -0.003), wp.quat_identity()),
                (1.0, 1.0, 1.0),
                triangle=True,
                hull_box=True,
                gap=0.0,
            )
            np.testing.assert_allclose(normals[:, 0], -1.0, atol=1.0e-5)
            np.testing.assert_allclose(wall[:, 0] - hull[:, 0], 0.019, atol=2.0e-5)


def test_refinement_triangle_hull_boundary_vertex(test, device):
    """A triangle with three internal edges can still touch the rim at a vertex."""
    vertices = [(0, y, z) for z in (-0.3, -0.2, -0.1, 0.0) for y in (-0.2, -0.1, 0.0, 0.1, 0.2)]
    faces = []
    for row, col in product(range(3), range(4)):
        i = 5 * row + col
        faces.extend([(i, i + 1, i + 6), (i, i + 6, i + 5)])
    # The hull overlaps the wall by 4 mm and the upper rim by only 1 mm.
    for double_sided in (False, True):
        with test.subTest(double_sided=double_sided):
            indices = faces + [face[::-1] for face in faces] if double_sided else faces
            hull, wall, normals = _contacts(
                test,
                device,
                (0.05, 0.02, 0.005),
                vertices,
                indices,
                wp.transform((-0.046, 0.0, -0.004), wp.quat_identity()),
                (1.0, 1.0, 1.0),
                triangle=True,
                hull_box=True,
                gap=0.0,
            )
            np.testing.assert_allclose(normals[:, 2], -1.0, atol=1.0e-5)
            np.testing.assert_allclose(wall[:, 2] - hull[:, 2], 0.001, atol=2.0e-5)


def test_refinement_triangle_hull_concave_edge(test, device):
    """Keep a wall contact when moving down past its lower edge would enter the floor."""
    # The hull overlaps the wall by 19 mm but clears the floor by 0.5 mm.
    # Mirror Y to exercise edge remapping. Reverse copies must not change
    # which side of the wall the floor blocks, even when listed first.
    faces = [(0, 1, 2), (1, 0, 3)]
    doubled = faces + [face[::-1] for face in faces]
    for floor_x, indices in ((1, faces), (1, doubled), (1, [faces[0][::-1], *faces]), (-1, doubled)):
        with test.subTest(floor_x=floor_x, indices=indices):
            hull, wall, normals = _contacts(
                test,
                device,
                (0.05, 0.02, 0.005),
                [(0, -1, 0), (0, 1, 0), (0, -1, 1), (floor_x, -1, 0)],
                indices,
                wp.transform((-0.031, 0.0, -0.0055), wp.quat_identity()),
                (1.0, -1.0, 1.0),
                triangle=True,
                hull_box=True,
                gap=0.0,
            )
            if floor_x > 0:
                np.testing.assert_allclose(normals[:, 0], -1.0, atol=1.0e-5)
                np.testing.assert_allclose(wall[:, 0] - hull[:, 0], 0.019, atol=2.0e-5)
            else:
                # The convex rim still permits the shorter downward exit.
                np.testing.assert_allclose(normals[:, 2], 1.0, atol=1.0e-5)
                np.testing.assert_allclose(hull[:, 2] - wall[:, 2], 0.0105, atol=2.0e-5)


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
    """
    half = np.array([0.1, 0.4, 0.0139])
    vertices = np.array(
        [[-0.00907, 0.14372, 0.0139], [-0.00903, 0.144, 0.01401], [-0.00937, 0.14382, 0.01387]], dtype=np.float32
    )
    for swap in (False, True):
        with test.subTest(swap=swap):
            pa, pb, normals = _contacts(
                test, device, half, vertices, [0, 1, 2], wp.transform_identity(), np.ones(3), swap=swap, triangle=True
            )
            depths = np.sum((pa - pb) * normals, axis=1)
            test.assertAlmostEqual(float(np.max(depths)), 3.0e-5, delta=1.0e-6)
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


def _boundary_contacts(builder, device):
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    return contacts, int(contacts.rigid_contact_count.numpy()[0])


def test_refinement_boundary_separated_box(test, device):
    """Distinguish a tilted box clear of the deck from one crossing its subdivided edge."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.001, margin=0.0)
    vertices = [(x, y, 0) for x in (0, 0.02, 1) for y in (-1, 1)]
    deck = newton.Mesh(vertices, [0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3], compute_inertia=False)
    builder.add_shape_mesh(-1, mesh=deck, cfg=cfg)
    pose = wp.transform((-0.10, 0, 0.04), (0, 0.38268343, 0, 0.92387953))
    body = builder.add_body(xform=pose)
    builder.add_shape_box(body, hx=0.30, hy=0.05, hz=0.01, cfg=cfg)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts, state = pipeline.contacts(), model.state()
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)

    # The box cuts the deck at x=0.12, but its lowest corner overhangs x=0.
    pose = wp.transform((0.12, 0.0, 0.001), wp.quat_rpy(0.0, -0.13, 0.0))
    state.body_q.assign(wp.array([pose], dtype=wp.transform, device=device))
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    points = contacts.rigid_contact_point0.numpy()[:count]
    test.assertTrue(np.all((points[:, 0] >= -1e-5) & (points[:, 0] <= 1.0 + 1e-5)))
    np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-5)
    test.assertGreater(float(contacts.rigid_contact_normal.numpy()[:count, 2].min()), 0.99)
    local = contacts.rigid_contact_point1.numpy()[:count]
    np.testing.assert_allclose(local[:, 2], -0.01, atol=1e-5)
    test.assertTrue(any(wp.transform_point(pose, wp.vec3(p))[2] < 0.0 for p in local))


def test_refinement_boundary_seam_overlap(test, device):
    """Keep finite support when the deepest vertex overhangs a two-triangle platform."""
    # The platform corner lies 4.91 mm inside the tilted box. For the hull,
    # the intersection instead lies entirely inside the platform.
    for shape, center, pitch, yaw in (
        ("box", (-1.03, -0.99, 0.02), 60.0, 285.0),
        # Expanding this local contact to the far end would give a spurious 29 cm depth.
        ("box", (-0.905, -0.902, 0.0013), 74.0, 298.0),
        ("hull", (-0.956, -0.941, 0.003), 70.5, 289.5),
        ("reversed_hull", (-0.956, -0.941, 0.003), 70.5, 289.5),
        ("capsule", (-1.02, -1.02, 0.04), 39.0, 225.0),
        # Rolling stabilization would move a contact 8.75 mm past the edge.
        ("cone", (-0.87, -0.93, 0.02), 77.0, 324.0),
        ("cone", (-1.01, -0.99, 0.08), 36.0, 163.0),
        ("ellipsoid", (-0.94, -1.0, 0.01), 45.0, 254.0),
        ("cylinder", (-0.99, -0.97, 0.02), 40.0, 190.0),
    ):
        with test.subTest(shape=shape, pitch=pitch):
            builder = newton.ModelBuilder()
            cfg = builder.ShapeConfig(gap=0.0, margin=0.0)
            vertices = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
            platform = newton.Mesh(vertices, [0, 1, 2, 0, 2, 3], compute_inertia=False)
            builder.add_shape_mesh(-1, mesh=platform, cfg=cfg)
            pose = wp.transform(center, wp.quat_rpy(0.0, float(np.radians(pitch)), float(np.radians(yaw))))
            body = builder.add_body(xform=pose)
            if shape == "box":
                builder.add_shape_box(body, hx=0.30, hy=0.05, hz=0.01, cfg=cfg)
            elif shape in ("hull", "reversed_hull"):
                hull = newton.Mesh.create_box(0.30, 0.05, 0.01, compute_inertia=False)
                if shape == "reversed_hull":
                    hull.indices = hull.indices.reshape(-1, 3)[:, ::-1].copy().flatten()
                builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg)
            elif shape == "capsule":
                builder.add_shape_capsule(body, radius=0.025, half_height=0.18, cfg=cfg)
            elif shape == "cone":
                builder.add_shape_cone(body, radius=0.08, half_height=0.18, cfg=cfg)
            elif shape == "ellipsoid":
                builder.add_shape_ellipsoid(body, rx=0.08, ry=0.08, rz=0.18, cfg=cfg)
            else:
                builder.add_shape_cylinder(body, radius=0.08, half_height=0.18, cfg=cfg)
            contacts, count = _boundary_contacts(builder, device)
            test.assertGreater(count, 0)
            points = contacts.rigid_contact_point0.numpy()[:count]
            np.testing.assert_allclose(points[:, 2], 0.0, atol=1.0e-5)
            test.assertLessEqual(float(np.max(np.abs(points[:, :2]))), 1.0 + 1.0e-5)
            if shape in ("capsule", "cone", "ellipsoid"):
                continue
            test.assertGreater(float(contacts.rigid_contact_normal.numpy()[:count, 2].min()), 0.99)
            local = contacts.rigid_contact_point1.numpy()[:count]
            if shape == "cylinder":
                surface = np.maximum(np.linalg.norm(local[:, :2], axis=1) - 0.08, np.abs(local[:, 2]) - 0.18)
            else:
                surface = np.max(np.abs(local) - [0.30, 0.05, 0.01], axis=1)
            np.testing.assert_allclose(surface, 0.0, atol=1.0e-5)
            test.assertTrue(all(wp.transform_point(pose, wp.vec3(p))[2] < 0.0 for p in local))
            if shape != "cylinder":
                # A vertical chord through the tilted box cannot exceed the
                # distance between its two thin faces along the normal.
                max_depth = 0.02 / np.cos(np.radians(pitch))
                test.assertTrue(all(wp.transform_point(pose, wp.vec3(p))[2] >= -max_depth - 1.0e-5 for p in local))


def test_refinement_boundary_sphere_corner(test, device):
    """Reject a sphere clear of the square even when its bottom lies below the plane."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.0, margin=0.0)
    vertices = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    mesh = newton.Mesh(vertices, [0, 1, 2, 0, 2, 3], compute_inertia=False)
    builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)
    # The center is 1 mm beyond the edge, giving 3 microns of radial clearance.
    body = builder.add_body(xform=wp.transform((1.001, 0.998, 0.099998), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    _, count = _boundary_contacts(builder, device)
    test.assertEqual(count, 0)


def test_refinement_boundary_cylinder_corner(test, device):
    """Keep the mesh witness inside the square when a cylinder overlaps its corner."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0, margin=0)
    vertices = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    mesh = newton.Mesh(vertices, [0, 1, 2, 0, 2, 3], compute_inertia=False)
    builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)
    rotation = wp.quat_rpy(0.0, float(np.radians(82)), float(np.radians(140)))
    body = builder.add_body(xform=wp.transform((-0.95, -0.92, 0.005), rotation))
    builder.add_shape_cylinder(body, radius=0.08, half_height=0.18, cfg=cfg)
    contacts, count = _boundary_contacts(builder, device)
    test.assertGreater(count, 0)
    test.assertLessEqual(np.abs(contacts.rigid_contact_point0.numpy()[:count, :2]).max(), 1.0 + 1e-5)


def test_refinement_boundary_ellipsoid_cylinder(test, device):
    """Require a unit normal after a deep ellipsoid-cylinder portal retry."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0, margin=0)
    builder.add_shape_ellipsoid(-1, rx=0.137121558, ry=0.020760931, rz=0.018605815, cfg=cfg)
    pose = wp.transform((0.049933568, 0.081350133, 0.070481054), (-0.712379754, 0.010555416, -0.600155711, 0.363616258))
    builder.add_shape_cylinder(builder.add_body(xform=pose), radius=0.248540461, half_height=0.150299072, cfg=cfg)
    contacts, count = _boundary_contacts(builder, device)
    test.assertGreater(count, 0)
    np.testing.assert_allclose(np.linalg.norm(contacts.rigid_contact_normal.numpy()[:count], axis=1), 1.0, atol=1e-5)


class TestConvexRefinementRegressions(unittest.TestCase):
    pass


for function in (
    test_refinement_boundary_separated_box,
    test_refinement_boundary_seam_overlap,
    test_refinement_boundary_sphere_corner,
    test_refinement_boundary_cylinder_corner,
    test_refinement_boundary_ellipsoid_cylinder,
    test_refinement_signed_separation,
    test_refinement_source_topology,
    test_refinement_failed_query_separation,
    test_refinement_unconverged_query_separation,
    test_refinement_triangle_box_depth,
    test_refinement_triangle_box_seam,
    test_refinement_sphere_on_scaled_mesh_crease,
    test_refinement_triangle_hull_seam_support,
    test_refinement_triangle_hull_tilted_seam_support,
    test_refinement_triangle_hull_chamfer_seam,
    test_refinement_triangle_hull_rim_on_seam,
    test_refinement_triangle_sliver_seam_normal,
    test_refinement_triangle_capsule_sunk_across_seam,
    test_refinement_triangle_board_across_strand_side,
    test_refinement_triangle_hull_finite_edge,
    test_refinement_triangle_hull_boundary_vertex,
    test_refinement_triangle_hull_concave_edge,
    test_refinement_triangle_box_tilted_rest,
    test_refinement_triangle_thin_box_face,
    test_refinement_triangle_box_tilted_face,
    test_refinement_triangle_above_wide_ground,
    test_refinement_resting_box_stack,
    test_refinement_box_hull_depth,
):
    add_function_test(TestConvexRefinementRegressions, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
