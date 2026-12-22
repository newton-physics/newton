# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cover MPR portals whose normal projection lies outside the portal triangle."""

import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry.mpr import create_solve_mpr
from newton._src.geometry.support_function import (
    GenericShapeData,
    SupportMapDataProvider,
    pack_mesh_ptr,
    support_map,
    support_map_lean,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices, requires


def _surface_error(vertices, indices, point):
    """Measure signed distance to the most violated convex face plane."""
    triangles = vertices[indices.reshape(-1, 3)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    inward = np.sum(normals * (vertices.mean(axis=0) - triangles[:, 0]), axis=1) > 0.0
    normals[inward] *= -1.0
    return float(np.max(np.sum(normals * (point - triangles[:, 0]), axis=1)))


@wp.func
def _failed_distance_query(
    geom_a: GenericShapeData,
    geom_b: GenericShapeData,
    orientation_b: wp.quat,
    position_b: wp.vec3,
    extend: float,
    data_provider: SupportMapDataProvider,
    MAX_ITER: int,
    COLLIDE_EPSILON: float,
) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float]:
    """Simulate a distance query that cannot obtain separated witnesses."""
    return False, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), 0.0


@wp.func
def _unconverged_distance_query(
    geom_a: GenericShapeData,
    geom_b: GenericShapeData,
    orientation_b: wp.quat,
    position_b: wp.vec3,
    extend: float,
    data_provider: SupportMapDataProvider,
    MAX_ITER: int,
    COLLIDE_EPSILON: float,
) -> tuple[bool, wp.vec3, wp.vec3, wp.vec3, float]:
    """Simulate an early GJK exit with interior witnesses."""
    return True, wp.vec3(0.0), position_b, wp.normalize(position_b), wp.length(position_b)


def _create_witness_kernel(distance_query=None, *, refinement_normal=None):
    if distance_query is not None:
        with patch("newton._src.geometry.simplex_solver.create_solve_closest_distance") as factory:
            factory.return_value.core = distance_query
            solver = create_solve_mpr(support_map_lean)
    else:
        solver = create_solve_mpr(support_map_lean)
    solve = solver.core
    refine = solver.refine_core
    refine_only = refinement_normal is not None
    ray_normal = wp.vec3(0.0) if refinement_normal is None else wp.vec3(refinement_normal)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        mesh_a: wp.handle,
        mesh_b: wp.handle,
        rotation: wp.quat,
        position: wp.vec3,
        max_iter: int,
        extend: float,
        hit: wp.array[int],
        points: wp.array[wp.vec3],
        depth: wp.array[float],
    ):
        shape_a = GenericShapeData()
        shape_a.shape_type = int(newton.GeoType.CONVEX_MESH)
        shape_a.shape_index = -1
        shape_a.scale = wp.vec3(1.0)
        shape_a.auxiliary = pack_mesh_ptr(mesh_a)
        shape_b = shape_a
        shape_b.auxiliary = pack_mesh_ptr(mesh_b)
        collision = False
        pa = wp.vec3(0.0)
        pb = wp.vec3(0.0)
        normal = wp.vec3(0.0)
        penetration = float(0.0)
        if wp.static(refine_only):
            pa, pb, normal, penetration, collision = refine(
                shape_a,
                shape_b,
                rotation,
                position,
                extend,
                SupportMapDataProvider(),
                wp.vec3(0.0),
                pa,
                pb,
                ray_normal,
                penetration,
                False,
                False,
                wp.vec3(0.0),
                0.0,
                max_iter,
            )
        else:
            collision, pa, pb, normal, penetration = solve(
                shape_a, shape_b, rotation, position, extend, SupportMapDataProvider(), max_iter
            )
        hit[0] = int(collision)
        points[0] = pa - normal * (0.5 * extend)
        points[1] = pb + normal * (0.5 * extend)
        points[2] = normal
        depth[0] = penetration - extend

    return kernel


def test_convex_contact_witness(test, device, *, swap=False, margin=0.0, capture=False):
    """Keep zero-margin witnesses on both hulls for the saved pose and nearby poses."""
    # Public two-hull fixture from https://github.com/newton-physics/newton/issues/4414.
    with np.load(Path(__file__).parent / "assets" / "convex_contact_4414.npz", allow_pickle=False) as fixture:
        vertices = [fixture[key + "_vertices"].copy() for key in ("torso", "elbow")]
        indices = [fixture[key + "_indices"].astype(np.int32) for key in ("torso", "elbow")]
        position = fixture["position"].copy()
        rotation = wp.quat(*fixture["rotation"])
    if swap:
        vertices.reverse()
        indices.reverse()

    poses = [(position, rotation)]
    for axis in range(3):
        direction = np.eye(3, dtype=np.float32)[axis]
        for sign in (-1.0, 1.0):
            poses.append((position + sign * 0.0001 * direction, rotation))
            poses.append((position, wp.quat_from_axis_angle(wp.vec3(direction), sign * 0.001) * rotation))

    # These wider perturbations require multiple retries; shrinking the seed
    # into each new tetrahedron makes the final portal numerically degenerate.
    wider_perturbations = (
        ((1.5673162869, -0.1565069156, 0.7797705622), (0.0035926571, 0.0044446284, 0.0084114846), 0.0910780397),
        ((0.1183510903, -0.5681262162, 0.9866573833), (0.0007874704, 0.0086510388, -0.0045985128), -0.0468000330),
    )
    for axis, delta_position, angle in wider_perturbations:
        direction = np.asarray(axis)
        direction /= np.linalg.norm(direction)
        delta_rotation = wp.quat_from_axis_angle(wp.vec3(direction), angle)
        poses.append((position + delta_position, delta_rotation * rotation))

    raycast_pose_index = len(poses)
    # This pose reaches the raycast fallback. Its support points lie on the
    # hulls but lose surface membership if the writer projects them onto a
    # normal that is not aligned with their difference.
    poses.append(
        (
            np.array([0.030662711709737778, 0.03921249508857727, 0.15601256489753723]),
            wp.quat(0.4862031936645508, 0.7860594987869263, -0.33473095297813416, 0.18349947035312653),
        )
    )

    # Enclosing bounds select a shallower ray for these poses. A valid
    # physical portal on the original ray must be retried within that bound.
    poses.extend(
        (
            (
                np.array([0.010880228478722428, 0.02087737096720656, 0.21295811649735993]),
                wp.quat(0.5085845589637756, 0.6916812658309937, -0.4131048321723938, 0.3037484288215637),
            ),
            (
                np.array([0.016810014320723553, 0.008978161068264006, 0.19417737245899222]),
                wp.quat(0.43483766913414, 0.7028589844703674, -0.40168654918670654, 0.39440256357192993),
            ),
        )
    )

    offset = wp.vec3(0.1, -0.03, 0.02)
    builder = newton.ModelBuilder()
    for side in range(2):
        body = builder.add_body()
        mesh = newton.Mesh(vertices[side], indices[side])
        builder.add_shape_convex_hull(
            body,
            mesh=mesh,
            xform=wp.transform(offset, wp.quat_identity()),
            cfg=newton.ModelBuilder.ShapeConfig(gap=0.01, margin=margin),
        )
    model = builder.finalize(device=device)
    state = model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    graph = None
    if capture:
        test.assertTrue(pipeline.narrow_phase.split_gjk_mpr)
    for pose_index, (shape_position, shape_rotation) in enumerate(poses):
        with test.subTest(pose=pose_index):
            body_transforms = [
                wp.transform(-offset, wp.quat_identity()),
                wp.transform(wp.vec3(shape_position) - wp.quat_rotate(shape_rotation, offset), shape_rotation),
            ]
            if swap:
                body_transforms.reverse()
            state.body_q.assign(np.asarray(body_transforms, dtype=np.float32))
            if capture:
                if graph is None:
                    # Load kernels before capturing the reusable work queues.
                    pipeline.collide(state, contacts)
                    with wp.ScopedCapture(device=device) as captured:
                        pipeline.collide(state, contacts)
                    graph = captured.graph
                wp.capture_launch(graph)
            else:
                pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            shapes = [contacts.rigid_contact_shape0.numpy(), contacts.rigid_contact_shape1.numpy()]
            points = [contacts.rigid_contact_point0.numpy(), contacts.rigid_contact_point1.numpy()]
            normals = contacts.rigid_contact_normal.numpy()
            if capture and pose_index == 0:
                original_b = 0 if swap else 1
                direction = normals[0] if int(shapes[1][0]) == original_b else -normals[0]
                # Reuse a slot for penetration, then ordinary separated GJK,
                # then penetration again without rebuilding the captured graph.
                poses.extend(((position + direction * 0.05354986867157328, rotation), (position, rotation)))
            for contact in range(count):
                world_points = []
                for side in range(2):
                    shape = int(shapes[side][contact])
                    local_point = points[side][contact].astype(np.float64) - np.asarray(offset, dtype=np.float64)
                    error = _surface_error(vertices[shape].astype(np.float64), indices[shape], local_point)
                    test.assertLessEqual(abs(error), 1.0e-5, f"shape {shape}: surface error {error} m")
                    world_points.append(
                        np.asarray(wp.transform_point(body_transforms[shape], wp.vec3(points[side][contact])))
                    )
                test.assertAlmostEqual(float(np.linalg.norm(normals[contact])), 1.0, delta=1.0e-6)
                depth = -float(np.dot(world_points[1] - world_points[0], normals[contact]))
                if capture and pose_index == len(poses) - 2:
                    test.assertAlmostEqual(depth, -0.001, delta=1.0e-5)
                else:
                    test.assertGreater(depth, 0.0)
                if pose_index == raycast_pose_index:
                    # Preserve the original ray's 65.76 mm depth bound;
                    # aligning distant support vertices would give 176 mm.
                    test.assertLessEqual(depth, 0.06576)
                if pose_index == 0 or (capture and pose_index == len(poses) - 1):
                    # Independent FP64 convex Minkowski-difference boundary calculation.
                    test.assertAlmostEqual(depth, 0.05254986867157328, delta=1.0e-5)


class TestConvexContactWitness(unittest.TestCase):
    pass


def test_convex_contact_iteration_limit(test, device, *, distance_query=None):
    """Report hull witnesses, a supported normal, and its exact depth when refinement cannot converge."""
    with np.load(Path(__file__).parent / "assets" / "convex_contact_4414.npz", allow_pickle=False) as fixture:
        vertices = [fixture[key + "_vertices"].copy() for key in ("torso", "elbow")]
        indices = [fixture[key + "_indices"].astype(np.int32) for key in ("torso", "elbow")]
        position = wp.vec3(fixture["position"])
        rotation = wp.quat(*fixture["rotation"])
    meshes = [
        wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=device), indices=wp.array(i, dtype=int, device=device))
        for v, i in zip(vertices, indices, strict=True)
    ]
    kernel = _create_witness_kernel(distance_query)
    hit = wp.zeros(1, dtype=int, device=device)
    points = wp.zeros(3, dtype=wp.vec3, device=device)
    penetration = wp.zeros(1, dtype=float, device=device)
    world_b = np.asarray([wp.quat_rotate(rotation, wp.vec3(v)) + position for v in vertices[1]], dtype=np.float64)
    for budget, extend in ((1, 0.0), (2, 0.0), (3, 0.0), (2, 0.0002)):
        with test.subTest(budget=budget, extend=extend):
            wp.launch(
                kernel,
                dim=1,
                inputs=[meshes[0].id, meshes[1].id, rotation, position, budget, extend],
                outputs=[hit, points, penetration],
                device=device,
            )
            test.assertEqual(int(hit.numpy()[0]), 1)
            witnesses = points.numpy().astype(np.float64)
            test.assertTrue(np.all(np.isfinite(witnesses)))
            local_b = np.asarray(wp.quat_rotate_inv(rotation, wp.vec3(witnesses[1]) - position))
            for side, point in enumerate((witnesses[0], local_b)):
                test.assertLessEqual(abs(_surface_error(vertices[side], indices[side], point)), 1.0e-5)
            normal = witnesses[2]
            test.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, delta=1.0e-6)
            # Witnesses lie on both supporting planes of the reported normal,
            # so the depth is the exact overlap along it.
            test.assertAlmostEqual(
                float(np.dot(witnesses[0], normal)), float(np.max(vertices[0] @ normal)), delta=1.0e-5
            )
            test.assertAlmostEqual(float(np.dot(witnesses[1], normal)), float(np.min(world_b @ normal)), delta=1.0e-5)
            depth = float(penetration.numpy()[0])
            test.assertTrue(np.isfinite(depth))
            test.assertGreaterEqual(depth, 0.05254986867157328 - 1.0e-5)
            test.assertAlmostEqual(float(np.dot(witnesses[0] - witnesses[1], normal)), depth, delta=1.0e-6)
            # Every fallback must survive the writer's midpoint and
            # normal/depth reconstruction. Support-plane vertices alone
            # satisfy the depth checks but need not share a contact location.
            center = 0.5 * (witnesses[0] + witnesses[1])
            np.testing.assert_allclose(center + 0.5 * depth * normal, witnesses[0], atol=1.0e-6)
            np.testing.assert_allclose(center - 0.5 * depth * normal, witnesses[1], atol=1.0e-6)


def test_convex_contact_failed_distance_query(test, device):
    """Recover aligned portal witnesses when every raycast distance query fails."""
    test_convex_contact_iteration_limit(test, device, distance_query=_failed_distance_query)


def test_convex_contact_unconverged_distance_query(test, device):
    """Reject interior witnesses even when the distance query reports separation."""
    test_convex_contact_iteration_limit(test, device, distance_query=_unconverged_distance_query)


def test_convex_contact_tilted_edge(test, device):
    """Keep independent support points when a tilted prism rests on the edge of a box."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(gap=0.002, margin=0.0)
    shelf = builder.add_body(xform=wp.transform(wp.vec3(-0.05, 0.0, -0.002), wp.quat_identity()))
    builder.add_shape_box(shelf, hx=0.05, hy=0.06, hz=0.002, cfg=cfg)
    prism = builder.add_body()
    mesh = newton.Mesh.create_cylinder(
        0.03, 0.008, up_axis=newton.Axis.Z, segments=16, compute_normals=False, compute_uvs=False
    )
    builder.add_shape_convex_hull(prism, mesh=mesh, cfg=cfg)
    model = builder.finalize(device=device)
    state = model.state()
    poses = state.body_q.numpy()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    for yaw, roll, x, margin in (
        (30.0, 0.0, 0.0015, 0.0),
        (20.0, -0.02, -0.001, 0.0),
        (30.0, 0.0, 0.0015, 0.0001),
        (20.0, -0.02, -0.001, 0.0001),
    ):
        model.shape_margin.fill_(margin)
        rotation = wp.quat_rpy(math.radians(roll), math.radians(1.42), 0.0) * wp.quat_from_axis_angle(
            wp.vec3(0.0, 0.0, 1.0), math.radians(yaw)
        )
        # Lift the margin cases so the cores separate while the margins overlap.
        poses[prism, :3] = (x, 0.0, 0.00794 + margin)
        poses[prism, 3:] = rotation
        state.body_q.assign(poses)
        pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        points = contacts.rigid_contact_point0.numpy()[:count]
        rims = contacts.rigid_contact_point1.numpy()[:count]
        normals = contacts.rigid_contact_normal.numpy()[:count]
        rim_points = rims @ np.asarray(wp.quat_to_matrix(rotation)).reshape(3, 3).T + poses[prism, :3]
        delta = rim_points - (points + poses[shelf, :3])
        geometric_depths = (delta * normals).sum(axis=1)
        depths = geometric_depths - 2.0 * margin
        with test.subTest(yaw=yaw, margin=margin):
            if margin > 0.0:
                test.assertGreater(np.min(geometric_depths), 0.0)
            if yaw == 30.0:
                # The two penetrating rim contacts span the shelf edge.
                touching = points[depths < 0]
                test.assertEqual(len(touching), 2)
                test.assertGreater(np.ptp(touching[:, 1]), 0.05)
            else:
                # The rotated rim's deepest witness sits below every clipped endpoint.
                test.assertLess(np.min(depths), -9.0e-5 - margin)
                test.assertGreater(np.diff(np.sort(depths)[:2])[0], 1.0e-5)


def test_convex_contact_tilted_edge_corner_witness(test, device):
    """Keep each eligible tilted box corner exactly once.

    Covers penetrating poses (with positive and zero gap) as well as separated
    poses whose lowest corner sits inside the contact gap.
    """
    # Poses from https://github.com/newton-physics/newton/issues/6124.
    half = 0.9196429 / 2.0
    cases = (
        (0.001, 0.002, 0.1, 4),
        (0.001, 0.002, 0.0, 2),
        (0.003, 0.002, 0.1, 4),
        (0.003, 0.002, 0.0, 2),
        (0.001, 0.029, 0.1, 4),
        (0.003, 0.029, 0.1, 4),
        # The lower corner barely penetrates. Projection and the distance
        # query can round to opposite sides of the zero-gap threshold.
        (0.00128, 0.028319917, 0.0, 1),
    )
    for reduce_contacts in (True, False):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = builder.ShapeConfig(density=1000.0, mu=0.3, gap=0.1, margin=0.0)
        support = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, -2.0 * half), wp.quat_identity()), is_kinematic=True
        )
        builder.add_shape_box(
            support,
            hx=1.209,
            hy=0.6045,
            hz=half,
            xform=wp.transform(wp.vec3(0.0, 0.0, half), wp.quat_identity()),
            cfg=cfg,
        )
        cube = builder.add_body()
        builder.add_shape_box(cube, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)
        model = builder.finalize(device=device)
        state = model.state()
        poses = state.body_q.numpy()
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", reduce_contacts=reduce_contacts)
        contacts = pipeline.contacts()
        for y, z, gap, expected in cases:
            model.shape_gap.fill_(gap)
            rotation = np.array((0.4, y, 0.0, 1.0))
            rotation /= np.linalg.norm(rotation)
            poses[cube, :3] = (0.0, 0.0, z)
            poses[cube, 3:] = rotation
            state.body_q.assign(poses)
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            points = np.hstack(
                (contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count])
            )
            with test.subTest(reduce_contacts=reduce_contacts, y=y, z=z, gap=gap):
                test.assertEqual(count, expected)
                # The full incident face now includes the two raised corners
                # inside a positive gap. The original low edge must still
                # appear exactly once in either reduction mode.
                corners = points[:, 3:]
                np.testing.assert_allclose(np.abs(corners), 0.02, atol=1.0e-6)
                np.testing.assert_allclose(corners[:, 2], -0.02, atol=1.0e-6)
                low = corners[corners[:, 1] < 0.0]
                test.assertEqual(len(low), min(2, expected))
                if expected >= 2:
                    test.assertGreater(np.ptp(low[:, 0]), 0.03)
                    distances = np.linalg.norm(corners[:, None] - corners, axis=2)
                    test.assertTrue(np.all(distances[np.triu_indices(count, 1)] > 0.03))

        if not reduce_contacts:
            # The cube rises while the lower corner rotates toward the support.
            # Over 10 ms its predicted motion just covers the separation. The
            # corner velocity must be evaluated at its own position.
            rotation = np.array((0.4, 0.00272, 0.0, 1.0))
            poses[cube, :3] = (0.0, 0.0, 0.029)
            poses[cube, 3:] = rotation / np.linalg.norm(rotation)
            state.body_q.assign(poses)
            velocities = state.body_qd.numpy()
            velocities[cube] = (0.0, 0.0, 1.923772, 0.0, 100.0, 0.0)
            state.body_qd.assign(velocities)
            model.shape_gap.fill_(0.0)
            pipeline = newton.CollisionPipeline(
                model, broad_phase="nxn", reduce_contacts=False, speculative_contact_gap_max=0.1
            )
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts, dt=0.01)
            test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_convex_contact_sampled_line(test, device):
    """Keep the deepest contact when sampled endpoints lie below the supporting plane."""
    vertices = np.array([[-1, 0, 0], [1, 0, 0], [0, 0, 0.001], [0, -0.1, -0.1], [0, 0.1, -0.1]], dtype=np.float32)
    indices = np.array([[0, 4, 3], [1, 3, 4], [0, 3, 2], [1, 2, 3], [0, 2, 4], [1, 4, 2]], dtype=np.int32)
    mesh = newton.Mesh(vertices, indices.reshape(-1))
    for swap in (False, True):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(margin=0.0, gap=0.0)
        hull_body = builder.add_body()
        box_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1005), wp.quat_identity()))
        if swap:
            builder.add_shape_box(box_body, hx=2.0, hy=1.0, hz=0.1, cfg=cfg)
        builder.add_shape_convex_hull(hull_body, mesh=mesh, cfg=cfg)
        if not swap:
            builder.add_shape_box(box_body, hx=2.0, hy=1.0, hz=0.1, cfg=cfg)
        model = builder.finalize(device=device)
        for split in (False, True) if device.is_cuda else (False,):
            with test.subTest(swap=swap, split=split):
                threshold = 0 if split else 1_000_000_000
                with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", threshold):
                    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                test.assertEqual(count, 1)
                shape0 = int(contacts.rigid_contact_shape0.numpy()[0])
                points = [contacts.rigid_contact_point0.numpy()[0], contacts.rigid_contact_point1.numpy()[0]]
                hull_point, box_point = points if shape0 == int(swap) else points[::-1]
                np.testing.assert_allclose(hull_point, [0.0, 0.0, 0.001], atol=1.0e-5)
                np.testing.assert_allclose(box_point, [0.0, 0.0, -0.1], atol=1.0e-5)
                normal = contacts.rigid_contact_normal.numpy()[0]
                test.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, delta=1.0e-6)
                test.assertAlmostEqual(abs(float(normal[2])), 1.0, delta=1.0e-6)


@requires("scipy")
def test_convex_contact_near_planar_face(test, device):
    """Report every corner of a resting face that is not planar to EPS, at its exact depth."""
    # A sole-sized box hull whose first bottom corner sits 20 um above the
    # other three. All four corners penetrate a slab, so each must get a
    # contact on both surfaces instead of the deepest witness alone.
    half = np.array([0.0205, 0.027, 0.0065])
    vertices = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * half
    bump = 2.0e-5
    vertices[0, 2] += bump
    mesh = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False).compute_convex_hull()
    depth = 2.0e-4
    corners = vertices[:4]
    corner_depths = depth - (corners[:, 2] + half[2])
    for swap in (False, True):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(margin=0.0, gap=0.0)
        hull_body = builder.add_body()
        slab_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, depth - half[2] - 0.1), wp.quat_identity()))
        if swap:
            builder.add_shape_box(slab_body, hx=0.5, hy=0.5, hz=0.1, cfg=cfg)
        builder.add_shape_convex_hull(hull_body, mesh=mesh, cfg=cfg)
        if not swap:
            builder.add_shape_box(slab_body, hx=0.5, hy=0.5, hz=0.1, cfg=cfg)
        model = builder.finalize(device=device)
        state = model.state()
        for split in (False, True) if device.is_cuda else (False,):
            with test.subTest(swap=swap, split=split):
                threshold = 0 if split else 1_000_000_000
                with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", threshold):
                    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
                contacts = pipeline.contacts()
                pipeline.collide(state, contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                distances_array = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
                newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distances_array)
                shape0 = contacts.rigid_contact_shape0.numpy()[:count]
                points = [contacts.rigid_contact_point0.numpy()[:count], contacts.rigid_contact_point1.numpy()[:count]]
                hull_points = np.where((shape0 == int(swap))[:, None], points[0], points[1])
                distances = distances_array.numpy()[:count]
                for corner, corner_depth in zip(corners, corner_depths, strict=True):
                    nearest = int(np.argmin(np.linalg.norm(hull_points - corner, axis=1)))
                    np.testing.assert_allclose(hull_points[nearest], corner, atol=1.0e-5)
                    test.assertAlmostEqual(float(distances[nearest]), -corner_depth, delta=1.0e-6)
                test.assertTrue(np.all(distances < 0.0))

                # Reuse the pair across touching, separated, and out-of-gap
                # states. The writer must apply the same gap policy as for a
                # planar manifold, including rejecting just the raised corner.
                gap = 1.0e-4
                model.shape_gap.fill_(gap)
                for separation in (0.0, 5.0e-5, 1.9e-4, 2.1e-4):
                    with test.subTest(separation=separation):
                        poses = state.body_q.numpy()
                        poses[slab_body, 2] = -separation - half[2] - 0.1
                        state.body_q.assign(poses)
                        pipeline.collide(state, contacts)
                        count = int(contacts.rigid_contact_count.numpy()[0])
                        expected = separation + corners[:, 2] + half[2] < 2.0 * gap
                        if not np.any(expected):
                            test.assertEqual(count, 0)
                            continue
                        test.assertGreaterEqual(count, int(np.sum(expected)))
                        test.assertLessEqual(count, 5)
                        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
                        points = [
                            contacts.rigid_contact_point0.numpy()[:count],
                            contacts.rigid_contact_point1.numpy()[:count],
                        ]
                        hull_points = np.where((shape0 == int(swap))[:, None], points[0], points[1])
                        newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distances_array)
                        measured = distances_array.numpy()[:count]
                        test.assertTrue(np.all(measured < 2.0 * gap))
                        for corner in corners[expected]:
                            nearest = int(np.argmin(np.linalg.norm(hull_points - corner, axis=1)))
                            np.testing.assert_allclose(hull_points[nearest], corner, atol=1.0e-5)
                            test.assertAlmostEqual(
                                float(measured[nearest]), separation + corner[2] + half[2], delta=1.0e-6
                            )
                # Restore the penetrating state before testing the other kernel.
                poses[slab_body, 2] = depth - half[2] - 0.1
                state.body_q.assign(poses)
                model.shape_gap.zero_()


def test_convex_contact_bounded_refinement(test, device):
    """Recover aligned surface witnesses when the physical portal exceeds the ray bound."""
    with np.load(Path(__file__).parent / "assets" / "convex_contact_4414.npz", allow_pickle=False) as fixture:
        vertices = [fixture[key + "_vertices"].copy() for key in ("torso", "elbow")]
        indices = [fixture[key + "_indices"].astype(np.int32) for key in ("torso", "elbow")]
    meshes = [
        wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=device), indices=wp.array(i, dtype=int, device=device))
        for v, i in zip(vertices, indices, strict=True)
    ]
    # Independent FP64 Minkowski-hull calculations bound each true depth
    # from below. The X support plane bounds each requested ray from above.
    cases = (
        (
            (0.010880228478722428, 0.02087737096720656, 0.21295811649735993),
            (0.5085845589637756, 0.6916812658309937, -0.4131048321723938, 0.3037484288215637),
            -1.0,
            0.0804324423,
        ),
        (
            (0.016810014320723553, 0.008978161068264006, 0.19417737245899222),
            (0.43483766913414, 0.7028589844703674, -0.40168654918670654, 0.39440256357192993),
            -1.0,
            0.0851601570,
        ),
        (
            (0.012410598063660919, -0.0006894540418020088, 0.19210456231906392),
            (0.5588102340698242, 0.6836485862731934, -0.41320106387138367, 0.22275672852993011),
            -1.0,
            0.0841541882,
        ),
        (
            (0.038510859816656126, 0.01308306480048549, 0.20707485804747294),
            (0.3907690644264221, 0.6945242881774902, -0.5259777903556824, 0.2971244156360626),
            1.0,
            0.0887766625,
        ),
    )
    kernels = {sign: _create_witness_kernel(refinement_normal=(sign, 0.0, 0.0)) for sign in (-1.0, 1.0)}
    hit = wp.zeros(1, dtype=int, device=device)
    points = wp.zeros(3, dtype=wp.vec3, device=device)
    penetration = wp.zeros(1, dtype=float, device=device)
    for position_values, rotation_values, sign, minimum in cases:
        position, rotation = wp.vec3(position_values), wp.quat(rotation_values)
        world_b = np.array([wp.quat_rotate(rotation, wp.vec3(v)) + position for v in vertices[1]])
        ray = np.array([sign, 0.0, 0.0])
        bound = float(np.max(vertices[0] @ ray) - np.min(world_b @ ray))
        for extend in (0.0, 0.0002):
            with test.subTest(position=position, extend=extend):
                wp.launch(
                    kernels[sign],
                    dim=1,
                    inputs=[meshes[0].id, meshes[1].id, rotation, position, 30, extend],
                    outputs=[hit, points, penetration],
                    device=device,
                )
                test.assertEqual(int(hit.numpy()[0]), 1)
                witnesses = points.numpy().astype(np.float64)
                normal = witnesses[2]
                depth = float(penetration.numpy()[0])
                test.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, delta=1.0e-6)
                test.assertGreaterEqual(depth, minimum - 1.0e-5)
                test.assertLessEqual(depth, bound + 1.0e-5)
                local_b = np.asarray(wp.quat_rotate_inv(rotation, wp.vec3(witnesses[1]) - position))
                for side, point in enumerate((witnesses[0], local_b)):
                    test.assertLessEqual(abs(_surface_error(vertices[side], indices[side], point)), 1.0e-5)
                test.assertAlmostEqual(float(witnesses[0] @ normal), float(np.max(vertices[0] @ normal)), delta=1.0e-5)
                test.assertAlmostEqual(float(witnesses[1] @ normal), float(np.min(world_b @ normal)), delta=1.0e-5)
                center = 0.5 * (witnesses[0] + witnesses[1])
                np.testing.assert_allclose(center + 0.5 * depth * normal, witnesses[0], atol=1.0e-6)
                np.testing.assert_allclose(center - 0.5 * depth * normal, witnesses[1], atol=1.0e-6)


def test_convex_contact_witness_margin(test, device):
    """Keep witnesses on physical hull surfaces after removing contact margins."""
    test_convex_contact_witness(test, device, margin=0.0001)


def test_convex_contact_split_witness(test, device):
    """Refine penetrating portals through captured split queues and reuse their slots."""
    with patch("newton._src.sim.collide._SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0):
        test_convex_contact_witness(test, device, capture=True)
        test_convex_contact_witness(test, device, swap=True, capture=True)


add_function_test(
    TestConvexContactWitness, "test_convex_contact_witness", test_convex_contact_witness, devices=get_test_devices()
)

for function in (
    test_convex_contact_iteration_limit,
    test_convex_contact_failed_distance_query,
    test_convex_contact_unconverged_distance_query,
    test_convex_contact_bounded_refinement,
    test_convex_contact_sampled_line,
    test_convex_contact_tilted_edge,
    test_convex_contact_tilted_edge_corner_witness,
    test_convex_contact_near_planar_face,
    test_convex_contact_witness_margin,
):
    add_function_test(TestConvexContactWitness, function.__name__, function, devices=get_test_devices())


add_function_test(
    TestConvexContactWitness,
    "test_convex_contact_split_witness",
    test_convex_contact_split_witness,
    devices=get_cuda_test_devices(),
)


@wp.kernel(enable_backward=False)
def _resting_box_kernel(
    half_a: wp.vec3,
    half_b: wp.vec3,
    rotation: wp.quat,
    position: wp.vec3,
    normal: wp.array[wp.vec3],
    depth: wp.array[float],
):
    shape_a = GenericShapeData()
    shape_a.shape_type = int(newton.GeoType.BOX)
    shape_a.scale = half_a
    shape_a.shape_index = -1
    shape_b = shape_a
    shape_b.scale = half_b
    _collision, _pa, _pb, n, penetration = wp.static(create_solve_mpr(support_map).core)(
        shape_a, shape_b, rotation, position, 1.0e-4, SupportMapDataProvider()
    )
    normal[0] = n
    depth[0] = penetration - 1.0e-4


def test_convex_contact_resting_box(test, device):
    """Keep a centered face contact on its face instead of a retry's distant side face."""
    # Pose captured from a box resting on a long slab in the friction-ramp test.
    normal = wp.zeros(1, dtype=wp.vec3, device=device)
    depth = wp.zeros(1, dtype=float, device=device)
    wp.launch(
        _resting_box_kernel,
        dim=1,
        inputs=[
            wp.vec3(0.5, 2.5, 0.05),
            wp.vec3(0.2, 0.2, 0.05),
            wp.quat(3.069639205932617e-06, 5.119977219969485e-10, -4.247564105996915e-12, 1.0),
            wp.vec3(0.0, -0.00018496252596378326, 0.09996524453163147),
        ],
        outputs=[normal, depth],
        device=device,
    )
    np.testing.assert_allclose(normal.numpy()[0], (0.0, 0.0, 1.0), atol=1.0e-4)
    test.assertAlmostEqual(float(depth.numpy()[0]), 0.1 - 0.09996524453163147, delta=1.0e-5)


add_function_test(
    TestConvexContactWitness,
    "test_convex_contact_resting_box",
    test_convex_contact_resting_box,
    devices=get_test_devices(),
)


def _box_minimum_depth(half, rotation, position):
    """Return the FP64 separating-axis depth of two equal boxes, B posed in A's frame."""
    axes_b = np.array([wp.quat_rotate(rotation, wp.vec3(*axis)) for axis in np.eye(3)], dtype=np.float64)
    axes = [*np.eye(3), *axes_b, *(np.cross(a, b) for a in np.eye(3) for b in axes_b)]
    depth = np.inf
    for axis in axes:
        length = np.linalg.norm(axis)
        if length > 1.0e-12:
            unit = axis / length
            radius = half * (np.sum(np.abs(unit)) + np.sum(np.abs(axes_b @ unit)))
            depth = min(depth, radius - abs(float(np.dot(unit, position))))
    return depth


def test_convex_contact_shallow_cubes(test, device):
    """Keep the shallow SAT minimum under drift in a cube pile."""
    poses = (
        (
            wp.quat(-0.0011170628713443875, 1.7762567949830554e-05, -0.004657822661101818, 0.9999886751174927),
            wp.vec3(0.4209620952606201, -6.29425048828125e-05, 0.8006205558776855),
        ),
        (
            wp.quat(-0.0001483643427491188, -0.006294019520282745, 1.2986361980438232e-05, 0.9999802112579346),
            wp.vec3(0.8049442768096924, -6.67572021484375e-06, 0.005084991455078125),
        ),
    )
    half = 0.4
    for case, (rotation, position) in enumerate(poses):
        with test.subTest(case=case):
            builder = newton.ModelBuilder()
            builder.add_shape_box(-1, hx=half, hy=half, hz=half)
            body = builder.add_body(xform=wp.transform(position, rotation))
            builder.add_shape_box(body, hx=half, hy=half, hz=half)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
            test.assertFalse(pipeline.narrow_phase.has_generic_convex_pairs)
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            pose = wp.transform(*state.body_q.numpy()[body])
            depths = []
            for contact in range(count):
                points = [
                    contacts.rigid_contact_point0.numpy()[contact],
                    contacts.rigid_contact_point1.numpy()[contact],
                ]
                if int(contacts.rigid_contact_shape0.numpy()[contact]) == 1:
                    points.reverse()
                points[1] = np.asarray(wp.transform_point(pose, wp.vec3(points[1])))
                sign = 1.0 if int(contacts.rigid_contact_shape0.numpy()[contact]) == 0 else -1.0
                normal = sign * contacts.rigid_contact_normal.numpy()[contact]
                depths.append(-float(np.dot(points[1] - points[0], normal)))
            # The deepest contact must match the minimum penetration depth.
            test.assertAlmostEqual(max(depths), _box_minimum_depth(half, rotation, position), delta=1.0e-5)


add_function_test(
    TestConvexContactWitness,
    "test_convex_contact_shallow_cubes",
    test_convex_contact_shallow_cubes,
    devices=get_test_devices(),
)


def test_box_incident_face(test, device):
    """Cover a tilted box's penetrating corners and clip its face to a finite support."""
    half = 0.02
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=0.0)
    for swap in (False, True):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        for support in (swap, not swap):
            if support:
                builder.add_shape_box(-1, hx=0.4, hy=0.2, hz=0.05, cfg=cfg)
            else:
                cube = builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
        model = builder.finalize(device)
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
        state = model.state()
        contacts = pipeline.contacts()
        # The extreme corner is separating while its neighbour is closing under
        # rotation. A larger tilt also puts an incident edge beyond 30 degrees.
        for a, b, c, height, offset in (
            (0.04, 0.15, 0.0, 0.022, 0.0),
            (0.07, 0.27, 0.0, 0.008, 0.0),
            (0.04, 0.15, 0.0, 0.010, 0.0),
            (0.04, 0.15, 0.0, 0.010, -0.385),
            # A single overhang creates five vertices. The area reduction
            # must keep the four penetrating ones, including the rim.
            (0.04, 0.15, 0.1, 0.012, -0.374),
        ):
            with test.subTest(swap=swap, tilt=b, height=height, offset=offset):
                w = math.sqrt(1.0 - a * a - b * b - c * c)
                state.body_q.assign(np.array([[offset, 0.0, 0.05 + height, a, b, c, w]], np.float32))
                pipeline.collide(state, contacts)
                n = int(contacts.rigid_contact_count.numpy()[0])
                first = contacts.rigid_contact_shape0.numpy()[:n] == cube
                p0 = contacts.rigid_contact_point0.numpy()[:n]
                p1 = contacts.rigid_contact_point1.numpy()[:n]
                local = np.where(first[:, None], p0, p1)
                plane = np.where(first[:, None], p1, p0)
                rotation = np.asarray(wp.quat_to_matrix(wp.quat(a, b, c, w))).reshape(3, 3)
                # Intersect the four incident edges with the only finite
                # side they can reach, then independently test the height.
                face = half * np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]])
                side = face @ rotation[0] + offset + 0.4
                clipped = list(face[side >= 0.0])
                for i in range(4):
                    if side[i - 1] * side[i] < 0.0:
                        t = side[i - 1] / (side[i - 1] - side[i])
                        clipped.append(face[i - 1] + t * (face[i] - face[i - 1]))
                polygon = np.array(clipped)
                expected = polygon[polygon @ rotation[2] + height < 0.0]
                test.assertEqual(n, len(expected))
                test.assertTrue(np.all(plane[:, 0] >= -0.4 - 1.0e-6))
                errors = np.linalg.norm(expected[:, None] - local, axis=2)
                np.testing.assert_allclose(errors.min(axis=1), 0.0, atol=1.0e-6)
                np.testing.assert_allclose(local[:, 2], -half, atol=1.0e-6)
                np.testing.assert_allclose(plane[:, 2], 0.05, atol=1.0e-6)
                np.testing.assert_allclose(plane[:, :2], (local @ rotation.T)[:, :2] + [offset, 0.0], atol=1.0e-6)


def test_box_face_admission(test, device):
    """Check box contacts on the static and velocity-dependent gap boundaries."""
    half = 0.02
    # With exactly touching faces the clipping basis must still have a nonzero normal.
    builder = newton.ModelBuilder()
    touching = builder.ShapeConfig(gap=0.05, margin=0.001)
    for z, width, thickness in ((-0.125, 0.5, 0.125), (0.02, half, half)):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), is_kinematic=z < 0.0)
        builder.add_shape_box(body, hx=width, hy=width, hz=thickness, cfg=touching)
    model = builder.finalize(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 4)
    np.testing.assert_allclose(contacts.rigid_contact_normal.numpy()[:4, 2], 1.0, atol=1.0e-6)

    # Collapsed faces represent a segment or point. A thin but
    # nondegenerate face still has four distinct material corners.
    scales = model.shape_scale.numpy().copy()
    for hx, hy, expected in ((0.0, half, 2), (0.0, 0.0, 1), (1.0e-6, half, 4)):
        with test.subTest(hx=hx, hy=hy):
            scales[1, :2] = (hx, hy)
            model.shape_scale.assign(scales)
            pipeline.collide(model.state(), contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertEqual(count, expected)
            points = contacts.rigid_contact_point1.numpy()[:count]
            test.assertEqual(len(np.unique(points, axis=0)), expected)
    scales[1, :2] = (half, half)
    model.shape_scale.assign(scales)

    # A positive gap should still give one row per corner under a small tilt.
    state = model.state()
    poses = state.body_q.numpy().copy()
    poses[1, 2] = 0.024
    poses[1, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.006))
    state.body_q.assign(poses)
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 4)

    # With a partial overhang, the closest corner is still on the support.
    # A positive gap admits it once even though the whole face does not fit.
    poses[1] = (-0.474, 0.0, 0.033, 0.04, 0.15, 0.1, math.sqrt(1.0 - 0.04**2 - 0.15**2 - 0.1**2))
    state.body_q.assign(poses)
    pipeline.collide(state, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 4)
    points = contacts.rigid_contact_point1.numpy()[:4]
    test.assertFalse(np.triu(np.linalg.norm(points[:, None] - points, axis=2) < 1.0e-6, 1).any())

    # Group reduction must stage the same separated witness only once,
    # including when only the two lowest corners are closing fast enough.
    velocities = np.zeros((2, 6), dtype=np.float32)
    velocities[1, 2] = -1.1
    state.body_qd.assign(velocities)
    for extension, height, count in ((None, 0.033, 4), (0.15, 0.133, 2)):
        with test.subTest(speculative_contact_gap_max=extension):
            poses[1, 2] = height
            state.body_q.assign(poses)
            grouped = newton.CollisionPipeline(
                model,
                broad_phase="explicit",
                body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
                speculative_contact_gap_max=extension,
            )
            reduced = grouped.contacts()
            grouped.collide(state, reduced, dt=0.1)
            test.assertEqual(int(reduced.rigid_contact_count.numpy()[0]), count)
            test.assertEqual(grouped.body_pair_reduction_stats()["max_contacts_in"], count)
            points = reduced.rigid_contact_point1.numpy()[:count]
            test.assertFalse(np.triu(np.linalg.norm(points[:, None] - points, axis=2) < 1.0e-6, 1).any())

    # A zero speculative cap and a negative gap still admit penetration.
    model.shape_gap.fill_(-0.0005)
    zero_cap = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
        speculative_contact_gap_max=0.0,
    )
    reduced = zero_cap.contacts()
    tilt = wp.quat(0.04, 0.15, 0.0, math.sqrt(1.0 - 0.04**2 - 0.15**2))
    lowest = wp.quat_rotate(tilt, wp.vec3(half, -half, -half))[2]
    threshold = np.float32(2.0 * (0.001 - 0.0005) - lowest)
    # Sweep float32 neighbors because projection roundoff depends on the device.
    for offset in (*range(17), 1024):
        height = threshold - offset * np.spacing(threshold)
        poses[1] = (0.0, 0.0, height, *tilt)
        state.body_q.assign(poses)
        zero_cap.collide(state, reduced, dt=0.1)
        test.assertLessEqual(int(reduced.rigid_contact_count.numpy()[0]), 1)
    test.assertEqual(int(reduced.rigid_contact_count.numpy()[0]), 1)

    # Bracket the predictive cutoff using the corner's normal velocity in the other shape order.
    builder = newton.ModelBuilder()
    support = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -0.125), wp.quat_identity()), is_kinematic=True)
    body = builder.add_body()
    cfg = builder.ShapeConfig(gap=0.0, margin=0.001)
    builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
    builder.add_shape_box(support, hx=0.5, hy=0.5, hz=0.125, cfg=cfg)
    model = builder.finalize(device)
    state = model.state()
    velocities[body, 4] = -2.0
    state.body_qd.assign(velocities)
    poses = state.body_q.numpy().copy()
    corner = wp.quat_rotate(tilt, wp.vec3(half, -half, -half))
    dt = 1.0 / 240.0
    cutoff = 0.002 - corner[2] + (1.1 - 2.0 * corner[0]) * dt
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", speculative_contact_gap_max=0.15)
    contacts = pipeline.contacts()
    for delta, expected in ((-1.0e-6, 1), (1.0e-6, 0)):
        poses[body] = (0.0, 0.0, cutoff + delta, *tilt)
        state.body_q.assign(poses)
        pipeline.collide(state, contacts, dt=dt)
        test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), expected)


def test_box_finite_features(test, device):
    """Check finite witnesses at a separated corner and near a tie between a face and two edges."""
    # A short but nonzero edge gap has a diagonal closest-point direction.
    # The most separating coordinate axis only bounds the distance.
    for swap in (False, True):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(gap=0.0, margin=5.0e-4)
        corner = wp.vec3(9.0 + 2.0**-18, 9.0 + 2.0**-19, 0.0)
        body = builder.add_body(xform=wp.transform(corner, wp.quat_identity()))
        for support in (swap, not swap):
            size = 8.0 if support else 1.0
            builder.add_shape_box(-1 if support else body, hx=size, hy=size, hz=1.0, cfg=cfg)
        model = builder.finalize(device)
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
        n = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(n, 0)
        normal = np.array([2.0, 1.0, 0.0]) / math.sqrt(5.0)
        np.testing.assert_allclose(
            contacts.rigid_contact_normal.numpy()[:n], np.tile(normal if swap else -normal, (n, 1)), atol=1.0e-6
        )

        # With no margin, a gap above the largest axis bound but below
        # the true diagonal distance must reject both witnesses.
        model.shape_margin.zero_()
        model.shape_gap.fill_(0.5 * 2.1 * 2.0**-19)
        pipeline.collide(model.state(), contacts)
        test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)

    # The x face and a crossed-edge axis (1, 1, 0) / sqrt(2) differ
    # in depth by 2 um. A portal can return the latter direction even
    # though the former has smaller depth. Check every witness, since
    # a correct deepest corner can hide a spurious interior contact.
    half = 0.1
    depth = 0.012
    rotation = wp.normalize(wp.quat(0.0, 1.0, 1.0, 2.0))
    corner = wp.quat_rotate(rotation, wp.vec3(half, -half, half))
    inset = math.sqrt(2.0) * (depth + 2.0e-6) - depth
    position = wp.vec3(half - depth, half - inset, 0.0) + corner
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=0.0)
    for swap in (False, True):
        with test.subTest(near_tie=True, swap=swap):
            builder = newton.ModelBuilder()
            body = builder.add_body(xform=wp.transform(position, rotation))
            for support in (swap, not swap):
                builder.add_shape_box(-1 if support else body, hx=half, hy=half, hz=half, cfg=cfg)
            model = builder.finalize(device)
            pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            n = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(n, 0)
            p0 = contacts.rigid_contact_point0.numpy()[:n]
            p1 = contacts.rigid_contact_point1.numpy()[:n]
            for points in (p0, p1):
                np.testing.assert_allclose(np.max(np.abs(points), axis=1), half, atol=1.0e-5)
            support_first = contacts.rigid_contact_shape0.numpy()[:n] == int(not swap)
            support = np.where(support_first[:, None], p0, p1)
            local = np.where(support_first[:, None], p1, p0)
            world = local @ np.asarray(wp.quat_to_matrix(rotation)).reshape(3, 3).T + np.asarray(position)
            normal = contacts.rigid_contact_normal.numpy()[:n] * np.where(support_first, 1.0, -1.0)[:, None]
            depths = ((support - world) * normal).sum(axis=1)
            test.assertAlmostEqual(float(depths.max()), _box_minimum_depth(half, rotation, position), delta=1.0e-5)


add_function_test(
    TestConvexContactWitness, "test_box_face_admission", test_box_face_admission, devices=get_test_devices()
)
add_function_test(
    TestConvexContactWitness, "test_box_finite_features", test_box_finite_features, devices=get_test_devices()
)
add_function_test(
    TestConvexContactWitness, "test_box_incident_face", test_box_incident_face, devices=get_test_devices()
)


def test_convex_contact_witness_swapped(test, device):
    """Preserve surface membership when the two convex hulls are inserted in reverse order."""
    test_convex_contact_witness(test, device, swap=True)
    # Margins remove the inflation, so the raycast must certify its first
    # candidate even when it ties the fallback ray's depth.
    test_convex_contact_witness(test, device, swap=True, margin=0.0001)


add_function_test(
    TestConvexContactWitness,
    "test_convex_contact_witness_swapped",
    test_convex_contact_witness_swapped,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
