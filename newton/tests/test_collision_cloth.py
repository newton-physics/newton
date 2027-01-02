# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import os
import tracemalloc
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp
import warp.examples

import newton
from newton import Mesh
from newton._src.geometry.kernels import (
    init_triangle_collision_data_kernel,
    triangle_closest_point,
    triangle_closest_point_barycentric,
    vertex_adjacent_to_triangle,
)
from newton._src.geometry.tri_mesh_collision import (
    TriMeshCollisionDetector,
    _as_numpy,
    _broadcast_replicated_csr,
    _compute_vertex_n_ring_sets,
    build_edge_n_ring_edge_collision_filter,
    build_tri_mesh_collision_info,
    build_vertex_n_ring_tris_collision_filter,
    leq_n_ring_vertices,
    one_ring_vertices,
    set_to_csr,
)
from newton._src.solvers.vbd.particle_vbd_kernels import (
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    accumulate_self_contact_force_and_hessian,
)
from newton._src.utils.mesh import MeshAdjacency
from newton.solvers import SolverVBD
from newton.tests.unittest_utils import (
    add_function_test,
    assert_np_equal,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)


@wp.kernel
def eval_triangles_contact(
    num_particles: int,  # size of particles
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    indices: wp.array2d[int],
    materials: wp.array2d[float],
    particle_radius: wp.array[float],
    f: wp.array[wp.vec3],
):
    tid = wp.tid()
    face_no = tid // num_particles  # which face
    particle_no = tid % num_particles  # which particle

    # k_mu = materials[face_no, 0]
    # k_lambda = materials[face_no, 1]
    # k_damp = materials[face_no, 2]
    # k_drag = materials[face_no, 3]
    # k_lift = materials[face_no, 4]

    # at the moment, just one particle
    pos = x[particle_no]

    i = indices[face_no, 0]
    j = indices[face_no, 1]
    k = indices[face_no, 2]

    if i == particle_no or j == particle_no or k == particle_no:
        return

    p = x[i]  # point zero
    q = x[j]  # point one
    r = x[k]  # point two

    # vp = v[i] # vel zero
    # vq = v[j] # vel one
    # vr = v[k] # vel two

    # qp = q-p # barycentric coordinates (centered at p)
    # rp = r-p

    bary = triangle_closest_point_barycentric(p, q, r, pos)
    closest = p * bary[0] + q * bary[1] + r * bary[2]

    diff = pos - closest
    dist = wp.dot(diff, diff)
    n = wp.normalize(diff)
    c = wp.min(dist - particle_radius[particle_no], 0.0)  # 0 unless within particle's contact radius
    # c = wp.leaky_min(dot(n, x0)-0.01, 0.0, 0.0)
    fn = n * c * 1e5

    wp.atomic_sub(f, particle_no, fn)

    # # apply forces (could do - f / 3 here)
    wp.atomic_add(f, i, fn * bary[0])
    wp.atomic_add(f, j, fn * bary[1])
    wp.atomic_add(f, k, fn * bary[2])


@wp.kernel
def vertex_triangle_collision_detection_brute_force(
    query_radius: float,
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    vertex_colliding_triangles: wp.array[wp.int32],
    vertex_colliding_triangles_count: wp.array[wp.int32],
    vertex_colliding_triangles_offsets: wp.array[wp.int32],
    vertex_colliding_triangles_buffer_size: wp.array[wp.int32],
    vertex_colliding_triangles_min_dist: wp.array[float],
    triangle_colliding_vertices: wp.array[wp.int32],
    triangle_colliding_vertices_count: wp.array[wp.int32],
    triangle_colliding_vertices_buffer_offsets: wp.array[wp.int32],
    triangle_colliding_vertices_buffer_sizes: wp.array[wp.int32],
    triangle_colliding_vertices_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    v_index = wp.tid()
    v = pos[v_index]

    vertex_num_collisions = wp.int32(0)
    min_dis_to_tris = query_radius
    for tri_index in range(tri_indices.shape[0]):
        t1 = tri_indices[tri_index, 0]
        t2 = tri_indices[tri_index, 1]
        t3 = tri_indices[tri_index, 2]
        if vertex_adjacent_to_triangle(v_index, t1, t2, t3):
            continue

        u1 = pos[t1]
        u2 = pos[t2]
        u3 = pos[t3]

        closest_p, _bary, _feature_type = triangle_closest_point(u1, u2, u3, v)

        dis = wp.length(closest_p - v)

        if dis < query_radius:
            vertex_num_collisions = vertex_num_collisions + 1
            min_dis_to_tris = wp.min(dis, min_dis_to_tris)

            wp.atomic_add(triangle_colliding_vertices_count, tri_index, 1)
            wp.atomic_min(triangle_colliding_vertices_min_dist, tri_index, dis)

    vertex_colliding_triangles_count[v_index] = vertex_num_collisions
    vertex_colliding_triangles_min_dist[v_index] = min_dis_to_tris


@wp.kernel
def vertex_triangle_collision_detection_brute_force_no_triangle_buffers(
    query_radius: float,
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    vertex_colliding_triangles: wp.array[wp.int32],
    vertex_colliding_triangles_count: wp.array[wp.int32],
    vertex_colliding_triangles_offsets: wp.array[wp.int32],
    vertex_colliding_triangles_buffer_size: wp.array[wp.int32],
    vertex_colliding_triangles_min_dist: wp.array[float],
    triangle_colliding_vertices_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    v_index = wp.tid()
    v = pos[v_index]

    vertex_num_collisions = wp.int32(0)
    min_dis_to_tris = query_radius
    for tri_index in range(tri_indices.shape[0]):
        t1 = tri_indices[tri_index, 0]
        t2 = tri_indices[tri_index, 1]
        t3 = tri_indices[tri_index, 2]
        if vertex_adjacent_to_triangle(v_index, t1, t2, t3):
            continue

        u1 = pos[t1]
        u2 = pos[t2]
        u3 = pos[t3]

        closest_p, _bary, _feature_type = triangle_closest_point(u1, u2, u3, v)

        dis = wp.length(closest_p - v)

        if dis < query_radius:
            vertex_num_collisions = vertex_num_collisions + 1
            min_dis_to_tris = wp.min(dis, min_dis_to_tris)

            wp.atomic_min(triangle_colliding_vertices_min_dist, tri_index, dis)

    vertex_colliding_triangles_count[v_index] = vertex_num_collisions
    vertex_colliding_triangles_min_dist[v_index] = min_dis_to_tris


@wp.kernel
def validate_vertex_collisions(
    query_radius: float,
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    vertex_colliding_triangles: wp.array[wp.int32],
    vertex_colliding_triangles_count: wp.array[wp.int32],
    vertex_colliding_triangles_offsets: wp.array[wp.int32],
    vertex_colliding_triangles_buffer_size: wp.array[wp.int32],
    vertex_colliding_triangles_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    v_index = wp.tid()
    v = pos[v_index]

    num_cols = vertex_colliding_triangles_count[v_index]
    offset = vertex_colliding_triangles_offsets[v_index]
    min_dis = vertex_colliding_triangles_min_dist[v_index]
    for col in range(vertex_colliding_triangles_buffer_size[v_index]):
        vertex_index = vertex_colliding_triangles[2 * (offset + col)]
        tri_index = vertex_colliding_triangles[2 * (offset + col) + 1]
        if col < num_cols:
            t1 = tri_indices[tri_index, 0]
            t2 = tri_indices[tri_index, 1]
            t3 = tri_indices[tri_index, 2]
            # wp.expect_eq(vertex_on_triangle(v_index, t1, t2, t3), False)

            u1 = pos[t1]
            u2 = pos[t2]
            u3 = pos[t3]

            closest_p, _bary, _feature_type = triangle_closest_point(u1, u2, u3, v)
            dis = wp.length(closest_p - v)
            wp.expect_eq(dis < query_radius, True)
            wp.expect_eq(dis >= min_dis, True)
            wp.expect_eq(v_index == vertex_colliding_triangles[2 * (offset + col)], True)

            # wp.printf("vertex %d, offset %d, num cols %d, colliding with triangle: %d, dis: %f\n",
            #           v_index, offset, num_cols, tri_index, dis)
        else:
            wp.expect_eq(vertex_index == -1, True)
            wp.expect_eq(tri_index == -1, True)


@wp.kernel
def validate_triangle_collisions(
    query_radius: float,
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    triangle_colliding_vertices: wp.array[wp.int32],
    triangle_colliding_vertices_count: wp.array[wp.int32],
    triangle_colliding_vertices_buffer_offsets: wp.array[wp.int32],
    triangle_colliding_vertices_buffer_sizes: wp.array[wp.int32],
    triangle_colliding_vertices_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    tri_index = wp.tid()

    t1 = tri_indices[tri_index, 0]
    t2 = tri_indices[tri_index, 1]
    t3 = tri_indices[tri_index, 2]
    # wp.expect_eq(vertex_on_triangle(v_index, t1, t2, t3), False)

    u1 = pos[t1]
    u2 = pos[t2]
    u3 = pos[t3]

    num_cols = triangle_colliding_vertices_count[tri_index]
    offset = triangle_colliding_vertices_buffer_offsets[tri_index]
    min_dis = triangle_colliding_vertices_min_dist[tri_index]
    for col in range(wp.min(num_cols, triangle_colliding_vertices_buffer_sizes[tri_index])):
        v_index = triangle_colliding_vertices[offset + col]
        v = pos[v_index]

        closest_p, _bary, _feature_type = triangle_closest_point(u1, u2, u3, v)
        dis = wp.length(closest_p - v)
        wp.expect_eq(dis < query_radius, True)
        wp.expect_eq(dis >= min_dis, True)

        # wp.printf("vertex %d, offset %d, num cols %d, colliding with triangle: %d, dis: %f\n",
        #           v_index, offset, num_cols, tri_index, dis)


@wp.kernel
def edge_edge_collision_detection_brute_force(
    query_radius: float,
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_colliding_edges_offsets: wp.array[wp.int32],
    edge_colliding_edges_buffer_sizes: wp.array[wp.int32],
    edge_edge_parallel_epsilon: float,
    # outputs
    edge_colliding_edges: wp.array[wp.int32],
    edge_colliding_edges_count: wp.array[wp.int32],
    edge_colliding_edges_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    e_index = wp.tid()

    e0_v0 = edge_indices[e_index, 2]
    e0_v1 = edge_indices[e_index, 3]

    e0_v0_pos = pos[e0_v0]
    e0_v1_pos = pos[e0_v1]

    min_dis_to_edges = query_radius
    edge_num_collisions = wp.int32(0)
    for e1_index in range(edge_indices.shape[0]):
        e1_v0 = edge_indices[e1_index, 2]
        e1_v1 = edge_indices[e1_index, 3]

        if e0_v0 == e1_v0 or e0_v0 == e1_v1 or e0_v1 == e1_v0 or e0_v1 == e1_v1:
            continue

        e1_v0_pos = pos[e1_v0]
        e1_v1_pos = pos[e1_v1]

        std = wp.closest_point_edge_edge(e0_v0_pos, e0_v1_pos, e1_v0_pos, e1_v1_pos, edge_edge_parallel_epsilon)
        dist = std[2]

        if dist < query_radius:
            edge_buffer_offset = edge_colliding_edges_offsets[e_index]
            edge_buffer_size = edge_colliding_edges_offsets[e_index + 1] - edge_buffer_offset

            # record e-e collision to e0, and leave e1; e1 will detect this collision from its own thread
            min_dis_to_edges = wp.min(min_dis_to_edges, dist)
            if edge_num_collisions < edge_buffer_size:
                edge_colliding_edges[edge_buffer_offset + edge_num_collisions] = e1_index
            else:
                resize_flags[1] = 1

            edge_num_collisions = edge_num_collisions + 1

    edge_colliding_edges_count[e_index] = edge_num_collisions
    edge_colliding_edges_min_dist[e_index] = min_dis_to_edges


@wp.kernel
def validate_edge_collisions(
    query_radius: float,
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_colliding_edges_offsets: wp.array[wp.int32],
    edge_colliding_edges_buffer_sizes: wp.array[wp.int32],
    edge_edge_parallel_epsilon: float,
    # outputs
    edge_colliding_edges: wp.array[wp.int32],
    edge_colliding_edges_count: wp.array[wp.int32],
    edge_colliding_edges_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    e0_index = wp.tid()

    e0_v0 = edge_indices[e0_index, 2]
    e0_v1 = edge_indices[e0_index, 3]

    e0_v0_pos = pos[e0_v0]
    e0_v1_pos = pos[e0_v1]

    num_cols = edge_colliding_edges_count[e0_index]
    offset = edge_colliding_edges_offsets[e0_index]
    min_dist = edge_colliding_edges_min_dist[e0_index]
    for col in range(edge_colliding_edges_buffer_sizes[e0_index]):
        e1_index = edge_colliding_edges[2 * (offset + col) + 1]

        if col < num_cols:
            e1_v0 = edge_indices[e1_index, 2]
            e1_v1 = edge_indices[e1_index, 3]

            if e0_v0 == e1_v0 or e0_v0 == e1_v1 or e0_v1 == e1_v0 or e0_v1 == e1_v1:
                wp.expect_eq(False, True)

            e1_v0_pos = pos[e1_v0]
            e1_v1_pos = pos[e1_v1]

            st = wp.closest_point_edge_edge(e0_v0_pos, e0_v1_pos, e1_v0_pos, e1_v1_pos, edge_edge_parallel_epsilon)
            s = st[0]
            t = st[1]
            c1 = e0_v0_pos + (e0_v1_pos - e0_v0_pos) * s
            c2 = e1_v0_pos + (e1_v1_pos - e1_v0_pos) * t

            dist = wp.length(c2 - c1)

            wp.expect_eq(dist >= min_dist * 0.999, True)
            wp.expect_eq(e0_index == edge_colliding_edges[2 * (offset + col)], True)
        else:
            wp.expect_eq(e1_index == -1, True)
            wp.expect_eq(edge_colliding_edges[2 * (offset + col)] == -1, True)


def init_model(vs, fs, device, record_triangle_contacting_vertices=True, color=False):
    vertices = [wp.vec3(v) for v in vs]

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 200.0, 0.0),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
        scale=1.0,
        vertices=vertices,
        indices=fs,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.02,
        tri_ke=0,
        tri_ka=0,
        tri_kd=0,
    )

    if color:
        builder.color()

    model = builder.finalize(device=device)

    collision_detector = TriMeshCollisionDetector(
        model=model,
        record_triangle_contacting_vertices=record_triangle_contacting_vertices,
        init_collision_info=True,
    )

    return model, collision_detector


def init_multiworld_model(
    vs, fs, device, world_count=2, record_triangle_contacting_vertices=True, collision_buffer_pre_alloc=8
):
    vertices = [wp.vec3(v) for v in vs]

    world_builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    world_builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 200.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=vertices,
        indices=fs,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.02,
        tri_ke=0,
        tri_ka=0,
        tri_kd=0,
    )

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    for _ in range(world_count):
        builder.add_world(world_builder)

    model = builder.finalize(device=device)
    collision_detector = TriMeshCollisionDetector(
        model=model,
        record_triangle_contacting_vertices=record_triangle_contacting_vertices,
        init_collision_info=True,
        vertex_collision_buffer_pre_alloc=collision_buffer_pre_alloc,
        triangle_collision_buffer_pre_alloc=collision_buffer_pre_alloc,
        edge_collision_buffer_pre_alloc=collision_buffer_pre_alloc,
    )

    return model, collision_detector


def init_global_multiworld_model(
    vs, fs, device, world_count=2, record_triangle_contacting_vertices=True, collision_buffer_pre_alloc=8
):
    vertices = [wp.vec3(v) for v in vs]

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 200.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=vertices,
        indices=fs,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.02,
        tri_ke=0,
        tri_ka=0,
        tri_kd=0,
    )

    world_builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    world_builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 200.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=vertices,
        indices=fs,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.02,
        tri_ke=0,
        tri_ka=0,
        tri_kd=0,
    )
    for _ in range(world_count):
        builder.add_world(world_builder)

    model = builder.finalize(device=device)
    collision_detector = TriMeshCollisionDetector(
        model=model,
        record_triangle_contacting_vertices=record_triangle_contacting_vertices,
        init_collision_info=True,
        vertex_collision_buffer_pre_alloc=collision_buffer_pre_alloc,
        triangle_collision_buffer_pre_alloc=collision_buffer_pre_alloc,
        edge_collision_buffer_pre_alloc=collision_buffer_pre_alloc,
    )

    return model, collision_detector


def _compatible_worlds(world_a, world_b):
    return world_a == world_b or world_a < 0 or world_b < 0


def _assert_vertex_triangle_worlds_compatible(test, model, collision_detector, require_local_global=False):
    particle_world = model.particle_world.numpy()
    tri_indices = model.tri_indices.numpy()
    collisions = collision_detector.vertex_colliding_triangles.numpy()
    counts = collision_detector.vertex_colliding_triangles_count.numpy()
    offsets = collision_detector.vertex_colliding_triangles_offsets.numpy()

    saw_local_global = False
    total_count = 0
    for vertex_index in range(model.particle_count):
        vertex_world = particle_world[vertex_index]
        buffer_size = int(offsets[vertex_index + 1] - offsets[vertex_index])
        test.assertLessEqual(int(counts[vertex_index]), buffer_size)
        for collision_index in range(int(counts[vertex_index])):
            offset = 2 * (int(offsets[vertex_index]) + collision_index)
            recorded_vertex = int(collisions[offset])
            tri_index = int(collisions[offset + 1])
            tri_world = particle_world[int(tri_indices[tri_index, 0])]

            total_count += 1
            test.assertEqual(recorded_vertex, vertex_index)
            test.assertTrue(_compatible_worlds(vertex_world, tri_world))
            saw_local_global = saw_local_global or (vertex_world >= 0 and tri_world < 0)

    test.assertGreater(total_count, 0)
    if require_local_global:
        test.assertTrue(saw_local_global)


def _assert_edge_edge_worlds_compatible(test, model, collision_detector, require_local_global=False):
    particle_world = model.particle_world.numpy()
    edge_indices = model.edge_indices.numpy()
    collisions = collision_detector.edge_colliding_edges.numpy()
    counts = collision_detector.edge_colliding_edges_count.numpy()
    offsets = collision_detector.edge_colliding_edges_offsets.numpy()

    saw_local_global = False
    total_count = 0
    for edge_index in range(model.edge_count):
        edge_world = particle_world[int(edge_indices[edge_index, 2])]
        buffer_size = int(offsets[edge_index + 1] - offsets[edge_index])
        test.assertLessEqual(int(counts[edge_index]), buffer_size)
        for collision_index in range(int(counts[edge_index])):
            offset = 2 * (int(offsets[edge_index]) + collision_index)
            recorded_edge = int(collisions[offset])
            colliding_edge = int(collisions[offset + 1])
            colliding_world = particle_world[int(edge_indices[colliding_edge, 2])]

            total_count += 1
            test.assertEqual(recorded_edge, edge_index)
            test.assertTrue(_compatible_worlds(edge_world, colliding_world))
            saw_local_global = saw_local_global or (edge_world >= 0 and colliding_world < 0)

    test.assertGreater(total_count, 0)
    if require_local_global:
        test.assertTrue(saw_local_global)


def get_data():
    from pxr import Usd, UsdGeom

    usd_stage = Usd.Stage.Open(os.path.join(warp.examples.get_asset_directory(), "bunny.usd"))
    usd_geom = UsdGeom.Mesh(usd_stage.GetPrimAtPath("/root/bunny"))

    vertices = np.array(usd_geom.GetPointsAttr().Get())
    faces = np.array(usd_geom.GetFaceVertexIndicesAttr().Get())

    return vertices, faces


@requires("pxr.Usd")
def test_vertex_triangle_collision(test, device):
    vertices, faces = get_data()

    # record triangle contacting vertices
    model, collision_detector = init_model(vertices, faces, device)

    rs = [1e-2, 2e-2, 5e-2, 1e-1]

    for query_radius in rs:
        collision_detector.vertex_triangle_collision_detection(query_radius)
        vertex_colliding_triangles_count_1 = collision_detector.vertex_colliding_triangles_count.numpy().copy()
        vertex_min_dis_1 = collision_detector.vertex_colliding_triangles_min_dist.numpy().copy()

        triangle_colliding_vertices_count_1 = collision_detector.triangle_colliding_vertices_count.numpy().copy()
        triangle_min_dis_1 = collision_detector.triangle_colliding_vertices_min_dist.numpy().copy()

        wp.launch(
            kernel=validate_vertex_collisions,
            inputs=[
                query_radius,
                collision_detector.bvh_tris.id,
                collision_detector.model.particle_q,
                collision_detector.model.tri_indices,
                collision_detector.vertex_colliding_triangles,
                collision_detector.vertex_colliding_triangles_count,
                collision_detector.vertex_colliding_triangles_offsets,
                collision_detector.vertex_colliding_triangles_buffer_sizes,
                collision_detector.vertex_colliding_triangles_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.particle_count,
            device=device,
        )

        wp.launch(
            kernel=validate_triangle_collisions,
            inputs=[
                query_radius,
                collision_detector.bvh_tris.id,
                collision_detector.model.particle_q,
                collision_detector.model.tri_indices,
                collision_detector.triangle_colliding_vertices,
                collision_detector.triangle_colliding_vertices_count,
                collision_detector.triangle_colliding_vertices_offsets,
                collision_detector.triangle_colliding_vertices_buffer_sizes,
                collision_detector.triangle_colliding_vertices_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.tri_count,
            device=model.device,
        )

        wp.launch(
            kernel=init_triangle_collision_data_kernel,
            inputs=[
                query_radius,
                collision_detector.triangle_colliding_vertices_count,
                collision_detector.triangle_colliding_vertices_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.tri_count,
            device=model.device,
        )

        wp.launch(
            kernel=vertex_triangle_collision_detection_brute_force,
            inputs=[
                query_radius,
                collision_detector.bvh_tris.id,
                collision_detector.model.particle_q,
                collision_detector.model.tri_indices,
                collision_detector.vertex_colliding_triangles,
                collision_detector.vertex_colliding_triangles_count,
                collision_detector.vertex_colliding_triangles_offsets,
                collision_detector.vertex_colliding_triangles_buffer_sizes,
                collision_detector.vertex_colliding_triangles_min_dist,
                collision_detector.triangle_colliding_vertices,
                collision_detector.triangle_colliding_vertices_count,
                collision_detector.triangle_colliding_vertices_offsets,
                collision_detector.triangle_colliding_vertices_buffer_sizes,
                collision_detector.triangle_colliding_vertices_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.particle_count,
            device=model.device,
        )

        vertex_colliding_triangles_count_2 = collision_detector.vertex_colliding_triangles_count.numpy()
        vertex_min_dis_2 = collision_detector.vertex_colliding_triangles_min_dist.numpy()

        triangle_colliding_vertices_count_2 = collision_detector.triangle_colliding_vertices_count.numpy()
        triangle_min_dis_2 = collision_detector.triangle_colliding_vertices_min_dist.numpy()

        assert_np_equal(vertex_colliding_triangles_count_2, vertex_colliding_triangles_count_1)
        assert_np_equal(triangle_min_dis_2, triangle_min_dis_1)
        assert_np_equal(triangle_colliding_vertices_count_2, triangle_colliding_vertices_count_1)
        assert_np_equal(vertex_min_dis_2, vertex_min_dis_1)

        model, collision_detector = init_model(vertices, faces, device)

        rs = [1e-2, 2e-2, 5e-2, 1e-1]

    for query_radius in rs:
        collision_detector.vertex_triangle_collision_detection(query_radius)
        vertex_colliding_triangles_count_1 = collision_detector.vertex_colliding_triangles_count.numpy().copy()
        vertex_min_dis_1 = collision_detector.vertex_colliding_triangles_min_dist.numpy().copy()

        triangle_min_dis_1 = collision_detector.triangle_colliding_vertices_min_dist.numpy().copy()

        wp.launch(
            kernel=validate_vertex_collisions,
            inputs=[
                query_radius,
                collision_detector.bvh_tris.id,
                collision_detector.model.particle_q,
                collision_detector.model.tri_indices,
                collision_detector.vertex_colliding_triangles,
                collision_detector.vertex_colliding_triangles_count,
                collision_detector.vertex_colliding_triangles_offsets,
                collision_detector.vertex_colliding_triangles_buffer_sizes,
                collision_detector.vertex_colliding_triangles_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.particle_count,
            device=device,
        )

        wp.launch(
            kernel=vertex_triangle_collision_detection_brute_force_no_triangle_buffers,
            inputs=[
                query_radius,
                collision_detector.bvh_tris.id,
                collision_detector.model.particle_q,
                collision_detector.model.tri_indices,
                collision_detector.vertex_colliding_triangles,
                collision_detector.vertex_colliding_triangles_count,
                collision_detector.vertex_colliding_triangles_offsets,
                collision_detector.vertex_colliding_triangles_buffer_sizes,
                collision_detector.vertex_colliding_triangles_min_dist,
                collision_detector.triangle_colliding_vertices_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.particle_count,
            device=model.device,
        )

        vertex_colliding_triangles_count_2 = collision_detector.vertex_colliding_triangles_count.numpy()
        vertex_min_dis_2 = collision_detector.vertex_colliding_triangles_min_dist.numpy()
        triangle_min_dis_2 = collision_detector.triangle_colliding_vertices_min_dist.numpy()

        assert_np_equal(vertex_colliding_triangles_count_2, vertex_colliding_triangles_count_1)
        assert_np_equal(triangle_min_dis_2, triangle_min_dis_1)
        assert_np_equal(vertex_min_dis_2, vertex_min_dis_1)


@requires("pxr.Usd")
def test_edge_edge_collision(test, device):
    vertices, faces = get_data()

    model, collision_detector = init_model(vertices, faces, device)

    rs = [1e-2, 2e-2, 5e-2, 1e-1]
    edge_edge_parallel_epsilon = collision_detector.edge_edge_parallel_epsilon

    for query_radius in rs:
        collision_detector.edge_edge_collision_detection(query_radius)
        edge_colliding_edges_count_1 = collision_detector.edge_colliding_edges_count.numpy().copy()
        edge_min_dist_1 = collision_detector.edge_colliding_edges_min_dist.numpy().copy()

        wp.launch(
            kernel=validate_edge_collisions,
            inputs=[
                query_radius,
                collision_detector.bvh_edges.id,
                collision_detector.model.particle_q,
                collision_detector.model.edge_indices,
                collision_detector.edge_colliding_edges_offsets,
                collision_detector.edge_colliding_edges_buffer_sizes,
                edge_edge_parallel_epsilon,
            ],
            outputs=[
                collision_detector.edge_colliding_edges,
                collision_detector.edge_colliding_edges_count,
                collision_detector.edge_colliding_edges_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.edge_count,
            device=device,
        )

        wp.launch(
            kernel=edge_edge_collision_detection_brute_force,
            inputs=[
                query_radius,
                collision_detector.bvh_edges.id,
                collision_detector.model.particle_q,
                collision_detector.model.edge_indices,
                collision_detector.edge_colliding_edges_offsets,
                collision_detector.edge_colliding_edges_buffer_sizes,
                edge_edge_parallel_epsilon,
            ],
            outputs=[
                collision_detector.edge_colliding_edges,
                collision_detector.edge_colliding_edges_count,
                collision_detector.edge_colliding_edges_min_dist,
                collision_detector.resize_flags,
            ],
            dim=model.edge_count,
            device=device,
        )

        edge_colliding_edges_count_2 = collision_detector.edge_colliding_edges_count.numpy()
        edge_min_dist_2 = collision_detector.edge_colliding_edges_min_dist.numpy()

        assert_np_equal(edge_colliding_edges_count_2, edge_colliding_edges_count_1)
        assert_np_equal(edge_min_dist_1, edge_min_dist_2)


def test_particle_collision(test, device):
    contact_radius = 1.23
    builder1 = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder1.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=100,
        dim_y=100,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.1,
        particle_radius=contact_radius,
    )

    cloth_grid = builder1.finalize(device=device)
    cloth_grid_particle_radius = cloth_grid.particle_radius.numpy()
    assert_np_equal(cloth_grid_particle_radius, np.full(cloth_grid_particle_radius.shape, contact_radius), tol=1e-5)

    vertices = [
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ]
    vertices = [wp.vec3(v) for v in vertices]
    faces = [0, 1, 2, 3, 4, 5]

    builder2 = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder2.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
        scale=1.0,
        vertices=vertices,
        indices=faces,
        tri_ke=1e4,
        tri_ka=1e4,
        tri_kd=1e-5,
        edge_ke=10,
        edge_kd=0.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.1,
        particle_radius=contact_radius,
    )
    cloth_mesh = builder2.finalize(device=device)
    cloth_mesh_particle_radius = cloth_mesh.particle_radius.numpy()
    assert_np_equal(cloth_mesh_particle_radius, np.full(cloth_mesh_particle_radius.shape, contact_radius), tol=1e-5)

    state = cloth_mesh.state()
    particle_f = wp.zeros_like(state.particle_q)
    wp.launch(
        kernel=eval_triangles_contact,
        dim=cloth_mesh.tri_count * cloth_mesh.particle_count,
        inputs=[
            cloth_mesh.particle_count,
            state.particle_q,
            state.particle_qd,
            cloth_mesh.tri_indices,
            cloth_mesh.tri_materials,
            cloth_mesh.particle_radius,
        ],
        outputs=[particle_f],
        device=device,
    )
    test.assertTrue((np.linalg.norm(particle_f.numpy(), axis=1) != 0).all())

    builder3 = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder3.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.0),
        scale=1.0,
        vertices=vertices,
        indices=faces,
        tri_ke=1e4,
        tri_ka=1e4,
        tri_kd=1e-5,
        edge_ke=10,
        edge_kd=0.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.1,
        particle_radius=0.5,
    )
    cloth_mesh_2 = builder3.finalize(device=device)
    cloth_mesh_2_particle_radius = cloth_mesh_2.particle_radius.numpy()
    assert_np_equal(cloth_mesh_2_particle_radius, np.full(cloth_mesh_2_particle_radius.shape, 0.5), tol=1e-5)

    state_2 = cloth_mesh_2.state()
    particle_f_2 = wp.zeros_like(cloth_mesh_2.particle_q)
    wp.launch(
        kernel=eval_triangles_contact,
        dim=cloth_mesh_2.tri_count * cloth_mesh_2.particle_count,
        inputs=[
            cloth_mesh_2.particle_count,
            state_2.particle_q,
            state_2.particle_qd,
            cloth_mesh_2.tri_indices,
            cloth_mesh_2.tri_materials,
            cloth_mesh_2.particle_radius,
        ],
        outputs=[particle_f_2],
        device=device,
    )
    test.assertTrue((np.linalg.norm(particle_f_2.numpy(), axis=1) == 0).all())


def test_mesh_ground_collision_index(test, device):
    # create a mesh with 1 triangle for testing
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 2.0, 0.0],
        ]
    )
    mesh = Mesh(vertices=vertices, indices=[0, 1, 2])
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)

    # Set large contact margin to ensure all mesh vertices will be within the contact margin
    # Must be set BEFORE adding shapes
    builder.rigid_gap = 2.0

    # create body with nonzero mass to ensure it is not static
    # and contact points will be computed
    b = builder.add_body(mass=1.0)
    builder.add_shape_mesh(
        body=b,
        mesh=mesh,
    )
    # add another mesh that is not in contact
    b2 = builder.add_body(mass=1.0, xform=wp.transform((0.0, 10.0, 0.0), wp.quat_identity()))
    builder.add_shape_mesh(
        body=b2,
        mesh=mesh,
    )
    builder.add_ground_plane()

    model = builder.finalize(device=device)
    test.assertEqual(model.shape_contact_pair_count, 3)
    state = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state, contacts)
    contact_count = contacts.rigid_contact_count.numpy()[0]
    # CPU gets 3 contacts (no reduction), CUDA may get more with reduction
    test.assertTrue(contact_count >= 3, f"Expected at least 3 contacts, got {contact_count}")
    # Normals must point along Y (sign is implementation-defined; consistency matters for stability)
    normals = contacts.rigid_contact_normal.numpy()[:contact_count]
    test.assertTrue(np.allclose(np.abs(normals[:, 1]), 1.0, atol=1e-6))
    test.assertTrue(np.allclose(normals[:, 0], 0.0, atol=1e-6))
    test.assertTrue(np.allclose(normals[:, 2], 0.0, atol=1e-6))


def test_vertex_triangle_collision_same_world_detected(test, device):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 0.01],
            [1.2, 0.2, 0.01],
            [0.2, 1.2, 0.01],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    model, collision_detector = init_model(vertices, faces, device)

    collision_detector.vertex_triangle_collision_detection(0.05)

    # One vertex (v3, inside triangle 0 and 0.01 away in z) lies within the 0.05 margin of the
    # other triangle; no other vertex/triangle pair does, so the detection count is exactly 1.
    test.assertEqual(np.sum(collision_detector.vertex_colliding_triangles_count.numpy()), 1)
    test.assertEqual(model.world_count, 1)


def test_vertex_triangle_collision_same_world_in_multiworld_detected(test, device):
    # Same-world vertex-triangle collision inside a multi-world model: exercises the *initial*
    # grouped-BVH build path (world_count > 1) for a positive detection. The single-world test
    # above does not cover it, so a regression that drops same-world candidates on the initial
    # grouped build (before rebuild()) would otherwise go unnoticed here.
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 0.01],
            [1.2, 0.2, 0.01],
            [0.2, 1.2, 0.01],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    model, collision_detector = init_multiworld_model(vertices, faces, device)

    collision_detector.vertex_triangle_collision_detection(0.05)

    # Two isolated worlds, each the single-world geometry above (1 collision), so the total is 2.
    test.assertEqual(np.sum(collision_detector.vertex_colliding_triangles_count.numpy()), 2)
    test.assertEqual(model.world_count, 2)
    _assert_vertex_triangle_worlds_compatible(test, model, collision_detector)


def test_vertex_triangle_collision_cross_world_rejected(test, device):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = [0, 1, 2]
    model, collision_detector = init_multiworld_model(vertices, faces, device)

    collision_detector.vertex_triangle_collision_detection(0.05)

    test.assertEqual(np.sum(collision_detector.vertex_colliding_triangles_count.numpy()), 0)
    test.assertEqual(model.world_count, 2)


def test_edge_edge_collision_same_world_detected(test, device):
    """Detect the same crossing pairs at meter and millimeter scales."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, -0.1, 0.0],
            [0.5, 0.1, 0.0],
            [0.6, 0.0, 0.0],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    model, collision_detector = init_model(vertices, faces, device)

    collision_detector.edge_edge_collision_detection(0.05)

    # Fixed crossing-edge geometry yields a deterministic 6 edge-edge collisions (counted from
    # both edges of each colliding pair).
    test.assertEqual(np.sum(collision_detector.edge_colliding_edges_count.numpy()), 6)
    test.assertEqual(model.world_count, 1)

    # A millimeter-scale replica has the same crossing pairs. Both interior
    # segments must participate, even when their endpoints lie outside the gap.
    collision_detector.vertex_positions.assign((vertices * 0.01).astype(np.float32))
    collision_detector.refit_edges()
    collision_detector.edge_edge_collision_detection(0.0005)
    test.assertEqual(np.sum(collision_detector.edge_colliding_edges_count.numpy()), 6)


def test_edge_edge_collision_same_world_in_multiworld_detected(test, device):
    # Same-world edge-edge collision inside a multi-world model: exercises the *initial*
    # grouped-BVH build path (world_count > 1) for a positive detection (see the vertex-triangle
    # variant above).
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, -0.1, 0.0],
            [0.5, 0.1, 0.0],
            [0.6, 0.0, 0.0],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    model, collision_detector = init_multiworld_model(vertices, faces, device)

    collision_detector.edge_edge_collision_detection(0.05)

    # Two isolated worlds, each the single-world geometry above (6 collisions), so the total is 12.
    test.assertEqual(np.sum(collision_detector.edge_colliding_edges_count.numpy()), 12)
    test.assertEqual(model.world_count, 2)
    _assert_edge_edge_worlds_compatible(test, model, collision_detector)


def test_edge_edge_collision_cross_world_rejected(test, device):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = [0, 1, 2]
    model, collision_detector = init_multiworld_model(vertices, faces, device)

    collision_detector.edge_edge_collision_detection(0.05)

    test.assertEqual(np.sum(collision_detector.edge_colliding_edges_count.numpy()), 0)
    test.assertEqual(model.world_count, 2)


def test_triangle_triangle_intersection_world_filtering(test, device):
    def add_triangle(builder, vertices):
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vertices=[wp.vec3(vertex) for vertex in vertices],
            indices=[0, 1, 2],
            vel=wp.vec3(0.0),
            density=0.02,
        )

    def vertical(x):
        return [(x, 0.25, -0.5), (x, 0.25, 0.5), (x, 0.75, 0.0)]

    def horizontal(z):
        return [(0.0, 0.0, z), (1.0, 0.0, z), (0.0, 1.0, z)]

    # Both horizontal triangles intersect both vertical ones geometrically.
    # The second local world must see the global triangle but not world 0's.
    builder = newton.ModelBuilder()
    add_triangle(builder, vertical(0.25))
    builder.begin_world()
    add_triangle(builder, horizontal(0.0))
    add_triangle(builder, vertical(0.5))
    builder.end_world()
    builder.begin_world()
    add_triangle(builder, horizontal(0.125))
    builder.end_world()

    model = builder.finalize(device=device)
    detector = TriMeshCollisionDetector(model)
    detector.triangle_triangle_intersection_detection()

    counts = detector.triangle_intersecting_triangles_count.numpy()
    offsets = detector.triangle_intersecting_triangles_offsets.numpy()
    intersections = detector.triangle_intersecting_triangles.numpy()
    test.assertEqual(counts.tolist(), [2, 2, 1, 1])
    test.assertEqual(
        [
            sorted(intersections[offset : offset + count].tolist())
            for offset, count in zip(offsets[:-1], counts, strict=True)
        ],
        [[1, 3], [0, 2], [1], [0]],
    )


def test_triangle_triangle_intersection_nearly_coplanar(test, device):
    """Reject separated near-coplanar pairs and retain crossings after scaling."""
    # The bounding boxes overlap, but the triangles are disjoint even in XY.
    # Their heights differ by only a few float32 ULPs, as on a resting garment.
    low = 1.0 - 5.0 * np.finfo(np.float32).eps
    vertices = np.array([(0, 0, low), (-3, 4, 1), (-5, 1, 1), (2, 3, low), (4, 7, low), (-1, 7, 1)], dtype=np.float32)
    _, detector = init_model(vertices, [0, 1, 2, 3, 4, 5], device)
    crossed = vertices.copy()
    crossed[3:] = [(-2, 1, 0), (-2, 1, 2), (-2, 2, 1)]
    # The two sloping faces have overlapping projections but a small
    # constant separation. Their bounding boxes overlap on all axes.
    parallel = np.array([(0, 0, 0), (1, 0, 1), (0, 1, 1)] * 2, dtype=np.float32)
    parallel[3:] += (0.1, 0.1, 0.21)
    coplanar = parallel.copy()
    coplanar[:, 2] = 1.0
    # Dyadic coordinates keep the tilted faces exactly coplanar in FP32.
    # Rounding decimal coordinates independently can introduce a real gap.
    overlap = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)] * 2, dtype=np.float32)
    overlap[3:, :2] += 0.125
    overlap[:, 2] = 2.0 * overlap[:, 0] - 2.75 * overlap[:, 1] + 1.0
    separated = overlap.copy()
    separated[3:, 2] += 2.0**-20
    # The same disjoint XY projections on a tilted plane. Rounding the
    # transformed positions to FP32 alone can turn this into a crossing.
    tilted = vertices.copy()
    tilted[:, 2] = 2.0 * tilted[:, 0] - 2.75 * tilted[:, 1]
    # Shrinking this long, thin pair makes Warp snap both planes together.
    slender = np.array([(0, 0, 0), (128, 0, 0), (0, 0.01, 0.001)] * 2, dtype=np.float32)
    slender[3:, 2] += 2.0e-6
    # Both pairs touch at the origin. Scaling by 64/5 or 64/10 rounds
    # the vertex or edge off the other triangle, even in FP64.
    flat = np.array([(1, -1, 0), (-3, 3, 0), (-3, -1, 0), (0, 0, 0), (2, 0, 0), (0, 1, 0)], dtype=np.float32)
    edge = np.array([(-1, -1, 0), (1, -1, 0), (-1, 1, 0), (0, 0, -8), (0, 0, 2), (1, 0, 1)], dtype=np.float32)
    # The two diagonals cross at x = y = 1024/1025. Comparing rounded
    # interval endpoints can lose this touch even with exact scaling.
    diagonal = np.array(
        [(0, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 2.0**-12), (1, 0, 1), (1, 1, -(2.0**-22))], dtype=np.float32
    )
    # Distinct vertex indices coincide at (-1, 0, 1).
    coincident = np.array(
        [(-1, 0, 1), (1, -1, 0), (0, 1, 1), (-2, 0, 2.0**-21), (-1, 0, 1), (1, 1, -1)], dtype=np.float32
    )
    # Translation in FP32 can round either of these gaps to zero.
    flat_gap = flat.copy()
    flat_gap[3, :2] = 2.0**-24
    edge_gap = edge.copy()
    edge_gap[3:5, 0] = 2.0**-25
    # Edges (0, 1) and (3, 5) share a midpoint. The signed volume at
    # the touch cancels beyond FP64 precision in one argument order.
    midpoint = (
        np.array(
            [
                (266485, 1475280, 1231051),
                (992475, 1690182, 1093269),
                (1503650, 0, 1213854),
                (0, 423364, 2324320),
                (1627279, 1620015, 2329393),
                (1258960, 2742098, 0),
            ],
            dtype=np.float32,
        )
        * 2.0**-20
    )
    midpoint_gap = midpoint.copy()
    midpoint_gap[3, 0] = -(2.0**-50)
    for name, points, expected, scales in (
        ("disjoint", vertices, [0, 0], (1.0, 0.001)),
        ("parallel", parallel, [0, 0], (1.0, 0.001)),
        ("coplanar", coplanar, [1, 1], (1.0,)),
        ("tilted overlap", overlap, [1, 1], (1.0, 2.0**-10)),
        ("tilted gap", separated, [0, 0], (1.0, 2.0**-10)),
        ("crossing", crossed, [1, 1], (1.0, 0.001, 128.0)),
        ("tilted", tilted, [0, 0], (1.0,)),
        ("slender", slender, [0, 0], (1.0,)),
        ("flat touch", flat, [1, 1], (1.0,)),
        ("edge touch", edge, [1, 1], (1.0,)),
        ("diagonal touch", diagonal, [1, 1], (1.0,)),
        ("coincident vertices", coincident, [1, 1], (1.0,)),
        ("flat gap", flat_gap, [0, 0], (1.0,)),
        ("edge gap", edge_gap, [0, 0], (1.0,)),
        ("midpoint touch", midpoint, [1, 1], (1.0,)),
        ("midpoint gap", midpoint_gap, [0, 0], (1.0,)),
    ):
        for scale in scales:
            with test.subTest(pair=name, scale=scale):
                detector.refit(wp.array(scale * points, dtype=wp.vec3, device=device))
                detector.triangle_triangle_intersection_detection()
                test.assertEqual(detector.triangle_intersecting_triangles_count.numpy().tolist(), expected)


def test_global_soft_primitives_filter_compatible_worlds(test, device):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, -0.1, 0.0],
            [0.5, 0.1, 0.0],
            [0.6, 0.0, 0.0],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    model, collision_detector = init_global_multiworld_model(vertices, faces, device, collision_buffer_pre_alloc=32)

    particle_world = model.particle_world.numpy()
    test.assertEqual(model.world_count, 2)
    test.assertTrue((particle_world < 0).any())
    test.assertTrue((particle_world == 0).any())
    test.assertTrue((particle_world == 1).any())

    collision_detector.vertex_triangle_collision_detection(0.05)
    # Deterministic totals for this fixed geometry: the global mesh pairs with both worlds and each
    # world pairs within itself, while cross-world (world 0 vs world 1) pairs are filtered out.
    test.assertEqual(np.sum(collision_detector.vertex_colliding_triangles_count.numpy()), 38)
    _assert_vertex_triangle_worlds_compatible(test, model, collision_detector, require_local_global=True)

    collision_detector.edge_edge_collision_detection(0.05)
    test.assertEqual(np.sum(collision_detector.edge_colliding_edges_count.numpy()), 114)
    _assert_edge_edge_worlds_compatible(test, model, collision_detector, require_local_global=True)


def test_multiworld_soft_collision_rebuild_preserves_filtering(test, device):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, -0.1, 0.0],
            [0.5, 0.1, 0.0],
            [0.6, 0.0, 0.0],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    model, collision_detector = init_multiworld_model(vertices, faces, device, collision_buffer_pre_alloc=32)

    collision_detector.rebuild()

    collision_detector.vertex_triangle_collision_detection(0.05)
    _assert_vertex_triangle_worlds_compatible(test, model, collision_detector)

    collision_detector.edge_edge_collision_detection(0.05)
    _assert_edge_edge_worlds_compatible(test, model, collision_detector)


def test_trimesh_collision_detection_cuda_graph_capturable(test, device):
    # The detector's per-frame work (refit + vertex-triangle + edge-edge detection) is pure kernel
    # launches, so it must record into a CUDA graph and replay with results identical to eager mode.
    test.assertTrue(wp.get_device(device).is_cuda)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, -0.1, 0.0],
            [0.5, 0.1, 0.0],
            [0.6, 0.0, 0.0],
        ]
    )
    faces = [0, 1, 2, 3, 4, 5]
    _model, collision_detector = init_model(vertices, faces, device)

    def _detect():
        collision_detector.refit()
        collision_detector.vertex_triangle_collision_detection(0.05)
        collision_detector.edge_edge_collision_detection(0.05)

    # Eager reference run (also finishes JIT/module loads before recording the graph).
    _detect()
    vertex_total = int(np.sum(collision_detector.vertex_colliding_triangles_count.numpy()))
    edge_total = int(np.sum(collision_detector.edge_colliding_edges_count.numpy()))
    test.assertEqual(vertex_total, 2)
    test.assertEqual(edge_total, 6)

    with wp.ScopedCapture(device=device) as capture:
        _detect()
    graph = capture.graph

    # Zero the result counts so the replay has to repopulate them from scratch.
    collision_detector.vertex_colliding_triangles_count.zero_()
    collision_detector.edge_colliding_edges_count.zero_()
    wp.capture_launch(graph)

    test.assertEqual(int(np.sum(collision_detector.vertex_colliding_triangles_count.numpy())), vertex_total)
    test.assertEqual(int(np.sum(collision_detector.edge_colliding_edges_count.numpy())), edge_total)


@wp.kernel
def validate_vertex_collisions_distance_filter(
    max_query_radius: float,
    min_query_radius: float,
    pos: wp.array[wp.vec3],
    ref_pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    vertex_colliding_triangles: wp.array[wp.int32],
    vertex_colliding_triangles_count: wp.array[wp.int32],
    vertex_colliding_triangles_offsets: wp.array[wp.int32],
    vertex_colliding_triangles_buffer_size: wp.array[wp.int32],
):
    v_index = wp.tid()
    v = pos[v_index]

    num_cols = vertex_colliding_triangles_count[v_index]
    offset = vertex_colliding_triangles_offsets[v_index]
    for col in range(vertex_colliding_triangles_buffer_size[v_index]):
        vertex_index = vertex_colliding_triangles[2 * (offset + col)]
        tri_index = vertex_colliding_triangles[2 * (offset + col) + 1]
        if col < num_cols:
            t1 = tri_indices[tri_index, 0]
            t2 = tri_indices[tri_index, 1]
            t3 = tri_indices[tri_index, 2]
            # wp.expect_eq(vertex_on_triangle(v_index, t1, t2, t3), False)

            u1 = pos[t1]
            u2 = pos[t2]
            u3 = pos[t3]

            closest_p, _bary, _feature_type = triangle_closest_point(u1, u2, u3, v)
            dis = wp.length(closest_p - v)
            wp.expect_eq(dis < max_query_radius, True)

            u1_ref = ref_pos[t1]
            u2_ref = ref_pos[t2]
            u3_ref = ref_pos[t3]
            v_ref = ref_pos[v_index]
            closest_p_ref, _, __ = triangle_closest_point(u1_ref, u2_ref, u3_ref, v_ref)
            wp.expect_eq(wp.length(closest_p_ref - v_ref) >= min_query_radius, True)

            wp.expect_eq(v_index == vertex_colliding_triangles[2 * (offset + col)], True)

            # wp.printf("vertex %d, offset %d, num cols %d, colliding with triangle: %d, dis: %f\n",
            #           v_index, offset, num_cols, tri_index, dis)
        else:
            wp.expect_eq(vertex_index == -1, True)
            wp.expect_eq(tri_index == -1, True)


@wp.kernel
def validate_edge_collisions_distance_filter(
    max_query_radius: float,
    min_query_radius: float,
    pos: wp.array[wp.vec3],
    ref_pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_colliding_edges_offsets: wp.array[wp.int32],
    edge_colliding_edges_buffer_sizes: wp.array[wp.int32],
    edge_edge_parallel_epsilon: float,
    # outputs
    edge_colliding_edges: wp.array[wp.int32],
    edge_colliding_edges_count: wp.array[wp.int32],
    edge_colliding_edges_min_dist: wp.array[float],
):
    e0_index = wp.tid()

    e0_v0 = edge_indices[e0_index, 2]
    e0_v1 = edge_indices[e0_index, 3]

    e0_v0_pos = pos[e0_v0]
    e0_v1_pos = pos[e0_v1]

    num_cols = edge_colliding_edges_count[e0_index]
    offset = edge_colliding_edges_offsets[e0_index]
    for col in range(edge_colliding_edges_buffer_sizes[e0_index]):
        e1_index = edge_colliding_edges[2 * (offset + col) + 1]

        if col < num_cols:
            e1_v0 = edge_indices[e1_index, 2]
            e1_v1 = edge_indices[e1_index, 3]

            if e0_v0 == e1_v0 or e0_v0 == e1_v1 or e0_v1 == e1_v0 or e0_v1 == e1_v1:
                wp.expect_eq(False, True)

            e1_v0_pos = pos[e1_v0]
            e1_v1_pos = pos[e1_v1]

            st = wp.closest_point_edge_edge(e0_v0_pos, e0_v1_pos, e1_v0_pos, e1_v1_pos, edge_edge_parallel_epsilon)
            s = st[0]
            t = st[1]
            c1 = e0_v0_pos + (e0_v1_pos - e0_v0_pos) * s
            c2 = e1_v0_pos + (e1_v1_pos - e1_v0_pos) * t

            dist = wp.length(c2 - c1)
            wp.expect_eq(dist <= max_query_radius, True)

            e0_v0_pos_ref, e0_v1_pos_ref, e1_v0_pos_ref, e1_v1_pos_ref = (
                ref_pos[e0_v0],
                ref_pos[e0_v1],
                ref_pos[e1_v0],
                ref_pos[e1_v1],
            )
            std_ref = wp.closest_point_edge_edge(
                e0_v0_pos_ref, e0_v1_pos_ref, e1_v0_pos_ref, e1_v1_pos_ref, edge_edge_parallel_epsilon
            )

            dist_ref = std_ref[2]

            wp.expect_eq(dist_ref >= min_query_radius * 0.999, True)
            wp.expect_eq(e0_index == edge_colliding_edges[2 * (offset + col)], True)
        else:
            wp.expect_eq(e1_index == -1, True)
            wp.expect_eq(edge_colliding_edges[2 * (offset + col)] == -1, True)


@requires("pxr.Usd")
def test_collision_filtering(test, device):
    """Ensure filtering lists include requested exclusions and respect n-ring topology.

    The test builds a cloth model, applies both vertex-triangle and edge-edge
    exclusion maps, then queries the solver's precomputed filter lists.
    It verifies:
      1. The filter arrays remain sorted (to allow binary search in downstream code).
      2. External filter entries we requested are present.
      3. Remaining entries lie within the configured topological `ring` distance.
    """
    vertices, faces = get_data()

    model, _collision_detector = init_model(vertices, faces, device, False, True)
    rng = np.random.default_rng(123)

    faces = faces.reshape(-1, 3)

    edges = model.edge_indices.numpy()

    for ring in range(1, 4):
        v_t_collision_filtering_map = {}
        for v_idx in range(0, model.particle_count, 2):
            v_t_collision_filtering_map[v_idx] = set(rng.choice(np.arange(0, model.tri_count), size=10, replace=False))
            v_t_collision_filtering_map[v_idx].discard(v_idx)
        e_e_collision_filtering_map = {}
        for e_idx in range(0, model.edge_count, 2):
            e_e_collision_filtering_map[e_idx] = set(rng.choice(np.arange(0, model.edge_count), size=10, replace=False))
            e_e_collision_filtering_map[e_idx].discard(e_idx)

        vbd = SolverVBD(
            model,
            particle_enable_self_contact=True,
            particle_topological_contact_filter_threshold=ring,
            particle_rest_shape_contact_exclusion_radius=0.0,
            particle_external_vertex_contact_filtering_map=v_t_collision_filtering_map,
            particle_external_edge_contact_filtering_map=e_e_collision_filtering_map,
        )

        v_adj_edges = vbd.particle_adjacency.v_adj_edges.numpy()
        v_adj_edges_offsets = vbd.particle_adjacency.v_adj_edges_offsets.numpy()

        vertex_triangle_filtering_list = vbd.trimesh_collision_detector.vertex_triangle_filtering_list.numpy()
        vertex_triangle_filtering_list_offsets = (
            vbd.trimesh_collision_detector.vertex_triangle_filtering_list_offsets.numpy()
        )

        def is_sorted(a):
            return np.all(a[:-1] <= a[1:])

        for v_idx in range(0, model.particle_count):
            # must be sorted so it can be quickly checked
            filter_array = vertex_triangle_filtering_list[
                vertex_triangle_filtering_list_offsets[v_idx] : vertex_triangle_filtering_list_offsets[v_idx + 1]
            ]
            test.assertTrue(is_sorted(filter_array))

            filter_set = set(filter_array)
            # see if it preserves external filtering map
            if v_idx in v_t_collision_filtering_map:
                for t_2 in v_t_collision_filtering_map[v_idx]:
                    test.assertTrue(t_2 in filter_set)
                # remove the extern filter set to check only the topological one
                filter_set.difference_update(v_t_collision_filtering_map[v_idx])
            # see if the topological distance holds
            v_n_ring = leq_n_ring_vertices(v_idx, edges, ring, v_adj_edges, v_adj_edges_offsets)

            for t in filter_set:
                for t_v_counter in range(3):
                    tv = faces[t, t_v_counter]

                    test.assertTrue(tv in v_n_ring)

        edge_edge_filtering_list = vbd.trimesh_collision_detector.edge_filtering_list.numpy()
        edge_edge_filtering_list_offsets = vbd.trimesh_collision_detector.edge_filtering_list_offsets.numpy()
        for e_idx in range(0, model.edge_count):
            # slice this edge's filter list
            filter_array = edge_edge_filtering_list[
                edge_edge_filtering_list_offsets[e_idx] : edge_edge_filtering_list_offsets[e_idx + 1]
            ]

            # must be sorted so it can be quickly checked
            test.assertTrue(is_sorted(filter_array))

            filter_set = set(filter_array)

            # check it preserves the external edge-edge filter map
            if e_idx in e_e_collision_filtering_map:
                for e2 in e_e_collision_filtering_map[e_idx]:
                    test.assertTrue(e2 in filter_set)
                # strip external filters; remaining should be purely topological
                filter_set.difference_update(e_e_collision_filtering_map[e_idx])

            # topological distance check for edges:
            # an edge e2 is allowed if at least one of its endpoints
            # lies within the < ring vertex neighborhood of one of e_idx's endpoints
            v0, v1 = edges[e_idx, 2:]

            v0_n_ring = set(leq_n_ring_vertices(v0, edges, ring - 1, v_adj_edges, v_adj_edges_offsets))
            v1_n_ring = set(leq_n_ring_vertices(v1, edges, ring - 1, v_adj_edges, v_adj_edges_offsets))

            for e2 in filter_set:
                u, v = edges[e2, 2:]
                test.assertTrue((u in v0_n_ring) or (u in v1_n_ring) or (v in v0_n_ring) or (v in v1_n_ring))

    vbd = SolverVBD(
        model,
        particle_enable_self_contact=True,
        particle_topological_contact_filter_threshold=1,
        particle_rest_shape_contact_exclusion_radius=0.05,
        particle_external_vertex_contact_filtering_map=None,
        particle_external_edge_contact_filtering_map=None,
        particle_vertex_contact_buffer_size=512,
        particle_edge_contact_buffer_size=512,
    )
    max_query_radius = 0.15
    min_query_radius = 0.05

    particle_q_new = wp.array(model.particle_q.numpy() * 1.5, dtype=wp.vec3, device=device)
    vbd.trimesh_collision_detector.refit(particle_q_new)
    vbd.trimesh_collision_detector.vertex_triangle_collision_detection(
        max_query_radius, min_query_radius, vbd.particle_q_rest
    )

    wp.launch(
        kernel=validate_vertex_collisions_distance_filter,
        dim=model.particle_count,
        inputs=[
            max_query_radius,
            min_query_radius,
            particle_q_new,
            vbd.particle_q_rest,
            model.tri_indices,
            vbd.trimesh_collision_detector.collision_info.vertex_colliding_triangles,
            vbd.trimesh_collision_detector.collision_info.vertex_colliding_triangles_count,
            vbd.trimesh_collision_detector.collision_info.vertex_colliding_triangles_offsets,
            vbd.trimesh_collision_detector.collision_info.vertex_colliding_triangles_buffer_sizes,
        ],
        device=device,
    )

    vbd.trimesh_collision_detector.edge_edge_collision_detection(
        max_query_radius, min_query_radius, vbd.particle_q_rest
    )
    wp.launch(
        kernel=validate_edge_collisions_distance_filter,
        dim=model.edge_count,
        inputs=[
            max_query_radius,
            min_query_radius,
            particle_q_new,
            vbd.particle_q_rest,
            model.edge_indices,
            vbd.trimesh_collision_detector.collision_info.edge_colliding_edges_offsets,
            vbd.trimesh_collision_detector.collision_info.edge_colliding_edges_buffer_sizes,
            1e-6,
            vbd.trimesh_collision_detector.collision_info.edge_colliding_edges,
            vbd.trimesh_collision_detector.collision_info.edge_colliding_edges_count,
            vbd.trimesh_collision_detector.collision_info.edge_colliding_edges_min_dist,
        ],
        device=device,
    )
    wp.synchronize_device(device)


@requires("pxr.Usd")
def test_collision_detector_requires_adjacency(test, device):
    # TriMeshCollisionDetector needs the model's soft-mesh adjacency; a missing one is a clear error.
    vertices, faces = get_data()
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=[wp.vec3(v) for v in vertices],
        indices=faces,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.02,
    )
    model = builder.finalize(device=device)
    model.soft_mesh_adjacency = None
    with test.assertRaises(ValueError):
        TriMeshCollisionDetector(model=model, init_collision_info=True)


def test_edge_topology_reciprocity(test, device):
    """Keep endpoint-neighborhood exclusions reciprocal and internal edge forces balanced."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    vertices = [(0.01 * x, 0.01 * y, 0.0) for y in range(4) for x in range(4)]
    faces = []
    for y in range(3):
        for x in range(3):
            i = 4 * y + x
            faces.extend((i, i + 1, i + 4, i + 1, i + 5, i + 4))
    # A disconnected nearby triangle ensures legitimate contacts survive even
    # when the grid's topological neighborhood covers most of its own edges.
    vertices.extend(((0.002, 0.002, 0.003), (0.012, 0.002, 0.003), (0.002, 0.012, 0.003)))
    faces.extend((16, 17, 18))
    builder.add_cloth_mesh(
        pos=wp.vec3(),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=vertices,
        indices=faces,
        density=1.0,
        vel=wp.vec3(),
    )
    builder.color()
    model = builder.finalize(device=device)
    edge_endpoints_np = model.edge_indices.numpy()[:, 2:4]
    neighbors = [set() for _ in vertices]
    for a, b in edge_endpoints_np:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for ring in (1, 2, 3):
        with test.subTest(ring=ring):
            detector = TriMeshCollisionDetector(
                model,
                topological_contact_filter_threshold=ring,
                init_collision_info=True,
                edge_collision_buffer_pre_alloc=model.edge_count,
            )
            if ring > 1:
                indices_np = detector.edge_filtering_list.numpy()
                offsets_np = detector.edge_filtering_list_offsets.numpy()
                filters = [set(indices_np[offsets_np[i] : offsets_np[i + 1]]) for i in range(model.edge_count)]
                for source, endpoints in enumerate(edge_endpoints_np):
                    reachable = set(endpoints)
                    for _ in range(ring - 1):
                        reachable |= {neighbor for vertex in tuple(reachable) for neighbor in neighbors[vertex]}
                    expected = {
                        target
                        for target, other in enumerate(edge_endpoints_np)
                        if not set(endpoints).intersection(other) and reachable.intersection(other)
                    }
                    test.assertEqual(filters[source], expected, f"edge {source}")
                    for target in filters[source]:
                        test.assertIn(source, filters[target])
            detector.edge_edge_collision_detection(0.1)
            data = detector.collision_info
            counts_np = data.edge_colliding_edges_count.numpy()
            offsets_np = data.edge_colliding_edges_offsets.numpy()
            test.assertTrue(np.all(counts_np <= np.diff(offsets_np)))
            pairs_np = data.edge_colliding_edges.numpy().reshape(-1, 2)
            pairs = {
                tuple(pair)
                for i, count in enumerate(counts_np)
                for pair in pairs_np[offsets_np[i] : offsets_np[i] + count]
            }
            test.assertTrue(pairs)
            test.assertEqual(pairs, {(b, a) for a, b in pairs})
            forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
            hessians = wp.zeros(model.particle_count, dtype=wp.mat33, device=device)
            # Only edge detection ran, so vertex-triangle counts remain zero.
            # Exercise the actual source-side-only accumulation for every color.
            for color in range(len(model.particle_color_groups)):
                wp.launch(
                    accumulate_self_contact_force_and_hessian,
                    dim=max(model.edge_count, model.particle_count) * NUM_THREADS_PER_COLLISION_PRIMITIVE,
                    inputs=[
                        1.0 / 300,
                        color,
                        model.particle_q,
                        model.particle_q,
                        model.particle_colors,
                        model.tri_indices,
                        model.edge_indices,
                        data,
                        0.1,
                        100.0,
                        0.1,
                        1.5,
                        0.001,
                        detector.edge_edge_parallel_epsilon,
                    ],
                    outputs=[forces, hessians],
                    device=device,
                )
            forces_np = forces.numpy().astype(np.float64)
            test.assertGreater(np.linalg.norm(forces_np, axis=1).sum(), 0.0)
            np.testing.assert_allclose(forces_np.sum(axis=0), 0.0, atol=1.0e-3)


@requires("pxr.Usd")
def test_collision_filter_decouple(test, device):
    # Providing an explicit vertex-triangle filter must not suppress edge-edge generation:
    # the edge-edge side is still built from its external map (the two families decouple).
    vertices, faces = get_data()
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vertices=[wp.vec3(v) for v in vertices],
        indices=faces,
        vel=wp.vec3(0.0, 0.0, 0.0),
        density=0.02,
    )
    model = builder.finalize(device=device)
    vt_values, vt_offsets = set_to_csr([set() for _ in range(model.particle_count)])
    detector = TriMeshCollisionDetector(
        model=model,
        init_collision_info=True,
        vertex_triangle_filtering_list=wp.array(vt_values, dtype=wp.int32, device=device),
        vertex_triangle_filtering_list_offsets=wp.array(vt_offsets, dtype=wp.int32, device=device),
        external_edge_edge_filtering_map={0: {1}},
        topological_contact_filter_threshold=0,
    )
    # The edge-edge side was generated solely from the external map (threshold 0 disables the n-ring pass).
    test.assertIsNotNone(detector.edge_filtering_list)
    test.assertIn(1, detector.edge_filtering_list.numpy().tolist())


@requires("pxr.Usd")
def test_collision_info_injection(test, device):
    """Verify an injected TriMeshCollisionInfo yields results identical to self-allocation.

    Builds one detector that self-allocates its result struct and one that
    receives an externally built struct of the same sizes, runs vertex-triangle
    and edge-edge detection on both, and compares counts and minimum distances.
    """
    vertices, faces = get_data()
    model, detector_self = init_model(vertices, faces, device)

    info = build_tri_mesh_collision_info(
        model.particle_count,
        model.tri_count,
        model.edge_count,
        record_triangle_contacting_vertices=True,
        device=device,
    )
    detector_injected = TriMeshCollisionDetector(
        model=model, record_triangle_contacting_vertices=True, collision_info=info
    )
    test.assertIs(detector_injected.collision_info, info)

    for query_radius in [1e-2, 5e-2, 1e-1]:
        detector_self.vertex_triangle_collision_detection(query_radius)
        detector_self.edge_edge_collision_detection(query_radius)
        detector_injected.vertex_triangle_collision_detection(query_radius)
        detector_injected.edge_edge_collision_detection(query_radius)

        assert_np_equal(
            detector_injected.vertex_colliding_triangles_count.numpy(),
            detector_self.vertex_colliding_triangles_count.numpy(),
        )
        assert_np_equal(
            detector_injected.vertex_colliding_triangles_min_dist.numpy(),
            detector_self.vertex_colliding_triangles_min_dist.numpy(),
        )
        assert_np_equal(
            detector_injected.edge_colliding_edges_count.numpy(),
            detector_self.edge_colliding_edges_count.numpy(),
        )
        assert_np_equal(
            detector_injected.edge_colliding_edges_min_dist.numpy(),
            detector_self.edge_colliding_edges_min_dist.numpy(),
        )
        assert_np_equal(
            detector_injected.triangle_colliding_vertices_min_dist.numpy(),
            detector_self.triangle_colliding_vertices_min_dist.numpy(),
        )


@requires("pxr.Usd")
def test_pipeline_soft_self_contact(test, device):
    """Verify pipeline-driven self-contact matches a standalone detector and rebinds per buffer.

    Configures a CollisionPipeline via init_soft_self_contact, runs
    collide(soft_self_contact=True) into two independent Contacts buffers, and
    compares counts and minimum distances against a standalone
    TriMeshCollisionDetector queried at the same radius. Also verifies
    set_collision_detection_range() takes effect at the next collide and that
    rest-shape exclusion is wired through to detection.
    """
    vertices, faces = get_data()
    model, detector_ref = init_model(vertices, faces, device, record_triangle_contacting_vertices=False)

    query_radius = 5e-2
    detector_ref.vertex_triangle_collision_detection(query_radius)
    detector_ref.edge_edge_collision_detection(query_radius)

    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    test.assertIsNone(pipeline._soft_self_contact_detector)  # nothing eager on the pipeline itself
    pipeline.init_soft_self_contact(margin=1e-2, gap=query_radius - 1e-2, topological_filter_threshold=0)
    # The explicit opt-in creates the detector, with no result buffers yet —
    # the first bound Contacts supplies them.
    test.assertIsNotNone(pipeline._soft_self_contact_detector)
    test.assertIsNone(pipeline._soft_self_contact_detector.collision_info)

    state = model.state()
    contacts_a = pipeline.contacts()
    contacts_b = pipeline.contacts()
    test.assertIsNotNone(contacts_a.soft_self_contact_data)
    test.assertIsNot(contacts_a.soft_self_contact_data, contacts_b.soft_self_contact_data)

    # The init-created detector carries no result buffers of its own; the first
    # collide binds the Contacts-owned struct instead of replacing anything.
    test.assertIsNone(pipeline._soft_self_contact_detector.collision_info)
    for contacts in (contacts_a, contacts_b):
        pipeline.collide(state, contacts, soft_self_contact=True)
        test.assertIs(pipeline._soft_self_contact_detector.vertex_positions, state.particle_q)
        data = contacts.soft_self_contact_data
        assert_np_equal(
            data.vertex_colliding_triangles_count.numpy(),
            detector_ref.vertex_colliding_triangles_count.numpy(),
        )
        assert_np_equal(
            data.vertex_colliding_triangles_min_dist.numpy(),
            detector_ref.vertex_colliding_triangles_min_dist.numpy(),
        )
        assert_np_equal(
            data.edge_colliding_edges_count.numpy(),
            detector_ref.edge_colliding_edges_count.numpy(),
        )
        assert_np_equal(
            data.edge_colliding_edges_min_dist.numpy(),
            detector_ref.edge_colliding_edges_min_dist.numpy(),
        )

    # The first buffer's results must survive detection into the second (independent storage).
    assert_np_equal(
        contacts_a.soft_self_contact_data.vertex_colliding_triangles_count.numpy(),
        detector_ref.vertex_colliding_triangles_count.numpy(),
    )

    # set_collision_detection_range: partial update, applied at the next collide.
    pipeline.set_collision_detection_range(soft_contact_gap=0.02, soft_self_contact_gap=0.0)
    test.assertEqual(pipeline.soft_contact_gap, 0.02)
    test.assertEqual(pipeline.soft_self_contact_margin, 1e-2)  # not provided -> unchanged
    test.assertEqual(pipeline.soft_self_contact_gap, 0.0)
    pipeline.collide(state, contacts_b, soft_self_contact=True)
    # The query radius shrank from 5e-2 to margin + 0; min-dist entries are
    # initialized to the query radius, so none may exceed it.
    min_dist = contacts_b.soft_self_contact_data.vertex_colliding_triangles_min_dist.numpy()
    test.assertLessEqual(min_dist.max(), 1e-2 + 1e-6)
    with test.assertRaises(ValueError):
        pipeline.set_collision_detection_range(soft_self_contact_margin=-1.0)

    # Rest-shape exclusion is wired through collide (reference = model.particle_q,
    # which equals the current state here, so a huge radius excludes every pair).
    excluding = newton.CollisionPipeline(model, broad_phase="nxn")
    excluding.init_soft_self_contact(
        margin=1e-2, gap=query_radius - 1e-2, topological_filter_threshold=0, rest_shape_exclusion_radius=1e3
    )
    contacts_e = excluding.contacts()
    excluding.collide(state, contacts_e, soft_self_contact=True)
    test.assertEqual(int(contacts_e.soft_self_contact_data.vertex_colliding_triangles_count.numpy().sum()), 0)
    test.assertEqual(int(contacts_e.soft_self_contact_data.edge_colliding_edges_count.numpy().sum()), 0)

    # Misuse guards.
    unconfigured = newton.CollisionPipeline(model, broad_phase="nxn")
    with test.assertRaises(ValueError):
        unconfigured.collide(state, unconfigured.contacts(), soft_self_contact=True)
    with test.assertRaises(ValueError):
        unconfigured.refit_soft_self_contact_bvh(state.particle_q)
    # Self-contact ranges require init_soft_self_contact(); the particle-shape
    # gap alone does not.
    with test.assertRaises(ValueError):
        unconfigured.set_collision_detection_range(soft_self_contact_gap=0.01)
    unconfigured.set_collision_detection_range(soft_contact_gap=0.05)
    test.assertEqual(unconfigured.soft_contact_gap, 0.05)

    unconfigured.init_soft_self_contact()
    test.assertEqual(unconfigured.soft_self_contact_margin, 0.002)
    test.assertEqual(unconfigured.soft_self_contact_gap, 0.002)


@requires("pxr.Usd")
def test_soft_self_contact_buffer_validation(test, device):
    """Reject invalid self-contact mesh sizes and incompatible result buffers."""
    for particle_count, tri_count, edge_count in ((0, 1, 1), (1, 0, 1), (1, 1, 0)):
        with test.assertRaisesRegex(ValueError, "requires positive mesh counts"):
            newton.Contacts(
                0,
                0,
                soft_self_contact=True,
                particle_count=particle_count,
                tri_count=tri_count,
                edge_count=edge_count,
                device=device,
            )

    info = build_tri_mesh_collision_info(3, 1, 3, device=device)
    assert_np_equal(info.vertex_colliding_triangles_count.numpy(), np.zeros(3, dtype=np.int32))
    assert_np_equal(info.vertex_colliding_triangles_min_dist.numpy(), np.zeros(3, dtype=np.float32))
    assert_np_equal(info.triangle_colliding_vertices_min_dist.numpy(), np.zeros(1, dtype=np.float32))
    assert_np_equal(info.edge_colliding_edges_min_dist.numpy(), np.zeros(3, dtype=np.float32))

    vertices, faces = get_data()
    model, _ = init_model(vertices, faces, device, record_triangle_contacting_vertices=False)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    pipeline.init_soft_self_contact(topological_filter_threshold=0)
    detector = pipeline._soft_self_contact_detector

    wrong_shape = newton.Contacts(
        0,
        0,
        soft_self_contact=True,
        particle_count=model.particle_count + 1,
        tri_count=model.tri_count,
        edge_count=model.edge_count,
        soft_self_contact_vertex_buffer_pre_alloc=detector.vertex_collision_buffer_pre_alloc,
        soft_self_contact_edge_buffer_pre_alloc=detector.edge_collision_buffer_pre_alloc,
        device=device,
    )
    with test.assertRaisesRegex(ValueError, "vertex_colliding_triangles"):
        pipeline._get_soft_self_contact_detector(wrong_shape)

    pipeline_with_triangle_records = newton.CollisionPipeline(model, broad_phase="nxn")
    pipeline_with_triangle_records.init_soft_self_contact(
        record_triangle_contacting_vertices=True, topological_filter_threshold=0
    )
    detector_with_triangle_records = pipeline_with_triangle_records._soft_self_contact_detector
    missing_triangle_records = newton.Contacts(
        0,
        0,
        soft_self_contact=True,
        particle_count=model.particle_count,
        tri_count=model.tri_count,
        edge_count=model.edge_count,
        soft_self_contact_vertex_buffer_pre_alloc=detector_with_triangle_records.vertex_collision_buffer_pre_alloc,
        soft_self_contact_edge_buffer_pre_alloc=detector_with_triangle_records.edge_collision_buffer_pre_alloc,
        device=device,
    )
    with test.assertRaisesRegex(ValueError, "triangle_colliding_vertices"):
        pipeline_with_triangle_records._get_soft_self_contact_detector(missing_triangle_records)

    current_device = wp.get_device(device)
    other_device = wp.get_device("cpu") if current_device.is_cuda else None
    if other_device is not None:
        wrong_device = newton.Contacts(
            0,
            0,
            soft_self_contact=True,
            particle_count=model.particle_count,
            tri_count=model.tri_count,
            edge_count=model.edge_count,
            soft_self_contact_vertex_buffer_pre_alloc=detector.vertex_collision_buffer_pre_alloc,
            soft_self_contact_edge_buffer_pre_alloc=detector.edge_collision_buffer_pre_alloc,
            device=other_device,
        )
        with test.assertRaisesRegex(ValueError, "detector is on"):
            pipeline._get_soft_self_contact_detector(wrong_device)


devices = get_test_devices()


class TestCollision(unittest.TestCase):
    def test_collision_detection_block_size_policy(self):
        """Honor explicit block sizes and select bounded automatic values."""
        detector = object.__new__(TriMeshCollisionDetector)
        detector.model = SimpleNamespace(edge_count=1)
        detector.device = SimpleNamespace(is_cuda=False)

        detector.collision_detection_block_size = 0
        self.assertEqual(detector._vertex_collision_block_size(), 0)
        self.assertEqual(detector._edge_collision_block_size(), 0)

        detector.collision_detection_block_size = None
        self.assertEqual(detector._vertex_collision_block_size(), 16)
        self.assertEqual(detector._edge_collision_block_size(), 16)

        detector.device = SimpleNamespace(is_cuda=True, sm_count=10)
        for edge_count, expected in ((1, 8), (1280, 8), (1920, 16), (2560, 16), (3840, 32), (1_000_000, 32)):
            with self.subTest(edge_count=edge_count):
                detector.model.edge_count = edge_count
                self.assertEqual(detector._edge_collision_block_size(), expected)

    def test_edge_filter_memory_for_high_degree_vertex(self):
        """Build empty edge filters for a star without retaining a copy of its edges or rings per leaf."""
        # Ring 3 caches 2-rings, and every leaf's 2-ring is the whole star: an unbounded cache peaks
        # near 40 MiB at degree 1024.
        for ring, degree, peak_limit in ((2, 256, 1024**2), (3, 1024, 8 * 1024**2)):
            with self.subTest(ring=ring):
                edges = np.full((degree, 4), -1, dtype=np.int32)
                edges[:, 2] = 0
                edges[:, 3] = np.arange(1, degree + 1, dtype=np.int32)
                adjacency = MeshAdjacency.compute_vertex_adjacency(degree + 1, edge_indices=edges)
                v_adj_edges = _as_numpy(adjacency.v_adj_edges)
                v_adj_edges_offsets = _as_numpy(adjacency.v_adj_edges_offsets)
                tracemalloc.start()
                try:
                    rows = build_edge_n_ring_edge_collision_filter(ring, edges, v_adj_edges, v_adj_edges_offsets)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()

                self.assertEqual(rows, [set() for _ in range(degree)])
                # Leave room for temporary sets and Python allocator differences.
                self.assertLess(peak, peak_limit)

    def test_edge_filter_memory_for_isolated_particles(self):
        """Build edge filters without allocating per-particle rows for particles that have no edges."""
        isolated_count = 100_000
        # One triangle's three edges followed by many particles that no edge touches.
        edges = np.array([[-1, -1, 0, 1], [-1, -1, 1, 2], [-1, -1, 2, 0]], dtype=np.int32)
        adjacency = MeshAdjacency.compute_vertex_adjacency(3 + isolated_count, edge_indices=edges)
        v_adj_edges = _as_numpy(adjacency.v_adj_edges)
        v_adj_edges_offsets = _as_numpy(adjacency.v_adj_edges_offsets)
        tracemalloc.start()
        try:
            rows = build_edge_n_ring_edge_collision_filter(2, edges, v_adj_edges, v_adj_edges_offsets)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(rows, [set() for _ in range(3)])
        # Shared empty rows cost one list slot per particle; per-particle lists and sets peaked near 29 MiB.
        self.assertLess(peak, 8 * 1024**2)

    def test_n_ring_filter_equivalence_and_replicated_worlds(self):
        """Verify precomputed n-ring builders and replicated-world CSR fast path match direct BFS."""

        def ref_filters(model, ring, ext_vt=None, ext_ee=None):
            adj = model.soft_mesh_adjacency.init_vertex_adjacency(model.particle_count)
            edge_idx = _as_numpy(model.edge_indices)
            v_adj_e = _as_numpy(adj.v_adj_edges)
            v_adj_eo = _as_numpy(adj.v_adj_edges_offsets)
            v_adj_t = _as_numpy(adj.v_adj_tris)
            v_adj_to = _as_numpy(adj.v_adj_tris_offsets)

            def end_edges(v):
                row = v_adj_e[v_adj_eo[v] : v_adj_eo[v + 1]]
                return row[::2][row[1::2] >= 2]

            vt_sets = []
            for v in range(model.particle_count):
                nbrs = (
                    one_ring_vertices(v, edge_idx, v_adj_e, v_adj_eo)
                    if ring == 2
                    else leq_n_ring_vertices(v, edge_idx, ring - 1, v_adj_e, v_adj_eo)
                )
                inc_t = set(v_adj_t[v_adj_to[v] : v_adj_to[v + 1]][::2])
                s = set()
                for nb in nbrs:
                    if nb != v:
                        s.update(v_adj_t[v_adj_to[nb] : v_adj_to[nb + 1]][::2])
                s.difference_update(inc_t)
                vt_sets.append(s)
            if ext_vt is not None:
                for vid, extra in ext_vt.items():
                    vt_sets[vid].update(extra)

            ee_sets = []
            for e in range(edge_idx.shape[0]):
                v0, v1 = int(edge_idx[e, 2]), int(edge_idx[e, 3])
                n0 = (
                    one_ring_vertices(v0, edge_idx, v_adj_e, v_adj_eo)
                    if ring == 2
                    else leq_n_ring_vertices(v0, edge_idx, ring - 1, v_adj_e, v_adj_eo)
                )
                n1 = (
                    one_ring_vertices(v1, edge_idx, v_adj_e, v_adj_eo)
                    if ring == 2
                    else leq_n_ring_vertices(v1, edge_idx, ring - 1, v_adj_e, v_adj_eo)
                )
                nbrs = set(n0) | set(n1)
                inc0, inc1 = set(end_edges(v0)), set(end_edges(v1))
                s = set()
                for nb in nbrs:
                    if nb != v0 and nb != v1:
                        s.update(end_edges(nb))
                s.difference_update(inc0)
                s.difference_update(inc1)
                ee_sets.append(s)
            if ext_ee is not None:
                for eid, extra in ext_ee.items():
                    ee_sets[eid].update(extra)
            return set_to_csr(vt_sets), set_to_csr(ee_sets)

        def build_and_record_fast_path(model, **kwargs):
            recorded = []
            orig = TriMeshCollisionDetector._try_build_replicated_world_filters

            def spy(det_self, *args, **kw):
                res = orig(det_self, *args, **kw)
                recorded.append(res)
                return res

            with mock.patch.object(TriMeshCollisionDetector, "_try_build_replicated_world_filters", spy):
                det = TriMeshCollisionDetector(model, **kwargs)
            self.assertEqual(len(recorded), 1)
            return det, recorded[0]

        def assert_matches_ref(det, ref_vt, ref_ee):
            np.testing.assert_array_equal(det.vertex_triangle_filtering_list.numpy(), ref_vt[0])
            np.testing.assert_array_equal(det.vertex_triangle_filtering_list_offsets.numpy(), ref_vt[1])
            np.testing.assert_array_equal(det.edge_filtering_list.numpy(), ref_ee[0])
            np.testing.assert_array_equal(det.edge_filtering_list_offsets.numpy(), ref_ee[1])

        # 1. Single world: ring 2 and ring 3
        b1 = newton.ModelBuilder()
        b1.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.5),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=6,
            dim_y=6,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.01,
        )
        m1 = b1.finalize(device="cpu")
        for ring in (2, 3):
            with self.subTest(case="single", ring=ring):
                ref_vt, ref_ee = ref_filters(m1, ring)
                det, fast = build_and_record_fast_path(m1, topological_contact_filter_threshold=ring)
                self.assertEqual(fast, (False, False))
                assert_matches_ref(det, ref_vt, ref_ee)

        # 2. Replicated multi-world: fast CSR broadcast taken for both ring=2 and ring=3
        b_rep = newton.ModelBuilder()
        sub = newton.ModelBuilder()
        sub.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.5),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=5,
            dim_y=5,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.01,
        )
        b_rep.replicate(sub, 4)
        m_rep = b_rep.finalize(device="cpu")
        for ring in (2, 3):
            with self.subTest(case="replicated", ring=ring):
                det_rep, fast = build_and_record_fast_path(m_rep, topological_contact_filter_threshold=ring)
                self.assertEqual(fast, (True, True))
                ref_vt_rep, ref_ee_rep = ref_filters(m_rep, ring)
                assert_matches_ref(det_rep, ref_vt_rep, ref_ee_rep)
                # Direct builder helpers match reference bit-for-bit
                adj_rep = det_rep._extract_filter_adjacency()
                gen_vt = set_to_csr(build_vertex_n_ring_tris_collision_filter(ring, m_rep.particle_count, *adj_rep))
                gen_ee = set_to_csr(build_edge_n_ring_edge_collision_filter(ring, adj_rep[0], adj_rep[1], adj_rep[2]))
                np.testing.assert_array_equal(gen_vt[0], ref_vt_rep[0])
                np.testing.assert_array_equal(gen_vt[1], ref_vt_rep[1])
                np.testing.assert_array_equal(gen_ee[0], ref_ee_rep[0])
                np.testing.assert_array_equal(gen_ee[1], ref_ee_rep[1])

        # 3. Heterogeneous multi-world fallback
        b_het = newton.ModelBuilder()
        for dim in (5, 3):
            w = newton.ModelBuilder()
            w.add_cloth_grid(
                pos=wp.vec3(0.0, 0.0, 0.5),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=dim,
                dim_y=dim,
                cell_x=0.05,
                cell_y=0.05,
                mass=0.01,
            )
            b_het.add_world(w)
        m_het = b_het.finalize(device="cpu")
        det_het, fast_het = build_and_record_fast_path(m_het, topological_contact_filter_threshold=2)
        self.assertEqual(fast_het, (False, False))
        ref_vt_het, ref_ee_het = ref_filters(m_het, 2)
        assert_matches_ref(det_het, ref_vt_het, ref_ee_het)

        # 3b. Equal-size heterogeneous multi-world fallback (same counts, flipped interior diagonal)
        b_eq = newton.ModelBuilder()
        verts_sq = [
            wp.vec3(0.0, 0.0, 0.5),
            wp.vec3(0.1, 0.0, 0.5),
            wp.vec3(0.1, 0.1, 0.5),
            wp.vec3(0.0, 0.1, 0.5),
        ]
        for tri_indices in ([0, 1, 2, 0, 2, 3], [0, 1, 3, 1, 2, 3]):
            w = newton.ModelBuilder()
            w.add_cloth_mesh(
                pos=wp.vec3(0.0),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=wp.vec3(0.0),
                vertices=verts_sq,
                indices=tri_indices,
                density=1.0,
            )
            b_eq.add_world(w)
        m_eq = b_eq.finalize(device="cpu")
        det_eq, fast_eq = build_and_record_fast_path(m_eq, topological_contact_filter_threshold=2)
        self.assertEqual(fast_eq, (False, False))
        ref_vt_eq, ref_ee_eq = ref_filters(m_eq, 2)
        assert_matches_ref(det_eq, ref_vt_eq, ref_ee_eq)

        # 4. External filter maps (both sides and one-side-only) on replicated worlds
        ext_vt = {0: {m_rep.tri_count - 1}}
        ext_ee = {0: {m_rep.edge_count - 1}}
        for case_name, vt_map, ee_map, expected_fast in (
            ("both_external", ext_vt, ext_ee, (False, False)),
            ("vt_external_only", ext_vt, None, (False, True)),
            ("ee_external_only", None, ext_ee, (True, False)),
        ):
            with self.subTest(case=case_name):
                det_ext, fast_ext = build_and_record_fast_path(
                    m_rep,
                    topological_contact_filter_threshold=2,
                    external_vertex_triangle_filtering_map=vt_map,
                    external_edge_edge_filtering_map=ee_map,
                )
                self.assertEqual(fast_ext, expected_fast)
                ref_vt_ext, ref_ee_ext = ref_filters(m_rep, 2, ext_vt=vt_map, ext_ee=ee_map)
                assert_matches_ref(det_ext, ref_vt_ext, ref_ee_ext)

        # 5. Edge case n=0 for _compute_vertex_n_ring_sets and configured capacity-limit checks
        self.assertEqual(_compute_vertex_n_ring_sets(0, [{1}, {0}]), [set(), set()])
        with self.subTest(case="capacity_total_entries_exceeded"):
            with self.assertRaisesRegex(ValueError, r"entries across .* exceeding int32 capacity"):
                _broadcast_replicated_csr(
                    np.array([0, 1, 0, 1], dtype=np.int32),
                    np.array([0, 2, 4], dtype=np.int32),
                    n_worlds=3,
                    id_stride=2,
                    max_entries=10,
                )
        with self.subTest(case="capacity_shifted_id_exceeded"):
            with self.assertRaisesRegex(ValueError, r"index exceeds int32 capacity"):
                _broadcast_replicated_csr(
                    np.array([0, 2], dtype=np.int32),
                    np.array([0, 1, 2], dtype=np.int32),
                    n_worlds=3,
                    id_stride=5,
                    max_entries=10,
                )
        with self.subTest(case="capacity_exact_limit_succeeds"):
            vals_ok, offs_ok = _broadcast_replicated_csr(
                np.array([0, 1, 2, 3, 4], dtype=np.int32),
                np.array([0, 2, 5], dtype=np.int32),
                n_worlds=2,
                id_stride=5,
                max_entries=10,
            )
            np.testing.assert_array_equal(vals_ok, np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32))
            np.testing.assert_array_equal(offs_ok, np.array([0, 2, 5, 7, 10], dtype=np.int32))


add_function_test(TestCollision, "test_vertex_triangle_collision", test_vertex_triangle_collision, devices=devices)
add_function_test(TestCollision, "test_edge_edge_collision", test_edge_edge_collision, devices=devices)
add_function_test(TestCollision, "test_particle_collision", test_particle_collision, devices=devices)
add_function_test(TestCollision, "test_mesh_ground_collision_index", test_mesh_ground_collision_index, devices=devices)
add_function_test(
    TestCollision,
    "test_vertex_triangle_collision_same_world_detected",
    test_vertex_triangle_collision_same_world_detected,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_vertex_triangle_collision_cross_world_rejected",
    test_vertex_triangle_collision_cross_world_rejected,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_edge_edge_collision_same_world_detected",
    test_edge_edge_collision_same_world_detected,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_edge_edge_collision_cross_world_rejected",
    test_edge_edge_collision_cross_world_rejected,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_vertex_triangle_collision_same_world_in_multiworld_detected",
    test_vertex_triangle_collision_same_world_in_multiworld_detected,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_edge_edge_collision_same_world_in_multiworld_detected",
    test_edge_edge_collision_same_world_in_multiworld_detected,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_triangle_triangle_intersection_world_filtering",
    test_triangle_triangle_intersection_world_filtering,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_triangle_triangle_intersection_nearly_coplanar",
    test_triangle_triangle_intersection_nearly_coplanar,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_global_soft_primitives_filter_compatible_worlds",
    test_global_soft_primitives_filter_compatible_worlds,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_multiworld_soft_collision_rebuild_preserves_filtering",
    test_multiworld_soft_collision_rebuild_preserves_filtering,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_trimesh_collision_detection_cuda_graph_capturable",
    test_trimesh_collision_detection_cuda_graph_capturable,
    devices=get_cuda_test_devices(),
)
add_function_test(TestCollision, "test_collision_filtering", test_collision_filtering, devices=devices)
add_function_test(
    TestCollision,
    "test_collision_detector_requires_adjacency",
    test_collision_detector_requires_adjacency,
    devices=devices,
)
add_function_test(TestCollision, "test_collision_filter_decouple", test_collision_filter_decouple, devices=devices)
add_function_test(TestCollision, "test_edge_topology_reciprocity", test_edge_topology_reciprocity, devices=devices)
add_function_test(
    TestCollision,
    "test_collision_info_injection",
    test_collision_info_injection,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_pipeline_soft_self_contact",
    test_pipeline_soft_self_contact,
    devices=devices,
)
add_function_test(
    TestCollision,
    "test_soft_self_contact_buffer_validation",
    test_soft_self_contact_buffer_validation,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
