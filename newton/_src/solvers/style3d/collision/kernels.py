# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import warp as wp

from newton._src.sim import ShapeFrictionMode
from newton._src.solvers.solver import contact_friction_mode
from newton._src.solvers.vbd.rigid_vbd_kernels import evaluate_body_particle_contact

_vec7i = wp.types.vector(7, wp.int32)


@wp.func
def _self_contact_worlds_compatible(particle_world: wp.array[int], vertices: Any) -> bool:
    """Allow global particles and at most one distinct local world per contact."""
    world = int(-1)
    for i in range(wp.static(len(vertices))):
        # A boundary edge can lack one of the vertices used for its untangling direction.
        if vertices[i] >= 0:
            owner = particle_world[vertices[i]]
            if owner != -1:
                if world != -1 and world != owner:
                    return False
                world = owner
    return True


@wp.func
def _self_friction_tangent(normal: wp.vec3, gain: float) -> wp.mat33:
    # Form the Gram matrix without subtracting an outer product of a rounded unit normal.
    cross = wp.skew(wp.sqrt(gain) * normal)
    return wp.transpose(cross) @ cross


@wp.func
def _self_friction(
    normal: wp.vec3,
    normal_load: float,
    displacement: wp.vec3,
    mu: float,
    eps_u: float,
) -> tuple[wp.vec3, wp.mat33, float]:
    slip = displacement - normal * wp.dot(normal, displacement)
    denominator = wp.max(wp.length(slip), eps_u)
    if denominator <= 0.0 or not wp.isfinite(denominator):
        return wp.vec3(0.0), wp.identity(3, float) * 0.0, 0.0
    # The bounded slip ratio can give a representable force even when the secant gain overflows.
    force = -mu * (normal_load * (slip / denominator))
    if not wp.isfinite(force):
        return wp.vec3(0.0), wp.identity(3, float) * 0.0, 0.0
    gain = (mu / denominator) * normal_load
    if not wp.isfinite(gain):
        return force, wp.identity(3, float) * 0.0, 0.0
    return force, _self_friction_tangent(normal, gain), gain


@wp.func
def triangle_normal(A: wp.vec3, B: wp.vec3, C: wp.vec3):
    n = wp.cross(B - A, C - A)
    ln = wp.length(n)
    return wp.vec3(0.0) if ln < 1.0e-12 else (n / ln)


@wp.func
def triangle_barycentric(A: wp.vec3, B: wp.vec3, C: wp.vec3, P: wp.vec3):
    v0 = A - C
    v1 = B - C
    v2 = P - C
    dot00 = wp.dot(v0, v0)
    dot01 = wp.dot(v0, v1)
    dot02 = wp.dot(v0, v2)
    dot11 = wp.dot(v1, v1)
    dot12 = wp.dot(v1, v2)
    denom = dot00 * dot11 - dot01 * dot01
    invDenom = 0.0 if wp.abs(denom) < 1.0e-12 else 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * invDenom
    v = (dot00 * dot12 - dot01 * dot02) * invDenom
    return wp.vec3(u, v, 1.0 - u - v)


@wp.kernel
def hessian_multiply_kernel(
    hessian_diags: wp.array[wp.mat33],
    x: wp.array[wp.vec3],
    # outputs
    Hx: wp.array[wp.vec3],
):
    tid = wp.tid()
    Hx[tid] = hessian_diags[tid] * x[tid]


@wp.kernel
def eval_body_contact_kernel(
    # inputs
    dt: float,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    # body-particle contact
    soft_contact_ke: float,
    soft_contact_kd: float,
    friction_mu: float,
    friction_epsilon: float,
    particle_radius: wp.array[float],
    soft_contact_particle: wp.array[int],
    contact_count: wp.array[int],
    contact_max: int,
    shape_material_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    # Optional outputs: particle forces, Hessians, and shape-side wrenches.
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
    contact_f: wp.array[wp.spatial_vector],
):
    t_id = wp.tid()

    particle_body_contact_count = wp.min(contact_max, contact_count[0])

    if t_id < particle_body_contact_count:
        particle_idx = soft_contact_particle[t_id]
        contact_mu = friction_mu
        if contact_friction_mode(shape_material_friction_mode, contact_shape[t_id], -1) == int(ShapeFrictionMode.NONE):
            contact_mu = 0.0
        body_contact_force, body_contact_hessian = evaluate_body_particle_contact(
            particle_idx,
            pos[particle_idx],
            pos_prev[particle_idx],
            t_id,
            soft_contact_ke,
            soft_contact_kd,
            contact_mu,
            friction_epsilon,
            particle_radius,
            shape_material_mu,
            shape_body,
            body_q,
            body_q_prev,
            body_qd,
            body_com,
            contact_shape,
            contact_body_pos,
            contact_body_vel,
            contact_normal,
            shape_margin,
            dt,
        )
        if forces:
            wp.atomic_add(forces, particle_idx, body_contact_force)
        if hessians:
            wp.atomic_add(hessians, particle_idx, body_contact_hessian)
        if contact_f:
            body = shape_body[contact_shape[t_id]]
            pose = wp.transform_identity()
            center = wp.vec3(0.0)
            if body >= 0:
                pose = body_q[body]
                center = wp.transform_point(pose, body_com[body])
            point = wp.transform_point(pose, contact_body_pos[t_id])
            force = -body_contact_force
            contact_f[t_id] = wp.spatial_vector(force, wp.cross(point - center, force))


@wp.kernel(module="unique")
def handle_vertex_triangle_contacts_kernel(
    thickness: float,
    stiff_factor: float,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[int],
    particle_world: wp.array[int],
    broad_phase_vf: wp.array2d[int],
    static_diags: wp.array[float],
    pos_prev: wp.array[wp.vec3],
    mu: float,
    eps_u: float,
    untangling_faces: wp.array[int],
    # outputs
    forces: wp.array[wp.vec3],
    hessian_diags: wp.array[wp.mat33],
    friction_normals: wp.array2d[wp.vec3],
    friction_params: wp.array2d[wp.vec3],
):
    vid = wp.tid()

    x0 = pos[vid]
    force0 = wp.vec3(0.0)
    hess0 = wp.identity(n=3, dtype=float) * 0.0
    vert_stiff = static_diags[vid]
    is_collided = wp.int32(0)

    count = broad_phase_vf[0, vid]
    for i in range(count):
        if friction_params:
            friction_params[i, vid] = wp.vec3(0.0)
        fid = broad_phase_vf[i + 1, vid]
        face = wp.vec3i(tri_indices[fid, 0], tri_indices[fid, 1], tri_indices[fid, 2])
        x1 = pos[face[0]]
        x2 = pos[face[1]]
        x3 = pos[face[2]]
        tri_normal = triangle_normal(x1, x2, x3)
        dist = wp.dot(x0 - x1, tri_normal)
        p = x0 - tri_normal * dist
        bary_coord = triangle_barycentric(x1, x2, x3, p)

        if wp.abs(dist) > thickness:
            continue
        if bary_coord[0] < 0.0 or bary_coord[1] < 0.0 or bary_coord[2] < 0.0:
            continue  # is outside triangle

        face_stiff = (static_diags[face[0]] + static_diags[face[1]] + static_diags[face[2]]) / 3.0
        stiff = stiff_factor * (vert_stiff * face_stiff) / (vert_stiff + face_stiff)

        force = stiff * tri_normal * (thickness - wp.abs(dist)) * wp.sign(dist)
        hess = stiff * wp.outer(tri_normal, tri_normal)

        if (
            mu > 0.0
            and _self_contact_worlds_compatible(particle_world, wp.vec4i(vid, face[0], face[1], face[2]))
            and (not untangling_faces or untangling_faces[fid] == 0)
        ):
            displacement = (
                (x0 - pos_prev[vid])
                - bary_coord[0] * (x1 - pos_prev[face[0]])
                - bary_coord[1] * (x2 - pos_prev[face[1]])
                - bary_coord[2] * (x3 - pos_prev[face[2]])
            )
            friction, Ht, gain = _self_friction(tri_normal, wp.length(force), displacement, mu, eps_u)
            force += friction
            hess += Ht
            friction_normals[i, vid] = tri_normal
            friction_params[i, vid] = wp.vec3(bary_coord[0], bary_coord[1], gain)

        force0 += force
        wp.atomic_add(forces, face[0], -force * bary_coord[0])
        wp.atomic_add(forces, face[1], -force * bary_coord[1])
        wp.atomic_add(forces, face[2], -force * bary_coord[2])

        hess0 += hess
        wp.atomic_add(hessian_diags, face[0], hess * bary_coord[0] * bary_coord[0])
        wp.atomic_add(hessian_diags, face[1], hess * bary_coord[1] * bary_coord[1])
        wp.atomic_add(hessian_diags, face[2], hess * bary_coord[2] * bary_coord[2])
        is_collided = 1

    if is_collided != 0:
        wp.atomic_add(forces, vid, force0)
        wp.atomic_add(hessian_diags, vid, hess0)


@wp.kernel(module="unique")
def handle_edge_edge_contacts_kernel(
    thickness: float,
    stiff_factor: float,
    pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[int],
    particle_world: wp.array[int],
    broad_phase_ee: wp.array2d[int],
    static_diags: wp.array[float],
    pos_prev: wp.array[wp.vec3],
    mu: float,
    eps_u: float,
    untangling_edges: wp.array[int],
    # outputs
    forces: wp.array[wp.vec3],
    hessian_diags: wp.array[wp.mat33],
    friction_normals: wp.array2d[wp.vec3],
    friction_params: wp.array2d[wp.vec3],
):
    eid = wp.tid()
    column = pos.shape[0] + eid
    edge0 = wp.vec4i(edge_indices[eid, 2], edge_indices[eid, 3], edge_indices[eid, 0], edge_indices[eid, 1])
    x0 = pos[edge0[0]]
    x1 = pos[edge0[1]]
    len0 = wp.length(x0 - x1)

    force0 = wp.vec3(0.0)
    force1 = wp.vec3(0.0)
    hess0 = wp.identity(n=3, dtype=float) * 0.0
    hess1 = wp.identity(n=3, dtype=float) * 0.0
    stiff_0 = (static_diags[edge0[0]] + static_diags[edge0[1]]) / 2.0
    is_collided = wp.int32(0)

    count = broad_phase_ee[0, eid]
    for i in range(count):
        if friction_params:
            friction_params[i, column] = wp.vec3(0.0)
        idx = broad_phase_ee[i + 1, eid]
        edge1 = wp.vec4i(edge_indices[idx, 2], edge_indices[idx, 3], edge_indices[idx, 0], edge_indices[idx, 1])
        x2, x3 = pos[edge1[0]], pos[edge1[1]]
        edge_edge_parallel_epsilon = wp.float32(1e-5)

        st = wp.closest_point_edge_edge(x0, x1, x2, x3, edge_edge_parallel_epsilon)
        s, t = st[0], st[1]

        if (s <= 0) or (s >= 1) or (t <= 0) or (t >= 1):
            continue

        c1 = wp.lerp(x0, x1, s)
        c2 = wp.lerp(x2, x3, t)
        dir = c1 - c2
        dist = wp.length(dir)
        limited_thickness = thickness

        len1 = wp.length(x2 - x3)
        avg_len = (len0 + len1) * 0.5
        if edge0[2] == edge1[0] or edge0[3] == edge1[0]:
            limited_thickness = wp.min(limited_thickness, avg_len * 0.5)
        elif edge0[2] == edge1[1] or edge0[3] == edge1[1]:
            limited_thickness = wp.min(limited_thickness, avg_len * 0.5)
        if edge1[2] == edge0[0] or edge1[3] == edge0[0]:
            limited_thickness = wp.min(limited_thickness, avg_len * 0.5)
        elif edge1[2] == edge0[1] or edge1[3] == edge0[1]:
            limited_thickness = wp.min(limited_thickness, avg_len * 0.5)

        if 1e-6 < dist < limited_thickness:
            stiff_1 = (static_diags[edge1[0]] + static_diags[edge1[1]]) / 2.0
            stiff = stiff_factor * (stiff_0 * stiff_1) / (stiff_0 + stiff_1)

            dir = wp.normalize(dir)
            force = stiff * dir * (limited_thickness - dist)
            hess = stiff * wp.outer(dir, dir)

            if (
                mu > 0.0
                and _self_contact_worlds_compatible(particle_world, wp.vec4i(edge0[0], edge0[1], edge1[0], edge1[1]))
                and (not untangling_edges or (untangling_edges[eid] == 0 and untangling_edges[idx] == 0))
            ):
                displacement = wp.lerp(x0 - pos_prev[edge0[0]], x1 - pos_prev[edge0[1]], s) - wp.lerp(
                    x2 - pos_prev[edge1[0]], x3 - pos_prev[edge1[1]], t
                )
                friction, Ht, gain = _self_friction(dir, stiff * (limited_thickness - dist), displacement, mu, eps_u)
                force += friction
                hess += Ht
                friction_normals[i, column] = dir
                friction_params[i, column] = wp.vec3(s, t, gain)

            force0 += force * (1.0 - s)
            force1 += force * s
            wp.atomic_add(forces, edge1[0], -force * (1.0 - t))
            wp.atomic_add(forces, edge1[1], -force * t)

            hess0 += hess * (1.0 - s) * (1.0 - s)
            hess1 += hess * s * s
            wp.atomic_add(hessian_diags, edge1[0], hess * (1.0 - t) * (1.0 - t))
            wp.atomic_add(hessian_diags, edge1[1], hess * t * t)
            is_collided = 1

    if is_collided != 0:
        wp.atomic_add(forces, edge0[0], force0)
        wp.atomic_add(forces, edge0[1], force1)
        wp.atomic_add(hessian_diags, edge0[0], hess0)
        wp.atomic_add(hessian_diags, edge0[1], hess1)


@wp.kernel(module="unique")
def self_friction_multiply_kernel(
    friction_normals: wp.array2d[wp.vec3],
    friction_params: wp.array2d[wp.vec3],
    broad_phase_vf: wp.array2d[int],
    broad_phase_ee: wp.array2d[int],
    tri_indices: wp.array2d[int],
    edge_indices: wp.array2d[int],
    x: wp.array[wp.vec3],
    Hx: wp.array[wp.vec3],
):
    """Add the off-diagonal tangential blocks for vertex-triangle and edge-edge contacts."""
    column = wp.tid()
    eid = column - x.shape[0]
    count = int(0)
    if eid < 0:
        if broad_phase_vf:
            count = broad_phase_vf[0, column]
    elif broad_phase_ee:
        count = broad_phase_ee[0, eid]

    # Every candidate in this column shares the source vertex or edge.
    source0 = wp.vec3(0.0)
    source1 = wp.vec3(0.0)
    ids = wp.vec4i(-1)
    for i in range(count):
        params = friction_params[i, column]
        gain = params[2]
        if gain == 0.0:
            continue
        tangent = _self_friction_tangent(friction_normals[i, column], gain)
        s, t = params[0], params[1]
        if eid < 0:
            fid = broad_phase_vf[i + 1, column]
            ids = wp.vec4i(column, tri_indices[fid, 0], tri_indices[fid, 1], tri_indices[fid, 2])
            weights = wp.vec4(1.0, -s, -t, -(1.0 - s - t))
        else:
            other = broad_phase_ee[i + 1, eid]
            ids = wp.vec4i(edge_indices[eid, 2], edge_indices[eid, 3], edge_indices[other, 2], edge_indices[other, 3])
            weights = wp.vec4(1.0 - s, s, -(1.0 - t), -t)

        dx = wp.vec3(0.0)
        for j in range(4):
            dx += weights[j] * x[ids[j]]
        for j in range(4):
            # The diagonal blocks already enter both the product and the Jacobi preconditioner.
            delta = dx - weights[j] * x[ids[j]]
            product = weights[j] * (tangent * delta)
            if wp.static(j == 0):
                source0 += product
            elif j == 1 and eid >= 0:
                source1 += product
            else:
                wp.atomic_add(Hx, ids[j], product)

    if ids[0] >= 0:
        wp.atomic_add(Hx, ids[0], source0)
        if eid >= 0:
            wp.atomic_add(Hx, ids[1], source1)


@wp.func
def intersection_gradient_vector(R: wp.vec3, E: wp.vec3, N: wp.vec3):
    """
    Reference: Resolving Surface Collisions through Intersection Contour Minimization, Pascal Volino & Magnenat-Thalmann, 2006.

    Args:
        R: The direction of the intersection segment
        E: Direction vector of the edge
        N: The normals of the polygons
    """
    dot_EN = wp.dot(E, N)
    if wp.abs(dot_EN) > 1e-6:
        return R - 2.0 * N * wp.dot(E, R) / dot_EN
    else:
        return R


@wp.kernel(module="unique")
def solve_untangling_kernel(
    thickness: float,
    stiff_factor: float,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[int],
    edge_indices: wp.array2d[int],
    particle_world: wp.array[int],
    broad_phase_ef: wp.array2d[int],
    static_diags: wp.array[float],
    # outputs
    forces: wp.array[wp.vec3],
    hessian_diags: wp.array[wp.mat33],
    untangling_faces: wp.array[int],
    untangling_edges: wp.array[int],
):
    eid = wp.tid()
    edge = wp.vec4i(edge_indices[eid, 2], edge_indices[eid, 3], edge_indices[eid, 0], edge_indices[eid, 1])
    v0 = pos[edge[0]]
    v1 = pos[edge[1]]

    # Skip invalid edge
    len0 = wp.length(v0 - v1)
    if len0 < 5e-4:
        return

    force0 = wp.vec3(0.0)
    force1 = wp.vec3(0.0)
    hess0 = wp.identity(n=3, dtype=float) * 0.0
    hess1 = wp.identity(n=3, dtype=float) * 0.0
    stiff_0 = (static_diags[edge[0]] + static_diags[edge[1]]) / 2.0
    is_collided = wp.int32(0)
    suppress_edge_friction = bool(False)

    # Edge direction
    E = wp.normalize(v0 - v1)
    N2 = wp.vec3(0.0) if edge[2] < 0 else triangle_normal(v0, v1, pos[edge[2]])
    N3 = wp.vec3(0.0) if edge[3] < 0 else triangle_normal(v0, v1, pos[edge[3]])

    count = broad_phase_ef[0, eid]
    for i in range(count):
        fid = broad_phase_ef[i + 1, eid]
        face = wp.vec3i(tri_indices[fid, 0], tri_indices[fid, 1], tri_indices[fid, 2])

        if face[0] == edge[0] or face[0] == edge[1]:
            continue
        if face[1] == edge[0] or face[1] == edge[1]:
            continue
        if face[2] == edge[0] or face[2] == edge[1]:
            continue

        x0 = pos[face[0]]
        x1 = pos[face[1]]
        x2 = pos[face[2]]
        face_normal = wp.cross(x1 - x0, x2 - x1)
        normal_len = wp.length(face_normal)
        if normal_len < 1e-8:
            continue  # invalid triangle

        face_normal = wp.normalize(face_normal)
        d1 = wp.dot(face_normal, v0 - x0)
        d2 = wp.dot(face_normal, v1 - x0)
        if d1 * d2 >= 0.0:
            continue  # on same side

        d1, d2 = wp.abs(d1), wp.abs(d2)
        hit_point = (v0 * d2 + v1 * d1) / (d2 + d1)
        bary_coord = triangle_barycentric(x0, x1, x2, hit_point)

        if (bary_coord[0] < 1e-2) or (bary_coord[1] < 1e-2) or (bary_coord[2] < 1e-2):
            continue  # hit outside

        G = wp.vec3(0.0)

        if edge[2] >= 0:
            R = wp.cross(face_normal, N2)
            R = wp.vec3(0.0) if wp.length(R) < 1e-6 else wp.normalize(R)
            if wp.dot(wp.cross(E, R), wp.cross(E, pos[edge[2]] - hit_point)) < 0.0:
                R *= -1.0
            G += intersection_gradient_vector(R, E, face_normal)

        if edge[3] >= 0:
            R = wp.cross(face_normal, N3)
            R = wp.vec3(0.0) if wp.length(R) < 1e-6 else wp.normalize(R)
            if wp.dot(wp.cross(E, R), wp.cross(E, pos[edge[3]] - hit_point)) < 0.0:
                R *= -1.0
            G += intersection_gradient_vector(R, E, face_normal)

        if wp.length(G) < 1.0e-12:
            continue
        G = wp.normalize(G)
        if untangling_faces and _self_contact_worlds_compatible(
            particle_world, _vec7i(edge[0], edge[1], edge[2], edge[3], face[0], face[1], face[2])
        ):
            wp.atomic_max(untangling_faces, fid, 1)
            suppress_edge_friction = True

        # Can be precomputed
        stiff_1 = (static_diags[face[0]] + static_diags[face[1]] + static_diags[face[2]]) / 3.0
        stiff = stiff_factor * (stiff_0 * stiff_1) / (stiff_0 + stiff_1)
        disp = 2.0 * thickness

        force = stiff * G * disp
        hess = stiff * wp.outer(G, G)
        edge_bary = wp.vec2(d2, d1) / (d1 + d2)

        force0 += force * edge_bary[0]
        force1 += force * edge_bary[1]
        hess0 += hess * edge_bary[0] * edge_bary[0]
        hess1 += hess * edge_bary[1] * edge_bary[1]

        wp.atomic_add(forces, face[0], -force * bary_coord[0])
        wp.atomic_add(forces, face[1], -force * bary_coord[1])
        wp.atomic_add(forces, face[2], -force * bary_coord[2])

        wp.atomic_add(hessian_diags, face[0], hess * bary_coord[0] * bary_coord[0])
        wp.atomic_add(hessian_diags, face[1], hess * bary_coord[1] * bary_coord[1])
        wp.atomic_add(hessian_diags, face[2], hess * bary_coord[2] * bary_coord[2])

        is_collided = 1

    if is_collided != 0:
        if suppress_edge_friction:
            untangling_edges[eid] = 1
        wp.atomic_add(forces, edge[0], force0)
        wp.atomic_add(forces, edge[1], force1)
        wp.atomic_add(hessian_diags, edge[0], hess0)
        wp.atomic_add(hessian_diags, edge[1], hess1)
