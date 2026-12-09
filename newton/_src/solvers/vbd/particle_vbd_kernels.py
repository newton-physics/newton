# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Particle/soft-body VBD helper routines.

This module is intended to host the particle/soft-body specific parts of the
VBD solver (cloth, springs, triangles, tets, particle contacts, etc.).

The high-level :class:`SolverVBD` interface should remain in
``solver_vbd.py`` and call into functions defined here.
"""

from __future__ import annotations

import functools

import warp as wp

from newton._src.math import orthonormal_basis
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    _attachment_auto_rho,
    _eval_body_particle_contact,
    _eval_soft_ef_contact,
    _reset_world_selected,
    dat_separation_epsilon,
    evaluate_body_particle_attachment_particle_force_hessian,
    find_edge_edge_separator,
    find_vertex_triangle_separator,
    place_dat_division_plane,
    planar_truncation_t,
    record_world_residual,
)

from ...geometry import ParticleFlags
from ...geometry.kernels import triangle_closest_point
from ...geometry.soft_contacts_mesh import _soft_contact_force_enabled, _SoftContactFilterData
from ...geometry.tri_mesh_collision import (
    TriMeshCollisionInfo,
    get_edge_colliding_edges_count,
    get_vertex_colliding_triangles_count,
)
from ...utils.mesh import (
    MeshAdjacencyData,
    get_vertex_adjacent_edge_id_order,
    get_vertex_adjacent_face_id_order,
    get_vertex_adjacent_spring_id,
    get_vertex_adjacent_tet_id_order,
    get_vertex_num_adjacent_edges,
    get_vertex_num_adjacent_faces,
    get_vertex_num_adjacent_springs,
    get_vertex_num_adjacent_tets,
)
from ..solver import particle_is_kinematic

# TODO: Grab changes from Warp that has fixed the backward pass
# SolverVBD(enable_fast_math=True) also approximates sin/cos/tan/exp/log/pow; keep those out of this module
wp.set_module_options({"enable_backward": False})

VBD_DEBUG_PRINTING_OPTIONS = {
    # "elasticity_force_hessian",
    # "contact_force_hessian",
    # "contact_force_hessian_vt",
    # "contact_force_hessian_ee",
    # "overall_force_hessian",
    # "inertia_force_hessian",
    # "connectivity",
    # "contact_info",
}

NUM_THREADS_PER_COLLISION_PRIMITIVE = 4
TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE = 16


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    float r = v;
    r += __shfl_xor_sync(0xffffffffu, r, 8, 16);
    r += __shfl_xor_sync(0xffffffffu, r, 4, 16);
    r += __shfl_xor_sync(0xffffffffu, r, 2, 16);
    r += __shfl_xor_sync(0xffffffffu, r, 1, 16);
    return r;
    #else
    return v;
    #endif
    """
)
def _warp_half_reduce_sum(v: wp.float32) -> wp.float32: ...


class mat32(wp.types.matrix(shape=(3, 2), dtype=wp.float32)):
    pass


class mat99(wp.types.matrix(shape=(9, 9), dtype=wp.float32)):
    pass


class mat43(wp.types.matrix(shape=(4, 3), dtype=wp.float32)):
    pass


class vec9(wp.types.vector(length=9, dtype=wp.float32)):
    pass


@wp.func
def assemble_tet_vertex_force_and_hessian(
    dE_dF: vec9,
    H: mat99,
    m1: float,
    m2: float,
    m3: float,
):
    f = wp.vec3(
        -(dE_dF[0] * m1 + dE_dF[3] * m2 + dE_dF[6] * m3),
        -(dE_dF[1] * m1 + dE_dF[4] * m2 + dE_dF[7] * m3),
        -(dE_dF[2] * m1 + dE_dF[5] * m2 + dE_dF[8] * m3),
    )
    h = wp.mat33()

    h[0, 0] += (
        m1 * (H[0, 0] * m1 + H[3, 0] * m2 + H[6, 0] * m3)
        + m2 * (H[0, 3] * m1 + H[3, 3] * m2 + H[6, 3] * m3)
        + m3 * (H[0, 6] * m1 + H[3, 6] * m2 + H[6, 6] * m3)
    )

    h[1, 0] += (
        m1 * (H[1, 0] * m1 + H[4, 0] * m2 + H[7, 0] * m3)
        + m2 * (H[1, 3] * m1 + H[4, 3] * m2 + H[7, 3] * m3)
        + m3 * (H[1, 6] * m1 + H[4, 6] * m2 + H[7, 6] * m3)
    )

    h[2, 0] += (
        m1 * (H[2, 0] * m1 + H[5, 0] * m2 + H[8, 0] * m3)
        + m2 * (H[2, 3] * m1 + H[5, 3] * m2 + H[8, 3] * m3)
        + m3 * (H[2, 6] * m1 + H[5, 6] * m2 + H[8, 6] * m3)
    )

    h[0, 1] += (
        m1 * (H[0, 1] * m1 + H[3, 1] * m2 + H[6, 1] * m3)
        + m2 * (H[0, 4] * m1 + H[3, 4] * m2 + H[6, 4] * m3)
        + m3 * (H[0, 7] * m1 + H[3, 7] * m2 + H[6, 7] * m3)
    )

    h[1, 1] += (
        m1 * (H[1, 1] * m1 + H[4, 1] * m2 + H[7, 1] * m3)
        + m2 * (H[1, 4] * m1 + H[4, 4] * m2 + H[7, 4] * m3)
        + m3 * (H[1, 7] * m1 + H[4, 7] * m2 + H[7, 7] * m3)
    )

    h[2, 1] += (
        m1 * (H[2, 1] * m1 + H[5, 1] * m2 + H[8, 1] * m3)
        + m2 * (H[2, 4] * m1 + H[5, 4] * m2 + H[8, 4] * m3)
        + m3 * (H[2, 7] * m1 + H[5, 7] * m2 + H[8, 7] * m3)
    )

    h[0, 2] += (
        m1 * (H[0, 2] * m1 + H[3, 2] * m2 + H[6, 2] * m3)
        + m2 * (H[0, 5] * m1 + H[3, 5] * m2 + H[6, 5] * m3)
        + m3 * (H[0, 8] * m1 + H[3, 8] * m2 + H[6, 8] * m3)
    )

    h[1, 2] += (
        m1 * (H[1, 2] * m1 + H[4, 2] * m2 + H[7, 2] * m3)
        + m2 * (H[1, 5] * m1 + H[4, 5] * m2 + H[7, 5] * m3)
        + m3 * (H[1, 8] * m1 + H[4, 8] * m2 + H[7, 8] * m3)
    )

    h[2, 2] += (
        m1 * (H[2, 2] * m1 + H[5, 2] * m2 + H[8, 2] * m3)
        + m2 * (H[2, 5] * m1 + H[5, 5] * m2 + H[8, 5] * m3)
        + m3 * (H[2, 8] * m1 + H[5, 8] * m2 + H[8, 8] * m3)
    )

    return f, h


@wp.func
def evaluate_volumetric_neo_hookean_force_and_hessian(
    tet_id: int,
    v_order: int,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    tet_indices: wp.array2d[wp.int32],
    Dm_inv: wp.mat33,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
) -> tuple[wp.vec3, wp.mat33]:
    # ============ Get Vertices ============
    v0 = pos[tet_indices[tet_id, 0]]
    v1 = pos[tet_indices[tet_id, 1]]
    v2 = pos[tet_indices[tet_id, 2]]
    v3 = pos[tet_indices[tet_id, 3]]

    # ============ Compute rest volume from Dm_inv ============
    rest_volume = 1.0 / (wp.determinant(Dm_inv) * 6.0)

    # ============ Deformation Gradient ============
    Ds = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0)
    F = Ds * Dm_inv

    # ============ Flatten F to vec9 ============
    f = vec9(
        F[0, 0],
        F[1, 0],
        F[2, 0],
        F[0, 1],
        F[1, 1],
        F[2, 1],
        F[0, 2],
        F[1, 2],
        F[2, 2],
    )

    # ============ Useful Quantities ============
    J = wp.determinant(F)
    # Convert Lamé parameters to stable Neo-Hookean parameters per Smith et al.
    # 2018, §3.4 (eq. 13): the symbols (mu, lambda) appearing in the NH energy
    # are not directly the Lamé parameters; matching the small-strain limit
    # gives mu_NH = mu_Lamé, lambda_NH = lambda_Lamé + mu_Lamé.
    mu_nh = mu
    lmbd_nh = lmbd + mu
    # Guard against division by zero in lambda_NH
    lmbd_safe = wp.sign(lmbd_nh) * wp.max(wp.abs(lmbd_nh), 1e-6)
    alpha = 1.0 + mu_nh / lmbd_safe
    # Compute cofactor (adjugate) matrix directly for numerical stability when J ≈ 0
    cof = compute_cofactor(F)

    cof_vec = vec9(
        cof[0, 0],
        cof[1, 0],
        cof[2, 0],
        cof[0, 1],
        cof[1, 1],
        cof[2, 1],
        cof[0, 2],
        cof[1, 2],
        cof[2, 2],
    )

    # ============ Stress ============
    s = lmbd_nh * (J - alpha)
    P_vec = rest_volume * (mu_nh * f + s * cof_vec)

    # ============ Hessian ============
    # The full elastic Hessian also has an s * d^2 J / dF^2 term, but its
    # contribution to VBD's per-vertex 3x3 block is identically zero:
    # the Levi-Civita tensor in d^2 J / dF^2 contracts against (m^a x m^a),
    # which vanishes. Drop it; the remaining two terms are SPD by inspection.
    H = mu_nh * wp.identity(n=9, dtype=float) + lmbd_nh * wp.outer(cof_vec, cof_vec)
    H = rest_volume * H

    # ============ Assemble Pointwise Force ============
    if v_order == 0:
        m = wp.vec3(
            -(Dm_inv[0, 0] + Dm_inv[1, 0] + Dm_inv[2, 0]),
            -(Dm_inv[0, 1] + Dm_inv[1, 1] + Dm_inv[2, 1]),
            -(Dm_inv[0, 2] + Dm_inv[1, 2] + Dm_inv[2, 2]),
        )
    elif v_order == 1:
        m = wp.vec3(Dm_inv[0, 0], Dm_inv[0, 1], Dm_inv[0, 2])
    elif v_order == 2:
        m = wp.vec3(Dm_inv[1, 0], Dm_inv[1, 1], Dm_inv[1, 2])
    else:
        m = wp.vec3(Dm_inv[2, 0], Dm_inv[2, 1], Dm_inv[2, 2])

    force, hessian = assemble_tet_vertex_force_and_hessian(P_vec, H, m[0], m[1], m[2])

    # ============ Damping ============
    if damping > 0.0:
        inv_dt = 1.0 / dt

        v0_prev = pos_prev[tet_indices[tet_id, 0]]
        v1_prev = pos_prev[tet_indices[tet_id, 1]]
        v2_prev = pos_prev[tet_indices[tet_id, 2]]
        v3_prev = pos_prev[tet_indices[tet_id, 3]]

        Ds_prev = wp.matrix_from_cols(v1_prev - v0_prev, v2_prev - v0_prev, v3_prev - v0_prev)
        F_prev = Ds_prev * Dm_inv

        f0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
        f1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
        f2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
        f0_prev = wp.vec3(F_prev[0, 0], F_prev[1, 0], F_prev[2, 0])
        f1_prev = wp.vec3(F_prev[0, 1], F_prev[1, 1], F_prev[2, 1])
        f2_prev = wp.vec3(F_prev[0, 2], F_prev[1, 2], F_prev[2, 2])

        c00_rate = (wp.dot(f0, f0) - wp.dot(f0_prev, f0_prev)) * inv_dt
        c01_rate = (wp.dot(f0, f1) - wp.dot(f0_prev, f1_prev)) * inv_dt
        c02_rate = (wp.dot(f0, f2) - wp.dot(f0_prev, f2_prev)) * inv_dt
        c11_rate = (wp.dot(f1, f1) - wp.dot(f1_prev, f1_prev)) * inv_dt
        c12_rate = (wp.dot(f1, f2) - wp.dot(f1_prev, f2_prev)) * inv_dt
        c22_rate = (wp.dot(f2, f2) - wp.dot(f2_prev, f2_prev)) * inv_dt

        dc00_dx = 2.0 * m[0] * f0
        dc01_dx = m[0] * f1 + m[1] * f0
        dc02_dx = m[0] * f2 + m[2] * f0
        dc11_dx = 2.0 * m[1] * f1
        dc12_dx = m[1] * f2 + m[2] * f1
        dc22_dx = 2.0 * m[2] * f2

        f_damp = (
            c00_rate * dc00_dx
            + 2.0 * c01_rate * dc01_dx
            + 2.0 * c02_rate * dc02_dx
            + c11_rate * dc11_dx
            + 2.0 * c12_rate * dc12_dx
            + c22_rate * dc22_dx
        )
        force = force - rest_volume * damping * f_damp
        hessian = hessian + rest_volume * damping * inv_dt * (
            wp.outer(dc00_dx, dc00_dx)
            + 2.0 * wp.outer(dc01_dx, dc01_dx)
            + 2.0 * wp.outer(dc02_dx, dc02_dx)
            + wp.outer(dc11_dx, dc11_dx)
            + 2.0 * wp.outer(dc12_dx, dc12_dx)
            + wp.outer(dc22_dx, dc22_dx)
        )

    return force, hessian


# ============ Helper Functions ============


@wp.func
def compute_cofactor(F: wp.mat33) -> wp.mat33:
    """Compute the cofactor (adjugate) matrix directly without using inverse.

    This is numerically stable even when det(F) ≈ 0, unlike J * transpose(inverse(F)).
    """
    F11, F21, F31 = F[0, 0], F[1, 0], F[2, 0]
    F12, F22, F32 = F[0, 1], F[1, 1], F[2, 1]
    F13, F23, F33 = F[0, 2], F[1, 2], F[2, 2]

    return wp.mat33(
        F22 * F33 - F23 * F32,
        F23 * F31 - F21 * F33,
        F21 * F32 - F22 * F31,
        F13 * F32 - F12 * F33,
        F11 * F33 - F13 * F31,
        F12 * F31 - F11 * F32,
        F12 * F23 - F13 * F22,
        F13 * F21 - F11 * F23,
        F11 * F22 - F12 * F21,
    )


@wp.func
def _evaluate_membrane_from_vertices(
    v0: int,
    v1: int,
    v2: int,
    v_order: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    tri_pose: wp.mat22,
    area: float,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
):
    # Stable Neo-Hookean energy for 2D membranes (Smith et al. 2018 adapted to shells):
    #   psi = (mu/2)(I_c - 2) + (lambda/2)(J_s - alpha)^2
    # where I_c = tr(F^T F), J_s = sqrt(det(F^T F)) = area ratio,
    # alpha = 1 + mu/lambda (ensures zero stress at the rest configuration).

    x0 = pos[v0]
    x01 = pos[v1] - x0
    x02 = pos[v2] - x0

    DmInv00 = tri_pose[0, 0]
    DmInv01 = tri_pose[0, 1]
    DmInv10 = tri_pose[1, 0]
    DmInv11 = tri_pose[1, 1]

    # Deformation gradient F = [f0, f1] (3x2 as two column vectors)
    f0 = x01 * DmInv00 + x02 * DmInv10
    f1 = x01 * DmInv01 + x02 * DmInv11

    # The Gram determinant subtracts nearly equal large values for stretched,
    # almost collinear columns. Use the equivalent cross-product area instead.
    area_vector = wp.cross(f0, f1)
    J_s_sq = wp.length_sq(area_vector)
    J_s_sq = wp.max(J_s_sq, 1.0e-20)
    J_s = wp.sqrt(J_s_sq)
    inv_J_s = 1.0 / J_s
    normal = area_vector * inv_J_s

    # Convert Lamé parameters to stable Neo-Hookean parameters per Smith et al.
    # 2018, §3.4 (eq. 13): mu_NH = mu_Lamé, lambda_NH = lambda_Lamé + mu_Lamé.
    mu_nh = mu
    lmbd_nh = lmbd + mu
    lmbd_safe = wp.sign(lmbd_nh) * wp.max(wp.abs(lmbd_nh), 1.0e-6)
    alpha = 1.0 + mu_nh / lmbd_safe

    # Area derivatives in the same cross-product form avoid cancellation too.
    g0 = wp.cross(f1, normal)
    g1 = wp.cross(normal, f0)

    # First Piola-Kirchhoff stress: P = mu*F + lambda*(J_s - alpha)*[g0, g1]
    s = lmbd_nh * (J_s - alpha)
    P_col0 = mu_nh * f0 + s * g0
    P_col1 = mu_nh * f1 + s * g1

    # Vertex selection masks
    mask0 = float(v_order == 0)
    mask1 = float(v_order == 1)
    mask2 = float(v_order == 2)

    df0_dx = DmInv00 * (mask1 - mask0) + DmInv10 * (mask2 - mask0)
    df1_dx = DmInv01 * (mask1 - mask0) + DmInv11 * (mask2 - mask0)

    # Force: -(dψ/dF):(dF/dx)
    dpsi_dx = P_col0 * df0_dx + P_col1 * df1_dx
    force = -dpsi_dx

    # --- Hessian (per-vertex 3x3, SPD-projected) ---
    # max(0, s) is the tight PSD clamp for the membrane per-vertex block.
    # The volumetric-tet cancellation does not apply here (F is 3x2, J_s
    # non-polynomial), so the cofactor-derivative term must be kept.
    s_clamp = wp.max(0.0, s)
    r = s_clamp * inv_J_s
    c1 = lmbd_nh - r

    df0_dx_sq = df0_dx * df0_dx
    df1_dx_sq = df1_dx * df1_dx

    # Projected gradient of J_s w.r.t. vertex position
    dJ_dx = g0 * df0_dx + g1 * df1_dx
    # Cross-column vector for cofactor-derivative contraction
    w = f1 * df0_dx - f0 * df1_dx

    I_coeff = mu_nh * (df0_dx_sq + df1_dx_sq) + r * wp.length_sq(w)

    I33 = wp.identity(n=3, dtype=float)
    hessian = I_coeff * I33 + c1 * wp.outer(dJ_dx, dJ_dx) - r * wp.outer(w, w)

    # Objective damping based on the metric C = F^T F, so rigid rotations do not damp.
    if damping > 0.0:
        inv_dt = 1.0 / dt

        f0_dot_f0 = wp.dot(f0, f0)
        f1_dot_f1 = wp.dot(f1, f1)
        f0_dot_f1 = wp.dot(f0, f1)

        x0_prev = pos_anchor[v0]
        x01_prev = pos_anchor[v1] - x0_prev
        x02_prev = pos_anchor[v2] - x0_prev

        f0_prev = x01_prev * DmInv00 + x02_prev * DmInv10
        f1_prev = x01_prev * DmInv01 + x02_prev * DmInv11

        c00_rate = (f0_dot_f0 - wp.dot(f0_prev, f0_prev)) * inv_dt
        c01_rate = (f0_dot_f1 - wp.dot(f0_prev, f1_prev)) * inv_dt
        c11_rate = (f1_dot_f1 - wp.dot(f1_prev, f1_prev)) * inv_dt

        dc00_dx = 2.0 * df0_dx * f0
        dc01_dx = df0_dx * f1 + df1_dx * f0
        dc11_dx = 2.0 * df1_dx * f1

        f_damp = c00_rate * dc00_dx + 2.0 * c01_rate * dc01_dx + c11_rate * dc11_dx
        force += -damping * f_damp

        hessian += (
            damping
            * inv_dt
            * (wp.outer(dc00_dx, dc00_dx) + 2.0 * wp.outer(dc01_dx, dc01_dx) + wp.outer(dc11_dx, dc11_dx))
        )

    # Apply area scaling
    force *= area
    hessian *= area

    return force, hessian


@wp.func
def evaluate_neo_hookean_membrane_force_hessian(
    face: int,
    v_order: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_pose: wp.mat22,
    area: float,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
):
    return _evaluate_membrane_from_vertices(
        tri_indices[face, 0],
        tri_indices[face, 1],
        tri_indices[face, 2],
        v_order,
        pos,
        pos_anchor,
        tri_pose,
        area,
        mu,
        lmbd,
        damping,
        dt,
    )


@wp.func
def compute_normalized_vector_derivative(
    unnormalized_vec_length: float, normalized_vec: wp.vec3, unnormalized_vec_derivative: wp.mat33
) -> wp.mat33:
    projection_matrix = wp.identity(n=3, dtype=float) - wp.outer(normalized_vec, normalized_vec)

    # d(normalized_vec)/dx = (1/|unnormalized_vec|) * (I - normalized_vec * normalized_vec^T) * d(unnormalized_vec)/dx
    return (1.0 / unnormalized_vec_length) * projection_matrix * unnormalized_vec_derivative


@wp.func
def compute_angle_derivative(
    n1_hat: wp.vec3,
    n2_hat: wp.vec3,
    e_hat: wp.vec3,
    dn1hat_dx: wp.mat33,
    dn2hat_dx: wp.mat33,
    sin_theta: float,
    cos_theta: float,
    skew_n1: wp.mat33,
    skew_n2: wp.mat33,
) -> wp.vec3:
    dsin_dx = wp.transpose(skew_n1 * dn2hat_dx - skew_n2 * dn1hat_dx) * e_hat
    dcos_dx = wp.transpose(dn1hat_dx) * n2_hat + wp.transpose(dn2hat_dx) * n1_hat

    # dtheta/dx = dsin/dx * cos - dcos/dx * sin
    return dsin_dx * cos_theta - dcos_dx * sin_theta


@wp.func
def evaluate_dihedral_angle_based_bending_force_hessian(
    bending_index: int,
    v_order: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angle: wp.array[float],
    edge_rest_length: wp.array[float],
    stiffness: float,
    damping: float,
    dt: float,
    selected_corner_only: bool = False,
):
    # Skip invalid edges (boundary edges with missing opposite vertices)
    if edge_indices[bending_index, 0] == -1 or edge_indices[bending_index, 1] == -1:
        return wp.vec3(0.0), wp.mat33(0.0)

    edge_eps = 1.0e-6  # shortest hinge edge that gets a bending force [m]
    aspect_eps = 1.0e-2  # smallest triangle height over the hinge edge, relative to the edge length

    vi0 = edge_indices[bending_index, 0]
    vi1 = edge_indices[bending_index, 1]
    vi2 = edge_indices[bending_index, 2]
    vi3 = edge_indices[bending_index, 3]

    x0 = pos[vi0]  # opposite 0
    x1 = pos[vi1]  # opposite 1
    x2 = pos[vi2]  # edge start
    x3 = pos[vi3]  # edge end

    # Compute edge vectors
    x02 = x2 - x0
    x03 = x3 - x0
    x13 = x3 - x1
    x12 = x2 - x1
    e = x3 - x2

    # Compute normals
    n1 = wp.cross(x02, x03)
    n2 = wp.cross(x13, x12)

    n1_norm = wp.length(n1)
    n2_norm = wp.length(n2)
    e_norm = wp.length(e)

    # Early exit for degenerate cases. n1 and n2 are not normalized (their length is twice the triangle area), so
    # compare them with the squared edge length: a triangle is degenerate when its height is below aspect_eps
    # times the edge, at any mesh scale.
    area_eps = aspect_eps * e_norm * e_norm
    if e_norm < edge_eps or n1_norm < area_eps or n2_norm < area_eps:
        return wp.vec3(0.0), wp.mat33(0.0)

    n1_hat = n1 / n1_norm
    n2_hat = n2 / n2_norm
    e_hat = e / e_norm

    sin_theta = wp.dot(wp.cross(n1_hat, n2_hat), e_hat)
    cos_theta = wp.dot(n1_hat, n2_hat)
    theta = wp.atan2(sin_theta, cos_theta)

    rest_len = edge_rest_length[bending_index]
    k = stiffness * rest_len
    dE_dtheta = k * (theta - edge_rest_angle[bending_index])

    if selected_corner_only:
        # A triangle tile owns a single corner of this hinge.
        raw1_dx = wp.skew(e)
        raw2_dx = -raw1_dx
        if v_order == 2:
            raw1_dx = -wp.skew(x03)
            raw2_dx = wp.skew(x13)
        elif v_order == 3:
            raw1_dx = wp.skew(x02)
            raw2_dx = -wp.skew(x12)

        on_hinge = v_order == 2 or v_order == 3
        dn1hat_dx = wp.mat33(0.0)
        dn2hat_dx = wp.mat33(0.0)
        if v_order == 0 or on_hinge:
            dn1hat_dx = compute_normalized_vector_derivative(n1_norm, n1_hat, raw1_dx)
        if v_order == 1 or on_hinge:
            dn2hat_dx = compute_normalized_vector_derivative(n2_norm, n2_hat, raw2_dx)

        dtheta_dx = compute_angle_derivative(
            n1_hat, n2_hat, e_hat, dn1hat_dx, dn2hat_dx, sin_theta, cos_theta, wp.skew(n1_hat), wp.skew(n2_hat)
        )
    else:
        # Pre-compute skew matrices (shared across all angle derivative computations)
        skew_e = wp.skew(e)
        skew_x03 = wp.skew(x03)
        skew_x02 = wp.skew(x02)
        skew_x13 = wp.skew(x13)
        skew_x12 = wp.skew(x12)
        skew_n1 = wp.skew(n1_hat)
        skew_n2 = wp.skew(n2_hat)

        # Compute the derivatives of unit normals with respect to each vertex; required for computing angle derivatives
        dn1hat_dx0 = compute_normalized_vector_derivative(n1_norm, n1_hat, skew_e)
        dn2hat_dx0 = wp.mat33(0.0)

        dn1hat_dx1 = wp.mat33(0.0)
        dn2hat_dx1 = compute_normalized_vector_derivative(n2_norm, n2_hat, -skew_e)

        dn1hat_dx2 = compute_normalized_vector_derivative(n1_norm, n1_hat, -skew_x03)
        dn2hat_dx2 = compute_normalized_vector_derivative(n2_norm, n2_hat, skew_x13)

        dn1hat_dx3 = compute_normalized_vector_derivative(n1_norm, n1_hat, skew_x02)
        dn2hat_dx3 = compute_normalized_vector_derivative(n2_norm, n2_hat, -skew_x12)

        # Compute all angle derivatives (required for damping)
        dtheta_dx0 = compute_angle_derivative(
            n1_hat, n2_hat, e_hat, dn1hat_dx0, dn2hat_dx0, sin_theta, cos_theta, skew_n1, skew_n2
        )
        dtheta_dx1 = compute_angle_derivative(
            n1_hat, n2_hat, e_hat, dn1hat_dx1, dn2hat_dx1, sin_theta, cos_theta, skew_n1, skew_n2
        )
        dtheta_dx2 = compute_angle_derivative(
            n1_hat, n2_hat, e_hat, dn1hat_dx2, dn2hat_dx2, sin_theta, cos_theta, skew_n1, skew_n2
        )
        dtheta_dx3 = compute_angle_derivative(
            n1_hat, n2_hat, e_hat, dn1hat_dx3, dn2hat_dx3, sin_theta, cos_theta, skew_n1, skew_n2
        )

        # Use float masks for branch-free selection
        mask0 = float(v_order == 0)
        mask1 = float(v_order == 1)
        mask2 = float(v_order == 2)
        mask3 = float(v_order == 3)

        # Select the derivative for the current vertex without branching
        dtheta_dx = dtheta_dx0 * mask0 + dtheta_dx1 * mask1 + dtheta_dx2 * mask2 + dtheta_dx3 * mask3

    # Compute elastic force and hessian
    bending_force = -dE_dtheta * dtheta_dx
    gradient_outer = wp.outer(dtheta_dx, dtheta_dx)
    bending_hessian = k * gradient_outer

    if damping > 0.0:
        inv_dt = 1.0 / dt
        x_prev0 = pos_anchor[vi0]
        x_prev1 = pos_anchor[vi1]
        x_prev2 = pos_anchor[vi2]
        x_prev3 = pos_anchor[vi3]

        x02_prev = x_prev2 - x_prev0
        x03_prev = x_prev3 - x_prev0
        x13_prev = x_prev3 - x_prev1
        x12_prev = x_prev2 - x_prev1
        e_prev = x_prev3 - x_prev2

        n1_prev_raw = wp.cross(x02_prev, x03_prev)
        n2_prev_raw = wp.cross(x13_prev, x12_prev)
        n1_prev_norm = wp.length(n1_prev_raw)
        n2_prev_norm = wp.length(n2_prev_raw)
        e_prev_norm = wp.length(e_prev)
        area_eps_prev = aspect_eps * e_prev_norm * e_prev_norm
        if e_prev_norm < edge_eps or n1_prev_norm < area_eps_prev or n2_prev_norm < area_eps_prev:
            return bending_force, bending_hessian

        n1_prev = n1_prev_raw / n1_prev_norm
        n2_prev = n2_prev_raw / n2_prev_norm
        e_hat_prev = e_prev / e_prev_norm

        sin_theta_prev = wp.dot(wp.cross(n1_prev, n2_prev), e_hat_prev)
        cos_theta_prev = wp.dot(n1_prev, n2_prev)
        theta_prev = wp.atan2(sin_theta_prev, cos_theta_prev)

        dtheta = theta - theta_prev
        if dtheta > 3.141592653589793:
            dtheta = dtheta - 6.283185307179586
        elif dtheta < -3.141592653589793:
            dtheta = dtheta + 6.283185307179586

        dtheta_dt = dtheta * inv_dt

        damping_force = -damping * rest_len * dtheta_dt * dtheta_dx
        damping_hessian = damping * rest_len * inv_dt * gradient_outer

        bending_force = bending_force + damping_force
        bending_hessian = bending_hessian + damping_hessian

    return bending_force, bending_hessian


@wp.func
def evaluate_self_contact_force_norm(dis: float, collision_radius: float, k: float):
    # Adjust distance and calculate penetration depth

    penetration_depth = collision_radius - dis

    # Initialize outputs
    dEdD = wp.float32(0.0)
    d2E_dDdD = wp.float32(0.0)

    # C2 continuity calculation; d_min follows tau for radii below 20 um so the
    # barrier interval (d_min, tau) never empties.
    tau = collision_radius * 0.5
    d_min = wp.min(1.0e-5, 0.5 * tau)
    if tau > dis > d_min:
        # Log-barrier region: E ∝ -ln(dis)
        k2 = tau * tau * k
        dEdD = -k2 / dis
        d2E_dDdD = k2 / (dis * dis)
    elif dis <= d_min:
        # Quadratic extension below d_min (Taylor of the log-barrier at d_min)
        # preserving C2 continuity: constant Hessian, linear gradient
        k2 = tau * tau * k
        d_min_sq = d_min * d_min
        dEdD = k2 * (dis - 2.0 * d_min) / d_min_sq
        d2E_dDdD = k2 / d_min_sq
    else:
        dEdD = -k * penetration_depth
        d2E_dDdD = k

    return dEdD, d2E_dDdD


@wp.func
def damp_collision(
    gap_rate: float,
    b_i: float,
    collision_normal: wp.vec3,
    collision_damping: float,
    dt: float,
):
    """Damp collision with the contact gap rate, not absolute vertex motion.

    ``gap_rate`` is the change of the contact distance over the substep divided by
    ``dt``; the distance at the anchor positions comes from its own closest point, so
    a rigid motion of the contact pair gives zero. The force acts along the current
    contact normal, the gradient of that distance.

    The force and its Hessian apply only while the gap closes faster than 1e-6 m/s.
    """
    if gap_rate < -1.0e-6:
        n_outer = wp.outer(collision_normal, collision_normal)
        damping_force = -collision_damping * gap_rate * b_i * collision_normal
        damping_hessian = (collision_damping / dt) * b_i * b_i * n_outer
        return damping_force, damping_hessian
    else:
        return wp.vec3(0.0), wp.mat33(0.0)


@wp.func
def same_color_contact_hessian_scales(weights: wp.vec4, same_color: wp.vec4):
    """Factors that turn the contact Hessian blocks ``w_i^2 B`` into ``|w_i| S B``.

    A self-contact couples its four vertices through ``H_ij = w_i w_j B``, with the
    signed closest-point weights ``w_i`` and the positive semidefinite pair matrix
    ``B``. VBD solves every vertex of one color at the same time, each with its own
    block ``w_i^2 B``. When a contact has more than one vertex in that color, these
    blocks underestimate the curvature of the simultaneous step and the vertices
    overshoot. With ``S`` the sum of ``|w_j|`` over the contact vertices solved in the
    current color, Cauchy-Schwarz gives
    ``||sum_j w_j d_j||_B^2 <= S sum_j |w_j| ||d_j||_B^2`` for their displacements
    ``d_j``, so the blocks ``|w_i| S B`` bound the coupled contact curvature.

    Args:
        weights: Signed closest-point weights of the four contact vertices.
        same_color: One for each contact vertex that the current color solves, zero
            otherwise. All zeros leaves every block unchanged.

    Returns:
        Per-vertex factors ``S / |w_i|`` for the vertices marked in ``same_color``
        and one for the others.
    """
    weight_sum = float(0.0)
    for j in range(4):
        weight_sum += same_color[j] * wp.abs(weights[j])
    scales = wp.vec4(1.0)
    for j in range(4):
        w = wp.abs(weights[j])
        if same_color[j] > 0.0 and w > 1.0e-12:
            scales[j] = weight_sum / w
    return scales


@wp.func
def evaluate_edge_edge_contact_2_vertices(
    e1: int,
    e2: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    collision_radius: float,
    collision_stiffness: float,
    collision_damping: float,
    friction_coefficient: float,
    friction_epsilon: float,
    dt: float,
    edge_edge_parallel_epsilon: float,
    same_color: wp.vec4 = wp.vec4(0.0),  # noqa: B008  # Warp bakes @wp.func defaults at compile time
):
    r"""
    Returns the edge-edge contact force and hessian, including the friction force.
    Args:
        v:
        v_order: \in {0, 1, 2, 3}, 0, 1 is vertex 0, 1 of e1, 2,3 is vertex 0, 1 of e2
        e0
        e1
        pos
        edge_indices
        collision_radius
        collision_stiffness
        dt
        same_color: Marks the vertices (e1 v0, e1 v1, e2 v0, e2 v1) whose Hessian blocks
            are scaled by :func:`same_color_contact_hessian_scales`; zeros disable it.
    """
    e1_v1 = edge_indices[e1, 2]
    e1_v2 = edge_indices[e1, 3]

    e1_v1_pos = pos[e1_v1]
    e1_v2_pos = pos[e1_v2]

    e2_v1 = edge_indices[e2, 2]
    e2_v2 = edge_indices[e2, 3]

    e2_v1_pos = pos[e2_v1]
    e2_v2_pos = pos[e2_v2]

    st = wp.closest_point_edge_edge(e1_v1_pos, e1_v2_pos, e2_v1_pos, e2_v2_pos, edge_edge_parallel_epsilon)
    s = st[0]
    t = st[1]
    e1_vec = e1_v2_pos - e1_v1_pos
    e2_vec = e2_v2_pos - e2_v1_pos
    c1 = e1_v1_pos + e1_vec * s
    c2 = e2_v1_pos + e2_vec * t

    # c1, c2, s, t = closest_point_edge_edge_2(e1_v1_pos, e1_v2_pos, e2_v1_pos, e2_v2_pos)

    diff = c1 - c2
    dis = st[2]
    collision_normal = diff / dis

    if 0.0 < dis < collision_radius:
        bs = wp.vec4(1.0 - s, s, -1.0 + t, -t)

        dEdD, d2E_dDdD = evaluate_self_contact_force_norm(dis, collision_radius, collision_stiffness)

        collision_force = -dEdD * collision_normal
        collision_hessian = d2E_dDdD * wp.outer(collision_normal, collision_normal)

        # friction
        c1_prev = pos_anchor[e1_v1] + (pos_anchor[e1_v2] - pos_anchor[e1_v1]) * s
        c2_prev = pos_anchor[e2_v1] + (pos_anchor[e2_v2] - pos_anchor[e2_v1]) * t

        dx = (c1 - c1_prev) - (c2 - c2_prev)
        axis_1, axis_2 = orthonormal_basis(collision_normal)

        T = mat32(
            axis_1[0],
            axis_2[0],
            axis_1[1],
            axis_2[1],
            axis_1[2],
            axis_2[2],
        )

        u = wp.transpose(T) * dx
        eps_U = friction_epsilon * dt

        # fmt: off
        if wp.static("contact_force_hessian_ee" in VBD_DEBUG_PRINTING_OPTIONS):
            wp.printf(
                "    collision force:\n    %f %f %f,\n    collision hessian:\n    %f %f %f,\n    %f %f %f,\n    %f %f %f\n",
                collision_force[0], collision_force[1], collision_force[2], collision_hessian[0, 0], collision_hessian[0, 1], collision_hessian[0, 2], collision_hessian[1, 0], collision_hessian[1, 1], collision_hessian[1, 2], collision_hessian[2, 0], collision_hessian[2, 1], collision_hessian[2, 2],
            )
        # fmt: on

        friction_force, friction_hessian = compute_friction(friction_coefficient, -dEdD, T, u, eps_U)

        # # fmt: off
        # if wp.static("contact_force_hessian_ee" in VBD_DEBUG_PRINTING_OPTIONS):
        #     wp.printf(
        #         "    friction force:\n    %f %f %f,\n    friction hessian:\n    %f %f %f,\n    %f %f %f,\n    %f %f %f\n",
        #         friction_force[0], friction_force[1], friction_force[2], friction_hessian[0, 0], friction_hessian[0, 1], friction_hessian[0, 2], friction_hessian[1, 0], friction_hessian[1, 1], friction_hessian[1, 2], friction_hessian[2, 0], friction_hessian[2, 1], friction_hessian[2, 2],
        #     )
        # # fmt: on

        # Damping rate: change of the edge-edge distance over the substep. The distance at the anchor
        # positions comes from its own closest-point pair, so a rigid motion of both edges gives zero.
        st_anchor = wp.closest_point_edge_edge(
            pos_anchor[e1_v1], pos_anchor[e1_v2], pos_anchor[e2_v1], pos_anchor[e2_v2], edge_edge_parallel_epsilon
        )
        gap_rate = (dis - st_anchor[2]) / dt

        collision_force_0 = collision_force * bs[0]
        collision_force_1 = collision_force * bs[1]

        collision_hessian_0 = collision_hessian * bs[0] * bs[0]
        collision_hessian_1 = collision_hessian * bs[1] * bs[1]

        damping_force, damping_hessian = damp_collision(gap_rate, bs[0], collision_normal, collision_damping, dt)

        collision_force_0 += damping_force + bs[0] * friction_force
        collision_hessian_0 += damping_hessian + bs[0] * bs[0] * friction_hessian

        damping_force, damping_hessian = damp_collision(gap_rate, bs[1], collision_normal, collision_damping, dt)
        collision_force_1 += damping_force + bs[1] * friction_force
        collision_hessian_1 += damping_hessian + bs[1] * bs[1] * friction_hessian

        # One or no marked vertex leaves every factor at one, so skip the scaling.
        if wp.dot(same_color, wp.vec4(1.0)) > 1.0:
            hessian_scales = same_color_contact_hessian_scales(bs, same_color)
            collision_hessian_0 = hessian_scales[0] * collision_hessian_0
            collision_hessian_1 = hessian_scales[1] * collision_hessian_1

        return True, collision_force_0, collision_force_1, collision_hessian_0, collision_hessian_1
    else:
        collision_force = wp.vec3(0.0, 0.0, 0.0)
        collision_hessian = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        return False, collision_force, collision_force, collision_hessian, collision_hessian


@wp.func
def evaluate_vertex_triangle_collision_force_hessian_4_vertices(
    v: int,
    tri: int,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    collision_radius: float,
    collision_stiffness: float,
    collision_damping: float,
    friction_coefficient: float,
    friction_epsilon: float,
    dt: float,
    same_color: wp.vec4 = wp.vec4(0.0),  # noqa: B008  # Warp bakes @wp.func defaults at compile time
):
    """Return the vertex-triangle contact force and Hessian of all four vertices.

    ``same_color`` marks the vertices (triangle a, b, c, then the vertex) whose Hessian
    blocks are scaled by :func:`same_color_contact_hessian_scales`; zeros disable it.
    """
    a = pos[tri_indices[tri, 0]]
    b = pos[tri_indices[tri, 1]]
    c = pos[tri_indices[tri, 2]]

    p = pos[v]

    closest_p, bary, _feature_type = triangle_closest_point(a, b, c, p)

    diff = p - closest_p
    dis = wp.length(diff)
    collision_normal = diff / dis

    if 0.0 < dis < collision_radius:
        bs = wp.vec4(-bary[0], -bary[1], -bary[2], 1.0)

        dEdD, d2E_dDdD = evaluate_self_contact_force_norm(dis, collision_radius, collision_stiffness)

        collision_force = -dEdD * collision_normal
        collision_hessian = d2E_dDdD * wp.outer(collision_normal, collision_normal)

        # friction force
        dx_v = p - pos_anchor[v]

        closest_p_prev = (
            bary[0] * pos_anchor[tri_indices[tri, 0]]
            + bary[1] * pos_anchor[tri_indices[tri, 1]]
            + bary[2] * pos_anchor[tri_indices[tri, 2]]
        )

        dx = dx_v - (closest_p - closest_p_prev)

        e0, e1 = orthonormal_basis(collision_normal)

        T = mat32(e0[0], e1[0], e0[1], e1[1], e0[2], e1[2])

        u = wp.transpose(T) * dx
        eps_U = friction_epsilon * dt

        friction_force, friction_hessian = compute_friction(friction_coefficient, -dEdD, T, u, eps_U)

        # fmt: off
        if wp.static("contact_force_hessian_vt" in VBD_DEBUG_PRINTING_OPTIONS):
            wp.printf(
                "v: %d dEdD: %f\nnormal force: %f %f %f\nfriction force: %f %f %f\n",
                v,
                dEdD,
                collision_force[0], collision_force[1], collision_force[2], friction_force[0], friction_force[1],
                friction_force[2],
            )
        # fmt: on

        # Damping rate: change of the vertex-triangle distance over the substep. The distance at the
        # anchor positions comes from its own closest point, so a rigid motion of the pair gives zero.
        closest_p_anchor, _bary_anchor, _feature_type_anchor = triangle_closest_point(
            pos_anchor[tri_indices[tri, 0]],
            pos_anchor[tri_indices[tri, 1]],
            pos_anchor[tri_indices[tri, 2]],
            pos_anchor[v],
        )
        gap_rate = (dis - wp.length(pos_anchor[v] - closest_p_anchor)) / dt

        collision_force_0 = collision_force * bs[0]
        collision_force_1 = collision_force * bs[1]
        collision_force_2 = collision_force * bs[2]
        collision_force_3 = collision_force * bs[3]

        collision_hessian_0 = collision_hessian * bs[0] * bs[0]
        collision_hessian_1 = collision_hessian * bs[1] * bs[1]
        collision_hessian_2 = collision_hessian * bs[2] * bs[2]
        collision_hessian_3 = collision_hessian * bs[3] * bs[3]

        damping_force, damping_hessian = damp_collision(gap_rate, bs[0], collision_normal, collision_damping, dt)

        collision_force_0 += damping_force + bs[0] * friction_force
        collision_hessian_0 += damping_hessian + bs[0] * bs[0] * friction_hessian

        damping_force, damping_hessian = damp_collision(gap_rate, bs[1], collision_normal, collision_damping, dt)
        collision_force_1 += damping_force + bs[1] * friction_force
        collision_hessian_1 += damping_hessian + bs[1] * bs[1] * friction_hessian

        damping_force, damping_hessian = damp_collision(gap_rate, bs[2], collision_normal, collision_damping, dt)
        collision_force_2 += damping_force + bs[2] * friction_force
        collision_hessian_2 += damping_hessian + bs[2] * bs[2] * friction_hessian

        damping_force, damping_hessian = damp_collision(gap_rate, bs[3], collision_normal, collision_damping, dt)
        collision_force_3 += damping_force + bs[3] * friction_force
        collision_hessian_3 += damping_hessian + bs[3] * bs[3] * friction_hessian

        # One or no marked vertex leaves every factor at one, so skip the scaling.
        if wp.dot(same_color, wp.vec4(1.0)) > 1.0:
            hessian_scales = same_color_contact_hessian_scales(bs, same_color)
            collision_hessian_0 = hessian_scales[0] * collision_hessian_0
            collision_hessian_1 = hessian_scales[1] * collision_hessian_1
            collision_hessian_2 = hessian_scales[2] * collision_hessian_2
            collision_hessian_3 = hessian_scales[3] * collision_hessian_3
        return (
            True,
            collision_force_0,
            collision_force_1,
            collision_force_2,
            collision_force_3,
            collision_hessian_0,
            collision_hessian_1,
            collision_hessian_2,
            collision_hessian_3,
        )
    else:
        collision_force = wp.vec3(0.0, 0.0, 0.0)
        collision_hessian = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        return (
            False,
            collision_force,
            collision_force,
            collision_force,
            collision_force,
            collision_hessian,
            collision_hessian,
            collision_hessian,
            collision_hessian,
        )


@wp.func
def compute_friction(mu: float, normal_contact_force: float, T: mat32, u: wp.vec2, eps_u: float):
    """
    Returns the 1D friction force and hessian.
    Args:
        mu: Friction coefficient.
        normal_contact_force: normal contact force.
        T: Transformation matrix (3x2 matrix).
        u: 2D displacement vector.
    """
    # Friction
    u_norm = wp.length(u)

    if u_norm > 0.0:
        # IPC friction
        if u_norm > eps_u:
            # constant stage
            f1_SF_over_x = 1.0 / u_norm
        else:
            # smooth transition
            f1_SF_over_x = (-u_norm / eps_u + 2.0) / eps_u

        force = -mu * normal_contact_force * T * (f1_SF_over_x * u)

        # Different from IPC, we treat the contact normal as constant
        # this significantly improves the stability
        hessian = mu * normal_contact_force * T * (f1_SF_over_x * wp.identity(2, float)) * wp.transpose(T)
    else:
        force = wp.vec3(0.0, 0.0, 0.0)
        hessian = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    return force, hessian


@wp.kernel
def reset_particle_state(
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    particle_world: wp.array[wp.int32],
    model_particle_q: wp.array[wp.vec3],
    model_particle_qd: wp.array[wp.vec3],
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
):
    """Copy model-default particle state into selected worlds' particles.

    A non-null ``particle_q`` / ``particle_qd`` output is the caller's request to
    reset that field. The shared ``_reset_world_selected()`` predicate applies
    the same per-world masking as the rigid reset, mapping global particles
    (``particle_world == -1``) to the mask's final slot.
    """
    tid = wp.tid()
    if not _reset_world_selected(particle_world[tid], world_mask, reset_all, world_count):
        return
    if particle_q:
        particle_q[tid] = model_particle_q[tid]
    if particle_qd:
        particle_qd[tid] = model_particle_qd[tid]


@wp.func
def vbd_particle_is_fixed(flags: wp.int32, mass: float) -> bool:
    return (flags & ParticleFlags.ACTIVE) == 0 or mass == 0.0 or (flags & ParticleFlags.KINEMATIC) != 0


@wp.func
def vbd_particle_moves_in_color(
    particle: int,
    color: int,
    particle_colors: wp.array[int],
    particle_flags: wp.array[wp.int32],
    particle_mass: wp.array[float],
) -> float:
    """Return one when ``color`` solves a displacement for ``particle``, zero otherwise."""
    if particle_colors[particle] != color:
        return 0.0
    if vbd_particle_is_fixed(particle_flags[particle], particle_mass[particle]):
        return 0.0
    return 1.0


@wp.kernel
def vbd_apply_particle_kinematic_targets(
    particle_flags: wp.array[wp.int32],
    target_q: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
):
    particle = wp.tid()
    pos_prev[particle] = pos[particle]
    if target_q and particle_is_kinematic(particle_flags[particle]):
        pos[particle] = target_q[particle]


@wp.kernel
def forward_step(
    dt: float,
    gravity: wp.array[wp.vec3],
    particle_world: wp.array[wp.int32],
    pos: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    external_force: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    inertia_out: wp.array[wp.vec3],
    displacements_out: wp.array[wp.vec3],
):
    particle = wp.tid()

    flags = particle_flags[particle]
    if not flags & ParticleFlags.ACTIVE or flags & ParticleFlags.KINEMATIC or inv_mass[particle] == 0:
        inertia_out[particle] = pos[particle]
        if displacements_out:
            displacements_out[particle] = wp.vec3(0.0, 0.0, 0.0)
        return
    world_idx = particle_world[particle]
    world_g = gravity[world_idx]
    vel_new = vel[particle] + (world_g + external_force[particle] * inv_mass[particle]) * dt
    inertia = pos[particle] + vel_new * dt
    inertia_out[particle] = inertia
    if displacements_out:
        displacements_out[particle] = vel_new * dt


@wp.kernel
def update_velocity(dt: float, pos_prev: wp.array[wp.vec3], pos: wp.array[wp.vec3], vel: wp.array[wp.vec3]):
    particle = wp.tid()
    vel[particle] = (pos[particle] - pos_prev[particle]) / dt


@functools.cache
def make_accumulate_self_contact_force_and_hessian(hessian_scaling: bool):
    """Build the soft self-contact accumulation kernel, specialized at code generation.

    The kernel accumulates the soft self-contact force and Hessian of the vertices in
    ``current_color``. A contact vertex with the signed closest-point weight ``w``
    receives the Hessian block ``w^2 B``. With ``hessian_scaling``, a vertex that moves
    in the current color receives ``|w| S B`` instead, see
    :func:`same_color_contact_hessian_scales`. The forces are the same in both variants.

    ``hessian_scaling`` is static: the variant without it contains no scaling code, so
    it needs no more registers than a kernel that never had the option. A runtime flag
    would keep the scaling code in the kernel and size its register allocation for it
    even when the flag is off. Variants are memoized and belong to this module, so they
    share its module options.
    """

    @wp.kernel
    def accumulate_self_contact_force_and_hessian_kernel(
        # inputs
        dt: float,
        current_color: int,
        pos_prev: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        particle_colors: wp.array[int],
        tri_indices: wp.array2d[wp.int32],
        edge_indices: wp.array2d[wp.int32],
        # self contact
        collision_info: TriMeshCollisionInfo,
        collision_radius: float,
        soft_contact_ke: float,
        soft_contact_kd: float,
        friction_mu: float,
        friction_epsilon: float,
        edge_edge_parallel_epsilon: float,
        particle_flags: wp.array[wp.int32],
        particle_mass: wp.array[float],
        # outputs: particle force and hessian
        particle_forces: wp.array[wp.vec3],
        particle_hessians: wp.array[wp.mat33],
    ):
        t_id = wp.tid()
        primitive_id = t_id // NUM_THREADS_PER_COLLISION_PRIMITIVE
        t_id_current_primitive = t_id % NUM_THREADS_PER_COLLISION_PRIMITIVE

        # process edge-edge collisions
        if primitive_id < collision_info.edge_colliding_edges_buffer_sizes.shape[0]:
            e1_idx = primitive_id

            collision_buffer_counter = t_id_current_primitive
            collision_buffer_offset = collision_info.edge_colliding_edges_offsets[primitive_id]
            collision_count = get_edge_colliding_edges_count(collision_info, primitive_id)
            while collision_buffer_counter < collision_count:
                e2_idx = collision_info.edge_colliding_edges[
                    2 * (collision_buffer_offset + collision_buffer_counter) + 1
                ]

                if e1_idx != -1 and e2_idx != -1:
                    e1_v1 = edge_indices[e1_idx, 2]
                    e1_v2 = edge_indices[e1_idx, 3]

                    c_e1_v1 = particle_colors[e1_v1]
                    c_e1_v2 = particle_colors[e1_v2]
                    if c_e1_v1 == current_color or c_e1_v2 == current_color:
                        same_color = wp.vec4(0.0)
                        if wp.static(hessian_scaling):
                            same_color = wp.vec4(
                                vbd_particle_moves_in_color(
                                    e1_v1, current_color, particle_colors, particle_flags, particle_mass
                                ),
                                vbd_particle_moves_in_color(
                                    e1_v2, current_color, particle_colors, particle_flags, particle_mass
                                ),
                                vbd_particle_moves_in_color(
                                    edge_indices[e2_idx, 2],
                                    current_color,
                                    particle_colors,
                                    particle_flags,
                                    particle_mass,
                                ),
                                vbd_particle_moves_in_color(
                                    edge_indices[e2_idx, 3],
                                    current_color,
                                    particle_colors,
                                    particle_flags,
                                    particle_mass,
                                ),
                            )
                        has_contact, collision_force_0, collision_force_1, collision_hessian_0, collision_hessian_1 = (
                            evaluate_edge_edge_contact_2_vertices(
                                e1_idx,
                                e2_idx,
                                pos,
                                pos_prev,
                                edge_indices,
                                collision_radius,
                                soft_contact_ke,
                                soft_contact_kd,
                                friction_mu,
                                friction_epsilon,
                                dt,
                                edge_edge_parallel_epsilon,
                                same_color,
                            )
                        )

                        if has_contact:
                            # here we only handle the e1 side, because e2 will also detection this contact and add force and hessian on its own
                            if c_e1_v1 == current_color:
                                wp.atomic_add(particle_forces, e1_v1, collision_force_0)
                                wp.atomic_add(particle_hessians, e1_v1, collision_hessian_0)
                            if c_e1_v2 == current_color:
                                wp.atomic_add(particle_forces, e1_v2, collision_force_1)
                                wp.atomic_add(particle_hessians, e1_v2, collision_hessian_1)
                collision_buffer_counter += NUM_THREADS_PER_COLLISION_PRIMITIVE

        # process vertex-triangle collisions
        if primitive_id < collision_info.vertex_colliding_triangles_buffer_sizes.shape[0]:
            particle_idx = primitive_id
            collision_buffer_counter = t_id_current_primitive
            collision_buffer_offset = collision_info.vertex_colliding_triangles_offsets[primitive_id]
            collision_count = get_vertex_colliding_triangles_count(collision_info, primitive_id)
            while collision_buffer_counter < collision_count:
                tri_idx = collision_info.vertex_colliding_triangles[
                    (collision_buffer_offset + collision_buffer_counter) * 2 + 1
                ]

                if particle_idx != -1 and tri_idx != -1:
                    tri_a = tri_indices[tri_idx, 0]
                    tri_b = tri_indices[tri_idx, 1]
                    tri_c = tri_indices[tri_idx, 2]

                    c_v = particle_colors[particle_idx]
                    c_tri_a = particle_colors[tri_a]
                    c_tri_b = particle_colors[tri_b]
                    c_tri_c = particle_colors[tri_c]

                    if (
                        c_v == current_color
                        or c_tri_a == current_color
                        or c_tri_b == current_color
                        or c_tri_c == current_color
                    ):
                        same_color = wp.vec4(0.0)
                        if wp.static(hessian_scaling):
                            same_color = wp.vec4(
                                vbd_particle_moves_in_color(
                                    tri_a, current_color, particle_colors, particle_flags, particle_mass
                                ),
                                vbd_particle_moves_in_color(
                                    tri_b, current_color, particle_colors, particle_flags, particle_mass
                                ),
                                vbd_particle_moves_in_color(
                                    tri_c, current_color, particle_colors, particle_flags, particle_mass
                                ),
                                vbd_particle_moves_in_color(
                                    particle_idx, current_color, particle_colors, particle_flags, particle_mass
                                ),
                            )
                        (
                            has_contact,
                            collision_force_0,
                            collision_force_1,
                            collision_force_2,
                            collision_force_3,
                            collision_hessian_0,
                            collision_hessian_1,
                            collision_hessian_2,
                            collision_hessian_3,
                        ) = evaluate_vertex_triangle_collision_force_hessian_4_vertices(
                            particle_idx,
                            tri_idx,
                            pos,
                            pos_prev,
                            tri_indices,
                            collision_radius,
                            soft_contact_ke,
                            soft_contact_kd,
                            friction_mu,
                            friction_epsilon,
                            dt,
                            same_color,
                        )

                        if has_contact:
                            # particle
                            if c_v == current_color:
                                wp.atomic_add(particle_forces, particle_idx, collision_force_3)
                                wp.atomic_add(particle_hessians, particle_idx, collision_hessian_3)

                            # tri_a
                            if c_tri_a == current_color:
                                wp.atomic_add(particle_forces, tri_a, collision_force_0)
                                wp.atomic_add(particle_hessians, tri_a, collision_hessian_0)

                            # tri_b
                            if c_tri_b == current_color:
                                wp.atomic_add(particle_forces, tri_b, collision_force_1)
                                wp.atomic_add(particle_hessians, tri_b, collision_hessian_1)

                            # tri_c
                            if c_tri_c == current_color:
                                wp.atomic_add(particle_forces, tri_c, collision_force_2)
                                wp.atomic_add(particle_hessians, tri_c, collision_hessian_2)
                collision_buffer_counter += NUM_THREADS_PER_COLLISION_PRIMITIVE

    return accumulate_self_contact_force_and_hessian_kernel


accumulate_self_contact_force_and_hessian = make_accumulate_self_contact_force_and_hessian(False)
"""The soft self-contact accumulation kernel without Hessian scaling."""


@wp.func
def evaluate_spring_force_and_hessian(
    particle_idx: int,
    spring_idx: int,
    dt: float,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
):
    v0 = spring_indices[spring_idx * 2]
    v1 = spring_indices[spring_idx * 2 + 1]

    diff = pos[v0] - pos[v1]
    spring_length = wp.length(diff)
    # Clamp to epsilon to avoid division by zero for coincident vertices
    spring_length = wp.max(spring_length, 1e-8)
    l0 = spring_rest_length[spring_idx]

    force_sign = 1.0 if particle_idx == v0 else -1.0

    spring_force = force_sign * spring_stiffness[spring_idx] * (l0 - spring_length) / spring_length * diff
    structural = wp.identity(3, float) - (l0 / spring_length) * (
        wp.identity(3, float) - wp.outer(diff, diff) / (spring_length * spring_length)
    )
    spring_hessian = spring_stiffness[spring_idx] * structural

    spring_direction = diff / spring_length
    diff_anchor = pos_anchor[v0] - pos_anchor[v1]
    spring_length_anchor = wp.max(wp.length(diff_anchor), 1e-8)
    length_change = spring_length - spring_length_anchor
    h_d = wp.outer(spring_direction, spring_direction) * (spring_damping[spring_idx] / dt)
    f_d = -force_sign * spring_direction * (spring_damping[spring_idx] / dt * length_change)

    spring_force = spring_force + f_d
    spring_hessian = spring_hessian + h_d

    return spring_force, spring_hessian


@wp.func
def evaluate_spring_force_and_hessian_both_vertices(
    spring_idx: int,
    dt: float,
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
):
    """Evaluate spring force and hessian for both vertices of a spring.

    Returns forces and hessians for v0 and v1 respectively.
    """
    v0 = spring_indices[spring_idx * 2]
    v1 = spring_indices[spring_idx * 2 + 1]

    diff = pos[v0] - pos[v1]
    spring_length = wp.length(diff)
    # Clamp to epsilon to avoid division by zero for coincident vertices
    spring_length = wp.max(spring_length, 1e-8)
    l0 = spring_rest_length[spring_idx]

    # Base spring force for v0 (v1 gets the opposite)
    base_force = spring_stiffness[spring_idx] * (l0 - spring_length) / spring_length * diff

    structural = wp.identity(3, float) - (l0 / spring_length) * (
        wp.identity(3, float) - wp.outer(diff, diff) / (spring_length * spring_length)
    )
    spring_hessian = spring_stiffness[spring_idx] * structural

    spring_direction = diff / spring_length
    diff_anchor = pos_anchor[v0] - pos_anchor[v1]
    spring_length_anchor = wp.max(wp.length(diff_anchor), 1e-8)
    length_change = spring_length - spring_length_anchor
    h_d = wp.outer(spring_direction, spring_direction) * (spring_damping[spring_idx] / dt)
    f_d_v0 = -spring_direction * (spring_damping[spring_idx] / dt * length_change)
    f_d_v1 = spring_direction * (spring_damping[spring_idx] / dt * length_change)

    # Total force and hessian for each vertex
    force_v0 = base_force + f_d_v0
    force_v1 = -base_force + f_d_v1  # Opposite direction for v1
    hessian_total = spring_hessian + h_d

    return v0, v1, force_v0, force_v1, hessian_total


@wp.kernel
def accumulate_spring_force_and_hessian(
    # inputs
    dt: float,
    current_color: int,
    pos_anchor: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    particle_colors: wp.array[int],
    num_springs: int,
    # spring constraints
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    # outputs: particle force and hessian
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    """Accumulate spring forces and hessians, parallelized by springs.

    Each thread handles one spring and uses atomic operations to add
    forces and hessians to vertices with the current color.
    """
    spring_idx = wp.tid()

    if spring_idx < num_springs:
        v0 = spring_indices[spring_idx * 2]
        v1 = spring_indices[spring_idx * 2 + 1]

        c_v0 = particle_colors[v0]
        c_v1 = particle_colors[v1]

        # Only evaluate if at least one vertex has the current color
        if c_v0 == current_color or c_v1 == current_color:
            _, _, force_v0, force_v1, hessian = evaluate_spring_force_and_hessian_both_vertices(
                spring_idx,
                dt,
                pos,
                pos_anchor,
                spring_indices,
                spring_rest_length,
                spring_stiffness,
                spring_damping,
            )

            # Only add to vertices with the current color
            if c_v0 == current_color:
                wp.atomic_add(particle_forces, v0, force_v0)
                wp.atomic_add(particle_hessians, v0, hessian)
            if c_v1 == current_color:
                wp.atomic_add(particle_forces, v1, force_v1)
                wp.atomic_add(particle_hessians, v1, hessian)


@wp.func(inline=True)
def _accumulate_membrane(
    particle_index: int,
    dt: float,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    particle_adjacency: MeshAdjacencyData,
    f: wp.vec3,
    h: wp.mat33,
) -> tuple[wp.vec3, wp.mat33]:
    if tri_indices.shape[0] > 0:
        for i_adj_tri in range(get_vertex_num_adjacent_faces(particle_adjacency, particle_index)):
            tri_index, vertex_order = get_vertex_adjacent_face_id_order(particle_adjacency, particle_index, i_adj_tri)

            # fmt: off
            if wp.static("connectivity" in VBD_DEBUG_PRINTING_OPTIONS):
                wp.printf(
                    "particle: %d | num_adj_faces: %d | ",
                    particle_index,
                    get_vertex_num_adjacent_faces(particle_adjacency, particle_index),
                )
                wp.printf("i_face: %d | face id: %d | v_order: %d | ", i_adj_tri, tri_index, vertex_order)
                wp.printf(
                    "face: %d %d %d\n",
                    tri_indices[tri_index, 0],
                    tri_indices[tri_index, 1],
                    tri_indices[tri_index, 2],
                )
            # fmt: on

            if tri_materials[tri_index, 0] > 0.0 or tri_materials[tri_index, 1] > 0.0:
                f_tri, h_tri = evaluate_neo_hookean_membrane_force_hessian(
                    tri_index,
                    vertex_order,
                    pos,
                    pos_prev,
                    tri_indices,
                    tri_poses[tri_index],
                    tri_areas[tri_index],
                    tri_materials[tri_index, 0],
                    tri_materials[tri_index, 1],
                    tri_materials[tri_index, 2],
                    dt,
                )

                f = f + f_tri
                h = h + h_tri
    return f, h


@wp.func(inline=True)
def _accumulate_bending(
    particle_index: int,
    dt: float,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    particle_adjacency: MeshAdjacencyData,
    f: wp.vec3,
    h: wp.mat33,
) -> tuple[wp.vec3, wp.mat33]:
    if edge_indices.shape[0] > 0:
        for i_adj_edge in range(get_vertex_num_adjacent_edges(particle_adjacency, particle_index)):
            nei_edge_index, vertex_order_on_edge = get_vertex_adjacent_edge_id_order(
                particle_adjacency, particle_index, i_adj_edge
            )
            if edge_bending_properties[nei_edge_index, 0] > 0.0:
                f_edge, h_edge = evaluate_dihedral_angle_based_bending_force_hessian(
                    nei_edge_index,
                    vertex_order_on_edge,
                    pos,
                    pos_prev,
                    edge_indices,
                    edge_rest_angles,
                    edge_rest_length,
                    edge_bending_properties[nei_edge_index, 0],
                    edge_bending_properties[nei_edge_index, 1],
                    dt,
                )

                f = f + f_edge
                h = h + h_edge
    return f, h


@wp.func
def accumulate_elasticity_force_and_hessian(
    particle_index: int,
    dt: float,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    particle_adjacency: MeshAdjacencyData,
    f: wp.vec3,
    h: wp.mat33,
):
    """Add the membrane, bending, and tet elasticity force and Hessian incident to a particle."""
    f, h = _accumulate_membrane(
        particle_index,
        dt,
        pos_prev,
        pos,
        tri_indices,
        tri_poses,
        tri_materials,
        tri_areas,
        particle_adjacency,
        f,
        h,
    )

    f, h = _accumulate_bending(
        particle_index,
        dt,
        pos_prev,
        pos,
        edge_indices,
        edge_rest_angles,
        edge_rest_length,
        edge_bending_properties,
        particle_adjacency,
        f,
        h,
    )

    if tet_indices.shape[0] > 0:
        # solve tet elasticity
        num_adj_tets = get_vertex_num_adjacent_tets(particle_adjacency, particle_index)
        for adj_tet_counter in range(num_adj_tets):
            nei_tet_index, vertex_order_on_tet = get_vertex_adjacent_tet_id_order(
                particle_adjacency, particle_index, adj_tet_counter
            )
            if tet_materials[nei_tet_index, 0] > 0.0 or tet_materials[nei_tet_index, 1] > 0.0:
                f_tet, h_tet = evaluate_volumetric_neo_hookean_force_and_hessian(
                    nei_tet_index,
                    vertex_order_on_tet,
                    pos_prev,
                    pos,
                    tet_indices,
                    tet_poses[nei_tet_index],
                    tet_materials[nei_tet_index, 0],
                    tet_materials[nei_tet_index, 1],
                    tet_materials[nei_tet_index, 2],
                    dt,
                )

                f += f_tet
                h += h_tet

    return f, h


@wp.kernel
def step_particle_body_attachment_lambda_rho(
    dt: float,
    lambda_retention: float,
    attachment_body: wp.array[int],
    attachment_particle: wp.array[int],
    attachment_stiffness: wp.array[float],
    attachment_enabled: wp.array[bool],
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    particle_inv_mass: wp.array[float],
    particle_flags: wp.array[int],
    body_inv_mass: wp.array[float],
    adjacency: MeshAdjacencyData,
    tri_indices: wp.array2d[int],
    tri_poses: wp.array[wp.mat22],
    tri_areas: wp.array[float],
    tri_materials: wp.array2d[float],
    edge_indices: wp.array2d[int],
    edge_rest_angles: wp.array[float],
    edge_rest_lengths: wp.array[float],
    edge_materials: wp.array2d[float],
    tet_indices: wp.array2d[int],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    rho: wp.array[float],
    attachment_lambda: wp.array[wp.vec3],
):
    """Once-per-step attachment setup: auto-``rho`` refresh and multiplier retention.

    The support is the endpoints' reduced inverse mass over ``dt^2``, excluding
    anchor-arm mobility. The particle block also carries its incident material Hessian,
    so a particle held by stiff material supports a larger ``rho``. Like limit rows, the
    support is used directly as ``rho`` for finite and infinite stiffness, so a stiff
    attachment does not dominate its endpoints' local solves.
    """
    i = wp.tid()
    stiffness = attachment_stiffness[i]
    if not attachment_enabled[i] or stiffness <= 0.0:
        rho[i] = 0.0
        attachment_lambda[i] = wp.vec3(0.0)
        return
    attachment_lambda[i] = lambda_retention * attachment_lambda[i]
    p = attachment_particle[i]
    w_p = particle_inv_mass[p]
    if vbd_particle_is_fixed(particle_flags[p], w_p):
        w_p = 0.0
    material_h = wp.mat33(0.0)
    if w_p > 0.0:
        _f, material_h = accumulate_elasticity_force_and_hessian(
            p,
            dt,
            pos_prev,
            pos,
            tri_indices,
            tri_poses,
            tri_materials,
            tri_areas,
            edge_indices,
            edge_rest_angles,
            edge_rest_lengths,
            edge_materials,
            tet_indices,
            tet_poses,
            tet_materials,
            adjacency,
            wp.vec3(0.0),
            material_h,
        )
        spring_count = int(0)
        if spring_indices.shape[0] > 0:
            spring_count = get_vertex_num_adjacent_springs(adjacency, p)
        for j in range(spring_count):
            spring = get_vertex_adjacent_spring_id(adjacency, p, j)
            _f, h = evaluate_spring_force_and_hessian(
                p,
                spring,
                dt,
                pos,
                pos_prev,
                spring_indices,
                spring_rest_length,
                spring_stiffness,
                spring_damping,
            )
            material_h += h
        # Row-sum norm: an upper bound on the material block's stiffness [N/m].
        material_support = wp.max(
            wp.abs(material_h[0, 0]) + wp.abs(material_h[0, 1]) + wp.abs(material_h[0, 2]),
            wp.max(
                wp.abs(material_h[1, 0]) + wp.abs(material_h[1, 1]) + wp.abs(material_h[1, 2]),
                wp.abs(material_h[2, 0]) + wp.abs(material_h[2, 1]) + wp.abs(material_h[2, 2]),
            ),
        )
        w_p = w_p / (1.0 + dt * dt * w_p * material_support)
    inv_m_eff = w_p + body_inv_mass[attachment_body[i]]
    support = float(0.0)
    if inv_m_eff > 0.0:
        support = 1.0 / (dt * dt * inv_m_eff)
    rho[i] = _attachment_auto_rho(support, stiffness)


@wp.kernel
def accumulate_body_particle_attachment_force_and_hessian(
    dt: float,
    current_color: int,
    particle_q_prev: wp.array[wp.vec3],
    particle_q: wp.array[wp.vec3],
    particle_colors: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    attachment_body: wp.array[int],
    attachment_particle: wp.array[int],
    attachment_body_point: wp.array[wp.vec3],
    attachment_stiffness: wp.array[float],
    attachment_damping: wp.array[float],
    attachment_enabled: wp.array[bool],
    attachment_rho: wp.array[float],
    attachment_lambda: wp.array[wp.vec3],
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    """Accumulate particle-body attachment forces and Hessians on particles."""
    attachment = wp.tid()
    if not attachment_enabled[attachment]:
        return

    particle = attachment_particle[attachment]
    if particle_colors[particle] != current_color:
        return

    body = attachment_body[attachment]
    force, hessian = evaluate_body_particle_attachment_particle_force_hessian(
        particle_q[particle],
        particle_q_prev[particle],
        body_q[body],
        body_q_prev[body],
        attachment_body_point[attachment],
        attachment_rho[attachment],
        attachment_stiffness[attachment],
        attachment_damping[attachment],
        attachment_lambda[attachment],
        dt,
    )
    wp.atomic_add(particle_forces, particle, force)
    wp.atomic_add(particle_hessians, particle, hessian)


# =============================================================================
# Planar DAT (Divide and Truncate) kernels
# =============================================================================


@wp.func
def create_vertex_triangle_division_plane_closest_pt(
    v: wp.vec3,
    delta_v: wp.vec3,
    t1: wp.vec3,
    delta_t1: wp.vec3,
    t2: wp.vec3,
    delta_t2: wp.vec3,
    t3: wp.vec3,
    delta_t3: wp.vec3,
):
    """Build a certified soft-self VT plane whose normal points toward the vertex."""
    coordinate_scale = float(1.0)
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(v)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(t1)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(t2)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(t3)))
    separation_eps = dat_separation_epsilon(coordinate_scale)

    valid, n, _vertex_support, triangle_support, gap, _candidate_index = find_vertex_triangle_separator(
        v, t1, t2, t3, wp.vec3(0.0), separation_eps
    )
    if not valid:
        return False, wp.vec3(0.0), v, separation_eps

    delta_v_n = wp.max(-wp.dot(n, delta_v), 0.0)
    delta_t_n = wp.max(
        wp.vec4(
            wp.dot(n, delta_t1),
            wp.dot(n, delta_t2),
            wp.dot(n, delta_t3),
            0.0,
        )
    )

    d, _lmbd = place_dat_division_plane(n, triangle_support, gap, delta_v_n, delta_t_n, separation_eps)
    return True, n, d, separation_eps


@wp.func
def create_edge_edge_division_plane_closest_pt(
    e0_v0_pos: wp.vec3,
    delta_e0_v0: wp.vec3,
    e0_v1_pos: wp.vec3,
    delta_e0_v1: wp.vec3,
    e1_v0_pos: wp.vec3,
    delta_e1_v0: wp.vec3,
    e1_v1_pos: wp.vec3,
    delta_e1_v1: wp.vec3,
):
    """Build a certified soft-self EE plane whose normal points toward edge 0."""
    coordinate_scale = float(1.0)
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e0_v0_pos)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e0_v1_pos)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e1_v0_pos)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e1_v1_pos)))
    separation_eps = dat_separation_epsilon(coordinate_scale)

    valid, n, _edge0_support, edge1_support, gap, _candidate_index = find_edge_edge_separator(
        e0_v0_pos, e0_v1_pos, e1_v0_pos, e1_v1_pos, wp.vec3(0.0), separation_eps
    )
    if not valid:
        return False, wp.vec3(0.0), e0_v0_pos, separation_eps

    delta_e0 = wp.max(
        wp.vec3(
            -wp.dot(n, delta_e0_v0),
            -wp.dot(n, delta_e0_v1),
            0.0,
        )
    )
    delta_e1 = wp.max(
        wp.vec3(
            wp.dot(n, delta_e1_v0),
            wp.dot(n, delta_e1_v1),
            0.0,
        )
    )

    d, _lmbd = place_dat_division_plane(n, edge1_support, gap, delta_e0, delta_e1, separation_eps)
    return True, n, d, separation_eps


@wp.kernel
def apply_planar_truncation_parallel_by_collision(
    # inputs
    pos: wp.array[wp.vec3],
    displacement_in: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    collision_info: TriMeshCollisionInfo,
    gamma: float,
    truncation_t_out: wp.array[float],
):
    """Truncate particle displacements against soft self-contact division planes, one thread group per EE or VT pair."""
    t_id = wp.tid()
    primitive_id = t_id // NUM_THREADS_PER_COLLISION_PRIMITIVE
    t_id_current_primitive = t_id % NUM_THREADS_PER_COLLISION_PRIMITIVE

    # process edge-edge collisions
    if primitive_id < collision_info.edge_colliding_edges_buffer_sizes.shape[0]:
        e1_idx = primitive_id

        collision_buffer_counter = t_id_current_primitive
        collision_buffer_offset = collision_info.edge_colliding_edges_offsets[primitive_id]
        collision_count = get_edge_colliding_edges_count(collision_info, primitive_id)
        while collision_buffer_counter < collision_count:
            e2_idx = collision_info.edge_colliding_edges[2 * (collision_buffer_offset + collision_buffer_counter) + 1]

            if e1_idx != -1 and e2_idx != -1:
                e1_v1 = edge_indices[e1_idx, 2]
                e1_v2 = edge_indices[e1_idx, 3]

                e1_v1_pos = pos[e1_v1]
                e1_v2_pos = pos[e1_v2]

                delta_e1_v1 = displacement_in[e1_v1]
                delta_e1_v2 = displacement_in[e1_v2]

                e2_v1 = edge_indices[e2_idx, 2]
                e2_v2 = edge_indices[e2_idx, 3]

                e2_v1_pos = pos[e2_v1]
                e2_v2_pos = pos[e2_v2]

                delta_e2_v1 = displacement_in[e2_v1]
                delta_e2_v2 = displacement_in[e2_v2]

                # n points to the edge 1 side
                valid_plane, n, d, separation_eps = create_edge_edge_division_plane_closest_pt(
                    e1_v1_pos,
                    delta_e1_v1,
                    e1_v2_pos,
                    delta_e1_v2,
                    e2_v1_pos,
                    delta_e2_v1,
                    e2_v2_pos,
                    delta_e2_v2,
                )

                # Without a strict separator at the reference (the edges intersect within
                # float precision) DAT cannot tell which side is safe, so the pair is left
                # unconstrained for this pass: freezing it would pin both edges at the
                # reference indefinitely. Contact forces separate it and a later detection
                # certifies a separator.
                if valid_plane:
                    t = planar_truncation_t(e1_v1_pos, delta_e1_v1, n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, e1_v1, t)
                    t = planar_truncation_t(e1_v2_pos, delta_e1_v2, n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, e1_v2, t)
                    t = planar_truncation_t(e2_v1_pos, delta_e2_v1, -n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, e2_v1, t)
                    t = planar_truncation_t(e2_v2_pos, delta_e2_v2, -n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, e2_v2, t)
            collision_buffer_counter += NUM_THREADS_PER_COLLISION_PRIMITIVE

    # process vertex-triangle collisions
    if primitive_id < collision_info.vertex_colliding_triangles_buffer_sizes.shape[0]:
        particle_idx = primitive_id

        colliding_particle_pos = pos[particle_idx]
        colliding_particle_displacement = displacement_in[particle_idx]

        collision_buffer_counter = t_id_current_primitive
        collision_buffer_offset = collision_info.vertex_colliding_triangles_offsets[primitive_id]
        collision_count = get_vertex_colliding_triangles_count(collision_info, primitive_id)
        while collision_buffer_counter < collision_count:
            tri_idx = collision_info.vertex_colliding_triangles[
                (collision_buffer_offset + collision_buffer_counter) * 2 + 1
            ]

            if particle_idx != -1 and tri_idx != -1:
                tri_a = tri_indices[tri_idx, 0]
                tri_b = tri_indices[tri_idx, 1]
                tri_c = tri_indices[tri_idx, 2]

                t1 = pos[tri_a]
                t2 = pos[tri_b]
                t3 = pos[tri_c]
                delta_t1 = displacement_in[tri_a]
                delta_t2 = displacement_in[tri_b]
                delta_t3 = displacement_in[tri_c]

                valid_plane, n, d, separation_eps = create_vertex_triangle_division_plane_closest_pt(
                    colliding_particle_pos,
                    colliding_particle_displacement,
                    t1,
                    delta_t1,
                    t2,
                    delta_t2,
                    t3,
                    delta_t3,
                )

                # Same policy as the edge-edge pass: a zero-gap or intersecting pair has no
                # strict separator and is left unconstrained for this pass.
                if valid_plane:
                    t = planar_truncation_t(
                        colliding_particle_pos, colliding_particle_displacement, n, d, gamma, separation_eps
                    )
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, particle_idx, t)
                    t = planar_truncation_t(t1, delta_t1, -n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, tri_a, t)
                    t = planar_truncation_t(t2, delta_t2, -n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, tri_b, t)
                    t = planar_truncation_t(t3, delta_t3, -n, d, gamma, separation_eps)
                    if t < 1.0:
                        wp.atomic_min(truncation_t_out, tri_c, t)

            collision_buffer_counter += NUM_THREADS_PER_COLLISION_PRIMITIVE

    # Don't forget to do the final truncation based on the maximum displacement allowance!


@wp.kernel
def apply_truncation_ts(
    pos: wp.array[wp.vec3],
    displacement_in: wp.array[wp.vec3],
    truncation_ts: wp.array[float],
    max_displacement: float,
    displacement_out: wp.array[wp.vec3],
    pos_out: wp.array[wp.vec3],
):
    i = wp.tid()
    t = truncation_ts[i]
    particle_displacement = displacement_in[i] * t

    # Nuts-saving truncation: clamp displacement magnitude to max_displacement
    len_displacement = wp.length(particle_displacement)
    if len_displacement > max_displacement:
        particle_displacement = particle_displacement * max_displacement / len_displacement

    displacement_out[i] = particle_displacement
    if pos_out:
        pos_out[i] = pos[i] + particle_displacement


@wp.kernel
def build_particle_body_contact_adjacency_active(
    body_particle_contact_indices: wp.array[wp.vec3i],
    body_particle_contact_count: wp.array[int],
    body_particle_contact_max: int,
    particle_contact_head: wp.array[int],
    particle_contact_next: wp.array[int],
):
    """Build per-particle candidate lists independent of current force eligibility."""
    contact_index = wp.tid()
    if contact_index >= min(body_particle_contact_max, body_particle_contact_count[0]):
        return

    corners = body_particle_contact_indices[contact_index]

    # Corners are -1-padded: (p, -1, -1) is a particle record, (v0, v1, -1) an edge, (v0, v1, v2) a face.
    corner_count = 1
    if corners[1] >= 0:
        corner_count = 3

    for corner in range(corner_count):
        particle_index = corners[corner]
        if particle_index >= 0:
            node = 3 * contact_index + corner
            previous = wp.atomic_exch(particle_contact_head, particle_index, node)
            particle_contact_next[node] = previous


@wp.kernel
def gather_particle_body_contact_force_and_hessian(
    # inputs
    dt: float,
    particle_ids_in_color: wp.array[wp.int32],
    pos_anchor: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    # body-particle contact
    friction_epsilon: float,
    rigid_body_particle_contact_use_log_barrier: bool,
    particle_radius: wp.array[float],
    body_particle_contact_indices: wp.array[wp.vec3i],
    particle_contact_head: wp.array[int],
    particle_contact_next: wp.array[int],
    # Per-contact material shared with the rigid side.
    body_particle_contact_material_ke: wp.array[float],
    body_particle_contact_material_kd: wp.array[float],
    body_particle_contact_material_mu: wp.array[float],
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
    contact_barycentric: wp.array[wp.vec3],
    contact_filter: _SoftContactFilterData,
    # outputs
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    """Gather all body-contact contributions for one colored particle without output atomics.

    Contacts are consumed in increasing node order rather than linked-list order, so the
    summation order follows the contact buffer instead of the lists' insertion order. Selection
    scans the list once per consumed node (O(k^2) link reads for k contacts on one particle);
    k is small in practice and the scan cost is trivial next to one contact evaluation.
    """
    particle_index = particle_ids_in_color[wp.tid()]
    force = wp.vec3(0.0)
    hessian = wp.mat33(0.0)
    head = particle_contact_head[particle_index]

    last = int(-1)
    while True:
        # Smallest unconsumed node id > last.
        node = int(2147483647)
        cursor = head
        while cursor >= 0:
            if cursor > last and cursor < node:
                node = cursor
            cursor = particle_contact_next[cursor]
        if node == 2147483647:
            break
        last = node

        contact_index = node // 3
        if not _soft_contact_force_enabled(contact_index, contact_filter):
            continue
        corner = node - 3 * contact_index
        corners = body_particle_contact_indices[contact_index]
        contact_ke = body_particle_contact_material_ke[contact_index]
        contact_kd = body_particle_contact_material_kd[contact_index]
        contact_mu = body_particle_contact_material_mu[contact_index]

        if corners[1] < 0:
            contact_force, contact_hessian = _eval_body_particle_contact(
                particle_index,
                pos[particle_index],
                pos_anchor[particle_index],
                contact_index,
                contact_ke,
                contact_kd,
                contact_mu,
                friction_epsilon,
                particle_radius,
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
                rigid_body_particle_contact_use_log_barrier,
            )
            force += contact_force
            hessian += contact_hessian
        else:
            bary = contact_barycentric[contact_index]
            contact_force, contact_hessian, _cp_world = _eval_soft_ef_contact(
                contact_index,
                corners,
                bary,
                pos,
                pos_anchor,
                particle_radius,
                contact_ke,
                contact_kd,
                contact_mu,
                friction_epsilon,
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
                rigid_body_particle_contact_use_log_barrier,
            )
            weight = bary[corner]
            force += weight * contact_force
            hessian += (weight * weight) * contact_hessian

    # Accumulate rather than overwrite: particle-body attachments of this color were already added before the
    # contact pass. One thread owns each particle of the color, so a plain read-modify-write is enough (``+=`` on
    # an array would compile to an atomic).
    particle_forces[particle_index] = particle_forces[particle_index] + force
    particle_hessians[particle_index] = particle_hessians[particle_index] + hessian


@wp.kernel
def scatter_particle_body_contact_force_and_hessian(
    # inputs
    dt: float,
    current_color: int,
    pos_anchor: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    particle_colors: wp.array[int],
    # body-particle contact
    friction_epsilon: float,
    rigid_body_particle_contact_use_log_barrier: bool,
    particle_radius: wp.array[float],
    body_particle_contact_indices: wp.array[wp.vec3i],
    body_particle_contact_count: wp.array[int],
    contact_filter: _SoftContactFilterData,
    body_particle_contact_max: int,
    worker_count: int,
    # Per-contact material shared with the rigid side.
    body_particle_contact_material_ke: wp.array[float],
    body_particle_contact_material_kd: wp.array[float],
    body_particle_contact_material_mu: wp.array[float],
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
    contact_barycentric: wp.array[wp.vec3],
    # outputs
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    """Accumulate body-contact forces per contact record over the active prefix.

    Launched once per color per iteration with ``dim = worker_count``, a host-static grid no larger
    than the capacity. Each worker strides over the active records ``tid, tid + worker_count, ...``
    read from the device-side count, so the work follows the active count rather than the capacity
    and the launch stays CUDA-graph safe. A record is evaluated only when one of its corners has the
    active color, so the evaluations per iteration equal the per-particle gather's (one per corner
    incidence) but run one record per thread. Contributions are added with atomics, so the summation
    order follows scheduling; deterministic modes use
    :func:`gather_particle_body_contact_force_and_hessian` instead.
    """
    count = min(body_particle_contact_max, body_particle_contact_count[0])
    contact_index = wp.tid()
    while contact_index < count:
        corners = body_particle_contact_indices[contact_index]
        contact_ke = body_particle_contact_material_ke[contact_index]
        contact_kd = body_particle_contact_material_kd[contact_index]
        contact_mu = body_particle_contact_material_mu[contact_index]

        if corners[1] < 0:
            # Particle record (p, -1, -1).
            particle_index = corners[0]
            if particle_colors[particle_index] == current_color and _soft_contact_force_enabled(
                contact_index, contact_filter
            ):
                contact_force, contact_hessian = _eval_body_particle_contact(
                    particle_index,
                    pos[particle_index],
                    pos_anchor[particle_index],
                    contact_index,
                    contact_ke,
                    contact_kd,
                    contact_mu,
                    friction_epsilon,
                    particle_radius,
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
                    rigid_body_particle_contact_use_log_barrier,
                )
                wp.atomic_add(particle_forces, particle_index, contact_force)
                wp.atomic_add(particle_hessians, particle_index, contact_hessian)
        else:
            # Edge/face record: evaluate once, only if a corner belongs to the active color.
            active = False
            for i in range(3):
                corner_index = corners[i]
                if corner_index >= 0:
                    if particle_colors[corner_index] == current_color:
                        active = True
            if active and _soft_contact_force_enabled(contact_index, contact_filter):
                bary = contact_barycentric[contact_index]
                contact_force, contact_hessian, _cp_world = _eval_soft_ef_contact(
                    contact_index,
                    corners,
                    bary,
                    pos,
                    pos_anchor,
                    particle_radius,
                    contact_ke,
                    contact_kd,
                    contact_mu,
                    friction_epsilon,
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
                    rigid_body_particle_contact_use_log_barrier,
                )
                for i in range(3):
                    corner_index = corners[i]
                    if corner_index >= 0:
                        if particle_colors[corner_index] == current_color:
                            weight = bary[i]
                            wp.atomic_add(particle_forces, corner_index, weight * contact_force)
                            wp.atomic_add(particle_hessians, corner_index, (weight * weight) * contact_hessian)

        contact_index += worker_count


@functools.cache
def make_solve_elasticity_tile(include_triangles: bool, include_tets: bool, two_particles_per_warp: bool):
    """Build the tiled per-particle elasticity kernel, specialized at code generation.

    One kernel source serves every tiled variant: ``include_triangles`` / ``include_tets``
    statically strip the triangle+edge or tetrahedron adjacency loops (the stripped
    code is absent from the generated kernel, matching a hand-specialized one), and
    ``two_particles_per_warp`` packs two independent 16-lane particle solves into one
    32-thread warp, reducing with :func:`_warp_half_reduce_sum` to preserve the legacy
    16-lane reduction order bit for bit. Variants are memoized per flag combination.
    """

    # _warp_half_reduce_sum hardcodes a width-16 shuffle ladder.
    assert TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE == 16

    # The general face walk emits per-face diagnostics when connectivity tracing is enabled.
    use_cloth_tile = (
        two_particles_per_warp
        and include_triangles
        and not include_tets
        and "connectivity" not in VBD_DEBUG_PRINTING_OPTIONS
    )

    @wp.kernel(module="unique", enable_backward=False)
    def solve_elasticity_tile_kernel(
        dt: float,
        particle_ids_in_color: wp.array[wp.int32],
        pos_prev: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        mass: wp.array[float],
        inertia: wp.array[wp.vec3],
        particle_flags: wp.array[wp.int32],
        tri_indices: wp.array2d[wp.int32],
        tri_poses: wp.array[wp.mat22],
        tri_materials: wp.array2d[float],
        tri_areas: wp.array[float],
        edge_indices: wp.array2d[wp.int32],
        edge_rest_angles: wp.array[float],
        edge_rest_length: wp.array[float],
        edge_bending_properties: wp.array2d[float],
        tet_indices: wp.array2d[wp.int32],
        tet_poses: wp.array[wp.mat33],
        tet_materials: wp.array2d[float],
        particle_adjacency: MeshAdjacencyData,
        particle_forces: wp.array[wp.vec3],
        particle_hessians: wp.array[wp.mat33],
        particle_world: wp.array[wp.int32],
        # output
        particle_displacements: wp.array[wp.vec3],
        world_residual: wp.array[float],
    ):
        tid = wp.tid()
        particle_slot = tid // TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
        thread_idx = tid % TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE

        particle_slot_valid = True
        if wp.static(two_particles_per_warp):
            # Odd color sizes leave the second half-warp slot empty; it must still reach the
            # warp-wide reductions, so it cannot early-return.
            particle_slot_valid = particle_slot < particle_ids_in_color.shape[0]

        particle_index = wp.int32(0)
        particle_is_dynamic = False
        if wp.static(use_cloth_tile):
            particle_index = particle_ids_in_color[wp.min(particle_slot, particle_ids_in_color.shape[0] - 1)]
            vertex_mass = mass[particle_index]
            particle_is_dynamic = particle_slot_valid and not vbd_particle_is_fixed(
                particle_flags[particle_index], vertex_mass
            )
        elif particle_slot_valid:
            particle_index = particle_ids_in_color[particle_slot]
            particle_is_dynamic = not vbd_particle_is_fixed(particle_flags[particle_index], mass[particle_index])

        if wp.static(not two_particles_per_warp):
            # Whole 16-lane block shares one particle: safe to retire inactive blocks early.
            if not particle_is_dynamic:
                if thread_idx == 0:
                    particle_displacements[particle_index] = wp.vec3(0.0)
                return

        f = wp.vec3(0.0)
        h = wp.mat33(0.0)

        if wp.static(use_cloth_tile):
            # Issue independent vertex and first-element loads before evaluating the membrane.
            saved_mass = vertex_mass
            saved_hessian = particle_hessians[particle_index]
            saved_inertia = inertia[particle_index]
            saved_position = pos[particle_index]
            saved_force = particle_forces[particle_index]
            saved_displacement = particle_displacements[particle_index]
            saved_world = int(0)
            if world_residual:
                saved_world = particle_world[particle_index]

            face_offset = int(0)
            face_end = int(0)
            edge_offset = int(0)
            edge_end = int(0)
            face = int(0)
            order = int(0)
            edge_index = int(0)
            edge_order = int(0)
            if tri_indices.shape[0] > 0 and particle_adjacency.v_adj_tris.shape[0] > 0:
                face_offset = particle_adjacency.v_adj_tris_offsets[particle_index] + 2 * thread_idx
                face_end = particle_adjacency.v_adj_tris_offsets[particle_index + 1]
                # Each entry contains an element ID and local corner. Inactive lanes
                # can read a valid pair but contribute zero to the reduction.
                address = wp.max(0, wp.min(face_offset, face_end - 2))
                face = particle_adjacency.v_adj_tris[address]
                order = particle_adjacency.v_adj_tris[address + 1]
            if edge_indices.shape[0] > 0 and particle_adjacency.v_adj_edges.shape[0] > 0:
                edge_offset = particle_adjacency.v_adj_edges_offsets[particle_index] + 2 * thread_idx
                edge_end = particle_adjacency.v_adj_edges_offsets[particle_index + 1]
                address = wp.max(0, wp.min(edge_offset, edge_end - 2))
                edge_index = particle_adjacency.v_adj_edges[address]
                edge_order = particle_adjacency.v_adj_edges[address + 1]

            stiffness = float(0.0)
            if edge_indices.shape[0] > 0 and particle_adjacency.v_adj_edges.shape[0] > 0:
                stiffness = edge_bending_properties[edge_index, 0]

            if tri_indices.shape[0] > 0 and particle_adjacency.v_adj_tris.shape[0] > 0:
                v0 = tri_indices[face, 0]
                v1 = tri_indices[face, 1]
                v2 = tri_indices[face, 2]
                mu = tri_materials[face, 0]
                lmbd = tri_materials[face, 1]
                damping = tri_materials[face, 2]
                pose = tri_poses[face]
                area = tri_areas[face]
                if face_offset < face_end and particle_is_dynamic and (mu > 0.0 or lmbd > 0.0):
                    f, h = _evaluate_membrane_from_vertices(
                        v0, v1, v2, order, pos, pos_prev, pose, area, mu, lmbd, damping, dt
                    )

            if particle_is_dynamic:
                face_offset += 2 * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
                while face_offset < face_end:
                    face = particle_adjacency.v_adj_tris[face_offset]
                    order = particle_adjacency.v_adj_tris[face_offset + 1]
                    mu = tri_materials[face, 0]
                    lmbd = tri_materials[face, 1]
                    if mu > 0.0 or lmbd > 0.0:
                        face_force, face_stiffness = evaluate_neo_hookean_membrane_force_hessian(
                            face,
                            order,
                            pos,
                            pos_prev,
                            tri_indices,
                            tri_poses[face],
                            tri_areas[face],
                            mu,
                            lmbd,
                            tri_materials[face, 2],
                            dt,
                        )
                        f += face_force
                        h += face_stiffness
                    face_offset += 2 * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE

                while edge_offset < edge_end:
                    if stiffness > 0.0:
                        edge_force, edge_stiffness = evaluate_dihedral_angle_based_bending_force_hessian(
                            edge_index,
                            edge_order,
                            pos,
                            pos_prev,
                            edge_indices,
                            edge_rest_angles,
                            edge_rest_length,
                            stiffness,
                            edge_bending_properties[edge_index, 1],
                            dt,
                            True,
                        )
                        f += edge_force
                        h += edge_stiffness
                    edge_offset += 2 * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
                    if edge_offset < edge_end:
                        edge_index = particle_adjacency.v_adj_edges[edge_offset]
                        edge_order = particle_adjacency.v_adj_edges[edge_offset + 1]
                        stiffness = edge_bending_properties[edge_index, 0]
        elif particle_is_dynamic:
            if wp.static(include_triangles):
                if tri_indices.shape[0] > 0:
                    batch_counter = wp.int32(0)
                    num_adj_faces = get_vertex_num_adjacent_faces(particle_adjacency, particle_index)
                    # loop through all the adjacent triangles using the whole 16-lane group
                    while batch_counter + thread_idx < num_adj_faces:
                        adj_tri_counter = thread_idx + batch_counter
                        batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
                        tri_index, vertex_order = get_vertex_adjacent_face_id_order(
                            particle_adjacency, particle_index, adj_tri_counter
                        )

                        # fmt: off
                        if wp.static("connectivity" in VBD_DEBUG_PRINTING_OPTIONS):
                            wp.printf(
                                "particle: %d | num_adj_faces: %d | ",
                                particle_index,
                                get_vertex_num_adjacent_faces(particle_adjacency, particle_index),
                            )
                            wp.printf("i_face: %d | face id: %d | v_order: %d | ", adj_tri_counter, tri_index, vertex_order)
                            wp.printf(
                                "face: %d %d %d\n",
                                tri_indices[tri_index, 0],
                                tri_indices[tri_index, 1],
                                tri_indices[tri_index, 2],
                            )
                        # fmt: on

                        if tri_materials[tri_index, 0] > 0.0 or tri_materials[tri_index, 1] > 0.0:
                            f_tri, h_tri = evaluate_neo_hookean_membrane_force_hessian(
                                tri_index,
                                vertex_order,
                                pos,
                                pos_prev,
                                tri_indices,
                                tri_poses[tri_index],
                                tri_areas[tri_index],
                                tri_materials[tri_index, 0],
                                tri_materials[tri_index, 1],
                                tri_materials[tri_index, 2],
                                dt,
                            )

                            f += f_tri
                            h += h_tri

                if edge_indices.shape[0] > 0:
                    batch_counter = wp.int32(0)
                    num_adj_edges = get_vertex_num_adjacent_edges(particle_adjacency, particle_index)
                    while batch_counter + thread_idx < num_adj_edges:
                        adj_edge_counter = batch_counter + thread_idx
                        batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
                        nei_edge_index, vertex_order_on_edge = get_vertex_adjacent_edge_id_order(
                            particle_adjacency, particle_index, adj_edge_counter
                        )
                        if edge_bending_properties[nei_edge_index, 0] > 0.0:
                            f_edge, h_edge = evaluate_dihedral_angle_based_bending_force_hessian(
                                nei_edge_index,
                                vertex_order_on_edge,
                                pos,
                                pos_prev,
                                edge_indices,
                                edge_rest_angles,
                                edge_rest_length,
                                edge_bending_properties[nei_edge_index, 0],
                                edge_bending_properties[nei_edge_index, 1],
                                dt,
                            )

                            f += f_edge
                            h += h_edge

            if wp.static(include_tets):
                if tet_indices.shape[0] > 0:
                    batch_counter = wp.int32(0)
                    num_adj_tets = get_vertex_num_adjacent_tets(particle_adjacency, particle_index)
                    while batch_counter + thread_idx < num_adj_tets:
                        adj_tet_counter = batch_counter + thread_idx
                        batch_counter += TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE
                        nei_tet_index, vertex_order_on_tet = get_vertex_adjacent_tet_id_order(
                            particle_adjacency, particle_index, adj_tet_counter
                        )
                        if tet_materials[nei_tet_index, 0] > 0.0 or tet_materials[nei_tet_index, 1] > 0.0:
                            f_tet, h_tet = evaluate_volumetric_neo_hookean_force_and_hessian(
                                nei_tet_index,
                                vertex_order_on_tet,
                                pos_prev,
                                pos,
                                tet_indices,
                                tet_poses[nei_tet_index],
                                tet_materials[nei_tet_index, 0],
                                tet_materials[nei_tet_index, 1],
                                tet_materials[nei_tet_index, 2],
                                dt,
                            )

                            f += f_tet
                            h += h_tet

        if wp.static(two_particles_per_warp):
            # The legacy 16-thread tile reduction uses the same 8,4,2,1 butterfly tree for lane
            # zero. Scalar shuffles retain that arithmetic order while allowing the two half-warps
            # to solve independent particles in one full warp.
            f_total = wp.vec3(
                _warp_half_reduce_sum(f[0]),
                _warp_half_reduce_sum(f[1]),
                _warp_half_reduce_sum(f[2]),
            )
            if wp.static(use_cloth_tile):
                # Internal force derivatives are symmetric; the external Hessian is added in full below.
                xx = _warp_half_reduce_sum(h[0, 0])
                xy = _warp_half_reduce_sum(h[0, 1])
                xz = _warp_half_reduce_sum(h[0, 2])
                yy = _warp_half_reduce_sum(h[1, 1])
                yz = _warp_half_reduce_sum(h[1, 2])
                zz = _warp_half_reduce_sum(h[2, 2])
                h_total = wp.mat33(xx, xy, xz, xy, yy, yz, xz, yz, zz)
            else:
                h_total = wp.mat33(
                    _warp_half_reduce_sum(h[0, 0]),
                    _warp_half_reduce_sum(h[0, 1]),
                    _warp_half_reduce_sum(h[0, 2]),
                    _warp_half_reduce_sum(h[1, 0]),
                    _warp_half_reduce_sum(h[1, 1]),
                    _warp_half_reduce_sum(h[1, 2]),
                    _warp_half_reduce_sum(h[2, 0]),
                    _warp_half_reduce_sum(h[2, 1]),
                    _warp_half_reduce_sum(h[2, 2]),
                )
        else:
            f_tile = wp.tile(f, preserve_type=True)
            h_tile = wp.tile(h, preserve_type=True)

            f_total = wp.tile_reduce(wp.add, f_tile)[0]
            h_total = wp.tile_reduce(wp.add, h_tile)[0]

        if thread_idx == 0 and particle_slot_valid:
            if wp.static(two_particles_per_warp):
                if not particle_is_dynamic:
                    particle_displacements[particle_index] = wp.vec3(0.0)
                    return
            dt_sqr_reciprocal = 1.0 / (dt * dt)
            if wp.static(use_cloth_tile):
                h_total = h_total + saved_mass * dt_sqr_reciprocal * wp.identity(n=3, dtype=float) + saved_hessian
            else:
                h_total = (
                    h_total
                    + mass[particle_index] * dt_sqr_reciprocal * wp.identity(n=3, dtype=float)
                    + particle_hessians[particle_index]
                )
            det = wp.determinant(h_total)
            if abs(det) > 1e-8:
                h_inv = wp.inverse(h_total)
                if wp.static(use_cloth_tile):
                    f_total = f_total + saved_mass * (saved_inertia - saved_position) * dt_sqr_reciprocal + saved_force
                    dx = h_inv * f_total
                    particle_displacements[particle_index] = saved_displacement + dx
                    if world_residual:
                        record_world_residual(world_residual, saved_world, wp.dot(f_total, dx))
                else:
                    f_total = (
                        f_total
                        + mass[particle_index] * (inertia[particle_index] - pos[particle_index]) * dt_sqr_reciprocal
                        + particle_forces[particle_index]
                    )
                    dx = h_inv * f_total
                    particle_displacements[particle_index] = particle_displacements[particle_index] + dx
                    if world_residual:
                        record_world_residual(world_residual, particle_world[particle_index], wp.dot(f_total, dx))
            elif world_residual and not wp.isfinite(det):
                # A non-finite Hessian also skips the update; report it instead of dropping the particle.
                record_world_residual(world_residual, particle_world[particle_index], wp.inf)

    return solve_elasticity_tile_kernel


@wp.func(inline=True)
def _scalar_native_tet_head(
    adjacency: wp.array[wp.int32],
    begin: int,
    slot: int,
    count: int,
):
    entry = wp.vec2i(-1, 0)
    if slot < count:
        offset = begin + slot * 2
        entry = wp.vec2i(adjacency[offset], adjacency[offset + 1])
    return entry


@wp.func(inline=True)
def _scalar_native_material(tet_id: int, materials: wp.array2d[float]):
    material = wp.vec3()
    if tet_id >= 0:
        material = wp.vec3(materials[tet_id, 0], materials[tet_id, 1], materials[tet_id, 2])
    return material


@wp.struct
class _ScalarTetInputs:
    active: bool
    order: int
    vertices: wp.vec4i
    pose: wp.mat33
    material: wp.vec3


@wp.func(inline=True)
def _scalar_native_vertices(tet_id: int, indices: wp.array2d[wp.int32]):
    vertices = wp.vec4i()
    if tet_id >= 0:
        vertices = wp.vec4i(indices[tet_id, 0], indices[tet_id, 1], indices[tet_id, 2], indices[tet_id, 3])
    return vertices


@wp.func(inline=True)
def _scalar_native_stage_tet(
    entry: wp.vec2i,
    material: wp.vec3,
    vertices: wp.vec4i,
    poses: wp.array[wp.mat33],
) -> _ScalarTetInputs:
    tet = _ScalarTetInputs()
    tet.active = material[0] > 0.0 or material[1] > 0.0
    if tet.active:
        tet_id = entry[0]
        tet.order = entry[1]
        tet.vertices = vertices
        tet.pose = poses[tet_id]
        tet.material = material
    return tet


@wp.struct
class _ScalarTetPoints:
    current0: wp.vec3
    current1: wp.vec3
    current2: wp.vec3
    current3: wp.vec3
    previous0: wp.vec3
    previous1: wp.vec3
    previous2: wp.vec3
    previous3: wp.vec3


@wp.func(inline=True)
def _scalar_native_stage_points(stencil: _ScalarTetInputs, pos: wp.array[wp.vec3], pos_prev: wp.array[wp.vec3]):
    points = _ScalarTetPoints()
    if stencil.active:
        points.current0 = pos[stencil.vertices[0]]
        points.current1 = pos[stencil.vertices[1]]
        points.current2 = pos[stencil.vertices[2]]
        points.current3 = pos[stencil.vertices[3]]
        if stencil.material[2] > 0.0:
            points.previous0 = pos_prev[stencil.vertices[0]]
            points.previous1 = pos_prev[stencil.vertices[1]]
            points.previous2 = pos_prev[stencil.vertices[2]]
            points.previous3 = pos_prev[stencil.vertices[3]]
    return points


@wp.func(inline=True)
def _scalar_native_project_column(
    left: wp.vec3, right: float, diag: wp.vec3, shape: wp.vec3, stiffness: float, volume: float
):
    entries = volume * (diag + stiffness * (right * left))
    return entries[0] * shape[0] + entries[1] * shape[1] + entries[2] * shape[2]


@wp.func(inline=True)
def _scalar_native_project_entry(
    left: wp.vec3, right: wp.vec3, diagonal: float, shape: wp.vec3, stiffness: float, volume: float
):
    col0 = _scalar_native_project_column(left, right[0], wp.vec3(diagonal, 0.0, 0.0), shape, stiffness, volume)
    col1 = _scalar_native_project_column(left, right[1], wp.vec3(0.0, diagonal, 0.0), shape, stiffness, volume)
    col2 = _scalar_native_project_column(left, right[2], wp.vec3(0.0, 0.0, diagonal), shape, stiffness, volume)
    return shape[0] * col0 + shape[1] * col1 + shape[2] * col2


@wp.func(inline=True)
def _scalar_native_damping_upper(gradient: wp.vec3):
    dx = gradient[0]
    dy = gradient[1]
    dz = gradient[2]
    return wp.spatial_vector(dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz)


@wp.func(inline=True)
def _scalar_native_tet_damping(
    points: _ScalarTetPoints,
    deformation: wp.mat33,
    rest_inverse: wp.mat33,
    shape: wp.vec3,
    rest_volume: float,
    damping: float,
    dt: float,
    force: wp.vec3,
    hessian: wp.mat33,
) -> tuple[wp.vec3, wp.mat33]:
    inv_dt = 1.0 / dt
    edges_prev = wp.matrix_from_cols(
        points.previous1 - points.previous0,
        points.previous2 - points.previous0,
        points.previous3 - points.previous0,
    )
    deformation_prev = edges_prev * rest_inverse
    f0 = wp.vec3(deformation[0, 0], deformation[1, 0], deformation[2, 0])
    f1 = wp.vec3(deformation[0, 1], deformation[1, 1], deformation[2, 1])
    f2 = wp.vec3(deformation[0, 2], deformation[1, 2], deformation[2, 2])
    f0_prev = wp.vec3(deformation_prev[0, 0], deformation_prev[1, 0], deformation_prev[2, 0])
    f1_prev = wp.vec3(deformation_prev[0, 1], deformation_prev[1, 1], deformation_prev[2, 1])
    f2_prev = wp.vec3(deformation_prev[0, 2], deformation_prev[1, 2], deformation_prev[2, 2])

    rate = (wp.dot(f0, f0) - wp.dot(f0_prev, f0_prev)) * inv_dt
    gradient = 2.0 * shape[0] * f0
    f_damp = rate * gradient
    gram = _scalar_native_damping_upper(gradient)

    rate = (wp.dot(f0, f1) - wp.dot(f0_prev, f1_prev)) * inv_dt
    gradient = shape[0] * f1 + shape[1] * f0
    f_damp = f_damp + 2.0 * rate * gradient
    gram = gram + 2.0 * _scalar_native_damping_upper(gradient)

    rate = (wp.dot(f0, f2) - wp.dot(f0_prev, f2_prev)) * inv_dt
    gradient = shape[0] * f2 + shape[2] * f0
    f_damp = f_damp + 2.0 * rate * gradient
    gram = gram + 2.0 * _scalar_native_damping_upper(gradient)

    rate = (wp.dot(f1, f1) - wp.dot(f1_prev, f1_prev)) * inv_dt
    gradient = 2.0 * shape[1] * f1
    f_damp = f_damp + rate * gradient
    gram = gram + _scalar_native_damping_upper(gradient)

    rate = (wp.dot(f1, f2) - wp.dot(f1_prev, f2_prev)) * inv_dt
    gradient = shape[1] * f2 + shape[2] * f1
    f_damp = f_damp + 2.0 * rate * gradient
    gram = gram + 2.0 * _scalar_native_damping_upper(gradient)

    rate = (wp.dot(f2, f2) - wp.dot(f2_prev, f2_prev)) * inv_dt
    gradient = 2.0 * shape[2] * f2
    f_damp = f_damp + rate * gradient
    gram = gram + _scalar_native_damping_upper(gradient)

    damping_gram = wp.mat33(
        gram[0],
        gram[1],
        gram[2],
        gram[1],
        gram[3],
        gram[4],
        gram[2],
        gram[4],
        gram[5],
    )
    force = force - rest_volume * damping * f_damp
    hessian = hessian + rest_volume * damping * inv_dt * damping_gram
    return force, hessian


@wp.func(inline=True)
def _scalar_native_evaluate_tet(
    points: _ScalarTetPoints,
    v_order: int,
    Dm_inv: wp.mat33,
    mu: float,
    lmbd: float,
    damping: float,
    dt: float,
) -> tuple[wp.vec3, wp.mat33]:
    v0 = points.current0
    v1 = points.current1
    v2 = points.current2
    v3 = points.current3

    rest_volume = 1.0 / (wp.determinant(Dm_inv) * 6.0)

    Ds = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0)
    F = Ds * Dm_inv

    f = vec9(
        F[0, 0],
        F[1, 0],
        F[2, 0],
        F[0, 1],
        F[1, 1],
        F[2, 1],
        F[0, 2],
        F[1, 2],
        F[2, 2],
    )

    J = wp.determinant(F)
    # Convert Lamé parameters to stable Neo-Hookean parameters per Smith et al.
    # 2018, §3.4 (eq. 13): the symbols (mu, lambda) appearing in the NH energy
    # are not directly the Lamé parameters; matching the small-strain limit
    # gives mu_NH = mu_Lamé, lambda_NH = lambda_Lamé + mu_Lamé.
    mu_nh = mu
    lmbd_nh = lmbd + mu
    lmbd_safe = wp.sign(lmbd_nh) * wp.max(wp.abs(lmbd_nh), 1e-6)
    alpha = 1.0 + mu_nh / lmbd_safe
    # Compute cofactor (adjugate) matrix directly for numerical stability when J ≈ 0
    cof = compute_cofactor(F)

    cof_vec = vec9(
        cof[0, 0],
        cof[1, 0],
        cof[2, 0],
        cof[0, 1],
        cof[1, 1],
        cof[2, 1],
        cof[0, 2],
        cof[1, 2],
        cof[2, 2],
    )

    s = lmbd_nh * (J - alpha)
    P_vec = rest_volume * (mu_nh * f + s * cof_vec)

    # The full elastic Hessian also has an s * d^2 J / dF^2 term, but its
    # contribution to VBD's per-vertex 3x3 block is identically zero:
    # the Levi-Civita tensor in d^2 J / dF^2 contracts against (m^a x m^a),
    # which vanishes. Drop it; the remaining two terms are SPD by inspection.
    if v_order == 0:
        m = wp.vec3(
            -(Dm_inv[0, 0] + Dm_inv[1, 0] + Dm_inv[2, 0]),
            -(Dm_inv[0, 1] + Dm_inv[1, 1] + Dm_inv[2, 1]),
            -(Dm_inv[0, 2] + Dm_inv[1, 2] + Dm_inv[2, 2]),
        )
    elif v_order == 1:
        m = wp.vec3(Dm_inv[0, 0], Dm_inv[0, 1], Dm_inv[0, 2])
    elif v_order == 2:
        m = wp.vec3(Dm_inv[1, 0], Dm_inv[1, 1], Dm_inv[1, 2])
    else:
        m = wp.vec3(Dm_inv[2, 0], Dm_inv[2, 1], Dm_inv[2, 2])

    force = wp.vec3(
        -(P_vec[0] * m[0] + P_vec[3] * m[1] + P_vec[6] * m[2]),
        -(P_vec[1] * m[0] + P_vec[4] * m[1] + P_vec[7] * m[2]),
        -(P_vec[2] * m[0] + P_vec[5] * m[1] + P_vec[8] * m[2]),
    )
    row0 = wp.vec3(cof[0, 0], cof[0, 1], cof[0, 2])
    row1 = wp.vec3(cof[1, 0], cof[1, 1], cof[1, 2])
    row2 = wp.vec3(cof[2, 0], cof[2, 1], cof[2, 2])
    hessian = wp.mat33(
        _scalar_native_project_entry(row0, row0, mu_nh, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row0, row1, 0.0, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row0, row2, 0.0, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row1, row0, 0.0, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row1, row1, mu_nh, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row1, row2, 0.0, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row2, row0, 0.0, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row2, row1, 0.0, m, lmbd_nh, rest_volume),
        _scalar_native_project_entry(row2, row2, mu_nh, m, lmbd_nh, rest_volume),
    )

    if damping > 0.0:
        force, hessian = _scalar_native_tet_damping(
            points,
            F,
            Dm_inv,
            m,
            rest_volume,
            damping,
            dt,
            force,
            hessian,
        )

    return force, hessian


@wp.func(inline=True)
def _scalar_native_accumulate_elasticity(
    particle_index: int,
    dt: float,
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    particle_adjacency: MeshAdjacencyData,
    f: wp.vec3,
    h: wp.mat33,
):
    """Add the membrane, bending, and tet elasticity force and Hessian incident to a particle."""
    adjacency = particle_adjacency.v_adj_tets
    tet_begin = int(0)
    num_adj_tets = int(0)
    if tet_indices.shape[0] > 0:
        tet_begin = particle_adjacency.v_adj_tets_offsets[particle_index]
        tet_end = particle_adjacency.v_adj_tets_offsets[particle_index + 1]
        num_adj_tets = (tet_end - tet_begin) >> 1
    first_entry = _scalar_native_tet_head(adjacency, tet_begin, 0, num_adj_tets)
    second_entry = _scalar_native_tet_head(adjacency, tet_begin, 1, num_adj_tets)
    next_entry = _scalar_native_tet_head(adjacency, tet_begin, 2, num_adj_tets)
    distant_entry = _scalar_native_tet_head(adjacency, tet_begin, 3, num_adj_tets)
    first_material = _scalar_native_material(first_entry[0], tet_materials)
    second_material = _scalar_native_material(second_entry[0], tet_materials)
    next_material = _scalar_native_material(next_entry[0], tet_materials)
    first_vertices = _scalar_native_vertices(first_entry[0], tet_indices)
    second_vertices = _scalar_native_vertices(second_entry[0], tet_indices)
    next_vertices = _scalar_native_vertices(next_entry[0], tet_indices)

    f, h = _accumulate_membrane(
        particle_index,
        dt,
        pos_prev,
        pos,
        tri_indices,
        tri_poses,
        tri_materials,
        tri_areas,
        particle_adjacency,
        f,
        h,
    )

    current = _scalar_native_stage_tet(first_entry, first_material, first_vertices, tet_poses)
    current_points = _scalar_native_stage_points(current, pos, pos_prev)

    f, h = _accumulate_bending(
        particle_index,
        dt,
        pos_prev,
        pos,
        edge_indices,
        edge_rest_angles,
        edge_rest_length,
        edge_bending_properties,
        particle_adjacency,
        f,
        h,
    )

    for slot in range(num_adj_tets):
        ahead_entry = _scalar_native_tet_head(adjacency, tet_begin, slot + 4, num_adj_tets)
        ahead_material = _scalar_native_material(distant_entry[0], tet_materials)
        ahead_vertices = _scalar_native_vertices(distant_entry[0], tet_indices)
        following = _scalar_native_stage_tet(second_entry, second_material, second_vertices, tet_poses)
        following_points = _scalar_native_stage_points(following, pos, pos_prev)
        if current.active:
            f_tet, h_tet = _scalar_native_evaluate_tet(
                current_points,
                current.order,
                current.pose,
                current.material[0],
                current.material[1],
                current.material[2],
                dt,
            )
            f += f_tet
            h += h_tet

        current = following
        current_points = following_points
        second_entry = next_entry
        second_material = next_material
        second_vertices = next_vertices
        next_entry = distant_entry
        next_material = ahead_material
        next_vertices = ahead_vertices
        distant_entry = ahead_entry

    return f, h


@wp.kernel(launch_bounds=(256, 1))
def solve_elasticity(
    dt: float,
    particle_ids_in_color: wp.array[wp.int32],
    pos_prev: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    mass: wp.array[float],
    inertia: wp.array[wp.vec3],
    particle_flags: wp.array[wp.int32],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_materials: wp.array2d[float],
    tri_areas: wp.array[float],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angles: wp.array[float],
    edge_rest_length: wp.array[float],
    edge_bending_properties: wp.array2d[float],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    tet_materials: wp.array2d[float],
    particle_adjacency: MeshAdjacencyData,
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
    particle_world: wp.array[wp.int32],
    # output
    particle_displacements: wp.array[wp.vec3],
    world_residual: wp.array[float],
):
    t_id = wp.tid()

    particle_index = particle_ids_in_color[t_id]

    if vbd_particle_is_fixed(particle_flags[particle_index], mass[particle_index]):
        particle_displacements[particle_index] = wp.vec3(0.0)
        return

    dt_sqr_reciprocal = 1.0 / (dt * dt)

    # inertia force and hessian
    f = mass[particle_index] * (inertia[particle_index] - pos[particle_index]) * (dt_sqr_reciprocal)
    h = mass[particle_index] * dt_sqr_reciprocal * wp.identity(n=3, dtype=float)

    # fmt: off
    if wp.static("inertia_force_hessian" in VBD_DEBUG_PRINTING_OPTIONS):
        wp.printf(
            "particle: %d after accumulate inertia\nforce:\n %f %f %f, \nhessian:, \n%f %f %f, \n%f %f %f, \n%f %f %f\n",
            particle_index,
            f[0], f[1], f[2], h[0, 0], h[0, 1], h[0, 2], h[1, 0], h[1, 1], h[1, 2], h[2, 0], h[2, 1], h[2, 2],
        )

    f, h = _scalar_native_accumulate_elasticity(
        particle_index,
        dt,
        pos_prev,
        pos,
        tri_indices,
        tri_poses,
        tri_materials,
        tri_areas,
        edge_indices,
        edge_rest_angles,
        edge_rest_length,
        edge_bending_properties,
        tet_indices,
        tet_poses,
        tet_materials,
        particle_adjacency,
        f,
        h,
    )

    # fmt: off
    if wp.static("overall_force_hessian" in VBD_DEBUG_PRINTING_OPTIONS):
        wp.printf(
            "vertex: %d final\noverall force:\n %f %f %f, \noverall hessian:, \n%f %f %f, \n%f %f %f, \n%f %f %f\n",
            particle_index,
            f[0], f[1], f[2], h[0, 0], h[0, 1], h[0, 2], h[1, 0], h[1, 1], h[1, 2], h[2, 0], h[2, 1], h[2, 2],
        )

    # fmt: on
    h = h + particle_hessians[particle_index]
    f = f + particle_forces[particle_index]

    det = wp.determinant(h)
    if abs(det) > 1e-8:
        h_inv = wp.inverse(h)
        dx = h_inv * f
        particle_displacements[particle_index] = particle_displacements[particle_index] + dx
        if world_residual:
            record_world_residual(world_residual, particle_world[particle_index], wp.dot(f, dx))
    elif world_residual and not wp.isfinite(det):
        # A non-finite Hessian also skips the update; report it instead of dropping the particle.
        record_world_residual(world_residual, particle_world[particle_index], wp.inf)
