# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the VBD solver."""

import gc
import math
import sys
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton import NewtonDeprecationWarning
from newton._src.core.types import MAXVAL
from newton._src.geometry.hashtable import hashtable_insert
from newton._src.geometry.sdf_planar_recovery import (
    MeshRecoveryContact,
    MeshRecoveryData,
    _pair_key,
    _recovery_probe_limit,
    allocate_mesh_recovery,
)
from newton._src.geometry.soft_contacts_mesh import _SoftContactFilterData
from newton._src.geometry.tri_mesh_collision import build_tri_mesh_collision_info
from newton._src.solvers.vbd import particle_vbd_kernels, rigid_vbd_kernels
from newton._src.solvers.vbd.particle_vbd_kernels import (
    NUM_THREADS_PER_COLLISION_PRIMITIVE,
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    apply_planar_truncation_parallel_by_collision,
    build_particle_body_contact_adjacency_active,
    create_edge_edge_division_plane_closest_pt,
    create_vertex_triangle_division_plane_closest_pt,
    evaluate_dihedral_angle_based_bending_force_hessian,
    evaluate_edge_edge_contact_2_vertices,
    evaluate_neo_hookean_membrane_force_hessian,
    evaluate_self_contact_force_norm,
    evaluate_spring_force_and_hessian,
    evaluate_spring_force_and_hessian_both_vertices,
    evaluate_vertex_triangle_collision_force_hessian_4_vertices,
    evaluate_volumetric_neo_hookean_force_and_hessian,
    gather_particle_body_contact_force_and_hessian,
    make_solve_elasticity_tile,
    scatter_particle_body_contact_force_and_hessian,
    solve_elasticity,
)
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    RigidContactHistory,
    _alm_relaxed_ascent,
    _anchor_hinge_angle,
    _angular_compliance_from_hessian,
    _compliant_alm_coefficients,
    _compute_body_particle_contact_force,
    _contact_angular_conditioning_scales,
    _contact_angular_conditioning_scales_from_mobility,
    _contact_damped_normal_response,
    _contact_start_compression,
    _contact_tangent_conditioning_scale,
    _eval_body_particle_contact,
    _eval_soft_ef_contact,
    _evaluate_contact_normal_row,
    _evaluate_rigid_contact_for_body,
    _evaluate_rigid_soft_contact_force_norm,
    _joint_angular_rho_seed,
    _pack_tangent_metric,
    _point_force_to_body_torque_and_hessian,
    _project_friction_disk_metric,
    _project_friction_update_force_only,
    accumulate_body_body_contacts_per_body,
    accumulate_body_particle_attachments_per_body,
    build_body_body_contact_lists,
    build_body_particle_contact_lists,
    compute_kappa_and_jacobian,
    compute_rigid_contact_forces,
    evaluate_angular_constraint_force_hessian,
    evaluate_body_particle_attachment_particle_force_hessian,
    evaluate_body_particle_contact,
    evaluate_linear_constraint_force_hessian,
    evaluate_rigid_contact_angular_friction,
    init_body_body_contacts_alm,
    init_body_particle_contacts,
    place_dat_division_plane,
    planar_truncation_t,
    rigid_point_trajectory,
    rigid_trajectory_truncation_t,
    snapshot_body_body_contact_history,
    step_body_body_contact_C0_lambda,
    update_duals_body_body_contacts,
    update_duals_joint,
)
from newton._src.solvers.vbd.solver_vbd import (
    _PARTICLE_CONTACT_GATHER_BLOCK_DIM,
    _is_tet_only_elasticity_model,
    _select_rigid_block_dim,
)
from newton._src.solvers.vbd.vbd_coupling_kernels import _harvest_vbd_proxy_wrenches_kernel
from newton._src.utils.mesh import MeshAdjacencyData
from newton.solvers.experimental.coupled import SolverCoupledProxy
from newton.tests.unittest_utils import (
    add_function_test,
    configure_sdf_for_collision_shapes,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)

devices = get_test_devices()
cpu_devices = [device for device in devices if device.is_cpu]
cuda_devices = [device for device in devices if device.is_cuda]


@wp.func
def evaluate_rigid_contact_normal_sliding(
    body_a_index: int,
    body_b_index: int,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    contact_point_a_local: wp.vec3,
    contact_point_b_local: wp.vec3,
    contact_surface_velocity: wp.vec3,
    contact_offset_a_local: wp.vec3,
    contact_offset_b_local: wp.vec3,
    contact_normal: wp.vec3,
    penetration_depth: float,
    normal_solve_weight: float,
    contact_material_ke: float,
    contact_tangent_rho: wp.mat22,
    contact_kd: float,
    contact_lam: wp.vec3,
    friction_mu: float,
    dt: float,
    friction_c0: wp.vec3,
):
    """Evaluate the body solve's normal row and both bodies' force/Hessian blocks for one contact."""
    X_wa = body_q[body_a_index] if body_a_index >= 0 else wp.transform_identity()
    body_a_com_local = body_com[body_a_index] if body_a_index >= 0 else wp.vec3(0.0)
    X_wb = body_q[body_b_index] if body_b_index >= 0 else wp.transform_identity()
    body_b_com_local = body_com[body_b_index] if body_b_index >= 0 else wp.vec3(0.0)

    prev_a = contact_point_a_local
    if body_a_index >= 0:
        prev_a = wp.transform_point(body_q_prev[body_a_index], contact_point_a_local)
    prev_b = contact_point_b_local
    if body_b_index >= 0:
        prev_b = wp.transform_point(body_q_prev[body_b_index], contact_point_b_local)
    contact_margin = penetration_depth + wp.dot(
        contact_normal,
        wp.transform_point(X_wb, contact_point_b_local) - wp.transform_point(X_wa, contact_point_a_local),
    )
    lam_n = wp.dot(contact_lam, contact_normal)
    normal_active, f_n, normal_primal_k = _evaluate_contact_normal_row(
        _contact_start_compression(prev_a, prev_b, contact_normal, contact_margin),
        0.0,
        penetration_depth,
        penetration_depth,
        normal_solve_weight,
        contact_material_ke,
        contact_kd,
        lam_n,
        dt,
    )
    if not normal_active:
        zero_vec = wp.vec3(0.0)
        zero_mat = wp.mat33(0.0)
        return (zero_vec, zero_vec, zero_mat, zero_mat, zero_mat, zero_vec, zero_vec, zero_mat, zero_mat, zero_mat)

    force_a, torque_a, h_ll, h_al_a, h_aa_a = _evaluate_rigid_contact_for_body(
        True,
        body_a_index,
        body_b_index,
        body_q_prev,
        body_a_com_local,
        contact_point_a_local,
        contact_point_b_local,
        contact_surface_velocity,
        contact_offset_a_local,
        contact_offset_b_local,
        contact_normal,
        normal_primal_k,
        f_n,
        lam_n,
        contact_lam,
        contact_tangent_rho,
        friction_mu,
        dt,
        friction_c0,
        X_wa,
        X_wb,
    )
    force_b, torque_b, _h_ll_b, h_al_b, h_aa_b = _evaluate_rigid_contact_for_body(
        False,
        body_a_index,
        body_b_index,
        body_q_prev,
        body_b_com_local,
        contact_point_a_local,
        contact_point_b_local,
        contact_surface_velocity,
        contact_offset_a_local,
        contact_offset_b_local,
        contact_normal,
        normal_primal_k,
        f_n,
        lam_n,
        contact_lam,
        contact_tangent_rho,
        friction_mu,
        dt,
        friction_c0,
        X_wa,
        X_wb,
    )

    return force_a, torque_a, h_ll, h_al_a, h_aa_a, force_b, torque_b, h_ll, h_al_b, h_aa_b


@wp.kernel
def _evaluate_body_particle_attachment_kernel(
    particle_pos: wp.vec3,
    body_pose: wp.transform,
    body_com: wp.vec3,
    body_point: wp.vec3,
    stiffness: float,
    particle_force: wp.array[wp.vec3],
    body_force: wp.array[wp.vec3],
    body_torque: wp.array[wp.vec3],
):
    """Expose attachment force evaluation for action-reaction testing."""
    f_particle, hessian = evaluate_body_particle_attachment_particle_force_hessian(
        particle_pos,
        particle_pos,
        body_pose,
        body_pose,
        body_point,
        wp.inf,
        stiffness,
        0.0,
        wp.vec3(0.0),
        1.0,
    )
    f_body = -f_particle
    anchor = wp.transform_point(body_pose, body_point)
    com_world = wp.transform_point(body_pose, body_com)
    r = anchor - com_world
    torque, _h_al, _h_aa = _point_force_to_body_torque_and_hessian(r, f_body, hessian)
    particle_force[0] = f_particle
    body_force[0] = f_body
    body_torque[0] = torque


def _quat_rotate_np(q, v):
    q_vec = np.asarray(q[:3], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(q_vec, v)
    return v + float(q[3]) * t + np.cross(q_vec, t)


def _transform_point_np(xform, point):
    return np.asarray(xform[:3], dtype=np.float64) + _quat_rotate_np(xform[3:], point)


def _transform_contact_point_np(body_q, body_id, local_point):
    if body_id < 0:
        return np.asarray(local_point, dtype=np.float64)
    return _transform_point_np(body_q[body_id], local_point)


def _random_rotation_matrices(count, seed):
    rng = np.random.default_rng(seed)
    quat = rng.normal(size=(count, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return _rotation_matrices_from_quaternions(quat)


def _random_quaternions(count, seed):
    rng = np.random.default_rng(seed)
    quat = rng.normal(size=(count, 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return quat


def _rotation_matrices_from_quaternions(quat):
    x = quat[:, 0]
    y = quat[:, 1]
    z = quat[:, 2]
    w = quat[:, 3]

    rotations = np.empty((quat.shape[0], 3, 3), dtype=np.float32)
    rotations[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotations[:, 0, 1] = 2.0 * (x * y - z * w)
    rotations[:, 0, 2] = 2.0 * (x * z + y * w)
    rotations[:, 1, 0] = 2.0 * (x * y + z * w)
    rotations[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotations[:, 1, 2] = 2.0 * (y * z - x * w)
    rotations[:, 2, 0] = 2.0 * (x * z - y * w)
    rotations[:, 2, 1] = 2.0 * (y * z + x * w)
    rotations[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotations


def _contact_damping_rigid_motion_data(sample_count=100, seed=29):
    quats = _random_quaternions(sample_count, seed)
    rotations = _rotation_matrices_from_quaternions(quats)
    rng = np.random.default_rng(seed + 1)
    translations = rng.uniform(-1.0, 1.0, size=(sample_count, 3)).astype(np.float32)

    normal_rest = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    contact_distance = np.float32(0.04)
    body_rest = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    particle_rest = body_rest + contact_distance * normal_rest
    rigid_a_rest = np.array([-0.2, 0.1, 0.0], dtype=np.float32)
    rigid_b_rest = rigid_a_rest + contact_distance * normal_rest
    soft_rest = np.array(
        [
            [-0.6, -0.5, 0.0],
            [0.7, -0.4, 0.0],
            [0.1, 0.8, 0.0],
            [0.05, 0.1, contact_distance],
        ],
        dtype=np.float32,
    )
    # Two crossed edges, the second one ``contact_distance`` above the first; closest points at both midpoints.
    edge_rest = np.array(
        [
            [-0.3, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [0.0, -0.3, contact_distance],
            [0.0, 0.3, contact_distance],
        ],
        dtype=np.float32,
    )

    body_q_prev = np.empty((sample_count, 7), dtype=np.float32)
    body_q = np.empty((sample_count, 7), dtype=np.float32)
    rigid_body_q_prev = np.empty((2 * sample_count, 7), dtype=np.float32)
    rigid_body_q = np.empty((2 * sample_count, 7), dtype=np.float32)
    particle_q_prev = np.empty((sample_count, 3), dtype=np.float32)
    particle_q = np.empty((sample_count, 3), dtype=np.float32)
    contact_normal = np.empty((sample_count, 3), dtype=np.float32)
    soft_pos_anchor = np.empty((4 * sample_count, 3), dtype=np.float32)
    soft_pos = np.empty((4 * sample_count, 3), dtype=np.float32)
    tri_indices = np.empty((sample_count, 3), dtype=np.int32)
    edge_pos_anchor = np.empty((4 * sample_count, 3), dtype=np.float32)
    edge_pos = np.empty((4 * sample_count, 3), dtype=np.float32)
    edge_indices = np.empty((2 * sample_count, 4), dtype=np.int32)

    identity_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for sample in range(sample_count):
        R = rotations[sample]
        t = translations[sample]
        q = quats[sample]

        body_q_prev[sample, :3] = body_rest
        body_q_prev[sample, 3:] = identity_quat
        body_q[sample, :3] = body_rest @ R.T + t
        body_q[sample, 3:] = q

        rigid_start = 2 * sample
        rigid_body_q_prev[rigid_start, :3] = rigid_a_rest
        rigid_body_q_prev[rigid_start, 3:] = identity_quat
        rigid_body_q_prev[rigid_start + 1, :3] = rigid_b_rest
        rigid_body_q_prev[rigid_start + 1, 3:] = identity_quat
        rigid_body_q[rigid_start, :3] = rigid_a_rest @ R.T + t
        rigid_body_q[rigid_start, 3:] = q
        rigid_body_q[rigid_start + 1, :3] = rigid_b_rest @ R.T + t
        rigid_body_q[rigid_start + 1, 3:] = q

        particle_q_prev[sample] = particle_rest
        particle_q[sample] = particle_rest @ R.T + t
        contact_normal[sample] = normal_rest @ R.T

        soft_start = 4 * sample
        soft_pos_anchor[soft_start : soft_start + 4] = soft_rest
        soft_pos[soft_start : soft_start + 4] = soft_rest @ R.T + t
        tri_indices[sample] = [soft_start, soft_start + 1, soft_start + 2]

        edge_pos_anchor[soft_start : soft_start + 4] = edge_rest
        edge_pos[soft_start : soft_start + 4] = edge_rest @ R.T + t
        edge_indices[2 * sample] = [-1, -1, soft_start, soft_start + 1]
        edge_indices[2 * sample + 1] = [-1, -1, soft_start + 2, soft_start + 3]

    return {
        "body_q_prev": body_q_prev,
        "body_q": body_q,
        "rigid_body_q_prev": rigid_body_q_prev,
        "rigid_body_q": rigid_body_q,
        "particle_q_prev": particle_q_prev,
        "particle_q": particle_q,
        "contact_normal": contact_normal,
        "soft_pos_anchor": soft_pos_anchor,
        "soft_pos": soft_pos,
        "tri_indices": tri_indices,
        "edge_pos_anchor": edge_pos_anchor,
        "edge_pos": edge_pos,
        "edge_indices": edge_indices,
    }


def _elastic_damping_rigid_motion_data(sample_count=100, seed=17):
    rest = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.1, 0.0],
            [0.2, 1.1, 0.1],
            [0.1, 0.2, 1.3],
        ],
        dtype=np.float32,
    )

    rotations = _random_rotation_matrices(sample_count, seed)
    rng = np.random.default_rng(seed + 1)
    translations = rng.uniform(-1.0, 1.0, size=(sample_count, 3)).astype(np.float32)

    pos_anchor = np.tile(rest, (sample_count, 1))
    pos = np.empty_like(pos_anchor)
    for sample in range(sample_count):
        start = 4 * sample
        pos[start : start + 4] = rest @ rotations[sample].T + translations[sample]

    particle_ids = np.arange(sample_count, dtype=np.int32)[:, None] * 4
    spring_indices = np.column_stack((particle_ids[:, 0], particle_ids[:, 0] + 1)).astype(np.int32).reshape(-1)
    tri_indices = np.column_stack((particle_ids[:, 0], particle_ids[:, 0] + 1, particle_ids[:, 0] + 2)).astype(np.int32)
    tet_indices = np.column_stack(
        (particle_ids[:, 0], particle_ids[:, 0] + 1, particle_ids[:, 0] + 2, particle_ids[:, 0] + 3)
    ).astype(np.int32)
    edge_indices = np.column_stack(
        (particle_ids[:, 0], particle_ids[:, 0] + 1, particle_ids[:, 0] + 2, particle_ids[:, 0] + 3)
    ).astype(np.int32)

    qp = rest[1] - rest[0]
    rp = rest[2] - rest[0]
    tri_normal = np.cross(qp, rp)
    tri_normal /= np.linalg.norm(tri_normal)
    e1 = qp / np.linalg.norm(qp)
    e2 = np.cross(tri_normal, e1)
    e2 /= np.linalg.norm(e2)
    tri_D = np.array((e1, e2), dtype=np.float32) @ np.array((qp, rp), dtype=np.float32).T
    tri_pose = np.linalg.inv(tri_D).astype(np.float32)
    tri_area = np.float32(np.linalg.det(tri_D) * 0.5)

    tet_Dm = np.array((rest[1] - rest[0], rest[2] - rest[0], rest[3] - rest[0]), dtype=np.float32).T
    tet_pose = np.linalg.inv(tet_Dm).astype(np.float32)

    x1, x2, x3, x4 = rest[0], rest[1], rest[2], rest[3]
    n1 = np.cross(x3 - x1, x4 - x1)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(x4 - x2, x3 - x2)
    n2 /= np.linalg.norm(n2)
    edge_dir = x4 - x3
    edge_dir /= np.linalg.norm(edge_dir)
    edge_rest_angle = np.float32(math.atan2(np.dot(np.cross(n1, n2), edge_dir), np.dot(n1, n2)))
    edge_rest_length = np.float32(np.linalg.norm(x4 - x3))

    return {
        "pos": pos,
        "pos_anchor": pos_anchor,
        "spring_indices": spring_indices,
        "spring_rest_length": np.full(sample_count, np.linalg.norm(rest[1] - rest[0]), dtype=np.float32),
        "spring_stiffness": np.zeros(sample_count, dtype=np.float32),
        "spring_damping": np.full(sample_count, 20.0, dtype=np.float32),
        "tri_indices": tri_indices,
        "tri_poses": np.tile(tri_pose, (sample_count, 1, 1)),
        "tri_areas": np.full(sample_count, tri_area, dtype=np.float32),
        "edge_indices": edge_indices,
        "edge_rest_angle": np.full(sample_count, edge_rest_angle, dtype=np.float32),
        "edge_rest_length": np.full(sample_count, edge_rest_length, dtype=np.float32),
        "tet_indices": tet_indices,
        "tet_poses": np.tile(tet_pose, (sample_count, 1, 1)),
    }


@wp.kernel
def _eval_self_contact_norm_kernel(
    distances: wp.array[float],
    collision_radius: float,
    k: float,
    dEdD_out: wp.array[float],
    d2E_out: wp.array[float],
):
    i = wp.tid()
    dEdD, d2E = evaluate_self_contact_force_norm(distances[i], collision_radius, k)
    dEdD_out[i] = dEdD
    d2E_out[i] = d2E


@wp.kernel
def _eval_rigid_soft_contact_norm_kernel(
    distances: wp.array[float],
    collision_radius: float,
    k: float,
    use_log_barrier: bool,
    dEdD_out: wp.array[float],
    d2E_out: wp.array[float],
):
    """Evaluate the rigid-soft normal contact law and its first two distance derivatives for a batch of distances."""
    i = wp.tid()
    dEdD, d2E = _evaluate_rigid_soft_contact_force_norm(distances[i], collision_radius, k, use_log_barrier)
    dEdD_out[i] = dEdD
    d2E_out[i] = d2E


@wp.kernel
def _eval_compliant_alm_coefficients_kernel(
    material_k: wp.array[float],
    rho: wp.array[float],
    result: wp.array[wp.vec4],
):
    i = wp.tid()
    s, k_eff, a = _compliant_alm_coefficients(material_k[i], rho[i])
    lambda_next = _alm_relaxed_ascent(2.0, 0.25, material_k[i], rho[i])
    result[i] = wp.vec4(s, k_eff, a, lambda_next)


@wp.kernel
def _eval_anchor_hinge_angle_kernel(cases: wp.array2d[float], result: wp.array[float]):
    i = wp.tid()
    result[i] = _anchor_hinge_angle(cases[i, 0], cases[i, 1], cases[i, 2], cases[i, 3], cases[i, 4])


@wp.kernel
def _eval_joint_angular_rho_seed_kernel(
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    inv_dt_sq: float,
    rho_out: wp.array[float],
):
    rho_out[0] = _joint_angular_rho_seed(0, 1, body_inv_mass, body_inv_inertia, inv_dt_sq)


@wp.kernel
def _eval_contact_pair_conditioning_kernel(
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inv_mass: wp.array[float],
    body_inv_inertia: wp.array[wp.mat33],
    rho_out: wp.array[wp.vec4],
    metric_out: wp.array[wp.mat33],
):
    normal = wp.vec3(0.0, 0.0, 1.0)
    anchor = wp.vec3(1.0, 0.0, 0.0)
    tangent_rho = _contact_tangent_conditioning_scale(
        0, 1, anchor, anchor, normal, shape_body, body_q, body_com, body_inv_mass, body_inv_inertia, 1.0
    )
    torsional_rho, rolling_rho = _contact_angular_conditioning_scales(
        0, 1, normal, body_q, body_inv_mass, body_inv_inertia, 1.0
    )
    rho_out[0] = wp.vec4(tangent_rho[0, 0], tangent_rho[0, 1], torsional_rho, rolling_rho[0, 1])
    _, tangent_metric = _project_friction_disk_metric(wp.vec3(0.0), normal, tangent_rho, 1.0)
    _, rolling_metric = _project_friction_disk_metric(wp.vec3(0.0), normal, rolling_rho, 1.0)
    metric_out[0] = tangent_metric
    metric_out[1] = rolling_metric


@wp.kernel
def _eval_local_angular_compliance_kernel(
    h_ll: wp.array[wp.mat33],
    h_aa: wp.array[wp.mat33],
    h_al: wp.array[wp.mat33],
    compliance: wp.array[wp.mat33],
    rho: wp.array[wp.vec2],
):
    i = wp.tid()
    angular_compliance = _angular_compliance_from_hessian(h_ll[i], h_aa[i], h_al[i])
    torsional_rho, rolling_rho = _contact_angular_conditioning_scales_from_mobility(
        angular_compliance, wp.vec3(0.0, 0.0, 1.0), 1.0
    )
    compliance[i] = angular_compliance
    rho[i] = wp.vec2(torsional_rho, rolling_rho[0, 1])


@wp.kernel
def _eval_friction_disk_projection_kernel(
    trial: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    rho: wp.array[wp.mat22],
    limit: wp.array[float],
    projected: wp.array[wp.vec3],
    solve_metric: wp.array[wp.mat33],
    force_only: wp.array[wp.vec3],
):
    i = wp.tid()
    metric = _pack_tangent_metric(rho[i])
    projected_i, solve_metric_i = _project_friction_disk_metric(trial[i], normal[i], metric, limit[i])
    projected[i] = projected_i
    solve_metric[i] = solve_metric_i
    force_only[i] = _project_friction_update_force_only(trial[i], wp.vec3(0.0), normal[i], metric, limit[i])


@wp.kernel
def _eval_compliant_sliding_contact_metric_kernel(
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    force_out: wp.array[wp.vec3],
    hessian_out: wp.array[wp.mat33],
):
    i = wp.tid()
    # First row slides against a fixed support. Rows 1 and 2 repeat a small slip
    # at x = 1 m with a stationary and a co-moving belt, respectively.
    dt = 0.01
    surface_velocity = wp.vec3(0.0)
    if i == 2:
        surface_velocity = (wp.transform_get_translation(body_q_prev[2]) - wp.transform_get_translation(body_q[2])) / dt
    (
        force_a,
        _torque_a,
        hessian_a,
        _hal_a,
        _haa_a,
        _force_b,
        _torque_b,
        _hessian_b,
        _hal_b,
        _haa_b,
    ) = evaluate_rigid_contact_normal_sliding(
        0 if i == 0 else 1,
        -1 if i == 0 else 2,
        body_q,
        body_q_prev,
        body_com,
        wp.vec3(0.0),
        wp.vec3(0.0),
        surface_velocity,
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0, 0.0, 1.0),
        0.01,
        100.0,
        1000.0,
        wp.mat22(100.0, 100.0, 1.0, 0.0),
        0.0,
        wp.vec3(0.0),
        0.5,
        dt,
        wp.vec3(0.0),
    )
    force_out[i] = force_a
    hessian_out[i] = hessian_a


@wp.kernel
def _eval_angular_contact_friction_kernel(
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    normal: wp.array[wp.vec3],
    mu_torsional: wp.array[float],
    mu_rolling: wp.array[float],
    contact_lambda_angular: wp.array[wp.vec3],
    conditioning_rho: float,
    torque_out: wp.array[wp.vec3],
    hessian_out: wp.array[wp.mat33],
):
    """Evaluate angular contact torque and its rotational metric."""
    torque, hessian = evaluate_rigid_contact_angular_friction(
        -1,
        0,
        body_q,
        body_q_prev,
        normal[0],
        100.0,
        mu_torsional[0],
        mu_rolling[0],
        conditioning_rho,
        wp.mat22(conditioning_rho, conditioning_rho, 1.0, 0.0),
        contact_lambda_angular[0],
    )
    torque_out[0] = torque
    hessian_out[0] = hessian


@wp.kernel
def _eval_directional_joint_projection_kernel(
    linear_force_out: wp.array[wp.vec3],
    angular_torque_out: wp.array[wp.vec3],
):
    a = wp.vec3(1.0, 0.0, 0.0)
    P = wp.identity(3, float) - wp.outer(a, a)
    q_id = wp.quat_identity()
    X_wp = wp.transform(wp.vec3(0.0), q_id)
    X_wc = wp.transform(wp.vec3(4.0, 2.0, 3.0), q_id)
    force, _torque, _Hll, _Hal, _Haa = evaluate_linear_constraint_force_hessian(
        X_wp,
        X_wc,
        X_wp,
        X_wc,
        wp.transform_identity(),
        wp.transform_identity(),
        wp.vec3(0.0),
        wp.vec3(0.0),
        True,
        2.0,
        2.0,
        P,
        wp.vec3(5.0, 7.0, 11.0),
        wp.vec3(0.0),
        0.0,
        0.0,
        0.01,
    )
    linear_force_out[0] = force

    q_free = wp.quat_from_axis_angle(a, 0.5)
    kappa, J_world = compute_kappa_and_jacobian(q_id, q_free, q_id, q_id)
    torque, _Haa_ang = evaluate_angular_constraint_force_hessian(
        q_id,
        q_free,
        kappa,
        J_world,
        q_id,
        q_id,
        True,
        2.0,
        2.0,
        P,
        wp.vec3(5.0, 7.0, 11.0),
        wp.vec3(0.0),
        0.0,
        0.0,
        0.01,
    )
    angular_torque_out[0] = torque


@wp.kernel
def _prepare_particle_contact_gather_replay(
    raw_count: wp.array[int],
    contact_count: wp.array[int],
    particle_contact_head: wp.array[int],
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    i = wp.tid()
    if i == 0:
        contact_count[0] = raw_count[0]
    if i < particle_contact_head.shape[0]:
        particle_contact_head[i] = -1
        particle_forces[i] = wp.vec3(0.0)
        particle_hessians[i] = wp.mat33(0.0)


@wp.kernel
def accumulate_particle_body_contact_force_and_hessian(
    # inputs
    dt: float,
    current_color: int,
    pos_anchor: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    particle_colors: wp.array[int],
    # body-particle contact
    friction_epsilon: float,
    particle_radius: wp.array[float],
    body_particle_contact_indices: wp.array[wp.vec3i],
    body_particle_contact_count: wp.array[int],
    body_particle_contact_max: int,
    # per-contact material parameters shared with the rigid side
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
    # Barycentric weights on each record's soft particles; (1, 0, 0) for a particle contact.
    contact_barycentric: wp.array[wp.vec3],
    use_log_barrier: bool,
    # outputs: particle force and hessian
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    """Legacy capacity-scan scatter accumulation, kept as the reference oracle for the gather kernel."""
    t_id = wp.tid()

    # One unified soft-contact stream. body_particle_contact_count[0] is the total soft-contact count;
    # each record self-describes via its -1-padded corner ids: (p, -1, -1) is a particle contact,
    # (v0, v1, -1) an edge, (v0, v1, v2) a face. A contact energy E(x) at x = sum_i bary[i]*pos[c_i]
    # contributes bary[i]*force to corner i and bary[i]^2*hessian to its block. VBD solves one color
    # per launch, so only scatter to this record's corners of the active color.
    count = min(body_particle_contact_max, body_particle_contact_count[0])
    if t_id >= count:
        return

    corners = body_particle_contact_indices[t_id]
    # Per-contact material properties shared with the rigid side.
    contact_ke = body_particle_contact_material_ke[t_id]
    contact_kd = body_particle_contact_material_kd[t_id]
    contact_mu = body_particle_contact_material_mu[t_id]

    if corners[1] < 0:
        # Particle contact (p, -1, -1): single-vertex path, unchanged from the pre-unification code.
        particle_idx = corners[0]
        if particle_colors[particle_idx] == current_color:
            body_contact_force, body_contact_hessian = _eval_body_particle_contact(
                particle_idx,
                pos[particle_idx],
                pos_anchor[particle_idx],
                t_id,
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
                use_log_barrier,
            )
            wp.atomic_add(particle_forces, particle_idx, body_contact_force)
            wp.atomic_add(particle_hessians, particle_idx, body_contact_hessian)
    else:
        # Edge/face contact: barycentric point over the record's 2-3 soft particles.
        bary = contact_barycentric[t_id]
        ef_force, ef_hessian, _cp_world = _eval_soft_ef_contact(
            t_id,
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
            use_log_barrier,
        )
        for i in range(3):
            ci = corners[i]
            if ci >= 0:
                w = bary[i]
                if particle_colors[ci] == current_color:
                    wp.atomic_add(particle_forces, ci, w * ef_force)
                    wp.atomic_add(particle_hessians, ci, (w * w) * ef_hessian)


@wp.kernel
def _eval_body_particle_contact_damping_kernel(
    particle_radius: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[wp.int32],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    forces: wp.array[wp.vec3],
):
    i = wp.tid()
    ke = wp.where(i < 2, 400.0, 100.0)
    kd = wp.where((i & 1) == 0, 20.0, 0.0)
    force, _hessian = evaluate_body_particle_contact(
        0,
        wp.vec3(0.0, 0.0, 0.04),
        wp.vec3(0.0, 0.0, 0.05),
        0,
        ke,
        kd,
        0.0,
        0.01,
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
        0.1,
    )
    forces[i] = force


@wp.kernel
def _eval_vertex_triangle_uniform_motion_kernel(
    pos: wp.array[wp.vec3],
    pos_prev: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
):
    i = wp.tid()
    kd = wp.where(i == 1, 50.0, 0.0)
    (
        _has_contact,
        _force_0,
        _force_1,
        _force_2,
        force_3,
        _hessian_0,
        _hessian_1,
        _hessian_2,
        hessian_3,
    ) = evaluate_vertex_triangle_collision_force_hessian_4_vertices(
        3,
        0,
        pos,
        pos_prev,
        tri_indices,
        0.1,
        100.0,
        kd,
        0.0,
        0.01,
        0.1,
    )
    forces[i] = force_3
    hessians[i] = hessian_3


@wp.kernel
def _eval_contact_damping_kernel(
    soft_pos: wp.array[wp.vec3],
    soft_pos_prev: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    rigid_depth: float,
    damping_forces: wp.array[wp.vec3],
    damping_hessians: wp.array[wp.mat33],
):
    """Measure damping for vertex-triangle, body-particle and body-body contacts."""
    dt = 0.1
    normal = wp.vec3(0.0, 0.0, 1.0)

    # Soft-soft: vertex 3 stays within the contact radius of triangle (0, 1, 2).
    (
        _has_contact_damped,
        _soft_force_0_damped,
        _soft_force_1_damped,
        _soft_force_2_damped,
        soft_force_damped,
        _soft_hessian_0_damped,
        _soft_hessian_1_damped,
        _soft_hessian_2_damped,
        soft_hessian_damped,
    ) = evaluate_vertex_triangle_collision_force_hessian_4_vertices(
        3, 0, soft_pos, soft_pos_prev, tri_indices, 0.1, 100.0, 50.0, 0.0, 0.01, dt
    )
    (
        _has_contact_undamped,
        _soft_force_0_undamped,
        _soft_force_1_undamped,
        _soft_force_2_undamped,
        soft_force_undamped,
        _soft_hessian_0_undamped,
        _soft_hessian_1_undamped,
        _soft_hessian_2_undamped,
        soft_hessian_undamped,
    ) = evaluate_vertex_triangle_collision_force_hessian_4_vertices(
        3, 0, soft_pos, soft_pos_prev, tri_indices, 0.1, 100.0, 0.0, 0.0, 0.01, dt
    )
    damping_forces[0] = soft_force_damped - soft_force_undamped
    damping_hessians[0] = soft_hessian_damped - soft_hessian_undamped

    # Rigid-soft: use the same relative motion as the body-body row.
    relative_translation = wp.transform_get_translation(body_q[0]) - wp.transform_get_translation(body_q_prev[0])
    body_particle_force_damped, body_particle_hessian_damped = _compute_body_particle_contact_force(
        0.0, rigid_depth, normal, relative_translation, 100.0, 20.0, 0.0, 0.01, dt, False
    )
    body_particle_force_undamped, body_particle_hessian_undamped = _compute_body_particle_contact_force(
        0.0, rigid_depth, normal, relative_translation, 100.0, 0.0, 0.0, 0.01, dt, False
    )
    damping_forces[1] = body_particle_force_damped - body_particle_force_undamped
    damping_hessians[1] = body_particle_hessian_damped - body_particle_hessian_undamped

    # Rigid-rigid: body 0 is in contact with a static shape (body index -1).
    # Seed the elastic force at the initial compression, never in free flight.
    elastic_seed = normal * (100.0 * wp.max(rigid_depth + wp.dot(normal, relative_translation), 0.0))
    (
        _force_a_damped,
        _torque_a_damped,
        _h_ll_a_damped,
        _h_al_a_damped,
        _h_aa_a_damped,
        force_b_damped,
        _torque_b_damped,
        h_ll_b_damped,
        _h_al_b_damped,
        _h_aa_b_damped,
    ) = evaluate_rigid_contact_normal_sliding(
        -1,
        0,
        body_q,
        body_q_prev,
        body_com,
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        normal,
        rigid_depth,
        100.0,
        100.0,
        wp.mat22(100.0, 100.0, 1.0, 0.0),
        20.0,
        elastic_seed,
        0.0,
        dt,
        wp.vec3(0.0),
    )
    (
        _force_a_undamped,
        _torque_a_undamped,
        _h_ll_a_undamped,
        _h_al_a_undamped,
        _h_aa_a_undamped,
        force_b_undamped,
        _torque_b_undamped,
        h_ll_b_undamped,
        _h_al_b_undamped,
        _h_aa_b_undamped,
    ) = evaluate_rigid_contact_normal_sliding(
        -1,
        0,
        body_q,
        body_q_prev,
        body_com,
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        normal,
        rigid_depth,
        100.0,
        100.0,
        wp.mat22(100.0, 100.0, 1.0, 0.0),
        0.0,
        elastic_seed,
        0.0,
        dt,
        wp.vec3(0.0),
    )
    damping_forces[2] = force_b_damped - force_b_undamped
    damping_hessians[2] = h_ll_b_damped - h_ll_b_undamped


@wp.kernel
def _eval_damped_normal_row_scale_kernel(
    sweeps: int,
    previous_q: wp.array[wp.transform],
    out_large_rho: wp.array[wp.vec3],
    out_stiff: wp.array[wp.vec2],
    out_branch: wp.array[wp.vec2],
    out_geometry: wp.array[wp.vec3],
):
    # Large rho: rho * increment would overflow float32 if formed directly.
    f_big, e_big, m_big = _contact_damped_normal_response(1.0e8, 0.0, 1.0e5, 1.0e3, 1.0e32, 10.0, 0.01, 1.0e8)
    out_large_rho[0] = wp.vec3(f_big, e_big, m_big)

    # Stiff-to-rho ratio ((ke + kd/dt) / rho > 2^24) with an overshot warm multiplier during unloading.
    lam = float(1.0e5)
    force = float(0.0)
    for _step in range(sweeps):
        force, lam, _metric = _contact_damped_normal_response(0.0, 1.0e-4, 2.0e8, 1.0e4, 10.0, lam, 0.01, -1.0e-4)
    out_stiff[0] = wp.vec2(force, lam)

    # An opening contact with a warm multiplier above its spring force: the loading branch ends at an opening
    # increment of 2.5e-4 m, where the elastic force is 100 N. Evaluate 1e-5 m before and after.
    _f0, e_loading, _m0 = _contact_damped_normal_response(7.6e-4, 1.0e-3, 1.0e5, 1.0e3, 4.0e5, 150.0, 0.01, -2.4e-4)
    _f1, e_elastic, _m1 = _contact_damped_normal_response(7.4e-4, 1.0e-3, 1.0e5, 1.0e3, 4.0e5, 150.0, 0.01, -2.6e-4)
    out_branch[0] = wp.vec2(e_loading, e_elastic)

    # Exercise the actual geometric normal row. The first case combines a common translation
    # with a small exact compression; the other two hold previous geometry and bias fixed.
    for sample in range(3):
        body_a = 0
        point_a = wp.vec3(0.0, 0.0, -1.0)
        point_b = wp.vec3(0.0, 0.0, -0.99902355670928955078125)
        margin = 0.001953125
        bias = 0.0
        rho = 1.0e5
        retained = 100.0
        if sample > 0:
            body_a = 2
            compression = 0.000030517578125 if sample == 1 else 1.0
            point_a = wp.vec3(0.0)
            point_b = wp.vec3(0.0, 0.0, 0.25 - compression)
            margin = 0.25
            bias = 0.000000007450580596923828125
            rho = 1.0
            retained = 1.0
        normal = wp.vec3(0.0, 0.0, 1.0)
        raw = margin - wp.dot(normal, point_b - point_a)
        penetration = raw - bias
        _active, force, metric = _evaluate_contact_normal_row(
            _contact_start_compression(
                wp.transform_point(previous_q[body_a], wp.vec3(0.0)),
                wp.transform_point(previous_q[body_a + 1], wp.vec3(0.0)),
                normal,
                margin,
            ),
            bias,
            penetration,
            raw,
            rho,
            1.0e5,
            1.0e4,
            retained,
            1.0 / 60.0,
        )
        out_geometry[sample] = wp.vec3(force, metric, penetration)

    # The spring is still open, but the damper has compressed by 0.25 m.
    force, elastic, metric = _contact_damped_normal_response(-0.25, -0.5, 8.0, 2.0, 4.0, 0.0, 0.25, 0.25)
    out_geometry[3] = wp.vec3(force, elastic, metric)

    # A refreshed contact can have a large spring bias and a small geometric stroke.
    # Both biased depths round to the same float32 value.
    depth = 1.5e-9
    bias = 0.04
    _active, force, metric = _evaluate_contact_normal_row(
        0.0, bias, depth - bias, depth, 1.0e5, 1.0e5, 20.0, 0.0, 0.002, True
    )
    out_geometry[4] = wp.vec3(force, metric, depth)

    # Even with a loaded spring, subtracting the same half-ULP bias from
    # adjacent depths rounds them to one value. Retain the closing slope.
    ulp = 9.313225746154785e-10  # 2**-30 at a depth of 2**-7 m
    start = 0.0078125 + 2.0 * ulp
    depth = 0.0078125 + 3.0 * ulp
    bias = 0.5 * ulp
    _active, force, metric = _evaluate_contact_normal_row(
        start, bias, depth - bias, depth, 1.0e4, 1.0, 20.0, start - bias, 0.002, True
    )
    out_geometry[5] = wp.vec3(force, metric, depth - start)


@wp.kernel
def _eval_spring_damping_kernel(
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    force: wp.array[wp.vec3],
    hessian: wp.array[wp.mat33],
):
    spring_force, spring_hessian = evaluate_spring_force_and_hessian(
        0,
        0,
        0.1,
        pos,
        pos_anchor,
        spring_indices,
        spring_rest_length,
        spring_stiffness,
        spring_damping,
    )
    force[0] = spring_force
    hessian[0] = spring_hessian


@wp.kernel
def _eval_bending_degenerate_anchor_kernel(
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angle: wp.array[float],
    edge_rest_length: wp.array[float],
    force_norms: wp.array[float],
):
    v_order = wp.tid()
    force, hessian = evaluate_dihedral_angle_based_bending_force_hessian(
        0,
        v_order,
        pos,
        pos_anchor,
        edge_indices,
        edge_rest_angle,
        edge_rest_length,
        0.0,
        20.0,
        0.1,
    )
    force_norms[v_order] = wp.length(force) + wp.length(hessian[0]) + wp.length(hessian[1]) + wp.length(hessian[2])


@wp.kernel
def _eval_membrane_force_hessian_kernel(
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[int],
    tri_poses: wp.array[wp.mat22],
    tri_areas: wp.array[float],
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
):
    """Evaluate every corner of the membrane regression triangles."""
    face, corner = wp.tid()
    force, hessian = evaluate_neo_hookean_membrane_force_hessian(
        face, corner, pos, pos, tri_indices, tri_poses[face], tri_areas[face], 1.0e4, 1.0e4, 0.0, 1.0 / 600.0
    )
    forces[3 * face + corner] = force
    hessians[3 * face + corner] = hessian


@wp.kernel
def _eval_elastic_damping_rigid_motion_kernel(
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    spring_indices: wp.array[int],
    spring_rest_length: wp.array[float],
    spring_stiffness: wp.array[float],
    spring_damping: wp.array[float],
    tri_indices: wp.array2d[wp.int32],
    tri_poses: wp.array[wp.mat22],
    tri_areas: wp.array[float],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angle: wp.array[float],
    edge_rest_length: wp.array[float],
    tet_indices: wp.array2d[wp.int32],
    tet_poses: wp.array[wp.mat33],
    force_norms: wp.array2d[float],
):
    sample = wp.tid()
    dt = 0.1
    damping = 20.0

    _v0, _v1, spring_force_0, spring_force_1, _spring_hessian = evaluate_spring_force_and_hessian_both_vertices(
        sample,
        dt,
        pos,
        pos_anchor,
        spring_indices,
        spring_rest_length,
        spring_stiffness,
        spring_damping,
    )
    force_norms[sample, 0] = wp.max(wp.length(spring_force_0), wp.length(spring_force_1))

    tri_max = float(0.0)
    for v_order in range(3):
        tri_force, _tri_hessian = evaluate_neo_hookean_membrane_force_hessian(
            sample,
            v_order,
            pos,
            pos_anchor,
            tri_indices,
            tri_poses[sample],
            tri_areas[sample],
            0.0,
            1.0,
            damping,
            dt,
        )
        tri_max = wp.max(tri_max, wp.length(tri_force))
    force_norms[sample, 1] = tri_max

    bend_max = float(0.0)
    for v_order in range(4):
        bend_force, _bend_hessian = evaluate_dihedral_angle_based_bending_force_hessian(
            sample,
            v_order,
            pos,
            pos_anchor,
            edge_indices,
            edge_rest_angle,
            edge_rest_length,
            0.0,
            damping,
            dt,
        )
        bend_max = wp.max(bend_max, wp.length(bend_force))
    force_norms[sample, 2] = bend_max

    tet_max = float(0.0)
    for v_order in range(4):
        tet_force, _tet_hessian = evaluate_volumetric_neo_hookean_force_and_hessian(
            sample,
            v_order,
            pos_anchor,
            pos,
            tet_indices,
            tet_poses[sample],
            0.0,
            1.0,
            damping,
            dt,
        )
        tet_max = wp.max(tet_max, wp.length(tet_force))
    force_norms[sample, 3] = tet_max


@wp.kernel
def _eval_body_particle_contact_rigid_motion_kernel(
    particle_q: wp.array[wp.vec3],
    particle_q_prev: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    shape_material_mu: wp.array[float],
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[wp.int32],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    damping_delta_norms: wp.array[float],
):
    sample = wp.tid()
    dt = 0.1

    body_particle_force_damped, _body_particle_hessian_damped = evaluate_body_particle_contact(
        sample,
        particle_q[sample],
        particle_q_prev[sample],
        sample,
        100.0,
        20.0,
        0.0,
        0.01,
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
    body_particle_force_undamped, _body_particle_hessian_undamped = evaluate_body_particle_contact(
        sample,
        particle_q[sample],
        particle_q_prev[sample],
        sample,
        100.0,
        0.0,
        0.0,
        0.01,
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
    damping_delta_norms[sample] = wp.length(body_particle_force_damped - body_particle_force_undamped)


@wp.kernel
def _eval_rigid_contact_rigid_motion_kernel(
    contact_normal: wp.array[wp.vec3],
    rigid_body_q: wp.array[wp.transform],
    rigid_body_q_prev: wp.array[wp.transform],
    rigid_body_com: wp.array[wp.vec3],
    damping_delta_norms: wp.array[float],
):
    sample = wp.tid()
    dt = 0.1
    rigid_body_a = 2 * sample
    rigid_body_b = rigid_body_a + 1
    (
        force_a_damped,
        torque_a_damped,
        _h_ll_a_damped,
        _h_al_a_damped,
        _h_aa_a_damped,
        force_b_damped,
        torque_b_damped,
        _h_ll_b_damped,
        _h_al_b_damped,
        _h_aa_b_damped,
    ) = evaluate_rigid_contact_normal_sliding(
        rigid_body_a,
        rigid_body_b,
        rigid_body_q,
        rigid_body_q_prev,
        rigid_body_com,
        wp.vec3(0.2, -0.1, 0.05),
        wp.vec3(0.2, -0.1, 0.05),
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        contact_normal[sample],
        0.06,
        100.0,
        100.0,
        wp.mat22(100.0, 100.0, 1.0, 0.0),
        20.0,
        wp.vec3(0.0),
        0.0,
        dt,
        wp.vec3(0.0),
    )
    (
        force_a_undamped,
        torque_a_undamped,
        _h_ll_a_undamped,
        _h_al_a_undamped,
        _h_aa_a_undamped,
        force_b_undamped,
        torque_b_undamped,
        _h_ll_b_undamped,
        _h_al_b_undamped,
        _h_aa_b_undamped,
    ) = evaluate_rigid_contact_normal_sliding(
        rigid_body_a,
        rigid_body_b,
        rigid_body_q,
        rigid_body_q_prev,
        rigid_body_com,
        wp.vec3(0.2, -0.1, 0.05),
        wp.vec3(0.2, -0.1, 0.05),
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
        contact_normal[sample],
        0.06,
        100.0,
        100.0,
        wp.mat22(100.0, 100.0, 1.0, 0.0),
        0.0,
        wp.vec3(0.0),
        0.0,
        dt,
        wp.vec3(0.0),
    )
    rigid_delta = wp.max(wp.length(force_a_damped - force_a_undamped), wp.length(force_b_damped - force_b_undamped))
    rigid_delta = wp.max(rigid_delta, wp.length(torque_a_damped - torque_a_undamped))
    rigid_delta = wp.max(rigid_delta, wp.length(torque_b_damped - torque_b_undamped))
    damping_delta_norms[sample] = rigid_delta


@wp.kernel
def _eval_vertex_triangle_contact_rigid_motion_kernel(
    soft_pos: wp.array[wp.vec3],
    soft_pos_anchor: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    damping_delta_norms: wp.array[float],
):
    sample = wp.tid()
    dt = 0.1
    vertex = 4 * sample + 3
    (
        _has_contact_damped,
        force_0_damped,
        force_1_damped,
        force_2_damped,
        force_3_damped,
        _hessian_0_damped,
        _hessian_1_damped,
        _hessian_2_damped,
        _hessian_3_damped,
    ) = evaluate_vertex_triangle_collision_force_hessian_4_vertices(
        vertex,
        sample,
        soft_pos,
        soft_pos_anchor,
        tri_indices,
        0.1,
        100.0,
        20.0,
        0.0,
        0.01,
        dt,
    )
    (
        _has_contact_undamped,
        force_0_undamped,
        force_1_undamped,
        force_2_undamped,
        force_3_undamped,
        _hessian_0_undamped,
        _hessian_1_undamped,
        _hessian_2_undamped,
        _hessian_3_undamped,
    ) = evaluate_vertex_triangle_collision_force_hessian_4_vertices(
        vertex,
        sample,
        soft_pos,
        soft_pos_anchor,
        tri_indices,
        0.1,
        100.0,
        0.0,
        0.0,
        0.01,
        dt,
    )
    soft_delta = wp.max(wp.length(force_0_damped - force_0_undamped), wp.length(force_1_damped - force_1_undamped))
    soft_delta = wp.max(soft_delta, wp.length(force_2_damped - force_2_undamped))
    soft_delta = wp.max(soft_delta, wp.length(force_3_damped - force_3_undamped))
    damping_delta_norms[sample] = soft_delta


@wp.kernel
def _eval_edge_edge_contact_rigid_motion_kernel(
    edge_pos: wp.array[wp.vec3],
    edge_pos_anchor: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    damping_delta_norms: wp.array[float],
):
    """Largest damping force on the two vertices of edge 1 under one rigid motion of an edge pair."""
    sample = wp.tid()
    dt = 0.1
    e1 = 2 * sample
    e2 = 2 * sample + 1
    (
        _has_contact_damped,
        force_0_damped,
        force_1_damped,
        _hessian_0_damped,
        _hessian_1_damped,
    ) = evaluate_edge_edge_contact_2_vertices(
        e1, e2, edge_pos, edge_pos_anchor, edge_indices, 0.1, 100.0, 20.0, 0.0, 0.01, dt, 1.0e-5
    )
    (
        _has_contact_undamped,
        force_0_undamped,
        force_1_undamped,
        _hessian_0_undamped,
        _hessian_1_undamped,
    ) = evaluate_edge_edge_contact_2_vertices(
        e1, e2, edge_pos, edge_pos_anchor, edge_indices, 0.1, 100.0, 0.0, 0.0, 0.01, dt, 1.0e-5
    )
    damping_delta_norms[sample] = wp.max(
        wp.length(force_0_damped - force_0_undamped), wp.length(force_1_damped - force_1_undamped)
    )


def test_self_contact_barrier_c2_at_tau(test, device):
    """Barrier must be C2-continuous at d = tau (= collision_radius / 2).

    The log-barrier region (d_min < d < tau) and the outer linear-penalty
    region (tau <= d < collision_radius) share the boundary d = tau.  For
    C2 continuity both the first derivative (force) and the second
    derivative (Hessian scalar) must agree there.

    Regression for GitHub issue #2154.
    """
    collision_radius = 0.02
    k = 1.0e3
    tau = collision_radius * 0.5
    eps = tau * 1e-5

    distances = wp.array([tau - eps, tau + eps], dtype=float, device=device)
    dEdD_out = wp.zeros(2, dtype=float, device=device)
    d2E_out = wp.zeros(2, dtype=float, device=device)

    wp.launch(
        _eval_self_contact_norm_kernel,
        dim=2,
        inputs=[distances, collision_radius, k, dEdD_out, d2E_out],
        device=device,
    )

    dEdD = dEdD_out.numpy()
    d2E = d2E_out.numpy()

    np.testing.assert_allclose(
        dEdD[0],
        dEdD[1],
        rtol=1e-3,
        err_msg="Self-contact barrier force is not C1-continuous at d = tau",
    )
    np.testing.assert_allclose(
        d2E[0],
        d2E[1],
        rtol=1e-3,
        err_msg="Self-contact barrier Hessian is not C2-continuous at d = tau",
    )


def test_self_contact_barrier_c2_at_d_min(test, device):
    """Barrier must be C2-continuous at d = d_min (= 1e-5).

    The quadratic-extension region (d <= d_min) and the log-barrier region
    (d_min < d < tau) share the boundary d = d_min.  The quadratic is a
    Taylor expansion of the log-barrier at d_min, so both the first and
    second derivatives must match.
    """
    collision_radius = 0.02
    k = 1.0e3
    d_min = 1.0e-5
    eps = d_min * 1e-5

    distances = wp.array([d_min - eps, d_min + eps], dtype=float, device=device)
    dEdD_out = wp.zeros(2, dtype=float, device=device)
    d2E_out = wp.zeros(2, dtype=float, device=device)

    wp.launch(
        _eval_self_contact_norm_kernel,
        dim=2,
        inputs=[distances, collision_radius, k, dEdD_out, d2E_out],
        device=device,
    )

    dEdD = dEdD_out.numpy()
    d2E = d2E_out.numpy()

    np.testing.assert_allclose(
        dEdD[0],
        dEdD[1],
        rtol=1e-3,
        err_msg="Self-contact barrier force is not C1-continuous at d = d_min",
    )
    np.testing.assert_allclose(
        d2E[0],
        d2E[1],
        rtol=1e-3,
        err_msg="Self-contact barrier Hessian is not C2-continuous at d = d_min",
    )


def test_contact_barrier_c2_at_tiny_radius(test, device):
    """Both log-barrier laws stay C2 when ``collision_radius < 2e-5``.

    ``d_min`` follows ``0.5 * tau`` for such radii, so the barrier interval
    ``(d_min, tau)`` never empties; force and Hessian must therefore be continuous
    across both branch boundaries, and the rigid-soft law must still match the
    particle law.  With a fixed ``d_min = 1e-5`` the interval is empty and the
    quadratic branch meets the extension branch with a jump at ``d = d_min``.
    """
    collision_radius = 1.5e-5
    k = 1.0e4
    tau = 0.5 * collision_radius
    d_min = min(1.0e-5, 0.5 * tau)
    legacy_d_min = 1.0e-5  # above tau at this radius: the unguarded law jumps here
    rel = 1.0e-3
    distances_np = np.array(
        [
            d_min * (1.0 - rel),
            d_min * (1.0 + rel),
            tau * (1.0 - rel),
            tau * (1.0 + rel),
            legacy_d_min * (1.0 - rel),
            legacy_d_min * (1.0 + rel),
        ],
        dtype=np.float32,
    )
    distances = wp.array(distances_np, dtype=float, device=device)
    particle_dEdD = wp.zeros(6, dtype=float, device=device)
    particle_d2E = wp.zeros(6, dtype=float, device=device)
    rigid_dEdD = wp.zeros(6, dtype=float, device=device)
    rigid_d2E = wp.zeros(6, dtype=float, device=device)
    wp.launch(
        _eval_self_contact_norm_kernel,
        dim=6,
        inputs=[distances, collision_radius, k, particle_dEdD, particle_d2E],
        device=device,
    )
    wp.launch(
        _eval_rigid_soft_contact_norm_kernel,
        dim=6,
        inputs=[distances, collision_radius, k, True, rigid_dEdD, rigid_d2E],
        device=device,
    )
    for name, dEdD, d2E in (
        ("particle", particle_dEdD.numpy(), particle_d2E.numpy()),
        ("rigid", rigid_dEdD.numpy(), rigid_d2E.numpy()),
    ):
        for lo, hi, where in ((0, 1, "d_min"), (2, 3, "tau"), (4, 5, "legacy d_min")):
            np.testing.assert_allclose(dEdD[lo], dEdD[hi], rtol=1.0e-2, err_msg=f"{name} force jumps at {where}")
            np.testing.assert_allclose(d2E[lo], d2E[hi], rtol=1.0e-2, err_msg=f"{name} Hessian jumps at {where}")
    np.testing.assert_allclose(rigid_dEdD.numpy(), particle_dEdD.numpy(), rtol=1.0e-6)
    np.testing.assert_allclose(rigid_d2E.numpy(), particle_d2E.numpy(), rtol=1.0e-6)


def test_rigid_soft_contact_log_barrier_matches_particle(test, device):
    """The optional rigid-soft law must match self-contact; disabled mode stays quadratic."""
    collision_radius = 0.02
    k = 1.0e3
    distances_np = np.array([0.75, 0.25, 0.0, -0.5], dtype=np.float32) * collision_radius
    distances = wp.array(distances_np, dtype=float, device=device)

    particle_dEdD = wp.zeros(len(distances_np), dtype=float, device=device)
    particle_d2E = wp.zeros(len(distances_np), dtype=float, device=device)
    rigid_dEdD = wp.zeros(len(distances_np), dtype=float, device=device)
    rigid_d2E = wp.zeros(len(distances_np), dtype=float, device=device)
    penalty_dEdD = wp.zeros(len(distances_np), dtype=float, device=device)
    penalty_d2E = wp.zeros(len(distances_np), dtype=float, device=device)

    wp.launch(
        _eval_self_contact_norm_kernel,
        dim=len(distances_np),
        inputs=[distances, collision_radius, k, particle_dEdD, particle_d2E],
        device=device,
    )
    wp.launch(
        _eval_rigid_soft_contact_norm_kernel,
        dim=len(distances_np),
        inputs=[distances, collision_radius, k, True, rigid_dEdD, rigid_d2E],
        device=device,
    )
    wp.launch(
        _eval_rigid_soft_contact_norm_kernel,
        dim=len(distances_np),
        inputs=[distances, collision_radius, k, False, penalty_dEdD, penalty_d2E],
        device=device,
    )

    np.testing.assert_allclose(rigid_dEdD.numpy(), particle_dEdD.numpy(), rtol=1.0e-6)
    np.testing.assert_allclose(rigid_d2E.numpy(), particle_d2E.numpy(), rtol=1.0e-6)
    np.testing.assert_allclose(penalty_dEdD.numpy(), -k * (collision_radius - distances_np), rtol=1.0e-6)
    np.testing.assert_allclose(penalty_d2E.numpy(), k, rtol=1.0e-6)
    test.assertGreater(-rigid_dEdD.numpy()[1], -penalty_dEdD.numpy()[1])


def _rigid_joint_angular_rho_seed_uses_mean_mobility(test, device):
    """Verify the isotropic angular seed averages inverse inertia, not forward inertia."""
    del test
    with wp.ScopedDevice(device):
        body_inv_mass = wp.array([1.0, 1.0], dtype=float, device=device)
        body_inv_inertia = wp.array(
            [np.diag([1.0, 4.0, 9.0]), np.diag([2.0, 3.0, 6.0])],
            dtype=wp.mat33,
            device=device,
        )
        rho = wp.empty(1, dtype=float, device=device)

        wp.launch(
            _eval_joint_angular_rho_seed_kernel,
            dim=1,
            inputs=[body_inv_mass, body_inv_inertia, 100.0],
            outputs=[rho],
            device=device,
        )

        # Mean angular mobility is (1+4+9+2+3+6)/3 = 25/3; rho = inv_dt^2 / mobility = 12.
        np.testing.assert_allclose(rho.numpy(), [12.0], rtol=1.0e-6, atol=1.0e-6)


def _angular_compliance_from_hessian_matches_dense_inverse(test, device):
    """Verify angular compliance matches dense coupled-block inverses."""
    del test
    h_ll = [np.identity(3) * 2.0]
    h_al = [np.diag([0.0, 1.0, 2.0])]
    h_aa = [np.diag([6.0, 5.0, 10.0])]
    full_hessians = [np.block([[h_ll[0], h_al[0].T], [h_al[0], h_aa[0]]])]

    rng = np.random.default_rng(1234)
    eigenvalues = np.geomspace(0.25, 16.0, 6)
    for _ in range(8):
        basis, _ = np.linalg.qr(rng.standard_normal((6, 6)))
        hessian = basis @ np.diag(eigenvalues) @ basis.T
        full_hessians.append(hessian)
        h_ll.append(hessian[:3, :3])
        h_al.append(hessian[3:, :3])
        h_aa.append(hessian[3:, 3:])

    expected = np.array([np.linalg.inv(hessian)[3:, 3:] for hessian in full_hessians])
    count = len(full_hessians)
    compliance = wp.empty(count, dtype=wp.mat33, device=device)
    rho = wp.empty(count, dtype=wp.vec2, device=device)
    wp.launch(
        _eval_local_angular_compliance_kernel,
        dim=count,
        inputs=[
            wp.array(h_ll, dtype=wp.mat33, device=device),
            wp.array(h_aa, dtype=wp.mat33, device=device),
            wp.array(h_al, dtype=wp.mat33, device=device),
        ],
        outputs=[compliance, rho],
        device=device,
    )

    np.testing.assert_allclose(compliance.numpy(), expected, rtol=2.0e-5, atol=2.0e-6)
    np.testing.assert_allclose(rho.numpy()[0], [8.0, 4.5], rtol=1.0e-5)


def _rigid_contact_conditioning_uses_world_pair_mobility(test, device):
    """Verify sliding and angular conditioning assemble both endpoint mobilities."""
    del test
    with wp.ScopedDevice(device):
        shape_body = wp.array([0, 1], dtype=wp.int32, device=device)
        quarter_turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * math.pi)
        body_q = wp.array(
            [wp.transform_identity(), wp.transform(wp.vec3(0.0), quarter_turn)],
            dtype=wp.transform,
            device=device,
        )
        body_com = wp.zeros(2, dtype=wp.vec3, device=device)
        body_inv_mass = wp.ones(2, dtype=float, device=device)
        body_inv_inertia = wp.array(
            [np.diag([1.0, 2.0, 9.0]), np.diag([1.0, 2.0, 9.0])],
            dtype=wp.mat33,
            device=device,
        )
        rho = wp.empty(1, dtype=wp.vec4, device=device)
        metric = wp.empty(2, dtype=wp.mat33, device=device)

        wp.launch(
            _eval_contact_pair_conditioning_kernel,
            dim=1,
            inputs=[shape_body, body_q, body_com, body_inv_mass, body_inv_inertia],
            outputs=[rho, metric],
            device=device,
        )

        # Tangent: diag(1, 10) + diag(10, 1) = 11I.
        # Angular: diag(1, 2, 9) + diag(2, 1, 9) = diag(3, 3, 18).
        np.testing.assert_allclose(rho.numpy()[0], [1.0 / 11.0, 1.0 / 11.0, 1.0 / 18.0, 1.0 / 3.0], rtol=1.0e-6)
        np.testing.assert_allclose(
            metric.numpy(),
            [
                np.diag([1.0 / 11.0, 1.0 / 11.0, 0.0]),
                np.diag([1.0 / 3.0, 1.0 / 3.0, 0.0]),
            ],
            rtol=1.0e-6,
            atol=1.0e-7,
        )

        body_q.assign([wp.transform_identity(), wp.transform_identity()])
        wp.launch(
            _eval_contact_pair_conditioning_kernel,
            dim=1,
            inputs=[shape_body, body_q, body_com, body_inv_mass, body_inv_inertia],
            outputs=[rho, metric],
            device=device,
        )
        # Tangent: diag(2, 20); retain both inverse-response eigenvalues.
        np.testing.assert_allclose(rho.numpy()[0], [0.5, 0.05, 1.0 / 18.0, 0.25], rtol=1.0e-6)
        np.testing.assert_allclose(
            metric.numpy(),
            [np.diag([0.5, 0.05, 0.0]), np.diag([0.5, 0.25, 0.0])],
            atol=1.0e-7,
        )

        # Very heavy bodies: rho must scale with mass instead of overflowing float32.
        body_inv_mass.fill_(1.0e-20)
        body_inv_inertia.assign(1.0e-20 * body_inv_inertia.numpy())
        wp.launch(
            _eval_contact_pair_conditioning_kernel,
            dim=1,
            inputs=[shape_body, body_q, body_com, body_inv_mass, body_inv_inertia],
            outputs=[rho, metric],
            device=device,
        )
        np.testing.assert_allclose(rho.numpy()[0], [0.5e20, 0.05e20, 1.0e20 / 18.0, 0.25e20], rtol=1.0e-6)

        # An oblique pair must preserve inverse-response directions, not just eigenvalues.
        angle = 0.37
        rotation = np.array(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        inverse_inertia = np.diag([1.0, 2.0, 9.0])
        point_mobility, angular_mobility = np.zeros((3, 3)), np.zeros((3, 3))
        for orientation in (np.eye(3), rotation):
            world_inertia = orientation @ inverse_inertia @ orientation.T
            x, y, z = orientation @ np.array([1.0, 0.0, 0.0])
            cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            point_mobility += np.eye(3) - cross @ world_inertia @ cross
            angular_mobility += world_inertia
        expected = np.zeros((2, 3, 3))
        expected[0, :2, :2] = np.linalg.inv(point_mobility[:2, :2])
        expected[1, :2, :2] = np.linalg.inv(angular_mobility[:2, :2])
        body_inv_mass.fill_(1.0)
        body_inv_inertia.assign([inverse_inertia, inverse_inertia])
        body_q.assign(
            [
                wp.transform_identity(),
                wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)),
            ]
        )
        wp.launch(
            _eval_contact_pair_conditioning_kernel,
            dim=1,
            inputs=[shape_body, body_q, body_com, body_inv_mass, body_inv_inertia],
            outputs=[rho, metric],
            device=device,
        )
        np.testing.assert_allclose(metric.numpy(), expected, rtol=2.0e-6, atol=1.0e-7)


def _friction_disk_projection_matches_metric_oracle(test, device):
    """Verify both friction projectors against the metric oracle and retain PSD solve metrics."""
    del test
    trials = np.array(
        [
            [0.2, -0.1, 0.4],
            [2.0, 1.0, 0.0],
            [1.5, -2.0, 0.2],
            [-3.0, 0.5, -0.1],
            [2.0, 0.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.800008, 0.600006, 0.0],
            [100.0, 2.0, 0.0],
        ]
    )
    metrics_2d = np.array(
        [
            [[3.0, 0.0], [0.0, 3.0]],
            [[3.0, 0.0], [0.0, 3.0]],
            [[8.0, 2.0], [2.0, 1.5]],
            [[0.4, -0.15], [-0.15, 6.0]],
            [[3.0, 0.0], [0.0, 1000.0]],
            [[1000.0, 0.0], [0.0, 3.0]],
            [[1.0002, 0.0001], [0.0001, 1.0]],
            [[100000.0, 0.0], [0.0, 1.0]],
        ]
    )
    limits = np.array([1.0, 1.0, 0.7, 1.2, 1.0, 1.0, 1.0, 1.0])
    # Changing force units must not overflow or underflow the projection's squared norms.
    force_scales = np.array([1.0, 1.0e-25, 1.0e25])
    trials = (force_scales[:, None, None] * trials[None, :, :]).reshape(-1, 3)
    metrics_2d = np.tile(metrics_2d, (len(force_scales), 1, 1))
    limits = (force_scales[:, None] * limits[None, :]).reshape(-1)
    # A decaying capacity also needs a bounded root when the trial stays nonzero.
    trials = np.vstack((trials, [2.0, 1.0, 0.0]))
    metrics_2d = np.concatenate((metrics_2d, [[[3.0, 0.0], [0.0, 1.0]]]))
    limits = np.append(limits, 1.0e-25)
    # Changing metric units must not overflow or underflow the metric's eigenvalue gap.
    trials = np.vstack((trials, [2.0, 1.0, 0.0], [2.0, 1.0, 0.0]))
    metrics_2d = np.concatenate((metrics_2d, [[[4.0e20, 0.0], [0.0, 1.0e20]], [[4.0e-25, 0.0], [0.0, 1.0e-25]]]))
    limits = np.append(limits, [1.0, 1.0])
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, 0.6], [0.0, -0.6, 0.8]])
    normals = np.tile(rotation[:, 2], (len(trials), 1)).astype(np.float32)

    projected = wp.empty(len(trials), dtype=wp.vec3, device=device)
    solve_metric = wp.empty(len(trials), dtype=wp.mat33, device=device)
    force_only = wp.empty(len(trials), dtype=wp.vec3, device=device)
    wp.launch(
        _eval_friction_disk_projection_kernel,
        dim=len(trials),
        inputs=[
            wp.array(trials @ rotation.T, dtype=wp.vec3, device=device),
            wp.array(normals, dtype=wp.vec3, device=device),
            wp.array(metrics_2d, dtype=wp.mat22, device=device),
            wp.array(limits, dtype=float, device=device),
        ],
        outputs=[projected, solve_metric, force_only],
        device=device,
    )

    expected = []
    expected_metrics = []
    for trial, metric, limit in zip(trials[:, :2], metrics_2d, limits, strict=True):
        if np.linalg.norm(trial) <= limit:
            expected.append(trial)
            expected_metrics.append(metric)
            continue
        # Bisect in unit metric scale; the projected force is unchanged and the solve metric scales back.
        unit = np.abs(metric).max()
        unit_metric = metric / unit
        lower, upper = 0.0, 1.0
        while np.linalg.norm(np.linalg.solve(np.eye(2) + upper * unit_metric, trial)) > limit:
            upper *= 2.0
        for _ in range(80):
            middle = 0.5 * (lower + upper)
            if np.linalg.norm(np.linalg.solve(np.eye(2) + middle * unit_metric, trial)) > limit:
                lower = middle
            else:
                upper = middle
        expected.append(np.linalg.solve(np.eye(2) + upper * unit_metric, trial))
        expected_metrics.append(unit * np.linalg.solve(np.eye(2) + upper * unit_metric, unit_metric))

    expected_world = np.column_stack((expected, np.zeros(len(trials)))) @ rotation.T
    # Normalize by capacity so tiny-force failures cannot hide under an absolute tolerance.
    for output in (projected, force_only):
        normalized_force = output.numpy().astype(np.float64) / limits[:, None]
        np.testing.assert_allclose(normalized_force, expected_world / limits[:, None], rtol=2.0e-5, atol=2.0e-6)
        np.testing.assert_array_less(np.linalg.norm(normalized_force, axis=1), 1.0 + 2.0e-6)
    expected_metric_world = np.zeros((len(trials), 3, 3))
    expected_metric_world[:, :2, :2] = expected_metrics
    expected_metric_world = rotation @ expected_metric_world @ rotation.T
    metric_scale = np.linalg.norm(expected_metric_world, axis=(1, 2))[:, None, None]
    normalized_metric = solve_metric.numpy().astype(np.float64) / metric_scale
    np.testing.assert_allclose(normalized_metric, expected_metric_world / metric_scale, rtol=2.0e-5, atol=2.0e-6)
    for metric in normalized_metric:
        np.testing.assert_allclose(metric, metric.T, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_array_less(-2.0e-6, np.linalg.eigvalsh(metric))


def _rigid_compliant_sliding_contact_has_solve_metric(test, device):
    """Verify saturated Coulomb ALM friction keeps projected force and a PSD slip metric."""
    del test
    with wp.ScopedDevice(device):
        # One float32 step below 1.0 is lost if the slip is subtracted from the other body's world position.
        slip = 2.0**-24
        origin = wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity())
        body_q_prev = wp.array([wp.transform_identity(), origin, origin], dtype=wp.transform, device=device)
        body_q = wp.array(
            [
                wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                origin,
                wp.transform(wp.vec3(1.0 - slip, 0.0, 0.0), wp.quat_identity()),
            ],
            dtype=wp.transform,
            device=device,
        )
        body_com = wp.zeros(3, dtype=wp.vec3, device=device)
        force = wp.empty(3, dtype=wp.vec3, device=device)
        hessian = wp.empty(3, dtype=wp.mat33, device=device)

        wp.launch(
            _eval_compliant_sliding_contact_metric_kernel,
            dim=3,
            inputs=[body_q, body_q_prev, body_com],
            outputs=[force, hessian],
            device=device,
        )

        forces = force.numpy()
        np.testing.assert_allclose(forces[1:, 0], [-100.0 * slip, 0.0], rtol=1.0e-6, atol=1.0e-12)
        force_np = forces[0]
        hessian_np = hessian.numpy()[0]
        np.testing.assert_allclose(abs(force_np[0]), 0.5 * abs(force_np[2]), rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(hessian_np, hessian_np.T, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_array_less(-1.0e-6, np.linalg.eigvalsh(hessian_np))
        np.testing.assert_array_less(0.0, hessian_np[0, 0])


def _assert_rigid_compliant_alm_coefficients(device):
    pairs = np.asarray(
        [(1.0e6, 9.0e6), (1.0e3, 1.0e5), (1.0e5, 1.0e3), (10.0, 10.0), (0.0, 1.0), (1.0, 0.0)],
        dtype=np.float32,
    )
    positive_count = 4

    with wp.ScopedDevice(device):
        material_k = wp.array(pairs[:, 0], dtype=float, device=device)
        rho = wp.array(pairs[:, 1], dtype=float, device=device)
        result = wp.empty(len(pairs), dtype=wp.vec4, device=device)
        wp.launch(
            _eval_compliant_alm_coefficients_kernel,
            dim=len(pairs),
            inputs=[material_k, rho],
            outputs=[result],
            device=device,
        )
        actual = result.numpy()

    material_k_ref = pairs[:positive_count, 0].astype(np.float64)
    rho_ref = pairs[:positive_count, 1].astype(np.float64)
    denominator = material_k_ref + rho_ref
    s_ref = material_k_ref / denominator
    a_ref = rho_ref / denominator
    expected = np.column_stack(
        (
            s_ref,
            material_k_ref * a_ref,
            a_ref,
            s_ref * (2.0 + rho_ref * 0.25),
        )
    )

    np.testing.assert_allclose(actual[:positive_count], expected, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_array_equal(actual[positive_count:], [[0.0, 0.0, 1.0, 0.0]] * 2)


def _angular_contact_friction_isolates_channels(test, device):
    """Verify angular-channel isolation, bounds, and ALM solve metrics."""
    # The saturated cases excite both channels; only the enabled channel may respond.
    cases = (
        (
            wp.normalize(wp.vec3(1.0, 0.0, 1.0)),
            0.1 * math.sqrt(2.0),
            0.02,
            0.0,
            wp.vec3(0.0),
            np.array([0.0, 0.0, -2.0]),
            np.diag([0.0, 0.0, 20.0]),
        ),
        (
            wp.normalize(wp.vec3(1.0, 0.0, 1.0)),
            0.1 * math.sqrt(2.0),
            0.0,
            0.03,
            wp.vec3(0.0),
            np.array([-3.0, 0.0, 0.0]),
            np.diag([30.0, 30.0, 0.0]),
        ),
        (
            wp.vec3(0.0, 0.0, 1.0),
            0.001,
            0.02,
            0.0,
            wp.vec3(0.0, 0.0, -0.5),
            np.array([0.0, 0.0, -0.6]),
            np.diag([0.0, 0.0, 100.0]),
        ),
        (
            wp.vec3(1.0, 0.0, 0.0),
            0.001,
            0.0,
            0.03,
            wp.vec3(-0.5, 0.0, 0.0),
            np.array([-0.6, 0.0, 0.0]),
            np.diag([100.0, 100.0, 0.0]),
        ),
    )
    with wp.ScopedDevice(device):
        for axis, angle, mu_torsional, mu_rolling, contact_lambda_angular, expected_torque, expected_hessian in cases:
            q_now = wp.quat_from_axis_angle(axis, angle)
            body_q = wp.array([wp.transform(wp.vec3(0.0), q_now)], dtype=wp.transform, device=device)
            body_q_prev = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
            normal = wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device)
            torque = wp.zeros(1, dtype=wp.vec3, device=device)
            hessian = wp.zeros(1, dtype=wp.mat33, device=device)

            command = wp.launch(
                _eval_angular_contact_friction_kernel,
                dim=1,
                inputs=[
                    body_q,
                    body_q_prev,
                    normal,
                    wp.array([mu_torsional], dtype=float, device=device),
                    wp.array([mu_rolling], dtype=float, device=device),
                    wp.array([contact_lambda_angular], dtype=wp.vec3, device=device),
                    100.0,
                ],
                outputs=[torque, hessian],
                device=device,
                record_cmd=True,
            )
            command.launch()
            np.testing.assert_allclose(torque.numpy()[0], expected_torque, rtol=1.0e-5, atol=1.0e-5)
            hessian_np = hessian.numpy()[0]
            np.testing.assert_allclose(hessian_np, hessian_np.T, rtol=1.0e-6, atol=1.0e-6)
            test.assertGreaterEqual(float(np.linalg.eigvalsh(hessian_np).min()), -1.0e-5)
            np.testing.assert_allclose(hessian_np, expected_hessian, rtol=1.0e-5, atol=1.0e-5)

            # No angular increment must preserve the reaction exactly, even away from identity.
            body_q.fill_(wp.transform(wp.vec3(0.0), wp.normalize(wp.quat(0.2, -0.3, 0.5, 0.7))))
            wp.copy(body_q_prev, body_q)
            command.launch()
            np.testing.assert_array_equal(torque.numpy()[0], np.asarray(contact_lambda_angular))

        # Large twist must not erase rolling history or leak through a disabled torsional channel.
        # Use a tilted encoded normal: coordinate-axis normals hide normal/tangent cancellation.
        normal_np = np.ones(3) / math.sqrt(3.0)
        q_now = wp.quat(*(math.sin(0.145) * normal_np), math.cos(0.145))
        body_q.fill_(wp.transform(wp.vec3(0.0), q_now))
        body_q_prev.fill_(wp.transform_identity())
        normal.assign([normal_np])
        rolling_history = 0.001 * np.array([-1.0, 0.0, 1.0]) / math.sqrt(2.0)
        rolling_limit = 0.002
        # At a response of 1e6, float32 rounding of the rotation times the response exceeds the limit,
        # so only the bounds hold there; the history is checked at 1e3.
        for response in (1.0e6, 1.0e3):
            wp.launch(
                _eval_angular_contact_friction_kernel,
                dim=1,
                inputs=[
                    body_q,
                    body_q_prev,
                    normal,
                    wp.zeros(1, dtype=float, device=device),
                    wp.array([rolling_limit / 100.0], dtype=float, device=device),
                    wp.array([rolling_history], dtype=wp.vec3, device=device),
                    response,
                ],
                outputs=[torque, hessian],
                device=device,
            )
            torque_np = torque.numpy()[0].astype(np.float64)
            normal_torque = float(np.dot(torque_np, normal_np))
            tangent_torque = torque_np - normal_np * normal_torque
            test.assertLess(abs(normal_torque), 1.0e-5 * rolling_limit)
            test.assertLessEqual(np.linalg.norm(torque_np), (1.0 + 1.0e-5) * rolling_limit)
            if response == 1.0e3:
                np.testing.assert_allclose(
                    tangent_torque, rolling_history, rtol=0.0, atol=0.05 * np.linalg.norm(rolling_history)
                )


def _rigid_contact_structural_support_conditions_tangent_rho(test, device):
    """Verify step setup floors tangent rho with the structural support S, whatever the normal rho."""
    # One dynamic body vs world. At the COM, D = inv_dt^2 / inv_mass = 100 and the tangent inertial A_t = D,
    # so rho_t = max(A_t, S) = S = 150. The joint block holds the body with 150 in every direction
    # (rho_n = D + 150 = 250), or leaves the contact normal free (rho_n = D = 100, below S).
    for joint_ll, expected_normal_rho in ((np.eye(3) * 150.0, 250.0), (np.diag([150.0, 150.0, 0.0]), 100.0)):
        with test.subTest(normal_rho=expected_normal_rho):
            _check_structural_tangent_floor(device, joint_ll, expected_normal_rho, [150.0, 150.0])

    # Against a free body, a cold row sees both endpoints in series. The joint
    # holds only x, so the two tangents see 250 || 100 and 100 || 100.
    for retention, expected in ((0.0, [250.0 * 100.0 / 350.0, 50.0]), (1.0, [50.0, 50.0])):
        with test.subTest(retention=retention):
            _check_structural_tangent_floor(
                device, np.diag([150.0, 0.0, 0.0]), 50.0, expected, free_partner=True, retention=retention
            )


def _check_structural_tangent_floor(
    device, joint_ll, expected_normal_rho, expected_tangent_rho, *, free_partner=False, retention=1.0
):
    with wp.ScopedDevice(device):
        normal_rho = wp.zeros(1, dtype=float, device=device)
        tangent_rho = wp.zeros(1, dtype=wp.mat22, device=device)

        wp.launch(
            step_body_body_contact_C0_lambda,
            dim=1,
            inputs=[
                wp.array([1], dtype=int, device=device),
                wp.array([0], dtype=int, device=device),
                wp.array([1], dtype=int, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=float, device=device),
                wp.zeros(1, dtype=float, device=device),
                wp.array([1 if free_partner else -1, 0], dtype=wp.int32, device=device),
                wp.zeros(2, dtype=wp.int32, device=device),
                wp.array([1.0, 1.0], dtype=float, device=device),
                wp.zeros(2, dtype=wp.mat33, device=device),
                wp.zeros(2, dtype=wp.vec3, device=device),
                wp.array([150.0, 0.0], dtype=float, device=device),
                wp.array([joint_ll, np.zeros((3, 3))], dtype=wp.mat33, device=device),
                wp.zeros(2, dtype=wp.mat33, device=device),
                wp.zeros(2, dtype=wp.mat33, device=device),
                0,
                wp.zeros(2, dtype=wp.int32, device=device),
                wp.zeros(2, dtype=wp.int32, device=device),
                int(newton.BodyFlags.PROXY),
                wp.array([wp.transform_identity()] * 2, dtype=wp.transform, device=device),
                retention,
                100.0,
                wp.array([1.0e9], dtype=float, device=device),
                0.0,
                MeshRecoveryData(),
                wp.zeros(1, dtype=int, device=device),
                wp.array([wp.transform_identity()] * 2, dtype=wp.transform, device=device),
                None,
                wp.array([wp.vec3(0.5, 0.0, 0.0)], dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=float, device=device),
                True,  # mid_step
                False,  # encode_warm_start
                None,
                None,
                None,
                None,
            ],
            outputs=[
                normal_rho,
                wp.zeros(1, dtype=wp.vec4, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=float, device=device),
                tangent_rho,
                wp.zeros(1, dtype=float, device=device),
                wp.zeros(1, dtype=wp.mat22, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=float, device=device),
                wp.zeros(1, dtype=wp.uint8, device=device),
                wp.zeros(1, dtype=wp.uint8, device=device),
            ],
            device=device,
        )

        np.testing.assert_allclose(normal_rho.numpy(), [expected_normal_rho], rtol=1.0e-6)
        np.testing.assert_allclose(tangent_rho.numpy()[0, 0], expected_tangent_rho, rtol=1.0e-6)


def _rigid_contact_conditioning_follows_joint_directions(test, device):
    """Verify contact normal conditioning counts a joint only along the directions and rotations it holds.

    A nonzero limit multiplier adds elastic support along its coordinate.
    """
    dt = 1.0 / 60.0
    mass = 1.0
    radius = 0.1
    joint_ke = 4.0e4
    angular_ke = 1.0e5
    drive_ke = 5.0e3
    drive_kd = 20.0
    stretch = 3.0e4
    shear = 2.0e3
    com_offset = 0.05
    mimic_multiplier = 2.0
    limit_ke = 2.0e4
    angular_inertial = 0.4 * mass * radius**2 / dt**2
    soft_twist = 1.0e-8
    hinge_deflection = math.pi / 6.0
    hinge_turn = math.pi / 2.0

    def normal_rho(
        case,
        radius=radius,
        mass=mass,
        com_offset=com_offset,
        joint_ke=joint_ke,
        angular_ke=angular_ke,
        contact_ke=1.0e4,
        skip_validation_inertia=False,
        limit=None,
        steps=1,
        release_after=None,
    ):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0.0, ke=contact_ke, kd=0.0, mu=0.0)
        builder.add_ground_plane(cfg=cfg)
        rotation = wp.quat_identity()
        angles = ()
        if case.startswith("d6_"):
            angles = (0.5 * math.pi, math.pi / 3.0, 0.0) if case == "d6_drive_offset" else (0.5 * math.pi, 0.0)
            rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), angles[0]) * wp.quat_from_axis_angle(
                wp.vec3(0.0, 1.0, 0.0), angles[1]
            )
        xform = wp.transform((0.0, 0.0, radius), rotation)
        inertia = wp.mat33(np.eye(3) * (0.4 * mass * radius**2))
        com = wp.vec3(com_offset if case.endswith("_offset") else 0.0, 0.0, 0.0)
        if angles:
            com = wp.quat_rotate_inv(rotation, com)
        if case.startswith("free"):
            body = builder.add_body(xform=xform, com=com, mass=mass, inertia=inertia, lock_inertia=True)
        else:
            body = builder.add_link(xform=xform, com=com, mass=mass, inertia=inertia, lock_inertia=True)
        builder.add_shape_sphere(body, radius=radius, cfg=cfg)
        if case in ("along", "across", "driven", "along_offset"):
            axis = (1.0, 0.0, 0.0) if case == "across" else (0.0, 0.0, 1.0)
            drive = {"target_ke": drive_ke, "target_kd": drive_kd} if case == "driven" else {}
            if limit is not None:
                drive = {"limit_lower": limit[0], "limit_upper": limit[1], "limit_ke": limit_ke, "limit_kd": 0.0}
            joint = builder.add_joint_prismatic(
                -1, body, parent_xform=xform, child_xform=wp.transform_identity(), axis=axis, **drive
            )
            builder.add_articulation([joint])
        elif case in ("mimic_follower", "mimic_reference"):
            # Two sliders along the contact normal, tied by a mimic coupling; the second body hangs clear
            # of the ground. Either joint's body lands on the ground, the other one is the neighbor.
            other = builder.add_link(
                xform=wp.transform((1.0, 0.0, 5.0 * radius), wp.quat_identity()),
                mass=mass,
                inertia=inertia,
                lock_inertia=True,
            )
            joint = builder.add_joint_prismatic(
                -1, body, parent_xform=xform, child_xform=wp.transform_identity(), axis=(0.0, 0.0, 1.0)
            )
            other_joint = builder.add_joint_prismatic(
                -1,
                other,
                parent_xform=wp.transform((1.0, 0.0, 5.0 * radius), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                axis=(0.0, 0.0, 1.0),
            )
            builder.add_articulation([joint, other_joint])
            if case == "mimic_follower":
                builder.set_joint_mimic(joint, other_joint, coeffs=(0.0, mimic_multiplier))
            else:
                builder.set_joint_mimic(other_joint, joint, coeffs=(0.0, mimic_multiplier))
        elif case == "mimic_shared_parent":
            # Parallel sibling coordinates share the parent's translation, which cancels from their difference.
            root = builder.add_joint_free(body)
            siblings = []
            for height in (0.5, 0.9):
                other = builder.add_link(
                    xform=wp.transform((0.0, 0.0, height), wp.quat_identity()),
                    mass=mass,
                    inertia=inertia,
                    lock_inertia=True,
                )
                siblings.append(
                    builder.add_joint_prismatic(
                        body,
                        other,
                        parent_xform=wp.transform((0.0, 0.0, height - radius), wp.quat_identity()),
                        axis=(0.0, 0.0, 1.0),
                    )
                )
            builder.add_articulation([root, *siblings])
            builder.set_joint_mimic(siblings[1], siblings[0], coeffs=(0.0, 1.0))
        elif angles:
            # Keep the anchor at the COM; the normal contact has a world-y angular lever.
            joint = builder.add_joint_d6(
                -1,
                body,
                parent_xform=wp.transform((com_offset, 0.0, radius), wp.quat_identity()),
                child_xform=wp.transform(com, wp.quat_identity()),
                angular_axes=[
                    builder.JointDofConfig(
                        axis=axis,
                        target_q=angle,
                        target_ke=angular_inertial if i == 0 and len(angles) == 3 else 0.0,
                    )
                    for i, (axis, angle) in enumerate(zip(np.eye(3)[: len(angles)], angles, strict=True))
                ],
            )
            q_start = builder.joint_q_start[joint]
            builder.joint_q[q_start : q_start + len(angles)] = angles
            builder.add_articulation([joint])
        elif case in ("hinge_offset", "deflected_hinge_offset", "rotated_hinge_offset"):
            # The hinge anchor is at the center of mass; the contact has a moment arm.
            anchor = wp.transform((com_offset, 0.0, radius), wp.quat_identity())
            joint = builder.add_joint_revolute(
                -1,
                body,
                parent_xform=anchor,
                child_xform=wp.transform((com_offset, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0) if case == "hinge_offset" else (0.0, 0.0, 1.0),
                target_ke=angular_inertial if case == "deflected_hinge_offset" else 0.0,
            )
            builder.add_articulation([joint])
        elif case in ("parent_hinge_offset", "rod_twist_stiffer", "rod_bend_stiffer"):
            # The parent contacts the ground. The child hangs clear.
            other = builder.add_link(
                xform=wp.transform((0.0, 0.0, 5.0 * radius), wp.quat_identity()),
                mass=mass,
                inertia=inertia,
                lock_inertia=True,
            )
            root = builder.add_joint_free(body)
            if case != "parent_hinge_offset":
                twist_stiffer = case == "rod_twist_stiffer"
                joint = builder.add_joint_rod(
                    body,
                    other,
                    child_xform=wp.transform(
                        (0.0, radius, -4.0 * radius), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi)
                    ),
                    stretch_stiffness=stretch,
                    shear_stiffness=shear,
                    bend_stiffness=(0.5 if twist_stiffer else 1.0) * angular_inertial,
                    twist_stiffness=(1.0 if twist_stiffer else 0.25) * angular_inertial,
                )
            else:
                joint = builder.add_joint_revolute(
                    body, other, child_xform=wp.transform((0.0, 0.0, -4.0 * radius), wp.quat_identity()), axis=(0, 1, 0)
                )
            builder.add_articulation([root, joint])
        elif case in ("rod_across", "rod_along", "rod_across_shear_stiffer"):
            # A rod joint stretches along its local z axis.
            rotation = wp.quat_identity()
            if case != "rod_along":
                rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi)
            shear_stiffer = case == "rod_across_shear_stiffer"
            joint = builder.add_joint_rod(
                -1,
                body,
                parent_xform=wp.transform((0.0, 0.0, radius), rotation),
                child_xform=wp.transform((0.0, 0.0, 0.0), rotation),
                stretch_stiffness=shear if shear_stiffer else stretch,
                shear_stiffness=stretch if shear_stiffer else shear,
                bend_stiffness=1.0,
                twist_stiffness=soft_twist if case == "rod_along" else 1.0,
            )
            builder.add_articulation([joint])
        builder.color()
        model = builder.finalize(device=device, skip_validation_inertia=skip_validation_inertia)
        solver = newton.solvers.SolverVBD(
            model,
            iterations=1,
            rigid_joint_linear_ke=joint_ke,
            rigid_joint_angular_ke=0.0 if case == "deflected_hinge_offset" else angular_ke,
        )
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        if case == "rotated_hinge_offset":
            state_0.joint_q.fill_(hinge_turn)
        newton.eval_fk(model, state_0.joint_q, model.joint_qd, state_0)
        if case == "deflected_hinge_offset":
            poses = state_0.body_q.numpy()
            poses[body, 3:] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), hinge_deflection)
            state_0.body_q.assign(poses)
        for step in range(steps):
            if step == release_after:
                # Move the lower bound out of reach: the limit lets go of the body.
                lower = model.joint_limit_lower.numpy()
                lower[model.joint_qd_start.numpy()[joint]] = -0.01
                model.joint_limit_lower.assign(lower)
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, dt)
            state_0, state_1 = state_1, state_0
        test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
        if case == "rod_along":
            # Both rod frames are aligned with world z and both anchors are at the COM.
            # Only material twist contributes to the angular z diagonal.
            twist_z = float(solver.body_joint_h_aa.numpy()[body, 2, 2])
            test.assertAlmostEqual(twist_z, soft_twist, delta=1.0e-5 * soft_twist)
        return float(solver.body_body_contact_normal_rho.numpy()[0])

    # The contact is under the center of mass, so the inertial scale is m / dt^2.
    inertial = mass / dt**2
    extra_axial_compliance = 1.0 / (stretch - shear)
    # After a turn of 2h about X, the Z drive covector is (0, -h, h cot(h)). Eliminate Z for the Y moment.
    h = hinge_deflection / 2.0
    gz = h / math.tan(h)
    hinge_y_compliance = (1.0 + gz**2) / ((1.0 + h**2 + gz**2) * angular_inertial)
    expected = {
        "free": inertial,
        "along": inertial,
        "across": inertial + joint_ke,
        "driven": inertial + drive_ke + drive_kd / dt,
        # A mimic coupling holds its follower's coordinate with the joint stiffness and its reference's
        # with the multiplier squared times that, the other joint held.
        "mimic_follower": inertial + joint_ke,
        "mimic_reference": inertial + mimic_multiplier**2 * joint_ke,
        "mimic_shared_parent": inertial,
        # Let I be angular inertia / dt^2. The parent carries the isotropic linear share at its COM;
        # the extra axial stiffness acts one radius away. Bend and twist act on the rod's posed strain
        # rows: at 90 degrees (0, 0, 2) and (0, -2, 0) for bend, (-1, 0, -1) for twist. With bend b and
        # twist t in units of I, the x-z block is [[1 + t, t], [t, 1 + 4*b + t]]; eliminating z leaves
        # 1 + t - t^2 / (1 + 4*b + t) about x: 1.75*I for (0.5, 1) and 26/21 = 1.2381*I for (1, 0.25).
        "rod_twist_stiffer": inertial + shear + 1.0 / (extra_axial_compliance + radius**2 / (1.75 * angular_inertial)),
        "rod_bend_stiffer": inertial + shear + 1.0 / (extra_axial_compliance + radius**2 / (1.2381 * angular_inertial)),
        "rod_across": inertial + shear,
        "rod_along": inertial + stretch,
        # With the two stiffnesses swapped the shear rows are the stiffer ones, and they act across the rod.
        "rod_across_shear_stiffer": inertial + stretch,
        # With the center of mass beside the contact normal a free body also turns. A prismatic joint
        # holds the rotation, so along its axis the mass alone responds.
        "free_offset": inertial / (1.0 + com_offset**2 / (0.4 * radius**2)),
        "along_offset": inertial,
        # A hinge holds its anchor but lets the body turn about its axis: a contact on a lever about that axis
        # sees the hinge's linear stiffness in series with the turning inertia, not the two side by side.
        "hinge_offset": 1.0 / (1.0 / (inertial + joint_ke) + com_offset**2 / (0.4 * mass * radius**2 / dt**2)),
        "deflected_hinge_offset": 1.0 / (1.0 / (inertial + joint_ke) + com_offset**2 * hinge_y_compliance),
        # A hinge on the parent side, anchored straight above the contact, holds the contact point itself: its
        # linear stiffness adds to the free body's scale, with the lever taken from the parent's center of mass.
        "parent_hinge_offset": inertial / (1.0 + com_offset**2 / (0.4 * radius**2)) + joint_ke,
        # At (pi/2, pi/3, 0), the first drive covector is (1, sqrt(3), 0), of length 2.
        # With its stiffness equal to angular_inertial, the y compliance is 2/(5*angular_inertial).
        "d6_drive_offset": 1.0 / (1.0 / (inertial + joint_ke) + com_offset**2 * 2.0 / (5.0 * angular_inertial)),
        # Two free axes X/Y at (pi/2, 0) leave the world-y rotation locked.
        "d6_locked_offset": 1.0 / (1.0 / (inertial + joint_ke) + com_offset**2 / (angular_inertial + angular_ke)),
    }
    for case, value in expected.items():
        with test.subTest(case=case):
            test.assertAlmostEqual(normal_rho(case), value, delta=1.0e-3 * value)

    # A legal turn about Z leaves the contact moment transverse. The joint solver's quadratic
    # inverse right Jacobian scales transverse squared lengths by (1 - theta²/12)² + theta²/4.
    transverse_scale = (1.0 - hinge_turn**2 / 12.0) ** 2 + hinge_turn**2 / 4.0
    linear_ke = 0.1 * inertial
    angular_stiffness = angular_inertial * (1.0 + transverse_scale)
    expected_rho = 1.0 / (1.0 / (inertial + linear_ke) + com_offset**2 / angular_stiffness)
    with test.subTest(case="rotated_hinge_offset"):
        rho = normal_rho("rotated_hinge_offset", joint_ke=linear_ke, angular_ke=angular_inertial)
        test.assertAlmostEqual(rho, expected_rho, delta=1.0e-3 * expected_rho)

    # A limit of the slider along the normal holds its axis once it has carried force: gravity presses the
    # sphere on a lower limit at its start position, and the second step's setup finds the multiplier. Not
    # before that, not while the limit is out of reach, not a limit the body moves away from, and no
    # longer once a loaded limit has let go (its bound is moved away after two steps; two steps later).
    for case, limit, steps, release_after, value in (
        ("limit_loaded", (0.0, 10.0), 2, None, inertial + limit_ke),
        ("limit_cold", (0.0, 10.0), 1, None, inertial),
        ("limit_clear", (-0.01, 10.0), 2, None, inertial),
        ("limit_upper", (-10.0, 0.0), 2, None, inertial),
        ("limit_released", (0.0, 10.0), 4, 2, inertial),
    ):
        with test.subTest(case=case):
            rho = normal_rho("along", limit=limit, steps=steps, release_after=release_after)
            test.assertAlmostEqual(rho, value, delta=1.0e-3 * value)

    # A sub-millimeter body (inertia below the builder's floor, validation skipped) has two locked rotational
    # rows in I + W_ang S_aa whose product exceeds float32 determinant range; row scaling keeps the scale exact.
    with test.subTest(case="submm_hinge_offset"):
        r_small, m_small, off_small, ke_small = 2.0e-5, 5.0e-9, 1.0e-5, 10.0
        i_small = 0.4 * m_small * r_small**2
        test.assertGreater(((dt**2 / i_small) * angular_ke) ** 2, float(np.finfo(np.float32).max))
        rho_small = normal_rho(
            "hinge_offset",
            radius=r_small,
            mass=m_small,
            com_offset=off_small,
            joint_ke=ke_small,
            contact_ke=10.0,
            skip_validation_inertia=True,
        )
        expected_small = 1.0 / (1.0 / (m_small / dt**2 + ke_small) + off_small**2 / (i_small / dt**2))
        test.assertAlmostEqual(rho_small, expected_small, delta=1.0e-3 * expected_small)


def _rigid_contact_conditioning_counts_holding_contacts(test, device):
    """Verify a jointed body's other active contacts enter its contact normal conditioning."""
    dt = 1.0 / 60.0
    mass = 1.0
    contact_ke = 1.0e4
    inertial = mass / dt**2
    cases = (
        "static_stop",
        "touching_stop",
        "closing_stop",
        "light_body",
        "stopped_light_body",
        "backed_light_slider",
    )
    for case in cases:
        with test.subTest(case=case), wp.ScopedDevice(device):
            # Dyadic lengths put the touching stop at exactly zero depth in float32.
            radius, depth = (0.125, 2.0**-10) if case == "touching_stop" else (0.1, 1.0e-3)
            builder = newton.ModelBuilder()
            cfg = builder.ShapeConfig(density=0.0, ke=contact_ke, kd=0.0, mu=0.0)
            builder.add_ground_plane(cfg=cfg)
            # A slider along the contact normal: its joint holds nothing along z.
            xform = wp.transform((0.0, 0.0, radius - depth), wp.quat_identity())
            inertia = wp.mat33(np.eye(3) * (0.4 * mass * radius**2))
            body = builder.add_link(xform=xform, mass=mass, inertia=inertia, lock_inertia=True)
            builder.add_shape_sphere(body, radius=radius, cfg=cfg)
            joint = builder.add_joint_prismatic(
                -1, body, parent_xform=xform, child_xform=wp.transform_identity(), axis=(0.0, 0.0, 1.0)
            )
            builder.add_articulation([joint])
            if case == "closing_stop":
                # The slider leaves the ground and reaches the stop, open by ``depth`` now, within the step.
                builder.joint_qd[-1] = 0.6
            top_mass = 0.1 * mass
            top_z = 3.0 * radius - (1.0 if case == "touching_stop" else 3.0) * depth
            if case == "closing_stop":
                top_z = 3.0 * radius
            top_xform = wp.transform((0.0, 0.0, top_z), wp.quat_identity())
            if case in ("static_stop", "touching_stop", "closing_stop"):
                builder.add_shape_sphere(-1, xform=top_xform, radius=radius, cfg=cfg)
            else:
                top_inertia = wp.mat33(np.eye(3) * (0.4 * top_mass * radius**2))
                if case == "backed_light_slider":
                    top = builder.add_link(xform=top_xform, mass=top_mass, inertia=top_inertia, lock_inertia=True)
                    top_joint = builder.add_joint_prismatic(
                        -1, top, parent_xform=top_xform, child_xform=wp.transform_identity(), axis=(0.0, 0.0, 1.0)
                    )
                    builder.add_articulation([top_joint])
                else:
                    top = builder.add_body(xform=top_xform, mass=top_mass, inertia=top_inertia, lock_inertia=True)
                builder.add_shape_sphere(top, radius=radius, cfg=cfg)
                if case != "light_body":
                    # A static stop presses on the light body from above.
                    stop_xform = wp.transform((0.0, 0.0, 5.0 * radius - 5.0 * depth), wp.quat_identity())
                    builder.add_shape_sphere(-1, xform=stop_xform, radius=radius, cfg=cfg)
            builder.color()
            model = builder.finalize(device=device)
            # The second sweep of ``closing_stop`` runs with the weight set after the first one.
            solver = newton.solvers.SolverVBD(model, iterations=2 if case == "closing_stop" else 1)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, dt)
            # Shapes: 0 the ground plane, 1 the slider, 2 the stop or the light body, 3 the stop on the
            # light body. Open speculative contacts (light body and ground, slider and upper stop) hold nothing.
            count = int(contacts.rigid_contact_count.numpy()[0])
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            shape1 = contacts.rigid_contact_shape1.numpy()[:count]
            pairs = [{int(a), int(b)} for a, b in zip(shape0, shape1, strict=True)]
            test.assertEqual(pairs.count({0, 1}), 1)
            test.assertEqual(pairs.count({1, 2}), 1)
            ground_row = pairs.index({0, 1})
            top_row = pairs.index({1, 2})
            rho = solver.body_body_contact_normal_rho.numpy()
            if case in ("static_stop", "touching_stop", "closing_stop"):
                # Each contact sees the slider held by the other one, whose far side is static.
                # A stop at zero depth holds as well. A stop that closes during the first sweep
                # counts from the second sweep on, and the ground left behind still counts.
                expected_ground = inertial + contact_ke
                expected_top = inertial + contact_ke
            else:
                # The light body holds the slider only through its own inertial stiffness, and as a
                # body without joints keeps its inertial scale; the ground holds the slider with ke.
                top_inertial = top_mass / dt**2
                # A stop on the light body backs it only if it has joints. The slider's holder is then two
                # bodies deep, and the light slider is held by the stop for its own row as well.
                top_scale = top_inertial + (contact_ke if case == "backed_light_slider" else 0.0)
                expected_ground = inertial + contact_ke / (1.0 + contact_ke / top_scale)
                slider_side = inertial + contact_ke
                expected_top = slider_side * top_scale / (slider_side + top_scale)
            test.assertAlmostEqual(float(rho[ground_row]), expected_ground, delta=1.0e-3 * expected_ground)
            test.assertAlmostEqual(float(rho[top_row]), expected_top, delta=1.0e-3 * expected_top)


def _history_provenance_matched(device):
    """Provenance inputs of a refresh whose match indices refer to the snapshotted set.

    Returns ``(match_generation, contact_generation, buffer_id, history_frame)``:
    buffer 1 was snapshotted at generation 4 and collided once since.
    """
    return (
        wp.array([4], dtype=wp.int32, device=device),
        wp.array([5], dtype=wp.int32, device=device),
        1,
        wp.array([1, 4], dtype=wp.int32, device=device),
    )


def _rigid_contact_history_restore_from_match_index(test, device):
    """Restore ALM warm-start rows through matching indices and mix materials."""
    with wp.ScopedDevice(device):
        contact_count = wp.array([4], dtype=int, device=device)
        shape0 = wp.array([0, 0, 0, 0], dtype=int, device=device)
        shape1 = wp.array([1, 1, 1, 1], dtype=int, device=device)
        normal = wp.array([[0.0, 0.0, 1.0]] * 4, dtype=wp.vec3, device=device)

        shape_ke = wp.array([100.0, 200.0], dtype=float, device=device)
        shape_kd = wp.array([1.0, 3.0], dtype=float, device=device)
        shape_mu = wp.array([0.25, 1.0], dtype=float, device=device)
        shape_mu_torsional = wp.array([0.01, 0.04], dtype=float, device=device)
        shape_mu_rolling = wp.array([1.0e-4, 9.0e-4], dtype=float, device=device)
        match_index = wp.array([2, -1, 0, -2], dtype=wp.int32, device=device)

        matched_gen = _history_provenance_matched(device)
        history = RigidContactHistory()
        history.lambda_ = wp.array([[0.5, 0.0, 1.0], [4.0, 5.0, 6.0], [0.0, 0.0, 7.0]], dtype=wp.vec3, device=device)
        history.lambda_normal = wp.array([1.0, 6.0, 7.0], dtype=float, device=device)
        history.lambda_angular = wp.array([[1.0, 2.0, 3.0]] * 3, dtype=wp.vec3, device=device)
        history.normal = wp.array([[0.0, 0.0, 1.0]] * 3, dtype=wp.vec3, device=device)

        lam = wp.zeros(4, dtype=wp.vec3, device=device)
        lam_angular = wp.zeros(4, dtype=wp.vec3, device=device)
        material_kd = wp.zeros(4, dtype=float, device=device)
        material_mu = wp.zeros(4, dtype=wp.vec3, device=device)
        material_ke = wp.zeros(4, dtype=float, device=device)

        wp.launch(
            init_body_body_contacts_alm,
            dim=4,
            inputs=[
                contact_count,
                shape0,
                shape1,
                normal,
                shape_ke,
                shape_kd,
                shape_mu,
                shape_mu_torsional,
                shape_mu_rolling,
                wp.array([int(newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING)] * 2, dtype=wp.int32, device=device),
                1,
                False,
                match_index,
                *matched_gen[:3],
                history,
                matched_gen[3],
                None,
                None,
                None,
                None,
                None,
            ],
            outputs=[
                lam,
                wp.zeros(4, dtype=float, device=device),
                lam_angular,
                material_kd,
                material_mu,
                material_ke,
            ],
            device=device,
        )

        np.testing.assert_allclose(lam.numpy(), [[0.0, 0.0, 7.0], [0.0, 0.0, 0.0], [0.5, 0.0, 1.0], [0.0, 0.0, 0.0]])
        # Matched angular history saturates each channel at its current normal-load bound.
        expected_angular = np.array([7.0, 0.0, 1.0, 0.0])[:, None] * np.array(
            [3.0e-4 / math.sqrt(5.0), 6.0e-4 / math.sqrt(5.0), 0.02]
        )
        np.testing.assert_allclose(lam_angular.numpy(), expected_angular, rtol=1.0e-6, atol=0.0)
        np.testing.assert_allclose(material_ke.numpy(), [150.0] * 4)
        np.testing.assert_allclose(material_kd.numpy(), [2.0] * 4)
        # Friction record per contact: (sliding, torsional, rolling).
        np.testing.assert_allclose(material_mu.numpy(), [[0.5, 0.02, 3.0e-4]] * 4)


def _rigid_contact_history_compliant_alm_friction_warmstart(test, device):
    """Verify matched ALM friction state is transported and bounded in the new frame."""
    del test
    cases = (
        # sticky: restore normal support only for linear friction; transport angular state.
        ("sticky", [[1.0, 2.0, 3.0]], [0.25, 1.0], 0, [[0.0, 3.0, 0.0]], [[0.6, 1.2, 0.0]]),
        # latest: transport linear and angular tangents before applying their current bounds.
        ("latest", [[3.0, 4.0, 5.0]], [0.5, 0.5], 1, [[2.5, 5.0, 0.0]], [[1.0, 2.0, 0.0]]),
    )
    with wp.ScopedDevice(device):
        for _name, hist_lambda, shape_mu, latest, expected_lambda, expected_lambda_angular in cases:
            contact_count = wp.array([1], dtype=int, device=device)
            shape0 = wp.array([0], dtype=int, device=device)
            shape1 = wp.array([1], dtype=int, device=device)
            normal = wp.array([wp.vec3(0.0, 1.0, 0.0)], dtype=wp.vec3, device=device)
            match_index = wp.array([0], dtype=wp.int32, device=device)

            matched_gen = _history_provenance_matched(device)
            history = RigidContactHistory()
            history.lambda_ = wp.array(hist_lambda, dtype=wp.vec3, device=device)
            history.lambda_normal = wp.array([row[2] for row in hist_lambda], dtype=float, device=device)
            history.lambda_angular = wp.array([[3.0, 4.0, 5.0]], dtype=wp.vec3, device=device)
            history.normal = wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device)

            contact_lambda = wp.zeros(1, dtype=wp.vec3, device=device)
            contact_lambda_angular = wp.zeros(1, dtype=wp.vec3, device=device)
            material_kd = wp.zeros(1, dtype=float, device=device)
            material_mu = wp.zeros(1, dtype=wp.vec3, device=device)
            material_ke = wp.zeros(1, dtype=float, device=device)

            wp.launch(
                init_body_body_contacts_alm,
                dim=1,
                inputs=[
                    contact_count,
                    shape0,
                    shape1,
                    normal,
                    wp.array([100.0, 200.0], dtype=float, device=device),
                    wp.array([1.0, 3.0], dtype=float, device=device),
                    wp.array(shape_mu, dtype=float, device=device),
                    wp.array([0.4, 0.4], dtype=float, device=device),
                    wp.array([0.2, 0.2], dtype=float, device=device),
                    wp.array(
                        [int(newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING)] * 2, dtype=wp.int32, device=device
                    ),
                    latest,
                    False,
                    match_index,
                    *matched_gen[:3],
                    history,
                    matched_gen[3],
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                outputs=[
                    contact_lambda,
                    wp.zeros(1, dtype=float, device=device),
                    contact_lambda_angular,
                    material_kd,
                    material_mu,
                    material_ke,
                ],
                device=device,
            )
            np.testing.assert_allclose(contact_lambda.numpy(), expected_lambda)
            np.testing.assert_allclose(contact_lambda_angular.numpy(), expected_lambda_angular)


def _rigid_contact_history_damped_refresh_preserves_friction(test, device):
    """Verify damped history across in-step refresh, kinematic motion, and reset."""
    with wp.ScopedDevice(device):
        dt = 0.01
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = builder.ShapeConfig(
            density=0.0,
            gap=1.0e-4,
            ke=1.0e5,
            kd=1000.0,
            mu=0.5,
            mu_torsional=0.01,
            mu_rolling=0.01,
            friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING,
        )
        body = builder.add_body(
            xform=wp.transform((0.0, 0.0, 0.099), wp.quat_identity()),
            mass=10.0,
            inertia=wp.mat33(np.eye(3)),
            lock_inertia=True,
        )
        builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
        platform = builder.add_body(is_kinematic=True)
        builder.add_shape_plane(body=platform, width=0.0, length=0.0, cfg=cfg)
        builder.color()
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", rigid_contact_max=4, contact_matching="latest")
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverVBD(model, iterations=1, rigid_contact_history=True)
        state = model.state()
        initial_q = state.body_q.numpy()
        start_q = initial_q.copy()
        start_q[0, 2] = 0.1
        solver.body_q_prev.assign(start_q)

        pipeline.collide(state, contacts)
        test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
        solver._refresh_rigid_contact_state(contacts, True)
        solver._step_body_body_contact_frame(contacts, state.body_q, dt, 1.0)
        normal = contacts.rigid_contact_normal.numpy()[0]
        tangent = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        test.assertAlmostEqual(float(np.dot(normal, tangent)), 0.0)
        # C = delta = .001, k = kd/dt = rho = 1e5. Each saved iterate is restored through each completed
        # lifecycle, with no body solve: an in-step refresh, a step start with refreshed records and a step start
        # with reused records. A step start bounds friction by the retained normal multiplier before it rescales
        # the damped seed; an in-step refresh bounds it by the row's total reaction.
        linear = np.zeros((contacts.rigid_contact_max, 3), dtype=np.float32)
        angular = np.zeros_like(linear)
        # Saved normal, tangent and couple; then per lifecycle the expected normal seed, tangent, couple and
        # exported normal force.
        iterates = (
            # 50 N above the 100 N spring force: the bound is 0.5 * 150 N, then the seed becomes 100 + 50 / 2.
            (150.0, 90.0, 2.0, (150.0, 90.0, 2.0, 800.0 / 3.0), (125.0, 75.0, 1.5, 400.0 / 3.0)),
            # No elastic seed. The in-step trial still carries 200 / 3 N.
            (0.0, 10.0, 0.1, (0.0, 10.0, 0.1, 200.0 / 3.0), (0.0, 0.0, 0.0, 50.0)),
            # At the spring force (total 200 N): the channels fit the total cone but exceed the elastic cone.
            (100.0, 80.0, 1.5, (100.0, 80.0, 1.5, 200.0), (100.0, 50.0, 1.0, 100.0)),
        )
        for saved_normal, saved_tangent, saved_couple, in_step, step_start in iterates:
            linear[0] = saved_normal * normal + saved_tangent * tangent
            angular[0] = saved_couple * normal + saved_couple * tangent
            solver.body_body_contact_lambda.assign(linear)
            solver.body_body_contact_lambda_normal.assign(linear @ normal)
            solver.body_body_contact_lambda_angular.assign(angular)
            solver._snapshot_rigid_contact_history(contacts)

            pipeline.collide(state, contacts)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
            test.assertEqual(int(contacts.rigid_contact_match_index.numpy()[0]), 0)
            np.testing.assert_array_equal(contacts.rigid_contact_normal.numpy()[0], normal)
            for refresh, mid_step, expected in (
                (True, True, in_step),
                (True, False, step_start),
                (False, False, step_start),
            ):
                expected_normal, expected_tangent, expected_angular, expected_normal_force = expected
                with test.subTest(saved_normal=saved_normal, refresh=refresh, mid_step=mid_step):
                    if not refresh:
                        solver.body_body_contact_lambda.assign(linear)
                        solver.body_body_contact_lambda_normal.assign(linear @ normal)
                        solver.body_body_contact_lambda_angular.assign(angular)
                    solver.body_q_prev.assign(start_q if mid_step else initial_q)
                    solver._refresh_rigid_contact_state(contacts, refresh, restore_history=mid_step)
                    solver._step_body_body_contact_frame(
                        contacts, state.body_q, dt, 1.0, mid_step=mid_step, encode_warm_start=not mid_step
                    )
                    np.testing.assert_allclose(
                        solver.body_body_contact_lambda.numpy()[0],
                        expected_normal * normal + expected_tangent * tangent,
                        rtol=0.0,
                        atol=1.0e-3,
                    )
                    np.testing.assert_allclose(
                        solver.body_body_contact_lambda_angular.numpy()[0],
                        expected_angular * (normal + tangent),
                        rtol=0.0,
                        atol=1.0e-5,
                    )
                    _, _, _, _, force, count = solver.collect_rigid_contact_forces(
                        state.body_q, solver.body_q_prev, contacts, dt
                    )
                    test.assertEqual(int(count.numpy()[0]), 1)
                    test.assertAlmostEqual(float(np.dot(force.numpy()[0], normal)), expected_normal_force, delta=1.0e-3)
        np.testing.assert_array_equal(state.body_q.numpy(), initial_q)

        # Zero sweeps isolate public step setup from body/dual convergence.
        # First use rebases the moved platform; its next move must retain the old pose.
        solver._snapshot_rigid_contact_history(contacts)
        solver.iterations = 0
        state_out = model.state()
        expected_seed = 100.0
        # Keep contact midpoint motion safely within the default matching threshold.
        for first_step, height in ((True, -0.00025), (False, 0.0)):
            previous_q = wp.clone(solver.body_q_prev)
            moved_q = state.body_q.numpy()
            moved_q[platform, 2] = height
            state.body_q.assign(moved_q)
            pipeline.collide(state, contacts)
            test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
            test.assertEqual(int(contacts.rigid_contact_match_index.numpy()[0]), 0)
            solver.step(state, state_out, None, contacts, dt)
            # K = kd/dt; both transitions are the 0.75 mm baseline, or 75 N.
            expected_seed = 75.0 + 0.5 * (solver.rigid_avbd_gamma * expected_seed - 75.0)
            test.assertAlmostEqual(
                float(np.dot(solver.body_body_contact_lambda.numpy()[0], normal)),
                expected_seed,
                delta=1.0e-3,
            )
            if not first_step:
                _, _, _, _, force, _ = solver.collect_rigid_contact_forces(state_out.body_q, previous_q, contacts, dt)
                expected_force = 75.0 + (2.0 / 3.0) * (2.0 * (expected_seed - 75.0) + 25.0)
                test.assertAlmostEqual(float(np.dot(force.numpy()[0], normal)), expected_force, delta=1.0e-2)
            state, state_out = state_out, state

        solver.reset(state, flags=0)
        pipeline.reset_contact_matching()
        moved_q = state.body_q.numpy()
        moved_q[platform, 2] = 0.001
        state.body_q.assign(moved_q)
        pipeline.collide(state, contacts)
        solver.step(state, state_out, None, contacts, dt)
        np.testing.assert_array_equal(solver.body_body_contact_lambda.numpy()[0], np.zeros(3))
        np.testing.assert_array_equal(solver.body_q_prev.numpy(), moved_q)

        # Prime a 50 N spring load at 1 mm depth. Prediction gains 0.25 mm, so the second
        # frame puts the damping transition at 37.5 N with alpha=0.5, down from 50 N.
        slot = solver.CollisionSlot.RIGID
        frequency = solver.CollisionFrequencyType
        solver = newton.solvers.SolverVBD(
            model,
            iterations=16,
            rigid_contact_history=True,
            collision_pipeline=pipeline,
            collision_frequency_type={slot: frequency.PRE_INIT},
        )
        solver.rigid_contact_alpha = 0.5
        state, state_out = model.state(), model.state()
        state.body_f.assign([[0, 0, -50, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        observables = solver.observables({solver.ObservableKind.CONTACT_F})
        solver.step(state, state_out, None, None, dt, observables=observables)
        test.assertAlmostEqual(abs(float(observables.contact_f.numpy()[0, 2])), 50.0, delta=0.05)
        state_out.body_qd.assign([[0, 0, -0.025, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        solver.set_collision_frequency(collision_frequency_type={slot: frequency.PRE_POST_INIT})
        solver.iterations = 0
        solver.step(state_out, state, None, None, dt, observables=observables)
        # K/(K+rho) = 2/3, and the 0.25 mm increment contributes rho*delta = 25 N.
        expected = 37.5 + (2.0 / 3.0) * (solver.rigid_avbd_gamma * 50.0 - 37.5 + 25.0)
        test.assertAlmostEqual(abs(float(observables.contact_f.numpy()[0, 2])), expected, delta=0.05)

        # With no history, a contact first detected after prediction must not inherit the slot's torque.
        solver = newton.solvers.SolverVBD(
            model,
            iterations=1,
            rigid_contact_history=False,
            collision_pipeline=pipeline,
            collision_frequency_type={slot: frequency.PRE_POST_INIT},
        )
        state = model.state()
        state.body_qd.assign([[0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0]])
        solver.step(state, state_out, None, None, dt)
        test.assertNotEqual(float(solver.body_body_contact_lambda_angular.numpy()[0, 2]), 0.0)
        solver.reset(state)
        pose = state.body_q.numpy().copy()
        pose[body, 2] = 0.105
        state.body_q.assign(pose)
        state.body_qd.assign([[0, 0, -0.6, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        solver.step(state, state_out, None, None, dt)
        test.assertEqual(int(solver._pipeline_contacts.rigid_contact_count.numpy()[0]), 1)
        test.assertEqual(float(state_out.body_qd.numpy()[body, 5]), 0.0)


def _rigid_contact_history_capture_requires_preallocation(test, device):
    """Contact history must be allocated before CUDA graph recording."""

    def make_scene(pipeline_first, rigid_contact_max=4):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
        builder.color()
        model = builder.finalize(device=device)

        pipeline = contacts = None
        if pipeline_first:
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=rigid_contact_max, contact_matching="latest")
            contacts = pipeline.contacts()

        solver = newton.solvers.SolverVBD(
            model,
            iterations=1,
            rigid_contact_history=True,
        )

        if not pipeline_first:
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=rigid_contact_max, contact_matching="latest")
            contacts = pipeline.contacts()

        state_in = model.state()
        state_out = model.state()
        control = model.control()
        if rigid_contact_max > 0:
            pipeline.collide(state_in, contacts)
        return pipeline, solver, contacts, state_in, state_out, control

    pipeline, solver, contacts, state_in, state_out, control = make_scene(pipeline_first=False)
    with test.assertRaisesRegex(RuntimeError, "contact history must be allocated before graph capture"):
        with wp.ScopedCapture(device=device):
            solver.step(state_in, state_out, control, contacts, 1.0e-3)

    pipeline, solver, contacts, state_in, state_out, control = make_scene(pipeline_first=True)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_in, state_out, control, contacts, 1.0e-3)
    test.assertIsNotNone(capture.graph)

    pipeline, solver, contacts, state_in, state_out, control = make_scene(pipeline_first=True, rigid_contact_max=0)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_in, state_out, control, contacts, 1.0e-3)
    test.assertIsNotNone(capture.graph)
    test.assertIsNone(solver._prev_contact_lambda)

    pipeline, solver, contacts, state_in, state_out, control = make_scene(pipeline_first=False)
    solver.step(state_in, state_out, control, contacts, 1.0e-3)
    pipeline.collide(state_out, contacts)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_out, state_in, control, contacts, 1.0e-3)
    test.assertIsNotNone(capture.graph)


def _rigid_compliant_alm_defaults_to_compliant(test, device):
    """Keep omission silent, warn for deprecated options, and reject removed options."""
    builder = newton.ModelBuilder()
    builder.add_body()
    builder.color()
    model = builder.finalize(device=device)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        solver = newton.solvers.SolverVBD(model)
        test.assertTrue(solver.rigid_compliant_alm)
        test.assertEqual(
            (solver.rigid_joint_alpha, solver.rigid_contact_alpha, solver.rigid_avbd_gamma),
            (0.0, 0.0, 0.999),
        )
    with test.assertWarnsRegex(NewtonDeprecationWarning, "rigid_compliant_alm=True") as warning:
        solver = newton.solvers.SolverVBD(model, rigid_compliant_alm=True)
    test.assertEqual(warning.filename, __file__)
    test.assertTrue(solver.rigid_compliant_alm)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NewtonDeprecationWarning)
        with test.assertRaisesRegex(ValueError, "rigid_compliant_alm=False"):
            newton.solvers.SolverVBD(model, rigid_compliant_alm=False)
        with test.assertRaisesRegex(TypeError, "rigid_compliant_alm=None"):
            newton.solvers.SolverVBD(model, rigid_compliant_alm=None)
        # Other invalid inputs are not masked by the deprecation warning, even when validated late.
        with test.assertRaisesRegex(ValueError, "rigid_joint_linear_kd"):
            newton.solvers.SolverVBD(model, rigid_compliant_alm=True, rigid_joint_linear_kd=np.nan)
        for parameter in (
            "rigid_avbd_alpha",
            "rigid_avbd_joint_alpha",
            "rigid_avbd_contact_alpha",
            "rigid_avbd_gamma",
        ):
            with test.subTest(parameter=parameter):
                with test.assertRaisesRegex(ValueError, parameter):
                    newton.solvers.SolverVBD(model, **{parameter: 1.5})
    # Deprecated stabilization and retention options still apply their explicit values.
    for parameter, attributes in (
        ("rigid_avbd_alpha", ("rigid_joint_alpha", "rigid_contact_alpha")),
        ("rigid_avbd_joint_alpha", ("rigid_joint_alpha",)),
        ("rigid_avbd_contact_alpha", ("rigid_contact_alpha",)),
        ("rigid_avbd_gamma", ("rigid_avbd_gamma",)),
    ):
        with test.subTest(parameter=parameter):
            with test.assertWarnsRegex(NewtonDeprecationWarning, parameter) as warning:
                solver = newton.solvers.SolverVBD(model, **{parameter: 0.5})
            test.assertEqual(warning.filename, __file__)
            for attribute in attributes:
                test.assertEqual(getattr(solver, attribute), 0.5)
    for parameter, value in (
        ("rigid_avbd_beta", 0.0),
        ("rigid_avbd_beta", 5.0),
        ("rigid_avbd_linear_beta", 0.0),
        ("rigid_avbd_angular_beta", 0.0),
        ("rigid_contact_hard", True),
        ("rigid_contact_hard", False),
        ("rigid_contact_k_start", 1.0e2),
        ("rigid_joint_linear_k_start", 1.0e2),
        ("rigid_joint_angular_k_start", 1.0e1),
    ):
        with test.subTest(parameter=parameter, value=value):
            with test.assertRaisesRegex(TypeError, parameter):
                newton.solvers.SolverVBD(model, **{parameter: value})


def _rigid_contact_dual_update_computes_lambda(test, device):
    """Verify finite-material coefficients and projected contact dual updates."""
    _assert_rigid_compliant_alm_coefficients(device)
    del test
    with wp.ScopedDevice(device):
        # Two contacts, cold-start lambda=0, K=rho_n=rho_t=10, mu=0.5, C_n=0.1
        # from coincident points + 0.05 margins. Contact 0 has unit tangential
        # slip and one radian of twist; both channels saturate at mu*lambda_n.
        # Contact 1 has neither.
        contact_count = wp.array([2], dtype=int, device=device)
        shape0 = wp.array([0, 0], dtype=int, device=device)
        shape1 = wp.array([1, 2], dtype=int, device=device)
        zeros3 = wp.zeros(2, dtype=wp.vec3, device=device)
        normal = wp.array([wp.vec3(0.0, 0.0, 1.0)] * 2, dtype=wp.vec3, device=device)
        margin = wp.array([0.05, 0.05], dtype=float, device=device)
        shape_body = wp.array([0, 1, 2], dtype=int, device=device)

        q = wp.quat_identity()
        q_twist = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.0)
        body_q = wp.array(
            [
                wp.transform(wp.vec3(0.0, 0.0, 0.0), q),
                wp.transform(wp.vec3(1.0, 0.0, 0.0), q_twist),
                wp.transform(wp.vec3(0.0, 0.0, 0.0), q),
            ],
            dtype=wp.transform,
            device=device,
        )
        body_q_prev = wp.array([wp.transform_identity()] * 3, dtype=wp.transform, device=device)
        # Friction record per contact: (sliding, torsional, rolling).
        contact_mu = wp.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.0]], dtype=wp.vec3, device=device)
        contact_ke = wp.array([10.0, 10.0], dtype=float, device=device)
        contact_rho = wp.array([10.0, 10.0], dtype=float, device=device)
        contact_lambda = wp.zeros(2, dtype=wp.vec3, device=device)
        contact_lambda_angular = wp.zeros(2, dtype=wp.vec3, device=device)

        contact_lambda_normal = wp.zeros(2, dtype=float, device=device)
        # Both rows were applied by a body solve of this sweep and were open at contact setup.
        contact_applied = wp.array([1, 1], dtype=wp.uint8, device=device)
        contact_counted = wp.zeros(2, dtype=wp.uint8, device=device)
        # Only the dynamic bodies and the sweep summary receive a stamp.
        support_changed = wp.zeros(4, dtype=wp.int32, device=device)
        contact_reference = wp.zeros(2, dtype=wp.vec4, device=device)
        contact_kd = wp.zeros_like(contact_ke)
        start_compression = wp.zeros_like(contact_ke)
        geometry = [
            contact_count,
            shape0,
            shape1,
            zeros3,
            zeros3,
            zeros3,
            zeros3,
            zeros3,
            normal,
            margin,
            margin,
            shape_body,
            body_q,
            body_q_prev,
            wp.zeros(3, dtype=wp.mat33, device=device),
            0,
            0.01,
            contact_mu,
            contact_reference,
            MeshRecoveryData(),
            wp.zeros(1, dtype=int, device=device),
        ]
        material_and_state = [
            contact_ke,
            contact_kd,
            start_compression,
            wp.array([wp.mat22(10.0, 10.0, 1.0, 0.0)] * 2, dtype=wp.mat22, device=device),
            contact_rho,
            contact_rho,
            wp.zeros(2, dtype=wp.mat22, device=device),
            wp.array([0.0, 1.0, 1.0], dtype=float, device=device),
            0,  # the index of the first sweep
            contact_lambda,
            contact_lambda_normal,
            contact_lambda_angular,
            support_changed,
            contact_applied,
            contact_counted,
        ]

        def update(alpha=0.0):
            wp.launch(
                update_duals_body_body_contacts, dim=2, inputs=[*geometry, alpha, *material_and_state], device=device
            )

        update()

        # With K=rho: s=0.5, k_eff=5 -> lambda_n = k_eff*C_n = 0.5,
        # and the Coulomb limit is mu*lambda_n = 0.25.
        np.testing.assert_allclose(
            contact_lambda.numpy(),
            [
                [-0.25, 0.0, 0.5],
                [0.0, 0.0, 0.5],
            ],
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            contact_lambda_angular.numpy(),
            [[0.0, 0.0, -0.25], [0.0, 0.0, 0.0]],
            rtol=1.0e-6,
            atol=1.0e-6,
        )

        # The dual update consumed the applied flags. Both rows took their first load, so they are now
        # counted and their world and summary slots carry the index of the next sweep.
        np.testing.assert_array_equal(contact_applied.numpy(), [0, 0])
        np.testing.assert_array_equal(contact_counted.numpy(), [1, 1])
        np.testing.assert_array_equal(support_changed.numpy(), [0, 1, 1, 1])
        support_changed.zero_()
        # In a second sweep at the same poses only contact 0 is applied: it steps to
        # s*lambda_n + k_eff*C_n = 0.75, and its friction bounds follow. Contact 1, which no body
        # solve applied, keeps its stored force. Counted rows do not mark their world again.
        contact_applied.assign(np.array([1, 0], dtype=wp.uint8))
        update()
        np.testing.assert_array_equal(support_changed.numpy(), [0, 0, 0, 0])
        np.testing.assert_allclose(contact_lambda_normal.numpy(), [0.75, 0.5], rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(
            contact_lambda.numpy(),
            [[-0.375, 0.0, 0.75], [0.0, 0.0, 0.5]],
            rtol=1.0e-6,
            atol=1.0e-6,
        )

        # A newly closed row that no body solve applied yet holds its stored normal multiplier at zero
        # while bounding sliding and torsional friction by its trial normal load (0.5 * 0.5 = 0.25).
        contact_lambda.zero_()
        contact_lambda_normal.zero_()
        contact_lambda_angular.zero_()
        contact_applied.zero_()
        contact_counted.zero_()
        support_changed.zero_()
        update()
        np.testing.assert_array_equal(support_changed.numpy(), [0, 1, 1, 1])
        np.testing.assert_allclose(contact_lambda_normal.numpy(), [0.0, 0.0], rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(
            contact_lambda.numpy(),
            [[-0.25, 0.0, 0.0], [0.0, 0.0, 0.0]],
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            contact_lambda_angular.numpy(),
            [[0.0, 0.0, -0.25], [0.0, 0.0, 0.0]],
            rtol=1.0e-6,
            atol=1.0e-6,
        )

        # At a small positive gap a retained load must release at least as fast
        # as at tangency. The 5 mm stabilization offset makes the stored seed
        # insufficient even at tangency. Exercise both material paths.
        margin.fill_(0.0)
        contact_rho.fill_(100.0)
        contact_ke.fill_(1000.0)
        contact_reference.fill_(wp.vec4(0.0, 0.0, 0.0, 0.005))
        start_compression.fill_(0.01)
        contact_kd.assign(np.array([20.0, 0.0], dtype=np.float32))
        for gap in (0.0, 0.001):
            body_q.assign(
                [
                    wp.transform_identity(),
                    wp.transform(wp.vec3(1.0, 0.0, gap), q_twist),
                    wp.transform(wp.vec3(1.0, 0.0, gap), q),
                ]
            )
            contact_lambda_normal.fill_(0.3)
            contact_lambda.fill_(wp.vec3(0.0, 0.0, 0.3))
            contact_applied.assign(np.array([1, 0], dtype=np.uint8))
            update(alpha=0.5)
            np.testing.assert_array_equal(contact_lambda_normal.numpy(), 0.0)
            np.testing.assert_array_equal(contact_lambda.numpy(), 0.0)
            np.testing.assert_array_equal(contact_lambda_angular.numpy(), 0.0)

        # A tangential anchor can retain either sign of normal roundoff. It
        # must neither close an unloaded row nor change the damping branch.
        # Also check first touch below one ULP of the initial 40 mm gap.
        diagonal = 1.0 / math.sqrt(2.0)
        oblique = wp.vec3(diagonal, diagonal, 0.0)
        tiny = 2.0**-30
        start_compression.zero_()
        for axis, depth, residue, alpha in (
            (oblique, 0.0, -tiny, 0.5),
            (oblique, 0.001, tiny, 0.5),
            (wp.vec3(0.0, 0.0, 1.0), tiny, 0.0, 0.0),
        ):
            normal.fill_(axis)
            for poses, height in ((body_q_prev, 0.04), (body_q, -depth)):
                pose = wp.transform(axis * height, q)
                poses.assign([wp.transform_identity(), pose, pose])
            contact_reference.fill_(wp.vec4(residue, residue, 0.0, 0.0))
            contact_lambda.zero_()
            contact_lambda_normal.zero_()
            contact_applied.fill_(1)
            update(alpha)
            # Elastic share of the first update from zero, with and without damping.
            expected = [100.0 * depth * 1000.0 / (1100.0 + kd / 0.01) for kd in (20.0, 0.0)]
            np.testing.assert_allclose(contact_lambda_normal.numpy(), expected, rtol=1.0e-6, atol=0.0)


def _rigid_contact_reset_ownership(test, device):
    """Contact invalidation covers both endpoints and survives nonidentity slots."""
    with wp.ScopedDevice(device):
        # Row 0 owns world 0 through endpoint-0's attached body (its shape is
        # global); row 1 owns world 0 through endpoint-1's direct shape world;
        # row 2 owns unselected world 1. match_index is a nonidentity permutation.
        shape_world = wp.array([-1, -1, 1, 0], dtype=wp.int32, device=device)
        shape_body = wp.array([0, -1, 1, -1], dtype=wp.int32, device=device)
        body_world = wp.array([0, 1], dtype=wp.int32, device=device)
        shape0 = wp.array([0, 1, 2], dtype=int, device=device)
        shape1 = wp.array([1, 3, 1], dtype=int, device=device)
        match_index = wp.array([2, 0, 1], dtype=wp.int32, device=device)
        reset_pending = wp.ones(1, dtype=wp.int32, device=device)
        reset_mask = wp.array([True, False, False], dtype=wp.bool, device=device)

        contact_count = wp.array([3], dtype=int, device=device)
        # Equal current/saved normals make a warm restore reproduce the saved dual exactly.
        normal = wp.array([[0.0, 0.0, 1.0]] * 3, dtype=wp.vec3, device=device)

        matched_gen = _history_provenance_matched(device)
        history = RigidContactHistory()
        history.lambda_ = wp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=wp.vec3, device=device)
        history.lambda_normal = wp.array([3.0, 6.0, 9.0], dtype=float, device=device)
        history.lambda_angular = wp.zeros(3, dtype=wp.vec3, device=device)
        history.normal = wp.array([[0.0, 0.0, 1.0]] * 3, dtype=wp.vec3, device=device)

        contact_lambda = wp.zeros(3, dtype=wp.vec3, device=device)
        contact_lambda_angular = wp.zeros(3, dtype=wp.vec3, device=device)
        material_kd = wp.zeros(3, dtype=float, device=device)
        material_mu = wp.zeros(3, dtype=wp.vec3, device=device)
        material_ke = wp.zeros(3, dtype=float, device=device)

        wp.launch(
            init_body_body_contacts_alm,
            dim=3,
            inputs=[
                contact_count,
                shape0,
                shape1,
                normal,
                wp.array([100.0] * 4, dtype=float, device=device),
                wp.zeros(4, dtype=float, device=device),
                # Friction must admit the saved tangential dual (|lam_t| = 6.4 at
                # lam_n = 6), otherwise the ALM restore is masked by cone projection.
                wp.array([2.0] * 4, dtype=float, device=device),
                wp.zeros(4, dtype=float, device=device),
                wp.zeros(4, dtype=float, device=device),
                None,
                1,
                False,
                match_index,
                *matched_gen[:3],
                history,
                matched_gen[3],
                reset_pending,
                reset_mask,
                shape_world,
                shape_body,
                body_world,
            ],
            outputs=[
                contact_lambda,
                wp.zeros(3, dtype=float, device=device),
                contact_lambda_angular,
                material_kd,
                material_mu,
                material_ke,
            ],
            device=device,
        )

        lam = contact_lambda.numpy()
        # Rows 0 and 1 own the selected world (via endpoint-0 body and endpoint-1
        # shape respectively): both cold-start with a zero dual.
        for row in (0, 1):
            np.testing.assert_allclose(lam[row], 0.0)
        # Row 2 owns unselected world 1 and warm-restores its saved slot (1):
        # the dual comes from history through the nonidentity slot.
        np.testing.assert_allclose(lam[2], [4.0, 5.0, 6.0])
        # The kernel must not mutate the pipeline-owned correspondence.
        np.testing.assert_array_equal(match_index.numpy(), [2, 0, 1])


def _joint_angular_dual_projects_free_axis_lambda(test, device):
    """Angular dual updates should discard lambda on free angular axes."""
    with wp.ScopedDevice(device):
        joint_type = wp.array([int(newton.JointType.REVOLUTE)], dtype=wp.int32, device=device)
        joint_enabled = wp.array([True], dtype=bool, device=device)
        joint_parent = wp.array([-1], dtype=wp.int32, device=device)
        joint_child = wp.array([0], dtype=wp.int32, device=device)
        joint_x_p = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        joint_x_c = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        joint_axis = wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
        joint_rod_rest_kb_local = wp.zeros(1, dtype=wp.vec3, device=device)
        joint_rod_rest_twist = wp.zeros(1, dtype=float, device=device)
        joint_qd_start = wp.array([0], dtype=wp.int32, device=device)
        joint_target_q_start = wp.array([0], dtype=wp.int32, device=device)
        joint_constraint_start = wp.array([0], dtype=wp.int32, device=device)
        body_q = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        body_q_rest = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        joint_dof_dim = wp.array([[0, 0]], dtype=wp.int32, device=device)
        joint_c0_lin = wp.zeros(1, dtype=wp.vec3, device=device)
        joint_c0_ang = wp.zeros(1, dtype=wp.vec3, device=device)
        joint_material_k = wp.array([10.0, 10.0, 10.0], dtype=float, device=device)
        joint_target_ke = wp.array([0.0], dtype=float, device=device)
        joint_target_kd = wp.array([0.0], dtype=float, device=device)
        joint_target_pos = wp.array([0.0], dtype=float, device=device)
        joint_target_vel = wp.array([0.0], dtype=float, device=device)
        joint_limit_lower = wp.array([-1.0], dtype=float, device=device)
        joint_limit_upper = wp.array([1.0], dtype=float, device=device)
        joint_limit_ke = wp.array([0.0], dtype=float, device=device)
        joint_limit_kd = wp.array([0.0], dtype=float, device=device)
        joint_rest_angle = wp.array([0.0], dtype=float, device=device)
        lambda_lin = wp.zeros(1, dtype=wp.vec3, device=device)
        lambda_ang = wp.array([[5.0, 2.0, 3.0]], dtype=wp.vec3, device=device)
        drive_limit_support = wp.zeros(1, dtype=float, device=device)
        drive_limit_lambda = wp.zeros(1, dtype=float, device=device)
        limit_lambda = wp.zeros(1, dtype=float, device=device)

        wp.launch(
            update_duals_joint,
            dim=1,
            inputs=[
                joint_type,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_x_p,
                joint_x_c,
                joint_axis,
                joint_rod_rest_kb_local,
                joint_rod_rest_twist,
                joint_qd_start,
                joint_target_q_start,
                joint_constraint_start,
                body_q,
                body_q,
                body_q_rest,
                joint_dof_dim,
                joint_c0_lin,
                joint_c0_ang,
                0.0,
                joint_material_k,
                joint_material_k,
                joint_target_ke,
                joint_target_kd,
                joint_target_pos,
                joint_target_vel,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
                joint_limit_kd,
                joint_rest_angle,
                joint_rest_angle,
                drive_limit_support,
                1.0 / 60.0,
            ],
            outputs=[
                lambda_lin,
                lambda_ang,
                drive_limit_lambda,
                limit_lambda,
            ],
            device=device,
        )

        # K=rho halves the retained constrained components; the free-axis component is discarded.
        np.testing.assert_allclose(lambda_ang.numpy(), [[0.0, 1.0, 1.5]])


def _rod_zero_support_slots_clear_preserved_lambda(test, device):
    """Clear stale Rod multipliers when their ALM support is zero."""
    with wp.ScopedDevice(device):
        joint_type = wp.array([int(newton.JointType.ROD)], dtype=wp.int32, device=device)
        joint_enabled = wp.array([True], dtype=bool, device=device)
        joint_parent = wp.array([-1], dtype=wp.int32, device=device)
        joint_child = wp.array([0], dtype=wp.int32, device=device)
        joint_x_p = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        joint_x_c = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        joint_axis = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3, device=device)
        joint_rod_rest_kb_local = wp.zeros(1, dtype=wp.vec3, device=device)
        joint_rod_rest_twist = wp.zeros(1, dtype=float, device=device)
        joint_qd_start = wp.array([0], dtype=wp.int32, device=device)
        joint_target_q_start = wp.array([0], dtype=wp.int32, device=device)
        joint_constraint_start = wp.array([0], dtype=wp.int32, device=device)
        body_q = wp.array(
            [wp.transform(wp.vec3(0.2, 0.3, 0.4), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.3))],
            dtype=wp.transform,
            device=device,
        )
        body_q_rest = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        joint_dof_dim = wp.array([[0, 0]], dtype=wp.int32, device=device)
        joint_c0_lin = wp.zeros(1, dtype=wp.vec3, device=device)
        joint_c0_ang = wp.zeros(1, dtype=wp.vec3, device=device)
        joint_material_k = wp.array([10.0, 10.0, 10.0, 10.0], dtype=float, device=device)
        joint_rho = wp.zeros(4, dtype=float, device=device)
        joint_target_ke = wp.array([0.0], dtype=float, device=device)
        joint_target_kd = wp.array([0.0], dtype=float, device=device)
        joint_target_pos = wp.array([0.0], dtype=float, device=device)
        joint_target_vel = wp.array([0.0], dtype=float, device=device)
        joint_limit_lower = wp.array([-1.0], dtype=float, device=device)
        joint_limit_upper = wp.array([1.0], dtype=float, device=device)
        joint_limit_ke = wp.array([0.0], dtype=float, device=device)
        joint_limit_kd = wp.array([0.0], dtype=float, device=device)
        joint_rest_angle = wp.array([0.0], dtype=float, device=device)
        drive_limit_support = wp.zeros(1, dtype=float, device=device)
        lambda_lin = wp.array([[1.0, 2.0, 3.0]], dtype=wp.vec3, device=device)
        lambda_ang = wp.array([[4.0, 5.0, 6.0]], dtype=wp.vec3, device=device)
        drive_limit_lambda = wp.zeros(1, dtype=float, device=device)
        limit_lambda = wp.zeros(1, dtype=float, device=device)

        wp.launch(
            update_duals_joint,
            dim=1,
            inputs=[
                joint_type,
                joint_enabled,
                joint_parent,
                joint_child,
                joint_x_p,
                joint_x_c,
                joint_axis,
                joint_rod_rest_kb_local,
                joint_rod_rest_twist,
                joint_qd_start,
                joint_target_q_start,
                joint_constraint_start,
                body_q,
                body_q,
                body_q_rest,
                joint_dof_dim,
                joint_c0_lin,
                joint_c0_ang,
                0.0,
                joint_material_k,
                joint_rho,
                joint_target_ke,
                joint_target_kd,
                joint_target_pos,
                joint_target_vel,
                joint_limit_lower,
                joint_limit_upper,
                joint_limit_ke,
                joint_limit_kd,
                joint_rest_angle,
                joint_rest_angle,
                drive_limit_support,
                1.0 / 60.0,
            ],
            outputs=[
                lambda_lin,
                lambda_ang,
                drive_limit_lambda,
                limit_lambda,
            ],
            device=device,
        )

        np.testing.assert_allclose(lambda_lin.numpy(), [[0.0, 0.0, 0.0]])
        np.testing.assert_allclose(lambda_ang.numpy(), [[0.0, 0.0, 0.0]])


def _joint_force_projection_filters_free_direction(test, device):
    """Projected joint force path should not apply force along free directions."""
    with wp.ScopedDevice(device):
        linear_force = wp.zeros(1, dtype=wp.vec3, device=device)
        angular_torque = wp.zeros(1, dtype=wp.vec3, device=device)
        wp.launch(
            _eval_directional_joint_projection_kernel,
            dim=1,
            outputs=[linear_force, angular_torque],
            device=device,
        )

        # K=rho=2 gives k_eff=1 and scales the constrained multiplier by 1/2.
        np.testing.assert_allclose(linear_force.numpy(), [[0.0, 5.5, 8.5]], rtol=1e-6, atol=1e-6)
        angular_torque_np = angular_torque.numpy()
        np.testing.assert_allclose(angular_torque_np[:, 0], [0.0], rtol=1e-6, atol=1e-6)
        test.assertGreater(np.linalg.norm(angular_torque_np[:, 1:]), 0.0)


def _body_particle_contact_damping_is_absolute(test, device):
    """Changing contact stiffness should not change the damping contribution."""
    with wp.ScopedDevice(device):
        particle_radius = wp.array([0.1], dtype=float, device=device)
        shape_material_mu = wp.array([0.0], dtype=float, device=device)
        shape_body = wp.array([-1], dtype=wp.int32, device=device)
        body_q = wp.zeros(0, dtype=wp.transform, device=device)
        body_q_prev = wp.zeros(0, dtype=wp.transform, device=device)
        body_qd = wp.zeros(0, dtype=wp.spatial_vector, device=device)
        body_com = wp.zeros(0, dtype=wp.vec3, device=device)
        contact_shape = wp.array([0], dtype=wp.int32, device=device)
        contact_body_pos = wp.zeros(1, dtype=wp.vec3, device=device)
        contact_body_vel = wp.zeros(1, dtype=wp.vec3, device=device)
        contact_normal = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3, device=device)
        forces = wp.zeros(4, dtype=wp.vec3, device=device)

        wp.launch(
            _eval_body_particle_contact_damping_kernel,
            dim=4,
            inputs=[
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
                wp.zeros(0, dtype=float, device=device),
            ],
            outputs=[forces],
            device=device,
        )

        force_np = forces.numpy()
        damping_low_ke = force_np[0] - force_np[1]
        damping_high_ke = force_np[2] - force_np[3]
        np.testing.assert_allclose(damping_low_ke, damping_high_ke, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(damping_low_ke, [0.0, 0.0, 2.0], rtol=1.0e-6, atol=1.0e-6)


def _body_particle_contact_gather_damping_is_absolute(test, device):
    """Keep absolute damping independent of stiffness in the production gather kernel."""
    with wp.ScopedDevice(device):
        particle_q = wp.array([[0.0, 0.0, 0.04]] * 4, dtype=wp.vec3, device=device)
        particle_q_prev = wp.array([[0.0, 0.0, 0.05]] * 4, dtype=wp.vec3, device=device)
        particle_radius = wp.array([0.1] * 4, dtype=float, device=device)

        # Single total soft counter; only the particle path is exercised here (records (p, -1, -1)).
        contact_count = wp.array([4], dtype=int, device=device)
        contact_indices = wp.array([[0, -1, -1], [1, -1, -1], [2, -1, -1], [3, -1, -1]], dtype=wp.vec3i, device=device)
        contact_material_ke = wp.array([400.0, 400.0, 100.0, 100.0], dtype=float, device=device)
        contact_material_kd = wp.array([20.0, 0.0, 20.0, 0.0], dtype=float, device=device)
        contact_material_mu = wp.zeros(4, dtype=float, device=device)

        shape_body = wp.array([-1], dtype=int, device=device)
        body_q = wp.zeros(0, dtype=wp.transform, device=device)
        body_q_prev = wp.zeros(0, dtype=wp.transform, device=device)
        body_qd = wp.zeros(0, dtype=wp.spatial_vector, device=device)
        body_com = wp.zeros(0, dtype=wp.vec3, device=device)
        contact_shape = wp.zeros(4, dtype=int, device=device)
        contact_body_pos = wp.zeros(4, dtype=wp.vec3, device=device)
        contact_body_vel = wp.zeros(4, dtype=wp.vec3, device=device)
        contact_normal = wp.array([[0.0, 0.0, 1.0]] * 4, dtype=wp.vec3, device=device)

        forces = wp.zeros(4, dtype=wp.vec3, device=device)
        hessians = wp.zeros(4, dtype=wp.mat33, device=device)

        # Launch the production gather kernel the way SolverVBD does: build the per-particle
        # incidence lists over the active prefix, then gather one color (all four particles here).
        contact_head = wp.full(4, -1, dtype=int, device=device)
        contact_next = wp.empty(3 * 4, dtype=int, device=device)
        wp.launch(
            build_particle_body_contact_adjacency_active,
            dim=4,
            inputs=[contact_indices, contact_count, 4, contact_head, contact_next],
            device=device,
        )
        color_group = wp.array([0, 1, 2, 3], dtype=wp.int32, device=device)
        wp.launch(
            gather_particle_body_contact_force_and_hessian,
            dim=4,
            block_dim=_PARTICLE_CONTACT_GATHER_BLOCK_DIM,
            inputs=[
                0.1,
                color_group,
                particle_q_prev,
                particle_q,
                0.01,
                False,  # quadratic rigid-soft normal law
                particle_radius,
                contact_indices,
                contact_head,
                contact_next,
                contact_material_ke,
                contact_material_kd,
                contact_material_mu,
                shape_body,
                body_q,
                body_q_prev,
                body_qd,
                body_com,
                contact_shape,
                contact_body_pos,
                contact_body_vel,
                contact_normal,
                wp.zeros(0, dtype=float, device=device),
                wp.zeros(4, dtype=wp.vec3, device=device),  # barycentric (unused on the particle path)
                _SoftContactFilterData(),
            ],
            outputs=[forces, hessians],
            device=device,
        )

        force_np = forces.numpy()
        damping_high_stiffness = force_np[0] - force_np[1]
        damping_low_stiffness = force_np[2] - force_np[3]
        np.testing.assert_allclose(damping_high_stiffness, damping_low_stiffness, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(damping_low_stiffness, [0.0, 0.0, 2.0], rtol=1.0e-6, atol=1.0e-6)


def _make_particle_contact_gather_data(device, capacity=17, boundary=5, particle_count=6):
    particle_q = wp.array(
        [[0.03 * i, 0.02 * (i % 2), 0.04] for i in range(particle_count)],
        dtype=wp.vec3,
        device=device,
    )
    particle_q_prev = wp.array(
        [[0.03 * i, 0.02 * (i % 2), 0.05] for i in range(particle_count)],
        dtype=wp.vec3,
        device=device,
    )
    particle_colors = wp.array([i % 3 for i in range(particle_count)], dtype=int, device=device)
    color_groups = [
        wp.array([i for i in range(particle_count) if i % 3 == color], dtype=wp.int32, device=device)
        for color in range(3)
    ]

    indices = []
    barycentric = []
    for contact_index in range(capacity):
        p0 = contact_index % particle_count
        if contact_index % 3 == 0:
            indices.append([p0, -1, -1])
            barycentric.append([1.0, 0.0, 0.0])
        elif contact_index % 3 == 1:
            indices.append([p0, (p0 + 1) % particle_count, -1])
            barycentric.append([0.4, 0.6, 0.0])
        else:
            # Duplicate p0 deliberately: both incidence contributions must be retained.
            indices.append([p0, (p0 + 1) % particle_count, p0])
            barycentric.append([0.2, 0.3, 0.5])

    contact_indices = wp.array(indices, dtype=wp.vec3i, device=device)
    contact_barycentric = wp.array(barycentric, dtype=wp.vec3, device=device)
    return {
        "capacity": capacity,
        "boundary": boundary,
        "particle_count": particle_count,
        "particle_q": particle_q,
        "particle_q_prev": particle_q_prev,
        "particle_colors": particle_colors,
        "particle_radius": wp.full(particle_count, 0.1, dtype=float, device=device),
        "color_groups": color_groups,
        "contact_indices": contact_indices,
        "contact_material_ke": wp.array([100.0 + i for i in range(capacity)], dtype=float, device=device),
        "contact_material_kd": wp.full(capacity, 3.0, dtype=float, device=device),
        "contact_material_mu": wp.zeros(capacity, dtype=float, device=device),
        "shape_body": wp.array([-1], dtype=int, device=device),
        "body_q": wp.zeros(0, dtype=wp.transform, device=device),
        "body_q_prev": wp.zeros(0, dtype=wp.transform, device=device),
        "body_qd": wp.zeros(0, dtype=wp.spatial_vector, device=device),
        "body_com": wp.zeros(0, dtype=wp.vec3, device=device),
        "contact_shape": wp.zeros(capacity, dtype=int, device=device),
        "contact_body_pos": wp.zeros(capacity, dtype=wp.vec3, device=device),
        "contact_body_vel": wp.zeros(capacity, dtype=wp.vec3, device=device),
        "contact_normal": wp.array([[0.0, 0.0, 1.0]] * capacity, dtype=wp.vec3, device=device),
        "shape_margin": wp.zeros(0, dtype=float, device=device),
        "contact_barycentric": contact_barycentric,
    }


def _particle_contact_gather_material_inputs(data):
    return [
        data["contact_material_ke"],
        data["contact_material_kd"],
        data["contact_material_mu"],
        data["shape_body"],
        data["body_q"],
        data["body_q_prev"],
        data["body_qd"],
        data["body_com"],
        data["contact_shape"],
        data["contact_body_pos"],
        data["contact_body_vel"],
        data["contact_normal"],
        data["shape_margin"],
        data["contact_barycentric"],
    ]


def _launch_particle_contact_gather(data, contact_count, contact_head, contact_next, forces, hessians, device):
    wp.launch(
        build_particle_body_contact_adjacency_active,
        dim=data["capacity"],
        inputs=[
            data["contact_indices"],
            contact_count,
            data["capacity"],
            contact_head,
            contact_next,
        ],
        device=device,
    )
    for color_group in data["color_groups"]:
        wp.launch(
            gather_particle_body_contact_force_and_hessian,
            dim=color_group.size,
            block_dim=_PARTICLE_CONTACT_GATHER_BLOCK_DIM,
            inputs=[
                0.01,
                color_group,
                data["particle_q_prev"],
                data["particle_q"],
                1.0,
                False,  # rigid_body_particle_contact_use_log_barrier
                data["particle_radius"],
                data["contact_indices"],
                contact_head,
                contact_next,
                *_particle_contact_gather_material_inputs(data),
                _SoftContactFilterData(),
            ],
            outputs=[forces, hessians],
            device=device,
        )


def _particle_contact_gather_order_pinned(test, device):
    """Produce identical gather sums for any chain permutation with the same membership.

    The adjacency build's atomic insertions make chain order scheduling-dependent; the gather's
    ascending-node-id consumption must erase that. Reversing every per-particle chain is one such
    permutation, so a regression to plain chain-order walking fails this test.
    """
    with wp.ScopedDevice(device):
        data = _make_particle_contact_gather_data(device)
        capacity = data["capacity"]
        n = data["particle_count"]
        contact_count = wp.array([capacity], dtype=int, device=device)
        head = wp.full(n, -1, dtype=wp.int32, device=device)
        nxt = wp.empty(3 * capacity, dtype=wp.int32, device=device)
        forces = wp.zeros(n, dtype=wp.vec3, device=device)
        hessians = wp.zeros(n, dtype=wp.mat33, device=device)
        _launch_particle_contact_gather(data, contact_count, head, nxt, forces, hessians, device)

        # Reverse every chain on the host: same membership, opposite link order.
        head_np = head.numpy()
        next_np = nxt.numpy()
        rev_head = np.full_like(head_np, -1)
        rev_next = next_np.copy()
        for particle in range(n):
            chain = []
            node = head_np[particle]
            while node >= 0:
                chain.append(node)
                node = next_np[node]
            chain.reverse()
            if chain:
                rev_head[particle] = chain[0]
                for i, node in enumerate(chain):
                    rev_next[node] = chain[i + 1] if i + 1 < len(chain) else -1
        rev_head_wp = wp.array(rev_head, dtype=wp.int32, device=device)
        rev_next_wp = wp.array(rev_next, dtype=wp.int32, device=device)
        forces_rev = wp.zeros(n, dtype=wp.vec3, device=device)
        hessians_rev = wp.zeros(n, dtype=wp.mat33, device=device)
        for color_group in data["color_groups"]:
            wp.launch(
                gather_particle_body_contact_force_and_hessian,
                dim=color_group.size,
                block_dim=_PARTICLE_CONTACT_GATHER_BLOCK_DIM,
                inputs=[
                    0.01,
                    color_group,
                    data["particle_q_prev"],
                    data["particle_q"],
                    1.0,
                    False,  # rigid_body_particle_contact_use_log_barrier
                    data["particle_radius"],
                    data["contact_indices"],
                    rev_head_wp,
                    rev_next_wp,
                    *_particle_contact_gather_material_inputs(data),
                    _SoftContactFilterData(),
                ],
                outputs=[forces_rev, hessians_rev],
                device=device,
            )

        np.testing.assert_array_equal(forces.numpy().view(np.uint32), forces_rev.numpy().view(np.uint32))
        np.testing.assert_array_equal(hessians.numpy().view(np.uint32), hessians_rev.numpy().view(np.uint32))


def _particle_contact_adjacency_follows_swapped_contacts(test, device):
    """Rebuild the contact adjacency from whichever contacts buffer each step consumes.

    Steps with buffer A, an empty equal-capacity buffer B, then A again; the adjacency must track
    the passed buffer each time, including through the zero-contact intermediate.
    """
    with wp.ScopedDevice(device):
        model, _vertices = _build_edge_over_post(device)
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_gap=0.1,
            enable_rigid_soft_full_surface_contact=True,
        )
        contacts_a = pipeline.contacts()
        contacts_b = pipeline.contacts()  # same capacity, never collided: zero contacts
        state_in = model.state()
        state_out = model.state()
        pipeline.collide(state_in, contacts_a)
        test.assertGreater(int(contacts_a.soft_contact_count.numpy()[0]), 0)

        solver = newton.solvers.SolverVBD(model, iterations=1, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        solver.step(state_in, state_out, None, contacts_a, 1.0 / 120.0)
        members_a = solver._particle_contact_head.numpy() >= 0
        test.assertTrue(np.any(members_a))

        solver.step(state_in, state_out, None, contacts_b, 1.0 / 120.0)
        test.assertTrue(np.all(solver._particle_contact_head.numpy() == -1))

        solver.step(state_in, state_out, None, contacts_a, 1.0 / 120.0)
        # Chain fronts are insertion-racy; membership per particle is the stable invariant.
        np.testing.assert_array_equal(solver._particle_contact_head.numpy() >= 0, members_a)


def _particle_contact_gather_matches_legacy(test, device):
    """Linked particle incidence lists match the legacy mixed-record contact scatter."""
    with wp.ScopedDevice(device):
        data = _make_particle_contact_gather_data(device)
        capacity = data["capacity"]
        boundary = data["boundary"]
        particle_count = data["particle_count"]
        particle_q = data["particle_q"]
        particle_q_prev = data["particle_q_prev"]
        particle_colors = data["particle_colors"]
        particle_radius = data["particle_radius"]
        contact_indices = data["contact_indices"]
        common_material_inputs = _particle_contact_gather_material_inputs(data)

        for raw_count in (0, 1, boundary - 1, boundary, boundary + 1, capacity, capacity + 2):
            contact_count = wp.array([raw_count], dtype=int, device=device)
            contact_head = wp.full(particle_count, -1, dtype=int, device=device)
            contact_next = wp.empty(3 * capacity, dtype=int, device=device)
            legacy_forces = wp.zeros(particle_count, dtype=wp.vec3, device=device)
            legacy_hessians = wp.zeros(particle_count, dtype=wp.mat33, device=device)
            gather_forces = wp.zeros_like(legacy_forces)
            gather_hessians = wp.zeros_like(legacy_hessians)
            for current_color, _color_group in enumerate(data["color_groups"]):
                wp.launch(
                    accumulate_particle_body_contact_force_and_hessian,
                    dim=capacity,
                    inputs=[
                        0.01,
                        current_color,
                        particle_q_prev,
                        particle_q,
                        particle_colors,
                        1.0,
                        particle_radius,
                        contact_indices,
                        contact_count,
                        capacity,
                        common_material_inputs[0],
                        *common_material_inputs[1:],
                        False,  # use_log_barrier
                    ],
                    outputs=[legacy_forces, legacy_hessians],
                    device=device,
                )
            _launch_particle_contact_gather(
                data, contact_count, contact_head, contact_next, gather_forces, gather_hessians, device
            )

            with test.subTest(raw_count=raw_count):
                np.testing.assert_allclose(gather_forces.numpy(), legacy_forces.numpy(), rtol=1.0e-5, atol=1.0e-6)
                np.testing.assert_allclose(gather_hessians.numpy(), legacy_hessians.numpy(), rtol=1.0e-5, atol=1.0e-6)


def _particle_contact_gather_capture_replays_device_count(test, device):
    """A captured adjacency build and gather must consume a changing device-side count."""
    with wp.ScopedDevice(device):
        data = _make_particle_contact_gather_data(device)
        capacity = data["capacity"]
        particle_count = data["particle_count"]
        raw_count = wp.zeros(1, dtype=int, device=device)
        contact_count = wp.zeros(1, dtype=int, device=device)
        contact_head = wp.full(particle_count, -1, dtype=int, device=device)
        contact_next = wp.empty(3 * capacity, dtype=int, device=device)
        forces = wp.zeros(particle_count, dtype=wp.vec3, device=device)
        hessians = wp.zeros(particle_count, dtype=wp.mat33, device=device)

        wp.launch(
            _prepare_particle_contact_gather_replay,
            dim=particle_count,
            inputs=[raw_count, contact_count, contact_head, forces, hessians],
            device=device,
        )
        _launch_particle_contact_gather(data, contact_count, contact_head, contact_next, forces, hessians, device)
        wp.synchronize_device(device)

        with wp.ScopedCapture(device=device) as capture:
            wp.launch(
                _prepare_particle_contact_gather_replay,
                dim=particle_count,
                inputs=[raw_count, contact_count, contact_head, forces, hessians],
                device=device,
            )
            _launch_particle_contact_gather(data, contact_count, contact_head, contact_next, forces, hessians, device)
        graph = capture.graph
        test.assertIsNotNone(graph)

        for replay_count in (0, data["boundary"] + 1, capacity + 2, 1):
            reference_count = wp.array([replay_count], dtype=int, device=device)
            reference_head = wp.full(particle_count, -1, dtype=int, device=device)
            reference_next = wp.empty(3 * capacity, dtype=int, device=device)
            reference_forces = wp.zeros_like(forces)
            reference_hessians = wp.zeros_like(hessians)
            _launch_particle_contact_gather(
                data,
                reference_count,
                reference_head,
                reference_next,
                reference_forces,
                reference_hessians,
                device,
            )

            raw_count.assign([replay_count])
            wp.capture_launch(graph)
            with test.subTest(replay_count=replay_count):
                test.assertEqual(int(contact_count.numpy()[0]), replay_count)
                np.testing.assert_allclose(forces.numpy(), reference_forces.numpy(), rtol=1.0e-5, atol=1.0e-6)
                np.testing.assert_allclose(hessians.numpy(), reference_hessians.numpy(), rtol=1.0e-5, atol=1.0e-6)


def _particle_contact_gather_solver_step_dispatch_and_capture(test, device):
    """Exercise production gather dispatch, capture replay, and repeated-step consistency."""
    with wp.ScopedDevice(device):
        model, _vertices = _build_edge_over_post(device)
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_gap=0.1,
            enable_rigid_soft_full_surface_contact=True,
        )
        contacts = pipeline.contacts()
        state_in = model.state()
        state_out = model.state()
        pipeline.collide(state_in, contacts)
        active_count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        test.assertGreater(active_count, 0)

        solver = newton.solvers.SolverVBD(model, iterations=1, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        solver.step(state_in, state_out, None, contacts, 1.0 / 120.0)
        test.assertTrue(solver._particle_contact_adjacency_initialized)

        raw_count = wp.array([active_count], dtype=int, device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.launch(
                _prepare_particle_contact_gather_replay,
                dim=model.particle_count,
                inputs=[
                    raw_count,
                    contacts.soft_contact_count,
                    solver._particle_contact_head,
                    solver.particle_forces,
                    solver.particle_hessians,
                ],
                device=device,
            )
            solver.step(state_in, state_out, None, contacts, 1.0 / 120.0)
        graph = capture.graph
        test.assertIsNotNone(graph)

        for replay_count in (0, active_count):
            raw_count.assign([replay_count])
            wp.capture_launch(graph)
            head = solver._particle_contact_head.numpy()
            with test.subTest(replay_count=replay_count):
                test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), replay_count)
                if replay_count == 0:
                    test.assertTrue(np.all(head == -1))
                else:
                    test.assertTrue(np.any(head >= 0))
                test.assertTrue(np.all(np.isfinite(state_out.particle_q.numpy())))

        # Repeated identical steps on the same contact buffer must produce identical results.
        deterministic_solver = newton.solvers.SolverVBD(
            model,
            iterations=1,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
        test.assertEqual(deterministic_solver._particle_contact_head.shape[0], model.particle_count)
        contacts.soft_contact_count.assign([active_count])
        results = []
        for _ in range(2):
            state_a = model.state()
            state_b = model.state()
            deterministic_solver._particle_contact_adjacency_initialized = False
            deterministic_solver.step(state_a, state_b, None, contacts, 1.0 / 120.0)
            results.append(state_b.particle_q.numpy().copy())
        np.testing.assert_array_equal(results[0], results[1])


def _launch_particle_contact_scatter(data, contact_count, worker_count, forces, hessians, device):
    for current_color, _color_group in enumerate(data["color_groups"]):
        wp.launch(
            scatter_particle_body_contact_force_and_hessian,
            dim=worker_count,
            inputs=[
                0.01,
                current_color,
                data["particle_q_prev"],
                data["particle_q"],
                data["particle_colors"],
                1.0,
                False,  # rigid_body_particle_contact_use_log_barrier
                data["particle_radius"],
                data["contact_indices"],
                contact_count,
                _SoftContactFilterData(),
                data["capacity"],
                worker_count,
                *_particle_contact_gather_material_inputs(data),
            ],
            outputs=[forces, hessians],
            device=device,
        )


def _particle_contact_scatter_matches_gather(test, device):
    """Per-record accumulation over the active prefix matches the per-particle gather for any worker grid."""
    with wp.ScopedDevice(device):
        data = _make_particle_contact_gather_data(device)
        capacity = data["capacity"]
        boundary = data["boundary"]
        particle_count = data["particle_count"]

        for raw_count in (0, 1, boundary - 1, boundary, boundary + 1, capacity, capacity + 2):
            contact_count = wp.array([raw_count], dtype=int, device=device)
            contact_head = wp.full(particle_count, -1, dtype=int, device=device)
            contact_next = wp.empty(3 * capacity, dtype=int, device=device)
            gather_forces = wp.zeros(particle_count, dtype=wp.vec3, device=device)
            gather_hessians = wp.zeros(particle_count, dtype=wp.mat33, device=device)
            _launch_particle_contact_gather(
                data, contact_count, contact_head, contact_next, gather_forces, gather_hessians, device
            )
            if raw_count > 0:
                test.assertTrue(np.any(gather_forces.numpy() != 0.0))

            # Worker grids smaller than the record count exercise the grid stride.
            for worker_count in (1, 4, capacity):
                forces = wp.zeros_like(gather_forces)
                hessians = wp.zeros_like(gather_hessians)
                _launch_particle_contact_scatter(data, contact_count, worker_count, forces, hessians, device)
                with test.subTest(raw_count=raw_count, worker_count=worker_count):
                    np.testing.assert_allclose(forces.numpy(), gather_forces.numpy(), rtol=1.0e-5, atol=1.0e-6)
                    np.testing.assert_allclose(hessians.numpy(), gather_hessians.numpy(), rtol=1.0e-5, atol=1.0e-6)


def _particle_contact_scatter_capture_replays_device_count(test, device):
    """A captured per-record accumulation must consume a changing device-side count."""
    with wp.ScopedDevice(device):
        data = _make_particle_contact_gather_data(device)
        capacity = data["capacity"]
        particle_count = data["particle_count"]
        worker_count = 4
        raw_count = wp.zeros(1, dtype=int, device=device)
        contact_count = wp.zeros(1, dtype=int, device=device)
        unused_head = wp.full(particle_count, -1, dtype=int, device=device)
        forces = wp.zeros(particle_count, dtype=wp.vec3, device=device)
        hessians = wp.zeros(particle_count, dtype=wp.mat33, device=device)

        wp.launch(
            _prepare_particle_contact_gather_replay,
            dim=particle_count,
            inputs=[raw_count, contact_count, unused_head, forces, hessians],
            device=device,
        )
        _launch_particle_contact_scatter(data, contact_count, worker_count, forces, hessians, device)
        wp.synchronize_device(device)

        with wp.ScopedCapture(device=device) as capture:
            wp.launch(
                _prepare_particle_contact_gather_replay,
                dim=particle_count,
                inputs=[raw_count, contact_count, unused_head, forces, hessians],
                device=device,
            )
            _launch_particle_contact_scatter(data, contact_count, worker_count, forces, hessians, device)
        graph = capture.graph
        test.assertIsNotNone(graph)

        for replay_count in (0, data["boundary"] + 1, capacity + 2, 1):
            reference_count = wp.array([replay_count], dtype=int, device=device)
            reference_forces = wp.zeros_like(forces)
            reference_hessians = wp.zeros_like(hessians)
            _launch_particle_contact_scatter(
                data, reference_count, worker_count, reference_forces, reference_hessians, device
            )

            raw_count.assign([replay_count])
            wp.capture_launch(graph)
            with test.subTest(replay_count=replay_count):
                test.assertEqual(int(contact_count.numpy()[0]), replay_count)
                np.testing.assert_allclose(forces.numpy(), reference_forces.numpy(), rtol=1.0e-5, atol=1.0e-6)
                np.testing.assert_allclose(hessians.numpy(), reference_hessians.numpy(), rtol=1.0e-5, atol=1.0e-6)


def _particle_contact_scatter_solver_step_dispatch(test, device):
    """The default mode accumulates per record without building the incidence lists; deterministic mode gathers."""
    with wp.ScopedDevice(device):
        model, _vertices = _build_edge_over_post(device)
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="nxn",
            soft_contact_gap=0.1,
            enable_rigid_soft_full_surface_contact=True,
        )
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)
        test.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)

        default_solver = newton.solvers.SolverVBD(
            model, iterations=1, deterministic=wp.DeterministicMode.NOT_GUARANTEED
        )
        gather_solver = newton.solvers.SolverVBD(model, iterations=1, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        test.assertFalse(default_solver._particle_contact_use_gather)
        test.assertTrue(gather_solver._particle_contact_use_gather)

        # step() writes the truncated iterate back into state_in, so each solver gets its own copy.
        out_default = model.state()
        out_gather = model.state()
        default_solver.step(model.state(), out_default, None, contacts, 1.0 / 120.0)
        gather_solver.step(model.state(), out_gather, None, contacts, 1.0 / 120.0)

        test.assertGreater(default_solver._particle_contact_worker_count, 0)
        test.assertLessEqual(default_solver._particle_contact_worker_count, contacts.soft_contact_max)
        # The default path never builds the per-particle incidence lists; the gather path does.
        test.assertTrue(np.all(default_solver._particle_contact_head.numpy() == -1))
        test.assertTrue(np.any(gather_solver._particle_contact_head.numpy() >= 0))
        np.testing.assert_allclose(
            out_default.particle_q.numpy(), out_gather.particle_q.numpy(), rtol=1.0e-5, atol=1.0e-6
        )
        np.testing.assert_allclose(
            out_default.particle_qd.numpy(), out_gather.particle_qd.numpy(), rtol=1.0e-4, atol=1.0e-5
        )

        if device.is_cuda:
            # Captured steps must follow a changing device-side count without host involvement.
            active_count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
            raw_count = wp.array([active_count], dtype=int, device=device)
            state_in = model.state()
            with wp.ScopedCapture(device=device) as capture:
                wp.launch(
                    _prepare_particle_contact_gather_replay,
                    dim=model.particle_count,
                    inputs=[
                        raw_count,
                        contacts.soft_contact_count,
                        default_solver._particle_contact_head,
                        default_solver.particle_forces,
                        default_solver.particle_hessians,
                    ],
                    device=device,
                )
                default_solver.step(state_in, out_default, None, contacts, 1.0 / 120.0)
            for replay_count in (0, active_count):
                raw_count.assign([replay_count])
                wp.capture_launch(capture.graph)
                with test.subTest(replay_count=replay_count):
                    test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), replay_count)
                    test.assertTrue(np.all(np.isfinite(out_default.particle_q.numpy())))


def _body_body_contact_damping_ignores_rho(test, device):
    """At the converged elastic multiplier, the reported damping force is independent of the ALM metric."""
    with wp.ScopedDevice(device):
        contact_count = wp.array([4], dtype=int, device=device)
        shape0 = wp.zeros(4, dtype=int, device=device)
        shape1 = wp.ones(4, dtype=int, device=device)
        point0 = wp.zeros(4, dtype=wp.vec3, device=device)
        point1 = wp.zeros(4, dtype=wp.vec3, device=device)
        surface_velocity = wp.zeros(4, dtype=wp.vec3, device=device)
        offset0 = wp.zeros(4, dtype=wp.vec3, device=device)
        offset1 = wp.zeros(4, dtype=wp.vec3, device=device)
        normal = wp.array([[0.0, 0.0, 1.0]] * 4, dtype=wp.vec3, device=device)
        margin0 = wp.array([0.1] * 4, dtype=float, device=device)
        margin1 = wp.zeros(4, dtype=float, device=device)

        shape_body = wp.array([-1, 0], dtype=wp.int32, device=device)
        body_q = wp.array(
            [wp.transform(wp.vec3(0.0, 0.0, 0.04), wp.quat_identity())], dtype=wp.transform, device=device
        )
        body_q_prev = wp.array(
            [wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())], dtype=wp.transform, device=device
        )
        body_com = wp.zeros(1, dtype=wp.vec3, device=device)

        contact_normal_rho = wp.array([400.0, 400.0, 100.0, 100.0], dtype=float, device=device)
        material_ke = wp.array([100.0] * 4, dtype=float, device=device)
        material_kd = wp.array([20.0, 0.0, 20.0, 0.0], dtype=float, device=device)
        start_compression = wp.full(4, 0.05, dtype=float, device=device)
        material_mu = wp.zeros(4, dtype=wp.vec3, device=device)
        contact_tangent_rho = wp.zeros(4, dtype=wp.mat22, device=device)
        # The elastic multiplier at the final compression is 100 N/m * (0.10 - 0.04) m.
        contact_lambda = wp.full(4, wp.vec3(0.0, 0.0, 6.0), dtype=wp.vec3, device=device)
        contact_c0 = wp.zeros(4, dtype=wp.vec4, device=device)

        body0 = wp.empty(4, dtype=wp.int32, device=device)
        body1 = wp.empty(4, dtype=wp.int32, device=device)
        point0_world = wp.empty(4, dtype=wp.vec3, device=device)
        point1_world = wp.empty(4, dtype=wp.vec3, device=device)
        force_on_body1 = wp.empty(4, dtype=wp.vec3, device=device)
        pure_torque_on_body1 = wp.empty(4, dtype=wp.vec3, device=device)

        wp.launch(
            compute_rigid_contact_forces,
            dim=4,
            inputs=[
                0.1,
                contact_count,
                shape0,
                shape1,
                point0,
                point1,
                surface_velocity,
                offset0,
                offset1,
                normal,
                margin0,
                margin1,
                shape_body,
                body_q,
                body_q_prev,
                body_com,
                contact_normal_rho,
                material_ke,
                material_kd,
                start_compression,
                material_mu,
                contact_tangent_rho,
                contact_lambda,
                wp.full(4, 6.0, dtype=float, device=device),
                wp.zeros(4, dtype=wp.vec3, device=device),
                contact_c0,
                MeshRecoveryData(),
                wp.zeros(1, dtype=int, device=device),
                0.95,
            ],
            outputs=[body0, body1, point0_world, point1_world, force_on_body1, pure_torque_on_body1],
            device=device,
        )

        force_np = force_on_body1.numpy()
        damping_high_rho = force_np[0] - force_np[1]
        damping_low_rho = force_np[2] - force_np[3]
        np.testing.assert_allclose(damping_high_rho, damping_low_rho, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(damping_low_rho, [0.0, 0.0, 2.0], rtol=1.0e-6, atol=1.0e-6)


def _body_body_contact_damping_stops_thin_plate(test, device):
    """Stop a fast thin plate on a thin support with damped contacts.

    The 2 mm plate starts 5 mm above the support and would travel about 10 mm in its
    first free step. Damping that initial gap can make the iterates alternate between
    bouncing clear and falling through the support.
    """
    half_thickness = 0.001
    support_top = 0.1
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e5, kd=100.0, mu=0.4, density=2700.0)
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0.0, 0.0, support_top - half_thickness), wp.quat_identity()),
        hx=0.075,
        hy=0.015,
        hz=half_thickness,
        cfg=cfg,
    )
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, support_top + 0.005 + half_thickness), wp.quat_identity())
    )
    builder.add_shape_box(body, hx=0.015, hy=0.075, hz=half_thickness, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)

    def land(scene, solver, plate, history=False, tilt=0.0):
        pipeline = newton.CollisionPipeline(scene, contact_matching="sticky" if history else "disabled")
        contacts = pipeline.contacts()
        state_0, state_1 = scene.state(), scene.state()
        control = scene.control()
        body_qd = state_0.body_qd.numpy()
        body_qd[plate, 2] = -5.0
        state_0.body_qd.assign(body_qd)
        if tilt:
            # Keep the same gap at the lower edge of the 30 mm contact patch.
            pose = state_0.body_q.numpy()
            pose[plate, 2] += 0.015 * math.sin(tilt) + half_thickness * (math.cos(tilt) - 1.0)
            pose[plate, 3:] = (math.sin(tilt / 2.0), 0.0, 0.0, math.cos(tilt / 2.0))
            state_0.body_q.assign(pose)
        lowest = np.inf
        for _ in range(25):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 0.002)
            state_0, state_1 = state_1, state_0
            height = float(state_0.body_q.numpy()[plate, 2])
            test.assertTrue(math.isfinite(height))
            lowest = min(lowest, height)
        return lowest, state_0

    # Full stabilization offsets the constraint value and tests whether damping still starts at geometric touch.
    for alpha, iterations in ((None, 2), (None, 10), (1.0, 2)):
        with test.subTest(alpha=alpha, iterations=iterations):
            if alpha is None:
                solver = newton.solvers.SolverVBD(model, iterations=iterations)
            else:
                with test.assertWarns(newton.NewtonDeprecationWarning):
                    solver = newton.solvers.SolverVBD(model, iterations=iterations, rigid_avbd_contact_alpha=alpha)
            lowest, state_0 = land(model, solver, body)

            # Penetration stays far below the plate thickness, and the plate comes to rest on top.
            test.assertGreater(lowest, support_top + half_thickness - 0.5e-3)
            test.assertLess(abs(float(state_0.body_qd.numpy()[body, 2])), 0.05)
            if alpha is None:
                # Full stabilization keeps the step-start penetration, so only the default resolves it.
                test.assertAlmostEqual(
                    float(state_0.body_q.numpy()[body, 2]), support_top + half_thickness, delta=0.1e-3
                )

    # Two points touch first. The plate should settle without crossing the support.
    solver = newton.solvers.SolverVBD(model, iterations=2)
    lowest, state_0 = land(model, solver, body, tilt=math.radians(2.0))
    test.assertGreater(lowest, support_top + half_thickness - 0.5e-3)
    test.assertLess(abs(float(state_0.body_qd.numpy()[body, 2])), 0.05)

    # A block held by a fixed joint 2 mm beside the plate is close enough for contact rows and never touches
    # the plate. It carries no force, so the 2-sweep landing must not depend on it with or without history.
    def lowest_height(with_block, history):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        # A joint on the immovable support cannot change the plate's landing weight.
        support = builder.add_link(is_kinematic=True)
        builder.add_articulation([builder.add_joint_fixed(-1, support)])
        builder.add_shape_box(
            support,
            xform=wp.transform(wp.vec3(0.0, 0.0, support_top - half_thickness), wp.quat_identity()),
            hx=0.075,
            hy=0.015,
            hz=half_thickness,
            cfg=cfg,
        )
        plate = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, support_top + 0.005 + half_thickness), wp.quat_identity())
        )
        builder.add_shape_box(plate, hx=0.015, hy=0.075, hz=half_thickness, cfg=cfg)
        if with_block:
            pose = wp.transform(wp.vec3(0.015 + 0.002 + 0.01, 0.0, support_top + 0.02), wp.quat_identity())
            block = builder.add_link(xform=pose)
            smooth = newton.ModelBuilder.ShapeConfig(ke=1.0e5, kd=100.0, mu=0.0, density=2500.0)
            builder.add_shape_box(block, hx=0.01, hy=0.04, hz=0.03, cfg=smooth)
            joint = builder.add_joint_fixed(
                parent=-1, child=block, parent_xform=pose, child_xform=wp.transform_identity()
            )
            builder.add_articulation([joint])
        builder.color()
        block_model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(block_model, iterations=2, rigid_contact_history=history)
        lowest, _ = land(block_model, solver, plate, history)
        return lowest

    for history in (False, True):
        with test.subTest(history=history):
            alone = lowest_height(False, history)
            test.assertGreater(alone, support_top + half_thickness - 0.5e-3)
            test.assertAlmostEqual(lowest_height(True, history), alone, delta=5.0e-6)


@wp.kernel
def _seed_recovery_neighbor_pads(
    rec: MeshRecoveryData,
    body_q: wp.array[wp.transform],
    body_id: int,
    initial_depth: float,
):
    rec.generation[0] = 5
    pose_a = wp.transform_identity()
    pose_b = body_q[body_id]
    for idx in range(2):
        key = _pair_key(idx + 1, 3)
        slot, _ = hashtable_insert(key, rec.keys, rec.active_slots, _recovery_probe_limit(rec))
        c = MeshRecoveryContact()
        c.relative_translation = pose_b.p - pose_a.p
        c.rotation0 = pose_a.q
        c.rotation1 = pose_b.q
        c.thickness = 0.01
        c.initial_depth = initial_depth
        c.sweep_radii = wp.vec2(0.05, 0.05)
        rec.contacts[slot] = c


def _body_body_contact_damping_impact_weight_scope(test, device):
    """Keep the impact weight of a landing plate off a plate that rests or slides at two sweeps.

    A weight that acts on every closing contact makes the resting plate hop, because its
    velocity changes sign from step to step, and holds the sliding one, because the contact
    then carries a multiple of the plate's weight.
    """
    half_thickness = 0.001

    def plate_on_plane(slope_deg, mu):
        slope = math.radians(slope_deg)
        builder = newton.ModelBuilder(gravity=(9.81 * math.sin(slope), 0.0, -9.81 * math.cos(slope)))
        cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e5, kd=30.0, mu=mu, density=2700.0)
        builder.add_shape_plane(plane=(0.0, 0.0, 1.0, 0.0), width=0.0, length=0.0, cfg=cfg)
        plate = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, half_thickness), wp.quat_identity()))
        builder.add_shape_box(plate, hx=0.075, hy=0.015, hz=half_thickness, cfg=cfg)
        builder.color()
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(model, iterations=2)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        for _ in range(60):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
        return float(state_0.body_q.numpy()[plate, 0]), float(np.linalg.norm(state_0.body_qd.numpy()[plate, :3]))

    with test.subTest(case="rest"):
        _, rest_speed = plate_on_plane(0.0, 0.5)
        test.assertLess(rest_speed, 5.0e-3)
    with test.subTest(case="slide"):
        # Coulomb sliding covers 0.5 * g * (sin(20 deg) - 0.2 * cos(20 deg)) = 0.756 m in the first second.
        travel, _ = plate_on_plane(20.0, 0.2)
        test.assertGreater(travel, 0.45)
        test.assertLess(travel, 0.85)

    def centered_drop_penetration(hz_body, com_z_offset=0.0):
        support_top = 0.1
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e5, kd=100.0, mu=0.4, density=2700.0)
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, support_top - half_thickness), wp.quat_identity()),
            hx=0.075,
            hy=0.025,
            hz=half_thickness,
            cfg=cfg,
        )
        hx_b, hy_b = (0.015, 0.075) if com_z_offset != 0.0 else (0.025, 0.025)
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, support_top + 0.005 + hz_body), wp.quat_identity())
        )
        builder.add_shape_box(body, hx=hx_b, hy=hy_b, hz=hz_body, cfg=cfg)
        if com_z_offset != 0.0:
            builder.body_com[body] = wp.vec3(0.0, 0.0, com_z_offset)
        builder.color()
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(model, iterations=2)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        qd = state_0.body_qd.numpy()
        qd[body, 2] = -5.0
        state_0.body_qd.assign(qd)
        deepest = -np.inf
        for _ in range(25):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, 0.002)
            state_0, state_1 = state_1, state_0
            pose = state_0.body_q.numpy()[body]
            test.assertTrue(np.isfinite(pose).all(), "Drop pose must remain finite")
            test.assertTrue(np.isfinite(state_0.body_qd.numpy()[body]).all(), "Drop velocity must remain finite")
            deepest = max(deepest, support_top - (float(pose[2]) - hz_body))
        return deepest

    with test.subTest(case="thick_box"):
        test.assertLess(centered_drop_penetration(0.006), 0.5e-3)
    with test.subTest(case="com_offset"):
        test.assertLess(centered_drop_penetration(half_thickness, com_z_offset=-0.015), 0.5e-3)

    def pad_impact(neighbor_ke, recovery_depth=None):
        mass, width = 0.01, 0.02
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

        def pad_cfg(ke_val, kd_val):
            return newton.ModelBuilder.ShapeConfig(ke=ke_val, kd=kd_val, mu=0.0, density=0.0, margin=0.0, gap=0.004)

        pads = [(0.0, 2.0e5, 200.0)]
        if neighbor_ke is not None:
            pads.extend((x_pos, neighbor_ke, 0.0) for x_pos in (-0.01, 0.01))
        for x_pos, ke_val, kd_val in pads:
            builder.add_shape_sphere(
                -1,
                radius=0.003,
                xform=wp.transform(wp.vec3(x_pos, 0.0, -0.003), wp.quat_identity()),
                cfg=pad_cfg(ke_val, kd_val),
            )
        inertia = np.diag([width**2 + half_thickness**2, width**2 + half_thickness**2, 2.0 * width**2]) * (mass / 3.0)
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, half_thickness + 0.001), wp.quat_identity()),
            mass=mass,
            inertia=wp.mat33(inertia),
            lock_inertia=True,
        )
        builder.add_shape_box(body, hx=width, hy=width, hz=half_thickness, cfg=pad_cfg(0.0, 0.0))
        builder.body_qd[body] = (0.0, 0.0, -1.0, 0.0, 0.0, 0.0)
        builder.color()
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(model, iterations=2, rigid_contact_history=False)
        pipeline = newton.CollisionPipeline(model, contact_matching="disabled")
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        pipeline.collide(state_0, contacts)
        if recovery_depth is not None:
            contacts.contact_generation.assign(np.array([5], dtype=np.int32))
            rec = allocate_mesh_recovery(16, device=device, deterministic=True)
            wp.launch(
                _seed_recovery_neighbor_pads,
                dim=1,
                inputs=[rec, state_0.body_q, body, recovery_depth],
                device=device,
            )
            contacts._mesh_recovery_contacts = rec
        solver.step(state_0, state_1, model.control(), contacts, 0.002)
        cnt = int(contacts.rigid_contact_count.numpy()[0])
        s0_arr = contacts.rigid_contact_shape0.numpy()[:cnt]
        s1_arr = contacts.rigid_contact_shape1.numpy()[:cnt]
        live = next(idx for idx in range(cnt) if s0_arr[idx] == 0 or s1_arr[idx] == 0)
        return float(solver.body_body_contact_normal_rho.numpy()[live]), float(state_1.body_qd.numpy()[body, 2])

    ref_rho, ref_vz = pad_impact(None)
    for label, nke, rdepth in (
        ("disabled_pad", 0.0, None),
        ("ultrasoft_pad", 0.02, None),
        ("stale_recovery_pad", 2.0e5, 0.0),
        ("active_recovery_pad", 2.0e5, 0.002),
    ):
        with test.subTest(case=label):
            got_rho, got_vz = pad_impact(nke, recovery_depth=rdepth)
            test.assertAlmostEqual(got_rho, ref_rho, delta=1.0e-3)
            if rdepth is None or rdepth == 0.0:
                test.assertAlmostEqual(got_vz, ref_vz, delta=1.0e-4)


def _body_body_contact_damping_lands_spinning_box(test, device):
    """Land a light spinning box on the ground with damped contacts without gaining energy.

    A contact weight far above the body's inertial stiffness makes the body solve alternate between
    contact sets when the box lands on an edge, and the box passes through the ground and leaves it
    faster than it arrived. Contacts store energy and dampers remove it, so the box's height plus
    its kinetic energy over its weight never exceeds the start value.
    """
    half, mass, gravity = 0.02, 0.05, 9.81
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
    cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e5, kd=1000.0, mu=0.5, density=mass / (8.0 * half**3))
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, half + 0.005), wp.quat_identity()))
    builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=10)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    body_qd = state_0.body_qd.numpy()
    body_qd[body, 2] = -3.0
    body_qd[body, 3] = 5.0
    state_0.body_qd.assign(body_qd)
    inertia = float(np.trace(model.body_inertia.numpy()[body])) / 3.0

    def sample_energy_and_corner(state):
        q = state.body_q.numpy()[body]
        qd = state.body_qd.numpy()[body]
        kinetic = 0.5 * mass * float(qd[:3] @ qd[:3]) + 0.5 * inertia * float(qd[3:6] @ qd[3:6])
        rotation = np.array(wp.quat_to_matrix(wp.quat(*[float(x) for x in q[3:7]]))).reshape(3, 3)
        corner_z = float(q[2]) - half * float(np.abs(rotation[2]).sum())
        return float(q[2]) + kinetic / (mass * gravity), corner_z

    start, _ = sample_energy_and_corner(state_0)
    peak, lowest = -np.inf, np.inf
    for _ in range(60):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
        e_h, c_z = sample_energy_and_corner(state_0)
        peak = max(peak, e_h)
        lowest = min(lowest, c_z)

    test.assertLess(peak, start + 1.0e-3)
    # A single undamped contact spring of this stiffness stops the box within 2.2 mm.
    test.assertGreater(lowest, -2.5e-3)
    qd_end = state_0.body_qd.numpy()[body]
    test.assertLess(float(np.linalg.norm(qd_end[:3])), 0.02)
    test.assertLess(float(np.linalg.norm(qd_end[3:6])), 0.25)


def _rigid_contact_history_light_slider_stack_stays_down(test, device):
    """Keep a light slider stack with contact history from rising.

    Three spheres on vertical sliders (0.1, 0.1 and 3 kg) start 0.5 mm apart and settle. A sweep
    that closes a contact would raise its multiplier before any body solve has answered it, and
    with contact history that multiplier is kept: the light spheres leave upward.

    A stiffer stack (0.05, 2 and 5 kg, touching, 1e6 N/m, sticky matching, nine iterations)
    rebounds by a fraction of a millimetre after its first step, so its lower contacts start the
    next step open. An open contact counted as no holder, so the weight of the row below fell
    while that row kept its force; a kept force pushes over force / weight, and the stack was thrown
    by metres. The contacts within reach of a row's kept force hold the body too.

    Nothing lifts a passive stack, so no sphere may rise by more than the solve's own rebound.
    """
    radius = 0.1

    def settle(masses, gap, ke, matching, iterations, steps):
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(density=0.0, ke=ke, kd=0.0, mu=0.0, mu_torsional=0.0, mu_rolling=0.0)
        builder.add_ground_plane(cfg=cfg)
        heights = [(2.0 * level + 1.0) * radius + (level + 1) * gap for level in range(len(masses))]
        for height, mass in zip(heights, masses, strict=True):
            xform = wp.transform((0.0, 0.0, height), wp.quat_identity())
            body = builder.add_link(
                xform=xform, mass=mass, inertia=wp.mat33(np.eye(3) * 0.004 * mass), lock_inertia=True
            )
            joint = builder.add_joint_prismatic(
                parent=-1, child=body, parent_xform=xform, child_xform=wp.transform_identity(), axis=(0.0, 0.0, 1.0)
            )
            builder.add_articulation([joint])
            builder.add_shape_sphere(body, radius=radius, cfg=cfg)
        builder.color()
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching=matching)
        solver = newton.solvers.SolverVBD(model, iterations=iterations, rigid_contact_history=True)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        rise = 0.0
        for _ in range(steps):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
            rise = max(rise, float((state_0.body_q.numpy()[:, 2] - np.array(heights)).max()))
        return rise, state_0.body_q.numpy()[:, 2], state_0.body_qd.numpy()[:, 2]

    with test.subTest(case="closing"):
        rise, z_end, vz_end = settle((0.1, 0.1, 3.0), 0.5e-3, 1.0e5, "latest", 10, 60)
        test.assertLess(rise, 1.0e-3)
        test.assertLess(float(np.max(np.abs(vz_end))), 0.02)
        for level, z_val in enumerate(z_end):
            test.assertAlmostEqual(float(z_val), (2.0 * level + 1.0) * radius, delta=2.0e-3)
    with test.subTest(case="loaded"):
        rise, z_end, _vz_end = settle((0.05, 2.0, 5.0), 0.0, 1.0e6, "sticky", 9, 120)
        test.assertLess(rise, 1.0e-3)
        for level, z_val in enumerate(z_end):
            test.assertAlmostEqual(float(z_val), (2.0 * level + 1.0) * radius, delta=1.0e-3)


def _body_particle_contact_damping_lands_particle(test, device):
    """Land a light particle with the default contact damping at any iteration count.

    The damper must stroke only over the penetration gained after touching. Stroking over the free
    flight that closes a step-start gap makes it exceed the stopping force, and an even iteration
    count then ends the step deep in the ground, from where the particle is ejected.
    """
    radius = 0.001
    for iterations in (1, 2):
        with test.subTest(iterations=iterations):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            builder.add_ground_plane()
            builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.006), vel=wp.vec3(0.0, 0.0, -1.0), mass=5.0e-6, radius=radius)
            builder.color()
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverVBD(model, iterations=iterations, particle_enable_self_contact=False)
            pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.005)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            heights = []
            for _ in range(8):
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, 0.002)
                state_0, state_1 = state_1, state_0
                heights.append(float(state_0.particle_q.numpy()[0, 2]))
            test.assertGreater(min(heights), 0.5 * radius)
            test.assertAlmostEqual(heights[-1], radius, delta=0.05 * radius)

    # Verify float32 precision on nanometer touch after a centimeter free-flight step:
    # approach = max(dot(n, du), d - r) avoids cancelling du (~-0.04 m) against prior_gap (~+0.04 m).
    @wp.kernel(module="unique")
    def _eval_shallow_particle_touch(out_vals: wp.array[float]):
        f, h = newton._src.solvers.vbd.rigid_vbd_kernels._compute_body_particle_contact_force(
            0.0009999985,
            0.001,
            wp.vec3(0.0, 0.0, 1.0),
            wp.vec3(0.0, 0.0, -0.04),
            1.0e4,
            1000.0,
            0.0,
            1.0e-4,
            0.00012,
            False,
        )
        out_vals[0] = f[2]
        out_vals[1] = h[2, 2]

    with wp.ScopedDevice(device):
        out_vals = wp.zeros(2, dtype=float, device=device)
        wp.launch(_eval_shallow_particle_touch, dim=1, inputs=[out_vals], device=device)
        got_fz, got_hzz = (float(x) for x in out_vals.numpy())
        pen_f32 = float(np.float32(0.001) - np.float32(0.0009999985))
        expected_hzz = float(np.float32(1.0e4) + np.float32(1000.0) / np.float32(0.00012))
        expected_fz = expected_hzz * pen_f32
        test.assertAlmostEqual(got_fz, expected_fz, places=5)
        np.testing.assert_allclose(got_hzz, expected_hzz, rtol=1.0e-6)


def _contact_conditioning_oblique_stiff_drive_and_overflow_safety(test, device):
    """Check free motion with stiff oblique linear and angular drives
    and overflow-safe elastic-share recovery when ``ke + kd/dt`` overflows float32.
    """

    @wp.kernel(module="unique")
    def _eval_oblique_and_overflow(
        point_local: wp.array[wp.vec3],
        normal: wp.array[wp.vec3],
        shape_body: wp.array[wp.int32],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        inv_mass: wp.array[float],
        inv_inertia: wp.array[wp.mat33],
        h_ll: wp.array[wp.mat33],
        h_al: wp.array[wp.mat33],
        h_aa: wp.array[wp.mat33],
        zeros_i32: wp.array[wp.int32],
        inv_dt_sq: float,
        out: wp.array[float],
    ):
        out[0] = rigid_vbd_kernels._contact_body_conditioning_scale(
            0,
            point_local[0],
            normal[0],
            shape_body,
            body_q,
            body_com,
            inv_mass,
            inv_inertia,
            h_ll,
            h_al,
            h_aa,
            -1,
            normal[0],
            0,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            zeros_i32,
            point_local,
            point_local,
            normal,
            inv_mass,
            inv_mass,
            inv_mass,
            rigid_vbd_kernels.MeshRecoveryData(),
            zeros_i32,
            inv_dt_sq,
            0.0,
        )
        # The mixed coefficients must stay finite even when their sum does not.
        ke, kd, _mu, _torsion, _rolling = rigid_vbd_kernels._average_rigid_contact_material(
            2.0e38, 2.0e38, 0.0, 0.0, 0.0, 2.0e38, 2.0e38, 0.0, 0.0, 0.0, 0
        )
        tot, el, pk = rigid_vbd_kernels._contact_damped_normal_response(1.0e-3, 0.0, ke, kd, 1.0e5, 0.0, 1.0, 1.0e-3)
        out[1] = tot
        out[2] = el
        out[3] = pk

    axis = np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    h_drive = ((2.0**28) * np.outer(axis, axis)).astype(np.float32)
    h_lin_mod = np.eye(3, dtype=np.float32) * 1.0e5
    zero = np.zeros((3, 3), dtype=np.float32)
    pt_diag = 0.1 / math.sqrt(2.0)
    # In the third case w_m * max_h_ll = 27.8 stays on the angular Schur path while float32
    # angular_compliance remains positive yet loses free rotational compliance along (1, -1, 0).
    for point, normal_axis, inv_m, inv_i, inv_dt2, linear_drive, angular_drive, expected_scale, tol in (
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 64.0, 1.0e4, 64.0, h_drive, zero, 2.0, 1.0e-5),
        (
            (0.1, 0.1, 0.0),
            (0.0, 0.0, 1.0),
            64.0,
            1.0e4,
            64.0,
            zero,
            h_drive,
            64.0 / (64.0 + 2 * 0.1**2 * 1.0e4),
            1.0e-5,
        ),
        (
            (pt_diag, pt_diag, 0.0),
            (0.0, 0.0, 1.0),
            1.0,
            250.0,
            3600.0,
            h_lin_mod,
            h_drive,
            1.0 / (1.0 / (3600.0 + 1.0e5) + 0.01 / 14.4),
            1.0e-2,
        ),
    ):
        out = wp.zeros(4, dtype=float, device=device)
        wp.launch(
            _eval_oblique_and_overflow,
            dim=1,
            inputs=[
                wp.array([point], dtype=wp.vec3, device=device),
                wp.array([normal_axis], dtype=wp.vec3, device=device),
                wp.zeros(1, dtype=wp.int32, device=device),
                wp.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=wp.transform, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                wp.array([inv_m], dtype=float, device=device),
                wp.array([np.eye(3, dtype=np.float32) * inv_i], dtype=wp.mat33, device=device),
                wp.array([linear_drive], dtype=wp.mat33, device=device),
                wp.zeros(1, dtype=wp.mat33, device=device),
                wp.array([angular_drive], dtype=wp.mat33, device=device),
                wp.zeros(1, dtype=wp.int32, device=device),
                inv_dt2,
                out,
            ],
            device=device,
        )
        got_scale, got_tot, got_el, got_pk = (float(x) for x in out.numpy())
        test.assertAlmostEqual(got_scale, expected_scale, delta=tol)
        test.assertAlmostEqual(got_tot, 100.0, places=3)
        test.assertAlmostEqual(got_el, 50.0, places=3)
        test.assertAlmostEqual(got_pk, 1.0e5, places=1)


def _rigid_contact_history_disconnected_joint_invariance(test, device):
    """Ensure an unrelated fixed joint elsewhere in the model does not alter free-body contact history."""

    def run_drop(with_disconnected_fixed_joint: bool) -> np.ndarray:
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e5, kd=1000.0, mu=0.5, density=0.05 / (8.0 * 0.02**3))
        builder.add_ground_plane(cfg=cfg)
        rot = wp.quat_from_axis_angle(wp.vec3(math.sqrt(0.5), math.sqrt(0.5), 0.0), math.radians(35.0))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.04), rot))
        builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02, cfg=cfg)
        if with_disconnected_fixed_joint:
            far_xform = wp.transform(wp.vec3(12.0, 0.0, 10.0), wp.quat_identity())
            anchor_body = builder.add_link(xform=far_xform, mass=1.0, inertia=wp.mat33(np.eye(3)))
            j = builder.add_joint_fixed(-1, anchor_body, parent_xform=far_xform)
            builder.add_articulation([j])
        builder.color()
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(model, iterations=5, rigid_contact_history=True)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="sticky")
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        qd = s0.body_qd.numpy()
        qd[body, 2] = -3.0
        qd[body, 3] = 5.0
        s0.body_qd.assign(qd)
        for _ in range(30):
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, None, contacts, 1.0 / 60.0)
            s0, s1 = s1, s0
        return np.concatenate([s0.body_q.numpy()[body], s0.body_qd.numpy()[body]])

    if str(device).startswith("cpu"):
        np.testing.assert_array_equal(run_drop(False), run_drop(True))
    else:
        # Compare angular velocity at the box half-width using the same linear speed tolerance.
        a, b = run_drop(False), run_drop(True)
        np.testing.assert_allclose(a[:-3], b[:-3], rtol=0.0, atol=1.0e-4)
        np.testing.assert_allclose(a[-3:], b[-3:], rtol=0.0, atol=1.0e-4 / 0.02)


def _spring_damping_is_axial(test, device):
    """Spring damping damps length change, not tangential rigid rotation."""
    with wp.ScopedDevice(device):
        theta = 0.1
        pos = wp.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=wp.vec3, device=device)
        pos_anchor = wp.array(
            [
                [0.5 * math.cos(theta), 0.5 * math.sin(theta), 0.0],
                [-0.5 * math.cos(theta), -0.5 * math.sin(theta), 0.0],
            ],
            dtype=wp.vec3,
            device=device,
        )
        spring_indices = wp.array([0, 1], dtype=int, device=device)
        spring_rest_length = wp.array([2.0], dtype=float, device=device)
        spring_stiffness = wp.array([0.0], dtype=float, device=device)
        spring_damping = wp.array([20.0], dtype=float, device=device)
        force = wp.zeros(1, dtype=wp.vec3, device=device)
        hessian = wp.zeros(1, dtype=wp.mat33, device=device)

        wp.launch(
            _eval_spring_damping_kernel,
            dim=1,
            inputs=[pos, pos_anchor, spring_indices, spring_rest_length, spring_stiffness, spring_damping],
            outputs=[force, hessian],
            device=device,
        )

        np.testing.assert_allclose(force.numpy()[0], [0.0, 0.0, 0.0], rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(
            hessian.numpy()[0],
            [[200.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            rtol=1.0e-6,
            atol=1.0e-6,
        )


@wp.kernel
def _eval_bending_hinge_kernel(
    pos: wp.array[wp.vec3],
    pos_anchor: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    edge_rest_angle: wp.array[float],
    edge_rest_length: wp.array[float],
    forces: wp.array[wp.vec3],
    hessians: wp.array[wp.mat33],
):
    hinge, v_order = wp.tid()
    force, hessian = evaluate_dihedral_angle_based_bending_force_hessian(
        hinge, v_order, pos, pos_anchor, edge_indices, edge_rest_angle, edge_rest_length, 1.0, 1.0e-3, 1.0e-3
    )
    forces[4 * hinge + v_order] = force
    hessians[4 * hinge + v_order] = hessian


def _bending_force_is_scale_free(test, device):
    """A folded hinge gets the same bending force at every mesh scale (the energy is stiffness * rest length *
    theta^2 / 2 and d(theta)/dx scales with 1/L), including hinges with sub-millimetre triangles, while a hinge with a
    collapsed triangle, or with a triangle whose height is below 1e-2 times the edge, still gets none (and one just
    above that threshold does)."""
    angle = np.radians(30.0)
    scales = [1.0, 1.0e-2, 1.0e-3, 5.0e-4, 1.0e-4]
    hinges = [
        [[0.0, L * np.cos(angle), L * np.sin(angle)], [0.0, -L, 0.0], [0.0, 0.0, 0.0], [L, 0.0, 0.0]] for L in scales
    ]
    # triangle height 2e-2 times the edge, folded onto the side of the other apex: just above 1e-2 * |e|^2
    hinges.append([[0.5e-3, -2.0e-5, 0.0], [0.0, -1.0e-3, 0.0], [0.0, 0.0, 0.0], [1.0e-3, 0.0, 0.0]])
    hinges.append([[0.5e-3, 0.0, 0.0], [0.0, -1.0e-3, 0.0], [0.0, 0.0, 0.0], [1.0e-3, 0.0, 0.0]])  # collinear
    # triangle height 1e-3 times the edge: a nonzero normal below 1e-2 * |e|^2
    hinges.append([[0.5e-3, 1.0e-6, 0.0], [0.0, -1.0e-3, 0.0], [0.0, 0.0, 0.0], [1.0e-3, 0.0, 0.0]])
    count = len(hinges)
    pos_np = np.array(hinges, dtype=np.float32).reshape(-1, 3)
    with wp.ScopedDevice(device):
        pos = wp.array(pos_np, dtype=wp.vec3)
        forces = wp.zeros(4 * count, dtype=wp.vec3)
        hessians = wp.zeros(4 * count, dtype=wp.mat33)
        wp.launch(
            _eval_bending_hinge_kernel,
            dim=(count, 4),
            inputs=[
                pos,
                pos,
                wp.array(np.arange(4 * count, dtype=np.int32).reshape(-1, 4), dtype=wp.int32),
                wp.zeros(count, dtype=float),
                wp.array([*scales, 1.0e-3, 1.0e-3, 1.0e-3], dtype=float),
            ],
            outputs=[forces, hessians],
        )
        forces_np = forces.numpy().reshape(count, 4, 3).astype(np.float64)
        hessians_np = hessians.numpy().reshape(count, 4, 3, 3).astype(np.float64)

    reference = forces_np[0]
    test.assertGreater(np.linalg.norm(reference[0]), 0.1)
    for i, L in enumerate(scales):
        with test.subTest(scale=L):
            np.testing.assert_allclose(forces_np[i], reference, rtol=0.0, atol=1.0e-3 * np.abs(reference).max())
            np.testing.assert_allclose(
                hessians_np[i] * L, hessians_np[0], rtol=0.0, atol=1.0e-3 * np.abs(hessians_np[0]).max()
            )
    test.assertGreater(np.abs(forces_np[len(scales)]).max(), 0.0)
    test.assertGreater(np.abs(hessians_np[len(scales)]).max(), 0.0)
    np.testing.assert_array_equal(forces_np[-2:], 0.0)
    np.testing.assert_array_equal(hessians_np[-2:], 0.0)


def _bending_damping_handles_degenerate_anchor(test, device):
    """Bending damping skips collapsed previous-step geometry."""
    with wp.ScopedDevice(device):
        pos = wp.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.1],
            ],
            dtype=wp.vec3,
            device=device,
        )
        pos_anchor = wp.zeros(4, dtype=wp.vec3, device=device)
        edge_indices = wp.array([[0, 1, 2, 3]], dtype=wp.int32, ndim=2, device=device)
        edge_rest_angle = wp.array([0.0], dtype=float, device=device)
        edge_rest_length = wp.array([1.0], dtype=float, device=device)
        force_norms = wp.zeros(4, dtype=float, device=device)

        wp.launch(
            _eval_bending_degenerate_anchor_kernel,
            dim=4,
            inputs=[pos, pos_anchor, edge_indices, edge_rest_angle, edge_rest_length],
            outputs=[force_norms],
            device=device,
        )

        force_norms_np = force_norms.numpy()

    test.assertTrue(np.all(np.isfinite(force_norms_np)))
    np.testing.assert_allclose(force_norms_np, np.zeros(4), rtol=0.0, atol=1.0e-6)


def _membrane_area_handles_stretched_triangles(test, device):
    """Compare membrane forces and projected Hessians with a float64 geometric reference."""
    # The first triangle is captured from a failed punch-cloth run. Its float32
    # Gram determinant is negative despite a nonzero cross-product area.
    pos_np = np.array(
        [
            [
                [0.500496149, -0.299742132, 0.314137489],
                [0.508631945, -0.298153758, 0.831121743],
                [0.442254573, -0.311238766, -3.338513374],
            ],
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[0, 0, 0], [1.8, 0.2, -0.1], [0.3, 1.4, 0.2]],
            [[0, 0, 0], [0.7, 0, 0], [0, 0.6, 0]],
            [[0, 0, 0], [1, 2, 3], [2, 4, 6.0001]],
            [[0, 0, 0], [1, 2, 3], [2, 4, 6]],
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[0, 0, 0], [1, 0, 0], [2, 1.0e-12, 0]],
        ],
        dtype=np.float32,
    )
    count = len(pos_np)
    tri_poses_np = np.tile(np.eye(2, dtype=np.float32), (count, 1, 1))
    tri_poses_np[0] *= np.float32(50.00004959106445)
    tri_areas_np = np.full(count, 0.5, dtype=np.float32)
    tri_areas_np[0] = np.float32(0.0001999996165977791)
    with wp.ScopedDevice(device):
        forces = wp.zeros(3 * count, dtype=wp.vec3)
        hessians = wp.zeros(3 * count, dtype=wp.mat33)
        wp.launch(
            _eval_membrane_force_hessian_kernel,
            dim=(count, 3),
            inputs=[
                wp.array(pos_np.reshape(-1, 3), dtype=wp.vec3),
                wp.array(np.arange(3 * count, dtype=np.int32).reshape(-1, 3), dtype=int),
                wp.array(tri_poses_np, dtype=wp.mat22),
                wp.array(tri_areas_np, dtype=float),
            ],
            outputs=[forces, hessians],
        )
        forces_np = forces.numpy().reshape(count, 3, 3)
        hessians_np = hessians.numpy().reshape(count, 3, 3, 3)

    test.assertTrue(np.isfinite(forces_np).all())
    test.assertTrue(np.isfinite(hessians_np).all())
    for face in range(count):
        positions_np = pos_np[face].astype(np.float64)
        pose_np = tri_poses_np[face].astype(np.float64)
        f0, f1 = ((positions_np[1:] - positions_np[0]).T @ pose_np).T
        area_vector_np = np.cross(f0, f1)
        area_ratio = max(np.linalg.norm(area_vector_np), 1.0e-10)
        normal_np = area_vector_np / area_ratio
        mu, lmbd = 1.0e4, 2.0e4  # Lamé -> stable Neo-Hookean parameters.
        s = lmbd * (area_ratio - 1.5)
        coefficients_np = np.array([[-1, -1], [1, 0], [0, 1]]) @ pose_np
        for corner, (a, b) in enumerate(coefficients_np):
            with test.subTest(face=face, corner=corner):
                # dc/dx = -skew(a*f1 - b*f0). Differentiate the geometric area
                # directly; project only its coefficient, as in the production model.
                x, y, z = a * f1 - b * f0
                area_jacobian_np = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
                gradient_np = area_jacobian_np.T @ normal_np
                area_hessian_np = (
                    area_jacobian_np.T @ (np.eye(3) - np.outer(normal_np, normal_np)) @ area_jacobian_np / area_ratio
                )
                force_np = -tri_areas_np[face] * (mu * (a * f0 + b * f1) + s * gradient_np)
                hessian_np = tri_areas_np[face] * (
                    mu * (a * a + b * b) * np.eye(3)
                    + lmbd * np.outer(gradient_np, gradient_np)
                    + max(s, 0.0) * area_hessian_np
                )
                for actual_np, expected_np in (
                    (forces_np[face, corner], force_np),
                    (hessians_np[face, corner], hessian_np),
                ):
                    test.assertLessEqual(
                        np.linalg.norm(actual_np - expected_np),
                        3.0e-4 * max(np.linalg.norm(expected_np), 1.0),
                    )
                eigenvalues_np = np.linalg.eigvalsh(hessians_np[face, corner].astype(np.float64))
                test.assertGreaterEqual(eigenvalues_np.min(), -1.0e-6 * max(eigenvalues_np.max(), 1.0))


def _elastic_damping_ignores_rigid_motion(test, device):
    """Elastic damping should not produce force under fixed-seed rigid rotations."""
    sample_count = 100
    data = _elastic_damping_rigid_motion_data(sample_count=sample_count, seed=17)

    with wp.ScopedDevice(device):
        pos = wp.array(data["pos"], dtype=wp.vec3, device=device)
        pos_anchor = wp.array(data["pos_anchor"], dtype=wp.vec3, device=device)
        spring_indices = wp.array(data["spring_indices"], dtype=int, device=device)
        spring_rest_length = wp.array(data["spring_rest_length"], dtype=float, device=device)
        spring_stiffness = wp.array(data["spring_stiffness"], dtype=float, device=device)
        spring_damping = wp.array(data["spring_damping"], dtype=float, device=device)
        tri_indices = wp.array(data["tri_indices"], dtype=wp.int32, ndim=2, device=device)
        tri_poses = wp.array(data["tri_poses"], dtype=wp.mat22, device=device)
        tri_areas = wp.array(data["tri_areas"], dtype=float, device=device)
        edge_indices = wp.array(data["edge_indices"], dtype=wp.int32, ndim=2, device=device)
        edge_rest_angle = wp.array(data["edge_rest_angle"], dtype=float, device=device)
        edge_rest_length = wp.array(data["edge_rest_length"], dtype=float, device=device)
        tet_indices = wp.array(data["tet_indices"], dtype=wp.int32, ndim=2, device=device)
        tet_poses = wp.array(data["tet_poses"], dtype=wp.mat33, device=device)
        force_norms = wp.zeros((sample_count, 4), dtype=float, device=device)

        wp.launch(
            _eval_elastic_damping_rigid_motion_kernel,
            dim=sample_count,
            inputs=[
                pos,
                pos_anchor,
                spring_indices,
                spring_rest_length,
                spring_stiffness,
                spring_damping,
                tri_indices,
                tri_poses,
                tri_areas,
                edge_indices,
                edge_rest_angle,
                edge_rest_length,
                tet_indices,
                tet_poses,
            ],
            outputs=[force_norms],
            device=device,
        )

        max_norms = force_norms.numpy().max(axis=0)

    np.testing.assert_allclose(
        max_norms,
        np.zeros(4),
        rtol=0.0,
        atol=1.0e-4,
        err_msg="Expected zero damping force for spring, membrane, bending, and tet rigid motions",
    )


def _contact_damping_ignores_rigid_motion(test, device):
    """Contact damping should not add force under fixed-seed rigid rotations.

    The rigid-contact fixtures rotate the stored contact normal with the pair.
    """
    sample_count = 100
    data = _contact_damping_rigid_motion_data(sample_count=sample_count, seed=29)

    with wp.ScopedDevice(device):
        particle_q = wp.array(data["particle_q"], dtype=wp.vec3, device=device)
        particle_q_prev = wp.array(data["particle_q_prev"], dtype=wp.vec3, device=device)
        particle_radius = wp.array(np.full(sample_count, 0.1, dtype=np.float32), dtype=float, device=device)
        shape_material_mu = wp.zeros(sample_count, dtype=float, device=device)
        shape_body = wp.array(np.arange(sample_count, dtype=np.int32), dtype=wp.int32, device=device)
        body_q = wp.array(data["body_q"], dtype=wp.transform, device=device)
        body_q_prev = wp.array(data["body_q_prev"], dtype=wp.transform, device=device)
        body_qd = wp.zeros(sample_count, dtype=wp.spatial_vector, device=device)
        body_com = wp.zeros(sample_count, dtype=wp.vec3, device=device)
        contact_shape = wp.array(np.arange(sample_count, dtype=np.int32), dtype=wp.int32, device=device)
        contact_body_pos = wp.zeros(sample_count, dtype=wp.vec3, device=device)
        contact_body_vel = wp.zeros(sample_count, dtype=wp.vec3, device=device)
        contact_normal = wp.array(data["contact_normal"], dtype=wp.vec3, device=device)

        rigid_body_q = wp.array(data["rigid_body_q"], dtype=wp.transform, device=device)
        rigid_body_q_prev = wp.array(data["rigid_body_q_prev"], dtype=wp.transform, device=device)
        rigid_body_com = wp.zeros(2 * sample_count, dtype=wp.vec3, device=device)

        soft_pos = wp.array(data["soft_pos"], dtype=wp.vec3, device=device)
        soft_pos_anchor = wp.array(data["soft_pos_anchor"], dtype=wp.vec3, device=device)
        tri_indices = wp.array(data["tri_indices"], dtype=wp.int32, ndim=2, device=device)
        edge_pos = wp.array(data["edge_pos"], dtype=wp.vec3, device=device)
        edge_pos_anchor = wp.array(data["edge_pos_anchor"], dtype=wp.vec3, device=device)
        edge_indices = wp.array(data["edge_indices"], dtype=wp.int32, ndim=2, device=device)
        rigid_delta_norms = wp.zeros(sample_count, dtype=float, device=device)
        body_particle_delta_norms = wp.zeros(sample_count, dtype=float, device=device)
        soft_delta_norms = wp.zeros(sample_count, dtype=float, device=device)
        edge_delta_norms = wp.zeros(sample_count, dtype=float, device=device)

        wp.launch(
            _eval_rigid_contact_rigid_motion_kernel,
            dim=sample_count,
            inputs=[contact_normal, rigid_body_q, rigid_body_q_prev, rigid_body_com],
            outputs=[rigid_delta_norms],
            device=device,
        )
        wp.launch(
            _eval_body_particle_contact_rigid_motion_kernel,
            dim=sample_count,
            inputs=[
                particle_q,
                particle_q_prev,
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
                wp.zeros(0, dtype=float, device=device),
            ],
            outputs=[body_particle_delta_norms],
            device=device,
        )
        wp.launch(
            _eval_vertex_triangle_contact_rigid_motion_kernel,
            dim=sample_count,
            inputs=[soft_pos, soft_pos_anchor, tri_indices],
            outputs=[soft_delta_norms],
            device=device,
        )
        wp.launch(
            _eval_edge_edge_contact_rigid_motion_kernel,
            dim=sample_count,
            inputs=[edge_pos, edge_pos_anchor, edge_indices],
            outputs=[edge_delta_norms],
            device=device,
        )

        max_delta_norms = np.array(
            [
                rigid_delta_norms.numpy().max(),
                body_particle_delta_norms.numpy().max(),
                soft_delta_norms.numpy().max(),
                edge_delta_norms.numpy().max(),
            ]
        )

    np.testing.assert_allclose(
        max_delta_norms,
        np.zeros(4),
        rtol=0.0,
        atol=1.0e-4,
        err_msg="Expected zero damping contribution for rigid-rigid, rigid-soft, vertex-triangle, and edge-edge rigid motions",
    )


def _self_contact_damping_uses_relative_gap_rate(test, device):
    """Uniform motion of a contact stencil should not add normal damping."""
    with wp.ScopedDevice(device):
        pos_np = np.array(
            [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.05],
            ],
            dtype=np.float32,
        )
        pos = wp.array(pos_np, dtype=wp.vec3, device=device)
        pos_prev = wp.array(pos_np + np.array([0.0, 0.0, 0.01], dtype=np.float32), dtype=wp.vec3, device=device)
        tri_indices = wp.array(np.array([[0, 1, 2]], dtype=np.int32), dtype=wp.int32, ndim=2, device=device)
        forces = wp.zeros(2, dtype=wp.vec3, device=device)
        hessians = wp.zeros(2, dtype=wp.mat33, device=device)

        wp.launch(
            _eval_vertex_triangle_uniform_motion_kernel,
            dim=2,
            inputs=[pos, pos_prev, tri_indices],
            outputs=[forces, hessians],
            device=device,
        )

        np.testing.assert_allclose(forces.numpy()[1], forces.numpy()[0], rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(hessians.numpy()[1], hessians.numpy()[0], rtol=1.0e-6, atol=1.0e-6)


def _contact_damping_direction(test, device):
    """Check the damping force and normal Hessian on approach, at rest, and on release."""
    with wp.ScopedDevice(device):
        soft_pos_np = np.array(
            [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.05],
            ],
            dtype=np.float32,
        )
        soft_pos_prev_np = soft_pos_np.copy()
        soft_pos = wp.array(soft_pos_np, dtype=wp.vec3, device=device)
        soft_pos_prev = wp.empty_like(soft_pos)
        tri_indices = wp.array(np.array([[0, 1, 2]], dtype=np.int32), dtype=wp.int32, ndim=2, device=device)
        body_q = wp.array(
            [wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())], dtype=wp.transform, device=device
        )
        body_q_prev = wp.empty_like(body_q)
        body_com = wp.zeros(1, dtype=wp.vec3, device=device)
        damping_forces = wp.zeros(3, dtype=wp.vec3, device=device)
        damping_hessians = wp.zeros(3, dtype=wp.mat33, device=device)

        # The vertex moves 3 cm over 0.1 s. Both rigid rows use kd / dt = 200 N/m.
        normal = np.array([0.0, 0.0, 1.0])
        # With rho=100, the series stiffness changes from 50 to 75 N/m while closing.
        normal_hessians = np.array([500.0, 200.0, 25.0])[:, None, None] * np.outer(normal, normal)
        # A representable depth smaller than half a float32 ULP at 4 cm of travel.
        tiny_depth = 2.0**-30
        for direction, travel, depth, expected in (
            (-1, 0.01, 0.05, 2.0),
            (0, 0.01, 0.05, 0.0),
            (1, 0.01, 0.05, 0.0),
            (-1, 0.04, tiny_depth, 200.0 * tiny_depth),
        ):
            with test.subTest(direction=direction, depth=depth):
                soft_pos_prev_np[3, 2] = 0.05 - direction * 0.03
                # Rotate the previous triangle into the yz plane. Closure must still use the
                # change in distance even though the previous and current normals are orthogonal.
                soft_pos_prev.assign(soft_pos_prev_np[:, [2, 0, 1]])
                body_q_prev.assign([wp.transform(wp.vec3(0.0, 0.0, 0.05 - direction * travel), wp.quat_identity())])
                wp.launch(
                    _eval_contact_damping_kernel,
                    dim=1,
                    inputs=[soft_pos, soft_pos_prev, tri_indices, body_q, body_q_prev, body_com, depth],
                    outputs=[damping_forces, damping_hessians],
                    device=device,
                )
                forces = damping_forces.numpy()
                hessians = damping_hessians.numpy()
                np.testing.assert_allclose(forces[0], 15.0 * normal if direction < 0 else 0.0, atol=1.0e-5)
                np.testing.assert_allclose(
                    forces[1:], np.array([expected, expected * (25.0 / 200.0)])[:, None] * normal, rtol=1.0e-5
                )
                np.testing.assert_allclose(hessians, normal_hessians if direction < 0 else 0.0, atol=1.0e-5)


def _contact_damping_matches_closed_form(test, device):
    """Verify first-touch and two-body contact damping against the implicit step.

    Without gravity or friction, a sphere approaches at ``speed`` from compression ``p`` (negative for a gap).
    For these closing contacts, ``A = m / dt^2`` (reduced mass for a pair), ``D = kd / dt``, and
    ``A (p + speed dt - C) = ke C + D (C - max(p, 0))`` determines the end compression ``C``.

    Check ground contact at ten and eleven iterations to catch alternating first-touch responses,
    and a same-color dynamic pair with and without an initial gap to check coupled damping.
    The exported normal force must match the momentum change, including the damper.
    """
    radius, speed, dt = 0.1, 1.0, 1.0 / 60.0
    # Partner mass [kg] (None: the ground plane), start compression [m], kd [N*s/m], iterations, tolerance [m/s].
    cases = (
        (None, -0.012, 100.0, (10, 11), 1.0e-4),
        (100.0, 0.001, 1.0e4, (10,), 2.0e-3),
        (100.0, -0.012, 1.0e4, (10,), 2.0e-3),
    )
    for partner_mass, start, kd, iteration_counts, tolerance in cases:
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = builder.ShapeConfig(density=0.0, mu=0.0, kd=kd, mu_torsional=0.0, mu_rolling=0.0)
        if partner_mass is None:
            builder.add_ground_plane(cfg=cfg)
            masses, heights, reduced_mass = (1.0,), (radius - start,), 1.0
        else:
            masses, heights = (partner_mass, 1.0), (0.0, 2.0 * radius - start)
            reduced_mass = partner_mass / (partner_mass + 1.0)
        for mass, height in zip(masses, heights, strict=True):
            body = builder.add_body(
                xform=wp.transform((0.0, 0.0, height), wp.quat_identity()),
                mass=mass,
                inertia=wp.mat33(np.eye(3) * 0.004 * mass),
                lock_inertia=True,
            )
            builder.add_shape_sphere(body, radius=radius, cfg=cfg)
        builder.color()
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        support, dashpot = reduced_mass / dt**2, kd / dt
        compression = (support * (start + speed * dt) + dashpot * max(start, 0.0)) / (support + cfg.ke + dashpot)
        for iterations in iteration_counts:
            with test.subTest(partner_mass=partner_mass, start=start, iterations=iterations):
                solver = newton.solvers.SolverVBD(model, iterations=iterations)
                contacts = pipeline.contacts()
                state_0, state_1 = model.state(), model.state()
                body_qd = state_0.body_qd.numpy()
                body_qd[-1, 2] = -speed
                state_0.body_qd.assign(body_qd)
                pipeline.collide(state_0, contacts)
                start_body_q = wp.clone(state_0.body_q)  # the step advances the input state's poses in place
                solver.step(state_0, state_1, None, contacts, dt)
                body_qd = state_1.body_qd.numpy()
                closing_velocity = body_qd[-1, 2] - (0.0 if partner_mass is None else body_qd[0, 2])
                test.assertAlmostEqual(float(closing_velocity), (start - compression) / dt, delta=tolerance)
                # The exported contact force is the applied one, damper included: it is what turned the moving
                # sphere's momentum in this step.
                _body_0, body_1, _point_0, _point_1, force_on_body_1, _count = solver.collect_rigid_contact_forces(
                    state_1.body_q, start_body_q, contacts, dt
                )
                side = 1.0 if int(body_1.numpy()[0]) == model.body_count - 1 else -1.0
                applied = masses[-1] * (float(body_qd[-1, 2]) + speed) / dt
                test.assertAlmostEqual(side * float(force_on_body_1.numpy()[0, 2]), applied, delta=0.02 * applied)


def _contact_damping_keeps_sphere_stack_at_rest(test, device):
    """Verify mixed-color settling and bound the warm-started stack's upward hop.

    ``mixed_color`` splits ``[0, 1]`` and ``[2]`` across color groups, catching a damper coupled only
    on same-color contacts (1.2 m/s blowup). ``warm_started`` enables sticky contact history, catching
    an unrescaled retained multiplier (31 mm upward hop when amplified by ``1 + kd / (dt ke)``).
    The light bottom sphere must support 40 times its own mass without launching
    the stack. Check settling and static compression for this heavier load.
    """
    radius, dt = 0.1, 1.0 / 60.0
    for mode, steps in (("mixed_color", 60), ("warm_started", 120), ("light_bottom", 120)):
        with test.subTest(mode=mode):
            builder = newton.ModelBuilder()
            cfg = builder.ShapeConfig(
                density=0.0,
                ke=1.0e5,
                kd=1.0e3 if mode == "light_bottom" else 1.0e4,
                mu=0.0,
                mu_torsional=0.0,
                mu_rolling=0.0,
            )
            builder.add_ground_plane(cfg=cfg)
            masses = (0.1, 1.0, 3.0) if mode == "light_bottom" else (1.0, 1.0, 1.0)
            for level, mass in enumerate(masses):
                body = builder.add_body(
                    xform=wp.transform((0.0, 0.0, (2.0 * level + 1.0) * radius), wp.quat_identity()),
                    mass=mass,
                    inertia=wp.mat33(np.eye(3) * (0.004 * mass)),
                    lock_inertia=True,
                )
                builder.add_shape_sphere(body, radius=radius, cfg=cfg)
            builder.color()
            if mode == "mixed_color":
                # An unused color between the two groups must be a no-op on every sweep.
                builder.body_color_groups = [
                    np.array([0, 1], dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    np.array([2], dtype=np.int32),
                ]
            model = builder.finalize(device=device)
            use_history = mode != "mixed_color"
            pipeline = newton.CollisionPipeline(
                model, broad_phase="nxn", contact_matching="sticky" if use_history else "disabled"
            )
            solver = newton.solvers.SolverVBD(model, iterations=10, rigid_contact_history=use_history)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            top_start = float(state_0.body_q.numpy()[2, 2])
            top_peak, peak_speed = top_start, 0.0
            tail_speed = 0.0
            for step in range(steps):
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, None, contacts, dt)
                state_0, state_1 = state_1, state_0
                body_q, body_qd = state_0.body_q.numpy(), state_0.body_qd.numpy()
                test.assertTrue(np.isfinite(body_q).all(), "Stack poses must remain finite")
                test.assertTrue(np.isfinite(body_qd).all(), "Stack velocities must remain finite")
                top_peak = max(top_peak, float(body_q[2, 2]))
                peak_speed = max(peak_speed, float(np.abs(body_qd[:, 2]).max()))
                if mode == "light_bottom" and step >= steps - 30:
                    tail_speed = max(tail_speed, float(np.abs(body_qd[:, :3]).max()))
            if use_history:
                test.assertLess(top_peak - top_start, 1.0e-3)
                if mode == "light_bottom":
                    # Each spring supports all the mass above it.
                    loads = 9.81 * np.cumsum(masses[::-1])[::-1]
                    rest = radius * np.array([1, 3, 5]) - np.cumsum(loads) / 1.0e5
                    np.testing.assert_allclose(body_q[:, 2], rest, rtol=0.0, atol=1.0e-3)
                    test.assertLess(tail_speed, 0.01)
            else:
                test.assertLess(peak_speed, 0.2)
                test.assertLess(float(np.abs(state_0.body_qd.numpy()[:, 2]).max()), 1.0e-3)


def _mimic_joint_properties_notify_is_graph_capturable(test, device):
    """Verify D6 mimic fan-in updates its material blocks in captured and deterministic execution."""
    builder = newton.ModelBuilder()
    # 96 six-DOF followers contribute 1152 matrix updates per target, above the
    # default 1024-record floor. Reuse this model across modes.
    follower_count = 96
    joints = []
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for index in range(follower_count + 1):
        body = builder.add_link(
            xform=wp.transform((0.2 * index, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3)),
            lock_inertia=True,
        )
        if index < 2:
            builder.add_shape_sphere(body, radius=0.05, cfg=builder.ShapeConfig(density=0.0))
        joints.append(
            builder.add_joint_d6(
                -1,
                body,
                linear_axes=[builder.JointDofConfig(axis=axis) for axis in axes],
                angular_axes=[builder.JointDofConfig(axis=axis) for axis in axes],
            )
        )
    builder.add_articulation(joints)
    for follower in joints[1:]:
        builder.set_joint_mimic(follower, joints[0], coeffs=(0.0, 2.0))
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    expected = np.broadcast_to(np.eye(3), (follower_count + 1, 3, 3)).copy()
    expected[0] *= 4.0 * follower_count
    modes = [wp.DeterministicMode.NOT_GUARANTEED]
    if wp.get_device(device).is_cuda:
        modes.append(wp.DeterministicMode.RUN_TO_RUN)
    for mode in modes:
        with test.subTest(deterministic=mode):
            model.joint_enabled.fill_(True)
            solver = newton.solvers.SolverVBD(
                model, rigid_joint_linear_ke=1.0e4, rigid_joint_angular_ke=2.0e4, deterministic=mode
            )
            solver._step_body_body_contact_frame(contacts, state.body_q, 1.0 / 60.0, 0.0)
            np.testing.assert_allclose(solver.body_joint_h_ll.numpy(), 1.0e4 * expected)
            np.testing.assert_allclose(solver.body_joint_h_aa.numpy(), 2.0e4 * expected)
            test.assertEqual(solver._non_graphable_model_flags() & int(newton.ModelFlags.JOINT_PROPERTIES), 0)
            model.joint_enabled.assign(np.array([True] + [False] * follower_count, dtype=bool))
            if wp.get_device(device).is_cuda:
                with wp.ScopedDevice(device), wp.ScopedCapture() as cap:
                    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                    solver._step_body_body_contact_frame(contacts, state.body_q, 1.0 / 60.0, 0.0)
                wp.capture_launch(cap.graph)
            else:
                solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                solver._step_body_body_contact_frame(contacts, state.body_q, 1.0 / 60.0, 0.0)
            np.testing.assert_allclose(solver.body_joint_h_ll.numpy(), np.zeros_like(expected))
            np.testing.assert_allclose(solver.body_joint_h_aa.numpy(), np.zeros_like(expected))
            if wp.get_device(device).is_cuda:
                model.joint_enabled.fill_(True)
                wp.capture_launch(cap.graph)
                np.testing.assert_allclose(solver.body_joint_h_ll.numpy(), 1.0e4 * expected)
                np.testing.assert_allclose(solver.body_joint_h_aa.numpy(), 2.0e4 * expected)


def _ground_friction_during_damped_impact_and_sliding(test, device):
    """Verify Coulomb braking follows the total normal reaction during a damped impact and ``mu * g`` once settled."""
    ke, kd, mu, gravity, dt = 2.5e3, 100.0, 0.5, 9.81, 1.0 / 60.0
    vx_0, vz_0 = 3.0, -0.5
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=25.0, ke=ke, kd=kd, mu=mu, mu_torsional=0.0, mu_rolling=0.0)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    state_0, state_1 = model.state(), model.state()
    qd = state_0.body_qd.numpy()
    qd[0, 0], qd[0, 2] = vx_0, vz_0
    state_0.body_qd.assign(qd)
    solver = newton.solvers.SolverVBD(model, iterations=10)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    speeds_x, speeds_z = [], []
    for _step in range(23):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, None, contacts, dt)
        state_0, state_1 = state_1, state_0
        qd_now = state_0.body_qd.numpy()[0]
        speeds_x.append(float(qd_now[0]))
        speeds_z.append(float(qd_now[2]))
    # Step 1 starts at zero penetration, so the spring carries only ke / (ke + kd / dt) = 0.29 of the normal
    # impulse and the closing damper the rest. Coulomb friction is bounded by their sum; bounding it by the
    # spring's share alone would brake at 0.29 of this value.
    total_normal_accel = (speeds_z[0] - vz_0) / dt + gravity
    impact_decel = (vx_0 - speeds_x[0]) / dt
    expected_impact_decel = mu * total_normal_accel
    test.assertAlmostEqual(impact_decel, expected_impact_decel, delta=0.05 * expected_impact_decel)
    # Once the damped landing settles, steady sliding decelerates at mu * g.
    deceleration = (speeds_x[14] - speeds_x[22]) / (8.0 * dt)
    test.assertAlmostEqual(deceleration, mu * gravity, delta=0.02 * mu * gravity)


def _oblique_damped_impact_preserves_normal_force(test, device):
    """Friction much larger than the elastic normal force must not contaminate the damped reaction."""
    radius, ke, kd, dt = 0.1, 1.0e-6, 100.0, 0.01
    normal = np.array([0.5, 0.0, math.sqrt(0.75)])
    tangent = np.array([normal[2], 0.0, -normal[0]])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = builder.ShapeConfig(density=0.0, ke=ke, kd=kd, mu=0.5)
    builder.add_shape_plane(plane=(*normal, 0.0), width=0.0, length=0.0, cfg=cfg)
    body = builder.add_body(
        xform=wp.transform(radius * normal, wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.eye(3) * (0.4 * radius**2)),
        lock_inertia=True,
    )
    builder.add_shape_sphere(body, radius=radius, cfg=cfg)
    velocity = 4.0 * tangent - normal
    builder.body_qd[body] = wp.spatial_vector(*velocity, 0.0, 0.0, 0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=15)
    state_in, state_out = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_in, contacts)
    previous_q = wp.clone(state_in.body_q)
    solver.step(state_in, state_out, None, contacts, dt)
    # The normal goes through the sphere center. Its implicit one-step velocity is independent of slip.
    expected_speed = -1.0 / (1.0 + dt * kd + dt**2 * ke)
    test.assertAlmostEqual(float(state_out.body_qd.numpy()[body, :3] @ normal), expected_speed, delta=1.0e-4)
    _, _, _, _, forces, count = solver.collect_rigid_contact_forces(state_out.body_q, previous_q, contacts, dt)
    test.assertEqual(int(count.numpy()[0]), 1)
    normal_force = float(forces.numpy()[0] @ contacts.rigid_contact_normal.numpy()[0])
    test.assertAlmostEqual(normal_force, (expected_speed + 1.0) / dt, delta=0.01)


def _contact_damping_row_keeps_float32_scale(test, device):
    """Verify damped-row scale, branch continuity, and its geometric activation threshold."""
    sweeps = 10_000
    out_large_rho = wp.zeros(1, dtype=wp.vec3, device=device)
    out_stiff = wp.zeros(1, dtype=wp.vec2, device=device)
    out_branch = wp.zeros(1, dtype=wp.vec2, device=device)
    out_geometry = wp.zeros(6, dtype=wp.vec3, device=device)
    previous_q = wp.array(
        [wp.transform((0.0, 0.0, z), wp.quat_identity()) for z in (1.0, 1.0 + 2.0**-10, 0.0, 0.25 - 2.0**-25)],
        dtype=wp.transform,
        device=device,
    )
    wp.launch(
        _eval_damped_normal_row_scale_kernel,
        dim=1,
        inputs=[sweeps, previous_q],
        outputs=[out_large_rho, out_stiff, out_branch, out_geometry],
        device=device,
    )
    large_rho = out_large_rho.numpy()[0]
    stiff = out_stiff.numpy()[0]
    np.testing.assert_allclose(large_rho, np.array([2.0e13, 1.0e13, 2.0e5]), rtol=1.0e-5)
    # In this loading branch the elastic multiplier decays by K / (K + rho) per sweep (K = ke + kd/dt).
    elastic = 1.0e5 * (2.01e8 / (2.01e8 + 10.0)) ** sweeps
    total = elastic + 1.0e6 * (elastic / 2.0e8 - 1.0e-4)
    np.testing.assert_allclose(stiff, [total, elastic], rtol=0.0, atol=sweeps * np.spacing(np.float32(1.0e5)))
    test.assertLess(float(stiff[1]), 1.0e5)
    # The elastic force is continuous across the end of the loading branch: the elastic branch starts from the
    # converted multiplier (from the stored one it would return 89.2 N on the far side).
    np.testing.assert_allclose(out_branch.numpy()[0], [100.0 + 2.0 / 3.0, 99.2], rtol=1.0e-4)

    def scalar_reference(compression, activation, rho, retained):
        # Independently solve F(x) + rho*x = L + rho*C, with the physical law
        # F(x) = k*x + D*max(x-activation, 0), using scalar double bisection.
        stiffness, damping = 1.0e5, 6.0e5
        load = retained + damping * max(retained / stiffness - activation, 0.0)
        rhs = load + rho * compression
        low, high = 0.0, rhs / (stiffness + rho)
        for _ in range(64):
            auxiliary = 0.5 * (low + high)
            value = (stiffness + rho) * auxiliary + damping * max(auxiliary - activation, 0.0)
            if value < rhs:
                low = auxiliary
            else:
                high = auxiliary
        auxiliary = 0.5 * (low + high)
        force = stiffness * auxiliary + damping * max(auxiliary - activation, 0.0)
        slope = stiffness + (damping if auxiliary > activation else 0.0)
        return force, rho * slope / (rho + slope)

    # Binary endpoint differences and previous compression are exact. The last current
    # compression rounds to 1 in float32; its fixed previous activation must not round to zero.
    compressions = np.array([2.0**-10 + 2.0**-23, 2.0**-15 - 2.0**-27, 1.0], dtype=np.float32)
    cases = ((2.0**-10, 1.0e5, 100.0), (3.0 * 2.0**-27, 1.0, 1.0), (3.0 * 2.0**-27, 1.0, 1.0))
    expected = np.array([scalar_reference(float(c), *case) for c, case in zip(compressions, cases, strict=True)])
    responses = out_geometry.numpy().astype(np.float64)
    np.testing.assert_allclose(responses[3], [2.0, 0.0, 8.0])
    np.testing.assert_allclose(responses[4, :2], [1.5e-5, 1.0e4], rtol=1.0e-6)
    tangent = 1.0e4 * 10001.0 / 20001.0
    np.testing.assert_allclose(responses[5], [2.0**-7 + (2.0 + tangent) * 2.0**-30, tangent, 2.0**-30], rtol=1.0e-6)
    geometry = responses[:3]
    eps = np.finfo(np.float32).eps
    np.testing.assert_allclose(geometry[:, 2], compressions, rtol=4.0 * eps)
    np.testing.assert_allclose(geometry[:, :2], expected, rtol=32.0 * eps)

    # On the active loading branch, a fixed previous state has an affine force response to
    # current compression. Its intercept must stay fixed as the current iterate changes scale.
    intercept = geometry[1:, 0] - geometry[1:, 1] * geometry[1:, 2]
    error_scale = np.max(np.abs(geometry[1:, 0]) + np.abs(geometry[1:, 1] * geometry[1:, 2]))
    np.testing.assert_allclose(intercept, np.full(2, intercept[0]), rtol=0.0, atol=32.0 * eps * error_scale)


def _d6_fully_free_structural_slots_are_inactive(test, device):
    """D6 structural slots should be inactive when all axes are free."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)

    JointDofConfig = newton.ModelBuilder.JointDofConfig
    joint = builder.add_joint_d6(
        -1,
        body,
        linear_axes=[
            JointDofConfig.create_unlimited(newton.Axis.X),
            JointDofConfig.create_unlimited(newton.Axis.Y),
            JointDofConfig.create_unlimited(newton.Axis.Z),
        ],
        angular_axes=[
            JointDofConfig.create_unlimited(newton.Axis.X),
            JointDofConfig.create_unlimited(newton.Axis.Y),
            JointDofConfig.create_unlimited(newton.Axis.Z),
        ],
    )
    builder.add_articulation([joint])

    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model)
    start = int(solver.joint_constraint_start.numpy()[joint])

    np.testing.assert_allclose(solver.joint_material_k.numpy()[start : start + 2], [0.0, 0.0])

    solver.joint_drive_lambda.fill_(1.0)
    solver.step(model.state(), model.state(), None, None, 1.0e-2)
    np.testing.assert_allclose(solver.joint_drive_limit_support.numpy(), 0.0)
    np.testing.assert_allclose(solver.joint_drive_lambda.numpy(), 0.0)


def _rigid_compliant_drive_preserves_material_equilibrium(test, device):
    """Verify a compliant drive preserves F=K(q-target) and resets its scalar state."""
    builder = newton.ModelBuilder()
    body = builder.add_link(xform=wp.transform_identity(), mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=(1.0, 0.0, 0.0),
        target_q=0.1,
        target_ke=1000.0,
        target_kd=120.0,
        limit_lower=-1.0,
        limit_upper=1.0,
        limit_ke=1000.0,
        limit_kd=120.0,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))

    solver = newton.solvers.SolverVBD(model, iterations=5)
    state_0 = model.state()
    state_1 = model.state()

    solver.joint_drive_lambda.fill_(123.0)
    solver.reset(state_0, flags=0)
    np.testing.assert_allclose(solver.joint_drive_lambda.numpy(), 0.0)

    load = 20.0
    wrench = np.array([[load, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    state_0.body_f.assign(wrench)
    state_1.body_f.assign(wrench)
    dt = 1.0 / 600.0
    for _ in range(480):
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
        state_0.body_f.assign(wrench)
        state_1.body_f.assign(wrench)

    expected_position = 0.1 + load / 1000.0
    test.assertAlmostEqual(float(state_0.body_q.numpy()[body, 0]), expected_position, delta=2.0e-3)
    test.assertLess(abs(float(state_0.body_qd.numpy()[body, 0])), 1.0e-2)

    dof = int(model.joint_qd_start.numpy()[joint])
    test.assertGreater(float(solver.joint_drive_limit_support.numpy()[dof]), 0.0)
    test.assertAlmostEqual(float(solver.joint_drive_lambda.numpy()[dof]), load, delta=1.0)


def _rigid_compliant_alm_validates_drive_limit_damping(test, device):
    """Verify constructor damping clamps negatives and authored DOF damping stays physical."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=(1.0, 0.0, 0.0),
        target_ke=100.0,
        target_kd=1.0,
        limit_lower=-1.0,
        limit_upper=1.0,
        limit_ke=100.0,
        limit_kd=1.0,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)

    for argument, attribute in (
        ("rigid_joint_linear_kd", "rigid_joint_linear_kd"),
        ("rigid_joint_angular_kd", "rigid_joint_angular_kd"),
    ):
        solver = newton.solvers.SolverVBD(model, **{argument: -1.0})
        test.assertEqual(getattr(solver, attribute), 0.0)
        for invalid in (np.nan, np.inf):
            with test.assertRaisesRegex(ValueError, argument):
                newton.solvers.SolverVBD(model, **{argument: invalid})

    for attribute, name in (
        ("joint_target_kd", "model.joint_target_kd"),
        ("joint_limit_kd", "model.joint_limit_kd"),
    ):
        array = getattr(model, attribute)
        original = array.numpy().copy()
        for invalid in (-1.0, np.nan, np.inf):
            values = original.copy()
            values[0] = invalid
            array.assign(values)
            with test.assertRaisesRegex(ValueError, name):
                newton.solvers.SolverVBD(model)
        array.assign(original)


def _rigid_compliant_alm_validates_contact_materials(test, device):
    """Validate shape materials for compliant rigid contacts and particle contacts."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model)
    solver.set_rigid_history_update(False)

    for attribute in (
        "shape_material_ke",
        "shape_material_kd",
        "shape_material_mu",
        "shape_material_mu_torsional",
        "shape_material_mu_rolling",
    ):
        array = getattr(model, attribute)
        original = array.numpy().copy()
        for invalid in (-1.0, np.inf, np.nan):
            values = original.copy()
            values[0] = invalid
            array.assign(values)
            with test.assertRaisesRegex(ValueError, f"model.{attribute}"):
                newton.solvers.SolverVBD(model)
            with test.assertRaisesRegex(ValueError, f"model.{attribute}"):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
        array.assign(original)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        test.assertFalse(solver._update_rigid_history)
    if model.device.is_cuda:
        with patch.object(solver, "_to_numpy", side_effect=AssertionError("Host read during CUDA capture")):
            with wp.ScopedCapture(device=device) as capture:
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)

    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.2), vel=wp.vec3(0.0), mass=1.0)
    builder.color()
    model = builder.finalize(device=device)
    model.shape_material_ke.fill_(np.nan)
    with test.assertRaisesRegex(ValueError, "model.shape_material_ke"):
        newton.solvers.SolverVBD(
            model,
            integrate_with_external_rigid_solver=True,
        )


def _joint_hard_soft_attribute_is_removed(test, device):
    """Reject authoring the removed hard/soft joint attribute."""
    del device
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    body = builder.add_link(mass=1.0)
    with test.assertRaisesRegex(AttributeError, "vbd:joint_is_hard.*not defined"):
        builder.add_joint_fixed(-1, body, custom_attributes={"vbd:joint_is_hard": 0})


def _rigid_velocity_drive_has_compliant_support(test, device):
    """Verify a damping-only drive reduces velocity and has ALM support."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=(1.0, 0.0, 0.0),
        target_qd=0.0,
        target_ke=0.0,
        target_kd=120.0,
    )
    builder.joint_qd[-1] = 1.0
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)

    dof = int(model.joint_qd_start.numpy()[joint])

    solver = newton.solvers.SolverVBD(model, iterations=5)
    state_0 = model.state()
    state_1 = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    initial_speed = abs(float(state_0.body_qd.numpy()[body, 0]))
    solver.step(state_0, state_1, None, None, 1.0 / 600.0)

    test.assertGreater(float(solver.joint_drive_limit_support.numpy()[dof]), 0.0)
    test.assertLess(abs(float(state_1.body_qd.numpy()[body, 0])), initial_speed)


def _rigid_drive_ignores_disabled_limit_bounds(test, device):
    """Verify finite bounds without limit material do not clamp a drive target."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=(1.0, 0.0, 0.0),
        target_q=0.5,
        target_ke=1000.0,
        target_kd=50.0,
        limit_lower=-0.1,
        limit_upper=0.1,
        limit_ke=0.0,
        limit_kd=0.0,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    # ModelBuilder sanitizes an out-of-range authored target even when the
    # corresponding limit material is disabled; exercise the runtime model
    # contract directly.
    model.joint_target_q.fill_(0.5)

    state_0 = model.state()
    state_1 = model.state()
    solver = newton.solvers.SolverVBD(model, iterations=5)
    for _ in range(120):
        solver.step(state_0, state_1, None, None, 1.0 / 600.0)
        state_0, state_1 = state_1, state_0

    test.assertGreater(float(state_0.body_q.numpy()[body, 0]), 0.3)


def _rigid_compliant_limit_holds_under_load(test, device):
    """Verify a compliant projected limit holds an external load at its bound."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=125.0)
    body = builder.add_link()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=(1.0, 0.0, 0.0),
        limit_lower=-0.1,
        limit_upper=0.1,
        limit_ke=1.0e12,
        limit_kd=2.0e4,
    )
    builder.joint_q[-1] = 0.1
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    newton.eval_fk(model, model.joint_q, model.joint_qd, model)

    state_0 = model.state()
    state_1 = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    solver = newton.solvers.SolverVBD(model, iterations=2)

    wrench = np.array([[100.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    dt = 1.0 / 600.0
    for _ in range(120):
        state_0.body_f.assign(wrench)
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0

    position = float(state_0.body_q.numpy()[body, 0])
    speed = float(state_0.body_qd.numpy()[body, 0])
    test.assertTrue(math.isfinite(position))
    test.assertTrue(math.isfinite(speed))
    test.assertAlmostEqual(position, 0.1, delta=5.0e-4)
    test.assertLess(abs(speed), 1.0e-2)

    # A resting multiplier must release when the applied force reverses.
    wrench *= -1.0
    for _ in range(20):
        state_0.body_f.assign(wrench)
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
    test.assertLess(float(state_0.body_q.numpy()[body, 0]), 0.08)


def _rigid_compliant_limit_holds_on_arrival_and_under_effort(test, device):
    """Stop a link arriving at a compliant limit, and one a joint effort presses into it."""
    # Even iteration counts exposed a multiplier step that released the limit on alternate sweeps.
    for limit_ke in (1.0e5, 1.0e8):
        for iterations in (4, 5):
            with test.subTest(limit_ke=limit_ke, iterations=iterations):
                builder = newton.ModelBuilder()
                link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01), com=wp.vec3(0.3, 0.0, 0.0))
                joint = builder.add_joint_revolute(
                    -1, link, axis=newton.Axis.Y, limit_lower=-0.5, limit_upper=0.5, limit_ke=limit_ke, limit_kd=10.0
                )
                builder.add_articulation([joint])
                builder.color()
                model = builder.finalize(device=device)
                solver = newton.solvers.SolverVBD(model, iterations=iterations)
                state, other = model.state(), model.state()
                for _ in range(60):
                    solver.step(state, other, None, None, 1.0 / 60.0)
                    state, other = other, state
                    pose = state.body_q.numpy()[0]
                    # Falling under gravity, it must stop at its upper limit with the hinge intact.
                    test.assertLess(2.0 * np.arctan2(pose[4], pose[6]), 0.5 + 0.1)
                    test.assertLess(float(np.linalg.norm(pose[:3])), 5.0e-3)

    # A joint effort enters each step's free-body prediction far past the limit,
    # so the limit must hold from an unconverged first iterate.
    with test.subTest(case="joint effort"):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        link = builder.add_link(mass=0.05, inertia=wp.mat33(np.eye(3) * 1.0e-5), com=wp.vec3(0.03, 0.0, 0.0))
        joint = builder.add_joint_revolute(
            -1, link, axis=newton.Axis.Y, limit_lower=-0.5, limit_upper=0.5, limit_ke=1.0e4, limit_kd=0.5
        )
        builder.add_articulation([joint])
        builder.joint_q[0] = 0.49
        builder.color()
        model = builder.finalize(device=device)
        state, other = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        model.body_q.assign(state.body_q)
        control = model.control()
        control.joint_f.assign(np.array([0.2], dtype=np.float32))
        solver = newton.solvers.SolverVBD(model)
        for _ in range(120):
            solver.step(state, other, control, None, 1.0 / 60.0)
            state, other = other, state
        pose = state.body_q.numpy()[0]
        # It must rest effort / limit_ke past the bound with the hinge intact.
        test.assertAlmostEqual(2.0 * np.arctan2(pose[4], pose[6]), 0.5 + 0.2 / 1.0e4, delta=0.01)
        test.assertLess(float(np.linalg.norm(pose[:3])), 5.0e-3)


def _body_structural_k_refreshes_after_joint_enable_notification(test, device):
    """Verify body_structural_k tracks joint enable flips."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body_a = builder.add_link()
    body_b = builder.add_link()
    joint_a = builder.add_joint_fixed(-1, body_a)
    joint_b = builder.add_joint_fixed(-1, body_b, enabled=False)
    builder.add_articulation([joint_a])
    builder.add_articulation([joint_b])
    builder.color()

    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model,
        rigid_joint_linear_ke=1234.0,
    )
    structural_k = solver.body_structural_k

    np.testing.assert_allclose(structural_k.numpy(), [1234.0, 0.0])

    model.joint_enabled.assign([False, True])
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)

    test.assertIs(solver.body_structural_k, structural_k)
    np.testing.assert_allclose(structural_k.numpy(), [0.0, 1234.0])


def _rigid_reset_state_and_history(test, device):
    """Behavioral reset: constructor baseline, flags, masks, and one-shot deferral."""

    def add_fixed_body(builder, x):
        # Dynamic root fixed to the world; with iterations=0 its velocity is a pure
        # pose finite-difference, identical to a kinematic root here.
        body = builder.add_link(xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_fixed(parent=-1, child=body)
        builder.add_articulation([joint])

    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    add_fixed_body(template, 0.0)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    add_fixed_body(builder, -2.0)  # Global head range.
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()))
    add_fixed_body(builder, 4.0)  # Global tail range.
    builder.color()
    model = builder.finalize(device=device)

    body_world = model.body_world.numpy()
    joint_world = model.joint_world.numpy()
    np.testing.assert_array_equal(body_world, [-1, 0, 1, -1])
    np.testing.assert_array_equal(joint_world, [-1, 0, 1, -1])

    dt = 1.0e-2
    model_q = model.body_q.numpy()
    model_qd = model.body_qd.numpy()
    selected_bodies = body_world == 0
    selected_joints = joint_world == 0
    global_bodies = body_world < 0
    global_joints = joint_world < 0
    world_mask = wp.array([True, False, False], dtype=wp.bool, device=device)

    solver = newton.solvers.SolverVBD(model, iterations=0)
    # A history-disabled solver (the default) allocates no contact-reset state.
    test.assertIsNone(solver._contact_history_reset_mask)
    test.assertIsNone(solver._contact_history_reset_pending)

    state = model.state()
    state_out = model.state()

    def step_swap():
        nonlocal state, state_out
        solver.step(state, state_out, None, None, dt)
        state, state_out = state_out, state

    # Phase 1: a non-model first State establishes the pose baseline. The first
    # step reports zero velocity; it would report a jump if it baselined from the
    # model defaults instead.
    first_q = model_q.copy()
    first_q[:, 0] += 5.0
    state.body_q.assign(first_q)
    state.body_qd.zero_()
    step_swap()
    np.testing.assert_allclose(state.body_qd.numpy(), 0.0, atol=1.0e-5)

    # Phase 2: the validation batch is non-mutating (a seeded joint sentinel proves it).
    solver.joint_lambda_lin.fill_(5.0)
    with test.assertRaisesRegex(ValueError, "argument is required"):
        solver.reset(None)
    with test.assertRaisesRegex(TypeError, "dtype bool"):
        solver.reset(state, world_mask=wp.array([1, 0, 0], dtype=wp.int32, device=device))
    with test.assertRaisesRegex(ValueError, "length 1 must equal model.world_count \\+ 1"):
        solver.reset(state, world_mask=wp.array([True], dtype=wp.bool, device=device))
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy(), 5.0)

    if device.is_cuda:
        # A requested body array on the wrong device fails.
        good_qd = state.body_qd
        state.body_qd = wp.clone(good_qd, device="cpu")
        with test.assertRaisesRegex(ValueError, "state.body_qd is on device cpu"):
            solver.reset(state, flags=newton.StateFlags.BODY_QD)
        # BODY_Q succeeds: the unrequested wrong-device body_qd never binds and is preserved.
        solver.reset(state, flags=newton.StateFlags.BODY_Q)
        test.assertEqual(str(state.body_qd.device), "cpu")
        state.body_qd = good_qd

    # Phase 3: immediate body-copy and joint selection (no steps; any armed pose
    # intent is consumed before the velocity phases below).
    custom_q = model_q.copy()
    custom_q[:, 0] += 10.0
    custom_qd = np.full_like(model_qd, 3.0)

    state.body_q.assign(custom_q)
    state.body_qd.assign(custom_qd)
    solver.joint_lambda_lin.fill_(7.0)
    solver.reset(state, world_mask=world_mask, flags=newton.StateFlags.BODY_Q)
    result_q = state.body_q.numpy()
    np.testing.assert_allclose(result_q[selected_bodies], model_q[selected_bodies])
    np.testing.assert_allclose(result_q[~selected_bodies], custom_q[~selected_bodies])
    np.testing.assert_allclose(state.body_qd.numpy(), custom_qd)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy()[selected_joints], 0.0)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy()[~selected_joints], 7.0)

    state.body_q.assign(custom_q)
    state.body_qd.assign(custom_qd)
    solver.reset(state, world_mask=world_mask, flags=newton.StateFlags.BODY_QD)
    np.testing.assert_allclose(state.body_q.numpy(), custom_q)
    result_qd = state.body_qd.numpy()
    np.testing.assert_allclose(result_qd[selected_bodies], model_qd[selected_bodies])
    np.testing.assert_allclose(result_qd[~selected_bodies], custom_qd[~selected_bodies])

    state.body_q.assign(custom_q)
    state.body_qd.assign(custom_qd)
    solver.reset(state, world_mask=world_mask, flags=0)
    np.testing.assert_allclose(state.body_q.numpy(), custom_q)
    np.testing.assert_allclose(state.body_qd.numpy(), custom_qd)

    # Consume any pose intent armed above and re-establish a known baseline.
    solver.reset(state)
    base_q = model_q.copy()
    base_q[:, 0] += 1.0
    state.body_q.assign(base_q)
    state.body_qd.zero_()
    step_swap()

    # Phase 4: an all-false reset arms nothing, so the next step finite-differences
    # a known delta for every body (a leaked pose baseline would zero some world).
    solver.reset(state, world_mask=wp.array([False, False, False], dtype=wp.bool, device=device))
    all_false_delta = 2.0
    moved_q = base_q.copy()
    moved_q[:, 0] += all_false_delta
    state.body_q.assign(moved_q)
    state.body_qd.zero_()
    step_swap()
    np.testing.assert_allclose(state.body_qd.numpy()[:, 0], all_false_delta / dt, atol=1.0e-1)

    # Phase 5: a full reset drains all joint history and restores model body State,
    # then defers pose so the next step reports zero velocity everywhere.
    solver.joint_C0_lin.fill_(11.0)
    solver.joint_C0_ang.fill_(12.0)
    solver.joint_lambda_lin.fill_(13.0)
    solver.joint_lambda_ang.fill_(14.0)
    solver.reset(state)
    np.testing.assert_allclose(state.body_q.numpy(), model_q)
    np.testing.assert_allclose(state.body_qd.numpy(), model_qd)
    np.testing.assert_allclose(solver.joint_C0_lin.numpy(), 0.0)
    np.testing.assert_allclose(solver.joint_C0_ang.numpy(), 0.0)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy(), 0.0)
    np.testing.assert_allclose(solver.joint_lambda_ang.numpy(), 0.0)

    final_q = model_q.copy()
    final_q[:, 0] += np.arange(1, model.body_count + 1, dtype=np.float32)
    state.body_q.assign(final_q)
    state.body_qd.zero_()
    step_swap()
    np.testing.assert_allclose(state.body_qd.numpy(), 0.0, atol=1.0e-5)

    # One-shot: the consumed reset does not persist, so an ordinary later delta
    # finite-differences for every body.
    one_shot_delta = 4.0
    moved_final = final_q.copy()
    moved_final[:, 0] += one_shot_delta
    state.body_q.assign(moved_final)
    state.body_qd.zero_()
    step_swap()
    np.testing.assert_allclose(state.body_qd.numpy()[:, 0], one_shot_delta / dt, atol=1.0e-1)

    # Phase 6: a masked flags=0 reset defers only world 0 and drains only its joint
    # history. The next step zeroes selected velocity while the unselected world and
    # the globals finite-difference the jump.
    solver.joint_lambda_lin.fill_(9.0)
    solver.reset(state, world_mask=world_mask, flags=0)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy()[selected_joints], 0.0)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy()[~selected_joints], 9.0)
    masked_delta = 3.0
    jump_q = moved_final.copy()
    jump_q[:, 0] += masked_delta
    state.body_q.assign(jump_q)
    state.body_qd.zero_()
    step_swap()
    masked_qd = state.body_qd.numpy()
    np.testing.assert_allclose(masked_qd[selected_bodies, 0], 0.0, atol=1.0e-3)
    np.testing.assert_allclose(masked_qd[~selected_bodies, 0], masked_delta / dt, atol=1.0e-1)

    # Phase 7: the extended mask's final entry selects only global entities.
    global_mask = wp.array([False, False, True], dtype=wp.bool, device=device)
    custom_q = jump_q.copy()
    custom_q[:, 0] += 6.0
    custom_qd = np.full_like(model_qd, 2.0)
    state.body_q.assign(custom_q)
    state.body_qd.assign(custom_qd)
    solver.joint_lambda_lin.fill_(10.0)
    solver.reset(state, world_mask=global_mask, flags=newton.StateFlags.BODY_Q)

    result_q = state.body_q.numpy()
    np.testing.assert_allclose(result_q[global_bodies], model_q[global_bodies])
    np.testing.assert_allclose(result_q[~global_bodies], custom_q[~global_bodies])
    np.testing.assert_allclose(state.body_qd.numpy(), custom_qd)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy()[global_joints], 0.0)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy()[~global_joints], 10.0)

    global_delta = 2.0
    final_global_q = jump_q.copy()
    final_global_q[:, 0] += global_delta
    state.body_q.assign(final_global_q)
    state.body_qd.zero_()
    step_swap()
    global_qd = state.body_qd.numpy()
    np.testing.assert_allclose(global_qd[global_bodies], 0.0, atol=1.0e-3)
    np.testing.assert_allclose(global_qd[~global_bodies, 0], global_delta / dt, atol=1.0e-1)

    # An extended all-true mask has the same immediate selection as None.
    state.body_q.assign(custom_q)
    state.body_qd.assign(custom_qd)
    solver.joint_lambda_lin.fill_(11.0)
    solver.reset(
        state,
        world_mask=wp.array([True, True, True], dtype=wp.bool, device=device),
    )
    np.testing.assert_allclose(state.body_q.numpy(), model_q)
    np.testing.assert_allclose(state.body_qd.numpy(), model_qd)
    np.testing.assert_allclose(solver.joint_lambda_lin.numpy(), 0.0)


def _reset_masked_rigid_and_soft(test, device):
    """Verify one masked reset restores rigid bodies and deformables together per world.

    ``reset()`` is one entry point for both maximal body state and particle state.
    With fixed bodies, a cloth grid, and a tetrahedral soft grid sharing the same
    worlds and global (world -1) range, one ``world_mask`` selects both sides:
    ``BODY_Q`` / ``PARTICLE_Q`` restore positions and ``BODY_QD`` / ``PARTICLE_QD``
    velocities in lockstep, ``world_mask=None`` includes globals, and an explicit
    mask's final entry selects only globals. Companion to
    :func:`_rigid_reset_state_and_history`, which covers the rigid history and
    pose-deferral semantics in depth.
    """

    def add_content(builder, x):
        body = builder.add_link(xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_fixed(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.add_cloth_grid(
            pos=(x, 0.5, 0.0),
            rot=wp.quat_identity(),
            vel=(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.1,
            cell_y=0.1,
            mass=1.0,
        )
        builder.add_soft_grid(
            pos=wp.vec3(x, 0.5, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=1,
            dim_y=1,
            dim_z=1,
            cell_x=0.1,
            cell_y=0.1,
            cell_z=0.1,
            density=100.0,
            k_mu=1.0e3,
            k_lambda=1.0e3,
            k_damp=0.0,
        )

    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    add_content(template, 0.0)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    add_content(builder, -3.0)  # Global head range (world -1).
    builder.add_world(template)  # World 0.
    builder.add_world(template, xform=wp.transform(wp.vec3(3.0, 0.0, 0.0), wp.quat_identity()))  # World 1.
    add_content(builder, 6.0)  # Global tail range (world -1).
    builder.color()
    model = builder.finalize(device=device)

    body_world = model.body_world.numpy()
    particle_world = model.particle_world.numpy()
    np.testing.assert_array_equal(body_world, [-1, 0, 1, -1])
    # Cloth and tet particles populate both local worlds and the global range.
    test.assertTrue((particle_world == 0).any())
    test.assertTrue((particle_world == 1).any())
    test.assertTrue((particle_world < 0).any())

    model_bq = model.body_q.numpy()
    model_bqd = model.body_qd.numpy()
    model_pq = model.particle_q.numpy()
    model_pqd = model.particle_qd.numpy()
    body_selected = body_world == 0
    body_global = body_world < 0
    part_selected = particle_world == 0
    part_global = particle_world < 0

    solver = newton.solvers.SolverVBD(model, iterations=0)
    state = model.state()

    def perturb():
        bq = model_bq.copy()
        bq[:, 0] += 10.0
        bqd = np.full_like(model_bqd, 3.0)
        pq = model_pq.copy()
        pq[:, 0] += 10.0
        pqd = np.full_like(model_pqd, 5.0)
        state.body_q.assign(bq)
        state.body_qd.assign(bqd)
        state.particle_q.assign(pq)
        state.particle_qd.assign(pqd)
        return bq, bqd, pq, pqd

    world_mask = wp.array([True, False, False], dtype=wp.bool, device=device)

    # World-0 mask, positions only: bodies and particles restore together; velocities untouched.
    bq, bqd, pq, pqd = perturb()
    solver.reset(state, world_mask=world_mask, flags=newton.StateFlags.BODY_Q | newton.StateFlags.PARTICLE_Q)
    result_bq = state.body_q.numpy()
    result_pq = state.particle_q.numpy()
    np.testing.assert_allclose(result_bq[body_selected], model_bq[body_selected])
    np.testing.assert_allclose(result_bq[~body_selected], bq[~body_selected])
    np.testing.assert_allclose(result_pq[part_selected], model_pq[part_selected])
    np.testing.assert_allclose(result_pq[~part_selected], pq[~part_selected])
    np.testing.assert_allclose(state.body_qd.numpy(), bqd)
    np.testing.assert_allclose(state.particle_qd.numpy(), pqd)

    # World-0 mask, velocities only: symmetric, positions untouched.
    bq, bqd, pq, pqd = perturb()
    solver.reset(state, world_mask=world_mask, flags=newton.StateFlags.BODY_QD | newton.StateFlags.PARTICLE_QD)
    np.testing.assert_allclose(state.body_q.numpy(), bq)
    np.testing.assert_allclose(state.particle_q.numpy(), pq)
    result_bqd = state.body_qd.numpy()
    result_pqd = state.particle_qd.numpy()
    np.testing.assert_allclose(result_bqd[body_selected], model_bqd[body_selected])
    np.testing.assert_allclose(result_bqd[~body_selected], bqd[~body_selected])
    np.testing.assert_allclose(result_pqd[part_selected], model_pqd[part_selected])
    np.testing.assert_allclose(result_pqd[~part_selected], pqd[~part_selected])

    # world_mask=None restores every body and particle, the global range included.
    perturb()
    solver.reset(state)
    np.testing.assert_allclose(state.body_q.numpy(), model_bq)
    np.testing.assert_allclose(state.body_qd.numpy(), model_bqd)
    np.testing.assert_allclose(state.particle_q.numpy(), model_pq)
    np.testing.assert_allclose(state.particle_qd.numpy(), model_pqd)

    # The extended mask's final entry selects only the global range, both sides.
    global_mask = wp.array([False, False, True], dtype=wp.bool, device=device)
    bq, bqd, pq, pqd = perturb()
    solver.reset(state, world_mask=global_mask)
    result_bq = state.body_q.numpy()
    result_bqd = state.body_qd.numpy()
    result_pq = state.particle_q.numpy()
    result_pqd = state.particle_qd.numpy()
    np.testing.assert_allclose(result_bq[body_global], model_bq[body_global])
    np.testing.assert_allclose(result_bq[~body_global], bq[~body_global])
    np.testing.assert_allclose(result_bqd[body_global], model_bqd[body_global])
    np.testing.assert_allclose(result_bqd[~body_global], bqd[~body_global])
    np.testing.assert_allclose(result_pq[part_global], model_pq[part_global])
    np.testing.assert_allclose(result_pq[~part_global], pq[~part_global])
    np.testing.assert_allclose(result_pqd[part_global], model_pqd[part_global])
    np.testing.assert_allclose(result_pqd[~part_global], pqd[~part_global])

    if device.is_cuda:
        # A requested particle array on the wrong device fails; an unrequested one
        # never binds and is preserved.
        perturb()
        good_pqd = state.particle_qd
        state.particle_qd = wp.clone(good_pqd, device="cpu")
        with test.assertRaisesRegex(ValueError, "state.particle_qd is on device cpu"):
            solver.reset(state, flags=newton.StateFlags.PARTICLE_QD)
        solver.reset(state, flags=newton.StateFlags.PARTICLE_Q)
        np.testing.assert_allclose(state.particle_q.numpy(), model_pq)
        test.assertEqual(str(state.particle_qd.device), "cpu")
        state.particle_qd = good_pqd

        # The symmetric particle_q guard rejects before any field is written.
        _, _, pq, _ = perturb()
        good_pq = state.particle_q
        state.particle_q = wp.clone(good_pq, device="cpu")
        with test.assertRaisesRegex(ValueError, "state.particle_q is on device cpu"):
            solver.reset(state, flags=newton.StateFlags.PARTICLE_Q)
        np.testing.assert_allclose(state.particle_q.numpy(), pq)
        state.particle_q = good_pq


def _soft_reset_particle_only_and_external(test, device):
    """Verify deformable reset runs when SolverVBD performs no internal rigid integration.

    Covers a particle-only model (no bodies) and a model whose bodies are
    integrated by an external rigid solver; both take the reset path that
    early-returns before any rigid mutation, so particle restoration must happen
    beforehand.
    """
    # Particle-only model: no bodies, so internal_body_reset is False.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_grid(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.1,
        cell_y=0.1,
        mass=1.0,
    )
    builder.color()
    model = builder.finalize(device=device)
    test.assertEqual(model.body_count, 0)

    solver = newton.solvers.SolverVBD(model, iterations=0)
    state = model.state()
    model_q = model.particle_q.numpy()
    model_qd = model.particle_qd.numpy()
    moved_q = model_q.copy()
    moved_q[:, 0] += 4.0
    state.particle_q.assign(moved_q)
    state.particle_qd.assign(np.full_like(model_qd, 2.0))
    solver.reset(state)
    np.testing.assert_allclose(state.particle_q.numpy(), model_q)
    np.testing.assert_allclose(state.particle_qd.numpy(), model_qd)

    # External-rigid coupling: bodies exist but are integrated elsewhere, so the
    # rigid reset path early-returns while masked particle reset still applies.
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = template.add_body(mass=1.0)
    template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    template.add_cloth_grid(
        pos=(0.0, 0.0, 0.5),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.1,
        cell_y=0.1,
        mass=1.0,
    )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()))
    builder.color()
    model = builder.finalize(device=device)
    test.assertGreater(model.body_count, 0)

    solver = newton.solvers.SolverVBD(model, iterations=0, integrate_with_external_rigid_solver=True)
    state = model.state()
    model_q = model.particle_q.numpy()
    particle_world = model.particle_world.numpy()
    selected = particle_world == 0
    moved_q = model_q.copy()
    moved_q[:, 0] += 7.0
    state.particle_q.assign(moved_q)
    world_mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    solver.reset(state, world_mask=world_mask, flags=newton.StateFlags.PARTICLE_Q)
    result_q = state.particle_q.numpy()
    np.testing.assert_allclose(result_q[selected], model_q[selected])
    np.testing.assert_allclose(result_q[~selected], moved_q[~selected])


def _soft_reset_captured_graph_restores_particles(test, device):
    """Verify a captured masked particle reset restores selected-world defaults on replay.

    ``reset()`` launches ``reset_particle_state`` without allocation, so it is
    capturable, and the ``world_mask`` is read device-side, so a replay honors the
    same per-world selection.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    template.add_cloth_grid(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.1,
        cell_y=0.1,
        mass=1.0,
    )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()))
    builder.color()
    model = builder.finalize(device=device)
    test.assertEqual(model.body_count, 0)

    solver = newton.solvers.SolverVBD(model, iterations=0)
    state = model.state()
    model_q = model.particle_q.numpy()
    particle_world = model.particle_world.numpy()
    selected = particle_world == 0
    world_mask = wp.array([True, False, False], dtype=wp.bool, device=device)

    with wp.ScopedCapture(device=device) as capture:
        solver.reset(state, world_mask=world_mask, flags=newton.StateFlags.PARTICLE_Q)
    graph = capture.graph
    test.assertIsNotNone(graph)

    # In-place edits keep the captured buffer pointers valid; replay must restore
    # only the selected world from the model defaults.
    moved_q = model_q.copy()
    moved_q[:, 0] += 5.0
    state.particle_q.assign(moved_q)
    wp.capture_launch(graph)
    result_q = state.particle_q.numpy()
    np.testing.assert_allclose(result_q[selected], model_q[selected])
    np.testing.assert_allclose(result_q[~selected], moved_q[~selected])


def _soft_reset_then_step_advances_cloth_and_tet(test, device):
    """Verify a finite step after reset advances cloth and tet from the restored state.

    Issue #3400 requires a real solver step after a deformable reset for both cloth
    and volumetric (tet) soft bodies. The step rebaselines from the restored
    positions, so reset-then-step must reproduce a fresh step from the model
    defaults: the pre-reset perturbation must not leak through particle history.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    builder.add_cloth_grid(
        pos=(0.0, 0.0, 1.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=3,
        dim_y=3,
        cell_x=0.1,
        cell_y=0.1,
        mass=1.0,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-1,
    )
    cloth_count = len(builder.particle_q)
    builder.add_soft_grid(
        pos=wp.vec3(1.0, 0.0, 1.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=1,
        dim_y=1,
        dim_z=1,
        cell_x=0.1,
        cell_y=0.1,
        cell_z=0.1,
        density=100.0,
        k_mu=1.0e4,
        k_lambda=1.0e4,
        k_damp=1.0e-2,
    )
    builder.color()
    model = builder.finalize(device=device)
    test.assertGreater(cloth_count, 0)
    test.assertGreater(model.particle_count - cloth_count, 0)

    dt = 5.0e-3
    solver = newton.solvers.SolverVBD(model, iterations=5)
    model_q = model.particle_q.numpy()

    # Reference: one step from the model defaults.
    ref_in = model.state()
    ref_out = model.state()
    solver.step(ref_in, ref_out, None, None, dt)
    ref_q = ref_out.particle_q.numpy()
    test.assertTrue(np.all(np.isfinite(ref_q)))

    # Trial: perturb far away, reset back to the defaults, then step. Reusing the
    # same solver means its particle history holds the reference step; matching it
    # proves the reset-then-step rebaselines from the restored state.
    trial_in = model.state()
    trial_out = model.state()
    moved = model_q.copy()
    moved[:, 0] += 3.0
    trial_in.particle_q.assign(moved)
    trial_in.particle_qd.assign(np.full_like(model.particle_qd.numpy(), 1.0))
    solver.reset(trial_in)
    np.testing.assert_allclose(trial_in.particle_q.numpy(), model_q)
    solver.step(trial_in, trial_out, None, None, dt)
    trial_q = trial_out.particle_q.numpy()

    test.assertTrue(np.all(np.isfinite(trial_q)))
    np.testing.assert_allclose(trial_q, ref_q, rtol=1.0e-5, atol=1.0e-6)
    # Both deformable types advanced under gravity (not a trivial no-op).
    test.assertTrue(np.any(np.abs(ref_q[:cloth_count] - model_q[:cloth_count]) > 1.0e-8))
    test.assertTrue(np.any(np.abs(ref_q[cloth_count:] - model_q[cloth_count:]) > 1.0e-8))


def _rigid_reset_replays_captured_step(test, device):
    """A reset issued after capture is consumed by the existing step graph."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = template.add_body(mass=1.0, is_kinematic=True)
    template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()))
    builder.color()
    model = builder.finalize(device=device)

    np.testing.assert_array_equal(model.body_world.numpy(), [0, 1])

    solver = newton.solvers.SolverVBD(model, iterations=0)
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    dt = 1.0e-2

    # Finish lazy initialization and consume the constructor's initial baseline
    # before capturing the fixed state-buffer bindings used below.
    solver.step(state_in, state_out, control, None, dt)
    wp.synchronize_device(device)

    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_in, state_out, control, None, dt)
    graph = capture.graph
    test.assertIsNotNone(graph)

    # reset() runs after capture. Its device-side mask write must be visible when
    # replaying the graph, while post-reset pose preparation remains authoritative.
    world_mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    solver.reset(state_in, world_mask=world_mask, flags=0)
    reset_q = model.body_q.numpy()
    reset_q[:, 0] += 1.0
    state_in.body_q.assign(reset_q)
    state_in.body_qd.zero_()

    wp.capture_launch(graph)

    np.testing.assert_allclose(state_out.body_q.numpy(), reset_q, atol=1.0e-6)
    expected_qd = np.zeros_like(model.body_qd.numpy())
    expected_qd[1, 0] = 1.0 / dt
    np.testing.assert_allclose(state_out.body_qd.numpy(), expected_qd, rtol=1.0e-5, atol=1.0e-3)

    # The captured clear consumes reset intent once. A second replay of the same
    # graph must finite-difference an ordinary pose edit for both worlds.
    delta = 0.25
    next_q = reset_q.copy()
    next_q[:, 0] += delta
    state_in.body_q.assign(next_q)
    state_in.body_qd.zero_()

    wp.capture_launch(graph)

    np.testing.assert_allclose(state_out.body_q.numpy(), next_q, atol=1.0e-6)
    expected_qd[:, 0] = delta / dt
    np.testing.assert_allclose(state_out.body_qd.numpy(), expected_qd, rtol=1.0e-5, atol=1.0e-3)


def _rigid_contact_reset_lifecycle(test, device):
    """Verify contact-history reset and matching provenance."""
    cfg = newton.ModelBuilder.ShapeConfig(ke=100.0, kd=0.0, mu=0.5)
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = template.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
        mass=1.0,
    )
    template.add_shape_sphere(body, radius=0.1, cfg=cfg)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_ground_plane(cfg=cfg)
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()))
    builder.color()
    model = builder.finalize(device=device)
    reset_mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    dt = 1.0e-2

    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="latest")
    contacts = pipeline.contacts()
    # Dynamic bodies supply ALM support; zero iterations and gravity keep their geometry fixed.
    # A restored dual survives a step scaled only by the per-step multiplier retention.
    retention = 0.999
    solver = newton.solvers.SolverVBD(model, iterations=0, rigid_contact_history=True)
    state_in = model.state()
    state_out = model.state()

    def advance(step_contacts):
        nonlocal state_in, state_out
        solver.step(state_in, state_out, None, step_contacts, dt)
        state_in, state_out = state_out, state_in

    shape_body = model.shape_body.numpy()
    body_world = model.body_world.numpy()

    def row_worlds():
        # Each contact pairs a world-local sphere with the global ground plane, so
        # exactly one endpoint carries the owning body/world. Both worlds must be
        # represented so neither assertion below runs on an empty slice.
        n = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(n, 0)
        s0 = contacts.rigid_contact_shape0.numpy()[:n]
        s1 = contacts.rigid_contact_shape1.numpy()[:n]
        rw = np.empty(n, dtype=np.int32)
        for i, (a, b) in enumerate(zip(s0, s1, strict=True)):
            bodies = [bd for bd in (shape_body[a], shape_body[b]) if bd >= 0]
            test.assertEqual(len(bodies), 1)
            rw[i] = body_world[bodies[0]]
        test.assertTrue(bool(np.any(rw == 0)) and bool(np.any(rw == 1)))
        return n, rw

    def seed_saved_dual(selected_mag, unselected_mag):
        # Address the saved dual by each row's match slot (not row index) so the
        # proof does not assume identity matching. Require the slots to be a valid,
        # unique, in-range set so a selected row's later zero can only come from
        # reset invalidation and never from an already-unmatched row. Seed lambda as
        # ``normal * magnitude`` with the matching saved normal so the warm restore
        # is an exact identity rotation.
        n, rw = row_worlds()
        capacity = solver._prev_contact_lambda.shape[0]
        slots = contacts.rigid_contact_match_index.numpy()[:n].astype(np.int64)
        test.assertTrue(np.all(slots >= 0))
        test.assertTrue(np.all(slots < capacity))
        test.assertEqual(len(np.unique(slots)), n)
        normal = contacts.rigid_contact_normal.numpy()[:n]
        saved_lambda = np.zeros((capacity, 3), dtype=np.float32)
        saved_normal = np.zeros((capacity, 3), dtype=np.float32)
        for i in range(n):
            slot = int(slots[i])
            mag = selected_mag if rw[i] == 0 else unselected_mag
            saved_lambda[slot] = normal[i] * mag
            saved_normal[slot] = normal[i]
        solver._prev_contact_lambda.assign(saved_lambda)
        solver._prev_contact_lambda_normal.assign(np.sum(saved_lambda * saved_normal, axis=1))
        solver._prev_contact_normal.assign(saved_normal)
        return n, rw, normal

    # Frame 1: a cold warm-up populates history from the step's snapshot.
    pipeline.collide(state_in, contacts)
    row_worlds()
    advance(contacts)

    # Reset world 0, then step without contacts: the intent has no fresh geometry
    # to act on and must survive the absent buffer.
    solver.reset(state_in, world_mask=reset_mask, flags=0)
    advance(None)

    # Frame 2: first fresh refresh after reset. Selected-world rows cold-start to a
    # zero dual despite a seeded warm value (proving the intent survived the
    # contactless step); the unselected world warm-restores its seed vector.
    pipeline.collide(state_in, contacts)
    n2, rw2, normal2 = seed_saved_dual(7.0, 8.0)
    advance(contacts)
    lam2 = solver.body_body_contact_lambda.numpy()[:n2]
    expected2 = np.where(rw2[:, None] == 0, 0.0, normal2 * 8.0 * retention)
    np.testing.assert_allclose(lam2, expected2, atol=1.0e-3)
    np.testing.assert_allclose(
        solver.body_body_contact_lambda_normal.numpy()[:n2], np.where(rw2 == 0, 0.0, 8.0 * retention)
    )

    # Frame 3: the reset was one-shot, so both worlds warm-restore their seeds.
    pipeline.collide(state_in, contacts)
    n3, rw3, normal3 = seed_saved_dual(6.0, 9.0)
    advance(contacts)
    lam3 = solver.body_body_contact_lambda.numpy()[:n3]
    expected3 = np.where(rw3[:, None] == 0, normal3 * 6.0 * retention, normal3 * 9.0 * retention)
    np.testing.assert_allclose(lam3, expected3, atol=1.0e-3)

    # A disabled pipeline does not overwrite an allocated match-index array, so
    # SolverVBD must reject the buffer instead of restoring stale history.
    disabled_pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    disabled_pipeline.collide(state_in, contacts)
    test.assertEqual(contacts.contact_matching_mode, "disabled")
    with test.assertRaisesRegex(RuntimeError, "valid contact-matching provenance"):
        advance(contacts)


def _vbd_custom_attribute_registration_controls_dahl_defaults(test, device):
    """Verify zero Dahl defaults and rejection of the removed compatibility option."""
    del device

    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    test.assertNotIn("vbd:joint_is_hard", builder.custom_attributes)
    test.assertIn("vbd:dahl_eps_max", builder.custom_attributes)
    test.assertIn("vbd:dahl_tau", builder.custom_attributes)
    test.assertEqual(builder.custom_attributes["vbd:dahl_eps_max"].default, 0.0)
    test.assertEqual(builder.custom_attributes["vbd:dahl_tau"].default, 0.0)

    with test.assertRaisesRegex(TypeError, "dahl_defaults_enabled"):
        newton.solvers.SolverVBD.register_custom_attributes(newton.ModelBuilder(), dahl_defaults_enabled=True)


@requires("pxr.Usd")
class TestVBDUsdParsing(unittest.TestCase):
    def test_scene_attributes_configure_solver(self):
        """Parse authored VBD scene values while preserving explicit solver overrides."""
        model = self._build_scene_model(
            {
                "newton:vbd:rigid:contactHistory": True,
                "newton:vbd:rigid:jointLinearStiffness": 120000.0,
                "newton:vbd:rigid:jointAngularStiffness": 130000.0,
                "newton:vbd:rigid:jointLinearDamping": 14.0,
                "newton:vbd:rigid:jointAngularDamping": 15.0,
            },
            with_body=True,
        )

        self.assertTrue(bool(model.vbd.rigid_contact_history.numpy()[0]))
        self.assertAlmostEqual(float(model.vbd.rigid_joint_linear_ke.numpy()[0]), 120000.0)
        self.assertAlmostEqual(float(model.vbd.rigid_joint_angular_ke.numpy()[0]), 130000.0)
        self.assertAlmostEqual(float(model.vbd.rigid_joint_linear_kd.numpy()[0]), 14.0)
        self.assertAlmostEqual(float(model.vbd.rigid_joint_angular_kd.numpy()[0]), 15.0)

        solver = newton.solvers.SolverVBD(model)
        self.assertTrue(solver.rigid_contact_history)
        self.assertAlmostEqual(solver.rigid_joint_linear_ke, 120000.0)
        self.assertAlmostEqual(solver.rigid_joint_angular_ke, 130000.0)
        self.assertAlmostEqual(solver.rigid_joint_linear_kd, 14.0)
        self.assertAlmostEqual(solver.rigid_joint_angular_kd, 15.0)

        solver = newton.solvers.SolverVBD(
            model,
            rigid_contact_history=False,
            rigid_joint_linear_ke=220000.0,
            rigid_joint_angular_ke=230000.0,
            rigid_joint_linear_kd=24.0,
            rigid_joint_angular_kd=25.0,
        )
        self.assertFalse(solver.rigid_contact_history)
        self.assertAlmostEqual(solver.rigid_joint_linear_ke, 220000.0)
        self.assertAlmostEqual(solver.rigid_joint_angular_ke, 230000.0)
        self.assertAlmostEqual(solver.rigid_joint_linear_kd, 24.0)
        self.assertAlmostEqual(solver.rigid_joint_angular_kd, 25.0)

    def _build_scene_model(self, authored_values, with_body=False, schema="NewtonVbdSceneAPI"):
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        scene = UsdPhysics.Scene.Define(stage, "/Scene").GetPrim()
        scene.ApplyAPI(schema)
        if with_body:
            body = UsdGeom.Cube.Define(stage, "/Body").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body)
            UsdPhysics.CollisionAPI.Apply(body)
        for name, value in authored_values.items():
            scene.GetAttribute(name).Set(value)
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        builder.add_usd(stage, load_visual_shapes=False)
        if with_body:
            builder.color()
        return builder.finalize(device="cpu")

    def test_scene_iterations_precedence(self):
        """Resolve USD iterations and reject invalid scene counts unless overridden."""
        for authored, expected in ((None, 10), (-1, 10), (23, 23)):
            values = {} if authored is None else {"newton:maxSolverIterations": authored}
            model = self._build_scene_model(values, schema="NewtonSceneAPI")
            with self.subTest(authored=authored):
                self.assertEqual(newton.solvers.SolverVBD(model).iterations, expected)
        self.assertEqual(newton.solvers.SolverVBD(model, iterations=None).iterations, 23)
        # An explicit default must override a different scene value.
        self.assertEqual(newton.solvers.SolverVBD(model, iterations=10).iterations, 10)

        for invalid in (0, -2):
            model = self._build_scene_model({"newton:maxSolverIterations": invalid}, schema="NewtonSceneAPI")
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "newton:maxSolverIterations"):
                    newton.solvers.SolverVBD(model)
                self.assertEqual(newton.solvers.SolverVBD(model, iterations=10).iterations, 10)

        # Python-built models need neither USD nor custom-attribute registration.
        model = newton.ModelBuilder().finalize(device="cpu")
        self.assertEqual(newton.solvers.SolverVBD(model).iterations, 10)

    def test_registered_defaults_match_schema_fallbacks(self):
        """With the API applied but nothing authored, registered defaults match the schema's fallbacks."""
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        scene = UsdPhysics.Scene.Define(stage, "/Scene").GetPrim()
        scene.ApplyAPI("NewtonVbdSceneAPI")
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        for key, attribute in builder.custom_attributes.items():
            if attribute.namespace != "vbd" or not attribute.usd_attribute_name.startswith("newton:vbd:rigid:"):
                continue
            with self.subTest(attribute=key):
                fallback = scene.GetAttribute(attribute.usd_attribute_name).Get()
                self.assertIsNotNone(fallback)
                self.assertAlmostEqual(float(attribute.default), float(fallback), places=3)

    def test_invalid_scene_values_are_rejected(self):
        """Negative or non-finite scene stiffness/damping raises; an explicit argument overrides it."""
        for usd_name, arg in (
            ("newton:vbd:rigid:jointLinearStiffness", "rigid_joint_linear_ke"),
            ("newton:vbd:rigid:jointAngularStiffness", "rigid_joint_angular_ke"),
            ("newton:vbd:rigid:jointLinearDamping", "rigid_joint_linear_kd"),
            ("newton:vbd:rigid:jointAngularDamping", "rigid_joint_angular_kd"),
        ):
            for bad in (-1.0, float("inf"), float("nan")):
                with self.subTest(attribute=usd_name, value=bad):
                    model = self._build_scene_model({usd_name: bad})
                    with self.assertRaisesRegex(ValueError, usd_name):
                        newton.solvers.SolverVBD(model)
                    newton.solvers.SolverVBD(model, **{arg: 1.0})

    def test_scene_contact_history_ignored_without_rigid_integration(self):
        """A body-free model ignores scene history even when given a collision pipeline."""
        model = self._build_scene_model({"newton:vbd:rigid:contactHistory": True})
        self.assertEqual(model.body_count, 0)
        solver = newton.solvers.SolverVBD(model, collision_pipeline=newton.CollisionPipeline(model))
        self.assertFalse(solver.rigid_contact_history)

    def test_scene_contact_history_ignored_with_external_rigid_solver(self):
        """External rigid integration disables scene-authored contact history."""
        model = self._build_scene_model({"newton:vbd:rigid:contactHistory": True}, with_body=True)
        self.assertGreater(model.body_count, 0)
        solver = newton.solvers.SolverVBD(
            model,
            collision_pipeline=newton.CollisionPipeline(model),
            integrate_with_external_rigid_solver=True,
        )
        self.assertFalse(solver.rigid_contact_history)

    def test_scene_contact_history_error_names_scene_attribute(self):
        """The matching error identifies a scene-authored contact-history value."""
        model = self._build_scene_model({"newton:vbd:rigid:contactHistory": True}, with_body=True)
        self.assertGreater(model.body_count, 0)
        with self.assertRaisesRegex(ValueError, "newton:vbd:rigid:contactHistory"):
            newton.solvers.SolverVBD(model, collision_pipeline=newton.CollisionPipeline(model))


def _make_vbd_dahl_detection_model(device, *, dahl_eps_max=None, dahl_tau=None):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)

    parent = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    child = builder.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(parent, hx=0.1, hy=0.1, hz=0.1)
    builder.add_shape_box(child, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_rod(
        parent,
        child,
        parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
        bend_stiffness=1.0,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    if dahl_eps_max is not None:
        model.vbd.dahl_eps_max.fill_(float(dahl_eps_max))
    if dahl_tau is not None:
        model.vbd.dahl_tau.fill_(float(dahl_tau))
    return model


def _vbd_dahl_detection_requires_positive_values(test, device):
    model = _make_vbd_dahl_detection_model(device)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = newton.solvers.SolverVBD(model)
    test.assertFalse(solver.enable_dahl_friction)

    model = _make_vbd_dahl_detection_model(device, dahl_eps_max=0.5)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = newton.solvers.SolverVBD(model)
    test.assertFalse(solver.enable_dahl_friction)

    model = _make_vbd_dahl_detection_model(device, dahl_tau=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = newton.solvers.SolverVBD(model)
    test.assertFalse(solver.enable_dahl_friction)

    model = _make_vbd_dahl_detection_model(device, dahl_eps_max=0.5, dahl_tau=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = newton.solvers.SolverVBD(model)
    test.assertTrue(solver.enable_dahl_friction)


def _rigid_reset_cable_history(test, device):
    """Reset defers the cable tuple, then rebaselines it from the post-reset pose."""
    model = _make_vbd_dahl_detection_model(device, dahl_eps_max=0.5, dahl_tau=1.0)
    solver = newton.solvers.SolverVBD(model, iterations=0)

    state_in = model.state()
    state_out = model.state()

    # Default VBD registration for Dahl leaves optional rod relaxation storage unallocated.
    for owner in (model, state_in, state_out):
        test.assertFalse(any(name.startswith("relaxation_") for name in dir(getattr(owner, "vbd", None))))

    # Warm one step at pose A (the straight rest pose).
    solver.step(state_in, state_out, None, None, 1.0e-2)

    # Seed a distinct nonzero friction tuple so both the deferral and the later
    # rebaseline are observable (an immediate clear would zero these at reset).
    kappa_seed = solver.joint_kappa_prev.numpy()
    sigma_seed = solver.joint_sigma_prev.numpy()
    dkappa_seed = solver.joint_dkappa_prev.numpy()
    kappa_seed[0] = [0.15, -0.2, 0.25]
    sigma_seed[0] = [0.3, -0.4, 0.5]
    dkappa_seed[0] = [0.6, 0.7, -0.8]
    solver.joint_kappa_prev.assign(kappa_seed)
    solver.joint_sigma_prev.assign(sigma_seed)
    solver.joint_dkappa_prev.assign(dkappa_seed)

    # Reset at pose A defers the whole tuple: nothing changes until the next step.
    solver.reset(state_out, flags=0)
    np.testing.assert_allclose(solver.joint_kappa_prev.numpy()[0], [0.15, -0.2, 0.25], atol=1.0e-6)
    np.testing.assert_allclose(solver.joint_sigma_prev.numpy()[0], [0.3, -0.4, 0.5], atol=1.0e-6)
    np.testing.assert_allclose(solver.joint_dkappa_prev.numpy()[0], [0.6, 0.7, -0.8], atol=1.0e-6)

    # Pose editing happens after reset: rotate the child +1 radian about z.
    posed_q = state_out.body_q.numpy()
    posed_q[1, 3:] = [0.0, 0.0, math.sin(0.5), math.cos(0.5)]
    state_out.body_q.assign(posed_q)
    state_out.body_qd.zero_()

    # Poison the per-step Dahl stress output; the rebaseline step must recompute it.
    sigma_start_poison = solver.joint_sigma_start.numpy()
    sigma_start_poison[0] = [9.0, -8.0, 7.0]
    solver.joint_sigma_start.assign(sigma_start_poison)

    reset_state_out = model.state()
    solver.step(state_out, reset_state_out, None, None, 1.0e-2)

    # The step rebaselines curvature from the post-reset pose (a +1 rad z bend) and
    # clears stress, increment, and the recomputed per-step stress output.
    np.testing.assert_allclose(solver.joint_sigma_start.numpy()[0], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(solver.joint_kappa_prev.numpy()[0], [0.0, 0.0, 1.0], atol=1.0e-3)
    np.testing.assert_allclose(solver.joint_sigma_prev.numpy()[0], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(solver.joint_dkappa_prev.numpy()[0], 0.0, atol=1.0e-6)


def _rigid_contact_history_snapshot_copies_active_rows(test, device):
    """Snapshot writes solved state by active contact row and leaves inactive rows untouched."""
    with wp.ScopedDevice(device):
        contact_count = wp.array([2], dtype=int, device=device)
        normal = wp.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
        lam = wp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=wp.vec3, device=device)
        lam_angular = wp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]], dtype=wp.vec3, device=device)

        prev_lambda = wp.zeros(3, dtype=wp.vec3, device=device)
        prev_lambda_normal = wp.zeros(3, dtype=float, device=device)
        prev_lambda_angular = wp.zeros(3, dtype=wp.vec3, device=device)
        prev_normal = wp.zeros(3, dtype=wp.vec3, device=device)
        history_frame = wp.zeros(2, dtype=wp.int32, device=device)

        wp.launch(
            snapshot_body_body_contact_history,
            dim=3,
            inputs=[
                contact_count,
                normal,
                lam,
                wp.array([3.0, 5.0, 7.0], dtype=float, device=device),
                lam_angular,
                wp.array([7], dtype=wp.int32, device=device),
                3,
            ],
            outputs=[
                prev_lambda,
                prev_lambda_normal,
                prev_lambda_angular,
                prev_normal,
                history_frame,
            ],
            device=device,
        )

        np.testing.assert_allclose(prev_lambda.numpy()[:2], lam.numpy()[:2])
        np.testing.assert_allclose(prev_lambda_angular.numpy()[:2], lam_angular.numpy()[:2])
        np.testing.assert_allclose(prev_normal.numpy()[:2], normal.numpy()[:2])
        np.testing.assert_array_equal(prev_lambda_normal.numpy(), [3.0, 5.0, 0.0])
        np.testing.assert_allclose(prev_lambda.numpy()[2], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(prev_lambda_angular.numpy()[2], [0.0, 0.0, 0.0])
        # The snapshotted contact set: buffer id and its contact generation.
        np.testing.assert_array_equal(history_frame.numpy(), [3, 7])


def _capsule_axial_spin_dissipates_via_friction(test, device):
    """An axially-spinning capsule on its side must dissipate spin via Coulomb friction.

    Lays a capsule on the ground (long axis along world X), gives it pure angular
    velocity about that axis (no linear velocity), and checks that translational
    friction couples the spin to lateral motion: angular velocity decays and the
    capsule translates in -Y.
    """
    radius = 0.3
    half_height = 0.7
    omega_init = 5.0  # rad/s about world X (capsule's long axis)

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 1.0e6
    builder.default_shape_cfg.kd = 0.0
    builder.default_shape_cfg.mu = 0.5
    builder.default_shape_cfg.mu_torsional = 0.0
    builder.default_shape_cfg.mu_rolling = 0.0
    builder.add_ground_plane()

    half = 0.5 * (math.pi / 2)
    q_side = wp.quat(0.0, math.sin(half), 0.0, math.cos(half))
    body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, radius), q=q_side))
    builder.add_shape_capsule(body, radius=radius, half_height=half_height)
    builder.color()

    with wp.ScopedDevice(device):
        model = builder.finalize()
        solver = newton.solvers.SolverVBD(
            model,
            iterations=10,
        )
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

        init_qd = state_0.body_qd.numpy().copy()
        init_qd[0] = [0.0, 0.0, 0.0, omega_init, 0.0, 0.0]
        state_0.body_qd = wp.array(init_qd, dtype=wp.spatial_vector)

        sim_dt = 1.0e-3
        for _ in range(500):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

        qd = state_0.body_qd.numpy()[0]

    v_y = float(qd[1])
    omega_x = float(qd[3])

    test.assertLess(v_y, -0.1, f"capsule failed to translate under axial spin (v_y={v_y:.4f}, omega_x={omega_x:.4f})")
    test.assertLess(omega_x, 4.0, f"axial spin failed to dissipate (omega_x={omega_x:.4f}, v_y={v_y:.4f})")


def _simulate_vbd_angular_friction(device, channel, coefficient):
    """Simulate rotation resisted by one angular contact-friction channel."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
    builder.default_shape_cfg.ke = 5.0e5
    builder.default_shape_cfg.kd = 100.0
    builder.default_shape_cfg.mu = 0.0
    builder.default_shape_cfg.mu_torsional = coefficient if channel == "torsional" else 0.0
    builder.default_shape_cfg.mu_rolling = coefficient if channel == "rolling" else 0.0
    builder.add_ground_plane()
    if channel == "torsional":
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.1)
        angular_axis = 5
    else:
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.2)
        angular_axis = 3
    builder.color()

    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(
        model,
        iterations=10,
    )
    state_in = model.state()
    state_out = model.state()
    velocity = state_in.body_qd.numpy()
    velocity[body, angular_axis] = 8.0
    state_in.body_qd.assign(velocity)

    dt = 1.0 / 120.0
    for _ in range(30):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, dt)
        state_in, state_out = state_out, state_in

    return float(abs(state_in.body_qd.numpy()[body, angular_axis]))


def _angular_friction_slows_rotation_without_sliding(test, device):
    """Verify each angular channel slows its matching rotation with sliding disabled."""
    for channel in ("torsional", "rolling"):
        unresisted = _simulate_vbd_angular_friction(device, channel, 0.0)
        resisted = _simulate_vbd_angular_friction(device, channel, 0.05)
        test.assertGreater(unresisted, 6.0, msg=channel)
        test.assertLess(resisted, 0.7 * unresisted, msg=channel)


def _rolling_friction_stores_no_torsional_couple(test, device):
    """Verify a spin about a tilted contact normal leaves a rolling-only multiplier tangential."""
    normal = np.ones(3) / math.sqrt(3.0)
    radius = 0.5
    mass = 500.0
    ke = 1.0e7
    mu_rolling = 1.0e-6
    builder = newton.ModelBuilder(gravity=tuple(-9.81 * normal))
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, ke=ke, kd=0.0, mu=0.0, mu_torsional=0.0, mu_rolling=mu_rolling)
    cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
    builder.add_shape_plane(plane=(*normal, 0.0), width=0.0, length=0.0, cfg=cfg)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(*(normal * (radius - mass * 9.81 / ke))), wp.quat_identity()),
        mass=mass,
        inertia=wp.mat33(50.0 * np.eye(3)),
        lock_inertia=True,
    )
    builder.add_shape_sphere(body, radius=radius, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=2)
    state_in, state_out = model.state(), model.state()
    velocity = state_in.body_qd.numpy()
    velocity[body, 3:] = 20.0 * normal
    state_in.body_qd.assign(velocity)

    # The rolling rho is about 2e7 N*m/rad here, so a float32 residual of the spin would fill the limit.
    for _ in range(4):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, 1.0 / 600.0)
        state_in, state_out = state_out, state_in
        contact_normal = contacts.rigid_contact_normal.numpy()[0]
        rolling_limit = mu_rolling * float(np.dot(solver.body_body_contact_lambda.numpy()[0], contact_normal))
        test.assertGreater(rolling_limit, 0.0)
        couple = solver.body_body_contact_lambda_angular.numpy()[0]
        test.assertLess(abs(float(np.dot(couple, contact_normal))), 1.0e-3 * rolling_limit)


def _torsional_friction_holds_against_stiff_drive(test, device):
    """Verify torsional friction resists a sub-limit articulated drive."""
    radius = 0.2
    dt = 1.0 / 120.0
    mu_angular = 10.0
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.default_shape_cfg.ke = 5.0e5
    builder.default_shape_cfg.kd = 0.0
    builder.default_shape_cfg.mu = 0.0
    builder.default_shape_cfg.mu_torsional = mu_angular
    builder.default_shape_cfg.mu_rolling = 0.0
    builder.default_shape_cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL
    builder.add_ground_plane()

    center = wp.vec3(0.0, 0.0, radius - 1.0e-5)
    body = builder.add_link(xform=wp.transform(center, wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius)
    joint = builder.add_joint_revolute(
        -1,
        body,
        parent_xform=wp.transform(center, wp.quat_identity()),
        child_xform=wp.transform_identity(),
        axis=newton.Axis.Z,
        target_ke=1.0,
        target_kd=0.0,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)

    inertia = float(model.body_inertia.numpy()[body, 2, 2])
    inertial_rho = inertia / (dt * dt)
    angular_start = int(model.joint_qd_start.numpy()[joint])
    target_ke = model.joint_target_ke.numpy()
    # Compliant drive auto-rho makes its effective stiffness 0.9 of authored ke.
    target_ke[angular_start] = 100.0 * inertial_rho / 0.9
    model.joint_target_ke.assign(target_ke)

    pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(
        model,
        iterations=32,
        rigid_contact_history=True,
    )
    state_in, state_out = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    for _ in range(10):
        state_in.clear_forces()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, control, contacts, dt)
        state_in, state_out = state_out, state_in

    pipeline.collide(state_in, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)

    normal = contacts.rigid_contact_normal.numpy()[0]
    normal_load = max(float(np.dot(solver.body_body_contact_lambda.numpy()[0], normal)), 0.0)
    test.assertGreater(normal_load, 0.0)
    required_torque = 0.2 * mu_angular * normal_load
    target_angle = required_torque / (100.0 * inertial_rho)
    target_index = int(model.joint_target_q_start.numpy()[joint])
    targets = control.joint_target_q.numpy()
    targets[target_index] = target_angle
    control.joint_target_q.assign(targets)

    solver.iterations = 10
    state_in.clear_forces()
    solver.step(state_in, state_out, control, contacts, dt)

    yaw_increment = abs(float(state_out.body_qd.numpy()[body, 5])) * dt
    test.assertLess(yaw_increment, 0.01 * target_angle)
    normal_load = max(float(np.dot(solver.body_body_contact_lambda.numpy()[0], normal)), 0.0)
    torsional_torque = abs(float(np.dot(solver.body_body_contact_lambda_angular.numpy()[0], normal)))
    torque_recovery = torsional_torque / required_torque
    test.assertGreater(torque_recovery, 0.8)
    test.assertLess(torque_recovery, 1.2)
    test.assertLess(torsional_torque, mu_angular * normal_load)

    # A refreshed rho is for later sweeps. On single-sweep steps the dual update must keep the rho its
    # body solve used, or the stored couple overshoots and the next step swings the body back.
    solver.iterations = 1
    targets[target_index] = 2.0 * target_angle
    control.joint_target_q.assign(targets)
    yaw = []
    for _ in range(2):
        state_in, state_out = state_out, state_in
        state_in.clear_forces()
        solver.step(state_in, state_out, control, contacts, dt)
        yaw.append(abs(float(state_out.body_qd.numpy()[body, 5])))
    test.assertLess(yaw[1], 0.1 * yaw[0])


def _collect_rigid_contact_forces_reports_solved_angular_reaction(test, device):
    """Verify reporting preserves solved angular reactions only on active rows."""
    dt = 0.001
    inertia = 0.01
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, ke=5.0e5, kd=0.0, mu=0.0, mu_torsional=0.01, mu_rolling=0.01)
    cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.2 - 9.81 / cfg.ke), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(inertia * np.eye(3)),
        lock_inertia=True,
    )
    builder.add_shape_sphere(body, radius=0.2, cfg=cfg)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, contact_matching="latest")
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=32, rigid_contact_history=True)
    state_in, state_out = model.state(), model.state()
    for _ in range(8):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, dt)
        state_in, state_out = state_out, state_in

    # A single sweep leaves a nonzero increment, exposing an extra projection.
    applied_torque = np.array([0.02, 0.03, 0.04], dtype=np.float32)
    state_in.body_f.assign(np.concatenate((np.zeros(3), applied_torque)).reshape(1, 6))
    body_q_prev = wp.clone(state_in.body_q)
    omega_prev = state_in.body_qd.numpy()[body, 3:].copy()
    solver.iterations = 1
    pipeline.collide(state_in, contacts)
    observables = solver.observables(contacts=contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F})
    solver.step(state_in, state_out, None, contacts, dt, observables=observables)
    body0, body1, _, _, force1, count = solver.collect_rigid_contact_forces(state_out.body_q, body_q_prev, contacts, dt)

    test.assertEqual(int(count.numpy()[0]), 1)
    sign = 1.0 if int(body1.numpy()[0]) == body else -1.0
    expected = inertia * (state_out.body_qd.numpy()[body, 3:] - omega_prev) / dt - applied_torque
    test.assertGreater(float(np.linalg.norm(expected)), 0.01)
    np.testing.assert_allclose(sign * solver.body_body_contact_lambda_angular.numpy()[0], expected, atol=1.0e-6)
    np.testing.assert_allclose(sign * solver._rigid_contact_pure_torque_on_body1.numpy()[0], expected, atol=1.0e-6)

    # The public wrench is on body 0: the force moment plus the opposite pure couple.
    body0_index = int(body0.numpy()[0])
    poses = state_out.body_q.numpy()
    reference = (
        _transform_contact_point_np(poses, body0_index, model.body_com.numpy()[body0_index])
        if body0_index >= 0
        else np.zeros(3)
    )
    point0 = _transform_contact_point_np(poses, body0_index, contacts.rigid_contact_point0.numpy()[0])
    force0 = -force1.numpy()[0]
    expected_torque0 = np.cross(point0 - reference, force0) - sign * expected
    np.testing.assert_allclose(
        observables.contact_f.numpy()[0],
        np.concatenate((force0, expected_torque0)),
        atol=1.0e-6,
    )

    # A separating contact retains its elastic support and angular couple even at high damping.
    normal = contacts.rigid_contact_normal.numpy()[0]
    separating_prev = state_out.body_q.numpy().copy()
    separating_prev[body, :3] -= sign * 0.01 * normal
    separating_prev = wp.array(separating_prev, dtype=wp.transform, device=device)
    saved_kd = solver.body_body_contact_material_kd.numpy().copy()
    solver.body_body_contact_material_kd.fill_(1.0e4)
    _, _, _, _, force, _ = solver.collect_rigid_contact_forces(state_out.body_q, separating_prev, contacts, dt)
    test.assertGreater(float(np.dot(force.numpy()[0], normal)), 0.0)
    np.testing.assert_array_equal(
        solver._rigid_contact_pure_torque_on_body1.numpy()[0], solver.body_body_contact_lambda_angular.numpy()[0]
    )
    solver.body_body_contact_material_kd.assign(saved_kd)

    # Retained multipliers must not produce a couple after the primal row releases.
    test.assertGreater(float(np.linalg.norm(solver.body_body_contact_lambda.numpy()[0])), 0.0)
    separated_q = state_out.body_q.numpy()
    separated_q[body, 2] += 1.0
    state_out.body_q.assign(separated_q)
    _, _, _, _, force, _ = solver.collect_rigid_contact_forces(state_out.body_q, body_q_prev, contacts, dt)
    np.testing.assert_array_equal(force.numpy()[0], np.zeros(3))
    np.testing.assert_array_equal(solver._rigid_contact_pure_torque_on_body1.numpy()[0], np.zeros(3))
    np.testing.assert_allclose(sign * solver.body_body_contact_lambda_angular.numpy()[0], expected, atol=1.0e-6)


def _vbd_proxy_harvest_adds_pure_contact_torque(test, device):
    """Verify proxy harvesting preserves normal/sliding moments and the angular couple."""
    with wp.ScopedDevice(device):
        count = wp.array([1], dtype=wp.int32, device=device)
        body0 = wp.array([0], dtype=wp.int32, device=device)
        body1 = wp.array([1], dtype=wp.int32, device=device)
        point0 = wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
        point1 = wp.array([[2.0, 0.0, 0.0]], dtype=wp.vec3, device=device)
        force_on_body1 = wp.array([[0.0, 1.0, 0.0]], dtype=wp.vec3, device=device)
        pure_torque_on_body1 = wp.array([[0.0, 0.0, 3.0]], dtype=wp.vec3, device=device)
        offset0 = wp.array([[0.1, 0.0, 0.0]], dtype=wp.vec3, device=device)
        offset1 = wp.array([[-0.1, 0.0, 0.0]], dtype=wp.vec3, device=device)
        inv_mass = wp.ones(2, dtype=float, device=device)
        body_com = wp.zeros(2, dtype=wp.vec3, device=device)
        body_q = wp.array([wp.transform_identity()] * 2, dtype=wp.transform, device=device)

        for proxy_body, normal, expected_wrench in (
            (0, (0.0, 0.0, 1.0), np.array([0.0, -1.0, 0.0, 0.0, 0.0, -4.0])),
            (1, (0.0, 0.0, 1.0), np.array([0.0, 1.0, 0.0, 0.0, 0.0, 5.0])),
            (0, (0.0, 1.0, 0.0), np.array([0.0, -1.0, 0.0, 0.0, 0.0, -3.9])),
            (1, (0.0, 1.0, 0.0), np.array([0.0, 1.0, 0.0, 0.0, 0.0, 5.1])),
        ):
            flags = np.zeros(2, dtype=np.int32)
            flags[proxy_body] = int(newton.BodyFlags.PROXY)
            mapping = np.full(2, -1, dtype=np.int32)
            mapping[proxy_body] = 0
            out_wrench = wp.zeros(1, dtype=wp.spatial_vector, device=device)
            wp.launch(
                _harvest_vbd_proxy_wrenches_kernel,
                dim=1,
                inputs=[
                    count,
                    body0,
                    body1,
                    point0,
                    point1,
                    force_on_body1,
                    pure_torque_on_body1,
                    wp.array([normal], dtype=wp.vec3, device=device),
                    offset0,
                    offset1,
                    inv_mass,
                    wp.array(flags, dtype=wp.int32, device=device),
                    wp.array(mapping, dtype=wp.int32, device=device),
                    int(newton.BodyFlags.PROXY),
                    body_com,
                    body_q,
                ],
                outputs=[out_wrench],
                device=device,
            )
            np.testing.assert_allclose(out_wrench.numpy()[0], expected_wrench, atol=1.0e-6)


def _yawed_cable_does_not_inject_energy(test, device):
    """A yawed finite-radius cable settling on a plane must not gain kinetic energy.

    With zero friction there is no energy source, so kinetic energy must decay to rest. A
    non-conservative contact response would instead pump energy and blow the cable up
    through the compliant contact response.
    """
    num_segments = 12
    segment_length = 0.5 / 19.0
    radius = 0.005
    yaw = math.radians(10.0)
    substeps = 8
    sim_dt = 1.0 / 100.0 / substeps
    num_frames = 200
    settle_frames = 50

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.density = 100.0
    cfg.mu = 0.0
    cfg.mu_torsional = 0.0
    cfg.mu_rolling = 0.0
    cfg.ke = 1.0e3
    cfg.kd = 1.0
    cfg.kf = 0.0
    builder.add_shape_plane(body=-1, cfg=cfg)

    length = num_segments * segment_length
    direction = wp.vec3(float(math.cos(yaw)), float(math.sin(yaw)), 0.0)
    center = wp.vec3(0.0, 0.0, radius + 0.05)
    start = center - 0.5 * length * direction
    rod = newton.Rod.create_straight(
        start=start,
        direction=direction,
        length=length,
        segment_count=num_segments,
        radius=radius,
    )
    bodies, _joints = builder.add_rod(
        rod=rod,
        cfg=cfg,
        stretch_stiffness=1.0e6,
        stretch_damping=1.0e-4,
        bend_stiffness=1.0e-4,
        bend_damping=1.0e-4,
        label="cable",
    )
    builder.color(balance_colors=False)

    with wp.ScopedDevice(device):
        model = builder.finalize()
        solver = newton.solvers.SolverVBD(
            model,
            iterations=20,
        )
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

        masses = model.body_mass.numpy()
        inertias = model.body_inertia.numpy()
        body_idx = [int(b) for b in bodies]

        def kinetic_energy() -> float:
            qd = state_0.body_qd.numpy()
            ke = 0.0
            for b in body_idx:
                vel = qd[b, 0:3]
                omega = qd[b, 3:6]
                ke += 0.5 * float(masses[b]) * float(vel @ vel)
                ke += 0.5 * float(omega @ (inertias[b] @ omega))
            return ke

        max_ke_settled = 0.0
        for frame in range(num_frames):
            for _ in range(substeps):
                state_0.clear_forces()
                collision_pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, sim_dt)
                state_0, state_1 = state_1, state_0
            if frame >= settle_frames:
                max_ke_settled = max(max_ke_settled, kinetic_energy())

        final_ke = kinetic_energy()

    test.assertTrue(np.isfinite(final_ke), f"cable kinetic energy became non-finite ({final_ke})")
    test.assertLess(
        max_ke_settled,
        1.0e-3,
        f"yawed cable injected kinetic energy (max settled KE={max_ke_settled:.3e})",
    )


def _collect_rigid_contact_forces_reports_surface_points(test, device):
    """Rigid contact force reporting returns the same surface anchors used by the solve."""
    radius = 0.3

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 1.0e6
    builder.default_shape_cfg.kd = 1.0e1
    builder.default_shape_cfg.mu = 0.5
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.95 * radius), q=wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius)
    builder.color()

    with wp.ScopedDevice(device):
        model = builder.finalize()
        model.set_gravity((0.0, 0.0, 0.0))
        solver = newton.solvers.SolverVBD(model, iterations=2)
        state_0 = model.state()
        state_1 = model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

        collision_pipeline.collide(state_0, contacts)
        body_q_prev_snapshot = wp.clone(solver.body_q_prev)
        solver.step(state_0, state_1, control, contacts, 1.0e-3)

        c_b0, c_b1, c_p0w, c_p1w, _c_force, c_count = solver.collect_rigid_contact_forces(
            state_1.body_q, body_q_prev_snapshot, contacts, 1.0e-3
        )

        count = int(c_count.numpy()[0])
        body_q_np = state_1.body_q.numpy()
        body0_np = c_b0.numpy()
        body1_np = c_b1.numpy()
        reported0_np = c_p0w.numpy()
        reported1_np = c_p1w.numpy()
        point0_np = contacts.rigid_contact_point0.numpy()
        point1_np = contacts.rigid_contact_point1.numpy()
        offset0_np = contacts.rigid_contact_offset0.numpy()
        offset1_np = contacts.rigid_contact_offset1.numpy()

    test.assertGreater(count, 0, msg="Expected at least one sphere-ground rigid contact")
    max_offset = np.max(
        np.concatenate(
            [
                np.linalg.norm(offset0_np[:count], axis=1),
                np.linalg.norm(offset1_np[:count], axis=1),
            ]
        )
    )
    test.assertGreater(max_offset, 1.0e-4, msg="Test requires a contact with a non-zero surface offset")

    expected0 = np.empty((count, 3), dtype=np.float64)
    expected1 = np.empty((count, 3), dtype=np.float64)
    for i in range(count):
        expected0[i] = _transform_contact_point_np(body_q_np, int(body0_np[i]), point0_np[i] + offset0_np[i])
        expected1[i] = _transform_contact_point_np(body_q_np, int(body1_np[i]), point1_np[i] + offset1_np[i])

    np.testing.assert_allclose(reported0_np[:count], expected0, atol=1.0e-5)
    np.testing.assert_allclose(reported1_np[:count], expected1, atol=1.0e-5)


def _body_body_contact_lists_skip_static_kinematic(test, device):
    """An immovable body must not cause a spurious per-body list overflow."""
    buffer_pre_alloc = 1
    # Effective inverse mass folds together zero-mass and kinematic bodies.
    # Bodies 0 and 2 are dynamic; body 1 is immovable.
    body_inv_mass_effective = wp.array([1.0, 0.0, 1.0], dtype=float, device=device)
    body_colors = wp.zeros(3, dtype=wp.int32, device=device)
    shape_body = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    # Both contacts touch body 1, but each dynamic body has only one contact.
    rigid_contact_count = wp.array([2], dtype=int, device=device)
    rigid_contact_shape0 = wp.array([0, 1], dtype=int, device=device)
    rigid_contact_shape1 = wp.array([1, 2], dtype=int, device=device)

    body_contact_counts = wp.zeros(3, dtype=wp.int32, device=device)
    body_contact_indices = wp.full(3 * buffer_pre_alloc, -1, dtype=wp.int32, device=device)
    body_contact_bodies = wp.full(3 * buffer_pre_alloc, wp.vec3i(-1, -1, -1), dtype=wp.vec3i, device=device)
    body_contact_overflow_max = wp.zeros(1, dtype=wp.int32, device=device)

    wp.launch(
        build_body_body_contact_lists,
        dim=2,
        inputs=[
            rigid_contact_count,
            rigid_contact_shape0,
            rigid_contact_shape1,
            shape_body,
            body_inv_mass_effective,
            body_colors,
            buffer_pre_alloc,
        ],
        outputs=[body_contact_counts, body_contact_indices, body_contact_bodies, body_contact_overflow_max],
        device=device,
    )

    np.testing.assert_array_equal(body_contact_counts.numpy(), np.array([1, 0, 1], dtype=np.int32))
    np.testing.assert_array_equal(body_contact_indices.numpy(), np.array([0, -1, 1], dtype=np.int32))
    # Each entry carries its contact's body pair and no same-color flag, as one endpoint is immovable;
    # the immovable body's slot stays untouched.
    expected_entries = np.array([[0, 1, 0], [-1, -1, -1], [1, 2, 0]], dtype=np.int32)
    np.testing.assert_array_equal(body_contact_bodies.numpy(), expected_entries)
    test.assertEqual(int(body_contact_overflow_max.numpy()[0]), 0)


def _body_body_contact_lists_flag_same_color_pairs(test, device):
    """Flag only contacts between two dynamic bodies of one color as same-color pairs."""
    buffer_pre_alloc = 2
    body_inv_mass_effective = wp.ones(3, dtype=float, device=device)
    body_colors = wp.array([0, 0, 1], dtype=wp.int32, device=device)
    shape_body = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    # Contact 0 joins the two bodies of color 0; contact 1 joins colors 0 and 1.
    rigid_contact_count = wp.array([2], dtype=int, device=device)
    rigid_contact_shape0 = wp.array([0, 1], dtype=int, device=device)
    rigid_contact_shape1 = wp.array([1, 2], dtype=int, device=device)

    body_contact_counts = wp.zeros(3, dtype=wp.int32, device=device)
    body_contact_indices = wp.full(3 * buffer_pre_alloc, -1, dtype=wp.int32, device=device)
    body_contact_bodies = wp.full(3 * buffer_pre_alloc, wp.vec3i(-1, -1, -1), dtype=wp.vec3i, device=device)
    body_contact_overflow_max = wp.zeros(1, dtype=wp.int32, device=device)

    wp.launch(
        build_body_body_contact_lists,
        dim=2,
        inputs=[
            rigid_contact_count,
            rigid_contact_shape0,
            rigid_contact_shape1,
            shape_body,
            body_inv_mass_effective,
            body_colors,
            buffer_pre_alloc,
        ],
        outputs=[body_contact_counts, body_contact_indices, body_contact_bodies, body_contact_overflow_max],
        device=device,
    )

    # Both endpoints list a contact; the order within a body's list is not fixed.
    indices = body_contact_indices.numpy()
    entries = body_contact_bodies.numpy()
    listed = sorted((int(c), *(int(v) for v in e)) for c, e in zip(indices, entries, strict=True) if c >= 0)
    test.assertEqual(listed, [(0, 0, 1, 1), (0, 0, 1, 1), (1, 1, 2, 0), (1, 1, 2, 0)])


def _same_color_stack_holds_on_slope(test, device):
    """Hold a three-box stack of one color at rest on a 20 degree slope."""
    theta = np.radians(20.0)
    normal = np.array([np.sin(theta), 0.0, np.cos(theta)])
    down = np.array([np.cos(theta), 0.0, -np.sin(theta)])
    ke, dt = 1.0e5, 1.0 / 600.0
    material = {"ke": ke, "kd": 100.0, "mu": 0.5, "mu_torsional": 0.0, "mu_rolling": 0.0}
    builder = newton.ModelBuilder()
    builder.add_shape_plane(
        plane=(*normal, 0.0), width=3.0, length=3.0, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, **material)
    )
    # 1 kg boxes, started at the loaded depth of four corner contacts.
    box_cfg = newton.ModelBuilder.ShapeConfig(density=250.0, **material)
    tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(theta))
    sink = 9.81 * np.cos(theta) / (4.0 * ke)
    for level in range(3):
        height = 0.05 + 0.1 * level - sink * sum(3 - j for j in range(level + 1))
        body = builder.add_body(xform=wp.transform(wp.vec3(*(height * normal)), tilt))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05, cfg=box_cfg)
    builder.color()
    test.assertEqual(len(builder.body_color_groups), 1)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=10)
    state_in, state_out = model.state(), model.state()
    start = state_in.body_q.numpy()[body, :3].copy()
    for _ in range(480):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, dt)
        state_in, state_out = state_out, state_in

    # tan(20 deg) < mu, so the stack must stay. In 0.8 s the top box creeps 2.3 mm on main
    # and 0.6 mm with the same-color pair factor disabled.
    creep = float((state_in.body_q.numpy()[body, :3] - start) @ down)
    test.assertAlmostEqual(creep, 0.0, delta=4.0e-4)


def _body_particle_contact_lists_skip_static_kinematic(test, device):
    """Immovable body-particle contacts must not cause a list overflow."""
    buffer_pre_alloc = 1
    # Body 0 is dynamic; body 1 represents a static or kinematic body.
    body_inv_mass_effective = wp.array([1.0, 0.0], dtype=float, device=device)
    shape_body = wp.array([0, 1], dtype=wp.int32, device=device)
    body_particle_contact_count = wp.array([3], dtype=int, device=device)
    body_particle_contact_shape = wp.array([0, 1, 1], dtype=int, device=device)

    counts = wp.zeros(2, dtype=wp.int32, device=device)
    indices = wp.full(2 * buffer_pre_alloc, -1, dtype=wp.int32, device=device)
    overflow_max = wp.zeros(1, dtype=wp.int32, device=device)

    wp.launch(
        build_body_particle_contact_lists,
        dim=3,
        inputs=[
            body_particle_contact_count,
            body_particle_contact_shape,
            shape_body,
            body_inv_mass_effective,
            buffer_pre_alloc,
        ],
        outputs=[counts, indices, overflow_max],
        device=device,
    )

    np.testing.assert_array_equal(counts.numpy(), np.array([1, 0], dtype=np.int32))
    np.testing.assert_array_equal(indices.numpy(), np.array([0, -1], dtype=np.int32))
    test.assertEqual(int(overflow_max.numpy()[0]), 0)


def _build_multi_world_particle_shape_scene(world_count, device, globals_kind="none"):
    """Build ``world_count`` replicas of a sub-world holding one shape and several free particles.

    ``globals_kind`` puts a global entity in both the head and the tail range: ``"shapes"`` adds
    global shapes, ``"particles"`` adds global particles, ``"none"`` adds neither. The two are never
    mixed: global particles times global shapes contributes a world-count-independent constant, which
    would break the exact 4x scaling the caller checks.
    """
    sub = newton.ModelBuilder()
    sub.add_shape_sphere(body=-1, radius=0.5)
    for i in range(8):
        sub.add_particle(pos=wp.vec3(0.1 * i, 0.0, 2.0), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)

    def add_global(builder, z):
        if globals_kind == "shapes":
            builder.add_shape_sphere(body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), radius=0.25)
        elif globals_kind == "particles":
            builder.add_particle(pos=wp.vec3(0.0, 0.0, z), vel=wp.vec3(0.0, 0.0, 0.0), mass=1.0)

    builder = newton.ModelBuilder()
    add_global(builder, 5.0)  # Global head range.
    for _ in range(world_count):
        builder.add_world(sub)
    add_global(builder, 6.0)  # Global tail range.
    builder.color()
    return builder.finalize(device=device)


def _soft_contact_presize_is_world_aware(test, device):
    """Verify SolverVBD pre-sizes body-particle buffers from world-compatible pairs, not every particle-shape pair."""
    for globals_kind in ("none", "shapes", "particles"):
        sizes = {}
        for world_count in (1, 4):
            model = _build_multi_world_particle_shape_scene(world_count, device, globals_kind=globals_kind)
            if globals_kind != "none":
                # Guard the scene: an empty head or tail range would silently weaken the check below.
                array = model.particle_world_start if globals_kind == "particles" else model.shape_world_start
                start = array.numpy()
                test.assertGreater(start[0], 0, f"{globals_kind=} {world_count=}")
                test.assertGreater(start[-1], start[-2], f"{globals_kind=} {world_count=}")
            # Constructed before any CollisionPipeline exists, as downstream users (Isaac Lab) do.
            solver = newton.solvers.SolverVBD(model)
            sizes[world_count] = solver.body_particle_contact_material_ke.shape[0]
            test.assertEqual(
                sizes[world_count],
                newton.CollisionPipeline(model, broad_phase="nxn").soft_contact_pair_count,
                f"{globals_kind=} {world_count=}",
            )
        test.assertEqual(sizes[4], 4 * sizes[1], f"{globals_kind=}")


def _body_particle_attachment_is_native_vbd(test, device):
    """Verify SolverVBD transfers motion through a native particle-body attachment."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(
        mass=1.0,
        inertia=wp.mat33(0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1),
        lock_inertia=True,
    )
    particle = builder.add_particle(
        pos=wp.vec3(0.0, 0.0, 0.0),
        vel=wp.vec3(1.0, 0.0, 0.0),
        mass=1.0,
    )
    attachment = builder.add_attachment_particle_body(
        particle,
        body,
        stiffness=2.0e4,
        damping=100.0,
    )
    builder.color()
    model = builder.finalize(device=device)

    test.assertEqual(model.attachment_particle_body_count, 1)
    test.assertEqual(int(model.attachment_particle_body_body.numpy()[attachment]), body)
    test.assertEqual(int(model.attachment_particle_body_particle.numpy()[attachment]), particle)

    state_in = model.state()
    state_out = model.state()
    control = model.control()
    solver = newton.solvers.SolverVBD(model, iterations=10)
    dt = 2.0e-3
    for _ in range(20):
        state_in.clear_forces()
        solver.step(state_in, state_out, control, None, dt)
        state_in, state_out = state_out, state_in

    particle_pos = state_in.particle_q.numpy()[particle]
    body_pose = state_in.body_q.numpy()[body]
    anchor_pos = _transform_point_np(body_pose, np.zeros(3))
    test.assertLess(np.linalg.norm(particle_pos - anchor_pos), 2.0e-2)
    test.assertGreater(anchor_pos[0], 1.0e-3)


def _simulate_cloth_hung_by_attachments(device, deterministic, height):
    """Hang a cloth from a static body by two corner attachments, passing contacts to every step.

    Returns the final particle positions and the largest soft contact count seen.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()), mass=0.0)
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, height),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=4,
        dim_y=4,
        cell_x=0.02,
        cell_y=0.02,
        mass=1.0e-3,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=0.0,
        particle_radius=2.0e-3,
    )
    corners = [0, 4]
    for particle in corners:
        builder.add_attachment_particle_body(particle, body, stiffness=1.0e4)
    builder.color()
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverVBD(model, iterations=10, deterministic=deterministic)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out, control = model.state(), model.state(), model.control()
    max_contact_count = 0
    for _ in range(50):
        state_in.clear_forces()
        pipeline.collide(state_in, contacts)
        max_contact_count = max(max_contact_count, int(contacts.soft_contact_count.numpy()[0]))
        solver.step(state_in, state_out, control, contacts, 1.0e-3)
        state_in, state_out = state_out, state_in
    return state_in.particle_q.numpy(), max_contact_count


def _body_particle_attachment_survives_deterministic_contact_gather(test, device):
    """Particle-body attachments must act the same in a deterministic mode when contacts are passed to step()."""
    # At 0.3 m no contact acts: without the attachment forces the whole cloth falls freely. At 1 mm the anchors lie
    # inside the particle radius, so the attachment and the ground contact act on the same particles.
    for height, expect_contacts in ((0.3, False), (1.0e-3, True)):
        reference, _ = _simulate_cloth_hung_by_attachments(device, wp.DeterministicMode.NOT_GUARANTEED, height)
        gathered, contact_count = _simulate_cloth_hung_by_attachments(device, wp.DeterministicMode.RUN_TO_RUN, height)
        test.assertEqual(contact_count > 0, expect_contacts)
        np.testing.assert_allclose(gathered, reference, atol=1.0e-4, err_msg=f"cloth hung at {height} m")


def _body_particle_attachment_validates_inputs(test, device):
    """Reject invalid native particle-body attachment endpoints and coefficients."""
    builder = newton.ModelBuilder()
    body = builder.add_body()
    particle = builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)

    with test.assertRaises(IndexError):
        builder.add_attachment_particle_body(particle, body + 1)
    with test.assertRaises(IndexError):
        builder.add_attachment_particle_body(particle + 1, body)
    for stiffness in (-1.0, -math.inf, math.nan, 2.0 * float(np.finfo(np.float32).max)):
        with test.subTest(stiffness=stiffness), test.assertRaises(ValueError):
            builder.add_attachment_particle_body(particle, body, stiffness=stiffness)
    for damping in (-1.0, math.inf, math.nan, 2.0 * float(np.finfo(np.float32).max)):
        with test.subTest(damping=damping), test.assertRaises(ValueError):
            builder.add_attachment_particle_body(particle, body, damping=damping)
    attachment = builder.add_attachment_particle_body(particle, body, stiffness=math.inf)
    test.assertEqual(builder.attachment_particle_body_stiffness[attachment], math.inf)

    body_world = newton.ModelBuilder()
    body_world.add_body()
    particle_world = newton.ModelBuilder()
    particle_world.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
    composed = newton.ModelBuilder()
    composed.add_world(body_world)
    composed.add_world(particle_world)
    with test.assertRaisesRegex(ValueError, "different worlds"):
        composed.add_attachment_particle_body(0, 0)


def _body_particle_attachment_rejects_external_rigid_solver(test, device):
    """Reject attachments when SolverVBD delegates rigid integration."""
    builder = newton.ModelBuilder()
    body = builder.add_body()
    particle = builder.add_particle(pos=wp.vec3(), vel=wp.vec3(), mass=1.0)
    builder.add_attachment_particle_body(particle, body)
    builder.color()
    model = builder.finalize(device=device)

    with test.assertRaisesRegex(ValueError, "integrate both endpoints"):
        newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)


def _body_particle_attachment_composes_with_worlds(test, device):
    """Remap hard attachment endpoints and isolate reset and enabled histories by world."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = template.add_body()
    particle = template.add_particle(pos=wp.vec3(), vel=wp.vec3(1.0, 0.0, 0.0), mass=1.0, radius=0.0)
    template.add_attachment_particle_body(particle, body, stiffness=math.inf)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()))
    builder.color()
    model = builder.finalize(device=device)

    test.assertEqual(model.attachment_particle_body_count, 2)
    np.testing.assert_array_equal(model.attachment_particle_body_body.numpy(), [0, 1])
    np.testing.assert_array_equal(model.attachment_particle_body_particle.numpy(), [0, 1])
    np.testing.assert_array_equal(model.attachment_particle_body_world.numpy(), [0, 1])

    solver = newton.solvers.SolverVBD(model, iterations=30)
    state_in, state_out = model.state(), model.state()
    solver.step(state_in, state_out, None, None, 2.0e-3)
    np.testing.assert_allclose(state_out.particle_q.numpy(), model.particle_q.numpy(), atol=2.0e-6)
    reactions = solver._attachment_particle_body_lambda.numpy().copy()
    test.assertGreater(np.linalg.norm(reactions[0]), 1.0)
    test.assertGreater(np.linalg.norm(reactions[1]), 1.0)
    solver.reset(state_out, world_mask=wp.array([True, False, False], dtype=wp.bool, device=device), flags=0)
    reset_reactions = solver._attachment_particle_body_lambda.numpy()
    np.testing.assert_array_equal(reset_reactions[0], np.zeros(3))
    np.testing.assert_array_equal(reset_reactions[1], reactions[1])

    # A disabled loaded row must release its particle and discard the previous reaction.
    model.attachment_particle_body_enabled.assign([True, False])
    velocities = np.zeros((2, 3), dtype=np.float32)
    velocities[1, 0] = 1.0
    state_out.particle_qd.assign(velocities)
    state_out.clear_forces()
    solver.step(state_out, state_in, None, None, 2.0e-3)
    np.testing.assert_allclose(state_in.particle_q.numpy()[1], [1.002, 0.0, 0.0], atol=2.0e-6)
    np.testing.assert_array_equal(solver._attachment_particle_body_lambda.numpy()[1], np.zeros(3))
    model.attachment_particle_body_enabled.fill_(True)
    state_in.clear_forces()
    solver.step(state_in, state_out, None, None, 2.0e-3)
    np.testing.assert_allclose(state_out.particle_q.numpy()[1], [1.0, 0.0, 0.0], atol=2.0e-6)


def _hard_particle_body_attachment_preserves_free_pair_momentum(test, device):
    """Constrain free pairs at two mass scales without creating linear momentum."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    masses = (1.0e-3, 1.0)
    for index, mass in enumerate(masses):
        builder.begin_world()
        body = builder.add_body(
            xform=wp.transform(wp.vec3(float(index), 0.0, 0.0), wp.quat_identity()),
            mass=mass,
            inertia=wp.mat33(np.eye(3) * mass),
            lock_inertia=True,
        )
        particle = builder.add_particle(
            pos=wp.vec3(float(index), 0.0, 0.0), vel=wp.vec3(1.0, 0.0, 0.0), mass=mass, radius=0.0
        )
        builder.add_attachment_particle_body(particle, body, stiffness=math.inf, damping=100.0)
        builder.end_world()
    builder.color()
    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    dt = 1.0 / 60.0
    newton.solvers.SolverVBD(model, iterations=50).step(state_in, state_out, None, None, dt)

    particle_q = state_out.particle_q.numpy()
    body_q = state_out.body_q.numpy()
    particle_v = state_out.particle_qd.numpy()
    body_v = state_out.body_qd.numpy()
    np.testing.assert_allclose(particle_q, body_q[:, :3], atol=2.0e-5)
    np.testing.assert_allclose(particle_v[:, 0], [0.5, 0.5], atol=2.0e-4)
    np.testing.assert_allclose(body_v[:, 0], [0.5, 0.5], atol=2.0e-4)
    np.testing.assert_allclose(particle_v[:, 0] + body_v[:, 0], [1.0, 1.0], atol=2.0e-4)


def _hard_particle_body_attachment_supports_load(test, device):
    """Support a static load with zero hard offset while preserving finite spring compliance."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for offset, stiffness in ((0.0, math.inf), (1.0, 1.0e4)):
        body = builder.add_body(xform=wp.transform(wp.vec3(offset, 0.0, 0.0), wp.quat_identity()))
        particle = builder.add_particle(pos=wp.vec3(offset, 0.0, 0.0), vel=wp.vec3(), mass=1.0, radius=0.0)
        builder.add_attachment_particle_body(particle, body, stiffness=stiffness)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=30)
    state_in, state_out = model.state(), model.state()
    loads = wp.array([[0.0, 0.0, -100.0], [0.0, 0.0, -100.0]], dtype=wp.vec3, device=device)
    for _ in range(20):
        state_in.clear_forces()
        state_in.particle_f.assign(loads)
        solver.step(state_in, state_out, None, None, 1.0e-2)
        state_in, state_out = state_out, state_in

    positions = state_in.particle_q.numpy()
    np.testing.assert_allclose(positions[0], [0.0, 0.0, 0.0], atol=2.0e-6)
    test.assertAlmostEqual(float(positions[1, 2]), -1.0e-2, delta=2.0e-5)
    # Lambda is the body-side reaction: the particle receives its opposite.
    np.testing.assert_allclose(solver._attachment_particle_body_lambda.numpy()[0], [0.0, 0.0, -100.0], atol=1.0e-2)


def _hard_particle_body_attachment_preserves_elastic_motion(test, device):
    """Preserve translating cloth momentum when its small anchor gap stops decreasing."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1), lock_inertia=True)
    builder.body_qd[body] = wp.spatial_vector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    particles = [
        builder.add_particle(pos=wp.vec3(i * 0.1, j * 0.1, 0.0), vel=wp.vec3(), mass=0.25, radius=0.0)
        for i in range(2)
        for j in range(2)
    ]
    # The four points form a spring square with both diagonals. Distinct colors
    # keep each material solve independent of simultaneous neighboring updates.
    for i, particle in enumerate(particles):
        for other in particles[i + 1 :]:
            builder.add_spring(particle, other, 1.0e4, 0.0, 0.0)
    for j in range(2):
        builder.add_attachment_particle_body(particles[j], body, body_point=(0.0, j * 0.1, 0.0), stiffness=math.inf)
    builder.color()
    builder.set_coloring([[particle] for particle in particles])
    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    newton.solvers.SolverVBD(model, iterations=100).step(state_in, state_out, None, None, 1.0 / 60.0)

    particle_q = state_out.particle_q.numpy()
    body_q = state_out.body_q.numpy()[body]
    momentum = 0.25 * state_out.particle_qd.numpy().sum(axis=0) + state_out.body_qd.numpy()[body, :3]
    np.testing.assert_allclose(momentum, [1.0, 0.0, 0.0], atol=1.0e-3)
    for j in range(2):
        anchor = _transform_point_np(body_q, np.array([0.0, j * 0.1, 0.0]))
        np.testing.assert_allclose(particle_q[particles[j]], anchor, atol=2.0e-5)


def _hard_particle_body_attachment_transfers_offset_torque(test, device):
    """Transfer hard attachment reactions through an offset COM and rotate the rigid body."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(
        com=wp.vec3(0.2, 0.0, 0.0),
        mass=1.0,
        inertia=wp.mat33(np.eye(3) * 0.5),
        lock_inertia=True,
    )
    anchor = wp.vec3(0.2, 1.0, 0.0)
    particle = builder.add_particle(pos=anchor, vel=wp.vec3(1.0, 0.0, 0.0), mass=1.0, radius=0.0)
    builder.add_attachment_particle_body(particle, body, body_point=anchor, stiffness=math.inf)
    builder.color()
    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    newton.solvers.SolverVBD(model, iterations=50).step(state_in, state_out, None, None, 2.0e-3)

    p = state_out.particle_q.numpy()[particle]
    v_particle = state_out.particle_qd.numpy()[particle]
    pose = state_out.body_q.numpy()[body]
    velocity = state_out.body_qd.numpy()[body]
    np.testing.assert_allclose(p, _transform_point_np(pose, np.asarray(anchor)), atol=2.0e-5)
    np.testing.assert_allclose(v_particle + velocity[:3], [1.0, 0.0, 0.0], atol=2.0e-3)
    test.assertLess(float(velocity[5]), -0.1)
    com_world = _transform_point_np(pose, np.array([0.2, 0.0, 0.0]))
    angular_momentum = np.cross(p, v_particle) + np.cross(com_world, velocity[:3]) + 0.5 * velocity[3:]
    np.testing.assert_allclose(angular_momentum, [0.0, 0.0, -1.0], atol=2.0e-3)


def _body_particle_attachment_force_balance(test, device):
    """Apply balanced forces and torque with a rotated body and offset center of mass."""
    particle_force = wp.zeros(1, dtype=wp.vec3, device=device)
    body_force = wp.zeros(1, dtype=wp.vec3, device=device)
    body_torque = wp.zeros(1, dtype=wp.vec3, device=device)
    rotation = wp.quat(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    body_pose = wp.transform(wp.vec3(2.0, 3.0, 4.0), rotation)
    body_com = wp.vec3(0.5, -0.25, 0.75)
    body_point = wp.vec3(0.0, 1.0, 0.0)
    particle_pos = wp.vec3(4.0, 5.0, 7.0)

    wp.launch(
        _evaluate_body_particle_attachment_kernel,
        dim=1,
        inputs=[particle_pos, body_pose, body_com, body_point, 10.0],
        outputs=[particle_force, body_force, body_torque],
        device=device,
    )

    f_particle = particle_force.numpy()[0]
    f_body = body_force.numpy()[0]
    torque = body_torque.numpy()[0]
    np.testing.assert_allclose(f_particle + f_body, 0.0, atol=1.0e-6)
    body_pose_np = np.asarray(body_pose)
    anchor = _transform_point_np(body_pose_np, np.asarray(body_point))
    com_world = _transform_point_np(body_pose_np, np.asarray(body_com))
    np.testing.assert_allclose(torque, np.cross(anchor - com_world, f_body), atol=1.0e-5)


def _body_particle_attachment_accumulates_body_csr(test, device):
    """Accumulate multiple enabled attachments for one body and skip a disabled row."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    particles = [builder.add_particle(pos=wp.vec3(x, 0.0, 0.0), vel=wp.vec3(), mass=1.0) for x in (1.0, 2.0, 100.0)]
    builder.add_attachment_particle_body(particles[0], body, stiffness=10.0)
    builder.add_attachment_particle_body(particles[1], body, stiffness=20.0)
    builder.add_attachment_particle_body(particles[2], body, stiffness=1000.0, enabled=False)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=0)

    np.testing.assert_array_equal(solver.body_particle_attachment_offsets.numpy(), [0, 3])
    np.testing.assert_array_equal(solver.body_particle_attachment_indices.numpy(), [0, 1, 2])

    body_forces = wp.zeros(model.body_count, dtype=wp.vec3, device=device)
    body_torques = wp.zeros(model.body_count, dtype=wp.vec3, device=device)
    body_hessian_ll = wp.zeros(model.body_count, dtype=wp.mat33, device=device)
    body_hessian_al = wp.zeros(model.body_count, dtype=wp.mat33, device=device)
    body_hessian_aa = wp.zeros(model.body_count, dtype=wp.mat33, device=device)
    wp.launch(
        accumulate_body_particle_attachments_per_body,
        dim=1,
        inputs=[
            1.0,
            wp.array([body], dtype=int, device=device),
            model.particle_q,
            model.particle_q,
            model.body_q,
            model.body_q,
            model.body_com,
            model.body_inv_mass,
            model.attachment_particle_body_particle,
            model.attachment_particle_body_body_point,
            model.attachment_particle_body_stiffness,
            model.attachment_particle_body_damping,
            model.attachment_particle_body_enabled,
            wp.full(model.attachment_particle_body_count, math.inf, dtype=float, device=device),
            solver._attachment_particle_body_lambda,
            solver.body_particle_attachment_offsets,
            solver.body_particle_attachment_indices,
        ],
        outputs=[
            body_forces,
            body_torques,
            body_hessian_ll,
            body_hessian_al,
            body_hessian_aa,
        ],
        device=device,
    )

    np.testing.assert_allclose(body_forces.numpy()[body], [50.0, 0.0, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(body_hessian_ll.numpy()[body], 30.0 * np.eye(3), atol=1.0e-6)


def _body_particle_attachment_deformable_under_load(test, device, deformable_kind):
    """Keep an attached cloth or solid node on its rigid anchor under gravity."""
    anchor = wp.vec3(0.0, 0.0, 1.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    body = builder.add_body(xform=wp.transform(anchor, wp.quat_identity()), is_kinematic=True)
    particle = builder.particle_count

    if deformable_kind == "cloth":
        builder.add_cloth_grid(
            pos=anchor,
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=2,
            dim_y=2,
            cell_x=0.1,
            cell_y=0.1,
            mass=1.0,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
            tri_kd=1.0e-1,
        )
    else:
        builder.add_soft_grid(
            pos=anchor,
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=1,
            dim_y=1,
            dim_z=1,
            cell_x=0.1,
            cell_y=0.1,
            cell_z=0.1,
            density=100.0,
            k_mu=1.0e4,
            k_lambda=1.0e4,
            k_damp=1.0e-2,
        )

    builder.add_attachment_particle_body(
        particle,
        body,
        stiffness=1.0e5,
        damping=100.0,
    )
    builder.color()
    model = builder.finalize(device=device)
    initial_q = model.particle_q.numpy()

    state_in = model.state()
    state_out = model.state()
    solver = newton.solvers.SolverVBD(model, iterations=10)
    dt = 2.0e-3
    for _ in range(30):
        state_in.clear_forces()
        solver.step(state_in, state_out, None, None, dt)
        state_in, state_out = state_out, state_in

    particle_q = state_in.particle_q.numpy()
    body_q = state_in.body_q.numpy()
    anchor_pos = _transform_point_np(body_q[body], np.zeros(3))
    test.assertTrue(np.isfinite(particle_q).all())
    test.assertLess(np.linalg.norm(particle_q[particle] - anchor_pos), 2.0e-2)
    test.assertLess(np.mean(particle_q[1:, 2]), np.mean(initial_q[1:, 2]))

    # Reuse the geometry to exercise hard constraints against much stiffer material,
    # with a longer step that makes an arbitrary fixed penalty insufficient.
    model.attachment_particle_body_stiffness.fill_(math.inf)
    material = model.tri_materials if deformable_kind == "cloth" else model.tet_materials
    coefficients = material.numpy()
    coefficients[:, :2] = 1.0e6
    material.assign(coefficients)
    state_in, state_out = model.state(), model.state()
    solver = newton.solvers.SolverVBD(model, iterations=30)
    for _ in range(3):
        state_in.clear_forces()
        solver.step(state_in, state_out, None, None, 1.0 / 60.0)
        state_in, state_out = state_out, state_in
    particle_q = state_in.particle_q.numpy()
    anchor_pos = _transform_point_np(state_in.body_q.numpy()[body], np.zeros(3))
    test.assertTrue(np.isfinite(particle_q).all())
    test.assertLess(np.linalg.norm(particle_q[particle] - anchor_pos), 2.0e-5)
    test.assertLess(np.mean(particle_q[1:, 2]), np.mean(initial_q[1:, 2]))


def _body_particle_attachment_to_cable_capsule(test, device):
    """Transfer attachment forces between a particle and a VBD cable capsule.

    The rod is free-floating under zero gravity, so the only force in the scene is the
    attachment. Both endpoints must therefore move toward each other, which verifies that
    a cable capsule is a usable rigid endpoint and that the reaction reaches the rod.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.density = 100.0

    rod = newton.Rod.create_straight(
        start=wp.vec3(0.0, 0.0, 0.0),
        direction=wp.vec3(1.0, 0.0, 0.0),
        length=0.4,
        segment_count=4,
        radius=0.01,
    )
    bodies, _joints = builder.add_rod(
        rod=rod,
        cfg=cfg,
        stretch_stiffness=1.0e6,
        stretch_damping=1.0e-4,
        bend_stiffness=1.0e-4,
        bend_damping=1.0e-4,
        label="cable",
    )
    capsule = int(bodies[-1])
    # Comparable to one capsule's mass so both endpoints move measurably.
    particle = builder.add_particle(pos=wp.vec3(0.4, 0.0, 0.1), vel=wp.vec3(), mass=0.005)
    builder.add_attachment_particle_body(particle, capsule, stiffness=2.0e2, damping=1.0)
    builder.color(balance_colors=False)
    model = builder.finalize(device=device)

    state_in = model.state()
    state_out = model.state()
    control = model.control()
    initial_particle_pos = state_in.particle_q.numpy()[particle].copy()
    initial_anchor_pos = _transform_point_np(state_in.body_q.numpy()[capsule], np.zeros(3))
    initial_gap = float(np.linalg.norm(initial_particle_pos - initial_anchor_pos))

    solver = newton.solvers.SolverVBD(model, iterations=10)
    dt = 2.0e-3
    for _ in range(40):
        state_in.clear_forces()
        solver.step(state_in, state_out, control, None, dt)
        state_in, state_out = state_out, state_in

    particle_q = state_in.particle_q.numpy()
    body_q = state_in.body_q.numpy()
    anchor_pos = _transform_point_np(body_q[capsule], np.zeros(3))

    test.assertTrue(np.isfinite(particle_q).all())
    test.assertTrue(np.isfinite(body_q).all())
    test.assertLess(float(np.linalg.norm(particle_q[particle] - anchor_pos)), 0.05 * initial_gap)
    # Both endpoints have to move: the reaction reaches the rod, not only the particle.
    test.assertGreater(float(np.linalg.norm(anchor_pos - initial_anchor_pos)), 1.0e-3)
    test.assertGreater(float(np.linalg.norm(particle_q[particle] - initial_particle_pos)), 1.0e-3)


def _pin_fast_math(test, *kernels):
    """Compile ``kernels`` like the default ``SolverVBD``, whatever earlier solvers left on their modules."""
    for kernel in kernels:
        if not wp.get_module_options(module=kernel.module)["fast_math"]:
            wp.set_module_options({"fast_math": True}, module=kernel.module)
            test.addCleanup(wp.set_module_options, {"fast_math": False}, module=kernel.module)
    return kernels


def _two_particle_tile_solve_matches_scalar(test, device):
    """Solve odd-sized, high-valence cloth work in packed and 16-lane tiles like the scalar kernel."""
    ring_count = 20
    angles = np.arange(ring_count, dtype=np.float64) * (2.0 * np.pi / ring_count)
    vertices = [wp.vec3(0.0, 0.0, 0.0)]
    vertices.extend(wp.vec3(float(np.cos(a)), float(np.sin(a)), 0.0) for a in angles)
    indices = []
    for i in range(ring_count):
        indices.extend((0, i + 1, (i + 1) % ring_count + 1))

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_cloth_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=vertices,
        indices=indices,
        density=1.0,
        tri_ke=1.0e3,
        tri_ka=7.0e2,
        tri_kd=0.1,
        edge_ke=10.0,
        edge_kd=0.02,
    )
    builder.color()
    model = builder.finalize(device=device)

    test.assertEqual(model.particle_count % 2, 1)
    adjacency_offsets = model.soft_mesh_adjacency_device.v_adj_tris_offsets.numpy()
    test.assertGreater((int(adjacency_offsets[1]) - int(adjacency_offsets[0])) // 2, 16)

    rng = np.random.default_rng(123)
    q_rest = model.particle_q.numpy()
    q = q_rest + (rng.standard_normal(q_rest.shape) * 0.025).astype(np.float32)
    q_prev = q_rest + (rng.standard_normal(q_rest.shape) * 0.01).astype(np.float32)
    inertia = q + (rng.standard_normal(q.shape) * 0.003).astype(np.float32)
    particle_forces = (rng.standard_normal(q.shape) * 0.25).astype(np.float32)
    particle_hessians = np.empty((model.particle_count, 3, 3), dtype=np.float32)
    for i in range(model.particle_count):
        sample = (rng.standard_normal((3, 3)) * 0.02).astype(np.float32)
        particle_hessians[i] = sample @ sample.T + np.eye(3, dtype=np.float32) * 0.1
    initial_displacements = (rng.standard_normal(q.shape) * 0.001).astype(np.float32)

    # Exercise the inactive-particle branch in a real half-warp as well as the
    # padded second group in the final warp.
    mass = model.particle_mass.numpy()
    mass[5] = 0.0
    model.particle_mass.assign(mass)
    particle_ids = np.arange(model.particle_count, dtype=np.int32)
    rng.shuffle(particle_ids)

    ids_device = wp.array(particle_ids, dtype=wp.int32, device=device)
    q_prev_device = wp.array(q_prev, dtype=wp.vec3, device=device)
    q_device = wp.array(q, dtype=wp.vec3, device=device)
    inertia_device = wp.array(inertia, dtype=wp.vec3, device=device)
    forces_device = wp.array(particle_forces, dtype=wp.vec3, device=device)
    hessians_device = wp.array(particle_hessians, dtype=wp.mat33, device=device)
    scalar_displacements = wp.array(initial_displacements, dtype=wp.vec3, device=device)
    legacy_displacements = wp.array(initial_displacements, dtype=wp.vec3, device=device)
    packed_displacements = wp.array(initial_displacements, dtype=wp.vec3, device=device)

    inputs = [
        0.01,
        ids_device,
        q_prev_device,
        q_device,
        model.particle_mass,
        inertia_device,
        model.particle_flags,
        model.tri_indices,
        model.tri_poses,
        model.tri_materials,
        model.tri_areas,
        model.edge_indices,
        model.edge_rest_angle,
        model.edge_rest_length,
        model.edge_bending_properties,
        model.tet_indices,
        model.tet_poses,
        model.tet_materials,
        model.soft_mesh_adjacency_device,
        forces_device,
        hessians_device,
        None,  # particle_world
    ]
    scalar_kernel, legacy_kernel, packed_kernel = _pin_fast_math(
        test,
        solve_elasticity,
        make_solve_elasticity_tile(True, True, False),
        make_solve_elasticity_tile(True, False, True),
    )
    wp.launch(
        scalar_kernel,
        dim=model.particle_count,
        inputs=inputs,
        outputs=[scalar_displacements, None],
        device=device,
    )
    wp.launch(
        legacy_kernel,
        dim=model.particle_count * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        block_dim=TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        inputs=inputs,
        outputs=[legacy_displacements, None],
        device=device,
    )
    wp.launch(
        packed_kernel,
        dim=((model.particle_count + 1) // 2) * (2 * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE),
        block_dim=2 * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        inputs=inputs,
        outputs=[packed_displacements, None],
        device=device,
    )
    # The tiles sum element contributions in a different order than the scalar kernel.
    expected = scalar_displacements.numpy()
    test.assertTrue(np.isfinite(expected).all())
    np.testing.assert_allclose(legacy_displacements.numpy(), expected, rtol=1.0e-5, atol=1.0e-7)
    np.testing.assert_allclose(packed_displacements.numpy(), expected, rtol=1.0e-5, atol=1.0e-7)


def _tet_only_elasticity_eligibility_matches_active_materials(test, device):
    """Enable tet-only elasticity only when triangle and edge stiffness are inactive."""
    vertices = [
        wp.vec3(0.0, 0.0, 0.0),
        wp.vec3(1.0, 0.0, 0.0),
        wp.vec3(0.0, 1.0, 0.0),
        wp.vec3(0.0, 0.0, 1.0),
    ]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=vertices,
        indices=[0, 1, 2, 3],
        density=1.0,
        k_mu=1.0e3,
        k_lambda=2.0e3,
        k_damp=0.0,
    )
    builder.color()
    model = builder.finalize(device=device)

    test.assertGreater(model.tri_count, 0)
    test.assertGreater(model.edge_count, 0)
    test.assertTrue(_is_tet_only_elasticity_model(model))

    tri_materials = model.tri_materials.numpy()
    edge_properties = model.edge_bending_properties.numpy()
    test.assertFalse(np.any(tri_materials[:, :2] > 0.0))
    test.assertFalse(np.any(edge_properties[:, 0] > 0.0))

    # Damping alone is inactive under the full kernel's existing material guards.
    tri_materials[:, 2] = 1.0
    edge_properties[:, 1] = 1.0
    model.tri_materials.assign(tri_materials)
    model.edge_bending_properties.assign(edge_properties)
    test.assertTrue(_is_tet_only_elasticity_model(model))

    tri_materials[0, 0] = 1.0
    model.tri_materials.assign(tri_materials)
    test.assertFalse(_is_tet_only_elasticity_model(model))
    tri_materials[0, 0] = 0.0
    model.tri_materials.assign(tri_materials)

    edge_properties[0, 0] = 1.0
    model.edge_bending_properties.assign(edge_properties)
    test.assertFalse(_is_tet_only_elasticity_model(model))

    empty_model = newton.ModelBuilder().finalize(device=device)
    test.assertFalse(_is_tet_only_elasticity_model(empty_model))


def _make_tets_sharing_vertex(count, device, shear=0.0):
    vertices = [wp.vec3(0.0, 0.0, 0.0)]
    indices = []
    for tet_index in range(count):
        scale = 1.0 + 0.01 * tet_index
        first = len(vertices)
        vertices.extend(
            (
                wp.vec3(scale, 0.0, 0.0),
                wp.vec3(shear * scale, scale, 0.0),
                wp.vec3(0.0, 0.0, scale),
            )
        )
        indices.extend((0, first, first + 1, first + 2))

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=vertices,
        indices=indices,
        density=1.0,
        k_mu=1.0e3,
        k_lambda=2.0e3,
        k_damp=0.1,
    )
    builder.color()
    return builder.finalize(device=device)


def _make_tet_accumulation_kernel(accumulate):
    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(
        pos_prev: wp.array[wp.vec3],
        pos: wp.array[wp.vec3],
        tet_indices: wp.array2d[int],
        tet_poses: wp.array[wp.mat33],
        tet_materials: wp.array2d[float],
        adjacency: MeshAdjacencyData,
        empty_indices: wp.array2d[int],
        empty_poses: wp.array[wp.mat22],
        empty_materials: wp.array2d[float],
        empty_scalars: wp.array[float],
        forces: wp.array[wp.vec3],
        hessians: wp.array[wp.mat33],
    ):
        vertex = wp.tid()
        force, hessian = accumulate(
            vertex,
            0.01,
            pos_prev,
            pos,
            # Typed null arrays have zero length and disable membrane and bending.
            empty_indices,
            empty_poses,
            empty_materials,
            empty_scalars,
            empty_indices,
            empty_scalars,
            empty_scalars,
            empty_materials,
            tet_indices,
            tet_poses,
            tet_materials,
            adjacency,
            wp.vec3(),
            wp.mat33(),
        )

        forces[vertex] = force
        hessians[vertex] = hessian

    return evaluate


def _scalar_tet_lookahead_matches_reference(test, device):
    """Match force and Hessian across inactive, prefetched and trailing tet slots."""
    model = _make_tets_sharing_vertex(6, device, shear=0.2)
    adjacency = model.soft_mesh_adjacency_device
    begin, end = adjacency.v_adj_tets_offsets.numpy()[:2]
    tet_ids = adjacency.v_adj_tets.numpy()[begin:end:2]
    test.assertEqual(len(tet_ids), 6)
    materials = model.tet_materials.numpy()
    for slot, tet_id in enumerate(tet_ids):
        materials[tet_id] = (100.0 * (slot + 1), 15.0 * (slot + 1) ** 2, 0.01 * slot)
    materials[tet_ids[2], :2] = 0.0
    model.tet_materials.assign(materials)

    rest = model.particle_q.numpy()
    rng = np.random.default_rng(404)
    pos = wp.array(rest + rng.normal(0, 0.02, rest.shape), dtype=wp.vec3, device=device)
    previous = wp.array(rest + rng.normal(0, 0.01, rest.shape), dtype=wp.vec3, device=device)
    inputs = [previous, pos, model.tet_indices, model.tet_poses, model.tet_materials, adjacency, None, None, None, None]
    results = []
    for accumulate in (
        particle_vbd_kernels.accumulate_elasticity_force_and_hessian,
        particle_vbd_kernels._scalar_native_accumulate_elasticity,
    ):
        forces = wp.empty(model.particle_count, dtype=wp.vec3, device=device)
        hessians = wp.empty(model.particle_count, dtype=wp.mat33, device=device)
        wp.launch(
            _make_tet_accumulation_kernel(accumulate),
            model.particle_count,
            inputs=inputs,
            outputs=[forces, hessians],
            device=device,
        )
        results.append((forces.numpy(), hessians.numpy()))

    # Bound float32 roundoff in the six-term sum relative to each output's scale.
    for reference, scalar in zip(*results, strict=True):
        np.testing.assert_allclose(scalar, reference, rtol=2e-6, atol=2e-6)


def _tet_only_tile_solve_matches_scalar(test, device):
    """Solve a high-valence tet mesh in tet-only and general tiles like the scalar kernel."""
    # The central particle has 17 adjacent tets, exercising a second 16-lane batch.
    model = _make_tets_sharing_vertex(17, device)
    test.assertTrue(_is_tet_only_elasticity_model(model))

    tet_offsets = model.soft_mesh_adjacency_device.v_adj_tets_offsets.numpy()
    test.assertEqual((int(tet_offsets[1]) - int(tet_offsets[0])) // 2, 17)

    rng = np.random.default_rng(404)
    q_rest = model.particle_q.numpy()
    q = q_rest + rng.normal(0.0, 0.01, q_rest.shape).astype(np.float32)
    q_prev = q_rest + rng.normal(0.0, 0.005, q_rest.shape).astype(np.float32)
    inertia = q + rng.normal(0.0, 0.001, q.shape).astype(np.float32)
    particle_forces = rng.normal(0.0, 0.1, q.shape).astype(np.float32)
    particle_hessians = np.empty((model.particle_count, 3, 3), dtype=np.float32)
    for particle_index in range(model.particle_count):
        sample = rng.normal(0.0, 0.01, (3, 3)).astype(np.float32)
        particle_hessians[particle_index] = sample @ sample.T + np.eye(3, dtype=np.float32) * 0.1
    initial_displacements = rng.normal(0.0, 0.001, q.shape).astype(np.float32)

    mass = model.particle_mass.numpy()
    mass[5] = 0.0
    model.particle_mass.assign(mass)
    particle_ids = np.arange(model.particle_count, dtype=np.int32)
    rng.shuffle(particle_ids)

    ids_device = wp.array(particle_ids, dtype=wp.int32, device=device)
    q_prev_device = wp.array(q_prev, dtype=wp.vec3, device=device)
    q_device = wp.array(q, dtype=wp.vec3, device=device)
    inertia_device = wp.array(inertia, dtype=wp.vec3, device=device)
    forces_device = wp.array(particle_forces, dtype=wp.vec3, device=device)
    hessians_device = wp.array(particle_hessians, dtype=wp.mat33, device=device)
    scalar_displacements = wp.array(initial_displacements, dtype=wp.vec3, device=device)
    legacy_displacements = wp.array(initial_displacements, dtype=wp.vec3, device=device)
    specialized_displacements = wp.array(initial_displacements, dtype=wp.vec3, device=device)

    inputs = [
        0.01,
        ids_device,
        q_prev_device,
        q_device,
        model.particle_mass,
        inertia_device,
        model.particle_flags,
        model.tri_indices,
        model.tri_poses,
        model.tri_materials,
        model.tri_areas,
        model.edge_indices,
        model.edge_rest_angle,
        model.edge_rest_length,
        model.edge_bending_properties,
        model.tet_indices,
        model.tet_poses,
        model.tet_materials,
        model.soft_mesh_adjacency_device,
        forces_device,
        hessians_device,
        None,  # particle_world
    ]
    scalar_kernel, legacy_kernel, specialized_kernel = _pin_fast_math(
        test,
        solve_elasticity,
        make_solve_elasticity_tile(True, True, False),
        make_solve_elasticity_tile(False, True, False),
    )
    wp.launch(
        scalar_kernel,
        dim=model.particle_count,
        inputs=inputs,
        outputs=[scalar_displacements, None],
        device=device,
    )
    wp.launch(
        legacy_kernel,
        dim=model.particle_count * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        block_dim=TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        inputs=inputs,
        outputs=[legacy_displacements, None],
        device=device,
    )
    wp.launch(
        specialized_kernel,
        dim=model.particle_count * TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        block_dim=TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
        inputs=inputs,
        outputs=[specialized_displacements, None],
        device=device,
    )

    expected = scalar_displacements.numpy()
    test.assertTrue(np.isfinite(expected).all())
    np.testing.assert_allclose(legacy_displacements.numpy(), expected, rtol=1.0e-5, atol=1.0e-7)
    np.testing.assert_allclose(specialized_displacements.numpy(), expected, rtol=1.0e-5, atol=1.0e-7)


def _rigid_constraint_adjacency(test, device):
    """Exclude FREE joints while retaining disabled constraints and applied forces."""
    with wp.ScopedDevice(device):
        for constrained in (False, True):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            bodies = [builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3))) for _ in range(4)]
            joints = [builder.add_joint_free(bodies[0]), builder.add_joint_free(bodies[1], parent=bodies[0])]
            joints.append(
                builder.add_joint_fixed(bodies[1], bodies[2], enabled=False)
                if constrained
                else builder.add_joint_free(bodies[2])
            )
            joints.append(
                builder.add_joint_fixed(bodies[2], bodies[3]) if constrained else builder.add_joint_free(bodies[3])
            )
            builder.add_articulation(joints)
            builder.color()
            model = builder.finalize(device=device)
            control = model.control()
            empty_contacts = newton.CollisionPipeline(model).contacts()
            forces = np.zeros(model.joint_dof_count, dtype=np.float32)
            forces[model.joint_qd_start.numpy()[joints[1]]] = 1.0
            control.joint_f.assign(forces)
            solver = newton.solvers.SolverVBD(model, iterations=3)
            with test.subTest(constrained=constrained):
                adjacency = solver.rigid_adjacency
                np.testing.assert_array_equal(adjacency.body_adj_joints.numpy(), [2, 2, 3, 3] if constrained else [])
                np.testing.assert_array_equal(
                    adjacency.body_adj_joints_offsets.numpy(), [0, 0, 1, 3, 4] if constrained else [0, 0, 0, 0, 0]
                )
                dt = 1.0 / 600.0
                for contacts in (None, empty_contacts):
                    state_in, state_out = model.state(), model.state()
                    solver.reset(state_in)
                    solver.step(state_in, state_out, control, contacts, dt)
                    np.testing.assert_allclose(state_out.body_qd.numpy()[:, 0], [-dt, dt, 0.0, 0.0], rtol=1.0e-6)


def _rigid_contact_history_restore_checks_provenance(test, device):
    """History rows are restored only from the contact set the history was snapshotted from."""
    del test
    # Contacts 0 and 1 swapped rows since the snapshot; history row r holds lambda_n = 10 * (r + 1).
    hist_lambda = [[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]]
    swapped = [[0.0, 0.0, 20.0], [0.0, 0.0, 10.0]]
    cold = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    cases = (
        # (match_generation, contact_generation, buffer_id, history_frame, expected lambda)
        ("indices refer to the snapshot", 4, 5, 1, [1, 4], swapped),
        ("same contact set", -1, 4, 1, [1, 4], hist_lambda),
        ("indices refer to another pass", 5, 6, 1, [1, 4], cold),
        ("indices refer to another buffer", -1, 5, 1, [1, 4], cold),
        ("history of another buffer", 4, 5, 2, [1, 4], cold),
        ("empty history", 4, 5, 1, [0, 4], cold),
    )
    with wp.ScopedDevice(device):
        for name, match_generation, contact_generation, buffer_id, frame, expected in cases:
            history = RigidContactHistory()
            history.lambda_ = wp.array(hist_lambda, dtype=wp.vec3, device=device)
            history.lambda_normal = wp.array([row[2] for row in hist_lambda], dtype=float, device=device)
            history.lambda_angular = wp.zeros(2, dtype=wp.vec3, device=device)
            history.normal = wp.array([[0.0, 0.0, 1.0]] * 2, dtype=wp.vec3, device=device)
            lam = wp.zeros(2, dtype=wp.vec3, device=device)
            lam_angular = wp.zeros(2, dtype=wp.vec3, device=device)
            material = [wp.zeros(2, dtype=dtype, device=device) for dtype in (float, wp.vec3, float)]
            wp.launch(
                init_body_body_contacts_alm,
                dim=2,
                inputs=[
                    wp.array([2], dtype=int, device=device),
                    wp.array([0, 0], dtype=int, device=device),
                    wp.array([1, 1], dtype=int, device=device),
                    wp.array([[0.0, 0.0, 1.0]] * 2, dtype=wp.vec3, device=device),
                    wp.array([100.0, 100.0], dtype=float, device=device),
                    wp.array([1.0, 1.0], dtype=float, device=device),
                    wp.array([0.5, 0.5], dtype=float, device=device),
                    wp.zeros(2, dtype=float, device=device),
                    wp.zeros(2, dtype=float, device=device),
                    None,
                    1,
                    False,
                    wp.array([1, 0], dtype=wp.int32, device=device),
                    wp.array([match_generation], dtype=wp.int32, device=device),
                    wp.array([contact_generation], dtype=wp.int32, device=device),
                    buffer_id,
                    history,
                    wp.array(frame, dtype=wp.int32, device=device),
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                outputs=[lam, wp.zeros(2, dtype=float, device=device), lam_angular, *material],
                device=device,
            )
            np.testing.assert_allclose(lam.numpy(), expected, err_msg=name)


def _history_spheres_scene(device):
    """Sphere B rests on the ground and sphere A is high; return model, shapes."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    shapes = []
    for x, z in ((-0.5, 1.0), (0.5, 0.099)):
        body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity()))
        shapes.append(builder.add_shape_sphere(body, radius=0.1))
    builder.add_ground_plane()
    builder.color()
    return builder.finalize(device=device), shapes


def _lower_sphere_a(state):
    """Put sphere A on the ground; its contact then sorts before B's."""
    q = state.body_q.numpy()
    q[0][2] = 0.099
    state.body_q.assign(q)


def _seeded_normal_multipliers(solver, contacts, shapes):
    """Return ``|lambda . n|`` of the contact of sphere A and of sphere B (None if absent)."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:n]
    shape1 = contacts.rigid_contact_shape1.numpy()[:n]
    normal = contacts.rigid_contact_normal.numpy()[:n]
    lam = solver.body_body_contact_lambda.numpy()[:n]
    out = []
    for shape in shapes:
        rows = np.flatnonzero((shape0 == shape) | (shape1 == shape))
        out.append(float(abs(np.dot(lam[rows[0]], normal[rows[0]]))) if rows.size else None)
    return out


_HISTORY_DT = 1.0 / 240.0


def _external_history_run(device, case, update_last=True):
    """Solve B alone, lower A, run ``case``'s collision passes, and seed one step.

    The seeded step uses ``iterations=0`` so the multipliers read back are the
    restored warm start. Returns ``(B's solved lambda_n, [A seeded, B seeded])``.
    """
    model, shapes = _history_spheres_scene(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="latest")
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=10, rigid_contact_history=True)
    s0, s1, control = model.state(), model.state(), model.control()

    pipeline.collide(s0, contacts)
    solver.step(s0, s1, control, contacts, _HISTORY_DT)
    solved_b = _seeded_normal_multipliers(solver, contacts, shapes)[1]

    _lower_sphere_a(s1)
    if case == "interleaved":
        pipeline.collide(s1, pipeline.contacts())  # another buffer, never solved
    elif case == "two_passes":
        pipeline.collide(s1, contacts)  # a pass that is never solved
    pipeline.collide(s1, contacts)
    if case == "same_contacts":
        solver.step(s1, s0, control, contacts, _HISTORY_DT)  # solves A and B on this contact set
        s0, s1 = s1, s0
        if not update_last:
            solver.set_rigid_history_update(False)
    solver.iterations = 0
    solver.step(s1, s0, control, contacts, _HISTORY_DT)
    return solved_b, _seeded_normal_multipliers(solver, contacts, shapes)


def _rigid_contact_history_carries_matched_contacts(test, device):
    """Positive control: a single pass carries B's multiplier and starts the new contact A cold."""
    solved_b, (seeded_a, seeded_b) = _external_history_run(device, "single_pass")
    test.assertGreater(solved_b, 1.0)
    test.assertEqual(seeded_a, 0.0)
    np.testing.assert_allclose(seeded_b, solved_b, rtol=5.0e-3)


def _rigid_contact_history_interleaved_buffers_start_cold(test, device):
    """Match indices that refer to another buffer's contacts do not seed this buffer's contacts."""
    _, (seeded_a, seeded_b) = _external_history_run(device, "interleaved")
    test.assertEqual(seeded_a, 0.0)
    test.assertEqual(seeded_b, 0.0)


def _rigid_contact_history_two_passes_start_cold(test, device):
    """Match indices that refer to an unsolved pass do not seed contacts."""
    _, (seeded_a, seeded_b) = _external_history_run(device, "two_passes")
    test.assertEqual(seeded_a, 0.0)
    test.assertEqual(seeded_b, 0.0)


def _rigid_contact_history_same_contacts_restore_own_state(test, device):
    """A second step on the same contacts restores each contact from its own solved state."""
    _, seeded = _external_history_run(device, "same_contacts")
    _, reused = _external_history_run(device, "same_contacts", update_last=False)
    test.assertGreater(reused[0], 1.0)
    test.assertGreater(reused[1], 1.0)
    # Refreshing restores what reusing the in-place contact state keeps.
    np.testing.assert_allclose(seeded, reused, rtol=1.0e-5)


def _owned_history_run(device, mode, *, none_step=False, update_last=True):
    """Same scene with a solver-owned pipeline; returns ``[A seeded, B seeded]`` and B's solved value."""
    Slot = newton.solvers.SolverBase.CollisionSlot
    Frequency = newton.solvers.SolverBase.CollisionFrequencyType
    model, shapes = _history_spheres_scene(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="latest")
    solver = newton.solvers.SolverVBD(
        model,
        iterations=10,
        rigid_contact_history=True,
        collision_pipeline=pipeline,
        collision_frequency_type={Slot.RIGID: mode},
    )
    s0, s1, control = model.state(), model.state(), model.control()
    solver.step(s0, s1, control, None, _HISTORY_DT)
    solved_b = _seeded_normal_multipliers(solver, solver.contacts, shapes)[1]
    _lower_sphere_a(s1)
    if none_step:
        solver.step(s1, s0, control, None, _HISTORY_DT)  # detects and solves A and B
        s0, s1 = s1, s0
        # Detecting every N steps: the slot is toggled to NONE between detections.
        solver.set_collision_frequency(collision_frequency_type={Slot.RIGID: Frequency.NONE})
        if not update_last:
            solver.set_rigid_history_update(False)
    solver.iterations = 0
    solver.step(s1, s0, control, None, _HISTORY_DT)
    return solved_b, _seeded_normal_multipliers(solver, solver.contacts, shapes)


def _rigid_contact_history_owned_pre_post_init(test, device):
    """``PRE_POST_INIT`` carries the pre-initialization restore through its second pass."""
    Frequency = newton.solvers.SolverBase.CollisionFrequencyType
    _, control = _owned_history_run(device, Frequency.PRE_INIT)
    solved_b, (seeded_a, seeded_b) = _owned_history_run(device, Frequency.PRE_POST_INIT)
    test.assertEqual(control[0], 0.0)
    test.assertGreater(control[1], 1.0)
    test.assertEqual(seeded_a, 0.0)
    np.testing.assert_allclose(seeded_b, solved_b, rtol=5.0e-3)
    np.testing.assert_allclose(seeded_b, control[1], rtol=1.0e-5)


def _rigid_contact_history_owned_detect_every_n_steps(test, device):
    """A step with the rigid slot toggled to ``NONE`` restores each contact from its own state."""
    Frequency = newton.solvers.SolverBase.CollisionFrequencyType
    _, seeded = _owned_history_run(device, Frequency.PRE_INIT, none_step=True)
    _, reused = _owned_history_run(device, Frequency.PRE_INIT, none_step=True, update_last=False)
    test.assertGreater(reused[0], 1.0)
    test.assertGreater(reused[1], 1.0)
    np.testing.assert_allclose(seeded, reused, rtol=1.0e-5)


def _rigid_contact_history_provenance_graph_replay(test, device):
    """Captured collide and step graphs replay the snapshotted contact set from the device."""
    model, shapes = _history_spheres_scene(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="latest")
    contacts = pipeline.contacts()
    other = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=0, rigid_contact_history=True)
    s0, s1, control = model.state(), model.state(), model.control()

    def solve_b_alone():
        # Restart from the initial poses; the graphs read and write these same arrays.
        for state in (s0, s1):
            state.body_q.assign(model.body_q)
            state.body_qd.assign(model.body_qd)
        solver.iterations = 10
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, _HISTORY_DT)
        solver.iterations = 0
        _lower_sphere_a(s1)

    # Warm every kernel up, then capture with iterations=0 so replays seed and stop.
    solve_b_alone()
    pipeline.collide(s1, other)
    pipeline.collide(s1, contacts)
    solver.step(s1, s0, control, contacts, _HISTORY_DT)
    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(s1, other)
    collide_other = capture.graph
    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(s1, contacts)
        solver.step(s1, s0, control, contacts, _HISTORY_DT)
    collide_and_step = capture.graph

    # Positive control: the indices refer to the solved set, so B carries.
    solve_b_alone()
    solved_b = _seeded_normal_multipliers(solver, contacts, shapes)[1]
    wp.capture_launch(collide_and_step)
    seeded_a, seeded_b = _seeded_normal_multipliers(solver, contacts, shapes)
    test.assertEqual(seeded_a, 0.0)
    np.testing.assert_allclose(seeded_b, solved_b, rtol=5.0e-3)

    # A replayed pass into another buffer in between: both contacts start cold.
    solve_b_alone()
    wp.capture_launch(collide_other)
    wp.capture_launch(collide_and_step)
    test.assertEqual(_seeded_normal_multipliers(solver, contacts, shapes), [0.0, 0.0])


def _build_rigid_hinge_winding_model(device, **dof_kwargs):
    """Build equivalent revolute and one-axis-D6 hinges in one model."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.eye(3))

    revolute_body = builder.add_link(mass=1.0, inertia=inertia)
    revolute_joint = builder.add_joint_revolute(parent=-1, child=revolute_body, axis=newton.Axis.Z, **dof_kwargs)
    builder.add_articulation([revolute_joint])

    JointDofConfig = newton.ModelBuilder.JointDofConfig
    d6_body = builder.add_link(mass=1.0, inertia=inertia)
    d6_joint = builder.add_joint_d6(
        parent=-1,
        child=d6_body,
        linear_axes=[JointDofConfig.create_unlimited(newton.Axis.X)],
        angular_axes=[JointDofConfig(axis=newton.Axis.Z, **dof_kwargs)],
    )
    builder.add_articulation([d6_joint])
    builder.color()
    model = builder.finalize(device=device)

    joint_indices = np.array([revolute_joint, d6_joint], dtype=np.int32)
    linear_counts = model.joint_dof_dim.numpy()[joint_indices, 0]
    target_indices = model.joint_target_q_start.numpy()[joint_indices] + linear_counts
    dof_indices = model.joint_qd_start.numpy()[joint_indices] + linear_counts
    return model, target_indices, dof_indices


def _accumulate_body_z_angles(state, angles):
    """Accumulate continuous Z angles from body quaternion samples."""
    rotations = state.body_q.numpy()[:, 3:]
    samples = 2.0 * np.arctan2(rotations[:, 2], rotations[:, 3])
    delta = samples - angles
    return angles + np.arctan2(np.sin(delta), np.cos(delta))


def _step_rigid_pair(solver, state_in, state_out, control, dt):
    """Advance two steps while keeping the first State as the final output."""
    solver.step(state_in, state_out, control, None, dt)
    solver.step(state_out, state_in, control, None, dt)


def _rigid_hinge_multiturn_drive(test, device):
    """Verify scalar hinge drives retain winding across pi and captured resets."""
    model, target_indices, _ = _build_rigid_hinge_winding_model(device, target_ke=100.0, target_kd=20.0)
    dt = 0.02

    solver = newton.solvers.SolverVBD(model, iterations=10)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    target_values = np.zeros(control.joint_target_q.shape[0], dtype=np.float32)

    graph = None
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            _step_rigid_pair(solver, state_in, state_out, control, dt)
        graph = capture.graph

    targets = (-2.0 * math.pi, 2.0 * math.pi)
    for target in targets:
        solver.reset(state_in)
        angles = np.zeros(model.body_count)
        for frame in range(75):
            target_values[target_indices] = target * min((frame + 1) * 2.0 * dt / 2.0, 1.0)
            control.joint_target_q.assign(target_values)
            if graph is None:
                _step_rigid_pair(solver, state_in, state_out, control, dt)
            else:
                wp.capture_launch(graph)
            angles = _accumulate_body_z_angles(state_in, angles)

        np.testing.assert_allclose(angles, target, rtol=0.0, atol=2.0e-3)


def _rigid_hinge_multiturn_limits(test, device):
    """Verify scalar hinge limits beyond pi hold torque in both directions and across soft-stop resets."""
    model, target_indices, dof_indices = _build_rigid_hinge_winding_model(
        device,
        limit_lower=-4.0,
        limit_upper=4.0,
        limit_ke=1.0e4,
        limit_kd=200.0,
    )

    solver = newton.solvers.SolverVBD(model, iterations=10)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    joint_forces = np.zeros(control.joint_f.shape[0], dtype=np.float32)

    torques = (-1.0, 1.0)
    for torque in torques:
        solver.reset(state_in)
        joint_forces[dof_indices] = torque
        control.joint_f.assign(joint_forces)
        angles = np.zeros(model.body_count)
        for _ in range(150):
            solver.step(state_in, state_out, control, None, 0.02)
            state_in, state_out = state_out, state_in
            angles = _accumulate_body_z_angles(state_in, angles)

        expected = math.copysign(4.0, torque)
        np.testing.assert_allclose(angles, expected, rtol=0.0, atol=2.0e-3)
        test.assertLess(np.max(np.abs(state_in.body_qd.numpy()[:, 5])), 1.0e-2)

    # A compliant one-sided stop at static equilibrium (-2 N*m / 10 N*m/rad = -0.2 rad)
    # must stay supported across reset(flags=0) instead of re-anchoring to 2*pi - 0.2.
    limit_lower = model.joint_limit_lower.numpy()
    limit_upper = model.joint_limit_upper.numpy()
    limit_ke = model.joint_limit_ke.numpy()
    limit_lower[dof_indices] = 0.0
    limit_upper[dof_indices] = MAXVAL
    limit_ke[dof_indices] = 10.0
    model.joint_limit_lower.assign(limit_lower)
    model.joint_limit_upper.assign(limit_upper)
    model.joint_limit_ke.assign(limit_ke)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    equilibrium = -0.2
    joint_q = state_in.joint_q.numpy()
    joint_q[target_indices] = equilibrium
    state_in.joint_q.assign(joint_q)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    solver.reset(state_in, flags=0)
    joint_forces[dof_indices] = -2.0
    control.joint_f.assign(joint_forces)

    angles = np.full(model.body_count, equilibrium)
    for _ in range(20):
        solver.step(state_in, state_out, control, None, 0.02)
        state_in, state_out = state_out, state_in
        angles = _accumulate_body_z_angles(state_in, angles)

    np.testing.assert_allclose(angles, equilibrium, rtol=0.0, atol=1.0e-3)


def _rigid_hinge_bounded_reset_hold(test, device):
    """Verify an in-range bounded hinge holds a satisfied target after construction and reset."""
    model, target_indices, _ = _build_rigid_hinge_winding_model(
        device,
        limit_lower=0.0,
        limit_upper=1.5 * math.pi,
        limit_ke=1.0e4,
        limit_kd=200.0,
        target_ke=100.0,
        target_kd=20.0,
    )
    # The pose is a full turn from its nearest-rest equivalent, -0.75 pi, which is out of range.
    angle = 1.25 * math.pi

    solver = newton.solvers.SolverVBD(model, iterations=10)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    target_values = control.joint_target_q.numpy()
    target_values[target_indices] = angle
    control.joint_target_q.assign(target_values)

    for reset in (False, True):
        if reset:
            solver.reset(state_in)
        # joint_target_q shares joint_q's layout.
        joint_q = state_in.joint_q.numpy()
        joint_q[target_indices] = angle
        state_in.joint_q.assign(joint_q)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

        angles = np.full(model.body_count, angle)
        for _ in range(20):
            solver.step(state_in, state_out, control, None, 0.01)
            state_in, state_out = state_out, state_in
            angles = _accumulate_body_z_angles(state_in, angles)

        np.testing.assert_allclose(angles, angle, rtol=0.0, atol=1.0e-3, err_msg=f"reset={reset}")


def _rigid_hinge_anchor_angle_selection(test, device):
    """Verify the reset winding anchor prefers limits narrower than a turn and keeps the nearest-rest turn otherwise."""
    pi = math.pi
    # angle, rest, lower, upper, limit_ke -> expected anchored angle
    cases = [
        # Nearest rest (0.75 pi) is above the range; the in-range turn wins.
        ((0.75 * pi, 0.0, -1.5 * pi, 0.0, 1.0e4), -1.25 * pi),
        # Without an active limit row, the documented nearest-rest turn is kept.
        ((-0.75 * pi, 0.0, 0.0, 1.5 * pi, 0.0), -0.75 * pi),
        # No turn is in range; the smaller violation wins over nearest rest (1.9 pi).
        ((1.9 * pi, 1.4 * pi, 0.0, 1.5 * pi, 1.0e4), -0.1 * pi),
        # A one-sided stop with an in-range turn a full turn up: a soft stop pressed 0.2 rad keeps its turn.
        ((-0.2, 0.0, 0.0, MAXVAL, 10.0), -0.2),
        # Full-turn ranges (including a reference-shifted one whose float32 span rounds 1 ULP below 2*pi):
        # a soft stop pressed 0.2 rad past its lower bound keeps its turn beyond the 0.1 rad tolerance.
        ((pi - 0.2, -1.5, -pi, pi, 10.0), -pi - 0.2),
        ((pi - 0.3, -1.5, -pi - 0.1, pi - 0.1, 10.0), -pi - 0.3),
        # Inverted or non-finite bounds are not a valid narrow interval and keep nearest rest.
        ((0.0, -2.0 * pi, 1.0, -1.0, 1.0e4), -2.0 * pi),
        ((0.0, -2.0 * pi, math.inf, math.inf, 1.0e4), -2.0 * pi),
        # A range just under a full turn (URDF +-3.14): a hinge pressed 0.005 rad into its stop keeps its turn.
        ((3.145, 0.5, -3.14, 3.14, 1.0e4), 3.145),
        # The same range, in range but over half a turn from rest: the in-range turn wins over nearest rest.
        ((-3.0, 0.5, -3.14, 3.14, 1.0e4), -3.0),
    ]
    inputs = wp.array([case for case, _ in cases], dtype=float, device=device)
    result = wp.empty(len(cases), dtype=float, device=device)
    wp.launch(_eval_anchor_hinge_angle_kernel, dim=len(cases), inputs=[inputs], outputs=[result], device=device)
    np.testing.assert_allclose(result.numpy(), [expected for _, expected in cases], rtol=0.0, atol=1.0e-5)


class TestSolverVBD(unittest.TestCase):
    def test_particle_coloring_requires_nonempty_group(self):
        """Require at least one populated group when solving particles."""
        builder = newton.ModelBuilder()
        builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
        for groups in ([], [[]], [[], []]):
            with self.subTest(groups=groups):
                builder.set_coloring(groups)
                model = builder.finalize(device="cpu")
                with self.assertRaisesRegex(ValueError, "particle_color_groups"):
                    newton.solvers.SolverVBD(model)

        builder.set_coloring([[], [0]])
        newton.solvers.SolverVBD(builder.finalize(device="cpu"))

    def test_contact_kernel_modules_follow_deterministic_mode(self):
        """Apply VBD deterministic options to the separately compiled rigid kernels."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.color()
        model = builder.finalize(device="cpu")

        solver = newton.solvers.SolverVBD(
            model,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )

        kernels = (
            accumulate_body_body_contacts_per_body,
            rigid_vbd_kernels.create_accumulate_body_body_contacts_per_body(True),
            compute_rigid_contact_forces,
            update_duals_body_body_contacts,
            rigid_vbd_kernels.create_update_duals_body_body_contacts(False, False, False),
            rigid_vbd_kernels.create_update_duals_body_body_contacts(False, True, False),
            rigid_vbd_kernels.create_update_duals_body_body_contacts(False, True, True),
            rigid_vbd_kernels.create_update_duals_body_body_contacts(True, False, False),
            rigid_vbd_kernels.create_update_duals_body_body_contacts(True, True, False),
            update_duals_joint,
            solver._solve_rigid_body_kernel,
        )
        for kernel in kernels:
            self.assertIn(kernel.module, solver._module_options)
            # Kernel-level options override module options at build time.
            options = wp.get_module_options(module=kernel.module) | kernel.options
            self.assertEqual(options["deterministic"], wp.DeterministicMode.RUN_TO_RUN)
            self.assertFalse(options["enable_backward"])

    def test_enable_fast_math_sets_module_options(self):
        """Apply ``enable_fast_math`` to exactly the opted-in kernel modules."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
        )
        builder.color()
        model = builder.finalize()

        for enable_fast_math in (True, False):
            solver = newton.solvers.SolverVBD(model, enable_fast_math=enable_fast_math)
            fast_modules = [
                particle_vbd_kernels,
                solver._solve_rigid_body_kernel.module,
                update_duals_joint.module,
            ]
            if solver._tiled_elasticity_kernel is not None:
                fast_modules.append(solver._tiled_elasticity_kernel.module)
            for module in fast_modules:
                self.assertEqual(wp.get_module_options(module=module)["fast_math"], enable_fast_math)
            self.assertFalse(wp.get_module_options(module=rigid_vbd_kernels)["fast_math"])
            for kernel in (
                accumulate_body_body_contacts_per_body,
                rigid_vbd_kernels.create_accumulate_body_body_contacts_per_body(True),
                compute_rigid_contact_forces,
                update_duals_body_body_contacts,
                rigid_vbd_kernels.create_update_duals_body_body_contacts(False, False, False),
                rigid_vbd_kernels.create_update_duals_body_body_contacts(False, True, False),
                rigid_vbd_kernels.create_update_duals_body_body_contacts(False, True, True),
                rigid_vbd_kernels.create_update_duals_body_body_contacts(True, False, False),
                rigid_vbd_kernels.create_update_duals_body_body_contacts(True, True, False),
            ):
                self.assertFalse(wp.get_module_options(module=kernel.module)["fast_math"])

    def test_rigid_block_dim(self):
        """Validate adaptive block sizes and the CPU fallback."""
        device = SimpleNamespace(is_cuda=True, sm_count=81)
        sizes = (0, 1, 256, 4096, 65536, 1000000)
        dims = [_select_rigid_block_dim(n, device) for n in sizes]

        self.assertTrue(all(4 <= dim <= 256 and (dim & (dim - 1)) == 0 for dim in dims))
        self.assertEqual(dims, sorted(dims))
        self.assertLess(dims[1], 256)
        self.assertEqual(dims[-1], 256)

        device.is_cuda = False
        self.assertEqual(_select_rigid_block_dim(1, device), 256)


add_function_test(TestSolverVBD, "test_rigid_constraint_adjacency", _rigid_constraint_adjacency, devices=devices)

add_function_test(TestSolverVBD, "test_rigid_hinge_multiturn_drive", _rigid_hinge_multiturn_drive, devices=devices)
add_function_test(TestSolverVBD, "test_rigid_hinge_multiturn_limits", _rigid_hinge_multiturn_limits, devices=devices)
add_function_test(
    TestSolverVBD, "test_rigid_hinge_bounded_reset_hold", _rigid_hinge_bounded_reset_hold, devices=devices
)
add_function_test(
    TestSolverVBD, "test_rigid_hinge_anchor_angle_selection", _rigid_hinge_anchor_angle_selection, devices=devices
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_is_native_vbd",
    _body_particle_attachment_is_native_vbd,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_survives_deterministic_contact_gather",
    _body_particle_attachment_survives_deterministic_contact_gather,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_validates_inputs",
    _body_particle_attachment_validates_inputs,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_rejects_external_rigid_solver",
    _body_particle_attachment_rejects_external_rigid_solver,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_composes_with_worlds",
    _body_particle_attachment_composes_with_worlds,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_hard_particle_body_attachment_preserves_free_pair_momentum",
    _hard_particle_body_attachment_preserves_free_pair_momentum,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_hard_particle_body_attachment_supports_load",
    _hard_particle_body_attachment_supports_load,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_hard_particle_body_attachment_preserves_elastic_motion",
    _hard_particle_body_attachment_preserves_elastic_motion,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_hard_particle_body_attachment_transfers_offset_torque",
    _hard_particle_body_attachment_transfers_offset_torque,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_force_balance",
    _body_particle_attachment_force_balance,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_accumulates_body_csr",
    _body_particle_attachment_accumulates_body_csr,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_cloth_under_load",
    _body_particle_attachment_deformable_under_load,
    devices=devices,
    deformable_kind="cloth",
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_solid_under_load",
    _body_particle_attachment_deformable_under_load,
    devices=devices,
    deformable_kind="solid",
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_attachment_to_cable_capsule",
    _body_particle_attachment_to_cable_capsule,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_body_contact_lists_skip_static_kinematic",
    _body_body_contact_lists_skip_static_kinematic,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_body_contact_lists_flag_same_color_pairs",
    _body_body_contact_lists_flag_same_color_pairs,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_same_color_stack_holds_on_slope",
    _same_color_stack_holds_on_slope,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_contact_lists_skip_static_kinematic",
    _body_particle_contact_lists_skip_static_kinematic,
    devices=devices,
)
add_function_test(
    TestSolverVBD, "test_self_contact_barrier_c2_at_tau", test_self_contact_barrier_c2_at_tau, devices=devices
)
add_function_test(
    TestSolverVBD, "test_self_contact_barrier_c2_at_d_min", test_self_contact_barrier_c2_at_d_min, devices=devices
)
add_function_test(
    TestSolverVBD,
    "test_rigid_soft_contact_log_barrier_matches_particle",
    test_rigid_soft_contact_log_barrier_matches_particle,
    devices=devices,
)
add_function_test(
    TestSolverVBD, "test_contact_barrier_c2_at_tiny_radius", test_contact_barrier_c2_at_tiny_radius, devices=devices
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_restore_from_match_index",
    _rigid_contact_history_restore_from_match_index,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_compliant_alm_friction_warmstart",
    _rigid_contact_history_compliant_alm_friction_warmstart,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_damped_refresh_preserves_friction",
    _rigid_contact_history_damped_refresh_preserves_friction,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_joint_angular_rho_seed_uses_mean_mobility",
    _rigid_joint_angular_rho_seed_uses_mean_mobility,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_angular_compliance_from_hessian_matches_dense_inverse",
    _angular_compliance_from_hessian_matches_dense_inverse,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_conditioning_uses_world_pair_mobility",
    _rigid_contact_conditioning_uses_world_pair_mobility,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_friction_disk_projection_matches_metric_oracle",
    _friction_disk_projection_matches_metric_oracle,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_sliding_contact_has_solve_metric",
    _rigid_compliant_sliding_contact_has_solve_metric,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_angular_contact_friction_isolates_channels",
    _angular_contact_friction_isolates_channels,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_structural_support_conditions_tangent_rho",
    _rigid_contact_structural_support_conditions_tangent_rho,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_conditioning_follows_joint_directions",
    _rigid_contact_conditioning_follows_joint_directions,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_conditioning_counts_holding_contacts",
    _rigid_contact_conditioning_counts_holding_contacts,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_capture_requires_preallocation",
    _rigid_contact_history_capture_requires_preallocation,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_alm_defaults_to_compliant",
    _rigid_compliant_alm_defaults_to_compliant,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_dual_update_computes_lambda",
    _rigid_contact_dual_update_computes_lambda,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_reset_ownership",
    _rigid_contact_reset_ownership,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_joint_angular_dual_projects_free_axis_lambda",
    _joint_angular_dual_projects_free_axis_lambda,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rod_zero_support_slots_clear_preserved_lambda",
    _rod_zero_support_slots_clear_preserved_lambda,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_joint_force_projection_filters_free_direction",
    _joint_force_projection_filters_free_direction,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_contact_damping_is_absolute",
    _body_particle_contact_damping_is_absolute,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_contact_gather_damping_is_absolute",
    _body_particle_contact_gather_damping_is_absolute,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_gather_matches_legacy",
    _particle_contact_gather_matches_legacy,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_gather_capture_replays_device_count",
    _particle_contact_gather_capture_replays_device_count,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_gather_solver_step_dispatch_and_capture",
    _particle_contact_gather_solver_step_dispatch_and_capture,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_gather_order_pinned",
    _particle_contact_gather_order_pinned,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_adjacency_follows_swapped_contacts",
    _particle_contact_adjacency_follows_swapped_contacts,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_scatter_matches_gather",
    _particle_contact_scatter_matches_gather,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_scatter_capture_replays_device_count",
    _particle_contact_scatter_capture_replays_device_count,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_particle_contact_scatter_solver_step_dispatch",
    _particle_contact_scatter_solver_step_dispatch,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_two_particle_tile_solve_matches_scalar",
    _two_particle_tile_solve_matches_scalar,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_tet_only_elasticity_eligibility_matches_active_materials",
    _tet_only_elasticity_eligibility_matches_active_materials,
    devices=cpu_devices,
)
add_function_test(
    TestSolverVBD,
    "test_scalar_tet_lookahead_matches_reference",
    _scalar_tet_lookahead_matches_reference,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_tet_only_tile_solve_matches_scalar",
    _tet_only_tile_solve_matches_scalar,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_body_contact_damping_ignores_rho",
    _body_body_contact_damping_ignores_rho,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_body_contact_damping_stops_thin_plate",
    _body_body_contact_damping_stops_thin_plate,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_body_contact_damping_impact_weight_scope",
    _body_body_contact_damping_impact_weight_scope,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_body_contact_damping_lands_spinning_box",
    _body_body_contact_damping_lands_spinning_box,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_light_slider_stack_stays_down",
    _rigid_contact_history_light_slider_stack_stays_down,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_contact_conditioning_oblique_stiff_drive_and_overflow_safety",
    _contact_conditioning_oblique_stiff_drive_and_overflow_safety,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_disconnected_joint_invariance",
    _rigid_contact_history_disconnected_joint_invariance,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_particle_contact_damping_lands_particle",
    _body_particle_contact_damping_lands_particle,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_spring_damping_is_axial",
    _spring_damping_is_axial,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_bending_damping_handles_degenerate_anchor",
    _bending_damping_handles_degenerate_anchor,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_bending_force_is_scale_free",
    _bending_force_is_scale_free,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_membrane_area_handles_stretched_triangles",
    _membrane_area_handles_stretched_triangles,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_elastic_damping_ignores_rigid_motion",
    _elastic_damping_ignores_rigid_motion,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_contact_damping_ignores_rigid_motion",
    _contact_damping_ignores_rigid_motion,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_self_contact_damping_uses_relative_gap_rate",
    _self_contact_damping_uses_relative_gap_rate,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_contact_damping_direction",
    _contact_damping_direction,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_contact_damping_matches_closed_form",
    _contact_damping_matches_closed_form,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_contact_damping_keeps_sphere_stack_at_rest",
    _contact_damping_keeps_sphere_stack_at_rest,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_mimic_joint_properties_notify_is_graph_capturable",
    _mimic_joint_properties_notify_is_graph_capturable,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_ground_friction_during_damped_impact_and_sliding",
    _ground_friction_during_damped_impact_and_sliding,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_oblique_damped_impact_preserves_normal_force",
    _oblique_damped_impact_preserves_normal_force,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_contact_damping_row_keeps_float32_scale",
    _contact_damping_row_keeps_float32_scale,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_d6_fully_free_structural_slots_are_inactive",
    _d6_fully_free_structural_slots_are_inactive,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_drive_preserves_material_equilibrium",
    _rigid_compliant_drive_preserves_material_equilibrium,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_alm_validates_drive_limit_damping",
    _rigid_compliant_alm_validates_drive_limit_damping,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_alm_validates_contact_materials",
    _rigid_compliant_alm_validates_contact_materials,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_joint_hard_soft_attribute_is_removed",
    _joint_hard_soft_attribute_is_removed,
    devices=None,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_velocity_drive_has_compliant_support",
    _rigid_velocity_drive_has_compliant_support,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_drive_ignores_disabled_limit_bounds",
    _rigid_drive_ignores_disabled_limit_bounds,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_limit_holds_under_load",
    _rigid_compliant_limit_holds_under_load,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_compliant_limit_holds_on_arrival_and_under_effort",
    _rigid_compliant_limit_holds_on_arrival_and_under_effort,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_body_structural_k_refreshes_after_joint_enable_notification",
    _body_structural_k_refreshes_after_joint_enable_notification,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_reset_state_and_history",
    _rigid_reset_state_and_history,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_reset_masked_rigid_and_soft",
    _reset_masked_rigid_and_soft,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_soft_reset_particle_only_and_external",
    _soft_reset_particle_only_and_external,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_soft_reset_captured_graph_restores_particles",
    _soft_reset_captured_graph_restores_particles,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_soft_reset_then_step_advances_cloth_and_tet",
    _soft_reset_then_step_advances_cloth_and_tet,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_reset_replays_captured_step",
    _rigid_reset_replays_captured_step,
    devices=cuda_devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_reset_lifecycle",
    _rigid_contact_reset_lifecycle,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_vbd_custom_attribute_registration_controls_dahl_defaults",
    _vbd_custom_attribute_registration_controls_dahl_defaults,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_vbd_dahl_detection_requires_positive_values",
    _vbd_dahl_detection_requires_positive_values,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_reset_cable_history",
    _rigid_reset_cable_history,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rigid_contact_history_snapshot_copies_active_rows",
    _rigid_contact_history_snapshot_copies_active_rows,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_capsule_axial_spin_dissipates_via_friction_alm",
    _capsule_axial_spin_dissipates_via_friction,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_angular_friction_slows_rotation_without_sliding",
    _angular_friction_slows_rotation_without_sliding,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_rolling_friction_stores_no_torsional_couple",
    _rolling_friction_stores_no_torsional_couple,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_torsional_friction_holds_against_stiff_drive",
    _torsional_friction_holds_against_stiff_drive,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_collect_rigid_contact_forces_reports_solved_angular_reaction",
    _collect_rigid_contact_forces_reports_solved_angular_reaction,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_vbd_proxy_harvest_adds_pure_contact_torque",
    _vbd_proxy_harvest_adds_pure_contact_torque,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_yawed_cable_does_not_inject_energy_alm",
    _yawed_cable_does_not_inject_energy,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_collect_rigid_contact_forces_reports_surface_points",
    _collect_rigid_contact_forces_reports_surface_points,
    devices=devices,
)
add_function_test(
    TestSolverVBD,
    "test_soft_contact_presize_is_world_aware",
    _soft_contact_presize_is_world_aware,
    devices=devices,
)


def _build_edge_over_post(device):
    """One soft triangle whose v0-v1 edge spans across a narrow tall box ("post").

    All three vertices sit well outside the box's contact margin (so the legacy
    particle-vs-shape pass emits *nothing*: ``soft_contact_count[0] == 0``), while the
    edge interior and the face centroid dip ~0.03 below the box's top (+y) face. Only the
    full-surface EDGE/FACE passes can detect this, and only the new VBD section 2 can act
    on it. Gravity is disabled so the contact push-out is the only force.
    """
    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, 0.0)

    # Narrow tall post centered at the origin: x,z in [-0.1, 0.1], top face at y = +0.5.
    builder.add_shape_box(
        body=-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=0.1, hy=0.5, hz=0.1
    )

    # Triangle at y = 0.47 (0.03 below the top face). v0/v1 span the post in x; v2 reaches
    # out in +z. Every vertex is >= 0.3 outside the post in x or z -> outside any margin.
    v0 = builder.add_particle(wp.vec3(-0.4, 0.47, 0.0), wp.vec3(0.0), 0.1)
    v1 = builder.add_particle(wp.vec3(0.4, 0.47, 0.0), wp.vec3(0.0), 0.1)
    v2 = builder.add_particle(wp.vec3(0.0, 0.47, 0.4), wp.vec3(0.0), 0.1)
    builder.add_triangle(v0, v1, v2)

    builder.color()
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    return model, (v0, v1, v2)


def test_edge_face_pushes_vertices_out(test, device):
    """A soft edge/face penetrating a rigid box pushes its triangle's vertices out.

    With section 2 absent the particle force stays zero (legacy count is 0, gravity off),
    so the vertices never move. With section 2 present the barycentric distribution drives
    v0 and v1 (the spanning edge) out of the box along the contact normal.

    The +y penetration depth is constant along the part of the edge inside the post, so the
    contact point is degenerate there and lands where the +y and +x exits are nearly
    equidistant (they differ by ~4e-5). Which face the contact resolves to is therefore
    decided by rounding and varies across devices, so assert the push along the emitted
    contact normal rather than along +y.
    """
    model, (v0, v1, _v2) = _build_edge_over_post(device)

    margin = 0.1
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=margin, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state_in = model.state()
    state_out = model.state()

    pipeline.collide(state_in, contacts)

    total = int(contacts.soft_contact_count.numpy()[0])
    idx = contacts.soft_contact_indices.numpy()[:total]
    # Precondition: legacy particle pass found nothing; the edge/face passes did.
    test.assertEqual(int(np.sum(idx[:, 1] < 0)), 0, "vertices should be outside the legacy particle margin")
    test.assertGreater(total, 0, "edge/face contacts must be detected")

    # Every record lies on one flat face of the post, so they share a normal. Assert that
    # rather than letting the push check below depend silently on record 0.
    normals = contacts.soft_contact_normal.numpy()[:total]
    test.assertTrue(
        bool(np.allclose(normals, normals[0], atol=1.0e-6)), "edge/face records should share one face normal"
    )
    normal = normals[0]

    solver = newton.solvers.SolverVBD(model)

    q_before = state_in.particle_q.numpy().copy()
    solver.step(state_in, state_out, None, contacts, dt=1.0 / 60.0)
    q_after = state_out.particle_q.numpy()

    # The two vertices of the spanning edge are pushed out along the contact normal.
    for name, v in (("v0", v0), ("v1", v1)):
        push = float(np.dot(q_after[v] - q_before[v], normal))
        test.assertGreater(push, 1.0e-3, f"{name} should be pushed along the contact normal")


def _build_sphere_on_fixed_soft_triangle(device):
    """A dynamic sphere resting on a FIXED soft triangle via a soft FACE contact.

    The triangle's three vertices have mass 0 (kinematic -> VBD never moves them) and lie in
    the z=0 plane, spanning wider than the sphere. The sphere bottom starts just below z=0 so
    the triangle face penetrates immediately, and gravity (-z) pulls the sphere down. Every
    triangle vertex is well outside the sphere, so the legacy particle pass finds nothing:
    only the *body-side* reaction from the soft FACE contact can keep the sphere from falling
    through. A sphere (convex SDF, unambiguous radial normal) keeps the contact normal stable
    as the body moves, isolating the body-side reaction under test.
    """
    builder = newton.ModelBuilder()  # up_axis = Z, gravity = -9.81 along -Z

    v0 = builder.add_particle(wp.vec3(-0.3, -0.3, 0.0), wp.vec3(0.0), 0.0, radius=0.0)
    v1 = builder.add_particle(wp.vec3(0.3, -0.3, 0.0), wp.vec3(0.0), 0.0, radius=0.0)
    v2 = builder.add_particle(wp.vec3(0.0, 0.3, 0.0), wp.vec3(0.0), 0.0, radius=0.0)
    builder.add_triangle(v0, v1, v2)

    # Sphere bottom (z = center - radius) starts slightly below z=0 -> immediate penetration.
    inertia = wp.mat33(2.0e-3, 0.0, 0.0, 0.0, 2.0e-3, 0.0, 0.0, 0.0, 2.0e-3)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.095), wp.quat_identity()),
        mass=0.5,
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_sphere(body=body, radius=0.1)

    builder.color()
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)
    return model, body


def test_edge_face_reacts_on_rigid_body(test, device):
    """The body-side reaction from a soft FACE contact supports a falling rigid box (S-a).

    Without the body-side section the body gets no reaction and free-falls through the fixed
    triangle (~4.9 m over 1 s); with it, the body is held up near its initial height.
    """
    model, body = _build_sphere_on_fixed_soft_triangle(device)

    margin = 0.1
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=margin, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state_in = model.state()
    state_out = model.state()

    pipeline.collide(state_in, contacts)
    total = int(contacts.soft_contact_count.numpy()[0])
    idx = contacts.soft_contact_indices.numpy()[:total]
    test.assertEqual(int(np.sum(idx[:, 1] < 0)), 0, "triangle vertices should be outside the legacy particle margin")
    test.assertGreater(total, 0, "a soft edge/face contact must be detected")

    solver = newton.solvers.SolverVBD(model)
    dt = 1.0 / 60.0
    z_before = float(state_in.body_q.numpy()[body, 2])

    for _ in range(60):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, dt)
        state_in, state_out = state_out, state_in

    z_after = float(state_in.body_q.numpy()[body, 2])
    test.assertGreater(z_after, z_before - 0.05, "box should be supported by the soft contact, not free-fall")


def test_edge_face_reacts_through_coupled_proxy(test, device):
    """Verify a detected face contact propagates through proxy coupling."""
    model, body = _build_sphere_on_fixed_soft_triangle(device)
    model.gravity.zero_()
    coupled = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupledProxy.Entry(name="body", solver=newton.solvers.SolverSemiImplicit, bodies=[body]),
            SolverCoupledProxy.Entry(
                name="soft",
                solver=lambda view: newton.solvers.SolverVBD(view, iterations=1),
                particles=list(range(model.particle_count)),
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="body", destination="soft", bodies=[body])],
            iterations=1,
        ),
    )
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()

    for step in range(2):
        pipeline.collide(state_in, contacts)
        if step == 0:
            total = int(contacts.soft_contact_count.numpy()[0])
            indices = contacts.soft_contact_indices.numpy()[:total]
            test.assertGreater(total, 0)
            test.assertTrue(np.all(indices[:, 1] >= 0), "only edge/face contacts should be detected")
        coupled.step(state_in, state_out, None, contacts, 1.0 / 60.0)
        state_in, state_out = state_out, state_in

    test.assertGreater(float(state_in.body_qd.numpy()[body, 2]), 0.0)


def _set_slot(arr, idx, value):
    a = arr.numpy()
    a[idx] = value
    arr.assign(a)


def _run_face_section2(device, shape_margin):
    """Build a single soft-FACE contact, seed the shared per-contact material via
    ``init_body_particle_contacts``, then run the production two-kernel sequence
    (``build_particle_body_contact_adjacency_active`` + ``gather_particle_body_contact_force_and_hessian``)
    with the given ``shape_margin`` array. The geometry gives a 0.05 penetration along +z; returns
    ``(forces, hessians, ke, bary, (p0, p1, p2))`` where ``ke`` is the mixed effective stiffness
    section 2 reads. All three vertices form one color group so one gather launch processes the
    whole triangle."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0.0), wp.quat_identity()), hx=1.0, hy=1.0, hz=1.0)
    p0 = builder.add_particle(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0), 0.1, radius=0.0)
    p1 = builder.add_particle(wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0), 0.1, radius=0.0)
    p2 = builder.add_particle(wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(p0, p1, p2)
    configure_sdf_for_collision_shapes(builder)
    model = builder.finalize(device=device)

    smax = 8
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1, soft_contact_max=smax)
    contacts = pipeline.contacts()
    state = model.state()

    # One FACE record. Contact point x = 0.6 v0 + 0.3 v1 + 0.1 v2 = (0.3, 0.1, 0); put the
    # rigid point 0.05 above it along +z so penetration = -(dot(n, x - bx)) = 0.05 > 0.
    bary = [0.6, 0.3, 0.1]
    contacts.soft_contact_count.assign([1])  # single total soft-contact count
    _set_slot(contacts.soft_contact_indices, 0, [p0, p1, p2])  # unified face record (v0, v1, v2)
    _set_slot(contacts.soft_contact_barycentric, 0, bary)
    _set_slot(contacts.soft_contact_shape, 0, 0)
    _set_slot(contacts.soft_contact_body_pos, 0, [0.3, 0.1, 0.05])
    _set_slot(contacts.soft_contact_body_vel, 0, [0.0, 0.0, 0.0])
    _set_slot(contacts.soft_contact_normal, 0, [0.0, 0.0, 1.0])

    # Dummy single-entry body arrays (the record's shape is on the world, body = -1, so these
    # are never indexed) to avoid passing empty/None body state.
    body_q = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
    body_qd = wp.zeros(1, dtype=wp.spatial_vector, device=device)
    body_com = wp.zeros(1, dtype=wp.vec3, device=device)
    forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
    hessians = wp.zeros(model.particle_count, dtype=wp.mat33, device=device)

    # Edge/face and particle contacts use the same pre-mixed material properties.
    material_ke = wp.zeros(smax, dtype=float, device=device)
    material_kd = wp.zeros(smax, dtype=float, device=device)
    material_mu = wp.zeros(smax, dtype=float, device=device)
    wp.launch(
        init_body_particle_contacts,
        dim=smax,
        inputs=[
            contacts.soft_contact_count,
            contacts.soft_contact_shape,
            model.soft_contact_ke,
            model.soft_contact_kd,
            model.soft_contact_mu,
            model.shape_material_ke,
            model.shape_material_kd,
            model.shape_material_mu,
            model.shape_material_friction_mode,
        ],
        outputs=[material_ke, material_kd, material_mu],
        device=device,
    )

    # Launch the production gather kernel the way SolverVBD does: build the per-particle
    # incidence lists over the active prefix, then gather one color group holding all three
    # triangle vertices.
    contact_head = wp.full(model.particle_count, -1, dtype=int, device=device)
    contact_next = wp.empty(3 * smax, dtype=int, device=device)
    wp.launch(
        build_particle_body_contact_adjacency_active,
        dim=smax,
        inputs=[
            contacts.soft_contact_indices,
            contacts.soft_contact_count,
            smax,
            contact_head,
            contact_next,
        ],
        device=device,
    )
    color_group = wp.array([p0, p1, p2], dtype=wp.int32, device=device)
    wp.launch(
        gather_particle_body_contact_force_and_hessian,
        dim=color_group.shape[0],
        block_dim=_PARTICLE_CONTACT_GATHER_BLOCK_DIM,
        inputs=[
            0.01,  # dt
            color_group,
            state.particle_q,  # pos_anchor == pos -> no damping / friction
            state.particle_q,
            1.0,  # friction_epsilon
            False,  # rigid_body_particle_contact_use_log_barrier
            model.particle_radius,
            contacts.soft_contact_indices,
            contact_head,
            contact_next,
            material_ke,
            material_kd,
            material_mu,
            model.shape_body,
            body_q,
            body_q,
            body_qd,
            body_com,
            contacts.soft_contact_shape,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
            shape_margin,
            contacts.soft_contact_barycentric,
            _SoftContactFilterData(),
        ],
        outputs=[forces, hessians],
        device=device,
    )
    # Return the mixed stiffness so callers can check the force and Hessian distribution.
    mixed_ke = float(material_ke.numpy()[0])
    return forces.numpy(), hessians.numpy(), mixed_ke, bary, (p0, p1, p2)


def test_barycentric_force_distribution(test, device):
    """Section 2 distributes a contact at x = sum_i bary_i*v_i as bary_i*F and bary_i^2*H.

    A single FACE record with an asymmetric barycentric weight isolates the distribution math:
    the per-vertex force must scale with bary_i and the per-vertex Hessian block with bary_i^2.
    """
    f, h, ke, bary, (p0, p1, p2) = _run_face_section2(device, wp.zeros(0, dtype=float, device=device))
    single_force = np.array([0.0, 0.0, 0.05 * ke])  # F = n * penetration * ke

    for i, vi in enumerate([p0, p1, p2]):
        np.testing.assert_allclose(f[vi], bary[i] * single_force, rtol=2e-4, atol=1e-4)
        # Hessian block = bary_i^2 * ke * outer(n, n); only the zz entry is non-zero.
        np.testing.assert_allclose(h[vi][2, 2], bary[i] ** 2 * ke, rtol=2e-4, atol=1e-4)
    # The distributed force sums back to the single-point force (sum of bary == 1).
    np.testing.assert_allclose(f[p0] + f[p1] + f[p2], single_force, rtol=2e-4, atol=1e-4)


def test_edge_face_uses_shape_margin(test, device):
    """A per-shape contact margin (#2994) widens the edge/face penetration by ``margin``.

    Same single-FACE scene; the geometric penetration is 0.05. With ``shape_margin = 0`` the
    total force is ke*0.05; with ``shape_margin = m`` for the contacted shape it is ke*(0.05+m).
    """
    m = 0.02
    # Both runs use a 1-entry per-shape array so only the margin *value* differs (not the
    # array-shape contract). test_barycentric_force_distribution covers the empty-array guard.
    f0, _, ke, _, verts = _run_face_section2(device, wp.array([0.0], dtype=float, device=device))
    fm, _, _, _, _ = _run_face_section2(device, wp.array([m], dtype=float, device=device))  # shape 0 margin
    verts = list(verts)
    np.testing.assert_allclose(f0[verts].sum(axis=0), [0.0, 0.0, 0.05 * ke], rtol=2e-4, atol=1e-4)
    np.testing.assert_allclose(fm[verts].sum(axis=0), [0.0, 0.0, (0.05 + m) * ke], rtol=2e-4, atol=1e-4)


def test_edge_face_mixes_shape_material(test, device):
    """Section 2 mixes the global soft material with the contacted shape's material (ke/kd arithmetic
    mean, mu geometric mean), so per-shape tuning (grippy fingers, low-friction table) reaches
    edge/face contacts. Regression guard: the path previously used only the global soft_contact_*.
    """
    f, _h, mixed_ke, _bary, verts = _run_face_section2(device, wp.array([0.0], dtype=float, device=device))
    fz = float(f[list(verts)].sum(axis=0)[2])
    # The normal force uses the *mixed* stiffness over the 0.05 penetration.
    np.testing.assert_allclose(fz, mixed_ke * 0.05, rtol=2e-4, atol=1e-4)

    # Precondition + regression guard: the box (shape 0) carries the default ShapeConfig.ke, distinct
    # from the global soft_contact_ke, so the mix is observable and differs from a global-only result.
    builder = newton.ModelBuilder()
    builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0.0), wp.quat_identity()), hx=1.0, hy=1.0, hz=1.0)
    m = builder.finalize(device=device)
    global_ke = float(m.soft_contact_ke)
    shape_ke = float(m.shape_material_ke.numpy()[0])
    test.assertNotAlmostEqual(shape_ke, global_ke)
    np.testing.assert_allclose(mixed_ke, 0.5 * (global_ke + shape_ke), rtol=1e-6)
    test.assertGreater(abs(fz - global_ke * 0.05), 1e-3, "edge/face force must use the mixed ke, not global-only")


def test_flag_off_is_inert(test, device):
    """With the flag off the edge/face passes produce nothing and section 2 is a pure no-op.

    Reuses the edge-over-post scene (gravity disabled, every vertex outside the legacy
    margin). Flag on pushes the vertices out (test_edge_face_pushes_vertices_out); flag off
    must leave them exactly where they started -- the new path is inert and the legacy path
    is untouched, so flag-off behavior is unchanged.
    """
    model, _verts = _build_edge_over_post(device)
    # Flag OFF at construction: the buffer has no edge/face headroom and the passes never run.
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=False
    )
    contacts = pipeline.contacts()
    state_in = model.state()
    state_out = model.state()

    pipeline.collide(state_in, contacts)
    test.assertEqual(int(contacts.soft_contact_count.numpy()[0]), 0, "flag off => no soft contacts")

    q_before = state_in.particle_q.numpy().copy()
    solver = newton.solvers.SolverVBD(model)
    solver.step(state_in, state_out, None, contacts, dt=1.0 / 60.0)
    q_after = state_out.particle_q.numpy()

    np.testing.assert_allclose(q_after, q_before, atol=1.0e-6, err_msg="flag off must not move the soft body")


def test_full_surface_rejected_for_vbd_proxy_particles(test, device):
    """Reject full-surface contacts during VBD proxy-particle harvesting."""
    builder = newton.ModelBuilder()
    b = builder.add_body()
    builder.add_shape_box(body=b, hx=0.1, hy=0.1, hz=0.1)
    p0 = builder.add_particle(wp.vec3(-0.2, -0.2, 0.6), wp.vec3(0.0), 0.1, radius=0.0)
    p1 = builder.add_particle(wp.vec3(0.2, -0.2, 0.6), wp.vec3(0.0), 0.1, radius=0.0)
    p2 = builder.add_particle(wp.vec3(0.0, 0.2, 0.6), wp.vec3(0.0), 0.1, radius=0.0)
    builder.add_triangle(p0, p1, p2)
    builder.color()  # SolverVBD requires a particle coloring
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=0.1, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()  # capability marker set True
    solver = newton.solvers.SolverVBD(model)

    harvest_kwargs = {
        "particle_qd_before": wp.zeros(model.particle_count, dtype=wp.vec3, device=device),
        "state": model.state(),
        "state_out": model.state(),
        "dt": 1.0 / 60.0,
    }
    with test.assertRaisesRegex(NotImplementedError, "proxy-particle"):
        solver.coupling_harvest_proxy_particle_forces(
            wp.array([0], dtype=int, device=device),
            wp.zeros(1, dtype=wp.vec3, device=device),
            contacts=contacts,
            **harvest_kwargs,
        )


def _mesh_sdf_backend_cube_scene(device, points, *, gravity):
    """A static cube mesh of half extent 0.5 m with a volume SDF, plus one soft triangle."""
    builder = newton.ModelBuilder(gravity=gravity)
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=True)
    cfg.configure_sdf(force_sdf=True)
    builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, 0.5, 0.5), cfg=cfg)
    ids = [builder.add_particle(wp.vec3(*point), wp.vec3(0.0), 0.1, radius=0.0) for point in points]
    builder.add_triangle(*ids)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        builder.add_edge(-1, -1, ids[a], ids[b])
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.02,
        enable_rigid_soft_full_surface_contact=True,
        rigid_soft_full_surface_mesh_backend="sdf",
    )
    return model, pipeline


def _cube_signed_distance(points, half_extent=0.5):
    """Exact signed distance [m] to an origin-centered cube."""
    q = np.abs(np.asarray(points, dtype=np.float64)) - half_extent
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def test_mesh_sdf_backend_pushes_penetrating_triangle_out(test, device):
    """Resolve deep mesh penetration with SDF mesh contacts.

    ``deep`` places a triangle 0.15 m below the cube's top face, beyond the contact band.
    ``pierced`` places one vertex inside near the +x face and two vertices outside above the
    top face. In both, every step must reduce the penetration until it is within the contact
    band. The triangle must then not sink deeper than the band again, and the particles that
    started inside must finish no more than 0.02 m inward of the face they started nearest to.
    """
    # Points, then the particles and the axis checked at the end against their nearest face: the
    # top face for the deep triangle, the +x face for the inside vertex of the pierced one.
    cases = {
        "deep": ([(-0.05, -0.04, 0.35), (0.06, -0.03, 0.35), (0.0, 0.07, 0.36)], slice(None), 2),
        "pierced": ([(0.30, 0.0, 0.62), (0.44, 0.0, 0.30), (0.30, 0.25, 0.62)], 1, 0),
    }
    for name, (points, exit_particles, exit_axis) in cases.items():
        with test.subTest(case=name):
            model, pipeline = _mesh_sdf_backend_cube_scene(device, points, gravity=(0.0, 0.0, 0.0))
            np.testing.assert_array_equal(pipeline._soft_sdf_mesh_shapes, [0])
            solver = newton.solvers.SolverVBD(model, iterations=10)
            state_in, state_out = model.state(), model.state()
            contacts = pipeline.contacts()
            depth = [float(-_cube_signed_distance(points).min())]
            for _ in range(60):
                pipeline.collide(state_in, contacts)
                solver.step(state_in, state_out, None, contacts, dt=1.0 / 600.0)
                state_in, state_out = state_out, state_in
                particle_q = state_in.particle_q.numpy()
                test.assertTrue(np.isfinite(particle_q).all())
                depth.append(float(-_cube_signed_distance(particle_q).min()))
            depth = np.array(depth)
            near_surface = int(np.argmax(depth < 0.02))
            test.assertGreater(near_surface, 0, f"penetration must fall below the contact band: {depth}")
            test.assertTrue(
                np.all(np.diff(depth[: near_surface + 1]) < 0.0), f"deep penetration must decrease every step: {depth}"
            )
            test.assertLess(float(depth[near_surface:].max()), 0.02, f"the triangle must not sink back deeper: {depth}")
            # An exterior position alone would also accept a triangle that crossed the cube.
            test.assertGreater(
                float(np.min(particle_q[exit_particles, exit_axis])),
                0.5 - 0.02,
                f"the particles must finish at their nearest face: {particle_q}",
            )


def test_mesh_sdf_backend_supports_resting_triangle(test, device):
    """Keep a triangle that rests on a mesh under gravity from sinking into it."""
    points = [(-0.2, -0.2, 0.502), (0.2, -0.2, 0.502), (0.0, 0.2, 0.502)]
    model, pipeline = _mesh_sdf_backend_cube_scene(device, points, gravity=(0.0, 0.0, -9.81))
    solver = newton.solvers.SolverVBD(model, iterations=10)
    state_in, state_out = model.state(), model.state()
    contacts = pipeline.contacts()
    for _ in range(120):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, dt=1.0 / 600.0)
        state_in, state_out = state_out, state_in
    particle_q = state_in.particle_q.numpy()
    test.assertTrue(np.isfinite(particle_q).all())
    test.assertGreater(float(_cube_signed_distance(particle_q).min()), -5.0e-3)
    # A triangle that fell through the cube would also be outside it: require it at the top face.
    np.testing.assert_allclose(particle_q[:, 2], 0.5, atol=5.0e-3)
    # The triangle stays over the top face instead of sliding off.
    test.assertLess(float(np.abs(particle_q[:, :2]).max()), 0.3)


class TestVBDFullSurfaceContact(unittest.TestCase):
    pass


# Volume SDFs are built with CUDA kernels and 3D textures.
add_function_test(
    TestVBDFullSurfaceContact,
    "test_mesh_sdf_backend_pushes_penetrating_triangle_out",
    test_mesh_sdf_backend_pushes_penetrating_triangle_out,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_mesh_sdf_backend_supports_resting_triangle",
    test_mesh_sdf_backend_supports_resting_triangle,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestVBDFullSurfaceContact,
    "test_edge_face_pushes_vertices_out",
    test_edge_face_pushes_vertices_out,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_edge_face_reacts_on_rigid_body",
    test_edge_face_reacts_on_rigid_body,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_edge_face_reacts_through_coupled_proxy",
    test_edge_face_reacts_through_coupled_proxy,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_barycentric_force_distribution",
    test_barycentric_force_distribution,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_edge_face_uses_shape_margin",
    test_edge_face_uses_shape_margin,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_edge_face_mixes_shape_material",
    test_edge_face_mixes_shape_material,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_flag_off_is_inert",
    test_flag_off_is_inert,
    devices=devices,
)
add_function_test(
    TestVBDFullSurfaceContact,
    "test_full_surface_rejected_for_vbd_proxy_particles",
    test_full_surface_rejected_for_vbd_proxy_particles,
    devices=devices,
)


# =====================================================================================
# DAT (Divide and Truncate) planar and rigid-body truncation
# =====================================================================================

_RIGID_SOFT_DAT_TEST_EPS = 1.0e-6


@wp.kernel
def _planar_truncation_probe(
    signed_distance: wp.array[float],
    normal_displacement: wp.array[float],
    gamma: float,
    minimum_signed_distance: float,
    t_out: wp.array[float],
):
    """Evaluate ``planar_truncation_t`` for batches of signed distances and normal displacements."""
    i = wp.tid()
    t_out[i] = planar_truncation_t(
        wp.vec3(0.0, 0.0, signed_distance[i]),
        wp.vec3(0.0, 0.0, normal_displacement[i]),
        wp.vec3(0.0, 0.0, 1.0),
        wp.vec3(0.0),
        gamma,
        minimum_signed_distance,
    )


@wp.kernel
def _large_coordinate_epsilon_ablation_probe(
    origin: float,
    initial_gap: float,
    normal_displacement: float,
    separation_eps: wp.array[float],
    t_out: wp.array[float],
    accepted_gap_out: wp.array[float],
):
    """Apply the production plane-placement/truncation math at a large origin."""
    i = wp.tid()
    n = wp.vec3(0.0, 0.0, 1.0)
    rigid_support = wp.vec3(origin, origin, origin)
    soft_start = wp.vec3(origin, origin, origin + initial_gap)
    soft_displacement = wp.vec3(0.0, 0.0, normal_displacement)
    plane_point, _lmbd = place_dat_division_plane(
        n,
        rigid_support,
        initial_gap,
        wp.max(-normal_displacement, 0.0),
        0.0,
        separation_eps[i],
    )
    t = planar_truncation_t(
        soft_start,
        soft_displacement,
        n,
        plane_point,
        0.85,
        separation_eps[i],
    )
    accepted = soft_start + t * soft_displacement
    t_out[i] = t
    # This subtraction happens after ``accepted`` has been stored as a vec3 of
    # FP32 values, exposing whether its intended positive gap is representable.
    accepted_gap_out[i] = accepted[2] - origin


def test_rigid_soft_dat_scale_aware_epsilon_prevents_fp32_gap_collapse(test, device):
    """A fixed micrometer band can round a truncated endpoint onto distant geometry."""
    origin = np.float32(1000.0)
    adjacent = np.nextafter(origin, np.float32(np.inf))
    initial_gap = float(adjacent - origin)
    base_eps = _RIGID_SOFT_DAT_TEST_EPS
    scale_eps = max(base_eps, 4.0 * np.finfo(np.float32).eps * float(origin))

    t_out = wp.empty(2, dtype=float, device=device)
    accepted_gap_out = wp.empty(2, dtype=float, device=device)
    wp.launch(
        _large_coordinate_epsilon_ablation_probe,
        dim=2,
        inputs=[
            float(origin),
            initial_gap,
            -initial_gap,
            wp.array([base_eps, scale_eps], dtype=float, device=device),
        ],
        outputs=[t_out, accepted_gap_out],
        device=device,
    )

    fixed_t, scaled_t = t_out.numpy()
    fixed_gap, scaled_gap = accepted_gap_out.numpy()
    test.assertGreater(fixed_t, 0.0, "the fixed epsilon control must attempt a partial advance")
    test.assertEqual(fixed_gap, 0.0, "that partial endpoint must collapse onto the rigid support in FP32")
    test.assertEqual(scaled_t, 0.0, "a worsening move from inside the representable band must be halted")
    test.assertEqual(scaled_gap, initial_gap, "halting must retain the original one-ULP separation")


@wp.kernel
def _reduce_truncations(values: wp.array[float], result: wp.array[float]):
    i = wp.tid()
    particle_vbd_kernels._min_truncation_fraction(result, i // 4, values[i])


def test_planar_truncation_uses_endpoint_signs(test, device):
    """Small normal motion still truncates when the proposed endpoint changes side."""
    s0 = 3.797968e-6
    normal_displacement = -9.053657e-6
    signed_distances = wp.array([s0, s0, -1.0e-6, -1.0e-6], dtype=float, device=device)
    normal_displacements = wp.array([normal_displacement, -1.0e-6, -1.0e-6, 1.0e-6], dtype=float, device=device)
    t_out = wp.empty(4, dtype=float, device=device)
    wp.launch(
        _planar_truncation_probe,
        dim=4,
        inputs=[signed_distances, normal_displacements, 0.85, 0.0],
        outputs=[t_out],
        device=device,
    )
    crossing_t = s0 / -normal_displacement
    expected_crossing_t = 0.85 * crossing_t
    np.testing.assert_allclose(
        t_out.numpy(),
        [expected_crossing_t, 1.0, 0.0, 1.0],
        rtol=0.0,
        atol=1.0e-6,
    )

    # Check bitwise ties, the smallest positive fraction and ignored candidates.
    tiny = np.nextafter(np.float32(0.0), np.float32(1.0))
    values = wp.array([-0.0, 0.0, 0.5, 1.0, 0.5, 1.0, tiny, 0.25, np.nan, np.inf, 1.0, 1.0], dtype=float, device=device)
    result = wp.ones(3, dtype=float, device=device)
    wp.launch(_reduce_truncations, dim=values.size, inputs=[values], outputs=[result], device=device)
    expected = np.array([0.0, tiny, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(result.numpy().view(np.uint32), expected.view(np.uint32))


@wp.kernel
def _soft_self_dat_epsilon_probe(result: wp.array[float]):
    """Build one VT and one EE soft-self plane and report band signed distances and truncations."""
    zero = wp.vec3(0.0)

    vertex = wp.vec3(0.0, 0.0, 8.0e-6)
    triangle_0 = wp.vec3(-1.0, -1.0, 0.0)
    triangle_1 = wp.vec3(1.0, -1.0, 0.0)
    triangle_2 = wp.vec3(0.0, 1.0, 0.0)
    vertex_displacement = wp.vec3(0.0, 0.0, -10.0e-6)
    vt_valid, vt_n, vt_d, vt_eps = create_vertex_triangle_division_plane_closest_pt(
        vertex,
        vertex_displacement,
        triangle_0,
        zero,
        triangle_1,
        zero,
        triangle_2,
        zero,
    )
    vt_t = float(-1.0)
    if vt_valid:
        vt_t = planar_truncation_t(vertex, vertex_displacement, vt_n, vt_d, 0.85, vt_eps)
    result[0] = wp.dot(vt_n, vertex - vt_d)
    result[1] = wp.dot(-vt_n, triangle_0 - vt_d)
    result[2] = wp.dot(vt_n, vertex + vt_t * vertex_displacement - triangle_0)
    result[3] = vt_t
    result[4] = vt_eps

    # A point already inside the positive-side half-band may recover freely,
    # but it may not move farther into the band.
    point_inside_band = vt_d + 0.5 * vt_eps * vt_n
    result[5] = planar_truncation_t(point_inside_band, -0.25 * vt_eps * vt_n, vt_n, vt_d, 0.85, vt_eps)
    result[6] = planar_truncation_t(point_inside_band, 0.25 * vt_eps * vt_n, vt_n, vt_d, 0.85, vt_eps)

    edge_0_a = wp.vec3(-1.0, 8.0e-6, 0.0)
    edge_0_b = wp.vec3(1.0, 8.0e-6, 0.0)
    edge_1_a = wp.vec3(-1.0, 0.0, 0.0)
    edge_1_b = wp.vec3(1.0, 0.0, 0.0)
    edge_0_displacement = wp.vec3(0.0, -10.0e-6, 0.0)
    ee_valid, ee_n, ee_d, ee_eps = create_edge_edge_division_plane_closest_pt(
        edge_0_a,
        edge_0_displacement,
        edge_0_b,
        edge_0_displacement,
        edge_1_a,
        zero,
        edge_1_b,
        zero,
    )
    ee_t = float(-1.0)
    if ee_valid:
        ee_t = planar_truncation_t(edge_0_a, edge_0_displacement, ee_n, ee_d, 0.85, ee_eps)
    result[7] = wp.dot(ee_n, edge_0_a - ee_d)
    result[8] = wp.dot(-ee_n, edge_1_a - ee_d)
    result[9] = wp.dot(ee_n, edge_0_a + ee_t * edge_0_displacement - edge_1_a)
    result[10] = ee_t
    result[11] = ee_eps


def test_soft_self_dat_uses_epsilon_separation(test, device):
    """VT and EE planes reserve epsilon, and inside-band motion cannot worsen separation."""
    result = wp.empty(12, dtype=float, device=device)
    wp.launch(_soft_self_dat_epsilon_probe, dim=1, outputs=[result], device=device)
    result = result.numpy()

    vt_positive_margin, vt_negative_margin, vt_accepted_gap, vt_t, vt_eps = result[:5]
    test.assertGreaterEqual(vt_positive_margin, 0.99 * vt_eps)
    test.assertGreaterEqual(vt_negative_margin, 0.99 * vt_eps)
    test.assertGreaterEqual(vt_accepted_gap, 2.0 * vt_eps)
    test.assertGreater(vt_t, 0.0)
    test.assertLess(vt_t, 1.0)
    test.assertEqual(result[5], 0.0)
    test.assertEqual(result[6], 1.0)

    ee_positive_margin, ee_negative_margin, ee_accepted_gap, ee_t, ee_eps = result[7:]
    test.assertGreaterEqual(ee_positive_margin, 0.99 * ee_eps)
    test.assertGreaterEqual(ee_negative_margin, 0.99 * ee_eps)
    test.assertGreaterEqual(ee_accepted_gap, 2.0 * ee_eps)
    test.assertGreater(ee_t, 0.0)
    test.assertLess(ee_t, 1.0)


def _run_soft_self_dat_truncation(
    device,
    positions,
    displacements,
    triangles,
    edges,
    vertex_triangle_pair=None,
    edge_edge_pair=None,
):
    """Run the Planar-DAT kernel for one explicitly prescribed primitive pair."""
    positions = np.asarray(positions, dtype=np.float32)
    displacements = np.asarray(displacements, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32).reshape((-1, 3))
    edges = np.asarray(edges, dtype=np.int32).reshape((-1, 4))
    particle_count = len(positions)
    edge_count = len(edges)
    collision_info = build_tri_mesh_collision_info(
        particle_count=particle_count,
        tri_count=len(triangles),
        edge_count=edge_count,
        vertex_collision_buffer_pre_alloc=1,
        edge_collision_buffer_pre_alloc=1,
        device=device,
    )

    vertex_counts = np.zeros(particle_count, dtype=np.int32)
    if vertex_triangle_pair is not None:
        vertex_index, triangle_index = vertex_triangle_pair
        vertex_pairs = np.zeros(2 * particle_count, dtype=np.int32)
        vertex_pairs[2 * vertex_index : 2 * vertex_index + 2] = (vertex_index, triangle_index)
        collision_info.vertex_colliding_triangles.assign(vertex_pairs)
        vertex_counts[vertex_index] = 1
    collision_info.vertex_colliding_triangles_count.assign(vertex_counts)

    edge_counts = np.zeros(edge_count, dtype=np.int32)
    if edge_edge_pair is not None:
        first_edge, second_edge = edge_edge_pair
        edge_pairs = np.zeros(2 * edge_count, dtype=np.int32)
        edge_pairs[2 * first_edge : 2 * first_edge + 2] = (first_edge, second_edge)
        collision_info.edge_colliding_edges.assign(edge_pairs)
        edge_counts[first_edge] = 1
    collision_info.edge_colliding_edges_count.assign(edge_counts)

    truncation_t = wp.ones(particle_count, dtype=float, device=device)
    wp.launch(
        apply_planar_truncation_parallel_by_collision,
        dim=max(particle_count, edge_count) * NUM_THREADS_PER_COLLISION_PRIMITIVE,
        inputs=[
            wp.array(positions, dtype=wp.vec3, device=device),
            wp.array(displacements, dtype=wp.vec3, device=device),
            wp.array(triangles, dtype=wp.int32, ndim=2, device=device),
            wp.array(edges, dtype=wp.int32, ndim=2, device=device),
            collision_info,
            0.85,
        ],
        outputs=[truncation_t],
        device=device,
    )
    return truncation_t.numpy()


def test_soft_self_dat_truncates_complete_primitive_pairs(test, device):
    """The shared VT/EE separators constrain every vertex; uncertifiable pairs are left unconstrained."""
    epsilon = _RIGID_SOFT_DAT_TEST_EPS

    with test.subTest(pair="moving VT vertex"):
        positions = np.array([[0.0, 0.0, 1.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        displacements = np.zeros_like(positions)
        displacements[0, 2] = -2.0
        actual = _run_soft_self_dat_truncation(
            device,
            positions,
            displacements,
            [[1, 2, 3]],
            [],
            vertex_triangle_pair=(0, 0),
        )
        # The still triangle keeps 5 % of the gap, so the vertex may travel 0.95 - epsilon.
        expected = np.array([0.85 * (0.95 - epsilon) / 2.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-6)
        test.assertLess(float(actual[0]), 0.85 * 0.5)

    with test.subTest(pair="moving VT triangle"):
        positions = np.array([[0.0, 0.0, 1.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        displacements = np.zeros_like(positions)
        displacements[1:, 2] = 2.0
        actual = _run_soft_self_dat_truncation(
            device,
            positions,
            displacements,
            [[1, 2, 3]],
            [],
            vertex_triangle_pair=(0, 0),
        )
        moving_t = 0.85 * (0.95 - epsilon) / 2.0
        np.testing.assert_allclose(actual, [1.0, moving_t, moving_t, moving_t], rtol=0.0, atol=1.0e-6)
        test.assertLess(float(np.max(actual[1:])), 0.85 * 0.5)

    with test.subTest(pair="moving EE edges"):
        positions = np.array(
            [
                [-1.0, 0.0, 0.5],
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 2.0],
                [-1.0, 0.0, -0.5],
                [1.0, 0.0, -0.5],
                [0.0, -1.0, -2.0],
            ]
        )
        displacements = np.zeros_like(positions)
        displacements[:2, 2] = -1.0
        displacements[3:5, 2] = 1.0
        actual = _run_soft_self_dat_truncation(
            device,
            positions,
            displacements,
            [[0, 1, 2], [3, 4, 5]],
            [[-1, -1, 0, 1], [-1, -1, 3, 4]],
            edge_edge_pair=(0, 1),
        )
        moving_t = 0.85 * (0.5 - epsilon)
        np.testing.assert_allclose(
            actual,
            [moving_t, moving_t, 1.0, moving_t, moving_t, 1.0],
            rtol=0.0,
            atol=1.0e-6,
        )
        test.assertLess(float(np.max(actual[[0, 1, 3, 4]])), 0.85 * 0.5)

    with test.subTest(pair="touching VT is left unconstrained"):
        # The vertex lies in the triangle's plane inside it: no strict separator exists.
        # Separating motion must pass untouched rather than freeze the pair at the reference.
        positions = np.array([[0.0, 0.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        displacements = np.zeros_like(positions)
        displacements[0, 2] = 1.0
        displacements[1:, 2] = -1.0
        actual = _run_soft_self_dat_truncation(
            device,
            positions,
            displacements,
            [[1, 2, 3]],
            [],
            vertex_triangle_pair=(0, 0),
        )
        np.testing.assert_array_equal(actual, np.ones(4))

    with test.subTest(pair="intersecting EE is left unconstrained"):
        positions = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        displacements = np.zeros_like(positions)
        displacements[:2, 2] = 1.0
        displacements[2:, 2] = -1.0
        actual = _run_soft_self_dat_truncation(
            device,
            positions,
            displacements,
            [],
            [[-1, -1, 0, 1], [-1, -1, 2, 3]],
            edge_edge_pair=(0, 1),
        )
        np.testing.assert_array_equal(actual, np.ones(4))


def test_ordered_self_contact_assembly(test, device):
    """Match scatter for resting and sliding layers regardless of candidate order."""
    builder = newton.ModelBuilder()
    for layer in range(2):
        builder.add_cloth_grid(
            pos=wp.vec3(0.012 * layer, 0.014 * layer, 0.005 * layer),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.2 * layer, 0.0, -0.1 * layer),
            dim_x=3,
            dim_y=3,
            cell_x=0.04,
            cell_y=0.04,
            mass=0.1,
        )
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_kd = 10.0
    model.soft_contact_mu = 0.4
    solver = newton.solvers.SolverVBD(
        model,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.025,
        particle_self_contact_gap=0.01,
        particle_rest_shape_contact_exclusion_radius=0.0,
        particle_topological_contact_filter_threshold=0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )
    state = model.state()
    solver._collision_detection_penetration_free(state)
    info = solver.trimesh_collision_info
    args = [
        model.tri_indices,
        model.edge_indices,
        info,
        solver.particle_self_contact_margin,
        model.soft_contact_ke,
        model.soft_contact_kd,
        model.soft_contact_mu,
        solver.friction_epsilon,
        solver._self_contact_edge_edge_parallel_epsilon,
    ]
    dt = 0.001
    pos = state.particle_q
    # The upper layer slides tangentially and closes the gap, exercising friction and damping.
    prev = wp.array(pos.numpy() - dt * state.particle_qd.numpy(), dtype=wp.vec3, device=device)
    outputs = [solver.particle_forces, solver.particle_hessians]

    def assemble(anchor, *, gather):
        for out in outputs:
            out.zero_()
        for color, group in enumerate(model.particle_color_groups):
            if gather:
                solver._self_contact_gather.accumulate(group, dt, anchor, pos, solver.particle_adjacency, args, outputs)
            else:
                wp.launch(
                    particle_vbd_kernels.accumulate_self_contact_force_and_hessian,
                    dim=solver.particle_self_contact_evaluation_kernel_launch_size,
                    inputs=[dt, color, anchor, pos, model.particle_colors, *args],
                    outputs=outputs,
                    device=device,
                )
        return [out.numpy().copy() for out in outputs]

    def check_assembly(anchor):
        reference = assemble(anchor, gather=False)
        result = assemble(anchor, gather=True)
        for actual, expected in zip(result, reference, strict=True):
            scale = np.max(np.abs(expected))
            test.assertGreater(scale, 0.0)
            np.testing.assert_allclose(actual, expected, atol=2.0e-6 * scale, rtol=0.0)
        return result

    resting = check_assembly(pos)
    sliding = check_assembly(prev)
    test.assertFalse(np.array_equal(resting[0], sliding[0]))

    # Reverse each detector row in place without changing the contact set.
    for name in ("vertex_colliding_triangles", "edge_colliding_edges"):
        pairs = getattr(info, name)
        rows = pairs.numpy().reshape(-1, 2)
        offsets = getattr(info, name + "_offsets").numpy()
        counts = getattr(info, name + "_count").numpy()
        sizes = getattr(info, name + "_buffer_sizes").numpy()
        test.assertGreater(counts.max(), 1)
        for base, count in zip(offsets[: len(counts)], np.minimum(counts, sizes), strict=True):
            rows[base : base + count] = rows[base : base + count][::-1]
        pairs.assign(rows.reshape(-1))
    solver._self_contact_gather.refresh()
    for anchor, baseline in ((pos, resting), (prev, sliding)):
        for actual, expected in zip(assemble(anchor, gather=True), baseline, strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_soft_self_dat_touching_pair_separates(test, device):
    """A patch whose edge starts exactly on another sheet lifts off instead of being pinned.

    Regression: freezing every vertex of an uncertifiable pair re-created the same reference at
    the next detection, so the pair was reported and frozen again indefinitely.
    """
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    # Static sheet spanning [-0.5, 0.5]^2 at z = 0 (zero mass pins it).
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5, -0.5, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.5,
        cell_y=0.5,
        mass=0.0,
        tri_ke=1.0e2,
        tri_ka=1.0e2,
        tri_kd=1.0e-4,
        particle_radius=1.0e-3,
    )
    sheet_count = builder.particle_count
    # Vertical patch whose bottom edge lies exactly in the sheet's interior, moving straight up.
    builder.add_cloth_grid(
        pos=wp.vec3(-0.1, 0.0, 0.0),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi / 2.0),
        vel=wp.vec3(0.0, 0.0, 1.0),
        dim_x=1,
        dim_y=1,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.1,
        tri_ke=1.0e2,
        tri_ka=1.0e2,
        tri_kd=1.0e-4,
        particle_radius=1.0e-3,
    )
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=3,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.02,
        particle_self_contact_gap=0.02,
        particle_rest_shape_contact_exclusion_radius=0.0,
        particle_topological_contact_filter_threshold=0,
    )
    state_0, state_1 = model.state(), model.state()
    z_before = state_0.particle_q.numpy()[sheet_count:, 2].copy()
    for _ in range(5):
        solver.step(state_0, state_1, None, None, 1.0e-3)
        state_0, state_1 = state_1, state_0
    z_after = state_0.particle_q.numpy()[sheet_count:, 2]
    test.assertTrue(np.all(z_after > z_before), msg=f"patch did not separate: {z_before} -> {z_after}")
    np.testing.assert_array_equal(solver.truncation_ts.numpy()[sheet_count:], 1.0)


@wp.kernel
def _rigid_trajectory_truncation_probe(
    n: wp.vec3,
    d: wp.vec3,
    c0: wp.vec3,
    dx: wp.vec3,
    axis: wp.vec3,
    angle: float,
    offset0: wp.vec3,
    gamma_r: float,
    use_interval_arithmetic: bool,
    trajectory_samples: int,
    t_out: wp.array[float],
):
    """Evaluate ``rigid_trajectory_truncation_t`` for one rigid trajectory against one plane."""
    t_out[0] = rigid_trajectory_truncation_t(
        n, d, c0, dx, axis, angle, offset0, gamma_r, 1.0e-3, use_interval_arithmetic, trajectory_samples
    )


@wp.kernel
def _rigid_point_trajectory_probe(
    t: float,
    c0: wp.vec3,
    dx: wp.vec3,
    axis: wp.vec3,
    angle: float,
    offset0: wp.vec3,
    point_out: wp.array[wp.vec3],
):
    """Evaluate ``rigid_point_trajectory`` at one interpolation parameter."""
    point_out[0] = rigid_point_trajectory(t, c0, dx, axis, angle, offset0)


def _probe_rigid_point_trajectory(device, t, c0, dx, axis, angle, offset0):
    """Launch ``_rigid_point_trajectory_probe`` on ``device`` and return the trajectory point."""
    point_out = wp.empty(1, dtype=wp.vec3, device=device)
    wp.launch(
        _rigid_point_trajectory_probe,
        dim=1,
        inputs=[t, wp.vec3(*c0), wp.vec3(*dx), wp.vec3(*axis), angle, wp.vec3(*offset0)],
        outputs=[point_out],
        device=device,
    )
    return point_out.numpy()[0]


def _probe_trajectory_truncation(
    device,
    n,
    d,
    c0,
    dx,
    axis,
    angle,
    offset0,
    gamma_r,
    use_interval_arithmetic=False,
    trajectory_samples=8,
):
    """Launch ``_rigid_trajectory_truncation_probe`` on ``device`` and return the truncation scalar."""
    t_out = wp.zeros(1, dtype=float, device=device)
    wp.launch(
        _rigid_trajectory_truncation_probe,
        dim=1,
        inputs=[
            wp.vec3(*n),
            wp.vec3(*d),
            wp.vec3(*c0),
            wp.vec3(*dx),
            wp.vec3(*axis),
            angle,
            wp.vec3(*offset0),
            gamma_r,
            use_interval_arithmetic,
            trajectory_samples,
        ],
        outputs=[t_out],
        device=device,
    )
    return float(t_out.numpy()[0])


def _probe_rigid_dat_returning_sdf_arc(
    device,
    use_interval_arithmetic,
    *,
    rigid_anchor=None,
    plane_normal=(1.0, 0.0, 0.0),
    plane_point=None,
    rotation_angle=math.pi,
    trajectory_samples=8,
):
    """Probe a rotating rigid SDF point that crosses and returns through a plane."""

    if rigid_anchor is None:
        phi = math.pi / 16.0
        rigid_anchor = (math.cos(phi), -math.sin(phi), 0.0)
    if plane_point is None:
        plane_point = (0.5 * (0.99 + rigid_anchor[0]), 0.0, 0.0)
    return _probe_trajectory_truncation(
        device,
        plane_normal,
        plane_point,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        rotation_angle,
        rigid_anchor,
        1.0,
        use_interval_arithmetic,
        trajectory_samples,
    )


def test_rigid_dat_trajectory_truncation(test, device):
    """Compare Stage 1 sampling+bisection with optional Stage 2 interval verification."""
    # The production trajectory uses Rodrigues directly for every angle; there
    # is no separate first-order branch at small angles.
    small_angle = 5.0e-8
    small_angle_point = _probe_rigid_point_trajectory(
        device, 1.0, (0, 0, 0), (0, 0, 0), (0, 0, 1), small_angle, (1, 0, 0)
    )
    test.assertTrue(np.allclose(small_angle_point, (math.cos(small_angle), math.sin(small_angle), 0.0), atol=1e-12))
    identity_point = _probe_rigid_point_trajectory(device, 1.0, (0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0, (1, 2, 3))
    test.assertTrue(np.array_equal(identity_point, (1.0, 2.0, 3.0)))

    # A point already behind its assigned plane is outside Algorithm 1's
    # precondition. Both modes use the same explicit recovery policy: strict
    # endpoint improvement is accepted, while further violation is blocked.
    for use_interval_arithmetic in (False, True):
        recovery_t = _probe_trajectory_truncation(
            device,
            (0, 1, 0),
            (0, 0, 0),
            (0, 0, 0),
            (0, -0.2, 0),
            (0, 0, 1),
            0.0,
            (0, 0.1, 0),
            0.85,
            use_interval_arithmetic,
        )
        worsening_t = _probe_trajectory_truncation(
            device,
            (0, 1, 0),
            (0, 0, 0),
            (0, 0, 0),
            (0, 0.1, 0),
            (0, 0, 1),
            0.0,
            (0, 0.1, 0),
            0.85,
            use_interval_arithmetic,
        )
        test.assertEqual(recovery_t, 1.0)
        test.assertEqual(worsening_t, 0.0)

        # Endpoint recovery is insufficient for a curved rigid trajectory. The
        # point starts behind its negative-side boundary, first moves farther
        # into the forbidden band, and only then ends on the safe side. Any
        # penetration-directed portion must halt the complete rigid update.
        returning_recovery_t = _probe_trajectory_truncation(
            device,
            (1.0, 0.0, 0.0),
            (0.8, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            2.0 * math.pi / 3.0,
            (math.cos(-math.pi / 6.0), math.sin(-math.pi / 6.0), 0.0),
            0.85,
            use_interval_arithmetic,
        )
        test.assertEqual(returning_recovery_t, 0.0)

        # The true normal derivative of this quarter-circle recovery is zero
        # at t=0 and strictly negative afterward. Directed interval rounding
        # may return a positive subnormal upper bound for that exact zero; it
        # must not freeze an otherwise monotone separating trajectory.
        monotone_recovery_t = _probe_trajectory_truncation(
            device,
            (1.0, 0.0, 0.0),
            (0.8, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            math.pi / 2.0,
            (1.0, 0.0, 0.0),
            0.85,
            use_interval_arithmetic,
        )
        test.assertEqual(monotone_recovery_t, 1.0)

    # Pure rotation: point at radius 1 rotating pi/2 about z crosses plane y=0.5 at t=1/3
    # (sin(t*pi/2) = 0.5). gamma_r=1 leaves only the fixed 1e-3 safety backoff.
    t = _probe_trajectory_truncation(
        device, (0, 1, 0), (0, 0.5, 0), (0, 0, 0), (0, 0, 0), (0, 0, 1), math.pi / 2, (1, 0, 0), 1.0
    )
    test.assertAlmostEqual(t, 1.0 / 3.0 - 1e-3, delta=2e-3)

    # Same rotation with the opposite handedness moves the point away: no truncation.
    t = _probe_trajectory_truncation(
        device, (0, 1, 0), (0, 0.5, 0), (0, 0, 0), (0, 0, 0), (0, 0, -1), math.pi / 2, (1, 0, 0), 1.0
    )
    test.assertEqual(t, 1.0)

    # Pure translation degenerates to the straight-ray case: crossing at t=0.5.
    t = _probe_trajectory_truncation(
        device, (0, 1, 0), (0, 0.5, 0), (0, 0, 0), (0, 1, 0), (0, 0, 1), 0.0, (0, 0, 0), 0.85
    )
    test.assertAlmostEqual(t, 0.425, delta=2e-3)

    # The same cross-and-return arc starting exactly on the plane must stall;
    # checking only the end point would incorrectly release it.
    phi = math.pi / 16.0
    t_interval = _probe_trajectory_truncation(
        device,
        (1, 0, 0),
        (math.cos(phi), 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 1),
        math.pi,
        (math.cos(-phi), math.sin(-phi), 0),
        1.0,
        True,
    )
    test.assertEqual(t_interval, 0.0, "interval arithmetic must stall a boundary trajectory that returns")

    # Screw motion that stays on the safe side of the plane.
    t = _probe_trajectory_truncation(
        device, (0, 1, 0), (0, 0.5, 0), (0, 0, 0), (0.3, -0.2, 0), (0, 0, 1), 0.3, (0.2, -0.3, 0), 0.85
    )
    test.assertEqual(t, 1.0)

    # A valid start exactly on the plane blocks an approaching update...
    t = _probe_trajectory_truncation(
        device, (0, 1, 0), (0, 0.5, 0), (0, 0, 0), (0, 0.1, 0), (0, 0, 1), 0.0, (0, 0.5, 0), 0.85
    )
    test.assertEqual(t, 0.0)

    # ...while a separating update from the same boundary point stays free.
    t = _probe_trajectory_truncation(
        device, (0, 1, 0), (0, 0.5, 0), (0, 0, 0), (0, -0.1, 0), (0, 0, 1), 0.0, (0, 0.5, 0), 0.85
    )
    test.assertEqual(t, 1.0)


def test_rigid_dat_interval_flag_catches_returning_sdf_arc(test, device):
    """Stage 2 catches a crossing that returns between adjacent Stage-1 samples."""

    stage1_t = _probe_rigid_dat_returning_sdf_arc(device, use_interval_arithmetic=False)
    interval_t = _probe_rigid_dat_returning_sdf_arc(device, use_interval_arithmetic=True)
    test.assertEqual(stage1_t, 1.0, "Stage 1 endpoint samples intentionally miss this returning arc")
    test.assertLess(interval_t, 1.0 / 16.0, "Stage 2 must detect the between-sample crossing")


def test_rigid_dat_interval_catches_quarter_circle_tangent_peak(test, device):
    """Interval verification removes Stage-1's even/odd sampling coincidence."""

    epsilon = 1.0e-4
    plane_rhs = math.sqrt(2.0) - epsilon
    inv_sqrt_two = 1.0 / math.sqrt(2.0)
    probe_args = {
        "rigid_anchor": (1.0, 0.0, 0.0),
        "plane_normal": (inv_sqrt_two, inv_sqrt_two, 0.0),
        "plane_point": (0.5 * plane_rhs, 0.5 * plane_rhs, 0.0),
        "rotation_angle": math.pi / 2.0,
    }

    even_stage1_t = _probe_rigid_dat_returning_sdf_arc(device, False, trajectory_samples=8, **probe_args)
    odd_stage1_t = _probe_rigid_dat_returning_sdf_arc(device, False, trajectory_samples=9, **probe_args)
    odd_interval_t = _probe_rigid_dat_returning_sdf_arc(device, True, trajectory_samples=9, **probe_args)

    first_crossing = (math.pi / 4.0 - math.acos(plane_rhs / math.sqrt(2.0))) / (math.pi / 2.0)
    expected_t = first_crossing - 1.0e-3
    test.assertAlmostEqual(even_stage1_t, expected_t, delta=5.0e-5)
    test.assertEqual(odd_stage1_t, 1.0, "nine samples straddle and miss the narrow peak at t=1/2")
    test.assertAlmostEqual(odd_interval_t, expected_t, delta=5.0e-5)
    test.assertLess(odd_interval_t, 0.5)


def _build_sphere_drop_on_cloth(device):
    """A heavy rigid sphere shot at a pinned cloth grid: a stress scene where penalty
    forces alone cannot prevent penetration within a step."""
    builder = newton.ModelBuilder()  # Z up, gravity -Z
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5, -0.5, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=16,
        dim_y=16,
        cell_x=1.0 / 16.0,
        cell_y=1.0 / 16.0,
        mass=0.05,
        fix_left=True,
        fix_right=True,
        fix_top=True,
        fix_bottom=True,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-1,
        edge_ke=1.0e-2,
        particle_radius=5.0e-3,
    )
    inertia_val = 0.4 * 20.0 * 0.25**2
    inertia = wp.mat33(inertia_val, 0.0, 0.0, 0.0, inertia_val, 0.0, 0.0, 0.0, inertia_val)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()),
        mass=20.0,
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_sphere(body=body, radius=0.25)
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_ke = 1.0e4
    model.soft_contact_kd = 1.0e-5
    model.soft_contact_mu = 0.5
    return model, body


def _run_sphere_drop(device, enable_dat, drop_speed=8.0, frames=60):
    """Drop a rigid sphere onto pinned cloth and return the worst penetration and the final sphere height."""
    model, body = _build_sphere_drop_on_cloth(device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=4,
        rigid_soft_enable_dat=enable_dat,
        rigid_body_particle_contact_buffer_size=1024,
        collision_pipeline=pipeline,
    )
    state_in, state_out = model.state(), model.state()
    qd = state_in.body_qd.numpy()
    qd[body][:3] = [0.0, 0.0, -drop_speed]
    state_in.body_qd.assign(qd)

    worst_pen = 0.0
    body_z = 0.0
    for _frame in range(frames):
        solver.step(state_in, state_out, None, None, 1.0 / 60.0)
        state_in, state_out = state_out, state_in
        q = state_in.particle_q.numpy()
        bq = state_in.body_q.numpy()[body]
        if not (np.isfinite(q).all() and np.isfinite(bq).all()):
            raise AssertionError("simulation produced non-finite state")
        gap = np.linalg.norm(q - bq[None, :3], axis=1) - 0.25
        worst_pen = max(worst_pen, -float(gap.min()))
        body_z = float(bq[2])
    return worst_pen, body_z


def test_rigid_dat_sphere_drop_penetration_free(test, device):
    """Rigid DAT keeps a fast heavy sphere penetration-free against a pinned cloth grid.

    The control run (DAT off) penetrates and tunnels through under the same conditions,
    verifying that the assertion is meaningful.
    """
    worst_pen, body_z = _run_sphere_drop(device, enable_dat=True)
    test.assertLessEqual(worst_pen, 1.0e-4, "rigid DAT must keep cloth vertices outside the sphere")
    test.assertGreater(body_z, -0.5, "sphere must be caught by the cloth, not tunnel through")

    worst_pen_ctrl, body_z_ctrl = _run_sphere_drop(device, enable_dat=False)
    test.assertTrue(
        worst_pen_ctrl > 1.0e-3 or body_z_ctrl < -1.0,
        "control without DAT should penetrate or tunnel; if it no longer does, strengthen this stress",
    )


def test_rigid_dat_graph_capture_replays_match_eager(test, device):
    """A captured DAT step replays penetration-free and tracks the eager run.

    DAT adds per-step launches, device-side reference resets and schedule-dependent
    host branching; all of it must be capturable. Two identical sphere-drop scenes are
    warmed up eagerly, then one keeps stepping eagerly while the other replays a graph
    of the same two-substep sequence. The solver is not run-to-run deterministic
    (soft-contact ordering), and the impact amplifies that rounding noise several
    times per frame, up to ~1e-2 m once the sphere has stopped. The runs are
    therefore compared late in the impact, while the noise is still below 1e-6 m.
    """

    def make_scene():
        model, body = _build_sphere_drop_on_cloth(device)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1)
        solver = newton.solvers.SolverVBD(
            model,
            iterations=4,
            rigid_soft_enable_dat=True,
            rigid_body_particle_contact_buffer_size=1024,
            collision_pipeline=pipeline,
        )
        state_a, state_b = model.state(), model.state()
        qd = state_a.body_qd.numpy()
        qd[body][:3] = [0.0, 0.0, -8.0]
        state_a.body_qd.assign(qd)
        return solver, state_a, state_b, body

    dt = 1.0 / 60.0
    frames = 8
    eager_solver, e0, e1, body = make_scene()
    graph_solver, g0, g1, _ = make_scene()
    for solver, s0, s1 in ((eager_solver, e0, e1), (graph_solver, g0, g1)):
        solver.step(s0, s1, None, None, dt)
        solver.step(s1, s0, None, None, dt)

    gc.collect()
    with wp.ScopedCapture(device=device) as capture:
        graph_solver.step(g0, g1, None, None, dt)
        graph_solver.step(g1, g0, None, None, dt)
    test.assertIsNotNone(capture.graph)

    body_z_before = float(g0.body_q.numpy()[body][2])
    for _frame in range(frames):
        eager_solver.step(e0, e1, None, None, dt)
        eager_solver.step(e1, e0, None, None, dt)
        wp.capture_launch(capture.graph)
    wp.synchronize_device(device)

    q_eager, q_graph = e0.particle_q.numpy(), g0.particle_q.numpy()
    bq_eager, bq_graph = e0.body_q.numpy(), g0.body_q.numpy()
    test.assertTrue(np.isfinite(q_graph).all() and np.isfinite(bq_graph).all())
    test.assertLess(float(bq_graph[body][2]), body_z_before, "graph replays must advance the simulation")
    envelope = 1.0e-4  # eager runs differ from each other by less than 1e-6 here
    np.testing.assert_allclose(q_graph, q_eager, rtol=0.0, atol=envelope)
    np.testing.assert_allclose(bq_graph, bq_eager, rtol=0.0, atol=envelope)
    for name, q, bq in (("eager", q_eager, bq_eager), ("replayed", q_graph, bq_graph)):
        gap = np.linalg.norm(q - bq[body][None, :3], axis=1) - 0.25
        test.assertLessEqual(-float(gap.min()), 1.0e-4, f"{name} DAT steps must keep cloth vertices outside the sphere")


def test_rigid_dat_requires_owned_pipeline(test, device):
    """Enabling rigid DAT without a solver-owned pipeline raises: the DAT reference poses
    must be snapshotted at the exact detection instants the solver drives."""
    model, _body = _build_sphere_drop_on_cloth(device)
    with test.assertRaises(ValueError):
        newton.solvers.SolverVBD(model, rigid_soft_enable_dat=True)


def test_rigid_dat_requires_positive_rigid_soft_query_radius(test, device):
    """DAT rejects a zero total query radius, not merely a zero pipeline gap."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.2), vel=wp.vec3(0.0), mass=0.1, radius=0.0)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(xform=wp.transform_identity(), mass=1.0, inertia=inertia, lock_inertia=True)
    builder.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(margin=0.0))
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.0)
    with test.assertRaisesRegex(ValueError, "positive minimum rigid-soft query radius"):
        newton.solvers.SolverVBD(model, rigid_soft_enable_dat=True, collision_pipeline=pipeline)


def test_rigid_dat_motion_bound_uses_minimum_query_radius(test, device):
    """The shared motion budget includes the smallest particle radius and shape margin.

    VT realizes the global particle-radius minimum directly. TV's barycentric radius and EE's
    maximum endpoint radius cannot be smaller, so this is a lower bound for every feature family.
    """
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_particle(pos=wp.vec3(-1.0, 0.0, 0.0), vel=wp.vec3(0.0), mass=0.1, radius=0.02)
    builder.add_particle(pos=wp.vec3(1.0, 0.0, 0.0), vel=wp.vec3(0.0), mass=0.1, radius=0.05)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(xform=wp.transform_identity(), mass=1.0, inertia=inertia, lock_inertia=True)
    builder.add_shape_sphere(
        body,
        radius=0.1,
        cfg=newton.ModelBuilder.ShapeConfig(margin=0.03),
    )
    builder.add_shape_sphere(
        body,
        xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        radius=0.1,
        cfg=newton.ModelBuilder.ShapeConfig(margin=0.07),
    )
    builder.color()
    model = builder.finalize(device=device)
    soft_gap = 0.01
    relaxation = 0.85
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=soft_gap)
    solver = newton.solvers.SolverVBD(
        model,
        rigid_soft_enable_dat=True,
        dat_conservative_bound_relaxation=relaxation,
        collision_pipeline=pipeline,
    )

    expected_query_radius_min = soft_gap + 0.02 + 0.03
    expected_max_displacement = 0.5 * relaxation * expected_query_radius_min
    test.assertAlmostEqual(solver._rigid_soft_query_radius_min, expected_query_radius_min, places=7)
    test.assertAlmostEqual(solver._rigid_dat_particle_max_displacement, expected_max_displacement, places=7)
    np.testing.assert_allclose(
        solver._rigid_dat_body_max_displacement.numpy(),
        expected_max_displacement,
        rtol=0.0,
        atol=1.0e-7,
    )


def test_rigid_dat_validates_conservative_bound_relaxation(test, device):
    """Rigid DAT requires the strict relaxation interval used by its motion bound."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    model = builder.finalize(device=device)

    for relaxation in (-0.1, 0.0, 1.0, 1.1, np.nan, np.inf):
        with test.subTest(relaxation=relaxation):
            with test.assertRaisesRegex(ValueError, r"must be in \(0, 1\)"):
                newton.solvers.SolverVBD(
                    model,
                    dat_conservative_bound_relaxation=relaxation,
                )

    for relaxation in (1.0e-6, 0.5, 1.0 - 1.0e-6):
        with test.subTest(relaxation=relaxation):
            solver = newton.solvers.SolverVBD(
                model,
                dat_conservative_bound_relaxation=relaxation,
            )
            test.assertEqual(solver.dat_conservative_bound_relaxation, relaxation)


def test_rigid_dat_rejects_missing_body_pose(test, device):
    """A null body pose is valid only for static-world geometry, never for a model with bodies."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.2), vel=wp.vec3(0.0), mass=0.1, radius=0.0)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(mass=1.0, inertia=inertia, lock_inertia=True)
    builder.add_shape_sphere(body, radius=0.1)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.01)
    solver = newton.solvers.SolverVBD(model, rigid_soft_enable_dat=True, collision_pipeline=pipeline)

    state = model.state()
    state.body_q = None
    with test.assertRaisesRegex(ValueError, "requires body_q"):
        solver._penetration_free_truncation(state, solver.contacts)


def _run_rigid_only_contact(device, enable_rigid_soft_dat):
    """Run an ordinary rigid sphere impact with no soft degrees of freedom."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    radius = 0.2
    mass = 1.0
    inertia_value = 0.4 * mass * radius * radius
    inertia = wp.mat33(
        inertia_value,
        0.0,
        0.0,
        0.0,
        inertia_value,
        0.0,
        0.0,
        0.0,
        inertia_value,
    )
    bodies = []
    for x in (-0.5, 0.5):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
            mass=mass,
            inertia=inertia,
            lock_inertia=True,
        )
        builder.add_shape_sphere(body, radius=radius)
        bodies.append(body)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    solver = newton.solvers.SolverVBD(
        model,
        iterations=8,
        rigid_soft_enable_dat=enable_rigid_soft_dat,
        collision_pipeline=pipeline,
    )
    state_in, state_out = model.state(), model.state()
    qd = state_in.body_qd.numpy()
    qd[bodies[0]][0] = 2.0
    qd[bodies[1]][0] = -2.0
    state_in.body_qd.assign(qd)
    saw_contact = False
    for _ in range(30):
        solver.step(state_in, state_out, None, None, 1.0 / 60.0)
        state_in, state_out = state_out, state_in
        saw_contact |= int(solver.contacts.rigid_contact_count.numpy()[0]) > 0
    return (
        state_in.body_q.numpy(),
        state_in.body_qd.numpy(),
        saw_contact,
        solver.rigid_soft_enable_dat,
        solver._rigid_dat_body_max_displacement.numpy(),
        solver._rigid_dat_particle_max_displacement,
    )


def test_rigid_soft_dat_initializes_for_rigid_only_model(test, device):
    """Keep requested DAT initialized while ordinary rigid-only ALM contact remains active."""
    q_dat, qd_dat, saw_contact, dat_enabled, body_max_displacement, particle_max_displacement = _run_rigid_only_contact(
        device, True
    )

    test.assertTrue(dat_enabled)
    test.assertTrue(saw_contact)
    test.assertTrue(np.isfinite(q_dat).all())
    test.assertTrue(np.isfinite(qd_dat).all())
    test.assertTrue(np.isinf(body_max_displacement).all())
    test.assertTrue(np.isinf(particle_max_displacement))


def _run_free_flight_distance(test, device, frequency_type, frequency, speed=6.0, frames=10):
    """Measure free rigid motion under the rigid-soft DAT budget for a schedule."""
    _Frequency = newton.solvers.SolverBase.CollisionFrequencyType
    radius = 0.2
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_particle(pos=wp.vec3(100.0, 0.0, 0.0), vel=wp.vec3(0.0), mass=0.0, radius=0.0)
    inertia_val = 0.4 * 5.0 * radius * radius
    inertia = wp.mat33(inertia_val, 0.0, 0.0, 0.0, inertia_val, 0.0, 0.0, 0.0, inertia_val)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=5.0,
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_sphere(body=body, radius=radius)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        contact_matching="latest",
        soft_contact_gap=0.05,
    )
    solver = newton.solvers.SolverVBD(
        model,
        iterations=10,
        rigid_soft_enable_dat=True,
        collision_pipeline=pipeline,
        collision_frequency={newton.solvers.SolverBase.CollisionSlot.RIGID: frequency},
        collision_frequency_type={newton.solvers.SolverBase.CollisionSlot.RIGID: frequency_type},
    )
    state_in, state_out = model.state(), model.state()
    qd = state_in.body_qd.numpy()
    qd[body][:3] = [speed, 0.0, 0.0]
    state_in.body_qd.assign(qd)
    for _frame in range(frames):
        solver.step(state_in, state_out, None, None, 1.0 / 60.0)
        state_in, state_out = state_out, state_in
    test.assertTrue(np.isfinite(state_in.body_q.numpy()).all())
    return float(state_in.body_q.numpy()[body][0])


def test_rigid_dat_collision_frequency_budget(test, device):
    """Raising rigid-soft detection frequency widens the DAT motion budget.

    The per-body budget is 0.5 * gamma * detection slack PER DETECTION INTERVAL, so a
    body faster than the per-step budget is throttled under PRE_POST_INIT but flies
    (nearly) freely when the reference resets every iteration (ITERATIONS k=1) — the
    configuration fix for the momentum-drain failure mode of infrequent detection.
    """
    _Frequency = newton.solvers.SolverBase.CollisionFrequencyType
    # 6 m/s -> 10 cm per step. soft gap 0.05, gamma 0.85: 2.125 cm per interval.
    # PRE_POST_INIT: 2 intervals/step -> <= ~4.25 cm/step. ITERATIONS k=1 with 10
    # iterations: 11 intervals/step -> unthrottled.
    x_slow = _run_free_flight_distance(test, device, _Frequency.PRE_POST_INIT, 1)
    x_fast = _run_free_flight_distance(test, device, _Frequency.ITERATIONS, 1)
    expected = 6.0 * 10.0 / 60.0  # unthrottled distance over 10 frames
    test.assertGreater(x_fast, 0.9 * expected, "ITERATIONS k=1 must not throttle this speed")
    test.assertLess(x_slow, 0.6 * expected, "PRE_POST_INIT should throttle this speed; retune if not")


def test_rigid_phase_applies_joint_dat_truncation(test, device):
    """A rigid-phase adaptive plane immediately truncates both sides of its SDF particle row."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 1.0), vel=wp.vec3(0.0), mass=1.0, radius=0.0)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(
        xform=wp.transform_identity(),
        mass=1.0,
        inertia=inertia,
        lock_inertia=True,
    )
    # Analytic box whose top face lies in the body's z=0 plane, so the stored
    # rigid surface point sits at the body origin like the upstream mesh triangle.
    builder.add_shape_box(
        body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
        hx=1.0,
        hy=1.0,
        hz=0.5,
    )
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=2.0,
    )
    solver = newton.solvers.SolverVBD(
        model,
        iterations=1,
        collision_pipeline=pipeline,
        rigid_soft_enable_dat=True,
    )
    state = model.state()
    pipeline.collide(state, solver.contacts)
    test.assertEqual(int(solver.contacts.soft_contact_count.numpy()[0]), 1)
    np.testing.assert_array_equal(solver.contacts.soft_contact_indices.numpy()[0], [0, -1, -1])
    solver._reset_dat_references(state, reset_rigid_soft=True, reset_particles=True)

    # From a unit reference gap, let both sides propose 0.8 m of approach. The
    # adaptive plane lies halfway between the references, so accepting only one
    # factor would leave the other primitive on the wrong side of that plane.
    solver.particle_displacements.assign(np.array([[0.0, 0.0, -0.8]], dtype=np.float32))
    particle_q = state.particle_q.numpy()
    particle_q[0] = [0.0, 0.0, 0.2]
    state.particle_q.assign(particle_q)
    body_q = state.body_q.numpy()
    body_q[body, :3] = [0.0, 0.0, 0.8]
    state.body_q.assign(body_q)

    solver._rigid_penetration_free_truncation(state, solver.contacts)

    particle_z = float(state.particle_q.numpy()[0, 2])
    rigid_z = float(state.body_q.numpy()[body, 2])
    test.assertLess(float(solver.truncation_ts.numpy()[0]), 1.0)
    test.assertLess(float(solver.body_truncation_ts.numpy()[body]), 1.0)
    test.assertGreater(particle_z, 0.2, "the rigid phase must apply the soft truncation factor")
    test.assertLess(rigid_z, 0.8, "the rigid phase must apply the rigid truncation factor")
    test.assertGreaterEqual(
        particle_z - rigid_z,
        1.9 * _RIGID_SOFT_DAT_TEST_EPS,
        "both accepted primitives must remain outside the epsilon band",
    )
    np.testing.assert_allclose(
        state.particle_q.numpy(),
        solver.pos_prev_collision_detection.numpy() + solver.particle_displacements.numpy(),
        rtol=0.0,
        atol=1.0e-7,
    )


def _run_bvh_dat_rotating_mesh(device, enable_dat, use_interval_arithmetic=False):
    """Rotate a long rigid mesh bar through a fixed soft vertex and inspect the active VT plane."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    particle = np.array([0.7, 0.3, 0.0])
    builder.add_particle(pos=wp.vec3(*particle), vel=wp.vec3(0.0), mass=0.0, radius=0.0)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0), wp.quat_identity()), mass=1.0, inertia=inertia, lock_inertia=True
    )
    box_mesh = newton.Mesh.create_box(1.0, 0.05, 0.05)
    builder.add_shape_mesh(body, mesh=box_mesh)
    builder.color()
    model = builder.finalize(device=device)
    # Disable the physical contact response so this regression isolates DAT's
    # curved-trajectory truncation from the penalty solver.
    model.soft_contact_ke = 0.0
    model.shape_material_ke.zero_()
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        soft_contact_gap=0.3,
        soft_contact_max=32,
        enable_rigid_soft_full_surface_contact=True,
    )
    probe_contacts = pipeline.contacts()
    probe_state = model.state()
    pipeline.collide(probe_state, probe_contacts)
    probe_count = min(int(probe_contacts.soft_contact_count.numpy()[0]), probe_contacts.soft_contact_max)
    probe_soft_indices = probe_contacts.soft_contact_indices.numpy()[:probe_count]
    probe_rigid_indices = probe_contacts.soft_contact_rigid_indices.numpy()[:probe_count]
    probe_body_pos = probe_contacts.soft_contact_body_pos.numpy()[:probe_count]
    vt_rows = np.flatnonzero(
        (probe_soft_indices[:, 0] == 0) & (probe_soft_indices[:, 1] < 0) & (probe_rigid_indices[:, 0] >= 0)
    )
    if len(vt_rows) == 0:
        raise AssertionError("rotation setup emitted no VT pair")
    pair_normals = particle[None, :] - probe_body_pos[vt_rows]
    pair_normals /= np.linalg.norm(pair_normals, axis=1)[:, None]
    row = int(vt_rows[np.argmax(pair_normals[:, 1])])
    dat_normal = particle - probe_body_pos[row]
    pair_gap = np.linalg.norm(dat_normal)
    dat_normal /= pair_gap
    # The soft vertex is fixed and the rigid triangle approaches, so the raw
    # adaptive fraction is one. Epsilon-aware placement backs the plane away
    # from the soft support by one clearance width.
    plane_point = probe_body_pos[row] + (pair_gap - _RIGID_SOFT_DAT_TEST_EPS) * dat_normal
    rigid_slots = probe_rigid_indices[row]
    mesh_indices = np.asarray(box_mesh.indices, dtype=np.int32).reshape(-1)
    mesh_vertices = np.asarray(box_mesh.vertices, dtype=np.float64)
    rigid_vertices_local = mesh_vertices[mesh_indices[rigid_slots]]
    solver = newton.solvers.SolverVBD(
        model,
        iterations=0,
        rigid_soft_enable_dat=enable_dat,
        rigid_soft_dat_use_interval_arithmetic=use_interval_arithmetic,
        collision_pipeline=pipeline,
    )
    state_in, state_out = model.state(), model.state()
    qd = state_in.body_qd.numpy()
    qd[body][3:] = [0.0, 0.0, 30.0]
    state_in.body_qd.assign(qd)
    solver.step(state_in, state_out, None, None, 1.0 / 60.0)

    pose = state_out.body_q.numpy()[body]
    qx, qy, qz, qw = pose[3:]
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    relative = particle - pose[:3]
    particle_local_y = -np.sin(yaw) * relative[0] + np.cos(yaw) * relative[1]

    q_vec = pose[3:6]
    q_w = pose[6]
    rotated_vertices = []
    for vertex in rigid_vertices_local:
        twice_cross = 2.0 * np.cross(q_vec, vertex)
        rotated_vertices.append(vertex + q_w * twice_cross + np.cross(q_vec, twice_cross) + pose[:3])
    rigid_plane_gaps = np.asarray(rotated_vertices) @ dat_normal - np.dot(plane_point, dat_normal)
    return {
        "particle_local_y": float(particle_local_y),
        "rigid_vertex_plane_gaps": rigid_plane_gaps,
        "soft_plane_gap": float(np.dot(dat_normal, particle - plane_point)),
    }


def test_bvh_dat_exact_rigid_triangle_truncates_rotation(test, device):
    """Exact rigid triangle vertices stop rotational crossing, not only translation."""
    dat = _run_bvh_dat_rotating_mesh(device, enable_dat=True)
    dat_interval = _run_bvh_dat_rotating_mesh(device, enable_dat=True, use_interval_arithmetic=True)
    control = _run_bvh_dat_rotating_mesh(device, enable_dat=False)
    for result in (dat, dat_interval):
        test.assertGreaterEqual(
            result["particle_local_y"], 0.05 - 1.0e-4, "DAT must keep the vertex above the rotating bar"
        )
        test.assertGreaterEqual(result["soft_plane_gap"], 0.75 * _RIGID_SOFT_DAT_TEST_EPS)
        test.assertTrue(
            np.all(result["rigid_vertex_plane_gaps"] <= -0.75 * _RIGID_SOFT_DAT_TEST_EPS),
            "every selected rigid-triangle vertex must remain beyond the negative epsilon boundary",
        )
    test.assertLess(control["particle_local_y"], 0.05 - 1.0e-3, "control must enter or cross the rotating bar")


def _run_vt_dat_row(
    device,
    particle_z,
    stored_normal,
    displacement_z,
    moving_body=False,
    body_displacement_z=1.0e-3,
    world_origin=0.0,
):
    """Apply one dense VT DAT row and return its particle and body factors."""
    from newton._src.solvers.vbd.rigid_vbd_kernels import apply_rigid_soft_truncation  # noqa: PLC0415

    rigid_mesh = wp.Mesh(
        points=wp.array(
            [[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.0, 0.01, 0.0]],
            dtype=wp.vec3,
            device=device,
        ),
        indices=wp.array([0, 1, 2], dtype=wp.int32, device=device),
    )
    truncation_ts = wp.ones(1, dtype=float, device=device)
    body_truncation_ts = (
        wp.ones(1, dtype=float, device=device) if moving_body else wp.empty(0, dtype=float, device=device)
    )
    origin_transform = wp.transform(wp.vec3(world_origin), wp.quat_identity())
    body_q_ref = (
        wp.array([origin_transform], dtype=wp.transform, device=device)
        if moving_body
        else wp.empty(0, dtype=wp.transform, device=device)
    )
    body_q = (
        wp.array(
            [wp.transform(wp.vec3(world_origin, world_origin, world_origin + body_displacement_z), wp.quat_identity())],
            dtype=wp.transform,
            device=device,
        )
        if moving_body
        else wp.empty(0, dtype=wp.transform, device=device)
    )
    wp.launch(
        apply_rigid_soft_truncation,
        dim=1,
        inputs=[
            wp.array([1], dtype=wp.int32, device=device),
            wp.array([[0, -1, -1]], dtype=wp.vec3i, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=device),
            wp.array([stored_normal], dtype=wp.vec3, device=device),
            wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3, device=device),
            wp.array([[0, 1, 2]], dtype=wp.vec3i, device=device),
            wp.array([0 if moving_body else -1], dtype=wp.int32, device=device),
            wp.array(
                [wp.transform_identity() if moving_body else origin_transform],
                dtype=wp.transform,
                device=device,
            ),
            wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3, device=device),
            wp.array([rigid_mesh.id], dtype=wp.handle, device=device),
            wp.array(
                [[world_origin, world_origin, world_origin + particle_z]],
                dtype=wp.vec3,
                device=device,
            ),
            wp.array([[0.0, 0.0, displacement_z]], dtype=wp.vec3, device=device),
            body_q_ref,
            body_q,
            wp.zeros(1, dtype=wp.vec3, device=device) if moving_body else wp.empty(0, dtype=wp.vec3, device=device),
            0.85,
            False,
        ],
        outputs=[truncation_ts, body_truncation_ts],
        device=device,
    )
    body_t = float(body_truncation_ts.numpy()[0]) if moving_body else 1.0
    return float(truncation_ts.numpy()[0]), body_t


def test_bvh_dat_uses_geometric_separator_for_back_facing_ee(test, device):
    """A separated back-facing EE row uses its valid geometric separator.

    DAT requires assigned primitive sides, not agreement with the rigid surface
    normal used by the force law. Motion away from the geometric plane remains
    unconstrained even when that plane's normal is back-facing.
    """
    from newton._src.solvers.vbd.rigid_vbd_kernels import apply_rigid_soft_truncation  # noqa: PLC0415

    pair_delta = np.array([0.001338402, 0.014236988, -0.002109018], dtype=np.float32)
    force_normal = np.array([-0.876487, 0.001508, -0.481423], dtype=np.float32)
    force_normal /= np.linalg.norm(force_normal)
    dat_normal = pair_delta / np.linalg.norm(pair_delta)
    rigid_points = wp.array([[0.0, 0.0, 0.0], [0.0, 0.002, 0.0], [0.001, 0.0, 0.0]], dtype=wp.vec3, device=device)
    rigid_mesh = wp.Mesh(
        points=rigid_points,
        indices=wp.array([0, 1, 2], dtype=wp.int32, device=device),
    )

    test.assertLess(float(np.dot(pair_delta, force_normal)), 0.0)

    def apply_with_displacement(displacement):
        truncation_ts = wp.ones(2, dtype=float, device=device)
        wp.launch(
            apply_rigid_soft_truncation,
            dim=1,
            inputs=[
                wp.array([1], dtype=wp.int32, device=device),
                wp.array([[0, 1, -1]], dtype=wp.vec3i, device=device),
                wp.array([0], dtype=wp.int32, device=device),
                wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3, device=device),
                wp.array([force_normal], dtype=wp.vec3, device=device),
                wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3, device=device),
                wp.array([[0, 1, -1]], dtype=wp.vec3i, device=device),
                wp.array([-1], dtype=wp.int32, device=device),
                wp.array([wp.transform_identity()], dtype=wp.transform, device=device),
                wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3, device=device),
                wp.array([rigid_mesh.id], dtype=wp.handle, device=device),
                wp.array([pair_delta, pair_delta + np.array([0.0, 0.002, 0.0])], dtype=wp.vec3, device=device),
                wp.array([displacement, displacement], dtype=wp.vec3, device=device),
                wp.empty(0, dtype=wp.transform, device=device),
                wp.empty(0, dtype=wp.transform, device=device),
                wp.empty(0, dtype=wp.vec3, device=device),
                0.85,
                False,
            ],
            outputs=[truncation_ts, wp.empty(0, dtype=float, device=device)],
            device=device,
        )
        return truncation_ts.numpy()

    away_displacement = 1.0e-3 * dat_normal
    test.assertLess(float(np.dot(force_normal, away_displacement)), 0.0)
    test.assertTrue(
        np.array_equal(apply_with_displacement(away_displacement), np.ones(2, dtype=np.float32)),
        "motion away from the certified geometric separator must remain unconstrained",
    )
    toward_displacement = -2.0 * pair_delta
    test.assertTrue(
        np.all(apply_with_displacement(toward_displacement) < 1.0),
        "motion crossing the back-facing geometric separator must be truncated",
    )


def test_bvh_dat_small_and_zero_gap(test, device):
    """Truncate a nanometer gap and report an uncertifiable zero-gap pair explicitly."""
    truncation_t, _ = _run_vt_dat_row(device, 1.0e-7, [0.0, 0.0, 1.0], -1.0e-4)
    test.assertLess(truncation_t, 1.0)
    from newton.tests.unittest_utils import StdOutCapture  # noqa: PLC0415

    capture = StdOutCapture()
    capture.begin()
    try:
        truncation_t, body_t = _run_vt_dat_row(device, 0.0, [1.0, 0.0, 0.0], -1.0e-4, moving_body=True)
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    # Native printf capture is unavailable on Windows; still verify truncation.
    if sys.platform != "win32":
        test.assertIn("Warning: Rigid-soft DAT found no separating normal for BVH row 0", output)
    test.assertEqual(truncation_t, 0.0)
    test.assertEqual(body_t, 0.0)


def test_dat_production_paths_and_replay(test, device):
    """Both production DAT paths constrain mesh geometry during direct execution and replay."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body(mass=1.0)
    builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.1, 0.1, 0.05))
    builder.add_particle(pos=wp.vec3(0.0, 0.0, 0.055), vel=wp.vec3(0.0), mass=1.0, radius=0.0)
    builder.color()
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        enable_rigid_soft_full_surface_contact=True,
        soft_contact_gap=0.02,
        soft_contact_max=512,
    )
    solver = newton.solvers.SolverVBD(
        model, collision_pipeline=pipeline, rigid_soft_enable_dat=True, rigid_soft_dat_use_interval_arithmetic=True
    )
    contacts = solver.contacts
    reference = model.state()
    pipeline.collide(reference, contacts)
    solver._reset_dat_references(reference, reset_rigid_soft=True, reset_particles=True)
    count = int(contacts.soft_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    # The point lies on the shared diagonal of the box's top triangles. Force
    # ownership rejects one duplicate, but DAT must still constrain that pair.
    # Invalidate the other rows to isolate the force-ineligible primitive.
    from newton.tests.utils.soft_contacts import evaluate_soft_contact_force_mask  # noqa: PLC0415

    force_enabled_np = evaluate_soft_contact_force_mask(model, reference, contacts).numpy()[:count]
    test.assertTrue(np.any(~force_enabled_np))
    soft_contact_indices_np = contacts.soft_contact_indices.numpy().copy()
    soft_contact_indices_np[np.flatnonzero(force_enabled_np)] = -1
    contacts.soft_contact_indices.assign(soft_contact_indices_np)
    proposed = model.state()
    q = reference.particle_q.numpy().copy()
    q[:, 2] -= 0.008
    pose = reference.body_q.numpy().copy()
    pose[:, 2] += 0.008
    proposed.particle_q.assign(q)
    proposed.body_q.assign(pose)
    for phase in (solver._rigid_penetration_free_truncation, solver._penetration_free_truncation):
        # All input assignments for captured launches must use device arrays.
        proposed_particle_q = wp.array(q, dtype=wp.vec3, device=device)
        proposed_body_q = wp.array(pose, dtype=wp.transform, device=device)
        displacement = wp.array(q - reference.particle_q.numpy(), dtype=wp.vec3, device=device)

        def replay(
            phase=phase,
            proposed_particle_q=proposed_particle_q,
            proposed_body_q=proposed_body_q,
            displacement=displacement,
        ):
            wp.copy(proposed.particle_q, proposed_particle_q)
            wp.copy(proposed.body_q, proposed_body_q)
            wp.copy(solver.particle_displacements, displacement)
            phase(proposed, contacts)

        replay()
        graph = None
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                replay()
            graph = capture.graph
        if graph is not None:
            wp.capture_launch(graph)
        else:
            replay()
        test.assertLess(float(solver.truncation_ts.numpy()[0]), 1.0)
        test.assertLess(float(solver.body_truncation_ts.numpy()[0]), 1.0)
        test.assertGreater(float(proposed.particle_q.numpy()[0, 2] - proposed.body_q.numpy()[0, 2]), 0.05)


class TestVBDRigidDAT(unittest.TestCase):
    pass


add_function_test(
    TestVBDRigidDAT,
    "test_planar_truncation_uses_endpoint_signs",
    test_planar_truncation_uses_endpoint_signs,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_soft_dat_scale_aware_epsilon_prevents_fp32_gap_collapse",
    test_rigid_soft_dat_scale_aware_epsilon_prevents_fp32_gap_collapse,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_soft_self_dat_uses_epsilon_separation",
    test_soft_self_dat_uses_epsilon_separation,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_soft_self_dat_truncates_complete_primitive_pairs",
    test_soft_self_dat_truncates_complete_primitive_pairs,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_ordered_self_contact_assembly",
    test_ordered_self_contact_assembly,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_soft_self_dat_touching_pair_separates",
    test_soft_self_dat_touching_pair_separates,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_trajectory_truncation",
    test_rigid_dat_trajectory_truncation,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_interval_flag_catches_returning_sdf_arc",
    test_rigid_dat_interval_flag_catches_returning_sdf_arc,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_interval_catches_quarter_circle_tangent_peak",
    test_rigid_dat_interval_catches_quarter_circle_tangent_peak,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_sphere_drop_penetration_free",
    test_rigid_dat_sphere_drop_penetration_free,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_requires_owned_pipeline",
    test_rigid_dat_requires_owned_pipeline,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_requires_positive_rigid_soft_query_radius",
    test_rigid_dat_requires_positive_rigid_soft_query_radius,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_motion_bound_uses_minimum_query_radius",
    test_rigid_dat_motion_bound_uses_minimum_query_radius,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_validates_conservative_bound_relaxation",
    test_rigid_dat_validates_conservative_bound_relaxation,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_rejects_missing_body_pose",
    test_rigid_dat_rejects_missing_body_pose,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_soft_dat_initializes_for_rigid_only_model",
    test_rigid_soft_dat_initializes_for_rigid_only_model,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_collision_frequency_budget",
    test_rigid_dat_collision_frequency_budget,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_phase_applies_joint_dat_truncation",
    test_rigid_phase_applies_joint_dat_truncation,
    devices=devices,
)
add_function_test(
    TestVBDRigidDAT,
    "test_rigid_dat_graph_capture_replays_match_eager",
    test_rigid_dat_graph_capture_replays_match_eager,
    devices=cuda_devices,
)


for _test in (
    test_bvh_dat_exact_rigid_triangle_truncates_rotation,
    test_bvh_dat_uses_geometric_separator_for_back_facing_ee,
    test_bvh_dat_small_and_zero_gap,
    test_dat_production_paths_and_replay,
):
    add_function_test(
        TestVBDRigidDAT,
        _test.__name__,
        _test,
        devices=devices,
        check_output=_test is not test_bvh_dat_small_and_zero_gap,
    )


class TestVBDRigidContactHistoryProvenance(unittest.TestCase):
    pass


add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_restore_checks_provenance",
    _rigid_contact_history_restore_checks_provenance,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_carries_matched_contacts",
    _rigid_contact_history_carries_matched_contacts,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_interleaved_buffers_start_cold",
    _rigid_contact_history_interleaved_buffers_start_cold,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_two_passes_start_cold",
    _rigid_contact_history_two_passes_start_cold,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_same_contacts_restore_own_state",
    _rigid_contact_history_same_contacts_restore_own_state,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_owned_pre_post_init",
    _rigid_contact_history_owned_pre_post_init,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_owned_detect_every_n_steps",
    _rigid_contact_history_owned_detect_every_n_steps,
    devices=devices,
)
add_function_test(
    TestVBDRigidContactHistoryProvenance,
    "test_provenance_graph_replay",
    _rigid_contact_history_provenance_graph_replay,
    devices=cuda_devices,
)


# ---------------------------------------------------------------------------
# Kinematic particle targets (ParticleFlags.KINEMATIC + Control.particle_target_q)
# ---------------------------------------------------------------------------


@wp.kernel
def _kinematic_target_offset_kernel(
    indices: wp.array[wp.int32],
    q0: wp.array[wp.vec3],
    offset: wp.vec3,
    target_q: wp.array[wp.vec3],
):
    tid = wp.tid()
    i = indices[tid]
    target_q[i] = q0[i] + offset


@wp.kernel
def _kinematic_target_device_time_kernel(
    indices: wp.array[wp.int32],
    q0: wp.array[wp.vec3],
    t: wp.array[float],
    velocity: wp.vec3,
    target_q: wp.array[wp.vec3],
):
    tid = wp.tid()
    i = indices[tid]
    target_q[i] = q0[i] + velocity * t[0]


@wp.kernel
def _kinematic_advance_time_kernel(t: wp.array[float], dt: float):
    t[0] = t[0] + dt


@wp.kernel
def _kinematic_clear_flag_kernel(indices: wp.array[wp.int32], flags: wp.array[wp.int32]):
    i = indices[wp.tid()]
    flags[i] = flags[i] & ~wp.int32(newton.ParticleFlags.KINEMATIC)


def _kinematic_cloth_model(device, kinematic, dim=2, gravity=(0.0, 0.0, -10.0), z=1.0):
    cloth = newton.ModelBuilder(gravity=gravity)
    cloth.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, z),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=dim,
        dim_y=dim,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.1,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-3,
        particle_radius=0.01,
    )
    for i in kinematic:
        cloth.particle_flags[i] |= int(newton.ParticleFlags.KINEMATIC)
    cloth.color()
    return cloth.finalize(device=device)


def _run_kinematic_steps(model, solver, steps, dt, indices, offset_per_step, control=None):
    """Step with a kernel-written target; return (q_in, target, state_out) of the last step."""
    state_0, state_1 = model.state(), model.state()
    control = model.control() if control is None else control
    q_rest = wp.clone(model.particle_q)
    idx = wp.array(indices, dtype=wp.int32, device=model.device)
    q_in = None
    for k in range(steps):
        offset = wp.vec3(offset_per_step) * float(k + 1)
        wp.launch(
            _kinematic_target_offset_kernel,
            dim=len(indices),
            inputs=[idx, q_rest, offset],
            outputs=[control.particle_target_q],
            device=model.device,
        )
        if k == steps - 1:
            q_in = state_0.particle_q.numpy().copy()
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    return q_in, control.particle_target_q.numpy().copy(), state_0


def test_kinematic_particle_friction_drag(test, device):
    """A sheet resting on a sideways-moving KINEMATIC sheet is dragged by self-contact friction."""
    settle_steps, move_steps, dt, step_dx = 100, 100, 2.0e-3, 2.0e-4
    plate_count = 16

    def run(mu):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
        for z in (0.0, 0.02):
            builder.add_cloth_grid(
                pos=wp.vec3(0.0, 0.0, z),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=3,
                dim_y=3,
                cell_x=0.1,
                cell_y=0.1,
                mass=0.05,
                tri_ke=1.0e3,
                tri_ka=1.0e3,
                tri_kd=1.0e-3,
                particle_radius=0.005,
            )
        for i in range(plate_count):
            builder.particle_flags[i] |= int(newton.ParticleFlags.KINEMATIC)
        builder.color()
        model = builder.finalize(device=device)
        model.soft_contact_ke = 1.0e4
        model.soft_contact_kd = 0.0
        model.soft_contact_mu = mu
        solver = newton.solvers.SolverVBD(
            model,
            iterations=10,
            particle_enable_self_contact=True,
            particle_self_contact_margin=0.02,
            particle_self_contact_gap=0.01,
        )
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        q_rest = wp.clone(model.particle_q)
        idx = wp.array(list(range(plate_count)), dtype=wp.int32, device=device)
        q_settled = None
        for k in range(settle_steps + move_steps):
            offset = wp.vec3(step_dx * max(0, k + 1 - settle_steps), 0.0, 0.0)
            wp.launch(
                _kinematic_target_offset_kernel,
                dim=plate_count,
                inputs=[idx, q_rest, offset],
                outputs=[control.particle_target_q],
                device=device,
            )
            state_0.clear_forces()
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0
            if k == settle_steps - 1:
                q_settled = state_0.particle_q.numpy().copy()
        q = state_0.particle_q.numpy()
        plate_dx = q[:plate_count, 0].mean() - q_settled[:plate_count, 0].mean()
        sheet_dx = q[plate_count:, 0].mean() - q_settled[plate_count:, 0].mean()
        return plate_dx, sheet_dx, q[plate_count:, 2].min()

    plate_dx, sheet_dx_friction, sheet_z = run(mu=1.0)
    _, sheet_dx_frictionless, _ = run(mu=0.0)
    test.assertAlmostEqual(plate_dx, step_dx * move_steps, delta=1.0e-6)
    test.assertGreater(sheet_z, 0.0)
    test.assertGreater(sheet_dx_friction, 0.9 * plate_dx)
    test.assertLess(abs(sheet_dx_frictionless), 0.01 * plate_dx)


def test_kinematic_particle_release(test, device):
    """Clearing KINEMATIC on the device (no notify) releases the particle with its driven velocity."""
    dt = 1.0e-3
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    builder.add_particle(
        pos=(0.0, 0.0, 1.0),
        vel=(0.0, 0.0, 0.0),
        mass=1.0,
        flags=int(newton.ParticleFlags.ACTIVE | newton.ParticleFlags.KINEMATIC),
    )
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    control = model.control()
    _, _, state_0 = _run_kinematic_steps(model, solver, 5, dt, [0], (0.002, 0.0, 0.0), control=control)
    v_kin = state_0.particle_qd.numpy()[0].copy()
    np.testing.assert_allclose(v_kin, (2.0, 0.0, 0.0), rtol=1.0e-4)

    wp.launch(
        _kinematic_clear_flag_kernel,
        dim=1,
        inputs=[wp.array([0], dtype=wp.int32, device=device), model.particle_flags],
        device=device,
    )
    state_1 = model.state()
    solver.step(state_0, state_1, control, None, dt)
    np.testing.assert_allclose(
        state_1.particle_qd.numpy()[0], v_kin + np.array((0.0, 0.0, -10.0 * dt)), rtol=1.0e-4, atol=1.0e-4
    )


def test_kinematic_particle_dat_large_jump(test, device):
    """DAT truncation does not shorten a large kinematic jump."""
    dt = 1.0e-3
    model = _kinematic_cloth_model(device, kinematic=[0], dim=3)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=5,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.01,
        particle_self_contact_gap=0.005,
    )
    _, target, state = _run_kinematic_steps(model, solver, 1, dt, [0], (0.3, 0.2, -0.4))
    np.testing.assert_array_equal(state.particle_q.numpy()[0], target[0])


def test_kinematic_particle_zero_iterations(test, device):
    """With iterations=0 the output state still receives the kinematic target."""
    dt = 1.0e-3
    model = _kinematic_cloth_model(device, kinematic=[0])
    solver = newton.solvers.SolverVBD(model, iterations=0)
    q_in, target, state = _run_kinematic_steps(model, solver, 1, dt, [0], (0.01, 0.0, 0.0))
    np.testing.assert_array_equal(state.particle_q.numpy()[0], target[0])
    np.testing.assert_allclose(state.particle_qd.numpy()[0], (target[0] - q_in[0]) / dt, rtol=1.0e-5)


def test_kinematic_particle_graph_capture(test, device):
    """A captured substep loop with a device-time target matches the per-step contract."""
    dt = 1.0e-3
    substeps = 4
    model = _kinematic_cloth_model(device, kinematic=[0])
    solver = newton.solvers.SolverVBD(model, iterations=3)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    q_rest = wp.clone(model.particle_q)
    idx = wp.array([0], dtype=wp.int32, device=device)
    t = wp.zeros(1, dtype=float, device=device)
    velocity = wp.vec3(0.5, 0.0, 0.0)

    def simulate():
        nonlocal state_0, state_1
        for _ in range(substeps):
            wp.launch(_kinematic_advance_time_kernel, dim=1, inputs=[t, dt], device=device)
            wp.launch(
                _kinematic_target_device_time_kernel,
                dim=1,
                inputs=[idx, q_rest, t, velocity],
                outputs=[control.particle_target_q],
                device=device,
            )
            state_0.clear_forces()
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0

    with wp.ScopedCapture(device) as capture:
        simulate()
    for _ in range(3):
        wp.capture_launch(capture.graph)
    target = control.particle_target_q.numpy()[0]
    np.testing.assert_allclose(target - q_rest.numpy()[0], (0.5 * dt * substeps * 3, 0.0, 0.0), rtol=1.0e-4)
    np.testing.assert_array_equal(state_0.particle_q.numpy()[0], target)
    np.testing.assert_allclose(state_0.particle_qd.numpy()[0], (0.5, 0.0, 0.0), rtol=1.0e-3)


class TestVBDKinematicParticles(unittest.TestCase):
    pass


_kinematic_devices = cuda_devices if cuda_devices else devices[:1]
for _name, _func, _devices in (
    ("test_kinematic_particle_friction_drag", test_kinematic_particle_friction_drag, _kinematic_devices),
    ("test_kinematic_particle_release", test_kinematic_particle_release, _kinematic_devices),
    ("test_kinematic_particle_dat_large_jump", test_kinematic_particle_dat_large_jump, _kinematic_devices),
    ("test_kinematic_particle_zero_iterations", test_kinematic_particle_zero_iterations, _kinematic_devices),
    ("test_kinematic_particle_graph_capture", test_kinematic_particle_graph_capture, cuda_devices),
):
    add_function_test(TestVBDKinematicParticles, _name, _func, devices=_devices)


def _vbd_world_residual(
    model, iterations: int, use_contacts: bool, nan_particle: bool = False, with_history: bool = False
):
    """Step ``model`` a few times and return the final per-world VBD residual.

    With ``with_history``, also request the per-iteration history and return
    ``(residual, history)``.
    """
    solver = newton.solvers.SolverVBD(model, iterations=iterations)
    kinds = {solver.ObservableKind.SOLVER_RESIDUAL}
    if with_history:
        kinds.add(solver.ObservableKind.SOLVER_RESIDUAL_HISTORY)
    observables = solver.observables(kinds)
    pipeline = newton.CollisionPipeline(model) if use_contacts else None
    contacts = pipeline.contacts() if use_contacts else None
    state_0, state_1 = model.state(), model.state()
    if nan_particle:
        particle_q = state_0.particle_q.numpy()
        particle_q[-1] = np.nan
        state_0.particle_q.assign(particle_q)
    control = model.control()
    for _ in range(5):
        if use_contacts:
            pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0, observables=observables)
        state_0, state_1 = state_1, state_0
    if with_history:
        return observables.solver_residual.numpy(), observables.solver_residual_history.numpy()
    return observables.solver_residual.numpy()


def test_solver_residual_decreases_with_iterations(test, device):
    """Report per-world stationarity residuals that shrink with more VBD iterations.

    A cloth built without worlds is global and reports in the final entry, and a
    NaN particle reports infinity instead of being dropped by the maximum. The
    per-iteration history ends with the reported residual and rejects a changed
    iteration count. A two-world rigid stack on a shared static ground reports in
    its local entries.
    """
    with wp.ScopedDevice(device):
        cloth_builder = newton.ModelBuilder()
        cloth_builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=6,
            dim_y=6,
            cell_x=0.05,
            cell_y=0.05,
            mass=0.01,
            fix_left=True,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
        )
        cloth_builder.color()
        cloth = cloth_builder.finalize(device=device)

        stack_source = newton.ModelBuilder()
        for i in range(2):
            body = stack_source.add_body(xform=wp.transform((0.0, 0.0, 0.1 + 0.21 * i), wp.quat_identity()))
            stack_source.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        stack_builder = newton.ModelBuilder()
        stack_builder.add_ground_plane()
        stack_builder.replicate(stack_source, copy_count=2)
        stack_builder.color()
        stack = stack_builder.finalize(device=device)

    few = _vbd_world_residual(cloth, 2, use_contacts=False)
    many, history = _vbd_world_residual(cloth, 10, use_contacts=False, with_history=True)
    test.assertEqual(few.shape, (cloth.world_count + 1,))
    test.assertEqual(few[0], 0.0)
    test.assertGreater(few[-1], 0.0)
    test.assertLess(many[-1], 0.1 * few[-1])
    test.assertEqual(history.shape, (10, cloth.world_count + 1))
    np.testing.assert_array_equal(history[-1], many)
    test.assertGreater(history[0, -1], history[-1, -1])
    test.assertEqual(_vbd_world_residual(cloth, 2, use_contacts=False, nan_particle=True)[-1], np.inf)

    solver = newton.solvers.SolverVBD(cloth, iterations=2)
    observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL_HISTORY})
    solver.iterations = 3
    state = cloth.state()
    with test.assertRaisesRegex(ValueError, "solver_residual_history has 2 rows"):
        solver.step(state, cloth.state(), cloth.control(), None, 1.0 / 240.0, observables=observables)

    few = _vbd_world_residual(stack, 2, use_contacts=True)
    many = _vbd_world_residual(stack, 10, use_contacts=True)
    test.assertEqual(few.shape, (3,))
    test.assertEqual(few[-1], 0.0)
    test.assertTrue(np.all(few[:2] > 0.0))
    test.assertLess(many[:2].max(), 0.1 * few[:2].min())

    # Reusing a color launch must never pin every sweep to the first residual buffer.
    last, history = _vbd_world_residual(stack, 10, use_contacts=True, with_history=True)
    np.testing.assert_array_equal(last, history[-1])
    test.assertTrue(np.all(history[0, :2] > history[-1, :2]))
    np.testing.assert_allclose(last, many, rtol=1.0e-4, atol=1.0e-8)


class TestVBDSolverResidual(unittest.TestCase):
    pass


add_function_test(
    TestVBDSolverResidual,
    "test_solver_residual_decreases_with_iterations",
    test_solver_residual_decreases_with_iterations,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
