# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
KAMINO: Dynamics: Wrenches
"""

from __future__ import annotations

import warp as wp

from ..core.data import DataKamino
from ..core.joints import DofActuationPath, clamp_joint_effort_wp
from ..core.model import ModelKamino
from ..core.types import mat63f, vec6f
from ..geometry.contacts import ContactsKamino
from ..kinematics.jacobians import DenseSystemJacobians, SparseSystemJacobians
from ..kinematics.limits import LimitsKamino

###
# Module interface
###

__all__ = [
    "compute_constraint_body_wrenches",
    "compute_joint_dof_body_wrenches",
    "compute_joint_parent_wrenches",
]


###
# Module configs
###

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


###
# Kernels
###


@wp.kernel
def _compute_joint_parent_wrenches(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_group_offset: wp.array[wp.int32],
    model_time_inv_dt: wp.array[wp.float32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    model_joints_bid_F: wp.array[wp.int32],
    model_joints_group_offset: wp.array[wp.int32],
    model_joints_group_offset_total: wp.array[wp.int32],
    model_joints_num_dynamic_cts: wp.array[wp.int32],
    model_joints_num_kinematic_cts: wp.array[wp.int32],
    model_joints_num_friction_cts: wp.array[wp.int32],
    model_joints_dof_act_paths: wp.array[wp.int32],
    model_joints_tau_j_max: wp.array[wp.float32],
    jacobian_joint_nzb_offsets: wp.array[wp.int32],
    jacobian_data_storage: wp.array2d[wp.float32],
    lambdas_offsets: wp.array[wp.int32],
    group_data: wp.array[wp.float32],
    group: wp.int32,
    # Outputs:
    body_parent_f: wp.array[wp.spatial_vectorf],
):
    """
    Accumulates the follower-body wrench of one group of joint rows into the parent wrenches.

    ``group`` selects the rows: 0-3 are the dynamic, kinematic, friction, and effort constraints,
    whose impulses are read from ``group_data`` at ``lambdas_offsets``; -1 is the explicit actuation,
    whose generalized forces are read from ``group_data`` directly (``lambdas_offsets`` is null).
    The ``*_group_offset*`` arrays are the offsets of the selected group. A null
    ``jacobian_joint_nzb_offsets`` selects dense Jacobian storage.
    """
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the world index and the follower body index of the joint
    wid = model_joints_wid[jid]
    bid_F_j = model_joints_bid_F[jid]

    # Retrieve the element index offset of the bodies of the world
    bio = model_info_bodies_offset[wid]

    # Retrieve the size and index offset of the joint rows, and their first row within the world
    start_j = model_joints_group_offset[jid]
    num_j = model_joints_group_offset[jid + 1] - start_j
    row_j = model_joints_group_offset_total[jid] - model_info_group_offset[wid]

    # Dense: index the follower columns of the first joint row in the matrix of the world
    stride = 6 * (model_info_bodies_offset[wid + 1] - bio)
    mio_j = stride * row_j + 6 * (bid_F_j - bio)
    storage = wid

    # Sparse: index the first follower block of the group. Per-joint blocks are stored by group as
    # dynamic, kinematic, friction, effort, each with its follower blocks before its base blocks.
    if jacobian_joint_nzb_offsets:
        num_preceding = int(0)
        if group > 0:
            num_preceding += model_joints_num_dynamic_cts[jid]
        if group > 1:
            num_preceding += model_joints_num_kinematic_cts[jid]
        if group > 2:
            num_preceding += model_joints_num_friction_cts[jid]
        num_adjacent_bodies = 1 + int(model_joints_bid_B[jid] >= 0)
        mio_j = 6 * (jacobian_joint_nzb_offsets[jid] + num_preceding * num_adjacent_bodies)
        stride = 6
        storage = 0

    # Constraint impulses are scaled by the inverse time-step to forces
    vio_j = start_j
    scale = wp.float32(1.0)
    if lambdas_offsets:
        vio_j = lambdas_offsets[wid] + row_j
        scale = model_time_inv_dt[wid]

    # Compute and store the joint wrench for the follower body
    w_F_j = wp.spatial_vectorf(0.0)
    for j in range(num_j):
        value_j = scale * group_data[vio_j + j]
        if group < 0:
            if model_joints_dof_act_paths[start_j + j] != DofActuationPath.BODY_WRENCHES:
                continue
            value_j = clamp_joint_effort_wp(value_j, model_joints_tau_j_max[start_j + j])
        for i in range(6):
            w_F_j[i] += jacobian_data_storage[storage, mio_j + stride * j + i] * value_j
    wp.atomic_add(body_parent_f, bid_F_j, w_F_j)


@wp.kernel
def _compute_limit_parent_wrenches(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    data_info_limit_cts_group_offset: wp.array[wp.int32],
    limits_model_num: wp.array[wp.int32],
    limits_wid: wp.array[wp.int32],
    limits_lid: wp.array[wp.int32],
    limits_bids: wp.array[wp.vec2i],
    limits_reaction: wp.array[wp.float32],
    jacobian_cts_limit_nzb_offsets: wp.array[wp.int32],
    jacobian_cts_data_storage: wp.array2d[wp.float32],
    # Outputs:
    body_parent_f: wp.array[wp.spatial_vectorf],
):
    """
    Accumulates the follower-body wrenches of the active joint limits into the parent wrenches.

    A null ``jacobian_cts_limit_nzb_offsets`` selects dense Jacobian storage.
    """
    # Retrieve the thread index
    tid = wp.tid()

    # Skip if tid is greater than the number of active limits in the model
    if tid >= limits_model_num[0]:
        return

    # Retrieve the world index and the follower body index of the limit
    wid = limits_wid[tid]
    bid_F = limits_bids[tid][1]

    # Retrieve the element index offset of the bodies of the world
    bio = model_info_bodies_offset[wid]

    # Dense: index the follower columns of the limit row in the matrix of the world
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)
    mio_l = nbd * (data_info_limit_cts_group_offset[wid] + limits_lid[tid]) + 6 * (bid_F - bio)
    storage = wid

    # Sparse: the follower block of the limit is stored first
    if jacobian_cts_limit_nzb_offsets:
        mio_l = 6 * jacobian_cts_limit_nzb_offsets[tid]
        storage = 0

    # Compute and store the limit wrench for the follower body
    w_l_F = wp.spatial_vectorf(0.0)
    for i in range(6):
        w_l_F[i] = jacobian_cts_data_storage[storage, mio_l + i] * limits_reaction[tid]
    wp.atomic_add(body_parent_f, bid_F, w_l_F)


@wp.kernel
def _compute_joint_dof_body_wrenches_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_joint_dofs_offset: wp.array[wp.int32],
    model_joints_dofs_offset: wp.array[wp.int32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    model_joints_bid_F: wp.array[wp.int32],
    model_joints_tau_j_max: wp.array[wp.float32],
    model_joints_dof_act_paths: wp.array[wp.int32],
    data_joints_tau_j: wp.array[wp.float32],
    jacobian_dofs_data_storage: wp.array2d[wp.float32],
    # Outputs:
    data_bodies_w_a: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the world index of the joint
    wid = model_joints_wid[jid]
    jacobian_dofs_data = jacobian_dofs_data_storage[wid]

    # Retrieve the body indices of the joint
    # NOTE: these indices are w.r.t the model
    bid_F_j = model_joints_bid_F[jid]
    bid_B_j = model_joints_bid_B[jid]

    # Retrieve the size and index offset of the joint DoFs
    dio_j = model_joints_dofs_offset[jid]
    d_j = model_joints_dofs_offset[jid + 1] - dio_j

    # Retrieve the element index offset of the bodies of the world
    bio = model_info_bodies_offset[wid]

    # Compute the number of body DoFs in the world
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)

    # Compute the DoF block index offsets of the world's actuation
    # Jacobian matrix and generalized joint actuation force vector
    dio_j_world = dio_j - model_info_joint_dofs_offset[wid]
    mio = nbd * dio_j_world
    vio = dio_j

    # Compute and store the joint actuation wrench for the Follower body
    w_j_F = wp.spatial_vectorf(0.0)
    dio_F = 6 * (bid_F_j - bio)
    for j in range(d_j):
        vio_j = vio + j
        if model_joints_dof_act_paths[vio_j] != DofActuationPath.BODY_WRENCHES:
            continue
        mio_j = mio + nbd * j + dio_F
        tau_j = clamp_joint_effort_wp(data_joints_tau_j[vio_j], model_joints_tau_j_max[vio_j])
        for i in range(6):
            w_j_F[i] += jacobian_dofs_data[mio_j + i] * tau_j
    wp.atomic_add(data_bodies_w_a, bid_F_j, w_j_F)

    # Compute and store the joint actuation wrench for the Base body if bid_B >= 0
    if bid_B_j >= 0:
        w_j_B = wp.spatial_vectorf(0.0)
        dio_B = 6 * (bid_B_j - bio)
        for j in range(d_j):
            vio_j = vio + j
            if model_joints_dof_act_paths[vio_j] != DofActuationPath.BODY_WRENCHES:
                continue
            mio_j = mio + nbd * j + dio_B
            tau_j = clamp_joint_effort_wp(data_joints_tau_j[vio_j], model_joints_tau_j_max[vio_j])
            for i in range(6):
                w_j_B[i] += jacobian_dofs_data[mio_j + i] * tau_j
        wp.atomic_add(data_bodies_w_a, bid_B_j, w_j_B)


@wp.kernel
def _compute_joint_dof_body_wrenches_sparse(
    # Inputs:
    model_joints_num_dofs: wp.array[wp.int32],
    model_joints_dofs_offset: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    model_joints_bid_F: wp.array[wp.int32],
    model_joints_tau_j_max: wp.array[wp.float32],
    model_joints_dof_act_paths: wp.array[wp.int32],
    data_joints_tau_j: wp.array[wp.float32],
    jac_joint_nzb_offsets: wp.array[wp.int32],
    jac_nzb_values: wp.array[vec6f],
    # Outputs:
    data_bodies_w_a: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the body indices of the joint
    # NOTE: these indices are w.r.t the model
    bid_F_j = model_joints_bid_F[jid]
    bid_B_j = model_joints_bid_B[jid]

    # Retrieve the size and index offset of the joint DoFs
    d_j = model_joints_num_dofs[jid]
    dio_j = model_joints_dofs_offset[jid]

    # Retrieve the starting index for the non-zero blocks for the current joint
    jac_j_nzb_start = jac_joint_nzb_offsets[jid]

    # Compute and store the joint actuation wrench for the Follower body
    w_j_F = wp.spatial_vectorf(0.0)
    for j in range(d_j):
        vio_j = dio_j + j
        if model_joints_dof_act_paths[vio_j] != DofActuationPath.BODY_WRENCHES:
            continue
        jac_block = jac_nzb_values[jac_j_nzb_start + j]
        tau_j = clamp_joint_effort_wp(data_joints_tau_j[vio_j], model_joints_tau_j_max[vio_j])
        w_j_F += jac_block * tau_j
    wp.atomic_add(data_bodies_w_a, bid_F_j, w_j_F)

    # Compute and store the joint actuation wrench for the Base body if bid_B >= 0
    if bid_B_j >= 0:
        w_j_B = wp.spatial_vectorf(0.0)
        for j in range(d_j):
            vio_j = dio_j + j
            if model_joints_dof_act_paths[vio_j] != DofActuationPath.BODY_WRENCHES:
                continue
            jac_block = jac_nzb_values[jac_j_nzb_start + d_j + j]
            tau_j = clamp_joint_effort_wp(data_joints_tau_j[vio_j], model_joints_tau_j_max[vio_j])
            w_j_B += jac_block * tau_j
        wp.atomic_add(data_bodies_w_a, bid_B_j, w_j_B)


@wp.kernel
def _compute_joint_cts_body_wrenches_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_joint_dynamic_cts_offset: wp.array[wp.int32],
    model_info_joint_kinematic_cts_offset: wp.array[wp.int32],
    model_info_joint_dynamic_cts_group_offset: wp.array[wp.int32],
    model_info_joint_kinematic_cts_group_offset: wp.array[wp.int32],
    model_time_inv_dt: wp.array[wp.float32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_dynamic_cts_offset: wp.array[wp.int32],
    model_joints_kinematic_cts_offset: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    model_joints_bid_F: wp.array[wp.int32],
    jacobian_cts_data_storage: wp.array2d[wp.float32],
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    # Outputs:
    data_bodies_w_j: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the world index of the joint
    wid = model_joints_wid[jid]
    jacobian_cts_data = jacobian_cts_data_storage[wid]

    # Retrieve the body indices of the joint
    # NOTE: these indices are w.r.t the model
    bid_F_j = model_joints_bid_F[jid]
    bid_B_j = model_joints_bid_B[jid]

    # Retrieve the size and index offset of the joint constraint
    dyn_cts_start_j = model_joints_dynamic_cts_offset[jid]
    num_dyn_cts_j = model_joints_dynamic_cts_offset[jid + 1] - dyn_cts_start_j
    kin_cts_start_j = model_joints_kinematic_cts_offset[jid]
    num_kin_cts_j = model_joints_kinematic_cts_offset[jid + 1] - kin_cts_start_j

    # Retrieve the element index offset of the bodies of the world
    bio = model_info_bodies_offset[wid]

    # Compute the number of body DoFs in the world
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)

    # Retrieve the index offsets of the active bilateral joint constraints of the world
    world_jdcgo = model_info_joint_dynamic_cts_group_offset[wid]
    world_jkcgo = model_info_joint_kinematic_cts_group_offset[wid]

    # Compute local (within-world) constraint offsets for Jacobian matrix indexing
    local_dyn_cts_start_j = dyn_cts_start_j - model_info_joint_dynamic_cts_offset[wid]
    local_kin_cts_start_j = kin_cts_start_j - model_info_joint_kinematic_cts_offset[wid]

    # Retrieve the inverse time-step of the world
    inv_dt = model_time_inv_dt[wid]

    # Retrieve the constraint block index offsets of the
    # Jacobian matrix and multipliers vector of the world
    world_cts_start = lambdas_offsets[wid]

    # Compute and store the joint constraint wrench for the Follower body
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    w_j_F = wp.spatial_vectorf(0.0)
    col_F_start = 6 * (bid_F_j - bio)
    for j in range(num_dyn_cts_j):
        row_j = world_jdcgo + local_dyn_cts_start_j + j
        mio_j = nbd * row_j + col_F_start
        vio_j = world_cts_start + row_j
        lambda_j = inv_dt * lambdas_data[vio_j]
        for i in range(6):
            w_j_F[i] += jacobian_cts_data[mio_j + i] * lambda_j
    for j in range(num_kin_cts_j):
        row_j = world_jkcgo + local_kin_cts_start_j + j
        mio_j = nbd * row_j + col_F_start
        vio_j = world_cts_start + row_j
        lambda_j = inv_dt * lambdas_data[vio_j]
        for i in range(6):
            w_j_F[i] += jacobian_cts_data[mio_j + i] * lambda_j
    wp.atomic_add(data_bodies_w_j, bid_F_j, w_j_F)

    # Compute and store the joint constraint wrench for the Base body if bid_B >= 0
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    if bid_B_j >= 0:
        w_j_B = wp.spatial_vectorf(0.0)
        col_B_start = 6 * (bid_B_j - bio)
        for j in range(num_dyn_cts_j):
            row_j = world_jdcgo + local_dyn_cts_start_j + j
            mio_j = nbd * row_j + col_B_start
            vio_j = world_cts_start + row_j
            lambda_j = inv_dt * lambdas_data[vio_j]
            for i in range(6):
                w_j_B[i] += jacobian_cts_data[mio_j + i] * lambda_j
        for j in range(num_kin_cts_j):
            row_j = world_jkcgo + local_kin_cts_start_j + j
            mio_j = nbd * row_j + col_B_start
            vio_j = world_cts_start + row_j
            lambda_j = inv_dt * lambdas_data[vio_j]
            for i in range(6):
                w_j_B[i] += jacobian_cts_data[mio_j + i] * lambda_j
        wp.atomic_add(data_bodies_w_j, bid_B_j, w_j_B)


@wp.kernel
def _compute_joint_effort_cts_body_wrenches_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_joint_effort_cts_offset: wp.array[wp.int32],
    model_info_joint_effort_cts_group_offset: wp.array[wp.int32],
    model_time_inv_dt: wp.array[wp.float32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_effort_cts_offset: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    model_joints_bid_F: wp.array[wp.int32],
    jacobian_cts_data_storage: wp.array2d[wp.float32],
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    # Outputs:
    data_bodies_w_a: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the world index of the joint
    wid = model_joints_wid[jid]
    jacobian_cts_data = jacobian_cts_data_storage[wid]

    # Retrieve the body indices of the joint
    # NOTE: these indices are w.r.t the model
    bid_F_j = model_joints_bid_F[jid]
    bid_B_j = model_joints_bid_B[jid]

    # Retrieve the size and index offset of the joint effort constraint
    effort_cts_start_j = model_joints_effort_cts_offset[jid]
    num_effort_cts_j = model_joints_effort_cts_offset[jid + 1] - effort_cts_start_j
    if num_effort_cts_j == 0:
        return

    # Retrieve the element index offset of the bodies of the world
    bio = model_info_bodies_offset[wid]

    # Compute the number of body DoFs in the world
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)

    # Retrieve the index offset of the active joint effort constraints of the world
    world_jecgo = model_info_joint_effort_cts_group_offset[wid]

    # Compute local (within-world) constraint offsets for Jacobian matrix indexing
    local_effort_cts_start_j = effort_cts_start_j - model_info_joint_effort_cts_offset[wid]

    # Retrieve the inverse time-step of the world
    inv_dt = model_time_inv_dt[wid]

    # Retrieve the constraint block index offsets of the
    # Jacobian matrix and multipliers vector of the world
    world_cts_start = lambdas_offsets[wid]

    # Compute and store the effort constraint wrench for the Follower body
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    w_a_F = wp.spatial_vectorf(0.0)
    col_F_start = 6 * (bid_F_j - bio)
    for j in range(num_effort_cts_j):
        row_j = world_jecgo + local_effort_cts_start_j + j
        mio_j = nbd * row_j + col_F_start
        vio_j = world_cts_start + row_j
        lambda_j = inv_dt * lambdas_data[vio_j]
        for i in range(6):
            w_a_F[i] += jacobian_cts_data[mio_j + i] * lambda_j
    wp.atomic_add(data_bodies_w_a, bid_F_j, w_a_F)

    # Compute and store the effort constraint wrench for the Base body if bid_B >= 0
    if bid_B_j >= 0:
        w_a_B = wp.spatial_vectorf(0.0)
        col_B_start = 6 * (bid_B_j - bio)
        for j in range(num_effort_cts_j):
            row_j = world_jecgo + local_effort_cts_start_j + j
            mio_j = nbd * row_j + col_B_start
            vio_j = world_cts_start + row_j
            lambda_j = inv_dt * lambdas_data[vio_j]
            for i in range(6):
                w_a_B[i] += jacobian_cts_data[mio_j + i] * lambda_j
        wp.atomic_add(data_bodies_w_a, bid_B_j, w_a_B)


@wp.kernel
def _compute_joint_friction_body_wrenches_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_joint_friction_cts_offset: wp.array[wp.int32],
    model_info_joint_friction_cts_group_offset: wp.array[wp.int32],
    model_time_inv_dt: wp.array[wp.float32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_friction_cts_offset: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    model_joints_bid_F: wp.array[wp.int32],
    jacobian_cts_data_storage: wp.array2d[wp.float32],
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    # Outputs:
    data_bodies_w_f: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index as the joint index
    jid = wp.tid()

    # Retrieve the world index of the joint
    wid = model_joints_wid[jid]
    jacobian_cts_data = jacobian_cts_data_storage[wid]

    # Retrieve the body indices of the joint
    # NOTE: these indices are w.r.t the model
    bid_F_j = model_joints_bid_F[jid]
    bid_B_j = model_joints_bid_B[jid]

    # Retrieve the size and index offset of the joint friction constraint
    friction_cts_start_j = model_joints_friction_cts_offset[jid]
    num_friction_cts_j = model_joints_friction_cts_offset[jid + 1] - friction_cts_start_j

    # Retrieve the element index offset of the bodies of the world
    bio = model_info_bodies_offset[wid]

    # Compute the number of body DoFs in the world
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)

    # Retrieve the index offset of the active joint friction constraints of the world
    world_jfcgo = model_info_joint_friction_cts_group_offset[wid]

    # Compute local (within-world) constraint offsets for Jacobian matrix indexing
    local_friction_cts_start_j = friction_cts_start_j - model_info_joint_friction_cts_offset[wid]

    # Retrieve the inverse time-step of the world
    inv_dt = model_time_inv_dt[wid]

    # Retrieve the constraint block index offsets of the
    # Jacobian matrix and multipliers vector of the world
    world_cts_start = lambdas_offsets[wid]

    # Compute and store the joint friction wrench for the Follower body
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    w_f_F = wp.spatial_vectorf(0.0)
    col_F_start = 6 * (bid_F_j - bio)
    for j in range(num_friction_cts_j):
        row_j = world_jfcgo + local_friction_cts_start_j + j
        mio_j = nbd * row_j + col_F_start
        vio_j = world_cts_start + row_j
        lambda_j = inv_dt * lambdas_data[vio_j]
        for i in range(6):
            w_f_F[i] += jacobian_cts_data[mio_j + i] * lambda_j
    wp.atomic_add(data_bodies_w_f, bid_F_j, w_f_F)

    # Compute and store the joint friction wrench for the Base body if bid_B >= 0
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    if bid_B_j >= 0:
        w_f_B = wp.spatial_vectorf(0.0)
        col_B_start = 6 * (bid_B_j - bio)
        for j in range(num_friction_cts_j):
            row_j = world_jfcgo + local_friction_cts_start_j + j
            mio_j = nbd * row_j + col_B_start
            vio_j = world_cts_start + row_j
            lambda_j = inv_dt * lambdas_data[vio_j]
            for i in range(6):
                w_f_B[i] += jacobian_cts_data[mio_j + i] * lambda_j
        wp.atomic_add(data_bodies_w_f, bid_B_j, w_f_B)


@wp.kernel
def _compute_limit_cts_body_wrenches_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    data_info_limit_cts_group_offset: wp.array[wp.int32],
    model_time_inv_dt: wp.array[wp.float32],
    limits_model_num: wp.array[wp.int32],
    limits_model_max: wp.int32,
    limits_wid: wp.array[wp.int32],
    limits_lid: wp.array[wp.int32],
    limits_bids: wp.array[wp.vec2i],
    jacobian_cts_data_storage: wp.array2d[wp.float32],
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    # Outputs:
    data_bodies_w_l: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index
    tid = wp.tid()

    # Skip if tid is greater than the number of active limits in the model
    if tid >= wp.min(limits_model_num[0], limits_model_max):
        return

    # Retrieve the limit index of the limit w.r.t the world
    lid = limits_lid[tid]

    # Retrieve the world index of the limit
    wid = limits_wid[tid]
    jacobian_cts_data = jacobian_cts_data_storage[wid]

    # Extract the body indices associated with the limit
    # NOTE: These indices are w.r.t the model
    bids = limits_bids[tid]
    bid_B = bids[0]
    bid_F = bids[1]

    # Retrieve the inverse time-step of the world
    inv_dt = model_time_inv_dt[wid]

    # Retrieve the world-specific info
    bio = model_info_bodies_offset[wid]
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)
    vio = lambdas_offsets[wid]

    # Retrieve the index offset of the active limit constraints of the world
    lcgo = data_info_limit_cts_group_offset[wid]

    # Compute the index offsets of the limit constraint
    cio_l = lcgo + lid
    vio_l = vio + cio_l
    mio_l = nbd * cio_l

    # Extract the limit force/torque from the impulse
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    lambda_l = inv_dt * lambdas_data[vio_l]

    # Extract the limit constraint Jacobian for the follower body
    JT_l_F = vec6f(0.0)
    dio_F = 6 * (bid_F - bio)
    mio_lF = mio_l + dio_F
    for i in range(6):
        JT_l_F[i] = jacobian_cts_data[mio_lF + i]

    # Compute the limit constraint wrench for the follower body
    w_l_F = JT_l_F * lambda_l

    # Store the limit constraint wrench for the follower body
    wp.atomic_add(data_bodies_w_l, bid_F, w_l_F)

    # Compute the limit constraint wrench for the joint base body if bid_B >= 0
    if bid_B >= 0:
        # Extract the limit constraint Jacobian for the base body
        JT_l_B = vec6f(0.0)
        dio_B = 6 * (bid_B - bio)
        mio_lB = mio_l + dio_B
        for i in range(6):
            JT_l_B[i] = jacobian_cts_data[mio_lB + i]

        # Compute the limit constraint wrench for the base body
        w_l_B = JT_l_B * lambda_l

        # Store the limit constraint wrench for the base body
        wp.atomic_add(data_bodies_w_l, bid_B, w_l_B)


@wp.kernel
def _compute_contact_cts_body_wrenches_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    data_info_contact_cts_group_offset: wp.array[wp.int32],
    model_time_inv_dt: wp.array[wp.float32],
    contacts_model_num: wp.array[wp.int32],
    contacts_model_max: wp.int32,
    contacts_wid: wp.array[wp.int32],
    contacts_cid: wp.array[wp.int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    jacobian_cts_data_storage: wp.array2d[wp.float32],
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    # Outputs:
    data_bodies_w_c: wp.array[wp.spatial_vectorf],
):
    # Retrieve the thread index
    tid = wp.tid()

    # Skip if tid is greater than the number of active contacts in the model
    if tid >= wp.min(contacts_model_num[0], contacts_model_max):
        return

    # Retrieve the contact index of the contact w.r.t the world
    cid = contacts_cid[tid]

    # Retrieve the world index of the contact
    wid = contacts_wid[tid]
    jacobian_cts_data = jacobian_cts_data_storage[wid]

    # Extract the body indices associated with the contact
    # NOTE: These indices are w.r.t the model
    bid_AB = contacts_bid_AB[tid]
    bid_A = bid_AB[0]
    bid_B = bid_AB[1]

    # Retrieve the inverse time-step of the world
    inv_dt = model_time_inv_dt[wid]

    # Retrieve the world-specific info data
    bio = model_info_bodies_offset[wid]
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)
    vio = lambdas_offsets[wid]

    # Retrieve the index offset of the active contact constraints of the world
    ccgo = data_info_contact_cts_group_offset[wid]

    # Compute the index offsets of the contact constraint
    k = 3 * cid
    cio_k = ccgo + k
    vio_k = vio + cio_k
    mio_k = nbd * cio_k

    # Extract the 3D contact force
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    lambda_c = inv_dt * wp.vec3f(lambdas_data[vio_k], lambdas_data[vio_k + 1], lambdas_data[vio_k + 2])

    # Extract the contact constraint Jacobian for body B
    JT_c_B = mat63f(0.0)
    dio_B = 6 * (bid_B - bio)
    for j in range(3):
        mio_kj = mio_k + nbd * j + dio_B
        for i in range(6):
            JT_c_B[i, j] = jacobian_cts_data[mio_kj + i]

    # Compute the contact constraint wrench for body B
    w_c_B = JT_c_B @ lambda_c

    # Store the contact constraint wrench for body B
    wp.atomic_add(data_bodies_w_c, bid_B, w_c_B)

    # Compute the contact constraint wrench for body A if bid_A >= 0
    if bid_A >= 0:
        # Extract the contact constraint Jacobian for body A
        JT_c_A = mat63f(0.0)
        dio_A = 6 * (bid_A - bio)
        for j in range(3):
            mio_kj = mio_k + nbd * j + dio_A
            for i in range(6):
                JT_c_A[i, j] = jacobian_cts_data[mio_kj + i]

        # Compute the contact constraint wrench for body A
        w_c_A = JT_c_A @ lambda_c

        # Store the contact constraint wrench for body A
        wp.atomic_add(data_bodies_w_c, bid_A, w_c_A)


@wp.kernel
def _compute_cts_body_wrenches_sparse(
    # Inputs:
    model_time_inv_dt: wp.array[wp.float32],
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_joint_friction_cts_group_offset: wp.array[wp.int32],
    model_info_joint_effort_cts_group_offset: wp.array[wp.int32],
    data_info_limit_cts_group_offset: wp.array[wp.int32],
    data_info_contact_cts_group_offset: wp.array[wp.int32],
    jac_num_nzb: wp.array[wp.int32],
    jac_nzb_start: wp.array[wp.int32],
    jac_nzb_coords: wp.array2d[wp.int32],
    jac_nzb_values: wp.array[vec6f],
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    # Outputs:
    data_bodies_w_a_i: wp.array[wp.spatial_vectorf],
    data_bodies_w_j_i: wp.array[wp.spatial_vectorf],
    data_bodies_w_f_i: wp.array[wp.spatial_vectorf],
    data_bodies_w_l_i: wp.array[wp.spatial_vectorf],
    data_bodies_w_c_i: wp.array[wp.spatial_vectorf],
):
    # Retrieve the world and non-zero
    # block indices from the thread grid
    wid, nzbid = wp.tid()

    # Skip if the non-zero block index is greater than
    # the number of active non-zero blocks for the world
    if nzbid >= jac_num_nzb[wid]:
        return

    # Retrieve the inverse time-step of the world
    inv_dt = model_time_inv_dt[wid]

    # Retrieve world-specific index offsets
    world_bid_start = model_info_bodies_offset[wid]
    J_cts_nzb_start = jac_nzb_start[wid]
    world_cts_start = lambdas_offsets[wid]
    friction_cts_group_start = model_info_joint_friction_cts_group_offset[wid]
    effort_cts_group_start = model_info_joint_effort_cts_group_offset[wid]
    limit_cts_group_start = data_info_limit_cts_group_offset[wid]
    contact_cts_group_start = data_info_contact_cts_group_offset[wid]

    # Retrieve the Jacobian matrix block coordinates
    # and values for the current non-zero block
    global_nzb_idx = J_cts_nzb_start + nzbid
    J_ji_coords = jac_nzb_coords[global_nzb_idx]
    J_ji = jac_nzb_values[global_nzb_idx]

    # Get constraint and body from the block coordinates
    cts_row = J_ji_coords[0]
    bid_j = J_ji_coords[1] // 6

    # Get global body index, i.e. w.r.t the model
    global_bid_j = world_bid_start + bid_j

    # Retrieve the constraint reaction of the current constraint row
    # NOTE: We need to scale by the time-step because the lambdas are impulses
    lambda_j = inv_dt * lambdas_data[world_cts_start + cts_row]

    # Compute the joint constraint wrench for the body
    w_ij = lambda_j * J_ji

    # Add the wrench to the appropriate array
    if cts_row >= contact_cts_group_start:
        wp.atomic_add(data_bodies_w_c_i, global_bid_j, w_ij)
    elif cts_row >= limit_cts_group_start:
        wp.atomic_add(data_bodies_w_l_i, global_bid_j, w_ij)
    elif cts_row >= effort_cts_group_start:
        wp.atomic_add(data_bodies_w_a_i, global_bid_j, w_ij)
    elif cts_row >= friction_cts_group_start:
        wp.atomic_add(data_bodies_w_f_i, global_bid_j, w_ij)
    else:
        wp.atomic_add(data_bodies_w_j_i, global_bid_j, w_ij)


###
# Launchers
###


def compute_joint_dof_body_wrenches_dense(
    model: ModelKamino, data: DataKamino, jacobians: DenseSystemJacobians, reset_to_zero: bool = True
):
    """
    Update the actuation wrenches of the bodies based on the active joint torques.
    """
    # First check that the Jacobians are dense
    if not isinstance(jacobians, DenseSystemJacobians):
        raise ValueError(f"Expected `DenseSystemJacobians` but got {type(jacobians)}.")

    # Clear the previous actuation wrenches, because the kernel computing them
    # uses an atomic add to accumulate contributions from each joint DoF, and
    # thus assumes the target array is zeroed out before each call
    if reset_to_zero:
        data.bodies.w_a_i.zero_()

    # Then compute the body wrenches resulting from the current generalized actuation forces
    wp.launch(
        _compute_joint_dof_body_wrenches_dense,
        dim=model.size.sum_of_num_joints,
        inputs=[
            # Inputs:
            model.info.bodies_offset,
            model.info.joint_dofs_offset,
            model.joints.dofs_offset,
            model.joints.wid,
            model.joints.bid_B,
            model.joints.bid_F,
            model.joints.tau_j_max,
            model.joints.dof_act_paths,
            data.joints.tau_j,
            jacobians.data.J_dofs_data,
            # Outputs:
            data.bodies.w_a_i,
        ],
        device=model.device,
    )


def compute_joint_dof_body_wrenches_sparse(
    model: ModelKamino, data: DataKamino, jacobians: SparseSystemJacobians, reset_to_zero: bool = True
) -> None:
    """
    Update the actuation wrenches of the bodies based on the active joint torques.
    """
    # First check that the Jacobians are sparse
    if not isinstance(jacobians, SparseSystemJacobians):
        raise ValueError(f"Expected `SparseSystemJacobians` but got {type(jacobians)}.")

    # Clear the previous actuation wrenches, because the kernel computing them
    # uses an atomic add to accumulate contributions from each joint DoF, and
    # thus assumes the target array is zeroed out before each call
    if reset_to_zero:
        data.bodies.w_a_i.zero_()

    # Then compute the body wrenches resulting from the current generalized actuation forces
    wp.launch(
        _compute_joint_dof_body_wrenches_sparse,
        dim=model.size.sum_of_num_joints,
        inputs=[
            # Inputs:
            model.joints.num_dofs,
            model.joints.dofs_offset,
            model.joints.bid_B,
            model.joints.bid_F,
            model.joints.tau_j_max,
            model.joints.dof_act_paths,
            data.joints.tau_j,
            jacobians._J_dofs_joint_nzb_offsets,
            jacobians._J_dofs.bsm.nzb_values,
            # Outputs:
            data.bodies.w_a_i,
        ],
        device=model.device,
    )


def compute_joint_dof_body_wrenches(
    model: ModelKamino,
    data: DataKamino,
    jacobians: DenseSystemJacobians | SparseSystemJacobians,
    reset_to_zero: bool = True,
) -> None:
    """
    Update the actuation wrenches of the bodies based on the active joint torques.
    """
    if isinstance(jacobians, DenseSystemJacobians):
        compute_joint_dof_body_wrenches_dense(model, data, jacobians, reset_to_zero)
    elif isinstance(jacobians, SparseSystemJacobians):
        compute_joint_dof_body_wrenches_sparse(model, data, jacobians, reset_to_zero)
    else:
        raise ValueError(f"Expected `DenseSystemJacobians` or `SparseSystemJacobians` but got {type(jacobians)}.")


def compute_constraint_body_wrenches_dense(
    model: ModelKamino,
    data: DataKamino,
    jacobians: DenseSystemJacobians,
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    limits: LimitsKamino | None = None,
    contacts: ContactsKamino | None = None,
    reset_to_zero: bool = True,
):
    """
    Launches the kernels to compute the body-wise constraint wrenches.
    """
    # First check that the Jacobians are dense
    if not isinstance(jacobians, DenseSystemJacobians):
        raise ValueError(f"Expected `DenseSystemJacobians` but got {type(jacobians)}.")

    # Proceed by constraint type, since the Jacobian and lambda data are
    # stored in separate blocks for each constraint type in the dense case
    if model.size.sum_of_num_joints > 0:
        if reset_to_zero:
            data.bodies.w_j_i.zero_()
        wp.launch(
            _compute_joint_cts_body_wrenches_dense,
            dim=model.size.sum_of_num_joints,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                model.info.joint_dynamic_cts_offset,
                model.info.joint_kinematic_cts_offset,
                model.info.joint_dynamic_cts_group_offset,
                model.info.joint_kinematic_cts_group_offset,
                model.time.inv_dt,
                model.joints.wid,
                model.joints.dynamic_cts_offset,
                model.joints.kinematic_cts_offset,
                model.joints.bid_B,
                model.joints.bid_F,
                jacobians.data.J_cts_data,
                lambdas_offsets,
                lambdas_data,
                # Outputs:
                data.bodies.w_j_i,
            ],
            device=model.device,
        )

    if model.size.sum_of_num_effort_joint_cts > 0:
        # `compute_joint_dof_body_wrenches` clears `w_a_i` before this accumulates into it.
        wp.launch(
            _compute_joint_effort_cts_body_wrenches_dense,
            dim=model.size.sum_of_num_joints,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                model.info.joint_effort_cts_offset,
                model.info.joint_effort_cts_group_offset,
                model.time.inv_dt,
                model.joints.wid,
                model.joints.effort_cts_offset,
                model.joints.bid_B,
                model.joints.bid_F,
                jacobians.data.J_cts_data,
                lambdas_offsets,
                lambdas_data,
                # Outputs:
                data.bodies.w_a_i,
            ],
            device=model.device,
        )

    if model.size.sum_of_num_friction_joint_cts > 0:
        if reset_to_zero:
            data.bodies.w_f_i.zero_()
        wp.launch(
            _compute_joint_friction_body_wrenches_dense,
            dim=model.size.sum_of_num_joints,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                model.info.joint_friction_cts_offset,
                model.info.joint_friction_cts_group_offset,
                model.time.inv_dt,
                model.joints.wid,
                model.joints.friction_cts_offset,
                model.joints.bid_B,
                model.joints.bid_F,
                jacobians.data.J_cts_data,
                lambdas_offsets,
                lambdas_data,
                # Outputs:
                data.bodies.w_f_i,
            ],
            device=model.device,
        )

    if limits is not None and limits.model_max_limits_host > 0:
        if reset_to_zero:
            data.bodies.w_l_i.zero_()
        wp.launch(
            _compute_limit_cts_body_wrenches_dense,
            dim=limits.model_max_limits_host,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                data.info.limit_cts_group_offset,
                model.time.inv_dt,
                limits.model_active_limits,
                limits.model_max_limits_host,
                limits.wid,
                limits.lid,
                limits.bids,
                jacobians.data.J_cts_data,
                lambdas_offsets,
                lambdas_data,
                # Outputs:
                data.bodies.w_l_i,
            ],
            device=model.device,
        )

    if contacts is not None and contacts.model_max_contacts_host > 0:
        if reset_to_zero:
            data.bodies.w_c_i.zero_()
        wp.launch(
            _compute_contact_cts_body_wrenches_dense,
            dim=contacts.model_max_contacts_host,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                data.info.contact_cts_group_offset,
                model.time.inv_dt,
                contacts.model_active_contacts,
                contacts.model_max_contacts_host,
                contacts.wid,
                contacts.cid,
                contacts.bid_AB,
                jacobians.data.J_cts_data,
                lambdas_offsets,
                lambdas_data,
                # Outputs:
                data.bodies.w_c_i,
            ],
            device=model.device,
        )


def compute_constraint_body_wrenches_sparse(
    model: ModelKamino,
    data: DataKamino,
    jacobians: SparseSystemJacobians,
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    reset_to_zero: bool = True,
):
    """
    Launches the kernels to compute the body-wise constraint wrenches.
    """
    # First check that the Jacobians are sparse
    if not isinstance(jacobians, SparseSystemJacobians):
        raise ValueError(f"Expected `SparseSystemJacobians` but got {type(jacobians)}.")

    # Optionally clear the previous constraint wrenches, because the kernel computing them
    # uses an `wp.atomic_add` op to accumulate contributions from each constraint non-zero
    # block, and thus assumes the target arrays are zeroed out before each call
    if reset_to_zero:
        data.bodies.w_j_i.zero_()
        data.bodies.w_f_i.zero_()
        data.bodies.w_l_i.zero_()
        data.bodies.w_c_i.zero_()

    # Then compute the body wrenches resulting from the current active constraints.
    # `compute_joint_dof_body_wrenches` clears `w_a_i` before this accumulates into it.
    wp.launch(
        _compute_cts_body_wrenches_sparse,
        dim=(model.size.num_worlds, jacobians._J_cts.bsm.max_of_num_nzb),
        inputs=[
            # Inputs:
            model.time.inv_dt,
            model.info.bodies_offset,
            model.info.joint_friction_cts_group_offset,
            model.info.joint_effort_cts_group_offset,
            data.info.limit_cts_group_offset,
            data.info.contact_cts_group_offset,
            jacobians._J_cts.bsm.num_nzb,
            jacobians._J_cts.bsm.nzb_start,
            jacobians._J_cts.bsm.nzb_coords,
            jacobians._J_cts.bsm.nzb_values,
            lambdas_offsets,
            lambdas_data,
            # Outputs:
            data.bodies.w_a_i,
            data.bodies.w_j_i,
            data.bodies.w_f_i,
            data.bodies.w_l_i,
            data.bodies.w_c_i,
        ],
        device=model.device,
    )


def compute_constraint_body_wrenches(
    model: ModelKamino,
    data: DataKamino,
    jacobians: DenseSystemJacobians | SparseSystemJacobians,
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    limits: LimitsKamino | None = None,
    contacts: ContactsKamino | None = None,
    reset_to_zero: bool = True,
):
    """
    Launches the kernels to compute the body-wise constraint wrenches.
    """
    if isinstance(jacobians, DenseSystemJacobians):
        compute_constraint_body_wrenches_dense(
            model=model,
            data=data,
            jacobians=jacobians,
            lambdas_offsets=lambdas_offsets,
            lambdas_data=lambdas_data,
            limits=limits,
            contacts=contacts,
            reset_to_zero=reset_to_zero,
        )
    elif isinstance(jacobians, SparseSystemJacobians):
        compute_constraint_body_wrenches_sparse(
            model=model,
            data=data,
            jacobians=jacobians,
            lambdas_offsets=lambdas_offsets,
            lambdas_data=lambdas_data,
            reset_to_zero=reset_to_zero,
        )
    else:
        raise ValueError(f"Expected `DenseSystemJacobians` or `SparseSystemJacobians` but got {type(jacobians)}.")


def compute_joint_parent_wrenches(
    model: ModelKamino,
    data: DataKamino,
    jacobians: DenseSystemJacobians | SparseSystemJacobians,
    lambdas_offsets: wp.array[wp.int32],
    lambdas_data: wp.array[wp.float32],
    body_parent_f: wp.array[wp.spatial_vectorf],
    limits: LimitsKamino | None = None,
    reset_to_zero: bool = True,
) -> None:
    """
    Launches the kernels to compute the wrench applied on each body by its incoming joints.

    Each joint contributes its explicit actuation, dynamic, kinematic, friction, effort, and active limit
    wrenches on its follower body. Wrenches are expressed in world coordinates about the follower's center
    of mass.

    Args:
        model: The model containing the joint and body layout.
        data: The data containing the joint actuation forces.
        jacobians: The system Jacobians of the dynamics solve.
        lambdas_offsets: The per-world offsets of the constraint impulses.
        lambdas_data: The constraint impulses of the dynamics solve.
        body_parent_f: The output parent wrenches, with shape ``(sum_of_num_bodies,)`` [N, N·m].
        limits: The joint limits, with reactions unpacked from the dynamics solve.
        reset_to_zero: Whether to clear ``body_parent_f`` before accumulating into it.
    """
    # Retrieve the Jacobian data. Dense matrices are stored per world, while
    # sparse blocks are viewed as a single row and indexed by their block offsets
    if isinstance(jacobians, DenseSystemJacobians):
        J_cts_data = jacobians.data.J_cts_data
        J_dofs_data = jacobians.data.J_dofs_data
        J_cts_joint_nzb_offsets = None
        J_dofs_joint_nzb_offsets = None
        J_cts_limit_nzb_offsets = None
    elif isinstance(jacobians, SparseSystemJacobians):
        J_cts_data = jacobians._J_cts.bsm.nzb_values.view(dtype=wp.float32).reshape((1, -1))
        J_dofs_data = jacobians._J_dofs.bsm.nzb_values.view(dtype=wp.float32).reshape((1, -1))
        J_cts_joint_nzb_offsets = jacobians._J_cts_joint_nzb_offsets
        J_dofs_joint_nzb_offsets = jacobians._J_dofs_joint_nzb_offsets
        J_cts_limit_nzb_offsets = jacobians._J_cts_limit_nzb_offsets
    else:
        raise ValueError(f"Expected `DenseSystemJacobians` or `SparseSystemJacobians` but got {type(jacobians)}.")

    # Optionally clear the previous parent wrenches, because the kernels computing them
    # use an atomic add to accumulate contributions from each joint and limit, and
    # thus assume the target array is zeroed out before each call
    if reset_to_zero:
        body_parent_f.zero_()

    if model.size.sum_of_num_joints == 0:
        return

    # Proceed by row group, as (group, number of rows, per-joint offsets, per-joint offsets among all rows).
    # The group index selects the constraint group in the kernel, where -1 is the explicit actuation
    joints = model.joints
    size = model.size
    groups = (
        (0, size.sum_of_num_dynamic_joint_cts, joints.dynamic_cts_offset, joints.dynamic_cts_offset_total_cts),
        (1, size.sum_of_num_kinematic_joint_cts, joints.kinematic_cts_offset, joints.kinematic_cts_offset_total_cts),
        (2, size.sum_of_num_friction_joint_cts, joints.friction_cts_offset, joints.friction_cts_offset_total_cts),
        (3, size.sum_of_num_effort_joint_cts, joints.effort_cts_offset, joints.effort_cts_offset_total_cts),
        (-1, size.sum_of_num_joint_dofs, joints.dofs_offset, joints.dofs_offset),
    )
    for group, num_rows, group_offset, group_offset_total in groups:
        if num_rows == 0:
            continue
        is_actuation = group < 0
        wp.launch(
            _compute_joint_parent_wrenches,
            dim=size.sum_of_num_joints,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                model.info.joint_dofs_offset if is_actuation else model.info.total_cts_offset,
                model.time.inv_dt,
                joints.wid,
                joints.bid_B,
                joints.bid_F,
                group_offset,
                group_offset_total,
                joints.num_dynamic_cts,
                joints.num_kinematic_cts,
                joints.num_friction_cts,
                joints.dof_act_paths,
                joints.tau_j_max,
                J_dofs_joint_nzb_offsets if is_actuation else J_cts_joint_nzb_offsets,
                J_dofs_data if is_actuation else J_cts_data,
                None if is_actuation else lambdas_offsets,
                data.joints.tau_j if is_actuation else lambdas_data,
                group,
            ],
            outputs=[body_parent_f],
            device=model.device,
        )

    if limits is not None and limits.model_max_limits_host > 0:
        wp.launch(
            _compute_limit_parent_wrenches,
            dim=limits.model_max_limits_host,
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                data.info.limit_cts_group_offset,
                limits.model_active_limits,
                limits.wid,
                limits.lid,
                limits.bids,
                limits.reaction,
                J_cts_limit_nzb_offsets,
                J_cts_data,
            ],
            outputs=[body_parent_f],
            device=model.device,
        )
