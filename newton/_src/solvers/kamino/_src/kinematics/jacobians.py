# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
KAMINO: Kinematics: Jacobians
"""

from typing import Any

import numpy as np
import warp as wp

from ....rod_kernels import measure_rod_bend_twist_z, rod_bend_twist_jacobian_z_from_measure
from ..core.data import DataKamino
from ..core.joints import D6JointAxes, JointDoFType
from ..core.math import (
    FLOAT32_MAX,
    FLOAT32_MIN,
    concat6d,
    contact_wrench_matrix_from_points,
    expand6d,
    screw_transform_matrix_from_points,
)
from ..core.model import ModelKamino
from ..core.types import (
    assign_to_warp_int32_array,
    mat61f,
    mat66f,
    to_warp_int32_array,
    vec6f,
)
from ..geometry.contacts import ContactsKamino
from ..kinematics.limits import LimitsKamino
from ..linalg import prefix_offsets, segment_local_indices
from ..linalg.blas import zero_dense_blocks
from ..linalg.core import dense_matrix_layout, validate_dense_matrix_shape
from ..linalg.sparse_matrix import BlockDType, BlockSparseMatrices
from ..linalg.sparse_operator import BlockSparseLinearOperators
from .joints import (
    d6_angular_coordinates,
    d6_angular_reference,
    d6_dof_axis,
    d6_locked_axis,
    gimbal_reciprocal_axes,
    universal_intermediary_axes,
)

###
# Module interface
###

__all__ = [
    "ColMajorSparseConstraintJacobians",
    "DenseSystemJacobians",
    "DenseSystemJacobiansData",
    "SparseSystemJacobians",
    "SystemJacobiansType",
]


###
# Module configs
###

_JACOBIAN_MODULE_OPTIONS = {"enable_backward": False, "default_grid_stride": False}
wp.set_module_options(_JACOBIAN_MODULE_OPTIONS)

# Keep the two joint variants separate so either layout can compile without the other.
_JOINT_JACOBIAN_MODULE = __name__ + "_joint"
_D6_JOINT_JACOBIAN_MODULE = __name__ + "_joint_d6"
wp.set_module_options(_JACOBIAN_MODULE_OPTIONS, module=_JOINT_JACOBIAN_MODULE)
wp.set_module_options(_JACOBIAN_MODULE_OPTIONS, module=_D6_JOINT_JACOBIAN_MODULE)


###
# Functions
###


def _expand_joint_indices(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand per-joint counts into joint IDs and joint-local IDs."""
    joint_ids = np.repeat(np.arange(counts.size), counts)
    local_ids = segment_local_indices(counts)
    return joint_ids, local_ids


def _fill_joint_nzb_coordinates(
    rows: np.ndarray,
    cols: np.ndarray,
    counts: np.ndarray,
    row_offsets: np.ndarray,
    nzb_offsets: np.ndarray,
    num_adjacent_bodies: np.ndarray,
    body_F_cols: np.ndarray,
    body_B_cols: np.ndarray,
) -> None:
    """Fill the coordinates of ``counts[j]`` Jacobian rows per joint.

    Starting at ``nzb_offsets[j]``, each joint gets one block per row for body F,
    followed by one block per row for body B if the joint is binary.
    """
    joint_ids, local_block_ids = _expand_joint_indices(num_adjacent_bodies * counts)
    joint_counts = counts[joint_ids]
    body_ids = local_block_ids // joint_counts
    positions = nzb_offsets[joint_ids] + local_block_ids
    rows[positions] = row_offsets[joint_ids] + local_block_ids % joint_counts
    cols[positions] = np.where(body_ids == 0, body_F_cols[joint_ids], body_B_cols[joint_ids])


def _make_build_full_joint_jacobian(has_d6: bool, module: str):
    @wp.func(module=module)
    def build_full_joint_jacobian(
        joint_id: wp.int32,
        dof_type: wp.int32,
        bid_B: wp.int32,
        bid_F: wp.int32,
        model_joints_X_Bj: wp.array[wp.mat33f],
        model_joints_X_Fj: wp.array[wp.mat33f],
        model_joints_F_r_Fj: wp.array[wp.vec3f],
        model_joints_d6_axes: wp.array[D6JointAxes],
        model_joints_coords_offset: wp.array[wp.int32],
        state_joints_p: wp.array[wp.transformf],
        state_bodies_q: wp.array[wp.transformf],
        state_joints_q: wp.array[wp.float32],
    ):
        """
        Computes the full (6x6) joint Jacobian (constraint and DoFs) for a specific joint.
        """
        # Retrieve the pose transform of the joint
        T_j = state_joints_p[joint_id]
        r_j = wp.transform_get_translation(T_j)
        R_X_j = wp.quat_to_matrix(wp.transform_get_rotation(T_j))

        # Retrieve the pose transforms of each body
        T_B_j = wp.transform_identity()
        if bid_B > -1:
            T_B_j = state_bodies_q[bid_B]
        T_F_j = state_bodies_q[bid_F]
        r_B_j = wp.transform_get_translation(T_B_j)
        r_F_j = wp.transform_get_translation(T_F_j)

        if wp.static(has_d6):
            if dof_type == JointDoFType.D6:
                axes = model_joints_d6_axes[joint_id]
                follower_anchor = wp.transform_point(T_F_j, model_joints_F_r_Fj[joint_id])
                rel_q = compute_joint_relative_quaternion(
                    T_B_j, T_F_j, model_joints_X_Bj[joint_id], model_joints_X_Fj[joint_id]
                )
                reference = d6_angular_reference(axes, model_joints_coords_offset[joint_id], state_joints_q)
                _, angular = d6_angular_coordinates(axes, rel_q, reference, True)
                linear = R_X_j @ axes.linear
                angular = R_X_j @ angular
                count = axes.linear_count + axes.angular_count
                JT_B_j = mat66f(0.0)
                JT_F_j = mat66f(0.0)
                for column in range(6):
                    axis = int(0)
                    if column < count:
                        axis = d6_dof_axis(axes.linear_count, column)
                    else:
                        axis = d6_locked_axis(axes.linear_count, axes.angular_count, column - count)
                    if axis < 3:
                        direction = wp.vec3f(linear[:, axis])
                        torque_B = wp.cross(follower_anchor - r_B_j, direction)
                        torque_F = wp.cross(follower_anchor - r_F_j, direction)
                        for i in range(3):
                            JT_B_j[i, column] = -direction[i]
                            JT_F_j[i, column] = direction[i]
                            JT_B_j[3 + i, column] = -torque_B[i]
                            JT_F_j[3 + i, column] = torque_F[i]
                    else:
                        for i in range(3):
                            JT_B_j[3 + i, column] = -angular[i, axis - 3]
                            JT_F_j[3 + i, column] = angular[i, axis - 3]
                return JT_B_j, JT_F_j

        if dof_type == JointDoFType.FREE:
            # By Newton's convention, a free joint's wrench (`joint_f`) acts at the child's center of mass,
            # with world-aligned axes. Since Kamino avoids a conversion, the change of reference point
            # needs to be taken into account in the Jacobian. The joint velocity (`joint_qd`) is the
            # child's center-of-mass twist too, but in the parent joint frame (see `com_relative_twist`).
            JT_F_j = wp.identity(n=6, dtype=wp.float32)
            JT_B_j = -screw_transform_matrix_from_points(r_F_j, r_B_j)

        else:
            # Compute the wrench matrices
            # TODO: Since the lever-arm is a relative position, can we just use B_r_Bj and F_r_Fj instead?
            W_j_B = screw_transform_matrix_from_points(r_j, r_B_j)
            W_j_F = screw_transform_matrix_from_points(r_j, r_F_j)

            # General case: Compute the effective projector to joint frame and expand to 6D
            if (
                dof_type != JointDoFType.UNIVERSAL
                and dof_type != JointDoFType.GIMBAL
                and dof_type != JointDoFType.GIMBAL_LEFT_HANDED
            ):
                R_X_bar_j = expand6d(R_X_j)
            # Universal joint: replace R_X_j with the frame of the intermediate body for rotation constraints
            elif dof_type == JointDoFType.UNIVERSAL:
                j_q_j = compute_joint_relative_quaternion(
                    T_B_j, T_F_j, model_joints_X_Bj[joint_id], model_joints_X_Fj[joint_id]
                )
                R_X_bar_j = concat6d(R_X_j, R_X_j @ universal_intermediary_axes(j_q_j))
            # Gimbal joint: replace R_X_j with the frame of the reciprocal axes
            else:
                third_axis_sign = -1.0 if dof_type == JointDoFType.GIMBAL_LEFT_HANDED else 1.0
                coords_offset = model_joints_coords_offset[joint_id]
                coords = wp.vec3f(
                    state_joints_q[coords_offset], state_joints_q[coords_offset + 1], state_joints_q[coords_offset + 2]
                )
                reciprocal = gimbal_reciprocal_axes(coords, third_axis_sign)
                R_X_bar_j = concat6d(R_X_j, R_X_j @ reciprocal)

            # Compute the extended jacobians, i.e. without the selection-matrix multiplication
            JT_B_j = -W_j_B @ R_X_bar_j  # Reaction is on the Base body body ; (6 x 6)
            JT_F_j = W_j_F @ R_X_bar_j  # Action is on the Follower body    ; (6 x 6)

            if (
                dof_type == JointDoFType.PRISMATIC
                or dof_type == JointDoFType.CYLINDRICAL
                or dof_type == JointDoFType.CARTESIAN
            ):
                follower_anchor = wp.transform_point(T_F_j, model_joints_F_r_Fj[joint_id])
                for k in range(3):
                    direction = wp.vec3f(R_X_j[:, k])
                    torque_B = wp.cross(follower_anchor - r_B_j, direction)
                    torque_F = wp.cross(follower_anchor - r_F_j, direction)
                    for i in range(3):
                        JT_B_j[3 + i, k] = -torque_B[i]
                        JT_F_j[3 + i, k] = torque_F[i]

            # Rod joint: measure the shear and stretch at the follower anchor, which the anchor separation in
            # the joint coordinates places away from the joint frame, and replace the angular axes with the
            # bend and twist strain rates of the discrete rod measure
            if dof_type == JointDoFType.ROD:
                coords_offset = model_joints_coords_offset[joint_id]
                j_r_j = wp.vec3f(
                    state_joints_q[coords_offset], state_joints_q[coords_offset + 1], state_joints_q[coords_offset + 2]
                )
                r_Fj = r_j + R_X_j @ j_r_j
                JT_B_shear_stretch = -screw_transform_matrix_from_points(r_Fj, r_B_j) @ R_X_bar_j
                JT_F_shear_stretch = screw_transform_matrix_from_points(r_Fj, r_F_j) @ R_X_bar_j
                q_B_j = wp.transform_get_rotation(T_B_j) * wp.quat_from_matrix(model_joints_X_Bj[joint_id])
                q_F_j = wp.transform_get_rotation(T_F_j) * wp.quat_from_matrix(model_joints_X_Fj[joint_id])
                measure = measure_rod_bend_twist_z(q_B_j, q_F_j)
                J_B_bend_twist = rod_bend_twist_jacobian_z_from_measure(measure, True)
                J_F_bend_twist = rod_bend_twist_jacobian_z_from_measure(measure, False)
                for k in range(3):
                    for i in range(6):
                        JT_B_j[i, k] = JT_B_shear_stretch[i, k]
                        JT_F_j[i, k] = JT_F_shear_stretch[i, k]
                    for i in range(3):
                        JT_B_j[i, 3 + k] = 0.0
                        JT_F_j[i, 3 + k] = 0.0
                        JT_B_j[3 + i, 3 + k] = J_B_bend_twist[k, i]
                        JT_F_j[3 + i, 3 + k] = J_F_bend_twist[k, i]

        return JT_B_j, JT_F_j

    return build_full_joint_jacobian


_build_full_joint_jacobian = (
    _make_build_full_joint_jacobian(False, _JOINT_JACOBIAN_MODULE),
    _make_build_full_joint_jacobian(True, _D6_JOINT_JACOBIAN_MODULE),
)


def make_store_joint_jacobian_dense_func(axes: Any):
    """
    Generates a warp function to store body-pair Jacobian blocks into a target flat
    data array given a vector of Jacobian row indices (i.e. selection vector).
    """

    @wp.func
    def _store_JT_column(
        idx: int,
        axis: int,
        JT: mat66f,
        J_data: wp.array[wp.float32],
    ):
        for i in range(6):
            J_data[idx + i] = JT[i, axis]

    @wp.func
    def store_joint_jacobian_dense(
        J_row_offset: int,
        row_size: int,
        bid_offset: int,
        bid_B: int,
        bid_F: int,
        JT_B_j: mat66f,
        JT_F_j: mat66f,
        J_data: wp.array[wp.float32],
    ):
        """
        Stores the Jacobian blocks of a joint into the provided flat data array at the specified offset.

        Args:
            J_row_offset: The offset at which the Jacobian matrix block of the corresponding world starts.
            row_size: The number of columns in the world's Jacobian block.
            bid_offset: The body index offset of the world's bodies w.r.t the model.
            bid_B: The body index of the base body of the joint w.r.t the model.
            bid_F: The body index of the follower body of the joint w.r.t the model.
            JT_B_j: The 6x6 Jacobian transpose block of the joint's base body.
            JT_F_j: The 6x6 Jacobian transpose block of the joint's follower body.
            J_data: The flat data array holding the Jacobian matrix blocks.
        """
        # Set the number of rows in the output Jacobian block
        # NOTE: This is evaluated statically at compile time
        num_jac_rows = wp.static(len(axes))

        # Fill the data row by row
        body_offset_F = 6 * (bid_F - bid_offset)
        body_offset_B = 6 * (bid_B - bid_offset)
        for j in range(num_jac_rows):
            # Store the Jacobian block for the follower body
            _store_JT_column(J_row_offset + body_offset_F, axes[j], JT_F_j, J_data)

            # If the base body is not the world (:= -1), store the respective Jacobian block
            if bid_B > -1:
                _store_JT_column(J_row_offset + body_offset_B, axes[j], JT_B_j, J_data)

            # Increment to next Jacobian row
            J_row_offset += row_size

    # Return the function
    return store_joint_jacobian_dense


def make_store_joint_jacobian_sparse_func(axes: Any):
    """
    Generates a warp function to store body-pair Jacobian blocks into a target
    block sparse data structure.
    """

    @wp.func
    def store_joint_jacobian_sparse(
        is_binary: bool,
        JT_B_j: mat66f,
        JT_F_j: mat66f,
        J_nzb_offset: int,
        J_nzb_values: wp.array[vec6f],
    ):
        """
        Function extracting rows corresponding to joint axes from the 6x6 joint jacobians,
        and storing them into the appropriate non-zero blocks.

        Args:
            is_binary: Whether the joint is binary.
            JT_B_j: The 6x6 Jacobian transpose block of the joint's base body.
            JT_F_j: The 6x6 Jacobian transpose block of the joint's follower body.
            J_nzb_offset: The index of the first nzb corresponding to this joint.
            J_nzb_values: Array storing the non-zero blocks of the Jacobians.
        """
        # Set the number of rows in the output Jacobian block
        # NOTE: This is evaluated statically at compile time
        num_jac_rows = wp.static(len(axes))

        # Store the Jacobian block for the follower body
        for i in range(num_jac_rows):
            nzb_id = J_nzb_offset + i
            J_nzb_values[nzb_id] = JT_F_j[:, axes[i]]

        # Store the Jacobian block for the base body, for binary joints
        if is_binary:
            for i in range(num_jac_rows):
                nzb_id = J_nzb_offset + num_jac_rows + i
                J_nzb_values[nzb_id] = JT_B_j[:, axes[i]]

    # Return the function
    return store_joint_jacobian_sparse


@wp.func
def store_joint_cts_jacobian_dense(
    dof_type: int,
    J_row_offset: int,
    num_body_dofs: int,
    bid_offset: int,
    bid_B: int,
    bid_F: int,
    JT_B: mat66f,
    JT_F: mat66f,
    J_data: wp.array[wp.float32],
):
    """
    Stores the constraints Jacobian block of a joint into the provided flat data array at the given offset.
    """

    if dof_type == JointDoFType.REVOLUTE:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.REVOLUTE.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.PRISMATIC:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.PRISMATIC.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.CYLINDRICAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.CYLINDRICAL.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.UNIVERSAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.UNIVERSAL.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.SPHERICAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.SPHERICAL.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.GIMBAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.GIMBAL.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )
    elif dof_type == JointDoFType.GIMBAL_LEFT_HANDED:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.GIMBAL_LEFT_HANDED.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.CARTESIAN:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.CARTESIAN.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.FIXED:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.FIXED.cts_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )


@wp.func
def store_joint_dofs_jacobian_dense(
    dof_type: int,
    J_row_offset: int,
    num_body_dofs: int,
    bid_offset: int,
    bid_B: int,
    bid_F: int,
    JT_B: mat66f,
    JT_F: mat66f,
    J_data: wp.array[wp.float32],
):
    """
    Stores the DoFs Jacobian block of a joint into the provided flat data array at the given offset.
    """

    if dof_type == JointDoFType.REVOLUTE:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.REVOLUTE.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.PRISMATIC:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.PRISMATIC.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.CYLINDRICAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.CYLINDRICAL.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.UNIVERSAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.UNIVERSAL.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.SPHERICAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.SPHERICAL.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.GIMBAL:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.GIMBAL.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )
    elif dof_type == JointDoFType.GIMBAL_LEFT_HANDED:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.GIMBAL_LEFT_HANDED.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.CARTESIAN:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.CARTESIAN.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )

    elif dof_type == JointDoFType.FREE or dof_type == JointDoFType.ROD:
        wp.static(make_store_joint_jacobian_dense_func(JointDoFType.FREE.dofs_axes))(
            J_row_offset, num_body_dofs, bid_offset, bid_B, bid_F, JT_B, JT_F, J_data
        )


@wp.func
def store_joint_dof_jacobian_dense(
    dof_type: int,
    axis: int,
    J_row_offset: int,
    bid_offset: int,
    bid_B: int,
    bid_F: int,
    JT_B: mat66f,
    JT_F: mat66f,
    J_data: wp.array[wp.float32],
):
    """Store one selected joint DoF direction in a dense Jacobian."""
    spatial_axis = JointDoFType.dofs_axis_wp(dof_type, axis)
    body_offset_F = 6 * (bid_F - bid_offset)
    body_offset_B = 6 * (bid_B - bid_offset)
    for i in range(6):
        J_data[J_row_offset + body_offset_F + i] = JT_F[i, spatial_axis]
        if bid_B > -1:
            J_data[J_row_offset + body_offset_B + i] = JT_B[i, spatial_axis]


@wp.func
def store_joint_cts_jacobian_sparse(
    dof_type: int,
    is_binary: bool,
    JT_B_j: mat66f,
    JT_F_j: mat66f,
    J_nzb_offset: int,
    J_nzb_values: wp.array[vec6f],
):
    """
    Stores the constraints Jacobian block of a joint into the provided flat data array at the given offset.
    """

    if dof_type == JointDoFType.REVOLUTE:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.REVOLUTE.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.PRISMATIC:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.PRISMATIC.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.CYLINDRICAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.CYLINDRICAL.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.UNIVERSAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.UNIVERSAL.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.SPHERICAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.SPHERICAL.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.GIMBAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.GIMBAL.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )
    elif dof_type == JointDoFType.GIMBAL_LEFT_HANDED:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.GIMBAL_LEFT_HANDED.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.CARTESIAN:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.CARTESIAN.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.FIXED:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.FIXED.cts_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )


@wp.func
def store_joint_dofs_jacobian_sparse(
    dof_type: int,
    is_binary: bool,
    JT_B_j: mat66f,
    JT_F_j: mat66f,
    J_nzb_offset: int,
    J_nzb_values: wp.array[vec6f],
):
    """
    Stores the DoFs Jacobian block of a joint into the provided flat data array at the given offset.
    """

    if dof_type == JointDoFType.REVOLUTE:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.REVOLUTE.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.PRISMATIC:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.PRISMATIC.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.CYLINDRICAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.CYLINDRICAL.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.UNIVERSAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.UNIVERSAL.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.SPHERICAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.SPHERICAL.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.GIMBAL:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.GIMBAL.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )
    elif dof_type == JointDoFType.GIMBAL_LEFT_HANDED:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.GIMBAL_LEFT_HANDED.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.CARTESIAN:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.CARTESIAN.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )

    elif dof_type == JointDoFType.FREE or dof_type == JointDoFType.ROD:
        wp.static(make_store_joint_jacobian_sparse_func(JointDoFType.FREE.dofs_axes))(
            is_binary, JT_B_j, JT_F_j, J_nzb_offset, J_nzb_values
        )


@wp.func
def store_joint_dof_jacobian_sparse(
    dof_type: int,
    axis: int,
    is_binary: bool,
    JT_B_j: mat66f,
    JT_F_j: mat66f,
    J_nzb_offset: int,
    num_rows: int,
    J_nzb_values: wp.array[vec6f],
):
    """Store one selected joint DoF direction in a sparse Jacobian."""
    spatial_axis = JointDoFType.dofs_axis_wp(dof_type, axis)
    J_nzb_values[J_nzb_offset] = vec6f(
        JT_F_j[0, spatial_axis],
        JT_F_j[1, spatial_axis],
        JT_F_j[2, spatial_axis],
        JT_F_j[3, spatial_axis],
        JT_F_j[4, spatial_axis],
        JT_F_j[5, spatial_axis],
    )
    if is_binary:
        J_nzb_values[J_nzb_offset + num_rows] = vec6f(
            JT_B_j[0, spatial_axis],
            JT_B_j[1, spatial_axis],
            JT_B_j[2, spatial_axis],
            JT_B_j[3, spatial_axis],
            JT_B_j[4, spatial_axis],
            JT_B_j[5, spatial_axis],
        )


@wp.func
def compute_joint_relative_quaternion(
    T_B_j: wp.transformf, T_F_j: wp.transformf, X_Bj: wp.mat33f, X_Fj: wp.mat33f
) -> wp.quatf:
    """
    Computes the relative quaternion mapping base to follower joint frame, from the current base
    and follower pose, and the joint frames in local coordinates on either body.
    """
    q_B_j = wp.transform_get_rotation(T_B_j)
    q_F_j = wp.transform_get_rotation(T_F_j)
    q_X_Bj = wp.quat_from_matrix(X_Bj)
    q_X_Fj = wp.quat_from_matrix(X_Fj)
    q_Bj = q_B_j * q_X_Bj
    q_Fj = q_F_j * q_X_Fj
    return wp.quat_inverse(q_Bj) * q_Fj


###
# Kernels
###


def _make_build_joint_jacobians_dense(has_d6: bool, module: str):
    build_full_joint_jacobian = _build_full_joint_jacobian[has_d6]

    @wp.kernel(module=module)
    def build_joint_jacobians_dense(
        # Inputs
        model_info_bodies_offset: wp.array[wp.int32],
        model_info_joint_dofs_offset: wp.array[wp.int32],
        model_info_joint_dynamic_cts_offset: wp.array[wp.int32],
        model_info_joint_kinematic_cts_offset: wp.array[wp.int32],
        model_info_joint_friction_cts_offset: wp.array[wp.int32],
        model_info_joint_effort_cts_offset: wp.array[wp.int32],
        model_info_joint_dynamic_cts_group_offset: wp.array[wp.int32],
        model_info_joint_kinematic_cts_group_offset: wp.array[wp.int32],
        model_info_joint_friction_cts_group_offset: wp.array[wp.int32],
        model_info_joint_effort_cts_group_offset: wp.array[wp.int32],
        model_joints_wid: wp.array[wp.int32],
        model_joints_dof_type: wp.array[wp.int32],
        model_joints_coords_offset: wp.array[wp.int32],
        model_joints_dofs_offset: wp.array[wp.int32],
        model_joints_num_dynamic_cts: wp.array[wp.int32],
        model_joints_num_kinematic_cts: wp.array[wp.int32],
        model_joints_num_friction_cts: wp.array[wp.int32],
        model_joints_num_effort_cts: wp.array[wp.int32],
        model_joints_dynamic_cts_offset: wp.array[wp.int32],
        model_joints_kinematic_cts_offset: wp.array[wp.int32],
        model_joints_friction_cts_offset: wp.array[wp.int32],
        model_joints_effort_cts_offset: wp.array[wp.int32],
        model_joints_dynamic_cts_axis: wp.array[wp.int32],
        model_joints_friction_cts_axis: wp.array[wp.int32],
        model_joints_effort_cts_axis: wp.array[wp.int32],
        model_joints_bid_B: wp.array[wp.int32],
        model_joints_bid_F: wp.array[wp.int32],
        model_joints_X_Bj: wp.array[wp.mat33f],
        model_joints_X_Fj: wp.array[wp.mat33f],
        model_joints_F_r_Fj: wp.array[wp.vec3f],
        model_joints_d6_axes: wp.array[D6JointAxes],
        state_joints_p: wp.array[wp.transformf],
        state_bodies_q: wp.array[wp.transformf],
        state_joints_q: wp.array[wp.float32],
        # Outputs
        jac_cts_data_storage: wp.array2d[wp.float32],
        jac_dofs_data_storage: wp.array2d[wp.float32],
    ):
        """
        A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.
        """
        # Retrieve the thread index as the joint index
        jid = wp.tid()

        # Retrieve the joint model data
        wid = model_joints_wid[jid]
        jac_cts_data = jac_cts_data_storage[wid]
        jac_dofs_data = jac_dofs_data_storage[wid]
        dof_type = model_joints_dof_type[jid]
        bid_B = model_joints_bid_B[jid]
        bid_F = model_joints_bid_F[jid]
        dofs_offset = model_joints_dofs_offset[jid]
        num_dyn_cts = model_joints_num_dynamic_cts[jid]
        num_kin_cts = model_joints_num_kinematic_cts[jid]
        num_friction_cts = model_joints_num_friction_cts[jid]
        num_effort_cts = model_joints_num_effort_cts[jid]
        dyn_cts_offset = model_joints_dynamic_cts_offset[jid]
        kin_cts_offset = model_joints_kinematic_cts_offset[jid]
        friction_cts_offset = model_joints_friction_cts_offset[jid]
        effort_cts_offset = model_joints_effort_cts_offset[jid]

        # Retrieve the number of body DoFs for corresponding world
        bio = model_info_bodies_offset[wid]
        nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)
        jdcgo = model_info_joint_dynamic_cts_group_offset[wid]
        jkcgo = model_info_joint_kinematic_cts_group_offset[wid]
        jfcgo = model_info_joint_friction_cts_group_offset[wid]
        jecgo = model_info_joint_effort_cts_group_offset[wid]

        # Compute local (within-world) offsets for Jacobian matrix indexing
        dofs_offset_world = dofs_offset - model_info_joint_dofs_offset[wid]
        dyn_cts_offset_world = dyn_cts_offset - model_info_joint_dynamic_cts_offset[wid]
        kin_cts_offset_world = kin_cts_offset - model_info_joint_kinematic_cts_offset[wid]
        friction_cts_offset_world = friction_cts_offset - model_info_joint_friction_cts_offset[wid]
        effort_cts_offset_world = effort_cts_offset - model_info_joint_effort_cts_offset[wid]

        # Constraint Jacobian row offsets for this joint
        J_jdof_row_start = nbd * dofs_offset_world
        J_jdc_row_start = nbd * (jdcgo + dyn_cts_offset_world)
        J_jkc_row_start = nbd * (jkcgo + kin_cts_offset_world)
        J_jfc_row_start = nbd * (jfcgo + friction_cts_offset_world)
        J_jec_row_start = nbd * (jecgo + effort_cts_offset_world)

        # Compute the full jacobians, i.e. without the selection-matrix multiplication
        JT_B_j, JT_F_j = build_full_joint_jacobian(
            jid,
            dof_type,
            bid_B,
            bid_F,
            model_joints_X_Bj,
            model_joints_X_Fj,
            model_joints_F_r_Fj,
            model_joints_d6_axes,
            model_joints_coords_offset,
            state_joints_p,
            state_bodies_q,
            state_joints_q,
        )

        # Store joint dynamic constraint jacobians if applicable
        # NOTE: We use the extraction method for DoFs since dynamic constraints are in DoF-space
        if num_dyn_cts > 0:
            for row in range(num_dyn_cts):
                axis = model_joints_dynamic_cts_axis[dyn_cts_offset + row]
                J_row_offset = J_jdc_row_start + nbd * row
                store_joint_dof_jacobian_dense(
                    dof_type, axis, J_row_offset, bio, bid_B, bid_F, JT_B_j, JT_F_j, jac_cts_data
                )

        # Store joint kinematic constraint jacobians
        is_d6 = wp.static(has_d6) and dof_type == JointDoFType.D6
        if is_d6:
            count = model_joints_dofs_offset[jid + 1] - dofs_offset
            for row in range(num_kin_cts):
                store_joint_dof_jacobian_dense(
                    dof_type, count + row, J_jkc_row_start + nbd * row, bio, bid_B, bid_F, JT_B_j, JT_F_j, jac_cts_data
                )
            for row in range(count):
                store_joint_dof_jacobian_dense(
                    dof_type, row, J_jdof_row_start + nbd * row, bio, bid_B, bid_F, JT_B_j, JT_F_j, jac_dofs_data
                )
        elif num_kin_cts > 0:
            store_joint_cts_jacobian_dense(
                dof_type,
                J_jkc_row_start,
                nbd,
                bio,
                bid_B,
                bid_F,
                JT_B_j,
                JT_F_j,
                jac_cts_data,
            )

        # Friction rows use the DoF-direction Jacobian.
        if num_friction_cts > 0:
            for row in range(num_friction_cts):
                axis = model_joints_friction_cts_axis[friction_cts_offset + row]
                J_row_offset = J_jfc_row_start + nbd * row
                store_joint_dof_jacobian_dense(
                    dof_type, axis, J_row_offset, bio, bid_B, bid_F, JT_B_j, JT_F_j, jac_cts_data
                )
        if num_effort_cts > 0:
            for row in range(num_effort_cts):
                axis = model_joints_effort_cts_axis[effort_cts_offset + row]
                J_row_offset = J_jec_row_start + nbd * row
                store_joint_dof_jacobian_dense(
                    dof_type, axis, J_row_offset, bio, bid_B, bid_F, JT_B_j, JT_F_j, jac_cts_data
                )

        # Store the actuation Jacobian block if the joint is actuated
        if not is_d6:
            store_joint_dofs_jacobian_dense(
                dof_type, J_jdof_row_start, nbd, bio, bid_B, bid_F, JT_B_j, JT_F_j, jac_dofs_data
            )

    return build_joint_jacobians_dense


@wp.kernel
def _configure_jacobians_sparse(
    # Input:
    model_num_bilateral_joint_cts: wp.array[wp.int32],
    model_num_bounded_cts: wp.array[wp.int32],
    num_limits: wp.array[wp.int32],
    num_contacts: wp.array[wp.int32],
    # Output:
    jac_cts_rows: wp.array[wp.int32],
):
    world_id = wp.tid()

    jac_cts_rows[world_id] = (
        model_num_bilateral_joint_cts[world_id]
        + model_num_bounded_cts[world_id]
        + num_limits[world_id]
        + 3 * num_contacts[world_id]
    )


def _make_build_joint_jacobians_sparse(has_d6: bool, module: str):
    build_full_joint_jacobian = _build_full_joint_jacobian[has_d6]

    @wp.kernel(module=module)
    def build_joint_jacobians_sparse(
        # Inputs
        model_joints_dof_type: wp.array[wp.int32],
        model_joints_coords_offset: wp.array[wp.int32],
        model_joints_num_dynamic_cts: wp.array[wp.int32],
        model_joints_num_kinematic_cts: wp.array[wp.int32],
        model_joints_num_friction_cts: wp.array[wp.int32],
        model_joints_num_effort_cts: wp.array[wp.int32],
        model_joints_bid_B: wp.array[wp.int32],
        model_joints_bid_F: wp.array[wp.int32],
        model_joints_X_Bj: wp.array[wp.mat33f],
        model_joints_X_Fj: wp.array[wp.mat33f],
        model_joints_F_r_Fj: wp.array[wp.vec3f],
        model_joints_d6_axes: wp.array[D6JointAxes],
        model_joints_dynamic_cts_offset: wp.array[wp.int32],
        model_joints_friction_cts_offset: wp.array[wp.int32],
        model_joints_effort_cts_offset: wp.array[wp.int32],
        model_joints_dynamic_cts_axis: wp.array[wp.int32],
        model_joints_friction_cts_axis: wp.array[wp.int32],
        model_joints_effort_cts_axis: wp.array[wp.int32],
        state_joints_p: wp.array[wp.transformf],
        state_bodies_q: wp.array[wp.transformf],
        state_joints_q: wp.array[wp.float32],
        jacobian_cts_nzb_offsets: wp.array[wp.int32],
        jacobian_dofs_nzb_offsets: wp.array[wp.int32],
        # Outputs
        jacobian_cts_nzb_values: wp.array[vec6f],
        jacobian_dofs_nzb_values: wp.array[vec6f],
    ):
        """
        A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.
        """
        # Retrieve the thread index as the joint index
        jid = wp.tid()

        # Retrieve the joint model data
        dof_type = model_joints_dof_type[jid]
        num_dyn_cts = model_joints_num_dynamic_cts[jid]
        num_kin_cts = model_joints_num_kinematic_cts[jid]
        num_friction_cts = model_joints_num_friction_cts[jid]
        num_effort_cts = model_joints_num_effort_cts[jid]
        bid_B = model_joints_bid_B[jid]
        bid_F = model_joints_bid_F[jid]

        # Compute the full jacobians, i.e. without the selection-matrix multiplication
        JT_B_j, JT_F_j = build_full_joint_jacobian(
            jid,
            dof_type,
            bid_B,
            bid_F,
            model_joints_X_Bj,
            model_joints_X_Fj,
            model_joints_F_r_Fj,
            model_joints_d6_axes,
            model_joints_coords_offset,
            state_joints_p,
            state_bodies_q,
            state_joints_q,
        )

        is_binary = bid_B > -1
        nzb_offset = jacobian_cts_nzb_offsets[jid]
        nzb_advance = 2 if is_binary else 1

        # Store joint dynamic constraint jacobians if applicable
        # NOTE: We use the extraction method for DoFs since dynamic constraints are in DoF-space
        if num_dyn_cts > 0:
            for row in range(num_dyn_cts):
                axis = model_joints_dynamic_cts_axis[model_joints_dynamic_cts_offset[jid] + row]
                store_joint_dof_jacobian_sparse(
                    dof_type, axis, is_binary, JT_B_j, JT_F_j, nzb_offset + row, num_dyn_cts, jacobian_cts_nzb_values
                )
            nzb_offset += num_dyn_cts * nzb_advance

        is_d6 = wp.static(has_d6) and dof_type == JointDoFType.D6
        if is_d6:
            axes = model_joints_d6_axes[jid]
            count = axes.linear_count + axes.angular_count
            for row in range(num_kin_cts):
                store_joint_dof_jacobian_sparse(
                    dof_type,
                    count + row,
                    is_binary,
                    JT_B_j,
                    JT_F_j,
                    nzb_offset + row,
                    num_kin_cts,
                    jacobian_cts_nzb_values,
                )
            dofs_start = jacobian_dofs_nzb_offsets[jid]
            for row in range(count):
                store_joint_dof_jacobian_sparse(
                    dof_type, row, is_binary, JT_B_j, JT_F_j, dofs_start + row, count, jacobian_dofs_nzb_values
                )
        elif num_kin_cts > 0:
            store_joint_cts_jacobian_sparse(
                dof_type,
                is_binary,
                JT_B_j,
                JT_F_j,
                nzb_offset,
                jacobian_cts_nzb_values,
            )
        nzb_offset += num_kin_cts * nzb_advance

        if num_friction_cts > 0:
            for row in range(num_friction_cts):
                axis = model_joints_friction_cts_axis[model_joints_friction_cts_offset[jid] + row]
                store_joint_dof_jacobian_sparse(
                    dof_type,
                    axis,
                    is_binary,
                    JT_B_j,
                    JT_F_j,
                    nzb_offset + row,
                    num_friction_cts,
                    jacobian_cts_nzb_values,
                )
            nzb_offset += num_friction_cts * nzb_advance

        if num_effort_cts > 0:
            for row in range(num_effort_cts):
                axis = model_joints_effort_cts_axis[model_joints_effort_cts_offset[jid] + row]
                store_joint_dof_jacobian_sparse(
                    dof_type, axis, is_binary, JT_B_j, JT_F_j, nzb_offset + row, num_effort_cts, jacobian_cts_nzb_values
                )

        # Store the actuation Jacobian block if the joint is actuated
        if not is_d6:
            store_joint_dofs_jacobian_sparse(
                dof_type,
                is_binary,
                JT_B_j,
                JT_F_j,
                jacobian_dofs_nzb_offsets[jid],
                jacobian_dofs_nzb_values,
            )

    return build_joint_jacobians_sparse


# Conversion allocates D6 axis storage only for models with at least one D6
# joint. Select the variant from that host-side shape at launch.
_build_joint_jacobians_dense = (
    _make_build_joint_jacobians_dense(False, _JOINT_JACOBIAN_MODULE),
    _make_build_joint_jacobians_dense(True, _D6_JOINT_JACOBIAN_MODULE),
)
_build_joint_jacobians_sparse = (
    _make_build_joint_jacobians_sparse(False, _JOINT_JACOBIAN_MODULE),
    _make_build_joint_jacobians_sparse(True, _D6_JOINT_JACOBIAN_MODULE),
)


@wp.kernel
def _build_limit_jacobians_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_info_joint_dofs_offset: wp.array[wp.int32],
    data_info_limit_cts_group_offset: wp.array[wp.int32],
    limits_model_num: wp.array[wp.int32],
    limits_model_max: wp.int32,
    limits_wid: wp.array[wp.int32],
    limits_lid: wp.array[wp.int32],
    limits_bids: wp.array[wp.vec2i],
    limits_dof: wp.array[wp.int32],
    limits_side: wp.array[wp.float32],
    jacobian_dofs_data_storage: wp.array2d[wp.float32],
    # Outputs:
    jacobian_cts_data_storage: wp.array2d[wp.float32],
):
    """
    A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.
    """
    # Retrieve the thread index as the limit index
    lid = wp.tid()

    # Skip if cid is greater than the total number of active limits in the model
    if lid >= wp.min(limits_model_num[0], limits_model_max):
        return

    # Retrieve the world index of the active limit
    wid_l = limits_wid[lid]
    jacobian_cts_data = jacobian_cts_data_storage[wid_l]
    jacobian_dofs_data = jacobian_dofs_data_storage[wid_l]

    # Retrieve the limit description info
    # NOTE: *_l is used to denote a subscript for the limit index
    lid_l = limits_lid[lid]
    bids_l = limits_bids[lid]
    dof_l = limits_dof[lid]
    side_l = limits_side[lid]

    # Retrieve the relevant model info of the world
    bio = model_info_bodies_offset[wid_l]
    nbd = 6 * (model_info_bodies_offset[wid_l + 1] - bio)
    lcgo = data_info_limit_cts_group_offset[wid_l]

    # Compute local (within-world) DoF index for Jacobian matrix indexing
    local_dof_l = dof_l - model_info_joint_dofs_offset[wid_l]

    # Compute Jacobian row offsets
    ajmio = nbd * local_dof_l
    cjmio = nbd * (lcgo + lid_l)

    # Extract the body ids
    bid_B_l = bids_l[0]
    bid_F_l = bids_l[1]

    # Set the constraint Jacobian block for the follower body from the actuation Jacobian block
    bio_F = 6 * (bid_F_l - bio)
    act_kj = ajmio + bio_F
    cts_kj = cjmio + bio_F
    for i in range(6):
        jacobian_cts_data[cts_kj + i] = side_l * jacobian_dofs_data[act_kj + i]

    # If not the world body, set the constraint Jacobian block for the base body from the actuation Jacobian block
    if bid_B_l > -1:
        bio_B = 6 * (bid_B_l - bio)
        act_kj = ajmio + bio_B
        cts_kj = cjmio + bio_B
        for i in range(6):
            jacobian_cts_data[cts_kj + i] = side_l * jacobian_dofs_data[act_kj + i]


@wp.kernel
def _build_limit_jacobians_sparse(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    model_joints_dofs_offset: wp.array[wp.int32],
    model_joints_num_dofs: wp.array[wp.int32],
    state_info_limit_cts_group_offset: wp.array[wp.int32],
    limits_model_num: wp.array[wp.int32],
    limits_model_max: wp.int32,
    limits_wid: wp.array[wp.int32],
    limits_jid: wp.array[wp.int32],
    limits_lid: wp.array[wp.int32],
    limits_bids: wp.array[wp.vec2i],
    limits_dof: wp.array[wp.int32],
    limits_side: wp.array[wp.float32],
    jacobian_dofs_joint_nzb_offsets: wp.array[wp.int32],
    jacobian_dofs_nzb_values: wp.array[vec6f],
    jacobian_cts_nzb_start: wp.array[wp.int32],
    # Outputs:
    jacobian_cts_num_nzb: wp.array[wp.int32],
    jacobian_cts_nzb_coords: wp.array2d[wp.int32],
    jacobian_cts_nzb_values: wp.array[vec6f],
    jacobian_cts_limit_nzb_offsets: wp.array[wp.int32],
):
    """
    A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.
    """
    # Retrieve the thread index as the limit index
    limit_id = wp.tid()

    # Skip if cid is greater than the total number of active limits in the model
    if limit_id >= wp.min(limits_model_num[0], limits_model_max):
        return

    # Retrieve the world index of the active limit
    world_id = limits_wid[limit_id]

    # Retrieve the limit description info
    # NOTE: *_l is used to denote a subscript for the limit index
    limit_id_l = limits_lid[limit_id]
    body_ids_l = limits_bids[limit_id]
    body_id_B_l = body_ids_l[0]
    body_id_F_l = body_ids_l[1]
    dof_l = limits_dof[limit_id]
    side_l = limits_side[limit_id]
    joint_id = limits_jid[limit_id]

    # Resolve which NZB of the dofs Jacobian corresponds to the limit's dof (on the follower)
    dof_id = dof_l - model_joints_dofs_offset[joint_id]  # Id of the dof among the joint's dof
    jac_dofs_nzb_idx = jacobian_dofs_joint_nzb_offsets[joint_id] + dof_id

    # Retrieve the relevant model info of the world
    body_index_offset = model_info_bodies_offset[world_id]
    limit_cts_offset = state_info_limit_cts_group_offset[world_id]

    # Create NZB(s)
    num_limit_nzb = 2 if body_id_B_l > -1 else 1
    jac_cts_nzb_offset_world = wp.atomic_add(jacobian_cts_num_nzb, world_id, num_limit_nzb)
    jac_cts_nzb_idx = jacobian_cts_nzb_start[world_id] + jac_cts_nzb_offset_world
    jacobian_cts_limit_nzb_offsets[limit_id] = jac_cts_nzb_idx

    # Set the constraint Jacobian block for the follower body from the actuation Jacobian block
    jacobian_cts_nzb_values[jac_cts_nzb_idx] = side_l * jacobian_dofs_nzb_values[jac_dofs_nzb_idx]
    jacobian_cts_nzb_coords[jac_cts_nzb_idx, 0] = limit_cts_offset + limit_id_l
    jacobian_cts_nzb_coords[jac_cts_nzb_idx, 1] = 6 * (body_id_F_l - body_index_offset)

    # If not the world body, set the constraint Jacobian block for the base body from the actuation Jacobian block
    if body_id_B_l > -1:
        nzb_stride = model_joints_num_dofs[joint_id]
        jacobian_cts_nzb_values[jac_cts_nzb_idx + 1] = side_l * jacobian_dofs_nzb_values[jac_dofs_nzb_idx + nzb_stride]
        jacobian_cts_nzb_coords[jac_cts_nzb_idx + 1, 0] = limit_cts_offset + limit_id_l
        jacobian_cts_nzb_coords[jac_cts_nzb_idx + 1, 1] = 6 * (body_id_B_l - body_index_offset)


@wp.kernel
def _build_contact_jacobians_dense(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    data_info_contact_cts_group_offset: wp.array[wp.int32],
    state_bodies_q: wp.array[wp.transformf],
    contacts_model_num: wp.array[wp.int32],
    contacts_model_max: wp.int32,
    contacts_wid: wp.array[wp.int32],
    contacts_cid: wp.array[wp.int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    contacts_position_A: wp.array[wp.vec3f],
    contacts_position_B: wp.array[wp.vec3f],
    contacts_frame: wp.array[wp.quatf],
    # Outputs:
    jacobian_cts_data_storage: wp.array2d[wp.float32],
):
    """
    A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.
    """
    # Retrieve the thread index as the contact index
    cid = wp.tid()

    # Skip if cid is greater than the total number of active contacts in the model
    if cid >= wp.min(contacts_model_num[0], contacts_model_max):
        return

    # Retrieve the contact index w.r.t the world
    # NOTE: k denotes a notational subscript for the
    # contact index, i.e. C_k is the k-th contact entity
    cid_k = contacts_cid[cid]

    # Retrieve the the contact-specific data
    wid = contacts_wid[cid]
    jacobian_cts_data = jacobian_cts_data_storage[wid]
    q_k = contacts_frame[cid]
    bid_AB_k = contacts_bid_AB[cid]
    r_Ac_k = contacts_position_A[cid]
    r_Bc_k = contacts_position_B[cid]

    # Retrieve the relevant model info for the world
    bio = model_info_bodies_offset[wid]
    nbd = 6 * (model_info_bodies_offset[wid + 1] - bio)
    ccgo = data_info_contact_cts_group_offset[wid]

    # Compute the contact Jacobian row offset
    cjmio = ccgo * nbd

    # Extract the individual body indices
    bid_A_k = bid_AB_k[0]
    bid_B_k = bid_AB_k[1]

    # Compute the rotation matrix from the contact frame quaternion
    R_k = wp.quat_to_matrix(q_k)  # (3 x 3)

    # Set the constraint index offset for this contact
    cio_k = 3 * cid_k

    # Compute and store the revolute Jacobian block for the follower body (subject of action)
    r_B_k = wp.transform_get_translation(state_bodies_q[bid_B_k])
    W_B_k = contact_wrench_matrix_from_points(r_Bc_k, r_B_k)
    JT_c_B_k = W_B_k @ R_k  # Action is on the follower body (B)  ; (6 x 3)
    bio_B = 6 * (bid_B_k - bio)
    for j in range(3):
        kj = cjmio + nbd * (cio_k + j) + bio_B
        for i in range(6):
            jacobian_cts_data[kj + i] = JT_c_B_k[i, j]

    # If not the world body, compute and store the revolute Jacobian block for the base body (subject of reaction)
    if bid_A_k > -1:
        r_A_k = wp.transform_get_translation(state_bodies_q[bid_A_k])
        W_A_k = contact_wrench_matrix_from_points(r_Ac_k, r_A_k)
        JT_c_A_k = -W_A_k @ R_k  # Reaction is on the base body (A)    ; (6 x 3)
        bio_A = 6 * (bid_A_k - bio)
        for j in range(3):
            kj = cjmio + nbd * (cio_k + j) + bio_A
            for i in range(6):
                jacobian_cts_data[kj + i] = JT_c_A_k[i, j]


@wp.kernel
def _build_contact_jacobians_sparse(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    state_info_contact_cts_group_offset: wp.array[wp.int32],
    state_bodies_q: wp.array[wp.transformf],
    contacts_model_num: wp.array[wp.int32],
    contacts_model_max: wp.int32,
    contacts_wid: wp.array[wp.int32],
    contacts_cid: wp.array[wp.int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    contacts_position_A: wp.array[wp.vec3f],
    contacts_position_B: wp.array[wp.vec3f],
    contacts_frame: wp.array[wp.quatf],
    jacobian_cts_nzb_start: wp.array[wp.int32],
    # Outputs:
    jacobian_cts_num_nzb: wp.array[wp.int32],
    jacobian_cts_nzb_coords: wp.array2d[wp.int32],
    jacobian_cts_nzb_values: wp.array[vec6f],
    jacobian_cts_contact_nzb_offsets: wp.array[wp.int32],
):
    """
    A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.
    """
    # Retrieve the thread index as the contact index
    contact_id = wp.tid()

    # Skip if cid is greater than the total number of active contacts in the model
    if contact_id >= wp.min(contacts_model_num[0], contacts_model_max):
        return

    # Retrieve the contact index w.r.t the world
    # NOTE: k denotes a notational subscript for the
    # contact index, i.e. C_k is the k-th contact entity
    contact_id_k = contacts_cid[contact_id]

    # Retrieve the the contact-specific data
    world_id = contacts_wid[contact_id]
    q_k = contacts_frame[contact_id]
    body_ids_k = contacts_bid_AB[contact_id]
    body_id_A_k = body_ids_k[0]
    body_id_B_k = body_ids_k[1]
    r_Ac_k = contacts_position_A[contact_id]
    r_Bc_k = contacts_position_B[contact_id]

    # Retrieve the relevant model info for the world
    body_idx_offset = model_info_bodies_offset[world_id]
    contact_cts_offset = state_info_contact_cts_group_offset[world_id]

    # Compute the rotation matrix from the contact frame quaternion
    R_k = wp.quat_to_matrix(q_k)  # (3 x 3)

    # Set the start constraint index for this contact
    cts_idx_start = 3 * contact_id_k + contact_cts_offset

    # Compute and store the revolute Jacobian block for the follower body (subject of action)
    r_B_k = wp.transform_get_translation(state_bodies_q[body_id_B_k])
    W_B_k = contact_wrench_matrix_from_points(r_Bc_k, r_B_k)
    JT_c_B_k = W_B_k @ R_k  # Action is on the follower body (B)  ; (6 x 3)
    body_idx_offset_B = 6 * (body_id_B_k - body_idx_offset)
    num_contact_nzb = 6 if body_id_A_k > -1 else 3
    # Allocate non-zero blocks in the Jacobian by incrementing the number of NZB
    jac_cts_nzb_offset_world = wp.atomic_add(jacobian_cts_num_nzb, world_id, num_contact_nzb)
    jac_cts_nzb_offset = jacobian_cts_nzb_start[world_id] + jac_cts_nzb_offset_world
    jacobian_cts_contact_nzb_offsets[contact_id] = jac_cts_nzb_offset
    # Store 6x3 Jacobian block as three separate 6x1 blocks
    for j in range(3):
        jacobian_cts_nzb_values[jac_cts_nzb_offset + j] = JT_c_B_k[:, j]
        jacobian_cts_nzb_coords[jac_cts_nzb_offset + j, 0] = cts_idx_start + j
        jacobian_cts_nzb_coords[jac_cts_nzb_offset + j, 1] = body_idx_offset_B

    # If not the world body, compute and store the revolute Jacobian block for the base body (subject of reaction)
    if body_id_A_k > -1:
        r_A_k = wp.transform_get_translation(state_bodies_q[body_id_A_k])
        W_A_k = contact_wrench_matrix_from_points(r_Ac_k, r_A_k)
        JT_c_A_k = -W_A_k @ R_k  # Reaction is on the base body (A)    ; (6 x 3)
        body_idx_offset_A = 6 * (body_id_A_k - body_idx_offset)
        # Store 6x3 Jacobian block as three separate 6x1 blocks
        for j in range(3):
            jacobian_cts_nzb_values[jac_cts_nzb_offset + 3 + j] = JT_c_A_k[:, j]
            jacobian_cts_nzb_coords[jac_cts_nzb_offset + 3 + j, 0] = cts_idx_start + j
            jacobian_cts_nzb_coords[jac_cts_nzb_offset + 3 + j, 1] = body_idx_offset_A


@wp.func
def store_col_major_jacobian_block(
    nzb_id: wp.int32,
    row_id: wp.int32,
    col_id: wp.int32,
    block: mat66f,
    nzb_coords: wp.array2d[wp.int32],
    nzb_values: wp.array[wp.types.matrix(shape=(6, 1), dtype=wp.float32)],
):
    for i in range(6):
        nzb_id_i = nzb_id + i
        nzb_coords[nzb_id_i, 0] = row_id
        nzb_coords[nzb_id_i, 1] = col_id + i
        for j in range(6):
            nzb_values[nzb_id_i][j, 0] = block[j, i]


@wp.func
def _gather_joint_col_major_column(
    num_cts: wp.int32,
    nzb_start_rm: wp.int32,
    column: wp.int32,
    block_row_init: wp.int32,
    row_major_values: wp.array[vec6f],
) -> mat61f:
    """Gather one body column of a joint constraint group from row-major vec6f blocks."""
    block = mat61f()
    for i in range(num_cts):
        block[block_row_init + i, 0] = row_major_values[nzb_start_rm + i][column]
    return block


@wp.kernel
def _update_col_major_joint_jacobians(
    # Inputs
    model_joints_num_dynamic_cts: wp.array[wp.int32],
    model_joints_num_kinematic_cts: wp.array[wp.int32],
    model_joints_num_friction_cts: wp.array[wp.int32],
    model_joints_num_effort_cts: wp.array[wp.int32],
    model_joints_bid_B: wp.array[wp.int32],
    jac_cts_row_major_joint_nzb_offsets: wp.array[wp.int32],
    jac_cts_row_major_nzb_coords: wp.array2d[wp.int32],
    jac_cts_row_major_nzb_values: wp.array[vec6f],
    jac_cts_col_major_joint_nzb_offsets: wp.array[wp.int32],
    # Outputs
    jac_cts_col_major_nzb_values: wp.array[wp.types.matrix(shape=(6, 1), dtype=wp.float32)],
):
    """
    A kernel to compute the Jacobians (constraints and actuated DoFs) for the joints in a model.

    One thread per (joint, body side, column) writes each 6x1 column-major block once.
    """
    jid, slot = wp.tid()
    side = slot // 6
    column = slot - 6 * side

    bid_B = model_joints_bid_B[jid]
    has_base_body = bid_B > -1
    if side == 1 and not has_base_body:
        return
    rm_advance = 2 if has_base_body else 1
    cm_advance = 12 if has_base_body else 6

    nzb_start_rm_j = jac_cts_row_major_joint_nzb_offsets[jid]
    nzb_offset_cm = jac_cts_col_major_joint_nzb_offsets[jid]

    for group in range(4):
        num_cts = model_joints_num_kinematic_cts[jid]
        if group == 0:
            num_cts = model_joints_num_dynamic_cts[jid]
        elif group == 2:
            num_cts = model_joints_num_friction_cts[jid]
        elif group == 3:
            num_cts = model_joints_num_effort_cts[jid]
        if num_cts > 0:
            # Shift the block upwards so partially filled 6x6 blocks stay inside the matrix.
            row_init = jac_cts_row_major_nzb_coords[nzb_start_rm_j, 0]
            block_row_init = min(6 - num_cts, row_init)
            jac_cts_col_major_nzb_values[nzb_offset_cm + 6 * side + column] = _gather_joint_col_major_column(
                num_cts,
                nzb_start_rm_j + side * num_cts,
                column,
                block_row_init,
                jac_cts_row_major_nzb_values,
            )
            nzb_start_rm_j += num_cts * rm_advance
        if num_cts > 0 or group == 1:
            # The kinematic group always occupies a column block, even when empty.
            nzb_offset_cm += cm_advance


@wp.kernel
def _update_col_major_limit_jacobians(
    # Inputs
    limits_model_num: wp.array[wp.int32],
    limits_model_max: wp.int32,
    limits_wid: wp.array[wp.int32],
    limits_bids: wp.array[wp.vec2i],
    jac_cts_row_major_limit_nzb_offsets: wp.array[wp.int32],
    jac_cts_row_major_nzb_coords: wp.array2d[wp.int32],
    jac_cts_row_major_nzb_values: wp.array[vec6f],
    jac_cts_col_major_nzb_start: wp.array[wp.int32],
    # Outputs
    jac_cts_col_major_num_nzb: wp.array[wp.int32],
    jac_cts_col_major_nzb_coords: wp.array2d[wp.int32],
    jac_cts_col_major_nzb_values: wp.array[wp.types.matrix(shape=(6, 1), dtype=wp.float32)],
):
    """
    A kernel to assemble the limit constraint Jacobian in a model.
    """

    # Retrieve the thread index as the limit index
    limit_id = wp.tid()

    # Skip if cid is greater than the total number of active limits in the model
    if limit_id >= wp.min(limits_model_num[0], limits_model_max):
        return

    # Retrieve the world index of the active limit
    world_id = limits_wid[limit_id]

    # Retrieve the limit description info
    # NOTE: *_l is used to denote a subscript for the limit index
    body_ids_l = limits_bids[limit_id]
    body_id_B_l = body_ids_l[0]

    # Set the constraint Jacobian block for the follower body from the actuation Jacobian block
    num_limit_nzb = 12 if body_id_B_l > -1 else 6
    nzb_offset_cm = wp.atomic_add(jac_cts_col_major_num_nzb, world_id, num_limit_nzb)

    # Retrieve the Jacobian data
    nzb_start_rm_l = jac_cts_row_major_limit_nzb_offsets[limit_id]
    nzb_row_init = jac_cts_row_major_nzb_coords[nzb_start_rm_l, 0]
    nzb_col_init_F = jac_cts_row_major_nzb_coords[nzb_start_rm_l, 1]

    nzb_start_cm = jac_cts_col_major_nzb_start[world_id]

    # Offset the Jacobian rows within the 6x6 block to avoid exceeding matrix dimensions.
    # Since we might not fill the full 6x6 block with Jacobian entries, shifting the block upwards
    # and filling the bottom part will prevent the block lying outside the matrix dimensions.
    # We additional guard against the case where the shift would push the block above the start of
    # the matrix by taking the minimum of the full shift and `nzb_row_init`.
    block_row_init = min(5, nzb_row_init)
    nzb_row_init -= block_row_init

    block_F = mat66f(0.0)
    block_F[block_row_init] = jac_cts_row_major_nzb_values[nzb_start_rm_l]

    store_col_major_jacobian_block(
        nzb_start_cm + nzb_offset_cm,
        nzb_row_init,
        nzb_col_init_F,
        block_F,
        jac_cts_col_major_nzb_coords,
        jac_cts_col_major_nzb_values,
    )

    if body_id_B_l > -1:
        nzb_col_init_B = jac_cts_row_major_nzb_coords[nzb_start_rm_l + 1, 1]

        block_B = mat66f(0.0)
        block_B[block_row_init] = jac_cts_row_major_nzb_values[nzb_start_rm_l + 1]

        store_col_major_jacobian_block(
            nzb_start_cm + nzb_offset_cm + 6,
            nzb_row_init,
            nzb_col_init_B,
            block_B,
            jac_cts_col_major_nzb_coords,
            jac_cts_col_major_nzb_values,
        )


@wp.kernel
def _update_col_major_contact_jacobians(
    # Inputs:
    contacts_model_num: wp.array[wp.int32],
    contacts_model_max: wp.int32,
    contacts_wid: wp.array[wp.int32],
    contacts_bid_AB: wp.array[wp.vec2i],
    jac_cts_row_major_contact_nzb_offsets: wp.array[wp.int32],
    jac_cts_row_major_nzb_coords: wp.array2d[wp.int32],
    jac_cts_row_major_nzb_values: wp.array[vec6f],
    jac_cts_col_major_nzb_start: wp.array[wp.int32],
    # Outputs
    jac_cts_col_major_num_nzb: wp.array[wp.int32],
    jac_cts_col_major_nzb_coords: wp.array2d[wp.int32],
    jac_cts_col_major_nzb_values: wp.array[wp.types.matrix(shape=(6, 1), dtype=wp.float32)],
):
    """
    A kernel to assemble the contact constraint Jacobian in a model.
    """

    # Retrieve the thread index as the contact index
    contact_id = wp.tid()

    # Skip if cid is greater than the total number of active contacts in the model
    if contact_id >= wp.min(contacts_model_num[0], contacts_model_max):
        return

    # Retrieve the the contact-specific data
    world_id = contacts_wid[contact_id]
    body_ids_k = contacts_bid_AB[contact_id]
    body_id_A_k = body_ids_k[0]

    # Set the constraint Jacobian block for the follower body from the actuation Jacobian block
    num_contact_nzb = 12 if body_id_A_k > -1 else 6
    nzb_offset_cm = wp.atomic_add(jac_cts_col_major_num_nzb, world_id, num_contact_nzb)

    # Retrieve the Jacobian data
    nzb_start_rm_c = jac_cts_row_major_contact_nzb_offsets[contact_id]
    nzb_row_init = jac_cts_row_major_nzb_coords[nzb_start_rm_c, 0]
    nzb_col_init_F = jac_cts_row_major_nzb_coords[nzb_start_rm_c, 1]

    nzb_start_cm = jac_cts_col_major_nzb_start[world_id]

    # Offset the Jacobian rows within the 6x6 block to avoid exceeding matrix dimensions.
    # Since we might not fill the full 6x6 block with Jacobian entries, shifting the block upwards
    # and filling the bottom part will prevent the block lying outside the matrix dimensions.
    # We additional guard against the case where the shift would push the block above the start of
    # the matrix by taking the minimum of the full shift and `nzb_row_init`.
    block_row_init = min(3, nzb_row_init)
    nzb_row_init -= block_row_init

    block_F = mat66f(0.0)
    for i in range(3):
        block_F[block_row_init + i] = jac_cts_row_major_nzb_values[nzb_start_rm_c + i]

    store_col_major_jacobian_block(
        nzb_start_cm + nzb_offset_cm,
        nzb_row_init,
        nzb_col_init_F,
        block_F,
        jac_cts_col_major_nzb_coords,
        jac_cts_col_major_nzb_values,
    )

    if body_id_A_k > -1:
        nzb_col_init_B = jac_cts_row_major_nzb_coords[nzb_start_rm_c + 3, 1]

        block_B = mat66f(0.0)
        for i in range(3):
            block_B[block_row_init + i] = jac_cts_row_major_nzb_values[nzb_start_rm_c + 3 + i]

        store_col_major_jacobian_block(
            nzb_start_cm + nzb_offset_cm + 6,
            nzb_row_init,
            nzb_col_init_B,
            block_B,
            jac_cts_col_major_nzb_coords,
            jac_cts_col_major_nzb_values,
        )


###
# Types
###


class DenseSystemJacobiansData:
    """
    Container to hold time-varying Jacobians of the system.
    """

    def __init__(self):
        ###
        # Constraint Jacobian
        ###

        self.J_cts_data: wp.array2d[wp.float32] | None = None
        """Constraint Jacobian blocks stored in one aligned row per world."""

        ###
        # DoFs Jacobian
        ###

        self.J_dofs_data: wp.array2d[wp.float32] | None = None
        """DoF Jacobian blocks stored in one aligned row per world."""


###
# Interfaces
###


class DenseSystemJacobians:
    """
    Container to hold time-varying Jacobians of the system.
    """

    def __init__(
        self,
        model: ModelKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        """
        Creates a :class:`DenseSystemJacobians` container and allocates the Jacobian data if a model is provided.

        Each world has one aligned row in the constraint and DoF buffers. Constraint rows
        contain joint, limit, and contact blocks in that order; unused capacity is padding.

        Args:
            model: The model container describing the system structure and properties, used
                to allocate the Jacobian data and compute the matrix block sizes and index offsets.
            limits: The limits container describing the active limits in the system, used
                to compute the matrix block sizes and index offsets if provided.
            contacts: The contacts container describing the active contacts in the system,
                used to compute the matrix block sizes and index offsets if provided.
        """
        # Declare and initialize the Jacobian data container
        self._data = DenseSystemJacobiansData()

        # If a model is provided, allocate the Jacobians data
        if model is not None:
            self.finalize(model=model, limits=limits, contacts=contacts)

    @property
    def data(self) -> DenseSystemJacobiansData:
        """
        Returns the internal data container holding the Jacobians data.
        """
        return self._data

    def finalize(
        self,
        model: ModelKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        # Ensure the model container is valid
        if model is None:
            raise ValueError("`model` is required but got `None`.")
        else:
            if not isinstance(model, ModelKamino):
                raise TypeError(f"`model` is required to be of type `ModelKamino` but got {type(model)}.")

        # Ensure the limits container is valid
        if limits is not None:
            if not isinstance(limits, LimitsKamino):
                raise TypeError(f"`limits` is required to be of type `LimitsKamino` but got {type(limits)}.")

        # Ensure the contacts container is valid
        if contacts is not None:
            if not isinstance(contacts, ContactsKamino):
                raise TypeError(f"`contacts` is required to be of type `ContactsKamino` but got {type(contacts)}.")

        # Extract the constraint and DoF sizes of each world
        nw = model.info.num_worlds
        nbd = model.info.num_body_dofs.numpy().tolist()
        njc = model.info.num_joint_bilateral_cts.numpy().tolist()
        nbc = model.info.num_joint_bounded_cts.numpy().tolist()
        njd = model.info.num_joint_dofs.numpy().tolist()
        maxnl = limits.world_max_limits_host if limits and limits.model_max_limits_host > 0 else [0] * nw
        maxnc = contacts.world_max_contacts_host if contacts and contacts.model_max_contacts_host > 0 else [0] * nw
        maxncts = [njc[w] + nbc[w] + maxnl[w] + 3 * maxnc[w] for w in range(nw)]

        # Compute the sizes of the Jacobian matrix data for each world
        J_cts_sizes = [maxncts[i] * nbd[i] for i in range(nw)]
        J_dofs_sizes = [njd[i] * nbd[i] for i in range(nw)]

        J_cts_shape = dense_matrix_layout(J_cts_sizes)
        J_dofs_shape = dense_matrix_layout(J_dofs_sizes)
        validate_dense_matrix_shape(J_cts_shape, wp.float32)
        validate_dense_matrix_shape(J_dofs_shape, wp.float32)
        self._max_J_cts_size = max(J_cts_sizes, default=0)
        self._max_J_dofs_size = max(J_dofs_sizes, default=0)

        # Use the model's device
        device = model.device

        # Allocate the Jacobian arrays
        with wp.ScopedDevice(device):
            self._data.J_cts_data = wp.zeros(shape=J_cts_shape, dtype=wp.float32)
            self._data.J_dofs_data = wp.zeros(shape=J_dofs_shape, dtype=wp.float32)

    def build(
        self,
        model: ModelKamino,
        data: DataKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        reset_to_zero: bool = True,
    ):
        """
        Builds the system DoF and constraint Jacobians for the given
        data of the provided model, data, limits and contacts containers.

        Args:
            model: The model container describing the system structure
                and properties, used to compute the Jacobians.
            data: The data container describing the time-varying state
                of the system, used to compute the Jacobians.
            limits: The limits container describing the active limits in the system,
                used to compute the limit constraint Jacobians if provided.
            contacts: The contacts container describing the active contacts in the system,
                used to compute the contact constraint Jacobians if provided.
            reset_to_zero: Whether to reset the Jacobian values to zero before building.
                If false, entries not written by the builders retain their previous values.
                Defaults to `True`.
        """
        # Clear the active rows before rebuilding the Jacobians.
        if reset_to_zero:
            zero_dense_blocks(
                self._data.J_cts_data,
                data.info.num_total_cts,
                model.info.num_body_dofs,
                self._max_J_cts_size,
            )
            zero_dense_blocks(
                self._data.J_dofs_data,
                model.info.num_joint_dofs,
                model.info.num_body_dofs,
                self._max_J_dofs_size,
            )

        # Build the joint constraints and actuation Jacobians
        if model.size.sum_of_num_joints > 0:
            has_d6 = model.joints.d6_axes.shape[0] > 0
            wp.launch(
                _build_joint_jacobians_dense[has_d6],
                dim=model.size.sum_of_num_joints,
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    model.info.joint_dofs_offset,
                    model.info.joint_dynamic_cts_offset,
                    model.info.joint_kinematic_cts_offset,
                    model.info.joint_friction_cts_offset,
                    model.info.joint_effort_cts_offset,
                    model.info.joint_dynamic_cts_group_offset,
                    model.info.joint_kinematic_cts_group_offset,
                    model.info.joint_friction_cts_group_offset,
                    model.info.joint_effort_cts_group_offset,
                    model.joints.wid,
                    model.joints.dof_type,
                    model.joints.coords_offset,
                    model.joints.dofs_offset,
                    model.joints.num_dynamic_cts,
                    model.joints.num_kinematic_cts,
                    model.joints.num_friction_cts,
                    model.joints.num_effort_cts,
                    model.joints.dynamic_cts_offset,
                    model.joints.kinematic_cts_offset,
                    model.joints.friction_cts_offset,
                    model.joints.effort_cts_offset,
                    model.joints.dynamic_cts_axis,
                    model.joints.friction_cts_axis,
                    model.joints.effort_cts_axis,
                    model.joints.bid_B,
                    model.joints.bid_F,
                    model.joints.X_Bj,
                    model.joints.X_Fj,
                    model.joints.F_r_Fj,
                    model.joints.d6_axes,
                    data.joints.p_j,
                    data.bodies.q_i,
                    data.joints.q_j,
                    # Outputs:
                    self._data.J_cts_data,
                    self._data.J_dofs_data,
                ],
                device=model.device,
            )

        # Build the limit constraints Jacobians if a limits data container is provided
        if limits is not None and limits.model_max_limits_host > 0:
            wp.launch(
                _build_limit_jacobians_dense,
                dim=limits.model_max_limits_host,
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    model.info.joint_dofs_offset,
                    data.info.limit_cts_group_offset,
                    limits.model_active_limits,
                    limits.model_max_limits_host,
                    limits.wid,
                    limits.lid,
                    limits.bids,
                    limits.dof,
                    limits.side,
                    self._data.J_dofs_data,
                    # Outputs:
                    self._data.J_cts_data,
                ],
                device=model.device,
            )

        # Build the contact constraints Jacobians if a contacts data container is provided
        if contacts is not None and contacts.model_max_contacts_host > 0:
            wp.launch(
                _build_contact_jacobians_dense,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    data.info.contact_cts_group_offset,
                    data.bodies.q_i,
                    contacts.model_active_contacts,
                    contacts.model_max_contacts_host,
                    contacts.wid,
                    contacts.cid,
                    contacts.bid_AB,
                    contacts.position_A,
                    contacts.position_B,
                    contacts.frame,
                    # Outputs:
                    self._data.J_cts_data,
                ],
                device=model.device,
            )


class SparseSystemJacobians:
    """
    Container to hold time-varying Jacobians of the system in block-sparse format.
    """

    def __init__(
        self,
        model: ModelKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        """
        Creates a :class:`SparseSystemJacobians` container and allocates the Jacobian data if a model is provided.

        Args:
            model: The model container describing the system structure and properties, used
                to allocate the Jacobian data and compute the non-zero block coordinates.
            limits: The limits container describing the active limits in the system, used to
                compute the non-zero block coordinates of the limit constraint Jacobian.
            contacts: The contacts container describing the active contacts in the system, used to
                compute the non-zero block coordinates of the contact constraint Jacobian.
        """
        # Declare and initialize the Jacobian data containers
        self._J_cts: BlockSparseLinearOperators[wp.float32, wp.int32] | None = None
        self._J_dofs: BlockSparseLinearOperators[wp.float32, wp.int32] | None = None

        # Global offsets of the first non-zero block of each joint, limit, and contact in the cts and dofs Jacobians
        self._J_cts_joint_nzb_offsets: wp.array[wp.int32] | None = None
        self._J_cts_limit_nzb_offsets: wp.array[wp.int32] | None = None
        self._J_cts_contact_nzb_offsets: wp.array[wp.int32] | None = None
        self._J_dofs_joint_nzb_offsets: wp.array[wp.int32] | None = None

        self._J_cts_bounded_nzb_offsets: wp.array[wp.vec2i] | None = None

        # Lists of number of non-zero blocks in each world connected to joint constraints
        self._J_cts_num_joint_nzb: wp.array[wp.int32] | None = None

        # If a model is provided, allocate the Jacobians data
        if model is not None:
            self.finalize(model=model, limits=limits, contacts=contacts)

    def finalize(
        self,
        model: ModelKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        """
        Finalizes the Jacobian data by allocating the Jacobian arrays and computing the non-zero block coordinates
        for each world, joint, limit, and contact based on the provided model, limits, and contacts containers.

        Args:
            model: The model container describing the system structure and properties, used
                to allocate the Jacobian data and compute the non-zero block coordinates.
            limits: The limits container describing the active limits in the system, used to
                compute the non-zero block coordinates of the limit constraint Jacobian.
            contacts: The contacts container describing the active contacts in the system, used to
                compute the non-zero block coordinates of the contact constraint Jacobian.
            device: The device on which to allocate the Jacobian data.
                If `None`, the Jacobian data will be allocated on same device as the model.
        """

        # Ensure the model container is valid
        if model is None:
            raise ValueError("`model` is required but got `None`.")
        else:
            if not isinstance(model, ModelKamino):
                raise TypeError(f"`model` is required to be of type `ModelKamino` but got {type(model)}.")

        # Ensure the limits container is valid
        if limits is not None:
            if not isinstance(limits, LimitsKamino):
                raise TypeError(f"`limits` is required to be of type `LimitsKamino` but got {type(limits)}.")

        # Ensure the contacts container is valid
        if contacts is not None:
            if not isinstance(contacts, ContactsKamino):
                raise TypeError(f"`contacts` is required to be of type `ContactsKamino` but got {type(contacts)}.")

        # Extract the constraint and DoF sizes of each world
        num_worlds = model.info.num_worlds
        num_body_dofs = model.info.num_body_dofs.numpy()
        num_bilateral_joint_cts = model.info.num_joint_bilateral_cts.numpy()
        num_bounded_joint_cts = model.info.num_joint_bounded_cts.numpy()
        num_joint_dofs = model.info.num_joint_dofs.numpy()
        max_num_limits = np.asarray(
            limits.world_max_limits_host if limits and limits.model_max_limits_host > 0 else [0] * num_worlds
        )
        max_num_contacts = np.asarray(
            contacts.world_max_contacts_host if contacts and contacts.model_max_contacts_host > 0 else [0] * num_worlds
        )
        if max_num_limits.shape != (num_worlds,):
            raise ValueError(
                f"`limits` holds the capacities of {max_num_limits.size} worlds, but the model has {num_worlds}."
            )
        if max_num_contacts.shape != (num_worlds,):
            raise ValueError(
                f"`contacts` holds the capacities of {max_num_contacts.size} worlds, but the model has {num_worlds}."
            )
        max_num_constraints = num_bilateral_joint_cts + num_bounded_joint_cts + max_num_limits + 3 * max_num_contacts

        # Compute the number of non-zero blocks required for each Jacobian matrix, as well as the
        # per-joint and per-dof offsets, and nzb coordinates. The joint `dofs_offset` array
        # ends with the model-wide total, which is dropped here.
        num_joints = model.size.sum_of_num_joints
        joint_wid = model.joints.wid.numpy()
        joint_bid_B = model.joints.bid_B.numpy()
        joint_bid_F = model.joints.bid_F.numpy()
        joint_num_bilateral_cts = model.joints.num_bilateral_cts.numpy()
        joint_num_kinematic_cts = model.joints.num_kinematic_cts.numpy()
        joint_num_dynamic_cts = model.joints.num_dynamic_cts.numpy()
        joint_num_bounded_cts = model.joints.num_bounded_cts.numpy()
        joint_num_friction_cts = model.joints.num_friction_cts.numpy()
        joint_num_effort_cts = model.joints.num_effort_cts.numpy()
        joint_num_dofs = model.joints.num_dofs.numpy()
        joint_q_j_min = model.joints.q_j_min.numpy()
        joint_q_j_max = model.joints.q_j_max.numpy()
        joint_dynamic_cts_offset_total_cts = model.joints.dynamic_cts_offset_total_cts.numpy()
        joint_kinematic_cts_offset_total_cts = model.joints.kinematic_cts_offset_total_cts.numpy()
        joint_friction_cts_offset_total_cts = model.joints.friction_cts_offset_total_cts.numpy()
        joint_effort_cts_offset_total_cts = model.joints.effort_cts_offset_total_cts.numpy()
        world_cts_offset = model.info.total_cts_offset.numpy()
        # World bounded rows group friction before effort; sparse blocks are grouped per joint.
        bounded_row_base = (
            model.info.joint_bounded_cts_offset.numpy()[joint_wid]
            - world_cts_offset[joint_wid]
            - num_bilateral_joint_cts[joint_wid]
        )
        joint_dofs_offset = model.joints.dofs_offset.numpy()[:num_joints]
        world_dofs_offset = model.info.joint_dofs_offset.numpy()
        bodies_offset = model.info.bodies_offset.numpy()
        is_binary = joint_bid_B > -1
        num_adjacent_bodies = np.where(is_binary, 2, 1)
        joint_cts_nzb_counts = num_adjacent_bodies * (joint_num_bilateral_cts + joint_num_bounded_cts)
        joint_dofs_nzb_counts = num_adjacent_bodies * joint_num_dofs

        # Count the joint blocks of each world
        J_cts_nnzb_min = np.zeros(num_worlds, dtype=np.int64)
        J_dofs_nnzb = np.zeros(num_worlds, dtype=np.int64)
        np.add.at(J_cts_nnzb_min, joint_wid, joint_cts_nzb_counts)
        np.add.at(J_dofs_nnzb, joint_wid, joint_dofs_nzb_counts)
        J_cts_nnzb_max = J_cts_nnzb_min.copy()

        # Add the maximum possible limit blocks. Joint DoFs are contiguous in joint order.
        dof_joint_ids, _ = _expand_joint_indices(joint_num_dofs)
        dof_world_ids = joint_wid[dof_joint_ids]
        dof_block_counts = num_adjacent_bodies[dof_joint_ids]
        limited_dofs = (joint_q_j_min > float(FLOAT32_MIN)) | (joint_q_j_max < float(FLOAT32_MAX))
        limited_dofs &= max_num_limits[dof_world_ids] > 0
        np.add.at(
            J_cts_nnzb_max,
            dof_world_ids[limited_dofs],
            dof_block_counts[limited_dofs],
        )

        # Add non-zero blocks for contacts
        # TODO: Use the candidate geom-pair info to compute maximum possible contact constraint blocks more accurately
        if contacts is not None and contacts.model_max_contacts_host > 0:
            J_cts_nnzb_max += 2 * 3 * max_num_contacts

        # Joints are grouped by world; include each preceding world's reserved block capacity.
        J_cts_joint_nzb_offsets = (
            prefix_offsets(joint_cts_nzb_counts)[:-1]
            - prefix_offsets(J_cts_nnzb_min)[joint_wid]
            + prefix_offsets(J_cts_nnzb_max)[joint_wid]
        )
        J_dofs_joint_nzb_offsets = prefix_offsets(joint_dofs_nzb_counts)[:-1]

        # Reserve capacity for joint, limit, and contact blocks.
        J_cts_nzb_row = np.zeros(int(J_cts_nnzb_max.sum()), dtype=np.int64)
        J_cts_nzb_col = np.zeros(int(J_cts_nnzb_max.sum()), dtype=np.int64)
        J_dofs_nzb_row = np.zeros(int(J_dofs_nnzb.sum()), dtype=np.int64)
        J_dofs_nzb_col = np.zeros(int(J_dofs_nnzb.sum()), dtype=np.int64)
        J_cts_bounded_nzb_offsets_F = np.full(model.size.sum_of_num_bounded_joint_cts, -1, dtype=np.int64)
        J_cts_bounded_nzb_offsets_B = np.full(model.size.sum_of_num_bounded_joint_cts, -1, dtype=np.int64)
        joint_col_F = 6 * (joint_bid_F - bodies_offset[joint_wid])
        joint_col_B = 6 * (joint_bid_B - bodies_offset[joint_wid])
        # Per-joint blocks must remain dynamic, kinematic, friction, effort, with F before B in each group.
        constraint_groups = {
            "dynamic": (joint_num_dynamic_cts, joint_dynamic_cts_offset_total_cts),
            "kinematic": (joint_num_kinematic_cts, joint_kinematic_cts_offset_total_cts),
            "friction": (joint_num_friction_cts, joint_friction_cts_offset_total_cts),
            "effort": (joint_num_effort_cts, joint_effort_cts_offset_total_cts),
        }
        group_nzb_offsets = J_cts_joint_nzb_offsets.copy()
        for group_name, (row_counts, row_offsets) in constraint_groups.items():
            _fill_joint_nzb_coordinates(
                J_cts_nzb_row,
                J_cts_nzb_col,
                row_counts,
                row_offsets - world_cts_offset[joint_wid],
                group_nzb_offsets,
                num_adjacent_bodies,
                joint_col_F,
                joint_col_B,
            )
            if group_name in ("friction", "effort"):
                joint_ids, local_ids = _expand_joint_indices(row_counts)
                bounded_rows = bounded_row_base[joint_ids] + row_offsets[joint_ids] + local_ids
                J_cts_bounded_nzb_offsets_F[bounded_rows] = group_nzb_offsets[joint_ids] + local_ids
                binary_rows = is_binary[joint_ids]
                J_cts_bounded_nzb_offsets_B[bounded_rows[binary_rows]] = (
                    J_cts_bounded_nzb_offsets_F[bounded_rows[binary_rows]] + row_counts[joint_ids[binary_rows]]
                )
            group_nzb_offsets += num_adjacent_bodies * row_counts

        _fill_joint_nzb_coordinates(
            J_dofs_nzb_row,
            J_dofs_nzb_col,
            joint_num_dofs,
            joint_dofs_offset - world_dofs_offset[joint_wid],
            J_dofs_joint_nzb_offsets,
            num_adjacent_bodies,
            joint_col_F,
            joint_col_B,
        )

        # Compute the sizes of the Jacobian matrix data for each world
        J_cts_dims_max = list(zip(max_num_constraints.tolist(), num_body_dofs.tolist(), strict=True))
        J_dofs_dims = list(zip(num_joint_dofs.tolist(), num_body_dofs.tolist(), strict=True))

        # Use the model's device
        device = model.device

        # Allocate the block-sparse linear-operator data to represent each system Jacobian
        with wp.ScopedDevice(device):
            # First allocate the geometric constraint Jacobian
            bsm_cts: BlockSparseMatrices[wp.float32, wp.int32, vec6f] = BlockSparseMatrices(
                num_matrices=num_worlds,
                nzb_dtype=BlockDType[wp.float32](dtype=wp.float32, shape=(6,)),
                device=device,
            )
            bsm_cts.finalize(max_dims=J_cts_dims_max, capacities=J_cts_nnzb_max.tolist())
            self._J_cts = BlockSparseLinearOperators[wp.float32, wp.int32](bsm=bsm_cts)

            # Then allocate the geometric DoFs Jacobian
            bsm_dofs: BlockSparseMatrices[wp.float32, wp.int32, vec6f] = BlockSparseMatrices(
                num_matrices=num_worlds,
                nzb_dtype=BlockDType[wp.float32](dtype=wp.float32, shape=(6,)),
                device=device,
            )
            bsm_dofs.finalize(max_dims=J_dofs_dims, capacities=J_dofs_nnzb.tolist())
            self._J_dofs = BlockSparseLinearOperators[wp.float32, wp.int32](bsm=bsm_dofs)

            # Set all constant values into BSMs (corresponding to joint dofs/cts)
            if bsm_cts.max_of_max_dims[0] * bsm_cts.max_of_max_dims[1] > 0:
                assign_to_warp_int32_array(bsm_cts.nzb_row, J_cts_nzb_row)
                assign_to_warp_int32_array(bsm_cts.nzb_col, J_cts_nzb_col)
                assign_to_warp_int32_array(bsm_cts.num_cols, num_body_dofs)
            if bsm_dofs.max_of_max_dims[0] * bsm_dofs.max_of_max_dims[1] > 0:
                assign_to_warp_int32_array(bsm_dofs.nzb_row, J_dofs_nzb_row)
                assign_to_warp_int32_array(bsm_dofs.nzb_col, J_dofs_nzb_col)
                assign_to_warp_int32_array(bsm_dofs.num_rows, num_joint_dofs)
                assign_to_warp_int32_array(bsm_dofs.num_cols, num_body_dofs)
                assign_to_warp_int32_array(bsm_dofs.num_nzb, J_dofs_nnzb)

            # Create/move precomputed helper arrays to device
            self._J_cts_joint_nzb_offsets = to_warp_int32_array(J_cts_joint_nzb_offsets, device=device)
            self._J_cts_limit_nzb_offsets = wp.zeros(
                shape=(model.size.sum_of_max_limits,), dtype=wp.int32, device=device
            )
            self._J_cts_contact_nzb_offsets = wp.zeros(
                shape=(model.size.sum_of_max_contacts,), dtype=wp.int32, device=device
            )
            self._J_dofs_joint_nzb_offsets = to_warp_int32_array(J_dofs_joint_nzb_offsets, device=device)
            self._J_cts_num_joint_nzb = to_warp_int32_array(J_cts_nnzb_min, device=device)
            bounded_nzb_offsets = np.stack(
                [
                    np.asarray(J_cts_bounded_nzb_offsets_F, dtype=np.int32),
                    np.asarray(J_cts_bounded_nzb_offsets_B, dtype=np.int32),
                ],
                axis=-1,
            )
            self._J_cts_bounded_nzb_offsets = wp.array(bounded_nzb_offsets, dtype=wp.vec2i, device=device)

    @property
    def joint_constraint_nzb_count(self) -> wp.array[wp.int32]:
        """Number of joint-constraint blocks in each world."""
        return self._J_cts_num_joint_nzb

    @property
    def limit_constraint_nzb_offsets(self) -> wp.array[wp.int32]:
        """Global sparse-block offsets for each limit constraint."""
        return self._J_cts_limit_nzb_offsets

    @property
    def contact_constraint_nzb_offsets(self) -> wp.array[wp.int32]:
        """Global sparse-block offsets for each contact constraint."""
        return self._J_cts_contact_nzb_offsets

    @property
    def bounded_constraint_nzb_offsets(self) -> wp.array[wp.vec2i]:
        """Global sparse-block offsets for each bounded-multiplier joint row.

        Entry ``x`` is body F's block offset, ``y`` is body B's (``-1`` for unary joints).
        Unlike limit/contact offsets, this topology is static and computed once in
        :meth:`finalize`.
        """
        return self._J_cts_bounded_nzb_offsets

    def build(
        self,
        model: ModelKamino,
        data: DataKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        reset_to_zero: bool = True,
    ):
        """
        Builds the system DoF and constraint Jacobians for the given
        data of the provided model, data, limits and contacts containers.

        Args:
            model: The model containing the system's kinematic structure.
            data: The data container holding the time-varying state of the system.
            limits: LimitsKamino data container for joint-limit constraints. Needs to
                be provided if the Jacobian also has limit constraints.
            contacts: Contacts data container for contact constraints. Needs to
                be provided if the Jacobian also has contact constraints.
            reset_to_zero: Whether to reset the Jacobian values to zero before building.
                If false, the Jacobian values will be accumulated onto existing values.
                Defaults to `True`.

        """
        # Ensure the Jacobians have been finalized
        if self._J_cts is None or self._J_dofs is None:
            raise RuntimeError("SparseSystemJacobians.build() called before finalize().")

        jacobian_cts = self._J_cts.bsm
        jacobian_dofs = self._J_dofs.bsm

        # Optionally reset the Jacobian array data to zero
        if reset_to_zero:
            jacobian_cts.zero()
            jacobian_dofs.zero()

        # Compute active rows of constraints Jacobian
        # TODO: Compute num_nzb and offsets for limit and contact entries to avoid atomic_add in those kernels
        wp.launch(
            _configure_jacobians_sparse,
            dim=model.size.num_worlds,
            inputs=[
                # Inputs:
                model.info.num_joint_bilateral_cts,
                model.info.num_joint_bounded_cts,
                data.info.num_limits,
                data.info.num_contacts,
                # Outputs:
                jacobian_cts.num_rows,
            ],
            device=model.device,
        )

        # Build the joint constraints and actuation Jacobians
        if model.size.sum_of_num_joints > 0:
            has_d6 = model.joints.d6_axes.shape[0] > 0
            wp.launch(
                _build_joint_jacobians_sparse[has_d6],
                dim=model.size.sum_of_num_joints,
                inputs=[
                    # Inputs:
                    model.joints.dof_type,
                    model.joints.coords_offset,
                    model.joints.num_dynamic_cts,
                    model.joints.num_kinematic_cts,
                    model.joints.num_friction_cts,
                    model.joints.num_effort_cts,
                    model.joints.bid_B,
                    model.joints.bid_F,
                    model.joints.X_Bj,
                    model.joints.X_Fj,
                    model.joints.F_r_Fj,
                    model.joints.d6_axes,
                    model.joints.dynamic_cts_offset,
                    model.joints.friction_cts_offset,
                    model.joints.effort_cts_offset,
                    model.joints.dynamic_cts_axis,
                    model.joints.friction_cts_axis,
                    model.joints.effort_cts_axis,
                    data.joints.p_j,
                    data.bodies.q_i,
                    data.joints.q_j,
                    self._J_cts_joint_nzb_offsets,
                    self._J_dofs_joint_nzb_offsets,
                    # Outputs:
                    jacobian_cts.nzb_values,
                    jacobian_dofs.nzb_values,
                ],
                device=model.device,
            )

            # Initialize the number of NZB with the number of NZB for all joints
            wp.copy(jacobian_cts.num_nzb, self._J_cts_num_joint_nzb)

        # Build the limit constraints Jacobians if a limits data container is provided
        if limits is not None and limits.model_max_limits_host > 0:
            wp.launch(
                _build_limit_jacobians_sparse,
                dim=limits.model_max_limits_host,
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    model.joints.dofs_offset,
                    model.joints.num_dofs,
                    data.info.limit_cts_group_offset,
                    limits.model_active_limits,
                    limits.model_max_limits_host,
                    limits.wid,
                    limits.jid,
                    limits.lid,
                    limits.bids,
                    limits.dof,
                    limits.side,
                    self._J_dofs_joint_nzb_offsets,
                    jacobian_dofs.nzb_values,
                    jacobian_cts.nzb_start,
                    # Outputs:
                    jacobian_cts.num_nzb,
                    jacobian_cts.nzb_coords,
                    jacobian_cts.nzb_values,
                    self._J_cts_limit_nzb_offsets,
                ],
                device=model.device,
            )

        # Build the contact constraints Jacobians if a contacts data container is provided
        if contacts is not None and contacts.model_max_contacts_host > 0:
            wp.launch(
                _build_contact_jacobians_sparse,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    data.info.contact_cts_group_offset,
                    data.bodies.q_i,
                    contacts.model_active_contacts,
                    contacts.model_max_contacts_host,
                    contacts.wid,
                    contacts.cid,
                    contacts.bid_AB,
                    contacts.position_A,
                    contacts.position_B,
                    contacts.frame,
                    jacobian_cts.nzb_start,
                    # Outputs:
                    jacobian_cts.num_nzb,
                    jacobian_cts.nzb_coords,
                    jacobian_cts.nzb_values,
                    self._J_cts_contact_nzb_offsets,
                ],
                device=model.device,
            )


class ColMajorSparseConstraintJacobians(BlockSparseLinearOperators[wp.float32, wp.int32]):
    """
    Container to hold a column-major version of the constraint Jacobian
    that uses 6x1 blocks instead of the regular 1x6 blocks.

    Note:
        This version of the Jacobian is more efficient when computing the product of the transpose
        Jacobian with a vector.

        If a Jacobian matrix has a maximum number of rows of fewer than six, this Jacobian variant
        might lead to issues due to potential memory access outside of the allocated arrays. Avoid
        using this Jacobian variant for such cases.
    """

    def __init__(
        self,
        model: ModelKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        jacobians: SparseSystemJacobians | None = None,
    ):
        """
        Constructs a column-major sparse constraint Jacobian.

        Args:
            model: The model containing the system's kinematic structure. If provided,
                the Jacobian will be immediately finalized with the given model.
            limits: LimitsKamino data container for joint limit constraints. Needs to
                be provided if the regular Jacobian also has limit constraints.
            contacts: Contacts data container for contact constraints. Needs to be
                provided if the regular Jacobian also has contact constraints.
            jacobians: Row-major sparse Jacobians. If provided, the column-major Jacobian will be
                immediately updated with values from the provided Jacobians after allocation.
        """
        super().__init__()

        self._joint_nzb_offsets: wp.array[wp.int32] | None = None
        self._num_joint_nzb: wp.array[wp.int32] | None = None

        if model is not None:
            self.finalize(model=model, limits=limits, contacts=contacts, jacobians=jacobians)

    def finalize(
        self,
        model: ModelKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        jacobians: SparseSystemJacobians | None = None,
    ):
        """
        Initializes the data structure of the column-major constraint Jacobian.

        Args:
            model: The model containing the system's kinematic structure.
            limits: LimitsKamino data container for joint limit constraints. Needs to
                be provided if the regular Jacobian also has limit constraints.
            contacts: Contacts data container for contact constraints. Needs to be
                provided if the regular Jacobian also has contact constraints.
            jacobians: Row-major sparse Jacobians. If provided, the column-major Jacobian will be
                immediately updated with values from the provided Jacobians after allocation.
        """
        # Extract the constraint and DoF sizes of each world
        num_worlds = model.info.num_worlds
        num_body_dofs = model.info.num_body_dofs.numpy().tolist()
        num_bilateral_joint_cts = model.info.num_joint_bilateral_cts.numpy().tolist()
        num_bounded_joint_cts = model.info.num_joint_bounded_cts.numpy().tolist()
        max_num_limits = (
            limits.world_max_limits_host if limits and limits.model_max_limits_host > 0 else [0] * num_worlds
        )
        max_num_contacts = (
            contacts.world_max_contacts_host if contacts and contacts.model_max_contacts_host > 0 else [0] * num_worlds
        )
        max_num_constraints = [
            num_bilateral_joint_cts[w] + num_bounded_joint_cts[w] + max_num_limits[w] + 3 * max_num_contacts[w]
            for w in range(num_worlds)
        ]

        # Compute the number of non-zero blocks required for Jacobian matrix, using 6 1x6 blocks per
        # body per joint/limit/contact
        joint_wid = model.joints.wid.numpy()
        joint_bid_B = model.joints.bid_B.numpy()
        joint_bid_F = model.joints.bid_F.numpy()
        joint_num_kinematic_cts = model.joints.num_kinematic_cts.numpy()
        joint_num_dynamic_cts = model.joints.num_dynamic_cts.numpy()
        joint_num_friction_cts = model.joints.num_friction_cts.numpy()
        joint_num_effort_cts = model.joints.num_effort_cts.numpy()
        joint_num_dofs = model.joints.num_dofs.numpy()
        joint_q_j_min = model.joints.q_j_min.numpy()
        joint_q_j_max = model.joints.q_j_max.numpy()
        joint_dynamic_cts_offset_total_cts = model.joints.dynamic_cts_offset_total_cts.numpy()
        joint_kinematic_cts_offset_total_cts = model.joints.kinematic_cts_offset_total_cts.numpy()
        joint_friction_cts_offset_total_cts = model.joints.friction_cts_offset_total_cts.numpy()
        joint_effort_cts_offset_total_cts = model.joints.effort_cts_offset_total_cts.numpy()
        world_cts_offset = model.info.total_cts_offset.numpy()
        bodies_offset = model.info.bodies_offset.numpy()
        J_cts_cm_nnzb_min = [0] * num_worlds
        J_cts_cm_nnzb_max = [0] * num_worlds
        J_cts_cm_joint_nzb_offsets = [0] * model.size.sum_of_num_joints
        J_cts_nzb_row = [[] for _ in range(num_worlds)]
        J_cts_nzb_col = [[] for _ in range(num_worlds)]
        dofs_start = 0
        # Add non-zero blocks for joints and joint limits
        for _j in range(model.size.sum_of_num_joints):
            w = joint_wid[_j]
            J_cts_cm_joint_nzb_offsets[_j] = J_cts_cm_nnzb_min[w]

            # Joint nzb counts
            is_binary = joint_bid_B[_j] > -1
            num_adjacent_bodies = 2 if is_binary else 1
            num_dynamic_cts = joint_num_dynamic_cts[_j]
            num_friction_cts = joint_num_friction_cts[_j]
            num_effort_cts = joint_num_effort_cts[_j]
            J_cts_cm_nnzb_min[w] += num_adjacent_bodies * 6
            J_cts_cm_nnzb_max[w] += num_adjacent_bodies * 6
            if num_dynamic_cts > 0:
                J_cts_cm_nnzb_min[w] += num_adjacent_bodies * 6
                J_cts_cm_nnzb_max[w] += num_adjacent_bodies * 6
            if num_friction_cts > 0:
                J_cts_cm_nnzb_min[w] += num_adjacent_bodies * 6
                J_cts_cm_nnzb_max[w] += num_adjacent_bodies * 6
            if num_effort_cts > 0:
                J_cts_cm_nnzb_min[w] += num_adjacent_bodies * 6
                J_cts_cm_nnzb_max[w] += num_adjacent_bodies * 6

            # Joint nzb coordinates
            # Note: compared to the row-major Jacobian, for joints with less than 6 constraints, instead
            # of padding the bottom 6 - num_cts rows with zeros, we shift the block start upward and zero-pad
            # the top 6 - num_cts rows instead, to prevent exceeding matrix rows.
            # We additionally guard against the case where the shift would push the block above the start of
            # the matrix. Note that this strategy requires at least 6 rows.
            col_ids = [int(6 * (joint_bid_F[_j] - bodies_offset[w]))]
            if is_binary:
                col_ids.append(int(6 * (joint_bid_B[_j] - bodies_offset[w])))
            # Dynamic constraint blocks
            if num_dynamic_cts > 0:
                dynamic_cts_offset = joint_dynamic_cts_offset_total_cts[_j] - world_cts_offset[w]
                dynamic_nzb_row = max(0, dynamic_cts_offset + num_dynamic_cts - 6)
                for col_id in col_ids:
                    for i in range(6):
                        J_cts_nzb_row[w].append(dynamic_nzb_row)
                        J_cts_nzb_col[w].append(col_id + i)
            # Kinematic constraint blocks
            kinematic_cts_offset = joint_kinematic_cts_offset_total_cts[_j] - world_cts_offset[w]
            num_kinematic_cts = int(joint_num_kinematic_cts[_j])
            kinematic_nzb_row = max(0, kinematic_cts_offset + num_kinematic_cts - 6)
            for col_id in col_ids:
                for i in range(6):
                    J_cts_nzb_row[w].append(kinematic_nzb_row)
                    J_cts_nzb_col[w].append(col_id + i)
            # Friction constraint blocks
            if num_friction_cts > 0:
                friction_cts_offset = joint_friction_cts_offset_total_cts[_j] - world_cts_offset[w]
                friction_nzb_row = max(0, friction_cts_offset + num_friction_cts - 6)
                for col_id in col_ids:
                    for i in range(6):
                        J_cts_nzb_row[w].append(friction_nzb_row)
                        J_cts_nzb_col[w].append(col_id + i)
            if num_effort_cts > 0:
                effort_cts_offset = joint_effort_cts_offset_total_cts[_j] - world_cts_offset[w]
                effort_nzb_row = max(0, effort_cts_offset + num_effort_cts - 6)
                for col_id in col_ids:
                    for i in range(6):
                        J_cts_nzb_row[w].append(effort_nzb_row)
                        J_cts_nzb_col[w].append(col_id + i)

            # Limit nzb counts (maximum)
            if max_num_limits[w] > 0:
                for d_j in range(joint_num_dofs[_j]):
                    if joint_q_j_min[dofs_start + d_j] > float(FLOAT32_MIN) or joint_q_j_max[dofs_start + d_j] < float(
                        FLOAT32_MAX
                    ):
                        J_cts_cm_nnzb_max[w] += 6 * num_adjacent_bodies
            dofs_start += joint_num_dofs[_j]
        # Add non-zero blocks for contacts
        # TODO: Use the candidate geom-pair info to compute maximum possible contact constraint blocks more accurately
        if contacts is not None and contacts.model_max_contacts_host > 0:
            for w in range(num_worlds):
                J_cts_cm_nnzb_max[w] += 12 * max_num_contacts[w]

        # Compute the sizes of the Jacobian matrix data for each world
        J_cts_cm_dims_max = [(max_num_constraints[i], num_body_dofs[i]) for i in range(num_worlds)]

        # Flatten nzb coordinates
        for w in range(num_worlds):
            J_cts_nzb_row[w] += [0] * (J_cts_cm_nnzb_max[w] - J_cts_cm_nnzb_min[w])
            J_cts_nzb_col[w] += [0] * (J_cts_cm_nnzb_max[w] - J_cts_cm_nnzb_min[w])
        J_cts_nzb_row = [i for rows in J_cts_nzb_row for i in rows]
        J_cts_nzb_col = [j for cols in J_cts_nzb_col for j in cols]

        # Use the model's device
        device = model.device

        # Allocate the block-sparse linear-operator data to represent each system Jacobian
        with wp.ScopedDevice(device):
            # Allocate the column-major constraint Jacobian.
            self.bsm: BlockSparseMatrices[wp.float32, wp.int32, mat61f] = BlockSparseMatrices(
                num_matrices=num_worlds,
                nzb_dtype=BlockDType[wp.float32](dtype=wp.float32, shape=(6, 1)),
                device=device,
            )
            self.bsm.finalize(max_dims=J_cts_cm_dims_max, capacities=J_cts_cm_nnzb_max)

            # Set all constant values into BSM
            if self.bsm.max_of_max_dims[0] * self.bsm.max_of_max_dims[1] > 0:
                assign_to_warp_int32_array(self.bsm.nzb_row, J_cts_nzb_row)
                assign_to_warp_int32_array(self.bsm.nzb_col, J_cts_nzb_col)
                assign_to_warp_int32_array(self.bsm.num_cols, num_body_dofs)

            # Convert per-world nzb offsets to global nzb offsets
            nzb_start = self.bsm.nzb_start.numpy()
            for _j in range(model.size.sum_of_num_joints):
                w = joint_wid[_j]
                J_cts_cm_joint_nzb_offsets[_j] += nzb_start[w]

            # Move precomputed helper arrays to device
            self._joint_nzb_offsets = to_warp_int32_array(J_cts_cm_joint_nzb_offsets, device=device)
            self._num_joint_nzb = to_warp_int32_array(J_cts_cm_nnzb_min, device=device)

        if jacobians is not None:
            self.update(model=model, jacobians=jacobians, limits=limits, contacts=contacts)

    def update(
        self,
        model: ModelKamino,
        jacobians: SparseSystemJacobians,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        """
        Fills the column-major constraint Jacobian with the
        values of an already assembled row-major Jacobian.

        Args:
            jacobians: The row-major sparse system Jacobians containing the constraint Jacobians.
            model: The model containing the system's kinematic structure.
            limits: LimitsKamino data container for joint limit constraints. Needs to be
                provided if the regular Jacobian also has limit constraints.
            contacts: Contacts data container for contact constraints. Needs to be
                provided if the regular Jacobian also has contact constraints.

        Note:
            The finalize() method must be called before update() to allocate the necessary data structures.
            The dimensions of the column-major Jacobian will be set to match the input row-major Jacobian.
        """
        J_cts = jacobians._J_cts.bsm

        # Set dimensions from input Jacobian
        self.bsm.dims.assign(J_cts.dims)

        # Update the joint constraints Jacobians
        if model.size.sum_of_num_joints > 0:
            wp.launch(
                kernel=_update_col_major_joint_jacobians,
                dim=(model.size.sum_of_num_joints, 12),
                inputs=[
                    # Inputs:
                    model.joints.num_dynamic_cts,
                    model.joints.num_kinematic_cts,
                    model.joints.num_friction_cts,
                    model.joints.num_effort_cts,
                    model.joints.bid_B,
                    jacobians._J_cts_joint_nzb_offsets,
                    J_cts.nzb_coords,
                    J_cts.nzb_values,
                    self._joint_nzb_offsets,
                    # Outputs:
                    self.bsm.nzb_values,
                ],
                device=model.device,
            )

        # Initialize the number of NZB with the number of NZB for all joints
        wp.copy(self.bsm.num_nzb, self._num_joint_nzb)

        # Update the limit constraints Jacobians if a limits data container is provided
        if limits is not None and limits.model_max_limits_host > 0:
            wp.launch(
                _update_col_major_limit_jacobians,
                dim=limits.model_max_limits_host,
                inputs=[
                    # Inputs:
                    limits.model_active_limits,
                    limits.model_max_limits_host,
                    limits.wid,
                    limits.bids,
                    jacobians._J_cts_limit_nzb_offsets,
                    J_cts.nzb_coords,
                    J_cts.nzb_values,
                    self.bsm.nzb_start,
                    # Outputs:
                    self.bsm.num_nzb,
                    self.bsm.nzb_coords,
                    self.bsm.nzb_values,
                ],
                device=model.device,
            )

        # Build the contact constraints Jacobians if a contacts data container is provided
        if contacts is not None and contacts.model_max_contacts_host > 0:
            wp.launch(
                _update_col_major_contact_jacobians,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    # Inputs:
                    contacts.model_active_contacts,
                    contacts.model_max_contacts_host,
                    contacts.wid,
                    contacts.bid_AB,
                    jacobians._J_cts_contact_nzb_offsets,
                    J_cts.nzb_coords,
                    J_cts.nzb_values,
                    self.bsm.nzb_start,
                    # Outputs:
                    self.bsm.num_nzb,
                    self.bsm.nzb_coords,
                    self.bsm.nzb_values,
                ],
                device=model.device,
            )


###
# Utilities
###

SystemJacobiansType = DenseSystemJacobians | SparseSystemJacobians
"""A utility type union of te supported system Jacobian container types."""
