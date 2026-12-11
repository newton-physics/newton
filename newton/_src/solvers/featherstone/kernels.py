# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from functools import cache

import warp as wp

from ...math import transform_twist, velocity_at_point
from ...sim import BodyFlags, JointType, Model, State
from ...sim.articulation import (
    com_twist_to_point_velocity,
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    origin_twist_to_com_twist,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
)
from ..semi_implicit.kernels_body import joint_force


@wp.func
def spatial_inertia(m: float, I: wp.mat33):
    """Spatial inertia of a body about its center of mass."""
    # fmt: off
    return wp.spatial_matrix(
        m,   0.0, 0.0, 0.0,     0.0,     0.0,
        0.0, m,   0.0, 0.0,     0.0,     0.0,
        0.0, 0.0, m,   0.0,     0.0,     0.0,
        0.0, 0.0, 0.0, I[0, 0], I[0, 1], I[0, 2],
        0.0, 0.0, 0.0, I[1, 0], I[1, 1], I[1, 2],
        0.0, 0.0, 0.0, I[2, 0], I[2, 1], I[2, 2],
    )
    # fmt: on


@wp.kernel
def compute_spatial_inertia(
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[float],
    # outputs
    body_I_m: wp.array[wp.spatial_matrix],
):
    tid = wp.tid()
    body_I_m[tid] = spatial_inertia(body_mass[tid], body_inertia[tid])


@wp.kernel
def compute_com_transforms(
    body_com: wp.array[wp.vec3],
    # outputs
    body_X_com: wp.array[wp.transform],
):
    tid = wp.tid()
    com = body_com[tid]
    body_X_com[tid] = wp.transform(com, wp.quat_identity())


@wp.kernel
def zero_kinematic_body_forces(
    body_flags: wp.array[wp.int32],
    body_f: wp.array[wp.spatial_vector],
):
    """Zero accumulated spatial forces for kinematic bodies."""
    tid = wp.tid()
    if (body_flags[tid] & BodyFlags.KINEMATIC) == 0:
        return
    body_f[tid] = wp.spatial_vector()


@wp.kernel
def apply_kinematic_armature(
    joint_armature: wp.array[float],
    kinematic_dof: wp.array[wp.int32],
    kinematic_armature: float,
    # outputs
    armature_effective: wp.array[float],
):
    """Substitute ``kinematic_armature`` on kinematic DOFs; dynamic DOFs keep
    (and stay differentiable w.r.t.) their model armature."""
    i = wp.tid()
    if kinematic_dof[i] != 0:
        armature_effective[i] = kinematic_armature
    else:
        armature_effective[i] = joint_armature[i]


@wp.kernel
def reduce_mimic_inertia(
    joint_articulation: wp.array[int],
    articulation_H_start: wp.array[int],
    articulation_H_rows: wp.array[int],
    articulation_dof_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_mimic_coeffs: wp.array[wp.vec2],
    mimic_source_start: wp.array[int],
    mimic_source_joint: wp.array[int],
    dof_joint: wp.array[int],
    joint_armature: wp.array[float],
    H: wp.array[float],
    H_reduced: wp.array[float],
):
    """Reduce a Featherstone inertia matrix to its independent coordinates."""
    dof = wp.tid()
    row_joint = dof_joint[dof]
    articulation = joint_articulation[row_joint]
    if articulation < 0:
        return
    matrix_rows = articulation_H_rows[articulation]
    matrix_start = articulation_H_start[articulation]
    dof_start = articulation_dof_start[articulation]
    row = dof - dof_start
    row_axis = dof - joint_qd_start[row_joint]
    row_start = mimic_source_start[row_joint]
    row_end = mimic_source_start[row_joint + 1]
    # Gather T^T (H + armature) T in source-joint order. Each output
    # has one owner, without a dynamic atomic record bound.
    for column in range(matrix_rows):
        column_joint = dof_joint[dof_start + column]
        column_axis = dof_start + column - joint_qd_start[column_joint]
        column_start = mimic_source_start[column_joint]
        column_end = mimic_source_start[column_joint + 1]
        total = float(0.0)
        if row_end - row_start == 1 and column_end - column_start == 1:
            # A single source is the independent joint itself; most entries
            # need no gather when only a few joints have followers.
            total = H[matrix_start + row * matrix_rows + column]
            if row == column:
                total += joint_armature[dof_start + row]
        elif row_start < row_end and column_start < column_end:
            for ri in range(row_start, row_end):
                source_row_joint = mimic_source_joint[ri]
                source_row = joint_qd_start[source_row_joint] + row_axis
                row_multiplier = float(1.0)
                if source_row_joint != row_joint:
                    row_multiplier = joint_mimic_coeffs[source_row_joint][1]
                for ci in range(column_start, column_end):
                    source_column_joint = mimic_source_joint[ci]
                    source_column = joint_qd_start[source_column_joint] + column_axis
                    column_multiplier = float(1.0)
                    if source_column_joint != column_joint:
                        column_multiplier = joint_mimic_coeffs[source_column_joint][1]
                    value = H[matrix_start + (source_row - dof_start) * matrix_rows + source_column - dof_start]
                    if source_row == source_column:
                        value += joint_armature[source_row]
                    total += row_multiplier * column_multiplier * value

        # Followers have no sources in the cached topology. Retain their unit
        # diagonal to keep the fixed-size solve nonsingular.
        if row == column and row_start == row_end:
            total = 1.0
        H_reduced[matrix_start + row * matrix_rows + column] = total


@wp.kernel
def reduce_mimic_forces(
    joint_articulation: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_mimic_coeffs: wp.array[wp.vec2],
    mimic_source_start: wp.array[int],
    mimic_source_joint: wp.array[int],
    dof_joint: wp.array[int],
    joint_tau: wp.array[float],
    joint_tau_reduced: wp.array[float],
):
    """Transfer follower generalized forces to their independent references."""
    dof = wp.tid()
    joint = dof_joint[dof]
    if joint_articulation[joint] < 0:
        joint_tau_reduced[dof] = 0.0
        return
    axis = dof - joint_qd_start[joint]
    total = float(0.0)
    for i in range(mimic_source_start[joint], mimic_source_start[joint + 1]):
        source = mimic_source_joint[i]
        multiplier = float(1.0)
        if source != joint:
            multiplier = joint_mimic_coeffs[source][1]
        total += multiplier * joint_tau[joint_qd_start[source] + axis]
    joint_tau_reduced[dof] = total


@wp.kernel
def expand_mimic_accelerations(
    joint_qd_start: wp.array[int],
    joint_mimic_joint: wp.array[int],
    joint_mimic_coeffs: wp.array[wp.vec2],
    joint_qdd: wp.array[float],
):
    """Expand independent accelerations into follower coordinates."""
    joint = wp.tid()
    reference = joint_mimic_joint[joint]
    if reference < 0:
        return

    multiplier = joint_mimic_coeffs[joint][1]
    dof_count = joint_qd_start[joint + 1] - joint_qd_start[joint]
    for axis in range(dof_count):
        joint_qdd[joint_qd_start[joint] + axis] = multiplier * joint_qdd[joint_qd_start[reference] + axis]


@wp.func
def transform_spatial_inertia(t: wp.transform, I: wp.spatial_matrix):
    """
    Transform a spatial inertia tensor to a new coordinate frame.

    This computes the change of coordinates for a spatial inertia tensor under a rigid-body
    transformation `t`. The result is mathematically equivalent to:

        adj_t^-T * I * adj_t^-1

    where `adj_t` is the adjoint transformation matrix of `t`, and `I` is the spatial inertia
    tensor in the original frame. This operation is described in Frank & Park, "Modern Robotics",
    Section 8.2.3 (pg. 290).

    Args:
        t: The rigid-body transform (destination ← source).
        I: The spatial inertia tensor in the source frame.

    Returns:
        wp.spatial_matrix: The spatial inertia tensor expressed in the destination frame.
    """
    t_inv = wp.transform_inverse(t)

    q = wp.transform_get_rotation(t_inv)
    p = wp.transform_get_translation(t_inv)

    r1 = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    r2 = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    r3 = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))

    R = wp.matrix_from_cols(r1, r2, r3)
    S = wp.skew(p) @ R

    T = wp.spatial_matrix(
        R[0, 0],
        R[0, 1],
        R[0, 2],
        S[0, 0],
        S[0, 1],
        S[0, 2],
        R[1, 0],
        R[1, 1],
        R[1, 2],
        S[1, 0],
        S[1, 1],
        S[1, 2],
        R[2, 0],
        R[2, 1],
        R[2, 2],
        S[2, 0],
        S[2, 1],
        S[2, 2],
        0.0,
        0.0,
        0.0,
        R[0, 0],
        R[0, 1],
        R[0, 2],
        0.0,
        0.0,
        0.0,
        R[1, 0],
        R[1, 1],
        R[1, 2],
        0.0,
        0.0,
        0.0,
        R[2, 0],
        R[2, 1],
        R[2, 2],
    )

    return wp.mul(wp.mul(wp.transpose(T), I), T)


# compute transform across a joint
@wp.func
def jcalc_transform(
    type: int,
    joint_axis: wp.array[wp.vec3],
    axis_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    joint_q: wp.array[float],
    q_start: int,
):
    if type == JointType.PRISMATIC:
        q = joint_q[q_start]
        axis = joint_axis[axis_start]
        X_jc = wp.transform(axis * q, wp.quat_identity())
        return X_jc

    if type == JointType.REVOLUTE:
        q = joint_q[q_start]
        axis = joint_axis[axis_start]
        X_jc = wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, q))
        return X_jc

    if type == JointType.BALL:
        qx = joint_q[q_start + 0]
        qy = joint_q[q_start + 1]
        qz = joint_q[q_start + 2]
        qw = joint_q[q_start + 3]

        X_jc = wp.transform(wp.vec3(), wp.quat(qx, qy, qz, qw))
        return X_jc

    if type == JointType.FIXED:
        X_jc = wp.transform_identity()
        return X_jc

    if type == JointType.FREE or type == JointType.DISTANCE:
        px = joint_q[q_start + 0]
        py = joint_q[q_start + 1]
        pz = joint_q[q_start + 2]

        qx = joint_q[q_start + 3]
        qy = joint_q[q_start + 4]
        qz = joint_q[q_start + 5]
        qw = joint_q[q_start + 6]

        X_jc = wp.transform(wp.vec3(px, py, pz), wp.quat(qx, qy, qz, qw))
        return X_jc

    if type == JointType.D6:
        pos = wp.vec3(0.0)
        rot = wp.quat_identity()

        # unroll for loop to ensure joint actions remain differentiable
        # (since differentiating through a for loop that updates a local variable is not supported)

        if lin_axis_count > 0:
            axis = joint_axis[axis_start + 0]
            pos += axis * joint_q[q_start + 0]
        if lin_axis_count > 1:
            axis = joint_axis[axis_start + 1]
            pos += axis * joint_q[q_start + 1]
        if lin_axis_count > 2:
            axis = joint_axis[axis_start + 2]
            pos += axis * joint_q[q_start + 2]

        ia = axis_start + lin_axis_count
        iq = q_start + lin_axis_count
        if ang_axis_count == 1:
            axis = joint_axis[ia]
            rot = wp.quat_from_axis_angle(axis, joint_q[iq])
        if ang_axis_count == 2:
            rot, _ = compute_2d_rotational_dofs(
                joint_axis[ia + 0],
                joint_axis[ia + 1],
                joint_q[iq + 0],
                joint_q[iq + 1],
                0.0,
                0.0,
            )
        if ang_axis_count == 3:
            rot, _ = compute_3d_rotational_dofs(
                joint_axis[ia + 0],
                joint_axis[ia + 1],
                joint_axis[ia + 2],
                joint_q[iq + 0],
                joint_q[iq + 1],
                joint_q[iq + 2],
                0.0,
                0.0,
                0.0,
            )

        X_jc = wp.transform(pos, rot)
        return X_jc

    # default case
    return wp.transform_identity()


# compute motion subspace and velocity for a joint
@wp.func
def jcalc_motion(
    type: int,
    joint_axis: wp.array[wp.vec3],
    joint_q: wp.array[float],
    lin_axis_count: int,
    ang_axis_count: int,
    X_sc: wp.transform,
    joint_qd: wp.array[float],
    q_start: int,
    qd_start: int,
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
):
    if type == JointType.PRISMATIC:
        axis = joint_axis[qd_start]
        S_s = transform_twist(X_sc, wp.spatial_vector(axis, wp.vec3()))
        v_j_s = S_s * joint_qd[qd_start]
        joint_S_s[qd_start] = S_s
        return v_j_s, wp.spatial_vector()

    if type == JointType.REVOLUTE:
        axis = joint_axis[qd_start]
        S_s = transform_twist(X_sc, wp.spatial_vector(wp.vec3(), axis))
        v_j_s = S_s * joint_qd[qd_start]
        joint_S_s[qd_start] = S_s
        return v_j_s, wp.spatial_vector()

    if type == JointType.D6:
        # Apparent (intra-joint) derivative of the motion subspace. The angular axes pass through the
        # translated joint origin, so they move with the linear DOFs (v_lin x w_ang) and, for >= 2 angular
        # axes, with the preceding angular DOFs (c_app_ang = sum_{j<k} a_j x a_k qd_j qd_k).
        c_app_ang = wp.vec3()
        v_j_s = wp.spatial_vector()
        pos = wp.vec3()
        v_lin = wp.vec3()
        if lin_axis_count > 0:
            axis = joint_axis[qd_start + 0]
            S_s = transform_twist(X_sc, wp.spatial_vector(axis, wp.vec3()))
            v_j_s += S_s * joint_qd[qd_start + 0]
            joint_S_s[qd_start + 0] = S_s
            pos += axis * joint_q[q_start + 0]
            v_lin += axis * joint_qd[qd_start + 0]
        if lin_axis_count > 1:
            axis = joint_axis[qd_start + 1]
            S_s = transform_twist(X_sc, wp.spatial_vector(axis, wp.vec3()))
            v_j_s += S_s * joint_qd[qd_start + 1]
            joint_S_s[qd_start + 1] = S_s
            pos += axis * joint_q[q_start + 1]
            v_lin += axis * joint_qd[qd_start + 1]
        if lin_axis_count > 2:
            axis = joint_axis[qd_start + 2]
            S_s = transform_twist(X_sc, wp.spatial_vector(axis, wp.vec3()))
            v_j_s += S_s * joint_qd[qd_start + 2]
            joint_S_s[qd_start + 2] = S_s
            pos += axis * joint_q[q_start + 2]
            v_lin += axis * joint_qd[qd_start + 2]
        # FK translates before it rotates (jcalc_transform), so the angular axes pivot about the translated origin.
        X_sa = X_sc * wp.transform(pos, wp.quat_identity())
        # Use the FK-transported axes (transform_*_rotational_axes), not the raw joint
        # axes, so velocity and motion subspace stay consistent with FK for multi-angular D6 joints.
        iqd = qd_start + lin_axis_count
        iq = q_start + lin_axis_count
        w_ang = wp.vec3()
        if ang_axis_count == 1:
            axis = joint_axis[iqd]
            S_s = transform_twist(X_sa, wp.spatial_vector(wp.vec3(), axis))
            v_j_s += S_s * joint_qd[iqd]
            joint_S_s[iqd] = S_s
            w_ang = axis * joint_qd[iqd]
        if ang_axis_count == 2:
            a0, a1 = transform_2d_rotational_axes(joint_axis[iqd + 0], joint_axis[iqd + 1], joint_q[iq + 0])
            S_0 = transform_twist(X_sa, wp.spatial_vector(wp.vec3(), a0))
            S_1 = transform_twist(X_sa, wp.spatial_vector(wp.vec3(), a1))
            qd0 = joint_qd[iqd + 0]
            qd1 = joint_qd[iqd + 1]
            v_j_s += S_0 * qd0 + S_1 * qd1
            joint_S_s[iqd + 0] = S_0
            joint_S_s[iqd + 1] = S_1
            w_ang = a0 * qd0 + a1 * qd1
            # a1 = R(a0, q0) * axis_1, so da1/dq0 = a0 x a1.
            c_app_ang += wp.cross(a0, a1) * (qd0 * qd1)
        if ang_axis_count == 3:
            a0, a1, a2 = transform_3d_rotational_axes(
                joint_axis[iqd + 0],
                joint_axis[iqd + 1],
                joint_axis[iqd + 2],
                joint_q[iq + 0],
                joint_q[iq + 1],
            )
            S_0 = transform_twist(X_sa, wp.spatial_vector(wp.vec3(), a0))
            S_1 = transform_twist(X_sa, wp.spatial_vector(wp.vec3(), a1))
            S_2 = transform_twist(X_sa, wp.spatial_vector(wp.vec3(), a2))
            qd0 = joint_qd[iqd + 0]
            qd1 = joint_qd[iqd + 1]
            qd2 = joint_qd[iqd + 2]
            v_j_s += S_0 * qd0 + S_1 * qd1 + S_2 * qd2
            joint_S_s[iqd + 0] = S_0
            joint_S_s[iqd + 1] = S_1
            joint_S_s[iqd + 2] = S_2
            w_ang = a0 * qd0 + a1 * qd1 + a2 * qd2
            # Intrinsic-Euler chain: da_k/dq_j = a_j x a_k for j < k.
            c_app_ang += wp.cross(a0, a1) * (qd0 * qd1)
            c_app_ang += wp.cross(a0, a2) * (qd0 * qd2)
            c_app_ang += wp.cross(a1, a2) * (qd1 * qd2)

        c_app_s = transform_twist(X_sa, wp.spatial_vector(wp.cross(v_lin, w_ang), c_app_ang))
        return v_j_s, c_app_s

    if type == JointType.BALL:
        S_0 = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        S_1 = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        S_2 = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

        joint_S_s[qd_start + 0] = S_0
        joint_S_s[qd_start + 1] = S_1
        joint_S_s[qd_start + 2] = S_2

        # BALL uses fixed spatial axes, so its motion subspace has no apparent derivative.
        return S_0 * joint_qd[qd_start + 0] + S_1 * joint_qd[qd_start + 1] + S_2 * joint_qd[qd_start + 2], (
            wp.spatial_vector()
        )

    if type == JointType.FIXED:
        return wp.spatial_vector(), wp.spatial_vector()

    if type == JointType.FREE or type == JointType.DISTANCE:
        v_j_s = transform_twist(
            X_sc,
            wp.spatial_vector(
                joint_qd[qd_start + 0],
                joint_qd[qd_start + 1],
                joint_qd[qd_start + 2],
                joint_qd[qd_start + 3],
                joint_qd[qd_start + 4],
                joint_qd[qd_start + 5],
            ),
        )

        joint_S_s[qd_start + 0] = transform_twist(X_sc, wp.spatial_vector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        joint_S_s[qd_start + 1] = transform_twist(X_sc, wp.spatial_vector(0.0, 1.0, 0.0, 0.0, 0.0, 0.0))
        joint_S_s[qd_start + 2] = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
        joint_S_s[qd_start + 3] = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        joint_S_s[qd_start + 4] = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        joint_S_s[qd_start + 5] = transform_twist(X_sc, wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

        return v_j_s, wp.spatial_vector()

    wp.printf("jcalc_motion not implemented for joint type %d\n", type)

    # default case
    return wp.spatial_vector(), wp.spatial_vector()


# computes joint space forces/torques in tau
@wp.func
def jcalc_tau(
    type: int,
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_damping: wp.array[float],
    joint_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_f: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    coord_start: int,
    dof_start: int,
    target_q_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    body_f_s: wp.spatial_vector,
    # outputs
    tau: wp.array[float],
):
    if type == JointType.BALL:
        # target_ke = joint_target_ke[dof_start]
        # target_kd = joint_target_kd[dof_start]

        for i in range(3):
            S_s = joint_S_s[dof_start + i]

            # w = joint_qd[dof_start + i]
            # r = joint_q[coord_start + i]

            j = dof_start + i
            passive_f = -joint_damping[j] * joint_qd[j]
            tau[j] = -wp.dot(S_s, body_f_s) + joint_f[j] + passive_f
            # tau -= w * target_kd - r * target_ke

        return

    if type == JointType.FREE or type == JointType.DISTANCE:
        for i in range(6):
            S_s = joint_S_s[dof_start + i]
            tau[dof_start + i] = -wp.dot(S_s, body_f_s) + joint_f[dof_start + i]

        return

    if type == JointType.PRISMATIC or type == JointType.REVOLUTE or type == JointType.D6:
        axis_count = lin_axis_count + ang_axis_count

        for i in range(axis_count):
            j = dof_start + i
            S_s = joint_S_s[j]

            q = joint_q[coord_start + i]
            qd = joint_qd[j]

            lower = joint_limit_lower[j]
            upper = joint_limit_upper[j]
            limit_ke = joint_limit_ke[j]
            limit_kd = joint_limit_kd[j]
            target_ke = joint_target_ke[j]
            target_kd = joint_target_kd[j]
            target_pos = joint_target_q[target_q_start + i]
            target_vel = joint_target_qd[j]
            damping = joint_damping[j]

            drive_f = joint_force(
                q, qd, target_pos, target_vel, target_ke, target_kd, lower, upper, limit_ke, limit_kd, damping
            )

            drive_f += joint_stiffness[j] * (joint_rest_q[coord_start + i] - q)

            # total torque / force on the joint
            t = -wp.dot(S_s, body_f_s) + drive_f + joint_f[j]

            tau[j] = t

        return


@wp.func
def jcalc_integrate(
    parent: int,
    joint_X_c: wp.transform,
    body_com_child: wp.vec3,
    type: int,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    coord_start: int,
    dof_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    dt: float,
    # outputs
    joint_q_new: wp.array[float],
    joint_qd_new: wp.array[float],
):
    if type == JointType.FIXED:
        return

    # prismatic / revolute
    if type == JointType.PRISMATIC or type == JointType.REVOLUTE:
        qdd = joint_qdd[dof_start]
        qd = joint_qd[dof_start]
        q = joint_q[coord_start]

        qd_new = qd + qdd * dt
        q_new = q + qd_new * dt

        joint_qd_new[dof_start] = qd_new
        joint_q_new[coord_start] = q_new

        return

    # ball
    if type == JointType.BALL:
        m_j = wp.vec3(joint_qdd[dof_start + 0], joint_qdd[dof_start + 1], joint_qdd[dof_start + 2])
        w_j = wp.vec3(joint_qd[dof_start + 0], joint_qd[dof_start + 1], joint_qd[dof_start + 2])

        r_j = wp.quat(
            joint_q[coord_start + 0], joint_q[coord_start + 1], joint_q[coord_start + 2], joint_q[coord_start + 3]
        )

        # symplectic Euler
        w_j_new = w_j + m_j * dt

        drdt_j = wp.quat(w_j_new, 0.0) * r_j * 0.5

        # new orientation (normalized)
        r_j_new = wp.normalize(r_j + drdt_j * dt)

        # update joint coords
        joint_q_new[coord_start + 0] = r_j_new[0]
        joint_q_new[coord_start + 1] = r_j_new[1]
        joint_q_new[coord_start + 2] = r_j_new[2]
        joint_q_new[coord_start + 3] = r_j_new[3]

        # update joint vel
        joint_qd_new[dof_start + 0] = w_j_new[0]
        joint_qd_new[dof_start + 1] = w_j_new[1]
        joint_qd_new[dof_start + 2] = w_j_new[2]

        return

    if type == JointType.FREE or type == JointType.DISTANCE:
        if parent < 0:
            a_parent = wp.vec3(joint_qdd[dof_start + 0], joint_qdd[dof_start + 1], joint_qdd[dof_start + 2])
            alpha = wp.vec3(joint_qdd[dof_start + 3], joint_qdd[dof_start + 4], joint_qdd[dof_start + 5])

            v_parent = wp.vec3(joint_qd[dof_start + 0], joint_qd[dof_start + 1], joint_qd[dof_start + 2])
            omega = wp.vec3(joint_qd[dof_start + 3], joint_qd[dof_start + 4], joint_qd[dof_start + 5])

            p = wp.vec3(joint_q[coord_start + 0], joint_q[coord_start + 1], joint_q[coord_start + 2])
            r = wp.quat(
                joint_q[coord_start + 3], joint_q[coord_start + 4], joint_q[coord_start + 5], joint_q[coord_start + 6]
            )

            r_com_joint = wp.transform_point(wp.transform_inverse(joint_X_c), body_com_child)
            x_com = p + wp.quat_rotate(r, r_com_joint)
            v_com = v_parent + wp.cross(omega, x_com)
            a_com = a_parent + wp.cross(alpha, x_com) + wp.cross(omega, v_com)

            omega_new = omega + alpha * dt
            v_com_new = v_com + a_com * dt

            drdt = wp.quat(omega_new, 0.0) * r * 0.5
            r_new = wp.normalize(r + drdt * dt)
            x_com_new = x_com + v_com_new * dt
            p_new = x_com_new - wp.quat_rotate(r_new, r_com_joint)
            v_parent_new = v_com_new - wp.cross(omega_new, x_com_new)

            joint_q_new[coord_start + 0] = p_new[0]
            joint_q_new[coord_start + 1] = p_new[1]
            joint_q_new[coord_start + 2] = p_new[2]

            joint_q_new[coord_start + 3] = r_new[0]
            joint_q_new[coord_start + 4] = r_new[1]
            joint_q_new[coord_start + 5] = r_new[2]
            joint_q_new[coord_start + 6] = r_new[3]

            joint_qd_new[dof_start + 0] = v_parent_new[0]
            joint_qd_new[dof_start + 1] = v_parent_new[1]
            joint_qd_new[dof_start + 2] = v_parent_new[2]
            joint_qd_new[dof_start + 3] = omega_new[0]
            joint_qd_new[dof_start + 4] = omega_new[1]
            joint_qd_new[dof_start + 5] = omega_new[2]
            return

        a_s = wp.vec3(joint_qdd[dof_start + 0], joint_qdd[dof_start + 1], joint_qdd[dof_start + 2])
        m_s = wp.vec3(joint_qdd[dof_start + 3], joint_qdd[dof_start + 4], joint_qdd[dof_start + 5])

        v_s = wp.vec3(joint_qd[dof_start + 0], joint_qd[dof_start + 1], joint_qd[dof_start + 2])
        w_s = wp.vec3(joint_qd[dof_start + 3], joint_qd[dof_start + 4], joint_qd[dof_start + 5])

        # Descendants stay in Featherstone's internal parent-origin coordinates
        # during the integrator step. The public COM convention is restored at
        # the solver boundary once the end-step parent pose is known.
        w_s = w_s + m_s * dt
        v_s = v_s + a_s * dt

        p_s = wp.vec3(joint_q[coord_start + 0], joint_q[coord_start + 1], joint_q[coord_start + 2])

        dpdt_s = v_s + wp.cross(w_s, p_s)
        r_s = wp.quat(
            joint_q[coord_start + 3], joint_q[coord_start + 4], joint_q[coord_start + 5], joint_q[coord_start + 6]
        )

        drdt_s = wp.quat(w_s, 0.0) * r_s * 0.5

        p_s_new = p_s + dpdt_s * dt
        r_s_new = wp.normalize(r_s + drdt_s * dt)

        joint_q_new[coord_start + 0] = p_s_new[0]
        joint_q_new[coord_start + 1] = p_s_new[1]
        joint_q_new[coord_start + 2] = p_s_new[2]

        joint_q_new[coord_start + 3] = r_s_new[0]
        joint_q_new[coord_start + 4] = r_s_new[1]
        joint_q_new[coord_start + 5] = r_s_new[2]
        joint_q_new[coord_start + 6] = r_s_new[3]

        joint_qd_new[dof_start + 0] = v_s[0]
        joint_qd_new[dof_start + 1] = v_s[1]
        joint_qd_new[dof_start + 2] = v_s[2]
        joint_qd_new[dof_start + 3] = w_s[0]
        joint_qd_new[dof_start + 4] = w_s[1]
        joint_qd_new[dof_start + 5] = w_s[2]

        return

    # other joint types (compound, universal, D6)
    if type == JointType.D6:
        axis_count = lin_axis_count + ang_axis_count

        for i in range(axis_count):
            qdd = joint_qdd[dof_start + i]
            qd = joint_qd[dof_start + i]
            q = joint_q[coord_start + i]

            qd_new = qd + qdd * dt
            q_new = q + qd_new * dt

            joint_qd_new[dof_start + i] = qd_new
            joint_q_new[coord_start + i] = q_new

        return


@wp.func
def compute_link_transform(
    i: int,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
):
    # parent transform
    parent = joint_parent[i]
    child = joint_child[i]

    # parent transform in spatial coordinates
    X_pj = joint_X_p[i]
    X_cj = joint_X_c[i]
    # parent anchor frame in world space
    X_wpj = X_pj
    if parent >= 0:
        X_wp = body_q[parent]
        X_wpj = X_wp * X_wpj

    type = joint_type[i]
    qd_start = joint_qd_start[i]
    lin_axis_count = joint_dof_dim[i, 0]
    ang_axis_count = joint_dof_dim[i, 1]
    coord_start = joint_q_start[i]

    # compute transform across joint
    X_j = jcalc_transform(type, joint_axis, qd_start, lin_axis_count, ang_axis_count, joint_q, coord_start)

    # transform from world to joint anchor frame at child body
    X_wcj = X_wpj * X_j
    # transform from world to child body frame
    X_wc = X_wcj * wp.transform_inverse(X_cj)

    # compute transform of center of mass
    X_cm = body_X_com[child]
    X_sm = X_wc * X_cm

    # store geometry transforms
    body_q[child] = X_wc
    body_q_com[child] = X_sm


@wp.kernel
def eval_rigid_fk(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
):
    # one thread per joint
    index = wp.tid()

    start = articulation_start[index]
    end = articulation_end[index]

    for i in range(start, end):
        compute_link_transform(
            i,
            joint_type,
            joint_parent,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_X_p,
            joint_X_c,
            body_X_com,
            joint_axis,
            joint_dof_dim,
            body_q,
            body_q_com,
        )


@wp.func
def spatial_cross(a: wp.spatial_vector, b: wp.spatial_vector):
    w_a = wp.spatial_bottom(a)
    v_a = wp.spatial_top(a)

    w_b = wp.spatial_bottom(b)
    v_b = wp.spatial_top(b)

    w = wp.cross(w_a, w_b)
    v = wp.cross(w_a, v_b) + wp.cross(v_a, w_b)

    return wp.spatial_vector(v, w)


@wp.func
def spatial_cross_dual(a: wp.spatial_vector, b: wp.spatial_vector):
    w_a = wp.spatial_bottom(a)
    v_a = wp.spatial_top(a)

    w_b = wp.spatial_bottom(b)
    v_b = wp.spatial_top(b)

    w = wp.cross(w_a, w_b) + wp.cross(v_a, v_b)
    v = wp.cross(w_a, v_b)

    return wp.spatial_vector(v, w)


@wp.func
def dense_index(stride: int, i: int, j: int):
    return i * stride + j


@wp.func
def compute_link_velocity(
    i: int,
    solve_origin: wp.vec3,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_I_m: wp.array[wp.spatial_matrix],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    joint_X_p: wp.array[wp.transform],
    body_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    # outputs
    body_qd: wp.array[wp.spatial_vector],
    joint_S_s: wp.array[wp.spatial_vector],
    body_solve_origin: wp.array[wp.vec3],
    body_I_s: wp.array[wp.spatial_matrix],
    body_v_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    type = joint_type[i]
    child = joint_child[i]
    parent = joint_parent[i]
    q_start = joint_q_start[i]
    qd_start = joint_qd_start[i]

    X_pj = joint_X_p[i]
    # X_cj = joint_X_c[i]

    # parent anchor frame in world space
    X_wpj = X_pj
    if parent >= 0:
        X_wp = body_q[parent]
        X_wpj = X_wp * X_wpj
    X_wpj_s = wp.transform(wp.transform_get_translation(X_wpj) - solve_origin, wp.transform_get_rotation(X_wpj))

    # compute motion subspace and velocity across the joint (also stores S_s to global memory)
    lin_axis_count = joint_dof_dim[i, 0]
    ang_axis_count = joint_dof_dim[i, 1]
    v_j_s, c_app_s = jcalc_motion(
        type,
        joint_axis,
        joint_q,
        lin_axis_count,
        ang_axis_count,
        X_wpj_s,
        joint_qd,
        q_start,
        qd_start,
        joint_S_s,
    )

    # parent velocity
    v_parent_s = wp.spatial_vector()
    a_parent_s = wp.spatial_vector()

    if parent >= 0:
        v_parent_s = body_v_s[parent]
        a_parent_s = body_a_s[parent]

    # body velocity, acceleration
    v_s = v_parent_s + v_j_s
    # spatial_cross(v_s, v_j_s) is the v x S q̇ bias for a body-fixed motion subspace;
    # c_app_s adds the apparent derivative Ṡ|_local q̇ that arises when the subspace
    # itself is configuration-dependent (D6). See jcalc_motion.
    a_s = a_parent_s + spatial_cross(v_s, v_j_s) + c_app_s
    if joint_qdd:
        for j in range(qd_start, joint_qd_start[i + 1]):
            a_s = a_s + joint_S_s[j] * joint_qdd[j]

    # compute body forces
    X_sm = body_q_com[child]
    x_com_s = wp.transform_get_translation(X_sm) - solve_origin
    body_solve_origin[child] = solve_origin
    I_m = body_I_m[child]

    # gravity and external forces (expressed in frame aligned with s but centered at body mass)
    m = I_m[0, 0]

    world_idx = body_world[child]
    world_g = gravity[world_idx]
    f_g = m * world_g
    f_g_s = wp.spatial_vector(f_g, wp.cross(x_com_s, f_g))

    # body forces
    X_sm_s = wp.transform(x_com_s, wp.transform_get_rotation(X_sm))
    I_s = transform_spatial_inertia(X_sm_s, I_m)

    f_b_s = I_s * a_s + spatial_cross_dual(v_s, I_s * v_s)
    omega_world = wp.spatial_bottom(v_s)
    v_com_world = wp.spatial_top(v_s) + wp.cross(omega_world, x_com_s)

    body_qd[child] = wp.spatial_vector(v_com_world, omega_world)
    body_v_s[child] = v_s
    body_a_s[child] = a_s
    body_f_s[child] = f_b_s - f_g_s
    body_I_s[child] = I_s


@wp.func
def _convert_free_distance_joint_qd_public_to_internal(
    joint_id: int,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_qd_public: wp.array[float],
    joint_qd_internal: wp.array[float],
):
    qd_start = joint_qd_start[joint_id]
    qd_end = joint_qd_start[joint_id + 1]
    jtype = joint_type[joint_id]

    if jtype != JointType.FREE and jtype != JointType.DISTANCE:
        for i in range(qd_start, qd_end):
            joint_qd_internal[i] = joint_qd_public[i]
        return

    parent = joint_parent[joint_id]
    child = joint_child[joint_id]

    X_wpj = joint_X_p[joint_id]
    if parent >= 0:
        X_wpj = body_q[parent] * X_wpj

    q_p = wp.transform_get_rotation(X_wpj)
    x_anchor_world = wp.transform_get_translation(X_wpj)
    x_child_com_world = wp.transform_point(body_q[child], body_com[child])
    r_child_com_parent = wp.quat_rotate_inv(q_p, x_child_com_world - x_anchor_world)

    v_com_parent = wp.vec3(
        joint_qd_public[qd_start + 0],
        joint_qd_public[qd_start + 1],
        joint_qd_public[qd_start + 2],
    )
    omega_parent = wp.vec3(
        joint_qd_public[qd_start + 3],
        joint_qd_public[qd_start + 4],
        joint_qd_public[qd_start + 5],
    )
    v_internal_parent = v_com_parent - wp.cross(omega_parent, r_child_com_parent)

    joint_qd_internal[qd_start + 0] = v_internal_parent[0]
    joint_qd_internal[qd_start + 1] = v_internal_parent[1]
    joint_qd_internal[qd_start + 2] = v_internal_parent[2]
    joint_qd_internal[qd_start + 3] = omega_parent[0]
    joint_qd_internal[qd_start + 4] = omega_parent[1]
    joint_qd_internal[qd_start + 5] = omega_parent[2]


@wp.kernel
def convert_free_distance_joint_qd_public_to_internal(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_qd_public: wp.array[float],
    joint_qd_internal: wp.array[float],
):
    _convert_free_distance_joint_qd_public_to_internal(
        wp.tid(),
        joint_type,
        joint_parent,
        joint_child,
        joint_qd_start,
        joint_X_p,
        body_q,
        body_com,
        joint_qd_public,
        joint_qd_internal,
    )


@wp.kernel
def reconstruct_free_distance_joint_q_from_body_pose(
    joint_indices: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    joint_q: wp.array[float],
):
    joint_id = joint_indices[wp.tid()]
    parent = joint_parent[joint_id]
    child = joint_child[joint_id]

    X_wpj = joint_X_p[joint_id]
    if parent >= 0:
        X_wpj = body_q[parent] * X_wpj

    X_wcj = body_q[child] * joint_X_c[joint_id]

    x_err_c = wp.quat_rotate_inv(
        wp.transform_get_rotation(X_wpj),
        wp.transform_get_translation(X_wcj) - wp.transform_get_translation(X_wpj),
    )
    q_pc = wp.quat_inverse(wp.transform_get_rotation(X_wpj)) * wp.transform_get_rotation(X_wcj)

    q_start = joint_q_start[joint_id]
    joint_q[q_start + 0] = x_err_c[0]
    joint_q[q_start + 1] = x_err_c[1]
    joint_q[q_start + 2] = x_err_c[2]
    joint_q[q_start + 3] = q_pc[0]
    joint_q[q_start + 4] = q_pc[1]
    joint_q[q_start + 5] = q_pc[2]
    joint_q[q_start + 6] = q_pc[3]


@wp.kernel
def convert_free_distance_joint_qd_internal_to_public(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_qd_internal: wp.array[float],
    joint_qd_public: wp.array[float],
):
    joint_id = wp.tid()
    qd_start = joint_qd_start[joint_id]
    qd_end = joint_qd_start[joint_id + 1]
    jtype = joint_type[joint_id]

    if jtype != JointType.FREE and jtype != JointType.DISTANCE:
        for i in range(qd_start, qd_end):
            joint_qd_public[i] = joint_qd_internal[i]
        return

    parent = joint_parent[joint_id]
    child = joint_child[joint_id]

    X_wpj = joint_X_p[joint_id]
    if parent >= 0:
        X_wpj = body_q[parent] * X_wpj

    q_p = wp.transform_get_rotation(X_wpj)
    x_anchor_world = wp.transform_get_translation(X_wpj)
    x_child_com_world = wp.transform_point(body_q[child], body_com[child])
    r_child_com_parent = wp.quat_rotate_inv(q_p, x_child_com_world - x_anchor_world)

    v_internal_parent = wp.vec3(
        joint_qd_internal[qd_start + 0],
        joint_qd_internal[qd_start + 1],
        joint_qd_internal[qd_start + 2],
    )
    omega_parent = wp.vec3(
        joint_qd_internal[qd_start + 3],
        joint_qd_internal[qd_start + 4],
        joint_qd_internal[qd_start + 5],
    )
    v_com_parent = v_internal_parent + wp.cross(omega_parent, r_child_com_parent)

    joint_qd_public[qd_start + 0] = v_com_parent[0]
    joint_qd_public[qd_start + 1] = v_com_parent[1]
    joint_qd_public[qd_start + 2] = v_com_parent[2]
    joint_qd_public[qd_start + 3] = omega_parent[0]
    joint_qd_public[qd_start + 4] = omega_parent[1]
    joint_qd_public[qd_start + 5] = omega_parent[2]


@wp.kernel
def prepare_free_distance_joint_inputs(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_qd_public: wp.array[float],
    joint_f_public: wp.array[float],
    body_f_ext: wp.array[wp.spatial_vector],
    joint_qd_internal: wp.array[float],
    joint_f_internal: wp.array[float],
):
    """Convert the public joint velocities and joint forces of one joint to the solver's inputs.

    Joint velocities go to the internal convention. Joint forces of non-free joints are copied;
    FREE/DISTANCE wrenches are public COM wrenches and are accumulated into the body-force
    buffer instead.

    Each thread writes only the DOF range of its own joint and adds to the wrench of its child
    body, and reads nothing that another thread of this launch writes.
    """
    joint_id = wp.tid()

    _convert_free_distance_joint_qd_public_to_internal(
        joint_id,
        joint_type,
        joint_parent,
        joint_child,
        joint_qd_start,
        joint_X_p,
        body_q,
        body_com,
        joint_qd_public,
        joint_qd_internal,
    )

    qd_start = joint_qd_start[joint_id]
    qd_end = joint_qd_start[joint_id + 1]
    jtype = joint_type[joint_id]

    if jtype != JointType.FREE and jtype != JointType.DISTANCE:
        for i in range(qd_start, qd_end):
            joint_f_internal[i] = joint_f_public[i]
        return

    force = wp.vec3(
        joint_f_public[qd_start + 0],
        joint_f_public[qd_start + 1],
        joint_f_public[qd_start + 2],
    )
    torque_com = wp.vec3(
        joint_f_public[qd_start + 3],
        joint_f_public[qd_start + 4],
        joint_f_public[qd_start + 5],
    )

    # The accumulation stays in the kernel body: inside a ``wp.func`` it would run a second
    # time when the backward pass replays the function.
    wp.atomic_add(body_f_ext, joint_child[joint_id], wp.spatial_vector(force, torque_com))

    for i in range(qd_start, qd_end):
        joint_f_internal[i] = 0.0


@wp.kernel
def convert_free_distance_joint_f_internal_to_public(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_articulation: wp.array[int],
    articulation_mask: wp.array[bool],  # can be None, mask to filter articulations
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    # in/out
    joint_f: wp.array[float],
):
    """Convert RNEA bias ``joint_f`` from internal Featherstone form to Newton's public manipulator-equation convention.

    ``eval_rigid_tau`` produces ``joint_f = -dot(S, body_f_s)``, which is the
    negation of the standard manipulator-equation bias terms. After this
    kernel, ``joint_f`` holds the standard ``+g(q) = +∂U/∂q`` /
    ``+C(q, q_dot)*q_dot``, i.e. the form consumed by
    :func:`eval_inverse_dynamics_force` (and the form a controller would
    feed forward to compensate for gravity / Coriolis).

    The forward pass must have been given the internal joint accelerations
    that correspond to the public ``joint_qdd``. For free and distance joints
    the internal linear acceleration is ``a_com - alpha x r - omega x v_com``,
    with ``r`` from the origin of the joint's parent frame to the child CoM.
    The bias is then correct for every body, and only the frame conventions
    differ. For
    free and distance joints the joint motion subspace is the 6x6 identity, so
    ``joint_f`` IS the body's spatial wrench, referenced to the origin of the
    joint's parent frame (a point fixed in the parent, so a fixed world point
    for a root joint) and expressed in the parent frame. Newton's convention
    places it at the body CoM, in the world frame::

        F_linear_at_com    = F_linear_at_anchor                    (invariant)
        tau_angular_at_com = tau_angular_at_anchor - r_com x F_linear

    Every per-DOF entry is then negated to flip from RNEA's ``-bias``
    convention to the standard ``+bias`` convention. Other joints only get the
    sign flip; their ``joint_f`` is invariant under the reference-point shift.
    """
    joint_id = wp.tid()

    if articulation_mask:
        if not articulation_mask[joint_articulation[joint_id]]:
            return

    jtype = joint_type[joint_id]
    qd_start = joint_qd_start[joint_id]
    qd_end = joint_qd_start[joint_id + 1]

    if jtype == JointType.FREE or jtype == JointType.DISTANCE:
        parent = joint_parent[joint_id]
        child = joint_child[joint_id]

        # r_child_com expressed in the parent frame (matches
        # convert_free_distance_joint_qd_public_to_internal so the input-side
        # qd shift and the output-side wrench shift use the same offset vector).
        X_wpj = joint_X_p[joint_id]
        if parent >= 0:
            X_wpj = body_q[parent] * X_wpj
        q_p = wp.transform_get_rotation(X_wpj)
        x_anchor_world = wp.transform_get_translation(X_wpj)
        x_child_com_world = wp.transform_get_translation(body_q_com[child])
        r_child_com_parent = wp.quat_rotate_inv(q_p, x_child_com_world - x_anchor_world)

        # Wrench shift anchor -> CoM.
        F_linear = wp.vec3(
            joint_f[qd_start + 0],
            joint_f[qd_start + 1],
            joint_f[qd_start + 2],
        )
        shift = wp.cross(r_child_com_parent, F_linear)
        joint_f[qd_start + 3] = joint_f[qd_start + 3] - shift[0]
        joint_f[qd_start + 4] = joint_f[qd_start + 4] - shift[1]
        joint_f[qd_start + 5] = joint_f[qd_start + 5] - shift[2]

        # Rotate the wrench from joint-parent frame to world frame.
        # Newton's public convention (Model.joint_f) requires world-frame forces
        # at CoM for FREE/DISTANCE joints. q_p is the parent-frame orientation
        # in world. Rotation commutes with the subsequent negation, so applying
        # it here is equivalent to applying it after the sign flip.
        f_lin_parent = wp.vec3(joint_f[qd_start + 0], joint_f[qd_start + 1], joint_f[qd_start + 2])
        f_ang_parent = wp.vec3(joint_f[qd_start + 3], joint_f[qd_start + 4], joint_f[qd_start + 5])
        f_lin_world = wp.quat_rotate(q_p, f_lin_parent)
        f_ang_world = wp.quat_rotate(q_p, f_ang_parent)
        joint_f[qd_start + 0] = f_lin_world[0]
        joint_f[qd_start + 1] = f_lin_world[1]
        joint_f[qd_start + 2] = f_lin_world[2]
        joint_f[qd_start + 3] = f_ang_world[0]
        joint_f[qd_start + 4] = f_ang_world[1]
        joint_f[qd_start + 5] = f_ang_world[2]

    # Sign flip: ``eval_rigid_tau`` outputs ``-dot(S, body_f_s)`` which is
    # the negation of the standard manipulator-equation bias. Flip every
    # per-DOF entry so the buffer stores the standard ``+g(q)`` /
    # ``+C(q, q_dot)*q_dot`` directly.
    for i in range(qd_start, qd_end):
        joint_f[i] = -joint_f[i]


# Inverse dynamics via Recursive Newton-Euler algorithm (Featherstone Table 5.1)
@wp.kernel
def eval_rigid_id(
    articulation_mask: wp.array[bool],  # can be None, mask to filter articulations
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_I_m: wp.array[wp.spatial_matrix],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    joint_X_p: wp.array[wp.transform],
    body_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    # outputs
    body_qd: wp.array[wp.spatial_vector],
    joint_S_s: wp.array[wp.spatial_vector],
    body_solve_origin: wp.array[wp.vec3],
    body_I_s: wp.array[wp.spatial_matrix],
    body_v_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    # one thread per-articulation
    index = wp.tid()

    if articulation_mask:
        if not articulation_mask[index]:
            return

    start = articulation_start[index]
    end = articulation_end[index]

    solve_origin = wp.vec3()
    if start < end:
        root = start
        root_type = joint_type[root]
        if root_type == JointType.FREE or root_type == JointType.DISTANCE:
            # Floating roots are the numerically sensitive case: translating
            # the internal frame to the root COM keeps moment arms small while
            # preserving the public COM/world twist and wrench contract.
            solve_origin = wp.transform_get_translation(body_q_com[joint_child[root]])

    # compute link velocities and coriolis forces in the internal solve frame
    for i in range(start, end):
        compute_link_velocity(
            i,
            solve_origin,
            joint_type,
            joint_parent,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_qd,
            joint_qdd,
            joint_axis,
            joint_dof_dim,
            body_I_m,
            body_q,
            body_q_com,
            joint_X_p,
            body_world,
            gravity,
            body_qd,
            joint_S_s,
            body_solve_origin,
            body_I_s,
            body_v_s,
            body_f_s,
            body_a_s,
        )


@wp.kernel
def eval_rigid_tau(
    articulation_mask: wp.array[bool],  # can be None, mask to filter articulations
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_f: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_limit_ke: wp.array[float],
    joint_limit_kd: wp.array[float],
    joint_damping: wp.array[float],
    joint_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q_com: wp.array[wp.transform],
    body_solve_origin: wp.array[wp.vec3],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    clear_body_ft_s: int,  # 0 when the caller has zeroed body_ft_s itself
    # outputs
    body_ft_s: wp.array[wp.spatial_vector],
    tau: wp.array[float],
):
    # one thread per-articulation
    index = wp.tid()

    if articulation_mask:
        if not articulation_mask[index]:
            return

    start = articulation_start[index]
    end = articulation_end[index]
    count = end - start

    # The descendant-wrench accumulator of this articulation starts from zero. Clearing it here
    # saves the caller a separate fill of the whole array, and is valid when every accumulated
    # body is the child of a joint of the same articulation. When a joint's parent body belongs
    # to another articulation, that articulation's thread could clear the entry after this one
    # has accumulated into it: the caller then zeroes the array before the launch and passes 0.
    if clear_body_ft_s != 0:
        for i in range(start, end):
            body_ft_s[joint_child[i]] = wp.spatial_vector()

    # compute joint forces
    for offset in range(count):
        # for backwards traversal
        i = end - offset - 1

        type = joint_type[i]
        parent = joint_parent[i]
        child = joint_child[i]
        dof_start = joint_qd_start[i]
        coord_start = joint_q_start[i]
        target_q_start = joint_target_q_start[i]
        lin_axis_count = joint_dof_dim[i, 0]
        ang_axis_count = joint_dof_dim[i, 1]

        # total forces on body
        f_b_s = body_fb_s[child]
        f_t_s = body_ft_s[child]
        f_ext_public = body_f_ext[child]
        force = wp.spatial_top(f_ext_public)
        torque_com = wp.spatial_bottom(f_ext_public)
        x_com_s = wp.transform_get_translation(body_q_com[child]) - body_solve_origin[child]
        # shift the public wrench into the solve frame locally; writing it back
        # into body_f_ext would corrupt the recompute-based adjoint
        f_ext = -wp.spatial_vector(force, torque_com + wp.cross(x_com_s, force))
        f_s = f_b_s + f_t_s + f_ext

        # compute joint-space forces, writes out tau
        jcalc_tau(
            type,
            joint_target_ke,
            joint_target_kd,
            joint_limit_ke,
            joint_limit_kd,
            joint_damping,
            joint_stiffness,
            joint_rest_q,
            joint_S_s,
            joint_q,
            joint_qd,
            joint_f,
            joint_target_q,
            joint_target_qd,
            joint_limit_lower,
            joint_limit_upper,
            coord_start,
            dof_start,
            target_q_start,
            lin_axis_count,
            ang_axis_count,
            f_s,
            tau,
        )

        # Each articulation is traversed serially by one thread, so an ordinary
        # read-modify-write keeps the accumulated wrench visible to the next
        # iteration of the backward pass.
        if parent >= 0:
            body_ft_s[parent] = body_ft_s[parent] + f_s


@wp.kernel(enable_backward=False)
def eval_rigid_id_joint_motion(
    articulation_mask: wp.array[bool],
    joint_articulation: wp.array[wp.int32],
    articulation_start: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    joint_X_p: wp.array[wp.transform],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
    joint_v_s: wp.array[wp.spatial_vector],
    joint_a_s: wp.array[wp.spatial_vector],
    body_solve_origin: wp.array[wp.vec3],
):
    """Per-joint part of :func:`eval_rigid_id`, one thread per joint.

    Writes the joint's motion subspace, its velocity ``S qd``, the part of the
    child acceleration that does not depend on the parent velocity,
    ``c_app + S qdd``, all in the articulation's solve frame, and the solve
    origin of the child body.
    """
    i = wp.tid()
    art_idx = joint_articulation[i]
    if art_idx < 0:
        return
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    root = articulation_start[art_idx]
    solve_origin = wp.vec3()
    root_type = joint_type[root]
    if root_type == JointType.FREE or root_type == JointType.DISTANCE:
        solve_origin = wp.transform_get_translation(body_q_com[joint_child[root]])

    parent = joint_parent[i]
    X_wpj = joint_X_p[i]
    if parent >= 0:
        X_wpj = body_q[parent] * X_wpj
    X_wpj_s = wp.transform(wp.transform_get_translation(X_wpj) - solve_origin, wp.transform_get_rotation(X_wpj))

    qd_start = joint_qd_start[i]
    v_j_s, c_app_s = jcalc_motion(
        joint_type[i],
        joint_axis,
        joint_q,
        joint_dof_dim[i, 0],
        joint_dof_dim[i, 1],
        X_wpj_s,
        joint_qd,
        joint_q_start[i],
        qd_start,
        joint_S_s,
    )
    if joint_qdd:
        for j in range(qd_start, joint_qd_start[i + 1]):
            c_app_s = c_app_s + joint_S_s[j] * joint_qdd[j]

    joint_v_s[i] = v_j_s
    joint_a_s[i] = c_app_s
    body_solve_origin[joint_child[i]] = solve_origin


@wp.kernel(enable_backward=False)
def eval_rigid_id_body_force(
    articulation_mask: wp.array[bool],
    joint_articulation: wp.array[wp.int32],
    joint_ancestor: wp.array[int],
    joint_child: wp.array[int],
    joint_v_s: wp.array[wp.spatial_vector],
    joint_a_s: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_q_com: wp.array[wp.transform],
    body_solve_origin: wp.array[wp.vec3],
    body_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    # outputs
    body_f_s: wp.array2d[wp.spatial_vector],
):
    """Bias wrenches of the joint's child body as in :func:`eval_rigid_id`, one thread per joint.

    Sums the child body's velocity and acceleration over the joint's ancestor
    chain. ``body_f_s[b, 0]`` is the velocity-product wrench and
    ``body_f_s[b, 1]`` the gravity wrench.
    """
    i = wp.tid()
    art_idx = joint_articulation[i]
    if art_idx < 0:
        return
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    v_s = wp.spatial_vector()
    a = i
    while a != -1:
        v_s = v_s + joint_v_s[a]
        a = joint_ancestor[a]

    a_s = wp.spatial_vector()
    v_a = v_s
    a = i
    while a != -1:
        v_j_s = joint_v_s[a]
        a_s = a_s + spatial_cross(v_a, v_j_s) + joint_a_s[a]
        v_a = v_a - v_j_s
        a = joint_ancestor[a]

    child = joint_child[i]
    X_sm = body_q_com[child]
    x_com_s = wp.transform_get_translation(X_sm) - body_solve_origin[child]
    m = body_mass[child]
    f_g = m * gravity[body_world[child]]
    I_s = transform_spatial_inertia(
        wp.transform(x_com_s, wp.transform_get_rotation(X_sm)), spatial_inertia(m, body_inertia[child])
    )
    body_f_s[child, 0] = I_s * a_s + spatial_cross_dual(v_s, I_s * v_s)
    body_f_s[child, 1] = -wp.spatial_vector(f_g, wp.cross(x_com_s, f_g))


@wp.kernel(enable_backward=False)
def eval_rigid_id_bias_tau(
    articulation_mask: wp.array[bool],
    joint_articulation: wp.array[wp.int32],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array2d[wp.spatial_vector],
    # outputs
    coriolis_tau: wp.array[float],
    gravity_tau: wp.array[float],
):
    """Joint forces ``-S^T f`` from the two subtree wrenches of :func:`eval_rigid_id_body_force`, one thread per joint.

    Matches :func:`eval_rigid_tau` with zero gains, applied forces and external
    body forces. Either output may be ``None``.
    """
    i = wp.tid()
    art_idx = joint_articulation[i]
    if art_idx < 0:
        return
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    child = joint_child[i]
    for j in range(joint_qd_start[i], joint_qd_start[i + 1]):
        if coriolis_tau:
            coriolis_tau[j] = -wp.dot(joint_S_s[j], body_f_s[child, 0])
        if gravity_tau:
            gravity_tau[j] = -wp.dot(joint_S_s[j], body_f_s[child, 1])


# builds spatial Jacobian J which is an (joint_count*6)x(dof_count) matrix
@wp.func
def rigid_jacobian(
    index: int,
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_J_start: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    # outputs
    J: wp.array[float],
):
    joint_start = articulation_start[index]
    joint_end = articulation_end[index]
    joint_count = joint_end - joint_start

    J_offset = articulation_J_start[index]

    articulation_dof_start = joint_qd_start[joint_start]
    articulation_dof_end = joint_qd_start[joint_end]
    articulation_dof_count = articulation_dof_end - articulation_dof_start

    for i in range(joint_count):
        row_start = i * 6

        j = joint_start + i
        while j != -1:
            joint_dof_start = joint_qd_start[j]
            joint_dof_end = joint_qd_start[j + 1]
            joint_dof_count = joint_dof_end - joint_dof_start

            # fill out each row of the Jacobian walking up the tree
            for dof in range(joint_dof_count):
                col = (joint_dof_start - articulation_dof_start) + dof
                S = joint_S_s[joint_dof_start + dof]

                for k in range(6):
                    J[J_offset + dense_index(articulation_dof_count, row_start + k, col)] = S[k]

            j = joint_ancestor[j]


@wp.kernel
def eval_rigid_jacobian(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_J_start: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    # outputs
    J: wp.array[float],
):
    # one thread per-articulation
    rigid_jacobian(
        wp.tid(),
        articulation_start,
        articulation_end,
        articulation_J_start,
        joint_ancestor,
        joint_qd_start,
        joint_S_s,
        J,
    )


@wp.func
def spatial_mass(
    body_I_s: wp.array[wp.spatial_matrix],
    joint_start: int,
    joint_count: int,
    M_start: int,
    # outputs
    M: wp.array[float],
):
    stride = joint_count * 6
    for l in range(joint_count):
        I = body_I_s[joint_start + l]
        for i in range(6):
            for j in range(6):
                M[M_start + dense_index(stride, l * 6 + i, l * 6 + j)] = I[i, j]


@wp.kernel
def eval_rigid_mass(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_M_start: wp.array[int],
    body_I_s: wp.array[wp.spatial_matrix],
    # outputs
    M: wp.array[float],
):
    # one thread per-articulation
    index = wp.tid()

    joint_start = articulation_start[index]
    joint_end = articulation_end[index]
    joint_count = joint_end - joint_start

    M_offset = articulation_M_start[index]

    spatial_mass(body_I_s, joint_start, joint_count, M_offset, M)


@wp.func
def dense_gemm(
    m: int,
    n: int,
    p: int,
    transpose_A: bool,
    transpose_B: bool,
    A_start: int,
    B_start: int,
    C_start: int,
    A: wp.array[float],
    B: wp.array[float],
    # outputs
    C: wp.array[float],
):
    # multiply a `m x p` matrix A by a `p x n` matrix B to produce a `m x n` matrix C
    for i in range(m):
        for j in range(n):
            sum = float(0.0)
            for k in range(p):
                if transpose_A:
                    a_i = k * m + i
                else:
                    a_i = i * p + k
                if transpose_B:
                    b_j = j * p + k
                else:
                    b_j = k * n + j
                sum += A[A_start + a_i] * B[B_start + b_j]

            C[C_start + i * n + j] = sum


def _create_inertia_matrix_func(num_joints: int, num_dofs: int):
    @wp.func
    def eval_inertia_matrix_tile(J: wp.array2d[float], M: wp.array2d[float]):
        # Accumulate H = J^T M J per 6x6 diagonal block of M; forming P = M J with tile_assign() breaks the adjoint.
        H = wp.tile_zeros(shape=(num_dofs, num_dofs), dtype=float, storage="shared")
        for i in range(num_joints):
            M_body = wp.tile_load(M, shape=(6, 6), offset=(i * 6, i * 6))
            J_body = wp.tile_load(J, shape=(6, num_dofs), offset=(i * 6, 0))
            wp.tile_matmul(wp.tile_transpose(J_body), wp.tile_matmul(M_body, J_body), H)
        return H

    return eval_inertia_matrix_tile


@cache
def create_inertia_matrix_kernel(num_joints: int, num_dofs: int):
    eval_inertia_matrix_tile = _create_inertia_matrix_func(num_joints, num_dofs)

    @wp.kernel(module="unique")
    def eval_dense_gemm_tile(J: wp.array3d[float], M: wp.array3d[float], H: wp.array3d[float]):
        idx = wp.tid()
        wp.tile_store(H[idx], eval_inertia_matrix_tile(J[idx], M[idx]))

    return eval_dense_gemm_tile


@cache
def create_inertia_matrix_cholesky_kernel(num_joints: int, num_dofs: int):
    eval_inertia_matrix_tile = _create_inertia_matrix_func(num_joints, num_dofs)

    @wp.kernel(module="unique")
    def eval_dense_gemm_and_cholesky_tile(
        J: wp.array3d[float],
        M: wp.array3d[float],
        group_to_art: wp.array[int],
        articulation_dof_start: wp.array[int],
        armature: wp.array[float],
        H: wp.array3d[float],
        L: wp.array3d[float],
    ):
        idx = wp.tid()
        H_tile = eval_inertia_matrix_tile(J[idx], M[idx])
        wp.tile_store(H[idx], H_tile)

        R = wp.tile_load(armature, shape=num_dofs, offset=articulation_dof_start[group_to_art[idx]], storage="shared")
        wp.tile_store(L[idx], wp.tile_cholesky(wp.tile_diag_add(H_tile, R)))

    return eval_dense_gemm_and_cholesky_tile


@wp.kernel
def eval_dense_gemm_batched(
    m: wp.array[int],
    n: wp.array[int],
    p: wp.array[int],
    transpose_A: bool,
    transpose_B: bool,
    A_start: wp.array[int],
    B_start: wp.array[int],
    C_start: wp.array[int],
    A: wp.array[float],
    B: wp.array[float],
    C: wp.array[float],
):
    # on the CPU each thread computes the whole matrix multiply
    # on the GPU each block computes the multiply with one output per-thread
    batch = wp.tid()  # /kNumThreadsPerBlock;

    dense_gemm(
        m[batch],
        n[batch],
        p[batch],
        transpose_A,
        transpose_B,
        A_start[batch],
        B_start[batch],
        C_start[batch],
        A,
        B,
        C,
    )


@wp.func
def dense_cholesky(
    n: int,
    A: wp.array[float],
    R: wp.array[float],
    A_start: int,
    R_start: int,
    # outputs
    L: wp.array[float],
):
    # compute the Cholesky factorization of A = L L^T with diagonal regularization R
    for j in range(n):
        s = A[A_start + dense_index(n, j, j)] + R[R_start + j]

        for k in range(j):
            r = L[A_start + dense_index(n, j, k)]
            s -= r * r

        s = wp.sqrt(s)
        invS = 1.0 / s

        L[A_start + dense_index(n, j, j)] = s

        for i in range(j + 1, n):
            s = A[A_start + dense_index(n, i, j)]

            for k in range(j):
                s -= L[A_start + dense_index(n, i, k)] * L[A_start + dense_index(n, j, k)]

            L[A_start + dense_index(n, i, j)] = s * invS


@wp.func_grad(dense_cholesky)
def adj_dense_cholesky(
    n: int,
    A: wp.array[float],
    R: wp.array[float],
    A_start: int,
    R_start: int,
    # outputs
    L: wp.array[float],
):
    # nop: adj_dense_solve differentiates through (A^-1)b = x and deposits
    # directly into adjoint[A] and adjoint[R]
    pass


@wp.kernel
def eval_dense_cholesky_batched(
    A_starts: wp.array[int],
    A_dim: wp.array[int],
    R_starts: wp.array[int],
    A: wp.array[float],
    R: wp.array[float],
    L: wp.array[float],
):
    batch = wp.tid()

    n = A_dim[batch]
    A_start = A_starts[batch]
    R_start = R_starts[batch]

    dense_cholesky(n, A, R, A_start, R_start, L)


@wp.kernel
def eval_rigid_inertia_cholesky(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_J_start: wp.array[int],
    articulation_M_start: wp.array[int],
    articulation_H_start: wp.array[int],
    articulation_dof_start: wp.array[int],
    M_rows: wp.array[int],
    J_rows: wp.array[int],
    J_cols: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_s: wp.array[wp.spatial_matrix],
    R: wp.array[float],
    # outputs
    J: wp.array[float],
    M: wp.array[float],
    P: wp.array[float],
    H: wp.array[float],
    L: wp.array[float],
):
    """Joint-space inertia of one articulation per thread and its Cholesky factor, in one launch.

    Builds ``J`` and ``M``, forms ``P = M J`` and ``H = J^T P`` and factors ``H + diag(R)``: the
    same functions in the same order as :func:`eval_rigid_jacobian`, :func:`eval_rigid_mass`, two
    :func:`eval_dense_gemm_batched` launches and :func:`eval_dense_cholesky_batched`. Each thread
    only reads and writes the blocks of its own articulation.
    """
    index = wp.tid()

    rigid_jacobian(
        index, articulation_start, articulation_end, articulation_J_start, joint_ancestor, joint_qd_start, joint_S_s, J
    )

    joint_start = articulation_start[index]
    joint_count = articulation_end[index] - joint_start
    M_start = articulation_M_start[index]
    J_start = articulation_J_start[index]
    H_start = articulation_H_start[index]
    spatial_mass(body_I_s, joint_start, joint_count, M_start, M)

    dense_gemm(M_rows[index], J_cols[index], J_rows[index], False, False, M_start, J_start, J_start, M, J, P)
    dense_gemm(J_cols[index], J_cols[index], J_rows[index], True, False, J_start, J_start, H_start, J, P, H)
    dense_cholesky(J_cols[index], H, R, H_start, articulation_dof_start[index], L)


@wp.func
def dense_subs(
    n: int,
    L_start: int,
    b_start: int,
    L: wp.array[float],
    b: wp.array[float],
    # outputs
    x: wp.array[float],
):
    # Solves (L L^T) x = b for x given the Cholesky factor L
    # forward substitution solves the lower triangular system L y = b for y
    for i in range(n):
        s = b[b_start + i]

        for j in range(i):
            s -= L[L_start + dense_index(n, i, j)] * x[b_start + j]

        x[b_start + i] = s / L[L_start + dense_index(n, i, i)]

    # backward substitution solves the upper triangular system L^T x = y for x
    for i in range(n - 1, -1, -1):
        s = x[b_start + i]

        for j in range(i + 1, n):
            s -= L[L_start + dense_index(n, j, i)] * x[b_start + j]

        x[b_start + i] = s / L[L_start + dense_index(n, i, i)]


@wp.func
def dense_solve(
    n: int,
    L_start: int,
    b_start: int,
    A: wp.array[float],
    R: wp.array[float],
    R_start: int,
    L: wp.array[float],
    b: wp.array[float],
    # outputs
    x: wp.array[float],
    tmp: wp.array[float],
):
    # helper function to include adjoint-only arguments (A, R, tmp) for the
    # backward pass
    dense_subs(n, L_start, b_start, L, b, x)


@wp.func_grad(dense_solve)
def adj_dense_solve(
    n: int,
    L_start: int,
    b_start: int,
    A: wp.array[float],
    R: wp.array[float],
    R_start: int,
    L: wp.array[float],
    b: wp.array[float],
    # outputs
    x: wp.array[float],
    tmp: wp.array[float],
):
    # adjoint[L] is intentionally not checked - see the deposit below
    if not tmp or not wp.adjoint[x] or not wp.adjoint[A]:
        return
    for i in range(n):
        tmp[b_start + i] = 0.0

    dense_subs(n, L_start, b_start, L, wp.adjoint[x], tmp)

    for i in range(n):
        wp.adjoint[b][b_start + i] += tmp[b_start + i]

    # dense_cholesky reads only the lower triangle of A, so deposit the
    # symmetrized gradient -(tmp x^T + x tmp^T) there; L is internal and gets
    # no adjoint
    for i in range(n):
        for j in range(i + 1):
            g = -tmp[b_start + i] * x[b_start + j]
            if i != j:
                g -= tmp[b_start + j] * x[b_start + i]
            wp.adjoint[A][L_start + dense_index(n, i, j)] += g

    # R (armature) is added to the diagonal before factorization; this is also
    # its only gradient route on the fused tile path
    if wp.adjoint[R]:
        for i in range(n):
            wp.adjoint[R][R_start + i] += -tmp[b_start + i] * x[b_start + i]


@wp.kernel
def eval_dense_solve_batched(
    L_start: wp.array[int],
    L_dim: wp.array[int],
    b_start: wp.array[int],
    A: wp.array[float],
    R: wp.array[float],
    R_start: wp.array[int],
    L: wp.array[float],
    b: wp.array[float],
    # outputs
    x: wp.array[float],
    tmp: wp.array[float],
):
    batch = wp.tid()

    dense_solve(L_dim[batch], L_start[batch], b_start[batch], A, R, R_start[batch], L, b, x, tmp)


@wp.kernel
def integrate_generalized_joints(
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_X_c: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_qdd: wp.array[float],
    dt: float,
    # outputs
    joint_q_new: wp.array[float],
    joint_qd_new: wp.array[float],
):
    # one thread per-articulation
    index = wp.tid()

    type = joint_type[index]
    parent = joint_parent[index]
    child = joint_child[index]
    coord_start = joint_q_start[index]
    dof_start = joint_qd_start[index]
    lin_axis_count = joint_dof_dim[index, 0]
    ang_axis_count = joint_dof_dim[index, 1]

    jcalc_integrate(
        parent,
        joint_X_c[index],
        body_com[child],
        type,
        joint_q,
        joint_qd,
        joint_qdd,
        coord_start,
        dof_start,
        lin_axis_count,
        ang_axis_count,
        dt,
        joint_q_new,
        joint_qd_new,
    )


@wp.func
def integrate_body_pose_from_com_twist(
    X_wb: wp.transform,
    body_com: wp.vec3,
    qd_com_world: wp.spatial_vector,
    dt: float,
):
    q = wp.transform_get_rotation(X_wb)
    x_com = wp.transform_point(X_wb, body_com)

    v_com = wp.spatial_top(qd_com_world)
    w = wp.spatial_bottom(qd_com_world)

    drdt = wp.quat(w, 0.0) * q * 0.5
    q_new = wp.normalize(q + drdt * dt)
    x_com_new = x_com + v_com * dt
    x_origin_new = x_com_new - wp.quat_rotate(q_new, body_com)

    return wp.transform(x_origin_new, q_new)


@wp.kernel
def correct_free_distance_body_pose_from_world_twist(
    joint_indices: wp.array[int],
    joint_child: wp.array[int],
    body_com: wp.array[wp.vec3],
    body_q_in: wp.array[wp.transform],
    body_qd_out: wp.array[wp.spatial_vector],
    body_q_out: wp.array[wp.transform],
    dt: float,
):
    joint_id = joint_indices[wp.tid()]
    child = joint_child[joint_id]
    body_q_out[child] = integrate_body_pose_from_com_twist(body_q_in[child], body_com[child], body_qd_out[child], dt)


@wp.kernel
def zero_kinematic_joint_qdd(
    joint_child: wp.array[int],
    body_flags: wp.array[wp.int32],
    joint_qd_start: wp.array[int],
    joint_qdd: wp.array[float],
):
    """Zero joint accelerations for joints whose child body is kinematic."""
    joint_id = wp.tid()
    child = joint_child[joint_id]
    if (body_flags[child] & BodyFlags.KINEMATIC) == 0:
        return

    dof_start = joint_qd_start[joint_id]
    dof_end = joint_qd_start[joint_id + 1]
    for i in range(dof_start, dof_end):
        joint_qdd[i] = 0.0


@wp.kernel
def copy_kinematic_joint_state(
    joint_child: wp.array[int],
    body_flags: wp.array[wp.int32],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q_in: wp.array[float],
    joint_qd_in: wp.array[float],
    joint_q_out: wp.array[float],
    joint_qd_out: wp.array[float],
):
    """Copy prescribed joint state through the solve for kinematic child bodies."""
    joint_id = wp.tid()
    child = joint_child[joint_id]
    if (body_flags[child] & BodyFlags.KINEMATIC) == 0:
        return

    q_start = joint_q_start[joint_id]
    q_end = joint_q_start[joint_id + 1]
    for i in range(q_start, q_end):
        joint_q_out[i] = joint_q_in[i]

    qd_start = joint_qd_start[joint_id]
    qd_end = joint_qd_start[joint_id + 1]
    for i in range(qd_start, qd_end):
        joint_qd_out[i] = joint_qd_in[i]


# ============================================================================
# Forward Kinematics with Velocity Conversion for Featherstone
# ============================================================================
# Featherstone keeps FREE/DISTANCE joint speeds in its internal spatial-twist
# basis, but the public Newton state stores COM-referenced body twists. This
# helper evaluates FK from the internal joint_qd basis and writes public body_qd.


@wp.func
def eval_single_articulation_fk_with_velocity_conversion(
    joint_start: int,
    joint_end: int,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    # outputs
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    for i in range(joint_start, joint_end):
        parent = joint_parent[i]
        child = joint_child[i]

        # compute transform across the joint
        type = joint_type[i]

        X_pj = joint_X_p[i]
        X_cj = joint_X_c[i]

        q_start = joint_q_start[i]
        qd_start = joint_qd_start[i]
        lin_axis_count = joint_dof_dim[i, 0]
        ang_axis_count = joint_dof_dim[i, 1]

        X_j = wp.transform_identity()
        v_j = wp.spatial_vector(wp.vec3(), wp.vec3())

        if type == JointType.PRISMATIC:
            axis = joint_axis[qd_start]

            q = joint_q[q_start]
            qd = joint_qd[qd_start]

            X_j = wp.transform(axis * q, wp.quat_identity())
            v_j = wp.spatial_vector(axis * qd, wp.vec3())

        if type == JointType.REVOLUTE:
            axis = joint_axis[qd_start]

            q = joint_q[q_start]
            qd = joint_qd[qd_start]

            X_j = wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, q))
            v_j = wp.spatial_vector(wp.vec3(), axis * qd)

        if type == JointType.BALL:
            r = wp.quat(joint_q[q_start + 0], joint_q[q_start + 1], joint_q[q_start + 2], joint_q[q_start + 3])

            w = wp.vec3(joint_qd[qd_start + 0], joint_qd[qd_start + 1], joint_qd[qd_start + 2])

            X_j = wp.transform(wp.vec3(), r)
            v_j = wp.spatial_vector(wp.vec3(), w)

        if type == JointType.FREE or type == JointType.DISTANCE:
            t = wp.transform(
                wp.vec3(joint_q[q_start + 0], joint_q[q_start + 1], joint_q[q_start + 2]),
                wp.quat(joint_q[q_start + 3], joint_q[q_start + 4], joint_q[q_start + 5], joint_q[q_start + 6]),
            )

            v = wp.spatial_vector(
                wp.vec3(joint_qd[qd_start + 0], joint_qd[qd_start + 1], joint_qd[qd_start + 2]),
                wp.vec3(joint_qd[qd_start + 3], joint_qd[qd_start + 4], joint_qd[qd_start + 5]),
            )

            X_j = t
            v_j = v

        if type == JointType.D6:
            pos = wp.vec3(0.0)
            rot = wp.quat_identity()
            vel_v = wp.vec3(0.0)
            vel_w = wp.vec3(0.0)

            # unroll for loop to ensure joint actions remain differentiable
            # (since differentiating through a for loop that updates a local variable is not supported)

            if lin_axis_count > 0:
                axis = joint_axis[qd_start + 0]
                pos += axis * joint_q[q_start + 0]
                vel_v += axis * joint_qd[qd_start + 0]
            if lin_axis_count > 1:
                axis = joint_axis[qd_start + 1]
                pos += axis * joint_q[q_start + 1]
                vel_v += axis * joint_qd[qd_start + 1]
            if lin_axis_count > 2:
                axis = joint_axis[qd_start + 2]
                pos += axis * joint_q[q_start + 2]
                vel_v += axis * joint_qd[qd_start + 2]

            iq = q_start + lin_axis_count
            iqd = qd_start + lin_axis_count
            if ang_axis_count == 1:
                axis = joint_axis[iqd]
                rot = wp.quat_from_axis_angle(axis, joint_q[iq])
                vel_w = joint_qd[iqd] * axis
            if ang_axis_count == 2:
                rot, vel_w = compute_2d_rotational_dofs(
                    joint_axis[iqd + 0],
                    joint_axis[iqd + 1],
                    joint_q[iq + 0],
                    joint_q[iq + 1],
                    joint_qd[iqd + 0],
                    joint_qd[iqd + 1],
                )
            if ang_axis_count == 3:
                rot, vel_w = compute_3d_rotational_dofs(
                    joint_axis[iqd + 0],
                    joint_axis[iqd + 1],
                    joint_axis[iqd + 2],
                    joint_q[iq + 0],
                    joint_q[iq + 1],
                    joint_q[iq + 2],
                    joint_qd[iqd + 0],
                    joint_qd[iqd + 1],
                    joint_qd[iqd + 2],
                )

            X_j = wp.transform(pos, rot)
            v_j = wp.spatial_vector(vel_v, vel_w)

        # transform from world to parent joint anchor frame
        X_wpj = X_pj
        if parent >= 0:
            X_wp = body_q[parent]
            X_wpj = X_wp * X_wpj

        # transform from world to joint anchor frame at child body
        X_wcj = X_wpj * X_j
        # transform from world to child body frame
        X_wc = X_wcj * wp.transform_inverse(X_cj)

        x_child_origin = wp.transform_get_translation(X_wc)
        v_parent_origin = wp.vec3()
        w_parent = wp.vec3()
        if parent >= 0:
            v_wp = body_qd[parent]
            w_parent = wp.spatial_bottom(v_wp)
            v_parent_origin = com_twist_to_point_velocity(v_wp, X_wp, body_com[parent], x_child_origin)
        linear_joint_world = wp.transform_vector(X_wpj, wp.spatial_top(v_j))
        angular_joint_world = wp.transform_vector(X_wpj, wp.spatial_bottom(v_j))
        if type == JointType.FREE or type == JointType.DISTANCE:
            v_j_world = transform_twist(X_wpj, v_j)
            linear_joint_origin = velocity_at_point(v_j_world, x_child_origin)
            angular_joint_world = wp.spatial_bottom(v_j_world)
        else:
            child_origin_offset_world = x_child_origin - wp.transform_get_translation(X_wcj)
            linear_joint_origin = linear_joint_world + wp.cross(angular_joint_world, child_origin_offset_world)

        v_wc_origin = wp.spatial_vector(v_parent_origin + linear_joint_origin, w_parent + angular_joint_world)

        body_q[child] = X_wc
        body_qd[child] = origin_twist_to_com_twist(v_wc_origin, X_wc, body_com[child])


@wp.kernel
def eval_articulation_fk_with_velocity_conversion(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_count: int,  # total number of articulations
    articulation_mask: wp.array[
        bool
    ],  # used to enable / disable FK for an articulation, if None then treat all as enabled
    articulation_indices: wp.array[int],  # can be None, articulation indices to process
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    # outputs
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    tid = wp.tid()

    # Determine which articulation to process
    if articulation_indices:
        # Using indices - get actual articulation ID from array
        articulation_id = articulation_indices[tid]
    else:
        # No indices - articulation ID is just the thread index
        articulation_id = tid

    # Bounds check
    if articulation_id < 0 or articulation_id >= articulation_count:
        return  # Invalid articulation index

    # early out if disabling FK for this articulation
    if articulation_mask:
        if not articulation_mask[articulation_id]:
            return

    joint_start = articulation_start[articulation_id]
    joint_end = articulation_end[articulation_id]

    eval_single_articulation_fk_with_velocity_conversion(
        joint_start,
        joint_end,
        joint_q,
        joint_qd,
        joint_q_start,
        joint_qd_start,
        joint_type,
        joint_parent,
        joint_child,
        joint_X_p,
        joint_X_c,
        joint_axis,
        joint_dof_dim,
        body_com,
        # outputs
        body_q,
        body_qd,
    )


@wp.kernel
def eval_articulation_fk_with_velocity_conversion_from_joint(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_indices: wp.array[int],
    articulation_joint_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    # outputs
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    articulation_id = articulation_indices[tid]
    joint_start = articulation_joint_start[tid]
    joint_end = articulation_end[articulation_id]

    eval_single_articulation_fk_with_velocity_conversion(
        joint_start,
        joint_end,
        joint_q,
        joint_qd,
        joint_q_start,
        joint_qd_start,
        joint_type,
        joint_parent,
        joint_child,
        joint_X_p,
        joint_X_c,
        joint_axis,
        joint_dof_dim,
        body_com,
        # outputs
        body_q,
        body_qd,
    )


def eval_fk_with_velocity_conversion(
    model: Model,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    state: State,
    mask: wp.array[bool] | None = None,
    indices: wp.array[int] | None = None,
):
    """
    Evaluates Featherstone FK from internal free-joint speeds and writes public body twists.

    This helper mirrors :func:`newton.eval_fk`, but it expects Featherstone's
    internal FREE/DISTANCE ``joint_qd`` convention as input and still writes
    the public COM-referenced :attr:`State.body_qd` output.

    Args:
        model: The model to evaluate.
        joint_q: Generalized joint position coordinates, shape [joint_coord_count], float
        joint_qd: Generalized joint velocity coordinates, shape [joint_dof_count], float
        state: The state to update.
        mask: The mask to use to enable / disable FK for an articulation. If None then treat all as enabled, shape [articulation_count], bool
        indices: Integer indices of articulations to update. If None, updates all articulations.
                        Cannot be used together with mask parameter.
    """
    # Validate inputs
    if mask is not None and indices is not None:
        raise ValueError("Cannot specify both mask and indices parameters")

    # Determine launch dimensions
    if indices is not None:
        num_articulations = len(indices)
    else:
        num_articulations = model.articulation_count

    wp.launch(
        kernel=eval_articulation_fk_with_velocity_conversion,
        dim=num_articulations,
        inputs=[
            model.articulation_start,
            model.articulation_end,
            model.articulation_count,
            mask,
            indices,
            joint_q,
            joint_qd,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.joint_axis,
            model.joint_dof_dim,
            model.body_com,
        ],
        outputs=[
            state.body_q,
            state.body_qd,
        ],
        device=model.device,
    )


def eval_fk_with_velocity_conversion_from_joint_starts(
    model: Model,
    articulation_indices: wp.array[int],
    articulation_joint_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    state: State,
):
    assert len(articulation_indices) == len(articulation_joint_start)

    wp.launch(
        kernel=eval_articulation_fk_with_velocity_conversion_from_joint,
        dim=len(articulation_indices),
        inputs=[
            model.articulation_start,
            model.articulation_end,
            articulation_indices,
            articulation_joint_start,
            joint_q,
            joint_qd,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.joint_axis,
            model.joint_dof_dim,
            model.body_com,
        ],
        outputs=[
            state.body_q,
            state.body_qd,
        ],
        device=model.device,
    )


@wp.kernel
def compute_body_parent_f(
    body_q_com: wp.array[wp.transform],
    body_solve_origin: wp.array[wp.vec3],
    body_f_s: wp.array[wp.spatial_vector],
    body_ft_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    # output
    body_parent_f: wp.array[wp.spatial_vector],
):
    """Populate a body-parent-wrench output from Featherstone's RNEA backward pass.

    The Featherstone backward pass leaves the per-body spatial wrench
    decomposed across three buffers:

    * ``body_f_s = I*a + spatial_cross_dual(v, I*v) - f_g_s``  (inertial bias minus gravity)
    * ``body_ft_s``                          (accumulated descendant wrenches)
    * ``body_f_ext``                         (external + contact wrenches in
      the public convention: world-frame force, torque referenced to the
      body COM -- ``State.body_f`` plus contact and FREE/DISTANCE wrenches)

    ``body_f_s`` and ``body_ft_s`` are in Featherstone's internal solve
    frame, but ``body_f_ext`` is not, so this kernel applies the same
    solve-frame shift and negation as ``eval_rigid_tau`` before summing.
    Their sum is the spatial
    wrench transmitted from the parent through the inbound joint, still in
    the solve frame. For floating-root articulations this frame is
    translated to the root COM; for other roots it remains at the world
    origin. We translate it to the body's COM (matching
    :class:`SolverMuJoCo` and the ``SolverBase.Observables.body_parent_f``
    convention -- linear ``[N]`` first, torque ``[N·m]`` referenced to the
    COM, both in world frame).

    The kernel does not special-case roots: it writes the same
    RNEA-backward-pass sum for every body.  For a FREE-jointed body that
    has no kinematic parent the value is whatever wrench the recursion
    produces -- e.g. the residual needed to balance gravity against
    contacts/external forces in equilibrium, or the gyroscopic
    ``v x* (I*v)`` term during tumbling.  Treat it as a diagnostic
    rather than a true joint reaction in that case.
    """
    tid = wp.tid()

    f_ext_public = body_f_ext[tid]
    force = wp.spatial_top(f_ext_public)
    torque_com = wp.spatial_bottom(f_ext_public)
    r_com = wp.transform_get_translation(body_q_com[tid]) - body_solve_origin[tid]
    # same solve-frame shift and negation as eval_rigid_tau
    f_ext = -wp.spatial_vector(force, torque_com + wp.cross(r_com, force))

    f_s = body_f_s[tid] + body_ft_s[tid] + f_ext
    f_lin = wp.spatial_top(f_s)
    f_ang_at_origin = wp.spatial_bottom(f_s)

    f_ang_at_com = f_ang_at_origin - wp.cross(r_com, f_lin)

    body_parent_f[tid] = wp.spatial_vector(f_lin, f_ang_at_com)
