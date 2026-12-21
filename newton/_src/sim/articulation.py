# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings

import warp as wp

from ..exceptions import NewtonDeprecationWarning
from ..math import quat_decompose, transform_twist, velocity_at_point
from .enums import BodyFlags, JointType
from .model import Model
from .state import State


@wp.func
def com_twist_to_point_velocity(qd: wp.spatial_vector, X_wb: wp.transform, body_com: wp.vec3, point: wp.vec3):
    """Evaluate a point velocity from a COM-referenced body twist."""
    return velocity_at_point(qd, point - wp.transform_point(X_wb, body_com))


@wp.func
def origin_twist_to_com_twist(qd: wp.spatial_vector, X_wb: wp.transform, body_com: wp.vec3):
    """Shift an origin-referenced body twist to the body COM."""
    omega = wp.spatial_bottom(qd)
    v_com = velocity_at_point(qd, wp.transform_vector(X_wb, body_com))
    return wp.spatial_vector(v_com, omega)


@wp.func
def com_twist_to_origin_twist(qd: wp.spatial_vector, X_wb: wp.transform, body_com: wp.vec3):
    """Shift a COM-referenced body twist to the body origin."""
    omega = wp.spatial_bottom(qd)
    v_origin = wp.spatial_top(qd) - wp.cross(omega, wp.transform_vector(X_wb, body_com))
    return wp.spatial_vector(v_origin, omega)


@wp.func
def transform_2d_rotational_axes(
    axis_0: wp.vec3,
    axis_1: wp.vec3,
    q0: float,
):
    """Returns the two world-space angular axes of a 2D rotational joint at coordinate ``q0``.

    These are the per-DOF angular Jacobian columns: ``axis_0`` and ``axis_1`` transported through the
    rotation about ``axis_0``. The axes need not be orthogonal.
    """
    a1 = wp.quat_rotate(wp.quat_from_axis_angle(axis_0, q0), axis_1)
    return axis_0, a1


@wp.func
def compute_2d_rotational_dofs(
    axis_0: wp.vec3,
    axis_1: wp.vec3,
    q0: float,
    q1: float,
    qd0: float,
    qd1: float,
):
    """
    Computes the rotation quaternion and 3D angular velocity given the joint axes, coordinates and velocities.

    The axes need not be orthogonal.
    """
    a0, a1 = transform_2d_rotational_axes(axis_0, axis_1, q0)

    q_0 = wp.quat_from_axis_angle(a0, q0)
    q_1 = wp.quat_from_axis_angle(a1, q1)

    rot = q_1 * q_0

    vel = a0 * qd0 + a1 * qd1

    return rot, vel


@wp.func
def invert_2d_rotational_dofs(
    axis_0: wp.vec3,
    axis_1: wp.vec3,
    q_p: wp.quat,
    q_c: wp.quat,
    w_err: wp.vec3,
):
    """
    Computes generalized joint position and velocity coordinates for a 2D rotational joint given the joint axes, relative orientations and angular velocity differences between the two bodies the joint connects.

    Decomposes in the order ``(axis_0, axis_0 x axis_1, axis_1)``, so the locked rotation is the middle angle
    and both joint coordinates cover their full range.
    """
    qs, qds = invert_3d_rotational_dofs(axis_0, wp.cross(axis_0, axis_1), axis_1, q_p, q_c, w_err)
    return wp.vec2(qs[0], qs[2]), wp.vec2(qds[0], qds[2])


@wp.func
def transform_3d_rotational_axes(
    axis_0: wp.vec3,
    axis_1: wp.vec3,
    axis_2: wp.vec3,
    q0: float,
    q1: float,
):
    """Returns the three world-space angular axes of a 3D rotational joint at coordinates ``(q0, q1)``.

    These are the per-DOF angular Jacobian columns of the intrinsic-Euler chain: ``axis_0`` and each
    later axis transported through the rotations applied before it. Matches the axis transport in
    :func:`compute_3d_rotational_dofs` exactly.
    """
    q_0 = wp.quat_from_axis_angle(axis_0, q0)

    axis_1_w = wp.quat_rotate(q_0, axis_1)
    q_1 = wp.quat_from_axis_angle(axis_1_w, q1)

    axis_2_w = wp.quat_rotate(q_1 * q_0, axis_2)

    return axis_0, axis_1_w, axis_2_w


@wp.func
def compute_3d_rotational_dofs(
    axis_0: wp.vec3,
    axis_1: wp.vec3,
    axis_2: wp.vec3,
    q0: float,
    q1: float,
    q2: float,
    qd0: float,
    qd1: float,
    qd2: float,
):
    """
    Computes the rotation quaternion and 3D angular velocity given the joint axes, coordinates and velocities.

    The axes need not be orthogonal or right-handed.
    """
    axis_0_w, axis_1_w, axis_2_w = transform_3d_rotational_axes(axis_0, axis_1, axis_2, q0, q1)

    q_0 = wp.quat_from_axis_angle(axis_0_w, q0)
    q_1 = wp.quat_from_axis_angle(axis_1_w, q1)
    q_2 = wp.quat_from_axis_angle(axis_2_w, q2)

    rot = q_2 * q_1 * q_0
    vel = axis_0_w * qd0 + axis_1_w * qd1 + axis_2_w * qd2

    return rot, vel


@wp.func
def invert_3d_rotational_dofs(
    axis_0: wp.vec3, axis_1: wp.vec3, axis_2: wp.vec3, q_p: wp.quat, q_c: wp.quat, w_err: wp.vec3
):
    """
    Computes generalized joint position and velocity coordinates for a 3D rotational joint given the joint axes, relative orientations and angular velocity differences between the two bodies the joint connects.

    Builds ``q_off`` from a canonical right-handed basis ``(axis_0, axis_1, cross(axis_0, axis_1))``
    so that the XYZ Euler decomposition is always well-defined. If the user's ``axis_2`` points opposite
    that canonical third column (left-handed triple), the third angle and velocity component are
    negated to express the result in the user's axes — the inverse of :func:`compute_3d_rotational_dofs`.
    """
    axis_2_rh = wp.cross(axis_0, axis_1)
    s = float(1.0)
    if wp.dot(axis_2_rh, axis_2) < 0.0:
        s = float(-1.0)

    q_off = wp.quat_from_matrix(wp.matrix_from_cols(axis_0, axis_1, axis_2_rh))
    q_pc = wp.quat_inverse(q_off) * wp.quat_inverse(q_p) * q_c * q_off

    # decompose to a compound rotation each axis in the canonical right-handed basis
    angles = quat_decompose(q_pc)

    # find rotation axes (canonical right-handed basis)
    local_0 = wp.quat_rotate(q_off, wp.vec3(1.0, 0.0, 0.0))
    local_1 = wp.quat_rotate(q_off, wp.vec3(0.0, 1.0, 0.0))
    local_2 = wp.quat_rotate(q_off, wp.vec3(0.0, 0.0, 1.0))

    a0 = local_0
    q_0 = wp.quat_from_axis_angle(a0, angles[0])

    a1 = wp.quat_rotate(q_0, local_1)
    q_1 = wp.quat_from_axis_angle(a1, angles[1])

    a2 = wp.quat_rotate(q_1 * q_0, local_2)

    # convert angular velocity to local space
    w_err_p = wp.quat_rotate_inv(q_p, w_err)

    # given joint axes and angular velocity error, solve for joint velocities in the canonical basis
    c12 = wp.cross(a1, a2)
    c02 = wp.cross(a0, a2)
    c01 = wp.cross(a0, a1)

    velocities = wp.vec3(
        wp.dot(w_err_p, c12) / wp.dot(a0, c12),
        wp.dot(w_err_p, c02) / wp.dot(a1, c02),
        wp.dot(w_err_p, c01) / wp.dot(a2, c01),
    )

    # Map canonical-basis result back to the user's axes: rotation/velocity around axis_2 equals
    # ``s`` times the same quantity around axis_2_rh (s = -1 iff the user's triple is left-handed).
    return wp.vec3(angles[0], angles[1], s * angles[2]), wp.vec3(velocities[0], velocities[1], s * velocities[2])


@wp.func
def eval_angular_coordinates(
    joint_axis: wp.array[wp.vec3], axis_start: int, axis_count: int, q_p: wp.quat, q_c: wp.quat
):
    """Returns the coordinates of a 2- or 3-axis angular D6 and the world-frame covectors as matrix rows.

    Covector ``k`` maps the relative angular velocity to ``dq_k/dt``, so it is also the torque direction of a
    generalized force on coordinate ``k``. For two axes, coordinate 2 is the locked rotation about their cross product.
    """
    axis_0 = joint_axis[axis_start]
    axis_1 = joint_axis[axis_start + 1]
    axis_2 = wp.cross(axis_0, axis_1)
    if axis_count == 3:
        axis_2 = joint_axis[axis_start + 2]
    else:
        # as in invert_2d_rotational_dofs: the locked rotation is the middle angle
        axis_2 = axis_1
        axis_1 = wp.cross(axis_0, axis_2)
    coords, _vels = invert_3d_rotational_dofs(axis_0, axis_1, axis_2, q_p, q_c, wp.vec3(0.0))
    a0, a1, a2 = transform_3d_rotational_axes(axis_0, axis_1, axis_2, coords[0], coords[1])
    a0 = wp.quat_rotate(q_p, a0)
    a1 = wp.quat_rotate(q_p, a1)
    a2 = wp.quat_rotate(q_p, a2)
    if axis_count == 2:
        coords = wp.vec3(coords[0], coords[2], coords[1])
        a_locked = a1
        a1 = a2
        a2 = a_locked

    # dual basis of the transported axes, bounded near gimbal lock
    det = wp.dot(a0, wp.cross(a1, a2))
    inv_det = 1.0 / (wp.sign(det) * wp.max(wp.abs(det), 1.0e-4))
    return coords, wp.matrix_from_rows(wp.cross(a1, a2), wp.cross(a2, a0), wp.cross(a0, a1)) * inv_det


@wp.func
def eval_joint_motion(
    type: int,
    q_start: int,
    qd_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
):
    X_j = wp.transform_identity()
    v_j = wp.spatial_vector(wp.vec3(), wp.vec3())

    if type == JointType.PRISMATIC:
        axis = joint_axis[qd_start]
        X_j = wp.transform(axis * joint_q[q_start], wp.quat_identity())
        v_j = wp.spatial_vector(axis * joint_qd[qd_start], wp.vec3())

    if type == JointType.REVOLUTE:
        axis = joint_axis[qd_start]
        X_j = wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, joint_q[q_start]))
        v_j = wp.spatial_vector(wp.vec3(), axis * joint_qd[qd_start])

    if type == JointType.BALL:
        X_j = wp.transform(
            wp.vec3(),
            wp.quat(joint_q[q_start], joint_q[q_start + 1], joint_q[q_start + 2], joint_q[q_start + 3]),
        )
        v_j = wp.spatial_vector(
            wp.vec3(),
            wp.vec3(joint_qd[qd_start], joint_qd[qd_start + 1], joint_qd[qd_start + 2]),
        )

    if type == JointType.FREE or type == JointType.DISTANCE or type == JointType.ROD:
        X_j = wp.transform(
            wp.vec3(joint_q[q_start], joint_q[q_start + 1], joint_q[q_start + 2]),
            wp.quat(
                joint_q[q_start + 3],
                joint_q[q_start + 4],
                joint_q[q_start + 5],
                joint_q[q_start + 6],
            ),
        )
        v_j = wp.spatial_vector(
            wp.vec3(joint_qd[qd_start], joint_qd[qd_start + 1], joint_qd[qd_start + 2]),
            wp.vec3(joint_qd[qd_start + 3], joint_qd[qd_start + 4], joint_qd[qd_start + 5]),
        )

    if type == JointType.D6:
        pos = wp.vec3(0.0)
        rot = wp.quat_identity()
        vel_v = wp.vec3(0.0)
        vel_w = wp.vec3(0.0)

        # Keep these updates unrolled so joint actions remain differentiable.
        if lin_axis_count > 0:
            axis = joint_axis[qd_start]
            pos += axis * joint_q[q_start]
            vel_v += axis * joint_qd[qd_start]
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
                joint_axis[iqd],
                joint_axis[iqd + 1],
                joint_q[iq],
                joint_q[iq + 1],
                joint_qd[iqd],
                joint_qd[iqd + 1],
            )
        if ang_axis_count == 3:
            rot, vel_w = compute_3d_rotational_dofs(
                joint_axis[iqd],
                joint_axis[iqd + 1],
                joint_axis[iqd + 2],
                joint_q[iq],
                joint_q[iq + 1],
                joint_q[iq + 2],
                joint_qd[iqd],
                joint_qd[iqd + 1],
                joint_qd[iqd + 2],
            )

        X_j = wp.transform(pos, rot)
        v_j = wp.spatial_vector(vel_v, vel_w)

    return X_j, v_j


@wp.func
def eval_joint_child_state(
    type: int,
    parent: int,
    child: int,
    X_wp: wp.transform,
    X_pj: wp.transform,
    X_cj: wp.transform,
    X_j: wp.transform,
    v_j: wp.spatial_vector,
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
):
    X_wpj = X_pj
    if parent >= 0:
        X_wpj = X_wp * X_pj

    X_wcj = X_wpj * X_j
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
    if type == JointType.FREE or type == JointType.DISTANCE or type == JointType.ROD:
        # These joint velocities are COM-referenced, while the tree recurrence is origin-referenced.
        v_joint_origin = com_twist_to_origin_twist(
            wp.spatial_vector(linear_joint_world, angular_joint_world),
            X_wc,
            body_com[child],
        )
        linear_joint_origin = wp.spatial_top(v_joint_origin)
    else:
        child_origin_offset_world = x_child_origin - wp.transform_get_translation(X_wcj)
        linear_joint_origin = linear_joint_world + wp.cross(angular_joint_world, child_origin_offset_world)

    v_wc_origin = wp.spatial_vector(
        v_parent_origin + linear_joint_origin,
        w_parent + angular_joint_world,
    )
    return X_wc, origin_twist_to_com_twist(v_wc_origin, X_wc, body_com[child])


@wp.func
def eval_single_articulation_fk(
    joint_start: int,
    joint_end: int,
    joint_order: wp.array[int],
    joint_articulation: wp.array[int],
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
    body_flags: wp.array[wp.int32],
    body_flag_filter: int,
    joint_mask: wp.array[bool],
    # outputs
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    for joint in range(joint_start, joint_end):
        i = joint
        if joint_order:
            i = joint_order[joint]
        if joint_mask:
            if not joint_mask[i]:
                # Descendants read the preserved parent pose and velocity from state.
                continue
        articulation = joint_articulation[i]
        if articulation == -1:
            continue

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

        X_j, v_j = eval_joint_motion(
            type,
            q_start,
            qd_start,
            lin_axis_count,
            ang_axis_count,
            joint_q,
            joint_qd,
            joint_axis,
        )

        X_wp = wp.transform_identity()
        if parent >= 0:
            X_wp = body_q[parent]
        X_wc, v_wc = eval_joint_child_state(
            type,
            parent,
            child,
            X_wp,
            X_pj,
            X_cj,
            X_j,
            v_j,
            body_qd,
            body_com,
        )

        if (body_flags[child] & body_flag_filter) != 0:
            body_q[child] = X_wc
            body_qd[child] = v_wc


@wp.kernel
def eval_articulation_fk(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    joint_order: wp.array[int],
    articulation_count: int,  # total number of articulations
    articulation_mask: wp.array[
        bool
    ],  # used to enable / disable FK for an articulation, if None then treat all as enabled
    articulation_indices: wp.array[int],  # can be None, articulation indices to process
    joint_articulation: wp.array[int],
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
    body_flags: wp.array[wp.int32],
    body_flag_filter: int,
    joint_mask: wp.array[bool],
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

    eval_single_articulation_fk(
        joint_start,
        joint_end,
        joint_order,
        joint_articulation,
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
        body_flags,
        body_flag_filter,
        joint_mask,
        # outputs
        body_q,
        body_qd,
    )


def _fk_prefers_tiled(model: Model) -> bool:
    """Whether CUDA FK uses the level-parallel kernel for the model's articulations."""
    from .articulation_cuda import FK_TILE_MIN_LEVEL_WIDTH  # noqa: PLC0415

    return (
        model.device.is_cuda
        and model._fk_articulation_level_start is not None
        and model._fk_level_capacity >= FK_TILE_MIN_LEVEL_WIDTH
    )


def eval_fk(
    model: Model,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    state: State | Model | object,
    mask: wp.array[bool] | None = None,
    indices: wp.array[int] | None = None,
    body_flag_filter: int = BodyFlags.ALL,
    *,
    joint_mask: wp.array[bool] | None = None,
) -> None:
    """
    Evaluates the model's forward kinematics given the joint coordinates and updates the state's body information (:attr:`State.body_q` and :attr:`State.body_qd`).

    The written :attr:`State.body_qd` values use Newton's public body-twist
    convention ``(v_com_world, omega_world)``.

    To edit a branch while preserving the rest of a simulated articulation:
    refresh stale joint coordinates with :func:`eval_ik` if needed, edit the
    desired joint coordinates, and pass a ``joint_mask`` selecting the edited
    joint and all descendants that should follow it. Use :attr:`Model.joint_ancestor`
    to identify those descendants. Selecting only the edited joint leaves its
    descendants' body poses and velocities unchanged.

    An :func:`eval_ik` / full FK round trip can change unrelated bodies when
    simulated poses or velocities do not exactly satisfy the joint constraints,
    as well as through numerical roundoff. The joint mask preserves unselected
    body state exactly instead of reconstructing it from joint coordinates.

    Args:
        model: The model to evaluate.
        joint_q: Generalized joint position coordinates, shape [joint_coord_count], float
        joint_qd: Generalized joint velocity coordinates, shape [joint_dof_count], float
        state: The state-like target to update (e.g., :class:`State` or :class:`Model`).
        mask: The mask to use to enable / disable FK for an articulation. If None then treat all as enabled, shape [articulation_count], bool
        indices: Integer indices of articulations to update. If None, updates all articulations.
            Cannot be used together with mask parameter.
        body_flag_filter: Body flag filter controlling which bodies are written to in ``state.body_q`` and
            ``state.body_qd``. Default updates both dynamic and kinematic bodies. Bodies that do not
            match the filter retain their existing values; they are not zeroed or invalidated.
        joint_mask: Optional bool array on ``model.device``, shape [joint_count]. Only selected joints
            update their child bodies; unselected joints preserve the existing body pose and velocity.
            This only selects FK writes and is independent of :attr:`Model.joint_enabled`.
            Selected joints use their parents' current state, whether preserved or updated by this call.
            Descendants are not selected automatically: include them to propagate an edit through a branch.
            Intersects with ``mask`` or ``indices`` and ``body_flag_filter``. Supports autodiff and
            graph capture, including changes to mask values between graph replays.

    Raises:
        ValueError: If both articulation filters are supplied, or ``joint_mask`` has the wrong dtype,
            shape, or device.
    """
    # Validate inputs
    if mask is not None and indices is not None:
        raise ValueError("Cannot specify both mask and indices parameters")
    if joint_mask is not None:
        if joint_mask.dtype != wp.bool or joint_mask.shape != (model.joint_count,):
            raise ValueError("joint_mask must be a bool array with shape (model.joint_count,)")
        if joint_mask.device != model.device:
            raise ValueError("joint_mask must be on the model device")

    # Determine launch dimensions
    if indices is not None:
        num_articulations = len(indices)
    else:
        num_articulations = model.articulation_count

    if num_articulations == 0:
        return

    if _fk_prefers_tiled(model):
        requires_grad = (
            model.requires_grad
            or joint_q.requires_grad
            or joint_qd.requires_grad
            or model.joint_X_p.requires_grad
            or model.joint_X_c.requires_grad
            or model.joint_axis.requires_grad
            or model.body_com.requires_grad
            or state.body_q.requires_grad
            or state.body_qd.requires_grad
        )
        if not requires_grad:
            from .articulation_cuda import TILE_BLOCK_DIM, create_eval_articulation_fk_tile  # noqa: PLC0415

            kernel = create_eval_articulation_fk_tile(
                model._fk_level_capacity,
                body_flag_filter == BodyFlags.ALL,
                joint_mask is not None,
            )
            inputs = [
                model._fk_articulation_level_start,
                model._fk_level_joint_start,
                model._fk_level_joints,
                model._fk_level_parent_pos,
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
                model.body_flags,
                body_flag_filter,
                joint_mask,
            ]
            wp.launch_tiled(
                kernel=kernel,
                dim=[num_articulations],
                block_dim=TILE_BLOCK_DIM,
                inputs=inputs,
                outputs=[state.body_q, state.body_qd],
                device=model.device,
            )
            return

    wp.launch(
        kernel=eval_articulation_fk,
        dim=num_articulations,
        inputs=[
            model.articulation_start,
            model.articulation_end,
            model._fk_joint_order,
            model.articulation_count,
            mask,
            indices,
            model.joint_articulation,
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
            model.body_flags,
            body_flag_filter,
            joint_mask,
        ],
        outputs=[
            state.body_q,
            state.body_qd,
        ],
        device=model.device,
        # Small blocks spread independent articulations across more SMs.
        block_dim=16 if model.max_joints_per_articulation <= 4 else 8,
    )


@wp.func
def reconstruct_angular_q_qd(q_pc: wp.quat, w_err: wp.vec3, X_wp: wp.transform, axis: wp.vec3):
    """
    Reconstructs the angular joint coordinates and velocities given the relative rotation and angular velocity
    between a parent and child body.

    Args:
        q_pc: The relative rotation between the parent and child body.
        w_err: The angular velocity between the parent and child body.
        X_wp: The transform from the parent body frame to the joint parent anchor frame.
        axis: The joint axis in the joint parent anchor frame.

    Returns:
        q: The joint position coordinate.
        qd: The joint velocity coordinate.
    """
    axis_p = wp.transform_vector(X_wp, axis)
    q = wp.quat_twist_angle_signed(axis, q_pc)
    qd = wp.dot(w_err, axis_p)
    return q, qd


@wp.func
def _joint_axis_residual_length(v: wp.vec3) -> float:
    """Keep small, representable residuals from underflowing when squared."""
    scale = wp.max(wp.abs(v[0]), wp.max(wp.abs(v[1]), wp.abs(v[2])))
    if scale > 0.0 and scale < wp.static(2.0**-63):
        return scale * wp.length(v / scale)
    return wp.length(v)


@wp.func
def _has_independent_component(residual: wp.vec3, scale: wp.vec3) -> bool:
    # Allow two float32 epsilons of roundoff per component. A small component
    # with no cancellation (e.g. Y in X + 1e-8 Y) still carries information.
    bound = wp.static(2.0**-22) * scale
    return wp.abs(residual[0]) > bound[0] or wp.abs(residual[1]) > bound[1] or wp.abs(residual[2]) > bound[2]


@wp.func
def _joint_axis_qr(axis_0: wp.vec3, axis_1: wp.vec3, axis_2: wp.vec3, axis_count: int):
    """Factor joint axes with pivoting and reorthogonalization; zero Q columns mark dependent axes."""
    # Keep intermediate values separate for Warp's reverse mode.
    r00 = wp.length(axis_0)
    q0 = axis_0 / r00

    original_1 = axis_1
    original_2 = axis_2
    swap_axes = bool(False)
    if axis_count == 3:
        # Use the better separated axis to avoid amplifying roundoff before the rank test.
        separation_1 = axis_1 - wp.dot(q0, axis_1) * q0
        separation_2 = axis_2 - wp.dot(q0, axis_2) * q0
        if _joint_axis_residual_length(separation_2) > _joint_axis_residual_length(separation_1):
            swap_axes = True
            axis_1 = original_2
            axis_2 = original_1
    p01 = wp.dot(q0, axis_1)
    residual_1 = axis_1 - p01 * q0
    # A second pass removes roundoff along earlier axes when the residual is small.
    c01 = wp.dot(q0, residual_1)
    corrected_1 = residual_1 - c01 * q0
    r01 = p01 + c01
    r11 = float(0.0)
    q1 = wp.vec3(0.0)
    length_1 = _joint_axis_residual_length(corrected_1)
    scale_1 = wp.abs(axis_1) + wp.abs(q0)
    if length_1 > 0.0 and _has_independent_component(corrected_1, scale_1):
        r11 = length_1
        q1 = corrected_1 / length_1

    r02 = float(0.0)
    r12 = float(0.0)
    r22 = float(0.0)
    q2 = wp.vec3(0.0)
    if axis_count == 3:
        p02 = wp.dot(q0, axis_2)
        residual_20 = axis_2 - p02 * q0
        p12 = wp.dot(q1, residual_20)
        residual_21 = residual_20 - p12 * q1
        c02 = wp.dot(q0, residual_21)
        residual_22 = residual_21 - c02 * q0
        c12 = wp.dot(q1, residual_22)
        corrected_2 = residual_22 - c12 * q1
        r02 = p02 + c02
        r12 = p12 + c12
        length_2 = _joint_axis_residual_length(corrected_2)
        # A small projection coefficient can itself be cancellation noise.
        # Bound its contribution with the full normalized basis component.
        scale_2 = wp.abs(axis_2) + wp.abs(q0) + wp.abs(q1)
        if length_2 > 0.0 and _has_independent_component(corrected_2, scale_2):
            r22 = length_2
            q2 = corrected_2 / length_2

    return wp.matrix_from_cols(q0, q1, q2), wp.mat33(r00, r01, r02, 0.0, r11, r12, 0.0, 0.0, r22), swap_axes


@wp.func
def _d6_linear_qr(joint_axis: wp.array[wp.vec3], axis_start: int, axis_count: int):
    """Factor normalized slide axes, allowing two float32 epsilons for projection roundoff."""
    axis_2 = wp.vec3(0.0)
    if axis_count == 3:
        axis_2 = joint_axis[axis_start + 2]
    return _joint_axis_qr(joint_axis[axis_start], joint_axis[axis_start + 1], axis_2, axis_count)


@wp.func
def _solve_joint_axis_qr(R: wp.mat33, rhs: wp.vec3, axis_count: int, swap_axes: bool) -> wp.vec3:
    """Back-substitute independent coordinates and leave redundant coordinates zero."""
    q2 = float(0.0)
    if axis_count == 3 and R[2, 2] > 0.0:
        q2 = rhs[2] / R[2, 2]
    q1 = float(0.0)
    if R[1, 1] > 0.0:
        q1 = (rhs[1] - R[1, 2] * q2) / R[1, 1]
    q0 = (rhs[0] - R[0, 1] * q1 - R[0, 2] * q2) / R[0, 0]
    if swap_axes:
        return wp.vec3(q0, q2, q1)
    return wp.vec3(q0, q1, q2)


@wp.func
def wrap_hinge_angle(angle: float, limit_lower: float, limit_upper: float) -> float:
    """Return ``angle + 2*pi*k`` within pi of the middle of a limit range narrower than ``2*pi``.

    A relative rotation fixes a hinge angle only modulo ``2*pi``. Angles of joints with wider or no limits are
    returned unchanged.
    """
    if limit_upper - limit_lower >= 2.0 * wp.pi:
        return angle
    two_pi = 2.0 * wp.pi
    middle = 0.5 * (limit_lower + limit_upper)
    return angle + two_pi * wp.floor((middle - angle + wp.pi) / two_pi)


@wp.kernel
def eval_articulation_ik(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_count: int,  # total number of articulations
    articulation_mask: wp.array[bool],  # can be None, mask to filter articulations
    articulation_indices: wp.array[int],  # can be None, articulation indices to process
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_axis_requires_grad: bool,
    joint_dof_dim: wp.array2d[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    body_flags: wp.array[wp.int32],
    body_flag_filter: int,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
):
    art_idx, joint_offset = wp.tid()  # articulation index and joint offset within articulation

    # Determine which articulation to process
    if articulation_indices:
        articulation_id = articulation_indices[art_idx]
    else:
        articulation_id = art_idx

    # Bounds check
    if articulation_id < 0 or articulation_id >= articulation_count:
        return  # Invalid articulation index

    # early out if disabling IK for this articulation
    if articulation_mask:
        if not articulation_mask[articulation_id]:
            return

    # Get joint range for this articulation
    joint_start = articulation_start[articulation_id]
    joint_end = articulation_end[articulation_id]

    # Check if this thread has a valid joint to process
    joint_idx = joint_start + joint_offset
    if joint_idx >= joint_end:
        return  # This thread has no joint (padding thread)

    parent = joint_parent[joint_idx]
    child = joint_child[joint_idx]
    if (body_flags[child] & body_flag_filter) == 0:
        return

    X_pj = joint_X_p[joint_idx]
    X_cj = joint_X_c[joint_idx]

    w_p = wp.vec3()
    v_p = wp.vec3()
    v_wp = wp.spatial_vector()

    # parent anchor frame in world space
    X_wpj = X_pj
    if parent >= 0:
        X_wp = body_q[parent]
        X_wpj = X_wp * X_pj

        v_wp = body_qd[parent]
        w_p = wp.spatial_bottom(v_wp)
        v_p = com_twist_to_point_velocity(v_wp, X_wp, body_com[parent], wp.transform_get_translation(X_wpj))

    # child transform and moment arm
    X_wc = body_q[child]
    X_wcj = X_wc * X_cj

    v_wc = body_qd[child]

    w_c = wp.spatial_bottom(v_wc)
    v_c = com_twist_to_point_velocity(v_wc, X_wc, body_com[child], wp.transform_get_translation(X_wcj))

    # joint properties
    type = joint_type[joint_idx]

    # compute position and orientation differences between anchor frames
    x_p = wp.transform_get_translation(X_wpj)
    x_c = wp.transform_get_translation(X_wcj)

    q_p = wp.transform_get_rotation(X_wpj)
    q_c = wp.transform_get_rotation(X_wcj)

    x_err = x_c - x_p
    v_err = v_c - v_p
    w_err = w_c - w_p

    q_start = joint_q_start[joint_idx]
    qd_start = joint_qd_start[joint_idx]
    lin_axis_count = joint_dof_dim[joint_idx, 0]
    ang_axis_count = joint_dof_dim[joint_idx, 1]

    if type == JointType.PRISMATIC:
        axis = joint_axis[qd_start]

        # world space joint axis
        axis_p = wp.quat_rotate(q_p, axis)

        # evaluate joint coordinates
        q = wp.dot(x_err, axis_p)
        qd = wp.dot(v_err, axis_p)

        joint_q[q_start] = q
        joint_qd[qd_start] = qd

        return

    if type == JointType.REVOLUTE:
        axis = joint_axis[qd_start]
        q_pc = wp.quat_inverse(q_p) * q_c

        q, qd = reconstruct_angular_q_qd(q_pc, w_err, X_wpj, axis)
        q = wrap_hinge_angle(q, joint_limit_lower[qd_start], joint_limit_upper[qd_start])

        joint_q[q_start] = q
        joint_qd[qd_start] = qd

        return

    if type == JointType.BALL:
        q_pc = wp.quat_inverse(q_p) * q_c

        joint_q[q_start + 0] = q_pc[0]
        joint_q[q_start + 1] = q_pc[1]
        joint_q[q_start + 2] = q_pc[2]
        joint_q[q_start + 3] = q_pc[3]

        ang_vel = wp.transform_vector(wp.transform_inverse(X_wpj), w_err)
        joint_qd[qd_start + 0] = ang_vel[0]
        joint_qd[qd_start + 1] = ang_vel[1]
        joint_qd[qd_start + 2] = ang_vel[2]

        return

    if type == JointType.FIXED:
        return

    if type == JointType.FREE or type == JointType.DISTANCE or type == JointType.ROD:
        q_pc = wp.quat_inverse(q_p) * q_c

        x_err_c = wp.quat_rotate_inv(q_p, x_err)
        x_child_com_world = wp.transform_point(X_wc, body_com[child])
        v_com_err = wp.spatial_top(v_wc)
        if parent >= 0:
            v_com_err = v_com_err - com_twist_to_point_velocity(v_wp, X_wp, body_com[parent], x_child_com_world)
        v_err_c = wp.quat_rotate_inv(q_p, v_com_err)
        w_err_c = wp.quat_rotate_inv(q_p, w_err)

        joint_q[q_start + 0] = x_err_c[0]
        joint_q[q_start + 1] = x_err_c[1]
        joint_q[q_start + 2] = x_err_c[2]

        joint_q[q_start + 3] = q_pc[0]
        joint_q[q_start + 4] = q_pc[1]
        joint_q[q_start + 5] = q_pc[2]
        joint_q[q_start + 6] = q_pc[3]

        joint_qd[qd_start + 0] = v_err_c[0]
        joint_qd[qd_start + 1] = v_err_c[1]
        joint_qd[qd_start + 2] = v_err_c[2]

        joint_qd[qd_start + 3] = w_err_c[0]
        joint_qd[qd_start + 4] = w_err_c[1]
        joint_qd[qd_start + 5] = w_err_c[2]

        return

    if type == JointType.D6:
        x_err_c = wp.quat_rotate_inv(q_p, x_err)
        v_err_c = wp.quat_rotate_inv(q_p, v_err - wp.cross(w_p, x_err))
        if lin_axis_count == 1:
            axis = joint_axis[qd_start]
            joint_q[q_start] = wp.dot(x_err_c, axis)
            joint_qd[qd_start] = wp.dot(v_err_c, axis)
        elif lin_axis_count > 1:
            axis_0 = joint_axis[qd_start]
            axis_1 = joint_axis[qd_start + 1]
            axis_2 = wp.vec3(0.0)
            # Projections are sufficient for orthogonal axes, but their axis derivatives differ from a solve.
            orthogonal = not joint_axis_requires_grad and wp.dot(axis_0, axis_1) == 0.0
            if lin_axis_count == 3:
                axis_2 = joint_axis[qd_start + 2]
                orthogonal = orthogonal and wp.dot(axis_0, axis_2) == 0.0 and wp.dot(axis_1, axis_2) == 0.0
            coords = wp.vec3(0.0)
            rates = wp.vec3(0.0)
            if orthogonal:
                coords = wp.vec3(wp.dot(axis_0, x_err_c), wp.dot(axis_1, x_err_c), wp.dot(axis_2, x_err_c))
                rates = wp.vec3(wp.dot(axis_0, v_err_c), wp.dot(axis_1, v_err_c), wp.dot(axis_2, v_err_c))
            else:
                Q, R, swap_axes = _d6_linear_qr(joint_axis, qd_start, lin_axis_count)
                coords = _solve_joint_axis_qr(R, wp.transpose(Q) * x_err_c, lin_axis_count, swap_axes)
                rates = _solve_joint_axis_qr(R, wp.transpose(Q) * v_err_c, lin_axis_count, swap_axes)
            joint_q[q_start] = coords[0]
            joint_qd[qd_start] = rates[0]
            joint_q[q_start + 1] = coords[1]
            joint_qd[qd_start + 1] = rates[1]
            if lin_axis_count == 3:
                joint_q[q_start + 2] = coords[2]
                joint_qd[qd_start + 2] = rates[2]

        if ang_axis_count == 1:
            ang_idx = qd_start + lin_axis_count
            q_pc = wp.quat_inverse(q_p) * q_c
            q, qd = reconstruct_angular_q_qd(q_pc, w_err, X_wpj, joint_axis[ang_idx])
            q = wrap_hinge_angle(q, joint_limit_lower[ang_idx], joint_limit_upper[ang_idx])
            joint_q[q_start + lin_axis_count] = q
            joint_qd[qd_start + lin_axis_count] = qd

        if ang_axis_count == 2:
            axis_0 = joint_axis[qd_start + lin_axis_count + 0]
            axis_1 = joint_axis[qd_start + lin_axis_count + 1]
            qs2, qds2 = invert_2d_rotational_dofs(axis_0, axis_1, q_p, q_c, w_err)
            joint_q[q_start + lin_axis_count + 0] = qs2[0]
            joint_q[q_start + lin_axis_count + 1] = qs2[1]
            joint_qd[qd_start + lin_axis_count + 0] = qds2[0]
            joint_qd[qd_start + lin_axis_count + 1] = qds2[1]

        if ang_axis_count == 3:
            axis_0 = joint_axis[qd_start + lin_axis_count + 0]
            axis_1 = joint_axis[qd_start + lin_axis_count + 1]
            axis_2 = joint_axis[qd_start + lin_axis_count + 2]
            qs3, qds3 = invert_3d_rotational_dofs(axis_0, axis_1, axis_2, q_p, q_c, w_err)
            joint_q[q_start + lin_axis_count + 0] = qs3[0]
            joint_q[q_start + lin_axis_count + 1] = qs3[1]
            joint_q[q_start + lin_axis_count + 2] = qs3[2]
            joint_qd[qd_start + lin_axis_count + 0] = qds3[0]
            joint_qd[qd_start + lin_axis_count + 1] = qds3[1]
            joint_qd[qd_start + lin_axis_count + 2] = qds3[2]

        return


# given maximal coordinate model computes ik (closest point projection)
def eval_ik(
    model: Model,
    state: State | Model | object,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    mask: wp.array[bool] | None = None,
    indices: wp.array[int] | None = None,
    body_flag_filter: int = BodyFlags.ALL,
):
    """
    Evaluates the model's inverse kinematics given the state's body information (:attr:`State.body_q` and :attr:`State.body_qd`) and updates the generalized joint coordinates `joint_q` and `joint_qd`.

    The input :attr:`State.body_qd` is interpreted using Newton's public body-twist
    convention ``(v_com_world, omega_world)``. For FREE, DISTANCE, and ROD joints,
    the recovered ``joint_qd`` linear entries are referenced at the child COM
    and expressed in the joint parent frame. The angle of a revolute joint, or
    of a D6 joint with one angular axis, whose limit range is narrower than
    ``2*pi`` is reported within pi of the middle of that range.

    D6 linear coordinates and rates use a least-squares projection for skew
    axes. For dependent axes, pivoting selects independent axes and sets
    redundant entries to zero. D6 angular recovery requires orthogonal axes.
    See :ref:`d6-joint-conventions` for the numerical rank convention.

    Args:
        model: The model to evaluate.
        state: The state-like object with the body's maximal coordinates (positions :attr:`State.body_q` and velocities :attr:`State.body_qd`) to use.
        joint_q: Generalized joint position coordinates, shape [joint_coord_count], float
        joint_qd: Generalized joint velocity coordinates, shape [joint_dof_count], float
        mask: Boolean mask indicating which articulations to update. If None, updates all (or those specified by indices).
        indices: Integer indices of articulations to update. If None, updates all articulations.
        body_flag_filter: Body flag filter controlling which joints are written based on each joint's child
            body flag. Default updates joints for both dynamic and kinematic child bodies. Entries that
            do not match the filter retain their existing values in ``joint_q`` and ``joint_qd``.

    Note:
        The mask and indices parameters are mutually exclusive. If both are provided, a ValueError is raised.
    """
    # Check for mutually exclusive parameters
    if mask is not None and indices is not None:
        raise ValueError("mask and indices parameters are mutually exclusive - please use only one")

    # Determine launch dimensions
    if indices is not None:
        num_articulations = len(indices)
    else:
        num_articulations = model.articulation_count

    # Always use 2D launch for joint-level parallelism
    wp.launch(
        kernel=eval_articulation_ik,
        dim=(num_articulations, model.max_joints_per_articulation),
        inputs=[
            model.articulation_start,
            model.articulation_end,
            model.articulation_count,
            mask,
            indices,
            state.body_q,
            state.body_qd,
            model.body_com,
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.joint_axis,
            model.joint_axis.requires_grad,
            model.joint_dof_dim,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_limit_lower,
            model.joint_limit_upper,
            model.body_flags,
            body_flag_filter,
        ],
        outputs=[joint_q, joint_qd],
        device=model.device,
    )


@wp.func
def write_free_distance_motion_subspace(
    X_pa_world: wp.transform,
    pivot_world: wp.vec3,
    qd_start: int,
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
):
    """Write the 6 motion-subspace columns for a FREE/DISTANCE/ROD joint.

    Linear DOFs follow the parent-anchor axes. Angular columns describe
    rotations about ``pivot_world`` as world-origin spatial twists.

    Args:
        X_pa_world: Parent-anchor world transform (``X_wp * joint_X_p``) used
            to rotate the joint's parent-anchor axes into the world frame.
            This is *not* the classical Featherstone ``X_sc`` (spatial-to-
            child); Newton's FREE/DISTANCE/ROD joint coordinates live in the
            parent-anchor basis.
        pivot_world: World-space point about which angular columns rotate.
        qd_start: Starting velocity-DOF index for this joint.
        joint_S_s: Output spatial-vector subspace array; six slots starting at
            ``qd_start`` are overwritten.
    """
    axis_world_x = wp.transform_vector(X_pa_world, wp.vec3(1.0, 0.0, 0.0))
    axis_world_y = wp.transform_vector(X_pa_world, wp.vec3(0.0, 1.0, 0.0))
    axis_world_z = wp.transform_vector(X_pa_world, wp.vec3(0.0, 0.0, 1.0))

    joint_S_s[qd_start + 0] = wp.spatial_vector(axis_world_x, wp.vec3())
    joint_S_s[qd_start + 1] = wp.spatial_vector(axis_world_y, wp.vec3())
    joint_S_s[qd_start + 2] = wp.spatial_vector(axis_world_z, wp.vec3())
    joint_S_s[qd_start + 3] = wp.spatial_vector(-wp.cross(axis_world_x, pivot_world), axis_world_x)
    joint_S_s[qd_start + 4] = wp.spatial_vector(-wp.cross(axis_world_y, pivot_world), axis_world_y)
    joint_S_s[qd_start + 5] = wp.spatial_vector(-wp.cross(axis_world_z, pivot_world), axis_world_z)


@wp.func
def jcalc_motion_subspace(
    joint_type_value: int,
    joint_axis: wp.array[wp.vec3],
    joint_q: wp.array[float],
    lin_axis_count: int,
    ang_axis_count: int,
    X_pa_world: wp.transform,
    X_wc: wp.transform,
    body_com_child: wp.vec3,
    q_start: int,
    qd_start: int,
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
):
    """Compute motion subspace (joint Jacobian columns) for a joint.

    This populates joint_S_s with the motion subspace vectors for each DoF,
    which represent how each joint coordinate affects the spatial velocity.

    Args:
        X_pa_world: Parent-anchor world transform (``X_wp * joint_X_p``) used
            to rotate the joint's parent-anchor axes into the world frame.
            This is *not* the classical Featherstone ``X_sc`` (spatial-to-
            child); Newton's joint axes are defined in the parent-anchor
            basis.
        X_wc: Child body pose in world space.
        body_com_child: Child body's COM offset (in the child body frame).
        qd_start: Starting velocity-DOF index for this joint.
        joint_S_s: Output motion-subspace array; the joint's columns
            starting at ``qd_start`` are overwritten.

    Note:
        For D6 joints with two or three angular DOFs the angular axes are
        transported through the rotations of the preceding angular DOFs, matching
        :func:`compute_2d_rotational_dofs` / :func:`compute_3d_rotational_dofs` in
        FK so that ``J @ joint_qd`` agrees with ``state.body_qd`` at non-identity
        configurations.
    """
    if joint_type_value == JointType.PRISMATIC:
        axis = joint_axis[qd_start]
        S_s = transform_twist(X_pa_world, wp.spatial_vector(axis, wp.vec3()))
        joint_S_s[qd_start] = S_s

    elif joint_type_value == JointType.REVOLUTE:
        axis = joint_axis[qd_start]
        S_s = transform_twist(X_pa_world, wp.spatial_vector(wp.vec3(), axis))
        joint_S_s[qd_start] = S_s

    elif joint_type_value == JointType.D6:
        pos = wp.vec3()
        if lin_axis_count > 0:
            axis = joint_axis[qd_start + 0]
            S_s = transform_twist(X_pa_world, wp.spatial_vector(axis, wp.vec3()))
            joint_S_s[qd_start + 0] = S_s
            pos += axis * joint_q[q_start + 0]
        if lin_axis_count > 1:
            axis = joint_axis[qd_start + 1]
            S_s = transform_twist(X_pa_world, wp.spatial_vector(axis, wp.vec3()))
            joint_S_s[qd_start + 1] = S_s
            pos += axis * joint_q[q_start + 1]
        if lin_axis_count > 2:
            axis = joint_axis[qd_start + 2]
            S_s = transform_twist(X_pa_world, wp.spatial_vector(axis, wp.vec3()))
            joint_S_s[qd_start + 2] = S_s
            pos += axis * joint_q[q_start + 2]
        # FK translates before it rotates, so the angular axes pivot about the translated origin.
        X_pivot = X_pa_world * wp.transform(pos, wp.quat_identity())
        iqd = qd_start + lin_axis_count
        iq = q_start + lin_axis_count
        if ang_axis_count == 1:
            axis = joint_axis[iqd]
            joint_S_s[iqd] = transform_twist(X_pivot, wp.spatial_vector(wp.vec3(), axis))
        if ang_axis_count == 2:
            a0, a1 = transform_2d_rotational_axes(joint_axis[iqd + 0], joint_axis[iqd + 1], joint_q[iq + 0])
            joint_S_s[iqd + 0] = transform_twist(X_pivot, wp.spatial_vector(wp.vec3(), a0))
            joint_S_s[iqd + 1] = transform_twist(X_pivot, wp.spatial_vector(wp.vec3(), a1))
        if ang_axis_count == 3:
            a0, a1, a2 = transform_3d_rotational_axes(
                joint_axis[iqd + 0],
                joint_axis[iqd + 1],
                joint_axis[iqd + 2],
                joint_q[iq + 0],
                joint_q[iq + 1],
            )
            joint_S_s[iqd + 0] = transform_twist(X_pivot, wp.spatial_vector(wp.vec3(), a0))
            joint_S_s[iqd + 1] = transform_twist(X_pivot, wp.spatial_vector(wp.vec3(), a1))
            joint_S_s[iqd + 2] = transform_twist(X_pivot, wp.spatial_vector(wp.vec3(), a2))

    elif joint_type_value == JointType.BALL:
        S_0 = transform_twist(X_pa_world, wp.spatial_vector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        S_1 = transform_twist(X_pa_world, wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        S_2 = transform_twist(X_pa_world, wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        joint_S_s[qd_start + 0] = S_0
        joint_S_s[qd_start + 1] = S_1
        joint_S_s[qd_start + 2] = S_2

    elif (
        joint_type_value == JointType.FREE
        or joint_type_value == JointType.DISTANCE
        or joint_type_value == JointType.ROD
    ):
        x_child_com_world = wp.transform_point(X_wc, body_com_child)
        write_free_distance_motion_subspace(X_pa_world, x_child_com_world, qd_start, joint_S_s)


@wp.func
def eval_joint_motion_subspace(
    j: int,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_q: wp.array[float],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
):
    """Write the world-frame motion subspace of joint *j* into ``joint_S_s``."""
    parent = joint_parent[j]

    # parent anchor frame in world space
    X_wpj = joint_X_p[j]
    if parent >= 0:
        X_wpj = body_q[parent] * X_wpj

    jcalc_motion_subspace(
        joint_type[j],
        joint_axis,
        joint_q,
        joint_dof_dim[j, 0],
        joint_dof_dim[j, 1],
        X_wpj,
        body_q[joint_child[j]],
        body_com[joint_child[j]],
        joint_q_start[j],
        joint_qd_start[j],
        joint_S_s,
    )


@wp.kernel
def eval_articulation_jacobian(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_count: int,
    articulation_mask: wp.array[bool],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_q: wp.array[float],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # outputs
    J: wp.array3d[float],
    joint_S_s: wp.array[wp.spatial_vector],
):
    """Compute spatial Jacobian for articulations.

    The Jacobian J maps joint velocities to spatial velocities of each link.
    Output shape: (articulation_count, max_links*6, max_dofs)
    """
    art_idx = wp.tid()

    if art_idx >= articulation_count:
        return

    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    joint_start = articulation_start[art_idx]
    joint_end = articulation_end[art_idx]
    joint_count = joint_end - joint_start

    articulation_dof_start = joint_qd_start[joint_start]

    # First pass: compute body transforms and motion subspaces
    for i in range(joint_count):
        eval_joint_motion_subspace(
            joint_start + i,
            joint_type,
            joint_parent,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_X_p,
            joint_axis,
            joint_q,
            joint_dof_dim,
            body_q,
            body_com,
            joint_S_s,
        )

    # Second pass: build Jacobian by walking kinematic chain
    for i in range(joint_count):
        row_start = i * 6

        j = joint_start + i
        child = joint_child[j]
        x_com_world = wp.transform_point(body_q[child], body_com[child])
        while j != -1:
            joint_dof_start = joint_qd_start[j]
            joint_dof_end = joint_qd_start[j + 1]
            joint_dof_count = joint_dof_end - joint_dof_start

            # Fill out each row of the Jacobian walking up the tree
            for dof in range(joint_dof_count):
                col = (joint_dof_start - articulation_dof_start) + dof
                S = joint_S_s[joint_dof_start + dof]
                S_com = wp.spatial_vector(velocity_at_point(S, x_com_world), wp.spatial_bottom(S))

                for k in range(6):
                    J[art_idx, row_start + k, col] = S_com[k]

            j = joint_ancestor[j]


def eval_jacobian(
    model: Model,
    state: State,
    J: wp.array | None = None,
    joint_S_s: wp.array | None = None,
    mask: wp.array[bool] | None = None,
) -> wp.array | None:
    """Evaluate spatial Jacobian for articulations.

    Computes the spatial Jacobian J that maps joint velocities to spatial
    velocities of each link in world frame. The Jacobian is computed for
    each articulation in the model and satisfies ``J_link @ joint_qd ==
    state.body_qd[link]`` under Newton's public COM/world body-twist convention.

    Args:
        model: The model containing articulation definitions.
        state: The state containing body transforms (body_q).
        J: Optional output array for the Jacobian, shape (articulation_count, max_links*6, max_dofs).
           If None, allocates internally.
        joint_S_s: Optional pre-allocated temp array for motion subspaces,
                   shape (joint_dof_count,), dtype wp.spatial_vector.
                   If None, allocates internally.
        mask: Optional one-dimensional mask of shape (articulation_count,) selecting
              which articulations to compute. If None, computes for all articulations.
              Two-dimensional per-world masks are not supported.

    Returns:
        The Jacobian array J, or None if the model has no articulations.
    """
    if model.articulation_count == 0:
        return None

    # Allocate output if not provided
    if J is None:
        max_links = model.max_joints_per_articulation
        max_dofs = model.max_dofs_per_articulation
        J = wp.empty(
            (model.articulation_count, max_links * 6, max_dofs),
            dtype=float,
            device=model.device,
        )

    # Zero the output buffer
    J.zero_()

    # Allocate temp if not provided
    if joint_S_s is None:
        joint_S_s = wp.zeros(
            model.joint_dof_count,
            dtype=wp.spatial_vector,
            device=model.device,
        )

    wp.launch(
        kernel=eval_articulation_jacobian,
        dim=model.articulation_count,
        inputs=[
            model.articulation_start,
            model.articulation_end,
            model.articulation_count,
            mask,
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_ancestor,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_X_p,
            model.joint_axis,
            state.joint_q,
            model.joint_dof_dim,
            state.body_q,
            model.body_com,
        ],
        outputs=[J, joint_S_s],
        device=model.device,
    )

    return J


@wp.kernel
def compute_body_spatial_inertia(
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[float],
    body_q: wp.array[wp.transform],
    # outputs
    body_I_s: wp.array[wp.spatial_matrix],
):
    """Compute COM-referenced spatial inertia for each body in world frame."""
    tid = wp.tid()

    I_local = body_inertia[tid]
    m = body_mass[tid]
    X_wb = body_q[tid]
    q = wp.transform_get_rotation(X_wb)

    r1 = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    r2 = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    r3 = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    R = wp.matrix_from_cols(r1, r2, r3)
    I_world = R * I_local * wp.transpose(R)

    # Spatial inertia about the COM in world coordinates.
    # fmt: off
    body_I_s[tid] = wp.spatial_matrix(
        m,   0.0, 0.0, 0.0,           0.0,           0.0,
        0.0, m,   0.0, 0.0,           0.0,           0.0,
        0.0, 0.0, m,   0.0,           0.0,           0.0,
        0.0, 0.0, 0.0, I_world[0, 0], I_world[0, 1], I_world[0, 2],
        0.0, 0.0, 0.0, I_world[1, 0], I_world[1, 1], I_world[1, 2],
        0.0, 0.0, 0.0, I_world[2, 0], I_world[2, 1], I_world[2, 2],
    )
    # fmt: on


@wp.kernel
def eval_articulation_mass_matrix(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_count: int,
    articulation_mask: wp.array[bool],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    body_I_s: wp.array[wp.spatial_matrix],
    J: wp.array3d[float],
    joint_armature: wp.array[float],
    # outputs
    H: wp.array3d[float],
):
    """Compute generalized mass matrix H = J^T * M * J.

    The mass matrix H relates joint accelerations to joint forces/torques.
    If ``joint_armature`` is provided, it is added to the diagonal.
    Output shape: (articulation_count, max_dofs, max_dofs)
    """
    art_idx = wp.tid()

    if art_idx >= articulation_count:
        return

    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    joint_start = articulation_start[art_idx]
    joint_end = articulation_end[art_idx]
    joint_count = joint_end - joint_start

    articulation_dof_start = joint_qd_start[joint_start]
    articulation_dof_end = joint_qd_start[joint_end]
    articulation_dof_count = articulation_dof_end - articulation_dof_start

    # H = J^T * M * J
    # M is block diagonal with 6x6 spatial inertia blocks
    # We compute this as: for each link i, H += J_i^T * I_i * J_i

    for link_idx in range(joint_count):
        j = joint_start + link_idx
        child = joint_child[j]
        I_s = body_I_s[child]

        row_start = link_idx * 6

        # Compute contribution from this link: H += J_i^T * I_i * J_i
        for dof_i in range(articulation_dof_count):
            J_col = wp.spatial_vector(
                J[art_idx, row_start + 0, dof_i],
                J[art_idx, row_start + 1, dof_i],
                J[art_idx, row_start + 2, dof_i],
                J[art_idx, row_start + 3, dof_i],
                J[art_idx, row_start + 4, dof_i],
                J[art_idx, row_start + 5, dof_i],
            )
            # Row dof_i of J_i^T * I_i, shared by every dof_j
            JI_row = wp.transpose(I_s) * J_col

            for dof_j in range(articulation_dof_count):
                sum_val = float(0.0)
                for l in range(6):
                    sum_val += JI_row[l] * J[art_idx, row_start + l, dof_j]

                H[art_idx, dof_i, dof_j] = H[art_idx, dof_i, dof_j] + sum_val

    if joint_armature:
        for dof in range(articulation_dof_count):
            H[art_idx, dof, dof] = H[art_idx, dof, dof] + joint_armature[articulation_dof_start + dof]


@wp.kernel(enable_backward=False)
def eval_articulation_motion_subspace(
    joint_articulation: wp.array[wp.int32],
    articulation_mask: wp.array[bool],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_q: wp.array[float],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
):
    """World-frame motion subspace of each articulated joint, one thread per joint."""
    j = wp.tid()
    art_idx = joint_articulation[j]
    if art_idx < 0:
        return
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    eval_joint_motion_subspace(
        j,
        joint_type,
        joint_parent,
        joint_child,
        joint_q_start,
        joint_qd_start,
        joint_X_p,
        joint_axis,
        joint_q,
        joint_dof_dim,
        body_q,
        body_com,
        joint_S_s,
    )


@wp.kernel(enable_backward=False)
def eval_articulation_body_inertia_about_root(
    joint_articulation: wp.array[wp.int32],
    articulation_start: wp.array[int],
    articulation_mask: wp.array[bool],
    joint_child: wp.array[int],
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[float],
    body_com: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    # outputs
    body_I_c: wp.array3d[float],
):
    """Spatial inertia of each joint's child body about its articulation's root body origin.

    One thread per (joint, row), writing into a float view of the spatial
    matrices. World-aligned axes. With ``d`` the vector from the root origin to
    the body COM and ``D = [d]x``, the inertia is ``[[m 1, -m D], [m D, I_w - m D D]]``.
    """
    j, row = wp.tid()
    art_idx = joint_articulation[j]
    if art_idx < 0:
        return
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    child = joint_child[j]
    origin = wp.transform_get_translation(body_q[joint_child[articulation_start[art_idx]]])
    X_wb = body_q[child]
    m = body_mass[child]
    D = wp.skew(wp.transform_point(X_wb, body_com[child]) - origin)
    if row < 3:
        for col in range(3):
            body_I_c[child, row, col] = wp.where(row == col, m, 0.0)
            body_I_c[child, row, col + 3] = -m * D[row, col]
    else:
        R = wp.quat_to_matrix(wp.transform_get_rotation(X_wb))
        I_a = R * body_inertia[child] * wp.transpose(R) - m * D * D
        for col in range(3):
            body_I_c[child, row, col] = m * D[row - 3, col]
            body_I_c[child, row, col + 3] = I_a[row - 3, col]


@wp.kernel(enable_backward=False)
def eval_articulation_subtree_sum(
    articulation_level_start: wp.array[wp.int32],
    level_joint_start: wp.array[wp.int32],
    level_joints: wp.array[wp.int32],
    articulation_mask: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    # outputs
    body_x: wp.array2d[float],
):
    """Add each body's row into its parent's, deepest tree level first, one thread per (articulation, element).

    On return ``body_x[b]`` is the sum over the subtree rooted at ``b``. One
    thread sums one element over the whole tree in a fixed order, so the result
    is deterministic. ``body_x`` is a flat float view of per-body quantities,
    such as spatial inertias or wrenches.
    """
    art_idx, element = wp.tid()
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    level_begin = articulation_level_start[art_idx]
    level_end = articulation_level_start[art_idx + 1]
    # Level 0 holds the roots, whose parents are outside the articulation.
    for k in range(level_end - 1 - level_begin):
        level = level_end - 1 - k
        for i in range(level_joint_start[level], level_joint_start[level + 1]):
            j = level_joints[i]
            parent = joint_parent[j]
            body_x[parent, element] = body_x[parent, element] + body_x[joint_child[j], element]


@wp.kernel(enable_backward=False)
def eval_articulation_mass_matrix_crba(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_mask: wp.array[bool],
    joint_child: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    body_q: wp.array[wp.transform],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_c: wp.array[wp.spatial_matrix],
    joint_armature: wp.array[float],
    # outputs
    H: wp.array3d[float],
):
    """Fill one column of the generalized mass matrix by the composite rigid body algorithm.

    One thread per (articulation, column c). With joint ``j`` owning DOF c,
    ``H[r, c] = S_r^T I_c(child of j) S_c`` for every DOF r of ``j`` and its
    ancestors; entries between different branches stay zero. Motion subspaces
    and composite inertias are both taken about the root body origin. Each
    entry pair is written by one thread: c writes rows of strict ancestors and
    rows ``r <= c`` of its own joint.
    """
    art_idx, col = wp.tid()
    if articulation_mask:
        if not articulation_mask[art_idx]:
            return

    joint_start = articulation_start[art_idx]
    joint_end = articulation_end[art_idx]
    articulation_dof_start = joint_qd_start[joint_start]
    if col >= joint_qd_start[joint_end] - articulation_dof_start:
        return

    dof_c = articulation_dof_start + col
    j = joint_start
    while joint_qd_start[j + 1] <= dof_c:
        j += 1

    origin = wp.transform_get_translation(body_q[joint_child[joint_start]])
    S = joint_S_s[dof_c]
    S_c = wp.spatial_vector(velocity_at_point(S, origin), wp.spatial_bottom(S))
    F = body_I_c[joint_child[j]] * S_c

    a = j
    while a != -1:
        for dof_r in range(joint_qd_start[a], joint_qd_start[a + 1]):
            if a != j or dof_r <= dof_c:
                S = joint_S_s[dof_r]
                S_r = wp.spatial_vector(velocity_at_point(S, origin), wp.spatial_bottom(S))
                h = wp.dot(S_r, F)
                if joint_armature:
                    if dof_r == dof_c:
                        h += joint_armature[dof_c]
                row = dof_r - articulation_dof_start
                H[art_idx, row, col] = h
                H[art_idx, col, row] = h
        a = joint_ancestor[a]


@wp.kernel
def eval_articulation_inverse_dynamics_force_kernel(
    articulation_start: wp.array[int],
    articulation_end: wp.array[int],
    articulation_count: int,
    articulation_mask: wp.array[bool],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    mass_matrix: wp.array3d[float],
    joint_qdd: wp.array[float],
    coriolis_force: wp.array[float],
    gravity_force: wp.array[float],
    # outputs
    tau: wp.array[float],
):
    """Compute the manipulator-equation joint force per articulation.

    Evaluates ``tau = M(q)*joint_qdd + C(q,q_dot)*q_dot + g(q)`` per DOF,
    with the mass-matrix term and bias terms supplied explicitly.

    For any FREE/DISTANCE joint, the mass matrix is in the joint's parent frame
    while the bias terms are in world frame, so the six ``M @ joint_qdd``
    components are rotated to world before summing.

    Per-articulation DOF counts are recovered from ``joint_qd_start``, so a
    mix of fixed-root (1+ internal DOFs) and floating-root (6 root DOFs +
    internal DOFs) articulations is handled uniformly.
    """
    art_idx = wp.tid()

    if art_idx >= articulation_count:
        return

    joint_start = articulation_start[art_idx]
    joint_end = articulation_end[art_idx]
    dof_start = joint_qd_start[joint_start]
    dof_end = joint_qd_start[joint_end]
    dof_count = dof_end - dof_start
    gap_end = joint_qd_start[articulation_start[art_idx + 1]]

    if articulation_mask:
        if not articulation_mask[art_idx]:
            for k in range(dof_start, gap_end):
                tau[k] = float(0.0)
            return

    # Mass-matrix term M(q)*joint_qdd, stored into tau as scratch.
    for i in range(dof_count):
        sum_val = float(0.0)
        for j in range(dof_count):
            sum_val += mass_matrix[art_idx, i, j] * joint_qdd[dof_start + j]
        tau[dof_start + i] = sum_val

    # Rotate every FREE/DISTANCE wrench from parent frame to world so it
    # matches the world-frame bias terms. M @ joint_qdd is conjugate to the
    # parent-frame joint_qdd convention used internally; coriolis_force and
    # gravity_force already use the world-frame CoM-wrench convention of
    # Control.joint_f. Any FREE/DISTANCE joint in the articulation tree
    # (not only the root) needs this rotation.
    for ji in range(joint_start, joint_end):
        jtype = joint_type[ji]
        if jtype == JointType.FREE or jtype == JointType.DISTANCE:
            jdof = joint_qd_start[ji]
            X_wpj = joint_X_p[ji]
            parent = joint_parent[ji]
            if parent >= 0:
                X_wpj = body_q[parent] * X_wpj
            q_p = wp.transform_get_rotation(X_wpj)
            f_lin = wp.quat_rotate(q_p, wp.vec3(tau[jdof + 0], tau[jdof + 1], tau[jdof + 2]))
            f_ang = wp.quat_rotate(q_p, wp.vec3(tau[jdof + 3], tau[jdof + 4], tau[jdof + 5]))
            tau[jdof + 0] = f_lin[0]
            tau[jdof + 1] = f_lin[1]
            tau[jdof + 2] = f_lin[2]
            tau[jdof + 3] = f_ang[0]
            tau[jdof + 4] = f_ang[1]
            tau[jdof + 5] = f_ang[2]

    # Add the world-frame bias terms.
    for i in range(dof_count):
        tau[dof_start + i] = tau[dof_start + i] + coriolis_force[dof_start + i] + gravity_force[dof_start + i]

    # Zero loop-closure DOF slots (gap between tree-joint end and next
    # articulation start). Non-empty when loop-closing joints carry
    # generalized coordinates; articulation_start has a sentinel entry so
    # art_idx + 1 is always in bounds.
    for k in range(dof_end, gap_end):
        tau[k] = float(0.0)


def eval_inverse_dynamics_force(
    model: Model,
    state: State,
    *,
    mass_matrix: wp.array3d[wp.float32],
    joint_qdd: wp.array[wp.float32],
    coriolis_force: wp.array[wp.float32],
    gravity_force: wp.array[wp.float32],
    joint_f: wp.array[wp.float32],
    mask: wp.array[bool] | None = None,
) -> None:
    """Evaluate ``tau = M(q)*joint_qdd + C(q,q_dot)*q_dot + g(q)``.

    Combines a per-articulation mass-matrix-times-acceleration product with
    the Coriolis and gravity forces to produce the full joint force
    required to realize ``joint_qdd`` at the current ``(q, q_dot)`` under
    gravity, writing the result to ``joint_f`` in place. The two force inputs
    follow the standard manipulator-equation sign convention
    (``+C(q,q_dot)*q_dot`` and ``+g(q) = +∂U/∂q``, the buffers populated by
    :func:`~newton.eval_inverse_dynamics_passive`) and are added directly.
    Per-articulation DOF counts are recovered from
    :attr:`~newton.Model.joint_qd_start`, so a mix of fixed-root and
    floating-root articulations across multiple worlds is handled uniformly.

    For any FREE/DISTANCE joint in the articulation tree, the mass matrix in
    ``mass_matrix`` is expressed in the joint's parent frame while the bias
    forces are in the world-frame CoM-wrench convention of
    :attr:`~newton.Control.joint_f`. Each such joint's
    mass-matrix-times-acceleration wrench is rotated to world (using
    ``state.body_q`` for the parent-frame-in-world rotation) before the sum, so
    ``joint_f`` is entirely in that world convention.

    :attr:`~newton.JointType.ROD` joints are not supported by the
    inverse-dynamics pipeline.

    .. experimental::

    Args:
        model: The model containing articulation definitions.
        state: State providing ``body_q``, used to rotate the FREE/DISTANCE
            root mass-matrix-times-acceleration wrench into the world frame.
            Must be consistent with the mass-matrix and bias-force buffers in
            this call (i.e. the state passed to
            :func:`~newton.eval_inverse_dynamics_passive`).
        mass_matrix: Joint-space mass matrix, shape
            ``(model.articulation_count, model.max_dofs_per_articulation,
            model.max_dofs_per_articulation)``, dtype float. Entry units depend
            on the row and column DOF types: [kg] for two translational DOFs,
            [kg·m] for mixed translational/rotational DOFs, and [kg·m²] for two
            rotational DOFs.
        joint_qdd: Generalized joint accelerations [m/s² or rad/s²,
            depending on joint type], shape ``(model.joint_dof_count,)``,
            dtype float.
        coriolis_force: Coriolis + centrifugal force
            ``C(q, q_dot)*q_dot`` [N or N·m, depending on joint type], shape
            ``(model.joint_dof_count,)``, dtype float.
        gravity_force: Gravity force ``g(q) = ∂U/∂q`` [N or N·m, depending
            on joint type], shape ``(model.joint_dof_count,)``, dtype float.
        joint_f: Output generalized joint force :math:`\tau` [N or N·m,
            depending on joint type], shape ``(model.joint_dof_count,)``,
            dtype float. Uses the same layout and convention as
            :attr:`~newton.Control.joint_f`.
        mask: Optional ``wp.array[bool]`` of shape
            ``(articulation_count,)`` selecting which articulations to
            compute. Unselected joint-force entries are zeroed without
            reading their mass-matrix, acceleration, or bias-force inputs.

    Raises:
        ValueError: If the model contains a :attr:`~newton.JointType.ROD`
            joint or an input, output, or mask has an unexpected shape.
    """
    if model._has_rod_joints:  # pyright: ignore[reportPrivateUsage]
        raise ValueError("eval_inverse_dynamics_force() does not support JointType.ROD joints.")

    if model.articulation_count == 0:
        return

    expected_dof_shape = (model.joint_dof_count,)
    expected_mass_matrix_shape = (
        model.articulation_count,
        model.max_dofs_per_articulation,
        model.max_dofs_per_articulation,
    )
    if mass_matrix.shape != expected_mass_matrix_shape:
        raise ValueError(f"mass_matrix has shape {mass_matrix.shape}, expected {expected_mass_matrix_shape}.")
    for name, array in (
        ("joint_qdd", joint_qdd),
        ("coriolis_force", coriolis_force),
        ("gravity_force", gravity_force),
        ("joint_f", joint_f),
    ):
        if array.shape != expected_dof_shape:
            raise ValueError(f"{name} has shape {array.shape}, expected {expected_dof_shape}.")

    expected_mask_shape = (model.articulation_count,)
    if mask is not None and mask.shape != expected_mask_shape:
        raise ValueError(f"mask has shape {mask.shape}, expected {expected_mask_shape}.")

    wp.launch(
        kernel=eval_articulation_inverse_dynamics_force_kernel,
        dim=model.articulation_count,
        inputs=[
            model.articulation_start,
            model.articulation_end,
            model.articulation_count,
            mask,
            model.joint_type,
            model.joint_parent,
            model.joint_qd_start,
            model.joint_X_p,
            state.body_q,
            mass_matrix,
            joint_qdd,
            coriolis_force,
            gravity_force,
        ],
        outputs=[joint_f],
        device=model.device,
    )


_INCLUDE_ARMATURE_DEPRECATION_MSG = (
    "The include_armature argument of {name} is deprecated in Newton 1.8 and will be removed. "
    "Model.joint_armature is now always added to the mass matrix by default. "
    "To get the rigid-body matrix, subtract Model.joint_armature from the diagonal."
)


def eval_mass_matrix(
    model: Model,
    state: State,
    H: wp.array | None = None,
    J: wp.array | None = None,
    body_I_s: wp.array | None = None,
    joint_S_s: wp.array | None = None,
    mask: wp.array[bool] | None = None,
    *,
    include_armature: bool = True,
) -> wp.array | None:
    """Evaluate generalized mass matrix for articulations.

    Computes the generalized mass matrix H = J^T * M * J, where J is the spatial
    Jacobian and M is the block-diagonal spatial mass matrix. The mass matrix
    relates joint accelerations to joint forces/torques and is consistent with
    kinetic energy computed from COM-referenced body twists.

    :attr:`~newton.Model.joint_armature` is added to the diagonal, so H is the
    joint-space inertia that solvers supporting armature
    (:class:`~newton.solvers.SolverMuJoCo`,
    :class:`~newton.solvers.SolverFeatherstone` and
    :class:`~newton.solvers.SolverKamino`) integrate. Solver-specific
    overrides, such as the large armature some solvers assign to kinematic
    bodies, are not included.

    Args:
        model: The model containing articulation definitions.
        state: The state containing body transforms (body_q).
        H: Optional output array for mass matrix, shape (articulation_count, max_dofs, max_dofs).
           If None, allocates internally.
        J: Optional pre-computed Jacobian, shape (articulation_count, max_links*6, max_dofs).
           If None, H is assembled by the composite rigid body algorithm without
           forming J, unless gradients are required or the model has no FK level
           schedule (non-tree articulations or a tree level wider than 512 joints);
           then J is computed internally.
        body_I_s: Optional pre-allocated temp array for spatial inertias,
                  shape (body_count,), dtype wp.spatial_matrix. If None, allocates internally.
        joint_S_s: Optional pre-allocated temp array for motion subspaces (only used if J is None),
                   shape (joint_dof_count,), dtype wp.spatial_vector. If None, allocates internally.
        mask: Optional one-dimensional mask of shape (articulation_count,) selecting
              which articulations to compute. If None, computes for all articulations.
              Two-dimensional per-world masks are not supported.
        include_armature: Deprecated in Newton 1.8. If True (default), add
              :attr:`~newton.Model.joint_armature` to the diagonal. Passing
              False returns the rigid-body matrix and emits a
              :class:`DeprecationWarning`. This argument will be removed in a
              future minor release.

    Returns:
        The mass matrix array H, or None if the model has no articulations.
    """
    if not include_armature:
        warnings.warn(
            _INCLUDE_ARMATURE_DEPRECATION_MSG.format(name="eval_mass_matrix()"),
            NewtonDeprecationWarning,
            stacklevel=2,
        )
    return _eval_mass_matrix(
        model,
        state,
        H,
        J=J,
        body_I_s=body_I_s,
        joint_S_s=joint_S_s,
        mask=mask,
        include_armature=include_armature,
    )


def _eval_mass_matrix(
    model: Model,
    state: State,
    H: wp.array | None = None,
    J: wp.array | None = None,
    body_I_s: wp.array | None = None,
    joint_S_s: wp.array | None = None,
    mask: wp.array[bool] | None = None,
    *,
    include_armature: bool = True,
    requires_grad: bool | None = None,
) -> wp.array | None:
    """Implement :func:`eval_mass_matrix` without the deprecation warning.

    ``requires_grad=None`` infers it from the model and state; ``False`` uses the
    composite rigid body algorithm even for gradient-enabled models.
    """
    if model.articulation_count == 0:
        return None

    # Allocate output if not provided
    if H is None:
        max_dofs = model.max_dofs_per_articulation
        H = wp.empty(
            (model.articulation_count, max_dofs, max_dofs),
            dtype=float,
            device=model.device,
        )

    # Zero the output buffer
    H.zero_()

    # Allocate or use provided body_I_s
    if body_I_s is None:
        body_I_s = wp.zeros(
            model.body_count,
            dtype=wp.spatial_matrix,
            device=model.device,
        )

    if requires_grad is None:
        requires_grad = model.requires_grad or any(
            a is not None and a.requires_grad
            for a in (
                state.joint_q,
                state.body_q,
                model.joint_X_p,
                model.joint_axis,
                model.body_com,
                model.body_mass,
                model.body_inertia,
                model.joint_armature,
            )
        )
    if J is None and model._fk_articulation_level_start is not None and not requires_grad:
        if joint_S_s is None:
            joint_S_s = wp.zeros(model.joint_dof_count, dtype=wp.spatial_vector, device=model.device)
        wp.launch(
            kernel=eval_articulation_motion_subspace,
            dim=model.joint_count,
            inputs=[
                model.joint_articulation,
                mask,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_X_p,
                model.joint_axis,
                state.joint_q,
                model.joint_dof_dim,
                state.body_q,
                model.body_com,
            ],
            outputs=[joint_S_s],
            device=model.device,
        )
        wp.launch(
            kernel=eval_articulation_body_inertia_about_root,
            dim=(model.joint_count, 6),
            inputs=[
                model.joint_articulation,
                model.articulation_start,
                mask,
                model.joint_child,
                model.body_inertia,
                model.body_mass,
                model.body_com,
                state.body_q,
            ],
            outputs=[body_I_s.view(float)],
            device=model.device,
        )
        wp.launch(
            kernel=eval_articulation_subtree_sum,
            dim=(model.articulation_count, 36),
            inputs=[
                model._fk_articulation_level_start,
                model._fk_level_joint_start,
                model._fk_level_joints,
                mask,
                model.joint_parent,
                model.joint_child,
            ],
            outputs=[body_I_s.view(float).reshape((model.body_count, 36))],
            device=model.device,
        )
        wp.launch(
            kernel=eval_articulation_mass_matrix_crba,
            dim=(model.articulation_count, model.max_dofs_per_articulation),
            inputs=[
                model.articulation_start,
                model.articulation_end,
                mask,
                model.joint_child,
                model.joint_ancestor,
                model.joint_qd_start,
                state.body_q,
                joint_S_s,
                body_I_s,
                model.joint_armature if include_armature else None,
            ],
            outputs=[H],
            device=model.device,
        )
        return H

    # Compute spatial inertias in world frame
    wp.launch(
        kernel=compute_body_spatial_inertia,
        dim=model.body_count,
        inputs=[
            model.body_inertia,
            model.body_mass,
            state.body_q,
        ],
        outputs=[body_I_s],
        device=model.device,
    )

    # Compute Jacobian if not provided
    if J is None:
        max_links = model.max_joints_per_articulation
        max_dofs = model.max_dofs_per_articulation
        J = wp.zeros(
            (model.articulation_count, max_links * 6, max_dofs),
            dtype=float,
            device=model.device,
        )
        eval_jacobian(model, state, J, joint_S_s=joint_S_s, mask=mask)

    wp.launch(
        kernel=eval_articulation_mass_matrix,
        dim=model.articulation_count,
        inputs=[
            model.articulation_start,
            model.articulation_end,
            model.articulation_count,
            mask,
            model.joint_child,
            model.joint_qd_start,
            body_I_s,
            J,
            model.joint_armature if include_armature else None,
        ],
        outputs=[H],
        device=model.device,
    )

    return H
