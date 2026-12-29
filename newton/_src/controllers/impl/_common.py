# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared Warp kernels used by more than one controller family.

Every 1-D buffer here is compact — one entry per controlled DOF, robot 0's DOFs
first, then robot 1's — so every kernel is a flat 1-D launch with no padding to
skip. The exception is a padded per-robot matrix (e.g. a mass matrix), which
:func:`~newton.eval_mass_matrix` produces as one square block per articulation:
:func:`_block_matrix_vector_multiply_kernel` stays a flat 1-D launch and indexes
into those blocks, while the gather kernels launch over them directly.

A kernel belongs here, rather than in one controller family's own ``_common.py``,
once a second family needs the identical operation: joint-space PD and
compact-vector accumulation, the block-matrix-vector multiply, the
view-safe port-plumbing helpers, the conversions between quaternions and
rotation vectors, pose error, a tool-point Jacobian shift, the null-space
projector, and a batched small-SPD-matrix inverse (plus two task-space
matrix-vector/matrix-Jacobian products built on it) are all used by more
than one of the joint-space, operational-space, differential-kinematics,
and admittance controller families.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import warp as wp

from ...core.types import Devicelike
from ...math import velocity_at_point

# Cholesky pivots are clamped above this, scaled by the pivot's own
# magnitude, so float32 cancellation noise on a near-singular matrix can't
# drive a pivot negative (which would make the square root below NaN).
_FLOAT32_EPS = wp.constant(wp.float32(np.finfo(np.float32).eps))


@wp.func
def _quat_to_rotation_vector(q: wp.quat) -> wp.vec3:
    """Rotation vector (axis times angle, angle in [0, pi]) of a unit quaternion.

    Inlines Warp's own ``quat_to_axis_angle`` formula
    (``newton/native/quat.h``) rather than calling it, because that builtin
    divides by the quaternion's vector-part norm with no guard — it returns
    NaN once the rotation is small enough that the norm underflows, which is
    exactly the common steady-state case for a controller. The small-angle
    branch below is the first-order Taylor expansion instead: for a unit
    quaternion near identity, ``q ~= (1, half_angle * axis)``, so ``2 *
    vector_part ~= angle * axis`` directly, with no division at all.
    """
    # Every unit quaternion has two equally valid representations, q and -q;
    # picking the one with a non-negative scalar part is what keeps the
    # extracted angle in [0, pi] (the shorter of the two possible rotations)
    # instead of occasionally reporting the longer way around.
    q_short = q
    if q[3] < 0.0:
        q_short = -q

    vector_part = wp.vec3(q_short[0], q_short[1], q_short[2])
    vector_part_norm = wp.length(vector_part)
    if vector_part_norm > 1.0e-8:
        angle = 2.0 * wp.atan2(vector_part_norm, q_short[3])
        return (vector_part / vector_part_norm) * angle
    return 2.0 * vector_part


@wp.func
def _rotation_vector_to_quat(rotation_vector: wp.vec3) -> wp.quat:
    """Unit quaternion of a rotation vector, the inverse of :func:`_quat_to_rotation_vector`."""
    angle = wp.length(rotation_vector)
    if angle > 1.0e-8:
        return wp.quat_from_axis_angle(rotation_vector / angle, angle)
    half = 0.5 * rotation_vector
    return wp.normalize(wp.quat(half[0], half[1], half[2], 1.0))


@wp.kernel
def _pose_error_kernel(
    current_pose: wp.array[wp.transform],  # (robot_count,) current tool pose
    desired_pose: wp.array[wp.transform],  # (robot_count,) desired tool pose, same frame as current_pose
    # outputs
    pose_error: wp.array[
        wp.spatial_vector
    ],  # (robot_count,) (position error, orientation error), same frame as the inputs: desired minus current
):
    """Task-space pose error, ``(desired_position - current_position, orientation_error)``.

    The position error is a plain vector difference.

    The orientation error is the axis-angle rotation that would carry the
    current orientation to the desired one: rotate the current orientation
    by ``angle`` about ``axis`` and it lands on the desired orientation. It
    shrinks to zero exactly when the two orientations agree, matching the
    position error's "desired minus current" sign so both halves of the 6D
    error can be driven to zero by the same kind of proportional term.

    Derivation: with quaternions written so ``q * p`` composes like Warp's
    ``transform *`` (apply ``p`` first, then ``q``), the rotation that "undoes
    current, then applies desired" is ``quat_error = q_desired * q_current^-1``.
    Its axis-angle form (:func:`_quat_to_rotation_vector`) is exactly that
    carrying rotation, the shorter way around.
    """
    robot_idx = wp.tid()

    current = current_pose[robot_idx]
    position_error = wp.transform_get_translation(desired_pose[robot_idx]) - wp.transform_get_translation(current)

    quat_current = wp.transform_get_rotation(current)
    quat_desired = wp.transform_get_rotation(desired_pose[robot_idx])
    quat_error = quat_desired * wp.quat_inverse(quat_current)

    pose_error[robot_idx] = wp.spatial_vector(position_error, _quat_to_rotation_vector(quat_error))


@wp.kernel
def _shift_jacobian_to_tool_kernel(
    jacobian_com_world: wp.array3d[
        float
    ],  # (articulation_count, max_links*6, max_dofs) columns are twists about each link's COM point, in world coords
    body_q: wp.array[wp.transform],  # (body_count,) coordinate_change_world_from_body per body
    body_com_body: wp.array[wp.vec3],  # (body_count,) COM position, in the body's own local frame
    tool_body: wp.array[wp.int32],  # (robot_count,) -> body index of each robot's tool site
    coordinate_change_body_from_tool: wp.array[wp.transform],  # (robot_count,) tool site's body-local transform
    robot_articulation: wp.array[wp.int32],  # (robot_count,) -> articulation index into jacobian_com_world
    robot_link_idx: wp.array[wp.int32],  # (robot_count,) -> row-block index of the tool's link, within its articulation
    articulation_dof_idx_of_padded_dof_idx: wp.array2d[
        wp.int32
    ],  # (robot_count, max_dofs) padded_dof_idx -> articulation_dof_idx, jacobian_com_world's own column numbering
    controlled_dofs_per_robot: wp.array[wp.int32],  # (robot_count,) number of controlled DOFs for each robot
    # outputs
    jacobian_tool_world: wp.array3d[
        float
    ],  # (robot_count, 6, max_dofs) columns are twists about the tool point, in world coords
):
    """Shift a COM-referenced Jacobian to the tool point, one output column at a time.

    A controlled robot's DOFs are not necessarily the first columns of its
    own articulation's Jacobian -- ``joints`` may select a non-prefix subset,
    or skip an uncontrolled joint interspersed among controlled ones -- so
    ``articulation_dof_idx_of_padded_dof_idx`` remaps each padded output
    column (``padded_dof_idx``) to the actual column ``jacobian_com_world``
    stores it at (``articulation_dof_idx``).
    """
    robot_idx, padded_dof_idx = wp.tid()
    if padded_dof_idx >= controlled_dofs_per_robot[robot_idx]:
        return
    articulation_idx = robot_articulation[robot_idx]
    link_row_start = robot_link_idx[robot_idx] * 6
    articulation_dof_idx = articulation_dof_idx_of_padded_dof_idx[robot_idx, padded_dof_idx]

    tool_body_idx = tool_body[robot_idx]
    coordinate_change_world_from_body = body_q[tool_body_idx]
    tool_pose_world = coordinate_change_world_from_body * coordinate_change_body_from_tool[robot_idx]
    tool_point_world = wp.transform_get_translation(tool_pose_world)
    body_com_world = wp.transform_point(coordinate_change_world_from_body, body_com_body[tool_body_idx])
    com_to_tool_offset_world = tool_point_world - body_com_world

    jacobian_column_com_world = wp.spatial_vector(
        jacobian_com_world[articulation_idx, link_row_start + 0, articulation_dof_idx],
        jacobian_com_world[articulation_idx, link_row_start + 1, articulation_dof_idx],
        jacobian_com_world[articulation_idx, link_row_start + 2, articulation_dof_idx],
        jacobian_com_world[articulation_idx, link_row_start + 3, articulation_dof_idx],
        jacobian_com_world[articulation_idx, link_row_start + 4, articulation_dof_idx],
        jacobian_com_world[articulation_idx, link_row_start + 5, articulation_dof_idx],
    )
    jacobian_column_tool_world = wp.spatial_vector(
        velocity_at_point(jacobian_column_com_world, com_to_tool_offset_world),
        wp.spatial_bottom(jacobian_column_com_world),
    )
    for row in range(6):
        jacobian_tool_world[robot_idx, row, padded_dof_idx] = jacobian_column_tool_world[row]


@wp.kernel
def _null_space_projector_kernel(
    jacobian_tool: wp.array3d[
        float
    ],  # (robot_count, 6, max_dofs) columns are per-DOF twists about the tool point, in the caller's task frame
    jacobian_pinv_transpose: wp.array3d[
        float
    ],  # (robot_count, 6, max_dofs) either pseudo-inverse-transpose variant; zero beyond dof_count
    dof_count: wp.array[wp.int32],  # (robot_count,) number of controlled DOFs for each robot
    # outputs
    null_space_projector: wp.array3d[
        float
    ],  # (robot_count, max_dofs, max_dofs) = I - J^T @ jacobian_pinv_transpose; untouched beyond dof_count
):
    """The null-space projector, ``N = I - J^T @ jacobian_pinv_transpose``.

    Frame-agnostic: ``jacobian_tool`` and ``jacobian_pinv_transpose`` just
    need to be expressed in the same frame as each other, whatever that is
    (e.g. world for differential IK, the operational frame for hybrid
    force/motion control).

    A joint torque built as ``N @ M @ a``, for any joint acceleration ``a``
    and the joint-space mass matrix ``M``, produces zero task-space
    acceleration — but only when ``jacobian_pinv_transpose`` is the
    dynamically-consistent variant: ``J @ M^-1 @ N == 0`` in that case, and
    generally nonzero for the Moore-Penrose variant, since that one ignores
    the robot's inertia. A purely kinematic caller with no mass matrix at
    all (e.g. differential kinematics) always uses the Moore-Penrose
    variant, for which ``J @ N == 0`` holds exactly only when
    ``jacobian_pinv_transpose`` is undamped; a damped variant leaves a
    residual of the same order as its own damping.
    """
    robot_idx, row, col = wp.tid()
    robot_dof_count = dof_count[robot_idx]
    if row >= robot_dof_count or col >= robot_dof_count:
        return

    identity_entry = float(0.0)
    if row == col:
        identity_entry = 1.0

    total = float(0.0)
    for k in range(6):
        total += jacobian_tool[robot_idx, k, row] * jacobian_pinv_transpose[robot_idx, k, col]
    null_space_projector[robot_idx, row, col] = identity_entry - total


@functools.cache
def _make_invert_spd_block_kernel(
    max_dim: int, *, factor_only: bool = False, serial_columns: bool = False
) -> wp.Kernel:
    """Build a batched SPD inverse or Cholesky factor kernel.

    Launch the returned kernel with ``dim=(block_count, max_dim)``. Thread ``(b, c)`` factors block
    ``b`` into a thread-local Cholesky factor ``L`` and solves column ``c`` of its inverse,
    ``spd_matrix @ x = e_c``, by forward substitution ``L y = e_c`` then back substitution
    ``L^T x = y``. Keeping the factor thread-local avoids round trips through global memory, and
    solving columns in parallel shortens each thread's dependency chain. No dense-inverse routine
    (cofactor expansion, Gauss-Jordan) is used: this is the numerically standard way to invert a small
    SPD matrix, and the same recipe ``newton/_src/actuators/joint_space_response.py`` uses.

    Backward disabled: the substitutions read values written earlier in the same thread (an
    intra-kernel recurrence), which Warp's generic adjoint does not differentiate correctly, so
    gradients through it would be silently wrong. Any caller under an active tape gets an exact-zero
    gradient contribution instead. Fixing this needs a hand-written adjoint; deferred to a follow-up.

    Args:
        max_dim: Padded matrix size, the second and third dimension of the kernel's arrays.
        factor_only: Write only the lower-triangular Cholesky factor. Launch with
            ``dim=(block_count, 1)`` and solve columns in a separate launch.
        serial_columns: Factor once and solve every column on one thread per block.
            Launch with ``dim=(block_count, 1)`` on CPU.

    Returns:
        A kernel taking ``spd_matrix`` (``(block_count, max_dim, max_dim)`` SPD blocks, read only),
        ``block_dim`` (``(block_count,)`` size of the used top-left submatrix of each block), and
        writing ``spd_matrix_inv`` (the inverse, or the lower-triangular factor when
        ``factor_only=True``, of each used submatrix; untouched elsewhere).
    """
    matrix_type = wp.types.matrix(shape=(max_dim, max_dim), dtype=float)
    vector_type = wp.types.vector(length=max_dim, dtype=float)

    @wp.kernel(enable_backward=False, module="unique")
    def invert_spd_block(
        spd_matrix: wp.array3d[float],
        block_dim: wp.array[wp.int32],
        # outputs
        spd_matrix_inv: wp.array3d[float],
    ):
        block_idx, column = wp.tid()
        block_size = block_dim[block_idx]
        if column >= block_size:
            return

        # Cholesky factorization: spd_matrix == factor @ factor^T.
        factor = matrix_type()
        for col in range(block_size):
            diagonal_term = spd_matrix[block_idx, col, col]
            for prior_col in range(col):
                diagonal_term -= factor[col, prior_col] * factor[col, prior_col]
            diagonal_term = wp.max(diagonal_term, _FLOAT32_EPS * wp.max(wp.abs(spd_matrix[block_idx, col, col]), 1.0))
            diagonal_value = wp.sqrt(diagonal_term)
            factor[col, col] = diagonal_value
            for row in range(col + 1, block_size):
                off_diagonal_term = spd_matrix[block_idx, row, col]
                for prior_col in range(col):
                    off_diagonal_term -= factor[row, prior_col] * factor[col, prior_col]
                factor[row, col] = off_diagonal_term / diagonal_value

        if wp.static(factor_only):
            for row in range(block_size):
                for col in range(row + 1):
                    spd_matrix_inv[block_idx, row, col] = factor[row, col]
            return

        for solve_column in range(column, block_size, wp.static(1 if serial_columns else max_dim)):
            # Forward substitution: factor @ y = e_column.
            solution = vector_type()
            for row in range(block_size):
                right_hand_side = wp.where(row == solve_column, float(1.0), float(0.0))
                for prior_row in range(row):
                    right_hand_side -= factor[row, prior_row] * solution[prior_row]
                solution[row] = right_hand_side / factor[row, row]
            # Back substitution: factor^T @ x = y, overwriting y with x in place.
            for reverse_row in range(block_size):
                row = block_size - 1 - reverse_row
                right_hand_side = solution[row]
                for later_row in range(row + 1, block_size):
                    right_hand_side -= factor[later_row, row] * solution[later_row]
                solution[row] = right_hand_side / factor[row, row]

            for row in range(block_size):
                spd_matrix_inv[block_idx, row, solve_column] = solution[row]

    return invert_spd_block


@wp.kernel(enable_backward=False)
def _solve_cholesky_block_kernel(
    cholesky_factor: wp.array3d[float],
    block_dim: wp.array[wp.int32],
    spd_matrix_inv: wp.array3d[float],
):
    """Solve one inverse column per thread using a shared Cholesky factor."""
    block_idx, column = wp.tid()
    block_size = block_dim[block_idx]
    if column >= block_size:
        return
    for row in range(block_size):
        right_hand_side = wp.where(row == column, float(1.0), float(0.0))
        for prior_row in range(row):
            right_hand_side -= cholesky_factor[block_idx, row, prior_row] * spd_matrix_inv[block_idx, prior_row, column]
        spd_matrix_inv[block_idx, row, column] = right_hand_side / cholesky_factor[block_idx, row, row]
    for reverse_row in range(block_size):
        row = block_size - 1 - reverse_row
        right_hand_side = spd_matrix_inv[block_idx, row, column]
        for later_row in range(row + 1, block_size):
            right_hand_side -= cholesky_factor[block_idx, later_row, row] * spd_matrix_inv[block_idx, later_row, column]
        spd_matrix_inv[block_idx, row, column] = right_hand_side / cholesky_factor[block_idx, row, row]


class _SPDInverse:
    """Own kernels and optional scratch for repeated batched SPD inversions.

    CUDA matrices of size at most 10 use a single launch. Larger matrices factor once per
    block so a few high-DOF robots do not impose a large local-memory frame on
    every column thread. CPU inversions factor once and solve every column on
    one thread per block in the same launch, avoiding redundant factorization
    work and a second launch.
    """

    def __init__(self, block_count: int, max_dim: int, device: wp.Device):
        self._device = device
        self._block_count = block_count
        self._column_count = max_dim if device.is_cuda else 1
        self._factor_once = device.is_cuda and max_dim > 10
        self._kernel = _make_invert_spd_block_kernel(
            max_dim, factor_only=self._factor_once, serial_columns=device.is_cpu
        )
        self._factor = (
            wp.empty((block_count, max_dim, max_dim), dtype=float, device=device) if self._factor_once else None
        )

    def launch(self, matrix: wp.array3d[float], block_dim: wp.array[wp.int32], inverse: wp.array3d[float]):
        """Write each used inverse submatrix, leaving its padding untouched."""
        wp.launch(
            self._kernel,
            dim=(self._block_count, 1 if self._factor_once else self._column_count),
            inputs=[matrix, block_dim],
            outputs=[self._factor if self._factor_once else inverse],
            device=self._device,
        )
        if self._factor_once:
            wp.launch(
                _solve_cholesky_block_kernel,
                dim=(self._block_count, self._column_count),
                inputs=[self._factor, block_dim],
                outputs=[inverse],
                device=self._device,
            )


@wp.kernel
def _apply_spatial_matrix_kernel(
    matrix: wp.array3d[float],  # (robot_count, 6, 6) a 6x6 task-space matrix, from _make_invert_spd_block_kernel
    vector: wp.array[wp.spatial_vector],  # (robot_count,) a task-space vector
    # outputs
    result: wp.array[wp.spatial_vector],  # (robot_count,) = matrix @ vector
):
    """Multiply a 6x6 task-space matrix by a task-space vector, ``result = matrix @ vector``.

    ``matrix`` is stored as a plain ``(robot_count, 6, 6)`` float array — not
    a ``wp.spatial_matrix`` array — because it typically comes from
    :func:`_make_invert_spd_block_kernel`, which also produces per-robot square
    matrices of other, larger sizes; a fixed-size ``spatial_matrix`` only
    fits the always-exactly-6x6 case. This kernel loads ``matrix`` into a
    local ``wp.spatial_matrix`` so it can use Warp's built-in matrix-vector
    product rather than a hand-rolled accumulation loop.
    """
    robot_idx = wp.tid()

    local_matrix = wp.spatial_matrix()
    for row in range(6):
        for col in range(6):
            local_matrix[row, col] = matrix[robot_idx, row, col]

    result[robot_idx] = local_matrix * vector[robot_idx]


@wp.kernel
def _task_matrix_times_jacobian_kernel(
    task_matrix: wp.array3d[float],  # (robot_count, 6, 6) symmetric task-space matrix, e.g. a 6x6 inverse
    jacobian_tool: wp.array3d[
        float
    ],  # (robot_count, 6, max_dofs) columns are per-DOF twists about the tool point, in the caller's task frame
    dof_count: wp.array[wp.int32],  # (robot_count,) number of controlled DOFs for each robot
    # outputs
    result: wp.array3d[float],  # (robot_count, 6, max_dofs) = task_matrix @ jacobian_tool; zero beyond dof_count
):
    """Multiply a 6x6 task-space matrix by a tool-point Jacobian, ``result = task_matrix @ jacobian_tool``.

    Frame-agnostic: ``task_matrix`` and ``jacobian_tool`` just need to be
    expressed in the same frame as each other, whatever that is (e.g. world
    for differential IK, the operational frame for hybrid force/motion
    control).
    """
    robot_idx, row, col = wp.tid()
    if col >= dof_count[robot_idx]:
        return
    total = float(0.0)
    for task_axis in range(6):
        total += task_matrix[robot_idx, row, task_axis] * jacobian_tool[robot_idx, task_axis, col]
    result[robot_idx, row, col] = total


@wp.kernel
def _pd_term_kernel(
    joint_q: wp.array[wp.float32],  # (total_controlled_dofs,)
    joint_qd: wp.array[wp.float32],  # (total_controlled_dofs,)
    joint_q_des: wp.array[wp.float32],  # (total_controlled_dofs,)
    joint_qd_des: wp.array[wp.float32],  # (total_controlled_dofs,)
    stiffness: wp.array[wp.float32],  # (total_controlled_dofs,)
    damping: wp.array[wp.float32],  # (total_controlled_dofs,)
    out: wp.array[wp.float32],  # (total_controlled_dofs,)
):
    dof = wp.tid()
    out[dof] = stiffness[dof] * (joint_q_des[dof] - joint_q[dof]) + damping[dof] * (joint_qd_des[dof] - joint_qd[dof])


@wp.kernel
def _add_term_kernel(
    term: wp.array[wp.float32],  # (total_controlled_dofs,)
    tau: wp.array[wp.float32],  # (total_controlled_dofs,)
):
    dof = wp.tid()
    tau[dof] = tau[dof] + term[dof]


@wp.kernel
def _block_matrix_vector_multiply_kernel(
    block_matrix: wp.array3d[wp.float32],  # (controlled_robot_count, max_controlled_dofs, max_controlled_dofs)
    vec: wp.array[wp.float32],  # (total_controlled_dofs,)
    robot_of_dof: wp.array[wp.int32],  # (total_controlled_dofs,) -> owning robot
    slot_of_dof: wp.array[wp.int32],  # (total_controlled_dofs,) -> row within that robot's block
    dof_offsets: wp.array[wp.int32],  # (controlled_robot_count,) -> first flat DOF of each robot
    controlled_dofs_per_robot: wp.array[wp.int32],  # (controlled_robot_count,)
    out: wp.array[wp.float32],  # (total_controlled_dofs,)
):
    """Multiply a compact per-DOF vector by a padded per-robot square matrix, ``out = block_matrix @ vec``.

    ``block_matrix`` need not be a mass matrix — any per-robot square matrix in
    the same padded ``(controlled_robot_count, max_controlled_dofs,
    max_controlled_dofs)`` layout works, e.g. a null-space projector.
    """
    dof = wp.tid()
    robot = robot_of_dof[dof]
    row = slot_of_dof[dof]
    row_base = dof_offsets[robot]
    acc = float(0.0)
    for col in range(controlled_dofs_per_robot[robot]):
        acc = acc + block_matrix[robot, row, col] * vec[row_base + col]
    out[dof] = acc


@wp.kernel
def _gather_mass_matrix_blocks_kernel(
    model_mass_matrix: wp.array3d[wp.float32],  # (model_robot_count, model_max_dofs, model_max_dofs)
    model_robot_index: wp.array[wp.int32],  # (controlled_robot_count,) -> that robot's index in the model
    articulation_dof_idx_of_padded_dof_idx: wp.array2d[
        wp.int32
    ],  # (controlled_robot_count, max_controlled_dofs) padded_dof_idx -> DOF index within its robot
    controlled_dofs_per_robot: wp.array[wp.int32],  # (controlled_robot_count,)
    out: wp.array3d[wp.float32],  # (controlled_robot_count, max_controlled_dofs, max_controlled_dofs)
):
    robot, padded_row_dof_idx, padded_col_dof_idx = wp.tid()
    if padded_row_dof_idx >= controlled_dofs_per_robot[robot] or padded_col_dof_idx >= controlled_dofs_per_robot[robot]:
        return
    model_robot = model_robot_index[robot]
    articulation_row_dof_idx = articulation_dof_idx_of_padded_dof_idx[robot, padded_row_dof_idx]
    articulation_col_dof_idx = articulation_dof_idx_of_padded_dof_idx[robot, padded_col_dof_idx]
    out[robot, padded_row_dof_idx, padded_col_dof_idx] = model_mass_matrix[
        model_robot, articulation_row_dof_idx, articulation_col_dof_idx
    ]


# wp.copy is not recordable under APIC graph capture when either side is
# non-contiguous, which every indexed-view port is. These two kernels do the
# same work in a form that captures and serialises. Controllers launch them
# at their own port length: one entry per controlled DOF for a compact port, one
# per model coordinate or DOF for a model-based controller's whole-model ports.


@wp.kernel
def _gather_rank1_port_kernel(
    port: wp.indexedarray(dtype=Any),  # view of a simulation-sized array
    out: wp.array[Any],  # one entry per element the view addresses
):
    dof = wp.tid()
    out[dof] = port[dof]


@wp.kernel
def _gather_mass_matrix_port_kernel(
    port: wp.indexedarray(dtype=wp.float32, ndim=3),  # view selecting robots from a larger set of blocks
    out: wp.array3d[wp.float32],  # (controlled_robot_count, max_controlled_dofs, max_controlled_dofs)
):
    robot, row, col = wp.tid()
    out[robot, row, col] = port[robot, row, col]


@wp.kernel
def _scatter_port_kernel(
    values: wp.array[Any],  # one entry per element the view addresses
    port: wp.indexedarray(dtype=Any),  # view of a simulation-sized array
):
    dof = wp.tid()
    port[dof] = values[dof]


# dtype -> (rank -> gather kernel), the set of dtype/rank combinations any
# controller's ports currently use. Extend this table, not _read_port itself,
# when a controller needs a new port dtype or rank. Every rank-1 dtype shares
# _gather_rank1_port_kernel: it's generic over dtype (Any), so Warp compiles
# one concrete kernel per dtype the table actually uses, from a single body.
_GATHER_KERNELS_BY_DTYPE_AND_RANK = {
    wp.float32: {1: _gather_rank1_port_kernel, 3: _gather_mass_matrix_port_kernel},
    wp.transform: {1: _gather_rank1_port_kernel},
    wp.spatial_vector: {1: _gather_rank1_port_kernel},
    wp.quat: {1: _gather_rank1_port_kernel},
}

# Overloads instantiated lazily on launch change the module hash, making the
# compiled module depend on launch order; declare the table's dtypes up front.
for _dtype, _kernels in _GATHER_KERNELS_BY_DTYPE_AND_RANK.items():
    if 1 in _kernels:
        wp.overload(_gather_rank1_port_kernel, {"port": wp.indexedarray(dtype=_dtype), "out": wp.array[_dtype]})
        wp.overload(_scatter_port_kernel, {"values": wp.array[_dtype], "port": wp.indexedarray(dtype=_dtype)})


def _port_source(
    port: wp.array | wp.indexedarray,
    buffer: wp.array,
    shape: int | tuple[int, ...],
    device: Devicelike,
) -> wp.array:
    """Return the array kernels should read a bound port from.

    A plain array is read in place, with no copy. A view is gathered into ``buffer`` first, since
    kernels take plain arrays. Callers must not write to the returned array.

    Args:
        port: The caller-bound port, a :class:`warp.array` or a view of one.
        buffer: Gather destination for a view, matching ``port`` in shape and dtype.
        shape: Launch shape of the gather, see :func:`_read_port`.
        device: Device to launch on.

    Returns:
        ``port`` itself when it is a plain array, otherwise ``buffer``.
    """
    if isinstance(port, wp.indexedarray):
        _read_port(port, buffer, shape, device)
        return buffer
    return port


def _port_destination(port: wp.array | wp.indexedarray, buffer: wp.array) -> wp.array:
    """Return the array kernels should write a bound output port through.

    A plain array is written in place, with no copy. A view is written through ``buffer`` and then
    scattered into the port by :func:`_write_port`.

    Args:
        port: The caller-bound output port, a :class:`warp.array` or a view of one.
        buffer: Staging array for a view, matching ``port`` in shape and dtype.

    Returns:
        ``port`` itself when it is a plain array, otherwise ``buffer``.
    """
    return buffer if isinstance(port, wp.indexedarray) else port


def _write_port(
    port: wp.array | wp.indexedarray,
    buffer: wp.array,
    shape: int | tuple[int, ...],
    device: Devicelike,
) -> None:
    """Scatter a staged ``buffer`` into a view port; a plain port was already written in place.

    Args:
        port: The caller-bound output port.
        buffer: The array passed to :func:`_port_destination` for ``port``.
        shape: Launch shape of the scatter.
        device: Device to launch on.
    """
    if isinstance(port, wp.indexedarray):
        wp.launch(_scatter_port_kernel, dim=shape, inputs=[buffer], outputs=[port], device=device)


def _read_port(
    port: wp.array | wp.indexedarray,
    buffer: wp.array,
    shape: int | tuple[int, ...],
    device: Devicelike,
) -> None:
    """Copy a bound port into an internal buffer, whatever it is bound to.

    A view has to go through a kernel: :func:`warp.copy` is not recordable under
    APIC graph capture when either side is non-contiguous, so using it here would
    make a controller that reports ``is_graphable()`` fail to export.

    Args:
        port: The caller-bound port, a :class:`warp.array` or a view of one.
            Any dtype/rank combination in :data:`_GATHER_KERNELS_BY_DTYPE_AND_RANK`
            is supported when ``port`` is a view; a plain array supports any
            dtype/rank, since :func:`warp.copy` doesn't care.
        buffer: Destination, matching ``port`` in shape and dtype.
        shape: Launch shape — the length for a 1-D port, ``(robots, rows, cols)``
            for a padded per-robot matrix.
        device: Device to launch on.
    """
    if not isinstance(port, wp.indexedarray):
        wp.copy(buffer, port)
        return

    # A kernel parameter's dtype and dimensionality are part of its type, so
    # a view needs the kernel that matches both.
    kernels_by_rank = _GATHER_KERNELS_BY_DTYPE_AND_RANK.get(port.dtype)
    kernel = kernels_by_rank.get(port.ndim) if kernels_by_rank is not None else None
    if kernel is None:
        raise TypeError(
            f"_read_port has no gather kernel for a {port.ndim}-D indexed array of dtype {port.dtype}; "
            f"add one to _GATHER_KERNELS_BY_DTYPE_AND_RANK in controllers/impl/_common.py."
        )
    wp.launch(kernel, dim=shape, inputs=[port], outputs=[buffer], device=device)
