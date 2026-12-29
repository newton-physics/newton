# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Viscoelastic relaxation of VBD rod joints.

Each rod has up to four Maxwell branches in parallel with its equilibrium stiffness.
During a step, each branch adds the restoring force ``g * (e - z)`` with its input
viscous deformation ``z`` held fixed. After VBD accepts the pose, the history
advances once by backward Euler.

Packed parameters and State history have one row per branch. The parameters are
``(tau, bend stiffness, twist stiffness, stretch stiffness)``. The history columns
are viscous bending (x and y), twist and axial extension.
"""

from typing import Any

import warp as wp

from ...core.reset import reset_world_selected
from ...sim import JointType
from ..rod_kernels import compute_geometric_rod_kappa_cached_z

wp.set_module_options({"enable_backward": False})


@wp.func
def _rod_visco_twist_shift(angle: float, reference: float) -> float:
    """Return the offset that moves a twist history from the reference chart to the measured chart."""
    delta = angle - reference
    if delta > wp.pi:
        return 2.0 * wp.pi
    if delta < -wp.pi:
        return -2.0 * wp.pi
    return 0.0


@wp.func
def visco_step_stiffness(stiffness: Any, tau: Any, dt: Any) -> Any:
    """Return the step stiffness ``stiffness * tau / (tau + dt)`` of a Maxwell branch.

    With input viscous deformation ``z`` frozen over a step of duration ``dt > 0`` [s], a branch
    with ``stiffness >= 0`` and relaxation time ``tau >= 0`` [s] contributes restoring force
    ``g * (e - z)`` and tangent stiffness ``g = stiffness * (tau / (tau + dt))`` with respect to
    deformation ``e``. A zero ``stiffness`` or ``tau`` disables the contribution. Parameters must
    be finite and validated on the host before launch.
    """
    return stiffness * (tau / (tau + dt))


@wp.func
def visco_update_history(deformation: Any, history: Any, tau: Any, dt: Any) -> Any:
    """Advance viscous deformation toward the accepted pose by backward Euler."""
    # Compute the smaller weight directly so a rapid release or a slow hold keeps its small residual.
    if tau < dt:
        return deformation + (history - deformation) * (tau / (tau + dt))
    return history + (deformation - history) * (dt / (tau + dt))


@wp.func
def _rod_visco_deformation(
    parent: int,
    child: int,
    X_p: wp.transform,
    X_c: wp.transform,
    rest_kb_local: wp.vec3,
    rest_twist: float,
    body_q: wp.array[wp.transform],
):
    """Return the rod relaxation coordinates ``[bend_x, bend_y, twist, axial extension]`` of a pose."""
    if parent >= 0:
        X_wp = body_q[parent] * X_p
    else:
        X_wp = X_p
    X_wc = body_q[child] * X_c
    q_wp = wp.transform_get_rotation(X_wp)
    kappa = compute_geometric_rod_kappa_cached_z(q_wp, wp.transform_get_rotation(X_wc), rest_kb_local, rest_twist)
    return wp.vec4(
        kappa[0],
        kappa[1],
        kappa[2],
        wp.quat_rotate_inv(q_wp, wp.transform_get_translation(X_wc) - wp.transform_get_translation(X_wp))[2],
    )


@wp.kernel
def prepare_rod_visco_step(
    dt: float,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    body_q: wp.array[wp.transform],
    joint_visco: wp.array[wp.mat44],
    joint_visco_history: wp.array[wp.mat44d],
    joint_visco_twist_reference: wp.array[float],
    # Outputs
    joint_visco_step: wp.array[wp.vec4],
    joint_visco_center: wp.array[wp.vec4],
    joint_visco_center_force: wp.array[wp.vec4],
):
    """Freeze branch sums and the input twist angle before forward prediction.

    All branch twist histories use one chart shift; independently wrapping each history would
    discard elastic twist accumulated over several turns. Neither input State array is modified.
    """
    j = wp.tid()
    visco = joint_visco[j]
    anchor = float(0.0)
    twist_shift = float(0.0)
    child = joint_child[j]
    if (
        joint_type[j] == JointType.ROD
        and child >= 0
        and (visco[0, 2] > 0.0 or visco[1, 2] > 0.0 or visco[2, 2] > 0.0 or visco[3, 2] > 0.0)
    ):
        anchor = _rod_visco_deformation(
            joint_parent[j],
            child,
            joint_X_p[j],
            joint_X_c[j],
            joint_rod_rest_kb_local[j],
            joint_rod_rest_twist[j],
            body_q,
        )[2]
        twist_shift = _rod_visco_twist_shift(anchor, joint_visco_twist_reference[j])
    joint_stiffness = wp.vec3d(0.0)
    weighted_history = wp.vec4d(0.0)
    twist_chart = wp.vec4d(0.0, 0.0, wp.float64(twist_shift), 0.0)
    branch_gain = wp.mat44d(0.0)
    for b in range(4):
        branch = wp.vec4d(visco[b])
        tau = branch[0]
        if tau > wp.float64(0.0):
            # All three modes of a branch share its relaxation time.
            g = visco_step_stiffness(wp.vec3d(branch[1], branch[2], branch[3]), tau, wp.float64(dt))
            branch_gain[b] = wp.vec4d(g[0], g[0], g[1], g[2])
            joint_stiffness = joint_stiffness + g
            weighted_history += wp.cw_mul(branch_gain[b], joint_visco_history[j][b] + twist_chart)
    # A positive row stores its stiffness-weighted viscous deformation. Inactive rows keep zero.
    if joint_stiffness[0] > wp.float64(0.0):
        weighted_history[0] = weighted_history[0] / joint_stiffness[0]
        weighted_history[1] = weighted_history[1] / joint_stiffness[0]
    if joint_stiffness[1] > wp.float64(0.0):
        weighted_history[2] = weighted_history[2] / joint_stiffness[1]
    if joint_stiffness[2] > wp.float64(0.0):
        weighted_history[3] = weighted_history[3] / joint_stiffness[2]
    joint_visco_step[j] = wp.vec4(
        wp.float32(joint_stiffness[0]), wp.float32(joint_stiffness[1]), wp.float32(joint_stiffness[2]), anchor
    )
    center = wp.vec4(weighted_history)
    # Retain the force at the rounded center. Two histories can straddle a float32 coordinate.
    center_force = wp.vec4d(0.0)
    for b in range(4):
        if visco[b][0] > 0.0:
            delta = wp.vec4d(center) - (joint_visco_history[j][b] + twist_chart)
            center_force += wp.cw_mul(branch_gain[b], delta)
    joint_visco_center[j] = center
    joint_visco_center_force[j] = wp.vec4(center_force)


@wp.kernel
def reset_rod_visco_history(
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    joint_world: wp.array[wp.int32],
    joint_visco_initial_history: wp.array[wp.mat44d],
    joint_visco_initial_twist_reference: wp.array[float],
    # Outputs
    joint_visco_history: wp.array[wp.mat44d],
    joint_visco_twist_reference: wp.array[float],
):
    """Restore the rod relaxation history of reset-selected worlds."""
    j = wp.tid()
    if reset_all or reset_world_selected(joint_world[j], world_mask, world_count):
        joint_visco_history[j] = joint_visco_initial_history[j]
        joint_visco_twist_reference[j] = joint_visco_initial_twist_reference[j]


@wp.kernel
def relax_rod_visco_history(
    world_mask: wp.array[wp.bool],
    reset_all: bool,
    world_count: int,
    joint_world: wp.array[wp.int32],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    body_q: wp.array[wp.transform],
    # Outputs
    joint_visco_history: wp.array[wp.mat44d],
    joint_visco_twist_reference: wp.array[float],
):
    """Set every branch's rod relaxation history in selected worlds to the deformation of ``body_q``."""
    j = wp.tid()
    child = joint_child[j]
    if joint_type[j] != JointType.ROD or child < 0:
        return
    if reset_all or reset_world_selected(joint_world[j], world_mask, world_count):
        deformation = _rod_visco_deformation(
            joint_parent[j],
            child,
            joint_X_p[j],
            joint_X_c[j],
            joint_rod_rest_kb_local[j],
            joint_rod_rest_twist[j],
            body_q,
        )
        z = wp.vec4d(deformation)
        joint_visco_history[j] = wp.matrix_from_rows(z, z, z, z)
        joint_visco_twist_reference[j] = deformation[2]


@wp.func
def _rod_visco_branch_update(
    branch: wp.vec4,
    z: wp.vec4d,
    deformation: wp.vec4,
    enabled: bool,
    dt: float,
    twist_shift: float,
):
    """Return a branch's committed history; channels the branch does not drive track the pose."""
    e = wp.vec4d(deformation)
    if not enabled or branch[0] == 0.0:
        return e
    z[2] += wp.float64(twist_shift)
    relaxed = visco_update_history(e, z, wp.float64(branch[0]), wp.float64(dt))
    return wp.vec4d(
        wp.where(branch[1] > 0.0, relaxed[0], e[0]),
        wp.where(branch[1] > 0.0, relaxed[1], e[1]),
        wp.where(branch[2] > 0.0, relaxed[2], e[2]),
        wp.where(branch[3] > 0.0, relaxed[3], e[3]),
    )


@wp.kernel
def update_rod_visco_history(
    dt: float,
    joint_type: wp.array[int],
    joint_enabled: wp.array[bool],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_rod_rest_kb_local: wp.array[wp.vec3],
    joint_rod_rest_twist: wp.array[float],
    body_q: wp.array[wp.transform],
    joint_visco: wp.array[wp.mat44],
    joint_visco_history_in: wp.array[wp.mat44d],
    joint_visco_twist_reference_in: wp.array[float],
    joint_visco_step: wp.array[wp.vec4],
    # Outputs
    joint_visco_history_out: wp.array[wp.mat44d],
    joint_visco_twist_reference_out: wp.array[float],
):
    """Advance every branch's rod relaxation history by one backward-Euler step.

    Each branch relaxes toward the accepted deformation with its time constant. Disabled joints and
    channels a branch does not drive track the pose, so a branch that becomes active starts relaxed.
    """
    j = wp.tid()
    history = joint_visco_history_in[j]
    child = joint_child[j]
    if joint_type[j] != JointType.ROD or child < 0:
        joint_visco_history_out[j] = history
        joint_visco_twist_reference_out[j] = joint_visco_twist_reference_in[j]
        return

    deformation = _rod_visco_deformation(
        joint_parent[j],
        child,
        joint_X_p[j],
        joint_X_c[j],
        joint_rod_rest_kb_local[j],
        joint_rod_rest_twist[j],
        body_q,
    )

    anchor = joint_visco_step[j][3]
    # Move history into the accepted pose's chart before relaxing toward the measured twist.
    twist_shift = _rod_visco_twist_shift(anchor, joint_visco_twist_reference_in[j]) + _rod_visco_twist_shift(
        deformation[2], anchor
    )
    visco = joint_visco[j]
    enabled = joint_enabled[j]
    joint_visco_history_out[j] = wp.matrix_from_rows(
        _rod_visco_branch_update(visco[0], history[0], deformation, enabled, dt, twist_shift),
        _rod_visco_branch_update(visco[1], history[1], deformation, enabled, dt, twist_shift),
        _rod_visco_branch_update(visco[2], history[2], deformation, enabled, dt, twist_shift),
        _rod_visco_branch_update(visco[3], history[3], deformation, enabled, dt, twist_shift),
    )
    joint_visco_twist_reference_out[j] = deformation[2]
