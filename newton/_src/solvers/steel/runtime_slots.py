# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply template membership changes before collision, without changing tree indexing."""

import warp as wp

from ...geometry.utils import WARP_DETERMINISM_OFF

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel
def _activate(
    active: wp.array[bool],
    starts: wp.array[int],
    ends: wp.array[int],
    children: wp.array[int],
    dofs: wp.array[int],
    body_force: wp.array[wp.spatial_vector],
    arts: wp.array[int],
    constraints: wp.array[int],
    joints: wp.array[int],
    bodies: wp.array[int],
    velocities: wp.array[int],
):
    art = wp.tid()
    value = int(active[art])
    changed = arts[art] != value
    arts[art] = value
    constraints[art] = value
    for j in range(starts[art], ends[art]):
        joints[j] = value
        body = children[j]
        bodies[body] = value
        if changed:
            body_force[body] = wp.spatial_vector()
        for i in range(dofs[j], dofs[j + 1]):
            velocities[i] = value


@wp.kernel
def _filter(
    bodies: wp.array[int],
    active: wp.array[int],
    initial: wp.array[int],
    groups: wp.array[int],
):
    i = wp.tid()
    b = bodies[i]
    if b >= 0:
        groups[i] = wp.where(active[b] != 0, initial[i], 0)


@wp.kernel
def _detach(
    joints: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    active: wp.array[int],
    enabled: wp.array[bool],
):
    j = joints[wp.tid()]
    a = parents[j]
    if active[children[j]] == 0 or (a >= 0 and active[a] == 0):
        enabled[j] = False


def apply_membership(solver, state, active):
    """Update activity masks shared by the dynamics and constraint stages."""
    m = solver.model
    if active.dtype != wp.bool or active.shape != (m.articulation_count,) or active.device != m.device:
        raise ValueError("Expected one boolean per articulation on the model device")
    if solver._enable_sleeping or solver._connect_count or solver._mimic_count:
        raise ValueError("Runtime slots require sleeping, connect and mimic constraints to be disabled")
    if solver._slot_groups is None:
        solver._slot_groups = wp.clone(m.shape_collision_group)
    wp.copy(solver._dynamics_art_mask, active)
    wp.launch(
        _activate,
        dim=m.articulation_count,
        inputs=[
            active,
            m.articulation_start,
            solver._articulation_joint_end,
            m.joint_child,
            m.joint_qd_start,
            state.body_f,
            solver._dynamics_art_active,
            solver._constraint_art_active,
            solver._dynamics_joint_active,
            solver._dynamics_body_active,
            solver._dynamics_dof_active,
        ],
        device=m.device,
    )
    if m.shape_count:
        wp.launch(
            _filter,
            dim=m.shape_count,
            inputs=[m.shape_body, solver._dynamics_body_active, solver._slot_groups, m.shape_collision_group],
            device=m.device,
        )
    if solver._local_joints is not None:
        joints = solver._local_joints.joints
        wp.launch(
            _detach,
            dim=len(joints),
            inputs=[joints, m.joint_parent, m.joint_child, solver._dynamics_body_active, m.joint_enabled],
            device=m.device,
        )
    solver.reset(state)


@wp.kernel
def _preserve(
    active: wp.array[int],
    children: wp.array[int],
    coords: wp.array[int],
    dofs: wp.array[int],
    q: wp.array[float],
    qd: wp.array[float],
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    q_out: wp.array[float],
    qd_out: wp.array[float],
    poses_out: wp.array[wp.transform],
    twists_out: wp.array[wp.spatial_vector],
):
    j = wp.tid()
    if active[j] == 0:
        b = children[j]
        poses_out[b] = poses[b]
        twists_out[b] = twists[b]
        for k in range(coords[j], coords[j + 1]):
            q_out[k] = q[k]
        for k in range(dofs[j], dofs[j + 1]):
            qd_out[k] = qd[k]


def preserve_inactive(solver, source, target):
    """Prevent old data in the alternate output buffer surfacing on removal."""
    m = solver.model
    wp.launch(
        _preserve,
        dim=m.joint_count,
        inputs=[
            solver._dynamics_joint_active,
            m.joint_child,
            m.joint_q_start,
            m.joint_qd_start,
            source.joint_q,
            source.joint_qd,
            source.body_q,
            source.body_qd,
        ],
        outputs=[target.joint_q, target.joint_qd, target.body_q, target.body_qd],
        device=m.device,
    )
