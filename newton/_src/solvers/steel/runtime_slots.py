# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply template membership changes before collision, without changing tree indexing."""

import warp as wp

from ...geometry.utils import WARP_DETERMINISM_OFF
from ...sim.articulation import eval_fk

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
    limit_index: wp.array[int],
    slot_limit_index: wp.array[int],
    refresh: wp.array[int],
    phase: wp.array[int],
    fk_valid: wp.array[int],
    changed: wp.array[int],
    shape_bodies: wp.array[int],
    owners: wp.array[int],
    groups: wp.array[int],
):
    art = wp.tid()
    # Disable shapes in the same launch that commits membership so a retry
    # cannot save a disabled group over the original one.
    if art >= active.shape[0]:
        i = art - active.shape[0]
        b = shape_bodies[i]
        if b >= 0:
            owner = owners[b]
            if owner >= 0 and not active[owner]:
                groups[i] = 0
        return
    value = int(active[art])
    # Mask all position-limit paths, including the row-free diagonal projection.
    if slot_limit_index:
        for i in range(dofs[starts[art]], dofs[ends[art]]):
            slot_limit_index[i] = wp.where(active[art], limit_index[i], -1)
    if arts[art] == value:
        return
    if changed:
        changed[art] = 1
    refresh[art] = 1
    if active[art]:
        # Start the new instance on the same factorization cadence as a fresh tree.
        phase[art] = 0
    fk_valid[art] = 0
    arts[art] = value
    constraints[art] = value
    for j in range(starts[art], ends[art]):
        joints[j] = value
        body = children[j]
        bodies[body] = value
        body_force[body] = wp.spatial_vector()
        for i in range(dofs[j], dofs[j + 1]):
            velocities[i] = value


@wp.kernel
def _prepare(
    bodies: wp.array[int],
    owners: wp.array[int],
    previous: wp.array[int],
    active: wp.array[bool],
    inserted: wp.array[bool],
    saved: wp.array[int],
    groups: wp.array[int],
):
    i = wp.tid()
    if i < active.shape[0]:
        inserted[i] = active[i] and previous[i] == 0
        return
    i -= active.shape[0]
    b = bodies[i]
    if b < 0:
        return
    art = owners[b]
    if art < 0 or previous[art] == int(active[art]):
        return
    if active[art]:
        groups[i] = saved[i]
    else:
        saved[i] = groups[i]


@wp.kernel
def _discard_contacts(
    active: wp.array[int],
    art_a: wp.array[int],
    art_b: wp.array[int],
    dense: wp.array[int],
    free: wp.array[int],
    propagation: wp.array[int],
    bodies: wp.array[int],
    patch_a: wp.array[int],
    patch_b: wp.array[int],
    valid: wp.array[int],
):
    """Cut the links to old rows without touching unrelated contacts or the step clock."""
    i = wp.tid()
    if dense:
        # These endpoints and slot maps still refer to the last solved contact set.
        a = art_a[i]
        b = art_b[i]
        if (a >= 0 and active[a] == 0) or (b >= 0 and active[b] == 0):
            dense[i] = -1
            free[i] = -1
            propagation[i] = -1
    if valid and valid[i] != 0:
        x = patch_a[i]
        y = patch_b[i]
        if (x >= 0 and bodies[x] == 0) or (y >= 0 and bodies[y] == 0):
            valid[i] = 0


def apply_membership(solver, state, active):
    """Update activity masks shared by the dynamics and constraint stages."""
    m = solver.model
    if active.dtype != wp.bool or active.shape != (m.articulation_count,) or active.device != m.device:
        raise ValueError("Expected one boolean per articulation on the model device")
    if solver._connect_count or solver._mimic_count:
        raise ValueError("Runtime slots require connect and mimic constraints to be disabled")
    if m.articulation_count == 0:
        return
    if solver._slot_groups is None:
        solver._slot_groups = wp.empty_like(m.shape_collision_group)
        solver._slot_inserted = wp.empty_like(active)
        mask_in_sleep = solver._sleeping is not None and solver._sleeping.skip_constraints
        if solver._enable_joint_limits and solver._joint_limit_sizes and not mask_in_sleep:
            solver._slot_limit_q_index = wp.empty_like(solver._joint_limit_q_index)
        m._collision_body_active = solver._slot_bodies
    wp.launch(
        _prepare,
        dim=m.articulation_count + m.shape_count,
        inputs=[
            m.shape_body,
            solver._body_to_articulation,
            solver._slot_arts,
            active,
            solver._slot_inserted,
            solver._slot_groups,
            m.shape_collision_group,
        ],
        device=m.device,
    )
    # Keep the insertion edge visible until FK publishes the incoming pose.
    eval_fk(m, state.joint_q, state.joint_qd, state, mask=solver._slot_inserted)
    wp.launch(
        _activate,
        dim=m.articulation_count + m.shape_count,
        inputs=[
            active,
            m.articulation_start,
            solver._articulation_joint_end,
            m.joint_child,
            m.joint_qd_start,
            state.body_f,
            solver._slot_arts,
            solver._constraint_art_active,
            solver._dynamics_joint_active,
            solver._slot_bodies,
            solver._dynamics_dof_active,
            solver._joint_limit_q_index,
            solver._slot_limit_q_index,
            solver._mass_update_requested,
            solver._mass_update_phase,
            solver._fk_id_valid,
            solver._sleeping.changed if solver._sleeping is not None else None,
            m.shape_body,
            solver._body_to_articulation,
            m.shape_collision_group,
        ],
        device=m.device,
    )
    warm = solver._contact_warmstart
    patches = solver._friction_patches.previous if solver._friction_anchors_enabled else None
    if warm or patches is not None:
        wp.launch(
            _discard_contacts,
            dim=solver._max_contacts_alloc,
            inputs=[
                solver._slot_arts,
                solver._contact_art_a,
                solver._contact_art_b,
                solver._ws_prev_dense_slot if warm else None,
                solver._ws_prev_mf_slot if warm else None,
                solver._ws_prev_propagation_slot if warm else None,
                solver._slot_bodies,
                patches.body_a if patches is not None else None,
                patches.body_b if patches is not None else None,
                patches.valid if patches is not None else None,
            ],
            device=m.device,
        )
    if solver._local_joints is not None:
        solver._local_joints.rebind(solver, state)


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
