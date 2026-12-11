# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Theta-weighted treatment of Steel's velocity-product bias (Coriolis, centrifugal and gyroscopic forces).

Steel evaluates the bias ``c(q, v)`` of the inverse dynamics at the start-of-step velocity. MuJoCo's ``implicit``
integrator instead linearizes it at the end of the step: ``(M + h D) dv = M dv_c`` with ``D = dc/dv`` (the RNE
velocity derivative, not symmetric) and ``dv_c`` the constrained velocity change. This module applies the
first-order (Neumann) form of that factor, weighted by ``theta``,

``delta = -theta h H^-1 D(q, v) (v_out - v)``,

measured on each step's position-solve velocity ``v_out`` (before any velocity-only iterations) and stored as the
acceleration ``delta / h``; the next step adds it times its own ``h`` to its unconstrained prediction, which that
step's constraint solve projects like the rest of the prediction. On a smooth trajectory at a fixed ``h`` the
one-step delay changes the step by ``O(h^3)``; across an impact or an ``h`` change it is a first-order term. ``H``
stays symmetric, so every mass solve and constraint path is unchanged. ``D x`` is formed without ``D``: the bias
is quadratic in the velocity, so ``D(v) x = (c(v + s x) - c(v - s x)) / (2 s)`` for any ``s``; the kernel picks
``s = max|v| / max|x|`` per articulation so neither evaluation cancels in float32. The delay makes the step a
two-step recurrence that is only conditionally stable, which is why the solver caps ``theta`` at 0.5.
"""

import numpy as np
import warp as wp

from ...core.reset import reset_world_selected
from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import _active_free_root_dof_start, compute_link_kinematics, write_body_dynamics

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def _block_sync(): ...


@wp.kernel
def eval_velocity_derivative_product(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    articulation_origin: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    is_free_rigid: wp.array[int],
    articulation_active: wp.array[int],
    velocity_start: wp.array[float],
    velocity_end: wp.array[float],
    # scratch
    joint_qd_probe: wp.array[float],
    joint_S_probe: wp.array[wp.spatial_vector],
    body_v_probe: wp.array[wp.spatial_vector],
    body_a_probe: wp.array[wp.spatial_vector],
    body_f_plus: wp.array[wp.spatial_vector],
    body_f_minus: wp.array[wp.spatial_vector],
    body_I_unused: wp.array[wp.spatial_matrix],
    body_terms_unused: wp.array2d[float],
    # outputs
    tau_derivative: wp.array[float],
):
    """Write ``(d tau / d qd) (velocity_end - velocity_start)`` at ``qd = velocity_start``, ``tau = -c(q, qd)``."""
    art = wp.tid()
    start = articulation_start[art]
    end = articulation_joint_end[art]
    if start >= end:
        return
    d0 = joint_qd_start[start]
    d1 = joint_qd_start[end]
    if articulation_active[art] == 0:
        return
    if is_free_rigid[art] != 0:
        # Single free bodies keep Steel's own stabilized gyroscopic update.
        for d in range(d0, d1):
            tau_derivative[d] = 0.0
        return
    v_max = float(0.0)
    x_max = float(0.0)
    for d in range(d0, d1):
        v_max = wp.max(v_max, wp.abs(velocity_start[d]))
        x_max = wp.max(x_max, wp.abs(velocity_end[d] - velocity_start[d]))
    if v_max == 0.0 or x_max == 0.0:
        # D is linear in the velocity: no velocity, or no change, means no correction.
        for d in range(d0, d1):
            tau_derivative[d] = 0.0
        return
    # Bounded so a change far below v_max cannot overflow the scale; it then contributes nothing measurable.
    s = v_max / wp.max(x_max, v_max * 1.0e-30)
    origin = articulation_origin[art]
    for sweep in range(2):
        sign = 1.0
        if sweep == 1:
            sign = -1.0
        for d in range(d0, d1):
            joint_qd_probe[d] = velocity_start[d] + sign * s * (velocity_end[d] - velocity_start[d])
        for i in range(start, end):
            parent = joint_parent[i]
            child = joint_child[i]
            parent_v = wp.spatial_vector()
            parent_a = wp.spatial_vector()
            # A parent outside the articulation (a static anchor) does not move with the probed velocity.
            if parent >= 0 and body_to_articulation[parent] == art:
                parent_v = body_v_probe[parent]
                parent_a = body_a_probe[parent]
            v_s, a_s = compute_link_kinematics(
                i,
                parent,
                child,
                parent_v,
                parent_a,
                origin,
                start,
                joint_type,
                joint_q_start,
                joint_qd_start,
                joint_q,
                joint_qd_probe,
                joint_axis,
                joint_dof_dim,
                body_q,
                body_q_com,
                joint_X_p,
                joint_S_probe,
                body_v_probe,
                body_a_probe,
            )
            f_out = body_f_plus
            if sweep == 1:
                f_out = body_f_minus
            write_body_dynamics(
                child,
                origin,
                wp.vec3(),
                body_q_com[child],
                body_mass[child],
                body_inertia[child],
                v_s,
                a_s,
                0,
                0,
                body_I_unused,
                body_terms_unused,
                f_out,
            )
    # Backward pass on the wrench difference; children come after their parent in joint order.
    for i in range(start, end):
        child = joint_child[i]
        body_f_plus[child] = body_f_plus[child] - body_f_minus[child]
    inv = 0.5 / s
    for k in range(end - start):
        i = end - 1 - k
        child = joint_child[i]
        f = body_f_plus[child]
        q_start = joint_qd_start[i]
        q_end = joint_qd_start[i + 1]
        for d in range(q_start, q_end):
            tau_derivative[d] = -wp.dot(joint_S_probe[d], f) * inv
        parent = joint_parent[i]
        if parent >= 0 and body_to_articulation[parent] == art:
            body_f_plus[parent] = body_f_plus[parent] + f


@wp.kernel
def add_free_root_transport_derivative(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_child: wp.array[int],
    body_to_articulation: wp.array[int],
    is_free_rigid: wp.array[int],
    joint_active: wp.array[int],
    velocity_start: wp.array[float],
    velocity_end: wp.array[float],
    # outputs
    qdd_derivative: wp.array[float],
):
    """Add the derivative of the free-root transport ``w x v`` (added to the predictor outside the bias) along
    ``x = velocity_end - velocity_start`` to the root's linear entries: ``x_w x v + w x x_v``.

    The bias of a free root, taken at its COM, holds ``m w x v``; the transport cancels it in the COM's linear
    acceleration. Differentiating only the bias would leave ``m (x_w x v + w x x_v)`` on the root's linear motion.
    """
    root_index = wp.tid()
    joint = free_root_joint_indices[root_index]
    if joint_active[joint] == 0:
        return
    # A standalone free joint belongs to no articulation and gets no correction.
    art = body_to_articulation[joint_child[joint]]
    if art < 0 or is_free_rigid[art] != 0:
        return
    d = _active_free_root_dof_start(free_root_joint_indices, joint_qd_start, kinematic_joint_mask, root_index)
    if d < 0:
        return
    v = wp.vec3(velocity_start[d + 0], velocity_start[d + 1], velocity_start[d + 2])
    w = wp.vec3(velocity_start[d + 3], velocity_start[d + 4], velocity_start[d + 5])
    xv = wp.vec3(velocity_end[d + 0] - v[0], velocity_end[d + 1] - v[1], velocity_end[d + 2] - v[2])
    xw = wp.vec3(velocity_end[d + 3] - w[0], velocity_end[d + 4] - w[1], velocity_end[d + 5] - w[2])
    c = wp.cross(xw, v) + wp.cross(w, xv)
    for i in range(3):
        qdd_derivative[d + i] = qdd_derivative[d + i] + c[i]


@wp.kernel
def store_velocity_derivative_correction(
    correction: wp.array[float],
    kinematic_dof_mask: wp.array[int],
    dof_active: wp.array[int],
    scale: float,
    # outputs
    lagged: wp.array[float],
):
    d = wp.tid()
    if dof_active[d] == 0 or kinematic_dof_mask[d] != 0:
        lagged[d] = 0.0
        return
    lagged[d] = scale * correction[d]


@wp.kernel
def flag_discontinuous_articulations(
    dof_articulation: wp.array[int],
    qd_in: wp.array[float],
    qd_published: wp.array[float],
    # outputs
    articulation_flag: wp.array[int],
):
    """Flag the articulations whose input velocity differs from the one the previous step published."""
    d = wp.tid()
    art = dof_articulation[d]
    if art >= 0 and qd_in[d] != qd_published[d]:
        articulation_flag[art] = 1


@wp.kernel
def forget_published_velocity(
    dof_articulation: wp.array[int],
    articulation_world: wp.array[int],
    world_mask: wp.array[wp.bool],
    world_count: int,
    # outputs
    qd_published: wp.array[float],
):
    """Mark the DOFs of the articulations ``world_mask`` selects (all with a null mask) as not continuing."""
    d = wp.tid()
    art = dof_articulation[d]
    if art < 0:
        return
    if not world_mask or reset_world_selected(articulation_world[art], world_mask, world_count):
        # NaN never compares equal, so the next step drops the delayed correction.
        qd_published[d] = wp.nan


@wp.kernel
def add_lagged_velocity_terms(
    dof_articulation: wp.array[int],
    articulation_flag: wp.array[int],
    lagged: wp.array[float],
    kinematic_dof_mask: wp.array[int],
    dof_active: wp.array[int],
    scale: float,
    # outputs
    target: wp.array[float],
):
    """``target += scale * lagged`` on the DOFs of articulations that continue from the previous step."""
    d = wp.tid()
    art = dof_articulation[d]
    if art < 0 or articulation_flag[art] != 0:
        return
    if dof_active[d] == 0 or kinematic_dof_mask[d] != 0:
        return
    target[d] = target[d] + scale * lagged[d]


LEVEL_THREADS = 64
"""Threads per articulation block of :func:`eval_velocity_derivative_product_levels`."""


def build_level_schedule(model, articulation_joint_end: np.ndarray) -> dict[str, np.ndarray]:
    """Group each articulation's tree joints by depth; children lists in descending joint order.

    Returns host arrays: ``art_level_start`` [articulation_count + 1], ``level_joint_start`` [levels + 1],
    ``level_joints``, ``child_start`` [joint_count + 1] and ``child_joints``.
    """
    starts = model.articulation_start.numpy()
    parents = model.joint_parent.numpy()
    children = model.joint_child.numpy()
    ends = np.asarray(articulation_joint_end)
    owner = {}
    art_level_start = [0]
    level_joint_start = [0]
    level_joints = []
    kids = [[] for _ in range(model.joint_count)]
    for art in range(model.articulation_count):
        a, b = int(starts[art]), int(ends[art])
        for j in range(a, b):
            owner[int(children[j])] = j

        def tree_parent(j, a=a, b=b):
            p = int(parents[j])
            pj = owner.get(p) if p >= 0 else None
            return pj if pj is not None and a <= pj < b else None

        # Memoized walk: each joint's depth is set once, in any joint order.
        depth = {}
        for j in range(a, b):
            path = []
            k = j
            while k is not None and k not in depth:
                path.append(k)
                k = tree_parent(k)
            d = -1 if k is None else depth[k]
            for k in reversed(path):
                d += 1
                depth[k] = d
            pj = tree_parent(j)
            if pj is not None:
                kids[pj].append(j)
        n_levels = max(depth.values(), default=-1) + 1
        # Bucketing in joint order keeps joint order within a level.
        buckets = [[] for _ in range(n_levels)]
        for j in range(a, b):
            buckets[depth[j]].append(j)
        for bucket in buckets:
            level_joints.extend(bucket)
            level_joint_start.append(len(level_joints))
        art_level_start.append(art_level_start[-1] + n_levels)
        for j in range(a, b):
            owner.pop(int(children[j]), None)
    child_start = [0]
    child_joints = []
    for j in range(model.joint_count):
        # Appended in ascending joint order, so reversing gives descending order.
        child_joints.extend(reversed(kids[j]))
        child_start.append(len(child_joints))

    def as_i32(x):
        return np.asarray(x if len(x) else [0], dtype=np.int32)

    return {
        "art_level_start": as_i32(art_level_start),
        "level_joint_start": as_i32(level_joint_start),
        "level_joints": as_i32(level_joints),
        "child_start": as_i32(child_start),
        "child_joints": as_i32(child_joints),
    }


@wp.kernel(enable_backward=False)
def eval_velocity_derivative_product_levels(
    art_level_start: wp.array[int],
    level_joint_start: wp.array[int],
    level_joints: wp.array[int],
    child_start: wp.array[int],
    child_joints: wp.array[int],
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    articulation_origin: wp.array[wp.vec3],
    body_to_articulation: wp.array[int],
    is_free_rigid: wp.array[int],
    articulation_active: wp.array[int],
    velocity_start: wp.array[float],
    velocity_end: wp.array[float],
    threads: int,
    # scratch
    joint_qd_probe: wp.array[float],
    joint_S_probe: wp.array[wp.spatial_vector],
    body_v_probe: wp.array[wp.spatial_vector],
    body_a_probe: wp.array[wp.spatial_vector],
    body_f_plus: wp.array[wp.spatial_vector],
    body_f_minus: wp.array[wp.spatial_vector],
    joint_wrench: wp.array[wp.spatial_vector],
    body_I_unused: wp.array[wp.spatial_matrix],
    body_terms_unused: wp.array2d[float],
    # outputs
    tau_derivative: wp.array[float],
):
    """:func:`eval_velocity_derivative_product` level by level; one block of ``threads`` per articulation.

    Each lane computes the scale itself (no reduction), the two probe passes run with one barrier per tree level,
    and the backward pass gathers each joint's child-joint wrenches in descending joint order, the order in which
    the serial pass accumulates them, so both kernels give the same result.
    """
    art, lane = wp.tid()
    start = articulation_start[art]
    end = articulation_joint_end[art]
    if start >= end:
        return
    if articulation_active[art] == 0:
        return
    d0 = joint_qd_start[start]
    d1 = joint_qd_start[end]
    skip = is_free_rigid[art] != 0
    v_max = float(0.0)
    x_max = float(0.0)
    for d in range(d0, d1):
        v_max = wp.max(v_max, wp.abs(velocity_start[d]))
        x_max = wp.max(x_max, wp.abs(velocity_end[d] - velocity_start[d]))
    if skip or v_max == 0.0 or x_max == 0.0:
        d = d0 + lane
        while d < d1:
            tau_derivative[d] = 0.0
            d += threads
        return
    s = v_max / wp.max(x_max, v_max * 1.0e-30)
    origin = articulation_origin[art]
    l0 = art_level_start[art]
    l1 = art_level_start[art + 1]
    for sweep in range(2):
        sign = 1.0
        if sweep == 1:
            sign = -1.0
        d = d0 + lane
        while d < d1:
            joint_qd_probe[d] = velocity_start[d] + sign * s * (velocity_end[d] - velocity_start[d])
            d += threads
        _block_sync()
        for lev in range(l0, l1):
            e = level_joint_start[lev] + lane
            while e < level_joint_start[lev + 1]:
                i = level_joints[e]
                parent = joint_parent[i]
                child = joint_child[i]
                parent_v = wp.spatial_vector()
                parent_a = wp.spatial_vector()
                if parent >= 0 and body_to_articulation[parent] == art:
                    parent_v = body_v_probe[parent]
                    parent_a = body_a_probe[parent]
                v_s, a_s = compute_link_kinematics(
                    i,
                    parent,
                    child,
                    parent_v,
                    parent_a,
                    origin,
                    start,
                    joint_type,
                    joint_q_start,
                    joint_qd_start,
                    joint_q,
                    joint_qd_probe,
                    joint_axis,
                    joint_dof_dim,
                    body_q,
                    body_q_com,
                    joint_X_p,
                    joint_S_probe,
                    body_v_probe,
                    body_a_probe,
                )
                f_out = body_f_plus
                if sweep == 1:
                    f_out = body_f_minus
                write_body_dynamics(
                    child,
                    origin,
                    wp.vec3(),
                    body_q_com[child],
                    body_mass[child],
                    body_inertia[child],
                    v_s,
                    a_s,
                    0,
                    0,
                    body_I_unused,
                    body_terms_unused,
                    f_out,
                )
                e += threads
            _block_sync()
    inv = 0.5 / s
    # Backward: deepest level first; a joint's subtree wrench is its child's wrench difference plus its child joints'.
    for r in range(l1 - l0):
        lev = l1 - 1 - r
        e = level_joint_start[lev] + lane
        while e < level_joint_start[lev + 1]:
            i = level_joints[e]
            child = joint_child[i]
            f = body_f_plus[child] - body_f_minus[child]
            for c in range(child_start[i], child_start[i + 1]):
                f = f + joint_wrench[child_joints[c]]
            joint_wrench[i] = f
            for d in range(joint_qd_start[i], joint_qd_start[i + 1]):
                tau_derivative[d] = -wp.dot(joint_S_probe[d], f) * inv
            e += threads
        _block_sync()
