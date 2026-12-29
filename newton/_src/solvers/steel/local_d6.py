# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Standalone maximal D6 constraints for Steel's propagation sweep."""

import operator
from functools import cache

import numpy as np
import warp as wp

from ...geometry.utils import WARP_DETERMINISM_OFF
from ...math import orthonormal_basis
from ...sim import BodyFlags
from ...sim.articulation import eval_angular_coordinates, eval_articulation_ik
from ..constraint_schedule import can_capture_condition, color_constraints, island_color_runs, mark_endpoint_conflicts
from ..islands import IslandRuns, constraint_islands, island_run_end
from .friction_patches import warmstart_dt_scale
from .kernels import CONNECT_PHI_MAX, _spatial_row, propagate_link_pair

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.struct
class _Block:
    parent: wp.int32
    child: wp.int32
    locked: wp.int32
    first: wp.int32
    ja: wp.spatial_matrix
    jb: wp.spatial_matrix
    ra: wp.spatial_matrix
    rb: wp.spatial_matrix
    factor: wp.spatial_matrix
    diagonal_scale: wp.spatial_vector
    bias: wp.spatial_vector
    coord: wp.spatial_vector
    speed_limit: wp.spatial_vector
    drive: wp.spatial_vector
    softness: wp.spatial_vector
    preload: wp.spatial_vector
    resistance: wp.spatial_vector


@wp.struct
class _AxisImpulses:
    passive: wp.spatial_vector
    friction: wp.spatial_vector
    speed: wp.spatial_vector


@wp.func
def _basis(axes: wp.array[wp.vec3], start: int, count: int):
    x = wp.vec3(1.0, 0.0, 0.0)
    y = wp.vec3(0.0, 1.0, 0.0)
    z = wp.vec3(0.0, 0.0, 1.0)
    if count > 0:
        x = axes[start]
        y, z = orthonormal_basis(x)
    if count > 1:
        y = axes[start + 1]
        z = wp.normalize(wp.cross(x, y))
    if count == 3:
        z = axes[start + 2]
    return wp.matrix_from_rows(x, y, z)


@wp.func
def _wrench(f: wp.vec3, t: wp.vec3, center: wp.vec3, point: wp.vec3, anchor: wp.quat):
    a = wp.quat_rotate_inv(anchor, f)
    b = wp.quat_rotate_inv(anchor, t + wp.cross(point - center, f))
    return wp.spatial_vector(a, b)


@wp.func
def _response(body: int, mobility: wp.array3d[float], row: wp.spatial_vector):
    v = wp.spatial_vector()
    if body >= 0:
        for k in range(6):
            for j in range(6):
                v[k] += mobility[body, k, j] * row[j]
    return v


@wp.func
def _factor(block: _Block):
    ja = block.ja
    jb = block.jb
    ra = block.ra
    rb = block.rb
    count = block.locked
    # Store the unit lower triangle and reciprocal pivots of this joint only.
    factor = wp.spatial_matrix()
    for r in range(6):
        for c in range(r + 1):
            if r < count or r == c:
                entry = wp.dot(ja[r], ra[c]) + wp.dot(jb[r], rb[c])
                if r < count:
                    for k in range(c):
                        if factor[k, k] > 0.0:
                            entry -= factor[r, k] * factor[c, k] / factor[k, k]
                if r == c:
                    # Compare against the two separate endpoint contributions. At a
                    # redundant closure the combined diagonal itself is roundoff.
                    if entry > 1.0e-5 * block.diagonal_scale[r]:
                        factor[r, r] = 1.0 / entry
                else:
                    factor[r, c] = entry * factor[c, c]
    block.factor = factor
    return block


@wp.func
def _nearest_turn(angle: float, reference: float):
    period = 2.0 * wp.pi
    return angle + period * wp.round((reference - angle) / period)


@wp.kernel
def _publish_turns(
    joints: wp.array[int],
    dims: wp.array2d[int],
    starts: wp.array[int],
    blocks: wp.array[_Block],
    coords: wp.array[float],
):
    i = wp.tid()
    j = joints[i]
    if dims[j, 1] == 1 and blocks[i].child >= 0:
        k = starts[j] + dims[j, 0]
        # Locked rows precede translations, then the single hinge coordinate.
        coords[k] = _nearest_turn(coords[k], blocks[i].coord[5])


@wp.kernel
def _prepare(
    joints: wp.array[int],
    parent: wp.array[int],
    child: wp.array[int],
    enabled: wp.array[bool],
    attached: wp.array[bool],
    xp: wp.array[wp.transform],
    xc: wp.array[wp.transform],
    pose: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    owner: wp.array[int],
    anchor: wp.array[wp.quat],
    axes: wp.array[wp.vec3],
    dims: wp.array2d[int],
    starts: wp.array[int],
    mobility: wp.array3d[float],
    beta_dt: float,
    dt: float,
    target_start: wp.array[int],
    target: wp.array[float],
    rate: wp.array[float],
    ke: wp.array[float],
    kd: wp.array[float],
    force: wp.array[float],
    damping: wp.array[float],
    stiffness: wp.array[float],
    rest: wp.array[float],
    coords_start: wp.array[int],
    previous_q: wp.array[float],
    speed_limit: wp.array[float],
    activation_fraction: float,
    armature: wp.array[float],
    twists: wp.array[wp.spatial_vector],
    decay: float,
    history: wp.array[float],
    split: wp.array[wp.vec2],
    velocity: wp.array2d[float],
    impulses: wp.array2d[float],
    reactions: wp.array[_AxisImpulses],
    motor: wp.array[wp.spatial_vector],
    blocks: wp.array[_Block],
    accumulated: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    j = joints[i]
    a = parent[j]
    b = child[j]
    block = _Block()
    block.parent = a
    block.child = b
    motor[i] = wp.spatial_vector()
    reactions[i] = _AxisImpulses()
    if not enabled[j] or not attached[j]:
        accumulated[i] = wp.spatial_vector()
        block.child = -1
        blocks[i] = block
        return
    pa = xp[j]
    ca = wp.vec3()
    qa = wp.quat_identity()
    if a >= 0:
        pa = pose[a] * pa
        ca = wp.transform_point(pose[a], com[a])
        qa = anchor[owner[a]]
    pb = pose[b] * xc[j]
    cb = wp.transform_point(pose[b], com[b])
    qb = anchor[owner[b]]
    point = wp.transform_get_translation(pb)
    rot = wp.transform_get_rotation(pa)
    rot_b = wp.transform_get_rotation(pb)
    dx = wp.quat_rotate_inv(rot, point - wp.transform_get_translation(pa))
    relative = wp.quat_inverse(rot) * rot_b
    vector = wp.vec3(relative[0], relative[1], relative[2])
    if relative[3] < 0.0:
        vector = -vector
    angle = 2.0 * wp.atan2(wp.length(vector), wp.abs(relative[3]))
    dr = wp.normalize(vector) * angle
    n = dims[j, 0]
    m = dims[j, 1]
    first = starts[j]
    lin = _basis(axes, first, n)
    ang = _basis(axes, first + n, m)
    coords = ang * dr
    if m == 1:
        # A hinge's error lies in its swing, independent of free twist.
        axis = ang[0]
        rotated = wp.quat_rotate(relative, axis)
        swing = wp.cross(axis, rotated)
        sine = wp.length(swing)
        cosine = wp.dot(axis, rotated)
        if sine > 0.0:
            swing *= wp.atan2(sine, cosine) / sine
        elif cosine < 0.0:
            # At a half turn either locked axis gives a valid shortest swing.
            swing = wp.pi * ang[1]
        coords = ang * swing
        twist = 2.0 * wp.atan2(wp.dot(vector, axis), wp.abs(relative[3]))
        coords[0] = _nearest_turn(twist, previous_q[coords_start[j] + n])
    if m >= 2:
        coords, ang = eval_angular_coordinates(axes, first + n, m, rot, rot_b)
    count = 6 - n - m
    block.locked = count
    block.first = first
    ja = wp.spatial_matrix()
    jb = wp.spatial_matrix()
    ra = wp.spatial_matrix()
    rb = wp.spatial_matrix()
    peak = float(0.0)
    bias = wp.spatial_vector()
    q = wp.spatial_vector()
    for k in range(6):
        f = wp.vec3()
        t = wp.vec3()
        row = int(0)
        value = float(0.0)
        if k < 3:
            f = wp.quat_rotate(rot, lin[k])
            value = wp.dot(lin[k], dx)
            row = wp.where(k < n, count + k, k - n)
        else:
            u = k - 3
            t = ang[u]
            if m < 2:
                t = wp.quat_rotate(rot, t)
            value = coords[u]
            row = wp.where(u < m, count + n + u, 3 - n + u - m)
        q[row] = value
        # The translation axes rotate with the parent. Both moments therefore
        # use the child anchor, even when the joint permits translation.
        wa = _wrench(-f, -t, ca, point, qa)
        wb = _wrench(f, t, cb, point, qb)
        if row < count:
            # Compare locked errors in normalized units, excluding the world's Jacobian.
            norm_sq = wp.dot(wb, wb)
            if a >= 0:
                norm_sq += wp.dot(wa, wa)
            error = wp.abs(value) / wp.sqrt(norm_sq)
            if wp.isfinite(error):
                peak = wp.max(peak, error)
            bias[row] = value * beta_dt
        ja[row] = wa
        jb[row] = wb
        ra[row] = _response(a, mobility, wa)
        rb[row] = _response(b, mobility, wb)
        if split:
            ra[row] *= split[i][0]
            rb[row] *= split[i][1]
    diagonal_scale = wp.spatial_vector()
    for r in range(6):
        diagonal_scale[r] = wp.abs(wp.dot(ja[r], ra[r])) + wp.abs(wp.dot(jb[r], rb[r]))
    block.diagonal_scale = diagonal_scale
    block.ja = ja
    block.jb = jb
    block.ra = ra
    block.rb = rb
    if peak > CONNECT_PHI_MAX:
        bias *= CONNECT_PHI_MAX / peak
    block.bias = bias
    block.coord = q
    drive = wp.spatial_vector()
    softness = wp.spatial_vector()
    preload = wp.spatial_vector()
    resistance = wp.spatial_vector()
    initial_a = wp.spatial_vector()
    if a >= 0:
        initial_a = wp.spatial_vector(
            wp.quat_rotate_inv(qa, wp.spatial_top(twists[a])), wp.quat_rotate_inv(qa, wp.spatial_bottom(twists[a]))
        )
    initial_b = wp.spatial_vector(
        wp.quat_rotate_inv(qb, wp.spatial_top(twists[b])), wp.quat_rotate_inv(qb, wp.spatial_bottom(twists[b]))
    )
    for r in range(count, 6):
        dof = first + r - count
        error = target[target_start[j] + r - count] - q[r]
        drive[r] = dt * (ke[dof] * error + kd[dof] * rate[dof])
        softness[r] = dt * (dt * ke[dof] + kd[dof])
        initial = wp.dot(ja[r], initial_a) + wp.dot(jb[r], initial_b)
        # Gate once on the relative speed before any drive or constraint impulses.
        if speed_limit:
            bound = speed_limit[dof]
            if bound > 0.0 and wp.isfinite(bound) and wp.abs(initial) >= activation_fraction * bound:
                block.speed_limit[r] = bound
        displacement = rest[coords_start[j] + r - count] - q[r]
        preload[r] = armature[dof] * initial + dt * (force[dof] + stiffness[dof] * displacement)
        resistance[r] = armature[dof] + dt * (dt * stiffness[dof] + damping[dof])
    block.preload = preload
    block.resistance = resistance
    block.drive = drive
    block.softness = softness
    if a >= 0 and owner[a] == owner[b]:
        blocks[i] = block
    else:
        blocks[i] = _factor(block)
        if decay > 0.0:
            # Free axes hold unilateral stops that may no longer be active.
            if history:
                decay *= warmstart_dt_scale(dt, history)
            seed = accumulated[i] * decay
            for r in range(count, 6):
                seed[r] = 0.0
            accumulated[i] = seed
            # The contact warm start propagates these reactions through the trees.
            for side in range(2):
                body = wp.where(side == 0, a, b)
                if body >= 0:
                    impulse = wp.transpose(wp.where(side == 0, ja, jb)) * seed
                    dv = wp.transpose(wp.where(side == 0, ra, rb)) * seed
                    for k in range(6):
                        wp.atomic_add(velocity, body, k, dv[k])
                        wp.atomic_add(impulses, body, k, impulse[k])
            return
    accumulated[i] = wp.spatial_vector()


@wp.kernel
def _reset_locked(
    joints: wp.array[int],
    children: wp.array[int],
    worlds: wp.array[int],
    mask: wp.array[bool],
    accumulated: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    world = worlds[children[joints[i]]]
    if mask[wp.where(world < 0, mask.shape[0] - 1, world)]:
        accumulated[i] = wp.spatial_vector()


@wp.kernel
def _refine(
    jobs: wp.array[wp.vec4i],
    items: wp.array[int],
    starts: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    propagation_joint_S_flat: wp.array2d[float],
    propagation_body_com_rel: wp.array2d[float],
    propagation_tree_U: wp.array2d[float],
    propagation_tree_D_inv: wp.array3d[float],
    scratch: wp.array3d[float],
    projected: wp.array2d[float],
    blocks: wp.array[_Block],
    runs: wp.array[wp.vec3i],
    responses: wp.array3d[wp.spatial_vector],
    cross: wp.array3d[wp.spatial_vector],
):
    # Independent closure responses can share the read-only factors.
    # Each job owns a disjoint slice of the workspace for each direction.
    group, r = wp.tid()
    job = jobs[group]
    art = job[0]
    body_offset = job[2]
    for k in range(job[1], jobs[group + 1][1]):
        b = blocks[items[k]]
        if b.child < 0:
            continue
        propagate_link_pair(
            starts[art],
            starts[art + 1],
            b.parent,
            b.child,
            b.ja[r],
            b.jb[r],
            joint_parent,
            joint_child,
            joint_qd_start,
            joint_dof_dim,
            propagation_joint_S_flat,
            propagation_body_com_rel,
            propagation_tree_U,
            propagation_tree_D_inv,
            projected[r],
            scratch[r],
            body_offset,
            job[3],
        )
        responses[k, r, 0] = _spatial_row(scratch[r], b.parent + body_offset)
        responses[k, r, 1] = _spatial_row(scratch[r], b.child + body_offset)
        # The same tree pass also gives the motion at every subsequent closure.
        if runs:
            i = items[k]
            width = runs[i][0]
            for h in range(1, runs[i][1]):
                other = blocks[i + width * h]
                if other.child >= 0:
                    cross[runs[i][2] + h - 1, 0, r] = _spatial_row(scratch[r], other.parent + body_offset)
                    cross[runs[i][2] + h - 1, 1, r] = _spatial_row(scratch[r], other.child + body_offset)


@wp.kernel
def _factor_loops(items: wp.array[int], responses: wp.array3d[wp.spatial_vector], blocks: wp.array[_Block]):
    k = wp.tid()
    i = items[k]
    b = blocks[i]
    if b.child < 0:
        return
    for r in range(6):
        b.ra[r] = responses[k, r, 0]
        b.rb[r] = responses[k, r, 1]
    # On a planar linkage even the separate endpoint mobilities can be
    # roundoff along a redundant axis. Use a relative floor within each
    # physical unit so a tiny frame tilt cannot generate a huge impulse.
    linear = float(0.0)
    angular = float(0.0)
    for r in range(6):
        if wp.length_sq(wp.spatial_top(b.ja[r])) > 0.0:
            linear = wp.max(linear, b.diagonal_scale[r])
        else:
            angular = wp.max(angular, b.diagonal_scale[r])
    for r in range(6):
        scale = wp.where(wp.length_sq(wp.spatial_top(b.ja[r])) > 0.0, linear, angular)
        b.diagonal_scale[r] = wp.max(b.diagonal_scale[r], 0.01 * scale)
    blocks[i] = _factor(b)


@wp.func
def _split_tree(body: int, other: int, owners: wp.array[int]):
    """Return the tree whose links a batch job splits at ``body``, or -1 for the world and closures."""
    if body < 0 or (other >= 0 and owners[body] == owners[other]):
        return -1
    return owners[body]


@wp.kernel
def _count_split_links(
    start: int,
    joints: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    owners: wp.array[int],
    attached: wp.array[bool],
    seen: wp.array[int],
    links: wp.array[int],
):
    j = joints[start + wp.tid()]
    if not attached[j]:
        return
    a = parents[j]
    b = children[j]
    for side in range(2):
        body = wp.where(side == 0, a, b)
        tree = _split_tree(body, wp.where(side == 0, b, a), owners)
        # Count each link once per batch, however many jobs share it.
        if tree >= 0:
            if wp.atomic_add(seen, body, 1) == 0:
                wp.atomic_add(links, tree, 1)


@wp.kernel
def _write_split(
    start: int,
    joints: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    owners: wp.array[int],
    links: wp.array[int],
    split: wp.array[wp.vec2],
):
    i = start + wp.tid()
    j = joints[i]
    a = parents[j]
    b = children[j]
    factor = wp.vec2(1.0, 1.0)
    tree = _split_tree(a, b, owners)
    if tree >= 0:
        factor[0] = float(wp.max(links[tree], 1))
    tree = _split_tree(b, a, owners)
    if tree >= 0:
        factor[1] = float(wp.max(links[tree], 1))
    split[i] = factor


@wp.kernel
def _clear_split(
    start: int,
    joints: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    owners: wp.array[int],
    seen: wp.array[int],
    links: wp.array[int],
):
    j = joints[start + wp.tid()]
    a = parents[j]
    b = children[j]
    for side in range(2):
        body = wp.where(side == 0, a, b)
        tree = _split_tree(body, wp.where(side == 0, b, a), owners)
        if tree >= 0:
            seen[body] = 0
            links[tree] = 0


@wp.func
def _allowed(
    old: int, new: int, owners: wp.array[int], free: wp.array[int], world: wp.array[int], active: wp.array[int]
):
    if old < 0:
        return new == old
    if new < 0 or new >= owners.shape[0] or (active and active[new] == 0):
        return False
    a = owners[old]
    b = owners[new]
    # The tree propagation plan and the same-tree closure classification
    # remain valid when only independent free bodies change owners.
    return b >= 0 and (a == b or (free[a] != 0 and free[b] != 0 and world[a] == world[b]))


@wp.kernel
def _rebind(
    joints: wp.array[int],
    offsets: wp.array[int],
    candidates: wp.array[int],
    endpoints: wp.array[wp.vec2i],
    owners: wp.array[int],
    free: wp.array[int],
    world: wp.array[int],
    active: wp.array[int],
    starts: wp.array[int],
    dofs: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    q: wp.array[float],
    qd: wp.array[float],
    accepted: wp.array[bool],
    accumulated: wp.array[wp.spatial_vector],
):
    j = joints[wp.tid()]
    a = parents[j]
    b = children[j]
    if endpoints:
        new_a = endpoints[j][0]
        new_b = endpoints[j][1]
        child_ok = _allowed(b, new_b, owners, free, world, active)
        if not child_ok and offsets and new_b >= 0 and new_b < owners.shape[0]:
            if not active or active[new_b] != 0:
                i = wp.tid()
                for k in range(offsets[i], offsets[i + 1]):
                    if owners[new_b] == candidates[k]:
                        child_ok = True
                        break
        ok = new_a != new_b and child_ok and _allowed(a, new_a, owners, free, world, active)
        accepted[j] = ok
        if ok:
            if a == new_a and b == new_b:
                return
            parents[j] = new_a
            children[j] = new_b
    elif active[b] == 0 or (a >= 0 and active[a] == 0):
        accepted[j] = False
    else:
        return
    # A new occupant starts without the previous turn count or reaction.
    accumulated[wp.tid()] = wp.spatial_vector()
    for k in range(starts[j], starts[j + 1]):
        q[k] = 0.0
    for k in range(dofs[j], dofs[j + 1]):
        qd[k] = 0.0


@wp.kernel
def _mark_endpoints(
    joints: wp.array[int],
    enabled: wp.array[bool],
    attached: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    owners: wp.array[int],
    worlds: wp.array[int],
    seen: wp.array[int],
    counts: wp.array[int],
    bodies: wp.array2d[int],
    slots: wp.array[int],
):
    j = joints[wp.tid()]
    if enabled[j] and attached[j]:
        for side in range(2):
            body = wp.where(side == 0, parents[j], children[j])
            if body >= 0 and wp.atomic_add(seen, body, 1) == 0:
                world = worlds[owners[body]]
                slot = wp.atomic_add(counts, world, 1)
                if slot < bodies.shape[1]:
                    bodies[world, slot] = body
                    slots[body] = slot


@wp.func
def _load(body: int, data: wp.array2d[float]):
    v = wp.spatial_vector()
    if body >= 0:
        for k in range(6):
            v[k] = data[body, k]
    return v


@wp.func
def _apply(
    body: int,
    twist: wp.spatial_vector,
    impulse: wp.spatial_vector,
    velocity: wp.array2d[float],
    impulses: wp.array2d[float],
):
    if body >= 0:
        for k in range(6):
            velocity[body, k] = twist[k]
            impulses[body, k] += impulse[k]


@cache
def _get_solve_kernel(min_locked: int, closures: bool = False):
    """Skip drive and limit code for rows locked on every joint in the batch."""

    @wp.kernel(module="unique", enable_backward=False, module_options=WARP_DETERMINISM_OFF)
    def _solve(
        start: int,
        stop: int,
        stride: int,
        keys: wp.array[wp.int64],
        order: wp.array[int],
        blocks: wp.array[_Block],
        lower: wp.array[float],
        upper: wp.array[float],
        effort: wp.array[float],
        motor: wp.array[wp.spatial_vector],
        reactions: wp.array[_AxisImpulses],
        friction: wp.array[float],
        use_friction: bool,
        activation_gap: float,
        limits: bool,
        dt: float,
        beta: float,
        biased: bool,
        velocity: wp.array2d[float],
        impulses: wp.array2d[float],
        accumulated: wp.array[wp.spatial_vector],
        loop_runs: wp.array[wp.vec3i],
        cross: wp.array3d[wp.spatial_vector],
        changes: wp.array[wp.spatial_vector],
    ):
        first = start + wp.tid()
        end = stop
        if keys:
            end = island_run_end(keys, first, stop)
        for cursor in range(first, end, stride):
            i = cursor
            if order:
                i = order[cursor]
            b = blocks[i]
            if b.child < 0:
                continue
            va = _load(b.parent, velocity)
            vb = _load(b.child, velocity)
            if wp.static(closures):
                # Keep the original body velocities until the combined tree pass.
                # Each lane visits one tree and owns all of its changes.
                base_a = va
                base_b = vb
                for j in range(first, i, stride):
                    if blocks[j].child >= 0:
                        slot = loop_runs[j][2] + (i - j) // stride - 1
                        prior_delta = changes[j]
                        for r in range(6):
                            va += cross[slot, 0, r] * prior_delta[r]
                            vb += cross[slot, 1, r] * prior_delta[r]
            delta = wp.spatial_vector()
            previous = accumulated[i]
            # Scalar stops on the free axes. The locked block corrects their coupled motion.
            applied = motor[i]
            reaction = reactions[i]
            # Fixed bounds keep the six row indices constant through compilation.
            # The runtime lock count still selects the free axes and triangular block.
            for r in range(min_locked, 6):
                if r >= b.locked:
                    axis = b.first + r - b.locked
                    speed = wp.dot(b.ja[r], va) + wp.dot(b.jb[r], vb)
                    inv = b.factor[r, r]
                    if biased and inv > 0.0:
                        # Backward Euler at the velocity after the incremental motor impulse.
                        change = (b.drive[r] - b.softness[r] * speed - applied[r]) * inv / (inv + b.softness[r])
                        cap = effort[axis] * dt
                        total = wp.clamp(applied[r] + change, -cap, cap)
                        step = total - applied[r]
                        applied[r] = total
                        va += b.ra[r] * step
                        vb += b.rb[r] * step
                        speed += step / inv
                        delta[r] = step
                        # Passive impedance and feed-forward loads are independent of drive saturation.
                        force_step = (
                            (b.preload[r] - b.resistance[r] * speed - reaction.passive[r])
                            * inv
                            / (inv + b.resistance[r])
                        )
                        reaction.passive[r] += force_step
                        va += b.ra[r] * force_step
                        vb += b.rb[r] * force_step
                        speed += force_step / inv
                        delta[r] += force_step
                    if use_friction and inv > 0.0:
                        bound = dt * wp.max(friction[axis], 0.0)
                        drag = wp.clamp(reaction.friction[r] - speed * inv, -bound, bound)
                        change_drag = drag - reaction.friction[r]
                        reaction.friction[r] = drag
                        va += b.ra[r] * change_drag
                        vb += b.rb[r] * change_drag
                        speed += change_drag / inv
                        delta[r] += change_drag
                    if b.speed_limit[r] > 0.0 and inv > 0.0:
                        bound = b.speed_limit[r]
                        unconstrained = speed - reaction.speed[r] / inv
                        correction = (wp.clamp(unconstrained, -bound, bound) - speed) * inv
                        reaction.speed[r] += correction
                        va += b.ra[r] * correction
                        vb += b.rb[r] * correction
                        speed += correction / inv
                        delta[r] += correction
                    if limits:
                        lo = lower[axis] - b.coord[r]
                        hi = upper[axis] - b.coord[r]
                        gain = wp.where(biased, beta, 0.0)
                        vmin = wp.where(lo > 0.0, lo * gain, lo) / dt
                        vmax = wp.where(hi < 0.0, hi * gain, hi) / dt
                        updated = float(0.0)
                        if b.coord[r] <= lower[axis] + activation_gap:
                            updated = wp.max(0.0, previous[r] + (vmin - speed) * inv)
                        if b.coord[r] >= upper[axis] - activation_gap:
                            updated += wp.min(0.0, previous[r] + (vmax - speed) * inv)
                        step = updated - previous[r]
                        previous[r] = updated
                        va += b.ra[r] * step
                        vb += b.rb[r] * step
                        delta[r] += step
            reactions[i] = reaction
            motor[i] = applied
            for r in range(6):
                if r < b.locked:
                    val = -wp.dot(b.ja[r], va) - wp.dot(b.jb[r], vb)
                    if biased:
                        val -= b.bias[r]
                    for c in range(r):
                        val -= b.factor[r, c] * delta[c]
                    delta[r] = val
            for k in range(6):
                r = wp.static(5 - k)
                if r < b.locked:
                    val = delta[r] * b.factor[r, r]
                    for c in range(r + 1, 6):
                        if c < b.locked:
                            val -= b.factor[c, r] * delta[c]
                    delta[r] = val
                    # Locked rows have no stops. Keep their reactions in those unused slots.
                    previous[r] += val
                    va += b.ra[r] * val
                    vb += b.rb[r] * val
            accumulated[i] = previous
            if wp.static(closures):
                changes[i] = delta
                va = base_a
                vb = base_b
            _apply(b.parent, va, wp.transpose(b.ja) * delta, velocity, impulses)
            _apply(b.child, vb, wp.transpose(b.jb) * delta, velocity, impulses)

    return _solve


@wp.kernel
def _add_wrenches(
    blocks: wp.array[_Block],
    accumulated: wp.array[wp.spatial_vector],
    motor: wp.array[wp.spatial_vector],
    reactions: wp.array[_AxisImpulses],
    owner: wp.array[int],
    anchor: wp.array[wp.quat],
    origin: wp.array[wp.vec3],
    pose: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    inv_dt: float,
    wrenches: wp.array[wp.spatial_vector],
):
    """Shift each endpoint's solved wrench from its COM to its tree origin."""
    i = wp.tid()
    block = blocks[i]
    if block.child < 0:
        return
    axes = reactions[i]
    load = (accumulated[i] + motor[i] + axes.passive + axes.friction + axes.speed) * inv_dt
    for side in range(2):
        body = block.parent
        wrench = wp.transpose(block.ja) * load
        if side == 1:
            body = block.child
            wrench = wp.transpose(block.jb) * load
        if body >= 0:
            art = owner[body]
            force = wp.quat_rotate(anchor[art], wp.spatial_top(wrench))
            torque = wp.quat_rotate(anchor[art], wp.spatial_bottom(wrench))
            offset = wp.transform_point(pose[body], com[body]) - origin[art]
            wp.atomic_add(wrenches, body, wp.spatial_vector(force, torque + wp.cross(offset, force)))


def mixed_tree_batch(trees, kinds, device):
    """Pack one (articulation, kernel kind) per warp for the mixed impulse kernel."""
    entries = [(art, kinds[key]) for key, batch in trees.items() for art in batch]
    return {-1: wp.array(entries, dtype=wp.vec2i, device=device)}


def _island_batches(groups, resources, reserved):
    """Keep the first color wide, then serialize jobs only on shared links.

    Leading closures can move together before independent attachments.
    Stop at a payload reservation or a closure that needs an earlier load.
    """
    closures, ordinary = [], []
    loaded = set()
    stop = 0
    for group in groups:
        if any(i in reserved for i in group):
            break
        loops = [i for i in group if resources[i][0] == resources[i][1]]
        if any(resources[i][0] in loaded for i in loops):
            break
        if loops:
            closures.append(sorted(loops, key=lambda i: resources[i][0]))
        jobs = [i for i in group if resources[i][0] != resources[i][1]]
        if jobs:
            ordinary.append(jobs)
            loaded.update(node for i in jobs for node in resources[i])
        stop += 1
    if len(ordinary) < 3:
        return groups
    tail = [i for group in ordinary[1:] for i in group]
    return [*closures, ordinary[0], tail, *groups[stop:]]


class LocalD6:
    """Color authored joints once, preserving stable slots across enable/disable edits."""

    def __init__(self, solver, indices):
        m = solver.model
        axis_counts = m.joint_dof_dim.numpy()[indices].sum(axis=1)
        self.solve_kernel = _get_solve_kernel(6 - int(axis_counts.max()))
        parents = m.joint_parent.numpy()[indices]
        children = m.joint_child.numpy()[indices]
        owner = solver._body_to_articulation.numpy()
        plan = solver._model_plan
        for a, b in zip(parents, children, strict=True):
            if owner[b] < 0 or (a >= 0 and owner[a] < 0):
                raise ValueError("local_d6 requires articulated or free endpoints")
            # Fixed and kinematic links have no response rows or slots in the body map.
            if plan.response_dof_count[owner[b]] == 0 or (a >= 0 and plan.response_dof_count[owner[a]] == 0):
                raise ValueError("local_d6 requires dynamic endpoints; anchor fixed links to the world (-1)")
            if a >= 0 and (a == b or plan.articulation_world[owner[a]] != plan.articulation_world[owner[b]]):
                raise ValueError("local_d6 requires distinct links in the same world")
        pairs = list(zip(parents.tolist(), children.tolist(), strict=True))
        # Propagate a color before solving another joint on the same tree.
        # This serializes dependent links, including closures with shared ancestors.
        resources = [(int(owner[a]) if a >= 0 else -1, int(owner[b])) for a, b in pairs]
        # Reserve the entire possible write set so payload changes cannot
        # introduce a tree conflict or require rebuilding a captured schedule.
        targets = solver.local_d6_child_trees
        if targets:
            positions = {j: i for i, j in enumerate(indices)}
            for joint, trees in targets.items():
                if joint not in positions:
                    raise ValueError("local_d6_child_trees keys must be standalone joint indices")
                i = positions[joint]
                parent, child = resources[i]
                choices = tuple(dict.fromkeys((child, *(operator.index(tree) for tree in trees))))
                if any(
                    art < 0
                    or art >= m.articulation_count
                    or art == parent
                    or plan.is_free_rigid[art]
                    or plan.response_dof_count[art] == 0
                    or plan.articulation_world[art] != plan.articulation_world[child]
                    for art in choices
                ):
                    raise ValueError(
                        "local_d6_child_trees requires dynamic, non-free child trees distinct from the parent in the same world"
                    )
                resources[i] = (parent, *choices)
        groups = color_constraints(resources)
        # A free hub with many offset loads can amplify position error if every
        # sweep visits the spokes in the same order. Mirror the second half of
        # the iterations. Keep the forward order for chains and tree propagation.
        self.mirror = len(groups) > 2 and all(plan.is_free_rigid[art] for pair in resources for art in pair if art >= 0)
        batch_links = False
        if solver.local_d6 == "islands" and not self.mirror:
            reserved = {i for i, joint in enumerate(indices) if targets and joint in targets}
            batches = _island_batches(groups, resources, reserved)
            batch_links = batches is not groups
            groups = batches
        islands = constraint_islands(resources)
        ordered = []
        self.schedule = []
        # Runtime bindings belong to this solver. The model still supplies
        # the authored enable flags and can be shared with other solvers.
        self.parents = wp.clone(m.joint_parent)
        self.children = wp.clone(m.joint_child)
        attached = np.zeros(m.joint_count, dtype=bool)
        attached[indices] = True
        self.attached = wp.array(attached, dtype=bool, device=m.device)
        # Retargets may move an endpoint only between dynamic free bodies.
        free = (plan.is_free_rigid != 0) & (plan.response_dof_count > 0)
        self.free = wp.array(free.astype(np.int32), dtype=wp.int32, device=m.device)
        self.use_runs = batch_links
        # Batches whose jobs reach one tree more than once. Endpoint edits keep links
        # within their trees, so other batches never split a tree.
        split_batches = []
        for group in groups:
            trees = {}
            for art in sorted({art for i in group for art in resources[i] if art >= 0}):
                if not plan.is_free_rigid[art] and plan.response_dof_count[art] > 0:
                    trees.setdefault(int(plan.response_dof_count[art]), []).append(art)
            self.schedule.append((len(ordered), len(group), trees, 1))
            reached = [
                tree for i in group if resources[i][0] != resources[i][1] for tree in resources[i][:2] if tree >= 0
            ]
            if len(reached) > len(set(reached)):
                split_batches.append((len(ordered), len(group)))
            ordered.extend(sorted(group, key=lambda i: islands[resources[i][1]]))
        # A batch job sees changes on other links of its trees only after the batch.
        # As in mass splitting, each job sees a tree reached through k links with
        # k times its inverse mass, so their simultaneous corrections cannot overshoot.
        # The factors follow the current endpoints and are rebuilt after every edit.
        self.split_batches = split_batches
        self.split = None
        if split_batches:
            self.split = wp.ones(len(indices), dtype=wp.vec2, device=m.device)
            self.split_seen = wp.zeros(m.body_count, dtype=int, device=m.device)
            self.split_links = wp.zeros(m.articulation_count, dtype=int, device=m.device)
        self.fused = None
        if self.mirror:
            runs = island_color_runs(
                (islands[resources[i][1]] for i in ordered[start : start + count])
                for start, count, _, _ in self.schedule
            )
            if len(runs) < len(groups):
                self.fused = [(start, width, {}, count) for start, width, count in runs]
        self.cross = self.changes = self.loop_runs = None
        loops = {}
        for i, idx in enumerate(ordered):
            a, b = pairs[idx]
            if a >= 0 and owner[a] == owner[b]:
                loops.setdefault(int(owner[b]), []).append(i)
        if loops:
            # A closure retains its tree through rebind. A unique negative ID
            # for every other joint prevents merging across its color.
            lanes = [-i - 1 for i in ordered]
            for tree, members in loops.items():
                for slot in members:
                    lanes[slot] = tree
            batches = island_color_runs(
                (lanes[start : start + count] for start, count, _, _ in self.schedule), max_colors=4
            )
            if len(batches) < len(self.schedule):
                trees_by_start = {start: trees for start, _, trees, _ in self.schedule}
                self.schedule = [(start, width, trees_by_start[start], n) for start, width, n in batches]
                # Unrelated joints may have more free axes than any closure.
                closure_axes = max(axis_counts[ordered[i]] for members in loops.values() for i in members)
                self.closure_kernel = _get_solve_kernel(6 - int(closure_axes), True)
                # Store six responses at both endpoints for each forward pair.
                runs = [(0, 0, 0)] * len(ordered)
                pair_count = 0
                for start, width, colors in batches:
                    for j in range(width * (colors - 1)):
                        remaining = colors - j // width
                        runs[start + j] = (width, remaining, pair_count)
                        pair_count += remaining - 1
                self.loop_runs = wp.array(runs, dtype=wp.vec3i, device=m.device)
                self.cross = wp.empty((pair_count, 2, 6), dtype=wp.spatial_vector, device=m.device)
                self.changes = wp.empty(len(indices), dtype=wp.spatial_vector, device=m.device)
        self.payload_batch = None
        self.offsets = self.candidates = None
        if targets:
            # Retargetable attachments reserve every candidate tree. Their last
            # colors can share a solve if the live endpoints use distinct trees.
            split = len(self.schedule)
            for start, count, _, colors in reversed(self.schedule):
                if colors != 1 or any(indices[i] not in targets for i in ordered[start : start + count]):
                    break
                split -= 1
            if len(self.schedule) - split >= 2 and m.device.is_cuda and wp.is_conditional_graph_supported():
                self.payload_split = split
                first = self.schedule[split][0]
                self.payload_batch = (first, len(ordered) - first)
                self.claimed = wp.empty(m.articulation_count, dtype=int, device=m.device)
                self.conflict = wp.empty(1, dtype=int, device=m.device)

            offsets = [0]
            candidates = []
            for i in ordered:
                if len(resources[i]) > 2:
                    candidates.extend(resources[i][1:])
                offsets.append(len(candidates))
            self.offsets = wp.array(offsets, dtype=int, device=m.device)
            self.candidates = wp.array(candidates, dtype=int, device=m.device)
        self.loop_count = 0
        if loops:
            # Pack only the body and DOF ranges used by each closure. Interleaved
            # body IDs or many closures on a long chain can make packing costly.
            # In that case reuse one global workspace and walk each tree serially.
            jobs = []
            items = []
            bodies = dofs = 0
            if solver.local_d6 == "islands":
                starts = m.articulation_start.numpy()
                child = m.joint_child.numpy()
                for art, members in loops.items():
                    links = child[starts[art] : plan.articulation_joint_end[art]]
                    first = int(links.min())
                    span = int(links.max()) - first + 1
                    for i in members:
                        jobs.append((art, len(items), bodies - first, dofs - int(plan.articulation_dof_start[art])))
                        items.append(i)
                        bodies += span
                        dofs += int(plan.articulation_dof_count[art])
            if not jobs or 6 * bodies + dofs > 6 * m.body_count + m.joint_dof_count:
                bodies, dofs = m.body_count, m.joint_dof_count
                jobs, items = [], []
                for art, members in loops.items():
                    jobs.append((art, len(items), 0, 0))
                    items.extend(members)
            self.loop_count = len(jobs)
            jobs.append((0, len(items), 0, 0))
            self.scratch = wp.empty((6, bodies, 6), dtype=float, device=m.device)
            self.projected = wp.empty((6, dofs), dtype=float, device=m.device)
            self.responses = wp.empty((len(items), 6, 2), dtype=wp.spatial_vector, device=m.device)
            self.loop_jobs = wp.array(jobs, dtype=wp.vec4i, device=m.device)
            self.loop_items = wp.array(items, dtype=int, device=m.device)
        self.joints = wp.array(indices[ordered], dtype=int, device=m.device)
        self.ends = wp.array(indices[ordered] + 1, dtype=int, device=m.device)
        self.blocks = wp.empty(len(indices), dtype=_Block, device=m.device)
        self.accumulated = wp.zeros(len(indices), dtype=wp.spatial_vector, device=m.device)

        self.reactions = wp.empty(len(indices), dtype=_AxisImpulses, device=m.device)
        self.motor = wp.empty(len(indices), dtype=wp.spatial_vector, device=m.device)
        # The first rebind may be captured. Eager solves before replay still
        # need a valid schedule for the authored endpoints.
        self.runs = IslandRuns(len(indices), m.body_count, m.device)
        self._build_runs()
        self._build_split(solver)

    def batch_trees(self, keys: dict[int, int], device: wp.Device, kinds: dict[int, int]) -> None:
        """Propagate independent trees with compatible kernels together within a color."""

        def pack(by_size):
            trees = {}
            for size, arts in by_size.items():
                trees.setdefault(keys[size], []).extend(arts)
            if kinds and len(trees) > 1:
                return mixed_tree_batch(trees, kinds, device)
            return {k: wp.array(v, dtype=int, device=device) for k, v in trees.items()}

        if kinds and self.use_runs:
            # Independent colors can share a tree walk. Stop before the
            # payload tail, which has its own conditional schedule.
            stop = self.payload_split if self.payload_batch is not None else len(self.schedule)
            for i in range(stop - 1):
                current = self.schedule[i][2]
                following = self.schedule[i + 1][2]
                if (
                    current
                    and following
                    and all(set(arts).isdisjoint(following.get(size, ())) for size, arts in current.items())
                ):
                    for size, arts in current.items():
                        following.setdefault(size, []).extend(arts)
                    current.clear()

        if self.payload_batch is not None:
            combined = {}
            for _, _, by_size, _ in self.schedule[self.payload_split :]:
                for size, arts in by_size.items():
                    combined.setdefault(size, set()).update(arts)
            self.payload_batch = (*self.payload_batch, pack({k: sorted(v) for k, v in combined.items()}), 1)
        self.schedule = [(start, count, pack(trees), colors) for start, count, trees, colors in self.schedule]

    def rebind(self, s, state, endpoints=None):
        """Edit endpoints or, without targets, detach joints incident to inactive bodies."""
        m = s.model
        if endpoints is not None:
            # Retargeting can move a dependency to a different lane.
            self.fused = None
            self.use_runs = True
        wp.launch(
            _rebind,
            dim=len(self.joints),
            inputs=[
                self.joints,
                self.offsets,
                self.candidates,
                endpoints,
                s._body_to_articulation,
                self.free,
                s._articulation_model_world,
                s._slot_bodies,
                m.joint_q_start,
                m.joint_qd_start,
                self.parents,
                self.children,
                state.joint_q,
                state.joint_qd,
                self.attached,
                self.accumulated,
            ],
            device=m.device,
        )
        self._build_split(s)
        if endpoints is None:
            return None
        self._build_runs()
        return self.attached

    def _build_split(self, s):
        """Count the links each split batch reaches per tree from the current attached endpoints."""
        if self.split is None:
            return
        device = s.model.device
        owners = s._body_to_articulation
        for start, count in self.split_batches:
            wp.launch(
                _count_split_links,
                dim=count,
                inputs=[start, self.joints, self.parents, self.children, owners, self.attached],
                outputs=[self.split_seen, self.split_links],
                device=device,
            )
            wp.launch(
                _write_split,
                dim=count,
                inputs=[start, self.joints, self.parents, self.children, owners, self.split_links],
                outputs=[self.split],
                device=device,
            )
            wp.launch(
                _clear_split,
                dim=count,
                inputs=[start, self.joints, self.parents, self.children, owners],
                outputs=[self.split_seen, self.split_links],
                device=device,
            )

    def _build_runs(self):
        # Closures use fixed lanes and singletons already have unique roots.
        self.runs.build(
            self.joints,
            self.parents,
            self.children,
            ((start, count) for start, count, _, colors in self.schedule if colors == 1 and count > 1),
        )

    def reset(self, model, world_mask):
        if world_mask is None:
            self.accumulated.zero_()
        else:
            wp.launch(
                _reset_locked,
                dim=len(self.joints),
                inputs=[self.joints, self.children, model.body_world, world_mask, self.accumulated],
                device=model.device,
            )

    @staticmethod
    def validate_control(control):
        """Validate the arrays used by every free axis before launching any kernels."""
        if control is not None:
            for field in ("joint_target_q", "joint_target_qd", "joint_f"):
                if getattr(control, field) is None:
                    raise ValueError(f"Steel local joints require control.{field}. Use model.control() or pass None.")

    def prepare(self, s, state, control, dt, reuse_rows):
        m = s.model
        self.dt = dt
        wp.launch(
            _prepare,
            dim=len(self.joints),
            block_dim=32,
            inputs=[
                self.joints,
                self.parents,
                self.children,
                m.joint_enabled,
                self.attached,
                m.joint_X_p,
                m.joint_X_c,
                state.body_q,
                m.body_com,
                s._body_to_articulation,
                s._free_root_anchor,
                m.joint_axis,
                m.joint_dof_dim,
                m.joint_qd_start,
                s._propagation_body_response,
                s._baumgarte / dt,
                dt,
                m.joint_target_q_start,
                control.joint_target_q,
                control.joint_target_qd,
                m.joint_target_ke,
                m.joint_target_kd,
                control.joint_f,
                s._passive_joint_damping,
                s._passive_spring_stiffness,
                s._passive_spring_rest_q,
                m.joint_q_start,
                state.joint_q,
                m.joint_velocity_limit if s._enable_joint_velocity_limits else None,
                s._velocity_limit_activation_fraction,
                m.joint_armature,
                state.body_qd,
                s.local_d6_warmstart_decay,
                # Shared rows snapshot dt only after the last substep.
                None if reuse_rows else s._ws_history_dt,
                self.split,
                s._propagation_body_qd,
                s._propagation_body_impulses,
            ],
            outputs=[self.reactions, self.motor, self.blocks, self.accumulated],
            device=m.device,
        )

        if self.loop_count:
            wp.launch(
                _refine,
                dim=(self.loop_count, 6),
                block_dim=32,
                inputs=[
                    self.loop_jobs,
                    self.loop_items,
                    s._propagation_starts,
                    self.parents,
                    self.children,
                    m.joint_qd_start,
                    m.joint_dof_dim,
                    s._propagation_joint_S_flat,
                    s._propagation_body_com_rel,
                    s._propagation_tree_U,
                    s._propagation_tree_D_inv,
                    self.scratch,
                    self.projected,
                    self.blocks,
                    self.loop_runs,
                ],
                outputs=[self.responses, self.cross],
                device=m.device,
            )
            wp.launch(
                _factor_loops,
                dim=len(self.loop_items),
                inputs=[self.loop_items, self.responses, self.blocks],
                device=m.device,
            )

    def mark_endpoints(self, s):
        m = s.model
        wp.launch(
            _mark_endpoints,
            dim=len(self.joints),
            inputs=[
                self.joints,
                m.joint_enabled,
                self.attached,
                self.parents,
                self.children,
                s._body_to_articulation,
                s._art_to_world,
                s._propagation_body_seen,
                s._propagation_body_count,
                s._propagation_body_list,
                s._propagation_body_local_slot,
            ],
            device=m.device,
        )

    def add_wrenches(self, s, state, inv_dt, wrenches):
        """Account for standalone loads separately from inbound tree joints."""
        wp.launch(
            _add_wrenches,
            dim=len(self.joints),
            inputs=[
                self.blocks,
                self.accumulated,
                self.motor,
                self.reactions,
                s._body_to_articulation,
                s._free_root_anchor,
                s._articulation_origin,
                state.body_q,
                s.model.body_com,
                inv_dt,
            ],
            outputs=[wrenches],
            device=s.model.device,
        )

    def publish(self, m, state):
        # Each unowned D6 is a one-joint range. Recover its state from the final
        # endpoint poses, without projecting the owning trees a second time.
        wp.launch(
            eval_articulation_ik,
            dim=(len(self.joints), 1),
            inputs=[
                self.joints,
                self.ends,
                len(self.joints),
                None,
                None,
                state.body_q,
                state.body_qd,
                m.body_com,
                m.joint_type,
                self.parents,
                self.children,
                m.joint_X_p,
                m.joint_X_c,
                m.joint_axis,
                m.joint_dof_dim,
                m.joint_q_start,
                m.joint_qd_start,
                m.joint_limit_lower,
                m.joint_limit_upper,
                m.body_flags,
                BodyFlags.ALL,
            ],
            outputs=[state.joint_q, state.joint_qd],
            device=m.device,
        )

        wp.launch(
            _publish_turns,
            dim=len(self.joints),
            inputs=[self.joints, m.joint_dof_dim, m.joint_q_start, self.blocks],
            outputs=[state.joint_q],
            device=m.device,
        )

    def launch_sweeps(self, solver, launch):
        """Choose one schedule for the entire sweep loop during CUDA graph replay."""
        m = solver.model
        if self.payload_batch is None or not can_capture_condition(m.device):
            launch()
            return
        start, count, _, _ = self.payload_batch
        self.claimed.zero_()
        self.conflict.zero_()
        wp.launch(
            mark_endpoint_conflicts,
            dim=count,
            inputs=[
                start,
                self.joints,
                self.parents,
                self.children,
                solver._body_to_articulation,
                m.joint_enabled,
                self.attached,
            ],
            outputs=[self.claimed, self.conflict],
            device=m.device,
        )
        wp.capture_if(self.conflict, on_true=launch, on_false=lambda: launch(merge_payloads=True))

    def solve(self, s, biased, flush, *, reverse, merge_payloads=False):
        m = s.model
        schedule = self.fused or self.schedule
        if merge_payloads:
            schedule = [*schedule[: self.payload_split], self.payload_batch]
        backward = reverse and self.mirror
        for index, (offset, count, trees, colors) in enumerate(reversed(schedule) if backward else schedule):
            closures = colors > 1 and self.cross is not None
            runs = self.runs if self.use_runs and not closures else None
            stride = 1 if runs is not None else count
            start, stop = offset, offset + count * colors
            if backward and colors > 1:
                start, stop, stride = stop - count, start - 1, -count
            wp.launch(
                self.closure_kernel if closures else self.solve_kernel,
                dim=count,
                block_dim=32,
                inputs=[
                    start,
                    stop,
                    stride,
                    runs.keys if runs is not None else None,
                    runs.order if runs is not None else None,
                    self.blocks,
                    m.joint_limit_lower,
                    m.joint_limit_upper,
                    m.joint_effort_limit,
                    self.motor,
                    self.reactions,
                    m.joint_friction,
                    s._enable_joint_friction,
                    s._joint_limit_activation_gap,
                    s._enable_joint_limits,
                    self.dt,
                    s._baumgarte,
                    biased,
                    s._propagation_body_qd,
                    s._propagation_body_impulses,
                    self.accumulated,
                    self.loop_runs,
                    self.cross,
                    self.changes,
                ],
                device=m.device,
            )
            flush_free = flush and index + 1 == len(schedule)
            if trees or flush_free:
                s._propagation_propagate_impulses(tree_groups=trees, flush_free=flush_free)
