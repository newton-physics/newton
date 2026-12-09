# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared utilities for massless tendon examples."""

import numpy as np
import warp as wp

import newton


def _tendon_geometry(solver, model, state):
    """Read route geometry from the trajectory, using the authored route for uninitialized tendons."""
    initialized = state._tendon_initialized.numpy()
    counts = np.diff(model.tendon_start.numpy())

    def history(name, rows):
        if initialized.all():
            return getattr(state, name).numpy()
        initial = solver._tendon_initial_state[name].numpy()
        if not initialized.any():
            return initial
        value = getattr(state, name).numpy()
        ready = np.repeat(initialized, rows)
        return np.where(ready if value.ndim == 1 else ready[:, None], value, initial)

    guide_active = history("tendon_guide_active", counts)
    wrap = history("tendon_guide_wrap_angle", counts)
    local_l = history("tendon_segment_attachment_l_local", counts - 1)
    local_r = history("tendon_segment_attachment_r_local", counts - 1)
    seg_guide_l = solver.tendon_segment_guide_l.numpy()
    seg_guide_r = seg_guide_l + 1
    # A bypass skips one isolated dynamic guide and leaves its outgoing segment unused.
    seg_guide_r += ~guide_active[seg_guide_r]
    guide_body = model.tendon_guide_body.numpy()
    body_q = state.body_q.numpy() if state.body_q is not None else None

    att_l_world = np.zeros_like(local_l)
    att_r_world = np.zeros_like(local_r)
    for seg, (guide_l, guide_r) in enumerate(zip(seg_guide_l, seg_guide_r, strict=True)):
        if not guide_active[guide_l]:
            continue
        body_l, body_r = guide_body[guide_l], guide_body[guide_r]
        att_l_world[seg] = _transform_point_np(body_q[body_l], local_l[seg]) if body_l >= 0 else local_l[seg]
        att_r_world[seg] = _transform_point_np(body_q[body_r], local_r[seg]) if body_r >= 0 else local_r[seg]

    return att_l_world, att_r_world, seg_guide_l, seg_guide_r, guide_active, wrap


def get_tendon_attachment_worlds(solver, model, state):
    """Return the state's world-space tendon segment attachment points."""
    return _tendon_geometry(solver, model, state)[:2]


def get_tendon_cable_lines(solver, model, state):
    """Build line-segment arrays for tendon visualization including arc wraps."""
    att_l, att_r, seg_guide_l, seg_guide_r, guide_active, wrap_angles = _tendon_geometry(solver, model, state)

    starts_list = []
    ends_list = []
    orientations = model.tendon_guide_orientation.numpy()
    seg_active = guide_active[seg_guide_l]
    for i in range(model.tendon_segment_count):
        if seg_active[i] == 0:
            continue
        starts_list.append(att_l[i])
        ends_list.append(att_r[i])

    tendon_start = model.tendon_start.numpy()
    guide_type = model.tendon_guide_type.numpy()
    guide_body = model.tendon_guide_body.numpy()
    guide_offset = model.tendon_guide_offset.numpy()
    guide_axis = model.tendon_guide_axis.numpy()
    body_q = state.body_q.numpy() if state.body_q is not None else None

    seg = 0
    for t in range(model.tendon_count):
        start = tendon_start[t]
        end = tendon_start[t + 1]
        num_guides = end - start
        for i in range(start + 1, end - 1):
            if guide_type[i] == int(newton.TendonGuideType.ROLLER):
                if guide_active[i] == 0:
                    continue
                b = guide_body[i]
                pose = body_q[b] if b >= 0 else np.asarray(wp.transform_identity())
                p = pose[:3]
                q = pose[3:]
                off = guide_offset[i]
                ax = guide_axis[i]
                t2 = 2.0 * np.cross(q[:3], off)
                center = off + q[3] * t2 + np.cross(q[:3], t2) + p
                t2n = 2.0 * np.cross(q[:3], ax)
                normal = ax + q[3] * t2n + np.cross(q[:3], t2n)

                pt_dep = None
                pt_arr = None
                for s in range(num_guides - 1):
                    seg_idx = seg + s
                    if seg_active[seg_idx] == 0:
                        continue
                    if seg_guide_r[seg_idx] == i:
                        pt_dep = att_r[seg_idx]
                    if seg_guide_l[seg_idx] == i:
                        pt_arr = att_l[seg_idx]
                if pt_dep is None or pt_arr is None:
                    continue

                r_dep = pt_dep - center
                total_angle = wrap_angles[i] * orientations[i]
                # Full turns overlap on a planar roller; draw only one plus the remainder.
                if abs(total_angle) > 2.0 * np.pi:
                    total_angle = np.copysign(2.0 * np.pi + abs(total_angle) % (2.0 * np.pi), total_angle)
                if np.isnan(total_angle):
                    continue

                n_arc = max(8, int(abs(total_angle) / 0.2))
                for j in range(n_arc):
                    frac0 = j / n_arc
                    frac1 = (j + 1) / n_arc
                    angle0 = frac0 * total_angle
                    angle1 = frac1 * total_angle
                    c0, s0 = np.cos(angle0), np.sin(angle0)
                    p0 = center + r_dep * c0 + np.cross(normal, r_dep) * s0
                    c1, s1 = np.cos(angle1), np.sin(angle1)
                    p1 = center + r_dep * c1 + np.cross(normal, r_dep) * s1
                    starts_list.append(p0)
                    ends_list.append(p1)

        seg += num_guides - 1

    starts = wp.array(np.array(starts_list, dtype=np.float32), dtype=wp.vec3, device=model.device)
    ends = wp.array(np.array(ends_list, dtype=np.float32), dtype=wp.vec3, device=model.device)
    return starts, ends


def _transform_point_np(pose, point):
    p = pose[:3]
    q = pose[3:]
    t = 2.0 * np.cross(q[:3], point)
    return p + point + q[3] * t + np.cross(q[:3], t)


def get_tendon_total_lengths(solver, model, state):
    """Return each tendon's geometric length, including wrapped arcs [m]."""
    if model.tendon_count == 0:
        return np.zeros(0, dtype=np.float32)

    att_l, att_r, seg_guide_l, _, guide_active, wrap_angles = _tendon_geometry(solver, model, state)
    tendon_start = model.tendon_start.numpy()
    guide_type = model.tendon_guide_type.numpy()
    guide_radius = model.tendon_guide_radius.numpy()
    guide_flags = model.tendon_guide_flags.numpy()
    seg_active = guide_active[seg_guide_l]

    lengths = np.zeros(model.tendon_count, dtype=np.float32)
    seg = 0
    for t in range(model.tendon_count):
        start = tendon_start[t]
        end = tendon_start[t + 1]
        num_guides = end - start
        seg_base = seg
        total = 0.0

        for s in range(num_guides - 1):
            if seg_active[seg_base + s] != 0:
                total += np.linalg.norm(att_r[seg_base + s] - att_l[seg_base + s])

        for i in range(start + 1, end - 1):
            if guide_type[i] != int(newton.TendonGuideType.ROLLER):
                continue
            if guide_active[i] == 0:
                continue

            theta = wrap_angles[i]
            if (guide_flags[i] & int(newton.TendonGuideFlags.DYNAMIC)) == 0:
                theta = abs(theta)
            total += theta * guide_radius[i]

        lengths[t] = total
        seg += num_guides - 1

    return lengths


def assert_tendon_total_length(example, rel_tol=0.05, abs_tol=1.0e-3, allow_slack=False):
    """Assert that an example's geometric cable lengths stay near target.

    The check stores peak absolute and relative errors on *example* so a
    failure reports both the current error and the worst error seen so far.
    If allow_slack is true, only over-length errors fail; a loose cable can
    have a taut geometric path shorter than the stored cable length.
    """
    model = example.model
    if model.tendon_count == 0:
        return

    current = get_tendon_total_lengths(example.solver, model, example.state_0)
    expected = example.solver.tendon_total_cable.numpy()
    abs_err = np.abs(current - expected)
    rel_err = abs_err / np.maximum(np.abs(expected), 1.0e-8)

    max_abs = getattr(example, "_tendon_total_length_max_abs_error", None)
    max_rel = getattr(example, "_tendon_total_length_max_rel_error", None)
    if max_abs is None or len(max_abs) != len(abs_err):
        max_abs = np.zeros_like(abs_err)
        max_rel = np.zeros_like(rel_err)

    max_abs = np.maximum(max_abs, abs_err)
    max_rel = np.maximum(max_rel, rel_err)
    example._tendon_total_length_max_abs_error = max_abs
    example._tendon_total_length_max_rel_error = max_rel

    allowed = abs_tol + rel_tol * np.maximum(np.abs(expected), 1.0e-8)
    if allow_slack:
        failed = np.nonzero((current - expected) > allowed)[0]
    else:
        failed = np.nonzero(abs_err > allowed)[0]
    if len(failed) == 0:
        return

    details = []
    for i in failed:
        details.append(
            f"tendon {i}: current={current[i]:.6f}, expected={expected[i]:.6f}, "
            f"abs_err={abs_err[i]:.6f}, rel_err={rel_err[i]:.4%}, "
            f"max_abs={max_abs[i]:.6f}, max_rel={max_rel[i]:.4%}, allowed={allowed[i]:.6f}"
        )
    raise AssertionError("Tendon total cable length error exceeded tolerance: " + "; ".join(details))
