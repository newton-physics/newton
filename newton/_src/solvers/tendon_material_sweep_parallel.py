# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Ordered material sweeps for a contiguous chain that fits in a CUDA warp."""

from typing import Any

import warp as wp

from .tendon_kernels import (
    _MIN_POSITIVE_COMPLIANCE,
    _material_sweep_contact_error,
    _rigidity_pair_change,
    tendon_damping_bounds,
    tendon_damping_tension,
)


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, value, source);
#else
    return value;
#endif
""")
def _lane_value(value: float, source: int) -> float: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    return __all_sync(0xffffffffu, value);
#else
    return value;
#endif
""")
def _all_lanes(value: bool) -> bool: ...


@wp.func
def _lane_pair_change(
    lane: int,
    first: int,
    last: int,
    x: float,
    geom: float,
    history: float,
    bounds: wp.vec2,
    slope: float,
    floor: float,
    ea: float,
    eta_dt: float,
    previous: float,
    ratio: float,
    tol: float,
):
    xr = _lane_value(x, last)
    geom_r = _lane_value(geom, last)
    history_r = _lane_value(history, last)
    bounds_r = wp.vec2(_lane_value(bounds[0], last), _lane_value(bounds[1], last))
    slope_r = _lane_value(slope, last)
    floor_r = _lane_value(floor, last)
    change = float(0.0)
    if lane == first:
        change = _rigidity_pair_change(
            wp.vec2(geom, geom_r),
            wp.vec2(x, xr),
            previous,
            ea,
            wp.vec2(floor, floor_r),
            ratio,
            wp.vec2(history, history_r),
            bounds,
            bounds_r,
            wp.vec2(slope, slope_r),
            eta_dt,
            tol,
        )
    return _lane_value(change, first)


@wp.kernel(enable_backward=False)
def sweep_parallel(
    mesh: Any,
    ids: wp.array[int],
    count: wp.array[int],
    dt: float,
    floor_c: float,
    max_sweeps: int,
    rtol: float,
    atol: float,
):
    """Assign a segment to each lane; unsupported topologies use the ordinary sweep."""
    warp_id = wp.tid() // 32
    lane = wp.tid() % 32
    t = ids[warp_id] if ids else warp_id
    a = mesh.start[t]
    first = a - t
    n = mesh.end[t] - a - 1
    if lane == 0:
        mesh.ok[t] = 0
    if n < 5 or n > 32:
        return
    c = first + wp.min(lane, n - 1)
    e = a + lane + 1
    valid = mesh.active[c] != 0
    k = float(1.0)
    if lane < n - 1:
        valid = valid and mesh.left[e] == c and mesh.right[e] == c + 1
        k = mesh.ratio[e]
    if not _all_lanes(valid):
        return
    ea = 1.0 / mesh.law.compliance[t]
    inv_dt = 1.0 / dt
    eta_dt = mesh.law.damping[t] * inv_dt
    floor = wp.max(floor_c, _MIN_POSITIVE_COMPLIANCE) if mesh.body_segment[c] else _MIN_POSITIVE_COMPLIANCE
    x = mesh.stretch[c]
    geom = mesh.length[c]
    history = mesh.previous_strain[c]
    bounds = tendon_damping_bounds(mesh.damping_force[c], mesh.damping[c], mesh.others[c])
    slope = mesh.damping[c] * inv_dt
    neighbor = wp.min(lane + 1, n - 1)
    geom_r = _lane_value(geom, neighbor)
    history_r = _lane_value(history, neighbor)
    bounds_r = wp.vec2(_lane_value(bounds[0], neighbor), _lane_value(bounds[1], neighbor))
    slope_r = _lane_value(slope, neighbor)
    floor_r = _lane_value(floor, neighbor)
    tol = wp.max(1.1920929e-7, wp.min(1.0e-4, rtol * 0.125))
    slip = float(0.0)
    iterations = int(0)
    for sweep in range(max_sweeps):
        iterations += 1
        # A forward pass is triangular: guide i depends only on the correction from i-1.
        # Propagate changed corrections until every lane has the serial pass's inputs.
        forward = sweep % 2 == 0
        prior = wp.max(lane - 1, 0) if forward else wp.min(lane + 1, 31)
        has_prior = lane > 0 if forward else lane + 1 < n - 1
        xr0 = _lane_value(x, neighbor)
        received = float(0.0)
        next_in = float(0.0)
        change = float(0.0)
        for wave in range(n - 1):
            if lane < n - 1 and (wave == 0 or next_in != received):
                received = next_in
                xl = x + received if forward else x
                xr = xr0 if forward else xr0 - received
                change = _rigidity_pair_change(
                    wp.vec2(geom, geom_r),
                    wp.vec2(xl, xr),
                    slip,
                    ea,
                    wp.vec2(floor, floor_r),
                    k,
                    wp.vec2(history, history_r),
                    bounds,
                    bounds_r,
                    wp.vec2(slope, slope_r),
                    eta_dt,
                    tol,
                )
            next_in = _lane_value(change, prior)
            if not has_prior:
                next_in = 0.0
            if _all_lanes(lane >= n - 1 or received == next_in):
                break
        incoming = _lane_value(change, wp.max(lane - 1, 0))
        if lane == 0:
            incoming = 0.0
        if forward:
            x = (x + incoming) - change
        else:
            x = (x - change) + incoming
        slip += change
        # Transfer across a run of sliding guides in the same order as the serial coarse sweep.
        start = int(-1)
        group_slip = float(0.0)
        group_ratio = float(1.0)
        for j in range(n):
            net = _lane_value(slip, j)
            if start >= 0 and (net == 0.0 or wp.sign(net) != wp.sign(group_slip)):
                if j - start >= 2 and group_ratio < 1.0e20:
                    xa = _lane_value(x, start)
                    xb = _lane_value(x, j)
                    if xa > 0.0 or xb > 0.0:
                        delta = _lane_pair_change(
                            lane,
                            start,
                            j,
                            x,
                            geom,
                            history,
                            bounds,
                            slope,
                            floor,
                            ea,
                            eta_dt,
                            group_slip,
                            group_ratio,
                            tol,
                        )
                        delta = wp.max(delta, -group_slip) if group_slip > 0.0 else wp.min(delta, -group_slip)
                        if lane == start:
                            x -= delta
                        elif lane == j:
                            x += delta
                        if start <= lane and lane < j:
                            slip += delta
                start = -1
            if net != 0.0:
                if start < 0:
                    start = j
                    group_slip = net
                    group_ratio = 1.0
                elif wp.abs(net) < wp.abs(group_slip):
                    group_slip = net
                group_ratio = wp.min(group_ratio * _lane_value(k, j), 1.0e20)
        if rtol > 0.0:
            rest = geom - x
            compliance = wp.max(wp.max(rest, 1.0e-6) / ea, floor)
            tension = wp.max(0.0, x / compliance + tendon_damping_tension(x, history, bounds, slope, rest, eta_dt))
            tension_r = _lane_value(tension, neighbor)
            xr = _lane_value(x, neighbor)
            error = _material_sweep_contact_error(tension, tension_r, k, slip, x < geom - 1.0e-6, xr < geom_r - 1.0e-6)
            if _all_lanes(lane >= n - 1 or error <= atol + rtol * wp.max(tension, tension_r)):
                break
    budget = geom - x
    deficit = 1.0e-6 - budget
    if not _all_lanes(wp.isfinite(x) and deficit <= 1.0e-6 * wp.max(wp.max(wp.abs(geom), wp.abs(x)), 1.0e-6)):
        return
    if lane < n:
        rest = wp.max(budget, 1.0e-6)
        mesh.stretch[c] = x
        mesh.rest[c] = rest
        mesh.damping_force[c] = tendon_damping_tension(wp.min(x, geom - 1.0e-6), history, bounds, slope, rest, eta_dt)
        if lane < n - 1:
            mesh.transfer[e] = slip
    if lane == 0:
        mesh.ok[t] = 1
        count[t] = iterations
