# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Direct material transfer for linear, finite-friction tendon components.

The taut return map preserves total effective extension and satisfies the
capstan cone and net-transfer direction at every internal guide. Its cold solve
uses a piecewise-linear derivative recurrence in tension, with double-precision
intermediates; a valid cached face set reduces subsequent solves to linear work.

Slack has no unique elastic-energy minimizer. Preserve an already feasible
allocation; otherwise choose the feasible allocation with least squared net
material transfer. Redistribution supports nonzero trial extensions and slack
bounds spanning at most 2**68 in magnitude.

Upper extension bounds are feasibility checks, not additional contact forces.
An incompatible bound rejects the component without publishing a clipped result.
The caller owns any whole-tendon retry and invalidates cached faces when route
identities change.
"""

from enum import IntEnum

import warp as wp


class TendonMaterialStatus(IntEnum):
    """Result of a direct tendon material-component solve."""

    COLD = 1
    """Solve successfully using the direct derivative recurrence."""

    WARM = 2
    """Solve successfully using the cached active faces."""

    SLACK_UNCHANGED = 3
    """Preserve a feasible zero-tension material allocation."""

    SLACK_REDISTRIBUTED = 4
    """Redistribute slack with the least squared net material transfer."""

    BAD_INPUT = -1
    """Reject unsupported dimensions or nonfinite/out-of-range inputs."""

    SLACK_INFEASIBLE = -2
    """Reject bounds incompatible with zero tension and conserved material."""

    BOUND_INCOMPATIBLE = -3
    """Reject a taut return map that exceeds an effective-extension bound."""

    NUMERICAL_FAILURE = -4
    """Reject a result that cannot pass the numerical consistency checks."""

    INVALID_ROUTE = -5
    """Reject inconsistent active-span connections."""

    COMPONENT_TOO_LARGE = -6
    """Reject a material component with more than 32 active spans."""

    SWEEPS_REQUIRED = -7
    """Use sweeps for a tendon outside the direct solver's size or compliance range."""


# Kernels can allocate uninitialized arrays from Warp 1.20; older versions pay for a zero-fill.
_scratch = wp.empty if tuple(int(part) for part in wp.config.version.split(".")[:2]) >= (1, 20) else wp.zeros

_EPS = wp.float64(2.220446049250313e-16)
_UNBOUNDED = wp.float64(1.0e30)
_HUGE = wp.float64(1.0e300)
_TINY = wp.float64(1.0e-20)
# Compensated sums support slack inputs spanning at most 2**68 in magnitude.
_SLACK_RANGE = wp.float64(295147905179352825856.0)
# Half the smallest float32 subnormal.
_HALF_SUBNORMAL = wp.float64(7.006492321624085e-46)


@wp.func_native("return ::fma(a, b, c);")
def _fma(a: wp.float64, b: wp.float64, c: wp.float64) -> wp.float64: ...


@wp.func
def _two_sum(total: wp.float64, error: wp.float64, value: wp.float64):
    result = total + value
    if wp.abs(total) >= wp.abs(value):
        return result, error + ((total - result) + value)
    return result, error + ((value - result) + total)


@wp.func
def _redistribute_slack(
    initial: wp.array[float],
    upper: wp.array[float],
    output: wp.array[float],
    transfer: wp.array[wp.float64],
    status: wp.array[int],
    faces: wp.array[int],
    cache_valid: wp.array[int],
    n: int,
    tendon: int,
    offset: int,
    edge_offset: int,
    total: wp.float64,
):
    result = _scratch(shape=32, dtype=wp.float64)
    fit = _scratch(shape=32, dtype=wp.float64)
    fit_error = _scratch(shape=32, dtype=wp.float64)
    block_sum = _scratch(shape=32, dtype=wp.float64)
    block_error = _scratch(shape=32, dtype=wp.float64)
    block_count = _scratch(shape=32, dtype=int)
    block_end = _scratch(shape=32, dtype=int)

    _redistribute_slack_sized(
        initial,
        upper,
        output,
        transfer,
        status,
        faces,
        cache_valid,
        n,
        tendon,
        offset,
        edge_offset,
        total,
        0,
        result,
        fit,
        fit_error,
        block_sum,
        block_error,
        block_count,
        block_end,
    )


@wp.func
def _redistribute_slack_sized(
    initial: wp.array[float],
    upper: wp.array[float],
    output: wp.array[float],
    transfer: wp.array[wp.float64],
    status: wp.array[int],
    faces: wp.array[int],
    cache_valid: wp.array[int],
    n: int,
    tendon: int,
    offset: int,
    edge_offset: int,
    total: wp.float64,
    base: int,
    result: wp.array[wp.float64],
    fit: wp.array[wp.float64],
    fit_error: wp.array[wp.float64],
    block_sum: wp.array[wp.float64],
    block_error: wp.array[wp.float64],
    block_count: wp.array[int],
    block_end: wp.array[int],
):
    zero = wp.float64(0.0)
    unchanged = bool(True)
    required = wp.float64(0.0)
    required_error = wp.float64(0.0)
    minimum_input = wp.float64(_HUGE)
    maximum_input = wp.float64(0.0)
    for i in range(n):
        x = wp.float64(initial[offset + i])
        v = wp.min(wp.float64(upper[offset + i]), zero)
        if x != zero:
            minimum_input = wp.min(minimum_input, wp.abs(x))
        maximum_input = wp.max(maximum_input, wp.abs(x))
        required, required_error = _two_sum(required, required_error, x)
        if v != zero:
            minimum_input = wp.min(minimum_input, wp.abs(v))
        maximum_input = wp.max(maximum_input, wp.abs(v))
        required, required_error = _two_sum(required, required_error, -v)
        if x > v:
            unchanged = False
    if unchanged:
        for i in range(n):
            result[base + i] = wp.float64(initial[offset + i])
    else:
        # Two-component arithmetic is not an arbitrary-precision accumulator.
        if maximum_input > _SLACK_RANGE * minimum_input:
            status[tendon] = -4
            return
        # Sum x0-V directly: subtracting two large totals can hide a real bound deficit.
        capacity = -required
        capacity_error = -required_error
        if capacity + capacity_error < zero:
            status[tendon] = -2
            return
        blocks = int(0)
        prefix = wp.float64(0.0)
        prefix_error = wp.float64(0.0)
        # PAVA fits -prefix(x0-V) to nondecreasing values in [0, capacity].
        # This minimizes squared net guide transfer, not a physical slack energy.
        for i in range(n - 1):
            prefix, prefix_error = _two_sum(prefix, prefix_error, wp.float64(initial[offset + i]))
            prefix, prefix_error = _two_sum(prefix, prefix_error, -wp.min(wp.float64(upper[offset + i]), zero))
            # Retain the low part: large opposite prefixes may cancel only after pooling.
            block_sum[base + blocks] = -prefix
            block_error[base + blocks] = -prefix_error
            block_count[base + blocks] = 1
            block_end[base + blocks] = i + 1
            blocks += 1
            while blocks > 1:
                left = blocks - 2
                right = blocks - 1
                left_count = wp.float64(block_count[base + left])
                right_count = wp.float64(block_count[base + right])
                left_sum = block_sum[base + left]
                right_sum = block_sum[base + right]
                left_mean = left_sum / left_count
                right_mean = right_sum / right_count
                left_error = (_fma(-left_mean, left_count, left_sum) + block_error[base + left]) / left_count
                right_error = (_fma(-right_mean, right_count, right_sum) + block_error[base + right]) / right_count
                if (left_mean - right_mean) + (left_error - right_error) <= zero:
                    break
                merged = left_sum + right_sum
                correction = (right_sum - merged) + left_sum
                if wp.abs(left_sum) >= wp.abs(right_sum):
                    correction = (left_sum - merged) + right_sum
                block_error[base + left] = block_error[base + left] + (block_error[base + right] + correction)
                block_sum[base + left] = merged
                block_count[base + left] = block_count[base + left] + block_count[base + right]
                block_end[base + left] = block_end[base + right]
                blocks -= 1
        first = int(0)
        for b in range(blocks):
            count = wp.float64(block_count[base + b])
            mean = block_sum[base + b] / count
            mean_error = (_fma(-mean, count, block_sum[base + b]) + block_error[base + b]) / count
            value = wp.float64(mean)
            value_error = wp.float64(mean_error)
            if mean + mean_error < zero:
                value = zero
                value_error = zero
            elif (mean - capacity) + (mean_error - capacity_error) > zero:
                value = capacity
                value_error = capacity_error
            end = block_end[base + b]
            for i in range(first, end):
                fit[base + i] = value
                fit_error[base + i] = value_error
            first = end
        fit[base + n - 1] = capacity
        fit_error[base + n - 1] = capacity_error
        previous = wp.float64(0.0)
        previous_error = wp.float64(0.0)
        result_total = wp.float64(0.0)
        rounded_total = wp.float64(0.0)
        cast_budget = wp.float64(0.0)
        for i in range(n):
            v = wp.min(wp.float64(upper[offset + i]), zero)
            fitted = fit[base + i]
            fitted_error = fit_error[base + i]
            # Monotone gaps enforce x<=V exactly, without cancellation in x0+B*z.
            delta = fitted - previous
            delta_error = (-previous - delta) + fitted
            if wp.abs(fitted) >= wp.abs(previous):
                delta_error = (fitted - delta) - previous
            gap = delta + (delta_error + fitted_error - previous_error)
            if gap < zero:
                status[tendon] = -4
                return
            projected = v - gap
            result[base + i] = projected
            previous = fitted
            previous_error = fitted_error
            rounded = wp.float32(projected)
            if not wp.isfinite(rounded) or wp.float64(rounded) > v:
                status[tendon] = -4
                return
            result_total += projected
            rounded_total += wp.float64(rounded)
            cast_budget += wp.abs(wp.float64(rounded) - projected)
        # All outputs are nonpositive: conservation is relative to actual slack,
        # not to the possibly much larger cancelling positive/negative trial values.
        roundoff = wp.float64(128.0) * wp.float64(n) * _EPS * wp.max(wp.abs(total), wp.abs(result_total))
        if wp.abs(result_total - total) > roundoff or wp.abs(rounded_total - total) > roundoff + cast_budget:
            status[tendon] = -4
            return
    flow = wp.float64(0.0)
    flow_error = wp.float64(0.0)
    for i in range(n):
        projected = result[base + i]
        if not unchanged:
            flow, flow_error = _two_sum(flow, flow_error, wp.float64(initial[offset + i]))
            flow, flow_error = _two_sum(flow, flow_error, -projected)
        # Both component boundaries have exactly zero material flux.
        if i < n - 1:
            transfer[offset + i] = flow + flow_error
        else:
            transfer[offset + i] = zero
        output[offset + i] = wp.float32(projected)
    for i in range(n - 1):
        faces[edge_offset + i] = 0
    cache_valid[tendon] = 0
    if unchanged:
        status[tendon] = 3
    else:
        status[tendon] = 4


@wp.func
def _cached_face_tension(
    initial: wp.array[float],
    compliance: wp.array[float],
    cap_ratio: wp.array[float],
    faces: wp.array[int],
    tension: wp.array[wp.float64],
    n: int,
    offset: int,
    edge_offset: int,
) -> bool:
    """Write the tensions implied by the cached faces; return whether they exist."""
    zero = wp.float64(0.0)
    first = int(0)
    while first < n:
        last = int(first)
        while last < n - 1:
            if faces[edge_offset + last] == 0:
                break
            last += 1
        weighted_compliance = wp.float64(0.0)
        block_extension = wp.float64(0.0)
        weight = wp.float64(1.0)
        for i in range(first, last + 1):
            if i > first:
                face = faces[edge_offset + i - 1]
                if face != -1 and face != 1:
                    return False
                k = wp.float64(cap_ratio[edge_offset + i - 1])
                if face > 0:
                    weight = weight / k
                else:
                    weight = weight * k
            tension[i] = weight
            weighted_compliance += wp.float64(compliance[offset + i]) * weight
            block_extension += wp.float64(initial[offset + i])
        if not (weighted_compliance > zero) or not (block_extension > zero):
            return False
        base = block_extension / weighted_compliance
        for i in range(first, last + 1):
            tension[i] = tension[i] * base
        first = last + 1
    return True


@wp.func
def _recurrence_tension(
    initial: wp.array[float],
    compliance: wp.array[float],
    cap_ratio: wp.array[float],
    tension: wp.array[wp.float64],
    n: int,
    offset: int,
    edge_offset: int,
):
    """Write the cold-solve tensions; return whether they exist and the largest piece count."""
    # Two lists of at most 63 pieces each; every span swaps the list it reads with the one it writes.
    capacity = 63
    low = _scratch(shape=126, dtype=wp.float64)
    high = _scratch(shape=126, dtype=wp.float64)
    aa = _scratch(shape=126, dtype=wp.float64)
    bb = _scratch(shape=126, dtype=wp.float64)
    minima = _scratch(shape=32, dtype=wp.float64)

    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    current = int(0)
    count = int(1)
    maximum_count = int(1)
    low[0] = zero
    high[0] = _UNBOUNDED
    aa[0] = wp.float64(compliance[offset])
    bb[0] = wp.float64(initial[offset])
    if bb[0] > zero:
        minima[0] = bb[0] / aa[0]
    else:
        minima[0] = zero

    for i in range(1, n):
        following = capacity - current
        m = minima[i - 1]
        k = wp.float64(cap_ratio[edge_offset + i - 1])
        c = wp.float64(compliance[offset + i])
        x = wp.float64(initial[offset + i])
        used = int(0)
        if m > zero:
            for j in range(count):
                lo = low[current + j]
                hi = high[current + j]
                a_j = aa[current + j]
                b_j = bb[current + j]
                if lo < m:
                    if used >= capacity:
                        return False, maximum_count
                    low[following + used] = lo / k
                    high[following + used] = wp.min(hi, m) / k
                    aa[following + used] = a_j * k + c
                    bb[following + used] = b_j + x
                    used += 1
            if k > one:
                if used >= capacity:
                    return False, maximum_count
                low[following + used] = m / k
                high[following + used] = m * k
                aa[following + used] = c
                bb[following + used] = x
                used += 1
        for j in range(count):
            lo = low[current + j]
            hi = high[current + j]
            a_j = aa[current + j]
            b_j = bb[current + j]
            if hi > m:
                if used >= capacity:
                    return False, maximum_count
                low[following + used] = wp.max(lo, m) * k
                high[following + used] = wp.min(hi * k, _UNBOUNDED)
                aa[following + used] = a_j / k + c
                bb[following + used] = b_j + x
                used += 1
        if used == 0:
            return False, maximum_count
        count = used
        current = following
        maximum_count = wp.max(maximum_count, count)
        root = wp.float64(0.0)
        if bb[current] > zero:
            found = bool(False)
            for j in range(count):
                a_j = aa[current + j]
                b_j = bb[current + j]
                if not (a_j > zero) or not wp.isfinite(a_j) or not wp.isfinite(b_j):
                    return False, maximum_count
                if b_j > zero:
                    candidate = b_j / a_j
                    if candidate >= low[current + j] and candidate <= high[current + j]:
                        root = candidate
                        found = True
                        break
            # A propagated breakpoint and a root computed from the coefficients
            # accumulate roundoff independently. Prefer any exact interval match.
            if not found:
                for j in range(count):
                    lo = low[current + j]
                    hi = high[current + j]
                    if bb[current + j] <= zero or lo > hi:
                        continue
                    candidate = bb[current + j] / aa[current + j]
                    endpoint = wp.float64(hi)
                    shared = bool(False)
                    if candidate < lo:
                        endpoint = lo
                        if j > 0:
                            shared = high[current + j - 1] == lo
                    elif j + 1 < count:
                        shared = low[current + j + 1] == hi
                    roundoff = wp.float64(i + 1) * _EPS * wp.min(candidate, endpoint)
                    if shared and wp.isfinite(candidate) and wp.abs(candidate - endpoint) <= roundoff:
                        root = endpoint
                        found = True
                        break
            if not found:
                return False, maximum_count
        minima[i] = root

    tension[n - 1] = minima[n - 1]
    for step in range(n - 1):
        i = n - 2 - step
        k = wp.float64(cap_ratio[edge_offset + i])
        following_tension = tension[i + 1]
        tension[i] = wp.max(following_tension / k, wp.min(following_tension * k, minima[i]))
    return True, maximum_count


@wp.func
def _publish_if_valid(
    initial: wp.array[float],
    compliance: wp.array[float],
    cap_ratio: wp.array[float],
    upper: wp.array[float],
    output: wp.array[float],
    transfer: wp.array[wp.float64],
    faces: wp.array[int],
    cache_valid: wp.array[int],
    tension: wp.array[wp.float64],
    n: int,
    tendon: int,
    offset: int,
    edge_offset: int,
) -> int:
    """Publish the tensions and return 1, or leave the outputs unchanged and return the rejection code."""
    edge_transfer = _scratch(shape=32, dtype=wp.float64)

    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    force_relative_tolerance = wp.float64(2.0e-6)
    # A fixed absolute tolerance can merge opposite sliding directions near zero.
    # Use the same relative roundoff to validate a face and to cache it for reuse.
    face_relative_roundoff = wp.float64(64.0) * wp.float64(n) * _EPS
    flow = wp.float64(0.0)
    compensation = wp.float64(0.0)
    minimum_compliance = wp.float64(_HUGE)
    peak_tension = wp.float64(0.0)
    left = tension[0]
    for i in range(n):
        c = wp.float64(compliance[offset + i])
        right = wp.float64(left)
        if i < n - 1:
            right = tension[i + 1]
        value = c * left
        if not wp.isfinite(value) or not (left > zero):
            return -4
        # Bound contact needs a defined reaction model; do not validate virtual stress.
        upper_value = wp.float64(upper[offset + i])
        bound_roundoff = wp.float64(8.0) * _EPS * wp.max(wp.abs(value), wp.abs(upper_value))
        if value > upper_value + bound_roundoff:
            return -3
        minimum_compliance = wp.min(minimum_compliance, c)
        peak_tension = wp.max(peak_tension, left)
        residual = _fma(-c, left, wp.float64(initial[offset + i])) - compensation
        next_flow = flow + residual
        compensation = (next_flow - flow) - residual
        flow = next_flow
        if i == n - 1:
            edge_transfer[i] = zero
        else:
            k = wp.float64(cap_ratio[edge_offset + i])
            tension_scale = wp.max(left, right)
            force_tolerance = force_relative_tolerance * tension_scale
            face_roundoff = face_relative_roundoff * tension_scale
            c_next = wp.float64(compliance[offset + i + 1])
            flow_tolerance = force_tolerance / wp.max(one / c + k / c_next, k / c + one / c_next)
            positive_gap = k * right - left
            negative_gap = k * left - right
            valid = bool(True)
            sticking = bool(False)
            if positive_gap < -face_roundoff or negative_gap < -face_roundoff:
                valid = False
            elif positive_gap > face_roundoff and negative_gap > face_roundoff:
                valid = wp.abs(flow) <= flow_tolerance
                sticking = True
            elif positive_gap <= face_roundoff and negative_gap > face_roundoff:
                valid = flow >= -flow_tolerance
            elif negative_gap <= face_roundoff and positive_gap > face_roundoff:
                valid = flow <= flow_tolerance
            if not valid:
                return -4
            if sticking:
                edge_transfer[i] = zero
            else:
                edge_transfer[i] = flow
        left = right
    if wp.abs(flow) > force_relative_tolerance * wp.max(peak_tension, _TINY) * minimum_compliance:
        return -4
    for i in range(n):
        # Float32 storage must remain finite and respect the rest bound too.
        c = wp.float64(compliance[offset + i])
        exact = c * tension[i]
        rounded = wp.float32(exact)
        # Half the smallest float32 subnormal ties to zero; keep rejecting
        # a representable extension that was merely flushed to zero.
        rounds_to_zero = exact > zero and exact <= _HALF_SUBNORMAL
        if (
            not wp.isfinite(rounded)
            or (rounded == 0.0 and not rounds_to_zero)
            or rounded < 0.0
            or rounded > upper[offset + i]
            or wp.abs(wp.float64(rounded) / c - tension[i]) > wp.float64(2.0e-7) * wp.max(tension[i], _TINY)
        ):
            return -4

    for i in range(n):
        output[offset + i] = wp.float32(wp.float64(compliance[offset + i]) * tension[i])
        # Keep flux before rounding the damped extension: reconstructing it
        # from output can turn damping roundoff into permanent material drift.
        transfer[offset + i] = edge_transfer[i]
    for i in range(n - 1):
        k = wp.float64(cap_ratio[edge_offset + i])
        left = tension[i]
        right = tension[i + 1]
        tolerance = face_relative_roundoff * wp.max(left, right)
        if wp.abs(left - k * right) <= tolerance:
            faces[edge_offset + i] = 1
        elif wp.abs(right - k * left) <= tolerance:
            faces[edge_offset + i] = -1
        else:
            faces[edge_offset + i] = 0
    cache_valid[tendon] = 1
    return 1


@wp.func
def solve_tendon_material_component(
    initial: wp.array[float],
    compliance: wp.array[float],
    cap_ratio: wp.array[float],
    upper: wp.array[float],
    output: wp.array[float],
    transfer: wp.array[wp.float64],
    status: wp.array[int],
    faces: wp.array[int],
    cache_valid: wp.array[int],
    piece_count: wp.array[int],
    n: int,
    allow_warm: int,
    tendon: int,
    span_stride: int,
    edge_stride: int,
):
    """Project a linear finite-friction component without moving its bodies.

    A cached active-face set is validated first. If it is stale, the
    deterministic direct solve recomputes the same return map. Neither path
    uses material sweeps. Negative status leaves output, transfer, and cached faces
    unchanged so the caller can retry the tendon from its original allocation.

    Args:
        initial: Effective trial extensions, including frozen damping [m].
        compliance: Positive frozen segment compliances [m/N], at least 1e-25.
        cap_ratio: Finite capstan tension ratios at internal guides, each at least one.
        upper: Maximum effective extensions allowed by minimum rest lengths [m].
        output: Projected effective extensions [m].
        transfer: Net material transfer after each span [m]; zero at the component end.
            Double-precision scratch preserves small differences between adjacent
            transfers until the caller updates its float32 material history.
        status: Per-component result code from :class:`TendonMaterialStatus`.
        faces: Cached signed capstan faces, -1, 0, or 1.
        cache_valid: Whether the cached faces belong to the current component.
        piece_count: Number of derivative pieces visited by the cold solve.
        n: Number of active spans, from 1 to 32.
        allow_warm: Whether to try a valid cached face set.
        tendon: Component index for status and cache metadata.
        span_stride: Multiplier of the component index for span array offsets.
        edge_stride: Multiplier of the component index for guide array offsets.
    """
    offset = tendon * span_stride
    edge_offset = tendon * edge_stride
    status[tendon] = -1
    piece_count[tendon] = 0
    if n < 1 or n > 32:
        return
    total = wp.float64(0.0)
    total_error = wp.float64(0.0)
    for i in range(n):
        x = wp.float64(initial[offset + i])
        c = wp.float64(compliance[offset + i])
        if not wp.isfinite(x) or not wp.isfinite(c) or c < wp.float64(1.0e-25) or not wp.isfinite(upper[offset + i]):
            return
        total, total_error = _two_sum(total, total_error, x)
        if i < n - 1:
            k = cap_ratio[edge_offset + i]
            if not wp.isfinite(k) or k < 1.0:
                return
    total += total_error
    if total <= wp.float64(0.0):
        _redistribute_slack(
            initial, upper, output, transfer, status, faces, cache_valid, n, tendon, offset, edge_offset, total
        )  # fmt: skip
        return

    # One cached-face attempt, then one deterministic direct cold solve.
    tension = _scratch(shape=32, dtype=wp.float64)
    if allow_warm != 0 and cache_valid[tendon] != 0:
        if _cached_face_tension(initial, compliance, cap_ratio, faces, tension, n, offset, edge_offset):
            warm_status = _publish_if_valid(
                initial, compliance, cap_ratio, upper, output, transfer, faces, cache_valid, tension,
                n, tendon, offset, edge_offset,
            )  # fmt: skip
            if warm_status == 1:
                status[tendon] = 2
                return
    solved, pieces = _recurrence_tension(initial, compliance, cap_ratio, tension, n, offset, edge_offset)
    if not solved:
        status[tendon] = -4
        return
    piece_count[tendon] = pieces
    status[tendon] = _publish_if_valid(
        initial, compliance, cap_ratio, upper, output, transfer, faces, cache_valid, tension,
        n, tendon, offset, edge_offset,
    )  # fmt: skip
