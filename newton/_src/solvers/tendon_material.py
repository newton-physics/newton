# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Slack material projection for finite-friction tendons.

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
    """Solve successfully with newly determined capstan faces."""

    WARM = 2
    """Solve successfully using the cached active faces."""

    SLACK_UNCHANGED = 3
    """Preserve a feasible zero-tension material allocation."""

    SLACK_REDISTRIBUTED = 4
    """Redistribute slack with the least squared net material transfer."""

    STICK_UNCHANGED = 5
    """The trial material distribution satisfies every guide with zero slip."""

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
_HUGE = wp.float64(1.0e300)
# Compensated sums support slack inputs spanning at most 2**68 in magnitude.
_SLACK_RANGE = wp.float64(295147905179352825856.0)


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
