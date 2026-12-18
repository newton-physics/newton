# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the finite-friction direct material return map."""

import math
import unittest
from dataclasses import dataclass

import numpy as np
import warp as wp

from newton._src.solvers.tendon_material import TendonMaterialStatus, _redistribute_slack, _two_sum
from newton.tests.unittest_utils import add_function_test, get_test_devices


@dataclass(frozen=True)
class _Piece:
    lo: float
    hi: float
    a: float
    b: float


def _prefix_minimizer(pieces: list[_Piece]) -> float:
    """Locate the prefix minimum in T=exp(u), returning zero for u=-infinity."""
    if pieces[0].b <= 0.0:
        return 0.0
    for piece in pieces:
        if piece.b <= 0.0:
            continue
        root = piece.b / piece.a
        if piece.lo * (1.0 - 1.0e-12) <= root <= piece.hi * (1.0 + 1.0e-12):
            return root
    raise ArithmeticError("No tension-domain derivative root found")


def _reference_taut(x0, compliance, cap_ratio):
    """Solve the same DP without any logarithm or exponential evaluations.

    _Pieces represent dF/du evaluated at T=exp(u), NOT dF/dT. Thus the
    derivative is still A*T-B and remains monotone. The monotone coordinate
    change preserves every sign and minimizer used by the recurrence.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    compliance = np.asarray(compliance, dtype=np.float64)
    cap_ratio = np.asarray(cap_ratio, dtype=np.float64)
    n = len(x0)
    if n == 0 or compliance.shape != x0.shape or cap_ratio.shape != (n - 1,):
        raise ValueError("Inconsistent chain dimensions")
    if not np.all(np.isfinite(x0)) or not np.all(np.isfinite(compliance)):
        raise ValueError("Nonfinite material data")
    if np.any(compliance <= 0) or np.any(cap_ratio < 1) or not np.all(np.isfinite(cap_ratio)):
        raise ValueError("Positive compliance and finite capstan ratios >= 1 required")
    if float(x0.sum()) <= 0:
        raise ValueError("The reference requires positive total extension")

    pieces = [_Piece(0.0, math.inf, float(compliance[0]), float(x0[0]))]
    minima = [_prefix_minimizer(pieces)]
    piece_visits = 1
    max_pieces = 1
    for i in range(1, n):
        previous_minimum = minima[-1]
        cap = float(cap_ratio[i - 1])
        transformed = []
        if previous_minimum > 0.0:
            for piece in pieces:
                if piece.lo < previous_minimum:
                    transformed.append(
                        _Piece(
                            piece.lo / cap,
                            min(piece.hi, previous_minimum) / cap,
                            piece.a * cap,
                            piece.b,
                        )
                    )
            if cap > 1.0:
                transformed.append(_Piece(previous_minimum / cap, previous_minimum * cap, 0.0, 0.0))
        for piece in pieces:
            if piece.hi > previous_minimum:
                transformed.append(
                    _Piece(
                        max(piece.lo, previous_minimum) * cap,
                        piece.hi * cap,
                        piece.a / cap,
                        piece.b,
                    )
                )
        pieces = [_Piece(p.lo, p.hi, p.a + compliance[i], p.b + x0[i]) for p in transformed]
        minima.append(_prefix_minimizer(pieces))
        piece_visits += len(pieces)
        max_pieces = max(max_pieces, len(pieces))

    tension = np.empty(n)
    tension[-1] = minima[-1]
    for i in range(n - 2, -1, -1):
        tension[i] = max(
            tension[i + 1] / cap_ratio[i],
            min(tension[i + 1] * cap_ratio[i], minima[i]),
        )
    return compliance * tension, {"max_pieces": max_pieces, "piece_visits": piece_visits}


def _reference_slack(initial, upper, weights=None):
    """Minimize weighted squared net transfer as an independent slack oracle.

    With b=x0-min(U,0), p_i=sum_(j<=i)b_j, y_i=z_i-p_i, feasibility becomes
    0<=y_0<=...<=y_(n-2)<=-sum(b). Weighted PAVA fits y to -p, then clips to
    that common interval. An already feasible slack allocation remains unchanged.
    """
    x0 = np.asarray(initial, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if x0.ndim != 1 or upper.shape != x0.shape or len(x0) == 0:
        raise ValueError("Inconsistent slack chain dimensions")
    if not np.isfinite(x0).all() or not np.isfinite(upper).all():
        raise ValueError("Finite slack inputs required")
    slack_upper = np.minimum(upper, 0.0)
    if x0.sum() > slack_upper.sum():
        raise ValueError("No legal zero-tension allocation preserves this total")
    n = len(x0)
    if n == 1:
        return x0.copy(), np.empty(0)
    weights = np.ones(n - 1) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (n - 1,) or np.any(weights <= 0.0) or not np.isfinite(weights).all():
        raise ValueError("Positive transfer weights required")
    prefix = np.cumsum(x0 - slack_upper)
    capacity = -float(prefix[-1])
    targets = -prefix[:-1]
    blocks = []
    for i in range(n - 1):
        blocks.append([i, i + 1, weights[i], weights[i] * targets[i]])
        while len(blocks) >= 2 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    fitted = np.empty(n - 1)
    for first, last, weight, weighted_target in blocks:
        fitted[first:last] = np.clip(weighted_target / weight, 0.0, capacity)
    transfer = fitted + prefix[:-1]
    output = x0.copy()
    output[:-1] -= transfer
    output[1:] += transfer
    return output, transfer


@wp.kernel(enable_backward=False)
def _project_slack(
    initial: wp.array[float],
    upper: wp.array[float],
    out: wp.array[float],
    transfer: wp.array[wp.float64],
    status: wp.array[int],
    faces: wp.array[int],
    valid: wp.array[int],
    n: int,
):
    tid = wp.tid()
    total = wp.float64(0.0)
    error = wp.float64(0.0)
    for i in range(n):
        total, error = _two_sum(total, error, wp.float64(initial[tid * n + i]))
    _redistribute_slack(
        initial, upper, out, transfer, status, faces, valid, n, tid, tid * n, tid * (n - 1), total + error
    )


def _solve_slack(device, initial, upper=None, faces=None):
    x = np.atleast_2d(initial).astype(np.float32)
    count, n = x.shape
    bounds = np.zeros_like(x) if upper is None else np.broadcast_to(upper, x.shape).astype(np.float32)
    cache = np.broadcast_to(0 if faces is None else faces, (count, n - 1)).astype(np.int32)
    device_faces = wp.array(cache.ravel(), device=device)
    status = wp.zeros(count, dtype=int, device=device)
    output = wp.full(x.size, -123.0, dtype=float, device=device)
    wp.launch(
        _project_slack,
        dim=count,
        inputs=[
            wp.array(x.ravel(), device=device),
            wp.array(bounds.ravel(), device=device),
            output,
            wp.empty(x.size, dtype=wp.float64, device=device),
            status,
            device_faces,
            wp.ones(count, dtype=int, device=device),
            n,
        ],
        device=device,
    )
    return output.numpy().reshape(x.shape), status.numpy(), device_faces.numpy().reshape(count, n - 1)


def test_slack_redistribution_moves_least_material(test, device):
    """Move only enough rest length across the guide to unload the stretched segment."""
    y, status, faces = _solve_slack(device, [1, -2], faces=[1])
    test.assertEqual(status[0], TendonMaterialStatus.SLACK_REDISTRIBUTED)
    np.testing.assert_array_equal(y[0], [0, -1])
    np.testing.assert_array_equal(faces, 0)


def test_infeasible_slack_does_not_partially_write(test, device):
    """Leave outputs and cached faces untouched when the slack bounds cannot conserve material."""
    y, status, faces = _solve_slack(device, [-3, 2], upper=[-2, 5], faces=[1])
    test.assertEqual(status[0], TendonMaterialStatus.SLACK_INFEASIBLE)
    np.testing.assert_array_equal(y, -123.0)
    np.testing.assert_array_equal(faces, 1)


def test_slack_bound_deficit_survives_large_background(test, device):
    """Detect a one-unit rest deficit beside cancelling extensions of magnitude 1e20."""
    a = np.float32(1.0e20)
    y, status, faces = _solve_slack(device, [0, -a, 0], upper=[-a, -1, 0], faces=[1, 1])
    test.assertEqual(status[0], TendonMaterialStatus.SLACK_INFEASIBLE)
    np.testing.assert_array_equal(y, -123.0)
    np.testing.assert_array_equal(faces, 1)


def test_slack_bilateral_transfer_and_reversal(test, device):
    """Draw slack from both neighbors and reverse the allocation when the route is reversed."""
    for x, upper, expected in (
        ([-1, 1, -1], [3, 3, 3], [-0.5, 0, -0.5]),
        ([-5, 2, -1], [-2, 2, 2], [-4, 0, 0]),
        ([3, -1, -2], [5, 5, 5], [0, 0, 0]),
        ([2, -4, 1], [-1, 2, 2], [-1, 0, 0]),
    ):
        with test.subTest(x=x):
            y, status, _ = _solve_slack(device, x, upper=upper)
            test.assertEqual(status[0], TendonMaterialStatus.SLACK_REDISTRIBUTED)
            np.testing.assert_allclose(y[0], expected)
            reverse, _, _ = _solve_slack(device, x[::-1], upper=upper[::-1])
            np.testing.assert_array_equal(y[0], reverse[0, ::-1])


def test_random_slack_matches_isotonic_oracle(test, device):
    """Compare bounded slack redistribution with an independent least-transfer solution."""
    rng = np.random.default_rng(2026090904)
    for n in (2, 3, 8, 32):
        count = 128
        scale = np.power(10.0, rng.uniform(-8, 2, (count, 1)))
        upper = (rng.uniform(-1, 2, (count, n)) * scale).astype(np.float32)
        feasible = np.minimum(upper, 0) - rng.uniform(0, 2, (count, n)) * scale
        transfer = rng.uniform(-3, 3, (count, n - 1)) * scale
        x = feasible.copy()
        x[:, :-1] += transfer
        x[:, 1:] -= transfer
        x = x.astype(np.float32)
        y, codes, _ = _solve_slack(device, x, upper=upper)
        for i in range(count):
            with test.subTest(n=n, route=i):
                test.assertIn(
                    codes[i], (TendonMaterialStatus.SLACK_UNCHANGED, TendonMaterialStatus.SLACK_REDISTRIBUTED)
                )
                expected, _ = _reference_slack(x[i], upper[i])
                test.assertTrue(np.all(y[i] <= np.minimum(upper[i], 0)))
                np.testing.assert_allclose(y[i], expected, rtol=2.0e-7, atol=1.0e-12 * scale[i, 0])
                test.assertLessEqual(
                    abs(y[i].sum(dtype=np.float64) - x[i].sum(dtype=np.float64)),
                    1.0e-7 * np.sum(np.abs(y[i]), dtype=np.float64) + 1.0e-12 * scale[i, 0],
                )


def test_slack_single_span_and_zero_total(test, device):
    """Keep a lone slack segment at its bound without transferring material."""
    for x, upper in (([-1], [-1]), ([0], [0])):
        y, status, _ = _solve_slack(device, x, upper=upper)
        test.assertEqual(status[0], TendonMaterialStatus.SLACK_UNCHANGED)
        np.testing.assert_array_equal(y[0], x)


def test_slack_total_survives_large_cancellation(test, device):
    """Preserve the unit of slack left after opposite extensions of magnitude 1e20 cancel."""
    x = np.array([1.0e20, -1, -1.0e20], dtype=np.float32)
    for trial, expected in ((x, [0, 0, -1]), (x[::-1], [-1, 0, 0])):
        y, status, _ = _solve_slack(device, trial)
        test.assertEqual(status[0], TendonMaterialStatus.SLACK_REDISTRIBUTED)
        np.testing.assert_array_equal(y[0], expected)


def test_slack_block_merging_preserves_prefix_low_parts(test, device):
    """Preserve the 3:1 slack split when merging nearly cancelling transfer blocks."""
    for magnitude, slack in ((1.0e20, 1.0), (1.0e8, 1.0e-8)):
        x = np.array([-magnitude, -slack, 2 * magnitude, 0, -magnitude], dtype=np.float32)
        expected = np.array([-0.75, 0, 0, 0, -0.25]) * np.float32(slack)
        for trial, reference in ((x, expected), (x[::-1], expected[::-1])):
            with test.subTest(magnitude=magnitude, reversed=trial is not x):
                y, status, _ = _solve_slack(device, trial)
                test.assertEqual(status[0], TendonMaterialStatus.SLACK_REDISTRIBUTED)
                np.testing.assert_allclose(y[0], reference, rtol=1.0e-7, atol=0)


def test_slack_reconstruction_preserves_small_neighbor_allocation(test, device):
    """Retain a small neighboring slack allocation beside a much larger one."""
    a = np.float32(1.0e20)
    x = np.array([-a, -1, 2, -1, -1], dtype=np.float32)
    expected = np.array([-a, 0, 0, 0, -1], dtype=np.float32)
    for trial, reference in ((x, expected), (x[::-1], expected[::-1])):
        y, status, _ = _solve_slack(device, trial)
        test.assertEqual(status[0], TendonMaterialStatus.SLACK_REDISTRIBUTED)
        np.testing.assert_array_equal(y[0], reference)


def test_three_scale_slack_cancellation_is_rejected_explicitly(test, device):
    """Reject redistribution outside the precision range but keep feasible slack unchanged."""
    x = [0, 0, 2.0**90, -(2.0**-56), 2.0**36, -(2.0**90), -(2.0**36)]
    y, status, faces = _solve_slack(device, x, faces=np.ones(6))
    test.assertEqual(status[0], TendonMaterialStatus.NUMERICAL_FAILURE)
    np.testing.assert_array_equal(y, -123.0)
    np.testing.assert_array_equal(faces, 1)
    # No arithmetic is needed to retain a feasible history, even at this scale range.
    feasible = -np.abs(x)
    y, status, faces = _solve_slack(device, feasible, faces=np.ones(6))
    test.assertEqual(status[0], TendonMaterialStatus.SLACK_UNCHANGED)
    np.testing.assert_array_equal(y[0], np.asarray(feasible, dtype=np.float32))
    np.testing.assert_array_equal(faces, 0)


class TestTendonMaterialDirect(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_redistribution_moves_least_material",
    test_slack_redistribution_moves_least_material,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_infeasible_slack_does_not_partially_write",
    test_infeasible_slack_does_not_partially_write,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_bound_deficit_survives_large_background",
    test_slack_bound_deficit_survives_large_background,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_bilateral_transfer_and_reversal",
    test_slack_bilateral_transfer_and_reversal,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_random_slack_matches_isotonic_oracle",
    test_random_slack_matches_isotonic_oracle,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_single_span_and_zero_total",
    test_slack_single_span_and_zero_total,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_total_survives_large_cancellation",
    test_slack_total_survives_large_cancellation,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_block_merging_preserves_prefix_low_parts",
    test_slack_block_merging_preserves_prefix_low_parts,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_slack_reconstruction_preserves_small_neighbor_allocation",
    test_slack_reconstruction_preserves_small_neighbor_allocation,
    devices=devices,
)
add_function_test(
    TestTendonMaterialDirect,
    "test_three_scale_slack_cancellation_is_rejected_explicitly",
    test_three_scale_slack_cancellation_is_rejected_explicitly,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
