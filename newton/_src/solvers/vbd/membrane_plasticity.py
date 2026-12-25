# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Substep-end principal log-strain projection for VBD membranes."""

import warp as wp

from ...core.reset import reset_world_selected

METRIC_IDENTITY = wp.vec3(1.0, 0.0, 1.0)
INVALID = wp.constant(1)
ENERGY_REJECTED = wp.constant(2)
BOUND_LIMITED = wp.constant(4)
ELASTIC_FAST_PATH = wp.constant(8)


@wp.func
def _symmetric_values(a: wp.float64, b: wp.float64, d: wp.float64, det: wp.float64):
    gap = wp.length(wp.vec2d(a - d, wp.float64(2.0) * b))
    largest = wp.float64(0.5) * (a + d + gap)
    if not wp.isfinite(largest) or largest <= wp.float64(0.0):
        return wp.vec2d(0.0, 0.0)
    return wp.vec2d(largest, det / largest)


@wp.func
def _symmetric_axes(a: wp.float64, b: wp.float64, d: wp.float64):
    angle = wp.float64(0.5) * wp.atan2(wp.float64(2.0) * b, a - d)
    c = wp.cos(angle)
    s = wp.sin(angle)
    return wp.mat22d(c, -s, s, c)


@wp.func
def _spectral_matrix(values: wp.vec2d, axes: wp.mat22d):
    return axes * wp.diag(values) * wp.transpose(axes)


@wp.func
def _metric_is_usable(values: wp.vec2d) -> bool:
    # Reject ill-conditioned float32 history before taking its inverse square root.
    return wp.isfinite(values[1]) and values[1] > wp.float64(1.0e-12) * wp.max(wp.float64(1.0), values[0])


@wp.func
def _metric_stretch(metric: wp.vec3, inverse: bool):
    a = wp.float64(metric[0])
    b = wp.float64(metric[1])
    d = wp.float64(metric[2])
    determinant = a * d - b * b
    if inverse:
        values = _symmetric_values(a, b, d, determinant)
        if not _metric_is_usable(values):
            return wp.mat22d(), False, values

    # The principal square root of an SPD 2x2 matrix is (C + sqrt(det(C)) I)
    # divided by sqrt(trace(C) + 2 sqrt(det(C))).
    root_det = wp.sqrt(determinant)
    scale = wp.float64(1.0) / wp.sqrt(a + d + wp.float64(2.0) * root_det)
    if inverse:
        return wp.mat22d(d + root_det, -b, -b, a + root_det) * (scale / root_det), True, values
    return wp.mat22d(a + root_det, b, b, d + root_det) * scale, True, wp.vec2d()


@wp.func
def _elastic_columns(edge1: wp.vec3d, edge2: wp.vec3d, pose: wp.mat22d):
    f0 = edge1 * pose[0, 0] + edge2 * pose[1, 0]
    f1 = edge1 * pose[0, 1] + edge2 * pose[1, 1]
    return f0, f1


@wp.func
def _elastic_stretches(f0: wp.vec3d, f1: wp.vec3d, a: wp.float64, b: wp.float64, d: wp.float64):
    # Cross-product area avoids the subtraction of nearly equal Gram products.
    det = wp.length_sq(wp.cross(f0, f1))
    values = _symmetric_values(a, b, d, det)
    return wp.vec2d(wp.sqrt(values[0]), wp.sqrt(values[1]))


@wp.func
def _is_clearly_elastic(a: wp.float64, b: wp.float64, d: wp.float64, threshold: wp.float64) -> bool:
    # Gershgorin bounds both Gram eigenvalues by 1 +/- deviation. Restrict
    # the box to [0.5, 1.5] to guarantee a usable elastic spectrum.
    one = wp.float64(1.0)
    deviation = wp.max(wp.abs(a - one), wp.abs(d - one)) + wp.abs(b)
    # The principal log-strain norm is at most -log(1 - deviation) / sqrt(2),
    # which is bounded by deviation / (sqrt(2) * (1 - deviation)).
    return (
        wp.isfinite(a)
        and wp.isfinite(d)
        and deviation <= wp.float64(0.5)
        and deviation < wp.sqrt(wp.float64(2.0)) * threshold * (one - deviation)
    )


@wp.func
def _elastic_is_usable(stretches: wp.vec2d) -> bool:
    return wp.isfinite(stretches[1]) and stretches[1] > wp.float64(1.0e-8) * wp.max(wp.float64(1.0), stretches[0])


@wp.func
def _energy(stretches: wp.vec2d, mu: wp.float64, bulk: wp.float64):
    # Stable NH density relative to its stress-free value. The fixed area cancels in the check.
    shear = stretches[0] - stretches[1]
    area = stretches[0] * stretches[1] - wp.float64(1.0)
    return wp.float64(0.5) * (mu * shear * shear + bulk * area * area)


@wp.kernel(enable_backward=False)
def prepare_reference(
    poses: wp.array[wp.mat22],
    thresholds: wp.array[float],
    metric: wp.array[wp.vec3],
    effective: wp.array[wp.mat22],
    status: wp.array[int],
):
    face = wp.tid()
    effective[face] = poses[face]
    status[face] = 0
    if wp.isfinite(thresholds[face]):
        inverse_stretch, usable, _ = _metric_stretch(metric[face], True)
        if usable:
            effective[face] = wp.mat22(wp.mat22d(poses[face]) * inverse_stretch)
        else:
            status[face] = INVALID


@wp.func
def _project_metric(
    edge1: wp.vec3d,
    edge2: wp.vec3d,
    pose: wp.mat22d,
    effective: wp.mat22d,
    old: wp.vec3,
    threshold: wp.float64,
    limit: wp.vec2,
    mu: wp.float64,
    bulk: wp.float64,
):
    f0, f1 = _elastic_columns(edge1, edge2, effective)
    a, b, d = wp.length_sq(f0), wp.dot(f0, f1), wp.length_sq(f1)
    if _is_clearly_elastic(a, b, d, threshold):
        return old, ELASTIC_FAST_PATH

    trial = _elastic_stretches(f0, f1, a, b, d)
    if not _elastic_is_usable(trial):
        return old, INVALID
    strain = wp.vec2d(wp.log(trial[0]), wp.log(trial[1]))
    norm = wp.length(strain)
    if norm <= threshold + wp.float64(2.0e-7):
        return old, 0

    axes = _symmetric_axes(a, b, d)
    stretch, _usable, _values = _metric_stretch(old, False)
    increment = wp.float64(2.0) * (wp.float64(1.0) - threshold / norm) * strain
    candidate = stretch * _spectral_matrix(wp.vec2d(wp.exp(increment[0]), wp.exp(increment[1])), axes) * stretch
    limited = False
    bounded = limit[0] > 0.0 or wp.isfinite(limit[1])
    if bounded:
        a = candidate[0, 0]
        b = wp.float64(0.5) * (candidate[0, 1] + candidate[1, 0])
        d = candidate[1, 1]
        eig = _symmetric_values(a, b, d, a * d - b * b)
        if not wp.isfinite(eig[1]) or eig[1] <= wp.float64(0.0):
            return old, INVALID
        lo = wp.float64(limit[0]) * wp.float64(limit[0])
        hi = wp.float64(limit[1]) * wp.float64(limit[1])
        clipped = wp.vec2d(wp.clamp(eig[0], lo, hi), wp.clamp(eig[1], lo, hi))
        limited = eig[0] != clipped[0] or eig[1] != clipped[1]
        if limited:
            candidate = _spectral_matrix(clipped, _symmetric_axes(a, b, d))

    # Verify the history that will actually be stored, including float32 rounding.
    stored = wp.vec3(
        float(candidate[0, 0]), float(wp.float64(0.5) * (candidate[0, 1] + candidate[1, 0])), float(candidate[1, 1])
    )
    inverse_stretch, usable, values = _metric_stretch(stored, True)
    if not usable:
        return old, INVALID
    if bounded:
        # Allow eight float32 epsilons of relative rounding error in each squared stretch.
        tol = wp.float64(8.0 * 1.1920928955078125e-7)
        if values[1] < lo * (wp.float64(1.0) - tol) or values[0] > hi * (wp.float64(1.0) + tol):
            return old, INVALID
    corrected_pose = wp.mat22(pose * inverse_stretch)
    g0, g1 = _elastic_columns(edge1, edge2, wp.mat22d(corrected_pose))
    corrected = _elastic_stretches(g0, g1, wp.length_sq(g0), wp.dot(g0, g1), wp.length_sq(g1))
    if not _elastic_is_usable(corrected):
        return old, INVALID
    before = _energy(trial, mu, bulk)
    after = _energy(corrected, mu, bulk)
    tolerance = wp.float64(1.0e-12) * (mu + bulk) + wp.float64(2.0e-6) * wp.max(before, after)
    if not wp.isfinite(before) or not wp.isfinite(after) or after - before > tolerance:
        return old, ENERGY_REJECTED

    if limited and wp.length(wp.vec2d(wp.log(corrected[0]), wp.log(corrected[1]))) > threshold + wp.float64(2.0e-7):
        return stored, BOUND_LIMITED
    return stored, 0


@wp.kernel(enable_backward=False)
def update_metric(
    positions: wp.array[wp.vec3],
    indices: wp.array2d[int],
    materials: wp.array2d[float],
    poses: wp.array[wp.mat22],
    effective: wp.array[wp.mat22],
    thresholds: wp.array[float],
    bounds: wp.array[wp.vec2],
    owned: wp.array[wp.bool],
    metric_in: wp.array[wp.vec3],
    metric_out: wp.array[wp.vec3],
    status: wp.array[int],
):
    face = wp.tid()
    old = metric_in[face]
    if (owned and not owned[face]) or not wp.isfinite(thresholds[face]) or status[face] == INVALID:
        metric_out[face] = old
        return

    x0 = wp.vec3d(positions[indices[face, 0]])
    edge1 = wp.vec3d(positions[indices[face, 1]]) - x0
    edge2 = wp.vec3d(positions[indices[face, 2]]) - x0
    mu = wp.float64(materials[face, 0])
    metric, outcome = _project_metric(
        edge1,
        edge2,
        wp.mat22d(poses[face]),
        wp.mat22d(effective[face]),
        old,
        wp.float64(thresholds[face]),
        bounds[face],
        mu,
        wp.float64(materials[face, 1]) + mu,
    )
    metric_out[face] = metric
    status[face] = outcome


@wp.kernel(enable_backward=False)
def reset_metric(
    triangle_world: wp.array[int],
    world_mask: wp.array[wp.bool],
    world_count: int,
    metric: wp.array[wp.vec3],
):
    face = wp.tid()
    if not world_mask or reset_world_selected(triangle_world[face], world_mask, world_count):
        metric[face] = METRIC_IDENTITY
