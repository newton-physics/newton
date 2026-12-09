# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Coupled capstan projection for a homogeneous tendon with axial rigidity EA."""

from typing import Any

import warp as wp

from .tendon_kernels import _segment_floor
from .tendon_material import TendonMaterialStatus, _redistribute_slack, _redistribute_slack_sized, _scratch


@wp.struct
class RigidityLaw:
    ea: float
    floor: float
    body_segment: wp.array[bool]
    strain_damping: bool
    length: wp.array[float]
    # Step-start strain or elongation, matching damping slope, and signed force bounds [N].
    damping: wp.array[wp.vec4]


@wp.func
def _rational_root(y: wp.float64, length: wp.float64, ea: wp.float64, slope: wp.float64):
    """Solve EA*x/(length-x) + slope*x = y on the tensile branch."""
    zero = wp.float64(0.0)
    if y <= zero:
        return zero
    x = length * (y / (ea + y))
    if slope > zero:
        b = slope * length
        # Smaller root of slope*x² - (EA + slope*L + y)*x + y*L = 0.
        disc = wp.sqrt((ea + b - y) * (ea + b - y) + wp.float64(4.0) * ea * y)
        x = wp.float64(2.0) * length * (y / (ea + b + y + disc))
    return x


@wp.func
def _inverse_branch(y: wp.float64, length: wp.float64, ea: wp.float64, min_c: wp.float64, slope: wp.float64):
    return wp.max(_rational_root(y, length, ea, slope), y / (wp.float64(1.0) / min_c + slope))


@wp.func
def _extension(law: RigidityLaw, seg: int, tension: wp.float64):
    """Invert the complete unilateral law; at zero return the greatest zero-force extension."""
    ea = wp.float64(law.ea)
    length = wp.float64(law.length[seg])
    c = wp.max(wp.float64(_segment_floor(law.body_segment, seg, law.floor)), wp.float64(1.0e-6) / ea)
    d = law.damping[seg]
    zero = wp.float64(0.0)
    if d[2] == d[3]:
        return _inverse_branch(tension - wp.float64(d[2]), length, ea, c, zero)
    slope = wp.float64(d[1])
    y = tension + slope * wp.float64(d[0])
    if law.strain_damping:
        # Elastic and viscous forces share strain until the elastic compliance reaches its floor.
        strain = wp.max(y / (ea + slope), zero)
        x = length * (strain / (wp.float64(1.0) + strain))
        if length - x < wp.max(ea * c, wp.float64(1.0e-6)):
            x = wp.max(x, _rational_root(y, length, slope, wp.float64(1.0) / c))
            x = wp.max(x, y / (wp.float64(1.0) / c + slope / wp.float64(1.0e-6)))
            strain = x / wp.max(length - x, wp.float64(1.0e-6))
        v = slope * (strain - wp.float64(d[0]))
    else:
        x = _inverse_branch(y, length, ea, c, slope)
        v = slope * (x - wp.float64(d[0]))
    if v < wp.float64(d[2]):
        x = _inverse_branch(tension - wp.float64(d[2]), length, ea, c, zero)
    elif v > wp.float64(d[3]):
        x = _inverse_branch(tension - wp.float64(d[3]), length, ea, c, zero)
    return x


@wp.func
def _force(law: RigidityLaw, seg: int, x: wp.float64):
    if x <= wp.float64(0.0):
        return wp.float64(0.0)
    d = law.damping[seg]
    c = wp.max(
        wp.float64(_segment_floor(law.body_segment, seg, law.floor)),
        wp.max(wp.float64(law.length[seg]) - x, wp.float64(1e-6)) / wp.float64(law.ea),
    )
    measure = x / wp.max(wp.float64(law.length[seg]) - x, wp.float64(1.0e-6)) if law.strain_damping else x
    viscous = wp.clamp(wp.float64(d[1]) * (measure - wp.float64(d[0])), wp.float64(d[2]), wp.float64(d[3]))
    return wp.max(x / c + viscous, wp.float64(0.0))


@wp.func
def _tension_slope(law: RigidityLaw, seg: int, x: wp.float64):
    """Tension derivative with respect to extension on this material branch."""
    ea = wp.float64(law.ea)
    length = wp.float64(law.length[seg])
    rest = length - x
    min_rest = wp.float64(1.0e-6)
    inv_rest = wp.float64(1.0) / wp.max(rest, min_rest)
    strain_slope = length * inv_rest * inv_rest if rest > min_rest else inv_rest
    floor = wp.max(wp.float64(_segment_floor(law.body_segment, seg, law.floor)), min_rest / ea)
    tangent = ea * strain_slope if rest > ea * floor else wp.float64(1.0) / floor
    d = law.damping[seg]
    if d[2] < d[3]:
        visc = wp.float64(d[1]) * ((x * inv_rest if law.strain_damping else x) - wp.float64(d[0]))
        if wp.float64(d[2]) < visc and visc < wp.float64(d[3]):
            tangent += wp.float64(d[1]) * (strain_slope if law.strain_damping else wp.float64(1.0))
    return tangent


@wp.func
def _balance(
    w: Any,
    law: RigidityLaw,
    row: int,
    first: int,
    end: int,
    t: wp.float64,
    minima: wp.array[wp.float64],
    warm: bool,
    base: int,
):
    """Return extension surplus and its derivative with respect to log end tension."""
    value = wp.float64(0.0)
    log_slope = wp.float64(0.0)
    scale = wp.float64(0.0)
    for j in range(end - first + 1):
        i = end - j
        seg = w.ids[row + i]
        x = _extension(law, seg, t)
        trial = wp.float64(w.trial[seg])
        value += x - trial
        scale += wp.abs(x) + wp.abs(trial)
        log_slope += t / _tension_slope(law, seg, x)
        if i > first:
            k = wp.float64(w.cap[row + i - 1])
            if warm:
                t = t * k if w.faces[row + i - 1] > 0 else t / k
            elif minima[base + i - 1] > k * t:
                t = k * t
            elif minima[base + i - 1] < t / k:
                t = t / k
            else:
                # The preceding prefix can attain its own minimum without sliding.
                break
    return value, log_slope, scale


@wp.func
def _balance_root(
    w: Any,
    law: RigidityLaw,
    row: int,
    first: int,
    end: int,
    upper: wp.float64,
    minima: wp.array[wp.float64],
    warm: bool,
    base: int,
):
    low = wp.float64(0.0)
    high = upper
    t = high
    if warm:
        # No material crosses the block end. Reuse the previous incoming
        # transfer to predict the terminal tension for this trial.
        seg = w.ids[row + end]
        trial = wp.float64(w.trial[seg]) + w.transfer[row + end - 1]
        predicted = _force(law, seg, trial)
        if predicted > low and predicted < high:
            t = predicted
    # Newton on a smooth branch; keep the bracket and full bisection budget at kinks.
    for i in range(1 + 8 + 68):
        r, slope, scale = _balance(w, law, row, first, end, t, minima, warm, base)
        if r == wp.float64(0.0):
            return t
        if r > wp.float64(0.0):
            high = t
        else:
            low = t
        if high - low <= wp.float64(4e-15) * high:
            break
        if i < 8 and slope > wp.float64(0.0) and wp.isfinite(slope):
            delta = r / slope
            if wp.abs(delta) <= wp.float64(2e-15) and wp.abs(r) <= wp.float64(4e-15) * scale:
                return t
            candidate = t - t * delta
            if candidate > low and candidate < high:
                t = candidate
                continue
        t = (low + high) * wp.float64(0.5)
        if low < high * wp.float64(0.05):
            t = wp.sqrt(wp.max(low, wp.float64(1e-300))) * wp.sqrt(high)
    return (low + high) * wp.float64(0.5)


@wp.func
def _publish(
    w: Any, law: RigidityLaw, row: int, n: int, tensions: wp.array[wp.float64], faces: wp.array[int], base: int
):
    """Check the actual capstan faces, slip direction, material budget and rest bounds."""
    flow = wp.float64(0.0)
    scale = wp.float64(0.0)
    for i in range(n):
        seg = w.ids[row + i]
        t = tensions[base + i]
        x = _extension(law, seg, t)
        if not wp.isfinite(x) or not wp.isfinite(t) or t <= wp.float64(0.0):
            return int(TendonMaterialStatus.NUMERICAL_FAILURE)
        if wp.float32(x) > law.length[seg] - 1.0e-6:
            return int(TendonMaterialStatus.BOUND_INCOMPATIBLE)
        trial = wp.float64(w.trial[seg])
        flow += trial - x
        scale += wp.abs(trial) + wp.abs(x)
        tol = wp.float64(1e-12) * scale
        face = faces[base + i]
        if i < n - 1:
            other = tensions[base + i + 1]
            k = wp.float64(w.cap[row + i])
            ftol = wp.float64(1e-12) * wp.max(t, other)
            if t - k * other > ftol or other - k * t > ftol:
                return int(TendonMaterialStatus.NUMERICAL_FAILURE)
            if k != wp.float64(1.0) and wp.float64(face) * flow < -tol:
                return int(TendonMaterialStatus.NUMERICAL_FAILURE)
        if face == 0:
            if wp.abs(flow) > tol:
                return int(TendonMaterialStatus.NUMERICAL_FAILURE)
            flow = wp.float64(0.0)
        w.transfer[row + i] = flow
    for i in range(n - 1):
        w.faces[row + i] = faces[base + i]
    w.valid[row] = 1
    return int(TendonMaterialStatus.COLD)


@wp.func
def _project_rigidity_sized(
    w: Any,
    law: RigidityLaw,
    row: int,
    n: int,
    base: int,
    t: wp.array[wp.float64],
    m: wp.array[wp.float64],
    faces: wp.array[int],
    large: bool,
):
    zero = wp.float64(0.0)
    total = wp.float64(0.0)
    w.pieces[row] = 0
    for i in range(n):
        seg = w.ids[row + i]
        d = law.damping[seg]
        if (
            not wp.isfinite(w.trial[seg])
            or not wp.isfinite(law.length[seg])
            or law.length[seg] < 0.0
            or not wp.isfinite(d[0])
            or not wp.isfinite(d[1])
            or not wp.isfinite(d[2])
            or not wp.isfinite(d[3])
            or d[1] < 0.0
            or d[2] > d[3]
        ):
            w.status[row] = int(TendonMaterialStatus.BAD_INPUT)
            return
        z = _extension(law, seg, zero)
        w.initial[row + i] = float(wp.float64(w.trial[seg]) - z)
        w.upper[row + i] = float(wp.float64(law.length[seg]) - wp.float64(1e-6) - z)
        total += wp.float64(w.initial[row + i])
    if total <= zero:
        if large:
            _redistribute_slack_sized(
                w.initial,
                w.upper,
                w.output,
                w.transfer,
                w.status,
                w.faces,
                w.valid,
                n,
                row,
                row,
                row,
                total,
                base,
                w.long_t,
                w.long_m,
                w.long_fit_error,
                w.long_sum,
                w.long_error,
                w.long_faces,
                w.long_end,
            )
        else:
            _redistribute_slack(
                w.initial, w.upper, w.output, w.transfer, w.status, w.faces, w.valid, n, row, row, row, total
            )
        return

    faces[base + n - 1] = 0
    if w.valid[row] != 0:
        first = int(0)
        hi = wp.float64(0.0)
        positive = wp.float64(0.0)
        ok = bool(True)
        for i in range(n):
            seg = w.ids[row + i]
            if i > first:
                k = wp.float64(w.cap[row + i - 1])
                hi = hi / k if faces[base + i - 1] > 0 else hi * k
            hi = wp.max(hi, _force(law, seg, wp.float64(w.trial[seg])))
            positive += wp.float64(w.initial[row + i])
            if i < n - 1:
                faces[base + i] = w.faces[row + i]
            if faces[base + i] == 0:
                if positive <= zero or not wp.isfinite(hi):
                    ok = False
                    break
                t[base + i] = hi
                if i != first:
                    t[base + i] = _balance_root(w, law, row, first, i, hi, m, True, base)
                for j in range(i - first):
                    p = i - j - 1
                    k = wp.float64(w.cap[row + p])
                    t[base + p] = t[base + p + 1] * k if faces[base + p] > 0 else t[base + p + 1] / k
                first = i + 1
                hi = zero
                positive = zero
        if ok and _publish(w, law, row, n, t, faces, base) > 0:
            w.status[row] = int(TendonMaterialStatus.WARM)
            return

    # Minimum end tension for each prefix. At fixed t the preceding prefix
    # takes its own minimum clamped to [t/k, k*t]; only sliding spans enter the root.
    positive = wp.float64(0.0)
    for i in range(n):
        seg = w.ids[row + i]
        positive += wp.float64(w.initial[row + i])
        m[base + i] = zero
        if positive > zero:
            single = _force(law, seg, wp.float64(w.trial[seg]))
            m[base + i] = single
            if i > 0:
                k = wp.float64(w.cap[row + i - 1])
                if m[base + i - 1] < single / k or m[base + i - 1] > single * k:
                    m[base + i] = _balance_root(w, law, row, 0, i, wp.max(m[base + i - 1], single), m, False, base)
    t[base + n - 1] = m[base + n - 1]
    for j in range(n - 1):
        i = n - j - 2
        k = wp.float64(w.cap[row + i])
        next_t = t[base + i + 1]
        t[base + i] = wp.clamp(m[base + i], next_t / k, next_t * k)
        faces[base + i] = 1 if m[base + i] > next_t * k else (-1 if m[base + i] < next_t / k else 0)
    w.status[row] = _publish(w, law, row, n, t, faces, base)


@wp.func
def project_rigidity_component(w: Any, law: RigidityLaw, row: int, n: int):
    if n > 32:
        _project_rigidity_sized(w, law, row, n, row, w.long_t, w.long_m, w.long_faces, True)
    else:
        t = _scratch(shape=32, dtype=wp.float64)
        m = _scratch(shape=32, dtype=wp.float64)
        faces = _scratch(shape=32, dtype=int)
        _project_rigidity_sized(w, law, row, n, 0, t, m, faces, False)
