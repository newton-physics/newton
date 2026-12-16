# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Same-step DC motor and supply operating points, one independent solve per bus."""

from __future__ import annotations

import warp as wp

from .clamping.clamping_current_duty import _winding_voltage_window
from .power_supplies.battery import PowerSupplyBattery, _ocv_segment, _open_circuit_voltage, _pair_decay


@wp.kernel
def _pack_demand(
    rows: wp.array[wp.uint32],
    duty: wp.array[float],
    velocity: wp.array[float],
    indices: wp.array[wp.uint32],
    kt: wp.array[float],
    resistance: wp.array[float],
    max_current: wp.array[float],
    max_duty: wp.array[float],
    kt_estimate: wp.array[float],
    resistance_estimate: wp.array[float],
    nominal: wp.array[float],
    min_estimate: wp.array[float],
    motors: wp.array[wp.vec4],
    windows: wp.array[wp.vec3],
):
    i = wp.tid()
    row = rows[i]
    speed = velocity[indices[i]]
    command = duty[i]
    bound = float(1.0)
    window = wp.vec3(0.0, 0.0, -1.0)
    if max_current:
        bound = max_duty[i]
        if max_current[i] > 0.0:
            limits = _winding_voltage_window(
                speed,
                max_current[i],
                kt_estimate[i],
                resistance_estimate[i],
                kt[i],
                resistance[i],
            )
            if nominal:
                if nominal[i] > min_estimate[i]:
                    command = wp.clamp(command, limits[0] / nominal[i], limits[1] / nominal[i])
            else:
                window = wp.vec3(limits[0], limits[1], min_estimate[i])
    motors[row] = wp.vec4(command, kt[i] * speed, resistance[i], bound)
    windows[row] = window


@wp.func
def _load_at(m: wp.vec4, window: wp.vec3, voltage: float) -> wp.vec3:
    # m = (duty, back EMF, winding resistance, duty bound).
    # window = (minimum and maximum winding voltage, estimate threshold).
    # A live current clamp holds winding voltage fixed until duty saturation.
    duty = m[0]
    fixed_voltage = bool(False)
    if window[2] >= 0.0 and voltage > window[2]:
        duty = wp.clamp(duty, window[0] / voltage, window[1] / voltage)
        fixed_voltage = duty != m[0] and wp.abs(duty) < m[3]
    duty = wp.clamp(duty, -m[3], m[3])
    current = duty * (duty * voltage - m[1]) / m[2]
    slope = duty * duty / m[2]
    if fixed_voltage:
        slope = -current / voltage
    return wp.vec3(wp.max(current, 0.0), wp.max(-current, 0.0), slope)


@wp.func
def _loads_at(
    voltage: float, start: int, end: int, loads: wp.array[int], motors: wp.array[wp.vec4], windows: wp.array[wp.vec3]
) -> wp.vec3:
    total = wp.vec3(0.0)
    for j in range(start, end):
        row = loads[j]
        total += _load_at(motors[row], windows[row], voltage)
    return total


@wp.func
def _residual(
    b: int,
    voltage: float,
    load: wp.vec3,
    source: float,
    resistance: float,
    discharge: float,
    charge: float,
    soc: wp.float64,
    dt_over_capacity: float,
    efficiency: float,
    breakpoints: wp.array2d[float],
    ocv: wp.array2d[float],
) -> wp.vec3:
    # Piecewise affine OCV and exact RC update for a constant cell current over dt.
    net = load[0] - load[1]
    current = wp.clamp(net, -charge, discharge)
    slope = load[2]
    if current != net:
        slope = 0.0
    ds = dt_over_capacity
    if current < 0.0:
        ds *= efficiency
    remaining = wp.float32(soc - wp.float64(current * ds))
    r = resistance
    emf = source
    if ocv:
        emf += _open_circuit_voltage(breakpoints, ocv, b, remaining)
        if remaining > 0.0 and remaining < 1.0:
            j = _ocv_segment(breakpoints, b, remaining)
            r += ds * (ocv[b, j + 1] - ocv[b, j]) / (breakpoints[b, j + 1] - breakpoints[b, j])
    return wp.vec3(voltage - emf + resistance * current, 1.0 + r * slope, remaining)


@wp.kernel
def _solve(
    starts: wp.array[int],
    loads: wp.array[int],
    motors: wp.array[wp.vec4],
    windows: wp.array[wp.vec3],
    resistance: wp.array[float],
    nominal: wp.array[float],
    tau: wp.array[float],
    previous: wp.array[float],
    capacity: wp.array[float],
    efficiency: wp.array[float],
    max_discharge: wp.array[float],
    max_charge: wp.array[float],
    min_voltage: wp.array[float],
    max_voltage: wp.array[float],
    breakpoints: wp.array2d[float],
    ocv: wp.array2d[float],
    pair_r: wp.array2d[float],
    pair_tau: wp.array2d[float],
    polarization: wp.array2d[float],
    soc: wp.array[wp.float64],
    cutoff: wp.array[int],
    dt: float,
    guess: wp.array[float],
    voltage_out: wp.array[float],
    scale_out: wp.array[float],
    trip: wp.array[int],
):
    b = wp.tid()
    start = starts[b]
    end = starts[b + 1]
    r = resistance[b]
    source = float(0.0)
    discharge = wp.inf
    charge = wp.inf
    s = wp.float64(0.0)
    ds = float(0.0)
    eta = float(1.0)
    if ocv:
        s = soc[b]
        ds = dt / capacity[b]
        eta = efficiency[b]
        discharge = max_discharge[b]
        charge = max_charge[b]
        if s >= wp.float64(1.0):
            charge = 0.0
        for k in range(pair_r.shape[1]):
            decay = _pair_decay(pair_tau[b, k], dt)
            source -= decay * polarization[b, k]
            r += (1.0 - decay) * pair_r[b, k]
    else:
        source = nominal[b]
        if previous and tau[b] > 0.0:
            # Backward Euler for the bus capacitor, expressed as a series source.
            weight = dt / (dt + tau[b])
            source = weight * source + (1.0 - weight) * previous[b]
            r *= weight

    v = source
    if ocv:
        v += _open_circuit_voltage(breakpoints, ocv, b, wp.float32(s))
    if guess:
        v = guess[b]
    else:
        # Safeguarded Newton. Fixed duties and a single OCV segment need one
        # linear solve. Bracket the root even when motors return power.
        lower = float(0.0)
        upper = wp.max(v, 0.0)
        if ocv:
            upper = wp.max(source + ocv[b, ocv.shape[1] - 1], 0.0)
        for j in range(start, end):
            m = motors[loads[j]]
            upper += r * wp.abs(m[1]) / m[2]
        v = wp.clamp(v, lower, upper)
        iteration = int(0)
        while iteration < 32:
            total = _loads_at(v, start, end, loads, motors, windows)
            result = _residual(b, v, total, source, r, discharge, charge, s, ds, eta, breakpoints, ocv)
            if wp.abs(result[0]) <= 2.0e-7 * wp.max(v, 1.0):
                break
            if result[0] > 0.0:
                upper = v
            else:
                lower = v
            candidate = (lower + upper) * 0.5
            if result[1] > 0.0:
                update = v - result[0] / result[1]
                if update >= lower and update <= upper and update != v:
                    candidate = update
            if candidate == v:
                break
            v = candidate
            iteration += 1

    if not scale_out:
        voltage_out[b] = v
        return

    # One correction at a detached root gives the implicit derivative -F_p/F_V
    # without differentiating the search, its branch choices or iteration count.
    load = _loads_at(v, start, end, loads, motors, windows)
    residual = _residual(b, v, load, source, r, discharge, charge, s, ds, eta, breakpoints, ocv)
    # A negative source/load intersection collapses the bus. Bisection
    # approaches the lower bound from above, so check the residual as well.
    collapsed = residual[0] > 1.0e-5 * wp.max(v, 1.0) and v < 1.0e-5
    if collapsed:
        v = 0.0
    elif guess and residual[1] > 1.0e-6:
        v = wp.max(0.0, v - residual[0] / residual[1])
        load = _loads_at(v, start, end, loads, motors, windows)
    scale = float(1.0)
    if load[0] > discharge + load[1]:
        scale = (discharge + load[1]) / load[0]
    if cutoff:
        reason = cutoff[b]
        if reason == 0:
            if v < min_voltage[b] or collapsed:
                reason = PowerSupplyBattery.Cutoff.UNDERVOLTAGE
            elif v > max_voltage[b]:
                reason = PowerSupplyBattery.Cutoff.OVERVOLTAGE
            elif residual[2] <= 0.0 and load[0] > load[1]:
                reason = PowerSupplyBattery.Cutoff.EMPTY
        trip[b] = reason
        if reason != 0:
            v = 0.0
    voltage_out[b] = v
    scale_out[b] = scale


@wp.kernel
def _publish(
    starts: wp.array[int],
    loads: wp.array[int],
    voltage: wp.array[float],
    scale: wp.array[float],
    bus: wp.array[float],
    fractions: wp.array[float],
):
    b = wp.tid()
    for j in range(starts[b], starts[b + 1]):
        bus[loads[j]] = voltage[b]
        fractions[loads[j]] = scale[b]


@wp.kernel
def _sum_current(starts: wp.array[int], loads: wp.array[int], current: wp.array[float], total: wp.array[float]):
    b = wp.tid()
    amps = float(0.0)
    for j in range(starts[b], starts[b + 1]):
        amps += current[loads[j]]
    total[b] = amps
