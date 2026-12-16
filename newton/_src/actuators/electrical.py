# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Same-step supply operating points: a fixed number of Newton steps per bus on currents the loads report."""

from __future__ import annotations

import warp as wp

from .power_supplies.battery import PowerSupplyBattery, _ocv_segment, _open_circuit_voltage, _pair_decay


@wp.func
def _gather(
    start: int, end: int, loads: wp.array[int], current: wp.array[float], conductance: wp.array[float]
) -> wp.vec3:
    # (drawn current, returned current, total slope over the bus voltage)
    total = wp.vec3(0.0)
    for j in range(start, end):
        amps = current[loads[j]]
        total += wp.vec3(wp.max(amps, 0.0), wp.max(-amps, 0.0), conductance[loads[j]])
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


@wp.func
def _pairs(
    b: int, dt: float, pair_r: wp.array2d[float], pair_tau: wp.array2d[float], polarization: wp.array2d[float]
) -> wp.vec2:
    out = wp.vec2(0.0)
    for k in range(pair_r.shape[1]):
        decay = _pair_decay(pair_tau[b, k], dt)
        out += wp.vec2(decay * polarization[b, k], (1.0 - decay) * pair_r[b, k])
    return out


@wp.func
def _bus(
    b: int,
    resistance: wp.array[float],
    nominal: wp.array[float],
    tau: wp.array[float],
    previous: wp.array[float],
    max_discharge: wp.array[float],
    max_charge: wp.array[float],
    ocv: wp.array2d[float],
    pair_r: wp.array2d[float],
    pair_tau: wp.array2d[float],
    polarization: wp.array2d[float],
    soc: wp.array[wp.float64],
    dt: float,
) -> wp.vec4:
    # (series source, series resistance, discharge limit, charge limit)
    r = resistance[b]
    source = float(0.0)
    discharge = wp.inf
    charge = wp.inf
    if ocv:
        discharge = max_discharge[b]
        charge = max_charge[b]
        if soc[b] >= wp.float64(1.0):
            charge = 0.0
        pairs = _pairs(b, dt, pair_r, pair_tau, polarization)
        source -= pairs[0]
        r += pairs[1]
    else:
        source = nominal[b]
        if previous and tau[b] > 0.0:
            # Backward Euler for the bus capacitor, expressed as a series source.
            weight = dt / (dt + tau[b])
            source = weight * source + (1.0 - weight) * previous[b]
            r *= weight
    return wp.vec4(source, r, discharge, charge)


@wp.func
def _bus_residual(
    b: int,
    voltage: float,
    load: wp.vec3,
    resistance: wp.array[float],
    nominal: wp.array[float],
    tau: wp.array[float],
    previous: wp.array[float],
    capacity: wp.array[float],
    efficiency: wp.array[float],
    max_discharge: wp.array[float],
    max_charge: wp.array[float],
    breakpoints: wp.array2d[float],
    ocv: wp.array2d[float],
    pair_r: wp.array2d[float],
    pair_tau: wp.array2d[float],
    polarization: wp.array2d[float],
    soc: wp.array[wp.float64],
    dt: float,
) -> wp.vec3:
    bus = _bus(
        b, resistance, nominal, tau, previous, max_discharge, max_charge, ocv, pair_r, pair_tau, polarization, soc, dt
    )
    s = wp.float64(0.0)
    ds = float(0.0)
    eta = float(1.0)
    if ocv:
        s = soc[b]
        ds = dt / capacity[b]
        eta = efficiency[b]
    return _residual(b, voltage, load, bus[0], bus[1], bus[2], bus[3], s, ds, eta, breakpoints, ocv)


@wp.func
def _converged(residual: float, voltage: float) -> bool:
    return wp.abs(residual) <= 2.0e-7 * wp.max(voltage, 1.0)


@wp.func
def _error(residual: float, voltage: float) -> float:
    # Residual size used to keep the best evaluated voltage; 0 once converged.
    if _converged(residual, voltage):
        return 0.0
    return wp.abs(residual)


@wp.func
def _step(voltage: float, residual: wp.vec3, lower: float, upper: float) -> wp.vec3:
    # (next voltage, lower bracket, upper bracket); a negative lower bracket means 0 V is untried
    f = residual[0]
    slope = residual[1]
    candidate = wp.nan
    if slope > 0.0:
        candidate = voltage - f / slope
    if not _converged(f, voltage):
        if f > 0.0:
            upper = voltage
        else:
            lower = voltage
        if not (candidate > wp.max(lower, 0.0) and candidate < upper):
            if lower < 0.0 and f > 0.0 and slope > 0.0:
                # Newton points below 0 V: try the bus there once; it stays there if the loads still pull it down.
                candidate = 0.0
            elif upper < wp.inf:
                candidate = 0.5 * (wp.max(lower, 0.0) + upper)
            else:
                candidate = voltage - f
    elif not (slope > 0.0):
        candidate = voltage
    return wp.vec3(candidate, lower, upper)


@wp.kernel
def _start(
    starts: wp.array[int],
    loads: wp.array[int],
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
    voltage: wp.array[float],
    lower: wp.array[float],
    upper: wp.array[float],
    best: wp.array[wp.vec4],
    error: wp.array[float],
    bus_voltage: wp.array[float],
):
    b = wp.tid()
    v = guess[b]
    if not (v > 0.0):
        bus = _bus(
            b,
            resistance,
            nominal,
            tau,
            previous,
            max_discharge,
            max_charge,
            ocv,
            pair_r,
            pair_tau,
            polarization,
            soc,
            dt,
        )
        v = bus[0]
        if ocv:
            v += _open_circuit_voltage(breakpoints, ocv, b, wp.float32(soc[b]))
        v = wp.max(v, 0.0)
    voltage[b] = v
    lower[b] = -1.0
    upper[b] = wp.inf
    best[b] = wp.vec4(v, 0.0, 0.0, 1.0)
    error[b] = wp.inf
    for j in range(starts[b], starts[b + 1]):
        bus_voltage[loads[j]] = v


@wp.kernel
def _newton(
    starts: wp.array[int],
    loads: wp.array[int],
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
    current: wp.array[float],
    conductance: wp.array[float],
    voltage_in: wp.array[float],
    lower_in: wp.array[float],
    upper_in: wp.array[float],
    best_in: wp.array[wp.vec4],
    error_in: wp.array[float],
    voltage_out: wp.array[float],
    lower_out: wp.array[float],
    upper_out: wp.array[float],
    best_out: wp.array[wp.vec4],
    error_out: wp.array[float],
    bus_voltage: wp.array[float],
):
    # One safeguarded Newton step on the currents and slopes the loads reported at voltage_in.
    b = wp.tid()
    start = starts[b]
    end = starts[b + 1]
    v = voltage_in[b]
    lo = lower_in[b]
    hi = upper_in[b]
    load = _gather(start, end, loads, current, conductance)
    result = _bus_residual(
        b,
        v,
        load,
        resistance,
        nominal,
        tau,
        previous,
        capacity,
        efficiency,
        max_discharge,
        max_charge,
        breakpoints,
        ocv,
        pair_r,
        pair_tau,
        polarization,
        soc,
        dt,
    )
    best = best_in[b]
    error = _error(result[0], v)
    if error <= 0.0 or error < error_in[b]:
        best = wp.vec4(v, load[0], load[1], result[2])
    else:
        error = error_in[b]
    step = _step(v, result, lo, hi)
    candidate = step[0]
    lo = step[1]
    hi = step[2]
    best_out[b] = best
    error_out[b] = error
    voltage_out[b] = candidate
    lower_out[b] = lo
    upper_out[b] = hi
    for j in range(start, end):
        bus_voltage[loads[j]] = candidate


@wp.kernel
def _finish(
    starts: wp.array[int],
    loads: wp.array[int],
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
    current: wp.array[float],
    conductance: wp.array[float],
    voltage_in: wp.array[float],
    lower_in: wp.array[float],
    upper_in: wp.array[float],
    best_in: wp.array[wp.vec4],
    error_in: wp.array[float],
    voltage_out: wp.array[float],
    trip: wp.array[int],
    bus_voltage: wp.array[float],
    fractions: wp.array[float],
):
    # Publish the best voltage the loads were evaluated at, then limit discharge and check protection.
    b = wp.tid()
    start = starts[b]
    end = starts[b + 1]
    v = voltage_in[b]
    load = _gather(start, end, loads, current, conductance)
    residual = _bus_residual(
        b,
        v,
        load,
        resistance,
        nominal,
        tau,
        previous,
        capacity,
        efficiency,
        max_discharge,
        max_charge,
        breakpoints,
        ocv,
        pair_r,
        pair_tau,
        polarization,
        soc,
        dt,
    )
    best = best_in[b]
    error = _error(residual[0], v)
    if error <= 0.0 or error < error_in[b]:
        best = wp.vec4(v, load[0], load[1], residual[2])
    else:
        error = error_in[b]
    step = _step(v, residual, lower_in[b], upper_in[b])
    lo = step[1]
    hi = step[2]
    v = best[0]
    bus = _bus(
        b, resistance, nominal, tau, previous, max_discharge, max_charge, ocv, pair_r, pair_tau, polarization, soc, dt
    )
    scale = float(1.0)
    if best[1] > bus[2] + best[2]:
        scale = (bus[2] + best[2]) / best[1]
    if cutoff:
        reason = cutoff[b]
        if reason == 0:
            # Trip only on a converged voltage or a bracket that proves the operating point out of range.
            settled = error <= 0.0
            if hi <= 0.0 or (v < min_voltage[b] and (settled or hi <= min_voltage[b])):
                reason = PowerSupplyBattery.Cutoff.UNDERVOLTAGE
            elif v > max_voltage[b] and (settled or lo >= max_voltage[b]):
                reason = PowerSupplyBattery.Cutoff.OVERVOLTAGE
            elif best[3] <= 0.0 and best[1] > best[2]:
                reason = PowerSupplyBattery.Cutoff.EMPTY
        trip[b] = reason
        if reason != 0:
            v = 0.0
    voltage_out[b] = v
    for j in range(start, end):
        bus_voltage[loads[j]] = v
        fractions[loads[j]] = scale


@wp.kernel
def _sum_current(starts: wp.array[int], loads: wp.array[int], current: wp.array[float], total: wp.array[float]):
    b = wp.tid()
    amps = float(0.0)
    for j in range(starts[b], starts[b + 1]):
        amps += current[loads[j]]
    total[b] = amps
