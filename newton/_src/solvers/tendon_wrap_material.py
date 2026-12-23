# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solve straight segments and elastic roller arcs as one frictional tendon."""

import numpy as np
import warp as wp

from ..sim.tendon import TendonGuideType
from .tendon_kernels import (
    _MIN_POSITIVE_COMPLIANCE,
    TendonElasticity,
    _material_sweep_contact_error,
    _material_sweep_guide_converged,
    _signed_parts,
    _split_rigid_wrap,
    _sweep_segment_tension,
    _sweep_tendon_material,
    reset_tendon_state_array,
    tendon_damping_bounds,
    tendon_damping_tension,
    tendon_segment_length_rate,
    tendon_segment_length_rate_from_poses,
)
from .tendon_material import TendonMaterialStatus
from .tendon_material_parallel import _direct_parallel_ids, project_parallel
from .tendon_material_rigidity import RigidityLaw
from .tendon_material_state import (
    _PUBLISHED_TENSION_RTOL,
    _allocate_tendon_material_workspace,
    _project_prepared_material,
    _publish_material,
    _record_material_failure,
    _TendonMaterialWorkspace,
)
from .tendon_material_sweep_parallel import _all_lanes, sweep_parallel
from .tendon_wrap_layout import MAX_AUTO_WRAP_PIECES, wrap_resolution

# At larger batch sizes, one CUDA thread per tendon gives better sweep throughput.
_MAX_COOPERATIVE_SWEEP_TENDONS = 256


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    __syncwarp();
#endif
""")
def _sync_lanes(): ...


@wp.func
def _material_at(
    prefix: wp.array[wp.float64],
    first: int,
    count: int,
    arc: wp.float64,
    position: wp.float64,
    incoming_density: wp.float64,
    outgoing_density: wp.float64,
):
    """Unstretched length from the old entry tangent to a signed distance along the surface."""
    if position <= wp.float64(0.0):
        return position * incoming_density
    total = prefix[first + count] - prefix[first]
    if position >= arc:
        return total + (position - arc) * outgoing_density
    coordinate = (position / arc) * wp.float64(count)
    cell = wp.min(int(coordinate), count - 1)
    a = prefix[first + cell] - prefix[first]
    b = prefix[first + cell + 1] - prefix[first]
    return a + (coordinate - wp.float64(cell)) * (b - a)


@wp.func
def _rolling_boundary_material(
    prefix: wp.array[wp.float64],
    first: int,
    count: int,
    boundary: int,
    old_arc: wp.float64,
    entry_travel: wp.float64,
    exit_travel: wp.float64,
    incoming_density: wp.float64,
    outgoing_density: wp.float64,
):
    """Material coordinate of a new cell boundary in the old roller frame, before slip."""
    if entry_travel == wp.float64(0.0) and exit_travel == wp.float64(0.0) and old_arc > wp.float64(0.0):
        return prefix[first + boundary] - prefix[first]
    if boundary == 0:
        return _material_at(prefix, first, count, old_arc, entry_travel, incoming_density, outgoing_density)
    if boundary == count:
        return _material_at(prefix, first, count, old_arc, old_arc + exit_travel, incoming_density, outgoing_density)
    u = wp.float64(boundary) / wp.float64(count)
    # Both displacements point from entry to exit; equal displacements are pure rolling.
    position = u * old_arc + (wp.float64(1.0) - u) * entry_travel + u * exit_travel
    return _material_at(prefix, first, count, old_arc, position, incoming_density, outgoing_density)


@wp.kernel
def _load_wrap_material(
    tendon: wp.array[int],
    initialized: wp.array[bool],
    baseline: wp.array[wp.float64],
    saved: wp.array[wp.float64],
    start: wp.array[wp.float64],
    current: wp.array[wp.float64],
):
    i = wp.tid()
    m = saved[i] if initialized[tendon[i]] else baseline[i]
    start[i] = m
    current[i] = m


@wp.struct
class _Mesh:
    start: wp.array[int]
    end: wp.array[int]
    edge: wp.array[int]
    free: wp.array[int]
    body_segment: wp.array[bool]
    unstrained: wp.array[bool]
    kinds: wp.array[int]
    active: wp.array[int]
    on: wp.array[bool]
    left: wp.array[int]
    right: wp.array[int]
    ratio: wp.array[float]
    transfer: wp.array[float]
    length: wp.array[float]
    rest: wp.array[float]
    stretch: wp.array[float]
    previous_strain: wp.array[float]
    others: wp.array[wp.vec2]
    rate: wp.array[float]
    damping: wp.array[float]
    damping_force: wp.array[float]
    zero: wp.array[float]
    initial_free_length: wp.array[float]
    cells: wp.array[int]
    boundary: wp.array[int]
    previous: wp.array[wp.float64]
    prefix: wp.array[wp.float64]
    flow: wp.array[wp.float64]
    ok: wp.array[int]
    invalid_split: wp.array[int]
    law: TendonElasticity


_sweep_wrap_chain = wp.overload(sweep_parallel, {"mesh": _Mesh})


@wp.func
def _resample(prefix: wp.array[wp.float64], h: int, old: int, new: int, j: int):
    # Interpolate cumulative material, keeping both endpoint coordinates exactly.
    num = j * old
    i = num // new
    rem = num % new
    value = prefix[h + i]
    if rem != 0:
        value += (prefix[h + i + 1] - value) * wp.float64(rem) / wp.float64(new)
    return value


@wp.func
def _preserves_wrap_tensions(prefix: wp.array[wp.float64], h: int, old: int, new: int, arc: wp.float64, ea: wp.float64):
    # A new piece that straddles an old boundary can average away stuck strain.
    for j in range(new):
        rest = _resample(prefix, h, old, new, j + 1) - _resample(prefix, h, old, new, j)
        if rest <= wp.float64(0.0):
            return arc <= wp.float64(0.0)
        merged = ea * wp.max(wp.float64(0.0), arc / (wp.float64(new) * rest) - wp.float64(1.0))
        for i in range(j * old // new, ((j + 1) * old + new - 1) // new):
            length = prefix[h + i + 1] - prefix[h + i]
            if length <= wp.float64(0.0):
                return False
            previous = ea * wp.max(wp.float64(0.0), arc / (wp.float64(old) * length) - wp.float64(1.0))
            if wp.abs(merged - previous) > wp.float64(0.20) + wp.float64(0.035) * wp.max(merged, previous):
                return False
    return True


@wp.func
def _index_wrap_chain(mesh: _Mesh, t: int, ga: int, gb: int, kinds: wp.array[int], roots: wp.array[int]):
    cursor = mesh.start[t]
    for g in range(ga, gb):
        n = mesh.cells[g]
        mesh.edge[g] = cursor
        kind = int(TendonGuideType.PINHOLE) if kinds[g] == int(TendonGuideType.ROLLER) else kinds[g]
        for j in range(n + 1):
            mesh.kinds[cursor + j] = kind
            if g < gb - 1:
                c = cursor + j - t
                mesh.body_segment[c] = j == n
                mesh.law.segment_tendon[c] = t
                if j < n:
                    mesh.rate[c] = 0.0
        if g < gb - 1:
            mesh.free[g - t] = cursor + n - t
        cursor += n + 1
    mesh.end[t] = cursor
    if roots:
        p = ga - t
        for c in range(mesh.start[t] - t, cursor - t - 1):
            while p < gb - t - 2 and c > (mesh.free[p] + mesh.free[p + 1]) // 2:
                p += 1
            roots[c] = mesh.free[p]


@wp.kernel
def _pack_wrap_chains(
    mesh: _Mesh,
    starts: wp.array[int],
    kinds: wp.array[int],
    packed: wp.array[int],
    sizes: wp.array[int],
    roots: wp.array[int],
    valid: wp.array[int],
):
    t = wp.tid()
    a = packed[t]
    b = a + sizes[t]
    if valid and (a != mesh.start[t] or b != mesh.end[t]):
        # A direct-solver warm start in these slots may belong to another tendon.
        for c in range(a - t, b - t - 1):
            valid[c] = 0
    mesh.start[t] = a
    _index_wrap_chain(mesh, t, starts[t], starts[t + 1], kinds, roots)


@wp.kernel
def _load_resized_wraps(
    mesh: _Mesh,
    starts: wp.array[int],
    kinds: wp.array[int],
    automatic: wp.array[bool],
    initial: wp.array[int],
    prior: wp.array[int],
    initialized: wp.array[bool],
    baseline: wp.array[wp.float64],
    saved: wp.array[wp.float64],
    angle: wp.array[float],
    radius: wp.array[float],
    friction: wp.array[float],
    log_split_ratio: wp.array[wp.float64],
    roots: wp.array[int],
    sizes: wp.array[int],
):
    t = wp.tid()
    ga = starts[t]
    gb = starts[t + 1]
    if mesh.law.compliance[t] == 0.0:
        if sizes:
            sizes[t] = gb - ga
        return
    size = gb - ga
    for g in range(ga, gb):
        old = initial[g]
        source = baseline
        if initialized[t]:
            old = prior[g]
            source = saved
        n = old
        h = mesh.boundary[g]
        if automatic[g] and initialized[t] and mesh.law.compliance[t] > 0.0:
            target = wrap_resolution(wp.float64(angle[g]), friction[g], log_split_ratio[g])
            if target > old:
                n = old * ((target + old - 1) // old)
                if n > MAX_AUTO_WRAP_PIECES:
                    n = MAX_AUTO_WRAP_PIECES
                    if n % old != 0 and not _preserves_wrap_tensions(
                        source,
                        h,
                        old,
                        n,
                        wp.float64(angle[g]) * wp.float64(radius[g]),
                        wp.float64(1.0) / wp.float64(mesh.law.compliance[t]),
                    ):
                        n = (n // old) * old
            elif target < old:
                coarse = wp.max(target, (old + 1) // 2)
                if _preserves_wrap_tensions(
                    source,
                    h,
                    old,
                    coarse,
                    wp.float64(angle[g]) * wp.float64(radius[g]),
                    wp.float64(1.0) / wp.float64(mesh.law.compliance[t]),
                ):
                    n = coarse
        mesh.cells[g] = n
        size += n
        if n > 0:
            for j in range(n + 1):
                v = source[h + j]
                if n != old:
                    v = _resample(source, h, old, n, j)
                mesh.previous[h + j] = v
                mesh.prefix[h + j] = v
    if sizes:
        sizes[t] = size
    else:
        _index_wrap_chain(mesh, t, ga, gb, kinds, roots)


@wp.kernel
def _store_wrap_prefix(guide: wp.array[int], mesh: _Mesh, dest: wp.array[wp.float64]):
    i = wp.tid()
    g = guide[i]
    dest[i] = mesh.prefix[wp.min(i, mesh.boundary[g] + mesh.cells[g])]


@wp.func
def _unstrained_component(
    mesh: _Mesh,
    tendon: int,
    first: int,
    last: int,
    previous: wp.array[float],
    length: wp.array[float],
    free_active: wp.array[int],
    kind: wp.array[int],
    radius: wp.array[float],
    angle: wp.array[float],
    on: wp.array[bool],
    was_on: wp.array[bool],
):
    # At natural length the only finite-friction equilibrium has zero tension.
    # A roller can spin under that tendon without transporting any material.
    for g in range(first, last):
        s = g - tendon
        if free_active[s] == 0 or previous[s] != length[s] or previous[s] != mesh.initial_free_length[s]:
            return False
    for g in range(first + 1, last):
        if kind[g] != int(TendonGuideType.ROLLER):
            continue
        n = mesh.cells[g]
        if n == 0 or not on[g] or not was_on[g]:
            return False
        width = wp.float64(radius[g]) * wp.float64(wp.max(angle[g], 0.0)) / wp.float64(n)
        if width <= wp.float64(1.0e-6):
            return False
        # Tangent directions are float32; the stored material is not rewritten within this angular uncertainty.
        tol = wp.float64(8.0 * 1.1920929e-7) * wp.float64(radius[g]) / wp.float64(n) + wp.float64(8e-15) * width
        h = mesh.boundary[g]
        for j in range(n):
            if wp.abs(mesh.previous[h + j + 1] - mesh.previous[h + j] - width) > tol:
                return False
    return True


@wp.func
def _accept_parallel(
    mesh: _Mesh,
    trial: wp.array[float],
    t: int,
    dt: float,
    floor: float,
    rtol: float,
    atol: float,
    lane: int,
    stride: int,
):
    a = mesh.start[t]
    first = a - t
    end = mesh.end[t] - t - 1
    ea = 1.0 / mesh.law.compliance[t]
    eta = mesh.law.damping[t]
    valid = bool(True)
    for c in range(first + lane, end, stride):
        before = mesh.flow[c - 1] if c > first else wp.float64(0.0)
        after = mesh.flow[c]
        x = float(wp.float64(mesh.stretch[c]) + before - after)
        trial[c] = x
        valid = valid and wp.isfinite(x) and x <= mesh.length[c] - 1.0e-6
    if stride == 32:
        _sync_lanes()
    for e in range(a + 1 + lane, mesh.end[t] - 1, stride):
        if valid and not _material_sweep_guide_converged(
            e,
            trial,
            mesh.length,
            mesh.damping_force,
            mesh.previous_strain,
            mesh.others,
            mesh.damping,
            1.0 / dt,
            mesh.ratio,
            mesh.left,
            mesh.right,
            float(mesh.flow[e - t - 1]),
            1.0e-6,
            wp.max(rtol, _PUBLISHED_TENSION_RTOL),
            atol,
            ea,
            floor,
            eta,
            mesh.body_segment,
        ):
            valid = False
    if stride == 32:
        valid = _all_lanes(valid)
        _sync_lanes()
    if valid:
        for c in range(first + lane, end, stride):
            mesh.stretch[c] = trial[c]
            if c + 1 < end:
                mesh.transfer[c + t + 1] = float(mesh.flow[c])
            rest = wp.max(mesh.length[c] - trial[c], 1.0e-6)
            mesh.damping_force[c] = tendon_damping_tension(
                trial[c],
                mesh.previous_strain[c],
                tendon_damping_bounds(mesh.damping_force[c], mesh.damping[c], mesh.others[c]),
                mesh.damping[c] / dt,
                rest,
                eta / dt,
            )
            mesh.rest[c] = rest
    return valid


@wp.func
def _trial_sticks(mesh: _Mesh, t: int, a: int, b: int, dt: float, ea: float, eta: float, floor: float, atol: float):
    """Check zero slip on one continuous active chain before projecting its material."""
    if not wp.isfinite(ea) or ea <= 0.0 or not wp.isfinite(eta) or eta < 0.0:
        return False
    first = a - t
    previous = float(0.0)
    for c in range(first, b - t - 1):
        x = mesh.stretch[c]
        length = mesh.length[c]
        if (
            not mesh.active[c]
            or not wp.isfinite(x)
            or not wp.isfinite(length)
            or length < 0.0
            or not wp.isfinite(mesh.rest[c])
            or mesh.rest[c] < 1.0e-6
            or x >= length - 1.0e-6
            or not wp.isfinite(mesh.damping_force[c])
            or not wp.isfinite(mesh.damping[c])
            or mesh.damping[c] < 0.0
            or not wp.isfinite(mesh.previous_strain[c])
            or not wp.isfinite(mesh.others[c][0])
            or not wp.isfinite(mesh.others[c][1])
        ):
            return False
        tension = _sweep_segment_tension(
            c,
            mesh.stretch,
            mesh.length,
            mesh.damping_force,
            mesh.previous_strain,
            mesh.others,
            mesh.damping,
            1.0 / dt,
            ea,
            floor,
            eta,
            mesh.body_segment,
        )
        if not wp.isfinite(tension):
            return False
        if c > first:
            e = c + t
            ratio = mesh.ratio[e]
            if (
                mesh.kinds[e] != int(TendonGuideType.PINHOLE)
                or not mesh.on[e]
                or mesh.left[e] != c - 1
                or mesh.right[e] != c
                or not wp.isfinite(ratio)
                or ratio < 1.0
            ):
                return False
            error = _material_sweep_contact_error(previous, tension, ratio, 0.0, True, True)
            if error > atol + _PUBLISHED_TENSION_RTOL * wp.max(previous, tension):
                return False
        previous = tension
    return True


def _make_wrap_material_kernel(scalar_sweeps: bool):
    # Keep the direct solver and cooperative retry out of scalar sweep kernels.
    @wp.kernel(enable_backward=False, module="unique")
    def _elastic_wrap_material(
        mesh: _Mesh,
        workspace: _TendonMaterialWorkspace,
        q: wp.array[wp.transform],
        qd: wp.array[wp.spatial_vector],
        q_prev: wp.array[wp.transform],
        com: wp.array[wp.vec3],
        start: wp.array[int],
        body: wp.array[int],
        kind: wp.array[int],
        radius: wp.array[float],
        mu: wp.array[float],
        angle: wp.array[float],
        start_angle: wp.array[float],
        off: wp.array[wp.vec3],
        axis: wp.array[wp.vec3],
        previous: wp.array[float],
        current: wp.array[float],
        stretch: wp.array[float],
        damping: wp.array[float],
        active_damping: wp.array[float],
        initial_strain: wp.array[float],
        others: wp.array[wp.vec2],
        free_active: wp.array[int],
        gl: wp.array[int],
        gr: wp.array[int],
        on: wp.array[bool],
        was_on: wp.array[bool],
        xl: wp.array[wp.vec3],
        xr: wp.array[wp.vec3],
        length: wp.array[float],
        local_l: wp.array[wp.vec3],
        local_r: wp.array[wp.vec3],
        roll_l: wp.array[float],
        roll_r: wp.array[float],
        left: wp.array[int],
        right: wp.array[int],
        ratio: wp.array[float],
        count: wp.array[int],
        failure: wp.array[wp.vec2i],
        dt: float,
        pose_delta: int,
        accepted: int,
        direct: int,
        max_sweeps: int,
        rtol: float,
        atol: float,
        floor: float,
        tendon_ids: wp.array[int],
        phase: int,
        lane_count: int,
    ):
        if wp.static(scalar_sweeps):
            direct = 0
            phase = 0
            lane_count = 1
        index = wp.tid()
        lane = int(0)
        if lane_count == 32:
            lane = index % 32
            index = index // 32
        stride = int(lane_count)
        t = tendon_ids[index] if tendon_ids else index
        ga = start[t]
        gb = start[t + 1]
        a = mesh.start[t]
        b = mesh.end[t]
        first = a - t
        end = b - t - 1
        eta = mesh.law.damping[t]
        ea = float(0.0)
        if mesh.law.compliance[t] > 0.0:
            ea = 1.0 / mesh.law.compliance[t]
        if phase != 2:
            invalid_split = int(-1)
            for e in range(a + lane, b, stride):
                mesh.transfer[e] = 0.0
            for s in range(ga - t + lane, gb - t - 1, stride):
                c = mesh.free[s]
                mesh.active[c] = free_active[s]
                mesh.rest[c] = previous[s]
                mesh.damping[c] = active_damping[s] if free_active[s] != 0 else 0.0
                mesh.length[c] = length[s]
                mesh.stretch[c] = length[s] - previous[s]
                start_strain = float(0.0)
                rate = float(0.0)
                if free_active[s] != 0:
                    start_strain = wp.max(mesh.initial_free_length[s] / wp.max(previous[s], 1.0e-6) - 1.0, 0.0)
                    if eta > 0.0:
                        if pose_delta != 0:
                            rate = tendon_segment_length_rate_from_poses(
                                dt,
                                q,
                                q_prev,
                                com,
                                body,
                                kind,
                                off,
                                axis,
                                gl[s],
                                gr[s],
                                local_l[s],
                                local_r[s],
                                xl[s],
                                xr[s],
                            )
                        else:
                            rate = tendon_segment_length_rate(
                                q, qd, com, body, kind, off, axis, gl[s], gr[s], xl[s], xr[s]
                            )
                mesh.rate[c] = rate
                mesh.previous_strain[c] = start_strain
            anchor = int(ga)
            for stop in range(ga + 1, gb):
                if stop == gb - 1 or kind[stop] == int(TendonGuideType.ANCHOR):
                    if lane == 0:
                        neutral = _unstrained_component(
                            mesh, t, anchor, stop, previous, length, free_active, kind, radius, angle, on, was_on
                        )
                        for g in range(anchor + 1, stop):
                            mesh.unstrained[g] = neutral
                    anchor = stop
            for g in range(ga + 1, gb - 1):
                # Adjacent rollers can both change the material of the same free segment.
                if stride == 32:
                    _sync_lanes()
                e = mesh.edge[g]
                sl = left[g]
                sr = right[g]
                n = mesh.cells[g]
                h = mesh.boundary[g]
                old_arc = wp.float64(wp.max(start_angle[g], 0.0)) * wp.float64(radius[g])
                bypassed = kind[g] == int(TendonGuideType.ROLLER) and not on[g]
                arc = wp.float64(wp.max(angle[g], 0.0)) * wp.float64(radius[g])
                width = arc / wp.float64(wp.max(n, 1))
                if bypassed or sl < 0 or sr < 0 or width <= wp.float64(1.0e-6):
                    # An unresolved arc leaves unused rows; a touching roller still connects the two free legs.
                    for j in range(lane, n + 1, stride):
                        mesh.left[e + j] = -1
                        mesh.right[e + j] = -1
                        mesh.ratio[e + j] = 1.0
                        if j < n:
                            c = e - t + j
                            mesh.active[c] = 0
                            mesh.length[c] = 0.0
                            mesh.rest[c] = 0.0
                            mesh.stretch[c] = 0.0
                            mesh.previous_strain[c] = 0.0
                if bypassed:
                    if was_on[g] and lane == 0:
                        s = g - t - 1
                        c = mesh.free[s]
                        released = wp.float64(start_angle[g]) * wp.float64(radius[g])
                        if n:
                            released = mesh.previous[h + n] - mesh.previous[h]
                        mesh.rest[c] += previous[s + 1] + float(released)
                        mesh.stretch[c] = length[s] - mesh.rest[c]
                        mesh.previous_strain[c] = wp.max(
                            mesh.initial_free_length[s] / wp.max(mesh.rest[c], 1.0e-6) - 1.0, 0.0
                        )
                    continue
                if sl < 0 or sr < 0:
                    continue
                l = mesh.free[sl]
                r = mesh.free[sr]
                if lane == 0 and (n == 0 or width <= wp.float64(1.0e-6)):
                    mesh.left[e] = l
                    mesh.right[e] = r
                    mesh.ratio[e] = ratio[g]
                if kind[g] != int(TendonGuideType.ROLLER):
                    continue
                if n == 0:
                    if lane != 0:
                        continue
                    if was_on[g]:
                        mesh.stretch[l] -= roll_r[sl]
                        mesh.stretch[r] -= roll_l[sr]
                        mesh.rest[l] += roll_r[sl]
                        mesh.rest[r] += roll_l[sr]
                    else:
                        ml, mr, deficit = _split_rigid_wrap(
                            previous[sl], angle[g], radius[g], length[sl], length[sr], 1.0e-6
                        )
                        if deficit > 0.0:
                            invalid_split = sl
                        mesh.stretch[l] -= ml - previous[sl]
                        mesh.stretch[r] -= mr - previous[sr]
                        mesh.rest[l] += ml - previous[sl]
                        mesh.rest[r] += mr - previous[sr]
                    continue
                first_cell = e - t
                dl = wp.float64(1.0 / (1.0 + mesh.previous_strain[l]))
                dr = wp.float64(1.0 / (1.0 + mesh.previous_strain[r]))
                density = wp.float64(previous[sl]) / wp.max(
                    wp.float64(length[sl] + length[sr]) + arc, wp.float64(1.0e-12)
                )
                x = wp.float64(roll_r[sl])
                y = -wp.float64(roll_l[sr])
                # The separation of the two tangents in the old surface frame is the new arc length.
                drift = (x + y) * wp.float64(0.5)
                half_change = (arc - old_arc) * wp.float64(0.5)
                x = drift - half_change
                y = drift + half_change
                m_before = wp.float64(0.0)
                if mesh.unstrained[g]:
                    x = wp.float64(0.0)
                    y = wp.float64(0.0)
                if was_on[g]:
                    m_before = _rolling_boundary_material(mesh.previous, h, n, 0, old_arc, x, y, dl, dr)
                    if lane == 0:
                        mesh.rest[l] += float(m_before)
                        mesh.stretch[l] -= float(m_before)
                        last = _rolling_boundary_material(mesh.previous, h, n, n, old_arc, x, y, dl, dr)
                        mr = float(mesh.previous[h + n] - mesh.previous[h] - last)
                        mesh.rest[r] += mr
                        mesh.stretch[r] -= mr
                elif lane == 0:
                    mesh.stretch[l] -= float(density * wp.float64(length[sl])) - previous[sl]
                    mesh.stretch[r] -= float(density * wp.float64(length[sr])) - previous[sr]
                    mesh.rest[l] += float(density * wp.float64(length[sl])) - previous[sl]
                    mesh.rest[r] += float(density * wp.float64(length[sr])) - previous[sr]
                    mesh.previous_strain[l] = float(
                        wp.max(wp.float64(1.0) / density - wp.float64(1.0), wp.float64(0.0))
                    )
                    mesh.previous_strain[r] = mesh.previous_strain[l]
                if width <= wp.float64(1.0e-6):
                    if lane != 0:
                        continue
                    # A touching roller has no resolvable interior length; its tangents still transmit tension.
                    if was_on[g]:
                        last = _rolling_boundary_material(mesh.previous, h, n, n, old_arc, x, y, dl, dr)
                        remainder = float(last - m_before)
                    else:
                        remainder = float(density * arc)
                    mesh.length[l] += 0.5 * float(arc)
                    mesh.length[r] += 0.5 * float(arc)
                    mesh.stretch[l] += 0.5 * (float(arc) - remainder)
                    mesh.stretch[r] += 0.5 * (float(arc) - remainder)
                    mesh.rest[l] += 0.5 * remainder
                    mesh.rest[r] += 0.5 * remainder
                    continue
                log_ratio = wp.float64(mu[g]) * wp.float64(wp.max(angle[g], 0.0)) / wp.float64(n)
                edge_ratio = float(wp.exp(wp.min(log_ratio * wp.float64(0.5), wp.float64(20.0))))
                inner_ratio = float(wp.exp(wp.min(log_ratio, wp.float64(20.0))))
                for j in range(lane, n, stride):
                    c = first_cell + j
                    mesh.length[c] = float(width)
                    if was_on[g]:
                        if stride == 32:
                            m_before = _rolling_boundary_material(mesh.previous, h, n, j, old_arc, x, y, dl, dr)
                        m_after = _rolling_boundary_material(mesh.previous, h, n, j + 1, old_arc, x, y, dl, dr)
                        material = m_after - m_before
                        m_before = m_after
                    else:
                        material = width * density
                    # Rolling advects the strain into each cell with its material.
                    mesh.previous_strain[c] = float(
                        wp.max(width / wp.max(material, wp.float64(1.0e-12)) - wp.float64(1.0), wp.float64(0.0))
                    )
                    mesh.rest[c] = float(material)
                    mesh.stretch[c] = 0.0 if mesh.unstrained[g] else float(width - material)
                    mesh.active[c] = 1
                    mesh.left[e + j] = l if j == 0 else c - 1
                    mesh.right[e + j] = c
                    mesh.ratio[e + j] = edge_ratio if j == 0 else inner_ratio
                if lane == 0:
                    mesh.left[e + n] = first_cell + n - 1
                    mesh.right[e + n] = r
                    mesh.ratio[e + n] = edge_ratio
            if stride == 32:
                _sync_lanes()
            start_c = int(first)
            rates = wp.vec2()
            for c in range(first + lane, end, stride):
                if not mesh.body_segment[c]:
                    mesh.damping[c] = eta / wp.max(mesh.rest[c], 1.0e-6) if mesh.active[c] != 0 else 0.0
                mesh.damping_force[c] = mesh.damping[c] * mesh.rate[c]
            below_floor = bool(False)
            for c in range(first, end):
                rates += _signed_parts(mesh.rate[c])
                below_floor = below_floor or (mesh.active[c] != 0 and mesh.rest[c] < 1.0e-6)
                if c + 1 == end or mesh.kinds[c + t + 1] == int(TendonGuideType.ANCHOR):
                    if below_floor and invalid_split < 0 and lane == 0:
                        # Each active piece needs a material floor; geometric length cannot pay for it.
                        available = wp.float64(0.0)
                        required = wp.float64(0.0)
                        for j in range(start_c, c + 1):
                            if mesh.active[j] != 0:
                                available += wp.float64(mesh.rest[j])
                                required += wp.float64(1.0e-6)
                        if available < required * wp.float64(1.0 - 1.1920928955078125e-7):
                            invalid_split = ga - t
                            for s in range(ga - t, gb - t - 1):
                                if mesh.free[s] <= start_c:
                                    invalid_split = s
                    for j in range(start_c + lane, c + 1, stride):
                        mesh.others[j] = rates - _signed_parts(mesh.rate[j])
                    below_floor = False
                    start_c = c + 1
                    rates = wp.vec2()
            if lane == 0:
                count[t] = 0
                mesh.invalid_split[t] = invalid_split
            if stride == 32:
                _sync_lanes()
        if phase == 1:
            return
        if mesh.invalid_split[t] >= 0:
            if lane == 0 and accepted != 0 and failure[t][0] == 0:
                failure[t] = wp.vec2i(int(TendonMaterialStatus.BOUND_INCOMPATIBLE), mesh.invalid_split[t])
            for s in range(ga - t + lane, gb - t - 1, stride):
                current[s] = previous[s]
                stretch[s] = length[s] - previous[s] if free_active[s] != 0 else 0.0
                damping[s] = 0.0
            return
        fast = False
        if phase == 2 and mesh.ok[t] > 0:
            fast = True
            if direct != 0:
                fast = _accept_parallel(mesh, workspace.output, t, dt, floor, rtol, atol, lane, stride)
                if lane == 0:
                    mesh.ok[t] = 1 if fast else -3
        if stride == 32:
            _sync_lanes()
            if not fast:
                # The retry uses the original scalar solver on the prepared material.
                if lane != 0:
                    return
                stride = 1
        if direct != 0 and phase == 0 and end - first > 32:
            if _trial_sticks(mesh, t, a, b, dt, ea, eta, floor, atol):
                _publish_material(
                    first,
                    end,
                    mesh.active,
                    mesh.length,
                    mesh.stretch,
                    mesh.rest,
                    mesh.damping_force,
                    mesh.previous_strain,
                    mesh.damping,
                    mesh.others,
                    dt,
                    eta,
                    eta > 0.0,
                )
                workspace.valid[first] = 0
                workspace.status[first] = int(TendonMaterialStatus.STICK_UNCHANGED)
                workspace.failed_component[t] = -1
                fast = True
        publish = bool(True)
        if direct != 0 and not fast:
            law = RigidityLaw()
            law.ea = ea
            law.body_segment = mesh.body_segment
            law.floor = wp.max(floor, _MIN_POSITIVE_COMPLIANCE) if ea > 0.0 else floor
            law.length = mesh.length
            law.damping = workspace.rigidity_damping
            for c in range(first, end):
                workspace.previous_rest[c] = mesh.rest[c]
            solved = _project_prepared_material(
                t,
                a,
                b,
                first,
                end,
                0.0,
                law,
                eta,
                eta > 0.0,
                mesh.kinds,
                mesh.rest,
                mesh.stretch,
                mesh.previous_strain,
                mesh.others,
                mesh.damping_force,
                mesh.active,
                mesh.damping,
                mesh.on,
                mesh.on,
                mesh.length,
                mesh.zero,
                mesh.zero,
                mesh.left,
                mesh.right,
                mesh.ratio,
                count,
                dt,
                0,
                1,
                mesh.transfer,
                workspace,
                max_sweeps,
                rtol,
                atol,
                mesh.law,
                floor,
            )
            publish = solved
            if not solved and accepted and failure[t][0] == 0:
                row = workspace.failed_component[t]
                authored = ga - t
                for s in range(ga - t, gb - t - 1):
                    if mesh.free[s] <= row:
                        authored = s
                _record_material_failure(failure, t, authored, workspace.status[row])
        elif direct == 0 and not fast:
            added = _sweep_tendon_material(
                t,
                a,
                b - a,
                first,
                mesh.rest,
                mesh.stretch,
                mesh.previous_strain,
                mesh.others,
                mesh.damping_force,
                mesh.active,
                mesh.damping,
                dt,
                mesh.kinds,
                mesh.on,
                mesh.on,
                mesh.length,
                mesh.zero,
                mesh.zero,
                mesh.left,
                mesh.right,
                mesh.ratio,
                count,
                0,
                1,
                1,
                max_sweeps,
                rtol,
                atol,
                1,
                0.0,
                mesh.transfer,
                ea,
                floor,
                eta,
                mesh.body_segment,
            )
            if added > 0.0:
                publish = False
                if accepted != 0 and failure[t][0] == 0:
                    failure[t] = wp.vec2i(int(TendonMaterialStatus.BOUND_INCOMPATIBLE), -1)
                    wp.printf("ERROR: tendon %d wrapped-material solve needed %g m of additional material.\n", t, added)
        if not publish:
            for s in range(ga - t, gb - t - 1):
                current[s] = previous[s]
                stretch[s] = length[s] - previous[s] if free_active[s] != 0 else 0.0
                damping[s] = 0.0
            return
        for s in range(ga - t + lane, gb - t - 1, stride):
            c = mesh.free[s]
            if free_active[s] != 0:
                if mesh.length[c] == length[s]:
                    current[s] = mesh.rest[c]
                    stretch[s] = mesh.stretch[c]
                else:
                    # A sub-micrometre arc shares the adjacent segment's strain.
                    fraction = length[s] / mesh.length[c]
                    current[s] = fraction * mesh.rest[c]
                    stretch[s] = fraction * mesh.stretch[c]
                initial_strain[s] = mesh.previous_strain[c] if eta > 0.0 else initial_strain[s]
                others[s] = mesh.others[c]
                damping[s] = mesh.damping_force[c]
            else:
                current[s] = 1.0e-6  # Match the inactive segment slot in prepare_tendon_route.
                stretch[s] = 0.0
                damping[s] = 0.0

        if accepted:
            for g in range(ga + 1 + lane, gb - 1, stride):
                n = mesh.cells[g]
                if n == 0:
                    continue
                h = mesh.boundary[g]
                if not on[g] or left[g] < 0 or right[g] < 0:
                    for j in range(n + 1):
                        mesh.prefix[h + j] = wp.float64(0.0)
                    continue
                if mesh.unstrained[g]:
                    for j in range(n + 1):
                        mesh.prefix[h + j] = mesh.previous[h + j]
                    continue
                mesh.prefix[h] = wp.float64(0.0)
                c = mesh.edge[g] - t
                total = wp.float64(0.0)
                if mesh.active[c]:
                    width = wp.float64(wp.max(angle[g], 0.0)) * wp.float64(radius[g]) / wp.float64(n)
                    for j in range(n):
                        total += width - wp.float64(mesh.stretch[c + j])
                        mesh.prefix[h + j + 1] = total
                else:
                    # Keep the tiny arc's share when its cells were lumped into the end segments.
                    l = mesh.free[left[g]]
                    r = mesh.free[right[g]]
                    arc = wp.float64(wp.max(angle[g], 0.0)) * wp.float64(radius[g])
                    total = (
                        wp.float64(0.5)
                        * arc
                        * wp.float64(
                            mesh.rest[l] / wp.max(mesh.length[l], 1.0e-12)
                            + mesh.rest[r] / wp.max(mesh.length[r], 1.0e-12)
                        )
                    )
                    for j in range(n):
                        mesh.prefix[h + j + 1] = total * wp.float64(j + 1) / wp.float64(n)

    return _elastic_wrap_material


_elastic_wrap_material = _make_wrap_material_kernel(False)
_elastic_wrap_sweeps = _make_wrap_material_kernel(True)


class WrapMaterial:
    """Packed material coordinates at cell boundaries, ordered from entry to exit."""

    def __init__(self, solver, guide_world, resolved):
        model = solver.model
        initial = model.tendon_guide_wrap_split_count.numpy().astype(np.int64)
        self.auto = model._tendon_wrap_auto
        cells = np.where(self.auto.numpy(), MAX_AUTO_WRAP_PIECES, initial) if self.auto is not None else initial
        guide_tendon = solver.tendon_guide_tendon.numpy()
        cells = np.where(resolved[guide_tendon], cells, 0)
        self.initial_count = model.tendon_guide_wrap_split_count
        if np.any((initial > 0) & ~resolved[guide_tendon]):
            initial = np.where(resolved[guide_tendon], initial, 0)
            self.initial_count = wp.array(initial, dtype=int, device=model.device)
        guides = np.arange(len(cells))
        size = np.where(cells > 0, cells + 1, 0)
        first = np.cumsum(size) - size
        owner = np.repeat(guides, size)
        local = np.arange(len(owner)) - first[owner]
        tendon = guide_tendon[owner]
        angle = solver.tendon_guide_wrap_angle.numpy()
        radius = model.tendon_guide_radius.numpy()
        rest = solver.tendon_segment_material_length.numpy().astype(np.float64)
        length = solver.tendon_segment_length.numpy().astype(np.float64)
        active = solver.tendon_segment_active.numpy().astype(bool)
        # At startup each active free segment ends at its right guide; bypassed
        # guides have no incoming or outgoing segment and no initial wrap.
        left = np.full(len(cells), -1)
        right = np.full(len(cells), -1)
        ids = np.flatnonzero(active)
        left[solver.tendon_segment_active_guide_r.numpy()[active]] = ids
        right[solver.tendon_segment_active_guide_l.numpy()[active]] = ids
        joined = (left >= 0) & (right >= 0) & (cells > 0) & resolved[guide_tendon]
        density = np.ones_like(rest)
        np.divide(rest, length, out=density, where=length > 0)
        density = np.clip(density, 0.0, 1.0)
        dl, dr = density[left[owner]], density[right[owner]]
        u = np.minimum(local / initial[owner], 1.0)
        arc = np.where(joined, np.maximum(angle, 0.0) * radius, 0.0)
        # Interpolate the two authored material densities. Equal preloads then
        # give the same tension on the wrap and both free segments at startup.
        prefix = arc[owner] * u * (dl + 0.5 * (dr - dl) * u)
        totals = solver.tendon_total_cable.numpy().astype(np.float64)
        ends = local == initial[owner]
        np.add.at(totals, tendon[ends], prefix[ends] - arc[owner[ends]])
        solver.tendon_total_cable.assign(totals.astype(np.float32))

        def array(values, dtype):
            return wp.array(values, dtype=dtype, device=model.device)

        self.first = array(first, int)
        self.guide = array(owner, int)
        self.tendon = array(tendon, int)
        self.world = array(guide_world[owner], int)
        self.baseline = array(prefix, wp.float64)
        self.start = wp.clone(self.baseline)
        self.current = wp.clone(self.baseline)

        mesh = _Mesh()
        self.mesh = mesh
        kinds = model.tendon_guide_type.numpy()
        physical_starts = model.tendon_start.numpy()
        edges = guides + np.cumsum(cells) - cells
        starts = np.r_[edges[physical_starts[:-1]], len(cells) + cells.sum()]
        self.count = int(np.count_nonzero(resolved))
        self.ordinary = array(np.flatnonzero(~resolved), int) if not resolved.all() else None
        self.tendon_ids = array(np.flatnonzero(resolved), int) if self.ordinary is not None else None
        self.segment_mask = (
            array(np.repeat(resolved, np.diff(physical_starts) - 1), bool) if self.ordinary is not None else None
        )
        expanded = np.repeat(
            np.where(kinds == int(TendonGuideType.ROLLER), int(TendonGuideType.PINHOLE), kinds), cells + 1
        )
        free_guide = np.ones(len(cells), dtype=bool)
        free_guide[physical_starts[1:] - 1] = False
        mesh.edge = array(edges, int)
        free_index = (edges + cells - guide_tendon)[free_guide]
        mesh.free = array(free_index, int)
        body_segment = np.zeros(len(expanded) - model.tendon_count, dtype=bool)
        body_segment[free_index] = True
        mesh.body_segment = array(body_segment, bool)
        mesh.kinds = array(expanded, int)
        mesh.start = array(starts, int)
        mesh.end = array(starts[1:], int)
        mesh.cells = wp.clone(self.initial_count) if self.auto is not None else self.initial_count
        mesh.unstrained = wp.empty(len(cells), dtype=bool, device=model.device)
        mesh.boundary = self.first
        mesh.previous = self.start
        mesh.prefix = self.current
        mesh.on = wp.ones(len(expanded), dtype=bool, device=model.device)
        for name in ("left", "right"):
            setattr(mesh, name, wp.full(len(expanded), -1, dtype=int, device=model.device))
        mesh.ratio = wp.ones(len(expanded), dtype=float, device=model.device)
        mesh.transfer = wp.empty(len(expanded), dtype=float, device=model.device)
        ids = np.repeat(np.arange(model.tendon_count), np.diff(starts) - 1)
        for name in (
            "length",
            "rest",
            "stretch",
            "rate",
            "previous_strain",
            "damping",
            "damping_force",
            "zero",
        ):
            setattr(mesh, name, wp.zeros(len(ids), dtype=float, device=model.device))
        sizes = np.diff(starts) - 1
        # On short chains the extra CUDA launches can outweigh the parallel solve.
        self.direct_parallel = solver.tendon_material_direct
        max_size = 256 if self.direct_parallel else 32
        min_size = 7 if self.direct_parallel else 5
        smallest = sizes
        if self.auto is not None:
            smallest = sizes - np.add.reduceat(
                np.where(self.auto.numpy() & (cells > 0), cells - 1, 0), physical_starts[:-1]
            )
        parallel_ids = np.flatnonzero(resolved & (sizes >= min_size) & (smallest <= max_size))
        if self.direct_parallel and model.device.is_cuda:
            # Adaptive wraps reserve space for future splits; use the initial resolution for dispatch.
            initial_sizes = sizes
            if self.auto is not None:
                initial_sizes = sizes - np.add.reduceat(cells - initial, physical_starts[:-1])
            parallel_ids = _direct_parallel_ids(parallel_ids, initial_sizes, model.device.sm_count)
        self.parallel_count = len(parallel_ids) if model.device.is_cuda else 0
        if not self.direct_parallel and self.parallel_count > _MAX_COOPERATIVE_SWEEP_TENDONS:
            self.parallel_count = 0
        self.parallel = self.parallel_count > 0
        self.parallel_ids = (
            array(parallel_ids, int) if self.parallel and self.parallel_count < self.count else self.tendon_ids
        )
        self.scalar_count = self.count - self.parallel_count
        # One thread handles a whole scalar tendon. Small blocks spread short grids over more SMs.
        self.scalar_block_dim = 32 if model.device.is_cuda and self.scalar_count < 256 * model.device.sm_count else 256
        self.scalar_ids = None
        if self.direct_parallel and self.parallel and self.scalar_count:
            scalar = resolved.copy()
            scalar[parallel_ids] = False
            self.scalar_ids = array(np.flatnonzero(scalar), int)
        mesh.flow = wp.zeros(
            len(ids) if self.parallel and self.direct_parallel else 0, dtype=wp.float64, device=model.device
        )
        mesh.ok = wp.zeros(model.tendon_count if self.parallel else 0, dtype=int, device=model.device)
        mesh.invalid_split = wp.empty(model.tendon_count, dtype=int, device=model.device)
        self.warm = wp.zeros_like(mesh.ok)
        # The seed assigns each wrapped cell to its nearer free segment. The
        # midpoint is used only for an initial guess; it cannot limit physical slip.
        roots = np.empty(len(ids) if self.parallel and self.direct_parallel else 0, dtype=np.int32)
        if self.parallel and self.direct_parallel:
            for i in parallel_ids:
                authored = free_index[physical_starts[i] - i : physical_starts[i + 1] - i - 1]
                lo, hi = starts[i] - i, starts[i + 1] - i - 1
                midpoints = (authored[:-1] + authored[1:]) // 2
                roots[lo:hi] = authored[np.searchsorted(midpoints, np.arange(lo, hi))]
        self.roots = array(roots, int)
        mesh.active = wp.empty(len(ids), dtype=int, device=model.device)
        mesh.others = wp.empty(len(ids), dtype=wp.vec2, device=model.device)
        mesh.initial_free_length = wp.clone(solver.tendon_segment_length)
        law = TendonElasticity()
        law.compliance = model.tendon_compliance
        law.damping = model.tendon_damping
        law.body_segment = mesh.body_segment
        law.segment_tendon = array(ids, int)
        mesh.law = law
        self.workspace = (
            _allocate_tendon_material_workspace(starts, expanded, model.device, extended=True)
            if solver.tendon_material_direct
            else _TendonMaterialWorkspace()
        )
        # Saved prefixes have fixed addresses; only the per-iteration scratch is repacked.
        self.packed_sizes = None
        if self.auto is not None and self.count > 1:
            self.packed_sizes = wp.empty(model.tendon_count, dtype=int, device=model.device)
            self.packed_starts = wp.empty_like(self.packed_sizes)
            self._scan_kwargs = {}
            if model.device.is_cuda and hasattr(wp.utils, "array_scan_temp_storage_size"):
                size = wp.utils.array_scan_temp_storage_size(model.tendon_count, wp.int32, model.device)
                self._scan_kwargs["temp_storage"] = wp.empty(size, dtype=wp.uint8, device=model.device)

    def load(self, state, solver):
        if self.parallel and self.direct_parallel:
            self.warm.zero_()
        if self.auto is not None:
            m = solver.model
            wp.launch(
                _load_resized_wraps,
                dim=m.tendon_count,
                inputs=[
                    self.mesh,
                    m.tendon_start,
                    m.tendon_guide_type,
                    self.auto,
                    self.initial_count,
                    state._tendon_wrap_split_count,
                    state._tendon_initialized,
                    self.baseline,
                    state._tendon_wrap_material_prefix,
                    solver.tendon_guide_wrap_angle_step,
                    m.tendon_guide_radius,
                    m.tendon_guide_mu,
                    m._tendon_wrap_log_split_ratio,
                    self.roots,
                    self.packed_sizes,
                ],
                device=m.device,
            )
            if self.packed_sizes is not None:
                wp.utils.array_scan(self.packed_sizes, self.packed_starts, inclusive=False, **self._scan_kwargs)
                wp.launch(
                    _pack_wrap_chains,
                    dim=m.tendon_count,
                    inputs=[
                        self.mesh,
                        m.tendon_start,
                        m.tendon_guide_type,
                        self.packed_starts,
                        self.packed_sizes,
                        self.roots,
                        self.workspace.valid,
                    ],
                    device=m.device,
                )
            return
        wp.launch(
            _load_wrap_material,
            dim=self.baseline.size,
            inputs=[self.tendon, state._tendon_initialized, self.baseline, state._tendon_wrap_material_prefix],
            outputs=[self.start, self.current],
            device=self.baseline.device,
        )

    def solve(self, s, q, qd, q_prev, dt, pose_delta, accepted):
        m = s.model
        max_sweeps = s._tendon_sweep_budget
        if not accepted and not s.tendon_material_direct and s._tendon_sweep_limit is None and s.tendon_settle_tol > 0:
            max_sweeps = 8
        args = [
            self.mesh,
            self.workspace,
            q,
            qd,
            q_prev,
            m.body_com,
            m.tendon_start,
            m.tendon_guide_body,
            m.tendon_guide_type,
            m.tendon_guide_radius,
            m.tendon_guide_mu,
            s.tendon_guide_wrap_angle,
            s.tendon_guide_wrap_angle_step,
            m.tendon_guide_offset,
            m.tendon_guide_axis,
            s.tendon_segment_material_length_step,
            s.tendon_segment_material_length,
            s.tendon_segment_stretch,
            s.tendon_segment_damping_tension,
            s.tendon_segment_active_damping,
            s._tendon_extension_start,
            s._tendon_other_rates,
            s.tendon_segment_active,
            s.tendon_segment_active_guide_l,
            s.tendon_segment_active_guide_r,
            s.tendon_guide_active,
            s.tendon_guide_active_step,
            s.tendon_segment_attachment_l,
            s.tendon_segment_attachment_r,
            s.tendon_segment_length,
            s.tendon_segment_attachment_l_local,
            s.tendon_segment_attachment_r_local,
            s.tendon_segment_rolling_delta_l,
            s.tendon_segment_rolling_delta_r,
            s.tendon_guide_cone_seg_l,
            s.tendon_guide_cone_seg_r,
            s.tendon_guide_cap_ratio,
            s.tendon_cone_sweep_count,
            s._tendon_material_failure,
            dt,
            int(pose_delta),
            int(accepted),
            int(s.tendon_material_direct),
            max_sweeps,
            s.tendon_settle_tol,
            s.tendon_settle_atol,
            s._tendon_compliance_floor,
        ]
        if not self.parallel:
            wp.launch(
                _elastic_wrap_material if self.direct_parallel else _elastic_wrap_sweeps,
                dim=self.count,
                inputs=[*args, self.tendon_ids, 0, 1],
                device=m.device,
                block_dim=self.scalar_block_dim,
            )
            return
        width = 32 if self.direct_parallel else 1
        group = self.parallel_ids if self.direct_parallel else self.tendon_ids
        group_count = self.parallel_count if self.direct_parallel else self.count
        launch = {"dim": group_count * width, "device": m.device}
        if width == 32:
            launch["block_dim"] = width
            if self.scalar_count:
                wp.launch(
                    _elastic_wrap_material,
                    dim=self.scalar_count,
                    inputs=[*args, self.scalar_ids, 0, 1],
                    device=m.device,
                    block_dim=self.scalar_block_dim,
                )
        wp.launch(_elastic_wrap_material, inputs=[*args, group, 1, width], **launch)
        if not self.direct_parallel:
            wp.launch(
                _sweep_wrap_chain,
                dim=self.parallel_count * 32,
                block_dim=32,
                inputs=[
                    self.mesh,
                    self.parallel_ids,
                    s.tendon_cone_sweep_count,
                    dt,
                    s._tendon_compliance_floor,
                    max_sweeps,
                    s.tendon_settle_tol,
                    s.tendon_settle_atol,
                ],
                device=m.device,
            )
        else:
            mesh = self.mesh
            wp.launch(
                project_parallel,
                dim=self.parallel_count * 32,
                block_dim=32,
                inputs=[
                    dt,
                    s._tendon_compliance_floor,
                    self.parallel_ids,
                    mesh.start,
                    mesh.end,
                    self.roots,
                    mesh.active,
                    mesh.left,
                    mesh.right,
                    mesh.length,
                    mesh.stretch,
                    mesh.previous_strain,
                    mesh.ratio,
                    mesh.law.compliance,
                    mesh.law.damping,
                    mesh.damping_force,
                    mesh.damping,
                    mesh.others,
                    mesh.flow,
                    self.warm,
                    mesh.ok,
                ],
                device=m.device,
            )
        wp.launch(_elastic_wrap_material, inputs=[*args, group, 2, width], **launch)

    def save(self, state):
        if self.auto is None:
            wp.copy(state._tendon_wrap_material_prefix, self.current)
        else:
            wp.copy(state._tendon_wrap_split_count, self.mesh.cells)
            wp.launch(
                _store_wrap_prefix,
                dim=self.current.size,
                inputs=[self.guide, self.mesh],
                outputs=[state._tendon_wrap_material_prefix],
                device=self.current.device,
            )

    def reset(self, state, world_mask, world_count, model, guide_world):
        if self.auto is not None:
            for dest in (state._tendon_wrap_split_count, self.mesh.cells):
                if world_mask is None:
                    wp.copy(dest, self.initial_count)
                else:
                    wp.launch(
                        reset_tendon_state_array,
                        dim=model.tendon_guide_count,
                        inputs=[guide_world, world_mask, world_count, self.initial_count],
                        outputs=[dest],
                        device=model.device,
                    )
        for dest in (state._tendon_wrap_material_prefix, self.start, self.current):
            if world_mask is None:
                wp.copy(dest, self.baseline)
            else:
                wp.launch(
                    reset_tendon_state_array,
                    dim=self.baseline.size,
                    inputs=[self.world, world_mask, world_count, self.baseline],
                    outputs=[dest],
                    device=self.baseline.device,
                )
