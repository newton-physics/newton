# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solver-neutral routed tendon geometry kernels."""

from typing import Any

import warp as wp

from ..core.reset import reset_world_selected
from ..math import quat_velocity
from ..sim.enums import BodyFlags
from ..sim.tendon import TendonGuideFlags, TendonGuideType

_MIN_POSITIVE_COMPLIANCE = wp.constant(1.0e-30)


@wp.struct
class TendonElasticity:
    fixed: wp.array[float]
    compliance: wp.array[float]
    damping: wp.array[float]
    segment_tendon: wp.array[int]
    body_segment: wp.array[bool]
    solved_length: wp.array[float]
    solved_stretch: wp.array[float]
    resolved: wp.array[bool]


@wp.func
def _segment_floor(body_segment: wp.array[bool], seg: int, floor: float) -> float:
    # Virtual arc cells exchange material but never apply a body-position correction.
    return floor if not body_segment or body_segment[seg] else _MIN_POSITIVE_COMPLIANCE


@wp.func
def _compliance_at_rest(rest: float, ea: float, fixed: float, floor: float) -> float:
    if ea > 0.0:
        return wp.max(wp.max(rest, 1.0e-6) / ea, wp.max(floor, _MIN_POSITIVE_COMPLIANCE))
    return wp.max(fixed, floor)


@wp.func
def _rigidity(law: TendonElasticity, tendon: int) -> float:
    if law.compliance.shape[0] > 0:
        if law.compliance[tendon] > 0.0:
            return 1.0 / law.compliance[tendon]
    return 0.0


@wp.func
def _material_damping(law: TendonElasticity, seg: int) -> float:
    if law.damping.shape[0] > 0:
        tendon = law.segment_tendon[seg]
        if law.compliance[tendon] > 0.0:
            return law.damping[tendon]
    return 0.0


@wp.func
def _segment_compliance(law: TendonElasticity, seg: int, rest: float) -> float:
    if law.compliance.shape[0] > 0:
        c = law.compliance[law.segment_tendon[seg]]
        if c > 0.0:
            return wp.max(wp.max(rest, 1.0e-6) * c, _MIN_POSITIVE_COMPLIANCE)
    return law.fixed[seg]


@wp.func
def tendon_elongation(law: TendonElasticity, seg: int, length: float, rest: float) -> float:
    """Update solved elongation by the change in geometry since the material solve."""
    if law.solved_stretch and (not law.resolved or law.resolved[seg]):
        return law.solved_stretch[seg] + (length - law.solved_length[seg])
    return length - rest


@wp.kernel
def export_tendon_segment_observables(
    active: wp.array[int],
    left: wp.array[wp.vec3],
    right: wp.array[wp.vec3],
    rest: wp.array[float],
    elasticity: TendonElasticity,
    material: wp.array[float],
    damping: wp.array[float],
    tension_out: wp.array[float],
    length_out: wp.array[float],
    elongation_out: wp.array[float],
    active_out: wp.array[wp.bool],
):
    s = wp.tid()
    on_route = active[s] != 0
    if active_out:
        active_out[s] = on_route
    if tension_out:
        tension_out[s] = wp.max(0.0, material[s] + damping[s]) if on_route else 0.0
    if length_out or elongation_out:
        length = wp.length(right[s] - left[s]) if on_route else 0.0
        if length_out:
            length_out[s] = length
        if elongation_out:
            elongation_out[s] = tendon_elongation(elasticity, s, length, rest[s]) if on_route else 0.0


@wp.func
def _material_sweep_contact_error(
    tension_l: float,
    tension_r: float,
    ratio: float,
    transfer: float,
    can_decrease: bool,
    can_increase: bool,
) -> float:
    """Check friction complementarity in the feasible material-transfer directions."""
    increase_error = tension_l - ratio * tension_r
    decrease_error = tension_r - ratio * tension_l
    if transfer > 0.0:
        decrease_error = -increase_error
    elif transfer < 0.0:
        increase_error = -decrease_error
    # Positive transfer takes material from the right span. At its rest floor,
    # further transfer is impossible, but returning material must remain allowed.
    if not can_increase:
        increase_error = 0.0
    if not can_decrease:
        decrease_error = 0.0
    return wp.max(wp.max(increase_error, decrease_error), 0.0)


@wp.func
def _signed_parts(value: float) -> wp.vec2:
    return wp.vec2(wp.min(value, 0.0), wp.max(value, 0.0))


@wp.func
def tendon_damping_bounds(viscous_force: float, damping: float, other_rates: wp.vec2) -> wp.vec2:
    return _signed_parts(viscous_force) + damping * other_rates


@wp.func
def _strain_change(stretch: float, rest: float, initial: float) -> float:
    # Preserve small strain increments on a preloaded tendon.
    r = wp.float64(wp.max(rest, 1.0e-6))
    return float((wp.float64(stretch) - wp.float64(initial) * r) / r)


@wp.func
def tendon_damping_tension(
    stretch: float, start: float, bounds: wp.vec2, slope: float, rest: float = 1.0, material_slope: float = 0.0
) -> float:
    """Damp elastic elongation within the stroke supplied between the material anchors."""
    if stretch <= 0.0:
        return 0.0
    if material_slope > 0.0:
        return wp.clamp(material_slope * _strain_change(stretch, rest, start), bounds[0], bounds[1])
    return wp.clamp(slope * (stretch - start), bounds[0], bounds[1])


@wp.func
def tendon_damping_tangent(
    stretch: float,
    start: float,
    rate: float,
    other_rates: wp.vec2,
    dt: float,
    damping: float,
    rest: float = 1.0,
    material_damping: float = 0.0,
) -> float:
    if stretch <= 0.0:
        return 0.0
    elastic_rate = (stretch - start) / dt
    if material_damping > 0.0:
        elastic_rate = material_damping * _strain_change(stretch, rest, start) / dt
        force_bounds = damping * (_signed_parts(rate) + other_rates)
        if elastic_rate >= force_bounds[0] and elastic_rate <= force_bounds[1]:
            return material_damping / wp.max(rest, 1.0e-6)
        return (
            damping
            if (elastic_rate < force_bounds[0] and rate < 0.0) or (elastic_rate > force_bounds[1] and rate > 0.0)
            else 0.0
        )
    bounds = _signed_parts(rate) + other_rates
    # During a body update the neighboring strokes are fixed. A saturated
    # bound follows this segment's motion only on its matching sign branch.
    if (elastic_rate < bounds[0] and rate >= 0.0) or (elastic_rate > bounds[1] and rate <= 0.0):
        return 0.0
    return damping


@wp.func
def _material_branch(
    total: float,
    ratio: float,
    compliance: float,
    start: float,
    viscous: wp.vec2,
    slope: float,
    other_compliance: float,
    other_start: float,
    other_viscous: wp.vec2,
    other_slope: float,
):
    """Select the affine branch at T = ratio * T_other without iterating on slip."""
    if viscous[0] == viscous[1] or slope == 0.0:
        return compliance, 0.0
    low = viscous[0]
    high = viscous[1]
    # Own tension increases with own stretch; the neighbor's decreases. Test
    # their difference at the two ends of the unsaturated damping interval.
    for which in range(2):
        offset = low if which == 0 else high
        kink = start + offset / slope
        other = total - kink
        other_force = wp.max(
            other / other_compliance + tendon_damping_tension(other, other_start, other_viscous, other_slope), 0.0
        )
        if kink / compliance + offset >= ratio * other_force:
            if which == 0:
                return compliance, low
            return compliance / (1.0 + compliance * slope), -start * slope
    return compliance, high


@wp.func
def _zero_tension_stretch(compliance: float, start: float, viscous: wp.vec2, slope: float) -> float:
    # During shortening either the full viscous force or the change in
    # elongation can unload the spring before it reaches its rest length.
    return wp.min(-viscous[0] * compliance, start * (compliance * slope / (1.0 + compliance * slope)))


@wp.func
def _material_sweep_guide_converged(
    guide: int,
    stretch: wp.array[float],
    length: wp.array[float],
    compliance: wp.array[float],
    viscous: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    damping: wp.array[float],
    inv_dt: float,
    ratio: wp.array[float],
    cone_l: wp.array[int],
    cone_r: wp.array[int],
    transfer: float,
    min_rest: float,
    rtol: float,
    atol: float,
    ea: float = 0.0,
    floor: float = 0.0,
    material_damping: float = 0.0,
    body_segment: wp.array[bool] = None,
) -> bool:
    """Check an active guide after both adjacent spans have their final sweep values."""
    left = cone_l[guide]
    right = cone_r[guide]
    c_l = _compliance_at_rest(
        length[left] - stretch[left], ea, compliance[left], _segment_floor(body_segment, left, floor)
    )
    c_r = _compliance_at_rest(
        length[right] - stretch[right], ea, compliance[right], _segment_floor(body_segment, right, floor)
    )
    damping_l = (
        tendon_damping_tension(
            stretch[left],
            extension_start[left],
            tendon_damping_bounds(viscous[left], damping[left], other_rates[left]),
            damping[left] * inv_dt,
            length[left] - stretch[left],
            material_damping * inv_dt,
        )
        if c_l > 0.0
        else 0.0
    )
    damping_r = (
        tendon_damping_tension(
            stretch[right],
            extension_start[right],
            tendon_damping_bounds(viscous[right], damping[right], other_rates[right]),
            damping[right] * inv_dt,
            length[right] - stretch[right],
            material_damping * inv_dt,
        )
        if c_r > 0.0
        else 0.0
    )
    tension_l = wp.max(stretch[left] / wp.max(c_l, _MIN_POSITIVE_COMPLIANCE) + damping_l, 0.0)
    tension_r = wp.max(stretch[right] / wp.max(c_r, _MIN_POSITIVE_COMPLIANCE) + damping_r, 0.0)
    # Bounds are applied at stretch scale in the pair update. Any remaining
    # transferable material can still matter for a stiff neighboring span.
    error = _material_sweep_contact_error(
        tension_l,
        tension_r,
        ratio[guide],
        transfer,
        stretch[left] < length[left] - min_rest,
        stretch[right] < length[right] - min_rest,
    )
    return error <= atol + rtol * wp.max(tension_l, tension_r)


@wp.func
def tendon_body_pose(body_q: wp.array[wp.transform], body: int) -> wp.transform:
    """Use world coordinates for guides attached to body -1."""
    if body < 0:
        return wp.transform_identity()
    return body_q[body]


@wp.func
def tangent_point_circle(
    p: wp.vec3,
    center: wp.vec3,
    radius: float,
    plane_normal: wp.vec3,
    orientation: int,
) -> wp.vec3:
    """Compute the tangent point on a circle from an external point."""
    # A float32 body rotation can leave the world-space axis slightly non-unit.
    plane_normal = wp.normalize(plane_normal)
    d = center - p
    d_proj = d - wp.dot(d, plane_normal) * plane_normal
    dist_in_plane = wp.length(d_proj)
    if dist_in_plane <= radius:
        if dist_in_plane <= 1.0e-8 * radius:
            basis = wp.vec3(1.0, 0.0, 0.0)
            if wp.abs(plane_normal[0]) > 0.9:
                basis = wp.vec3(0.0, 1.0, 0.0)
            fallback = basis - wp.dot(basis, plane_normal) * plane_normal
            return center + wp.normalize(fallback) * radius
        return center - wp.normalize(d_proj) * radius

    u = d_proj / dist_in_plane
    v = wp.cross(plane_normal, u)
    phi = wp.asin(wp.min(radius / dist_in_plane, 1.0))

    if orientation > 0:
        angle = -1.5707963 - phi
    else:
        angle = 1.5707963 + phi

    return center + radius * (wp.cos(angle) * u + wp.sin(angle) * v)


@wp.func
def _position_roundoff(a: wp.vec3, b: wp.vec3) -> float:
    """Allow float32 transform and subtraction roundoff at the world-coordinate scale."""
    scale_a = wp.max(wp.abs(a[0]), wp.max(wp.abs(a[1]), wp.abs(a[2])))
    scale_b = wp.max(wp.abs(b[0]), wp.max(wp.abs(b[1]), wp.abs(b[2])))
    return 4.0 * 1.1920928955078125e-7 * wp.max(scale_a, scale_b)


@wp.func
def _roller_contact_angle_roundoff(
    center: wp.vec3, normal: wp.vec3, radius: float, point: wp.vec3, neighbor: wp.vec3
) -> float:
    """Estimate angular uncertainty from the stored contact and its neighboring endpoint [rad]."""
    eps = 1.1920928955078125e-7
    tangent = wp.normalize(wp.cross(normal, point - center))
    radial = wp.cross(tangent, normal)
    contact_error = 2.0 * eps * wp.dot(wp.abs(tangent), wp.abs(center) + wp.abs(point))
    radial_error = eps * wp.dot(wp.abs(radial), wp.abs(center) + wp.abs(neighbor))
    span = wp.abs(wp.dot(tangent, neighbor - point))
    # A transverse endpoint error rotates the leg by about error/span. At vanishing
    # span the tangent angle varies as sqrt(error/radius), not as 1/span.
    leg_angle = 2.0 * wp.sqrt(radial_error / radius)
    if span > 0.0:
        leg_angle = wp.min(leg_angle, 2.0 * radial_error / span)
    return contact_error / radius + leg_angle


@wp.func
def _roller_wrap_roundoff(
    center: wp.vec3,
    normal: wp.vec3,
    radius: float,
    prev: wp.vec3,
    left: wp.vec3,
    right: wp.vec3,
    following: wp.vec3,
) -> float:
    """Estimate the wrap-angle uncertainty from both tangent legs [rad]."""
    return (
        1.0e-6
        + _roller_contact_angle_roundoff(center, normal, radius, left, prev)
        + _roller_contact_angle_roundoff(center, normal, radius, right, following)
    )


@wp.func
def _initial_roller_wrap(
    center: wp.vec3,
    normal: wp.vec3,
    radius: float,
    orientation: int,
    turns: int,
    prev: wp.vec3,
    left: wp.vec3,
    right: wp.vec3,
    following: wp.vec3,
) -> wp.float64:
    r_l = left - center
    r_r = right - center
    r_l -= wp.dot(r_l, normal) * normal
    r_r -= wp.dot(r_r, normal) * normal
    dot = wp.dot(r_l, r_r)
    theta = wp.float64(wp.atan2(wp.dot(wp.cross(r_l, r_r), normal), dot)) * wp.float64(orientation)
    pi = wp.float64(3.141592653589793)
    # The authored forward arc changes branch at zero; the default short arc at -pi.
    near_zero = turns >= 0 and dot > 0.0 and theta != wp.float64(0.0)
    near_negative_pi = turns < 0 and theta < -wp.float64(0.5) * pi
    if near_zero or near_negative_pi:
        tol = wp.float64(_roller_wrap_roundoff(center, normal, radius, prev, left, right, following))
        if near_zero and wp.abs(theta) <= tol:
            theta = wp.float64(0.0)
        elif near_negative_pi and theta + pi <= tol:
            theta = pi
    if turns >= 0:
        period = wp.float64(2.0) * pi
        if theta < wp.float64(0.0):
            theta += period
        theta += period * wp.float64(turns)
    return theta


@wp.kernel
def initialize_tendon_wraps(
    body_q: wp.array[wp.transform],
    tendon_start: wp.array[int],
    guide_type: wp.array[int],
    guide_body: wp.array[int],
    guide_offset: wp.array[wp.vec3],
    guide_axis: wp.array[wp.vec3],
    guide_radius: wp.array[float],
    guide_orientation: wp.array[int],
    guide_flags: wp.array[int],
    initial_wraps: wp.array[int],
    seg_active: wp.array[int],
    seg_guide_l: wp.array[int],
    att_l: wp.array[wp.vec3],
    att_r: wp.array[wp.vec3],
    rest: wp.array[float],
    wrap_angle: wp.array[wp.float64],
    total_cable: wp.array[float],
):
    """Initialize roller winding and free plus wrapped material along each active route."""
    tendon = wp.tid()
    start = tendon_start[tendon] - tendon
    end = tendon_start[tendon + 1] - tendon - 1
    free_length = float(0.0)
    wrapped_length = wp.float64(0.0)
    previous = int(-1)
    for seg in range(start, end):
        if seg_active[seg] == 0:
            continue
        free_length += rest[seg]
        # Consecutive active segments meet at this guide, even across a bypass.
        guide = seg_guide_l[seg]
        if previous >= 0 and guide_type[guide] == int(TendonGuideType.ROLLER) and guide_radius[guide] > 0.0:
            pose = tendon_body_pose(body_q, guide_body[guide])
            theta = _initial_roller_wrap(
                wp.transform_point(pose, guide_offset[guide]),
                wp.transform_vector(pose, guide_axis[guide]),
                guide_radius[guide],
                guide_orientation[guide],
                initial_wraps[guide],
                att_l[previous],
                att_r[previous],
                att_l[seg],
                att_r[seg],
            )
            wrap_angle[guide] = theta
            if (guide_flags[guide] & int(TendonGuideFlags.DYNAMIC)) == 0:
                theta = wp.abs(theta)
            wrapped_length += theta * wp.float64(guide_radius[guide])
        previous = seg
    total_cable[tendon] = float(wp.float64(free_length) + wrapped_length)


@wp.func
def _parallel_circle_tangents(
    center_l: wp.vec3,
    center_r: wp.vec3,
    normal_l: wp.vec3,
    normal_r: wp.vec3,
    radius_l: float,
    radius_r: float,
    orient_l: int,
    orient_r: int,
):
    """Return parallel-axis tangents, or seeds for tilted axes.

    Status is exact 1, missing parallel tangent -1, or needs iteration 0.
    """
    delta = center_r - center_l
    distance = wp.length(delta)
    length_l = wp.length(normal_l)
    length_r = wp.length(normal_r)
    if (
        not wp.isfinite(distance)
        or not wp.isfinite(length_l)
        or not wp.isfinite(length_r)
        or length_l <= 1.0e-8
        or length_r <= 1.0e-8
    ):
        return center_l, center_r, int(-1)
    n_l = normal_l / length_l
    n_r = normal_r / length_r
    alignment = wp.dot(n_l, n_r)
    parallel = wp.length_sq(wp.cross(n_l, n_r)) <= 1.0e-12

    # Axial separation does not affect the projected common tangent.
    delta = delta - wp.dot(delta, n_l) * n_l
    distance = wp.length(delta)

    side = float(-1.0)
    if float(orient_l * orient_r) * alignment > 0.0:
        side = 1.0
    radius_delta = radius_l - side * radius_r
    if distance <= wp.abs(radius_delta):
        if parallel:
            return center_l, center_r, int(-1)
        return center_l, center_r, int(0)

    along = delta / distance
    h = radius_delta / distance
    radial = h * along - float(orient_l) * wp.sqrt(wp.max(0.0, 1.0 - h * h)) * wp.cross(n_l, along)
    radial_r = radial - wp.dot(radial, n_r) * n_r
    length_r = wp.length(radial_r)
    if length_r <= 1.0e-8:
        return center_l, center_r, int(0)
    status = int(0)
    if parallel:
        status = 1
    return center_l + radius_l * radial, center_r + side * radius_r * radial_r / length_r, status


@wp.func
def signed_arc_length(
    old_pt: wp.vec3,
    new_pt: wp.vec3,
    center: wp.vec3,
    radius: float,
    plane_normal: wp.vec3,
    orientation: int,
) -> float:
    """Signed arc length from old_pt to new_pt on a circular rolling guide."""
    r_old = old_pt - center
    r_new = new_pt - center
    r_old = r_old - wp.dot(r_old, plane_normal) * plane_normal
    r_new = r_new - wp.dot(r_new, plane_normal) * plane_normal
    min_radius = 1.0e-8 * radius
    if (
        wp.length_sq(r_old) <= min_radius * min_radius
        or wp.length_sq(r_new) <= min_radius * min_radius
        or radius <= 0.0
    ):
        return 0.0

    # The radial lengths cancel in atan2. Using the chord in the cross
    # product avoids subtracting nearly equal products for small rotations.
    chord = r_new - r_old
    cross_val = wp.dot(wp.cross(chord, r_old), plane_normal)
    dot_val = wp.dot(r_old, r_new)
    angle = wp.atan2(cross_val, dot_val)
    return angle * radius * float(orientation)


@wp.func
def oriented_wrap_arc_length(
    pt_left: wp.vec3,
    pt_right: wp.vec3,
    center: wp.vec3,
    radius: float,
    plane_normal: wp.vec3,
    orientation: int,
) -> float:
    """Measure the signed wrapped material between a roller's two tangent points."""
    r_left = pt_left - center
    r_right = pt_right - center
    r_left = r_left - wp.dot(r_left, plane_normal) * plane_normal
    r_right = r_right - wp.dot(r_right, plane_normal) * plane_normal
    len_left = wp.length(r_left)
    len_right = wp.length(r_right)
    if radius <= 0.0 or wp.min(len_left, len_right) <= 1.0e-8 * radius:
        return 0.0

    u_left = r_left / len_left
    u_right = r_right / len_right
    theta = wp.atan2(wp.dot(wp.cross(u_left, u_right), plane_normal), wp.dot(u_left, u_right))
    return theta * float(orientation) * radius


@wp.kernel
def snapshot_tendon_guide_active(
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    tendon_guide_flags: wp.array[int],
):
    """Snapshot dynamic state while preserving fixed route ownership."""
    guide_idx = wp.tid()
    if (tendon_guide_flags[guide_idx] & int(TendonGuideFlags.DYNAMIC)) != 0:
        tendon_guide_active_step[guide_idx] = tendon_guide_active[guide_idx]
    else:
        tendon_guide_active[guide_idx] = True
        tendon_guide_active_step[guide_idx] = True


@wp.kernel(module="unique", enable_backward=False)
def reset_tendon_state_array(
    entity_world: wp.array[int],
    world_mask: wp.array[wp.bool],
    world_count: int,
    initial: wp.array[Any],
    current: wp.array[Any],
):
    """Restore selected rows of one mutable tendon-state array."""
    index = wp.tid()
    if reset_world_selected(entity_world[index], world_mask, world_count):
        current[index] = initial[index]


@wp.kernel
def load_tendon_history(
    tendon_start: wp.array[int],
    guide_tendon: wp.array[int],
    initialized: wp.array[wp.bool],
    rest: wp.array[float],
    left: wp.array[wp.vec3],
    right: wp.array[wp.vec3],
    active: wp.array[wp.bool],
    angle: wp.array[wp.float64],
    failure: wp.array[wp.vec2i],
    initial_rest: wp.array[float],
    initial_left: wp.array[wp.vec3],
    initial_right: wp.array[wp.vec3],
    initial_active: wp.array[wp.bool],
    initial_angle: wp.array[wp.float64],
    initial_failure: wp.array[wp.vec2i],
    out_rest: wp.array[float],
    out_left: wp.array[wp.vec3],
    out_right: wp.array[wp.vec3],
    out_active: wp.array[wp.bool],
    out_angle: wp.array[wp.float64],
    out_failure: wp.array[wp.vec2i],
    angle_step: wp.array[wp.float64],
):
    """Load a trajectory's history, seeding newly created states from the authored route."""
    guide = wp.tid()
    tendon = guide_tendon[guide]
    ready = initialized[tendon]
    out_active[guide] = active[guide] if ready else initial_active[guide]
    out_angle[guide] = angle[guide] if ready else initial_angle[guide]
    angle_step[guide] = out_angle[guide]
    if guide == tendon_start[tendon]:
        out_failure[tendon] = failure[tendon] if ready else initial_failure[tendon]
    if guide < tendon_start[tendon + 1] - 1:
        seg = guide - tendon
        out_rest[seg] = rest[seg] if ready else initial_rest[seg]
        out_left[seg] = left[seg] if ready else initial_left[seg]
        out_right[seg] = right[seg] if ready else initial_right[seg]


@wp.kernel
def save_tendon_history(
    tendon_start: wp.array[int],
    guide_tendon: wp.array[int],
    rest: wp.array[float],
    left: wp.array[wp.vec3],
    right: wp.array[wp.vec3],
    active: wp.array[wp.bool],
    angle: wp.array[wp.float64],
    failure: wp.array[wp.vec2i],
    out_rest: wp.array[float],
    out_left: wp.array[wp.vec3],
    out_right: wp.array[wp.vec3],
    out_active: wp.array[wp.bool],
    out_angle: wp.array[wp.float64],
    out_failure: wp.array[wp.vec2i],
    initialized: wp.array[wp.bool],
):
    """Store accepted material and routing history without exporting solver scratch."""
    guide = wp.tid()
    tendon = guide_tendon[guide]
    out_active[guide] = active[guide]
    out_angle[guide] = angle[guide]
    if guide == tendon_start[tendon]:
        initialized[tendon] = True
        out_failure[tendon] = failure[tendon]
    if guide < tendon_start[tendon + 1] - 1:
        seg = guide - tendon
        out_rest[seg] = rest[seg]
        out_left[seg] = left[seg]
        out_right[seg] = right[seg]


@wp.kernel
def mark_tendon_initialized(
    tendon_world: wp.array[int],
    world_mask: wp.array[wp.bool],
    world_count: int,
    initialized: wp.array[wp.bool],
):
    """Mark only reset-selected tendon histories as initialized."""
    tendon = wp.tid()
    if reset_world_selected(tendon_world[tendon], world_mask, world_count):
        initialized[tendon] = True


@wp.kernel
def mark_tendon_rebaseline_worlds(
    world_mask: wp.array[wp.bool],
    rebaseline_world_mask: wp.array[wp.bool],
):
    """Mark reset-selected worlds for tendon geometry rebaselining."""
    world = wp.tid()
    if world_mask[world]:
        rebaseline_world_mask[world] = True


@wp.kernel
def update_tendon_guide_active(
    body_q: wp.array[wp.transform],
    tendon_start: wp.array[int],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_flags: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_orientation: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    tendon_activation_tol: float,
    initial_wraps: wp.array[int],
    accepted_active: wp.array[bool],
    accepted_wrap: wp.array[wp.float64],
    step_left: wp.array[wp.vec3],
    step_right: wp.array[wp.vec3],
    initialize: int,
    tendon_guide_active: wp.array[bool],
):
    """Update dynamic rolling guides from oriented distance to their bypass span."""
    tendon_id = wp.tid()
    guide_start = tendon_start[tendon_id]
    guide_end = tendon_start[tendon_id + 1]

    for guide_idx in range(guide_start + 1, guide_end - 1):
        if tendon_guide_type[guide_idx] != int(TendonGuideType.ROLLER):
            continue
        if (tendon_guide_flags[guide_idx] & int(TendonGuideFlags.DYNAMIC)) == 0 or tendon_guide_radius[
            guide_idx
        ] <= 0.0:
            continue

        # An explicitly threaded roller starts engaged even if the direct path misses it.
        if initialize != 0 and initial_wraps[guide_idx] >= 0:
            tendon_guide_active[guide_idx] = True
            continue
        # With less than half a turn of motion per tangent, one substep cannot unwind
        # more than a full turn. No bypass geometry is needed in this case.
        if initialize == 0 and accepted_active[guide_idx] and accepted_wrap[guide_idx] >= wp.float64(6.283185307179586):
            continue

        prev_guide = guide_idx - 1
        next_guide = guide_idx + 1

        prev_pose = tendon_body_pose(body_q, tendon_guide_body[prev_guide])
        next_pose = tendon_body_pose(body_q, tendon_guide_body[next_guide])
        candidate_pose = tendon_body_pose(body_q, tendon_guide_body[guide_idx])
        prev_center = wp.transform_point(prev_pose, tendon_guide_offset[prev_guide])
        next_center = wp.transform_point(next_pose, tendon_guide_offset[next_guide])
        candidate_center = wp.transform_point(candidate_pose, tendon_guide_offset[guide_idx])

        prev_rolling = (
            tendon_guide_type[prev_guide] == int(TendonGuideType.ROLLER)
            and tendon_guide_active[prev_guide]
            and tendon_guide_radius[prev_guide] > 0.0
        )
        next_rolling = (
            tendon_guide_type[next_guide] == int(TendonGuideType.ROLLER)
            and tendon_guide_active[next_guide]
            and tendon_guide_radius[next_guide] > 0.0
        )

        bypass_l = prev_center
        bypass_r = next_center
        bypass_step = float(0.0)
        if prev_rolling and next_rolling:
            prev_normal = wp.transform_vector(prev_pose, tendon_guide_axis[prev_guide])
            next_normal = wp.transform_vector(next_pose, tendon_guide_axis[next_guide])
            bypass_l, bypass_r, tangent_status = _parallel_circle_tangents(
                prev_center,
                next_center,
                prev_normal,
                next_normal,
                tendon_guide_radius[prev_guide],
                tendon_guide_radius[next_guide],
                tendon_guide_orientation[prev_guide],
                tendon_guide_orientation[next_guide],
            )
            if tangent_status < 0:
                continue
            if tangent_status == 0:
                for _iter in range(10):
                    previous_l = bypass_l
                    previous_r = bypass_r
                    bypass_r = tangent_point_circle(
                        bypass_l,
                        next_center,
                        tendon_guide_radius[next_guide],
                        next_normal,
                        tendon_guide_orientation[next_guide],
                    )
                    bypass_l = tangent_point_circle(
                        bypass_r,
                        prev_center,
                        tendon_guide_radius[prev_guide],
                        prev_normal,
                        -tendon_guide_orientation[prev_guide],
                    )
                    bypass_step = wp.length(bypass_l - previous_l) + wp.length(bypass_r - previous_r)
        elif prev_rolling:
            prev_normal = wp.transform_vector(prev_pose, tendon_guide_axis[prev_guide])
            delta = next_center - prev_center
            projected = delta - wp.dot(delta, prev_normal) * prev_normal
            if wp.length(projected) <= tendon_guide_radius[prev_guide]:
                continue
            bypass_l = tangent_point_circle(
                next_center,
                prev_center,
                tendon_guide_radius[prev_guide],
                prev_normal,
                -tendon_guide_orientation[prev_guide],
            )
        elif next_rolling:
            next_normal = wp.transform_vector(next_pose, tendon_guide_axis[next_guide])
            delta = prev_center - next_center
            projected = delta - wp.dot(delta, next_normal) * next_normal
            if wp.length(projected) <= tendon_guide_radius[next_guide]:
                continue
            bypass_r = tangent_point_circle(
                prev_center,
                next_center,
                tendon_guide_radius[next_guide],
                next_normal,
                tendon_guide_orientation[next_guide],
            )

        # Routing is defined in the candidate's cable plane. Projecting the
        # bypass span makes the test independent of harmless out-of-plane drift.
        normal = wp.transform_vector(candidate_pose, tendon_guide_axis[guide_idx])
        normal_length = wp.length(normal)
        if normal_length <= 1.0e-8:
            continue
        normal = normal / normal_length
        span = bypass_r - bypass_l
        candidate_offset = candidate_center - bypass_l
        span = span - wp.dot(span, normal) * normal
        candidate_offset = candidate_offset - wp.dot(candidate_offset, normal) * normal
        span_length_sq = wp.dot(span, span)
        # An undefined or unconverged bypass cannot decide a topology change.
        if not wp.isfinite(span_length_sq) or span_length_sq <= 1.0e-12:
            continue
        bypass_tol = 1.0e-5 * wp.length(next_center - prev_center) + 2.0 * _position_roundoff(bypass_l, bypass_r)
        if not wp.isfinite(bypass_step) or bypass_step > bypass_tol:
            wp.printf(
                "WARNING: Tendon %d dynamic ROLLER guide %d bypass tangent did not converge; "
                "keeping previous activation state.\n",
                tendon_id,
                guide_idx,
            )
            continue
        active = False
        if span_length_sq > 1.0e-12:
            alpha = wp.dot(candidate_offset, span) / span_length_sq
            closest_offset = alpha * span
            span_normal = wp.cross(normal, span) / wp.sqrt(span_length_sq)
            # Orient the signed distance so it is positive on the inactive side.
            distance = wp.dot(candidate_offset - closest_offset, span_normal)
            if not wp.isfinite(alpha) or not wp.isfinite(distance):
                continue
            if tendon_guide_orientation[guide_idx] <= 0:
                distance = -distance
            activation_radius = tendon_guide_radius[guide_idx]
            if not tendon_guide_active[guide_idx]:
                activation_radius = activation_radius * (1.0 - tendon_activation_tol)
            if alpha > 0.0 and alpha < 1.0 and distance <= activation_radius:
                active = True
        if not active and initialize == 0 and accepted_active[guide_idx]:
            # A prescribed pose may already differ from the accepted contacts. Test
            # whether the two legs have actually unwound, even when the bypass is clear.
            left = guide_idx - tendon_id - 1
            right = left + 1
            kind = int(TendonGuideType.ROLLER)
            radius = tendon_guide_radius[guide_idx]
            orientation = tendon_guide_orientation[guide_idx]
            old_in = wp.transform_point(candidate_pose, step_right[left])
            old_out = wp.transform_point(candidate_pose, step_left[right])
            prev_point, new_in = _tendon_segment_attachment_points(
                prev_center,
                candidate_center,
                wp.transform_vector(prev_pose, tendon_guide_axis[prev_guide]),
                normal,
                tendon_guide_type[prev_guide],
                kind,
                tendon_guide_radius[prev_guide],
                radius,
                tendon_guide_orientation[prev_guide],
                orientation,
                wp.transform_point(prev_pose, step_left[left]),
                old_in,
            )
            new_out, next_point = _tendon_segment_attachment_points(
                candidate_center,
                next_center,
                normal,
                wp.transform_vector(next_pose, tendon_guide_axis[next_guide]),
                kind,
                tendon_guide_type[next_guide],
                radius,
                tendon_guide_radius[next_guide],
                orientation,
                tendon_guide_orientation[next_guide],
                old_out,
                wp.transform_point(next_pose, step_right[right]),
            )
            arc_delta = signed_arc_length(old_in, new_in, candidate_center, radius, normal, orientation)
            arc_delta -= signed_arc_length(old_out, new_out, candidate_center, radius, normal, orientation)
            angle = accepted_wrap[guide_idx] + wp.float64(arc_delta / radius)
            tolerance = _roller_wrap_roundoff(candidate_center, normal, radius, prev_point, new_in, new_out, next_point)
            active = angle > wp.float64(tolerance)
        tendon_guide_active[guide_idx] = active


@wp.func
def _tendon_segment_length_rate_from_twists(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    guide_l: int,
    guide_r: int,
    x_l: wp.vec3,
    x_r: wp.vec3,
    velocity_l: wp.vec3,
    velocity_r: wp.vec3,
    omega_l: wp.vec3,
    omega_r: wp.vec3,
):
    """Return free-span length rate from endpoint body twists."""
    diff = x_r - x_l
    length = wp.length(diff)
    if length <= 1.0e-8:
        return 0.0

    direction = diff / length
    body_l = tendon_guide_body[guide_l]
    body_r = tendon_guide_body[guide_r]
    pose_l = tendon_body_pose(body_q, body_l)
    pose_r = tendon_body_pose(body_q, body_r)
    world_com_l = wp.vec3(0.0)
    world_com_r = wp.vec3(0.0)
    if body_l >= 0:
        world_com_l = wp.transform_point(pose_l, body_com[body_l])
    if body_r >= 0:
        world_com_r = wp.transform_point(pose_r, body_com[body_r])

    linear_l = -direction
    linear_r = direction
    angular_l = -wp.cross(x_l - world_com_l, direction)
    angular_r = wp.cross(x_r - world_com_r, direction)

    # Rolling contact does not transmit spin about the roller axis.
    if tendon_guide_type[guide_l] == int(TendonGuideType.ROLLER):
        center_l = wp.transform_point(pose_l, tendon_guide_offset[guide_l])
        normal_l = wp.transform_vector(pose_l, tendon_guide_axis[guide_l])
        radial_l = x_l - center_l
        angular_l = angular_l - wp.dot(wp.cross(radial_l, linear_l), normal_l) * normal_l
    if tendon_guide_type[guide_r] == int(TendonGuideType.ROLLER):
        center_r = wp.transform_point(pose_r, tendon_guide_offset[guide_r])
        normal_r = wp.transform_vector(pose_r, tendon_guide_axis[guide_r])
        radial_r = x_r - center_r
        angular_r = angular_r - wp.dot(wp.cross(radial_r, linear_r), normal_r) * normal_r

    return (
        wp.dot(linear_l, velocity_l)
        + wp.dot(linear_r, velocity_r)
        + wp.dot(angular_l, omega_l)
        + wp.dot(angular_r, omega_r)
    )


@wp.func
def tendon_segment_length_rate(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    guide_l: int,
    guide_r: int,
    x_l: wp.vec3,
    x_r: wp.vec3,
):
    """Return the free-span length rate used by the stretch constraint."""
    body_l = tendon_guide_body[guide_l]
    body_r = tendon_guide_body[guide_r]
    twist_l = wp.spatial_vector()
    twist_r = wp.spatial_vector()
    if body_l >= 0:
        twist_l = body_qd[body_l]
    if body_r >= 0:
        twist_r = body_qd[body_r]
    return _tendon_segment_length_rate_from_twists(
        body_q,
        body_com,
        tendon_guide_body,
        tendon_guide_type,
        tendon_guide_offset,
        tendon_guide_axis,
        guide_l,
        guide_r,
        x_l,
        x_r,
        wp.spatial_top(twist_l),
        wp.spatial_top(twist_r),
        wp.spatial_bottom(twist_l),
        wp.spatial_bottom(twist_r),
    )


@wp.func
def tendon_segment_length_rate_from_poses(
    dt: float,
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    guide_l: int,
    guide_r: int,
    x_l_local: wp.vec3,
    x_r_local: wp.vec3,
    x_l: wp.vec3,
    x_r: wp.vec3,
):
    """Return free-span length rate from the current and previous body poses."""
    body_l = tendon_guide_body[guide_l]
    body_r = tendon_guide_body[guide_r]
    pose_l = tendon_body_pose(body_q, body_l)
    pose_r = tendon_body_pose(body_q, body_r)
    pose_l_prev = tendon_body_pose(body_q_prev, body_l)
    pose_r_prev = tendon_body_pose(body_q_prev, body_r)
    # Preserve VBD's discrete damping except where rolling contact requires removing roller-axis spin.
    if tendon_guide_type[guide_l] != int(TendonGuideType.ROLLER) and tendon_guide_type[guide_r] != int(
        TendonGuideType.ROLLER
    ):
        x_l_prev = wp.transform_point(pose_l_prev, x_l_local)
        x_r_prev = wp.transform_point(pose_r_prev, x_r_local)
        return (wp.length(x_r - x_l) - wp.length(x_r_prev - x_l_prev)) / dt

    com_l = wp.vec3(0.0)
    com_r = wp.vec3(0.0)
    if body_l >= 0:
        com_l = body_com[body_l]
    if body_r >= 0:
        com_r = body_com[body_r]
    world_com_l = wp.transform_point(pose_l, com_l)
    world_com_r = wp.transform_point(pose_r, com_r)
    world_com_l_prev = wp.transform_point(pose_l_prev, com_l)
    world_com_r_prev = wp.transform_point(pose_r_prev, com_r)
    velocity_l = (world_com_l - world_com_l_prev) / dt
    velocity_r = (world_com_r - world_com_r_prev) / dt
    omega_l = quat_velocity(
        wp.transform_get_rotation(pose_l),
        wp.transform_get_rotation(pose_l_prev),
        dt,
    )
    omega_r = quat_velocity(
        wp.transform_get_rotation(pose_r),
        wp.transform_get_rotation(pose_r_prev),
        dt,
    )
    return _tendon_segment_length_rate_from_twists(
        body_q,
        body_com,
        tendon_guide_body,
        tendon_guide_type,
        tendon_guide_offset,
        tendon_guide_axis,
        guide_l,
        guide_r,
        x_l,
        x_r,
        velocity_l,
        velocity_r,
        omega_l,
        omega_r,
    )


@wp.kernel
def prepare_tendon_route(
    tendon_start: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_flags: wp.array[int],
    tendon_guide_radius: wp.array[float],
    seg_authored_rest_length: wp.array[float],
    seg_rest_length_step: wp.array[float],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    tendon_guide_route_rest_length: wp.array[float],
    accepted_wrap: wp.array[wp.float64],
    initialize: int,
    compliance_floor: float,
    # inputs/outputs
    step_right: wp.array[wp.vec3],
    # outputs
    seg_route_rest_length: wp.array[float],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_active_compliance: wp.array[float],
    seg_active_damping: wp.array[float],
):
    """Build the active segment route held fixed during one solver step."""
    tendon_id = wp.tid()
    guide_start = tendon_start[tendon_id]
    guide_end = tendon_start[tendon_id + 1]
    num_guides = guide_end - guide_start
    num_segs = num_guides - 1
    if num_segs < 1:
        return

    seg_offset = guide_start - tendon_id
    min_rest = 1.0e-6

    for s in range(num_segs):
        seg = seg_offset + s
        seg_active[seg] = 1
        seg_active_guide_l[seg] = guide_start + s
        seg_active_guide_r[seg] = guide_start + s + 1
        seg_active_compliance[seg] = compliance_floor
        seg_active_damping[seg] = 0.0
        seg_route_rest_length[seg] = seg_rest_length_step[seg]

    tendon_guide_active[guide_start] = True
    tendon_guide_active[guide_end - 1] = True

    for i in range(1, num_guides - 1):
        guide_idx = guide_start + i
        if (tendon_guide_flags[guide_idx] & int(TendonGuideFlags.DYNAMIC)) == 0:
            tendon_guide_active[guide_idx] = True
            tendon_guide_active_step[guide_idx] = True
        if tendon_guide_type[guide_idx] != int(TendonGuideType.ROLLER):
            continue
        # The endpoint beyond a detachable guide moves between two segment slots.
        # Carry its previous tangent once when the topology changes.
        if tendon_guide_active[guide_idx] != tendon_guide_active_step[guide_idx]:
            left = seg_offset + i - 1
            if tendon_guide_active[guide_idx]:
                step_right[left + 1] = step_right[left]
            else:
                step_right[left] = step_right[left + 1]
        if tendon_guide_active[guide_idx]:
            continue

        seg_left = seg_offset + i - 1
        seg_right = seg_left + 1
        prev_guide = guide_idx - 1
        next_guide = guide_idx + 1

        seg_active[seg_left] = 1
        seg_active[seg_right] = 0
        seg_active_guide_l[seg_left] = prev_guide
        seg_active_guide_r[seg_left] = next_guide
        seg_active_compliance[seg_left] = compliance_floor

        merged_rest = seg_rest_length_step[seg_left]
        if tendon_guide_active_step[guide_idx]:
            merged_rest = (
                seg_rest_length_step[seg_left]
                + seg_rest_length_step[seg_right]
                + float(accepted_wrap[guide_idx]) * tendon_guide_radius[guide_idx]
            )
        elif initialize != 0:
            merged_rest = seg_rest_length_step[seg_left] + seg_rest_length_step[seg_right]
            auto_left = seg_authored_rest_length[seg_left] < 0.0
            auto_right = seg_authored_rest_length[seg_right] < 0.0
            if auto_left or auto_right:
                # Automatic material fills the unresolved part of the initial bypass.
                merged_rest = wp.max(merged_rest, tendon_guide_route_rest_length[guide_idx])
        elif merged_rest <= 0.0:
            merged_rest = tendon_guide_route_rest_length[guide_idx]

        seg_route_rest_length[seg_left] = wp.max(merged_rest, min_rest)
        seg_route_rest_length[seg_right] = min_rest


@wp.func
def _tendon_segment_attachment_points(
    center_l: wp.vec3,
    center_r: wp.vec3,
    normal_l: wp.vec3,
    normal_r: wp.vec3,
    type_l: int,
    type_r: int,
    radius_l: float,
    radius_r: float,
    orient_l: int,
    orient_r: int,
    seed_al: wp.vec3,
    seed_ar: wp.vec3,
):
    """Compute one active free span's tangent points."""
    new_al = center_l
    new_ar = center_r
    both_rolling = (type_l == int(TendonGuideType.ROLLER)) and (type_r == int(TendonGuideType.ROLLER))

    if both_rolling and radius_l > 0.0 and radius_r > 0.0:
        tangent_l, tangent_r, tangent_status = _parallel_circle_tangents(
            center_l, center_r, normal_l, normal_r, radius_l, radius_r, orient_l, orient_r
        )
        if tangent_status > 0:
            return tangent_l, tangent_r
        new_al = seed_al
        new_ar = seed_ar
        # The parallel solution is a better initial guess than the centers for
        # nearby tilted circles. Preserve existing attachment history otherwise.
        if tangent_status == 0 and (wp.length_sq(seed_al - center_l) == 0.0 or wp.length_sq(seed_ar - center_r) == 0.0):
            new_al = tangent_l
            new_ar = tangent_r
        # Keep accepted attachments through a temporarily impossible tangent.
        # This preserves history, not physical validity; the accepted-pose
        # diagnostic reports the missing tangent. Center seeds are not history.
        if tangent_status < 0:
            radial_l = seed_al - center_l
            radial_r = seed_ar - center_r
            if (
                wp.abs(wp.dot(radial_l, normal_l)) <= 1.0e-3 * radius_l
                and wp.abs(wp.dot(radial_r, normal_r)) <= 1.0e-3 * radius_r
                and wp.abs(wp.length(radial_l) - radius_l) <= 1.0e-3 * radius_l
                and wp.abs(wp.length(radial_r) - radius_r) <= 1.0e-3 * radius_r
            ):
                return new_al, new_ar
        for _iter in range(10):
            previous_al = new_al
            previous_ar = new_ar
            new_ar = tangent_point_circle(new_al, center_r, radius_r, normal_r, orient_r)
            new_al = tangent_point_circle(new_ar, center_l, radius_l, normal_l, -orient_l)
            tangent_delta_sq = wp.length_sq(new_al - previous_al) + wp.length_sq(new_ar - previous_ar)
            if tangent_delta_sq == 0.0:
                break
    elif type_l == int(TendonGuideType.ROLLER) and radius_l > 0.0:
        new_ar = center_r
        new_al = tangent_point_circle(center_r, center_l, radius_l, normal_l, -orient_l)
    elif type_r == int(TendonGuideType.ROLLER) and radius_r > 0.0:
        new_al = center_l
        new_ar = tangent_point_circle(center_l, center_r, radius_r, normal_r, orient_r)

    return new_al, new_ar


@wp.func
def _tendon_start_pose(
    body_q: wp.array[wp.transform],
    body: int,
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_flags: wp.array[int],
    kinematic_dt: float,
) -> wp.transform:
    pose = tendon_body_pose(body_q, body)
    if kinematic_dt == 0.0 or body < 0:
        return pose
    if not (body_flags[body] & int(BodyFlags.KINEMATIC)):
        return pose
    # XPBD receives the prescribed end pose and world-space COM twist.
    # Rewind the body before finding tangents so only straight-segment
    # elongation, rather than a change in the wrap arc, enters damping.
    twist = body_qd[body]
    origin = wp.transform_get_translation(pose) - kinematic_dt * wp.spatial_top(twist)
    rot = wp.transform_get_rotation(pose)
    omega = wp.spatial_bottom(twist)
    speed = wp.length(omega)
    if speed > 0.0:
        prev_rot = wp.quat_from_axis_angle(omega / speed, -kinematic_dt * speed) * rot
        com = body_com[body]
        origin += wp.quat_rotate(rot, com) - wp.quat_rotate(prev_rot, com)
        rot = prev_rot
    return wp.transform(origin, rot)


@wp.kernel
def update_tendon_attachments(
    body_q: wp.array[wp.transform],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_orientation: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    apply_rolling_transfer: int,
    kinematic_dt: float,
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_flags: wp.array[int],
    # inputs/outputs
    seg_attachment_l_local_step: wp.array[wp.vec3],
    seg_attachment_r_local_step: wp.array[wp.vec3],
    # outputs
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_attachment_l_local: wp.array[wp.vec3],
    seg_attachment_r_local: wp.array[wp.vec3],
    seg_rolling_delta_l: wp.array[float],
    seg_rolling_delta_r: wp.array[float],
    seg_length: wp.array[float],
):
    """Update one active free span's tangent geometry."""
    seg = wp.tid()
    seg_rolling_delta_l[seg] = 0.0
    seg_rolling_delta_r[seg] = 0.0
    if seg_active[seg] == 0:
        seg_attachment_l[seg] = wp.vec3(0.0, 0.0, 0.0)
        seg_attachment_r[seg] = wp.vec3(0.0, 0.0, 0.0)
        seg_attachment_l_local[seg] = wp.vec3(0.0, 0.0, 0.0)
        seg_attachment_r_local[seg] = wp.vec3(0.0, 0.0, 0.0)
        seg_length[seg] = 0.0
        return

    guide_l = seg_active_guide_l[seg]
    guide_r = seg_active_guide_r[seg]

    body_l = tendon_guide_body[guide_l]
    body_r = tendon_guide_body[guide_r]
    type_l = tendon_guide_type[guide_l]
    type_r = tendon_guide_type[guide_r]
    radius_l = tendon_guide_radius[guide_l]
    radius_r = tendon_guide_radius[guide_r]
    orient_l = tendon_guide_orientation[guide_l]
    orient_r = tendon_guide_orientation[guide_r]
    offset_l = tendon_guide_offset[guide_l]
    offset_r = tendon_guide_offset[guide_r]
    axis_l = tendon_guide_axis[guide_l]
    axis_r = tendon_guide_axis[guide_r]

    pose_l = _tendon_start_pose(body_q, body_l, body_qd, body_com, body_flags, kinematic_dt)
    pose_r = _tendon_start_pose(body_q, body_r, body_qd, body_com, body_flags, kinematic_dt)
    center_l = wp.transform_point(pose_l, offset_l)
    center_r = wp.transform_point(pose_r, offset_r)
    normal_l = wp.transform_vector(pose_l, axis_l)
    normal_r = wp.transform_vector(pose_r, axis_r)

    seed_al = wp.transform_point(pose_l, seg_attachment_l_local[seg])
    seed_ar = wp.transform_point(pose_r, seg_attachment_r_local[seg])
    new_al, new_ar = _tendon_segment_attachment_points(
        center_l,
        center_r,
        normal_l,
        normal_r,
        type_l,
        type_r,
        radius_l,
        radius_r,
        orient_l,
        orient_r,
        seed_al,
        seed_ar,
    )
    new_al_local = wp.transform_point(wp.transform_inverse(pose_l), new_al)
    new_ar_local = wp.transform_point(wp.transform_inverse(pose_r), new_ar)

    if apply_rolling_transfer != 0:
        # Compare the exact local points stored between steps so transfer
        # telescopes. A world/local/world round trip otherwise books float32
        # coordinate error as repeated material transfer on a stationary roller.
        if type_l == int(TendonGuideType.ROLLER) and radius_l > 0.0:
            seg_rolling_delta_l[seg] = signed_arc_length(
                seg_attachment_l_local_step[seg], new_al_local, offset_l, radius_l, axis_l, orient_l
            )

        if type_r == int(TendonGuideType.ROLLER) and radius_r > 0.0:
            seg_rolling_delta_r[seg] = -signed_arc_length(
                seg_attachment_r_local_step[seg], new_ar_local, offset_r, radius_r, axis_r, orient_r
            )
    else:
        # Fresh contact has no previous tangent. Start tracking at the engagement pose.
        if tendon_guide_active[guide_l] and not tendon_guide_active_step[guide_l]:
            seg_attachment_l_local_step[seg] = new_al_local
        if tendon_guide_active[guide_r] and not tendon_guide_active_step[guide_r]:
            seg_attachment_r_local_step[seg] = new_ar_local

    seg_attachment_l[seg] = new_al
    seg_attachment_r[seg] = new_ar
    seg_attachment_l_local[seg] = new_al_local
    seg_attachment_r_local[seg] = new_ar_local
    seg_length[seg] = wp.length(new_ar - new_al)


@wp.kernel
def rebaseline_tendon_attachments(
    body_q: wp.array[wp.transform],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_orientation: wp.array[int],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_world: wp.array[int],
    rebaseline_world_mask: wp.array[wp.bool],
    world_count: int,
    # inputs/outputs
    seg_attachment_l_local: wp.array[wp.vec3],
    seg_attachment_r_local: wp.array[wp.vec3],
    seg_attachment_l_local_step: wp.array[wp.vec3],
    seg_attachment_r_local_step: wp.array[wp.vec3],
    # outputs
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_rolling_delta_l: wp.array[float],
    seg_rolling_delta_r: wp.array[float],
    seg_length: wp.array[float],
):
    """Rebaseline reset-selected tangent history from the accepted pose."""
    seg = wp.tid()
    if not reset_world_selected(seg_world[seg], rebaseline_world_mask, world_count):
        return

    seg_rolling_delta_l[seg] = 0.0
    seg_rolling_delta_r[seg] = 0.0
    if seg_active[seg] == 0:
        zero = wp.vec3(0.0, 0.0, 0.0)
        seg_attachment_l[seg] = zero
        seg_attachment_r[seg] = zero
        seg_attachment_l_local[seg] = zero
        seg_attachment_r_local[seg] = zero
        seg_attachment_l_local_step[seg] = zero
        seg_attachment_r_local_step[seg] = zero
        seg_length[seg] = 0.0
        return

    guide_l = seg_active_guide_l[seg]
    guide_r = seg_active_guide_r[seg]
    body_l = tendon_guide_body[guide_l]
    body_r = tendon_guide_body[guide_r]
    pose_l = tendon_body_pose(body_q, body_l)
    pose_r = tendon_body_pose(body_q, body_r)
    center_l = wp.transform_point(pose_l, tendon_guide_offset[guide_l])
    center_r = wp.transform_point(pose_r, tendon_guide_offset[guide_r])
    normal_l = wp.transform_vector(pose_l, tendon_guide_axis[guide_l])
    normal_r = wp.transform_vector(pose_r, tendon_guide_axis[guide_r])
    seed_al = wp.transform_point(pose_l, seg_attachment_l_local[seg])
    seed_ar = wp.transform_point(pose_r, seg_attachment_r_local[seg])
    new_al, new_ar = _tendon_segment_attachment_points(
        center_l,
        center_r,
        normal_l,
        normal_r,
        tendon_guide_type[guide_l],
        tendon_guide_type[guide_r],
        tendon_guide_radius[guide_l],
        tendon_guide_radius[guide_r],
        tendon_guide_orientation[guide_l],
        tendon_guide_orientation[guide_r],
        seed_al,
        seed_ar,
    )
    local_l = wp.transform_point(wp.transform_inverse(pose_l), new_al)
    local_r = wp.transform_point(wp.transform_inverse(pose_r), new_ar)
    seg_attachment_l[seg] = new_al
    seg_attachment_r[seg] = new_ar
    seg_attachment_l_local[seg] = local_l
    seg_attachment_r_local[seg] = local_r
    seg_attachment_l_local_step[seg] = local_l
    seg_attachment_r_local_step[seg] = local_r
    seg_length[seg] = wp.length(new_ar - new_al)


@wp.kernel
def update_tendon_cone_rows(
    body_q: wp.array[wp.transform],
    tendon_start: wp.array[int],
    tendon_guide_tendon: wp.array[int],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_flags: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_orientation: wp.array[int],
    tendon_guide_mu: wp.array[float],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    tendon_guide_active: wp.array[bool],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_length: wp.array[float],
    wrap_at_start: wp.array[wp.float64],
    rolling_r: wp.array[float],
    rolling_l: wp.array[float],
    report_unsupported_wrap: int,
    # outputs
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    tendon_guide_cap_ratio: wp.array[float],
    wrap_angle: wp.array[wp.float64],
):
    """Cache one capstan-cone row's segment pair and tension ratio."""
    guide_idx = wp.tid()
    guide_type = tendon_guide_type[guide_idx]
    guide_is_active = tendon_guide_active[guide_idx]
    is_rolling = guide_type == int(TendonGuideType.ROLLER) and guide_is_active
    is_pinhole = guide_type == int(TendonGuideType.PINHOLE)

    tendon_guide_cone_seg_l[guide_idx] = -1
    tendon_guide_cone_seg_r[guide_idx] = -1
    tendon_guide_cap_ratio[guide_idx] = 1.0

    if not (is_rolling or is_pinhole):
        wrap_angle[guide_idx] = wp.float64(0.0)
        return

    tendon_id = tendon_guide_tendon[guide_idx]
    guide_start = tendon_start[tendon_id]
    guide_end = tendon_start[tendon_id + 1]
    i = guide_idx - guide_start
    num_guides = guide_end - guide_start
    num_segs = num_guides - 1
    if i <= 0 or i >= num_guides - 1:
        return

    seg_offset = guide_start - tendon_id
    seg_adj_left = seg_offset + i - 1
    seg_adj_right = seg_offset + i
    seg_left = int(-1)
    seg_right = int(-1)
    if is_rolling:
        if seg_active[seg_adj_left] != 0 and seg_active[seg_adj_right] != 0:
            seg_left = seg_adj_left
            seg_right = seg_adj_right
        else:
            if seg_active[seg_adj_left] != 0:
                seg_left = seg_adj_left
            elif i > 1:
                previous_seg = seg_adj_left - 1
                if seg_active[previous_seg] != 0 and seg_active_guide_r[previous_seg] == guide_idx:
                    seg_left = previous_seg

            if seg_active[seg_adj_right] != 0:
                seg_right = seg_adj_right
            elif i < num_guides - 2:
                next_seg = seg_adj_right + 1
                if seg_active[next_seg] != 0 and seg_active_guide_l[next_seg] == guide_idx:
                    seg_right = next_seg
    else:
        for probe in range(num_segs):
            left_candidate = i - 1 - probe
            if left_candidate >= 0 and seg_left < 0:
                seg = seg_offset + left_candidate
                if seg_active[seg] != 0:
                    if seg_length[seg] > 1.0e-5:
                        seg_left = seg

            right_candidate = i + probe
            if right_candidate < num_segs and seg_right < 0:
                seg = seg_offset + right_candidate
                if seg_active[seg] != 0:
                    if seg_length[seg] > 1.0e-5:
                        seg_right = seg

    if seg_left < 0 or seg_right < 0:
        return

    if is_rolling and report_unsupported_wrap != 0:
        # Each roller owns the diagnostic for its outgoing roller-to-roller span.
        next_guide = seg_active_guide_r[seg_right]
        if (
            tendon_guide_type[next_guide] == int(TendonGuideType.ROLLER)
            and tendon_guide_radius[guide_idx] > 0.0
            and tendon_guide_radius[next_guide] > 0.0
        ):
            pose_l = tendon_body_pose(body_q, tendon_guide_body[guide_idx])
            pose_r = tendon_body_pose(body_q, tendon_guide_body[next_guide])
            _unused_l, _unused_r, tangent_status = _parallel_circle_tangents(
                wp.transform_point(pose_l, tendon_guide_offset[guide_idx]),
                wp.transform_point(pose_r, tendon_guide_offset[next_guide]),
                wp.transform_vector(pose_l, tendon_guide_axis[guide_idx]),
                wp.transform_vector(pose_r, tendon_guide_axis[next_guide]),
                tendon_guide_radius[guide_idx],
                tendon_guide_radius[next_guide],
                tendon_guide_orientation[guide_idx],
                tendon_guide_orientation[next_guide],
            )
            if tangent_status < 0:
                wp.printf(
                    "ERROR: Tendon %d ROLLER guides %d and %d have no nonzero common tangent "
                    "for the authored winding. Cable rest length and tension may be invalid. "
                    "Correct the guide orientation or route geometry.\n",
                    tendon_id,
                    guide_idx,
                    next_guide,
                )

    is_dynamic = (tendon_guide_flags[guide_idx] & int(TendonGuideFlags.DYNAMIC)) != 0
    roller_theta = float(0.0)
    if is_rolling:
        body = tendon_guide_body[guide_idx]
        pose = tendon_body_pose(body_q, body)
        center = wp.transform_point(pose, tendon_guide_offset[guide_idx])
        normal = wp.transform_vector(pose, tendon_guide_axis[guide_idx])
        r_left = seg_attachment_r[seg_left] - center
        r_right = seg_attachment_l[seg_right] - center
        r_left = r_left - wp.dot(r_left, normal) * normal
        r_right = r_right - wp.dot(r_right, normal) * normal
        len_r_left = wp.length(r_left)
        len_r_right = wp.length(r_right)
        if wp.min(len_r_left, len_r_right) > 1.0e-8 * tendon_guide_radius[guide_idx]:
            u_left = r_left / len_r_left
            u_right = r_right / len_r_right
            signed_wrap_angle = wp.atan2(wp.dot(wp.cross(u_left, u_right), normal), wp.dot(u_left, u_right))
            oriented_wrap_angle = signed_wrap_angle * float(tendon_guide_orientation[guide_idx])
            # Both displacements are measured from the accepted step-start contacts.
            # They select the turn; the actual angle comes from the current tangents.
            period = wp.float64(6.283185307179586)
            prediction = wrap_at_start[guide_idx] - wp.float64(
                (rolling_r[seg_left] + rolling_l[seg_right]) / tendon_guide_radius[guide_idx]
            )
            raw = wp.float64(oriented_wrap_angle)
            turns = wp.floor((prediction - raw) / period + wp.float64(0.5))
            theta_full = raw + turns * period
            wrap_angle[guide_idx] = theta_full
            roller_theta = float(wp.abs(theta_full))
            if report_unsupported_wrap != 0 and theta_full < wp.float64(0.0):
                wrap_tol = _roller_wrap_roundoff(
                    center,
                    normal,
                    tendon_guide_radius[guide_idx],
                    seg_attachment_l[seg_left],
                    seg_attachment_r[seg_left],
                    seg_attachment_l[seg_right],
                    seg_attachment_r[seg_right],
                )
                if theta_full < -wp.float64(wrap_tol) and not is_dynamic:
                    wp.printf(
                        "ERROR: Tendon %d ROLLER guide %d crossed the supported wrap range below zero "
                        "(oriented angle %f deg). Correct the winding or use dynamic routing.\n",
                        tendon_id,
                        guide_idx,
                        float(theta_full) * 180.0 / wp.pi,
                    )
                elif theta_full < -wp.float64(wrap_tol) and wrap_at_start[guide_idx] < -wp.float64(wrap_tol):
                    # A first crossing can detach at the next routing update.
                    wp.printf(
                        "ERROR: Tendon %d dynamic ROLLER guide %d remains engaged with a negative wrap "
                        "(oriented angle %f deg). Check the route geometry and winding.\n",
                        tendon_id,
                        guide_idx,
                        float(theta_full) * 180.0 / wp.pi,
                    )

    guide_first = seg_active_guide_r[seg_left]
    guide_last = seg_active_guide_l[seg_right]
    if guide_last < guide_first:
        tmp_guide = guide_first
        guide_first = guide_last
        guide_last = tmp_guide

    cap_ratio = float(1.0)
    if guide_first == guide_last:
        cone_guide_type = tendon_guide_type[guide_first]
        cone_guide_is_active = tendon_guide_active[guide_first]
        if cone_guide_type == int(TendonGuideType.PINHOLE):
            pin = seg_attachment_r[seg_left]
            u_left = seg_attachment_l[seg_left] - pin
            u_right = seg_attachment_r[seg_right] - pin
            len_ul = wp.length(u_left)
            len_ur = wp.length(u_right)
            theta = 0.0
            if len_ul > 1.0e-8 and len_ur > 1.0e-8:
                incoming = -u_left / len_ul
                outgoing = u_right / len_ur
                theta = wp.atan2(wp.length(wp.cross(incoming, outgoing)), wp.dot(incoming, outgoing))
            cap_ratio = wp.exp(wp.min(wp.max(tendon_guide_mu[guide_first], 0.0) * theta, 20.0))
        elif cone_guide_type == int(TendonGuideType.ROLLER) and cone_guide_is_active:
            cap_ratio = wp.exp(wp.min(wp.max(tendon_guide_mu[guide_first], 0.0) * roller_theta, 20.0))
    else:
        max_mu = float(0.0)
        for guide in range(guide_first, guide_last + 1):
            cone_guide_type = tendon_guide_type[guide]
            cone_guide_is_active = tendon_guide_active[guide]
            if cone_guide_type == int(TendonGuideType.PINHOLE):
                max_mu = wp.max(max_mu, tendon_guide_mu[guide])
            elif cone_guide_type == int(TendonGuideType.ROLLER) and cone_guide_is_active:
                max_mu = wp.max(max_mu, tendon_guide_mu[guide])
        cap_ratio = wp.exp(wp.min(wp.max(max_mu, 0.0) * wp.pi, 20.0))

    tendon_guide_cone_seg_l[guide_idx] = seg_left
    tendon_guide_cone_seg_r[guide_idx] = seg_right
    tendon_guide_cap_ratio[guide_idx] = wp.max(cap_ratio, 1.0)


@wp.func
def _split_free_material(budget: float, length_l: float, length_r: float, min_rest: float):
    free = wp.max(budget, 2.0 * min_rest)
    left = wp.clamp(free * length_l / wp.max(length_l + length_r, 1.0e-8), min_rest, free - min_rest)
    return left, wp.max(min_rest, free - left)


@wp.func
def _split_rigid_wrap(bypass: float, angle: wp.float64, radius: float, length_l: float, length_r: float, floor: float):
    budget = wp.float64(bypass) - angle * wp.float64(radius)
    left, right = _split_free_material(float(budget), length_l, length_r, floor)
    deficit = wp.max(wp.float64(2.0) * wp.float64(floor) - budget, wp.float64(0.0))
    return left, right, float(deficit)


@wp.kernel
def snapshot_tendon_extension(
    body_q: wp.array[wp.transform],
    guide_body: wp.array[int],
    guide_offset: wp.array[wp.vec3],
    guide_axis: wp.array[wp.vec3],
    guide_radius: wp.array[float],
    guide_orientation: wp.array[int],
    guide_active: wp.array[bool],
    guide_active_step: wp.array[bool],
    active: wp.array[int],
    guides_l: wp.array[int],
    guides_r: wp.array[int],
    rest: wp.array[float],
    point_l: wp.array[wp.vec3],
    point_r: wp.array[wp.vec3],
    length: wp.array[float],
    kinematic_dt: float,
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_flags: wp.array[int],
    guide_flags: wp.array[int],
    active_damping: wp.array[float],
    law: TendonElasticity,
    extension: wp.array[float],
    wrap_at_start: wp.array[wp.float64],
):
    """Measure positive elongation on this step's route before body motion or slip."""
    seg = wp.tid()
    extension[seg] = 0.0
    viscosity = _material_damping(law, seg)
    if active[seg] == 0:
        return
    material = rest[seg]
    gl = guides_l[seg]
    gr = guides_r[seg]
    # A just-engaged roller replaces a bypass with two segments. Neither
    # slot's old length is a reference for its new segment.
    split = int(-1)
    left = seg
    if (guide_flags[gr] & int(TendonGuideFlags.DYNAMIC)) and guide_active[gr] and not guide_active_step[gr]:
        split = gr
    elif (guide_flags[gl] & int(TendonGuideFlags.DYNAMIC)) and guide_active[gl] and not guide_active_step[gl]:
        split = gl
        left = seg - 1
    if split >= 0:
        pose = _tendon_start_pose(body_q, guide_body[split], body_qd, body_com, body_flags, kinematic_dt)
        arc = oriented_wrap_arc_length(
            point_r[left],
            point_l[left + 1],
            wp.transform_point(pose, guide_offset[split]),
            guide_radius[split],
            wp.transform_vector(pose, guide_axis[split]),
            guide_orientation[split],
        )
        if seg == left:
            wrap_at_start[split] = wp.float64(arc / guide_radius[split])
        a, b = _split_free_material(rest[left] - arc, length[left], length[left + 1], 1.0e-6)
        material = a if seg == left else b
    if active_damping[seg] > 0.0 or viscosity > 0.0:
        extension[seg] = wp.max(length[seg] - material, 0.0)
    if viscosity > 0.0:
        initial_rest = wp.max(material, 1.0e-6)
        extension[seg] /= initial_rest
        active_damping[seg] = viscosity / initial_rest


@wp.func
def _initialize_tendon_material(
    tendon_id: int,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    tendon_start: wp.array[int],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_wrap_angle: wp.array[wp.float64],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_rest_length: wp.array[float],
    seg_rest_length_step: wp.array[float],
    seg_route_rest_length: wp.array[float],
    seg_stretch: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_damping_tension: wp.array[float],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_active_damping: wp.array[float],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_length: wp.array[float],
    seg_attachment_l_local: wp.array[wp.vec3],
    seg_attachment_r_local: wp.array[wp.vec3],
    tendon_cone_sweep_count: wp.array[int],
    damping_from_pose_delta: int,
    dt: float,
    apply_rolling_transfer: int,
    apply_pinhole_slip: int,
    report_material_exhaustion: int,
    guide_material_transfer: wp.array[float],
) -> float:
    """Rebase the material trial and collect the signed body motion available for damping."""
    guide_start = tendon_start[tendon_id]
    guide_end = tendon_start[tendon_id + 1]
    num_guides = guide_end - guide_start
    num_segs = num_guides - 1
    tendon_cone_sweep_count[tendon_id] = 0
    if num_segs < 1:
        return 0.0

    # Each preceding tendon contributes one fewer segment than guides, so the
    # segment prefix is the guide prefix minus the number of preceding tendons.
    seg_offset = guide_start - tendon_id

    min_rest = 1.0e-6
    material_added = float(0.0)

    has_damping = int(0)
    for s in range(num_segs):
        seg = seg_offset + s
        if seg_active[seg] and seg_active_damping[seg] != 0.0:
            has_damping = 1
        other_rates[seg] = wp.vec2()
        seg_damping_tension[seg] = 0.0
        seg_rest_length[seg] = seg_route_rest_length[seg]

    for i in range(1, num_guides - 1):
        guide_idx = guide_start + i
        guide_material_transfer[guide_idx] = 0.0
        if tendon_guide_type[guide_idx] != int(TendonGuideType.ROLLER):
            continue
        if not tendon_guide_active[guide_idx]:
            continue
        if tendon_guide_active_step[guide_idx]:
            continue

        seg_left = seg_offset + i - 1
        seg_right = seg_left + 1
        rest_l, rest_r, deficit = _split_rigid_wrap(
            seg_rest_length_step[seg_left],
            tendon_guide_wrap_angle[guide_idx],
            tendon_guide_radius[guide_idx],
            seg_length[seg_left],
            seg_length[seg_right],
            min_rest,
        )
        if report_material_exhaustion != 0:
            material_added += deficit
        seg_rest_length[seg_left] = rest_l
        seg_rest_length[seg_right] = rest_r

    if apply_rolling_transfer != 0 or apply_pinhole_slip != 0:
        # Snapshot the per-segment stretch d = len - rest ONCE, at its own (~1e-7) scale. The
        # capstan sweeps below run on this stored d, not on a fresh len-rest each sweep: for a
        # stiff cable d is a tiny difference of ~1e-3 lengths, so recomputing it every sweep
        # loses the (even tinier) friction transfers to float32 cancellation. len is constant
        # during this call (bodies move only in the stretch solve), so the cancellation is paid
        # once here; the sweeps then accumulate transfers precisely. rest is rebuilt at the end.
        first = seg_offset
        rates = wp.vec2()
        for s_snap in range(num_segs):
            seg = seg_offset + s_snap
            if seg_active[seg] != 0:
                len_snap = seg_length[seg]
                # raw (signed) stretch: negative when the span is slack -- preserved so the
                # rebuild below conserves total cable length (rest = len - stretch).
                seg_stretch[seg] = len_snap - seg_rest_length[seg]
                if has_damping != 0:
                    if damping_from_pose_delta != 0:
                        rate = tendon_segment_length_rate_from_poses(
                            dt,
                            body_q,
                            body_q_prev,
                            body_com,
                            tendon_guide_body,
                            tendon_guide_type,
                            tendon_guide_offset,
                            tendon_guide_axis,
                            seg_active_guide_l[seg],
                            seg_active_guide_r[seg],
                            seg_attachment_l_local[seg],
                            seg_attachment_r_local[seg],
                            seg_attachment_l[seg],
                            seg_attachment_r[seg],
                        )
                    else:
                        rate = tendon_segment_length_rate(
                            body_q,
                            body_qd,
                            body_com,
                            tendon_guide_body,
                            tendon_guide_type,
                            tendon_guide_offset,
                            tendon_guide_axis,
                            seg_active_guide_l[seg],
                            seg_active_guide_r[seg],
                            seg_attachment_l[seg],
                            seg_attachment_r[seg],
                        )

                    seg_damping_tension[seg] = seg_active_damping[seg] * rate
                    other_rates[seg] = _signed_parts(rate)
                    rates += other_rates[seg]
            if has_damping and (
                s_snap == num_segs - 1 or tendon_guide_type[guide_start + s_snap + 1] == int(TendonGuideType.ANCHOR)
            ):
                # Material can carry elongation across guides, but never across
                # an anchor. Include motion of undamped neighbors as drive.
                for k in range(first, seg + 1):
                    other_rates[k] = rates - other_rates[k]
                first = seg + 1
                rates = wp.vec2()

    return material_added


@wp.kernel
def solve_tendon_material(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    tendon_start: wp.array[int],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_wrap_angle: wp.array[wp.float64],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_rest_length: wp.array[float],
    seg_rest_length_step: wp.array[float],
    seg_route_rest_length: wp.array[float],
    seg_stretch: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_damping_tension: wp.array[float],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_active_compliance: wp.array[float],
    seg_active_damping: wp.array[float],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_length: wp.array[float],
    seg_attachment_l_local: wp.array[wp.vec3],
    seg_attachment_r_local: wp.array[wp.vec3],
    seg_rolling_delta_l: wp.array[float],
    seg_rolling_delta_r: wp.array[float],
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    tendon_guide_cap_ratio: wp.array[float],
    tendon_cone_sweep_count: wp.array[int],
    damping_from_pose_delta: int,
    dt: float,
    apply_rolling_transfer: int,
    apply_pinhole_slip: int,
    adaptive_cone_sweeps: int,
    tendon_max_sweeps: int,
    tendon_settle_tol: float,
    tendon_settle_atol: float,
    report_material_exhaustion: int,
    guide_material_transfer: wp.array[float],
    law: TendonElasticity,
    compliance_floor: float,
    tendon_ids: wp.array[int],
):
    """Transfer material between a tendon's segments subject to capstan friction."""
    tendon_id = tendon_ids[wp.tid()] if tendon_ids else wp.tid()
    guide_start = tendon_start[tendon_id]
    guide_end = tendon_start[tendon_id + 1]
    num_guides = guide_end - guide_start
    num_segs = num_guides - 1
    tendon_cone_sweep_count[tendon_id] = 0
    if num_segs < 1:
        return

    # Each preceding tendon contributes one fewer segment than guides, so the
    # segment prefix is the guide prefix minus the number of preceding tendons.
    seg_offset = guide_start - tendon_id

    material_added = _initialize_tendon_material(
        tendon_id,
        body_q,
        body_qd,
        body_q_prev,
        body_com,
        tendon_start,
        tendon_guide_body,
        tendon_guide_type,
        tendon_guide_radius,
        tendon_guide_wrap_angle,
        tendon_guide_offset,
        tendon_guide_axis,
        seg_rest_length,
        seg_rest_length_step,
        seg_route_rest_length,
        seg_stretch,
        other_rates,
        seg_damping_tension,
        seg_active,
        seg_active_guide_l,
        seg_active_guide_r,
        seg_active_damping,
        tendon_guide_active,
        tendon_guide_active_step,
        seg_attachment_l,
        seg_attachment_r,
        seg_length,
        seg_attachment_l_local,
        seg_attachment_r_local,
        tendon_cone_sweep_count,
        damping_from_pose_delta,
        dt,
        apply_rolling_transfer,
        apply_pinhole_slip,
        report_material_exhaustion,
        guide_material_transfer,
    )

    material_added = _sweep_tendon_material(
        tendon_id,
        guide_start,
        num_guides,
        seg_offset,
        seg_rest_length,
        seg_stretch,
        extension_start,
        other_rates,
        seg_damping_tension,
        seg_active,
        seg_active_compliance,
        seg_active_damping,
        dt,
        tendon_guide_type,
        tendon_guide_active,
        tendon_guide_active_step,
        seg_length,
        seg_rolling_delta_l,
        seg_rolling_delta_r,
        tendon_guide_cone_seg_l,
        tendon_guide_cone_seg_r,
        tendon_guide_cap_ratio,
        tendon_cone_sweep_count,
        apply_rolling_transfer,
        apply_pinhole_slip,
        adaptive_cone_sweeps,
        tendon_max_sweeps,
        tendon_settle_tol,
        tendon_settle_atol,
        report_material_exhaustion,
        material_added,
        guide_material_transfer,
        _rigidity(law, tendon_id),
        compliance_floor,
        _material_damping(law, seg_offset),
        law.body_segment,
    )
    if report_material_exhaustion != 0 and material_added > 0.0:
        wp.printf(
            "ERROR: Tendon %d material rest-length floor added %g m of cable. "
            "The accepted material solve cannot conserve cable length; rest lengths and tensions are invalid. "
            "Check wrapped-arc growth, available cable material, and material-solver convergence.\n",
            tendon_id,
            material_added,
        )


@wp.func
def _rigidity_response(
    length: float,
    stretch: float,
    ea: float,
    floor: float,
    start: float,
    bounds: wp.vec2,
    slope: float,
    material_slope: float,
) -> wp.vec2:
    """Return tension and a tangent for the local root estimate; use elastic stiffness on a slack branch."""
    r = wp.max(length - stretch, 1.0e-6)
    compliance = wp.max(r / ea, floor)
    elastic = stretch / compliance
    tangent = 1.0 / compliance
    if r / ea > floor:
        tangent *= length / r
    if stretch <= 0.0 or bounds[0] == bounds[1]:
        return wp.vec2(wp.max(elastic, 0.0), tangent)
    visc = slope * (stretch - start)
    visc_slope = slope
    if material_slope > 0.0:
        visc = material_slope * _strain_change(stretch, r, start)
        visc_slope = material_slope * length / (r * r)
    if bounds[0] < visc and visc < bounds[1]:
        tangent += visc_slope
    return wp.vec2(wp.max(elastic + wp.clamp(visc, bounds[0], bounds[1]), 0.0), tangent)


@wp.func
def _trial_tension(
    length: float,
    stretch: float,
    ea: float,
    floor: float,
    start: float,
    bounds: wp.vec2,
    slope: float,
    material_slope: float,
):
    return _rigidity_response(length, stretch, ea, floor, start, bounds, slope, material_slope)[0]


@wp.func
def _resolved_slip(current: wp.vec2, change: float) -> float:
    # Do not accumulate slip that neither adjacent segment can represent.
    if current[0] - change == current[0] and current[1] + change == current[1]:
        return 0.0
    return change


@wp.func
def _rigidity_pair_change(
    length: wp.vec2,
    current: wp.vec2,
    previous: float,
    ea: float,
    floor: wp.vec2,
    ratio: float,
    start: wp.vec2,
    bounds_l: wp.vec2,
    bounds_r: wp.vec2,
    slope: wp.vec2,
    material_slope: float,
    pair_rtol: float,
) -> float:
    # Solve in change from the current stretch, so a small correction does not get
    # rounded away by subtracting two nearly identical net slips.
    lower = current[0] - (length[0] - 1.0e-6)
    upper = (length[1] - 1.0e-6) - current[1]
    if lower > upper:
        return 0.0
    stick = wp.clamp(-previous, lower, upper)
    tl = _trial_tension(length[0], current[0] - stick, ea, floor[0], start[0], bounds_l, slope[0], material_slope)
    tr = _trial_tension(length[1], current[1] + stick, ea, floor[1], start[1], bounds_r, slope[1], material_slope)
    direction = float(0.0)
    if tl > ratio * tr:
        direction = 1.0
    elif tr > ratio * tl:
        direction = -1.0
    else:
        return stick
    # The tension on the donating side increases monotonically. Find the first
    # transfer satisfying its capstan boundary (including zero on both sides).
    near = stick
    far = upper if direction > 0.0 else lower
    # The elastic capstan equality is quadratic in the exchanged length.
    # Use its cancellation-resistant small root, including for the initial
    # guess when viscosity or the VBD compliance floor changes the law:
    # (x_l - d)(r_r - d) = k (x_r + d)(r_l + d).
    k = ratio if direction > 0.0 else 1.0 / ratio
    rl = length[0] - current[0]
    rr = length[1] - current[1]
    b = current[0] + rr + k * (current[1] + rl)
    c = current[0] * rr - k * current[1] * rl
    disc = b * b - 4.0 * (1.0 - k) * c
    if b > 0.0 and disc >= 0.0 and wp.isfinite(disc):
        change = wp.clamp(2.0 * c / (b + wp.sqrt(disc)), wp.min(near, far), wp.max(near, far))
        if (material_slope == 0.0 and slope[0] == 0.0 and slope[1] == 0.0) or (
            bounds_l[0] == bounds_l[1] and bounds_r[0] == bounds_r[1]
        ):
            if current[0] + current[1] <= 0.0:
                zero = current[0] if direction > 0.0 else -current[1]
                return _resolved_slip(current, wp.clamp(zero, wp.min(near, far), wp.max(near, far)))
            if rl + change >= wp.max(1.0e-6, ea * floor[0]) and rr - change >= wp.max(1.0e-6, ea * floor[1]):
                return _resolved_slip(current, change)
        for _j in range(4):
            xl = current[0] - change
            xr = current[1] + change
            fl = _rigidity_response(length[0], xl, ea, floor[0], start[0], bounds_l, slope[0], material_slope)
            fr = _rigidity_response(length[1], xr, ea, floor[1], start[1], bounds_r, slope[1], material_slope)
            tl = fl[0]
            tr = fr[0]
            error = tl - k * tr
            if tl > 0.0 and tr > 0.0 and wp.abs(error) <= pair_rtol * wp.max(tl, k * tr):
                return _resolved_slip(current, change)
            if direction * error > 0.0:
                near = change
            else:
                far = change
            next_change = change + error / (fl[1] + k * fr[1])
            if next_change == change and tl > 0.0 and tr > 0.0:
                return _resolved_slip(current, change)
            if not (wp.min(near, far) < next_change and next_change < wp.max(near, far)):
                break
            change = next_change
    for _i in range(48):
        trial = 0.5 * (near + far)
        if trial == near or trial == far:
            break
        tl = _trial_tension(length[0], current[0] - trial, ea, floor[0], start[0], bounds_l, slope[0], material_slope)
        tr = _trial_tension(length[1], current[1] + trial, ea, floor[1], start[1], bounds_r, slope[1], material_slope)
        if (direction > 0.0 and tl > ratio * tr) or (direction < 0.0 and tr > ratio * tl):
            near = trial
        else:
            far = trial
    return _resolved_slip(current, far)


@wp.func
def _sweep_tendon_material(
    tendon_id: int,
    guide_start: int,
    num_guides: int,
    seg_offset: int,
    seg_rest_length: wp.array[float],
    seg_stretch: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_damping_tension: wp.array[float],
    seg_active: wp.array[int],
    seg_active_compliance: wp.array[float],
    seg_active_damping: wp.array[float],
    dt: float,
    tendon_guide_type: wp.array[int],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    seg_length: wp.array[float],
    seg_rolling_delta_l: wp.array[float],
    seg_rolling_delta_r: wp.array[float],
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    tendon_guide_cap_ratio: wp.array[float],
    tendon_cone_sweep_count: wp.array[int],
    apply_rolling_transfer: int,
    apply_pinhole_slip: int,
    adaptive_cone_sweeps: int,
    tendon_max_sweeps: int,
    tendon_settle_tol: float,
    tendon_settle_atol: float,
    report_material_exhaustion: int,
    initial_material_added: float,
    guide_material_transfer: wp.array[float],
    ea: float = 0.0,
    compliance_floor: float = 0.0,
    material_damping: float = 0.0,
    body_segment: wp.array[bool] = None,
) -> float:
    """Apply rolling and project the initialized material trial in place."""
    if ea > 0.0:
        compliance_floor = wp.max(compliance_floor, _MIN_POSITIVE_COMPLIANCE)
    material_added = initial_material_added
    min_rest = 1.0e-6
    guide_end = guide_start + num_guides
    num_segs = num_guides - 1
    if apply_rolling_transfer != 0 or apply_pinhole_slip != 0:
        inv_dt = 1.0 / dt
        # Rolling supplies the full no-slip trial; friction decides how much
        # can stick. Applying a beta-scaled increment after projection would
        # leave the final material state outside the cone.
        if apply_rolling_transfer != 0:
            for i_roll in range(1, num_guides - 1):
                guide_idx = guide_start + i_roll
                if tendon_guide_type[guide_idx] != int(TendonGuideType.ROLLER):
                    continue
                # A new contact's current wrapped length was already reserved during the split.
                if not tendon_guide_active[guide_idx] or not tendon_guide_active_step[guide_idx]:
                    continue
                seg_left = tendon_guide_cone_seg_l[guide_idx]
                seg_right = tendon_guide_cone_seg_r[guide_idx]
                if seg_left < 0 or seg_right < 0:
                    continue
                seg_stretch[seg_left] = seg_stretch[seg_left] - seg_rolling_delta_r[seg_left]
                seg_stretch[seg_right] = seg_stretch[seg_right] - seg_rolling_delta_l[seg_right]

        material_sweep_count = int(4)
        if adaptive_cone_sweeps != 0:
            material_sweep_count = tendon_max_sweeps
        else:
            # Preserve the established fixed policy for callers that disable adaptive convergence.
            for i_policy in range(1, num_guides - 1):
                if tendon_guide_type[guide_start + i_policy] == int(TendonGuideType.PINHOLE):
                    material_sweep_count = int(32)

        nonlocal_cone_rows = int(0)
        converged = int(0)
        # The final convergence test still uses the requested tolerance at
        # every guide. Avoid polishing an individual damped pair past it.
        pair_rtol = float(1.1920929e-7)
        if adaptive_cone_sweeps != 0:
            pair_rtol = wp.max(pair_rtol, wp.min(1.0e-4, tendon_settle_tol * 0.125))
        for material_sweep in range(material_sweep_count):
            if converged != 0:
                break

            tendon_cone_sweep_count[tendon_id] = tendon_cone_sweep_count[tendon_id] + 1
            converged = int(adaptive_cone_sweeps != 0 and tendon_settle_tol > 0.0)
            previous_guide = int(-1)
            for order in range(1, num_guides - 1):
                i = order
                if material_sweep % 2 == 1:
                    i = num_guides - order - 1

                guide_idx = guide_start + i
                guide_type = tendon_guide_type[guide_idx]
                guide_is_active = tendon_guide_active[guide_idx]
                is_rolling = guide_type == int(TendonGuideType.ROLLER) and guide_is_active
                is_pinhole = guide_type == int(TendonGuideType.PINHOLE)

                if not ((apply_rolling_transfer != 0 and is_rolling) or (apply_pinhole_slip != 0 and is_pinhole)):
                    continue

                seg_left = tendon_guide_cone_seg_l[guide_idx]
                seg_right = tendon_guide_cone_seg_r[guide_idx]

                if seg_left < 0 or seg_right < 0:
                    continue

                # Reuse the loaded row indices; topology stays fixed throughout
                # this material solve. Nonlocal rows need a final shared-span check.
                if material_sweep == 0:
                    if seg_left != seg_offset + i - 1 or seg_right != seg_offset + i:
                        nonlocal_cone_rows = int(1)

                cap_ratio = tendon_guide_cap_ratio[guide_idx]

                len_l = seg_length[seg_left]
                len_r = seg_length[seg_right]
                # Project the same unilateral Kelvin-Voigt tension used by
                # solve_tendon_stretch, including partial take-up of slack.
                # Retract this guide's previous transfer, retaining neighbor
                # updates. Reprojecting net slip lets a later sweep undo an
                # excessive earlier transfer rather than stop inside the cone.
                previous_transfer = guide_material_transfer[guide_idx]
                current_l = seg_stretch[seg_left]
                current_r = seg_stretch[seg_right]
                d_l_raw = current_l + previous_transfer
                d_r_raw = current_r - previous_transfer

                if ea > 0.0:
                    b_l = tendon_damping_bounds(
                        seg_damping_tension[seg_left], seg_active_damping[seg_left], other_rates[seg_left]
                    )
                    b_r = tendon_damping_bounds(
                        seg_damping_tension[seg_right], seg_active_damping[seg_right], other_rates[seg_right]
                    )
                    change_ea = _rigidity_pair_change(
                        wp.vec2(len_l, len_r),
                        wp.vec2(current_l, current_r),
                        previous_transfer,
                        ea,
                        wp.vec2(
                            _segment_floor(body_segment, seg_left, compliance_floor),
                            _segment_floor(body_segment, seg_right, compliance_floor),
                        ),
                        cap_ratio,
                        wp.vec2(extension_start[seg_left], extension_start[seg_right]),
                        b_l,
                        b_r,
                        wp.vec2(seg_active_damping[seg_left], seg_active_damping[seg_right]) * inv_dt,
                        material_damping * inv_dt,
                        pair_rtol,
                    )
                    seg_stretch[seg_left] = current_l - change_ea
                    seg_stretch[seg_right] = current_r + change_ea
                    guide_material_transfer[guide_idx] = previous_transfer + change_ea
                    nonlocal_cone_rows = 1
                    previous_guide = guide_idx
                    continue

                # use the true per-segment compliance for the cone: the precise stretch state
                # above removes the conditioning need for the old 1e-8 floor, and clamping here
                # would mismatch the cone (d/clamp) against the real tension (d/comp) and inflate
                # interior tensions across a compliance jump (e.g. c = rest/EA short segments).
                compliance_l = seg_active_compliance[seg_left]
                compliance_r = seg_active_compliance[seg_right]
                comp_l = wp.max(compliance_l, 1.0e-30)
                comp_r = wp.max(compliance_r, 1.0e-30)
                bounds_l = (
                    tendon_damping_bounds(
                        seg_damping_tension[seg_left], seg_active_damping[seg_left], other_rates[seg_left]
                    )
                    if compliance_l > 0.0
                    else wp.vec2()
                )
                bounds_r = (
                    tendon_damping_bounds(
                        seg_damping_tension[seg_right], seg_active_damping[seg_right], other_rates[seg_right]
                    )
                    if compliance_r > 0.0
                    else wp.vec2()
                )
                start_l = extension_start[seg_left]
                start_r = extension_start[seg_right]
                slope_l = seg_active_damping[seg_left] * inv_dt
                slope_r = seg_active_damping[seg_right] * inv_dt
                force_l = wp.max(d_l_raw / comp_l + tendon_damping_tension(d_l_raw, start_l, bounds_l, slope_l), 0.0)
                force_r = wp.max(d_r_raw / comp_r + tendon_damping_tension(d_r_raw, start_r, bounds_r, slope_r), 0.0)
                # Stop as soon as both sides are slack, even if the affine sliding
                # solution extrapolated below zero would transfer more material.
                to_slack_l = d_l_raw - _zero_tension_stretch(comp_l, start_l, bounds_l, slope_l)
                to_slack_r = d_r_raw - _zero_tension_stretch(comp_r, start_r, bounds_r, slope_r)
                damping_tension_l = float(0.0)
                damping_tension_r = float(0.0)
                if (bounds_l[0] != bounds_l[1] or bounds_r[0] != bounds_r[1]) and (
                    force_l > force_r * cap_ratio or force_r > force_l * cap_ratio
                ):
                    ratio = cap_ratio if force_l > force_r * cap_ratio else 1.0 / cap_ratio
                    total = current_l + current_r
                    c_l, d_l = _material_branch(
                        total,
                        ratio,
                        comp_l,
                        start_l,
                        bounds_l,
                        slope_l,
                        comp_r,
                        start_r,
                        bounds_r,
                        slope_r,
                    )
                    c_r, d_r = _material_branch(
                        total,
                        1.0 / ratio,
                        comp_r,
                        start_r,
                        bounds_r,
                        slope_r,
                        comp_l,
                        start_l,
                        bounds_l,
                        slope_l,
                    )
                    comp_l = c_l
                    comp_r = c_r
                    damping_tension_l = d_l
                    damping_tension_r = d_r
                effective_stretch_l = d_l_raw + comp_l * damping_tension_l
                effective_stretch_r = d_r_raw + comp_r * damping_tension_r
                delta = float(0.0)
                max_delta = float(0.0)

                if force_l > force_r * cap_ratio:
                    # rest_right -= delta must keep rest_right >= min_rest.
                    max_delta = wp.max(len_r - d_r_raw - min_rest, 0.0)
                    max_delta = wp.min(max_delta, to_slack_l)
                    delta = (comp_r * effective_stretch_l - cap_ratio * comp_l * effective_stretch_r) / (
                        comp_r + cap_ratio * comp_l
                    )
                    delta = wp.max(delta, 0.0)
                    delta = wp.min(delta, max_delta)
                elif force_r > force_l * cap_ratio:
                    max_delta = wp.max(len_l - d_l_raw - min_rest, 0.0)
                    max_delta = wp.min(max_delta, to_slack_r)
                    delta = (comp_l * effective_stretch_r - cap_ratio * comp_r * effective_stretch_l) / (
                        comp_l + cap_ratio * comp_r
                    )
                    delta = wp.max(delta, 0.0)
                    delta = wp.min(delta, max_delta)
                    delta = -delta

                # Bound the pair together when its total rest budget is feasible.
                # Neighbor updates may replenish an infeasible pair in later sweeps.
                lower = min_rest - (len_l - d_l_raw)
                upper = len_r - d_r_raw - min_rest
                if lower <= upper:
                    delta = wp.clamp(delta, lower, upper)
                else:
                    delta = previous_transfer
                change = delta - previous_transfer
                if lower < delta and delta < upper:
                    # Compute the small sliding correction at stretch scale.
                    # Subtracting two large net transfers loses force accuracy.
                    current_effective_l = current_l + comp_l * damping_tension_l
                    current_effective_r = current_r + comp_r * damping_tension_r
                    if delta > 0.0 and delta < max_delta:
                        change = (comp_r * current_effective_l - cap_ratio * comp_l * current_effective_r) / (
                            comp_r + cap_ratio * comp_l
                        )
                        delta = previous_transfer + change
                    elif delta < 0.0 and -delta < max_delta:
                        change = (cap_ratio * comp_r * current_effective_l - comp_l * current_effective_r) / (
                            comp_l + cap_ratio * comp_r
                        )
                        delta = previous_transfer + change
                next_l = current_l - change
                next_r = current_r + change
                limit_l = len_l - min_rest
                limit_r = len_r - min_rest
                # Retraction of a large net transfer can round a small donor
                # past its rest floor. Apply active bounds directly at stretch
                # scale and give the same correction to the opposite span.
                change_lower = current_l - limit_l
                change_upper = limit_r - current_r
                if change_lower <= change_upper:
                    if change <= change_lower or next_l > limit_l or (lower <= upper and delta <= lower):
                        change = change_lower
                        next_l = limit_l
                        next_r = current_r + change
                        delta = previous_transfer + change
                    elif change >= change_upper or next_r > limit_r or (lower <= upper and delta >= upper):
                        change = change_upper
                        next_l = current_l - change
                        next_r = limit_r
                        delta = previous_transfer + change
                seg_stretch[seg_left] = next_l
                seg_stretch[seg_right] = next_r
                guide_material_transfer[guide_idx] = delta

                # For ordinary routes the preceding guide is final after its
                # neighbor updates their shared span (reverse on odd sweeps).
                # Use this cheap check to reject unconverged sweeps early.
                if converged != 0 and previous_guide >= 0:
                    if not _material_sweep_guide_converged(
                        previous_guide,
                        seg_stretch,
                        seg_length,
                        seg_active_compliance,
                        seg_damping_tension,
                        extension_start,
                        other_rates,
                        seg_active_damping,
                        inv_dt,
                        tendon_guide_cap_ratio,
                        tendon_guide_cone_seg_l,
                        tendon_guide_cone_seg_r,
                        guide_material_transfer[previous_guide],
                        min_rest,
                        tendon_settle_tol,
                        tendon_settle_atol,
                        ea,
                        compliance_floor,
                        material_damping,
                        body_segment,
                    ):
                        converged = int(0)
                previous_guide = guide_idx

            # Across guides already slipping in the same direction, an equal
            # transfer changes only the two outer segments. This coarse sweep
            # propagates load past short stiff segments in one correction.
            if ea > 0.0 and num_guides >= 4:
                first = int(-1)
                last_seg = int(-1)
                run_slip = float(0.0)
                run_ratio = float(1.0)
                for guide in range(guide_start + 1, guide_end):
                    slip = float(0.0)
                    left = int(-1)
                    right = int(-1)
                    if guide < guide_end - 1:
                        slip = guide_material_transfer[guide]
                        left = tendon_guide_cone_seg_l[guide]
                        right = tendon_guide_cone_seg_r[guide]
                    if first >= 0 and (left != last_seg or wp.sign(slip) != wp.sign(run_slip) or slip == 0.0):
                        if guide - first >= 2 and run_ratio < 1.0e20:
                            a = tendon_guide_cone_seg_l[first]
                            b = last_seg
                            xa = seg_stretch[a]
                            xb = seg_stretch[b]
                            if xa > 0.0 or xb > 0.0:
                                dx = _rigidity_pair_change(
                                    wp.vec2(seg_length[a], seg_length[b]),
                                    wp.vec2(xa, xb),
                                    run_slip,
                                    ea,
                                    wp.vec2(
                                        _segment_floor(body_segment, a, compliance_floor),
                                        _segment_floor(body_segment, b, compliance_floor),
                                    ),
                                    run_ratio,
                                    wp.vec2(extension_start[a], extension_start[b]),
                                    tendon_damping_bounds(
                                        seg_damping_tension[a], seg_active_damping[a], other_rates[a]
                                    ),
                                    tendon_damping_bounds(
                                        seg_damping_tension[b], seg_active_damping[b], other_rates[b]
                                    ),
                                    wp.vec2(seg_active_damping[a], seg_active_damping[b]) * inv_dt,
                                    material_damping * inv_dt,
                                    pair_rtol,
                                )
                                # Stop when the first guide would reverse its net slip.
                                dx = wp.max(dx, -run_slip) if run_slip > 0.0 else wp.min(dx, -run_slip)
                                seg_stretch[a] = xa - dx
                                seg_stretch[b] = xb + dx
                                for g in range(first, guide):
                                    guide_material_transfer[g] += dx
                        first = -1
                    if slip != 0.0 and left >= 0 and right >= 0:
                        if first < 0:
                            first = guide
                            run_slip = slip
                            run_ratio = 1.0
                        elif wp.abs(slip) < wp.abs(run_slip):
                            run_slip = slip
                        run_ratio = wp.min(run_ratio * tendon_guide_cap_ratio[guide], 1.0e20)
                        last_seg = right

            # Ordinary rows only need their last guide checked here. Skipped
            # spans (e.g. coincident pinholes) can make more than two rows share
            # a span, invalidating fused checks. Certify all rows in that case,
            # but only when the fused checks would otherwise permit early-out.
            if converged != 0 and previous_guide >= 0:
                check_start = previous_guide
                check_end = previous_guide + 1
                if nonlocal_cone_rows != 0:
                    check_start = guide_start + 1
                    check_end = guide_end - 1
                for guide_idx in range(check_start, check_end):
                    if nonlocal_cone_rows != 0:
                        guide_type = tendon_guide_type[guide_idx]
                        is_rolling = guide_type == int(TendonGuideType.ROLLER) and tendon_guide_active[guide_idx]
                        is_pinhole = guide_type == int(TendonGuideType.PINHOLE)
                        if not (
                            (apply_rolling_transfer != 0 and is_rolling) or (apply_pinhole_slip != 0 and is_pinhole)
                        ):
                            continue
                        if tendon_guide_cone_seg_l[guide_idx] < 0 or tendon_guide_cone_seg_r[guide_idx] < 0:
                            continue
                    if not _material_sweep_guide_converged(
                        guide_idx,
                        seg_stretch,
                        seg_length,
                        seg_active_compliance,
                        seg_damping_tension,
                        extension_start,
                        other_rates,
                        seg_active_damping,
                        inv_dt,
                        tendon_guide_cap_ratio,
                        tendon_guide_cone_seg_l,
                        tendon_guide_cone_seg_r,
                        guide_material_transfer[guide_idx],
                        min_rest,
                        tendon_settle_tol,
                        tendon_settle_atol,
                        ea,
                        compliance_floor,
                        material_damping,
                        body_segment,
                    ):
                        converged = int(0)
                        break

        # rebuild rest lengths from the telescoped stretch state (one cancellation per call,
        # paid once instead of every sweep -- this is what keeps the capstan accurate for stiff
        # cables where d = len - rest would otherwise vanish into float32 noise).
        for s_wb in range(num_segs):
            seg = seg_offset + s_wb
            if seg_active[seg] != 0:
                len_wb = seg_length[seg]
                raw_rest = len_wb - seg_stretch[seg]
                if report_material_exhaustion != 0:
                    # The rest floor is often reached within a few float32 ulps.
                    # Diagnose a material deficit, not reconstruction roundoff.
                    roundoff = 1.0e-6 * wp.max(wp.max(wp.abs(len_wb), wp.abs(seg_stretch[seg])), min_rest)
                    added = min_rest - raw_rest
                    if added > roundoff:
                        material_added = material_added + added
                seg_rest_length[seg] = wp.max(raw_rest, min_rest)
                seg_damping_tension[seg] = tendon_damping_tension(
                    wp.min(seg_stretch[seg], len_wb - min_rest),
                    extension_start[seg],
                    tendon_damping_bounds(seg_damping_tension[seg], seg_active_damping[seg], other_rates[seg]),
                    seg_active_damping[seg] * inv_dt,
                    seg_rest_length[seg],
                    material_damping * inv_dt,
                )

    return material_added
