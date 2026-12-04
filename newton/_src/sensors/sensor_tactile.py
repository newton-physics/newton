# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tactile sensor - normal skin deformation of compliant hydroelastic shapes."""

from __future__ import annotations

import enum
import functools
import logging
import math
import re
import warnings
from typing import Any

import numpy as np
import warp as wp

from ..exceptions import NewtonWarning
from ..geometry.broad_phase_common import check_aabb_overlap
from ..geometry.flags import ShapeFlags
from ..geometry.hydroelastic_rigid import face_weight
from ..geometry.sdf_hydroelastic import cache_shape_texture_sdf_data_kernel
from ..geometry.sdf_texture import (
    TextureSDFData,
    texture_sample_sdf,
    texture_sample_sdf_grad,
    texture_sdf_segment_bounds,
    texture_sdf_segment_monotonicity,
)
from ..sim.collide import CollisionPipeline
from ..sim.model import Model
from ..sim.shape_contact_pairs import _shape_contact_pair_broad_phase_topology, _shape_contact_pairs_for_mask
from ..sim.state import State
from ..utils.selection import match_labels

logger = logging.getLogger(__name__)

# Per-taxel status bits. With any bit other than HIT, the reading is a lower
# bound that is not resolved to tolerance.
_HIT = 1
_NO_REFERENCE = 2
_UNRESOLVED = 4
_GEOMETRIC_MISS = 64
_DEPTH_LIMIT = 128

# Interval-search result codes (internal).
_SEARCH_NONE = 0
_SEARCH_BRACKET = 1
_SEARCH_INVALID = 2
_SEARCH_UNRESOLVED = 4
_SEARCH_REVERSE = 8
_SEARCH_DEPTH_LIMIT = 16

_STACK_SIZE = 32
# Initial search interval [m] and the most intervals one search may start with.
# The interval sets work per taxel, not the thinnest feature that is detected.
_SCAN_STEP = 1.0e-4
_MAX_INTERVALS = 4096

# Rigid readout: hits examined per ray and counterpart, and the smallest step past a rejected hit [m].
_RIGID_MAX_HITS = 16
_RIGID_HIT_STEP = 1.0e-7
# Float32 ulps of the restart point's coordinate along the ray that the ray also steps past a
# rejected hit, so the restart point moves even far from the mesh's origin.
_RIGID_HIT_STEP_ULPS = 4.0

# Rigid readout result codes (internal).
_RIGID_NONE = 0
_RIGID_HIT = 1
_RIGID_EXHAUSTED = 2

_stack_vec = wp.types.vector(length=_STACK_SIZE, dtype=wp.float32)


@wp.func
def _inside_box(p: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> bool:
    return p[0] >= lo[0] and p[1] >= lo[1] and p[2] >= lo[2] and p[0] <= hi[0] and p[1] <= hi[1] and p[2] <= hi[2]


@wp.func
def _clip_ray(sdf: TextureSDFData, origin: wp.vec3, direction: wp.vec3, start: float, end: float) -> wp.vec2:
    """Clip a ray parameter range to the SDF domain."""
    lo = start
    hi = end
    for axis in range(3):
        if wp.abs(direction[axis]) < 1.0e-20:
            if origin[axis] < sdf.sdf_box_lower[axis] or origin[axis] > sdf.sdf_box_upper[axis]:
                return wp.vec2(1.0, -1.0)
        else:
            a = (sdf.sdf_box_lower[axis] - origin[axis]) / direction[axis]
            b = (sdf.sdf_box_upper[axis] - origin[axis]) / direction[axis]
            lo = wp.max(lo, wp.min(a, b))
            hi = wp.min(hi, wp.max(a, b))
    return wp.vec2(lo, hi)


@wp.func
def _domain_exit(sdf: TextureSDFData, origin: wp.vec3, direction: wp.vec3) -> float:
    """Ray parameter where a ray that starts inside the SDF domain leaves it, kept inside float32 rounding."""
    slack = 1.0e-6 * wp.max(wp.max(wp.abs(sdf.sdf_box_lower)), wp.max(wp.abs(sdf.sdf_box_upper)))
    return _clip_ray(sdf, origin, direction, 0.0, 1.0e30)[1] - slack


@wp.func
def _shape_world_transform(
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    shape: int,
) -> wp.transform:
    local = shape_transform[shape]
    body = shape_body[shape]
    if body >= 0:
        return wp.transform_multiply(body_q[body], local)
    return local


@wp.func
def _rigid_crossing(
    mesh: wp.uint64,
    scale: wp.vec3,
    frame: wp.transform,
    sensor_sdf: TextureSDFData,
    origin: wp.vec3,
    inward: wp.vec3,
    max_depth: float,
) -> wp.vec2:
    """Find the first admissible outward crossing of a rigid mesh along an inward taxel ray.

    ``frame`` maps the sensor frame to the rigid shape's frame. A hit is
    accepted where the ray leaves the mesh material (outward normal along the
    ray), inside the sensor, on a face the force stage weights (its
    :func:`face_weight`, evaluated with the sensor field's gradient). Entries
    and rejected faces are stepped past, by at least ``_RIGID_HIT_STEP`` and
    by a few float32 ulps of the restart point, so the step stays effective
    far from the mesh's origin. The undeformed point need not lie inside the
    mesh. After ``_RIGID_MAX_HITS`` rejected hits the ray is exhausted if
    another hit lies within ``max_depth``.

    Returns:
        ``(distance [m], code)`` with a ``_RIGID_*`` code.
    """
    # The ray is cast in unscaled mesh coordinates; the direction is not
    # renormalized, so ray parameters stay metric distances.
    inv_scale = wp.cw_div(wp.vec3(1.0), scale)
    start = wp.cw_mul(wp.transform_point(frame, origin), inv_scale)
    direction = wp.cw_mul(wp.transform_vector(frame, inward), inv_scale)
    rotation = wp.transform_get_rotation(frame)
    traveled = float(0.0)
    for _hit in range(wp.static(_RIGID_MAX_HITS)):
        query = wp.mesh_query_ray(mesh, start + direction * traveled, direction, max_depth - traveled)
        if not query.result:
            return wp.vec2(0.0, wp.static(float(_RIGID_NONE)))
        t = traveled + query.t
        # Outward face normal, mapped through the inverse-transpose of the scale.
        normal = wp.quat_rotate_inv(rotation, wp.normalize(wp.cw_mul(query.normal, inv_scale)))
        phi, grad = texture_sample_sdf_grad(sensor_sdf, origin + inward * t)
        if t > 0.0 and wp.dot(normal, inward) > 1.0e-6 and phi < -1.0e-8:
            # The force stage's face rule, with the sensor field's gradient.
            if face_weight(normal, grad) > 0.0:
                return wp.vec2(t, wp.static(float(_RIGID_HIT)))
        # The smallest step that moves the restart point along some axis the ray travels on.
        hit = start + direction * t
        reach = float(1.0e30)
        for axis in range(3):
            rate = wp.abs(direction[axis])
            if rate > 1.0e-3 * wp.length(direction):
                reach = wp.min(reach, wp.abs(hit[axis]) / rate)
        ulps = wp.static(_RIGID_HIT_STEP_ULPS * float(np.finfo(np.float32).eps)) * reach
        traveled = t + wp.max(wp.static(_RIGID_HIT_STEP), ulps)
        if traveled >= max_depth:
            return wp.vec2(0.0, wp.static(float(_RIGID_NONE)))
    # The budget is exhausted only if a further crossing exists within range.
    if wp.mesh_query_ray(mesh, start + direction * traveled, direction, max_depth - traveled).result:
        return wp.vec2(0.0, wp.static(float(_RIGID_EXHAUSTED)))
    return wp.vec2(0.0, wp.static(float(_RIGID_NONE)))


@functools.cache
def _make_crossing_search(pressure_func: Any = None, *, reference: bool = False, max_nodes: int = 32768) -> Any:
    """Build an ordered interval search for the first directed crossing along a ray.

    In reference mode the searched function is ``-sdf_sensor``, so the crossing
    is the undeformed sensor surface. Otherwise it is ``p_sensor - p_object``,
    the hydroelastic pressure balance, which is where the deformed skin sits.

    Interval enclosures, not endpoint signs, exclude parts of the ray, so a
    crossing narrower than the initial step is not skipped. An interval that
    cannot be resolved to ``tolerance`` is reported as unresolved rather than
    letting a later crossing be accepted.
    """

    @wp.func
    def value_at(
        t: float,
        sensor_sdf: TextureSDFData,
        object_sdf: TextureSDFData,
        origin: wp.vec3,
        inward: wp.vec3,
        frame: wp.transform,
        sensor: int,
        other: int,
        data: Any,
    ) -> wp.vec2:
        # Returns (value, flag); the flag is nonzero outside an SDF domain.
        p = origin + inward * t
        ds = texture_sample_sdf(sensor_sdf, p)
        if not _inside_box(p, sensor_sdf.sdf_box_lower, sensor_sdf.sdf_box_upper):
            return wp.vec2(0.0, 2.0)
        if wp.static(reference):
            return wp.vec2(-ds, 0.0)
        else:
            q = wp.transform_point(frame, p)
            do = texture_sample_sdf(object_sdf, q)
            if not _inside_box(q, object_sdf.sdf_box_lower, object_sdf.sdf_box_upper):
                return wp.vec2(0.0, 2.0)
            ps = wp.static(pressure_func)(ds, sensor, data)
            po = wp.static(pressure_func)(do, other, data)
            return wp.vec2(ps - po, 0.0)

    @wp.func
    def bounds_at(
        lo: float,
        hi: float,
        sensor_sdf: TextureSDFData,
        object_sdf: TextureSDFData,
        origin: wp.vec3,
        inward: wp.vec3,
        frame: wp.transform,
        sensor: int,
        other: int,
        data: Any,
        tolerance: float,
    ) -> wp.vec3:
        # Bound states: 0=invalid, 1=enclosure, 2=subdivide, 3=outside the skin,
        # 5=pressure excludes a root but a possible skin exit needs subdivision.
        a = origin + inward * lo
        b = origin + inward * hi
        sb = wp.vec3(0.0)
        if wp.static(reference):
            sb = texture_sdf_segment_bounds(sensor_sdf, a, b, wp.vec3(0.0))
        else:
            fixed = wp.vec3(float(inward[0] == 0.0), float(inward[1] == 0.0), float(inward[2] == 0.0))
            sb = texture_sdf_segment_bounds(sensor_sdf, a, b, fixed)
        if sb[2] != 1.0:
            return sb
        if wp.static(reference):
            return wp.vec3(-sb[1], -sb[0], 1.0)
        else:
            # Stay on the local skin component: do not cross an exterior gap
            # and accept a deeper, unrelated lobe of the sensor shape.
            exit_depth = wp.min(tolerance * 0.1, 1.0e-7)
            if sb[0] > exit_depth:
                return wp.vec3(0.0, 0.0, 3.0)
            # Only a structurally constant coordinate may omit its cell guard.
            # Equal rounded endpoints do not prove constancy under rotation.
            q = wp.transform_get_rotation(frame)
            fixed_object = wp.vec3(0.0)
            if q[0] == 0.0 and q[1] == 0.0 and q[2] == 0.0 and wp.abs(q[3]) == 1.0:
                fixed_object = wp.vec3(float(inward[0] == 0.0), float(inward[1] == 0.0), float(inward[2] == 0.0))
            ob = texture_sdf_segment_bounds(
                object_sdf, wp.transform_point(frame, a), wp.transform_point(frame, b), fixed_object
            )
            if ob[2] != 1.0:
                return ob
            # Pressure laws are non-increasing in signed distance.
            sl = wp.static(pressure_func)(sb[1], sensor, data)
            su = wp.static(pressure_func)(sb[0], sensor, data)
            ol = wp.static(pressure_func)(ob[1], other, data)
            ou = wp.static(pressure_func)(ob[0], other, data)
            if sl > su or ol > ou:
                return wp.vec3(0.0, 0.0, 0.0)
            low = sl - ou
            high = su - ol
            padding = 4.0e-7 * wp.max(wp.max(wp.abs(sl), wp.abs(su)), wp.max(wp.abs(ol), wp.abs(ou)))
            if high + padding < 0.0 and sb[1] > exit_depth:
                return wp.vec3(low - padding, high + padding, 5.0)
            return wp.vec3(low - padding, high + padding, 1.0)

    @wp.func
    def search(
        sensor_sdf: TextureSDFData,
        object_sdf: TextureSDFData,
        origin: wp.vec3,
        inward: wp.vec3,
        frame: wp.transform,
        sensor: int,
        other: int,
        data: Any,
        start: float,
        end: float,
        step: float,
        iterations: int,
        tolerance: float,
    ) -> wp.vec3:
        # Returns (negative endpoint, positive endpoint, result code). Without a
        # bracket, the first entry is the depth up to which no balance exists.
        stack = _stack_vec()
        size = int(0)
        lo = start
        hi = wp.min(end, start + step)
        next_interval = hi
        pending = float(1.0e30)
        possible_exit = float(1.0e30)
        # Subdivide beyond the output tolerance to separate near-root bounds
        # from real brackets; an earlier pending interval is never forgotten.
        leaf_width = wp.max(tolerance * 0.00390625, step * wp.pow(0.5, float(iterations)))
        for _node in range(wp.static(max_nodes)):
            if hi <= lo:
                return wp.vec3(wp.min(lo, wp.min(pending, possible_exit)), hi, wp.static(float(_SEARCH_UNRESOLVED)))
            if pending < 1.0e29 and lo - pending > tolerance:
                return wp.vec3(wp.min(pending, possible_exit), lo, wp.static(float(_SEARCH_UNRESOLVED)))
            bound = bounds_at(lo, hi, sensor_sdf, object_sdf, origin, inward, frame, sensor, other, data, tolerance)
            if bound[2] == 3.0:
                if pending < 1.0e29:
                    return wp.vec3(wp.min(pending, possible_exit), hi, wp.static(float(_SEARCH_UNRESOLVED)))
                return wp.vec3(wp.min(lo, possible_exit), hi, wp.static(float(_SEARCH_NONE)))
            excluded = bound[2] == 1.0 and (bound[1] < 0.0 or bound[0] > 0.0)
            if not excluded:
                if wp.static(reference):
                    monotone = int(0)
                    if bound[2] == 1.0:
                        monotone = texture_sdf_segment_monotonicity(
                            sensor_sdf, origin + inward * lo, origin + inward * hi
                        )
                    if monotone != 0 and bound[2] == 1.0:
                        left = value_at(lo, sensor_sdf, object_sdf, origin, inward, frame, sensor, other, data)
                        right = value_at(hi, sensor_sdf, object_sdf, origin, inward, frame, sensor, other, data)
                        if left[1] != 0.0 or right[1] != 0.0:
                            return wp.vec3(lo, hi, wp.static(float(_SEARCH_INVALID)))
                        forward = monotone < 0 and left[0] <= 0.0 and right[0] > 0.0
                        reverse = monotone > 0 and left[0] > 0.0 and right[0] <= 0.0
                        if forward or reverse:
                            # A derivative enclosure, not endpoint signs alone,
                            # proves this interval holds a single crossing.
                            a = lo
                            b = hi
                            for _refine in range(iterations):
                                mid = (a + b) * 0.5
                                if mid <= a or mid >= b:
                                    break
                                value = value_at(
                                    mid, sensor_sdf, object_sdf, origin, inward, frame, sensor, other, data
                                )
                                if value[1] != 0.0:
                                    return wp.vec3(a, b, wp.static(float(_SEARCH_INVALID)))
                                if (forward and value[0] <= 0.0) or (reverse and value[0] > 0.0):
                                    a = mid
                                else:
                                    b = mid
                            if b - wp.min(a, pending) <= tolerance:
                                if forward:
                                    return wp.vec3(a, b, wp.static(float(_SEARCH_BRACKET)))
                                return wp.vec3(a, b, wp.static(float(_SEARCH_REVERSE)))
                            return wp.vec3(wp.min(a, pending), b, wp.static(float(_SEARCH_UNRESOLVED)))
                width_limit = leaf_width
                if bound[2] == 5.0:
                    width_limit = wp.min(width_limit, 1.0e-8)
                if hi - lo <= width_limit:
                    left = value_at(lo, sensor_sdf, object_sdf, origin, inward, frame, sensor, other, data)
                    right = value_at(hi, sensor_sdf, object_sdf, origin, inward, frame, sensor, other, data)
                    if left[1] != 0.0 or right[1] != 0.0 or bound[2] == 0.0:
                        return wp.vec3(lo, hi, wp.static(float(_SEARCH_INVALID)))
                    if bound[2] == 5.0:
                        ds = texture_sample_sdf(sensor_sdf, origin + inward * hi)
                        if ds > wp.min(tolerance * 0.1, 1.0e-7) and pending > 1.0e29:
                            return wp.vec3(wp.min(lo, possible_exit), hi, wp.static(float(_SEARCH_NONE)))
                    directed = left[0] < 0.0 and right[0] >= 0.0
                    if wp.static(reference):
                        directed = left[0] <= 0.0 and right[0] > 0.0
                    if directed:
                        if possible_exit < lo:
                            return wp.vec3(wp.min(possible_exit, pending), hi, wp.static(float(_SEARCH_UNRESOLVED)))
                        first = wp.min(lo, pending)
                        if hi - first <= tolerance:
                            return wp.vec3(lo, hi, wp.static(float(_SEARCH_BRACKET)))
                        return wp.vec3(first, hi, wp.static(float(_SEARCH_UNRESOLVED)))
                    if wp.static(reference):
                        if left[0] > 0.0 and right[0] <= 0.0:
                            first = wp.min(lo, pending)
                            if hi - first <= tolerance:
                                return wp.vec3(lo, hi, wp.static(float(_SEARCH_REVERSE)))
                            return wp.vec3(first, hi, wp.static(float(_SEARCH_UNRESOLVED)))
                    # Same-sign leaves may still hide an arbitrarily thin lobe.
                    if bound[2] == 5.0:
                        # Pressure bounds prove there is no root here, but the
                        # skin may have been exited. A later confirmed exit proves
                        # a miss; a later root cannot be accepted across this gap.
                        possible_exit = wp.min(possible_exit, lo)
                    else:
                        pending = wp.min(pending, lo)
                else:
                    mid = (lo + hi) * 0.5
                    if size >= wp.static(_STACK_SIZE) or mid <= lo or mid >= hi:
                        return wp.vec3(
                            wp.min(lo, wp.min(pending, possible_exit)), hi, wp.static(float(_SEARCH_UNRESOLVED))
                        )
                    # Ordered depth-first traversal: the popped left edge equals
                    # the completed interval's right edge, so store only the end.
                    stack[size] = hi
                    size += 1
                    hi = mid
                    continue
            if size > 0:
                size -= 1
                lo = hi
                hi = stack[size]
            elif next_interval < end:
                lo = next_interval
                hi = wp.min(end, lo + step)
                next_interval = hi
            else:
                if pending < 1.0e29:
                    return wp.vec3(wp.min(pending, possible_exit), end, wp.static(float(_SEARCH_UNRESOLVED)))
                if wp.static(reference):
                    return wp.vec3(start, end, wp.static(float(_SEARCH_NONE)))
                # Reaching the distance cap is not proof of no contact.
                return wp.vec3(wp.min(end, possible_exit), end, wp.static(float(_SEARCH_DEPTH_LIMIT)))
        return wp.vec3(wp.min(lo, wp.min(pending, possible_exit)), hi, wp.static(float(_SEARCH_UNRESOLVED)))

    return search


_reference_search = _make_crossing_search(reference=True)


@wp.kernel(enable_backward=False)
def _reference_points_kernel(
    points: wp.array[wp.vec3],
    outward: wp.array[wp.vec3],
    shapes: wp.array[wp.int32],
    sdfs: wp.array[TextureSDFData],
    search_range: float,
    intervals: int,
    iterations: int,
    tolerance: float,
    out_points: wp.array2d[wp.vec3],
    out_offset: wp.array2d[wp.float32],
    out_valid: wp.array2d[wp.int32],
):
    """Project each taxel onto the nearest undeformed sensor surface along its normal.

    Runs once per distinct sensor SDF at construction. ``out_valid`` is 1 for a
    projected taxel, 0 when no surface is in range and negative on failure.
    """
    unique, taxel = wp.tid()
    sdf = sdfs[shapes[unique]]
    origin = points[taxel]
    inward = -wp.normalize(outward[taxel])
    best = float(1.0e30)
    uncertain_distance = float(1.0e30)
    clipped = _clip_ray(sdf, origin, inward, -search_range, search_range)
    start = clipped[0]
    end = clipped[1]
    failed = bool(False)
    finished = bool(False)
    if start >= end:
        return
    # Enumerate directed crossings in order: the first sign change need not
    # be the crossing nearest to the given taxel point.
    for _crossing in range(intervals * 4):
        result = _reference_search(
            sdf,
            sdf,
            origin,
            inward,
            wp.transform_identity(),
            0,
            0,
            0,
            start,
            end,
            2.0 * search_range / float(intervals),
            iterations,
            tolerance,
        )
        code = int(result[2])
        if code == _SEARCH_BRACKET:
            if wp.abs(result[0]) < wp.abs(best):
                best = result[0]
        elif code != _SEARCH_REVERSE and code != _SEARCH_NONE:
            failed = True
            out_valid[unique, taxel] = -code
            break
        if code == _SEARCH_NONE:
            finished = True
            break
        # A reverse crossing may hide a re-entry; it must not license a more
        # distant forward crossing later.
        if code == _SEARCH_REVERSE:
            distance = wp.min(wp.abs(result[1]), wp.abs(result[1] + tolerance))
            if result[1] <= 0.0 and result[1] + tolerance >= 0.0:
                distance = 0.0
            uncertain_distance = wp.min(uncertain_distance, distance)
        start = result[1] + tolerance
        # Later crossings cannot be nearer once past +abs(best).
        end = wp.min(end, wp.abs(best))
        if start >= end:
            finished = True
            break
    if not failed and not finished:
        out_valid[unique, taxel] = -_SEARCH_UNRESOLVED
        return
    # With zero margin the SDF domain can end exactly on the surface, and
    # float32 rounding leaves the field slightly negative on the domain face,
    # so the crossing lies just outside the searchable domain. Only when no
    # crossing was found, accept the outward domain face if the field there is
    # within tolerance of zero and increases outward. Taxels that already
    # project are unaffected.
    face_t = clipped[0]
    if not failed and best >= 1.0e29 and uncertain_distance >= 1.0e29 and face_t > -search_range:
        p_face = wp.min(wp.max(origin + inward * face_t, sdf.sdf_box_lower), sdf.sdf_box_upper)
        d_face = texture_sample_sdf(sdf, p_face)
        d_in = texture_sample_sdf(sdf, p_face + inward * (10.0 * tolerance))
        if wp.isfinite(d_face) and wp.isfinite(d_in) and d_face <= 0.0 and d_face >= -tolerance and d_in < d_face:
            out_points[unique, taxel] = p_face
            out_offset[unique, taxel] = face_t
            out_valid[unique, taxel] = 1
            return
    if not failed and wp.abs(best) > uncertain_distance + tolerance:
        out_valid[unique, taxel] = -_SEARCH_UNRESOLVED
        return
    if not failed and best < 1.0e29:
        out_points[unique, taxel] = origin + inward * best
        out_offset[unique, taxel] = best
        out_valid[unique, taxel] = 1


@wp.kernel(enable_backward=False)
def _counterpart_frames_kernel(
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[wp.int32],
    sensor_shapes: wp.array[wp.int32],
    counterpart_shapes: wp.array2d[wp.int32],
    skin_lower: wp.vec3,
    skin_upper: wp.vec3,
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    margin: float,
    out_frames: wp.array2d[wp.transform],
    out_active: wp.array2d[wp.int32],
):
    """Cache sensor-to-counterpart transforms and cull counterparts the skin cannot reach.

    ``shape_lower`` and ``shape_upper`` bound each counterpart in its frame: the
    SDF domain of a compliant shape, the scaled mesh of a rigid one.
    """
    sensor, k = wp.tid()
    counterpart = counterpart_shapes[sensor, k]
    if counterpart < 0:
        out_active[sensor, k] = 0
        return
    x_sensor = _shape_world_transform(body_q, shape_transform, shape_body, sensor_shapes[sensor])
    x_counterpart = _shape_world_transform(body_q, shape_transform, shape_body, counterpart)
    x = wp.transform_multiply(wp.transform_inverse(x_counterpart), x_sensor)
    out_frames[sensor, k] = x
    bmin = wp.vec3(1.0e30)
    bmax = wp.vec3(-1.0e30)
    for corner in range(8):
        cx = skin_lower[0]
        cy = skin_lower[1]
        cz = skin_lower[2]
        if corner & 1:
            cx = skin_upper[0]
        if corner & 2:
            cy = skin_upper[1]
        if corner & 4:
            cz = skin_upper[2]
        p = wp.transform_point(x, wp.vec3(cx, cy, cz))
        bmin = wp.min(bmin, p)
        bmax = wp.max(bmax, p)
    if check_aabb_overlap(bmin, bmax, 0.0, shape_lower[counterpart], shape_upper[counterpart], margin):
        out_active[sensor, k] = 1
    else:
        out_active[sensor, k] = 0


@functools.cache
def _make_tactile_kernel(pressure_func: Any, read_rigid: bool) -> Any:
    """Specialize the per-taxel kernel on the collision pipeline's pressure law.

    Cached per specialization, and each kernel gets its own module, so a second
    sensor compiles nothing and does not invalidate the shared sensor module.
    Only with ``read_rigid`` does the kernel contain the rigid readout, so
    sensors without rigid counterparts run the compliant code alone.
    """
    search_crossing = _make_crossing_search(pressure_func)

    @wp.kernel(enable_backward=False, module="unique")
    def tactile_kernel(
        reference: wp.array2d[wp.vec3],
        reference_valid: wp.array2d[wp.int32],
        reference_index: wp.array[wp.int32],
        outward: wp.array[wp.vec3],
        sensor_shapes: wp.array[wp.int32],
        counterpart_shapes: wp.array2d[wp.int32],
        counterpart_rigid: wp.array2d[wp.int32],
        counterpart_mesh: wp.array2d[wp.uint64],
        shape_scale: wp.array[wp.vec3],
        frames: wp.array2d[wp.transform],
        active: wp.array2d[wp.int32],
        sdfs: wp.array[TextureSDFData],
        pressure_data: Any,
        max_depth: float,
        intervals: int,
        iterations: int,
        tolerance: float,
        out_deformation: wp.array2d[wp.float32],
        out_status: wp.array2d[wp.int32],
    ):
        s, taxel = wp.tid()
        sensor = sensor_shapes[s]
        sensor_sdf = sdfs[sensor]
        ref = reference_index[s]
        if reference_valid[ref, taxel] != 1:
            out_deformation[s, taxel] = 0.0
            out_status[s, taxel] = wp.static(_NO_REFERENCE)
            return
        origin = reference[ref, taxel]
        inward = -wp.normalize(outward[taxel])
        best = float(0.0)
        status = int(0)
        sensor_ready = bool(False)
        sensor_pressure = float(0.0)
        for k in range(counterpart_shapes.shape[1]):
            other = counterpart_shapes[s, k]
            if other < 0:
                continue
            if wp.static(read_rigid):
                if counterpart_rigid[s, k] != 0:
                    if active[s, k] == 0:
                        continue
                    x = frames[s, k]
                    # No overlap gate: past a thin wall the undeformed skin
                    # point lies outside the object, yet the wall still indents it.
                    rigid = _rigid_crossing(
                        counterpart_mesh[s, k], shape_scale[other], x, sensor_sdf, origin, inward, max_depth
                    )
                    code = int(rigid[1])
                    if code == wp.static(_RIGID_HIT):
                        best = wp.max(best, rigid[0])
                        status = status | wp.static(_HIT)
                    elif code == wp.static(_RIGID_EXHAUSTED):
                        status = status | wp.static(_UNRESOLVED)
                    continue
            object_sdf = sdfs[other]
            x = frames[s, k]
            if active[s, k] == 0:
                continue
            p_object = wp.transform_point(x, origin)
            # Indentation requires the undeformed skin point to lie inside the
            # object; this rejects unrelated buried or backside intersections.
            if not _inside_box(p_object, object_sdf.sdf_box_lower, object_sdf.sdf_box_upper):
                continue
            d_object = texture_sample_sdf(object_sdf, p_object)
            if d_object >= 0.0:
                continue
            # Sample the sensor only once a counterpart passes the overlap gate.
            if not sensor_ready:
                d_sensor = texture_sample_sdf(sensor_sdf, origin)
                sensor_pressure = wp.static(pressure_func)(d_sensor, sensor, pressure_data)
                sensor_ready = True
            po = wp.static(pressure_func)(d_object, other, pressure_data)
            if sensor_pressure - po >= 0.0:
                # Overlap below reference precision, or a law with nonzero
                # surface pressure. Never invent a depth.
                status = status | wp.static(_UNRESOLVED)
                continue
            # A shape has no pressure outside its SDF domain, which may end on
            # its surface. A search that runs off a domain is repeated up to
            # where the ray leaves it.
            end = max_depth
            through = bool(False)
            result = wp.vec3(0.0)
            code = int(0)
            for attempt in range(2):
                result = search_crossing(
                    sensor_sdf,
                    object_sdf,
                    origin,
                    inward,
                    x,
                    sensor,
                    other,
                    pressure_data,
                    0.0,
                    end,
                    max_depth / float(intervals),
                    iterations,
                    tolerance,
                )
                code = int(result[2])
                if code != wp.static(_SEARCH_INVALID) or attempt == 1:
                    break
                sensor_exit = _domain_exit(sensor_sdf, origin, inward)
                object_exit = _domain_exit(object_sdf, p_object, wp.transform_vector(x, inward))
                through = sensor_exit <= object_exit
                end = wp.min(max_depth, wp.min(sensor_exit, object_exit))
                if end >= max_depth:
                    break
            # A search without a bracket still proves the balance is no
            # shallower than result[0], so the reading keeps that bound.
            if code == wp.static(_SEARCH_DEPTH_LIMIT):
                if end >= max_depth:
                    best = wp.max(best, result[0])
                    status = status | wp.static(_DEPTH_LIMIT)
                else:
                    if through:
                        best = wp.max(best, result[0])
                    status = status | wp.static(_GEOMETRIC_MISS)
                continue
            if code == wp.static(_SEARCH_INVALID):
                status = status | wp.static(_UNRESOLVED)
                continue
            if code == wp.static(_SEARCH_UNRESOLVED):
                best = wp.max(best, result[0])
                status = status | wp.static(_UNRESOLVED)
                continue
            if code == wp.static(_SEARCH_NONE):
                best = wp.max(best, result[0])
                status = status | wp.static(_GEOMETRIC_MISS)
                continue
            root = result[0]  # Negative endpoint, on the object-interior side.
            upper = result[1]
            ds = float(0.0)
            do = float(0.0)
            ps = float(0.0)
            # A sub-tolerance contact may bracket [0, depth]; refine only until
            # the lower endpoint is strictly compressive.
            for polish in range(iterations + 5):
                p_sensor = origin + inward * root
                q_object = wp.transform_point(x, p_sensor)
                ds = texture_sample_sdf(sensor_sdf, p_sensor)
                do = texture_sample_sdf(object_sdf, q_object)
                ps = wp.static(pressure_func)(ds, sensor, pressure_data)
                po = wp.static(pressure_func)(do, other, pressure_data)
                if (ds < 0.0 and do < 0.0 and ps > 0.0 and po > 0.0) or polish == iterations + 4:
                    break
                mid = (root + upper) * 0.5
                pm = origin + inward * mid
                qm = wp.transform_point(x, pm)
                dsm = texture_sample_sdf(sensor_sdf, pm)
                dom = texture_sample_sdf(object_sdf, qm)
                psm = wp.static(pressure_func)(dsm, sensor, pressure_data)
                pom = wp.static(pressure_func)(dom, other, pressure_data)
                if psm - pom < 0.0:
                    root = mid
                else:
                    upper = mid
            if ds < 0.0 and do < 0.0 and ps > 0.0 and po > 0.0:
                best = wp.max(best, root)
                status = status | wp.static(_HIT)
            else:
                status = status | wp.static(_GEOMETRIC_MISS)
        out_status[s, taxel] = status
        out_deformation[s, taxel] = best

    return tactile_kernel


class SensorTactile:
    """Tactile sensor reading normal skin deformation of compliant hydroelastic shapes.

    .. experimental::

    Each sensor is a hydroelastic shape (for example a fingertip pad) with a
    layout of taxels: points on or near its undeformed surface, each with an
    outward normal, given in the shape's local frame. At construction every
    taxel is projected along its normal onto the shape's undeformed SDF
    surface; the projection is done once per distinct SDF and shared by all
    worlds that use it.

    On :meth:`update`, each taxel marches inward from that reference point and
    finds where the sensor's and the touching object's hydroelastic pressures
    balance, using the same pressure law as the collision pipeline. That is
    where the deformed skin sits under the hydroelastic model. The distance
    from the reference point is reported in :attr:`deformation` [m]. It is zero
    when nothing touches. Resolved readings are within ``tolerance`` of that
    point: the reported point is the shallow end of the final search interval,
    where both shapes are still compressed. When several objects touch a taxel, the largest
    deformation is reported. This is a local normal-displacement readout, not
    an elastic skin or shear model, and it does not need contact surfaces from
    the collision pipeline.

    Objects a sensor can read are the hydroelastic shapes with an SDF, and the
    rigid hydroelastic meshes, that form a pair with it that the collision
    pipeline routes to hydroelastic contact, other sensing shapes included; ``counterpart_shapes`` restricts them. Pairs
    whose partner is not hydroelastic are not readable.

    A rigid object (:attr:`~newton.ShapeFlags.HYDROELASTIC_RIGID`) is read by
    casting the taxel's inward ray from its reference point against the
    object's mesh, up to ``max_depth``. The reading is the distance to the
    first crossing where the ray leaves the mesh, inside the undeformed sensor,
    on a face the rigid contact stage counts. The reference point need not lie
    inside the object, so a thin wall the undeformed skin has passed through
    still reads its near face. If 16 crossings are rejected and another lies
    within ``max_depth``, the object sets :attr:`Status.UNRESOLVED`; a ray with
    no accepted crossing sets no flag. The ray is not checked to stay inside
    the sensor before the crossing, and a wall thinner than the float32
    resolution of its mesh coordinates may not be read.

    Every taxel has a :attr:`status` made of :class:`Status` flags. With
    :attr:`Status.HIT` alone a reading is within ``tolerance`` of the true
    deformation. Any other flag marks a lower bound: the reading is the largest
    depth the search proved the skin to reach, against any object, and may be
    zero. Callers that need resolved readings mask on the
    flags; the example below shows two masks.

    The ``sensing_shapes`` and ``counterpart_shapes`` parameters accept label patterns; see
    :ref:`label-matching`. Sensor and object shapes need the hydroelastic flag
    and zero ``margin``; sensors and compliant objects also need texture SDFs,
    and sensors cannot be rigid. The collision pipeline must have a
    hydroelastic stage. The model's shapes, SDFs, contact pairs and the
    pipeline's pressure law are captured at construction; rebuild the sensor if
    they change. Poses and pressure-law material arrays are read live and are
    not checked: non-finite poses or SDF values give undefined readings.
    A rigid shape's scale is also fixed at construction: rebuild the pipeline
    and the sensor after changing it.

    Example:

        .. code-block:: python

            import numpy as np
            import newton
            from newton.sensors import SensorTactile

            # model: a finalized model whose "*/pad" shapes are hydroelastic
            pipeline = newton.CollisionPipeline(model)
            points = np.array([[0.0, 0.0, 0.01], [0.002, 0.0, 0.01]])  # pad-local [m]
            normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
            tactile = SensorTactile(model, pipeline, "*/pad", points, normals)

            # after each physics step
            tactile.update(state)
            depth = tactile.deformation.numpy()  # (sensor_count, taxel_count) [m]
            status = tactile.status.numpy()
            S = SensorTactile.Status
            # Accepts geometric misses, whose readings are lower bounds.
            valid = (status & (S.NO_REFERENCE | S.UNRESOLVED | S.DEPTH_LIMIT)) == 0
            strict = valid & ((status & S.GEOMETRIC_MISS) == 0)  # resolved readings and no contact only
    """

    class Status(enum.IntFlag):
        """Per-taxel status flags stored in :attr:`SensorTactile.status`."""

        NONE = 0
        """No contact; the deformation is a valid zero."""

        HIT = _HIT
        """A pressure balance, or a rigid object's crossing, was resolved for at least one object."""

        NO_REFERENCE = _NO_REFERENCE
        """The taxel has no reference point. Fixed at construction; the reading is zero."""

        UNRESOLVED = _UNRESOLVED
        """The pressure balance could not be isolated to ``tolerance``; the reading is a lower bound.

        This includes overlaps smaller than the reference projection error,
        about ``tolerance / 10``. For a rigid object it means the ray ran out
        of crossings to examine.
        """

        GEOMETRIC_MISS = _GEOMETRIC_MISS
        """The object overlaps the undeformed skin, but no balance inside both shapes was found: the search
        left the sensor, or the balance lies within float32 resolution of a surface.

        When the search left the sensor, the reading is at least the depth at which it did. Otherwise
        the miss adds no depth.
        """

        DEPTH_LIMIT = _DEPTH_LIMIT
        """The search reached ``max_depth`` while still inside the sensor; the reading is at least ``max_depth``."""

    deformation: wp.array2d[wp.float32]
    """Normal skin deformation [m] of each taxel, shape ``(sensor_count, taxel_count)``."""

    status: wp.array2d[wp.int32]
    """:class:`Status` flags of each taxel, shape ``(sensor_count, taxel_count)``."""

    sensing_indices: list[int]
    """Shape index of each sensor. Row ``i`` of :attr:`deformation` and :attr:`status` belongs to
    ``sensing_indices[i]``."""

    counterpart_indices: list[list[int]]
    """Shape indices each sensor can read, in ascending order. ``counterpart_indices[i]`` belongs to
    ``sensing_indices[i]`` and is empty when that sensor has no counterpart."""

    sensor_count: int
    """Number of sensing shapes."""

    taxel_count: int
    """Number of taxels on each sensing shape."""

    max_depth: float
    """Maximum inward search distance [m]. When not given at construction, it exceeds the largest sensor
    SDF domain diagonal."""

    tolerance: float
    """Accuracy of resolved readings [m]."""

    def __init__(
        self,
        model: Model,
        collision_pipeline: CollisionPipeline,
        sensing_shapes: str | list[str] | re.Pattern[str] | list[int],
        taxel_points: np.ndarray,
        taxel_normals: np.ndarray,
        *,
        counterpart_shapes: str | list[str] | re.Pattern[str] | list[int] | None = None,
        max_depth: float | None = None,
        tolerance: float = 1.0e-5,
        reference_search: float = 5.0e-3,
        verbose: bool | None = None,
    ):
        """Initialize SensorTactile.

        Args:
            model: The finalized model.
            collision_pipeline: Collision pipeline whose hydroelastic pressure law
                the sensor evaluates. A sensor reads only objects in pairs this
                pipeline routes to hydroelastic contact, so an explicit pair list
                applies to the sensor too. One exception: pairs that ``include_static_kinematic_pairs=False``
                drops are still read, so pose-driven kinematic bodies report
                tactile depth although the pipeline applies no force to them.
            sensing_shapes: Shapes carrying the taxel layout. Glob pattern, list of
                glob patterns, compiled regular expression, or list of shape indices.
            taxel_points: Taxel positions in the sensor shape's local frame [m],
                shape ``(taxel_count, 3)``. Each needs the undeformed surface within
                ``reference_search`` along its normal.
            taxel_normals: Outward taxel normals in the sensor shape's local frame,
                shape ``(taxel_count, 3)``. They are normalized internally.
            counterpart_shapes: Optional pattern or list of shape indices
                restricting the objects a sensor can read.
            max_depth: Maximum inward search distance [m]. Defaults to the largest
                sensor SDF domain diagonal, so a search ends by leaving the sensor.
                It also bounds the ray cast against rigid objects; with rigid
                objects, set it to the sensor's physical range.
            tolerance: Accuracy of resolved readings [m]. With :attr:`Status.HIT`
                alone, a reading lies within ``tolerance`` of the true deformation.
            reference_search: Distance [m] each taxel point is searched, along its
                normal, for the undeformed surface. Taxels that find none report
                :attr:`Status.NO_REFERENCE` and a warning gives their count.
            verbose: If True, log details. If False, suppress details. If None, log details when
                Warp's log level is debug.

        Raises:
            ValueError: If no sensor matches, the shapes or pipeline do not
                support hydroelastic sampling, the parameters are invalid, or no
                taxel of a sensing shape has a reference point.
        """
        self._model = model
        self._device = model.device

        with np.errstate(over="ignore"):
            points = np.asarray(taxel_points, dtype=np.float32)
            normals = np.asarray(taxel_normals, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("taxel_points must have shape (taxel_count, 3) with taxel_count > 0")
        if normals.shape != points.shape:
            raise ValueError("taxel_normals must have the same shape as taxel_points")
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise ValueError("taxel_points and taxel_normals must be finite")
        with np.errstate(over="ignore"):
            normal_lengths = np.linalg.norm(normals, axis=1)
        if not np.isfinite(normal_lengths).all() or np.any(normal_lengths < 1.0e-8):
            raise ValueError("taxel_normals must be nonzero and of finite length")
        lengths = {"tolerance": tolerance, "reference_search": reference_search}
        if max_depth is not None:
            lengths["max_depth"] = max_depth
        # The reference search spans twice this distance.
        lengths["reference_search"] = 2.0 * reference_search
        for name, value in lengths.items():
            # The kernels read these as float32.
            if not float(np.finfo(np.float32).tiny) <= value <= float(np.finfo(np.float32).max):
                raise ValueError(f"{name} must be finite and positive")
        reference_intervals = min(_MAX_INTERVALS, math.ceil(2.0 * reference_search / _SCAN_STEP))

        hydro = collision_pipeline.hydroelastic_sdf
        if hydro is None:
            raise ValueError("SensorTactile requires a collision pipeline with hydroelastic contact")
        if hydro.shape_material_kh is not model.shape_material_kh:
            raise ValueError("The collision pipeline must belong to the sensor's model")

        self._verbose = verbose if verbose is not None else wp.config.log_level <= wp.LOG_DEBUG
        matched = match_labels(model.shape_label, sensing_shapes)
        if not matched:
            raise ValueError(f"No sensing shapes matched {sensing_shapes!r}")
        if len(set(matched)) != len(matched):
            raise ValueError("sensing_shapes contains duplicates")
        if min(matched) < 0 or max(matched) >= model.shape_count:
            raise ValueError(f"sensing_shapes indices must be in [0, {model.shape_count})")
        self.sensing_indices = [int(shape) for shape in matched]
        self.sensor_count = len(self.sensing_indices)
        self.taxel_count = len(points)

        # Kernel layout: one row per sensor, padded with -1. The public view drops the padding.
        self._counterpart_table = self._resolve_counterparts(counterpart_shapes, collision_pipeline)
        self.counterpart_indices = [[int(shape) for shape in row if shape >= 0] for row in self._counterpart_table]
        self._validate_shapes()

        # Per-shape texture SDF descriptors, gathered once.
        shape_count = model.shape_count
        self._shape_sdf = wp.zeros(shape_count, dtype=TextureSDFData, device=self._device)
        wp.launch(
            cache_shape_texture_sdf_data_kernel,
            dim=shape_count,
            inputs=[model._texture_sdf_data, model._shape_sdf_index],
            outputs=[self._shape_sdf],
            device=self._device,
        )
        descriptors = self._shape_sdf.numpy()
        box_lower = np.asarray(descriptors["sdf_box_lower"], dtype=np.float32).reshape(shape_count, 3)
        box_upper = np.asarray(descriptors["sdf_box_upper"], dtype=np.float32).reshape(shape_count, 3)

        if max_depth is None:
            sizes = (box_upper - box_lower)[self.sensing_indices]
            max_depth = float(np.linalg.norm(sizes, axis=1).max()) + _SCAN_STEP
        self.max_depth = float(max_depth)
        self.tolerance = float(tolerance)
        self._intervals = min(_MAX_INTERVALS, math.ceil(self.max_depth / _SCAN_STEP))
        step = max(_SCAN_STEP, self.max_depth / self._intervals)
        self._iterations = max(1, math.ceil(math.log2(step / tolerance)) + 4)

        # Project taxels onto each distinct sensor SDF once.
        sdf_index = model._shape_sdf_index.numpy()
        _, first, inverse = np.unique(sdf_index[self.sensing_indices], return_index=True, return_inverse=True)
        representatives = np.asarray(self.sensing_indices, dtype=np.int32)[first]
        n_unique = len(representatives)
        self._points = wp.array(points, dtype=wp.vec3, device=self._device)
        self._normals = wp.array(normals, dtype=wp.vec3, device=self._device)
        # One row per distinct sensor SDF; _reference_index maps each sensor to its row.
        self._reference_points = wp.zeros((n_unique, self.taxel_count), dtype=wp.vec3, device=self._device)
        # Signed distance [m] from each given taxel point to its reference point along the inward normal.
        self._reference_offset = wp.zeros((n_unique, self.taxel_count), dtype=wp.float32, device=self._device)
        self._reference_valid = wp.zeros((n_unique, self.taxel_count), dtype=wp.int32, device=self._device)
        # Reference error stays an order of magnitude below the output tolerance.
        # Much tighter values cannot isolate taxels that lie exactly on a
        # sparse-grid seam, where neighboring cells round differently.
        reference_tolerance = self.tolerance * 0.1
        reference_inputs = [
            self._points,
            self._normals,
            wp.array(representatives, dtype=wp.int32, device=self._device),
            self._shape_sdf,
            float(reference_search),
            reference_intervals,
            max(24, self._iterations),
            reference_tolerance,
        ]
        outputs = [self._reference_points, self._reference_offset, self._reference_valid]
        wp.launch(
            _reference_points_kernel,
            dim=(n_unique, self.taxel_count),
            inputs=reference_inputs,
            outputs=outputs,
            device=self._device,
        )
        valid = self._reference_valid.numpy()
        if np.any(valid < 0) and reference_intervals < _MAX_INTERVALS:
            # A finer initial partition can resolve grazing float32 ambiguity.
            # Keep only references the retry proves with the same tolerance.
            reference_inputs[5] = min(_MAX_INTERVALS, reference_intervals * 10)
            retry = [wp.zeros_like(array) for array in outputs]
            wp.launch(
                _reference_points_kernel,
                dim=(n_unique, self.taxel_count),
                inputs=reference_inputs,
                outputs=retry,
                device=self._device,
            )
            accepted = (valid < 0) & (retry[2].numpy() == 1)
            for original_array, retry_array in zip(outputs, retry, strict=True):
                values = original_array.numpy()
                values[accepted] = retry_array.numpy()[accepted]
                original_array.assign(values)
            valid = self._reference_valid.numpy()
        if np.any(valid < 0):
            raise ValueError(
                f"Reference projection failed for {int(np.count_nonzero(valid < 0))} taxels; "
                "the sensor SDF is ambiguous or invalid near those taxels"
            )
        missing = int(np.count_nonzero(valid == 0))
        if missing:
            message = (
                f"{missing} of {valid.size} taxels have no undeformed sensor surface within "
                f"reference_search={reference_search} m along their normals; check the taxel frame and normals"
            )
            if not np.all(valid.any(axis=1)):
                raise ValueError(message)
            warnings.warn(message + "; they will report NO_REFERENCE", NewtonWarning, stacklevel=2)
        reference = self._reference_points.numpy()[valid == 1]
        self._skin_lower = wp.vec3(*reference.min(axis=0))
        self._skin_upper = wp.vec3(*reference.max(axis=0))
        self._reference_index = wp.array(inverse.astype(np.int32), dtype=wp.int32, device=self._device)

        self._sensing_shapes = wp.array(self.sensing_indices, dtype=wp.int32, device=self._device)
        self._counterpart_shapes = wp.array(self._counterpart_table, dtype=wp.int32, device=self._device)
        # Rigid counterparts are read from their mesh and culled by its scaled bounds.
        flags = model.shape_flags.numpy()
        shape_rigid = (flags & int(ShapeFlags.HYDROELASTIC_RIGID)) != 0
        counterparts = self._counterpart_table
        has_counterpart = counterparts >= 0
        rigid = np.where(has_counterpart, shape_rigid[np.maximum(counterparts, 0)], False)
        mesh_ptr = model.shape_source_ptr.numpy()
        # Per counterpart slot: 1 for a rigid mesh, and its Warp mesh id (0 for compliant counterparts).
        self._counterpart_rigid = wp.array(rigid.astype(np.int32), dtype=wp.int32, device=self._device)
        self._counterpart_mesh = wp.array(
            np.where(rigid, mesh_ptr[np.maximum(counterparts, 0)], 0).astype(np.uint64),
            dtype=wp.uint64,
            device=self._device,
        )
        scales = model.shape_scale.numpy()
        box_lower = box_lower.copy()
        box_upper = box_upper.copy()
        for shape in np.unique(counterparts[rigid]):
            mesh = model.shape_source[shape]
            scaled = np.asarray(mesh.vertices, dtype=np.float64) * scales[shape]
            box_lower[shape] = scaled.min(axis=0)
            box_upper[shape] = scaled.max(axis=0)
        self._shape_lower = wp.array(box_lower, dtype=wp.vec3, device=self._device)
        self._shape_upper = wp.array(box_upper, dtype=wp.vec3, device=self._device)
        max_counterparts = self._counterpart_table.shape[1]
        self._frames = wp.zeros((self.sensor_count, max_counterparts), dtype=wp.transform, device=self._device)
        self._active = wp.zeros((self.sensor_count, max_counterparts), dtype=wp.int32, device=self._device)
        self.deformation = wp.zeros((self.sensor_count, self.taxel_count), dtype=wp.float32, device=self._device)
        self.status = wp.zeros((self.sensor_count, self.taxel_count), dtype=wp.int32, device=self._device)

        self._pressure_data = hydro.pressure_data
        self._kernel = _make_tactile_kernel(hydro.pressure_func, bool(rigid.any()))

        if self._verbose:
            logger.info(
                "SensorTactile initialized: %d sensors, %d taxels, %d distinct sensor SDFs, up to %d counterparts",
                self.sensor_count,
                self.taxel_count,
                n_unique,
                max_counterparts,
            )

    def _resolve_counterparts(self, counterpart_shapes: Any, pipeline: CollisionPipeline) -> np.ndarray:
        """Collect, per sensor, the partners of the pipeline's hydroelastic pairs.

        The sensor reads exactly the pairs ``pipeline`` routes to hydroelastic
        contact, restricted to pairs touching a sensor shape, so it reports no
        deformation where the pipeline applies none.
        """
        model = self._model
        flags = model.shape_flags.numpy()
        world = model.shape_world.numpy()
        sdf_index = model._shape_sdf_index.numpy()
        is_hydro = (flags & int(ShapeFlags.HYDROELASTIC)) != 0
        sensors = np.asarray(self.sensing_indices, dtype=np.int64)
        is_sensor = np.zeros(model.shape_count, dtype=bool)
        is_sensor[sensors] = True
        explicit = pipeline.broad_phase_mode == "explicit"
        # The same enumeration the pipeline sizes its hydroelastic pair buffer from: its
        # explicit pair array, or the pairs the NXN and SAP broad phases can emit.
        if explicit:
            pairs = _shape_contact_pairs_for_mask(model, is_hydro, shape_pairs=pipeline.shape_pairs_filtered)
        else:
            pairs = _shape_contact_pair_broad_phase_topology(model).build_pairs(is_hydro)
        pairs = pairs.astype(np.int64)
        # Shapes on one body, and two static shapes, never collide, so the pipeline never routes them.
        body = model.shape_body.numpy()
        pairs = pairs[body[pairs[:, 0]] != body[pairs[:, 1]]]
        # Each pair read from both ends: (sensor, partner).
        sensor = np.concatenate([pairs[:, 0], pairs[:, 1]])
        other = np.concatenate([pairs[:, 1], pairs[:, 0]])
        is_rigid = is_hydro & ((flags & int(ShapeFlags.HYDROELASTIC_RIGID)) != 0)
        keep = is_sensor[sensor] & is_hydro[other] & ((sdf_index[other] >= 0) | is_rigid[other])
        if not explicit:
            # An explicit pair list may pair worlds on purpose; otherwise one side is global or both share a world.
            keep &= (world[other] == -1) | (world[sensor] == -1) | (world[other] == world[sensor])
        if counterpart_shapes is not None:
            allowed = match_labels(model.shape_label, counterpart_shapes)
            if not len(allowed):
                raise ValueError(f"No counterpart shapes matched {counterpart_shapes!r}")
            if min(allowed) < 0 or max(allowed) >= model.shape_count:
                raise ValueError(f"counterpart_shapes indices must be in [0, {model.shape_count})")
            allowed = np.asarray(allowed, dtype=np.int64)
            is_allowed = np.zeros(model.shape_count, dtype=bool)
            is_allowed[allowed] = True
            keep &= is_allowed[other]
        row_of = np.full(model.shape_count, -1, dtype=np.int64)
        row_of[sensors] = np.arange(len(sensors))
        rows = np.unique(np.column_stack([row_of[sensor[keep]], other[keep]]), axis=0)
        width = max(1, int(np.bincount(rows[:, 0], minlength=1).max()) if len(rows) else 1)
        table = np.full((self.sensor_count, width), -1, dtype=np.int32)
        if len(rows):
            # rows is sorted by (row, shape); place each shape at its rank within the row.
            starts = np.searchsorted(rows[:, 0], rows[:, 0])
            table[rows[:, 0], np.arange(len(rows)) - starts] = rows[:, 1]
        return table

    def _validate_shapes(self):
        """Check that sensors and counterparts support hydroelastic sampling."""
        model = self._model
        used = np.unique(np.concatenate([np.asarray(self.sensing_indices), self._counterpart_table.reshape(-1)]))
        used = used[used >= 0]
        if np.any(used >= model.shape_count):
            raise ValueError("Sensor shape index is out of range")
        flags = model.shape_flags.numpy()
        sdf_index = model._shape_sdf_index.numpy()
        is_rigid = (flags & int(ShapeFlags.HYDROELASTIC_RIGID)) != 0
        rigid_sensors = [int(s) for s in self.sensing_indices if is_rigid[s]]
        if rigid_sensors:
            raise ValueError(
                f"Sensing shapes {rigid_sensors} are rigid hydroelastic shapes; a rigid shape can only be "
                "read as a counterpart, sensing shapes must be compliant shapes with a texture SDF"
            )
        # Rigid objects are read by ray casting their mesh and need no SDF.
        mesh_ptr = model.shape_source_ptr.numpy()
        required = int(ShapeFlags.HYDROELASTIC | ShapeFlags.COLLIDE_SHAPES)
        bad = [int(s) for s in used if (int(flags[s]) & required) != required or (is_rigid[s] and mesh_ptr[s] == 0)]
        if bad:
            raise ValueError(
                f"Shapes {bad} must be collidable and hydroelastic, and rigid hydroelastic shapes need a mesh"
            )
        # The reference surface and overlap gate use the raw SDF zero set; a
        # nonzero margin shifts the pipeline's pressure interface away from it.
        margins = model.shape_margin.numpy()[used]
        if not np.all(margins == 0.0):
            raise ValueError("SensorTactile requires zero shape margin on sensors and the objects they read")
        # HydroelasticSDF already rejects a missing texture SDF and an unbaked non-unit scale.
        descriptors = model._texture_sdf_data.numpy()
        for shape in used:
            if is_rigid[shape]:
                continue  # Rays are cast in unscaled mesh coordinates.
            sdf = descriptors[sdf_index[shape]]
            lower, upper = np.asarray(sdf["sdf_box_lower"]), np.asarray(sdf["sdf_box_upper"])
            if not (np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower < upper)):
                raise ValueError(f"Shape {int(shape)} has an empty or non-finite SDF domain")

    def update(self, state: State):
        """Update :attr:`deformation` and :attr:`status` from the current body poses.

        Performs no host synchronization, so it can be captured in a CUDA graph.

        Args:
            state: Simulation state providing ``body_q``.
        """
        model = self._model
        wp.launch(
            _counterpart_frames_kernel,
            dim=self._frames.shape,
            inputs=[
                state.body_q,
                model.shape_transform,
                model.shape_body,
                self._sensing_shapes,
                self._counterpart_shapes,
                self._skin_lower,
                self._skin_upper,
                self._shape_lower,
                self._shape_upper,
                self.max_depth,
            ],
            outputs=[self._frames, self._active],
            device=self._device,
        )
        wp.launch(
            self._kernel,
            dim=(self.sensor_count, self.taxel_count),
            inputs=[
                self._reference_points,
                self._reference_valid,
                self._reference_index,
                self._normals,
                self._sensing_shapes,
                self._counterpart_shapes,
                self._counterpart_rigid,
                self._counterpart_mesh,
                model.shape_scale,
                self._frames,
                self._active,
                self._shape_sdf,
                self._pressure_data,
                self.max_depth,
                self._intervals,
                self._iterations,
                self.tolerance,
            ],
            outputs=[self.deformation, self.status],
            device=self._device,
            # Fewer threads per block lowers register pressure for this
            # branch-heavy kernel.
            block_dim=32,
        )
