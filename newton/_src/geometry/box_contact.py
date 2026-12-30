# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Finite box contacts from the separating axes of the two boxes."""

import warp as wp

from .multicontact import EPS, MAX_CLIP_VERTEX_MERGE_DISTANCE
from .penetration import _axis, _box_box_feature
from .simplex_solver import FLOAT32_EPS

# Low bits hold a dense, one-based slot. Full faces can reuse a material corner.
BOX_FACE_SLOT = wp.constant(1 << 3)

# The intersection of two projected rectangles has at most eight vertices.
_BoxRows = wp.types.matrix(shape=(8, 4), dtype=wp.float32)


@wp.struct
class BoxContactCandidates:
    """World midpoints and signed separations before gap filtering."""

    normal: wp.vec3
    rows: _BoxRows
    count: int
    complete_face: bool
    merge_distance: float


@wp.struct
class BoxContactPatch:
    """At most four retained contacts, deepest first."""

    normal: wp.vec3
    rows: wp.mat44
    count: int
    complete_face: bool


@wp.func
def _row(point: wp.vec3, gap: float) -> wp.vec4:
    return wp.vec4(point[0], point[1], point[2], gap)


@wp.func
def _clip_side(src: wp.array[wp.vec3], count: int, dst: wp.array[wp.vec3], axis: int, bound: float, sign: float) -> int:
    """Clip in a reference face's tangent coordinates. The third coordinate is the gap."""
    size = int(0)
    if count > 0:
        start = src[count - 1]
        a = sign * start[axis] - bound
        for i in range(count):
            end = src[i]
            b = sign * end[axis] - bound
            # A point on a boundary is emitted as a vertex, never a second
            # time as the intersection of the segment with that boundary.
            if (a < 0.0 and b > 0.0) or (b < 0.0 and a > 0.0):
                point = start + (end - start) * (a / (a - b))
                point[axis] = sign * bound
                dst[size] = point
                size += 1
            if b <= 0.0:
                dst[size] = end
                size += 1
            start = end
            a = b
    return size


@wp.func
def _face_contacts(
    ref: wp.transform,
    half: wp.vec3,
    incident: wp.transform,
    extent: wp.vec3,
    axis: int,
) -> BoxContactCandidates:
    """Clip the most opposed incident face against all four sides of the reference face."""
    rotation = wp.transform_get_rotation(ref)
    center = wp.transform_get_translation(ref)
    offset = wp.quat_rotate_inv(rotation, wp.transform_get_translation(incident) - center)
    relative = wp.quat_inverse(rotation) * wp.transform_get_rotation(incident)
    sign = wp.sign(offset[axis])
    normal = sign * _axis(axis)
    direction = wp.quat_rotate_inv(relative, -normal)
    face = int(wp.argmax(wp.abs(direction)))
    u = (axis + 1) % 3
    v = (axis + 2) % 3
    i = (face + 1) % 3
    j = (face + 2) % 3
    polygon = wp.zeros(shape=(8,), dtype=wp.vec3)
    inside = bool(True)
    for k in range(4):
        corner = wp.vec3()
        corner[face] = wp.sign(direction[face]) * extent[face]
        corner[i] = extent[i] if k == 1 or k == 2 else -extent[i]
        corner[j] = extent[j] if k >= 2 else -extent[j]
        local = wp.quat_rotate(relative, corner)
        x = offset[u] + local[u]
        y = offset[v] + local[v]
        # Subtract the reference support before adding the corner offset.
        gap = (sign * offset[axis] - half[axis]) + sign * local[axis]
        polygon[k] = wp.vec3(x, y, gap)
        inside = inside and wp.abs(x) <= half[u] and wp.abs(y) <= half[v]

    count = int(4)
    if not inside:
        tmp = wp.zeros(shape=(8,), dtype=wp.vec3)
        count = _clip_side(polygon, count, tmp, 0, half[u], 1.0)
        count = _clip_side(tmp, count, polygon, 0, half[u], -1.0)
        count = _clip_side(polygon, count, tmp, 1, half[v], 1.0)
        count = _clip_side(tmp, count, polygon, 1, half[v], -1.0)

    result = BoxContactCandidates()
    result.normal = wp.quat_rotate(rotation, normal)
    result.count = count
    # A zero in-plane extent collapses a rectangle to a segment or a
    # point. Let the ordinary distance reduction remove equal endpoints.
    result.complete_face = inside and extent[i] > 0.0 and extent[j] > 0.0
    if not inside:
        # Match the sliver policy of the convex manifold. Bound merging by
        # the input face widths so a thin box keeps its two supporting sides.
        width = wp.min(wp.min(half[u], half[v]), wp.min(extent[i], extent[j]))
        result.merge_distance = wp.min(width, MAX_CLIP_VERTEX_MERGE_DISTANCE)
    rows = _BoxRows()
    for k in range(count):
        point = polygon[k]
        local_center = wp.vec3()
        local_center[u] = point[0]
        local_center[v] = point[1]
        local_center[axis] = sign * (half[axis] + 0.5 * point[2])
        rows[k] = _row(center + wp.quat_rotate(rotation, local_center), point[2])
    result.rows = rows
    return result


@wp.func
def _crossed_edges(
    pose: wp.transform,
    half_a: wp.vec3,
    half_b: wp.vec3,
    rotation: wp.quat,
    position: wp.vec3,
    normal: wp.vec3,
    feature: int,
    tol: float,
) -> BoxContactCandidates:
    """Intersect projected support lines and certify finite edge parameters."""
    i = (feature - 6) // 3
    j = (feature - 6) % 3
    u = _axis(i)
    v = wp.transpose(wp.quat_to_matrix(rotation))[j]
    a = wp.cw_mul(wp.sign(normal), half_a)
    b = wp.cw_mul(wp.sign(wp.quat_rotate_inv(rotation, -normal)), half_b)
    a[i] = 0.0
    b[j] = 0.0
    b = position + wp.quat_rotate(rotation, b)
    result = BoxContactCandidates()
    det = wp.dot(wp.cross(u, v), normal)
    if det == 0.0:
        return result
    sa = wp.dot(wp.cross(b - a, v), normal) / det
    sb = wp.dot(wp.cross(b - a, u), normal) / det
    if wp.abs(sa) > half_a[i] + tol or wp.abs(sb) > half_b[j] + tol:
        return result
    result.normal = wp.transform_vector(pose, normal)
    gap = wp.dot(b - a, normal)
    center = 0.5 * (a + sa * u + b + sb * v)
    rows = _BoxRows()
    rows[0] = _row(wp.transform_point(pose, center), gap)
    result.count = 1

    # The projected edges diverge by |sin(angle)| per unit length.
    # Retain the finite line band within the same surface tolerance as
    # trim_all_in_place, collapsing a short band to the exact crossing.
    span = EPS / wp.abs(det)
    if 2.0 * span >= wp.min(wp.min(half_a[i], half_b[j]), MAX_CLIP_VERTEX_MERGE_DISTANCE):
        other = -sb * wp.dot(u, v)
        radius = half_b[j] * wp.abs(wp.dot(u, v))
        lo = wp.max(-half_a[i] - sa, other - radius)
        hi = wp.min(half_a[i] - sa, other + radius)
        start = wp.max(lo, -span)
        end = wp.min(hi, span)
        if end - start >= wp.min(0.5 * (hi - lo), MAX_CLIP_VERTEX_MERGE_DISTANCE) and end - start > EPS:
            rows[0] = _row(wp.transform_point(pose, center + start * u), gap)
            rows[1] = _row(wp.transform_point(pose, center + end * u), gap)
            result.count = 2
    result.rows = rows
    return result


@wp.func(inline=False)
def _closest_box_features(
    half_a: wp.vec3, half_b: wp.vec3, rotation: wp.quat, position: wp.vec3
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
    """Find rim witnesses in A's frame when the SAT distance bound is unattainable.

    Both a face-interior minimum and a minimum inside two nonparallel
    edges attain a separating-axis bound. All other minima include a
    vertex of at least one box, including both ends of parallel edges.
    """
    pa = wp.vec3()
    pb = wp.vec3()
    span = wp.vec3()
    best = float(wp.inf)
    # Equal closest displacements can differ by frame-conversion roundoff.
    tol_sq = (8.0 * FLOAT32_EPS) ** 2.0 * (wp.length_sq(half_a) + wp.length_sq(half_b))
    vertex_count = int(16)
    for i in range(vertex_count):
        signs = wp.vec3(1.0 if i & 1 else -1.0, 1.0 if i & 2 else -1.0, 1.0 if i & 4 else -1.0)
        if i < 8:
            a = wp.cw_mul(signs, half_a)
            local = wp.quat_rotate_inv(rotation, a - position)
            b = a + wp.quat_rotate(rotation, wp.min(half_b, wp.max(-half_b, local)) - local)
        else:
            b = position + wp.quat_rotate(rotation, wp.cw_mul(signs, half_b))
            a = wp.min(half_a, wp.max(-half_a, b))

        delta = b - a
        gap_sq = wp.length_sq(delta)
        if best < wp.inf and wp.length_sq(delta - (pb - pa)) <= tol_sq:
            if wp.length_sq(a - pa) > wp.length_sq(span):
                span = a - pa
        elif gap_sq < best:
            best = gap_sq
            pa = a
            pb = b
            span = wp.vec3()
    return pa, pb, span


@wp.func(inline=False)
def box_contact_candidates(
    pose_a: wp.transform, half_a: wp.vec3, pose_b: wp.transform, half_b: wp.vec3, cutoff: float
) -> BoxContactCandidates:
    """Use all face and crossed-edge axes. A separating gap only bounds the true distance."""
    qa = wp.transform_get_rotation(pose_a)
    qb = wp.transform_get_rotation(pose_b)
    delta = wp.transform_get_translation(pose_b) - wp.transform_get_translation(pose_a)
    position = wp.quat_rotate_inv(qa, delta)
    rotation = wp.quat_inverse(qa) * qb
    normal, depth, feature = _box_box_feature(half_a, half_b, rotation, position, prefer_face=True)
    tol = 8.0 * FLOAT32_EPS * (wp.length(half_a) + wp.length(half_b))
    if depth + tol < -wp.max(0.0, cutoff):
        return BoxContactCandidates()

    contacts = BoxContactCandidates()
    # Parallel supporting faces can certify the same axis in either
    # frame. Clip the smaller face against the larger one so identical
    # physical corners keep their identity when the pair order changes.
    local_b = wp.quat_rotate_inv(rotation, normal)
    ia = int(wp.argmax(wp.abs(normal)))
    ib = int(wp.argmax(wp.abs(local_b)))
    align_sq = (8.0 * FLOAT32_EPS) ** 2.0
    face_a = wp.length_sq(wp.cross(normal, _axis(ia))) <= align_sq
    face_b = wp.length_sq(wp.cross(local_b, _axis(ib))) <= align_sq
    if face_a and face_b:
        area_a = half_a[(ia + 1) % 3] * half_a[(ia + 2) % 3]
        area_b = half_b[(ib + 1) % 3] * half_b[(ib + 2) % 3]
        feature = ia if area_a >= area_b else ib + 3
    elif face_a:
        feature = ia
    elif face_b:
        feature = ib + 3

    if feature >= 6:
        contacts = _crossed_edges(pose_a, half_a, half_b, rotation, position, normal, feature, tol)
        if contacts.count > 0:
            return contacts
    else:
        if feature < 3:
            contacts = _face_contacts(pose_a, half_a, pose_b, half_b, feature)
        else:
            contacts = _face_contacts(pose_b, half_b, pose_a, half_a, feature - 3)
            contacts.normal = -contacts.normal
        if contacts.count > 0:
            if depth >= 0.0:
                return contacts
            for k in range(contacts.count):
                if contacts.rows[k, 3] <= -depth + tol:
                    return contacts

    # For disjoint features the largest SAT gap can underestimate the
    # Euclidean distance. At a degenerate overlap, first move B to the
    # supporting plane, then undo that translation on its witness.
    shift = wp.max(depth, 0.0) * normal
    a, b, span = _closest_box_features(half_a, half_b, rotation, position + shift)
    b -= shift
    distance = -depth
    if depth <= 0.0:
        distance = wp.length(b - a)
        if distance > 0.0:
            normal = (b - a) / distance
    contacts.normal = wp.quat_rotate(qa, normal)
    contacts.count = 1
    contacts.complete_face = False
    rows = _BoxRows()
    midpoint = 0.5 * (a + b)
    rows[0] = _row(wp.transform_point(pose_a, midpoint), distance)
    if wp.length_sq(span) > EPS * EPS:
        rows[1] = _row(wp.transform_point(pose_a, midpoint + span), distance)
        contacts.count = 2
    contacts.rows = rows
    return contacts


@wp.func
def reduce_box_contacts(candidates: BoxContactCandidates, mask: int, margin: float) -> BoxContactPatch:
    """Keep the deepest admissible support and distribute remaining points over the patch."""
    patch = BoxContactPatch()
    patch.normal = candidates.normal
    patch.complete_face = candidates.complete_face
    rows = wp.mat44()
    count = int(0)
    if candidates.complete_face:
        gaps = wp.vec4(wp.inf)
        for i in range(4):
            if (mask & (1 << i)) != 0:
                gaps[i] = candidates.rows[i, 3]
                count += 1
        for i in range(count):
            k = int(wp.argmin(gaps))
            rows[i] = candidates.rows[k]
            gaps[k] = wp.inf
        patch.count = count
        patch.rows = rows
        return patch

    # Fill physical support first, then the margin layer and finally
    # speculative rows. Within a layer, spread excess points over the patch.
    while mask != 0 and count < 4:
        selected = int(-1)
        best = float(-wp.inf)
        best_layer = int(-1)
        for i in range(candidates.count):
            if (mask & (1 << i)) != 0:
                value = candidates.rows[i]
                gap = value[3]
                distance_sq = float(wp.inf)
                for j in range(count):
                    delta = value - rows[j]
                    delta[3] = 0.0
                    distance_sq = wp.min(distance_sq, wp.dot(delta, delta))
                if distance_sq <= candidates.merge_distance * candidates.merge_distance:
                    mask &= ~(1 << i)
                    continue
                score = -gap if count == 0 or candidates.count <= 4 else distance_sq
                layer = int(gap <= 0.0) + int(gap <= margin)
                if layer > best_layer or (layer == best_layer and score > best):
                    best = score
                    selected = i
                    best_layer = layer
        if selected < 0:
            break
        rows[count] = candidates.rows[selected]
        mask &= ~(1 << selected)
        count += 1
    patch.rows = rows
    patch.count = count
    return patch


@wp.func
def box_contact_manifold(
    pose_a: wp.transform, half_a: wp.vec3, pose_b: wp.transform, half_b: wp.vec3, cutoff: float, margin: float = 0.0
) -> BoxContactPatch:
    """Recompute the current finite patch for the available retained slots."""
    candidates = box_contact_candidates(pose_a, half_a, pose_b, half_b, cutoff)
    return reduce_box_contacts(candidates, (1 << candidates.count) - 1, margin)
