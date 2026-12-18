# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Transport finite box contacts without changing the collision buffer or its generation."""

import warp as wp

from ..math import orthonormal_basis
from .multicontact import (
    BOX_FACE_SLOT,
    COS_DEEPEST_CONTACT_THRESHOLD_ANGLE,
    EPS,
    _project_box_face,
    _reduce_box_polygon,
    approx_max_quadrilateral_area_with_calipers,
    body_projector_project,
    remove_zero_length_edges,
    trim_all_in_place,
)
from .penetration import _box_box_depth, _box_box_feature


@wp.func
def box_pair_motion(
    pose_a: wp.transform, pose_b: wp.transform, old_a: wp.transform, old_b: wp.transform, normal: wp.vec3
) -> tuple[bool, wp.vec3]:
    """Test relative motion from detection poses, independent of the witnesses."""
    qa = wp.transform_get_rotation(pose_a)
    qb = wp.transform_get_rotation(pose_b)
    a = wp.transform_get_rotation(old_a)
    b = wp.transform_get_rotation(old_b)
    delta = wp.transform_get_translation(pose_b) - wp.transform_get_translation(pose_a)
    old = wp.transform_get_translation(old_b) - wp.transform_get_translation(old_a)
    if wp.dot(qa - a, qa - a) == 0.0 and wp.dot(qb - b, qb - b) == 0.0:
        return wp.length_sq(delta - old) > 0.0, normal

    # All witnesses and their normal move together under a rigid change of
    # frame. Compare quaternions up to sign, allowing float32 roundoff.
    rotation = qa * wp.quat_inverse(a)
    other = rotation * b
    diff = other - qb if wp.dot(other, qb) >= 0.0 else other + qb
    if wp.dot(diff, diff) <= 1.0e-12 and wp.length_sq(normal) > 0.0:
        if wp.length_sq(delta - wp.quat_rotate(rotation, old)) <= 1.0e-12 * wp.length_sq(old):
            return False, wp.quat_rotate(rotation, normal)
    return True, normal


@wp.func
def _covered_face(
    reference: wp.transform,
    half: wp.vec3,
    other: wp.transform,
    extent: wp.vec3,
    old_reference: wp.transform,
    old_other: wp.transform,
    old_normal: wp.vec3,
) -> tuple[wp.vec3, int, bool]:
    """Certify a reference face and decide whether its material corners still apply."""
    old_rotation = wp.transform_get_rotation(old_reference)
    direction = wp.quat_rotate_inv(old_rotation, old_normal)
    axis = int(wp.argmax(wp.abs(direction)))
    if wp.abs(direction[axis]) < COS_DEEPEST_CONTACT_THRESHOLD_ANGLE:
        return wp.vec3(), -1, False
    u = (axis + 1) % 3
    v = (axis + 2) % 3
    face = wp.vec3()
    face[axis] = wp.sign(direction[axis])
    rotation = wp.transform_get_rotation(reference)
    local = wp.quat_rotate_inv(rotation, wp.transform_get_translation(other) - wp.transform_get_translation(reference))
    along = local[axis] * face[axis]
    room = half - wp.abs(local)
    if along < 0.0 or room[u] <= 0.0 or room[v] <= 0.0:
        return wp.vec3(), -1, False

    # A ball of radius d around the deepest vertex inside the reference
    # certifies the penetrating depth d. The vertex's tangential and axial
    # offsets sum to at most sqrt(2) times its radius. A smaller support
    # needs the oriented footprint and an explicit minimum-axis check.
    spare = wp.min(room[u], room[v])
    radius_sq = wp.length_sq(extent)
    clearance = along - half[axis]
    bound = spare + clearance
    relative = wp.quat_inverse(rotation) * wp.transform_get_rotation(other)
    if spare * spare < radius_sq or along * along < radius_sq or bound < 0.0 or bound * bound < 2.0 * radius_sq:
        r = wp.quat_to_matrix(relative)
        if wp.dot(wp.abs(r[u]), extent) >= room[u] or wp.dot(wp.abs(r[v]), extent) >= room[v]:
            return wp.vec3(), -1, False
        depth = wp.dot(wp.abs(r[axis]), extent) - clearance
        if depth > 0.0:
            _, minimum = _box_box_depth(half, extent, relative, local)
            if depth > minimum + EPS:
                return wp.vec3(), -1, False

    normal = wp.quat_rotate(rotation, face)
    old_local = wp.quat_rotate_inv(
        old_rotation, wp.transform_get_translation(old_other) - wp.transform_get_translation(old_reference)
    )
    old_n = wp.quat_rotate_inv(wp.transform_get_rotation(old_other), wp.quat_rotate(old_rotation, face))
    new_n = wp.quat_rotate_inv(wp.transform_get_rotation(other), normal)
    if wp.length_sq(old_n - new_n) <= 1.0e-12:
        old_spare = half - wp.abs(old_local)
        old_r = wp.quat_to_matrix(wp.quat_inverse(old_rotation) * wp.transform_get_rotation(old_other))
        if wp.dot(wp.abs(old_r[u]), extent) < old_spare[u] and wp.dot(wp.abs(old_r[v]), extent) < old_spare[v]:
            return normal, axis, True
    return normal, axis, False


@wp.func
def _incident_box_corner(pose: wp.transform, half: wp.vec3, normal: wp.vec3, slot: int) -> wp.vec3:
    """Rebuild a changed face deepest first within the original row count."""
    direction = wp.quat_rotate_inv(wp.transform_get_rotation(pose), normal)
    axis = int(wp.argmax(wp.abs(direction)))
    u = (axis + 1) % 3
    v = (axis + 2) % 3
    if wp.abs(direction[u]) * half[u] > wp.abs(direction[v]) * half[v]:
        u, v = v, u
    corner = -wp.cw_mul(wp.sign(direction), half)
    if slot & 1:
        corner[u] = -corner[u]
    if slot & 2:
        corner[v] = -corner[v]
    return wp.transform_point(pose, corner)


@wp.func(inline=False)
def _refresh_box_pair(
    pose_a: wp.transform,
    half_a: wp.vec3,
    pose_b: wp.transform,
    half_b: wp.vec3,
    point_a: wp.vec3,
    point_b: wp.vec3,
    n: wp.vec3,
    slot: int,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, bool]:
    """Rebuild lost features within the retained pair's existing row budget."""
    qa = wp.transform_get_rotation(pose_a)
    qb = wp.transform_get_rotation(pose_b)
    delta = wp.transform_get_translation(pose_b) - wp.transform_get_translation(pose_a)
    pos21 = wp.quat_rotate_inv(qa, delta)
    rotation = wp.quat_inverse(qa) * qb
    direction, depth, feature = _box_box_feature(half_a, half_b, rotation, pos21, prefer_face=True)
    separation = wp.dot(point_b - point_a, n)
    if depth < -wp.max(0.0, separation):
        return point_a, point_b, n, False
    if feature >= 6:
        # Crossed support edges give one independent normal line.
        if slot != 0:
            return point_a, point_b, n, False
        i = (feature - 6) // 3
        j = (feature - 6) % 3
        r = wp.quat_to_matrix(rotation)
        u = wp.vec3()
        u[i] = 1.0
        v = wp.transpose(r)[j]
        a = wp.cw_mul(wp.sign(direction), half_a)
        b = wp.cw_mul(wp.sign(wp.quat_rotate_inv(rotation, -direction)), half_b)
        a[i] = 0.0
        b[j] = 0.0
        b = pos21 + wp.quat_rotate(rotation, b)
        denom = wp.dot(wp.cross(u, v), direction)
        if wp.abs(denom) < 1.0e-7:
            return point_a, point_b, n, False
        sa = wp.dot(wp.cross(b - a, v), direction) / denom
        sb = wp.dot(wp.cross(b - a, u), direction) / denom
        if wp.abs(sa) > half_a[i] + EPS or wp.abs(sb) > half_b[j] + EPS:
            return point_a, point_b, n, False
        return (
            wp.transform_point(pose_a, a + sa * u),
            wp.transform_point(pose_a, b + sb * v),
            wp.quat_rotate(qa, direction),
            True,
        )

    # Use the detector's face projection, winding and support reduction.
    # The existing slot count can be smaller than the new polygon.
    tangent_x, tangent_y = orthonormal_basis(direction)
    polygon = wp.zeros(shape=(10,), dtype=wp.vec2f)
    clip = wp.array(ptr=polygon.ptr + wp.uint64(5 * 8), shape=(5,), dtype=wp.vec2f)
    projector_a = _project_box_face(
        half_a, wp.quat_identity(), wp.vec3(), direction, wp.vec3(), tangent_x, tangent_y, False, clip
    )
    projector_b = _project_box_face(
        half_b,
        rotation,
        pos21,
        wp.quat_rotate_inv(rotation, -direction),
        wp.vec3(),
        tangent_x,
        tangent_y,
        True,
        polygon,
    )
    count = trim_all_in_place(clip, 4, polygon, 4, 0.0, 0.0)
    count = remove_zero_length_edges(polygon, count, EPS)
    indices = wp.vec4i(0, 1, 2, 3)
    if count > 4:
        count = _reduce_box_polygon(
            polygon, count, wp.vec3(), tangent_x, tangent_y, direction, projector_a, projector_b, 0.0
        )
        if count > 4:
            indices = approx_max_quadrilateral_area_with_calipers(polygon, count)
            count = 4
    if slot >= count:
        return point_a, point_b, n, False

    # Assign available slots by increasing gap. In particular a single
    # witness must follow the new extremum after a pivot about the old one.
    gaps = wp.vec4(wp.inf)
    for idx in range(count):
        xy = polygon[indices[idx]]
        pt = tangent_x * xy[0] + tangent_y * xy[1]
        a_local = body_projector_project(projector_a, pt, direction)
        b_local = body_projector_project(projector_b, pt, direction)
        gaps[idx] = wp.dot(b_local - a_local, direction)
    for _ in range(slot):
        gaps[int(wp.argmin(gaps))] = wp.inf
    xy = polygon[indices[int(wp.argmin(gaps))]]
    pt = tangent_x * xy[0] + tangent_y * xy[1]
    pa = body_projector_project(projector_a, pt, direction)
    pb = body_projector_project(projector_b, pt, direction)
    return wp.transform_point(pose_a, pa), wp.transform_point(pose_a, pb), wp.quat_rotate(qa, direction), True


@wp.func
def transport_box_contact(
    pose_a: wp.transform,
    half_a: wp.vec3,
    pose_b: wp.transform,
    half_b: wp.vec3,
    point_a: wp.vec3,
    point_b: wp.vec3,
    normal: wp.vec3,
    slot: int,
    old_a: wp.transform,
    old_b: wp.transform,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, bool]:
    """Reproject an incident witness onto the current finite reference face.

    The inputs are the shape poses and transported surface witnesses in world
    space. Return both surface points, the A-to-B normal and whether this row
    can still support a constraint. A cached pair cannot discover new pairs.
    """
    # Only a full incident polygon identifies material corners. A
    # separate deepest witness can duplicate an endpoint of a segment.
    material = (slot & BOX_FACE_SLOT) != 0
    slot = slot & (BOX_FACE_SLOT - 1)
    outward, k, slide = _covered_face(pose_a, half_a, pose_b, half_b, old_a, old_b, normal)
    if k >= 0:
        incident = point_b if slide and material else _incident_box_corner(pose_b, half_b, outward, slot)
        gap = wp.dot(incident - wp.transform_get_translation(pose_a), outward) - half_a[k]
        return incident - gap * outward, incident, outward, slot < 4
    outward, k, slide = _covered_face(pose_b, half_b, pose_a, half_a, old_b, old_a, -normal)
    if k >= 0:
        incident = point_a if slide and material else _incident_box_corner(pose_a, half_a, outward, slot)
        gap = wp.dot(incident - wp.transform_get_translation(pose_b), outward) - half_b[k]
        return incident, incident - gap * outward, -outward, slot < 4
    return _refresh_box_pair(pose_a, half_a, pose_b, half_b, point_a, point_b, normal, slot)
