# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Transport finite box contacts without changing the collision buffer or its generation."""

import warp as wp

from ..math import orthonormal_basis
from .multicontact import (
    BOX_FACE_SLOT,
    COS_DEEPEST_CONTACT_THRESHOLD_ANGLE,
    EPS,
    _box_face_aligned,
    _box_face_axis,
    _project_box_face,
    _reduce_box_polygon,
    approx_max_quadrilateral_area_with_calipers,
    body_projector_project,
    remove_zero_length_edges,
    trim_all_in_place,
)
from .penetration import _box_box_depth, _box_box_feature
from .simplex_solver import FLOAT32_EPS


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


@wp.struct
class BoxContactPatch:
    """Current support for a pair. Rows hold world midpoint and signed gap."""

    normal: wp.vec3
    rows: wp.mat44
    count: int
    # A covered face uses its incident material witnesses directly.
    reference: int
    slide: bool


@wp.func
def _box_row(pose_a: wp.transform, a: wp.vec3, b: wp.vec3, normal: wp.vec3) -> wp.vec4:
    pa = wp.transform_point(pose_a, a)
    pb = wp.transform_point(pose_a, b)
    center = 0.5 * (pa + pb)
    return wp.vec4(center[0], center[1], center[2], wp.dot(pb - pa, normal))


@wp.func
def _box_rim_contact(
    pose_a: wp.transform,
    half_a: wp.vec3,
    half_b: wp.vec3,
    rotation: wp.quat,
    position: wp.vec3,
    direction: wp.vec3,
) -> BoxContactPatch:
    """Retain both endpoints for parallel edges and one row for a single vertex."""
    a, b, span = _closest_box_features(half_a, half_b, rotation, position)
    normal = wp.normalize(b - a) if wp.length_sq(b - a) > 0.0 else direction
    patch = BoxContactPatch()
    patch.normal = wp.transform_vector(pose_a, normal)
    patch.count = 1
    rows = wp.mat44()
    rows[0] = _box_row(pose_a, a, b, patch.normal)
    if wp.length_sq(span) > EPS * EPS:
        rows[1] = _box_row(pose_a, a + span, b + span, patch.normal)
        patch.count = 2
    patch.rows = rows
    return patch


@wp.func(inline=False)
def _refresh_box_pair(
    pose_a: wp.transform, half_a: wp.vec3, pose_b: wp.transform, half_b: wp.vec3, cutoff: float
) -> BoxContactPatch:
    """Rebuild lost features once for all retained slots of the pair."""
    patch = BoxContactPatch()
    qa = wp.transform_get_rotation(pose_a)
    qb = wp.transform_get_rotation(pose_b)
    delta = wp.transform_get_translation(pose_b) - wp.transform_get_translation(pose_a)
    pos21 = wp.quat_rotate_inv(qa, delta)
    rotation = wp.quat_inverse(qa) * qb
    direction, depth, feature = _box_box_feature(half_a, half_b, rotation, pos21, prefer_face=True)
    # The old normal can miss separation along a different axis. Only
    # a current lower bound beyond the activation margin excludes it.
    if depth < -wp.max(0.0, cutoff):
        return patch
    crossed = feature >= 6
    if crossed and depth <= 0.0:
        # A cross product can tie a face within roundoff. Keep the face
        # when its footprint crosses the other without enclosing a corner.
        other = wp.quat_rotate_inv(rotation, -direction)
        crossed = not (
            _box_face_aligned(direction, _box_face_axis(direction)) or _box_face_aligned(other, _box_face_axis(other))
        )
    if crossed:
        # Crossed support edges give one independent normal line.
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
        if wp.abs(denom) >= 1.0e-7:
            sa = wp.dot(wp.cross(b - a, v), direction) / denom
            sb = wp.dot(wp.cross(b - a, u), direction) / denom
            tol = EPS if depth > 0.0 else 0.0
            if wp.abs(sa) <= half_a[i] + tol and wp.abs(sb) <= half_b[j] + tol:
                patch.normal = wp.quat_rotate(qa, direction)
                patch.count = 1
                rows = wp.mat44()
                rows[0] = _box_row(pose_a, a + sa * u, b + sb * v, patch.normal)
                patch.rows = rows
                return patch
        if depth <= 0.0:
            return _box_rim_contact(pose_a, half_a, half_b, rotation, pos21, direction)
        return patch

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
    clipped = trim_all_in_place(clip, 4, polygon, 4, 0.0, 0.0)
    # The normal gap between the two planes is affine in the tangent
    # coordinates. Preserve its minimum even if cleanup merges every edge.
    inv_a = 1.0 / wp.dot(projector_a.normal, direction)
    inv_b = 1.0 / wp.dot(projector_b.normal, direction)
    slope = inv_a * projector_a.normal - inv_b * projector_b.normal
    gradient = wp.vec2(wp.dot(tangent_x, slope), wp.dot(tangent_y, slope))
    deepest = wp.vec2()
    minimum = float(wp.inf)
    for i in range(clipped):
        height = wp.dot(gradient, polygon[i])
        if height < minimum:
            minimum = height
            deepest = polygon[i]
    if depth <= 0.0:
        gap = minimum + inv_a * projector_a.plane_d - inv_b * projector_b.plane_d
        # Outside a finite face the SAT gap can be strictly smaller
        # than the distance, even if the other face projects onto it.
        tol = 8.0 * FLOAT32_EPS * (wp.length(half_a) + wp.length(half_b))
        if clipped == 0 or gap > -depth + tol:
            return _box_rim_contact(pose_a, half_a, half_b, rotation, pos21, direction)

    count = remove_zero_length_edges(polygon, clipped, EPS)
    if count == 0 and clipped > 0:
        polygon[0] = deepest
        count = 1
    indices = wp.vec4i(0, 1, 2, 3)
    if count > 4:
        count = _reduce_box_polygon(
            polygon, count, wp.vec3(), tangent_x, tangent_y, direction, projector_a, projector_b, 0.0
        )
        if count > 4:
            indices = approx_max_quadrilateral_area_with_calipers(polygon, count)
            count = 4

    # Assign available slots by increasing gap. In particular a single
    # witness must follow the new extremum after a pivot about the old one.
    gaps = wp.vec4(wp.inf)
    for idx in range(count):
        gaps[idx] = wp.dot(gradient, polygon[indices[idx]])
    patch.normal = wp.quat_rotate(qa, direction)
    patch.count = count
    rows = wp.mat44()
    for i in range(count):
        index = int(wp.argmin(gaps))
        gaps[index] = wp.inf
        xy = polygon[indices[index]]
        pt = tangent_x * xy[0] + tangent_y * xy[1]
        pa = body_projector_project(projector_a, pt, direction)
        pb = body_projector_project(projector_b, pt, direction)
        rows[i] = _box_row(pose_a, pa, pb, patch.normal)
    patch.rows = rows
    return patch


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
return false;
#else
return true;
#endif
""")
def serial_box_runs() -> bool:
    """Process contiguous rows together on targets without warp matching."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
const unsigned long long pair = (static_cast<unsigned long long>(shape_a) << 32) | unsigned(shape_b);
return __match_any_sync(__activemask(), pair);
#else
return 1u;
#endif
""")
def _box_peers(shape_a: int, shape_b: int) -> wp.uint32:
    """Group only active lanes reconstructing the same ordered shape pair."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
return (threadIdx.x & 31) == __ffs(peers) - 1;
#else
return true;
#endif
""")
def _box_leader(peers: wp.uint32) -> bool: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
if (__popc(peers) > 1) {
    const int source = __ffs(peers) - 1;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        values[i] = __shfl_sync(peers, values[i], source);
}
#endif
return values;
""")
def _from_box_leader(values: wp.vec4, peers: wp.uint32) -> wp.vec4:
    """Read one fixed patch field from the same lane in every matching group."""
    ...


@wp.func
def box_contact_patch(
    shape_a: int,
    shape_b: int,
    pose_a: wp.transform,
    half_a: wp.vec3,
    pose_b: wp.transform,
    half_b: wp.vec3,
    old_a: wp.transform,
    old_b: wp.transform,
    normal: wp.vec3,
    cutoff: float,
) -> BoxContactPatch:
    """Certify a covered face or rebuild the finite manifold in the current poses."""
    patch = BoxContactPatch()
    outward, k, slide = _covered_face(pose_a, half_a, pose_b, half_b, old_a, old_b, normal)
    if k >= 0:
        patch.normal = outward
        patch.reference = k + 1
        patch.slide = slide
        patch.count = 4
        return patch
    outward, k, slide = _covered_face(pose_b, half_b, pose_a, half_a, old_b, old_a, -normal)
    if k >= 0:
        patch.normal = -outward
        patch.reference = -(k + 1)
        patch.slide = slide
        patch.count = 4
        return patch
    # Keep cheap face transfers parallel. Only the finite-feature
    # query is shared, independently within each active warp subset.
    peers = _box_peers(shape_a, shape_b)
    if _box_leader(peers):
        patch = _refresh_box_pair(pose_a, half_a, pose_b, half_b, cutoff)
    n = patch.normal
    info = _from_box_leader(wp.vec4(n[0], n[1], n[2], float(patch.count)), peers)
    patch.normal = wp.vec3(info[0], info[1], info[2])
    patch.count = int(info[3])
    rows = wp.mat44()
    for index in range(4):
        rows[index] = _from_box_leader(patch.rows[index], peers)
    patch.rows = rows
    return patch


@wp.func
def transport_box_contact(
    patch: BoxContactPatch,
    pose_a: wp.transform,
    half_a: wp.vec3,
    pose_b: wp.transform,
    half_b: wp.vec3,
    point_a: wp.vec3,
    point_b: wp.vec3,
    normal: wp.vec3,
    tag: int,
) -> tuple[wp.vec3, float, wp.vec3, bool]:
    """Map one retained row to the shared patch without changing the collision buffer."""
    slot = (tag - 1) & (BOX_FACE_SLOT - 1)
    if slot >= patch.count:
        return 0.5 * (point_a + point_b), wp.dot(point_b - point_a, normal), normal, False
    n = patch.normal
    if patch.reference == 0:
        row = patch.rows[slot]
        return wp.vec3(row[0], row[1], row[2]), row[3], n, True
    # Only a full incident polygon identifies material corners. A
    # separate deepest witness can duplicate an endpoint of a segment.
    material = patch.slide and (tag & BOX_FACE_SLOT) != 0
    if patch.reference > 0:
        b = point_b if material else _incident_box_corner(pose_b, half_b, n, slot)
        gap = wp.dot(b - wp.transform_get_translation(pose_a), n) - half_a[patch.reference - 1]
        a = b - gap * n
    else:
        a = point_a if material else _incident_box_corner(pose_a, half_a, -n, slot)
        gap = wp.dot(wp.transform_get_translation(pose_b) - a, n) - half_b[-patch.reference - 1]
        b = a + gap * n
    return 0.5 * (a + b), wp.dot(b - a, n), n, True
