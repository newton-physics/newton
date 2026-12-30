# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Transport finite box contacts without changing the collision buffer or its generation."""

import warp as wp

from .box_contact import BOX_FACE_SLOT, box_contact_manifold
from .penetration import _box_box_depth
from .simplex_solver import FLOAT32_EPS

# Rounding in relative transforms and comparisons of rotated unit vectors.
_FRAME_TOL = wp.constant(8.0 * FLOAT32_EPS)
_FRAME_TOL_SQ = wp.constant((8.0 * FLOAT32_EPS) ** 2)


@wp.func
def box_pair_motion(
    pose_a: wp.transform, pose_b: wp.transform, old_a: wp.transform, old_b: wp.transform
) -> tuple[bool, wp.quat]:
    """Return relative motion and the common rotation to apply to each row normal."""
    qa = wp.transform_get_rotation(pose_a)
    qb = wp.transform_get_rotation(pose_b)
    a = wp.transform_get_rotation(old_a)
    b = wp.transform_get_rotation(old_b)
    delta = wp.transform_get_translation(pose_b) - wp.transform_get_translation(pose_a)
    old = wp.transform_get_translation(old_b) - wp.transform_get_translation(old_a)
    if wp.dot(qa - a, qa - a) == 0.0 and wp.dot(qb - b, qb - b) == 0.0:
        return wp.length_sq(delta - old) > 0.0, wp.quat_identity()

    # All witnesses and their normal move together under a rigid change of
    # frame. Compare quaternions up to sign, allowing float32 roundoff.
    rotation = qa * wp.quat_inverse(a)
    other = rotation * b
    diff = other - qb if wp.dot(other, qb) >= 0.0 else other + qb
    if wp.dot(diff, diff) <= _FRAME_TOL_SQ:
        if wp.length_sq(delta - wp.quat_rotate(rotation, old)) <= _FRAME_TOL_SQ * wp.length_sq(old):
            return False, rotation
    return True, wp.quat_identity()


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
    u = (axis + 1) % 3
    v = (axis + 2) % 3
    face = wp.vec3()
    face[axis] = wp.sign(direction[axis])
    if wp.length_sq(direction - face) > _FRAME_TOL_SQ:
        return wp.vec3(), -1, False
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
        inset = wp.min(room[u] - wp.dot(wp.abs(r[u]), extent), room[v] - wp.dot(wp.abs(r[v]), extent))
        if inset <= 0.0:
            return wp.vec3(), -1, False
        radius = wp.dot(wp.abs(r[axis]), extent)
        depth = radius - clearance
        # The same inscribed-ball proof applies to a tighter oriented bound.
        if depth > 0.0 and (inset < depth or along < radius):
            _, minimum = _box_box_depth(half, extent, relative, local)
            if minimum <= 0.0 or depth > minimum + _FRAME_TOL * (wp.length(half) + wp.length(extent)):
                return wp.vec3(), -1, False

    normal = wp.quat_rotate(rotation, face)
    old_local = wp.quat_rotate_inv(
        old_rotation, wp.transform_get_translation(old_other) - wp.transform_get_translation(old_reference)
    )
    old_n = wp.quat_rotate_inv(wp.transform_get_rotation(old_other), wp.quat_rotate(old_rotation, face))
    new_n = wp.quat_rotate_inv(wp.transform_get_rotation(other), normal)
    if wp.length_sq(old_n - new_n) <= _FRAME_TOL_SQ:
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


@wp.struct
class BoxTransport:
    """Share a finite manifold or a covered reference face across retained rows."""

    normal: wp.vec3
    rows: wp.mat44
    count: int
    # Signed, one-based face axis, positive on A, negative on B. Zero selects rows.
    reference: int
    slide: bool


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
def prepare_box_transport(
    shape_a: int,
    shape_b: int,
    pose_a: wp.transform,
    half_a: wp.vec3,
    pose_b: wp.transform,
    half_b: wp.vec3,
    old_a: wp.transform,
    old_b: wp.transform,
    normal: wp.vec3,
    sticky: bool,
    cutoff: float,
    margin: float,
) -> BoxTransport:
    """Certify a covered face or rebuild the finite manifold in the current poses."""
    patch = BoxTransport()
    # Sticky replay can mix old witnesses and fresh face slots. Once the
    # boxes move relative to one another, all rows need the same ordering.
    # Collapsed faces can have fewer than four distinct corners.
    if not sticky and wp.min(half_a) > 0.0 and wp.min(half_b) > 0.0:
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
        # A speculative horizon can extend beyond the activation margin.
        # Keep the margin for choosing which vertices fill the retained slots.
        manifold = box_contact_manifold(pose_a, half_a, pose_b, half_b, cutoff, margin)
        patch.normal = manifold.normal
        patch.count = manifold.count
        patch.rows = manifold.rows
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
    patch: BoxTransport,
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
    # Only an unclipped incident face identifies material corners.
    # Slots at the rim can belong to either box or an edge intersection.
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
