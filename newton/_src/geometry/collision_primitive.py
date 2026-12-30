# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# ATTENTION
#
# This file is used by MJWarp. Be careful when making changes. Verify that
# everything in MJWarp still works after your changes. Try to avoid too
# many dependencies on other files.
#
###########################################################################


"""Collision detection functions for primitive geometric shapes.

Conventions:
    - Normal: points from first geometry into second geometry (unit length)
    - Position: midpoint between the two contacting surfaces
    - Distance: negative = penetration, positive = separation, zero = touching
    - Geometry order: collide_A_B() means A is geom 0, B is geom 1

Returns (single contact): (distance: float, position: vec3, normal: vec3)
Returns (multi contact): (distances: vecN, positions: matNx3, normals: vecN or matNx3)
                        Use MAXVAL for unpopulated contact slots.
"""

import math

import warp as wp

from ..core.types import MAXVAL
from ..math import normalize_with_norm, safe_div

# Local type definitions for use within kernels
_vec8f = wp.types.vector(8, wp.float32)
_mat23f = wp.types.matrix((2, 3), wp.float32)
_mat43f = wp.types.matrix((4, 3), wp.float32)
_mat83f = wp.types.matrix((8, 3), wp.float32)

MINVAL = 1e-15

# For near-upright cylinders on planes, switch to fixed tripod mode when the
# axis-vs-plane-normal angle is below this threshold [deg].
CYLINDER_FLAT_MODE_DEG = 22.5
CYLINDER_FLAT_MODE_COS = float(math.cos(math.radians(CYLINDER_FLAT_MODE_DEG)))


@wp.func
def closest_segment_point(a: wp.vec3, b: wp.vec3, pt: wp.vec3) -> wp.vec3:
    """Returns the closest point on the a-b line segment to a point pt."""
    ab = b - a
    t = wp.dot(pt - a, ab) / (wp.dot(ab, ab) + 1e-6)
    return a + wp.clamp(t, 0.0, 1.0) * ab


@wp.func
def _collide_capsule_cylinder_barrel(
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    cylinder_pos: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[bool, float, wp.vec3, wp.vec3]:
    """Solve a capsule core's exterior closest point on a finite cylinder barrel.

    Return an unhandled result for near-parallel cores, cap/rim witnesses, or core
    intersection. Those cases retain the general convex query and its manifold.
    Axes are normalized. The handled witness attains the infinite-cylinder
    distance bound inside the finite barrel, so it is also a global closest pair.
    """
    if capsule_half_length <= 0.0 or cylinder_radius <= 0.0 or cylinder_half_height <= 0.0:
        return False, float(MAXVAL), wp.vec3(0.0), wp.vec3(0.0)

    relative = capsule_pos - cylinder_pos
    radial_center = relative - cylinder_axis * wp.dot(relative, cylinder_axis)
    radial_axis = capsule_axis - cylinder_axis * wp.dot(capsule_axis, cylinder_axis)
    radial_axis_sq = wp.dot(radial_axis, radial_axis)
    # This dimensionless guard preserves the parallel side-contact manifold.
    if radial_axis_sq <= 1.0e-6:
        return False, float(MAXVAL), wp.vec3(0.0), wp.vec3(0.0)
    along = wp.clamp(
        -wp.dot(radial_center, radial_axis) / radial_axis_sq,
        -capsule_half_length,
        capsule_half_length,
    )
    closest = relative + along * capsule_axis
    axial = wp.dot(closest, cylinder_axis)
    radial = closest - axial * cylinder_axis
    radial_distance = wp.length(radial)
    # Keep numerically ambiguous rim and core-boundary witnesses on MPR/GJK.
    tolerance = 1.0e-6 * wp.max(cylinder_radius, wp.max(cylinder_half_height, capsule_half_length))
    if radial_distance <= cylinder_radius + tolerance or wp.abs(axial) >= cylinder_half_height - tolerance:
        return False, float(MAXVAL), wp.vec3(0.0), wp.vec3(0.0)
    normal = -radial / radial_distance
    separation = radial_distance - cylinder_radius - capsule_radius
    capsule_surface = capsule_pos + along * capsule_axis + capsule_radius * normal
    cylinder_surface = cylinder_pos + axial * cylinder_axis - cylinder_radius * normal
    return True, separation, 0.5 * (capsule_surface + cylinder_surface), normal


# core
@wp.func
def collide_plane_sphere(
    plane_normal: wp.vec3, plane_pos: wp.vec3, sphere_pos: wp.vec3, sphere_radius: float
) -> tuple[float, wp.vec3]:
    # TODO(team): docstring
    dist = wp.dot(sphere_pos - plane_pos, plane_normal) - sphere_radius
    pos = sphere_pos - plane_normal * (sphere_radius + 0.5 * dist)
    return dist, pos


@wp.func
def collide_sphere_sphere(
    # In:
    pos1: wp.vec3,
    radius1: float,
    pos2: wp.vec3,
    radius2: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Sphere-sphere collision calculation.

    Args:
      pos1: Center position of the first sphere
      radius1: Radius of the first sphere
      pos2: Center position of the second sphere
      radius2: Radius of the second sphere

    Returns:
      Tuple containing:
        dist: Distance between sphere surfaces (negative if overlapping)
        pos: Contact position
        n: Contact normal vector
    """
    dir = pos2 - pos1
    dist = wp.length(dir)
    if dist == 0.0:
        n = wp.vec3(1.0, 0.0, 0.0)
    else:
        n = dir / dist
    dist = dist - (radius1 + radius2)
    pos = pos1 + n * (radius1 + 0.5 * dist)
    return dist, pos, n


@wp.func
def collide_sphere_capsule(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-capsule collision.

    Args:
      sphere_pos: Center position of the sphere
      sphere_radius: Radius of the sphere
      capsule_pos: Center position of the capsule
      capsule_axis: Axis direction of the capsule
      capsule_radius: Radius of the capsule
      capsule_half_length: Half length of the capsule

    Returns:
      Tuple containing:
        dist: Distance between surfaces (negative if overlapping)
        pos: Contact position (midpoint between closest surface points)
        normal: Contact normal vector (from sphere toward capsule)
    """

    # Calculate capsule segment
    segment = capsule_axis * capsule_half_length

    # Find closest point on capsule centerline to sphere center
    pt = closest_segment_point(capsule_pos - segment, capsule_pos + segment, sphere_pos)

    # Use sphere-sphere collision between sphere and closest point
    return collide_sphere_sphere(sphere_pos, sphere_radius, pt, capsule_radius)


@wp.func
def collide_capsule_capsule(
    # In:
    cap1_pos: wp.vec3,
    cap1_axis: wp.vec3,
    cap1_radius: float,
    cap1_half_length: float,
    cap2_pos: wp.vec3,
    cap2_axis: wp.vec3,
    cap2_radius: float,
    cap2_half_length: float,
) -> tuple[wp.vec2, wp.types.matrix((2, 3), wp.float32), wp.vec3]:
    """Core contact geometry calculation for capsule-capsule collision.

    Args:
      cap1_pos: Center position of the first capsule
      cap1_axis: Axis direction of the first capsule
      cap1_radius: Radius of the first capsule
      cap1_half_length: Half length of the first capsule
      cap2_pos: Center position of the second capsule
      cap2_axis: Axis direction of the second capsule
      cap2_radius: Radius of the second capsule
      cap2_half_length: Half length of the second capsule

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for invalid contacts)
        contact_pos: Matrix of contact positions (one per row)
        contact_normal: Shared contact normal vector (from capsule 1 toward capsule 2)
    """
    contact_dist = wp.vec2(MAXVAL, MAXVAL)
    contact_pos = _mat23f()
    contact_normal = wp.vec3()

    # Calculate scaled axes and center difference
    axis1 = cap1_axis * cap1_half_length
    axis2 = cap2_axis * cap2_half_length
    dif = cap1_pos - cap2_pos

    # Compute matrix coefficients and determinant
    ma = wp.dot(axis1, axis1)
    mb = -wp.dot(axis1, axis2)
    mc = wp.dot(axis2, axis2)
    u = -wp.dot(axis1, dif)
    v = wp.dot(axis2, dif)

    # An axis or shaft of zero length is a point. Project it onto the
    # other finite shaft before solving the two-segment problem.
    if ma == 0.0 or mc == 0.0:
        x1 = wp.clamp(u / ma, -1.0, 1.0) if ma > 0.0 else 0.0
        x2 = wp.clamp(v / mc, -1.0, 1.0) if mc > 0.0 else 0.0
        dist, pos, normal = collide_sphere_sphere(
            cap1_pos + axis1 * x1, cap1_radius, cap2_pos + axis2 * x2, cap2_radius
        )
        contact_dist[0] = dist
        contact_pos[0] = pos
        return contact_dist, contact_pos, normal

    det = ma * mc - mb * mb
    float32_epsilon = 1.1920928955078125e-7
    # Test the directions directly. The Gram determinant can lose precision
    # when the shafts are parallel, even if both lengths are well resolved.
    direction_size = wp.length_sq(cap1_axis) * wp.length_sq(cap2_axis)
    epsilon_sq = float32_epsilon * float32_epsilon
    directions_parallel = wp.length_sq(wp.cross(cap1_axis, cap2_axis)) <= epsilon_sq * direction_size

    # Non-parallel axes: 1 contact
    if not directions_parallel and wp.abs(det) >= MINVAL:
        inv_det = 1.0 / det
        x1 = (mc * u - mb * v) * inv_det
        x2 = (ma * v - mb * u) * inv_det

        if x1 > 1.0:
            x1 = 1.0
            x2 = (v - mb) / mc
        elif x1 < -1.0:
            x1 = -1.0
            x2 = (v + mb) / mc

        if x2 > 1.0:
            x2 = 1.0
            x1 = wp.clamp((u - mb) / ma, -1.0, 1.0)
        elif x2 < -1.0:
            x2 = -1.0
            x1 = wp.clamp((u + mb) / ma, -1.0, 1.0)

        # Find nearest points
        vec1 = cap1_pos + axis1 * x1
        vec2 = cap2_pos + axis2 * x2

        dist, pos, normal = collide_sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
        contact_dist[0] = dist
        contact_pos[0] = pos
        contact_normal = normal

    else:
        # Use the shorter shaft as the reference and work in length units.
        # Fold the axis magnitudes into the lengths to preserve the supplied segments.
        direction1 = wp.length(cap1_axis)
        direction2 = wp.length(cap2_axis)
        if direction1 > 0.0:
            cap1_axis = cap1_axis / direction1
        if direction2 > 0.0:
            cap2_axis = cap2_axis / direction2
        cap1_half_length = cap1_half_length * direction1
        cap2_half_length = cap2_half_length * direction2
        swapped = cap1_half_length > cap2_half_length
        if swapped:
            cap1_pos, cap2_pos = cap2_pos, cap1_pos
            cap1_axis, cap2_axis = cap2_axis, cap1_axis
            cap1_radius, cap2_radius = cap2_radius, cap1_radius
            cap1_half_length, cap2_half_length = cap2_half_length, cap1_half_length

        offset = cap2_pos - cap1_pos
        alignment = wp.dot(cap1_axis, cap2_axis)
        center = wp.dot(cap1_axis, offset)
        long_segment = (axis1 if swapped else axis2) * wp.sign(alignment)
        # Form each relative shaft endpoint before projecting. This avoids
        # subtracting separately rounded projections near the short shaft.
        lower = wp.dot(cap1_axis, offset - long_segment)
        upper = wp.dot(cap1_axis, offset + long_segment)
        start = wp.clamp(lower, -cap1_half_length, cap1_half_length)
        end = wp.clamp(upper, -cap1_half_length, cap1_half_length)

        # Account for projection roundoff without suppressing a resolved part
        # of the short shaft when the lengths differ greatly.
        tolerance = 4.0 * float32_epsilon * wp.min(cap2_half_length, 4.0 * cap1_half_length)
        count = int(1)
        if end - start > tolerance:
            count = 2
        if swapped and alignment < 0.0:
            start, end = end, start

        # Build the witnesses relative to the short center. Separate axial and
        # transverse coordinates to avoid subtracting far-away world points.
        transverse_center = wp.cross(cap1_axis, wp.cross(offset, cap1_axis))
        transverse_axis = cap2_axis - wp.sign(alignment) * cap1_axis
        transverse_axis = wp.cross(cap1_axis, wp.cross(transverse_axis, cap1_axis))
        along_other = -wp.dot(cap2_axis, offset)
        for i in range(count):
            x1 = end if i == 0 else start
            x2 = wp.clamp(along_other + alignment * x1, -cap2_half_length, cap2_half_length)
            y2 = center + alignment * x2
            if directions_parallel:
                y2 = wp.clamp(x1, lower, upper)
            vec1 = cap1_axis * x1
            vec2 = cap1_axis * y2 + transverse_center + transverse_axis * x2
            dist, pos, normal = collide_sphere_sphere(vec1, cap1_radius, vec2, cap2_radius)
            contact_dist[i] = dist
            contact_pos[i] = cap1_pos + pos
            if i == 0:
                contact_normal = -normal if swapped else normal

    return contact_dist, contact_pos, contact_normal


@wp.func
def _collide_plane_capsule_contacts(
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[float, wp.vec3, float, wp.vec3]:
    """Compute scalar contacts shared by pipeline and public aggregate APIs."""
    segment = capsule_axis * capsule_half_length

    dist0, pos0 = collide_plane_sphere(plane_normal, plane_pos, capsule_pos + segment, capsule_radius)
    dist1, pos1 = collide_plane_sphere(plane_normal, plane_pos, capsule_pos - segment, capsule_radius)

    return dist0, pos0, dist1, pos1


@wp.func
def collide_plane_capsule(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
) -> tuple[wp.vec2, wp.types.matrix((2, 3), wp.float32), wp.mat33]:
    """Core contact geometry calculation for plane-capsule collision.

    Args:
      plane_normal: Normal vector of the plane
      plane_pos: Position point on the plane
      capsule_pos: Center position of the capsule
      capsule_axis: Axis direction of the capsule
      capsule_radius: Radius of the capsule
      capsule_half_length: Half length of the capsule

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances
        contact_pos: Matrix of contact positions (one per row)
        contact_frame: Contact frame for both contacts
    """

    n = plane_normal
    axis = capsule_axis

    # align contact frames with capsule axis
    b, b_norm = normalize_with_norm(axis - n * wp.dot(n, axis))

    if b_norm < 0.5:
        if -0.5 < n[1] and n[1] < 0.5:
            b = wp.vec3(0.0, 1.0, 0.0)
        else:
            b = wp.vec3(0.0, 0.0, 1.0)

    c = wp.cross(n, b)
    frame = wp.mat33(n[0], n[1], n[2], b[0], b[1], b[2], c[0], c[1], c[2])
    dist1, pos1, dist2, pos2 = _collide_plane_capsule_contacts(
        n,
        plane_pos,
        capsule_pos,
        axis,
        capsule_radius,
        capsule_half_length,
    )

    dist = wp.vec2(dist1, dist2)
    pos = _mat23f(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2])

    return dist, pos, frame


@wp.func
def collide_plane_ellipsoid(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    ellipsoid_pos: wp.vec3,
    ellipsoid_rot: wp.mat33,
    ellipsoid_size: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for plane-ellipsoid collision.

    Args:
      plane_normal: Normal vector of the plane
      plane_pos: Position point on the plane
      ellipsoid_pos: Center position of the ellipsoid
      ellipsoid_rot: Rotation matrix of the ellipsoid
      ellipsoid_size: Size (radii) of the ellipsoid along each axis

    Returns:
      Tuple containing:
        dist: Distance from ellipsoid surface to plane (negative if penetrating)
        pos: Contact position on ellipsoid surface
        normal: Contact normal vector (plane normal direction)
    """
    sphere_support = -wp.normalize(wp.cw_mul(wp.transpose(ellipsoid_rot) @ plane_normal, ellipsoid_size))
    pos = ellipsoid_pos + ellipsoid_rot @ wp.cw_mul(sphere_support, ellipsoid_size)
    dist = wp.dot(plane_normal, pos - plane_pos)
    pos = pos - plane_normal * dist * 0.5

    return dist, pos, plane_normal


@wp.func
def collide_plane_box(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
    margin: float = 0.0,
) -> tuple[wp.vec4, wp.types.matrix((4, 3), wp.float32), wp.vec3]:
    """Core contact geometry calculation for plane-box collision.

    Report corners of the box face whose outward normal is most opposed to
    ``plane_normal``, provided their signed plane distance is at most ``margin``.
    Fill remaining slots with the deepest eligible opposite-face corners,
    for at most four contacts.

    Args:
      plane_normal: Normal vector of the plane
      plane_pos: Position point on the plane
      box_pos: Center position of the box
      box_rot: Rotation matrix of the box
      box_size: Half-extents of the box along each axis
      margin: Contact margin for early contact generation (default: 0.0)

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for unpopulated contacts)
        contact_pos: Matrix of contact positions (one per row)
        contact_normal: contact normal vector
    """

    center_dist = wp.dot(box_pos - plane_pos, plane_normal)

    # Ranking all corners by depth loses the opposite support edge of a thin
    # plate once its tilt exceeds atan(thickness / width).
    alignment = wp.transpose(box_rot) @ plane_normal
    face_axis = wp.int32(0)
    if wp.abs(alignment[1]) > wp.abs(alignment[face_axis]):
        face_axis = 1
    if wp.abs(alignment[2]) > wp.abs(alignment[face_axis]):
        face_axis = 2
    face_side = wp.where(alignment[face_axis] > 0.0, -1.0, 1.0)

    axis1 = (face_axis + 1) % 3
    axis2 = (face_axis + 2) % 3
    dist = wp.vec4(MAXVAL)
    pos = _mat43f()
    ncontact = wp.int32(0)
    nface = wp.int32(0)
    worst_idx = wp.int32(0)
    for i in range(8):
        # Incident-face corners first (i < 4), then the opposite face.
        corner = wp.vec3()
        side = wp.where(i < 4, face_side, -face_side)
        corner[face_axis] = side * box_size[face_axis]
        corner[axis1] = wp.where((i & 1) != 0, box_size[axis1], -box_size[axis1])
        corner[axis2] = wp.where((i & 2) != 0, box_size[axis2], -box_size[axis2])
        corner = box_rot @ corner

        # Skip corners beyond the margin.
        cdist = center_dist + wp.dot(plane_normal, corner)
        if cdist > margin:
            continue
        cpos = corner + box_pos - 0.5 * plane_normal * cdist

        if ncontact < 4:
            dist[ncontact] = cdist
            pos[ncontact] = cpos
            if i < 4:
                nface += 1
            elif ncontact == nface or cdist > dist[worst_idx]:
                worst_idx = ncontact
            ncontact += 1
        elif nface < 4 and cdist < dist[worst_idx]:
            # Replace the shallowest opposite corner kept so far.
            dist[worst_idx] = cdist
            pos[worst_idx] = cpos
            worst_idx = nface
            for j in range(4):
                if j > nface and dist[j] > dist[worst_idx]:
                    worst_idx = j

    return dist, pos, plane_normal


@wp.func
def collide_sphere_cylinder(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    cylinder_pos: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-cylinder collision.

    Args:
      sphere_pos: Center position of the sphere
      sphere_radius: Radius of the sphere
      cylinder_pos: Center position of the cylinder
      cylinder_axis: Axis direction of the cylinder
      cylinder_radius: Radius of the cylinder
      cylinder_half_height: Half height of the cylinder

    Returns:
      Tuple containing:
        dist: Distance between surfaces (negative if overlapping)
        pos: Contact position (midpoint between closest surface points)
        normal: Contact normal vector (from sphere toward cylinder)
    """
    vec = sphere_pos - cylinder_pos
    x = wp.dot(vec, cylinder_axis)

    a_proj = cylinder_axis * x
    p_proj = vec - a_proj
    p_proj_sqr = wp.dot(p_proj, p_proj)

    collide_side = wp.abs(x) < cylinder_half_height
    collide_cap = p_proj_sqr < (cylinder_radius * cylinder_radius)

    if collide_side and collide_cap:
        dist_cap = cylinder_half_height - wp.abs(x)
        dist_radius = cylinder_radius - wp.sqrt(p_proj_sqr)

        if dist_cap < dist_radius:
            collide_side = False
        else:
            collide_cap = False

    # side collision
    if collide_side:
        pos_target = cylinder_pos + a_proj
        return collide_sphere_sphere(sphere_pos, sphere_radius, pos_target, cylinder_radius)
    # cap collision
    elif collide_cap:
        if x > 0.0:
            # top cap
            pos_cap = cylinder_pos + cylinder_axis * cylinder_half_height
            plane_normal = cylinder_axis
        else:
            # bottom cap
            pos_cap = cylinder_pos - cylinder_axis * cylinder_half_height
            plane_normal = -cylinder_axis

        dist, pos = collide_plane_sphere(plane_normal, pos_cap, sphere_pos, sphere_radius)
        return dist, pos, -plane_normal  # flip normal after position calculation
    # corner collision
    else:
        inv_len = safe_div(1.0, wp.sqrt(p_proj_sqr))
        p_proj = p_proj * (cylinder_radius * inv_len)

        cap_offset = cylinder_axis * (wp.sign(x) * cylinder_half_height)
        pos_corner = cylinder_pos + cap_offset + p_proj

        return collide_sphere_sphere(sphere_pos, sphere_radius, pos_corner, 0.0)


@wp.func
def collide_plane_cylinder(
    # In:
    plane_normal: wp.vec3,
    plane_pos: wp.vec3,
    cylinder_pos: wp.vec3,
    cylinder_axis: wp.vec3,
    cylinder_radius: float,
    cylinder_half_height: float,
) -> tuple[wp.vec4, wp.types.matrix((4, 3), wp.float32), wp.vec3]:
    """Core contact geometry calculation for plane-cylinder collision.

    Uses two contact modes:

    - Flat-surface mode (near upright): fixed-orientation stable tripod on
      the near cap plus one deepest rim point.
    - Rolling mode: 1 deepest rim point + 2 side-generator contacts + 1
      near-cap rim contact (one generator typically merges with the deepest
      point, leaving 3 contacts).

    Args:
      plane_normal: Normal vector of the plane.
      plane_pos: Position point on the plane.
      cylinder_pos: Center position of the cylinder.
      cylinder_axis: Axis direction of the cylinder.
      cylinder_radius: Radius of the cylinder.
      cylinder_half_height: Half height of the cylinder.

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for unpopulated).
        contact_pos: Matrix of contact positions (one per row).
        contact_normal: Contact normal (plane normal).
    """
    contact_dist = wp.vec4(MAXVAL)
    contact_pos = _mat43f()

    n = plane_normal
    axis = cylinder_axis

    # Orient axis toward the plane
    dot_na = wp.dot(n, axis)
    if dot_na > 0.0:
        axis = -axis
        dot_na = -dot_na

    # Near cap center (the cap closer to the plane)
    cap_center = cylinder_pos + axis * cylinder_half_height

    # Build cap-plane directions.
    # perp_align tracks the deepest radial direction wrt the plane.
    perp_align = -n + axis * dot_na
    perp_align_len_sq = wp.dot(perp_align, perp_align)
    has_align = perp_align_len_sq > 1e-10
    if has_align:
        perp_align = perp_align * (1.0 / wp.sqrt(perp_align_len_sq))

    abs_dot = -dot_na  # in [0, 1], where 1 is upright
    flat_mode_cos = wp.static(CYLINDER_FLAT_MODE_COS)
    in_flat_surface_mode = abs_dot >= flat_mode_cos

    # Flat contacts need a stable rim orientation. Rolling contacts use it
    # only when the plane-aligned radial direction is degenerate.
    perp_fixed = wp.vec3()
    if in_flat_surface_mode or not has_align:
        ref = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(wp.dot(axis, ref)) > 0.9:
            ref = wp.vec3(0.0, 1.0, 0.0)
        perp_fixed = ref - axis * wp.dot(axis, ref)
        perp_fixed = wp.normalize(perp_fixed)

    deepest_perp = wp.where(has_align, perp_align, perp_fixed)
    deepest_pt = cap_center + deepest_perp * cylinder_radius
    deepest_d = wp.dot(deepest_pt - plane_pos, n)
    deepest_pos = deepest_pt - n * (deepest_d * 0.5)

    # Emit deepest contact first, then add extra contacts only if they are
    # sufficiently far from deepest in world space.
    contact_dist[0] = deepest_d
    contact_pos[0] = deepest_pos
    ncontact = wp.int32(1)
    merge_threshold = 0.01 * wp.max(cylinder_radius, cylinder_half_height)
    merge_threshold_sq = merge_threshold * merge_threshold

    # Near-upright flat mode: fixed tripod + deepest point (no blending).
    # The tripod orientation is purely fixed/world-anchored and does not
    # depend on the deepest-point direction.
    if in_flat_surface_mode:
        u_fixed = perp_fixed * cylinder_radius
        v_fixed = wp.cross(axis, perp_fixed) * cylinder_radius

        # Stable tripod (120-degree spacing) in fixed orientation.
        c120 = float(-0.5)
        s120 = float(0.8660254)

        pt0 = cap_center + u_fixed
        d0 = wp.dot(pt0 - plane_pos, n)
        pos0 = pt0 - n * (d0 * 0.5)
        if ncontact < 4 and wp.length_sq(pos0 - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d0
            contact_pos[ncontact] = pos0
            ncontact += 1

        pt1 = cap_center + c120 * u_fixed + s120 * v_fixed
        d1 = wp.dot(pt1 - plane_pos, n)
        pos1 = pt1 - n * (d1 * 0.5)
        if ncontact < 4 and wp.length_sq(pos1 - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d1
            contact_pos[ncontact] = pos1
            ncontact += 1

        pt2 = cap_center + c120 * u_fixed - s120 * v_fixed
        d2 = wp.dot(pt2 - plane_pos, n)
        pos2 = pt2 - n * (d2 * 0.5)
        if ncontact < 4 and wp.length_sq(pos2 - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d2
            contact_pos[ncontact] = pos2
            ncontact += 1

    else:
        # Rolling mode: side generators plus the cap-rim point facing the plane.
        perp_roll = wp.where(has_align, perp_align, perp_fixed)
        u = perp_roll * cylinder_radius
        v = wp.cross(axis, perp_roll) * cylinder_radius

        # The top side generator is the deepest point already emitted first,
        # so only the opposite endpoint can add a distinct contact.
        pt = cylinder_pos - axis * cylinder_half_height + u
        d = wp.dot(pt - plane_pos, n)
        pos = pt - n * (d * 0.5)
        if ncontact < 4 and wp.length_sq(pos - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d
            contact_pos[ncontact] = pos
            ncontact += 1

        # Keep only the cap-rim point that faces the plane.
        pt_pos_v = cap_center + v
        d_pos_v = wp.dot(pt_pos_v - plane_pos, n)
        pt_neg_v = cap_center - v
        d_neg_v = wp.dot(pt_neg_v - plane_pos, n)
        use_pos_v = d_pos_v <= d_neg_v
        pt = wp.where(use_pos_v, pt_pos_v, pt_neg_v)
        d = wp.where(use_pos_v, d_pos_v, d_neg_v)
        pos = pt - n * (d * 0.5)
        if ncontact < 4 and wp.length_sq(pos - deepest_pos) > merge_threshold_sq:
            contact_dist[ncontact] = d
            contact_pos[ncontact] = pos
            ncontact += 1

    return contact_dist, contact_pos, n


@wp.func
def _compute_rotmore(face_idx: int) -> wp.mat33:
    rotmore = wp.mat33(0.0)

    if face_idx == 0:
        rotmore[0, 2] = -1.0
        rotmore[1, 1] = +1.0
        rotmore[2, 0] = +1.0
    elif face_idx == 1:
        rotmore[0, 0] = +1.0
        rotmore[1, 2] = -1.0
        rotmore[2, 1] = +1.0
    elif face_idx == 2:
        rotmore[0, 0] = +1.0
        rotmore[1, 1] = +1.0
        rotmore[2, 2] = +1.0
    elif face_idx == 3:
        rotmore[0, 2] = +1.0
        rotmore[1, 1] = +1.0
        rotmore[2, 0] = -1.0
    elif face_idx == 4:
        rotmore[0, 0] = +1.0
        rotmore[1, 2] = +1.0
        rotmore[2, 1] = -1.0
    elif face_idx == 5:
        rotmore[0, 0] = -1.0
        rotmore[1, 1] = +1.0
        rotmore[2, 2] = -1.0

    return rotmore


@wp.func
def collide_box_box(
    # In:
    box1_pos: wp.vec3,
    box1_rot: wp.mat33,
    box1_size: wp.vec3,
    box2_pos: wp.vec3,
    box2_rot: wp.mat33,
    box2_size: wp.vec3,
    margin: float = 0.0,
) -> tuple[wp.types.vector(8, wp.float32), wp.types.matrix((8, 3), wp.float32), wp.types.matrix((8, 3), wp.float32)]:
    """Core contact geometry calculation for box-box collision.

    Args:
      box1_pos: Center position of the first box
      box1_rot: Rotation matrix of the first box
      box1_size: Half-extents of the first box along each axis
      box2_pos: Center position of the second box
      box2_rot: Rotation matrix of the second box
      box2_size: Half-extents of the second box along each axis
      margin: Distance threshold for early contact generation (default: 0.0).
              When positive, contacts are generated before boxes overlap.

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for unpopulated contacts)
        contact_pos: Matrix of contact positions (one per row)
        contact_normals: Matrix of contact normal vectors (one per row)
    """

    # Initialize output matrices
    contact_dist = _vec8f()
    for i in range(8):
        contact_dist[i] = MAXVAL
    contact_pos = _mat83f()
    contact_normals = _mat83f()

    # Compute transforms between box's frames
    pos21 = wp.transpose(box1_rot) @ (box2_pos - box1_pos)
    pos12 = wp.transpose(box2_rot) @ (box1_pos - box2_pos)

    rot21 = wp.transpose(box1_rot) @ box2_rot
    rot12 = wp.transpose(rot21)

    rot21abs = wp.matrix_from_rows(wp.abs(rot21[0]), wp.abs(rot21[1]), wp.abs(rot21[2]))
    rot12abs = wp.transpose(rot21abs)

    plen2 = rot21abs @ box2_size
    plen1 = rot12abs @ box1_size

    # Compute axis of maximum separation
    s_sum_3 = 3.0 * (box1_size + box2_size)
    separation = wp.float32(margin + s_sum_3[0] + s_sum_3[1] + s_sum_3[2])
    axis_code = wp.int32(-1)
    # An edge axis must beat the best face axis by more than float32 rounding at box scale.
    edge_bias = 1.0e-5 * (s_sum_3[0] + s_sum_3[1] + s_sum_3[2]) / 3.0

    # First test: consider boxes' face normals
    for i in range(3):
        c1 = -wp.abs(pos21[i]) + box1_size[i] + plen2[i]

        c2 = -wp.abs(pos12[i]) + box2_size[i] + plen1[i]

        if c1 < -margin or c2 < -margin:
            return contact_dist, contact_pos, contact_normals

        if c1 < separation:
            separation = c1
            axis_code = i + 3 * wp.int32(pos21[i] < 0) + 0  # Face of box1
        if c2 < separation:
            separation = c2
            axis_code = i + 3 * wp.int32(pos12[i] < 0) + 6  # Face of box2

    clnorm = wp.vec3(0.0)
    inv = wp.bool(False)
    cle1 = wp.int32(0)
    cle2 = wp.int32(0)

    # Second test: consider cross products of boxes' edges
    for i in range(3):
        for j in range(3):
            # Compute cross product of box edges (potential separating axis)
            if i == 0:
                cross_axis = wp.vec3(0.0, -rot12[j, 2], rot12[j, 1])
            elif i == 1:
                cross_axis = wp.vec3(rot12[j, 2], 0.0, -rot12[j, 0])
            else:
                cross_axis = wp.vec3(-rot12[j, 1], rot12[j, 0], 0.0)

            cross_length = wp.length(cross_axis)
            if cross_length < MINVAL:
                continue

            cross_axis /= cross_length

            box_dist = wp.dot(pos21, cross_axis)
            c3 = wp.float32(0.0)

            # Project box half-sizes onto the potential separating axis
            for k in range(3):
                if k != i:
                    c3 += box1_size[k] * wp.abs(cross_axis[k])
                if k != j:
                    c3 += box2_size[k] * rot21abs[i, 3 - k - j] / cross_length

            c3 -= wp.abs(box_dist)

            # Early exit: no collision if separated along this axis
            if c3 < -margin:
                return contact_dist, contact_pos, contact_normals

            # Track minimum separation and which edge-edge pair it occurs on
            if c3 < separation - edge_bias:
                separation = c3
                # Determine which corners/edges are closest
                cle1 = 0
                cle2 = 0

                for k in range(3):
                    if k != i and (int(cross_axis[k] > 0) ^ int(box_dist < 0)):
                        cle1 += 1 << k
                    if k != j:
                        if int(rot21[i, 3 - k - j] > 0) ^ int(box_dist < 0) ^ int((k - j + 3) % 3 == 1):
                            cle2 += 1 << k

                axis_code = 12 + i * 3 + j
                clnorm = cross_axis
                inv = box_dist < 0

    # No axis with separation < margin found
    if axis_code == -1:
        return contact_dist, contact_pos, contact_normals

    points = _mat83f()
    depth = _vec8f()
    max_con_pair = 8
    # 8 contacts should suffice for most configurations

    if axis_code < 12:
        # Handle face-vertex collision
        face_idx = axis_code % 6
        box_idx = axis_code // 6
        rotmore = _compute_rotmore(face_idx)

        r = rotmore @ wp.where(box_idx, rot12, rot21)
        p = rotmore @ wp.where(box_idx, pos12, pos21)
        ss = wp.abs(rotmore @ wp.where(box_idx, box2_size, box1_size))
        s = wp.where(box_idx, box1_size, box2_size)
        rt = wp.transpose(r)

        lx, ly, hz = ss[0], ss[1], ss[2]
        p[2] -= hz

        clcorner = wp.int32(0)  # corner of non-face box with least axis separation

        for i in range(3):
            if r[2, i] < 0:
                clcorner += 1 << i

        lp = p
        for i in range(wp.static(3)):
            lp += rt[i] * s[i] * wp.where(clcorner & 1 << i, 1.0, -1.0)

        dirs = wp.int32(0)

        cn1 = wp.vec3(0.0)
        cn2 = wp.vec3(0.0)

        for i in range(3):
            if wp.abs(r[2, i]) < 0.5:
                if not dirs:
                    cn1 = rt[i] * s[i] * wp.where(clcorner & (1 << i), -2.0, 2.0)
                else:
                    cn2 = rt[i] * s[i] * wp.where(clcorner & (1 << i), -2.0, 2.0)

                dirs += 1

        k = dirs * dirs

        # Find potential contact points
        # Face clipping can emit 16 edge clips plus 4 reference and 4 incident corners. The first attempt keeps them in
        # that order; if more than eight lie within the margin, the second keeps distinct incident corners, then
        # reference corners, then edge clips. Candidates of one corner differ by float32 rounding of box-scale
        # coordinates, so the dedup tolerance stays at that scale.
        dedup_tol = 1.0e-6 * wp.length(box1_size + box2_size)
        n = wp.int32(0)
        for attempt in range(2):
            n = wp.int32(0)
            overflow = wp.bool(False)
            for f in range(3):
                family = wp.where(attempt == 0, f, 2 - f)
                if family == 0:
                    for i in range(k):
                        for q in range(2):
                            # lines_a and lines_b (lines between corners) computed on the fly
                            lav = lp + wp.where(i < 2, wp.vec3(0.0), wp.where(i == 2, cn1, cn2))
                            lbv = wp.where(i == 0 or i == 3, cn1, cn2)

                            if wp.abs(lbv[q]) > MINVAL:
                                br = 1.0 / lbv[q]
                                for j in range(-1, 2, 2):
                                    l = ss[q] * wp.float32(j)
                                    c1 = (l - lav[q]) * br
                                    if c1 < 0 or c1 > 1:
                                        continue
                                    c2 = lav[1 - q] + lbv[1 - q] * c1
                                    if wp.abs(c2) > ss[1 - q]:
                                        continue

                                    cand = lav + c1 * lbv
                                    if cand[2] <= margin and (
                                        attempt == 0 or _box_face_candidate_is_new(points, n, cand, dedup_tol)
                                    ):
                                        if n < 8:
                                            points[n] = cand
                                            n += 1
                                        else:
                                            overflow = True
                elif family == 1:
                    if dirs == 2:
                        ax = cn1[0]
                        bx = cn2[0]
                        ay = cn1[1]
                        by = cn2[1]
                        C = safe_div(1.0, ax * by - bx * ay)

                        for i in range(4):
                            llx = wp.where(i // 2, lx, -lx)
                            lly = wp.where(i % 2, ly, -ly)

                            x = llx - lp[0]
                            y = lly - lp[1]

                            u = (x * by - y * bx) * C
                            v = (y * ax - x * ay) * C

                            if u > 0 and v > 0 and u < 1 and v < 1:
                                cand = wp.vec3(llx, lly, lp[2] + u * cn1[2] + v * cn2[2])
                                if cand[2] <= margin and (
                                    attempt == 0 or _box_face_candidate_is_new(points, n, cand, dedup_tol)
                                ):
                                    if n < 8:
                                        points[n] = cand
                                        n += 1
                                    else:
                                        overflow = True
                else:
                    for i in range(1 << dirs):
                        tmpv = lp + wp.float32(i & 1) * cn1 + wp.float32((i & 2) != 0) * cn2
                        if tmpv[0] > -lx and tmpv[0] < lx and tmpv[1] > -ly and tmpv[1] < ly:
                            cand = tmpv
                            if cand[2] <= margin and (
                                attempt == 0 or _box_face_candidate_is_new(points, n, cand, dedup_tol)
                            ):
                                if n < 8:
                                    points[n] = cand
                                    n += 1
                                else:
                                    overflow = True
            if not overflow:
                break

        for i in range(n):
            points[i, 2] *= 0.5
            depth[i] = points[i, 2] * 2.0

        # Set up contact frame
        rw = wp.where(box_idx, box2_rot, box1_rot) @ wp.transpose(rotmore)
        pw = wp.where(box_idx, box2_pos, box1_pos)
        normal = wp.where(box_idx, -1.0, 1.0) * wp.transpose(rw)[2]

    else:
        # Handle edge-edge collision
        edge1 = (axis_code - 12) // 3
        edge2 = (axis_code - 12) % 3

        # Set up non-contacting edges ax1, ax2 for box2 and pax1, pax2 for box 1
        ax1 = wp.int32(1 - (edge2 & 1))
        ax2 = wp.int32(2 - (edge2 & 2))

        pax1 = wp.int32(1 - (edge1 & 1))
        pax2 = wp.int32(2 - (edge1 & 2))

        if rot21abs[edge1, ax1] < rot21abs[edge1, ax2]:
            ax1, ax2 = ax2, ax1

        if rot12abs[edge2, pax1] < rot12abs[edge2, pax2]:
            pax1, pax2 = pax2, pax1

        rotmore = _compute_rotmore(wp.where(cle1 & (1 << pax2), pax2, pax2 + 3))

        # Transform coordinates for edge-edge contact calculation
        p = rotmore @ pos21
        rnorm = rotmore @ clnorm
        r = rotmore @ rot21
        rt = wp.transpose(r)
        s = wp.abs(wp.transpose(rotmore) @ box1_size)

        lx, ly, hz = s[0], s[1], s[2]
        p[2] -= hz

        # Calculate closest box2 face

        points[0] = (
            p
            + rt[ax1] * box2_size[ax1] * wp.where(cle2 & (1 << ax1), 1.0, -1.0)
            + rt[ax2] * box2_size[ax2] * wp.where(cle2 & (1 << ax2), 1.0, -1.0)
        )
        points[1] = points[0] - rt[edge2] * box2_size[edge2]
        points[0] += rt[edge2] * box2_size[edge2]

        points[2] = (
            p
            + rt[ax1] * box2_size[ax1] * wp.where(cle2 & (1 << ax1), -1.0, 1.0)
            + rt[ax2] * box2_size[ax2] * wp.where(cle2 & (1 << ax2), 1.0, -1.0)
        )

        points[3] = points[2] - rt[edge2] * box2_size[edge2]
        points[2] += rt[edge2] * box2_size[edge2]

        n = 4

        # Set up coordinate axes for contact face of box2
        axi_lp = points[0]
        axi_cn1 = points[1] - points[0]
        axi_cn2 = points[2] - points[0]

        # Check if contact normal is valid
        if wp.abs(rnorm[2]) < MINVAL:
            return contact_dist, contact_pos, contact_normals  # Shouldn't happen

        # Calculate inverse normal for projection
        innorm = wp.where(inv, -1.0, 1.0) / rnorm[2]

        pu = _mat43f()

        # Project points onto contact plane
        for i in range(4):
            pu[i] = points[i]
            c_scl = points[i, 2] * wp.where(inv, -1.0, 1.0) * innorm
            points[i] -= rnorm * c_scl

        pts_lp = points[0]
        pts_cn1 = points[1] - points[0]
        pts_cn2 = points[2] - points[0]

        n = wp.int32(0)

        for i in range(4):
            for q in range(2):
                la = pts_lp[q] + wp.where(i < 2, 0.0, wp.where(i == 2, pts_cn1[q], pts_cn2[q]))
                lb = wp.where(i == 0 or i == 3, pts_cn1[q], pts_cn2[q])
                lc = pts_lp[1 - q] + wp.where(i < 2, 0.0, wp.where(i == 2, pts_cn1[1 - q], pts_cn2[1 - q]))
                ld = wp.where(i == 0 or i == 3, pts_cn1[1 - q], pts_cn2[1 - q])

                # linesu_a and linesu_b (lines between corners) computed on the fly
                lua = axi_lp + wp.where(i < 2, wp.vec3(0.0), wp.where(i == 2, axi_cn1, axi_cn2))
                lub = wp.where(i == 0 or i == 3, axi_cn1, axi_cn2)

                if wp.abs(lb) > MINVAL:
                    br = 1.0 / lb
                    for j in range(-1, 2, 2):
                        if n == max_con_pair:
                            break
                        l = s[q] * wp.float32(j)
                        c1 = (l - la) * br
                        if c1 < 0 or c1 > 1:
                            continue
                        c2 = lc + ld * c1
                        if wp.abs(c2) > s[1 - q]:
                            continue
                        if (lua[2] + lub[2] * c1) * innorm > margin:
                            continue

                        points[n] = lua * 0.5 + c1 * lub * 0.5
                        points[n, q] += 0.5 * l
                        points[n, 1 - q] += 0.5 * c2
                        depth[n] = points[n, 2] * innorm * 2.0
                        n += 1

        nl = n

        ax = pts_cn1[0]
        bx = pts_cn2[0]
        ay = pts_cn1[1]
        by = pts_cn2[1]
        C = safe_div(1.0, ax * by - bx * ay)

        for i in range(4):
            if n == max_con_pair:
                break
            llx = wp.where(i // 2, lx, -lx)
            lly = wp.where(i % 2, ly, -ly)

            x = llx - pts_lp[0]
            y = lly - pts_lp[1]

            u = (x * by - y * bx) * C
            v = (y * ax - x * ay) * C

            if nl == 0:
                if (u < 0 or u > 1) and (v < 0 or v > 1):
                    continue
            elif u < 0 or v < 0 or u > 1 or v > 1:
                continue

            u = wp.clamp(u, 0.0, 1.0)
            v = wp.clamp(v, 0.0, 1.0)
            w = 1.0 - u - v
            vtmp = pu[0] * w + pu[1] * u + pu[2] * v

            points[n] = wp.vec3(llx, lly, 0.0)

            vtmp2 = points[n] - vtmp
            tc1 = wp.length_sq(vtmp2)
            if vtmp[2] > 0 and tc1 > margin * margin:
                continue

            points[n] = 0.5 * (points[n] + vtmp)

            depth[n] = wp.sqrt(tc1) * wp.where(vtmp[2] < 0, -1.0, 1.0)
            n += 1

        nf = n

        for i in range(4):
            if n >= max_con_pair:
                break
            x = pu[i, 0]
            y = pu[i, 1]
            if nl == 0 and nf != 0:
                if (x < -lx or x > lx) and (y < -ly or y > ly):
                    continue
            elif x < -lx or x > lx or y < -ly or y > ly:
                continue

            c1 = wp.float32(0)

            for j in range(2):
                if pu[i, j] < -s[j]:
                    c1 += (pu[i, j] + s[j]) * (pu[i, j] + s[j])
                elif pu[i, j] > s[j]:
                    c1 += (pu[i, j] - s[j]) * (pu[i, j] - s[j])

            c1 += pu[i, 2] * innorm * pu[i, 2] * innorm

            if pu[i, 2] > 0 and c1 > margin * margin:
                continue

            tmp_p = wp.vec3(pu[i, 0], pu[i, 1], 0.0)

            for j in range(2):
                if pu[i, j] < -s[j]:
                    tmp_p[j] = -s[j] * 0.5
                elif pu[i, j] > s[j]:
                    tmp_p[j] = +s[j] * 0.5

            tmp_p += pu[i]
            points[n] = tmp_p * 0.5

            depth[n] = wp.sqrt(c1) * wp.where(pu[i, 2] < 0, -1.0, 1.0)
            n += 1

        # Set up contact data for all points
        rw = box1_rot @ wp.transpose(rotmore)
        pw = box1_pos
        normal = wp.where(inv, -1.0, 1.0) * rw @ rnorm

    contact_count = n

    # Copy contact data to output matrices
    for i in range(contact_count):
        points[i, 2] += hz
        pos = rw @ points[i] + pw
        contact_dist[i] = depth[i]
        contact_pos[i] = pos
        contact_normals[i] = normal

    return contact_dist, contact_pos, contact_normals


@wp.func
def _box_face_candidate_is_new(points: _mat83f, count: int, candidate: wp.vec3, tol: float) -> bool:
    """Return whether a face-clipping candidate is farther than ``tol`` in x or y from every kept candidate."""
    for kept in range(count):
        offset = points[kept] - candidate
        if wp.abs(offset[0]) < tol and wp.abs(offset[1]) < tol:
            return False
    return True


@wp.func
def collide_sphere_box(
    # In:
    sphere_pos: wp.vec3,
    sphere_radius: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Core contact geometry calculation for sphere-box collision.

    Args:
      sphere_pos: Center position of the sphere
      sphere_radius: Radius of the sphere
      box_pos: Center position of the box
      box_rot: Rotation matrix of the box
      box_size: Half-extents of the box along each axis

    Returns:
      Tuple containing:
        dist: Distance between surfaces (negative if overlapping)
        pos: Contact position (midpoint between closest surface points)
        normal: Contact normal vector (from sphere toward box)
    """

    center = wp.transpose(box_rot) @ (sphere_pos - box_pos)

    clamped = wp.max(-box_size, wp.min(box_size, center))
    clamped_dir, dist = normalize_with_norm(clamped - center)

    # sphere center inside box (use robust epsilon for numerical stability across platforms)
    if dist <= 1e-6:
        closest = 2.0 * (box_size[0] + box_size[1] + box_size[2])
        k = wp.int32(0)
        for i in range(6):
            face_dist = wp.abs(wp.where(i % 2, 1.0, -1.0) * box_size[i // 2] - center[i // 2])
            if closest > face_dist:
                closest = face_dist
                k = i

        nearest = wp.vec3(0.0)
        nearest[k // 2] = wp.where(k % 2, -1.0, 1.0)
        pos = center + nearest * (sphere_radius - closest) / 2.0
        contact_normal = box_rot @ nearest
        contact_distance = -closest - sphere_radius

    else:
        deepest = center + clamped_dir * sphere_radius
        pos = 0.5 * (clamped + deepest)
        contact_normal = box_rot @ clamped_dir
        contact_distance = dist - sphere_radius

    contact_position = box_pos + box_rot @ pos

    return contact_distance, contact_position, contact_normal


@wp.func
def collide_capsule_box(
    # In:
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
) -> tuple[wp.vec2, wp.types.matrix((2, 3), wp.float32), wp.types.matrix((2, 3), wp.float32)]:
    """Core contact geometry calculation for capsule-box collision.

    Args:
      capsule_pos: Center position of the capsule
      capsule_axis: Axis direction of the capsule
      capsule_radius: Radius of the capsule
      capsule_half_length: Half length of the capsule
      box_pos: Center position of the box
      box_rot: Rotation matrix of the box
      box_size: Half-extents of the box along each axis

    Returns:
      Tuple containing:
        contact_dist: Vector of contact distances (MAXVAL for unpopulated contacts)
        contact_pos: Matrix of contact positions (one per row)
        contact_normals: Matrix of contact normal vectors (one per row)
    """

    # Based on the mjc implementation
    boxmatT = wp.transpose(box_rot)
    pos = boxmatT @ (capsule_pos - box_pos)
    axis = boxmatT @ capsule_axis
    halfaxis = axis * capsule_half_length  # halfaxis is the capsule direction
    axisdir = wp.int32(halfaxis[0] > 0.0) + 2 * wp.int32(halfaxis[1] > 0.0) + 4 * wp.int32(halfaxis[2] > 0.0)

    bestdistmax = 2.0 * (capsule_radius + capsule_half_length + box_size[0] + box_size[1] + box_size[2])

    # keep track of closest point
    bestdist = wp.float32(bestdistmax)
    bestsegmentpos = wp.float32(-12)

    # cltype: encoded collision configuration
    # cltype / 3 == 0 : lower corner is closest to the capsule
    #            == 2 : upper corner is closest to the capsule
    #            == 1 : middle of the edge is closest to the capsule
    # cltype % 3 == 0 : lower corner is closest to the box
    #            == 2 : upper corner is closest to the box
    #            == 1 : middle of the capsule is closest to the box
    cltype = wp.int32(-4)

    # clface: index of the closest face of the box to the capsule
    # -1: no face is closest (edge or corner is closest)
    # 0, 1, 2: index of the axis perpendicular to the closest face
    clface = wp.int32(-12)

    # first: consider cases where a face of the box is closest
    for i in range(-1, 2, 2):
        axisTip = pos + wp.float32(i) * halfaxis
        boxPoint = wp.vec3(axisTip)

        n_out = wp.int32(0)
        ax_out = wp.int32(-1)

        for j in range(3):
            if boxPoint[j] < -box_size[j]:
                n_out += 1
                ax_out = j
                boxPoint[j] = -box_size[j]
            elif boxPoint[j] > box_size[j]:
                n_out += 1
                ax_out = j
                boxPoint[j] = box_size[j]

        if n_out > 1:
            continue

        dist = wp.length_sq(boxPoint - axisTip)

        if dist < bestdist:
            bestdist = dist
            bestsegmentpos = wp.float32(i)
            cltype = -2 + i
            clface = ax_out

    # second: consider cases where an edge of the box is closest
    clcorner = wp.int32(-123)  # which corner is the closest
    cledge = wp.int32(-123)  # which axis
    bestboxpos = wp.float32(0.0)

    for i in range(8):
        for j in range(3):
            if i & (1 << j) != 0:
                continue

            c2 = wp.int32(-123)

            # box_pt is the starting point (corner) on the box
            box_pt = wp.cw_mul(
                wp.vec3(
                    wp.where(i & 1, 1.0, -1.0),
                    wp.where(i & 2, 1.0, -1.0),
                    wp.where(i & 4, 1.0, -1.0),
                ),
                box_size,
            )
            box_pt[j] = 0.0

            # find closest point between capsule and the edge
            dif = box_pt - pos

            u = -box_size[j] * dif[j]
            v = wp.dot(halfaxis, dif)
            ma = box_size[j] * box_size[j]
            mb = -box_size[j] * halfaxis[j]
            mc = capsule_half_length * capsule_half_length
            det = ma * mc - mb * mb
            if wp.abs(det) < MINVAL:
                continue

            idet = 1.0 / det
            # sX : X=1 means middle of segment. X=0 or 2 one or the other end

            x1 = wp.float32((mc * u - mb * v) * idet)
            x2 = wp.float32((ma * v - mb * u) * idet)

            s1 = wp.int32(1)
            s2 = wp.int32(1)

            if x1 > 1:
                x1 = 1.0
                s1 = 2
                x2 = safe_div(v - mb, mc)
            elif x1 < -1:
                x1 = -1.0
                s1 = 0
                x2 = safe_div(v + mb, mc)

            x2_over = x2 > 1.0
            if x2_over or x2 < -1.0:
                if x2_over:
                    x2 = 1.0
                    s2 = 2
                    x1 = safe_div(u - mb, ma)
                else:
                    x2 = -1.0
                    s2 = 0
                    x1 = safe_div(u + mb, ma)

                if x1 > 1:
                    x1 = 1.0
                    s1 = 2
                elif x1 < -1:
                    x1 = -1.0
                    s1 = 0

            dif -= halfaxis * x2
            dif[j] += box_size[j] * x1

            # encode relative positions of the closest points
            ct = s1 * 3 + s2

            dif_sq = wp.length_sq(dif)
            if dif_sq < bestdist - MINVAL:
                bestdist = dif_sq
                bestsegmentpos = x2
                bestboxpos = x1
                # ct<6 means closest point on box is at lower end or middle of edge
                c2 = ct // 6

                clcorner = i + (1 << j) * c2  # index of closest box corner
                cledge = j  # axis index of closest box edge
                cltype = ct  # encoded collision configuration

    best = wp.float32(0.0)

    p = wp.vec2(pos.x, pos.y)
    dd = wp.vec2(halfaxis.x, halfaxis.y)
    s = wp.vec2(box_size.x, box_size.y)
    secondpos = wp.float32(-4.0)

    uu = dd.x * s.y
    vv = dd.y * s.x
    w_neg = dd.x * p.y - dd.y * p.x < 0

    best = wp.float32(-1.0)

    ee1 = uu - vv
    ee2 = uu + vv

    if wp.abs(ee1) > best:
        best = wp.abs(ee1)
        c1 = wp.where((ee1 < 0) == w_neg, 0, 3)

    if wp.abs(ee2) > best:
        best = wp.abs(ee2)
        c1 = wp.where((ee2 > 0) == w_neg, 1, 2)

    if cltype == -4:  # invalid type
        return wp.vec2(MAXVAL), _mat23f(), _mat23f()

    if cltype >= 0 and cltype // 3 != 1:  # closest to a corner of the box
        c1 = axisdir ^ clcorner
        # Calculate relative orientation between capsule and corner
        # There are two possible configurations:
        # 1. Capsule axis points toward/away from corner
        # 2. Capsule axis aligns with a face or edge
        if c1 != 0 and c1 != 7:  # create second contact point
            if c1 == 1 or c1 == 2 or c1 == 4:
                mul = 1
            else:
                mul = -1
                c1 = 7 - c1

            # "de" and "dp" distance from first closest point on the capsule to both ends of it
            # mul is a direction along the capsule's axis

            if c1 == 1:
                ax = 0
                ax1 = 1
                ax2 = 2
            elif c1 == 2:
                ax = 1
                ax1 = 2
                ax2 = 0
            elif c1 == 4:
                ax = 2
                ax1 = 0
                ax2 = 1

            if axis[ax] * axis[ax] > 0.5:  # second point along the edge of the box
                m = 2.0 * safe_div(box_size[ax], wp.abs(halfaxis[ax]))
                secondpos = wp.min(1.0 - wp.float32(mul) * bestsegmentpos, m)
            else:  # second point along a face of the box
                # check for overshoot again
                m = 2.0 * wp.min(
                    safe_div(box_size[ax1], wp.abs(halfaxis[ax1])),
                    safe_div(box_size[ax2], wp.abs(halfaxis[ax2])),
                )
                secondpos = -wp.min(1.0 + wp.float32(mul) * bestsegmentpos, m)
            secondpos *= wp.float32(mul)

    elif cltype >= 0 and cltype // 3 == 1:  # we are on box's edge
        # Calculate relative orientation between capsule and edge
        # Two possible configurations:
        # - T configuration: c1 = 2^n (no additional contacts)
        # - X configuration: c1 != 2^n (potential additional contacts)
        c1 = axisdir ^ clcorner
        c1 &= 7 - (1 << cledge)  # mask out edge axis to determine configuration

        if c1 == 1 or c1 == 2 or c1 == 4:  # create second contact point
            if cledge == 0:
                ax1 = 1
                ax2 = 2
            if cledge == 1:
                ax1 = 2
                ax2 = 0
            if cledge == 2:
                ax1 = 0
                ax2 = 1
            ax = cledge

            # find which face the capsule has a lower angle, and switch the axis
            if wp.abs(axis[ax1]) > wp.abs(axis[ax2]):
                ax1 = ax2
            ax2 = 3 - ax - ax1

            # mul determines direction along capsule axis for second contact point
            if c1 & (1 << ax2):
                mul = 1
                secondpos = 1.0 - bestsegmentpos
            else:
                mul = -1
                secondpos = 1.0 + bestsegmentpos

            # now find out whether we point towards the opposite side or towards one of the sides
            # and also find the farthest point along the capsule that is above the box

            e1 = 2.0 * safe_div(box_size[ax2], wp.abs(halfaxis[ax2]))
            secondpos = wp.min(e1, secondpos)

            if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0):
                e2 = 1.0 - bestboxpos
            else:
                e2 = 1.0 + bestboxpos

            e1 = box_size[ax] * safe_div(e2, wp.abs(halfaxis[ax]))

            secondpos = wp.min(e1, secondpos)
            secondpos *= wp.float32(mul)

    elif cltype < 0:
        # similarly we handle the case when one capsule's end is closest to a face of the box
        # and find where is the other end pointing to and clamping to the farthest point
        # of the capsule that's above the box
        # if the closest point is inside the box there's no need for a second point

        if clface != -1:  # create second contact point
            mul = wp.where(cltype == -3, 1, -1)
            secondpos = 2.0

            tmp1 = pos - halfaxis * wp.float32(mul)

            for i in range(3):
                if i != clface:
                    ha_r = safe_div(wp.float32(mul), halfaxis[i])
                    e1 = (box_size[i] - tmp1[i]) * ha_r
                    if 0 < e1 and e1 < secondpos:
                        secondpos = e1

                    e1 = (-box_size[i] - tmp1[i]) * ha_r
                    if 0 < e1 and e1 < secondpos:
                        secondpos = e1

            secondpos *= wp.float32(mul)

    # create sphere in original orientation at first contact point
    s1_pos_l = pos + halfaxis * bestsegmentpos
    s1_pos_g = box_rot @ s1_pos_l + box_pos

    # collide with sphere using core function
    dist1, pos1, normal1 = collide_sphere_box(s1_pos_g, capsule_radius, box_pos, box_rot, box_size)

    if secondpos > -3:  # secondpos was modified
        s2_pos_l = pos + halfaxis * (secondpos + bestsegmentpos)
        s2_pos_g = box_rot @ s2_pos_l + box_pos

        # collide with sphere using core function
        dist2, pos2, normal2 = collide_sphere_box(s2_pos_g, capsule_radius, box_pos, box_rot, box_size)
    else:
        dist2 = MAXVAL
        pos2 = wp.vec3()
        normal2 = wp.vec3()

    return (
        wp.vec2(dist1, dist2),
        _mat23f(pos1[0], pos1[1], pos1[2], pos2[0], pos2[1], pos2[2]),
        _mat23f(normal1[0], normal1[1], normal1[2], normal2[0], normal2[1], normal2[2]),
    )
