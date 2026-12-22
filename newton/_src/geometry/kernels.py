# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import warp as wp

from ..utils.heightfield import (
    HeightfieldData,
    get_triangle_shape_from_heightfield,
    heightfield_cell_range,
    heightfield_point_below,
    sample_sdf_grad_heightfield,
    signed_heightfield_feature_distance,
)
from .broad_phase_common import binary_search
from .flags import MeshProperties, MeshSignMethod, ParticleFlags, ShapeFlags
from .types import (
    Axis,
    GeoType,
)


@wp.func
def resolve_mesh_sign_method(mesh_properties: int):
    """Resolve the runtime mesh sign method for a shape from its mesh properties.

    Parity for watertight meshes, pseudo-normal otherwise. Normal (rather than
    the winding number the baked SDF path falls back to) is the open-mesh
    runtime choice on purpose: for a genuinely open surface the generalized
    winding number is ~0.5 and gives no clean inside, whereas the pseudo-normal
    yields a stable local side-of-surface, which is what open collision
    geometry needs.
    """
    if mesh_properties & MeshProperties.WATERTIGHT:
        return int(MeshSignMethod.PARITY)
    return int(MeshSignMethod.NORMAL)


@wp.func
def triangle_closest_point_barycentric(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)

    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec3(1.0, 0.0, 0.0)

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)

    if d3 >= 0.0 and d4 <= d3:
        return wp.vec3(0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    v = d1 / (d1 - d3)
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return wp.vec3(1.0 - v, v, 0.0)

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)

    if d6 >= 0.0 and d5 <= d6:
        return wp.vec3(0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    w = d2 / (d2 - d6)
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return wp.vec3(1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return wp.vec3(0.0, 1.0 - w, w)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom

    return wp.vec3(1.0 - v - w, v, w)


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    """
    feature_type type:
        TRI_CONTACT_FEATURE_VERTEX_A
        TRI_CONTACT_FEATURE_VERTEX_B
        TRI_CONTACT_FEATURE_VERTEX_C
        TRI_CONTACT_FEATURE_EDGE_AB      : at edge A-B
        TRI_CONTACT_FEATURE_EDGE_AC      : at edge A-C
        TRI_CONTACT_FEATURE_EDGE_BC      : at edge B-C
        TRI_CONTACT_FEATURE_FACE_INTERIOR
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        feature_type = TRI_CONTACT_FEATURE_VERTEX_A
        bary = wp.vec3(1.0, 0.0, 0.0)
        return a, bary, feature_type

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        feature_type = TRI_CONTACT_FEATURE_VERTEX_B
        bary = wp.vec3(0.0, 1.0, 0.0)
        return b, bary, feature_type

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        feature_type = TRI_CONTACT_FEATURE_VERTEX_C
        bary = wp.vec3(0.0, 0.0, 1.0)
        return c, bary, feature_type

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        feature_type = TRI_CONTACT_FEATURE_EDGE_AB
        bary = wp.vec3(1.0 - v, v, 0.0)
        return a + v * ab, bary, feature_type

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        v = d2 / (d2 - d6)
        feature_type = TRI_CONTACT_FEATURE_EDGE_AC
        bary = wp.vec3(1.0 - v, 0.0, v)
        return a + v * ac, bary, feature_type

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        v = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        feature_type = TRI_CONTACT_FEATURE_EDGE_BC
        bary = wp.vec3(0.0, 1.0 - v, v)
        return b + v * (c - b), bary, feature_type

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    feature_type = TRI_CONTACT_FEATURE_FACE_INTERIOR
    bary = wp.vec3(1.0 - v - w, v, w)
    return a + v * ab + w * ac, bary, feature_type


@wp.func
def _sdf_point_to_z_up(point: wp.vec3, up_axis: int):
    if up_axis == int(Axis.X):
        return wp.vec3(point[1], point[2], point[0])
    if up_axis == int(Axis.Y):
        return wp.vec3(point[0], point[2], point[1])
    return point


@wp.func
def _sdf_capped_cone_z(bottom_radius: float, top_radius: float, half_height: float, point_z_up: wp.vec3):
    q = wp.vec2(wp.length(wp.vec2(point_z_up[0], point_z_up[1])), point_z_up[2])
    k1 = wp.vec2(top_radius, half_height)
    k2 = wp.vec2(top_radius - bottom_radius, 2.0 * half_height)

    if q[1] < 0.0:
        ca = wp.vec2(q[0] - wp.min(q[0], bottom_radius), wp.abs(q[1]) - half_height)
    else:
        ca = wp.vec2(q[0] - wp.min(q[0], top_radius), wp.abs(q[1]) - half_height)

    denom = wp.dot(k2, k2)
    t = 0.0
    if denom > 0.0:
        t = wp.clamp(wp.dot(k1 - q, k2) / denom, 0.0, 1.0)
    cb = q - k1 + k2 * t

    sign = 1.0
    if cb[0] < 0.0 and ca[1] < 0.0:
        sign = -1.0

    return sign * wp.sqrt(wp.min(wp.dot(ca, ca), wp.dot(cb, cb)))


@wp.func
def _closest_point_on_segment_2d(a: wp.vec2, b: wp.vec2, q: wp.vec2) -> wp.vec2:
    """Closest point to ``q`` on the segment ``a``-``b``."""
    d = b - a
    dd = wp.dot(d, d)
    t = float(0.0)
    if dd > 0.0:
        t = wp.clamp(wp.dot(q - a, d) / dd, 0.0, 1.0)
    return a + d * t


@wp.func
def _sdf_capped_cone_grad_z(
    bottom_radius: float, top_radius: float, half_height: float, point_z_up: wp.vec3
) -> wp.vec3:
    """Exact outward gradient of :func:`_sdf_capped_cone_z`.

    The closest boundary point lies in the query's meridian half-plane, on one of three
    segments: the two cap radii and the lateral side. The gradient is the unit offset from
    the nearest of them, flipped for interior queries.
    """
    if half_height < 0.0:
        return wp.vec3(0.0, 0.0, wp.sign(point_z_up[2]))

    extent = wp.abs(bottom_radius) + wp.abs(top_radius) + half_height
    eps = 1.0e-6 * extent

    rho = wp.length(wp.vec2(point_z_up[0], point_z_up[1]))
    q = wp.vec2(rho, point_z_up[2])

    bottom_inner = wp.vec2(0.0, -half_height)
    bottom_rim = wp.vec2(bottom_radius, -half_height)
    top_inner = wp.vec2(0.0, half_height)
    top_rim = wp.vec2(top_radius, half_height)

    m_lateral = _closest_point_on_segment_2d(bottom_rim, top_rim, q)
    m_bottom = _closest_point_on_segment_2d(bottom_inner, bottom_rim, q)
    m_top = _closest_point_on_segment_2d(top_inner, top_rim, q)

    closest = m_lateral
    best = wp.length_sq(q - m_lateral)
    feature = int(0)
    d_bottom = wp.length_sq(q - m_bottom)
    if d_bottom < best:
        closest = m_bottom
        best = d_bottom
        feature = int(1)
    d_top = wp.length_sq(q - m_top)
    if d_top < best:
        closest = m_top
        best = d_top
        feature = int(2)

    inside = False
    if half_height > 0.0:
        radius_at_z = bottom_radius + (top_radius - bottom_radius) * (point_z_up[2] + half_height) / (2.0 * half_height)
        inside = wp.abs(point_z_up[2]) <= half_height and rho <= radius_at_z

    offset = q - closest
    offset_len = wp.length(offset)
    direction = wp.vec2(0.0, 1.0)
    if offset_len > eps:
        direction = offset / offset_len
        if inside:
            direction = -direction
    elif half_height == 0.0:
        # A collapsed cone is a disk; its surface normal is axial.
        direction = wp.vec2(0.0, wp.sign(point_z_up[2]))
    elif feature == 1:
        direction = wp.vec2(0.0, -1.0)
    elif feature == 2:
        direction = wp.vec2(0.0, 1.0)
    else:
        # lateral face normal
        direction = wp.normalize(wp.vec2(2.0 * half_height, bottom_radius - top_radius))

    radial_x = float(1.0)
    radial_y = float(0.0)
    if rho > eps:
        radial_x = point_z_up[0] / rho
        radial_y = point_z_up[1] / rho
    grad = wp.vec3(direction[0] * radial_x, direction[0] * radial_y, direction[1])
    grad_len = wp.length(grad)
    if grad_len > 1.0e-8:
        return grad / grad_len
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def sdf_sphere(point: wp.vec3, radius: float):
    """Compute signed distance to a sphere for ``Mesh.create_sphere`` geometry.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Sphere radius.

    Returns:
        Signed distance [m], negative inside, zero on surface, positive outside.
    """
    return wp.length(point) - radius


@wp.func
def sdf_sphere_grad(point: wp.vec3, radius: float):
    """Compute outward SDF gradient for ``sdf_sphere``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Sphere radius (unused, kept for API symmetry).

    Returns:
        Unit-length gradient direction in local frame.
    """
    _ = radius
    eps = 1.0e-8
    p_len = wp.length(point)
    if p_len > eps:
        return point / p_len
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def sdf_box(point: wp.vec3, hx: float, hy: float, hz: float):
    """Compute signed distance to an axis-aligned box.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        hx [m]: Half-extent along X.
        hy [m]: Half-extent along Y.
        hz [m]: Half-extent along Z.

    Returns:
        Signed distance [m], negative inside, zero on surface, positive outside.
    """
    # adapted from https://iquilezles.org/articles/distfunctions/
    qx = abs(point[0]) - hx
    qy = abs(point[1]) - hy
    qz = abs(point[2]) - hz

    e = wp.vec3(wp.max(qx, 0.0), wp.max(qy, 0.0), wp.max(qz, 0.0))

    return wp.length(e) + wp.min(wp.max(qx, wp.max(qy, qz)), 0.0)


@wp.func
def sdf_box_grad(point: wp.vec3, hx: float, hy: float, hz: float):
    """Compute outward SDF gradient for ``sdf_box``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        hx [m]: Half-extent along X.
        hy [m]: Half-extent along Y.
        hz [m]: Half-extent along Z.

    Returns:
        Unit-length (or axis-aligned) outward gradient direction.
    """
    qx = abs(point[0]) - hx
    qy = abs(point[1]) - hy
    qz = abs(point[2]) - hz

    # exterior case
    if qx > 0.0 or qy > 0.0 or qz > 0.0:
        x = wp.clamp(point[0], -hx, hx)
        y = wp.clamp(point[1], -hy, hy)
        z = wp.clamp(point[2], -hz, hz)

        return wp.normalize(point - wp.vec3(x, y, z))

    sx = wp.sign(point[0])
    sy = wp.sign(point[1])
    sz = wp.sign(point[2])

    # x projection
    if (qx > qy and qx > qz) or (qy == 0.0 and qz == 0.0):
        return wp.vec3(sx, 0.0, 0.0)

    # y projection
    if (qy > qx and qy > qz) or (qx == 0.0 and qz == 0.0):
        return wp.vec3(0.0, sy, 0.0)

    # z projection
    return wp.vec3(0.0, 0.0, sz)


@wp.func
def sdf_capsule(point: wp.vec3, radius: float, half_height: float, up_axis: int = int(Axis.Y)):
    """Compute signed distance to a capsule for ``Mesh.create_capsule`` geometry.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Capsule radius.
        half_height [m]: Half-height of the cylindrical section.
        up_axis: Capsule long axis as ``int(newton.Axis.*)``.

    Returns:
        Signed distance [m], negative inside, zero on surface, positive outside.
    """
    point_z_up = _sdf_point_to_z_up(point, up_axis)
    if point_z_up[2] > half_height:
        return wp.length(wp.vec3(point_z_up[0], point_z_up[1], point_z_up[2] - half_height)) - radius

    if point_z_up[2] < -half_height:
        return wp.length(wp.vec3(point_z_up[0], point_z_up[1], point_z_up[2] + half_height)) - radius

    return wp.length(wp.vec3(point_z_up[0], point_z_up[1], 0.0)) - radius


@wp.func
def _sdf_vector_from_z_up(v: wp.vec3, up_axis: int):
    if up_axis == int(Axis.X):
        return wp.vec3(v[2], v[0], v[1])
    if up_axis == int(Axis.Y):
        return wp.vec3(v[0], v[2], v[1])
    return v


@wp.func
def sdf_capsule_grad(point: wp.vec3, radius: float, half_height: float, up_axis: int = int(Axis.Y)):
    """Compute outward SDF gradient for ``sdf_capsule``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Capsule radius.
        half_height [m]: Half-height of the cylindrical section.
        up_axis: Capsule long axis as ``int(newton.Axis.*)``.

    Returns:
        Unit-length outward gradient direction in local frame.
    """
    _ = radius
    eps = 1.0e-8
    point_z_up = _sdf_point_to_z_up(point, up_axis)
    grad_z_up = wp.vec3()
    if point_z_up[2] > half_height:
        v = wp.vec3(point_z_up[0], point_z_up[1], point_z_up[2] - half_height)
        v_len = wp.length(v)
        grad_z_up = wp.vec3(0.0, 0.0, 1.0)
        if v_len > eps:
            grad_z_up = v / v_len
    elif point_z_up[2] < -half_height:
        v = wp.vec3(point_z_up[0], point_z_up[1], point_z_up[2] + half_height)
        v_len = wp.length(v)
        grad_z_up = wp.vec3(0.0, 0.0, -1.0)
        if v_len > eps:
            grad_z_up = v / v_len
    else:
        v = wp.vec3(point_z_up[0], point_z_up[1], 0.0)
        v_len = wp.length(v)
        grad_z_up = wp.vec3(0.0, 0.0, 1.0)
        if v_len > eps:
            grad_z_up = v / v_len
    return _sdf_vector_from_z_up(grad_z_up, up_axis)


@wp.func
def _sdf_barrel_cylinder_data_z(point: wp.vec3, radius: float, half_height: float, barrel_radius: float):
    """Compute the exact SDF and closest boundary point of a Z-up barrel cylinder."""
    radial = wp.length(wp.vec2(point[0], point[1]))
    z_abs = wp.abs(point[2])
    end_radial_offset = wp.sqrt(wp.max(barrel_radius * barrel_radius - half_height * half_height, 0.0))
    center = radius - end_radial_offset

    # Closest point on the circular side arc in the radial/axial plane.
    arc_delta = wp.vec2(radial - center, z_abs)
    arc_delta_len = wp.length(arc_delta)
    arc_radial = center + barrel_radius
    arc_z = 0.0
    if arc_delta_len > 1.0e-8:
        arc_radial = center + barrel_radius * arc_delta[0] / arc_delta_len
        arc_z = barrel_radius * arc_delta[1] / arc_delta_len
    if arc_radial - center < end_radial_offset:
        arc_radial = radius
        arc_z = half_height

    arc_offset = wp.vec2(radial - arc_radial, z_abs - arc_z)
    arc_distance = wp.length(arc_offset)

    # The other boundary segment is the end disk.
    cap_radial = wp.min(radial, radius)
    cap_offset = wp.vec2(radial - cap_radial, z_abs - half_height)
    cap_distance = wp.length(cap_offset)
    use_cap = cap_distance < arc_distance
    boundary_radial = wp.where(use_cap, cap_radial, arc_radial)
    boundary_z = wp.where(use_cap, half_height, arc_z)
    distance = wp.min(cap_distance, arc_distance)

    profile_radius = center + wp.sqrt(wp.max(barrel_radius * barrel_radius - z_abs * z_abs, 0.0))
    inside = z_abs <= half_height and radial <= profile_radius
    signed_distance = wp.where(inside, -distance, distance)
    return wp.vec4(signed_distance, boundary_radial, boundary_z, wp.where(use_cap, 1.0, 0.0))


@wp.func
def _sdf_barrel_cylinder_z(point: wp.vec3, radius: float, half_height: float, barrel_radius: float):
    return _sdf_barrel_cylinder_data_z(point, radius, half_height, barrel_radius)[0]


@wp.func
def _sdf_barrel_cylinder_grad_z(point: wp.vec3, radius: float, half_height: float, barrel_radius: float):
    data = _sdf_barrel_cylinder_data_z(point, radius, half_height, barrel_radius)
    signed_distance = data[0]
    boundary_radial = data[1]
    boundary_z = data[2]
    use_cap = data[3] > 0.5
    radial = wp.length(wp.vec2(point[0], point[1]))
    z_abs = wp.abs(point[2])
    center = radius - wp.sqrt(wp.max(barrel_radius * barrel_radius - half_height * half_height, 0.0))

    radial_direction = wp.vec3(1.0, 0.0, 0.0)
    if radial > 1.0e-8:
        radial_direction = wp.vec3(point[0] / radial, point[1] / radial, 0.0)
    z_sign = wp.where(point[2] < 0.0, -1.0, 1.0)
    offset = radial_direction * (radial - boundary_radial) + wp.vec3(0.0, 0.0, z_sign * (z_abs - boundary_z))
    if signed_distance < 0.0:
        offset = -offset
    offset_len = wp.length(offset)
    if offset_len > 1.0e-8:
        return offset / offset_len
    if use_cap:
        return wp.vec3(0.0, 0.0, z_sign)
    return radial_direction * ((boundary_radial - center) / barrel_radius) + wp.vec3(
        0.0, 0.0, z_sign * boundary_z / barrel_radius
    )


@wp.func
def sdf_cylinder(
    point: wp.vec3,
    radius: float,
    half_height: float,
    up_axis: int = int(Axis.Y),
    top_radius: float = -1.0,
    barrel_radius: float = 0.0,
):
    """Compute signed distance to ``Mesh.create_cylinder`` geometry.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Bottom radius.
        half_height [m]: Half-height along the cylinder axis.
        up_axis: Cylinder long axis as ``int(newton.Axis.*)``.
        top_radius [m]: Top radius. Negative values use ``radius``.
        barrel_radius [m]: Radius of the circular side profile. Zero creates straight sides. Nonzero
            values must be at least ``half_height`` and take precedence over ``top_radius``.

    Returns:
        Signed distance [m], negative inside, zero on surface, positive outside.
    """
    point_z_up = _sdf_point_to_z_up(point, up_axis)
    if barrel_radius > 0.0:
        return _sdf_barrel_cylinder_z(point_z_up, radius, half_height, barrel_radius)
    if top_radius < 0.0 or wp.abs(top_radius - radius) <= 1.0e-6:
        dx = wp.length(wp.vec3(point_z_up[0], point_z_up[1], 0.0)) - radius
        dy = wp.abs(point_z_up[2]) - half_height
        return wp.min(wp.max(dx, dy), 0.0) + wp.length(wp.vec2(wp.max(dx, 0.0), wp.max(dy, 0.0)))
    return _sdf_capped_cone_z(radius, top_radius, half_height, point_z_up)


@wp.func
def sdf_cylinder_grad(
    point: wp.vec3,
    radius: float,
    half_height: float,
    up_axis: int = int(Axis.Y),
    top_radius: float = -1.0,
    barrel_radius: float = 0.0,
):
    """Compute outward SDF gradient for ``sdf_cylinder``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Bottom radius.
        half_height [m]: Half-height along the cylinder axis.
        up_axis: Cylinder long axis as ``int(newton.Axis.*)``.
        top_radius [m]: Top radius. Negative values use ``radius``.
        barrel_radius [m]: Radius of the circular side profile. Zero creates straight sides. Nonzero
            values must be at least ``half_height`` and take precedence over ``top_radius``.

    Returns:
        Unit-length outward gradient direction in local frame.
    """
    eps = 1.0e-8
    point_z_up = _sdf_point_to_z_up(point, up_axis)
    if barrel_radius > 0.0:
        grad_z_up = _sdf_barrel_cylinder_grad_z(point_z_up, radius, half_height, barrel_radius)
        return _sdf_vector_from_z_up(grad_z_up, up_axis)
    if top_radius >= 0.0 and wp.abs(top_radius - radius) > 1.0e-6:
        grad_z_up = _sdf_capped_cone_grad_z(radius, top_radius, half_height, point_z_up)
        return _sdf_vector_from_z_up(grad_z_up, up_axis)

    v = wp.vec3(point_z_up[0], point_z_up[1], 0.0)
    v_len = wp.length(v)
    radial = wp.vec3(0.0, 0.0, 1.0)
    if v_len > eps:
        radial = v / v_len
    axial = wp.vec3(0.0, 0.0, wp.sign(point_z_up[2]))
    dx = v_len - radius
    dy = wp.abs(point_z_up[2]) - half_height
    grad_z_up = wp.vec3()
    if dx > 0.0 and dy > 0.0:
        g = radial * dx + axial * dy
        g_len = wp.length(g)
        if g_len > eps:
            grad_z_up = g / g_len
        else:
            grad_z_up = radial
    elif dx > dy:
        grad_z_up = radial
    else:
        grad_z_up = axial
    return _sdf_vector_from_z_up(grad_z_up, up_axis)


@wp.func
def sdf_ellipsoid(point: wp.vec3, radii: wp.vec3):
    """Compute approximate signed distance to an ellipsoid.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radii [m]: Ellipsoid radii along XYZ, shape [3], float.

    Returns:
        Approximate signed distance [m], negative inside, positive outside.
    """
    # Approximate SDF for ellipsoid with radii (rx, ry, rz)
    # Using the approximation: k0 * (k0 - 1) / k1
    eps = 1.0e-8
    r = wp.vec3(
        wp.max(wp.abs(radii[0]), eps),
        wp.max(wp.abs(radii[1]), eps),
        wp.max(wp.abs(radii[2]), eps),
    )
    inv_r = wp.cw_div(wp.vec3(1.0, 1.0, 1.0), r)
    inv_r2 = wp.cw_mul(inv_r, inv_r)
    q0 = wp.cw_mul(point, inv_r)  # p / r
    q1 = wp.cw_mul(point, inv_r2)  # p / r^2
    k0 = wp.length(q0)
    k1 = wp.length(q1)
    if k1 > eps:
        return k0 * (k0 - 1.0) / k1
    # Deep inside / near center fallback
    return -wp.min(wp.min(r[0], r[1]), r[2])


@wp.func
def sdf_ellipsoid_grad(point: wp.vec3, radii: wp.vec3):
    """Compute approximate outward SDF gradient for ``sdf_ellipsoid``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radii [m]: Ellipsoid radii along XYZ, shape [3], float.

    Returns:
        Unit-length approximate outward gradient direction.
    """
    # Gradient of the ellipsoid SDF approximation
    # grad(d) ≈ normalize((k0 / k1) * (p / r^2))
    eps = 1.0e-8
    r = wp.vec3(
        wp.max(wp.abs(radii[0]), eps),
        wp.max(wp.abs(radii[1]), eps),
        wp.max(wp.abs(radii[2]), eps),
    )
    inv_r = wp.cw_div(wp.vec3(1.0, 1.0, 1.0), r)
    inv_r2 = wp.cw_mul(inv_r, inv_r)
    q0 = wp.cw_mul(point, inv_r)  # p / r
    q1 = wp.cw_mul(point, inv_r2)  # p / r^2
    k0 = wp.length(q0)
    k1 = wp.length(q1)
    if k1 < eps:
        return wp.vec3(0.0, 0.0, 1.0)
    # Analytic gradient of the approximation
    grad = q1 * (k0 / k1)
    grad_len = wp.length(grad)
    if grad_len > eps:
        return grad / grad_len
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def sdf_cone(point: wp.vec3, radius: float, half_height: float, up_axis: int = int(Axis.Y)):
    """Compute signed distance to a cone for ``Mesh.create_cone`` geometry.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Cone base radius.
        half_height [m]: Half-height from center to apex/base.
        up_axis: Cone long axis as ``int(newton.Axis.*)``.

    Returns:
        Signed distance [m], negative inside, zero on surface, positive outside.
    """
    point_z_up = _sdf_point_to_z_up(point, up_axis)
    return _sdf_capped_cone_z(radius, 0.0, half_height, point_z_up)


@wp.func
def sdf_cone_grad(point: wp.vec3, radius: float, half_height: float, up_axis: int = int(Axis.Y)):
    """Compute outward SDF gradient for ``sdf_cone``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        radius [m]: Cone base radius.
        half_height [m]: Half-height from center to apex/base.
        up_axis: Cone long axis as ``int(newton.Axis.*)``.

    Returns:
        Unit-length outward gradient direction in local frame.
    """
    point_z_up = _sdf_point_to_z_up(point, up_axis)
    if half_height <= 0.0:
        return _sdf_vector_from_z_up(wp.vec3(0.0, 0.0, wp.sign(point_z_up[2])), up_axis)

    # Gradient for cone with apex at +half_height and base at -half_height
    grad_z_up = _sdf_capped_cone_grad_z(radius, 0.0, half_height, point_z_up)
    return _sdf_vector_from_z_up(grad_z_up, up_axis)


@wp.func
def sdf_plane(point: wp.vec3, width: float, length: float):
    """Compute signed distance to a finite quad in the XY plane.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        width [m]: Half-extent along X.
        length [m]: Half-extent along Y.

    Returns:
        Distance [m]. For finite extents (``width > 0`` and ``length > 0``), this
        is a Chebyshev (L∞) distance approximation to the quad sheet (not exact
        Euclidean distance). The exact Euclidean distance would be
        ``sqrt(max(|x|-width, 0)^2 + max(|y|-length, 0)^2 + z^2)``.
        Otherwise, for ``width <= 0`` or ``length <= 0``, it reduces to the
        signed distance of the infinite plane (``point.z``).
    """
    # SDF for a quad in the xy plane
    if width > 0.0 and length > 0.0:
        d = wp.max(wp.abs(point[0]) - width, wp.abs(point[1]) - length)
        return wp.max(d, wp.abs(point[2]))
    return point[2]


@wp.func
def sdf_plane_grad(point: wp.vec3, width: float, length: float):
    """Compute a simple upward normal for ``sdf_plane``.

    Args:
        point [m]: Query point in the mesh local frame, shape [3], float.
        width [m]: Half-extent along X.
        length [m]: Half-extent along Y.

    Returns:
        Upward unit normal in local frame.
    """
    _ = (width, length, point)
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def mesh_query_point_sign(mesh: wp.handle, point: wp.vec3, max_dist: float, sign_method: int):
    """Closest-point query with the inside/outside sign strategy selected by *sign_method*."""
    if sign_method == MeshSignMethod.PARITY:
        return wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    return wp.mesh_query_point_sign_normal(mesh, point, max_dist)


@wp.func
def mesh_sdf(mesh: wp.handle, point: wp.vec3, max_dist: float):
    res = wp.mesh_query_point_sign_parity(mesh, point, max_dist)

    if res.result:
        closest = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
        return wp.length(point - closest) * res.sign
    return max_dist


@wp.func
def sdf_mesh(mesh: wp.handle, point: wp.vec3, max_dist: float):
    """Compute signed distance to a triangle mesh.

    Args:
        mesh: Warp mesh ID (``mesh.id``).
        point [m]: Query point in mesh local frame, shape [3], float.
        max_dist [m]: Maximum query distance.

    Returns:
        Signed distance [m], negative inside, zero on surface, positive outside.
    """
    return mesh_sdf(mesh, point, max_dist)


@wp.func
def counter_increment(counter: wp.array[int], counter_index: int, tids: wp.array[int], tid: int, index_limit: int = -1):
    """
    Increment the counter but only if it is smaller than index_limit, remember which thread received which counter value.
    This allows the counter increment function to be used in differentiable computations where the backward pass will
    be able to leverage the thread-local counter values.

    If ``index_limit`` is less than zero, the counter is incremented without any limit.

    Args:
        counter: The counter array.
        counter_index: The index of the counter to increment.
        tids: The array to store the thread-local counter values.
        tid: The thread index.
        index_limit: The limit of the counter (optional, default is -1).
    """
    count = wp.atomic_add(counter, counter_index, 1)
    if count < index_limit or index_limit < 0:
        if tid < tids.shape[0]:
            tids[tid] = count
        return count
    if tid < tids.shape[0]:
        tids[tid] = -1
    return -1


@wp.func_replay(counter_increment)
def counter_increment_replay(
    counter: wp.array[int], counter_index: int, tids: wp.array[int], tid: int, index_limit: int
):
    if tid < tids.shape[0]:
        return tids[tid]
    return -1


@wp.struct
class SoftContactOverflow:
    """Per-world soft-contact overflow attribution. Empty ``failure_flags`` disables recording."""

    particle_world: wp.array[wp.int32]
    shape_world: wp.array[wp.int32]
    world_count: int
    failure_flags: wp.array[wp.uint32]
    flag: wp.uint32


@wp.func
def record_soft_contact_overflow(particle_index: int, shape_index: int, overflow: SoftContactOverflow):
    """Latch the soft-contact overflow flag in the world slot of a dropped contact."""
    if overflow.failure_flags.shape[0] <= 0:
        return
    world = overflow.particle_world[particle_index]
    if world < 0:
        world = overflow.shape_world[shape_index]
    wp.atomic_or(overflow.failure_flags, wp.where(world < 0, overflow.world_count, world), overflow.flag)


@wp.func_replay(record_soft_contact_overflow)
def record_soft_contact_overflow_replay(particle_index: int, shape_index: int, overflow: SoftContactOverflow):
    # Tape replay must not set flags again after they were cleared.
    pass


@wp.func
def closest_point_heightfield(
    hfd: HeightfieldData,
    elevation_data: wp.array[wp.float32],
    pos: wp.vec3,
    threshold: float,
) -> tuple[float, wp.vec3]:
    """Exact signed distance and contact normal of ``pos`` against nearby heightfield triangles.

    Unlike :func:`sample_sdf_grad_heightfield`, the normal follows the closest-feature delta, so a
    point beside a step lip is pushed away from the lip rather than along the riser's face normal.
    Only triangles within ``threshold`` of ``pos`` in XY are searched; farther points return 1e10.
    """
    cells = heightfield_cell_range(pos, pos, pos, hfd, threshold)
    best_sq = float(1.0e20)
    closest = wp.vec3(0.0)
    closest_normal = wp.vec3(0.0, 0.0, 1.0)
    for row in range(cells[2], cells[3] + 1):
        for col in range(cells[0], cells[1] + 1):
            for sub in range(2):
                tri_index = (row * (hfd.ncol - 1) + col) * 2 + sub
                rigid_shape, u = get_triangle_shape_from_heightfield(
                    hfd, elevation_data, wp.transform_identity(), tri_index
                )
                v = u + rigid_shape.scale
                w = u + rigid_shape.auxiliary
                y, _bary, _feature = triangle_closest_point(u, v, w, pos)
                distance_sq = wp.length_sq(pos - y)
                if distance_sq < best_sq:
                    best_sq = distance_sq
                    closest = y
                    closest_normal = wp.cross(v - u, w - u)
    if best_sq >= 1.0e20:
        return float(1.0e10), wp.vec3(0.0, 0.0, 1.0)
    best, best_normal = signed_heightfield_feature_distance(
        pos, closest, wp.normalize(closest_normal), heightfield_point_below(hfd, elevation_data, pos)
    )
    return best, best_normal


@wp.kernel
def create_soft_contacts(
    soft_rigid_contact_pairs: wp.array[wp.vec2i],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[int],  # World indices for particles
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    shape_mesh_properties: wp.array[wp.int32],
    shape_world: wp.array[int],  # World indices for shapes
    shape_aabb_lower: wp.array[wp.vec3],
    shape_aabb_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],
    margin: float,
    shape_margin: wp.array[float],
    soft_contact_max: int,
    shape_flags: wp.array[wp.int32],
    shape_heightfield_index: wp.array[wp.int32],
    heightfield_data: wp.array[HeightfieldData],
    heightfield_elevations: wp.array[wp.float32],
    exact_heightfield: bool,
    soft_contact_overflow: SoftContactOverflow,
    # outputs
    soft_contact_count: wp.array[int],
    soft_contact_particle: wp.array[int],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[int],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    soft_contact_tids: wp.array[int],
):
    tid = wp.tid()
    pair = soft_rigid_contact_pairs[tid]
    particle_index = pair[0]
    shape_index = pair[1]
    if (particle_flags[particle_index] & ParticleFlags.ACTIVE) == 0:
        return
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return

    # Check world indices
    particle_world_id = particle_world[particle_index]
    shape_world_id = shape_world[shape_index]

    # Skip collision between different worlds (unless one is global)
    if particle_world_id != -1 and shape_world_id != -1 and particle_world_id != shape_world_id:
        return

    rigid_index = shape_body[shape_index]

    px = particle_q[particle_index]
    radius = particle_radius[particle_index]

    geo_type = shape_type[shape_index]
    geo_scale = shape_scale[shape_index]
    s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0

    # The rigid broad-phase AABB already includes its shape margin and rigid-contact gap. Expand it
    # only by the particle radius and any additional soft-contact gap before doing shape-specific work.
    # Plane distance is cheaper than this bound; heightfields also remain solid below their surface.
    can_cull = shape_aabb_lower.shape[0] > 0 and geo_type != GeoType.PLANE and geo_type != GeoType.HFIELD
    if can_cull:
        extent = radius + wp.max(margin - shape_gap[shape_index], 0.0)
        lower = shape_aabb_lower[shape_index] - wp.vec3(extent)
        upper = shape_aabb_upper[shape_index] + wp.vec3(extent)
        if (
            px[0] < lower[0]
            or px[0] > upper[0]
            or px[1] < lower[1]
            or px[1] > upper[1]
            or px[2] < lower[2]
            or px[2] > upper[2]
        ):
            return

    X_wb = wp.transform_identity()
    if rigid_index >= 0:
        X_wb = body_q[rigid_index]

    X_bs = shape_transform[shape_index]

    X_ws = wp.transform_multiply(X_wb, X_bs)
    X_sw = wp.transform_inverse(X_ws)

    # transform particle position to shape local space
    x_local = wp.transform_point(X_sw, px)

    # evaluate shape sdf
    d = 1.0e6
    n = wp.vec3()
    v = wp.vec3()

    if geo_type == GeoType.SPHERE:
        d = sdf_sphere(x_local, geo_scale[0])
        n = sdf_sphere_grad(x_local, geo_scale[0])

    if geo_type == GeoType.BOX:
        d = sdf_box(x_local, geo_scale[0], geo_scale[1], geo_scale[2])
        n = sdf_box_grad(x_local, geo_scale[0], geo_scale[1], geo_scale[2])

    if geo_type == GeoType.CAPSULE:
        d = sdf_capsule(x_local, geo_scale[0], geo_scale[1], int(Axis.Z))
        n = sdf_capsule_grad(x_local, geo_scale[0], geo_scale[1], int(Axis.Z))

    if geo_type == GeoType.CYLINDER:
        d = sdf_cylinder(x_local, geo_scale[0], geo_scale[1], int(Axis.Z), -1.0, geo_scale[2])
        n = sdf_cylinder_grad(x_local, geo_scale[0], geo_scale[1], int(Axis.Z), -1.0, geo_scale[2])

    if geo_type == GeoType.CONE:
        d = sdf_cone(x_local, geo_scale[0], geo_scale[1], int(Axis.Z))
        n = sdf_cone_grad(x_local, geo_scale[0], geo_scale[1], int(Axis.Z))

    if geo_type == GeoType.ELLIPSOID:
        d = sdf_ellipsoid(x_local, geo_scale)
        n = sdf_ellipsoid_grad(x_local, geo_scale)

    if geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH:
        mesh = shape_source_ptr[shape_index]

        face_index = int(0)
        face_u = float(0.0)
        face_v = float(0.0)
        sign = float(0.0)

        # Use magnitude of components: the search radius must always be positive
        # regardless of mirror parity.
        min_scale = wp.min(wp.min(wp.abs(geo_scale[0]), wp.abs(geo_scale[1])), wp.abs(geo_scale[2]))
        query = mesh_query_point_sign(
            mesh,
            wp.cw_div(x_local, geo_scale),
            margin + s_margin / min_scale + radius / min_scale,
            resolve_mesh_sign_method(shape_mesh_properties[shape_index]),
        )
        if query.result:
            sign = query.sign
            face_index = query.face
            face_u = query.u
            face_v = query.v

            shape_p = wp.mesh_eval_position(mesh, face_index, face_u, face_v)
            shape_v = wp.mesh_eval_velocity(mesh, face_index, face_u, face_v)

            shape_p = wp.cw_mul(shape_p, geo_scale)
            shape_v = wp.cw_mul(shape_v, geo_scale)

            delta = x_local - shape_p

            d = wp.length(delta) * sign
            n = wp.normalize(delta) * sign
            v = shape_v

    if geo_type == GeoType.PLANE:
        d = sdf_plane(x_local, geo_scale[0] * 0.5, geo_scale[1] * 0.5)
        n = wp.vec3(0.0, 0.0, 1.0)

    if geo_type == GeoType.HFIELD:
        hfd = heightfield_data[shape_heightfield_index[shape_index]]
        if exact_heightfield:
            # Full-surface contacts rest cloth on step lips, so particles beside a lip need the
            # closest-feature normal instead of the riser's nearly horizontal face normal.
            d, n = closest_point_heightfield(hfd, heightfield_elevations, x_local, margin + s_margin + radius)
        else:
            d, n = sample_sdf_grad_heightfield(hfd, heightfield_elevations, x_local)

    if d < margin + s_margin + radius:
        index = counter_increment(soft_contact_count, 0, soft_contact_tids, tid)

        if index < soft_contact_max:
            # body_pos is the raw closest-surface point; per-shape margin is applied
            # analytically at force eval. Inflation is just (SDF - margin), so n is
            # unchanged and the closest point only slides out by margin along n
            body_pos = wp.transform_point(X_bs, x_local - n * d)
            body_vel = wp.transform_vector(X_bs, v)

            world_normal = wp.transform_vector(X_ws, n)

            soft_contact_shape[index] = shape_index
            soft_contact_body_pos[index] = body_pos
            soft_contact_body_vel[index] = body_vel
            # Unified record: a particle contact is (p, -1, -1) with barycentric (1, 0, 0), plus the
            # particle-only view kept for solvers that consume particle contacts exclusively.
            soft_contact_particle[index] = particle_index
            soft_contact_indices[index] = wp.vec3i(particle_index, -1, -1)
            soft_contact_barycentric[index] = wp.vec3(1.0, 0.0, 0.0)
            soft_contact_normal[index] = world_normal
        else:
            record_soft_contact_overflow(particle_index, shape_index, soft_contact_overflow)


# --------------------------------------
# region Triangle collision detection

# types of triangle's closest point to a point
TRI_CONTACT_FEATURE_VERTEX_A = wp.constant(0)
TRI_CONTACT_FEATURE_VERTEX_B = wp.constant(1)
TRI_CONTACT_FEATURE_VERTEX_C = wp.constant(2)
TRI_CONTACT_FEATURE_EDGE_AB = wp.constant(3)
TRI_CONTACT_FEATURE_EDGE_AC = wp.constant(4)
TRI_CONTACT_FEATURE_EDGE_BC = wp.constant(5)
TRI_CONTACT_FEATURE_FACE_INTERIOR = wp.constant(6)

# constants used to access TriMeshCollisionDetector.resize_flags
VERTEX_COLLISION_BUFFER_OVERFLOW_INDEX = wp.constant(0)
TRI_COLLISION_BUFFER_OVERFLOW_INDEX = wp.constant(1)
EDGE_COLLISION_BUFFER_OVERFLOW_INDEX = wp.constant(2)
TRI_TRI_COLLISION_BUFFER_OVERFLOW_INDEX = wp.constant(3)


@wp.func
def compute_tri_aabb(
    v1: wp.vec3,
    v2: wp.vec3,
    v3: wp.vec3,
):
    lower = wp.min(wp.min(v1, v2), v3)
    upper = wp.max(wp.max(v1, v2), v3)

    return lower, upper


@wp.kernel
def compute_tri_aabbs(
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    lower_bounds: wp.array[wp.vec3],
    upper_bounds: wp.array[wp.vec3],
):
    t_id = wp.tid()

    v1 = pos[tri_indices[t_id, 0]]
    v2 = pos[tri_indices[t_id, 1]]
    v3 = pos[tri_indices[t_id, 2]]

    lower, upper = compute_tri_aabb(v1, v2, v3)

    lower_bounds[t_id] = lower
    upper_bounds[t_id] = upper


@wp.kernel
def compute_edge_aabbs(
    pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    lower_bounds: wp.array[wp.vec3],
    upper_bounds: wp.array[wp.vec3],
):
    e_id = wp.tid()

    v1 = pos[edge_indices[e_id, 2]]
    v2 = pos[edge_indices[e_id, 3]]

    lower_bounds[e_id] = wp.min(v1, v2)
    upper_bounds[e_id] = wp.max(v1, v2)


@wp.kernel
def compute_tri_groups(
    tri_indices: wp.array2d[wp.int32],
    particle_world: wp.array[wp.int32],
    world_count: wp.int32,
    groups: wp.array[wp.int32],
):
    # World group each triangle belongs to, for the grouped BVH. Global (world -1)
    # primitives go in the group at index world_count. Groups are static (a
    # triangle's world never changes), so this runs once at construction; rebuild
    # reuses them and only refreshes the AABBs via compute_tri_aabbs.
    t_id = wp.tid()

    world_index = particle_world[tri_indices[t_id, 0]]
    if world_index < 0:
        world_index = world_count
    groups[t_id] = world_index


@wp.kernel
def compute_edge_groups(
    edge_indices: wp.array2d[wp.int32],
    particle_world: wp.array[wp.int32],
    world_count: wp.int32,
    groups: wp.array[wp.int32],
):
    # World group each edge belongs to (see compute_tri_groups).
    e_id = wp.tid()

    world_index = particle_world[edge_indices[e_id, 2]]
    if world_index < 0:
        world_index = world_count
    groups[e_id] = world_index


@wp.func
def vertex_adjacent_to_triangle(v: wp.int32, a: wp.int32, b: wp.int32, c: wp.int32):
    return v == a or v == b or v == c


@wp.kernel
def init_triangle_collision_data_kernel(
    query_radius: float,
    # outputs
    triangle_colliding_vertices_count: wp.array[wp.int32],
    triangle_colliding_vertices_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
):
    tri_index = wp.tid()

    triangle_colliding_vertices_count[tri_index] = 0
    triangle_colliding_vertices_min_dist[tri_index] = query_radius

    if tri_index == 0:
        for i in range(4):
            resize_flags[i] = 0


@wp.kernel
def vertex_triangle_collision_detection_kernel(
    max_query_radius: float,
    min_query_radius: float,
    bvh_id: wp.handle,
    bvh_group_roots: wp.array[wp.int32],
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    particle_world: wp.array[wp.int32],
    world_count: wp.int32,
    vertex_colliding_triangles_offsets: wp.array[wp.int32],
    vertex_colliding_triangles_buffer_sizes: wp.array[wp.int32],
    triangle_colliding_vertices_offsets: wp.array[wp.int32],
    triangle_colliding_vertices_buffer_sizes: wp.array[wp.int32],
    vertex_triangle_filtering_list: wp.array[wp.int32],
    vertex_triangle_filtering_list_offsets: wp.array[wp.int32],
    min_distance_filtering_ref_pos: wp.array[wp.vec3],
    self_contact_overflow_flag: wp.uint32,
    # outputs
    vertex_colliding_triangles: wp.array[wp.int32],
    vertex_colliding_triangles_count: wp.array[wp.int32],
    vertex_colliding_triangles_min_dist: wp.array[float],
    triangle_colliding_vertices: wp.array[wp.int32],
    triangle_colliding_vertices_count: wp.array[wp.int32],
    triangle_colliding_vertices_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
    failure_flags: wp.array[wp.uint32],
):
    """
    This function applies discrete collision detection between vertices and triangles. It uses pre-allocated spaces to
    record the collision data. This collision detector works both ways, i.e., it records vertices' colliding triangles to
    `vertex_colliding_triangles`, and records each triangles colliding vertices to `triangle_colliding_vertices`.

    This function assumes that all the vertices are on triangles, and can be indexed from the pos argument.

    Note:

        The collision data buffer is pre-allocated and cannot be changed during collision detection, therefore, the space
        may not be enough. If the space is not enough to record all the collision information, the function will set a
        certain element in resized_flag to be true. The user can reallocate the buffer based on vertex_colliding_triangles_count
        and vertex_colliding_triangles_count.

    Args:
        bvh_id: the bvh id you want to collide with
        max_query_radius: the upper bound of collision distance.
        min_query_radius: the lower bound of collision distance. This distance is evaluated based on min_distance_filtering_ref_pos
        pos: positions of all the vertices that make up triangles
        vertex_colliding_triangles_offsets: where each vertex' collision buffer starts
        vertex_colliding_triangles_buffer_sizes: size of each vertex' collision buffer, will be modified if resizing is needed
        vertex_colliding_triangles_min_dist: each vertex' min distance to all (non-neighbor) triangles
        triangle_colliding_vertices_offsets: where each triangle's collision buffer starts
        triangle_colliding_vertices_buffer_sizes: size of each triangle's collision buffer, will be modified if resizing is needed
        min_distance_filtering_ref_pos: the position that minimal collision distance evaluation uses.
        vertex_colliding_triangles: flattened buffer of vertices' collision triangles
        vertex_colliding_triangles_count: number of triangles each vertex collides with
        triangle_colliding_vertices: positions of all the triangles' collision vertices, every two elements
            records the vertex index and a triangle index it collides to
        triangle_colliding_vertices_count: number of triangles each vertex collides with
        triangle_colliding_vertices_min_dist: each triangle's min distance to all (non-self) vertices
        resized_flag: size == 3, (vertex_buffer_resize_required, triangle_buffer_resize_required, edge_buffer_resize_required)
    """

    v_index = wp.tid()
    v = pos[v_index]
    vertex_buffer_offset = vertex_colliding_triangles_offsets[v_index]
    vertex_buffer_size = vertex_colliding_triangles_offsets[v_index + 1] - vertex_buffer_offset

    lower = wp.vec3(v[0] - max_query_radius, v[1] - max_query_radius, v[2] - max_query_radius)
    upper = wp.vec3(v[0] + max_query_radius, v[1] + max_query_radius, v[2] + max_query_radius)

    tri_index = wp.int32(0)
    vertex_num_collisions = wp.int32(0)
    min_dis_to_tris = max_query_radius
    vertex_world = particle_world[v_index]

    # Only collide a vertex with triangles in its own world or in the global
    # (world -1) group. The BVH is grouped by world, so a real-world vertex queries
    # two subtrees: its own world's, then the global one. A global (world -1) vertex
    # can hit any world, so it runs a single pass starting from the BVH root.
    for query_pass in range(2):
        run_query = bool(False)
        query_all = bool(False)
        group_root = wp.int32(-1)

        if vertex_world < 0:
            if query_pass == 0:
                run_query = True
                query_all = True
        else:
            if query_pass == 0:
                group_root = bvh_group_roots[vertex_world]
            else:
                group_root = bvh_group_roots[world_count]
            run_query = group_root >= 0

        if run_query:
            if query_all:
                query = wp.bvh_query_aabb(bvh_id, lower, upper)
            else:
                query = wp.bvh_query_aabb(bvh_id, lower, upper, group_root)

            tri_index = wp.int32(0)
            while wp.bvh_query_next(query, tri_index):
                t1 = tri_indices[tri_index, 0]
                t2 = tri_indices[tri_index, 1]
                t3 = tri_indices[tri_index, 2]

                if vertex_adjacent_to_triangle(v_index, t1, t2, t3):
                    continue

                if vertex_triangle_filtering_list:
                    fl_start = vertex_triangle_filtering_list_offsets[v_index]
                    fl_end = vertex_triangle_filtering_list_offsets[
                        v_index + 1
                    ]  # start of next vertex slice (end exclusive)

                    if fl_end > fl_start:
                        # Optional fast-fail using first/last elements (remember end is exclusive)
                        first_val = vertex_triangle_filtering_list[fl_start]
                        last_val = vertex_triangle_filtering_list[fl_end - 1]
                        if (tri_index >= first_val) and (tri_index <= last_val):
                            idx = binary_search(vertex_triangle_filtering_list, tri_index, fl_start, fl_end)
                            # `idx` is the first index > tri_index within [fl_start, fl_end)
                            if idx > fl_start and vertex_triangle_filtering_list[idx - 1] == tri_index:
                                continue

                u1 = pos[t1]
                u2 = pos[t2]
                u3 = pos[t3]

                closest_p, _bary, _feature_type = triangle_closest_point(u1, u2, u3, v)

                dist = wp.length(closest_p - v)

                if dist < max_query_radius:
                    if min_distance_filtering_ref_pos and min_query_radius > 0.0:
                        closest_p_ref, _, __ = triangle_closest_point(
                            min_distance_filtering_ref_pos[t1],
                            min_distance_filtering_ref_pos[t2],
                            min_distance_filtering_ref_pos[t3],
                            min_distance_filtering_ref_pos[v_index],
                        )
                        dist_ref = wp.length(closest_p_ref - min_distance_filtering_ref_pos[v_index])

                        if dist_ref < min_query_radius:
                            continue

                    # record v-f collision to vertex
                    min_dis_to_tris = wp.min(min_dis_to_tris, dist)
                    if vertex_num_collisions < vertex_buffer_size:
                        vertex_colliding_triangles[2 * (vertex_buffer_offset + vertex_num_collisions)] = v_index
                        vertex_colliding_triangles[2 * (vertex_buffer_offset + vertex_num_collisions) + 1] = tri_index
                    else:
                        resize_flags[VERTEX_COLLISION_BUFFER_OVERFLOW_INDEX] = 1
                        if failure_flags:
                            vw = particle_world[v_index]
                            wp.atomic_or(failure_flags, wp.where(vw < 0, world_count, vw), self_contact_overflow_flag)

                    vertex_num_collisions = vertex_num_collisions + 1

                    if triangle_colliding_vertices:
                        wp.atomic_min(triangle_colliding_vertices_min_dist, tri_index, dist)
                        tri_buffer_size = triangle_colliding_vertices_buffer_sizes[tri_index]
                        tri_num_collisions = wp.atomic_add(triangle_colliding_vertices_count, tri_index, 1)

                        if tri_num_collisions < tri_buffer_size:
                            tri_buffer_offset = triangle_colliding_vertices_offsets[tri_index]
                            # record v-f collision to triangle
                            triangle_colliding_vertices[tri_buffer_offset + tri_num_collisions] = v_index
                        else:
                            resize_flags[TRI_COLLISION_BUFFER_OVERFLOW_INDEX] = 1
                            if failure_flags:
                                vw = particle_world[v_index]
                                wp.atomic_or(
                                    failure_flags, wp.where(vw < 0, world_count, vw), self_contact_overflow_flag
                                )

    vertex_colliding_triangles_count[v_index] = vertex_num_collisions
    vertex_colliding_triangles_min_dist[v_index] = min_dis_to_tris


@wp.kernel
def edge_colliding_edges_detection_kernel(
    max_query_radius: float,
    min_query_radius: float,
    bvh_id: wp.handle,
    bvh_group_roots: wp.array[wp.int32],
    pos: wp.array[wp.vec3],
    edge_indices: wp.array2d[wp.int32],
    particle_world: wp.array[wp.int32],
    world_count: wp.int32,
    edge_colliding_edges_offsets: wp.array[wp.int32],
    edge_colliding_edges_buffer_sizes: wp.array[wp.int32],
    edge_edge_parallel_epsilon: float,
    edge_filtering_list: wp.array[wp.int32],
    edge_filtering_list_offsets: wp.array[wp.int32],
    min_distance_filtering_ref_pos: wp.array[wp.vec3],
    self_contact_overflow_flag: wp.uint32,
    # outputs
    edge_colliding_edges: wp.array[wp.int32],
    edge_colliding_edges_count: wp.array[wp.int32],
    edge_colliding_edges_min_dist: wp.array[float],
    resize_flags: wp.array[wp.int32],
    failure_flags: wp.array[wp.uint32],
):
    """
    bvh_id: the bvh id you want to do collision detection on
    max_query_radius: the upper bound of collision distance.
    min_query_radius: the lower bound of collision distance. This distance is evaluated based on min_distance_filtering_ref_pos
    pos: positions of all the vertices that make up edges
    edge_indices: vertex index buffer for each edge
    edge_colliding_edges_offsets: where each edge's collision buffer starts
    edge_colliding_edges_buffer_sizes: size of each edge's collision buffer, will be modified if resizing is needed
    edge_edge_parallel_epsilon: squared length threshold [m²] for treating an edge as a point
    edge_filtering_list: edge indices to exclude from collision checks
    edge_filtering_list_offsets: offsets into the edge filtering list
    min_distance_filtering_ref_pos: reference positions used for minimum-distance filtering
    edge_colliding_edges: flattened buffer of colliding edge indices
    edge_colliding_edges_count: number of edges each edge collides
    edge_colliding_edges_min_dist: each edge's minimum distance to all non-filtered edges
    resize_flags: global collision resize flags; this kernel sets the edge-buffer overflow entry
    """
    e_index = wp.tid()

    e0_v0 = edge_indices[e_index, 2]
    e0_v1 = edge_indices[e_index, 3]

    e0_v0_pos = pos[e0_v0]
    e0_v1_pos = pos[e0_v1]

    lower = wp.min(e0_v0_pos, e0_v1_pos)
    upper = wp.max(e0_v0_pos, e0_v1_pos)

    lower = wp.vec3(lower[0] - max_query_radius, lower[1] - max_query_radius, lower[2] - max_query_radius)
    upper = wp.vec3(upper[0] + max_query_radius, upper[1] + max_query_radius, upper[2] + max_query_radius)

    colliding_edge_index = wp.int32(0)
    edge_num_collisions = wp.int32(0)
    min_dis_to_edges = max_query_radius
    edge_world = particle_world[e0_v0]

    # Only collide an edge with edges in its own world or in the global (world -1)
    # group. The BVH is grouped by world, so a real-world edge queries two subtrees:
    # its own world's, then the global one. A global (world -1) edge can hit any
    # world, so it runs a single pass starting from the BVH root.
    for query_pass in range(2):
        run_query = bool(False)
        query_all = bool(False)
        group_root = wp.int32(-1)

        if edge_world < 0:
            if query_pass == 0:
                run_query = True
                query_all = True
        else:
            if query_pass == 0:
                group_root = bvh_group_roots[edge_world]
            else:
                group_root = bvh_group_roots[world_count]
            run_query = group_root >= 0

        if run_query:
            if query_all:
                query = wp.bvh_query_aabb(bvh_id, lower, upper)
            else:
                query = wp.bvh_query_aabb(bvh_id, lower, upper, group_root)

            colliding_edge_index = wp.int32(0)
            while wp.bvh_query_next(query, colliding_edge_index):
                e1_v0 = edge_indices[colliding_edge_index, 2]
                e1_v1 = edge_indices[colliding_edge_index, 3]

                if e0_v0 == e1_v0 or e0_v0 == e1_v1 or e0_v1 == e1_v0 or e0_v1 == e1_v1:
                    continue

                if edge_filtering_list:
                    fl_start = edge_filtering_list_offsets[e_index]
                    fl_end = edge_filtering_list_offsets[e_index + 1]  # start of next vertex slice (end exclusive)

                    if fl_end > fl_start:
                        # Optional fast-fail using first/last elements (remember end is exclusive)
                        first_val = edge_filtering_list[fl_start]
                        last_val = edge_filtering_list[fl_end - 1]
                        if (colliding_edge_index >= first_val) and (colliding_edge_index <= last_val):
                            idx = binary_search(edge_filtering_list, colliding_edge_index, fl_start, fl_end)
                            if idx > fl_start and edge_filtering_list[idx - 1] == colliding_edge_index:
                                continue
                        # else: key is out of range, cannot be present -> skip_this remains False

                e1_v0_pos = pos[e1_v0]
                e1_v1_pos = pos[e1_v1]

                std = wp.closest_point_edge_edge(e0_v0_pos, e0_v1_pos, e1_v0_pos, e1_v1_pos, edge_edge_parallel_epsilon)
                dist = std[2]

                if dist < max_query_radius:
                    if min_distance_filtering_ref_pos and min_query_radius > 0.0:
                        e0_v0_pos_ref = min_distance_filtering_ref_pos[e0_v0]
                        e0_v1_pos_ref = min_distance_filtering_ref_pos[e0_v1]
                        e1_v0_pos_ref = min_distance_filtering_ref_pos[e1_v0]
                        e1_v1_pos_ref = min_distance_filtering_ref_pos[e1_v1]
                        std_ref = wp.closest_point_edge_edge(
                            e0_v0_pos_ref, e0_v1_pos_ref, e1_v0_pos_ref, e1_v1_pos_ref, edge_edge_parallel_epsilon
                        )

                        dist_ref = std_ref[2]
                        if dist_ref < min_query_radius:
                            continue

                    edge_buffer_offset = edge_colliding_edges_offsets[e_index]
                    edge_buffer_size = edge_colliding_edges_offsets[e_index + 1] - edge_buffer_offset

                    # record e-e collision to e0, and leave e1; e1 will detect this collision from its own thread
                    min_dis_to_edges = wp.min(min_dis_to_edges, dist)
                    if edge_num_collisions < edge_buffer_size:
                        edge_colliding_edges[2 * (edge_buffer_offset + edge_num_collisions)] = e_index
                        edge_colliding_edges[2 * (edge_buffer_offset + edge_num_collisions) + 1] = colliding_edge_index
                    else:
                        resize_flags[EDGE_COLLISION_BUFFER_OVERFLOW_INDEX] = 1
                        if failure_flags:
                            wp.atomic_or(
                                failure_flags,
                                wp.where(edge_world < 0, world_count, edge_world),
                                self_contact_overflow_flag,
                            )

                    edge_num_collisions = edge_num_collisions + 1

    edge_colliding_edges_count[e_index] = edge_num_collisions
    edge_colliding_edges_min_dist[e_index] = min_dis_to_edges


@wp.func
def _edge_separates(a: wp.vec3, b: wp.vec3, normal: wp.vec3, p: wp.vec3, q: wp.vec3, r: wp.vec3, guard: float):
    axis = wp.cross(b - a, normal)
    return wp.min(wp.dot(axis, p - a), wp.min(wp.dot(axis, q - a), wp.dot(axis, r - a))) > guard


@wp.func
def _triangle_separates(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3, q: wp.vec3, r: wp.vec3, span: float):
    # Reject only clear separation along the face normal or across an
    # edge. Account for FP32 roundoff in the cubic and quartic products.
    normal = wp.cross(b - a, c - a)
    guard = 32.0 * 1.1920929e-7 * span * span * span
    x = wp.dot(normal, p - a)
    y = wp.dot(normal, q - a)
    z = wp.dot(normal, r - a)
    if wp.min(x, wp.min(y, z)) > guard or wp.max(x, wp.max(y, z)) < -guard:
        return True
    edge_guard = 2.0 * guard * span
    return (
        _edge_separates(a, b, normal, p, q, r, edge_guard)
        or _edge_separates(b, c, normal, p, q, r, edge_guard)
        or _edge_separates(c, a, normal, p, q, r, edge_guard)
    )


@wp.func
def _triangle_plane_sides(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d, q: wp.vec3d, r: wp.vec3d):
    n = wp.cross(b - a, c - a)
    return wp.vec3d(wp.dot(n, p - a), wp.dot(n, q - a), wp.dot(n, r - a))


@wp.func_native("""
    // Compute the sign of det(b-a, p-a, q-a) without rounding the
    // differences. Expand (a x b) . (q - p) + (p x q) . (b - a).
    // The 24 triple products each contribute at most two components.
    double parts[48];
    int count = 0;
    auto add = [&](double x) {
        // Grow a nonoverlapping expansion with TwoSum, low parts first.
        int n = 0;
        for (int i = 0; i < count; ++i) {
            double y = parts[i], s = x + y, t = s - x;
            double lo = (x - (s - t)) + (y - t);
            if (lo != 0.0) parts[n++] = lo;
            x = s;
        }
        if (x != 0.0) parts[n++] = x;
        count = n;
    };
    auto product = [&](double xy, double z) {
        // Each coordinate has at most 24 significant bits, so xy is
        // exact in binary64. FMA recovers the low part of xy * z.
        double hi = xy * z;
        add(::fma(xy, z, -hi));
        add(hi);
    };
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        product(a[j] * b[k], q[i]);
        product(a[j] * b[k], -p[i]);
        product(a[k] * b[j], p[i]);
        product(a[k] * b[j], -q[i]);
        product(p[j] * q[k], b[i]);
        product(p[j] * q[k], -a[i]);
        product(p[k] * q[j], a[i]);
        product(p[k] * q[j], -b[i]);
    }
    // The most significant nonzero component determines the sign.
    return count ? parts[count - 1] : 0.0;
""")
def _edge_volume_sign(a: wp.vec3d, b: wp.vec3d, p: wp.vec3d, q: wp.vec3d) -> wp.float64: ...


# Keep the expansion's local storage out of the common path.
@wp.func(inline=False)
def _exact_edge_separation(a: wp.vec3d, b: wp.vec3d, p: wp.vec3d, q: wp.vec3d, side: wp.float64):
    return _edge_volume_sign(a, b, p, q) * side > wp.float64(0.0)


@wp.func
def _same_edge_projection(u: wp.vec3d, v: wp.vec3d):
    # Both endpoint differences vanish along the same two axes.
    extent = wp.max(wp.abs(u), wp.abs(v))
    x = extent[0] == wp.float64(0.0)
    y = extent[1] == wp.float64(0.0)
    z = extent[2] == wp.float64(0.0)
    return (x and y) or (x and z) or (y and z)


@wp.func
def _edges_separated(a: wp.vec3d, b: wp.vec3d, p: wp.vec3d, q: wp.vec3d, side: wp.float64, bound: wp.float64):
    volume = wp.dot(wp.cross(b - a, p - a), q - a)
    if wp.abs(volume) <= bound:
        # Matching projections imply coplanarity and are common on
        # layered grids. Otherwise even a rounded zero can hide a gap.
        if _same_edge_projection(a - p, b - q) or _same_edge_projection(a - q, b - p):
            return False
        return _exact_edge_separation(a, b, p, q, side)
    return volume * side > wp.float64(0.0)


@wp.func
def _lone_vertex_first(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, sides: wp.vec3d):
    # Preserve winding while rotating the triangle to start at the
    # vertex on its own side of the opposite plane.
    if sides[0] * sides[1] > wp.float64(0.0):
        return c, a, b, sides[2]
    if sides[0] * sides[2] > wp.float64(0.0):
        return b, c, a, sides[1]
    return a, b, c, sides[0]


@wp.func
def _triangles_intersect(
    a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d, q: wp.vec3d, r: wp.vec3d, span: wp.float64
):
    abc = _triangle_plane_sides(p, q, r, a, b, c)
    pqr = _triangle_plane_sides(a, b, c, p, q, r)
    # Only use strict signs clear of both Warp's plane tolerance and the
    # cubic roundoff bound from _triangle_separates, here in FP64.
    bound = wp.float64(32.0 * 2.220446049250313e-16) * span * span * span
    guard = wp.max(wp.float64(1.0e-6), bound)
    if wp.min(wp.min(wp.abs(abc)), wp.min(wp.abs(pqr))) <= guard:
        # Distinct indices can share a position even after adjacency filtering.
        if a == p or a == q or a == r or b == p or b == q or b == r or c == p or c == q or c == r:
            return True
        # Translate only for Warp. The exact edge test needs the original significands.
        origin = wp.min(wp.min(a, wp.min(b, c)), wp.min(p, wp.min(q, r)))
        return wp.intersect_tri_tri(a - origin, b - origin, c - origin, p - origin, q - origin, r - origin) != 0
    if wp.min(abc) * wp.max(abc) > wp.float64(0.0) or wp.min(pqr) * wp.max(pqr) > wp.float64(0.0):
        return False

    # Both triangles straddle the opposite plane. Their intervals along
    # the planes' intersection line have endpoints on AB, AC and PQ, PR.
    a, b, c, side = _lone_vertex_first(a, b, c, abc)
    p, q, r, other = _lone_vertex_first(p, q, r, pqr)
    # Match the signs so AB and PQ give opposite ends of the intervals.
    # The intervals are disjoint only if AB lies beyond PQ or AC beyond PR.
    if side * other < wp.float64(0.0):
        b, c = c, b
    return not (_edges_separated(a, b, p, q, side, bound) or _edges_separated(a, c, p, r, -side, bound))


@wp.kernel
def triangle_triangle_collision_detection_kernel(
    bvh_id: wp.handle,
    pos: wp.array[wp.vec3],
    tri_indices: wp.array2d[wp.int32],
    tri_groups: wp.array[wp.int32],
    global_group: wp.int32,
    triangle_intersecting_triangles_offsets: wp.array[wp.int32],
    # outputs
    triangle_intersecting_triangles: wp.array[wp.int32],
    triangle_intersecting_triangles_count: wp.array[wp.int32],
    resize_flags: wp.array[wp.int32],
):
    tri_index = wp.tid()
    group = tri_groups[tri_index]
    t1_v1 = tri_indices[tri_index, 0]
    t1_v2 = tri_indices[tri_index, 1]
    t1_v3 = tri_indices[tri_index, 2]

    v1 = pos[t1_v1]
    v2 = pos[t1_v2]
    v3 = pos[t1_v3]

    lower, upper = compute_tri_aabb(v1, v2, v3)

    buffer_offset = triangle_intersecting_triangles_offsets[tri_index]
    buffer_size = triangle_intersecting_triangles_offsets[tri_index + 1] - buffer_offset

    query = wp.bvh_query_aabb(bvh_id, lower, upper)
    tri_index_2 = wp.int32(0)
    intersection_count = wp.int32(0)
    while wp.bvh_query_next(query, tri_index_2):
        # Local worlds are isolated. The global group can intersect any world.
        other_group = tri_groups[tri_index_2]
        if group != other_group and group != global_group and other_group != global_group:
            continue

        t2_v1 = tri_indices[tri_index_2, 0]
        t2_v2 = tri_indices[tri_index_2, 1]
        t2_v3 = tri_indices[tri_index_2, 2]

        # filter out intersection test with neighbor triangles
        if (
            vertex_adjacent_to_triangle(t1_v1, t2_v1, t2_v2, t2_v3)
            or vertex_adjacent_to_triangle(t1_v2, t2_v1, t2_v2, t2_v3)
            or vertex_adjacent_to_triangle(t1_v3, t2_v1, t2_v2, t2_v3)
        ):
            continue

        u1 = pos[t2_v1]
        u2 = pos[t2_v2]
        u3 = pos[t2_v3]

        other_lower, other_upper = compute_tri_aabb(u1, u2, u3)
        origin = wp.min(lower, other_lower)
        extent = wp.max(upper, other_upper) - origin
        span = wp.max(extent[0], wp.max(extent[1], extent[2]))
        if span == 0.0:
            continue

        # Plane tests alone cannot rule out small gaps at edge crossings.
        # Use FP32 only to reject clear misses, including coplanar ones.
        if _triangle_separates(v1, v2, v3, u1, u2, u3, span) or _triangle_separates(u1, u2, u3, v1, v2, v3, span):
            continue

        # Warp zeros plane evaluations below 1e-6. A span of at least 64
        # keeps this below 4e-12 of the cubed span. Doubling preserves
        # exact touches that rounding by an arbitrary scale can separate.
        scale = wp.float64(1.0)
        while span < 64.0:
            span *= 2.0
            scale *= wp.float64(2.0)

        # Keep binary32 significands intact for the edge sign test.
        if _triangles_intersect(
            wp.vec3d(v1) * scale,
            wp.vec3d(v2) * scale,
            wp.vec3d(v3) * scale,
            wp.vec3d(u1) * scale,
            wp.vec3d(u2) * scale,
            wp.vec3d(u3) * scale,
            wp.float64(span),
        ):
            if intersection_count < buffer_size:
                triangle_intersecting_triangles[buffer_offset + intersection_count] = tri_index_2
            else:
                resize_flags[TRI_TRI_COLLISION_BUFFER_OVERFLOW_INDEX] = 1
            intersection_count = intersection_count + 1

    triangle_intersecting_triangles_count[tri_index] = intersection_count


# endregion
