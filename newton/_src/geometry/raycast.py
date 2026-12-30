# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Some ray intersection functions are adapted from https://iquilezles.org/articles/intersectors/

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import warp as wp

from ..core import MAXVAL
from .bvh import BVH_SHAPE_INACTIVE
from .types import GeoType

if TYPE_CHECKING:
    from ..sim import Model

# A small constant to avoid division by zero and other numerical issues
MINVAL = 1e-15
# Generic small epsilon for numerical comparisons
EPSILON = 1e-6
# Tolerance for near-parallel ray rejection (e.g. ray vs plane)
PARALLEL_TOL = 1e-6

_DEFAULT_MESH_MAX_T = 1.0e6


@wp.func
def _spinlock_acquire(lock: wp.array[wp.int32]):
    # Try to acquire the lock by setting it to 1 if it's 0
    while wp.atomic_cas(lock, 0, 0, 1) == 1:
        pass


@wp.func
def _spinlock_release(lock: wp.array[wp.int32]):
    # Release the lock by setting it back to 0
    wp.atomic_exch(lock, 0, 0)


@wp.func
def safe_div_vec3(x: wp.vec3, y: wp.vec3) -> wp.vec3:
    """Component-wise division that substitutes ``EPSILON`` for zero denominators."""
    return wp.vec3(
        x[0] / wp.where(y[0] != 0.0, y[0], EPSILON),
        x[1] / wp.where(y[1] != 0.0, y[1], EPSILON),
        x[2] / wp.where(y[2] != 0.0, y[2], EPSILON),
    )


@wp.func
def map_ray_to_local(
    transform: wp.transform,
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    scale: wp.vec3 = wp.vec3(1.0),  # noqa: B008  # Warp bakes @wp.func defaults at compile time
) -> tuple[wp.vec3, wp.vec3]:
    """Maps a ray from world space into the local shape frame, dividing by per-axis scale.

    Args:
        transform: World transform of the shape.
        ray_origin: Starting point of the ray in world space.
        ray_direction: Direction of the ray in world space.
        scale: Per-axis scale of the shape; the local ray is divided by this.

    Returns:
        Tuple of (ray_origin_local, ray_direction_local) in the shape's local frame.
    """
    inv_transform = wp.transform_inverse(transform)
    ray_origin_local = wp.transform_point(inv_transform, ray_origin)
    ray_direction_local = wp.transform_vector(inv_transform, ray_direction)
    if scale[0] != 1.0 or scale[1] != 1.0 or scale[2] != 1.0:
        inv_size = safe_div_vec3(wp.vec3(1.0), scale)
        ray_origin_local = wp.cw_mul(ray_origin_local, inv_size)
        ray_direction_local = wp.cw_mul(ray_direction_local, inv_size)
    return ray_origin_local, ray_direction_local


@wp.func
def ray_intersect_sphere(ray_origin: wp.vec3, ray_direction: wp.vec3, r: float) -> tuple[float, wp.vec3]:
    """Computes ray-sphere intersection in the sphere's local frame.

    Args:
        ray_origin: The origin of the ray in the sphere's local frame.
        ray_direction: The direction of the ray in the sphere's local frame.
        r: The radius of the sphere.

    Returns:
        The distance and local-space normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)

    d_len_sq = wp.dot(ray_direction, ray_direction)
    if d_len_sq < MINVAL:
        return t_hit, normal

    inv_d_len = 1.0 / wp.sqrt(d_len_sq)
    d_local_norm = ray_direction * inv_d_len

    oc = ray_origin
    b = wp.dot(oc, d_local_norm)
    c = wp.dot(oc, oc) - r * r

    delta = b * b - c
    if delta >= 0.0:
        sqrt_delta = wp.sqrt(delta)
        t1 = -b - sqrt_delta
        if t1 >= 0.0:
            t_hit = t1 * inv_d_len
        else:
            t2 = -b + sqrt_delta
            if t2 >= 0.0:
                t_hit = t2 * inv_d_len

    if t_hit >= 0.0:
        normal = wp.normalize(ray_origin + t_hit * ray_direction)

    return t_hit, normal


@wp.func
def ray_intersect_particle_sphere(
    ray_origin: wp.vec3, ray_direction: wp.vec3, center: wp.vec3, radius: float
) -> tuple[float, wp.vec3]:
    """Compute the closest hit along a (unit-length) ray against a sphere defined directly in world space.

    Args:
        ray_origin: The origin of the ray in world space.
        ray_direction: The direction of the ray in world space (should be normalized).
        center: The center of the sphere in world space.
        radius: The radius of the sphere.

    Returns:
        The distance and normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)

    oc = ray_origin - center
    proj = wp.dot(ray_direction, oc)
    c = wp.dot(oc, oc) - radius * radius
    disc = proj * proj - c

    if disc < 0.0:
        return t_hit, normal

    sqrt_disc = wp.sqrt(disc)
    t_hit = -proj - sqrt_disc
    if t_hit < 0.0:
        # hit behind ray origin, try other root
        t_hit = -proj + sqrt_disc

    if t_hit < 0.0:
        return -1.0, wp.vec3(0.0)

    normal = wp.normalize(ray_origin + t_hit * ray_direction - center)
    return t_hit, normal


@wp.func
def ray_intersect_ellipsoid(ray_origin: wp.vec3, ray_direction: wp.vec3, semi_axes: wp.vec3) -> tuple[float, wp.vec3]:
    """Computes ray-ellipsoid intersection in the ellipsoid's local frame.

    The ellipsoid is defined by semi-axes (a, b, c) along the local X, Y, Z axes respectively.
    Based on Inigo Quilez's ellipsoid intersection algorithm.

    Args:
        ray_origin: The origin of the ray in the ellipsoid's local frame.
        ray_direction: The direction of the ray in the ellipsoid's local frame.
        semi_axes: The semi-axes (a, b, c) of the ellipsoid.

    Returns:
        The distance and local-space normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)

    # Reject degenerate rays (matching sphere/capsule pattern)
    d_len_sq = wp.dot(ray_direction, ray_direction)
    if d_len_sq < MINVAL:
        return t_hit, normal

    ra = semi_axes

    # Ensure semi-axes are valid
    if ra[0] < MINVAL or ra[1] < MINVAL or ra[2] < MINVAL:
        return t_hit, normal

    # Scale by inverse semi-axes (transforms ellipsoid to unit sphere)
    ocn = wp.cw_div(ray_origin, ra)
    rdn = wp.cw_div(ray_direction, ra)

    a = wp.dot(rdn, rdn)
    b = wp.dot(ocn, rdn)
    c = wp.dot(ocn, ocn)

    h = b * b - a * (c - 1.0)
    if h < 0.0:
        return t_hit, normal  # No intersection

    h = wp.sqrt(h)

    # Two intersection points: (-b - h) / a and (-b + h) / a
    t1 = (-b - h) / a
    t2 = (-b + h) / a

    # Return nearest positive intersection
    if t1 >= 0.0:
        t_hit = t1
    elif t2 >= 0.0:
        t_hit = t2

    if t_hit >= 0.0:
        hit_local = ray_origin + t_hit * ray_direction
        inv_size = safe_div_vec3(wp.vec3(1.0), semi_axes)
        inv_size_sq = wp.cw_mul(inv_size, inv_size)
        normal = wp.normalize(wp.cw_mul(hit_local, inv_size_sq))

    return t_hit, normal


@wp.func
def ray_intersect_box(ray_origin: wp.vec3, ray_direction: wp.vec3, size: wp.vec3) -> tuple[float, wp.vec3]:
    """Computes ray-box intersection in the box's local frame.

    Args:
        ray_origin: The origin of the ray in the box's local frame.
        ray_direction: The direction of the ray in the box's local frame.
        size: The half-extents of the box.

    Returns:
        The distance and local-space normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)
    t_near = -1.0e10
    t_far = 1.0e10
    near_axis = int(0)
    far_axis = int(0)
    hit = 1

    for i in range(3):
        if wp.abs(ray_direction[i]) < MINVAL:
            if ray_origin[i] < -size[i] or ray_origin[i] > size[i]:
                hit = 0
        else:
            inv_d_i = 1.0 / ray_direction[i]
            t1 = (-size[i] - ray_origin[i]) * inv_d_i
            t2 = (size[i] - ray_origin[i]) * inv_d_i
            if t1 > t2:
                temp = t1
                t1 = t2
                t2 = temp
            if t1 > t_near:
                t_near = t1
                near_axis = i
            if t2 < t_far:
                t_far = t2
                far_axis = i

    if hit == 1 and t_near <= t_far and t_far >= 0.0:
        # The entry face faces against the ray; from inside, the exit face faces along it.
        if t_near >= 0.0:
            t_hit = t_near
            normal[near_axis] = -wp.sign(ray_direction[near_axis])
        else:
            t_hit = t_far
            normal[far_axis] = wp.sign(ray_direction[far_axis])

    return t_hit, normal


@wp.func_native("""
    // Compensate the rounded product so a collinear ray has zero moment.
    wp::vec3 m;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const float p = _origin[k] * _direction[j];
        m[i] = ::fmaf(_origin[j], _direction[k], -p) + ::fmaf(-_origin[k], _direction[j], p);
    }
    return m;
""")
def _compensated_cross(_origin: wp.vec3, _direction: wp.vec3) -> wp.vec3: ...


@wp.func
def ray_intersect_cylinder(
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    r: float,
    h: float,
    barrel_radius: float = 0.0,
    capsule: bool = False,
    max_t: float = 1.0e9,
    z_low: float = 0.0,
    unit_normal: bool = True,
) -> tuple[float, wp.vec3]:
    """Intersect a straight or barrel cylinder, or its hemispherically capped variant (capsule).

    The cylinder is centered at the local origin with its axis along local Z.

    Args:
        ray_origin: The origin of the ray in the cylinder's local frame.
        ray_direction: The direction of the ray in the cylinder's local frame.
        r: The radius of the cylinder.
        h: The half-height of the cylinder.
        barrel_radius: Radius of the circular side profile. Zero creates straight sides. Ray casting
            approximates a nonzero circular profile with a truncated ellipsoid that matches its end
            and equatorial radii.
        capsule: Use hemispherical caps instead of flat disks.
        max_t: Exclusive upper bound on the local ray parameter.
        z_low: Sub-ULP axial offset of the origin for tall shapes.
        unit_normal: Normalize here unless the caller normalizes after rotating to world space.

    Returns:
        The distance and local-space normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)
    min_t = float(MAXVAL)
    axial_scale = 0.0
    equatorial_radius = r

    if barrel_radius > 0.0 and h > MINVAL:
        equatorial_radius = r + barrel_radius - wp.sqrt(barrel_radius * barrel_radius - h * h)
        axial_scale = (equatorial_radius * equatorial_radius - r * r) / (h * h)

    # A straight cylinder is the axial_scale=0 case. For barrel cylinders this
    # is a truncated ellipsoid matching the circular profile at its ends and equator.
    oz = ray_origin[2]
    dz = ray_direction[2]
    a = ray_direction[0] * ray_direction[0] + ray_direction[1] * ray_direction[1] + axial_scale * dz * dz
    b = ray_origin[0] * ray_direction[0] + ray_origin[1] * ray_direction[1] + axial_scale * oz * dz
    # Subtract the origin before applying its small axial residual on long shapes.
    to_top = (h - oz) - z_low
    to_bot = (-h - oz) - z_low

    # Compute the discriminant from the transverse distance, not b² - ac.
    moment = _compensated_cross(ray_origin, ray_direction)
    delta = a * equatorial_radius * equatorial_radius - moment[2] * moment[2]
    if axial_scale > 0.0:
        delta -= axial_scale * moment[0] * moment[0] + axial_scale * moment[1] * moment[1]
    if a > 0.0 and delta >= 0.0:
        root = wp.sqrt(delta)
        inv_a = 1.0 / a
        t_side = (-b - root) * inv_a
        z_side = t_side * dz
        if t_side < 0.0 or z_side < to_bot or z_side > to_top:
            t_side = (-b + root) * inv_a
            z_side = t_side * dz
        if t_side >= 0.0 and to_bot <= z_side and z_side <= to_top:
            min_t = t_side

    # Refine the ellipsoid hit against the circular profile. One Newton step
    # removes most of the approximation error without a quartic torus solver.
    if barrel_radius > 0.0 and min_t < MAXVAL:
        hit_side = ray_origin + min_t * ray_direction
        radial_side = wp.sqrt(hit_side[0] * hit_side[0] + hit_side[1] * hit_side[1])
        circle_sq = barrel_radius * barrel_radius - hit_side[2] * hit_side[2]
        if radial_side > MINVAL and circle_sq > MINVAL:
            circle_side = wp.sqrt(circle_sq)
            end_radial_offset = wp.sqrt(barrel_radius * barrel_radius - h * h)
            residual = radial_side - r - circle_side + end_radial_offset
            radial_derivative = (hit_side[0] * ray_direction[0] + hit_side[1] * ray_direction[1]) / radial_side
            axial_derivative = hit_side[2] * ray_direction[2] / circle_side
            derivative = radial_derivative + axial_derivative
            if wp.abs(derivative) > MINVAL:
                refined_t = min_t - residual / derivative
                refined_z = ray_origin[2] + refined_t * ray_direction[2]
                if refined_t >= 0.0 and wp.abs(refined_z) <= h:
                    min_t = refined_t

    side_t = min_t
    cap_normal = wp.vec3(0.0)
    if capsule:
        # The two end spheres share the side quadratic's radial terms.
        a_cap = a + dz * dz
        if a_cap > MINVAL:
            for i in range(2):
                sign = wp.where(i == 0, 1.0, -1.0)
                z = -wp.where(i == 0, to_top, to_bot)
                b_cap = b + z * dz
                cross_cap = _compensated_cross(wp.vec3(ray_origin[0], ray_origin[1], z), ray_direction)
                delta_cap = a_cap * r * r - wp.dot(cross_cap, cross_cap)
                if delta_cap >= 0.0:
                    # The normal scaled by a_cap is d x (o x d) +/- sqrt(delta) d.
                    # Form it directly: the two distances can round to the same float.
                    foot = _compensated_cross(ray_direction, cross_cap)
                    root_cap = wp.sqrt(delta_cap)
                    n = foot - root_cap * ray_direction
                    t_num = -b_cap - root_cap
                    if t_num < 0.0 or sign * n[2] < 0.0:
                        n = foot + root_cap * ray_direction
                        t_num = -b_cap + root_cap
                    t = t_num / a_cap
                    if t >= 0.0 and t < min_t and sign * n[2] >= 0.0:
                        min_t = t
                        cap_normal = n
    elif wp.abs(dz) > MINVAL:
        inv_d_z = 1.0 / dz
        for i in range(2):
            t = wp.where(i == 0, to_top, to_bot) * inv_d_z
            if 0.0 <= t and t < min_t:
                x = ray_origin[0] + t * ray_direction[0]
                y = ray_origin[1] + t * ray_direction[1]
                if x * x + y * y <= r * r:
                    min_t = t
                    cap_normal = wp.vec3(0.0, 0.0, wp.where(i == 0, 1.0, -1.0))

    if min_t < max_t:
        t_hit = min_t
        hit_local = ray_origin + t_hit * ray_direction
        # A side hit can round to the height of a cap. Use the winning root.
        if t_hit < side_t:
            normal_local = wp.vec3(cap_normal)
        elif barrel_radius > 0.0:
            radial_length = wp.sqrt(hit_local[0] * hit_local[0] + hit_local[1] * hit_local[1])
            # Scale by the profile height instead of dividing by it: it vanishes at a tangent rim.
            circle_sq = barrel_radius * barrel_radius - hit_local[2] * hit_local[2]
            radial_scale = wp.sqrt(wp.max(circle_sq, 0.0)) / wp.max(radial_length, MINVAL)
            normal_local = wp.vec3(hit_local[0] * radial_scale, hit_local[1] * radial_scale, hit_local[2])
        else:
            normal_local = wp.vec3(hit_local[0], hit_local[1], 0.0)
        normal = wp.normalize(normal_local) if unit_normal else normal_local

    return t_hit, normal


@wp.func
def ray_intersect_cone(
    ray_origin: wp.vec3, ray_direction: wp.vec3, radius: float, half_height: float
) -> tuple[float, wp.vec3]:
    """Computes ray-cone intersection in the cone's local frame.

    The cone is oriented along the local Z-axis with the tip at +half_height and base at -half_height.

    Args:
        ray_origin: The origin of the ray in the cone's local frame.
        ray_direction: The direction of the ray in the cone's local frame.
        radius: The radius of the cone's base.
        half_height: Half the height of the cone (distance from center to tip/base).

    Returns:
        The distance and local-space normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)

    if wp.abs(half_height) < MINVAL:
        return t_hit, normal

    if radius <= 0.0:
        return t_hit, normal

    # pa = tip (cone extremes), pb = base center, ra = 0 (tip radius), rb = radius (base radius)
    # Check conventions.rst, section "Newton Collision Primitives"
    pa = wp.vec3(0.0, 0.0, half_height)  # tip at +half_height
    pb = wp.vec3(0.0, 0.0, -half_height)  # base center at -half_height
    ra = 0.0  # radius at tip
    rb = radius  # radius at base

    ba = pb - pa
    oa = ray_origin - pa
    ob = ray_origin - pb
    m0 = wp.dot(ba, ba)
    m1 = wp.dot(oa, ba)
    m2 = wp.dot(ray_direction, ba)
    m3 = wp.dot(ray_direction, oa)
    m5 = wp.dot(oa, oa)
    m9 = wp.dot(ob, ba)

    # caps
    if m1 < 0.0:
        temp = oa * m2 - ray_direction * m1
        if wp.dot(temp, temp) < (ra * ra * m2 * m2):
            if wp.abs(m2) > MINVAL:
                t_hit = -m1 / m2
    elif m9 > 0.0:
        if wp.abs(m2) > MINVAL:
            t = -m9 / m2
            temp_ob = ob + ray_direction * t
            if wp.dot(temp_ob, temp_ob) < (rb * rb):
                t_hit = t

    if t_hit < 0.0:
        # body
        rr = ra - rb
        hy = m0 + rr * rr
        k2 = m0 * m0 - m2 * m2 * hy
        k1 = m0 * m0 * m3 - m1 * m2 * hy + m0 * ra * (rr * m2 * 1.0)
        k0 = m0 * m0 * m5 - m1 * m1 * hy + m0 * ra * (rr * m1 * 2.0 - m0 * ra)
        h = k1 * k1 - k2 * k0

        if h >= 0.0 and wp.abs(k2) >= MINVAL:
            t = (-k1 - wp.sqrt(h)) / k2
            y = m1 + t * m2
            if y >= 0.0 and y <= m0:
                t_hit = t

    if t_hit >= 0.0:
        hit_local = ray_origin + t_hit * ray_direction
        if wp.abs(hit_local[2] - half_height) <= EPSILON:
            normal_local = wp.vec3(0.0, 0.0, 1.0)
        elif wp.abs(hit_local[2] + half_height) <= EPSILON:
            normal_local = wp.vec3(0.0, 0.0, -1.0)
        else:
            radial_sq = hit_local[0] * hit_local[0] + hit_local[1] * hit_local[1]
            radial = wp.sqrt(radial_sq)
            if radial <= EPSILON:
                normal_local = wp.vec3(0.0, 0.0, 1.0)
            else:
                denom = wp.max(2.0 * wp.abs(half_height), EPSILON)
                slope = radius / denom
                normal_local = wp.normalize(wp.vec3(hit_local[0], hit_local[1], slope * radial))
        normal = wp.normalize(normal_local)

    return t_hit, normal


@wp.func
def ray_intersect_plane(
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    size: wp.vec3,
    enable_backface_culling: bool = False,
) -> tuple[float, wp.vec3]:
    """Computes ray-plane intersection in the plane's local frame.

    The plane lies at z = 0 in local space with normal along +Z.  ``size`` holds ``(width, length, 0)``:
    the full extents along local X and Y.  A value of ``0`` means infinite in that axis.  By default the
    plane is double-sided: rays approaching from either side register intersections. Set
    ``enable_backface_culling`` to reject rays that approach from behind the +Z normal.

    Args:
        ray_origin: The origin of the ray in the plane's local frame.
        ray_direction: The direction of the ray in the plane's local frame.
        size: ``(width, length, 0)`` -- full extents; ``0`` = infinite.
        enable_backface_culling: When ``True``, reject hits approached from behind the +Z normal.

    Returns:
        The distance and local-space normal of the intersection point along the ray, or -1.0 and a zero vector if there is no intersection.
    """
    t_hit = -1.0
    normal = wp.vec3(0.0)

    # Ray parallel to the plane (or degenerate)
    if wp.abs(ray_direction[2]) < PARALLEL_TOL:
        return t_hit, normal

    # Cull rays approaching from behind (aligned with the +Z normal)
    if enable_backface_culling and ray_direction[2] > 0.0:
        return t_hit, normal

    t = -ray_origin[2] / ray_direction[2]
    if t < 0.0:
        return t_hit, normal

    hit_x = ray_origin[0] + t * ray_direction[0]
    hit_y = ray_origin[1] + t * ray_direction[1]

    half_w = size[0] * 0.5
    half_l = size[1] * 0.5

    if half_w > 0.0 and wp.abs(hit_x) > half_w:
        return t_hit, normal
    if half_l > 0.0 and wp.abs(hit_y) > half_l:
        return t_hit, normal

    t_hit = t
    normal = wp.vec3(0.0, 0.0, 1.0)

    return t_hit, normal


def _make_ray_intersect_mesh(compute_normal: bool):
    """Build a ray-mesh intersection ``@wp.func``, specialized at compile time on whether the
    surface normal is computed. ``wp.static(compute_normal)`` folds away the normal work in the
    depth-only / shadow variant, so no code is duplicated (see :data:`ray_intersect_mesh` and
    :data:`ray_intersect_mesh_no_normal`).
    """

    @wp.func
    def ray_intersect_mesh(
        ray_origin: wp.vec3,
        ray_direction: wp.vec3,
        size: wp.vec3,
        mesh_id: wp.handle,
        enable_backface_culling: bool,
        max_t: float,
        root: int = -1,
    ) -> tuple[float, wp.vec3, float, float, int]:
        """Computes ray-mesh intersection in the mesh's local frame using Warp's built-in mesh query.

        Args:
            ray_origin: The origin of the ray in the mesh's local frame.
            ray_direction: The direction of the ray in the mesh's local frame.
            size: The 3D scale of the mesh, used to scale-correct the returned local normal.
            mesh_id: The Warp mesh ID for raycasting.
            enable_backface_culling: When ``True``, reject hits whose triangle normal
                is aligned with the ray direction (back faces).
            max_t: Maximum parameter ``t`` along the local ray to consider.
            root: Root node index for grouped mesh traversal, or ``-1`` for the global root.

        Returns:
            Tuple ``(distance, normal, u, v, face_index)``. The distance along the ray and the local-space normal of the intersection point (a zero vector in the ``no_normal`` variant), or -1.0 and a zero vector if there is no intersection; on miss, ``u`` and ``v`` are ``0.0`` and ``face_index`` is -1.
        """
        if not mesh_id:
            return -1.0, wp.vec3(0.0), 0.0, 0.0, -1

        query = wp.mesh_query_ray(mesh_id, ray_origin, ray_direction, max_t, root)

        if query.result:
            if not enable_backface_culling or wp.dot(ray_direction, query.normal) < 0.0:
                normal = wp.vec3(0.0)
                if wp.static(compute_normal):
                    normal = wp.normalize(safe_div_vec3(query.normal, size))
                return query.t, normal, query.u, query.v, query.face

        return -1.0, wp.vec3(0.0), 0.0, 0.0, -1

    return ray_intersect_mesh


ray_intersect_mesh = _make_ray_intersect_mesh(True)
ray_intersect_mesh_no_normal = _make_ray_intersect_mesh(False)


@wp.func
def ray_intersect_mesh_anyhit(
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    mesh_id: wp.handle,
    max_t: float,
    root: int = -1,
) -> float:
    """Tests whether a ray hits a mesh within ``max_t``, in the mesh's local frame.

    Uses Warp's any-hit mesh query, which returns on the first intersection without
    searching for the closest one -- cheaper than :func:`ray_intersect_mesh` for
    occlusion/shadow rays that only need existence of a hit.

    Args:
        ray_origin: The origin of the ray in the mesh's local frame.
        ray_direction: The direction of the ray in the mesh's local frame.
        mesh_id: The Warp mesh ID for raycasting.
        max_t: Maximum parameter ``t`` along the local ray to consider.
        root: Root node index for grouped mesh traversal, or ``-1`` for the global root.

    Returns:
        ``0.0`` if the ray hits the mesh within ``max_t``, otherwise ``-1.0``.
    """
    if not mesh_id:
        return -1.0

    hit = wp.mesh_query_ray_anyhit(mesh_id, ray_origin, ray_direction, max_t, root)

    if hit:
        return 0.0

    return -1.0


@wp.func
def _intersect_round_shape(
    size: wp.vec3,
    geomtype: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: float = 1.0e9,
    z_low: float = 0.0,
    unit_normal: bool = True,
) -> tuple[float, wp.vec3]:
    """Intersect a straight or barrel cylinder, or a cylinder with spherical caps."""
    return ray_intersect_cylinder(
        origin, direction, size[0], size[1], size[2], geomtype == GeoType.CAPSULE, max_t, z_low, unit_normal
    )


@wp.func
def ray_intersect_shape_local(
    size: wp.vec3,
    geomtype: int,
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    enable_backface_culling: bool,
) -> tuple[float, wp.vec3]:
    """Intersects a ray in the shape's local frame; returns the distance and local normal, or -1.0."""
    t_hit = -1.0
    normal = wp.vec3(0.0)
    if geomtype == GeoType.PLANE:
        t_hit, normal = ray_intersect_plane(ray_origin, ray_direction, size, enable_backface_culling)
    elif geomtype == GeoType.SPHERE:
        t_hit, normal = ray_intersect_sphere(ray_origin, ray_direction, size[0])
    elif geomtype == GeoType.BOX:
        t_hit, normal = ray_intersect_box(ray_origin, ray_direction, size)
    elif geomtype == GeoType.CAPSULE or geomtype == GeoType.CYLINDER:
        # Already-local rays lack the world inputs needed to rebase safely.
        t_hit, normal = _intersect_round_shape(size, geomtype, ray_origin, ray_direction)
    elif geomtype == GeoType.CONE:
        t_hit, normal = ray_intersect_cone(ray_origin, ray_direction, size[0], size[1])
    elif geomtype == GeoType.ELLIPSOID:
        t_hit, normal = ray_intersect_ellipsoid(ray_origin, ray_direction, size)
    return t_hit, normal


@wp.func_native("""
    const bool rotated = _pose.q.x != 0.0f || _pose.q.y != 0.0f || _pose.q.z != 0.0f;
    const double radius = double(_size[0]) + (_size[2] > 0.0f ? _size[1] : 0.0f);
    const wp::vec3 offset = wp::sub(_pose.p, _origin);
    // A sphere enclosing the box cheaply excludes distant origins (2*sqrt(3) < 4).
    const float bound = _size[1] + 4.0f * static_cast<float>(radius);
    double anchor = wp::dot(offset, _direction);
    bool rebase = true;
    wp::vec3d o;
    const bool nearby = wp::dot(offset, offset) <= bound * bound;
    if (nearby) {
        o = wp::sub(wp::vec3d(_origin), wp::vec3d(_pose.p));
        if (rotated) {
            o = wp::quat_rotate_inv(wp::quat_t<double>(_pose.q), o);
        }
        if (::fabs(o[0]) <= 2.0 * radius && ::fabs(o[1]) <= 2.0 * radius && ::fabs(o[2]) <= _size[1] + 2.0 * radius) {
            return wp::vec4d(o[0], o[1], o[2], 0.0);
        }

        // Projecting to the center of a tall shape can erase a nearby side hit.
        // Keep the local origin while float resolves the radius, otherwise
        // use the dominant transverse plane crossing, not the axial offset.
        const double limit = (1 << 24) * radius;
        rebase = ::fabs(o[0]) >= limit || ::fabs(o[1]) >= limit;
        anchor = 0.0;
        if (rebase) {
            const wp::vec3d local_d = wp::quat_rotate_inv(wp::quat_t<double>(_pose.q), wp::vec3d(_direction));
            const int i = ::fabs(local_d[0]) >= ::fabs(local_d[1]) ? 0 : 1;
            anchor = local_d[i] != 0.0 ? -o[i] / local_d[i] : 0.0;
        }
    }

    // For compact shapes, rotate just the point after the world-space shift.
    const bool rotate_after = rotated && !nearby && _size[1] <= radius;
    if (rebase) {
        for (int i = 0; i < 3; ++i) {
            // Subtract shared translations first, retaining any sub-ULP offset (FastTwoSum).
            const float a = _origin[i], b = _pose.p[i];
            const float delta = a - b;
            const float low = ::fabsf(a) >= ::fabsf(b) ? (a - delta) - b : a - (delta + b);
            o[i] = ::fma(anchor, double(_direction[i]), double(delta)) + low;
        }
    }
    wp::vec3d d(_direction);
    if (rotated && !rotate_after) {
        const wp::quat_t<double> q(_pose.q);
        if (rebase) {
            o = wp::quat_rotate_inv(q, o);
        }
        d = wp::quat_rotate_inv(q, d);
    }
    // Compare entry parameters as ratios and divide only for the limiting slab.
    double num = -anchor, den = 1.0;
    for (int i = 0; i < 3; ++i) {
        const double extent = 2.0 * radius + (i == 2 || rotate_after ? _size[1] : 0.0f);
        const double entry = (d[i] > 0.0 ? -o[i] : o[i]) - extent;
        const double speed = ::fabs(d[i]);
        if (speed > 0.0 && entry * den > num * speed) {
            num = entry;
            den = speed;
        }
    }
    const double shift = den == 1.0 ? num : num / den;
    wp::vec3d p = wp::add(o, wp::mul(d, shift));
    if (rotate_after) {
        p = wp::quat_rotate_inv(wp::quat_t<double>(_pose.q), p);
    }
    return wp::vec4d(p[0], p[1], p[2], anchor + shift);
""")
def _shift_ray_precise(_pose: wp.transform, _size: wp.vec3, _origin: wp.vec3, _direction: wp.vec3) -> wp.vec4d: ...


@wp.func(inline=False)
def _shift_ray(pose: wp.transform, size: wp.vec3, origin: wp.vec3, direction: wp.vec3):
    s = _shift_ray_precise(pose, size, origin, direction)
    z = float(s[2])
    o = wp.vec3(float(s[0]), float(s[1]), z)
    hi = float(s[3])
    return o, hi, float(s[3] - wp.float64(hi)), float(s[2] - wp.float64(z))


def _make_ray_intersect_shape(compute_normal: bool):
    """Build the primitive-dispatch ``@wp.func``, specialized at compile time on whether the
    surface normal is computed. ``wp.static(compute_normal)`` folds away the normal transform in
    the depth-only / shadow variant (and, being unused, the primitives' local-normal work is then
    dead-code-eliminated), so no code is duplicated (see :data:`ray_intersect_shape` and
    :data:`ray_intersect_shape_no_normal`).
    """

    @wp.func
    def ray_intersect_shape(
        geom_to_world: wp.transform,
        size: wp.vec3,
        geomtype: int,
        ray_origin: wp.vec3,
        ray_direction: wp.vec3,
        enable_backface_culling: bool,
    ) -> tuple[float, wp.vec3]:
        """Maps a world-space ray into the shape's local frame, dispatches to the matching primitive routine, and rotates the normal back to world.

        Handles primitive shapes only. Mesh-backed shapes (MESH, CONVEX_MESH, HFIELD) are
        intersected via :func:`ray_intersect_mesh`; callers dispatch on the geometry type and
        pick the matching routine.

        Args:
            geom_to_world: The world transform of the shape.
            size: The size of the geometry.
            geomtype: The type of the geometry.
            ray_origin: The origin of the ray in world space.
            ray_direction: The direction of the ray in world space.
            enable_backface_culling: When ``True``, reject plane hits approached from
                behind (ray direction aligned with the plane normal).

        Returns:
            The distance and world-space normal of the intersection point along the ray (a zero vector in the ``no_normal`` variant), or -1.0 and a zero vector if there is no intersection.
        """
        ray_origin_local, ray_direction_local = map_ray_to_local(geom_to_world, ray_origin, ray_direction)

        if geomtype == GeoType.CAPSULE or geomtype == GeoType.CYLINDER:
            # The center can be behind the ray even on a distant side hit.
            # Check the origin and half-height before float32 loses unit resolution.
            hi = float(0.0)
            lo = float(0.0)
            z_low = float(0.0)
            limit = wp.static(2.0**24)
            if wp.dot(ray_origin_local, ray_origin_local) >= limit * limit or size[1] >= limit:
                ray_origin_local, hi, lo, z_low = _shift_ray(geom_to_world, size, ray_origin, ray_direction)
            t_hit, normal_local = _intersect_round_shape(
                size, geomtype, ray_origin_local, ray_direction_local, MAXVAL, z_low, unit_normal=False
            )
            if t_hit >= 0.0:
                t_hit = hi + (lo + t_hit)
        else:
            t_hit, normal_local = ray_intersect_shape_local(
                size, geomtype, ray_origin_local, ray_direction_local, enable_backface_culling
            )

        normal = wp.vec3(0.0)
        if wp.static(compute_normal):
            if t_hit >= 0.0:
                normal = wp.normalize(wp.transform_vector(geom_to_world, normal_local))

        return t_hit, normal

    return ray_intersect_shape


ray_intersect_shape = _make_ray_intersect_shape(True)
ray_intersect_shape_no_normal = _make_ray_intersect_shape(False)


@wp.kernel
def raycast_kernel(
    # Model
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    geom_type: wp.array[int],
    geom_size: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.handle],
    # Ray
    ray_origin: wp.vec3,
    ray_direction: wp.vec3,
    # Lock helper
    lock: wp.array[wp.int32],
    # Output
    min_dist: wp.array[float],
    min_index: wp.array[int],
    min_body_index: wp.array[int],
    # Optional: world offsets for multi-world picking
    shape_world: wp.array[int],
    world_offsets: wp.array[wp.vec3],
    visible_worlds_mask: wp.array[int],
    # Optional: body variant rows, whose empty rows are skipped
    shape_variant_row: wp.array[wp.bool],
    shape_variant_shape: wp.array[wp.int32],
):
    """Computes the intersection of a ray with all geometries in the scene.

    HFIELD shapes use their ``wp.Mesh`` ID from ``shape_source_ptr``; the mesh is
    built during :meth:`~newton.ModelBuilder.finalize`.

    Args:
        body_q: Array of body transforms.
        shape_body: Maps shape index to body index.
        shape_transform: Array of local shape transforms.
        geom_type: Array of geometry types for each geometry.
        geom_size: Array of sizes for each geometry.
        shape_source_ptr: Per-shape Warp mesh IDs for ``MESH``, ``CONVEX_MESH``, and ``HFIELD`` geometries.
        ray_origin: The origin of the ray.
        ray_direction: The direction of the ray.
        lock: Lock array used for synchronization. Expected to be initialized to 0.
        min_dist: A single-element array to store the minimum intersection distance. Expected to be initialized to a large value like 1e10.
        min_index: A single-element array to store the index of the closest geometry. Expected to be initialized to -1.
        min_body_index: A single-element array to store the body index of the closest geometry. Expected to be initialized to -1.
        shape_world: Optional array mapping shape index to world index. Can be empty to disable world offsets.
        world_offsets: Optional array of world offsets. Can be empty to disable world offsets.
        visible_worlds_mask: Optional mask array (1=visible, 0=hidden per world). Can be empty to disable filtering.
        shape_variant_row: Optional mask of body variant rows. Can be empty for models without variants.
        shape_variant_shape: Variant shape each variant row holds, ``-1`` for an empty row, which is
            skipped. Can be empty for models without variants.
    """
    shape_idx = wp.tid()

    if shape_variant_row.shape[0] > 0 and shape_variant_row[shape_idx] and shape_variant_shape[shape_idx] < 0:
        return

    # Skip shapes from non-visible worlds
    if visible_worlds_mask and shape_world.shape[0] > 0:
        world_idx = shape_world[shape_idx]
        if world_idx >= 0:
            if visible_worlds_mask[world_idx] == 0:
                return

    # compute shape transform
    b = shape_body[shape_idx]

    X_wb = wp.transform_identity()
    if b >= 0:
        X_wb = body_q[b]

    X_bs = shape_transform[shape_idx]

    geom_to_world = wp.mul(X_wb, X_bs)

    # Apply world offset if available (for multi-world picking)
    if shape_world.shape[0] > 0 and world_offsets.shape[0] > 0:
        world_idx = shape_world[shape_idx]
        if world_idx >= 0 and world_idx < world_offsets.shape[0]:
            offset = world_offsets[world_idx]
            geom_to_world = wp.transform(geom_to_world.p + offset, geom_to_world.q)

    geomtype = geom_type[shape_idx]

    if geomtype == GeoType.MESH or geomtype == GeoType.CONVEX_MESH or geomtype == GeoType.HFIELD:
        ray_origin_local, ray_direction_local = map_ray_to_local(
            geom_to_world, ray_origin, ray_direction, geom_size[shape_idx]
        )
        t, _normal, _u, _v, _face = ray_intersect_mesh(
            ray_origin_local,
            ray_direction_local,
            geom_size[shape_idx],
            shape_source_ptr[shape_idx],
            False,
            _DEFAULT_MESH_MAX_T,
        )
    else:
        t, _normal = ray_intersect_shape(
            geom_to_world,
            geom_size[shape_idx],
            geomtype,
            ray_origin,
            ray_direction,
            False,
        )

    if t >= 0.0 and t < min_dist[0]:
        _spinlock_acquire(lock)
        # Still use an atomic inside the spinlock to get a volatile read
        old_min = wp.atomic_min(min_dist, 0, t)
        if t <= old_min:
            min_index[0] = shape_idx
            min_body_index[0] = b
        _spinlock_release(lock)


def intersect_ray(
    model: Model,
    *,
    ray_origins: wp.array[wp.vec3],
    ray_directions: wp.array[wp.vec3],
    ray_worlds: wp.array[wp.int32],
    ray_count: wp.array[wp.int32] | None = None,
    enable_global_world: bool = True,
    out_dist: wp.array[float] | None = None,
    out_shape_id: wp.array[wp.int32] | None = None,
    out_normal: wp.array[wp.vec3] | None = None,
    fast_math: bool = True,
    backend: Literal["warp", "optix"] = "warp",
):
    """Intersect rays with model shapes.

    :meth:`~newton.ModelBuilder.finalize` builds the model shape BVH for the
    initial model state. If the queried state changes shape transforms, refit
    the BVH with :meth:`~newton.Model.bvh_refit_shapes` before raycasting
    again. Manually populated models must build the BVH with
    :meth:`~newton.Model.bvh_build_shapes` before first use. With
    ``backend="optix"``, build and refit :attr:`~newton.Model.optix_shapes` with
    ``bvh_build_shapes(state, backend="optix")`` and ``bvh_refit_shapes(state, backend="optix")``
    instead.

    Each ray is cast against the shapes of its own world (given by
    ``ray_worlds``) and against the shapes of the global world (index ``-1``),
    which are accessible from every world. A ray whose world is ``-1`` is cast
    against the global world only.

    ``out_dist``, ``out_shape_id`` and ``out_normal`` are optional outputs.
    Pass ``None`` to skip writing a channel.

    Args:
        model: Model containing the shapes to query.
        ray_origins: Ray origins in world space [m], shape [num_rays, 3].
        ray_directions: Ray directions in world space, shape [num_rays, 3].
            Values must be normalized and nonzero.
        ray_worlds: Per-ray world index, shape [num_rays]. Use ``-1`` for the
            global world.
        ray_count: Optional single-element device array containing the number of leading rays to cast. Its value
            must be between zero and ``num_rays`` inclusive and must not exceed the capacity of any supplied ray
            or output array. Rays outside the active prefix are not read, and their outputs are left unchanged.
            The array must be on the model device and is read on every launch or graph replay. Omit it to cast
            all ``num_rays = ray_origins.shape[0]`` rays.
        enable_global_world: Whether to enable global world raycasting.
        out_dist: Optional output hit distances [m], shape [num_rays]. ``-1`` on miss.
        out_shape_id: Optional output hit shape indices, shape [num_rays]. ``-1`` on miss.
        out_normal: Optional output hit normals, shape [num_rays, 3].
        fast_math: Whether to compile the intersection kernel with fast math enabled.
        backend: ``"warp"`` traverses :attr:`~newton.Model.bvh_shapes`; ``"optix"``
            (experimental) traverses :attr:`~newton.Model.optix_shapes` and cannot be recorded
            in CUDA graphs. OptiX does not trace shapes that have left the region set when
            the OptiX shapes were built (see :meth:`~newton.Model.bvh_build_shapes`).

    Raises:
        ValueError: If ``backend`` is unknown or ``ray_count`` is supplied with the OptiX backend.
        RuntimeError: If ``backend="optix"`` and the ``newton[optix]`` extra is missing,
            :attr:`~newton.Model.optix_shapes` has not been built, or a CUDA graph is being captured.
    """

    if backend not in ("warp", "optix"):
        raise ValueError(f"backend must be 'warp' or 'optix', got {backend!r}")
    if backend == "optix":
        if ray_count is not None:
            raise ValueError("The OptiX backend does not support ray_count")
        try:
            from .optix import intersect_rays  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError("OptiX raycasting requires the newton[optix] extra") from exc

        intersect_rays(
            model,
            ray_origins,
            ray_directions,
            ray_worlds,
            enable_global_world=enable_global_world,
            out_dist=out_dist,
            out_shape_id=out_shape_id,
            out_normal=out_normal,
            fast_math=fast_math,
        )
        return

    if model.bvh_shape_enabled is not None and model.bvh_shape_count_enabled == 0:
        # The shape BVH was built but no shape was selected, so every active ray misses.
        if ray_count is None:
            if out_dist is not None:
                out_dist.fill_(-1.0)
            if out_shape_id is not None:
                out_shape_id.fill_(-1)
            if out_normal is not None:
                out_normal.zero_()
        elif out_dist is not None or out_shape_id is not None or out_normal is not None:
            write_dist = out_dist is not None
            write_shape_id = out_shape_id is not None
            write_normal = out_normal is not None

            @wp.kernel(enable_backward=False, module="unique")
            def _empty_intersect_ray_kernel(
                ray_count: wp.array[wp.int32],
                out_dist: wp.array[float],
                out_shape_id: wp.array[wp.int32],
                out_normal: wp.array[wp.vec3],
            ):
                rayid = wp.tid()
                if rayid >= ray_count[0]:
                    return
                if wp.static(write_dist):
                    out_dist[rayid] = -1.0
                if wp.static(write_shape_id):
                    out_shape_id[rayid] = -1
                if wp.static(write_normal):
                    out_normal[rayid] = wp.vec3(0.0)

            wp.launch(
                kernel=_empty_intersect_ray_kernel,
                dim=ray_origins.shape[0],
                inputs=[ray_count],
                outputs=[out_dist, out_shape_id, out_normal],
                device=model.device,
            )
        return

    if model.bvh_shapes is None:
        raise RuntimeError(
            "BVH raycasting requires a shape BVH built for the queried state. "
            "ModelBuilder.finalize() builds one for the initial state; call "
            "model.bvh_build_shapes(state) for manually populated models and "
            "model.bvh_refit_shapes(state) after state changes."
        )

    write_dist = out_dist is not None
    write_shape_id = out_shape_id is not None
    write_normal = out_normal is not None
    has_ray_count = ray_count is not None

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": fast_math})
    def _intersect_ray_kernel(
        bvh_id: wp.handle,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_shape_enabled: wp.array[wp.uint32],
        shape_transform_world: wp.array[wp.transform],
        shape_type: wp.array[int],
        shape_scale: wp.array[wp.vec3],
        shape_source_ptr: wp.array[wp.handle],
        ray_origin: wp.array[wp.vec3],
        ray_direction: wp.array[wp.vec3],
        ray_world: wp.array[wp.int32],
        ray_count: wp.array[wp.int32],
        out_dist: wp.array[float],
        out_shape_id: wp.array[wp.int32],
        out_normal: wp.array[wp.vec3],
    ):
        rayid = wp.tid()
        if wp.static(has_ray_count):
            if rayid >= ray_count[0]:
                return

        origin = ray_origin[rayid]
        direction = ray_direction[rayid]

        min_dist = float(MAXVAL)
        min_shape_id = wp.int32(-1)
        min_normal = wp.vec3(0.0)

        # Pass 0 queries the ray's own world; pass 1 the global world shared by all.
        for i in range(wp.static(2 if enable_global_world else 1)):
            groupid = ray_world[rayid] if i == 0 else bvh_shapes_group_roots.shape[0] - 1

            bvh_root = bvh_shapes_group_roots[groupid]
            if bvh_root < 0:
                continue

            query = wp.bvh_query_ray(bvh_id, origin, direction, bvh_root)
            bvh_shape_id = wp.int32(0)

            while wp.bvh_query_next(query, bvh_shape_id, min_dist):
                if bvh_shape_enabled[bvh_shape_id] != BVH_SHAPE_INACTIVE:
                    shape_id = wp.int32(bvh_shape_enabled[bvh_shape_id])
                    geom_type = shape_type[shape_id]

                    if geom_type == GeoType.MESH or geom_type == GeoType.CONVEX_MESH or geom_type == GeoType.HFIELD:
                        geom_to_world = shape_transform_world[shape_id]
                        ray_origin_local, ray_direction_local = map_ray_to_local(
                            geom_to_world, origin, direction, shape_scale[shape_id]
                        )
                        hit_dist, hit_normal_local, _u, _v, _face = ray_intersect_mesh(
                            ray_origin_local,
                            ray_direction_local,
                            shape_scale[shape_id],
                            shape_source_ptr[shape_id],
                            False,
                            min_dist,
                        )
                        hit_normal = wp.vec3(0.0)
                        if hit_dist >= 0.0:
                            hit_normal = wp.normalize(wp.transform_vector(geom_to_world, hit_normal_local))
                    else:
                        hit_dist, hit_normal = ray_intersect_shape(
                            shape_transform_world[shape_id],
                            shape_scale[shape_id],
                            geom_type,
                            origin,
                            direction,
                            False,
                        )
                    if hit_dist >= 0.0 and hit_dist < min_dist:
                        min_dist = hit_dist
                        min_shape_id = shape_id
                        min_normal = hit_normal

        if wp.static(write_dist):
            out_dist[rayid] = wp.where(min_shape_id < 0, -1.0, min_dist)
        if wp.static(write_shape_id):
            out_shape_id[rayid] = min_shape_id
        if wp.static(write_normal):
            out_normal[rayid] = min_normal

    wp.launch(
        kernel=_intersect_ray_kernel,
        # One warp per block reduces shared BVH stack storage per block
        # without reducing the traversal depth per ray.
        block_dim=32 if model.device.is_cuda else None,
        dim=ray_origins.shape[0],
        inputs=[
            model.bvh_shapes.id,
            model.bvh_shapes_group_roots,
            model._bvh_shape_active_leaves,
            model.bvh_shape_world_transforms,
            model.shape_type,
            model.shape_scale,
            model.shape_source_ptr,
            ray_origins,
            ray_directions,
            ray_worlds,
            ray_count,
        ],
        outputs=[
            out_dist,
            out_shape_id,
            out_normal,
        ],
        device=model.device,
    )
