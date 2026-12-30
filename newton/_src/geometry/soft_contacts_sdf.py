# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""SDF local-optimization primitives for full-surface rigid-soft contact.

Implements the Macklin et al. (2020) "Local Optimization for Robust Signed Distance Field
Collision" face (barycentric simplex) and edge (1-D golden-section) optimizers over a rigid
shape's signed-distance field, plus the shape-agnostic ``eval_shape_sdf`` dispatch.

This lives in its own module (not ``kernels.py``) because it needs the volume-SDF sampler from
``sdf_texture``, and ``sdf_texture -> sdf_utils -> kernels`` would make a ``kernels`` import cyclic.
Nothing imports this module except the collision launcher, so it is cycle-free.
"""

from __future__ import annotations

import warp as wp

from .flags import ParticleFlags, ShapeFlags
from .kernels import (
    counter_increment,
    sdf_box,
    sdf_box_grad,
    sdf_capsule,
    sdf_capsule_grad,
    sdf_cone,
    sdf_cone_grad,
    sdf_cylinder,
    sdf_cylinder_grad,
    sdf_ellipsoid,
    sdf_ellipsoid_grad,
    sdf_sphere,
    sdf_sphere_grad,
    triangle_closest_point,
)
from .sdf_texture import TextureSDFData, texture_sample_sdf, texture_sample_sdf_grad
from .types import Axis, GeoType
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Fixed iteration counts -> data-independent loops -> CUDA-graph-capturable. Tuned against a
# brute-force grid reference
# (newton/tests/test_collision_pipeline.py, TestFullSurfaceSoftContact): edge golden-section is
# accurate (~1e-4); the face
# Frank-Wolfe tail is ~O(1/iters) (~6.5e-3 at 12 iters on the test triangle), sufficient for contact within margin.
SDF_EDGE_ITERS = 12
SDF_FACE_ITERS = 12
SDF_LS_ITERS = 12

# Keep smaller workloads fused, where rematerializing compacted features costs more than it saves.
_SDF_COMPACTION_MIN_PAIRS = 2 * 1024 * 1024
_SDF_FACE_CLASSIFY_BLOCK_DIM = 128
_SDF_SPECIALIZATION_MIN_PAIRS_PER_GEO = 1024 * 1024
_SDF_EDGE_MIXED_SPECIALIZATION_MIN_PAIRS_PER_GEO = 5 * 1024 * 1024
# Bound the compact optimization grid while keeping enough blocks to fill large GPUs.
_SDF_FALLBACK_GRID_SIZE = 262144
# Compact-kernel geometry filters: a nonnegative value keeps one analytic GeoType, ``_SDF_ANY_GEO``
# keeps every queued pair, and ``_SDF_VOLUME_GEO`` keeps only shapes that sample a volume SDF.
_SDF_ANY_GEO = -1
_SDF_VOLUME_GEO = -2


@wp.func
def _is_analytic(geo: wp.int32):
    """True for primitives that evaluate phi/grad in closed form (no volume SDF needed)."""
    return (
        geo == GeoType.SPHERE
        or geo == GeoType.BOX
        or geo == GeoType.CAPSULE
        or geo == GeoType.CYLINDER
        or geo == GeoType.CONE
        or geo == GeoType.ELLIPSOID
        or geo == GeoType.PLANE
    )


@wp.func
def _feature_sphere_center(geo: wp.int32, scale: wp.vec3, z_min: float, z_max: float):
    """Return whether the SDF is spherical over the entire feature and its local sphere center."""
    # Beyond either end of the capsule axis, every point projects onto the same endpoint.
    # A feature that crosses the cap boundary still needs the general capsule query.
    if geo == GeoType.CAPSULE:
        if z_min >= scale[1]:
            return True, wp.vec3(0.0, 0.0, scale[1])
        if z_max <= -scale[1]:
            return True, wp.vec3(0.0, 0.0, -scale[1])
    return geo == GeoType.SPHERE, wp.vec3(0.0)


@wp.func
def _eval_feature_sphere(x: wp.vec3, center: wp.vec3, radius: float):
    offset = x - center
    normal = sdf_sphere_grad(offset, radius)
    # The sphere's +Z fallback at the center points into the shaft on the lower cap.
    if center[2] < 0.0:
        normal[2] = -wp.abs(normal[2])
    return sdf_sphere(offset, radius), normal


@wp.func
def _eval_plane_sdf(scale: wp.vec3, point: wp.vec3, depth: float):
    """Return sheet distance and normal; finite footprints are signed only down to ``depth``.

    Like the per-particle ``sdf_plane``, a finite plane is a sheet rather than a half-space: points
    within ``depth`` below its footprint penetrate along +Z, while deeper points (e.g. cloth under a
    shelf) only see their unsigned distance to the sheet. ``depth = 0`` gives a two-sided sheet.
    """
    half_width = 0.5 * scale[0]
    half_length = 0.5 * scale[1]
    if half_width <= 0.0 or half_length <= 0.0:
        distance = point[2]
        return distance, distance, wp.vec3(0.0, 0.0, 1.0)

    if wp.abs(point[0]) <= half_width and wp.abs(point[1]) <= half_length and point[2] >= -depth:
        distance = point[2]
        return distance, distance, wp.vec3(0.0, 0.0, 1.0)

    # Outside the penetration slab, use the Euclidean distance to the open sheet, including the
    # correct edge/corner gradient.
    closest = wp.vec3(
        wp.clamp(point[0], -half_width, half_width),
        wp.clamp(point[1], -half_length, half_length),
        0.0,
    )
    delta = point - closest
    distance = wp.length(delta)
    grad = wp.vec3(0.0, 0.0, 1.0)
    if distance > 0.0:
        grad = delta / distance
    return distance, distance, grad


@wp.func
def _plane_slab_slack(geo: wp.int32, scale: wp.vec3, depth: float) -> float:
    """Extra cull slack for finite planes, whose signed slab undercuts the sheet distance."""
    if geo == GeoType.PLANE and scale[0] > 0.0 and scale[1] > 0.0:
        return 2.0 * depth
    return 0.0


@wp.func
def _plane_corner(scale: wp.vec3, corner: int) -> wp.vec3:
    x = 0.5 * scale[0]
    y = 0.5 * scale[1]
    if corner == 0 or corner == 3:
        x = -x
    if corner < 2:
        y = -y
    return wp.vec3(x, y, 0.0)


@wp.func
def _closest_edge_plane(scale: wp.vec3, p: wp.vec3, q: wp.vec3, depth: float):
    """Minimize the signed sheet distance using slab clipping and exact boundary features."""
    u = float(0.0)
    phi, _phi, grad = _eval_plane_sdf(scale, p, depth)
    phi_q, _phi_q, grad_q = _eval_plane_sdf(scale, q, depth)
    if phi_q < phi:
        u, phi, grad = 1.0, phi_q, grad_q
    if scale[0] > 0.0 and scale[1] > 0.0:
        edge = q - p
        lo = float(0.0)
        hi = float(1.0)
        # Inside the penetration slab the signed distance is linear in Z; its minimum is at a
        # clipped end. The slab bottom keeps features far below the sheet from penetrating.
        for axis in range(2):
            half = 0.5 * scale[axis]
            if edge[axis] != 0.0:
                t0 = (-half - p[axis]) / edge[axis]
                t1 = (half - p[axis]) / edge[axis]
                lo = wp.max(lo, wp.min(t0, t1))
                hi = wp.min(hi, wp.max(t0, t1))
            elif wp.abs(p[axis]) > half:
                hi = -1.0
        if edge[2] > 0.0:
            lo = wp.max(lo, (-depth - p[2]) / edge[2])
        elif edge[2] < 0.0:
            hi = wp.min(hi, (-depth - p[2]) / edge[2])
        elif p[2] < -depth:
            hi = -1.0
        if lo <= hi:
            t = lo
            if edge[2] < 0.0:
                t = hi
            z = p[2] + t * edge[2]
            if z < phi:
                u, phi, grad = t, z, wp.vec3(0.0, 0.0, 1.0)
        for corner in range(4):
            a = _plane_corner(scale, corner)
            b = _plane_corner(scale, (corner + 1) % 4)
            st = wp.closest_point_edge_edge(p, q, a, b, 0.0)
            delta = p + st[0] * edge - (a + st[1] * (b - a))
            distance = wp.length(delta)
            if distance < phi:
                u, phi = st[0], distance
                grad = wp.vec3(0.0, 0.0, 1.0)
                if distance > 0.0:
                    grad = delta / distance
    return u, (1.0 - u) * p + u * q, phi, grad


@wp.func
def _closest_face_plane(scale: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, depth: float):
    """Minimize over triangle edges, quad vertices, and vertices of the clipped footprint."""
    u, x, phi, grad = _closest_edge_plane(scale, a, b, depth)
    bary = wp.vec3(1.0 - u, u, 0.0)
    for edge in range(2):
        p, q = b, c
        if edge == 1:
            p, q = c, a
        t, point, distance, normal = _closest_edge_plane(scale, p, q, depth)
        if distance < phi:
            x, phi, grad = point, distance, normal
            bary = wp.vec3(0.0, 1.0 - t, t)
            if edge == 1:
                bary = wp.vec3(t, 0.0, 1.0 - t)
    if scale[0] > 0.0 and scale[1] > 0.0:
        ab, ac = b - a, c - a
        determinant = ab[0] * ac[1] - ab[1] * ac[0]
        for corner in range(4):
            y = _plane_corner(scale, corner)
            point, weights, _feature = triangle_closest_point(a, b, c, y)
            delta = point - y
            distance = wp.length(delta)
            if distance < phi:
                x, bary, phi = point, weights, distance
                grad = wp.vec3(0.0, 0.0, 1.0)
                if distance > 0.0:
                    grad = delta / distance
            # Remaining clipped-polygon vertices lie above/below a quad corner. Intersect its
            # vertical line with the soft face; perpendicular closest points alone miss penetration.
            if determinant != 0.0:
                offset = y - a
                v = (offset[0] * ac[1] - offset[1] * ac[0]) / determinant
                w = (ab[0] * offset[1] - ab[1] * offset[0]) / determinant
                if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
                    weights = wp.vec3(1.0 - v - w, v, w)
                    point = weights[0] * a + weights[1] * b + weights[2] * c
                    if point[2] < phi and point[2] >= -depth:
                        x, bary, phi, grad = point, weights, point[2], wp.vec3(0.0, 0.0, 1.0)
    return bary, x, phi, grad


@wp.func
def _scaled_sdf_lower_bound(dist: float, scale: wp.vec3):
    """Lower bound on a query-time-scaled SDF value [m].

    The shape-local distance is ``dist`` times a factor in ``[min|scale|, max|scale|]``, so the
    smallest factor bounds a positive distance from below and the largest bounds a negative one.
    """
    if dist < 0.0:
        return dist * wp.max(wp.abs(scale))
    return dist * wp.min(wp.abs(scale))


@wp.func
def _eval_shape_sdf_lower(
    geo: wp.int32,
    scale: wp.vec3,
    x_local: wp.vec3,
    shape_sdf_index: wp.int32,
    texture_sdf_table: wp.array[TextureSDFData],
):
    """Return only the conservative SDF value needed by culls and line searches."""
    if geo == GeoType.SPHERE:
        return sdf_sphere(x_local, scale[0])
    if geo == GeoType.BOX:
        return sdf_box(x_local, scale[0], scale[1], scale[2])
    if geo == GeoType.CAPSULE:
        return sdf_capsule(x_local, scale[0], scale[1], int(Axis.Z))
    if geo == GeoType.CYLINDER:
        return sdf_cylinder(x_local, scale[0], scale[1], int(Axis.Z), -1.0, scale[2])
    if geo == GeoType.CONE:
        return sdf_cone(x_local, scale[0], scale[1], int(Axis.Z))
    if geo == GeoType.ELLIPSOID:
        return sdf_ellipsoid(x_local, scale)
    if geo == GeoType.PLANE:
        phi_lower, _phi, _grad = _eval_plane_sdf(scale, x_local, 0.0)
        return phi_lower

    tex = texture_sdf_table[shape_sdf_index]
    if tex.scale_baked:
        return texture_sample_sdf(tex, x_local)
    dist = texture_sample_sdf(tex, wp.cw_div(x_local, scale))
    return _scaled_sdf_lower_bound(dist, scale)


@wp.func
def eval_shape_sdf(
    geo: wp.int32,
    scale: wp.vec3,
    x_local: wp.vec3,
    shape_sdf_index: wp.int32,
    texture_sdf_table: wp.array[TextureSDFData],
):
    """Return ``(phi_lower, phi, grad)`` for the rigid shape at shape-local ``x_local``.

    ``phi`` is the accurate shape-local signed distance -- used for the contact accept and the
    ``x - phi * grad`` surface projection. ``phi_lower`` is a conservative *lower bound* on it, used
    only for the candidate cull and the optimizer's internal search, so an under-estimate can never
    drop a real contact (the reject happens in the narrow phase on ``phi``). The two coincide for
    analytic primitives (closed form, exact) and for a uniform scale; they differ only for a
    nonuniformly scaled volume SDF, where the local distance stretches along the surface normal
    (``phi``) while the extreme scale magnitudes give a cheap lower bound (``phi_lower``). Query-time
    scaling keeps the nearest feature of the unscaled shape, so deep inside a nonuniformly scaled
    shape it can report a farther exit than the scaled geometry's nearest surface. ``grad`` is
    the unit outward gradient. Analytic primitives evaluate closed-form (Z-up, matching
    ``create_soft_contacts``); shapes with a provisioned volume SDF (``shape_sdf_index >= 0``) sample
    the texture SDF with query-time scaling.
    """
    if geo == GeoType.SPHERE:
        p = sdf_sphere(x_local, scale[0])
        return p, p, sdf_sphere_grad(x_local, scale[0])
    if geo == GeoType.BOX:
        p = sdf_box(x_local, scale[0], scale[1], scale[2])
        return p, p, sdf_box_grad(x_local, scale[0], scale[1], scale[2])
    if geo == GeoType.CAPSULE:
        p = sdf_capsule(x_local, scale[0], scale[1], int(Axis.Z))
        return p, p, sdf_capsule_grad(x_local, scale[0], scale[1], int(Axis.Z))
    if geo == GeoType.CYLINDER:
        p = sdf_cylinder(x_local, scale[0], scale[1], int(Axis.Z), -1.0, scale[2])
        return p, p, sdf_cylinder_grad(x_local, scale[0], scale[1], int(Axis.Z), -1.0, scale[2])
    if geo == GeoType.CONE:
        p = sdf_cone(x_local, scale[0], scale[1], int(Axis.Z))
        return p, p, sdf_cone_grad(x_local, scale[0], scale[1], int(Axis.Z))
    if geo == GeoType.ELLIPSOID:
        p = sdf_ellipsoid(x_local, scale)
        return p, p, sdf_ellipsoid_grad(x_local, scale)
    if geo == GeoType.PLANE:
        return _eval_plane_sdf(scale, x_local, 0.0)

    # Volume SDF (mesh / convex / other). Honor the descriptor's scale_baked flag: if the shape
    # scale was baked into the grid (e.g. hydroelastic primitives), query directly in shape-local
    # (= scaled) space; otherwise apply query-time scaling (mirrors mesh_sdf_collision_kernel +
    # scale_sdf_result_to_world).
    tex = texture_sdf_table[shape_sdf_index]
    if tex.scale_baked:
        d, g = texture_sample_sdf_grad(tex, x_local)
        return d, d, wp.normalize(g)
    inv_scale = wp.vec3(1.0 / scale[0], 1.0 / scale[1], 1.0 / scale[2])
    dist, grad = texture_sample_sdf_grad(tex, wp.cw_div(x_local, scale))
    # texture_sample_sdf_grad's gradient is not unit-normalized, so normalize it before using it as a
    # surface normal (otherwise the stretch below is scaled by |grad|, corrupting the distance).
    grad_norm = wp.length(grad)
    if grad_norm > 0.0:
        grad = grad / grad_norm
    # Convert the normalized-frame distance to the shape-local frame. A plane with unit normal n at
    # normalized distance d maps to the plane with normal S^-1 n at distance d / |S^-1 n|, so that
    # factor is exact for any planar face and first-order near the surface where contacts live.
    # It always lies in [min|scale|, max|scale|], which gives the conservative lower bound for
    # the cull/search. wp.length() / wp.abs() keep a mirrored (negative) scale sign-correct; the
    # mirror itself is applied by the cw_div query and by inv_scale.
    min_scale = wp.min(wp.abs(scale))
    scaled_grad = wp.cw_mul(grad, inv_scale)
    grad_len = wp.length(scaled_grad)
    # Flat/quantized SDF cells have no normal, but their separation must not collapse to zero:
    # that would emit phantom contacts whose zero normals still generate solver friction.
    stretch = min_scale
    if grad_len > 0.0:
        stretch = 1.0 / grad_len
        scaled_grad = scaled_grad / grad_len
    else:
        scaled_grad = grad
    return _scaled_sdf_lower_bound(dist, scale), dist * stretch, scaled_grad


@wp.func
def optimize_edge_sdf(
    geo: wp.int32,
    scale: wp.vec3,
    p: wp.vec3,
    q: wp.vec3,
    shape_sdf_index: wp.int32,
    texture_sdf_table: wp.array[TextureSDFData],
    n_iter: wp.int32,
):
    """Search for a minimum of phi((1-u) p + u q) by golden-section search (Macklin sec. 4).

    Fixed ``n_iter`` iterations -> graph-capturable. Returns ``(u, x_local, phi, grad)`` at the
    minimizing point. Also used as the line search inside :func:`optimize_face_sdf`.
    Finite planes use direct feature queries in the contact kernels instead of this search.
    """
    inv_phi = float(0.6180339887498949)  # 1 / golden ratio
    lo = float(0.0)
    hi = float(1.0)
    best_u = float(0.0)
    best_phi = float(0.0)
    if not _is_analytic(geo):
        # Mesh distances can have several local minima. Bracket the best coarse
        # sample before refining, keeping both endpoints in the comparison.
        best_phi = _eval_shape_sdf_lower(geo, scale, p, shape_sdf_index, texture_sdf_table)
        intervals = int(8)
        step = 1.0 / float(intervals)
        for i in range(1, intervals + 1):
            t = float(i) * step
            value = _eval_shape_sdf_lower(geo, scale, (1.0 - t) * p + t * q, shape_sdf_index, texture_sdf_table)
            if value < best_phi:
                best_u = t
                best_phi = value
        lo = wp.max(0.0, best_u - step)
        hi = wp.min(1.0, best_u + step)
        # The bracket is at most 1/4 as wide, saving three golden-section steps.
        n_iter = wp.max(0, n_iter - 3)
    c = hi - (hi - lo) * inv_phi
    d = lo + (hi - lo) * inv_phi
    fc = _eval_shape_sdf_lower(geo, scale, (1.0 - c) * p + c * q, shape_sdf_index, texture_sdf_table)
    fd = _eval_shape_sdf_lower(geo, scale, (1.0 - d) * p + d * q, shape_sdf_index, texture_sdf_table)
    for _i in range(n_iter):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - (hi - lo) * inv_phi
            fc = _eval_shape_sdf_lower(geo, scale, (1.0 - c) * p + c * q, shape_sdf_index, texture_sdf_table)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + (hi - lo) * inv_phi
            fd = _eval_shape_sdf_lower(geo, scale, (1.0 - d) * p + d * q, shape_sdf_index, texture_sdf_table)
    u = 0.5 * (lo + hi)
    x = (1.0 - u) * p + u * q
    _phi_l, phi, grad = eval_shape_sdf(geo, scale, x, shape_sdf_index, texture_sdf_table)
    if not _is_analytic(geo) and best_phi <= _phi_l:
        # Never take an uphill step in the face line search.
        u = best_u
        x = (1.0 - u) * p + u * q
        _phi_l, phi, grad = eval_shape_sdf(geo, scale, x, shape_sdf_index, texture_sdf_table)
    return u, x, phi, grad


@wp.func
def optimize_face_sdf(
    geo: wp.int32,
    scale: wp.vec3,
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    shape_sdf_index: wp.int32,
    texture_sdf_table: wp.array[TextureSDFData],
    n_iter: wp.int32,
    ls_iter: wp.int32,
):
    """Search for a minimum of phi over the soft triangle using Frank-Wolfe (Macklin sec. 3).

    Each step picks the simplex vertex minimizing the linearized objective ``grad . corner`` (eq. 4)
    and line-searches phi toward it with :func:`optimize_edge_sdf`. Bounded ``n_iter`` / ``ls_iter``
    iterations -> graph-capturable. Returns ``(bary, x_local, phi, grad)``.
    """
    # Start at the centroid (interior). A corner start can strand Frank-Wolfe on a simplex edge
    # for non-smooth fields (e.g. a box-corner ridge), because the analytic gradient is single-axis
    # and never selects the third vertex. From the centroid, FW can move toward any vertex.
    bary = wp.vec3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    x = bary[0] * a + bary[1] * b + bary[2] * c
    _phi_l, phi, grad = eval_shape_sdf(geo, scale, x, shape_sdf_index, texture_sdf_table)

    # Reusing the line-search endpoint saves one SDF evaluation per outer iteration for analytic
    # shapes. Keep the volume-SDF path's shorter-lived texture state; carrying it across iterations
    # reduced occupancy in representative mesh workloads.
    reuse_line_result = _is_analytic(geo)
    for _i in range(n_iter):
        if not reuse_line_result and _i > 0:
            x = bary[0] * a + bary[1] * b + bary[2] * c
            _phi_l, phi, grad = eval_shape_sdf(geo, scale, x, shape_sdf_index, texture_sdf_table)

        # Frank-Wolfe vertex: argmin_k grad . corner_k (Macklin eq. 4).
        da = wp.dot(grad, a)
        db = wp.dot(grad, b)
        dc = wp.dot(grad, c)
        s = wp.vec3(1.0, 0.0, 0.0)
        if db <= da and db <= dc:
            s = wp.vec3(0.0, 1.0, 0.0)
        elif dc <= da and dc <= db:
            s = wp.vec3(0.0, 0.0, 1.0)
        target = s[0] * a + s[1] * b + s[2] * c
        # Box and capsule have exact convex SDFs and gradients. Their
        # Frank-Wolfe gap bounds the remaining distance improvement, so skip
        # repeated line searches once it falls below one micron.
        if (geo == GeoType.BOX or geo == GeoType.CAPSULE) and wp.dot(grad, x - target) <= 1.0e-6:
            break
        gamma, line_x, line_phi, line_grad = optimize_edge_sdf(
            geo, scale, x, target, shape_sdf_index, texture_sdf_table, ls_iter
        )
        if not reuse_line_result and gamma == 0.0:
            break
        bary = (1.0 - gamma) * bary + gamma * s
        if reuse_line_result:
            x = line_x
            phi = line_phi
            grad = line_grad

    if not reuse_line_result:
        x = bary[0] * a + bary[1] * b + bary[2] * c
        _phi_l, phi, grad = eval_shape_sdf(geo, scale, x, shape_sdf_index, texture_sdf_table)
    return bary, x, phi, grad


@wp.func
def _shape_frames(
    shape_body: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_index: wp.int32,
):
    """Return (X_bs, X_ws, X_sw): shape-local->body, shape-local->world, world->shape-local."""
    rigid_body = shape_body[shape_index]
    X_wb = wp.transform_identity()
    if rigid_body >= 0:
        X_wb = body_q[rigid_body]
    X_bs = shape_transform[shape_index]
    X_ws = wp.transform_multiply(X_wb, X_bs)
    X_sw = wp.transform_inverse(X_ws)
    return X_bs, X_ws, X_sw


@wp.func
def _soft_feature_aabb_misses_shape(
    geo: wp.int32,
    shape_index: wp.int32,
    shape_gap: wp.array[float],
    shape_aabb_lower: wp.array[wp.vec3],
    shape_aabb_upper: wp.array[wp.vec3],
    feature_lower: wp.vec3,
    feature_upper: wp.vec3,
    margin: float,
    radius: float,
) -> bool:
    """Return whether an expanded soft-feature AABB is disjoint from the rigid-shape AABB.

    Planes bypass the test (their finite stored bounds cannot represent an infinite contact
    surface); an empty AABB array disables the rejection for isolated/reference callers.
    """
    if shape_aabb_lower.shape[0] == 0 or geo == GeoType.PLANE:
        return False

    gap = shape_gap[shape_index]
    expansion = margin + radius + wp.max(0.0, -gap)
    expansion_vec = wp.vec3(expansion, expansion, expansion)
    lower = feature_lower - expansion_vec
    upper = feature_upper + expansion_vec
    rigid_lower = shape_aabb_lower[shape_index]
    rigid_upper = shape_aabb_upper[shape_index]
    return (
        upper[0] < rigid_lower[0]
        or upper[1] < rigid_lower[1]
        or upper[2] < rigid_lower[2]
        or lower[0] > rigid_upper[0]
        or lower[1] > rigid_upper[1]
        or lower[2] > rigid_upper[2]
    )


@wp.func
def _emit_soft_ef_contact(
    tid: wp.int32,
    tid_base: wp.int32,
    soft_contact_max: wp.int32,
    soft_contact_count: wp.array[wp.int32],
    soft_contact_tids: wp.array[wp.int32],
    soft_contact_particle: wp.array[wp.int32],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[wp.int32],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
    corners: wp.vec3i,
    bary: wp.vec3,
    shape_index: wp.int32,
    body_pos: wp.vec3,
    body_vel: wp.vec3,
    normal: wp.vec3,
):
    """Append one edge/face record into the single unified soft-contact stream.

    Edge and face detection fixes the contact geometry for the gap calculation. Keep its
    producers off the tape: replaying this helper would append a second copy of each record.
    The gap still differentiates through the live particle positions.

    ``tid_base`` offsets this pass's thread ids into the shared tids array so the
    three passes (particle / edge / face) never alias the same tids slot: particle uses ``[0, ...)``,
    edge ``[n_particle_pairs, ...)``, face ``[n_particle_pairs + n_edge_pairs, ...)``. The offsets
    are static (pair counts fixed at pipeline init), so this stays CUDA-graph-capturable.

    The counter is incremented even when the record overflows ``soft_contact_max`` (the write is
    guarded); ``counter_increment`` returns -1 in that case."""
    idx = counter_increment(soft_contact_count, 0, soft_contact_tids, tid + tid_base, soft_contact_max)
    if idx >= 0:
        soft_contact_particle[idx] = -1  # edge/face record: no single particle id
        soft_contact_indices[idx] = corners
        soft_contact_barycentric[idx] = bary
        soft_contact_shape[idx] = shape_index
        soft_contact_body_pos[idx] = body_pos
        soft_contact_body_vel[idx] = body_vel
        soft_contact_normal[idx] = normal


def _create_soft_face_contact_kernel(compact_sdf: bool):
    module_name = f"soft_face_contacts_{compact_sdf}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module_name)

    @wp.kernel(module=module_name, enable_backward=False)
    def soft_face_contact_kernel(
        face_pairs: wp.array[wp.vec2i],
        particle_q: wp.array[wp.vec3],
        particle_radius: wp.array[float],
        tri_indices: wp.array2d[wp.int32],
        shape_body: wp.array[wp.int32],
        shape_type: wp.array[wp.int32],
        shape_flags: wp.array[wp.int32],
        shape_transform: wp.array[wp.transform],
        shape_scale: wp.array[wp.vec3],
        body_q: wp.array[wp.transform],
        shape_sdf_index: wp.array[wp.int32],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_margin: wp.array[float],
        shape_gap: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        margin: float,
        tid_base: wp.int32,
        soft_contact_max: wp.int32,
        fallback_tids: wp.array[wp.int32],
        fallback_count: wp.array[wp.int32],
        soft_contact_count: wp.array[wp.int32],
        soft_contact_tids: wp.array[wp.int32],
        soft_contact_particle: wp.array[wp.int32],
        soft_contact_indices: wp.array[wp.vec3i],
        soft_contact_barycentric: wp.array[wp.vec3],
        soft_contact_shape: wp.array[wp.int32],
        soft_contact_body_pos: wp.array[wp.vec3],
        soft_contact_body_vel: wp.array[wp.vec3],
        soft_contact_normal: wp.array[wp.vec3],
    ):
        """Cull face pairs, emit exact sphere and capsule cap contacts, and compact SDF optimization work."""
        tid = wp.tid()
        pair = face_pairs[tid]
        t = pair[0]
        shape_index = pair[1]
        if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
            return
        geo = shape_type[shape_index]
        sdf_idx = shape_sdf_index[shape_index]
        if (not _is_analytic(geo)) and sdf_idx < 0:
            # Mesh without a provisioned SDF: the legacy per-particle path still covers it, and the
            # pipeline already warned once about this at construction.
            return

        a_idx = tri_indices[t, 0]
        b_idx = tri_indices[t, 1]
        c_idx = tri_indices[t, 2]
        radius = wp.max(particle_radius[a_idx], wp.max(particle_radius[b_idx], particle_radius[c_idx]))

        a_w = particle_q[a_idx]
        b_w = particle_q[b_idx]
        c_w = particle_q[c_idx]
        feature_lower = wp.vec3(
            wp.min(a_w[0], wp.min(b_w[0], c_w[0])),
            wp.min(a_w[1], wp.min(b_w[1], c_w[1])),
            wp.min(a_w[2], wp.min(b_w[2], c_w[2])),
        )
        feature_upper = wp.vec3(
            wp.max(a_w[0], wp.max(b_w[0], c_w[0])),
            wp.max(a_w[1], wp.max(b_w[1], c_w[1])),
            wp.max(a_w[2], wp.max(b_w[2], c_w[2])),
        )
        if _soft_feature_aabb_misses_shape(
            geo,
            shape_index,
            shape_gap,
            shape_aabb_lower,
            shape_aabb_upper,
            feature_lower,
            feature_upper,
            margin,
            radius,
        ):
            return

        # _s suffix = shape-local frame (matching the X_*s transforms: b = body, w = world, s = shape).
        X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
        a_s = wp.transform_point(X_sw, a_w)
        b_s = wp.transform_point(X_sw, b_w)
        c_s = wp.transform_point(X_sw, c_w)
        scale = shape_scale[shape_index]
        # Per-shape contact margin (#2994), same threshold term as the legacy particle pass.
        s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
        threshold = margin + s_margin + radius

        centroid_s = (a_s + b_s + c_s) / 3.0
        if wp.static(compact_sdf):
            phi_c = _eval_shape_sdf_lower(geo, scale, centroid_s, sdf_idx, texture_sdf_table)
        else:
            phi_c, _phi_c_a, _grad_c = eval_shape_sdf(geo, scale, centroid_s, sdf_idx, texture_sdf_table)
        # Conservative cull: the SDF is ~1-Lipschitz, so the triangle's minimum is >= phi_c minus the
        # farthest centroid-to-point distance, which is always a vertex. circumradius can be smaller than
        # that for non-equilateral triangles (e.g. 3-4-5: R=2.5 vs 2.85) and would drop valid contacts.
        reach = wp.max(wp.length(a_s - centroid_s), wp.max(wp.length(b_s - centroid_s), wp.length(c_s - centroid_s)))
        # A finite sheet signs only its ``threshold``-deep penetration slab, so its feature distance
        # can undercut the 1-Lipschitz two-sided sheet distance by at most twice that depth.
        if phi_c > threshold + reach + _plane_slab_slack(geo, scale, threshold):
            return

        bary = wp.vec3(0.0)
        x = wp.vec3(0.0)
        phi = float(0.0)
        grad = wp.vec3(0.0)
        spherical, center = _feature_sphere_center(
            geo, scale, wp.min(a_s[2], wp.min(b_s[2], c_s[2])), wp.max(a_s[2], wp.max(b_s[2], c_s[2]))
        )
        if spherical:
            x, bary, _feature = triangle_closest_point(a_s, b_s, c_s, center)
            phi, grad = _eval_feature_sphere(x, center, scale[0])
        elif geo == GeoType.PLANE and (scale[0] <= 0.0 or scale[1] <= 0.0):
            # The infinite-plane SDF is linear, so its minimum over a triangle is a vertex.
            bary = wp.vec3(1.0, 0.0, 0.0)
            x = a_s
            if b_s[2] <= a_s[2] and b_s[2] <= c_s[2]:
                bary = wp.vec3(0.0, 1.0, 0.0)
                x = b_s
            elif c_s[2] <= a_s[2] and c_s[2] <= b_s[2]:
                bary = wp.vec3(0.0, 0.0, 1.0)
                x = c_s
            phi = x[2]
            grad = wp.vec3(0.0, 0.0, 1.0)
        elif geo == GeoType.PLANE:
            bary, x, phi, grad = _closest_face_plane(scale, a_s, b_s, c_s, threshold)
        else:
            if wp.static(compact_sdf):
                fallback_slot = wp.atomic_add(fallback_count, 0, 1)
                fallback_tids[fallback_slot] = tid
                return
            bary, x, phi, grad = optimize_face_sdf(
                geo, scale, a_s, b_s, c_s, sdf_idx, texture_sdf_table, SDF_FACE_ITERS, SDF_LS_ITERS
            )
        if phi < threshold:
            y = x - phi * grad
            _emit_soft_ef_contact(
                tid,
                tid_base,
                soft_contact_max,
                soft_contact_count,
                soft_contact_tids,
                soft_contact_particle,
                soft_contact_indices,
                soft_contact_barycentric,
                soft_contact_shape,
                soft_contact_body_pos,
                soft_contact_body_vel,
                soft_contact_normal,
                wp.vec3i(a_idx, b_idx, c_idx),
                bary,
                shape_index,
                wp.transform_point(X_bs, y),
                wp.vec3(0.0, 0.0, 0.0),
                wp.transform_vector(X_ws, grad),
            )

    return soft_face_contact_kernel


create_soft_face_contacts = _create_soft_face_contact_kernel(False)
classify_soft_face_contacts = _create_soft_face_contact_kernel(True)


def _create_soft_sdf_contact_kernel(geo_filter: int, *, edge: bool = False):
    module_name = f"soft_sdf_contacts_{edge}_{geo_filter}"

    # Only consumes the compaction queue, which requires_grad disables.
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module_name)

    @wp.kernel(module=module_name, enable_backward=False)
    def create_soft_sdf_contacts(
        fallback_tids: wp.array[wp.int32],
        fallback_count: wp.array[wp.int32],
        fallback_grid_size: wp.int32,
        feature_pairs: wp.array[wp.vec2i],
        particle_q: wp.array[wp.vec3],
        particle_radius: wp.array[float],
        feature_indices: wp.array2d[wp.int32],
        shape_body: wp.array[wp.int32],
        shape_type: wp.array[wp.int32],
        shape_transform: wp.array[wp.transform],
        shape_scale: wp.array[wp.vec3],
        body_q: wp.array[wp.transform],
        shape_sdf_index: wp.array[wp.int32],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_margin: wp.array[float],
        margin: float,
        tid_base: wp.int32,
        soft_contact_max: wp.int32,
        soft_contact_count: wp.array[wp.int32],
        soft_contact_tids: wp.array[wp.int32],
        soft_contact_particle: wp.array[wp.int32],
        soft_contact_indices: wp.array[wp.vec3i],
        soft_contact_barycentric: wp.array[wp.vec3],
        soft_contact_shape: wp.array[wp.int32],
        soft_contact_body_pos: wp.array[wp.vec3],
        soft_contact_body_vel: wp.array[wp.vec3],
        soft_contact_normal: wp.array[wp.vec3],
    ):
        """Optimize compacted features, specializing topology and geometry at compile time."""
        offset = wp.tid()
        count = wp.min(fallback_count[0], fallback_tids.shape[0])
        for fallback_slot in range(offset, count, fallback_grid_size):
            source_tid = fallback_tids[fallback_slot]
            pair = feature_pairs[source_tid]
            t = pair[0]
            shape_index = pair[1]

            pair_geo = shape_type[shape_index]
            if wp.static(geo_filter >= 0):
                if pair_geo != wp.static(geo_filter):
                    continue
                geo = wp.static(geo_filter)
            else:
                if wp.static(geo_filter == _SDF_VOLUME_GEO):
                    if _is_analytic(pair_geo):
                        continue
                geo = pair_geo
            if wp.static(edge):
                a_idx = feature_indices[t, 2]
                b_idx = feature_indices[t, 3]
                c_idx = int(-1)
            else:
                a_idx = feature_indices[t, 0]
                b_idx = feature_indices[t, 1]
                c_idx = feature_indices[t, 2]
            radius = wp.max(particle_radius[a_idx], particle_radius[b_idx])
            X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
            a_s = wp.transform_point(X_sw, particle_q[a_idx])
            b_s = wp.transform_point(X_sw, particle_q[b_idx])
            scale = shape_scale[shape_index]
            sdf_idx = shape_sdf_index[shape_index]
            if wp.static(edge):
                u, x, phi, grad = optimize_edge_sdf(geo, scale, a_s, b_s, sdf_idx, texture_sdf_table, SDF_EDGE_ITERS)
                bary = wp.vec3(1.0 - u, u, 0.0)
            else:
                radius = wp.max(radius, particle_radius[c_idx])
                c_s = wp.transform_point(X_sw, particle_q[c_idx])
                bary, x, phi, grad = optimize_face_sdf(
                    geo, scale, a_s, b_s, c_s, sdf_idx, texture_sdf_table, SDF_FACE_ITERS, SDF_LS_ITERS
                )
            s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
            threshold = margin + s_margin + radius
            if phi < threshold:
                y = x - phi * grad
                _emit_soft_ef_contact(
                    source_tid,
                    tid_base,
                    soft_contact_max,
                    soft_contact_count,
                    soft_contact_tids,
                    soft_contact_particle,
                    soft_contact_indices,
                    soft_contact_barycentric,
                    soft_contact_shape,
                    soft_contact_body_pos,
                    soft_contact_body_vel,
                    soft_contact_normal,
                    wp.vec3i(a_idx, b_idx, c_idx),
                    bary,
                    shape_index,
                    wp.transform_point(X_bs, y),
                    wp.vec3(0.0),
                    wp.transform_vector(X_ws, grad),
                )

    return create_soft_sdf_contacts


# The common face-pair stream contains analytic shapes and, with the SDF mesh back-end, meshes
# that sample a volume SDF. This kernel dispatches on the shape type at runtime. Specializing the
# compact fallback per analytic type removes that dispatch from every inner Frank-Wolfe/line-search
# iteration.
create_soft_face_sdf_contacts = _create_soft_sdf_contact_kernel(_SDF_ANY_GEO)
# The geometry-specialized kernels skip volume-SDF pairs, so this kernel processes them when the
# specialized kernels are selected.
create_soft_face_volume_sdf_contacts = _create_soft_sdf_contact_kernel(_SDF_VOLUME_GEO)
_SDF_SPECIALIZED_GEO_TYPES = (
    GeoType.BOX,
    GeoType.CAPSULE,
    GeoType.CYLINDER,
    GeoType.CONE,
    GeoType.ELLIPSOID,
)
_SDF_FACE_KERNEL_BY_GEO = {geo: _create_soft_sdf_contact_kernel(int(geo)) for geo in _SDF_SPECIALIZED_GEO_TYPES}


def _create_soft_edge_contact_kernel(compact_sdf: bool):
    module_name = f"soft_edge_contacts_{compact_sdf}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module_name)

    @wp.kernel(module=module_name, enable_backward=False)
    def soft_edge_contact_kernel(
        edge_pairs: wp.array[wp.vec2i],
        particle_q: wp.array[wp.vec3],
        particle_radius: wp.array[float],
        edge_indices: wp.array2d[wp.int32],
        shape_body: wp.array[wp.int32],
        shape_type: wp.array[wp.int32],
        shape_flags: wp.array[wp.int32],
        shape_transform: wp.array[wp.transform],
        shape_scale: wp.array[wp.vec3],
        body_q: wp.array[wp.transform],
        shape_sdf_index: wp.array[wp.int32],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_margin: wp.array[float],
        shape_gap: wp.array[float],
        shape_aabb_lower: wp.array[wp.vec3],
        shape_aabb_upper: wp.array[wp.vec3],
        sdf_edge_iters: wp.int32,
        margin: float,
        tid_base: wp.int32,
        soft_contact_max: wp.int32,
        fallback_tids: wp.array[wp.int32],
        fallback_count: wp.array[wp.int32],
        soft_contact_count: wp.array[wp.int32],
        soft_contact_tids: wp.array[wp.int32],
        soft_contact_particle: wp.array[wp.int32],
        soft_contact_indices: wp.array[wp.vec3i],
        soft_contact_barycentric: wp.array[wp.vec3],
        soft_contact_shape: wp.array[wp.int32],
        soft_contact_body_pos: wp.array[wp.vec3],
        soft_contact_body_vel: wp.array[wp.vec3],
        soft_contact_normal: wp.array[wp.vec3],
    ):
        """One thread per world-compatible (unique soft edge, shape) pair. Minimizes the rigid SDF along
        the edge and emits a unified ``(v0, v1, -1)`` edge record if within margin. The endpoints come
        straight from ``edge_indices[e, 2:4]`` -- no triangle attribution needed. Unique edges ->
        structural dedup. Pairs are precomputed world-filtered, so no per-thread world check is needed.
        ``tid_base`` is n_particle_pairs (this pass's offset into the shared replay-tids array)."""
        tid = wp.tid()
        pair = edge_pairs[tid]
        e = pair[0]
        shape_index = pair[1]

        if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
            return
        geo = shape_type[shape_index]
        sdf_idx = shape_sdf_index[shape_index]
        if (not _is_analytic(geo)) and sdf_idx < 0:
            return

        # edge_indices rows are [o0, o1, v0, v1]; cols 2,3 are the edge's endpoint particle ids.
        v0 = edge_indices[e, 2]
        v1 = edge_indices[e, 3]
        radius = wp.max(particle_radius[v0], particle_radius[v1])

        p_w = particle_q[v0]
        q_w = particle_q[v1]
        feature_lower = wp.vec3(
            wp.min(p_w[0], q_w[0]),
            wp.min(p_w[1], q_w[1]),
            wp.min(p_w[2], q_w[2]),
        )
        feature_upper = wp.vec3(
            wp.max(p_w[0], q_w[0]),
            wp.max(p_w[1], q_w[1]),
            wp.max(p_w[2], q_w[2]),
        )
        if _soft_feature_aabb_misses_shape(
            geo,
            shape_index,
            shape_gap,
            shape_aabb_lower,
            shape_aabb_upper,
            feature_lower,
            feature_upper,
            margin,
            radius,
        ):
            return

        # _s suffix = shape-local frame (matching the X_*s transforms: b = body, w = world, s = shape).
        X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
        p_s = wp.transform_point(X_sw, p_w)
        q_s = wp.transform_point(X_sw, q_w)
        scale = shape_scale[shape_index]
        # Per-shape contact margin (#2994), same threshold term as the legacy particle pass.
        s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
        threshold = margin + s_margin + radius

        mid_s = 0.5 * (p_s + q_s)
        phi_m = _eval_shape_sdf_lower(geo, scale, mid_s, sdf_idx, texture_sdf_table)
        if phi_m > threshold + 0.5 * wp.length(q_s - p_s) + _plane_slab_slack(geo, scale, threshold):
            return

        spherical, center = _feature_sphere_center(geo, scale, wp.min(p_s[2], q_s[2]), wp.max(p_s[2], q_s[2]))
        if wp.static(compact_sdf) and not spherical and geo != GeoType.PLANE:
            fallback_slot = wp.atomic_add(fallback_count, 0, 1)
            fallback_tids[fallback_slot] = tid
            return

        if spherical:
            edge = q_s - p_s
            edge_len_sq = wp.length_sq(edge)
            u = float(0.0)
            if edge_len_sq > 0.0:
                u = wp.clamp(wp.dot(center - p_s, edge) / edge_len_sq, 0.0, 1.0)
            x = p_s + u * edge
            phi, grad = _eval_feature_sphere(x, center, scale[0])
        elif geo == GeoType.PLANE:
            u, x, phi, grad = _closest_edge_plane(scale, p_s, q_s, threshold)
        else:
            u, x, phi, grad = optimize_edge_sdf(geo, scale, p_s, q_s, sdf_idx, texture_sdf_table, sdf_edge_iters)
        if phi < threshold:
            y = x - phi * grad
            # optimize_edge_sdf parameterizes x = (1 - u) * p_s + u * q_s, so v0 carries weight 1 - u.
            _emit_soft_ef_contact(
                tid,
                tid_base,
                soft_contact_max,
                soft_contact_count,
                soft_contact_tids,
                soft_contact_particle,
                soft_contact_indices,
                soft_contact_barycentric,
                soft_contact_shape,
                soft_contact_body_pos,
                soft_contact_body_vel,
                soft_contact_normal,
                wp.vec3i(v0, v1, -1),
                wp.vec3(1.0 - u, u, 0.0),
                shape_index,
                wp.transform_point(X_bs, y),
                wp.vec3(0.0, 0.0, 0.0),
                wp.transform_vector(X_ws, grad),
            )

    return soft_edge_contact_kernel


create_soft_edge_contacts = _create_soft_edge_contact_kernel(False)
classify_soft_edge_contacts = _create_soft_edge_contact_kernel(True)


create_soft_edge_sdf_contacts = _create_soft_sdf_contact_kernel(_SDF_ANY_GEO, edge=True)
create_soft_edge_volume_sdf_contacts = _create_soft_sdf_contact_kernel(_SDF_VOLUME_GEO, edge=True)
_SDF_EDGE_KERNEL_BY_GEO = {
    geo: _create_soft_sdf_contact_kernel(int(geo), edge=True) for geo in _SDF_SPECIALIZED_GEO_TYPES
}


@wp.kernel
def create_soft_vertex_sdf_contacts(
    vertex_pairs: wp.array[wp.vec2i],
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_type: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    shape_margin: wp.array[float],
    shape_gap: wp.array[float],
    shape_aabb_lower: wp.array[wp.vec3],
    shape_aabb_upper: wp.array[wp.vec3],
    margin: float,
    tid_base: wp.int32,
    soft_contact_max: wp.int32,
    soft_contact_count: wp.array[wp.int32],
    soft_contact_tids: wp.array[wp.int32],
    soft_contact_particle: wp.array[wp.int32],
    soft_contact_indices: wp.array[wp.vec3i],
    soft_contact_barycentric: wp.array[wp.vec3],
    soft_contact_shape: wp.array[wp.int32],
    soft_contact_body_pos: wp.array[wp.vec3],
    soft_contact_body_vel: wp.array[wp.vec3],
    soft_contact_normal: wp.array[wp.vec3],
):
    """One thread per world-compatible (soft vertex, shape) pair of a shape on the SDF path.

    Samples the shape's volume SDF at the vertex and emits a particle record ``(p, -1, -1)`` when
    the signed distance is within the contact band. The distance is defined at any depth inside the
    shape, so a deeply penetrating vertex keeps its own contact. Edge and face records of the same
    shape sample the same SDF.
    """
    tid = wp.tid()
    pair = vertex_pairs[tid]
    particle_index = pair[0]
    shape_index = pair[1]
    if (particle_flags[particle_index] & ParticleFlags.ACTIVE) == 0:
        return
    if (shape_flags[shape_index] & ShapeFlags.COLLIDE_PARTICLES) == 0:
        return
    sdf_idx = shape_sdf_index[shape_index]
    if sdf_idx < 0:
        # The pipeline routes only shapes with a volume SDF here. Retain the guard so an invalid
        # descriptor can never index the table.
        return

    geo = shape_type[shape_index]
    radius = particle_radius[particle_index]
    x_w = particle_q[particle_index]
    if _soft_feature_aabb_misses_shape(
        geo, shape_index, shape_gap, shape_aabb_lower, shape_aabb_upper, x_w, x_w, margin, radius
    ):
        return

    X_bs, X_ws, X_sw = _shape_frames(shape_body, body_q, shape_transform, shape_index)
    x_s = wp.transform_point(X_sw, x_w)
    s_margin = shape_margin[shape_index] if shape_margin.shape[0] > 0 else 0.0
    _phi_lower, phi, grad = eval_shape_sdf(geo, shape_scale[shape_index], x_s, sdf_idx, texture_sdf_table)
    if phi < margin + s_margin + radius:
        # counter_increment must remain directly in the kernel body for Warp's replay substitution.
        idx = counter_increment(soft_contact_count, 0, soft_contact_tids, tid + tid_base, soft_contact_max)
        if idx >= 0:
            soft_contact_particle[idx] = particle_index
            soft_contact_indices[idx] = wp.vec3i(particle_index, -1, -1)
            soft_contact_barycentric[idx] = wp.vec3(1.0, 0.0, 0.0)
            soft_contact_shape[idx] = shape_index
            soft_contact_body_pos[idx] = wp.transform_point(X_bs, x_s - phi * grad)
            soft_contact_body_vel[idx] = wp.vec3(0.0, 0.0, 0.0)
            soft_contact_normal[idx] = wp.transform_vector(X_ws, grad)


def launch_soft_vertex_sdf_contacts(
    *,
    model,
    state,
    contacts,
    margin: float,
    device,
    vertex_pairs: wp.array[wp.vec2i],
    tid_base: int,
    shape_aabb_lower: wp.array[wp.vec3] | None = None,
    shape_aabb_upper: wp.array[wp.vec3] | None = None,
):
    """Launch the soft-vertex pass for shapes on the SDF path.

    ``vertex_pairs`` are precomputed world-compatible (particle, shape) pairs whose shapes carry a
    volume SDF. ``tid_base`` is this pass's static offset into the shared replay-tids array.
    """
    n_pairs = int(vertex_pairs.shape[0])
    if n_pairs == 0:
        return
    if shape_aabb_lower is None:
        shape_aabb_lower = wp.empty(0, dtype=wp.vec3, device=device)
        shape_aabb_upper = wp.empty(0, dtype=wp.vec3, device=device)
    wp.launch(
        create_soft_vertex_sdf_contacts,
        dim=n_pairs,
        inputs=[
            vertex_pairs,
            state.particle_q,
            model.particle_radius,
            model.particle_flags,
            model.shape_body,
            model.shape_type,
            model.shape_flags,
            model.shape_transform,
            model.shape_scale,
            state.body_q,
            model._shape_sdf_index,
            model._texture_sdf_data,
            model.shape_margin,
            model.shape_gap,
            shape_aabb_lower,
            shape_aabb_upper,
            margin,
            tid_base,
            contacts.soft_contact_max,
        ],
        outputs=[
            contacts.soft_contact_count,
            contacts.soft_contact_tids,
            contacts.soft_contact_particle,
            contacts.soft_contact_indices,
            contacts.soft_contact_barycentric,
            contacts.soft_contact_shape,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
        ],
        device=device,
    )


def launch_soft_ef_contacts(
    *,
    model,
    state,
    contacts,
    margin: float,
    device,
    edge_pairs: wp.array[wp.vec2i],
    face_pairs: wp.array[wp.vec2i],
    sdf_fallback_tids,
    sdf_fallback_count,
    n_particle_pairs: int,
    edge_sdf_geo_types=None,
    face_sdf_geo_types=None,
    shape_aabb_lower: wp.array[wp.vec3] | None = None,
    shape_aabb_upper: wp.array[wp.vec3] | None = None,
    has_volume_sdf_shapes: bool = False,
):
    """Launch the soft EDGE and FACE passes (the soft-particle pass is the legacy kernel).

    ``has_volume_sdf_shapes`` states that the pair lists contain shapes that sample a volume SDF
    (meshes on the SDF path). The geometry-specialized compact kernels skip such pairs, so one more
    compact kernel then processes them.

    ``edge_pairs`` / ``face_pairs`` are precomputed world-compatible (soft feature, shape) index
    pairs (``wp.vec2i``), analogous to :func:`_build_soft_particle_rigid_contact_pairs` for the
    particle pass -- one thread per pair, so cross-world features never reach the kernel. Edge
    endpoints come straight from ``model.edge_indices``; no mesh adjacency is needed.

    ``n_particle_pairs`` is the particle pass's launch dim; combined with the edge-pair count it
    forms the static per-pass offsets into the shared replay-tids array, so the three passes never
    alias a tids slot. All passes share one soft counter, so launch order is immaterial (records
    self-describe via -1 padding; nothing reads by range)."""
    # Nothing to do when there are no candidate pairs -- covers the no-soft-mesh, no-shape, and
    # flag-off cases, since the pairs are built from the mesh edges and shapes.
    n_edge_pairs = int(edge_pairs.shape[0])
    n_face_pairs = int(face_pairs.shape[0])
    if n_edge_pairs == 0 and n_face_pairs == 0:
        return

    # The iterative SDF kernels are register-heavy on CUDA; smaller blocks improve occupancy.
    device_is_cuda = wp.get_device(device).is_cuda
    sdf_block_dim = 128 if device_is_cuda else 256

    if shape_aabb_lower is None:
        # Isolated kernel tests can intentionally disable the broad rejection. Production collision
        # always supplies the current narrow-phase AABBs, so graph capture never allocates here.
        shape_aabb_lower = wp.empty(0, dtype=wp.vec3, device=device)
        shape_aabb_upper = wp.empty(0, dtype=wp.vec3, device=device)

    shape_args = [
        model.shape_body,
        model.shape_type,
        model.shape_flags,
        model.shape_transform,
        model.shape_scale,
        state.body_q,
        model._shape_sdf_index,
        model._texture_sdf_data,
        model.shape_margin,
        model.shape_gap,
        shape_aabb_lower,
        shape_aabb_upper,
    ]
    outputs = [
        contacts.soft_contact_count,
        contacts.soft_contact_tids,
        contacts.soft_contact_particle,
        contacts.soft_contact_indices,
        contacts.soft_contact_barycentric,
        contacts.soft_contact_shape,
        contacts.soft_contact_body_pos,
        contacts.soft_contact_body_vel,
        contacts.soft_contact_normal,
    ]

    for edge, pairs, indices, tid_base, geo_types in (
        (True, edge_pairs, model.edge_indices, n_particle_pairs, edge_sdf_geo_types),
        (False, face_pairs, model.tri_indices, n_particle_pairs + n_edge_pairs, face_sdf_geo_types),
    ):
        n_pairs = len(pairs)
        if not n_pairs:
            continue
        # Keep the fused path for differentiable pipelines and undersized workspaces.
        compact = (
            device_is_cuda
            and not contacts.requires_grad
            and n_pairs >= _SDF_COMPACTION_MIN_PAIRS
            and sdf_fallback_tids.size >= n_pairs
        )
        if compact:
            sdf_fallback_count.zero_()
        if compact:
            kernel = classify_soft_edge_contacts if edge else classify_soft_face_contacts
        else:
            kernel = create_soft_edge_contacts if edge else create_soft_face_contacts
        wp.launch(
            kernel,
            dim=n_pairs,
            inputs=[
                pairs,
                state.particle_q,
                model.particle_radius,
                indices,
                *shape_args,
                *([SDF_EDGE_ITERS] if edge else []),
                margin,
                tid_base,
                contacts.soft_contact_max,
            ],
            outputs=[sdf_fallback_tids, sdf_fallback_count, *outputs],
            device=device,
            block_dim=sdf_block_dim if edge else _SDF_FACE_CLASSIFY_BLOCK_DIM,
            record_tape=False,
        )
        if not compact:
            continue
        fallback_grid_size = min(n_pairs, _SDF_FALLBACK_GRID_SIZE)
        kernels = (create_soft_edge_sdf_contacts if edge else create_soft_face_sdf_contacts,)
        specialization_min_pairs = _SDF_SPECIALIZATION_MIN_PAIRS_PER_GEO
        if edge and geo_types and len(geo_types) > 1:
            specialization_min_pairs = _SDF_EDGE_MIXED_SPECIALIZATION_MIN_PAIRS_PER_GEO
        if geo_types and n_pairs >= len(geo_types) * specialization_min_pairs:
            kernels_by_geo = _SDF_EDGE_KERNEL_BY_GEO if edge else _SDF_FACE_KERNEL_BY_GEO
            kernels = tuple(kernels_by_geo[geo] for geo in geo_types)
            if has_volume_sdf_shapes:
                kernels += (create_soft_edge_volume_sdf_contacts if edge else create_soft_face_volume_sdf_contacts,)
        for kernel in kernels:
            wp.launch(
                kernel,
                dim=fallback_grid_size,
                inputs=[
                    sdf_fallback_tids,
                    sdf_fallback_count,
                    fallback_grid_size,
                    pairs,
                    state.particle_q,
                    model.particle_radius,
                    indices,
                    model.shape_body,
                    model.shape_type,
                    model.shape_transform,
                    model.shape_scale,
                    state.body_q,
                    model._shape_sdf_index,
                    model._texture_sdf_data,
                    model.shape_margin,
                    margin,
                    tid_base,
                    contacts.soft_contact_max,
                ],
                outputs=outputs,
                device=device,
                block_dim=sdf_block_dim,
                record_tape=False,
            )
