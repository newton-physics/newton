# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for contact features selected by GJK and EPA."""

import numpy as np
import warp as wp
from mujoco_warp._src import collision_gjk, collision_primitive_core, math
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_gjk import (
    MINVAL,
    _get_face_verts,
    _is_face_deleted,
    _linear_combine,
    _project_origin_plane,
    _same_sign,
    _tri_affine_coord,
    support,
)
from mujoco_warp._src.math import safe_div
from mujoco_warp._src.types import GeomType, mat43, vec16

wp.set_module_options({"enable_backward": True})


# The adjoint needs the active feature and its tangent space from the GJK/EPA search.
_NORMAL_EPS2 = wp.constant(float(np.finfo(np.float32).eps) ** 2)
_CYLINDER_COS_VEC = wp.constant(vec16(collision_gjk._CYLINDER_COS_16))
_CYLINDER_SIN_VEC = wp.constant(vec16(collision_gjk._CYLINDER_SIN_16))


# Contact geometry from support stationarity within the active feature.
# The support witnesses satisfy x1 - x0 = distance * normal. On the tangent plane,
# its normal Jacobian is -(support_curvature0 + support_curvature1 + distance * I).
# Side features add free axial coordinates and constrain the normal to their
# perpendicular subspace. Caps instead fix the normal to the cylinder axis.


@wp.func
def _simplex_feature(
    # In:
    geom: Geom,
    geomtype: int,
    points: mat43,
    indices: wp.vec4i,
    dim: int,
) -> int:
    """Intersect the discrete support features retained by forward GJK/EPA."""
    # Capsule: signed end or 0 for the side. Cylinder: signed rim, 0 for the side,
    # then +/-2 for caps identified below. Box: two bits per axis (free, +size, -size).
    if geomtype == GeomType.CYLINDER:
        cap = indices[0]
        for i in range(1, dim):
            if indices[i] != cap:
                return 0  # Both caps participate: the witness is on the cylinder side.
        return wp.where(cap == 0, 1, -1)
    if geomtype == GeomType.CAPSULE:
        axis = geom.rot[:, 2]
        # Each support selects an endpoint or the segment center. Half the length
        # separates these discrete outcomes, including radius/margin inflation.
        half = 0.5 * geom.size[1]
        z = wp.dot(points[0] - geom.pos, axis)
        feature = wp.where(z > half, 1, wp.where(z < -half, -1, 0))
        for i in range(1, dim):
            z = wp.dot(points[i] - geom.pos, axis)
            code = wp.where(z > half, 1, wp.where(z < -half, -1, 0))
            if code != feature:
                return 0
        return feature
    if geomtype == GeomType.BOX:
        # Forward encodes each corner's signs in three bits. Shared signs fix the feature.
        corner = indices[0]
        varying = int(0)
        for i in range(1, dim):
            varying |= corner ^ indices[i]
        feature = int(0)
        for j in range(3):
            bit = 1 << j
            if (varying & bit) == 0:
                feature |= wp.where((corner & bit) != 0, 1, 2) << (2 * j)
        return feature
    return 0


@wp.func
def _on_support(geom: Geom, geomtype: int, point: wp.vec3, normal: wp.vec3, tolerance: float) -> bool:
    """Check a candidate witness against the physical shape and its support plane."""
    if geomtype == GeomType.HFIELD:
        # This Geom contains the retained affine feature, not a six-vertex prism.
        for i in range(3):
            if wp.abs(wp.dot(geom.polyvert[i] - point, normal)) > tolerance:
                return False
        a, b, c = geom.polyvert[0], geom.polyvert[1], geom.polyvert[2]
        _axis0, _axis1, _free0, free1 = _prism_axes(wp.matrix_from_rows(a, b, c))
        if not free1:
            # Repeated support vertices describe a segment or point, not a triangle.
            start, edge = a, b - a
            if wp.length_sq(c - a) > wp.length_sq(edge):
                edge = c - a
            if wp.length_sq(c - b) > wp.length_sq(edge):
                start, edge = b, c - b
            t = wp.clamp(safe_div(wp.dot(point - start, edge), wp.length_sq(edge)), 0.0, 1.0)
            return wp.length(start + t * edge - point) <= tolerance
        weights = collision_primitive_core.tri_weights(point, a, b, c)
        return wp.length(weights[0] * a + weights[1] * b + weights[2] * c - point) <= tolerance
    query = geom
    query.margin = 0.0
    expected = support(query, geomtype, normal).point
    if wp.abs(wp.dot(expected - point, normal)) > tolerance:
        return False
    local = wp.transpose(geom.rot) @ (point - geom.pos)
    if geomtype == GeomType.BOX:
        for i in range(3):
            if wp.abs(local[i]) > geom.size[i] + tolerance:
                return False
    elif geomtype == GeomType.CYLINDER:
        return (
            wp.length(wp.vec2(local[0], local[1])) <= geom.size[0] + tolerance
            and wp.abs(local[2]) <= geom.size[1] + tolerance
        )
    elif geomtype == GeomType.CAPSULE:
        core = wp.vec3(0.0, 0.0, wp.clamp(local[2], -geom.size[1], geom.size[1]))
        return wp.length(local - core) <= geom.size[0] + tolerance
    return True


@wp.func
def _valid_cap_contact(
    # In:
    geom0: Geom,
    geom1: Geom,
    geomtype0: int,
    geomtype1: int,
    feature: wp.vec4i,
    reference: wp.vec3,
    dist_ref: float,
    point_ref: wp.vec3,
    tolerance: float,
) -> bool:
    # Anchor shared tangent coordinates at the recorded contact before checking
    # feasibility; a minimum-norm point about the geom origins can lie outside a cap.
    projection0, _dimension0 = _feature_projection(geom0, geomtype0, feature[0])
    projection1, _dimension1 = _feature_projection(geom1, geomtype1, feature[1])
    query0, query1 = geom0, geom1
    query0.pos += projection0 @ (point_ref - geom0.pos)
    query1.pos += projection1 @ (point_ref - geom1.pos)
    dist, point0, point1, normal = _contact_geometry(query0, query1, geomtype0, geomtype1, feature, reference)
    return (
        wp.abs(dist - dist_ref) <= tolerance
        and wp.length(point1 - point0 - dist * normal) <= tolerance
        and _on_support(geom0, geomtype0, point0, normal, tolerance)
        and _on_support(geom1, geomtype1, point1, -normal, tolerance)
    )


@wp.func
def _cap_features(
    # In:
    geom0: Geom,
    geom1: Geom,
    geomtype0: int,
    geomtype1: int,
    feature: wp.vec4i,
    reference: wp.vec3,
    dist_ref: float,
    point_ref: wp.vec3,
    tolerance: float,
) -> wp.vec4i:
    """Distinguish a cap from its rim by geometric feasibility at forward CCD accuracy."""
    # The cap id comes from forward support. Test its disk instead of thresholding
    # the normal angle or the radius of EPA's interpolated witness.
    result = feature
    cap0 = geomtype0 == GeomType.CYLINDER and wp.abs(feature[0]) == 1
    cap1 = geomtype1 == GeomType.CYLINDER and wp.abs(feature[1]) == 1
    if cap0 and cap1:
        candidate = wp.vec4i(2 * feature[0], 2 * feature[1], 0, 0)
        if _valid_cap_contact(geom0, geom1, geomtype0, geomtype1, candidate, reference, dist_ref, point_ref, tolerance):
            return candidate
    if cap0:
        candidate = wp.vec4i(2 * result[0], result[1], 0, 0)
        if _valid_cap_contact(geom0, geom1, geomtype0, geomtype1, candidate, reference, dist_ref, point_ref, tolerance):
            result = candidate
    if cap1:
        candidate = wp.vec4i(result[0], 2 * result[1], 0, 0)
        if _valid_cap_contact(geom0, geom1, geomtype0, geomtype1, candidate, reference, dist_ref, point_ref, tolerance):
            result = candidate
    return result


@wp.func
def _support_geometry(geom: Geom, geomtype: int, feature: int, normal: wp.vec3) -> tuple[wp.vec3, wp.mat33]:
    """Support offset and its derivative with respect to the unit support direction."""
    if geomtype == GeomType.HFIELD:
        return wp.vec3(), wp.mat33()  # The retained prism feature is affine about geom.pos.
    rotation, size = geom.rot, geom.size
    if geomtype == GeomType.CYLINDER and wp.abs(feature) == 2:
        return 0.5 * float(feature) * size[1] * rotation[:, 2], wp.mat33()
    if geomtype == GeomType.BOX:
        signs = wp.vec3(
            float((feature & 3) == 1) - float((feature & 3) == 2),
            float(((feature >> 2) & 3) == 1) - float(((feature >> 2) & 3) == 2),
            float(((feature >> 4) & 3) == 1) - float(((feature >> 4) & 3) == 2),
        )
        return rotation @ wp.cw_mul(size, signs), wp.mat33()
    query = geom
    query.pos = wp.vec3()
    query.margin = 0.0
    if geomtype == GeomType.CAPSULE or geomtype == GeomType.CYLINDER:
        # The axial feature is fixed below; reuse forward support for the curved part.
        query.size = wp.vec3(size[0], 0.0, 0.0)
    offset = support(query, geomtype, normal).point
    identity = wp.identity(n=3, dtype=float)
    if geomtype == GeomType.ELLIPSOID:
        covariance = rotation @ wp.diag(wp.cw_mul(size, size)) @ wp.transpose(rotation)
        length = wp.length(wp.cw_mul(size, wp.transpose(rotation) @ normal))
        return offset, (covariance - wp.outer(offset, offset)) / length
    axis = rotation[:, 2]
    if geomtype == GeomType.CYLINDER:
        projection = identity - wp.outer(axis, axis)
        radial = projection @ normal
        length = wp.length(radial)
        unit = radial / wp.max(length, 1.0e-12)
        offset += float(feature) * size[1] * axis
        return offset, (size[0] / wp.max(length, 1.0e-12)) * (projection - wp.outer(unit, unit))
    if geomtype == GeomType.CAPSULE:
        offset += float(feature) * size[1] * axis
    return offset, size[0] * (identity - wp.outer(normal, normal))


@wp.func
def _feature_projection(geom: Geom, geomtype: int, feature: int) -> tuple[wp.mat33, int]:
    """Projection and dimension of the free coordinates of the selected support feature."""
    if geomtype == GeomType.HFIELD:
        points = wp.matrix_from_rows(geom.polyvert[0], geom.polyvert[1], geom.polyvert[2])
        axis0, axis1, free0, free1 = _prism_axes(points)
        projection = wp.where(free0, wp.outer(axis0, axis0), wp.mat33()) + wp.where(
            free1, wp.outer(axis1, axis1), wp.mat33()
        )
        return projection, int(free0) + int(free1)
    rotation = geom.rot
    if geomtype == GeomType.BOX:
        free = wp.vec3(float((feature & 3) == 0), float((feature & 12) == 0), float((feature & 48) == 0))
        return rotation @ wp.diag(free) @ wp.transpose(rotation), int(free[0] + free[1] + free[2])
    axis = rotation[:, 2]
    if geomtype == GeomType.CYLINDER and wp.abs(feature) == 2:
        return wp.identity(n=3, dtype=float) - wp.outer(axis, axis), 2
    if feature == 0 and (geomtype == GeomType.CAPSULE or geomtype == GeomType.CYLINDER):
        return wp.outer(axis, axis), 1
    return wp.mat33(), 0


@wp.func
def _projection_axes(projection: wp.mat33, dimension: int) -> tuple[wp.vec3, wp.vec3]:
    """Orthonormal basis of one feature, whose dimension is known from its discrete type."""
    axis0 = wp.vec3()
    axis1 = wp.vec3()
    if dimension == 0:
        return axis0, axis1
    for i in range(3):
        column = wp.vec3(projection[0, i], projection[1, i], projection[2, i])
        if wp.length_sq(column) > wp.length_sq(axis0):
            axis0 = column
    axis0 = wp.normalize(axis0)
    if dimension > 1:
        for i in range(3):
            column = wp.vec3(projection[0, i], projection[1, i], projection[2, i])
            residual = column - wp.dot(column, axis0) * axis0
            if wp.length_sq(residual) > wp.length_sq(axis1):
                axis1 = residual
        axis1 = wp.normalize(axis1)
    return axis0, axis1


@wp.func
def _feature_axes(
    projection0: wp.mat33, dimension0: int, projection1: wp.mat33, dimension1: int, shared: int
) -> tuple[wp.vec3, wp.vec3, int]:
    """Combine feature directions without squaring the condition number of nearly parallel lines."""
    if shared > 0:
        # Keep the recovered parallel stratum fixed during replay and differentiation.
        if dimension0 >= dimension1:
            axis0, axis1 = _projection_axes(projection0, dimension0)
            return axis0, axis1, dimension0
        axis0, axis1 = _projection_axes(projection1, dimension1)
        return axis0, axis1, dimension1
    if dimension0 == 0:
        axis0, axis1 = _projection_axes(projection1, dimension1)
        return axis0, axis1, dimension1
    axis0, axis1 = _projection_axes(projection0, dimension0)
    if dimension0 > 1 or dimension1 == 0:
        return axis0, axis1, dimension0
    other0, other1 = _projection_axes(projection1, dimension1)
    if dimension1 > 1:
        return other0, other1, dimension1
    cross = wp.cross(axis0, other0)
    # Treat unit directions as parallel only at float32 angular resolution.
    if wp.length_sq(cross) <= _NORMAL_EPS2:
        return axis0, wp.vec3(), 1
    return axis0, wp.normalize(wp.cross(cross, axis0)), 2


@wp.func
def _normal_in_subspace(reference: wp.vec3, axis0: wp.vec3, axis1: wp.vec3, dimension: int) -> wp.vec3:
    """Transport a normal when the axes of its active side features move."""
    if dimension > 1:
        cross = wp.cross(axis0, axis1)
        return wp.normalize(cross) * wp.where(wp.dot(cross, reference) >= 0.0, 1.0, -1.0)
    if dimension == 1:
        return wp.normalize(reference - wp.dot(axis0, reference) * axis0)
    return reference


@wp.func
def _normal_correction(delta: wp.vec3, normal: wp.vec3, curvature: wp.mat33, axis: wp.vec3, dimension: int) -> wp.vec3:
    """Newton correction to tangential stationarity on the allowed normal subspace."""
    distance = wp.dot(delta, normal)
    if dimension > 1:
        return normal
    if dimension == 1:
        tangent = wp.cross(axis, normal)
        denom = wp.dot(tangent, curvature @ tangent) + distance
        correction = safe_div(wp.dot(tangent, delta), denom) * tangent
    else:
        nn = wp.outer(normal, normal)
        projection = wp.identity(n=3, dtype=float) - nn
        system = projection @ curvature @ projection + distance * projection + nn
        correction = wp.inverse(system) @ (projection @ delta)
    return wp.normalize(normal + correction)


@wp.func
def _normal_step(
    # In:
    geom0: Geom,
    geom1: Geom,
    geomtype0: int,
    geomtype1: int,
    feature: wp.vec4i,
    reference: wp.vec3,
) -> wp.vec3:
    projection0, dimension0 = _feature_projection(geom0, geomtype0, feature[0])
    projection1, dimension1 = _feature_projection(geom1, geomtype1, feature[1])
    shared = feature[2] if geomtype0 == GeomType.HFIELD else 0
    axis0, axis1, dimension = _feature_axes(projection0, dimension0, projection1, dimension1, shared)
    normal = _normal_in_subspace(reference, axis0, axis1, dimension)
    offset0, curvature0 = _support_geometry(geom0, geomtype0, feature[0], normal)
    offset1, curvature1 = _support_geometry(geom1, geomtype1, feature[1], -normal)
    delta = geom1.pos - geom0.pos + offset1 - offset0
    return _normal_correction(delta, normal, curvature0 + curvature1, axis0, dimension)


@wp.func
def _refine_normal(
    # In:
    geom0: Geom,
    geom1: Geom,
    geomtype0: int,
    geomtype1: int,
    feature: wp.vec4i,
    reference: wp.vec3,
    iterations: int,
) -> wp.vec3:
    """Converge contact stationarity on the selected support features."""
    normal = wp.normalize(reference)
    for _ in range(iterations):
        refined = _normal_step(geom0, geom1, geomtype0, geomtype1, feature, normal)
        converged = wp.length_sq(refined - normal) <= _NORMAL_EPS2
        normal = refined
        if converged:
            break
    return normal


@wp.func
def _contact_geometry(
    # In:
    geom0: Geom,
    geom1: Geom,
    geomtype0: int,
    geomtype1: int,
    feature: wp.vec4i,
    reference: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3, wp.vec3]:
    """Evaluate contact geometry on the selected support features."""
    # At a stationary contact, differentiating one Newton step gives the implicit
    # derivative. The search and discrete feature selection are not differentiated.
    normal = _normal_step(geom0, geom1, geomtype0, geomtype1, feature, reference)
    offset0, _ = _support_geometry(geom0, geomtype0, feature[0], normal)
    offset1, _ = _support_geometry(geom1, geomtype1, feature[1], -normal)
    point0, point1 = geom0.pos + offset0, geom1.pos + offset1
    delta = point1 - point0
    projection0, dimension0 = _feature_projection(geom0, geomtype0, feature[0])
    projection1, dimension1 = _feature_projection(geom1, geomtype1, feature[1])
    shared = feature[2] if geomtype0 == GeomType.HFIELD else 0
    axis0, axis1, dimension = _feature_axes(projection0, dimension0, projection1, dimension1, shared)
    if dimension == 2 and dimension0 == 1 and dimension1 == 1:
        # Solve two line coordinates directly. Inverting their summed projectors
        # squares the condition number and loses precision for nearly parallel axes.
        other, _other_axis = _projection_axes(projection1, dimension1)
        cross = wp.cross(axis0, other)
        denom = wp.length_sq(cross)
        point0 += (wp.dot(wp.cross(delta, other), cross) / denom) * axis0
        point1 += (wp.dot(wp.cross(delta, axis0), cross) / denom) * other
    elif dimension > 0:
        # Solve for the free witness coordinates without regularizing the active
        # subspace. Coincident flat features use the symmetric solution on that stratum.
        span = wp.outer(axis0, axis0) + wp.outer(axis1, axis1)
        coordinate = wp.inverse(projection0 + projection1 + wp.identity(n=3, dtype=float) - span) @ delta
        point0 += projection0 @ coordinate
        point1 -= projection1 @ coordinate
    return wp.dot(delta, normal), point0, point1, normal


@wp.func
def _prism_axes(points: wp.mat33) -> tuple[wp.vec3, wp.vec3, bool, bool]:
    """Orthonormal axes spanned by a triangle's edges, and whether each axis is defined."""
    edge0, edge1 = points[1] - points[0], points[2] - points[0]
    if wp.length_sq(edge0) < wp.length_sq(edge1):
        edge0, edge1 = edge1, edge0
    axis0 = wp.normalize(edge0)
    cross = wp.cross(axis0, edge1)
    axis1 = wp.normalize(wp.cross(cross, axis0))
    # The rank depends on the angle between edges, not the heightfield's length scale.
    return axis0, axis1, wp.length_sq(edge0) > 0.0, wp.length_sq(cross) > _NORMAL_EPS2 * wp.length_sq(edge1)


@wp.func
def _prism_feature(points: wp.mat33) -> Geom:
    """Represent a prism vertex, edge, or face as an affine support feature."""
    geom = Geom()
    geom.pos = points[0]
    geom.polyvert[0] = points[0]
    geom.polyvert[1] = points[1]
    geom.polyvert[2] = points[2]
    return geom


@wp.func
def _cylinder_face_vertex(mat: wp.mat33, pos: wp.vec3, size: wp.vec3, idx: int, vertex: int) -> wp.vec3:
    """Returns a vertex of the cylinder cap's polygon used for contact clipping."""
    sgn = wp.where(idx != 0, -1.0, 1.0)
    center = mat[:, 2] * (sgn * size[1]) + pos
    col0 = mat[:, 0] * size[0]
    col1 = mat[:, 1] * (size[0] * sgn)
    return col0 * _CYLINDER_COS_VEC[vertex] - col1 * _CYLINDER_SIN_VEC[vertex] + center


@wp.func
def _epa_ray_coord(u1: wp.vec3, u2: wp.vec3, u3: wp.vec3, n: wp.vec3) -> tuple[wp.vec3, bool]:
    """Coordinates where the ray from the origin along n intersects the face plane."""
    u2_x_u3 = wp.cross(u2, u3)
    c = wp.vec3(wp.dot(u2_x_u3, n), wp.dot(wp.cross(u3, u1), n), wp.dot(wp.cross(u1, u2), n))
    s = c[0] + c[1] + c[2]
    if not _same_sign(wp.dot(u1, u2_x_u3), s):
        return wp.vec3(), False
    return c / s, True


@wp.func
def _witness_face(face: wp.array[int], vert: wp.array[wp.vec3], closest: int, projection: wp.vec3) -> int:
    """Recover the face used for interpolation when several planes tie for closest."""
    ids = _get_face_verts(face[closest])
    p0 = vert[2 * ids[0]] - vert[2 * ids[0] + 1]
    p1 = vert[2 * ids[1]] - vert[2 * ids[1] + 1]
    p2 = vert[2 * ids[2]] - vert[2 * ids[2] + 1]
    if wp.min(_tri_affine_coord(p0, p1, p2, projection)) >= -collision_gjk.EPA_WITNESS_TOL:
        return closest
    for i in range(face.shape[0]):
        if i == closest or _is_face_deleted(face[i]):
            continue
        ids = _get_face_verts(face[i])
        p0 = vert[2 * ids[0]] - vert[2 * ids[0] + 1]
        p1 = vert[2 * ids[1]] - vert[2 * ids[1] + 1]
        p2 = vert[2 * ids[2]] - vert[2 * ids[2] + 1]
        weights, hit = _epa_ray_coord(p0, p1, p2, projection)
        if hit and wp.min(weights) >= -collision_gjk.EPA_WITNESS_TOL:
            return i
    return closest


@wp.func
def epa_phase(
    # In:
    tolerance: float,
    epa_iterations: int,
    result: collision_gjk.GJKResult,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    vert: wp.array[wp.vec3],
    vert_index: wp.array[int],
    face: wp.array[int],
    face_pr: wp.array[wp.vec3],
    face_norm2: wp.array[float],
    horizon: wp.array[int],
    warn_overflow: bool,
    worldid: int,
    # Data out:
    overflow_out: wp.array[int],
) -> tuple[float, int, wp.vec3, wp.vec3, int, int]:
    """Run EPA and return both the closest plane's face and the witness's face."""
    pt = collision_gjk.Polytope()
    pt.nface = 0
    pt.nvert = 0
    pt.nhorizon = 0
    pt.vert = vert
    pt.vert_index = vert_index
    pt.face = face
    pt.face_pr = face_pr
    pt.face_norm2 = face_norm2
    pt.horizon = horizon

    if result.dim == 2:
        pt, new_result = collision_gjk._polytope2(
            pt,
            result.simplex,
            result.simplex1,
            result.simplex2,
            result.simplex_index1,
            result.simplex_index2,
            geom1,
            geom2,
            geomtype1,
            geomtype2,
        )
        if pt.status == -1:
            result.simplex = new_result.simplex
            result.simplex1 = new_result.simplex1
            result.simplex2 = new_result.simplex2
            result.simplex_index1 = new_result.simplex_index1
            result.simplex_index2 = new_result.simplex_index2
            result.dim = 3
    elif result.dim == 4:
        pt, new_result = collision_gjk._polytope4(
            pt,
            result.simplex,
            result.simplex1,
            result.simplex2,
            result.simplex_index1,
            result.simplex_index2,
        )
        if pt.status == -1:
            result.simplex = new_result.simplex
            result.simplex1 = new_result.simplex1
            result.simplex2 = new_result.simplex2
            result.simplex_index1 = new_result.simplex_index1
            result.simplex_index2 = new_result.simplex_index2
            result.dim = 3

    # polytope2 and polytope4 may need to fallback here
    if result.dim == 3:
        pt = collision_gjk._polytope3(
            pt,
            result.dist,
            result.simplex,
            result.simplex1,
            result.simplex2,
            result.simplex_index1,
            result.simplex_index2,
            geom1,
            geom2,
            geomtype1,
            geomtype2,
        )

    # origin on boundary (objects are not considered penetrating)
    if pt.status:
        return result.dist, 1, result.x1, result.x2, -1, -1

    is_discrete = collision_gjk._discrete_geoms(geomtype1, geomtype2) and (geom1.margin == 0.0 and geom2.margin == 0.0)
    # The forward EPA returns the plane index but omits the final face count.
    # Mark spare slots as deleted so the ray search excludes stale faces.
    for i in range(pt.nface, face.shape[0]):
        face[i] = -1
    dist, x1, x2, idx = collision_gjk._epa(
        tolerance,
        epa_iterations,
        pt,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        is_discrete,
        warn_overflow,
        worldid,
        overflow_out,
    )
    if idx == -1:
        return collision_gjk.FLOAT_MAX, 0, wp.vec3(), wp.vec3(), -1, -1

    witness_idx = _witness_face(face, vert, idx, face_pr[idx])
    return dist, 1, x1, x2, idx, witness_idx


# Feature selected by the collision query.
TAG_NONE = wp.constant(0)
TAG_GJK_FEATURE = wp.constant(1)
TAG_EPA = wp.constant(3)

# Added to the cylinder cap index when an axial contact normal leaves its rim azimuth undetermined.
CYLINDER_AXIAL_CAP = wp.constant(2)


@wp.func
def _mat43_rows(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> mat43:
    return mat43(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], 0.0, 0.0, 0.0)


@wp.func
def ccd_probe(
    # In:
    tolerance: float,
    cutoff: float,
    gjk_iterations: int,
    epa_iterations: int,
    geom1: Geom,
    geom2: Geom,
    geomtype1: int,
    geomtype2: int,
    x_1: wp.vec3,
    x_2: wp.vec3,
    vert: wp.array[wp.vec3],
    vert_index: wp.array[int],
    face: wp.array[int],
    face_pr: wp.array[wp.vec3],
    face_norm2: wp.array[float],
    horizon: wp.array[int],
    worldid: int,
    # Data out:
    overflow_out: wp.array[int],
):
    """Recover the forward simplex or EPA face without recording the iterative search."""
    needs_epa, dist, ncontact, x1, x2, result, geom1, geom2 = collision_gjk.gjk_phase(
        tolerance, cutoff, gjk_iterations, geom1, geom2, geomtype1, geomtype2, x_1, x_2
    )
    if not needs_epa:
        tag = wp.where(result.dim > 0, TAG_GJK_FEATURE, TAG_NONE)
        return dist, ncontact, x1, x2, tag, result, -1, -1
    dist, ncontact, x1, x2, idx, witness_idx = epa_phase(
        tolerance,
        epa_iterations,
        result,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        vert,
        vert_index,
        face,
        face_pr,
        face_norm2,
        horizon,
        False,
        worldid,
        overflow_out,
    )
    tag = wp.where(idx >= 0, TAG_EPA, TAG_NONE)
    return dist, ncontact, x1, x2, tag, result, idx, witness_idx


@wp.func
def ellipsoid_normal(point: wp.vec3, size: wp.vec3, margin: float) -> wp.vec3:
    """Recover the normal of an ellipsoid inflated by half the contact margin."""
    if margin == 0.0:
        return wp.cw_div(wp.cw_div(point, size), size)
    size_sq = wp.cw_mul(size, size)
    # The closest ellipsoid point has coordinates size^2 * point / (size^2 + shift).
    # For an inflated support point, shift = margin/2 * length(size * unit_normal).
    bounds = 0.5 * margin * size
    lower = wp.min(bounds[0], wp.min(bounds[1], bounds[2]))
    upper = wp.max(bounds[0], wp.max(bounds[1], bounds[2]))
    shift = 0.5 * (lower + upper)
    for _ in range(12):
        denom = size_sq + wp.vec3(shift)
        scaled = wp.cw_div(wp.cw_mul(size, point), denom)
        error = wp.dot(scaled, scaled) - 1.0
        if wp.abs(error) < 1.0e-6:
            break
        if error > 0.0:
            lower = shift
        else:
            upper = shift
        slope = -2.0 * wp.dot(scaled, wp.cw_div(scaled, denom))
        candidate = shift - error / slope
        shift = candidate if lower < candidate and candidate < upper else 0.5 * (lower + upper)
    return wp.cw_div(point, size_sq + wp.vec3(shift))


@wp.func
def recover_direction(
    # Model:
    mesh_vert: wp.array[wp.vec3],
    # In:
    geomtype: int,
    point: wp.vec3,
    vertex: int,
    pos: wp.vec3,
    mat: wp.mat33,
    size: wp.vec3,
    margin: float,
    vertadr: int,
    reference: wp.vec3,
) -> tuple[bool, wp.vec3]:
    """Recovers a support direction consistent with a frozen support point."""
    direction = wp.vec3(0.0, 0.0, 0.0)
    if geomtype == GeomType.SPHERE:
        radius = size[0] + 0.5 * margin
        if radius < 1.0e-12:
            return False, direction
        return True, (point - pos) / radius

    if geomtype == GeomType.CAPSULE:
        radius = size[0] + 0.5 * margin
        if radius < 1.0e-12:
            return False, direction
        axis = wp.vec3(mat[0, 2], mat[1, 2], mat[2, 2])
        sign = wp.sign(wp.dot(point - pos, axis))
        return True, (point - pos - sign * size[1] * axis) / radius

    if geomtype == GeomType.ELLIPSOID or geomtype == GeomType.CYLINDER:
        local = wp.transpose(mat) @ (point - pos)
        if geomtype == GeomType.ELLIPSOID:
            scaled = ellipsoid_normal(local, size, margin)
        else:
            xy = math.safe_sqrt(local[0] * local[0] + local[1] * local[1])
            if vertex >= CYLINDER_AXIAL_CAP:
                # Uninflated forward supports lie either at the cap center or on its rim.
                if xy <= 0.5 * size[0]:
                    return True, wp.vec3()
                return True, mat @ wp.vec3(local[0] / xy, local[1] / xy, 0.0)
            if margin != 0.0:
                radial = float(0.0)
                if xy > MINVAL:
                    radial = (xy - size[0]) / xy
                cap = wp.where(vertex == 0, size[1], -size[1])
                scaled = wp.vec3(local[0] * radial, local[1] * radial, local[2] - cap) / (0.5 * margin)
            else:
                # Without inflation, the point determines radial direction and cap, but not
                # their ratio. Use the converged EPA normal to recover that ratio.
                local_ref = wp.transpose(mat) @ reference
                radial = math.safe_sqrt(local_ref[0] * local_ref[0] + local_ref[1] * local_ref[1])
                scaled = wp.vec3(local[0] * radial, local[1] * radial, wp.sign(local[2]) * xy * wp.abs(local_ref[2]))
                if xy < MINVAL:
                    scaled = wp.vec3(0.0, 0.0, wp.sign(local[2]))
        length = wp.norm_l2(scaled)
        if length < 1.0e-12:
            return False, direction
        if geomtype == GeomType.CYLINDER:
            if margin != 0.0:
                # Preserve inflation coefficients; renormalizing them changes the retained point.
                return True, mat @ scaled
            # Invert the transpose used by support replay. Float32 relative rotations can lose
            # orthogonality by more than the radial component of a nearly axial direction.
            return True, wp.transpose(wp.inverse(mat)) @ (scaled / length)
        return True, mat @ (scaled / length)

    if vertex < 0:
        return False, direction
    if margin == 0.0:
        return True, direction

    local = wp.vec3(0.0, 0.0, 0.0)
    if geomtype == GeomType.BOX:
        local = wp.cw_mul(
            wp.vec3(
                wp.where(vertex & 1, 1.0, -1.0),
                wp.where(vertex & 2, 1.0, -1.0),
                wp.where(vertex & 4, 1.0, -1.0),
            ),
            size,
        )
    else:
        local = mesh_vert[vertadr + vertex]
    return True, (point - (mat @ local + pos)) / (0.5 * margin)


@wp.func
def _support_frozen(
    # Model:
    mesh_vert: wp.array[wp.vec3],
    # In:
    geomtype: int,
    vertex: int,
    direction: wp.vec3,
    pos: wp.vec3,
    mat: wp.mat33,
    size: wp.vec3,
    margin: float,
    vertadr: int,
) -> wp.vec3:
    if geomtype == GeomType.SPHERE:
        return pos + (size[0] + 0.5 * margin) * direction
    if geomtype == GeomType.CAPSULE:
        axis = wp.vec3(mat[0, 2], mat[1, 2], mat[2, 2])
        sign = wp.sign(wp.dot(axis, direction))
        if vertex >= 0:
            # Lateral support can select the center instead of either capsule endpoint.
            sign = wp.where(vertex == 0, 1.0, wp.where(vertex == 1, -1.0, 0.0))
        return pos + (size[0] + 0.5 * margin) * direction + sign * size[1] * axis
    if geomtype == GeomType.ELLIPSOID:
        local_e = wp.transpose(mat) @ direction
        tmp_e = wp.cw_mul(local_e, size)
        nrm_e = wp.norm_l2(tmp_e)
        res_e = wp.vec3(0.0, 0.0, 0.0)
        if nrm_e > 0.0:
            res_e = wp.cw_mul(tmp_e / nrm_e, size)
        return mat @ res_e + pos + 0.5 * margin * direction
    if geomtype == GeomType.CYLINDER:
        local_c = wp.transpose(mat) @ direction
        res_c = wp.vec3(0.0, 0.0, 0.0)
        dxy = math.safe_sqrt(local_c[0] * local_c[0] + local_c[1] * local_c[1])
        if dxy > MINVAL:
            scl = size[0] / dxy
            res_c = wp.vec3(local_c[0] * scl, local_c[1] * scl, 0.0)
        cap = wp.where(local_c[2] >= 0.0, size[1], -size[1])
        if vertex >= CYLINDER_AXIAL_CAP:
            # The sampled cap points have individual azimuths and share one inflation normal.
            vertex -= CYLINDER_AXIAL_CAP
            direction = wp.where(vertex == 0, 1.0, -1.0) * mat[:, 2]
        if vertex >= 0:
            cap = wp.where(vertex == 0, size[1], -size[1])
        res_c = wp.vec3(res_c[0], res_c[1], cap)
        return mat @ res_c + pos + 0.5 * margin * direction
    if geomtype == GeomType.BOX:
        vbox = wp.cw_mul(
            wp.vec3(
                wp.where(vertex & 1, 1.0, -1.0),
                wp.where(vertex & 2, 1.0, -1.0),
                wp.where(vertex & 4, 1.0, -1.0),
            ),
            size,
        )
        return mat @ vbox + pos + 0.5 * margin * direction
    vmesh = mesh_vert[vertadr + vertex]
    return mat @ vmesh + pos + 0.5 * margin * direction


@wp.func
def replay_frozen(
    # In:
    witness: wp.mat33,
    negative: bool,
    pos1: wp.vec3,
    mat1: wp.mat33,
    pos2: wp.vec3,
    mat2: wp.mat33,
) -> tuple[float, wp.vec3, wp.vec3]:
    x1 = mat1 @ witness[0] + pos1
    x2 = mat2 @ witness[1] + pos2
    dvec = x1 - x2
    s = wp.where(negative, -1.0, 1.0)
    dist = s * math.safe_sqrt(wp.dot(dvec, dvec))
    return dist, x1, x2


@wp.func
def _endpoint_sign(
    # In:
    signs: int,
    index: int,
) -> float:
    code = (signs >> (2 * index)) & 3
    return wp.where(code == 1, 1.0, wp.where(code == 2, -1.0, 0.0))


@wp.func
def _feature_weights(dim: int, simplex: mat43) -> wp.vec4:
    """Compute closest-point weights on the retained simplex without selecting a new feature."""
    if dim == 1:
        return wp.vec4(1.0, 0.0, 0.0, 0.0)
    edge = simplex[1] - simplex[0]
    if dim == 2:
        denom = wp.dot(edge, edge)
        if denom == 0.0:
            return wp.vec4(1.0, 0.0, 0.0, 0.0)
        weight = -wp.dot(simplex[0], edge) / denom
        return wp.vec4(1.0 - weight, weight, 0.0, 0.0)
    normal = wp.cross(edge, simplex[2] - simplex[0])
    a = wp.dot(normal, wp.cross(simplex[1], simplex[2]))
    b = wp.dot(normal, wp.cross(simplex[2], simplex[0]))
    c = wp.dot(normal, wp.cross(simplex[0], simplex[1]))
    denom = a + b + c
    if denom == 0.0:
        return wp.vec4(1.0, 0.0, 0.0, 0.0)
    return wp.vec4(a / denom, b / denom, c / denom, 0.0)


@wp.func
def replay_gjk_feature(
    # In:
    dim: int,
    signs: int,
    points1: wp.mat33,
    pos: wp.vec3,
    axis: wp.vec3,
    radius: float,
    half_length: float,
    margin: float,
) -> tuple[int, float, wp.vec3, wp.vec3, wp.vec3]:
    zero = wp.vec3(0.0, 0.0, 0.0)
    geom_a = pos + _endpoint_sign(signs, 0) * half_length * axis
    geom_b = pos + _endpoint_sign(signs, 1) * half_length * axis
    geom_c = pos + _endpoint_sign(signs, 2) * half_length * axis
    simplex = _mat43_rows(points1[0] - geom_a, points1[1] - geom_b, points1[2] - geom_c)
    weights = _feature_weights(dim, simplex)
    delta = _linear_combine(dim, weights, simplex)
    point1 = _linear_combine(dim, weights, _mat43_rows(points1[0], points1[1], points1[2]))
    normal = -delta
    distance = math.safe_sqrt(wp.dot(delta, delta))
    if dim == 3:
        # Use the face normal to avoid differentiating a near-zero separation.
        face_normal = wp.cross(simplex[1] - simplex[0], simplex[2] - simplex[0])
        if wp.dot(face_normal, face_normal) > 0.0:
            normal = wp.where(wp.dot(face_normal, simplex[0]) > 0.0, -face_normal, face_normal)
            distance = -wp.dot(simplex[0], wp.normalize(normal))
    if distance < 1.0e-12:
        return 0, 0.0, zero, zero, zero
    full_margin = radius + 0.5 * margin
    dist = distance - full_margin
    point2 = point1 + dist * wp.normalize(normal)
    return 1, dist, point1, point2, normal


@wp.func
def replay_gjk(
    # Model:
    mesh_vert: wp.array[wp.vec3],
    # In:
    dim: int,
    geomtype: int,
    features: wp.vec4i,
    points1: wp.mat33,
    directions: wp.mat33,
    pos: wp.vec3,
    mat: wp.mat33,
    size: wp.vec3,
    margin: float,
    vertadr: int,
) -> tuple[int, float, wp.vec3, wp.vec3, wp.vec3]:
    """Replay a separated GJK simplex with its support features fixed."""
    geom_a = _support_frozen(mesh_vert, geomtype, features[0], directions[0], pos, mat, size, margin, vertadr)
    geom_b = _support_frozen(mesh_vert, geomtype, features[1], directions[1], pos, mat, size, margin, vertadr)
    geom_c = _support_frozen(mesh_vert, geomtype, features[2], directions[2], pos, mat, size, margin, vertadr)
    simplex = _mat43_rows(points1[0] - geom_a, points1[1] - geom_b, points1[2] - geom_c)
    weights = _feature_weights(dim, simplex)
    delta = _linear_combine(dim, weights, simplex)
    distance = wp.length(delta)
    if distance < 1.0e-12:
        return 0, 0.0, wp.vec3(), wp.vec3(), wp.vec3()
    x1 = _linear_combine(dim, weights, _mat43_rows(points1[0], points1[1], points1[2]))
    x2 = _linear_combine(dim, weights, _mat43_rows(geom_a, geom_b, geom_c))
    return 1, distance, x1, x2, -delta


@wp.func
def _epa_support_points(
    # Model:
    mesh_vert: wp.array[wp.vec3],
    # In:
    geomtype: int,
    features: wp.vec4i,
    directions: wp.mat33,
    pos: wp.vec3,
    mat: wp.mat33,
    size: wp.vec3,
    margin: float,
    vertadr: int,
) -> wp.mat33:
    points = wp.mat33()
    for k in range(3):
        points[k] = _support_frozen(mesh_vert, geomtype, features[k], directions[k], pos, mat, size, margin, vertadr)
    return points


@wp.func
def replay_epa(
    # Model:
    mesh_vert: wp.array[wp.vec3],
    # In:
    geomtype: int,
    features: wp.vec4i,
    points1: wp.mat33,
    directions: wp.mat33,
    reference: wp.vec3,
    pos: wp.vec3,
    mat: wp.mat33,
    size: wp.vec3,
    margin: float,
    vertadr: int,
    use_ray: bool,
    closest_prism: wp.mat33,
    closest_direction: wp.mat33,
    closest_feature: wp.vec4i,
) -> tuple[int, float, wp.vec3, wp.vec3]:
    """Replay the closest EPA plane and interpolate the witnesses on their recorded face."""
    zero = wp.vec3(0.0, 0.0, 0.0)
    points2 = _epa_support_points(mesh_vert, geomtype, features, directions, pos, mat, size, margin, vertadr)
    delta = points1 - points2
    plane = delta
    if use_ray:
        plane = closest_prism - _epa_support_points(
            mesh_vert, geomtype, closest_feature, closest_direction, pos, mat, size, margin, vertadr
        )
    projection, degenerate = _project_origin_plane(plane[2], plane[1], plane[0])
    if degenerate:
        return 0, 0.0, zero, zero
    if wp.dot(projection, reference) < 0.0:
        projection = -projection
    dist = -math.safe_sqrt(wp.dot(projection, projection))
    weights = wp.vec3()
    if use_ray:
        weights, hit = _epa_ray_coord(delta[0], delta[1], delta[2], projection)
        if not hit:
            return 0, 0.0, zero, zero
    else:
        weights = _tri_affine_coord(delta[0], delta[1], delta[2], projection)
    x1 = weights[0] * points1[0] + weights[1] * points1[1] + weights[2] * points1[2]
    x2 = weights[0] * points2[0] + weights[1] * points2[1] + weights[2] * points2[2]
    return 1, dist, x1, x2
