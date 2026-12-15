# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for contact features selected by GJK and EPA."""

import numpy as np
import warp as wp
from mujoco_warp._src import collision_gjk, collision_primitive_core
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_gjk import (
    _get_face_verts,
    _is_face_deleted,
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
