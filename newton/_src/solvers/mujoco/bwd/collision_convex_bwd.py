# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for convex and heightfield contact geometry."""

import warp as wp
from mujoco_warp._src import collision_convex, collision_gjk, collision_primitive_core, math
from mujoco_warp._src.collision_core import Geom, geom_collision_pair
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco_warp._src.math import make_frame, upper_trid_index
from mujoco_warp._src.types import (
    MJ_MAX_EPAFACES,
    MJ_MAX_EPAHORIZON,
    MJ_MAXCONPAIR,
    MJ_MAXVAL,
    CollisionType,
    Data,
    DisableBit,
    GeomType,
    Model,
    OverflowType,
    mat43,
    mat63,
    vec12,
)
from mujoco_warp._src.warp_util import cache_kernel, event_scope

from . import collision_gjk_bwd
from .types_bwd import CollisionBackwardContext

wp.set_module_options({"enable_backward": True})


_JUNK_DIST = 0.5 * MJ_MAXVAL


# Packed feature case: tag, GJK dimension, capsule endpoint signs, and distance sign.
CASE_DEAD = wp.constant(0)
CASE_FROZEN = wp.constant(1)
CASE_GJK_FEATURE = wp.constant(2)
CASE_SIDE = wp.constant(3)
CASE_EPA = wp.constant(4)
CASE_SUPPORT = wp.constant(6)
CASE_TAG_MASK = wp.constant(7)
CASE_DIM_MASK = wp.constant(3)
CASE_DIM_SHIFT = wp.constant(3)
CASE_SIGN_SHIFT = wp.constant(5)
CASE_NEG_BIT = wp.constant(1 << 11)
CASE_EPA_RAY_BIT = wp.constant(1 << 12)


def _smooth_convex_pair(geomtype0: int, geomtype1: int) -> bool:
    """Both support maps have no discrete features to recover."""
    smooth = (GeomType.SPHERE, GeomType.ELLIPSOID)
    return geomtype0 in smooth and geomtype1 in smooth


@wp.func
def _smooth_witness_normal(geom: Geom, geomtype: int, point: wp.vec3) -> wp.vec3:
    """Recover an outward normal where forward's support witnesses coincide."""
    offset = point - geom.pos
    if geomtype == GeomType.ELLIPSOID:
        local = wp.transpose(geom.rot) @ offset
        return wp.normalize(geom.rot @ collision_gjk_bwd.ellipsoid_normal(local, geom.size, geom.margin))
    if geomtype == GeomType.CAPSULE:
        axis = geom.rot[:, 2]
        return wp.normalize(offset - axis * wp.clamp(wp.dot(offset, axis), -geom.size[1], geom.size[1]))
    if geomtype == GeomType.SPHERE:
        return wp.normalize(offset)
    return wp.vec3()


@wp.func
def _capsule_cap_geometry(
    # In:
    capsule: Geom,
    cylinder: Geom,
    witness: wp.vec3,
    cap: int,
    source: int,
    margin: float,
) -> tuple[float, wp.vec3, wp.mat33]:
    """Replays one retained endpoint or edge intersection of a clipped capsule generator."""
    axis = capsule.rot[:, 2]
    center = witness - axis * wp.dot(witness - capsule.pos, axis)
    start = center - capsule.size[1] * axis
    end = center + capsule.size[1] * axis
    normal = cylinder.rot[:, 2] * (1.0 if cap == 0 else -1.0)
    point = start
    if source == -2:
        point = end
    elif source >= 0:
        a = collision_gjk_bwd._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, source)
        b = collision_gjk_bwd._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, (source + 1) % 16)
        offset, plane = collision_gjk._plane_normal(a, b, normal)
        parameter = wp.clamp(collision_gjk._plane_intersect(plane, offset, start, end), 0.0, 1.0)
        point = start + parameter * (end - start)
    origin = collision_gjk_bwd._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, 0)
    cylinder_point, capsule_point, distance = collision_gjk._witness_on_face(point, origin, normal, -normal)
    # The capsule witness already includes its half-margin. The forward clip then inflates
    # the cylinder and restores the full margin to the reported surface distance.
    cylinder_point += 0.5 * margin * normal
    return distance + 0.5 * margin, 0.5 * (capsule_point + cylinder_point), make_frame(-normal)


@wp.func
def _capsule_cap_feature(
    # In:
    capsule: Geom,
    cylinder: Geom,
    witness0: wp.vec3,
    witness1: wp.vec3,
    cap: int,
    point_ref: wp.vec3,
    margin: float,
) -> wp.vec2i:
    """Clips the capsule generator against the forward cap polygon and retains provenance."""
    axis = capsule.rot[:, 2]
    normal = cylinder.rot[:, 2] * (1.0 if cap == 0 else -1.0)
    if (
        wp.dot(normal, witness1 - witness0) <= collision_gjk.MINVAL
        or wp.abs(wp.dot(axis, normal)) >= collision_gjk.EDGE_TOL
    ):
        return wp.vec2i(0, 0)
    center = witness0 - axis * wp.dot(witness0 - capsule.pos, axis)
    start, end = center - capsule.size[1] * axis, center + capsule.size[1] * axis
    lower, upper = float(0.0), float(1.0)
    lower_source, upper_source = int(-1), int(-2)
    for edge in range(16):
        a = collision_gjk_bwd._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, edge)
        b = collision_gjk_bwd._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, (edge + 1) % 16)
        offset, plane = collision_gjk._plane_normal(a, b, normal)
        first, second = collision_gjk._halfspace(a, plane, start), collision_gjk._halfspace(a, plane, end)
        if not first and not second:
            return wp.vec2i(0, 0)
        if first != second:
            t = collision_gjk._plane_intersect(plane, offset, start, end)
            if t > -collision_gjk.INTERSECT_TOL and t < 1.0 + collision_gjk.INTERSECT_TOL:
                t = wp.clamp(t, 0.0, 1.0)
                if not first and t > lower:
                    lower, lower_source = t, edge
                if not second and t < upper:
                    upper, upper_source = t, edge
            elif first:
                upper, upper_source = float(0.0), int(-1)
            else:
                lower, lower_source = float(1.0), int(-2)
    if lower > upper:
        return wp.vec2i(0, 0)
    origin = collision_gjk_bwd._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, 0)
    source = int(0)
    best = float(MJ_MAXVAL)
    found = bool(False)
    for side in range(2):
        candidate = lower_source if side == 0 else upper_source
        point = start + (lower if side == 0 else upper) * (end - start)
        if wp.dot(point - origin, normal) > 0.5 * margin:
            continue
        _dist, position, _frame = _capsule_cap_geometry(capsule, cylinder, witness0, cap, candidate, margin)
        error = wp.length_sq(position - point_ref)
        if error < best:
            best, source, found = error, candidate, True
    return wp.vec2i(cap + 1, source) if found else wp.vec2i(0, 0)


@wp.func
def capsule_cylinder_contract(
    # In:
    pos0: wp.vec3,
    quat0: wp.quat,
    pos1: wp.vec3,
    quat1: wp.quat,
    size0: wp.vec3,
    size1: wp.vec3,
    reference: wp.vec3,
    feature: wp.vec4i,
    margin: float,
    pos_bar: wp.vec3,
    dist_bar: float,
    frame_bar: wp.mat33,
):
    capsule, cylinder = Geom(), Geom()
    capsule.pos = wp.vec3()
    capsule.rot = math.quat_to_mat(quat0)
    capsule.size = size0
    cylinder.pos = pos1 - pos0
    cylinder.rot = math.quat_to_mat(quat1)
    cylinder.size = size1
    if wp.abs(feature[1]) == 2:
        # Axial witness coordinates cancel in the generator projection. Obtain its radial offset
        # directly from the cap normal instead of differentiating the underdetermined line/plane solve.
        normal = -0.5 * float(feature[1]) * cylinder.rot[:, 2]
        point0 = (size0[0] + 0.5 * margin) * normal
    else:
        _distance, point0, _point1, normal = collision_gjk_bwd._contact_geometry(
            capsule, cylinder, GeomType.CAPSULE.value, GeomType.CYLINDER.value, feature, reference
        )
        point0 += 0.5 * margin * normal
    distance, position, frame = _capsule_cap_geometry(capsule, cylinder, point0, feature[2] - 1, feature[3], margin)
    return wp.dot(pos0 + position, pos_bar) + distance * dist_bar + wp.ddot(frame, frame_bar)


@cache_kernel
def _convex_witness(geomtype0: int, geomtype1: int, multiccd: bool = False):
    """Recover support features and refine the forward contact normal."""
    smooth_pair = _smooth_convex_pair(geomtype0, geomtype1)
    capsule_cap = multiccd and geomtype0 == GeomType.CAPSULE and geomtype1 == GeomType.CYLINDER

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        opt_ccd_tolerance: wp.array[float],
        geom_type: wp.array[int],
        geom_size: wp.array2d[wp.vec3],
        # Data in:
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xquat_in: wp.array2d[wp.quat],
        contact_dist_in: wp.array[float],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_includemargin_in: wp.array[float],
        contact_geom_in: wp.array[wp.vec2i],
        contact_worldid_in: wp.array[int],
        nacon_in: wp.array[int],
        # In:
        epa_vert_in: wp.array2d[wp.vec3],
        epa_vert_index_in: wp.array2d[int],
        epa_face_in: wp.array2d[int],
        epa_pr_in: wp.array2d[wp.vec3],
        epa_norm2_in: wp.array2d[float],
        epa_horizon_in: wp.array2d[int],
        probe_count_in: wp.array[int],
        gjk_iterations: int,
        epa_iterations: int,
        # Data out:
        overflow_out: wp.array[int],
        # Out:
        normal_out: wp.array[wp.vec3],
        feature_out: wp.array[wp.vec4i],
    ):
        cid = wp.tid()
        if cid >= nacon_in[0]:
            return
        g0, g1 = contact_geom_in[cid][0], contact_geom_in[cid][1]
        if g0 < 0 or g1 < 0:
            return
        if geom_type[g0] != wp.static(geomtype0) or geom_type[g1] != wp.static(geomtype1):
            return
        feature_out[cid] = wp.vec4i(0, 0, -1, 0)
        worldid = contact_worldid_in[cid]
        gw = worldid % geom_size.shape[0]
        margin = contact_includemargin_in[cid]
        geom0, geom1 = Geom(), Geom()
        # Match forward CCD's translated origin to preserve its support selection.
        geom0.pos = wp.vec3()
        geom0.rot = math.quat_to_mat(geom_xquat_in[worldid, g0])
        geom0.size = geom_size[gw, g0]
        geom0.margin = margin
        geom1.pos = geom_xpos_in[worldid, g1] - geom_xpos_in[worldid, g0]
        geom1.rot = math.quat_to_mat(geom_xquat_in[worldid, g1])
        geom1.size = geom_size[gw, g1]
        geom1.margin = margin
        normal = contact_frame_in[cid][0]
        if wp.length_sq(normal) == 0.0:
            # At exact tangency the forward witnesses coincide. A smooth surface still
            # determines the signed-distance normal at their common point.
            point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
            normal = _smooth_witness_normal(geom0, wp.static(geomtype0), point)
            if wp.length_sq(normal) == 0.0:
                normal = -_smooth_witness_normal(geom1, wp.static(geomtype1), point)
            if wp.length_sq(normal) == 0.0:
                return
        if wp.static(smooth_pair):
            # Smooth support maps need no GJK/EPA feature search.
            feature = wp.vec4i()
            normal_out[cid] = collision_gjk_bwd._refine_normal(
                geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
            )
            feature_out[cid] = feature
            return
        # A retained contact already passed the cutoff, so no gap lookup is needed.
        tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
        needs_epa, dist, count, point0, point1, result, geom0, geom1 = collision_gjk.gjk_phase(
            tolerance,
            collision_gjk.FLOAT_MAX,
            gjk_iterations,
            geom0,
            geom1,
            wp.static(geomtype0),
            wp.static(geomtype1),
            geom0.pos,
            geom1.pos,
        )
        points0 = result.simplex1
        points1 = result.simplex2
        indices0 = result.simplex_index1
        indices1 = result.simplex_index2
        dim = int(result.dim)
        rowid, closest_idx = int(-1), int(-1)
        if needs_epa:
            rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
            if rowid >= epa_vert_in.shape[0]:
                wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
                return
            dist, count, point0, point1, closest_idx, witness_idx = collision_gjk_bwd.epa_phase(
                tolerance,
                epa_iterations,
                result,
                geom0,
                geom1,
                wp.static(geomtype0),
                wp.static(geomtype1),
                epa_vert_in[rowid],
                epa_vert_index_in[rowid],
                epa_face_in[rowid],
                epa_pr_in[rowid],
                epa_norm2_in[rowid],
                epa_horizon_in[rowid],
                False,
                worldid,
                overflow_out,
            )
            if witness_idx < 0:
                return
            vertices = _get_face_verts(epa_face_in[rowid, witness_idx])
            points0, points1 = mat43(), mat43()
            indices0, indices1 = wp.vec4i(), wp.vec4i()
            dim = 3
            for i in range(3):
                vertex = 2 * vertices[i]
                points0[i] = epa_vert_in[rowid, vertex]
                points1[i] = epa_vert_in[rowid, vertex + 1]
                indices0[i] = epa_vert_index_in[rowid, vertex]
                indices1[i] = epa_vert_index_in[rowid, vertex + 1]
            tolerance = wp.max(tolerance, collision_gjk.MIN_EPATOL)
        elif wp.static(capsule_cap):
            if dist < 0.0 and result.dim > 0:
                rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
                if rowid >= epa_vert_in.shape[0]:
                    wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
                    return
                closest_idx = collision_gjk._gjk_simplex_to_epa(
                    result, epa_vert_in[rowid], epa_vert_index_in[rowid], epa_face_in[rowid]
                )
        if count == 0 or dim == 0:
            return
        feature = wp.vec4i(
            collision_gjk_bwd._simplex_feature(geom0, wp.static(geomtype0), points0, indices0, dim),
            collision_gjk_bwd._simplex_feature(geom1, wp.static(geomtype1), points1, indices1, dim),
            0,
            0,
        )
        reference_dist = contact_dist_in[cid]
        reference_point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
        if wp.static(capsule_cap):
            direction = point0 - point1 if dist <= 0.0 else point1 - point0
            if wp.length_sq(direction) > 0.0:
                normal = wp.normalize(direction)
            reference_dist = dist + margin
            reference_point = 0.5 * (point0 + point1)
        feature = collision_gjk_bwd._cap_features(
            geom0,
            geom1,
            wp.static(geomtype0),
            wp.static(geomtype1),
            feature,
            normal,
            reference_dist,
            reference_point,
            wp.max(tolerance, collision_gjk.MIN_EPATOL),
        )
        normal_out[cid] = collision_gjk_bwd._refine_normal(
            geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
        )
        if wp.static(capsule_cap):
            if closest_idx >= 0:
                cap_dim, cap_index = collision_gjk._feature_dim(
                    _get_face_verts(epa_face_in[rowid, closest_idx]), epa_vert_index_in[rowid], 1
                )
                if cap_dim == 1:
                    clip = _capsule_cap_feature(
                        geom0,
                        geom1,
                        point0,
                        point1,
                        cap_index[0],
                        contact_pos_in[cid] - geom_xpos_in[worldid, g0],
                        margin,
                    )
                    feature[2] = clip[0]
                    feature[3] = clip[1]
        feature_out[cid] = feature

    return kernel


def convex_contact_witness(m: Model, d: Data, ctx: CollisionBackwardContext, geomtype0: int, geomtype1: int):
    """Recover one convex pair's active features in reusable backward scratch."""
    if not _smooth_convex_pair(geomtype0, geomtype1):
        ctx.probe_count.zero_()
    wp.launch(
        _convex_witness(geomtype0, geomtype1, not bool(m.opt.disableflags & DisableBit.MULTICCD)),
        dim=d.contact.pos.shape[0],
        inputs=[
            m.opt.ccd_tolerance,
            m.geom_type,
            m.geom_size,
            d.geom_xpos,
            d.geom_xquat,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.includemargin,
            d.contact.geom,
            d.contact.worldid,
            d.nacon,
            ctx.epa_vert,
            ctx.epa_vert_index,
            ctx.epa_face,
            ctx.epa_pr,
            ctx.epa_norm2,
            ctx.epa_horizon,
            ctx.probe_count,
            ctx.gjk_iterations,
            ctx.epa_iterations,
        ],
        outputs=[ctx.overflow, ctx.normal, ctx.contact_feature],
        block_dim=m.block_dim.convex_ccd,
    )


@wp.func
def _convex_replay(
    # In:
    geom0: Geom,
    geom1: Geom,
    geomtype0: int,
    geomtype1: int,
    reference: wp.vec3,
    feature: wp.vec4i,
) -> tuple[float, wp.vec3, wp.mat33]:
    """Assemble a single convex contact from shared support-feature derivatives."""
    dist, point0, point1, normal = collision_gjk_bwd._contact_geometry(
        geom0, geom1, geomtype0, geomtype1, feature, reference
    )
    # As in forward convex_narrowphase, contact assembly follows GJK/EPA witnesses.
    # Capsule/cylinder clipping has a separate replay; other multicontact pairs remain gated.
    return dist, 0.5 * (point0 + point1), make_frame(normal)


@wp.func
def convex_contract(
    # In:
    pos0: wp.vec3,
    quat0: wp.quat,
    pos1: wp.vec3,
    quat1: wp.quat,
    size0: wp.vec3,
    size1: wp.vec3,
    type0: int,
    type1: int,
    slot: int,
    normal: wp.vec3,
    feature: wp.vec4i,
    pos_bar: wp.vec3,
    dist_bar: float,
    frame_bar: wp.mat33,
):
    """Convex contact contraction with the driver's common contact-slot interface."""
    geom0, geom1 = Geom(), Geom()
    # Use forward CCD's translated origin for the contact geometry as well as its search.
    geom0.pos = wp.vec3()
    geom0.rot = math.quat_to_mat(quat0)
    geom0.size = size0
    geom1.pos = pos1 - pos0
    geom1.rot = math.quat_to_mat(quat1)
    geom1.size = size1
    dist, pos, frame = _convex_replay(geom0, geom1, type0, type1, normal, feature)
    return wp.dot(pos + pos0, pos_bar) + dist * dist_bar + wp.ddot(frame, frame_bar)


def convex_pairs(m: Model) -> tuple:
    """Return the model's convex pairs, including heightfields and any box-box CCD."""
    pair_counts = m.geom_pair_type_count
    return tuple(
        pair
        for pair, kind in MJ_COLLISION_TABLE.items()
        if kind == CollisionType.CONVEX
        and pair_counts[upper_trid_index(len(GeomType), pair[0].value, pair[1].value)]
        and not (pair == (GeomType.BOX, GeomType.BOX) and m.opt.disableflags & DisableBit.NATIVECCD)
    )


def create_collision_backward_context(m: Model, d: Data, nprobe: int | None = None) -> CollisionBackwardContext | None:
    """Creates shared feature-recovery scratch for convex rigid and flex contacts."""
    pairs = convex_pairs(m)
    needs_flex_probe = bool(
        m.nflex and (m.has_3d_flex or m.has_flex_selfcollide or m.nflex > 1 or m.nmesh or m.has_ellipsoid_geom)
    )
    if not pairs and not needs_flex_probe:
        return None
    naconmax = d.contact.pos.shape[0]
    nflex = naconmax if needs_flex_probe else 0
    nconvex = naconmax if needs_flex_probe or any(pair[0] != GeomType.HFIELD for pair in pairs) else 0
    nhfield = naconmax if any(pair[0] == GeomType.HFIELD for pair in pairs) else 0
    needs_convex_probe = any(
        first != GeomType.HFIELD and not _smooth_convex_pair(first, second) for first, second in pairs
    )
    gjk_iterations = int(m.opt.ccd_iterations)
    epa_iterations = int(m.opt.ccd_iterations)
    if nprobe is None:
        maxconpair = 4 if nhfield else 1
        nprobe = min(naconmax, max(maxconpair * d.naccdmax, 1)) if nhfield or needs_convex_probe else 0
        if (GeomType.CAPSULE, GeomType.CYLINDER) in pairs and not (m.opt.disableflags & DisableBit.MULTICCD):
            nprobe = naconmax  # Each retained clipped point recovers the pair's feature independently.
        nprobe = max(nprobe, nflex)
    if nprobe < nflex:
        raise ValueError("flex feature recovery requires naconmax scratch rows")
    if needs_convex_probe and nprobe < min(naconmax, d.naccdmax):
        raise ValueError("convex feature recovery requires at least min(naconmax, naccdmax) scratch rows")
    return CollisionBackwardContext(
        normal=wp.empty(nconvex, dtype=wp.vec3),
        contact_feature=wp.empty(nconvex, dtype=wp.vec4i),
        case=wp.zeros(nhfield, dtype=int),
        prism=wp.zeros(nhfield, dtype=wp.mat33),
        top=wp.zeros(nhfield, dtype=wp.mat33),
        feature=wp.zeros(nhfield, dtype=wp.vec4i),
        direction=wp.zeros(nhfield, dtype=wp.mat33),
        reference=wp.zeros(nhfield, dtype=wp.vec3),
        closest_prism=wp.empty(nhfield, dtype=wp.mat33),
        closest_direction=wp.empty(nhfield, dtype=wp.mat33),
        closest_feature=wp.empty(nhfield, dtype=wp.vec4i),
        epa_vert=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=wp.vec3),
        epa_vert_index=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=int),
        epa_face=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int),
        epa_pr=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3),
        epa_norm2=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float),
        epa_horizon=wp.empty(shape=(nprobe, MJ_MAX_EPAHORIZON), dtype=int),
        probe_count=wp.zeros(1, dtype=int),
        overflow=wp.zeros(d.nworld, dtype=int),
        gjk_iterations=gjk_iterations,
        epa_iterations=epa_iterations,
        flex_vertices=wp.empty(nflex * 8, dtype=wp.vec3),
        flex_feature0=wp.empty(nflex, dtype=wp.vec3i),
        flex_feature1=wp.empty(nflex, dtype=wp.vec3i),
        flex_weight0=wp.empty(nflex, dtype=wp.vec4),
        flex_weight1=wp.empty(nflex, dtype=wp.vec4),
        flex_valid=wp.zeros(nflex, dtype=bool),
    )


@wp.func
def _hfield_simplex(
    # In:
    geom2: Geom,
    geomtype2: int,
    reference: wp.vec3,
    result: collision_gjk.GJKResult,
    is_gjk: bool,
    face_vertices: wp.vec3i,
    epa_vert: wp.array[wp.vec3],
    epa_vert_index: wp.array[int],
) -> tuple[bool, wp.mat33, wp.mat33, wp.vec4i]:
    """Recover prism points, support directions, and support IDs of a GJK simplex or EPA face."""
    prism = wp.mat33()
    directions = wp.mat33()
    features = wp.vec4i(-1, -1, -1, -1)
    axial_cap = bool(False)
    if geomtype2 == GeomType.CYLINDER and geom2.margin == 0.0:
        local_ref = wp.transpose(geom2.rot) @ wp.normalize(reference)
        axial_cap = (
            local_ref[2] != 0.0 and wp.length_sq(wp.vec2(local_ref[0], local_ref[1])) <= collision_gjk_bwd._NORMAL_EPS2
        )
    for k in range(3):
        if is_gjk:
            vertex = wp.min(k, result.dim - 1)
            point1 = result.simplex1[vertex]
            point2 = result.simplex2[vertex]
            feature = result.simplex_index2[vertex]
        else:
            vertex = face_vertices[k]
            point1 = epa_vert[2 * vertex]
            point2 = epa_vert[2 * vertex + 1]
            feature = epa_vert_index[2 * vertex + 1]
        if geomtype2 == GeomType.CAPSULE:
            axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])
            height = wp.dot(point2 - geom2.pos, axis)
            feature = wp.where(height > 0.0, 0, wp.where(height < 0.0, 1, 2))
        elif axial_cap:
            feature += collision_gjk_bwd.CYLINDER_AXIAL_CAP
        ok, direction = collision_gjk_bwd.recover_direction(
            geom2.vert,
            geomtype2,
            point2,
            feature,
            geom2.pos,
            geom2.rot,
            geom2.size,
            geom2.margin,
            geom2.vertadr,
            reference,
        )
        if not ok:
            return False, prism, directions, features
        prism[k] = point1
        directions[k] = direction
        features[k] = feature
    return True, prism, directions, features


@wp.func
def _hfield_subgrid(
    nrow: int, ncol: int, size: wp.vec4, xmin: float, xmax: float, ymin: float, ymax: float
) -> tuple[int, int, int, int]:
    """Grid columns and rows spanned by the bounds."""
    x_scale = 0.5 * float(ncol - 1) / size[0]
    y_scale = 0.5 * float(nrow - 1) / size[1]
    cmin = wp.max(0, int(wp.floor((xmin + size[0]) * x_scale)))
    cmax = wp.min(ncol - 1, int(wp.ceil((xmax + size[0]) * x_scale)))
    rmin = wp.max(0, int(wp.floor((ymin + size[1]) * y_scale)))
    rmax = wp.min(nrow - 1, int(wp.ceil((ymax + size[1]) * y_scale)))
    return cmin, cmax, rmin, rmax


@wp.func
def _hfield_shared_tangents(prism: Geom, geom: Geom, geomtype: int, feature: int) -> tuple[wp.mat33, wp.mat33, int]:
    """Free-coordinate projections of a prism and a support feature, and their shared dimension."""
    projection0, dimension0 = collision_gjk_bwd._feature_projection(prism, GeomType.HFIELD.value, 0)
    projection1, dimension1 = collision_gjk_bwd._feature_projection(geom, geomtype, feature)
    _axis0, _axis1, dimension = collision_gjk_bwd._feature_axes(projection0, dimension0, projection1, dimension1, 0)
    return projection0, projection1, dimension0 + dimension1 - dimension


@wp.func
def _shift_prism(
    data: wp.array[float],
    adr: int,
    ncol: int,
    size: wp.vec4,
    dx: float,
    dy: float,
    prism: mat63,
    row: int,
    col: int,
    margin: float,
) -> mat63:
    """Append one vertex to the pair of triangles scanned by the forward heightfield kernel."""
    x = dx * float(col) - size[0]
    y = dy * float(row) - size[1]
    z = data[adr + row * ncol + col] * size[2] + margin
    prism[0] = prism[1]
    prism[1] = prism[2]
    prism[3] = prism[4]
    prism[4] = prism[5]
    prism[2] = wp.vec3(x, y, -size[3])
    prism[5] = wp.vec3(x, y, z)
    return prism


@cache_kernel
def _hfield_witness(geomtype: int):
    """Recover heightfield features for one geom type, as in forward CCD."""

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        opt_ccd_tolerance: wp.array[float],
        geom_type: wp.array[int],
        geom_dataid: wp.array2d[int],
        geom_size: wp.array2d[wp.vec3],
        geom_rbound: wp.array2d[float],
        geom_gap: wp.array2d[float],
        geom_margin: wp.array2d[float],
        mesh_vertadr: wp.array[int],
        mesh_vertnum: wp.array[int],
        mesh_graphadr: wp.array[int],
        mesh_hullvertadr: wp.array[int],
        mesh_vert: wp.array[wp.vec3],
        mesh_graph: wp.array[int],
        mesh_hullblk: wp.array[wp.vec2i],
        mesh_hulledge_vert: wp.array[vec12],
        mesh_hulledge_id: wp.array[wp.vec4i],
        mesh_polynum: wp.array[int],
        mesh_polyadr: wp.array[int],
        mesh_polynormal: wp.array[wp.vec3],
        mesh_polyvertadr: wp.array[int],
        mesh_polyvertnum: wp.array[int],
        mesh_polyvert: wp.array[int],
        mesh_polymapadr: wp.array[int],
        mesh_polymapnum: wp.array[int],
        mesh_polymap: wp.array[int],
        hfield_size: wp.array[wp.vec4],
        hfield_nrow: wp.array[int],
        hfield_ncol: wp.array[int],
        hfield_adr: wp.array[int],
        hfield_data: wp.array[float],
        pair_geom1: wp.array[int],
        pair_geom2: wp.array[int],
        pair_gap: wp.array2d[float],
        mesh_graphvert: wp.array[wp.vec3],
        # Data in:
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xquat_in: wp.array2d[wp.quat],
        contact_dist_in: wp.array[float],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_includemargin_in: wp.array[float],
        contact_geom_in: wp.array[wp.vec2i],
        contact_worldid_in: wp.array[int],
        nacon_in: wp.array[int],
        # In:
        epa_vert_in: wp.array2d[wp.vec3],
        epa_vert_index_in: wp.array2d[int],
        epa_face_in: wp.array2d[int],
        epa_pr_in: wp.array2d[wp.vec3],
        epa_norm2_in: wp.array2d[float],
        epa_horizon_in: wp.array2d[int],
        probe_count_in: wp.array[int],
        gjk_iterations: int,
        epa_iterations: int,
        # Data out:
        overflow_out: wp.array[int],
        # Out:
        case_out: wp.array[int],
        prism_out: wp.array[wp.mat33],
        top_out: wp.array[wp.mat33],
        feature_out: wp.array[wp.vec4i],
        direction_out: wp.array[wp.mat33],
        reference_out: wp.array[wp.vec3],
        closest_prism_out: wp.array[wp.mat33],
        closest_direction_out: wp.array[wp.mat33],
        closest_feature_out: wp.array[wp.vec4i],
    ):
        cid = wp.tid()
        if cid >= nacon_in[0]:
            return
        geoms = contact_geom_in[cid]
        g1 = geoms[0]
        g2 = geoms[1]
        if g1 < 0 or g2 < 0:
            return
        if geom_type[g1] != GeomType.HFIELD or geom_type[g2] != wp.static(geomtype):
            return
        case_out[cid] = CASE_DEAD
        contact_dist = contact_dist_in[cid]
        if wp.abs(contact_dist) >= _JUNK_DIST:
            return

        worldid = contact_worldid_in[cid]
        contact_pos = contact_pos_in[cid]
        contact_frame = contact_frame_in[cid]
        normal = wp.vec3(contact_frame[0, 0], contact_frame[0, 1], contact_frame[0, 2])
        half_dist = -0.5 * contact_dist
        witness1 = contact_pos + half_dist * normal
        witness2 = contact_pos - half_dist * normal
        geom1_pos = geom_xpos_in[worldid, g1]
        geom1_mat = math.quat_to_mat(geom_xquat_in[worldid, g1])
        geom2_pos = geom_xpos_in[worldid, g2]
        geom2_mat = math.quat_to_mat(geom_xquat_in[worldid, g2])
        local1 = wp.transpose(geom1_mat) @ (witness1 - geom1_pos)
        local2 = wp.transpose(geom2_mat) @ (witness2 - geom2_pos)
        prism_out[cid] = wp.matrix_from_rows(local1, local2, wp.vec3(0.0, 0.0, 0.0))
        case_out[cid] = int(CASE_FROZEN) | wp.where(contact_dist < 0.0, CASE_NEG_BIT, 0)

        geomtype2 = wp.static(geomtype)
        margin = contact_includemargin_in[cid]
        tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
        # Contacts retain the margin, but not the gap or explicit pair id.
        gap_worldid = worldid % geom_gap.shape[0]
        gap = geom_gap[gap_worldid, g1] + geom_gap[gap_worldid, g2]
        # Match nxn_pairid in io.py, where the last explicit pair for a geom pair wins.
        for p in range(pair_geom1.shape[0]):
            pair1, pair2 = pair_geom1[p], pair_geom2[p]
            if (pair1 == g1 and pair2 == g2) or (pair1 == g2 and pair2 == g1):
                gap = pair_gap[worldid % pair_gap.shape[0], p]

        # Bound the prism search for this retained contact.
        no_hf_collision, xmin, xmax, ymin, ymax, zmin, _zmax = collision_convex._hfield_filter(
            geom_type,
            geom_dataid,
            geom_size,
            geom_rbound,
            geom_margin,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_hullvertadr,
            mesh_vert,
            mesh_graph,
            mesh_hullblk,
            mesh_hulledge_vert,
            mesh_hulledge_id,
            hfield_size,
            mesh_graphvert,
            geom_xpos_in,
            geom_xquat_in,
            worldid,
            g1,
            g2,
        )
        if no_hf_collision:
            return

        geom1, geom2 = geom_collision_pair(
            geom_type,
            geom_dataid,
            geom_size,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_hullvertadr,
            mesh_vert,
            mesh_graph,
            mesh_hullblk,
            mesh_hulledge_vert,
            mesh_hulledge_id,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            mesh_graphvert,
            geom_xpos_in,
            geom_xquat_in,
            geoms,
            worldid,
        )

        hfield_mat_t = wp.transpose(geom1_mat)
        geom2.pos = hfield_mat_t @ (geom2.pos - geom1_pos)
        geom2.rot = hfield_mat_t @ geom2.rot
        geom1.pos = wp.vec3(0.0, 0.0, 0.0)
        geom1.rot = wp.identity(n=3, dtype=float)

        hfield_id = geom_dataid[worldid % geom_dataid.shape[0], g1]
        nrow = hfield_nrow[hfield_id]
        ncol = hfield_ncol[hfield_id]
        size = hfield_size[hfield_id]

        cmin, cmax, rmin, rmax = _hfield_subgrid(nrow, ncol, size, xmin, xmax, ymin, ymax)
        dx = (2.0 * size[0]) / float(ncol - 1)
        dy = (2.0 * size[1]) / float(nrow - 1)
        adr = hfield_adr[hfield_id]
        geom2.margin = margin

        geom2_axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])

        # Each contact uses its own scratch row for feature recovery.
        rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
        if rowid >= epa_vert_in.shape[0]:
            return  # Keep the frozen-witness replay when scratch is exhausted.

        epa_vert = epa_vert_in[rowid]
        epa_vert_index = epa_vert_index_in[rowid]
        epa_face = epa_face_in[rowid]
        epa_pr = epa_pr_in[rowid]
        epa_norm2 = epa_norm2_in[rowid]
        epa_horizon = epa_horizon_in[rowid]

        radius = geom_rbound[worldid % geom_rbound.shape[0], g2]
        radius2 = radius * radius
        best_error = float(MJ_MAXVAL)
        winning_prism = mat63()
        winning_center = wp.vec3()
        count = int(0)
        candidate_prism = mat63()

        # Contact slots store the reduced manifold. Match each slot to its source
        # prism using exactly the same bounds, vertex order and inflation as CCD.
        for r in range(rmin, rmax):
            if count >= MJ_MAXCONPAIR or best_error == 0.0:
                break
            for i in range(2):
                candidate_prism = _shift_prism(
                    hfield_data, adr, ncol, size, dx, dy, candidate_prism, r + 1 - i, cmin, margin
                )
            for c in range(cmin + 1, cmax + 1):
                if count >= MJ_MAXCONPAIR or best_error == 0.0:
                    break
                for i in range(2):
                    if count >= MJ_MAXCONPAIR:
                        break
                    candidate_prism = _shift_prism(
                        hfield_data, adr, ncol, size, dx, dy, candidate_prism, r + 1 - i, c, margin
                    )
                    if candidate_prism[3, 2] < zmin and candidate_prism[4, 2] < zmin and candidate_prism[5, 2] < zmin:
                        continue
                    geom1.polyvert = candidate_prism
                    center = (
                        candidate_prism[0]
                        + candidate_prism[1]
                        + candidate_prism[2]
                        + candidate_prism[3]
                        + candidate_prism[4]
                        + candidate_prism[5]
                    ) * wp.static(1.0 / 6.0)
                    dist, npoints, w1, w2, _idx = collision_gjk.ccd(
                        tolerance,
                        0.0,
                        gjk_iterations,
                        epa_iterations,
                        geom1,
                        geom2,
                        GeomType.HFIELD.value,
                        geomtype2,
                        center,
                        geom2.pos,
                        epa_vert,
                        epa_vert_index,
                        epa_face,
                        epa_pr,
                        epa_norm2,
                        epa_horizon,
                        False,
                        worldid,
                        overflow_out,
                    )
                    if npoints == 0 or dist >= margin + gap:
                        continue
                    count += 1
                    pos = geom1_mat @ (0.5 * (w1 + w2)) + geom1_pos
                    contact_normal = geom1_mat @ make_frame(w1 - w2)[0]
                    distance_error = dist - contact_dist
                    error = wp.length_sq(pos - contact_pos) + distance_error * distance_error
                    error += radius2 * wp.length_sq(wp.normalize(contact_normal) - normal)
                    if error < best_error:
                        best_error = error
                        winning_prism = candidate_prism
                        winning_center = center
        if count == 0:
            return
        geom1.polyvert = winning_prism
        _probe_dist, ncontact, _probe_point1, _probe_point2, tag, result, closest_idx, witness_idx = (
            collision_gjk_bwd.ccd_probe(
                tolerance,
                0.0,
                gjk_iterations,
                epa_iterations,
                geom1,
                geom2,
                GeomType.HFIELD.value,
                geomtype2,
                winning_center,
                geom2.pos,
                epa_vert,
                epa_vert_index,
                epa_face,
                epa_pr,
                epa_norm2,
                epa_horizon,
                worldid,
                overflow_out,
            )
        )
        if ncontact == 0:
            return

        # Upstream projects mixed top/bottom witnesses vertically onto
        # the retained triangle. Preserve its discrete side selection.
        if tag == collision_gjk_bwd.TAG_GJK_FEATURE:
            side = bool(False)
            for i in range(result.dim):
                if result.simplex_index1[i] != result.simplex_index1[0]:
                    side = True
        elif tag == collision_gjk_bwd.TAG_EPA and witness_idx >= 0:
            vertices = _get_face_verts(epa_face[witness_idx])
            v = epa_vert_index[2 * vertices[0]]
            side = v != epa_vert_index[2 * vertices[1]] or v != epa_vert_index[2 * vertices[2]]
        else:
            return
        if side:
            top_out[cid] = wp.matrix_from_rows(winning_prism[3], winning_prism[4], winning_prism[5])
            if wp.static(geomtype in (GeomType.SPHERE, GeomType.CAPSULE)):
                point = hfield_mat_t @ (witness2 - geom1_pos)
                axial = wp.dot(point + wp.vec3(0.0, 0.0, geom2.size[0] + 0.5 * margin) - geom2.pos, geom2_axis)
                sign = wp.where(axial > 0.0, 1, -1) if geomtype2 == GeomType.CAPSULE else 0
                feature_out[cid] = wp.vec4i(sign, 0, 0, 0)
                case_out[cid] = CASE_SIDE
                return

        if wp.static(geomtype in (GeomType.SPHERE, GeomType.CAPSULE)):
            if tag == collision_gjk_bwd.TAG_GJK_FEATURE:
                dim = result.dim
                if dim < 1 or dim > 3:
                    return
                signs = int(0)
                points = wp.mat33()
                for i in range(3):
                    if i < dim:
                        points[i] = result.simplex1[i]
                        height = wp.dot(result.simplex2[i] - geom2.pos, geom2_axis)
                        code = wp.where(height > 0.0, 1, wp.where(height < 0.0, 2, 0))
                        signs |= code << (2 * i)
                prism_out[cid] = points
                case_out[cid] = int(CASE_GJK_FEATURE) | (dim << CASE_DIM_SHIFT) | (signs << CASE_SIGN_SHIFT)
                return

        is_gjk = tag == collision_gjk_bwd.TAG_GJK_FEATURE
        face_vertices = wp.vec3i()
        reference = wp.vec3()
        if is_gjk:
            if result.dim < 1 or result.dim > 3:
                return
            reference = result.x2 - result.x1
        elif tag == collision_gjk_bwd.TAG_EPA and witness_idx >= 0:
            face_vertices = _get_face_verts(epa_face[witness_idx])
            reference = epa_pr[closest_idx]
        else:
            return

        ok, prism, directions, features = _hfield_simplex(
            geom2, geomtype2, reference, result, is_gjk, face_vertices, epa_vert, epa_vert_index
        )
        if not ok:
            return
        use_ray = witness_idx != closest_idx
        if use_ray:
            closest_vertices = _get_face_verts(epa_face[closest_idx])
            ok, closest_prism, closest_direction, closest_feature = _hfield_simplex(
                geom2, geomtype2, reference, result, False, closest_vertices, epa_vert, epa_vert_index
            )
            if not ok:
                return
            closest_prism_out[cid] = closest_prism
            closest_direction_out[cid] = closest_direction
            closest_feature_out[cid] = closest_feature

        prism_out[cid] = prism
        direction_out[cid] = directions
        feature_out[cid] = features
        if wp.static(geomtype in (GeomType.ELLIPSOID, GeomType.CYLINDER, GeomType.BOX)):
            # Use the shared support derivative against the selected affine prism feature.
            prism_geom = collision_gjk_bwd._prism_feature(prism)
            analytic_feature = wp.vec4i()
            unique_witness = bool(True)
            if wp.static(geomtype == GeomType.BOX):
                analytic_feature[1] = collision_gjk_bwd._simplex_feature(
                    geom2, GeomType.BOX.value, mat43(), features, result.dim if is_gjk else 3
                )
                # Overlapping flat features leave tangent coordinates undetermined. Keep
                # forward's EPA witness there instead of choosing a different point.
                _projection0, _projection1, shared = _hfield_shared_tangents(
                    prism_geom, geom2, geomtype2, analytic_feature[1]
                )
                unique_witness = shared == 0
            elif wp.static(geomtype == GeomType.CYLINDER):
                cylinder_features = features
                for i in range(3):
                    cylinder_features[i] = features[i] % 2
                analytic_feature[1] = collision_gjk_bwd._simplex_feature(
                    geom2, GeomType.CYLINDER.value, mat43(), cylinder_features, result.dim if is_gjk else 3
                )
                analytic_feature = collision_gjk_bwd._cap_features(
                    prism_geom,
                    geom2,
                    GeomType.HFIELD.value,
                    geomtype2,
                    analytic_feature,
                    wp.normalize(reference),
                    contact_dist,
                    hfield_mat_t @ (contact_pos - geom1_pos),
                    tolerance,
                )
                # Record the interpolation that selects coordinates along shared tangents.
                _projection0, _projection1, shared = _hfield_shared_tangents(
                    prism_geom, geom2, geomtype2, analytic_feature[1]
                )
                analytic_feature[2] = shared
                if shared > 0:
                    # Retain each sampled cap ID and axial flag in two bits for tangent replay.
                    for i in range(3):
                        analytic_feature[3] |= features[i] << (2 * i)
            if unique_witness:
                reference_out[cid] = collision_gjk_bwd._refine_normal(
                    prism_geom, geom2, GeomType.HFIELD.value, geomtype2, analytic_feature, reference, gjk_iterations
                )
                feature_out[cid] = analytic_feature
                support_case = int(CASE_SUPPORT)
                if geomtype2 == GeomType.CYLINDER and analytic_feature[2] > 0:
                    if is_gjk:
                        support_case |= result.dim << CASE_DIM_SHIFT
                    elif use_ray:
                        support_case |= int(CASE_EPA_RAY_BIT)
                case_out[cid] = support_case
                return
        reference_out[cid] = reference
        if is_gjk:
            case_out[cid] = int(CASE_GJK_FEATURE) | (result.dim << CASE_DIM_SHIFT)
        else:
            case_out[cid] = int(CASE_EPA) | wp.where(use_ray, int(CASE_EPA_RAY_BIT), 0)

    return kernel


@wp.func
def plane_replay(
    # In:
    normal: wp.vec3,
    point: wp.vec3,
    geom: Geom,
    geomtype: int,
    slot: int,
    mesh_point: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
    """Replay a plane contact with the retained primitive contact slot."""
    dist, pos = float(0.0), wp.vec3()
    frame = make_frame(normal)
    if geomtype == GeomType.SPHERE:
        dist, pos = collision_primitive_core.plane_sphere(normal, point, geom.pos, geom.size[0])
    elif geomtype == GeomType.CAPSULE:
        cap_dist, cap_pos, frame = collision_primitive_core.plane_capsule(
            normal, point, geom.pos, geom.rot[:, 2], geom.size[0], geom.size[1]
        )
        if slot == 0:
            dist, pos = cap_dist[0], cap_pos[0]
        else:
            dist, pos = cap_dist[1], cap_pos[1]
    elif geomtype == GeomType.ELLIPSOID:
        dist, pos, _normal = collision_primitive_core.plane_ellipsoid(normal, point, geom.pos, geom.rot, geom.size)
    elif geomtype == GeomType.CYLINDER:
        cyl_dist, cyl_pos, _normal = collision_primitive_core.plane_cylinder(
            normal, point, geom.pos, geom.rot, geom.size[0], geom.size[1]
        )
        for i in range(4):
            if i == slot:
                dist, pos = cyl_dist[i], cyl_pos[i]
    elif geomtype == GeomType.BOX:
        box_dist, box_pos, _normal = collision_primitive_core.plane_box(normal, point, geom.pos, geom.rot, geom.size)
        for i in range(8):
            if i == slot:
                dist, pos = box_dist[i], box_pos[i]
    elif geomtype == GeomType.MESH:
        vertex = geom.pos + geom.rot @ mesh_point
        dist, pos = collision_primitive_core.plane_sphere(normal, point, vertex, 0.0)
    return dist, pos, frame


@wp.func
def _hfield_contact_geometry(
    # In:
    distance: float,
    point1: wp.vec3,
    point2: wp.vec3,
    normal: wp.vec3,
    hfield_pos: wp.vec3,
    hfield_mat: wp.mat33,
) -> tuple[float, wp.vec3, wp.mat33]:
    pos = hfield_mat @ (0.5 * (point1 + point2)) + hfield_pos
    return distance, pos, make_frame(hfield_mat @ wp.normalize(normal))


# One contact's recovered heightfield replay inputs, as stored in CollisionBackwardContext.
@wp.struct
class HfieldReplay:
    contact_case: int
    prism: wp.mat33
    top: wp.mat33
    feature: wp.vec4i
    direction: wp.mat33
    reference: wp.vec3
    closest_prism: wp.mat33
    closest_direction: wp.mat33
    closest_feature: wp.vec4i


@wp.func
def _hfield_tangent_point(geom: Geom, replay: HfieldReplay) -> tuple[int, wp.vec3]:
    """Retained cylinder support interpolation along a shared contact tangent."""
    sampled_feature = wp.vec4i()
    for i in range(3):
        sampled_feature[i] = (replay.feature[3] >> (2 * i)) & 3
    dim = (replay.contact_case >> CASE_DIM_SHIFT) & CASE_DIM_MASK
    point1, point2 = wp.vec3(), wp.vec3()
    if dim > 0:
        ok, _distance, point1, point2, _normal = collision_gjk_bwd.replay_gjk(
            geom.vert,
            dim,
            GeomType.CYLINDER.value,
            sampled_feature,
            replay.prism,
            replay.direction,
            geom.pos,
            geom.rot,
            geom.size,
            geom.margin,
            geom.vertadr,
        )
    else:
        ok, _distance, point1, point2 = collision_gjk_bwd.replay_epa(
            geom.vert,
            GeomType.CYLINDER.value,
            sampled_feature,
            replay.prism,
            replay.direction,
            replay.reference,
            geom.pos,
            geom.rot,
            geom.size,
            geom.margin,
            geom.vertadr,
            bool(replay.contact_case & CASE_EPA_RAY_BIT),
            replay.closest_prism,
            replay.closest_direction,
            replay.closest_feature,
        )
    return ok, 0.5 * (point1 + point2)


@wp.func(inline=False)
def _hfield_support_geometry(
    # In:
    geom: Geom,
    geomtype: int,
    replay: HfieldReplay,
    interpolation_offset: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3, wp.vec3]:
    """Evaluate retained support features separately from the primitive heightfield paths."""
    feature = replay.feature
    prism_geom = collision_gjk_bwd._prism_feature(replay.prism)
    dist, x1, x2, support_normal = collision_gjk_bwd._contact_geometry(
        prism_geom, geom, GeomType.HFIELD.value, geomtype, feature, replay.reference
    )
    if geomtype == GeomType.CYLINDER and feature[2] > 0:
        # Stationarity leaves shared tangent coordinates free. Preserve the
        # interpolation selected by forward GJK/EPA, including its derivative.
        ok, tangent_point = _hfield_tangent_point(geom, replay)
        if ok != 0:
            projection0, dimension0 = collision_gjk_bwd._feature_projection(
                prism_geom, GeomType.HFIELD.value, feature[0]
            )
            projection1, dimension1 = collision_gjk_bwd._feature_projection(geom, geomtype, feature[1])
            shared = projection0 if dimension0 <= dimension1 else projection1
            offset = shared @ (tangent_point - 0.5 * (x1 + x2) + interpolation_offset)
            x1 += offset
            x2 += offset
    return dist, x1, x2, support_normal


@wp.func
def _hfield_replay(
    # In:
    geom1_pos: wp.vec3,
    geom1_quat: wp.quat,
    geom2: Geom,
    geom2_quat: wp.quat,
    geomtype2: int,
    replay: HfieldReplay,
    interpolation_offset: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
    """Evaluates heightfield contact geometry with the recovered feature fixed."""
    contact_case, prism, top, feature = replay.contact_case, replay.prism, replay.top, replay.feature
    tag = contact_case & CASE_TAG_MASK
    if tag == CASE_DEAD:
        return 0.0, wp.vec3(), wp.mat33()

    geom1_mat = math.quat_to_mat(geom1_quat)
    geom2_mat = math.quat_to_mat(geom2_quat)
    geom2_pos = geom2.pos
    geom2_size = geom2.size
    margin = geom2.margin
    mesh_vert, vertadr = geom2.vert, geom2.vertadr

    if tag == CASE_FROZEN:
        dist0, x1w, x2w = collision_gjk_bwd.replay_frozen(
            prism, (contact_case & CASE_NEG_BIT) != 0, geom1_pos, geom1_mat, geom2_pos, geom2_mat
        )
        return dist0, 0.5 * (x1w + x2w), make_frame(x1w - x2w if dist0 <= 0.0 else x2w - x1w)

    hfield_mat_t = wp.transpose(geom1_mat)
    local_pos = hfield_mat_t @ (geom2_pos - geom1_pos)
    local_mat = hfield_mat_t @ geom2_mat
    shape_margin = margin
    if tag == CASE_SIDE:
        p = local_pos + float(feature[0]) * geom2_size[1] * local_mat[:, 2]
        p -= wp.vec3(0.0, 0.0, geom2_size[0] + 0.5 * margin)
        a, b, c = top[0], top[1], top[2]
        weights = collision_gjk._tri_affine_coord(a, b, c, p)
        if wp.min(weights) > 0.0:
            q = weights[0] * a + weights[1] * b + weights[2] * c
        else:
            z = wp.where(weights[0] > 0.0, a[2], wp.where(weights[1] > 0.0, b[2], c[2]))
            q = wp.vec3(p[0], p[1], z)
        return -wp.length(q - p), geom1_mat @ (0.5 * (q + p)) + geom1_pos, make_frame(geom1_mat @ wp.normalize(q - p))

    ok = int(0)
    dist = float(0.0)
    x1 = wp.vec3(0.0, 0.0, 0.0)
    x2 = wp.vec3(0.0, 0.0, 0.0)

    if tag == CASE_SUPPORT:
        local_geom = geom2
        local_geom.pos = local_pos
        local_geom.rot = local_mat
        dist, x1, x2, support_normal = _hfield_support_geometry(local_geom, geomtype2, replay, interpolation_offset)
        return _hfield_contact_geometry(
            dist - 0.5 * margin, x1, x2 - 0.5 * margin * support_normal, support_normal, geom1_pos, geom1_mat
        )
    elif tag == CASE_GJK_FEATURE:
        dim = (contact_case >> CASE_DIM_SHIFT) & CASE_DIM_MASK
        normal_f = wp.vec3()
        if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
            axis_f = wp.vec3(local_mat[0, 2], local_mat[1, 2], local_mat[2, 2])
            half_f = wp.where(geomtype2 == GeomType.CAPSULE, geom2_size[1], 0.0)
            ok, dist, x1, x2, normal_f = collision_gjk_bwd.replay_gjk_feature(
                dim,
                contact_case >> CASE_SIGN_SHIFT,
                prism,
                local_pos,
                axis_f,
                geom2_size[0],
                half_f,
                shape_margin,
            )
        else:
            ok, dist, x1, x2, normal_f = collision_gjk_bwd.replay_gjk(
                mesh_vert,
                dim,
                geomtype2,
                feature,
                prism,
                replay.direction,
                local_pos,
                local_mat,
                geom2_size,
                shape_margin,
                vertadr,
            )
        if ok != 0:
            return _hfield_contact_geometry(dist, x1, x2, normal_f, geom1_pos, geom1_mat)
        return 0.0, wp.vec3(), wp.mat33()
    elif tag == CASE_EPA:
        ok, dist, x1, x2 = collision_gjk_bwd.replay_epa(
            mesh_vert,
            geomtype2,
            feature,
            prism,
            replay.direction,
            replay.reference,
            local_pos,
            local_mat,
            geom2_size,
            shape_margin,
            vertadr,
            bool(contact_case & CASE_EPA_RAY_BIT),
            replay.closest_prism,
            replay.closest_direction,
            replay.closest_feature,
        )

    if ok == 0:
        return 0.0, wp.vec3(), wp.mat33()

    normal = x1 - x2 if dist <= 0.0 else x2 - x1
    return _hfield_contact_geometry(dist, x1, x2, normal, geom1_pos, geom1_mat)


@wp.func
def hfield_interpolation_offset(
    # In:
    geom1_pos: wp.vec3,
    geom1_quat: wp.quat,
    geom2: Geom,
    geom2_quat: wp.quat,
    replay: HfieldReplay,
    reference_pos: wp.vec3,
) -> wp.vec3:
    """Cylinder replay roundoff to the forward contact, which is held fixed by differentiation."""
    tag = replay.contact_case & CASE_TAG_MASK
    if tag == CASE_SUPPORT and replay.feature[2] > 0:
        # Retain the forward-selected tangent position and its interpolation derivative.
        _dist, point, _frame = _hfield_replay(
            geom1_pos, geom1_quat, geom2, geom2_quat, GeomType.CYLINDER.value, replay, wp.vec3()
        )
        return wp.transpose(math.quat_to_mat(geom1_quat)) @ (reference_pos - point)
    return wp.vec3()


@wp.func
def hfield_contract(
    # In:
    geom1_pos: wp.vec3,
    geom1_quat: wp.quat,
    geom2: Geom,
    geom2_quat: wp.quat,
    geomtype2: int,
    replay: HfieldReplay,
    pos_bar: wp.vec3,
    dist_bar: float,
    frame_bar: wp.mat33,
    interpolation_offset: wp.vec3,
):
    dist, pos, frame = _hfield_replay(geom1_pos, geom1_quat, geom2, geom2_quat, geomtype2, replay, interpolation_offset)
    phi = wp.dot(pos, pos_bar) + dist * dist_bar
    return phi + wp.ddot(frame, frame_bar)


@event_scope
def hfield_contact_witness(m: Model, d: Data, ctx: CollisionBackwardContext, geomtype: int):
    """Recover heightfield prism features in reusable backward scratch."""
    naconmax = ctx.case.shape[0]
    ctx.probe_count.zero_()

    wp.launch(
        _hfield_witness(geomtype),
        dim=naconmax,
        inputs=[
            m.opt.ccd_tolerance,
            m.geom_type,
            m.geom_dataid,
            m.geom_size,
            m.geom_rbound,
            m.geom_gap,
            m.geom_margin,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_graphadr,
            m.mesh_hullvertadr,
            m.mesh_vert,
            m.mesh_graph,
            m.mesh_hullblk,
            m.mesh_hulledge_vert,
            m.mesh_hulledge_id,
            m.mesh_polynum,
            m.mesh_polyadr,
            m.mesh_polynormal,
            m.mesh_polyvertadr,
            m.mesh_polyvertnum,
            m.mesh_polyvert,
            m.mesh_polymapadr,
            m.mesh_polymapnum,
            m.mesh_polymap,
            m.hfield_size,
            m.hfield_nrow,
            m.hfield_ncol,
            m.hfield_adr,
            m.hfield_data,
            m.pair_geom1,
            m.pair_geom2,
            m.pair_gap,
            m.mesh_graphvert,
            d.geom_xpos,
            d.geom_xquat,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.includemargin,
            d.contact.geom,
            d.contact.worldid,
            d.nacon,
            ctx.epa_vert,
            ctx.epa_vert_index,
            ctx.epa_face,
            ctx.epa_pr,
            ctx.epa_norm2,
            ctx.epa_horizon,
            ctx.probe_count,
            ctx.gjk_iterations,
            ctx.epa_iterations,
        ],
        outputs=[
            ctx.overflow,
            ctx.case,
            ctx.prism,
            ctx.top,
            ctx.feature,
            ctx.direction,
            ctx.reference,
            ctx.closest_prism,
            ctx.closest_direction,
            ctx.closest_feature,
        ],
        block_dim=m.block_dim.convex_ccd,
    )
