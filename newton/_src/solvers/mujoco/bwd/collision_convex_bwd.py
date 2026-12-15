# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for convex contact geometry."""

import warp as wp
from mujoco_warp._src import collision_gjk, collision_primitive_core, math
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco_warp._src.math import make_frame, upper_trid_index
from mujoco_warp._src.types import (
    MJ_MAX_EPAFACES,
    MJ_MAX_EPAHORIZON,
    MJ_MAXVAL,
    CollisionType,
    Data,
    DisableBit,
    GeomType,
    Model,
    OverflowType,
    mat43,
)
from mujoco_warp._src.warp_util import cache_kernel

from . import collision_gjk_bwd
from .types_bwd import CollisionBackwardContext

wp.set_module_options({"enable_backward": True})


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
    """Return the model's convex pairs, including any box-box CCD."""
    pair_counts = m.geom_pair_type_count
    return tuple(
        pair
        for pair, kind in MJ_COLLISION_TABLE.items()
        if kind == CollisionType.CONVEX
        and pair_counts[upper_trid_index(len(GeomType), pair[0].value, pair[1].value)]
        and not (pair == (GeomType.BOX, GeomType.BOX) and m.opt.disableflags & DisableBit.NATIVECCD)
    )


def create_collision_backward_context(m: Model, d: Data, nprobe: int | None = None) -> CollisionBackwardContext | None:
    """Allocate feature-recovery scratch for convex contacts."""
    pairs = convex_pairs(m)
    if not pairs:
        return None
    naconmax = d.contact.pos.shape[0]
    nconvex = naconmax
    needs_convex_probe = any(not _smooth_convex_pair(first, second) for first, second in pairs)
    gjk_iterations = int(m.opt.ccd_iterations)
    epa_iterations = int(m.opt.ccd_iterations)
    if nprobe is None:
        nprobe = min(naconmax, max(d.naccdmax, 1)) if needs_convex_probe else 0
        if (GeomType.CAPSULE, GeomType.CYLINDER) in pairs and not (m.opt.disableflags & DisableBit.MULTICCD):
            nprobe = naconmax  # Each retained clipped point recovers the pair's feature independently.
    if needs_convex_probe and nprobe < min(naconmax, d.naccdmax):
        raise ValueError("convex feature recovery requires at least min(naconmax, naccdmax) scratch rows")
    return CollisionBackwardContext(
        normal=wp.empty(nconvex, dtype=wp.vec3),
        contact_feature=wp.empty(nconvex, dtype=wp.vec4i),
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
    )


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
