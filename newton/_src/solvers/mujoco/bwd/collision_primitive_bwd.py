# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for primitive contact geometry."""

import warp as wp
from mujoco_warp._src import collision_primitive_core, math
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.types import MJ_MINVAL, CollisionType, Data, DeterminismType, DisableBit, GeomType, Model
from mujoco_warp._src.warp_util import cache_kernel, event_scope

from . import collision_convex_bwd, collision_flex_bwd, smooth_bwd
from .types_bwd import BackwardContext

wp.set_module_options({"enable_backward": True})


# Match MJ_COLLISION_TABLE order. Commented pairs have no backward rule.
_SUPPORTED_PAIRS = {
    (GeomType.PLANE, GeomType.SPHERE),
    (GeomType.PLANE, GeomType.CAPSULE),
    (GeomType.PLANE, GeomType.ELLIPSOID),
    (GeomType.PLANE, GeomType.CYLINDER),
    (GeomType.PLANE, GeomType.BOX),
    (GeomType.PLANE, GeomType.MESH),
    (GeomType.HFIELD, GeomType.SPHERE),
    (GeomType.HFIELD, GeomType.CAPSULE),
    (GeomType.HFIELD, GeomType.ELLIPSOID),
    (GeomType.HFIELD, GeomType.CYLINDER),
    (GeomType.HFIELD, GeomType.BOX),
    # (GeomType.HFIELD, GeomType.MESH),
    (GeomType.SPHERE, GeomType.SPHERE),
    (GeomType.SPHERE, GeomType.CAPSULE),
    (GeomType.SPHERE, GeomType.ELLIPSOID),
    (GeomType.SPHERE, GeomType.CYLINDER),
    (GeomType.SPHERE, GeomType.BOX),
    # (GeomType.SPHERE, GeomType.MESH),
    (GeomType.CAPSULE, GeomType.CAPSULE),
    (GeomType.CAPSULE, GeomType.ELLIPSOID),
    (GeomType.CAPSULE, GeomType.CYLINDER),
    (GeomType.CAPSULE, GeomType.BOX),
    # (GeomType.CAPSULE, GeomType.MESH),
    (GeomType.ELLIPSOID, GeomType.ELLIPSOID),
    (GeomType.ELLIPSOID, GeomType.CYLINDER),
    (GeomType.ELLIPSOID, GeomType.BOX),
    # (GeomType.ELLIPSOID, GeomType.MESH),
    (GeomType.CYLINDER, GeomType.CYLINDER),
    (GeomType.CYLINDER, GeomType.BOX),
    # (GeomType.CYLINDER, GeomType.MESH),
    (GeomType.BOX, GeomType.BOX),
    # (GeomType.BOX, GeomType.MESH),
    # (GeomType.MESH, GeomType.MESH),
}
_UNSUPPORTED_PAIRS = {
    math.upper_trid_index(len(GeomType), first.value, second.value): f"{first.name.lower()}-{second.name.lower()}"
    for first in GeomType
    for second in GeomType
    if first <= second <= GeomType.SDF and (first, second) not in _SUPPORTED_PAIRS
}


def assert_collision_supported(m: Model):
    """Rejects possible contact pairs without a complete pose VJP."""
    if m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT):
        return
    unsupported = [name for index, name in _UNSUPPORTED_PAIRS.items() if m.geom_pair_type_count[index]]
    if unsupported:
        raise NotImplementedError("contact pose gradients are not implemented for: " + ", ".join(unsupported))
    box_pair = math.upper_trid_index(len(GeomType), GeomType.BOX.value, GeomType.BOX.value)
    if m.geom_pair_type_count[box_pair] and not (m.opt.disableflags & DisableBit.NATIVECCD):
        raise NotImplementedError(
            "box-box contact gradients require nativeccd disabled; convex box-box replay is not supported"
        )
    if not (m.opt.disableflags & DisableBit.MULTICCD):
        for first, second in (
            (GeomType.CYLINDER, GeomType.CYLINDER),
            (GeomType.CYLINDER, GeomType.BOX),
        ):
            if m.geom_pair_type_count[math.upper_trid_index(len(GeomType), first.value, second.value)]:
                raise NotImplementedError(
                    f"{first.name.lower()}-{second.name.lower()} contact gradients require multiccd disabled"
                )


@wp.func
def _capsule_box_coordinates(
    # In:
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_half_length: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
    feature: wp.vec3i,
) -> wp.vec2:
    """Recomputes capsule and box-edge coordinates with the closest feature fixed."""
    cltype, clcorner, cledge = feature[0], feature[1], feature[2]
    if cltype < 0:
        return wp.vec2(wp.where(cltype == -3, -1.0, 1.0), 0.0)

    s1 = cltype // 3
    s2 = cltype % 3

    boxmatT = wp.transpose(box_rot)
    pos = boxmatT @ (capsule_pos - box_pos)
    halfaxis = (boxmatT @ capsule_axis) * capsule_half_length
    bx = wp.where(cledge == 0, 0.0, wp.where((clcorner & 1) != 0, box_size[0], -box_size[0]))
    by = wp.where(cledge == 1, 0.0, wp.where((clcorner & 2) != 0, box_size[1], -box_size[1]))
    bz = wp.where(cledge == 2, 0.0, wp.where((clcorner & 4) != 0, box_size[2], -box_size[2]))
    dif = wp.vec3(bx, by, bz) - pos
    sj, dj, hj = box_size[cledge], dif[cledge], halfaxis[cledge]
    u = -sj * dj
    v = wp.dot(halfaxis, dif)
    ma = sj * sj
    mb = -sj * hj
    mc = capsule_half_length * capsule_half_length
    primary = wp.where(s2 == 0, -1.0, 1.0)
    boxcoord = wp.where(s1 == 0, -1.0, 1.0)
    if s2 == 1:
        if s1 == 1:
            idet = math.safe_div(1.0, ma * mc - mb * mb)
            return wp.vec2((ma * v - mb * u) * idet, (mc * u - mb * v) * idet)
        primary = math.safe_div(v - mb * boxcoord, mc)
    if s1 == 1:
        boxcoord = math.safe_div(u - mb * primary, ma)
    return wp.vec2(primary, boxcoord)


@wp.func
def _capsule_box_from_witness(
    # In:
    capsule_pos: wp.vec3,
    capsule_axis: wp.vec3,
    capsule_radius: float,
    capsule_half_length: float,
    box_pos: wp.vec3,
    box_rot: wp.mat33,
    box_size: wp.vec3,
    slot: int,
    feature: wp.vec3i,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Replays one capsule-box contact with the closest feature fixed."""
    if feature[0] == -4:
        return float(0.0), wp.vec3(), wp.vec3()
    capsule_pos, shift, back = collision_primitive_core.capsule_box_shift(
        capsule_pos, capsule_axis, capsule_radius, capsule_half_length, box_pos, box_rot, box_size
    )
    coords = _capsule_box_coordinates(
        capsule_pos, capsule_axis, capsule_half_length, box_pos, box_rot, box_size, feature
    )
    segment = coords[0]
    if slot == 1:
        boxmatT = wp.transpose(box_rot)
        pos = boxmatT @ (capsule_pos - box_pos)
        axis = boxmatT @ capsule_axis
        segment += collision_primitive_core._capsule_box_secondary(
            pos, axis, axis * capsule_half_length, box_size, coords[0], coords[1], feature
        )
    distance, point, normal = collision_primitive_core._capsule_box_contact(
        capsule_pos, capsule_axis, capsule_radius, capsule_half_length, box_pos, box_rot, box_size, segment
    )

    return distance - shift, point - back, normal


@wp.func
def _box_box_from_witness(
    # In:
    box1_pos: wp.vec3,
    box1_rot: wp.mat33,
    box1_size: wp.vec3,
    box2_pos: wp.vec3,
    box2_rot: wp.mat33,
    box2_size: wp.vec3,
    feature: wp.vec3i,
    candidate: int,
) -> tuple[float, wp.vec3, wp.vec3]:
    """Replays one box contact with its separating axis and clipping boundaries fixed."""
    code = feature[0]
    if code < 0:
        return float(0.0), wp.vec3(), wp.vec3()
    rot1_t = wp.transpose(box1_rot)
    rot = rot1_t @ box2_rot
    pos21 = rot1_t @ (box2_pos - box1_pos)
    if code >= 6:
        i, j = (code - 6) // 3, (code - 6) % 3
        d1 = wp.vec3(float(i == 0), float(i == 1), float(i == 2))
        d2 = rot[:, j]
        axis = float(candidate) * wp.normalize(wp.cross(d1, d2))
        c1 = wp.vec3(
            wp.where(i == 0, 0.0, wp.where((feature[1] & 1) != 0, box1_size[0], -box1_size[0])),
            wp.where(i == 1, 0.0, wp.where((feature[1] & 2) != 0, box1_size[1], -box1_size[1])),
            wp.where(i == 2, 0.0, wp.where((feature[1] & 4) != 0, box1_size[2], -box1_size[2])),
        )
        corner2 = wp.vec3(
            wp.where(j == 0, 0.0, wp.where((feature[2] & 1) != 0, box2_size[0], -box2_size[0])),
            wp.where(j == 1, 0.0, wp.where((feature[2] & 2) != 0, box2_size[1], -box2_size[1])),
            wp.where(j == 2, 0.0, wp.where((feature[2] & 4) != 0, box2_size[2], -box2_size[2])),
        )
        c2 = rot @ corner2 + pos21
        e = c2 - c1
        b = d2[i]
        denom = 1.0 - b * b
        d1e, d2e = e[i], wp.dot(d2, e)
        s = float(0.0)
        if denom >= MJ_MINVAL:
            s = (d1e - b * d2e) / denom
        s = wp.clamp(s, -box1_size[i], box1_size[i])
        t = wp.clamp(b * s - d2e, -box2_size[j], box2_size[j])
        s = wp.clamp(d1e + b * t, -box1_size[i], box1_size[i])
        w1, w2 = c1 + s * d1, c2 + t * d2
        return wp.dot(w2 - w1, axis), box1_rot @ (0.5 * (w1 + w2)) + box1_pos, box1_rot @ axis

    ref1 = code < 3
    a = wp.where(ref1, code, code - 3)
    ax, ay = (a + 1) % 3, (a + 2) % 3
    sizeref = wp.where(ref1, box1_size, box2_size)
    sizeinc = wp.where(ref1, box2_size, box1_size)
    posref = wp.where(ref1, box1_pos, box2_pos)
    matref = wp.where(ref1, box1_rot, box2_rot)
    posoi = wp.where(ref1, pos21, wp.transpose(box2_rot) @ (box1_pos - box2_pos))
    rinc = wp.where(ref1, rot, wp.transpose(rot))
    sgn = float(feature[1])
    binc = feature[2] // 2
    tinc = float(2 * (feature[2] % 2) - 1)
    bu, bv = (binc + 1) % 3, (binc + 2) % 3
    cx = wp.vec3(
        posoi[ax] + tinc * sizeinc[binc] * rinc[ax, binc],
        posoi[ay] + tinc * sizeinc[binc] * rinc[ay, binc],
        sgn * (posoi[a] + tinc * sizeinc[binc] * rinc[a, binc]) - sizeref[a],
    )
    du = wp.vec3(sizeinc[bu] * rinc[ax, bu], sizeinc[bu] * rinc[ay, bu], sizeinc[bu] * rinc[a, bu] * sgn)
    dv = wp.vec3(sizeinc[bv] * rinc[ax, bv], sizeinc[bv] * rinc[ay, bv], sizeinc[bv] * rinc[a, bv] * sgn)

    incident = candidate & 15
    if (incident & (incident - 1)) != 0:  # Original incident corner, possibly also on a clip plane.
        corner = int(0)
        for k in range(4):
            if incident == ((1 << k) | (1 << ((k + 3) % 4))):
                corner = k
        su = wp.where(corner == 0 or corner == 3, 1.0, -1.0)
        sv = wp.where(corner < 2, 1.0, -1.0)
        point = cx + su * du + sv * dv
    elif (candidate & 48) != 0 and (candidate & 192) != 0:  # Intersection of two reference boundaries.
        x = wp.where((candidate & 16) != 0, sizeref[ax], -sizeref[ax])
        y = wp.where((candidate & 64) != 0, sizeref[ay], -sizeref[ay])
        det = du[0] * dv[1] - du[1] * dv[0]
        u = ((x - cx[0]) * dv[1] - (y - cx[1]) * dv[0]) / det
        v = (du[0] * (y - cx[1]) - du[1] * (x - cx[0])) / det
        point = wp.vec3(x, y, cx[2] + u * du[2] + v * dv[2])
    else:  # Incident edge intersecting a reference boundary.
        corner = int(0)
        for k in range(4):
            if (incident & (1 << k)) != 0:
                corner = k
        su = wp.where(corner == 0 or corner == 3, 1.0, -1.0)
        sv = wp.where(corner < 2, 1.0, -1.0)
        p = cx + su * du + sv * dv
        next_corner = (corner + 1) % 4
        qu = wp.where(next_corner == 0 or next_corner == 3, 1.0, -1.0)
        qv = wp.where(next_corner < 2, 1.0, -1.0)
        q = cx + qu * du + qv * dv
        coord = wp.where((candidate & 48) != 0, 0, 1)
        sign = wp.where((candidate & (16 | 64)) != 0, 1.0, -1.0)
        limit = wp.where(coord == 0, sizeref[ax], sizeref[ay])
        dp, dq = sign * p[coord] - limit, sign * q[coord] - limit
        t = dp / (dp - dq)
        point = wp.vec3(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2]))

    height = sgn * (sizeref[a] + 0.5 * point[2])
    posc = wp.vec3(
        wp.where(a == 0, height, wp.where(ax == 0, point[0], point[1])),
        wp.where(a == 1, height, wp.where(ax == 1, point[0], point[1])),
        wp.where(a == 2, height, wp.where(ax == 2, point[0], point[1])),
    )
    normal = wp.where(ref1, sgn, -sgn) * wp.vec3(matref[0, a], matref[1, a], matref[2, a])
    return point[2], matref @ posc + posref, normal


@wp.func
def _primitive_witness(
    # In:
    pos0: wp.vec3,
    quat0: wp.quat,
    pos1: wp.vec3,
    quat1: wp.quat,
    size0: wp.vec3,
    size1: wp.vec3,
    type0: int,
    type1: int,
    reference_pos: wp.vec3,
    reference_dist: float,
    reference_frame: wp.mat33,
    margin: float,
) -> tuple[wp.vec3, wp.vec4i]:
    """Recover a primitive's discrete feature before differentiating its contact geometry."""
    point, feature = wp.vec3(), wp.vec4i()
    if type0 == GeomType.PLANE and type1 == GeomType.MESH:
        vertex = reference_pos + 0.5 * reference_dist * reference_frame[0]
        point = wp.transpose(math.quat_to_mat(quat1)) @ (vertex - pos1)
    elif type0 == GeomType.CAPSULE and type1 == GeomType.BOX:
        rot0, rot1 = math.quat_to_mat(quat0), math.quat_to_mat(quat1)
        shifted_pos, _shift, _back = collision_primitive_core.capsule_box_shift(
            pos0, rot0[:, 2], size0[0], size0[1], pos1, rot1, size1
        )
        _, cb_feature = collision_primitive_core.capsule_box_witness(
            shifted_pos, rot0[:, 2], size0[1], pos1, rot1, size1
        )
        feature = wp.vec4i(cb_feature[0], cb_feature[1], cb_feature[2], 0)
    elif type0 == GeomType.BOX and type1 == GeomType.BOX:
        rot0, rot1 = math.quat_to_mat(quat0), math.quat_to_mat(quat1)
        # Reconstructed rotations can round a contact just outside the retained margin.
        scale = wp.max(wp.length(pos1 - pos0), wp.max(wp.length(size0), wp.length(size1)))
        margin = wp.max(margin, reference_dist) + 1.0e-6 * scale
        count, _distances, positions, _normal, candidates, bb_feature = collision_primitive_core.box_box_witness(
            pos0, rot0, size0, pos1, rot1, size1, margin
        )
        if count == 0:
            return point, wp.vec4i(-1, 0, 0, -1)
        # Gap filtering can shift slots; match the retained contact position.
        best, slot = float(wp.inf), int(0)
        for i in range(count):
            error = wp.length_sq(positions[i] - reference_pos)
            if error < best:
                best, slot = error, i
        feature = wp.vec4i(bb_feature[0], bb_feature[1], bb_feature[2], candidates[slot])
    return point, feature


@wp.func
def _primitive_replay(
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
    point: wp.vec3,
    feature: wp.vec4i,
) -> tuple[float, wp.vec3, wp.mat33]:
    """Evaluates primitive contact geometry with the primal slot and features fixed."""
    p0, p1, s0, s1 = pos0, pos1, size0, size1
    m0, m1 = math.quat_to_mat(quat0), math.quat_to_mat(quat1)
    if type0 == GeomType.PLANE:
        geom = Geom()
        geom.pos = p1
        geom.rot = m1
        geom.size = s1
        n0 = m0[:, 2]
        return collision_convex_bwd.plane_replay(n0, p0, geom, type1, slot, point)
    dist, pos, frame = float(0.0), wp.vec3(), wp.mat33()
    if type0 == GeomType.SPHERE and type1 == GeomType.SPHERE:
        dist, pos, n = collision_primitive_core.sphere_sphere(p0, s0[0], p1, s1[0], m0[:, 2], m1[:, 2])
        frame = math.make_frame(n)
    elif type0 == GeomType.SPHERE and type1 == GeomType.BOX:
        dist, pos, n = collision_primitive_core.sphere_box(p0, s0[0], p1, m1, s1)
        frame = math.make_frame(n)
    elif type0 == GeomType.SPHERE and type1 == GeomType.CAPSULE:
        axis = m1[:, 2]  # capsule local z-axis
        dist, pos, n = collision_primitive_core.sphere_capsule(p0, m0[:, 2], s0[0], p1, axis, s1[0], s1[1])
        frame = math.make_frame(n)
    elif type0 == GeomType.SPHERE and type1 == GeomType.CYLINDER:
        axis = m1[:, 2]  # cylinder local z-axis
        dist, pos, n = collision_primitive_core.sphere_cylinder(p0, m0[:, 2], s0[0], p1, axis, s1[0], s1[1])
        frame = math.make_frame(n)
    elif type0 == GeomType.CAPSULE and type1 == GeomType.CAPSULE:
        axis0 = m0[:, 2] * s0[1]
        axis1 = m1[:, 2] * s1[1]
        a, b = p0 - axis0, p0 + axis0
        c, e = p1 - axis1, p1 + axis1
        _, weights0, weights1 = collision_primitive_core._segment_weights(a, b, c, e)
        weights = weights0 if slot == 0 else weights1
        # Replay one slot directly to avoid differentiating the forward's output component writes.
        dist, pos, n = collision_primitive_core.sphere_sphere(
            a + weights[0] * (b - a), s0[0], c + weights[1] * (e - c), s1[0], m0[:, 2], m1[:, 2]
        )
        frame = math.make_frame(n)
    elif type0 == GeomType.CAPSULE and type1 == GeomType.BOX:
        axis0 = m0[:, 2]
        cb_dist, cb_pos, cb_n = _capsule_box_from_witness(
            p0, axis0, s0[0], s0[1], p1, m1, s1, slot, wp.vec3i(feature[0], feature[1], feature[2])
        )
        dist = cb_dist
        pos = cb_pos
        frame = math.make_frame(cb_n)
    elif type0 == GeomType.BOX and type1 == GeomType.BOX:
        bb_dist, bb_pos, bb_n = _box_box_from_witness(
            p0, m0, s0, p1, m1, s1, wp.vec3i(feature[0], feature[1], feature[2]), feature[3]
        )
        dist = bb_dist
        pos = bb_pos
        frame = math.make_frame(bb_n)
    return dist, pos, frame


@wp.func
def _primitive_contract(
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
    point: wp.vec3,
    feature: wp.vec4i,
    pos_bar: wp.vec3,
    dist_bar: float,
    frame_bar: wp.mat33,
):
    dist, pos, frame = _primitive_replay(pos0, quat0, pos1, quat1, size0, size1, type0, type1, slot, point, feature)
    phi = wp.dot(pos, pos_bar) + dist * dist_bar
    return phi + wp.ddot(frame, frame_bar)


def primitive_pairs(m: Model) -> tuple:
    """Primitive collision pairs present in this model, in forward dispatch order."""
    return tuple(
        (int(first), int(second))
        for first, second in MJ_COLLISION_TABLE
        if (first, second) in _SUPPORTED_PAIRS
        and m.geom_pair_type_count[math.upper_trid_index(len(GeomType), first.value, second.value)]
    )


@wp.func
def primitive_vjp(
    # In:
    p0: wp.vec3,
    q0: wp.quat,
    p1: wp.vec3,
    q1: wp.quat,
    s0: wp.vec3,
    s1: wp.vec3,
    type0: int,
    type1: int,
    slot: int,
    pos: wp.vec3,
    dist: float,
    frame: wp.mat33,
    margin: float,
    point_bar: wp.vec3,
    dist_bar: float,
    frame_bar: wp.mat33,
):
    """Project contact seeds onto the two poses at the recorded primitive features."""
    point, feature = _primitive_witness(p0, q0, p1, q1, s0, s1, type0, type1, pos, dist, frame, margin)
    grads = wp.grad(_primitive_contract)(
        p0, q0, p1, q1, s0, s1, type0, type1, slot, point, feature, point_bar, dist_bar, frame_bar
    )
    return grads[0], grads[1], grads[2], grads[3]


@cache_kernel
def _narrowphase_vjp(collision_types: tuple, deterministic: bool = False):
    """Gather contact cotangents and differentiate the model's collision paths in one launch."""
    hfield_types = tuple(pair[1] for pair, _ in collision_types if pair[0] == GeomType.HFIELD)
    pairs = tuple(pair for pair, _ in collision_types if pair[0] != GeomType.HFIELD)
    kinds = tuple(kind for pair, kind in collision_types if pair[0] != GeomType.HFIELD)
    contracts = tuple(
        collision_convex_bwd.convex_contract if kind == CollisionType.CONVEX else _primitive_contract for kind in kinds
    )

    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        # A contact contributes to at most two geoms.
        module_options["deterministic_max_records"] = 2

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        geom_type: wp.array[int],
        geom_dataid: wp.array2d[int],
        geom_size: wp.array2d[wp.vec3],
        mesh_vertadr: wp.array[int],
        mesh_vert: wp.array[wp.vec3],
        # Data in:
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xquat_in: wp.array2d[wp.quat],
        contact_dist_in: wp.array[float],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_includemargin_in: wp.array[float],
        contact_geom_in: wp.array[wp.vec2i],
        contact_efc_address_in: wp.array2d[int],
        contact_worldid_in: wp.array[int],
        contact_geomcollisionid_in: wp.array[int],
        nacon_in: wp.array[int],
        # In:
        convex_normal: wp.array[wp.vec3],
        convex_feature: wp.array[wp.vec4i],
        hf_case: wp.array[int],
        hf_prism: wp.array[wp.mat33],
        hf_top: wp.array[wp.mat33],
        hf_feature: wp.array[wp.vec4i],
        hf_direction: wp.array[wp.mat33],
        hf_reference: wp.array[wp.vec3],
        hf_closest_prism: wp.array[wp.mat33],
        hf_closest_direction: wp.array[wp.mat33],
        hf_closest_feature: wp.array[wp.vec4i],
        adj_contact_pos: wp.array[wp.vec3],
        adj_contact_frame: wp.array[wp.mat33],
        res_efc_pos: wp.array2d[float],
        # Out:
        adj_geom_xpos_out: wp.array2d[wp.vec3],
        adj_geom_xquat_out: wp.array2d[wp.quat],
        adj_contact_includemargin_out: wp.array[float],
    ):
        cid = wp.tid()
        if cid >= nacon_in[0]:
            return
        worldid = contact_worldid_in[cid]
        pos_bar = adj_contact_pos[cid] if adj_contact_pos else wp.vec3()
        frame_bar = adj_contact_frame[cid] if adj_contact_frame else wp.mat33()
        efc = contact_efc_address_in[cid, 0]
        dist_bar = float(0.0)
        if efc >= 0:
            dist_bar = res_efc_pos[worldid, efc]
        if dist_bar == 0.0 and pos_bar == wp.vec3() and frame_bar == wp.mat33():
            return
        g0, g1 = contact_geom_in[cid][0], contact_geom_in[cid][1]
        if g0 < 0 or g1 < 0:
            return
        type0, type1 = geom_type[g0], geom_type[g1]
        gw = worldid % geom_size.shape[0]
        p0, p1 = geom_xpos_in[worldid, g0], geom_xpos_in[worldid, g1]
        q0, q1 = geom_xquat_in[worldid, g0], geom_xquat_in[worldid, g1]
        s0, s1 = geom_size[gw, g0], geom_size[gw, g1]

        if wp.static(len(hfield_types) > 0):
            if type0 == GeomType.HFIELD:
                replay = collision_convex_bwd.HfieldReplay()
                replay.contact_case = hf_case[cid]
                if (replay.contact_case & collision_convex_bwd.CASE_TAG_MASK) == collision_convex_bwd.CASE_DEAD:
                    return
                replay.prism = hf_prism[cid]
                replay.top = hf_top[cid]
                replay.feature = hf_feature[cid]
                replay.direction = hf_direction[cid]
                replay.reference = hf_reference[cid]
                if replay.contact_case & collision_convex_bwd.CASE_EPA_RAY_BIT:
                    replay.closest_prism = hf_closest_prism[cid]
                    replay.closest_direction = hf_closest_direction[cid]
                    replay.closest_feature = hf_closest_feature[cid]
                geom1 = Geom()
                geom1.pos = p1
                geom1.size = s1
                geom1.margin = contact_includemargin_in[cid]
                geom1.vert = mesh_vert
                if type1 == GeomType.MESH:
                    dataid = geom_dataid[worldid % geom_dataid.shape[0], g1]
                    if dataid >= 0:
                        geom1.vertadr = mesh_vertadr[dataid]
                for i in range(wp.static(len(hfield_types))):
                    if type1 == wp.static(hfield_types[i]):
                        offset = wp.vec3()
                        if wp.static(hfield_types[i] == GeomType.CYLINDER):
                            offset = collision_convex_bwd.hfield_interpolation_offset(
                                p0, q0, geom1, q1, replay, contact_pos_in[cid]
                            )
                        # Unpack because each static type gets a distinct wp.grad tuple type.
                        dp0, dq0, dgeom1, dq1, _dtype, _dreplay, _dpbar, _ddbar, _dfbar, _doffset = wp.grad(
                            collision_convex_bwd.hfield_contract
                        )(p0, q0, geom1, q1, wp.static(hfield_types[i]), replay, pos_bar, dist_bar, frame_bar, offset)
                        wp.atomic_add(adj_geom_xpos_out, worldid, g0, dp0)  # kernel_analyzer: ignore[atomic]
                        wp.atomic_add(adj_geom_xquat_out, worldid, g0, dq0)  # kernel_analyzer: ignore[atomic]
                        wp.atomic_add(adj_geom_xpos_out, worldid, g1, dgeom1.pos)  # kernel_analyzer: ignore[atomic]
                        wp.atomic_add(adj_geom_xquat_out, worldid, g1, dq1)  # kernel_analyzer: ignore[atomic]
                        if adj_contact_includemargin_out:
                            adj_contact_includemargin_out[cid] += dgeom1.margin
                return

        for i in range(wp.static(len(pairs))):
            if type0 == wp.static(pairs[i][0]) and type1 == wp.static(pairs[i][1]):
                reference = wp.vec3()
                feature = wp.vec4i()
                if wp.static(kinds[i] == CollisionType.CONVEX):
                    reference = convex_normal[cid]
                    feature = convex_feature[cid]
                    if feature[2] < 0:
                        return
                else:
                    reference, feature = _primitive_witness(
                        p0,
                        q0,
                        p1,
                        q1,
                        s0,
                        s1,
                        wp.static(pairs[i][0]),
                        wp.static(pairs[i][1]),
                        contact_pos_in[cid],
                        contact_dist_in[cid],
                        contact_frame_in[cid],
                        contact_includemargin_in[cid],
                    )
                if wp.static(pairs[i] == (GeomType.CAPSULE.value, GeomType.CYLINDER.value)) and feature[2] > 0:
                    dp0, dq0, dp1, dq1, _ds0, _ds1, _dreference, _dfeature, dmargin, _dpbar, _ddbar, _dfbar = wp.grad(
                        collision_convex_bwd.capsule_cylinder_contract
                    )(
                        p0,
                        q0,
                        p1,
                        q1,
                        s0,
                        s1,
                        reference,
                        feature,
                        contact_includemargin_in[cid],
                        pos_bar,
                        dist_bar,
                        frame_bar,
                    )
                    if adj_contact_includemargin_out:
                        adj_contact_includemargin_out[cid] += dmargin
                else:
                    # Unpack because Warp gives each contract's wp.grad result a distinct tuple type.
                    (
                        dp0,
                        dq0,
                        dp1,
                        dq1,
                        _ds0,
                        _ds1,
                        _dt0,
                        _dt1,
                        _dslot,
                        _dreference,
                        _dfeature,
                        _dpbar,
                        _ddbar,
                        _dfbar,
                    ) = wp.grad(wp.static(contracts[i]))(
                        p0,
                        q0,
                        p1,
                        q1,
                        s0,
                        s1,
                        wp.static(pairs[i][0]),
                        wp.static(pairs[i][1]),
                        contact_geomcollisionid_in[cid],
                        reference,
                        feature,
                        pos_bar,
                        dist_bar,
                        frame_bar,
                    )
                wp.atomic_add(adj_geom_xpos_out, worldid, g0, dp0)  # kernel_analyzer: ignore[atomic]
                wp.atomic_add(adj_geom_xquat_out, worldid, g0, dq0)  # kernel_analyzer: ignore[atomic]
                wp.atomic_add(adj_geom_xpos_out, worldid, g1, dp1)  # kernel_analyzer: ignore[atomic]
                wp.atomic_add(adj_geom_xquat_out, worldid, g1, dq1)  # kernel_analyzer: ignore[atomic]
                return

    return kernel


@event_scope
def contact_qpos_vjp(m: Model, d: Data, bc: BackwardContext):
    """Project geometry gradients from contact points, frames and distances onto qpos."""
    # Mirror forward dispatch, including its primitive box-box override.
    collision_table = MJ_COLLISION_TABLE
    if m.opt.disableflags & DisableBit.NATIVECCD:
        collision_table = {**collision_table, (GeomType.BOX, GeomType.BOX): CollisionType.PRIMITIVE}
    collision_types = tuple(
        ((int(type0), int(type1)), int(kind))
        for (type0, type1), kind in collision_table.items()
        if m.geom_pair_type_count[math.upper_trid_index(len(GeomType), type0.value, type1.value)]
    )
    bc.res_geom_xpos.zero_()
    bc.res_geom_xquat.zero_()
    ctx = bc.collision_ctx
    if ctx is not None:
        ctx.overflow.zero_()
        for (type0, type1), kind in collision_types:
            if type0 == GeomType.HFIELD:
                collision_convex_bwd.hfield_contact_witness(m, d, ctx, type1)
            elif kind == CollisionType.CONVEX:
                collision_convex_bwd.convex_contact_witness(m, d, ctx, type0, type1)
    wp.launch(
        _narrowphase_vjp(collision_types, bool(m.opt.deterministic & DeterminismType.ATOMICS)),
        dim=d.contact.pos.shape[0],
        inputs=[
            m.geom_type,
            m.geom_dataid,
            m.geom_size,
            m.mesh_vertadr,
            m.mesh_vert,
            d.geom_xpos,
            d.geom_xquat,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.includemargin,
            d.contact.geom,
            d.contact.efc_address,
            d.contact.worldid,
            d.contact.geomcollisionid,
            d.nacon,
            ctx.normal if ctx else None,
            ctx.contact_feature if ctx else None,
            ctx.case if ctx else None,
            ctx.prism if ctx else None,
            ctx.top if ctx else None,
            ctx.feature if ctx else None,
            ctx.direction if ctx else None,
            ctx.reference if ctx else None,
            ctx.closest_prism if ctx else None,
            ctx.closest_direction if ctx else None,
            ctx.closest_feature if ctx else None,
            bc.adj_contact_pos,
            bc.adj_contact_frame,
            bc.adj_efc_pos,
        ],
        outputs=[bc.res_geom_xpos, bc.res_geom_xquat, d.contact.includemargin.grad],
    )
    if m.nflex:
        collision_flex_bwd.geometry(m, d, bc)
    # For v + omega x (p - com), the COM derivative cancels the origin shift in cdof.
    smooth_bwd.kinematics_qpos_vjp(m, d, bc, bc.res_qpos, contact=True, with_com=False)
