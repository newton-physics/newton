# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for tendon geometry, wrapping and passive forces."""

import warp as wp
from mujoco_warp._src import math, util_misc
from mujoco_warp._src.types import MJ_MAXVAL, MJ_MINVAL, Data, DisableBit, IntegratorType, Model, WrapType
from mujoco_warp._src.warp_util import cache_kernel

from . import math_bwd, smooth_bwd, util_bwd
from .types_bwd import BackwardContext

# Tendon gradients from multiple paths accumulate with unordered atomics.
wp.set_module_options({"enable_backward": True})


@wp.func
def _wrap_inside(
    # In:
    end: wp.vec4,
    radius: float,
) -> tuple[float, wp.vec2, wp.vec2, bool]:
    """2D inside wrap.

    Args:
      end: Two 2D points.
      radius: Circle radius.

    Returns:
      0.0 if wrap else -1.0, pair of 2D wrap points, whether the Newton solve converged.
    """
    # algorithm parameters
    maxiter = int(20)
    tolerance = float(1.0e-6)

    end0 = wp.vec2(end[0], end[1])
    end1 = wp.vec2(end[2], end[3])

    # constants
    len0 = wp.norm_l2(end0)
    len1 = wp.norm_l2(end1)
    dif = end1 - end0
    dd = wp.dot(dif, dif)

    # either point inside circle or circle too small: no wrap
    if (len0 <= radius) or (len1 <= radius) or (radius < MJ_MINVAL) or (len0 < MJ_MINVAL) or (len1 < MJ_MINVAL):
        return -1.0, wp.vec2(MJ_MAXVAL), wp.vec2(MJ_MAXVAL), False

    # segment-circle intersection: no wrap
    if dd > MJ_MINVAL:
        # find nearest point on line segment to origin: d0 + a * dif
        a = -wp.dot(dif, end0) / dd

        # in segment
        if (a > 0.0) and (a < 1.0):
            tmp = end0 + a * dif
            if wp.norm_l2(tmp) <= radius:
                return -1.0, wp.vec2(MJ_MAXVAL), wp.vec2(MJ_MAXVAL), False

    # prepare default in case of numerical failure: average
    pnt = 0.5 * (end0 + end1)
    pnt, _ = math.normalize_with_norm(pnt)
    pnt *= radius

    # compute function parameters: asin(A * z) + asin(B * z) - 2 * asin(z) + G = 0
    A = math.safe_div(radius, len0)
    B = math.safe_div(radius, len1)
    sq_A = A * A
    sq_B = B * B
    cosG = math.safe_div(len0 * len0 + len1 * len1 - dd, 2.0 * len0 * len1)
    if cosG < -1.0 + MJ_MINVAL:
        return -1.0, pnt, pnt, False
    elif cosG > 1.0 - MJ_MINVAL:
        return 0.0, pnt, pnt, False
    G = wp.acos(cosG)

    # init: Newton on phi = asin(z) instead of z
    phi = float(wp.static(0.5 * wp.pi))
    z = float(1.0)
    asin_Az = wp.asin(A)
    asin_Bz = wp.asin(B)
    f = asin_Az + asin_Bz - wp.pi + G

    # make sure init is not on the other side
    if f > 0.0:
        return 0.0, pnt, pnt, False

    # Newton method
    iter = int(0)

    while (iter < maxiter) and (wp.abs(f) > tolerance):
        # derivative with respect to phi
        sq_z = z * z
        df = (
            wp.cos(phi)
            * (A / wp.max(MJ_MINVAL, wp.sqrt(1.0 - sq_z * sq_A)) + B / wp.max(MJ_MINVAL, wp.sqrt(1.0 - sq_z * sq_B)))
            - 2.0
        )

        # check sign; SHOULD NOT OCCUR
        if df > -MJ_MINVAL:
            return 0.0, pnt, pnt, False

        # new point
        phi1 = phi - math.safe_div(f, df)

        # make sure we are moving to the left; SHOULD NOT OCCUR
        if phi1 > phi:
            return 0.0, pnt, pnt, False

        # update solution
        phi = phi1
        z = wp.sin(phi)
        asin_Az = wp.asin(A * z)
        asin_Bz = wp.asin(B * z)
        f = asin_Az + asin_Bz - 2.0 * phi + G

        # exit if positive: SHOULD NOT OCCUR
        if f > tolerance:
            return 0.0, pnt, pnt, False

        iter += 1

    # check convergence
    if iter >= maxiter:
        return 0.0, pnt, pnt, False

    # finalize: rotation by ang from vec = a or b, depending on cross(a, b) sign
    if end[0] * end[3] - end[1] * end[2] > 0.0:
        vec = end0
        ang = phi - asin_Az
    else:
        vec = end1
        ang = phi - asin_Bz

    vec, _ = math.normalize_with_norm(vec)
    pnt = wp.vec2(
        radius * (wp.cos(ang) * vec[0] - wp.sin(ang) * vec[1]),
        radius * (wp.sin(ang) * vec[0] + wp.cos(ang) * vec[1]),
    )

    return 0.0, pnt, pnt, True


@wp.func
def wrap_inside(end: wp.vec4, radius: float) -> tuple[float, wp.vec2, wp.vec2]:
    """Returns the inside wrap and its two contact points."""
    length, pnt0, pnt1, _ = _wrap_inside(end, radius)
    return length, pnt0, pnt1


@wp.func_grad(wrap_inside)
def _wrap_inside_vjp(end: wp.vec4, radius: float, length_bar: float, point0_bar: wp.vec2, point1_bar: wp.vec2):
    # At p = r*u(theta) the tangential components of the two segment directions cancel.
    # Differentiate this stationarity condition at the converged angle.
    length, point, _, converged = _wrap_inside(end, radius)
    if length < 0.0:
        return
    a, b = wp.vec2(end[0], end[1]), wp.vec2(end[2], end[3])
    u = point / radius
    t = wp.vec2(-u[1], u[0])
    da, la = math.normalize_with_norm(point - a)
    db, lb = math.normalize_with_norm(point - b)
    ha = (t - da * wp.dot(da, t)) / wp.max(la, MJ_MINVAL)
    hb = (t - db * wp.dot(db, t)) / wp.max(lb, MJ_MINVAL)
    curvature = radius * wp.dot(t, ha + hb) - wp.dot(u, da + db)
    point_bar = point0_bar + point1_bar
    if not converged:
        # The forward numerical fallback is the normalized mean of the endpoints.
        mean, norm = math.normalize_with_norm(a + b)
        grad = radius * (point_bar - mean * wp.dot(mean, point_bar)) / wp.max(norm, MJ_MINVAL)
        wp.adjoint[end] += wp.vec4(grad[0], grad[1], grad[0], grad[1])
        wp.adjoint[radius] += wp.dot(mean, point_bar)
    else:
        theta_bar = radius * wp.dot(t, point_bar) / curvature
        ga, gb = theta_bar * ha, theta_bar * hb
        wp.adjoint[end] += wp.vec4(ga[0], ga[1], gb[0], gb[1])
        wp.adjoint[radius] += wp.dot(u, point_bar) - theta_bar * wp.dot(u, ha + hb)


@wp.func
def _wrap(
    x0: wp.vec3, x1: wp.vec3, pos: wp.vec3, mat: wp.mat33, radius: float, geomtype: int, side: wp.vec3
) -> tuple[float, wp.vec3, wp.vec3]:
    """Wrap tendons around spheres and cylinders.

    Args:
      x0: 3D endpoint.
      x1: 3D endpoint.
      pos: Position of geom.
      mat: Orientation of geom.
      radius: Geom radius.
      geomtype: Wrap type (mjtWrap).
      side: 3D position for sidesite, no side point: wp.vec3(MJ_MAXVAL).

    Returns:
      Length of circular wrap else -1.0 if no wrap, pair of 3D wrap points.
    """
    # check object type
    if geomtype != WrapType.SPHERE and geomtype != WrapType.CYLINDER:
        return MJ_MAXVAL, wp.vec3(MJ_MAXVAL), wp.vec3(MJ_MAXVAL)

    # map sites to wrap object's local frame
    matT = wp.transpose(mat)
    p0 = matT @ (x0 - pos)
    p1 = matT @ (x1 - pos)

    # too close to origin: return
    if (wp.norm_l2(p0) < MJ_MINVAL) or (wp.norm_l2(p1) < MJ_MINVAL):
        return -1.0, wp.vec3(MJ_MAXVAL), wp.vec3(MJ_MAXVAL)

    # construct 2D frame for circle wrap
    if geomtype == WrapType.SPHERE:
        # 1st axis = p0
        axis0, _ = math.normalize_with_norm(p0)

        # normal to p0-0-p1 plane = cross(p0, p1)
        normal = wp.cross(p0, p1)
        normal, nrm = math.normalize_with_norm(normal)

        # if (p0, p1) parallel: different normal
        if nrm < MJ_MINVAL:
            # find max component of axis0
            axis0_abs = wp.abs(axis0)
            i = int(0)
            if (axis0_abs[1] > axis0_abs[0]) and (axis0_abs[1] > axis0_abs[2]):
                i = 1
            if (axis0_abs[2] > axis0_abs[0]) and (axis0_abs[2] > axis0_abs[1]):
                i = 2

            # init second axis: 0 at i; 1 elsewhere
            axis1 = wp.vec3(1.0)
            axis1[i] = 0.0

            # recompute normal
            normal = wp.cross(axis0, axis1)
            normal, _ = math.normalize_with_norm(normal)

        # 2nd axis = cross(normal, p0)
        axis1 = wp.cross(normal, axis0)
        axis1, _ = math.normalize_with_norm(axis1)
    else:  # WrapType.CYLINDER
        # 1st axis = x
        axis0 = wp.vec3(1.0, 0.0, 0.0)

        # 2nd axis = y
        axis1 = wp.vec3(0.0, 1.0, 0.0)

    # project points in 2D frame: p => end
    end = wp.vec4(
        wp.dot(p0, axis0),
        wp.dot(p0, axis1),
        wp.dot(p1, axis0),
        wp.dot(p1, axis1),
    )

    # handle sidesite
    valid_side = wp.norm_l2(side) < MJ_MAXVAL

    if valid_side:
        # side point: apply same projection as x0, x1
        sidepnt = matT @ (side - pos)

        # side point: project and rescale
        sidepnt_proj = wp.vec2(
            wp.dot(sidepnt, axis0),
            wp.dot(sidepnt, axis1),
        )

        sidepnt_proj, sidenrm = math.normalize_with_norm(sidepnt_proj)
        if sidenrm < MJ_MINVAL:
            sidepnt_proj = wp.vec2(1.0, 0.0)
        sidepnt_proj *= radius
    else:
        sidepnt_proj = wp.vec2(MJ_MAXVAL)

    # apply inside wrap
    if valid_side and wp.norm_l2(sidepnt) < radius:
        wlen, pnt0, pnt1 = wrap_inside(end, radius)
    else:  # apply circle wrap
        wlen, pnt0, pnt1 = util_misc.wrap_circle(end, sidepnt_proj, radius)

    # no wrap: return
    if wlen < 0.0:
        return -1.0, wp.vec3(MJ_MAXVAL), wp.vec3(MJ_MAXVAL)

    # reconstruct 3D points in local frame: res
    res0 = axis0 * pnt0[0] + axis1 * pnt0[1]
    res1 = axis0 * pnt1[0] + axis1 * pnt1[1]

    # cylinder: correct along z
    if geomtype == WrapType.CYLINDER:
        # set vertical coordinates
        L0 = wp.sqrt((p0[0] - res0[0]) * (p0[0] - res0[0]) + (p0[1] - res0[1]) * (p0[1] - res0[1]))
        L1 = wp.sqrt((p1[0] - res1[0]) * (p1[0] - res1[0]) + (p1[1] - res1[1]) * (p1[1] - res1[1]))
        res0[2] = p0[2] + (p1[2] - p0[2]) * math.safe_div(L0, L0 + wlen + L1)
        res1[2] = p0[2] + (p1[2] - p0[2]) * math.safe_div(L0 + wlen, L0 + wlen + L1)

        # An inside wrap can enter and leave the cylinder at the same point.
        height = wp.abs(res1[2] - res0[2])
        wlen = math.safe_sqrt(wlen * wlen + height * height)

    # map back to global frame: wpnt
    wpnt0 = mat @ res0 + pos
    wpnt1 = mat @ res1 + pos

    return wlen, wpnt0, wpnt1


@wp.func
def _wrap_contract(
    # In:
    a: wp.vec3,
    b: wp.vec3,
    pos: wp.vec3,
    quat: wp.quat,
    radius: float,
    kind: int,
    side: wp.vec3,
    length_bar: float,
    point0_bar: wp.vec3,
    point1_bar: wp.vec3,
):
    length, point0, point1 = _wrap(a, b, pos, math.quat_to_mat(quat), radius, kind, side)
    return length_bar * length + wp.dot(point0_bar, point0) + wp.dot(point1_bar, point1)


@wp.func
def _segment_contract(
    # In:
    a: wp.vec3,
    b: wp.vec3,
    com0: wp.vec3,
    com1: wp.vec3,
    motion0: wp.spatial_vector,
    motion1: wp.spatial_vector,
    length_bar: float,
):
    direction, length = math.normalize_with_norm(b - a)
    if length < MJ_MINVAL:
        direction = wp.vec3(1.0, 0.0, 0.0)
    v0 = wp.spatial_bottom(motion0) + wp.cross(wp.spatial_top(motion0), a - com0)
    v1 = wp.spatial_bottom(motion1) + wp.cross(wp.spatial_top(motion1), b - com1)
    return length_bar * length + wp.dot(direction, v1 - v0)


@wp.func
def _body_motion(
    # Model:
    dof_bodyid: wp.array[int],
    ten_J_colind: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    jacobian_bar: wp.array2d[float],
    worldid: int,
    body: int,
    start: int,
    count: int,
):
    motion = wp.spatial_vector()
    for k in range(start, start + count):
        dof = ten_J_colind[k]
        ancestor = dof_bodyid[dof]
        if body >= ancestor and body < ancestor + body_subtreenum[ancestor]:
            motion += jacobian_bar[worldid, k] * cdof_in[worldid, dof]
    return motion


@wp.func
def _segment_vjp(
    # Model:
    body_rootid: wp.array[int],
    dof_bodyid: wp.array[int],
    ten_J_colind: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    jacobian_bar: wp.array2d[float],
    worldid: int,
    body0: int,
    body1: int,
    start: int,
    count: int,
    a: wp.vec3,
    b: wp.vec3,
    length_bar: float,
    scale: float,
    # Out:
    adj_com_out: wp.array2d[wp.vec3],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
):
    motion0, motion1 = wp.spatial_vector(), wp.spatial_vector()
    root0 = body_rootid[body0]
    root1 = body_rootid[body1]
    if body0 != body1:
        motion0 = _body_motion(
            dof_bodyid, ten_J_colind, body_subtreenum, cdof_in, jacobian_bar, worldid, body0, start, count
        )
        motion1 = _body_motion(
            dof_bodyid, ten_J_colind, body_subtreenum, cdof_in, jacobian_bar, worldid, body1, start, count
        )
    grads = wp.grad(_segment_contract)(
        a,
        b,
        subtree_com_in[worldid, root0],
        subtree_com_in[worldid, root1],
        scale * motion0,
        scale * motion1,
        scale * length_bar,
    )
    if body0 != body1:
        wp.atomic_add(adj_com_out, worldid, root0, grads[2])
        wp.atomic_add(adj_com_out, worldid, root1, grads[3])
        for k in range(start, start + count):
            dof = ten_J_colind[k]
            ancestor = dof_bodyid[dof]
            value = wp.spatial_vector()
            if body0 >= ancestor and body0 < ancestor + body_subtreenum[ancestor]:
                value += grads[4]
            if body1 >= ancestor and body1 < ancestor + body_subtreenum[ancestor]:
                value += grads[5]
            wp.atomic_add(adj_cdof_out, worldid, dof, scale * jacobian_bar[worldid, k] * value)
    return grads[0], grads[1]


@wp.func
def _point_vjp(
    # Data in:
    xipos_in: wp.array2d[wp.vec3],
    xiquat_in: wp.array2d[wp.quat],
    # In:
    worldid: int,
    body: int,
    point: wp.vec3,
    force: wp.vec3,
    torque: wp.vec3,
    # Out:
    adj_pos_out: wp.array2d[wp.vec3],
    adj_quat_out: wp.array2d[wp.quat],
):
    moment = torque + wp.cross(point - xipos_in[worldid, body], force)
    wp.atomic_add(adj_pos_out, worldid, body, force)
    wp.atomic_add(adj_quat_out, worldid, body, smooth_bwd.mocap_quat_vjp(xiquat_in[worldid, body], moment))


@wp.kernel(enable_backward=False)
def _fixed_vjp(
    # Model:
    jnt_qposadr: wp.array[int],
    wrap_objid: wp.array[int],
    wrap_prm: wp.array2d[float],
    tendon_jnt_adr: wp.array[int],
    wrap_jnt_adr: wp.array[int],
    # In:
    length_bar: wp.array2d[float],
    # Out:
    res_qpos_out: wp.array2d[float],
):
    worldid, element = wp.tid()
    wrap = wrap_jnt_adr[element]
    wp.atomic_add(
        res_qpos_out,
        worldid,
        jnt_qposadr[wrap_objid[wrap]],
        wrap_prm[worldid % wrap_prm.shape[0], wrap] * length_bar[worldid, tendon_jnt_adr[element]],
    )  # kernel_analyzer: ignore[atomic]


@cache_kernel
def _spatial_vjp(wrapped: bool):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        body_rootid: wp.array[int],
        dof_bodyid: wp.array[int],
        geom_bodyid: wp.array[int],
        geom_size: wp.array2d[wp.vec3],
        site_bodyid: wp.array[int],
        tendon_adr: wp.array[int],
        ten_J_rownnz: wp.array[int],
        ten_J_rowadr: wp.array[int],
        ten_J_colind: wp.array[int],
        wrap_type: wp.array[int],
        wrap_objid: wp.array[int],
        wrap_prm: wp.array2d[float],
        body_subtreenum: wp.array[int],
        wrap_pulley_scale: wp.array[float],
        # Data in:
        xipos_in: wp.array2d[wp.vec3],
        xiquat_in: wp.array2d[wp.quat],
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xquat_in: wp.array2d[wp.quat],
        site_xpos_in: wp.array2d[wp.vec3],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        # In:
        wrap_adr: wp.array[int],
        length_bar: wp.array2d[float],
        jacobian_bar: wp.array2d[float],
        # Out:
        adj_pos_out: wp.array2d[wp.vec3],
        adj_quat_out: wp.array2d[wp.quat],
        adj_com_out: wp.array2d[wp.vec3],
        adj_cdof_out: wp.array2d[wp.spatial_vector],
    ):
        worldid, element = wp.tid()
        adr = wrap_adr[element]
        tendon = tendon_adr[element]
        start = ten_J_rowadr[tendon]
        count = ten_J_rownnz[tendon]
        scale = wrap_pulley_scale[adr]
        site0 = wrap_objid[adr - 1] if wp.static(wrapped) else wrap_objid[adr]
        site1 = wrap_objid[adr + 1]
        body0 = site_bodyid[site0]
        body1 = site_bodyid[site1]
        a = site_xpos_in[worldid, site0]
        b = site_xpos_in[worldid, site1]
        lb = length_bar[worldid, tendon]
        length = float(-1.0)
        c0, c1, side, pos = wp.vec3(), wp.vec3(), wp.vec3(MJ_MAXVAL), wp.vec3()
        quat, radius, geom, sideid = wp.quat(), float(0.0), int(0), int(-1)
        if wp.static(wrapped):
            geom = wrap_objid[adr]
            pos = geom_xpos_in[worldid, geom]
            quat = geom_xquat_in[worldid, geom]
            radius = geom_size[worldid % geom_size.shape[0], geom][0]
            sideid = int(wp.round(wrap_prm[worldid % wrap_prm.shape[0], adr]))
            if sideid >= 0:
                side = site_xpos_in[worldid, sideid]
            length, c0, c1 = util_misc.wrap(a, b, pos, math.quat_to_mat(quat), radius, wrap_type[adr], side)
        if length < 0.0:
            ga, gb = _segment_vjp(
                body_rootid,
                dof_bodyid,
                ten_J_colind,
                body_subtreenum,
                subtree_com_in,
                cdof_in,
                jacobian_bar,
                worldid,
                body0,
                body1,
                start,
                count,
                a,
                b,
                lb,
                scale,
                adj_com_out,
                adj_cdof_out,
            )  # kernel_analyzer: ignore[atomic]
        else:
            bodyg = geom_bodyid[geom]
            # At external tangencies the total length is stationary with respect to
            # sliding either wrap point along the surface. Differentiate the length
            # at fixed local wrap points, avoiding cancellation with the arc VJP.
            # Inside wraps use one point and retain the implicit derivative.
            point_seed = lb if length == 0.0 else 0.0
            ga, gc0 = _segment_vjp(
                body_rootid,
                dof_bodyid,
                ten_J_colind,
                body_subtreenum,
                subtree_com_in,
                cdof_in,
                jacobian_bar,
                worldid,
                body0,
                bodyg,
                start,
                count,
                a,
                c0,
                point_seed,
                scale,
                adj_com_out,
                adj_cdof_out,
            )  # kernel_analyzer: ignore[atomic]
            gc1, gb = _segment_vjp(
                body_rootid,
                dof_bodyid,
                ten_J_colind,
                body_subtreenum,
                subtree_com_in,
                cdof_in,
                jacobian_bar,
                worldid,
                bodyg,
                body1,
                start,
                count,
                c1,
                b,
                point_seed,
                scale,
                adj_com_out,
                adj_cdof_out,
            )  # kernel_analyzer: ignore[atomic]
            grads = wp.grad(_wrap_contract)(a, b, pos, quat, radius, wrap_type[adr], side, scale * point_seed, gc0, gc1)
            ga += grads[0]
            gb += grads[1]
            force = grads[2]
            torque = math_bwd.adj_quat_rotation(quat, grads[3])
            if length > 0.0:
                da = (scale * lb) * wp.normalize(a - c0)
                db = (scale * lb) * wp.normalize(b - c1)
                ga += da
                gb += db
                force -= da + db
                torque -= wp.cross(c0 - pos, da) + wp.cross(c1 - pos, db)
            _point_vjp(
                xipos_in,
                xiquat_in,
                worldid,
                bodyg,
                pos,
                force,
                torque,
                adj_pos_out,
                adj_quat_out,
            )  # kernel_analyzer: ignore[atomic]
            if sideid >= 0:
                _point_vjp(
                    xipos_in,
                    xiquat_in,
                    worldid,
                    site_bodyid[sideid],
                    side,
                    grads[6],
                    wp.vec3(),
                    adj_pos_out,
                    adj_quat_out,
                )  # kernel_analyzer: ignore[atomic]
        _point_vjp(
            xipos_in, xiquat_in, worldid, body0, a, ga, wp.vec3(), adj_pos_out, adj_quat_out
        )  # kernel_analyzer: ignore[atomic]
        _point_vjp(
            xipos_in, xiquat_in, worldid, body1, b, gb, wp.vec3(), adj_pos_out, adj_quat_out
        )  # kernel_analyzer: ignore[atomic]

    return kernel


def kinematics_vjp(
    m: Model,
    d: Data,
    length_bar: wp.array | None,
    jacobian_bar: wp.array | None,
    qpos_bar: wp.array,
    bc: BackwardContext,
    *,
    mocap_scale: float = 1.0,
):
    """Propagates tendon cotangents through attachment poses, CDOFs and root COMs."""
    if length_bar is None:
        length_bar = bc.res_ten_length
        length_bar.zero_()
    if jacobian_bar is None:
        jacobian_bar = bc.res_ten_J
        jacobian_bar.zero_()
    wp.launch(
        _fixed_vjp,
        (d.nworld, m.wrap_jnt_adr.size),
        inputs=[
            m.jnt_qposadr,
            m.wrap_objid,
            m.wrap_prm,
            m.tendon_jnt_adr,
            m.wrap_jnt_adr,
            length_bar,
        ],
        outputs=[qpos_bar],
    )
    if not (m.wrap_site_pair_adr.size or m.wrap_geom_adr.size):
        return
    smooth_bwd.clear_kinematic_grads(bc)
    for wrapped, tendon_adr, wrap_adr in (
        (False, m.tendon_site_pair_adr, m.wrap_site_pair_adr),
        (True, m.tendon_geom_adr, m.wrap_geom_adr),
    ):
        wp.launch(
            _spatial_vjp(wrapped),
            (d.nworld, wrap_adr.size),
            inputs=[
                m.body_rootid,
                m.dof_bodyid,
                m.geom_bodyid,
                m.geom_size,
                m.site_bodyid,
                tendon_adr,
                m.ten_J_rownnz,
                m.ten_J_rowadr,
                m.ten_J_colind,
                m.wrap_type,
                m.wrap_objid,
                m.wrap_prm,
                m.body_subtreenum,
                m.wrap_pulley_scale,
                d.xipos,
                d.xiquat,
                d.geom_xpos,
                d.geom_xquat,
                d.site_xpos,
                d.subtree_com,
                d.cdof,
                wrap_adr,
                length_bar,
                jacobian_bar,
            ],
            outputs=[bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof],
        )
    smooth_bwd.kinematics_qpos_vjp(m, d, bc, qpos_bar)
    smooth_bwd.kinematics_mocap_backward(m, d, bc, scale=mocap_scale)


def kinematics_backward(m: Model, d: Data, bc: BackwardContext):
    """Propagates tendon residuals, whose mocap contribution has the implicit-solve minus sign."""
    kinematics_vjp(m, d, bc.res_ten_length, bc.res_ten_J, bc.res_qpos, bc, mocap_scale=-1.0)


@wp.func
def _passive_contract(
    # In:
    length: float,
    velocity: float,
    stiffness: float,
    spoly: wp.vec2,
    damping: float,
    dpoly: wp.vec2,
    spring: wp.vec2,
    flags: int,
    force_bar: float,
    slope_bar: float,
):
    force, slope = float(0.0), float(0.0)
    if not (flags & DisableBit.SPRING):
        displacement = length - wp.clamp(length, spring[0], spring[1])
        force -= displacement * util_misc._poly_force(stiffness, spoly, displacement, 0)
    if not (flags & DisableBit.DAMPER):
        force -= velocity * util_misc._poly_force(damping, dpoly, velocity, 1)
        slope = -util_misc._poly_force_deriv(damping, dpoly, velocity, 1)
    return force_bar * force + slope_bar * slope


@wp.kernel(enable_backward=False)
def _passive_vjp(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    dof_bodyid: wp.array[int],
    tendon_actuatorid: wp.array[int],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    tendon_stiffness: wp.array2d[float],
    tendon_stiffnesspoly: wp.array2d[wp.vec2],
    tendon_damping: wp.array2d[float],
    tendon_dampingpoly: wp.array2d[wp.vec2],
    tendon_lengthspring: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    body_is_free: wp.array[bool],
    M_elemid: wp.array2d[int],
    # Data in:
    qvel_in: wp.array2d[float],
    ten_J_in: wp.array2d[float],
    ten_length_in: wp.array2d[float],
    ten_velocity_in: wp.array2d[float],
    # In:
    lam: wp.array2d[float],
    acceleration: wp.array2d[float],
    y: wp.array2d[float],
    implicitfast: bool,
    # Out:
    res_length_out: wp.array2d[float],
    res_J_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    stiffness_grad_out: wp.array2d[float],
    spoly_grad_out: wp.array2d[wp.vec2],
    damping_grad_out: wp.array2d[float],
    dpoly_grad_out: wp.array2d[wp.vec2],
    spring_grad_out: wp.array2d[wp.vec2],
):
    w, tendon = wp.tid()
    stiffness = tendon_stiffness[w % tendon_stiffness.shape[0], tendon]
    spoly = tendon_stiffnesspoly[w % tendon_stiffnesspoly.shape[0], tendon]
    damping, dpoly = util_misc.tendon_damping_total(
        tendon_actuatorid,
        tendon_damping,
        tendon_dampingpoly,
        actuator_trntype,
        actuator_trnid,
        actuator_damping,
        actuator_dampingpoly,
        actuator_gear,
        w,
        tendon,
    )
    spring_active = stiffness != 0.0 or spoly[0] != 0.0 or spoly[1] != 0.0
    damper_active = damping != 0.0 or dpoly[0] != 0.0 or dpoly[1] != 0.0
    # Zero coefficients can still have nonzero parameter derivatives. Skip a force only
    # when both its value and every requested parameter derivative are absent.
    if stiffness_grad_out or spoly_grad_out or spring_grad_out:
        spring_active = True
    if damping_grad_out or dpoly_grad_out:
        damper_active = True
    spring_active = spring_active and not (opt_disableflags & DisableBit.SPRING)
    damper_active = damper_active and not (opt_disableflags & DisableBit.DAMPER)
    if not (spring_active or damper_active):
        return
    start = ten_J_rowadr[tendon]
    count = ten_J_rownnz[tendon]
    dt = opt_timestep[w % opt_timestep.shape[0]]
    matrix_active = implicitfast and damper_active
    # Sorted columns all on one ancestor chain form a complete mass-matrix block:
    # y^T (J^T J) a = (J y) (J a). Branched tendons retain the masked contraction.
    last_dof = ten_J_colind[start + count - 1] if count else 0
    complete_chain = bool(True)
    moment_y, moment_acceleration = float(0.0), float(0.0)
    force_bar, slope_bar = float(0.0), float(0.0)
    for k in range(start, start + count):
        i = ten_J_colind[k]
        Ji = ten_J_in[w, k]
        force_bar += Ji * lam[w, i]
        if matrix_active:
            complete_chain = complete_chain and util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, last_dof, i)
            moment_y += Ji * y[w, i]
            moment_acceleration += Ji * acceleration[w, i]
    if matrix_active and complete_chain:
        slope_bar = dt * moment_y * moment_acceleration
    elif matrix_active:
        # The forward solve includes full tendon couplings within standalone free-body blocks.
        for k in range(start, start + count):
            i = ten_J_colind[k]
            weighted_moment = dt * y[w, i] * ten_J_in[w, k]
            for l in range(start, start + count):
                j = ten_J_colind[l]
                if util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, i, j):
                    slope_bar += weighted_moment * ten_J_in[w, l] * acceleration[w, j]
    (
        length_grad,
        velocity_grad,
        stiffness_grad,
        spoly_grad,
        damping_grad,
        dpoly_grad,
        spring_grad,
        _flags,
        force,
        force_velocity,
    ) = wp.grad(_passive_contract)(
        ten_length_in[w, tendon],
        ten_velocity_in[w, tendon],
        stiffness,
        spoly,
        damping,
        dpoly,
        tendon_lengthspring[w % tendon_lengthspring.shape[0], tendon],
        opt_disableflags,
        force_bar,
        slope_bar,
    )
    res_length_out[w, tendon] -= length_grad
    matrix_scale = dt * force_velocity
    for k in range(start, start + count):
        i = ten_J_colind[k]
        Ji = ten_J_in[w, k]
        moment_bar = force * lam[w, i] + velocity_grad * qvel_in[w, i]
        if matrix_active and complete_chain:
            moment_bar += matrix_scale * (y[w, i] * moment_acceleration + acceleration[w, i] * moment_y)
        elif matrix_active:
            y_i, acceleration_i = y[w, i], acceleration[w, i]
            for l in range(start, start + count):
                j = ten_J_colind[l]
                if util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, i, j):
                    moment_bar += matrix_scale * ten_J_in[w, l] * (y_i * acceleration[w, j] + y[w, j] * acceleration_i)
        res_J_out[w, k] -= moment_bar
        wp.atomic_add(adj_qvel_out, w, i, velocity_grad * Ji)  # kernel_analyzer: ignore[atomic]
    if stiffness_grad_out:
        wp.atomic_add(
            stiffness_grad_out, w % tendon_stiffness.shape[0], tendon, stiffness_grad
        )  # kernel_analyzer: ignore[atomic]
    if spoly_grad_out:
        wp.atomic_add(
            spoly_grad_out, w % tendon_stiffnesspoly.shape[0], tendon, spoly_grad
        )  # kernel_analyzer: ignore[atomic]
    if damping_grad_out:
        wp.atomic_add(
            damping_grad_out, w % tendon_damping.shape[0], tendon, damping_grad
        )  # kernel_analyzer: ignore[atomic]
    if dpoly_grad_out:
        wp.atomic_add(
            dpoly_grad_out, w % tendon_dampingpoly.shape[0], tendon, dpoly_grad
        )  # kernel_analyzer: ignore[atomic]
    if spring_grad_out:
        wp.atomic_add(
            spring_grad_out, w % tendon_lengthspring.shape[0], tendon, spring_grad
        )  # kernel_analyzer: ignore[atomic]


def forces_backward(m: Model, d: Data, qacc_step: wp.array, bc: BackwardContext):
    """Differentiates forces and the implicit velocity matrix, retaining off-tree force couplings."""
    implicitfast = m.opt.integrator == IntegratorType.IMPLICITFAST
    wp.launch(
        _passive_vjp,
        (d.nworld, m.ntendon),
        inputs=[
            m.opt.timestep,
            m.opt.disableflags,
            m.dof_bodyid,
            m.tendon_actuatorid,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_stiffness,
            m.tendon_stiffnesspoly,
            m.tendon_damping,
            m.tendon_dampingpoly,
            m.tendon_lengthspring,
            m.actuator_trntype,
            m.actuator_trnid,
            m.actuator_damping,
            m.actuator_dampingpoly,
            m.actuator_gear,
            m.body_is_free,
            m.M_elemid,
            d.qvel,
            d.ten_J,
            d.ten_length,
            d.ten_velocity,
            bc.lam,
            qacc_step,
            bc.adj_efc_Ma,
            implicitfast,
        ],
        outputs=[
            bc.res_ten_length,
            bc.res_ten_J,
            bc.adj_qvel,
            m.tendon_stiffness.grad,
            m.tendon_stiffnesspoly.grad,
            m.tendon_damping.grad,
            m.tendon_dampingpoly.grad,
            m.tendon_lengthspring.grad,
        ],
    )
