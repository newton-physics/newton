# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for rigid-body kinematics and smooth dynamics."""

import dataclasses
from math import lcm

import numpy as np
import warp as wp
from mujoco_warp._src import derivative, forward, math, smooth, support, util_misc
from mujoco_warp._src.types import (
    MJ_MINVAL,
    BiasType,
    Data,
    DeterminismType,
    DisableBit,
    GainType,
    IntegratorType,
    JointType,
    Model,
    vec10,
)
from mujoco_warp._src.warp_util import cache_kernel, event_scope, tile_sync

from . import math_bwd, util_bwd
from .types_bwd import BackwardContext, ModelInfo

wp.set_module_options({"enable_backward": True})


@wp.func
def joint_quat_vjp(quat: wp.quat, tangent: wp.vec3) -> wp.quat:
    """Lifts a joint-local angular cotangent into quaternion coordinates."""
    norm2 = wp.dot(quat, quat)
    return (2.0 / norm2) * math.quat_mul_axis(quat, tangent) if norm2 > 0.0 else wp.quat()


@wp.func
def _mocap_quat_vjp(quat: wp.quat, torque: wp.vec3) -> wp.quat:
    """Lifts a world angular cotangent through normalization of the wxyz mocap quaternion."""
    norm2 = wp.dot(quat, quat)
    if norm2 > 0.0:
        return (2.0 / norm2) * math.mul_quat(wp.quat(0.0, torque[0], torque[1], torque[2]), quat)
    return wp.quat(0.0, 0.0, 0.0, 0.0)


@wp.func
def _body_wrench(
    # In:
    rotation: wp.quat,
    adj_xpos: wp.array2d[wp.vec3],
    adj_xquat: wp.array2d[wp.quat],
    worldid: int,
    bodyid: int,
) -> wp.spatial_vector:
    """Converts Cartesian position/orientation cotangents to a wrench about the body origin."""
    force, torque = wp.vec3(), wp.vec3()
    if adj_xpos:
        force = adj_xpos[worldid, bodyid]
    if adj_xquat:
        torque = math_bwd.adj_quat_rotation(rotation, adj_xquat[worldid, bodyid])
    return wp.spatial_vector(torque, force)


@cache_kernel
def _kinematics_vjp(nbody: int):
    """Projects joint and mocap subtree wrenches in bounded body chunks."""
    tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_CHUNK)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        njnt: int,
        nsite: int,
        jnt_type: wp.array[int],
        jnt_qposadr: wp.array[int],
        jnt_bodyid: wp.array[int],
        site_bodyid: wp.array[int],
        site_pos: wp.array2d[wp.vec3],
        body_subtreenum: wp.array[int],
        mocap_bodyid: wp.array[int],
        # Data in:
        qpos_in: wp.array2d[float],
        mocap_quat_in: wp.array2d[wp.quat],
        xpos_in: wp.array2d[wp.vec3],
        xquat_in: wp.array2d[wp.quat],
        xanchor_in: wp.array2d[wp.vec3],
        xaxis_in: wp.array2d[wp.vec3],
        # In:
        ninput: int,
        # Out:
        adj_site_xpos_out: wp.array2d[wp.vec3],
        adj_xpos_out: wp.array2d[wp.vec3],
        adj_xquat_out: wp.array2d[wp.quat],
        adj_qpos_out: wp.array2d[float],
        adj_mocap_pos_out: wp.array2d[wp.vec3],
        adj_mocap_quat_out: wp.array2d[wp.quat],
    ):
        worldid, lane = wp.tid()
        # Taping enables pose gradients even for a state-only loss. Check the seeds
        # per world on every graph replay before doing the subtree projections.
        seeded = int(0)
        for body in range(lane, wp.static(nbody), wp.block_dim()):
            if adj_xpos_out and not (adj_xpos_out[worldid, body] == wp.vec3()):
                seeded = 1
            if adj_xquat_out and not (adj_xquat_out[worldid, body] == wp.quat()):
                seeded = 1
        if adj_site_xpos_out:
            for siteid in range(lane, nsite, wp.block_dim()):
                if not (adj_site_xpos_out[worldid, siteid] == wp.vec3()):
                    seeded = 1
        if wp.tile_sum(wp.tile(seeded))[0] == 0:
            return

        site_worldid = worldid % site_pos.shape[0]
        positions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
        wrenches = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        for body_start in range(0, wp.static(nbody), wp.static(tile_size)):
            for start in range(0, wp.static(tile_size), wp.block_dim()):
                body = body_start + start + lane
                position, wrench = wp.vec3(), wp.spatial_vector()
                if body < wp.static(nbody):
                    position = xpos_in[worldid, body]
                    rotation = xquat_in[worldid, body]
                    wrench = _body_wrench(rotation, adj_xpos_out, adj_xquat_out, worldid, body)
                    # The same lane owns this body's pose and its sites.
                    if adj_xpos_out:
                        adj_xpos_out[worldid, body] = wp.vec3()
                    if adj_xquat_out:
                        adj_xquat_out[worldid, body] = wp.quat(0.0, 0.0, 0.0, 0.0)
                    if adj_site_xpos_out:
                        for siteid in range(nsite):
                            if site_bodyid[siteid] == body:
                                pos_bar = adj_site_xpos_out[worldid, siteid]
                                adj_site_xpos_out[worldid, siteid] = wp.vec3()
                                offset = math.rot_vec_quat(site_pos[site_worldid, siteid], rotation)
                                wrench += smooth.transform_force(pos_bar, wp.vec3(), -offset)
                wp.tile_assign(positions, wp.tile(position, preserve_type=True), offset=(start,))
                wp.tile_assign(wrenches, wp.tile(wrench, preserve_type=True), offset=(start,))

            for inputid in range(lane, ninput, wp.block_dim()):
                if inputid < njnt:
                    bodyid = jnt_bodyid[inputid]
                    origin = xanchor_in[worldid, inputid]
                else:
                    bodyid = mocap_bodyid[inputid - njnt]
                    origin = xpos_in[worldid, bodyid]
                subtree_end = wp.min(bodyid + body_subtreenum[bodyid], body_start + wp.static(tile_size))
                force, torque = wp.vec3(), wp.vec3()
                for child in range(wp.max(bodyid, body_start), subtree_end):
                    position = positions[child - body_start]
                    wrench = wrenches[child - body_start]
                    child_force = wp.spatial_bottom(wrench)
                    force += child_force
                    shifted = smooth.transform_force(child_force, wp.spatial_top(wrench), origin - position)
                    torque += wp.spatial_top(shifted)
                if inputid < njnt:
                    qposadr = jnt_qposadr[inputid]
                    jnttype = jnt_type[inputid]
                    if jnttype == JointType.FREE or jnttype == JointType.BALL:
                        if jnttype == JointType.FREE:
                            for i in range(3):
                                value = force[i]
                                adj_qpos_out[worldid, qposadr + i] = adj_qpos_out[worldid, qposadr + i] + value
                            qposadr += 3
                        torque_local = math.rot_vec_quat(torque, math.quat_inv(xquat_in[worldid, bodyid]))
                        qpos_quat = wp.quat(
                            qpos_in[worldid, qposadr],
                            qpos_in[worldid, qposadr + 1],
                            qpos_in[worldid, qposadr + 2],
                            qpos_in[worldid, qposadr + 3],
                        )
                        quat_grad = joint_quat_vjp(qpos_quat, torque_local)
                        for i in range(4):
                            value = quat_grad[i]
                            adj_qpos_out[worldid, qposadr + i] = adj_qpos_out[worldid, qposadr + i] + value
                    else:
                        value = wp.dot(xaxis_in[worldid, inputid], torque)
                        if jnttype == JointType.SLIDE:
                            value = wp.dot(xaxis_in[worldid, inputid], force)
                        adj_qpos_out[worldid, qposadr] = adj_qpos_out[worldid, qposadr] + value
                else:
                    mocapid = inputid - njnt
                    quat_grad = _mocap_quat_vjp(mocap_quat_in[worldid, mocapid], torque)
                    adj_mocap_pos_out[worldid, mocapid] = adj_mocap_pos_out[worldid, mocapid] + force
                    adj_mocap_quat_out[worldid, mocapid] = adj_mocap_quat_out[worldid, mocapid] + quat_grad
            if wp.static(nbody > tile_size):
                # Synchronize readers before the next chunk overwrites shared storage.
                tile_sync()

    return kernel


@event_scope
def kinematics_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data):
    """Maps kinematic output gradients to qpos and mocap inputs."""
    mocap_grad = d_in.mocap_pos.grad is not None or d_in.mocap_quat.grad is not None
    ninput = m.njnt + (m.nmocap if mocap_grad else 0)
    block_dim = util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_CHUNK)
    wp.launch_tiled(
        _kinematics_vjp(m.nbody),
        dim=d_bwd.nworld,
        block_dim=block_dim,
        inputs=[
            m.njnt,
            m.nsite,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_bodyid,
            m.site_bodyid,
            m.site_pos,
            m.body_subtreenum,
            m.mocap_bodyid,
            d_bwd.qpos,
            d_bwd.mocap_quat,
            d_bwd.xpos,
            d_bwd.xquat,
            d_bwd.xanchor,
            d_bwd.xaxis,
            ninput,
        ],
        outputs=[
            d_out.site_xpos.grad,
            d_out.xpos.grad,
            d_out.xquat.grad,
            d_in.qpos.grad,
            d_in.mocap_pos.grad,
            d_in.mocap_quat.grad,
        ],
    )


@wp.kernel
def _kinematics_mocap_vjp(
    # Model:
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_geomnum: wp.array[int],
    body_geomadr: wp.array[int],
    body_subtreenum: wp.array[int],
    mocap_bodyid: wp.array[int],
    # Data in:
    mocap_pos_in: wp.array2d[wp.vec3],
    mocap_quat_in: wp.array2d[wp.quat],
    xipos_in: wp.array2d[wp.vec3],
    xiquat_in: wp.array2d[wp.quat],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    adj_xipos: wp.array2d[wp.vec3],
    adj_xiquat: wp.array2d[wp.quat],
    adj_geom_xpos: wp.array2d[wp.vec3],
    adj_geom_xquat: wp.array2d[wp.quat],
    adj_subtree_com: wp.array2d[wp.vec3],
    adj_cdof: wp.array2d[wp.spatial_vector],
    scale: float,
    # Out:
    adj_mocap_pos_out: wp.array2d[wp.vec3],
    adj_mocap_quat_out: wp.array2d[wp.quat],
):
    w, mocapid = wp.tid()
    root = mocap_bodyid[mocapid]
    end = root + body_subtreenum[root]
    origin = mocap_pos_in[w, mocapid]
    force, torque = wp.vec3(), wp.vec3()
    for body in range(root, end):
        if adj_xipos:
            pos_bar = adj_xipos[w, body]
            force += pos_bar
            torque += wp.cross(xipos_in[w, body] - origin, pos_bar)
            torque += math_bwd.adj_quat_rotation(xiquat_in[w, body], adj_xiquat[w, body])
        if adj_subtree_com:
            pos_bar = adj_subtree_com[w, body]
            force += pos_bar
            torque += wp.cross(subtree_com_in[w, body] - origin, pos_bar)
    if adj_geom_xpos:
        for body in range(root, end):
            start = body_geomadr[body]
            for geom in range(start, start + body_geomnum[body]):
                pos_bar = adj_geom_xpos[w, geom]
                force += pos_bar
                torque += wp.cross(geom_xpos_in[w, geom] - origin, pos_bar)
                torque += math_bwd.adj_quat_rotation(geom_xquat_in[w, geom], adj_geom_xquat[w, geom])
    if adj_cdof:
        for body in range(root, end):
            start = body_dofadr[body]
            for dof in range(start, start + body_dofnum[body]):
                value, cdof_bar = cdof_in[w, dof], adj_cdof[w, dof]
                torque += wp.cross(wp.spatial_top(value), wp.spatial_top(cdof_bar))
                torque += wp.cross(wp.spatial_bottom(value), wp.spatial_bottom(cdof_bar))
    adj_mocap_pos_out[w, mocapid] += scale * force
    adj_mocap_quat_out[w, mocapid] += scale * _mocap_quat_vjp(mocap_quat_in[w, mocapid], torque)


def kinematics_mocap_backward(
    m: Model, d_bwd: Data, bc: BackwardContext, *, contact: bool = False, scale: float = -1.0
):
    """Accumulates kinematic cotangents from contact and smooth dynamics into mocap inputs."""
    wp.launch(
        _kinematics_mocap_vjp,
        dim=(d_bwd.nworld, m.nmocap),
        inputs=[
            m.body_dofnum,
            m.body_dofadr,
            m.body_geomnum,
            m.body_geomadr,
            m.body_subtreenum,
            m.mocap_bodyid,
            d_bwd.mocap_pos,
            d_bwd.mocap_quat,
            d_bwd.xipos,
            d_bwd.xiquat,
            d_bwd.geom_xpos,
            d_bwd.geom_xquat,
            d_bwd.subtree_com,
            d_bwd.cdof,
            bc.adj_xipos if not contact else None,
            bc.adj_xiquat if not contact else None,
            bc.res_geom_xpos if contact else None,
            bc.res_geom_xquat if contact else None,
            bc.adj_subtree_com,
            bc.adj_cdof,
            scale,
        ],
        outputs=[bc.adj_mocap_pos, bc.adj_mocap_quat],
    )


@wp.func
def _subtree_range(adr: wp.array[int], num: wp.array[int], body: int, count: int):
    """Return the contiguous DOF or geom range, skipping empty bodies at either end."""
    first = body
    last = body + count - 1
    while first < last and num[first] == 0:
        first += 1
    while last > first and num[last] == 0:
        last -= 1
    return adr[first], adr[last] + num[last]


@wp.kernel
def _build_ceff(
    # Model:
    body_rootid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    adj_cdof: wp.array2d[wp.spatial_vector],
    adj_subtree_com: wp.array2d[wp.vec3],
    # Out:
    ceff_out: wp.array2d[wp.vec3],
):
    w, b = wp.tid()
    if b == 0 or body_rootid[b] != b:
        return
    # A fixed root can contain several independently moving trees.
    begin, end = _subtree_range(body_dofadr, body_dofnum, b, body_subtreenum[b])
    origin = wp.vec3()
    for offset in range(end - begin):
        i = end - 1 - offset
        origin += wp.cross(wp.spatial_top(cdof_in[w, i]), wp.spatial_bottom(adj_cdof[w, i]))
    ceff_out[w, b] = adj_subtree_com[w, b] - origin


@wp.kernel
def dof_to_qpos(
    # Model:
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    # In:
    adj_dof: wp.array2d[float],
    # Out:
    adj_qpos_out: wp.array2d[float],
):
    w, j = wp.tid()
    jnttype = jnt_type[j]
    qadr = jnt_qposadr[j]
    dadr = jnt_dofadr[j]
    if jnttype == JointType.FREE or jnttype == JointType.BALL:
        if jnttype == JointType.FREE:
            adj_qpos_out[w, qadr + 0] += adj_dof[w, dadr + 0]
            adj_qpos_out[w, qadr + 1] += adj_dof[w, dadr + 1]
            adj_qpos_out[w, qadr + 2] += adj_dof[w, dadr + 2]
            qadr += 3
            dadr += 3
        q = wp.quat(qpos_in[w, qadr + 0], qpos_in[w, qadr + 1], qpos_in[w, qadr + 2], qpos_in[w, qadr + 3])
        grad = wp.vec3(adj_dof[w, dadr + 0], adj_dof[w, dadr + 1], adj_dof[w, dadr + 2])
        q_bar = joint_quat_vjp(q, grad)
        adj_qpos_out[w, qadr + 0] += q_bar[0]
        adj_qpos_out[w, qadr + 1] += q_bar[1]
        adj_qpos_out[w, qadr + 2] += q_bar[2]
        adj_qpos_out[w, qadr + 3] += q_bar[3]
    else:
        adj_qpos_out[w, qadr] += adj_dof[w, dadr]


@cache_kernel
def _kinematics_qpos_vjp(nbody: int, contact: bool, with_com: bool, translation_invariant: bool):
    """Shares body wrenches across joint projections in bounded chunks."""
    tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_BLOCK)
    # RNE is invariant to translation of the entire tree. Rotate about its COM to
    # avoid subtracting large translation terms in the free joint's rotation VJP.
    rotate_about_com = translation_invariant and not with_com

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        njnt: int,
        body_rootid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        body_geomnum: wp.array[int],
        body_geomadr: wp.array[int],
        body_mass: wp.array2d[float],
        body_subtreemass: wp.array2d[float],
        jnt_type: wp.array[int],
        jnt_qposadr: wp.array[int],
        jnt_dofadr: wp.array[int],
        jnt_bodyid: wp.array[int],
        dof_jntid: wp.array[int],
        geom_pos: wp.array2d[wp.vec3],
        body_subtreenum: wp.array[int],
        # Data in:
        qpos_in: wp.array2d[float],
        xquat_in: wp.array2d[wp.quat],
        xipos_in: wp.array2d[wp.vec3],
        xanchor_in: wp.array2d[wp.vec3],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        # In:
        pose_xpos_in: wp.array2d[wp.vec3],
        pose_xquat_in: wp.array2d[wp.quat],
        adj_pos: wp.array2d[wp.vec3],
        adj_quat: wp.array2d[wp.quat],
        adj_cdof: wp.array2d[wp.spatial_vector],
        adj_com: wp.array2d[wp.vec3],
        ceff: wp.array2d[wp.vec3],
        # Out:
        adj_dof_out: wp.array2d[float],
        adj_qpos_out: wp.array2d[float],
    ):
        w, lane = wp.tid()
        positions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
        poses = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        motions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        # Preserve per-term free-root rotation contractions instead of cancelling summed wrenches.
        root_poses = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
        root_motions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
        if wp.static(with_com):
            coms = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
            root_coms = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")

        for body_start in range(0, wp.static(nbody), wp.static(tile_size)):
            for start in range(0, wp.static(tile_size), wp.block_dim()):
                body = body_start + start + lane
                position = wp.vec3()
                pose, motion, com = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
                root_pose, root_motion, root_com = wp.vec3(), wp.vec3(), wp.vec3()
                if body > 0 and body < wp.static(nbody):
                    position = xipos_in[w, body]
                    root = body_rootid[body]
                    origin = subtree_com_in[w, root]
                    root_dadr = body_dofadr[root]
                    root_joint = int(0)
                    free_root = False
                    if root_dadr >= 0 and body_dofnum[root] > 0:
                        root_joint = dof_jntid[root_dadr]
                        free_root = jnt_type[root_joint] == JointType.FREE
                    first, count = body, int(1)
                    if wp.static(contact):
                        first = body_geomadr[body]
                        count = body_geomnum[body]
                    for item in range(first, first + count):
                        force = adj_pos[w, item]
                        quat_bar = adj_quat[w, item]
                        if force == wp.vec3() and quat_bar == wp.quat():
                            continue
                        point = pose_xpos_in[w, item]
                        torque = math_bwd.adj_quat_rotation(pose_xquat_in[w, item], quat_bar)
                        pose += smooth.transform_force(force, torque, position - point)
                        if free_root:
                            local_point = wp.vec3()
                            if wp.static(contact):
                                local_point = geom_pos[w % geom_pos.shape[0], item]
                            for axis in range(3):
                                s = cdof_in[w, root_dadr + 3 + axis]
                                jacp = util_bwd.jac_dof_pos(
                                    wp.spatial_bottom(s),
                                    wp.spatial_top(s),
                                    point,
                                    origin if wp.static(rotate_about_com) else xanchor_in[w, root_joint],
                                    xquat_in[w, body],
                                    local_point,
                                    wp.static(contact) and body == root,
                                )
                                root_pose[axis] += wp.dot(jacp, force) + wp.dot(wp.spatial_top(s), torque)
                    first = body_dofadr[body]
                    for dof in range(first, first + body_dofnum[body]):
                        joint = dof_jntid[dof]
                        if jnt_type[joint] == JointType.FREE and dof - jnt_dofadr[joint] < 3:
                            continue
                        motion += math.motion_cross_force(cdof_in[w, dof], adj_cdof[w, dof])
                        if free_root:
                            for axis in range(3):
                                s = cdof_in[w, root_dadr + 3 + axis]
                                if wp.static(rotate_about_com):
                                    s = wp.spatial_vector(wp.spatial_top(s), wp.vec3())
                                root_motion[axis] += wp.dot(adj_cdof[w, dof], math.motion_cross(s, cdof_in[w, dof]))
                    if wp.static(with_com):
                        mass = body_subtreemass[w % body_subtreemass.shape[0], root]
                        weight = float(0.0)
                        if mass < MJ_MINVAL:
                            weight = 1.0 if body == root else 0.0
                        else:
                            weight = body_mass[w % body_mass.shape[0], body] / mass
                        force = weight * ceff[w, root]
                        com = smooth.transform_force(force, wp.vec3(), origin - position)
                        if free_root:
                            for axis in range(3):
                                s = cdof_in[w, root_dadr + 3 + axis]
                                jacp = wp.spatial_bottom(s) + wp.cross(wp.spatial_top(s), position - origin)
                                root_com[axis] = weight * wp.dot(jacp, ceff[w, root])
                wp.tile_assign(positions, wp.tile(position, preserve_type=True), offset=(start,))
                wp.tile_assign(poses, wp.tile(pose, preserve_type=True), offset=(start,))
                wp.tile_assign(motions, wp.tile(motion, preserve_type=True), offset=(start,))
                wp.tile_assign(root_poses, wp.tile(root_pose, preserve_type=True), offset=(start,))
                wp.tile_assign(root_motions, wp.tile(root_motion, preserve_type=True), offset=(start,))
                if wp.static(with_com):
                    wp.tile_assign(coms, wp.tile(com, preserve_type=True), offset=(start,))
                    wp.tile_assign(root_coms, wp.tile(root_com, preserve_type=True), offset=(start,))

            for joint in range(lane, njnt, wp.block_dim()):
                body = jnt_bodyid[joint]
                dadr = jnt_dofadr[joint]
                jnttype = jnt_type[joint]
                pose_sum, motion_sum, com_sum = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
                root_pose_sum, root_motion_sum, root_com_sum = wp.vec3(), wp.vec3(), wp.vec3()
                end = wp.min(body + body_subtreenum[body], body_start + wp.static(tile_size))
                if jnttype == JointType.FREE:
                    for child in range(wp.max(body, body_start), end):
                        index = child - body_start
                        root_pose_sum += root_poses[index]
                        root_motion_sum += root_motions[index]
                        if wp.static(with_com):
                            root_com_sum += root_coms[index]
                else:
                    anchor = xanchor_in[w, joint]
                    for child in range(wp.max(body, body_start), end):
                        index = child - body_start
                        wrench = poses[index]
                        force = wp.spatial_bottom(wrench)
                        pose_sum += smooth.transform_force(force, wp.spatial_top(wrench), anchor - positions[index])
                        if wp.static(with_com):
                            com_sum += coms[index]
                        if child > body:
                            motion_sum += motions[index]
                if jnttype != JointType.FREE and body >= body_start and body < body_start + wp.static(tile_size):
                    first = body_dofadr[body]
                    for dof in range(first, first + body_dofnum[body]):
                        other_joint = dof_jntid[dof]
                        if jnt_type[other_joint] == JointType.FREE and dof - jnt_dofadr[other_joint] < 3:
                            continue
                        coupled = other_joint == joint and (jnttype == JointType.FREE or jnttype == JointType.BALL)
                        if dadr < dof or coupled:
                            motion_sum += math.motion_cross_force(cdof_in[w, dof], adj_cdof[w, dof])
                if jnttype == JointType.FREE:
                    dadr += 3
                count = 3 if jnttype == JointType.FREE or jnttype == JointType.BALL else 1
                for axis in range(count):
                    if jnttype == JointType.FREE:
                        value = root_pose_sum[axis] + root_motion_sum[axis] + root_com_sum[axis]
                    else:
                        s = cdof_in[w, dadr + axis]
                        pose_value = wp.dot(wp.spatial_top(s), wp.spatial_top(pose_sum))
                        if jnttype == JointType.SLIDE:
                            pose_value = wp.dot(wp.spatial_bottom(s), wp.spatial_bottom(pose_sum))
                        value = pose_value + wp.dot(s, motion_sum) + wp.dot(s, com_sum)
                    if body_start > 0:
                        value += adj_dof_out[w, dadr + axis]
                    adj_dof_out[w, dadr + axis] = value
            if wp.static(nbody > tile_size):
                # Synchronize readers before the next chunk overwrites shared storage.
                tile_sync()

        for joint in range(lane, njnt, wp.block_dim()):
            jnttype = jnt_type[joint]
            qadr = jnt_qposadr[joint]
            dadr = jnt_dofadr[joint]
            if jnttype == JointType.FREE:
                body = jnt_bodyid[joint]
                translation, translation_error = wp.vec3(), wp.vec3()
                mass_sum, mass_error = float(0.0), float(0.0)
                # Sum the subtree's geoms in their original order with compensated addition.
                if wp.static(contact):
                    begin, end = _subtree_range(body_geomadr, body_geomnum, body, body_subtreenum[body])
                    for item in range(begin, end):
                        addend = adj_pos[w, item] - translation_error
                        total = translation + addend
                        translation_error = (total - translation) - addend
                        translation = total
                if wp.static(with_com and not translation_invariant):
                    for child in range(body, body + body_subtreenum[body]):
                        if wp.static(not contact):
                            translation += adj_pos[w, child]
                        mass_addend = body_mass[w % body_mass.shape[0], child] - mass_error
                        mass_total = mass_sum + mass_addend
                        mass_error = (mass_total - mass_sum) - mass_addend
                        mass_sum = mass_total
                if wp.static(not translation_invariant):
                    translation += adj_com[w, body]
                if wp.static(with_com and not translation_invariant):
                    mass = body_subtreemass[w % body_subtreemass.shape[0], body]
                    if mass >= MJ_MINVAL:
                        translation += ((mass_sum - mass) / mass) * ceff[w, body]
                for axis in range(3):
                    adj_dof_out[w, dadr + axis] = translation[axis]
                    adj_qpos_out[w, qadr + axis] += translation[axis]
                qadr += 3
                dadr += 3
            if jnttype == JointType.FREE or jnttype == JointType.BALL:
                q = wp.quat(qpos_in[w, qadr], qpos_in[w, qadr + 1], qpos_in[w, qadr + 2], qpos_in[w, qadr + 3])
                tangent = wp.vec3(adj_dof_out[w, dadr], adj_dof_out[w, dadr + 1], adj_dof_out[w, dadr + 2])
                quat_grad = joint_quat_vjp(q, tangent)
                for axis in range(4):
                    adj_qpos_out[w, qadr + axis] += quat_grad[axis]
            else:
                adj_qpos_out[w, qadr] += adj_dof_out[w, dadr]

    return kernel


def kinematics_qpos_vjp(
    m: Model,
    d: Data,
    bc: BackwardContext,
    *,
    contact: bool = False,
    with_com: bool = True,
    translation_invariant: bool = False,
):
    """Project pose and motion axis gradients into the position residual.

    Contacts use geom poses. Inverse dynamics uses inertial frames and has no
    free translation derivative. Skip the COM reduction when its contribution
    cancels the change of origin in the motion axes.
    """
    adj_pos = bc.res_geom_xpos if contact else bc.adj_xipos
    adj_quat = bc.res_geom_xquat if contact else bc.adj_xiquat
    ceff = bc.ceff if with_com else None
    adj_com = bc.adj_subtree_com if with_com or not translation_invariant else None
    if with_com:
        wp.launch(
            _build_ceff,
            dim=(d.nworld, m.nbody),
            inputs=[m.body_rootid, m.body_dofnum, m.body_dofadr, m.body_subtreenum, d.cdof, bc.adj_cdof, adj_com],
            outputs=[ceff],
        )
    wp.launch_tiled(
        _kinematics_qpos_vjp(m.nbody, contact, with_com, translation_invariant),
        dim=d.nworld,
        inputs=[
            m.njnt,
            m.body_rootid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_geomnum,
            m.body_geomadr,
            m.body_mass,
            m.body_subtreemass,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_bodyid,
            m.dof_jntid,
            m.geom_pos,
            m.body_subtreenum,
            d.qpos,
            d.xquat,
            d.xipos,
            d.xanchor,
            d.subtree_com,
            d.cdof,
            d.geom_xpos if contact else d.xipos,
            d.geom_xquat if contact else d.xiquat,
            adj_pos,
            adj_quat,
            bc.adj_cdof,
            adj_com,
            ceff,
        ],
        outputs=[bc.kinematic_res_dof, bc.res_qpos],
        block_dim=util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK),
    )


@cache_kernel
def _xfrc_kinematics_vjp(nv: int, deterministic: bool = False):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        # A body wrench reaches every DOF on its path to the root.
        module_options["deterministic_max_records"] = nv

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        body_rootid: wp.array[int],
        body_weldid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        dof_parentid: wp.array[int],
        # Data in:
        xfrc_applied_in: wp.array2d[wp.spatial_vector],
        xipos_in: wp.array2d[wp.vec3],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        # In:
        lam: wp.array2d[float],
        # Out:
        adj_xipos_out: wp.array2d[wp.vec3],
        adj_subtree_com_out: wp.array2d[wp.vec3],
        adj_cdof_out: wp.array2d[wp.spatial_vector],
    ):
        worldid, bodyid = wp.tid()
        wrench = xfrc_applied_in[worldid, bodyid]
        if wrench == wp.spatial_vector():
            return
        weldid = body_weldid[bodyid]
        dofnum = body_dofnum[weldid]
        if dofnum == 0:
            return

        # As in xfrc_accumulate, only loaded bodies need to visit their ancestor DOFs.
        rootid = body_rootid[bodyid]
        offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, rootid]
        force = wp.spatial_top(wrench)
        torque = wp.spatial_bottom(wrench) + wp.cross(offset, force)
        offset_bar = wp.vec3()
        dofid = body_dofadr[weldid] + dofnum - 1
        while dofid >= 0:
            qfrc_bar = -lam[worldid, dofid]
            offset_bar += qfrc_bar * wp.cross(force, wp.spatial_top(cdof_in[worldid, dofid]))
            cdof_bar = wp.spatial_vector(qfrc_bar * torque, qfrc_bar * force)
            wp.atomic_add(adj_cdof_out, worldid, dofid, cdof_bar)
            dofid = dof_parentid[dofid]
        adj_xipos_out[worldid, bodyid] = adj_xipos_out[worldid, bodyid] + offset_bar
        if adj_subtree_com_out:
            wp.atomic_sub(adj_subtree_com_out, worldid, rootid, offset_bar)

    return kernel


def _xfrc_kinematics_backward(m: Model, d: Data, bc: BackwardContext, *, store_com: bool):
    """Accumulates the kinematic VJP of -lam.T @ J(q).T @ xfrc_applied."""
    det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    wp.launch(
        _xfrc_kinematics_vjp(m.nv if det_atomics else 0, det_atomics),
        dim=(d.nworld, m.nbody),
        inputs=[
            m.body_rootid,
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.dof_parentid,
            d.xfrc_applied,
            d.xipos,
            d.subtree_com,
            d.cdof,
            bc.lam,
        ],
        outputs=[bc.adj_xipos, bc.adj_subtree_com if store_com else None, bc.adj_cdof],
    )


@wp.func
def _rne_body_force(ci: vec10, cv: wp.spatial_vector, ca: wp.spatial_vector) -> wp.spatial_vector:
    """Computes a body's spatial force from its inertia, velocity, and acceleration."""
    return math.inert_vec(ci, ca) + math.motion_cross_force(cv, math.inert_vec(ci, cv))


@wp.func
def _rne_force_contract(ci: vec10, cv: wp.spatial_vector, ca: wp.spatial_vector, force_bar: wp.spatial_vector):
    return wp.dot(_rne_body_force(ci, cv, ca), force_bar)


@wp.func
def _rne_contract(
    # In:
    ci: vec10,
    cv: wp.spatial_vector,
    ca: wp.spatial_vector,
    mass_ca: wp.spatial_vector,
    force_bar: wp.spatial_vector,
    mass_force_bar: wp.spatial_vector,
):
    """One body's contribution to lambda.T @ RNE - adj_efc_Ma.T @ M @ qacc_delta."""
    return wp.dot(_rne_body_force(ci, cv, ca), force_bar) + wp.dot(math.inert_vec(ci, mass_ca), mass_force_bar)


def rne_indices(m: Model, info: ModelInfo, joint_type: np.ndarray) -> ModelInfo:
    """Assign one lane per joint axis and group bodies sharing a rigid motion."""
    if not m.body_parentid.device.is_cuda:
        return info
    # A free joint folds its translation into its three rotation lanes.
    size = m.nv - 3 * int(np.count_nonzero(joint_type == JointType.FREE))
    if not size or size > 128:
        return info
    joint_count = m.body_jntnum.numpy()
    ball = joint_type == JointType.BALL
    if np.any(ball & (joint_count[m.jnt_bodyid.numpy()] > 1)):
        return info

    lanes = 1 << (size - 1).bit_length()
    parent = m.body_parentid.numpy()
    weld = m.body_weldid.numpy()
    subtreenum = m.body_subtreenum.numpy()
    qposadr = m.jnt_qposadr.numpy()
    dofadr = m.jnt_dofadr.numpy()
    jointadr = m.body_jntadr.numpy()

    # Each lane follows the previous axis. The last lane of a body owns
    # its complete motion, including all the joints on that body.
    owner = np.full(m.nbody, -1, dtype=np.int32)
    axes = np.zeros((lanes, 4), dtype=np.int32)
    axes[:, 1:] = -1
    previous = np.full(lanes, -1, dtype=np.int32)
    lane = 0
    for body in np.flatnonzero(joint_count):
        prev = owner[weld[parent[body]]]
        for j in range(jointadr[body], jointadr[body] + joint_count[body]):
            offset = 3 if joint_type[j] == JointType.FREE else 0
            rotation = bool(offset or ball[j])
            for i in range(3 if rotation else 1):
                axes[lane] = body, dofadr[j] + offset + i, qposadr[j] + offset, i if rotation else -1
                previous[lane] = prev
                prev = lane
                lane += 1
        owner[body] = prev

    # Descendant axes are contiguous. Skip this body's own lanes, then
    # append the next partial sum in each round until the subtree is covered.
    bodies = axes[:size, 0]
    cursor = np.searchsorted(bodies, bodies, side="right")
    end = np.searchsorted(bodies, bodies + subtreenum[bodies])
    rounds = []
    completed = np.zeros(lanes, dtype=np.int32)
    shared_rounds = 0
    while np.any(cursor < end):
        source = np.full(lanes, -1, dtype=np.int32)
        active = np.flatnonzero(cursor < end)
        source[active] = owner[bodies[cursor[active]]]
        rounds.append(source)
        # Track the last update another lane will need. After that round,
        # a parent can finish adding its children in registers.
        shared_rounds = max(shared_rounds, int(completed[source[active]].max()))
        completed[active] += 1
        cursor[active] = cursor[source[active]]

    # World-fixed bodies contribute no joint force. A moving weld group
    # shares its axes but keeps a separate inertia and wrench for each body.
    device = m.body_parentid.device
    moving = np.flatnonzero(weld)
    weldadr, weldid = None, None
    if np.any(weld[moving] != moving):
        ids = moving[np.argsort(weld[moving], kind="stable")]
        counts = np.bincount(weld[ids], minlength=m.nbody)
        # When a world fills a warp, one large weld group can leave most lanes
        # idle. Use body tiles if one lane would process over half a full tile
        # and over half the model's bodies by itself.
        if lanes >= 32 and 2 * counts.max() > max(m.nbody, smooth.WORLD_SUM_BLOCK):
            return info
        weldadr = wp.array(np.cumsum(np.r_[0, counts], dtype=np.int32), device=device)
        weldid = wp.array(ids.astype(np.int32), device=device)

    return dataclasses.replace(
        info,
        rne_axis=wp.array(axes, dtype=wp.vec4i, device=device),
        rne_parent=wp.array(previous, device=device),
        rne_reduction=wp.array(np.asarray(rounds, dtype=np.int32).reshape((-1, lanes)), device=device),
        rne_shared_rounds=shared_rounds,
        rne_weldadr=weldadr,
        rne_weldid=weldid,
        rne_has_ball=bool(np.any(ball)),
        rne_multi=bool(np.any(joint_count > 1)),
    )


def use_fused_rne(m: Model, info: ModelInfo | None) -> bool:
    """Whether RNE can project directly onto joint axes without mocap pose buffers."""
    return info is not None and info.rne_axis is not None and not m.nmocap


def inertial_parameters(m: Model) -> tuple[wp.array, ...]:
    """Model fields differentiated through the body's spatial inertia and inertial frame."""
    return m.body_mass, m.body_inertia, m.body_ipos, m.body_iquat


@wp.func
def _translation(values: wp.array2d[float], worldid: int, start: int):
    return wp.spatial_vector(
        wp.vec3(), wp.vec3(values[worldid, start], values[worldid, start + 1], values[worldid, start + 2])
    )


@wp.func
def _axis_vjp(
    # In:
    axis: wp.spatial_vector,
    axis_dot: wp.spatial_vector,
    velocity: wp.spatial_vector,
    parent_velocity: wp.spatial_vector,
    parent_acc: wp.spatial_vector,
    parent_lam: wp.spatial_vector,
    parent_rhs: wp.spatial_vector,
    parent_delta: wp.spatial_vector,
    acc_bar: wp.spatial_vector,
    force: wp.spatial_vector,
    mass_force: wp.spatial_vector,
    delta_bar: wp.spatial_vector,
    velocity_bar: wp.vec3,
    torque: wp.vec3,
    rotating: bool,
) -> tuple[float, float]:
    """Project subtree derivatives on the joint's motion subspace.

    In a frame attached to this joint the subtree is fixed. Moving the joint
    transforms the incoming spatial vectors by the inverse motion. For
    instance the acceleration variation is parent_acc x S + parent_velocity x Sdot.
    Quaternion axes also rotate together, so the velocity variation uses the
    velocity after the joint.
    """
    spin = math.motion_cross(velocity, axis) if rotating else axis_dot
    dv = wp.dot(wp.spatial_top(axis), velocity_bar) + wp.dot(axis_dot + spin, acc_bar)
    dq = wp.dot(wp.spatial_top(axis_dot), velocity_bar) + wp.dot(wp.spatial_top(axis), torque)
    dq += wp.dot(math.motion_cross(parent_acc, axis) + math.motion_cross(parent_velocity, axis_dot), acc_bar)
    dq += wp.dot(math.motion_cross(parent_lam, axis), force)
    dq -= wp.dot(math.motion_cross(parent_rhs, axis), mass_force)
    dq += wp.dot(math.motion_cross(parent_delta, axis), delta_bar)
    return dq, dv


@cache_kernel
def _rne_vjp_fused(
    lanes: int,
    has_ball: bool,
    rounds: int,
    shared_rounds: int,
    welded: bool,
    multi: bool,
    store_body_grads: bool,
    compact: bool = False,
):
    """Reverse Newton-Euler dynamics, integration mass and external loads together.

    Each lane forms its body's motion from the ancestor axes and projects
    the accumulated forces onto its joint. Small models share a warp across
    worlds, with disjoint ranges in the shared tiles.
    """
    block = max(32, lanes)

    @wp.kernel(module="unique", enable_backward=False, grid_stride=False, **util_bwd.register_limit(128))
    def kernel(
        # Model:
        opt_gravity: wp.array[wp.vec3],
        body_parentid: wp.array[int],
        body_rootid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        body_ipos: wp.array2d[wp.vec3],
        body_iquat: wp.array2d[wp.quat],
        body_mass: wp.array2d[float],
        body_inertia: wp.array2d[wp.vec3],
        body_gravcomp: wp.array2d[float],
        # Data in:
        qpos_in: wp.array2d[float],
        qvel_in: wp.array2d[float],
        xfrc_applied_in: wp.array2d[wp.spatial_vector],
        qacc_in: wp.array2d[float],
        xpos_in: wp.array2d[wp.vec3],
        xquat_in: wp.array2d[wp.quat],
        xipos_in: wp.array2d[wp.vec3],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        cinert_in: wp.array2d[vec10],
        cvel_in: wp.array2d[wp.spatial_vector],
        # In:
        axes: wp.array[wp.vec4i],
        parent: wp.array[int],
        reduction: wp.array2d[int],
        weldadr: wp.array[int],
        weldid: wp.array[int],
        lam: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        delta: wp.array2d[float],
        # Out:
        adj_qpos_out: wp.array2d[float],
        adj_qvel_out: wp.array2d[float],
        adj_qfrc_applied_out: wp.array2d[float],
        adj_xfrc_applied_out: wp.array2d[wp.spatial_vector],
        adj_cinert_out: wp.array2d[vec10],
        adj_cfrc_body_out: wp.array2d[wp.spatial_vector],
    ):
        batch, tid = wp.tid()
        lane = tid % wp.static(lanes)
        base = tid - lane
        world = batch * wp.static(block // lanes) + tid // wp.static(lanes)
        # Threads past the last world still participate in all tile operations.
        valid = world < qpos_in.shape[0]
        worldid = wp.min(world, qpos_in.shape[0] - 1)
        entry = axes[lane]
        bodyid, dofid, qposadr, axis = entry[0], wp.max(entry[1], 0), entry[2], entry[3]
        live = valid and entry[1] >= 0
        owner = tid + 2 - axis if axis >= 0 else tid
        free = axis >= 0 and body_dofnum[bodyid] == 6
        # As in com_vel, use the velocity immediately before this joint
        # to differentiate its axes. All three rotation axes share it.
        parent_velocity = cvel_in[worldid, body_parentid[bodyid]]
        if free:
            parent_velocity = _translation(qvel_in, worldid, dofid - axis - 3)
        if wp.static(multi):
            if axis < 0 and body_dofnum[bodyid] > 1:
                first = body_dofadr[bodyid]
                owner = tid + first + body_dofnum[bodyid] - 1 - dofid
                for k in range(first, dofid):
                    parent_velocity += cdof_in[worldid, k] * qvel_in[worldid, k]
        S = wp.where(live, cdof_in[worldid, dofid], wp.spatial_vector())
        Sdot = math.motion_cross(parent_velocity, S)

        # Gather each body's acceleration and force cotangent z = sum(S_i * lambda_i).
        # The direct mass term uses the same recursion with qacc_delta and adj_efc_Ma.
        acc = S * qacc_in[worldid, dofid] + Sdot * qvel_in[worldid, dofid]
        z = S * lam[worldid, dofid]
        rhs_bar = S * adj_efc_Ma[worldid, dofid]
        delta_acc = S * delta[worldid, dofid]
        if live and free and axis == 0:
            acc += _translation(qacc_in, worldid, dofid - 3)
            z += _translation(lam, worldid, dofid - 3)
            rhs_bar += _translation(adj_efc_Ma, worldid, dofid - 3)
            delta_acc += _translation(delta, worldid, dofid - 3)
        acc_tile = wp.tile_empty(shape=(block,), dtype=wp.spatial_vector, storage="shared")
        z_tile = wp.tile_empty(shape=(block,), dtype=wp.spatial_vector, storage="shared")
        rhs_tile = wp.tile_empty(shape=(block,), dtype=wp.spatial_vector, storage="shared")
        delta_tile = wp.tile_empty(shape=(block,), dtype=wp.spatial_vector, storage="shared")
        wp.tile_assign(acc_tile, wp.tile(acc, preserve_type=True))
        wp.tile_assign(z_tile, wp.tile(z, preserve_type=True))
        wp.tile_assign(rhs_tile, wp.tile(rhs_bar, preserve_type=True))
        wp.tile_assign(delta_tile, wp.tile(delta_acc, preserve_type=True))
        parent_acc, parent_lam = wp.spatial_vector(), wp.spatial_vector()
        parent_rhs, parent_delta = wp.spatial_vector(), wp.spatial_vector()
        ancestor = parent[lane] if live else -1
        while ancestor >= 0:
            parent_acc += acc_tile[base + ancestor]
            parent_lam += z_tile[base + ancestor]
            parent_rhs += rhs_tile[base + ancestor]
            parent_delta += delta_tile[base + ancestor]
            ancestor = parent[ancestor]
        acc += parent_acc
        z += parent_lam
        rhs_bar += parent_rhs
        delta_acc += parent_delta

        # All three angular axes have the same incoming motion, before rotation.
        cv = cvel_in[worldid, bodyid]
        if free:
            start = dofid - axis - 3
            parent_acc = _translation(qacc_in, worldid, start)
            parent_lam = _translation(lam, worldid, start)
            parent_rhs = _translation(adj_efc_Ma, worldid, start)
            parent_delta = _translation(delta, worldid, start)
        if wp.static(has_ball):
            if axis >= 0 and not free:
                for k in range(owner - 2, tid):
                    parent_acc -= acc_tile[k]
                    parent_lam -= z_tile[k]
                    parent_rhs -= rhs_tile[k]
                    parent_delta -= delta_tile[k]

        # Differentiate the local force contraction at fixed qacc and lambda.
        # Welded bodies share one motion and contribute to the same joint.
        if wp.static(welded):
            begin = weldadr[bodyid]
            limit = weldadr[bodyid + 1] if live else begin
        else:
            begin, limit = 0, 1
        acc_bar, delta_bar = wp.spatial_vector(), wp.spatial_vector()
        force, mass_force = wp.spatial_vector(), wp.spatial_vector()
        velocity_bar, torque = wp.vec3(), wp.vec3()
        for index in range(begin, limit):
            link = weldid[index] if wp.static(welded) else bodyid
            gravity = wp.vec3()
            if opt_gravity:
                gravity = opt_gravity[worldid % opt_gravity.shape[0]]
                if body_gravcomp:
                    gravity *= 1.0 - body_gravcomp[worldid % body_gravcomp.shape[0], link]
            ca = acc - wp.spatial_vector(wp.vec3(), gravity)
            if wp.static(compact):
                # Rotate the principal inertia into the same COM frame as the joint axes.
                q = xquat_in[worldid, link]
                pos = xpos_in[worldid, link] + math.rot_vec_quat(body_ipos[worldid % body_ipos.shape[0], link], q)
                rot = math.mul_quat(q, body_iquat[worldid % body_iquat.shape[0], link])
                mass = body_mass[worldid % body_mass.shape[0], link]
                inertia = body_inertia[worldid % body_inertia.shape[0], link]
                offset = pos - subtree_com_in[worldid, body_rootid[link]]
                ci = smooth.inert_com(mass, inertia, math.quat_to_mat(rot), offset)
            else:
                ci = cinert_in[worldid, link]
            ci_bar, cv_bar, ca_bar, mass_ca_bar, body_force, body_mass_force = wp.grad(_rne_contract)(
                ci, cv, ca, delta_acc, z, -rhs_bar
            )
            acc_bar += ca_bar
            delta_bar += mass_ca_bar
            force += body_force
            mass_force += body_mass_force
            # A common linear velocity cancels from the inertial terms.
            velocity_bar += wp.spatial_top(cv_bar + math.motion_cross_force(cv, ca_bar))
            torque += wp.cross(gravity, wp.spatial_bottom(ca_bar))
            if wp.static(not compact):
                offset = xipos_in[worldid, link] - subtree_com_in[worldid, body_rootid[link]]
            omega = wp.spatial_top(z)
            linear = wp.spatial_bottom(z) + wp.cross(omega, offset)
            if live and tid == owner:
                adj_xfrc_applied_out[worldid, link] += wp.spatial_vector(linear, omega)
                # Only this lane has the complete body motion. Keep the local
                # cotangents before the subtree reduction for the parameter VJPs.
                if wp.static(store_body_grads):
                    adj_cinert_out[worldid, link] = ci_bar
                    adj_cfrc_body_out[worldid, link] = z
            applied = xfrc_applied_in[worldid, link]
            if not (applied == wp.spatial_vector()):
                load = wp.spatial_top(applied)
                tau = wp.spatial_bottom(applied)
                force -= smooth.transform_force(load, tau, -offset)
                torque += wp.cross(load, linear) + wp.cross(tau, omega)

        # Every lane must finish its ancestor reads before any lane reuses
        # the motion tiles for forces. tile_assign synchronizes after writing.
        tile_sync()
        velocity_tile = wp.tile_empty(shape=(block,), dtype=wp.vec3, storage="shared")
        torque_tile = wp.tile_empty(shape=(block,), dtype=wp.vec3, storage="shared")
        wp.tile_assign(acc_tile, wp.tile(acc_bar, preserve_type=True))
        wp.tile_assign(z_tile, wp.tile(force, preserve_type=True))
        wp.tile_assign(rhs_tile, wp.tile(mass_force, preserve_type=True))
        wp.tile_assign(delta_tile, wp.tile(delta_bar, preserve_type=True))
        wp.tile_assign(velocity_tile, wp.tile(velocity_bar, preserve_type=True))
        wp.tile_assign(torque_tile, wp.tile(torque, preserve_type=True))
        if tid != owner:
            acc_bar = acc_tile[owner]
            force = z_tile[owner]
            mass_force = rhs_tile[owner]
            delta_bar = delta_tile[owner]
            velocity_bar = velocity_tile[owner]
            torque = torque_tile[owner]
        # Scatter the body derivatives to ancestor joints by summing over subtrees.
        for r in range(wp.static(rounds)):
            source = reduction[r, lane]
            if source >= 0:
                k = base + source
                acc_bar += acc_tile[k]
                force += z_tile[k]
                mass_force += rhs_tile[k]
                delta_bar += delta_tile[k]
                velocity_bar += velocity_tile[k]
                torque += torque_tile[k]
            if r < wp.static(shared_rounds):
                # A lane may still be reading another warp's previous partial sum.
                tile_sync()
                wp.tile_assign(acc_tile, wp.tile(acc_bar, preserve_type=True))
                wp.tile_assign(z_tile, wp.tile(force, preserve_type=True))
                wp.tile_assign(rhs_tile, wp.tile(mass_force, preserve_type=True))
                wp.tile_assign(delta_tile, wp.tile(delta_bar, preserve_type=True))
                wp.tile_assign(velocity_tile, wp.tile(velocity_bar, preserve_type=True))
                wp.tile_assign(torque_tile, wp.tile(torque, preserve_type=True))

        dq, vel_bar = _axis_vjp(
            S,
            Sdot,
            cv,
            parent_velocity,
            parent_acc,
            parent_lam,
            parent_rhs,
            parent_delta,
            acc_bar,
            force,
            mass_force,
            delta_bar,
            velocity_bar,
            torque,
            axis >= 0,
        )
        if live:
            adj_qvel_out[worldid, dofid] -= vel_bar
            adj_qfrc_applied_out[worldid, dofid] += lam[worldid, dofid]
            if free:
                adj_qfrc_applied_out[worldid, dofid - 3] += lam[worldid, dofid - 3]
            if axis < 0:
                adj_qpos_out[worldid, qposadr] -= dq
        tangent = wp.tile_empty(shape=(block,), dtype=float, storage="shared")
        wp.tile_assign(tangent, wp.tile(dq))
        if live and axis == 0:
            local = wp.vec3(tangent[tid], tangent[tid + 1], tangent[tid + 2])
            rot = wp.quat(
                qpos_in[worldid, qposadr],
                qpos_in[worldid, qposadr + 1],
                qpos_in[worldid, qposadr + 2],
                qpos_in[worldid, qposadr + 3],
            )
            quat_bar = joint_quat_vjp(rot, local)
            for j in range(4):
                adj_qpos_out[worldid, qposadr + j] -= quat_bar[j]

    return kernel


def _rne_backward_fused(m: Model, d_in: Data, d_bwd: Data, bc: BackwardContext, *, compact: bool = False):
    """Apply the fused inverse dynamics VJP in joint coordinates."""
    info = bc.model_info
    flags = m.opt.disableflags
    gravity = None if flags & DisableBit.GRAVITY else m.opt.gravity
    passive = (flags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER)
    lanes = info.rne_axis.size
    block = max(32, lanes)
    worlds_per_block = block // lanes
    wp.launch_tiled(
        _rne_vjp_fused(
            lanes,
            info.rne_has_ball,
            info.rne_reduction.shape[0],
            info.rne_shared_rounds,
            info.rne_weldid is not None,
            info.rne_multi,
            bc.adj_cinert is not None,
            compact and bc.adj_cinert is None,
        ),
        dim=(d_bwd.nworld + worlds_per_block - 1) // worlds_per_block,
        block_dim=block,
        inputs=[
            gravity,
            m.body_parentid,
            m.body_rootid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_ipos,
            m.body_iquat,
            m.body_mass,
            m.body_inertia,
            m.body_gravcomp if passive else None,
            d_bwd.qpos,
            d_bwd.qvel,
            d_bwd.xfrc_applied,
            d_bwd.qacc,
            d_bwd.xpos,
            d_bwd.xquat,
            d_bwd.xipos,
            d_bwd.subtree_com,
            d_bwd.cdof,
            d_bwd.cinert,
            d_bwd.cvel,
            info.rne_axis,
            info.rne_parent,
            info.rne_reduction,
            info.rne_weldadr,
            info.rne_weldid,
            bc.lam,
            bc.adj_efc_Ma,
            bc.qacc_delta,
        ],
        outputs=[
            bc.adj_qpos,
            bc.adj_qvel,
            d_in.qfrc_applied.grad,
            d_in.xfrc_applied.grad,
            bc.adj_cinert,
            bc.adj_cfrc_body,
        ],
    )


@wp.func
def _cinert_contract(mass: float, inertia: wp.vec3, orientation: wp.quat, offset: wp.vec3, cinert_bar: vec10):
    return wp.dot(smooth.inert_com(mass, inertia, math.quat_to_mat(orientation), offset), cinert_bar)


@wp.func
def _rne_body_inputs(
    # Model:
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    cdof_in: wp.array2d[wp.spatial_vector],
    cdof_dot_in: wp.array2d[wp.spatial_vector],
    # In:
    lam: wp.array2d[float],
    adj_efc_Ma: wp.array2d[float],
    qacc_delta: wp.array2d[float],
    with_mass: bool,
    worldid: int,
    bodyid: int,
):
    """Sums DOF contributions to body acceleration and force cotangents, including the mass term."""
    ca, force_bar = wp.spatial_vector(), wp.spatial_vector()
    mass_ca, mass_force_bar = wp.spatial_vector(), wp.spatial_vector()
    start = body_dofadr[bodyid]
    for dofid in range(start, start + body_dofnum[bodyid]):
        S = cdof_in[worldid, dofid]
        ca += cdof_dot_in[worldid, dofid] * qvel_in[worldid, dofid] + S * qacc_in[worldid, dofid]
        force_bar += lam[worldid, dofid] * S
        if with_mass:
            mass_ca += qacc_delta[worldid, dofid] * S
            mass_force_bar -= adj_efc_Ma[worldid, dofid] * S
    return ca, force_bar, mass_ca, mass_force_bar


@cache_kernel
def _rne_vjp(nbody: int, with_mass: bool, store_body_grads: bool, deterministic: bool = False):
    tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_BLOCK)

    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        # Each lane handles at most one body in each tile.
        module_options["deterministic_max_records"] = (nbody + tile_size - 1) // tile_size

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        nv: int,
        opt_gravity: wp.array[wp.vec3],
        body_parentid: wp.array[int],
        body_rootid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        body_mass: wp.array2d[float],
        body_inertia: wp.array2d[wp.vec3],
        body_gravcomp: wp.array2d[float],
        dof_bodyid: wp.array[int],
        body_subtreenum: wp.array[int],
        # Data in:
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        xipos_in: wp.array2d[wp.vec3],
        xiquat_in: wp.array2d[wp.quat],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        cinert_in: wp.array2d[vec10],
        cvel_in: wp.array2d[wp.spatial_vector],
        cdof_dot_in: wp.array2d[wp.spatial_vector],
        # In:
        gravity_enabled: bool,
        lam: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        qacc_delta: wp.array2d[float],
        # Out:
        res_qvel_out: wp.array2d[float],
        adj_cdof_out: wp.array2d[wp.spatial_vector],
        adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
        adj_cvel_out: wp.array2d[wp.spatial_vector],
        adj_xipos_out: wp.array2d[wp.vec3],
        adj_xiquat_out: wp.array2d[wp.quat],
        adj_subtree_com_out: wp.array2d[wp.vec3],
        adj_cinert_out: wp.array2d[vec10],
        adj_cfrc_body_out: wp.array2d[wp.spatial_vector],
    ):
        worldid, lane = wp.tid()
        ca_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        force_bar_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        force_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        ca_bar_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
        if wp.static(with_mass):
            mass_ca_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
            mass_force_bar_local = wp.tile_empty(
                shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared"
            )
            mass_force_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
            mass_ca_bar_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")

        for body_start in range(0, wp.static(nbody), wp.static(tile_size)):
            # Explicit tile shapes also work with the CPU backend's single lane.
            for start in range(0, wp.static(tile_size), wp.block_dim()):
                bodyid = body_start + start + lane
                local_ca, local_force_bar = wp.spatial_vector(), wp.spatial_vector()
                local_mass_ca, local_mass_force_bar = wp.spatial_vector(), wp.spatial_vector()
                if bodyid > 0 and bodyid < wp.static(nbody):
                    local_ca, local_force_bar, local_mass_ca, local_mass_force_bar = _rne_body_inputs(
                        body_dofnum,
                        body_dofadr,
                        qvel_in,
                        qacc_in,
                        cdof_in,
                        cdof_dot_in,
                        lam,
                        adj_efc_Ma,
                        qacc_delta,
                        wp.static(with_mass),
                        worldid,
                        bodyid,
                    )
                wp.tile_assign(ca_local, wp.tile(local_ca, preserve_type=True), offset=(start,))
                wp.tile_assign(force_bar_local, wp.tile(local_force_bar, preserve_type=True), offset=(start,))
                if wp.static(with_mass):
                    wp.tile_assign(mass_ca_local, wp.tile(local_mass_ca, preserve_type=True), offset=(start,))
                    wp.tile_assign(
                        mass_force_bar_local, wp.tile(local_mass_force_bar, preserve_type=True), offset=(start,)
                    )

            for start in range(0, wp.static(tile_size), wp.block_dim()):
                bodyid = body_start + start + lane
                force, mass_force = wp.spatial_vector(), wp.spatial_vector()
                ca_bar, mass_ca_bar = wp.spatial_vector(), wp.spatial_vector()
                if bodyid > 0 and bodyid < wp.static(nbody):
                    ca, force_bar = wp.spatial_vector(), wp.spatial_vector()
                    mass_ca, mass_force_bar = wp.spatial_vector(), wp.spatial_vector()
                    ancestor = bodyid
                    while ancestor > 0:
                        if ancestor >= body_start:
                            ca += ca_local[ancestor - body_start]
                            force_bar += force_bar_local[ancestor - body_start]
                            if wp.static(with_mass):
                                mass_ca += mass_ca_local[ancestor - body_start]
                                mass_force_bar += mass_force_bar_local[ancestor - body_start]
                        else:
                            local_ca, local_force_bar, local_mass_ca, local_mass_force_bar = _rne_body_inputs(
                                body_dofnum,
                                body_dofadr,
                                qvel_in,
                                qacc_in,
                                cdof_in,
                                cdof_dot_in,
                                lam,
                                adj_efc_Ma,
                                qacc_delta,
                                wp.static(with_mass),
                                worldid,
                                ancestor,
                            )
                            ca += local_ca
                            force_bar += local_force_bar
                            if wp.static(with_mass):
                                mass_ca += local_mass_ca
                                mass_force_bar += local_mass_force_bar
                        ancestor = body_parentid[ancestor]
                    if gravity_enabled:
                        gravity = opt_gravity[worldid % opt_gravity.shape[0]]
                        if body_gravcomp:
                            gravity *= 1.0 - body_gravcomp[worldid % body_gravcomp.shape[0], bodyid]
                        ca -= wp.spatial_vector(0.0, 0.0, 0.0, gravity[0], gravity[1], gravity[2])
                    ci = cinert_in[worldid, bodyid]
                    cv = cvel_in[worldid, bodyid]
                    if wp.static(with_mass):
                        ci_bar, cv_bar, ca_bar, mass_ca_bar, force, mass_force = wp.grad(_rne_contract)(
                            ci, cv, ca, mass_ca, force_bar, mass_force_bar
                        )
                    else:
                        ci_bar, cv_bar, ca_bar, force = wp.grad(_rne_force_contract)(ci, cv, ca, force_bar)
                    adj_cvel_out[worldid, bodyid] = cv_bar
                    root = body_rootid[bodyid]
                    _mass_bar, _inertia_bar, orientation_bar, offset_bar, _ = wp.grad(_cinert_contract)(
                        body_mass[worldid % body_mass.shape[0], bodyid],
                        body_inertia[worldid % body_inertia.shape[0], bodyid],
                        xiquat_in[worldid, bodyid],
                        xipos_in[worldid, bodyid] - subtree_com_in[worldid, root],
                        ci_bar,
                    )
                    adj_xipos_out[worldid, bodyid] = offset_bar
                    adj_xiquat_out[worldid, bodyid] = orientation_bar
                    if adj_subtree_com_out:
                        wp.atomic_sub(adj_subtree_com_out, worldid, root, offset_bar)
                    if wp.static(store_body_grads):
                        adj_cinert_out[worldid, bodyid] = ci_bar
                        adj_cfrc_body_out[worldid, bodyid] = force_bar
                elif bodyid == 0:
                    adj_cvel_out[worldid, 0] = wp.spatial_vector()
                    adj_xipos_out[worldid, 0] = wp.vec3()
                    adj_xiquat_out[worldid, 0] = wp.quat()
                wp.tile_assign(force_tile, wp.tile(force, preserve_type=True), offset=(start,))
                wp.tile_assign(ca_bar_tile, wp.tile(ca_bar, preserve_type=True), offset=(start,))
                if wp.static(with_mass):
                    wp.tile_assign(mass_force_tile, wp.tile(mass_force, preserve_type=True), offset=(start,))
                    wp.tile_assign(mass_ca_bar_tile, wp.tile(mass_ca_bar, preserve_type=True), offset=(start,))

            for dofid in range(lane, nv, wp.block_dim()):
                bodyid = dof_bodyid[dofid]
                acc_force, acc_ca_bar = wp.spatial_vector(), wp.spatial_vector()
                acc_mass_force, acc_mass_ca_bar = wp.spatial_vector(), wp.spatial_vector()
                end = wp.min(bodyid + body_subtreenum[bodyid], body_start + wp.static(tile_size))
                for descendant in range(wp.max(bodyid, body_start), end):
                    acc_force += force_tile[descendant - body_start]
                    acc_ca_bar += ca_bar_tile[descendant - body_start]
                    if wp.static(with_mass):
                        acc_mass_force += mass_force_tile[descendant - body_start]
                        acc_mass_ca_bar += mass_ca_bar_tile[descendant - body_start]
                qvel_bar = wp.dot(acc_ca_bar, cdof_dot_in[worldid, dofid])
                cdof_dot_bar = qvel_in[worldid, dofid] * acc_ca_bar
                S_bar = lam[worldid, dofid] * acc_force + qacc_in[worldid, dofid] * acc_ca_bar
                if wp.static(with_mass):
                    S_bar += -adj_efc_Ma[worldid, dofid] * acc_mass_force + qacc_delta[worldid, dofid] * acc_mass_ca_bar
                # The same lane owns this DOF in every tile.
                res_qvel_out[worldid, dofid] = res_qvel_out[worldid, dofid] + qvel_bar
                if body_start == 0:
                    adj_cdof_dot_out[worldid, dofid] = cdof_dot_bar
                    adj_cdof_out[worldid, dofid] = S_bar
                else:
                    adj_cdof_dot_out[worldid, dofid] = adj_cdof_dot_out[worldid, dofid] + cdof_dot_bar
                    adj_cdof_out[worldid, dofid] = adj_cdof_out[worldid, dofid] + S_bar

    return kernel


@event_scope
def _rne_backward(m: Model, d: Data, bc: BackwardContext, *, uses_velocity_solve: bool):
    """Contract inverse dynamics with lambda, including -adj_efc_Ma.T @ M @ qacc_delta."""
    passive = (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER)
    # Keep the original CPU reduction order for cancellation-sensitive rotations.
    # On CUDA the centered projection avoids a separate reduction across each tree.
    centered = d.qpos.device.is_cuda
    store_com = bool(m.nmocap) or not centered
    if store_com:
        bc.adj_subtree_com.zero_()
    block_dim = util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK)
    wp.launch_tiled(
        _rne_vjp(
            m.nbody, uses_velocity_solve, bc.adj_cinert is not None, bool(m.opt.deterministic & DeterminismType.ATOMICS)
        ),
        dim=d.nworld,
        block_dim=block_dim,
        inputs=[
            m.nv,
            m.opt.gravity,
            m.body_parentid,
            m.body_rootid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_mass,
            m.body_inertia,
            m.body_gravcomp if passive else None,
            m.dof_bodyid,
            m.body_subtreenum,
            d.qvel,
            d.qacc,
            d.xipos,
            d.xiquat,
            d.subtree_com,
            d.cdof,
            d.cinert,
            d.cvel,
            d.cdof_dot,
            not bool(m.opt.disableflags & DisableBit.GRAVITY),
            bc.lam,
            bc.adj_efc_Ma if uses_velocity_solve else None,
            bc.qacc_delta if uses_velocity_solve else None,
        ],
        outputs=[
            bc.res_qvel,
            bc.adj_cdof,
            bc.adj_cdof_dot,
            bc.adj_cvel,
            bc.adj_xipos,
            bc.adj_xiquat,
            bc.adj_subtree_com if store_com else None,
            bc.adj_cinert,
            bc.adj_cfrc_body,
        ],
    )
    _com_vel_backward(m, d, bc)
    _xfrc_kinematics_backward(m, d, bc, store_com=store_com)
    # A change of spatial origin shifts both cdof and the inertias. Their contributions
    # cancel in the force-motion pairing, including the mass term and applied wrenches.
    kinematics_qpos_vjp(m, d, bc, with_com=not centered, translation_invariant=True)


@wp.func
def _cv_scatter(
    # Data in:
    qvel_in: wp.array2d[float],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    w: int,
    j: int,
    t: wp.spatial_vector,
    # Out:
    res_qvel_out: wp.array2d[float],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
):
    """Scatters a running velocity cotangent t to dof j's qvel residual and cdof cotangent."""
    res_qvel_out[w, j] = res_qvel_out[w, j] + wp.dot(cdof_in[w, j], t)
    adj_cdof_out[w, j] = adj_cdof_out[w, j] + qvel_in[w, j] * t


@wp.func
def _cv_scatter3(
    # Data in:
    qvel_in: wp.array2d[float],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    w: int,
    dofid: int,
    t: wp.spatial_vector,
    # Out:
    res_qvel_out: wp.array2d[float],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
):
    for axis in range(3):
        _cv_scatter(qvel_in, cdof_in, w, dofid + 2 - axis, t, res_qvel_out, adj_cdof_out)


@wp.func
def _comvel_child(
    # Model:
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    # Data in:
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    adj_cvel: wp.array2d[wp.spatial_vector],
    adj_cdof_dot: wp.array2d[wp.spatial_vector],
    w: int,
    b: int,
) -> wp.spatial_vector:
    """Velocity cotangent passed to a parent. Free joints only occur at roots."""
    total = wp.spatial_vector()
    first = body_dofadr[b]
    for i in range(first, first + body_dofnum[b]):
        total += math.motion_cross_force(cdof_in[w, i], adj_cdof_dot[w, i])
    return adj_cvel[w, b] + total


@wp.kernel(enable_backward=False)
def _comvel_children(
    # Model:
    body_parentid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    # Data in:
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    adj_cvel: wp.array2d[wp.spatial_vector],
    adj_cdof_dot: wp.array2d[wp.spatial_vector],
    # Out:
    children_out: wp.array2d[wp.spatial_vector],
):
    w, b = wp.tid()
    if body_parentid[b] > 0:
        children_out[w, b] = _comvel_child(body_dofnum, body_dofadr, cdof_in, adj_cvel, adj_cdof_dot, w, b)


@cache_kernel
def _comvel_vjp(nbody: int):
    tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_BLOCK)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        body_parentid: wp.array[int],
        body_jntnum: wp.array[int],
        body_jntadr: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        jnt_type: wp.array[int],
        jnt_dofadr: wp.array[int],
        body_subtreenum: wp.array[int],
        # Data in:
        qvel_in: wp.array2d[float],
        cdof_in: wp.array2d[wp.spatial_vector],
        cvel_in: wp.array2d[wp.spatial_vector],
        # In:
        adj_cvel: wp.array2d[wp.spatial_vector],
        adj_cdof_dot: wp.array2d[wp.spatial_vector],
        children: wp.array2d[wp.spatial_vector],
        # Out:
        res_qvel_out: wp.array2d[float],
        adj_cdof_out: wp.array2d[wp.spatial_vector],
    ):
        w, lane = wp.tid()
        if wp.static(nbody <= tile_size):
            local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
            for start in range(0, wp.static(tile_size), wp.block_dim()):
                b = start + lane
                bar = wp.spatial_vector()
                if b < wp.static(nbody) and body_parentid[b] > 0:
                    bar = _comvel_child(body_dofnum, body_dofadr, cdof_in, adj_cvel, adj_cdof_dot, w, b)
                wp.tile_assign(local, wp.tile(bar, preserve_type=True), offset=(start,))

        for b in range(lane, wp.static(nbody), wp.block_dim()):
            njnt = body_jntnum[b]
            if njnt == 0:
                continue
            # Only descendants contribute here. The reverse joint scan adds the body's own terms.
            t = adj_cvel[w, b]
            for child in range(b + 1, b + body_subtreenum[b]):
                if wp.static(nbody <= tile_size):
                    t += local[child]
                else:
                    t += children[w, child]
            for j in range(njnt):
                joint = body_jntadr[b] + njnt - 1 - j
                kind = jnt_type[joint]
                first = jnt_dofadr[joint]
                angular = first + 3 if kind == JointType.FREE else first
                # Rebuild the pre-joint velocity from the body's earlier DOFs (at most five).
                # The rotational axes of a free or ball joint share this velocity.
                u = cvel_in[w, body_parentid[b]]
                for i in range(body_dofadr[b], angular):
                    u += cdof_in[w, i] * qvel_in[w, i]
                if kind == JointType.FREE or kind == JointType.BALL:
                    _cv_scatter3(qvel_in, cdof_in, w, angular, t, res_qvel_out, adj_cdof_out)
                    for axis in range(3):
                        i = angular + 2 - axis
                        g = adj_cdof_dot[w, i]
                        t += math.motion_cross_force(cdof_in[w, i], g)
                        adj_cdof_out[w, i] -= math.motion_cross_force(u, g)
                    if kind == JointType.FREE:
                        _cv_scatter3(qvel_in, cdof_in, w, first, t, res_qvel_out, adj_cdof_out)
                else:
                    _cv_scatter(qvel_in, cdof_in, w, first, t, res_qvel_out, adj_cdof_out)
                    g = adj_cdof_dot[w, first]
                    t += math.motion_cross_force(cdof_in[w, first], g)
                    adj_cdof_out[w, first] -= math.motion_cross_force(u, g)

    return kernel


def _com_vel_backward(m: Model, d: Data, bc: BackwardContext):
    """Adds the com-velocity reverse to res_qvel and its cdof cotangent to the workspace."""
    if m.nbody > smooth.WORLD_SUM_BLOCK:
        wp.launch(
            _comvel_children,
            dim=(d.nworld, m.nbody),
            inputs=[m.body_parentid, m.body_dofnum, m.body_dofadr, d.cdof, bc.adj_cvel, bc.adj_cdof_dot],
            outputs=[bc.smooth_children],
        )
    wp.launch_tiled(
        _comvel_vjp(m.nbody),
        dim=d.nworld,
        block_dim=util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK),
        inputs=[
            m.body_parentid,
            m.body_jntnum,
            m.body_jntadr,
            m.body_dofnum,
            m.body_dofadr,
            m.jnt_type,
            m.jnt_dofadr,
            m.body_subtreenum,
            d.qvel,
            d.cdof,
            d.cvel,
            bc.adj_cvel,
            bc.adj_cdof_dot,
            bc.smooth_children,
        ],
        outputs=[bc.res_qvel, bc.adj_cdof],
    )


@wp.func
def _free_gyro_contract(
    # In:
    mass: float,
    inertia: wp.mat33,
    rotation: wp.mat33,
    offset: wp.vec3,
    velocity: wp.vec3,
    acceleration: wp.vec3,
    linear_bar: wp.vec3,
    angular_bar: wp.vec3,
    timestep: float,
):
    lin, rot = math.free_bias_vel_blocks(mass, rotation, inertia, offset, velocity)
    return timestep * (wp.dot(angular_bar, rot @ acceleration) - mass * wp.dot(linear_bar, lin @ acceleration))


@wp.func
def _inertial_contract(
    # In:
    mass: float,
    inertia: wp.vec3,
    ipos: wp.vec3,
    iquat: wp.quat,
    position: wp.vec3,
    orientation: wp.quat,
    com: wp.vec3,
    com_mass: float,
    is_root: bool,
    cinert_bar: vec10,
    com_bar: wp.vec3,
):
    world_pos = position + math.rot_vec_quat(ipos, orientation)
    world_mat = math.quat_to_mat(math.mul_quat(orientation, iquat))
    phi = wp.dot(smooth.inert_com(mass, inertia, world_mat, world_pos - com), cinert_bar)
    weight = mass / com_mass if com_mass >= MJ_MINVAL else float(is_root)
    return phi + weight * wp.dot(com_bar, world_pos)


@cache_kernel
def _free_gyro_vjp(
    nbody: int,
    body_mass_grad: bool,
    body_inertia_grad: bool,
    body_ipos_grad: bool,
    body_iquat_grad: bool,
    deterministic: bool = False,
):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        # One contribution to each parameter per body in the free subtree.
        module_options["deterministic_max_records"] = nbody

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        opt_timestep: wp.array[float],
        body_dofadr: wp.array[int],
        body_ipos: wp.array2d[wp.vec3],
        body_iquat: wp.array2d[wp.quat],
        body_mass: wp.array2d[float],
        body_subtreemass: wp.array2d[float],
        body_inertia: wp.array2d[wp.vec3],
        body_subtreenum: wp.array[int],
        body_freeadr: wp.array[int],
        # Data in:
        qvel_in: wp.array2d[float],
        xpos_in: wp.array2d[wp.vec3],
        xquat_in: wp.array2d[wp.quat],
        subtree_com_in: wp.array2d[wp.vec3],
        crb_in: wp.array2d[vec10],
        # In:
        qacc_step_in: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        # Out:
        body_mass_grad_out: wp.array2d[float],
        body_inertia_grad_out: wp.array2d[wp.vec3],
        body_ipos_grad_out: wp.array2d[wp.vec3],
        body_iquat_grad_out: wp.array2d[wp.quat],
    ):
        w, freeid = wp.tid()
        root = body_freeadr[freeid]
        adr = body_dofadr[root]
        ci = crb_in[w, root]
        inertia = wp.mat33(ci[0], ci[3], ci[4], ci[3], ci[1], ci[5], ci[4], ci[5], ci[2])
        com = subtree_com_in[w, root]
        gradients = wp.grad(_free_gyro_contract)(
            ci[9],
            inertia,
            math.quat_to_mat(xquat_in[w, root]),
            com - xpos_in[w, root],
            wp.vec3(qvel_in[w, adr + 3], qvel_in[w, adr + 4], qvel_in[w, adr + 5]),
            wp.vec3(qacc_step_in[w, adr + 3], qacc_step_in[w, adr + 4], qacc_step_in[w, adr + 5]),
            wp.vec3(adj_efc_Ma[w, adr], adj_efc_Ma[w, adr + 1], adj_efc_Ma[w, adr + 2]),
            wp.vec3(adj_efc_Ma[w, adr + 3], adj_efc_Ma[w, adr + 4], adj_efc_Ma[w, adr + 5]),
            opt_timestep[w % opt_timestep.shape[0]],
        )
        ibar = gradients[1]
        cinert_bar = vec10(
            ibar[0, 0],
            ibar[1, 1],
            ibar[2, 2],
            ibar[0, 1] + ibar[1, 0],
            ibar[0, 2] + ibar[2, 0],
            ibar[1, 2] + ibar[2, 1],
            0.0,
            0.0,
            0.0,
            gradients[0],
        )
        # Moving the COM also translates every body's parallel-axis inertia.
        com_bar = gradients[3] + (
            ibar + wp.transpose(ibar) - 2.0 * wp.trace(ibar) * wp.identity(n=3, dtype=float)
        ) @ wp.vec3(ci[6], ci[7], ci[8])
        com_mass = body_subtreemass[w % body_subtreemass.shape[0], root]
        for b in range(root, root + body_subtreenum[root]):
            values = wp.grad(_inertial_contract)(
                body_mass[w % body_mass.shape[0], b],
                body_inertia[w % body_inertia.shape[0], b],
                body_ipos[w % body_ipos.shape[0], b],
                body_iquat[w % body_iquat.shape[0], b],
                xpos_in[w, b],
                xquat_in[w, b],
                com,
                com_mass,
                b == root,
                cinert_bar,
                com_bar,
            )
            # For Q = M + dt*D + G the direct solve contributes -adj_efc_Ma.T @ dG @ qacc_step.
            if wp.static(body_mass_grad):
                wp.atomic_sub(body_mass_grad_out, w % body_mass.shape[0], b, values[0])
            if wp.static(body_inertia_grad):
                wp.atomic_sub(body_inertia_grad_out, w % body_inertia.shape[0], b, values[1])
            if wp.static(body_ipos_grad):
                wp.atomic_sub(body_ipos_grad_out, w % body_ipos.shape[0], b, values[2])
            if wp.static(body_iquat_grad):
                wp.atomic_sub(body_iquat_grad_out, w % body_iquat.shape[0], b, values[3])

    return kernel


def free_gyro_vjp(m: Model, d: Data, qacc_step: wp.array, adj_efc_Ma: wp.array):
    """Accumulates inertial parameter cotangents from the free-body gyroscopic matrix."""
    params = inertial_parameters(m)
    if not any(param.requires_grad for param in params):
        return
    det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    wp.launch(
        _free_gyro_vjp(m.nbody if det_atomics else 0, *(param.requires_grad for param in params), det_atomics),
        dim=(d.nworld, m.body_freeadr.size),
        inputs=[
            m.opt.timestep,
            m.body_dofadr,
            m.body_ipos,
            m.body_iquat,
            m.body_mass,
            m.body_subtreemass,
            m.body_inertia,
            m.body_subtreenum,
            m.body_freeadr,
            d.qvel,
            d.xpos,
            d.xquat,
            d.subtree_com,
            d.crb,
            qacc_step,
            adj_efc_Ma,
        ],
        outputs=[param.grad for param in params],
    )


@wp.func
def _spring_contract(stiffness: float, poly: wp.vec2, displacement: float, force_bar: float):
    force = -displacement * util_misc._poly_force(stiffness, poly, displacement, 0)
    return force_bar * force


@wp.func
def _spring_contract(stiffness: float, poly: wp.vec2, displacement: wp.vec3, force_bar: wp.vec3):
    k = util_misc._poly_force(stiffness, poly, wp.length(displacement), 0)
    return wp.dot(force_bar, -k * displacement)


@wp.func
def _spring_contract(stiffness: float, poly: wp.vec2, rotation: wp.quat, reference: wp.quat, force_bar: wp.vec3):
    displacement = math.quat_sub(wp.normalize(rotation), reference)
    return _spring_contract(stiffness, poly, displacement, force_bar)


@wp.func
def _spring_qpos_vjp(
    # Model:
    opt_disableflags: int,
    qpos_spring: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_stiffness: wp.array2d[float],
    jnt_stiffnesspoly: wp.array2d[wp.vec2],
    # Data in:
    qpos_in: wp.array2d[float],
    # In:
    worldid: int,
    jntid: int,
    lam: wp.array2d[float],
    # Out:
    qpos_spring_grad_out: wp.array2d[float],
    jnt_stiffness_grad_out: wp.array2d[float],
    jnt_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
    adj_qpos_out: wp.array2d[float],
):
    jnttype = jnt_type[jntid]
    qposid = jnt_qposadr[jntid]
    dofid = jnt_dofadr[jntid]
    stiffness = jnt_stiffness[worldid % jnt_stiffness.shape[0], jntid]
    poly = jnt_stiffnesspoly[worldid % jnt_stiffnesspoly.shape[0], jntid]
    # Zero coefficients still have derivatives when fitting springs.
    has_stiffness = stiffness != 0.0 or poly[0] != 0.0 or poly[1] != 0.0
    if (opt_disableflags & DisableBit.SPRING) or (
        not has_stiffness and not jnt_stiffness_grad_out and not jnt_stiffnesspoly_grad_out
    ):
        return

    spring_worldid = worldid % qpos_spring.shape[0]
    if jnttype == JointType.HINGE or jnttype == JointType.SLIDE:
        scalar_grad = wp.grad(_spring_contract)(
            stiffness, poly, qpos_in[worldid, qposid] - qpos_spring[spring_worldid, qposid], lam[worldid, dofid]
        )
        stiffness_grad, poly_grad = scalar_grad[0], scalar_grad[1]
        adj_qpos_out[worldid, qposid] += scalar_grad[2]
        if qpos_spring_grad_out:
            wp.atomic_sub(qpos_spring_grad_out, spring_worldid, qposid, scalar_grad[2])
    else:
        stiffness_grad, poly_grad = float(0.0), wp.vec2()
        if jnttype == JointType.FREE:
            pos = wp.vec3(qpos_in[worldid, qposid], qpos_in[worldid, qposid + 1], qpos_in[worldid, qposid + 2])
            ref_pos = wp.vec3(
                qpos_spring[spring_worldid, qposid],
                qpos_spring[spring_worldid, qposid + 1],
                qpos_spring[spring_worldid, qposid + 2],
            )
            force_bar = wp.vec3(lam[worldid, dofid], lam[worldid, dofid + 1], lam[worldid, dofid + 2])
            linear_grad = wp.grad(_spring_contract)(stiffness, poly, pos - ref_pos, force_bar)
            stiffness_grad += linear_grad[0]
            poly_grad += linear_grad[1]
            pos_grad = linear_grad[2]
            for i in range(3):
                adj_qpos_out[worldid, qposid + i] += pos_grad[i]
                if qpos_spring_grad_out:
                    wp.atomic_sub(qpos_spring_grad_out, spring_worldid, qposid + i, pos_grad[i])
            qposid += 3
            dofid += 3
        rot = wp.quat(
            qpos_in[worldid, qposid],
            qpos_in[worldid, qposid + 1],
            qpos_in[worldid, qposid + 2],
            qpos_in[worldid, qposid + 3],
        )
        ref_rot = wp.quat(
            qpos_spring[spring_worldid, qposid],
            qpos_spring[spring_worldid, qposid + 1],
            qpos_spring[spring_worldid, qposid + 2],
            qpos_spring[spring_worldid, qposid + 3],
        )
        force_bar = wp.vec3(lam[worldid, dofid], lam[worldid, dofid + 1], lam[worldid, dofid + 2])
        rotation_grad = wp.grad(_spring_contract)(stiffness, poly, rot, ref_rot, force_bar)
        stiffness_grad += rotation_grad[0]
        poly_grad += rotation_grad[1]
        rot_grad, ref_rot_grad = rotation_grad[2], rotation_grad[3]
        for i in range(4):
            adj_qpos_out[worldid, qposid + i] += rot_grad[i]
            if qpos_spring_grad_out:
                wp.atomic_add(qpos_spring_grad_out, spring_worldid, qposid + i, ref_rot_grad[i])
    if jnt_stiffness_grad_out:
        wp.atomic_add(jnt_stiffness_grad_out, worldid % jnt_stiffness.shape[0], jntid, stiffness_grad)
    if jnt_stiffnesspoly_grad_out:
        wp.atomic_add(jnt_stiffnesspoly_grad_out, worldid % jnt_stiffnesspoly.shape[0], jntid, poly_grad)


@wp.func
def _damping_contract(velocity: float, damping: float, poly: wp.vec2, dt: float, acceleration: float, solve_bar: float):
    """Contracts the velocity-dependent integration matrix with its solve cotangent."""
    phi = dt * util_misc._poly_force_deriv(damping, poly, velocity, 1) * acceleration
    return solve_bar * phi


@cache_kernel
def _joint_forces(nv: int, single_actuator: bool, deterministic: bool = False):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        qpos_spring: wp.array2d[float],
        jnt_type: wp.array[int],
        jnt_qposadr: wp.array[int],
        jnt_dofadr: wp.array[int],
        jnt_actuatorid: wp.array[int],
        jnt_actfrclimited: wp.array[bool],
        jnt_stiffness: wp.array2d[float],
        jnt_stiffnesspoly: wp.array2d[wp.vec2],
        jnt_actfrcrange: wp.array2d[wp.vec2],
        dof_jntid: wp.array[int],
        dof_damping: wp.array2d[float],
        dof_dampingpoly: wp.array2d[wp.vec2],
        actuator_trntype: wp.array[int],
        actuator_gaintype: wp.array[int],
        actuator_biastype: wp.array[int],
        actuator_trnid: wp.array[wp.vec2i],
        actuator_gainprm: wp.array2d[vec10],
        actuator_biasprm: wp.array2d[vec10],
        actuator_damping: wp.array2d[float],
        actuator_dampingpoly: wp.array2d[wp.vec2],
        actuator_forcelimited: wp.array[bool],
        actuator_forcerange: wp.array2d[wp.vec2],
        actuator_ctrllimited: wp.array[bool],
        actuator_ctrlrange: wp.array2d[wp.vec2],
        actuator_gear: wp.array2d[wp.spatial_vector],
        # Data in:
        qpos_in: wp.array2d[float],
        qvel_in: wp.array2d[float],
        ctrl_in: wp.array2d[float],
        actuator_force_in: wp.array2d[float],
        qfrc_actuator_in: wp.array2d[float],
        # In:
        actuator: wp.array[int],
        lam: wp.array2d[float],
        qacc_step_in: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        implicitfast: bool,
        # Out:
        qpos_spring_grad_out: wp.array2d[float],
        jnt_stiffness_grad_out: wp.array2d[float],
        jnt_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
        dof_damping_grad_out: wp.array2d[float],
        adj_qpos_out: wp.array2d[float],
        adj_qvel_out: wp.array2d[float],
        adj_ctrl_out: wp.array2d[float],
    ):
        tid = wp.tid()
        w, i = tid // wp.static(nv), tid % wp.static(nv)
        joint = dof_jntid[i]
        # One thread per DOF, with the first handling the whole joint spring.
        if i == jnt_dofadr[joint]:
            _spring_qpos_vjp(
                opt_disableflags,
                qpos_spring,
                jnt_type,
                jnt_qposadr,
                jnt_dofadr,
                jnt_stiffness,
                jnt_stiffnesspoly,
                qpos_in,
                w,
                joint,
                lam,
                qpos_spring_grad_out,
                jnt_stiffness_grad_out,
                jnt_stiffnesspoly_grad_out,
                adj_qpos_out,
            )
        dv = float(0.0)
        if not (opt_disableflags & DisableBit.DAMPER):
            damping, poly = util_misc.dof_damping_total(
                jnt_actuatorid,
                dof_jntid,
                dof_damping,
                dof_dampingpoly,
                actuator_trntype,
                actuator_trnid,
                actuator_damping,
                actuator_dampingpoly,
                actuator_gear,
                w,
                i,
            )
            # The same coefficients enter the passive force and the velocity
            # matrix Q. Only nonlinear damping makes Q depend on velocity.
            dv = -lam[w, i] * damping
            if dof_damping_grad_out or not (poly == wp.vec2()):
                velocity = qvel_in[w, i]
                dt = opt_timestep[w % opt_timestep.shape[0]]
                deriv = wp.grad(_damping_contract)(velocity, damping, poly, dt, qacc_step_in[w, i], -adj_efc_Ma[w, i])
                dv = deriv[0] - lam[w, i] * util_misc._poly_force_deriv(damping, poly, velocity, 1)
                if dof_damping_grad_out:
                    wp.atomic_add(dof_damping_grad_out, w % dof_damping.shape[0], i, deriv[1])
        if wp.static(single_actuator):
            uid = actuator[joint]
            if uid >= 0 and not (opt_disableflags & DisableBit.ACTUATION):
                # At a force limit, both the force derivative and the implicit slope vanish.
                clamped = derivative._jnt_actfrc_clamped(
                    jnt_dofadr,
                    jnt_actfrclimited,
                    jnt_actfrcrange,
                    actuator_trntype,
                    actuator_trnid,
                    qfrc_actuator_in,
                    w,
                    uid,
                )
                bounds = actuator_forcerange[w % actuator_forcerange.shape[0], uid]
                force = actuator_force_in[w, uid]
                if not clamped and (not actuator_forcelimited[uid] or (bounds[0] < force and force < bounds[1])):
                    gear = actuator_gear[w % actuator_gear.shape[0], uid][0]
                    force_bar = gear * lam[w, i]
                    qadr = jnt_qposadr[joint]
                    if actuator_biastype[uid] == BiasType.AFFINE:
                        bias = actuator_biasprm[w % actuator_biasprm.shape[0], uid]
                        adj_qpos_out[w, qadr] += force_bar * gear * bias[1]
                        dv += force_bar * gear * bias[2]

                    ctrl = ctrl_in[w, uid]
                    limit = actuator_ctrlrange[w % actuator_ctrlrange.shape[0], uid]
                    limited = actuator_ctrllimited[uid] and not (opt_disableflags & DisableBit.CLAMPCTRL)
                    prm = actuator_gainprm[w % actuator_gainprm.shape[0], uid]
                    gain = prm[0]
                    slope_grad = float(0.0)
                    if actuator_gaintype[uid] == GainType.AFFINE:
                        # The scalar transmission maps both position and velocity by gear.
                        gain = prm[0] + prm[1] * (gear * qpos_in[w, qadr]) + prm[2] * (gear * qvel_in[w, i])
                        signal = wp.clamp(ctrl, limit[0], limit[1]) if limited else ctrl
                        adj_qpos_out[w, qadr] += force_bar * signal * gear * prm[1]
                        dv += force_bar * signal * gear * prm[2]
                        if implicitfast:
                            # The velocity slope in Q also depends on the control.
                            dt = opt_timestep[w % opt_timestep.shape[0]]
                            slope_grad = dt * (gear * adj_efc_Ma[w, i]) * (gear * qacc_step_in[w, i]) * prm[2]
                    if not limited or (limit[0] <= ctrl and ctrl <= limit[1]):
                        adj_ctrl_out[w, uid] += force_bar * gain + slope_grad
        adj_qvel_out[w, i] += dv

    return kernel


def _joint_forces_backward(m: Model, d_in: Data, d_bwd: Data, qacc_step: wp.array, bc: BackwardContext):
    """Apply spring, damping and independent servo derivatives in a single DOF pass."""
    actuator = bc.model_info.actuator if bc.model_info is not None else None
    wp.launch(
        _joint_forces(max(1, m.nv), actuator is not None, bool(m.opt.deterministic & DeterminismType.ATOMICS)),
        dim=d_bwd.nworld * m.nv,
        inputs=[
            m.opt.timestep,
            m.opt.disableflags,
            m.qpos_spring,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_actuatorid,
            m.jnt_actfrclimited,
            m.jnt_stiffness,
            m.jnt_stiffnesspoly,
            m.jnt_actfrcrange,
            m.dof_jntid,
            m.dof_damping,
            m.dof_dampingpoly,
            m.actuator_trntype,
            m.actuator_gaintype,
            m.actuator_biastype,
            m.actuator_trnid,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_damping,
            m.actuator_dampingpoly,
            m.actuator_forcelimited,
            m.actuator_forcerange,
            m.actuator_ctrllimited,
            m.actuator_ctrlrange,
            m.actuator_gear,
            d_bwd.qpos,
            d_bwd.qvel,
            d_bwd.ctrl,
            d_bwd.actuator_force,
            d_bwd.qfrc_actuator,
            actuator,
            bc.lam,
            qacc_step,
            bc.adj_efc_Ma,
            m.opt.integrator == IntegratorType.IMPLICITFAST,
        ],
        outputs=[
            m.qpos_spring.grad,
            m.jnt_stiffness.grad,
            m.jnt_stiffnesspoly.grad,
            m.dof_damping.grad,
            bc.adj_qpos,
            bc.adj_qvel,
            d_in.ctrl.grad,
        ],
        block_dim=128,
    )


@cache_kernel
def _fixed_tendon_forces(max_rownnz: int, deterministic: bool = False):
    """Differentiate fixed-tendon springs and dampers at the recorded state."""
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        module_options["deterministic_max_records"] = max_rownnz

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        jnt_qposadr: wp.array[int],
        dof_jntid: wp.array[int],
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
        M_elemid: wp.array2d[int],
        # Data in:
        qpos_in: wp.array2d[float],
        qvel_in: wp.array2d[float],
        ten_J_in: wp.array2d[float],
        # In:
        lam: wp.array2d[float],
        qacc_step_in: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        implicitfast: bool,
        # Out:
        adj_qpos_out: wp.array2d[float],
        adj_qvel_out: wp.array2d[float],
    ):
        w, t = wp.tid()
        stiffness = tendon_stiffness[w % tendon_stiffness.shape[0], t]
        spoly = tendon_stiffnesspoly[w % tendon_stiffnesspoly.shape[0], t]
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
            t,
        )
        spring = not (opt_disableflags & DisableBit.SPRING) and (stiffness != 0.0 or not (spoly == wp.vec2()))
        damper = not (opt_disableflags & DisableBit.DAMPER) and (damping != 0.0 or not (dpoly == wp.vec2()))
        if not spring and not damper:
            return

        # A later FK can overwrite ten_length. The fixed moment row maps the
        # original state to both length and velocity. Its armature term is constant in M.
        start = ten_J_rowadr[t]
        end = start + ten_J_rownnz[t]
        length, velocity, force_bar, slope_bar = float(0.0), float(0.0), float(0.0), float(0.0)
        for i in range(start, end):
            dof = ten_J_colind[i]
            moment = ten_J_in[w, i]
            length += moment * qpos_in[w, jnt_qposadr[dof_jntid[dof]]]
            velocity += moment * qvel_in[w, dof]
            force_bar += moment * lam[w, dof]
            if implicitfast and damper and not (dpoly == wp.vec2()):
                # Contract adj_efc_Ma^T (J^T J) a_int over the same entries retained in Q by the forward.
                for j in range(start, end):
                    col = ten_J_colind[j]
                    if M_elemid[wp.max(dof, col), wp.min(dof, col)] >= 0:
                        slope_bar += (moment * adj_efc_Ma[w, dof]) * (ten_J_in[w, j] * qacc_step_in[w, col])

        length_bar, velocity_bar = float(0.0), float(0.0)
        if spring:
            rest = tendon_lengthspring[w % tendon_lengthspring.shape[0], t]
            if rest[0] == rest[1] or length < rest[0] or length > rest[1]:
                displacement = length - wp.clamp(length, rest[0], rest[1])
                length_bar = wp.grad(_spring_contract)(stiffness, spoly, displacement, force_bar)[2]
        if damper:
            velocity_bar = -force_bar * util_misc._poly_force_deriv(damping, dpoly, velocity, 1)
            if slope_bar != 0.0:
                dt = opt_timestep[w % opt_timestep.shape[0]]
                velocity_bar += wp.grad(_damping_contract)(velocity, damping, dpoly, dt, slope_bar, -1.0)[0]
        for i in range(start, end):
            dof = ten_J_colind[i]
            moment = ten_J_in[w, i]
            if length_bar != 0.0:
                wp.atomic_add(adj_qpos_out, w, jnt_qposadr[dof_jntid[dof]], moment * length_bar)
            if velocity_bar != 0.0:
                wp.atomic_add(adj_qvel_out, w, dof, moment * velocity_bar)

    return kernel


def _fixed_tendon_backward(m: Model, d: Data, qacc_step: wp.array, bc: BackwardContext):
    det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    wp.launch(
        _fixed_tendon_forces(m.max_ten_J_rownnz if det_atomics else 0, det_atomics),
        dim=(d.nworld, m.ntendon),
        inputs=[
            m.opt.timestep,
            m.opt.disableflags,
            m.jnt_qposadr,
            m.dof_jntid,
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
            m.M_elemid,
            d.qpos,
            d.qvel,
            d.ten_J,
            bc.lam,
            qacc_step,
            bc.adj_efc_Ma,
            m.opt.integrator == IntegratorType.IMPLICITFAST,
        ],
        outputs=[bc.adj_qpos, bc.adj_qvel],
    )


@wp.func
def _inertial_frame_contract(ipos: wp.vec3, iquat: wp.quat, rotation: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
    phi = wp.dot(math.rot_vec_quat(ipos, rotation), pos_bar)
    return phi + wp.dot(math.mul_quat(rotation, iquat), quat_bar)


@cache_kernel
def _body_param_vjp(
    body_mass_grad: bool,
    body_inertia_grad: bool,
    body_ipos_grad: bool,
    body_iquat_grad: bool,
    deterministic: bool = False,
):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        body_rootid: wp.array[int],
        body_weldid: wp.array[int],
        body_ipos: wp.array2d[wp.vec3],
        body_iquat: wp.array2d[wp.quat],
        body_mass: wp.array2d[float],
        body_inertia: wp.array2d[wp.vec3],
        # Data in:
        xfrc_applied_in: wp.array2d[wp.spatial_vector],
        xquat_in: wp.array2d[wp.quat],
        xipos_in: wp.array2d[wp.vec3],
        xiquat_in: wp.array2d[wp.quat],
        subtree_com_in: wp.array2d[wp.vec3],
        # In:
        stride: int,
        adj_cinert: wp.array2d[vec10],
        adj_cfrc_body: wp.array2d[wp.spatial_vector],
        # Out:
        body_mass_grad_out: wp.array2d[float],
        body_inertia_grad_out: wp.array2d[wp.vec3],
        body_ipos_grad_out: wp.array2d[wp.vec3],
        body_iquat_grad_out: wp.array2d[wp.quat],
    ):
        start, b = wp.tid()
        if body_weldid[b] == 0:
            return

        # All worlds assigned to this thread contribute to the same model rows.
        mass, inertia, ipos, iquat = float(0.0), wp.vec3(), wp.vec3(), wp.quat()
        for w in range(start, adj_cinert.shape[0], stride):
            # Changes of the common spatial origin cancel between inertia and motion.
            offset = xipos_in[w, b] - subtree_com_in[w, body_rootid[b]]
            mass_bar, inertia_bar, quat_bar, pos_bar, _ = wp.grad(_cinert_contract)(
                body_mass[w % body_mass.shape[0], b],
                body_inertia[w % body_inertia.shape[0], b],
                xiquat_in[w, b],
                offset,
                adj_cinert[w, b],
            )
            if wp.static(body_mass_grad):
                mass += mass_bar
            if wp.static(body_inertia_grad):
                inertia += inertia_bar
            if wp.static(body_ipos_grad or body_iquat_grad):
                # The applied force acts at the inertial origin.
                pos_bar -= wp.cross(wp.spatial_top(xfrc_applied_in[w, b]), wp.spatial_top(adj_cfrc_body[w, b]))
                gradients = wp.grad(_inertial_frame_contract)(
                    body_ipos[w % body_ipos.shape[0], b],
                    body_iquat[w % body_iquat.shape[0], b],
                    xquat_in[w, b],
                    pos_bar,
                    quat_bar,
                )
                ipos += gradients[0]
                iquat += gradients[1]

        if wp.static(body_mass_grad):
            wp.atomic_sub(body_mass_grad_out, start % body_mass.shape[0], b, mass)
        if wp.static(body_inertia_grad):
            wp.atomic_sub(body_inertia_grad_out, start % body_inertia.shape[0], b, inertia)
        if wp.static(body_ipos_grad):
            wp.atomic_sub(body_ipos_grad_out, start % body_ipos.shape[0], b, ipos)
        if wp.static(body_iquat_grad):
            wp.atomic_sub(body_iquat_grad_out, start % body_iquat.shape[0], b, iquat)

    return kernel


@wp.func
def _dof_param_contract(
    # In:
    armature: float,
    damping: float,
    velocity: float,
    qacc_val: float,
    lam: float,
    adj_efc_Ma: float,
    qacc_delta: float,
    damper_enabled: bool,
):
    """Contracts the smooth force and direct integration terms for one DOF."""
    phi = armature * (lam * qacc_val - adj_efc_Ma * qacc_delta)
    if damper_enabled:
        phi += damping * lam * velocity
    return phi


@cache_kernel
def _dof_param_vjp(deterministic: bool = False):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        opt_disableflags: int,
        dof_armature: wp.array2d[float],
        dof_damping: wp.array2d[float],
        # Data in:
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        # In:
        lam: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        qacc_delta: wp.array2d[float],
        # Out:
        dof_armature_grad_out: wp.array2d[float],
        dof_damping_grad_out: wp.array2d[float],
    ):
        worldid, dofid = wp.tid()
        # adj_efc_Ma and qacc_delta are zero without an implicit integration solve.
        derivatives = wp.grad(_dof_param_contract)(
            dof_armature[worldid % dof_armature.shape[0], dofid],
            dof_damping[worldid % dof_damping.shape[0], dofid],
            qvel_in[worldid, dofid],
            qacc_in[worldid, dofid],
            lam[worldid, dofid],
            adj_efc_Ma[worldid, dofid],
            qacc_delta[worldid, dofid],
            (opt_disableflags & DisableBit.DAMPER) == 0,
        )
        # Parameter writeback subtracts the residual cotangent.
        if dof_armature_grad_out:
            wp.atomic_sub(dof_armature_grad_out, worldid % dof_armature.shape[0], dofid, derivatives[0])
        if dof_damping_grad_out:
            wp.atomic_sub(dof_damping_grad_out, worldid % dof_damping.shape[0], dofid, derivatives[1])

    return kernel


@event_scope
def _smooth_params_backward(m: Model, d: Data, bc: BackwardContext):
    """Project local RNE derivatives onto body parameters and accumulate DOF gradients."""
    deterministic = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    if bc.adj_cinert is not None:
        params = inertial_parameters(m)
        # Sum up to 16 contributions locally to reduce contention on shared parameters.
        # A multiple of every batch size preserves each field's world-to-row mapping.
        period = lcm(*(p.shape[0] for p in params if p.requires_grad))
        stride = max(256, (d.nworld + 15) // 16)
        stride = min(d.nworld, ((stride + period - 1) // period) * period)
        wp.launch(
            _body_param_vjp(*(p.requires_grad for p in params), deterministic),
            dim=(stride, m.nbody),
            inputs=[
                m.body_rootid,
                m.body_weldid,
                m.body_ipos,
                m.body_iquat,
                m.body_mass,
                m.body_inertia,
                d.xfrc_applied,
                d.xquat,
                d.xipos,
                d.xiquat,
                d.subtree_com,
                stride,
                bc.adj_cinert,
                bc.adj_cfrc_body,
            ],
            outputs=[p.grad for p in params],
        )

    if m.dof_armature.requires_grad or m.dof_damping.requires_grad:
        wp.launch(
            _dof_param_vjp(deterministic),
            dim=(d.nworld, m.nv),
            inputs=[
                m.opt.disableflags,
                m.dof_armature,
                m.dof_damping,
                d.qvel,
                d.qacc,
                bc.lam,
                bc.adj_efc_Ma,
                bc.qacc_delta,
            ],
            outputs=[
                m.dof_armature.grad if m.dof_armature.requires_grad else None,
                m.dof_damping.grad if m.dof_damping.requires_grad else None,
            ],
        )


@wp.kernel(enable_backward=False)
def _xfrc_applied_vjp(
    # Model:
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    dof_parentid: wp.array[int],
    # Data in:
    xipos_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    lam: wp.array2d[float],
    # Out:
    adj_xfrc_applied_out: wp.array2d[wp.spatial_vector],
):
    worldid, bodyid = wp.tid()
    weldid = body_weldid[bodyid]
    dofnum = body_dofnum[weldid]
    bar = adj_xfrc_applied_out[worldid, bodyid]
    if dofnum:
        offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, body_rootid[bodyid]]
        force = wp.vec3(0.0)
        torque = wp.vec3(0.0)
        dofid = body_dofadr[weldid] + dofnum - 1
        while dofid >= 0:
            cdof = cdof_in[worldid, dofid]
            weight = lam[worldid, dofid]
            force += weight * wp.spatial_bottom(cdof)
            torque += weight * wp.spatial_top(cdof)
            dofid = dof_parentid[dofid]
        force += wp.cross(torque, offset)
        # xfrc_applied stores force followed by torque.
        bar += wp.spatial_vector(force, torque)
    adj_xfrc_applied_out[worldid, bodyid] = bar


def _applied_force_backward(m: Model, d_in: Data, d_bwd: Data, lam: wp.array):
    """Accumulate each contribution to the original, possibly held, applied loads."""
    if d_in.qfrc_applied.requires_grad:
        wp.launch(util_bwd.accum_cols, dim=(d_bwd.nworld, m.nv), inputs=[lam], outputs=[d_in.qfrc_applied.grad])
    if d_in.xfrc_applied.requires_grad:
        wp.launch(
            _xfrc_applied_vjp,
            dim=(d_bwd.nworld, m.nbody),
            inputs=[
                m.body_rootid,
                m.body_weldid,
                m.body_dofnum,
                m.body_dofadr,
                m.dof_parentid,
                d_bwd.xipos,
                d_bwd.subtree_com,
                d_bwd.cdof,
                lam,
            ],
            outputs=[d_in.xfrc_applied.grad],
        )


@wp.func
def _actuator_contract(
    # In:
    length: float,
    velocity: float,
    control: float,
    activation: float,
    dt: float,
    flags: int,
    stateful: bool,
    dyntype: int,
    gaintype: int,
    biastype: int,
    dynprm: vec10,
    gainprm: vec10,
    biasprm: vec10,
    actrange: wp.vec2,
    actlimited: bool,
    actearly: bool,
    ctrlrange: wp.vec2,
    ctrllimited: bool,
    forcerange: wp.vec2,
    forcelimited: bool,
    force_bar: float,
    slope_bar: float,
    state_bar: float,
    rate_bar: float,
    velocity_matrix: bool,
):
    """Contracts force, activation and the optional implicit velocity derivative."""
    if ctrllimited and not (flags & DisableBit.CLAMPCTRL):
        if control < ctrlrange[0]:
            control = ctrlrange[0]
        elif control > ctrlrange[1]:
            control = ctrlrange[1]
    rate, next_activation, signal = float(0.0), float(0.0), control
    if stateful:
        if not (flags & DisableBit.ACTUATION):
            rate = forward.scalar_act_dot(dyntype, dynprm, control, activation, 0.0)
        next_activation = support.next_act(dt, dyntype, dynprm, actrange, activation, rate, 1.0, actlimited)
        signal = next_activation if actearly else activation
    force, slope = float(0.0), float(0.0)
    if not (flags & DisableBit.ACTUATION):
        gain = gainprm[0]
        gain_velocity = float(0.0)
        if gaintype == GainType.AFFINE:
            gain += gainprm[1] * length + gainprm[2] * velocity
            if velocity_matrix:
                gain_velocity = gainprm[2]
        bias, bias_velocity = float(0.0), float(0.0)
        if biastype == BiasType.AFFINE:
            bias = biasprm[0] + biasprm[1] * length + biasprm[2] * velocity
            if velocity_matrix:
                bias_velocity = biasprm[2]
        force = gain * signal + bias
        slope = gain_velocity * signal + bias_velocity
        if forcelimited:
            if force <= forcerange[0]:
                force = forcerange[0]
                slope = 0.0
            elif force >= forcerange[1]:
                force = forcerange[1]
                slope = 0.0
    return force_bar * force + slope_bar * slope + state_bar * next_activation + rate_bar * rate


@cache_kernel
def _actuator_vjp(max_moment: int, deterministic: bool = False):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        # One moment entry per scalar joint, or one per DOF in a fixed tendon.
        module_options["deterministic_max_records"] = max_moment

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        jnt_qposadr: wp.array[int],
        jnt_dofadr: wp.array[int],
        jnt_actfrclimited: wp.array[bool],
        jnt_actfrcrange: wp.array2d[wp.vec2],
        dof_jntid: wp.array[int],
        actuator_trntype: wp.array[int],
        actuator_dyntype: wp.array[int],
        actuator_gaintype: wp.array[int],
        actuator_biastype: wp.array[int],
        actuator_actadr: wp.array[int],
        actuator_trnid: wp.array[wp.vec2i],
        actuator_dynprm: wp.array2d[vec10],
        actuator_gainprm: wp.array2d[vec10],
        actuator_biasprm: wp.array2d[vec10],
        actuator_actlimited: wp.array[bool],
        actuator_actrange: wp.array2d[wp.vec2],
        actuator_actearly: wp.array[bool],
        actuator_forcelimited: wp.array[bool],
        actuator_forcerange: wp.array2d[wp.vec2],
        actuator_ctrllimited: wp.array[bool],
        actuator_ctrlrange: wp.array2d[wp.vec2],
        M_elemid: wp.array2d[int],
        # Data in:
        act_in: wp.array2d[float],
        ctrl_in: wp.array2d[float],
        actuator_length_in: wp.array2d[float],
        moment_rownnz_in: wp.array2d[int],
        moment_rowadr_in: wp.array2d[int],
        moment_colind_in: wp.array2d[int],
        actuator_moment_in: wp.array2d[float],
        actuator_velocity_in: wp.array2d[float],
        qfrc_actuator_in: wp.array2d[float],
        # In:
        lam: wp.array2d[float],
        qacc_step_in: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        state_bar: wp.array2d[float],
        rate_bar: wp.array2d[float],
        implicitfast: bool,
        # Out:
        adj_act_out: wp.array2d[float],
        adj_ctrl_out: wp.array2d[float],
        adj_qvel_out: wp.array2d[float],
        adj_qpos_out: wp.array2d[float],
    ):
        w, uid = wp.tid()
        adr = actuator_actadr[uid]
        dt = opt_timestep[w % opt_timestep.shape[0]]
        clamped = derivative._jnt_actfrc_clamped(
            jnt_dofadr, jnt_actfrclimited, jnt_actfrcrange, actuator_trntype, actuator_trnid, qfrc_actuator_in, w, uid
        )
        # Joint and fixed-tendon transmissions have constant moment rows. Contract
        # the force with that row and the implicit slope with its outer product,
        # including only entries stored by derivative.deriv_smooth_vel.
        start = moment_rowadr_in[w, uid]
        end = start + moment_rownnz_in[w, uid]
        matrix_active = implicitfast and not clamped and not (opt_disableflags & DisableBit.ACTUATION)
        force_bar = float(0.0)
        slope_bar = float(0.0)
        if not clamped:
            for i in range(start, end):
                dof = moment_colind_in[w, i]
                joint = dof_jntid[dof]
                moment = actuator_moment_in[w, i]
                limited = jnt_actfrclimited[joint]
                bounds = jnt_actfrcrange[w % jnt_actfrcrange.shape[0], joint]
                torque = qfrc_actuator_in[w, dof]
                if not limited or (bounds[0] < torque and torque < bounds[1]):
                    force_bar += moment * lam[w, dof]
                if matrix_active:
                    for j in range(start, end):
                        col = moment_colind_in[w, j]
                        if M_elemid[wp.max(dof, col), wp.min(dof, col)] >= 0:
                            slope_bar += (
                                dt * (moment * adj_efc_Ma[w, dof]) * (actuator_moment_in[w, j] * qacc_step_in[w, col])
                            )
        grads = wp.grad(_actuator_contract)(
            actuator_length_in[w, uid],
            actuator_velocity_in[w, uid],
            ctrl_in[w, uid],
            act_in[w, adr] if adr >= 0 else 0.0,
            dt,
            opt_disableflags,
            adr >= 0,
            actuator_dyntype[uid],
            actuator_gaintype[uid],
            actuator_biastype[uid],
            actuator_dynprm[w % actuator_dynprm.shape[0], uid],
            actuator_gainprm[w % actuator_gainprm.shape[0], uid],
            actuator_biasprm[w % actuator_biasprm.shape[0], uid],
            actuator_actrange[w % actuator_actrange.shape[0], uid],
            actuator_actlimited[uid],
            actuator_actearly[uid],
            actuator_ctrlrange[w % actuator_ctrlrange.shape[0], uid],
            actuator_ctrllimited[uid],
            actuator_forcerange[w % actuator_forcerange.shape[0], uid],
            actuator_forcelimited[uid],
            force_bar,
            slope_bar,
            state_bar[w, adr] if adr >= 0 and state_bar else 0.0,
            rate_bar[w, adr] if adr >= 0 and rate_bar else 0.0,
            matrix_active,
        )
        length_grad, velocity_grad, control_grad, activation_grad = grads[0], grads[1], grads[2], grads[3]
        if adj_ctrl_out:
            adj_ctrl_out[w, uid] = adj_ctrl_out[w, uid] + control_grad
        if adj_act_out and adr >= 0:
            adj_act_out[w, adr] = activation_grad
        for i in range(start, end):
            dof = moment_colind_in[w, i]
            qadr = jnt_qposadr[dof_jntid[dof]]
            moment = actuator_moment_in[w, i]
            wp.atomic_add(adj_qvel_out, w, dof, moment * velocity_grad)
            wp.atomic_add(adj_qpos_out, w, qadr, moment * length_grad)

    return kernel


def _actuation_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data, qacc_step: wp.array, bc: BackwardContext):
    """Differentiates actuator force, activation dynamics and the implicit velocity matrix."""
    implicitfast = m.opt.integrator == IntegratorType.IMPLICITFAST
    det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    wp.launch(
        _actuator_vjp(max(1, m.max_ten_J_rownnz) if det_atomics else 0, det_atomics),
        (d_bwd.nworld, m.nactuator),
        inputs=[
            m.opt.timestep,
            m.opt.disableflags,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_actfrclimited,
            m.jnt_actfrcrange,
            m.dof_jntid,
            m.actuator_trntype,
            m.actuator_dyntype,
            m.actuator_gaintype,
            m.actuator_biastype,
            m.actuator_actadr,
            m.actuator_trnid,
            m.actuator_dynprm,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_actlimited,
            m.actuator_actrange,
            m.actuator_actearly,
            m.actuator_forcelimited,
            m.actuator_forcerange,
            m.actuator_ctrllimited,
            m.actuator_ctrlrange,
            m.M_elemid,
            d_bwd.act,
            d_bwd.ctrl,
            d_bwd.actuator_length,
            d_bwd.moment_rownnz,
            d_bwd.moment_rowadr,
            d_bwd.moment_colind,
            d_bwd.actuator_moment,
            d_bwd.actuator_velocity,
            d_bwd.qfrc_actuator,
            bc.lam,
            qacc_step,
            bc.adj_efc_Ma,
            d_out.act.grad,
            d_out.act_dot.grad,
            implicitfast,
        ],
        outputs=[d_out.act.grad, d_in.ctrl.grad, bc.adj_qvel, bc.adj_qpos],
    )


def smooth_backward(
    m: Model,
    d_in: Data,
    d_out: Data,
    d_bwd: Data,
    qacc_step: wp.array,
    bc: BackwardContext,
    *,
    uses_velocity_solve: bool,
    compact: bool = False,
):
    """Contract smooth forces and inverse dynamics with the implicit multiplier.

    The integrator also contributes a direct mass derivative from
    adj_efc_Ma.T @ M @ (qacc - qacc_step), where Q.T @ adj_efc_Ma is the integration seed.
    Both RNE paths project these derivatives onto qpos and qvel. If needed,
    they also return the local spatial inertia and force cotangents for the
    separate projection onto model parameters.
    """
    _joint_forces_backward(m, d_in, d_bwd, qacc_step, bc)
    _fixed_tendon_backward(m, d_bwd, qacc_step, bc)
    if bc.model_info is None or bc.model_info.actuator is None:
        _actuation_backward(m, d_in, d_out, d_bwd, qacc_step, bc)

    if use_fused_rne(m, bc.model_info):
        _rne_backward_fused(m, d_in, d_bwd, bc, compact=compact)
    else:
        _applied_force_backward(m, d_in, d_bwd, bc.lam)
        _rne_backward(m, d_bwd, bc, uses_velocity_solve=uses_velocity_solve)
        if m.nmocap:
            kinematics_mocap_backward(m, d_bwd, bc)
    _smooth_params_backward(m, d_bwd, bc)
