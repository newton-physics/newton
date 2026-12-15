# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for flex forces and equality constraints.

The local contractions differentiate the forces evaluated by the forward, including its
finite-step elastic damper, and propagate vertex motions through their body attachments.
The surrounding rigid-body, mass and constraint solves use the ordinary step adjoint.
Internal cell rotations use Warp's xyzw convention, matching the forward corotational helpers.
"""

import numpy as np
import warp as wp
from mujoco_warp._src import constraint, math, passive, support
from mujoco_warp._src.types import (
    FLEX_STIFFNESS_3D,
    MJ_MINVAL,
    SHELL_BEND_SIZE,
    Data,
    DisableBit,
    Model,
    mat43,
    vec5,
    vec6,
    vec12,
)
from mujoco_warp._src.warp_util import event_scope

from .. import diff
from . import smooth_bwd, util_bwd
from .types_bwd import BackwardContext, BackwardFields

wp.set_module_options({"enable_backward": True})
_vec8i = wp.types.vector(length=8, dtype=int)


def model_reasons(m: Model) -> tuple[str, ...]:
    """Checks the fixed flex structure before recording a step."""
    reasons = []
    if not np.isin(m.flex_dim.numpy(), (2, 3)).all():
        reasons.append("flex dimensions other than 2 and 3")
    if m.has_flex_snh:
        reasons.append("stable Neo-Hookean elasticity (requires the discrete integrator)")
    if m.has_flex_passive:
        reasons.append("passive flex contact (requires the discrete integrator)")
    return tuple(reasons)


@wp.kernel(enable_backward=False)
def _gather_vertex_motion(
    # Model:
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_simple: wp.array[int],
    dof_parentid: wp.array[int],
    flex_vertbodyid: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    flexvert_xpos_in: wp.array2d[wp.vec3],
    # In:
    lam: wp.array2d[float],
    # Out:
    velocity_out: wp.array2d[wp.vec3],
    acceleration_out: wp.array2d[wp.vec3],
    adjoint_out: wp.array2d[wp.vec3],
):
    world, vertex = wp.tid()
    velocity, acceleration, adjoint = wp.vec3(), wp.vec3(), wp.vec3()
    body = flex_vertbodyid[vertex]
    if body > 0:
        body = body_weldid[body]
        start = body_dofadr[body]
        simple = body_simple[body] == 2
        dof = start + body_dofnum[body] - 1 if body_dofnum[body] else -1
        offset = flexvert_xpos_in[world, vertex] - subtree_com_in[world, body_rootid[body]]
        while dof >= 0:
            column = cdof_in[world, dof]
            axis = wp.spatial_bottom(column)
            if not simple:
                axis += wp.cross(wp.spatial_top(column), offset)
            velocity += axis * qvel_in[world, dof]
            acceleration += axis * qacc_in[world, dof]
            adjoint += axis * lam[world, dof]
            dof = (dof - 1 if dof > start else -1) if simple else dof_parentid[dof]
    velocity_out[world, vertex] = velocity
    acceleration_out[world, vertex] = acceleration
    adjoint_out[world, vertex] = adjoint


@wp.kernel(enable_backward=False)
def _scatter_vertex_gradients(
    # Model:
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_simple: wp.array[int],
    body_ipos: wp.array2d[wp.vec3],
    dof_parentid: wp.array[int],
    flex_vertbodyid: wp.array[int],
    flex_vert: wp.array[wp.vec3],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    xquat_in: wp.array2d[wp.quat],
    xiquat_in: wp.array2d[wp.quat],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    flexvert_xpos_in: wp.array2d[wp.vec3],
    # In:
    lam: wp.array2d[float],
    position_bar: wp.array2d[wp.vec3],
    velocity_bar: wp.array2d[wp.vec3],
    acceleration_bar: wp.array2d[wp.vec3],
    adjoint_bar: wp.array2d[wp.vec3],
    # Out:
    qvel_bar_out: wp.array2d[float],
    xpos_bar_out: wp.array2d[wp.vec3],
    xquat_bar_out: wp.array2d[wp.quat],
    cdof_bar_out: wp.array2d[wp.spatial_vector],
    com_bar_out: wp.array2d[wp.vec3],
):
    world, vertex = wp.tid()
    body = flex_vertbodyid[vertex]
    # Body 0 is the fixed world: its pose has no state or mocap input to differentiate.
    if body <= 0:
        return
    position = position_bar[world, vertex]
    if velocity_bar:
        velocity, acceleration, adjoint = (
            velocity_bar[world, vertex],
            acceleration_bar[world, vertex],
            adjoint_bar[world, vertex],
        )
        weld, root = body_weldid[body], body_rootid[body]
        start = body_dofadr[weld]
        simple = body_simple[weld] == 2
        dof = start + body_dofnum[weld] - 1 if body_dofnum[weld] else -1
        offset = flexvert_xpos_in[world, vertex] - subtree_com_in[world, root]
        while dof >= 0:
            column = cdof_in[world, dof]
            angular, axis = wp.spatial_top(column), wp.spatial_bottom(column)
            value = qvel_in[world, dof] * velocity + qacc_in[world, dof] * acceleration + lam[world, dof] * adjoint
            angular_bar = wp.vec3()
            if not simple:
                axis += wp.cross(angular, offset)
                angular_bar = wp.cross(offset, value)
                position += wp.cross(value, angular)
                wp.atomic_add(com_bar_out, world, root, wp.cross(angular, value))  # kernel_analyzer: ignore[atomic]
            wp.atomic_add(qvel_bar_out, world, dof, wp.dot(axis, velocity))  # kernel_analyzer: ignore[atomic]
            wp.atomic_add(
                cdof_bar_out, world, dof, wp.spatial_vector(angular_bar, value)
            )  # kernel_analyzer: ignore[atomic]
            dof = (dof - 1 if dof > start else -1) if simple else dof_parentid[dof]
    # Express the point cotangent at the inertial frame consumed by the kinematics VJP.
    # Form the offset in local coordinates to avoid subtracting large world positions.
    offset = math.rot_vec_quat(flex_vert[vertex] - body_ipos[world % body_ipos.shape[0], body], xquat_in[world, body])
    torque = wp.cross(offset, position)
    quat_bar = smooth_bwd.mocap_quat_vjp(xiquat_in[world, body], torque)
    wp.atomic_add(xpos_bar_out, world, body, position)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(xquat_bar_out, world, body, quat_bar)  # kernel_analyzer: ignore[atomic]


def _scatter_points(
    m: Model,
    d: Data,
    position_bar,
    bc: BackwardContext,
    velocity_bar=None,
    qvel_bar=None,
    *,
    lam=None,
    acceleration_bar=None,
    adjoint_bar=None,
    nodes=False,
):
    """Accumulates one set of point cotangents before projecting the combined body gradients."""
    wp.launch(
        _scatter_vertex_gradients,
        dim=(d.nworld, m.nflexnode if nodes else m.nflexvert),
        inputs=[
            m.body_rootid,
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_simple,
            m.body_ipos,
            m.dof_parentid,
            m.flex_nodebodyid if nodes else m.flex_vertbodyid,
            m.flex_node if nodes else m.flex_vert,
            d.qvel,
            d.qacc,
            d.xquat,
            d.xiquat,
            d.subtree_com,
            d.cdof,
            d.flexnode_xpos if nodes else d.flexvert_xpos,
            lam,
            position_bar,
            velocity_bar,
            acceleration_bar,
            adjoint_bar,
        ],
        outputs=[qvel_bar, bc.adj_xipos, bc.adj_xiquat, bc.adj_cdof, bc.adj_subtree_com],
    )


def scatter_vertex_gradients(
    m: Model,
    d: Data,
    bc: BackwardContext,
    position_bar: wp.array,
    qpos_bar: wp.array,
    *,
    mocap_scale: float = 1.0,
    nodes: bool = False,
):
    """Propagates Cartesian flex losses through interpolation and body attachments."""
    smooth_bwd.clear_kinematic_grads(bc)
    if m.nflexnode and not nodes:
        node_bar = wp.zeros_like(d.flexnode_xpos)
        _interpolate_vertex_gradients(m, d, position_bar, node_bar)
        _scatter_points(m, d, node_bar, bc, nodes=True)
    _scatter_points(m, d, position_bar, bc, nodes=nodes)
    smooth_bwd.kinematics_qpos_vjp(m, d, bc, qpos_bar)
    smooth_bwd.kinematics_mocap_backward(m, d, bc, scale=mocap_scale)


def _gather_motion(m: Model, d: Data, lam, *, nodes=False):
    """Gather velocity, acceleration and solver-adjoint motion through the same point Jacobian."""
    positions = d.flexnode_xpos if nodes else d.flexvert_xpos
    velocity, acceleration, adjoint = [wp.empty_like(positions) for _ in range(3)]
    wp.launch(
        _gather_vertex_motion,
        dim=positions.shape,
        inputs=[
            m.body_rootid,
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_simple,
            m.dof_parentid,
            m.flex_nodebodyid if nodes else m.flex_vertbodyid,
            d.qvel,
            d.qacc,
            d.subtree_com,
            d.cdof,
            positions,
            lam,
        ],
        outputs=[velocity, acceleration, adjoint],
    )
    return velocity, acceleration, adjoint


@wp.kernel
def _stretch_contract(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    flex_dim: wp.array[int],
    flex_interp: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_elemadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_stiffnessadr: wp.array[int],
    flex_elemedgeadr: wp.array[int],
    flex_elem: wp.array[int],
    flex_elemedge: wp.array[int],
    flexedge_length0: wp.array[float],
    flex_stiffness: wp.array[float],
    flex_damping: wp.array[float],
    flexedge_J_rownnz: wp.array[int],
    flex_elemflexid: wp.array[int],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    xvel: wp.array2d[wp.vec3],
    xlam: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array2d[float],
):
    w, elemid = wp.tid()
    f = flex_elemflexid[elemid]
    if flex_interp[f] != 0:
        return
    base = flex_stiffnessadr[f]
    if base < 0 or flex_stiffness[base] == 0.0:
        return
    dim = flex_dim[f]
    nedge = 3 if dim == 2 else 6
    local = elemid - flex_elemadr[f]
    adr = base + local * (21 if dim == 2 else wp.static(FLEX_STIFFNESS_3D))
    eadr = flex_elemdataadr[f] + local * (dim + 1)
    vadr = flex_vertadr[f]
    pos, vel, lam = mat43(), mat43(), mat43()
    for i in range(4):
        if i < dim + 1:
            vert = vadr + flex_elem[eadr + i]
            pos[i] = vert_pos[w, vert]
            vel[i] = xvel[w, vert]
            lam[i] = xlam[w, vert]
    edges = passive.stretch_edge_endpoints(dim)
    elongation = vec6()
    contraction = vec6()
    dt = opt_timestep[w % opt_timestep.shape[0]]
    damping = flex_damping[f]
    spring = not (opt_disableflags & DisableBit.SPRING)
    damper = not (opt_disableflags & DisableBit.DAMPER) and dt > 0.0 and damping / dt > 0.0
    for e in range(6):
        if e < nedge:
            i, j = edges[e, 0], edges[e, 1]
            g = pos[i] - pos[j]
            axis, length = math.normalize_with_norm(g)
            edgeid = flex_edgeadr[f] + flex_elemedge[flex_elemedgeadr[f] + local * nedge + e]
            reference = flexedge_length0[edgeid]
            value = float(0.0)
            if spring:
                value = length * length - reference * reference
            if damper and flexedge_J_rownnz[edgeid] > 0:
                delta = dt * wp.dot(axis, vel[i] - vel[j])
                value += delta * (2.0 * length - delta) * (damping / dt)
            elongation[e] = value
            contraction[e] = wp.dot(g, lam[i] - lam[j])
    # Contract the packed symmetric stiffness directly, without a dense 6x6 temporary.
    # Fixed-size loops preserve local vector values in Warp's reverse replay.
    value = float(0.0)
    for i in range(6):
        for j in range(6):
            if i < nedge and j >= i and j < nedge:
                index = i * nedge - i * (i - 1) // 2 + j - i
                product = contraction[i] * elongation[j]
                if i != j:
                    product += contraction[j] * elongation[i]
                value += flex_stiffness[adr + index] * product
    # -lambda.T force: the residual's local spring/damper contribution.
    phi_out[w, elemid] = value


@wp.func
def _bend_edge(
    # In:
    w: int,
    vertadr: int,
    edge: wp.vec2i,
    flap: wp.vec2i,
    opposite: int,
    reference: float,
    spring: bool,
    damping: float,
    vert_pos: wp.array2d[wp.vec3],
    xvel: wp.array2d[wp.vec3],
    xlam: wp.array2d[wp.vec3],
) -> tuple[float, float]:
    """Returns the dihedral Jacobian times lambda and the spring plus damping strain."""
    if flap[1] < 0 or (flap[0] != opposite and flap[1] != opposite):
        return 0.0, 0.0
    vertices = wp.vec4i(edge[0], edge[1], flap[0], flap[1])
    ok, angle, gradient = passive.dihedral_angle_grad(
        vert_pos[w, vertadr + edge[0]],
        vert_pos[w, vertadr + edge[1]],
        vert_pos[w, vertadr + flap[0]],
        vert_pos[w, vertadr + flap[1]],
    )
    if not ok:
        return 0.0, 0.0
    rate, projection = float(0.0), float(0.0)
    for i in range(4):
        vertex = vertadr + vertices[i]
        rate += wp.dot(gradient[i], xvel[w, vertex])
        projection += wp.dot(gradient[i], xlam[w, vertex])
    strain = passive.wrap_angle(angle - reference) if spring else 0.0
    return projection, strain + damping * rate


@wp.kernel
def _bend_contract(
    # Model:
    opt_disableflags: int,
    flex_dim: wp.array[int],
    flex_interp: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_edgenum: wp.array[int],
    flex_elemadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_elemedgeadr: wp.array[int],
    flex_bendingadr: wp.array[int],
    flex_edge: wp.array[wp.vec2i],
    flex_edgeflap: wp.array[wp.vec2i],
    flex_elem: wp.array[int],
    flex_elemedge: wp.array[int],
    flex_bending: wp.array[float],
    flex_damping: wp.array[float],
    flex_rigid: wp.array[bool],
    flex_elemflexid: wp.array[int],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    xvel: wp.array2d[wp.vec3],
    xlam: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array2d[float],
):
    w, elemid = wp.tid()
    f = flex_elemflexid[elemid]
    if f < 0 or flex_rigid[f] or flex_dim[f] != 2 or flex_interp[f] != 0:
        return
    base = flex_bendingadr[f]
    if base < 0:
        return
    spring = not (opt_disableflags & DisableBit.SPRING)
    damping = flex_damping[f] if not (opt_disableflags & DisableBit.DAMPER) else 0.0
    local = elemid - flex_elemadr[f]
    elemadr = flex_elemdataadr[f] + 3 * local
    eedgeadr = flex_elemedgeadr[f] + 3 * local
    edgeadr, vertadr = flex_edgeadr[f], flex_vertadr[f]
    projection, strain = wp.vec3(), wp.vec3()
    for k in range(3):
        edge = flex_elemedge[eedgeadr + k]
        value, delta = _bend_edge(
            w,
            vertadr,
            flex_edge[edgeadr + edge],
            flex_edgeflap[edgeadr + edge],
            flex_elem[elemadr + k],
            flex_bending[base + edge],
            spring,
            damping,
            vert_pos,
            xvel,
            xlam,
        )
        projection[k] = value
        strain[k] = delta

    # CR1 shells store rest angles per edge followed by a symmetric matrix per triangle.
    offset = base + flex_edgenum[f] + wp.static(SHELL_BEND_SIZE) * local
    a, b, c = flex_bending[offset], flex_bending[offset + 1], flex_bending[offset + 2]
    d, e, g = flex_bending[offset + 3], flex_bending[offset + 4], flex_bending[offset + 5]
    phi_out[w, elemid] = wp.dot(projection, wp.mat33(a, b, c, b, d, e, c, e, g) * strain)


@wp.kernel
def _edge_force_contract(
    # Model:
    opt_disableflags: int,
    flex_interp: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edge: wp.array[wp.vec2i],
    flexedge_length0: wp.array[float],
    flex_edgestiffness: wp.array[float],
    flex_edgedamping: wp.array[float],
    flexedge_rigid: wp.array[bool],
    flexedge_J_rownnz: wp.array[int],
    flex_edgeflexid: wp.array[int],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    xvel: wp.array2d[wp.vec3],
    xlam: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array2d[float],
):
    w, edgeid = wp.tid()
    if flexedge_rigid[edgeid] or flexedge_J_rownnz[edgeid] == 0:
        return
    f = flex_edgeflexid[edgeid]
    if flex_interp[f] != 0:
        return
    edge = flex_edge[edgeid]
    i, j = flex_vertadr[f] + edge[0], flex_vertadr[f] + edge[1]
    axis, length = math.normalize_with_norm(vert_pos[w, j] - vert_pos[w, i])
    force = float(0.0)
    if not (opt_disableflags & DisableBit.SPRING):
        force += flex_edgestiffness[f] * (length - flexedge_length0[edgeid])
    if not (opt_disableflags & DisableBit.DAMPER):
        force += flex_edgedamping[f] * wp.dot(axis, xvel[w, j] - xvel[w, i])
    phi_out[w, edgeid] = force * wp.dot(axis, xlam[w, j] - xlam[w, i])


@wp.kernel
def _edge_equality_contract(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    flex_interp: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_edgenum: wp.array[int],
    flex_edge: wp.array[wp.vec2i],
    flexedge_length0: wp.array[float],
    flexedge_invweight0: wp.array[float],
    eq_obj1id: wp.array[int],
    eq_solref: wp.array2d[wp.vec2],
    eq_solimp: wp.array2d[vec5],
    eq_flex_adr: wp.array[int],
    flexedge_efcadr: wp.array[int],
    # Data in:
    eq_active_in: wp.array2d[bool],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    xvel: wp.array2d[wp.vec3],
    xlam: wp.array2d[wp.vec3],
    xacc: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array3d[float],
):
    w, eqflexid, edgeid = wp.tid()
    eqid = eq_flex_adr[eqflexid]
    if not eq_active_in[w, eqid]:
        return
    f = eq_obj1id[eqid]
    if flex_interp[f] != 0:
        return
    if edgeid < flex_edgeadr[f] or edgeid >= flex_edgeadr[f] + flex_edgenum[f] or flexedge_efcadr[edgeid] < 0:
        return
    edge = flex_edge[edgeid]
    i, j = flex_vertadr[f] + edge[0], flex_vertadr[f] + edge[1]
    axis, length = math.normalize_with_norm(vert_pos[w, j] - vert_pos[w, i])
    pos = length - flexedge_length0[edgeid]
    velocity = wp.dot(axis, xvel[w, j] - xvel[w, i])
    acceleration = wp.dot(axis, xacc[w, j] - xacc[w, i])
    z = wp.dot(axis, xlam[w, j] - xlam[w, i])
    kbi = constraint._contact_kbimp(
        opt_disableflags,
        opt_timestep[w % opt_timestep.shape[0]],
        eq_solref[w % eq_solref.shape[0], eqid],
        eq_solimp[w % eq_solimp.shape[0], eqid],
        pos,
        False,
    )
    D = constraint._efc_D(flexedge_invweight0[edgeid], kbi[2])
    phi_out[w, eqflexid, edgeid] = z * D * (acceleration + kbi[0] * kbi[2] * pos + kbi[1] * velocity)


@wp.kernel(enable_backward=False)
def _interp_vertices_vjp(
    # Model:
    flex_interp: wp.array[int],
    flex_cellnum: wp.array[wp.vec3i],
    flex_nodeadr: wp.array[int],
    flex_vertcell: wp.array[int],
    flex_vert0: wp.array[wp.vec3],
    flex_vertflexid: wp.array[int],
    # In:
    vertex_bar: wp.array2d[wp.vec3],
    # Out:
    node_bar_out: wp.array2d[wp.vec3],
):
    world, vertex = wp.tid()
    f = flex_vertflexid[vertex]
    order = flex_interp[f]
    if order == 0:
        return
    cells = flex_cellnum[f]
    coord = wp.cw_mul(flex_vert0[vertex], wp.vec3(float(cells[0]), float(cells[1]), float(cells[2])))
    ci = wp.clamp(int(wp.floor(coord[0])), 0, cells[0] - 1)
    cj = wp.clamp(int(wp.floor(coord[1])), 0, cells[1] - 1)
    ck = wp.clamp(int(wp.floor(coord[2])), 0, cells[2] - 1)
    low, high = float(0.0), float(1.0)
    cell = flex_vertcell[vertex]
    if cell >= 0 and cell != (ci * cells[1] + cj) * cells[2] + ck:
        ci, cj, ck = cell // (cells[1] * cells[2]), (cell // cells[2]) % cells[1], cell % cells[2]
        low, high = -0.02, 1.02
    local = wp.vec3(
        wp.clamp(coord[0] - float(ci), low, high),
        wp.clamp(coord[1] - float(cj), low, high),
        wp.clamp(coord[2] - float(ck), low, high),
    )
    seed = vertex_bar[world, vertex]
    for corner in range(8):
        basis = support.eval_basis_trilinear(local, corner)
        if basis != 0.0:
            gi, gj, gk = ci + (corner >> 2), cj + ((corner >> 1) & 1), ck + (corner & 1)
            interior = order < 0 and gi > 0 and gi < cells[0] and gj > 0 and gj < cells[1] and gk > 0 and gk < cells[2]
            ix, iy, iz = wp.vec3i(0, cells[0], gi), wp.vec3i(0, cells[1], gj), wp.vec3i(0, cells[2], gk)
            sx, sy, sz = float(gi) / float(cells[0]), float(gj) / float(cells[1]), float(gk) / float(cells[2])
            wx, wy, wz = wp.vec3(1.0 - sx, sx, -1.0), wp.vec3(1.0 - sy, sy, -1.0), wp.vec3(1.0 - sz, sz, -1.0)
            start = 0 if interior else 2
            for a in range(start, 3):
                for b in range(start, 3):
                    for c in range(start, 3):
                        if not (interior and a == 2 and b == 2 and c == 2):
                            weight = basis * wx[a] * wy[b] * wz[c] if interior else basis
                            node = flex_nodeadr[f] + (ix[a] * (cells[1] + 1) + iy[b]) * (cells[2] + 1) + iz[c]
                            wp.atomic_add(node_bar_out, world, node, weight * seed)  # kernel_analyzer: ignore[atomic]


def _interpolate_vertex_gradients(m, d, vertex_bar, node_bar):
    wp.launch(
        _interp_vertices_vjp,
        dim=(d.nworld, m.nflexvert),
        inputs=[
            m.flex_interp,
            m.flex_cellnum,
            m.flex_nodeadr,
            m.flex_vertcell,
            m.flex_vert0,
            m.flex_vertflexid,
            vertex_bar,
        ],
        outputs=[node_bar],
    )


@wp.func
def _polar_quat(deformation: wp.mat33) -> wp.quat:
    return support.mat33_to_quat_polar(deformation)


@wp.func_grad(_polar_quat)
def _polar_quat_grad(deformation: wp.mat33, seed: wp.quat):
    # Differentiate R.T F = F.T R at the selected proper polar rotation.
    # This avoids differentiating the iteration history or reconstructing a deformed rest shape.
    quat = _polar_quat(deformation)
    rotation = wp.quat_to_matrix(quat)
    stretch = wp.transpose(rotation) * deformation
    stretch = 0.5 * (stretch + wp.transpose(stretch))
    tangent = wp.quat_inverse(quat) * seed
    angular = 0.5 * wp.vec3(tangent[0], tangent[1], tangent[2])
    trace = stretch[0, 0] + stretch[1, 1] + stretch[2, 2]
    multiplier = wp.inverse(trace * wp.identity(n=3, dtype=float) - stretch) * angular
    wp.adjoint[deformation] += rotation * wp.skew(multiplier)


@wp.func
def _cell_nodes(
    order: int, cells: wp.vec3i, start: int, face_start: int, faces: wp.array2d[int], ci: int, cj: int, ck: int
) -> _vec8i:
    ids = _vec8i(-1)
    for i in range(8):
        if order > 0:
            ids[i] = start + ((ci + (i >> 2)) * (cells[1] + 1) + cj + ((i >> 1) & 1)) * (cells[2] + 1) + ck + (i & 1)
        elif i < 4:
            ids[i] = faces[face_start + ci, i]
    return ids


@wp.func
def _cell_quat(
    reference: wp.array[wp.vec3], positions: wp.array2d[wp.vec3], world: int, ids: _vec8i, normal_axis: int
) -> wp.quat:
    deformation = wp.mat33()
    if normal_axis < 0:
        for i in range(8):
            grad = 0.25 * wp.vec3(float(2 * (i >> 2) - 1), float(2 * ((i >> 1) & 1) - 1), float(2 * (i & 1) - 1))
            deformation += wp.outer(positions[world, ids[i]], grad)
        extent = reference[ids[7]] - reference[ids[0]]
        inverse_extent = wp.vec3(
            1.0 / extent[0] if extent[0] > MJ_MINVAL else 1.0,
            1.0 / extent[1] if extent[1] > MJ_MINVAL else 1.0,
            1.0 / extent[2] if extent[2] > MJ_MINVAL else 1.0,
        )
        deformation = deformation * wp.diag(inverse_extent)
    else:
        tangent0, tangent1 = wp.vec3(), wp.vec3()
        for i in range(4):
            tangent0 += positions[world, ids[i]] * (float(i >> 1) - 0.5)
            tangent1 += positions[world, ids[i]] * (float(i & 1) - 0.5)
        extent = reference[ids[3]] - reference[ids[0]]
        axis0, axis1 = (normal_axis + 1) % 3, (normal_axis + 2) % 3
        if extent[axis0] > MJ_MINVAL:
            tangent0 /= extent[axis0]
        if extent[axis1] > MJ_MINVAL:
            tangent1 /= extent[axis1]
        normal = wp.cross(tangent0, tangent1)
        if normal_axis == 0:
            deformation = wp.matrix_from_cols(normal, tangent0, tangent1)
        elif normal_axis == 1:
            deformation = wp.matrix_from_cols(tangent1, normal, tangent0)
        else:
            deformation = wp.matrix_from_cols(tangent0, tangent1, normal)
    return _polar_quat(deformation)


@wp.kernel
def _interp_rotations(
    # Model:
    flex_interp: wp.array[int],
    flex_cellnum: wp.array[wp.vec3i],
    flex_nodeadr: wp.array[int],
    flex_node0: wp.array[wp.vec3],
    eq_obj1id: wp.array[int],
    eq_data: wp.array2d[vec12],
    eq_flexstrain_adr: wp.array[int],
    flex_faceadr: wp.array[int],
    flex_cell_map: wp.array[wp.vec4i],
    flex_face_map: wp.array[wp.vec2i],
    flex_face: wp.array2d[int],
    # Data in:
    flexnode_xpos_in: wp.array2d[wp.vec3],
    # Out:
    rotations_out: wp.array2d[wp.quat],
):
    world, index = wp.tid()
    nc, ne = flex_cell_map.shape[0], eq_flexstrain_adr.shape[0]
    if index < nc:
        cell = flex_cell_map[index]
        f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
    elif index < nc + ne:
        eq = eq_flexstrain_adr[index - nc]
        data = eq_data[world % eq_data.shape[0], eq]
        f, ci, cj, ck = int(eq_obj1id[eq]), int(data[0]), int(data[1]), int(data[2])
        if flex_interp[f] < 0:
            # The forward strain constraint reads face_quat[ci], with a global face index.
            face = flex_face_map[ci]
            f, ci = face[0], face[1]
    else:
        face = flex_face_map[index - nc - ne]
        f, ci, cj, ck = face[0], face[1], int(0), int(0)
    cells, order = flex_cellnum[f], flex_interp[f]
    ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
    axis = int(-1)
    if order < 0:
        axis, _fixed, _q0, _q1, _ny, _nz = support.get_face_metadata(cells[0], cells[1], cells[2], ci, 1)
    rotations_out[world, index] = _cell_quat(flex_node0, flexnode_xpos_in, world, ids, axis)


@wp.kernel
def _interp_elasticity_contract(
    # Model:
    opt_disableflags: int,
    flex_interp: wp.array[int],
    flex_cellnum: wp.array[wp.vec3i],
    flex_nodeadr: wp.array[int],
    flex_stiffnessadr: wp.array[int],
    flex_node0: wp.array[wp.vec3],
    flex_stiffness: wp.array[float],
    flex_damping: wp.array[float],
    flex_faceadr: wp.array[int],
    flex_cell_map: wp.array[wp.vec4i],
    flex_face: wp.array2d[int],
    # In:
    positions: wp.array2d[wp.vec3],
    velocities: wp.array2d[wp.vec3],
    adjoints: wp.array2d[wp.vec3],
    rotations: wp.array2d[wp.quat],
    # Out:
    phi_out: wp.array3d[float],
):
    world, cellid, i = wp.tid()
    cell = flex_cell_map[cellid]
    f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
    order, cells = flex_interp[f], flex_cellnum[f]
    count = 4 if order < 0 else 8
    if i >= count:
        return
    cell_index = ci if order < 0 else (ci * cells[1] + cj) * cells[2] + ck
    base = flex_stiffnessadr[f] + cell_index * (3 * count) * (3 * count)
    if flex_stiffnessadr[f] < 0 or (order > 0 and flex_stiffness[base] == 0.0):
        return
    ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
    rotation = rotations[world, cellid]
    inverse = wp.quat_inverse(rotation)
    lam = wp.quat_rotate(inverse, adjoints[world, ids[i]])
    spring = not (opt_disableflags & DisableBit.SPRING)
    damper = not (opt_disableflags & DisableBit.DAMPER)
    value = float(0.0)
    for j in range(8):
        if j < count:
            motion = wp.vec3()
            if spring:
                motion = wp.quat_rotate(inverse, positions[world, ids[j]]) - flex_node0[ids[j]]
            if damper:
                motion += flex_damping[f] * wp.quat_rotate(inverse, velocities[world, ids[j]])
            for row in range(3):
                for col in range(3):
                    value += lam[row] * flex_stiffness[base + (3 * i + row) * (3 * count) + 3 * j + col] * motion[col]
    # Interpolated stiffness stores the signed force matrix used by the forward.
    phi_out[world, cellid, i] = -value


@wp.kernel
def _interp_strain_contract(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    body_invweight0: wp.array2d[wp.vec2],
    flex_interp: wp.array[int],
    flex_cellnum: wp.array[wp.vec3i],
    flex_nodeadr: wp.array[int],
    flex_stiffnessadr: wp.array[int],
    flex_nodebodyid: wp.array[int],
    flex_node0: wp.array[wp.vec3],
    flex_stiffness: wp.array[float],
    eq_obj1id: wp.array[int],
    eq_solref: wp.array2d[wp.vec2],
    eq_solimp: wp.array2d[vec5],
    eq_data: wp.array2d[vec12],
    eq_flexstrain_adr: wp.array[int],
    flex_faceadr: wp.array[int],
    flex_face: wp.array2d[int],
    # Data in:
    eq_active_in: wp.array2d[bool],
    # In:
    rotation_offset: int,
    positions: wp.array2d[wp.vec3],
    velocities: wp.array2d[wp.vec3],
    adjoints: wp.array2d[wp.vec3],
    accelerations: wp.array2d[wp.vec3],
    rotations: wp.array2d[wp.quat],
    # Out:
    phi_out: wp.array3d[float],
):
    world, equality, mode = wp.tid()
    eq = eq_flexstrain_adr[equality]
    if not eq_active_in[world, eq]:
        return
    f = eq_obj1id[eq]
    data = eq_data[world % eq_data.shape[0], eq]
    ci, cj, ck = int(data[0]), int(data[1]), int(data[2])
    order, cells = flex_interp[f], flex_cellnum[f]
    count = 4 if order < 0 else 8
    cell = ci if order < 0 else (ci * cells[1] + cj) * cells[2] + ck
    base = flex_stiffnessadr[f] + cell * (3 * count) * (3 * count)
    if mode >= int(flex_stiffness[base]):
        return
    ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
    rotation = rotations[world, rotation_offset + equality]
    inverse = wp.quat_inverse(rotation)
    position, velocity, acceleration, z, invweight = float(0.0), float(0.0), float(0.0), float(0.0), float(0.0)
    for i in range(8):
        if i < count:
            start = base + 1 + mode * (3 * count) + 3 * i
            eig = wp.vec3(flex_stiffness[start], flex_stiffness[start + 1], flex_stiffness[start + 2])
            direction = wp.quat_rotate(rotation, eig)
            position += wp.dot(eig, wp.quat_rotate(inverse, positions[world, ids[i]]) - flex_node0[ids[i]])
            velocity += wp.dot(direction, velocities[world, ids[i]])
            acceleration += wp.dot(direction, accelerations[world, ids[i]])
            z += wp.dot(direction, adjoints[world, ids[i]])
            invweight += body_invweight0[world % body_invweight0.shape[0], flex_nodebodyid[ids[i]]][0] / float(count)
    kbi = constraint._contact_kbimp(
        opt_disableflags,
        opt_timestep[world % opt_timestep.shape[0]],
        eq_solref[world % eq_solref.shape[0], eq],
        eq_solimp[world % eq_solimp.shape[0], eq],
        position,
        False,
    )
    D = constraint._efc_D(invweight, kbi[2])
    phi_out[world, equality, mode] = z * D * (acceleration + kbi[0] * kbi[2] * position + kbi[1] * velocity)


@wp.kernel
def _interp_bending_contract(
    # Model:
    opt_disableflags: int,
    flex_bendingadr: wp.array[int],
    flex_bending: wp.array[float],
    flex_faceadr: wp.array[int],
    flex_bend_interp_map: wp.array[wp.vec2i],
    flex_face: wp.array2d[int],
    # In:
    rotation_offset: int,
    positions: wp.array2d[wp.vec3],
    velocities: wp.array2d[wp.vec3],
    adjoints: wp.array2d[wp.vec3],
    rotations: wp.array2d[wp.quat],
    # Out:
    phi_out: wp.array2d[float],
):
    world, edge = wp.tid()
    if opt_disableflags & DisableBit.SPRING:
        return
    mapping = flex_bend_interp_map[edge]
    base = flex_bendingadr[mapping[0]] + 1 + 10 * mapping[1]
    stiffness = flex_bending[base + 6]
    if stiffness <= 0.0:
        return
    fa = flex_faceadr[mapping[0]] + int(flex_bending[base])
    fb = flex_faceadr[mapping[0]] + int(flex_bending[base + 1])
    qa, qb = wp.quat(rotations[world, rotation_offset + fa]), wp.quat(rotations[world, rotation_offset + fb])
    if wp.dot(qa, qb) < 0.0:
        qb = -qb
    average = wp.normalize(qa + qb)
    ca = wp.vec2(flex_bending[base + 2], flex_bending[base + 3])
    cb = wp.vec2(flex_bending[base + 4], flex_bending[base + 5])
    a0, a1, b0, b1 = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    for i in range(4):
        a = positions[world, flex_face[fa, i]]
        b = positions[world, flex_face[fb, i]]
        u, v = i >> 1, i & 1
        a0 += a * support.dphi2D(ca[0], u, ca[1], v, 1, 0)
        a1 += a * support.dphi2D(ca[0], u, ca[1], v, 1, 1)
        b0 += b * support.dphi2D(cb[0], u, cb[1], v, 1, 0)
        b1 += b * support.dphi2D(cb[0], u, cb[1], v, 1, 1)
    na, la = math.normalize_with_norm(wp.cross(a0, a1))
    nb, lb = math.normalize_with_norm(wp.cross(b0, b1))
    if la < MJ_MINVAL or lb < MJ_MINVAL:
        return
    reference = wp.vec3(flex_bending[base + 7], flex_bending[base + 8], flex_bending[base + 9])
    residual = na - nb - wp.quat_rotate(average, reference)
    wa = (residual - na * wp.dot(na, residual)) / la
    wb = (residual - nb * wp.dot(nb, residual)) / lb
    value = float(0.0)
    for i in range(4):
        u, v = i >> 1, i & 1
        force_a = wp.cross(wa, a1) * support.dphi2D(ca[0], u, ca[1], v, 1, 0) - wp.cross(wa, a0) * support.dphi2D(
            ca[0], u, ca[1], v, 1, 1
        )
        force_b = wp.cross(wb, b1) * support.dphi2D(cb[0], u, cb[1], v, 1, 0) - wp.cross(wb, b0) * support.dphi2D(
            cb[0], u, cb[1], v, 1, 1
        )
        value -= stiffness * wp.dot(force_a, adjoints[world, flex_face[fa, i]])
        value += stiffness * wp.dot(force_b, adjoints[world, flex_face[fb, i]])
    phi_out[world, edge] = value


def _interp_backward(m, d, velocity, acceleration, adjoint, position_bar, velocity_bar, acceleration_bar, adjoint_bar):
    """Accumulates node and material cotangents, including the rotation of every cell."""
    nc, ne, nf = m.flex_cell_map.size, m.eq_flexstrain_adr.size, m.flex_face_map.size
    rotations = wp.empty((d.nworld, nc + ne + nf), dtype=wp.quat)
    rotation_bar = wp.zeros_like(rotations)
    rotation_names = (
        "flex_interp",
        "flex_cellnum",
        "flex_nodeadr",
        "flex_node0",
        "eq_obj1id",
        "eq_data",
        "eq_flexstrain_adr",
        "flex_faceadr",
        "flex_cell_map",
        "flex_face_map",
        "flex_face",
    )
    rotation_inputs = [getattr(m, name) for name in rotation_names] + [d.flexnode_xpos]
    wp.launch(_interp_rotations, dim=rotations.shape, inputs=rotation_inputs, outputs=[rotations])

    def launch(kernel, dim, names, extra=(), with_acceleration=False):
        parameters = ("flex_stiffness", "flex_damping", "flex_bending", "eq_solref", "eq_solimp")
        pairs = []
        for name in names:
            value = diff.get(m, name)
            pairs.append((value, value.grad if name in parameters else None))
        pairs += [*list(extra), (d.flexnode_xpos, position_bar), (velocity, velocity_bar), (adjoint, adjoint_bar)]
        if with_acceleration:
            pairs.append((acceleration, acceleration_bar))
        pairs.append((rotations, rotation_bar))
        phi = wp.empty(dim, dtype=float)
        util_bwd.launch_vjp(kernel, dim, pairs, [phi], [wp.full(dim, -1.0)])

    launch(
        _interp_elasticity_contract,
        (d.nworld, nc, 8),
        (
            "opt.disableflags",
            "flex_interp",
            "flex_cellnum",
            "flex_nodeadr",
            "flex_stiffnessadr",
            "flex_node0",
            "flex_stiffness",
            "flex_damping",
            "flex_faceadr",
            "flex_cell_map",
            "flex_face",
        ),
    )
    launch(
        _interp_bending_contract,
        (d.nworld, m.nflexbend_interp),
        ("opt.disableflags", "flex_bendingadr", "flex_bending", "flex_faceadr", "flex_bend_interp_map", "flex_face"),
        ((nc + ne, None),),
    )
    if not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
        launch(
            _interp_strain_contract,
            (d.nworld, ne, 24),
            (
                "opt.timestep",
                "opt.disableflags",
                "body_invweight0",
                "flex_interp",
                "flex_cellnum",
                "flex_nodeadr",
                "flex_stiffnessadr",
                "flex_nodebodyid",
                "flex_node0",
                "flex_stiffness",
                "eq_obj1id",
                "eq_solref",
                "eq_solimp",
                "eq_data",
                "eq_flexstrain_adr",
                "flex_faceadr",
                "flex_face",
            ),
            ((d.eq_active, None), (nc, None)),
            with_acceleration=True,
        )
    pairs = [(value, None) for value in rotation_inputs[:-1]] + [(d.flexnode_xpos, position_bar)]
    util_bwd.launch_vjp(_interp_rotations, rotations.shape, pairs, [rotations], [rotation_bar])


@event_scope
def flex_backward(m: Model, d: Data, bc: BackwardContext):
    """Adds flex force and edge-equality contributions to step input and parameter gradients."""
    lam = bc.lam
    xvel, xacc, xlam = _gather_motion(m, d, lam)
    xpos_grad, xvel_grad, xacc_grad, xlam_grad = [wp.zeros_like(xvel) for _ in range(4)]

    def launch(kernel, dim, names, extra=()):
        parameters = (*BackwardFields.FLEX_SMOOTH, "eq_solref", "eq_solimp")
        pairs = []
        for name in names:
            value = diff.get(m, name)
            pairs.append((value, value.grad if name in parameters else None))
        pairs += list(extra)
        pairs += [(d.flexvert_xpos, xpos_grad), (xvel, xvel_grad), (xlam, xlam_grad)]
        if kernel is _edge_equality_contract:
            pairs.append((xacc, xacc_grad))
        phi = wp.empty(dim, dtype=float)
        seed = wp.full(dim, -1.0, dtype=float)
        util_bwd.launch_vjp(kernel, dim, pairs, [phi], [seed])

    launch(
        _stretch_contract,
        (d.nworld, m.nflexelem),
        (
            "opt.timestep",
            "opt.disableflags",
            "flex_dim",
            "flex_interp",
            "flex_vertadr",
            "flex_edgeadr",
            "flex_elemadr",
            "flex_elemdataadr",
            "flex_stiffnessadr",
            "flex_elemedgeadr",
            "flex_elem",
            "flex_elemedge",
            "flexedge_length0",
            "flex_stiffness",
            "flex_damping",
            "flexedge_J_rownnz",
            "flex_elemflexid",
        ),
    )
    launch(
        _bend_contract,
        (d.nworld, m.nflexelem),
        (
            "opt.disableflags",
            "flex_dim",
            "flex_interp",
            "flex_vertadr",
            "flex_edgeadr",
            "flex_edgenum",
            "flex_elemadr",
            "flex_elemdataadr",
            "flex_elemedgeadr",
            "flex_bendingadr",
            "flex_edge",
            "flex_edgeflap",
            "flex_elem",
            "flex_elemedge",
            "flex_bending",
            "flex_damping",
            "flex_rigid",
            "flex_elemflexid",
        ),
    )
    launch(
        _edge_force_contract,
        (d.nworld, m.nflexedge),
        (
            "opt.disableflags",
            "flex_interp",
            "flex_vertadr",
            "flex_edge",
            "flexedge_length0",
            "flex_edgestiffness",
            "flex_edgedamping",
            "flexedge_rigid",
            "flexedge_J_rownnz",
            "flex_edgeflexid",
        ),
    )
    if d.njmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
        launch(
            _edge_equality_contract,
            (d.nworld, m.eq_flex_adr.size, m.nflexedge),
            (
                "opt.timestep",
                "opt.disableflags",
                "flex_interp",
                "flex_vertadr",
                "flex_edgeadr",
                "flex_edgenum",
                "flex_edge",
                "flexedge_length0",
                "flexedge_invweight0",
                "eq_obj1id",
                "eq_solref",
                "eq_solimp",
                "eq_flex_adr",
                "flexedge_efcadr",
            ),
            ((d.eq_active, None),),
        )
    smooth_bwd.clear_kinematic_grads(bc)
    _scatter_points(
        m, d, xpos_grad, bc, xvel_grad, bc.adj_qvel, lam=lam, acceleration_bar=xacc_grad, adjoint_bar=xlam_grad
    )
    if m.nflexnode:
        velocity, acceleration, adjoint = _gather_motion(m, d, lam, nodes=True)
        position_bar, velocity_bar, acceleration_bar, adjoint_bar = [wp.zeros_like(velocity) for _ in range(4)]
        _interp_backward(
            m, d, velocity, acceleration, adjoint, position_bar, velocity_bar, acceleration_bar, adjoint_bar
        )
        _scatter_points(
            m,
            d,
            position_bar,
            bc,
            velocity_bar,
            bc.adj_qvel,
            lam=lam,
            acceleration_bar=acceleration_bar,
            adjoint_bar=adjoint_bar,
            nodes=True,
        )
    smooth_bwd.kinematics_qpos_vjp(m, d, bc, bc.adj_qpos)
    smooth_bwd.kinematics_mocap_backward(m, d, bc, scale=1.0)
