# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Analytic backward for step() via hybrid analytic differentiability.

This module uses implicit differentiation, auto-differentiation, and custom analytic
derivatives to compute analytic gradients. For the stationarity residual r(qacc, theta) = 0,
reverse mode solves H * lam = adj_qacc and accumulates adj_theta = -(dr/dtheta)^T * lam.
"""

import functools
import weakref

import numpy as np
import warp as wp
from mujoco_warp._src import collision_driver, constraint, derivative, forward, math, smooth, support
from mujoco_warp._src.types import (
    BiasType,
    ConeType,
    Data,
    DisableBit,
    DynType,
    EnableBit,
    FricMix,
    GainType,
    IntegratorType,
    JointType,
    Model,
    OverflowType,
    SolverType,
    TrnType,
    WrapType,
    mat66,
    vec6,
    vec10,
)
from mujoco_warp._src.warp_util import cache_kernel, event_scope, side_stream

from .. import diff
from . import (
    collision_primitive_bwd,
    constraint_bwd,
    io_bwd,
    smooth_bwd,
    smooth_flex_bwd,
    smooth_tendon_bwd,
    solver_bwd,
    util_bwd,
)
from .types_bwd import BackwardContext, BackwardFields, ModelInfo, SavedFwdKinematics, SavedIntegration, SavedStep

wp.set_module_options({"enable_backward": True})

# Differentiable fields registered with diff.py.
# Flex edge velocities also read qvel.
FWDKINEMATICS_IN_FIELDS = ("qpos", "qvel", "mocap_pos", "mocap_quat")
FWDKINEMATICS_OUT_FIELDS = BackwardFields.POSE
FWDKINEMATICS_MODEL_FIELDS = ("body_mass", "body_inertia", "body_ipos", "body_iquat")

STEP_IN_FIELDS = ("qpos", "qvel", "act", *BackwardFields.USER, *FWDKINEMATICS_OUT_FIELDS)
STEP_OUT_FIELDS = (*STEP_IN_FIELDS, "act_dot", "qacc")
STEP_MODEL_FIELDS = (
    *FWDKINEMATICS_MODEL_FIELDS,
    "dof_armature",
    "dof_damping",
    "jnt_stiffness",
    "jnt_stiffnesspoly",
    "qpos_spring",
    "tendon_stiffness",
    "tendon_stiffnesspoly",
    "tendon_damping",
    "tendon_dampingpoly",
    "tendon_lengthspring",
    "tendon_solref_lim",
    "tendon_solimp_lim",
    "tendon_solref_fri",
    "tendon_solimp_fri",
    "tendon_frictionloss",
    *BackwardFields.CONSTRAINT_ROW,
    "geom_friction",
    "pair_friction",
    *BackwardFields.FLEX_SMOOTH,
    "flex_radius",
    *BackwardFields.FLEX_MATERIAL,
)


@wp.func
def _next_velocity3(
    # Data in:
    qvel_in: wp.array2d[float],
    # In:
    qacc_step_in: wp.array2d[float],
    worldid: int,
    dofadr: int,
    timestep: float,
    # Data out:
    qvel_out: wp.array2d[float],
) -> wp.vec3:
    """Writes and returns the next velocities of three consecutive dofs."""
    return wp.vec3(
        forward.next_velocity(qvel_in, worldid, dofadr, timestep, qacc_step_in[worldid, dofadr], 1.0, qvel_out),
        forward.next_velocity(qvel_in, worldid, dofadr + 1, timestep, qacc_step_in[worldid, dofadr + 1], 1.0, qvel_out),
        forward.next_velocity(qvel_in, worldid, dofadr + 2, timestep, qacc_step_in[worldid, dofadr + 2], 1.0, qvel_out),
    )


@wp.kernel
def _next_position_velocity(
    # Model:
    opt_timestep: wp.array[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    # In:
    qacc_step_in: wp.array2d[float],
    # Data out:
    qpos_out: wp.array2d[float],
    qvel_out: wp.array2d[float],
):
    """Replay the qvel and qpos updates together for Warp autodiff."""
    worldid, jntid = wp.tid()
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    jnttype = jnt_type[jntid]
    qadr = jnt_qposadr[jntid]
    dadr = jnt_dofadr[jntid]
    qvel_lin = wp.vec3(0.0, 0.0, 0.0)
    qvel_ang = wp.vec3(0.0, 0.0, 0.0)

    if jnttype == JointType.FREE:
        qvel_lin = _next_velocity3(qvel_in, qacc_step_in, worldid, dadr, dt, qvel_out)
        qvel_ang = _next_velocity3(qvel_in, qacc_step_in, worldid, dadr + 3, dt, qvel_out)
    elif jnttype == JointType.BALL:
        qvel_ang = _next_velocity3(qvel_in, qacc_step_in, worldid, dadr, dt, qvel_out)
    else:
        v = forward.next_velocity(qvel_in, worldid, dadr, dt, qacc_step_in[worldid, dadr], 1.0, qvel_out)
        qvel_lin = wp.vec3(v, 0.0, 0.0)

    forward.next_position(qpos_in, jnttype, qadr, dt, worldid, qvel_lin, qvel_ang, qpos_out)


@wp.kernel(enable_backward=False)
def _implicit_free_body_backward(
    # Model:
    opt_timestep: wp.array[float],
    body_dofadr: wp.array[int],
    body_freeadr: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    xpos_in: wp.array2d[wp.vec3],
    xquat_in: wp.array2d[wp.quat],
    subtree_com_in: wp.array2d[wp.vec3],
    crb_in: wp.array2d[vec10],
    # In:
    free_block: wp.array2d[mat66],
    qacc_step_in: wp.array2d[float],
    adj_qacc_step: wp.array2d[float],
    # Out:
    adj_efc_Ma_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    adj_dof_out: wp.array2d[float],
):
    """Transposes the free-body solve and contracts its gyroscopic state derivatives."""
    worldid, freeid = wp.tid()
    bodyid = body_freeadr[freeid]
    dofadr = body_dofadr[bodyid]
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    R = math.quat_to_mat(xquat_in[worldid, bodyid])
    crb = crb_in[worldid, bodyid]
    mass = crb[9]
    Iw = wp.mat33(crb[0], crb[3], crb[4], crb[3], crb[1], crb[5], crb[4], crb[5], crb[2])
    s = subtree_com_in[worldid, bodyid] - xpos_in[worldid, bodyid]
    velocity = wp.vec3(qvel_in[worldid, dofadr + 3], qvel_in[worldid, dofadr + 4], qvel_in[worldid, dofadr + 5])
    lin, rot = math.free_bias_vel_blocks(mass, R, Iw, s, velocity)

    # Match forward._implicit_free_body.
    A = free_block[worldid, freeid]
    for r in range(3):
        for c in range(3):
            A[r, 3 + c] += -dt * mass * lin[r, c]
            A[3 + r, 3 + c] += dt * rot[r, c]

    factor, pivot, ok = math.lu_factor_6x6(wp.transpose(A))
    if not ok:
        return
    qacc_step_bar = vec6(0.0)
    for r in range(6):
        qacc_step_bar[r] = adj_qacc_step[worldid, dofadr + r]
    Ma_bar = math.lu_solve_6x6(factor, pivot, qacc_step_bar)
    for r in range(6):
        adj_efc_Ma_out[worldid, dofadr + r] = Ma_bar[r]

    linear_bar = wp.vec3(Ma_bar[0], Ma_bar[1], Ma_bar[2])
    angular_bar = wp.vec3(Ma_bar[3], Ma_bar[4], Ma_bar[5])
    angular_acceleration = wp.vec3(
        qacc_step_in[worldid, dofadr + 3], qacc_step_in[worldid, dofadr + 4], qacc_step_in[worldid, dofadr + 5]
    )
    # Bias is quadratic in velocity, so d(B(v)*a)/dv = B(a).
    lin_acc, rot_acc = math.free_bias_vel_blocks(mass, R, Iw, s, angular_acceleration)
    velocity_bar = dt * (mass * (wp.transpose(lin_acc) @ linear_bar) - wp.transpose(rot_acc) @ angular_bar)
    # R, Iw and s rotate together for a rigid subtree. Only the linear block changes
    # in world coordinates; the angular block is invariant in the body's frame.
    rotation_bar = wp.transpose(R) @ wp.cross(linear_bar, -dt * mass * (lin @ angular_acceleration))
    for r in range(3):
        adj_qvel_out[worldid, dofadr + 3 + r] += velocity_bar[r]
        adj_dof_out[worldid, dofadr + 3 + r] += rotation_bar[r]


@wp.func
def _rotation_contract(q: wp.quat, v: wp.vec3, dt: float, seed: wp.quat):
    return wp.dot(math.quat_integrate(q, v, dt), seed)


@cache_kernel
def _advance_block(nv: int, nC: int, saved_diagonal: bool = False, free_then_scalar: bool = False):
    """Reverse the state update and the velocity solve within one warp."""
    lanes = 32
    diagonal = nC == nv
    bordered = not diagonal and nv > lanes
    scatter = None if diagonal else solver_bwd.scatter_mass(nC, lanes)
    solve = solver_bwd.bordered_solve(nv) if bordered else None

    @wp.kernel(
        module="unique",
        enable_backward=False,
        grid_stride=False,
        **util_bwd.register_limit(128),
        module_options={"max_unroll": 32 if bordered else 16},
    )
    def kernel(
        # Model:
        opt_timestep: wp.array[float],
        jnt_type: wp.array[int],
        jnt_qposadr: wp.array[int],
        jnt_dofadr: wp.array[int],
        dof_jntid: wp.array[int],
        M_rownnz: wp.array[int],
        M_rowadr: wp.array[int],
        M_colind: wp.array[int],
        M_hinit_i: wp.array[int],
        M_mulm_rowadr: wp.array[int],
        M_mulm_entry: wp.array[wp.uint64],
        # Data in:
        nefc_in: wp.array[int],
        qpos_in: wp.array2d[float],
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        M_in: wp.array2d[float],
        # In:
        Q: wp.array2d[float],
        qacc_step_in: wp.array2d[float],
        qpos_grad: wp.array2d[float],
        qvel_grad: wp.array2d[float],
        # Out:
        qacc_grad_out: wp.array2d[float],
        res_qpos_out: wp.array2d[float],
        res_qvel_out: wp.array2d[float],
        adj_qpos_out: wp.array2d[float],
        adj_qvel_out: wp.array2d[float],
        hessian_rhs_out: wp.array2d[float],
        adj_efc_Ma_out: wp.array2d[float],
        delta_out: wp.array2d[float],
    ):
        w, lane = wp.tid()
        dt = opt_timestep[w % opt_timestep.shape[0]]
        if wp.static(not diagonal):
            matrix = wp.tile_zeros((nv, nv), dtype=float, storage="shared")
            if wp.static(saved_diagonal):
                scatter(M_colind, M_hinit_i, M_in, w, lane, matrix)
                for it in range(wp.static((nv + lanes - 1) // lanes)):
                    i = lane + it * wp.static(lanes)
                    qii = Q[w, wp.min(i, wp.static(nv - 1))]
                    wp.tile_scatter_masked(matrix, i, i, qii, i < wp.static(nv))
            else:
                scatter(M_colind, M_hinit_i, Q, w, lane, matrix)

        # Reverse q' = integrate(q, v', dt), then v' = v + dt * a_int.
        # Each lane owns a DOF, even across a quaternion that straddles a warp.
        rhs = wp.tile_empty(shape=(nv,), dtype=float, storage="shared")
        velocity_seed = wp.vec2()
        for it in range(wp.static((nv + lanes - 1) // lanes)):
            i = lane + it * wp.static(lanes)
            value = float(0.0)
            if i < wp.static(nv):
                if wp.static(free_then_scalar):
                    # The leading free joint has four quaternion coordinates. Every
                    # later joint is scalar and lies one slot past its DOF in qpos.
                    rotating = i >= 3 and i < 6
                    start = wp.where(rotating, 3, i)
                    q = start + int(i >= 6)
                else:
                    j = dof_jntid[i]
                    kind = jnt_type[j]
                    q = jnt_qposadr[j]
                    start = jnt_dofadr[j]
                    rotating = kind == JointType.BALL or (kind == JointType.FREE and i >= start + 3)
                    if rotating and kind == JointType.FREE:
                        q += 3
                        start += 3
                dv = qvel_grad[w, i]
                if rotating:
                    rot = wp.quat(qpos_in[w, q], qpos_in[w, q + 1], qpos_in[w, q + 2], qpos_in[w, q + 3])
                    seed = wp.quat(qpos_grad[w, q], qpos_grad[w, q + 1], qpos_grad[w, q + 2], qpos_grad[w, q + 3])
                    angular = wp.vec3()
                    for k in range(3):
                        angular[k] = qvel_in[w, start + k] + dt * qacc_step_in[w, start + k]
                    dq, domega, _dt, _seed = wp.grad(_rotation_contract)(rot, angular, dt, seed)
                    if i == start:
                        for k in range(4):
                            adj_qpos_out[w, q + k] = dq[k]
                            res_qpos_out[w, q + k] = 0.0
                    dv += domega[i - start]
                else:
                    k = q + i - start
                    g = qpos_grad[w, k]
                    adj_qpos_out[w, k] = g
                    res_qpos_out[w, k] = 0.0
                    dv += dt * g
                adj_qvel_out[w, i] = dv
                velocity_seed[it] = dv
                res_qvel_out[w, i] = 0.0
                delta_out[w, i] = qacc_in[w, i] - qacc_step_in[w, i]
                value = dt * dv
                if wp.static(diagonal):
                    # Like the forward compact solve, keep the sign of each diagonal.
                    # Positive velocity feedback can make Q indefinite even for one DOF.
                    value = (1.0 / Q[w, i]) * value
            wp.tile_scatter_masked(rhs, i, value, i < wp.static(nv))

        if wp.static(bordered):
            pivots = wp.tile_empty(shape=(6, wp.static(lanes + 4)), dtype=float, storage="shared")
            columns = wp.tile_empty(shape=(wp.static(nv - lanes), wp.static(lanes + 4)), dtype=float, storage="shared")
            solve(matrix, rhs, lane, pivots, columns)
        elif wp.static(not diagonal):
            wp.tile_cholesky_inplace(matrix, fill_mode="upper")
            wp.tile_cholesky_solve_inplace(matrix, rhs, fill_mode="upper")
        unconstrained = not nefc_in or nefc_in[w] == 0
        for it in range(wp.static((nv + lanes - 1) // lanes)):
            i = lane + it * wp.static(lanes)
            if i < wp.static(nv):
                diag = M_rowadr[i] + M_rownnz[i] - 1
                Ma_bar = rhs[i]
                adj_efc_Ma_out[w, i] = Ma_bar
                # For scalar transmissions Q - M is diagonal. Recover M @ Ma_bar from the solve.
                # When damping dominates inertia by more than three bits, the subtraction
                # loses precision. Gather that row of M directly from the forward layout.
                mass = M_in[w, diag]
                shift = Q[w, i if wp.static(saved_diagonal) else diag] - mass
                if unconstrained:
                    # H = M. Add Ma_bar directly to lambda after solving for the direct seed.
                    qacc_bar = float(0.0)
                elif wp.static(diagonal):
                    qacc_bar = mass * Ma_bar
                elif wp.abs(shift) > 8.0 * mass:
                    qacc_bar = float(0.0)
                    for k in range(M_mulm_rowadr[i], M_mulm_rowadr[i + 1]):
                        col, adr = support.mul_m_indices(M_mulm_entry[k])
                        qacc_bar += M_in[w, adr] * rhs[col]
                else:
                    qacc_bar = dt * velocity_seed[it] - shift * Ma_bar
                hessian_rhs_out[w, i] = qacc_bar + qacc_grad_out[w, i]
                qacc_grad_out[w, i] = 0.0

    return kernel


@wp.kernel(enable_backward=False)
def _acceleration_seed(
    # Data in:
    nefc_in: wp.array[int],
    # In:
    uses_velocity_solve: bool,
    # Out:
    qacc_grad_out: wp.array2d[float],
    hessian_rhs_out: wp.array2d[float],
):
    w, i = wp.tid()
    value = qacc_grad_out[w, i]
    if not uses_velocity_solve or (nefc_in and nefc_in[w] > 0):
        value += hessian_rhs_out[w, i]
    hessian_rhs_out[w, i] = value
    qacc_grad_out[w, i] = 0.0


def _can_tile_advance(m: Model, d: Data, integration: SavedIntegration):
    # A compact block has no factor storage. In a mixed layout let factor_solve_i
    # select the forward solver for each block, including signed scalar divides.
    return (
        d.qpos.device.is_cuda
        and 0 < m.nv <= solver_bwd.MAX_TILED_NV
        and (m.nC == m.nv or m.qLD_block_total == m.Minv_block_total)
        and integration.Q is not None
        and integration.free_block is None
        and not (m.ntendon or m.nflex)
    )


@event_scope
def _integration_backward(
    m: Model, d_out: Data, d_bwd: Data, bc: BackwardContext, integration: SavedIntegration
) -> wp.array:
    """Reverse integration and return the right-hand side for the Hessian solve.

    Reverse the position update into adj_qvel. An explicit velocity update
    contributes dt * adj_qvel to the seed on the solver's qacc. For the velocity
    system Q @ qacc_step = efc.Ma, solve Q.T @ adj_efc_Ma = dt * adj_qvel
    and propagate M.T @ adj_efc_Ma to qacc. In worlds with no rows H = M, so
    pass only the direct qacc seed and let solve_backward add adj_efc_Ma to lambda.
    """
    nworld, nv = d_bwd.nworld, m.nv
    qacc_step = integration.qacc_step
    if _can_tile_advance(m, d_bwd, integration):
        free_then_scalar = bc.model_info is not None and bc.model_info.free_then_scalar
        wp.launch_tiled(
            _advance_block(nv, m.nC, m.nC != nv and integration.Q.shape[1] == nv, free_then_scalar),
            dim=nworld,
            block_dim=32,
            inputs=[
                m.opt.timestep,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.dof_jntid,
                m.M_rownnz,
                m.M_rowadr,
                m.M_colind,
                m.M_hinit_i,
                m.M_mulm_rowadr,
                m.M_mulm_entry,
                d_bwd.nefc if d_bwd.njmax else None,
                d_bwd.qpos,
                d_bwd.qvel,
                d_bwd.qacc,
                d_bwd.M,
                integration.Q,
                qacc_step,
                d_out.qpos.grad,
                d_out.qvel.grad,
            ],
            outputs=[
                d_out.qacc.grad,
                bc.res_qpos,
                bc.res_qvel,
                bc.adj_qpos,
                bc.adj_qvel,
                bc.adj_qacc,
                bc.adj_efc_Ma,
                bc.qacc_delta,
            ],
        )
        return bc.adj_qacc

    # Only the staged integrator accumulates into scratch. The tiled kernel
    # initializes its outputs and consumes the acceleration seed itself.
    io_bwd.reset(m, bc)

    wp.launch(
        _next_position_velocity,
        dim=(nworld, m.njnt),
        inputs=[m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, d_bwd.qvel, qacc_step],
        # next_position writes through its output array during the reverse replay.
        outputs=[bc.qpos, bc.qvel],
        adj_inputs=[None, None, None, None, bc.adj_qpos, bc.adj_qvel, bc.adj_qacc_step],
        adj_outputs=[d_out.qpos.grad, d_out.qvel.grad],
        adjoint=True,
    )

    if integration.Q is not None:
        smooth.factor_solve_i(
            m, d_bwd, integration.Q, bc.qLD, bc.qLDiagInv, bc.adj_efc_Ma, bc.adj_qacc_step, store_factor=False
        )
        if integration.free_block is not None:
            wp.launch(
                _implicit_free_body_backward,
                dim=(nworld, m.body_freeadr.size),
                inputs=[
                    m.opt.timestep,
                    m.body_dofadr,
                    m.body_freeadr,
                    d_bwd.qvel,
                    d_bwd.xpos,
                    d_bwd.xquat,
                    d_bwd.subtree_com,
                    d_bwd.crb,
                    integration.free_block,
                    qacc_step,
                    bc.adj_qacc_step,
                ],
                outputs=[bc.adj_efc_Ma, bc.adj_qvel, bc.adj_dof],
            )
            smooth_bwd.free_gyro_vjp(m, d_bwd, qacc_step, bc.adj_efc_Ma)
            wp.launch(
                smooth_bwd.dof_to_qpos,
                dim=(nworld, m.njnt),
                inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, bc.adj_dof],
                outputs=[bc.adj_qpos],
            )
        if d_bwd.njmax:
            support.mul_m(m, d_bwd, bc.adj_qacc, bc.adj_efc_Ma)

        hessian_rhs = bc.adj_qacc
        # The direct mass VJP is adj_efc_Ma.T @ dM @ (qacc - qacc_step).
        # Position and parameter reverses consume this for both implicitfast and Euler damping.
        wp.launch(util_bwd.sub_cols, dim=(nworld, nv), inputs=[d_bwd.qacc, qacc_step], outputs=[bc.qacc_delta])

    else:
        # In the explicit update qacc_step is the solver's qacc.
        hessian_rhs = bc.adj_qacc_step
        # Later VJPs have no direct integration-mass contribution without a solve.
        bc.adj_efc_Ma.zero_()
        bc.qacc_delta.zero_()

    wp.launch(
        _acceleration_seed,
        dim=(nworld, nv),
        inputs=[d_bwd.nefc if d_bwd.njmax else None, integration.Q is not None],
        outputs=[d_out.qacc.grad, hessian_rhs],
    )
    return hessian_rhs


_MODEL_CACHE: dict[int, ModelInfo] = {}


def _model_info(m: Model) -> ModelInfo:
    """Validate the compiled model once and cache its read-only indices."""
    key = id(m)
    cached = _MODEL_CACHE.get(key)
    if cached is not None and cached.m_ref() is m:
        return cached
    if wp.get_device().is_capturing:
        raise NotImplementedError("run a taped step with this model before CUDA graph capture")

    reasons = []
    actuator = None
    unsupported_parameters = set()
    if m.nflex:
        reasons.extend(smooth_flex_bwd.model_reasons(m))
    if (
        m.nu != m.nactuator
        or np.any(m.actuator_ctrlnum.numpy() != 1)
        or not np.array_equal(m.actuator_ctrladr.numpy(), np.arange(m.nactuator))
    ):
        reasons.append("non-identity actuator/control mapping (requires one control per actuator in actuator order)")
    if m.ntendon:
        wrapping = m.wrap_type.numpy()
        if np.any(wrapping == WrapType.SPOOL):
            reasons.append("spool tendon wrapping")
        wrapped = np.isin(wrapping, (WrapType.SPHERE, WrapType.CYLINDER))
        if np.any(wrapped[:-1] & wrapped[1:]):
            reasons.append("multi-geom tendon wrapping")
        if np.any(m.tendon_armature.numpy() != 0.0):
            reasons.append("tendon armature")
        if np.any(m.tendon_actfrclimited.numpy()):
            reasons.append("aggregate tendon actuator force limits")
        tendon_actuators = m.actuator_trntype.numpy() == TrnType.TENDON
        if np.any(m.actuator_armature.numpy()[:, tendon_actuators] != 0.0):
            reasons.append("tendon actuator armature")
    if m.nplastic:
        reasons.append("plastic joint state")
    if m.has_fluid:
        reasons.append("fluid-capable models")
    if np.any(m.jnt_actgravcomp.numpy() != 0):
        reasons.append("gravity compensation routed to an actuator (jnt_actgravcomp)")
    if m.body_freeadr.size:
        dofadr = m.body_dofadr.numpy()[m.body_freeadr.numpy()]
        rowadr, rownnz, colind = m.M_rowadr.numpy(), m.M_rownnz.numpy(), m.M_colind.numpy()
        for adr in dofadr:
            for row in range(adr + 3, adr + 6):
                columns = colind[rowadr[row] : rowadr[row] + rownnz[row]]
                if not np.isin(np.arange(adr, adr + 3), columns).all():
                    unsupported_parameters.add("body_ipos")
                if not np.isin(np.arange(adr + 3, row + 1), columns).all():
                    unsupported_parameters.add("body_iquat")
    jnt_type = m.jnt_type.numpy()
    if m.nu:
        trntype = m.actuator_trntype.numpy()
        gaintype = m.actuator_gaintype.numpy()
        biastype = m.actuator_biastype.numpy()
        dyntype = m.actuator_dyntype.numpy()
        stateful = m.actuator_actadr.numpy() >= 0
        if not np.isin(trntype, (TrnType.JOINT, TrnType.TENDON)).all():
            reasons.append("actuator transmission other than joint or tendon")
        if (
            not np.isin(gaintype, (GainType.FIXED, GainType.AFFINE, GainType.MUSCLE)).all()
            or not np.isin(biastype, (BiasType.NONE, BiasType.AFFINE, BiasType.MUSCLE)).all()
        ):
            reasons.append("unsupported actuator gain/bias (DC-motor/user)")
        jnt_ids = m.actuator_trnid.numpy()[:, 0][trntype == TrnType.JOINT]
        if jnt_ids.size and np.any((jnt_type[jnt_ids] == JointType.FREE) | (jnt_type[jnt_ids] == JointType.BALL)):
            reasons.append("actuator on a FREE/BALL joint (quaternion-dependent transmission length)")

        # Scalar transmissions read the live fixed or affine coefficients in the
        # joint kernel. Muscle forces still need the general actuator derivative.
        if (
            m.na == 0
            and np.all(trntype == TrnType.JOINT)
            and np.all(gaintype != GainType.MUSCLE)
            and np.all(biastype != BiasType.MUSCLE)
            and len(np.unique(jnt_ids)) == m.nu
        ):
            ids = np.full(m.njnt, -1, np.int32)
            ids[jnt_ids] = np.arange(m.nu)
            actuator = wp.array(ids, device=m.body_parentid.device)
        scalar_dynamics = np.isin(dyntype, (DynType.INTEGRATOR, DynType.FILTER, DynType.FILTEREXACT, DynType.MUSCLE))
        if np.any(stateful & (~scalar_dynamics | (m.actuator_actnum.numpy() != 1))):
            reasons.append("non-scalar or user/DC-motor activation dynamics")
        if m.nhistory and np.any(m.actuator_history.numpy()[..., 0] > 0):
            reasons.append("actuator control history/delay")
    if reasons:
        raise NotImplementedError("unsupported model features: " + ", ".join(reasons))

    reference = weakref.ref(m, lambda _: _MODEL_CACHE.pop(key, None))
    body_dofmask = None
    if m.is_sparse and 0 < m.nv <= solver_bwd.MAX_TILED_NV:
        # Put the last DOF in the low bit to match the sparse Jacobian's column order.
        shifts = np.arange(m.nv, dtype=np.uint64)[::-1]
        masks = m.body_isdofancestor.numpy()[:, : m.nv].astype(np.uint64) @ (np.uint64(1) << shifts)
        body_dofmask = wp.array(masks, dtype=wp.uint64, device=m.body_parentid.device)
    # The integration and Jacobian kernels need only the coordinate layout.
    # Each later scalar joint adds one entry to both vectors, even in a separate tree.
    free_then_scalar = bool(
        m.njnt and jnt_type[0] == JointType.FREE and np.all(np.isin(jnt_type[1:], (JointType.HINGE, JointType.SLIDE)))
    )
    info = ModelInfo(reference, frozenset(unsupported_parameters), actuator, body_dofmask, free_then_scalar)
    info = smooth_bwd.rne_indices(m, info, jnt_type)
    _MODEL_CACHE[key] = info
    return info


def _check_parameter_layout(m: Model, info: ModelInfo):
    # Requested parameters may change after the topology check.
    unsupported = sorted(name for name in info.limitations if vars(m)[name].requires_grad)
    if unsupported:
        names = ", ".join(unsupported)
        raise NotImplementedError(f"{names} gradients require a free-body mass layout without missing couplings")


def _assert_step_supported(m: Model):
    """Rejects configurations without a complete analytic backward."""
    if m.opt.solver != SolverType.NEWTON:
        raise NotImplementedError("step supports only the Newton solver")
    if m.opt.iterations <= 0:
        raise NotImplementedError("step requires solver iterations > 0")
    if m.opt.noslip_iterations > 0:
        raise NotImplementedError("step does not support the noslip solver")
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("step does not support sleep")
    if m.opt.enableflags & EnableBit.PRIMALNOSLIP:
        raise NotImplementedError("step does not support primal noslip")
    if m.nactuator and m.opt.disableactuator:
        raise NotImplementedError("step does not support disabled actuator groups")
    if m.geom_friction.requires_grad and m.opt.fricmix != FricMix.MAX:
        raise NotImplementedError("geom_friction gradients require maximum friction mixing")
    if m.opt.integrator not in (IntegratorType.EULER, IntegratorType.IMPLICITFAST):
        raise NotImplementedError("step supports only Euler and implicitfast")
    if m.opt.cone not in (ConeType.ELLIPTIC, ConeType.PYRAMIDAL):
        raise NotImplementedError("step supports only elliptic and pyramidal cones")
    if m.flg_adhesion:
        raise NotImplementedError("step does not support adhesion")
    if m.flg_surfacevel:
        raise NotImplementedError("step does not support surface velocity")
    if not m.opt.run_collision_detection:
        raise NotImplementedError("step does not support caller-supplied contacts (run_collision_detection=False)")
    if m.eq_connect_adr.size or m.eq_wld_adr.size:
        raise NotImplementedError("step does not support connect/weld equality")
    callbacks = []
    if not (m.opt.disableflags & DisableBit.ACTUATION):
        callbacks.append("control")
        if m.nactuator:
            callbacks.extend(("act_dyn", "act_gain", "act_bias"))
    if (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER):
        callbacks.append("passive")
    for name in callbacks:
        if vars(m.callback)[name]:
            raise NotImplementedError(f"step does not support the {name} callback")


def _kinematics_supported(m: Model, d: Data) -> tuple[str, ...]:
    if m.opt.enableflags & EnableBit.SLEEP:
        return ("sleep",)
    return ()


def _step_supported(m: Model, d: Data, d_out: Data | None = None) -> tuple[str, ...]:
    """Reject features whose contribution to the residual is not yet differentiated."""
    if d_out is None or d_out is d:
        return ("pass a separate d_out for each recorded step",)
    try:
        _assert_step_supported(m)
        _check_parameter_layout(m, _model_info(m))
        if d.naconmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
            if (m.opt.enableflags & EnableBit.SPECULATIVE) and not (m.opt.disableflags & DisableBit.NATIVECCD):
                return ("speculative contacts",)
            if m.callback.contactfilter:
                return ("contactfilter callback",)
            collision_primitive_bwd.assert_collision_supported(m)
    except NotImplementedError as error:
        return (str(error),)
    return ()


@wp.kernel(enable_backward=False)
def _write_state(
    # In:
    adj_qpos: wp.array2d[float],
    adj_qvel: wp.array2d[float],
    res_qpos: wp.array2d[float],
    res_qvel: wp.array2d[float],
    # Out:
    qpos_grad_out: wp.array2d[float],
    qvel_grad_out: wp.array2d[float],
    next_qpos_grad_out: wp.array2d[float],
    next_qvel_grad_out: wp.array2d[float],
):
    w, i = wp.tid()
    # adj_* already includes the IFT sign for fused RNE. Apply the minus
    # sign for constraint and staged RNE terms here, once per input.
    next_qpos_grad_out[w, i] = 0.0
    qpos_grad_out[w, i] += adj_qpos[w, i] - res_qpos[w, i]
    if i < adj_qvel.shape[1]:
        next_qvel_grad_out[w, i] = 0.0
        qvel_grad_out[w, i] += adj_qvel[w, i] - res_qvel[w, i]


def _write_inputs(m: Model, d_in: Data, d_out: Data, bc: BackwardContext):
    """Consume the output state and propagate gradients through the state handoff."""
    wp.launch(
        _write_state,
        dim=d_in.qpos.shape,
        inputs=[bc.adj_qpos, bc.adj_qvel, bc.res_qpos, bc.res_qvel],
        outputs=[d_in.qpos.grad, d_in.qvel.grad, d_out.qpos.grad, d_out.qvel.grad],
    )
    if m.nmocap:
        wp.launch(
            util_bwd.accum_cols, dim=d_in.mocap_pos.shape, inputs=[bc.adj_mocap_pos], outputs=[d_in.mocap_pos.grad]
        )
        wp.launch(
            util_bwd.accum_cols, dim=d_in.mocap_quat.shape, inputs=[bc.adj_mocap_quat], outputs=[d_in.mocap_quat.grad]
        )
    if d_out.act_dot.grad is not None:
        d_out.act_dot.grad.zero_()

    # Activation dynamics write their result into the activation seed.
    if m.na:
        io_bwd.accumulate_copies(d_in, d_out, ("act",))


def _kinematics_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data, bc: BackwardContext, *, step: bool = False):
    """Map the recorded pose, tendon and flex gradients to configuration and mocap inputs."""
    smooth_bwd.kinematics_backward(m, d_in, d_out, d_bwd)
    if m.ntendon:
        if step:
            # Combine output and constraint seeds in one tendon geometry reverse.
            # The final writeback subtracts residual gradients.
            for field, residual in ((d_out.ten_length, bc.res_ten_length), (d_out.ten_J, bc.res_ten_J)):
                if field.grad is not None:
                    wp.launch(util_bwd.sub_cols, dim=field.shape, inputs=[residual, field.grad], outputs=[residual])
        else:
            smooth_tendon_bwd.kinematics_vjp(m, d_bwd, d_out.ten_length.grad, d_out.ten_J.grad, d_in.qpos.grad, bc)
        for field in (d_out.ten_length, d_out.ten_J):
            if field.grad is not None:
                field.grad.zero_()
    if m.nflex:
        for field, nodes in ((d_out.flexvert_xpos, False), (d_out.flexnode_xpos, True)):
            if field.grad is not None and field.size:
                smooth_flex_bwd.scatter_vertex_gradients(m, d_bwd, bc, field.grad, d_in.qpos.grad, nodes=nodes)
                field.grad.zero_()


def _uses_velocity_solve(m: Model) -> bool:
    """Whether the integrator uses a velocity solve, including Euler damping."""
    if m.opt.integrator == IntegratorType.EULER:
        return not (m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER))
    if m.opt.integrator == IntegratorType.IMPLICITFAST:
        flags = DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER
        return (m.opt.disableflags & flags) != flags
    return False


def _step_callbacks(step: SavedStep):
    """Borrow integration arrays at the forward kernels that produce or consume them."""
    m, d, integration = step.m, step.d_out, step.integration
    if not m.nv or not _uses_velocity_solve(m):
        return {}

    def save_qacc_step(args):
        integration.qacc_step = args["qacc_step_in"]

    def save_euler(args):
        integration.Q = args["M_integration_out"]

    def save_implicit(args):
        integration.Q = args["qDeriv_out"]

    def save_free_block(args):
        integration.free_block = args["block_in"]

    warn = bool(int(m.opt.warn_overflow) & OverflowType.BADQACC)
    # Match forward.advance. It checks the solver's qacc for bad values
    # and advances with the separate acceleration from the velocity solve.
    callbacks = {forward._next_velocity(False, True, warn, True): save_qacc_step}
    if m.opt.integrator == IntegratorType.EULER:
        callbacks[forward._euler_damp_qfrc(False)] = save_euler
    else:
        flags = m.opt.disableflags
        actuator = m.nactuator and not (flags & DisableBit.ACTUATION)
        if actuator or not (flags & DisableBit.DAMPER):
            callbacks[derivative._qderiv_actuator_passive(False)] = save_implicit
        else:
            integration.Q = d.M
        if m.body_freeadr.size:
            callbacks[forward._implicit_free_body] = save_free_block
    return callbacks


def _record_integrator(integrator: IntegratorType, _tape: wp.Tape | None, m: Model, d: Data) -> diff.Recording | None:
    """Refresh a step's integration arrays when replay uses the saved qacc and efc.Ma."""
    if m.opt.integrator != integrator or (m.opt.enableflags & EnableBit.SLEEP):
        return None
    steps = io_bwd.step_replays(m, d)
    return diff.Recording(steps, _step_callbacks) if steps else None


# Checkpoint replay calls the integrator outside the tape to refresh values saved by step.
# Pass record= directly. The decorator would treat the callback as the backward function.
diff.register_adjoint("euler", record=functools.partial(_record_integrator, IntegratorType.EULER))
diff.register_adjoint("implicit", record=functools.partial(_record_integrator, IntegratorType.IMPLICITFAST))


@wp.kernel(enable_backward=False)
def _save_diagonal(
    # Model:
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    # In:
    Q: wp.array2d[float],
    # Out:
    diagonal_out: wp.array2d[float],
):
    w, i = wp.tid()
    diagonal_out[w, i] = Q[w, M_rowadr[i] + M_rownnz[i] - 1]


def _save_step_outputs(step: SavedStep):
    """Keep only the distinct entries of the tiled velocity matrix."""
    io_bwd.save_step_outputs(step)
    m, d, integration = step.m, step.d_out, step.integration
    if not step.compact or not _can_tile_advance(m, d, integration):
        return
    # With no tendons, fluid, or gyroscopic block, every supported force
    # derivative is diagonal. Keep the actual diagonal including clamp effects.
    if m.nC > m.nv and integration.Q is not d.M:
        diagonal = wp.empty_like(d.qvel, requires_grad=False)
        wp.launch(
            _save_diagonal, dim=diagonal.shape, inputs=[m.M_rownnz, m.M_rowadr, integration.Q], outputs=[diagonal]
        )
        integration.Q = diagonal


def _record_step(tape: wp.Tape | None, m: Model, d: Data, d_out: Data | None = None) -> diff.Recording | None:
    """Save a new step or refresh the steps that share these buffers."""
    if tape is None:
        steps = io_bwd.step_replays(m, d_out, d_in=d)
        if not steps:
            return None
    else:
        if wp.get_device().is_capturing:
            reasons = _step_supported(m, d, d_out)
            if reasons:
                raise NotImplementedError(", ".join(reasons))
        steps = (io_bwd.save_step_inputs(tape, m, d, d_out, _model_info(m), STEP_MODEL_FIELDS),)
    return diff.Recording(steps, _step_callbacks, _save_step_outputs)


def _record_kinematics(tape: wp.Tape | None, m: Model, d: Data) -> diff.Recording | None:
    """Save the configuration and poses needed by the kinematics adjoint."""
    if tape is None:
        return None
    if wp.get_device().is_capturing:
        reasons = _kinematics_supported(m, d)
        if reasons:
            raise NotImplementedError(", ".join(reasons))
    fk = io_bwd.save_kinematics_inputs(tape, m, d)
    return diff.Recording((fk,), save_outputs=io_bwd.save_kinematics_outputs)


@diff.register_adjoint(
    "fwd_kinematics",
    in_fields=FWDKINEMATICS_IN_FIELDS,
    out_fields=FWDKINEMATICS_OUT_FIELDS,
    model_fields=FWDKINEMATICS_MODEL_FIELDS,
    supported=_kinematics_supported,
    record=_record_kinematics,
)
@event_scope
def fwd_kinematics_backward(fk: SavedFwdKinematics):
    """Project body, site, tendon and flex output gradients at the recorded configuration."""
    m, d, bc = fk.m, fk.d_out, fk.context
    d_bwd = fk.d_bwd
    step = fk.previous_step
    if step and d_bwd is d and step.shared_fields:
        if m.ntendon or m.nflex:
            # Attachment buffers can be shared even when the joint frames are retained.
            d_bwd = io_bwd.replay_kinematics(m, d, d_bwd, bc)
        elif not step.shared_fields.isdisjoint(BackwardFields.KINEMATICS_SAVED):
            # A rigid pose VJP reads only body poses and joint frames.
            d_bwd = io_bwd.kinematics_data(m, d, d_bwd, bc)
            smooth.kinematics1(m, d_bwd)
    if not (m.ntendon or m.nflex):
        smooth_bwd.kinematics_backward(m, d, d, d_bwd)
        return
    io_bwd.prepare_kinematics(m, d, bc)
    if m.nmocap:
        bc.adj_mocap_pos.zero_()
        bc.adj_mocap_quat.zero_()
    _kinematics_backward(m, d, d, d_bwd, bc)
    if m.nmocap:
        wp.launch(util_bwd.accum_cols, dim=d.mocap_pos.shape, inputs=[bc.adj_mocap_pos], outputs=[d.mocap_pos.grad])
        wp.launch(util_bwd.accum_cols, dim=d.mocap_quat.shape, inputs=[bc.adj_mocap_quat], outputs=[d.mocap_quat.grad])


def _replay_dynamics(step: SavedStep) -> Data:
    """Reconstruct the inputs to the step VJP when steps share forward workspaces."""
    m, d, bc = step.m, step.d_bwd, step.context
    shared = step.shared_fields
    if step.replay_poses or not shared.isdisjoint(BackwardFields.KINEMATICS_SCRATCH) or m.ntendon or m.nflex:
        d = io_bwd.replay_kinematics(m, step.d_out, d, bc)

    # Inertia and velocity depend on the poses, independently of contact detection
    # and row construction. Connect and weld constraints would also read cvel.
    mass = "M" in shared or (step.integration.free_block is not None and "crb" in shared)
    velocity = "cvel" in shared or ("cdof_dot" in shared and not smooth_bwd.use_fused_rne(m, bc.model_info))
    stream = side_stream(d.qpos.device) if (mass or velocity) and not forward.needs_eq_com_vel(m) else None
    with wp.ScopedStream(stream):
        if mass:
            smooth.crb(m, d)
            smooth.tendon_armature(m, d)
        if velocity:
            smooth.com_vel(m, d)

    if "nacon" in shared or any(name.startswith("contact.") for name in shared):
        collision_driver.collision(m, d)
    constraint.make_constraint(m, d)
    if stream is not None:
        wp.wait_stream(stream)

    # Independent joint actuators use the recorded forces and model coefficients directly.
    if bc.model_info.actuator is None:
        smooth.transmission(m, d)
    if "ten_velocity" in shared:
        wp.launch(
            forward._tendon_velocity,
            dim=(d.nworld, m.ntendon),
            inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.qvel, d.ten_J],
            outputs=[d.ten_velocity],
        )
    return d


@diff.register_adjoint(
    "step",
    in_fields=STEP_IN_FIELDS,
    out_fields=STEP_OUT_FIELDS,
    model_fields=STEP_MODEL_FIELDS,
    supported=_step_supported,
    record=_record_step,
)
@event_scope
def step_backward(step: SavedStep):
    """Differentiate the step at its recorded solution without replaying Newton iterations.

    For inputs theta and acceleration a = qacc, the stationarity condition is
    g(a, theta) = M @ a + c - tau - J.T @ f = 0. Reverse integration to get
    the direct input gradients and the acceleration cotangent a_bar. Solve
    H @ lambda = a_bar, then add -d(lambda.T @ g)/dtheta at fixed a and lambda.

    d_bwd pairs the input configuration with the solver and contact data
    from d_out. The original d_in and d_out own the gradients.
    """
    if any(a.requires_grad for a in step.inactive):
        raise RuntimeError("Enable model gradients before recording step.")

    m, bc = step.m, step.context
    d_in, d_out, d_bwd = step.d_in, step.d_out, step.d_bwd
    integration = step.integration
    io_bwd.prepare(m, d_bwd, bc, tiled_advance=_can_tile_advance(m, d_bwd, integration))

    compact = step.compact
    if step.shared_fields and not compact:
        d_bwd = _replay_dynamics(step)
    elif step.replay_poses:
        # Forward ran on d_out. Its fixed geom poses survive the kinematics refresh.
        d_bwd = io_bwd.replay_kinematics(m, d_out, d_bwd, bc)
    d_bwd = io_bwd.solver_data(d_bwd, bc)
    uses_velocity_solve = integration.Q is not None
    stream = None
    # Tendon and flex residuals share scratch with their force derivatives.
    if bc.solver_ctx is not None and not (m.ntendon or m.nflex) and smooth_bwd.use_fused_rne(m, bc.model_info):
        stream = side_stream(d_in.qpos.device)

    # Expand noncontact rows alongside integration. Both must finish before the Hessian solve.
    with wp.ScopedStream(stream):
        hessian_rhs = _integration_backward(m, d_out, d_bwd, bc, integration)
    if compact:
        solver_bwd.noncontact_jacobian(m, d_bwd)
    with wp.ScopedStream(stream, sync_enter=compact):
        solver_bwd.solve_backward(
            m,
            d_bwd,
            hessian_rhs,
            bc,
            adj_efc_Ma=bc.adj_efc_Ma if uses_velocity_solve else None,
            assemble_jacobian=compact,
        )

    if m.nmocap:
        bc.adj_mocap_pos.zero_()
        bc.adj_mocap_quat.zero_()
    if m.ntendon:
        bc.res_ten_length.zero_()
        bc.res_ten_J.zero_()
    if m.nflex:
        bc.res_flexvert_xpos.zero_()
    if step.poses_used:
        _kinematics_backward(m, d_in, d_out, d_bwd, bc, step=True)
    io_bwd.accumulate_copies(d_in, d_out, BackwardFields.USER)

    if stream is not None:
        wp.wait_stream(stream)

    # Both VJPs use bc.lam. Constraints accumulate in res_qpos and res_qvel.
    # Fused RNE subtracts directly into adj_qpos and adj_qvel, so it can run
    # alongside constraints. Staged RNE shares the residual and pose buffers.
    with wp.ScopedStream(stream):
        constraint_bwd.constraint_backward(m, d_bwd, bc, compact=compact)
    smooth_bwd.smooth_backward(
        m, d_in, d_out, d_bwd, integration.qacc_step, bc, uses_velocity_solve=uses_velocity_solve, compact=compact
    )
    if stream is not None:
        wp.wait_stream(stream)
    if m.ntendon:
        smooth_tendon_bwd.forces_backward(m, d_bwd, integration.qacc_step, bc)
        smooth_tendon_bwd.kinematics_backward(m, d_bwd, bc)
    if m.nflex:
        smooth_flex_bwd.flex_backward(m, d_bwd, bc)
    _write_inputs(m, d_in, d_out, bc)
