# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for contact and noncontact constraint residuals."""

import warp as wp
from mujoco_warp._src import (
    collision_core,
    collision_flex,
    constraint,
    island,
    math,
    smooth,
    solver,
    support,
    util_misc,
)
from mujoco_warp._src.types import (
    MJ_MAXVAL,
    MJ_MINMU,
    MJ_MINVAL,
    ConeType,
    ConstraintState,
    ConstraintType,
    Data,
    DeterminismType,
    EqType,
    JointType,
    Model,
    mat43,
    vec5,
    vec10,
    vec12,
)
from mujoco_warp._src.warp_util import cache_kernel, event_scope

from . import (
    collision_convex_bwd,
    collision_flex_bwd,
    collision_primitive_bwd,
    math_bwd,
    smooth_bwd,
    smooth_flex_bwd,
    util_bwd,
)
from .types_bwd import BackwardContext, BackwardFields

wp.set_module_options({"enable_backward": True})
_MAXCONDIM = 6
_MAX_PYRAMID_EDGES = 10


@wp.func
def _geom_friction_vjp(
    # Model:
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    # In:
    geom: wp.vec2i,
    worldid: int,
    friction_bar: vec5,
) -> tuple[wp.vec3, wp.vec3]:
    """Returns both geoms' friction gradients for a contact friction cotangent, with the IFT sign."""
    geom1 = geom[0]
    geom2 = geom[1]
    geom_friction_bar = wp.vec3(friction_bar[0] + friction_bar[1], friction_bar[2], friction_bar[3] + friction_bar[4])
    model_worldid = worldid % geom_friction.shape[0]
    priority1 = geom_priority[geom1]
    priority2 = geom_priority[geom2]
    friction1 = geom_friction[model_worldid, geom1]
    friction2 = geom_friction[model_worldid, geom2]
    grad1 = wp.vec3(0.0)
    grad2 = wp.vec3(0.0)
    for i in range(3):
        if priority1 > priority2 or (priority1 == priority2 and friction1[i] >= friction2[i]):
            if friction1[i] > MJ_MINMU:
                grad1[i] = geom_friction_bar[i]
        else:
            if friction2[i] > MJ_MINMU:
                grad2[i] = geom_friction_bar[i]
    return -grad1, -grad2


@wp.func
def _constraint_contract(
    # In:
    pos: float,
    Jv: float,
    Jlam: float,
    solref: wp.vec2,
    solimp: vec5,
    frictionloss: float,
    invweight: float,
    timestep: float,
    disableflags: int,
    constraint_type: int,
    state: int,
    aref: float,
    force: float,
    D_ref: float,
    Jaref_ref: float,
):
    """Contract -(J @ lambda) with a noncontact row's force at the recorded solution."""
    is_friction = constraint_type == ConstraintType.FRICTION_DOF or constraint_type == ConstraintType.FRICTION_TENDON
    if is_friction:
        if state == ConstraintState.LINEARNEG:
            return -Jlam * frictionloss
        if state == ConstraintState.LINEARPOS:
            return Jlam * frictionloss
    kbi = constraint._contact_kbimp(disableflags, timestep, solref, solimp, pos, False)
    k = 0.0 if is_friction else kbi[0]
    b, imp = kbi[1], kbi[2]
    g = k * imp * pos + b * Jv
    jaref = Jaref_ref + aref + g
    D = constraint._efc_D(invweight, imp)
    force_eval = -D * jaref
    force_ref = -D_ref * Jaref_ref
    # Keep the recorded force value and differentiate the local force law.
    f = force + (force_eval - force_ref)
    return -Jlam * f


@wp.func
def _joint_jacobian_contract(x: float, data: vec12, jacobian_bar: float):
    _, slope = util_misc.equality_polynomial(data, x)
    return -jacobian_bar * slope


@wp.func
def _ball_axis_angle(quat: wp.quat) -> tuple[wp.vec3, float]:
    """Normalizes a ball-joint quaternion and returns its rotation axis and angle."""
    return math.normalize_with_norm(math.quat_to_vel(wp.normalize(quat)))


@wp.func
def _ball_jacobian_contract(delta: wp.vec3, quat: wp.quat, axis_bar: wp.vec3):
    rotated = math.quat_integrate(quat, delta, 1.0)
    axis, _ = _ball_axis_angle(rotated)
    return -wp.dot(axis, axis_bar)


@wp.func
def _sparse_row(
    # Data in:
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    # In:
    group_idofadr_in: wp.array2d[int],
    group_dense_in: wp.array2d[wp.vec4i],
    efc_group_in: wp.array2d[int],
    worldid: int,
    row: int,
) -> tuple[int, int, int]:
    """Returns the row width, value offset and first island DOF (-1 for ordinary CSR)."""
    if efc_group_in:
        group = efc_group_in[worldid, row]
        block = group_dense_in[worldid, group]
        if block[0] > 0:
            start = block[1] + (row - block[3]) * island.dense_stride(block[0])
            return block[0], start, group_idofadr_in[worldid, group]
    return efc_J_rownnz_in[worldid, row], efc_J_rowadr_in[worldid, row], -1


@wp.func
def _row_dof(
    # Data in:
    efc_J_colind_in: wp.array3d[int],
    map_idof2dof_in: wp.array2d[int],
    # In:
    worldid: int,
    start: int,
    idofadr: int,
    k: int,
) -> int:
    if idofadr >= 0:
        return map_idof2dof_in[worldid, idofadr + k]
    return efc_J_colind_in[worldid, 0, start + k]


@cache_kernel
def _constraint_residual(
    is_sparse: bool, param_grad: bool, grouped: bool, max_records: int, deterministic: bool = False
):
    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        module_options["deterministic_max_records"] = max_records

    @wp.kernel(module="unique", module_options=module_options)
    def kernel(
        # Model:
        nv: int,
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        qpos0: wp.array2d[float],
        jnt_type: wp.array[int],
        jnt_qposadr: wp.array[int],
        jnt_dofadr: wp.array[int],
        jnt_solref: wp.array2d[wp.vec2],
        jnt_solimp: wp.array2d[vec5],
        dof_jntid: wp.array[int],
        dof_solref: wp.array2d[wp.vec2],
        dof_solimp: wp.array2d[vec5],
        dof_frictionloss: wp.array2d[float],
        dof_invweight0: wp.array2d[float],
        eq_type: wp.array[int],
        eq_obj1id: wp.array[int],
        eq_obj2id: wp.array[int],
        eq_solref: wp.array2d[wp.vec2],
        eq_solimp: wp.array2d[vec5],
        eq_data: wp.array2d[vec12],
        # Data in:
        ne_in: wp.array[int],
        nf_in: wp.array[int],
        nl_in: wp.array[int],
        nefc_in: wp.array[int],
        qpos_in: wp.array2d[float],
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        efc_type_in: wp.array2d[int],
        efc_id_in: wp.array2d[int],
        efc_J_rownnz_in: wp.array2d[int],
        efc_J_rowadr_in: wp.array2d[int],
        efc_J_colind_in: wp.array3d[int],
        efc_J_in: wp.array3d[float],
        efc_pos_in: wp.array2d[float],
        efc_margin_in: wp.array2d[float],
        efc_D_in: wp.array2d[float],
        efc_vel_in: wp.array2d[float],
        efc_aref_in: wp.array2d[float],
        efc_force_in: wp.array2d[float],
        efc_state_in: wp.array2d[int],
        map_idof2dof_in: wp.array2d[int],
        # In:
        group_idofadr_in: wp.array2d[int],
        group_dense_in: wp.array2d[wp.vec4i],
        efc_group_in: wp.array2d[int],
        stride: int,
        lam: wp.array2d[float],
        ctx_Jaref: wp.array2d[float],
        # Out:
        res_qvel_out: wp.array2d[float],
        res_qpos_out: wp.array2d[float],
        jnt_solref_grad_out: wp.array2d[wp.vec2],
        jnt_solimp_grad_out: wp.array2d[vec5],
        dof_solref_grad_out: wp.array2d[wp.vec2],
        dof_solimp_grad_out: wp.array2d[vec5],
        dof_frictionloss_grad_out: wp.array2d[float],
        eq_solref_grad_out: wp.array2d[wp.vec2],
        eq_solimp_grad_out: wp.array2d[vec5],
    ):
        worldid, lane = wp.tid()
        # With world ordering all non-contact rows precede the contacts. Island
        # groups interleave them, so visit the entire active range in that case.
        stop = wp.min(nefc_in[worldid], efc_type_in.shape[1])
        if wp.static(not grouped):
            stop = wp.min(stop, ne_in[worldid] + nf_in[worldid] + nl_in[worldid])
        for row in range(lane, stop, stride):
            row_type = efc_type_in[worldid, row]
            if row_type == ConstraintType.EQUALITY and eq_type[efc_id_in[worldid, row]] != EqType.JOINT:
                continue
            if (
                row_type != ConstraintType.EQUALITY
                and row_type != ConstraintType.LIMIT_JOINT
                and row_type != ConstraintType.FRICTION_DOF
            ):
                continue
            state = efc_state_in[worldid, row]
            if state == ConstraintState.SATISFIED:
                continue

            # Island groups may store a dense block inside the sparse Jacobian.
            count, start, idofadr = nv, int(0), int(-1)
            if wp.static(is_sparse):
                count, start, idofadr = _sparse_row(
                    efc_J_rownnz_in, efc_J_rowadr_in, group_idofadr_in, group_dense_in, efc_group_in, worldid, row
                )
            # Gather the projected multiplier for the scalar row contraction.
            Jlam = float(0.0)
            for k in range(count):
                dofid, jac = k, float(0.0)
                if wp.static(is_sparse):
                    dofid = _row_dof(efc_J_colind_in, map_idof2dof_in, worldid, start, idofadr, k)
                    jac = efc_J_in[worldid, 0, start + k]
                else:
                    jac = efc_J_in[worldid, row, dofid]
                Jlam += jac * lam[worldid, dofid]

            objid = efc_id_in[worldid, row]
            model_worldid = worldid % dof_invweight0.shape[0]
            invweight = float(0.0)
            solref, solimp, frictionloss = wp.vec2(), vec5(), float(0.0)
            if row_type == ConstraintType.FRICTION_DOF:
                invweight = dof_invweight0[model_worldid, objid]
                solref = dof_solref[worldid % dof_solref.shape[0], objid]
                solimp = dof_solimp[worldid % dof_solimp.shape[0], objid]
                frictionloss = dof_frictionloss[worldid % dof_frictionloss.shape[0], objid]
            elif row_type == ConstraintType.LIMIT_JOINT:
                invweight = dof_invweight0[model_worldid, jnt_dofadr[objid]]
                solref = jnt_solref[worldid % jnt_solref.shape[0], objid]
                solimp = jnt_solimp[worldid % jnt_solimp.shape[0], objid]
            else:
                invweight = dof_invweight0[model_worldid, jnt_dofadr[eq_obj1id[objid]]]
                joint2 = eq_obj2id[objid]
                if joint2 >= 0:
                    invweight += dof_invweight0[model_worldid, jnt_dofadr[joint2]]
                solref = eq_solref[worldid % eq_solref.shape[0], objid]
                solimp = eq_solimp[worldid % eq_solimp.shape[0], objid]

            # Differentiate the force law at fixed acceleration and multiplier.
            derivatives = wp.grad(_constraint_contract)(
                efc_pos_in[worldid, row] - efc_margin_in[worldid, row],
                efc_vel_in[worldid, row],
                Jlam,
                solref,
                solimp,
                frictionloss,
                invweight,
                opt_timestep[worldid % opt_timestep.shape[0]],
                opt_disableflags,
                row_type,
                state,
                efc_aref_in[worldid, row],
                efc_force_in[worldid, row],
                efc_D_in[worldid, row],
                ctx_Jaref[worldid, row],
            )
            pos_bar, Jv_bar, Jlam_bar = derivatives[0], derivatives[1], derivatives[2]
            if wp.static(param_grad):
                solref_bar, solimp_bar, frictionloss_bar = derivatives[3], derivatives[4], derivatives[5]
                if row_type == ConstraintType.FRICTION_DOF:
                    if dof_solref_grad_out:
                        wp.atomic_sub(dof_solref_grad_out, worldid % dof_solref.shape[0], objid, solref_bar)
                    if dof_solimp_grad_out:
                        wp.atomic_sub(dof_solimp_grad_out, worldid % dof_solimp.shape[0], objid, solimp_bar)
                    if dof_frictionloss_grad_out:
                        wp.atomic_sub(
                            dof_frictionloss_grad_out, worldid % dof_frictionloss.shape[0], objid, frictionloss_bar
                        )
                elif row_type == ConstraintType.LIMIT_JOINT:
                    if jnt_solref_grad_out:
                        wp.atomic_sub(jnt_solref_grad_out, worldid % jnt_solref.shape[0], objid, solref_bar)
                    if jnt_solimp_grad_out:
                        wp.atomic_sub(jnt_solimp_grad_out, worldid % jnt_solimp.shape[0], objid, solimp_bar)
                elif row_type == ConstraintType.EQUALITY:
                    if eq_solref_grad_out:
                        wp.atomic_sub(eq_solref_grad_out, worldid % eq_solref.shape[0], objid, solref_bar)
                    if eq_solimp_grad_out:
                        wp.atomic_sub(eq_solimp_grad_out, worldid % eq_solimp.shape[0], objid, solimp_bar)

            # Scatter the position and velocity cotangents with J.T. Friction rows have no position term.
            has_position = row_type == ConstraintType.LIMIT_JOINT or row_type == ConstraintType.EQUALITY
            ball = row_type == ConstraintType.LIMIT_JOINT and jnt_type[objid] == JointType.BALL
            tangent = wp.vec3()
            for k in range(count):
                dofid, jac = k, float(0.0)
                if wp.static(is_sparse):
                    dofid = _row_dof(efc_J_colind_in, map_idof2dof_in, worldid, start, idofadr, k)
                    jac = efc_J_in[worldid, 0, start + k]
                else:
                    jac = efc_J_in[worldid, row, dofid]
                if jac != 0.0:
                    wp.atomic_add(res_qvel_out, worldid, dofid, jac * Jv_bar)
                    if ball:
                        tangent[dofid - jnt_dofadr[objid]] = jac * pos_bar
                    elif has_position:
                        qposadr = jnt_qposadr[dof_jntid[dofid]]
                        wp.atomic_add(res_qpos_out, worldid, qposadr, jac * pos_bar)
            if not has_position:
                continue
            jointid = objid
            if row_type == ConstraintType.EQUALITY:
                jointid = eq_obj2id[objid]
                if jointid < 0:
                    continue
            elif jnt_type[jointid] != JointType.BALL:
                continue
            qadr, dadr = jnt_qposadr[jointid], jnt_dofadr[jointid]
            # When J depends on position, differentiate J @ lambda, J @ v and J @ a.
            Ja_bar = efc_D_in[worldid, row] * Jlam
            if row_type == ConstraintType.EQUALITY:
                jacobian_bar = (
                    Jlam_bar * lam[worldid, dadr] + Jv_bar * qvel_in[worldid, dadr] + Ja_bar * qacc_in[worldid, dadr]
                )
                x = qpos_in[worldid, qadr] - qpos0[worldid % qpos0.shape[0], qadr]
                jacobian_grad = wp.grad(_joint_jacobian_contract)(
                    x, eq_data[worldid % eq_data.shape[0], objid], jacobian_bar
                )[0]
                wp.atomic_add(res_qpos_out, worldid, qadr, jacobian_grad)
            else:
                axis_bar = wp.vec3()
                for i in range(3):
                    dof = dadr + i
                    axis_bar[i] = (
                        Jlam_bar * lam[worldid, dof] + Jv_bar * qvel_in[worldid, dof] + Ja_bar * qacc_in[worldid, dof]
                    )
                quat = wp.quat(
                    qpos_in[worldid, qadr],
                    qpos_in[worldid, qadr + 1],
                    qpos_in[worldid, qadr + 2],
                    qpos_in[worldid, qadr + 3],
                )
                rotation_grad = wp.grad(_ball_jacobian_contract)(wp.vec3(), quat, axis_bar)[0]
                quat_grad = smooth_bwd.joint_quat_vjp(quat, tangent + rotation_grad)
                for i in range(4):
                    wp.atomic_add(res_qpos_out, worldid, qadr + i, quat_grad[i])

    return kernel


@cache_kernel
def _tendon_constraint_residual(is_sparse: bool):
    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        nv: int,
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        eq_type: wp.array[int],
        eq_obj1id: wp.array[int],
        eq_obj2id: wp.array[int],
        eq_solref: wp.array2d[wp.vec2],
        eq_solimp: wp.array2d[vec5],
        eq_data: wp.array2d[vec12],
        ten_J_rownnz: wp.array[int],
        ten_J_rowadr: wp.array[int],
        ten_J_colind: wp.array[int],
        tendon_solref_lim: wp.array2d[wp.vec2],
        tendon_solimp_lim: wp.array2d[vec5],
        tendon_solref_fri: wp.array2d[wp.vec2],
        tendon_solimp_fri: wp.array2d[vec5],
        tendon_range: wp.array2d[wp.vec2],
        tendon_frictionloss: wp.array2d[float],
        tendon_length0: wp.array2d[float],
        tendon_invweight0: wp.array2d[float],
        # Data in:
        nefc_in: wp.array[int],
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        ten_J_in: wp.array2d[float],
        ten_length_in: wp.array2d[float],
        efc_type_in: wp.array2d[int],
        efc_id_in: wp.array2d[int],
        efc_J_rownnz_in: wp.array2d[int],
        efc_J_rowadr_in: wp.array2d[int],
        efc_J_colind_in: wp.array3d[int],
        efc_J_in: wp.array3d[float],
        efc_pos_in: wp.array2d[float],
        efc_margin_in: wp.array2d[float],
        efc_D_in: wp.array2d[float],
        efc_vel_in: wp.array2d[float],
        efc_aref_in: wp.array2d[float],
        efc_force_in: wp.array2d[float],
        efc_state_in: wp.array2d[int],
        map_idof2dof_in: wp.array2d[int],
        # In:
        group_idofadr_in: wp.array2d[int],
        group_dense_in: wp.array2d[wp.vec4i],
        efc_group_in: wp.array2d[int],
        lam: wp.array2d[float],
        Jaref: wp.array2d[float],
        # Out:
        res_length_out: wp.array2d[float],
        res_J_out: wp.array2d[float],
        res_qvel_out: wp.array2d[float],
        solref_lim_grad_out: wp.array2d[wp.vec2],
        solimp_lim_grad_out: wp.array2d[vec5],
        solref_fri_grad_out: wp.array2d[wp.vec2],
        solimp_fri_grad_out: wp.array2d[vec5],
        frictionloss_grad_out: wp.array2d[float],
        eq_solref_grad_out: wp.array2d[wp.vec2],
        eq_solimp_grad_out: wp.array2d[vec5],
    ):
        w, row = wp.tid()
        if row >= nefc_in[w]:
            return
        kind = efc_type_in[w, row]
        cid = efc_id_in[w, row]
        equality = kind == ConstraintType.EQUALITY
        if equality:
            if eq_type[cid] != EqType.TENDON:
                return
        elif kind != ConstraintType.LIMIT_TENDON and kind != ConstraintType.FRICTION_TENDON:
            return
        state = efc_state_in[w, row]
        if state == ConstraintState.SATISFIED:
            return
        count, start, idofadr = nv, int(0), int(-1)
        if wp.static(is_sparse):
            count, start, idofadr = _sparse_row(
                efc_J_rownnz_in, efc_J_rowadr_in, group_idofadr_in, group_dense_in, efc_group_in, w, row
            )
        projected_adjoint = float(0.0)
        for k in range(count):
            if wp.static(is_sparse):
                i = _row_dof(efc_J_colind_in, map_idof2dof_in, w, start, idofadr, k)
                value = efc_J_in[w, 0, start + k]
            else:
                i = k
                value = efc_J_in[w, row, k]
            projected_adjoint += value * lam[w, i]
        tendon1, tendon2 = cid, int(-1)
        scale, slope, length_delta = float(1.0), float(0.0), float(0.0)
        polynomial = vec12()
        solref, solimp, frictionloss = wp.vec2(), vec5(), float(0.0)
        if equality:
            tendon1 = eq_obj1id[cid]
            tendon2 = eq_obj2id[cid]
            solref = eq_solref[w % eq_solref.shape[0], cid]
            solimp = eq_solimp[w % eq_solimp.shape[0], cid]
            if tendon2 >= 0:
                length_delta = ten_length_in[w, tendon2] - tendon_length0[w % tendon_length0.shape[0], tendon2]
                polynomial = eq_data[w % eq_data.shape[0], cid]
                _, slope = util_misc.equality_polynomial(polynomial, length_delta)
        elif kind == ConstraintType.LIMIT_TENDON:
            bounds = tendon_range[w % tendon_range.shape[0], cid]
            length = ten_length_in[w, cid]
            scale = 1.0 if length - bounds[0] < bounds[1] - length else -1.0
            solref = tendon_solref_lim[w % tendon_solref_lim.shape[0], cid]
            solimp = tendon_solimp_lim[w % tendon_solimp_lim.shape[0], cid]
        else:
            solref = tendon_solref_fri[w % tendon_solref_fri.shape[0], cid]
            solimp = tendon_solimp_fri[w % tendon_solimp_fri.shape[0], cid]
            frictionloss = tendon_frictionloss[w % tendon_frictionloss.shape[0], cid]
        invweight = tendon_invweight0[w % tendon_invweight0.shape[0], tendon1]
        if tendon2 >= 0:
            invweight += tendon_invweight0[w % tendon_invweight0.shape[0], tendon2]
        grads = wp.grad(_constraint_contract)(
            efc_pos_in[w, row] - efc_margin_in[w, row],
            efc_vel_in[w, row],
            projected_adjoint,
            solref,
            solimp,
            frictionloss,
            invweight,
            opt_timestep[w % opt_timestep.shape[0]],
            opt_disableflags,
            kind,
            state,
            efc_aref_in[w, row],
            efc_force_in[w, row],
            efc_D_in[w, row],
            Jaref[w, row],
        )
        position_grad, velocity_grad, projection_grad = grads[0], grads[1], grads[2]
        solref_grad, solimp_grad, frictionloss_grad = grads[3], grads[4], grads[5]
        acceleration_bar = projected_adjoint * efc_D_in[w, row] if state == ConstraintState.QUADRATIC else 0.0
        for side in range(2):
            tendon = tendon1 if side == 0 else tendon2
            if tendon < 0:
                continue
            factor = scale if side == 0 else -slope
            if kind != ConstraintType.FRICTION_TENDON:
                wp.atomic_add(res_length_out, w, tendon, factor * position_grad)  # kernel_analyzer: ignore[atomic]
            slope_bar = float(0.0)
            first = ten_J_rowadr[tendon]
            for k in range(first, first + ten_J_rownnz[tendon]):
                dof = ten_J_colind[k]
                J = ten_J_in[w, k]
                J_bar = (
                    projection_grad * lam[w, dof] + velocity_grad * qvel_in[w, dof] + acceleration_bar * qacc_in[w, dof]
                )
                wp.atomic_add(res_J_out, w, k, factor * J_bar)  # kernel_analyzer: ignore[atomic]
                wp.atomic_add(res_qvel_out, w, dof, factor * J * velocity_grad)  # kernel_analyzer: ignore[atomic]
                slope_bar -= J * J_bar
            if side == 1:
                curvature_bar = wp.grad(_joint_jacobian_contract)(length_delta, polynomial, -slope_bar)[0]
                wp.atomic_add(res_length_out, w, tendon, curvature_bar)  # kernel_analyzer: ignore[atomic]
        if equality:
            if eq_solref_grad_out:
                wp.atomic_sub(
                    eq_solref_grad_out, w % eq_solref.shape[0], cid, solref_grad
                )  # kernel_analyzer: ignore[atomic]
            if eq_solimp_grad_out:
                wp.atomic_sub(
                    eq_solimp_grad_out, w % eq_solimp.shape[0], cid, solimp_grad
                )  # kernel_analyzer: ignore[atomic]
        elif kind == ConstraintType.LIMIT_TENDON:
            if solref_lim_grad_out:
                wp.atomic_sub(
                    solref_lim_grad_out, w % tendon_solref_lim.shape[0], cid, solref_grad
                )  # kernel_analyzer: ignore[atomic]
            if solimp_lim_grad_out:
                wp.atomic_sub(
                    solimp_lim_grad_out, w % tendon_solimp_lim.shape[0], cid, solimp_grad
                )  # kernel_analyzer: ignore[atomic]
        else:
            if solref_fri_grad_out:
                wp.atomic_sub(
                    solref_fri_grad_out, w % tendon_solref_fri.shape[0], cid, solref_grad
                )  # kernel_analyzer: ignore[atomic]
            if solimp_fri_grad_out:
                wp.atomic_sub(
                    solimp_fri_grad_out, w % tendon_solimp_fri.shape[0], cid, solimp_grad
                )  # kernel_analyzer: ignore[atomic]
            if frictionloss_grad_out:
                wp.atomic_sub(
                    frictionloss_grad_out, w % tendon_frictionloss.shape[0], cid, frictionloss_grad
                )  # kernel_analyzer: ignore[atomic]

    return kernel


def _tendon_constraint_backward(m: Model, d: Data, bc: BackwardContext):
    """Adds active tendon limit, friction and equality residuals, including moment-arm curvature."""
    wp.launch(
        _tendon_constraint_residual(m.is_sparse),
        (d.nworld, d.njmax),
        inputs=[
            m.nv,
            m.opt.timestep,
            m.opt.disableflags,
            m.eq_type,
            m.eq_obj1id,
            m.eq_obj2id,
            m.eq_solref,
            m.eq_solimp,
            m.eq_data,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_solref_lim,
            m.tendon_solimp_lim,
            m.tendon_solref_fri,
            m.tendon_solimp_fri,
            m.tendon_range,
            m.tendon_frictionloss,
            m.tendon_length0,
            m.tendon_invweight0,
            d.nefc,
            d.qvel,
            d.qacc,
            d.ten_J,
            d.ten_length,
            d.efc.type,
            d.efc.id,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.pos,
            d.efc.margin,
            d.efc.D,
            d.efc.vel,
            d.efc.aref,
            d.efc.force,
            d.efc.state,
            d.map_idof2dof,
            d.island_groups.group_idofadr,
            d.island_groups.group_dense,
            d.island_groups.efc_group if d.island_order else None,
            bc.lam,
            bc.solver_ctx.Jaref,
        ],
        outputs=[
            bc.res_ten_length,
            bc.res_ten_J,
            bc.res_qvel,
            m.tendon_solref_lim.grad,
            m.tendon_solimp_lim.grad,
            m.tendon_solref_fri.grad,
            m.tendon_solimp_fri.grad,
            m.tendon_frictionloss.grad,
            m.eq_solref.grad,
            m.eq_solimp.grad,
        ],
    )


@event_scope
def _noncontact_backward(m: Model, d: Data, bc: BackwardContext):
    """Contract limits, joint equalities and friction rows with the implicit multiplier."""
    # Accumulate -lambda^T dR/dp directly into each requested model gradient.
    grads = [vars(m)[name].grad for name in BackwardFields.CONSTRAINT_ROW]
    param_grad = any(grad is not None for grad in grads)

    stride = min(d.njmax, max(1, (32768 + d.nworld - 1) // d.nworld))
    det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    # A ball limit writes four quaternion components.
    rows_per_thread = (d.njmax + stride - 1) // stride if det_atomics else 0
    max_records = 4 * rows_per_thread
    kernel = _constraint_residual(m.is_sparse, param_grad, d.island_order, max_records, det_atomics)
    wp.launch(
        kernel,
        dim=(d.nworld, stride),
        inputs=[
            m.nv,
            m.opt.timestep,
            m.opt.disableflags,
            m.qpos0,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_solref,
            m.jnt_solimp,
            m.dof_jntid,
            m.dof_solref,
            m.dof_solimp,
            m.dof_frictionloss,
            m.dof_invweight0,
            m.eq_type,
            m.eq_obj1id,
            m.eq_obj2id,
            m.eq_solref,
            m.eq_solimp,
            m.eq_data,
            d.ne,
            d.nf,
            d.nl,
            d.nefc,
            d.qpos,
            d.qvel,
            d.qacc,
            d.efc.type,
            d.efc.id,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.pos,
            d.efc.margin,
            d.efc.D,
            d.efc.vel,
            d.efc.aref,
            d.efc.force,
            d.efc.state,
            d.map_idof2dof,
            d.island_groups.group_idofadr,
            d.island_groups.group_dense,
            d.island_groups.efc_group if d.island_order else None,
            stride,
            bc.lam,
            bc.solver_ctx.Jaref,
        ],
        outputs=[bc.res_qvel, bc.res_qpos, *grads],
    )
    if m.ntendon:
        _tendon_constraint_backward(m, d, bc)


@wp.func
def frame_axis(frame: wp.mat33, i: int) -> wp.vec3:
    if i == 1:
        return wp.vec3(frame[1, 0], frame[1, 1], frame[1, 2])
    if i == 2:
        return wp.vec3(frame[2, 0], frame[2, 1], frame[2, 2])
    return wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])


@wp.func
def _friction(friction: vec5, i: int) -> float:
    # TODO(team): Use friction[i] once Warp handles dynamic vector indices in the edge adjoint.
    if i == 0:
        return friction[0]
    if i == 1:
        return friction[1]
    if i == 2:
        return friction[2]
    if i == 3:
        return friction[3]
    return friction[4]


@wp.func
def _row_jaref(Jqa: float, Jqv: float, k: float, b: float, imp: float, pos: float) -> float:
    return Jqa + k * imp * pos + b * Jqv


@wp.func
def _proj_row_spatial(Vsp: wp.spatial_vector, fm: wp.mat33, dimid: int) -> float:
    if dimid < 3:
        return wp.dot(frame_axis(fm, dimid), wp.spatial_bottom(Vsp))
    return wp.dot(frame_axis(fm, dimid - 3), wp.spatial_top(Vsp))


@wp.func
def _row_jaref_spatial(
    A: wp.spatial_vector, V: wp.spatial_vector, fm: wp.mat33, dimid: int, k: float, b: float, imp: float, pos: float
) -> float:
    """Returns a contact row's Jaref from contact-point spatial acceleration and velocity."""
    return _row_jaref(_proj_row_spatial(A, fm, dimid), _proj_row_spatial(V, fm, dimid), k, b, imp, pos)


@wp.func
def _proj_edge_spatial(Vsp: wp.spatial_vector, fm: wp.mat33, fric: vec5, e: int, condim: int) -> float:
    """Projects a contact-point spatial motion onto pyramidal edge e."""
    c = _proj_row_spatial(Vsp, fm, 0)
    if condim > 1:
        dimid2 = e / 2 + 1
        fs = _friction(fric, dimid2 - 1) * (1.0 - 2.0 * float(e % 2))
        c += fs * _proj_row_spatial(Vsp, fm, dimid2)
    return c


@wp.func
def _contact_force_contract(
    # In:
    fm: wp.mat33,
    fric: vec5,
    V: wp.spatial_vector,
    A: wp.spatial_vector,
    pos: float,
    dt: float,
    imp_isq: float,
    invweight: float,
    solref: wp.vec2,
    solreffriction: wp.vec2,
    solimp: vec5,
    disableflags: int,
    condim: int,
    state: int,
    active_edges: int,
    force_bar: vec10,
    is_elliptic: bool,
):
    """Contract the local force law with a fixed row cotangent, preserving the forward branch."""
    if is_elliptic:
        if state == ConstraintState.SATISFIED:
            return 0.0
    kbimp = constraint._contact_kbimp(disableflags, dt, solref, solimp, pos, False)
    k = kbimp[0]
    b = kbimp[1]
    imp = kbimp[2]
    phi = float(0.0)

    if is_elliptic:
        D0 = constraint._efc_D(invweight, imp)
        b_t = b
        if solreffriction[0] != 0.0 or solreffriction[1] != 0.0:
            b_t = constraint._contact_kbimp(disableflags, dt, solreffriction, solimp, pos, False)[1]
        mu = fric[0] * imp_isq

        if (condim > 1) and (state == ConstraintState.CONE):  # middle zone: cone-coupled forces, shared N/T
            N = _row_jaref_spatial(A, V, fm, 0, k, b, imp, pos) * mu
            TT = float(0.0)
            for j in range(1, _MAXCONDIM):
                if j < condim:
                    tj = _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) * _friction(fric, j - 1)
                    TT += tj * tj
            T = math.safe_sqrt(wp.max(TT, MJ_MINVAL * MJ_MINVAL))
            fn = solver.eval_elliptic_middle(N, T, D0, mu, 0.0, True)[0]
            phi += fn * force_bar[0]
            for j in range(1, _MAXCONDIM):
                if j < condim:
                    frij = _friction(fric, j - 1)
                    uj = _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0)
                    fj = solver.eval_elliptic_middle(N, T, D0, mu, uj * frij * frij, False)[0]
                    phi += fj * force_bar[j]
        else:  # bottom zone / frictionless: each row force = -D_row * Jaref_row
            f0 = -D0 * _row_jaref_spatial(A, V, fm, 0, k, b, imp, pos)
            phi += f0 * force_bar[0]
            imp_isq2 = imp_isq * imp_isq
            for j in range(1, _MAXCONDIM):
                if j < condim:
                    scale = imp_isq2
                    if j > 1:
                        frij = _friction(fric, j - 1)
                        scale *= fric[0] * fric[0] / (frij * frij)
                    Dj = D0 / scale
                    fj = -Dj * _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0)
                    phi += fj * force_bar[j]
    else:  # pyramidal: 2*(condim-1) edges (1 if condim==1); each edge an independent force
        if condim > 1:
            fri0 = fric[0]
            invweight = invweight + fri0 * fri0 * invweight
            invweight = invweight * 2.0 * fri0 * fri0 * imp_isq * imp_isq
        D = constraint._efc_D(invweight, imp)
        for e in range(_MAX_PYRAMID_EDGES):
            # The caller sets bits only for this contact's active edges.
            if (active_edges & (1 << e)) != 0:
                Jqve = _proj_edge_spatial(V, fm, fric, e, condim)
                Jqae = _proj_edge_spatial(A, fm, fric, e, condim)
                fe = -D * _row_jaref(Jqae, Jqve, k, b, imp, pos)
                phi += fe * force_bar[e]

    return phi


@wp.func
def _contact_jacobian_contract(
    # In:
    fm: wp.mat33,
    fric: vec5,
    Z: wp.spatial_vector,
    force: vec10,
    condim: int,
    is_elliptic: bool,
):
    """Contract J @ lambda with the recorded force, which is zero on inactive rows."""
    phi = float(0.0)
    if is_elliptic:
        for i in range(_MAXCONDIM):
            if i < condim:
                phi -= force[i] * _proj_row_spatial(Z, fm, i)
    else:
        rows = 1 if condim == 1 else 2 * (condim - 1)
        for i in range(_MAX_PYRAMID_EDGES):
            if i < rows:
                phi -= force[i] * _proj_edge_spatial(Z, fm, fric, i, condim)
    return phi


@wp.func
def _contact_material_vjp(
    # Model:
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    pair_friction: wp.array2d[vec5],
    # In:
    pairid: int,
    geom: wp.vec2i,
    w: int,
    friction_bar: vec5,
    geom_friction_grad: bool,
    pair_friction_grad: bool,
    # Out:
    geom_friction_grad_out: wp.array2d[wp.vec3],
    pair_friction_grad_out: wp.array2d[vec5],
):
    """Maps contact friction cotangents to geom or explicit-pair parameter gradients."""
    if pairid >= 0:
        if pair_friction_grad:
            pair_worldid = w % pair_friction.shape[0]
            friction = pair_friction[pair_worldid, pairid]
            grad = vec5(0.0)
            for i in range(5):
                if friction[i] > MJ_MINMU:
                    grad[i] = -friction_bar[i]
            wp.atomic_add(pair_friction_grad_out, pair_worldid, pairid, grad)
    elif geom_friction_grad:
        grad1, grad2 = _geom_friction_vjp(geom_priority, geom_friction, geom, w, friction_bar)
        model_worldid = w % geom_friction.shape[0]
        wp.atomic_add(geom_friction_grad_out, model_worldid, geom[0], grad1)
        wp.atomic_add(geom_friction_grad_out, model_worldid, geom[1], grad2)


@wp.func
def axis_at_point(axis: wp.spatial_vector, offset: wp.vec3):
    angular = wp.spatial_top(axis)
    return wp.spatial_vector(angular, wp.spatial_bottom(axis) + wp.cross(angular, offset))


@wp.func
def _free_motion(
    # In:
    values: wp.array2d[float],
    w: int,
    side: float,
    rotation: wp.quat,
    offset: wp.vec3,
):
    """Motion at a point from a free joint's linear and local angular coordinates."""
    translation = wp.vec3(values[w, 0], values[w, 1], values[w, 2])
    angular = wp.vec3(values[w, 3], values[w, 4], values[w, 5])
    spin = side * math.rot_vec_quat(angular, rotation)
    return wp.spatial_vector(spin, side * translation + wp.cross(spin, offset))


@wp.func
def _moment(offset: wp.vec3, wrench: wp.spatial_vector):
    return wp.spatial_top(wrench) + wp.cross(offset, wp.spatial_bottom(wrench))


@wp.func
def _project_free_base(
    # Model:
    dof_parentid: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    lam: wp.array2d[float],
    worldid: int,
    d0: int,
    d1: int,
    offset: wp.vec3,
    qpos_quat: wp.quat,
    rotation: wp.quat,
    arm: wp.vec3,
    sign: float,
    spin_v: wp.vec3,
    spin_a: wp.vec3,
    spin_z: wp.vec3,
    wrench0: wp.spatial_vector,
    wrench1: wp.spatial_vector,
    V_bar: wp.spatial_vector,
    A_bar: wp.spatial_vector,
    Z_bar: wp.spatial_vector,
    # Out:
    res_qpos_out: wp.array2d[float],
    res_qvel_out: wp.array2d[float],
):
    """Project scalar joints up to a free base and contract its six axes together."""
    # Scalar joint positions follow the seven free coordinates, one index
    # past their DOFs. Shared columns cancel from relative motion.
    while wp.max(d0, d1) >= 6 and d0 != d1:
        dofid = wp.max(d0, d1)
        side = wp.where(d0 > d1, -1.0, 1.0)
        wrench = wp.where(d0 > d1, wrench0, wrench1)
        h = axis_at_point(cdof_in[worldid, dofid], offset)
        wp.atomic_add(res_qpos_out, worldid, dofid + 1, wp.dot(h, wrench))
        wp.atomic_add(res_qvel_out, worldid, dofid, side * wp.dot(h, V_bar))
        h_bar = side * (qvel_in[worldid, dofid] * V_bar + qacc_in[worldid, dofid] * A_bar + lam[worldid, dofid] * Z_bar)
        wrench += math.motion_cross_force(h, h_bar)
        if d0 > d1:
            d0 = dof_parentid[dofid]
            wrench0 = wrench
        else:
            d1 = dof_parentid[dofid]
            wrench1 = wrench

    total = wp.where(sign > 0.0, wrench1, wp.where(sign < 0.0, wrench0, wrench0 + wrench1))
    k = d0
    while k >= 6:
        h = axis_at_point(cdof_in[worldid, k], offset)
        wp.atomic_add(res_qpos_out, worldid, k + 1, wp.dot(h, total))
        k = dof_parentid[k]

    # Shift the wrench to the free origin. For a self-contact there is no
    # relative root motion, but the common rotation still moves both geoms.
    torque = _moment(arm, total)
    inverse = math.quat_inv(rotation)
    if sign != 0.0:
        tv, ta, tz = _moment(arm, V_bar), _moment(arm, A_bar), _moment(arm, Z_bar)
        torque += wp.cross(spin_v, tv) + wp.cross(spin_a, ta) + wp.cross(spin_z, tz)
        force = wp.spatial_bottom(total) + wp.cross(spin_v, wp.spatial_bottom(V_bar))
        force += wp.cross(spin_a, wp.spatial_bottom(A_bar)) + wp.cross(spin_z, wp.spatial_bottom(Z_bar))
        angular = sign * math.rot_vec_quat(tv, inverse)
        for k in range(3):
            wp.atomic_add(res_qpos_out, worldid, k, force[k])
            wp.atomic_add(res_qvel_out, worldid, k, sign * wp.spatial_bottom(V_bar)[k])
            wp.atomic_add(res_qvel_out, worldid, k + 3, angular[k])
    quat_bar = smooth_bwd.joint_quat_vjp(qpos_quat, math.rot_vec_quat(torque, inverse))
    for k in range(4):
        wp.atomic_add(res_qpos_out, worldid, k + 3, quat_bar[k])


@wp.func
def _project_contact(
    # Model:
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    dof_jntid: wp.array[int],
    dof_parentid: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    lam: wp.array2d[float],
    worldid: int,
    d0: int,
    d1: int,
    offset0: wp.vec3,
    offset1: wp.vec3,
    wrench0: wp.spatial_vector,
    wrench1: wp.spatial_vector,
    V_bar: wp.spatial_vector,
    A_bar: wp.spatial_vector,
    Z_bar: wp.spatial_vector,
    # Out:
    res_qpos_out: wp.array2d[float],
    res_qvel_out: wp.array2d[float],
):
    """Project pose and Jacobian cotangents at the contact point.

    For a joint motion S, the variation of a downstream column h at a
    fixed point is S x h. Its contribution to the joint is therefore
    S dot (h x* h_bar). Accumulate this wrench while walking to the root.
    Common ancestors rotate both geometries but have no relative column.
    """
    while wp.max(d0, d1) >= 0:
        dofid = wp.max(d0, d1)
        joint = dof_jntid[dofid]
        kind = jnt_type[joint]
        qposadr = jnt_qposadr[joint]
        common = d0 == d1
        side = wp.where(d0 > d1, -1.0, 1.0)
        offset = wp.where(d0 > d1, offset0, offset1)
        wrench = wp.where(d0 > d1, wrench0, wrench1)
        if common:
            wrench = wrench0 + wrench1

        if kind == JointType.BALL or kind == JointType.FREE:
            first = jnt_dofadr[joint]
            start = dofid - 2
            # A ball or free joint rotates all three of its own axes together.
            if not common:
                for axis in range(3):
                    k = start + axis
                    h = axis_at_point(cdof_in[worldid, k], offset)
                    h_bar = side * (qvel_in[worldid, k] * V_bar + qacc_in[worldid, k] * A_bar + lam[worldid, k] * Z_bar)
                    wrench += math.motion_cross_force(h, h_bar)
                    wp.atomic_add(res_qvel_out, worldid, k, side * wp.dot(h, V_bar))
            if kind == JointType.FREE:
                if not common:
                    for axis in range(3):
                        wp.atomic_add(res_qpos_out, worldid, qposadr + axis, wp.spatial_bottom(wrench)[axis])
                        wp.atomic_add(res_qvel_out, worldid, first + axis, side * wp.spatial_bottom(V_bar)[axis])
                qposadr += 3
            tangent = wp.vec3()
            for axis in range(3):
                h = axis_at_point(cdof_in[worldid, start + axis], offset)
                tangent[axis] = wp.dot(h, wrench)
            quat = wp.quat(
                qpos_in[worldid, qposadr],
                qpos_in[worldid, qposadr + 1],
                qpos_in[worldid, qposadr + 2],
                qpos_in[worldid, qposadr + 3],
            )
            quat_bar = smooth_bwd.joint_quat_vjp(quat, tangent)
            for k in range(4):
                wp.atomic_add(res_qpos_out, worldid, qposadr + k, quat_bar[k])
            parent = dof_parentid[first]
        else:
            h = axis_at_point(cdof_in[worldid, dofid], offset)
            wp.atomic_add(res_qpos_out, worldid, qposadr, wp.dot(h, wrench))
            if not common:
                wp.atomic_add(res_qvel_out, worldid, dofid, side * wp.dot(h, V_bar))
                h_bar = side * (
                    qvel_in[worldid, dofid] * V_bar + qacc_in[worldid, dofid] * A_bar + lam[worldid, dofid] * Z_bar
                )
                wrench += math.motion_cross_force(h, h_bar)
            parent = dof_parentid[dofid]
        if d0 == dofid:
            d0 = parent
            wrench0 = wrench
        if d1 == dofid:
            d1 = parent
            wrench1 = wp.spatial_vector() if common else wrench


@wp.func
def _contact_dof(
    # Data in:
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    worldid: int,
    d0: int,
    d1: int,
    offset0: wp.vec3,
    offset1: wp.vec3,
):
    """Return the next DOF, side, COM offset and motion axis at the contact point."""
    dofid = wp.max(d0, d1)
    side = wp.where(d0 > d1, -1.0, 1.0)
    offset = wp.where(d0 > d1, offset0, offset1)
    return dofid, side, offset, axis_at_point(cdof_in[worldid, dofid], offset)


def use_contact_projection(m: Model, d: Data) -> bool:
    """Direct projection is available for rigid primitive pairs without mocap.

    Convex and flex contacts recover additional witnesses before projecting poses.
    Mocap bodies also need the contact point and frame cotangents for their VJP.
    """
    return d.qpos.device.is_cuda and not (m.nmocap or m.nflex or collision_convex_bwd.convex_pairs(m))


@wp.func
def _contact_pose(
    # Model:
    body_weldid: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    # Data in:
    xpos_in: wp.array2d[wp.vec3],
    xquat_in: wp.array2d[wp.quat],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    # In:
    w: int,
    geom: int,
):
    """Read a fixed geom or transform a moving geom from its recorded body pose."""
    body = geom_bodyid[geom]
    # The compact projection excludes mocap. Fixed geoms retain their make_data poses.
    if body_weldid[body] == 0:
        return geom_xpos_in[w, geom], geom_xquat_in[w, geom]
    q = xquat_in[w, body]
    p = xpos_in[w, body] + math.rot_vec_quat(geom_pos[w % geom_pos.shape[0], geom], q)
    return p, math.mul_quat(q, geom_quat[w % geom_quat.shape[0], geom])


@cache_kernel
def _contact_residual(
    cone_type: int,
    geom_friction_grad: bool,
    pair_friction_grad: bool,
    project: bool,
    pairs: tuple,
    single_free_base: bool,
    max_rows: int,
    nq: int,
    deterministic: bool = False,
    compact: bool = False,
):
    """Gathers, differentiates and scatters one contact with scalar generated adjoints."""
    IS_ELLIPTIC = cone_type == ConeType.ELLIPTIC
    base_dofs = 6 if single_free_base else 0

    module_options = {"enable_backward": False}
    if deterministic:
        module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
        # The two chains visit each coordinate once and can contribute to two geom or root entries.
        module_options["deterministic_max_records"] = max(nq, 2)

    @wp.kernel(module="unique", module_options=module_options, grid_stride=False)
    def kernel(
        # Model:
        ngeom: int,
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        opt_fricmix: int,
        opt_solmix: int,
        opt_impratio_invsqrt: wp.array[float],
        body_rootid: wp.array[int],
        body_weldid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        body_invweight0: wp.array2d[wp.vec2],
        jnt_type: wp.array[int],
        jnt_qposadr: wp.array[int],
        jnt_dofadr: wp.array[int],
        dof_jntid: wp.array[int],
        dof_parentid: wp.array[int],
        geom_type: wp.array[int],
        geom_condim: wp.array[int],
        geom_bodyid: wp.array[int],
        geom_priority: wp.array[int],
        geom_solref: wp.array2d[wp.vec2],
        geom_solimp: wp.array2d[vec5],
        geom_size: wp.array2d[wp.vec3],
        geom_pos: wp.array2d[wp.vec3],
        geom_quat: wp.array2d[wp.quat],
        geom_friction: wp.array2d[wp.vec3],
        geom_adhesion: wp.array2d[float],
        pair_dim: wp.array[int],
        pair_solref: wp.array2d[wp.vec2],
        pair_solreffriction: wp.array2d[wp.vec2],
        pair_solimp: wp.array2d[vec5],
        pair_adhesion: wp.array2d[float],
        pair_friction: wp.array2d[vec5],
        nxn_pairid: wp.array[wp.vec2i],
        # Data in:
        qpos_in: wp.array2d[float],
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        xpos_in: wp.array2d[wp.vec3],
        xquat_in: wp.array2d[wp.quat],
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xquat_in: wp.array2d[wp.quat],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        contact_dist_in: wp.array[float],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_includemargin_in: wp.array[float],
        contact_friction_in: wp.array[vec5],
        contact_solref_in: wp.array[wp.vec2],
        contact_solreffriction_in: wp.array[wp.vec2],
        contact_solimp_in: wp.array[vec5],
        contact_dim_in: wp.array[int],
        contact_geom_in: wp.array[wp.vec2i],
        contact_efc_address_in: wp.array2d[int],
        contact_worldid_in: wp.array[int],
        contact_geomcollisionid_in: wp.array[int],
        efc_force_in: wp.array2d[float],
        efc_state_in: wp.array2d[int],
        nacon_in: wp.array[int],
        # In:
        lam: wp.array2d[float],
        # Out:
        res_qpos_out: wp.array2d[float],
        res_qvel_out: wp.array2d[float],
        res_cdof_out: wp.array2d[wp.spatial_vector],
        res_subtree_com_out: wp.array2d[wp.vec3],
        res_contact_pos_out: wp.array[wp.vec3],
        res_contact_frame_out: wp.array[wp.mat33],
        res_efc_pos_out: wp.array2d[float],
        geom_friction_grad_out: wp.array2d[wp.vec3],
        pair_friction_grad_out: wp.array2d[vec5],
    ):
        contactid = wp.tid()
        if contactid >= nacon_in[0]:
            return
        # Each contact owns its pose and first constraint row. Initialize even inactive
        # contacts before the geometry reverse.
        if wp.static(not project):
            res_contact_pos_out[contactid] = wp.vec3()
            res_contact_frame_out[contactid] = wp.mat33()
        worldid = contact_worldid_in[contactid]
        first_row = contact_efc_address_in[contactid, 0]
        if first_row < 0:
            return
        if wp.static(not project):
            res_efc_pos_out[worldid, first_row] = 0.0
        geom = contact_geom_in[contactid]
        if geom[0] < 0 or geom[1] < 0:
            return
        state = efc_state_in[worldid, first_row]
        condim = contact_dim_in[contactid]
        if wp.static(IS_ELLIPTIC):
            if state == ConstraintState.SATISFIED:
                return
            nrow = condim
        else:
            nrow = 1 if condim == 1 else 2 * (condim - 1)

        # The friction cone shares one state. Pyramidal edges switch independently.
        # Gather the forces while checking the active set, before either chain walk.
        force_ref = vec10()
        active_edges = int(0)
        for edge in range(wp.static(max_rows)):
            if edge < nrow:
                row = contact_efc_address_in[contactid, edge]
                if row >= 0 and (wp.static(IS_ELLIPTIC) or efc_state_in[worldid, row] != ConstraintState.SATISFIED):
                    active_edges = active_edges | (1 << edge)
                    force_ref[edge] = efc_force_in[worldid, row]
        if active_edges == 0:
            return

        # Gather the motions at the contact point. Projecting V, A and Z in
        # the contact frame gives J @ qvel, J @ qacc and J @ lambda.
        b0 = body_weldid[geom_bodyid[geom[0]]]
        b1 = body_weldid[geom_bodyid[geom[1]]]
        p = contact_pos_in[contactid]
        V = wp.spatial_vector()
        A = wp.spatial_vector()
        Z = wp.spatial_vector()
        d0 = body_dofadr[b0] + body_dofnum[b0] - 1
        d1 = body_dofadr[b1] + body_dofnum[b1] - 1
        if wp.static(single_free_base):
            root = body_rootid[wp.max(b0, b1)]
            offset0 = p - subtree_com_in[worldid, root]
            offset1 = offset0
        else:
            offset0 = p - subtree_com_in[worldid, body_rootid[b0]]
            offset1 = p - subtree_com_in[worldid, body_rootid[b1]]

        # Shared DOFs cancel from relative motion. For a single free base
        # handle its six axes together after walking the two chains.
        while wp.max(d0, d1) >= wp.static(base_dofs) and d0 != d1:
            dofid, side, _, column = _contact_dof(cdof_in, worldid, d0, d1, offset0, offset1)
            h = side * column
            V += h * qvel_in[worldid, dofid]
            A += h * qacc_in[worldid, dofid]
            Z += h * lam[worldid, dofid]
            d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)
        if wp.static(single_free_base):
            # Kinematics normalizes the free joint for rotations. The pullback
            # needs the original quaternion to differentiate that normalization.
            qpos_quat = wp.quat(qpos_in[worldid, 3], qpos_in[worldid, 4], qpos_in[worldid, 5], qpos_in[worldid, 6])
            rotation = wp.normalize(qpos_quat)
            arm = p - wp.vec3(qpos_in[worldid, 0], qpos_in[worldid, 1], qpos_in[worldid, 2])
            sign = float(b0 == 0) - float(b1 == 0)
            base_v, base_a, base_z = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
            if sign != 0.0:
                base_v = _free_motion(qvel_in, worldid, sign, rotation, arm)
                base_a = _free_motion(qacc_in, worldid, sign, rotation, arm)
                base_z = _free_motion(lam, worldid, sign, rotation, arm)
                V += base_v
                A += base_a
                Z += base_z

        dt = opt_timestep[worldid % opt_timestep.shape[0]]
        imp_isq = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
        model_worldid = worldid % body_invweight0.shape[0]
        invweight = (
            body_invweight0[model_worldid, geom_bodyid[geom[0]]][0]
            + body_invweight0[model_worldid, geom_bodyid[geom[1]]][0]
        )
        # Differentiate -(J @ lambda).T @ f along both paths of the product
        # rule. The Jacobian path uses the recorded force. The force path
        # differentiates the local law with cotangent -J @ lambda.
        frame = contact_frame_in[contactid]
        friction = contact_friction_in[contactid]
        jacobian_derivatives = wp.grad(_contact_jacobian_contract)(
            frame, friction, Z, force_ref, condim, wp.static(IS_ELLIPTIC)
        )
        force_bar = jacobian_derivatives[3]  # -J @ lambda
        # _efc_row stores the normal position with its margin added back.
        margin = contact_includemargin_in[contactid]
        pos = (contact_dist_in[contactid] - margin) + margin
        if wp.static(compact or geom_friction_grad or pair_friction_grad):
            pair = nxn_pairid[math.upper_tri_index(ngeom, wp.min(geom[0], geom[1]), wp.max(geom[0], geom[1]))][0]
        if wp.static(compact):
            # The Hessian uses the recorded dimension and friction directly. Only
            # active contact VJPs need the solver reference and impedance parameters.
            _dim, _friction, solref, solreffriction, solimp, _adhesion = collision_core.contact_material_params(
                opt_fricmix,
                opt_solmix,
                geom_condim,
                geom_priority,
                geom_solref,
                geom_solimp,
                geom_friction,
                geom_adhesion,
                pair_dim,
                pair_solref,
                pair_solreffriction,
                pair_solimp,
                pair_adhesion,
                pair_friction,
                geom,
                pair,
                worldid,
            )
        else:
            solref = contact_solref_in[contactid]
            solreffriction = contact_solreffriction_in[contactid]
            solimp = contact_solimp_in[contactid]
        force_derivatives = wp.grad(_contact_force_contract)(
            frame,
            friction,
            V,
            A,
            pos - margin,
            dt,
            imp_isq,
            invweight,
            solref,
            solreffriction,
            solimp,
            opt_disableflags,
            condim,
            state,
            active_edges,
            force_bar,
            wp.static(IS_ELLIPTIC),
        )
        frame_bar = force_derivatives[0] + jacobian_derivatives[0]
        friction_bar = force_derivatives[1] + jacobian_derivatives[1]
        V_bar, A_bar, dist_bar = force_derivatives[2], force_derivatives[3], force_derivatives[4]
        Z_bar = jacobian_derivatives[2]
        if wp.static(not project):
            res_contact_frame_out[contactid] = frame_bar
            res_efc_pos_out[worldid, first_row] = dist_bar
        if wp.static(geom_friction_grad or pair_friction_grad):
            _contact_material_vjp(
                geom_priority,
                geom_friction,
                pair_friction,
                pair,
                geom,
                worldid,
                friction_bar,
                wp.static(geom_friction_grad),
                wp.static(pair_friction_grad),
                geom_friction_grad_out,
                pair_friction_grad_out,
            )

        # Scatter both paths over the same joint chains. Reload the contact
        # geometry here to keep register lifetimes short.
        b0 = body_weldid[geom_bodyid[geom[0]]]
        b1 = body_weldid[geom_bodyid[geom[1]]]
        p = contact_pos_in[contactid]
        if wp.static(project):
            # Changing p changes each linear column by omega x dp. The same
            # origin is used for both wrenches so COM shifts cancel analytically.
            point_bar = wp.cross(wp.spatial_bottom(V_bar), wp.spatial_top(V))
            point_bar += wp.cross(wp.spatial_bottom(A_bar), wp.spatial_top(A))
            point_bar += wp.cross(wp.spatial_bottom(Z_bar), wp.spatial_top(Z))
            g0, g1 = geom[0], geom[1]
            if wp.static(compact):
                p0, q0 = _contact_pose(
                    body_weldid,
                    geom_bodyid,
                    geom_pos,
                    geom_quat,
                    xpos_in,
                    xquat_in,
                    geom_xpos_in,
                    geom_xquat_in,
                    worldid,
                    g0,
                )
                p1, q1 = _contact_pose(
                    body_weldid,
                    geom_bodyid,
                    geom_pos,
                    geom_quat,
                    xpos_in,
                    xquat_in,
                    geom_xpos_in,
                    geom_xquat_in,
                    worldid,
                    g1,
                )
            else:
                p0, p1 = geom_xpos_in[worldid, g0], geom_xpos_in[worldid, g1]
                q0, q1 = geom_xquat_in[worldid, g0], geom_xquat_in[worldid, g1]
            geom_worldid = worldid % geom_size.shape[0]
            type0, type1 = geom_type[g0], geom_type[g1]
            wrench0, wrench1 = wp.spatial_vector(), wp.spatial_vector()
            for k in range(wp.static(len(pairs))):
                if type0 == wp.static(pairs[k][0]) and type1 == wp.static(pairs[k][1]):
                    dp0, dq0, dp1, dq1 = collision_primitive_bwd.primitive_vjp(
                        p0,
                        q0,
                        p1,
                        q1,
                        geom_size[geom_worldid, g0],
                        geom_size[geom_worldid, g1],
                        wp.static(pairs[k][0]),
                        wp.static(pairs[k][1]),
                        contact_geomcollisionid_in[contactid],
                        p,
                        contact_dist_in[contactid],
                        frame,
                        contact_includemargin_in[contactid],
                        point_bar,
                        dist_bar,
                        frame_bar,
                    )
                    wrench0 = smooth.transform_force(dp0, math_bwd.adj_quat_rotation(q0, dq0), p - p0)
                    wrench1 = smooth.transform_force(dp1, math_bwd.adj_quat_rotation(q1, dq1), p - p1)
            if wp.static(single_free_base):
                _project_free_base(
                    dof_parentid,
                    qvel_in,
                    qacc_in,
                    cdof_in,
                    lam,
                    worldid,
                    body_dofadr[b0] + body_dofnum[b0] - 1,
                    body_dofadr[b1] + body_dofnum[b1] - 1,
                    offset0,
                    qpos_quat,
                    rotation,
                    arm,
                    sign,
                    wp.spatial_top(base_v),
                    wp.spatial_top(base_a),
                    wp.spatial_top(base_z),
                    wrench0,
                    wrench1,
                    V_bar,
                    A_bar,
                    Z_bar,
                    res_qpos_out,
                    res_qvel_out,
                )
            else:
                _project_contact(
                    jnt_type,
                    jnt_qposadr,
                    jnt_dofadr,
                    dof_jntid,
                    dof_parentid,
                    qpos_in,
                    qvel_in,
                    qacc_in,
                    cdof_in,
                    lam,
                    worldid,
                    body_dofadr[b0] + body_dofnum[b0] - 1,
                    body_dofadr[b1] + body_dofnum[b1] - 1,
                    offset0,
                    offset1,
                    wrench0,
                    wrench1,
                    V_bar,
                    A_bar,
                    Z_bar,
                    res_qpos_out,
                    res_qvel_out,
                )
            return
        root0, root1 = body_rootid[b0], body_rootid[b1]
        offset0_bar, offset1_bar = wp.vec3(), wp.vec3()
        d0 = body_dofadr[b0] + body_dofnum[b0] - 1
        d1 = body_dofadr[b1] + body_dofnum[b1] - 1
        while wp.max(d0, d1) >= 0 and d0 != d1:
            dofid, side, offset, column = _contact_dof(cdof_in, worldid, d0, d1, offset0, offset1)
            angular = wp.spatial_top(column)
            h = side * column
            wp.atomic_add(res_qvel_out, worldid, dofid, wp.dot(h, V_bar))
            column_bar = side * (
                qvel_in[worldid, dofid] * V_bar + qacc_in[worldid, dofid] * A_bar + lam[worldid, dofid] * Z_bar
            )
            angular_bar = wp.spatial_top(column_bar)
            linear_bar = wp.spatial_bottom(column_bar)
            wp.atomic_add(
                res_cdof_out, worldid, dofid, wp.spatial_vector(angular_bar + wp.cross(offset, linear_bar), linear_bar)
            )
            # For offset = p - com, each root receives the opposite of its contribution to p.
            offset_bar = wp.cross(linear_bar, angular)
            if d0 > d1 or root0 == root1:
                offset0_bar += offset_bar
            else:
                offset1_bar += offset_bar
            d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)
        if root0 != 0:
            wp.atomic_sub(res_subtree_com_out, worldid, root0, offset0_bar)
        if root1 != 0 and root1 != root0:
            wp.atomic_sub(res_subtree_com_out, worldid, root1, offset1_bar)
        res_contact_pos_out[contactid] = offset0_bar + offset1_bar

    return kernel


@wp.func
def _flex_interpolation_vjp(
    # Model:
    flex_nodebodyid: wp.array[int],
    flex_cellempty: wp.array[bool],
    # In:
    celladr: int,
    coord: wp.vec3,
    cells: wp.vec3i,
    node_start: int,
    shell: bool,
    bodies: support.vec_interp_body,
    seed: support.vec_interp_weight,
) -> wp.vec3:
    grid = wp.cw_mul(coord, wp.vec3(float(cells[0]), float(cells[1]), float(cells[2])))
    ci = wp.clamp(int(wp.floor(grid[0])), 0, cells[0] - 1)
    cj = wp.clamp(int(wp.floor(grid[1])), 0, cells[1] - 1)
    ck = wp.clamp(int(wp.floor(grid[2])), 0, cells[2] - 1)
    lo, hi = float(0.0), float(1.0)
    if celladr >= 0:
        if flex_cellempty[celladr + (ci * cells[1] + cj) * cells[2] + ck]:
            best = float(MJ_MAXVAL)
            for cell in range(cells[0] * cells[1] * cells[2]):
                if not flex_cellempty[celladr + cell]:
                    cx, cy, cz = cell // (cells[1] * cells[2]), (cell // cells[2]) % cells[1], cell % cells[2]
                    lower = wp.vec3(float(cx), float(cy), float(cz))
                    delta = grid - wp.max(lower, wp.min(grid, lower + wp.vec3(1.0)))
                    if wp.length_sq(delta) < best:
                        best, ci, cj, ck = wp.length_sq(delta), cx, cy, cz
                        lo, hi = -0.02, 1.02
    raw = grid - wp.vec3(float(ci), float(cj), float(ck))
    local = wp.vec3(wp.clamp(raw[0], lo, hi), wp.clamp(raw[1], lo, hi), wp.clamp(raw[2], lo, hi))
    result = wp.vec3()
    for corner in range(8):
        if support.eval_basis_trilinear(local, corner) != 0.0:
            gi, gj, gk = ci + (corner >> 2), cj + ((corner >> 1) & 1), ck + (corner & 1)
            interior = shell and gi > 0 and gi < cells[0] and gj > 0 and gj < cells[1] and gk > 0 and gk < cells[2]
            ix, iy, iz = wp.vec3i(0, cells[0], gi), wp.vec3i(0, cells[1], gj), wp.vec3i(0, cells[2], gk)
            sx, sy, sz = float(gi) / float(cells[0]), float(gj) / float(cells[1]), float(gk) / float(cells[2])
            wx, wy, wz = wp.vec3(1.0 - sx, sx, -1.0), wp.vec3(1.0 - sy, sy, -1.0), wp.vec3(1.0 - sz, sz, -1.0)
            start, corner_bar = int(0) if interior else int(2), float(0.0)
            for a in range(start, 3):
                for b in range(start, 3):
                    for c in range(start, 3):
                        if not (interior and a == 2 and b == 2 and c == 2):
                            node = node_start + (ix[a] * (cells[1] + 1) + iy[b]) * (cells[2] + 1) + iz[c]
                            body = flex_nodebodyid[node]
                            for k in range(wp.static(support.MAX_INTERP_BODIES)):
                                if bodies[k] == body:
                                    corner_bar += seed[k] * (wx[a] * wy[b] * wz[c] if interior else 1.0)
            bits = wp.vec3i(corner >> 2, (corner >> 1) & 1, corner & 1)
            phi = wp.vec3(
                support._phi(local[0], bits[0]), support._phi(local[1], bits[1]), support._phi(local[2], bits[2])
            )
            for axis in range(3):
                if raw[axis] >= lo and raw[axis] <= hi:
                    result[axis] += (
                        corner_bar
                        * float(cells[axis] * (2 * bits[axis] - 1))
                        * phi[(axis + 1) % 3]
                        * phi[(axis + 2) % 3]
                    )
    return result


@wp.func
def _flex_participants(
    # Model:
    geom_bodyid: wp.array[int],
    flex_dim: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_vertbodyid: wp.array[int],
    flex_elem: wp.array[int],
    # Data in:
    flexvert_xpos_in: wp.array2d[wp.vec3],
    # In:
    geom: int,
    flex: int,
    elem: int,
    vert: int,
    pos: wp.vec3,
    world: int,
) -> tuple[wp.vec4i, wp.vec4]:
    """Body IDs and interpolation weights for one side of a flex contact."""
    if geom >= 0:
        return wp.vec4i(geom_bodyid[geom], -1, -1, -1), wp.vec4(1.0, 0.0, 0.0, 0.0)
    if vert >= 0:
        return wp.vec4i(flex_vertbodyid[flex_vertadr[flex] + vert], -1, -1, -1), wp.vec4(1.0, 0.0, 0.0, 0.0)
    ids = collision_flex_bwd.element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex, elem, vert)
    points = collision_flex_bwd.element_points(flexvert_xpos_in, world, ids)
    bodies = wp.vec4i(-1)
    for i in range(4):
        if ids[i] >= 0:
            bodies[i] = flex_vertbodyid[ids[i]]
    return bodies, collision_flex_bwd.element_weights(points, pos, flex_dim[flex])


@wp.func
def _flex_weights_contract(points: mat43, point: wp.vec3, seed: wp.vec4, dim: int):
    return wp.dot(collision_flex_bwd.element_weights(points, point, dim), seed)


@wp.kernel
def _flex_material_contract(
    # Model:
    opt_fricmix: int,
    opt_solmix: int,
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    flex_priority: wp.array[int],
    flex_solref: wp.array[wp.vec2],
    flex_solimp: wp.array[vec5],
    flex_friction: wp.array[wp.vec3],
    flex_margin: wp.array[float],
    # Data in:
    contact_geom_in: wp.array[wp.vec2i],
    contact_flex_in: wp.array[wp.vec2i],
    contact_worldid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    friction_bar: wp.array[vec5],
    solref_bar: wp.array[wp.vec2],
    solimp_bar: wp.array[vec5],
    margin_bar: wp.array[float],
    # Out:
    phi_out: wp.array[float],
):
    cid = wp.tid()
    if cid >= nacon_in[0] or contact_geom_in[cid][1] >= 0:
        return
    geom, flex, world = contact_geom_in[cid][0], contact_flex_in[cid], contact_worldid_in[cid]
    f = flex[1]
    margin = float(0.0)
    if geom >= 0:
        priority = geom_priority[geom]
        ref = geom_solref[world % geom_solref.shape[0], geom]
        imp = geom_solimp[world % geom_solimp.shape[0], geom]
        friction = geom_friction[world % geom_friction.shape[0], geom]
        margin = flex_margin[f]
    else:
        priority = flex_priority[flex[0]]
        ref = flex_solref[flex[0]]
        imp = flex_solimp[flex[0]]
        friction = flex_friction[flex[0]]
        if flex[0] != flex[1]:
            margin = flex_margin[flex[0]] + flex_margin[flex[1]]
    _dim, _gap, mixed_ref, mixed_imp, mixed_friction = collision_flex._mix_flex_contact_params(
        opt_fricmix,
        opt_solmix,
        3,
        priority,
        ref,
        imp,
        friction,
        0.0,
        3,
        flex_priority[f],
        flex_solref[f],
        flex_solimp[f],
        flex_friction[f],
        0.0,
    )
    phi_out[cid] = (
        wp.dot(mixed_ref, solref_bar[cid])
        + wp.dot(mixed_imp, solimp_bar[cid])
        + wp.dot(mixed_friction, friction_bar[cid])
        + margin * margin_bar[cid]
    )


@cache_kernel
def _flex_contact_residual(interpolated: bool, sparse: bool):
    count = support.MAX_INTERP_BODIES if interpolated else 4
    body_matrix = wp.types.matrix(shape=(2, count), dtype=int)
    weight_matrix = wp.types.matrix(shape=(2, count), dtype=float)
    weight_vector = wp.types.vector(length=count, dtype=float)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # Model:
        opt_timestep: wp.array[float],
        opt_disableflags: int,
        opt_impratio_invsqrt: wp.array[float],
        body_rootid: wp.array[int],
        body_weldid: wp.array[int],
        body_dofnum: wp.array[int],
        body_dofadr: wp.array[int],
        body_simple: wp.array[int],
        body_invweight0: wp.array2d[wp.vec2],
        dof_parentid: wp.array[int],
        geom_bodyid: wp.array[int],
        flex_dim: wp.array[int],
        flex_interp: wp.array[int],
        flex_cellnum: wp.array[wp.vec3i],
        flex_celladr: wp.array[int],
        flex_nodeadr: wp.array[int],
        flex_vertadr: wp.array[int],
        flex_elemdataadr: wp.array[int],
        flex_nodebodyid: wp.array[int],
        flex_vertbodyid: wp.array[int],
        flex_cellempty: wp.array[bool],
        flex_elem: wp.array[int],
        flex_vert0: wp.array[wp.vec3],
        # Data in:
        qvel_in: wp.array2d[float],
        qacc_in: wp.array2d[float],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        flexvert_xpos_in: wp.array2d[wp.vec3],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_friction_in: wp.array[vec5],
        contact_solref_in: wp.array[wp.vec2],
        contact_solreffriction_in: wp.array[wp.vec2],
        contact_solimp_in: wp.array[vec5],
        contact_dim_in: wp.array[int],
        contact_geom_in: wp.array[wp.vec2i],
        contact_flex_in: wp.array[wp.vec2i],
        contact_elem_in: wp.array[wp.vec2i],
        contact_vert_in: wp.array[wp.vec2i],
        contact_efc_address_in: wp.array2d[int],
        contact_worldid_in: wp.array[int],
        efc_pos_in: wp.array2d[float],
        efc_margin_in: wp.array2d[float],
        efc_force_in: wp.array2d[float],
        efc_state_in: wp.array2d[int],
        nacon_in: wp.array[int],
        # In:
        lam: wp.array2d[float],
        elliptic: bool,
        # Out:
        res_qvel_out: wp.array2d[float],
        res_cdof_out: wp.array2d[wp.spatial_vector],
        res_subtree_com_out: wp.array2d[wp.vec3],
        res_flexvert_xpos_out: wp.array2d[wp.vec3],
        res_contact_pos_out: wp.array[wp.vec3],
        res_contact_frame_out: wp.array[wp.mat33],
        res_efc_pos_out: wp.array2d[float],
        friction_bar_out: wp.array[vec5],
        solref_bar_out: wp.array[wp.vec2],
        solimp_bar_out: wp.array[vec5],
        margin_bar_out: wp.array[float],
    ):
        cid = wp.tid()
        if cid >= nacon_in[0]:
            return
        geom, flex = contact_geom_in[cid], contact_flex_in[cid]
        if geom[0] >= 0 and geom[1] >= 0:
            return
        row = contact_efc_address_in[cid, 0]
        if row < 0:
            return
        world = contact_worldid_in[cid]
        dim, state = contact_dim_in[cid], efc_state_in[world, row]
        force_ref = vec10()
        active = int(0)
        for k in range(10):
            if k < contact_efc_address_in.shape[1]:
                r = contact_efc_address_in[cid, k]
                if r >= 0:
                    force_ref[k] = efc_force_in[world, r]
                    if efc_state_in[world, r] != ConstraintState.SATISFIED:
                        active |= 1 << k
        if (elliptic and state == ConstraintState.SATISFIED) or (not elliptic and active == 0):
            return
        elem, vert = contact_elem_in[cid], contact_vert_in[cid]
        point = contact_pos_in[cid]
        # The same participants and barycentric weights are used in both residual passes.
        bodies, weights = body_matrix(-1), weight_matrix()
        if wp.static(interpolated):
            full_weights = weight_matrix()
        for side in range(2):
            if geom[side] >= 0 or flex_interp[flex[side]] == 0:
                side_bodies, side_weights = _flex_participants(
                    geom_bodyid,
                    flex_dim,
                    flex_vertadr,
                    flex_elemdataadr,
                    flex_vertbodyid,
                    flex_elem,
                    flexvert_xpos_in,
                    geom[side],
                    flex[side],
                    elem[side],
                    vert[side],
                    point,
                    world,
                )
                for k in range(4):
                    bodies[side, k] = side_bodies[k]
                    weights[side, k] = side_weights[k]
            if wp.static(interpolated):
                if geom[side] < 0 and flex_interp[flex[side]] != 0:
                    _count, interp_bodies, interp_weights = support.add_flex_interp_weights(
                        body_weldid,
                        flex_dim,
                        flex_interp,
                        flex_cellnum,
                        flex_celladr,
                        flex_nodeadr,
                        flex_vertadr,
                        flex_elemdataadr,
                        flex_nodebodyid,
                        flex_cellempty,
                        flex_elem,
                        flex_vert0,
                        flexvert_xpos_in,
                        flex[side],
                        elem[side],
                        vert[side],
                        point,
                        world,
                        1.0,
                        False,
                        0,
                        support.vec_interp_body(-1),
                        support.vec_interp_weight(),
                    )
                    bodies[side] = interp_bodies
                    weights[side] = interp_weights
                    full_weights[side] = interp_weights
                    if wp.static(not sparse):
                        # The dense forward Jacobian retains and renormalizes its top four bodies;
                        # its impedance still uses the full interpolation. Differentiate both paths.
                        top_bodies, top_weights = support._top4_interp(_count, interp_bodies, interp_weights)
                        for k in range(wp.static(count)):
                            weights[side, k] = 0.0
                            for j in range(4):
                                if bodies[side, k] >= 0 and bodies[side, k] == top_bodies[j]:
                                    weights[side, k] = top_weights[j]
        # Gather spatial motions at the contact point, including each participant's weight.
        velocity, acceleration, z = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
        invweight = float(0.0)
        weight_world = world % body_invweight0.shape[0]
        for side in range(2):
            sign = -1.0 if side == 0 else 1.0
            for k in range(wp.static(count)):
                body = bodies[side, k]
                if body >= 0:
                    weight = weights[side, k]
                    impedance_weight = weight
                    if wp.static(interpolated):
                        if geom[side] < 0 and flex_interp[flex[side]] != 0:
                            impedance_weight = full_weights[side, k]
                    invweight += impedance_weight * body_invweight0[weight_world, body][0]
                    weld = body_weldid[body]
                    start = body_dofadr[weld]
                    simple = body_simple[weld] == 2
                    dof = start + body_dofnum[weld] - 1
                    offset = point - subtree_com_in[world, body_rootid[body]]
                    while dof >= 0:
                        column = cdof_in[world, dof]
                        angular = wp.spatial_top(column)
                        motion = (
                            sign
                            * weight
                            * wp.spatial_vector(angular, wp.spatial_bottom(column) + wp.cross(angular, offset))
                        )
                        velocity += motion * qvel_in[world, dof]
                        acceleration += motion * qacc_in[world, dof]
                        z += motion * lam[world, dof]
                        if simple:
                            dof = dof - 1 if dof > start else -1
                        else:
                            dof = dof_parentid[dof]
        frame, friction = contact_frame_in[cid], contact_friction_in[cid]
        # Differentiate both factors of -lambda.T J.T force at the saved solver solution.
        jacobian_grad = wp.grad(_contact_jacobian_contract)(frame, friction, z, force_ref, dim, elliptic)
        force_grad = wp.grad(_contact_force_contract)(
            frame,
            friction,
            velocity,
            acceleration,
            efc_pos_in[world, row] - efc_margin_in[world, row],
            opt_timestep[world % opt_timestep.shape[0]],
            opt_impratio_invsqrt[world % opt_impratio_invsqrt.shape[0]],
            invweight,
            contact_solref_in[cid],
            contact_solreffriction_in[cid],
            contact_solimp_in[cid],
            opt_disableflags,
            dim,
            state,
            active,
            jacobian_grad[3],
            elliptic,
        )
        res_contact_frame_out[cid] += jacobian_grad[0] + force_grad[0]
        if friction_bar_out:
            friction_bar_out[cid] = jacobian_grad[1] + force_grad[1]
            solref_bar_out[cid] = force_grad[8] + force_grad[9]
            solimp_bar_out[cid] = force_grad[10]
            margin_bar_out[cid] = -force_grad[4]
        wp.atomic_add(res_efc_pos_out, world, row, force_grad[4])  # kernel_analyzer: ignore[atomic]
        velocity_bar, acceleration_bar = force_grad[2], force_grad[3]
        adjoint_bar, invweight_bar = jacobian_grad[2], force_grad[7]
        # Scatter the motion cotangents, then differentiate the barycentric interpolation.
        point_bar = wp.vec3()
        for side in range(2):
            sign = -1.0 if side == 0 else 1.0
            weight_bar = weight_vector()
            for k in range(wp.static(count)):
                body = bodies[side, k]
                if body >= 0:
                    weight = weights[side, k]
                    weld = body_weldid[body]
                    root = body_rootid[body]
                    start = body_dofadr[weld]
                    simple = body_simple[weld] == 2
                    dof = start + body_dofnum[weld] - 1
                    offset = point - subtree_com_in[world, root]
                    while dof >= 0:
                        column = cdof_in[world, dof]
                        angular = wp.spatial_top(column)
                        motion = wp.spatial_vector(angular, wp.spatial_bottom(column) + wp.cross(angular, offset))
                        motion_bar = (
                            qvel_in[world, dof] * velocity_bar
                            + qacc_in[world, dof] * acceleration_bar
                            + lam[world, dof] * adjoint_bar
                        )
                        weight_bar[k] += sign * wp.dot(motion, motion_bar)
                        wp.atomic_add(
                            res_qvel_out, world, dof, sign * weight * wp.dot(motion, velocity_bar)
                        )  # kernel_analyzer: ignore[atomic]
                        motion_bar *= sign * weight
                        angular_bar, linear_bar = wp.spatial_top(motion_bar), wp.spatial_bottom(motion_bar)
                        wp.atomic_add(
                            res_cdof_out,
                            world,
                            dof,
                            wp.spatial_vector(angular_bar + wp.cross(offset, linear_bar), linear_bar),
                        )  # kernel_analyzer: ignore[atomic]
                        wp.atomic_add(
                            res_subtree_com_out, world, root, wp.cross(angular, linear_bar)
                        )  # kernel_analyzer: ignore[atomic]
                        point_bar += wp.cross(linear_bar, angular)
                        if simple:
                            dof = dof - 1 if dof > start else -1
                        else:
                            dof = dof_parentid[dof]
            if wp.static(interpolated and not sparse):
                if geom[side] < 0 and flex_interp[flex[side]] != 0:
                    selected, contraction = float(0.0), float(0.0)
                    for k in range(wp.static(count)):
                        if weights[side, k] != 0.0:
                            selected += full_weights[side, k]
                            contraction += weights[side, k] * weight_bar[k]
                    for k in range(wp.static(count)):
                        weight_bar[k] = (weight_bar[k] - contraction) / selected if weights[side, k] != 0.0 else 0.0
            for k in range(wp.static(count)):
                if bodies[side, k] >= 0:
                    weight_bar[k] += invweight_bar * body_invweight0[weight_world, bodies[side, k]][0]
            if geom[side] < 0 and vert[side] < 0:
                ids = collision_flex_bwd.element_indices(
                    flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[side], elem[side], vert[side]
                )
                points = collision_flex_bwd.element_points(flexvert_xpos_in, world, ids)
                element_bar = wp.vec4(weight_bar[0], weight_bar[1], weight_bar[2], weight_bar[3])
                if wp.static(interpolated):
                    f = flex[side]
                    if flex_interp[f] != 0:
                        bary = collision_flex_bwd.element_weights(points, point, flex_dim[f])
                        coord = wp.vec3()
                        for k in range(4):
                            if ids[k] >= 0:
                                coord += bary[k] * flex_vert0[ids[k]]
                        coord_bar = _flex_interpolation_vjp(
                            flex_nodebodyid,
                            flex_cellempty,
                            flex_celladr[f],
                            coord,
                            flex_cellnum[f],
                            flex_nodeadr[f],
                            flex_interp[f] < 0,
                            bodies[side],
                            weight_bar,
                        )
                        for k in range(4):
                            element_bar[k] = wp.dot(coord_bar, flex_vert0[ids[k]]) if ids[k] >= 0 else 0.0
                points_bar, weight_point_bar, _seed_bar, _dim_bar = wp.grad(_flex_weights_contract)(
                    points, point, element_bar, flex_dim[flex[side]]
                )
                for k in range(4):
                    if ids[k] >= 0:
                        wp.atomic_add(
                            res_flexvert_xpos_out, world, ids[k], points_bar[k]
                        )  # kernel_analyzer: ignore[atomic]
                point_bar += weight_point_bar
        res_contact_pos_out[cid] += point_bar

    return kernel


def _flex_contact_backward(m: Model, d: Data, bc: BackwardContext):
    """Accumulates flex-contact residual cotangents at the recorded solver solution."""
    material_fields = ("geom_friction", *BackwardFields.FLEX_MATERIAL)
    material_grad = any(getattr(m, name).requires_grad for name in material_fields)
    material_bars = [
        wp.zeros(d.naconmax, dtype=dtype) if material_grad else None for dtype in (vec5, wp.vec2, vec5, float)
    ]
    wp.launch(
        _flex_contact_residual(bool(m.nflexnode), m.is_sparse),
        dim=d.naconmax,
        inputs=[
            m.opt.timestep,
            m.opt.disableflags,
            m.opt.impratio_invsqrt,
            m.body_rootid,
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_simple,
            m.body_invweight0,
            m.dof_parentid,
            m.geom_bodyid,
            m.flex_dim,
            m.flex_interp,
            m.flex_cellnum,
            m.flex_celladr,
            m.flex_nodeadr,
            m.flex_vertadr,
            m.flex_elemdataadr,
            m.flex_nodebodyid,
            m.flex_vertbodyid,
            m.flex_cellempty,
            m.flex_elem,
            m.flex_vert0,
            d.qvel,
            d.qacc,
            d.subtree_com,
            d.cdof,
            d.flexvert_xpos,
            d.contact.pos,
            d.contact.frame,
            d.contact.friction,
            d.contact.solref,
            d.contact.solreffriction,
            d.contact.solimp,
            d.contact.dim,
            d.contact.geom,
            d.contact.flex,
            d.contact.elem,
            d.contact.vert,
            d.contact.efc_address,
            d.contact.worldid,
            d.efc.pos,
            d.efc.margin,
            d.efc.force,
            d.efc.state,
            d.nacon,
            bc.lam,
            m.opt.cone == ConeType.ELLIPTIC,
        ],
        outputs=[
            bc.res_qvel,
            bc.adj_cdof,
            bc.adj_subtree_com,
            bc.res_flexvert_xpos,
            bc.adj_contact_pos,
            bc.adj_contact_frame,
            bc.adj_efc_pos,
            *material_bars,
        ],
    )
    if material_grad:
        names = (
            "geom_priority",
            "geom_solref",
            "geom_solimp",
            "geom_friction",
            "flex_priority",
            "flex_solref",
            "flex_solimp",
            "flex_friction",
            "flex_margin",
        )
        pairs = [(m.opt.fricmix, None), (m.opt.solmix, None)] + [
            (getattr(m, name), getattr(m, name).grad if name in material_fields else None) for name in names
        ]
        pairs += [
            (value, None) for value in (d.contact.geom, d.contact.flex, d.contact.worldid, d.nacon, *material_bars)
        ]
        phi = wp.empty(d.naconmax, dtype=float)
        util_bwd.launch_vjp(_flex_material_contract, d.naconmax, pairs, [phi], [wp.full(d.naconmax, -1.0)])


@event_scope
def _contact_backward(m: Model, d: Data, bc: BackwardContext, *, compact: bool = False):
    """Accumulate contact derivatives directly or through the geometry pose gradients."""
    project = use_contact_projection(m, d)
    if not project:
        bc.adj_subtree_com.zero_()
        bc.adj_cdof.zero_()

    # Only a single moving tree can use the same COM for both sides of every contact.
    single_free_base = project and m.ntree == 1 and bc.model_info is not None and bc.model_info.free_then_scalar
    det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
    wp.launch(
        _contact_residual(
            int(m.opt.cone),
            m.geom_friction.requires_grad,
            m.pair_friction.requires_grad,
            project,
            collision_primitive_bwd.primitive_pairs(m) if project else (),
            single_free_base,
            int(m.nmaxpyramid if m.opt.cone == ConeType.PYRAMIDAL else m.nmaxcondim),
            m.nq if det_atomics else 0,
            det_atomics,
            compact,
        ),
        dim=d.naconmax,
        # A warp per block spreads sparse contact batches across more SMs.
        block_dim=32,
        inputs=[
            m.ngeom,
            m.opt.timestep,
            m.opt.disableflags,
            m.opt.fricmix,
            m.opt.solmix,
            m.opt.impratio_invsqrt,
            m.body_rootid,
            m.body_weldid,
            m.body_dofnum,
            m.body_dofadr,
            m.body_invweight0,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.dof_jntid,
            m.dof_parentid,
            m.geom_type,
            m.geom_condim,
            m.geom_bodyid,
            m.geom_priority,
            m.geom_solref,
            m.geom_solimp,
            m.geom_size,
            m.geom_pos,
            m.geom_quat,
            m.geom_friction,
            m.geom_adhesion,
            m.pair_dim,
            m.pair_solref,
            m.pair_solreffriction,
            m.pair_solimp,
            m.pair_adhesion,
            m.pair_friction,
            m.nxn_pairid,
            d.qpos,
            d.qvel,
            d.qacc,
            d.xpos,
            d.xquat,
            d.geom_xpos,
            d.geom_xquat,
            d.subtree_com,
            d.cdof,
            d.contact.dist,
            d.contact.pos,
            d.contact.frame,
            d.contact.includemargin,
            d.contact.friction,
            d.contact.solref,
            d.contact.solreffriction,
            d.contact.solimp,
            d.contact.dim,
            d.contact.geom,
            d.contact.efc_address,
            d.contact.worldid,
            d.contact.geomcollisionid,
            d.efc.force,
            d.efc.state,
            d.nacon,
            bc.lam,
        ],
        outputs=[
            bc.res_qpos if project else None,
            bc.res_qvel,
            bc.adj_cdof,
            bc.adj_subtree_com,
            bc.adj_contact_pos,
            bc.adj_contact_frame,
            bc.adj_efc_pos,
            m.geom_friction.grad,
            m.pair_friction.grad,
        ],
    )

    if not project:
        if m.nflex:
            _flex_contact_backward(m, d, bc)
        collision_primitive_bwd.contact_qpos_vjp(m, d, bc)
        if m.nmocap:
            smooth_bwd.kinematics_mocap_backward(m, d, bc, contact=True)
        if m.nflex:
            # The vertex projection can now reuse the contact pose buffers.
            smooth_flex_bwd.scatter_vertex_gradients(m, d, bc, bc.res_flexvert_xpos, bc.res_qpos, mocap_scale=-1.0)


def constraint_backward(m: Model, d: Data, bc: BackwardContext, *, compact: bool = False):
    """Contract constraint forces with the implicit multiplier at the recorded acceleration."""
    if bc.solver_ctx is None:
        return
    if d.naconmax:
        _contact_backward(m, d, bc, compact=compact)
    _noncontact_backward(m, d, bc)
