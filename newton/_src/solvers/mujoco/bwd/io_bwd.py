# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Data transfer and workspace management for the backward pass."""

import dataclasses
import itertools
import weakref
from collections.abc import Iterable
from typing import Any

import warp as wp
from mujoco_warp._src import smooth, solver
from mujoco_warp._src.types import Data, DisableBit, EnableBit, IntegratorType, Model

from .. import diff
from . import collision_convex_bwd, constraint_bwd, smooth_bwd, solver_bwd, util_bwd
from .types_bwd import BackwardContext, BackwardFields, ModelInfo, SavedFwdKinematics, SavedIntegration, SavedStep

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _copy_step_inputs(
    # Data in:
    time_in: wp.array[float],
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    act_in: wp.array2d[float],
    qacc_warmstart_in: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    qfrc_applied_in: wp.array2d[float],
    xfrc_applied_in: wp.array2d[wp.spatial_vector],
    mocap_pos_in: wp.array2d[wp.vec3],
    mocap_quat_in: wp.array2d[wp.quat],
    overflow_in: wp.array[int],
    # Data out:
    time_out: wp.array[float],
    qpos_out: wp.array2d[float],
    qvel_out: wp.array2d[float],
    act_out: wp.array2d[float],
    qacc_warmstart_out: wp.array2d[float],
    ctrl_out: wp.array2d[float],
    qfrc_applied_out: wp.array2d[float],
    xfrc_applied_out: wp.array2d[wp.spatial_vector],
    mocap_pos_out: wp.array2d[wp.vec3],
    mocap_quat_out: wp.array2d[wp.quat],
    overflow_out: wp.array[int],
):
    worldid, i = wp.tid()
    if i == 0:
        time_out[worldid] = time_in[worldid]
        overflow_out[worldid] = overflow_in[worldid]
    if i < qpos_in.shape[1]:
        qpos_out[worldid, i] = qpos_in[worldid, i]
    if i < qvel_in.shape[1]:
        qvel_out[worldid, i] = qvel_in[worldid, i]
        qacc_warmstart_out[worldid, i] = qacc_warmstart_in[worldid, i]
    if i < act_in.shape[1]:
        act_out[worldid, i] = act_in[worldid, i]
    if ctrl_out and i < ctrl_in.shape[1]:
        ctrl_out[worldid, i] = ctrl_in[worldid, i]
    if qfrc_applied_out and i < qfrc_applied_in.shape[1]:
        qfrc_applied_out[worldid, i] = qfrc_applied_in[worldid, i]
    if xfrc_applied_out and i < xfrc_applied_in.shape[1]:
        xfrc_applied_out[worldid, i] = xfrc_applied_in[worldid, i]
    if mocap_pos_out and i < mocap_pos_in.shape[1]:
        mocap_pos_out[worldid, i] = mocap_pos_in[worldid, i]
    if mocap_quat_out and i < mocap_quat_in.shape[1]:
        mocap_quat_out[worldid, i] = mocap_quat_in[worldid, i]


@wp.kernel
def _copy_pose(
    # In:
    src: wp.array2d[Any],
    # Out:
    pose_out: wp.array2d[Any],
):
    w, i = wp.tid()
    pose_out[w, i] = src[w, i]


def _copy_retained(m: Model, d: Data, d_out: Data):
    """Carry state that the enabled forward stages may leave untouched."""
    sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
    fields = list(BackwardFields.STEP_COPY)
    if sleep or m.has_sensor_history or m.sensor_user_stages or m.opt.disableflags & DisableBit.SENSOR:
        fields.append("sensordata")
    skip_smooth = smooth.skip_qacc_smooth(m, d_out)
    if skip_smooth:
        fields.append("qacc_smooth")
    if skip_smooth or sleep:
        fields.extend(("qLD", "qLDiagInv"))
        if m.opt.integrator == IntegratorType.DISCRETE:
            fields.extend(("qHLD", "qHDiagInv"))
    if sleep:
        fields.extend(BackwardFields.SLEEP)
        if m.opt.integrator == IntegratorType.IMPLICIT:
            fields.append("qLU")
    if not m.opt.run_collision_detection:
        fields.extend(("nacon", "ncollision"))
        for name, a in vars(d.contact).items():
            if isinstance(a, wp.array) and a.size:
                wp.copy(vars(d_out.contact)[name], a)
    for name in fields:
        src, dst = vars(d)[name], vars(d_out)[name]
        if not src.size or src is dst:
            continue
        if name in BackwardFields.POSE:
            # wp.copy would also overwrite the gradients of these pose buffers.
            wp.launch(_copy_pose, dim=src.shape, inputs=[src], outputs=[dst])
        else:
            wp.copy(dst, src)


def _step_buffers(d: Data, *, source: Data | None = None):
    """Yield the byte range, field name and array for each nonempty step buffer."""
    for obj in (d, d.contact, d.efc, d.island_groups):
        for name, array in vars(obj).items():
            if not isinstance(array, wp.array) or not array.size:
                continue
            if source is not None and name in BackwardFields.USER and array is vars(source)[name]:
                continue  # Shared inputs are read-only. copy_state_step checks control callbacks.
            # Contact and constraint arrays can have the same field name.
            field = "contact." + name if obj is d.contact else name
            yield (*diff.array_bounds(array), field, array)


def _step_overlap(d: Data, d_out: Data, protected) -> str | None:
    """Return the first step output that overlaps a protected array or another output."""
    writes = _step_buffers(d_out, source=d)
    reads = ((lo, hi, "", array) for lo, hi, _, array in protected)
    active = []
    for lo, hi, name, array in sorted(itertools.chain(writes, reads), key=lambda x: x[0]):
        # Most allocations are disjoint. Only overlapping bounds require a stride check.
        if active:
            active = [entry for entry in active if entry[0] > lo]
        for _, field, other in active:
            if (name or field) and diff.overlaps(array, other):
                return name or field
        active.append((hi, name, array))
    return None


def _validate_step_output(d: Data, d_out: Data):
    """Check the output layout and storage before copying or recording a step."""
    for name in ("nworld", "naconmax", "naccdmax", "njmax", "njmax_nnz"):
        if vars(d)[name] != vars(d_out)[name]:
            raise ValueError(f"step requires matching {name}")
    for name in (*BackwardFields.STATE, "qacc", *BackwardFields.USER, *BackwardFields.POSE, "act_dot"):
        src, dst = vars(d)[name], vars(d_out)[name]
        if dst.device != src.device or dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(f"step requires matching {name} arrays")
    overlap = _step_overlap(d, d_out, _step_buffers(d))
    if overlap in ("M", "J", "contact.dist"):
        raise ValueError("step requires distinct dynamics and contact buffers")
    if overlap:
        raise ValueError(f"step requires distinct {overlap} buffers")


def copy_state_step(m: Model, d: Data, d_out: Data):
    """Copy step inputs and any cached values that the forward pass may leave unchanged."""
    _validate_step_output(d, d_out)
    if d.ctrl is d_out.ctrl and d.ctrl.size and m.callback.control and not (m.opt.disableflags & DisableBit.ACTUATION):
        raise ValueError("step requires distinct ctrl buffers when a control callback is enabled")
    inputs = [vars(d)[name] for name in BackwardFields.STATE]
    outputs = [vars(d_out)[name] for name in BackwardFields.STATE]
    width = max(1, m.nq, m.nv, m.na)
    for name in BackwardFields.USER:
        src, dst = vars(d)[name], vars(d_out)[name]
        inputs.append(src)
        outputs.append(dst if src is not dst else None)
        if src is not dst:
            width = max(width, src.shape[1])
    wp.launch(_copy_step_inputs, (d.nworld, width), inputs=[*inputs, d.overflow], outputs=[*outputs, d_out.overflow])
    _copy_retained(m, d, d_out)


@wp.kernel
def _copy_backward(
    # Out:
    grad_out: wp.array[float],
    next_grad_out: wp.array[float],
):
    i = wp.tid()
    grad_out[i] = grad_out[i] + next_grad_out[i]
    next_grad_out[i] = 0.0


def accumulate_copies(d_in: Data, d_out: Data, fields: tuple[str, ...]):
    """Accumulate cotangents of copied fields. Shared inputs already have them."""
    for name in fields:
        src, dst = vars(d_in)[name].grad, vars(d_out)[name].grad
        if src is None or dst is None or src.ptr == dst.ptr:
            continue
        if src.is_contiguous and dst.is_contiguous:
            # Neighboring lanes read neighboring components, including for spatial vectors.
            a, b = src.view(float).flatten(), dst.view(float).flatten()
            wp.launch(_copy_backward, dim=a.size, outputs=[a, b])
        else:
            wp.launch(util_bwd.accum_cols, dim=src.shape, inputs=[dst], outputs=[src])
            dst.zero_()


def _empty(a: wp.array) -> wp.array:
    return wp.empty_like(a, requires_grad=False)


def create_context(m: Model, d: Data, *, model_info: ModelInfo | None = None) -> BackwardContext:
    """Allocate a standalone context for individual reverse operations."""
    bc = BackwardContext(model_info=model_info)
    prepare(m, d, bc)
    return bc


def prepare(m: Model, d: Data, bc: BackwardContext, *, tiled_advance: bool = False):
    """Allocate workspace on first use, outside the recorded forward."""
    if bc.lam is not None:
        return
    bc.adj_qpos = _empty(d.qpos)
    if m.nflex:
        bc.res_flexvert_xpos = _empty(d.flexvert_xpos)
    bc.adj_qvel = _empty(d.qvel)
    bc.adj_qacc = _empty(d.qacc)
    bc.adj_efc_Ma = _empty(d.qvel)
    bc.qacc_delta = _empty(d.qvel)
    if not tiled_advance:
        bc.qpos = _empty(d.qpos)
        bc.qvel = _empty(d.qvel)
        bc.adj_qacc_step = _empty(d.qacc)
        if m.body_freeadr.size:
            bc.adj_dof = _empty(d.qvel)
    # Without constraint rows the adjoint uses the forward mass solver.
    if not tiled_advance or not d.njmax:
        bc.qLD = _empty(d.qLD)
        bc.qLDiagInv = _empty(d.qLDiagInv)
    bc.res_qpos = _empty(d.qpos)
    bc.res_qvel = _empty(d.qvel)
    if d.njmax and m.nv:
        if solver_bwd.use_tiled_solve(m, d):
            # Tiled solves keep H and the factor on chip. Reuse just the
            # forward row workspace, without allocating dense per-world matrices.
            bc.solver_ctx = solver.create_inverse_context(m, d)
            bc.lam = _empty(d.qvel)
        else:
            bc.solver_ctx = solver.create_solver_context(m, d)
            bc.lam = bc.solver_ctx.search
        bc.efc_force = _empty(d.efc.force)
        bc.efc_state = _empty(d.efc.state)
        if d.naconmax and not constraint_bwd.use_contact_projection(m, d):
            bc.collision_ctx = collision_convex_bwd.create_collision_backward_context(m, d)
            bc.adj_contact_pos = _empty(d.contact.pos)
            bc.adj_contact_frame = _empty(d.contact.frame)
            bc.adj_efc_pos = _empty(d.efc.pos)
    else:
        bc.lam = _empty(d.qvel)

    if any(p.requires_grad for p in smooth_bwd.inertial_parameters(m)):
        bc.adj_cinert = _empty(d.cinert)
        bc.adj_cfrc_body = _empty(d.cfrc_int)

    # Fused RNE writes into joint coordinates. Tendons, flexes and staged
    # geometry replay can still need the pose projection buffers.
    fused = smooth_bwd.use_fused_rne(m, bc.model_info)
    if not fused or m.ntendon or m.nflex or bc.adj_contact_pos is not None:
        prepare_kinematics(m, d, bc)
    if bc.adj_contact_pos is not None or not fused:
        bc.res_geom_xpos = _empty(d.geom_xpos)
        bc.res_geom_xquat = _empty(d.geom_xquat)
    if fused:
        return
    bc.adj_cdof_dot = _empty(d.cdof_dot)
    bc.adj_cvel = _empty(d.cvel)
    bc.smooth_children = _empty(d.cvel) if m.nbody > smooth.WORLD_SUM_BLOCK else None


def prepare_kinematics(m: Model, d: Data, bc: BackwardContext):
    """Share pose projection scratch between dynamics, tendons and flexes."""
    if bc.adj_cdof is not None:
        return
    bc.adj_mocap_pos = _empty(d.mocap_pos)
    bc.adj_mocap_quat = _empty(d.mocap_quat)
    bc.adj_cdof = _empty(d.cdof)
    bc.adj_subtree_com = _empty(d.subtree_com)
    bc.adj_xipos = _empty(d.xipos)
    bc.adj_xiquat = _empty(d.xiquat)
    bc.ceff = _empty(d.subtree_com)
    bc.kinematic_res_dof = _empty(d.qvel)
    if m.ntendon:
        bc.res_ten_length = _empty(d.ten_length)
        bc.res_ten_J = _empty(d.ten_J)


def reset(m: Model, bc: BackwardContext):
    """Clear accumulators before the staged reverse."""
    bc.adj_qpos.zero_()
    bc.adj_qvel.zero_()
    bc.adj_qacc_step.zero_()
    bc.res_qpos.zero_()
    bc.res_qvel.zero_()
    if m.body_freeadr.size:
        bc.adj_dof.zero_()


@wp.kernel(enable_backward=False)
def _copy_retained_poses(
    # Model:
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_mocapid: wp.array[int],
    geom_bodyid: wp.array[int],
    # Data in:
    xpos_in: wp.array2d[wp.vec3],
    xquat_in: wp.array2d[wp.quat],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    # Data out:
    xpos_out: wp.array2d[wp.vec3],
    xquat_out: wp.array2d[wp.quat],
    geom_xpos_out: wp.array2d[wp.vec3],
    geom_xquat_out: wp.array2d[wp.quat],
):
    worldid, geomid = wp.tid()
    if geomid == 0:
        xpos_out[worldid, 0] = xpos_in[worldid, 0]
        xquat_out[worldid, 0] = xquat_in[worldid, 0]
    if geom_xpos_out and geomid < geom_bodyid.shape[0]:
        bodyid = geom_bodyid[geomid]
        if body_weldid[bodyid] == 0 and body_mocapid[body_rootid[bodyid]] == -1:
            geom_xpos_out[worldid, geomid] = geom_xpos_in[worldid, geomid]
            geom_xquat_out[worldid, geomid] = geom_xquat_in[worldid, geomid]


def kinematics_data(m: Model, d_in: Data, d_bwd: Data, bc: BackwardContext) -> Data:
    """Redirect pose writes to scratch so replay preserves inputs to other taped kernels."""
    fields = BackwardFields.KINEMATICS_SCRATCH
    if m.ntendon:
        fields += BackwardFields.TENDON_SCRATCH
    if m.nflex:
        fields += BackwardFields.FLEX_SCRATCH
    if bc.xpos is None:
        for name in fields:
            setattr(bc, name, _empty(getattr(d_in, name)))
    scratch = {name: getattr(bc, name) for name in fields}
    # Only the world body and fixed geom poses need to be initialized.
    wp.launch(
        _copy_retained_poses,
        dim=(d_in.nworld, max(1, m.ngeom)),
        inputs=[
            m.body_rootid,
            m.body_weldid,
            m.body_mocapid,
            m.geom_bodyid,
            *(getattr(d_in, name) for name in BackwardFields.KINEMATICS_INIT),
        ],
        outputs=[scratch[name] for name in BackwardFields.KINEMATICS_INIT],
    )
    return dataclasses.replace(d_bwd, **scratch)


def replay_kinematics(m: Model, d_in: Data, d_bwd: Data, bc: BackwardContext) -> Data:
    """Recompute poses in scratch when a later call overwrote them."""
    poses = kinematics_data(m, d_in, d_bwd, bc)
    smooth.kinematics(m, poses)
    smooth.com_pos(m, poses)
    if m.nflex:
        smooth.flex(m, poses)
    if m.ntendon:
        # fwd_kinematics overwrites the path and moment arms but leaves ten_velocity intact.
        smooth.tendon(m, poses)
    return poses


def solver_data(d: Data, bc: BackwardContext) -> Data:
    """Redirect writes to private buffers so the recorded active set stays intact."""
    if bc.solver_ctx is None:
        return d
    efc = dataclasses.replace(d.efc, force=bc.efc_force, state=bc.efc_state)
    return dataclasses.replace(d, efc=efc)


def _get_context(
    m: Model,
    d: Data,
    model_info: ModelInfo | None,
    previous: Iterable[BackwardContext],
) -> BackwardContext:
    """Reuse scratch from an earlier step on this tape with the same layout."""
    key = (
        id(m),
        m.body_parentid,
        d.qpos.device.alias,
        d.nworld,
        d.naconmax,
        d.naccdmax,
        d.njmax,
        d.njmax_pad,
        d.njmax_nnz,
        d.qLD.shape,
        m.is_sparse,
        m.opt.integrator,
        m.opt.solver,
        m.opt.cone,
        m.opt.disableflags,
        m.opt.enableflags,
        m.opt.deterministic,
        m.opt.ccd_iterations,
        tuple((a.shape, a.requires_grad) for a in smooth_bwd.inertial_parameters(m)),
    )
    for bc in previous:
        if bc.layout == key:
            if model_info is not None:
                bc.model_info = model_info
            return bc
    return BackwardContext(layout=key, model_info=model_info)


# A caller may replay a checkpoint into the same buffers before backward.
# This lookup must not keep either the buffers or the recorded calls alive.
_STEP_RECORDINGS = weakref.WeakKeyDictionary()


def compact_fields(m: Model, info: ModelInfo) -> tuple[set[str], tuple[str, ...], tuple[str, ...]]:
    """Select the Data, constraint and contact fields used by a compact step."""
    fields = set(BackwardFields.STEP_SAVED + BackwardFields.DYNAMICS_SAVED)
    if m.body_freeadr.size and m.opt.integrator == IntegratorType.IMPLICITFAST:
        fields.add("crb")
    if info.actuator is None:
        fields.update(BackwardFields.TRANSMISSION)
    else:
        fields.remove("actuator_velocity")
    if m.nmocap or collision_convex_bwd.convex_pairs(m):
        fields.update(("geom_xpos", "geom_xquat"))
    if m.ntendon:
        fields.update(BackwardFields.ATTACHMENT_SAVED)
        fields.update(BackwardFields.TENDON_SCRATCH)
        fields.update(("geom_xpos", "geom_xquat", "ten_velocity"))
    fused = smooth_bwd.use_fused_rne(m, info)
    if not fused:
        fields.add("cdof_dot")
    if not fused or any(a.requires_grad for a in smooth_bwd.inertial_parameters(m)):
        fields.update(("xipos", "xiquat", "cinert"))
    return fields, BackwardFields.CONSTRAINT_SAVED, BackwardFields.CONTACT_SAVED


def _shared_workspace(
    m: Model, d: Data, d_out: Data, context: BackwardContext, previous: list[SavedStep]
) -> frozenset[str]:
    """Identify reused intermediates before this step overwrites any of them."""
    if not previous:
        return frozenset()
    # Complete workspace reuse needs dynamics replay. A compact tape can
    # instead share scratch while keeping every input to the step VJP.
    fields, rows, contacts = compact_fields(m, context.model_info)
    retained = fields.union(rows, ("contact." + name for name in contacts))
    workspace = set()
    required = set()
    outputs = tuple(_step_buffers(d_out))
    for buffer in outputs:
        name = buffer[2]
        if name in BackwardFields.STEP_SAVED:
            if name in fields:
                continue
        elif name not in BackwardFields.STEP_OPTIONAL and not name.startswith("contact."):
            required.add(buffer)
        workspace.add(buffer)
    # Only earlier buffers within the output address range need an exact overlap check.
    start = min((buf[0] for buf in outputs), default=0)
    end = max((buf[1] for buf in outputs), default=0)
    protected = set()
    shared = {}
    for step in previous:
        buffers = itertools.chain(step.in_buffers, step.out_buffers)
        protected.update(buf for buf in buffers if buf[0] < end and buf[1] > start)
        if step.context is context:
            common = workspace.intersection(step.out_buffers)
            if required <= common:
                shared[step] = common
            elif (
                common
                and not (m.nflex or m.eq_ten_adr.size or m.tendon_limited_adr.size)
                and solver_bwd.use_tiled_solve(step.m, d_out)
            ):
                # The tiled reconstruction handles rigid contacts, joint rows and tendon friction.
                names = {buf[2] for buf in common}
                if names.issuperset(BackwardFields.STEP_JACOBIAN) and names.isdisjoint(retained):
                    shared[step] = common
    for common in shared.values():
        protected.difference_update(common)
    if _step_overlap(d, d_out, protected):
        raise ValueError("step must preserve earlier states on the tape")

    # A second backward pass must also reconstruct the last user of each workspace.
    fields = set()
    for step, common in shared.items():
        names = {name for _, _, name, _ in common}
        step.shared_fields |= names
        fields.update(names)
    return frozenset(fields)


def save_step_inputs(
    tape: wp.Tape, m: Model, d: Data, d_out: Data, info: ModelInfo, model_fields: tuple[str, ...]
) -> SavedStep:
    """Check the output before promoting gradients and retain the input bindings."""
    previous = [state for _, state in diff.recorded_states(tape) if isinstance(state, (SavedStep, SavedFwdKinematics))]
    context = _get_context(m, d, info, (state.context for state in previous))
    _validate_step_output(d, d_out)
    shared_fields = _shared_workspace(m, d, d_out, context, [s for s in previous if isinstance(s, SavedStep)])

    # The scratch layout depends on the parameters requested at record time.
    parameters = (vars(m)[name] for name in model_fields)
    return SavedStep(
        m=diff.snapshot(m),
        d_in=diff.snapshot(d),
        d_out=d_out,
        context=context,
        integration=SavedIntegration(qacc_step=d_out.qacc),
        inactive=tuple(a for a in parameters if not a.requires_grad),
        shared_fields=shared_fields,
    )


def save_step_outputs(step: SavedStep):
    """Pair the original state and command with the solver and contact data from d_out."""
    d_in = step.d_in
    step.d_out = diff.snapshot(step.d_out)
    # A later policy can write the next command into d_out.ctrl.
    step.d_bwd = dataclasses.replace(
        step.d_out, time=d_in.time, qpos=d_in.qpos, qvel=d_in.qvel, act=d_in.act, ctrl=d_in.ctrl
    )
    step.in_buffers = tuple(_step_buffers(d_in))
    step.out_buffers = tuple(_step_buffers(step.d_out))
    # Captured forwards already write their temporaries at fixed addresses.
    if not d_in.qpos.device.is_capturing and step.integration.Q is not None:
        _STEP_RECORDINGS.setdefault(step.d_out.qacc, weakref.WeakSet()).add(step)


def step_replays(m: Model, d_out: Data | None, *, d_in: Data | None = None) -> tuple[SavedStep, ...]:
    """Find steps whose integration values this forward will refresh."""
    if d_out is None or d_out is d_in or not (records := _STEP_RECORDINGS.get(d_out.qacc)):
        return ()
    # A standalone integrator only receives the output Data of the recorded step.
    in_buffers = tuple(_step_buffers(d_in)) if d_in is not None else None
    out_buffers = tuple(_step_buffers(d_out))
    return tuple(
        step
        for step in records
        if step.context.model_info.m_ref() is m
        and step.out_buffers == out_buffers
        and (in_buffers is None or step.in_buffers == in_buffers)
        and step.m.opt.integrator == m.opt.integrator
        and step.m.opt.disableflags == m.opt.disableflags
        and step.m.opt.enableflags == m.opt.enableflags
        and step.m.opt.warn_overflow == m.opt.warn_overflow
    )


def _save_poses(fk: SavedFwdKinematics):
    fields = ("qpos", "mocap_quat", *BackwardFields.KINEMATICS_SAVED)
    # A later FK call can overwrite these attachment poses before backward.
    if fk.m.ntendon or fk.m.nflex:
        fields += BackwardFields.ATTACHMENT_SAVED
    if fk.m.ntendon:
        fields += BackwardFields.TENDON_SAVED
    if fk.m.nflex:
        fields += BackwardFields.FLEX_SAVED
    saved = {name: wp.clone(a, requires_grad=False) for name in fields if (a := vars(fk.d_out)[name]).size}
    fk.d_bwd = dataclasses.replace(fk.d_out, **saved)


def save_kinematics_inputs(tape: wp.Tape, m: Model, d: Data) -> SavedFwdKinematics:
    """Preserve earlier poses before a refresh overwrites them."""
    previous = (s.context for _, s in diff.recorded_states(tape) if isinstance(s, (SavedFwdKinematics, SavedStep)))
    bc = _get_context(m, d, None, previous)
    fk = SavedFwdKinematics(m=diff.snapshot(m), d_out=diff.snapshot(d), context=bc)
    for index, state in diff.recorded_states(tape):
        if not isinstance(state, (SavedFwdKinematics, SavedStep)):
            continue
        if not any(diff.overlaps(vars(state.d_out)[name], vars(d)[name]) for name in BackwardFields.KINEMATICS_SAVED):
            continue
        if isinstance(state, SavedStep):
            fk.previous_step = state
            fk.adjacent = index == len(tape.launches) - 1
            break
        # A second refresh can have a different qpos binding with the same pose storage.
        if state.d_bwd is state.d_out:
            _save_poses(state)
    return fk


def save_kinematics_outputs(fk: SavedFwdKinematics):
    step = fk.previous_step
    if step is None:
        # A standalone FK can be followed by another in-place call.
        _save_poses(fk)
        return
    # Borrow the latest poses. The step VJP needs the old input configuration.
    fk.d_bwd = fk.d_out
    step.replay_poses = True
    if fk.adjacent and all(vars(step.d_out)[name] is vars(fk.d_out)[name] for name in BackwardFields.POSE):
        step.poses_used = False
