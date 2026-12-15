# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Adjoints for the Newton constraint solver."""

from typing import Any

import warp as wp
from mujoco_warp._src import constraint, island, smooth, solver, util_misc
from mujoco_warp._src.types import (
    ConeType,
    ConstraintState,
    ConstraintType,
    Data,
    InverseContext,
    JointType,
    Model,
    vec5,
    vec6,
    vec12,
)
from mujoco_warp._src.warp_util import cache_kernel, efc_threads_per_world, event_scope, tile_sync

from . import constraint_bwd, util_bwd
from .types_bwd import BackwardContext

wp.set_module_options({"enable_backward": False})


@wp.func
def _row(
    # Data in:
    efc_D_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    # In:
    w: int,
    row: int,
    nequality: int,
    nfriction: int,
    value: float,
    # Data out:
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    # Out:
    Jaref_out: wp.array2d[float],
) -> float:
    """Reevaluate the forward force law and return the active row's curvature."""
    friction = nequality <= row and row < nequality + nfriction
    loss = efc_frictionloss_in[w, row] if friction else 0.0
    weight = efc_D_in[w, row]
    result = solver._eval_constraint(
        row < nequality, friction, False, value, weight, loss, row, -1, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    state = int(result[1])
    efc_force_out[w, row] = result[0]
    efc_state_out[w, row] = state
    Jaref_out[w, row] = value
    return weight if state == ConstraintState.QUADRATIC else 0.0


@wp.kernel(enable_backward=False)
def _prepare_sparse_rows(
    # Data in:
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    qacc_in: wp.array2d[float],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    # In:
    stride: int,
    # Data out:
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    # Out:
    Jaref_out: wp.array2d[float],
):
    """Evaluate independent pyramidal rows at the recorded acceleration."""
    w, lane = wp.tid()
    ne, nf = ne_in[w], nf_in[w]
    for row in range(lane, wp.min(nefc_in[w], Jaref_out.shape[1]), stride):
        value = solver._sparse_row_dot(efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, w, row, qacc_in)
        value -= efc_aref_in[w, row]
        _row(efc_D_in, efc_frictionloss_in, w, row, ne, nf, value, efc_force_out, efc_state_out, Jaref_out)


MAX_TILED_NV = 40


def use_tiled_solve(m: Model, d: Data) -> bool:
    """Whether one warp can build and solve each world's Newton system."""
    # At record time make_constraint may not have set d.island_order yet.
    return (
        d.qacc.device.is_cuda
        and m.is_sparse
        and 0 < m.nv <= MAX_TILED_NV
        and not island.island_rows(m)
        and not island.rows_in_island_order(d)
    )


def _prepare_rows(m: Model, d: Data, bc: BackwardContext):
    """Recompute the constraint forces and states used by the Hessian and residual VJPs."""
    ctx = bc.solver_ctx
    ctx.done.zero_()
    # Elliptic forces read neighboring rows. Island ordering may mix dense and sparse rows.
    if not m.is_sparse or m.opt.cone != ConeType.PYRAMIDAL or island.rows_in_island_order(d):
        solver._init_jaref(m, d, ctx, done=ctx.done)
        solver._update_efc_force(m, d, ctx)
        return
    stride = efc_threads_per_world(d.nworld, d.njmax, d.qacc.device, _prepare_sparse_rows)
    wp.launch(
        _prepare_sparse_rows,
        dim=(d.nworld, stride),
        inputs=[
            d.ne,
            d.nf,
            d.nefc,
            d.qacc,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.D,
            d.efc.aref,
            d.efc.frictionloss,
            stride,
        ],
        outputs=[d.efc.force, d.efc.state, ctx.Jaref],
    )


@cache_kernel
def scatter_mass(nC: int, lanes: int):
    """Expand a packed inertia matrix into a zeroed upper-triangular tile."""
    # Issue coalesced loads together before synchronizing on each scatter.
    # Bound the register footprint as in the forward on-chip Newton solver.
    batch = min(16, (nC + lanes - 1) // lanes)
    indices = wp.types.vector(length=batch, dtype=int)
    values = wp.types.vector(length=batch, dtype=float)

    @wp.func
    def scatter(
        # Model:
        M_colind: wp.array[int],
        M_hinit_i: wp.array[int],
        # In:
        packed: wp.array2d[float],
        w: int,
        lane: int,
        # Out:
        matrix_out: Any,
    ):
        for start in range(0, wp.static(nC), wp.static(batch * lanes)):
            rows, cols, vals = indices(), indices(), values()
            for j in range(wp.static(batch)):
                k = wp.min(start + j * wp.static(lanes) + lane, wp.static(nC - 1))
                rows[j] = M_hinit_i[k]
                cols[j] = M_colind[k]
                vals[j] = packed[w, k]
            for j in range(wp.static(batch)):
                valid = start + j * wp.static(lanes) + lane < wp.static(nC)
                wp.tile_scatter_masked(matrix_out, cols[j], rows[j], vals[j], valid)

    return scatter


@cache_kernel
def bordered_solve(nv: int):
    """Solve a symmetric positive definite system just wider than a warp.

    Split the system matrix into [B C; C' A] with A of width 32. Eliminate the small leading
    block B, then factor the Schur complement two columns at a time. Keeping
    individual rows in registers avoids a padded dense factor in shared memory.
    """
    width = 32
    extra = nv - width
    row_type = wp.types.vector(length=width, dtype=float)
    border_type = wp.types.vector(length=extra, dtype=float)
    block_type = wp.types.matrix(shape=(extra, extra), dtype=float)

    @wp.func
    def entry(values: Any, i: int, j: int):
        return values[wp.min(i, j), wp.max(i, j)]

    @wp.func
    def leading(B: block_type, b: border_type):
        for k in range(wp.static(extra)):
            inv = 1.0 / B[k, k]
            B[k, k] = inv
            for i in range(k + 1, wp.static(extra)):
                factor = B[i, k] * inv
                b[i] -= factor * b[k]
                for j in range(k + 1, wp.static(extra)):
                    B[i, j] -= factor * B[k, j]
        for it in range(wp.static(extra)):
            k = wp.static(extra) - 1 - it
            for j in range(k + 1, wp.static(extra)):
                b[k] -= B[k, j] * b[j]
            b[k] *= B[k, k]
        return b

    @wp.func
    def solve(values: Any, rhs: Any, lane: int, pivots: Any, columns: Any):
        i = lane + wp.static(extra)
        B = block_type()
        col, head = border_type(), border_type()
        for j in range(wp.static(extra)):
            for k in range(wp.static(extra)):
                B[j, k] = entry(values, j, k)
            col[j] = entry(values, j, i)
            head[j] = rhs[j]
        z = leading(B, col)
        b = rhs[i] - wp.dot(z, head)
        wp.tile_assign(columns, wp.tile(col))
        row = row_type()
        for j in range(wp.static(width)):
            row[j] = entry(values, j + wp.static(extra), i)
            for k in range(wp.static(extra)):
                row[j] -= z[k] * columns[k, j]

        # LDL' with two scalar pivots per exchange. The two pivot rows
        # keep the upper triangle used in back substitution.
        diagonal = float(0.0)
        lower = float(0.0)
        for panel in range(wp.static(width // 2)):
            k = 2 * panel
            base = 3 * (panel & 1)
            a0, a1 = row[k], row[k + 1]
            wp.tile_assign(pivots, wp.tile(wp.vec3(a0, a1, b)), offset=(base, 0))
            p0 = wp.vec3(pivots[base, k], pivots[base + 1, k], pivots[base + 2, k])
            p1 = wp.vec3(pivots[base, k + 1], pivots[base + 1, k + 1], pivots[base + 2, k + 1])
            inv0 = 1.0 / p0[0]
            ratio = p0[1] * inv0
            inv1 = 1.0 / (p1[1] - ratio * p0[1])
            f1 = (a1 - a0 * ratio) * inv1
            f0 = a0 * inv0 - ratio * f1
            if lane <= k + 1:
                f0 = wp.where(lane == k + 1, ratio, 0.0)
                f1 = 0.0
            if lane // 2 == panel:
                diagonal = wp.where(lane == k, inv0, inv1)
                lower = ratio
            b = b - f0 * p0[2] - f1 * p1[2]
            for j in range(k + 2, wp.static(width)):
                row[j] = row[j] - f0 * pivots[base, j] - f1 * pivots[base + 1, j]

        value = float(0.0)
        tile_sync()
        for panel in range(wp.static(width // 2)):
            k = wp.static(width) - 2 - 2 * panel
            # Alternate the source rows so no extra barrier is needed before writing.
            base = 2 * (panel & 1)
            wp.tile_assign(pivots, wp.tile(wp.vec2(b * diagonal, lower)), offset=(base, 0))
            x1 = pivots[base, k + 1]
            x0 = pivots[base, k] - pivots[base + 1, k] * x1
            value = wp.where(lane == k, x0, wp.where(lane == k + 1, x1, value))
            b = b - row[k] * x0 - row[k + 1] * x1
        wp.tile_scatter_masked(rhs, i, value, True)
        # Recover the leading entries as B^-1 (head - C x).
        result = leading(B, head) - wp.tile_sum(wp.tile(z * value, preserve_type=True))[0]
        wp.tile_scatter_masked(rhs, lane, result[wp.min(lane, wp.static(extra - 1))], lane < wp.static(extra))

    return solve


@wp.kernel(enable_backward=False)
def _noncontact_columns(
    # Model:
    qpos0: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_range: wp.array2d[wp.vec2],
    jnt_margin: wp.array2d[float],
    dof_frictionloss: wp.array2d[float],
    eq_obj1id: wp.array[int],
    eq_obj2id: wp.array[int],
    eq_data: wp.array2d[vec12],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    tendon_frictionloss: wp.array2d[float],
    # Data in:
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nl_in: wp.array[int],
    nefc_in: wp.array[int],
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    ten_J_in: wp.array2d[float],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    # Data out:
    efc_J_rownnz_out: wp.array2d[int],
    efc_J_rowadr_out: wp.array2d[int],
    efc_J_colind_out: wp.array3d[int],
    efc_J_out: wp.array3d[float],
    efc_pos_out: wp.array2d[float],
    efc_margin_out: wp.array2d[float],
    efc_vel_out: wp.array2d[float],
    efc_frictionloss_out: wp.array2d[float],
):
    """Rebuild noncontact CSR rows in their recorded order for the solve and constraint VJP."""
    # Only allocated rows have stored types and IDs. They may be packed from
    # zero because the contact columns will live only in the Hessian kernel.
    w = wp.tid()
    limit_start = ne_in[w] + nf_in[w]
    end = wp.min(nefc_in[w], wp.min(limit_start + nl_in[w], efc_id_in.shape[1]))
    base = int(0)
    for r in range(end):
        nnz = int(1)
        pos, margin, vel, loss = float(0.0), float(0.0), float(0.0), float(0.0)
        i = efc_id_in[w, r]
        kind = efc_type_in[w, r]
        if kind == ConstraintType.FRICTION_DOF:
            efc_J_colind_out[w, 0, base] = i
            efc_J_out[w, 0, base] = 1.0
            vel = qvel_in[w, i]
            loss = dof_frictionloss[w % dof_frictionloss.shape[0], i]
        elif kind == ConstraintType.FRICTION_TENDON:
            loss = tendon_frictionloss[w % tendon_frictionloss.shape[0], i]
            nnz = ten_J_rownnz[i]
            src = ten_J_rowadr[i]
            for k in range(nnz):
                col = ten_J_colind[src + k]
                value = ten_J_in[w, src + k]
                efc_J_colind_out[w, 0, base + k] = col
                efc_J_out[w, 0, base + k] = value
                vel += value * qvel_in[w, col]
        elif kind == ConstraintType.EQUALITY:
            # Only joint equalities are supported by the step adjoint.
            joint1 = eq_obj1id[i]
            dof1, q1 = jnt_dofadr[joint1], jnt_qposadr[joint1]
            efc_J_colind_out[w, 0, base] = dof1
            efc_J_out[w, 0, base] = 1.0
            vel = qvel_in[w, dof1]
            pos = qpos_in[w, q1] - qpos0[w % qpos0.shape[0], q1]
            data = eq_data[w % eq_data.shape[0], i]
            joint = eq_obj2id[i]
            if joint >= 0:
                dof2, q2 = jnt_dofadr[joint], jnt_qposadr[joint]
                x = qpos_in[w, q2] - qpos0[w % qpos0.shape[0], q2]
                value, slope = util_misc.equality_polynomial(data, x)
                pos -= value
                vel -= qvel_in[w, dof2] * slope
                nnz = 2
                efc_J_colind_out[w, 0, base + 1] = dof2
                efc_J_out[w, 0, base + 1] = -slope
            else:
                pos -= data[0]
        elif kind == ConstraintType.LIMIT_JOINT:
            q, dof = jnt_qposadr[i], jnt_dofadr[i]
            bounds = jnt_range[w % jnt_range.shape[0], i]
            margin = jnt_margin[w % jnt_margin.shape[0], i]
            if jnt_type[i] == JointType.BALL:
                nnz = 3
                quat = wp.quat(qpos_in[w, q], qpos_in[w, q + 1], qpos_in[w, q + 2], qpos_in[w, q + 3])
                axis, pos = constraint._limit_ball_dist(quat, bounds, margin)
                for k in range(3):
                    efc_J_colind_out[w, 0, base + k] = dof + k
                    efc_J_out[w, 0, base + k] = -axis[k]
                    vel -= axis[k] * qvel_in[w, dof + k]
            else:
                # When both sides are within the margin the lower row comes first.
                second = r > limit_start and efc_id_in[w, r - 1] == i
                lower = qpos_in[w, q] - bounds[0] < margin and not second
                pos = wp.where(lower, qpos_in[w, q] - bounds[0], bounds[1] - qpos_in[w, q]) - margin
                sign = wp.where(lower, 1.0, -1.0)
                vel = sign * qvel_in[w, dof]
                efc_J_colind_out[w, 0, base] = dof
                efc_J_out[w, 0, base] = sign
        else:
            nnz = 0
        efc_J_rownnz_out[w, r] = nnz
        efc_J_rowadr_out[w, r] = base
        efc_pos_out[w, r] = pos + margin
        efc_margin_out[w, r] = margin
        efc_vel_out[w, r] = vel
        efc_frictionloss_out[w, r] = loss
        base += nnz


def noncontact_jacobian(m: Model, d: Data):
    """Populate compact row scratch for the implicit solve and the noncontact VJP."""
    wp.launch(
        _noncontact_columns,
        dim=d.nworld,
        inputs=[
            m.qpos0,
            m.jnt_type,
            m.jnt_qposadr,
            m.jnt_dofadr,
            m.jnt_range,
            m.jnt_margin,
            m.dof_frictionloss,
            m.eq_obj1id,
            m.eq_obj2id,
            m.eq_data,
            m.ten_J_rownnz,
            m.ten_J_rowadr,
            m.ten_J_colind,
            m.tendon_frictionloss,
            d.ne,
            d.nf,
            d.nl,
            d.nefc,
            d.qpos,
            d.qvel,
            d.ten_J,
            d.efc.type,
            d.efc.id,
        ],
        outputs=[
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.pos,
            d.efc.margin,
            d.efc.vel,
            d.efc.frictionloss,
        ],
    )


@wp.func
def _contact_support(
    # Model:
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    # Data in:
    subtree_com_in: wp.array2d[wp.vec3],
    # In:
    body_dofmask: wp.array[wp.uint64],
    w: int,
    geom: wp.vec2i,
    point: wp.vec3,
):
    """Common ancestors cancel from the relative motion at a contact."""
    b0, b1 = geom_bodyid[geom[0]], geom_bodyid[geom[1]]
    first = body_dofmask[b0]
    mask = first ^ body_dofmask[b1]
    return first, mask, point - subtree_com_in[w, body_rootid[b0]], point - subtree_com_in[w, body_rootid[b1]]


# TODO(team): Use wp.bit_count directly once Warp 1.19 is the minimum.
@wp.func
def _bit_count(mask: wp.uint64) -> int:
    if wp.static(hasattr(wp, "bit_count")):
        return int(wp.bit_count(mask))
    else:
        count = int(0)
        while mask != wp.uint64(0):
            mask = mask & (mask - wp.uint64(1))
            count += 1
        return count


@wp.func
def _contact_column(
    # Model:
    nv: int,
    # Data in:
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    w: int,
    first: wp.uint64,
    mask: wp.uint64,
    offset0: wp.vec3,
    offset1: wp.vec3,
):
    """Take the next DOF in the forward sparse row's descending order."""
    bit = mask & (wp.uint64(0) - mask)
    col = nv - 1 - _bit_count(bit - wp.uint64(1))
    negative = (bit & first) != wp.uint64(0)
    twist = constraint_bwd.axis_at_point(cdof_in[w, col], wp.where(negative, offset0, offset1))
    if negative:
        twist = -twist
    return col, twist, mask ^ bit


@wp.func
def _project_axis(frame: wp.mat33, motion: wp.spatial_vector, axis: int) -> float:
    """Match the component order and rounding of _efc_contact_jac_sparse."""
    direction = constraint_bwd.frame_axis(frame, axis % 3)
    velocity = wp.where(axis < 3, wp.spatial_bottom(motion), wp.spatial_top(motion))
    value = float(0.0)
    for xyz in range(3):
        value += direction[xyz] * velocity[xyz]
    return value


@wp.func
def _project_edge(motion: wp.spatial_vector, normal: wp.vec3, tangent: wp.vec3, angular: bool, scale: float) -> float:
    """Project a pyramidal edge in the same order as the forward sparse Jacobian."""
    linear = wp.spatial_bottom(motion)
    direction = wp.where(angular, wp.spatial_top(motion), linear)
    n, t = float(0.0), float(0.0)
    for i in range(3):
        n += normal[i] * linear[i]
        t += tangent[i] * direction[i]
    return n + scale * t


@wp.func
def _has_seed(x: float) -> int:
    return int(x != 0.0)


# One warp owns a small Hessian. Keep a chunk of J in shared memory only
# until the forward solver has accumulated its contribution to H.
_BLOCK_SIZE = 32
_ROW_CHUNK = 24


@cache_kernel
def _solve_sparse(
    nv: int, nC: int, njmax: int, lanes: int, max_condim: int, assemble_jacobian: bool, split_free_joint: bool = False
):
    elliptic = max_condim > 0
    row_terms = solver._elliptic_row_terms_func(False)
    width = (nv + 3) // 4 * 4
    nblock = solver.jtdaj_upper_nblock(width)
    chunk = min(_ROW_CHUNK, njmax, lanes)

    # After assembly, use the space occupied by J for the six pivot rows and leading columns.
    bordered = lanes == 32 and 32 < nv <= MAX_TILED_NV and chunk >= 6 + nv - 32
    scatter = scatter_mass(nC, lanes)
    solve = bordered_solve(nv) if bordered else None

    @wp.kernel(
        module="unique",
        enable_backward=False,
        grid_stride=False,
        **util_bwd.register_limit(None if bordered and not (elliptic or assemble_jacobian) else 144),
        module_options={"max_unroll": 32 if bordered else 16},
    )
    def kernel(
        # Model:
        opt_impratio_invsqrt: wp.array[float],
        body_rootid: wp.array[int],
        geom_bodyid: wp.array[int],
        M_colind: wp.array[int],
        M_hinit_i: wp.array[int],
        # Data in:
        ne_in: wp.array[int],
        nf_in: wp.array[int],
        nefc_in: wp.array[int],
        qacc_in: wp.array2d[float],
        subtree_com_in: wp.array2d[wp.vec3],
        cdof_in: wp.array2d[wp.spatial_vector],
        M_in: wp.array2d[float],
        contact_pos_in: wp.array[wp.vec3],
        contact_frame_in: wp.array[wp.mat33],
        contact_friction_in: wp.array[vec5],
        contact_dim_in: wp.array[int],
        contact_geom_in: wp.array[wp.vec2i],
        contact_efc_address_in: wp.array2d[int],
        efc_type_in: wp.array2d[int],
        efc_id_in: wp.array2d[int],
        efc_J_rownnz_in: wp.array2d[int],
        efc_J_rowadr_in: wp.array2d[int],
        efc_J_colind_in: wp.array3d[int],
        efc_J_in: wp.array3d[float],
        efc_D_in: wp.array2d[float],
        efc_aref_in: wp.array2d[float],
        efc_frictionloss_in: wp.array2d[float],
        # In:
        body_dofmask: wp.array[wp.uint64],
        hessian_rhs: wp.array2d[float],
        adj_efc_Ma: wp.array2d[float],
        # Data out:
        efc_force_out: wp.array2d[float],
        efc_state_out: wp.array2d[int],
        # Out:
        Jaref_out: wp.array2d[float],
        lam_out: wp.array2d[float],
    ):
        w, lane = wp.tid()
        ne, nf = ne_in[w], nf_in[w]
        nefc = wp.min(nefc_in[w], wp.static(njmax))
        if wp.static(elliptic):
            # Cone rows are coupled, including across chunk boundaries. Evaluate
            # J*a - aref first. The collective M scatter synchronizes the lanes.
            for r in range(lane, nefc, wp.static(lanes)):
                if wp.static(assemble_jacobian) and efc_type_in[w, r] >= ConstraintType.CONTACT_FRICTIONLESS:
                    cid = efc_id_in[w, r]
                    first_mask, remaining, off0, off1 = _contact_support(
                        body_rootid,
                        geom_bodyid,
                        subtree_com_in,
                        body_dofmask,
                        w,
                        contact_geom_in[cid],
                        contact_pos_in[cid],
                    )
                    slot = r - contact_efc_address_in[cid, 0]
                    contact_frame = contact_frame_in[cid]
                    raw = float(0.0)
                    while remaining != wp.uint64(0):
                        col, motion, remaining = _contact_column(
                            wp.static(nv), cdof_in, w, first_mask, remaining, off0, off1
                        )
                        raw += _project_axis(contact_frame, motion, slot) * qacc_in[w, col]
                elif wp.static(assemble_jacobian) and efc_type_in[w, r] < 0:
                    raw = 0.0
                else:
                    raw = solver._sparse_row_dot(
                        efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, w, r, qacc_in
                    )
                Jaref_out[w, r] = raw - efc_aref_in[w, r]
        else:
            acc = wp.tile_load(qacc_in[w], shape=wp.static(nv), storage="shared", bounds_check=False)

        # Scatter M from lower CSR to the upper triangle. Padded rows are identity.
        h = wp.tile_zeros((width, width), dtype=float, storage="shared")
        scatter(M_colind, M_hinit_i, M_in, w, lane, h)
        for it in range(wp.static((width - nv + lanes - 1) // lanes)):
            padding = it * wp.static(lanes) + lane
            i = wp.min(wp.static(nv) + padding, wp.static(width - 1))
            wp.tile_scatter_masked(h, i, i, 1.0, padding < wp.static(width - nv))

        # Expand one row per lane for the forward upper-triangle update.
        J = wp.tile_empty((chunk, width), dtype=float, storage="shared")
        for start in range(0, nefc, wp.static(chunk)):
            count = wp.min(wp.static(chunk), nefc - start)
            wp.tile_assign(J, wp.tile_zeros((chunk, width), dtype=float, storage="register"))
            D = wp.tile_empty((chunk,), dtype=float, storage="shared")
            live = lane < count
            row = start + wp.min(lane, count - 1)
            if wp.static(assemble_jacobian):
                nnz, base = int(0), int(0)
                sign = float(0.0)
                contact = live and efc_type_in[w, row] >= ConstraintType.CONTACT_FRICTIONLESS
                negative, mask = wp.uint64(0), wp.uint64(0)
                offset0, offset1 = wp.vec3(), wp.vec3()
                frame, component = wp.mat33(), int(0)
                if wp.static(not elliptic):
                    normal_axis, tangent_axis = wp.vec3(), wp.vec3()
                    scale, angular = float(0.0), bool(False)
                if contact:
                    cid = efc_id_in[w, row]
                    negative, mask, offset0, offset1 = _contact_support(
                        body_rootid,
                        geom_bodyid,
                        subtree_com_in,
                        body_dofmask,
                        w,
                        contact_geom_in[cid],
                        contact_pos_in[cid],
                    )
                    nnz = _bit_count(mask)
                    if wp.static(split_free_joint):
                        # A contact within the tree cancels the whole free base.
                        firstbit = wp.uint64(1) << wp.uint64(wp.static(nv - 1))
                        if (firstbit & mask) != wp.uint64(0):
                            sign = wp.where((negative & firstbit) != wp.uint64(0), -1.0, 1.0)
                            nnz -= 6
                    frame = contact_frame_in[cid]
                    edge = row - contact_efc_address_in[cid, 0]
                    if wp.static(elliptic):
                        component = edge
                    else:
                        normal_axis = constraint_bwd.frame_axis(frame, 0)
                        if contact_dim_in[cid] > 1:
                            component = edge // 2 + 1
                            angular = component >= 3
                            tangent_axis = constraint_bwd.frame_axis(frame, component % 3)
                            scale = contact_friction_in[cid][component - 1] * (1.0 - 2.0 * float(edge % 2))
                elif live and efc_type_in[w, row] >= 0:
                    nnz = efc_J_rownnz_in[w, row]
                    base = efc_J_rowadr_in[w, row]
            else:
                nnz = wp.where(live, efc_J_rownnz_in[w, row], 0)
                base = efc_J_rowadr_in[w, row]
            max_nnz = wp.tile_max(wp.tile(nnz))[0]
            dot, weight = float(0.0), float(0.0)
            if wp.static(assemble_jacobian):
                last = int(-1)
            if wp.static(elliptic):
                cone_adr = int(-1)
                coef = vec6()
                if live:
                    value = Jaref_out[w, row]
                    if efc_type_in[w, row] == ConstraintType.CONTACT_ELLIPTIC:
                        first, normal, D0, mu, uj, tt, u, dim, friction = row_terms(
                            opt_impratio_invsqrt,
                            contact_friction_in,
                            contact_dim_in,
                            contact_efc_address_in,
                            efc_id_in,
                            efc_D_in,
                            w,
                            row,
                            Jaref_out,
                        )
                        Drow = efc_D_in[w, row]
                        result = solver._eval_constraint(
                            False, False, True, value, Drow, 0.0, row, first, normal, D0, mu, uj, tt
                        )
                        state = int(result[1])
                        efc_force_out[w, row] = result[0]
                        efc_state_out[w, row] = state
                        if state == ConstraintState.CONE:
                            # The same virtual rows as the forward dense Hessian, applied
                            # to the contact's shared sparse column indices.
                            coef, weight = solver._cone_virtual_row(row - first, dim, mu, D0, normal, u, tt, friction)
                            cone_adr = first if wp.static(assemble_jacobian) else efc_J_rowadr_in[w, first]
                        elif state == ConstraintState.QUADRATIC:
                            weight = Drow
                    else:
                        weight = _row(
                            efc_D_in,
                            efc_frictionloss_in,
                            w,
                            row,
                            ne,
                            nf,
                            value,
                            efc_force_out,
                            efc_state_out,
                            Jaref_out,
                        )
            # Read several sparse entries before the first dependent gather or
            # cooperative write. All lanes then scatter in the original row order.
            for first_col in range(0, max_nnz, 4):
                cols = wp.vec4i()
                values = wp.vec4()
                for j in range(4):
                    k = first_col + j
                    if k < nnz:
                        if wp.static(assemble_jacobian):
                            if contact:
                                col, motion, mask = _contact_column(
                                    wp.static(nv), cdof_in, w, negative, mask, offset0, offset1
                                )
                                cols[j] = col
                                if wp.static(elliptic):
                                    if cone_adr >= 0:
                                        value = float(0.0)
                                        for axis in range(wp.static(max_condim)):
                                            if coef[axis] != 0.0:
                                                value += coef[axis] * _project_axis(frame, motion, axis)
                                    else:
                                        value = _project_axis(frame, motion, component)
                                else:
                                    value = _project_edge(motion, normal_axis, tangent_axis, angular, scale)
                            else:
                                cols[j] = efc_J_colind_in[w, 0, base + k]
                                value = efc_J_in[w, 0, base + k]
                            last = wp.max(last, cols[j])
                        else:
                            cols[j] = efc_J_colind_in[w, 0, base + k]
                            value = efc_J_in[w, 0, base + k]
                        if wp.static(elliptic and not assemble_jacobian):
                            if cone_adr >= 0:
                                value = 0.0
                                for axis in range(wp.static(max_condim)):
                                    if coef[axis] != 0.0:
                                        value += coef[axis] * efc_J_in[w, 0, cone_adr + axis * nnz + k]
                        values[j] = value
                for j in range(4):
                    col = cols[j]
                    if wp.static(not elliptic):
                        dot += values[j] * acc[col]
                    wp.tile_scatter_masked(J, lane, col, values[j], first_col + j < nnz)
            if wp.static(split_free_joint):
                # The six free-base columns come last in descending order. The three
                # translations are unit axes, so their projection is a frame component.
                root = vec6()
                if sign != 0.0:
                    last = wp.max(last, 5)
                    offset = wp.where(sign < 0.0, offset0, offset1)
                    for i in range(3):
                        motion = constraint_bwd.axis_at_point(cdof_in[w, i + 3], offset) * sign
                        root[i + 3] = _project_edge(motion, normal_axis, tangent_axis, angular, scale)
                        root[i] = sign * (normal_axis[i] + wp.where(angular, 0.0, scale) * tangent_axis[i])
                for i in range(6):
                    col = 5 - i
                    dot += root[col] * acc[col]
                    wp.tile_scatter_masked(J, lane, col, root[col], sign != 0.0)
            if wp.static(not elliptic):
                if live:
                    weight = _row(
                        efc_D_in,
                        efc_frictionloss_in,
                        w,
                        row,
                        ne,
                        nf,
                        dot - efc_aref_in[w, row],
                        efc_force_out,
                        efc_state_out,
                        Jaref_out,
                    )
            # Pad a partial chunk with zero curvature. A fixed contraction length
            # allows the compiler to unroll the forward upper-triangle update.
            wp.tile_scatter_masked(D, lane, weight, lane < wp.static(chunk))
            if wp.static(assemble_jacobian):
                # A contact often moves just one branch. Skip the trailing all-zero
                # columns while preserving the forward helper's 4-by-2 block layout.
                high = wp.tile_max(wp.tile(wp.where(weight != 0.0, last, -1)))[0]
                blocks = (high + 4) // 4
                solver.jtdaj_upper_add(
                    4 * blocks, D, J, wp.static(chunk), blocks * (blocks + 1), lane, wp.static(lanes), h
                )
            else:
                solver.jtdaj_upper_add(
                    wp.static(width), D, J, wp.static(chunk), wp.static(nblock), lane, wp.static(lanes), h
                )

        rhs = wp.tile_load(hessian_rhs[w], shape=wp.static(width), storage="shared")
        if nefc == 0 and adj_efc_Ma:
            # H = M. Only a direct seed on qacc needs a solve in this case.
            if wp.tile_max(wp.tile_map(_has_seed, rhs))[0] == 0:
                wp.tile_store(lam_out[w], wp.tile_load(adj_efc_Ma[w], shape=wp.static(width)))
                return
        if wp.static(bordered):
            pivots = wp.tile_view(J, shape=(6, 32), offset=(0, 0))
            columns = wp.tile_view(J, shape=(wp.static(nv - 32), 32), offset=(6, 0))
            solve(h, rhs, lane, pivots, columns)
        else:
            wp.tile_cholesky_inplace(h, fill_mode="upper")
            wp.tile_cholesky_solve_inplace(h, rhs, fill_mode="upper")
        if nefc == 0 and adj_efc_Ma:
            free = wp.tile_load(adj_efc_Ma[w], shape=wp.static(width))
            wp.tile_store(lam_out[w], rhs + free)
        else:
            wp.tile_store(lam_out[w], rhs)

    return kernel


def _tiled_solve(
    m: Model,
    d: Data,
    hessian_rhs: wp.array,
    bc: BackwardContext,
    adj_efc_Ma: wp.array | None = None,
    assemble_jacobian: bool = False,
):
    lanes = 1 if d.qacc.device.is_cpu else _BLOCK_SIZE
    wp.launch_tiled(
        _solve_sparse(
            m.nv,
            m.nC,
            d.njmax,
            lanes,
            int(m.nmaxcondim) if m.opt.cone == ConeType.ELLIPTIC else 0,
            assemble_jacobian,
            assemble_jacobian and m.opt.cone == ConeType.PYRAMIDAL and bc.model_info.free_then_scalar,
        ),
        dim=d.nworld,
        inputs=[
            m.opt.impratio_invsqrt,
            m.body_rootid,
            m.geom_bodyid,
            m.M_colind,
            m.M_hinit_i,
            d.ne,
            d.nf,
            d.nefc,
            d.qacc,
            d.subtree_com,
            d.cdof,
            d.M,
            d.contact.pos,
            d.contact.frame,
            d.contact.friction,
            d.contact.dim,
            d.contact.geom,
            d.contact.efc_address,
            d.efc.type,
            d.efc.id,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.D,
            d.efc.aref,
            d.efc.frictionloss,
            bc.model_info.body_dofmask if assemble_jacobian else None,
            hessian_rhs,
            adj_efc_Ma,
        ],
        outputs=[d.efc.force, d.efc.state, bc.solver_ctx.Jaref, bc.lam],
        block_dim=lanes,
    )


@wp.kernel(enable_backward=False)
def _load_rhs(nv: int, hessian_rhs: wp.array2d[float], grad_out: wp.array2d[float]):
    worldid, i = wp.tid()
    grad_out[worldid, i] = -hessian_rhs[worldid, i] if i < nv else 0.0


@wp.kernel(enable_backward=False)
def _add_unconstrained(
    # Data in:
    nefc_in: wp.array[int],
    # In:
    adj_efc_Ma: wp.array2d[float],
    # Out:
    lam_out: wp.array2d[float],
):
    w, i = wp.tid()
    if not nefc_in or nefc_in[w] == 0:
        lam_out[w, i] += adj_efc_Ma[w, i]


@event_scope
def solve_backward(
    m: Model,
    d_bwd: Data,
    hessian_rhs: wp.array,
    bc: BackwardContext,
    *,
    adj_efc_Ma: wp.array | None = None,
    assemble_jacobian: bool = False,
):
    """Solve for the implicit multiplier at the recorded acceleration.

    At y = J @ qacc - aref, rebuild H = M + J.T @ G @ J using the forward
    penalty curvature G. Every input VJP uses the same multiplier bc.lam.
    The tiled solver writes it directly. The general solver writes it through
    solver_ctx.search, which aliases bc.lam.

    For worlds without rows, H = M. When integration used a velocity solve,
    hessian_rhs omits M.T @ adj_efc_Ma in these worlds. Add adj_efc_Ma directly
    to lambda to avoid a round trip through M.
    """
    solver_ctx = bc.solver_ctx
    if isinstance(solver_ctx, InverseContext):
        _tiled_solve(m, d_bwd, hessian_rhs, bc, adj_efc_Ma, assemble_jacobian)
        return
    if solver_ctx is None:
        if not m.nv:
            return
        # An in-place step can overwrite any previously computed factors.
        smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, bc.lam, hessian_rhs, store_factor=False)
    else:
        # Recompute constraint forces and states in private scratch. The forward
        # helper solves H * search = -grad and handles internal permutations.
        _prepare_rows(m, d_bwd, bc)
        wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv_pad), inputs=[m.nv, hessian_rhs], outputs=[solver_ctx.grad])
        solver.solve_hessian(m, d_bwd, solver_ctx)
    if adj_efc_Ma is not None:
        wp.launch(
            _add_unconstrained,
            dim=d_bwd.qvel.shape,
            inputs=[d_bwd.nefc if d_bwd.njmax else None, adj_efc_Ma],
            outputs=[bc.lam],
        )
