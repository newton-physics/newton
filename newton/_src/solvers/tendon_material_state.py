# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pack active guide routes for direct material projection.

This workspace contains temporary trials and validated active-face caches, not
physical material history. Callers provide stretch from the current trajectory
and publish accepted rest lengths to State. A failed projection publishes neither
stretch nor slip; the caller decides whether the pose is provisional or accepted.
"""

import numpy as np
import warp as wp

from ..sim import Model
from ..sim.tendon import TendonGuideType
from .tendon_kernels import (
    _MIN_POSITIVE_COMPLIANCE,
    TendonElasticity,
    _compliance_at_rest,
    _initialize_tendon_material,
    _material_damping,
    _material_sweep_guide_converged,
    _rigidity,
    _segment_floor,
    _sweep_tendon_material,
    tendon_damping_bounds,
    tendon_damping_tension,
)
from .tendon_material import TendonMaterialStatus
from .tendon_material_rigidity import RigidityLaw, project_rigidity_component

_PUBLISHED_TENSION_RTOL = wp.constant(8.0 * float(np.finfo(np.float32).eps))


@wp.struct
class _TendonMaterialWorkspace:
    kan_ok: wp.array[int]
    kan_flow: wp.array[wp.float64]
    rigidity_damping: wp.array[wp.vec4]
    previous_rest: wp.array[float]
    trial: wp.array[float]
    initial: wp.array[float]
    cap: wp.array[float]
    upper: wp.array[float]
    output: wp.array[float]
    transfer: wp.array[wp.float64]
    status: wp.array[int]
    faces: wp.array[int]
    valid: wp.array[int]
    count: wp.array[int]
    ids: wp.array[int]
    edge_ids: wp.array[int]
    next_guide: wp.array[int]
    incoming: wp.array[int]
    failed_component: wp.array[int]
    oversized: wp.array[bool]
    long_t: wp.array[wp.float64]
    long_m: wp.array[wp.float64]
    long_fit_error: wp.array[wp.float64]
    long_sum: wp.array[wp.float64]
    long_error: wp.array[wp.float64]
    long_faces: wp.array[int]
    long_end: wp.array[int]


def _create_tendon_material_workspace(model: Model) -> _TendonMaterialWorkspace:
    """Allocate packed scratch proportional to the number of authored spans."""
    if model.requires_grad:
        raise ValueError("The direct tendon material solve does not support differentiable simulation")
    starts = model.tendon_start.numpy() if model.tendon_count else np.array([0])
    kinds = model.tendon_guide_type.numpy() if model.tendon_count else np.empty(0, dtype=int)
    return _allocate_tendon_material_workspace(starts, kinds, model.device)


def _allocate_tendon_material_workspace(starts, kinds, device, *, extended=False) -> _TendonMaterialWorkspace:
    tendon_count = len(starts) - 1
    segment_count = len(kinds) - tendon_count
    oversized = np.zeros(tendon_count, dtype=bool)
    if segment_count:
        for tendon in range(tendon_count):
            count = 0
            for kind in kinds[starts[tendon] + 1 : starts[tendon + 1]]:
                count += 1
                if count > 32:
                    oversized[tendon] = True
                    break
                if kind == int(TendonGuideType.ANCHOR):
                    count = 0
    workspace = _TendonMaterialWorkspace()
    workspace.rigidity_damping = wp.empty(segment_count, dtype=wp.vec4, device=device)
    workspace.oversized = wp.array(oversized, dtype=bool, device=device)
    capacity = segment_count if extended and oversized.any() else 0
    for name in ("long_t", "long_m", "long_fit_error", "long_sum", "long_error", "long_faces", "long_end"):
        dtype = int if name in ("long_faces", "long_end") else wp.float64
        setattr(workspace, name, wp.empty(capacity, dtype=dtype, device=device))
    for name in (
        "previous_rest",
        "trial",
        "initial",
        "cap",
        "upper",
        "output",
    ):
        setattr(workspace, name, wp.zeros(segment_count, dtype=float, device=device))
    workspace.transfer = wp.zeros(segment_count, dtype=wp.float64, device=device)
    for name in ("status", "faces", "valid", "count", "next_guide", "incoming"):
        setattr(workspace, name, wp.zeros(segment_count, dtype=int, device=device))
    for name in ("ids", "edge_ids"):
        setattr(workspace, name, wp.full(segment_count, -1, dtype=int, device=device))
    workspace.failed_component = wp.full(tendon_count, -1, dtype=int, device=device)
    return workspace


@wp.func
def _reject_material(workspace: _TendonMaterialWorkspace, tendon: int, row: int, code: int) -> bool:
    workspace.status[row] = code
    workspace.failed_component[tendon] = row
    return False


@wp.func
def _project_component(
    workspace: _TendonMaterialWorkspace, tendon: int, row: int, count: int, law: RigidityLaw
) -> bool:
    if workspace.count[row] != count:
        workspace.valid[row] = 0
    workspace.count[row] = count
    project_rigidity_component(workspace, law, row, count)
    if workspace.status[row] < 0:
        workspace.failed_component[tendon] = row
        return False
    return True


@wp.func
def _project_tendon_material(
    workspace: _TendonMaterialWorkspace,
    tendon: int,
    guide_start: int,
    guide_end: int,
    segment_start: int,
    segment_end: int,
    guide_type: wp.array[int],
    guide_active: wp.array[bool],
    guide_active_step: wp.array[bool],
    cone_segment_l: wp.array[int],
    cone_segment_r: wp.array[int],
    cap_ratio: wp.array[float],
    segment_active: wp.array[int],
    rolling_delta_l: wp.array[float],
    rolling_delta_r: wp.array[float],
    apply_rolling: int,
    apply_pinhole: int,
    stretch: wp.array[float],
    material_transfer: wp.array[float],
    law: RigidityLaw,
    inextensible: bool = False,
) -> bool:
    """Project a complete tendon, preserving outputs if any component is rejected.

    Stretch and rolling increments are measured from the same step snapshot.
    Returned transfer is net sliding relative to the full no-slip rolling trial.
    The caller must inspect the result on the accepted pose, not just trial poses.
    """
    workspace.failed_component[tendon] = -1
    sweep_only = inextensible or (workspace.oversized[tendon] and workspace.long_t.shape[0] == 0)
    for seg in range(segment_start, segment_end):
        workspace.next_guide[seg] = -1
        workspace.incoming[seg] = -1
        workspace.trial[seg] = stretch[seg]

    for guide in range(guide_start + 1, guide_end - 1):
        kind = guide_type[guide]
        rolling = kind == int(TendonGuideType.ROLLER) and guide_active[guide]
        pinhole = kind == int(TendonGuideType.PINHOLE)
        if not ((apply_rolling != 0 and rolling) or (apply_pinhole != 0 and pinhole)):
            continue
        left = cone_segment_l[guide]
        right = cone_segment_r[guide]
        if left < 0 or right < 0:
            adjacent_right = segment_start + guide - guide_start
            # A degenerate pinhole direction must not silently disconnect two
            # active spans. Missing rows next to bypassed spans remain skippable.
            if segment_active[adjacent_right - 1] != 0 and segment_active[adjacent_right] != 0:
                return _reject_material(workspace, tendon, segment_start, int(TendonMaterialStatus.INVALID_ROUTE))
            continue
        if left < segment_start or right >= segment_end or left >= right:
            return _reject_material(workspace, tendon, segment_start, int(TendonMaterialStatus.INVALID_ROUTE))
        if (
            segment_active[left] == 0
            or segment_active[right] == 0
            or workspace.next_guide[left] >= 0
            or workspace.incoming[right] >= 0
        ):
            return _reject_material(workspace, tendon, segment_start, int(TendonMaterialStatus.INVALID_ROUTE))
        for skipped in range(left + 1, right):
            if segment_active[skipped] != 0:
                return _reject_material(workspace, tendon, segment_start, int(TendonMaterialStatus.INVALID_ROUTE))
        workspace.next_guide[left] = guide
        workspace.incoming[right] = guide
        if not wp.isfinite(cap_ratio[guide]) or cap_ratio[guide] < 1.0:
            return _reject_material(workspace, tendon, segment_start, int(TendonMaterialStatus.BAD_INPUT))
        if rolling and guide_active_step[guide]:
            # A newly engaged guide already reserved its arc during the material split.
            # Preserve the validated float32 order for common arc exchange and
            # differential transport. Do not clip this trial before projection.
            common = 0.5 * (rolling_delta_r[left] + rolling_delta_l[right])
            differential = 0.5 * (rolling_delta_r[left] - rolling_delta_l[right])
            workspace.trial[left] = workspace.trial[left] - common
            workspace.trial[right] = workspace.trial[right] - common
            workspace.trial[left] = workspace.trial[left] - differential
            workspace.trial[right] = workspace.trial[right] + differential

    if sweep_only:
        return _reject_material(workspace, tendon, segment_start, int(TendonMaterialStatus.SWEEPS_REQUIRED))

    row = int(-1)
    count = int(0)
    previous = int(-1)
    for seg in range(segment_start, segment_end):
        if segment_active[seg] == 0:
            continue
        guide = int(-1)
        if previous >= 0:
            guide = workspace.next_guide[previous]
        if guide < 0:
            if count > 0 and not _project_component(workspace, tendon, row, count, law):
                return False
            row = seg
            count = 0
        if count >= 32 and (workspace.long_t.shape[0] == 0 or law.ea <= 0.0):
            return _reject_material(workspace, tendon, row, int(TendonMaterialStatus.COMPONENT_TOO_LARGE))
        index = row + count
        if workspace.ids[index] != seg:
            workspace.valid[row] = 0
        workspace.ids[index] = seg
        if count > 0:
            edge = index - 1
            if workspace.edge_ids[edge] != guide:
                workspace.valid[row] = 0
            workspace.edge_ids[edge] = guide
            workspace.cap[edge] = cap_ratio[guide]
        count += 1
        previous = seg
    if count > 0 and not _project_component(workspace, tendon, row, count, law):
        return False

    # A later failing component must not publish an earlier successful component.
    for guide in range(guide_start, guide_end):
        material_transfer[guide] = 0.0
    row = int(-1)
    count = int(0)
    previous = int(-1)
    transfer = wp.float64(0.0)
    for seg in range(segment_start, segment_end):
        if segment_active[seg] == 0:
            continue
        new_component = previous < 0
        if previous >= 0:
            new_component = workspace.next_guide[previous] < 0
        if new_component:
            row = seg
            count = 0
            transfer = wp.float64(0.0)
        incoming_transfer = transfer
        transfer = workspace.transfer[row + count]
        # Apply only conservative sliding to the physical rolling trial. Do not
        # recover stretch by subtracting damping from a rounded effective extension.
        # Component outputs are no longer needed. Keep the exact input for a sweep retry.
        workspace.output[seg] = stretch[seg]
        stretch[seg] = float(wp.float64(workspace.trial[seg]) + incoming_transfer - transfer)
        guide = workspace.next_guide[seg]
        if guide >= 0:
            material_transfer[guide] = float(transfer)
        count += 1
        previous = seg
    return True


@wp.func
def _accept_material_candidate(
    workspace: _TendonMaterialWorkspace,
    tendon_id: int,
    guide_start: int,
    guide_end: int,
    law: RigidityLaw,
    seg_active: wp.array[int],
    seg_stretch: wp.array[float],
    prepared_stretch: wp.array[float],
    seg_damping_tension: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_active_damping: wp.array[float],
    tendon_guide_cap_ratio: wp.array[float],
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    guide_material_transfer: wp.array[float],
    dt: float,
    settle_tol: float,
    settle_atol: float,
    viscosity: float,
) -> bool:
    """Check the published float32 result and restore the sweep starting point on rejection."""
    segment_start = guide_start - tendon_id
    segment_end = guide_end - tendon_id - 1
    valid = bool(True)
    # Both tensions are reconstructed from rounded float32 stretches after the float64 solve.
    publish_rtol = wp.max(settle_tol, _PUBLISHED_TENSION_RTOL)
    for seg in range(segment_start, segment_end):
        if seg_active[seg] == 0:
            continue
        if not wp.isfinite(seg_stretch[seg]) or seg_stretch[seg] > law.length[seg] - 1.0e-6:
            valid = _reject_material(workspace, tendon_id, seg, int(TendonMaterialStatus.BOUND_INCOMPATIBLE))
            break
        guide = workspace.next_guide[seg]
        if guide >= 0 and not _material_sweep_guide_converged(
            guide,
            seg_stretch,
            law.length,
            seg_damping_tension,
            extension_start,
            other_rates,
            seg_active_damping,
            1.0 / dt,
            tendon_guide_cap_ratio,
            tendon_guide_cone_seg_l,
            tendon_guide_cone_seg_r,
            guide_material_transfer[guide],
            1.0e-6,
            publish_rtol,
            settle_atol,
            law.ea,
            law.floor,
            viscosity,
            law.body_segment,
        ):
            valid = _reject_material(workspace, tendon_id, seg, int(TendonMaterialStatus.SWEEPS_REQUIRED))
            break
    if not valid:
        # Discard the candidate; sweeps apply rolling themselves.
        for seg in range(segment_start, segment_end):
            if seg_active[seg] != 0:
                seg_stretch[seg] = prepared_stretch[seg]
        for guide in range(guide_start, guide_end):
            guide_material_transfer[guide] = 0.0
    return valid


@wp.func
def _record_material_failure(failure: wp.array[wp.vec2i], tendon: int, segment: int, code: int):
    failure[tendon] = wp.vec2i(code, segment)
    wp.printf(
        "Error: direct tendon material solve rejected accepted pose "
        "(tendon=%d, component=%d, status=%d). "
        "Discard this trajectory and call solver.check_tendon_material(state).\n",
        tendon,
        segment,
        code,
    )


@wp.func
def _project_prepared_material(
    tendon_id: int,
    guide_start: int,
    guide_end: int,
    segment_start: int,
    segment_end: int,
    material_added: float,
    law: RigidityLaw,
    viscosity: float,
    damped: bool,
    tendon_guide_type: wp.array[int],
    seg_rest_length: wp.array[float],
    seg_stretch: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_damping_tension: wp.array[float],
    seg_active: wp.array[int],
    seg_active_damping: wp.array[float],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    seg_length: wp.array[float],
    seg_rolling_delta_l: wp.array[float],
    seg_rolling_delta_r: wp.array[float],
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    tendon_guide_cap_ratio: wp.array[float],
    tendon_cone_sweep_count: wp.array[int],
    dt: float,
    apply_rolling_transfer: int,
    apply_pinhole_slip: int,
    guide_material_transfer: wp.array[float],
    workspace: _TendonMaterialWorkspace,
    max_sweeps: int,
    settle_tol: float,
    settle_atol: float,
    elasticity: TendonElasticity,
    compliance_floor: float,
):
    material_c = elasticity.compliance[tendon_id]
    # An activation split must not create material before the return map sees it.
    if material_added > 0.0:
        valid = _reject_material(workspace, tendon_id, segment_start, int(TendonMaterialStatus.BOUND_INCOMPATIBLE))
    elif not wp.isfinite(material_c) or material_c < 0.0:
        valid = _reject_material(workspace, tendon_id, segment_start, int(TendonMaterialStatus.BAD_INPUT))
    else:
        if law.ea > 0.0:
            for seg in range(segment_start, segment_end):
                b = seg_active_damping[seg]
                bounds = tendon_damping_bounds(seg_damping_tension[seg], b, other_rates[seg])
                slope = float(0.0)
                if bounds[0] != bounds[1]:
                    slope = viscosity / dt
                law.damping[seg] = wp.vec4(extension_start[seg], slope, bounds[0], bounds[1])
        valid = _project_tendon_material(
            workspace,
            tendon_id,
            guide_start,
            guide_end,
            segment_start,
            segment_end,
            tendon_guide_type,
            tendon_guide_active,
            tendon_guide_active_step,
            tendon_guide_cone_seg_l,
            tendon_guide_cone_seg_r,
            tendon_guide_cap_ratio,
            seg_active,
            seg_rolling_delta_l,
            seg_rolling_delta_r,
            apply_rolling_transfer,
            apply_pinhole_slip,
            seg_stretch,
            guide_material_transfer,
            law,
            material_c == 0.0,
        )
        if valid:
            valid = _accept_material_candidate(
                workspace,
                tendon_id,
                guide_start,
                guide_end,
                law,
                seg_active,
                seg_stretch,
                workspace.output,
                seg_damping_tension,
                extension_start,
                other_rates,
                seg_active_damping,
                tendon_guide_cap_ratio,
                tendon_guide_cone_seg_l,
                tendon_guide_cone_seg_r,
                guide_material_transfer,
                dt,
                settle_tol,
                settle_atol,
                viscosity,
            )
    if not valid and material_added == 0.0:
        row = workspace.failed_component[tendon_id]
        code = workspace.status[row]
        if (
            code == int(TendonMaterialStatus.NUMERICAL_FAILURE)
            or code == int(TendonMaterialStatus.SWEEPS_REQUIRED)
            or code == int(TendonMaterialStatus.BOUND_INCOMPATIBLE)
            or code == int(TendonMaterialStatus.SLACK_INFEASIBLE)
        ):
            # Verify the entire trial before sweeps: rejection in an early component
            # may have prevented direct from visiting a later one.
            finite = bool(True)
            feasible = bool(True)
            spare = wp.float64(0.0)
            roundoff = wp.float64(0.0)
            component = segment_start
            for seg in range(segment_start, segment_end):
                if seg_active[seg] != 0:
                    finite = finite and wp.isfinite(workspace.trial[seg]) and wp.isfinite(seg_length[seg])
                    finite = finite and wp.isfinite(seg_damping_tension[seg])
                    # A different anchor component cannot lend this one material.
                    spare += wp.float64(seg_length[seg]) - wp.float64(workspace.trial[seg]) - wp.float64(1.0e-6)
                    roundoff += wp.float64(
                        1.0e-6 * wp.max(wp.max(seg_length[seg], wp.abs(workspace.trial[seg])), 1.0e-6)
                    )
                    if workspace.next_guide[seg] < 0:
                        if spare < -roundoff:
                            feasible = False
                            row = component
                            workspace.failed_component[tendon_id] = row
                            break
                        component = seg + 1
                        spare = wp.float64(0.0)
                        roundoff = wp.float64(0.0)
            if finite and feasible:
                added = _sweep_tendon_material(
                    tendon_id,
                    guide_start,
                    guide_end - guide_start,
                    segment_start,
                    seg_rest_length,
                    seg_stretch,
                    extension_start,
                    other_rates,
                    seg_damping_tension,
                    seg_active,
                    seg_active_damping,
                    dt,
                    tendon_guide_type,
                    tendon_guide_active,
                    tendon_guide_active_step,
                    seg_length,
                    seg_rolling_delta_l,
                    seg_rolling_delta_r,
                    tendon_guide_cone_seg_l,
                    tendon_guide_cone_seg_r,
                    tendon_guide_cap_ratio,
                    tendon_cone_sweep_count,
                    apply_rolling_transfer,
                    apply_pinhole_slip,
                    1,
                    max_sweeps,
                    settle_tol,
                    settle_atol,
                    1,
                    0.0,
                    guide_material_transfer,
                    law.ea,
                    compliance_floor,
                    viscosity,
                    law.body_segment,
                )
                for seg in range(segment_start, segment_end):
                    if seg_active[seg] != 0:
                        finite = finite and wp.isfinite(seg_stretch[seg]) and wp.isfinite(seg_rest_length[seg])
                        c = _compliance_at_rest(
                            seg_rest_length[seg],
                            law.ea,
                            _segment_floor(law.body_segment, seg, compliance_floor),
                        )
                        tension = seg_stretch[seg] / wp.max(c, _MIN_POSITIVE_COMPLIANCE)
                        finite = finite and wp.isfinite(tension + seg_damping_tension[seg])
                for guide in range(guide_start + 1, guide_end - 1):
                    finite = finite and wp.isfinite(guide_material_transfer[guide])
                if added == 0.0 and finite:
                    return True
                if added > 0.0:
                    workspace.status[row] = int(TendonMaterialStatus.BOUND_INCOMPATIBLE)
                else:
                    workspace.status[row] = int(TendonMaterialStatus.BAD_INPUT)
            elif not finite:
                workspace.status[row] = int(TendonMaterialStatus.BAD_INPUT)
            else:
                workspace.status[row] = int(TendonMaterialStatus.BOUND_INCOMPATIBLE)
    if not valid:
        for guide in range(guide_start + 1, guide_end - 1):
            guide_material_transfer[guide] = 0.0
        for seg in range(segment_start, segment_end):
            seg_rest_length[seg] = workspace.previous_rest[seg]
            seg_stretch[seg] = seg_length[seg] - seg_rest_length[seg]
        return False
    _publish_material(
        segment_start,
        segment_end,
        seg_active,
        seg_length,
        seg_stretch,
        seg_rest_length,
        seg_damping_tension,
        extension_start,
        seg_active_damping,
        other_rates,
        dt,
        viscosity,
        damped,
    )
    return True


@wp.func
def _publish_material(
    first: int,
    end: int,
    active: wp.array[int],
    length: wp.array[float],
    stretch: wp.array[float],
    rest: wp.array[float],
    force: wp.array[float],
    initial: wp.array[float],
    damping: wp.array[float],
    others: wp.array[wp.vec2],
    dt: float,
    viscosity: float,
    damped: bool,
):
    for seg in range(first, end):
        if active[seg] != 0:
            rest[seg] = wp.max(length[seg] - stretch[seg], 1.0e-6)
            if damped:
                force[seg] = tendon_damping_tension(
                    wp.min(stretch[seg], length[seg] - 1.0e-6),
                    initial[seg],
                    tendon_damping_bounds(force[seg], damping[seg], others[seg]),
                    damping[seg] / dt,
                    rest[seg],
                    viscosity / dt,
                )


@wp.kernel(enable_backward=False)
def solve_tendon_material_direct(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_q_prev: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    tendon_start: wp.array[int],
    tendon_guide_body: wp.array[int],
    tendon_guide_type: wp.array[int],
    tendon_guide_radius: wp.array[float],
    tendon_guide_wrap_angle: wp.array[wp.float64],
    tendon_guide_offset: wp.array[wp.vec3],
    tendon_guide_axis: wp.array[wp.vec3],
    seg_rest_length: wp.array[float],
    seg_rest_length_step: wp.array[float],
    seg_route_rest_length: wp.array[float],
    seg_stretch: wp.array[float],
    extension_start: wp.array[float],
    other_rates: wp.array[wp.vec2],
    seg_damping_tension: wp.array[float],
    seg_active: wp.array[int],
    seg_active_guide_l: wp.array[int],
    seg_active_guide_r: wp.array[int],
    seg_active_damping: wp.array[float],
    tendon_guide_active: wp.array[bool],
    tendon_guide_active_step: wp.array[bool],
    seg_attachment_l: wp.array[wp.vec3],
    seg_attachment_r: wp.array[wp.vec3],
    seg_length: wp.array[float],
    seg_attachment_l_local: wp.array[wp.vec3],
    seg_attachment_r_local: wp.array[wp.vec3],
    seg_rolling_delta_l: wp.array[float],
    seg_rolling_delta_r: wp.array[float],
    tendon_guide_cone_seg_l: wp.array[int],
    tendon_guide_cone_seg_r: wp.array[int],
    tendon_guide_cap_ratio: wp.array[float],
    tendon_cone_sweep_count: wp.array[int],
    damping_from_pose_delta: int,
    dt: float,
    apply_rolling_transfer: int,
    apply_pinhole_slip: int,
    guide_material_transfer: wp.array[float],
    workspace: _TendonMaterialWorkspace,
    failure: wp.array[wp.vec2i],
    accepted_pose: int,
    max_sweeps: int,
    settle_tol: float,
    settle_atol: float,
    elasticity: TendonElasticity,
    compliance_floor: float,
    tendon_ids: wp.array[int],
    phase: int,
):
    """Project material and latch failure only on accepted poses."""
    tendon_id = tendon_ids[wp.tid()] if tendon_ids else wp.tid()
    guide_start = tendon_start[tendon_id]
    guide_end = tendon_start[tendon_id + 1]
    segment_start = guide_start - tendon_id
    segment_end = guide_end - tendon_id - 1
    damped = bool(False)
    law = RigidityLaw()
    law.ea = _rigidity(elasticity, tendon_id)
    viscosity = _material_damping(elasticity, segment_start)
    law.floor = wp.max(compliance_floor, _MIN_POSITIVE_COMPLIANCE) if law.ea > 0.0 else compliance_floor
    law.length = seg_length
    law.damping = workspace.rigidity_damping
    for seg in range(segment_start, segment_end):
        if phase != 2:
            workspace.previous_rest[seg] = seg_rest_length[seg]
        if seg_active[seg] != 0 and seg_active_damping[seg] != 0.0:
            damped = True
    if phase == 2 and workspace.kan_ok[tendon_id] == 1:
        for seg in range(segment_start, segment_end):
            before = workspace.kan_flow[seg - 1] if seg > segment_start else wp.float64(0.0)
            after = workspace.kan_flow[seg]
            workspace.output[seg] = seg_stretch[seg]
            seg_stretch[seg] = float(wp.float64(seg_stretch[seg]) + before - after)
            guide = seg + tendon_id + 1
            workspace.next_guide[seg] = guide if seg + 1 < segment_end else -1
            if seg + 1 < segment_end:
                guide_material_transfer[guide] = float(after)
        if _accept_material_candidate(
            workspace,
            tendon_id,
            guide_start,
            guide_end,
            law,
            seg_active,
            seg_stretch,
            workspace.output,
            seg_damping_tension,
            extension_start,
            other_rates,
            seg_active_damping,
            tendon_guide_cap_ratio,
            tendon_guide_cone_seg_l,
            tendon_guide_cone_seg_r,
            guide_material_transfer,
            dt,
            settle_tol,
            settle_atol,
            viscosity,
        ):
            workspace.status[segment_start] = int(TendonMaterialStatus.COLD)
            workspace.failed_component[tendon_id] = -1
            _publish_material(
                segment_start,
                segment_end,
                seg_active,
                seg_length,
                seg_stretch,
                seg_rest_length,
                seg_damping_tension,
                extension_start,
                seg_active_damping,
                other_rates,
                dt,
                viscosity,
                damped,
            )
            return
        workspace.kan_ok[tendon_id] = -3
    material_added = _initialize_tendon_material(
        tendon_id,
        body_q,
        body_qd,
        body_q_prev,
        body_com,
        tendon_start,
        tendon_guide_body,
        tendon_guide_type,
        tendon_guide_radius,
        tendon_guide_wrap_angle,
        tendon_guide_offset,
        tendon_guide_axis,
        seg_rest_length,
        seg_rest_length_step,
        seg_route_rest_length,
        seg_stretch,
        other_rates,
        seg_damping_tension,
        seg_active,
        seg_active_guide_l,
        seg_active_guide_r,
        seg_active_damping,
        tendon_guide_active,
        tendon_guide_active_step,
        seg_attachment_l,
        seg_attachment_r,
        seg_length,
        seg_attachment_l_local,
        seg_attachment_r_local,
        tendon_cone_sweep_count,
        damping_from_pose_delta,
        dt,
        apply_rolling_transfer,
        apply_pinhole_slip,
        1,
        guide_material_transfer,
    )
    if phase == 1:
        return
    solved = _project_prepared_material(
        tendon_id,
        guide_start,
        guide_end,
        segment_start,
        segment_end,
        material_added,
        law,
        viscosity,
        damped,
        tendon_guide_type,
        seg_rest_length,
        seg_stretch,
        extension_start,
        other_rates,
        seg_damping_tension,
        seg_active,
        seg_active_damping,
        tendon_guide_active,
        tendon_guide_active_step,
        seg_length,
        seg_rolling_delta_l,
        seg_rolling_delta_r,
        tendon_guide_cone_seg_l,
        tendon_guide_cone_seg_r,
        tendon_guide_cap_ratio,
        tendon_cone_sweep_count,
        dt,
        apply_rolling_transfer,
        apply_pinhole_slip,
        guide_material_transfer,
        workspace,
        max_sweeps,
        settle_tol,
        settle_atol,
        elasticity,
        compliance_floor,
    )
    if not solved and accepted_pose != 0 and failure[tendon_id][0] == 0:
        row = workspace.failed_component[tendon_id]
        _record_material_failure(failure, tendon_id, row, workspace.status[row])
