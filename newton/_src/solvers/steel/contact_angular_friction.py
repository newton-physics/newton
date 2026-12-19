# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Experimental rolling and spin friction rows for free-body contacts.

A contact gets a row when either of its shapes' :attr:`~newton.Model.shape_material_friction_mode` enables its
component: torsional friction adds a spin row about the contact normal bounded by
:attr:`~newton.Model.shape_material_mu_torsional` [m], rolling friction a rolling pair about the contact tangents
bounded by :attr:`~newton.Model.shape_material_mu_rolling` [m]. Each coefficient is the larger of the
two shapes' values, times the solver's ``contact_friction_scale``. The rows follow the contact's sliding pair,
``[normal, t1, t2, roll1, roll2, spin]``, and are bounded by their coefficient times the pooled normal load
of the contact's patch: the rolling pair on a disk, the spin row on a box. Only contacts on the free-body
route (free bodies against free bodies or static and kinematic geometry) receive them.
"""

import numpy as np
import warp as wp

from ...sim import ShapeFrictionMode
from ...sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT
from .kernels import (
    MF_META_ROW_TYPE_BITS,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    accumulate_free_rigid_angular_wrenches_from_impulses,
    add_free_rigid_angular_torques_to_contact_f,
    build_mf_angular_friction_rows,
    clamp_free_rigid_angular_coefficients,
)


def configure_free_rigid_angular_friction(solver, model) -> None:
    """Decide from the shapes' friction modes whether free-body contacts get angular rows.

    Needs the free-body classification. Raises :class:`ValueError` for an invalid mode or coefficient the rows read;
    an option the rows do not support leaves them off.
    """
    solver._free_rigid_angular_rows = False
    solver._free_rigid_route_body = None
    modes = model.shape_material_friction_mode
    if modes is None or not model.shape_count or not solver._has_free_rigid_bodies:
        return
    values = modes.numpy()
    _check_mode_values(values)
    route_body = _free_rigid_route_body_mask(solver, model)
    shape_body = model.shape_body.numpy()
    route_shape = (shape_body < 0) | (route_body[np.maximum(shape_body, 0)] != 0)
    if not np.any(route_shape & ((values & (FRICTION_TORSIONAL_BIT | FRICTION_ROLLING_BIT)) != 0)):
        return
    if not free_rigid_angular_rows_supported(solver):
        return
    _check_coefficients(model, values, solver._contact_friction_scale)
    solver._free_rigid_angular_rows = True
    solver._free_rigid_route_body = wp.array(route_body, dtype=wp.int32, device=model.device)


def free_rigid_angular_rows_supported(solver) -> bool:
    """Return whether the solver's device and options support the free-body angular rows."""
    return (
        solver.model.device.is_cuda
        and solver._solve_mode == "serial"
        and solver._articulated_contact_response == "immediate"
        and solver._row_schedule == "interleaved"
        and solver._friction_mode == "fixed_normal"
        and not solver._contact_compliance
    )


def refresh_free_rigid_angular_friction(solver) -> None:
    """Write each shape's scaled torsional and rolling coefficients [m] to the rows' device buffers; capturable."""
    if not solver._free_rigid_angular_rows:
        return
    model = solver.model
    wp.launch(
        clamp_free_rigid_angular_coefficients,
        dim=model.shape_count,
        inputs=[
            model.shape_material_mu_torsional,
            model.shape_material_mu_rolling,
            solver._contact_friction_scale,
        ],
        outputs=[solver._free_rigid_mu_torsional, solver._free_rigid_mu_rolling],
        device=model.device,
    )


def validate_free_rigid_angular_friction(solver) -> None:
    """Read the friction modes and the coefficients they enable on the host and raise :class:`ValueError` if invalid."""
    if solver._free_rigid_angular_rows:
        values = solver.model.shape_material_friction_mode.numpy()
        _check_mode_values(values)
        _check_coefficients(solver.model, values, solver._contact_friction_scale)


def launch_free_rigid_angular_friction_rows(solver, state_aug, contacts, threads: int) -> None:
    """Write the rolling and spin rows that follow each free-body contact's sliding pair."""
    wp.launch(
        build_mf_angular_friction_rows,
        dim=threads,
        inputs=[
            contacts.rigid_contact_count,
            threads,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            solver._contact_art_a,
            solver._contact_art_b,
            solver._articulation_response_dof_count,
            solver.model.shape_body,
            state_aug._body_v_s,
            solver._prescribed_articulation,
            int(solver._has_prescribed_response),
            solver.model.shape_material_friction_mode,
            solver._free_rigid_mu_torsional,
            solver._free_rigid_mu_rolling,
        ],
        outputs=[
            solver._mf_body_a,
            solver._mf_body_b,
            solver._mf_J_a,
            solver._mf_J_b,
            solver._mf_row_type,
            solver._mf_row_parent,
            solver._mf_row_mu,
            solver._mf_phi,
            solver._mf_target_velocity,
            solver._mf_row_rebound_velocity,
        ],
        device=solver.model.device,
    )


def accumulate_free_rigid_angular_wrenches(solver, contacts, rigid_contact_max: int, inv_dt: float, wrench) -> None:
    """Add the solved rolling and spin torques of free-body contacts to the ``BODY_PARENT_F`` contact wrenches."""
    wp.launch(
        accumulate_free_rigid_angular_wrenches_from_impulses,
        dim=rigid_contact_max,
        inputs=[
            contacts.rigid_contact_count,
            rigid_contact_max,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver.model.shape_body,
            solver._mf_constraint_count,
            solver._mf_row_type,
            solver._mf_impulses,
            inv_dt,
        ],
        outputs=[wrench],
        device=solver.model.device,
    )


def report_free_rigid_angular_contact_torques(solver, contacts, inv_dt: float, contact_f) -> None:
    """Write the solved rolling and spin torques of free-body contacts into the torque part of ``CONTACT_F``."""
    wp.launch(
        add_free_rigid_angular_torques_to_contact_f,
        dim=contact_f.shape[0],
        inputs=[
            contacts.rigid_contact_count,
            contacts.rigid_contact_max,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            contacts.rigid_contact_normal,
            solver._mf_constraint_count,
            solver._mf_row_type,
            solver._mf_impulses,
            inv_dt,
        ],
        outputs=[contact_f],
        device=solver.model.device,
    )


def free_rigid_angular_friction_gs_sources() -> tuple[str, str, str]:
    """Return the fused GS sweep's angular-row skip, bound and projection sources.

    The rolling pair is solved as one disk block at its first row, as the sliding pair is; the spin row is a box.
    Both take their bound from the coefficient times the pooled normal load at each visit.
    """
    rolling = int(PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
    spin = int(PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
    angular = f"(mf_rt == {rolling} || mf_rt == {spin})"
    skip = f"""
            if ({angular} && global_iter < friction_start_iteration) {{
                s_lam_mf[i] = 0.0f;
                __syncwarp();
                continue;
            }}
            // The rolling pair is solved at its first row, three after the normal.
            if (mf_rt == {rolling} && i != mf_par + 3) continue;"""
    radius = f"""
            float angular_radius = 0.0f;
            if ({angular}) {{
                float lambda_n = s_lam_mf[mf_par];
                for (int patch_row = (mf_meta.data[off_meta + mf_par * 4 + 3] >> {MF_META_ROW_TYPE_BITS});
                     patch_row >= 0 && patch_row != mf_par;
                     patch_row = (mf_meta.data[off_meta + patch_row * 4 + 3] >> {MF_META_ROW_TYPE_BITS}))
                    lambda_n += s_lam_mf[patch_row];
                angular_radius = fmaxf(mf_row_mu.data[off_mf + i] * lambda_n, 0.0f);
                // A zero bound with no carried impulse cannot change the velocity.
                if (angular_radius == 0.0f && s_lam_mf[i] == 0.0f && (mf_rt != {rolling} || s_lam_mf[i + 1] == 0.0f))
                    continue;
            }}"""
    update = f""" else if (mf_rt == {spin}) {{
                new_impulse = fminf(fmaxf(new_impulse, -angular_radius), angular_radius);
            }} else if (mf_rt == {rolling}) {{
                int sib = i + 1;
                int sib_mf6 = mf6_base + sib * 6;
                float2 pair = make_float2(0.0f, 0.0f);
                if (angular_radius > 0.0f) {{
                    float sibling_residual = 0.0f;
                    float cross = 0.0f;
                    if (lane < 6 && dof_a >= 0) {{
                        sibling_residual = mf_J_a.data[sib_mf6 + lane] * s_v[dof_a + lane];
                        cross = cur_Ja * mf_MiJt_a.data[sib_mf6 + lane];
                    }}
                    if (lane >= 6 && lane < 12 && dof_b >= 0) {{
                        sibling_residual = mf_J_b.data[sib_mf6 + lane - 6] * s_v[dof_b + lane - 6];
                        cross = cur_Jb * mf_MiJt_b.data[sib_mf6 + lane - 6];
                    }}
                    sibling_residual = warp_sum(sibling_residual) + __int_as_float(mf_meta.data[off_meta + sib * 4 + 2]);
                    cross = warp_sum(cross);
                    float inv_sib = __int_as_float(mf_meta.data[off_meta + sib * 4 + 1]);
                    pair = friction_pair_candidate(mf_diag > 0.0f ? 1.0f / mf_diag : 0.0f, cross,
                        inv_sib > 0.0f ? 1.0f / inv_sib : 0.0f, residual, sibling_residual, old_impulse,
                        s_lam_mf[sib], angular_radius, omega);
                }}
                float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
                float scale = mag > angular_radius ? angular_radius / mag : 1.0f;
                new_impulse = pair.x * scale;
                float sib_delta = pair.y * scale - s_lam_mf[sib];
                __syncwarp();
                s_lam_mf[sib] = pair.y * scale;
                if (sib_delta != 0.0f) {{
                    iteration_changed = 1;
                    if (lane < 6 && dof_a >= 0) s_v[dof_a + lane] += mf_MiJt_a.data[sib_mf6 + lane] * sib_delta;
                    if (lane >= 6 && lane < 12 && dof_b >= 0)
                        s_v[dof_b + lane - 6] += mf_MiJt_b.data[sib_mf6 + lane - 6] * sib_delta;
                }}
            }}"""
    return skip, radius, update


def _free_rigid_route_body_mask(solver, model) -> np.ndarray:
    """Return a per-body flag of the bodies whose contacts can take the free-body route, as the allocator decides.

    A contact takes that route when each side is a free rigid body or has no response DOFs.
    """
    route = np.zeros(max(model.body_count, 1), dtype=np.int32)
    if model.body_count:
        body_art = solver._body_to_articulation.numpy()[: model.body_count]
        response = solver._articulation_response_dof_count.numpy()
        free = solver._is_free_rigid.numpy()
        safe = np.maximum(body_art, 0)
        route[: model.body_count] = (body_art < 0) | (response[safe] == 0) | (free[safe] != 0)
    return route


def _check_mode_values(values: np.ndarray) -> None:
    """Reject a friction mode outside :class:`~newton.ShapeFrictionMode`."""
    invalid = np.setdiff1d(values, [int(mode) for mode in ShapeFrictionMode])
    if invalid.size:
        raise ValueError(f"shape_material_friction_mode must be a ShapeFrictionMode value, got {int(invalid[0])}")


def _check_coefficients(model, modes: np.ndarray, scale: float) -> None:
    """Reject a coefficient a friction mode can enable that is negative, non-finite, or out of float32 range scaled.

    A contact gets a component when either shape enables it, so then every shape's coefficient counts.
    """
    for name, array, bit in (
        ("shape_material_mu_torsional", model.shape_material_mu_torsional, FRICTION_TORSIONAL_BIT),
        ("shape_material_mu_rolling", model.shape_material_mu_rolling, FRICTION_ROLLING_BIT),
    ):
        if not np.any(modes & bit):
            continue
        values = array.numpy()
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(f"{name} must be finite and non-negative when a shape's friction mode enables it")
        with np.errstate(over="ignore"):
            scaled = values.astype(np.float32) * np.float32(scale)
        if not np.all(np.isfinite(scaled)):
            raise ValueError(f"{name} * contact_friction_scale must be finite in float32 when a mode enables it")
