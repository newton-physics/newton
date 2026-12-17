# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared data and kernels for Kamino dual forward-dynamics solvers."""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING, Any

import warp as wp

from ..core.size import SizeKamino

wp.set_module_options({"deterministic": wp.DeterministicMode.NOT_GUARANTEED})

if TYPE_CHECKING:
    from ..core.model import ModelKamino


def has_kinematic_loops(model: ModelKamino) -> bool:
    """
    Returns whether the joints with kinematic constraints form a closed loop in any world of the model.

    Without loops, each kinematic joint constrains a distinct body relative to the rest of its tree,
    so the kinematic constraints are never redundant. Immovable bodies count as the world body.
    """
    if model.size.sum_of_num_joints == 0:
        return False

    # Union-find over the bodies, with one node per world for the world body and the immovable bodies
    num_bodies = model.size.sum_of_num_bodies
    root = list(range(num_bodies + model.size.num_worlds))
    for bid, (wid, immovable) in enumerate(
        zip(model.bodies.wid.numpy(), model.bodies.is_immovable.numpy(), strict=True)
    ):
        if immovable:
            root[bid] = num_bodies + int(wid)

    def find(node: int) -> int:
        while root[node] != node:
            root[node] = root[root[node]]
            node = root[node]
        return node

    # Detect a loop when a joint connects two bodies that are already connected
    joints = model.joints
    for wid, bid_B, bid_F, num_cts in zip(
        joints.wid.numpy(), joints.bid_B.numpy(), joints.bid_F.numpy(), joints.num_kinematic_cts.numpy(), strict=True
    ):
        if num_cts == 0:
            continue
        base = find(int(bid_B) if bid_B >= 0 else num_bodies + int(wid))
        follower = find(int(bid_F) if bid_F >= 0 else num_bodies + int(wid))
        if base == follower:
            return True
        root[follower] = base
    return False


def check_uniform_redundancy_config(configs: list[Any], solver_name: str) -> None:
    """Raises if the worlds differ in their redundant kinematics settings, which apply to all worlds."""
    options = ("detect_redundant_kinematics", "redundant_kinematics_pivot_threshold", "redundant_kinematics_update")
    first = configs[0]
    if any(getattr(c, name) != getattr(first, name) for c in configs[1:] for name in options):
        raise ValueError(f"All worlds must use the same {solver_name} redundant kinematics configuration.")


class WarmStartMode(IntEnum):
    """Warm-start source used by a Kamino dual solver."""

    NONE = -1
    """Start without cached solution data."""

    INTERNAL = 0
    """Initialize from the solver's internally cached solution."""

    CONTAINERS = 1
    """Initialize from external joint, limit, and contact containers."""

    @classmethod
    def from_string(cls, value: str) -> WarmStartMode:
        """Convert a string to a warm-start mode."""
        try:
            return cls[value.upper()]
        except KeyError as error:
            raise ValueError(
                f"Invalid WarmStartMode: {value}. Valid options are: {[mode.name for mode in cls]}"
            ) from error

    @staticmethod
    def parse_usd_attribute(value: str, context: dict[str, Any] | None = None) -> str:
        """Parse a warm-start option imported from USD."""
        del context
        if not isinstance(value, str):
            raise TypeError("Parser expects input of type 'str'.")
        value = value.lower().strip()
        if value not in {"none", "internal", "containers"}:
            raise ValueError(f"Warmstart parameter '{value}' is not a valid option.")
        return value


class DualSolution:
    """Constraint impulses and constraint-law velocity arrays for a dual solver."""

    def __init__(self, size: SizeKamino | None = None):
        self.lambdas: wp.array[wp.float32] | None = None
        """Constraint impulses, shape ``(sum_of_max_total_cts,)``."""
        self.v_plus: wp.array[wp.float32] | None = None
        """Constraint-law velocities, including biases and physical compliance times impulse.

        These differ from measured relative body velocities. Shape ``(sum_of_max_total_cts,)``.
        """
        if size is not None:
            self.finalize(size)

    def finalize(self, size: SizeKamino) -> None:
        """Allocate solution arrays for a model size."""
        self.lambdas = wp.zeros(size.sum_of_max_total_cts, dtype=wp.float32)
        self.v_plus = wp.zeros(size.sum_of_max_total_cts, dtype=wp.float32)

    def zero(self) -> None:
        """Reset all solution arrays to zero."""
        self.lambdas.zero_()
        self.v_plus.zero_()


@wp.func
def tolerance_scaled_residual(residual: wp.float32, tolerance: wp.float32) -> wp.float32:
    """Return ``residual / tolerance``, or zero or infinity for a zero tolerance.

    A zero tolerance passes only for a zero residual, so the result is at most
    one exactly when ``residual <= tolerance``. Non-finite residuals return
    infinity, because a later maximum would drop NaN.
    """
    if not wp.isfinite(residual):
        return wp.inf
    if tolerance > 0.0:
        return residual / tolerance
    if residual > 0.0:
        return wp.inf
    return 0.0


@wp.kernel
def warmstart_joint_constraints(
    model_time_dt: wp.array[wp.float32],
    joint_wid: wp.array[wp.int32],
    joint_num_dynamic_cts: wp.array[wp.int32],
    joint_num_kinematic_cts: wp.array[wp.int32],
    joint_num_friction_cts: wp.array[wp.int32],
    joint_num_effort_cts: wp.array[wp.int32],
    joint_dofs_offset: wp.array[wp.int32],
    joint_dynamic_cts_offset: wp.array[wp.int32],
    joint_kinematic_cts_offset: wp.array[wp.int32],
    joint_friction_cts_offset: wp.array[wp.int32],
    joint_effort_cts_offset: wp.array[wp.int32],
    joint_friction_cts_axis: wp.array[wp.int32],
    joint_effort_cts_axis: wp.array[wp.int32],
    joint_dynamic_cts_offset_total_cts: wp.array[wp.int32],
    joint_kinematic_cts_offset_total_cts: wp.array[wp.int32],
    joint_friction_cts_offset_total_cts: wp.array[wp.int32],
    joint_effort_cts_offset_total_cts: wp.array[wp.int32],
    joint_lambda_dyn_j: wp.array[wp.float32],
    joint_lambda_kin_j: wp.array[wp.float32],
    joint_lambda_f_j: wp.array[wp.float32],
    joint_lambda_tau_j: wp.array[wp.float32],
    joint_dq_j: wp.array[wp.float32],
    joint_inv_m_a: wp.array[wp.float32],
    joint_dq_b_a: wp.array[wp.float32],
    problem_P: wp.array[wp.float32],
    x_0: wp.array[wp.float32],
    y_0: wp.array[wp.float32],
    z_0: wp.array[wp.float32],
):
    """Initialize bilateral and bounded-multiplier constraint iterates from cached reactions."""
    jid = wp.tid()
    wid_j = joint_wid[jid]
    num_dynamic_cts_j = joint_num_dynamic_cts[jid]
    num_kinematic_cts_j = joint_num_kinematic_cts[jid]
    num_friction_cts_j = joint_num_friction_cts[jid]
    num_effort_cts_j = joint_num_effort_cts[jid]
    dt = model_time_dt[wid_j]
    joint_dyn_cts_start = joint_dynamic_cts_offset[jid]
    joint_kin_cts_start = joint_kinematic_cts_offset[jid]
    joint_friction_cts_start = joint_friction_cts_offset[jid]
    joint_effort_cts_start = joint_effort_cts_offset[jid]
    joint_dofs_start = joint_dofs_offset[jid]
    dyn_cts_row_start_j = joint_dynamic_cts_offset_total_cts[jid]
    kin_cts_row_start_j = joint_kinematic_cts_offset_total_cts[jid]
    friction_cts_row_start_j = joint_friction_cts_offset_total_cts[jid]
    effort_cts_row_start_j = joint_effort_cts_offset_total_cts[jid]

    # Convert cached forces to preconditioned impulses.
    # Dynamic and kinematic rows do not cache a post-event velocity.
    for j in range(num_dynamic_cts_j):
        P_j = problem_P[dyn_cts_row_start_j + j]
        lambda_j = (dt / P_j) * joint_lambda_dyn_j[joint_dyn_cts_start + j]
        x_0[dyn_cts_row_start_j + j] = lambda_j
        y_0[dyn_cts_row_start_j + j] = lambda_j
        z_0[dyn_cts_row_start_j + j] = 0.0
    for j in range(num_kinematic_cts_j):
        P_j = problem_P[kin_cts_row_start_j + j]
        lambda_j = (dt / P_j) * joint_lambda_kin_j[joint_kin_cts_start + j]
        x_0[kin_cts_row_start_j + j] = lambda_j
        y_0[kin_cts_row_start_j + j] = lambda_j
        z_0[kin_cts_row_start_j + j] = 0.0
    # Bounded rows initialize from the DoF velocity along their constraint axis.
    for j in range(num_friction_cts_j):
        P_j = problem_P[friction_cts_row_start_j + j]
        lambda_j = (dt / P_j) * joint_lambda_f_j[joint_friction_cts_start + j]
        axis = joint_friction_cts_axis[joint_friction_cts_start + j]
        x_0[friction_cts_row_start_j + j] = lambda_j
        y_0[friction_cts_row_start_j + j] = lambda_j
        z_0[friction_cts_row_start_j + j] = P_j * joint_dq_j[joint_dofs_start + axis]
    for j in range(num_effort_cts_j):
        P_j = problem_P[effort_cts_row_start_j + j]
        effort_index = joint_effort_cts_start + j
        lambda_impulse = dt * joint_lambda_tau_j[effort_index]
        lambda_j = lambda_impulse / P_j
        axis = joint_effort_cts_axis[effort_index]
        velocity = (
            joint_dq_j[joint_dofs_start + axis]
            + joint_inv_m_a[effort_index] * lambda_impulse
            - joint_dq_b_a[effort_index]
        )
        x_0[effort_cts_row_start_j + j] = lambda_j
        y_0[effort_cts_row_start_j + j] = lambda_j
        z_0[effort_cts_row_start_j + j] = P_j * velocity


@wp.kernel
def warmstart_limit_constraints(
    model_time_dt: wp.array[wp.float32],
    model_info_total_cts_offset: wp.array[wp.int32],
    data_info_limit_cts_group_offset: wp.array[wp.int32],
    limit_model_num_active: wp.array[wp.int32],
    limit_wid: wp.array[wp.int32],
    limit_lid: wp.array[wp.int32],
    limit_reaction: wp.array[wp.float32],
    limit_velocity: wp.array[wp.float32],
    problem_P: wp.array[wp.float32],
    x_0: wp.array[wp.float32],
    y_0: wp.array[wp.float32],
    z_0: wp.array[wp.float32],
):
    """Initialize limit constraint iterates from cached limit data."""
    lid = wp.tid()
    if lid >= limit_model_num_active[0]:
        return

    wid = limit_wid[lid]
    vio_l = model_info_total_cts_offset[wid] + data_info_limit_cts_group_offset[wid] + limit_lid[lid]
    P_l = problem_P[vio_l]
    # Reactions are cached as forces and velocities in physical units.
    lambda_l = limit_reaction[lid] * model_time_dt[wid] / P_l
    v_plus_l = limit_velocity[lid] * P_l
    x_0[vio_l] = lambda_l
    y_0[vio_l] = lambda_l
    z_0[vio_l] = v_plus_l


@wp.kernel
def warmstart_contact_constraints(
    model_time_dt: wp.array[wp.float32],
    model_info_total_cts_offset: wp.array[wp.int32],
    data_info_contact_cts_group_offset: wp.array[wp.int32],
    contact_model_num_contacts: wp.array[wp.int32],
    contact_wid: wp.array[wp.int32],
    contact_cid: wp.array[wp.int32],
    contact_material: wp.array[wp.vec2f],
    contact_reaction: wp.array[wp.vec3f],
    contact_velocity: wp.array[wp.vec3f],
    problem_P: wp.array[wp.float32],
    x_0: wp.array[wp.float32],
    y_0: wp.array[wp.float32],
    z_0: wp.array[wp.float32],
):
    """Initialize contact constraint iterates from cached contact data."""
    cid = wp.tid()
    if cid >= contact_model_num_contacts[0]:
        return

    wid = contact_wid[cid]
    vio_k = model_info_total_cts_offset[wid] + data_info_contact_cts_group_offset[wid] + 3 * contact_cid[cid]
    P_k = problem_P[vio_k]
    lambda_k = contact_reaction[cid] * model_time_dt[wid] / P_k
    v_plus_k = contact_velocity[cid] * P_k
    mu_k = contact_material[cid][0]
    # Apply the De Saxce correction to recover the solver's dual variable.
    v_plus_k.z += mu_k * wp.sqrt(v_plus_k.x * v_plus_k.x + v_plus_k.y * v_plus_k.y)

    for k in range(3):
        x_0[vio_k + k] = lambda_k[k]
        y_0[vio_k + k] = lambda_k[k]
        z_0[vio_k + k] = v_plus_k[k]


@wp.kernel
def apply_dual_preconditioner_to_solution(
    problem_dim: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_P: wp.array[wp.float32],
    solution_lambdas: wp.array[wp.float32],
    solution_v_plus: wp.array[wp.float32],
):
    """Convert cached physical solution values to preconditioned solver units."""
    wid, tid = wp.tid()
    if tid >= problem_dim[wid]:
        return
    v_i = problem_vio[wid] + tid
    P_i = problem_P[v_i]
    # Constraint impulses and velocities scale inversely under dual preconditioning.
    solution_lambdas[v_i] /= P_i
    solution_v_plus[v_i] *= P_i
