# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Provides a data container and relevant operations to
represent and construct a dual forward dynamics problem.

The dual forward dynamics problem arises from the formulation of
the equations of motion in terms of constraint reactions.

`lambdas = argmin_{x} 1/2 * x^T D x + lambda^T (v_f + Gamma(v_plus(x)))`


This module thus provides building-blocks to realize Delassus operators across multiple
worlds contained in a :class:`ModelKamino`. The :class:`DelassusOperator` class provides a
high-level interface to encapsulate both the data representation as well as the
relevant operations. It provides methods to allocate the necessary data arrays, build
the Delassus matrix given the current state of the model and the active constraints,
add diagonal regularization, and solve linear systems of the form `D @ x = v` given
arrays holding the right-hand-side (rhs) vectors v. Moreover, it supports the use of
different linear solvers as a back-end for performing the aforementioned linear system
solve. Construction of the Delassus operator is realized using a set of Warp kernels
that parallelize the computation using various strategies.

Typical usage example:
    # Create a model builder and add bodies, joints, geoms, etc.
    builder = ModelBuilder()
    ...

    # Create a model from the builder and construct additional
    # containers to hold joint-limits, contacts, Jacobians
    model = ModelKamino.from_newton(builder.finalize())
    data = model.data()
    limits = LimitsKamino(model)
    contacts = ContactsKamino(capacity=[64] * model.size.num_worlds)
    jacobians = DenseSystemJacobians(model, limits, contacts)

    # Define a linear solver type to use as a back-end for the
    # Delassus operator computations such as factorization and
    # solving the linear system when a rhs vector is provided
    linear_solver = LLTBlockedSolver
    ...

    # Build the Jacobians for the model and active limits and contacts
    jacobians.build(model, data, limits, contacts)
    ...

    # Create a dual forward dynamics problem and build it using the current model
    # data and active unilateral constraints (i.e. for limits and contacts).
    dual = DualProblem(model, limits, contacts, jacobians, linear_solver)
    dual.build(model, data, jacobians)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import warp as wp

from .....core.types import override
from .....geometry.heightfield_recovery import heightfield_recovery_speed
from ...config import ConfigBase, ConstrainedDynamicsConfig, ConstraintStabilizationConfig
from ..core.data import DataKamino
from ..core.math import FLOAT32_EPS, compute_gyroscopic_torque
from ..core.model import ModelKamino
from ..core.size import SizeKamino
from ..core.types import vec6f
from ..dynamics.delassus import BlockSparseMatrixFreeDelassusOperator, DelassusOperator
from ..dynamics.joint_decoupling import DynamicJointDecoupling
from ..geometry.contacts import ContactsKamino
from ..kinematics.jacobians import DenseSystemJacobians, SparseSystemJacobians
from ..kinematics.limits import LimitsKamino
from ..linalg import LinearSolverType

###
# Module interface
###

__all__ = [
    "DualProblem",
    "DualProblemData",
]


###
# Module configs
###

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


###
# Types
###


@wp.struct
class DualProblemConfigStruct:
    """
    A Warp struct to hold on-device configuration parameters of a dual problem.
    """

    alpha: wp.float32
    """Baumgarte stabilization parameter for bilateral joint constraints."""
    beta: wp.float32
    """Baumgarte stabilization parameter for unilateral joint limit constraints."""
    gamma: wp.float32
    """Baumgarte stabilization parameter for unilateral contact constraints."""
    delta: wp.float32
    """Contact penetration margin used for unilateral contact constraints"""
    preconditioning: wp.bool
    """Flag to enable preconditioning of the dual problem."""
    joint_recovery_time: wp.float32
    joint_recovery_speed: wp.float32
    limit_recovery_time: wp.float32
    limit_recovery_speed: wp.float32
    contact_recovery_time: wp.float32
    contact_recovery_speed: wp.float32
    contact_compliance: wp.bool
    limit_compliance: wp.bool
    position_update_fraction: wp.float32
    """Fraction of the timestep remaining after evaluating compliant constraint positions."""


@dataclass
class DualProblemData:
    """
    A container to hold the the dual forward dynamics problem data over multiple worlds.
    """

    num_worlds: int = 0
    """The number of worlds represented in the dual problem."""

    compliance: wp.array[wp.float32] | None = None
    """Physical impulse-space compliance in unscaled row coordinates; absent for hard constraints."""

    v_b_friction: wp.array[wp.float32] | None = None
    """Contact bias excluded from SCC friction loads; zero for physical spring forces.

    Aliases ``v_b`` unless contact compliance is enabled. Only contact-normal
    entries are used, in the same unscaled row coordinates as ``v_b``.
    """

    max_of_maxdims: int = 0
    """The largest maximum number of dual problem dimensions (i.e. constraints) across all worlds."""

    ###
    # Problem configurations
    ###

    config: wp.array[DualProblemConfigStruct] | None = None
    """
    Problem configuration parameters for each world.
    Shape of `(num_worlds,)`.
    """

    ###
    # Constraints info
    ###

    njc: wp.array[wp.int32] | None = None
    """
    The number of active bilateral joint constraints in each world.
    Shape of `(num_worlds,)`.
    """

    nbc: wp.array[wp.int32] | None = None
    """
    The number of active bounded-multiplier constraints in each world.
    Shape of `(num_worlds,)`.
    """

    nl: wp.array[wp.int32] | None = None
    """
    The number of active limit constraints in each world.
    Shape of `(num_worlds,)`.
    """

    nc: wp.array[wp.int32] | None = None
    """
    The number of active contact constraints in each world.
    Shape of `(num_worlds,)`.
    """

    bcio: wp.array[wp.int32] | None = None
    """
    The bounded-multiplier index offset of each world.
    Used to index into `bound_lower` and `bound_upper`.
    Shape of `(num_worlds,)`.
    """

    lio: wp.array[wp.int32] | None = None
    """
    The limit index offset of each world.
    Shape of `(num_worlds,)`.
    """

    cio: wp.array[wp.int32] | None = None
    """
    The contact index offset of each world.
    Shape of `(num_worlds,)`.
    """

    iio: wp.array[wp.int32] | None = None
    """
    The inequality index offset of each world.
    Used to index flat arrays spanning bounded-multiplier, limit, and contact entities.
    Shape of `(num_worlds,)`.
    """

    bcgo: wp.array[wp.int32] | None = None
    """
    The bounded-multiplier constraint group offset of each world.
    Shape of `(num_worlds,)`.
    """

    lcgo: wp.array[wp.int32] | None = None
    """
    The limit constraint group offset of each world.
    Shape of `(num_worlds,)`.
    """

    ccgo: wp.array[wp.int32] | None = None
    """
    The contact constraint group offset of each world.
    Shape of `(num_worlds,)`.
    """

    ###
    # Delassus operator
    ###

    maxdim: wp.array[wp.int32] | None = None
    """
    The maximum number of dual problem dimensions of each world.
    Shape of `(num_worlds,)`.
    """

    dim: wp.array[wp.int32] | None = None
    """
    The active number of dual problem dimensions of each world.
    Shape of `(num_worlds,)`.
    """

    vio: wp.array[wp.int32] | None = None
    """
    The vector index offset of each constraint dimension vector block.
    This is applicable to `v_b`, `v_i` and `v_f`.
    Shape of `(num_worlds,)`.
    """

    D: wp.array2d[wp.float32] | None = None
    """
    Delassus matrix blocks stored in one row per world.
    Includes physical compliance when enabled, before numerical regularization.
    """

    P: wp.array[wp.float32] | None = None
    """
    The flat array of Delassus diagonal preconditioner blocks.
    Shape of `(sum_of_max_total_cts,)`.
    """

    ###
    # Problem vectors
    ###

    h: wp.array[wp.spatial_vectorf] | None = None
    """
    Stack of non-linear generalized forces vectors of each world.

    Computed as:
    `h = dt * (w_e + w_gc + w_a)`

    where:
    - `dt` is the simulation time step
    - `w_e` is the stack of per-body purely external wrenches
    - `w_gc` is the stack of per-body gravitational + Coriolis wrenches
    - `w_a` is the stack of per-body jointactuation wrenches

    Construction of this term is optional, as it's contributions are already
    incorporated in the computation of the generalized free-velocity `u_f`.
    It is can be optionally built for analysis or debugging purposes.

    Shape of `(sum_of_num_body_dofs,)`.
    """

    u_f: wp.array[wp.spatial_vectorf] | None = None
    """
    Stack of unconstrained generalized velocity vectors.

    Computed as:
    `u_f = u_minus + dt * M^{-1} @ h`

    where:
    - `u_minus` is the stack of per-body generalized velocities at the beginning of the time step
    - `M^{-1}` is the block-diagonal inverse generalized mass matrix
    - `h` is the stack of non-linear generalized forces vectors

    Shape of `(sum_of_num_body_dofs,)`.
    """

    v_b: wp.array[wp.float32] | None = None
    """
    Stack of free-velocity constraint bias vectors (in constraint-space).

    In the legacy stabilization mode, computed as:
    `v_b = [ v_b_dynamics;
             alpha * inv_dt * r_joints;
             beta * inv_dt * r_limits;
             gamma * inv_dt * r_contacts ]`

    where:
    - `v_b_dynamics` is the joint dynamics velocity bias.
    - `dt` and `inv_dt` is the simulation time step and it inverse
    - `r_joints` is the stack of joint constraint residuals
    - `r_limits` is the stack of limit constraint residuals
    - `r_contacts` is the stack of contact constraint residuals
    - `alpha`, `beta`, `gamma` are the Baumgarte stabilization
        parameters for joints, limits and contacts, respectively

    Recovery-time overrides use `r / (dt + time)`. Compliant rows use the
    remaining pose-update interval instead of `dt`: a full step for Euler
    and a half-step for Moreau. Positional biases are capped by their group's
    recovery speed; positive speculative contact gaps retain `gap / dt`.

    Shape of `(sum_of_max_total_cts,)`.
    """

    v_i: wp.array[wp.float32] | None = None
    """
    The stack of free-velocity impact biases vector (in constraint-space).

    Computed as:
    `v_i = epsilon @ (J_cts @ u_minus)`

    where:
    - `epsilon` is the stack of per-contact restitution coefficients
    - `J_cts` is the constraint Jacobian matrix
    - `u_minus` is the stack of per-body generalized velocities at the beginning of the time step

    Shape of `(sum_of_max_total_cts,)`.
    """

    v_f: wp.array[wp.float32] | None = None
    """
    Stack of free-velocity vectors (constraint-space unconstrained velocity).

    Computed as:
    `v_f = J_cts @ u_f + v_b + v_i`

    where:
    - `J_cts` is the constraint Jacobian matrix
    - `u_f` is the stack of unconstrained generalized velocity vectors
    - `v_b` is the stack of free-velocity stabilization biases vectors
    - `v_i` is the stack of free-velocity impact biases vectors

    Shape of `(sum_of_max_total_cts,)`.
    """

    bound_lower: wp.array[wp.float32] | None = None
    """
    Lower impulse bound for each bounded-multiplier row in preconditioned coordinates.

    Shape of `(sum_of_num_bounded_joint_cts,)`.
    """

    bound_upper: wp.array[wp.float32] | None = None
    """
    Upper impulse bound for each bounded-multiplier row in preconditioned coordinates.

    Shape of `(sum_of_num_bounded_joint_cts,)`.
    """

    mu: wp.array[wp.float32] | None = None
    """
    Stack of per-contact constraint friction coefficient vectors.
    Shape of `(sum_of_max_contacts,)`.
    """


###
# Functions
###


@wp.func
def gravity_plus_coriolis_wrench(
    g: wp.vec3f,
    m_i: wp.float32,
    I_i: wp.mat33f,
    omega_i: wp.vec3f,
    dt: wp.float32,
) -> wp.spatial_vectorf:
    """
    Compute the gravitational + Coriolis wrench acting on a body.
    """
    f_gi_i, tau_gi_i = gravity_plus_coriolis_wrench_split(g, m_i, I_i, omega_i, dt)
    return wp.spatial_vectorf(*f_gi_i, *tau_gi_i)


@wp.func
def gravity_plus_coriolis_wrench_split(
    g: wp.vec3f,
    m_i: wp.float32,
    I_i: wp.mat33f,
    omega_i: wp.vec3f,
    dt: wp.float32,
) -> tuple[wp.vec3f, wp.vec3f]:
    """
    Compute the gravitational+inertial wrench on a body.
    """
    f_gi_i = m_i * g
    tau_gi_i = compute_gyroscopic_torque(dt, I_i, omega_i)
    return f_gi_i, tau_gi_i


@wp.func
def precondition_scalar(d: wp.float32) -> wp.float32:
    """Compute a scalar preconditioner from a diagonal matrix entry.

    Produces an entry of the diagonal preconditioner P used to scale the
    system as P D Pᵀ. Clamping bounds the scale factor to preserve float32
    solver precision during scaling and unscaling.

    The upper bound of 50.0 limits matrix scaling to approximately 10³,
    retaining roughly four significant digits for the solver.

    Args:
        d: Diagonal matrix entry.
    """
    inv_sqrt_d = 1.0 / wp.sqrt(wp.abs(d) + FLOAT32_EPS)
    return wp.clamp(inv_sqrt_d, wp.float32(1.0 / 50.0), wp.float32(50.0))


@wp.func
def _build_dual_preconditioner_entry(
    tid: wp.int32,
    njlc: wp.int32,
    diagonal: wp.array[wp.float32],
    diagonal_offset: wp.int32,
    diagonal_stride: wp.int32,
    vio: wp.int32,
    problem_P: wp.array[wp.float32],
):
    """Build one scalar or three-dimensional contact preconditioner entries."""
    diagonal_idx = diagonal_offset + diagonal_stride * tid
    # First handle joint, bounded, and limit constraints, then contact constraints.
    if tid < njlc:
        problem_P[vio + tid] = precondition_scalar(diagonal[diagonal_idx])
    else:
        ccid = tid - njlc
        # Only the first contact-dimension thread computes the preconditioner.
        if ccid % 3 == 0:
            # Retrieve the Delassus-matrix diagonal entries for the contact set.
            d_kk_0 = diagonal[diagonal_idx]
            d_kk_1 = diagonal[diagonal_idx + diagonal_stride]
            d_kk_2 = diagonal[diagonal_idx + 2 * diagonal_stride]
            # Compute the effective diagonal entry.
            # Possible options are mean, min, max.
            # d_kk = (d_kk_0 + d_kk_1 + d_kk_2) / 3.0
            # d_kk = wp.min(wp.vec3f(d_kk_0, d_kk_1, d_kk_2))
            d_kk = wp.max(wp.vec3f(d_kk_0, d_kk_1, d_kk_2))
            p_k = precondition_scalar(d_kk)
            problem_P[vio + tid] = p_k
            problem_P[vio + tid + 1] = p_k
            problem_P[vio + tid + 2] = p_k


###
# Kernels
###


@wp.kernel
def _zero_dual_problem(
    # Outputs:
    problem_h: wp.array[wp.spatial_vectorf],
    problem_u_f: wp.array[wp.spatial_vectorf],
    problem_v_b: wp.array[wp.float32],
    problem_v_i: wp.array[wp.float32],
    problem_v_f: wp.array[wp.float32],
    problem_mu: wp.array[wp.float32],
    problem_bound_lower: wp.array[wp.float32],
    problem_bound_upper: wp.array[wp.float32],
    problem_P: wp.array[wp.float32],
    problem_compliance: wp.array[wp.float32],
    problem_v_b_friction: wp.array[wp.float32],
):
    """Resets the dual problem vectors in one launch (one operation instead of one fill per array)."""
    i = wp.tid()
    if problem_h:
        if i < problem_h.shape[0]:
            problem_h[i] = wp.spatial_vectorf(0.0)
    if i < problem_u_f.shape[0]:
        problem_u_f[i] = wp.spatial_vectorf(0.0)
    if i < problem_v_b.shape[0]:
        problem_v_b[i] = 0.0
    if i < problem_v_i.shape[0]:
        problem_v_i[i] = 0.0
    if i < problem_v_f.shape[0]:
        problem_v_f[i] = 0.0
    if i < problem_mu.shape[0]:
        problem_mu[i] = 0.0
    if i < problem_bound_lower.shape[0]:
        problem_bound_lower[i] = 0.0
    if i < problem_bound_upper.shape[0]:
        problem_bound_upper[i] = 0.0
    if i < problem_P.shape[0]:
        problem_P[i] = 1.0
    if problem_compliance:
        if i < problem_compliance.shape[0]:
            problem_compliance[i] = 0.0
    if problem_v_b_friction:
        if i < problem_v_b_friction.shape[0]:
            problem_v_b_friction[i] = 0.0


@wp.kernel
def _build_nonlinear_generalized_force(
    # Inputs:
    model_time_dt: wp.array[wp.float32],
    model_gravity_vector: wp.array[wp.vec3f],
    model_bodies_wid: wp.array[wp.int32],
    model_bodies_m_i: wp.array[wp.float32],
    state_bodies_u_i: wp.array[wp.spatial_vectorf],
    state_bodies_I_i: wp.array[wp.mat33f],
    state_bodies_w_e_i: wp.array[wp.spatial_vectorf],
    state_bodies_w_a_i: wp.array[wp.spatial_vectorf],
    # Outputs:
    problem_h: wp.array[wp.spatial_vectorf],
):
    # Retrieve the body index as the thread index
    bid = wp.tid()

    # Retrieve the body model and data
    wid = model_bodies_wid[bid]
    m_i = model_bodies_m_i[bid]
    I_i = state_bodies_I_i[bid]
    u_i = state_bodies_u_i[bid]
    w_e_i = state_bodies_w_e_i[bid]
    w_a_i = state_bodies_w_a_i[bid]

    # Get world data
    dt = model_time_dt[wid]
    g = model_gravity_vector[wid]

    # Extract the linear and angular components of the generalized velocity
    omega_i = wp.spatial_bottom(u_i)

    # Compute the net external wrench on the body
    h_i = w_e_i + w_a_i + gravity_plus_coriolis_wrench(g, m_i, I_i, omega_i, dt)

    # Store the generalized free-velocity vector
    problem_h[bid] = dt * h_i


@wp.kernel
def _build_generalized_free_velocity(
    # Inputs:
    model_time_dt: wp.array[wp.float32],
    model_gravity_vector: wp.array[wp.vec3f],
    model_bodies_wid: wp.array[wp.int32],
    model_bodies_m_i: wp.array[wp.float32],
    model_bodies_inv_m_i: wp.array[wp.float32],
    state_bodies_u_i: wp.array[wp.spatial_vectorf],
    state_bodies_I_i: wp.array[wp.mat33f],
    state_bodies_inv_I_i: wp.array[wp.mat33f],
    state_bodies_w_e_i: wp.array[wp.spatial_vectorf],
    state_bodies_w_a_i: wp.array[wp.spatial_vectorf],
    # Outputs:
    problem_u_f: wp.array[wp.spatial_vectorf],
):
    # Retrieve the body index as the thread index
    bid = wp.tid()

    # Retrieve the body model and data
    wid = model_bodies_wid[bid]
    m_i = model_bodies_m_i[bid]
    I_i = state_bodies_I_i[bid]
    inv_m_i = model_bodies_inv_m_i[bid]
    inv_I_i = state_bodies_inv_I_i[bid]
    u_i = state_bodies_u_i[bid]
    w_e_i = state_bodies_w_e_i[bid]
    w_a_i = state_bodies_w_a_i[bid]

    # Get world data
    dt = model_time_dt[wid]
    g = model_gravity_vector[wid]

    # Extract the linear and angular components of the generalized velocity
    v_i = wp.spatial_top(u_i)
    omega_i = wp.spatial_bottom(u_i)

    # Compute the net external wrench on the body
    h_i = w_e_i + w_a_i + gravity_plus_coriolis_wrench(g, m_i, I_i, omega_i, dt)
    f_h_i = wp.spatial_top(h_i)
    tau_h_i = wp.spatial_bottom(h_i)

    # Compute the generalized free-velocity vector components
    v_f_i = v_i + dt * (inv_m_i * f_h_i)
    omega_f_i = omega_i + dt * (inv_I_i @ tau_h_i)

    # Store the generalized free-velocity vector
    problem_u_f[bid] = wp.spatial_vectorf(*v_f_i, *omega_f_i)


@wp.kernel
def _build_free_velocity_bias_joint_dynamics(
    # Inputs:
    model_joints_wid: wp.array[wp.int32],
    model_joints_dynamic_cts_offset: wp.array[wp.int32],
    model_joints_dynamic_cts_offset_total_cts: wp.array[wp.int32],
    data_joints_dq_b_j: wp.array[wp.float32],
    # Outputs:
    problem_v_b: wp.array[wp.float32],
):
    # Retrieve the joint index as the thread index
    jid = wp.tid()

    # Retrieve the joint constraints size + index offset into the dynamic-only constraints array
    bias_row_start_j = model_joints_dynamic_cts_offset[jid]
    num_dyn_cts_j = model_joints_dynamic_cts_offset[jid + 1] - bias_row_start_j

    # Skip operation if the joint has no dynamic constraints
    if num_dyn_cts_j == 0:
        return

    # Retrieve the joint constraints index offset into the full constraints array
    cts_row_start_j = model_joints_dynamic_cts_offset_total_cts[jid]

    # Compute the free-velocity bias for the joint
    for j in range(num_dyn_cts_j):
        problem_v_b[cts_row_start_j + j] = -data_joints_dq_b_j[bias_row_start_j + j]


@wp.func
def _constraint_recovery_parameters(
    stiffness: wp.float32,
    damping: wp.float32,
    recovery_time: wp.float32,
    inv_dt: wp.float32,
    legacy_fraction: wp.float32,
    position_update_fraction: wp.float32,
):
    """Return positional bias per unit violation and physical impulse compliance."""
    coefficient = legacy_fraction * inv_dt
    compliance = wp.float32(0.0)
    dt = 1.0 / inv_dt
    if recovery_time >= 0.0:
        coefficient = 1.0 / (dt + recovery_time)
    if stiffness > 0.0 and wp.isfinite(stiffness):
        time = recovery_time
        if time < 0.0:
            time = wp.max(damping, 0.0) / stiffness
        # Moreau evaluates violations at the midpoint; impulses still span the full step.
        coefficient = 1.0 / (position_update_fraction * dt + time)
        compliance = coefficient * inv_dt / stiffness
    return coefficient, compliance


@wp.kernel
def _build_free_velocity_bias_joint_kinematics(
    # Inputs:
    model_time_inv_dt: wp.array[wp.float32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_kinematic_cts_offset: wp.array[wp.int32],
    model_joints_kinematic_cts_offset_total_cts: wp.array[wp.int32],
    data_joints_r_j: wp.array[wp.float32],
    problem_config: wp.array[DualProblemConfigStruct],
    # Outputs:
    problem_v_b: wp.array[wp.float32],
):
    # Retrieve the joint index as the thread index
    jid = wp.tid()

    # Retrieve the joint constraints size + index offset into the kinematic-only constraints array
    res_row_start_j = model_joints_kinematic_cts_offset[jid]
    num_kin_cts_j = model_joints_kinematic_cts_offset[jid + 1] - res_row_start_j

    # Retrieve the joint constraints index offset into the full constraints array
    cts_row_start_j = model_joints_kinematic_cts_offset_total_cts[jid]

    # Retrieve the world index
    wid = model_joints_wid[jid]

    # Retrieve the model time step
    inv_dt = model_time_inv_dt[wid]

    # Retrieve the dual problem config
    config = problem_config[wid]

    # Compute baumgarte constraint stabilization coefficient
    c_b, _compliance = _constraint_recovery_parameters(
        0.0, 0.0, config.joint_recovery_time, inv_dt, config.alpha, config.position_update_fraction
    )
    speed = config.joint_recovery_speed

    # Compute the free-velocity bias for the joint
    for j in range(num_kin_cts_j):
        problem_v_b[cts_row_start_j + j] = wp.clamp(c_b * data_joints_r_j[res_row_start_j + j], -speed, speed)


@wp.kernel
def _build_joint_friction_bounds(
    # Inputs:
    model_time_dt: wp.array[wp.float32],
    model_joints_wid: wp.array[wp.int32],
    model_joints_dofs_offset: wp.array[wp.int32],
    model_joints_num_friction_cts: wp.array[wp.int32],
    model_joints_friction_cts_offset: wp.array[wp.int32],
    model_joints_friction_cts_axis: wp.array[wp.int32],
    model_info_joint_friction_cts_offset: wp.array[wp.int32],
    model_info_joint_bounded_cts_offset: wp.array[wp.int32],
    model_joints_f_j: wp.array[wp.float32],
    model_joints_f_load_j: wp.array[wp.float32],
    model_joints_f_load_force_max_j: wp.array[wp.float32],
    model_joints_kinematic_cts_offset: wp.array[wp.int32],
    data_joints_lambda_kin_j: wp.array[wp.float32],
    # Outputs:
    problem_bound_lower: wp.array[wp.float32],
    problem_bound_upper: wp.array[wp.float32],
):
    """Build per-row Coulomb joint friction impulse bounds.

    A DoF with load-dependent friction ``f_load_j`` adds it times the joint's radial force of the
    previous step, capped at ``f_load_force_max_j``. Only revolute DoFs set ``f_load_j``; their
    kinematic rows 1 and 2 hold the reaction forces normal to the rotation axis (joint-frame Y, Z).
    A negative ``f_j`` adds no friction: it creates no row by itself, and counts as zero on a row
    that ``f_load_j`` creates.
    """
    jid = wp.tid()
    wid = model_joints_wid[jid]
    num_rows = model_joints_num_friction_cts[jid]
    dof_start = model_joints_dofs_offset[jid]
    friction_start = model_joints_friction_cts_offset[jid]
    friction_cts_offset_world = friction_start - model_info_joint_friction_cts_offset[wid]
    row_start = model_info_joint_bounded_cts_offset[wid] + friction_cts_offset_world
    dt = model_time_dt[wid]
    for j in range(num_rows):
        axis = model_joints_friction_cts_axis[friction_start + j]
        dof = dof_start + axis
        friction = wp.max(model_joints_f_j[dof], 0.0)
        load_coefficient = model_joints_f_load_j[dof]
        if load_coefficient > 0.0:
            kin = model_joints_kinematic_cts_offset[jid]
            radial_y = data_joints_lambda_kin_j[kin + 1]
            radial_z = data_joints_lambda_kin_j[kin + 2]
            radial_force = wp.min(wp.length(wp.vec2(radial_y, radial_z)), model_joints_f_load_force_max_j[dof])
            friction += load_coefficient * radial_force
        bound = dt * friction
        problem_bound_lower[row_start + j] = -bound
        problem_bound_upper[row_start + j] = bound


@wp.kernel
def _build_joint_effort_bounds(
    # Inputs:
    model_joints_wid: wp.array[wp.int32],
    model_joints_num_effort_cts: wp.array[wp.int32],
    model_joints_effort_cts_offset: wp.array[wp.int32],
    model_info_num_friction_cts: wp.array[wp.int32],
    model_info_joint_effort_cts_offset: wp.array[wp.int32],
    model_info_joint_bounded_cts_offset: wp.array[wp.int32],
    data_joints_bound_a: wp.array[wp.float32],
    # Outputs:
    problem_bound_lower: wp.array[wp.float32],
    problem_bound_upper: wp.array[wp.float32],
):
    """Scatter precomputed effort-limit implicit-PD impulse bounds."""
    jid = wp.tid()
    wid = model_joints_wid[jid]
    effort_start = model_joints_effort_cts_offset[jid]
    effort_cts_offset_world = effort_start - model_info_joint_effort_cts_offset[wid]
    row_start = model_info_joint_bounded_cts_offset[wid] + model_info_num_friction_cts[wid] + effort_cts_offset_world
    num_rows = model_joints_num_effort_cts[jid]
    for j in range(num_rows):
        bound = data_joints_bound_a[effort_start + j]
        problem_bound_lower[row_start + j] = -bound
        problem_bound_upper[row_start + j] = bound


@wp.kernel
def _build_joint_effort_bias(
    # Inputs:
    model_joints_num_effort_cts: wp.array[wp.int32],
    model_joints_effort_cts_offset: wp.array[wp.int32],
    model_joints_effort_cts_offset_total_cts: wp.array[wp.int32],
    data_joints_dq_b_a: wp.array[wp.float32],
    # Outputs:
    problem_v_b: wp.array[wp.float32],
):
    """Scatter precomputed effort-row velocity biases into the dual problem."""
    jid = wp.tid()
    effort_start = model_joints_effort_cts_offset[jid]
    row_start = model_joints_effort_cts_offset_total_cts[jid]
    num_rows = model_joints_num_effort_cts[jid]
    for j in range(num_rows):
        problem_v_b[row_start + j] = -data_joints_dq_b_a[effort_start + j]


@wp.kernel
def _build_free_velocity_bias_limits(
    # Inputs:
    model_time_inv_dt: wp.array[wp.float32],
    data_info_limit_cts_group_offset: wp.array[wp.int32],
    limits_model_max: wp.int32,
    limits_model_num: wp.array[wp.int32],
    limits_wid: wp.array[wp.int32],
    limits_lid: wp.array[wp.int32],
    limits_r_q: wp.array[wp.float32],
    limits_dof: wp.array[wp.int32],
    joint_limit_ke: wp.array[wp.float32],
    joint_limit_kd: wp.array[wp.float32],
    problem_config: wp.array[DualProblemConfigStruct],
    problem_vio: wp.array[wp.int32],
    # Outputs:
    problem_v_b: wp.array[wp.float32],
    problem_compliance: wp.array[wp.float32],
):
    # Retrieve the limit index as the thread index
    tid = wp.tid()

    # Retrieve the number of contacts active in the model
    model_nl = wp.min(limits_model_num[0], limits_model_max)

    # Skip if cid is greater than the number of contacts active in the world
    if tid >= model_nl:
        return

    # Retrieve the limit entity data
    wid = limits_wid[tid]
    lid = limits_lid[tid]
    r_q = limits_r_q[tid]

    # Retrieve the world-specific data
    inv_dt = model_time_inv_dt[wid]
    config = problem_config[wid]
    vio = problem_vio[wid]
    lcio = data_info_limit_cts_group_offset[wid]

    # Compute the total constraint index offset of the current contact
    lcio_l = vio + lcio + lid

    # Compute the contact constraint stabilization bias
    dof = limits_dof[tid]
    stiffness = wp.float32(0.0)
    damping = wp.float32(0.0)
    if config.limit_compliance:
        stiffness = joint_limit_ke[dof]
        damping = joint_limit_kd[dof]
    coefficient, compliance = _constraint_recovery_parameters(
        stiffness, damping, config.limit_recovery_time, inv_dt, config.beta, config.position_update_fraction
    )
    problem_v_b[lcio_l] = wp.max(-config.limit_recovery_speed, coefficient * wp.min(0.0, r_q))
    if problem_compliance:
        problem_compliance[lcio_l] = compliance


@wp.kernel
def _build_free_velocity_bias_contacts(
    # Inputs:
    model_time_inv_dt: wp.array[wp.float32],
    model_info_contacts_offset: wp.array[wp.int32],
    data_info_contact_cts_group_offset: wp.array[wp.int32],
    contacts_model_max: wp.int32,
    contacts_model_num: wp.array[wp.int32],
    contacts_wid: wp.array[wp.int32],
    contacts_cid: wp.array[wp.int32],
    contacts_gapfunc: wp.array[wp.vec4f],
    contacts_material: wp.array[wp.vec2f],
    contacts_gid: wp.array[wp.vec2i],
    contacts_bid: wp.array[wp.vec2i],
    contacts_position_A: wp.array[wp.vec3f],
    contacts_position_B: wp.array[wp.vec3f],
    contacts_stiffness: wp.array[wp.float32],
    contacts_damping: wp.array[wp.float32],
    shape_stiffness: wp.array[wp.float32],
    shape_damping: wp.array[wp.float32],
    shape_types: wp.array[wp.int32],
    data_bodies_q_i: wp.array[wp.transformf],
    data_bodies_u_i: wp.array[wp.spatial_vectorf],
    problem_config: wp.array[DualProblemConfigStruct],
    problem_vio: wp.array[wp.int32],
    # Outputs:
    problem_v_b: wp.array[wp.float32],
    problem_v_i: wp.array[wp.float32],
    problem_mu: wp.array[wp.float32],
    problem_compliance: wp.array[wp.float32],
    problem_friction_bias: wp.array[wp.float32],
):
    # Retrieve the contact index as the thread index
    tid = wp.tid()

    # Retrieve the number of contacts active in the model
    model_nc = wp.min(contacts_model_num[0], contacts_model_max)

    # Skip if cid is greater than the number of contacts active in the world
    if tid >= model_nc:
        return

    # Retrieve the contact entity data
    wid_k = contacts_wid[tid]
    cid_k = contacts_cid[tid]
    material_k = contacts_material[tid]
    distance_k = contacts_gapfunc[tid][3]

    # Retrieve the world-specific data
    inv_dt = model_time_inv_dt[wid_k]
    cio = model_info_contacts_offset[wid_k]
    ccio = data_info_contact_cts_group_offset[wid_k]
    vio = problem_vio[wid_k]
    config = problem_config[wid_k]

    # Compute the total constraint index offset of the current contact
    ccio_k = vio + ccio + 3 * cid_k

    # Compute the total contact index offset of the current contact
    cio_k = cio + cid_k

    # Retrieve the contact material properties
    mu_k = material_k.x  # Friction coefficient
    epsilon_k = material_k.y  # Restitution coefficient

    stiffness = wp.float32(0.0)
    damping = wp.float32(0.0)
    if config.contact_compliance:
        gids = contacts_gid[tid]
        count = wp.float32(0.0)
        for index in range(2):
            gid = gids[index]
            if gid >= 0:
                stiffness += shape_stiffness[gid]
                damping += shape_damping[gid]
                count += 1.0
        if count > 0.0:
            stiffness /= count
            damping /= count
        if contacts_stiffness and contacts_stiffness[tid] > 0.0:
            stiffness = contacts_stiffness[tid]
            damping = contacts_damping[tid]
    coefficient, compliance = _constraint_recovery_parameters(
        stiffness, damping, config.contact_recovery_time, inv_dt, config.gamma, config.position_update_fraction
    )
    if compliance > 0.0:
        # The compliant law obtains bounce from the material spring-damper.
        epsilon_k = 0.0
    if problem_compliance:
        problem_compliance[ccio_k + 2] = compliance

    # The gap-function value (penetration_k) is the margin-shifted
    # signed distance: negative means penetration past the resting
    # separation, zero means at rest, positive means within the
    # detection gap.
    # A dead-zone of config.delta on either side filters out floating-point
    # noise on nearly-touching contacts. Outside the dead-zone, we shift
    # penetration_k by delta to preserve continuity w.r.t. distance_k.
    penetration_k = wp.sign(distance_k) * wp.max(0.0, wp.abs(distance_k) - config.delta)

    # Compute the per-contact penetration error reduction term
    # NOTE#1: Penetrations are represented as penetration_k < 0
    # NOTE#2: xi corresponds to one-sided Baumgarte-like stabilization
    xi = inv_dt * penetration_k
    gids = contacts_gid[tid]
    speed = wp.min(config.contact_recovery_speed, heightfield_recovery_speed(shape_types, gids[0], gids[1]))
    xi_relaxed = wp.max(-speed, coefficient * wp.min(0.0, penetration_k)) + wp.max(0.0, xi)

    # Apply restitution to a separated contact only if it closes within the step, as an impact without
    # the gap allowance; otherwise it would rebound before reaching the surface
    if epsilon_k > 0.0 and penetration_k > 0.0:
        bids = contacts_bid[tid]
        u_B = data_bodies_u_i[bids[1]]
        r_B = contacts_position_B[tid] - wp.transform_get_translation(data_bodies_q_i[bids[1]])
        v_c = wp.spatial_top(u_B) + wp.cross(wp.spatial_bottom(u_B), r_B)
        if bids[0] >= 0:
            u_A = data_bodies_u_i[bids[0]]
            r_A = contacts_position_A[tid] - wp.transform_get_translation(data_bodies_q_i[bids[0]])
            v_c -= wp.spatial_top(u_A) + wp.cross(wp.spatial_bottom(u_A), r_A)
        normal = contacts_gapfunc[tid]
        v_n = wp.dot(wp.vec3f(normal[0], normal[1], normal[2]), v_c)
        if v_n + xi >= 0.0:
            epsilon_k = 0.0
        else:
            xi_relaxed = 0.0

    # Gate contact stabilization for restitutive impacts with
    # critical restitution coefficients (i.e. epsilon_k >= 1.0)
    # NOTE: Otherwise the bias would be too large and destabilize the solver
    alpha = wp.where(epsilon_k >= 1.0, 0.0, 1.0)

    # Store the contact constraint stabilization bias in the output vector
    # NOTE: We still write zeros to overwrite previous values
    problem_v_b[ccio_k] = 0.0
    problem_v_b[ccio_k + 1] = 0.0
    problem_v_b[ccio_k + 2] = alpha * xi_relaxed
    if problem_friction_bias:
        # Spring forces support friction; only hard-contact stabilization is excluded.
        problem_friction_bias[ccio_k + 2] = wp.where(compliance > 0.0, 0.0, alpha * xi_relaxed)

    # Initialize the restitutive Newton-type impact model term
    # NOTE: We still write zeros to overwrite previous values
    problem_v_i[ccio_k] = 0.0
    problem_v_i[ccio_k + 1] = 0.0
    problem_v_i[ccio_k + 2] = epsilon_k

    # Store the contact friction coefficient in the output vector
    problem_mu[cio_k] = mu_k


@wp.kernel
def _build_free_velocity(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    data_bodies_u_i: wp.array[wp.spatial_vectorf],
    jacobians_J_cts_data_storage: wp.array2d[wp.float32],
    problem_dim: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_u_f: wp.array[wp.spatial_vectorf],
    problem_v_b: wp.array[wp.float32],
    problem_v_i: wp.array[wp.float32],
    # Outputs:
    problem_v_f: wp.array[wp.float32],
):
    # Retrieve the thread index
    wid, tid = wp.tid()
    jacobians_J_cts_data = jacobians_J_cts_data_storage[wid]

    # Retrieve the problem dimensions and matrix block index offset
    ncts = problem_dim[wid]

    # Skip if row index exceed the problem size
    if tid >= ncts:
        return

    # Retrieve the world-specific data
    bio = model_info_bodies_offset[wid]
    nb = model_info_bodies_offset[wid + 1] - bio
    vio = problem_vio[wid]

    # Compute the number of Jacobian rows, i.e. the number of body DoFs
    nbd = 6 * nb

    # Compute the thread-specific index offset
    cts_offset = vio + tid

    # Compute the Jacobian row offset
    cjmio = nbd * tid

    # Extract the cached impact bias scaling (i.e. restitution coefficient)
    # NOTE: This is a quick hack to avoid multiple kernels. The
    # proper way would be to perform this op only for contacts
    epsilon_j = problem_v_i[cts_offset]

    # Retrieve the cached velocity bias term for the constraint
    v_b_j = problem_v_b[cts_offset]

    # Buffers
    J_i = vec6f(0.0)
    v_f_j = wp.float32(0.0)

    # Iterate over each body to accumulate velocity contributions
    for i in range(nb):
        # Compute the Jacobian block index
        m_ji = cjmio + 6 * i

        # Extract the twist and unconstrained velocity of the body
        u_i = data_bodies_u_i[bio + i]
        u_f_i = problem_u_f[bio + i]

        # Extract the Jacobian block J_ji
        # TODO: use slicing operation when available
        for d in range(6):
            J_i[d] = jacobians_J_cts_data[m_ji + d]

        # Accumulate J_i @ u_i
        v_f_j += wp.dot(J_i, u_f_i)

        # Accumulate the impact bias term
        v_f_j += epsilon_j * wp.dot(J_i, u_i)

    # Store sum of velocity bias terms
    problem_v_f[cts_offset] = v_f_j + v_b_j


@wp.kernel
def _build_free_velocity_sparse(
    # Inputs:
    model_info_bodies_offset: wp.array[wp.int32],
    state_bodies_u_i: wp.array[wp.spatial_vectorf],
    jac_num_nzb: wp.array[wp.int32],
    jac_nzb_start: wp.array[wp.int32],
    jac_nzb_coords: wp.array2d[wp.int32],
    jac_nzb_values: wp.array[vec6f],
    problem_vio: wp.array[wp.int32],
    problem_u_f: wp.array[wp.spatial_vectorf],
    problem_v_i: wp.array[wp.float32],
    # Outputs:
    problem_v_f: wp.array[wp.float32],
):
    # Retrieve the thread index
    wid, nzb_id = wp.tid()

    # Skip if block index exceed the number of blocks
    if nzb_id >= jac_num_nzb[wid]:
        return

    # Retrieve block data
    global_block_idx = jac_nzb_start[wid] + nzb_id
    jac_block_coord = jac_nzb_coords[global_block_idx]
    jac_block = jac_nzb_values[global_block_idx]

    # Retrieve the world-specific data
    bio = model_info_bodies_offset[wid]
    vio = problem_vio[wid]

    # Compute the thread-specific index offset
    thread_offset = vio + jac_block_coord[0]

    # Restitution is nonzero only for contact rows. Reading it for every row
    # keeps this shared kernel single-pass; non-contact rows have epsilon_j = 0.0.
    epsilon_j = problem_v_i[thread_offset]

    # Buffers
    v_f_j = wp.float32(0.0)

    # Iterate over each body to accumulate velocity contributions
    bid = jac_block_coord[1] // 6

    # Extract the twist and unconstrained velocity of the body
    u_i = state_bodies_u_i[bio + bid]
    u_f_i = problem_u_f[bio + bid]

    # Accumulate J_i @ u_i
    v_f_j += wp.dot(jac_block, u_f_i)

    # Accumulate the impact bias term
    v_f_j += epsilon_j * wp.dot(jac_block, u_i)

    # Store sum of velocity bias terms
    wp.atomic_add(problem_v_f, thread_offset, v_f_j)


@wp.kernel
def _build_dual_preconditioner_all_constraints(
    # Inputs:
    problem_config: wp.array[DualProblemConfigStruct],
    problem_dim: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_njc: wp.array[wp.int32],
    problem_nbc: wp.array[wp.int32],
    problem_nl: wp.array[wp.int32],
    problem_D_storage: wp.array2d[wp.float32],
    # Outputs:
    problem_P: wp.array[wp.float32],
):
    # Retrieve the thread index
    wid, tid = wp.tid()
    problem_D = problem_D_storage[wid]

    # Retrieve the world-specific problem config
    config = problem_config[wid]

    # Retrieve the number of active constraints in the world
    ncts = problem_dim[wid]

    # Skip if row index exceed the problem size
    if tid >= ncts or not config.preconditioning:
        return

    # Retrieve the vector index offset of the world
    vio = problem_vio[wid]

    # Infer the start of the contact constraints for this world
    njc = problem_njc[wid]
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    njlc = njc + nbc + nl

    _build_dual_preconditioner_entry(
        tid,
        njlc,
        problem_D,
        0,
        ncts + 1,
        vio,
        problem_P,
    )


@wp.kernel
def _build_dual_preconditioner_all_constraints_sparse(
    # Inputs:
    problem_config: wp.array[DualProblemConfigStruct],
    problem_dim: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_njc: wp.array[wp.int32],
    problem_nbc: wp.array[wp.int32],
    problem_nl: wp.array[wp.int32],
    # Outputs:
    problem_P: wp.array[wp.float32],
):
    # Retrieve the thread index
    wid, tid = wp.tid()

    # Retrieve the world-specific problem config
    config = problem_config[wid]

    # Retrieve the number of active constraints in the world
    ncts = problem_dim[wid]

    # Skip if row index exceed the problem size
    if tid >= ncts or not config.preconditioning:
        return

    # Retrieve the vector index offset of the world
    vio = problem_vio[wid]

    # Infer the start of the contact constraints for this world
    njc = problem_njc[wid]
    nbc = problem_nbc[wid]
    nl = problem_nl[wid]
    njlc = njc + nbc + nl

    _build_dual_preconditioner_entry(
        tid,
        njlc,
        problem_P,
        vio,
        1,
        vio,
        problem_P,
    )


@wp.kernel
def _apply_dual_preconditioner_to_matrix(
    # Inputs:
    problem_dim: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_P: wp.array[wp.float32],
    # Outputs:
    X_storage: wp.array2d[wp.float32],
):
    # Retrieve the thread index
    wid, tid = wp.tid()
    X = X_storage[wid]

    # Retrieve the number of active constraints in the world
    ncts = problem_dim[wid]

    # Skip if there no constraints ar active
    if ncts == 0:
        return

    # Compute i (row) and j (col) indices from the tid
    i = tid // ncts
    j = tid % ncts

    # Skip if indices exceed the problem size
    if i >= ncts or j >= ncts:
        return

    # Retrieve the vector index offset of the world
    vio = problem_vio[wid]

    # Compute the index within the world row
    m_ij = ncts * i + j

    # Retrieve the i,j-th entry of the target matrix
    X_ij = X[m_ij]

    # Retrieve the i,j-th entries of the diagonal preconditioner
    P_i = problem_P[vio + i]
    P_j = problem_P[vio + j]

    # Store the preconditioned i,j-th entry of the matrix
    X[m_ij] = P_i * (P_j * X_ij)


@wp.kernel
def _apply_dual_preconditioner_to_vector(
    # Inputs:
    problem_dim: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_P: wp.array[wp.float32],
    # Outputs:
    x: wp.array[wp.float32],
):
    # Retrieve the thread index
    wid, tid = wp.tid()

    # Retrieve the number of active constraints in the world
    ncts = problem_dim[wid]

    # Skip if row index exceed the problem size
    if tid >= ncts:
        return

    # Retrieve the vector index offset of the world
    vio = problem_vio[wid]

    # Compute the global index of the vector entry
    v_i = vio + tid

    # Retrieve the i-th entry of the target vector
    x_i = x[v_i]

    # Retrieve the i-th entry of the diagonal preconditioner
    P_i = problem_P[v_i]

    # Store the preconditioned i-th entry of the vector
    x[v_i] = P_i * x_i


@wp.kernel
def _apply_dual_preconditioner_to_bounds(
    # Inputs:
    problem_nbc: wp.array[wp.int32],
    problem_bcgo: wp.array[wp.int32],
    problem_bcio: wp.array[wp.int32],
    problem_vio: wp.array[wp.int32],
    problem_P: wp.array[wp.float32],
    # Outputs:
    problem_bound_lower: wp.array[wp.float32],
    problem_bound_upper: wp.array[wp.float32],
):
    """Scale bounded-multiplier constraint impulse bounds into preconditioned coordinates."""
    wid, bid = wp.tid()
    if bid >= problem_nbc[wid]:
        return

    row = problem_vio[wid] + problem_bcgo[wid] + bid
    bio = problem_bcio[wid] + bid
    inv_p = 1.0 / problem_P[row]
    problem_bound_lower[bio] *= inv_p
    problem_bound_upper[bio] *= inv_p


###
# Interfaces
###


class DualProblem:
    """
    A container to hold, manage and operate a dynamics dual problem.
    """

    @dataclass
    class Config(ConfigBase):
        """
        Configuration class for :class:`DualProblem`.
        """

        constraints: ConstraintStabilizationConfig = field(default_factory=ConstraintStabilizationConfig)
        """Constraint stabilization global defaults/override configurations."""

        dynamics: ConstrainedDynamicsConfig = field(default_factory=ConstrainedDynamicsConfig)
        """Constrained dynamics problem construction configurations."""

        position_update_fraction: float = field(default=1.0, kw_only=True)
        """Remaining pose-update fraction: 1 for Euler, 1/2 for Moreau midpoint assembly."""

        def to_struct(self) -> DualProblemConfigStruct:
            """
            Converts the config to a DualProblemConfigStruct struct.
            """
            config_struct = DualProblemConfigStruct()
            config_struct.alpha = wp.float32(self.constraints.alpha)
            config_struct.beta = wp.float32(self.constraints.beta)
            config_struct.gamma = wp.float32(self.constraints.gamma)
            config_struct.delta = wp.float32(self.constraints.delta)
            config_struct.preconditioning = wp.bool(self.dynamics.preconditioning)
            for name in ("joint_recovery_time", "limit_recovery_time", "contact_recovery_time"):
                value = getattr(self.constraints, name)
                setattr(config_struct, name, wp.float32(-1.0 if value is None else value))
            for name in (
                "joint_recovery_speed",
                "limit_recovery_speed",
                "contact_recovery_speed",
            ):
                setattr(config_struct, name, wp.float32(getattr(self.constraints, name)))
            config_struct.contact_compliance = wp.bool(self.constraints.contact_compliance)
            config_struct.limit_compliance = wp.bool(self.constraints.limit_compliance)
            config_struct.position_update_fraction = wp.float32(self.position_update_fraction)
            return config_struct

        @override
        def validate(self) -> None:
            """
            Validates the current values held by the :class:`DualProblem.Config` instance.
            """
            self.constraints.validate()
            self.dynamics.validate()
            if not 0.0 < self.position_update_fraction <= 1.0:
                raise ValueError("Position update fraction must be in (0, 1].")

        @override
        def __post_init__(self):
            """Post-initialization to validate config."""
            self.validate()

    def __init__(
        self,
        model: ModelKamino | None = None,
        data: DataKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        jacobians: SparseSystemJacobians | DenseSystemJacobians | None = None,
        solver: LinearSolverType | None = None,
        solver_kwargs: dict[str, Any] | None = None,
        config: list[DualProblem.Config] | DualProblem.Config | None = None,
        compute_h: bool = False,
        sparse: bool = True,
        decouple_joint_dynamics: bool = False,
        *,
        deterministic: wp.DeterministicMode = wp.DeterministicMode.NOT_GUARANTEED,
    ):
        """
        Constructs a dual problem interface container.

        If `model`, `limits` and/or `contacts` containers are provided, it allocates the dual problem data members.
        Only the `model` is strictly required for the allocation. The resulting dual problem always includes
        bilateral (equality) joint constraints and any bounded-multiplier (inequality) constraints defined in
        the model (e.g. joint friction). Joint-limit constraints require the `limits` container, and contact
        constraints require the `contacts` container. If no `model` is provided at construction time, then
        deferred allocation is possible by calling the `finalize()` method at a later point.

        Args:
            model: The model to build the dual problem for.
            contacts: The contacts container to use for the dual problem.
            jacobians: The constraints Jacobians for this model. Must be provided if model is provided.
            solver: The linear solver to use for the Delassus operator. Defaults to None.
            config: The config for the dual problem.
                If a single `DualProblem.Config` object is provided, it will be replicated for all worlds.
                Defaults to `None`, indicating that default config will be used for all worlds.
            compute_h: Set to `True` to enable the computation of the nonlinear
                generalized forces vectors in construction of the dual problem.
                Defaults to `False`.
            sparse: Set to `True` to use the matrix-free sparse Delassus operator.
            decouple_joint_dynamics: Set to `True` to decouple the Coulomb friction and effort-limit
                rows of each joint DoF that also has a joint dynamics row (armature, damping, or
                implicit PD) from that row by a change of variables, see :class:`DynamicJointDecoupling`.
                Defaults to `False`.
            deterministic: Execution mode for sparse Delassus products.
        """
        # Ensure Jacobians are given if model is provided.
        if model is not None and jacobians is None:
            raise ValueError("`jacobians` parameter must be provided if `model` parameter is specified.")

        # Declare the device cache
        self._device: wp.DeviceLike = None

        # Declare the model size cache
        self._size: SizeKamino | None = None

        self._config: list[DualProblem.Config] = []
        """Host-side cache of the list of per world dual problem config."""

        self._delassus: DelassusOperator | BlockSparseMatrixFreeDelassusOperator | None = None
        """The Delassus operator interface container."""

        self._data: DualProblemData | None = None
        """The dual problem data container bundling are relevant memory allocations."""

        self._sparse: bool = sparse
        """Flag to indicate whether the dual uses a sparse data representation."""
        self._product_mode = deterministic

        self._decouple_joint_dynamics: bool = decouple_joint_dynamics
        """Flag to indicate whether joint friction and effort rows are decoupled from joint dynamics rows."""

        self._joint_decoupling: DynamicJointDecoupling | None = None
        """Helper for the decoupling of joint friction and effort rows from joint dynamics rows, if any."""

        # Finalize the dual problem data if a model is provided
        if model is not None:
            self.finalize(
                model=model,
                data=data,
                limits=limits,
                contacts=contacts,
                jacobians=jacobians,
                solver=solver,
                solver_kwargs=solver_kwargs,
                config=config,
                compute_h=compute_h,
            )

    ###
    # Properties
    ###

    @property
    def device(self) -> wp.DeviceLike:
        """
        Returns the device the dual problem is allocated on.
        """
        return self._device

    @property
    def size(self) -> SizeKamino:
        """
        Returns the model size of the dual problem.
        This is the size of the model that the dual problem is built for.
        """
        if self._size is None:
            raise ValueError("ModelKamino size is not allocated. Call `finalize()` first.")
        return self._size

    @property
    def config(self) -> list[DualProblem.Config]:
        """
        Returns the list of per world dual problem config.
        """
        return self._config

    @config.setter
    def config(self, value: list[DualProblem.Config] | DualProblem.Config):
        """
        Sets the list of per world dual problem config.
        If a single `DualProblem.Config` object is provided, it will be replicated for all worlds.
        """
        self._config = self._check_config(value, self._data.num_worlds)

    @property
    def delassus(self) -> DelassusOperator | BlockSparseMatrixFreeDelassusOperator:
        """
        Returns the Delassus operator interface.
        """
        if self._delassus is None:
            raise ValueError("Delassus operator is not allocated. Call `finalize()` first.")
        return self._delassus

    @property
    def data(self) -> DualProblemData:
        """
        Returns the dual problem data container.
        """
        return self._data

    @property
    def sparse(self) -> bool:
        """
        Returns whether the dual problem is using sparse operators.
        """
        return self._sparse

    @property
    def joint_decoupling(self) -> DynamicJointDecoupling | None:
        """
        Returns the decoupling of joint friction and effort rows from joint dynamics rows,
        or ``None`` if the problem solves the original rows.
        """
        return self._joint_decoupling

    ###
    # Operations
    ###

    def finalize(
        self,
        model: ModelKamino,
        jacobians: SparseSystemJacobians | DenseSystemJacobians,
        data: DataKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        solver: LinearSolverType | None = None,
        solver_kwargs: dict[str, Any] | None = None,
        config: list[DualProblem.Config] | DualProblem.Config | None = None,
        compute_h: bool = False,
    ):
        """
        Finalizes all memory allocations of the dual problem data
        for the given model, limits, contacts and Jacobians.

        Args:
            model: The model to build the dual problem for.
            jacobians: The constraints Jacobians for this model.
            contacts: The contacts container to use for the dual problem.
            solver: The linear solver to use for the Delassus operator.
                Defaults to `None`.
            config: The config for the dual problem.
                If a single `DualProblem.Config` object is provided, it will be replicated for all worlds.
                Defaults to `None`, indicating that default config will be used for all worlds.
            compute_h: Set to `True` to enable the computation of the nonlinear
                generalized forces vectors in construction of the dual problem.
                Defaults to `False`.
        """
        # Ensure the model is valid
        if model is None:
            raise ValueError("A model of type `ModelKamino` must be provided to allocate the Delassus operator.")
        elif not isinstance(model, ModelKamino):
            raise ValueError("Invalid model provided. Must be an instance of `ModelKamino`.")

        # Ensure the data container is valid if provided
        if data is not None:
            if not isinstance(data, DataKamino):
                raise ValueError("Invalid data container provided. Must be an instance of `DataKamino`.")

        # Ensure the limits container is valid if provided
        if limits is not None:
            if not isinstance(limits, LimitsKamino):
                raise ValueError("Invalid limits container provided. Must be an instance of `LimitsKamino`.")

        # Ensure the contacts container is valid if provided
        if contacts is not None:
            if not isinstance(contacts, ContactsKamino):
                raise ValueError("Invalid contacts container provided. Must be an instance of `ContactsKamino`.")

        # Use the model's device
        self._device = model.device

        # Capture reference to the model size
        self._size = model.size

        # Check config validity and update cache
        self._config = self._check_config(config, model.info.num_worlds)
        self._compute_h = compute_h

        # Determine the maximum number of contacts supported by the model
        # in order to allocate corresponding per-friction-cone parameters
        model_max_contacts_host = contacts.model_max_contacts_host if contacts is not None else 0

        # Construct the Delassus operator first since it will already process the necessary
        # model and contacts allocation sizes and will create some of the necessary arrays
        if self._sparse:
            self._delassus = BlockSparseMatrixFreeDelassusOperator(
                model=model,
                data=data,
                limits=limits,
                contacts=contacts,
                jacobians=jacobians,
                solver=solver,
                solver_kwargs=solver_kwargs,
                deterministic=self._product_mode,
            )
            # Assign identity regularization, to be modified by solver
            self._delassus.set_regularization(
                wp.zeros(
                    (model.size.sum_of_max_total_cts,),
                    dtype=wp.float32,
                    device=self._device,
                )
            )
        else:
            self._delassus = DelassusOperator(
                model=model,
                data=data,
                limits=limits,
                contacts=contacts,
                solver=solver,
                solver_kwargs=solver_kwargs,
            )

        # Construct the dual problem data container
        with wp.ScopedDevice(self._device):
            if self._sparse:
                self._data = DualProblemData(
                    # Set the host-side caches of the maximal problem dimensions
                    num_worlds=self._delassus.num_matrices,
                    max_of_maxdims=self._delassus.max_of_max_dims,
                    # Capture references to the mode and data info arrays
                    njc=model.info.num_joint_bilateral_cts,
                    nbc=model.info.num_joint_bounded_cts,
                    nl=data.info.num_limits,
                    nc=data.info.num_contacts,
                    bcio=model.info.joint_bounded_cts_offset,
                    lio=model.info.limits_offset,
                    cio=model.info.contacts_offset,
                    iio=model.info.inequalities_offset,
                    bcgo=model.info.joint_bounded_cts_group_offset,
                    lcgo=data.info.limit_cts_group_offset,
                    ccgo=data.info.contact_cts_group_offset,
                    # Capture references to arrays already create by the Delassus operator
                    maxdim=self._delassus.info.maxdim,
                    dim=self._delassus.info.dim,
                    vio=self._delassus.info.vio,
                    D=None,
                    # Allocate new memory for the remaining dual problem quantities
                    config=wp.array([c.to_struct() for c in self.config], dtype=DualProblemConfigStruct),
                    h=wp.zeros(shape=(model.size.sum_of_num_bodies,), dtype=wp.spatial_vectorf)
                    if self._compute_h
                    else None,
                    u_f=wp.zeros(shape=(model.size.sum_of_num_bodies,), dtype=wp.spatial_vectorf),
                    v_b=wp.zeros(shape=(self._delassus.sum_of_max_dims,), dtype=wp.float32),
                    v_i=wp.zeros(shape=(self._delassus.sum_of_max_dims,), dtype=wp.float32),
                    v_f=wp.zeros(shape=(self._delassus.sum_of_max_dims,), dtype=wp.float32),
                    mu=wp.zeros(shape=(model_max_contacts_host,), dtype=wp.float32),
                    bound_lower=wp.zeros(shape=(model.size.sum_of_num_bounded_joint_cts,), dtype=wp.float32),
                    bound_upper=wp.zeros(shape=(model.size.sum_of_num_bounded_joint_cts,), dtype=wp.float32),
                    P=wp.ones(shape=(self._delassus.sum_of_max_dims,), dtype=wp.float32),
                )
                # Connect Delassus preconditioner to data array
                self._delassus.set_preconditioner(self._data.P)
            else:
                self._data = DualProblemData(
                    # Set the host-side caches of the maximal problem dimensions
                    num_worlds=self._delassus.num_worlds,
                    max_of_maxdims=self._delassus.num_maxdims,
                    # Capture references to the mode and data info arrays
                    njc=model.info.num_joint_bilateral_cts,
                    nbc=model.info.num_joint_bounded_cts,
                    nl=data.info.num_limits,
                    nc=data.info.num_contacts,
                    lio=model.info.limits_offset,
                    cio=model.info.contacts_offset,
                    iio=model.info.inequalities_offset,
                    lcgo=data.info.limit_cts_group_offset,
                    ccgo=data.info.contact_cts_group_offset,
                    bcgo=model.info.joint_bounded_cts_group_offset,
                    bcio=model.info.joint_bounded_cts_offset,
                    # Capture references to arrays already create by the Delassus operator
                    maxdim=self._delassus.info.maxdim,
                    dim=self._delassus.info.dim,
                    vio=self._delassus.info.vio,
                    D=self._delassus.D,
                    # Allocate new memory for the remaining dual problem quantities
                    config=wp.array([c.to_struct() for c in self.config], dtype=DualProblemConfigStruct),
                    h=wp.zeros(shape=(model.size.sum_of_num_bodies,), dtype=wp.spatial_vectorf)
                    if self._compute_h
                    else None,
                    u_f=wp.zeros(shape=(model.size.sum_of_num_bodies,), dtype=wp.spatial_vectorf),
                    v_b=wp.zeros(shape=(self._delassus.num_maxdims,), dtype=wp.float32),
                    v_i=wp.zeros(shape=(self._delassus.num_maxdims,), dtype=wp.float32),
                    v_f=wp.zeros(shape=(self._delassus.num_maxdims,), dtype=wp.float32),
                    mu=wp.zeros(shape=(model_max_contacts_host,), dtype=wp.float32),
                    bound_lower=wp.zeros(shape=(model.size.sum_of_num_bounded_joint_cts,), dtype=wp.float32),
                    bound_upper=wp.zeros(shape=(model.size.sum_of_num_bounded_joint_cts,), dtype=wp.float32),
                    P=wp.ones(shape=(self._delassus.num_maxdims,), dtype=wp.float32),
                )

        if any(c.constraints.contact_compliance or c.constraints.limit_compliance for c in self._config):
            self._data.compliance = wp.zeros_like(self._data.v_b)
            if self._sparse:
                self._delassus.set_compliance(self._data.compliance)
        self._data.v_b_friction = self._data.v_b
        if any(c.constraints.contact_compliance for c in self._config):
            self._data.v_b_friction = wp.zeros_like(self._data.v_b)

        # Pair the joint friction and effort rows with the joint dynamics rows of the same DoFs,
        # dropping any decoupling of a previously finalized model
        self._joint_decoupling = None
        if self._decouple_joint_dynamics:
            decoupling = DynamicJointDecoupling(model, device=self._device)
            if decoupling.num_dofs > 0:
                self._joint_decoupling = decoupling
                if self._sparse:
                    self._delassus.set_joint_decoupling(decoupling)

    def zero(self):
        d = self._data
        h = d.h if self._compute_h else None
        v_b_friction = d.v_b_friction if d.v_b_friction is not d.v_b else None
        arrays = [h, d.u_f, d.v_b, d.v_i, d.v_f, d.mu, d.bound_lower, d.bound_upper, d.P, d.compliance, v_b_friction]
        wp.launch(
            _zero_dual_problem,
            dim=max(a.shape[0] for a in arrays if a is not None),
            outputs=arrays,
            device=d.u_f.device,
        )
        if self._sparse:
            self._delassus.set_needs_update()

    def build(
        self,
        model: ModelKamino,
        data: DataKamino,
        jacobians: DenseSystemJacobians | SparseSystemJacobians,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        reset_to_zero: bool = True,
    ):
        """
        Builds the dual problem for the given model, data, limits and contacts data.
        """
        if self._sparse and not isinstance(jacobians, SparseSystemJacobians):
            raise TypeError("Dual problem in sparse configuration requires sparse jacobians.")

        # Initialize problem data
        if reset_to_zero:
            self.zero()

        # Build the dense Delassus operator if applicable
        # NOTE: We build this first since it will update the arrays of active constraints
        # and bound the compliance of the joint dynamic and effort rows read by later steps
        if not self._sparse:
            self._delassus.build(
                model=model,
                data=data,
                jacobians=jacobians,
                reset_to_zero=reset_to_zero,
            )
        else:
            self._delassus.bound_joint_compliance()

        # Optionally also build the non-linear generalized force vector
        if self._compute_h:
            self._build_nonlinear_generalized_force(model, data)

        # Build the generalized free-velocity vector
        self._build_generalized_free_velocity(model, data)

        # Build the free-velocity bias terms
        if self._data.compliance is not None and not reset_to_zero:
            self._data.compliance.zero_()
        if self._data.v_b_friction is not self._data.v_b and not reset_to_zero:
            self._data.v_b_friction.zero_()
        self._build_free_velocity_bias(model, data, limits, contacts)
        if self._data.compliance is not None:
            if self._sparse:
                self._delassus.set_regularization_needs_update()
            else:
                self._delassus.regularize(self._data.compliance)

        # Build the free-velocity vector
        if isinstance(jacobians, SparseSystemJacobians):
            wp.copy(self._data.v_f, self._data.v_b)
            J_cts = jacobians._J_cts.bsm
            wp.launch(
                _build_free_velocity_sparse,
                dim=(self._size.num_worlds, J_cts.max_of_num_nzb),
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    data.bodies.u_i,
                    J_cts.num_nzb,
                    J_cts.nzb_start,
                    J_cts.nzb_coords,
                    J_cts.nzb_values,
                    self._data.vio,
                    self._data.u_f,
                    self._data.v_i,
                    # Outputs:
                    self._data.v_f,
                ],
                device=self.device,
            )
        else:
            wp.launch(
                _build_free_velocity,
                dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
                inputs=[
                    # Inputs:
                    model.info.bodies_offset,
                    data.bodies.u_i,
                    jacobians.data.J_cts_data,
                    self._data.dim,
                    self._data.vio,
                    self._data.u_f,
                    self._data.v_b,
                    self._data.v_i,
                    # Outputs:
                    self._data.v_f,
                ],
                device=self.device,
            )

        # Decouple joint friction and effort rows from the joint dynamics rows of the same DoFs
        if self._joint_decoupling is not None:
            self._build_joint_decoupling(data)

        # Optionally build and apply the Delassus diagonal preconditioner
        if any(s.dynamics.preconditioning for s in self._config):
            self._build_dual_preconditioner()
            self._apply_dual_preconditioner_to_dual()

            if model.size.sum_of_num_bounded_joint_cts > 0:
                wp.launch(
                    _apply_dual_preconditioner_to_bounds,
                    dim=(self._size.num_worlds, self._size.max_of_num_bounded_joint_cts),
                    inputs=[
                        # Inputs:
                        self._data.nbc,
                        self._data.bcgo,
                        self._data.bcio,
                        self._data.vio,
                        self._data.P,
                        # Outputs:
                        self._data.bound_lower,
                        self._data.bound_upper,
                    ],
                    device=self.device,
                )

    ###
    # Internals
    ###

    @staticmethod
    def _check_config(
        config: list[DualProblem.Config] | DualProblem.Config | None, num_worlds: int
    ) -> list[DualProblem.Config]:
        """
        Checks and prepares the config for the dual problem.

        If a single `DualProblemConfig` object is provided, it will be replicated for all worlds.
        If a list of configs is provided, it will ensure that the number of configs matches the number of worlds.
        """
        if config is None:
            # If no config is provided, use default config
            return [DualProblem.Config()] * num_worlds
        elif isinstance(config, DualProblem.Config):
            # If a single config object is provided, replicate it for all worlds
            return [config] * num_worlds
        elif isinstance(config, list):
            # Ensure the configs are of the correct type and length
            if len(config) != num_worlds:
                raise ValueError(f"Expected {num_worlds} configs, got {len(config)}")
            for c in config:
                if not isinstance(c, DualProblem.Config):
                    raise TypeError(f"Expected DualProblem.Config, got {type(c)}")
            return config
        else:
            raise TypeError(f"Expected List[DualProblem.Config] or DualProblem.Config, got {type(config)}")

    def _build_joint_decoupling(self, data: DataKamino):
        """
        Applies the change of variables of :class:`DynamicJointDecoupling` to the Delassus operator
        and the free velocity. The sparse Delassus operator applies it to its products itself.
        """
        decoupling = self._joint_decoupling
        if self._sparse:
            self._delassus.update_joint_decoupling(reuse_diagonal=True)
        else:
            problem = self._data
            decoupling.compute_body_share_dense(data.joints.inv_m_j, problem.dim, problem.vio, problem.D)
            decoupling.scale_rows_dense(problem.dim, problem.vio, self._size.max_of_max_total_cts, problem.D)
            decoupling.add_joint_terms_dense(
                data.joints.inv_m_j, data.joints.inv_m_a, problem.dim, problem.vio, problem.D
            )
        decoupling.decouple_free_velocity(self._data.v_f)

    def _build_nonlinear_generalized_force(model: ModelKamino, data: DataKamino, problem: DualProblemData):
        """
        Builds the nonlinear generalized force vector `h`.
        """
        wp.launch(
            _build_nonlinear_generalized_force,
            dim=model.size.sum_of_num_bodies,
            inputs=[
                # Inputs:
                model.time.dt,
                model.gravity,
                model.bodies.wid,
                model.bodies.m_i,
                data.bodies.u_i,
                data.bodies.I_i,
                data.bodies.w_e_i,
                data.bodies.w_a_i,
                # Outputs:
                problem.h,
            ],
            device=model.device,
        )

    def _build_generalized_free_velocity(self, model: ModelKamino, data: DataKamino):
        """
        Builds the generalized free-velocity vector (i.e. unconstrained) `u_f`.
        """
        wp.launch(
            _build_generalized_free_velocity,
            dim=model.size.sum_of_num_bodies,
            inputs=[
                # Inputs:
                model.time.dt,
                model.gravity,
                model.bodies.wid,
                model.bodies.m_i,
                model.bodies.inv_m_i,
                data.bodies.u_i,
                data.bodies.I_i,
                data.bodies.inv_I_i,
                data.bodies.w_e_i,
                data.bodies.w_a_i,
                # Outputs:
                self._data.u_f,
            ],
            device=self.device,
        )

    def _build_free_velocity_bias(
        self,
        model: ModelKamino,
        data: DataKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        """
        Assemble per-constraint dual-problem inputs for the current step.

        Primarily builds the free-velocity bias vector ``v_b`` (joint dynamics and
        kinematics, limits, contacts). Also fills auxiliary inequality data that is
        zeroed in :meth:`zero` and consumed later by the solver: joint-friction
        and effort-limit impulse bounds (``bound_lower``, ``bound_upper``),
        effort-row velocity biases in ``v_b``, and contact friction coefficients
        (``mu``).
        """

        if model.size.sum_of_num_joints > 0:
            if model.size.sum_of_num_friction_joint_cts > 0:
                wp.launch(
                    _build_joint_friction_bounds,
                    dim=model.size.sum_of_num_joints,
                    inputs=[
                        # Inputs:
                        model.time.dt,
                        model.joints.wid,
                        model.joints.dofs_offset,
                        model.joints.num_friction_cts,
                        model.joints.friction_cts_offset,
                        model.joints.friction_cts_axis,
                        model.info.joint_friction_cts_offset,
                        model.info.joint_bounded_cts_offset,
                        model.joints.f_j,
                        model.joints.f_load_j,
                        model.joints.f_load_force_max_j,
                        model.joints.kinematic_cts_offset,
                        data.joints.lambda_kin_j,
                        # Outputs:
                        self._data.bound_lower,
                        self._data.bound_upper,
                    ],
                    device=self.device,
                )
            if model.size.sum_of_num_effort_joint_cts > 0:
                wp.launch(
                    _build_joint_effort_bounds,
                    dim=model.size.sum_of_num_joints,
                    inputs=[
                        # Inputs:
                        model.joints.wid,
                        model.joints.num_effort_cts,
                        model.joints.effort_cts_offset,
                        model.info.num_joint_friction_cts,
                        model.info.joint_effort_cts_offset,
                        model.info.joint_bounded_cts_offset,
                        data.joints.bound_a,
                        # Outputs:
                        self._data.bound_lower,
                        self._data.bound_upper,
                    ],
                    device=self.device,
                )
                wp.launch(
                    _build_joint_effort_bias,
                    dim=model.size.sum_of_num_joints,
                    inputs=[
                        # Inputs:
                        model.joints.num_effort_cts,
                        model.joints.effort_cts_offset,
                        model.joints.effort_cts_offset_total_cts,
                        data.joints.dq_b_a,
                        # Outputs:
                        self._data.v_b,
                    ],
                    device=self.device,
                )
            if model.size.sum_of_num_dynamic_joints > 0:
                wp.launch(
                    _build_free_velocity_bias_joint_dynamics,
                    dim=model.size.sum_of_num_joints,
                    inputs=[
                        # Inputs:
                        model.joints.wid,
                        model.joints.dynamic_cts_offset,
                        model.joints.dynamic_cts_offset_total_cts,
                        data.joints.dq_b_j,
                        # Outputs:
                        self._data.v_b,
                    ],
                    device=self.device,
                )
            wp.launch(
                _build_free_velocity_bias_joint_kinematics,
                dim=model.size.sum_of_num_joints,
                inputs=[
                    # Inputs:
                    model.time.inv_dt,
                    model.joints.wid,
                    model.joints.kinematic_cts_offset,
                    model.joints.kinematic_cts_offset_total_cts,
                    data.joints.r_j,
                    self._data.config,
                    # Outputs:
                    self._data.v_b,
                ],
                device=self.device,
            )

        if limits is not None and limits.model_max_limits_host > 0:
            wp.launch(
                _build_free_velocity_bias_limits,
                dim=limits.model_max_limits_host,
                inputs=[
                    # Inputs:
                    model.time.inv_dt,
                    data.info.limit_cts_group_offset,
                    limits.model_max_limits_host,
                    limits.model_active_limits,
                    limits.wid,
                    limits.lid,
                    limits.r_q,
                    limits.dof,
                    model.joints.limit_ke,
                    model.joints.limit_kd,
                    self._data.config,
                    self._data.vio,
                    # Outputs:
                    self._data.v_b,
                    self._data.compliance,
                ],
                device=self.device,
            )

        if contacts is not None and contacts.model_max_contacts_host > 0:
            wp.launch(
                _build_free_velocity_bias_contacts,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    # Inputs:
                    model.time.inv_dt,
                    model.info.contacts_offset,
                    data.info.contact_cts_group_offset,
                    contacts.model_max_contacts_host,
                    contacts.model_active_contacts,
                    contacts.wid,
                    contacts.cid,
                    contacts.gapfunc,
                    contacts.material,
                    contacts.gid_AB,
                    contacts.bid_AB,
                    contacts.position_A,
                    contacts.position_B,
                    contacts.stiffness,
                    contacts.damping,
                    model.geoms.stiffness,
                    model.geoms.damping,
                    model.geoms.type,
                    data.bodies.q_i,
                    data.bodies.u_i,
                    self._data.config,
                    self._data.vio,
                    # Outputs:
                    self._data.v_b,
                    self._data.v_i,
                    self._data.mu,
                    self._data.compliance,
                    self._data.v_b_friction if self._data.v_b_friction is not self._data.v_b else None,
                ],
                device=self.device,
            )

    def _build_free_velocity(self, model: ModelKamino, data: DataKamino, jacobians: DenseSystemJacobians):
        """
        Builds the free-velocity vector `v_f`.
        """
        wp.launch(
            _build_free_velocity,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                # Inputs:
                model.info.bodies_offset,
                data.bodies.u_i,
                jacobians.data.J_cts_data,
                self._data.dim,
                self._data.vio,
                self._data.u_f,
                self._data.v_b,
                self._data.v_i,
                # Outputs:
                self._data.v_f,
            ],
            device=self.device,
        )

    def _build_dual_preconditioner(self):
        """
        Builds the diagonal preconditioner 'P' according to the current Delassus operator.
        """
        if self._sparse:
            self._delassus.diagonal(self._data.P)
            wp.launch(
                _build_dual_preconditioner_all_constraints_sparse,
                dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
                inputs=[
                    # Inputs:
                    self._data.config,
                    self._data.dim,
                    self._data.vio,
                    self._data.njc,
                    self._data.nbc,
                    self._data.nl,
                    # Outputs:
                    self._data.P,
                ],
                device=self.device,
            )
        else:
            wp.launch(
                _build_dual_preconditioner_all_constraints,
                dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
                inputs=[
                    # Inputs:
                    self._data.config,
                    self._data.dim,
                    self._data.vio,
                    self._data.njc,
                    self._data.nbc,
                    self._data.nl,
                    self._data.D,
                    # Outputs:
                    self._data.P,
                ],
                device=self.device,
            )

    def _apply_dual_preconditioner_to_dual(self):
        """
        Applies the diagonal preconditioner 'P' to the
        Delassus operator 'D' and free-velocity vector `v_f`.
        """
        if self._sparse:
            # Preconditioner has already been connected to appropriate array
            pass
        else:
            wp.launch(
                _apply_dual_preconditioner_to_matrix,
                dim=(self._size.num_worlds, self.delassus._max_of_max_total_D_size),
                inputs=[
                    # Inputs:
                    self._data.dim,
                    self._data.vio,
                    self._data.P,
                    # Outputs:
                    self._data.D,
                ],
                device=self.device,
            )

        wp.launch(
            _apply_dual_preconditioner_to_vector,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                # Inputs:
                self._data.dim,
                self._data.vio,
                self._data.P,
                # Outputs:
                self._data.v_f,
            ],
            device=self.device,
        )

    def _apply_dual_preconditioner_to_matrix(self, X: wp.array[wp.float32]):
        """
        Applies the diagonal preconditioner 'P' to a given matrix.
        """
        wp.launch(
            _apply_dual_preconditioner_to_matrix,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                # Inputs:
                self._data.dim,
                self._data.vio,
                self._data.P,
                # Outputs:
                X,
            ],
            device=self.device,
        )

    def _apply_dual_preconditioner_to_vector(self, x: wp.array[wp.float32]):
        """
        Applies the diagonal preconditioner 'P' to a given vector.
        """
        wp.launch(
            _apply_dual_preconditioner_to_vector,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                # Inputs:
                self._data.dim,
                self._data.vio,
                self._data.P,
                # Outputs:
                x,
            ],
            device=self.device,
        )
