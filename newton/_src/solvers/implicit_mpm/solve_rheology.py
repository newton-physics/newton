# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import inspect
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import warp as wp
import warp.fem as fem
import warp.sparse as sp
from warp.fem.linalg import array_axpy
from warp.optim.linear import LinearOperator, cg, cr, gmres

from . import tgs
from .contact_solver_kernels import (
    ColoredContacts,
    EnvironmentGate,
    apply_nodal_impulse_warmstart,
    apply_subgrid_impulse,
    apply_subgrid_impulse_warmstart,
    compute_collider_delassus_diagonal,
    compute_collider_inv_mass,
    compute_collider_unsplit_diagonal,
    environment_index,
    environment_stopped,
    solve_nodal_friction,
    solve_subgrid_friction,
)
from .rheology_solver_kernels import (
    IntervalTotals,
    StrainMatrixRows,
    StrainMatrixRowsSoA,
    YieldParamVec,
    apply_stress_delta_jacobi,
    apply_stress_gs,
    apply_velocity_delta,
    batched_scatter,
    build_batch_transpose_offsets,
    build_flat_color_offsets,
    build_flat_offsets,
    build_strain_to_batch,
    commit_batched_stress,
    compute_batch_base_offsets,
    compute_delassus_diagonal,
    compute_vel_node_multiplicity,
    evaluate_strain_residual,
    expand_flat_ids,
    fill_batch_transpose,
    globalize_batch_offsets,
    jacobi_preconditioner,
    make_gs_solve_kernel,
    make_jacobi_solve_kernel,
    mat13,
    mat55,
    postprocess_stress_and_strain,
    preprocess_stress_and_strain,
    reorder_strain_mat,
    vec6,
)

logger = logging.getLogger(__name__)

_TILED_SUM_BLOCK_DIM = 512
_STRESS_DOF_COUNT = 6


@wp.kernel
def _tiled_sum_kernel(
    data: wp.array2d[float],
    partial_sums: wp.array2d[float],
):
    block_id, _ = wp.tid()

    tile = wp.tile_load(data[0], shape=_TILED_SUM_BLOCK_DIM, offset=block_id * _TILED_SUM_BLOCK_DIM)
    wp.tile_store(partial_sums[0], wp.tile_sum(tile), offset=block_id)
    tile = wp.tile_load(data[1], shape=_TILED_SUM_BLOCK_DIM, offset=block_id * _TILED_SUM_BLOCK_DIM)
    wp.tile_store(partial_sums[1], wp.tile_max(tile), offset=block_id)


@wp.kernel
def _batched_sum_max_kernel(
    data: wp.array2d[float],
    batch_offsets: wp.array[int],
    result: wp.array2d[float],
):
    batch, lane = wp.tid()

    batch_start = batch_offsets[batch] + lane
    batch_end = batch_offsets[batch + 1]

    sum_value = float(0.0)
    max_value = float(0.0)
    for i in range(batch_start, batch_end, wp.block_dim()):
        sum_value += data[0, i]
        max_value = wp.max(max_value, data[1, i])

    wp.tile_store(result[0], wp.tile_sum(wp.tile(sum_value)), offset=batch)
    wp.tile_store(result[1], wp.tile_max(wp.tile(max_value)), offset=batch)


@wp.kernel
def _scale_offsets_kernel(
    offsets: wp.array[int],
    scale: int,
    scaled_offsets: wp.array[int],
):
    i = wp.tid()
    scaled_offsets[i] = scale * offsets[i]


@wp.kernel
def _compute_environment_l2_tolerance_scales(
    environment_offsets: wp.array[int],
    tolerance_scales: wp.array[float],
):
    environment = wp.tid()
    environment_size = environment_offsets[environment + 1] - environment_offsets[environment]
    tolerance_scales[environment] = wp.sqrt(float(1 + environment_size))


@wp.kernel
def _scale_linear_system_by_environment(
    environment_offsets: wp.array[int],
    tolerance_scales: wp.array[float],
    inverse: bool,
    rhs: wp.array[vec6],
    solution: wp.array[vec6],
):
    environment, lane = wp.tid()
    scale = tolerance_scales[environment]
    factor = wp.where(inverse, 1.0 / scale, scale)
    begin = environment_offsets[environment] + lane
    end = environment_offsets[environment + 1]
    for i in range(begin, end, wp.block_dim()):
        rhs[i] = factor * rhs[i]
        solution[i] = factor * solution[i]


class ArraySquaredNorm:
    """Utility to compute squared L2 norm of a large array via tiled reductions."""

    def __init__(self, max_length: int, batch_offsets: wp.array[int] | None = None, device=None, temporary_store=None):
        self.tile_size = _TILED_SUM_BLOCK_DIM
        self.device = device
        self.batch_offsets = batch_offsets

        self.partial_sums_a = None
        self.partial_sums_b = None
        self.batch_result = None
        self.sum_launch = None
        self.batch_sum_launch = None

        if batch_offsets is not None:
            if not self.device.is_cuda:
                self.tile_size = 1

            batch_count = batch_offsets.shape[0] - 1
            self.batch_result = fem.borrow_temporary(
                temporary_store, shape=(2, batch_count), dtype=float, device=self.device
            )
            self.batch_result.zero_()
            self.batch_sum_launch = wp.launch(
                _batched_sum_max_kernel,
                dim=(batch_count, self.tile_size),
                inputs=(self.batch_result, batch_offsets),
                outputs=(self.batch_result,),
                block_dim=self.tile_size,
                device=self.device,
                record_cmd=True,
            )
            return

        num_blocks = (max_length + self.tile_size - 1) // self.tile_size
        self.partial_sums_a = fem.borrow_temporary(
            temporary_store, shape=(2, num_blocks), dtype=float, device=self.device
        )
        self.partial_sums_b = fem.borrow_temporary(
            temporary_store, shape=(2, num_blocks), dtype=float, device=self.device
        )
        self.partial_sums_a.zero_()
        self.partial_sums_b.zero_()

        self.sum_launch: wp.Launch = wp.launch(
            _tiled_sum_kernel,
            dim=(num_blocks, self.tile_size),
            inputs=(self.partial_sums_a,),
            outputs=(self.partial_sums_b,),
            block_dim=self.tile_size,
            device=self.device,
            record_cmd=True,
        )

    # Result contains a single value, the sum of the array (will get updated by this function)
    def compute_squared_norm(self, data: wp.array[Any]):
        # cast vector types to float
        if data.ndim != 2:
            data = wp.array(
                ptr=data.ptr,
                shape=(2, data.shape[0]),
                dtype=data.dtype,
                strides=(0, data.strides[0]),
                device=data.device,
            )

        if self.batch_sum_launch is not None:
            self.batch_sum_launch.set_param_at_index(0, data)
            self.batch_sum_launch.launch()
            return self.batch_result

        array_length = data.shape[1]

        flip_flop = False
        while True:
            num_blocks = (array_length + self.tile_size - 1) // self.tile_size
            partial_sums = (self.partial_sums_a if flip_flop else self.partial_sums_b)[:, :num_blocks]

            self.sum_launch.set_param_at_index(0, data[:, :array_length])
            self.sum_launch.set_param_at_index(1, partial_sums)
            self.sum_launch.set_dim((num_blocks, self.tile_size))
            self.sum_launch.launch()

            array_length = num_blocks
            data = partial_sums

            flip_flop = not flip_flop

            if num_blocks == 1:
                break

        return data[:, :1]

    def release(self):
        """Return borrowed temporaries to their pool."""
        for attr in ("partial_sums_a", "partial_sums_b", "batch_result"):
            temporary = getattr(self, attr, None)
            if temporary is not None:
                temporary.release()
                setattr(self, attr, None)

    def __del__(self):
        self.release()


@wp.kernel
def update_condition(
    residual_threshold: float,
    l2_scale: float,
    solve_granularity: int,
    max_iterations: int,
    residual: wp.array2d[float],
    iteration: wp.array[int],
    condition: wp.array[int],
):
    cur_it = iteration[0] + solve_granularity
    converged = bool(True)
    for batch in range(residual.shape[1]):
        converged = converged and residual[0, batch] < residual_threshold * l2_scale
        converged = converged and residual[1, batch] < residual_threshold

    stop = converged or cur_it > max_iterations

    iteration[0] = cur_it
    condition[0] = wp.where(stop, 0, 1)


@wp.kernel
def update_batched_condition(
    residual_threshold: float,
    l2_tolerance_scales: wp.array[float],
    solve_granularity: int,
    max_iterations: int,
    residual: wp.array2d[float],
    iteration: wp.array[int],
    condition: wp.array[int],
):
    cur_it = iteration[0] + solve_granularity
    converged = bool(True)
    for batch in range(residual.shape[1]):
        scale = l2_tolerance_scales[batch]
        converged = converged and residual[0, batch] < residual_threshold * scale * scale
        converged = converged and residual[1, batch] < residual_threshold

    stop = converged or cur_it > max_iterations

    iteration[0] = cur_it
    condition[0] = wp.where(stop, 0, 1)


@wp.kernel
def _update_environment_stop_condition(
    solve_granularity: int,
    max_iterations: int,
    status: wp.array[int],
    iteration: wp.array[int],
    condition: wp.array[int],
):
    """Stop once every environment has been retained, or the budget is spent.

    The residual threshold lives in ``_update_environment_convergence``. Status
    is 0 while an environment is still iterating.
    """

    cur_it = iteration[0] + solve_granularity
    converged = bool(True)
    for environment in range(status.shape[0]):
        converged = converged and status[environment] != 0

    stop = converged or cur_it > max_iterations
    iteration[0] = cur_it
    condition[0] = wp.where(stop, 0, 1)


@wp.kernel
def _update_environment_convergence(
    residual_threshold: float,
    l2_tolerance_scales: wp.array[float],
    residual: wp.array2d[float],
    status: wp.array[int],
    accepted_residual: wp.array2d[float],
):
    environment = wp.tid()
    # 0: still iterating; 1: newly converged; 2: saved at an earlier check.
    if status[environment] == 0:
        accepted_residual[0, environment] = residual[0, environment]
        accepted_residual[1, environment] = residual[1, environment]
        scale = l2_tolerance_scales[environment]
        if (
            residual[0, environment] < residual_threshold * scale * scale
            and residual[1, environment] < residual_threshold
        ):
            status[environment] = 1
    else:
        status[environment] = 2
        # Continued iteration must not affect stopping or reported residuals.
        residual[0, environment] = accepted_residual[0, environment]
        residual[1, environment] = accepted_residual[1, environment]


_NESTEROV_RESIDUAL_INIT = wp.constant(1.0e38)
_GRAPH_SOLVE_GRANULARITY = 5
"""Number of iterations between residual evaluations of graph-captured solves."""
_NESTEROV_RESTART_INTERVAL = _GRAPH_SOLVE_GRANULARITY
"""Number of iterations between momentum restart checks, matching graph-captured residual evaluations."""


@wp.kernel
def _nesterov_reset(state: wp.array2d[float]):
    environment = wp.tid()
    state[0, environment] = 0.0
    state[1, environment] = _NESTEROV_RESIDUAL_INIT


@wp.kernel
def _nesterov_check_restart(residual: wp.array2d[float], interval: int, state: wp.array2d[float]):
    """Update each environment's ``(iterations since restart, previous squared residual)``.

    An environment restarts its momentum when its residual grew.
    """
    environment = wp.tid()
    total = residual[0, environment]
    if total > state[1, environment]:
        state[0, environment] = 0.0
    else:
        state[0, environment] += float(interval)
    state[1, environment] = total


@wp.func
def _nesterov_weight(gate: EnvironmentGate, node: int, offset: int, momentum: float, state: wp.array2d[float]):
    """FISTA weight (k - 1) / (k + 2) for the k-th iteration since the environment's last restart.

    Negative for nodes that keep their iterate: stopped environments and reserved capacity.
    """
    environment = environment_index(gate, node)
    if environment < 0 or environment_stopped(gate, node):
        return -1.0
    k = state[0, environment] + float(offset)
    return momentum * wp.max(k, 0.0) / (k + 3.0)


@wp.kernel
def _nesterov_extrapolate(
    offset: int,
    momentum: float,
    state: wp.array2d[float],
    strain_gate: EnvironmentGate,
    velocity_gate: EnvironmentGate,
    collider_gate: EnvironmentGate,
    stress: wp.array[vec6],
    stress_prev: wp.array[vec6],
    velocity: wp.array[wp.vec3],
    velocity_prev: wp.array[wp.vec3],
    impulse: wp.array[wp.vec3],
    impulse_prev: wp.array[wp.vec3],
    collider_friction: wp.array[float],
    collider_velocity: wp.array[wp.vec3],
    collider_velocity_prev: wp.array[wp.vec3],
):
    i = wp.tid()

    if i < stress.shape[0]:
        beta = _nesterov_weight(strain_gate, i, offset, momentum, state)
        if beta >= 0.0:
            sig = stress[i]
            stress[i] = sig + beta * (sig - stress_prev[i])
            stress_prev[i] = sig
    if i < velocity.shape[0]:
        beta = _nesterov_weight(velocity_gate, i, offset, momentum, state)
        if beta >= 0.0:
            v = velocity[i]
            velocity[i] = v + beta * (v - velocity_prev[i])
            velocity_prev[i] = v
    if i < impulse.shape[0] or i < collider_velocity.shape[0]:
        beta = _nesterov_weight(collider_gate, i, offset, momentum, state)
        # Disabled contacts keep a zero impulse; skipping them avoids most of the impulse traffic
        if beta >= 0.0 and i < impulse.shape[0] and collider_friction[i] >= 0.0:
            lam = impulse[i]
            impulse[i] = lam + beta * (lam - impulse_prev[i])
            impulse_prev[i] = lam
        if beta >= 0.0 and i < collider_velocity.shape[0]:
            v_col = collider_velocity[i]
            collider_velocity[i] = v_col + beta * (v_col - collider_velocity_prev[i])
            collider_velocity_prev[i] = v_col


class _EnvironmentGates:
    """Environment ranges of strain, velocity and collider nodes, and the environments' stop status.

    Solver kernels leave the nodes of stopped environments untouched, so these environments
    keep their iterate while the others iterate.
    """

    def __init__(
        self,
        device,
        strain_offsets: wp.array[int] | None = None,
        velocity_offsets: wp.array[int] | None = None,
        collider_offsets: wp.array[int] | None = None,
        status: wp.array[int] | None = None,
    ):
        self.status = status
        self.environment_count = 1 if strain_offsets is None else strain_offsets.shape[0] - 1
        empty = wp.empty(0, dtype=int, device=device)

        def make_gate(offsets):
            gate = EnvironmentGate()
            gate.offsets = empty if offsets is None else offsets
            gate.status = empty if status is None else status
            return gate

        self.strain = make_gate(strain_offsets)
        self.velocity = make_gate(velocity_offsets)
        self.collider = make_gate(collider_offsets)


class _NesterovAcceleration:
    """Nesterov momentum on the nonlinear solver iterates, with adaptive restart.

    Extrapolates stress and collider impulses together with the velocities they
    determine, which are affine in both, so the solver state stays consistent
    without re-applying the extrapolated stress. Every
    ``_NESTEROV_RESTART_INTERVAL`` iterations, each environment restarts its
    momentum if its squared residual increased, so environments accelerate
    independently.
    """

    def __init__(
        self,
        momentum: MomentumData,
        rheology: RheologyData,
        collision: CollisionData,
        environment_gates: _EnvironmentGates,
        temporary_store: fem.TemporaryStore | None = None,
    ):
        device = momentum.velocity.device
        # Collider velocities only change with the impulses through the rigidity coupling
        collider_velocity = collision.collider_velocities
        if collision.rigidity_operator is None:
            collider_velocity = wp.empty(shape=(0,), dtype=wp.vec3, device=device)

        self.iterates = [rheology.stress, momentum.velocity, collision.collider_impulse, collider_velocity]
        self.previous = [fem.borrow_temporary_like(x, temporary_store) for x in self.iterates]
        self.state = fem.borrow_temporary(
            temporary_store, shape=(2, environment_gates.environment_count), dtype=float, device=device
        )

        stress, velocity, impulse, collider_velocity = self.iterates
        stress_prev, velocity_prev, impulse_prev, collider_velocity_prev = self.previous
        self.extrapolate_launch = wp.launch(
            _nesterov_extrapolate,
            dim=max(x.shape[0] for x in self.iterates),
            inputs=[
                0,
                1.0,
                self.state,
                environment_gates.strain,
                environment_gates.velocity,
                environment_gates.collider,
                stress,
                stress_prev,
                velocity,
                velocity_prev,
                impulse,
                impulse_prev,
                collision.collider_friction,
                collider_velocity,
                collider_velocity_prev,
            ],
            device=device,
            record_cmd=True,
        )

    def reset(self):
        wp.launch(_nesterov_reset, dim=self.state.shape[1], inputs=[self.state], device=self.state.device)
        for x, x_prev in zip(self.iterates, self.previous, strict=True):
            wp.copy(x_prev, x)

    def extrapolate(self, offset: int):
        """Extrapolate with the momentum of the ``offset``-th iteration since the last restart check.

        The iteration before each check starts from an unextrapolated iterate, so the checked
        residual measures the solver's own fixed-point residual, as without acceleration. An
        ``offset`` of -1 applies the momentum of the iteration before the check, once the check
        has advanced the counter or restarted the momentum.
        """
        self.extrapolate_launch.set_param_at_index(0, offset)
        self.extrapolate_launch.set_param_at_index(1, 0.0 if offset == _NESTEROV_RESTART_INTERVAL - 2 else 1.0)
        self.extrapolate_launch.launch()

    def check_restart(self, residual: wp.array2d[float]):
        wp.launch(
            _nesterov_check_restart,
            dim=self.state.shape[1],
            inputs=[residual, _NESTEROV_RESTART_INTERVAL, self.state],
            device=self.state.device,
        )

    def release(self):
        self.state.release()
        for x_prev in self.previous:
            x_prev.release()


def apply_rigidity_operator(rigidity_operator, delta_collider_impulse, collider_velocity, delta_body_qd):
    """Apply collider rigidity feedback to the current collider velocities.

    Computes and applies a velocity correction induced by the rigid coupling
    operator according to the relation::

        delta_body_qd = -IJtm @ delta_collider_impulse
        collider_velocity += J @ delta_body_qd

    where ``(J, IJtm) = rigidity_operator`` are the block-sparse matrices
    returned by ``build_rigidity_operator``.

    Args:
        rigidity_operator: Pair ``(J, IJtm)`` of block-sparse matrices returned
            by ``build_rigidity_operator``.
        delta_collider_impulse: Change in collider impulse to be applied.
        collider_velocity: Current collider velocity vector to be corrected in place.
        delta_body_qd: Change in body velocity to be applied.
    """

    J, IJtm = rigidity_operator
    sp.bsr_mv(IJtm, x=delta_collider_impulse, y=delta_body_qd, alpha=-1.0, beta=0.0)
    sp.bsr_mv(J, x=delta_body_qd, y=collider_velocity, alpha=1.0, beta=1.0)


class _ScopedDisableGC:
    """Context manager to disable automatic garbage collection during graph capture.
    Avoids capturing deallocations of arrays exterior to the capture scope.
    """

    def __enter__(self):
        self.was_enabled = gc.isenabled()
        gc.disable()

    def __exit__(self, exc_type, exc_value, traceback):
        if self.was_enabled:
            gc.enable()


@dataclass
class MomentumData:
    """Per-node momentum quantities used by the rheology solver.

    Attributes:
        inv_volume: Inverse volume (or inverse mass scaling) per velocity
            node, shape ``[node_count]``.
        velocity: Grid velocity DOFs to be updated in place [m/s],
            shape ``[node_count, 3]``.
        velocity_environment_offsets: Velocity-node offsets delimiting
            independent environments, or ``None`` for a shared solve.
        incoming_momentum: Transferred momentum per cell volume before forces,
            including the affine contribution when APIC is enabled.
    """

    inv_volume: wp.array
    velocity: wp.array[wp.vec3]
    velocity_environment_offsets: wp.array[int] | None = None
    incoming_momentum: wp.array[wp.vec3] | None = None


@dataclass
class RheologyData:
    """Strain, compliance, yield, and coloring data for the rheology solve.

    Attributes:
        strain_mat: Strain-to-velocity block-sparse matrix (B).
        transposed_strain_mat: BSR container for B^T, used by the Jacobi
            solver path.
        compliance_mat: Compliance (inverse stiffness) block-sparse matrix.
        strain_node_volume: Volume associated with each strain node [m^3],
            shape ``[strain_count]``.
        yield_params: Yield-surface parameters per strain node,
            shape ``[strain_count]``.
        unilateral_strain_offset: Per-node offset enforcing unilateral
            incompressibility (void/critical fraction),
            shape ``[strain_count]``.
        color_offsets: Coloring offsets for Gauss-Seidel iteration,
            shape ``[num_colors + 1]``.
        color_blocks: Per-color strain-node indices for Gauss-Seidel,
            shape ``[num_colors, max_block_size]``.
        elastic_strain_delta: Output elastic strain increment per strain
            node, shape ``[strain_count, 6]``.
        plastic_strain_delta: Output plastic strain increment per strain
            node, shape ``[strain_count, 6]``.
        stress: In/out stress per strain node (rotated internally),
            shape ``[strain_count, 6]``.
        strain_environment_offsets: Strain-node offsets delimiting independent
            environments, shape ``[environment_count + 1]``. ``None`` for a
            single shared solve.
        include_unconverged_strain: Whether the elastic strain increment
            includes the flow-rule residual of an unconverged solve.
        interval_damping: Projected interval history weights. Diagonal for P0 and particle strain,
            block sparse for P1d.
        plastic_volume_only: Only the trace of the plastic increment is consumed.
        mean_velocity: Mean grid velocity for advection over the step.
        has_compliance: Whether ``compliance_mat`` holds active entries, as a
            host value or as a single-element device flag (nonzero when
            active). During a graph capture, a device flag selects the solver
            variant on the device; otherwise it is read once on the host.
    """

    strain_mat: sp.BsrMatrix
    transposed_strain_mat: sp.BsrMatrix
    compliance_mat: sp.BsrMatrix
    strain_node_volume: wp.array[float]
    yield_params: wp.array[YieldParamVec]
    unilateral_strain_offset: wp.array[float]

    color_offsets: wp.array[int]
    color_blocks: wp.array2d[int]

    elastic_strain_delta: wp.array[vec6]
    plastic_strain_delta: wp.array[vec6]
    stress: wp.array[vec6]
    strain_environment_offsets: wp.array[int] | None = None

    has_viscosity: bool = False
    has_dilatancy: bool = False
    strain_velocity_node_count: int = -1
    strain_nodes_per_cell: int = 0
    include_unconverged_strain: bool = False
    has_compliance: bool | wp.array[wp.int32] = True
    interval_damping: wp.array[float] | sp.BsrMatrix | None = None
    mean_velocity: wp.array[wp.vec3] | None = None
    plastic_volume_only: bool = False


@dataclass
class CollisionData:
    """Collider contact data consumed by the rheology solver.

    Attributes:
        collider_mat: Block-sparse matrix mapping velocity nodes to
            collider DOFs.
        transposed_collider_mat: Transpose of ``collider_mat``.
        collider_friction: Per-node friction coefficients; negative values
            disable contact at that node, shape ``[node_count]``.
        collider_adhesion: Per-node adhesion coefficients [N s / V0],
            shape ``[node_count]``.
        collider_normals: Per-node contact normals,
            shape ``[node_count, 3]``.
        collider_velocities: Per-node collider rigid-body velocities [m/s],
            shape ``[node_count, 3]``.
        rigidity_operator: Optional pair of BSR matrices coupling velocity
            nodes to collider DOFs. ``None`` when unused.
        collider_impulse: In/out stored collider impulses for warm-starting
            [N s / V0], shape ``[node_count, 3]``.
        has_colliders: True when at least one collider mesh is present in the
            scene; used to reject linear-only solvers that do not support
            contact.
        collider_environment_offsets: Collider-node offsets delimiting
            independent environments, or ``None`` for a shared solve.
    """

    collider_mat: sp.BsrMatrix
    transposed_collider_mat: sp.BsrMatrix
    collider_friction: wp.array[float]
    collider_adhesion: wp.array[float]
    collider_normals: wp.array[wp.vec3]
    collider_velocities: wp.array[wp.vec3]
    rigidity_operator: tuple[sp.BsrMatrix, sp.BsrMatrix] | None
    collider_impulse: wp.array[wp.vec3]
    has_colliders: bool = False
    colored_cell_offsets: wp.array[int] | None = None
    colored_cell_rows: wp.array[int] | None = None
    colored_velocity_nodes_per_cell: int = 0
    collider_environment_offsets: wp.array[int] | None = None


class _DelassusOperator:
    def __init__(
        self,
        rheology: RheologyData,
        momentum: MomentumData,
        delassus_scale: wp.array,
        temporary_store: fem.TemporaryStore | None = None,
    ):
        self.rheology = rheology
        self.momentum = momentum
        # Per-environment inertial scale [1/Pa] of the proximal regularization
        self.delassus_scale = delassus_scale

        self.delassus_rotation = fem.borrow_temporary(temporary_store, shape=self.size, dtype=mat55)
        self.delassus_diagonal = fem.borrow_temporary(temporary_store, shape=self.size, dtype=vec6)

        self._computed = False
        self._split_mass = False
        self._mass_multiplicity_used = False
        self._majorize = False

        self._has_strain_mat_transpose = False

        self.preprocess_stress_and_strain()

    def compute_diagonal_factorization(
        self,
        split_mass: bool = False,
        strain_batch: wp.array | None = None,
        mass_multiplicity: wp.array | None = None,
        majorize: bool = False,
    ):
        """Compute or recompute the Delassus diagonal eigendecomposition.

        Args:
            split_mass: If ``True`` and no *mass_multiplicity* is provided,
                compute per-velocity-node multiplicity from the transposed
                strain matrix (standard Jacobi mass splitting with n_batches=1).
            strain_batch: Per-strain-node batch assignment
                (int array, length n_strain).  Required when
                *mass_multiplicity* is provided.
            mass_multiplicity: Pre-computed per-batch per-velocity-node
                multiplicity (float 2D array, shape ``[n_batches, n_vel]``).
                Overrides *split_mass* when provided.
            majorize: Bound spherical/deviatoric coupling for nonlinear updates.
        """
        if (
            mass_multiplicity is None
            and self._computed
            and not self._mass_multiplicity_used
            and self._split_mass == split_mass
            and self._majorize == majorize
        ):
            return

        device = self.momentum.velocity.device

        if mass_multiplicity is not None:
            # Caller-provided multiplicity (batched mode)
            batch_map = strain_batch
            mult = mass_multiplicity
        elif split_mass:
            # Jacobi: n_batches=1, all strain nodes in batch 0
            self.require_strain_mat_transpose()
            n_vel = self.momentum.velocity.shape[0]
            batch_map = wp.zeros(shape=(self.size,), dtype=int, device=device)  # all zeros = batch 0
            mult = wp.zeros(shape=(1, n_vel), dtype=float, device=device)
            wp.launch(
                kernel=compute_vel_node_multiplicity,
                dim=n_vel,
                inputs=[
                    self.rheology.transposed_strain_mat.offsets,
                    self.rheology.transposed_strain_mat.columns,
                    batch_map,
                    1,
                ],
                outputs=[mult],
            )
        else:
            # GS mode: empty arrays → multiplicity of 1
            batch_map = wp.zeros(shape=(0,), dtype=int, device=device)
            mult = wp.zeros(shape=(0, 0), dtype=float, device=device)

        strain_mat_values = self.rheology.strain_mat.values.view(dtype=mat13)
        wp.launch(
            kernel=compute_delassus_diagonal,
            dim=self.size,
            inputs=[
                self.rheology.strain_mat.offsets,
                self.rheology.strain_mat.columns,
                strain_mat_values,
                self.momentum.inv_volume,
                self.rheology.compliance_mat.offsets,
                self.rheology.compliance_mat.columns,
                self.rheology.compliance_mat.row_counts,
                self.rheology.compliance_mat.values,
                batch_map,
                mult,
                majorize,
                self.delassus_scale,
                self.rheology.strain_environment_offsets,
            ],
            outputs=[
                self.delassus_rotation,
                self.delassus_diagonal,
            ],
        )

        self._computed = True
        self._split_mass = split_mass
        self._mass_multiplicity_used = mass_multiplicity is not None
        self._majorize = majorize

    def require_strain_mat_transpose(self):
        if not self._has_strain_mat_transpose:
            sp.bsr_set_transpose(dest=self.rheology.transposed_strain_mat, src=self.rheology.strain_mat)
            self._has_strain_mat_transpose = True

    def preprocess_stress_and_strain(self):
        # Project initial stress on yield surface
        wp.launch(
            kernel=preprocess_stress_and_strain,
            dim=self.size,
            inputs=[
                self.rheology.unilateral_strain_offset,
                self.rheology.elastic_strain_delta,
                self.rheology.stress,
                self.rheology.yield_params,
            ],
        )

    @property
    def size(self):
        return self.rheology.stress.shape[0]

    def release(self):
        self.delassus_rotation.release()
        self.delassus_diagonal.release()

    def apply_stress_delta(self, stress_delta: wp.array[vec6], velocity: wp.array[wp.vec3], record_cmd: bool = False):
        return wp.launch(
            kernel=apply_stress_delta_jacobi,
            dim=self.momentum.velocity.shape[0],
            inputs=[
                self.rheology.transposed_strain_mat.offsets,
                self.rheology.transposed_strain_mat.columns,
                self.rheology.transposed_strain_mat.values.view(dtype=mat13),
                self.momentum.inv_volume,
                stress_delta,
            ],
            outputs=[velocity],
            record_cmd=record_cmd,
        )

    def apply_velocity_delta(
        self,
        velocity_delta: wp.array[wp.vec3],
        strain_prev: wp.array[vec6],
        strain: wp.array[vec6],
        alpha: float = 1.0,
        beta: float = 1.0,
        record_cmd: bool = False,
    ):
        return wp.launch(
            kernel=apply_velocity_delta,
            dim=self.size,
            inputs=[
                alpha,
                beta,
                self.rheology.strain_mat.offsets,
                self.rheology.strain_mat.columns,
                self.rheology.strain_mat.values.view(dtype=mat13),
                velocity_delta,
                strain_prev,
            ],
            outputs=[
                strain,
            ],
            record_cmd=record_cmd,
        )

    def postprocess_stress_and_strain(self, *, totals=None, elastic_out=None, record_cmd=False):
        r = self.rheology
        size = self.size
        if totals is not None:
            size = max(1, size, len(self.momentum.velocity), len(totals.impulse) if totals.impulse is not None else 0)
        return wp.launch(
            kernel=postprocess_stress_and_strain,
            record_cmd=record_cmd,
            dim=size,
            inputs=[
                r.compliance_mat.offsets,
                r.compliance_mat.columns,
                r.compliance_mat.row_counts,
                r.compliance_mat.values,
                r.strain_mat.offsets,
                r.strain_mat.columns,
                r.strain_mat.values.view(dtype=mat13),
                self.delassus_diagonal,
                self.delassus_rotation,
                r.unilateral_strain_offset,
                r.yield_params,
                r.strain_node_volume,
                r.elastic_strain_delta,
                r.stress,
                self.momentum.velocity,
                r.include_unconverged_strain,
                IntervalTotals() if totals is None else totals,
            ],
            outputs=[
                r.elastic_strain_delta if elastic_out is None else elastic_out,
                r.plastic_strain_delta,
            ],
        )


class _RheologySolver:
    def __init__(
        self,
        delassus_operator: _DelassusOperator,
        split_mass: bool,
        temporary_store: fem.TemporaryStore | None = None,
        skip_factorization: bool = False,
        compliance_variants: tuple[bool, ...] = (True,),
        environment_gates: _EnvironmentGates | None = None,
    ):
        self.delassus_operator = delassus_operator
        self.momentum = delassus_operator.momentum
        self.rheology = delassus_operator.rheology
        self.device = self.momentum.velocity.device
        self.environment_gates = environment_gates if environment_gates is not None else _EnvironmentGates(self.device)

        # Kernel variants recorded for the solve; ``use_compliance`` selects the one ``solve`` launches.
        self._compliance_variants = compliance_variants
        self.use_compliance = compliance_variants[-1]

        self.delta_stress = fem.borrow_temporary_like(self.rheology.stress, temporary_store)
        # Colored solvers only write active strain nodes; the residual reads every entry.
        self.delta_stress.zero_()
        self.strain_residual = fem.borrow_temporary(
            temporary_store, shape=(self.size,), dtype=float, device=self.device
        )
        self.strain_residual.zero_()

        if not skip_factorization:
            self.delassus_operator.compute_diagonal_factorization(split_mass, majorize=True)

        self._evaluate_strain_residual_launch = wp.launch(
            kernel=evaluate_strain_residual,
            dim=self.size,
            inputs=[
                self.delta_stress,
                self.delassus_operator.delassus_diagonal,
                self.delassus_operator.delassus_rotation,
            ],
            outputs=[
                self.strain_residual,
            ],
            record_cmd=True,
        )

        # Utility to compute the squared norm of the residual
        self._residual_squared_norm_computer = ArraySquaredNorm(
            max_length=self.size,
            batch_offsets=self.rheology.strain_environment_offsets,
            device=self.device,
            temporary_store=temporary_store,
        )

    @property
    def size(self):
        return self.rheology.stress.shape[0]

    def eval_residual(self):
        self._evaluate_strain_residual_launch.launch()
        return self._residual_squared_norm_computer.compute_squared_norm(self.strain_residual)

    def _prepare_strain_rows_soa(self, temporary_store, max_entries):
        """Build shared flat cell ordering and entry-major strain matrices."""
        n_total = self.size
        # color_blocks.shape[1] is pre-allocated capacity; the actual valid
        # block count is color_offsets[-1], read on device to avoid sync.
        num_blocks_capacity = self.rheology.color_blocks.shape[1]

        # Flat offsets: prefix sum over color-block sizes (fully written by kernel)
        self._block_flat_offsets = fem.borrow_temporary(
            temporary_store, shape=(num_blocks_capacity + 1,), dtype=int, device=self.device
        )
        block_flat_offsets = self._block_flat_offsets
        wp.launch(
            kernel=build_flat_offsets,
            dim=1,
            inputs=[self.rheology.color_blocks, self.rheology.color_offsets],
            outputs=[block_flat_offsets],
            device=self.device,
        )

        # Flat color offsets (fully written by kernel)
        self._flat_color_offsets = fem.borrow_temporary(
            temporary_store, shape=(self.color_count + 1,), dtype=int, device=self.device
        )
        wp.launch(
            kernel=build_flat_color_offsets,
            dim=self.color_count + 1,
            inputs=[self.rheology.color_offsets, block_flat_offsets],
            outputs=[self._flat_color_offsets],
            device=self.device,
        )

        # Expand color blocks into flat constraint IDs (kernel writes the colored prefix)
        self._flat_constraint_ids = fem.borrow_temporary(
            temporary_store, shape=(n_total,), dtype=int, device=self.device
        )
        wp.launch(
            kernel=expand_flat_ids,
            dim=num_blocks_capacity,
            inputs=[self.rheology.color_blocks, self.rheology.color_offsets, block_flat_offsets],
            outputs=[self._flat_constraint_ids],
            device=self.device,
        )

        # Reorder strain matrix into entry-major SoA.
        # cols/vals are zero-padded: excess entries must be zero so the
        # statically-unrolled gather loop contributes nothing for them.
        self._reordered_n_entries = fem.borrow_temporary(
            temporary_store, shape=(n_total,), dtype=int, device=self.device
        )
        self._reordered_cols = fem.borrow_temporary(
            temporary_store, shape=(max_entries, n_total), dtype=int, device=self.device
        )
        self._reordered_cols.zero_()
        self._reordered_vals_x = fem.borrow_temporary(
            temporary_store, shape=(max_entries, n_total), dtype=float, device=self.device
        )
        self._reordered_vals_x.zero_()
        self._reordered_vals_y = fem.borrow_temporary(
            temporary_store, shape=(max_entries, n_total), dtype=float, device=self.device
        )
        self._reordered_vals_y.zero_()
        self._reordered_vals_z = fem.borrow_temporary(
            temporary_store, shape=(max_entries, n_total), dtype=float, device=self.device
        )
        self._reordered_vals_z.zero_()
        wp.launch(
            kernel=reorder_strain_mat,
            dim=n_total,
            inputs=[
                self._flat_color_offsets,
                self._flat_constraint_ids,
                self.rheology.strain_mat.offsets,
                self.rheology.strain_mat.columns,
                self.rheology.strain_mat.values.view(dtype=mat13),
                self._reordered_cols,
                self._reordered_vals_x,
                self._reordered_vals_y,
                self._reordered_vals_z,
                self._reordered_n_entries,
            ],
            device=self.device,
        )
        return self._strain_rows_soa(block_flat_offsets)

    def _strain_rows_soa(self, block_offsets):
        rows = StrainMatrixRowsSoA()
        rows.node_indices = self._flat_constraint_ids
        rows.entry_count = self._reordered_n_entries
        rows.columns = self._reordered_cols
        rows.values_x = self._reordered_vals_x
        rows.values_y = self._reordered_vals_y
        rows.values_z = self._reordered_vals_z
        rows.block_offsets = block_offsets
        return rows

    def _release_strain_rows_soa(self):
        self._block_flat_offsets.release()
        self._flat_color_offsets.release()
        self._flat_constraint_ids.release()
        self._reordered_n_entries.release()
        self._reordered_cols.release()
        self._reordered_vals_x.release()
        self._reordered_vals_y.release()
        self._reordered_vals_z.release()

    def _gs_launch_dimensions(self, colors_per_batch=1, row_count=None):
        block_count = self.device.sm_count * 2 if self.device.is_cuda else 1
        block_dim = 64
        if self.device.is_cuda:
            if row_count is not None:
                capacity = row_count
            else:
                capacity = self.rheology.color_blocks.shape[1]
                if self.rheology.strain_nodes_per_cell > 0:
                    capacity = math.ceil(capacity / self.rheology.strain_nodes_per_cell)
            groups = math.ceil(self.color_count / colors_per_batch)
            threads = max(1, math.ceil(capacity / (groups * block_count)))
            block_dim = min(64, 1 << (threads - 1).bit_length())
        return block_count * block_dim, block_dim, block_count

    def _make_gs_solve_launch(
        self,
        rows,
        launch_dim,
        block_dim,
        block_count,
        *,
        soa=False,
        colors_per_batch=1,
        batched=False,
        contacts: ColoredContacts | None = None,
        contact_nodes: int = 0,
    ) -> dict[bool, wp.Launch]:
        return {
            has_compliance: self._make_gs_solve_variant_launch(
                rows,
                launch_dim,
                block_dim,
                block_count,
                has_compliance=has_compliance,
                soa=soa,
                colors_per_batch=colors_per_batch,
                batched=batched,
                contacts=contacts,
                contact_nodes=contact_nodes,
            )
            for has_compliance in self._compliance_variants
        }

    def _make_gs_solve_variant_launch(
        self,
        rows,
        launch_dim,
        block_dim,
        block_count,
        *,
        has_compliance: bool,
        soa: bool,
        colors_per_batch: int,
        batched: bool,
        contacts: ColoredContacts | None,
        contact_nodes: int,
    ) -> wp.Launch:
        kernel = make_gs_solve_kernel(
            has_viscosity=self.rheology.has_viscosity,
            has_dilatancy=self.rheology.has_dilatancy,
            has_compliance_mat=has_compliance,
            strain_velocity_node_count=self.rheology.strain_velocity_node_count,
            strain_nodes_per_cell=self.rheology.strain_nodes_per_cell,
            max_entries=rows.columns.shape[0] if soa else self.rheology.strain_velocity_node_count,
            soa=soa,
            batched=batched,
            colored_contact_nodes=contact_nodes if contacts is not None else 0,
        )
        return wp.launch(
            kernel,
            dim=launch_dim,
            inputs=[
                0,
                launch_dim,
                self.rheology.color_offsets,
                self.rheology.color_blocks,
                rows,
                colors_per_batch,
                self.environment_gates.strain,
                self.rheology.yield_params,
                self.rheology.strain_node_volume,
                self.rheology.compliance_mat.offsets,
                self.rheology.compliance_mat.columns,
                self.rheology.compliance_mat.row_counts,
                self.rheology.compliance_mat.values,
                self.delassus_operator.delassus_diagonal,
                self.delassus_operator.delassus_rotation,
                self.momentum.inv_volume,
                self.rheology.elastic_strain_delta,
            ],
            outputs=[
                self.momentum.velocity,
                self.rheology.stress,
                self.delta_stress,
                contacts if contacts is not None else ColoredContacts(),
            ],
            block_dim=block_dim,
            max_blocks=block_count,
            record_cmd=True,
        )

    def release(self):
        self.delta_stress.release()
        self.strain_residual.release()
        self._residual_squared_norm_computer.release()


class _GaussSeidelSolver(_RheologySolver):
    def __init__(
        self,
        delassus_operator: _DelassusOperator,
        temporary_store: fem.TemporaryStore | None = None,
        contact_solver: _SubgridContactSolver | None = None,
        compliance_variants: tuple[bool, ...] = (True,),
        environment_gates: _EnvironmentGates | None = None,
    ) -> None:
        super().__init__(
            delassus_operator,
            split_mass=False,
            temporary_store=temporary_store,
            compliance_variants=compliance_variants,
            environment_gates=environment_gates,
        )

        self.color_count = self.rheology.color_offsets.shape[0] - 1

        color_launch_dim, color_block_dim, color_block_count = self._gs_launch_dimensions()

        self.apply_stress_launch = wp.launch(
            kernel=apply_stress_gs,
            dim=color_launch_dim,
            inputs=[
                0,  # color
                color_launch_dim,
                self.rheology.color_offsets,
                self.rheology.color_blocks,
                self.rheology.strain_mat.offsets,
                self.rheology.strain_mat.columns,
                self.rheology.strain_mat.values.view(dtype=mat13),
                self.momentum.inv_volume,
                self.rheology.stress,
            ],
            outputs=[
                self.momentum.velocity,
            ],
            block_dim=color_block_dim,
            max_blocks=color_block_count,
            record_cmd=True,
        )

        self.contact_solver = contact_solver
        self.contacts = None
        self.contact_nodes = 0
        if contact_solver is not None:
            c = contact_solver.collision
            self.contacts = ColoredContacts()
            self.contacts.cell_offsets = c.colored_cell_offsets
            self.contacts.cell_rows = c.colored_cell_rows
            self.contacts.offsets = c.collider_mat.offsets
            self.contacts.columns = c.collider_mat.columns
            self.contacts.values = c.collider_mat.values
            self.contacts.friction = c.collider_friction
            self.contacts.adhesion = c.collider_adhesion
            self.contacts.normal = c.collider_normals
            self.contacts.diagonal = contact_solver.collider_delassus_diagonal
            self.contacts.boundary_velocity = c.collider_velocities
            self.contacts.impulse = c.collider_impulse
            self.contacts.delta_impulse = contact_solver.delta_impulse
            self.contact_nodes = c.colored_velocity_nodes_per_cell
        self.solve_local_launches = self._make_solve_launch(
            temporary_store, color_launch_dim, color_block_dim, color_block_count
        )

    def _make_solve_launch(self, temporary_store, launch_dim, block_dim, block_count):
        rows = StrainMatrixRows()
        rows.offsets = self.rheology.strain_mat.offsets
        rows.columns = self.rheology.strain_mat.columns
        rows.values = self.rheology.strain_mat.values.view(dtype=mat13)
        return self._make_gs_solve_launch(
            rows, launch_dim, block_dim, block_count, contacts=self.contacts, contact_nodes=self.contact_nodes
        )

    @property
    def name(self):
        return "Gauss-Seidel"

    @property
    def solve_granularity(self):
        return 25

    def apply_initial_guess(self):
        for color in range(self.color_count):
            self.apply_stress_launch.set_param_at_index(0, color)
            self.apply_stress_launch.launch()

    def solve(self):
        if self.contact_solver is not None and self.contact_solver.collision.rigidity_operator is not None:
            # Rows outside the active boundary cells must contribute no feedback.
            self.contact_solver.delta_impulse.zero_()
        solve_local_launch = self.solve_local_launches[self.use_compliance]
        for color in range(self.color_count):
            solve_local_launch.set_param_at_index(0, color)
            solve_local_launch.launch()
        if self.contact_solver is not None:
            self.contact_solver.apply_rigidity_operator()


class _ReorderedGaussSeidelSolver(_GaussSeidelSolver):
    """Use entry-major SoA strain rows with the same colored GS/contact sweep."""

    def _make_solve_launch(self, temporary_store, launch_dim, block_dim, block_count):
        svnc = self.rheology.strain_velocity_node_count
        max_entries = svnc if svnc > 0 else self.color_count
        rows = self._prepare_strain_rows_soa(temporary_store, max_entries)
        return self._make_gs_solve_launch(
            rows,
            launch_dim,
            block_dim,
            block_count,
            soa=True,
            contacts=self.contacts,
            contact_nodes=self.contact_nodes,
        )

    @property
    def name(self):
        return "Gauss-Seidel (reordered)"

    def release(self):
        super().release()
        self._release_strain_rows_soa()


class _BatchedGaussSeidelSolver(_RheologySolver):
    """Batched GS-Jacobi solver with batch grouping.

    Merges the original colors into fewer batches.  Within each
    batch, constraints are solved in parallel (Jacobi-like) with a
    mass-split Delassus diagonal and atomic velocity scatter.  Between
    batches, GS ordering applies.
    """

    def __init__(
        self,
        delassus_operator: _DelassusOperator,
        temporary_store: fem.TemporaryStore | None = None,
        n_batches: int | None = None,
        compliance_variants: tuple[bool, ...] = (True,),
        environment_gates: _EnvironmentGates | None = None,
    ) -> None:
        # split_mass=False, skip_factorization=True — we compute the diagonal ourselves
        # with per-batch mass splitting after building the batch structures below
        super().__init__(
            delassus_operator,
            split_mass=False,
            temporary_store=temporary_store,
            skip_factorization=True,
            compliance_variants=compliance_variants,
            environment_gates=environment_gates,
        )

        self.color_count = self.rheology.color_offsets.shape[0] - 1
        self.n_batches, self.colors_per_batch = _resolve_batched_gs_batching(self.color_count, n_batches)

        # ── Determine max_entries ────────────────────────────────────────

        svnc = self.rheology.strain_velocity_node_count
        if svnc > 0:
            max_entries = svnc
        else:
            max_entries = self.color_count

        rows = self._prepare_strain_rows_soa(temporary_store, max_entries)
        n_total = self.size

        # ── Build per-batch mass-split Delassus diagonal ───────────

        # Step 1: strain → batch mapping
        self._strain_batch = fem.borrow_temporary(temporary_store, shape=(n_total,), dtype=int, device=self.device)
        self._strain_batch.fill_(-1)
        wp.launch(
            kernel=build_strain_to_batch,
            dim=n_total,
            inputs=[self._flat_color_offsets, self._flat_constraint_ids, self.colors_per_batch, self.n_batches],
            outputs=[self._strain_batch],
            device=self.device,
        )

        # Step 2: per-velocity-node per-batch sharing counts (accumulator: must be zero)
        self.delassus_operator.require_strain_mat_transpose()
        n_vel = self.momentum.velocity.shape[0]
        batch_sharing = fem.borrow_temporary(
            temporary_store, shape=(self.n_batches, n_vel), dtype=float, device=self.device
        )
        batch_sharing.zero_()
        wp.launch(
            kernel=compute_vel_node_multiplicity,
            dim=n_vel,
            inputs=[
                self.rheology.transposed_strain_mat.offsets,
                self.rheology.transposed_strain_mat.columns,
                self._strain_batch,
                self.n_batches,
            ],
            outputs=[batch_sharing],
            device=self.device,
        )

        # Step 3: compute Delassus diagonal with per-batch mass splitting
        self.delassus_operator.compute_diagonal_factorization(
            strain_batch=self._strain_batch,
            mass_multiplicity=batch_sharing,
            majorize=True,
        )

        # ── Launch config ────────────────────────────────────────────────

        color_launch_dim, color_block_dim, color_block_count = self._gs_launch_dimensions(
            self.colors_per_batch, row_count=n_total
        )

        # (apply_stress_launch is set up after the per-batch transposed matrices)

        self._solve_launches = self._make_gs_solve_launch(
            rows,
            color_launch_dim,
            color_block_dim,
            color_block_count,
            soa=True,
            colors_per_batch=self.colors_per_batch,
            batched=True,
        )
        self._commit_launches = []
        if True in self._compliance_variants:
            for bi in range(self.n_batches):
                self._commit_launches.append(
                    wp.launch(
                        kernel=commit_batched_stress,
                        dim=color_launch_dim,
                        inputs=[
                            bi,
                            color_launch_dim,
                            self._flat_color_offsets,
                            self.colors_per_batch,
                            self._flat_constraint_ids,
                            self.delta_stress,
                        ],
                        outputs=[self.rheology.stress],
                        block_dim=color_block_dim,
                        max_blocks=color_block_count,
                        record_cmd=True,
                    )
                )
        # ── Precompute per-batch transposed matrices (all on device) ─

        n_vel = self.momentum.velocity.shape[0]
        t_mat = self.rheology.transposed_strain_mat
        total_nnz = t_mat.nnz  # total entries across all batches

        # Step 1: count entries per (batch, velocity-node) (accumulator: must be zero)
        batch_counts = fem.borrow_temporary(
            temporary_store, shape=(self.n_batches, n_vel), dtype=int, device=self.device
        )
        batch_counts.zero_()
        wp.launch(
            kernel=build_batch_transpose_offsets,
            dim=n_vel,
            inputs=[t_mat.offsets, t_mat.columns, self._strain_batch, self.n_batches],
            outputs=[batch_counts],
            device=self.device,
        )

        # Step 2: per-row exclusive prefix scan (local offsets per batch; fully written)
        batch_local_offsets = fem.borrow_temporary(
            temporary_store, shape=(self.n_batches, n_vel), dtype=int, device=self.device
        )
        for bi in range(self.n_batches):
            wp.utils.array_scan(batch_counts[bi], batch_local_offsets[bi], inclusive=False)

        # Step 3: compute per-batch base offsets (single-threaded kernel; fully written)
        sc_bases = fem.borrow_temporary(temporary_store, shape=(self.n_batches,), dtype=int, device=self.device)
        wp.launch(
            kernel=compute_batch_base_offsets,
            dim=1,
            inputs=[batch_counts, batch_local_offsets],
            outputs=[sc_bases],
            device=self.device,
        )

        # Step 4: globalize local offsets → _batch_global_offsets[n_batches, n_vel+1]
        self._batch_global_offsets = fem.borrow_temporary(
            temporary_store, shape=(self.n_batches, n_vel + 1), dtype=int, device=self.device
        )
        wp.launch(
            kernel=globalize_batch_offsets,
            dim=n_vel,
            inputs=[batch_counts, batch_local_offsets, sc_bases],
            outputs=[self._batch_global_offsets],
            device=self.device,
        )

        # Step 5: allocate flat arrays and fill all SCs in one pass
        self._batch_columns = fem.borrow_temporary(temporary_store, shape=(total_nnz,), dtype=int, device=self.device)
        self._batch_values = fem.borrow_temporary(temporary_store, shape=(total_nnz,), dtype=mat13, device=self.device)
        batch_write_cursors = fem.borrow_temporary(
            temporary_store, shape=(self.n_batches, n_vel + 1), dtype=int, device=self.device
        )
        wp.copy(dest=batch_write_cursors, src=self._batch_global_offsets)
        wp.launch(
            kernel=fill_batch_transpose,
            dim=n_vel,
            inputs=[
                t_mat.offsets,
                t_mat.columns,
                t_mat.values.view(dtype=mat13),
                self._strain_batch,
                batch_write_cursors,
            ],
            outputs=[self._batch_columns, self._batch_values],
            device=self.device,
        )
        batch_write_cursors.release()

        # Phase 2: scatter launches (one recorded launch per batch)
        # Each batch uses its row of batch_global_offsets as CSR offsets into
        # the shared flat columns/values arrays.
        self._scatter_launches = []
        self._initial_guess_launches = []
        for bi in range(self.n_batches):
            scatter_inputs = [
                self._batch_global_offsets[bi],
                self._batch_columns,
                self._batch_values,
                self.momentum.inv_volume,
            ]
            self._scatter_launches.append(
                wp.launch(
                    kernel=batched_scatter,
                    dim=n_vel,
                    inputs=[*scatter_inputs, self.delta_stress],
                    outputs=[self.momentum.velocity],
                    record_cmd=True,
                )
            )
            # Initial guess: same scatter but reads stress instead of delta_stress
            self._initial_guess_launches.append(
                wp.launch(
                    kernel=batched_scatter,
                    dim=n_vel,
                    inputs=[*scatter_inputs, self.rheology.stress],
                    outputs=[self.momentum.velocity],
                    record_cmd=True,
                )
            )

    @property
    def name(self):
        return "Gauss-Seidel (batched)"

    @property
    def solve_granularity(self):
        return 25

    def apply_initial_guess(self):
        for bi in range(self.n_batches):
            self._initial_guess_launches[bi].launch()

    def solve(self):
        solve_launch = self._solve_launches[self.use_compliance]
        for bi in range(self.n_batches):
            solve_launch.set_param_at_index(0, bi)
            solve_launch.launch()
            if self.use_compliance:
                self._commit_launches[bi].launch()
            self._scatter_launches[bi].launch()

    def release(self):
        super().release()
        self._release_strain_rows_soa()
        self._strain_batch.release()
        self._batch_global_offsets.release()
        self._batch_columns.release()
        self._batch_values.release()


class _JacobiSolver(_RheologySolver):
    def __init__(
        self,
        delassus_operator: _DelassusOperator,
        temporary_store: fem.TemporaryStore | None = None,
        compliance_variants: tuple[bool, ...] = (True,),
        environment_gates: _EnvironmentGates | None = None,
    ) -> None:
        super().__init__(
            delassus_operator,
            split_mass=True,
            temporary_store=temporary_store,
            compliance_variants=compliance_variants,
            environment_gates=environment_gates,
        )

        self.apply_stress_launch = self.delassus_operator.apply_stress_delta(
            self.delta_stress,
            self.momentum.velocity,
            record_cmd=True,
        )

        self.solve_local_launches = {
            has_compliance: self._make_jacobi_solve_launch(has_compliance) for has_compliance in compliance_variants
        }

    def _make_jacobi_solve_launch(self, has_compliance: bool) -> wp.Launch:
        jacobi_kernel = make_jacobi_solve_kernel(
            has_viscosity=self.rheology.has_viscosity,
            has_dilatancy=self.rheology.has_dilatancy,
            has_compliance_mat=has_compliance,
            strain_velocity_node_count=self.rheology.strain_velocity_node_count,
        )
        return wp.launch(
            kernel=jacobi_kernel,
            dim=self.size,
            inputs=[
                self.environment_gates.strain,
                self.rheology.yield_params,
                self.rheology.strain_node_volume,
                self.rheology.compliance_mat.offsets,
                self.rheology.compliance_mat.columns,
                self.rheology.compliance_mat.row_counts,
                self.rheology.compliance_mat.values,
                self.rheology.strain_mat.offsets,
                self.rheology.strain_mat.columns,
                self.rheology.strain_mat.values.view(dtype=mat13),
                self.delassus_operator.delassus_diagonal,
                self.delassus_operator.delassus_rotation,
                self.rheology.elastic_strain_delta,
                self.momentum.velocity,
                self.rheology.stress,
            ],
            outputs=[
                self.delta_stress,
            ],
            record_cmd=True,
        )

    @property
    def name(self):
        return "Jacobi"

    @property
    def solve_granularity(self):
        return 50

    def apply_initial_guess(self):
        # Apply initial guess
        self.delta_stress.assign(self.rheology.stress)
        self.apply_stress_launch.launch()

    def solve(self):
        self.solve_local_launches[self.use_compliance].launch()
        # Add jacobi delta
        self.apply_stress_launch.launch()
        array_axpy(x=self.delta_stress, y=self.rheology.stress, alpha=1.0, beta=1.0)


_ITERATIVE_LINEAR_SOLVERS = {
    "cg": cg,
    "conjugate-gradient": cg,
    "cr": cr,
    "conjugate-residual": cr,
    "gmres": gmres,
    "generalized-minimal-residual": gmres,
}

# Warp 1.20 renamed `use_cuda_graph` to `use_graph`; remove once Newton requires Warp 1.20.
_USE_GRAPH_KWARG = "use_graph" if "use_graph" in inspect.signature(cg).parameters else "use_cuda_graph"

_RHEOLOGY_SOLVERS = {
    "tgs": _GaussSeidelSolver,
    "igs": _GaussSeidelSolver,
    "gauss-seidel": _GaussSeidelSolver,
    "gauss-seidel-soa": _ReorderedGaussSeidelSolver,
    "gauss-seidel-batched": _BatchedGaussSeidelSolver,
    "jacobi": _JacobiSolver,
    # short aliases
    "gs": _GaussSeidelSolver,
    "gs-soa": _ReorderedGaussSeidelSolver,
    "gs-batched": _BatchedGaussSeidelSolver,
}


def _resolve_batched_gs_batching(color_count: int, n_batches: int | None) -> tuple[int, int]:
    """Resolve batch count and colors per batch for batched Gauss-Seidel."""
    if color_count <= 0:
        raise ValueError("Batched Gauss-Seidel requires at least one color.")

    if n_batches is None:
        n_batches = 9 if color_count == 27 else 16

    if n_batches <= 0:
        raise ValueError(f"Batched Gauss-Seidel requires a positive batch count, got {n_batches}.")

    n_batches = min(n_batches, color_count)
    if color_count % n_batches != 0:
        raise ValueError(
            "Batched Gauss-Seidel requires the color count to be divisible by the batch count, "
            f"got color_count={color_count} and n_batches={n_batches}."
        )

    return n_batches, color_count // n_batches


class _LinearSolver:
    def __init__(
        self,
        delassus_operator: _DelassusOperator,
        method: str = "cr",
        temporary_store: fem.TemporaryStore | None = None,
    ) -> None:
        self.momentum = delassus_operator.momentum
        self.rheology = delassus_operator.rheology
        self.delassus_operator = delassus_operator
        self._method_name = method
        self._method_fn = _ITERATIVE_LINEAR_SOLVERS[method]

        self.delassus_operator.require_strain_mat_transpose()
        self.delassus_operator.compute_diagonal_factorization(split_mass=False, majorize=False)

        self.delta_velocity = fem.borrow_temporary_like(self.momentum.velocity, temporary_store)

        shape = self.rheology.compliance_mat.shape
        dtype = self.rheology.compliance_mat.dtype
        device = self.rheology.compliance_mat.device

        self._batch_offsets = None
        if self.rheology.strain_environment_offsets is not None:
            strain_environment_offsets = self.rheology.strain_environment_offsets
            self._batch_offsets = fem.borrow_temporary(
                temporary_store,
                shape=strain_environment_offsets.shape,
                dtype=int,
                device=device,
            )
            wp.launch(
                _scale_offsets_kernel,
                dim=strain_environment_offsets.shape[0],
                inputs=[strain_environment_offsets, _STRESS_DOF_COUNT],
                outputs=[self._batch_offsets],
                device=device,
            )

        self.linear_operator = LinearOperator(
            shape=shape,
            dtype=dtype,
            device=device,
            matvec=self._delassus_matvec,
            batch_offsets=self._batch_offsets,
        )
        self.preconditioner = LinearOperator(
            shape=shape,
            dtype=dtype,
            device=device,
            matvec=self._preconditioner_matvec,
            batch_offsets=self._batch_offsets,
        )

    def _delassus_matvec(self, x: wp.array[vec6], y: wp.array[vec6], z: wp.array[vec6], alpha: float, beta: float):
        # dv = B^T x
        self.delta_velocity.zero_()
        self.delassus_operator.apply_stress_delta(x, self.delta_velocity)
        # z = alpha B dv + beta * y
        self.delassus_operator.apply_velocity_delta(self.delta_velocity, y, z, alpha, beta)

        # z += C x
        sp.bsr_mv(self.rheology.compliance_mat, x, z, alpha=alpha, beta=1.0)

    def _preconditioner_matvec(self, x, y, z, alpha, beta):
        wp.launch(
            kernel=jacobi_preconditioner,
            dim=self.delassus_operator.size,
            inputs=[
                self.delassus_operator.delassus_diagonal,
                self.delassus_operator.delassus_rotation,
                x,
                y,
                z,
                alpha,
                beta,
            ],
        )

    def _scale_batched_system(self, tolerance_scales: wp.array[float], inverse: bool):
        environment_offsets = self.rheology.strain_environment_offsets
        block_dim = 256 if self.momentum.velocity.device.is_cuda else 1
        wp.launch(
            _scale_linear_system_by_environment,
            dim=(tolerance_scales.shape[0], block_dim),
            inputs=[
                environment_offsets,
                tolerance_scales,
                inverse,
                self.rheology.plastic_strain_delta,
                self.rheology.stress,
            ],
            block_dim=block_dim,
            device=self.momentum.velocity.device,
        )

    def solve(
        self,
        tol: float,
        tolerance_scale: float | wp.array,
        max_iterations: int,
        use_graph: bool,
        verbose: bool,
    ):
        self.delassus_operator.apply_velocity_delta(
            self.momentum.velocity,
            self.rheology.elastic_strain_delta,
            self.rheology.plastic_strain_delta,
            alpha=-1.0,
            beta=-1.0,
        )

        is_batched = self._batch_offsets is not None
        if is_batched:
            self._scale_batched_system(tolerance_scale, inverse=True)

        try:
            with _ScopedDisableGC():
                end_iter, residual, atol = self._method_fn(
                    A=self.linear_operator,
                    M=self.preconditioner,
                    b=self.rheology.plastic_strain_delta,
                    x=self.rheology.stress,
                    atol=tol if is_batched else tol * tolerance_scale,
                    tol=tol,
                    maxiter=max_iterations,
                    check_every=0 if use_graph else 10,
                    **{_USE_GRAPH_KWARG: use_graph},
                )
        finally:
            if is_batched:
                self._scale_batched_system(tolerance_scale, inverse=False)

        # With graph capture the solver returns end_iter and residual as
        # device arrays so the caller need not synchronize. Read them back only
        # for the verbose report, and never while an outer capture is recording:
        # a device-to-host copy there serializes the capturing stream (CUDA
        # error 906). Batched solves report the largest residual.
        if verbose and not (use_graph and self.momentum.velocity.device.is_capturing):
            if use_graph:
                end_iter = end_iter.numpy()[0]
            residual, _ = _linear_solver_result_norms(residual, atol, use_graph)
            res = residual if is_batched else residual / tolerance_scale
            logger.info("%s terminated after %s iterations with residual %s", self.name, end_iter, res)

    @property
    def name(self):
        return self._method_name.upper()

    def release(self):
        self.delta_velocity.release()
        if self._batch_offsets is not None:
            self._batch_offsets.release()
            self._batch_offsets = None


def _linear_solver_result_norms(residual, atol, use_graph: bool) -> tuple[float, float]:
    if use_graph:
        residual = math.sqrt(float(residual.numpy().max()))
        atol = math.sqrt(float(atol.numpy().max()))
    return residual, atol


class _ContactSolver:
    def __init__(
        self,
        momentum: MomentumData,
        collision: CollisionData,
        temporary_store: fem.TemporaryStore | None = None,
        environment_gates: _EnvironmentGates | None = None,
    ) -> None:
        self.momentum = momentum
        self.collision = collision
        self.environment_gates = (
            environment_gates if environment_gates is not None else _EnvironmentGates(momentum.velocity.device)
        )

        self.delta_impulse = fem.borrow_temporary_like(self.collision.collider_impulse, temporary_store)
        self.collider_inv_mass = fem.borrow_temporary_like(self.collision.collider_friction, temporary_store)

        # Setup rigidity correction
        if self.collision.rigidity_operator is not None:
            J, IJtm = self.collision.rigidity_operator
            self.delta_body_qd = fem.borrow_temporary(temporary_store, shape=J.shape[1], dtype=float)

            wp.launch(
                compute_collider_inv_mass,
                dim=self.collision.collider_impulse.shape[0],
                inputs=[
                    J.offsets,
                    J.columns,
                    J.values,
                    IJtm.offsets,
                    IJtm.columns,
                    IJtm.values,
                ],
                outputs=[
                    self.collider_inv_mass,
                ],
            )

        else:
            self.collider_inv_mass.zero_()

    def release(self):
        self.delta_impulse.release()
        self.collider_inv_mass.release()
        if self.collision.rigidity_operator is not None:
            self.delta_body_qd.release()

    def apply_rigidity_operator(self, impulse=None):
        if self.collision.rigidity_operator is not None:
            apply_rigidity_operator(
                self.collision.rigidity_operator,
                self.delta_impulse if impulse is None else impulse,
                self.collision.collider_velocities,
                self.delta_body_qd,
            )


class _NodalContactSolver(_ContactSolver):
    def __init__(
        self,
        momentum: MomentumData,
        collision: CollisionData,
        temporary_store: fem.TemporaryStore | None = None,
        environment_gates: _EnvironmentGates | None = None,
    ) -> None:
        super().__init__(momentum, collision, temporary_store, environment_gates)

        # define solve operation
        self.solve_collider_launch = wp.launch(
            kernel=solve_nodal_friction,
            dim=self.collision.collider_impulse.shape[0],
            inputs=[
                self.environment_gates.collider,
                self.momentum.inv_volume,
                self.collision.collider_friction,
                self.collision.collider_adhesion,
                self.collision.collider_normals,
                self.collider_inv_mass,
                self.momentum.velocity,
                self.collision.collider_velocities,
                self.collision.collider_impulse,
                self.delta_impulse,
            ],
            record_cmd=True,
        )

    def apply_initial_guess(self):
        # Apply initial impulse guess
        wp.launch(
            kernel=apply_nodal_impulse_warmstart,
            dim=self.collision.collider_impulse.shape[0],
            inputs=[
                self.collision.collider_impulse,
                self.collision.collider_friction,
                self.collision.collider_normals,
                self.collision.collider_adhesion,
                self.momentum.inv_volume,
                self.momentum.velocity,
                self.delta_impulse,
            ],
        )
        self.apply_rigidity_operator()

    def solve(self):
        self.solve_collider_launch.launch()
        self.apply_rigidity_operator()


class _SubgridContactSolver(_ContactSolver):
    def __init__(
        self,
        momentum: MomentumData,
        collision: CollisionData,
        temporary_store: fem.TemporaryStore | None = None,
        environment_gates: _EnvironmentGates | None = None,
    ) -> None:
        super().__init__(momentum, collision, temporary_store, environment_gates)

        self.collider_delassus_diagonal = fem.borrow_temporary_like(self.collider_inv_mass, temporary_store)

        sp.bsr_set_transpose(dest=self.collision.transposed_collider_mat, src=self.collision.collider_mat)

        if self.collision.colored_cell_offsets is not None:
            wp.launch(
                compute_collider_unsplit_diagonal,
                dim=self.collision.collider_impulse.shape[0],
                inputs=[
                    self.collision.collider_mat.offsets,
                    self.collision.collider_mat.columns,
                    self.collision.collider_mat.values,
                    self.momentum.inv_volume,
                    self.collider_inv_mass,
                    self.collider_delassus_diagonal,
                ],
            )
        else:
            wp.launch(
                compute_collider_delassus_diagonal,
                dim=self.collision.collider_impulse.shape[0],
                inputs=[
                    self.collision.collider_mat.offsets,
                    self.collision.collider_mat.columns,
                    self.collision.collider_mat.values,
                    self.collider_inv_mass,
                    self.collision.transposed_collider_mat.offsets,
                    self.momentum.inv_volume,
                ],
                outputs=[
                    self.collider_delassus_diagonal,
                ],
            )

        # define solve operation
        self.apply_collider_impulse_launch = wp.launch(
            apply_subgrid_impulse,
            dim=self.momentum.velocity.shape[0],
            inputs=[
                self.collision.transposed_collider_mat.offsets,
                self.collision.transposed_collider_mat.columns,
                self.collision.transposed_collider_mat.values,
                self.momentum.inv_volume,
                self.delta_impulse,
                self.momentum.velocity,
            ],
            record_cmd=True,
        )

        # Colored contacts are solved inside the strain color sweep.
        self.solve_collider_launch = None
        if self.collision.colored_cell_offsets is None:
            self.solve_collider_launch = wp.launch(
                kernel=solve_subgrid_friction,
                dim=self.collision.collider_impulse.shape[0],
                inputs=[
                    self.environment_gates.collider,
                    self.momentum.velocity,
                    self.collision.collider_mat.offsets,
                    self.collision.collider_mat.columns,
                    self.collision.collider_mat.values,
                    self.collision.collider_friction,
                    self.collision.collider_adhesion,
                    self.collision.collider_normals,
                    self.collider_delassus_diagonal,
                    self.collision.collider_velocities,
                    self.collision.collider_impulse,
                    self.delta_impulse,
                ],
                record_cmd=True,
            )

    def project_initial_guess(self):
        wp.launch(
            apply_subgrid_impulse_warmstart,
            dim=self.delta_impulse.shape[0],
            inputs=[
                self.collision.collider_friction,
                self.collision.collider_normals,
                self.collision.collider_adhesion,
                self.collision.collider_impulse,
                self.delta_impulse,
            ],
        )

    def apply_initial_guess(self):
        self.project_initial_guess()
        self.apply_collider_impulse_launch.launch()
        self.apply_rigidity_operator()

    def solve_material(self):
        self.solve_collider_launch.launch()
        self.apply_collider_impulse_launch.launch()

    def solve(self):
        if self.solve_collider_launch is None:
            return
        self.solve_material()
        self.apply_rigidity_operator()

    def release(self):
        self.collider_delassus_diagonal.release()
        super().release()


def _capture_solver_graph(device, record):
    """Record in an enclosing graph or launch a local graph and keep it alive for the caller."""
    with _ScopedDisableGC():
        if device.is_capturing:
            record()
            return None
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            record()
    wp.capture_launch(capture.graph)
    return capture.graph


_FIXED_SWEEP_SOLVERS = ("tgs", "igs")


def _validate_fixed_sweeps(solvers: tuple[str, ...], count: int) -> None:
    """Accept the same optional linear and Jacobi warm starts as GS."""
    stages = solvers[1:] if solvers[0] in _ITERATIVE_LINEAR_SOLVERS else solvers
    if stages[-1] not in _FIXED_SWEEP_SOLVERS or stages[:-1] not in ((), ("jacobi",)):
        raise ValueError("TGS or IGS must be the final solver after optional linear and Jacobi warm starts.")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 1 <= count <= np.iinfo(np.int32).max:
        raise ValueError("TGS and IGS require a positive 32-bit sweep count.")


@wp.kernel
def _advance_coupled_history(
    offsets: wp.array[int],
    columns: wp.array[int],
    weights: wp.array[float],
    volumes: wp.array[float],
    elastic: wp.array[vec6],
    rhs: wp.array[vec6],
):
    i = wp.tid()
    for k in range(offsets[i], offsets[i + 1]):
        j = columns[k]
        if volumes[j] > 0.0:
            rhs[i] += (weights[k] / volumes[j]) * elastic[j]


def _prepare_intervals(op, contact, gs, count, remaining, predictor):
    r, c = op.rheology, contact.collision
    weights = r.interval_damping
    coupled = isinstance(weights, sp.BsrMatrix)
    rhs = r.elastic_strain_delta
    totals = IntervalTotals()
    totals.remaining = remaining
    totals.fraction = 1.0 / count
    totals.elastic = wp.zeros_like(rhs)
    totals.plastic = wp.zeros_like(rhs)
    totals.stress = wp.zeros_like(r.stress)
    totals.volume_only = r.plastic_volume_only
    if r.mean_velocity is not None:
        totals.velocity = r.mean_velocity
        totals.velocity.zero_()
    if c.has_colliders:
        totals.current_impulse = c.collider_impulse
        totals.impulse = wp.zeros_like(c.collider_impulse)
        rigid = tgs.prepare_rigid_response(contact, remaining, totals.impulse)
    elastic = None
    if coupled:
        elastic = wp.empty_like(rhs)
        history = wp.launch(
            _advance_coupled_history,
            op.size,
            inputs=[weights.offsets, weights.columns, weights.values, r.strain_node_volume, elastic, rhs],
            record_cmd=True,
        )
    else:
        totals.history = weights
    advance = op.postprocess_stress_and_strain(totals=totals, elastic_out=elastic, record_cmd=True)

    def sweep():
        if c.has_colliders:
            contact.project_initial_guess()
        predictor.launch()
        gs.solve()
        if c.has_colliders:
            if rigid:
                rigid()
            contact.solve_material()
        advance.launch()
        if coupled:
            history.launch()

    def finish():
        if c.has_colliders:
            wp.copy(c.collider_impulse, totals.impulse)
            if rigid:
                rigid(final=True)
        wp.copy(r.stress, totals.stress)
        wp.copy(rhs, totals.elastic)
        wp.copy(r.plastic_strain_delta, totals.plastic)

    return sweep, finish


def _run_fixed_sweep_loop(gs, contact, free, full_im, count, use_graph, incremental):
    """Run the same fixed number of sweeps with or without a conditional graph."""
    op = gs.delassus_operator
    remaining = wp.full(1, count, dtype=int)
    wp.launch(tgs.seed, len(full_im), inputs=[full_im, gs.momentum.incoming_momentum, gs.momentum.velocity])
    predictor = tgs.prepare_predictor(op, contact, free if incremental else None)
    if incremental:
        array_axpy(x=gs.momentum.velocity, y=free, alpha=-1.0 / count, beta=1.0 / count)
        sweep, finish = _prepare_intervals(op, contact, gs, count, remaining, predictor)
    else:
        sweep, finish = tgs.prepare_sweeps(op, contact, gs, free, full_im, remaining, predictor)

    def advance(n):
        for _ in range(n):
            sweep()
            if not incremental:
                wp.launch(tgs.next_stage, 1, inputs=[remaining])

    def record():
        # Match the GS graph batch size without rounding up the sweep budget.
        # Run the short batch first so the last full batch ends at zero.
        if count <= _GRAPH_SOLVE_GRANULARITY:
            advance(count)
        else:
            advance(count % _GRAPH_SOLVE_GRANULARITY)
            wp.capture_while(remaining, lambda: advance(_GRAPH_SOLVE_GRANULARITY))

    graph = None
    if use_graph:
        graph = _capture_solver_graph(gs.device, record)
    else:
        # The count is known on the host. Never read the device counter back.
        advance(count)
    finish()
    return graph


def _nonlinear_solver_result_norms(residual, l2_tolerance_scale: float | np.ndarray) -> tuple[float, float]:
    """Return the largest independently scaled residual across solver batches."""

    return (
        float(np.max(np.sqrt(residual[0]) / l2_tolerance_scale)),
        math.sqrt(float(residual[1].max())),
    )


class _EnvironmentConvergence:
    """Stop each environment at its first converged check while the batch finishes.

    Solver kernels skip the nodes of environments with a nonzero status, which keep their
    converged iterate; their accepted residuals drive stopping and logging. Environments that
    exhaust the iteration budget keep their final iterate.
    """

    def __init__(
        self,
        status: wp.array[int],
        tolerance: float,
        l2_tolerance_scales: wp.array[float],
        temporary_store: fem.TemporaryStore | None,
    ):
        self.status = status
        environment_count = status.shape[0]
        self.residual = fem.borrow_temporary(
            temporary_store, shape=(2, environment_count), dtype=float, device=status.device
        )
        self.update_launch = wp.launch(
            _update_environment_convergence,
            dim=environment_count,
            inputs=[tolerance * tolerance, l2_tolerance_scales, self.residual, self.status, self.residual],
            device=status.device,
            record_cmd=True,
        )

    def update(self, residual):
        self.update_launch.set_param_at_index(2, residual)
        self.update_launch.launch()

    def release(self):
        self.residual.release()


def _run_solver_loop(
    rheology_solver: _RheologySolver,
    contact_solver: _ContactSolver,
    max_iterations: int,
    tolerance: float,
    l2_tolerance_scale: float | wp.array,
    use_graph: bool,
    verbose: bool,
    temporary_store: fem.TemporaryStore,
    environment_status: wp.array[int] | None = None,
    acceleration: _NesterovAcceleration | None = None,
    compliance_flag: wp.array[wp.int32] | None = None,
):
    """Run the nonlinear iterations.

    With a ``compliance_flag``, the solver records both kernel variants and a conditional
    graph node selects one on the device (graph capture only).
    """

    def iterate(count: int, checked_externally: bool):
        """Run ``count`` iterations; with acceleration, extrapolate before each and check restarts periodically.

        Each restart check follows an iteration from an unextrapolated iterate, and the momentum of
        that iteration applies after the check, to the environments that keep iterating. Batches
        of a multiple of ``_NESTEROV_RESTART_INTERVAL`` iterations thus end on a plain solver
        iterate in every environment.
        """
        for k in range(count):
            offset = k % _NESTEROV_RESTART_INTERVAL
            if acceleration is not None:
                acceleration.extrapolate(offset - 1)
            contact_solver.solve()
            rheology_solver.solve()
            if acceleration is not None and offset == _NESTEROV_RESTART_INTERVAL - 1 and not checked_externally:
                acceleration.check_restart(rheology_solver.eval_residual())

    solve_graph = None
    convergence = None
    if tolerance > 0.0 and environment_status is not None:
        convergence = _EnvironmentConvergence(environment_status, tolerance, l2_tolerance_scale, temporary_store)

    if use_graph:
        # Momentum restart checks reuse the convergence residual
        solve_granularity = _GRAPH_SOLVE_GRANULARITY

        iteration_and_condition = fem.borrow_temporary(temporary_store, shape=(2,), dtype=int)
        iteration_and_condition.fill_(1)

        iteration = iteration_and_condition[:1]
        condition = iteration_and_condition[1:]

        def do_iteration_with_condition():
            iterate(solve_granularity, checked_externally=True)
            residual = rheology_solver.eval_residual()
            if acceleration is not None:
                acceleration.check_restart(residual)
            if convergence is not None:
                convergence.update(residual)
                wp.launch(
                    _update_environment_stop_condition,
                    dim=1,
                    inputs=[
                        solve_granularity,
                        max_iterations,
                        convergence.status,
                        iteration,
                        condition,
                    ],
                )
            elif rheology_solver.rheology.strain_environment_offsets is None:
                wp.launch(
                    update_condition,
                    dim=1,
                    inputs=[
                        tolerance * tolerance,
                        l2_tolerance_scale * l2_tolerance_scale,
                        solve_granularity,
                        max_iterations,
                        residual,
                        iteration,
                        condition,
                    ],
                )
            else:
                wp.launch(
                    update_batched_condition,
                    dim=1,
                    inputs=[
                        tolerance * tolerance,
                        l2_tolerance_scale,
                        solve_granularity,
                        max_iterations,
                        residual,
                        iteration,
                        condition,
                    ],
                )

        def iterate_with_compliance(use_compliance: bool):
            rheology_solver.use_compliance = use_compliance
            wp.capture_while(condition, do_iteration_with_condition)

        device = rheology_solver.device
        if device.is_capturing:
            with _ScopedDisableGC():
                if compliance_flag is None:
                    wp.capture_while(condition, do_iteration_with_condition)
                else:
                    wp.capture_if(
                        compliance_flag,
                        on_true=lambda: iterate_with_compliance(True),
                        on_false=lambda: iterate_with_compliance(False),
                    )
        else:
            with _ScopedDisableGC():
                with wp.ScopedCapture(force_module_load=False) as capture:
                    wp.capture_while(condition, do_iteration_with_condition)
            solve_graph = capture.graph
            wp.capture_launch(solve_graph)

            if verbose:
                residual = (
                    rheology_solver.eval_residual().numpy() if convergence is None else convergence.residual.numpy()
                )
                host_tolerance_scale = (
                    l2_tolerance_scale
                    if rheology_solver.rheology.strain_environment_offsets is None
                    else l2_tolerance_scale.numpy()
                )
                res_l2, res_linf = _nonlinear_solver_result_norms(residual, host_tolerance_scale)
                logger.info(
                    "%s terminated after %s iterations with residuals %s, %s",
                    rheology_solver.name,
                    iteration_and_condition.numpy()[0],
                    res_l2,
                    res_linf,
                )

        iteration_and_condition.release()
    else:
        solve_granularity = rheology_solver.solve_granularity
        if acceleration is not None and solve_granularity % _NESTEROV_RESTART_INTERVAL != 0:
            raise RuntimeError("Accelerated batches must end on a restart check")
        host_tolerance_scale = (
            l2_tolerance_scale
            if rheology_solver.rheology.strain_environment_offsets is None
            else l2_tolerance_scale.numpy()
        )

        # Round up like the graph path, so budgets below one batch still iterate.
        for batch in range((max_iterations + solve_granularity - 1) // solve_granularity):
            iterate(solve_granularity, checked_externally=False)

            residual = rheology_solver.eval_residual()
            if convergence is not None:
                convergence.update(residual)
            residual = residual.numpy()
            res_l2, res_linf = _nonlinear_solver_result_norms(residual, host_tolerance_scale)

            if verbose:
                logger.info(
                    "%s iteration #%s \t res(l2)=%s, res(linf)=%s",
                    rheology_solver.name,
                    (batch + 1) * solve_granularity,
                    res_l2,
                    res_linf,
                )
            if convergence is not None:
                if int(np.min(convergence.status.numpy())) != 0:
                    break
            elif res_l2 < tolerance and res_linf < tolerance:
                break

    if convergence is not None:
        convergence.release()

    return solve_graph


def solve_rheology(
    solver: str | Sequence[str],
    max_iterations: int,
    tolerance: float,
    momentum: MomentumData,
    rheology: RheologyData,
    collision: CollisionData,
    delassus_scale: wp.array,
    jacobi_warmstart_smoother_iterations: int = 5,
    temporary_store: fem.TemporaryStore | None = None,
    use_graph: bool = True,
    verbose: bool | None = None,
    acceleration: str = "nesterov",
):
    """Solve coupled plasticity and collider contact to compute grid velocities.

    This function executes the implicit rheology loop that couples plastic
    stress update and nodal frictional contact with colliders:

    - Builds the Delassus operator diagonal blocks and rotates all local
      quantities into the decoupled eigenbasis (normal vs tangential).
    - Runs either Gauss-Seidel (with coloring) or Jacobi iterations to solve
      the local stress projection problem per strain node.
    - Applies collider impulses and, when provided, a rigidity coupling step on
      collider velocities each iteration.
    - Except for fixed-budget TGS and IGS, iterates until the residual on the stress update falls below
      ``tolerance`` or ``max_iterations`` is reached. Optionally records and
      executes CUDA graphs to reduce CPU overhead.
      With separate environments, retains each environment's first converged
      iterate while the remaining environments finish.

    On exit, the stress field is rotated back to world space and the elastic
    strain increment and plastic strain delta fields are produced.

    Args:
        solver: Solver type string or ordered sequence of solver type strings.
            Base solvers: ``"gauss-seidel"`` (or ``"gs"``),
            ``"gauss-seidel-soa"`` (or ``"gs-soa"``),
            ``"gauss-seidel-batched"`` (or ``"gs-batched"``),
            ``"jacobi"``, ``"conjugate-gradient"`` (or ``"cg"``),
            ``"conjugate-residual"`` (or ``"cr"``), and
            ``"generalized-minimal-residual"`` (or ``"gmres"``).
            ``"tgs"`` advances strain and momentum incrementally using interval assembly.
            ``"igs"`` (inertia-scaled Gauss-Seidel) uses full-step assembly.
            Both use backward Euler rigid-body feedback from the estimated full-step impulse.
            Both run fixed sweeps without Nesterov acceleration or early stopping and accept the
            same optional linear and Jacobi warm starts as Gauss-Seidel.
            Chained solvers run left-to-right as warmstarts for the
            final solver, e.g. ``("cr", "gs")`` runs CR then Gauss-Seidel,
            ``("cg", "jacobi", "gs-batched")`` runs CG, then a Jacobi smoother,
            then batched Gauss-Seidel.
            ``"gauss-seidel-soa"`` uses an entry-major SoA strain
            matrix layout for improved memory coalescing.
            ``"gauss-seidel-batched"`` additionally merges colors into
            batches with Jacobi-style mass splitting within each
            batch. Good for wide velocity stencils (B2/B3).
            The iterative linear solvers (``"conjugate-gradient"``,
            ``"conjugate-residual"``, ``"generalized-minimal-residual"``, or
            their abbreviated aliases ``"cg"``, ``"cr"``, and ``"gmres"``)
            only support solid materials without contacts.
        max_iterations: Maximum number of nonlinear iterations.
        tolerance: Solver tolerance for the stress residual (L2 norm).
        momentum: :class:`MomentumData` containing per-node inverse volume
            and velocity DOFs.
        rheology: :class:`RheologyData` containing strain/compliance matrices,
            yield parameters, coloring data, and output stress/strain arrays.
        collision: :class:`CollisionData` containing collider matrices, friction,
            adhesion, normals, velocities, rigidity operator, and impulse arrays.
        delassus_scale: Device array holding a full cell's inertial Delassus scale
            dt^2 / (rho dx^2) [1/Pa] for each environment of
            ``rheology.strain_environment_offsets``, or one value for a single shared
            solve; the proximal regularization of the Delassus diagonal blocks is a
            fixed fraction of it.
        jacobi_warmstart_smoother_iterations: Number of Jacobi smoother
            iterations to run before the main Gauss-Seidel solve (ignored
            for Jacobi solver).
        temporary_store: Temporary storage arena for intermediate arrays.
        use_graph: If True, uses conditional CUDA graphs for the iteration loop.
        verbose: If True, log residuals/iteration counts. If False, suppress details. If None, log details when
            ``wp.config.log_level`` is configured for debug logging.
        acceleration: Acceleration of the final nonlinear solver iterations.
            ``"nesterov"`` extrapolates stress, collider impulses and velocities
            between iterations and restarts the momentum when the residual
            grows, separately in each environment. ``"none"`` runs the plain
            iterations.

    Returns:
        A captured execution graph handle when ``use_graph`` is True and the
        device supports it; otherwise ``None``.
    """

    verbose = verbose if verbose is not None else wp.config.log_level <= wp.LOG_DEBUG
    if acceleration not in ("none", "nesterov"):
        raise ValueError(f"Invalid acceleration {acceleration!r}. Accepted values: ['none', 'nesterov'].")
    device = momentum.velocity.device
    solvers = (solver,) if isinstance(solver, str) else tuple(solver)
    if not solvers:
        raise ValueError("Solver sequence must contain at least one solver.")
    incremental = solvers[-1] == "tgs"
    fixed_sweeps = any(name in _FIXED_SWEEP_SOLVERS for name in solvers)
    if fixed_sweeps:
        _validate_fixed_sweeps(solvers, max_iterations)
        if collision.colored_cell_offsets is not None or collision.collider_mat.ncol != len(momentum.velocity):
            raise ValueError("TGS and IGS require uncolored subgrid contacts.")
        if momentum.incoming_momentum is None:
            raise ValueError("TGS and IGS require incoming grid momentum.")
        use_graph = use_graph and device.is_cuda and wp.is_conditional_graph_supported()
        # Preserve the physical mass and free velocity across warm starts.
        full_im = momentum.inv_volume
        if not incremental:
            momentum = replace(momentum, inv_volume=wp.clone(full_im))
        elif collision.has_colliders:
            # Rasterization sets the full-step target velocity. Only impulses
            # and adhesion bounds need conversion to one interval.
            adhesion = wp.zeros_like(collision.collider_adhesion)
            array_axpy(x=collision.collider_adhesion, y=adhesion, alpha=1.0 / max_iterations, beta=0.0)
            collision = replace(collision, collider_adhesion=adhesion)
            q = collision.collider_impulse
            array_axpy(x=q, y=q, alpha=0.0, beta=1.0 / max_iterations)
        free = wp.clone(momentum.velocity)
        if incremental and len(solvers) > 1:
            # Warm-start the first interval with its free velocity. The sweep
            # loop reseeds momentum and applies the resulting reactions once.
            wp.launch(tgs.seed, len(full_im), inputs=[full_im, momentum.incoming_momentum, momentum.velocity])
            a = 1.0 / max_iterations
            array_axpy(x=free, y=momentum.velocity, alpha=a, beta=1.0 - a)
    environment_status = None
    if not fixed_sweeps and tolerance > 0.0 and rheology.strain_environment_offsets is not None:
        environment_status = fem.borrow_temporary(
            temporary_store, shape=rheology.strain_environment_offsets.shape[0] - 1, dtype=int, device=device
        )
        environment_status.zero_()
    gates = _EnvironmentGates(
        device,
        strain_offsets=rheology.strain_environment_offsets,
        velocity_offsets=momentum.velocity_environment_offsets,
        collider_offsets=collision.collider_environment_offsets,
        status=environment_status,
    )

    # Select the compliance kernel variants: on the host when known, on the device during graph capture.
    compliance_flag = None
    if fixed_sweeps:
        # Both methods run their full budget. Avoid synchronizing to select a variant.
        compliance_variants = (bool(rheology.compliance_mat.values.size),)
    elif rheology.compliance_mat.nnz == 0:
        compliance_variants = (False,)
    elif isinstance(rheology.has_compliance, wp.array):
        if use_graph and device.is_capturing:
            compliance_flag = rheology.has_compliance
            compliance_variants = (False, True)
        else:
            compliance_variants = (bool(rheology.has_compliance.numpy()[0]),)
    else:
        compliance_variants = (bool(rheology.has_compliance),)

    subgrid_collisions = fixed_sweeps or collision.colored_cell_offsets is not None or collision.collider_mat.nnz > 0
    if subgrid_collisions:
        contact_solver = _SubgridContactSolver(momentum, collision, temporary_store, gates)
    else:
        contact_solver = _NodalContactSolver(momentum, collision, temporary_store, gates)

    if fixed_sweeps:
        # Prefix solvers need the warm impulse on the grid. Both fixed-sweep methods
        # reconstruct the full rigid response from the free boundary.
        contact_solver.project_initial_guess()
        if len(solvers) > 1:
            contact_solver.apply_collider_impulse_launch.launch()
    else:
        contact_solver.apply_initial_guess()

    delassus_operator = _DelassusOperator(rheology, momentum, delassus_scale, temporary_store)
    batch_tolerance_scales = None
    if rheology.strain_environment_offsets is None or (fixed_sweeps and solvers[0] not in _ITERATIVE_LINEAR_SOLVERS):
        tolerance_scale = math.sqrt(1 + delassus_operator.size)
    else:
        environment_count = rheology.strain_environment_offsets.shape[0] - 1
        batch_tolerance_scales = fem.borrow_temporary(
            temporary_store,
            shape=(environment_count,),
            dtype=float,
            device=momentum.velocity.device,
        )
        wp.launch(
            _compute_environment_l2_tolerance_scales,
            dim=environment_count,
            inputs=[rheology.strain_environment_offsets],
            outputs=[batch_tolerance_scales],
            device=momentum.velocity.device,
        )
        tolerance_scale = batch_tolerance_scales

    if len(solvers) == 1 and solvers[0] in _ITERATIVE_LINEAR_SOLVERS:
        if collision.has_colliders:
            raise ValueError(
                f"Solver {solvers[0]!r} does not support contact; use a GS or Jacobi solver when contacts are active."
            )

    if solvers[0] in _ITERATIVE_LINEAR_SOLVERS:
        rheology_solver = _LinearSolver(delassus_operator, method=solvers[0], temporary_store=temporary_store)
        rheology_solver.solve(tolerance, tolerance_scale, max_iterations, use_graph, verbose)
        rheology_solver.release()

        if len(solvers) == 1:
            # linear solver only
            delassus_operator.apply_stress_delta(rheology.stress, momentum.velocity)
            delassus_operator.postprocess_stress_and_strain()
            delassus_operator.release()
            contact_solver.release()
            if batch_tolerance_scales is not None:
                batch_tolerance_scales.release()
            if environment_status is not None:
                environment_status.release()
            return None

        # linear solver as warmstart
        solvers = solvers[1:]

    if len(solvers) > 1 and solvers[0] == "jacobi":
        # jacobi warmstart smoother
        old_v = wp.clone(momentum.velocity)
        # The compliance variant is exact for any compliance matrix, so the short smoother keeps a single variant.
        warmstart_solver = _JacobiSolver(
            delassus_operator,
            temporary_store,
            compliance_variants=(compliance_variants[-1],),
            environment_gates=gates,
        )
        warmstart_solver.apply_initial_guess()
        for _ in range(jacobi_warmstart_smoother_iterations):
            warmstart_solver.solve()
        warmstart_solver.release()
        momentum.velocity.assign(old_v)

        # continue with next solver
        solvers = solvers[1:]

    if len(solvers) != 1:
        raise ValueError(
            f"Invalid solver sequence {solver!r}: unexpected tokens {solvers[1:]!r}. "
            f"Accepted form: [linear, ][jacobi, ]<final>, where linear is one of "
            f"{list(_ITERATIVE_LINEAR_SOLVERS)} and final is one of {list(_RHEOLOGY_SOLVERS)}."
        )
    rheology_solver_class = _RHEOLOGY_SOLVERS.get(solvers[0])
    if rheology_solver_class is None:
        raise ValueError(f"Invalid solver {solvers[0]!r}. Accepted values: {list(_RHEOLOGY_SOLVERS)}.")

    if collision.colored_cell_offsets is not None:
        if not issubclass(rheology_solver_class, _GaussSeidelSolver):
            raise ValueError("Colored cell contact requires GS or GS-SOA")
        rheology_solver = rheology_solver_class(
            delassus_operator,
            temporary_store,
            contact_solver=contact_solver,
            compliance_variants=compliance_variants,
            environment_gates=gates,
        )
    else:
        rheology_solver = rheology_solver_class(
            delassus_operator,
            temporary_store,
            compliance_variants=compliance_variants,
            environment_gates=gates,
        )
    if fixed_sweeps:
        with wp.ScopedDevice(device):
            solve_graph = _run_fixed_sweep_loop(
                rheology_solver, contact_solver, free, full_im, max_iterations, use_graph, incremental
            )
    else:
        rheology_solver.apply_initial_guess()
        nesterov = None
        if acceleration == "nesterov":
            nesterov = _NesterovAcceleration(momentum, rheology, collision, gates, temporary_store)
            nesterov.reset()

        solve_graph = _run_solver_loop(
            rheology_solver,
            contact_solver,
            max_iterations,
            tolerance,
            tolerance_scale,
            use_graph,
            verbose,
            temporary_store,
            environment_status=environment_status,
            acceleration=nesterov,
            compliance_flag=compliance_flag,
        )
        if nesterov is not None:
            nesterov.release()

    # release temporary storage
    rheology_solver.release()
    contact_solver.release()
    if batch_tolerance_scales is not None:
        batch_tolerance_scales.release()
    if environment_status is not None:
        environment_status.release()

    if not incremental:
        delassus_operator.postprocess_stress_and_strain()
    delassus_operator.release()

    return solve_graph
