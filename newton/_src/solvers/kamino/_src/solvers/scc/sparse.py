# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sparse SCC solve path for Kamino dual systems."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import warp as wp

from ...core.data import DataKamino
from ...core.model import ModelKamino
from ...core.types import vec6f
from ...dynamics.delassus import BlockSparseMatrixFreeDelassusOperator
from ...dynamics.dual import DualProblem
from ...geometry.contacts import ContactsKamino
from ...geometry.keying import KeySorter
from ...kinematics.jacobians import SparseSystemJacobians
from ...kinematics.limits import LimitsKamino
from ...linalg import LDLBlockSparseSolver, LLTBlockedRCMSolver, LLTBlockedSolver
from ...linalg.factorize.llt_blocked_rcm import make_llt_blocked_rcm_solve_kernel
from . import sparse_factor
from .coupling import PackedCoupling
from .decoupling import SparseDecoupledRows
from .effort_limit_condensation import EffortLimitCondensation
from .joint_blocks import JointBlockSolver
from .kernels import (
    _FUSED_BILATERAL_BLOCK,
    _FUSED_INEQUALITY_BLOCK,
    _find_bilateral_factor_row_start,
    _find_bilateral_factor_row_start_rcm,
    _initialize_scc_status,
    _scatter_bilateral_solution,
    _set_scc_direct_status_iterations,
    _solve_bilateral_unilateral_response,
    _solve_bilateral_unilateral_response_compact,
    _solve_bilateral_unilateral_response_cooperative,
)
from .response import (
    _RESPONSE_WIDTH,
    _add_forward_bilateral_gradient,
    _update_forward_bilateral_rhs,
    make_response_kernel,
)
from .sparse_kernels import (
    COMPACT_SCHUR_PGS_BLOCK_DIM,
    COMPACT_SCHUR_PGS_TIERS,
    SMALL_BILATERAL_INVERSE_SIZE,
    _apply_small_bilateral_inverse,
    _assemble_compact_unilateral_schur_blocked,
    _assemble_compact_unilateral_schur_tiled,
    _assemble_sparse_bilateral_unilateral_coupling,
    _build_sparse_bilateral_block,
    _build_sparse_bilateral_rhs,
    _build_sparse_bilateral_rhs_from_matvec,
    _cache_sparse_contact_diagonal,
    _cache_sparse_projected_diagonal,
    _color_compact_contact_groups,
    _compact_contact_group_starts,
    _compare_compact_contact_topology,
    _compute_scc_sparse_solution_vectors,
    _expand_colored_contact_groups,
    _gather_sparse_bilateral_gemv,
    _group_mapped_scc_inequalities,
    _invert_small_bilateral_block,
    _map_active_contacts,
    _map_active_limits,
    _map_bounded_constraints,
    _map_ordered_active_contacts,
    _mark_contact_group_boundaries,
    _prefix_active_contacts_by_world,
    _prepare_colored_contact_group_sizes,
    _prepare_contact_pair_sort,
    _prepare_contact_world_sort,
    _prepare_full_sparse_unilateral_schur,
    _reconstruct_fused_bilateral_solution,
    _select_parallel_contact_colors,
    _set_sparse_bilateral_diagonal,
    _solve_scc_sparse_contacts_pgs,
    _solve_scc_sparse_inequalities_pgs,
    _solve_scc_sparse_inequalities_pgs_cooperative,
    _sparse_bilateral_gemv,
    _zero_bilateral_lambdas,
    make_compact_schur_pgs_kernel,
    make_sparse_bilateral_inverse_kernel,
    make_sparse_bilateral_solve_kernel,
)

wp.set_module_options({"enable_backward": False})

int32 = wp.int32


_CONTACT_PAIR_SORT_MIN_CAPACITY = 4096
_PARALLEL_CONTACT_MAX_COLORS = 8
_PARALLEL_CONTACT_MIN_CAPACITY = 32768
_MAX_ALTERNATING_BATCH_WORLDS = 2048
_ALTERNATING_BATCH_INVERSE_ENTRIES = 16 * 1024 * 1024
_SPARSE_INEQUALITY_TOPOLOGY_ERROR = "Sparse SCC inequalities require limit/contact topology and sparse Jacobians."


def _use_parallel_contact_colors(num_worlds: int, max_limits: int, max_contacts: int, is_cuda: bool) -> bool:
    """Use fixed color nodes only for contact-rich one-world CUDA capacity."""
    return is_cuda and num_worlds == 1 and max_limits == 0 and max_contacts >= _PARALLEL_CONTACT_MIN_CAPACITY


def _parallel_contact_group_width(sm_count: int, group_capacity: int) -> int:
    """Trade idle SIMD lanes for enough independent warps on low-world contact solves."""
    # A color commonly occupies about half the body-derived group capacity. Aim
    # for two useful warps per SM, retain at least two lanes/group to amortize
    # the runtime mapping, and cap the deliberate SIMD underfill.
    required = max(2, (4 * sm_count * 32 + group_capacity - 1) // group_capacity)
    return min(32, 1 << (required - 1).bit_length())


class SparseSCCPath:
    """Own workspace and operations for the sparse Kamino SCC solve path."""

    def __init__(
        self,
        device: wp.DeviceLike,
        size,
        joint_rows_host: list[int],
        unilateral_strides_host: list[int],
        data,
        model: ModelKamino,
        model_data: DataKamino | None,
        limits: LimitsKamino | None,
        contacts: ContactsKamino | None,
        jacobians: SparseSystemJacobians | None,
        body_color_nodes: wp.array[wp.int32],
        bilateral_solver,
        use_schur_complement: bool,
        max_alternating_iterations: int,
        max_inequality_sweeps_per_iteration: int,
        has_unilateral_constraints: bool,
        all_worlds_mask: wp.array[wp.bool],
        should_solve_bilateral_after_block,
        set_bilateral_active_dim,
        deterministic: bool = False,
    ):
        """Initialize the sparse-path workspace references."""
        self.device = device
        self.size = size
        self.joint_rows_host = joint_rows_host
        self.unilateral_strides_host = unilateral_strides_host
        self.data = data
        self.model = model
        self.model_data = model_data
        self.limits = limits
        self.contacts = contacts
        self.jacobians = jacobians
        self.body_space = wp.empty(shape=size.sum_of_num_body_dofs, dtype=wp.float32, device=device)
        self.parallel_contact_colors = wp.zeros(shape=1, dtype=wp.int32, device=device)
        self.joint_block_solver: JointBlockSolver | None = None
        self.packed_coupling: PackedCoupling | None = None
        self.effort_limit_condensation: EffortLimitCondensation | None = None
        # Kernel inputs for the decoupled joint rows of the problem
        self.decoupled_rows = SparseDecoupledRows(device)
        self.bilateral_solver = bilateral_solver
        self.use_schur_complement = use_schur_complement
        self.max_alternating_iterations = max_alternating_iterations
        self.max_inequality_sweeps_per_iteration = max_inequality_sweeps_per_iteration
        self.has_unilateral_constraints = has_unilateral_constraints
        self.all_worlds_mask = all_worlds_mask
        self.should_solve_bilateral_after_block = should_solve_bilateral_after_block
        self.set_bilateral_active_dim = set_bilateral_active_dim
        self.deterministic = bool(deterministic)
        # Since the cooperative kernel sweeps groups serially, coloring only
        # sets the sweep order there. Body coloring is kept for this case, since
        # coloring taking into account the articulation seems to lead to slower
        # convergence.
        if _can_use_cooperative_articulation(self):
            body_color_nodes = wp.array(np.arange(body_color_nodes.shape[0], dtype=np.int32), device=device)
        self.body_color_nodes = body_color_nodes
        self.bilateral_nzb_pairs: (
            tuple[
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
            ]
            | None
        ) = None
        self.bilateral_entry_starts: wp.array[wp.int32] | None = None
        self.bilateral_entry_target: wp.array[wp.int32] | None = None
        self.bilateral_row_nzb_topology: tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]] | None = None
        self.bilateral_lower_inverse: wp.array[wp.float32] | None = None
        self.bilateral_inverse: wp.array[wp.float32] | None = None
        self.contact_sorter: KeySorter | None = None
        self.contact_world_starts: wp.array[wp.int32] | None = None
        if device.is_cuda and size.max_of_max_contacts >= _CONTACT_PAIR_SORT_MIN_CAPACITY:
            num_contacts = size.sum_of_max_contacts
            self.contact_sorter = KeySorter(max_num_keys=num_contacts, device=device)
            self.contact_world_starts = wp.zeros(size.num_worlds + 1, dtype=int32, device=device)
            self.contact_group_flags = wp.array(
                ptr=self.contact_sorter.sorted_to_unsorted_map.ptr + num_contacts * wp.types.type_size_in_bytes(int32),
                shape=num_contacts,
                dtype=int32,
                device=device,
                copy=False,
            )
            self.contact_group_starts = wp.array(
                ptr=self.contact_sorter.sorted_keys.ptr,
                shape=num_contacts,
                dtype=int32,
                device=device,
                copy=False,
            )
            if size.num_worlds == 1 and size.max_of_max_limits == 0:
                self.contact_groups_by_color = wp.empty(num_contacts, dtype=int32, device=device)
                self.cached_contact_group_pairs = wp.empty(num_contacts, dtype=wp.vec2i, device=device)
                self.cached_contact_group_count = wp.zeros(1, dtype=int32, device=device)
                self.cached_contact_num_colors = wp.zeros(1, dtype=int32, device=device)
                self.cached_contact_color_starts = wp.empty(num_contacts + 1, dtype=int32, device=device)
                self.contact_topology_cache_valid = wp.zeros(1, dtype=int32, device=device)
                self.contact_topology_changed = wp.zeros(1, dtype=int32, device=device)

    def prepare(self, problem: DualProblem) -> None:
        """Precompute host-derived sparse topology before the first solve."""
        delassus = _get_sparse_delassus(problem)
        # General PGS and fused inverse solves read transpose values directly. The raw transpose
        # product applies the row scale, which includes the body share of decoupled joint rows.
        delassus._set_raw_transpose_enabled(
            self.device.is_cuda
            and self.size.num_worlds >= 2048
            and self.has_unilateral_constraints
            and self.max_alternating_iterations >= 4
            and self.data.bilateral_operator is not None
            and _can_use_cooperative_articulation(self)
            and not _can_use_fused_bilateral_inverse(self)
            and delassus._col_major_jacobian is not None
        )
        if self.model_data is None or self.jacobians is None:
            raise RuntimeError("Sparse SCC requires model data and sparse Jacobians.")
        if self.bilateral_solver is not None and self.data.bilateral_operator is not None:
            _build_sparse_bilateral_pairs(self, problem)
            _build_sparse_bilateral_row_nzb_topology(self, problem)
            if isinstance(self.bilateral_solver, LDLBlockSparseSolver):
                sparse_factor.prepare_sparse(self)
            elif isinstance(self.bilateral_solver, LLTBlockedRCMSolver):
                self.bilateral_solver.configure_sparse_assembly(
                    *self.bilateral_nzb_pairs[:3],
                )
                if (
                    self.device.is_cuda
                    and wp.is_conditional_graph_supported()
                    and self.use_schur_complement
                    and self.size.max_of_num_bilateral_joint_cts >= 32
                    and self.max_alternating_iterations >= 4
                    and (
                        (self.size.num_worlds >= 2048 and self.has_unilateral_constraints)
                        or (self.size.num_worlds <= 16 and self.size.max_of_num_bilateral_joint_cts >= 384)
                    )
                ):
                    self.joint_block_solver = JointBlockSolver.create(self, persistent=self.size.num_worlds <= 16)
            # Alternating solves of small blocks reuse one inverse per factorization.
            elif (
                self.device.is_cuda
                and isinstance(self.bilateral_solver, LLTBlockedSolver)
                and not self.use_schur_complement
                and not self.data.state._sparse_coupling_allocated
                and self.size.max_of_num_bilateral_joint_cts <= SMALL_BILATERAL_INVERSE_SIZE
            ):
                operator = self.data.bilateral_operator
                self.bilateral_lower_inverse = wp.zeros_like(operator.mat)
                self.bilateral_inverse = wp.zeros_like(operator.mat)

        self.packed_coupling = PackedCoupling.create(self, self.joint_block_solver)
        self.effort_limit_condensation = EffortLimitCondensation.create(self)

    def solve(self, problem: DualProblem) -> None:
        """Solve a sparse Kamino SCC problem without materializing dense Delassus."""
        if self.bilateral_solver is not None and self.data.bilateral_operator is not None:
            _solve_sparse_with_bilateral_direct_block(self, problem)
        elif _can_use_sparse_colored_inequalities(self):
            _solve_sparse_inequality_pgs(self, problem)
        elif self.has_unilateral_constraints:
            raise RuntimeError(_SPARSE_INEQUALITY_TOPOLOGY_ERROR)
        else:
            _compute_sparse_solution_vectors(self, problem)


def _can_use_sparse_colored_inequalities(path: SparseSCCPath) -> bool:
    has_limit_capacity = path.size.max_of_max_limits > 0
    has_contact_capacity = path.size.max_of_max_contacts > 0
    has_bounded_capacity = path.size.max_of_num_bounded_joint_cts > 0
    limits_ready = not has_limit_capacity or path.limits is not None
    contacts_ready = not has_contact_capacity or path.contacts is not None
    return (
        path.jacobians is not None
        and (has_limit_capacity or has_contact_capacity or has_bounded_capacity)
        and limits_ready
        and contacts_ready
    )


def _can_use_cooperative_articulation(path: SparseSCCPath) -> bool:
    """Return whether one warp can solve each articulated world's inequalities."""
    return (
        path.use_schur_complement
        and path.device.is_cuda
        and path.bilateral_solver is not None
        and path.size.max_of_num_bilateral_joint_cts >= 32
    )


def _prepare_sparse_inequality_pgs(path: SparseSCCPath, problem: DualProblem) -> None:
    """Map and color active inequalities with the multi-world fast path."""
    state = path.data.state
    num_joints = path.size.sum_of_num_joints
    if num_joints > 0 and path.size.max_of_num_bounded_joint_cts > 0:
        joints = path.model.joints
        wp.launch(
            kernel=_map_bounded_constraints,
            dim=num_joints,
            inputs=[
                joints.wid,
                joints.bid_B,
                joints.bid_F,
                joints.num_friction_cts,
                joints.num_effort_cts,
                joints.friction_cts_offset_total_cts,
                joints.effort_cts_offset_total_cts,
                path.model.info.total_cts_offset,
                problem.data.njc,
                problem.data.iio,
                state.inequality_bodies,
            ],
            device=path.device,
        )
    limits = path.limits
    if limits is not None and limits.model_max_limits_host > 0:
        wp.launch(
            kernel=_map_active_limits,
            dim=limits.model_max_limits_host,
            inputs=[
                limits.model_active_limits,
                limits.wid,
                limits.lid,
                limits.bids,
                path.model.bodies.inv_m_i,
                problem.data.lio,
                problem.data.iio,
                problem.data.nbc,
                state.limit_indices,
                state.inequality_bodies,
            ],
            device=path.device,
        )
    contacts = path.contacts
    use_contact_order = path.contact_sorter is not None and contacts is not None
    if contacts is not None and contacts.model_max_contacts_host > 0:
        if use_contact_order:
            sorter = path.contact_sorter
            wp.launch(
                kernel=_prepare_contact_pair_sort,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    contacts.model_active_contacts,
                    contacts.gid_AB,
                    sorter.sorted_keys,
                    sorter.sorted_to_unsorted_map,
                ],
                device=path.device,
            )
            wp.utils.radix_sort_pairs(
                sorter.sorted_keys_int64,
                sorter.sorted_to_unsorted_map,
                contacts.model_max_contacts_host,
            )
            wp.launch(
                kernel=_prepare_contact_world_sort,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    contacts.model_active_contacts,
                    contacts.wid,
                    sorter.sorted_to_unsorted_map,
                    sorter.sorted_keys,
                ],
                device=path.device,
            )
            wp.utils.radix_sort_pairs(
                sorter.sorted_keys_int64,
                sorter.sorted_to_unsorted_map,
                contacts.model_max_contacts_host,
            )
            wp.launch(
                kernel=_prefix_active_contacts_by_world,
                dim=1,
                inputs=[path.size.num_worlds, problem.data.nc, path.contact_world_starts],
                device=path.device,
            )
            wp.launch(
                kernel=_map_ordered_active_contacts,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    contacts.model_active_contacts,
                    contacts.wid,
                    contacts.cid,
                    contacts.bid_AB,
                    sorter.sorted_to_unsorted_map,
                    path.contact_world_starts,
                    path.model.bodies.inv_m_i,
                    problem.data.nbc,
                    problem.data.nl,
                    problem.data.cio,
                    problem.data.iio,
                    state.contact_indices,
                    state.inequality_bodies,
                    state.inequality_group_starts,
                ],
                device=path.device,
            )
        else:
            wp.launch(
                kernel=_map_active_contacts,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    contacts.model_active_contacts,
                    contacts.wid,
                    contacts.cid,
                    contacts.bid_AB,
                    path.model.bodies.inv_m_i,
                    problem.data.nbc,
                    problem.data.nl,
                    problem.data.cio,
                    problem.data.iio,
                    state.contact_indices,
                    state.inequality_bodies,
                ],
                device=path.device,
            )
    state.inequality_body_color_masks.zero_()
    use_parallel_groups = (
        use_contact_order
        and path.size.num_worlds == 1
        and path.size.max_of_num_bounded_joint_cts == 0
        and path.size.max_of_max_limits == 0
    )
    if not use_parallel_groups:
        wp.launch(
            kernel=_group_mapped_scc_inequalities,
            dim=path.size.num_worlds,
            inputs=[
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.iio,
                state.inequality_bodies,
                path.body_color_nodes,
                state.inequality_body_color_masks,
                state.inequality_colors,
                state.inequality_num_colors,
                state.inequality_ids_by_color,
                state.inequality_color_starts,
                state.inequality_group_starts,
                state.inequality_group_starts,
                wp.bool(use_contact_order),
            ],
            device=path.device,
            # Spread serial per-world coloring across more CUDA blocks.
            block_dim=4 if path.device.is_cuda else 256,
        )
        return

    sorter = path.contact_sorter
    wp.launch(
        kernel=_mark_contact_group_boundaries,
        dim=contacts.model_max_contacts_host,
        inputs=[
            contacts.model_active_contacts,
            sorter.sorted_to_unsorted_map,
            contacts.cid,
            problem.data.iio,
            state.inequality_bodies,
            path.contact_group_flags,
        ],
        device=path.device,
    )
    wp.utils.array_scan(path.contact_group_flags, state.inequality_colors, inclusive=True)
    wp.launch(
        kernel=_compact_contact_group_starts,
        dim=contacts.model_max_contacts_host,
        inputs=[
            contacts.model_active_contacts,
            path.contact_group_flags,
            state.inequality_colors,
            path.contact_group_starts,
        ],
        device=path.device,
    )
    path.contact_topology_changed.zero_()
    wp.launch(
        kernel=_compare_compact_contact_topology,
        dim=contacts.model_max_contacts_host,
        inputs=[
            contacts.model_active_contacts,
            state.inequality_colors,
            problem.data.iio,
            sorter.sorted_to_unsorted_map,
            contacts.cid,
            state.inequality_bodies,
            path.contact_group_starts,
            path.cached_contact_group_pairs,
            path.cached_contact_group_count,
            path.contact_topology_cache_valid,
            path.contact_topology_changed,
        ],
        device=path.device,
    )
    wp.launch(
        kernel=_color_compact_contact_groups,
        dim=1,
        inputs=[
            contacts.model_active_contacts,
            state.inequality_colors,
            problem.data.iio,
            sorter.sorted_to_unsorted_map,
            contacts.cid,
            state.inequality_bodies,
            path.body_color_nodes,
            state.inequality_body_color_masks,
            path.contact_group_starts,
            state.inequality_colors,
            state.inequality_num_colors,
            path.contact_world_starts,
            state.inequality_color_starts,
            path.contact_groups_by_color,
            path.cached_contact_group_pairs,
            path.cached_contact_group_count,
            path.cached_contact_num_colors,
            path.cached_contact_color_starts,
            path.contact_topology_cache_valid,
            path.contact_topology_changed,
        ],
        device=path.device,
    )
    state.inequality_colors.zero_()
    group_dim = path.size.max_of_max_contacts + 1
    wp.launch(
        kernel=_prepare_colored_contact_group_sizes,
        dim=group_dim,
        inputs=[
            contacts.model_active_contacts,
            path.contact_world_starts,
            path.contact_group_starts,
            path.contact_groups_by_color,
            state.inequality_colors,
        ],
        device=path.device,
    )
    wp.utils.array_scan(state.inequality_colors, state.inequality_colors, inclusive=True)
    wp.launch(
        kernel=_expand_colored_contact_groups,
        dim=group_dim,
        inputs=[
            contacts.model_active_contacts,
            path.contact_world_starts,
            problem.data.iio,
            sorter.sorted_to_unsorted_map,
            contacts.cid,
            path.contact_group_starts,
            path.contact_groups_by_color,
            state.inequality_colors,
            state.inequality_ids_by_color,
            state.inequality_group_starts,
        ],
        device=path.device,
    )


def _launch_sparse_inequality_pgs(
    path: SparseSCCPath,
    problem: DualProblem,
    block_iteration: int,
    enable_compact_schur: bool = False,
    forward_bilateral: bool = False,
    *,
    world_start: int = 0,
    world_count: int | None = None,
) -> None:
    """Apply colored sparse PGS, optionally to a batch of independent worlds."""
    if world_count is None:
        world_count = path.size.num_worlds
    state = path.data.state
    jacobians = path.jacobians
    if jacobians is None:
        raise RuntimeError("Sparse inequality PGS requires Jacobian topology.")
    delassus = _get_sparse_delassus(problem)
    bsm = delassus.bsm
    if bsm is None:
        raise RuntimeError("Sparse inequality PGS requires an initialized Delassus operator.")

    bilateral_vio = (
        path.data.bilateral_operator.info.vio if path.data.bilateral_operator is not None else problem.data.vio
    )
    threads_per_world = 1
    if path.device.is_cuda:
        threads_per_world = 64
        if path.size.max_of_max_contacts >= 2048:
            # This kernel exceeds CUDA graph resource limits at 512 threads on some devices.
            threads_per_world = 256
    contact_only = (
        path.size.max_of_num_bounded_joint_cts == 0
        and path.size.max_of_max_limits == 0
        and path.bilateral_solver is None
    )
    parallel_contact_path = contact_only and _use_parallel_contact_colors(
        path.size.num_worlds,
        path.size.max_of_max_limits,
        path.size.max_of_max_contacts,
        path.device.is_cuda,
    )
    kernel = _solve_scc_sparse_contacts_pgs if contact_only else _solve_scc_sparse_inequalities_pgs
    if contact_only:
        wp.launch(
            kernel=_cache_sparse_contact_diagonal,
            dim=(path.size.num_worlds, path.size.max_of_max_contacts),
            inputs=[
                problem.data.nc,
                problem.data.ccgo,
                problem.data.vio,
                problem.data.P,
                state.scratch,
                state.inequality_projected_diagonal,
            ],
            device=path.device,
        )
    cooperative_articulation = _can_use_cooperative_articulation(path)
    if cooperative_articulation:
        kernel = _solve_scc_sparse_inequalities_pgs_cooperative
        threads_per_world = 32
    if (world_start != 0 or world_count != path.size.num_worlds) and kernel != _solve_scc_sparse_inequalities_pgs:
        raise ValueError("World batches require the general sparse PGS kernel.")
    if kernel == _solve_scc_sparse_inequalities_pgs:
        if path.device.is_cuda:
            # Small batches need wider blocks; saturated batches benefit from more resident worlds.
            if path.size.num_worlds <= 512:
                threads_per_world = max(128, threads_per_world)
            elif path.size.num_worlds >= 2048 and threads_per_world == 64:
                threads_per_world = 32
        if path.deterministic:
            delassus.apply_jacobian_transpose(path.data.solution.lambdas, path.body_space, path.all_worlds_mask)
        if delassus._needs_update:
            delassus.update()
        transpose = delassus._transpose_op_matrix
        column_major = delassus._col_major_jacobian is not None
        transpose_values = transpose.nzb_values
        if column_major:
            # The 6x1 column blocks and vec6 share the same scalar layout.
            transpose_values = wp.array(
                ptr=transpose_values.ptr, shape=(transpose_values.size,), dtype=vec6f, device=path.device
            )
        body_inputs = [
            transpose.num_nzb,
            transpose.nzb_start,
            transpose.nzb_coords,
            transpose_values,
            transpose.row_start,
            transpose.col_start,
            transpose.max_cols,
            column_major,
            world_start,
        ]
    else:
        delassus.apply_jacobian_transpose(path.data.solution.lambdas, path.body_space, path.all_worlds_mask)
    common_inputs = [
        bsm.num_nzb,
        bsm.nzb_start,
        bsm.nzb_coords,
        bsm.nzb_values,
        delassus.constraint_jacobian.nzb_values,
        bsm.row_start,
        bsm.col_start,
    ]
    if contact_only:
        kernel_inputs = [
            *common_inputs[3:],
            jacobians.contact_constraint_nzb_offsets,
            state.contact_indices,
            path.contacts.bid_AB,
            path.model.info.bodies_offset,
            problem.data.nc,
            problem.data.cio,
            problem.data.iio,
            problem.data.ccgo,
            problem.data.vio,
            problem.data.mu,
            problem.data.P,
            problem.data.v_f,
            problem.data.v_b_friction,
            state.inequality_projected_diagonal,
            delassus.regularization,
            state.inequality_num_colors,
            state.inequality_ids_by_color,
            state.inequality_color_starts,
            state.inequality_group_starts,
            state.inequality_tangent_cross,
        ]
        parallel_mode_offset = len(kernel_inputs)
        kernel_inputs.extend(
            [
                path.parallel_contact_colors,
                wp.bool(False),
                int32(-1),
                int32(-1),
                threads_per_world,
                int32(1),
                block_iteration,
                path.data.config,
                path.body_space,
                path.data.solution.lambdas,
            ]
        )
    else:
        kernel_inputs = [
            *common_inputs,
            jacobians.bounded_constraint_nzb_offsets,
            jacobians.limit_constraint_nzb_offsets,
            jacobians.contact_constraint_nzb_offsets,
            state.limit_indices,
            state.contact_indices,
            problem.data.nbc,
            problem.data.nl,
            problem.data.nc,
            problem.data.bcio,
            problem.data.lio,
            problem.data.cio,
            problem.data.iio,
            problem.data.bcgo,
            problem.data.lcgo,
            problem.data.ccgo,
            problem.data.vio,
            problem.data.mu,
            problem.data.bound_lower,
            problem.data.bound_upper,
            problem.data.P,
            problem.data.v_f,
            problem.data.v_b_friction,
            state.scratch,
            state.inequality_projected_diagonal,
            delassus.regularization,
            problem.data.njc,
            bilateral_vio,
            state.bilateral_response_mio,
            state.bilateral_response_stride,
            state.bilateral_coupling,
            state.bilateral_response,
            state.bilateral_delta,
        ]
        if cooperative_articulation:
            kernel_inputs += [state.bilateral_response_factor, state.s, wp.bool(enable_compact_schur)]
        else:
            kernel_inputs.append(wp.bool(path.use_schur_complement))
        kernel_inputs.extend(
            [
                state.inequality_num_colors,
                state.inequality_ids_by_color,
                state.inequality_color_starts,
                state.inequality_group_starts,
                state.inequality_tangent_cross,
                block_iteration,
                path.data.config,
                *([path.data.status] if cooperative_articulation else []),
                path.body_space,
                path.data.solution.lambdas,
            ]
        )
    if cooperative_articulation and enable_compact_schur:
        # Spread independent entries across more blocks for small batches.
        # Keep each entry's arithmetic unchanged before the sequential sweeps.
        schur_workers = 4096 if path.size.num_worlds <= 16 else 128
        wp.launch(
            kernel=_prepare_full_sparse_unilateral_schur,
            dim=path.size.num_worlds * schur_workers,
            inputs=[
                *common_inputs,
                jacobians.bounded_constraint_nzb_offsets,
                jacobians.limit_constraint_nzb_offsets,
                jacobians.contact_constraint_nzb_offsets,
                state.limit_indices,
                state.contact_indices,
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.bcio,
                problem.data.lio,
                problem.data.cio,
                problem.data.vio,
                # Column scale, with the body share of decoupled joint rows
                path.decoupled_rows.row_scale(problem),
                problem.data.v_f,
                delassus.regularization,
                problem.data.njc,
                state.bilateral_response_mio,
                state.bilateral_response_stride,
                state.bilateral_response_factor,
                state.s,
                path.body_space,
                path.data.solution.lambdas,
                schur_workers,
                *path.decoupled_rows.inputs(problem),
            ],
            device=path.device,
            block_dim=128,
        )
    if forward_bilateral:
        wp.launch(
            _add_forward_bilateral_gradient,
            dim=(
                path.size.num_worlds,
                path.size.max_of_num_bounded_joint_cts
                + path.size.max_of_max_limits
                + 3 * path.size.max_of_max_contacts,
                32,
            ),
            inputs=[
                problem.data.dim,
                problem.data.njc,
                problem.data.vio,
                path.data.bilateral_operator.info.vio,
                state.bilateral_response_mio,
                state.bilateral_response,
                path.bilateral_solver._y,
                state.s,
            ],
            device=path.device,
            block_dim=128,
        )
    if parallel_contact_path:
        wp.launch(
            kernel=_select_parallel_contact_colors,
            dim=1,
            inputs=[
                problem.data.nc,
                state.inequality_num_colors,
                _CONTACT_PAIR_SORT_MIN_CAPACITY,
                _PARALLEL_CONTACT_MAX_COLORS,
                path.parallel_contact_colors,
            ],
            device=path.device,
        )
        base_sweeps = path.max_inequality_sweeps_per_iteration
        alternating_iterations = path.max_alternating_iterations
        tangent_sweeps = base_sweeps * alternating_iterations // 2
        total_sweeps = (base_sweeps + 1) * alternating_iterations + tangent_sweeps + 1
        group_dim = path.size.max_of_num_bodies + 1
        group_width = _parallel_contact_group_width(path.device.sm_count, group_dim)
        for sweep in range(total_sweeps):
            for color_ordinal in range(_PARALLEL_CONTACT_MAX_COLORS):
                node_inputs = kernel_inputs.copy()
                node_inputs[parallel_mode_offset + 1] = wp.bool(True)
                node_inputs[parallel_mode_offset + 2] = int32(sweep)
                node_inputs[parallel_mode_offset + 3] = int32(color_ordinal)
                node_inputs[parallel_mode_offset + 4] = group_dim
                node_inputs[parallel_mode_offset + 5] = int32(group_width)
                wp.launch(
                    kernel=kernel,
                    dim=group_dim * group_width,
                    inputs=node_inputs,
                    device=path.device,
                    block_dim=64,
                )
    if cooperative_articulation and enable_compact_schur:
        compact_inputs = [
            state.limit_indices,
            state.contact_indices,
            problem.data.nbc,
            problem.data.nl,
            problem.data.nc,
            problem.data.bcio,
            problem.data.lio,
            problem.data.cio,
            problem.data.iio,
            problem.data.bcgo,
            problem.data.lcgo,
            problem.data.ccgo,
            problem.data.vio,
            problem.data.mu,
            problem.data.bound_lower,
            problem.data.bound_upper,
            problem.data.P,
            problem.data.v_b_friction,
            state.scratch,
            state.inequality_projected_diagonal,
            problem.data.njc,
            state.bilateral_response_mio,
            state.bilateral_response_stride,
            state.bilateral_response_factor,
            state.s,
            state.inequality_num_colors,
            state.inequality_ids_by_color,
            state.inequality_color_starts,
            state.inequality_group_starts,
            path.data.config,
            path.data.status,
            path.data.solution.lambdas,
        ]
        fallback_inputs = compact_inputs
        if path.effort_limit_condensation is not None:
            fallback_inputs = list(compact_inputs)
            fallback_inputs[4] = path.effort_limit_condensation.prepare_candidates(compact_inputs)
        for max_rows in COMPACT_SCHUR_PGS_TIERS:
            wp.launch(
                kernel=make_compact_schur_pgs_kernel(max_rows),
                dim=path.size.num_worlds * 32,
                inputs=fallback_inputs,
                device=path.device,
                block_dim=COMPACT_SCHUR_PGS_BLOCK_DIM,
            )
        if path.effort_limit_condensation is not None:
            path.effort_limit_condensation.publish(compact_inputs)
    if kernel == _solve_scc_sparse_inequalities_pgs:
        kernel_inputs.extend(body_inputs)
    if kernel in (_solve_scc_sparse_inequalities_pgs, _solve_scc_sparse_inequalities_pgs_cooperative):
        # The row scale also scales the body impulse of bounded rows, with the body share of decoupled joint rows
        kernel_inputs.extend(path.decoupled_rows.inputs(problem))
    if kernel == _solve_scc_sparse_inequalities_pgs:
        kernel_inputs.append(wp.bool(path.deterministic))
    wp.launch(
        kernel=kernel,
        dim=world_count * threads_per_world,
        inputs=kernel_inputs,
        device=path.device,
        block_dim=threads_per_world,
    )


def _solve_sparse_inequality_pgs(path: SparseSCCPath, problem: DualProblem) -> None:
    delassus = _get_sparse_delassus(problem)
    delassus.diagonal(path.data.state.scratch)
    _prepare_sparse_inequality_pgs(path, problem)
    # Inequality-only solves need no host work between PGS blocks.
    for block_iteration in (_FUSED_INEQUALITY_BLOCK,):
        _launch_sparse_inequality_pgs(path, problem, block_iteration)
    _compute_sparse_solution_vectors(path, problem)
    wp.launch(
        kernel=_set_scc_direct_status_iterations,
        dim=path.size.num_worlds,
        inputs=[problem.data.nbc, problem.data.nl, problem.data.nc, path.data.config, False, path.data.status],
        device=path.device,
    )


def _get_sparse_delassus(problem: DualProblem) -> BlockSparseMatrixFreeDelassusOperator:
    delassus = problem.delassus
    if not isinstance(delassus, BlockSparseMatrixFreeDelassusOperator):
        raise TypeError("Sparse SCC requires a `BlockSparseMatrixFreeDelassusOperator`.")
    return delassus


def _compute_sparse_solution_vectors(path: SparseSCCPath, problem: DualProblem) -> None:
    state = path.data.state
    problem.delassus.matvec(
        x=path.data.solution.lambdas,
        y=state.v_aug,
        world_mask=path.all_worlds_mask,
    )
    wp.launch(
        kernel=_compute_scc_sparse_solution_vectors,
        dim=(path.size.num_worlds, path.size.max_of_max_total_cts),
        inputs=[
            problem.data.dim,
            problem.data.vio,
            problem.data.v_f,
            state.s,
            state.v_aug,
            path.data.solution.v_plus,
        ],
        device=path.device,
    )


def _sparse_bilateral_matvec(path: SparseSCCPath, problem: DualProblem) -> None:
    """Evaluate the bilateral rows needed by the matrix-free RHS solve."""
    delassus = _get_sparse_delassus(problem)
    state = path.data.state
    regularization = delassus.regularization
    body_space = path.body_space
    bsm = delassus.bsm
    if bsm is None:
        raise RuntimeError("Sparse SCC row products require initialized Delassus sparse operators.")

    # Evaluate bilateral rows of D * lambda = J * M^-1 * J^T * lambda + R * lambda
    # without materializing the Delassus matrix.
    delassus.apply_jacobian_transpose(path.data.solution.lambdas, body_space, path.all_worlds_mask)
    state.v_aug.zero_()
    if path.deterministic:
        # A standalone matvec can precede the first solve (and its lazy prepare).
        if path.bilateral_row_nzb_topology is None:
            _build_sparse_bilateral_row_nzb_topology(path, problem)
        kernel = _gather_sparse_bilateral_gemv
        width = path.size.max_of_num_bilateral_joint_cts
        topology = path.bilateral_row_nzb_topology
    else:
        kernel = _sparse_bilateral_gemv
        width = bsm.max_of_num_nzb
        topology = (bsm.num_nzb, bsm.nzb_start)
    wp.launch(
        kernel=kernel,
        dim=(bsm.num_matrices, width),
        inputs=[
            *topology,
            bsm.nzb_coords,
            bsm.nzb_values,
            bsm.row_start,
            bsm.col_start,
            problem.data.njc,
            regularization,
            body_space,
            state.v_aug,
            path.data.solution.lambdas,
            *path.decoupled_rows.inputs(problem),
        ],
        device=path.device,
    )


def _factor_sparse_bilateral_block(path: SparseSCCPath, problem: DualProblem) -> None:
    """Assemble and factor the bilateral block with the selected LDL or LLT backend."""
    operator = path.data.bilateral_operator
    operator.info.dim = path.data.bilateral_dim
    if isinstance(path.bilateral_solver, LDLBlockSparseSolver):
        sparse_factor.factor_sparse(path, problem)
    elif isinstance(path.bilateral_solver, LLTBlockedRCMSolver):
        path.bilateral_solver.compute_sparse(
            lambda matrix, inverse: _assemble_sparse_bilateral_block(path, problem, matrix, inverse)
        )
    else:
        _assemble_sparse_bilateral_block(path, problem, operator.mat)
        path.bilateral_solver.compute(A=operator.mat)
        if path.bilateral_inverse is not None:
            wp.launch_tiled(
                _invert_small_bilateral_block,
                dim=path.size.num_worlds,
                inputs=[
                    operator.info.dim,
                    path.bilateral_solver.L,
                    path.bilateral_lower_inverse,
                    path.bilateral_inverse,
                ],
                block_dim=128,
                device=path.device,
            )


def _assemble_sparse_bilateral_block(
    path: SparseSCCPath,
    problem: DualProblem,
    matrix: wp.array2d[float32],
    inverse: wp.array[int32] | None = None,
) -> None:
    """Assemble the bilateral matrix directly in the requested row ordering."""
    operator = path.data.bilateral_operator
    state = path.data.state
    if path.bilateral_nzb_pairs is None:
        raise RuntimeError("Sparse SCC topology is not prepared. Call `SparseSCCPath.prepare()` before solving.")
    pair_wid, pair_row, pair_col, pair_bid, pair_i, pair_j = path.bilateral_nzb_pairs
    state.bilateral_preconditioner.zero_()
    problem.delassus.diagonal(state.scratch)

    jacobian = problem.delassus.constraint_jacobian
    wp.launch(
        kernel=_set_sparse_bilateral_diagonal,
        dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
        inputs=[
            problem.data.njc,
            problem.data.vio,
            operator.info.maxdim,
            operator.info.vio,
            state.scratch,
            state.kinematic_cts_offset,
            state.redundant_shifts,
            matrix,
            state.bilateral_preconditioner,
            inverse if inverse is not None else operator.info.vio,
            inverse is not None,
        ],
        device=path.device,
    )
    if pair_wid.size > 0:
        # Each entry has one writer, and entries outside the structural pairs
        # are never written, so the dense matrix needs no clearing.
        wp.launch(
            kernel=_build_sparse_bilateral_block,
            dim=path.bilateral_entry_starts.size - 1,
            inputs=[
                path.model.bodies.inv_m_i,
                path.model_data.bodies.inv_I_i,
                path.bilateral_entry_starts,
                pair_wid,
                pair_row,
                pair_col,
                pair_bid,
                pair_i,
                pair_j,
                jacobian.nzb_values,
                operator.info.maxdim,
                operator.info.vio,
                state.bilateral_preconditioner,
                matrix,
                inverse if inverse is not None else operator.info.vio,
                inverse is not None,
            ],
            device=path.device,
        )


def group_bilateral_pairs(pairs: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[int]]:
    """Sort bilateral body pairs by matrix entry and return each entry's first pair.

    Args:
        pairs: Parallel ``(world, row, col, body, block_i, block_j)`` sequences.

    Returns:
        The reordered sequences and ``entry_starts``, whose consecutive values
        delimit the pairs of one ``(world, row, col)`` entry; the last value is
        the pair count. ``_build_sparse_bilateral_block`` writes each entry once.
    """
    count = len(pairs[0])
    order = sorted(range(count), key=lambda pair: (pairs[0][pair], pairs[1][pair], pairs[2][pair]))
    pairs = [[int(values[pair]) for pair in order] for values in pairs]
    keys = list(zip(pairs[0], pairs[1], pairs[2], strict=True))
    entry_starts = [pair for pair in range(count) if pair == 0 or keys[pair] != keys[pair - 1]]
    entry_starts.append(count)
    return pairs, entry_starts


def _build_sparse_bilateral_pairs(path: SparseSCCPath, problem: DualProblem) -> None:
    """Cache joint Jacobian block pairs that contribute to the bilateral matrix."""
    jacobian = problem.delassus.constraint_jacobian
    counts = path.jacobians.joint_constraint_nzb_count.numpy().tolist()
    starts = jacobian.nzb_start.numpy().tolist()
    coords = jacobian.nzb_coords.numpy()
    joint_counts = problem.data.njc.numpy().tolist()
    body_offsets = path.model.info.bodies_offset.numpy().tolist()

    world_count = len(counts)
    reuse_layout = False
    if world_count > 1 and counts[0] > 0:
        count = counts[0]
        first_coords = coords[starts[0] : starts[0] + count]
        # Compare slices in storage order to preserve the order of contributions
        # to each entry. Check one world at a time to bound temporary memory.
        reuse_layout = all(
            counts[wid] == count
            and joint_counts[wid] == joint_counts[0]
            and np.array_equal(coords[starts[wid] : starts[wid] + count], first_coords)
            for wid in range(1, world_count)
        )

    pair_wid: list[int] = []
    pair_row: list[int] = []
    pair_col: list[int] = []
    pair_bid: list[int] = []
    pair_i: list[int] = []
    pair_j: list[int] = []
    for wid in range(1 if reuse_layout else world_count):
        start = starts[wid]
        njc = joint_counts[wid]
        world_coords = coords[start : start + counts[wid]].tolist()
        blocks_by_body: dict[int, list[tuple[int, int]]] = {}
        for local_block, (row, body_col) in enumerate(world_coords):
            if row < njc:
                blocks_by_body.setdefault(body_col, []).append((start + local_block, row))
        for local_i, (row, body_col) in enumerate(world_coords):
            nzb_i = start + local_i
            if row >= njc:
                continue
            # Only blocks on the same body can contribute; retain storage
            # order within each group to preserve accumulation order.
            for nzb_j, col in blocks_by_body[body_col]:
                if row < col:
                    pair_wid.append(wid)
                    pair_row.append(row)
                    pair_col.append(col)
                    pair_bid.append(body_offsets[wid] + body_col // 6)
                    pair_i.append(nzb_i)
                    pair_j.append(nzb_j)

    pairs, entry_starts = group_bilateral_pairs((pair_wid, pair_row, pair_col, pair_bid, pair_i, pair_j))
    if reuse_layout:
        # Grouping already orders entries within a world. Expand in world order,
        # translating the first world's absolute body and block indices.
        worlds = np.arange(world_count, dtype=np.int32)
        body_delta = np.asarray(body_offsets[:world_count], dtype=np.int32) - body_offsets[0]
        block_delta = np.asarray(starts[:world_count], dtype=np.int32) - starts[0]
        _, rows, cols, bodies, blocks_i, blocks_j = (np.asarray(values, dtype=np.int32) for values in pairs)
        pair_count = rows.size
        pairs = (
            np.repeat(worlds, pair_count),
            np.tile(rows, world_count),
            np.tile(cols, world_count),
            (body_delta[:, None] + bodies).ravel(),
            (block_delta[:, None] + blocks_i).ravel(),
            (block_delta[:, None] + blocks_j).ravel(),
        )
        world_pair_starts = worlds * pair_count
        entry_starts = np.append(
            (world_pair_starts[:, None] + np.asarray(entry_starts[:-1], dtype=np.int32)).ravel(),
            np.int32(world_count * pair_count),
        )

    path.bilateral_nzb_pairs = tuple(wp.array(values, dtype=int32, device=path.device) for values in pairs)
    path.bilateral_entry_starts = wp.array(entry_starts, dtype=int32, device=path.device)


def _build_sparse_bilateral_row_nzb_topology(path: SparseSCCPath, problem: DualProblem) -> None:
    """Cache bilateral and bounded joint blocks by constraint row in storage order."""
    jacobian = problem.delassus.constraint_jacobian
    counts = path.jacobians.joint_constraint_nzb_count.numpy().tolist()
    matrix_starts = jacobian.nzb_start.numpy().tolist()
    coords = jacobian.nzb_coords.numpy()
    joint_counts = (problem.data.njc.numpy() + problem.data.nbc.numpy()).tolist()

    world_row_offsets = []
    row_starts = [0]
    row_nzb_indices = []
    row_offset = 0
    for count, matrix_start, njc in zip(counts, matrix_starts, joint_counts, strict=True):
        world_row_offsets.append(row_offset)
        blocks_by_row = [[] for _ in range(njc)]
        for local_block, (row, _) in enumerate(coords[matrix_start : matrix_start + count].tolist()):
            if 0 <= row < njc:
                blocks_by_row[row].append(matrix_start + local_block)
        for row_blocks in blocks_by_row:
            row_nzb_indices.extend(row_blocks)
            row_starts.append(len(row_nzb_indices))
        row_offset += njc

    path.bilateral_row_nzb_topology = tuple(
        wp.array(values, dtype=int32, device=path.device) for values in (world_row_offsets, row_starts, row_nzb_indices)
    )


def _can_use_fused_bilateral_inverse(path: SparseSCCPath) -> bool:
    """Return whether the matrix-free inverse solve owns each world's complete RHS."""
    return (
        not getattr(path, "deterministic", False)
        and path.bilateral_inverse is not None
        and not path.data.state._sparse_coupling_allocated
        and path.device.is_cuda
        and path.size.max_of_num_body_dofs <= 1024
    )


def _sparse_alternating_world_batch_size(path: SparseSCCPath) -> int:
    """Bound inverse working sets so repeated solves can reuse the GPU cache."""
    worlds = path.size.num_worlds
    if (
        worlds <= _MAX_ALTERNATING_BATCH_WORLDS
        or path.size.max_of_max_contacts >= 2048
        or not _can_use_fused_bilateral_inverse(path)
    ):
        return max(1, worlds)
    rows = max(1, path.size.max_of_num_bilateral_joint_cts)
    # Reserve at most 64 MiB for inverse data, leaving cache room for Jacobians
    # and iterates. Power-of-two batches keep common replicated layouts aligned.
    capacity = min(_MAX_ALTERNATING_BATCH_WORLDS, _ALTERNATING_BATCH_INVERSE_ENTRIES // (rows * rows))
    return 1 << (max(1, capacity).bit_length() - 1)


def _solve_sparse_bilateral_block(
    path: SparseSCCPath,
    problem: DualProblem,
    active_dim: wp.array[int32] | None = None,
    forward_only: bool = False,
    compact_coupling: bool = False,
    *,
    world_start: int = 0,
    world_count: int | None = None,
    joint_blocks: JointBlockSolver | None = None,
) -> None:
    if world_count is None:
        world_count = path.size.num_worlds
    operator = path.data.bilateral_operator
    state = path.data.state
    solver = path.bilateral_solver
    if not forward_only and _can_use_fused_bilateral_inverse(path):
        delassus = _get_sparse_delassus(problem)
        if delassus._needs_update:
            delassus.update()
        transpose = delassus._transpose_op_matrix
        column_major = delassus._col_major_jacobian is not None
        values = transpose.nzb_values
        if column_major:
            values = wp.array(ptr=values.ptr, shape=(values.size,), dtype=vec6f, device=path.device)
        body_capacity = 1 << (max(1, path.size.max_of_num_body_dofs) - 1).bit_length()
        wp.launch(
            make_sparse_bilateral_inverse_kernel(body_capacity),
            dim=(world_count, 128),
            inputs=[
                problem.data.vio,
                problem.data.njc,
                problem.data.v_f,
                operator.info.dim if active_dim is None else active_dim,
                operator.info.vio,
                state.bilateral_preconditioner,
                path.bilateral_inverse,
                state.bilateral_rhs,
                state.bilateral_solution,
                path.data.solution.lambdas,
                transpose.num_nzb,
                transpose.nzb_start,
                transpose.nzb_coords,
                values,
                transpose.row_start,
                transpose.max_cols,
                column_major,
                *path.bilateral_row_nzb_topology,
                delassus.bsm.nzb_coords,
                delassus.bsm.nzb_values,
                world_start,
                *path.decoupled_rows.inputs(problem),
            ],
            device=path.device,
            block_dim=128,
        )
        return
    if world_start != 0 or world_count != path.size.num_worlds:
        raise ValueError("World batches require the fused matrix-free bilateral inverse solve.")
    if not state._sparse_coupling_allocated:
        wp.launch(
            _zero_bilateral_lambdas,
            dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
            inputs=[problem.data.njc, problem.data.vio, path.data.solution.lambdas],
            device=path.device,
        )
        _sparse_bilateral_matvec(path, problem)
        wp.launch(
            _build_sparse_bilateral_rhs_from_matvec,
            dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
            inputs=[
                problem.data.vio,
                problem.data.njc,
                problem.data.v_f,
                state.v_aug,
                operator.info.vio,
                state.bilateral_preconditioner,
                state.bilateral_rhs,
            ],
            device=path.device,
        )
    if (
        state._sparse_coupling_allocated
        and path.device.is_cuda
        and isinstance(solver, LLTBlockedSolver)
        and solver._solve_block_dim % 32 == 0
        and not forward_only
    ):
        wp.launch(
            make_sparse_bilateral_solve_kernel(solver._solve_block_size),
            dim=(path.size.num_worlds, solver._solve_block_dim),
            inputs=[
                problem.data.vio,
                problem.data.njc,
                problem.data.v_f,
                problem.data.dim,
                state.bilateral_response_mio,
                state.bilateral_response_stride,
                state.bilateral_coupling,
                path.data.solution.lambdas,
                compact_coupling,
                operator.info.dim if active_dim is None else active_dim,
                operator.info.vio,
                state.bilateral_preconditioner,
                solver.L,
                solver._y,
                state.bilateral_rhs,
                state.bilateral_solution,
            ],
            device=path.device,
            block_dim=solver._solve_block_dim,
        )
        return
    if joint_blocks is not None and path.packed_coupling is not None:
        path.packed_coupling.build_rhs(path, problem)
    elif state._sparse_coupling_allocated:
        # Wider row groups improve coupling loads in GPU-saturating batches.
        workers = (16 if path.size.num_worlds >= 2048 else 8) if path.device.is_cuda else 1
        wp.launch(
            kernel=_build_sparse_bilateral_rhs,
            dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts, workers),
            inputs=[
                problem.data.vio,
                problem.data.njc,
                problem.data.v_f,
                problem.data.dim,
                state.bilateral_response_mio,
                state.bilateral_response_stride,
                state.bilateral_coupling,
                path.data.solution.lambdas,
                compact_coupling,
                workers,
                operator.info.vio,
                state.bilateral_preconditioner,
                state.bilateral_rhs,
            ],
            device=path.device,
            block_dim=128 if path.device.is_cuda else 1,
        )
    if forward_only:
        wp.launch(
            _zero_bilateral_lambdas,
            dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
            inputs=[problem.data.njc, problem.data.vio, path.data.solution.lambdas],
            device=path.device,
        )
        solver = path.bilateral_solver
        info = operator.info
        wp.launch(
            make_llt_blocked_rcm_solve_kernel(solver.block_size, True, False),
            dim=(path.size.num_worlds, solver._solve_block_dim),
            inputs=[
                info.dim,
                solver._stride(),
                info.vio,
                solver.tile_pattern_offsets,
                solver.P,
                solver.L,
                solver.tile_pattern,
                state.bilateral_rhs,
                solver._y,
                solver._x_hat,
                state.bilateral_solution,
            ],
            device=path.device,
            block_dim=solver._solve_block_dim,
        )
        return
    if path.bilateral_inverse is not None:
        info = operator.info
        wp.launch(
            _apply_small_bilateral_inverse,
            dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
            inputs=[
                info.dim if active_dim is None else active_dim,
                info.vio,
                path.bilateral_inverse,
                state.bilateral_rhs,
                problem.data.vio,
                problem.data.njc,
                state.bilateral_preconditioner,
                state.bilateral_solution,
                path.data.solution.lambdas,
            ],
            device=path.device,
        )
        return
    full_dim = operator.info.dim
    if active_dim is not None:
        operator.info.dim = active_dim
    try:
        if joint_blocks is None:
            path.bilateral_solver.solve(b=state.bilateral_rhs, x=state.bilateral_solution)
        else:
            joint_blocks.solve(state.bilateral_rhs, state.bilateral_solution, operator.info.dim)
    finally:
        operator.info.dim = full_dim
    wp.launch(
        kernel=_scatter_bilateral_solution,
        dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
        inputs=[
            problem.data.vio,
            problem.data.njc,
            operator.info.vio,
            state.bilateral_preconditioner,
            state.bilateral_solution,
            path.data.solution.lambdas,
        ],
        device=path.device,
    )


def _solve_sparse_with_bilateral_direct_block(path: SparseSCCPath, problem: DualProblem) -> None:
    """Solve coupled sparse bilateral and unilateral constraint blocks."""
    if not path.use_schur_complement:
        _solve_sparse_with_bilateral_alternation(path, problem)
        return

    blocks = path.joint_block_solver
    if blocks is None or not path.device.is_capturing:
        _solve_sparse_with_bilateral_schur_complement(path, problem)
        return

    # Validate the alternative factor before changing impulses. Any unsupported
    # world sends the entire batch through the existing factorization and retry.
    # Resolve host-cached operator updates outside the conditional so both
    # branches see current values on every replay.
    delassus = _get_sparse_delassus(problem)
    if delassus._needs_update:
        delassus.update()
    path.data.bilateral_operator.info.dim = path.data.bilateral_dim
    blocks.assemble(path, problem)
    blocks.prepare(path, problem)
    wp.capture_if(
        blocks.failure,
        on_true=lambda: _solve_sparse_with_bilateral_schur_complement(path, problem),
        on_false=lambda: _solve_sparse_with_bilateral_schur_complement(path, problem, joint_blocks=blocks),
    )


def _solve_sparse_with_bilateral_alternation(path: SparseSCCPath, problem: DualProblem) -> None:
    """Alternate direct bilateral solves with projected sparse unilateral sweeps."""
    state = path.data.state
    _factor_sparse_bilateral_block(path, problem)
    if not path.has_unilateral_constraints:
        _solve_sparse_bilateral_block(path, problem)
        _compute_sparse_solution_vectors(path, problem)
        return
    if not _can_use_sparse_colored_inequalities(path):
        raise RuntimeError(_SPARSE_INEQUALITY_TOPOLOGY_ERROR)

    wp.launch(
        kernel=_initialize_scc_status,
        dim=path.size.num_worlds,
        inputs=[path.data.config, path.data.status],
        device=path.device,
    )
    _prepare_sparse_inequality_pgs(path, problem)
    if state._sparse_coupling_allocated:
        _assemble_sparse_bilateral_coupling(path, problem, False)
    _solve_sparse_bilateral_block(path, problem)
    max_unilateral_rows = (
        path.size.max_of_num_bounded_joint_cts + path.size.max_of_max_limits + 3 * path.size.max_of_max_contacts
    )
    wp.launch(
        kernel=_cache_sparse_projected_diagonal,
        dim=(path.size.num_worlds, max_unilateral_rows),
        inputs=[
            problem.data.dim,
            problem.data.njc,
            problem.data.vio,
            problem.data.P,
            state.scratch,
            state.bilateral_response_mio,
            state.bilateral_response_stride,
            state.bilateral_coupling,
            state.bilateral_response,
            False,
            path.data.solution.lambdas,
            state.v_aug,
            state.inequality_projected_diagonal,
            state.bilateral_response_factor,
            False,
        ],
        device=path.device,
    )
    batch_size = _sparse_alternating_world_batch_size(path)
    for world_start in range(0, path.size.num_worlds, batch_size):
        world_count = min(batch_size, path.size.num_worlds - world_start)
        for block_iteration in range(path.max_alternating_iterations):
            _launch_sparse_inequality_pgs(
                path, problem, block_iteration, world_start=world_start, world_count=world_count
            )
            if path.should_solve_bilateral_after_block(block_iteration):
                # Active dimensions depend only on configuration and iteration,
                # so the global mask can be reused by each independent batch.
                path.set_bilateral_active_dim(problem, block_iteration)
                _solve_sparse_bilateral_block(
                    path,
                    problem,
                    active_dim=state.bilateral_active_dim,
                    world_start=world_start,
                    world_count=world_count,
                )

    path.set_bilateral_active_dim(problem, -1)
    _solve_sparse_bilateral_block(path, problem, active_dim=state.bilateral_active_dim)
    wp.launch(
        kernel=_set_scc_direct_status_iterations,
        dim=path.size.num_worlds,
        inputs=[problem.data.nbc, problem.data.nl, problem.data.nc, path.data.config, False, path.data.status],
        device=path.device,
    )
    _compute_sparse_solution_vectors(path, problem)


def _solve_sparse_with_bilateral_schur_complement(
    path: SparseSCCPath, problem: DualProblem, *, joint_blocks: JointBlockSolver | None = None
) -> None:
    """Eliminate bilateral rows from projected sparse unilateral sweeps."""
    state = path.data.state
    max_joint_rows = path.size.max_of_num_bilateral_joint_cts
    max_unilateral_rows = (
        path.size.max_of_num_bounded_joint_cts + path.size.max_of_max_limits + 3 * path.size.max_of_max_contacts
    )
    use_permutation = isinstance(path.bilateral_solver, LLTBlockedRCMSolver)
    permutation = path.bilateral_solver.P if use_permutation else state.dummy_permutation
    enable_compact_schur = (
        path.device.is_cuda and path.size.max_of_num_bilateral_joint_cts >= 32 and path.max_alternating_iterations >= 4
    )
    cooperative_fused_pgs = _can_use_cooperative_articulation(path)
    reuse_forward_bilateral = (
        joint_blocks is None
        and enable_compact_schur
        and cooperative_fused_pgs
        and use_permutation
        and path.size.num_worlds == 1
        and max_unilateral_rows <= max_joint_rows
    )
    # Full compact sweeps need only Y^T y, so defer back-substitution until
    # the final impulses are known. Larger compact systems use body gathers.
    forward_bilateral = path.has_unilateral_constraints and reuse_forward_bilateral and max_unilateral_rows <= 512
    if joint_blocks is None:
        _factor_sparse_bilateral_block(path, problem)
    if not path.has_unilateral_constraints:
        _solve_sparse_bilateral_block(path, problem, joint_blocks=joint_blocks)
        _compute_sparse_solution_vectors(path, problem)
        return

    wp.launch(
        kernel=_initialize_scc_status,
        dim=path.size.num_worlds,
        inputs=[
            path.data.config,
            path.data.status,
        ],
        device=path.device,
    )
    if not _can_use_sparse_colored_inequalities(path):
        raise RuntimeError(_SPARSE_INEQUALITY_TOPOLOGY_ERROR)
    _prepare_sparse_inequality_pgs(path, problem)

    if joint_blocks is not None and path.packed_coupling is not None:
        path.packed_coupling.assemble(path, problem)
    else:
        _assemble_sparse_bilateral_coupling(path, problem, enable_compact_schur)
    state.bilateral_delta.zero_()
    _solve_sparse_bilateral_block(
        path, problem, forward_only=forward_bilateral, compact_coupling=enable_compact_schur, joint_blocks=joint_blocks
    )
    if isinstance(path.bilateral_solver, LDLBlockSparseSolver):
        sparse_factor.response_sparse(path, problem, enable_compact_schur)
    else:
        factor = path.bilateral_solver.L
        response_kernel = _solve_bilateral_unilateral_response
        response_block_dim = 1
        response_tasks_per_world = 0
        response_dim = path.size.num_worlds
        if path.device.is_cuda and joint_blocks is None:
            response_kernel = _solve_bilateral_unilateral_response_cooperative
            # Pack independent warp workers to avoid limiting occupancy to one warp per block.
            response_block_dim = 256 if path.size.num_worlds >= 128 else 128
            response_tasks_per_world = min(32, (max_unilateral_rows + 1) // 2)
            response_dim = path.size.num_worlds * response_tasks_per_world * 32
            wp.launch(
                kernel=_find_bilateral_factor_row_start_rcm if use_permutation else _find_bilateral_factor_row_start,
                dim=(path.size.num_worlds, max_joint_rows),
                inputs=[
                    problem.data.njc,
                    path.data.bilateral_operator.info.maxdim,
                    path.data.bilateral_operator.info.vio,
                    factor,
                    state.bilateral_factor_row_start,
                    *(
                        [
                            path.bilateral_solver.tile_pattern_offsets,
                            path.bilateral_solver.tile_pattern,
                            path.bilateral_solver.block_size,
                        ]
                        if use_permutation
                        else []
                    ),
                ],
                device=path.device,
            )
        # Independent columns amortize their serial work only in large batches.
        use_scalar_response = enable_compact_schur and use_permutation and path.size.num_worlds >= 2048
        if joint_blocks is not None:
            joint_blocks.response(path, problem, coupling=path.packed_coupling)
        elif use_scalar_response:
            wp.launch(
                kernel=_solve_bilateral_unilateral_response_compact,
                dim=(path.size.num_worlds, 128),
                inputs=[
                    problem.data.dim,
                    problem.data.njc,
                    path.data.bilateral_operator.info.maxdim,
                    path.data.bilateral_operator.info.vio,
                    state.bilateral_preconditioner,
                    factor,
                    permutation,
                    state.bilateral_response_mio,
                    state.bilateral_response_stride,
                    state.bilateral_coupling,
                    state.bilateral_response,
                    state.bilateral_factor_row_start,
                ],
                device=path.device,
                block_dim=128,
            )
        # Small batches need more independent column groups; wider tiles amortize
        # factor loads in larger batches. Very large batches use scalar columns.
        use_tiled_response = (
            joint_blocks is None
            and enable_compact_schur
            and use_permutation
            and path.bilateral_solver.block_size == 32
            and path.size.num_worlds < 2048
        )
        if use_tiled_response:
            response_width = 4 if path.size.num_worlds <= 16 else _RESPONSE_WIDTH
            wp.launch(
                kernel=make_response_kernel(response_width),
                dim=(path.size.num_worlds * ((max_unilateral_rows + response_width - 1) // response_width), 128),
                inputs=[
                    problem.data.dim,
                    problem.data.njc,
                    path.data.bilateral_operator.info.maxdim,
                    path.data.bilateral_operator.info.vio,
                    state.bilateral_preconditioner,
                    factor,
                    permutation,
                    state.bilateral_response_mio,
                    state.bilateral_response_stride,
                    state.bilateral_coupling,
                    state.bilateral_response,
                    path.bilateral_solver.tile_pattern_offsets,
                    path.bilateral_solver.tile_pattern,
                    max_unilateral_rows,
                ],
                device=path.device,
                block_dim=128,
            )
        if joint_blocks is None:
            wp.launch(
                kernel=response_kernel,
                dim=response_dim,
                inputs=[
                    problem.data.dim,
                    problem.data.njc,
                    path.data.bilateral_operator.info.maxdim,
                    path.data.bilateral_operator.info.vio,
                    state.bilateral_preconditioner,
                    factor,
                    permutation,
                    use_permutation,
                    state.bilateral_response_mio,
                    state.bilateral_response_stride,
                    state.bilateral_coupling,
                    state.bilateral_response_factor,
                    state.bilateral_response,
                    *(
                        [
                            0,
                            response_tasks_per_world,
                            enable_compact_schur,
                            state.bilateral_factor_row_start,
                            use_scalar_response or use_tiled_response,
                        ]
                        if path.device.is_cuda
                        else []
                    ),
                ],
                device=path.device,
                block_dim=response_block_dim,
            )
    if enable_compact_schur:
        # Expose more independent Gram tiles when there are few worlds.
        if path.size.num_worlds > 16:
            wp.launch(
                kernel=_assemble_compact_unilateral_schur_blocked,
                dim=(path.size.num_worlds, 256),
                inputs=[
                    problem.data.dim,
                    problem.data.njc,
                    problem.data.vio,
                    state.bilateral_response_mio,
                    state.bilateral_response_stride,
                    state.bilateral_response,
                    state.bilateral_response_factor,
                    state.s,
                ],
                device=path.device,
                block_dim=256,
            )
        if max_unilateral_rows > 128 or path.size.num_worlds <= 16:
            wp.launch(
                kernel=_assemble_compact_unilateral_schur_tiled,
                dim=(path.size.num_worlds, 16, 128),
                inputs=[
                    problem.data.dim,
                    problem.data.njc,
                    problem.data.vio,
                    state.bilateral_response_mio,
                    state.bilateral_response_stride,
                    state.bilateral_response,
                    state.bilateral_response_factor,
                    state.s,
                    16,
                    1 if path.size.num_worlds <= 16 else 129,
                ],
                device=path.device,
                block_dim=128,
            )
    wp.launch(
        kernel=_cache_sparse_projected_diagonal,
        dim=(path.size.num_worlds, max_unilateral_rows),
        inputs=[
            problem.data.dim,
            problem.data.njc,
            problem.data.vio,
            problem.data.P,
            state.scratch,
            state.bilateral_response_mio,
            state.bilateral_response_stride,
            state.bilateral_coupling,
            state.bilateral_response,
            True,
            path.data.solution.lambdas,
            state.v_aug,
            state.inequality_projected_diagonal,
            state.bilateral_response_factor,
            enable_compact_schur,
        ],
        device=path.device,
    )
    # A fixed bilateral response lets block-local barriers preserve colored GS across all sweeps.
    _launch_sparse_inequality_pgs(
        path,
        problem,
        _FUSED_BILATERAL_BLOCK,
        enable_compact_schur=enable_compact_schur,
        forward_bilateral=forward_bilateral,
    )

    # Update the cached forward solve by Y * delta_lambda, then back-substitute.
    # The single-world capacity bound guarantees a whitened response layout.
    if reuse_forward_bilateral:
        solver = path.bilateral_solver
        info = path.data.bilateral_operator.info
        wp.launch(
            _update_forward_bilateral_rhs,
            dim=(path.size.num_worlds, max_joint_rows, 32),
            inputs=[
                problem.data.dim,
                problem.data.njc,
                problem.data.vio,
                info.vio,
                state.bilateral_response_mio,
                state.bilateral_response,
                state.v_aug,
                path.data.solution.lambdas,
                solver._y,
            ],
            device=path.device,
            block_dim=128,
        )
        wp.launch(
            make_llt_blocked_rcm_solve_kernel(solver.block_size, False),
            dim=(path.size.num_worlds, solver._solve_block_dim),
            inputs=[
                info.dim,
                solver._stride(),
                info.vio,
                solver.tile_pattern_offsets,
                solver.P,
                solver.L,
                solver.tile_pattern,
                state.bilateral_rhs,
                solver._y,
                solver._x_hat,
                state.bilateral_solution,
            ],
            device=path.device,
            block_dim=solver._solve_block_dim,
        )
        wp.launch(
            _scatter_bilateral_solution,
            dim=(path.size.num_worlds, max_joint_rows),
            inputs=[
                problem.data.vio,
                problem.data.njc,
                info.vio,
                state.bilateral_preconditioner,
                state.bilateral_solution,
                path.data.solution.lambdas,
            ],
            device=path.device,
        )
    elif not cooperative_fused_pgs or enable_compact_schur:
        # Compact Schur stores whitened columns instead of full responses;
        # one fresh bilateral solve recovers the final joint impulses.
        path.set_bilateral_active_dim(problem, -1)
        _solve_sparse_bilateral_block(
            path,
            problem,
            active_dim=state.bilateral_active_dim,
            compact_coupling=enable_compact_schur,
            joint_blocks=joint_blocks,
        )
    else:
        wp.launch(
            kernel=_reconstruct_fused_bilateral_solution,
            dim=(path.size.num_worlds, path.size.max_of_num_bilateral_joint_cts),
            inputs=[
                problem.data.dim,
                problem.data.njc,
                problem.data.vio,
                path.data.bilateral_operator.info.vio,
                state.bilateral_response_mio,
                state.bilateral_response_stride,
                state.bilateral_response,
                state.v_aug,
                state.bilateral_delta,
                wp.bool(enable_compact_schur),
                path.data.solution.lambdas,
            ],
            device=path.device,
        )
    if not cooperative_fused_pgs:
        wp.launch(
            kernel=_set_scc_direct_status_iterations,
            dim=path.size.num_worlds,
            inputs=[
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                path.data.config,
                False,
                path.data.status,
            ],
            device=path.device,
        )
    _compute_sparse_solution_vectors(path, problem)


def _assemble_sparse_bilateral_coupling(path: SparseSCCPath, problem: DualProblem, compact_layout: bool) -> None:
    state = path.data.state
    max_unilateral_rows = (
        path.size.max_of_num_bounded_joint_cts + path.size.max_of_max_limits + 3 * path.size.max_of_max_contacts
    )
    delassus = _get_sparse_delassus(problem)
    if delassus._needs_update:
        delassus.update()
    bsm = delassus.bsm
    if path.bilateral_row_nzb_topology is None:
        raise RuntimeError("Sparse SCC topology is not prepared. Call `SparseSCCPath.prepare()` before solving.")
    world_row_offsets, row_starts, row_nzb_indices = path.bilateral_row_nzb_topology
    # One thread per column; split rows only when the batch is too small to fill the GPU.
    coupling_row_groups = max(1, min(32, (1 << 20) // (path.size.num_worlds * max_unilateral_rows)))
    wp.launch(
        kernel=_assemble_sparse_bilateral_unilateral_coupling,
        dim=(path.size.num_worlds, max_unilateral_rows, coupling_row_groups),
        inputs=[
            bsm.num_nzb,
            bsm.nzb_start,
            bsm.nzb_coords,
            bsm.nzb_values,
            delassus.constraint_jacobian.nzb_values,
            problem.data.dim,
            problem.data.njc,
            problem.data.nbc,
            problem.data.nl,
            problem.data.nc,
            problem.data.lio,
            problem.data.cio,
            problem.data.vio,
            # Column scale, with the body share of decoupled joint rows
            path.decoupled_rows.row_scale(problem),
            state.limit_indices,
            state.contact_indices,
            path.jacobians.limit_constraint_nzb_offsets,
            path.jacobians.contact_constraint_nzb_offsets,
            world_row_offsets,
            row_starts,
            row_nzb_indices,
            state.bilateral_response_mio,
            state.bilateral_response_stride,
            state.bilateral_coupling,
            coupling_row_groups,
            wp.bool(compact_layout),
            *path.decoupled_rows.inputs(problem),
        ],
        device=path.device,
    )
