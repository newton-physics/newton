# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Data containers for the Kamino SCC solver."""

from __future__ import annotations

import warp as wp

from ....config import SCCSolverConfig
from ...core.size import SizeKamino
from ...linalg import DenseLinearOperatorData
from ...linalg.core import dense_matrix_layout, validate_dense_matrix_shape
from ..common import DualSolution

wp.set_module_options({"enable_backward": False})

float32 = wp.float32
int32 = wp.int32
uint64 = wp.uint64
vec2f = wp.vec2f
vec2i = wp.vec2i


@wp.struct
class SCCConfigStruct:
    """On-device SCC solver configuration."""

    tolerance: float32
    """Tolerance for iterate-change stopping and terminal SCC residuals."""

    regularization: float32
    """Diagonal regularization used by projected Gauss-Seidel updates."""

    omega: float32
    """Projected Gauss-Seidel update relaxation."""

    max_alternating_iterations: int32
    """Outer projected-inequality blocks, with direct bilateral solves when available."""

    inequality_sweeps_per_iteration: int32
    """Projected sweeps for unilateral inequalities in each direct-bilateral block."""

    tangential_warmstart_scale: float32
    """Scale applied to cached tangential reactions before each solve."""

    bilateral_solve_interval: int32
    """Block iteration period for repeated direct bilateral solves."""


@wp.struct
class SCCStatus:
    """Per-world SCC convergence status after bilateral recovery.

    The terminal feasibility, bilateral, and complementarity checks use
    ``SCCSolverConfig.tolerance``, independently of the APGD natural-map
    tolerance. An inner or nonlinear APGD budget can be exhausted without
    determining the full-system ``converged`` flag; inspect ``apgd_residual``
    when requiring the APGD threshold as well. A failed APGD line search
    always prevents convergence.
    """

    converged: int32
    """Whether all terminal feasibility, equality, and complementarity residuals satisfy tolerance."""
    iterations: int32
    """Projected PGS sweeps or accepted APGD iterations across unilateral phases."""
    apgd_corrections: int32
    """Completed De Saxce fixed-point iterations across unilateral phases; zero for PGS."""
    apgd_backtracks: int32
    """Rejected APGD trial steps across unilateral phases; zero for PGS."""
    apgd_residual: float32
    """Last unilateral APGD phase's nonlinear natural-map residual; zero for PGS.

    Uses the fresh De Saxce correction at the relaxed impulse with a unit
    projection step and infinity norm. Budget exhaustion can leave this above
    ``SCCAPGDConfig.tolerance``. A failed line search sets it to ``3e38``.
    """
    apgd_line_search_failed: int32
    """Whether an APGD line search exhausted its budget or encountered non-finite data."""
    r_p: float32
    """Maximum primal box- and cone-feasibility residual."""
    r_d: float32
    """Maximum dual cone-feasibility and bilateral velocity residual."""
    r_c: float32
    """Maximum absolute impulse-velocity product, directional on box rows."""
    r_b: float32
    """Bilateral constraint-space velocity residual."""


class SCCInfo:
    """Optional terminal convergence diagnostics for each simulated world."""

    def __init__(self, size: SizeKamino | None = None):
        self.status: wp.array[SCCStatus] | None = None
        """Terminal SCC status, shape ``(num_worlds,)``."""
        if size is not None:
            self.finalize(size)

    def finalize(self, size: SizeKamino) -> None:
        """Allocate diagnostic arrays for a model size."""
        self.status = wp.zeros(shape=(size.num_worlds,), dtype=SCCStatus)

    def zero(self) -> None:
        """Reset diagnostics to zero."""
        self.status.zero_()


class SCCState:
    """Scratch arrays used by the SCC solver."""

    def __init__(self, size: SizeKamino | None = None):
        """Initialize SCC scratch storage and allocate per-world arrays when sizes are supplied."""
        self.sigma: wp.array[vec2f] | None = None
        """Zero proximal terms used when evaluating shared solution metrics."""
        self.v_aug: wp.array[float32] | None = None
        self.s: wp.array[float32] | None = None
        self.scratch: wp.array[float32] | None = None
        self.bilateral_rhs: wp.array[float32] | None = None
        self.bilateral_solution: wp.array[float32] | None = None
        self.bilateral_preconditioner: wp.array[float32] | None = None
        self.bilateral_active_dim: wp.array[int32] | None = None
        self.kinematic_cts_offset: wp.array[int32] | None = None
        """First kinematic joint row of each world, shape ``(num_worlds,)``."""
        self.redundant_shifts: wp.array2d[float32] | None = None
        """Shifts of the dropped redundant kinematic rows, shape ``(num_worlds, max_kinematic_rows)``.

        The covered rows get these shifts instead of the diagonal floor. Empty without the detection of redundant
        kinematic rows.
        """
        self.limit_indices: wp.array[int32] | None = None
        self.contact_indices: wp.array[int32] | None = None
        self.inequality_bodies: wp.array[vec2i] | None = None
        self.inequality_body_color_masks: wp.array[uint64] | None = None
        self.inequality_colors: wp.array[int32] | None = None
        self.inequality_num_colors: wp.array[int32] | None = None
        self.inequality_ids_by_color: wp.array[int32] | None = None
        self.inequality_color_starts: wp.array[int32] | None = None
        self.inequality_group_starts: wp.array[int32] | None = None
        self.inequality_tangent_cross: wp.array[float32] | None = None
        self.inequality_projected_diagonal: wp.array[float32] | None = None
        self.projected_D: wp.array2d[float32] | None = None
        self.dummy_permutation: wp.array[int32] | None = None
        self.bilateral_coupling: wp.array[float32] | None = None
        self.bilateral_response_mio: wp.array[int32] | None = None
        self.bilateral_response_stride: wp.array[int32] | None = None
        self.bilateral_response_origin: wp.array[int32] | None = None
        self.bilateral_response_active_stride: wp.array[int32] | None = None
        self.bilateral_response_columns: wp.array[int32] | None = None
        self.bilateral_response_full_columns: wp.array[int32] | None = None
        self.bilateral_response_whitened_columns: wp.array[int32] | None = None
        self.bilateral_response_factor: wp.array[float32] | None = None
        self.bilateral_response: wp.array[float32] | None = None
        self.bilateral_factor_row_start: wp.array[int32] | None = None
        self.bilateral_delta: wp.array[float32] | None = None
        self._sparse_projection_allocated = False
        self._sparse_coupling_allocated = False
        if size is not None:
            self.finalize(size)

    def finalize(self, size: SizeKamino):
        """Allocate scratch arrays for the supplied model size."""
        self.sigma = wp.zeros(size.num_worlds, dtype=vec2f)
        self.v_aug = wp.zeros(size.sum_of_max_total_cts, dtype=float32)
        self.s = wp.zeros(size.sum_of_max_total_cts, dtype=float32)
        self.scratch = wp.zeros(size.sum_of_max_total_cts, dtype=float32)
        self.bilateral_rhs = wp.zeros(size.sum_of_num_bilateral_joint_cts, dtype=float32)
        self.bilateral_solution = wp.zeros(size.sum_of_num_bilateral_joint_cts, dtype=float32)
        self.bilateral_preconditioner = wp.zeros(size.sum_of_num_bilateral_joint_cts, dtype=float32)
        self.bilateral_active_dim = wp.zeros(size.num_worlds, dtype=int32)
        self.kinematic_cts_offset = wp.zeros(size.num_worlds, dtype=int32)
        self.redundant_shifts = wp.zeros((size.num_worlds, 0), dtype=float32)
        self.limit_indices = wp.full(max(1, size.sum_of_max_limits), -1, dtype=int32)
        self.contact_indices = wp.full(max(1, size.sum_of_max_contacts), -1, dtype=int32)
        self.inequality_bodies = wp.full(max(1, size.sum_of_max_inequalities), vec2i(-1, -1), dtype=vec2i)
        self.inequality_body_color_masks = wp.zeros(max(1, size.sum_of_num_bodies), dtype=uint64)
        self.inequality_colors = wp.full(max(1, size.sum_of_max_inequalities), -1, dtype=int32)
        self.inequality_num_colors = wp.zeros(max(1, size.num_worlds), dtype=int32)
        self.inequality_ids_by_color = wp.full(max(1, size.sum_of_max_inequalities), -1, dtype=int32)
        self.inequality_color_starts = wp.zeros(max(1, size.sum_of_max_inequalities + size.num_worlds), dtype=int32)
        # Sparse SCC only needs a harmless dummy permutation when RCM is disabled.
        self.dummy_permutation = wp.zeros(max(1, size.num_worlds), dtype=int32)

    def allocate_dense_projection(self, size: SizeKamino) -> None:
        """Allocate one projected Delassus matrix row per world."""
        if self.projected_D is None:
            projected_stride = max(1, size.max_of_max_total_cts * size.max_of_max_total_cts)
            shape = dense_matrix_layout([projected_stride] * size.num_worlds)
            validate_dense_matrix_shape(shape, float32)
            self.projected_D = wp.zeros(shape, dtype=float32)

    def allocate_sparse_projection(
        self,
        size: SizeKamino,
        joint_rows: list[int],
        unilateral_strides: list[int],
        bilateral_vector_size: int,
        use_schur_complement: bool,
        cache_bilateral_coupling: bool = False,
    ) -> None:
        """Allocate sparse bilateral-projection workspace once.

        Args:
            size: Model dimensions for inequality scratch storage.
            joint_rows: Bilateral joint-row count for each world.
            unilateral_strides: Allocated unilateral row stride for each world.
            bilateral_vector_size: Flattened size of the bilateral solution vector.
            use_schur_complement: Whether to allocate the bilateral response matrices.
            cache_bilateral_coupling: Whether direct solves reuse the unilateral coupling.

        Raises:
            ValueError: If the flattened response workspace exceeds int32 indexing.
        """
        if self.inequality_group_starts is None:
            self.inequality_group_starts = wp.zeros(max(1, size.sum_of_max_inequalities + size.num_worlds), dtype=int32)
            self.inequality_tangent_cross = wp.zeros(max(1, size.sum_of_max_inequalities), dtype=float32)
            self.inequality_projected_diagonal = wp.zeros(max(1, size.sum_of_max_total_cts), dtype=float32)
        if self.bilateral_coupling is None:
            # Warp kernels require arrays even when their response terms are disabled.
            self.bilateral_response_mio = wp.zeros(max(1, size.num_worlds), dtype=int32)
            self.bilateral_response_stride = wp.zeros(max(1, size.num_worlds), dtype=int32)
            self.bilateral_coupling = wp.zeros(1, dtype=float32)
            self.bilateral_response_factor = wp.zeros(1, dtype=float32)
            self.bilateral_response = wp.zeros(1, dtype=float32)
            self.bilateral_delta = wp.zeros(1, dtype=float32)
        if (use_schur_complement or cache_bilateral_coupling) and not self._sparse_coupling_allocated:
            response_offsets = []
            response_size = 0
            for num_joint_rows, unilateral_stride in zip(joint_rows, unilateral_strides, strict=True):
                response_offsets.append(response_size)
                response_size += num_joint_rows * unilateral_stride
            if response_size > 2**31 - 1:
                raise ValueError("Sparse SCC projection exceeds the supported int32 index range.")
            self.bilateral_response_mio = wp.array(response_offsets, dtype=int32)
            self.bilateral_response_stride = wp.array(unilateral_strides, dtype=int32)
            self.bilateral_coupling = wp.zeros(max(1, response_size), dtype=float32)
            self._sparse_coupling_allocated = True
        if use_schur_complement and not self._sparse_projection_allocated:
            self.bilateral_response_factor = wp.zeros(self.bilateral_coupling.size, dtype=float32)
            self.bilateral_response = wp.zeros(self.bilateral_coupling.size, dtype=float32)
            self.bilateral_delta = wp.zeros(max(1, bilateral_vector_size), dtype=float32)
            self.bilateral_factor_row_start = wp.zeros(max(1, bilateral_vector_size), dtype=int32)
            self._sparse_projection_allocated = True

    def reset(self, *, clear_response: bool = True):
        """Reset scratch arrays, optionally retaining overwritten response workspace.

        Args:
            clear_response: Whether to clear the large response matrices.
                Solves overwrite their active entries before reading them.
        """
        self.sigma.zero_()
        self.v_aug.zero_()
        self.s.zero_()
        self.scratch.zero_()
        self.bilateral_rhs.zero_()
        self.bilateral_solution.zero_()
        self.bilateral_preconditioner.zero_()
        self.bilateral_active_dim.zero_()
        self.limit_indices.fill_(-1)
        self.contact_indices.fill_(-1)
        self.inequality_bodies.fill_(vec2i(-1, -1))
        self.inequality_body_color_masks.zero_()
        self.inequality_colors.fill_(-1)
        self.inequality_num_colors.zero_()
        self.inequality_ids_by_color.fill_(-1)
        self.inequality_color_starts.zero_()
        if self.inequality_group_starts is not None:
            self.inequality_group_starts.zero_()
            self.inequality_tangent_cross.zero_()
            self.inequality_projected_diagonal.zero_()
        if self.projected_D is not None and clear_response:
            self.projected_D.zero_()
        if self.bilateral_coupling is not None:
            if clear_response:
                self.bilateral_coupling.zero_()
                self.bilateral_response_factor.zero_()
                self.bilateral_response.zero_()
            self.bilateral_delta.zero_()


class SCCData:
    """High-level SCC solver data."""

    def __init__(
        self,
        size: SizeKamino | None = None,
        collect_info: bool = False,
        device: wp.DeviceLike = None,
    ):
        self.config: wp.array[SCCConfigStruct] | None = None
        self.status: wp.array[SCCStatus] | None = None
        self.state: SCCState | None = None
        self.solution: DualSolution | None = None
        self.info: SCCInfo | None = None
        self.bilateral_operator: DenseLinearOperatorData | None = None
        self.bilateral_dim: wp.array[int32] | None = None
        if size is not None:
            self.finalize(size=size, collect_info=collect_info, device=device)

    def finalize(self, size: SizeKamino, collect_info: bool = False, device: wp.DeviceLike = None):
        """Allocate SCC data arrays."""
        with wp.ScopedDevice(device):
            self.config = wp.zeros(shape=(size.num_worlds,), dtype=SCCConfigStruct)
            self.status = wp.zeros(shape=(size.num_worlds,), dtype=SCCStatus)
            self.state = SCCState(size)
            self.solution = DualSolution(size)
            self.info = SCCInfo(size) if collect_info else None
            self.bilateral_operator = None


def convert_config_to_struct(config: SCCSolverConfig) -> SCCConfigStruct:
    """Convert a host-side SCC config to an on-device struct."""
    config_struct = SCCConfigStruct()
    config_struct.tolerance = config.tolerance
    config_struct.regularization = config.regularization
    config_struct.omega = config.omega
    config_struct.max_alternating_iterations = config.max_alternating_iterations
    config_struct.inequality_sweeps_per_iteration = config.inequality_sweeps_per_iteration
    config_struct.tangential_warmstart_scale = config.tangential_warmstart_scale
    config_struct.bilateral_solve_interval = config.bilateral_solve_interval
    return config_struct
