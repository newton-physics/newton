# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Split Constraint Coupling (SCC) solver for Kamino dual forward-dynamics problems."""

from __future__ import annotations

import numpy as np
import warp as wp

from ......sim import ModelFlags
from ....config import SCCSolverConfig
from ...core.data import DataKamino
from ...core.model import ModelKamino
from ...core.size import SizeKamino
from ...dynamics.dual import DualProblem
from ...geometry.contacts import ContactsKamino
from ...kinematics.jacobians import SparseSystemJacobians
from ...kinematics.limits import LimitsKamino
from ...linalg import (
    DenseLinearOperatorData,
    DenseSquareMultiLinearInfo,
    LDLBlockSparseSolver,
    LLTBlockedRCMSolver,
    LLTBlockedSolver,
    RedundantRowShift,
)
from ...linalg.core import validate_dense_matrix_shape
from ...utils.graph import connected_component_labels
from ..common import (
    WarmStartMode,
    apply_dual_preconditioner_to_solution,
    check_uniform_redundancy_config,
    has_kinematic_loops,
    warmstart_contact_constraints,
    warmstart_joint_constraints,
    warmstart_limit_constraints,
)
from . import sparse_factor
from .apgd import UnilateralAPGD
from .apgd_kernels import guard_convergence
from .kernels import (
    _FUSED_BILATERAL_BLOCK,
    _FUSED_INEQUALITY_BLOCK,
    BILATERAL_FAILED_PIVOT_SHIFT,
    _assemble_bilateral_contact_response,
    _build_bilateral_rhs,
    _compute_scc_desaxce_corrections,
    _compute_scc_solution_vectors,
    _compute_scc_status_residuals,
    _compute_scc_unilateral_velocities,
    _copy_bilateral_block,
    _initialize_scc_status,
    _reset_scc_solver_data,
    _reset_scc_status,
    _scale_scc_tangential_warmstart,
    _scatter_bilateral_solution,
    _set_scc_bilateral_active_dim,
    _set_scc_direct_status_iterations,
    _solve_bilateral_contact_response,
    _solve_scc_inequalities_colored_pgs,
    _unprecondition_scc_solution,
    _write_scc_world_residual,
)
from .sparse import (
    SparseSCCPath,
    _compute_sparse_solution_vectors,
    _factor_sparse_bilateral_block,
    _solve_sparse_bilateral_block,
)
from .sparse_kernels import (
    _color_mapped_scc_inequalities,
    _map_active_contacts,
    _map_active_limits,
    _map_bounded_constraints,
)
from .types import SCCConfigStruct, SCCData, convert_config_to_struct

wp.set_module_options({"enable_backward": False})

float32 = wp.float32

# Bound optional non-Schur storage independently of contact capacity and batch size.
_MAX_CACHED_BILATERAL_COUPLING_ENTRIES = 16 * 1024 * 1024  # 64 MiB of float32.


class SCCSolver:
    """Solve Kamino dual problems with projected SCC iterations.

    For Kamino's dual system ``v_plus = D * lambda + v_f``, bilateral rows
    enforce zero velocity, limit rows enforce nonnegative complementarity,
    and contact rows enforce Coulomb-cone complementarity after the De Saxce
    velocity correction.

    Bilateral constraints are solved as a direct block when available.
    Bounds, limits, and contacts use graph-colored projected Gauss-Seidel
    by default, or the APGD unilateral subsolver. Dense and
    matrix-free sparse problems share the same solution, warm-start,
    status, and diagnostics contract.
    """

    Config = SCCSolverConfig

    def __init__(
        self,
        model: ModelKamino | None = None,
        data: DataKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        jacobians: SparseSystemJacobians | None = None,
        problem: DualProblem | None = None,
        config: list[SCCSolver.Config] | SCCSolver.Config | None = None,
        warmstart: WarmStartMode = WarmStartMode.NONE,
        collect_info: bool = False,
        deterministic: bool = False,
    ):
        """Initialize an SCC solver and optionally allocate it for a model.

        Args:
            model: Model that determines solver allocation sizes.
            data: Model data used by sparse SCC operator products.
            limits: Limit topology used by sparse SCC updates.
            contacts: Contact topology used for graph-colored contact updates.
            jacobians: Sparse constraint Jacobians used by sparse SCC updates.
            problem: Optional sparse problem used to precompute topology outside
                the first simulation step.
            config: One SCC config or one config per world.
            warmstart: Source used to initialize constraint impulses.
            collect_info: Whether to retain terminal per-world diagnostics.
        """
        self._config: list[SCCSolver.Config] = []
        self._warmstart: WarmStartMode = WarmStartMode.NONE
        self._collect_info: bool = False
        self._deterministic: bool = False
        self._size: SizeKamino | None = None
        self._data: SCCData | None = None
        self._bilateral_solver: LLTBlockedSolver | LLTBlockedRCMSolver | LDLBlockSparseSolver | None = None
        self._use_schur_complement: bool = False
        self._max_alternating_iterations: int = 1
        self._bilateral_solve_after_block: tuple[bool, ...] = ()
        self._has_unilateral_constraints: bool = False
        self._limits: LimitsKamino | None = None
        self._contacts: ContactsKamino | None = None
        self._sparse_path: SparseSCCPath | None = None
        self._all_worlds_mask: wp.array[wp.bool] | None = None
        self._device: wp.DeviceLike = None
        self._joint_rows_host: list[int] = []
        self._unilateral_strides_host: list[int] = []
        self._max_unilateral_rows: int = 0
        self._num_joints: int = 0
        self._bounded_topology_inputs: list[wp.array[wp.int32]] = []
        self._body_inv_mass: wp.array[wp.float32] | None = None
        self._body_color_nodes: wp.array[wp.int32] | None = None
        self._redundant_joints: RedundantRowShift | None = None
        self._redundant_joints_update: str | None = None
        self._num_kinematic_cts: wp.array[wp.int32] | None = None

        if model is not None:
            self.finalize(
                model=model,
                data=data,
                limits=limits,
                contacts=contacts,
                jacobians=jacobians,
                problem=problem,
                config=config,
                warmstart=warmstart,
                collect_info=collect_info,
                deterministic=deterministic,
            )

    @property
    def config(self) -> list[SCCSolver.Config]:
        """Host-side per-world SCC configs."""
        return self._config

    @property
    def size(self) -> SizeKamino:
        """Model size cache."""
        return self._size

    @property
    def data(self) -> SCCData:
        """Solver data arrays."""
        if self._data is None:
            raise RuntimeError("Solver data has not been allocated yet. Call `finalize()` first.")
        return self._data

    @property
    def device(self) -> wp.DeviceLike:
        """Device on which solver data is allocated."""
        return self._device

    @property
    def all_worlds_mask(self) -> wp.array[wp.bool]:
        """Boolean mask selecting every world for sparse operator products."""
        return self._all_worlds_mask

    @property
    def detects_redundant_kinematics_once(self) -> bool:
        """
        Whether the redundant kinematic joint constraints are detected once, with :meth:`detect_redundant_kinematics`.
        """
        return self._redundant_joints_update == "once"

    def detect_redundant_kinematics(self, problem: DualProblem) -> np.ndarray:
        """
        Detect the redundant kinematic joint constraints of a problem built at the default state of the model,
        which are kept in the `"once"` update mode.

        The scratch memory of the detection is only allocated during this call.

        Args:
            problem: Problem built at the default state.

        Returns:
            The number of dropped constraints of each world.
        """
        if not self.detects_redundant_kinematics_once:
            raise RuntimeError("The redundant kinematic joint constraints are not detected once.")
        detection = self._make_redundancy_detection(problem.sparse)
        self._detect_redundant_rows(problem, detection)
        wp.copy(self._data.state.redundant_shifts, detection.shifts)
        return detection.shifted.numpy().sum(axis=1)

    def finalize(
        self,
        model: ModelKamino,
        data: DataKamino | None = None,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        jacobians: SparseSystemJacobians | None = None,
        problem: DualProblem | None = None,
        config: list[SCCSolver.Config] | SCCSolver.Config | None = None,
        warmstart: WarmStartMode = WarmStartMode.NONE,
        collect_info: bool = False,
        deterministic: bool = False,
    ):
        """Allocate solver data and precompute model-dependent topology.

        Args:
            model: Model that determines solver allocation sizes.
            data: Model data used by sparse SCC operator products.
            limits: Limit topology used by sparse SCC updates.
            contacts: Contact topology used for graph-colored contact updates.
            jacobians: Sparse constraint Jacobians used by sparse SCC updates.
            problem: Optional sparse problem used to precompute topology.
            config: One SCC config or one config per world.
            warmstart: Source used to initialize constraint impulses.
            collect_info: Whether to retain terminal per-world diagnostics.
        """
        if model is None or not isinstance(model, ModelKamino):
            raise ValueError("A model of type `ModelKamino` must be provided.")

        self._size = model.size
        self._device = model.device
        self._deterministic = bool(deterministic)
        self._num_joints = model.size.sum_of_num_joints
        self._bounded_topology_inputs = [
            model.joints.wid,
            model.joints.bid_B,
            model.joints.bid_F,
            model.joints.num_friction_cts,
            model.joints.num_effort_cts,
            model.joints.friction_cts_offset_total_cts,
            model.joints.effort_cts_offset_total_cts,
            model.info.total_cts_offset,
        ]
        self._body_inv_mass = model.bodies.inv_m_i
        self._config = self._check_config(model, config)
        if len({c.unilateral_solver for c in self._config}) != 1:
            raise ValueError("All worlds must use the same SCC unilateral solver.")
        self._apgd = None
        # Account for the bilateral response in every bounded-drive update.
        # Raw body inverse inertia can dwarf the constrained joint mobility.
        auto_schur = model.size.sum_of_num_effort_joint_cts > 0
        schur_modes = [auto_schur if c.use_schur_complement is None else c.use_schur_complement for c in self._config]
        self._use_schur_complement = schur_modes[0]
        if any(mode != self._use_schur_complement for mode in schur_modes[1:]):
            raise ValueError("All worlds must use the same SCC Schur-complement configuration.")
        self._body_color_nodes = self._make_body_color_nodes(model)
        self._warmstart = warmstart
        self._collect_info = collect_info
        self._max_alternating_iterations = max(c.max_alternating_iterations for c in self._config)
        self._bilateral_solve_after_block = self._make_bilateral_solve_schedule(self._config)
        self._has_unilateral_constraints = (
            self._size.max_of_max_limits > 0
            or self._size.max_of_max_contacts > 0
            or self._size.max_of_num_bounded_joint_cts > 0
        )
        self._data = SCCData(size=self._size, collect_info=self._collect_info, device=self._device)
        self._all_worlds_mask = wp.ones(shape=(self._size.num_worlds,), dtype=wp.bool, device=self._device)
        self._joint_rows_host = model.info.num_joint_bilateral_cts.numpy().astype(int).tolist()
        bounded_counts = model.info.num_joint_bounded_cts.numpy().astype(int).tolist()
        max_limits = model.info.max_limits.numpy().astype(int).tolist()
        max_contacts = model.info.max_contacts.numpy().astype(int).tolist()
        self._unilateral_strides_host = [
            bounded_count + limit_count + 3 * contact_count
            for bounded_count, limit_count, contact_count in zip(bounded_counts, max_limits, max_contacts, strict=True)
        ]
        self._max_unilateral_rows = max(self._unilateral_strides_host, default=0)
        self._allocate_bilateral_solver(model)
        self._sparse_path = SparseSCCPath(
            device=self._device,
            size=self._size,
            joint_rows_host=self._joint_rows_host,
            unilateral_strides_host=self._unilateral_strides_host,
            data=self._data,
            model=model,
            model_data=data,
            limits=limits,
            contacts=contacts,
            jacobians=jacobians,
            body_color_nodes=self._body_color_nodes,
            bilateral_solver=self._bilateral_solver,
            use_schur_complement=self._use_schur_complement,
            max_alternating_iterations=self._max_alternating_iterations,
            max_inequality_sweeps_per_iteration=max(c.inequality_sweeps_per_iteration for c in self._config),
            has_unilateral_constraints=self._has_unilateral_constraints,
            all_worlds_mask=self._all_worlds_mask,
            should_solve_bilateral_after_block=self._should_solve_bilateral_after_block,
            set_bilateral_active_dim=self._set_bilateral_active_dim,
            deterministic=self._deterministic,
        )
        self._limits = limits
        self.set_contacts(contacts)
        self._validate_inequality_topology()
        if problem is not None:
            self._allocate_projection_workspace(problem)
            if problem.sparse:
                self._sparse_path.prepare(problem)

        configs = [convert_config_to_struct(c) for c in self._config]
        with wp.ScopedDevice(self._device):
            self._data.config = wp.array(configs, dtype=SCCConfigStruct)
        if self._config[0].unilateral_solver == "apgd":
            self._apgd = UnilateralAPGD(self)
        sparse = problem.sparse if problem is not None else jacobians is not None
        self._allocate_redundancy_detection(model, sparse)

    def _allocate_redundancy_detection(self, model: ModelKamino, sparse: bool) -> None:
        """Allocate the detection of redundant kinematic joint rows if enabled and the model has loops."""
        self._redundant_joints = None
        self._redundant_joints_update = None
        check_uniform_redundancy_config(self._config, "SCC")
        first = self._config[0]
        if not first.detect_redundant_kinematics or self._bilateral_solver is None:
            return

        # Cover all kinematic rows with shifts, which replace their diagonal floor
        state = self._data.state
        state.kinematic_cts_offset = model.info.joint_kinematic_cts_group_offset
        if has_kinematic_loops(model):
            self._num_kinematic_cts = model.info.num_joint_kinematic_cts
            self._redundant_joints_update = first.redundant_kinematics_update
            if self._redundant_joints_update != "once":
                self._redundant_joints = self._make_redundancy_detection(sparse)
                state.redundant_shifts = self._redundant_joints.shifts
                return

        # Keep only the shifts between the detections in the `"once"` mode, and zero shifts without loops
        rows = max(self._size.max_of_num_kinematic_joint_cts, 1)
        state.redundant_shifts = wp.zeros((self._size.num_worlds, rows), dtype=wp.float32, device=self._device)

    def _make_redundancy_detection(self, sparse: bool) -> RedundantRowShift:
        """Allocate the detection of redundant kinematic joint rows."""
        return RedundantRowShift(
            num_worlds=self._size.num_worlds,
            max_rows=self._size.max_of_num_kinematic_joint_cts,
            threshold=self._config[0].redundant_kinematics_pivot_threshold,
            check=self._redundant_joints_update == "checked",
            sparse=sparse,
            device=self._device,
        )

    def _detect_redundant_rows(self, problem: DualProblem, detection: RedundantRowShift) -> None:
        """Detect the redundant kinematic joint rows, whose shifts the bilateral factorizations add."""
        offset = self._data.state.kinematic_cts_offset
        if problem.sparse:
            delassus = problem.delassus
            detection.assemble(
                offset,
                self._num_kinematic_cts,
                delassus.constraint_jacobian,
                delassus._model.info.bodies_offset,
                delassus._model.bodies.inv_m_i,
                delassus._data.bodies.inv_I_i,
                problem.data.P,
            )
        else:
            detection.load(problem.data.dim, offset, self._num_kinematic_cts, problem.data.D, shift_matrix=False)
        detection.detect(reuse=self._redundant_joints_update == "checked")

    def _make_body_color_nodes(self, model: ModelKamino) -> wp.array[wp.int32]:
        """Map each body to the graph node that inequality coloring separates.

        A colored sweep applies one velocity update per color, so same-color
        inequalities must not couple. Body coloring ensures that for the
        Delassus matrix. The bilateral Schur complement also couples every pair
        of bodies joined through eliminated joint rows, so the Schur path maps
        each such component to one node, its lowest body index. Immovable
        bodies couple nothing and do not join components.
        """
        num_bodies = max(1, self._size.sum_of_num_bodies)
        if self._use_schur_complement and self._num_joints > 0:
            bilateral_cts = model.joints.num_kinematic_cts.numpy() + model.joints.num_dynamic_cts.numpy()
            bid_B = model.joints.bid_B.numpy()
            bid_F = model.joints.bid_F.numpy()
            immovable = model.bodies.is_immovable.numpy() != 0
            joined = (bilateral_cts > 0) & (bid_B >= 0) & (bid_F >= 0)
            joined[joined] &= ~immovable[bid_B[joined]] & ~immovable[bid_F[joined]]
            nodes = connected_component_labels(num_bodies, bid_B[joined], bid_F[joined])
        else:
            nodes = np.arange(num_bodies, dtype=np.int32)
        return wp.array(nodes, dtype=wp.int32, device=self._device)

    def _make_bilateral_solve_schedule(self, configs: list[SCCSolver.Config]) -> tuple[bool, ...]:
        """Return host-side repeated bilateral solve points for direct-block SCC."""
        if self._use_schur_complement:
            # Schur elimination incorporates the bilateral response into every
            # unilateral update. Re-solving the bilateral block between
            # projected sweeps defeats that elimination and makes
            # bilateral_solve_interval affect a mode where its documented
            # contract says it is ignored.
            return (False,) * max(0, self._max_alternating_iterations - 1)
        return tuple(
            any(
                next_block < c.max_alternating_iterations and next_block % c.bilateral_solve_interval == 0
                for c in configs
            )
            for next_block in range(1, self._max_alternating_iterations)
        )

    def _should_solve_bilateral_after_block(self, block_iteration: int) -> bool:
        """Whether the direct bilateral block should be re-solved after this block."""
        if block_iteration < 0 or block_iteration >= len(self._bilateral_solve_after_block):
            return False
        return self._bilateral_solve_after_block[block_iteration]

    def _set_bilateral_active_dim(self, problem: DualProblem, block_iteration: int) -> None:
        """Select worlds whose bilateral block is active for a scheduled solve."""
        wp.launch(
            kernel=_set_scc_bilateral_active_dim,
            dim=self._size.num_worlds,
            inputs=[
                problem.data.njc,
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                block_iteration,
                self._data.config,
                self._data.state.bilateral_active_dim,
            ],
            device=self.device,
        )

    def _allocate_bilateral_solver(self, model: ModelKamino):
        """Allocate the bilateral vector layout and the selected factor storage."""
        self._bilateral_solver = None
        self._data.bilateral_operator = None
        if model.size.sum_of_num_bilateral_joint_cts == 0:
            return

        first_config = self._config[0]
        if any(
            config.bilateral_solver_type != first_config.bilateral_solver_type
            or config.bilateral_solver_kwargs != first_config.bilateral_solver_kwargs
            for config in self._config[1:]
        ):
            raise ValueError("All worlds must use the same SCC bilateral solver configuration.")

        solver_type = first_config.bilateral_solver_type
        kwargs = dict(first_config.bilateral_solver_kwargs)
        kwargs.setdefault("failed_pivot_shift", BILATERAL_FAILED_PIVOT_SHIFT)
        if solver_type == "LLTB":
            # A larger factorization tile reduces panel count, while the
            # single-RHS solve benefits from more threads on its smaller tile.
            kwargs.setdefault("factorize_block_size", 64)
            kwargs.setdefault("solve_block_dim", 256)
            solver_class = LLTBlockedSolver
        elif solver_type == "LLTBRCM":
            kwargs.setdefault("capacity_stride", True)
            if self._device.is_cuda and model.size.num_worlds >= 2048:
                kwargs.setdefault("solve_block_dim", 128)
            solver_class = LLTBlockedRCMSolver
        else:
            solver_class = LDLBlockSparseSolver

        bilateral_joint_cts_per_world = model.info.num_joint_bilateral_cts.numpy().astype(int).tolist()
        # LLT metadata requires positive blocks; assembly makes zero-row worlds disconnected identities.
        factor_dims = [max(1, njc) for njc in bilateral_joint_cts_per_world]
        capacities = factor_dims
        if kwargs.get("capacity_stride", False):
            # Tile-aligned row strides let blocked kernels use vectorized, unmasked tile loads.
            tile = kwargs.get("block_size", 32)
            capacities = [(dim + tile - 1) // tile * tile for dim in factor_dims]

        operator = DenseLinearOperatorData()
        operator.info = DenseSquareMultiLinearInfo()
        operator.info.finalize(capacities, dtype=float32, device=self._device)
        self._data.bilateral_dim = wp.array(factor_dims, dtype=wp.int32, device=self._device)
        operator.info.dim = self._data.bilateral_dim
        if solver_type == "LDL":
            rows, edges = sparse_factor.joint_block_pattern(model, capacities)
            kwargs.update(block_rows=rows, block_edges=edges)
        else:
            validate_dense_matrix_shape(operator.info.matrix_shape, float32)
            operator.mat = wp.zeros(shape=operator.info.matrix_shape, dtype=float32, device=self._device)
        self._data.state.bilateral_rhs = wp.zeros(operator.info.total_vec_size, dtype=float32, device=self._device)
        self._data.state.bilateral_solution = wp.zeros(operator.info.total_vec_size, dtype=float32, device=self._device)
        self._data.state.bilateral_preconditioner = wp.zeros(
            operator.info.total_vec_size, dtype=float32, device=self._device
        )
        self._data.bilateral_operator = operator
        self._bilateral_solver = solver_class(operator=operator, device=self._device, **kwargs)
        if solver_type == "LDL":
            sparse_factor.allocate_response(self._data.state, model.size.num_worlds, self._device)

    @staticmethod
    def _check_config(
        model: ModelKamino | None = None, config: list[SCCSolver.Config] | SCCSolver.Config | None = None
    ) -> list[SCCSolver.Config]:
        if config is None:
            config = [SCCSolver.Config()] * (model.info.num_worlds if model else 1)
        elif isinstance(config, SCCSolver.Config):
            config = [config] * (model.info.num_worlds if model else 1)
        elif isinstance(config, list):
            if model is not None and len(config) != model.info.num_worlds:
                raise ValueError(f"Expected {model.info.num_worlds} configs, got {len(config)}")
            if not all(isinstance(c, SCCSolver.Config) for c in config):
                raise TypeError("All configs must be instances of SCCSolver.Config")
        else:
            raise TypeError(f"Expected a single object or list of `SCCSolver.Config`, got {type(config)}")
        return config

    def set_contacts(self, contacts: ContactsKamino | None):
        """Cache contact topology for graph-colored inequality solves."""
        self._contacts = contacts
        if self._sparse_path is not None:
            self._sparse_path.contacts = contacts

    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Accept model changes, which need no backend-specific handling."""
        del flags

    def validate_model_changed(self, flags: ModelFlags | int) -> None:
        """Accept model changes, which need no backend-specific validation."""
        del flags

    def reset(self, problem: DualProblem | None = None, world_mask: wp.array[wp.bool] | None = None):
        """
        Resets the persistent solution cache used for internal warm-starting, for all worlds
        or the subset selected by `world_mask`.

        This does not touch the scratch solver state (`self._data.state`) or the diagnostics
        (`self._data.info`):
        * `coldstart()`/`warmstart()` reinitialize `state` before every `solve()` call, except
          for the large response matrices, which they deliberately skip because solves overwrite
          their active entries before reading them.
        * `info.status` is overwritten wholesale at the end of every `solve()` call if info
          collection is enabled.
        """
        # Detect the redundant joint rows again at the next solve, unless they are detected once
        if self._redundant_joints is not None:
            self._redundant_joints.reset(world_mask)

        if world_mask is None:
            self._data.solution.zero()
        else:
            if problem is None:
                raise ValueError("A `DualProblem` instance must be provided when a world mask is used.")
            wp.launch(
                kernel=_reset_scc_solver_data,
                dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
                inputs=[
                    world_mask,
                    problem.data.vio,
                    problem.data.maxdim,
                    self._data.solution.lambdas,
                    self._data.solution.v_plus,
                ],
                device=self.device,
            )

    def coldstart(self):
        """Prepare a cold-start solve."""
        self._data.state.reset(clear_response=False)
        self._data.solution.zero()

    def warmstart(
        self,
        problem: DualProblem,
        model: ModelKamino,
        data: DataKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        """Prepare a warm-start solve."""
        self._data.state.reset(clear_response=False)
        if limits is None:
            limits = self._limits
        else:
            self._limits = limits
            if self._sparse_path is not None:
                self._sparse_path.limits = limits
        if contacts is None:
            contacts = self._contacts
        else:
            self.set_contacts(contacts)

        match self._warmstart:
            case WarmStartMode.NONE:
                self._data.solution.zero()
            case WarmStartMode.INTERNAL:
                self._warmstart_from_solution(problem)
            case WarmStartMode.CONTAINERS:
                self._warmstart_from_containers(problem, model, data, limits, contacts)
            case _:
                raise ValueError(f"Invalid warmstart mode: {self._warmstart}")

    def _allocate_projection_workspace(self, problem: DualProblem) -> None:
        if self._config and self._config[0].unilateral_solver == "apgd":
            return
        with wp.ScopedDevice(self.device):
            if problem.sparse:
                bilateral_vector_size = (
                    self._data.bilateral_operator.info.total_vec_size
                    if self._data.bilateral_operator is not None
                    else 0
                )
                self._data.state.allocate_sparse_projection(
                    self._size,
                    self._joint_rows_host,
                    self._unilateral_strides_host,
                    bilateral_vector_size,
                    self._use_schur_complement,
                    cache_bilateral_coupling=(
                        self._data.bilateral_operator is not None
                        and not self._use_schur_complement
                        and sum(
                            rows * stride
                            for rows, stride in zip(self._joint_rows_host, self._unilateral_strides_host, strict=True)
                        )
                        <= _MAX_CACHED_BILATERAL_COUPLING_ENTRIES
                    ),
                )
            elif self._use_schur_complement:
                self._data.state.allocate_dense_projection(self._size)

    def _launch_colored_pgs(
        self,
        problem: DualProblem,
        block_iteration: int,
        *,
        enable_adaptive: bool,
        D: wp.array2d[float32] | None = None,
    ) -> None:
        """Launch dense colored PGS on ``D`` (default: the problem's Delassus matrix).

        The friction load always reads the unprojected Delassus diagonal.
        """
        state = self._data.state
        threads_per_world = 64 if self.device.is_cuda else 1
        wp.launch(
            kernel=_solve_scc_inequalities_colored_pgs,
            dim=self._size.num_worlds * threads_per_world,
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.bcgo,
                problem.data.lcgo,
                problem.data.ccgo,
                problem.data.bcio,
                problem.data.cio,
                problem.data.iio,
                problem.data.mu,
                problem.data.bound_lower,
                problem.data.bound_upper,
                problem.data.D if D is None else D,
                problem.data.D,
                problem.data.P,
                problem.data.v_b_friction,
                block_iteration,
                state.inequality_num_colors,
                state.inequality_ids_by_color,
                state.inequality_color_starts,
                self._data.config,
                wp.bool(enable_adaptive),
                self._deterministic,
                self._data.status,
                state.scratch,
                state.v_aug,
                self._data.solution.lambdas,
            ],
            device=self.device,
            block_dim=threads_per_world,
        )

    def write_world_residual(self, world_residual: wp.array[wp.float32]) -> None:
        """Write the terminal residual of each world relative to its stopping tolerance.

        The value is ``max(r_p, r_d, r_c) / tolerance`` of the latest solve, where
        ``r_d`` includes the bilateral residual, so values at most one satisfy the
        full-system convergence check. With a zero tolerance, zero residuals report
        zero and others infinity. A failed APGD line search reports infinity.

        Args:
            world_residual: Output array with at least ``num_worlds`` entries.
        """
        wp.launch(
            _write_scc_world_residual,
            dim=self._size.num_worlds,
            inputs=[self.data.config, self.data.status],
            outputs=[world_residual],
            device=self._device,
        )

    def solve(self, problem: DualProblem):
        """Solve the cone-complementarity problem defined by ``problem``.

        Kamino supplies the constraint-space system

        ``v_plus = D * lambda + v_f``,

        where ``D`` is Kamino's represented Delassus operator derived from
        ``J * M^-1 * J^T``, ``lambda`` contains joint, limit, and contact
        impulses, and ``v_f`` contains unconstrained motion, stabilization,
        and restitution. The bilateral equation ``D * lambda = -v_f`` is the
        standalone ``N * lambda = b`` formulation with ``b = -v_f``.

        Rows are ordered as bilateral joints, unilateral limits, and contact
        triplets ``[t0, t1, n]``. Contact rows use
        ``v_aug = v_plus + [0, 0, mu * norm(v_t)]``.

        The SCC solution satisfies zero ``v_aug`` on bilateral rows,
        nonnegative complementarity on limit rows, and Coulomb-cone
        complementarity between contact impulses and augmented velocities. SCC
        exploits this difference by partitioning the system into bilateral
        impulses ``lambda_b`` and unilateral limit/contact impulses
        ``lambda_u``. When the bilateral block is available, it is factored and
        solved directly:

        ``D_bb * lambda_b = -(v_f,b + D_bu * lambda_u)``.

        The unilateral block is updated iteratively with projection onto the
        box bounds, nonnegative cone, and Coulomb cones. Without bounded PD
        drives, the default alternates direct bilateral solves with unilateral
        sweeps. Bounded PD drives automatically select the Schur path, which
        eliminates the bilateral response through
        ``D_uu - D_ub * D_bb^-1 * D_bu``. The dense path materializes this
        operator for PGS, while sparse PGS applies a compact low-rank
        correction. APGD applies the factored bilateral response in each
        operator product. A final direct bilateral solve recovers consistent joint
        impulses. When no bilateral block exists, the iteration schedule
        applies to the original unilateral operator.

        This differs from Kamino's PADMM backend, which places all constraint
        rows in one proximal-ADMM iteration: it solves a regularized full
        Delassus system for the unconstrained primal update, then projects the
        unilateral components. SCC uses no ADMM penalty or auxiliary-variable
        iteration; its primary split is direct bilateral versus projected
        iterative unilateral solves. Dense and sparse SCC paths implement the
        same split with different Delassus representations.

        Args:
            problem: Unified Kamino dual problem to solve.
        """
        self._allocate_projection_workspace(problem)
        wp.launch(
            kernel=_reset_scc_status,
            dim=self._size.num_worlds,
            inputs=[self._data.status],
            device=self.device,
        )
        if self._redundant_joints is not None:
            self._detect_redundant_rows(problem, self._redundant_joints)

        if problem.sparse:
            if self._sparse_path is None:
                raise RuntimeError("Sparse SCC path has not been allocated. Call `finalize()` first.")
            if self._sparse_path.bilateral_nzb_pairs is None:
                self._sparse_path.prepare(problem)
            # Apply projected iterations through matrix-free products
            # D * lambda = J * (M^-1 * (J^T * lambda)) + R * lambda.
            if self._apgd is None:
                self._sparse_path.solve(problem)
            else:
                self._solve_apgd(problem)
                _compute_sparse_solution_vectors(self._sparse_path, problem)

        if not problem.sparse:
            if self._apgd is not None:
                self._solve_apgd(problem)
            elif self._bilateral_solver is not None and self._data.bilateral_operator is not None:
                self._solve_with_bilateral_direct_block(problem)
            elif self._can_use_dense_inequality_pgs():
                self._solve_dense_inequality_pgs(problem)

            # Evaluate the physical post-event velocity v_plus = D * lambda + v_f.
            wp.launch(
                kernel=_compute_scc_solution_vectors,
                dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
                inputs=[
                    problem.data.dim,
                    problem.data.vio,
                    problem.data.D,
                    problem.data.v_f,
                    self._data.state.s,
                    self._data.state.v_aug,
                    self._data.solution.lambdas,
                    self._data.solution.v_plus,
                ],
                device=self.device,
            )

        if self._size.max_of_max_contacts > 0:
            # Map physical contact velocity to the dual-cone variable
            # v_aug = v_plus + [0, 0, mu * norm(v_t)].
            wp.launch(
                kernel=_compute_scc_desaxce_corrections,
                dim=(self._size.num_worlds, self._size.max_of_max_contacts),
                inputs=[
                    problem.data.nc,
                    problem.data.ccgo,
                    problem.data.cio,
                    problem.data.vio,
                    problem.data.mu,
                    self._data.state.s,
                    self._data.state.v_aug,
                    self._data.solution.v_plus,
                ],
                device=self.device,
            )

        # Classify the final iterate using all SCC conditions. This replaces
        # provisional iterate-change convergence from the dense fallback;
        # direct and sparse paths reach this check after fixed iteration counts.
        residual_workers = 32 if self._device.is_cuda else 1
        wp.launch(
            kernel=_compute_scc_status_residuals,
            dim=self._size.num_worlds * residual_workers,
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.njc,
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.bcgo,
                problem.data.lcgo,
                problem.data.ccgo,
                problem.data.bcio,
                problem.data.cio,
                problem.data.mu,
                problem.data.bound_lower,
                problem.data.bound_upper,
                self._data.config,
                self._data.state.v_aug,
                self._data.solution.lambdas,
                self._data.status,
                residual_workers,
                1 if self._apgd is None else 0,
            ],
            device=self.device,
        )

        if self._apgd is not None:
            wp.launch(guard_convergence, dim=self._size.num_worlds, inputs=[self._data.status], device=self.device)

        if self._collect_info:
            wp.copy(self._data.info.status, self._data.status)

        wp.launch(
            kernel=_unprecondition_scc_solution,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.P,
                self._data.state.s,
                self._data.state.v_aug,
                self._data.solution.lambdas,
                self._data.solution.v_plus,
            ],
            device=self.device,
        )

        # The solution is in the variables of the current joint decoupling, which an internal
        # warm-start must know to rebase it, whichever way this solve was started
        if problem.joint_decoupling is not None:
            problem.joint_decoupling.record_solution_coupling_coef()

    def _solve_apgd(self, problem: DualProblem) -> None:
        """Replace unilateral PGS phases while retaining the existing bilateral schedule."""
        if self._bilateral_solver is None:
            self._apgd.solve(problem)
            return
        if problem.sparse:
            _factor_sparse_bilateral_block(self._sparse_path, problem)
        else:
            self._factor_bilateral_block(problem)

        def solve_bilateral(active_dim=None):
            """Refresh joint impulses using the existing factorization and row masks."""
            if problem.sparse:
                _solve_sparse_bilateral_block(self._sparse_path, problem, active_dim=active_dim)
            else:
                self._solve_bilateral_block(problem, active_dim=active_dim)

        solve_bilateral()
        if not self._has_unilateral_constraints:
            return
        if self._use_schur_complement:
            self._apgd.solve(problem)
        else:
            for block in range(self._max_alternating_iterations):
                self._apgd.solve(problem, block_iteration=block)
                if self._should_solve_bilateral_after_block(block):
                    self._set_bilateral_active_dim(problem, block)
                    solve_bilateral(self._data.state.bilateral_active_dim)
        self._set_bilateral_active_dim(problem, -1)
        solve_bilateral(self._data.state.bilateral_active_dim)

    def _validate_inequality_topology(self) -> None:
        """Require the topology that graph-colored inequality solves consume.

        Checked at allocation so a model with limit or contact capacity fails
        before the first solve, which may run inside a captured graph.
        """
        if self._size.max_of_max_limits > 0 and self._limits is None:
            raise ValueError("SCC requires `limits` when the model allocates joint limits.")
        if self._size.max_of_max_contacts > 0 and self._contacts is None:
            raise ValueError("SCC requires `contacts` when the model allocates contacts.")

    def _prepare_inequality_coloring(self, problem: DualProblem) -> None:
        """Map and color active inequalities with the multi-world fast path."""
        state = self._data.state
        self._validate_inequality_topology()
        if self._num_joints > 0 and self._size.max_of_num_bounded_joint_cts > 0:
            wp.launch(
                kernel=_map_bounded_constraints,
                dim=self._num_joints,
                inputs=[
                    *self._bounded_topology_inputs,
                    problem.data.njc,
                    problem.data.iio,
                    state.inequality_bodies,
                ],
                device=self.device,
            )
        limits = self._limits
        if limits is not None and limits.model_max_limits_host > 0:
            wp.launch(
                kernel=_map_active_limits,
                dim=limits.model_max_limits_host,
                inputs=[
                    limits.model_active_limits,
                    limits.wid,
                    limits.lid,
                    limits.bids,
                    self._body_inv_mass,
                    problem.data.lio,
                    problem.data.iio,
                    problem.data.nbc,
                    state.limit_indices,
                    state.inequality_bodies,
                ],
                device=self.device,
            )
        contacts = self._contacts
        if contacts is not None and contacts.model_max_contacts_host > 0:
            wp.launch(
                kernel=_map_active_contacts,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    contacts.model_active_contacts,
                    contacts.wid,
                    contacts.cid,
                    contacts.bid_AB,
                    self._body_inv_mass,
                    problem.data.nbc,
                    problem.data.nl,
                    problem.data.cio,
                    problem.data.iio,
                    state.contact_indices,
                    state.inequality_bodies,
                ],
                device=self.device,
            )
        state.inequality_body_color_masks.zero_()
        wp.launch(
            kernel=_color_mapped_scc_inequalities,
            dim=self._size.num_worlds,
            inputs=[
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.iio,
                state.inequality_bodies,
                self._body_color_nodes,
                state.inequality_body_color_masks,
                state.inequality_colors,
                state.inequality_num_colors,
                state.inequality_ids_by_color,
                state.inequality_color_starts,
            ],
            device=self.device,
        )

    def _can_use_dense_inequality_pgs(self) -> bool:
        return self._has_unilateral_constraints and self._size.sum_of_num_bilateral_joint_cts == 0

    def _solve_dense_inequality_pgs(self, problem: DualProblem) -> None:
        """Solve an inequality-only dense problem through the unified path."""
        state = self._data.state
        wp.launch(
            kernel=_initialize_scc_status,
            dim=self._size.num_worlds,
            inputs=[self._data.config, self._data.status],
            device=self.device,
        )
        self._prepare_inequality_coloring(problem)
        wp.launch(
            kernel=_compute_scc_unilateral_velocities,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.bcgo,
                problem.data.D,
                problem.data.v_f,
                self._data.solution.lambdas,
                state.v_aug,
            ],
            device=self.device,
        )
        # Inequality-only solves need no host work between PGS blocks.
        for block_iteration in (_FUSED_INEQUALITY_BLOCK,):
            self._launch_colored_pgs(problem, block_iteration, enable_adaptive=False)
        wp.launch(
            kernel=_set_scc_direct_status_iterations,
            dim=self._size.num_worlds,
            inputs=[problem.data.nbc, problem.data.nl, problem.data.nc, self._data.config, False, self._data.status],
            device=self.device,
        )

    def _solve_bilateral_block(self, problem: DualProblem, active_dim: wp.array[wp.int32] | None = None):
        """Solve ``D_bb * lambda_b = -(v_f,b + D_bu * lambda_u)``."""
        operator = self._data.bilateral_operator
        state = self._data.state
        wp.launch(
            kernel=_build_bilateral_rhs,
            dim=(self._size.num_worlds, self._size.max_of_num_bilateral_joint_cts),
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.njc,
                problem.data.D,
                problem.data.v_f,
                operator.info.vio,
                state.bilateral_preconditioner,
                self._data.solution.lambdas,
                state.bilateral_rhs,
            ],
            device=self.device,
        )
        full_dim = operator.info.dim
        if active_dim is not None:
            operator.info.dim = active_dim
        try:
            self._bilateral_solver.solve(b=state.bilateral_rhs, x=state.bilateral_solution)
        finally:
            operator.info.dim = full_dim
        wp.launch(
            kernel=_scatter_bilateral_solution,
            dim=(self._size.num_worlds, self._size.max_of_num_bilateral_joint_cts),
            inputs=[
                problem.data.vio,
                problem.data.njc,
                operator.info.vio,
                state.bilateral_preconditioner,
                state.bilateral_solution,
                self._data.solution.lambdas,
            ],
            device=self.device,
        )

    def _factor_bilateral_block(self, problem: DualProblem):
        """Extract, symmetrically scale, and factor the bilateral block ``D_bb``."""
        operator = self._data.bilateral_operator
        operator.info.dim = self._data.bilateral_dim
        if isinstance(self._bilateral_solver, LDLBlockSparseSolver):
            sparse_factor.factor_dense(self._bilateral_solver, problem, self._data.state)
            return
        wp.launch(
            kernel=_copy_bilateral_block,
            dim=(
                self._size.num_worlds,
                self._size.max_of_num_bilateral_joint_cts * self._size.max_of_num_bilateral_joint_cts,
            ),
            inputs=[
                problem.data.dim,
                problem.data.njc,
                problem.data.D,
                operator.info.maxdim,
                operator.info.vio,
                self._data.state.kinematic_cts_offset,
                self._data.state.redundant_shifts,
                operator.mat,
                self._data.state.bilateral_preconditioner,
            ],
            device=self.device,
        )
        self._bilateral_solver.compute(A=operator.mat)

    def _solve_with_bilateral_direct_block(self, problem: DualProblem):
        """Solve coupled bilateral and unilateral constraint blocks."""
        if not self._use_schur_complement:
            self._solve_with_bilateral_alternation(problem)
            return

        self._solve_with_bilateral_schur_complement(problem)

    def _solve_with_bilateral_alternation(self, problem: DualProblem) -> None:
        """Alternate direct bilateral solves with projected unilateral sweeps."""
        self._factor_bilateral_block(problem)
        self._solve_bilateral_block(problem)
        if not self._has_unilateral_constraints:
            return

        wp.launch(
            kernel=_initialize_scc_status,
            dim=self._size.num_worlds,
            inputs=[self._data.config, self._data.status],
            device=self.device,
        )
        self._prepare_inequality_coloring(problem)
        for block_iteration in range(self._max_alternating_iterations):
            wp.launch(
                kernel=_compute_scc_unilateral_velocities,
                dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
                inputs=[
                    problem.data.dim,
                    problem.data.vio,
                    problem.data.nbc,
                    problem.data.nl,
                    problem.data.nc,
                    problem.data.bcgo,
                    problem.data.D,
                    problem.data.v_f,
                    self._data.solution.lambdas,
                    self._data.state.v_aug,
                ],
                device=self.device,
            )
            self._launch_colored_pgs(problem, block_iteration, enable_adaptive=False)
            if self._should_solve_bilateral_after_block(block_iteration):
                self._set_bilateral_active_dim(problem, block_iteration)
                self._solve_bilateral_block(problem, active_dim=self._data.state.bilateral_active_dim)

        self._set_bilateral_active_dim(problem, -1)
        self._solve_bilateral_block(problem, active_dim=self._data.state.bilateral_active_dim)
        wp.launch(
            kernel=_set_scc_direct_status_iterations,
            dim=self._size.num_worlds,
            inputs=[problem.data.nbc, problem.data.nl, problem.data.nc, self._data.config, False, self._data.status],
            device=self.device,
        )

    def _solve_with_bilateral_schur_complement(self, problem: DualProblem) -> None:
        """Solve projected unilateral updates after eliminating bilateral rows.

        The factorized bilateral block supplies the Schur-complement response
        used by every colored unilateral sweep. A final bilateral solve then
        recovers joint impulses consistent with the contact and limit solution.
        CUDA's fused path adaptively stops and reports its completed projected
        sweeps in :class:`SCCStatus`; CPU executes and reports the full configured
        sweep budget.
        """
        self._factor_bilateral_block(problem)
        self._solve_bilateral_block(problem)
        if not self._has_unilateral_constraints:
            return

        operator = self._data.bilateral_operator
        use_permutation = isinstance(self._bilateral_solver, LLTBlockedRCMSolver)
        permutation = self._bilateral_solver.P if use_permutation else self._data.state.dummy_permutation
        unilateral_begin = 0
        unilateral_count = self._max_unilateral_rows
        if isinstance(self._bilateral_solver, LDLBlockSparseSolver):
            sparse_factor.response_dense(self, problem)
        else:
            wp.launch(
                kernel=_solve_bilateral_contact_response,
                dim=(self._size.num_worlds, unilateral_count),
                inputs=[
                    problem.data.dim,
                    problem.data.njc,
                    operator.info.maxdim,
                    operator.info.vio,
                    self._data.state.bilateral_preconditioner,
                    problem.data.D,
                    self._bilateral_solver.L,
                    permutation,
                    use_permutation,
                    unilateral_begin,
                    self._data.state.projected_D,
                ],
                device=self.device,
            )
        wp.launch(
            kernel=_assemble_bilateral_contact_response,
            dim=(
                self._size.num_worlds,
                self._max_unilateral_rows,
                self._max_unilateral_rows,
            ),
            inputs=[
                problem.data.dim,
                problem.data.njc,
                operator.info.vio,
                self._data.state.bilateral_preconditioner,
                problem.data.D,
                permutation,
                use_permutation,
                self._data.state.projected_D,
            ],
            device=self.device,
        )

        wp.launch(
            kernel=_initialize_scc_status,
            dim=self._size.num_worlds,
            inputs=[
                self._data.config,
                self._data.status,
            ],
            device=self.device,
        )

        self._prepare_inequality_coloring(problem)
        wp.launch(
            kernel=_compute_scc_unilateral_velocities,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                problem.data.bcgo,
                problem.data.D,
                problem.data.v_f,
                self._data.solution.lambdas,
                self._data.state.v_aug,
            ],
            device=self.device,
        )
        self._launch_colored_pgs(
            problem,
            _FUSED_BILATERAL_BLOCK,
            enable_adaptive=self.device.is_cuda,
            D=self._data.state.projected_D,
        )

        self._set_bilateral_active_dim(problem, -1)
        self._solve_bilateral_block(problem, active_dim=self._data.state.bilateral_active_dim)

        wp.launch(
            kernel=_set_scc_direct_status_iterations,
            dim=self._size.num_worlds,
            inputs=[
                problem.data.nbc,
                problem.data.nl,
                problem.data.nc,
                self._data.config,
                wp.bool(self.device.is_cuda),
                self._data.status,
            ],
            device=self.device,
        )

    def _warmstart_from_solution(self, problem: DualProblem):
        # The stored solution is in the variables of the joint decoupling of its own step, whose
        # body share may differ from the current one, so express it in the current variables
        if problem.joint_decoupling is not None:
            problem.joint_decoupling.rebase_solution(self._data.solution.lambdas, self._data.solution.v_plus)
        wp.launch(
            kernel=apply_dual_preconditioner_to_solution,
            dim=(self._size.num_worlds, self._size.max_of_max_total_cts),
            inputs=[
                problem.data.dim,
                problem.data.vio,
                problem.data.P,
                self._data.solution.lambdas,
                self._data.solution.v_plus,
            ],
            device=self.device,
        )

    def _warmstart_from_containers(
        self,
        problem: DualProblem,
        model: ModelKamino,
        data: DataKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
    ):
        self._data.solution.zero()
        if model.size.sum_of_num_joints > 0:
            wp.launch(
                kernel=warmstart_joint_constraints,
                dim=model.size.sum_of_num_joints,
                inputs=[
                    model.time.dt,
                    model.joints.wid,
                    model.joints.num_dynamic_cts,
                    model.joints.num_kinematic_cts,
                    model.joints.num_friction_cts,
                    model.joints.num_effort_cts,
                    model.joints.dofs_offset,
                    model.joints.dynamic_cts_offset,
                    model.joints.kinematic_cts_offset,
                    model.joints.friction_cts_offset,
                    model.joints.effort_cts_offset,
                    model.joints.friction_cts_axis,
                    model.joints.effort_cts_axis,
                    model.joints.dynamic_cts_offset_total_cts,
                    model.joints.kinematic_cts_offset_total_cts,
                    model.joints.friction_cts_offset_total_cts,
                    model.joints.effort_cts_offset_total_cts,
                    data.joints.lambda_dyn_j,
                    data.joints.lambda_kin_j,
                    data.joints.lambda_f_j,
                    data.joints.lambda_tau_j,
                    data.joints.dq_j,
                    data.joints.inv_m_a,
                    data.joints.dq_b_a,
                    problem.data.P,
                    self._data.solution.lambdas,
                    self._data.solution.lambdas,
                    self._data.solution.v_plus,
                ],
                device=self.device,
            )
            # The containers hold the impulses of the original rows
            if problem.joint_decoupling is not None:
                problem.joint_decoupling.decouple_solution(
                    problem.data.P, self._data.solution.lambdas, self._data.solution.v_plus
                )
        if limits is not None and limits.model_max_limits_host > 0:
            wp.launch(
                kernel=warmstart_limit_constraints,
                dim=limits.model_max_limits_host,
                inputs=[
                    model.time.dt,
                    model.info.total_cts_offset,
                    data.info.limit_cts_group_offset,
                    limits.model_active_limits,
                    limits.wid,
                    limits.lid,
                    limits.reaction,
                    limits.velocity,
                    problem.data.P,
                    self._data.solution.lambdas,
                    self._data.solution.lambdas,
                    self._data.solution.v_plus,
                ],
                device=self.device,
            )
        if contacts is not None and contacts.model_max_contacts_host > 0:
            wp.launch(
                kernel=warmstart_contact_constraints,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    model.time.dt,
                    model.info.total_cts_offset,
                    data.info.contact_cts_group_offset,
                    contacts.model_active_contacts,
                    contacts.wid,
                    contacts.cid,
                    contacts.material,
                    contacts.reaction,
                    contacts.velocity,
                    problem.data.P,
                    self._data.solution.lambdas,
                    self._data.solution.lambdas,
                    self._data.solution.v_plus,
                ],
                device=self.device,
            )
            wp.launch(
                kernel=_scale_scc_tangential_warmstart,
                dim=contacts.model_max_contacts_host,
                inputs=[
                    model.info.total_cts_offset,
                    data.info.contact_cts_group_offset,
                    contacts.model_active_contacts,
                    contacts.wid,
                    contacts.cid,
                    self._data.config,
                    self._data.solution.lambdas,
                ],
                device=self.device,
            )
