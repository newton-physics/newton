# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Defines the :class:`SolverKaminoImpl` class, providing a physics backend for
simulating constrained multi-body systems for arbitrary mechanical assemblies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import warp as wp

# Newton imports
from ....core.types import override
from ....sim import Contacts, ModelFlags, State
from ...solver import SolverBase

# Kamino imports
from ..solver_kamino import SolverKamino
from .core.bodies import update_body_inertias, update_body_wrenches
from .core.control import ControlKamino
from .core.conversions import copy_step_state_kernel, gather_joint_multipliers, scatter_joint_multipliers
from .core.data import DataKamino
from .core.joints import JointCorrectionMode
from .core.model import ModelKamino
from .core.state import StateKamino
from .core.time import advance_time
from .dynamics.dual import DualProblem
from .dynamics.wrenches import (
    compute_constraint_body_wrenches,
    compute_joint_dof_body_wrenches,
    compute_joint_parent_wrenches,
)
from .geometry.contacts import ContactsKamino
from .integrators import ContactDetector, IntegratorEuler, IntegratorMoreauJean
from .kinematics.constraints import (
    make_unilateral_constraints_info,
    unpack_constraint_solutions,
    update_constraints_info,
)
from .kinematics.jacobians import DenseSystemJacobians, SparseSystemJacobians
from .kinematics.joints import (
    compute_joints_data,
    compute_joints_dynamics,
    extract_actuators_state_from_joints,
    extract_joints_state_from_actuators,
)
from .kinematics.limits import LimitsKamino
from .kinematics.resets import (
    get_base_q_from_joint_q_and_body_q,
    get_base_u_from_joint_u_and_body_u,
    reset_body_velocities,
    reset_body_wrenches,
    reset_joints_state_from_bodies_state,
    reset_time,
    set_body_q,
    set_floating_base,
)
from .linalg import ConjugateResidualSolver, ConjugateResidualSolverFused, IterativeSolver, LinearSolverNameToType
from .solvers.common import WarmStartMode
from .solvers.fk import ForwardKinematicsSolver
from .solvers.lox import LOXSolver
from .solvers.metrics import SolutionMetrics
from .solvers.padmm import PADMMSolver
from .solvers.scc import SCCSolver
from .solvers.warmstart import WarmstarterContacts, WarmstarterLimits

logger = logging.getLogger(__name__)

###
# Module interface
###

__all__ = [
    "SolverKaminoImpl",
]


###
# Interfaces
###


class SolverKaminoImpl(SolverBase):
    """
    The :class:`SolverKaminoImpl` class implements the core Kamino physics solver.

    This class currently holds the actual implementation of the solver, and is wrapped
    by the upper-level :class:`SolverKamino` class which serves as the main user-facing
    API for now. In the future, a complete refactoring of Kamino will integrate the solver
    and underlying components with Newton end-to-end and completely. At that point, the
    :class:`SolverKaminoImpl` class will be removed and its implementation merged into
    the :class:`SolverKamino` class.
    """

    Config = SolverKamino.Config
    """
    Defines a type alias of the public Kamino solver configuration container,
    including the selected forward-dynamics solver, convergence criteria, and
    options for the linear solver and preconditioning.
    """

    ResetCallbackType = Callable[["SolverKaminoImpl", StateKamino, wp.array[wp.bool] | None], None]
    """Defines the type signature for reset callback functions."""

    StepCallbackType = Callable[["SolverKaminoImpl", StateKamino, StateKamino, ControlKamino, ContactsKamino], None]
    """Defines the type signature for step callback functions."""

    REDETECTION_FLAGS = (
        ModelFlags.BODY_PROPERTIES
        | ModelFlags.BODY_INERTIAL_PROPERTIES
        | ModelFlags.JOINT_PROPERTIES
        | ModelFlags.JOINT_DOF_PROPERTIES
    )
    """Model changes after which the redundant kinematic joint constraints detected once are detected again."""

    def __init__(
        self,
        model: ModelKamino,
        contacts: ContactsKamino | None = None,
        config: SolverKaminoImpl.Config | None = None,
        *,
        midpoint_detection: bool = False,
        deterministic: bool = False,
    ):
        """
        Initializes the Kamino physics solver for the given set of multi-body systems
        defined in `model`, and the total contact allocations defined in `contacts`.

        Explicit solver config may be provided through the `config` argument. If no
        config is provided, a default config will be used.

        Args:
            model: The multi-body systems model to simulate.
            contacts: The contact data container for the simulation.
            config: Optional solver config.
            midpoint_detection: Whether a detector is passed to :meth:`step`,
                allowing the ``"moreau"`` integrator.
            deterministic: Whether to enable run-to-run deterministic solver paths.
        """
        # Ensure the input containers are valid
        if not isinstance(model, ModelKamino):
            raise TypeError(f"Invalid model container: Expected a `ModelKamino` instance, but got {type(model)}.")
        if contacts is not None and not isinstance(contacts, ContactsKamino):
            raise TypeError(
                f"Invalid contacts container: Expected a `ContactsKamino` instance, but got {type(contacts)}."
            )
        if config is not None and not isinstance(config, SolverKaminoImpl.Config):
            raise TypeError(
                f"Invalid solver config: Expected a `SolverKaminoImpl.Config` instance, but got {type(config)}."
            )

        # First initialize the base solver
        # NOTE: Although we pass the model here, we will re-assign it below
        # since currently Kamino defines its own :class`ModelKamino` class.
        super().__init__(model=model)
        self._model = model

        # If no explicit config is provided, attempt to create a config
        # from the model attributes (e.g. if imported from USD assets).
        # NOTE: `Config.from_model` will default-initialize if no relevant custom attributes were
        # found on the model, so `self._config` will always be fully initialized after this step.
        if config is None:
            config = self.Config.from_model(model._model)

        # Validate the solver configurations and raise errors early if invalid
        config.validate()

        # Cache the solver config and parse relevant options for internal use
        self._config: SolverKaminoImpl.Config = config
        if config.dynamics_solver == "padmm":
            warmstart_mode = config.padmm.warmstart_mode
            contact_warmstart_method = config.padmm.contact_warmstart_method
        elif config.dynamics_solver == "scc":
            warmstart_mode = config.scc.warmstart_mode
            contact_warmstart_method = config.scc.contact_warmstart_method
        elif config.dynamics_solver == "lox":
            warmstart_mode = "containers"
            contact_warmstart_method = config.lox.contact_warmstart_method
        else:
            raise ValueError(f"Unsupported dynamics solver: {config.dynamics_solver}")
        self._warmstart_mode = WarmStartMode.from_string(warmstart_mode)
        self._contact_warmstart_method = WarmstarterContacts.Method.from_string(contact_warmstart_method)
        self._rotation_correction: JointCorrectionMode = JointCorrectionMode.from_string(config.rotation_correction)

        # ---------------------------------------------------------------------------
        # TODO: Migrate this entire section into the constructor of `DualProblem`

        # Convert the linear solver type from the config literal to the concrete class, raising an error if invalid
        linear_solver_type = LinearSolverNameToType.get(self._config.dynamics.linear_solver_type, None)
        if linear_solver_type is None:
            raise ValueError(
                "Invalid linear solver type: Expected one of "
                f"{list(LinearSolverNameToType.keys())}, got '{linear_solver_type}'."
            )

        # The dual backends solve the dual problem; LOX solves its own primal problem
        # and builds the dual problem only for its metrics, without a linear solver.
        uses_lox = self._config.dynamics_solver == "lox"

        # Override the linear solver type to an iterative solver if
        # sparsity is enabled but the provided solver is not iterative
        if not uses_lox and self._config.sparse_dynamics and not issubclass(linear_solver_type, IterativeSolver):
            logger.warning(
                "Sparse dynamics requires an iterative solver, but got '%s'."
                " Defaulting to 'ConjugateResidualSolver' as the PADMM linear solver.",
                linear_solver_type.__name__,
            )
            linear_solver_type = ConjugateResidualSolver

        # ConjugateResidualSolverFused requires a BlockSparseMatrixFreeDelassusOperator,
        # which is only built when both sparse_dynamics and sparse_jacobian are enabled.
        if not uses_lox and issubclass(linear_solver_type, ConjugateResidualSolverFused):
            if not self._config.sparse_dynamics:
                logger.warning(
                    "ConjugateResidualSolverFused requires sparse dynamics. Enabling sparse_dynamics automatically."
                )
                self._config.sparse_dynamics = True
            if not self._config.sparse_jacobian:
                logger.warning(
                    "ConjugateResidualSolverFused requires sparse Jacobians. Enabling sparse_jacobian automatically."
                )
                self._config.sparse_jacobian = True

        # If graph conditionals are disabled in the PADMM solver, ensure that they
        # are also disabled in the linear solver if it is an iterative solver.
        linear_solver_kwargs = dict(self._config.dynamics.linear_solver_kwargs)
        if not self._config.padmm.use_graph_conditionals and issubclass(linear_solver_type, IterativeSolver):
            linear_solver_kwargs.setdefault("use_graph_conditionals", False)

        # Resolve the effective integrator before configuring physical compliance.
        # LOX solves the velocity of singular (prescribed) bodies, which the integrators then advance.
        integrate_singular_bodies = self._config.dynamics_solver == "lox"
        # External contacts are evaluated at the start of a step; Moreau requires midpoint detection.
        if self._config.integrator == "euler":
            self._integrator = IntegratorEuler(
                model=self._model,
                alpha=self._config.angular_velocity_damping,
                integrate_singular_bodies=integrate_singular_bodies,
            )
        elif self._config.integrator == "moreau":
            if midpoint_detection:
                self._integrator = IntegratorMoreauJean(
                    model=self._model,
                    alpha=self._config.angular_velocity_damping,
                    integrate_singular_bodies=integrate_singular_bodies,
                )
            else:
                logger.warning(
                    "Falling back to the 'euler' integrator: 'moreau' requires "
                    "a solver-owned collision pipeline to generate contacts at the mid-point."
                )
                self._integrator = IntegratorEuler(
                    model=self._model,
                    alpha=self._config.angular_velocity_damping,
                    integrate_singular_bodies=integrate_singular_bodies,
                )
        else:
            raise ValueError(
                f"Unsupported integrator type: Expected 'euler' or 'moreau', but got {self._config.integrator}."
            )

        # Bundle both constraint stabilization and forward-
        # dynamics problem configurations into a single object
        problem_fd_config = DualProblem.Config(
            constraints=self._config.constraints,
            dynamics=self._config.dynamics,
            position_update_fraction=0.5 if isinstance(self._integrator, IntegratorMoreauJean) else 1.0,
            # TODO: linear_solver_type=linear_solver_type,
            # TODO: linear_solver_kwargs=linear_solver_kwargs,
            # TODO: sparse=bool(self._config.sparse_dynamics),
        )

        # ---------------------------------------------------------------------------

        # Allocate internal time-varying solver data
        self._data = self._model.data()

        # Allocate a joint-limits interface
        self._limits = LimitsKamino(model=self._model)

        # Construct the unilateral constraints members in the model info
        make_unilateral_constraints_info(model=self._model, data=self._data, limits=self._limits, contacts=contacts)

        # Allocate Jacobians data on the device
        if self._config.sparse_jacobian:
            self._jacobians = SparseSystemJacobians(
                model=self._model,
                limits=self._limits,
                contacts=contacts,
            )
        else:
            self._jacobians = DenseSystemJacobians(
                model=self._model,
                limits=self._limits,
                contacts=contacts,
            )

        # Allocate the dual problem data on the device
        uses_dense_scc = self._config.dynamics_solver == "scc" and not self._config.sparse_dynamics
        self._problem_fd: DualProblem | None = None
        if not uses_lox or (self._config.compute_solution_metrics and self._model.size.sum_of_max_total_cts > 0):
            self._problem_fd = DualProblem(
                model=self._model,
                data=self._data,
                limits=self._limits,
                contacts=contacts,
                jacobians=self._jacobians,
                config=problem_fd_config,
                solver=None if uses_lox or uses_dense_scc else linear_solver_type,
                solver_kwargs=None if uses_lox or uses_dense_scc else linear_solver_kwargs,
                sparse=self._config.sparse_dynamics,
                decouple_joint_dynamics=self._config.dynamics_solver in ("padmm", "scc"),
                deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED,
            )

        # Allocate the impulses that act on the bodies, and the impulses of the original rows,
        # when joint friction and effort rows are decoupled from the joint dynamics (see `_update_constraints`)
        self._body_lambdas = None
        self._joint_lambdas = None
        if self._problem_fd is not None and self._problem_fd.joint_decoupling is not None:
            num_cts = self._model.size.sum_of_max_total_cts
            self._body_lambdas = wp.zeros(num_cts, dtype=wp.float32, device=self._model.device)
            self._joint_lambdas = wp.zeros(num_cts, dtype=wp.float32, device=self._model.device)

        # Allocate the forward dynamics solver on the device
        if self._config.dynamics_solver == "lox":
            self._solver_fd = LOXSolver(
                model=self._model,
                data=self._data,
                jacobians=self._jacobians,
                limits=self._limits,
                contacts=contacts,
                config=self._config.lox,
                constraints=self._config.constraints,
                rotation_correction=self._rotation_correction,
                compute_solution_metrics=self._problem_fd is not None,
                deterministic=deterministic,
            )
        elif self._config.dynamics_solver == "padmm":
            self._solver_fd = PADMMSolver(
                model=self._model,
                problem=self._problem_fd,
                config=self._config.padmm,
                warmstart=self._warmstart_mode,
                use_acceleration=self._config.padmm.use_acceleration,
                use_graph_conditionals=self._config.padmm.use_graph_conditionals,
                collect_info=self._config.collect_solver_info,
            )
        elif self._config.dynamics_solver == "scc":
            # SCC consumes Kamino's unified joint, limit, and contact
            # DualProblem rather than rebuilding standalone constraint pipelines.
            self._solver_fd = SCCSolver(
                model=self._model,
                data=self._data,
                limits=self._limits,
                contacts=contacts,
                jacobians=self._jacobians if isinstance(self._jacobians, SparseSystemJacobians) else None,
                problem=self._problem_fd,
                config=self._config.scc,
                warmstart=self._warmstart_mode,
                collect_info=self._config.collect_solver_info,
                deterministic=deterministic,
            )
        else:
            raise ValueError(f"Unsupported dynamics solver: {self._config.dynamics_solver}")

        # Allocate the forward kinematics solver on the device
        self._solver_fk = None
        if self._config.use_fk_solver:
            self._solver_fk = ForwardKinematicsSolver(model=self._model, config=self._config.fk)

        # Allocate additional internal data for reset operations
        with wp.ScopedDevice(self._model.device):
            self._base_q = wp.zeros(shape=(self._model.size.num_worlds,), dtype=wp.transformf)
            self._base_u = wp.zeros(shape=(self._model.size.num_worlds,), dtype=wp.spatial_vectorf)
            self._bodies_u_zeros = wp.zeros(shape=(self._model.size.sum_of_num_bodies,), dtype=wp.spatial_vectorf)
            self._actuators_q = wp.zeros(
                shape=(self._model.size.sum_of_num_fk_actuated_joint_coords,), dtype=wp.float32
            )
            self._actuators_u = wp.zeros(shape=(self._model.size.sum_of_num_fk_actuated_joint_dofs,), dtype=wp.float32)
            self._reset_joint_q_ref = wp.empty_like(self._model.joints.q_j_0)

        # Allocate the contacts warmstarter if enabled
        self._ws_limits: WarmstarterLimits | None = None
        self._ws_contacts: WarmstarterContacts | None = None
        if self._warmstart_mode == WarmStartMode.CONTAINERS:
            self._ws_limits = WarmstarterLimits(limits=self._limits)
            self._ws_contacts = WarmstarterContacts(
                contacts=contacts,
                method=self._contact_warmstart_method,
            )

        # Allocate the solution metrics evaluator if enabled
        self._metrics: SolutionMetrics | None = None
        if self._config.compute_solution_metrics:
            self._metrics = SolutionMetrics(model=self._model)

        # Initialize callbacks
        self._pre_reset_cb: SolverKaminoImpl.ResetCallbackType | None = None
        self._post_reset_cb: SolverKaminoImpl.ResetCallbackType | None = None
        self._pre_step_cb: SolverKaminoImpl.StepCallbackType | None = None
        self._mid_step_cb: SolverKaminoImpl.StepCallbackType | None = None
        self._post_step_cb: SolverKaminoImpl.StepCallbackType | None = None

        # Output of the parent wrenches, if requested for the current step
        self._body_parent_f: wp.array[wp.spatial_vectorf] | None = None

        if self._config.dynamics_solver == "lox":
            self._forward_dynamics = self._solver_fd.solve_forward_dynamics
        else:
            self._forward_dynamics = self._solve_dual_forward_dynamics

        # LOX moves the bodies welded to kinematic bodies with them, when the model has any
        self._carry_welded_bodies = self._config.dynamics_solver == "lox" and self._solver_fd.has_welded_bodies

        # Initialize all internal solver data
        with wp.ScopedDevice(self._model.device):
            self._reset()
            if self._config.dynamics_solver == "lox":
                # Seed at the configured reference time step so that no user call is needed
                self._solver_fd.joint_penalty_scale_seed(float(self._config.lox.joint_penalty_seed_time_step))

    ###
    # Properties
    ###

    @property
    def config(self) -> SolverKaminoImpl.Config:
        """
        Returns the host-side cache of high-level solver config.
        """
        return self._config

    @property
    def device(self) -> wp.DeviceLike:
        """
        Returns the device where the solver data is allocated.
        """
        return self._model.device

    @property
    def data(self) -> DataKamino:
        """
        Returns the internal solver data container.
        """
        return self._data

    @property
    def problem_fd(self) -> DualProblem | None:
        """
        Returns the dual forward dynamics problem.

        The dual backends solve it; with LOX, it is only built to evaluate the solution
        metrics, and is ``None`` when metrics are disabled or the model has no constraints.
        """
        return self._problem_fd

    @property
    def solver_status(self) -> wp.array[Any]:
        """Returns the active forward dynamics backend's per-world status array."""
        return self._solver_fd.data.status

    @property
    def solver_fd(self) -> PADMMSolver | SCCSolver | LOXSolver:
        """
        Returns the forward dynamics solver.
        """
        return self._solver_fd

    @property
    def solver_fk(self) -> ForwardKinematicsSolver | None:
        """
        Returns the forward kinematics solver backend, if it was initialized.
        """
        return self._solver_fk

    @property
    def metrics(self) -> SolutionMetrics | None:
        """
        Returns the solution metrics evaluator, if enabled.
        """
        return self._metrics

    @property
    def cull_unreachable_contacts(self) -> bool:
        """
        Returns whether the speculative contacts that cannot close their gap within the step are culled.

        LOX keeps them, since its contact law lets a separated contact close its gap within the step.
        """
        return self._config.dynamics_solver != "lox" and self._config.dynamics.cull_unreachable_contacts

    ###
    # Configurations
    ###

    def set_pre_reset_callback(self, callback: ResetCallbackType):
        """
        Set a reset callback to be called at the beginning of each call to `reset_*()` methods.
        """
        self._pre_reset_cb = callback

    def set_post_reset_callback(self, callback: ResetCallbackType):
        """
        Set a reset callback to be called at the end of each call to to `reset_*()` methods.
        """
        self._post_reset_cb = callback

    def set_pre_step_callback(self, callback: StepCallbackType):
        """
        Sets a callback to be called before forward dynamics solve.

        The callback runs after limit and contact detection and the Jacobian update, and before
        the control inputs are read, so control changes made by the callback apply to the same step.
        """
        self._pre_step_cb = callback

    def set_mid_step_callback(self, callback: StepCallbackType):
        """
        Sets a callback to be called between forward dynamics solver and state integration.
        """
        self._mid_step_cb = callback

    def set_post_step_callback(self, callback: StepCallbackType):
        """
        Sets a callback to be called after state integration.
        """
        self._post_step_cb = callback

    ###
    # Solver API
    ###

    def reset(
        self,
        state: StateKamino,
        world_mask: wp.array[wp.bool] | None = None,
        config: SolverKamino.ResetConfig | None = None,
        success_mask: wp.array[wp.bool] | None = None,
    ):
        """
        Reset the Kamino solver state.

        Performs a configurable in-place reset of the simulation state, in all or a subset
        of worlds, setting body poses and velocities selectively to default or current values,
        or as per joint coordinates/velocities, using a forward kinematics solve.
        This is optionally combined with a reset of the pose and velocity of the floating base.

        All state components are reset consistently with the new body poses and velocities
        (unless prescribed otherwise by state flags), and solver-internal buffers are cleared.

        Args:
            state: The simulation state to reset (modified in place).
            world_mask: Optional array of per-world masks indicating which
                worlds should be reset.
                Shape of ``(num_worlds,)``.
            config: Optional reset configuration, controlling the reset behavior
                for body poses/velocities as well as floating base pose/velocity.
                If not provided, all components are reset to default (initial) values.
            success_mask: Optional mask, filled with a success boolean per world if provided
                (True if reset successfully, False if not reset due to world_mask, or if reset
                was unsuccessful, e.g. due to an unconverged FK solve).
        """

        def _check_length(data: wp.array[Any], name: str, expected: int):
            if data is not None and data.shape[0] != expected:
                raise ValueError(f"Invalid shape for {name}: Expected ({expected},), but got {data.shape}.")

        # Validate world mask
        _check_length(world_mask, "world_mask", self._model.size.num_worlds)

        # Resolve and validate reset config
        config = SolverKamino.ResetConfig.to_default() if config is None else config
        if isinstance(config.body_poses, SolverKamino.ResetConfig.FromJointQ):
            _check_length(
                config.body_poses.joint_q,
                "config.body_poses.joint_q",
                self._model.size.sum_of_num_joint_coords,
            )
        if isinstance(config.body_poses, SolverKamino.ResetConfig.FromActuatorQ):
            _check_length(
                config.body_poses.actuator_q,
                "config.body_poses.actuator_q",
                self._model.size.sum_of_num_fk_actuated_joint_coords,
            )
        if isinstance(config.body_velocities, SolverKamino.ResetConfig.FromJointU):
            _check_length(
                config.body_velocities.joint_u,
                "config.body_velocities.joint_u",
                self._model.size.sum_of_num_joint_dofs,
            )
        if isinstance(config.body_velocities, SolverKamino.ResetConfig.FromActuatorU):
            _check_length(
                config.body_velocities.actuator_u,
                "config.body_velocities.actuator_u",
                self._model.size.sum_of_num_fk_actuated_joint_dofs,
            )
        if isinstance(config.base_pose, SolverKamino.ResetConfig.FromJointQ):
            _check_length(
                config.base_pose.joint_q,
                "config.base_pose.joint_q",
                self._model.size.sum_of_num_joint_coords,
            )
        if isinstance(config.base_pose, SolverKamino.ResetConfig.FromBaseQ):
            _check_length(config.base_pose.base_q, "config.base_pose.base_q", self._model.size.num_worlds)
        if isinstance(config.base_velocity, SolverKamino.ResetConfig.FromJointU):
            _check_length(
                config.base_velocity.joint_u,
                "config.base_velocity.joint_u",
                self._model.size.sum_of_num_joint_dofs,
            )
        if isinstance(config.base_velocity, SolverKamino.ResetConfig.FromBaseU):
            _check_length(config.base_velocity.base_u, "config.base_velocity.base_u", self._model.size.num_worlds)

        # Warn if any world does not have an assigned base body when base attributes are provided.
        if (
            not (
                isinstance(config.base_pose, SolverKamino.ResetConfig.ToDefault)
                or isinstance(config.base_pose, SolverKamino.ResetConfig.Preserve)
            )
            or not (
                isinstance(config.base_velocity, SolverKamino.ResetConfig.ToDefault)
                or isinstance(config.base_velocity, SolverKamino.ResetConfig.Preserve)
            )
        ) and self._model.info.has_world_without_base_body:
            logger.warning(
                "Some worlds have no free-floating base body assigned, possibly due to a non-free articulation root (fixed-base system). "
                "Base pose/velocity resets will have no effect for those worlds."
            )

        # Run the pre-reset callback if it has been set
        self._run_pre_reset_callback(state_out=state, world_mask=world_mask)

        # Resolve target joint_q
        joint_q = None
        if isinstance(config.body_poses, SolverKamino.ResetConfig.FromJointQ):
            joint_q = config.body_poses.joint_q
            joint_q = state.q_j if joint_q is None else joint_q

        # Resolve target joint_u
        joint_u = None
        if isinstance(config.body_velocities, SolverKamino.ResetConfig.FromJointU):
            # Reset config explicitly provides joint_u
            joint_u = config.body_velocities.joint_u
            joint_u = state.dq_j if joint_u is None else joint_u
        elif not isinstance(config.body_poses, SolverKamino.ResetConfig.Preserve) and isinstance(
            config.body_velocities, SolverKamino.ResetConfig.Preserve
        ):
            # Preserve velocities but not poses: transfer current joint_u to new poses
            joint_u = state.dq_j

        # Resolve target actuator_q and actuator_u
        actuator_q = None
        actuator_u = None
        if isinstance(config.body_poses, SolverKamino.ResetConfig.FromActuatorQ):
            actuator_q = config.body_poses.actuator_q
        if isinstance(config.body_velocities, SolverKamino.ResetConfig.FromActuatorU):
            actuator_u = config.body_velocities.actuator_u
        use_actuator_q_ref = (
            self._solver_fk is not None
            and self._solver_fk.has_actuated_d6_or_gimbal
            and joint_q is None
            and actuator_q is None
            and (joint_u is not None or actuator_u is not None)
        )
        if joint_q is not None or joint_u is not None or use_actuator_q_ref:
            if self._solver_fk is None:
                quantity = "coordinates" if joint_q is not None else "velocities"
                raise RuntimeError(f"The FK solver must be enabled to use resets from joint {quantity}.")
            source_q = joint_q if joint_q is not None else state.q_j
            if use_actuator_q_ref and isinstance(config.body_poses, SolverKamino.ResetConfig.ToDefault):
                source_q = self._model.joints.q_j_0
            # Extract joint state into pre-allocated actuator state buffers
            extract_actuators_state_from_joints(
                model=self._model,
                joint_q=source_q,
                joint_u=joint_u if joint_u is not None else state.dq_j,
                actuator_q=self._actuators_q,
                actuator_u=self._actuators_u,
                world_mask=world_mask,
                actuated_coords_offset=self._solver_fk.source_actuated_coords_offset,
                actuated_dofs_offset=self._solver_fk.source_actuated_dofs_offset,
            )
            actuator_q = self._actuators_q if joint_q is not None else actuator_q
            actuator_u = self._actuators_u if joint_u is not None else actuator_u

        # Resolve target base_q
        base_q = None
        if isinstance(config.base_pose, SolverKamino.ResetConfig.ToDefault):
            # Set base pose to default if body poses are not already reset to default
            if not isinstance(config.body_poses, SolverKamino.ResetConfig.ToDefault):
                get_base_q_from_joint_q_and_body_q(
                    model=self._model,
                    joint_q=self._model.joints.q_j_0,
                    body_q=self._model.bodies.q_i_0,
                    base_q=self._base_q,
                    world_mask=world_mask,
                )
                base_q = self._base_q
        elif isinstance(config.base_pose, SolverKamino.ResetConfig.Preserve):
            # Extract current base pose if body poses are modified but base should be preserved
            if not isinstance(config.body_poses, SolverKamino.ResetConfig.Preserve):
                get_base_q_from_joint_q_and_body_q(
                    model=self._model, joint_q=state.q_j, body_q=state.q_i, base_q=self._base_q, world_mask=world_mask
                )
                base_q = self._base_q
        elif isinstance(config.base_pose, SolverKamino.ResetConfig.FromJointQ):
            # Extract base pose from provided joint_q (defaulting to extraction from body_q_0 if no base joint)
            base_joint_q = config.base_pose.joint_q
            get_base_q_from_joint_q_and_body_q(
                model=self._model,
                joint_q=state.q_j if base_joint_q is None else base_joint_q,
                body_q=self._model.bodies.q_i_0,
                base_q=self._base_q,
                world_mask=world_mask,
            )
            base_q = self._base_q
        elif isinstance(config.base_pose, SolverKamino.ResetConfig.FromBaseQ):
            # Set base_q to provided value
            base_q = config.base_pose.base_q

        # Resolve target base_u
        base_u = None
        relative_base_u = False
        if isinstance(config.base_velocity, SolverKamino.ResetConfig.ToDefault):
            # Set base velocity to zero if body velocities are not already reset to zero
            if not isinstance(config.body_velocities, SolverKamino.ResetConfig.ToDefault):
                self._base_u.zero_()
                base_u = self._base_u
        elif isinstance(config.base_velocity, SolverKamino.ResetConfig.Preserve):
            # Extract current base velocity if body poses/velocities are modified but base velocity should be preserved
            if not isinstance(config.body_poses, SolverKamino.ResetConfig.Preserve) or not isinstance(
                config.body_velocities, SolverKamino.ResetConfig.Preserve
            ):
                get_base_u_from_joint_u_and_body_u(
                    model=self._model, joint_u=state.dq_j, body_u=state.u_i, base_u=self._base_u, world_mask=world_mask
                )
                base_u = self._base_u
                relative_base_u = True  # We preserve base_u relative to the transform applied due to base_q
        elif isinstance(config.base_velocity, SolverKamino.ResetConfig.FromJointU):
            # Extract base velocity from provided joint_u (defaulting to extraction from body_u_0 if no base joint)
            joint_u = config.base_velocity.joint_u
            joint_u = state.dq_j if joint_u is None else joint_u
            get_base_u_from_joint_u_and_body_u(
                model=self._model,
                joint_u=joint_u,
                body_u=self._model.bodies.u_i_0,
                base_u=self._base_u,
                world_mask=world_mask,
            )
            base_u = self._base_u
        elif isinstance(config.base_velocity, SolverKamino.ResetConfig.FromBaseU):
            # Set base_u to provided value
            base_u = config.base_velocity.base_u

        # Body poses: run FK or reset to default if applicable
        if actuator_q is not None:
            if self._solver_fk is None:
                raise RuntimeError("The FK solver must be enabled to use resets from joint coordinates.")
            self._solver_fk.run_fk_solve(
                actuator_q=actuator_q,
                body_q=state.q_i,
                base_q=base_q,
                actuator_u=actuator_u,
                base_u=base_u if actuator_u is not None else None,
                body_u=state.u_i if actuator_u is not None else None,
                world_mask=world_mask,
            )
        elif isinstance(config.body_poses, SolverKamino.ResetConfig.ToDefault):
            set_body_q(
                model=self._model, body_q_in=self._model.bodies.q_i_0, body_q_out=state.q_i, world_mask=world_mask
            )

        # Body velocities: run FK (if not already done) or reset to default if needed
        if actuator_u is not None and actuator_q is None:  # Velocity-level only FK
            if self._solver_fk is None:
                raise RuntimeError("The FK solver must be enabled to use resets from joint velocities.")
            self._solver_fk.solve_for_body_velocities(
                actuator_u=actuator_u,
                body_q=state.q_i,
                body_u=state.u_i,
                base_u=base_u,
                target_rel_transforms=None,
                world_mask=world_mask,
                actuator_q_ref=self._actuators_q if use_actuator_q_ref else None,
            )
        elif isinstance(config.body_velocities, SolverKamino.ResetConfig.ToDefault):
            reset_body_velocities(self._model, state, world_mask)

        # Base pose and velocity: transform body poses and velocities if not already passed to FK
        apply_base_q_needed = base_q is not None and actuator_q is None
        apply_base_u_needed = base_u is not None and actuator_u is None
        if apply_base_q_needed or apply_base_u_needed:
            set_floating_base(
                model=self._model,
                base_q=base_q if apply_base_q_needed else None,
                base_u=base_u if apply_base_u_needed else None,
                body_q=state.q_i,
                body_u=state.u_i,
                world_mask=world_mask,
                relative_base_u=relative_base_u,
            )

        # Snapshot the pose reference before reconstructing joint coordinates in place.
        joint_q_ref = joint_q
        if isinstance(config.body_poses, SolverKamino.ResetConfig.Preserve):
            joint_q_ref = state.q_j
        if joint_q_ref is not None:
            wp.copy(self._reset_joint_q_ref, joint_q_ref)
            joint_q_ref = self._reset_joint_q_ref
        elif isinstance(config.body_poses, SolverKamino.ResetConfig.FromActuatorQ):
            joint_q_ref = self._reset_joint_q_ref
            wp.copy(joint_q_ref, self._model.joints.q_j_0)
            extract_joints_state_from_actuators(
                model=self._model,
                world_mask=world_mask,
                actuator_q=config.body_poses.actuator_q,
                actuator_u=None,
                joint_q=joint_q_ref,
                joint_u=None,
                actuated_coords_offset=self._solver_fk.source_actuated_coords_offset,
            )

        # Fill/reset remaining state components based on body poses and velocities.
        reset_joints_state_from_bodies_state(
            self._model,
            state,
            world_mask,
            rotation_correction=self._rotation_correction,
            angular_q_ref=joint_q_ref,
        )
        reset_body_wrenches(self._model, state, world_mask)

        # Reset solver internals
        self._reset_solver_data(world_mask=world_mask)

        # Fill success mask
        if success_mask is not None:
            # Currently, only the position-level (iterative) FK solve can fail
            if actuator_q is not None:
                wp.copy(success_mask, self._solver_fk.data.gauss_newton.success)
            elif world_mask is not None:
                wp.copy(success_mask, world_mask)
            else:
                success_mask.fill_(True)

        # Run the post-reset callback if it has been set
        self._run_post_reset_callback(state_out=state, world_mask=world_mask)

    @override
    def step(
        self,
        state_in: StateKamino,
        state_out: StateKamino,
        control: ControlKamino,
        contacts: ContactsKamino | None = None,
        detector: ContactDetector | None = None,
        dt: float | None = None,
        body_parent_f: wp.array[wp.spatial_vectorf] | None = None,
    ):
        """
        Progresses the simulation by a single time-step `dt` given the current
        state `state_in`, control inputs `control`, and set of active contacts
        `contacts`. The updated state is written to `state_out`.

        Args:
            state_in: The input current state of the simulation.
            state_out: The output next state after time integration.
            control: The input controls applied to the system.
            contacts: The set of active contacts.
            detector: An optional contact detector to use for generating contacts at the current state.
                If `None`, the `contacts` data will be used as the current set of active contacts.
            dt: A uniform time-step to apply uniformly to all worlds of the simulation.
            body_parent_f: An optional output for the wrenches applied on each body by its incoming joints,
                computed from the control inputs and constraint reactions of the dynamics solve.
                Only supported by the PADMM and SCC dynamics solvers.
        """
        # If specified, configure the internal per-world solver time-step uniformly from the input argument
        if dt is not None:
            self._model.time.set_uniform_timestep(dt)
        self._body_parent_f = body_parent_f

        # Copy the new input state and control to the internal solver data
        self._read_step_inputs(state_in=state_in, control_in=control)
        if self._carry_welded_bodies:
            self._solver_fd.carry_welded_bodies()

        # Execute state integration:
        #  - Optionally calls limit and contact detection to generate unilateral constraints
        #  - Solves the forward dynamics sub-problem to compute constraint reactions
        #  - Integrates the state forward in time
        self._integrator.integrate(
            forward=self._solve_forward_dynamics,
            model=self._model,
            data=self._data,
            state_in=state_in,
            state_out=state_out,
            control=control,
            limits=self._limits,
            contacts=contacts,
            detector=detector,
        )
        if self._carry_welded_bodies:
            self._solver_fd.carry_welded_bodies()

        # Update the internal joint states from the
        # updated body states after time-integration
        self._update_joints_data()

        # Compute solver solution metrics if enabled
        self._compute_metrics(state_in=state_in, contacts=contacts)

        # Update time-keeping (i.e. physical time and discrete steps)
        self._advance_time()

        # Run the post-step callback if it has been set
        self._run_poststep_callback(state_in, state_out, control, contacts)

        # Copy the updated internal solver state to the output state
        self._write_step_output(state_out=state_out)

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        if self._solver_fk is not None:
            self._solver_fk.notify_model_changed(flags)
        self._solver_fd.notify_model_changed(flags)

        # Detect the redundant kinematic joint constraints again if the default pose or the joint frames changed
        # NOTE: This overwrites the internal state data, which the next step reads again from its input state,
        # so notifications must not be issued during a step, e.g. from the step callbacks
        if flags & self.REDETECTION_FLAGS and self._detects_redundant_kinematics_once():
            with wp.ScopedDevice(self._model.device):
                self._reset_to_default_state()
                self._detect_redundant_kinematics()

    def validate_model_changed(self, flags: ModelFlags | int) -> None:
        """Validate solver-specific structural invariants before model updates."""
        if self._solver_fk is not None:
            self._solver_fk.validate_model_changed(flags)
        self._solver_fd.validate_model_changed(flags)

    @override
    def update_contacts(self, contacts: Contacts, state: State | None = None) -> None:
        pass  # TODO: Migrate implementation when we fully integrate with Newton

    @override
    @classmethod
    def register_custom_attributes(cls, flags: int):
        pass  # TODO: Migrate implementation when we fully integrate with Newton

    ###
    # Internals - Callback Operations
    ###

    def _run_pre_reset_callback(self, state_out: StateKamino, world_mask: wp.array[wp.bool] | None):
        """
        Runs the pre-reset callback if it has been set.
        """
        if self._pre_reset_cb is not None:
            self._pre_reset_cb(self, state_out, world_mask)

    def _run_post_reset_callback(self, state_out: StateKamino, world_mask: wp.array[wp.bool] | None):
        """
        Runs the post-reset callback if it has been set.
        """
        if self._post_reset_cb is not None:
            self._post_reset_cb(self, state_out, world_mask)

    def _run_prestep_callback(
        self, state_in: StateKamino, state_out: StateKamino, control: ControlKamino, contacts: ContactsKamino
    ):
        """
        Runs the pre-step callback if it has been set.
        """
        if self._pre_step_cb is not None:
            self._pre_step_cb(self, state_in, state_out, control, contacts)

    def _run_midstep_callback(
        self, state_in: StateKamino, state_out: StateKamino, control: ControlKamino, contacts: ContactsKamino
    ):
        """
        Runs the mid-step callback if it has been set.
        """
        if self._mid_step_cb is not None:
            self._mid_step_cb(self, state_in, state_out, control, contacts)

    def _run_poststep_callback(
        self, state_in: StateKamino, state_out: StateKamino, control: ControlKamino, contacts: ContactsKamino
    ):
        """
        Executes the post-step callback if it has been set.
        """
        if self._post_step_cb is not None:
            self._post_step_cb(self, state_in, state_out, control, contacts)

    ###
    # Internals - Input/Output Operations
    ###

    def _read_step_inputs(self, state_in: StateKamino, control_in: ControlKamino):
        """
        Updates the internal solver data from the input state and control.

        Control inputs (tau_j, q_j_ref, dq_j_ref, tau_j_ref) are aliased
        directly to avoid redundant device-to-device copies since they are
        only read during a step. State arrays must still be copied because
        the solver modifies them in-place.
        """
        # TODO: Remove corresponding data copies
        # by directly using the input containers
        bodies, joints = self._data.bodies, self._data.joints
        sources = [
            state_in.q_i,
            state_in.u_i,
            state_in.w_i,
            state_in.w_i_e,
            state_in.q_j,
            state_in.q_j_p,
            state_in.dq_j,
            state_in.lambda_kin_j,
        ]
        wp.launch(
            copy_step_state_kernel,
            dim=max(a.shape[0] for a in sources),
            inputs=sources,
            outputs=[
                bodies.q_i,
                bodies.u_i,
                bodies.w_i,
                bodies.w_e_i,
                joints.q_j,
                joints.q_j_p,
                joints.dq_j,
                joints.lambda_kin_j,
            ],
            device=bodies.q_i.device,
        )
        gather_joint_multipliers(self._model, state_in, self._data.joints)
        # Alias read-only control inputs
        self._data.joints.tau_j = control_in.tau_j
        self._data.joints.q_j_ref = control_in.q_j_ref
        self._data.joints.dq_j_ref = control_in.dq_j_ref
        self._data.joints.tau_j_ref = control_in.tau_j_ref

    def _write_step_output(self, state_out: StateKamino):
        """
        Updates the output state from the internal solver data.
        """
        # TODO: Remove corresponding data copies
        # by directly using the input containers
        bodies, joints = self._data.bodies, self._data.joints
        # External wrenches (w_i_e) are a step input and are never written to the output state.
        sources = [
            bodies.q_i,
            bodies.u_i,
            bodies.w_i,
            None,
            joints.q_j,
            joints.q_j_p,
            joints.dq_j,
            joints.lambda_kin_j,
        ]
        wp.launch(
            copy_step_state_kernel,
            dim=max(a.shape[0] for a in sources if a is not None),
            inputs=sources,
            outputs=[
                state_out.q_i,
                state_out.u_i,
                state_out.w_i,
                None,
                state_out.q_j,
                state_out.q_j_p,
                state_out.dq_j,
                state_out.lambda_kin_j,
            ],
            device=bodies.q_i.device,
        )
        scatter_joint_multipliers(self._model, self._data.joints, state_out)

    ###
    # Internals - Reset Operations
    ###

    def _reset(self):
        """
        Performs a hard-reset of all solver internal data.
        """
        # Reset internal time-keeping data
        self._data.time.reset()

        # Reset the bodies, joints and constraints to their model default states
        self._reset_to_default_state()
        self._data.joints.clear_actuation_forces()

        # Initialize the system Jacobians so that they may be available after reset
        # NOTE: This is not strictly necessary, but serves advanced users who may
        # want to query Jacobians in controllers immediately after a reset operation.
        self._jacobians.build(
            model=self._model,
            data=self._data,
            limits=None,
            contacts=None,
            reset_to_zero=True,
        )

        # Detect the redundant kinematic joint constraints at the default state, if only detected once
        if self._detects_redundant_kinematics_once():
            self._detect_redundant_kinematics()

        # Reset the forward dynamics solver
        self._solver_fd.reset()

    def _reset_to_default_state(self):
        """
        Resets the bodies, joints and constraint info of the internal data to the model default states.

        The joint actuation forces are kept, since they alias the control inputs of the last step.
        """
        # Reset all bodies to their model default states
        self._data.bodies.clear_all_wrenches()
        wp.copy(self._data.bodies.q_i, self._model.bodies.q_i_0)
        wp.copy(self._data.bodies.u_i, self._model.bodies.u_i_0)
        update_body_inertias(model=self._model.bodies, data=self._data.bodies)

        # Reset all joints to their model default states
        self._data.joints.reset_state(q_j_0=self._model.joints.q_j_0)
        self._data.joints.clear_residuals()
        self._data.joints.clear_constraint_reactions()

        # Reset the joint-limits interface
        self._limits.reset()

        # Initialize the constraint state info
        self._data.info.num_limits.zero_()
        self._data.info.num_contacts.zero_()
        update_constraints_info(model=self._model, data=self._data)

    def _detects_redundant_kinematics_once(self) -> bool:
        """
        Returns whether the forward dynamics solver detects the redundant kinematic joint constraints once.
        """
        solver_fd = self._solver_fd
        return isinstance(solver_fd, (PADMMSolver, SCCSolver)) and solver_fd.detects_redundant_kinematics_once

    def _detect_redundant_kinematics(self):
        """
        Detects the redundant kinematic joint constraints, with the internal data at the model default state.
        """
        self._update_joints_data()
        self._update_jacobians(contacts=None)
        self._update_dynamics(contacts=None)
        num_dropped = self._solver_fd.detect_redundant_kinematics(self._problem_fd)
        logger.debug(
            f"Dropped {num_dropped.min()} to {num_dropped.max()} redundant kinematic joint constraints "
            "per world at the default state of the model."
        )

    def _reset_solver_data(self, world_mask: wp.array[wp.bool] | None = None):
        """
        Resets solver internal data and calls reset callbacks.

        This is a common operation that must be called after resetting bodies and joints,
        that ensures that all state and control data are synchronized with the internal
        solver state, and that intermediate quantities are updated accordingly.
        """
        # Reset the solver-internal time-keeping data
        reset_time(
            model=self._model,
            world_mask=world_mask,
            time=self._data.time.time,
            steps=self._data.time.steps,
        )

        # Reset the forward dynamics solver to clear internal state
        # NOTE: This will cause the solver to perform a cold-start
        # on the first call to `step()`
        self._solver_fd.reset(problem=self._problem_fd, world_mask=world_mask)

        # Reset the warm-starting caches if enabled
        if self._warmstart_mode == WarmStartMode.CONTAINERS:
            self._ws_limits.reset(world_mask=world_mask)
            self._ws_contacts.reset(world_mask=world_mask)

    ###
    # Internals - Step Operations
    ###

    def _update_joints_data(self, q_j_p: wp.array[wp.float32] | None = None, dynamics: bool = True):
        """
        Updates the joint states based on the current body states, and
        optionally the joint dynamics based on the current control inputs.
        """
        # Use the provided previous joint states if given,
        # otherwise use the internal cached joint states
        if q_j_p is not None:
            _q_j_p = q_j_p
        else:
            wp.copy(self._data.joints.q_j_p, self._data.joints.q_j)
            _q_j_p = self._data.joints.q_j_p

        # Update the joint states based on the updated body states
        # NOTE: We use the previous state `state_p` for post-processing
        # purposes, e.g. account for roll-over of revolute joints etc
        compute_joints_data(
            model=self._model,
            data=self._data,
            q_j_p=_q_j_p,
            correction=self._rotation_correction,
            dynamics=dynamics,
        )

    def _update_intermediates(self, state_in: StateKamino, dynamics: bool = True):
        """
        Updates the intermediate quantities required for the forward dynamics solve,
        optionally including the joint dynamics based on the current control inputs.
        """
        self._update_joints_data(q_j_p=state_in.q_j_p, dynamics=dynamics)
        update_body_inertias(model=self._model.bodies, data=self._data.bodies)

    def _update_limits(self):
        """
        Runs limit detection to generate active joint limits.
        """
        self._limits.detect(q_j=self._data.joints.q_j)

    def _update_constraint_info(self):
        """
        Updates the state info with the set of active constraints resulting from limit and collision detection.
        """
        update_constraints_info(model=self._model, data=self._data)

    def _update_jacobians(self, contacts: ContactsKamino | None = None):
        """
        Updates the forward kinematics by building the system Jacobians (of actuation and
        constraints) based on the current state of the system and set of active constraints.
        """
        jacobian_contacts = contacts
        if self._config.dynamics_solver == "lox" and not self._config.compute_solution_metrics:
            jacobian_contacts = None
        self._jacobians.build(
            model=self._model,
            data=self._data,
            limits=self._limits,
            contacts=jacobian_contacts,
            reset_to_zero=True,
        )

    def _update_joint_dynamics(self):
        """
        Updates the joint dynamics intermediates based on the current control inputs.
        """
        compute_joints_dynamics(model=self._model, data=self._data)

    def _update_actuation_wrenches(self):
        """
        Updates the actuation wrenches based on the current control inputs.
        """
        compute_joint_dof_body_wrenches(self._model, self._data, self._jacobians)

    def _update_parent_wrenches(self):
        """
        Computes the wrenches applied on each body by its incoming joints, from the
        control inputs and constraint reactions of the last dynamics solve.
        """
        # Use the same impulses as the body wrenches of the dynamics
        lambdas = self._solver_fd.data.solution.lambdas
        if self._problem_fd.joint_decoupling is not None:
            lambdas = self._body_lambdas
        compute_joint_parent_wrenches(
            model=self._model,
            data=self._data,
            jacobians=self._jacobians,
            lambdas_offsets=self._problem_fd.data.vio,
            lambdas_data=lambdas,
            body_parent_f=self._body_parent_f,
            limits=self._limits,
        )

    def _update_dynamics(self, contacts: ContactsKamino | None = None):
        """
        Constructs the forward dynamics problem quantities based on the current state of
        the system, the set of active constraints, and the updated system Jacobians.
        """
        self._problem_fd.build(
            model=self._model,
            data=self._data,
            limits=self._limits,
            contacts=contacts,
            jacobians=self._jacobians,
            reset_to_zero=True,
        )

    def _update_constraints(self, contacts: ContactsKamino | None = None):
        """
        Solves the forward dynamics sub-problem to compute constraint
        reactions and body wrenches effected through constraints.
        """
        if self._warmstart_mode > WarmStartMode.NONE:
            self._solver_fd.warmstart(
                problem=self._problem_fd,
                model=self._model,
                data=self._data,
                limits=self._limits,
                contacts=contacts,
            )
        # Otherwise, perform a cold-start of the dynamics solver
        else:
            self._solver_fd.coldstart()

        # Solve the dual problem to compute the constraint reactions
        self._solver_fd.solve(problem=self._problem_fd)

        # The solution is in the variables of the dual problem, which may decouple joint friction
        # and effort rows from the joint dynamics (see `DynamicJointDecoupling`). Compute body
        # wrenches from the decoupled impulses to avoid summing nearly cancelling impulses, and
        # report the impulses of the original rows.
        solution = self._solver_fd.data.solution
        body_lambdas = solution.lambdas
        joint_lambdas = solution.lambdas
        decoupling = self._problem_fd.joint_decoupling
        if decoupling is not None:
            decoupling.recouple_impulses(solution.lambdas, self._body_lambdas, self._joint_lambdas)
            body_lambdas = self._body_lambdas
            joint_lambdas = self._joint_lambdas

        # Compute the effective body wrenches applied by the set of
        # active constraints from the respective reaction multipliers
        compute_constraint_body_wrenches(
            model=self._model,
            data=self._data,
            limits=self._limits,
            contacts=contacts,
            jacobians=self._jacobians,
            lambdas_offsets=self._problem_fd.data.vio,
            lambdas_data=body_lambdas,
        )

        # Unpack the computed constraint multipliers to the respective joint-limit
        # and contact data for post-processing and optional solver warm-starting
        unpack_constraint_solutions(
            lambdas=joint_lambdas,
            v_plus=solution.v_plus,
            model=self._model,
            data=self._data,
            limits=self._limits,
            contacts=contacts,
        )

    def _update_wrenches(self):
        """
        Computes the total (i.e. net) body wrenches by summing up all individual contributions,
        from joint actuation, joint limits, contacts, and purely external effects.
        """
        update_body_wrenches(self._model.bodies, self._data.bodies)

    def _forward(self, contacts: ContactsKamino | None = None):
        """
        Solves the forward dynamics sub-problem and prepares the integrator inputs.
        """
        # Update the dynamics
        if self._problem_fd is not None:
            self._update_dynamics(contacts=contacts)

        # If warm-starting is enabled, initialize unilateral
        # constraints containers from the current solver data
        if self._warmstart_mode == WarmStartMode.CONTAINERS:
            self._ws_limits.warmstart(self._limits)
            self._ws_contacts.warmstart(self._model, self._data, contacts)

        # Solve the forward dynamics sub-problem to compute the total effective
        # body wrenches applied to each body of the system
        self._forward_dynamics(contacts)

        # If warmstarting is enabled, update the limits and contacts caches
        # with the constraint reactions generated by the dynamics solver
        # NOTE: This needs to happen after unpacking the multipliers
        if self._warmstart_mode == WarmStartMode.CONTAINERS:
            self._ws_limits.update(self._limits)
            self._ws_contacts.update(contacts)

    def _solve_dual_forward_dynamics(self, contacts: ContactsKamino | None = None):
        """
        Solves the dual forward dynamics sub-problem to compute constraint reactions
        and total effective body wrenches applied to each body of the system.
        """
        # Compute constraint reactions
        self._update_constraints(contacts=contacts)

        # Post-processing
        self._update_wrenches()

    def _solve_forward_dynamics(
        self,
        state_in: StateKamino,
        state_out: StateKamino,
        control: ControlKamino,
        limits: LimitsKamino | None = None,
        contacts: ContactsKamino | None = None,
        detector: ContactDetector | None = None,
    ):
        """
        Solves the forward dynamics sub-problem to compute constraint reactions
        and total effective body wrenches applied to each body of the system.

        Args:
            state_in: State of the system at the current time-step.
            state_out: State of the system at the next time-step.
            control: Input controls applied to the system.
            limits: Optional container for joint limits.
                If `None`, joint limit handling is skipped.
            contacts: Optional container of active contacts.
                If `None`, contact handling is skipped.
            detector: Optional contact detector.
                If `None`, collision detection is skipped.
        """
        # Update intermediate quantities of the bodies and joints
        # NOTE: We update the intermediate joint and body data here
        # to ensure that they consistent with the current state.
        # This is to handle cases when the forward dynamics may be
        # evaluated at intermediate points of the discrete time-step
        # (and potentially multiple times). The intermediate data is
        # then used to perform limit and contact detection, as well
        # as to evaluate kinematics and dynamics quantities such as
        # the system Jacobians and generalized mass matrix.
        # NOTE: The joint dynamics are deferred until after the
        # pre-step callback, which may modify the control inputs.
        defer_joint_dynamics = self._pre_step_cb is not None
        self._update_intermediates(state_in=state_in, dynamics=not defer_joint_dynamics)

        # If a contact detector is provided, use it to generate
        # update the set of active contacts at the current state
        if detector is not None:
            detector.collide(data=self._data, contacts=contacts)

        # If a limits container/detector is provided, run joint-limit
        # detection to generate active joint limits at the current state
        if limits is not None:
            limits.detect(q_j=self._data.joints.q_j)

        # Update the constraint state info
        self._update_constraint_info()

        # Update the differential forward kinematics to compute system Jacobians
        self._update_jacobians(contacts=contacts)

        # Run the pre-step callback if it has been set
        # NOTE: This must precede all reads of the control inputs
        self._run_prestep_callback(state_in, state_out, control, contacts)

        # Compute the joint dynamics, if deferred, and body actuation wrenches based on the current control inputs
        if defer_joint_dynamics:
            self._update_joint_dynamics()
        self._update_actuation_wrenches()

        # Solve the forward dynamics sub-problem to compute constraint reactions and body wrenches
        self._forward(contacts=contacts)

        # Compute the requested parent wrenches before the callbacks can modify the control inputs
        if self._body_parent_f is not None:
            self._update_parent_wrenches()

        # Run the mid-step callback if it has been set
        self._run_midstep_callback(state_in, state_out, control, contacts)

    def _compute_metrics(self, state_in: StateKamino, contacts: ContactsKamino | None = None):
        """
        Computes performance metrics measuring the physical fidelity of the dynamics solver solution.
        """
        if self._config.compute_solution_metrics:
            self.metrics.reset()
            if self._problem_fd is None:
                # Without constraints, only the primal metrics are defined
                self._metrics.evaluate_primal(
                    model=self._model,
                    data=self._data,
                    state_p=state_in,
                    jacobians=self._jacobians,
                    limits=self._limits,
                    contacts=contacts,
                )
            else:
                uses_lox = self._config.dynamics_solver == "lox"
                solution = self._solver_fd.data.solution
                if uses_lox:
                    # LOX reports a measured velocity instead of solving the dual problem
                    # Rebuild the dual solution first
                    self._solver_fd.build_dual_solution(
                        model=self._model,
                        data=self._data,
                        state_p=state_in,
                        problem=self._problem_fd,
                        jacobians=self._jacobians,
                        limits=self._limits,
                        contacts=contacts,
                    )
                    sigma = solution.sigma
                else:
                    sigma = self._solver_fd.data.state.sigma
                self._metrics.evaluate(
                    sigma=sigma,
                    lambdas=solution.lambdas,
                    v_plus=solution.v_plus,
                    model=self._model,
                    data=self._data,
                    state_p=state_in,
                    problem=self._problem_fd,
                    jacobians=self._jacobians,
                    limits=self._limits,
                    contacts=contacts,
                    use_solution_velocity=uses_lox,
                )

    def _advance_time(self):
        """
        Updates simulation time-keeping (i.e. physical time and discrete steps).
        """
        advance_time(self._model.time, self._data.time)
