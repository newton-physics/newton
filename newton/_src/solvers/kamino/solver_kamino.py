# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Defines the :class:`SolverKamino` class, providing a physics backend for
simulating constrained multi-body systems for arbitrary mechanical assemblies.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import warp as wp

from ...core.types import MAXVAL, override
from ...exceptions import NewtonWarning
from ...sim import (
    Contacts,
    Control,
    JointTargetMode,
    JointType,
    Model,
    ModelBuilder,
    ModelFlags,
    ShapeFrictionMode,
    State,
    StateFlags,
)
from ...sim.collide import (
    CollisionPipeline,
    _estimate_rigid_contact_max,
    _estimate_rigid_contact_upper_bound_per_world,
    _estimate_rigid_contacts_per_pair_world,
)
from ...sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT
from ...sim.shape_contact_pairs import _shape_contact_pair_broad_phase_topology, _shape_contact_pair_override
from ...utils.deprecation import external_stacklevel, warn_deprecation
from ..coupled.interface import CouplingInterface
from ..coupled.model_view import ModelView
from ..solver import SolverBase, warn_unsupported_friction_modes

if TYPE_CHECKING:
    from .config import (
        ConstrainedDynamicsConfig,
        ConstraintStabilizationConfig,
        ForwardKinematicsSolverConfig,
        LOXSolverConfig,
        MaterialManagerConfig,
        PADMMSolverConfig,
        SCCSolverConfig,
    )

logger = logging.getLogger(__name__)

###
# Module interface
###

__all__ = ["SolverKamino"]


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_max_contacts_per_world(setting: int | Sequence[int] | str) -> None:
    """Validate a :attr:`SolverKamino.Config.max_contacts_per_world` setting."""
    if isinstance(setting, str):
        if setting not in {"estimate", "upper_bound"}:
            raise ValueError(
                f"Invalid max_contacts_per_world: {setting!r}. Must be 'estimate', 'upper_bound', "
                "a non-negative integer or a sequence of non-negative integers."
            )
    elif isinstance(setting, bool):
        raise ValueError(f"max_contacts_per_world must be an integer, got {setting}.")
    elif _is_integer(setting):
        if setting < 0:
            raise ValueError(f"max_contacts_per_world must be non-negative, got {setting}.")
    elif not isinstance(setting, (Sequence, np.ndarray)):
        raise ValueError(f"max_contacts_per_world must be a sequence with one entry per world, got {type(setting)}.")
    elif not all(_is_integer(c) and c >= 0 for c in setting):
        raise ValueError("max_contacts_per_world must contain non-negative integers only.")


def _world_contact_capacity(
    model: Model,
    collision_pipeline: CollisionPipeline | None,
    setting: int | Sequence[int] | str,
    rigid_contact_max: int,
) -> list[int]:
    """Resolve :attr:`SolverKamino.Config.max_contacts_per_world` into one capacity per world."""
    world_count = model.world_count
    if isinstance(setting, str):
        model = _contact_pair_model(model, collision_pipeline)
        # Global pairs count toward every world, as in SolverMuJoCo's constraint sizing
        upper_bound = _estimate_rigid_contact_upper_bound_per_world(model, fold_globals=True)
        if setting == "estimate" and model.shape_contact_pair_count > 0:
            typical = _estimate_rigid_contacts_per_pair_world(model)
            capacity = np.minimum(typical[0] + typical[1:], upper_bound)
        else:
            capacity = upper_bound
    elif _is_integer(setting):
        capacity = [setting] * world_count
    else:
        capacity = list(setting)
        if len(capacity) != world_count:
            raise ValueError(
                f"max_contacts_per_world has {len(capacity)} entries, but the model has {world_count} worlds."
            )
    # Clamp with Python integers, which do not overflow
    return [min(int(c), rigid_contact_max) for c in capacity]


def _warn_contact_capacity_increase(model: Model, world_max_contacts: list[int], rigid_contact_max: int) -> None:
    """Warn if the estimates exceed the even split of a lowered ``rigid_contact_max`` used until Newton 1.9.

    Only a capacity below the pipeline's automatic one warns: global shapes such as a mesh terrain count
    toward every world, so the estimates may exceed the split of the automatic capacity.
    """
    # TODO: Remove in Newton 1.11.
    world_count = len(world_max_contacts)
    split_total = world_count * -(-rigid_contact_max // world_count)
    total = sum(world_max_contacts)
    if total <= split_total:
        return
    automatic = _estimate_rigid_contact_max(model)
    if rigid_contact_max >= automatic:
        return
    warnings.warn(
        f"SolverKamino reserves {total} contacts in {world_count} worlds, more than the collision pipeline's "
        f"rigid_contact_max ({rigid_contact_max}, lowered from {automatic}), which Newton 1.9 split evenly across "
        "worlds. Each world's capacity now follows SolverKamino.Config.max_contacts_per_world; set explicit "
        "capacities to choose it, e.g. rigid_contact_max // world_count for the former split.",
        NewtonWarning,
        stacklevel=3,
    )


def _contact_pair_model(model: Model, collision_pipeline: CollisionPipeline | None) -> Model | ModelView:
    """Return ``model``, or a view of it listing the shape pairs that the collision pipeline can emit.

    An explicit broad phase emits its own pair array, while NXN and SAP enumerate the model's topology even when
    ``model.shape_contact_pairs`` was assigned. Without an owned pipeline, an assigned empty pair list falls back
    to the topology, since the external pipeline is unknown.
    """
    supplied, pairs = _shape_contact_pair_override(model)
    if collision_pipeline is not None and collision_pipeline.broad_phase_mode == "explicit":
        pipeline_pairs = collision_pipeline.shape_pairs_filtered
        # Compare with the model's pair array without building it
        if pipeline_pairs is (pairs if supplied else model._shape_contact_pairs):
            return model
    elif supplied and (collision_pipeline is not None or pairs is None or len(pairs) == 0):
        topology_pairs = _shape_contact_pair_broad_phase_topology(model).build_pairs()
        pipeline_pairs = wp.array(topology_pairs, dtype=wp.vec2i, device=model.device)
    else:
        return model
    view = ModelView(model, "kamino_contact_pairs")
    view.shape_contact_pairs = pipeline_pairs
    return view


class _PipelineDetector:
    """Runs a solver-owned :class:`~newton.CollisionPipeline` on Kamino's intermediate body poses."""

    def __init__(self, solver: SolverKamino):
        self._solver = solver
        self._state = solver.model.state()
        self._body_q_in = wp.clone(self._state.body_q)
        self._horizon = 0.0

    def prepare(self, state_in: State, horizon: float):
        """Capture the input poses and speculative horizon for the next :meth:`collide` call."""
        if self._body_q_in is not None:
            wp.copy(self._body_q_in, state_in.body_q)
        self._horizon = horizon

    def collide(self, data, contacts):
        solver = self._solver
        kamino = solver._kamino

        # Convert the intermediate CoM-frame poses to Newton body-origin poses
        kamino.convert_body_com_to_origin(
            body_com=solver._model_kamino.bodies.i_r_com_i,
            body_q_com=data.bodies.q_i,
            body_q=self._state.body_q,
        )
        # NOTE: The twists include those carried to welded bodies, in Newton's ``body_qd`` convention.
        if self._state.body_qd is not None:
            wp.copy(self._state.body_qd, data.bodies.u_i)

        # Detect with Newton and convert to Kamino contacts
        solver._run_rigid_collision(self._state, self._horizon)
        solver._convert_newton_contacts(self._state, solver.contacts, solver._contacts_converted, self._horizon)

    def rebase_to_input(self):
        """Express the contacts detected at the intermediate poses in the input body frames."""
        if self._body_q_in is not None:
            self._solver._kamino.rebase_contacts_newton(
                self._solver.model, self._solver.contacts, self._state.body_q, self._body_q_in
            )


###
# Interfaces
###


class SolverKamino(SolverBase, CouplingInterface):
    """
    A physics solver for simulating constrained multi-body systems containing kinematic loops,
    under-/overactuation, joint-limits, hard frictional contacts and restitutive impacts.

    Forward dynamics are formulated as a Nonlinear Complementarity Problem (NCP)
    over bilateral kinematic joint constraints, bounded-multiplier constraints, and unilateral joint-limit
    and contact constraints. The default PADMM backend solves this problem with
    Proximal ADMM. An opt-in Split Constraint Coupling (SCC) backend uses projected iterations with a direct
    bilateral block solve.

    When requested, the solver populates :attr:`~newton.solvers.SolverBase.Observables.body_qdd` with the
    discrete step-average center-of-mass acceleration in the world frame
    [m/s², rad/s²]. The value is computed from the input and output body twists
    over each step, so impacts include their velocity impulse divided by the
    step duration.

    This solver is currently in Beta.

    .. experimental::
        SolverKamino's public API and internal implementation may change without
        prior notice, including simulation feature support, performance, and bug fixes.

    References:
        - Tsounis, Vassilios, Ruben Grandia, and Moritz Bächer.
          On Solving the Dynamics of Constrained Rigid Multi-Body Systems with Kinematic Loops.
          arXiv preprint arXiv:2504.19771 (2025).
          https://doi.org/10.48550/arXiv.2504.19771
        - Carpentier, Justin, Quentin Le Lidec, and Louis Montaut.
          From Compliant to Rigid Contact Simulation: a Unified and Efficient Approach.
          20th edition of the “Robotics: Science and Systems”(RSS) Conference. 2024.
          https://roboticsproceedings.org/rss20/p108.pdf
        - Tasora, A., Mangoni, D., Benatti, S., & Garziera, R. (2021).
          Solving variational inequalities and cone complementarity problems in
          nonsmooth dynamics using the alternating direction method of multipliers.
          International Journal for Numerical Methods in Engineering, 122(16), 4093-4113.
          https://onlinelibrary.wiley.com/doi/full/10.1002/nme.6693

    After constructing :class:`ModelKamino`, :class:`StateKamino`, :class:`ControlKamino` and :class:`ContactsKamino`
    objects, this physics solver may be used to advance the simulation state forward in time.

    Body flags
    ----------
    Kamino treats a rigid body as *immovable* when either its Newton inertia is
    zero (``body_inv_mass == 0`` and ``body_inv_inertia == 0``) or its
    ``body_flags`` include :attr:`~newton.BodyFlags.KINEMATIC`. This decision is
    baked once at construction, and flipping a body's immovability at runtime
    (whether by toggling its KINEMATIC flag, by making a massive body massless, or
    by giving a massless body finite inertia) will raise a :class:`RuntimeError`
    from :meth:`notify_model_changed`.

    Bodies flagged :attr:`~newton.BodyFlags.PROXY` are simulated like any other
    body by every backend, with their mass and inertia, and their flag may change
    at runtime.

    The LOX backend treats only KINEMATIC bodies as immovable. It also simulates
    massless bodies, and raises a :class:`RuntimeError` from
    :meth:`notify_model_changed` when a body becomes massless or a massless body
    gains mass.

    With the PADMM and SCC backends, Kamino's integrator does not advance an
    immovable body's pose from its velocity. To animate such a body along a
    trajectory, write the target pose into ``state_in.body_q`` (and optionally
    ``state_in.body_qd``) externally between steps. The LOX backend advances
    kinematic bodies, and massless bodies whose only joints are free joints to the
    world, with their velocity in ``state_in.body_qd``: write the velocity that
    reaches the target pose within the step. Bodies welded to a kinematic body move
    rigidly with it.

    PADMM and SCC expose ``BODY_PARENT_F`` on request: the sum of all incoming joints'
    actuation, constraint, friction, and limit wrenches on each body, in world coordinates
    about the body's center of mass. LOX does not support this observable yet. See
    :ref:`solver_observables` for the evaluation pose and the interpretation in closed loops.

    Example
    -------

        .. code-block:: python

            config = newton.solvers.SolverKamino.Config()
            solver = newton.solvers.SolverKamino(model, config=config)

            # simulation loop
            for i in range(100):
                solver.step(state_in, state_out, control, contacts, dt)
                state_in, state_out = state_out, state_in
    """

    supports_collision_pipeline = True

    SUPPORTED_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.BODY_QDD,
            SolverBase.ObservableKind.BODY_PARENT_F,
            SolverBase.ObservableKind.CONTACT_F,
            SolverBase.ObservableKind.SOLVER_RESIDUAL,
        }
    )

    @dataclass
    class Config:
        """
        A container to hold all configurations of the :class:`SolverKamino` solver.
        """

        sparse_jacobian: bool | None = None
        """
        Whether the solver should use a sparse Jacobian. ``None`` selects the
        backend default: sparse for SCC and LOX, and dense for PADMM. LOX
        requires sparse Jacobians.
        """

        sparse_dynamics: bool = False
        """
        Flag to indicate whether the solver should use sparse data representations for the dynamics.
        """

        use_fk_solver: bool = False
        """
        Flag to indicate whether the Kamino-provided FK solver should be enabled.\n

        The FK solver is used for computing consistent initial states given input
        joint positions, joint velocities and optional base body poses and twists.

        It is specifically designed to handle the presence of:
        - kinematic loops
        - passive joints
        - over/under-actuation
        """

        constraints: ConstraintStabilizationConfig | None = None
        """
        Configurations for the constraint stabilization parameters.\n
        See :class:`ConstraintStabilizationConfig` for more details.\n
        If `None`, default values will be used.
        """

        dynamics: ConstrainedDynamicsConfig | None = None
        """
        Configurations for the constrained dynamics problem.\n
        See :class:`ConstrainedDynamicsConfig` for more details.\n
        If `None`, default values will be used.
        """

        padmm: PADMMSolverConfig | None = None
        """
        Configurations for the PADMM dynamics solver.\n
        See :class:`PADMMSolverConfig` for more details.\n
        If `None`, default values will be used.
        """

        scc: SCCSolverConfig | None = None
        """
        Configurations for the SCC dynamics solver.\n
        See :class:`SCCSolverConfig` for more details.\n
        If `None`, default values will be used.
        """

        @property
        def dvi(self) -> SCCSolverConfig:
            """Deprecated alias for :attr:`scc`.

            .. deprecated:: 1.9
                Use ``config.scc`` instead. Removal is eligible in Newton 1.10.
            """
            warn_deprecation("config.dvi is deprecated in Newton 1.9; use config.scc instead.")
            return self.scc

        @dvi.setter
        def dvi(self, value: SCCSolverConfig) -> None:
            warn_deprecation("config.dvi is deprecated in Newton 1.9; use config.scc instead.")
            self.scc = value

        lox: LOXSolverConfig | None = None
        """
        Configurations for the LOX dynamics solver.\n
        See :class:`LOXSolverConfig` for more details.\n
        If `None`, default values will be used.

        .. experimental::

            The LOX backend, including all of its options, may change without
            following the normal deprecation policy.
        """

        fk: ForwardKinematicsSolverConfig | None = None
        """
        Configurations for the forward kinematics solver.\n
        See :class:`ForwardKinematicsSolverConfig` for more details.\n
        If `None`, default values will be used.
        """

        materials: MaterialManagerConfig | None = None
        """
        Configurations for contact material property mixing.
        See :class:`MaterialManagerConfig` for more details.
        If `None`, default values will be used.
        """

        max_contacts_per_world: int | Sequence[int] | Literal["estimate", "upper_bound"] = field(
            default="estimate", kw_only=True
        )
        """
        The maximum number of contacts in each world.

        - ``"estimate"``: each world's capacity is set based on an estimate, using the typical
          number of contacts of the shape pairs it contains. This suffices in most cases,
          but in extreme cases contacts may be dropped, with a warning; use then
          ``"upper_bound"`` or explicit capacities.
        - ``"upper_bound"``: each world's capacity is set based on a conservative estimate,
          mirroring :attr:`~newton.CollisionPipeline.rigid_contact_max`. It uses more memory
          and computation per world, since the constraint matrices grow with the capacity.
          Like the pipeline's capacity, it assumes that only a limited number of shapes
          overlap at once, so it may still drop contacts of densely packed shapes; set an
          explicit capacity, and a large enough pipeline capacity, for those.
        - An integer for every world, or a sequence with one entry per world.

        Both estimates count the shape pairs of :attr:`~newton.Model.shape_contact_pairs`, or
        those that a solver-owned pipeline emits. They miss the pairs of a pipeline that is not
        owned and lists its own pairs, and edits of the collision groups or flags after
        finalization; set explicit capacities in these cases.
        No capacity exceeds the rigid-contact capacity of the collision pipeline.
        See :meth:`SolverKamino.check_contact_capacity` to detect dropped contacts.\n
        Defaults to ``"estimate"``.
        """

        rotation_correction: Literal["twopi", "continuous", "none"] = "twopi"
        """
        The rotation correction mode to use for rotational DoFs.\n
        See :class:`JointCorrectionMode` for available options.
        Defaults to `twopi`.
        """

        integrator: Literal["euler", "moreau"] = "euler"
        """
        The time-integrator to use for state integration. The ``"moreau"`` option requires
        a solver-owned collision pipeline, otherwise :class:`SolverKamino` raises a ``ValueError``.\n

        See available options in the `integrators` module.\n
        Defaults to `"euler"`.
        """

        dynamics_solver: Literal["padmm", "scc", "lox", "dvi"] = "padmm"
        """
        The forward dynamics solver to use. Construct the config with this value
        so solver-dependent defaults are initialized consistently. Defaults to
        `"padmm"`.

        .. deprecated:: 1.9
            The ``"dvi"`` spelling is an alias for ``"scc"``. Use ``"scc"`` instead.
            Removal is eligible in Newton 1.10.

        .. experimental::

            The ``"lox"`` backend may change without following the normal deprecation policy.
        """

        angular_velocity_damping: float = 0.0
        """
        The angular velocity damping rate [1/s] applied during state integration. Each step scales
        the angular velocity of every dynamic body by ``max(1 - angular_velocity_damping * dt, 0)``,
        so a rate above ``1 / dt`` stops the spin within one step instead of reversing it.
        This can help stabilize simulations with large time steps or high angular velocities.
        Damping is applied after the constraint solve, and bodies with joints may pick up a small
        velocity error that constraint stabilization corrects in later steps.
        Must be finite and non-negative. Defaults to `0.0` (no damping).
        """

        collect_solver_info: bool = False
        """
        Enables additional collection of solver convergence and performance information.\n
        Per-world terminal status remains available through :attr:`SolverKamino.status`
        when this option is disabled. Enabling detailed collection adds runtime and memory
        overhead.\n
        Defaults to `False`.
        """

        compute_solution_metrics: bool = False
        """
        Enables/disables computation of solution metrics at each simulation step.\n
        Enabling this option as it will significantly increase the runtime of the solver.\n
        Defaults to `False`.
        """

        deterministic: wp.DeterministicMode | None = field(default=None, kw_only=True)
        """
        ``RUN_TO_RUN`` makes repeated runs on one device bitwise identical, given contacts in the same
        order each run. ``NOT_GUARANTEED`` disables it. ``None`` (default) inherits
        ``wp.config.deterministic``. Supported with PADMM (dense dynamics), SCC (dense or sparse
        dynamics), and LOX; see :ref:`kamino-determinism`.
        """

        @staticmethod
        def register_custom_attributes(builder: ModelBuilder) -> None:
            """
            Register custom attributes for the :class:`SolverKamino.Config` configurations.

            Note: Currently, not all configurations are registered as custom attributes,
            as only those supported by the Kamino USD scene API have been included. More
            will be added in the future as latter is being developed.

            Args:
                builder: The model builder instance with which to register the custom attributes.
            """
            # Import here to avoid module-level imports and circular dependencies
            from . import config  # noqa: PLC0415
            from ._src.core.joints import JointCorrectionMode  # noqa: PLC0415

            # Register KaminoSceneAPI custom attributes for each sub-configuration container
            config.ForwardKinematicsSolverConfig.register_custom_attributes(builder)
            config.ConstraintStabilizationConfig.register_custom_attributes(builder)
            config.ConstrainedDynamicsConfig.register_custom_attributes(builder)
            config.PADMMSolverConfig.register_custom_attributes(builder)
            config.SCCSolverConfig.register_custom_attributes(builder)
            config.LOXSolverConfig.register_custom_attributes(builder)
            config.MaterialManagerConfig.register_custom_attributes(builder)
            config._register_dynamics_solver_settings(builder)

            # Register KaminoSceneAPI custom attributes for each individual solver-level configurations
            config._register_scene_setting(
                builder,
                "joint_correction",
                str,
                "newton:kamino:jointCorrection",
                parser=JointCorrectionMode.parse_usd_attribute,
            )

        @staticmethod
        def from_model(model: Model, **kwargs: Any) -> SolverKamino.Config:
            """
            Creates a configuration container from the runtime defaults, the scene settings
            authored on the model, and the given keyword values, in increasing precedence.

            Scene settings are those of ``NewtonKaminoSceneAPI`` and ``NewtonKaminoSccSceneAPI``
            imported from a USD ``PhysicsScene`` after
            :meth:`~newton.solvers.SolverKamino.register_custom_attributes`. Only authored
            values count; an unauthored schema fallback leaves the runtime default in place,
            except that applying ``NewtonKaminoSccSceneAPI`` selects SCC and its ``"lltb"``
            bilateral factorization.

            Each sub-configuration keyword (``constraints``, ``dynamics``, ``padmm``, ``scc``,
            ``lox``, ``fk``, ``materials``) accepts either a config instance, which is copied
            and ignores the scene settings of that group, or a mapping of field
            values, which override the scene settings of that group one by one.

            When SCC is selected by the scene rather than by the ``dynamics_solver`` keyword,
            preconditioning is disabled unless a ``dynamics`` mapping sets it, since SCC
            requires ``dynamics.preconditioning=False``.

            Args:
                model: The Newton model from which to parse configurations.
                **kwargs: Configuration values that take precedence over scene settings.

            Raises:
                TypeError: If a sub-configuration keyword is neither a config instance nor a mapping.
            """
            # Import here to avoid module-level imports and circular dependencies
            from . import config  # noqa: PLC0415

            subconfigs: dict[str, type] = {
                "constraints": config.ConstraintStabilizationConfig,
                "dynamics": config.ConstrainedDynamicsConfig,
                "padmm": config.PADMMSolverConfig,
                "scc": config.SCCSolverConfig,
                "lox": config.LOXSolverConfig,
                "fk": config.ForwardKinematicsSolverConfig,
                "materials": config.MaterialManagerConfig,
            }

            # Split the sub-configurations into replacements of a whole group and partial field overrides.
            # Copy them with their nested values, so that editing the result does not change the caller's objects.
            values = dict(kwargs)
            replacements: dict[str, Any] = {}
            overrides: dict[str, Mapping[str, Any]] = {}
            for name, config_cls in subconfigs.items():
                value = values.pop(name, None)
                if value is None:
                    overrides[name] = {}
                elif isinstance(value, Mapping):
                    overrides[name] = config._copy_settings(value)
                elif isinstance(value, config_cls):
                    replacements[name] = config._copy_settings(value)
                    overrides[name] = config._config_fields(value)
                else:
                    raise TypeError(
                        f"`{name}` must be a {config_cls.__name__} or a mapping of its fields, "
                        f"got {type(value).__name__}."
                    )

            # Select the solver before constructing Config so its solver-specific defaults apply.
            solver_requested = values.get("dynamics_solver") is not None
            scene_selects_scc = False
            if not solver_requested:
                scene_solver = config._scene_dynamics_solver(model, use_schema_fallback=True)
                if scene_solver is not None:
                    values["dynamics_solver"] = scene_solver
                    scene_selects_scc = scene_solver == "scc"
            scene_rotation_correction = config._model_scene_setting(model, "joint_correction")
            if "rotation_correction" not in values and scene_rotation_correction is not None:
                values["rotation_correction"] = scene_rotation_correction

            # A config instance cannot tell an explicit preconditioning from its default,
            # so keep it compatible with an SCC selection that comes from the scene.
            if scene_selects_scc and "dynamics" in replacements:
                replacements["dynamics"].preconditioning = False

            cfg = SolverKamino.Config(**values, **replacements)
            use_scc = cfg.dynamics_solver == "scc"

            scene = {
                "constraints": config.ConstraintStabilizationConfig._scene_values(model),
                "dynamics": config.ConstrainedDynamicsConfig._scene_values(model),
                "padmm": config.PADMMSolverConfig._scene_values(model),
                "scc": config.SCCSolverConfig._scene_values(model, overrides["scc"], use_scene_settings=use_scc),
                "lox": config.LOXSolverConfig._scene_values(model),
            }
            if use_scc:
                # SCC cannot use the authored preconditioning.
                preconditioning = scene.pop("dynamics").get("preconditioning", False)
                if preconditioning and overrides["dynamics"].get("preconditioning", True):
                    warnings.warn(
                        "Ignoring the authored newton:kamino:constraints:usePreconditioning = true, "
                        "since the SCC solver requires preconditioning to be disabled.",
                        NewtonWarning,
                        stacklevel=external_stacklevel(),
                    )

            # All solvers share the authored iteration budget. An invalid one counts only for the selected solver,
            # so that overriding it there is enough.
            inactive = {"padmm", "scc", "lox"} - {cfg.dynamics_solver}
            for name in inactive:
                budget = "max_alternating_iterations" if name == "scc" else "max_iterations"
                if scene[name].get(budget) == 0:
                    del scene[name][budget]

            # Report the overridden settings, except those of the dynamics solvers that are not used.
            # TODO: Remove in Newton 1.11.
            authored = {name: group for name, group in scene.items() if name not in inactive}
            if solver_requested:
                authored["dynamics_solver"] = config._model_scene_setting(model, "dynamics_solver")
            authored["rotation_correction"] = scene_rotation_correction
            config._warn_overridden_scene_settings(
                {name: value for name, value in authored.items() if value is not None},
                {
                    **overrides,
                    "dynamics_solver": cfg.dynamics_solver,
                    "rotation_correction": cfg.rotation_correction,
                },
            )

            # Layer the scene settings over the solver-specific defaults and the overrides over both.
            for name, config_cls in subconfigs.items():
                if name in replacements:
                    continue
                current = getattr(cfg, name)
                defaults = config._config_fields(current) if current is not None else {}
                if name == "scc" and use_scc:
                    defaults.update(config.SCCSolverConfig._scene_fallbacks(model))
                setattr(cfg, name, config._layer_settings(config_cls, defaults, scene.get(name, {}), overrides[name]))

            cfg.validate()
            return cfg

        @override
        def validate(self) -> None:
            """
            Validates the current values held by the :class:`SolverKamino.Config` instance.
            """
            # Import here to avoid module-level imports and circular dependencies
            from ._src.core.joints import JointCorrectionMode  # noqa: PLC0415

            # Ensure that the sparsity settings are compatible with each other
            if self.dynamics_solver == "lox":
                if self.sparse_jacobian is None:
                    self.sparse_jacobian = True
                elif not self.sparse_jacobian:
                    raise ValueError("The LOX solver requires `sparse_jacobian=True`.")

            if self.sparse_dynamics and not self.sparse_jacobian:
                raise ValueError(
                    "Sparsity setting mismatch: `sparse_dynamics` solver "
                    "option requires that `sparse_jacobian` is set to `True`."
                )

            # Ensure that all mandatory configurations are not None.
            if self.constraints is None:
                raise ValueError("Constraint stabilization config cannot be None.")
            elif self.dynamics is None:
                raise ValueError("Constrained dynamics config cannot be None.")
            elif self.padmm is None:
                raise ValueError("PADMM solver config cannot be None.")
            elif self.scc is None:
                raise ValueError("SCC solver config cannot be None.")
            elif self.lox is None:
                raise ValueError("LOX solver config cannot be None.")

            # Validate specialized sub-configurations
            # using their own built-in validations
            if self.fk is not None:
                self.fk.validate()
            self.constraints.validate()
            if self.dynamics_solver == "lox" and self.constraints._has_recovery_settings():
                raise ValueError(
                    "Shared constraint recovery/compliance settings require PADMM or SCC. "
                    "LOX retains its existing constraint and contact_compliance settings."
                )
            self.dynamics.validate()
            self.padmm.validate()
            self.scc.validate()
            self.lox.validate()
            if self.dynamics_solver in {"padmm", "scc"} and self.lox.contact_compliance:
                raise ValueError(
                    "lox.contact_compliance requires the LOX backend. "
                    "Use constraints.contact_compliance for PADMM or SCC; "
                    "that option also falls back to shape material stiffness and damping."
                )
            self.materials.validate()

            supported_dynamics_solvers = {"padmm", "scc", "lox"}
            if self.dynamics_solver not in supported_dynamics_solvers:
                raise ValueError(
                    f"Invalid dynamics solver: {self.dynamics_solver}. Must be one of {supported_dynamics_solvers}."
                )
            if self.dynamics_solver == "scc" and self.dynamics.preconditioning:
                raise ValueError(
                    "The SCC solver currently requires `dynamics.preconditioning=False` so convergence checks and "
                    "contact cone updates stay in physical constraint units."
                )
            if self.dynamics_solver == "scc" and self.dynamics.linear_solver_type == "CRF":
                raise ValueError('SCC requires assembled Jacobian products and cannot use the "CRF" linear solver.')
            if self.dynamics_solver == "padmm" and self.sparse_dynamics and self.dynamics.linear_solver_type == "LDL":
                raise ValueError("Sparse PADMM does not support LDL; use dense PADMM or an iterative linear solver.")
            if (
                self.dynamics_solver == "padmm"
                and not self.sparse_dynamics
                and self.padmm.penalty_update_method != "fixed"
            ):
                raise ValueError("Adaptive PADMM penalty updates require `sparse_dynamics=True`.")

            # Ensure the contact capacities are valid
            _validate_max_contacts_per_world(self.max_contacts_per_world)

            # Conversion to JointCorrectionMode will raise an error if the input string is invalid.
            JointCorrectionMode.from_string(self.rotation_correction)

            # Ensure the integrator choice is valid
            supported_integrators = {"euler", "moreau"}
            if self.integrator not in supported_integrators:
                raise ValueError(f"Invalid integrator: {self.integrator}. Must be one of {supported_integrators}.")

            # Ensure the angular velocity damping rate is finite and non-negative
            if not (np.isfinite(self.angular_velocity_damping) and self.angular_velocity_damping >= 0.0):
                raise ValueError(
                    f"Invalid angular velocity damping rate: {self.angular_velocity_damping}. "
                    "Must be finite and non-negative."
                )

            # Only an explicit request fails here; the solver resolves an inherited one.
            if (
                self.deterministic is not None
                and self._requested_deterministic_mode() != wp.DeterministicMode.NOT_GUARANTEED
            ):
                unsupported = self._deterministic_unsupported()
                if unsupported is not None:
                    raise ValueError(unsupported)

        def _requested_deterministic_mode(self) -> wp.DeterministicMode:
            """Return the configured mode, or the global default when unset, limited to the modes Kamino offers."""
            inherited = self.deterministic is None
            deterministic = wp.config.deterministic if inherited else self.deterministic
            if not isinstance(deterministic, wp.DeterministicMode):
                raise TypeError(f"deterministic must be a warp.DeterministicMode or None, got {deterministic!r}")
            if deterministic == wp.DeterministicMode.GPU_TO_GPU:
                if not inherited:
                    raise ValueError("SolverKamino supports RUN_TO_RUN or NOT_GUARANTEED, not GPU_TO_GPU")
                warnings.warn(
                    "wp.config.deterministic is GPU_TO_GPU; SolverKamino runs RUN_TO_RUN instead.",
                    NewtonWarning,
                    stacklevel=3,
                )
                deterministic = wp.DeterministicMode.RUN_TO_RUN
            return deterministic

        def _deterministic_unsupported(self) -> str | None:
            """Return why these settings cannot run ``RUN_TO_RUN``, or ``None`` if they can."""
            unsupported = None
            if self.dynamics_solver == "padmm":
                if self.sparse_dynamics or self.dynamics.linear_solver_type == "CRF":
                    unsupported = "PADMM with sparse dynamics"
                    if self.dynamics.linear_solver_type == "CRF":
                        unsupported += ', which the "CRF" linear solver enables'
                elif (
                    self.dynamics.linear_solver_type == "LLTBRCM"
                    and self.dynamics.linear_solver_kwargs.get("rcm_max_bfs_iters") is not None
                ):
                    unsupported = "the `rcm_max_bfs_iters` linear solver option"
            elif (
                self.dynamics_solver == "scc"
                and self.scc.bilateral_solver_type == "LLTBRCM"
                and self.scc.bilateral_solver_kwargs.get("rcm_max_bfs_iters") is not None
            ):
                unsupported = "the `rcm_max_bfs_iters` bilateral solver option"
            if unsupported is None:
                return None
            return f"SolverKamino does not support deterministic=RUN_TO_RUN with {unsupported}"

        @override
        def __post_init__(self):
            """
            Post-initialization to default-initialize empty configurations and validate those specified by the user.
            """
            # Import here to avoid module-level imports and circular dependencies
            from . import config  # noqa: PLC0415

            if self.dynamics_solver == "dvi":
                warn_deprecation(
                    'dynamics_solver="dvi" is deprecated in Newton 1.9; use dynamics_solver="scc" instead.'
                )
                self.dynamics_solver = "scc"

            if self.sparse_jacobian is None:
                self.sparse_jacobian = self.dynamics_solver in {"scc", "lox"}

            # Default-initialize any sub-configurations that were not explicitly provided by the user
            if self.fk is None and self.use_fk_solver:
                self.fk = config.ForwardKinematicsSolverConfig()
            if self.constraints is None:
                self.constraints = config.ConstraintStabilizationConfig()
            if self.dynamics is None:
                if self.dynamics_solver == "scc" and self.sparse_dynamics:
                    self.dynamics = config.ConstrainedDynamicsConfig(
                        preconditioning=False,
                        linear_solver_type="CR",
                        linear_solver_kwargs={"maxiter": 9},
                    )
                elif self.dynamics_solver == "scc":
                    self.dynamics = config.ConstrainedDynamicsConfig(
                        preconditioning=False,
                        linear_solver_type="LLTBRCM",
                    )
                else:
                    self.dynamics = config.ConstrainedDynamicsConfig()
            if self.padmm is None:
                self.padmm = config.PADMMSolverConfig()
            if self.scc is None:
                # Storage backends share one convergence schedule; sparse
                # optimizations must not silently weaken SCC semantics.
                self.scc = config.SCCSolverConfig()
            if self.lox is None:
                self.lox = config.LOXSolverConfig()
            if self.materials is None:
                self.materials = config.MaterialManagerConfig()

            # Validate the config values after all default-initialization is done
            # to ensure that any inter-dependent parameters are properly checked.
            self.validate()

    _kamino = None
    """
    Class variable storing the imported Kamino module.\n
    The module is imported and cached on the first instantiation of
    the solver to avoid import overhead if the solver is not used.
    """

    @dataclass
    class ResetConfig:
        """
        Configuration for a call to the reset() operation, specifying the behaviour (common or separate)
        for body poses, body velocities as well as floating base pose and velocity.

        Example
        -------

            .. code-block:: python

                # Reset all worlds to the initial state
                reset_config = newton.solvers.SolverKamino.ResetConfig.to_default()
                solver.reset(state=state, config=reset_config)

                # Preserve the current body state, while resetting time, forces/torques and solver internals
                reset_config = newton.solvers.SolverKamino.ResetConfig.preserve()
                solver.reset(state=state, config=reset_config)

                # Set a custom pose from joint state with FK
                wp.copy(state.joint_q, custom_joint_coords)
                wp.copy(state.joint_qd, custom_joint_velocities)
                reset_config = newton.solvers.SolverKamino.ResetConfig.from_joints()
                solver.reset(state=state, config=reset_config)

                # Advanced reset with custom configuration
                # E.g. here, set custom actuator coords and base pose, and reset velocities to default (=zero)
                reset_config = newton.solvers.SolverKamino.ResetConfig(
                    body_poses=newton.solvers.SolverKamino.ResetConfig.FromActuatorQ(new_actuator_coords),
                    body_velocities=newton.solvers.SolverKamino.ResetConfig.ToDefault(),
                    base_pose=newton.solvers.SolverKamino.ResetConfig.FromBaseQ(new_base_pose),
                    base_velocity=newton.solvers.SolverKamino.ResetConfig.ToDefault(),
                )
                solver.reset(state=state, config=reset_config)
        """

        @dataclass(frozen=True)
        class ToDefault:
            """Reset option, to reset to default values (e.g., initial pose and zero velocity)."""

        @dataclass(frozen=True)
        class Preserve:
            """Reset option, to preserve current body/base values, assuming without check that they are consistent."""

        @dataclass(frozen=True)
        class FromJointQ:
            """
            Reset option, to set body poses from actuator coordinates and/or base joint coordinates.
            Extracts relevant data from joint coordinates, and applies position-level Forward Kinematics
            and/or a global transformation at the base.
            For body poses, the supplied coordinates are the reference for selecting equivalent angle sets
            and quaternion signs.
            General D6 angles follow the solver's rotation correction mode.
            """

            joint_q: wp.array[wp.float32] | None = None
            """Optional joint coordinates array. If not provided, coordinates in the state container are used."""

        @dataclass(frozen=True)
        class FromJointU:
            """
            Reset option, to set body velocities from actuator velocities and/or base joint velocity.
            Extracts relevant data from joint velocities, and applies velocity-level Forward Kinematics
            and/or a global composition with the base velocity.
            """

            joint_u: wp.array[wp.float32] | None = None
            """Optional joint velocities array. If not provided, velocities in the state container are used."""

        @dataclass(frozen=True)
        class FromActuatorQ:
            """
            Reset option, to set body poses from actuator coordinates, using position-level Forward Kinematics.
            The supplied coordinates are the reference for angle sets and quaternion signs of actuated joints.
            Passive joints use the model's initial coordinates as the reference. General D6 angles follow
            the solver's rotation correction mode.
            """

            actuator_q: wp.array[wp.float32]
            """Actuator coordinates array."""

        @dataclass(frozen=True)
        class FromActuatorU:
            """
            Reset option, to set body velocities from actuator velocities, using velocity-level Forward Kinematics.
            """

            actuator_u: wp.array[wp.float32]
            """Actuator velocities array."""

        @dataclass(frozen=True)
        class FromBaseQ:
            """
            Reset option, to set a new pose for the base body, and transform all bodies accordingly.
            If a base joint is set, the prescribed pose is interpreted in the frame of the base joint;
            else it is directly interpreted as the new pose of the base body.
            """

            base_q: wp.array[wp.transformf]
            """Per-world base body pose array."""

        @dataclass(frozen=True)
        class FromBaseU:
            """
            Reset option, to set a new velocity for the base body, and compose with body velocities accordingly.
            If a base joint is set, the prescribed velocity is interpreted as the joint velocity of the base
            joint, i.e. the center-of-mass twist of the base body in the base joint frame, like
            :attr:`newton.State.joint_qd`; else it is directly interpreted as the new velocity of the base body.
            """

            base_u: wp.array[wp.spatial_vectorf]
            """Per-world base body velocity array."""

        body_poses: ToDefault | Preserve | FromJointQ | FromActuatorQ = ToDefault()
        """
        Reset option for body poses:

        - ToDefault: reset poses to their initial values.
        - Preserve: preserve poses in the state container, assuming they are consistent.
        - FromJointQ: extract actuator coordinates from joint coordinates, and compute consistent
          body poses with a position-level forward kinematics solve.
        - FromActuatorQ: compute consistent body poses for the prescribed actuator coordinates with
          a position-level forward kinematics solve.
        """

        body_velocities: ToDefault | Preserve | FromJointU | FromActuatorU = ToDefault()
        """
        Reset option for body velocities:

        - ToDefault: reset velocities to zero.
        - Preserve: if body poses are preserved, preserve velocities in the state container, assuming
          they are consistent. Otherwise, behaves like FromJointU, transferring current joint velocities
          in the state container, to the extent possible, to the new body poses.
        - FromJointU: extract actuator velocities from joint velocities, and compute consistent body
          velocities with a velocity-level forward kinematics solve.
        - FromActuatorU: compute consistent body velocities for the prescribed actuator velocities with
          a velocity-level forward kinematics solve.
        """

        base_pose: ToDefault | Preserve | FromJointQ | FromBaseQ = ToDefault()
        """
        Reset option for the floating base pose:

        - ToDefault: reset the base pose to its initial value.
        - Preserve: preserve the current base pose, as read from current joint coordinates (if a base joint
          was set) or body poses (otherwise).
        - FromJointQ: read the base pose from joint coordinates, assuming a base joint was set. Behaves
          like ToDefault otherwise (as a fallback).
        - FromBaseQ: use the provided base pose.

        Body poses and velocities are transformed (if needed) to match the prescribed base pose, while
        preserving relative poses and velocities.
        All options are ignored for worlds for which no base body is set.
        """

        base_velocity: ToDefault | Preserve | FromJointU | FromBaseU = ToDefault()
        """
        Reset option for the floating base velocity:

        - ToDefault: reset the base velocity to zero.
        - Preserve: preserve the current base velocity, as read from current joint velocities (if a base joint
          was set) or body velocities (otherwise), up to transformation due to the new base pose if applicable.
        - FromJointU: read the base velocity from joint velocities, assuming a base joint was set. Behaves
          like ToDefault otherwise (as a fallback).
        - FromBaseU: use the provided base velocity.

        Body velocities are updated to match the prescribed base velocity, while preserving relative velocities.
        All options are ignored for worlds for which no base body is set.
        """

        @classmethod
        def to_default(cls) -> SolverKamino.ResetConfig:
            """Instantiates a reset config for resetting all state components to default values."""
            return cls(
                body_poses=SolverKamino.ResetConfig.ToDefault(),
                body_velocities=SolverKamino.ResetConfig.ToDefault(),
                base_pose=SolverKamino.ResetConfig.ToDefault(),
                base_velocity=SolverKamino.ResetConfig.ToDefault(),
            )

        @classmethod
        def preserve(cls) -> SolverKamino.ResetConfig:
            """Instantiates a reset config for preserving all state components."""
            return cls(
                body_poses=SolverKamino.ResetConfig.Preserve(),
                body_velocities=SolverKamino.ResetConfig.Preserve(),
                base_pose=SolverKamino.ResetConfig.Preserve(),
                base_velocity=SolverKamino.ResetConfig.Preserve(),
            )

        @classmethod
        def from_joints(cls) -> SolverKamino.ResetConfig:
            """
            Instantiates a reset config for running FK at the position and velocity level,
            to set new poses and velocities from current per-joint values in the state container.
            """
            return cls(
                body_poses=SolverKamino.ResetConfig.FromJointQ(),
                body_velocities=SolverKamino.ResetConfig.FromJointU(),
                base_pose=SolverKamino.ResetConfig.FromJointQ(),
                base_velocity=SolverKamino.ResetConfig.FromJointU(),
            )

    @staticmethod
    def _resolve_spatial_friction(model: Model, config: Config) -> tuple[Config, bool]:
        """Enable LOX spatial friction for shapes whose friction mode needs it.

        Returns:
            The configuration to use and whether the deprecated
            ``contact_spatial_friction`` option requested spatial friction.
        """
        if config.dynamics_solver != "lox":
            warn_unsupported_friction_modes(model, "SolverKamino")
            return config, False
        if config.lox.contact_spatial_friction:
            warn_deprecation(
                "SolverKamino.Config.lox.contact_spatial_friction is deprecated in Newton 1.9; set "
                "ModelBuilder.ShapeConfig.friction_mode to a ShapeFrictionMode with torsional or rolling "
                "friction on the shapes that need spatial friction instead."
            )
            return config, True
        modes = model.shape_material_friction_mode
        if (
            model.shape_count
            and modes is not None
            and np.any(modes.numpy() & (FRICTION_TORSIONAL_BIT | FRICTION_ROLLING_BIT))
        ):
            config = replace(config, lox=replace(config.lox, contact_spatial_friction=True))
        return config, False

    def __init__(
        self,
        model: Model,
        config: Config | None = None,
        *,
        collision_pipeline: CollisionPipeline | None = None,
    ):
        """
        Constructs a Kamino solver for the given model and optional configurations.

        Args:
            model:
                The Newton model for which to create the Kamino solver instance.
            config:
                Explicit user-provided configurations for the Kamino solver.\n
                If `None`, configurations will be parsed from the Newton model's
                custom attributes using :meth:`SolverKamino.Config.from_model`,
                e.g. to be loaded from USD assets. If that also fails, then
                default configurations will be used.
            collision_pipeline:
                Optional Newton collision pipeline owned and run by the solver inside
                :meth:`step`: at the start of the step with the ``"euler"`` integrator,
                and at the mid-point with ``"moreau"``.

        Raises:
            ValueError: If the ``"moreau"`` integrator is selected without ``collision_pipeline``.
        """
        # Initialize the base solver
        super().__init__(model=model, collision_pipeline=collision_pipeline)
        self._validate_body_gravity_scale(applies_scale=False)
        self._contact_observable_state: State | None = None

        # Import all Kamino dependencies and cache them
        # as class variables if not already done
        self._import_kamino()

        # Cache configurations; either from the user-provided config or from the model's custom attributes
        # NOTE: `Config.from_model` will default-initialize if no relevant custom attributes were
        # found on the model, so `self._config` will always be fully initialized after this step.
        if config is None:
            config = self.Config.from_model(model)
        else:
            # Validate the user-provided config. Protects against modifying the config after initialization.
            config.validate()
        config, legacy_spatial_friction = self._resolve_spatial_friction(model, config)
        self._config = config
        self._deterministic = self._supported_deterministic_mode(
            config, config._requested_deterministic_mode(), config.deterministic is None
        )
        self._configure_determinism()
        if config.integrator == "moreau" and collision_pipeline is None:
            raise ValueError(
                "The 'moreau' integrator detects contacts at the mid-point of every step and requires a "
                "solver-owned collision pipeline: pass collision_pipeline=newton.CollisionPipeline(model) "
                "and step with contacts=None, or use integrator='euler'."
            )

        # Validate solver-specific model compatibility after resolving the selected backend.
        self._validate_model_compatibility(model, self._config)
        joint_types = model.joint_type.numpy() if model.joint_count > 0 else np.empty(0, int)
        self._rod_joints = np.flatnonzero(joint_types == JointType.ROD)
        self._has_d6_joints = bool(np.any(joint_types == JointType.D6))

        # Create a Kamino model from the Newton model
        # LOX simulates massless bodies, so only kinematic bodies are immovable for it
        self._model_kamino = self._kamino.ModelKamino.from_newton(
            model,
            kinematic_only_immovable=config.dynamics_solver == "lox",
        )

        geom_friction_mode = self._model_kamino.geoms.friction_mode
        if legacy_spatial_friction and geom_friction_mode is not None:
            # The deprecated option enables spatial friction on every contact with friction.
            modes = geom_friction_mode.numpy()
            modes[modes > int(ShapeFrictionMode.NONE)] = int(ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING)
            geom_friction_mode.assign(modes)
            if not np.any(modes == int(ShapeFrictionMode.NONE)):
                self._model_kamino.geoms.friction_mode = None

        # Store for which joints the limits are finite. This is used to validate that finiteness of limits is not changed at runtime.
        q_min = self._model_kamino.joints.q_j_min.numpy()
        q_max = self._model_kamino.joints.q_j_max.numpy()
        built_limit_finite_np = (q_min > self._kamino.JOINT_QMIN) | (q_max < self._kamino.JOINT_QMAX)
        self._built_limit_finite = wp.array(
            built_limit_finite_np.astype(np.int32),
            dtype=wp.int32,
            device=model.device,
        )

        # Scratch array for notify validation
        self._notify_violations = wp.empty(
            len(self._kamino.StructuralUpdateViolation),
            dtype=wp.int32,
            device=model.device,
        )

        # Allocate Kamino contacts with the contact capacity of each world
        if collision_pipeline is not None:
            # Match the owned pipeline, which need not publish its capacity to the model
            rigid_contact_max = collision_pipeline.rigid_contact_max
        elif model.rigid_contact_max is not None:
            rigid_contact_max = model.rigid_contact_max
        else:
            rigid_contact_max = _estimate_rigid_contact_max(model)
        world_max_contacts = _world_contact_capacity(
            model, collision_pipeline, config.max_contacts_per_world, rigid_contact_max
        )
        if config.max_contacts_per_world == "estimate":
            _warn_contact_capacity_increase(model, world_max_contacts, rigid_contact_max)
        self._contacts_converted = self._kamino.ContactsKamino(
            capacity=world_max_contacts,
            device=self.model.device,
            remappable=True,
        )
        # NOTE: Without any capacity, the converted contacts only count the dropped ones.
        self._contacts_kamino = self._contacts_converted if sum(world_max_contacts) > 0 else None

        # Run the owned pipeline at the mid-point when integrating with Moreau-Jean
        midpoint_detection = collision_pipeline is not None and config.integrator == "moreau" and model.body_count > 0
        self._pipeline_detector = None
        if midpoint_detection and rigid_contact_max > 0:
            self._pipeline_detector = _PipelineDetector(self)

        # Initialize the internal Kamino solver
        self._solver_kamino = self._kamino.SolverKaminoImpl(
            model=self._model_kamino,
            contacts=self._contacts_kamino,
            config=self._config,
            midpoint_detection=midpoint_detection,
            deterministic=self._deterministic == wp.DeterministicMode.RUN_TO_RUN,
        )

        if self._deterministic == wp.DeterministicMode.RUN_TO_RUN:
            from ._src.geometry.contacts import prepare_deterministic_contact_slots  # noqa: PLC0415

            # Allocations in a captured first step would exist only once its graph runs.
            prepare_deterministic_contact_slots(model, self._contacts_converted, rigid_contact_max)

        # Initialize the internal Kamino control wrapper
        self._control_kamino = self._kamino.ControlKamino()

    @property
    def deterministic(self) -> wp.DeterministicMode:
        """The effective determinism mode, fixed at construction."""
        return self._deterministic

    @staticmethod
    def _supported_deterministic_mode(
        config: Config, mode: wp.DeterministicMode, inherited: bool
    ) -> wp.DeterministicMode:
        """Return ``mode`` if ``config`` supports it. An explicit request raises; an inherited one falls back."""
        if mode == wp.DeterministicMode.NOT_GUARANTEED:
            return mode
        unsupported = config._deterministic_unsupported()
        if unsupported is None:
            return mode
        if not inherited:
            raise ValueError(unsupported)
        warnings.warn(
            f"{unsupported}; the solver runs NOT_GUARANTEED.", NewtonWarning, stacklevel=external_stacklevel()
        )
        return wp.DeterministicMode.NOT_GUARANTEED

    @property
    def supported_observables(self) -> frozenset[str]:
        """Return the observables available for this configuration.

        ``BODY_PARENT_F`` is available with PADMM and SCC.
        ``SOLVER_RESIDUAL`` requires adaptive iterations; LOX with
        ``fixed_iterations=True`` skips its convergence check and does not support it.
        """
        kinds = super().supported_observables
        if self._config.dynamics_solver == "lox":
            kinds = kinds - {SolverBase.ObservableKind.BODY_PARENT_F}
        if self._config.dynamics_solver == "lox" and self._config.lox.fixed_iterations:
            return kinds - {SolverBase.ObservableKind.SOLVER_RESIDUAL}
        return kinds

    @property
    def status(self) -> wp.array[Any]:
        """Per-world terminal solver status on the simulation device.

        The active backend defines the array's Warp struct type. PADMM, SCC, and
        LOX provide ``converged``, ``iterations``, ``r_p``, and ``r_d`` fields,
        and SCC and LOX also provide ``r_c``. Backend-specific fields may also be
        present.

        Residuals are absolute maxima, not relative or dimensionless values.
        For PADMM, ``x`` and ``y`` are the current preconditioned impulse
        iterates, ``x_prev`` and ``y_prev`` are their previous values, ``P`` is
        the diagonal dual preconditioner, and ``eta`` and ``rho`` are the
        proximal and penalty parameters. PADMM reports
        ``r_p = ||P (x - y)||_inf`` [N·s or N·m·s],
        ``r_d = ||P^-1 D (x - x_prev)||_inf`` [m/s or rad/s], the change of
        constraint velocity with the preconditioned Delassus matrix ``D``.
        With a nonzero ``contact_primal_relative_tolerance``, the ``r_p`` entries
        of contact rows are scaled down by the contact's dual variable, as
        described in :attr:`PADMMSolverConfig.contact_primal_relative_tolerance`,
        so that PADMM converges when ``r_p <= primal_tolerance`` and
        ``r_d <= dual_tolerance``.
        With ``dual_residual_mode="standard"`` or an iterative linear solver,
        ``r_d`` is instead the ADMM residual ``||P^-1 (eta (x - x_prev) + rho_i (y - y_prev))||_inf``, with
        the penalty ``rho_i`` of each row. The ``P`` factors convert the first
        two residuals back from solver scaling to physical constraint units.

        SCC uses physical impulse ``lambda`` and augmented constraint velocity
        ``v`` without normalization. Its ``r_p`` [N·s or N·m·s] is the maximum
        infinity-norm distance of unilateral impulses from their limit or
        Coulomb cone; ``r_d`` [m/s or rad/s] is the maximum of the analogous
        velocity distance from the dual cone and the bilateral velocity
        violation; and ``r_c = max |lambda_k dot v_k|`` [J] is the maximum
        inequality complementarity violation.

        For SCC APGD, ``iterations`` counts accepted inner steps;
        ``apgd_corrections`` counts completed nonlinear corrections, and
        ``apgd_backtracks`` counts rejected trials across unilateral phases.
        ``apgd_residual`` is the last phase's fresh nonlinear natural-map
        residual. Check it against ``config.scc.apgd.tolerance`` when that
        threshold is required: ``converged`` uses the independent full-system
        checks with ``config.scc.tolerance``. Budget exhaustion alone does not
        determine ``converged``. An exhausted or non-finite line search sets
        ``apgd_line_search_failed``, sets ``apgd_residual`` to ``3e38``, and
        prevents convergence. APGD-specific fields are zero for PGS.

        LOX reports its native convergence flag and splitting iteration count.
        With body twists ``v`` of the smooth solve and ``p`` of the unilateral
        projection, and the splitting body weight ``W``, LOX reports
        ``r_p = ||W (v - p)||_inf`` [N·s or N·m·s] and the last change
        ``r_d = ||v - v_prev||_inf`` [m/s or rad/s] of the smooth solution.
        Its ``r_c`` [J] is the squared maximum Delassus-scaled natural-map
        residual of the joint-friction, limit, and contact rows under their
        contact law, which measures feasibility and complementarity together.
        These residuals do not require solution metrics; they are NaN before
        solving and for failed worlds. LOX also provides a ``failed`` field; a
        world that is neither converged nor failed reached the iteration limit
        and uses its last projected iterate. A failed LOX world stays failed until
        :meth:`reset` resets it, for example with a ``world_mask``. Until then, LOX
        skips its solve, and its bodies keep their input velocity, without gravity,
        joint or contact forces.

        The returned array aliases the solver's device-resident storage; reading
        it does not synchronize or copy data to the host. Terminal status is
        available regardless of :attr:`Config.collect_solver_info`.
        """
        return self._solver_kamino.solver_status

    @property
    def world_contact_capacity(self) -> list[int]:
        """The contact capacity of each world, resolved from :attr:`Config.max_contacts_per_world`."""
        return list(self._contacts_converted.world_max_contacts_host)

    @property
    def contacts_dropped(self) -> wp.array[wp.int32]:
        """Per-world number of contacts dropped because their world's contact capacity was full.

        Counts accumulate over steps until :meth:`reset` resets the world. The array aliases
        the solver's device-resident storage, so kernels can read it without host
        synchronization, also under CUDA graph capture. Shape ``(world_count,)``.
        """
        return self._contacts_converted.world_contacts_dropped

    def check_contact_capacity(self) -> None:
        """Raise if any world dropped contacts since its last :meth:`reset`.

        Kamino sizes the contact constraints of each world for
        :attr:`world_contact_capacity` contacts and drops the contacts beyond it, see
        :attr:`Config.max_contacts_per_world`. Contacts that the collision pipeline drops
        because its own buffer is full are not counted. Reads :attr:`contacts_dropped` on
        the host, so call it outside CUDA graph capture, for example at the end of a rollout.

        Raises:
            RuntimeError: If called during graph capture, or if any world dropped contacts.
        """
        if self.model.device.is_capturing:
            raise RuntimeError("check_contact_capacity() must run outside CUDA graph capture")
        dropped = self.contacts_dropped.numpy()
        worlds = np.flatnonzero(dropped)
        if worlds.size == 0:
            return
        capacity = np.asarray(self.world_contact_capacity)
        shown = ", ".join(f"world {w}: {dropped[w]} dropped, capacity {capacity[w]}" for w in worlds[:5])
        more = f", and {worlds.size - 5} more worlds" if worlds.size > 5 else ""
        raise RuntimeError(
            f"SolverKamino dropped {int(dropped.sum())} contacts in {worlds.size} of {self.model.world_count} worlds "
            f"since their last reset ({shown}{more}). Increase SolverKamino.Config.max_contacts_per_world, "
            f'for example to "upper_bound" or to explicit capacities.'
        )

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
        *,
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
        More specifically, joint coordinates and velocities are re-derived from the
        resulting body state for consistency, and joint constraint forces are reset to
        zero. If flags exclude :attr:`~newton.StateFlags.JOINT_Q` or
        :attr:`~newton.StateFlags.JOINT_QD`, the corresponding joint coordinates or
        velocities are restored after the reset instead.

        Args:
            state: The simulation state to reset (modified in place).
            world_mask: Optional array of per-world masks indicating which
                worlds should be reset. Shape ``(world_count + 1,)``, with the
                final entry representing global world ``-1``. The global entry
                is a no-op because Kamino does not support global dynamic
                objects.
            flags: Optional :class:`~newton.StateFlags` or ``int`` bitmask controlling
                which state attributes need to be reset.  If ``None``, all
                state attributes are reset.
                Note: currently, this is implementing simply by caching attributes that
                should not be reset, and restoring them after the Kamino-internal reset.
                For complex/partial resets, it is recommended to use config instead.
            config: Optional reset configuration, controlling the reset behavior
                for body poses/velocities as well as floating base pose/velocity.
                If not provided, all components are reset to default (initial) values.
            success_mask: Optional mask, filled with a success boolean per world if provided
                (True if reset successfully, False if not reset due to world_mask, or if reset
                was unsuccessful, e.g. due to an unconverged FK solve).
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        self._apply_module_options()
        world_mask = self._normalize_reset_world_mask(world_mask)
        local_world_mask = None if world_mask is None else world_mask[: self.model.world_count]

        # Process None arguments
        state_flags = int(StateFlags.ALL if flags is None else flags)
        config = SolverKamino.ResetConfig.to_default() if config is None else config

        # Convert/alias the input state as a StateKamino object
        state_kamino = self._kamino.StateKamino.from_newton(
            self._model_kamino.size, self.model, state, convert_to_com_frame=False
        )

        # Convert base pose from origin to CoM if needed
        if isinstance(config.base_pose, SolverKamino.ResetConfig.FromBaseQ):
            base_q_com = wp.zeros_like(config.base_pose.base_q)
            self._kamino.convert_base_origin_to_com(
                base_joint_index=self._model_kamino.info.base_joint_index,
                base_body_index=self._model_kamino.info.base_body_index,
                body_com=self._model_kamino.bodies.i_r_com_i,
                base_q=config.base_pose.base_q,
                base_q_com=base_q_com,
            )
            config = replace(config, base_pose=SolverKamino.ResetConfig.FromBaseQ(base_q_com))

        # Cache fields excluded from the reset op, to restore them afterwards
        restore_after_reset: list[tuple[wp.array, wp.array]] = []

        def _preserve_if_unset(array: wp.array[Any] | None, flag: int) -> None:
            if array is not None and not (state_flags & flag):
                restore_after_reset.append((array, wp.clone(array, device=array.device)))

        _preserve_if_unset(state_kamino.q_j, StateFlags.JOINT_Q)
        _preserve_if_unset(state_kamino.q_j_p, StateFlags.JOINT_Q)
        _preserve_if_unset(state_kamino.dq_j, StateFlags.JOINT_QD)
        _preserve_if_unset(state_kamino.q_i, StateFlags.BODY_Q)
        _preserve_if_unset(state_kamino.u_i, StateFlags.BODY_QD)

        # Reset callbacks see CoM-frame poses for all worlds.
        has_callbacks = self._solver_kamino._pre_reset_cb is not None or self._solver_kamino._post_reset_cb is not None
        pose_world_mask = None if has_callbacks else local_world_mask
        self._kamino.convert_body_origin_to_com(
            body_com=self._model_kamino.bodies.i_r_com_i,
            body_q_com=state_kamino.q_i,
            body_q=state_kamino.q_i,
            world_mask=pose_world_mask,
            body_wid=self._model_kamino.bodies.wid,
        )
        try:
            self._solver_kamino.reset(
                state=state_kamino,
                world_mask=local_world_mask,
                config=config,
                success_mask=success_mask,
            )
            self._contacts_converted.clear_contacts_dropped(local_world_mask)
        finally:
            self._kamino.convert_body_com_to_origin(
                body_com=self._model_kamino.bodies.i_r_com_i,
                body_q_com=state_kamino.q_i,
                body_q=state_kamino.q_i,
                world_mask=pose_world_mask,
                body_wid=self._model_kamino.bodies.wid,
            )
            for array, snapshot in restore_after_reset:
                wp.copy(array, snapshot)

    def observables(
        self, kinds: Iterable[str], *, contacts: Contacts | None = None, requires_grad: bool | None = None
    ) -> SolverBase.Observables:
        """Allocate solver observables and the input poses needed for contact export.

        Supply ``contacts`` when requesting contact-indexed fields; their
        capacities size the contact arrays.

        See :meth:`SolverBase.observables` for the shared allocation contract and
        errors, and :ref:`solver_observables` for usage.
        """
        with self._create_observables(kinds, contacts=contacts, requires_grad=requires_grad) as observables:
            if observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
                if self._contact_observable_state is None:
                    # Preserve input poses for in-place steps; publish scratch only after allocation succeeds.
                    state = State()
                    state.body_q = wp.empty(self.model.body_count, dtype=wp.transform, device=self.device)
                    self._contact_observable_state = state
            return observables

    def _configure_determinism(self) -> None:
        """Set Warp's deterministic mode on the kernel modules whose atomics depend on thread order."""
        from ._src.dynamics import delassus, dual, wrenches  # noqa: PLC0415
        from ._src.kinematics import jacobians, limits  # noqa: PLC0415

        mode = self._deterministic
        options = {"deterministic": mode, "deterministic_max_records": 0}
        for module in (jacobians, wrenches, dual, delassus):
            self._set_module_options(options, module=module)
        # The limit kernel claims one slot per DoF of a joint, in a loop; Warp reserves one per call site.
        self._set_module_options({**options, "deterministic_max_records": 6}, module=limits)
        if self._config.dynamics_solver == "lox":
            from ._src.solvers.lox import (  # noqa: PLC0415
                anderson,
                coloring,
                metrics,
                nesterov,
                problem_kernels,
                projection_kernels,
                system_kernels,
            )

            for module in (anderson, coloring, metrics, nesterov, problem_kernels, projection_kernels):
                self._set_module_options(options, module=module)
            # A binary joint adds six diagonal and six cross-body entries to the same matrix per lane.
            self._set_module_options({**options, "deterministic_max_records": 12}, module=system_kernels)

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ):
        """
        Simulate the model for a given time step using the given control input.

        When the solver owns a collision pipeline, ``contacts`` must be ``None`` and the pipeline
        detects into :attr:`contacts` during the step. Under ``"moreau"``, it detects at the mid-point
        of every step, so the rigid collision frequency must remain ``CollisionFrequencyType.PRE_INIT``;
        under ``"euler"``, ``NONE`` lets the user detect into :attr:`contacts` instead. Otherwise,
        non-``None`` contacts (for example, populated by :meth:`~newton.CollisionPipeline.collide`)
        are converted to Kamino's internal format and used directly.

        Args:
            state_in: The input state.
            state_out: The output state.
            control: The control input.
                Defaults to `None` which means the control values from the
                :class:`Model` are used.
            contacts: The contacts detected by a Newton collision pipeline, or ``None`` when the
                solver owns one. Contact-indexed ``observables`` must be allocated against these
                contacts, or against :attr:`contacts` with an owned pipeline.
            dt: The time step (typically in seconds).
            observables: Optional solver observable arrays allocated by :meth:`observables`.
                Contact points use ``state_in`` body frames; wrenches are world-frame
                values about the input centers of mass. Consumers reconstructing
                world-space contact points must retain these input poses.
        """
        self._apply_module_options()
        contacts = self._resolve_step_contacts(contacts)
        self.validate_observables(observables, contacts)
        self._require_unreduced_contacts(contacts)
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
            wp.copy(self._contact_observable_state.body_q, state_in.body_q)
        # Interface the input state containers to Kamino's equivalents
        # NOTE: These should produce zero-copy views/references
        # to the arrays of the source Newton containers.
        state_in_kamino = self._kamino.StateKamino.from_newton(self._model_kamino.size, self.model, state_in)
        state_out_kamino = self._kamino.StateKamino.from_newton(self._model_kamino.size, self.model, state_out)

        # Handle the control input, defaulting to the model's
        # internal control arrays if None is provided.
        if control is None:
            control = self.model.control(clone_variables=False)
        self._control_kamino.from_newton(control)

        # Resolve whether the owned collision pipeline runs during this step
        rigid_mode = SolverBase.CollisionFrequencyType.NONE
        if self.collision_pipeline is not None:
            rigid_mode = self._resolved_collision_frequency_type(SolverBase.CollisionSlot.RIGID)
            if rigid_mode not in (SolverBase.CollisionFrequencyType.NONE, SolverBase.CollisionFrequencyType.PRE_INIT):
                raise NotImplementedError(f"SolverKamino does not support collision_frequency_type {rigid_mode.name}.")
            if self._pipeline_detector is not None and rigid_mode == SolverBase.CollisionFrequencyType.NONE:
                raise NotImplementedError(
                    "SolverKamino with the 'moreau' integrator detects contacts at the mid-point of every step and "
                    "does not support collision_frequency_type NONE; use PRE_INIT."
                )
        midpoint_detector = None
        if self._pipeline_detector is not None:
            midpoint_detector = self._pipeline_detector
            # NOTE: A full-step horizon from the midpoint also covers the first half of the next step.
            midpoint_detector.prepare(state_in, dt)
        elif contacts is not None:
            if rigid_mode == SolverBase.CollisionFrequencyType.PRE_INIT:
                self._run_rigid_collision(state_in, dt)
            if self.model.body_count > 0:
                self._convert_newton_contacts(state_in, contacts, self._contacts_converted, dt)
        elif self._contacts_kamino is not None:
            # Clear the internal contacts container to avoid using stale contacts from previous steps.
            self._contacts_kamino.clear()

        # Convert Newton body-frame poses to Kamino CoM-frame poses
        self._kamino.convert_body_origin_to_com(
            body_com=self._model_kamino.bodies.i_r_com_i,
            body_q=state_in_kamino.q_i,
            body_q_com=state_in_kamino.q_i,
        )

        body_qdd = (
            observables.body_qdd
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_QDD)
            else None
        )
        if body_qdd is not None:
            # The output acceleration buffer is preallocated and can safely hold
            # the input twist until integration completes, including in-place steps.
            wp.copy(body_qdd, state_in.body_qd)
        body_parent_f = (
            observables.body_parent_f
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F)
            else None
        )

        # Step the physics solver, restoring the input body-frame poses if it raises
        try:
            self._solver_kamino.step(
                state_in=state_in_kamino,
                state_out=state_out_kamino,
                control=self._control_kamino,
                contacts=self._contacts_kamino,
                detector=midpoint_detector,
                dt=dt,
                body_parent_f=body_parent_f,
            )
        except BaseException:
            self._kamino.convert_body_com_to_origin(
                body_com=self._model_kamino.bodies.i_r_com_i,
                body_q_com=state_in_kamino.q_i,
                body_q=state_in_kamino.q_i,
            )
            raise
        if midpoint_detector is not None:
            midpoint_detector.rebase_to_input()

        if observables is not None and observables.is_requested(SolverBase.ObservableKind.SOLVER_RESIDUAL):
            self._solver_kamino.solver_fd.write_world_residual(observables.solver_residual)

        if body_qdd is not None:
            self._kamino.compute_body_acceleration(
                body_qd_in=body_qdd,
                body_qd_out=state_out.body_qd,
                body_qdd=body_qdd,
                dt=dt,
            )

        # Convert back from Kamino CoM-frame to Newton body-frame poses
        if state_in_kamino.q_i.ptr != state_out_kamino.q_i.ptr:
            self._kamino.convert_body_com_to_origin(
                body_com=self._model_kamino.bodies.i_r_com_i,
                body_q_com=state_in_kamino.q_i,
                body_q=state_in_kamino.q_i,
            )
        self._kamino.convert_body_com_to_origin(
            body_com=self._model_kamino.bodies.i_r_com_i,
            body_q_com=state_out_kamino.q_i,
            body_q=state_out_kamino.q_i,
        )

        if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
            observable_contacts = observables.contacts
            if observable_contacts is None:
                raise ValueError("Contact storage is missing from solver observables.")
            self._populate_contact_observables(
                observable_contacts, self._contact_observable_state, observables.contact_f
            )

    def _convert_newton_contacts(self, state: State, contacts_in: Contacts, contacts_out, dt: float) -> None:
        """Convert Newton contacts detected at ``state`` into Kamino contacts that can close within ``dt``."""
        self._kamino.convert_contacts_newton_to_kamino(
            model=self.model,
            state=state,
            contacts_in=contacts_in,
            contacts_out=contacts_out,
            convert_forces=False,
            friction_mix_mode=self._config.materials.friction_mix_mode,
            restitution_mix_mode=self._config.materials.restitution_mix_mode,
            kinematic_only_immovable=self._config.dynamics_solver == "lox",
            contact_dead_zone=self._config.constraints.delta,
            geom_friction_mode=self._model_kamino.geoms.friction_mode,
            cull_unreachable_contacts=self._solver_kamino.cull_unreachable_contacts,
            dt=dt,
            deterministic=self._deterministic == wp.DeterministicMode.RUN_TO_RUN,
        )

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Propagate Newton model property changes to Kamino's internal ModelKamino.

        Args:
            flags: Bitmask of :class:`~newton.ModelFlags` or custom ``int`` bits indicating which properties changed.
        """
        # A notification can factor the system and reseed LOX before the next step.
        self._apply_module_options()
        self._validate_rod_joint_properties(flags)
        self._notify_body_gravity_scale(flags)
        self._validate_joint_friction_load(flags)
        self._validate_structural_invariants(flags)
        self._solver_kamino.validate_model_changed(flags)

        if flags & (
            ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES | ModelFlags.ACTUATOR_PROPERTIES
        ):
            self._update_actuation_types()

        if flags & ModelFlags.MODEL_PROPERTIES:
            # All model properties are aliased.
            pass

        if flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES):
            # q_i_0 is derived from both model.body_q and model.body_com.
            self._update_body_initial_pose()
            # Kamino-owned masked inv-mass/inertia must track Newton's values.
            # BODY_PROPERTIES is included because Newton's body_flags aren't
            # allowed to flip KINEMATIC (rejected in the structural check
            # above), but other body properties may change alongside inertia
            # and callers commonly bundle these flags together.
            self._refresh_masked_inertia()

        if flags & (
            ModelFlags.BODY_INERTIAL_PROPERTIES | ModelFlags.JOINT_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES
        ):
            # Joint frames are derived from body_com, anchor transforms, and DoF axes.
            self._update_joint_transforms()

        if flags & (ModelFlags.BODY_INERTIAL_PROPERTIES | ModelFlags.SHAPE_PROPERTIES):
            # Geom offsets are derived from body_com and shape_transform.
            self._update_geom_offsets()

        if flags & (ModelFlags.CONSTRAINT_PROPERTIES | ModelFlags.TENDON_PROPERTIES):
            # Kamino does not support equality/mimic constraints or tendons, so we ignore these flags.
            # When using a coupled solver environment, these flags are meant for one of the other solvers.
            # No warning is emitted for compatibility with such an environment.
            pass

        self._solver_kamino.notify_model_changed(flags)

        handled = (
            ModelFlags.MODEL_PROPERTIES
            | ModelFlags.BODY_PROPERTIES
            | ModelFlags.BODY_INERTIAL_PROPERTIES
            | ModelFlags.SHAPE_PROPERTIES
            | ModelFlags.JOINT_PROPERTIES
            | ModelFlags.JOINT_DOF_PROPERTIES
            | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
            | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
            | ModelFlags.ACTUATOR_PROPERTIES
            | ModelFlags.CONSTRAINT_PROPERTIES
            | ModelFlags.TENDON_PROPERTIES
            # Newton contacts read shape geometry directly, so nothing caches what this flag changes.
            | ModelFlags.SHAPE_TYPE_AND_SOURCE
            # Kamino simulates no particles, so there is no particle data to refresh.
            | ModelFlags.PARTICLE_PROPERTIES
        )
        unsupported = int(flags) & ~int(handled)
        if unsupported:
            logger.warning(
                "SolverKamino.notify_model_changed: flags 0x%x not yet supported",
                unsupported,
            )

    @override
    def _non_graphable_model_flags(self) -> int:
        # Structural validation reads its violation flags on the host, and the LOX solver reallocates
        # its joint penalty seeds.
        flags = (
            ModelFlags.BODY_PROPERTIES
            | ModelFlags.BODY_INERTIAL_PROPERTIES
            | ModelFlags.JOINT_DOF_PROPERTIES
            | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
            | ModelFlags.ACTUATOR_PROPERTIES
        )
        if self._has_d6_joints:
            flags |= ModelFlags.JOINT_PROPERTIES
        if self._solver_kamino._detects_redundant_kinematics_once():
            # Detecting the redundant kinematic joint constraints again allocates and reads results on the host.
            flags |= self._solver_kamino.REDETECTION_FLAGS
        return int(flags)

    @override
    def update_contacts(self, contacts: Contacts, state: State | None = None) -> None:
        """Leave ``contacts`` unchanged.

        Kamino solves Newton contacts, which already hold their geometry: the ``contacts``
        passed to :meth:`step`, or :attr:`contacts` when the solver owns a collision pipeline.
        Request :attr:`~newton.solvers.SolverBase.ObservableKind.CONTACT_F` and pass the
        resulting container to :meth:`step` to obtain contact forces.
        """

    def _populate_contact_observables(
        self,
        contacts: Contacts,
        state: State | None,
        contact_f: wp.array[wp.spatial_vector] | None,
    ) -> None:
        """Convert Kamino contact metadata and forces to Newton contacts and observables.

        Args:
            contacts: The Newton Contacts object to populate.
            state: Simulation state providing ``body_q`` for converting
                world-space contact positions to body-local frame.
            contact_f: Optional contact-force output array to populate.
        """
        # Ensure the containers are not None and of the correct shape
        if contacts is None:
            raise ValueError("contacts cannot be None when populating Kamino contact observables")
        elif not isinstance(contacts, Contacts):
            raise TypeError(f"contacts must be of type Contacts, got {type(contacts)}")
        if state is None:
            raise ValueError("state cannot be None when populating Kamino contact observables")
        elif not isinstance(state, State):
            raise TypeError(f"state must be of type State, got {type(state)}")

        # Report zero forces if no world can solve contacts
        if self._contacts_kamino is None:
            if contact_f is not None and contacts.rigid_contact_max > 0:
                contact_f[: contacts.rigid_contact_max].zero_()
            return

        # If all checks pass, proceed to convert contacts from Kamino to Newton format
        self._kamino.convert_contacts_kamino_to_newton(
            model=self.model,
            state=state,
            contacts_in=self._contacts_kamino,
            contacts_out=contacts,
            contact_f=contact_f,
        )

    @override
    @staticmethod
    def register_custom_attributes(
        builder: ModelBuilder,
        *,
        fk_actuation_flags: dict[int, int] | None = None,
    ) -> None:
        """
        Register custom attributes for SolverKamino.

        The following :class:`~newton.State` attributes are registered and allocated by
        :meth:`~newton.Model.state`. They hold the solver's constraint forces [N or N·m],
        which it uses to warm-start the next step:

        - ``joint_lambdas``: kinematic joint constraint forces, one entry per joint constraint.
        - ``joint_lambdas_dyn``: forces of the implicit joint dynamics (armature,
          damping, and implicit PD drives), one entry per joint DoF.
        - ``joint_lambdas_f``: joint Coulomb friction forces, one entry per joint DoF.
        - ``joint_lambdas_tau``: effort-limited actuator forces, one entry per joint DoF.

        Two per-DoF :class:`~newton.Model` attributes configure
        :ref:`load-dependent Coulomb friction <kamino-load-dependent-friction>` on revolute
        joints, which the PADMM and SCC backends support:

        - ``joint_friction_load`` [m], default ``0``: friction torque per unit radial force on
          the joint. It must be finite and nonnegative.
        - ``joint_friction_radial_force_limit`` [N], default ``inf``: largest radial force that
          ``joint_friction_load`` multiplies. It must be positive.

        A step's friction bound is
        ``max(joint_friction, 0) + joint_friction_load * min(F_r, joint_friction_radial_force_limit)``,
        where ``F_r`` is the joint's reaction force normal to its axis in the previous step.
        After editing either attribute on a model that a solver already uses, call
        :meth:`notify_model_changed` with :attr:`~newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES`.
        The call raises :class:`RuntimeError` if an edit enables or disables friction on a DoF,
        i.e. changes whether either ``joint_friction`` or ``joint_friction_load`` is positive;
        create a new solver to apply such an edit.

        .. experimental::

            ``joint_friction_load``, ``joint_friction_radial_force_limit`` and their load law may
            change without the normal deprecation period.

        Args:
            builder: The model builder to register the custom attributes to.
            fk_actuation_flags: Optional dictionary of {joint_index: fk_actuation_flag} integer flags,
                overwriting what joints should be considered actuated (flag = 1) or passive (flag = 0)
                by the Forward Kinematics solver during reset() operations.
                Joints not listed or with a flag of -1 use the joint actuation type from the model
                (treating all actuator types equally, as only passive vs actuated matters in FK).
        """
        from ._src.core.state import JOINT_MULTIPLIER_ATTRIBUTES  # noqa: PLC0415

        # Register State attributes
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="body_f_total",
                assignment=Model.AttributeAssignment.STATE,
                frequency=Model.AttributeFrequency.BODY,
                dtype=wp.spatial_vectorf,
                default=wp.spatial_vectorf(0.0),
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="joint_q_prev",
                assignment=Model.AttributeAssignment.STATE,
                frequency=Model.AttributeFrequency.JOINT_COORD,
                dtype=wp.float32,
                default=0.0,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="joint_lambdas",
                assignment=Model.AttributeAssignment.STATE,
                frequency=Model.AttributeFrequency.JOINT_CONSTRAINT,
                dtype=wp.float32,
                default=0.0,
            )
        )
        # Joint dynamic, friction, and effort-limit multipliers, one entry per joint DoF.
        # Values for DoFs for which the specific effect is not active are supposed to be zeroed.
        for name in JOINT_MULTIPLIER_ATTRIBUTES:
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    assignment=Model.AttributeAssignment.STATE,
                    frequency=Model.AttributeFrequency.JOINT_DOF,
                    dtype=wp.float32,
                    default=0.0,
                )
            )
        # Load-dependent joint friction
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="joint_friction_load",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                assignment=Model.AttributeAssignment.MODEL,
                frequency=Model.AttributeFrequency.JOINT_DOF,
                dtype=wp.float32,
                default=0.0,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="joint_friction_radial_force_limit",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                assignment=Model.AttributeAssignment.MODEL,
                frequency=Model.AttributeFrequency.JOINT_DOF,
                dtype=wp.float32,
                default=float("inf"),
            )
        )
        # Register FK custom actuation types
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="fk_actuation_flag",
                notify_flags=ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
                assignment=Model.AttributeAssignment.MODEL,
                frequency=Model.AttributeFrequency.JOINT,
                dtype=wp.int32,
                default=-1,
                values=fk_actuation_flags,
            )
        )

        # Register KaminoSceneAPI attributes so the USD importer will store them on the model
        SolverKamino.Config.register_custom_attributes(builder)

    ###
    # Internals
    ###

    @classmethod
    def _import_kamino(cls):
        """Import the Kamino dependencies and cache them as class variables."""
        if cls._kamino is None:
            try:
                with warnings.catch_warnings():
                    # Set a filter to make all ImportWarnings "always" appear
                    # This is useful to debug import errors on Windows, for example
                    warnings.simplefilter("always", category=ImportWarning)

                    from . import _src as kamino  # noqa: PLC0415

                    cls._kamino = kamino

            except ImportError as e:
                raise ImportError("Kamino backend not found.") from e

    @staticmethod
    def _validate_model_compatibility(model: Model, config: SolverKamino.Config):
        """
        Validates that the model does not contain components unsupported by SolverKamino:
        - particles
        - springs
        - triangles, edges, tetrahedra
        - muscles
        - distance joints, and rod joints with the FK solver, or with
          armature, joint damping, joint friction, finite limits, or target modes
        - nonzero load-dependent joint friction with the LOX backend
        - bodies with singular inertial properties that are attached to movable bodies for non-LOX backends

        Args:
            model: The Newton model to validate.

        Raises:
            ValueError: If the model contains unsupported components.
        """

        unsupported_features = []
        use_lox = config.dynamics_solver == "lox"
        if model.particle_count > 0:
            unsupported_features.append(f"particles (found {model.particle_count})")
        if model.spring_count > 0:
            unsupported_features.append(f"springs (found {model.spring_count})")
        if model.tri_count > 0:
            unsupported_features.append(f"triangle elements (found {model.tri_count})")
        if model.edge_count > 0:
            unsupported_features.append(f"edge elements (found {model.edge_count})")
        if model.tet_count > 0:
            unsupported_features.append(f"tetrahedral elements (found {model.tet_count})")
        if model.muscle_count > 0:
            unsupported_features.append(f"muscles (found {model.muscle_count})")

        # Check for unsupported joint types
        if model.joint_count > 0:
            joint_type_np = model.joint_type.numpy()
            rod_joints = np.flatnonzero(joint_type_np == JointType.ROD)
            supports_rods = not config.use_fk_solver
            unsupported_joint_types = {
                name: count
                for name, count in (
                    ("DISTANCE", int(np.count_nonzero(joint_type_np == JointType.DISTANCE))),
                    ("ROD", 0 if supports_rods else rod_joints.size),
                )
                if count > 0
            }
            if supports_rods and rod_joints.size > 0:
                unsupported_features.extend(SolverKamino._find_unsupported_rod_joint_properties(model, rod_joints))
            if len(unsupported_joint_types) > 0:
                joint_desc = [f"{name} ({count} instances)" for name, count in unsupported_joint_types.items()]
                unsupported_features.append("joint types: " + ", ".join(joint_desc))
            unsupported_features.extend(SolverKamino._find_unsupported_joint_friction_load(model, use_lox))

        if not use_lox:
            singular_bodies = SolverKamino._find_unsupported_singular_inertia_bodies(model)
            if len(singular_bodies) > 0:
                unsupported_features.append(
                    "bodies with singular inertial properties that are attached to movable bodies:\n"
                    + "\n".join(f"      - {desc}" for desc in singular_bodies)
                    + "\n    Import with `collapse_fixed_joints=True` to merge these bodies into their neighbors,"
                    "\n    or give them a non-zero mass and inertia."
                )

        # If any unsupported features were found, raise an error
        if len(unsupported_features) > 0:
            error_msg = "SolverKamino cannot simulate this model due to unsupported features:"
            for feature in unsupported_features:
                error_msg += "\n  - " + feature
            raise ValueError(error_msg)

    def _validate_rod_joint_properties(self, flags: ModelFlags | int) -> None:
        """Raise if a runtime edit gives a rod joint DoF properties that Kamino does not model.

        Raises:
            ValueError: If a rod joint DoF has an unsupported property after the edit.
        """
        dof_flags = (
            ModelFlags.JOINT_DOF_PROPERTIES
            | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        )
        if self._rod_joints.size == 0 or not flags & dof_flags:
            return
        unsupported = SolverKamino._find_unsupported_rod_joint_properties(self.model, self._rod_joints)
        if len(unsupported) > 0:
            raise ValueError("SolverKamino does not support " + ", ".join(unsupported) + ".")

    def _validate_joint_friction_load(self, flags: ModelFlags | int) -> None:
        """Raise if a runtime edit sets load-dependent joint friction that Kamino cannot honor.

        Raises:
            ValueError: If ``joint_friction_load`` is invalid or unsupported by the backend.
        """
        if not flags & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES):
            return
        if not hasattr(self.model, "joint_friction_load"):
            return
        unsupported = SolverKamino._find_unsupported_joint_friction_load(
            self.model, self._config.dynamics_solver == "lox"
        )
        if len(unsupported) > 0:
            raise ValueError("SolverKamino does not support " + ", ".join(unsupported) + ".")
        self._kamino.validate_joint_friction_load(self.model, self._model_kamino.joints.dof_type.numpy())

    @staticmethod
    def _find_unsupported_joint_friction_load(model: Model, use_lox: bool) -> list[str]:
        """Finds load-dependent joint friction that the selected backend does not model."""
        if not use_lox or not hasattr(model, "joint_friction_load") or model.joint_dof_count == 0:
            return []
        if np.any(model.joint_friction_load.numpy() != 0.0):
            return ["LOX with nonzero joint_friction_load (supported by PADMM and SCC)"]
        return []

    @staticmethod
    def _find_unsupported_rod_joint_properties(model: Model, rod_joints: np.ndarray) -> list[str]:
        """Finds the joint DoF properties that Kamino does not model on rod joints.

        Rod DoFs carry only the stiffness and damping of the rod strains, so they require zero
        armature, joint damping, and joint friction, unbounded limits, and no target mode.
        """
        qd_start = model.joint_qd_start.numpy()
        rod_dofs = np.concatenate([np.arange(qd_start[joint], qd_start[joint + 1]) for joint in rod_joints])
        unsupported = [
            f"rod joints with nonzero {name}"
            for name in ("joint_armature", "joint_damping", "joint_friction")
            if np.any(getattr(model, name).numpy()[rod_dofs] != 0.0)
        ]
        lower = model.joint_limit_lower.numpy()[rod_dofs]
        upper = model.joint_limit_upper.numpy()[rod_dofs]
        if np.any(lower > -MAXVAL) or np.any(upper < MAXVAL):
            unsupported.append("rod joints with finite joint limits")
        if np.any(model.joint_target_mode.numpy()[rod_dofs] != int(JointTargetMode.NONE)):
            unsupported.append("rod joints with a target mode other than JointTargetMode.NONE")
        return unsupported

    @staticmethod
    def _find_unsupported_singular_inertia_bodies(model: Model) -> list[str]:
        """Finds bodies whose singular inertial properties make them unsafe to simulate.

        A body with singular inverse mass or inertia cannot respond to all applied wrenches in the
        dual formulation. Such a body is only safe in two situations:

        - It is welded to the world, so a permanently frozen velocity is the correct answer.
        - It only has a free joint to the world, and is not attached to any other bodies.
          It then stays at its initial velocity.

        Otherwise its missing response propagates through its joints and prevents physically
        meaningful motion of attached bodies.

        Args:
            model: The Newton model to validate.

        Returns:
            A human-readable description of each offending body, empty if the model is supported.
        """
        if model.body_count == 0:
            return []

        inv_mass = model.body_inv_mass.numpy()
        inv_inertia = model.body_inv_inertia.numpy()
        # Inverse inertia tensors are symmetric, so the Hermitian rank path can use
        # eigenvalues instead of a general singular-value decomposition.
        singular_inertia = np.linalg.matrix_rank(inv_inertia, hermitian=True) < 3
        singular = [b for b in range(model.body_count) if inv_mass[b] == 0.0 or singular_inertia[b]]
        if not singular:
            return []

        # `-1` denotes the world.
        welded_neighbors: dict[int, list[int]] = {}
        coupling_joints = [0] * model.body_count
        if model.joint_count > 0:
            joint_type = model.joint_type.numpy()
            joint_parent = model.joint_parent.numpy()
            joint_child = model.joint_child.numpy()
            for j in range(model.joint_count):
                joint = int(joint_type[j])
                parent, child = int(joint_parent[j]), int(joint_child[j])
                if joint == JointType.FIXED:
                    welded_neighbors.setdefault(parent, []).append(child)
                    welded_neighbors.setdefault(child, []).append(parent)
                elif joint == JointType.FREE and parent == -1:
                    # Imposes no constraint, so it cannot transmit a frozen velocity.
                    continue
                for endpoint in (parent, child):
                    if endpoint >= 0:
                        coupling_joints[endpoint] += 1

        welded_to_world = {-1}
        stack = [-1]
        while stack:
            for neighbor in welded_neighbors.get(stack.pop(), ()):
                if neighbor not in welded_to_world:
                    welded_to_world.add(neighbor)
                    stack.append(neighbor)

        descriptions = []
        for b in singular:
            if b in welded_to_world or coupling_joints[b] == 0:
                continue
            reasons = []
            if inv_mass[b] == 0.0:
                reasons.append("zero inverse mass")
            if singular_inertia[b]:
                reasons.append("singular inverse inertia")
            label = model.body_label[b] if model.body_label else f"body {b}"
            descriptions.append(f"'{label}' (index {b}): {' and '.join(reasons)}")
        return descriptions

    def _validate_structural_invariants(self, flags: ModelFlags | int) -> None:
        """Raise if a runtime edit changes a structural decision frozen at build.

        Kamino freezes joint constraint counts, the actuated/passive partition,
        and joint-limit slot capacity when constructing its model. The underlying
        Newton values may be aliased, but the derived layout cannot change.

        Raises:
            RuntimeError: If the solver must be recreated to apply the edit.
        """
        check_dof = bool(
            flags
            & (
                ModelFlags.JOINT_DOF_PROPERTIES
                | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
                | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
            )
        )
        check_actuation = bool(
            flags
            & (ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_FORCE_PROPERTIES | ModelFlags.ACTUATOR_PROPERTIES)
        )
        # JOINT_PROPERTIES includes axis edits. Only D6 layouts need this host check.
        check_axes = bool(
            flags & ModelFlags.JOINT_DOF_PROPERTIES or (self._has_d6_joints and flags & ModelFlags.JOINT_PROPERTIES)
        )
        check_body_immovability = bool(flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES))
        if not (check_dof or check_actuation or check_axes or check_body_immovability):
            return

        sentinel = self._kamino.validate_model_structural_updates(
            self.model,
            self._model_kamino.joints,
            self._built_limit_finite,
            self._model_kamino.bodies.is_immovable,
            self._notify_violations,
            check_dof=check_dof,
            check_actuation=check_actuation,
            check_axes=check_axes,
            check_body_immovability=check_body_immovability,
            kinematic_only_immovable=self._config.dynamics_solver == "lox",
        )
        violations = self._notify_violations.numpy()
        dynamic_joint = violations[self._kamino.StructuralUpdateViolation.DYNAMIC_CTS]
        limit_dof = violations[self._kamino.StructuralUpdateViolation.LIMIT_FINITE]
        actuation_joint = violations[self._kamino.StructuralUpdateViolation.ACTUATION_PARTITION]
        invalid_joint = violations[self._kamino.StructuralUpdateViolation.INVALID_TARGET_MODE]
        axis_joint = violations[self._kamino.StructuralUpdateViolation.NONORTHONORMAL_AXES]
        gimbal_handedness_joint = violations[self._kamino.StructuralUpdateViolation.GIMBAL_HANDEDNESS]
        cartesian_handedness_joint = violations[self._kamino.StructuralUpdateViolation.CARTESIAN_HANDEDNESS]
        cylindrical_axes_joint = violations[self._kamino.StructuralUpdateViolation.CYLINDRICAL_AXES]
        d6_axis_frame_joint = violations[self._kamino.StructuralUpdateViolation.D6_AXIS_FRAME]
        immovability_flip_body = violations[self._kamino.StructuralUpdateViolation.IMMOVABILITY_FLIP]
        friction_joint = violations[self._kamino.StructuralUpdateViolation.FRICTION_CTS]
        effort_joint = violations[self._kamino.StructuralUpdateViolation.EFFORT_CTS]

        if dynamic_joint != sentinel:
            joint = int(dynamic_joint)
            raise RuntimeError(
                f"Changing joint dynamics allocation for joint {joint} "
                f"({self.model.joint_label[joint]!r}) is not supported; recreate SolverKamino to apply the change. "
                "This occurs when armature, damping, or unbounded implicit-PD gains cross zero on a DoF."
            )

        if limit_dof != sentinel:
            dof = int(limit_dof)
            raise RuntimeError(
                f"Changing the existence of a joint limit for DoF {dof} "
                f"is not supported; recreate SolverKamino to apply the change."
            )

        if friction_joint != sentinel:
            joint = int(friction_joint)
            raise RuntimeError(
                f"Changing joint friction allocation for joint {joint} "
                f"({self.model.joint_label[joint]!r}) is not supported; recreate SolverKamino to apply the change. "
                "Enabling or disabling friction on a DoF requires recreation."
            )

        if effort_joint != sentinel:
            joint = int(effort_joint)
            raise RuntimeError(
                f"Changing effort-limit allocation for joint {joint} "
                f"({self.model.joint_label[joint]!r}) is not supported; recreate SolverKamino to apply the change. "
                "Adding or removing bounded implicit PD on a DoF requires recreation."
            )

        if actuation_joint != sentinel:
            joint = int(actuation_joint)
            raise RuntimeError(
                f"Changing the actuation partition for joint {joint} "
                f"({self.model.joint_label[joint]!r}) is not supported; recreate SolverKamino to apply the change."
            )

        if invalid_joint != sentinel:
            joint = int(invalid_joint)
            raise ValueError(f"Unsupported joint target mode for joint {joint}")

        if axis_joint != sentinel:
            joint = int(axis_joint)
            raise ValueError(
                f"Invalid joint configuration for SolverKamino:\n"
                f"  - joint {joint} ({self.model.joint_label[joint]!r}): "
                "universal, Cartesian, and gimbal axes must be unit length and orthogonal. "
                "D6 linear and angular bases must each be orthonormal."
            )

        if d6_axis_frame_joint != sentinel:
            raise ValueError(self._kamino.d6_axis_frame_error(self.model, int(d6_axis_frame_joint)))

        if gimbal_handedness_joint != sentinel:
            joint = int(gimbal_handedness_joint)
            raise ValueError(
                f"Invalid joint configuration for SolverKamino:\n"
                f"  - joint {joint} ({self.model.joint_label[joint]!r}): "
                "gimbal axes must preserve the solver's original handedness"
            )

        if cartesian_handedness_joint != sentinel:
            joint = int(cartesian_handedness_joint)
            raise ValueError(
                f"Invalid joint configuration for SolverKamino:\n"
                f"  - joint {joint} ({self.model.joint_label[joint]!r}): "
                "Changing the handedness of this Cartesian basis requires recreating SolverKamino."
            )

        if cylindrical_axes_joint != sentinel:
            joint = int(cylindrical_axes_joint)
            raise ValueError(
                f"Changing the common axis of cylindrical joint {joint} "
                f"({self.model.joint_label[joint]!r}) into distinct linear and angular axes "
                "requires recreating SolverKamino."
            )

        if immovability_flip_body != sentinel:
            body = int(immovability_flip_body)
            label = self.model.body_label[body] if self.model.body_label else f"body {body}"
            raise RuntimeError(
                f"Changing the immovability status of body {body} ({label!r}) is not supported; "
                "recreate SolverKamino to apply the change. More specifically, toggling the "
                "KINEMATIC flag of a body, making a massive body massless or giving a "
                "massless body finite inertia are not supported."
            )

    def _update_actuation_types(self) -> None:
        """Refresh actuation modes without changing the passive/actuated layout."""
        self._kamino.convert_model_joint_actuation(self.model, self._model_kamino.joints)

    def _update_body_initial_pose(self):
        """Recompute Kamino's CoM-frame initial body poses."""
        self._kamino.convert_body_origin_to_com(
            body_com=self._model_kamino.bodies.i_r_com_i,
            body_q=self.model.body_q,
            body_q_com=self._model_kamino.bodies.q_i_0,
        )

    def _refresh_masked_inertia(self):
        """Refresh Kamino's inverse mass/inertia from Newton's arrays."""
        self._kamino.refresh_masked_body_inertia(
            newton_body_inv_mass=self.model.body_inv_mass,
            newton_body_inv_inertia=self.model.body_inv_inertia,
            kamino_body_is_immovable=self._model_kamino.bodies.is_immovable,
            kamino_body_inv_mass=self._model_kamino.bodies.inv_m_i,
            kamino_body_inv_inertia=self._model_kamino.bodies.inv_i_I_i,
            device=self.model.device,
        )

    def _update_geom_offsets(self):
        """Recompute Kamino's CoM-relative geom offsets."""
        self._kamino.convert_geom_offset_origin_to_com(
            body_com=self._model_kamino.bodies.i_r_com_i,
            geom_bid=self._model_kamino.geoms.bid,
            geom_offset=self.model.shape_transform,
            geom_offset_com=self._model_kamino.geoms.offset,
        )

    def _update_joint_transforms(self):
        """Re-derive Kamino joint anchors and axes from Newton's joint transforms."""
        self._kamino.convert_model_joint_transforms(self.model, self._model_kamino.joints)
