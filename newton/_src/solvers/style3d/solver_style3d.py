# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from enum import IntFlag
from typing import Any

import numpy as np
import warp as wp

from ...core.types import override
from ...exceptions import NewtonDeprecationWarning
from ...sim import Contacts, Control, Model, ModelBuilder, ModelFlags, State, StateFlags
from ..solver import SolverBase
from . import affine_body as affine_body_kernels
from . import contact as contact_kernels
from . import kernels as style3d_kernels
from .affine_body import AffineBody, update_joint_primitives
from .builder import PDMatrixBuilder, _compute_max_neighbors, _PDMatrixOverflow
from .collision import Collision
from .collision import kernels as collision_kernels
from .contact import Contact
from .kernels import (
    accept_friction_correction,
    accumulate_dragging_pd_diag_kernel,
    compute_solver_flags_kernel,
    eval_bend_kernel,
    eval_drag_force_kernel,
    eval_stretch_kernel,
    eval_tet_constraint_kernel,
    form_friction_correction_candidate,
    init_rhs_kernel,
    init_step_kernel,
    nonlinear_step_kernel,
    prepare_jacobi_preconditioner_kernel,
    reset_tet_volume_targets_kernel,
    update_velocity_kernel,
)
from .linear_solver import NonZeroEntry, PcgSolver, SparseMatrixELL

AttributeAssignment = Model.AttributeAssignment
AttributeFrequency = Model.AttributeFrequency


class _LegacyUnset:
    def __repr__(self) -> str:
        return "_LEGACY_UNSET"


_LEGACY_UNSET: Any = _LegacyUnset()


def _warn_legacy_attribute(name: str, config_name: str) -> None:
    """Point deprecated attribute warnings at the caller's read or assignment."""
    warnings.warn(
        f"SolverStyle3D.{name} is deprecated as of Newton 1.8; use solver.config.{config_name} instead.",
        NewtonDeprecationWarning,
        stacklevel=3,
    )


def _warn_legacy_internal_attribute(
    name: str, guidance: str = "Internal solver data has no public replacement."
) -> None:
    """Warn at the caller without advertising internal data as a Config option."""
    warnings.warn(
        f"SolverStyle3D.{name} is deprecated as of Newton 1.10. {guidance} "
        "This read-only compatibility alias will be removed in a future minor release.",
        NewtonDeprecationWarning,
        stacklevel=3,
    )


########################################################################################################################
#################################################    Style3D Solver    #################################################
########################################################################################################################


class SolverStyle3D(SolverBase):
    r"""Implicit solver for cloth, tetrahedral solids, and rigid bodies using affine body dynamics.

    Select :attr:`Dynamics.DEFORMABLE` (the default), :attr:`Dynamics.AFFINE_BODY`,
    or :attr:`Dynamics.ALL` to advance deformable particles, rigid bodies, or both together.
    Affine bodies use one point pair per enabled ball joint and two per revolute joint.
    Each enabled prismatic joint uses four point-segment constraints on two parallel lines.
    Segment bounds follow the model's prismatic limits, including one-sided and unlimited travel.
    World welds fix dynamic descendants up to the first kinematic body.
    Other fixed joints use three non-collinear point pairs.
    D6 joints constrain locked translation and rotation independently; zero-DOF D6 joints
    behave as fixed joints. Revolute and D6 coordinate limits and distance-joint
    intervals activate normal-only penalties outside their bounds. Prismatic, revolute, and D6 joints
    support position, velocity, combined position/velocity, and direct effort drives. Their
    generalized armature is included in the implicit joint-coordinate inertia.
    See the :doc:`Style3D solver guide </solvers/style3d>` for joint
    support, setup, rigidity, and contact parameters.

    With affine body dynamics enabled, rigid-rigid and particle-rigid contacts
    use a normal penalty, closing-only damping, and Coulomb-limited viscous friction.
    The PCG matrix holds the normal load and friction gain fixed to remain symmetric
    positive semidefinite and resist slip reversal overshoot. For sliding rigid contacts,
    a residual correction accounts for the change in friction due to the normal load.
    Contact candidates and normals come from the supplied :class:`~newton.Contacts`
    and remain fixed during each step.

    :attr:`Dynamics.ALL` couples particles and affine bodies in one linear
    system. Particle-rigid contacts use :attr:`Model.soft_contact_ke`,
    :attr:`Model.soft_contact_kd`, and :attr:`Model.soft_contact_kf`; friction
    mixes :attr:`Model.soft_contact_mu` with the shape coefficient geometrically.
    Only particle soft contacts are supported, not edge or triangle contacts.
    Deformable-only solves retain the one-way response to prescribed bodies.

    References:
        1. Baraff, D. & Witkin, A. "Large Steps in Cloth Simulation."
        2. Liu, T. et al. "Fast Simulation of Mass-Spring Systems."
        3. Lei Lan, et al. "Affine Body Dynamics: Fast, Stable and Intersection-free Simulation of Stiff Materials."

    Implicit-Euler method solves the following non-linear equation:

    .. math::

        (M / dt^2 + H(x)) \cdot dx &= (M / dt^2) \cdot (x_{prev} + v_{prev} \cdot dt - x) + f_{ext}(x) + f_{int}(x) \\
                                   &= (M / dt^2) \cdot (x_{prev} + v_{prev} \cdot dt + (dt^2 / M) \cdot f_{ext}(x) - x) + f_{int}(x) \\
                                   &= (M / dt^2) \cdot (x_{inertia} - x) + f_{int}(x)

    Notations:
        - :math:`M`: mass matrix
        - :math:`x`: unsolved particle position
        - :math:`H`: Hessian matrix (function of x)
        - :math:`P`: PD-approximated Hessian matrix (constant)
        - :math:`A`: :math:`M / dt^2 + H(x)` or :math:`M / dt^2 + P`
        - :math:`rhs`: Right hand side of the equation: :math:`(M / dt^2) \cdot (x_{inertia} - x) + f_{int}(x)`
        - :math:`res`: Residual: :math:`rhs - A \cdot dx_{init}`, or rhs if :math:`dx_{init} = 0`

    See Also:
        :doc:`newton.solvers.style3d </api/newton_solvers_style3d>` exposes
        helper functions that populate Style3D cloth data on a
        :class:`~newton.ModelBuilder`.

    Example:
        Build a mesh-based cloth with
        :func:`newton.solvers.style3d.add_cloth_mesh`::

            from newton.solvers import style3d

            builder = newton.ModelBuilder()
            SolverStyle3D.register_custom_attributes(builder)
            style3d.add_cloth_mesh(
                builder,
                pos=wp.vec3(0.0, 0.0, 0.0),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0, 0.0, 0.0),
                vertices=mesh.vertices.tolist(),
                indices=mesh.indices.tolist(),
                density=0.3,
                tri_aniso_ke=wp.vec3(1.0e2, 1.0e2, 1.0e1),
                edge_aniso_ke=wp.vec3(2.0e-5, 1.0e-5, 5.0e-6),
            )

        Or build a grid with :func:`newton.solvers.style3d.add_cloth_grid`::

            style3d.add_cloth_grid(
                builder,
                pos=wp.vec3(-0.5, 0.0, 2.0),
                rot=wp.quat_identity(),
                dim_x=64,
                dim_y=32,
                cell_x=0.1,
                cell_y=0.1,
                vel=wp.vec3(0.0, 0.0, 0.0),
                mass=0.1,
                tri_aniso_ke=wp.vec3(1.0e2, 1.0e2, 1.0e1),
                edge_aniso_ke=wp.vec3(2.0e-4, 1.0e-4, 5.0e-5),
            )

    """

    SUPPORTED_OBSERVABLES = frozenset({SolverBase.ObservableKind.CONTACT_F})

    class Dynamics(IntFlag):
        """Select dynamics to advance, combining flags with bitwise OR (``|``)."""

        NONE = 0
        """Select no dynamics."""

        DEFORMABLE = 1 << 0
        """Advance deformable particles, including cloth."""

        AFFINE_BODY = 1 << 1
        """Advance rigid bodies using affine body dynamics.

        The model-wide restriction on active kinematic particles still applies.
        """

        ALL = DEFORMABLE | AFFINE_BODY
        """Enable all supported dynamics.

        Increase :attr:`Config.linear_iterations` as needed for coupled
        particle-rigid contacts to converge.
        """

    @dataclass(kw_only=True)
    class Config:
        """Runtime options for :class:`SolverStyle3D`.

        The solver keeps the supplied object as :attr:`SolverStyle3D.config`.
        Changes made before a subsequent :meth:`SolverStyle3D.step` take
        effect on that step. Captured CUDA graphs must be recaptured to use
        updated configuration values.

        Example:
            Configure a solver for an existing model::

                config = SolverStyle3D.Config(iterations=20, linear_iterations=10)
                solver = SolverStyle3D(model, config=config)
                solver.config.iterations = 30
        """

        iterations: int = 10
        """Number of nonlinear iterations per step. Must be at least 1."""

        linear_iterations: int = 10
        """Number of iterations per PCG solve, capped by PCG capacity (999 by default).

        A nonlinear iteration can use a second PCG solve to correct sliding rigid contact.
        With :attr:`Dynamics.ALL`, coupled particle-rigid contacts may need more than
        the default 10 iterations. Increase this count until the contact response converges;
        insufficient PCG convergence can cause artificial momentum gain during impacts.
        """

        affine_rigidity_ratio: float = 1e2
        """Dimensionless SO(3) stiffness ratio relative to mean directional inertia.

        Must be finite and nonnegative. Zero disables the user penalty.
        The augmented-Lagrangian term remains active when
        ``augmented_lagrangian_rho_scale`` is positive. See :doc:`/solvers/style3d` for the stiffness
        formula and its distinction from contact stiffness.
        """

        joint_stiffness_ratio: float = 1e2
        """Dimensionless joint penalty ratio relative to the constraint's reference mass or inertia.

        Revolute axis alignment uses the reduced transverse inertia of the two bodies.
        Zero disables the user penalty. The augmented-Lagrangian term remains active when
        ``augmented_lagrangian_rho_scale`` is positive.
        """

        augmented_lagrangian_rho_scale: float = 1e1
        """Scale applied to the effective-mass-based AL penalty parameter; zero disables AL."""

        drag_spring_stiff: float = 1e2
        """Stiffness of the mouse-dragging spring [N/m]."""

        enable_mouse_dragging: bool = False
        """Whether to enable the mouse-dragging kernel."""

    config: Config
    """Live solver options, retained by reference when supplied at construction.

    Edit fields or replace this object with a :class:`Config` between calls
    to :meth:`step`. Captured CUDA graphs must be recaptured after changes.
    """

    @property
    def dynamics(self) -> Dynamics:
        """Dynamics selected at construction. Create a new solver to change the selection."""
        return self._dynamics

    @property
    def linear_iterations(self) -> int:
        """Legacy alias for :attr:`Config.linear_iterations`.

        .. deprecated:: 1.8
            Use ``solver.config.linear_iterations`` instead.
        """
        _warn_legacy_attribute("linear_iterations", "linear_iterations")
        return self.config.linear_iterations

    @linear_iterations.setter
    def linear_iterations(self, value: int) -> None:
        _warn_legacy_attribute("linear_iterations", "linear_iterations")
        self.config.linear_iterations = value

    @property
    def nonlinear_iterations(self) -> int:
        """Legacy alias for :attr:`Config.iterations`.

        .. deprecated:: 1.8
            Use ``solver.config.iterations`` instead.
        """
        _warn_legacy_attribute("nonlinear_iterations", "iterations")
        return self.config.iterations

    @nonlinear_iterations.setter
    def nonlinear_iterations(self, value: int) -> None:
        _warn_legacy_attribute("nonlinear_iterations", "iterations")
        self.config.iterations = value

    @property
    def drag_spring_stiff(self) -> float:
        """Legacy alias for :attr:`Config.drag_spring_stiff`.

        .. deprecated:: 1.8
            Use ``solver.config.drag_spring_stiff`` instead.
        """
        _warn_legacy_attribute("drag_spring_stiff", "drag_spring_stiff")
        return self.config.drag_spring_stiff

    @drag_spring_stiff.setter
    def drag_spring_stiff(self, value: float) -> None:
        _warn_legacy_attribute("drag_spring_stiff", "drag_spring_stiff")
        self.config.drag_spring_stiff = value

    @property
    def enable_mouse_dragging(self) -> bool:
        """Legacy alias for :attr:`Config.enable_mouse_dragging`.

        .. deprecated:: 1.8
            Use ``solver.config.enable_mouse_dragging`` instead.
        """
        _warn_legacy_attribute("enable_mouse_dragging", "enable_mouse_dragging")
        return self.config.enable_mouse_dragging

    @enable_mouse_dragging.setter
    def enable_mouse_dragging(self, value: bool) -> None:
        _warn_legacy_attribute("enable_mouse_dragging", "enable_mouse_dragging")
        self.config.enable_mouse_dragging = value

    @property
    def style3d(self) -> Any:
        """Read-only legacy access to Style3D model attributes.

        .. deprecated:: 1.10
            Access material attributes through ``solver.model.style3d`` instead.
        """
        _warn_legacy_internal_attribute("style3d", "Use solver.model.style3d for material attributes instead.")
        return self._style3d_attr

    @property
    def linear_solver(self) -> PcgSolver:
        """Read-only legacy access to the internal PCG solver.

        .. deprecated:: 1.10
            Direct access to the internal linear solver is being retired.
        """
        _warn_legacy_internal_attribute("linear_solver")
        return self._linear_solver

    def _legacy_particle_view(self, buffer: wp.array) -> wp.array:
        # Warp rejects slices along a zero-length dimension.
        return buffer[: self._particle_count] if buffer.size else buffer

    @property
    def pd_non_diags(self) -> SparseMatrixELL:
        """Read-only legacy access to the particle PD off-diagonal matrix.

        .. deprecated:: 1.10
            Direct access to internal solver matrices is being retired.
        """
        _warn_legacy_internal_attribute("pd_non_diags")
        matrix = SparseMatrixELL()
        matrix.num_nz = self._legacy_particle_view(self._pd_off_diag.num_nz)
        entries = self._pd_off_diag.nz_ell
        if self._particle_count:
            matrix.nz_ell = entries[:, : self._particle_count]
        else:
            # The rigid-only ELL buffer has no rows. Preserve its strides without slicing it.
            matrix.nz_ell = wp.empty((0, 0), dtype=entries.dtype, strides=entries.strides, device=self.device)
        return matrix

    @property
    def pd_diags(self) -> wp.array[float]:
        """Read-only legacy access to the particle PD diagonal.

        .. deprecated:: 1.10
            Direct access to internal solver matrices is being retired.
        """
        _warn_legacy_internal_attribute("pd_diags")
        return self._legacy_particle_view(self._pd_diag)

    @property
    def dx(self) -> wp.array[wp.vec3]:
        """Read-only legacy access to the particle increments.

        .. deprecated:: 1.10
            Direct access to internal solver buffers is being retired.
        """
        _warn_legacy_internal_attribute("dx")
        return self._legacy_particle_view(self._dx)

    @property
    def rhs(self) -> wp.array[wp.vec3]:
        """Read-only legacy access to the particle right-hand side.

        .. deprecated:: 1.10
            Direct access to internal solver buffers is being retired.
        """
        _warn_legacy_internal_attribute("rhs")
        return self._legacy_particle_view(self._rhs)

    @property
    def x_prev(self) -> wp.array[wp.vec3]:
        """Read-only legacy access to the previous particle coordinates.

        .. deprecated:: 1.10
            Direct access to internal solver buffers is being retired.
        """
        _warn_legacy_internal_attribute("x_prev")
        return self._legacy_particle_view(self._x_prev)

    @property
    def x_inertia(self) -> wp.array[wp.vec3]:
        """Read-only legacy access to the particle inertial target coordinates.

        .. deprecated:: 1.10
            Direct access to internal solver buffers is being retired.
        """
        _warn_legacy_internal_attribute("x_inertia")
        return self._legacy_particle_view(self._x_inertia)

    @property
    def static_A_diags(self) -> wp.array[float]:
        """Read-only legacy access to the particle base system diagonal.

        .. deprecated:: 1.10
            Direct access to internal solver matrices is being retired.
        """
        _warn_legacy_internal_attribute("static_A_diags")
        return self._legacy_particle_view(self._A_diag_base)

    @property
    def inv_A_diags(self) -> wp.array[wp.mat33]:
        """Read-only legacy access to the particle inverse diagonal blocks.

        .. deprecated:: 1.10
            Direct access to internal solver matrices is being retired.
        """
        _warn_legacy_internal_attribute("inv_A_diags")
        return self._legacy_particle_view(self._inv_A_diag)

    @property
    def A_diags(self) -> wp.array[wp.mat33]:
        """Read-only legacy access to the particle system diagonal blocks.

        .. deprecated:: 1.10
            Direct access to internal solver matrices is being retired.
        """
        _warn_legacy_internal_attribute("A_diags")
        return self._legacy_particle_view(self._A_diag)

    @property
    def drag_pos(self) -> wp.array[wp.vec3]:
        """Read-only legacy access to the drag target position.

        .. deprecated:: 1.10
            Direct access to internal dragging buffers is being retired.
        """
        _warn_legacy_internal_attribute("drag_pos")
        return self._drag_pos

    @property
    def drag_index(self) -> wp.array[int]:
        """Read-only legacy access to the dragged triangle index.

        .. deprecated:: 1.10
            Direct access to internal dragging buffers is being retired.
        """
        _warn_legacy_internal_attribute("drag_index")
        return self._drag_index

    @property
    def drag_bary_coord(self) -> wp.array[wp.vec3]:
        """Read-only legacy access to the drag barycentric coordinates.

        .. deprecated:: 1.10
            Direct access to internal dragging buffers is being retired.
        """
        _warn_legacy_internal_attribute("drag_bary_coord")
        return self._drag_bary_coord

    def __init__(
        self,
        model: Model,
        *,
        config: Config | None = None,
        iterations: int = _LEGACY_UNSET,
        linear_iterations: int = _LEGACY_UNSET,
        drag_spring_stiff: float = _LEGACY_UNSET,
        enable_mouse_dragging: bool = _LEGACY_UNSET,
        deterministic: wp.DeterministicMode | None = None,
        dynamics: Dynamics = Dynamics.DEFORMABLE,
    ):
        """Initialize the Style3D solver.

        .. deprecated:: 1.8
            The ``iterations``, ``linear_iterations``, ``drag_spring_stiff``,
            and ``enable_mouse_dragging`` keyword arguments are deprecated.
            Pass their values through ``config=SolverStyle3D.Config(...)`` instead.

        Args:
            model: The :class:`~newton.Model` to integrate. Deformable dynamics require
                Style3D custom attributes; call :meth:`register_custom_attributes`
                before building the model.
            config: Runtime options. If ``None``, use :class:`Config` defaults with
                any supplied legacy keyword options. The solver keeps this object
                publicly as :attr:`config`; changes take effect on the next step.
                An explicit configuration cannot be combined with legacy options.
            iterations: Deprecated keyword option for :attr:`Config.iterations`.
            linear_iterations: Deprecated keyword option for :attr:`Config.linear_iterations`.
            drag_spring_stiff: Deprecated keyword option for :attr:`Config.drag_spring_stiff`.
            enable_mouse_dragging: Deprecated keyword option for :attr:`Config.enable_mouse_dragging`.
            deterministic: Opt-in determinism for cloth, affine-body, and contact
                accumulation. Pass a :class:`warp.DeterministicMode`, or
                ``None`` (default) to inherit the current
                ``wp.config.deterministic`` mode.
            dynamics: Dynamics to advance, selected with :class:`Dynamics` flags.
                Combine flags with bitwise OR (``|``). Defaults to
                :attr:`Dynamics.DEFORMABLE` for deformable particles, including cloth.
                Use :attr:`Dynamics.AFFINE_BODY` to advance rigid bodies using affine
                body dynamics, :attr:`Dynamics.ALL` to select all dynamics,
                or :attr:`Dynamics.NONE` to select none. A selected range can be empty.

        Raises:
            TypeError: If ``config`` is not a :class:`Config` or ``None``, or if
                a configuration is combined with legacy keyword options.
            AttributeError: If deformable dynamics are selected for a model with
                particles and the model is missing Style3D custom attributes.
            NotImplementedError: If any active particle in the model has
                :attr:`~newton.ParticleFlags.KINEMATIC`, even with :attr:`Dynamics.AFFINE_BODY`.
            ValueError: If a soft grid or mesh uses nonzero surface ``tri_ke`` or ``tri_ka``,
                ``dynamics`` contains unsupported flags, or affine body dynamics
                are selected for a model with ROD joints or D6 joints with more than
                three linear or three angular axes.
        """

        legacy_options = {
            name: value
            for name, value in (
                ("iterations", iterations),
                ("linear_iterations", linear_iterations),
                ("drag_spring_stiff", drag_spring_stiff),
                ("enable_mouse_dragging", enable_mouse_dragging),
            )
            if value is not _LEGACY_UNSET
        }
        if config is None:
            config = self.Config(**legacy_options)
        elif not isinstance(config, self.Config):
            raise TypeError(f"Expected config to be {self.Config.__qualname__}, got {type(config).__qualname__}.")
        elif legacy_options:
            raise TypeError("Specify either 'config' or legacy solver options, not both.")

        if legacy_options:
            warnings.warn(
                "SolverStyle3D keyword options "
                f"({', '.join(legacy_options)}) are deprecated as of Newton 1.8; "
                "use config=SolverStyle3D.Config(...) instead.",
                NewtonDeprecationWarning,
                stacklevel=2,
            )

        if int(dynamics) & ~int(SolverStyle3D.Dynamics.ALL):
            raise ValueError(f"Unsupported dynamics flags: {dynamics!r}.")

        enable_deformable = bool(dynamics & SolverStyle3D.Dynamics.DEFORMABLE)
        enable_affine_body = bool(dynamics & SolverStyle3D.Dynamics.AFFINE_BODY)

        super().__init__(model)
        self._configure_determinism(deterministic)
        self._raise_if_kinematic_particles()
        self._validate_body_gravity_scale(applies_scale=True)
        if enable_deformable and model.particle_count and not hasattr(model, "style3d"):
            raise AttributeError(
                "Style3D custom attributes are missing from the model. "
                "Call SolverStyle3D.register_custom_attributes() before building the model."
            )
        self._style3d_attr = getattr(model, "style3d", None)
        self._dynamics = dynamics
        self.config = config
        self._tet_volume_targets = wp.full(
            model.tet_count if enable_deformable else 0,
            wp.vec3(1.0),
            dtype=wp.vec3,
            device=model.device,
        )
        # Number of DOF blocks in the linear system, with three scalar DOFs per block.
        self._particle_count = model.particle_count if enable_deformable else 0
        self._affine_body_count = model.body_count if enable_affine_body else 0
        self._dof_block_count = self._particle_count + self._affine_body_count * 4
        # The affine contact law also applies to world-attached shapes in a body-free model.
        self._contact = Contact(model, self._particle_count) if enable_affine_body and self._dof_block_count else None
        self._affine_body = AffineBody(model) if self._affine_body_count else None
        self._linear_solver = PcgSolver(self._dof_block_count, self.device)
        self.collision = Collision(model) if self._particle_count else None

        # ParticleFlags for every particle and affine block, separate from model flags.
        self._particle_flags = wp.zeros(self._dof_block_count, dtype=int, device=self.device)

        # Fixed PD matrix
        self._pd_off_diag = SparseMatrixELL()
        self._precompute(model)

        # Non-linear equation variables
        self._x = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)
        self._v = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)
        self._dx = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)
        self._rhs = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)
        self._x_prev = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)
        self._x_inertia = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)

        # Per-step scalar mass/PD diagonal, excluding nonlinear contributions.
        self._A_diag_base = wp.zeros(self._dof_block_count, dtype=float, device=self.device)
        # Assembled diagonal blocks, including shape contacts but excluding cloth self-contacts.
        self._A_diag = wp.zeros(self._dof_block_count, dtype=wp.mat33, device=self.device)
        # Per-body (S_01, S_02, S_12) / dt^2, refreshed alongside the mass diagonal.
        self._affine_mass_off_diag = wp.zeros(self._affine_body_count, dtype=wp.vec3, device=self.device)
        # Inverse full diagonal blocks for Jacobi preconditioning.
        self._inv_A_diag = wp.zeros(self._dof_block_count, dtype=wp.mat33, device=self.device)
        # Matrix-free contribution to A x beyond the assembled base matrix.
        self._matrix_free_Ax = wp.zeros(self._dof_block_count, dtype=wp.vec3, device=self.device)

        if self._affine_body_count:
            self._friction_correction_rhs = wp.empty_like(self._rhs)
            self._friction_correction_candidate = wp.empty_like(self._dx)
            self._friction_residual_norms_sq = wp.empty(2, dtype=float, device=self.device)

        # Drag info
        self._drag_pos = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self._drag_index = wp.array([-1], dtype=int, device=self.device)
        self._drag_bary_coord = wp.zeros(1, dtype=wp.vec3, device=self.device)

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Reset tetrahedral projection and affine body history after restoring state.

        Selected tetrahedral volume targets return to identity, matching a new
        solver. Affine history is discarded for the selected worlds regardless
        of ``flags``. Both updates preserve storage for captured CUDA graphs.

        Args:
            state: Restored simulation state. Its arrays are not modified.
            world_mask: Optional world selection as described in
                :meth:`~newton.solvers.SolverBase.reset`. A tetrahedron's
                history is reset if any of its vertices belongs to a selected world.
            flags: Reset tetrahedral history when particle positions or velocities
                are selected. ``None`` selects all state flags.
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        world_mask = self._normalize_reset_world_mask(world_mask)
        flags_value = int(StateFlags.ALL if flags is None else flags)
        if len(self._tet_volume_targets) and flags_value & int(StateFlags.PARTICLE):
            wp.launch(
                reset_tet_volume_targets_kernel,
                dim=len(self._tet_volume_targets),
                inputs=[
                    self.model.tet_indices,
                    self.model.particle_world,
                    world_mask,
                    world_mask is None,
                    self.model.world_count,
                ],
                outputs=[self._tet_volume_targets],
                device=self.model.device,
            )

        if self._affine_body is None:
            return
        if world_mask is None:
            self._affine_body._last_body_q.zero_()
        else:
            wp.launch(
                affine_body_kernels.clear_affine_history_kernel,
                dim=self._affine_body_count,
                inputs=[self.model.body_world, world_mask],
                outputs=[self._affine_body._last_body_q],
                device=self.device,
            )

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Invalidate affine history when a body's frame or mass distribution changes."""
        if self._affine_body is not None and flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES):
            self._affine_body._last_body_q.zero_()

    @override
    def _non_graphable_model_flags(self) -> int:
        return 0

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the Style3D solver by one time step.

        The solver performs non-linear projective dynamics iterations in internal
        buffers with optional collision handling. Final positions and velocities
        for the selected dynamics are written to ``state_out``. If no selected
        particles or bodies are present, the step leaves ``state_out`` untouched.
        With affine body dynamics enabled, kinematic body poses and velocities are copied unchanged
        from ``state_in``, including zero-mass kinematic bodies. Other zero-mass
        body outputs and bodies outside the selected dynamics remain caller-owned.

        With affine body dynamics enabled, kinematic bodies predict their end-of-step
        poses from ``state_in.body_q`` and ``state_in.body_qd`` alone, including
        zero-mass kinematic bodies. Gravity, forces, and torques do not affect
        this prediction. Contacts and joint primitives evaluate their geometry
        at these predicted poses. The external driver supplies the prescribed
        input poses and consistent velocities before each step. See
        :ref:`style3d-externally-driven-bodies` for the prediction rules.

        Args:
            state_in: Input :class:`newton.State`.
            state_out: Output :class:`newton.State` with the final state.
            control: Joint drive targets and applied efforts. If None, use model defaults.
            contacts: :class:`newton.Contacts` used for collision response.
            dt: Time step in seconds.
            observables: Optional solver observable arrays allocated by :meth:`observables`.
                ``CONTACT_F`` reports contact wrenches evaluated at the final internal
                configuration. See :ref:`style3d-contact-forces` for conventions and supported rows.

        Raises:
            ValueError: If :attr:`Config.iterations` is less than one, a
                stiffness ratio is non-finite or negative, or
                ``augmented_lagrangian_rho_scale`` is non-finite or negative.
                Neither input nor output state is modified in this case.
        """
        self._apply_module_options()
        if self.config.iterations < 1:
            raise ValueError(f"Config.iterations must be at least 1, got {self.config.iterations}.")
        for name, ratio in (
            ("affine_rigidity_ratio", self.config.affine_rigidity_ratio),
            ("joint_stiffness_ratio", self.config.joint_stiffness_ratio),
        ):
            if not math.isfinite(ratio) or ratio < 0.0:
                raise ValueError(f"Config.{name} must be finite and nonnegative, got {ratio}.")
        rho_scale = self.config.augmented_lagrangian_rho_scale
        if not math.isfinite(rho_scale) or rho_scale < 0.0:
            raise ValueError(f"Config.augmented_lagrangian_rho_scale must be finite and nonnegative, got {rho_scale}.")

        # Reject incompatible contacts before validate_observables records their layout.
        self._require_unreduced_contacts(contacts)
        if self._particle_count and isinstance(contacts, Contacts):
            contacts._assert_particle_only_soft_contacts("SolverStyle3D")
        self.validate_observables(observables, contacts)

        if self.dynamics == SolverStyle3D.Dynamics.NONE or self._dof_block_count == 0:
            if observables is not None and observables.is_requested(self.ObservableKind.CONTACT_F):
                observables.contact_f.zero_()
            return

        self._to_internal_state(state_in, dt)
        if self._affine_body is not None:
            self._affine_body.begin_augmented_lagrangian()
        particle_q = self._x[: self._particle_count] if self._particle_count else None
        particle_qd = self._v[: self._particle_count] if self._particle_count else None

        if self.collision is not None:
            self.collision.frame_begin(particle_q, particle_qd, dt)

        wp.launch(
            kernel=init_step_kernel,
            dim=self._particle_count + self._affine_body_count,
            inputs=[
                self._particle_count,
                dt,
                self.model.gravity,
                self.model.particle_world,
                state_in.particle_f,
                self._v,
                self._x,
                self._x_prev,
                self._pd_diag,
                self.model.particle_mass,
                self._particle_flags,
                self.model.body_mass,
                self.model.body_inertia,
                self.model.body_flags,
            ],
            outputs=[self._x_inertia, self._A_diag_base, self._dx, self._affine_mass_off_diag],
            device=self.device,
        )

        if self._particle_count > 0 and self.config.enable_mouse_dragging:
            wp.launch(
                accumulate_dragging_pd_diag_kernel,
                dim=1,
                inputs=[
                    self.config.drag_spring_stiff,
                    self._drag_index,
                    self._drag_bary_coord,
                    self.model.tri_indices,
                    self._particle_flags,
                ],
                outputs=[self._A_diag_base],
                device=self.device,
            )

        correct_rigid_friction = (
            self._affine_body_count > 0
            and contacts is not None
            and contacts.rigid_contact_max > 0
            and self.config.linear_iterations > 0
        )
        primary_dot = wp.utils.array_inner
        conditional_correction = True
        if correct_rigid_friction and self.device.is_cuda and self.device.stream.is_capturing:
            if self.device.stream in self.device.captures:
                conditional_correction = wp.is_conditional_graph_supported()
            else:
                # Warp cannot insert a conditional or manage reduction scratch in a foreign capture.
                conditional_correction = False
                primary_dot = self._linear_solver.dot

        if self._affine_body is not None:
            affine_x = self._x[self._particle_count :]
            affine_rhs = self._rhs[self._particle_count :]
            affine_diag = self._A_diag[self._particle_count :]
            affine_inertia = self._x_inertia[self._particle_count :]
            affine_prev = self._x_prev[self._particle_count :]

        for _iter in range(self.config.iterations):
            wp.launch(
                init_rhs_kernel,
                dim=self._particle_count + self._affine_body_count,
                inputs=[
                    dt,
                    self._x,
                    self._x_inertia,
                    self._particle_count,
                    self.model.particle_mass,
                    self.model.body_mass,
                    self.model.body_inertia,
                    self.model.body_flags,
                ],
                outputs=[self._rhs],
                device=self.device,
            )

            if self._particle_count > 0:
                wp.launch(
                    eval_stretch_kernel,
                    dim=self.model.tri_count,
                    inputs=[
                        particle_q,
                        self.model.tri_areas,
                        self.model.tri_poses,
                        self.model.tri_indices,
                        self._style3d_attr.tri_aniso_ke,
                    ],
                    outputs=[self._rhs],
                    device=self.device,
                )

                wp.launch(
                    eval_bend_kernel,
                    dim=len(self._style3d_attr.edge_rest_area),
                    inputs=[
                        particle_q,
                        self._style3d_attr.edge_rest_area,
                        self._style3d_attr.edge_bending_cot,
                        self.model.edge_indices,
                        self.model.edge_bending_properties,
                    ],
                    outputs=[self._rhs],
                    device=self.device,
                )

                wp.launch(
                    eval_tet_constraint_kernel,
                    dim=self.model.tet_count,
                    inputs=[
                        particle_q,
                        self.model.tet_indices,
                        self.model.tet_poses,
                        self.model.tet_materials,
                        self._tet_volume_targets,
                    ],
                    outputs=[self._rhs],
                    device=self.device,
                )

                if self.config.enable_mouse_dragging:
                    wp.launch(
                        eval_drag_force_kernel,
                        dim=1,
                        inputs=[
                            self.config.drag_spring_stiff,
                            self._drag_index,
                            self._drag_pos,
                            self._drag_bary_coord,
                            self.model.tri_indices,
                            particle_q,
                        ],
                        outputs=[self._rhs],
                        device=self.device,
                    )

            if self.collision is not None:
                self.collision.accumulate_contact_force(
                    dt,
                    _iter,
                    contacts,
                    state_in.body_q,
                    state_out.body_q,
                    state_in.body_qd,
                    particle_q,
                    self._rhs[: self._particle_count],
                    self._x_prev[: self._particle_count],
                    self._A_diag_base[: self._particle_count],
                    include_body_contacts=self._contact is None,
                )

            if self._particle_count:
                self._A_diag[: self._particle_count].zero_()
            if self._affine_body is not None:
                # Orthogonality initializes the affine diagonal; joints add to it.
                self._affine_body.eval_orthogonality(
                    affine_x,
                    affine_rhs,
                    affine_diag,
                    self.config.affine_rigidity_ratio,
                    dt,
                    rho_scale,
                )
                self._affine_body.eval_joints(
                    affine_x,
                    affine_inertia,
                    affine_rhs,
                    affine_diag,
                    self.config.joint_stiffness_ratio,
                    dt,
                    x_prev=affine_prev,
                    control=control,
                    body_qd=state_in.body_qd,
                    rho_scale=rho_scale,
                )

            if self._contact is not None:
                self._contact.eval_contacts(
                    contacts,
                    self._x,
                    self._x_prev,
                    self._x_inertia,
                    self._particle_flags,
                    self._rhs,
                    self._A_diag,
                    dt,
                )

            wp.launch(
                prepare_jacobi_preconditioner_kernel,
                dim=self._dof_block_count,
                inputs=[
                    self._particle_count,
                    self._A_diag_base,
                    self.collision.contact_hessian_diagonal() if self.collision is not None else None,
                    self._particle_flags,
                ],
                outputs=[self._A_diag, self._inv_A_diag],
                device=self.device,
            )

            self._linear_solver.solve(
                self._pd_off_diag,
                self._A_diag,
                self._dx if _iter == 0 else None,
                self._rhs,
                self._inv_A_diag,
                self._dx,
                self.config.linear_iterations,
                self._matrix_free_multiply,
                dot=primary_dot,
            )

            if correct_rigid_friction:
                if conditional_correction:
                    wp.capture_if(self._contact.has_friction_coupling, on_true=self._solve_friction_correction)
                else:
                    self._solve_friction_correction()

            if self.collision is not None:
                self.collision.linear_iteration_end(self._dx[: self._particle_count])

            wp.launch(
                nonlinear_step_kernel,
                dim=self._dof_block_count,
                inputs=[self._x],
                outputs=[self._x, self._dx],
                device=self.device,
            )

            # Multipliers are reset at each timestep. Only update them for a subsequent solve.
            if self._affine_body is not None and rho_scale > 0.0 and _iter + 1 < self.config.iterations:
                self._affine_body.update_orthogonality_multipliers(affine_x, dt, rho_scale)
                self._affine_body.eval_joints(
                    affine_x,
                    affine_inertia,
                    affine_rhs,
                    affine_diag,
                    self.config.joint_stiffness_ratio,
                    dt,
                    x_prev=affine_prev,
                    control=control,
                    body_qd=state_in.body_qd,
                    rho_scale=rho_scale,
                    assemble=False,
                )
                self._affine_body.update_joint_multipliers(dt, rho_scale)

        if observables is not None and observables.is_requested(self.ObservableKind.CONTACT_F):
            contact_f = observables.contact_f
            contact_f.zero_()
            if self._contact is not None:
                self._contact.eval_contacts(
                    contacts,
                    self._x,
                    self._x_prev,
                    self._x_inertia,
                    self._particle_flags,
                    None,
                    None,
                    dt,
                    contact_f=contact_f,
                )
            elif self.collision is not None and contacts.soft_contact_max > 0:
                self.collision.eval_body_contacts(
                    dt,
                    contacts,
                    state_in.body_q,
                    state_out.body_q,
                    state_in.body_qd,
                    particle_q,
                    self._x_prev[: self._particle_count],
                    None,
                    None,
                    contact_f=contact_f[contacts.rigid_contact_max :],
                )

        wp.launch(
            kernel=update_velocity_kernel,
            dim=self._dof_block_count,
            inputs=[dt, self._particle_count, self._x_prev, self._x],
            outputs=[self._v],
            device=self.device,
        )

        if self.collision is not None:
            self.collision.frame_end(particle_q, particle_qd, dt)

        self._from_internal_state(state_in, state_out, dt)

    def _solve_friction_correction(self) -> None:
        """Apply one defect correction using the symmetric PCG operator."""
        linear_solver = self._linear_solver
        norms_sq = self._friction_residual_norms_sq
        candidate = self._friction_correction_candidate
        self._eval_friction_residual(self._dx, norms_sq[:1])
        self._friction_correction_rhs.assign(linear_solver.r)
        linear_solver.solve(
            self._pd_off_diag,
            self._A_diag,
            None,
            self._friction_correction_rhs,
            self._inv_A_diag,
            candidate,
            self.config.linear_iterations,
            self._matrix_free_multiply,
            dot=linear_solver.dot,
        )
        wp.launch(
            form_friction_correction_candidate,
            dim=self._dof_block_count,
            inputs=[self._dx, candidate],
            device=self.device,
        )
        self._eval_friction_residual(candidate, norms_sq[1:])
        wp.launch(
            accept_friction_correction,
            dim=self._dof_block_count,
            inputs=[self._contact.has_friction_coupling, norms_sq, candidate],
            outputs=[self._dx],
            device=self.device,
        )

    def _eval_friction_residual(self, dx: wp.array[wp.vec3], norm_sq: wp.array[float]) -> None:
        """Evaluate b - (A + C) dx and its preconditioned squared norm."""
        product = self._matrix_free_multiply(dx)
        self._contact.friction_load_multiply(dx, product)
        linear_solver = self._linear_solver
        linear_solver.step1_update_r(self._pd_off_diag, self._A_diag, self._rhs, dx, product)
        # The preconditioner scales different coordinate blocks and masks prescribed rows.
        linear_solver.step2_update_z(self._inv_A_diag)
        linear_solver.dot(linear_solver.r, linear_solver.z, norm_sq)

    def _matrix_free_multiply(self, x: wp.array[wp.vec3]) -> wp.array[wp.vec3]:
        """Return the matrix-free contribution to A x, excluding the assembled base matrix."""
        if self.collision is not None:
            self.collision.hessian_multiply(x[: self._particle_count], self._matrix_free_Ax[: self._particle_count])
        elif self._particle_count:
            self._matrix_free_Ax[: self._particle_count].zero_()
        if self._affine_body is not None:
            self._affine_body.off_diag_multiply(
                x[self._particle_count :], self._affine_mass_off_diag, self._matrix_free_Ax[self._particle_count :]
            )
        if self._contact is not None:
            self._contact.off_diag_multiply(x, self._matrix_free_Ax)
        return self._matrix_free_Ax

    def rebuild_bvh(self, state: State):
        if self.collision is not None:
            self.collision.rebuild_bvh(state.particle_q)

    @override
    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Declare Style3D custom attributes under the ``style3d`` namespace.

        See Also:
            :ref:`custom_attributes` for the custom attribute system overview.
        """
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="tri_aniso_ke",
                frequency=AttributeFrequency.TRIANGLE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec3,
                default=wp.vec3(0.0),
                namespace="style3d",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="edge_rest_area",
                frequency=AttributeFrequency.EDGE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.float32,
                default=0.0,
                namespace="style3d",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="edge_bending_cot",
                frequency=AttributeFrequency.EDGE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec4,
                default=wp.vec4(0.0, 0.0, 0.0, 0.0),
                namespace="style3d",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="aniso_ke",
                frequency=AttributeFrequency.EDGE,
                assignment=AttributeAssignment.MODEL,
                dtype=wp.vec3,
                default=wp.vec3(0.0),
                namespace="style3d",
            )
        )

    def _validate_volume_surface_stiffness(self, model: Model, tri_indices: np.ndarray) -> None:
        """Check generated volume surfaces without rejecting cloth's generic material defaults."""
        if not model.volume_count:
            return
        faces = tri_indices[np.any(model.tri_materials.numpy()[:, :2] != 0.0, axis=1)]
        if not len(faces):
            return

        # Soft grids and meshes record the particle range they own, unlike individual tets.
        volume = np.full(self._particle_count, -1, dtype=np.int32)
        starts = model.volume_particle_start.numpy()
        ends = model.volume_particle_end.numpy()
        for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
            volume[start:end] = index
        owners = volume[faces]
        if np.any((owners[:, 0] >= 0) & np.all(owners == owners[:, :1], axis=1)):
            raise ValueError("Style3D requires tri_ke=0.0 and tri_ka=0.0 on soft grid and mesh surfaces.")

    def _precompute(self, model: Model):
        with wp.ScopedTimer("SolverStyle3D::precompute()", active=wp.config.log_level <= wp.LOG_INFO):
            if self._particle_count == 0:
                # Affine couplings are matrix-free. PCG only needs zero counts for these rows.
                self._pd_diag = wp.zeros(self._dof_block_count, dtype=float, device=self.device)
                self._pd_off_diag.num_nz = wp.zeros(self._dof_block_count, dtype=int, device=self.device)
                self._pd_off_diag.nz_ell = wp.empty((0, self._dof_block_count), dtype=NonZeroEntry, device=self.device)
                return

            if (
                not hasattr(model, "style3d")
                or not hasattr(model.style3d, "tri_aniso_ke")
                or not hasattr(model.style3d, "edge_rest_area")
                or not hasattr(model.style3d, "edge_bending_cot")
            ):
                raise AttributeError(
                    "Style3D custom attributes are missing from the model. "
                    "Call SolverStyle3D.register_custom_attributes() before building the model."
                )

            tri_indices = model.tri_indices.numpy()
            tri_poses = model.tri_poses.numpy().tolist()
            tri_areas = model.tri_areas.numpy().tolist()
            edge_indices = model.edge_indices.numpy()
            edge_bending_properties = model.edge_bending_properties.numpy().tolist()
            tri_aniso_ke = model.style3d.tri_aniso_ke.numpy().tolist()
            edge_rest_area = model.style3d.edge_rest_area.numpy().tolist()
            edge_bending_cot = model.style3d.edge_bending_cot.numpy().tolist()
            tet_indices = model.tet_indices.numpy() if model.tet_count > 0 else []
            tet_poses = model.tet_poses.numpy() if model.tet_count > 0 else []
            tet_materials = model.tet_materials.numpy() if model.tet_count > 0 else []
            if model.tet_count:
                # In coupled mode the matrix also has affine rows, but tet kernels only see particles.
                if tet_indices.min() < 0 or tet_indices.max() >= self._particle_count:
                    raise ValueError("Tetrahedral PD indices must reference existing particles.")
                self._validate_volume_surface_stiffness(model, tri_indices)
                self.collision.set_tet_topology(tet_indices, tri_indices)

            def assemble(max_neighbors):
                """Assemble from scratch so failed attempts never contribute partial entries."""
                matrix = PDMatrixBuilder(self._dof_block_count, max_neighbor=max_neighbors)
                matrix.add_stretch_constraints(tri_indices, tri_poses, tri_aniso_ke, tri_areas)
                matrix.add_bend_constraints(edge_indices, edge_bending_properties, edge_rest_area, edge_bending_cot)
                matrix.add_tet_constraints(tet_indices, tet_poses, tet_materials)
                return matrix

            try:
                pd_matrix_builder = assemble(32)
            except _PDMatrixOverflow:
                # Only overflowing meshes pay for counting surface and tetrahedral connections.
                max_neighbors = _compute_max_neighbors(self._dof_block_count, tri_indices, edge_indices, tet_indices)
                pd_matrix_builder = assemble(max_neighbors)
            self._pd_diag, self._pd_off_diag.num_nz, self._pd_off_diag.nz_ell = pd_matrix_builder.finalize(self.device)

    def _to_internal_state(self, state: State, dt: float):
        """Populate internal solver state and refresh flags for all DOF blocks."""
        if self._affine_body is not None:
            update_joint_primitives(self._affine_body)
        if self._particle_count > 0:
            wp.copy(self._x, state.particle_q, count=self._particle_count)
            wp.copy(self._v, state.particle_qd, count=self._particle_count)
        if self._dof_block_count > 0:
            wp.launch(
                compute_solver_flags_kernel,
                dim=self._particle_count + self._affine_body_count,
                inputs=[
                    self._particle_count,
                    self.model.particle_mass,
                    self.model.particle_flags,
                    self.model.body_mass,
                    self.model.body_flags,
                    self._affine_body._body_fixed if self._affine_body is not None else None,
                ],
                outputs=[self._particle_flags],
                device=self.device,
            )
        if self._affine_body_count > 0:
            self._affine_body.to_internal_state(
                state, self._x[self._particle_count :], self._x_inertia[self._particle_count :], dt
            )

    def _from_internal_state(self, state_in: State, state_out: State, dt: float):
        """Write solved states and pass through kinematic states for selected dynamics."""
        if self._particle_count > 0:
            wp.copy(state_out.particle_q, self._x, count=self._particle_count)
            wp.copy(state_out.particle_qd, self._v, count=self._particle_count)
        if self._affine_body_count > 0:
            self._affine_body.from_internal_state(
                state_in, state_out, self._x[self._particle_count :], self._v[self._particle_count :], dt
            )

    def _configure_determinism(self, deterministic: wp.DeterministicMode | None) -> None:
        """Configure deterministic accumulation and record bounds for the solver kernels."""
        effective_deterministic = deterministic if deterministic is not None else wp.config.deterministic
        for module in (style3d_kernels, affine_body_kernels, collision_kernels, contact_kernels):
            self._set_module_options(
                {"deterministic": effective_deterministic, "deterministic_max_records": 0}, module=module
            )
        # Only the dynamic candidate loops need an explicit bound. Keeping them
        # in unique modules avoids inflating the body-contact scatter buffers.
        for kernel in (
            collision_kernels.handle_vertex_triangle_contacts_kernel,
            collision_kernels.handle_edge_edge_contacts_kernel,
            collision_kernels.solve_untangling_kernel,
        ):
            self._set_module_options(
                {
                    "deterministic": effective_deterministic,
                    # Untangling emits three face updates per candidate and two final
                    # edge updates per output array; buffer row zero stores the count.
                    "deterministic_max_records": 3 * (Collision._BROAD_PHASE_BUFFER_ROWS - 1) + 2
                    if effective_deterministic != wp.DeterministicMode.NOT_GUARANTEED
                    else 0,
                },
                module=kernel.module,
            )

    def _update_drag_info(self, index: int, pos: wp.vec3, bary_coord: wp.vec3):
        """Should be invoked when state changed."""
        # print([index, pos, bary_coord])
        self._drag_bary_coord.fill_(bary_coord)
        self._drag_index.fill_(index)
        self._drag_pos.fill_(pos)
