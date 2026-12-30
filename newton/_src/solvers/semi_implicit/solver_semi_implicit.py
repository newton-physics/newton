# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import warp as wp

from ...core.types import override
from ...sim import Contacts, Control, JointType, Model, ModelFlags, State, StateFlags
from ...sim.joint_mimic import has_supported_joint_mimics
from ..coupled.interface import CouplingInterface
from ..solver import SolverBase, warn_unsupported_friction_modes
from . import kernels_body, kernels_contact, kernels_muscle, kernels_particle
from .kernels_body import (
    eval_body_joint_forces,
)
from .kernels_contact import (
    eval_body_contact_forces,
    eval_particle_body_contact_forces,
    eval_particle_contact_forces,
    eval_triangle_contact_forces,
)
from .kernels_muscle import (
    eval_muscle_forces,
)
from .kernels_particle import (
    eval_bending_forces,
    eval_spring_forces,
    eval_tetrahedra_forces,
    eval_triangle_forces,
)


class SolverSemiImplicit(SolverBase, CouplingInterface):
    """A semi-implicit integrator using symplectic Euler.

    After constructing `Model` and `State` objects this time-integrator
    may be used to advance the simulation state forward in time.

    Semi-implicit time integration requires a time step small enough for the
    stiffness and damping forces in the model. By default, rigid body integration
    damps angular velocity. Set ``angular_damping=0.0`` to disable this damping.

    See: https://en.wikipedia.org/wiki/Semi-implicit_Euler_method

    Joint limitations:
        - Supported joint types: PRISMATIC, REVOLUTE, BALL, FIXED, FREE, DISTANCE (treated as FREE), D6.
          ROD joints are not supported.
        - :attr:`~newton.Model.joint_enabled`, :attr:`~newton.Model.joint_limit_ke`/:attr:`~newton.Model.joint_limit_kd`,
          :attr:`~newton.Model.joint_target_ke`/:attr:`~newton.Model.joint_target_kd`, and :attr:`~newton.Control.joint_f`
          are supported.
        - REVOLUTE coordinates and the angular coordinate of D6 joints with exactly one
          angular DOF in :attr:`~newton.State.joint_q` are inputs to ``step`` and retain
          their winding across steps. Only those entries of the output ``joint_q`` and
          ``joint_qd`` are updated; other generalized coordinates, including D6 linear
          entries, are not refreshed. Initialize or reset them consistently with body
          poses (for example, using :func:`newton.eval_fk`). Resetting or copying
          ``body_q`` alone retains the old winding and can produce unintended multi-turn
          drive and limit errors; call :meth:`reset` after a body-only reset, then assign
          the intended ``joint_q`` and call :func:`newton.eval_fk` for a multi-turn
          coordinate. Relative rotation must stay below half a turn per step.
          Writing :func:`newton.eval_ik` output into these coordinates replaces winding
          with wrapped angles. It only updates articulation joints; standalone and
          loop-closing hinge coordinates must be reset directly alongside their body poses.
          Hinge velocities use the parent-axis projection, as in ``eval_ik`` and
          joint force evaluation; under transient swing they can differ from the twist-angle derivative.
        - Joint limits and targets are not enforced for BALL joints.
        - :attr:`~newton.Model.joint_armature`, :attr:`~newton.Model.joint_friction`,
          :attr:`~newton.Model.joint_effort_limit`, :attr:`~newton.Model.joint_velocity_limit`,
          and :attr:`~newton.Model.joint_target_mode` are not supported.
        - Joint-owned mimic relationships are enforced as penalty springs for PRISMATIC, REVOLUTE, and D6 joints.
          Their stability and accuracy depend on ``joint_mimic_ke``, ``joint_mimic_kd``, and the simulation time step.
          Equality constraints are not supported.

        See :ref:`Joint feature support` for the full comparison across solvers.

    Example
    -------

    .. code-block:: python

        solver = newton.solvers.SolverSemiImplicit(model)

        # simulation loop
        for i in range(100):
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in

    """

    def __init__(
        self,
        model: Model,
        *,
        angular_damping: float = 0.05,
        joint_attach_ke: float = 1.0e4,
        joint_attach_kd: float = 1.0e2,
        joint_mimic_ke: float = 1.0e2,
        joint_mimic_kd: float = 1.0,
        enable_tri_contact: bool = True,
        deterministic: wp.DeterministicMode | None = None,
    ):
        """
        Args:
            model: The model to be simulated.
            angular_damping: Angular damping factor to be used in rigid body integration. Defaults to 0.05.
            joint_attach_ke: Joint attachment spring stiffness. Defaults to 1.0e4.
            joint_attach_kd: Joint attachment spring damping. Defaults to 1.0e2.
            joint_mimic_ke: Global position-error gain for joint mimic penalty springs. The units are
                N/m for linear follower coordinates and N·m/rad for angular follower coordinates.
                Defaults to 1.0e2.
            joint_mimic_kd: Global velocity-error gain for joint mimic penalty springs. The units are
                N·s/m for linear follower coordinates and N·m·s/rad for angular follower coordinates.
                Defaults to 1.0.
            enable_tri_contact: Enable triangle contact. Defaults to True.
            deterministic: Opt-in determinism for this solver's atomic-emitting
                kernel modules. Pass a :class:`warp.DeterministicMode`, or
                ``None`` (default) to inherit the current
                ``wp.config.deterministic`` mode.

        Raises:
            ValueError: If ``model`` contains a :attr:`~newton.JointType.ROD` joint.
        """
        if model._has_rod_joints and JointType.ROD in model.joint_type.numpy():  # pyright: ignore[reportPrivateUsage]
            raise ValueError("SolverSemiImplicit does not support JointType.ROD joints.")

        super().__init__(model=model)
        self._validate_body_gravity_scale(applies_scale=False)
        warn_unsupported_friction_modes(model, "SolverSemiImplicit")
        effective_deterministic = deterministic if deterministic is not None else wp.config.deterministic
        deterministic_modules = []
        if model.joint_count > 0:
            deterministic_modules.append(kernels_body)
        has_shape_contacts = getattr(model, "shape_count", 0) > 0 and (model.body_count > 0 or model.particle_count > 0)
        has_triangle_contacts = enable_tri_contact and model.tri_count > 0 and model.particle_count > 0
        if has_shape_contacts or has_triangle_contacts:
            deterministic_modules.append(kernels_contact)
        if getattr(model, "muscle_count", 0) > 0:
            deterministic_modules.append(kernels_muscle)
        if model.particle_count > 0:
            deterministic_modules.append(kernels_particle)
        options = {"deterministic": effective_deterministic, "deterministic_max_records": 0}
        for module in deterministic_modules:
            self._set_module_options(options, module=module)
        if model.joint_count == 0:
            self._has_winding_joints = False
        else:
            joint_types = model.joint_type.numpy()
            joint_dof_dim = model.joint_dof_dim.numpy()
            self._has_winding_joints = bool(
                np.any(joint_types == JointType.REVOLUTE)
                or np.any((joint_types == JointType.D6) & (joint_dof_dim[:, 1] == 1))
            )
        if self._has_winding_joints:
            self._reset_world_mask = wp.ones(model.world_count + 1, dtype=bool, device=model.device)
        # Gather contact wrenches per body instead of recording them as deterministic atomics.
        self._gather_contact_wrenches = effective_deterministic != wp.DeterministicMode.NOT_GUARANTEED
        self.angular_damping = angular_damping
        self.joint_attach_ke = joint_attach_ke
        self.joint_attach_kd = joint_attach_kd
        for name, value in (("joint_mimic_ke", joint_mimic_ke), ("joint_mimic_kd", joint_mimic_kd)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        self.joint_mimic_ke = float(joint_mimic_ke)
        self.joint_mimic_kd = float(joint_mimic_kd)
        self.enable_tri_contact = enable_tri_contact

        has_supported_joint_mimics(model, "SolverSemiImplicit")

        if model.particle_count > 1 and model.particle_grid is not None:
            with wp.ScopedDevice(model.device):
                model.particle_grid.reserve(model.particle_count)

        # State.body_f and State.particle_f are read-only step inputs; internal forces accumulate in
        # these solver-owned work buffers instead. Differentiable steps allocate their own buffers.
        self._body_f_work, self._particle_f_work = self._allocate_force_work(requires_grad=False)
        self._allocate_particle_qd_force_work()

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Re-anchor REVOLUTE and one-axis D6 winding from body poses.

        A body-only reset (or ``eval_ik`` write) cannot carry an independently
        intended multi-turn coordinate, so selected worlds snap each hinge back
        to the pose-equivalent angle nearest its authored rest coordinate.
        ``flags`` is ignored, as in :meth:`SolverXPBD.reset`: the hinge entries of
        ``state.joint_q`` are overwritten regardless. To reset to a multi-turn
        coordinate, call this method first and then assign ``joint_q`` and call
        :func:`newton.eval_fk`.
        """
        super().reset(state, world_mask, flags)
        if not self._has_winding_joints:
            return
        model = self.model
        mask = self._reset_world_mask if world_mask is None else world_mask
        wp.launch(
            kernels_body.reset_hinge_coordinates,
            dim=model.joint_count,
            inputs=[
                state.body_q,
                model.joint_type,
                model.joint_dof_dim,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_axis,
                model.joint_world,
                model.world_count,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_q,
                mask,
            ],
            outputs=[state.joint_q],
            device=model.device,
        )

    def _allocate_force_work(self, requires_grad: bool) -> tuple[wp.array | None, wp.array | None]:
        model = self.model
        body_f = None
        particle_f = None
        if model.body_count:
            body_f = wp.empty(
                model.body_count, dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
        if model.particle_count:
            particle_f = wp.empty(model.particle_count, dtype=wp.vec3, device=model.device, requires_grad=requires_grad)
        return body_f, particle_f

    def _force_work(self, state_in: State) -> tuple[wp.array | None, wp.array | None]:
        """Return work buffers initialized with the external force inputs of ``state_in``.

        A differentiable step gets new buffers: the tape keeps them alive, so each recorded step's
        adjoint reads its own forces. Reused buffers would hold the last step's forces instead.
        """
        if state_in.requires_grad:
            work = self._allocate_force_work(requires_grad=True)
        else:
            work = (self._body_f_work, self._particle_f_work)
        for dst, src in zip(work, (state_in.body_f, state_in.particle_f), strict=True):
            if dst is None:
                continue
            if src is None:
                dst.zero_()
            else:
                wp.copy(dst, src)
        return work

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Reject gravity scales the solver does not apply after body, body inertial or body gravity changes.

        Args:
            flags: Bitmask of :class:`~newton.ModelFlags` or custom ``int`` bits indicating which model properties
                changed.
        """
        self._notify_body_gravity_scale(flags)

    @override
    def _non_graphable_model_flags(self) -> int:
        # The gravity scale check skips its host read during capture.
        return 0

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
    ) -> None:
        """
        Simulate the model for a given time step using the given control input.

        Args:
            state_in: The input state.
            state_out: The output state.
            control: The control input.
                Defaults to `None` which means the control values from the
                :class:`Model` are used.
            contacts: The contact information.
                Defaults to `None` which means no contacts are used.
            dt: The time step (typically in seconds).
            observables: Optional solver observable arrays allocated by :meth:`observables`.
                This solver declares no supported observables, so only an empty
                container is accepted.

        .. warning::
            The ``eval_particle_contact`` kernel for particle-particle contact handling may corrupt the gradient computation
            for simulations involving particle collisions.
            To disable it, set :attr:`newton.Model.particle_grid` to `None` prior to calling :meth:`step`.
        """
        self.validate_observables(observables, contacts)
        self._require_unreduced_contacts(contacts)
        self._apply_module_options()
        with wp.ScopedTimer("simulate", False):
            model = self.model

            if control is None:
                control = model.control(clone_variables=False)

            body_f, particle_f = self._force_work(state_in)

            # Particle forces see the velocity that integration imposes on kinematic particles this step.
            particle_state = self._particle_force_state(state_in, control, dt)

            # damped springs
            eval_spring_forces(model, particle_state, particle_f)

            # triangle elastic and lift/drag forces
            eval_triangle_forces(model, particle_state, control, particle_f)

            # triangle bending
            eval_bending_forces(model, particle_state, particle_f)

            # tetrahedral FEM
            eval_tetrahedra_forces(model, particle_state, control, particle_f)

            # body joints
            eval_body_joint_forces(
                model,
                state_in,
                control,
                body_f,
                self.joint_attach_ke,
                self.joint_attach_kd,
                self.joint_mimic_ke,
                self.joint_mimic_kd,
            )

            # muscles
            if False:
                eval_muscle_forces(model, state_in, control, body_f)

            # particle-particle interactions
            if model.particle_count > 1 and model.particle_grid is not None:
                search_radius = model.particle_max_radius * 2.0 + model.particle_cohesion
                with wp.ScopedDevice(model.device):
                    model.particle_grid.build(state_in.particle_q, radius=search_radius)
            eval_particle_contact_forces(model, particle_state, particle_f, dt)

            # triangle/triangle contacts
            if self.enable_tri_contact:
                eval_triangle_contact_forces(model, particle_state, particle_f)

            # body contacts
            eval_body_contact_forces(
                model, state_in, contacts, dt, body_f_out=body_f, deterministic=self._gather_contact_wrenches
            )

            # particle shape contact
            eval_particle_body_contact_forces(model, particle_state, contacts, particle_f, body_f, dt)

            self.integrate_particles(model, state_in, state_out, dt, control=control, particle_f=particle_f)
            self.integrate_bodies(model, state_in, state_out, dt, self.angular_damping, body_f=body_f)

            if self._has_winding_joints:
                wp.launch(
                    kernels_body.update_revolute_coordinates,
                    dim=model.joint_count,
                    inputs=[
                        state_out.body_q,
                        state_out.body_qd,
                        model.joint_type,
                        model.joint_dof_dim,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_X_p,
                        model.joint_X_c,
                        model.joint_axis,
                        model.joint_q_start,
                        model.joint_qd_start,
                        state_in.joint_q,
                    ],
                    outputs=[state_out.joint_q, state_out.joint_qd],
                    device=model.device,
                )
