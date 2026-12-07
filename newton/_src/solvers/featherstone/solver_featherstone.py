# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warp as wp

from ...core.types import override
from ...sim import BodyFlags, Contacts, Control, JointType, Model, ModelFlags, State
from ...sim.joint_mimic import eval_joint_mimic, has_supported_joint_mimics
from ..coupled.interface import CouplingInterface
from ..semi_implicit import kernels_contact, kernels_muscle, kernels_particle
from ..semi_implicit.kernels_contact import (
    eval_body_contact_forces,
    eval_particle_body_contact_forces,
    eval_particle_contact_forces,
)
from ..semi_implicit.kernels_muscle import (
    eval_muscle_forces,
)
from ..semi_implicit.kernels_particle import (
    eval_bending_forces,
    eval_spring_forces,
    eval_tetrahedra_forces,
    eval_triangle_forces,
)
from ..solver import SolverBase, warn_unsupported_friction_modes
from . import kernels
from .kernels import (
    apply_kinematic_armature,
    compute_body_parent_f,
    compute_com_transforms,
    compute_spatial_inertia,
    convert_free_distance_joint_qd_internal_to_public,
    copy_kinematic_joint_state,
    correct_free_distance_body_pose_from_world_twist,
    create_inertia_matrix_cholesky_kernel,
    create_inertia_matrix_kernel,
    eval_dense_cholesky_batched,
    eval_dense_gemm_batched,
    eval_dense_solve_batched,
    eval_fk_with_velocity_conversion,
    eval_fk_with_velocity_conversion_from_joint_starts,
    eval_rigid_fk,
    eval_rigid_id,
    eval_rigid_inertia_cholesky,
    eval_rigid_jacobian,
    eval_rigid_mass,
    eval_rigid_tau,
    expand_mimic_accelerations,
    integrate_generalized_joints,
    prepare_free_distance_joint_inputs,
    reconstruct_free_distance_joint_q_from_body_pose,
    reduce_mimic_forces,
    reduce_mimic_inertia,
    zero_kinematic_body_forces,
    zero_kinematic_joint_qdd,
)

# armature substituted for kinematic joints so the solve leaves them unaccelerated
_KINEMATIC_ARMATURE = 1.0e10


def _group_view(array: wp.array, start: int, shape: tuple[int, int, int]) -> wp.array:
    """View a contiguous size group of a flat matrix array as a batched 3D array."""
    start = int(start)
    return array[start : start + int(np.prod(shape))].reshape(shape)


def _has_parent_outside_articulation(model: Model) -> bool:
    """Whether a joint of an articulation has a parent body that is not the child of a joint of the same articulation."""
    if not model.articulation_count:
        return False
    articulation_start = model.articulation_start.numpy()[: model.articulation_count]
    articulation_end = model.articulation_end.numpy()[: model.articulation_count]
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    body_articulation = np.full(model.body_count, -1, dtype=np.int64)
    joint_articulation = np.full(model.joint_count, -1, dtype=np.int64)
    for articulation, (start, end) in enumerate(zip(articulation_start, articulation_end, strict=True)):
        joint_articulation[start:end] = articulation
        body_articulation[joint_child[start:end]] = articulation
    articulated = (joint_articulation >= 0) & (joint_parent >= 0)
    return bool(np.any(body_articulation[joint_parent[articulated]] != joint_articulation[articulated]))


class SolverFeatherstone(SolverBase, CouplingInterface):
    """A semi-implicit integrator using symplectic Euler that operates
    on reduced (also called generalized) coordinates to simulate articulated rigid body dynamics
    based on Featherstone's composite rigid body algorithm (CRBA).

    See: Featherstone, Roy. Rigid Body Dynamics Algorithms. Springer US, 2014.

    Instead of maximal coordinates :attr:`~newton.State.body_q` (rigid body positions) and :attr:`~newton.State.body_qd`
    (rigid body velocities) as is the case in :class:`~newton.solvers.SolverSemiImplicit` and :class:`~newton.solvers.SolverXPBD`,
    :class:`~newton.solvers.SolverFeatherstone` uses :attr:`~newton.State.joint_q` and :attr:`~newton.State.joint_qd` to represent
    the positions and velocities of joints without allowing any redundant degrees of freedom.

    After constructing :class:`~newton.Model` and :class:`~newton.State` objects this time-integrator
    may be used to advance the simulation state forward in time.

    Note:
        Unlike :class:`~newton.solvers.SolverSemiImplicit` and :class:`~newton.solvers.SolverXPBD`, :class:`~newton.solvers.SolverFeatherstone`
        does not simulate rigid bodies with nonzero mass as floating bodies if they are not connected through any joints.
        Floating-base systems require an explicit free joint with which the body is connected to the world,
        see :meth:`newton.ModelBuilder.add_joint_free`.

    Semi-implicit time integration is a variational integrator that
    preserves energy, however it not unconditionally stable, and requires a time-step
    small enough to support the required stiffness and damping forces.

    See: https://en.wikipedia.org/wiki/Semi-implicit_Euler_method

    This solver uses the routines from :class:`~newton.solvers.SolverSemiImplicit` to simulate particles, cloth, and soft bodies.

    Joint limitations:
        - Supported joint types: PRISMATIC, REVOLUTE, BALL, FIXED, FREE, DISTANCE (treated as FREE), D6.
          ROD joints are not supported.
        - :attr:`~newton.Model.joint_armature`, :attr:`~newton.Model.joint_limit_ke`/:attr:`~newton.Model.joint_limit_kd`,
          :attr:`~newton.Model.joint_target_ke`/:attr:`~newton.Model.joint_target_kd`, and :attr:`~newton.Control.joint_f`
          are supported.
        - Position/velocity target tracking (:attr:`~newton.Control.joint_target_q`/
          :attr:`~newton.Control.joint_target_qd`) is applied only to PRISMATIC, REVOLUTE,
          and D6 joints. For BALL, FREE, and DISTANCE joints the target arrays are read
          but no drive force is applied.
        - :attr:`~newton.Model.joint_friction`, :attr:`~newton.Model.joint_effort_limit`,
          :attr:`~newton.Model.joint_velocity_limit`, :attr:`~newton.Model.joint_enabled`,
          and :attr:`~newton.Model.joint_target_mode` are not supported.
        - Joint-owned mimic relationships are supported for PRISMATIC, REVOLUTE, and D6 joints.
          Equality constraints are not supported.

        See :ref:`Joint feature support` for the full comparison across solvers.

    Solver observables:
        :attr:`~newton.solvers.SolverBase.Observables.body_parent_f` is populated when
        :attr:`~newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F` is requested
        from :meth:`~newton.solvers.SolverBase.observables`. The reported wrench is
        the per-body net spatial force from the RNEA backward pass
        translated to the body's COM (linear ``[N]`` first, torque ``[N·m]``
        in world frame at the COM), matching the wrench-transmitted-through-
        the-inbound-joint convention used by :class:`~newton.solvers.SolverMuJoCo`'s
        ``cfrc_int``. In equilibrium this reaction counters all forces acting
        on the body's subtree (gravity, contacts, ``State.body_f``, and the
        net effect of :attr:`~newton.Control.joint_f`) by Newton's third law.

        Free-floating roots (bodies whose only inbound joint is FREE) are
        not special-cased: the same RNEA sum is written, which for such
        bodies is the residual force balance from the recursion (e.g.
        contacts vs. gravity in equilibrium, or the gyroscopic
        ``v x* (I*v)`` term during tumbling) rather than a true joint
        reaction. Treat it as a diagnostic in that case.

    Mimic reduction requires every mimic follower and reference to belong to
    the same assigned articulation. Models with standalone or mixed-membership
    mimic pairs may be used with maximal-coordinate solvers instead.

    Example
    -------

    .. code-block:: python

        solver = newton.solvers.SolverFeatherstone(model)

        # simulation loop
        for i in range(100):
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in

    """

    SUPPORTED_OBSERVABLES = frozenset({SolverBase.ObservableKind.BODY_PARENT_F})

    def __init__(
        self,
        model: Model,
        *,
        angular_damping: float = 0.05,
        update_mass_matrix_interval: int = 1,
        use_tile_gemm: bool = False,
        fuse_cholesky: bool = True,
        deterministic: wp.DeterministicMode | None = None,
    ):
        """
        Args:
            model: The model to be simulated.
            angular_damping: Angular damping factor. Defaults to 0.05.
            update_mass_matrix_interval: How often to update the mass matrix (every n-th time the :meth:`step` function gets called). The update is also forced on the next step after :meth:`notify_model_changed` reports body, joint DOF or inertial changes. Both decisions are made on the host when :meth:`step` runs, so a captured CUDA graph replays the choice made at capture time; use an interval of 1 or recapture after such a notification. Defaults to 1.
            use_tile_gemm: Whether to use operators from Warp's Tile API to solve for joint accelerations. A kernel is compiled per distinct articulation size. Defaults to False.
            fuse_cholesky: Whether to fuse the Cholesky decomposition into the inertia matrix evaluation kernel when using the Tile API. Only used if `use_tile_gemm` is true. Defaults to True.
            deterministic: Opt-in determinism for this solver's atomic-emitting
                kernel modules. Pass a :class:`warp.DeterministicMode`, or
                ``None`` (default) to inherit the current
                ``wp.config.deterministic`` mode.

        Raises:
            ValueError: If ``model`` contains a :attr:`~newton.JointType.ROD`
                joint, or active mimic reduction contains a pair outside the
                same assigned articulation.
        """
        if model._has_rod_joints and JointType.ROD in model.joint_type.numpy():  # pyright: ignore[reportPrivateUsage]
            raise ValueError("SolverFeatherstone does not support JointType.ROD joints.")

        super().__init__(model)
        warn_unsupported_friction_modes(model, "SolverFeatherstone")
        self._has_joint_mimics = has_supported_joint_mimics(model, "SolverFeatherstone")
        # ``eval_rigid_tau`` can clear the descendant-wrench accumulator of the children of its own
        # joints. A joint whose parent body is not one of them (an articulation attached to a body
        # outside it) accumulates into an entry that this articulation does not clear, and that
        # another articulation's thread could clear after the accumulation: for such models the
        # solver keeps the per-step clear of the whole array and the kernel clears nothing.
        self._body_ft_s_needs_clear = _has_parent_outside_articulation(model)
        if self._has_joint_mimics:
            mimic_joints = model.joint_mimic_joint.numpy()
            articulations = model.joint_articulation.numpy()
            followers = np.flatnonzero(mimic_joints >= 0)
            references = mimic_joints[followers]
            invalid = np.flatnonzero(
                (articulations[followers] < 0) | (articulations[followers] != articulations[references])
            )
            if len(invalid) > 0:
                idx = int(invalid[0])
                follower = int(followers[idx])
                reference = int(references[idx])
                raise ValueError(
                    "SolverFeatherstone requires mimic joints to belong to the same articulation. "
                    f"Follower joint {follower} belongs to articulation {articulations[follower]}; "
                    f"reference joint {reference} belongs to articulation {articulations[reference]}."
                )
            # Invert the fixed mimic topology, including each independent joint
            # as its own source. Keep source order stable for deterministic sums.
            destinations = np.where(mimic_joints >= 0, mimic_joints, np.arange(model.joint_count))
            source_joints = np.argsort(destinations, kind="stable")
            source_start = np.concatenate(([0], np.cumsum(np.bincount(destinations, minlength=model.joint_count))))
            self._mimic_source_start = wp.array(source_start, dtype=int, device=model.device)
            self._mimic_source_joint = wp.array(source_joints, dtype=int, device=model.device)
            self._mimic_dof_joint = wp.array(
                np.repeat(np.arange(model.joint_count), np.diff(model.joint_qd_start.numpy())),
                dtype=int,
                device=model.device,
            )
        effective_deterministic = deterministic if deterministic is not None else wp.config.deterministic
        if model.joint_count > 0:
            self._set_module_options(
                {
                    "deterministic": effective_deterministic,
                    "deterministic_max_records": 0,
                },
                module=kernels,
            )

        borrowed_modules = []
        has_shape_contacts = getattr(model, "shape_count", 0) > 0 and (model.body_count > 0 or model.particle_count > 0)
        if has_shape_contacts:
            borrowed_modules.append(kernels_contact)
        if getattr(model, "muscle_count", 0) > 0:
            borrowed_modules.append(kernels_muscle)
        if model.particle_count > 0:
            borrowed_modules.append(kernels_particle)
        borrowed_options = {"deterministic": effective_deterministic, "deterministic_max_records": 0}
        for module in borrowed_modules:
            self._set_module_options(borrowed_options, module=module)
        # Gather contact wrenches per body instead of recording them as deterministic atomics.
        self._gather_contact_wrenches = effective_deterministic != wp.DeterministicMode.NOT_GUARANTEED

        self.angular_damping = angular_damping
        self.update_mass_matrix_interval = update_mass_matrix_interval
        self.use_tile_gemm = use_tile_gemm
        self.fuse_cholesky = fuse_cholesky

        self._step = 0
        self._mass_matrix_dirty = False
        # state (or the solver itself) whose system matrices the solve reads;
        # updated every time the mass-matrix chain runs
        self._mass_scratch_holder = self

        self._update_kinematic_state()
        # armature the latest mass-matrix factorization used (see _effective_armature)
        self._mass_scratch_armature = self.joint_armature_effective

        self._compute_articulation_indices(model)
        self._allocate_model_aux_vars(model)
        # Total particle forces for non-differentiable steps; allocated here so graph capture never allocates it.
        self._particle_f_work = (
            wp.empty((model.particle_count,), dtype=wp.vec3, device=model.device) if model.particle_count else None
        )

        if self.use_tile_gemm and model.joint_count:
            if self.fuse_cholesky and not self._has_joint_mimics:
                create_kernel = create_inertia_matrix_cholesky_kernel
            else:
                create_kernel = create_inertia_matrix_kernel
            self._tile_kernels_by_size = {size: create_kernel(*size) for size in self._group_to_art}

    def _update_kinematic_state(self):
        """Recompute cached solver flags and effective joint armature."""
        model = self.model
        self.has_kinematic_bodies = False
        self.has_kinematic_joints = False
        self.descendant_free_distance_joint_indices = None
        self.descendant_free_distance_articulation_indices = None
        self.descendant_free_distance_refresh_joint_starts = None
        self.joint_armature_effective = model.joint_armature
        # per-DOF flag (1 = kinematic) for the differentiable armature substitution
        self._kinematic_dof_mask = None

        body_flags = None
        kinematic_mask = None
        if model.body_count:
            body_flags = model.body_flags.numpy()
            kinematic_mask = (body_flags & int(BodyFlags.KINEMATIC)) != 0

        if model.joint_count:
            joint_type = model.joint_type.numpy()
            joint_parent = model.joint_parent.numpy()
            joint_child = model.joint_child.numpy()
            descendant_free_distance_mask = (
                (joint_type == int(JointType.FREE)) | (joint_type == int(JointType.DISTANCE))
            ) & (joint_parent >= 0)
            if kinematic_mask is not None:
                descendant_free_distance_mask &= ~kinematic_mask[joint_child]
            if np.any(descendant_free_distance_mask):
                joint_indices = np.flatnonzero(descendant_free_distance_mask)
                self.descendant_free_distance_joint_indices = wp.array(
                    joint_indices,
                    dtype=wp.int32,
                    device=model.device,
                )
                articulation_start = model.articulation_start.numpy()
                articulation_end = model.articulation_end.numpy()
                articulation_indices = []
                refresh_joint_starts = []
                for articulation in range(model.articulation_count):
                    joint_start = articulation_start[articulation]
                    joint_end = articulation_end[articulation]
                    descendant_joint_offsets = np.flatnonzero(descendant_free_distance_mask[joint_start:joint_end])
                    if descendant_joint_offsets.size == 0:
                        continue
                    articulation_indices.append(articulation)
                    refresh_joint_starts.append(joint_start + int(descendant_joint_offsets[0]))
                if articulation_indices:
                    self.descendant_free_distance_articulation_indices = wp.array(
                        articulation_indices,
                        dtype=wp.int32,
                        device=model.device,
                    )
                    self.descendant_free_distance_refresh_joint_starts = wp.array(
                        refresh_joint_starts,
                        dtype=wp.int32,
                        device=model.device,
                    )

        if model.body_count:
            self.has_kinematic_bodies = bool(np.any(kinematic_mask))
            if model.joint_count and self.has_kinematic_bodies:
                joint_qd_start = model.joint_qd_start.numpy()
                joint_armature = model.joint_armature.numpy().copy()
                kinematic_dof = np.zeros(model.joint_dof_count, dtype=np.int32)
                for joint_idx in range(model.joint_count):
                    if not kinematic_mask[joint_child[joint_idx]]:
                        continue
                    self.has_kinematic_joints = True
                    dof_start = int(joint_qd_start[joint_idx])
                    dof_end = int(joint_qd_start[joint_idx + 1])
                    joint_armature[dof_start:dof_end] = _KINEMATIC_ARMATURE
                    kinematic_dof[dof_start:dof_end] = 1
                if self.has_kinematic_joints:
                    # detached copy for the non-differentiable path; the
                    # differentiable path rebuilds it per step (see _effective_armature)
                    self.joint_armature_effective = wp.array(joint_armature, dtype=float, device=model.device)
                    self._kinematic_dof_mask = wp.array(kinematic_dof, dtype=wp.int32, device=model.device)

    def _effective_armature(self, target):
        """Return the armature array the mass-matrix chain factors with this step.

        Kinematic joints get a huge armature. The detached
        ``joint_armature_effective`` copy would cut the gradient of
        ``Model.joint_armature`` for every DOF, so on the differentiable path
        (``target`` is the step's output state) the substitution is a taped
        launch into a per-state array, which passes the gradient through for
        dynamic DOFs.
        """
        if self._kinematic_dof_mask is None or target is self:
            return self.joint_armature_effective
        out = getattr(target, "_joint_armature_effective", None)
        if out is None:
            out = wp.empty_like(self.model.joint_armature, requires_grad=True)
            target._joint_armature_effective = out
        wp.launch(
            apply_kinematic_armature,
            dim=self.model.joint_dof_count,
            inputs=[self.model.joint_armature, self._kinematic_dof_mask, _KINEMATIC_ARMATURE],
            outputs=[out],
            device=self.model.device,
        )
        return out

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        self._apply_module_options()
        if flags & (
            ModelFlags.BODY_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        ):
            self._update_kinematic_state()
            self._mass_matrix_dirty = True
        if flags & ModelFlags.BODY_INERTIAL_PROPERTIES and self.model.body_count:
            # Re-derive the buffers baked from body_mass/body_inertia/body_com so runtime mass
            # randomization reaches the mass matrix and the COM velocity transforms.
            self._update_body_inertial_buffers()
            self._mass_matrix_dirty = True

    @override
    def _non_graphable_model_flags(self) -> int:
        # The kinematic-state refresh reads joint and body data on the host and reallocates buffers.
        return int(
            ModelFlags.BODY_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES | ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES
        )

    def _compute_articulation_indices(self, model):
        # calculate total size and offsets of Jacobian and mass matrices for entire system
        if model.joint_count:
            articulation_start = model.articulation_start.numpy()[: model.articulation_count]
            articulation_end = model.articulation_end.numpy()
            joint_q_start = model.joint_q_start.numpy()
            joint_qd_start = model.joint_qd_start.numpy()

            joint_count = (articulation_end - articulation_start).astype(np.int64)
            dof_start = joint_qd_start[articulation_start]
            dof_count = joint_qd_start[articulation_end] - dof_start

            # Store equally sized articulations contiguously so the tile kernels can view each size group as a
            # batched 3D array.
            order = np.lexsort((dof_count, joint_count))

            def offsets(sizes):
                start = np.empty_like(sizes)
                start[order] = np.cumsum(sizes[order]) - sizes[order]
                return wp.array(start, dtype=wp.int32, device=model.device), int(sizes.sum()), start

            # matrix offsets for batched gemm
            self.articulation_J_start, self.J_size, J_start_host = offsets(6 * joint_count * dof_count)
            self.articulation_M_start, self.M_size, M_start_host = offsets(36 * joint_count * joint_count)
            self.articulation_H_start, self.H_size, H_start_host = offsets(dof_count * dof_count)

            group_to_art = {}
            for art in order:
                if dof_count[art] > 0:
                    group_to_art.setdefault((int(joint_count[art]), int(dof_count[art])), []).append(art)
            self._group_to_art = {
                size: wp.array(arts, dtype=wp.int32, device=model.device) for size, arts in group_to_art.items()
            }
            # host copy of each size group's J/M/H offsets and batch size, so
            # per-state allocations need no device syncs
            self._tile_group_meta = {
                size: (
                    int(J_start_host[arts[0]]),
                    int(M_start_host[arts[0]]),
                    int(H_start_host[arts[0]]),
                    len(arts),
                )
                for size, arts in group_to_art.items()
            }

            self.articulation_M_rows = wp.array(6 * joint_count, dtype=wp.int32, device=model.device)
            self.articulation_H_rows = wp.array(dof_count, dtype=wp.int32, device=model.device)
            self.articulation_J_rows = wp.array(6 * joint_count, dtype=wp.int32, device=model.device)
            self.articulation_J_cols = wp.array(dof_count, dtype=wp.int32, device=model.device)

            self.articulation_dof_start = wp.array(dof_start, dtype=wp.int32, device=model.device)
            self.articulation_coord_start = wp.array(
                joint_q_start[articulation_start], dtype=wp.int32, device=model.device
            )

    def _allocate_system_matrices(self, target, requires_grad):
        """Allocate the per-step system matrices (J, M, P, H, L, H_mimic) plus
        the tile-gemm per-size views on ``target``.

        ``target`` is the step's output state on the differentiable path and
        the solver itself otherwise, so every tape step keeps its own scratch:
        solver-owned matrices would alias across the steps of one gradient
        tape (earlier steps' adjoints would read later steps' rewritten
        values, and later steps' covector deposits would be consumed again).
        This requires a distinct output state for every recorded step, as
        for the rest of the per-state data: reusing output states across the
        steps of one tape (ping-pong) overwrites the matrices that earlier
        steps' adjoints read and gives wrong gradients.

        Memory: each gradient-recording step owns its own J/M/P/H/L (plus
        H_mimic when mimics exist) in both primal and adjoint storage -
        roughly 2 x 4 B x (size of J + M + P + H + L) per world per recorded
        step. On ANYmal-D's single 13-joint articulation (J 1404 + M 6084 +
        P 1404 + H 324 + L 324 floats) that is ~76 KB per world per step, so
        a 1601-step tape for one world holds ~120 MB of solver scratch.

        The per-size views alias the flat arrays and serve the
        ``use_tile_gemm`` path.
        """
        model = self.model
        target.J = wp.zeros((self.J_size,), dtype=wp.float32, device=model.device, requires_grad=requires_grad)
        target.M = wp.zeros((self.M_size,), dtype=wp.float32, device=model.device, requires_grad=requires_grad)
        target.P = wp.empty_like(target.J, requires_grad=requires_grad)
        target.H = wp.empty((self.H_size,), dtype=wp.float32, device=model.device, requires_grad=requires_grad)
        # zero since only the lower triangle is set which can trigger NaN detection
        target.L = wp.zeros_like(target.H)
        target.H_mimic = wp.zeros_like(target.H) if self._has_joint_mimics else None

        if self.use_tile_gemm:
            target._J_by_size, target._M_by_size, target._H_by_size, target._L_by_size = {}, {}, {}, {}
            for size, (j_start, m_start, h_start, n) in self._tile_group_meta.items():
                joint_count, dof_count = size
                target._J_by_size[size] = _group_view(target.J, j_start, (n, 6 * joint_count, dof_count))
                target._M_by_size[size] = _group_view(target.M, m_start, (n, 6 * joint_count, 6 * joint_count))
                target._H_by_size[size] = _group_view(target.H, h_start, (n, dof_count, dof_count))
                target._L_by_size[size] = _group_view(target.L, h_start, (n, dof_count, dof_count))

    def _allocate_model_aux_vars(self, model):
        # allocate mass, Jacobian matrices, and other auxiliary variables pertaining to the model
        if model.joint_count:
            # solver-owned system matrices, used by the requires_grad=False path
            self._allocate_system_matrices(self, model.requires_grad)
            if self._has_joint_mimics:
                self.joint_armature_zero = wp.zeros_like(model.joint_armature)
            else:
                self.joint_armature_zero = None

        if model.body_count:
            self.body_I_m = wp.empty(
                (model.body_count,), dtype=wp.spatial_matrix, device=model.device, requires_grad=model.requires_grad
            )
            self.body_X_com = wp.empty(
                (model.body_count,), dtype=wp.transform, device=model.device, requires_grad=model.requires_grad
            )
            self._update_body_inertial_buffers()

    def _update_body_inertial_buffers(self):
        # derive the spatial inertia and COM transform buffers from body_mass/body_inertia/body_com in place
        model = self.model
        wp.launch(
            compute_spatial_inertia,
            model.body_count,
            inputs=[model.body_inertia, model.body_mass],
            outputs=[self.body_I_m],
            device=model.device,
        )
        wp.launch(
            compute_com_transforms,
            model.body_count,
            inputs=[model.body_com],
            outputs=[self.body_X_com],
            device=model.device,
        )

    def _allocate_state_aux_vars(self, model, target, requires_grad):
        # allocate auxiliary variables that vary with state
        if model.body_count:
            # joints
            # Generalized joint accelerations solved from H * qdd = tau.
            target.joint_qdd = wp.zeros_like(model.joint_qd, requires_grad=requires_grad)
            # Net generalized joint forces after targets, limits, controls, and the RNEA pass.
            target.joint_tau = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            target.joint_tau_mimic = (
                wp.zeros_like(model.joint_qd, requires_grad=requires_grad) if self._has_joint_mimics else None
            )
            if requires_grad:
                # used in the custom grad implementation of eval_dense_solve_batched
                target.joint_solve_tmp = wp.zeros_like(model.joint_qd, requires_grad=True)
            else:
                target.joint_solve_tmp = None
            # Public FREE/DISTANCE qd converted to Featherstone's internal anchor-velocity basis.
            target.joint_qd_internal_in = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            # Internal joint velocity result before converting FREE/DISTANCE qd back to public COM velocity.
            target.joint_qd_internal_out = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            # Public joint_f with FREE/DISTANCE wrenches removed; those are routed through body_f_ext.
            target.joint_f_internal = wp.empty_like(model.joint_qd, requires_grad=requires_grad)
            # Joint motion subspace columns expressed in the internal Featherstone solve frame.
            target.joint_S_s = wp.empty(
                (model.joint_dof_count,),
                dtype=wp.spatial_vector,
                device=model.device,
                requires_grad=requires_grad,
            )

            # derived rigid body data (maximal coordinates)
            # Previous public body poses used when step-in-place refreshes descendant FREE/DISTANCE joints.
            target._featherstone_body_q_prev = wp.empty_like(model.body_q, requires_grad=requires_grad)
            # FK body twists in the public COM/world-coordinate convention.
            target.body_qd_fk = wp.empty_like(model.body_qd, requires_grad=requires_grad)
            # Body COM poses in world coordinates for frame shifts back to public wrenches.
            target.body_q_com = wp.empty_like(model.body_q, requires_grad=requires_grad)
            # Per-body origin of the internal solve frame; floating roots use root COM to avoid large moment arms.
            target.body_solve_origin = wp.zeros(
                (model.body_count,), dtype=wp.vec3, device=model.device, requires_grad=requires_grad
            )
            # Body spatial inertia expressed about body_solve_origin with world-aligned axes.
            target.body_I_s = wp.empty(
                (model.body_count,), dtype=wp.spatial_matrix, device=model.device, requires_grad=requires_grad
            )
            # Body spatial velocity expressed in the internal solve frame.
            target.body_v_s = wp.empty(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # Body spatial acceleration/bias recurrence value expressed in the internal solve frame.
            target.body_a_s = wp.empty(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # Per-body inertial bias minus gravity wrench in the internal solve frame.
            target.body_f_s = wp.zeros(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # external/contact wrenches in the public COM/world convention;
            # eval_rigid_tau reads but never modifies it
            target.body_f_ext = wp.empty(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )
            # Accumulated descendant-subtree wrenches during the RNEA backward pass.
            target.body_ft_s = wp.zeros(
                (model.body_count,), dtype=wp.spatial_vector, device=model.device, requires_grad=requires_grad
            )

        if model.joint_count and target is not self:
            # Per-state scratch so each tape step keeps its own system
            # matrices (solver-owned ones would alias across tape steps); the
            # requires_grad=False path reuses the solver-owned matrices.
            self._allocate_system_matrices(target, requires_grad)
            if self._kinematic_dof_mask is not None:
                target._joint_armature_effective = wp.empty_like(model.joint_armature, requires_grad=requires_grad)

        # mark the target augmented so step() allocates only once per target
        target._featherstone_augmented = True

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
        self._apply_module_options()
        self.validate_observables(observables)
        self._require_unreduced_contacts(contacts)
        requires_grad = state_in.requires_grad
        step_in_place = state_in is state_out

        # optionally create dynamical auxiliary variables
        if requires_grad:
            state_aug = state_out
        else:
            state_aug = self

        model = self.model
        body_parent_f = (
            observables.body_parent_f
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F)
            else None
        )
        descendant_body_q_prev = state_in.body_q

        if not getattr(state_aug, "_featherstone_augmented", False):
            self._allocate_state_aux_vars(model, state_aug, requires_grad)
        if control is None:
            control = model.control(clone_variables=False)

        with wp.ScopedTimer("simulate", False):
            if model.joint_count:
                if self._has_joint_mimics:
                    wp.launch(
                        kernel=eval_joint_mimic,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_mimic_joint,
                            model.joint_mimic_coeffs,
                            model.joint_q_start,
                            model.joint_qd_start,
                        ],
                        outputs=[state_in.joint_q, state_in.joint_qd],
                        device=model.device,
                    )

                # Keep articulated body poses current before any body/world-frame
                # force accumulation. Generalized-coordinate callers should not
                # need an explicit pre-step eval_fk() for FREE/DISTANCE wrenches.
                wp.launch(
                    eval_rigid_fk,
                    dim=model.articulation_count,
                    inputs=[
                        model.articulation_start,
                        model.articulation_end,
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        state_in.joint_q,
                        model.joint_X_p,
                        model.joint_X_c,
                        self.body_X_com,
                        model.joint_axis,
                        model.joint_dof_dim,
                    ],
                    outputs=[state_in.body_q, state_aug.body_q_com],
                    device=model.device,
                )
                if step_in_place and self.descendant_free_distance_joint_indices is not None:
                    wp.copy(state_aug._featherstone_body_q_prev, state_in.body_q)
                    descendant_body_q_prev = state_aug._featherstone_body_q_prev

            particle_f = None
            body_f = None

            if state_in.particle_count and model.particle_count:
                # State.particle_f is a read-only input; elastic and contact forces are added to this copy.
                # Differentiable steps use a new buffer that the tape keeps alive for the adjoint.
                particle_f = None if requires_grad else self._particle_f_work
                if particle_f is None or particle_f.shape[0] != model.particle_count:
                    particle_f = wp.empty(
                        (model.particle_count,), dtype=wp.vec3, device=model.device, requires_grad=requires_grad
                    )
                    if not requires_grad:
                        self._particle_f_work = particle_f
                wp.copy(particle_f, state_in.particle_f, count=model.particle_count)

            if state_in.body_count:
                body_f = state_aug.body_f_ext
                wp.copy(body_f, state_in.body_f)
                if model.joint_count:
                    # One launch per joint: FREE/DISTANCE wrenches into body_f, and the public joint
                    # velocities and forces into the internal convention (inputs of the articulation
                    # pass below; nothing in between writes what they read).
                    wp.launch(
                        prepare_free_distance_joint_inputs,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_type,
                            model.joint_parent,
                            model.joint_child,
                            model.joint_qd_start,
                            model.joint_X_p,
                            state_in.body_q,
                            model.body_com,
                            state_in.joint_qd,
                            control.joint_f,
                        ],
                        outputs=[body_f, state_aug.joint_qd_internal_in, state_aug.joint_f_internal],
                        device=model.device,
                    )

            if particle_f is not None:
                # damped springs
                eval_spring_forces(model, state_in, particle_f)

                # triangle elastic and lift/drag forces
                eval_triangle_forces(model, state_in, control, particle_f)

                # triangle bending
                eval_bending_forces(model, state_in, particle_f)

                # tetrahedral FEM
                eval_tetrahedra_forces(model, state_in, control, particle_f)

                # particle-particle interactions
                eval_particle_contact_forces(model, state_in, particle_f)

                # particle shape contact for non-articulated models; articulated models run this after ID
                # so contacts see the freshly reconstructed public COM twist.
                if not model.joint_count:
                    eval_particle_body_contact_forces(model, state_in, contacts, particle_f, body_f)

            # muscles
            if False:
                eval_muscle_forces(model, state_in, control, body_f)

            # ----------------------------
            # articulations

            if model.joint_count:
                # print("body_X_sc:")
                # print(state_in.body_q.numpy())

                # Evaluate solve-frame Featherstone scratch data. Only internal spatial quantities
                # use ``body_solve_origin``; public state twists and wrenches keep their COM/world contract.
                # ``body_f_s`` needs no clear: the pass writes the entry of every articulated body, and
                # the entries of other bodies keep the zero they were allocated with.
                wp.launch(
                    eval_rigid_id,
                    dim=model.articulation_count,
                    inputs=[
                        None,  # articulation_mask: solver runs on all articulations
                        model.articulation_start,
                        model.articulation_end,
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        state_in.joint_q,
                        state_aug.joint_qd_internal_in,
                        None,  # joint_qdd
                        model.joint_axis,
                        model.joint_dof_dim,
                        self.body_I_m,
                        state_in.body_q,
                        state_aug.body_q_com,
                        model.joint_X_p,
                        model.body_world,
                        model.gravity,
                    ],
                    outputs=[
                        state_aug.body_qd_fk,
                        state_aug.joint_S_s,
                        state_aug.body_solve_origin,
                        state_aug.body_I_s,
                        state_aug.body_v_s,
                        state_aug.body_f_s,
                        state_aug.body_a_s,
                    ],
                    device=model.device,
                )

                if particle_f is not None:
                    eval_particle_body_contact_forces(
                        model,
                        state_in,
                        contacts,
                        particle_f,
                        body_f,
                        body_q=state_in.body_q,
                        body_qd=state_aug.body_qd_fk,
                    )

                eval_body_contact_forces(
                    model,
                    state_in,
                    contacts,
                    body_f_out=body_f,
                    body_qd=state_aug.body_qd_fk,
                    deterministic=self._gather_contact_wrenches,
                )

                if self.has_kinematic_bodies and body_f is not None:
                    wp.launch(
                        zero_kinematic_body_forces,
                        dim=model.body_count,
                        inputs=[model.body_flags],
                        outputs=[body_f],
                        device=model.device,
                    )

                # ``body_parent_f`` is populated below from the RNEA
                # backward-pass spatial forces. Zero it unconditionally so
                # bodies that are not the child of any joint (or models
                # without articulations) report a deterministic zero rather
                # than stale buffer contents.
                if body_parent_f is not None:
                    body_parent_f.zero_()

                if model.articulation_count:
                    # evaluate joint torques (the kernel clears its ``body_ft_s`` accumulator itself,
                    # unless a joint accumulates into a body outside its articulation: the array is
                    # then zeroed here and the kernel leaves it alone)
                    if self._body_ft_s_needs_clear:
                        state_aug.body_ft_s.zero_()
                    wp.launch(
                        eval_rigid_tau,
                        dim=model.articulation_count,
                        inputs=[
                            None,  # articulation_mask: solver runs on all articulations
                            model.articulation_start,
                            model.articulation_end,
                            model.joint_type,
                            model.joint_parent,
                            model.joint_child,
                            model.joint_q_start,
                            model.joint_qd_start,
                            model.joint_target_q_start,
                            model.joint_dof_dim,
                            control.joint_target_q,
                            control.joint_target_qd,
                            state_in.joint_q,
                            state_aug.joint_qd_internal_in,
                            state_aug.joint_f_internal,
                            model.joint_target_ke,
                            model.joint_target_kd,
                            model.joint_limit_lower,
                            model.joint_limit_upper,
                            model.joint_limit_ke,
                            model.joint_limit_kd,
                            model.joint_damping,
                            model.joint_stiffness,
                            model.joint_rest_q,
                            state_aug.joint_S_s,
                            state_aug.body_q_com,
                            state_aug.body_solve_origin,
                            state_aug.body_f_s,
                            body_f,
                            0 if self._body_ft_s_needs_clear else 1,  # clear_body_ft_s
                        ],
                        outputs=[
                            state_aug.body_ft_s,
                            state_aug.joint_tau,
                        ],
                        device=model.device,
                    )

                    # Optionally populate ``body_parent_f`` (incoming
                    # joint wrench per body in world frame at COM) from the
                    # RNEA backward-pass spatial forces.
                    if body_parent_f is not None:
                        wp.launch(
                            compute_body_parent_f,
                            dim=model.body_count,
                            inputs=[
                                state_aug.body_q_com,
                                state_aug.body_solve_origin,
                                state_aug.body_f_s,
                                state_aug.body_ft_s,
                                body_f,
                            ],
                            outputs=[body_parent_f],
                            device=model.device,
                        )
                    # print("joint_tau:")
                    # print(state_aug.joint_tau.numpy())
                    # print("body_q:")
                    # print(state_in.body_q.numpy())
                    # print("body_qd:")
                    # print(state_in.body_qd.numpy())

                    if self._mass_matrix_dirty or self._step % self.update_mass_matrix_interval == 0:
                        armature = self._effective_armature(state_aug)

                        # Without mimics the dense path needs no intermediate launch boundary: J, M,
                        # P = M*J, H = J^T*P and the Cholesky factor of H are per-articulation work.
                        fused_dense = not self.use_tile_gemm and not self._has_joint_mimics
                        if fused_dense:
                            wp.launch(
                                eval_rigid_inertia_cholesky,
                                dim=model.articulation_count,
                                inputs=[
                                    model.articulation_start,
                                    model.articulation_end,
                                    self.articulation_J_start,
                                    self.articulation_M_start,
                                    self.articulation_H_start,
                                    self.articulation_dof_start,
                                    self.articulation_M_rows,
                                    self.articulation_J_rows,
                                    self.articulation_J_cols,
                                    model.joint_ancestor,
                                    model.joint_qd_start,
                                    state_aug.joint_S_s,
                                    state_aug.body_I_s,
                                    armature,
                                ],
                                outputs=[state_aug.J, state_aug.M, state_aug.P, state_aug.H, state_aug.L],
                                device=model.device,
                            )
                        else:
                            # build J
                            wp.launch(
                                eval_rigid_jacobian,
                                dim=model.articulation_count,
                                inputs=[
                                    model.articulation_start,
                                    model.articulation_end,
                                    self.articulation_J_start,
                                    model.joint_ancestor,
                                    model.joint_qd_start,
                                    state_aug.joint_S_s,
                                ],
                                outputs=[state_aug.J],
                                device=model.device,
                            )

                            # build M
                            wp.launch(
                                eval_rigid_mass,
                                dim=model.articulation_count,
                                inputs=[
                                    model.articulation_start,
                                    model.articulation_end,
                                    self.articulation_M_start,
                                    state_aug.body_I_s,
                                ],
                                outputs=[state_aug.M],
                                device=model.device,
                            )

                            if self.use_tile_gemm:
                                for size, kernel in self._tile_kernels_by_size.items():
                                    if self.fuse_cholesky and not self._has_joint_mimics:
                                        wp.launch_tiled(
                                            kernel,
                                            dim=self._group_to_art[size].shape[0],
                                            inputs=[
                                                state_aug._J_by_size[size],
                                                state_aug._M_by_size[size],
                                                self._group_to_art[size],
                                                self.articulation_dof_start,
                                                armature,
                                            ],
                                            outputs=[state_aug._H_by_size[size], state_aug._L_by_size[size]],
                                            device=model.device,
                                            block_dim=64,
                                        )
                                    else:
                                        wp.launch_tiled(
                                            kernel,
                                            dim=self._group_to_art[size].shape[0],
                                            inputs=[state_aug._J_by_size[size], state_aug._M_by_size[size]],
                                            outputs=[state_aug._H_by_size[size]],
                                            device=model.device,
                                            block_dim=256,
                                        )

                            else:
                                # form P = M*J
                                wp.launch(
                                    eval_dense_gemm_batched,
                                    dim=model.articulation_count,
                                    inputs=[
                                        self.articulation_M_rows,
                                        self.articulation_J_cols,
                                        self.articulation_J_rows,
                                        False,
                                        False,
                                        self.articulation_M_start,
                                        self.articulation_J_start,
                                        # P start is the same as J start since it has the same dims as J
                                        self.articulation_J_start,
                                        state_aug.M,
                                        state_aug.J,
                                    ],
                                    outputs=[state_aug.P],
                                    device=model.device,
                                )

                                # form H = J^T*P
                                wp.launch(
                                    eval_dense_gemm_batched,
                                    dim=model.articulation_count,
                                    inputs=[
                                        self.articulation_J_cols,
                                        self.articulation_J_cols,
                                        # P rows is the same as J rows
                                        self.articulation_J_rows,
                                        True,
                                        False,
                                        self.articulation_J_start,
                                        # P start is the same as J start since it has the same dims as J
                                        self.articulation_J_start,
                                        self.articulation_H_start,
                                        state_aug.J,
                                        state_aug.P,
                                    ],
                                    outputs=[state_aug.H],
                                    device=model.device,
                                )

                        # with mimics the factorization is of the reduced matrix: a separate launch
                        if self._has_joint_mimics or (self.use_tile_gemm and not self.fuse_cholesky):
                            solve_H = state_aug.H
                            solve_armature = armature
                            if self._has_joint_mimics:
                                wp.launch(
                                    reduce_mimic_inertia,
                                    dim=model.joint_dof_count,
                                    inputs=[
                                        model.joint_articulation,
                                        self.articulation_H_start,
                                        self.articulation_H_rows,
                                        self.articulation_dof_start,
                                        model.joint_qd_start,
                                        model.joint_mimic_coeffs,
                                        self._mimic_source_start,
                                        self._mimic_source_joint,
                                        self._mimic_dof_joint,
                                        armature,
                                        state_aug.H,
                                    ],
                                    outputs=[state_aug.H_mimic],
                                    device=model.device,
                                )
                                solve_H = state_aug.H_mimic
                                solve_armature = self.joint_armature_zero

                            # compute decomposition
                            wp.launch(
                                eval_dense_cholesky_batched,
                                dim=model.articulation_count,
                                inputs=[
                                    self.articulation_H_start,
                                    self.articulation_H_rows,
                                    self.articulation_dof_start,
                                    solve_H,
                                    solve_armature,
                                ],
                                outputs=[state_aug.L],
                                device=model.device,
                            )

                        # print("joint_target:")
                        # print(control.joint_target.numpy())
                        # print("joint_tau:")
                        # print(state_aug.joint_tau.numpy())
                        # print("H:")
                        # print(state_aug.H.numpy())
                        # print("L:")
                        # print(state_aug.L.numpy())
                        self._mass_matrix_dirty = False
                        # the solve below (and any skipped-interval step) reads the
                        # matrices this chain run produced; remember where they live
                        self._mass_scratch_holder = state_aug
                        self._mass_scratch_armature = armature

                    # solve for qdd (the solve writes every DOF of every articulation; no clear needed)
                    solve_H = self._mass_scratch_holder.H
                    # the armature the factorization used; the solve adjoint
                    # deposits its gradient here
                    solve_armature = self._mass_scratch_armature
                    solve_tau = state_aug.joint_tau
                    if self._has_joint_mimics:
                        solve_H = self._mass_scratch_holder.H_mimic
                        solve_armature = self.joint_armature_zero
                        wp.launch(
                            reduce_mimic_forces,
                            dim=model.joint_dof_count,
                            inputs=[
                                model.joint_articulation,
                                model.joint_qd_start,
                                model.joint_mimic_coeffs,
                                self._mimic_source_start,
                                self._mimic_source_joint,
                                self._mimic_dof_joint,
                                state_aug.joint_tau,
                            ],
                            outputs=[state_aug.joint_tau_mimic],
                            device=model.device,
                        )
                        solve_tau = state_aug.joint_tau_mimic

                    wp.launch(
                        eval_dense_solve_batched,
                        dim=model.articulation_count,
                        inputs=[
                            self.articulation_H_start,
                            self.articulation_H_rows,
                            self.articulation_dof_start,
                            solve_H,
                            solve_armature,
                            self.articulation_dof_start,
                            self._mass_scratch_holder.L,
                            solve_tau,
                        ],
                        outputs=[
                            state_aug.joint_qdd,
                            state_aug.joint_solve_tmp,
                        ],
                        device=model.device,
                    )

                    if self.has_kinematic_joints:
                        wp.launch(
                            zero_kinematic_joint_qdd,
                            dim=model.joint_count,
                            inputs=[model.joint_child, model.body_flags, model.joint_qd_start],
                            outputs=[state_aug.joint_qdd],
                            device=model.device,
                        )

                    if self._has_joint_mimics:
                        wp.launch(
                            expand_mimic_accelerations,
                            dim=model.joint_count,
                            inputs=[
                                model.joint_qd_start,
                                model.joint_mimic_joint,
                                model.joint_mimic_coeffs,
                            ],
                            outputs=[state_aug.joint_qdd],
                            device=model.device,
                        )
                    # print("joint_qdd:")
                    # print(state_aug.joint_qdd.numpy())
                    # print("\n\n")

            # -------------------------------------
            # integrate bodies

            if model.joint_count:
                wp.launch(
                    kernel=integrate_generalized_joints,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_q_start,
                        model.joint_qd_start,
                        model.joint_dof_dim,
                        model.joint_X_c,
                        model.body_com,
                        state_in.joint_q,
                        state_aug.joint_qd_internal_in,
                        state_aug.joint_qdd,
                        dt,
                    ],
                    outputs=[state_out.joint_q, state_aug.joint_qd_internal_out],
                    device=model.device,
                )

                if self.has_kinematic_joints:
                    wp.launch(
                        copy_kinematic_joint_state,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_child,
                            model.body_flags,
                            model.joint_q_start,
                            model.joint_qd_start,
                            state_in.joint_q,
                            state_aug.joint_qd_internal_in,
                        ],
                        outputs=[state_out.joint_q, state_aug.joint_qd_internal_out],
                        device=model.device,
                    )

                if self._has_joint_mimics:
                    wp.launch(
                        kernel=eval_joint_mimic,
                        dim=model.joint_count,
                        inputs=[
                            model.joint_mimic_joint,
                            model.joint_mimic_coeffs,
                            model.joint_q_start,
                            model.joint_qd_start,
                        ],
                        outputs=[state_out.joint_q, state_aug.joint_qd_internal_out],
                        device=model.device,
                    )

                # Reconstruct public maximal coordinates once from the updated
                # generalized state while the solver still carries internal
                # FREE/DISTANCE speeds.
                eval_fk_with_velocity_conversion(
                    model,
                    state_out.joint_q,
                    state_aug.joint_qd_internal_out,
                    state_out,
                )

                if self.descendant_free_distance_joint_indices is not None:
                    wp.launch(
                        correct_free_distance_body_pose_from_world_twist,
                        dim=len(self.descendant_free_distance_joint_indices),
                        inputs=[
                            self.descendant_free_distance_joint_indices,
                            model.joint_child,
                            model.body_com,
                            descendant_body_q_prev,
                            state_out.body_qd,
                            state_out.body_q,
                            dt,
                        ],
                        device=model.device,
                    )

                    wp.launch(
                        reconstruct_free_distance_joint_q_from_body_pose,
                        dim=len(self.descendant_free_distance_joint_indices),
                        inputs=[
                            self.descendant_free_distance_joint_indices,
                            model.joint_parent,
                            model.joint_child,
                            model.joint_q_start,
                            model.joint_X_p,
                            model.joint_X_c,
                            state_out.body_q,
                        ],
                        outputs=[state_out.joint_q],
                        device=model.device,
                    )

                    eval_fk_with_velocity_conversion_from_joint_starts(
                        model,
                        self.descendant_free_distance_articulation_indices,
                        self.descendant_free_distance_refresh_joint_starts,
                        state_out.joint_q,
                        state_aug.joint_qd_internal_out,
                        state_out,
                    )

                wp.launch(
                    convert_free_distance_joint_qd_internal_to_public,
                    dim=model.joint_count,
                    inputs=[
                        model.joint_type,
                        model.joint_parent,
                        model.joint_child,
                        model.joint_qd_start,
                        model.joint_X_p,
                        state_out.body_q,
                        model.body_com,
                        state_aug.joint_qd_internal_out,
                    ],
                    outputs=[state_out.joint_qd],
                    device=model.device,
                )

            self.integrate_particles(model, state_in, state_out, dt, control=control, particle_f=particle_f)

            self._step += 1
