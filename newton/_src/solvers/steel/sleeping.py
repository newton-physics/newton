# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental passive-island sleeping with collision-driven wake propagation."""

import ctypes
import math

import numpy as np
import warp as wp

from ...core.reset import reset_world_selected
from ...math.spatial import material_displacement_sq
from ...sim import Model
from ...sim.enums import BodyFlags, JointType, ModelFlags
from ..islands import compress_islands as _compress
from ..islands import reset_islands as _reset_parent
from ..islands import union_islands as _union
from .kernels import CONTACT_GENERATION_NONE, WARP_DETERMINISM_OFF, warmstart_history_relation

wp.set_module_options(WARP_DETERMINISM_OFF)


class _SleepState:
    def __init__(self, solver, linear_threshold, angular_threshold, quiet_time, skip_constraints=True):
        for value in (linear_threshold, angular_threshold, quiet_time):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Sleeping thresholds and quiet time must be finite and positive")
        model = solver.model
        if model.requires_grad or model.particle_count:
            raise ValueError("Experimental sleeping requires a rigid, non-differentiable model")
        if solver._velocity_iterations and solver._temporal_steps == 1:
            raise ValueError(
                "Velocity relaxation with sleeping requires temporal_iterations and at least two iterations"
            )
        if model.articulation_count == 0:
            raise ValueError("Experimental sleeping requires at least one articulation")
        self.model = model
        self.solver = solver
        self.linear_threshold = linear_threshold
        self.angular_threshold = angular_threshold
        self.quiet_time = quiet_time
        self.skip_constraints = skip_constraints
        self.carry_frozen_patches = True
        # Skip the articulated dynamics of islands that sleep through a step; their outputs are frozen anyway.
        self.skip_dynamics = skip_constraints
        body_nodes = solver._body_to_articulation.numpy().copy()
        response_counts = solver._articulation_response_dof_count.numpy()
        prescribed = (body_nodes >= 0) & (response_counts[np.maximum(body_nodes, 0)] == 0)
        body_nodes[prescribed] = -1
        device = model.device
        self.body_nodes = wp.array(body_nodes, dtype=int, device=device)
        self.body_prescribed = wp.array(prescribed.astype(np.int32), dtype=int, device=device)
        self.contact_response_mask = wp.clone(solver._body_has_response_dofs)
        # Solver steps finished, on the device so captured steps count during replay.
        self.step_stamp = wp.zeros(1, dtype=int, device=device)
        # Last reported linear force [N] of each contact, and the step and contact set it was reported for.
        self.contact_force_history = None
        if skip_constraints:
            self.contact_force_history = wp.zeros(solver._max_contacts_alloc, dtype=wp.vec3, device=device)
            self.contact_force_history_step = wp.full(1, -1, dtype=int, device=device)
            self.contact_force_history_generation = wp.full(1, CONTACT_GENERATION_NONE, dtype=wp.int32, device=device)
            self.contact_force_history_stream = wp.zeros(1, dtype=wp.int32, device=device)
            self._no_match_index = wp.zeros(0, dtype=wp.int32, device=device)
            self._no_match_generation = wp.full(1, CONTACT_GENERATION_NONE, dtype=wp.int32, device=device)
        limit_q_index = solver._joint_limit_q_index
        self.limit_q_index = wp.clone(limit_q_index) if limit_q_index is not None else None
        count = model.articulation_count
        self.parent = wp.empty(count, dtype=int, device=device)
        self.wake_parent = wp.empty(count, dtype=int, device=device)
        self.previous_root = wp.array(np.arange(count, dtype=np.int32), dtype=int, device=device)
        self.art_awake = wp.ones(count, dtype=int, device=device)
        self.step_asleep = wp.zeros(count, dtype=int, device=device)
        self.quiet_age = wp.zeros(count, dtype=float, device=device)
        self.quiet_pose = (
            wp.empty(model.body_count, dtype=wp.transform, device=device) if solver.sleep_motion_threshold else None
        )
        self.root_awake = wp.zeros(count, dtype=int, device=device)
        self.root_veto = wp.zeros(count, dtype=int, device=device)
        self.root_supported = wp.zeros(count, dtype=int, device=device)
        self.root_ready = wp.ones(count, dtype=int, device=device)
        self.old_group_wake = wp.zeros(count, dtype=int, device=device)
        self.body_awake = wp.ones(model.body_count, dtype=int, device=device)
        self.body_island = wp.full(model.body_count, -1, dtype=int, device=device)
        self.valid = wp.zeros(1, dtype=int, device=device)
        self.incomplete = wp.zeros(1, dtype=int, device=device)
        self.last_q = wp.clone(model.joint_q)
        self.last_qd = wp.clone(model.joint_qd)
        self.last_body_q = wp.clone(model.body_q)
        self.last_body_qd = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
        self.last_gravity = wp.clone(model.gravity)
        # Joint wrenches computed every step, and the published history sleeping bodies keep.
        self.parent_wrenches = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
        self.last_parent_wrenches = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
        # Articulations whose wrench this step computes, and those whose last published wrench was computed.
        self.parent_wrench_history_active = wp.zeros(count, dtype=int, device=device)
        self.last_parent_wrench_history_active = wp.zeros(count, dtype=int, device=device)
        articulation_world = model.articulation_world.numpy()
        gravity_world = articulation_world.copy()
        gravity_world[gravity_world < 0] = model.gravity.size - 1
        self.gravity_world = wp.array(gravity_world, dtype=int, device=device)
        # Capacity status entry of each articulation: its world, or the final (global) entry.
        status_world = articulation_world.astype(np.int32, copy=True)
        status_world[status_world < 0] = model.world_count
        self.status_world = wp.array(status_world, dtype=int, device=device)
        joint_art = model.joint_articulation.numpy()
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        coord_art = np.full(model.joint_coord_count, -1, dtype=np.int32)
        dof_art = np.full(model.joint_dof_count, -1, dtype=np.int32)
        for joint, art in enumerate(joint_art):
            coord_art[q_start[joint] : q_start[joint + 1]] = art
            dof_art[qd_start[joint] : qd_start[joint + 1]] = art
        self.coord_art = wp.array(coord_art, dtype=int, device=device)
        # Articulations without response DOFs are prescribed; their kinematics always run.
        skippable = response_counts > 0
        self.art_skippable = wp.array(skippable.astype(np.int32), dtype=int, device=device)
        self.dof_art = wp.array(dof_art, dtype=int, device=device)
        starts = model.articulation_start.numpy()[:-1]
        root_types = model.joint_type.numpy()[starts]
        root_parents = model.joint_parent.numpy()[starts]
        fixed = (root_types == int(JointType.FIXED)) & (root_parents < 0)
        self.anchored = wp.array(fixed.astype(np.int32), dtype=int, device=device)
        self.local_joints = solver._local_joints.joints if solver._local_joints is not None else None
        self.pinned = wp.array(
            _pinned_articulations(model, solver._body_to_articulation.numpy(), self.local_joints),
            dtype=int,
            device=device,
        )
        self.changed = wp.zeros(count, dtype=int, device=device)
        self.asleep_steps = wp.zeros(count, dtype=int, device=device)
        self.shared_boundaries = wp.zeros(model.body_count, dtype=int, device=device)
        self.unselected_reader_scopes = wp.zeros(model.world_count + 2, dtype=int, device=device)
        self.frozen_bodies = wp.zeros(model.body_count, dtype=int, device=device)
        shape_art = np.full(model.shape_count, -1, dtype=np.int32)
        shape_body = model.shape_body.numpy()
        shape_art[shape_body >= 0] = body_nodes[shape_body[shape_body >= 0]]
        self._unowned_changed = wp.zeros(1, dtype=int, device=device)
        frequency = Model.AttributeFrequency
        frequency_arts = {
            frequency.JOINT: wp.array(joint_art, dtype=int, device=device),
            frequency.JOINT_DOF: self.dof_art,
            frequency.JOINT_COORD: self.coord_art,
            frequency.BODY: self.body_nodes,
            frequency.SHAPE: wp.array(shape_art, dtype=int, device=device),
        }
        flag_frequency = {
            ModelFlags.JOINT_PROPERTIES: frequency.JOINT,
            ModelFlags.JOINT_DOF_PROPERTIES: frequency.JOINT_DOF,
            ModelFlags.BODY_PROPERTIES: frequency.BODY,
            ModelFlags.BODY_INERTIAL_PROPERTIES: frequency.BODY,
            ModelFlags.SHAPE_PROPERTIES: frequency.SHAPE,
        }
        # Per-entity model snapshots on device, compared on notification so only islands whose properties changed wake.
        self.property_arrays = {
            flag: [
                _make_property_snapshot(name, value, frequency_arts[kind])
                for kind, name, value in _entity_arrays(model, flag, own, frequency_arts)
            ]
            for flag, own in flag_frequency.items()
        }
        self._last_notify_owners: list[wp.array] = []

    @property
    def patch_frozen_bodies(self):
        """Bodies whose friction-patch history can be carried; only row-free sleeping qualifies."""
        return self.frozen_bodies if self.skip_constraints and self.carry_frozen_patches else None

    def wake(self):
        """Wake every component and invalidate state-change history."""
        requested = self.solver._mass_update_requested
        wp.launch(_wake_all, self.art_awake.size, [self.art_awake, requested], device=self.model.device)
        self.body_awake.fill_(1)
        self.quiet_age.zero_()
        self.valid.zero_()
        self.asleep_steps.zero_()

    def wake_worlds(self, world_mask, state):
        """Wake the masked worlds and restart their state-change history from ``state``.

        ``world_mask`` has the solver's ``(world_count + 1,)`` reset layout; its final entry selects global entities.
        """
        requested = self.solver._mass_update_requested
        device = self.model.device
        world = self.solver._articulation_model_world
        world_count = int(self.model.world_count)
        wp.launch(
            _wake_worlds,
            self.art_awake.size,
            [world_mask, world_count, world, self.art_awake, self.quiet_age, self.asleep_steps, requested],
            device=device,
        )
        wp.launch(
            _wake_world_bodies,
            self.body_awake.size,
            [world_mask, world_count, world, self.body_nodes, self.body_awake],
            device=device,
        )
        # The masked counterpart of valid=0, except for contact boundaries that unselected islands can also touch.
        self.unselected_reader_scopes.zero_()
        self.shared_boundaries.zero_()
        shapes = [self.model.shape_body, self.model.shape_world, self.body_nodes, self.model.body_flags]
        wp.launch(
            _unselected_reader_scopes,
            self.model.shape_count,
            [world_mask, world_count, world, *shapes, self.unselected_reader_scopes],
            device=device,
        )
        wp.launch(
            _mark_shared_boundaries,
            self.model.shape_count,
            [world_count, *shapes, self.unselected_reader_scopes, self.shared_boundaries],
            device=device,
        )
        wp.launch(
            _restart_world_body_history,
            self.model.body_count,
            [
                world_mask,
                world_count,
                self.model.body_world,
                self.body_nodes,
                self.model.body_flags,
                self.shared_boundaries,
                state.body_q,
                state.body_qd,
                self.last_body_q,
                self.last_body_qd,
            ],
            device=device,
        )
        wp.launch(
            _restart_world_history,
            self.model.joint_coord_count,
            [world_mask, world_count, world, self.coord_art, state.joint_q, self.last_q],
            device=device,
        )
        wp.launch(
            _restart_world_history,
            self.model.joint_dof_count,
            [world_mask, world_count, world, self.dof_art, state.joint_qd, self.last_qd],
            device=device,
        )

    def notify(self, flags, *, world_mask=None):
        """Wake changed islands and selected shape owners, with a global fallback for unscoped edits."""
        flags = int(flags)
        if not flags:
            return
        tracked = 0
        for flag in self.property_arrays:
            tracked |= int(flag)
        device = self.model.device
        self._unowned_changed.zero_()
        live_owners: list[wp.array] = []
        for flag, entries in self.property_arrays.items():
            if not flags & int(flag):
                continue
            for name, orig_shape, orig_dtype, view_kind, row_width, _snap_buf, snap_view, arts in entries:
                # Read the model's current allocation: callers may replace an array instead of assigning into it.
                current = _model_array(self.model, name)
                if current.shape != orig_shape:
                    raise ValueError(f"Model array {name!r} changed shape from {orig_shape} to {current.shape}.")
                if current.dtype != orig_dtype:
                    raise ValueError(f"Model array {name!r} changed dtype from {orig_dtype} to {current.dtype}.")
                owner, cur_view = _view_as_2d(current, view_kind, row_width)
                if owner is not current:
                    live_owners.append(owner)
                kernel = _DIFF_UPDATE_KERNELS[view_kind]
                wp.launch(
                    kernel,
                    dim=orig_shape[0],
                    inputs=[cur_view, snap_view, arts, row_width],
                    outputs=[self.changed, self._unowned_changed],
                    device=device,
                )
        if live_owners:
            self._last_notify_owners = live_owners
        # Shape replacement has world ownership even when the tracked property bytes stay equal.
        untracked = flags & ~tracked
        shape_mask = world_mask if untracked == int(ModelFlags.SHAPE_TYPE_AND_SOURCE) else None
        if untracked and shape_mask is None:
            self.wake()
            return
        scope = [self._unowned_changed, shape_mask, int(self.model.world_count), self.solver._articulation_model_world]
        wp.launch(
            _wake_notified_arts,
            dim=self.art_awake.size,
            inputs=scope,
            outputs=[
                self.art_awake,
                self.quiet_age,
                self.asleep_steps,
                self.solver._mass_update_requested,
                self.valid,
            ],
            device=device,
        )
        wp.launch(
            _wake_notified_bodies,
            dim=self.body_awake.size,
            inputs=[*scope, self.body_nodes],
            outputs=[self.body_awake],
            device=device,
        )

    def begin(self, state, control, contacts):
        """Build conservative islands and propagate input wake events."""
        model = self.model
        device = model.device
        self.root_awake.zero_()
        self.root_veto.zero_()
        self.root_supported.zero_()
        self.root_ready.fill_(1)
        self.old_group_wake.zero_()
        self.incomplete.zero_()
        wp.launch(_reset_parent, self.parent.size, [self.parent], device=device)
        if contacts is not None:
            wp.launch(
                _join_contacts,
                contacts.rigid_contact_max,
                [
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    model.shape_body,
                    self.body_nodes,
                    model.body_flags,
                    self.solver._art_to_world,
                    self.parent,
                    self.incomplete,
                ],
                device=device,
            )
        wp.launch(_compress, self.parent.size, [self.parent], device=device)
        wp.copy(self.wake_parent, self.parent)
        wp.launch(
            _join_previous, self.parent.size, [self.art_awake, self.previous_root, self.wake_parent], device=device
        )
        wp.launch(_compress, self.parent.size, [self.wake_parent], device=device)
        wp.launch(
            _input_components,
            self.parent.size,
            [self.parent, self.anchored, self.art_awake, self.root_awake, self.root_supported],
            device=device,
        )
        wp.launch(
            _input_bodies,
            model.body_count,
            [
                self.body_nodes,
                self.parent,
                model.body_flags,
                state.body_q,
                state.body_qd,
                state.body_f,
                self.last_body_q,
                self.last_body_qd,
                self.valid,
                self.root_veto,
            ],
            device=device,
        )
        wp.launch(
            _input_coords,
            model.joint_coord_count,
            [self.coord_art, self.parent, state.joint_q, self.last_q, self.valid, self.root_veto],
            device=device,
        )
        wp.launch(
            _input_dofs,
            model.joint_dof_count,
            [
                self.dof_art,
                self.parent,
                state.joint_qd,
                self.last_qd,
                control.joint_f,
                model.joint_target_ke,
                model.joint_target_kd,
                self.solver._passive_spring_stiffness,
                self.valid,
                self.root_veto,
            ],
            device=device,
        )
        if self.local_joints is not None:
            wp.launch(
                _veto_local_endpoints,
                len(self.local_joints),
                [
                    self.local_joints,
                    model.joint_enabled,
                    self.solver._local_joints.attached,
                    self.solver._local_joints.parents,
                    self.solver._local_joints.children,
                    self.body_nodes,
                    self.parent,
                    self.root_veto,
                ],
                device=device,
            )
        wp.launch(_veto_pinned, self.parent.size, [self.parent, self.pinned, self.root_veto], device=device)
        wp.launch(_veto_pinned, self.parent.size, [self.parent, self.changed, self.root_veto], device=device)
        self.changed.zero_()
        wp.launch(
            _gravity_change,
            self.parent.size,
            [model.gravity, self.last_gravity, self.gravity_world, self.parent, self.root_veto],
            device=device,
        )
        if contacts is not None:
            wp.launch(
                _contact_boundaries,
                contacts.rigid_contact_max,
                [
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    model.shape_body,
                    self.body_nodes,
                    model.body_flags,
                    self.body_prescribed,
                    self.parent,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    contacts.rigid_contact_surface_velocity,
                    state.body_q,
                    state.body_qd,
                    self.last_body_q,
                    self.valid,
                    self.root_veto,
                    self.root_supported,
                ],
                device=device,
            )
        wp.launch(
            _veto_unsafe_islands,
            self.parent.size,
            [
                self.parent,
                self.root_supported,
                self.incomplete,
                contacts._reduction_overflow if contacts is not None else self.incomplete,
                self.status_world,
                self.solver.constraint_overflow,
                self.root_veto,
            ],
            device=device,
        )
        wp.launch(
            _mark_old_wake,
            self.parent.size,
            [self.parent, self.wake_parent, self.art_awake, self.root_awake, self.root_veto, self.old_group_wake],
            device=device,
        )
        wp.launch(
            _propagate_old_wake,
            self.parent.size,
            [self.parent, self.wake_parent, self.old_group_wake, self.root_veto],
            device=device,
        )
        wp.launch(
            _wake_components,
            self.parent.size,
            [
                self.parent,
                self.root_awake,
                self.root_veto,
                self.art_awake,
                self.quiet_age,
                self.solver._mass_update_requested,
            ],
            device=device,
        )
        solver = self.solver
        skip = int(self.skip_constraints and self.skip_dynamics)
        solver._propagation_dynamics_active.zero_()
        wp.launch(
            _articulation_activity,
            self.parent.size,
            [
                self.art_awake,
                self.art_skippable,
                solver._slot_arts,
                int(self.skip_constraints),
                skip,
                self.step_asleep,
                solver._dynamics_art_active,
                solver._dynamics_art_mask,
                solver._constraint_art_active,
                solver._propagation_dynamics_active,
            ],
            device=device,
        )
        wp.launch(
            _entity_activity,
            model.joint_dof_count,
            [self.dof_art, solver._dynamics_art_active, solver._dynamics_dof_active],
            device=device,
        )
        wp.launch(
            _entity_activity,
            model.joint_count,
            [model.joint_articulation, solver._dynamics_art_active, solver._dynamics_joint_active],
            device=device,
        )
        wp.launch(
            _entity_activity,
            model.body_count,
            [solver._body_to_articulation, solver._dynamics_art_active, solver._dynamics_body_active],
            device=device,
        )
        if self.skip_constraints:
            wp.launch(
                _frozen_bodies,
                model.body_count,
                [self.body_nodes, self.art_awake, self.asleep_steps, self.frozen_bodies],
                device=device,
            )
            wp.launch(
                _contact_response_mask,
                model.body_count,
                [self.body_nodes, self.art_awake, self.solver._body_has_response_dofs, self.contact_response_mask],
                device=device,
            )
            if self.limit_q_index is not None:
                wp.launch(
                    _limit_coordinates,
                    model.joint_dof_count,
                    [self.dof_art, solver._constraint_art_active, solver._joint_limit_q_index, self.limit_q_index],
                    device=device,
                )

    def parent_wrench_history_mask(self, active, dt, requested):
        """Mask the active articulations whose wrench this step computes: all if requested, else those near sleep."""
        wp.launch(
            _parent_wrench_history_active,
            self.quiet_age.size,
            [active, self.quiet_age, dt, self.quiet_time, int(requested)],
            outputs=[self.parent_wrench_history_active],
            device=self.model.device,
        )
        return self.parent_wrench_history_active

    def latch_contact_forces(self, contacts, contact_f, contact_stream):
        """Report the last force of contacts whose rows sleeping skipped, then record this step's forces.

        A force carries only between consecutive solver steps that both request ``CONTACT_F``, on one buffer,
        through an unchanged contact set or matches to the preceding step's recorded one.
        """
        device = self.model.device
        match_index = contacts.rigid_contact_match_index
        match_generation = contacts.rigid_contact_match_generation
        if match_index is None:
            match_index, match_generation = self._no_match_index, self._no_match_generation
        history = (self.contact_force_history_generation, self.contact_force_history_stream)
        wp.launch(
            _latch_contact_forces,
            contacts.rigid_contact_max,
            [
                contacts.rigid_contact_count,
                contacts.rigid_contact_max,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                self.model.shape_body,
                self.model.body_flags,
                self.solver._body_has_response_dofs,
                self.contact_response_mask,
                match_index,
                match_generation,
                contacts.contact_generation,
                contact_stream,
                *history,
                self.step_stamp,
                self.contact_force_history_step,
                self.contact_force_history,
            ],
            outputs=[contact_f],
            device=device,
        )
        wp.launch(
            _record_contact_forces,
            contacts.rigid_contact_max,
            [
                contacts.rigid_contact_count,
                contacts.rigid_contact_max,
                contact_f,
                contacts.contact_generation,
                contact_stream,
                self.step_stamp,
            ],
            outputs=[self.contact_force_history, *history, self.contact_force_history_step],
            device=device,
        )

    def finish(self, state_in, state_out, state_aug, dt, last_substep):
        """Freeze quiet supported islands and publish synchronized state history."""
        model = self.model
        device = model.device
        wp.launch(
            _output_motion,
            model.body_count,
            [
                self.body_nodes,
                self.parent,
                self.art_awake,
                int(self.skip_constraints),
                int(self.skip_constraints and self.skip_dynamics),
                self.step_asleep,
                state_out.body_q,
                state_out.body_qd,
                self.linear_threshold,
                self.angular_threshold,
                self.solver._sleep_motion_threshold_sq,
                self.quiet_age,
                self.quiet_pose,
                state_in.body_q,
                model.body_com,
                model.body_inertia,
                model.body_inv_mass,
                self.root_veto,
            ],
            device=device,
        )
        wp.launch(
            _output_finite,
            model.joint_coord_count,
            [
                self.coord_art,
                self.parent,
                int(self.skip_constraints and self.skip_dynamics),
                self.step_asleep,
                state_out.joint_q,
                self.root_veto,
            ],
            device=device,
        )
        wp.launch(
            _output_finite,
            model.joint_dof_count,
            [
                self.dof_art,
                self.parent,
                int(self.skip_constraints and self.skip_dynamics),
                self.step_asleep,
                state_out.joint_qd,
                self.root_veto,
            ],
            device=device,
        )
        wp.launch(
            _quiet_components,
            self.parent.size,
            [
                self.parent,
                self.root_veto,
                self.root_supported,
                self.status_world,
                self.solver.constraint_overflow,
                self.incomplete,
                dt,
                self.quiet_time,
                self.quiet_age,
                self.root_ready,
            ],
            device=device,
        )
        wp.launch(
            _publish_components,
            self.parent.size,
            [
                self.parent,
                self.root_ready,
                self.art_awake,
                self.previous_root,
                self.asleep_steps,
                self.step_stamp,
                last_substep,
            ],
            device=device,
        )
        wp.launch(
            _freeze_coords,
            model.joint_coord_count,
            [
                self.coord_art,
                self.parent,
                self.art_awake,
                self.step_asleep,
                self.root_veto,
                state_in.joint_q,
                state_out.joint_q,
            ],
            device=device,
        )
        wp.launch(
            _freeze_dofs,
            model.joint_dof_count,
            [
                self.dof_art,
                self.parent,
                self.art_awake,
                self.step_asleep,
                self.root_veto,
                state_out.joint_qd,
                state_aug._joint_qdd,
                self.solver._v_out,
            ],
            device=device,
        )
        wp.launch(
            _freeze_bodies,
            model.body_count,
            [
                self.body_nodes,
                self.parent,
                self.art_awake,
                self.step_asleep,
                self.root_veto,
                state_in.body_q,
                state_out.body_q,
                state_out.body_qd,
                self.body_awake,
                self.body_island,
            ],
            device=device,
        )
        if model.body_count:
            # A frozen body keeps the last computed joint wrench from before or at the step it fell asleep.
            wp.launch(
                _freeze_parent_wrenches,
                model.body_count,
                [
                    self.body_nodes,
                    self.parent,
                    self.art_awake,
                    self.step_asleep,
                    self.root_veto,
                    self.last_parent_wrench_history_active,
                    self.last_parent_wrenches,
                    self.parent_wrenches,
                ],
                device=device,
            )
            wp.copy(self.last_parent_wrenches, self.parent_wrenches)
            wp.copy(self.last_parent_wrench_history_active, self.parent_wrench_history_active)
        wp.copy(self.last_q, state_out.joint_q)
        wp.copy(self.last_qd, state_out.joint_qd)
        wp.copy(self.last_body_q, state_out.body_q)
        wp.copy(self.last_body_qd, state_out.body_qd)
        wp.copy(self.last_gravity, model.gravity)
        self.valid.fill_(1)


@wp.func
def _nonzero(norm: float):
    """Whether a norm is positive or nonfinite, so invalid inputs wake rather than freeze."""
    return not wp.isfinite(norm) or norm > 0.0


@wp.func
def _pose_changed(a: wp.transform, b: wp.transform):
    changed = False
    for j in range(7):
        if a[j] != b[j]:
            changed = True
    return changed


@wp.func
def _node(body: int, body_nodes: wp.array[int], flags: wp.array[int]):
    node = int(-1)
    if body >= 0 and (flags[body] & int(BodyFlags.KINEMATIC)) == 0:
        node = body_nodes[body]
    return node


@wp.kernel(enable_backward=False)
def _wake_all(awake: wp.array[int], requested: wp.array[int]):
    i = wp.tid()
    if awake[i] == 0:
        requested[i] = 1
    awake[i] = 1


@wp.kernel(enable_backward=False)
def _wake_worlds(
    mask: wp.array[wp.bool],
    world_count: int,
    world: wp.array[int],
    awake: wp.array[int],
    age: wp.array[float],
    asleep_steps: wp.array[int],
    requested: wp.array[int],
):
    i = wp.tid()
    if reset_world_selected(world[i], mask, world_count):
        if awake[i] == 0:
            requested[i] = 1
        awake[i] = 1
        age[i] = 0.0
        asleep_steps[i] = 0


@wp.kernel(enable_backward=False)
def _unselected_reader_scopes(
    mask: wp.array[wp.bool],
    world_count: int,
    world: wp.array[int],
    shape_body: wp.array[int],
    shape_world: wp.array[int],
    nodes: wp.array[int],
    flags: wp.array[int],
    scopes: wp.array[int],
):
    """Flag the shape worlds of unselected islands; entry ``world_count`` flags a global shape, the last any shape."""
    i = wp.tid()
    node = _node(shape_body[i], nodes, flags)
    if node < 0 or reset_world_selected(world[node], mask, world_count):
        return
    w = shape_world[i]
    if w < 0:
        wp.atomic_max(scopes, world_count, 1)
    else:
        wp.atomic_max(scopes, w, 1)
    wp.atomic_max(scopes, world_count + 1, 1)


@wp.kernel(enable_backward=False)
def _mark_shared_boundaries(
    world_count: int,
    shape_body: wp.array[int],
    shape_world: wp.array[int],
    nodes: wp.array[int],
    flags: wp.array[int],
    scopes: wp.array[int],
    shared: wp.array[int],
):
    """Mark the contact boundaries with a shape that a shape of an unselected island can collide with."""
    i = wp.tid()
    body = shape_body[i]
    if body < 0 or _node(body, nodes, flags) >= 0:
        return
    w = shape_world[i]
    if scopes[world_count] != 0 or (w < 0 and scopes[world_count + 1] != 0) or (w >= 0 and scopes[w] != 0):
        wp.atomic_max(shared, body, 1)


@wp.kernel(enable_backward=False)
def _restart_world_body_history(
    mask: wp.array[wp.bool],
    world_count: int,
    body_world: wp.array[int],
    nodes: wp.array[int],
    flags: wp.array[int],
    shared: wp.array[int],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    last_q: wp.array[wp.transform],
    last_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    w = body_world[i]
    if not reset_world_selected(w, mask, world_count):
        return
    # A contact boundary's history also shows its moves to the islands resting on it; keep it for unselected ones.
    if _node(i, nodes, flags) < 0 and shared[i] != 0:
        return
    last_q[i] = q[i]
    last_qd[i] = qd[i]


@wp.kernel(enable_backward=False)
def _restart_world_history(
    mask: wp.array[wp.bool],
    world_count: int,
    world: wp.array[int],
    nodes: wp.array[int],
    value: wp.array[float],
    last: wp.array[float],
):
    i = wp.tid()
    node = nodes[i]
    if node >= 0 and reset_world_selected(world[node], mask, world_count):
        last[i] = value[i]


@wp.kernel(enable_backward=False)
def _wake_world_bodies(
    mask: wp.array[wp.bool], world_count: int, world: wp.array[int], nodes: wp.array[int], awake: wp.array[int]
):
    i = wp.tid()
    node = nodes[i]
    if node >= 0 and reset_world_selected(world[node], mask, world_count):
        awake[i] = 1


@wp.kernel(enable_backward=False)
def _join_previous(awake: wp.array[int], previous: wp.array[int], parent: wp.array[int]):
    i = wp.tid()
    if awake[i] == 0:
        _union(parent, i, previous[i])


@wp.kernel(enable_backward=False)
def _join_contacts(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    body_nodes: wp.array[int],
    flags: wp.array[int],
    world: wp.array[int],
    parent: wp.array[int],
    incomplete: wp.array[int],
):
    i = wp.tid()
    if count[0] > shape0.shape[0] or count[0] < 0:
        wp.atomic_max(incomplete, 0, 1)
    if i < count[0]:
        if shape0[i] < 0 or shape1[i] < 0:
            wp.atomic_max(incomplete, 0, 1)
            return
        a = _node(shape_body[shape0[i]], body_nodes, flags)
        b = _node(shape_body[shape1[i]], body_nodes, flags)
        if a >= 0 and b >= 0:
            if world[a] == world[b]:
                _union(parent, a, b)
            else:
                wp.atomic_max(incomplete, 0, 1)


@wp.kernel(enable_backward=False)
def _input_components(
    parent: wp.array[int],
    anchored: wp.array[int],
    awake: wp.array[int],
    root_awake: wp.array[int],
    supported: wp.array[int],
):
    i = wp.tid()
    wp.atomic_max(root_awake, parent[i], awake[i])
    wp.atomic_max(supported, parent[i], anchored[i])


@wp.kernel(enable_backward=False)
def _input_bodies(
    nodes: wp.array[int],
    parent: wp.array[int],
    flags: wp.array[int],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    force: wp.array[wp.spatial_vector],
    last_q: wp.array[wp.transform],
    last_qd: wp.array[wp.spatial_vector],
    valid: wp.array[int],
    veto: wp.array[int],
):
    i = wp.tid()
    node = nodes[i]
    if node >= 0:
        changed = False
        if valid[0] != 0:
            changed = _pose_changed(q[i], last_q[i]) or _nonzero(wp.length(qd[i] - last_qd[i]))
        if changed or _nonzero(wp.length(force[i])) or (flags[i] & int(BodyFlags.KINEMATIC)) != 0:
            wp.atomic_max(veto, parent[node], 1)


@wp.kernel(enable_backward=False)
def _input_coords(
    nodes: wp.array[int],
    parent: wp.array[int],
    q: wp.array[float],
    last: wp.array[float],
    valid: wp.array[int],
    veto: wp.array[int],
):
    i = wp.tid()
    if nodes[i] >= 0 and valid[0] != 0 and q[i] != last[i]:
        wp.atomic_max(veto, parent[nodes[i]], 1)


@wp.kernel(enable_backward=False)
def _input_dofs(
    nodes: wp.array[int],
    parent: wp.array[int],
    qd: wp.array[float],
    last: wp.array[float],
    force: wp.array[float],
    ke: wp.array[float],
    kd: wp.array[float],
    spring: wp.array[float],
    valid: wp.array[int],
    veto: wp.array[int],
):
    i = wp.tid()
    if nodes[i] >= 0:
        if force[i] != 0.0 or ke[i] != 0.0 or kd[i] != 0.0 or spring[i] != 0.0 or (valid[0] != 0 and qd[i] != last[i]):
            wp.atomic_max(veto, parent[nodes[i]], 1)


@wp.kernel(enable_backward=False)
def _veto_local_endpoints(
    joints: wp.array[int],
    enabled: wp.array[bool],
    attached: wp.array[bool],
    parents: wp.array[int],
    children: wp.array[int],
    nodes: wp.array[int],
    root: wp.array[int],
    veto: wp.array[int],
):
    """Wake the contact islands at both ends before skipping any dynamics."""
    j = joints[wp.tid()]
    if enabled[j] and attached[j]:
        a = parents[j]
        b = children[j]
        if a >= 0 and nodes[a] >= 0:
            wp.atomic_max(veto, root[nodes[a]], 1)
        if b >= 0 and nodes[b] >= 0:
            wp.atomic_max(veto, root[nodes[b]], 1)


@wp.kernel(enable_backward=False)
def _veto_pinned(parent: wp.array[int], pinned: wp.array[int], veto: wp.array[int]):
    i = wp.tid()
    if pinned[i] != 0:
        wp.atomic_max(veto, parent[i], 1)


@wp.kernel(enable_backward=False)
def _gravity_change(
    gravity: wp.array[wp.vec3],
    last: wp.array[wp.vec3],
    world: wp.array[int],
    parent: wp.array[int],
    veto: wp.array[int],
):
    i = wp.tid()
    if _nonzero(wp.length(gravity[world[i]] - last[world[i]])):
        wp.atomic_max(veto, parent[i], 1)


@wp.kernel(enable_backward=False)
def _contact_boundaries(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    nodes: wp.array[int],
    flags: wp.array[int],
    prescribed: wp.array[int],
    parent: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    surface_velocity: wp.array[wp.vec3],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    last: wp.array[wp.transform],
    valid: wp.array[int],
    veto: wp.array[int],
    supported: wp.array[int],
):
    i = wp.tid()
    if i < count[0] and shape0[i] >= 0 and shape1[i] >= 0:
        # A moving contact surface drives its friction rows, so neither side may sleep.
        surface_moving = False
        if surface_velocity:
            sv = surface_velocity[i]
            surface_moving = _nonzero(wp.length(sv - normal[i] * wp.dot(normal[i], sv)))
        bodies = wp.vec2i(shape_body[shape0[i]], shape_body[shape1[i]])
        pa = wp.vec3(point0[i])
        pb = wp.vec3(point1[i])
        if bodies[0] >= 0:
            pa = wp.transform_point(q[bodies[0]], pa)
        if bodies[1] >= 0:
            pb = wp.transform_point(q[bodies[1]], pb)
        gap = wp.dot(-normal[i], pa - pb) - margin0[i] - margin1[i]
        for side in range(2):
            a = _node(bodies[side], nodes, flags)
            b = _node(bodies[1 - side], nodes, flags)
            if a >= 0 and surface_moving:
                wp.atomic_max(veto, parent[a], 1)
            if a >= 0 and b < 0:
                if gap <= 1.0e-5:
                    wp.atomic_max(supported, parent[a], 1)
                other = bodies[1 - side]
                if other >= 0:
                    if nodes[other] < 0 and prescribed[other] == 0 and (flags[other] & int(BodyFlags.DYNAMIC)) != 0:
                        wp.atomic_max(veto, parent[a], 1)
                    speed = wp.length(qd[other])
                    if (
                        not wp.isfinite(speed)
                        or speed > 0.0
                        or (valid[0] != 0 and _pose_changed(q[other], last[other]))
                    ):
                        wp.atomic_max(veto, parent[a], 1)


@wp.kernel(enable_backward=False)
def _mark_old_wake(
    parent: wp.array[int],
    previous: wp.array[int],
    awake: wp.array[int],
    root_awake: wp.array[int],
    veto: wp.array[int],
    old_wake: wp.array[int],
):
    i = wp.tid()
    if awake[i] == 0 and (root_awake[parent[i]] != 0 or veto[parent[i]] != 0):
        wp.atomic_max(old_wake, previous[i], 1)


@wp.kernel(enable_backward=False)
def _propagate_old_wake(parent: wp.array[int], previous: wp.array[int], old_wake: wp.array[int], veto: wp.array[int]):
    i = wp.tid()
    if old_wake[previous[i]] != 0:
        wp.atomic_max(veto, parent[i], 1)


@wp.kernel(enable_backward=False)
def _wake_components(
    parent: wp.array[int],
    root_awake: wp.array[int],
    veto: wp.array[int],
    awake: wp.array[int],
    age: wp.array[float],
    requested: wp.array[int],
):
    i = wp.tid()
    if veto[parent[i]] != 0 or (awake[i] == 0 and root_awake[parent[i]] != 0):
        age[i] = 0.0
        # A woken articulation's mass matrix may predate its frozen pose; refresh it on this step.
        if awake[i] == 0:
            requested[i] = 1
        awake[i] = 1


@wp.kernel(enable_backward=False)
def _articulation_activity(
    awake: wp.array[int],
    skippable: wp.array[int],
    member: wp.array[int],
    skip_constraints: int,
    skip: int,
    step_asleep: wp.array[int],
    active: wp.array[int],
    active_mask: wp.array[wp.bool],
    rows_active: wp.array[int],
    any_sleepable_active: wp.array[int],
):
    i = wp.tid()
    step_asleep[i] = 1 - awake[i]
    rows_active[i] = 1
    if skip_constraints != 0 and awake[i] == 0:
        rows_active[i] = 0
    active[i] = 1
    active_mask[i] = True
    if skip != 0:
        if awake[i] == 0 and skippable[i] != 0:
            active[i] = 0
            active_mask[i] = False
    if member and member[i] == 0:
        active[i] = 0
        active_mask[i] = False
        rows_active[i] = 0
    # Prescribed articulations never sleep and own no propagation rows, so they leave the flag unset.
    if active[i] != 0 and skippable[i] != 0:
        wp.atomic_max(any_sleepable_active, 0, 1)


@wp.kernel(enable_backward=False)
def _entity_activity(nodes: wp.array[int], art_active: wp.array[int], active: wp.array[int]):
    """Apply the combined sleep and membership decision to each tree entity."""
    i = wp.tid()
    node = nodes[i]
    active[i] = 1
    if node >= 0:
        active[i] = art_active[node]


@wp.kernel(enable_backward=False)
def _output_motion(
    nodes: wp.array[int],
    parent: wp.array[int],
    awake: wp.array[int],
    skip_constraints: int,
    skip_dynamics: int,
    step_asleep: wp.array[int],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    linear: float,
    angular: float,
    threshold_sq: float,
    age: wp.array[float],
    reference: wp.array[wp.transform],
    initial: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    inertia: wp.array[wp.mat33],
    inv_mass: wp.array[float],
    veto: wp.array[int],
):
    i = wp.tid()
    # Sleepers whose dynamics were skipped hold stale outputs rather than trial results.
    if nodes[i] >= 0 and not (skip_dynamics != 0 and step_asleep[nodes[i]] != 0):
        pose = q[i]
        for j in range(7):
            if not wp.isfinite(pose[j]):
                wp.atomic_max(veto, parent[nodes[i]], 1)
        velocity = qd[i]
        moving = False
        if skip_constraints == 0 or awake[nodes[i]] != 0:
            if reference and inv_mass[i] > 0.0:
                if age[nodes[i]] == 0.0:
                    reference[i] = initial[i]
                displacement = material_displacement_sq(reference[i], pose, com[i], inertia[i], inv_mass[i])
                moving = not wp.isfinite(displacement) or displacement >= threshold_sq
            else:
                moving = (
                    wp.length(wp.spatial_top(velocity)) > linear or wp.length(wp.spatial_bottom(velocity)) > angular
                )
        if not wp.isfinite(wp.length(velocity)) or moving:
            wp.atomic_max(veto, parent[nodes[i]], 1)


@wp.kernel(enable_backward=False)
def _output_finite(
    nodes: wp.array[int],
    parent: wp.array[int],
    skip_dynamics: int,
    step_asleep: wp.array[int],
    value: wp.array[float],
    veto: wp.array[int],
):
    i = wp.tid()
    if nodes[i] < 0 or (skip_dynamics != 0 and step_asleep[nodes[i]] != 0):
        return
    if not wp.isfinite(value[i]):
        wp.atomic_max(veto, parent[nodes[i]], 1)


@wp.kernel(enable_backward=False)
def _quiet_components(
    parent: wp.array[int],
    veto: wp.array[int],
    supported: wp.array[int],
    world: wp.array[int],
    overflow: wp.array[wp.bool],
    incomplete: wp.array[int],
    dt: float,
    quiet_time: float,
    age: wp.array[float],
    ready: wp.array[int],
):
    i = wp.tid()
    root = parent[i]
    if veto[root] != 0 or supported[root] == 0 or overflow[world[i]] or incomplete[0] != 0:
        age[i] = 0.0
    else:
        age[i] = wp.min(age[i] + dt, quiet_time)
    if age[i] < quiet_time:
        wp.atomic_min(ready, root, 0)


@wp.kernel(enable_backward=False)
def _publish_components(
    parent: wp.array[int],
    ready: wp.array[int],
    awake: wp.array[int],
    previous: wp.array[int],
    asleep: wp.array[int],
    step_stamp: wp.array[int],
    last_substep: bool,
):
    i = wp.tid()
    # Contact forces are latched once per outer step, even when each substep rebuilds rows.
    if i == 0 and last_substep:
        step_stamp[0] += 1
    awake[i] = 1 - ready[parent[i]]
    previous[i] = parent[i]
    if awake[i] == 0:
        asleep[i] += 1
    else:
        asleep[i] = 0


@wp.func
def _frozen(node: int, parent: wp.array[int], awake: wp.array[int], step_asleep: wp.array[int], veto: wp.array[int]):
    # A step sleeper keeps its frozen state even if it wakes now, unless its own trial output vetoed it.
    return awake[node] == 0 or (step_asleep[node] != 0 and veto[parent[node]] == 0)


@wp.kernel(enable_backward=False)
def _freeze_coords(
    nodes: wp.array[int],
    parent: wp.array[int],
    awake: wp.array[int],
    step_asleep: wp.array[int],
    veto: wp.array[int],
    source: wp.array[float],
    target: wp.array[float],
):
    i = wp.tid()
    if nodes[i] >= 0 and _frozen(nodes[i], parent, awake, step_asleep, veto):
        target[i] = source[i]


@wp.kernel(enable_backward=False)
def _freeze_dofs(
    nodes: wp.array[int],
    parent: wp.array[int],
    awake: wp.array[int],
    step_asleep: wp.array[int],
    veto: wp.array[int],
    qd: wp.array[float],
    qdd: wp.array[float],
    v: wp.array[float],
):
    i = wp.tid()
    if nodes[i] >= 0 and _frozen(nodes[i], parent, awake, step_asleep, veto):
        qd[i] = 0.0
        qdd[i] = 0.0
        v[i] = 0.0


@wp.kernel(enable_backward=False)
def _publish_body_awake(body_awake: wp.array[int], out: wp.array[wp.bool]):
    i = wp.tid()
    out[i] = body_awake[i] != 0


@wp.kernel(enable_backward=False)
def _freeze_bodies(
    nodes: wp.array[int],
    parent: wp.array[int],
    awake: wp.array[int],
    step_asleep: wp.array[int],
    veto: wp.array[int],
    source: wp.array[wp.transform],
    target: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    body_awake: wp.array[int],
    body_island: wp.array[int],
):
    i = wp.tid()
    node = nodes[i]
    if node >= 0:
        body_awake[i] = awake[node]
        body_island[i] = parent[node]
        if _frozen(node, parent, awake, step_asleep, veto):
            target[i] = source[i]
            qd[i] = wp.spatial_vector()


@wp.kernel(enable_backward=False)
def _parent_wrench_history_active(
    active: wp.array[int],
    quiet_age: wp.array[float],
    dt: float,
    quiet_time: float,
    requested: int,
    history_active: wp.array[int],
):
    # Quiet articulations keep the previous step's wrench current for a freeze; one that can sleep this step computes.
    i = wp.tid()
    history_active[i] = 0
    if active[i] != 0 and (requested != 0 or quiet_age[i] > 0.0 or quiet_age[i] + dt >= quiet_time):
        history_active[i] = 1


@wp.kernel(enable_backward=False)
def _freeze_parent_wrenches(
    nodes: wp.array[int],
    parent: wp.array[int],
    awake: wp.array[int],
    step_asleep: wp.array[int],
    veto: wp.array[int],
    source_current: wp.array[int],
    source: wp.array[wp.spatial_vector],
    target: wp.array[wp.spatial_vector],
):
    # A body whose last wrench was skipped keeps this step's, which the history mask computed.
    i = wp.tid()
    node = nodes[i]
    if node >= 0 and source_current[node] != 0 and _frozen(node, parent, awake, step_asleep, veto):
        target[i] = source[i]


@wp.func
def _row_free_sleeper(body: int, flags: wp.array[int], response: wp.array[int], mask: wp.array[int]):
    """Whether ``body`` could respond but its sleeping island's rows are skipped."""
    return body >= 0 and response[body] != 0 and mask[body] == 0 and (flags[body] & BodyFlags.KINEMATIC) == 0


@wp.func
def _contact_responder(body: int, flags: wp.array[int], mask: wp.array[int]):
    return body >= 0 and mask[body] != 0 and (flags[body] & BodyFlags.KINEMATIC) == 0


@wp.kernel(enable_backward=False)
def _latch_contact_forces(
    contact_count: wp.array[int],
    rigid_contact_max: int,
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    response: wp.array[int],
    mask: wp.array[int],
    match_index: wp.array[wp.int32],
    match_generation: wp.array[wp.int32],
    contact_generation: wp.array[wp.int32],
    contact_stream: int,
    history_generation: wp.array[wp.int32],
    history_stream: wp.array[wp.int32],
    step_stamp: wp.array[int],
    history_step: wp.array[int],
    history: wp.array[wp.vec3],
    contact_f: wp.array[wp.spatial_vector],
):
    """Write the previous step's force of each contact that got no rows because a sleeping island skipped them."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], rigid_contact_max):
        return
    a = -1
    b = -1
    if shape0[c] >= 0:
        a = shape_body[shape0[c]]
    if shape1[c] >= 0:
        b = shape_body[shape1[c]]
    if _contact_responder(a, body_flags, mask) or _contact_responder(b, body_flags, mask):
        return
    if not (_row_free_sleeper(a, body_flags, response, mask) or _row_free_sleeper(b, body_flags, response, mask)):
        return
    relation = warmstart_history_relation(
        contact_generation, match_generation, contact_stream, history_generation, history_stream
    )
    source = int(-1)
    # The history must come from the step just before this one; an unrequested step in between breaks it.
    if history_step[0] != step_stamp[0] - 1:
        relation = 0
    if relation == 1:
        source = c
    elif relation == 2 and c < match_index.shape[0]:
        source = match_index[c]
    force = wp.vec3(0.0)
    if source >= 0 and source < history.shape[0]:
        force = history[source]
    contact_f[c] = wp.spatial_vector(force, wp.vec3(0.0))


@wp.kernel(enable_backward=False)
def _record_contact_forces(
    contact_count: wp.array[int],
    rigid_contact_max: int,
    contact_f: wp.array[wp.spatial_vector],
    contact_generation: wp.array[wp.int32],
    contact_stream: int,
    step_stamp: wp.array[int],
    history: wp.array[wp.vec3],
    history_generation: wp.array[wp.int32],
    history_stream: wp.array[wp.int32],
    history_step: wp.array[int],
):
    """Record each live contact's reported linear force and the contact set it belongs to."""
    c = wp.tid()
    if c == 0:
        history_generation[0] = contact_generation[0]
        history_stream[0] = contact_stream
        history_step[0] = step_stamp[0]
    if c < wp.min(contact_count[0], rigid_contact_max):
        history[c] = wp.spatial_top(contact_f[c])


@wp.kernel(enable_backward=False)
def _veto_unsafe_islands(
    parent: wp.array[int],
    supported: wp.array[int],
    incomplete: wp.array[int],
    reduction_overflow: wp.array[int],
    world: wp.array[int],
    overflow: wp.array[wp.bool],
    veto: wp.array[int],
):
    i = wp.tid()
    if supported[parent[i]] == 0 or incomplete[0] != 0 or reduction_overflow[0] != 0 or overflow[world[i]]:
        wp.atomic_max(veto, parent[i], 1)


@wp.kernel(enable_backward=False)
def _frozen_bodies(nodes: wp.array[int], awake: wp.array[int], asleep: wp.array[int], frozen: wp.array[int]):
    """Bodies whose poses, contacts and friction history repeat: asleep now and through the previous step."""
    i = wp.tid()
    frozen[i] = 0
    if nodes[i] >= 0 and awake[nodes[i]] == 0 and asleep[nodes[i]] >= 1:
        frozen[i] = 1


@wp.kernel(enable_backward=False)
def _contact_response_mask(
    nodes: wp.array[int],
    awake: wp.array[int],
    response: wp.array[int],
    mask: wp.array[int],
):
    i = wp.tid()
    mask[i] = response[i]
    if nodes[i] >= 0 and awake[nodes[i]] == 0:
        mask[i] = 0


@wp.kernel(enable_backward=False)
def _limit_coordinates(nodes: wp.array[int], awake: wp.array[int], source: wp.array[int], target: wp.array[int]):
    i = wp.tid()
    target[i] = source[i]
    if nodes[i] >= 0 and awake[nodes[i]] == 0:
        target[i] = -1


def _pinned_articulations(model, body_art, local_joints):
    """Articulations coupled to another articulation or to themselves by mimic or loop-closing rows.

    Those rows are built every step, so their owners never sleep.
    """
    pinned = np.zeros(model.articulation_count, dtype=np.int32)
    if not model.joint_count:
        return pinned
    joint_art = model.joint_articulation.numpy()

    def pin_joints(joints):
        arts = joint_art[joints[(joints >= 0) & (joints < model.joint_count)]]
        pinned[arts[arts >= 0]] = 1

    def pin_bodies(bodies):
        arts = body_art[bodies[bodies >= 0]]
        pinned[arts[arts >= 0]] = 1

    loops = np.flatnonzero(joint_art < 0)
    if local_joints is not None:
        # Standalone joints can change endpoints or detach on every step.
        loops = np.setdiff1d(loops, local_joints.numpy())
    pin_bodies(model.joint_parent.numpy()[loops])
    pin_bodies(model.joint_child.numpy()[loops])
    if model.joint_mimic_joint is not None:
        followers = np.flatnonzero(model.joint_mimic_joint.numpy() >= 0)
        pin_joints(followers)
        pin_joints(model.joint_mimic_joint.numpy()[followers])
    from .solver_steel import _joint_equality_rows  # noqa: PLC0415

    rows = _joint_equality_rows(model)
    if rows.size:
        pin_joints(model.mujoco.equality_constraint_joint1.numpy()[rows])
        pin_joints(model.mujoco.equality_constraint_joint2.numpy()[rows])
    return pinned


def _entity_arrays(model, flag, own_frequency, frequency_arts):
    """Model arrays at ``own_frequency`` or declaring ``flag`` (``joint_axis`` is per DOF), as ``(frequency, name, value)``.

    Only arrays with one row per entity are tracked, so coincident counts never mix owners.
    """
    arrays = []
    for name, spec in model.attribute_specs.items():
        if (
            spec.frequency not in frequency_arts
            or spec.assignment not in (None, Model.AttributeAssignment.MODEL)
            or spec.deprecated
        ):
            continue
        if spec.frequency != own_frequency and not int(spec.notify_flags or 0) & int(flag):
            continue
        value = _model_array(model, name)
        size = frequency_arts[spec.frequency].size
        if isinstance(value, wp.array) and value.ndim >= 1 and value.shape[0] == size and size > 0:
            arrays.append((spec.frequency, name, value))
    return arrays


def _model_array(model, name):
    """Return the model array registered as ``name``, resolving ``namespace:attribute`` names."""
    if ":" not in name:
        return vars(model).get(name)
    namespace, attribute = name.split(":", 1)
    return getattr(getattr(model, namespace, None), attribute, None)


@wp.kernel(enable_backward=False)
def _diff_update_f16(
    current: wp.array2d[wp.float16],
    snapshot: wp.array2d[wp.float16],
    arts: wp.array[int],
    row_width: int,
    changed: wp.array[int],
    unowned: wp.array[int],
):
    i = wp.tid()
    diff = int(0)
    for j in range(row_width):
        raw_a = current[i, j]
        a = wp.float32(raw_a)
        b = wp.float32(snapshot[i, j])
        if a != b and not (wp.isnan(a) and wp.isnan(b)):
            diff = 1
        snapshot[i, j] = raw_a
    if diff != 0:
        owner = arts[i]
        if owner >= 0:
            changed[owner] = 1
        else:
            unowned[0] = 1


@wp.kernel(enable_backward=False)
def _diff_update_f32(
    current: wp.array2d[wp.float32],
    snapshot: wp.array2d[wp.float32],
    arts: wp.array[int],
    row_width: int,
    changed: wp.array[int],
    unowned: wp.array[int],
):
    i = wp.tid()
    diff = int(0)
    for j in range(row_width):
        a = current[i, j]
        b = snapshot[i, j]
        if a != b and not (wp.isnan(a) and wp.isnan(b)):
            diff = 1
        snapshot[i, j] = a
    if diff != 0:
        owner = arts[i]
        if owner >= 0:
            changed[owner] = 1
        else:
            unowned[0] = 1


@wp.kernel(enable_backward=False)
def _diff_update_f64(
    current: wp.array2d[wp.float64],
    snapshot: wp.array2d[wp.float64],
    arts: wp.array[int],
    row_width: int,
    changed: wp.array[int],
    unowned: wp.array[int],
):
    i = wp.tid()
    diff = int(0)
    for j in range(row_width):
        a = current[i, j]
        b = snapshot[i, j]
        if a != b and not (wp.isnan(a) and wp.isnan(b)):
            diff = 1
        snapshot[i, j] = a
    if diff != 0:
        owner = arts[i]
        if owner >= 0:
            changed[owner] = 1
        else:
            unowned[0] = 1


@wp.kernel(enable_backward=False)
def _diff_update_u8(
    current: wp.array2d[wp.uint8],
    snapshot: wp.array2d[wp.uint8],
    arts: wp.array[int],
    row_width: int,
    changed: wp.array[int],
    unowned: wp.array[int],
):
    i = wp.tid()
    diff = int(0)
    for j in range(row_width):
        a = current[i, j]
        b = snapshot[i, j]
        if a != b:
            diff = 1
        snapshot[i, j] = a
    if diff != 0:
        owner = arts[i]
        if owner >= 0:
            changed[owner] = 1
        else:
            unowned[0] = 1


@wp.func
def _notification_is_global(unowned: wp.array[int], mask: wp.array[wp.bool], world_count: int):
    # A global collision boundary can support sleepers in every world.
    if mask:
        return unowned[0] != 0 or mask[world_count]
    return unowned[0] != 0


@wp.kernel(enable_backward=False)
def _wake_notified_arts(
    unowned: wp.array[int],
    mask: wp.array[wp.bool],
    world_count: int,
    world: wp.array[int],
    awake: wp.array[int],
    age: wp.array[float],
    asleep_steps: wp.array[int],
    requested: wp.array[int],
    valid: wp.array[int],
):
    i = wp.tid()
    if _notification_is_global(unowned, mask, world_count):
        if i == 0:
            valid[0] = 0
    elif mask:
        if not reset_world_selected(world[i], mask, world_count):
            return
    else:
        return
    if awake[i] == 0:
        requested[i] = 1
    awake[i] = 1
    age[i] = 0.0
    asleep_steps[i] = 0


@wp.kernel(enable_backward=False)
def _wake_notified_bodies(
    unowned: wp.array[int],
    mask: wp.array[wp.bool],
    world_count: int,
    world: wp.array[int],
    nodes: wp.array[int],
    body_awake: wp.array[int],
):
    i = wp.tid()
    if _notification_is_global(unowned, mask, world_count):
        body_awake[i] = 1
    elif mask:
        node = nodes[i]
        if node >= 0 and reset_world_selected(world[node], mask, world_count):
            body_awake[i] = 1


_DIFF_UPDATE_KERNELS = {
    "f16": _diff_update_f16,
    "f32": _diff_update_f32,
    "f64": _diff_update_f64,
    "u8": _diff_update_u8,
}
_VIEW_DTYPES = {
    "f16": wp.float16,
    "f32": wp.float32,
    "f64": wp.float64,
    "u8": wp.uint8,
}


def _scalar_view_kind(dtype) -> str:
    scalar = getattr(dtype, "_wp_scalar_type_", None) or dtype
    if scalar is wp.float16:
        return "f16"
    ctype = getattr(dtype, "_type_", None)
    if scalar is wp.float32 or ctype is ctypes.c_float:
        return "f32"
    if scalar is wp.float64 or ctype is ctypes.c_double:
        return "f64"
    return "u8"


def _view_as_2d(arr: wp.array, view_kind: str, row_width: int) -> tuple[wp.array, wp.array]:
    owner = arr if arr.is_contiguous else arr.contiguous()
    view = wp.array(
        ptr=owner.ptr,
        dtype=_VIEW_DTYPES[view_kind],
        shape=(owner.shape[0], row_width),
        device=owner.device,
        copy=False,
    )
    return owner, view


def _make_property_snapshot(name: str, value: wp.array, arts: wp.array):
    n = int(value.shape[0])
    view_kind = _scalar_view_kind(value.dtype)
    row_bytes = (int(value.size) // n) * wp.types.type_size_in_bytes(value.dtype)
    if view_kind == "f16":
        row_width = row_bytes // 2
    elif view_kind == "f32":
        row_width = row_bytes // 4
    elif view_kind == "f64":
        row_width = row_bytes // 8
    else:
        row_width = row_bytes
    snap_buf = wp.clone(value)
    _, snap_view = _view_as_2d(snap_buf, view_kind, row_width)
    return (name, tuple(value.shape), value.dtype, view_kind, row_width, snap_buf, snap_view, arts)
