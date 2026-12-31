# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reverse particle prediction and elastic updates in SolverVBD."""

from __future__ import annotations

import copy
import functools
import weakref
from bisect import bisect_left, bisect_right, insort

import numpy as np
import warp as wp

from ...sim import Control, Model, State
from ...utils.mesh import MeshAdjacencyData
from ..solver import _set_module_options_if_changed, particle_is_kinematic
from .particle_vbd_kernels import (
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    VBD_DEBUG_PRINTING_OPTIONS,
    _accumulate_bending,
    _accumulate_membrane,
    _particle_correction,
    _reduce_particle_tile,
    _scalar_native_evaluate_tet,
    _scalar_native_material,
    _scalar_native_stage_points,
    _scalar_native_stage_tet,
    _scalar_native_vertices,
    accumulate_spring_force_and_hessian,
    evaluate_volumetric_neo_hookean_force_and_hessian,
    vbd_particle_is_fixed,
)


@wp.func(inline=True)
def _add_inertia(
    f: wp.vec3,
    h: wp.mat33,
    i: int,
    dt: float,
    pos: wp.array[wp.vec3],
    inertia: wp.array[wp.vec3],
    mass: float,
):
    # On the first visit pos[i] is the prediction. Later visits keep that
    # target fixed while the iterate moves, so both derivatives matter.
    inv_dt_sq = 1.0 / (dt * dt)
    if inertia:
        f = f + mass * (inertia[i] - pos[i]) * inv_dt_sq
    return f, h + mass * inv_dt_sq * wp.identity(n=3, dtype=float)


@functools.cache
def _make_spring_accumulation():
    # Reuse the exact endpoint masks and atomic adds without enabling backward
    # on the forward solver's entire kernel module.
    return wp.kernel(accumulate_spring_force_and_hessian.func, module="unique", enable_backward=True)


@functools.cache
def _make_particle_corrections(tiled: bool, has_triangles: bool, has_edges: bool, has_tets: bool, has_springs: bool):
    """Replay the scalar or CUDA tiled element assembly for the correction adjoint."""
    # Spring sums are already per vertex. Only element assembly needs a full tile.
    width = TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE if tiled and (has_triangles or has_edges or has_tets) else 1
    use_cloth_tile = width > 1 and not has_tets and "connectivity" not in VBD_DEBUG_PRINTING_OPTIONS

    @wp.func(module="unique")
    def tet_block(
        i: int,
        lane: int,
        dt: float,
        pos: wp.array[wp.vec3],
        pos_prev: wp.array[wp.vec3],
        f: wp.vec3,
        h: wp.mat33,
        adjacency: MeshAdjacencyData,
        indices: wp.array2d[int],
        poses: wp.array[wp.mat33],
        materials: wp.array2d[float],
    ):
        # Warp replays the complete sum before differentiating the solve. Read each
        # entry directly so the reverse loop needs no history of the lookahead slots.
        offsets = adjacency.v_adj_tets_offsets
        entries = adjacency.v_adj_tets
        for j in range(offsets[i] + 2 * lane, offsets[i + 1], 2 * width):
            t = entries[j]
            entry = wp.vec2i(t, entries[j + 1])
            tet = _scalar_native_stage_tet(
                entry, _scalar_native_material(t, materials), _scalar_native_vertices(t, indices), poses
            )
            if tet.active:
                if wp.static(tiled):
                    df, dh = evaluate_volumetric_neo_hookean_force_and_hessian(
                        t,
                        tet.order,
                        pos_prev,
                        pos,
                        indices,
                        tet.pose,
                        tet.material[0],
                        tet.material[1],
                        tet.material[2],
                        dt,
                    )
                else:
                    points = _scalar_native_stage_points(tet, pos, pos_prev)
                    df, dh = _scalar_native_evaluate_tet(
                        points, tet.order, tet.pose, tet.material[0], tet.material[1], tet.material[2], dt
                    )
                f += df
                h += dh
        return f, h

    @wp.kernel(module="unique")
    def particle_corrections(
        dt: float,
        particle_ids_in_color: wp.array[int],
        particle_flags: wp.array[int],
        pos: wp.array[wp.vec3],
        pos_prev: wp.array[wp.vec3],
        inertia: wp.array[wp.vec3],
        mass: wp.array[float],
        adjacency: MeshAdjacencyData,
        tri_indices: wp.array2d[int],
        edge_indices: wp.array2d[int],
        tet_indices: wp.array2d[int],
        tri_poses: wp.array[wp.mat22],
        tri_materials: wp.array2d[float],
        tri_areas: wp.array[float],
        edge_rest_angle: wp.array[float],
        edge_rest_length: wp.array[float],
        edge_bending_properties: wp.array2d[float],
        tet_poses: wp.array[wp.mat33],
        tet_materials: wp.array2d[float],
        spring_forces: wp.array[wp.vec3],
        spring_hessians: wp.array[wp.mat33],
        corrections: wp.array[wp.vec3],
    ):
        tid = wp.tid()
        i = particle_ids_in_color[tid // width]
        lane = tid % width
        if vbd_particle_is_fixed(particle_flags[i], mass[i]):
            # The solver clears the displacement of fixed particles. Kinematic particles already
            # have zero displacement relative to their target.
            if lane == 0 and not particle_is_kinematic(particle_flags[i]):
                corrections[i] = pos_prev[i] - pos[i]
            return

        # Match the forward sum order. Scalar solves start with inertia.
        # Tiled solves reduce the element contributions before adding inertia.
        f = wp.vec3(0.0)
        h = wp.mat33(0.0)
        if wp.static(width == 1):
            f, h = _add_inertia(f, h, i, dt, pos, inertia, mass[i])
        if wp.static(has_triangles):
            f, h = _accumulate_membrane(
                i, dt, pos_prev, pos, tri_indices, tri_poses, tri_materials, tri_areas, adjacency, f, h, lane, width
            )
        if wp.static(has_edges):
            f, h = _accumulate_bending(
                i,
                dt,
                pos_prev,
                pos,
                edge_indices,
                edge_rest_angle,
                edge_rest_length,
                edge_bending_properties,
                adjacency,
                f,
                h,
                lane,
                width,
                use_cloth_tile,
            )
        if wp.static(has_tets):
            f, h = tet_block(i, lane, dt, pos, pos_prev, f, h, adjacency, tet_indices, tet_poses, tet_materials)
        if wp.static(width > 1):
            # The half-warp sum matches the 8, 4, 2, 1 reduction order of the
            # forward tet tile. Mixed tiles reduce all nine Hessian entries.
            f, h = _reduce_particle_tile(f, h, use_cloth_tile)
        if lane == 0:
            if wp.static(width > 1):
                f, h = _add_inertia(f, h, i, dt, pos, inertia, mass[i])
            if wp.static(has_springs):
                f += spring_forces[i]
                h += spring_hessians[i]
            dx, solved, _ = _particle_correction(f, h)
            if solved:
                corrections[i] = dx

    return particle_corrections, width


@wp.kernel(enable_backward=False)
def _restore_color(
    particle_ids_in_color: wp.array[int],
    iteration_starts: wp.array2d[wp.vec3],
    iteration: int,
    dt: float,
    q_grad: wp.array[wp.vec3],
    qd_grad: wp.array[wp.vec3],
    position_grad: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    correction_grad: wp.array[wp.vec3],
):
    i = particle_ids_in_color[wp.tid()]
    # Restore and seed the whole color before any neighbor reads it or
    # scatters gradients to it, including corners grouped by set_coloring().
    pos[i] = iteration_starts[iteration, i]
    seed = position_grad[i]
    if q_grad:
        seed += q_grad[i]
    if qd_grad:
        seed += qd_grad[i] / dt
    correction_grad[i] = seed


@wp.kernel(enable_backward=False)
def _reverse_prediction(
    dt: float,
    particle_flags: wp.array[int],
    world: wp.array[int],
    inv_mass: wp.array[float],
    force: wp.array[wp.vec3],
    has_target: bool,
    q_grad: wp.array[wp.vec3],
    qd_grad: wp.array[wp.vec3],
    position_grad: wp.array[wp.vec3],
    inertia_grad: wp.array[wp.vec3],
    retain_q: bool,
    retain_qd: bool,
    start_grad: wp.array[wp.vec3],
    velocity_grad: wp.array[wp.vec3],
    force_grad: wp.array[wp.vec3],
    target_grad: wp.array[wp.vec3],
    inv_mass_grad: wp.array[float],
    gravity_grad: wp.array[wp.vec3],
):
    i = wp.tid()
    position_seed = wp.vec3(0.0)
    velocity_seed = wp.vec3(0.0)
    if q_grad:
        position_seed = q_grad[i]
        if not retain_q:
            q_grad[i] = wp.vec3(0.0)
    if qd_grad:
        velocity_seed = qd_grad[i]
        if not retain_qd:
            qd_grad[i] = wp.vec3(0.0)

    if position_grad:
        position_seed += position_grad[i]
    if inertia_grad:
        position_seed += inertia_grad[i]

    # Only a kinematic target breaks the identity path from start to end.
    # Otherwise the two start derivatives in (end - start) / dt cancel.
    if has_target and particle_is_kinematic(particle_flags[i]):
        if target_grad:
            target_grad[i] += position_seed + velocity_seed / dt
        if start_grad:
            start_grad[i] -= velocity_seed / dt
        return

    if start_grad:
        start_grad[i] += position_seed
    if vbd_particle_is_fixed(particle_flags[i], inv_mass[i]):
        return

    vel_new_grad = velocity_seed + dt * position_seed
    if velocity_grad:
        velocity_grad[i] += vel_new_grad
    acceleration_grad = dt * vel_new_grad
    if force_grad:
        force_grad[i] += inv_mass[i] * acceleration_grad
    if inv_mass_grad:
        inv_mass_grad[i] += wp.dot(force[i], acceleration_grad)
    if gravity_grad:
        wp.atomic_add(gravity_grad, world[i], acceleration_grad)


def _correction_max_records(model: Model, width: int, include_surface: bool) -> int:
    """Bound the number of gradient scatters per target and lane in a correction."""
    adjacency = model.soft_mesh_adjacency

    def visits(offsets: np.ndarray) -> np.ndarray | int:
        if not offsets.size:
            return 0
        # Each adjacency entry stores an element index and a local corner.
        counts = np.diff(offsets).astype(np.int64) // 2
        return (counts + width - 1) // width

    triangles = visits(adjacency.v_adj_tris_offsets) if include_surface else 0
    edges = visits(adjacency.v_adj_edges_offsets) if include_surface else 0
    tets = visits(adjacency.v_adj_tets_offsets)
    # Each corner reads each position array once. Inertia reads pos once
    # more. Only triangle materials can exceed that bound, with two
    # stiffness checks and three parameter reads per triangle.
    # Maximize after summing. The busiest surface and volume vertices can differ.
    positions = 1 + 3 * triangles + 4 * (edges + tets)
    return int(max(np.max(positions), 5 * np.max(triangles)))


class ParticleAdjoint:
    """Share the backward kernels and their launch options between steps of one solver."""

    def __init__(
        self,
        model: Model,
        tiled: bool,
        include_surface: bool,
        fast_math: bool,
        deterministic: wp.DeterministicMode,
    ):
        self.include_surface = include_surface
        self.corrections, self.width = _make_particle_corrections(
            tiled,
            has_triangles=include_surface and model.tri_indices is not None,
            has_edges=include_surface and model.edge_indices is not None,
            has_tets=model.tet_indices is not None,
            has_springs=model.spring_count > 0,
        )
        self.springs = _make_spring_accumulation() if model.spring_count else None
        options = {"deterministic": deterministic, "deterministic_max_records": 0}
        self._module_options = {_reverse_prediction.module: options}
        options = options | {"fast_math": fast_math}
        if self.springs is not None:
            self._module_options[self.springs.module] = options
        if model.device.is_cuda and deterministic != wp.DeterministicMode.NOT_GUARANTEED:
            # Warp's static estimate counts just one visit to each adjacency loop.
            records = _correction_max_records(model, self.width, include_surface)
            options = options | {"deterministic_max_records": records}
        self._module_options[self.corrections.module] = options
        self.apply_module_options()

    def apply_module_options(self) -> None:
        # Cached Warp modules may have been used by another solver since recording.
        for module, options in self._module_options.items():
            _set_module_options_if_changed(options, module)


class ParticleStep:
    """Keep one particle step's inputs alive until Warp releases its backward callback."""

    # All VBD steps on a tape share the same array ranges. Weak references
    # let Warp release the steps when the tape is reset or discarded.
    _last_by_tape = weakref.WeakValueDictionary()

    def __init__(
        self,
        model: Model,
        state_in: State,
        state_out: State,
        control: Control | None,
        dt: float,
        iterations: int,
        adjoint: ParticleAdjoint,
    ):
        self.dt = dt
        self.iterations = iterations
        self.adjoint = adjoint
        self.start = state_in.particle_q
        self.velocity = state_in.particle_qd
        self.force = state_in.particle_f
        self.target = control.particle_target_q if control is not None else None
        self.particle_flags = model.particle_flags
        self.world = model.particle_world
        self.gravity = model.gravity
        self.inv_mass = model.particle_inv_mass
        self.q = state_out.particle_q
        self.qd = state_out.particle_qd
        self.colors = tuple(model.particle_color_groups) if iterations else ()
        if self.colors:
            self.mass = model.particle_mass
            # Soft grids can have surface connectivity even when the forward
            # tile omits all surface terms. Skip their snapshots and replay too.
            include_surface = adjoint.include_surface
            self.tri_indices = model.tri_indices if include_surface else None
            self.edge_indices = model.edge_indices if include_surface else None
            self.tet_indices = model.tet_indices
            surface = (
                model.tri_poses,
                model.tri_materials,
                model.tri_areas,
                model.edge_rest_angle,
                model.edge_rest_length,
                model.edge_bending_properties,
            )
            if not include_surface:
                surface = (None,) * len(surface)
            self.element_parameters = (*surface, model.tet_poses, model.tet_materials)
            self.adjacency = model.soft_mesh_adjacency_device
            self.spring_count = model.spring_count
            self.spring_parameters = ()
            if self.spring_count:
                self.spring_parameters = (model.spring_rest_length, model.spring_stiffness, model.spring_damping)
                self.spring_indices = model.spring_indices
                self.particle_colors = model.particle_colors

    def _check_outputs(self, previous: ParticleStep | None, inputs, outputs):
        # Count overlapping byte ranges without scanning every earlier step.
        # Repeated reads (e.g. a shared force) are fine, but an output could
        # overwrite an earlier loss's inputs even through a different view.
        self._starts = previous._starts if previous is not None else []
        self._ends = previous._ends if previous is not None else []
        current = []
        for array in (*inputs, *outputs):
            start = array.ptr
            end = start + wp.types.type_size_in_bytes(array.dtype)
            for size, stride in zip(array.shape, array.strides, strict=True):
                offset = (size - 1) * stride
                start += min(0, offset)
                end += max(0, offset)
            if array is self.q or array is self.qd:
                overlaps = bisect_left(self._starts, end) > bisect_right(self._ends, start)
                if overlaps or any(start < hi and lo < end for lo, hi in current):
                    raise ValueError("Recording SolverVBD requires fresh, non-overlapping particle outputs")
            current.append((start, end))
        for start, end in current:
            insort(self._starts, start)
            insort(self._ends, end)

    def record(self, tape: wp.Tape, state_in: State) -> State:
        """Register the backward callback and return a state with a copy of the particle positions."""
        inputs = (self.start, self.velocity, self.force, self.gravity, self.inv_mass)
        if self.target is not None:
            inputs += (self.target,)
        if self.colors:
            inputs += (self.mass, *self.spring_parameters)
            inputs += tuple(a for a in self.element_parameters if a is not None)
        outputs = (self.q, self.qd)
        tape_ref = weakref.ref(tape)
        self._check_outputs(self._last_by_tape.get(tape_ref), inputs, outputs)

        # The forward kernels overwrite particle_q. Work on a copy so earlier
        # Warp launches and losses can still read the input positions during backward.
        work = copy.copy(state_in)
        work.particle_q = wp.clone(self.start, requires_grad=False)
        self.particle_flags = wp.clone(self.particle_flags, requires_grad=False)
        self.saved_inv_mass = wp.clone(self.inv_mass, requires_grad=False)
        self.saved_force = wp.clone(self.force, requires_grad=False) if self.inv_mass.requires_grad else None
        if self.colors:
            self.pos_prev = wp.clone(self.start, requires_grad=False)
            self.final = work.particle_q
            self.iteration_starts = wp.empty(
                (self.iterations, self.start.size), dtype=wp.vec3, device=self.start.device
            )
            self.saved_mass = wp.clone(self.mass, requires_grad=False)
            self.saved_element_parameters = tuple(
                wp.clone(a, requires_grad=False) if a is not None else None for a in self.element_parameters
            )
            if self.spring_count:
                self.saved_spring_parameters = tuple(wp.clone(a, requires_grad=False) for a in self.spring_parameters)
                self.spring_forces = wp.empty_like(self.iteration_starts)
                self.spring_hessians = wp.empty(self.iteration_starts.shape, dtype=wp.mat33, device=self.start.device)

        arrays = [a for a in (*inputs, *outputs) if a.requires_grad]
        if wp.config.verify_autograd_array_access:
            for a in inputs:
                a.mark_read()
            for a in outputs:
                a.mark_write()
        tape.record_func(self.backward, arrays)
        self._last_by_tape[tape_ref] = self
        return work

    def save_iteration_start(self, iteration: int, pos: wp.array[wp.vec3]) -> None:
        """Save the positions before the first color of this iteration overwrites them."""
        wp.copy(self.iteration_starts, pos, dest_offset=iteration * pos.size)

    def save_spring_sums(self, iteration: int, forces: wp.array[wp.vec3], hessians: wp.array[wp.mat33]) -> None:
        """Keep the exact atomic sums used by the solve, including their rounding."""
        # Each color writes only its own rows, so the final buffers hold every color's inputs.
        wp.copy(self.spring_forces, forces, dest_offset=iteration * forces.size)
        wp.copy(self.spring_hessians, hessians, dest_offset=iteration * hessians.size)

    def _reverse_iterations(self) -> tuple[wp.array[wp.vec3], wp.array[wp.vec3] | None]:
        """Return the gradients through the initial iterate and the shared inertial target."""
        width = self.adjoint.width
        pos = wp.clone(self.final, requires_grad=False)
        position_grad = wp.zeros_like(pos)
        correction_grad = wp.empty_like(pos)
        inertia_grad = wp.zeros_like(pos) if self.iterations > 1 else None
        prediction = self.iteration_starts[0] if self.iterations > 1 else None
        block_dim = None
        if pos.device.is_cuda and (width > 1 or self.tri_indices is not None or self.edge_indices is not None):
            # Four independent half-warps per block for tiled solves. Scalar
            # cloth also benefits from spreading a color over more SMs.
            block_dim = 64
        # Warp requires a struct for the adjoint even though connectivity is discrete.
        adjacency_grad = MeshAdjacencyData()
        element_grads = [a.grad if a is not None else None for a in self.element_parameters]
        force_grad = hessian_grad = None
        if self.spring_count:
            force_grad = wp.empty_like(pos)
            hessian_grad = wp.empty(pos.size, dtype=wp.mat33, device=pos.device)
            spring_grads = [a.grad for a in self.spring_parameters]

        # Pack the shared element arrays and their adjoints once. Only the
        # inputs for each iteration and the current color change during replay.
        reverse_corrections = wp.launch(
            self.adjoint.corrections,
            dim=width,
            block_dim=block_dim,
            inputs=[
                self.dt,
                None,  # particle_ids_in_color
                self.particle_flags,
                pos,
                self.pos_prev,
                prediction,
                self.saved_mass,
                self.adjacency,
                self.tri_indices,
                self.edge_indices,
                self.tet_indices,
                *self.saved_element_parameters,
                None,  # spring_forces
                None,  # spring_hessians
            ],
            outputs=[None],
            adjoint=True,
            adj_inputs=[
                None,
                None,
                None,
                position_grad,
                self.start.grad,
                inertia_grad,
                self.mass.grad,
                adjacency_grad,
                None,
                None,
                None,
                *element_grads,
                force_grad,
                hessian_grad,
            ],
            adj_outputs=[correction_grad],
            device=pos.device,
            record_tape=False,
            record_cmd=True,
        )

        # Restoring all colors leaves pos at the end of the preceding iteration.
        # Only the iterate gradient flows through those earlier solves.
        for iteration in reversed(range(self.iterations)):
            if iteration == 0 and prediction is not None:
                reverse_corrections.set_param_by_name("inertia", None)
                reverse_corrections.set_param_by_name("inertia", None, adjoint=True)
            if self.spring_count:
                reverse_corrections.set_param_by_name("spring_forces", self.spring_forces[iteration])
                reverse_corrections.set_param_by_name("spring_hessians", self.spring_hessians[iteration])
                # Each row belongs to just one color, so one reset per iteration suffices.
                force_grad.zero_()
                hessian_grad.zero_()
            for color in reversed(range(len(self.colors))):
                particle_ids_in_color = self.colors[color]
                wp.launch(
                    _restore_color,
                    dim=particle_ids_in_color.size,
                    inputs=[
                        particle_ids_in_color,
                        self.iteration_starts,
                        iteration,
                        self.dt,
                        self.q.grad,
                        self.qd.grad,
                        position_grad,
                    ],
                    outputs=[pos, correction_grad],
                    device=pos.device,
                    record_tape=False,
                )
                reverse_corrections.set_param_by_name("particle_ids_in_color", particle_ids_in_color)
                reverse_corrections.set_dim(particle_ids_in_color.size * width)
                # The additive correction preserves the identity path. Warp
                # accumulates shared position and material derivatives atomically.
                reverse_corrections.launch()
                if self.spring_count:
                    # Reverse the current endpoints before restoring the next color.
                    # Damping also reads the positions before the kinematic targets were applied.
                    wp.launch(
                        self.adjoint.springs,
                        dim=self.spring_count,
                        inputs=[
                            self.dt,
                            color,
                            self.pos_prev,
                            pos,
                            self.particle_colors,
                            self.spring_count,
                            self.spring_indices,
                            *self.saved_spring_parameters,
                        ],
                        outputs=[None, None],
                        adjoint=True,
                        adj_inputs=[None, None, self.start.grad, position_grad, None, None, None, *spring_grads],
                        adj_outputs=[force_grad, hessian_grad],
                        device=pos.device,
                        record_tape=False,
                    )
        return position_grad, inertia_grad

    def backward(self) -> None:
        self.adjoint.apply_module_options()
        position_grad, inertia_grad = self._reverse_iterations() if self.colors else (None, None)
        wp.launch(
            _reverse_prediction,
            dim=self.start.size,
            inputs=[
                self.dt,
                self.particle_flags,
                self.world,
                self.saved_inv_mass,
                self.saved_force,
                self.target is not None,
                self.q.grad,
                self.qd.grad,
                position_grad,
                inertia_grad,
                self.q.retain_grad,
                self.qd.retain_grad,
            ],
            outputs=[
                self.start.grad,
                self.velocity.grad,
                self.force.grad,
                self.target.grad if self.target is not None else None,
                self.inv_mass.grad if self.saved_force is not None else None,
                self.gravity.grad,
            ],
            device=self.start.device,
            record_tape=False,
        )
