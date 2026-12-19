# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reverse particle prediction and tetrahedral updates in SolverVBD."""

from __future__ import annotations

import copy
import functools
from bisect import bisect_left, bisect_right, insort

import warp as wp

from ...sim import Control, Model, State
from ..solver import _set_module_options_if_changed, particle_is_kinematic
from .particle_vbd_kernels import (
    TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE,
    _particle_correction,
    _scalar_native_evaluate_tet,
    _scalar_native_material,
    _scalar_native_stage_points,
    _scalar_native_stage_tet,
    _scalar_native_vertices,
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
def _make_tet_corrections(tiled: bool):
    """Replay the scalar or CUDA tiled element assembly for the correction adjoint."""
    width = TILE_SIZE_TRI_MESH_ELASTICITY_SOLVE if tiled else 1

    @wp.func(module="unique")
    def tet_block(
        i: int,
        lane: int,
        dt: float,
        pos: wp.array[wp.vec3],
        previous: wp.array[wp.vec3],
        inertia: wp.array[wp.vec3],
        mass: float,
        offsets: wp.array[int],
        adjacency: wp.array[int],
        indices: wp.array2d[int],
        poses: wp.array[wp.mat33],
        materials: wp.array2d[float],
    ):
        f = wp.vec3(0.0)
        h = wp.mat33(0.0)
        if wp.static(not tiled):
            f, h = _add_inertia(f, h, i, dt, pos, inertia, mass)
        # Warp replays the complete sum before differentiating the solve. Read each
        # entry directly so the reverse loop needs no history of the lookahead slots.
        for j in range(offsets[i] + 2 * lane, offsets[i + 1], 2 * width):
            t = adjacency[j]
            entry = wp.vec2i(t, adjacency[j + 1])
            tet = _scalar_native_stage_tet(
                entry, _scalar_native_material(t, materials), _scalar_native_vertices(t, indices), poses
            )
            if tet.active:
                if wp.static(tiled):
                    df, dh = evaluate_volumetric_neo_hookean_force_and_hessian(
                        t,
                        tet.order,
                        previous,
                        pos,
                        indices,
                        tet.pose,
                        tet.material[0],
                        tet.material[1],
                        tet.material[2],
                        dt,
                    )
                else:
                    points = _scalar_native_stage_points(tet, pos, previous)
                    df, dh = _scalar_native_evaluate_tet(
                        points, tet.order, tet.pose, tet.material[0], tet.material[1], tet.material[2], dt
                    )
                f += df
                h += dh
        if wp.static(tiled):
            # tile_sum uses the forward tile_reduce(add) tree and broadcasts its
            # adjoint to every lane. The tiled solve adds inertia after reduction.
            f = wp.tile_sum(wp.tile(f, preserve_type=True))[0]
            h = wp.tile_sum(wp.tile(h, preserve_type=True))[0]
            f, h = _add_inertia(f, h, i, dt, pos, inertia, mass)
        return f, h

    @wp.kernel(module="unique")
    def tet_corrections(
        dt: float,
        vertices: wp.array[int],
        flags: wp.array[int],
        pos: wp.array[wp.vec3],
        previous: wp.array[wp.vec3],
        inertia: wp.array[wp.vec3],
        mass: wp.array[float],
        offsets: wp.array[int],
        adjacency: wp.array[int],
        indices: wp.array2d[int],
        poses: wp.array[wp.mat33],
        materials: wp.array2d[float],
        corrections: wp.array[wp.vec3],
    ):
        tid = wp.tid()
        i = vertices[tid // width]
        lane = tid % width
        if vbd_particle_is_fixed(flags[i], mass[i]):
            # A fixed solve clears the displacement. Prescribed particles already
            # have zero displacement relative to their target.
            if lane == 0 and not particle_is_kinematic(flags[i]):
                corrections[i] = previous[i] - pos[i]
            return

        f, h = tet_block(i, lane, dt, pos, previous, inertia, mass[i], offsets, adjacency, indices, poses, materials)
        if lane == 0:
            dx, solved, _ = _particle_correction(f, h)
            if solved:
                corrections[i] = dx

    return tet_corrections, width


@wp.kernel(enable_backward=False)
def _restore_color(
    vertices: wp.array[int],
    sweep_starts: wp.array2d[wp.vec3],
    sweep: int,
    dt: float,
    q_grad: wp.array[wp.vec3],
    qd_grad: wp.array[wp.vec3],
    position_grad: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    correction_grad: wp.array[wp.vec3],
):
    i = vertices[wp.tid()]
    # Restore and seed the whole color before any neighbor reads it or
    # scatters gradients to it, including corners grouped by set_coloring().
    pos[i] = sweep_starts[sweep, i]
    seed = position_grad[i]
    if q_grad:
        seed += q_grad[i]
    if qd_grad:
        seed += qd_grad[i] / dt
    correction_grad[i] = seed


@wp.kernel(enable_backward=False)
def _reverse_prediction(
    dt: float,
    flags: wp.array[int],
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

    # Only a prescribed position breaks the identity path from start to end.
    # Otherwise the two start derivatives in (end - start) / dt cancel.
    if has_target and particle_is_kinematic(flags[i]):
        if target_grad:
            target_grad[i] += position_seed + velocity_seed / dt
        if start_grad:
            start_grad[i] -= velocity_seed / dt
        return

    if start_grad:
        start_grad[i] += position_seed
    if vbd_particle_is_fixed(flags[i], inv_mass[i]):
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


class ParticleStep:
    """Keep one particle step's inputs alive until Warp releases its backward callback."""

    def __init__(
        self,
        model: Model,
        state_in: State,
        state_out: State,
        control: Control | None,
        dt: float,
        iterations: int,
        tiled: bool,
        fast_math: bool,
    ):
        self.dt = dt
        self.iterations = iterations
        self.tiled = tiled
        self.fast_math = fast_math
        self.start = state_in.particle_q
        self.velocity = state_in.particle_qd
        self.force = state_in.particle_f
        self.target = control.particle_target_q if control is not None else None
        self.flags = model.particle_flags
        self.world = model.particle_world
        self.gravity = model.gravity
        self.inv_mass = model.particle_inv_mass
        self.q = state_out.particle_q
        self.qd = state_out.particle_qd
        self.colors = tuple(model.particle_color_groups) if iterations else ()
        if self.colors:
            self.mass = model.particle_mass
            self.poses = model.tet_poses
            self.materials = model.tet_materials
            self.indices = model.tet_indices
            self.adjacency = model.soft_mesh_adjacency_device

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

    def record(self, tape: wp.Tape, state_in: State, previous: ParticleStep | None) -> State:
        """Register the pullback and return a state with private working positions."""
        inputs = (self.start, self.velocity, self.force, self.gravity, self.inv_mass)
        if self.target is not None:
            inputs += (self.target,)
        if self.colors:
            inputs += (self.mass, self.poses, self.materials)
        outputs = (self.q, self.qd)
        self._check_outputs(previous, inputs, outputs)

        # The forward kernels overwrite particle_q. A private iterate keeps
        # earlier Warp launches and losses on state_in valid for backward.
        work = copy.copy(state_in)
        work.particle_q = wp.clone(self.start, requires_grad=False)
        self.flags = wp.clone(self.flags, requires_grad=False)
        self.saved_inv_mass = wp.clone(self.inv_mass, requires_grad=False)
        self.saved_force = wp.clone(self.force, requires_grad=False) if self.inv_mass.requires_grad else None
        if self.colors:
            self.previous = wp.clone(self.start, requires_grad=False)
            self.final = work.particle_q
            self.sweep_starts = wp.empty((self.iterations, self.start.size), dtype=wp.vec3, device=self.start.device)
            self.saved_mass = wp.clone(self.mass, requires_grad=False)
            self.saved_poses = wp.clone(self.poses, requires_grad=False)
            self.saved_materials = wp.clone(self.materials, requires_grad=False)

        arrays = [a for a in (*inputs, *outputs) if a.requires_grad]
        if wp.config.verify_autograd_array_access:
            for a in inputs:
                a.mark_read()
            for a in outputs:
                a.mark_write()
        tape.record_func(self.backward, arrays)
        return work

    def save_sweep(self, sweep: int, pos: wp.array[wp.vec3]) -> None:
        """Save the positions before the first color of this sweep overwrites them."""
        wp.copy(self.sweep_starts, pos, dest_offset=sweep * pos.size)

    def _reverse_sweeps(self) -> tuple[wp.array[wp.vec3], wp.array[wp.vec3] | None]:
        """Return the gradients through the initial iterate and the shared inertial target."""
        corrections, width = _make_tet_corrections(self.tiled)
        _set_module_options_if_changed({"fast_math": self.fast_math}, corrections.module)
        pos = wp.clone(self.final, requires_grad=False)
        position_grad = wp.zeros_like(pos)
        correction_grad = wp.empty_like(pos)
        inertia_grad = wp.zeros_like(pos) if self.iterations > 1 else None
        prediction = self.sweep_starts[0] if self.iterations > 1 else None
        # Restoring all colors leaves pos at the end of the preceding sweep.
        # Only the iterate gradient flows through those earlier solves.
        for sweep in reversed(range(self.iterations)):
            for vertices in reversed(self.colors):
                wp.launch(
                    _restore_color,
                    dim=vertices.size,
                    inputs=[vertices, self.sweep_starts, sweep, self.dt, self.q.grad, self.qd.grad, position_grad],
                    outputs=[pos, correction_grad],
                    device=pos.device,
                    record_tape=False,
                )
                # The additive correction preserves the identity path. Warp replays
                # the solve without storing its output and atomically accumulates
                # shared position and material derivatives.
                wp.launch(
                    corrections,
                    dim=vertices.size * width,
                    block_dim=width if self.tiled else None,
                    inputs=[
                        self.dt,
                        vertices,
                        self.flags,
                        pos,
                        self.previous,
                        prediction if sweep else None,
                        self.saved_mass,
                        self.adjacency.v_adj_tets_offsets,
                        self.adjacency.v_adj_tets,
                        self.indices,
                        self.saved_poses,
                        self.saved_materials,
                    ],
                    outputs=[None],
                    adjoint=True,
                    adj_inputs=[
                        None,
                        None,
                        None,
                        position_grad,
                        self.start.grad,
                        inertia_grad if sweep else None,
                        self.mass.grad,
                        None,
                        None,
                        None,
                        self.poses.grad,
                        self.materials.grad,
                    ],
                    adj_outputs=[correction_grad],
                    device=pos.device,
                    record_tape=False,
                )
        return position_grad, inertia_grad

    def backward(self) -> None:
        position_grad, inertia_grad = self._reverse_sweeps() if self.colors else (None, None)
        wp.launch(
            _reverse_prediction,
            dim=self.start.size,
            inputs=[
                self.dt,
                self.flags,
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
