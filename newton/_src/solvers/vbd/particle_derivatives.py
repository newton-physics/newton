# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reverse the particle prediction in SolverVBD."""

from __future__ import annotations

import copy
from bisect import bisect_left, bisect_right, insort

import warp as wp

from ...sim import Control, Model, State
from ..solver import particle_is_kinematic
from .particle_vbd_kernels import vbd_particle_is_fixed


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


class ParticlePrediction:
    """Keep one prediction's inputs alive until Warp releases its backward callback."""

    def __init__(self, model: Model, state_in: State, state_out: State, control: Control | None, dt: float):
        self.dt = dt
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

    def _check_outputs(self, previous: ParticlePrediction | None, inputs, outputs):
        # Count overlapping byte ranges without scanning every earlier step.
        # Repeated reads (e.g. a shared force) are fine, but an output could
        # overwrite an earlier loss's inputs even through a different view.
        self._starts = previous._starts if previous is not None else []
        self._ends = previous._ends if previous is not None else []
        current = []
        for array in (*inputs, *outputs):
            last = array.ptr + (array.size - 1) * array.strides[0]
            start = min(array.ptr, last)
            end = max(array.ptr, last) + wp.types.type_size_in_bytes(array.dtype)
            if array is self.q or array is self.qd:
                overlaps = bisect_left(self._starts, end) > bisect_right(self._ends, start)
                if overlaps or any(start < hi and lo < end for lo, hi in current):
                    raise ValueError("Recording SolverVBD requires fresh, non-overlapping particle outputs")
            current.append((start, end))
        for start, end in current:
            insort(self._starts, start)
            insort(self._ends, end)

    def record(self, tape: wp.Tape, state_in: State, previous: ParticlePrediction | None) -> State:
        """Register the pullback and return a state with private working positions."""
        inputs = (self.start, self.velocity, self.force, self.gravity, self.inv_mass)
        if self.target is not None:
            inputs += (self.target,)
        outputs = (self.q, self.qd)
        self._check_outputs(previous, inputs, outputs)

        # The forward kernels overwrite particle_q. A private iterate keeps
        # earlier Warp launches and losses on state_in valid for backward.
        work = copy.copy(state_in)
        work.particle_q = wp.clone(self.start, requires_grad=False)
        self.flags = wp.clone(self.flags, requires_grad=False)
        self.saved_inv_mass = wp.clone(self.inv_mass, requires_grad=False)
        self.saved_force = wp.clone(self.force, requires_grad=False) if self.inv_mass.requires_grad else None

        arrays = [a for a in (*inputs, *outputs) if a.requires_grad]
        if wp.config.verify_autograd_array_access:
            for a in inputs:
                a.mark_read()
            for a in outputs:
                a.mark_write()
        tape.record_func(self.backward, arrays)
        return work

    def backward(self) -> None:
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
