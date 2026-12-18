# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""GPU-resident sleeping patches for implicit MPM."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

from ....core.reset import normalize_reset_world_mask, reset_world_selected
from ..solver_implicit_mpm import _parse_grid_basis_name


@wp.struct
class _PatchTable:
    positions: wp.array[wp.vec3]
    worlds: wp.array[int]
    slots: wp.array[int]
    particle_slot: wp.array[int]
    requested: wp.array[int]
    size: float


@wp.func
def _coordinates(position: wp.vec3, size: float):
    return wp.vec3i(
        int(wp.floor(position[0] / size)), int(wp.floor(position[1] / size)), int(wp.floor(position[2] / size))
    )


@wp.func
def _patch_coordinates(table: _PatchTable, particle: int):
    return _coordinates(table.positions[particle], table.size)


@wp.func
def _patch_world(table: _PatchTable, particle: int):
    world = int(0)
    if table.worlds:
        world = table.worlds[particle]
    return world


@wp.func
def _patch_hash(coordinates: wp.vec3i, world: int, mask: int):
    value = (
        wp.uint32(coordinates[0]) * wp.uint32(73856093)
        ^ wp.uint32(coordinates[1]) * wp.uint32(19349663)
        ^ wp.uint32(coordinates[2]) * wp.uint32(83492791)
        ^ wp.uint32(world) * wp.uint32(-1640531535)
    )
    return int(value & wp.uint32(mask))


@wp.func
def _find_patch(table: _PatchTable, coordinates: wp.vec3i, world: int):
    mask = table.slots.shape[0] - 1
    slot = _patch_hash(coordinates, world, mask)
    for _ in range(table.slots.shape[0]):
        representative = table.slots[slot]
        if representative < 0:
            return -1
        if _patch_coordinates(table, representative) == coordinates and _patch_world(table, representative) == world:
            return slot
        slot = (slot + 1) & mask
    return -1


@wp.kernel(enable_backward=False)
def _request_patches(
    table: _PatchTable,
    flags: wp.array[int],
    mass: wp.array[float],
    velocity: wp.array[wp.vec3],
    force: wp.array[wp.vec3],
    wake: wp.array[wp.bool],
    speed: float,
    delay: float,
    dt: float,
    quiet: wp.array[float],
):
    i = wp.tid()
    table.particle_slot[i] = -1
    if (flags[i] & newton.ParticleFlags.ACTIVE) == 0 or not wp.isfinite(table.positions[i]):
        return
    coords = _patch_coordinates(table, i)
    world = _patch_world(table, i)
    mask = table.slots.shape[0] - 1
    slot = _patch_hash(coords, world, mask)
    # One representative per occupied patch. At most half the table can be occupied.
    for _ in range(table.slots.shape[0]):
        owner = wp.atomic_cas(table.slots, slot, -1, i)
        if owner < 0 or (_patch_world(table, owner) == world and _patch_coordinates(table, owner) == coords):
            break
        slot = (slot + 1) & mask
    table.particle_slot[i] = slot

    moving = wp.length(velocity[i]) > speed or (force and wp.length_sq(force[i]) > 0.0)
    if moving or mass[i] == 0.0 or (wake and wake[i]):
        # Only a fresh request restarts the delay for every particle in the patch.
        wp.atomic_max(table.requested, slot, 2)
    elif quiet[i] < delay:
        quiet[i] += dt
        wp.atomic_max(table.requested, slot, 1)


@wp.kernel(enable_backward=False)
def _mark_support(
    table: _PatchTable, gravity: wp.array[wp.vec3], particle_world: wp.array[int], support: wp.array[int]
):
    slot = wp.tid()
    owner = table.slots[slot]
    if owner < 0 or table.requested[slot] == 0:
        return
    coords = _patch_coordinates(table, owner)
    world = _patch_world(table, owner)
    # Wake the occupied column above disturbed material along the dominant gravity axis.
    # Promoting the entire support layer would spread activity sideways every step.
    g = gravity[particle_world[owner]]
    axis = int(wp.argmax(wp.abs(g)))
    up = wp.vec3i(0)
    up[axis] = -int(wp.sign(g[axis]))
    while True:
        # A patch spans the velocity stencil, so one layer covers all shared nodes.
        above = int(-1)
        for x in range(-1, 2):
            for y in range(-1, 2):
                for z in range(-1, 2):
                    offset = wp.vec3i(x, y, z)
                    other = _find_patch(table, coords + offset, world)
                    if other >= 0 and table.requested[other] == 0:
                        if g[axis] != 0.0 and offset == up:
                            above = other
                        else:
                            wp.atomic_max(support, other, 1)
        # A promoted patch (2) takes precedence over stationary support (1).
        if above < 0 or wp.atomic_max(support, above, 2) == 2:
            break
        coords += up


@wp.kernel(enable_backward=False)
def _apply_activity(
    table: _PatchTable,
    support: wp.array[int],
    flags: wp.array[int],
    mass: wp.array[float],
    inv_mass: wp.array[float],
    model_flags: wp.array[int],
    saved_mass: wp.array[wp.vec2],
    velocity: wp.array[wp.vec3],
    gradient: wp.array[wp.mat33],
    saved_q: wp.array[wp.vec3],
    saved_qd: wp.array[wp.vec3],
    saved_grad: wp.array[wp.mat33],
    pinned: wp.array[wp.bool],
    quiet_time: wp.array[float],
):
    i = wp.tid()
    slot = table.particle_slot[i]
    if slot >= 0 and table.requested[slot] == 2:
        quiet_time[i] = 0.0
    quiet = slot >= 0 and table.requested[slot] == 0 and support[slot] != 2
    pin = quiet and support[slot] == 1
    pinned[i] = pin
    model_flags[i] = wp.where(quiet and not pin, flags[i] & ~newton.ParticleFlags.ACTIVE, flags[i])
    if pin:
        saved_mass[i] = wp.vec2(mass[i], inv_mass[i])
        mass[i] = 0.0
        inv_mass[i] = 0.0
        saved_q[i] = table.positions[i]
        saved_qd[i] = velocity[i]
        saved_grad[i] = gradient[i]
        velocity[i] = wp.vec3(0.0)
        gradient[i] = wp.mat33(0.0)


@wp.kernel(enable_backward=False)
def _restore_support(
    pinned: wp.array[wp.bool],
    saved_mass: wp.array[wp.vec2],
    mass: wp.array[float],
    inv_mass: wp.array[float],
    saved_q: wp.array[wp.vec3],
    saved_qd: wp.array[wp.vec3],
    saved_grad: wp.array[wp.mat33],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    gradient: wp.array[wp.mat33],
):
    i = wp.tid()
    if pinned[i]:
        mass[i] = saved_mass[i][0]
        inv_mass[i] = saved_mass[i][1]
        if q:
            q[i] = saved_q[i]
            qd[i] = saved_qd[i]
            gradient[i] = saved_grad[i]
        pinned[i] = False


@wp.kernel(enable_backward=False)
def _reset_timers(worlds: wp.array[int], mask: wp.array[wp.bool], delay: float, quiet: wp.array[float]):
    i = wp.tid()
    if reset_world_selected(worlds[i], mask, mask.shape[0] - 1):
        quiet[i] = delay


class ParticleSleeping:
    """Approximate a settled bed with awake patches surrounded by stationary material.

    .. experimental::

        For standalone, in-place PIC on sparse or fixed grids with grid strain and contact bases.
        The helper owns the particle flags and temporarily pins support masses.
        Densities may change between steps. Start and reset with settled material. Supply a wake
        mask covering swept colliders, contact margins and unsettled material.
        Requested patches also wake the contiguous column above them along the
        dominant gravity axis. Cover lateral undercuts and gaps explicitly.
        A narrow mask can change contact forces and sleeping can suppress creep.

    For a fixed grid, construct the solver with all particles that may wake
    active before calling :meth:`pre_step`. The initial grid bounds never grow.
    For a rebuildable sparse grid with a bounded initial active set, construct
    the solver between :meth:`pre_step` and :meth:`post_step` so it sees the mask.

    Pair each successful :meth:`pre_step` with :meth:`post_step` even if construction or
    stepping raises. Notify the solver after applying the mask and after restoring the model.

    .. code-block:: python

        sleeping.pre_step(state, dt, wake=wake_mask)
        try:
            solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
            solver.step(state, state, None, None, dt)
        finally:
            sleeping.post_step(state)
            solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)

    With the default flags, ``solver.extract_particle_surface()`` excludes collider
    particles. Call it before :meth:`post_step` for the solve mask or after the
    second notification for the restored bed. Capture the notifications with
    the step and any extraction.

    Args:
        model: Model whose particle arrays the helper owns.
        config: Configuration used to construct the implicit MPM solver.
        velocity_threshold: Speed above which a particle wakes its patch [m/s].
        sleep_time: Time a previously moving patch stays awake after motion stops [s].
    """

    def __init__(
        self,
        model: newton.Model,
        config: newton.solvers.SolverImplicitMPM.Config,
        *,
        velocity_threshold: float = 0.01,
        sleep_time: float = 0.5,
    ):
        if not all(math.isfinite(x) and x >= 0 for x in (velocity_threshold, sleep_time)):
            raise ValueError("Velocity threshold and sleep time must be finite and nonnegative.")
        if config.integration_scheme != "pic" or model.requires_grad:
            raise ValueError("Sleeping requires PIC integration without gradients.")
        if config.grid_type == "dense":
            raise ValueError("Sleeping does not support dynamic dense grids. Use a sparse or fixed grid.")
        if config.strain_basis.startswith("pic") or config.collider_basis.startswith("pic"):
            raise ValueError("Sleeping requires grid strain and contact bases.")
        n, device = model.particle_count, model.device
        if not n or np.any(
            model.particle_flags.numpy() & int(newton.ParticleFlags.PROXY | newton.ParticleFlags.KINEMATIC)
        ):
            raise ValueError("Sleeping requires ordinary MPM particles.")
        if not math.isfinite(config.voxel_size) or config.voxel_size <= 0.0:
            raise ValueError("Sleeping requires a positive finite voxel size.")
        self._model = model
        self._speed = velocity_threshold
        self._delay = sleep_time
        self._flags = wp.clone(model.particle_flags)
        self._mass = model.particle_mass
        self._inv_mass = model.particle_inv_mass
        self._saved_mass = wp.empty(n, dtype=wp.vec2, device=device)
        self._quiet = wp.full(n, sleep_time, dtype=float, device=device)
        self._pinned = wp.zeros(n, dtype=wp.bool, device=device)
        self._q = wp.empty_like(model.particle_q)
        self._qd = wp.empty_like(model.particle_qd)
        self._grad = wp.empty(n, dtype=wp.mat33, device=device)
        table = self._table = _PatchTable()
        if config.separate_worlds and model.world_count > 1:
            table.worlds = model.particle_world
        family, degree, _ = _parse_grid_basis_name(config.velocity_basis)
        table.size = (degree + 1 if family == "B" else 2) * config.voxel_size
        table.slots = wp.empty(1 << (2 * n - 1).bit_length(), dtype=int, device=device)
        table.particle_slot = wp.empty(n, dtype=int, device=device)
        table.requested = wp.empty_like(table.slots)
        self._support = wp.empty_like(table.slots)

    def pre_step(self, state: newton.State, dt: float, *, wake: wp.array[wp.bool] | None = None) -> None:
        """Classify patches and pin the support layer before an in-place step.

        Args:
            state: State whose particle velocities and gradients may be temporarily zeroed.
            dt: Step duration [s].
            wake: Optional boolean request per particle. A request, external force or
                speed above the threshold wakes the whole patch and restarts the timer.
        """
        m, table = self._model, self._table
        if state.particle_q.shape != self._flags.shape or state.particle_q.device != m.device:
            raise ValueError("State must match the model particle count and device.")
        if wake is not None and (wake.dtype != wp.bool or wake.shape != self._flags.shape or wake.device != m.device):
            raise ValueError("wake must be a boolean array matching the model particles and device.")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        table.positions = state.particle_q
        table.slots.fill_(-1)
        table.requested.zero_()
        self._support.zero_()
        wp.launch(
            _request_patches,
            m.particle_count,
            inputs=[
                table,
                self._flags,
                self._mass,
                state.particle_qd,
                state.particle_f,
                wake,
                self._speed,
                self._delay,
                dt,
                self._quiet,
            ],
            device=m.device,
        )
        wp.launch(
            _mark_support,
            table.slots.shape[0],
            inputs=[table, m.gravity, m.particle_world, self._support],
            device=m.device,
        )
        wp.launch(
            _apply_activity,
            m.particle_count,
            inputs=[
                table,
                self._support,
                self._flags,
                self._mass,
                self._inv_mass,
                m.particle_flags,
                self._saved_mass,
                state.particle_qd,
                state.mpm.particle_qd_grad,
                self._q,
                self._qd,
                self._grad,
                self._pinned,
                self._quiet,
            ],
            device=m.device,
        )

    def post_step(self, state: newton.State) -> None:
        """Restore support state and model properties. Notify the solver of ``ModelFlags.PARTICLE_PROPERTIES`` next."""
        self._restore(state)

    def _restore(self, state: newton.State | None) -> None:
        self._model.particle_flags.assign(self._flags)
        wp.launch(
            _restore_support,
            self._model.particle_count,
            inputs=[
                self._pinned,
                self._saved_mass,
                self._mass,
                self._inv_mass,
                self._q,
                self._qd,
                self._grad,
                state.particle_q if state is not None else None,
                state.particle_qd if state is not None else None,
                state.mpm.particle_qd_grad if state is not None else None,
            ],
            device=self._model.device,
        )

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Mark selected worlds as settled without a grace period.

        On the next classification only motion, external forces and wake requests
        keep patches awake, including the material directly above them.

        Call alongside :meth:`~newton.solvers.SolverImplicitMPM.reset` to reset
        solver history. The next :meth:`pre_step` updates particle flags and masses.

        Args:
            world_mask: Optional Warp boolean array on the model device with shape
                ``(model.world_count + 1,)``. The last entry selects global particles
                (world ``-1``). ``None`` selects all particles.
        """
        m = self._model
        mask = normalize_reset_world_mask(world_mask, world_count=m.world_count, device=m.device)
        if mask is None:
            self._quiet.fill_(self._delay)
        else:
            wp.launch(
                _reset_timers,
                m.particle_count,
                inputs=[m.particle_world, mask, self._delay, self._quiet],
                device=m.device,
            )

    def restore(self) -> None:
        """Restore the saved particle flags, masses and inverse masses on the model."""
        self._restore(None)
