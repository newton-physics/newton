# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""GPU-resident particle history with a per-world hash table of world-XY tiles.

Departed particles are stored in a fixed pool of records chained into one list per tile; the tile-to-list map is an
open-addressing hash table per world. Simulation slots and records are handed out by atomic recycle stacks with a
bump pointer, so resetting a world is constant time. All launches have fixed sizes and no host reads, so the update
can be recorded in a CUDA graph with the rest of the physics step. Capacity problems set bits in a per-world error
array that :meth:`ParticleStateCache.check_errors` reports on request.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

from .particle_cache_kernels import (
    ERROR_RECORDS,
    ERROR_TILES,
    TILE_OFFSET,
    TILE_RANGE,
    ParticleState,
    apply_transitions,
    clear_tile_tables,
    compute_tile_begins,
    finalize_update,
    generate_fresh_tiles,
    plan_transitions,
    reset_worlds,
    restore_entering_tiles,
    save_outgoing,
)

PARTICLE_FIELDS = {
    "q": wp.vec3,
    "qd": wp.vec3,
    "grad": wp.mat33,
    "elastic": wp.mat33,
    "plastic": float,
    "stress": wp.mat33,
    "transform": wp.mat33,
    "mass": float,
    "radius": float,
    "flags": int,
}


CACHE_PROPERTIES = {
    "particle_qd": "qd",
    "particle_qd_grad": "grad",
    "particle_elastic_strain": "elastic",
    "particle_Jp": "plastic",
    "particle_stress": "stress",
    "particle_transform": "transform",
}
"""Particle properties a record may keep, by their state attribute name, and the record field that holds them."""


MATERIAL_KEYS = (
    "young_modulus",
    "poisson_ratio",
    "friction",
    "damping",
    "yield_pressure",
    "tensile_yield_ratio",
    "yield_stress",
    "hardening",
    "dilatancy",
    "viscosity",
    "hardening_rate",
    "softening_rate",
)


def allocate_particle_state(count: int, device: wp.Device, cache_property=None) -> ParticleState:
    """Allocate the particle fields needed to resume the material solve.

    Args:
        count: Number of particles.
        device: Device of the arrays.
        cache_property: Names from :data:`CACHE_PROPERTIES` to allocate; the others stay empty. None allocates all.
            Position, mass, radius and flags are always allocated.
    """
    skipped = (
        set()
        if cache_property is None
        else {CACHE_PROPERTIES[name] for name in set(CACHE_PROPERTIES) - set(cache_property)}
    )
    data = ParticleState()
    for name, dtype in PARTICLE_FIELDS.items():
        setattr(data, name, wp.empty(0 if name in skipped else count, dtype=dtype, device=device))
    return data


@wp.kernel(enable_backward=False)
def clamp_particle_state(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], size: float):
    """Keep settling particles inside their box of side ``size`` [m] and above its floor.

    A particle past a wall or the floor is put back on it and loses the velocity that points out of the box.
    The colliders push a particle back only within a finite distance, so one that gets past them would keep going.
    """
    i = wp.tid()
    p, v = q[i], qd[i]
    for axis in range(2):
        if p[axis] < 0.0:
            p[axis] = 0.0
            v[axis] = wp.max(v[axis], 0.0)
        elif p[axis] > size:
            p[axis] = size
            v[axis] = wp.min(v[axis], 0.0)
    if p[2] < 0.0:
        p[2] = 0.0
        v[2] = wp.max(v[2], 0.0)
    q[i] = p
    qd[i] = v


def get_particle_settled_state(
    positions, size, depth, material, mass, radius, plastic, voxel_size, settle_time_s, settle_speed, settle_dt, device
):
    """Relax a block of particles under gravity between frictionless mirror walls for a fixed duration.

    Args:
        positions: Particle positions [m], shape ``(count, 3)``, with X and Y inside ``[0, size]``.
        size: Side of the square box [m].
        depth: Depth of the particle layer [m].
        material: MPM material parameters by name, the same for all particles.
        mass: Particle mass [kg].
        radius: Particle radius [m].
        plastic: Initial plastic volume ratio of the particles.
        voxel_size: Grid cell size of the settling solver [m].
        settle_time_s: Duration of the run [s].
        settle_speed: Fastest particle allowed at the end of the run [m/s].
        settle_dt: Time step of the run [s].
        device: Device of the settling simulation.

    Returns:
        The settled positions [m] and material states by record field name.

    Raises:
        RuntimeError: The run diverged, did not come to rest or collapsed against the floor.
    """
    from ..solver_implicit_mpm import SolverImplicitMPM  # noqa: PLC0415

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_ground_plane()
    wall = newton.ModelBuilder.ShapeConfig(mu=0.0)
    t, hz = 0.1, depth + 0.2
    for x in (-t, size + t):
        builder.add_shape_box(
            -1, xform=wp.transform((x, 0.5 * size, hz), wp.quat_identity()), hx=t, hy=size, hz=hz, cfg=wall
        )
    for y in (-t, size + t):
        builder.add_shape_box(
            -1, xform=wp.transform((0.5 * size, y, hz), wp.quat_identity()), hx=size, hy=t, hz=hz, cfg=wall
        )
    # The layer hangs below the surface when the template lies below it, and rests on the surface otherwise.
    base = -depth if positions[:, 2].mean() < 0.0 else 0.0
    points = positions.copy()
    points[:, 2] = np.clip(points[:, 2] - base, 0.0, depth)
    n = len(points)
    builder.add_particles(pos=points.tolist(), vel=[(0.0, 0.0, 0.0)] * n, mass=[mass] * n, radius=[radius] * n)
    model = builder.finalize(device=device)
    for name, value in material.items():
        getattr(model.mpm, name).fill_(value)
    state = model.state()
    state.mpm.particle_Jp.fill_(plastic)
    config = SolverImplicitMPM.Config()
    config.voxel_size = voxel_size
    config.strain_basis = "P0"
    config.transfer_scheme = "pic"
    config.max_iterations = 100
    config.tolerance = 1.0e-6
    config.critical_fraction = 0.0
    solver = SolverImplicitMPM(model, config=config)
    for _ in range(max(1, math.ceil(settle_time_s / settle_dt))):
        solver.step(state, state, control=None, contacts=None, dt=settle_dt)
        wp.launch(clamp_particle_state, dim=n, inputs=[state.particle_q, state.particle_qd, size], device=device)
    # The run stays on the device; a diverged step leaves nonfinite velocities that are still there at the end.
    speed = float(np.linalg.norm(state.particle_qd.numpy(), axis=1).max())
    if not np.isfinite(speed):
        raise RuntimeError("MPM material template diverged during settling")
    if speed > settle_speed:
        raise RuntimeError(
            f"MPM template did not settle in {settle_time_s} s (max speed {speed:.6g} m/s, limit {settle_speed} m/s)"
        )
    q = state.particle_q.numpy()
    if float(np.ptp(q[:, 2])) < 0.25 * depth:
        raise RuntimeError("MPM template collapsed against the floor instead of supporting its material depth")
    q[:, 2] += base
    return {
        "q": q,
        "elastic": state.mpm.particle_elastic_strain.numpy(),
        "transform": state.mpm.particle_transform.numpy(),
        "stress": state.mpm.particle_stress.numpy(),
        "plastic": state.mpm.particle_Jp.numpy(),
    }


_NO_TILE = 1_000_000_000
"""Tile coordinate of a pool that has not been placed yet."""


class SettledParticleStateTemplate:
    """Particle state of one tile of settled material, from which never-visited tiles are generated.

    The material of the model is settled once at construction, and all worlds share the result. Worlds with
    randomized materials receive this reference state as an approximate initial condition; their live material
    parameters and particle masses remain independent. Construct this before material randomization is applied.

    Args:
        model: Model whose first particle gives the material parameters.
        positions: Positions [m] of one tile's particles, shape ``(count, 3)``; Z is relative to the surface.
        radius: Particle radius [m].
        tile_size: Side of a tile [m].
        depth: Depth of the particle layer [m].
        voxel_size: Grid cell size of the settling solver [m].
        mass: Particle mass [kg].
        plastic: Initial plastic volume ratio of the particles.
        settle_time_s: Duration of the settling run [s].
        settle_speed: Fastest particle allowed at the end of the run [m/s].
        settle_dt: Time step of the run [s].
    """

    def __init__(
        self,
        model,
        positions,
        radius,
        *,
        tile_size,
        depth,
        voxel_size,
        mass,
        plastic,
        settle_time_s,
        settle_speed,
        settle_dt,
    ):
        device = model.device
        material = {
            name: float(getattr(model.mpm, name).numpy()[0]) for name in MATERIAL_KEYS if hasattr(model.mpm, name)
        }
        # Settle a block of three by three tiles and keep the middle one. A tile settled alone slumps toward
        # the walls of its box, which leaves a mound in every generated tile.
        count = len(positions)
        cells = np.stack(np.meshgrid(np.arange(3), np.arange(3), indexing="ij"), axis=-1).reshape(-1, 2)
        offsets = np.zeros((9, 3), dtype=np.float32)
        offsets[:, :2] = cells * tile_size
        block = (positions[None, :, :] + offsets[:, None, :]).reshape(-1, 3).astype(np.float32)
        with wp.ScopedDevice(device):
            result = get_particle_settled_state(
                block,
                3.0 * tile_size,
                depth,
                material,
                mass,
                radius,
                plastic,
                voxel_size,
                settle_time_s,
                settle_speed,
                settle_dt,
                device,
            )
        middle = slice(4 * count, 5 * count)
        self.count = count
        """Number of particles in a tile."""
        self.q = wp.array(result["q"][middle] - offsets[4], dtype=wp.vec3, device=device)
        """Settled particle positions [m] relative to the tile's corner and the surface, shape ``(count,)``."""
        self.elastic = wp.array(result["elastic"][middle], dtype=wp.mat33, device=device)
        """Settled elastic strain of the particles, shape ``(count,)``."""
        self.transform = wp.array(result["transform"][middle], dtype=wp.mat33, device=device)
        """Settled particle transform (deformation used by the grid transfer), shape ``(count,)``."""
        self.stress = wp.array(result["stress"][middle], dtype=wp.mat33, device=device)
        """Settled particle stress [Pa], shape ``(count,)``."""
        self.plastic = wp.array(result["plastic"][middle], dtype=float, device=device)
        """Settled plastic volume ratio of the particles, shape ``(count,)``."""


class ParticleStateCache:
    """Keep the particle states that leave a streaming pool and hand them back when the pool returns.

    There is one tile table and one record store per world, even when world coordinates overlap. Loading consumes
    saved records; a particle is never both simulated and cached. The update runs entirely on the device.
    :meth:`stored_tiles`, :meth:`loaded_tiles` and :meth:`saved_records` read the tables back for drawing and tests;
    the update does not use them.

    Args:
        pool: The :class:`~newton.solvers.experimental.mpm_activity.CachedParticleStreaming` pool that owns the cache.
        depth: Depth of the particle layer [m].
        max_cached_particles_per_world: Maximum saved particle records per world.
        max_visited_tiles_per_world: Maximum distinct tiles remembered per world, including empty tiles.
        settle_time_s: Duration of the one-time template settling run [s].
        settle_speed: Fastest particle allowed at the end of the settling run [m/s].
        settle_dt: Time step of the settling run [s].
        cache_property: Names from :data:`CACHE_PROPERTIES` that a saved record keeps; None keeps all.
    """

    def __init__(
        self,
        pool,
        *,
        depth,
        max_cached_particles_per_world,
        max_visited_tiles_per_world,
        settle_time_s,
        settle_speed,
        settle_dt,
        cache_property,
    ) -> None:
        self.pool = pool
        self.tile_size = pool.tile_size
        self.device = pool.model.device
        # Keep reserve slots outside the surface, including the sparse grid's
        # boundary cells. Inactive flags alone do not exclude quadrature points.
        bounds = pool.surface_bounds  # (world_count, 2, 3)
        self.inactive_position = wp.vec3(*(bounds[:, 0].min(axis=0) - max(pool.pool_size) - depth))
        self.worlds = pool.particle_world.numpy()
        self.world_count = pool.model.world_count
        # Simulation slots of each world, one row per world. Worlds without particles keep an empty row; they
        # have no pool, so nothing is allocated from it.
        counts = np.bincount(self.worlds, minlength=self.world_count)
        capacities = np.unique(counts[counts > 0])
        if len(capacities) != 1:
            raise ValueError(
                "The particle cache needs the same number of simulation slots in every world that holds particles"
            )
        self.slot_capacity = int(capacities[0])
        order = np.argsort(self.worlds, kind="stable")
        starts = np.cumsum(counts) - counts
        slot_table = np.full((self.world_count, self.slot_capacity), -1, dtype=np.int64)
        slot_table[self.worlds[order], np.arange(len(order)) - starts[self.worlds[order]]] = order
        self.slot_table = wp.array(slot_table.ravel(), dtype=int, device=self.device)
        self.record_capacity = int(max_cached_particles_per_world)
        self.max_visited = int(max_visited_tiles_per_world)
        self.table_capacity = 1 << max(4, (2 * self.max_visited - 1).bit_length())

        self.tile_shape = np.rint(np.asarray(pool.pool_size) / self.tile_size).astype(int)
        # Tile range each world's pool may occupy, shape (world_count, 2).
        limits = pool.surface_limits  # (world_count, 4)
        tile_lower = np.ceil(limits[:, :2] / self.tile_size).astype(int)
        tile_upper = np.floor(limits[:, 2:] / self.tile_size).astype(int) - self.tile_shape
        if np.any(tile_upper < tile_lower):
            raise ValueError("Each surface must contain at least one full tile-aligned particle pool")
        extent = np.max(np.abs(bounds[:, :, :2])) / self.tile_size + np.max(self.tile_shape) + 2
        if extent >= int(TILE_OFFSET):
            raise ValueError("The surface is too large for the packed tile keys of the particle cache")
        self.tile_lower = wp.array(tile_lower, dtype=wp.vec2i, device=self.device)
        self.tile_upper = wp.array(tile_upper, dtype=wp.vec2i, device=self.device)

        count = pool.model.particle_count
        regions = pool.tracked_bodies.shape[1]
        self.tracked_body_counts = wp.array(pool.tracked_body_counts, dtype=int, device=self.device)
        # particle state
        # Only worlds that hold particles save records, so the record store ends at the last such world.
        record_count = self.record_capacity * (int(self.worlds.max()) + 1 if len(self.worlds) else 0)
        self.saved = allocate_particle_state(record_count, self.device, cache_property)
        self.frozen = allocate_particle_state(count, self.device)
        self.layers = wp.zeros(count, dtype=int, device=self.device)
        self.next_layers = wp.empty_like(self.layers)
        self.outgoing_ids = wp.empty_like(self.layers)
        self.outgoing_tiles = wp.empty(count, dtype=wp.vec2i, device=self.device)
        # tile table, record lists and allocators
        shape = (self.world_count, self.table_capacity)
        self.table_keys = wp.full(shape, -1, dtype=int, device=self.device)
        self.table_heads = wp.full(shape, -1, dtype=int, device=self.device)
        self.table_revisions = wp.zeros(shape, dtype=int, device=self.device)
        self.table_loaded_once = wp.zeros(shape, dtype=int, device=self.device)
        self.visited_count = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.record_next = wp.full(record_count, -1, dtype=int, device=self.device)
        self.record_bump = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.record_free_count = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.record_free = wp.zeros(record_count, dtype=int, device=self.device)
        self.slot_bump = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.slot_free_count = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.slot_free = wp.zeros(self.slot_capacity * self.world_count, dtype=int, device=self.device)
        # per-update bookkeeping
        # no pool is placed before the first update
        self.tile_begins = wp.full(pool.tracked_bodies.shape, _NO_TILE, dtype=wp.vec2i, device=self.device)
        self.prev_begins = wp.full(pool.tracked_bodies.shape, _NO_TILE, dtype=wp.vec2i, device=self.device)
        self.flags = wp.zeros(8, dtype=int, device=self.device)
        self.changed = wp.zeros(1, dtype=int, device=self.device)
        self.revision = wp.zeros(1, dtype=int, device=self.device)
        self.tile_counter = wp.zeros(1, dtype=int, device=self.device)
        self.generation = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.errors = wp.zeros(self.world_count, dtype=int, device=self.device)
        self.fresh_capacity = self.world_count * regions * int(np.prod(self.tile_shape))
        self.fresh = wp.empty(self.fresh_capacity, dtype=wp.vec3i, device=self.device)

        self.radius = pool.tile_radius
        self.template = SettledParticleStateTemplate(
            pool.model,
            pool.tile_template,
            self.radius,
            tile_size=self.tile_size,
            depth=depth,
            voxel_size=pool.voxel_size,
            mass=float(pool.particle_dynamic_mass.numpy()[0]),
            plastic=float(pool.initial_particle_plastic_volume_ratio.numpy()[0]),
            settle_time_s=settle_time_s,
            settle_speed=settle_speed,
            settle_dt=settle_dt,
        )
        self.live = ParticleState()
        self.live.mass = pool.particle_mass
        self.live.radius = pool.model.particle_radius
        self.live.flags = pool.particle_flags

    def update(self, state: newton.State) -> None:
        """Save departing particles and restore or generate entering tiles; ``self.changed`` tells whether any moved.

        Only launches kernels: no host reads, no allocation, so it can be recorded in a CUDA graph.

        Args:
            state: State holding the particle positions, velocities and MPM material history.
        """
        pool = self.pool
        tile = self.tile_size
        tile64 = wp.float64(tile)
        shape = wp.vec2i(*(int(v) for v in self.tile_shape))
        size = wp.vec2(*pool.patch_size)
        regions = pool.tracked_bodies.shape[1]
        count = pool.model.particle_count
        self.live.q, self.live.qd = state.particle_q, state.particle_qd
        material = state.mpm
        self.live.grad = material.particle_qd_grad
        self.live.elastic = material.particle_elastic_strain
        self.live.plastic = material.particle_Jp
        self.live.stress = material.particle_stress
        self.live.transform = material.particle_transform
        self.flags.zero_()
        wp.launch(
            compute_tile_begins,
            dim=pool.tracked_bodies.shape,
            inputs=[
                self.tracked_body_counts,
                tile64,
                shape,
                self.tile_lower,
                self.tile_upper,
                pool.patch_centers,
                self.prev_begins,
                self.tile_begins,
                self.flags,
            ],
            device=self.device,
        )
        wp.launch(
            plan_transitions,
            dim=count,
            inputs=[
                self.live,
                self.frozen,
                pool.particle_world,
                pool.patch_centers,
                pool.reset_requested,
                size,
                self.tile_begins,
                shape,
                tile,
                self.layers,
                self.next_layers,
                self.outgoing_ids,
                self.outgoing_tiles,
                self.flags,
            ],
            device=self.device,
        )
        wp.launch(
            reset_worlds,
            dim=self.world_count,
            inputs=[
                pool.reset_requested,
                self.record_bump,
                self.record_free_count,
                self.slot_bump,
                self.slot_free_count,
                self.visited_count,
                self.generation,
                self.prev_begins,
                self.flags,
            ],
            device=self.device,
        )
        wp.launch(
            clear_tile_tables,
            dim=(self.world_count, self.table_capacity),
            inputs=[
                pool.reset_requested,
                self.table_keys,
                self.table_heads,
                self.table_revisions,
                self.table_loaded_once,
            ],
            device=self.device,
        )
        wp.launch(
            save_outgoing,
            dim=count,
            inputs=[
                self.live,
                self.frozen,
                self.layers,
                pool.particle_world,
                self.outgoing_ids,
                self.outgoing_tiles,
                self.flags,
                self.saved,
                self.record_capacity,
                self.record_bump,
                self.record_free_count,
                self.record_free,
                self.record_next,
                self.table_keys,
                self.table_heads,
                self.table_revisions,
                self.visited_count,
                self.max_visited,
                self.tile_counter,
                self.slot_capacity,
                self.slot_free_count,
                self.slot_free,
                self.errors,
            ],
            device=self.device,
        )
        wp.launch(
            apply_transitions,
            dim=count,
            inputs=[
                self.live,
                self.frozen,
                self.inactive_position,
                self.layers,
                self.next_layers,
                pool.particle_is_dynamic,
                pool.particle_reset_positions,
                pool.particle_inv_mass,
            ],
            device=self.device,
        )
        wp.launch(
            restore_entering_tiles,
            dim=self.fresh_capacity,
            inputs=[
                self.tracked_body_counts,
                self.tile_begins,
                self.prev_begins,
                shape,
                self.saved,
                pool.initial_particle_plastic_volume_ratio,
                self.live,
                self.frozen,
                self.table_keys,
                self.table_heads,
                self.table_revisions,
                self.table_loaded_once,
                self.visited_count,
                self.max_visited,
                self.tile_counter,
                self.record_capacity,
                self.record_free_count,
                self.record_free,
                self.record_next,
                self.slot_capacity,
                self.slot_bump,
                self.slot_free_count,
                self.slot_free,
                self.slot_table,
                pool.patch_centers,
                size,
                self.layers,
                pool.particle_is_dynamic,
                pool.particle_reset_positions,
                pool.particle_inv_mass,
                state.particle_f,
                self.fresh,
                self.flags,
                self.errors,
            ],
            device=self.device,
        )
        wp.launch(
            generate_fresh_tiles,
            dim=self.fresh_capacity * self.template.count,
            inputs=[
                self.fresh,
                self.flags,
                self.template.q,
                self.template.elastic,
                self.template.transform,
                self.template.stress,
                self.template.plastic,
                self.template.count,
                tile,
                pool.surface_ids,
                pool.ray_z,
                pool.ray_length,
                pool.particle_dynamic_mass,
                self.radius,
                self.live,
                self.frozen,
                pool.patch_centers,
                size,
                self.layers,
                pool.particle_is_dynamic,
                pool.particle_reset_positions,
                pool.particle_inv_mass,
                state.particle_f,
                pool.surface_miss_count,
                self.slot_capacity,
                self.slot_bump,
                self.slot_free_count,
                self.slot_free,
                self.slot_table,
                self.errors,
            ],
            device=self.device,
        )
        wp.launch(
            finalize_update,
            dim=(self.world_count, regions),
            inputs=[self.flags, self.tile_begins, self.prev_begins, self.changed, self.revision],
            device=self.device,
        )

    def check_errors(self) -> None:
        """Raise if any capacity was exceeded since the last check. Reads one small array from the device."""
        errors = self.errors.numpy()
        if not errors.any():
            return
        self.errors.zero_()
        world = int(np.flatnonzero(errors)[0])
        bits = int(errors[world])
        if bits & ERROR_RECORDS:
            raise RuntimeError(
                f"World {world}: particle cache capacity exceeded. Increase max_cached_particles_per_world."
            )
        if bits & ERROR_TILES:
            raise RuntimeError(f"World {world}: visited tile capacity exceeded. Increase max_visited_tiles_per_world.")
        raise RuntimeError(
            f"World {world}: the visited tiles need more simulation slots than are free. Give the model more"
            " spare particles."
        )

    @property
    def cached_particle_counts(self) -> tuple[int, ...]:
        """Saved particle count per world (records in use)."""
        used = self.record_bump.numpy() - self.record_free_count.numpy()
        return tuple(int(v) for v in used)

    def stored_tiles(self, world: int) -> np.ndarray:
        """Return the tiles of a world that hold saved particles, shape ``(count, 2)``. Reads from the device."""
        keys = self.table_keys[world].numpy()
        keys = keys[(keys >= 0) & (self.table_heads[world].numpy() >= 0)]
        offset, span = int(TILE_OFFSET), int(TILE_RANGE)
        return np.stack((keys // span - offset, keys % span - offset), axis=1)

    def loaded_tiles(self, world: int) -> np.ndarray:
        """Return the tiles under the pools of a world, shape ``(count, 2)``. Reads from the device."""
        begins = self.tile_begins[world].numpy()[: self.pool.tracked_body_counts[world]]
        begins = begins[begins[:, 0] != _NO_TILE]
        cells = np.stack(np.meshgrid(*(np.arange(n) for n in self.tile_shape), indexing="ij"), axis=-1)
        return (begins[:, None, :] + cells.reshape(1, -1, 2)).reshape(-1, 2)

    def saved_records(self, world: int) -> np.ndarray:
        """Return the indices into :attr:`saved` of the records a world holds. Reads from the device.

        The records in use are those handed out so far, less the ones on the world's recycle stack.
        """
        base = world * self.record_capacity
        in_use = np.ones(int(self.record_bump.numpy()[world]), dtype=bool)
        recycled = int(self.record_free_count.numpy()[world])
        if recycled:
            in_use[self.record_free[base : base + recycled].numpy() - base] = False
        return (base + np.flatnonzero(in_use)).astype(np.int32)
