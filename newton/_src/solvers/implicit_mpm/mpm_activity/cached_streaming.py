# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pool of implicit-MPM particles that follows tracked bodies and remembers the sand it leaves behind."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import warp as wp

import newton

from ....core.reset import normalize_reset_world_mask
from .particle_cache import CACHE_PROPERTIES, ParticleStateCache
from .particle_cache_kernels import update_patch_center
from .streaming import _pin_ring_particles


@wp.kernel(enable_backward=False)
def _mark_world_resets(selected: wp.array[wp.bool], pending: wp.array[int]):
    """Mark selected worlds for particle reinitialization."""
    i = wp.tid()
    if selected[i]:
        pending[i] = 1


@wp.kernel(enable_backward=False)
def _set_world_dynamic_mass(
    particle_world: wp.array[int],
    selected: wp.array[wp.bool],
    density: wp.array[float],
    radius: float,
    dynamic_mass: wp.array[float],
):
    """Store the mass [kg] given to generated particles of radius ``radius`` [m] in the selected worlds."""
    i = wp.tid()
    world = particle_world[i]
    if selected[world]:
        dynamic_mass[i] = density[world] * (8.0 * radius * radius * radius)


def surface_meshes_from_shapes(model: newton.Model, shape_ids: Sequence[int]) -> list[wp.Mesh]:
    """Build the meshes on which a streaming pool places its particles from collision shapes of the model.

    Shapes that belong to no world give one mesh shared by all worlds. Otherwise every world needs at least
    one of the shapes, and each world gets the mesh of its own. A shape attached to a body is placed at the
    body's pose in ``model.body_q``; the mesh does not follow the body afterwards.

    Args:
        model: Model owning the shapes.
        shape_ids: Indices of the shapes that form the surface.

    Returns:
        One mesh, or one mesh per world, in world coordinates [m].
    """
    from ..implicit_mpm_model import _create_body_collider_mesh  # noqa: PLC0415

    shapes = np.unique(np.asarray(shape_ids, dtype=int))
    if len(shapes) == 0 or shapes[0] < 0 or shapes[-1] >= model.shape_count:
        raise ValueError("The streaming surface needs at least one valid shape index.")
    worlds = model.shape_world.numpy()[shapes]
    if model.world_count <= 1 or np.all(worlds < 0):
        groups = [shapes]
    elif np.any(worlds < 0):
        raise ValueError("The streaming surface shapes must either all be global or all belong to a world.")
    else:
        groups = [shapes[worlds == world] for world in range(model.world_count)]
        if any(len(group) == 0 for group in groups):
            raise ValueError("Every world needs at least one streaming surface shape.")
    bodies = model.shape_body.numpy()
    body_q = model.body_q.numpy() if model.body_count else None
    meshes = []
    with wp.ScopedDevice(model.device):
        for group in groups:
            points, indices, offset = [], [], 0
            for body in np.unique(bodies[group]):
                mesh, _ = _create_body_collider_mesh(model, group[bodies[group] == body])
                p = mesh.points.numpy()
                if body >= 0:
                    t, u, w = body_q[body, :3], body_q[body, 3:6], body_q[body, 6]
                    p = p + 2.0 * w * np.cross(u, p) + 2.0 * np.cross(u, np.cross(u, p)) + t
                points.append(p)
                indices.append(mesh.indices.numpy() + offset)
                offset += len(p)
            meshes.append(
                wp.Mesh(
                    points=wp.array(np.concatenate(points), dtype=wp.vec3),
                    indices=wp.array(np.concatenate(indices), dtype=int),
                )
            )
    return meshes


def _world_surfaces(surface_mesh, world_count: int, device):
    """Return the surface meshes, the mesh ID of each world, and each world's bounds [m], shape ``(world_count, 2, 3)``."""
    meshes = [surface_mesh] if isinstance(surface_mesh, wp.Mesh) else list(surface_mesh)
    if len(meshes) not in (1, world_count):
        raise ValueError("Provide one streaming surface mesh, or one per world.")
    bounds = []
    for mesh in meshes:
        if mesh.points.device != device or mesh.points.shape[0] == 0:
            raise ValueError("The streaming surface mesh must be nonempty and on the particle device.")
        points = mesh.points.numpy()
        if not np.isfinite(points).all():
            raise ValueError("Streaming surface mesh vertices must be finite.")
        bounds.append((points.min(axis=0), points.max(axis=0)))
    if len(meshes) == 1:
        meshes, bounds = meshes * world_count, bounds * world_count
    ids = wp.array([mesh.id for mesh in meshes], dtype=wp.uint64, device=device)
    return meshes, ids, np.asarray(bounds, dtype=np.float32)


class CachedParticleStreaming:
    """Pool of particles that follows tracked bodies and remembers the sand it leaves behind.

    The terms used here:

    * **Patch**: the rectangle of sand that is simulated, of size ``patch_size``, centered on a tracked body.
    * **Margin**: a ring of sand of width ``patch_margin`` around the patch. It is kinematic: held in place,
      it supports the sand at the patch's edge.
    * **Pool**: the patch and its margin together, of size ``pool_size``. It is all the sand that is loaded
      for one tracked body.
    * **Tile**: a square of side ``tile_size``. The tiles are fixed on the ground and the patch moves by
      whole tiles.
    * **Surface**: the mesh or collision shapes on which the sand lies. A pool stays within the extent of its
      world's surface, ``surface_center`` and ``surface_size``.

    Each tracked body loads the tiles of its pool. When a pool moves, the tiles it leaves are saved to a
    per-world record store and their simulation slots are freed. A record keeps the particle's position and
    the properties named in ``cache_property``; the others return in the default material state. Tiles it
    enters are restored from that store, or generated from a tile template settled once at construction if
    they were never visited. Spare simulation slots hold no sand until a tile needs them. A world that holds
    no particles has no pool.

    The record store, the tile table and the simulation slots have fixed sizes. When one of them is full,
    the sand that cannot be stored or loaded is dropped and :meth:`check_status` raises. Discard the rollout
    and increase the capacity; a reset of the world clears its store.

    .. experimental::

        Standalone Z-up PIC with grid contacts and grid strain. The helper owns the model's particle masses,
        inverse masses, radii and flags.

    Call :meth:`pre_step` before each step, then notify the solver with ``ModelFlags.PARTICLE_PROPERTIES``, and
    call :meth:`post_step` after stepping. All three only launch kernels, so they can be recorded in a CUDA
    graph. Check :meth:`check_status` outside capture before accepting a rollout.

    Args:
        model: Model holding the simulation slots and the tracked bodies.
        config: Configuration used to construct the implicit MPM solver.
        body_indices: Tracked bodies of each world, shape ``(world_count,)`` or ``(world_count, bodies)``. A world
            with fewer tracked bodies pads its row with -1 at the end.
        patch_size: Size of the simulated patch along X and Y [m].
        patch_margin: Width of the kinematic ring around the patch [m].
        tile_size: Side of a tile [m], at most the margin. The pool must be a whole number of tiles wide.
        surface_mesh: Static world-space surface for downward ray casts: one mesh, or one per world.
        world_origins: Origins from which each world's tile grid is measured [m], shape ``(world_count, 3)``.
        tile_template: Positions [m] of one tile's particles before settling, shape ``(count, 3)``, with X and Y
            inside the tile and Z relative to the surface. The thickness of the particle layer follows from
            them: the height between the lowest and the highest particle plus one particle diameter.
        tile_radius: Particle radius [m].
        max_cached_particles_per_world: Maximum saved particle records per world.
        max_visited_tiles_per_world: Maximum distinct tiles remembered per world, including empty tiles.
        settle_time_s: Duration of the one-time settling run of the tile template [s].
        settle_speed: Fastest particle allowed at the end of the settling run [m/s].
        settle_dt: Time step of the settling run [s].
        world_bounds: Rectangle that holds each world's pool when the worlds share a mesh but have separate
            grounds, shape ``(world_count, 4)``: X min, Y min, X max, Y max [m]. The pool stays inside both the
            rectangle and the surface. None uses each surface's extent.
        cache_property: Names from ``CACHE_PROPERTIES`` that a saved record keeps. None keeps all.
    """

    def __init__(
        self,
        model: newton.Model,
        config: newton.solvers.SolverImplicitMPM.Config,
        *,
        body_indices: Sequence[int] | Sequence[Sequence[int]],
        patch_size: Sequence[float],
        patch_margin: float,
        tile_size: float,
        surface_mesh: wp.Mesh | Sequence[wp.Mesh],
        world_origins: Sequence[Sequence[float]],
        tile_template: np.ndarray,
        tile_radius: float,
        max_cached_particles_per_world: int,
        max_visited_tiles_per_world: int,
        settle_time_s: float,
        settle_speed: float,
        settle_dt: float,
        world_bounds: Sequence[Sequence[float]] | None = None,
        cache_property: Sequence[str] | None = None,
    ):
        if model.up_axis != newton.Axis.Z or config.grid_type == "fixed":
            raise ValueError("Streaming requires a Z-up model and a moving grid.")
        if (
            config.integration_scheme != "pic"
            or model.requires_grad
            or config.strain_basis.startswith("pic")
            or config.collider_basis.startswith("pic")
        ):
            raise ValueError("Streaming requires PIC with grid strain and contact bases without gradients.")
        self.model = model
        self.voxel_size = float(config.voxel_size)
        device = model.device
        world_count = model.world_count
        self.patch_size = tuple(float(v) for v in patch_size)
        self.patch_margin = float(patch_margin)
        self.tile_size = float(tile_size)
        if len(self.patch_size) != 2 or not all(
            math.isfinite(v) and v > 0.0 for v in (*self.patch_size, self.patch_margin, self.tile_size)
        ):
            raise ValueError("Streaming patch size, patch margin and tile size must be positive and finite.")
        if self.tile_size > self.patch_margin:
            raise ValueError("Streaming tile size must not exceed the patch margin.")
        self.pool_size = tuple(v + 2.0 * self.patch_margin for v in self.patch_size)
        tiles = np.asarray(self.pool_size) / self.tile_size
        if np.any(np.abs(tiles - np.rint(tiles)) > 1.0e-6):
            raise ValueError("The patch with its margin on both sides must be a whole number of tiles along X and Y.")

        indices = np.asarray(body_indices, dtype=np.int32)
        if indices.ndim == 1:
            indices = indices[:, None]
        if indices.ndim != 2 or indices.shape[0] != world_count or indices.shape[1] == 0 or np.any(indices[:, 0] < 0):
            raise ValueError("Particle streaming needs at least one tracked body index per world.")
        if np.any((indices[:, 1:] >= 0) & (indices[:, :-1] < 0)):
            raise ValueError("A world with fewer tracked bodies pads its row of body indices with -1 at the end only.")
        if np.any(indices >= model.body_count):
            raise ValueError("Streaming tracked body indices must be valid body rows.")
        self.tracked_body_counts = (indices >= 0).sum(axis=1).astype(np.int32)
        self.tracked_bodies = wp.array(indices, dtype=int, device=device)

        particle_world = model.particle_world.numpy()
        if (
            len(particle_world) == 0
            or (world_count > 1 and np.any(particle_world < 0))
            or np.any(particle_world >= world_count)
        ):
            raise ValueError("Streamed particles must belong to valid worlds.")
        # A single standalone world can use the builder's unscoped world ID.
        self.particle_world = (
            model.particle_world
            if np.all(particle_world >= 0)
            else wp.zeros(len(particle_world), dtype=int, device=device)
        )
        particle_world = np.maximum(particle_world, 0)
        flags = model.particle_flags.numpy()
        if np.any((flags & int(newton.ParticleFlags.ACTIVE)) == 0) or np.any(
            flags & int(newton.ParticleFlags.PROXY | newton.ParticleFlags.KINEMATIC)
        ):
            raise ValueError("Particle streaming requires ordinary active material particles.")
        # A world without particles has no pool: its tracked bodies load no tiles.
        self.tracked_body_counts[np.bincount(particle_world, minlength=world_count) == 0] = 0
        origins = np.asarray(world_origins, dtype=np.float32)
        if origins.shape != (world_count, 3) or not np.isfinite(origins).all():
            raise ValueError("World origins must provide one finite entry per world.")
        # The center-update kernel uses these origins to quantize pool movement.
        self.origins = wp.array(origins, dtype=wp.vec3, device=device)
        self.patch_centers = wp.array(
            np.repeat(origins[:, None, :2], indices.shape[1], axis=1), dtype=wp.vec2, device=device
        )
        self.particle_mass = model.particle_mass
        self.particle_inv_mass = model.particle_inv_mass
        self.particle_flags = model.particle_flags
        self.particle_reset_positions = wp.clone(model.particle_q)
        self.particle_is_dynamic = wp.ones(model.particle_count, dtype=int, device=device)
        self.particle_dynamic_mass = wp.clone(model.particle_mass)
        mass = self.particle_dynamic_mass.numpy()
        if np.any(mass <= 0.0) or not np.isfinite(mass).all():
            raise ValueError("Initial particle masses must be positive and finite.")
        self.initial_particle_plastic_volume_ratio = wp.clone(model.mpm.particle_Jp)
        self.reset_requested = wp.ones(world_count, dtype=int, device=device)
        self.surface_miss_count = wp.zeros(1, dtype=int, device=device)

        # The meshes are kept so that their IDs stay valid.
        self.surface_meshes, self.surface_ids, bounds = _world_surfaces(surface_mesh, world_count, device)
        self.surface_bounds = bounds
        self.ray_z = float(bounds[:, 1, 2].max() + 1.0)
        self.ray_length = float(bounds[:, 1, 2].max() - bounds[:, 0, 2].min() + 2.0)
        if cache_property is not None and set(cache_property) - set(CACHE_PROPERTIES):
            raise ValueError(
                f"Unknown cached particle properties {sorted(set(cache_property) - set(CACHE_PROPERTIES))}; "
                f"choose from {sorted(CACHE_PROPERTIES)}."
            )
        self.cache_property = None if cache_property is None else tuple(cache_property)
        limits = np.concatenate((bounds[:, 0, :2], bounds[:, 1, :2]), axis=1)
        if world_bounds is not None:
            requested = np.asarray(world_bounds, dtype=np.float32)
            if requested.shape != (world_count, 4):
                raise ValueError("World bounds need one rectangle per world: X min, Y min, X max, Y max.")
            # A pool lies inside its world's rectangle and on its surface mesh.
            limits = np.concatenate(
                (np.maximum(requested[:, :2], limits[:, :2]), np.minimum(requested[:, 2:], limits[:, 2:])), axis=1
            )
            if np.any(limits[:, 2:] - limits[:, :2] < np.asarray(self.pool_size)):
                raise ValueError("Each world's bounds must hold a pool within the world's surface mesh.")
        self.surface_limits = limits
        self.surface_center = wp.array(0.5 * (limits[:, :2] + limits[:, 2:]), dtype=wp.vec2, device=device)
        self.surface_size = wp.array(limits[:, 2:] - limits[:, :2], dtype=wp.vec2, device=device)
        if not all(math.isfinite(v) and v > 0.0 for v in (settle_time_s, settle_speed, settle_dt)):
            raise ValueError("Settling time, speed limit and time step must be positive and finite.")
        self.tile_template = np.asarray(tile_template, dtype=np.float32)
        self.tile_radius = float(tile_radius)
        if self.tile_template.ndim != 2 or self.tile_template.shape[1] != 3 or len(self.tile_template) == 0:
            raise ValueError("The tile template needs particle positions of shape (count, 3).")
        if not (math.isfinite(self.tile_radius) and self.tile_radius > 0.0):
            raise ValueError("The tile radius must be positive and finite.")
        self.layer_depth = float(np.ptp(self.tile_template[:, 2])) + 2.0 * self.tile_radius
        self.particle_cache = ParticleStateCache(
            self,
            layer_depth=self.layer_depth,
            max_cached_particles_per_world=max_cached_particles_per_world,
            max_visited_tiles_per_world=max_visited_tiles_per_world,
            settle_time_s=float(settle_time_s),
            settle_speed=float(settle_speed),
            settle_dt=float(settle_dt),
            cache_property=self.cache_property,
        )

    @property
    def resting_revision(self) -> int:
        """Counter that advances whenever the sand outside the dynamic windows changes.

        Compare it with the value of an earlier call to learn whether :meth:`resting_particles` has to be read
        again. Reads one value from the device.
        """
        return int(self.particle_cache.revision.numpy()[0])

    @property
    def untouched_sand_height(self) -> float:
        """Height [m] of the top of sand that no pool has reached yet, relative to the surface it is placed on.

        It is the top of the settled tile template: negative for a layer below the surface, positive for a layer
        resting on it. Reads from the device.
        """
        heights = self.particle_cache.template.q.numpy()[:, 2]
        layers = max(1, round(self.layer_depth / (2.0 * self.tile_radius)))
        top = max(1, round(len(heights) / layers))
        return float(np.partition(heights, -top)[-top:].mean()) + self.tile_radius

    def sand_tiles(self, world: int) -> np.ndarray:
        """Return the tiles of a world that hold sand: those under its pools and those with saved sand.

        Tile ``(i, j)`` covers ``[i, i + 1) * tile_size`` along X and ``[j, j + 1) * tile_size`` along Y in world
        coordinates. The set only changes when :attr:`resting_revision` advances. Reads from the device.

        Args:
            world: Index of the world.

        Returns:
            Tile indices, shape ``(count, 2)``.
        """
        tiles = np.concatenate((self.particle_cache.loaded_tiles(world), self.particle_cache.stored_tiles(world)))
        return np.unique(tiles, axis=0).astype(np.int64)

    def resting_particles(self, world: int) -> tuple[wp.array[wp.vec3], wp.array[float]]:
        """Return the sand of a world that is not being simulated, for example to draw it.

        This is the sand of the tiles saved outside the world's pools and of the kinematic ring around its
        dynamic windows. It only changes when :attr:`resting_revision` advances. Reads from the device.

        Args:
            world: Index of the world.

        Returns:
            Positions [m] and radii [m] of the particles, as new arrays on the particle device.
        """
        cache = self.particle_cache
        saved = cache.saved_records(world)
        ring = np.flatnonzero((cache.layers.numpy() == 2) & (cache.worlds == world)).astype(np.int32)
        device = self.model.device
        positions = wp.empty(len(saved) + len(ring), dtype=wp.vec3, device=device)
        radii = wp.empty(len(saved) + len(ring), dtype=float, device=device)
        for source, indices, begin in ((cache.saved, saved, 0), (cache.frozen, ring, len(saved))):
            if len(indices):
                index = wp.array(indices, dtype=int, device=device)
                wp.copy(positions, wp.indexedarray(source.q, [index]).contiguous(), dest_offset=begin)
                wp.copy(radii, wp.indexedarray(source.radius, [index]).contiguous(), dest_offset=begin)
        return positions, radii

    def pre_step(self, state: newton.State) -> None:
        """Move the pools to their tracked bodies and page tiles before an in-place step.

        Args:
            state: State holding the tracked bodies' poses and the particles to update.
        """
        model = self.model
        if state.body_q is None or state.body_q.shape != (model.body_count,) or state.body_q.device != model.device:
            raise ValueError("Tracked body poses must match the model body count and device.")
        if state.particle_q.shape != self.particle_mass.shape or state.particle_q.device != model.device:
            raise ValueError("Particle state must match the model particle count and device.")
        wp.launch(
            update_patch_center,
            dim=self.tracked_bodies.shape,
            inputs=[
                state.body_q,
                self.tracked_bodies,
                self.origins,
                self.surface_center,
                self.surface_size,
                wp.vec2(*self.pool_size),
                self.tile_size,
            ],
            outputs=[self.patch_centers],
            device=model.device,
        )
        self.particle_cache.update(state)
        self.reset_requested.zero_()

    def post_step(self, state: newton.State) -> None:
        """Remove numerical drift of the kinematic ring from the step's output state."""
        wp.launch(
            _pin_ring_particles,
            dim=self.model.particle_count,
            inputs=[self.particle_is_dynamic, self.particle_reset_positions, state.particle_q, state.particle_qd],
            device=self.model.device,
        )

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Request reinitialization of the selected worlds' pools and history at the next :meth:`pre_step`.

        Args:
            world_mask: Boolean mask of length ``world_count + 1``. The last entry
                selects global entities and is ignored by the pool. None selects all worlds.
        """
        world_mask = normalize_reset_world_mask(
            world_mask, world_count=self.model.world_count, device=self.model.device
        )
        if world_mask is None:
            self.reset_requested.fill_(1)
        else:
            wp.launch(
                _mark_world_resets,
                dim=self.model.world_count,
                inputs=[world_mask, self.reset_requested],
                device=self.model.device,
            )

    def set_dynamic_particle_density(self, density: wp.array[float], world_mask: wp.array[wp.bool]) -> None:
        """Update the mass given to newly generated dynamic particles after a material density change.

        Args:
            density: Nominal material density [kg/m^3] per world.
            world_mask: Boolean mask selecting the worlds whose stored masses are updated.
        """
        wp.launch(
            _set_world_dynamic_mass,
            dim=self.model.particle_count,
            inputs=[self.particle_world, world_mask, density, self.tile_radius],
            outputs=[self.particle_dynamic_mass],
            device=self.model.device,
        )

    def check_status(self) -> None:
        """Raise if a generated particle missed the surface or a capacity was exceeded. Reads from the device."""
        if self.surface_miss_count.numpy()[0]:
            self.surface_miss_count.zero_()
            raise RuntimeError("Generated particles left the streaming surface mesh.")
        self.particle_cache.check_errors()
