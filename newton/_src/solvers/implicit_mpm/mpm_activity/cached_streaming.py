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
        value = density[world] * (8.0 * radius * radius * radius)
        if wp.isfinite(value) and value > 0.0:
            dynamic_mass[i] = value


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


class ParticleStreamingCached:
    """Pool of particles that follows tracked bodies and remembers the sand it leaves behind.

    * **Patch**: the rectangle of sand that is simulated, of size ``size``, centered on a tracked body.
    * **Margin**: a ring of sand of width ``margin`` around the patch. It is kinematic: held in place,
      it supports the sand at the patch's edge.
    * **Pool**: the patch and its margin together, of size ``pool_size``. It is all the sand that is loaded
      for one tracked body.
    * **Tile**: a square of side ``tile_size``. The tiles are fixed on the ground and the patch moves by
      whole tiles.
    * **Surface**: the mesh or collision shapes on which the sand lies. A pool stays within its world's surface.

    Each tracked body loads the tiles of its pool. When a pool moves, the tiles it leaves are saved to a
    per-world record store and their simulation slots are freed. A record keeps the particle's position and
    the properties named in ``cache_property``; the others return in the default material state. Tiles it
    enters are restored from that store, or generated from a tile template settled once at construction if
    they were never visited. Spare simulation slots hold no sand until a tile needs them. A world that holds
    no particles has no pool.

    The record store, tile table and simulation slots have fixed capacities. Discard the rollout on a
    capacity error or surface miss. :meth:`check_status` reports the error until the affected world is reset.

    .. experimental::

        Standalone Z-up PIC with grid contacts and grid strain. The helper owns the model's particle masses,
        inverse masses, radii and flags. Use uniform material properties within each world, including
        after randomization. All worlds start from a shared template settled under the first particle's
        gravity and material parameters. The pool and its evolving history are runtime-only and are
        not authored in USD.

    Call :meth:`pre_step` before each step, then notify the solver with ``ModelFlags.PARTICLE_PROPERTIES``, and
    call :meth:`post_step` after stepping. All three only launch kernels, so they can be recorded in a CUDA
    graph. Check :meth:`check_status` outside capture before accepting a rollout.

    Args:
        model: Model holding the simulation slots and the tracked bodies.
        config: Configuration used to construct the implicit MPM solver.
        body_indices: Tracked bodies of each world, shape ``(world_count,)`` or ``(world_count, bodies)``. A world
            with fewer tracked bodies pads its row with -1 at the end.
        size: Size of the simulated patch along X and Y [m].
        margin: Width of the kinematic ring around the patch [m].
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
        cache_property: Optional subset of ``particle_qd``, ``particle_qd_grad``, ``particle_elastic_strain``,
            ``particle_Jp``, ``particle_stress`` and ``particle_transform`` to keep in saved records. None keeps
            all. Position, mass, radius and flags are always saved. Resident particles keep their full state.
    """

    def __init__(
        self,
        model: newton.Model,
        config: newton.solvers.SolverImplicitMPM.Config,
        *,
        body_indices: Sequence[int] | Sequence[Sequence[int]],
        size: Sequence[float],
        margin: float,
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
        self.size = tuple(float(v) for v in size)
        self.margin = float(margin)
        self.tile_size = float(tile_size)
        if len(self.size) != 2 or not all(
            math.isfinite(v) and v > 0.0 for v in (*self.size, self.margin, self.tile_size)
        ):
            raise ValueError("Streaming patch size, patch margin and tile size must be positive and finite.")
        if self.tile_size > self.margin:
            raise ValueError("Streaming tile size must not exceed the patch margin.")
        self.pool_size = tuple(v + 2.0 * self.margin for v in self.size)
        tiles = np.asarray(self.pool_size) / self.tile_size
        if np.any(np.abs(tiles - np.rint(tiles)) > 1.0e-6):
            raise ValueError("The patch with its margin on both sides must be a whole number of tiles along X and Y.")

        indices = np.asarray(body_indices)
        if indices.ndim == 1:
            indices = indices[:, None]
        if (
            indices.ndim != 2
            or indices.shape[0] != world_count
            or indices.shape[1] == 0
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices[:, 0] < 0)
        ):
            raise ValueError("Particle streaming needs at least one tracked body index per world.")
        if np.any((indices[:, 1:] >= 0) & (indices[:, :-1] < 0)):
            raise ValueError("A world with fewer tracked bodies pads its row of body indices with -1 at the end only.")
        if np.any(indices < -1) or np.any(indices >= model.body_count):
            raise ValueError("Streaming tracked body indices must be valid body rows or -1 for padding.")
        rows, cols = np.nonzero(indices >= 0)
        body_worlds = model.body_world.numpy()[indices[rows, cols]]
        if np.any((body_worlds >= 0) & (body_worlds != rows)):
            raise ValueError("Each pool must track bodies in its own world.")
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
            if requested.shape != (world_count, 4) or not np.isfinite(requested).all():
                raise ValueError("World bounds need one rectangle per world: X min, Y min, X max, Y max.")
            # A pool lies inside its world's rectangle and on its surface mesh.
            limits = np.concatenate(
                (np.maximum(requested[:, :2], limits[:, :2]), np.minimum(requested[:, 2:], limits[:, 2:])), axis=1
            )
        self.surface_limits = limits
        if not all(math.isfinite(v) and v > 0.0 for v in (settle_time_s, settle_speed, settle_dt)):
            raise ValueError("Settling time, speed limit and time step must be positive and finite.")
        self.tile_template = np.asarray(tile_template, dtype=np.float32)
        self.tile_radius = float(tile_radius)
        if self.tile_template.ndim != 2 or self.tile_template.shape[1] != 3 or len(self.tile_template) == 0:
            raise ValueError("The tile template needs particle positions of shape (count, 3).")
        if not np.isfinite(self.tile_template).all():
            raise ValueError("Tile template positions must be finite.")
        if not (math.isfinite(self.tile_radius) and self.tile_radius > 0.0):
            raise ValueError("The tile radius must be positive and finite.")
        self.layer_depth = float(np.ptp(self.tile_template[:, 2])) + 2.0 * self.tile_radius
        self.particle_cache = ParticleStateCache(
            self,
            origins=origins,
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

    def visited_tiles(self, world: int) -> np.ndarray:
        """Return visited tile indices, including excavated tiles that no longer hold sand.

        Tile ``(i, j)`` begins at the world origin plus ``(i, j) * tile_size`` in XY. The returned array has
        shape ``(count, 2)``. Reads from the device. Refresh it when :attr:`resting_revision` changes.
        """
        return self.particle_cache.visited_tiles(world)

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
        """Set the density [kg/m³] applied to live and restored material by the next :meth:`pre_step`.

        Supply one value and one selection flag per world. The optional global mask entry is ignored.
        Invalid densities leave the previous mass unchanged.
        """
        n, device = self.model.world_count, self.model.device
        if density.shape != (n,) or density.dtype != wp.float32 or density.device != device:
            raise ValueError("Expected one float32 density per world on the model device.")
        if world_mask.shape not in ((n,), (n + 1,)) or world_mask.dtype != wp.bool or world_mask.device != device:
            raise ValueError("Expected a boolean selection per world on the model device.")
        wp.launch(
            _set_world_dynamic_mass,
            dim=self.model.particle_count,
            inputs=[self.particle_world, world_mask, density, self.tile_radius],
            outputs=[self.particle_dynamic_mass],
            device=self.model.device,
        )

    def check_status(self) -> None:
        """Report surface and capacity errors until the next reset of the affected world. Reads from the device."""
        self.particle_cache.check_errors()
