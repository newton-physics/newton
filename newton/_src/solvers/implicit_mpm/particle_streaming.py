# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pools of implicit-MPM particles that follow anchor bodies, with or without a memory of the sand left behind."""

import math
from collections.abc import Sequence

import numpy as np
import warp as wp

import newton

from .particle_cache_kernels import refresh_cached_properties, update_patch_center


@wp.func
def _surface_height(mesh: wp.uint64, x: float, y: float, ray_z: float, ray_length: float):
    """Cast downward at world XY [m] and return whether the mesh was hit and its height [m]."""
    query = wp.mesh_query_ray(mesh, wp.vec3(x, y, ray_z), wp.vec3(0.0, 0.0, -1.0), ray_length)
    height = ray_z - query.t
    return query.result, height


@wp.kernel(enable_backward=False)
def _mark_resets(selected: wp.array[wp.bool], pending: wp.array[int]):
    """Mark selected worlds for particle reinitialization."""
    i = wp.tid()
    if selected[i]:
        pending[i] = 1


@wp.kernel(enable_backward=False)
def _update_window_center(
    body_q: wp.array[wp.transform],
    body_indices: wp.array[int],
    world_origins: wp.array[wp.vec3],
    surface_centers: wp.array[wp.vec2],
    surface_sizes: wp.array[wp.vec2],
    pool_size: wp.vec2,
    tile_size: float,
    window_centers: wp.array[wp.vec2],
):
    """Snap each anchor's XY position [m] to the tile grid and keep the whole pool on its world's surface."""
    i = wp.tid()
    p = wp.transform_get_translation(body_q[body_indices[i]])
    o = world_origins[i]
    surface_center = surface_centers[i]
    allowed_half = (surface_sizes[i] - pool_size) * 0.5
    x = wp.floor((p[0] - o[0]) / tile_size + 0.5) * tile_size
    y = wp.floor((p[1] - o[1]) / tile_size + 0.5) * tile_size
    window_centers[i] = wp.vec2(
        wp.clamp(o[0] + x, surface_center[0] - allowed_half[0], surface_center[0] + allowed_half[0]),
        wp.clamp(o[1] + y, surface_center[1] - allowed_half[1], surface_center[1] + allowed_half[1]),
    )


@wp.kernel(enable_backward=False)
def _recycle_particles(
    particle_world: wp.array[int],
    window_centers: wp.array[wp.vec2],
    template_positions: wp.array[wp.vec3],
    reset_requested: wp.array[int],
    dynamic_mass: wp.array[float],
    initial_plastic_volume_ratio: wp.array[float],
    window_size: wp.vec2,
    pool_size: wp.vec2,
    surface_meshes: wp.array[wp.uint64],
    ray_z: float,
    ray_length: float,
    reset_positions: wp.array[wp.vec3],
    is_dynamic: wp.array[int],
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_mass: wp.array[float],
    particle_inv_mass: wp.array[float],
    particle_qd_grad: wp.array[wp.mat33],
    particle_elastic_strain: wp.array[wp.mat33],
    particle_plastic_volume_ratio: wp.array[float],
    particle_stress: wp.array[wp.mat33],
    particle_transform: wp.array[wp.mat33],
    recycled: wp.array[int],
    mass_change_count: wp.array[int],
    surface_miss_count: wp.array[int],
    recycle_count: wp.array[int],
    site_pending: wp.array[int],
):
    """Wrap particles into the pool, restore the default material state, and zero the mass of the ring.

    ``template_positions`` holds fixed world XY coordinates [m] and particle-layer Z offsets [m].
    ``reset_positions`` holds surface-adjusted world XYZ positions [m]. ``reset_requested`` flags
    request reinitialization of a world. ``site_pending`` flags a particle whose ray missed the surface,
    so that it is placed again on the next update. Each counter is a one-element array shared by the launch.
    """
    i = wp.tid()
    world = particle_world[i]
    center = window_centers[world]
    template = template_positions[i]
    # Toroidal wrapping retains overlap and restores fresh material at the entering edge.
    x = template[0] + wp.floor((center[0] + 0.5 * pool_size[0] - template[0]) / pool_size[0]) * pool_size[0]
    y = template[1] + wp.floor((center[1] + 0.5 * pool_size[1] - template[1]) / pool_size[1]) * pool_size[1]
    # Float32 wrapping can round past the pool edge and miss the surface at its boundary.
    x = wp.clamp(x, center[0] - 0.5 * pool_size[0], center[0] + 0.5 * pool_size[0])
    y = wp.clamp(y, center[1] - 0.5 * pool_size[1], center[1] + 0.5 * pool_size[1])
    reset_position = reset_positions[i]
    reset_site = wp.abs(reset_position[0] - x) > 1.0e-5 or wp.abs(reset_position[1] - y) > 1.0e-5
    reset_particle = reset_requested[world] != 0 or site_pending[i] != 0
    if reset_site or reset_particle:
        hit, height = _surface_height(surface_meshes[world], x, y, ray_z, ray_length)
        if not hit:
            wp.atomic_add(surface_miss_count, 0, 1)
            recycled[i] = 0
            site_pending[i] = 1
            return
        site_pending[i] = 0
        reset_position = wp.vec3(x, y, height + template[2])
    dynamic = int(wp.abs(x - center[0]) < 0.5 * window_size[0] and wp.abs(y - center[1]) < 0.5 * window_size[1])
    reset_position_changed = wp.length(reset_position - reset_positions[i]) > 1.0e-5
    escaped = (
        wp.abs(particle_q[i][0] - center[0]) >= 0.5 * pool_size[0]
        or wp.abs(particle_q[i][1] - center[1]) >= 0.5 * pool_size[1]
    )
    # Ring particles are rewritten every step; only a new site or state counts as recycled.
    moved = reset_position_changed or escaped or dynamic != is_dynamic[i] or reset_particle
    recycled[i] = wp.where(moved, 1, 0)
    if moved:
        wp.atomic_add(recycle_count, 0, 1)
    if moved or dynamic == 0:
        particle_q[i] = reset_position
        particle_qd[i] = wp.vec3(0.0)
        particle_qd_grad[i] = wp.mat33(0.0)
        particle_elastic_strain[i] = wp.identity(n=3, dtype=float)
        particle_plastic_volume_ratio[i] = initial_plastic_volume_ratio[i]
        particle_stress[i] = wp.mat33(0.0)
        particle_transform[i] = wp.identity(n=3, dtype=float)
    target_mass = float(dynamic) * dynamic_mass[i]
    if particle_mass[i] != target_mass:
        wp.atomic_add(mass_change_count, 0, 1)
        particle_mass[i] = target_mass
        particle_inv_mass[i] = wp.where(dynamic != 0, 1.0 / dynamic_mass[i], 0.0)
    if moved:
        reset_positions[i] = reset_position
        is_dynamic[i] = dynamic


@wp.kernel(enable_backward=False)
def _pin_ring_particles(
    is_dynamic: wp.array[int],
    reset_positions: wp.array[wp.vec3],
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
):
    """Return ring particles to their reset positions [m] with zero velocity [m/s]."""
    i = wp.tid()
    if is_dynamic[i] == 0:
        particle_q[i] = reset_positions[i]
        particle_qd[i] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def _mark_arrived_material(
    layers: wp.array[int],
    next_layers: wp.array[int],
    previous_material_flags: wp.array[int],
    previous_density: wp.array[float],
    arrived: wp.array[int],
):
    """Select the slots whose sand became simulated material in the cache update that just ran."""
    i = wp.tid()
    # Layer 1 is the dynamic window. A slot loaded by this update was planned as empty (layer 0).
    loaded = next_layers[i] == 0
    was_material = (previous_material_flags[i] & 1) != 0 and previous_density[i] > 0.0
    arrived[i] = wp.where(layers[i] == 1 and (loaded or not was_material), 1, 0)


@wp.kernel(enable_backward=False)
def _refresh_density(mass: wp.array[float], volume: wp.array[float], density: wp.array[float]):
    """Update particle densities [kg/m^3] from masses [kg] and fixed reference volumes [m^3]."""
    i = wp.tid()
    density[i] = mass[i] / volume[i]


@wp.kernel(enable_backward=False)
def _set_world_dynamic_mass(
    particle_world: wp.array[int],
    selected: wp.array[wp.bool],
    density: wp.array[float],
    radius: wp.array[float],
    dynamic_mass: wp.array[float],
):
    """Store the mass [kg] restored to dynamic particles of the selected worlds."""
    i = wp.tid()
    world = particle_world[i]
    if selected[world]:
        r = radius[i]
        dynamic_mass[i] = density[world] * (8.0 * r * r * r)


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
    from .implicit_mpm_model import _create_body_collider_mesh  # noqa: PLC0415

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


class ParticleStreaming:
    """Fixed pool of particles that follows one anchor body per world.

    The pool is a rectangle of the dynamic window plus a ring of width ``margin`` on each side.
    Every particle keeps a lattice site that wraps around the pool, so when the window center moves
    by one ``tile_size`` step, the strip left behind reappears at the leading edge in the default
    material state, placed on ``surface_mesh``: one mesh for all worlds, or one mesh per world. Ring particles are kinematic: they carry zero mass and
    are returned to their sites by :meth:`post_step`. No particle is created or destroyed, and no
    history is kept for sand that leaves the pool.

    Create with :meth:`SolverImplicitMPM.set_particle_streaming`. Call :meth:`update` before each step
    with the state holding the anchor poses and particle kinematics, and :meth:`post_step` after it.
    Both can be recorded in a CUDA graph on a device supporting conditional nodes.

    With particle sleeping enabled, ring particles stay kinematic and recycled particles are woken
    with a fresh quiet timer.

    .. experimental::

        Runtime-only pool management. The interface may change.
    """

    def __init__(
        self,
        solver,
        state,
        *,
        body_indices: Sequence[int],
        size: Sequence[float],
        margin: float,
        tile_size: float,
        surface_mesh: wp.Mesh | Sequence[wp.Mesh],
        world_origins,
        spawn_heights,
        model=None,
    ):
        self.solver = solver
        # In a coupled solver the pool writes the parent model and reads the anchors from the parent state,
        # while the material history stays in the MPM entry's state.
        self._material_state = None if model is None else state
        model = self.model = solver.model if model is None else model
        if solver.model.particle_count != model.particle_count:
            raise ValueError("Particle streaming requires the MPM solver to own all particles in original order.")
        device = model.device
        world_count = model.world_count
        self.window_size = tuple(float(v) for v in size)
        self.margin = float(margin)
        self.tile_size = float(tile_size)
        if len(self.window_size) != 2 or not all(
            math.isfinite(v) and v > 0.0 for v in (*self.window_size, self.margin, self.tile_size)
        ):
            raise ValueError("Streaming window size, margin and tile size must be positive and finite.")
        if self.tile_size > self.margin:
            raise ValueError("Streaming tile size must not exceed the margin.")
        self.pool_size = tuple(v + 2.0 * self.margin for v in self.window_size)

        indices = np.asarray(body_indices)
        if indices.shape != (world_count,) or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Particle streaming needs exactly one anchor body index per world.")
        if np.any(indices < 0) or np.any(indices >= model.body_count):
            raise ValueError("Streaming anchor body indices must be valid body rows.")
        anchor_worlds = model.body_world.numpy()[indices]
        if np.any((anchor_worlds >= 0) & (anchor_worlds != np.arange(world_count))):
            raise ValueError("Each streaming anchor must belong to its pool's world.")
        # In a coupled solver the given state is the MPM entry's, which holds only that entry's bodies.
        solver._validate_reset_array(
            state.body_q, name="body_q", shape=(solver.model.body_count,), dtype=wp.transform, device=device
        )
        self.body_indices = wp.array(indices, dtype=int, device=device)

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
        if (
            np.any((flags & int(newton.ParticleFlags.ACTIVE)) == 0)
            or np.any(flags & int(newton.ParticleFlags.PROXY))
            or solver._mpm_model.deformable_collider_vertex_ranges
        ):
            raise ValueError("Particle streaming requires ordinary active material particles.")
        origins = np.asarray(world_origins, dtype=np.float32)
        heights = np.asarray(spawn_heights, dtype=np.float32)
        if (
            origins.shape != (world_count, 3)
            or heights.shape != (world_count,)
            or not np.isfinite(origins).all()
            or not np.isfinite(heights).all()
        ):
            raise ValueError("World origins and spawn heights must provide one finite entry per world.")
        self.world_origins = wp.array(origins, dtype=wp.vec3, device=device)
        self.window_centers = wp.array(origins[:, :2], dtype=wp.vec2, device=device)

        # The meshes are kept so that their IDs stay valid.
        self.surface_meshes, self.surface_ids, bounds = _world_surfaces(surface_mesh, world_count, device)
        self.surface_bounds = bounds
        self._surface_centers = wp.array(0.5 * (bounds[:, 0, :2] + bounds[:, 1, :2]), dtype=wp.vec2, device=device)
        self._surface_sizes = wp.array(bounds[:, 1, :2] - bounds[:, 0, :2], dtype=wp.vec2, device=device)
        self._ray_z = float(bounds[:, 1, 2].max() + 1.0)
        self._ray_length = float(bounds[:, 1, 2].max() - bounds[:, 0, 2].min() + 2.0)
        if np.any(origins[:, :2] - 0.5 * np.asarray(self.pool_size) < bounds[:, 0, :2]) or np.any(
            origins[:, :2] + 0.5 * np.asarray(self.pool_size) > bounds[:, 1, :2]
        ):
            raise ValueError("The surface mesh must contain every initial particle pool.")

        template = model.particle_q.numpy().copy()
        template[:, 2] -= heights[particle_world]
        self.template_positions = wp.array(template, dtype=wp.vec3, device=device)
        self.reset_positions = wp.clone(model.particle_q)
        self.particle_is_dynamic = wp.ones(model.particle_count, dtype=int, device=device)
        self.dynamic_mass = wp.clone(model.particle_mass)
        mass = self.dynamic_mass.numpy()
        if np.any(mass <= 0.0) or not np.isfinite(mass).all():
            raise ValueError("Initial particle masses must be positive and finite.")
        self.initial_plastic_volume_ratio = wp.clone(state.mpm.particle_Jp)
        self.reset_requested = wp.ones(world_count, dtype=int, device=device)
        self.recycled = wp.zeros(model.particle_count, dtype=int, device=device)
        self._site_pending = wp.zeros(model.particle_count, dtype=int, device=device)
        self._counts = wp.zeros(3, dtype=int, device=device)
        # Mass changes and recycles control GPU branches; surface misses accumulate until check_status().
        self.mass_change_count = self._counts[:1]
        self.surface_miss_count = self._counts[1:2]
        self.recycle_count = self._counts[2:]

    def update(self, state: newton.State) -> None:
        """Move the pools to their anchors and recycle particles before one solver step.

        Args:
            state: State holding the anchor ``body_q`` and the particle kinematics to update.
        """
        model = self.model
        wp.launch(
            _update_window_center,
            dim=model.world_count,
            inputs=[
                state.body_q,
                self.body_indices,
                self.world_origins,
                self._surface_centers,
                self._surface_sizes,
                wp.vec2(*self.pool_size),
                self.tile_size,
            ],
            outputs=[self.window_centers],
            device=model.device,
        )
        self.mass_change_count.zero_()
        self.recycle_count.zero_()
        material_state = state if self._material_state is None else self._material_state
        material = material_state.mpm
        wp.launch(
            _recycle_particles,
            dim=model.particle_count,
            inputs=[
                self.particle_world,
                self.window_centers,
                self.template_positions,
                self.reset_requested,
                self.dynamic_mass,
                self.initial_plastic_volume_ratio,
                wp.vec2(*self.window_size),
                wp.vec2(*self.pool_size),
                self.surface_ids,
                self._ray_z,
                self._ray_length,
            ],
            outputs=[
                self.reset_positions,
                self.particle_is_dynamic,
                state.particle_q,
                state.particle_qd,
                model.particle_mass,
                model.particle_inv_mass,
                material.particle_qd_grad,
                material.particle_elastic_strain,
                material.particle_Jp,
                material.particle_stress,
                material.particle_transform,
                self.recycled,
                self.mass_change_count,
                self.surface_miss_count,
                self.recycle_count,
                self._site_pending,
            ],
            device=model.device,
        )
        self.reset_requested.zero_()
        wp.capture_if(self.mass_change_count, self._refresh_particle_mass)
        # A particle recycled between two dynamic sites keeps its mass, but not its contact history.
        wp.capture_if(self.recycle_count, lambda: self.solver._clear_reset_warmstarts(None, (None, None)))
        if self.solver._particle_activity is not None:
            wp.capture_if(
                self.recycle_count,
                lambda: self.solver._particle_activity.reset_particles(material_state, self.recycled),
            )

    def post_step(self, state: newton.State) -> None:
        """Remove numerical drift of the kinematic ring from the step's output state."""
        wp.launch(
            _pin_ring_particles,
            dim=self.model.particle_count,
            inputs=[self.particle_is_dynamic, self.reset_positions, state.particle_q, state.particle_qd],
            device=self.model.device,
        )

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Request reinitialization of the selected worlds' pools at the next :meth:`update`.

        Args:
            world_mask: Boolean mask of length ``world_count + 1``. The last entry
                selects global entities and is ignored by the pool. None selects all worlds.
        """
        world_mask = self.solver._normalize_reset_world_mask(world_mask)
        if world_mask is None:
            self.reset_requested.fill_(1)
        else:
            wp.launch(
                _mark_resets,
                dim=self.model.world_count,
                inputs=[world_mask, self.reset_requested],
                device=self.model.device,
            )

    def set_dynamic_particle_density(self, density: wp.array[float], world_mask: wp.array[wp.bool]) -> None:
        """Update the mass restored to dynamic particles after a material density change.

        This does not change which particles are dynamic and does not write solver material parameters.

        Args:
            density: Nominal material density [kg/m^3] per world.
            world_mask: Boolean mask selecting the worlds whose stored masses are updated.
        """
        wp.launch(
            _set_world_dynamic_mass,
            dim=self.model.particle_count,
            inputs=[self.particle_world, world_mask, density, self.model.particle_radius],
            outputs=[self.dynamic_mass],
            device=self.model.device,
        )

    def check_status(self) -> None:
        """Raise if a recycled particle missed the surface mesh since the last check. Reads from the device."""
        if self.surface_miss_count.numpy()[0]:
            self.surface_miss_count.zero_()
            raise ValueError("Recycled particles left the streaming surface mesh.")

    def _restore_mass(self) -> None:
        """Restore the model's masses when streaming is disabled."""
        self.model.particle_mass.assign(self.dynamic_mass)
        # the dynamic masses are positive, and a density change may have replaced the initial ones
        self.model.particle_inv_mass.assign(1.0 / self.dynamic_mass.numpy())
        self._refresh_particle_mass()

    def _refresh_particle_mass(self) -> None:
        """Synchronize changed masses and invalidate warm starts inside the GPU branch."""
        solver_model = self.solver.model
        for name in ("particle_mass", "particle_inv_mass"):
            if getattr(solver_model, name) is not getattr(self.model, name):
                wp.copy(getattr(solver_model, name), getattr(self.model, name))
        # Radius, volume, collider membership and constitutive parameters are unchanged.
        derived = self.solver._mpm_model
        wp.launch(
            _refresh_density,
            dim=self.model.particle_count,
            inputs=[solver_model.particle_mass, derived.particle_volume],
            outputs=[derived.particle_density],
            device=self.model.device,
        )
        activity = self.solver._particle_activity
        if activity is not None:
            wp.launch(
                _refresh_density,
                dim=self.model.particle_count,
                inputs=[solver_model.particle_mass, derived.particle_volume],
                outputs=[activity.base_density],
                device=self.model.device,
            )
        # A full solver reset also clears sparse-grid error status and is forbidden during capture.
        # Recycling only invalidates warm starts. The colliders did not move, so their pose history stays.
        self.solver._clear_reset_warmstarts(None, (None, None))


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
    no particles has no pool. With particle sleeping enabled, sand entering the patch arrives at rest and may
    sleep at once; sand that stays keeps its sleep history.

    Create with :meth:`SolverImplicitMPM.set_particle_streaming`. Call :meth:`update` before each step
    with the state holding the tracked bodies' poses and the particle kinematics, and :meth:`post_step`
    after it. Both only launch kernels, so they can be recorded in a CUDA graph.

    .. experimental::

        Runtime-only pool management. The interface may change.
    """

    def __init__(
        self,
        solver,
        state,
        *,
        body_indices,
        patch_size: Sequence[float],
        patch_margin: float,
        tile_size: float,
        depth: float,
        surface_mesh: wp.Mesh | Sequence[wp.Mesh],
        world_origins,
        tile_template,
        tile_radius: float,
        max_cached_particles_per_world: int,
        max_visited_tiles_per_world: int,
        settle_time_s: float,
        settle_speed: float,
        settle_dt: float,
        world_bounds=None,
        cache_property: Sequence[str] | None = None,
        model=None,
    ):
        from .particle_cache import CACHE_PROPERTIES, ParticleStateCache  # noqa: PLC0415

        self.solver = solver
        # In a coupled solver ``model`` is the parent model; the material history stays in the MPM entry's state.
        self._material_state = None if model is None else state
        model = self.model = solver.model if model is None else model
        if solver.model.particle_count != model.particle_count:
            raise ValueError("Particle streaming requires the MPM solver to own all particles in original order.")
        device = model.device
        world_count = model.world_count
        self.patch_size = tuple(float(v) for v in patch_size)
        self.patch_margin = float(patch_margin)
        self.tile_size = float(tile_size)
        if (
            len(self.patch_size) != 2
            or min(self.patch_size) <= 0.0
            or self.patch_margin <= 0.0
            or self.tile_size <= 0.0
        ):
            raise ValueError("Streaming patch size, patch margin and tile size must be positive.")
        if self.tile_size > self.patch_margin:
            raise ValueError("Streaming tile size must not exceed the patch margin.")
        self.pool_size = tuple(v + 2.0 * self.patch_margin for v in self.patch_size)
        tiles = np.asarray(self.pool_size) / self.tile_size
        if np.any(np.abs(tiles - np.rint(tiles)) > 1.0e-6):
            raise ValueError("The patch with its margin on both sides must be a whole number of tiles along X and Y.")

        indices = np.asarray(body_indices, dtype=np.int32)
        if indices.ndim == 1:
            indices = indices[:, None]
        if indices.ndim != 2 or indices.shape[0] != world_count or np.any(indices[:, 0] < 0):
            raise ValueError("Particle streaming needs at least one anchor body index per world.")
        if np.any((indices[:, 1:] >= 0) & (indices[:, :-1] < 0)):
            raise ValueError("A world with fewer anchors pads its row of body indices with -1 at the end only.")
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
        # A world without particles has no pool: its anchors load no tiles.
        self.tracked_body_counts[np.bincount(particle_world, minlength=world_count) == 0] = 0
        origins = np.asarray(world_origins, dtype=np.float32)
        if origins.shape != (world_count, 3):
            raise ValueError("World origins must provide one entry per world.")
        # The center-update kernel uses these origins to quantize pool movement.
        self.origins = wp.array(origins, dtype=wp.vec3, device=device)
        self.patch_centers = wp.array(
            np.repeat(origins[:, None, :2], indices.shape[1], axis=1), dtype=wp.vec2, device=device
        )
        self.particle_reset_positions = wp.clone(model.particle_q)
        self.particle_is_dynamic = wp.ones(model.particle_count, dtype=int, device=device)
        self.particle_dynamic_mass = wp.clone(model.particle_mass)
        if np.any(self.particle_dynamic_mass.numpy() <= 0.0):
            raise ValueError("Initial particle masses must be positive; streaming assigns zero mass to the ring.")
        self.initial_particle_plastic_volume_ratio = wp.clone(state.mpm.particle_Jp)
        self.reset_requested = wp.ones(world_count, dtype=int, device=device)
        self.surface_miss_count = wp.zeros(1, dtype=int, device=device)
        self._arrived = wp.zeros(model.particle_count, dtype=int, device=device)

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
        self.depth = float(depth)
        # Rectangle that holds each world's pool: its surface mesh, or one rectangle per world when the worlds
        # share a mesh but have separate grounds (``world_bounds`` as ``(world_count, 4)``: x min, y min, x max,
        # y max [m]).
        if world_bounds is None:
            limits = np.concatenate((bounds[:, 0, :2], bounds[:, 1, :2]), axis=1)
        else:
            limits = np.asarray(world_bounds, dtype=np.float32)
            if limits.shape != (world_count, 4) or np.any(limits[:, 2:] - limits[:, :2] < np.asarray(self.pool_size)):
                raise ValueError("World bounds need one rectangle per world that is at least as large as the pool.")
        self.surface_center = wp.array(0.5 * (limits[:, :2] + limits[:, 2:]), dtype=wp.vec2, device=device)
        self.surface_size = wp.array(limits[:, 2:] - limits[:, :2], dtype=wp.vec2, device=device)
        self.tile_template = np.asarray(tile_template, dtype=np.float32)
        self.tile_radius = float(tile_radius)
        self.particle_cache = ParticleStateCache(
            self,
            depth=self.depth,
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
        cache = self.particle_cache
        heights = cache.template.q.numpy()[:, 2]
        layers = max(1, round(self.depth / (2.0 * self.tile_radius)))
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

    def update(self, state: newton.State) -> None:
        """Move the pools to their anchors and page tiles before one solver step.

        Args:
            state: State holding the anchor ``body_q`` and the particle kinematics to update.
        """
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
            device=self.model.device,
        )
        material_state = state if self._material_state is None else self._material_state
        # Everything stays on the device, so this is valid inside a CUDA graph.
        self.particle_cache.update(state, material_state)
        wp.capture_if(self.particle_cache.changed, lambda: self._refresh_particle_mass(material_state))
        self.reset_requested.zero_()

    def post_step(self, state: newton.State) -> None:
        """Remove numerical drift of the kinematic ring after the solver advected it."""
        wp.launch(
            _pin_ring_particles,
            dim=self.model.particle_count,
            inputs=[self.particle_is_dynamic, self.particle_reset_positions, state.particle_q, state.particle_qd],
            device=self.model.device,
        )

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Request reinitialization of the selected worlds' pools and history at the next :meth:`update`.

        Args:
            world_mask: Boolean mask of length ``world_count + 1``. The last entry
                selects global entities and is ignored by the pool. None selects all worlds.
        """
        world_mask = self.solver._normalize_reset_world_mask(world_mask)
        if world_mask is None:
            self.reset_requested.fill_(1)
        else:
            wp.launch(
                _mark_resets,
                dim=self.model.world_count,
                inputs=[world_mask, self.reset_requested],
                device=self.model.device,
            )

    def set_dynamic_particle_density(self, density: wp.array, world_mask: wp.array) -> None:
        """Update the mass given to newly generated dynamic particles after a material density change.

        Args:
            density: Nominal material density [kg/m^3] per world.
            world_mask: Boolean mask selecting the worlds whose stored masses are updated.
        """
        wp.launch(
            _set_world_dynamic_mass,
            dim=self.model.particle_count,
            inputs=[self.particle_world, world_mask, density, self.model.particle_radius],
            outputs=[self.particle_dynamic_mass],
            device=self.model.device,
        )

    def check_status(self) -> None:
        """Raise if a generated particle missed the surface or a capacity was exceeded. Reads from the device."""
        if self.surface_miss_count.numpy()[0]:
            self.surface_miss_count.zero_()
            raise ValueError("Generated particles left the streaming surface mesh.")
        self.particle_cache.check_errors()

    def _restore_mass(self) -> None:
        """Leave the slots as last paged when streaming is disabled; spare slots hold no material to restore."""

    def _refresh_particle_mass(self, material_state) -> None:
        """Synchronize paged particle properties and invalidate solver warm starts inside the GPU branch."""
        solver_model = self.solver.model
        for name in ("particle_mass", "particle_inv_mass", "particle_radius", "particle_flags"):
            if getattr(solver_model, name) is not getattr(self.model, name):
                wp.copy(getattr(solver_model, name), getattr(self.model, name))
        # The pool holds only ordinary material particles, with no particle-backed colliders.
        derived = self.solver._mpm_model
        wp.launch(
            refresh_cached_properties,
            dim=self.model.particle_count,
            inputs=[self.model.particle_mass, self.model.particle_radius, self.model.particle_flags],
            outputs=[
                derived.particle_volume,
                derived.particle_density,
                derived.material_particle_volume,
                derived.particle_flags,
                derived.material_particle_flags,
            ],
            device=self.model.device,
        )
        activity = self.solver._particle_activity
        if activity is not None:
            # Sand entering the dynamic window is restored or template-settled, so it arrives at rest and may
            # sleep at once. Sand that stayed keeps its sleep history.
            wp.launch(
                _mark_arrived_material,
                dim=self.model.particle_count,
                inputs=[
                    self.particle_cache.layers,
                    self.particle_cache.next_layers,
                    activity.base_material_flags,
                    activity.base_density,
                ],
                outputs=[self._arrived],
                device=self.model.device,
            )
            activity.refresh_material(derived)
            activity.settle_particles(material_state, self._arrived)
        # A full solver reset also clears sparse-grid error status and is forbidden during capture.
        # Paging only invalidates warm starts. The colliders did not move, so their pose history stays.
        self.solver._clear_reset_warmstarts(None, (None, None))
