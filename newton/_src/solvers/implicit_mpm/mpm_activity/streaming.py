# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed pool of implicit-MPM particles that follows an anchor body in each world."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import warp as wp

import newton

from ....core.reset import normalize_reset_world_mask
from .sleeping import ParticleSleeping


@wp.func
def _surface_height(mesh: wp.uint64, x: float, y: float, ray_z: float, ray_length: float):
    """Cast downward at world XY [m] and return whether the mesh was hit and its height [m]."""
    query = wp.mesh_query_ray(mesh, wp.vec3(x, y, ray_z), wp.vec3(0.0, 0.0, -1.0), ray_length)
    height = ray_z - query.t
    return query.result, height


@wp.kernel(enable_backward=False)
def _mark_resets(selected: wp.array[wp.bool], worlds: wp.array[int], pending: wp.array[wp.bool]):
    """Mark selected worlds for particle reinitialization."""
    i = wp.tid()
    if selected[worlds[i]]:
        pending[i] = True


@wp.kernel(enable_backward=False)
def _update_window_center(
    body_q: wp.array[wp.transform],
    body_indices: wp.array[int],
    world_origins: wp.array[wp.vec3],
    lower: wp.array[wp.vec2],
    upper: wp.array[wp.vec2],
    tile_size: float,
    window_centers: wp.array[wp.vec2],
):
    """Snap each anchor's XY position [m] to the tile grid and keep the whole pool on the surface."""
    i = wp.tid()
    p = wp.transform_get_translation(body_q[body_indices[i]])
    o = world_origins[i]
    x = wp.floor((p[0] - o[0]) / tile_size + 0.5) * tile_size
    y = wp.floor((p[1] - o[1]) / tile_size + 0.5) * tile_size
    window_centers[i] = wp.vec2(
        wp.clamp(o[0] + x, lower[i][0], upper[i][0]),
        wp.clamp(o[1] + y, lower[i][1], upper[i][1]),
    )


@wp.kernel(enable_backward=False)
def _recycle_particles(
    particle_world: wp.array[int],
    window_centers: wp.array[wp.vec2],
    template_positions: wp.array[wp.vec3],
    reset_requested: wp.array[wp.bool],
    dynamic_mass: wp.array[float],
    initial_plastic_volume_ratio: wp.array[float],
    window_size: wp.vec2,
    pool_size: wp.vec2,
    surface_ids: wp.array[wp.uint64],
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
    force: wp.array[wp.vec3],
    quiet: wp.array[float],
    surface_miss_count: wp.array[int],
):
    """Wrap particles into the pool, restore the default material state, and zero the mass of the ring.

    ``template_positions`` holds fixed world XY coordinates [m] and particle-layer Z offsets [m].
    ``reset_positions`` holds surface-adjusted world XYZ positions [m]. A requested reset
    stays pending for each particle until its ray hits the surface.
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
    # A site wraps by whole pool widths. Ignore roundoff at an unchanged boundary.
    reset_site = (
        reset_requested[i]
        or wp.abs(reset_position[0] - x) > 0.5 * pool_size[0]
        or wp.abs(reset_position[1] - y) > 0.5 * pool_size[1]
    )
    if reset_site:
        hit, height = _surface_height(surface_ids[world], x, y, ray_z, ray_length)
        if not hit:
            wp.atomic_add(surface_miss_count, 0, 1)
            return
        reset_position = wp.vec3(x, y, height + template[2])
        reset_requested[i] = False
    dynamic = int(wp.abs(x - center[0]) < 0.5 * window_size[0] and wp.abs(y - center[1]) < 0.5 * window_size[1])
    escaped = (
        wp.abs(particle_q[i][0] - center[0]) >= 0.5 * pool_size[0]
        or wp.abs(particle_q[i][1] - center[1]) >= 0.5 * pool_size[1]
    )
    # Ring particles are rewritten every step; only a new site or state counts as recycled.
    moved = reset_site or escaped or dynamic != is_dynamic[i]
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
        particle_mass[i] = target_mass
        particle_inv_mass[i] = wp.where(dynamic != 0, 1.0 / dynamic_mass[i], 0.0)
    if moved:
        if force:
            force[i] = wp.vec3(0.0)
        if quiet:
            quiet[i] = 0.0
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


def _validate_density(model: newton.Model, density: wp.array[float], world_mask: wp.array[wp.bool]) -> None:
    n, device = model.world_count, model.device
    if density.shape != (n,) or density.dtype != wp.float32 or density.device != device:
        raise ValueError("Expected one float32 density per world on the model device.")
    if world_mask.shape not in ((n,), (n + 1,)) or world_mask.dtype != wp.bool or world_mask.device != device:
        raise ValueError("Expected a boolean selection per world on the model device.")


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


@wp.kernel(enable_backward=False)
def _set_dynamic_density(
    worlds: wp.array[int],
    selected: wp.array[wp.bool],
    density: wp.array[float],
    radius: wp.array[float],
    mass: wp.array[float],
    inv_mass: wp.array[float],
):
    i = wp.tid()
    world = worlds[i]
    if selected[world]:
        r = radius[i]
        value = density[world] * (8.0 * r * r * r)
        if value > 0.0 and wp.isfinite(value) and wp.isfinite(1.0 / value):
            mass[i] = value
            inv_mass[i] = 1.0 / value


class ParticleStreaming:
    """Fixed pool of particles that follows one anchor body per world.

    The pool is a rectangle of the dynamic window plus a ring of width ``margin`` on each side.
    Every particle keeps a lattice site that wraps around the pool, so when the window center moves
    by one ``tile_size`` step, the strip left behind reappears at the leading edge in the default
    material state, placed on ``surface_mesh``. Ring particles are kinematic: they carry zero mass and
    are returned to their sites by :meth:`post_step`. Overlap is defined by template sites. A grain
    that moves away from its site loses its history when that site wraps or enters the ring, even
    if the grain itself is still inside the window. Size the window to contain the disturbed sites.

    This is a limit of the pool to accept: it keeps no deformation history of the material it leaves,
    and it does not follow grains that spread far from their sites. Where neither is needed, the pool
    is the cheap choice, and it can be enough to train a locomotion policy.

    .. experimental::

        Standalone Z-up PIC with grid contacts and grid strain. Use a static
        surface mesh covering all windows. The helper owns the model mass
        arrays until :meth:`restore` and clears applied forces on recycled
        particles. Apply new forces after moving the pool.

    Call :meth:`pre_step` before sleeping classification, then notify the solver
    with ``ModelFlags.PARTICLE_PROPERTIES`` before stepping. When using sleeping,
    restore its support particles and notify the solver again before calling
    the pool's :meth:`post_step`. Capture both notifications with the step.
    Update render-grain frames before restoring sleeping support, while its
    velocity gradients are zero. Check :meth:`check_status` outside capture
    before accepting a rollout.

    Args:
        model: Model holding the anchor bodies and the particle template. Initialize each
            layer at ``spawn_heights[world] + offset``. The pool places each particle at the
            ray-cast surface height plus this offset, so the template must exclude terrain
            elevation changes.
        config: Configuration used to construct the implicit MPM solver.
        body_indices: One anchor body per world.
        size: Width and depth of the moving window [m].
        margin: Width of the stationary ring [m].
        tile_size: Anchor snapping interval [m], at most the margin.
        surface_mesh: One shared static surface or one per world, in world coordinates [m].
        world_origins: Initial centers [m], shape (world_count, 3).
        spawn_heights: Initial surface elevations [m], one per world.
        sleeping: Optional sleeping helper whose timers reset at recycled sites.
    """

    def __init__(
        self,
        model: newton.Model,
        config: newton.solvers.SolverImplicitMPM.Config,
        *,
        body_indices: Sequence[int],
        size: Sequence[float],
        margin: float,
        tile_size: float,
        surface_mesh: wp.Mesh | Sequence[wp.Mesh],
        world_origins: Sequence[Sequence[float]],
        spawn_heights: Sequence[float],
        sleeping: ParticleSleeping | None = None,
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
        if sleeping is not None and sleeping._model is not model:
            raise ValueError("Streaming and sleeping must use the same model.")
        self._sleeping = sleeping
        self._model = model
        device = model.device
        world_count = model.world_count
        self._window_size = tuple(float(v) for v in size)
        self._margin = float(margin)
        self._tile_size = float(tile_size)
        if len(self._window_size) != 2 or not all(
            math.isfinite(v) and v > 0.0 for v in (*self._window_size, self._margin, self._tile_size)
        ):
            raise ValueError("Streaming window size, margin and tile size must be positive and finite.")
        if self._tile_size > self._margin:
            raise ValueError("Streaming tile size must not exceed the margin.")
        self._pool_size = tuple(v + 2.0 * self._margin for v in self._window_size)

        indices = np.asarray(body_indices)
        if indices.shape != (world_count,) or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Particle streaming needs exactly one anchor body index per world.")
        if np.any(indices < 0) or np.any(indices >= model.body_count):
            raise ValueError("Streaming anchor body indices must be valid body rows.")
        anchor_worlds = model.body_world.numpy()[indices]
        if np.any((anchor_worlds >= 0) & (anchor_worlds != np.arange(world_count))):
            raise ValueError("Each streaming anchor must belong to its pool's world.")
        self._body_indices = wp.array(indices, dtype=int, device=device)

        particle_world = model.particle_world.numpy()
        if (
            len(particle_world) == 0
            or (world_count > 1 and np.any(particle_world < 0))
            or np.any(particle_world >= world_count)
        ):
            raise ValueError("Streamed particles must belong to valid worlds.")
        # A single standalone world can use the builder's unscoped world ID.
        self._particle_world = (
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
        origins = np.asarray(world_origins, dtype=np.float32)
        heights = np.asarray(spawn_heights, dtype=np.float32)
        if (
            origins.shape != (world_count, 3)
            or heights.shape != (world_count,)
            or not np.isfinite(origins).all()
            or not np.isfinite(heights).all()
        ):
            raise ValueError("World origins and spawn heights must provide one finite entry per world.")
        self._world_origins = wp.array(origins, dtype=wp.vec3, device=device)
        self._window_centers = wp.array(origins[:, :2], dtype=wp.vec2, device=device)

        self._surface_meshes, self._surface_ids, bounds = _world_surfaces(surface_mesh, world_count, device)
        self._ray_z = float(bounds[:, 1, 2].max()) + 1.0
        self._ray_length = self._ray_z - float(bounds[:, 0, 2].min()) + 1.0
        # Compare in mesh precision so an exactly fitting pool remains admissible.
        half = np.asarray(self._pool_size, dtype=bounds.dtype) * 0.5
        if np.any(origins[:, :2] - half < bounds[:, 0, :2]) or np.any(origins[:, :2] + half > bounds[:, 1, :2]):
            raise ValueError("The surface mesh must contain every initial particle pool.")

        self._lower = wp.array(bounds[:, 0, :2] + half, dtype=wp.vec2, device=device)
        self._upper = wp.array(bounds[:, 1, :2] - half, dtype=wp.vec2, device=device)
        template = model.particle_q.numpy().copy()
        template[:, 2] -= heights[particle_world]
        self._template_positions = wp.array(template, dtype=wp.vec3, device=device)
        self._reset_positions = wp.clone(model.particle_q)
        self._particle_is_dynamic = wp.ones(model.particle_count, dtype=int, device=device)
        self._mass = model.particle_mass
        self._inv_mass = model.particle_inv_mass
        self._dynamic_mass = wp.clone(self._mass)
        mass = self._dynamic_mass.numpy()
        if np.any(mass <= 0.0) or not np.isfinite(mass).all():
            raise ValueError("Initial particle masses must be positive and finite.")
        self._dynamic_inv_mass = wp.clone(self._inv_mass)
        self._initial_plastic_volume_ratio = wp.clone(model.mpm.particle_Jp)
        self._reset_requested = wp.ones(model.particle_count, dtype=wp.bool, device=device)
        self._surface_miss_count = wp.zeros(1, dtype=int, device=device)

    def pre_step(self, state: newton.State) -> None:
        """Move the window and initialize particles entering the simulated region."""
        model = self._model
        if state.body_q is None or state.body_q.shape != (model.body_count,) or state.body_q.device != model.device:
            raise ValueError("Anchor poses must match the model body count and device.")
        if state.particle_q.shape != self._mass.shape or state.particle_q.device != model.device:
            raise ValueError("Particle state must match the model particle count and device.")
        wp.launch(
            _update_window_center,
            dim=model.world_count,
            inputs=[
                state.body_q,
                self._body_indices,
                self._world_origins,
                self._lower,
                self._upper,
                self._tile_size,
            ],
            outputs=[self._window_centers],
            device=model.device,
        )
        material = state.mpm
        wp.launch(
            _recycle_particles,
            dim=model.particle_count,
            inputs=[
                self._particle_world,
                self._window_centers,
                self._template_positions,
                self._reset_requested,
                self._dynamic_mass,
                self._initial_plastic_volume_ratio,
                wp.vec2(*self._window_size),
                wp.vec2(*self._pool_size),
                self._surface_ids,
                self._ray_z,
                self._ray_length,
            ],
            outputs=[
                self._reset_positions,
                self._particle_is_dynamic,
                state.particle_q,
                state.particle_qd,
                self._mass,
                self._inv_mass,
                material.particle_qd_grad,
                material.particle_elastic_strain,
                material.particle_Jp,
                material.particle_stress,
                material.particle_transform,
                state.particle_f,
                self._sleeping._quiet if self._sleeping is not None else None,
                self._surface_miss_count,
            ],
            device=model.device,
        )

    def post_step(self, state: newton.State) -> None:
        """Remove numerical drift of the kinematic ring from the step's output state."""
        wp.launch(
            _pin_ring_particles,
            dim=self._model.particle_count,
            inputs=[self._particle_is_dynamic, self._reset_positions, state.particle_q, state.particle_qd],
            device=self._model.device,
        )

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Request reinitialization of the selected worlds' pools at the next :meth:`pre_step`.

        Args:
            world_mask: Boolean mask of length ``world_count + 1``. The last entry
                selects global entities and is ignored by the pool. None selects all worlds.
        """
        world_mask = normalize_reset_world_mask(
            world_mask, world_count=self._model.world_count, device=self._model.device
        )
        if world_mask is None:
            self._reset_requested.fill_(True)
        else:
            wp.launch(
                _mark_resets,
                dim=self._model.particle_count,
                inputs=[world_mask, self._particle_world, self._reset_requested],
                device=self._model.device,
            )

    def set_dynamic_particle_density(self, density: wp.array[float], world_mask: wp.array[wp.bool]) -> None:
        """Set the density [kg/m³] applied by the next :meth:`pre_step` or :meth:`restore`.

        Supply one value and one selection flag per world. The optional global mask entry is ignored.
        Invalid densities leave the previous mass unchanged.
        """
        _validate_density(self._model, density, world_mask)
        wp.launch(
            _set_dynamic_density,
            dim=self._model.particle_count,
            inputs=[self._particle_world, world_mask, density, self._model.particle_radius],
            outputs=[self._dynamic_mass, self._dynamic_inv_mass],
            device=self._model.device,
        )

    def check_status(self) -> None:
        """Raise if a recycled particle missed the surface mesh since the last check. Reads from the device."""
        if self._surface_miss_count.numpy()[0]:
            self._surface_miss_count.zero_()
            raise RuntimeError("Recycled particles left the streaming surface mesh.")

    def restore(self) -> None:
        """Restore dynamic masses before detaching the pool and notifying the solver."""
        if self._sleeping is not None:
            self._sleeping.restore()
        self._mass.assign(self._dynamic_mass)
        self._inv_mass.assign(self._dynamic_inv_mass)
