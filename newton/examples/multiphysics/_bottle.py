# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Water simulation and reconstruction used only by the bottle example.

BottleFluid solves XPBD water density and shell contact in cm/kg/s. Prescribed
walls and deformable proxies share the same constraints; the bottle example
exchanges pressure and contact reactions through the proxies. BottleSurface clips
Newton's native ParticleSurface reconstruction against the deformed shell, in meters.
A classification cap leaves the physical neck open for contact and rendering.

Fluid kernels follow Position Based Fluids (2013) and XPBD (2016), equation 18:
https://mmacklin.com/pbf_sig_preprint.pdf and https://mmacklin.com/xpbd.pdf.
"""

import math

import numpy as np
import warp as wp

from newton.geometry import ParticleSurface
from newton.utils import MeshAdjacency
from newton.viewer import ViewerRTX


# TODO: Remove once Warp owns captured grid metadata instead of sharing it:
# https://github.com/NVIDIA/warp/blob/b346b941a4c0cd19c510db67d6506d781464ed5b/warp/native/hashgrid.cpp#L319-L355
@wp.func_native("""
    static_assert(sizeof(wp::HashGrid_t<float>) <= 16 * sizeof(uint64_t),
                  "Bottle fluid hash-grid descriptor storage is too small");
    auto* descriptor = reinterpret_cast<wp::HashGrid_t<float>*>(grid);
    auto* saved = reinterpret_cast<wp::HashGrid_t<float>*>(storage.data);
    if (restore) {
        *descriptor = *saved;
    } else {
        *saved = *descriptor;
    }
""")
def _copy_grid_descriptor(grid: wp.uint64, storage: wp.array[wp.uint64], restore: bool): ...


@wp.kernel
def _grid_descriptor(grid: wp.uint64, storage: wp.array[wp.uint64], restore: bool):
    _copy_grid_descriptor(grid, storage, restore)


@wp.func
def _poly6(delta: wp.vec3, h: float):
    r2 = wp.dot(delta, delta)
    value = float(0.0)
    if r2 < h * h:
        a = h * h - r2
        value = 315.0 / (64.0 * wp.pi * wp.pow(h, 9.0)) * a * a * a
    return value


@wp.func
def _spiky_gradient(delta: wp.vec3, h: float):
    r = wp.length(delta)
    value = wp.vec3(0.0)
    if r > 1.0e-6 and r < h:
        a = h - r
        value = -45.0 / (wp.pi * wp.pow(h, 6.0)) * a * a * delta / r
    return value


@wp.func
def _gradient_tensor(gradient: wp.vec3):
    length = wp.length(gradient)
    tensor = wp.mat33(0.0)
    if length > 0.0:
        tensor = wp.outer(gradient, gradient) / length
    return tensor


@wp.func
def _boundary_density(mesh: wp.uint64, point: wp.vec3, h: float):
    density = float(0.0)
    gradient = wp.vec3(0.0)
    face = int(-1)
    weights = wp.vec3(0.0)
    query = wp.mesh_query_point_no_sign(mesh, point, h)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        offset = point - closest
        distance = wp.length(offset)
        # A closest-distance cap stays continuous across triangle features.
        # Its radial gradient has the same barycentric shell Jacobian as contact.
        s = wp.clamp(distance / h, 0.0, 1.0)
        primitive = s - 4.0 / 3.0 * wp.pow(s, 3.0) + 6.0 / 5.0 * wp.pow(s, 5.0)
        primitive += -4.0 / 7.0 * wp.pow(s, 7.0) + wp.pow(s, 9.0) / 9.0
        density = 0.5 - 315.0 / 256.0 * primitive
        gradient = -315.0 / (256.0 * h) * wp.pow(1.0 - s * s, 4.0) * wp.normalize(offset)
        face = query.face
        weights = wp.vec3(query.u, query.v, 1.0 - query.u - query.v)
    return density, gradient, face, weights


@wp.kernel
def _sample_density_boundary(
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    mesh: wp.uint64,
    h: float,
    volume: float,
    indices: wp.array[int],
    densities: wp.array[float],
    gradients: wp.array[wp.vec3],
    faces: wp.array[int],
    weights: wp.array[wp.vec3],
    boundary_load: wp.array[float],
    self_gradients: wp.array[wp.vec3],
    fluid_load: wp.array[float],
):
    i = wp.tid()
    point = positions[i]
    density, gradient, face, barycentric = _boundary_density(mesh, point, h)
    gradients[i] = gradient
    faces[i] = face
    weights[i] = barycentric
    if face >= 0:
        for k in range(3):
            wp.atomic_add(boundary_load, indices[3 * face + k], wp.abs(barycentric[k]) * wp.length(gradient))
    tensor = wp.mat33(0.0)
    for j in wp.hash_grid_query(grid, point, h):
        delta = point - positions[j]
        density += volume * _poly6(delta, h)
        g = volume * _spiky_gradient(delta, h)
        gradient += g
        tensor += _gradient_tensor(g)
    densities[i] = density
    self_gradients[i] = gradient
    tensor += _gradient_tensor(gradient)
    # Both bounds dominate the largest eigenvalue of this Gram block. Using
    # its angular distribution avoids the overly conservative scalar trace.
    trace = tensor[0, 0] + tensor[1, 1] + tensor[2, 2]
    row0 = wp.abs(tensor[0, 0]) + wp.abs(tensor[0, 1]) + wp.abs(tensor[0, 2])
    row1 = wp.abs(tensor[1, 0]) + wp.abs(tensor[1, 1]) + wp.abs(tensor[1, 2])
    row2 = wp.abs(tensor[2, 0]) + wp.abs(tensor[2, 1]) + wp.abs(tensor[2, 2])
    fluid_load[i] = wp.min(trace, wp.max(row0, wp.max(row1, row2)))


@wp.kernel
def _coupled_density_multipliers(
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    indices: wp.array[int],
    shell_inv_mass: wp.array[float],
    boundary_load: wp.array[float],
    self_gradients: wp.array[wp.vec3],
    fluid_load: wp.array[float],
    mass: float,
    h: float,
    volume: float,
    compliance: float,
    multipliers: wp.array[float],
    multiplier_deltas: wp.array[float],
    densities: wp.array[float],
    boundary_gradients: wp.array[wp.vec3],
    boundary_faces: wp.array[int],
    boundary_weights: wp.array[wp.vec3],
):
    i = wp.tid()
    p = positions[i]
    density = densities[i]
    gradient_norm = wp.length(self_gradients[i])
    squared_gradient = gradient_norm * fluid_load[i]
    largest_gradient = gradient_norm
    for j in wp.hash_grid_query(grid, p, h):
        g_norm = wp.length(volume * _spiky_gradient(p - positions[j], h))
        squared_gradient += g_norm * fluid_load[j]
        largest_gradient = wp.max(largest_gradient, g_norm)
    wall_gradient = boundary_gradients[i]
    face = boundary_faces[i]
    weights = boundary_weights[i]
    if face >= 0:
        for k in range(3):
            vertex = indices[3 * face + k]
            ratio = mass * shell_inv_mass[vertex]
            # The row-sum bound includes shared water and shell degrees of
            # freedom; independent diagonal Jacobi updates can overshoot.
            squared_gradient += ratio * wp.abs(weights[k]) * wp.length(wall_gradient) * boundary_load[vertex]
            largest_gradient = wp.max(largest_gradient, ratio * weights[k] * wp.length(wall_gradient))
    previous = multipliers[i]
    # Project the total unilateral multiplier, not the density deficit. A
    # negative constraint must release pressure accumulated earlier this step.
    constraint = density - 1.0
    delta_lambda = -(constraint + compliance * previous) / (squared_gradient + compliance + 0.01 / (h * h))
    # Limit the constraint multiplier, rather than independently clipping its
    # participants. The identical applied increment must reach both solvers.
    if largest_gradient > 0.0:
        limit = 0.2 * h / largest_gradient
        delta_lambda = wp.clamp(delta_lambda, -limit, limit)
    current = wp.min(previous + delta_lambda, 0.0)
    multipliers[i] = current
    multiplier_deltas[i] = current - previous


@wp.kernel
def _coupled_density_corrections(
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    multiplier_deltas: wp.array[float],
    boundary_gradients: wp.array[wp.vec3],
    boundary_faces: wp.array[int],
    boundary_weights: wp.array[wp.vec3],
    indices: wp.array[int],
    shell_inv_mass: wp.array[float],
    mass: float,
    h: float,
    volume: float,
    dt: float,
    corrections: wp.array[wp.vec3],
    shell_corrections: wp.array[wp.vec3],
    shell_impulses: wp.array[wp.vec3],
):
    i = wp.tid()
    p = positions[i]
    wall_delta = multiplier_deltas[i] * boundary_gradients[i]
    correction = wall_delta
    for j in wp.hash_grid_query(grid, p, h):
        if i != j:
            delta = p - positions[j]
            # PBF, section 4: https://mmacklin.com/pbf_sig_preprint.pdf
            # Short-range artificial pressure prevents particle pairing.
            # W(r)/W(0.3h), raised to the fourth power for the Poly6 kernel.
            ratio = wp.max(1.0 - wp.dot(delta, delta) / (h * h), 0.0) / 0.91
            ratio2 = ratio * ratio
            ratio6 = ratio2 * ratio2 * ratio2
            anti_clumping = -0.0005 * h * h * ratio6 * ratio6
            correction += (
                volume * (multiplier_deltas[i] + multiplier_deltas[j] + anti_clumping) * _spiky_gradient(delta, h)
            )
    corrections[i] = correction
    face = boundary_faces[i]
    if face >= 0:
        weights = boundary_weights[i]
        for k in range(3):
            vertex = indices[3 * face + k]
            impulse = -(mass * weights[k] / dt) * wall_delta
            wp.atomic_add(shell_impulses, vertex, impulse)
            wp.atomic_add(shell_corrections, vertex, (dt * shell_inv_mass[vertex]) * impulse)


@wp.kernel
def _add_corrections(positions: wp.array[wp.vec3], corrections: wp.array[wp.vec3]):
    i = wp.tid()
    positions[i] += corrections[i]


@wp.kernel
def _apply_shell_corrections(
    positions: wp.array[wp.vec3], corrections: wp.array[wp.vec3], boundary_load: wp.array[float]
):
    i = wp.tid()
    positions[i] += corrections[i]
    # Both phase accumulators are consumed before the next sampling pass.
    corrections[i] = wp.vec3(0.0)
    boundary_load[i] = 0.0


@wp.kernel
def _predict_boundary(
    previous: wp.array[wp.vec3], velocities: wp.array[wp.vec3], dt: float, positions: wp.array[wp.vec3]
):
    i = wp.tid()
    positions[i] = previous[i] + dt * velocities[i]


@wp.kernel
def _predict(
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    dt: float,
    predicted: wp.array[wp.vec3],
):
    i = wp.tid()
    predicted[i] = positions[i] + dt * velocities[i] + dt * dt * wp.vec3(0.0, 0.0, -981.0)


@wp.kernel
def _update_mouth_plane(points: wp.array[wp.vec3], indices: wp.array[int], plane: wp.array[wp.vec4]):
    count = indices.shape[0]
    if count < 3:
        return
    center = wp.vec3(0.0)
    for j in range(count):
        center += points[indices[j]] / float(count)
    normal = wp.vec3(0.0)
    for j in range(count):
        normal += wp.cross(points[indices[j]] - center, points[indices[(j + 1) % count]] - center)
    normal = wp.normalize(normal)
    plane[0] = wp.vec4(normal[0], normal[1], normal[2], -wp.dot(normal, center))


@wp.kernel
def _sample_shell_contacts(
    mesh: wp.uint64,
    indices: wp.array[int],
    boundary_flags: wp.array[wp.uint8],
    shell_previous: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    inside_bottle: wp.array[int],
    mouth_plane: wp.array[wp.vec4],
    radius: float,
    search_radius: float,
    faces: wp.array[int],
    weights_out: wp.array[wp.vec3],
    gradients: wp.array[wp.vec3],
    gaps: wp.array[float],
    boundary_load: wp.array[float],
):
    i = wp.tid()
    faces[i] = -1
    p = positions[i]
    old = previous[i]
    motion = p - old
    travel = wp.length(motion)
    crossed = bool(False)
    if travel > 1.0e-6:
        ray = wp.mesh_query_ray(mesh, old, motion / travel, travel)
        crossed = ray.result
    inside = inside_bottle[i]
    plane = mouth_plane[0]
    if not crossed and wp.dot(wp.vec3(plane[0], plane[1], plane[2]), p) + plane[3] > radius:
        inside = 0
    query = wp.mesh_query_point_no_sign(mesh, p, wp.max(search_radius, travel + radius))
    if query.result:
        weights = wp.vec3(query.u, query.v, 1.0 - query.u - query.v)
        a = indices[3 * query.face]
        b = indices[3 * query.face + 1]
        c = indices[3 * query.face + 2]
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        normal = wp.mesh_eval_face_normal(mesh, query.face)
        old_closest = weights[0] * shell_previous[a] + weights[1] * shell_previous[b] + weights[2] * shell_previous[c]
        old_normal = wp.normalize(
            wp.cross(shell_previous[b] - shell_previous[a], shell_previous[c] - shell_previous[a])
        )
        side = wp.where(wp.dot(old - old_closest, old_normal) >= 0.0, 1.0, -1.0)
        if inside != 0:
            side = -1.0
        offset = p - closest
        distance = wp.length(offset)
        orientation = wp.where(wp.dot(offset, normal) >= 0.0, 1.0, -1.0)
        gap = side * orientation * distance - radius
        # Face interiors use their normal; finite edge/corner contacts use the
        # closest-feature normal. No tangential ray-travel clipping is applied.
        gradient = side * normal
        if distance > 1.0e-6:
            gradient = side * orientation * offset / distance
        flags = int(boundary_flags[query.face])
        if not crossed and flags != 0:
            # Mesh-SDF contacts use the same opposite-edge / vertex bits.
            u, v, w = weights[0], weights[1], weights[2]
            feature = int(0)
            if u <= 1.0e-6 and v <= 1.0e-6:
                feature = 32
            elif u <= 1.0e-6 and w <= 1.0e-6:
                feature = 16
            elif v <= 1.0e-6 and w <= 1.0e-6:
                feature = 8
            elif u <= 1.0e-6:
                feature = 1
            elif v <= 1.0e-6:
                feature = 2
            elif w <= 1.0e-6:
                feature = 4
            if (flags & feature) != 0:
                # An open rim is a geometric edge beyond the face prism,
                # not an extension of the wall's signed interior half-space.
                tangent = offset - wp.dot(offset, normal) * normal
                if wp.length_sq(tangent) > 1.0e-12 * wp.length_sq(offset):
                    gap = distance - radius
                    gradient = offset / distance
                    # A deformed rim can clear a particle below the mean plane.
                    if gap >= 0.0 and wp.dot(wp.vec3(plane[0], plane[1], plane[2]), offset) > 0.0:
                        inside = 0
        if gap < 0.0 and (distance < radius or crossed or inside != 0):
            faces[i] = query.face
            weights_out[i] = weights
            gradients[i] = gradient
            gaps[i] = gap
            for k in range(3):
                wp.atomic_add(boundary_load, indices[3 * query.face + k], wp.abs(weights[k]))
    inside_bottle[i] = inside


@wp.kernel
def _coupled_shell_contacts(
    indices: wp.array[int],
    positions: wp.array[wp.vec3],
    inside_bottle: wp.array[int],
    mouth_plane: wp.array[wp.vec4],
    radius: float,
    floor: float,
    shell_inv_mass: wp.array[float],
    mass: float,
    dt: float,
    faces: wp.array[int],
    weights_in: wp.array[wp.vec3],
    gradients: wp.array[wp.vec3],
    gaps: wp.array[float],
    boundary_load: wp.array[float],
    shell_corrections: wp.array[wp.vec3],
    shell_impulses: wp.array[wp.vec3],
):
    i = wp.tid()
    p = positions[i]
    face = faces[i]
    if face >= 0:
        weights = weights_in[i]
        inverse_mass = 1.0 / mass
        for k in range(3):
            vertex = indices[3 * face + k]
            inverse_mass += wp.abs(weights[k]) * shell_inv_mass[vertex] * boundary_load[vertex]
        multiplier = -gaps[i] / inverse_mass
        correction = multiplier * gradients[i]
        p += correction / mass
        for k in range(3):
            vertex = indices[3 * face + k]
            impulse = -(weights[k] / dt) * correction
            wp.atomic_add(shell_impulses, vertex, impulse)
            wp.atomic_add(shell_corrections, vertex, (dt * shell_inv_mass[vertex]) * impulse)
    inside = inside_bottle[i]
    plane = mouth_plane[0]
    if wp.dot(wp.vec3(plane[0], plane[1], plane[2]), p) + plane[3] > radius:
        inside = 0
    # Contained water is supported by PET; table contact belongs to spills.
    if inside == 0:
        p[2] = wp.max(p[2], floor + radius)
    positions[i] = p
    inside_bottle[i] = inside


@wp.kernel
def _update_velocities(
    previous: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    dt: float,
    velocities: wp.array[wp.vec3],
):
    i = wp.tid()
    velocities[i] = (positions[i] - previous[i]) / dt


@wp.kernel
def _xsph(
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
    h: float,
    volume: float,
    dt: float,
    floor: float,
    radius: float,
    output: wp.array[wp.vec3],
):
    i = wp.tid()
    velocity = velocities[i]
    change = wp.vec3(0.0)
    for j in wp.hash_grid_query(grid, positions[i], h):
        change += volume * _poly6(positions[i] - positions[j], h) * (velocities[j] - velocity)
    # XSPH is a numerical velocity filter, not a calibrated water viscosity.
    velocity += wp.min(0.12, 48.0 * dt) * change
    if positions[i][2] < floor + radius + 0.001:
        # An empirical wet-table drag arrests escaped droplets and puddles.
        velocity[0] /= 1.0 + 4.0 * dt
        velocity[1] /= 1.0 + 4.0 * dt
        velocity[2] = wp.max(velocity[2], 0.0)
    output[i] = velocity


def _mesh_boundary_flags(indices, vertex_count):
    """Mark open edges and incident vertices of the indexed triangle mesh."""
    triangles = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    adjacency = MeshAdjacency(triangles)
    open_edges = adjacency.edge_tri_indices[:, 1] < 0
    open_vertices = np.zeros(vertex_count, dtype=bool)
    open_vertices[adjacency.edge_indices[open_edges, 2:4].ravel()] = True
    # Match mesh-SDF flags: edges opposite each corner, then the corners.
    face_edges = open_edges[adjacency.tri_edge_indices][:, [1, 2, 0]]
    return (face_edges @ np.array([1, 2, 4]) + open_vertices[triangles] @ np.array([8, 16, 32])).astype(np.uint8)


class BottleFluid:
    """Keep fluid state separate from the VBD shell model.

    ``step`` fixes the supplied shell endpoint; ``step_two_way`` returns pressure
    and contact reactions through finite-mass shell proxies. Both use the same
    regularized XPBD constraints. Lengths use cm,
    masses kg and time seconds. The bulk modulus is supplied in Pa;
    infinity gives zero compliance.
    """

    def __init__(
        self,
        positions,
        spacing,
        shell_positions,
        indices,
        *,
        floor,
        mouth_height,
        iterations,
        device,
        bulk_modulus=math.inf,
    ):
        if math.isnan(bulk_modulus) or bulk_modulus <= 0.0:
            raise ValueError("bulk_modulus must be positive or infinity [Pa]")
        self.device = device
        self.iterations = iterations
        self.spacing = spacing
        self.h = 2.6 * spacing
        self.volume = spacing**3
        self.mass = 1000.0 / 100.0**3 * self.volume
        # Uniform masses factor out of XPBD. Convert K [Pa] to kg/(cm s^2).
        self.compliance = self.mass / (0.01 * bulk_modulus * self.volume)
        self.radius = 0.4 * spacing
        self.floor = floor
        self.inside_bottle = wp.ones(len(positions), dtype=int, device=device)
        self.positions = wp.array(positions, dtype=wp.vec3, device=device)
        self.predicted = wp.empty_like(self.positions)
        self.velocities = wp.zeros_like(self.positions)
        self.velocity_temp = wp.empty_like(self.positions)
        self.corrections = wp.empty_like(self.positions)
        self.multipliers = wp.zeros(len(positions), dtype=float, device=device)
        self.multiplier_deltas = wp.empty_like(self.multipliers)
        self.densities = wp.empty_like(self.multipliers)
        self.boundary_gradients = wp.empty_like(self.positions)
        self.boundary_faces = wp.empty(len(positions), dtype=int, device=device)
        self.boundary_weights = wp.empty_like(self.positions)
        self.fluid_load = wp.empty_like(self.multipliers)
        self.grid = wp.HashGrid(64, 64, 128, device=device)
        self.grid.reserve(len(positions))
        self._grid_descriptor = None
        if self.grid.device.is_cuda:
            # Storage, particle count and radius stay fixed during replay.
            # Rendering builds other grids and overwrites Warp's shared input.
            self.grid.build(self.positions, self.h)
            self._grid_descriptor = wp.empty(16, dtype=wp.uint64, device=device)
            wp.launch(
                _grid_descriptor,
                1,
                inputs=[self.grid.id, self._grid_descriptor, False],
                device=device,
            )
        self.shell_indices = wp.array(np.asarray(indices).flatten(), dtype=int, device=device)
        self.shell_boundary_flags = wp.array(
            _mesh_boundary_flags(indices, len(shell_positions)), dtype=wp.uint8, device=device
        )
        self.shell_points = wp.clone(shell_positions)
        self.shell_previous = wp.clone(shell_positions)
        self.shell_velocities = wp.zeros_like(shell_positions)
        self.shell_corrections = wp.zeros_like(shell_positions)
        self.shell_impulses = wp.zeros_like(shell_positions)
        self._fixed_shell_inv_mass = wp.zeros(len(shell_positions), dtype=float, device=device)
        self.boundary_load = wp.zeros(len(shell_positions), dtype=float, device=device)
        self.shell_mesh = wp.Mesh(points=self.shell_points, indices=self.shell_indices)
        mouth_indices = np.flatnonzero(np.isclose(self.shell_points.numpy()[:, 2], mouth_height, rtol=0.0, atol=1.0e-4))
        self.mouth_indices = wp.array(mouth_indices, dtype=int, device=device)
        # Without an open rim, retain the supplied horizontal plane.
        self.mouth_plane = wp.array([wp.vec4(0.0, 0.0, 1.0, -mouth_height)], dtype=wp.vec4, device=device)
        # Sphere-equivalent display radii; the renderer defines its field weights.
        self.surface_radii = wp.full(
            len(positions),
            (3.0 * self.volume / (4.0 * math.pi)) ** (1.0 / 3.0) * 0.01,
            dtype=float,
            device=device,
        )

    def _build_grid(self, positions):
        self.grid.build(positions, self.h)
        if self._grid_descriptor is not None and self.grid.device.is_capturing:
            wp.launch(
                _grid_descriptor,
                1,
                inputs=[self.grid.id, self._grid_descriptor, True],
                device=self.device,
            )

    def step(self, shell_positions, dt):
        """Use the common constraints while holding the supplied wall endpoint fixed."""
        wp.copy(self.shell_previous, self.shell_points)
        wp.copy(self.shell_points, shell_positions)
        self._solve_constraints(self._fixed_shell_inv_mass, dt)
        self._finish_two_way(dt)

    def step_two_way(self, shell_begin, shell_velocity, shell_inv_mass, dt):
        """Solve density and finite-mass contact with deformable shell proxies.

        Both participants receive the same constraint increment. Reactions
        include fixed vertices, while their inverse mass prevents motion.
        Lengths are cm and impulses are kg cm/s. The coupled scheduler owns
        retrying this complete interval and returning its reactions to VBD.
        """
        self._solve_two_way(shell_begin, shell_velocity, shell_inv_mass, dt)
        self._finish_two_way(dt)

    def _solve_two_way(self, shell_begin, shell_velocity, shell_inv_mass, dt):
        """Solve one retry without committing public water positions or velocities."""
        wp.copy(self.shell_previous, shell_begin)
        wp.launch(
            _predict_boundary,
            len(shell_begin),
            inputs=[shell_begin, shell_velocity, dt, self.shell_points],
            device=self.device,
        )
        self._solve_constraints(shell_inv_mass, dt)

    def _solve_constraints(self, shell_inv_mass, dt):
        """Project water against the prepared beginning and endpoint wall geometry."""
        self.shell_impulses.zero_()
        self.multipliers.zero_()
        count = len(self.positions)
        wp.launch(_predict, count, inputs=[self.positions, self.velocities, dt, self.predicted], device=self.device)
        for _ in range(self.iterations):
            self.shell_mesh.refit()
            self._build_grid(self.predicted)
            wp.launch(
                _sample_density_boundary,
                count,
                inputs=[
                    self.grid.id,
                    self.predicted,
                    self.shell_mesh.id,
                    self.h,
                    self.volume,
                    self.shell_indices,
                    self.densities,
                    self.boundary_gradients,
                    self.boundary_faces,
                    self.boundary_weights,
                    self.boundary_load,
                    self.corrections,
                    self.fluid_load,
                ],
                device=self.device,
            )
            wp.launch(
                _coupled_density_multipliers,
                count,
                inputs=[
                    self.grid.id,
                    self.predicted,
                    self.shell_indices,
                    shell_inv_mass,
                    self.boundary_load,
                    self.corrections,
                    self.fluid_load,
                    self.mass,
                    self.h,
                    self.volume,
                    self.compliance / (dt * dt),
                    self.multipliers,
                    self.multiplier_deltas,
                    self.densities,
                    self.boundary_gradients,
                    self.boundary_faces,
                    self.boundary_weights,
                ],
                device=self.device,
            )
            wp.launch(
                _coupled_density_corrections,
                count,
                inputs=[
                    self.grid.id,
                    self.predicted,
                    self.multiplier_deltas,
                    self.boundary_gradients,
                    self.boundary_faces,
                    self.boundary_weights,
                    self.shell_indices,
                    shell_inv_mass,
                    self.mass,
                    self.h,
                    self.volume,
                    dt,
                    self.corrections,
                    self.shell_corrections,
                    self.shell_impulses,
                ],
                device=self.device,
            )
            wp.launch(_add_corrections, count, inputs=[self.predicted, self.corrections], device=self.device)
            wp.launch(
                _apply_shell_corrections,
                len(self.shell_points),
                inputs=[self.shell_points, self.shell_corrections, self.boundary_load],
                device=self.device,
            )
            self.shell_mesh.refit()
            wp.launch(
                _update_mouth_plane,
                1,
                inputs=[self.shell_points, self.mouth_indices, self.mouth_plane],
                device=self.device,
            )
            # Reuse the boundary cache only after pressure has consumed it.
            wp.launch(
                _sample_shell_contacts,
                count,
                inputs=[
                    self.shell_mesh.id,
                    self.shell_indices,
                    self.shell_boundary_flags,
                    self.shell_previous,
                    self.positions,
                    self.predicted,
                    self.inside_bottle,
                    self.mouth_plane,
                    self.radius,
                    2.0 * self.h,
                    self.boundary_faces,
                    self.boundary_weights,
                    self.boundary_gradients,
                    self.multiplier_deltas,
                    self.boundary_load,
                ],
                device=self.device,
            )
            wp.launch(
                _coupled_shell_contacts,
                count,
                inputs=[
                    self.shell_indices,
                    self.predicted,
                    self.inside_bottle,
                    self.mouth_plane,
                    self.radius,
                    self.floor,
                    shell_inv_mass,
                    self.mass,
                    dt,
                    self.boundary_faces,
                    self.boundary_weights,
                    self.boundary_gradients,
                    self.multiplier_deltas,
                    self.boundary_load,
                    self.shell_corrections,
                    self.shell_impulses,
                ],
                device=self.device,
            )
            wp.launch(
                _apply_shell_corrections,
                len(self.shell_points),
                inputs=[self.shell_points, self.shell_corrections, self.boundary_load],
                device=self.device,
            )
        wp.launch(
            _update_velocities,
            len(self.shell_points),
            inputs=[self.shell_previous, self.shell_points, dt, self.shell_velocities],
            device=self.device,
        )

    def _finish_two_way(self, dt):
        """Commit the last trial once the physical coupling interval is complete."""
        count = len(self.positions)
        wp.launch(
            _update_velocities,
            count,
            inputs=[self.positions, self.predicted, dt, self.velocity_temp],
            device=self.device,
        )
        self._build_grid(self.predicted)
        wp.launch(
            _xsph,
            count,
            inputs=[
                self.grid.id,
                self.predicted,
                self.velocity_temp,
                self.h,
                self.volume,
                dt,
                self.floor,
                self.radius,
                self.velocities,
            ],
            device=self.device,
        )
        # Retry and CUDA-graph ownership requires stable public fluid buffers.
        wp.copy(self.positions, self.predicted)


def compute_normals(vertices: wp.array[wp.vec3], indices: wp.array[int], normals: wp.array[wp.vec3]):
    """Reuse GPU output buffers for area-weighted bottle and liquid normals."""
    normals.zero_()
    wp.launch(_accumulate_normals, len(indices) // 3, inputs=[vertices, indices, normals], device=vertices.device)
    wp.launch(_normalize_normals, len(normals), inputs=[normals], device=vertices.device)


@wp.kernel
def _particle_sides(mesh: wp.uint64, positions: wp.array[wp.vec3], sides: wp.array[float]):
    i = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh, positions[i], 0.05)
    sides[i] = wp.where(query.result, query.sign, 1.0)


@wp.kernel
def _confine_field(
    volume: wp.uint64,
    coordinates: wp.array[wp.vec3i],
    field: wp.array[float],
    mesh: wp.uint64,
    shell_mesh: wp.uint64,
    shell_triangle_count: int,
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    sides: wp.array[float],
    voxel_size: float,
    kernel_radius: float,
    search_radius: float,
    margin: float,
    floor: float,
):
    i = wp.tid()
    ijk = coordinates[i]
    index = wp.volume_lookup_index(volume, ijk[0], ijk[1], ijk[2])
    if index < 0:
        return
    point = voxel_size * wp.vec3(float(ijk[0]), float(ijk[1]), float(ijk[2]))
    value = wp.max(field[index], (floor - point[2]) / kernel_radius)
    field[index] = value
    query = wp.mesh_query_point_no_sign(shell_mesh, point, search_radius)
    if not query.result:
        return
    signed_query = wp.mesh_query_point_sign_winding_number(mesh, point, search_radius)
    if signed_query.face >= shell_triangle_count:
        # The actual opening moves and tilts with the shell. Its temporary
        # classification cap must never act as a water boundary.
        return
    closest = wp.mesh_eval_position(shell_mesh, query.face, query.u, query.v)
    distance = wp.length(point - closest)
    # Far inside the bottle, or far outside the liquid, the zero contour cannot
    # intersect the wall. Avoid unnecessary neighbor queries in those regions.
    if distance > margin + 2.0 * voxel_size and (signed_query.sign < 0.0 or value > 0.0):
        return
    nearest = int(-1)
    nearest_distance = search_radius * search_radius
    for particle in wp.hash_grid_query(grid, point, search_radius):
        delta = point - positions[particle]
        squared_distance = wp.dot(delta, delta)
        if squared_distance < nearest_distance:
            nearest = particle
            nearest_distance = squared_distance
    if nearest >= 0:
        # Negative field values denote liquid. Intersect with the interior for
        # contained particles and with the exterior for actual spilled water.
        boundary = (margin - sides[nearest] * signed_query.sign * distance) / kernel_radius
        field[index] = wp.max(value, boundary)


class BottleSurface:
    """Clip an anisotropic density field before marching cubes, in SI units.

    A temporary neck cap supplies a robust winding-number sign. It contributes
    no collision or rendered geometry, and its faces never clip the liquid.
    The nearest fluid particle determines which side of the PET wall to keep.
    """

    def __init__(
        self,
        shell_positions,
        shell_triangles,
        *,
        segments,
        spacing,
        voxel_size,
        margin,
        floor,
        max_grid_cells,
        device,
    ):
        self.device = device
        self.voxel_size = voxel_size
        self.kernel_radius = 3.0 * spacing
        self.search_radius = 4.0 * spacing + 2.0 * voxel_size
        # Resolve the inset even when the reconstruction voxels are coarser
        # than the physical wall thickness.
        self.margin = max(margin, 0.5 * voxel_size)
        self.floor = floor
        self.shell_triangle_count = len(shell_triangles)
        top = len(shell_positions) - segments
        cap = np.array([[top, top + j, top + j + 1] for j in range(1, segments - 1)], dtype=np.int32)
        indices = np.concatenate((shell_triangles, cap)).flatten()
        self.mesh = wp.Mesh(
            points=shell_positions,
            indices=wp.array(indices, dtype=int, device=device),
            support_winding_number=True,
        )
        self.shell_mesh = wp.Mesh(
            points=shell_positions,
            indices=wp.array(np.asarray(shell_triangles).flatten(), dtype=int, device=device),
        )
        self.grid = wp.HashGrid(64, 64, 128, device=device)
        self.sides = None
        self.coordinates = None
        self.surface = ParticleSurface(
            voxel_size=voxel_size,
            kernel_radius=self.kernel_radius,
            threshold=0.25,
            smooth_lambda=0.0,
            anisotropic=True,
            anisotropy_min_neighbors=8,
            anisotropy_ratio=4.0,
            anisotropy_binning=True,
            anisotropy_strength=0.6,
            kernel_scale=0.65,
            field_mode="sdf",
            field_smooth_iterations=1,
            # Smoothing after clipping would move vertices back through the wall.
            mesh_smooth_iterations=0,
            max_grid_cells=max_grid_cells,
            device=device,
        )

    def extract(self, positions, radii):
        self.mesh.refit()
        self.shell_mesh.refit()
        if self.sides is None or len(self.sides) != len(positions):
            self.sides = wp.empty(len(positions), dtype=float, device=self.device)
            self.grid.reserve(len(positions))
        wp.launch(_particle_sides, len(positions), inputs=[self.mesh.id, positions, self.sides], device=self.device)
        self.grid.build(positions, self.kernel_radius)
        field = self.surface.update_field(positions, radii)
        if field is not None:
            count = field.volume.get_voxel_count()
            if self.coordinates is None or len(self.coordinates) < count:
                self.coordinates = wp.empty(2 * count, dtype=wp.vec3i, device=self.device)
            field.volume.get_voxels(out=self.coordinates)
            wp.launch(
                _confine_field,
                count,
                inputs=[
                    field.volume.id,
                    self.coordinates,
                    field.voxel_data,
                    self.mesh.id,
                    self.shell_mesh.id,
                    self.shell_triangle_count,
                    self.grid.id,
                    positions,
                    self.sides,
                    self.voxel_size,
                    self.kernel_radius,
                    self.search_radius,
                    self.margin,
                    self.floor,
                ],
                device=self.device,
            )
        mesh = self.surface.resurface()
        vertices, indices, normals = mesh.to_arrays()
        if vertices is not None:
            # A sub-voxel crease can cross a marching-cubes triangle even when
            # all field nodes are on the correct side. Guard the final vertices.
            wp.launch(
                _confine_vertices,
                len(vertices),
                inputs=[
                    self.mesh.id,
                    self.shell_mesh.id,
                    self.shell_triangle_count,
                    self.grid.id,
                    positions,
                    self.sides,
                    vertices,
                    self.search_radius,
                    self.margin,
                    self.floor,
                ],
                device=self.device,
            )
            compute_normals(vertices, indices, normals)
        return vertices, indices, normals


@wp.kernel
def _confine_vertices(
    mesh: wp.uint64,
    shell_mesh: wp.uint64,
    shell_triangle_count: int,
    grid: wp.uint64,
    positions: wp.array[wp.vec3],
    sides: wp.array[float],
    vertices: wp.array[wp.vec3],
    search_radius: float,
    margin: float,
    floor: float,
):
    i = wp.tid()
    point = vertices[i]
    point[2] = wp.max(point[2], floor)
    nearest = int(-1)
    nearest_distance = search_radius * search_radius
    for particle in wp.hash_grid_query(grid, point, search_radius):
        squared_distance = wp.dot(point - positions[particle], point - positions[particle])
        if squared_distance < nearest_distance:
            nearest = particle
            nearest_distance = squared_distance
    if nearest < 0:
        vertices[i] = point
        return
    side = sides[nearest]
    # Keep the emitting component fixed while correcting the vertex. Choosing
    # its side again after displacement can switch to a different fluid source.
    for _ in range(4):
        query = wp.mesh_query_point_no_sign(shell_mesh, point, search_radius)
        if not query.result:
            break
        signed_query = wp.mesh_query_point_sign_winding_number(mesh, point, search_radius)
        if signed_query.face >= shell_triangle_count:
            break
        closest = wp.mesh_eval_position(shell_mesh, query.face, query.u, query.v)
        offset = point - closest
        distance = wp.length(offset)
        if side * signed_query.sign * distance >= margin:
            break
        normal = wp.mesh_eval_face_normal(shell_mesh, query.face)
        if distance > 1.0e-8:
            normal = signed_query.sign * offset / distance
        point = closest + side * (margin + 1.0e-6) * normal
        point[2] = wp.max(point[2], floor)
    vertices[i] = point


@wp.kernel
def _accumulate_normals(vertices: wp.array[wp.vec3], indices: wp.array[int], normals: wp.array[wp.vec3]):
    i = wp.tid()
    a = indices[3 * i]
    b = indices[3 * i + 1]
    c = indices[3 * i + 2]
    normal = wp.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
    wp.atomic_add(normals, a, normal)
    wp.atomic_add(normals, b, normal)
    wp.atomic_add(normals, c, normal)


@wp.kernel
def _normalize_normals(normals: wp.array[wp.vec3]):
    i = wp.tid()
    normals[i] = wp.normalize(normals[i])


def bind_water_material(viewer, water_color):
    """Bind dielectric water before the RTX stage is first loaded."""
    if not isinstance(viewer, ViewerRTX):
        return False

    from pxr import Sdf, UsdShade  # noqa: PLC0415

    water = viewer.stage.GetPrimAtPath("/root/water/surface")
    if not water:
        return False

    # MDL transmission traces light through the closed liquid volume.
    # Preview-surface opacity only removes coverage; it does not model refraction.
    material = UsdShade.Material.Define(viewer.stage, "/root/Materials/BottleWater")
    shader = UsdShade.Shader.Define(viewer.stage, "/root/Materials/BottleWater/Glass")
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(water_color)
    shader.CreateInput("reflection_color", Sdf.ValueTypeNames.Color3f).Set(water_color)
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
    shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.02)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    material.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    material.CreateDisplacementOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(water).Bind(material)
    # The path tracer does not resolve focused caustics for these droplets.
    # Let direct illumination through instead of casting opaque glass shadows.
    water.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return True
