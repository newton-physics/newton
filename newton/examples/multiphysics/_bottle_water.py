# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Equal-mass XPBD water for the Franka bottle, with explicit wall reactions.

Use the density constraint from Macklin and Müller, Position Based Fluids
(2013), with a nonnegative XPBD multiplier per particle. Distances in the
kernel and gradient are normalized by the support radius. The fluid solver
is local to this example because SolverXPBD has no density constraint.
"""

import numpy as np
import warp as wp

# Poly6 normalization times particle volume, with h = 2 * spacing.
_WEIGHT = wp.constant(315.0 / (64.0 * wp.pi * 8.0))


@wp.func
def _spiky(d: wp.vec3):
    r = wp.length(d)
    if r > 0.0 and r < 1.0:
        return (45.0 / (wp.pi * 8.0)) * (1.0 - r) * (1.0 - r) * d / r
    return wp.vec3(0.0)


@wp.kernel
def _predict(
    grid: wp.uint64,
    h: float,
    dt: float,
    prev: wp.array[wp.vec3],
    x: wp.array[wp.vec3],
    predicted: wp.array[wp.vec3],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    dx = x[i] - prev[i]
    # XSPH velocity smoothing suppresses grid-scale noise.
    drag = wp.vec3(0.0)
    for j in wp.hash_grid_query(grid, x[i], h):
        w = wp.max(0.0, 1.0 - wp.length_sq((x[i] - x[j]) / h))
        drag += _WEIGHT * w * w * w * (x[j] - prev[j] - dx)
    if x[i][2] <= 0.4 * h:
        dx = wp.vec3(0.94 * dx[0], 0.94 * dx[1], dx[2])
    predicted[i] = x[i] + dx + 0.18 * drag - wp.vec3(0.0, 0.0, 9.81 * dt * dt)


@wp.kernel
def _pressure(
    grid: wp.uint64,
    h: float,
    alpha: float,
    x: wp.array[wp.vec3],
    pressure: wp.array[float],
    delta: wp.array[float],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    density = float(0.0)
    grad = wp.vec3(0.0)
    norm = float(0.0)
    for j in wp.hash_grid_query(grid, x[i], h):
        d = (x[i] - x[j]) / h
        w = wp.max(0.0, 1.0 - wp.length_sq(d))
        density += _WEIGHT * w * w * w
        g = _spiky(d)
        grad += g
        norm += wp.length_sq(g)
    # Project accumulated pressure so free surfaces can unload without attraction.
    residual = density - 1.0 - alpha * pressure[i]
    change = 0.35 * residual / (norm + wp.length_sq(grad) + alpha + 0.01)
    delta[i] = wp.max(-pressure[i], change)
    pressure[i] += delta[i]


@wp.kernel
def _project(
    grid: wp.uint64,
    h: float,
    x: wp.array[wp.vec3],
    delta: wp.array[float],
    mesh: wp.uint64,
    force_scale: float,
    forces: wp.array[wp.vec3],
    out: wp.array[wp.vec3],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    correction = wp.vec3(0.0)
    for j in wp.hash_grid_query(grid, x[i], h):
        d = (x[i] - x[j]) / h
        w = wp.max(0.0, 1.0 - wp.length_sq(d))
        # Artificial pressure from PBF, section 4, prevents particle pairing.
        if w > 0.0:
            repulsion = 0.0005 * wp.pow(w / 0.91, 12.0)
            correction += (delta[i] + delta[j] + repulsion) * _spiky(d)
    p = x[i] + h * correction
    # Two-sided contact against the open triangle mesh. Use small substeps
    # so the relative motion stays below the clearance on either side.
    radius = 0.4 * h
    hit = wp.mesh_query_point_no_sign(mesh, p, radius)
    if hit.result:
        face = hit.face
        offset = p - wp.mesh_eval_position(mesh, face, hit.u, hit.v)
        push = radius * wp.normalize(offset) - offset
        p += push
        # The equal and opposite impulse acts at the same barycentric point.
        weights = wp.vec3(hit.u, hit.v, 1.0 - hit.u - hit.v)
        for k in range(3):
            wp.atomic_add(forces, wp.mesh_get_index(mesh, 3 * face + k), -force_scale * weights[k] * push)
    p[2] = wp.max(p[2], radius)
    out[i] = p


class Water:
    """Advance one fluid step against the current shell before each VBD step."""

    def __init__(self, heights, radii):
        spacing = 0.00245
        self.h = 2.0 * spacing
        self.mass = 1000.0 * spacing**3
        xy = np.arange(-12, 13) * spacing
        z = np.arange(1, 79) * spacing
        points = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
        radius = np.interp(points[:, 2], heights, radii)
        points = points[np.linalg.norm(points[:, :2], axis=1) < radius - 0.0022]
        points = points[np.argsort(points[:, 2], kind="stable")[:32_000]]
        self.x = wp.array(points, dtype=wp.vec3)
        self.prev = wp.clone(self.x)
        self.predicted = wp.empty_like(self.x)
        self.scratch = wp.empty_like(self.x)
        self.pressure = wp.zeros(len(points), dtype=float)
        self.delta = wp.empty_like(self.pressure)
        self.grid = wp.HashGrid(32, 32, 64)
        self.grid.reserve(len(points))

    def step(self, mesh, forces, dt):
        mesh.refit()
        self.pressure.zero_()
        self.grid.build(self.x, self.h)
        wp.launch(_predict, len(self.x), inputs=[self.grid.id, self.h, dt, self.prev, self.x, self.predicted])
        # XPBD compliance for a volume element with bulk modulus 2.2 GPa.
        alpha = 1000.0 * self.h**2 / (2.2e9 * dt**2)
        for _ in range(8):
            self.grid.build(self.predicted, self.h)
            wp.launch(
                _pressure, len(self.x), inputs=[self.grid.id, self.h, alpha, self.predicted, self.pressure, self.delta]
            )
            wp.launch(
                _project,
                len(self.x),
                inputs=[
                    self.grid.id,
                    self.h,
                    self.predicted,
                    self.delta,
                    mesh.id,
                    self.mass / dt**2,
                    forces,
                    self.scratch,
                ],
            )
            self.predicted, self.scratch = self.scratch, self.predicted
        wp.copy(self.prev, self.x)
        wp.copy(self.x, self.predicted)
