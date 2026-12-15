# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stream an equal-mass particle bed for the excavation example.

The count-per-column approach is inspired by dtt-github/construction-site-simulation,
phase2/soil_zone.py. Each column holds four particles per layer. Its count
determines both the collision height and how much material can be emitted.
"""

import warp as wp

import newton


@wp.struct
class _Bed:
    nx: int
    ny: int
    pitch: float
    jitter: float
    floor: float
    half: float
    retained: int
    speed: float
    ticks: int
    count: wp.array[int]
    live: wp.array[int]
    moving: wp.array[int]
    highest: wp.array[float]
    lowest: wp.array[float]
    quiet: wp.array[int]
    absorb: wp.array[int]
    first: wp.array[int]
    request: wp.array[int]
    free: wp.array[int]
    totals: wp.array[int]
    fault: wp.array[int]


@wp.func
def _column(b: _Bed, p: wp.vec3):
    x = int(wp.floor(p[0] / b.pitch)) + b.nx // 2
    y = int(wp.floor(p[1] / b.pitch)) + b.ny // 2
    if x < 0 or y < 0 or x >= b.nx or y >= b.ny:
        return -1
    return y * b.nx + x


@wp.kernel
def _measure(b: _Bed, flags: wp.array[int], q: wp.array[wp.vec3], v: wp.array[wp.vec3], f: wp.array[wp.vec3]):
    i = wp.tid()
    if (flags[i] & newton.ParticleFlags.ACTIVE) == 0:
        return
    c = _column(b, q[i])
    if c < 0:
        return
    wp.atomic_add(b.live, c, 1)
    wp.atomic_min(b.lowest, c, q[i][2])
    wp.atomic_max(b.highest, c, q[i][2])
    if wp.length_sq(v[i]) > b.speed * b.speed or (f and wp.length_sq(f[i]) > 0.0):
        wp.atomic_max(b.moving, c, 1)


@wp.kernel
def _relax(b: _Bed, axis: int, parity: int):
    # Four disjoint sweeps. Every debit has an equal credit. Skip live contacts.
    i = wp.tid()
    x, y = i % b.nx, i // b.nx
    j = i + wp.where(axis == 0, 1, b.nx)
    if axis == 0:
        if x == b.nx - 1 or x % 2 != parity:
            return
    elif y == b.ny - 1 or y % 2 != parity:
        return
    if b.live[i] + b.live[j] != 0:
        return
    excess = wp.abs(b.count[i] - b.count[j]) - 6  # Six grains per column give a 3:4 slope (about 37 degrees).
    if excess > 0:
        amount = (excess + 1) // 2
        if b.count[j] > b.count[i]:
            amount = -amount
        b.count[i] -= amount
        b.count[j] += amount


@wp.kernel
def _plan(b: _Bed, poses: wp.array[wp.transform], anchor: int):
    c = wp.tid()
    p = wp.transform_get_translation(poses[anchor])
    x = (float(c % b.nx - b.nx // 2) + 0.5) * b.pitch
    y = (float(c // b.nx - b.ny // 2) + 0.5) * b.pitch
    dist = wp.max(wp.abs(x - p[0]), wp.abs(y - p[1]))
    # Let the bed go quiet during the high return. Allow two cells of approach above the window.
    dist = wp.max(dist, p[2] - 2.0 * b.pitch)

    # Keep the lower layers intact as the bucket moves up and down.
    layer = 0.125 * b.pitch
    need = wp.where(dist <= b.half, wp.max(0, b.count[c] - b.retained), 0)
    b.request[c] = need
    if need > 0:
        b.first[c] = wp.atomic_add(b.totals, 0, need)

    # Slow grains can be airborne. Also require support and a plausible stack height.
    top = b.floor + layer * float(b.count[c])
    contact = 0.75 * b.pitch  # Allow three radii for contact with the MPM grid.
    supported = b.lowest[c] <= top + contact and b.highest[c] <= top + wp.max(
        contact, layer * float(b.live[c]) + 0.5 * b.pitch
    )
    eligible = dist > b.half + b.pitch and b.live[c] > 0 and b.moving[c] == 0 and supported
    b.quiet[c] = wp.where(eligible, b.quiet[c] + 1, 0)
    b.absorb[c] = int(b.quiet[c] == b.ticks)
    if b.absorb[c] != 0:
        b.count[c] += b.live[c]
        b.quiet[c] = 0


@wp.kernel
def _reclaim(b: _Bed, flags: wp.array[int], q: wp.array[wp.vec3]):
    i = wp.tid()
    if flags[i] & newton.ParticleFlags.ACTIVE:
        c = _column(b, q[i])
        if c < 0 or b.absorb[c] == 0:
            return
        flags[i] = 0
    b.free[wp.atomic_add(b.totals, 1, 1)] = i


@wp.kernel
def _emit(
    b: _Bed,
    flags: wp.array[int],
    q: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    grad: wp.array[wp.mat33],
    elastic: wp.array[wp.mat33],
    plastic: wp.array[float],
    stress: wp.array[wp.mat33],
    transform: wp.array[wp.mat33],
    initial: wp.array[float],
):
    c = wp.tid()
    # Check the entire request before withdrawing material from any column.
    if b.totals[0] > b.totals[1]:
        if c == 0:
            b.fault[0] = wp.max(b.fault[0], b.totals[0] - b.totals[1])
        return
    n = b.request[c]
    if n == 0:
        return
    b.count[c] -= n
    for k in range(n):
        j = b.count[c] + k
        i = b.free[b.first[c] + k]
        x = 2 * (c % b.nx - b.nx // 2) + j % 2
        y = 2 * (c // b.nx - b.ny // 2) + (j // 2) % 2
        q[i] = wp.vec3(0.0, 0.0, b.floor) + 0.5 * b.pitch * wp.vec3(float(x) + 0.5, float(y) + 0.5, float(j // 4) + 0.5)
        if b.jitter > 0.0:
            # The seed follows the material site, independent of the recycled slot.
            rng = wp.rand_init(42, c + b.nx * b.ny * j)
            dx = wp.randf(rng, -1.0, 1.0)
            dy = wp.randf(rng, -1.0, 1.0)
            dz = wp.randf(rng, -1.0, 1.0)
            q[i] += 0.5 * b.pitch * b.jitter * wp.vec3(dx, dy, dz)
        v[i] = wp.vec3(0.0)
        if f:
            f[i] = wp.vec3(0.0)
        grad[i] = wp.mat33(0.0)
        elastic[i] = wp.identity(n=3, dtype=float)
        plastic[i] = initial[i]
        stress[i] = wp.mat33(0.0)
        transform[i] = wp.identity(n=3, dtype=float)
        flags[i] = int(newton.ParticleFlags.ACTIVE)


@wp.kernel
def _update_collider(b: _Bed, points: wp.array[wp.vec3]):
    c = wp.tid()
    z = b.floor + 0.125 * b.pitch * float(b.count[c])
    x = float(c % b.nx - b.nx // 2) * b.pitch
    y = float(c // b.nx - b.ny // 2) * b.pitch
    points[4 * c] = wp.vec3(x, y, z)
    points[4 * c + 1] = wp.vec3(x + b.pitch, y, z)
    points[4 * c + 2] = wp.vec3(x + b.pitch, y + b.pitch, z)
    points[4 * c + 3] = wp.vec3(x, y + b.pitch, z)


def _faces(nx, ny):
    indices = []
    for c in range(nx * ny):
        a = 4 * c
        indices.extend((a, a + 1, a + 2, a, a + 2, a + 3))
        # Connect adjacent tops once. The wall faces away from the taller column.
        if c % nx < nx - 1:
            indices.extend((a + 1, a + 4, a + 7, a + 1, a + 7, a + 2))
        if c // nx < ny - 1:
            d = a + 4 * nx
            indices.extend((a + 2, d + 1, d, a + 2, d, a + 3))
    return indices


class HeightfieldStreaming:
    """Move a square of live particles through a single Z-up bed with a fixed particle pool.

    Settling retains mass and terrain height. Re-emission starts with fresh material history.
    """

    def __init__(self, model, *, anchor, shape, layers, pitch, half=0.32, cut=0.16, ticks=6, speed=0.06, jitter=0.2):
        nx, ny = shape
        if nx % 2 or ny % 2 or min(nx, ny, layers, ticks, pitch, half, cut) <= 0 or speed < 0:
            raise ValueError("Expected positive dimensions and an even number of columns on each axis.")
        if not 0.0 <= jitter <= 0.5:
            raise ValueError("jitter must be between zero and half the particle spacing.")
        self.model, self.anchor, self.n = model, anchor, nx * ny
        self.bed = b = _Bed()
        b.nx, b.ny, b.pitch, b.floor = nx, ny, pitch, -layers * pitch * 0.5
        b.jitter = jitter
        b.half, b.ticks, b.speed = half, ticks, speed
        b.retained = max(0, layers - round(2 * cut / pitch)) * 4
        with wp.ScopedDevice(model.device):
            b.count = wp.full(self.n, 4 * layers, dtype=int)
            b.quiet = wp.zeros(self.n, dtype=int)
            b.live = wp.empty(self.n, dtype=int)
            b.moving = wp.empty(self.n, dtype=int)
            b.absorb = wp.empty(self.n, dtype=int)
            b.first = wp.empty(self.n, dtype=int)
            b.request = wp.empty(self.n, dtype=int)
            b.lowest = wp.empty(self.n, dtype=float)
            b.highest = wp.empty(self.n, dtype=float)
            b.free = wp.empty(model.particle_count, dtype=int)
            b.totals = wp.empty(2, dtype=int)
            b.fault = wp.zeros(1, dtype=int)
            points = wp.empty(self.n * 4, dtype=wp.vec3)
            wp.launch(_update_collider, self.n, inputs=[b, points])
            self.surface = wp.Mesh(points=points, indices=wp.array(_faces(nx, ny), dtype=int))
            model.particle_flags.zero_()

    def pre_step(self, state):
        """Page particles and refit the collider before refreshing particle properties."""
        b, m = self.bed, self.model
        with wp.ScopedDevice(m.device):
            b.live.zero_()
            b.moving.zero_()
            b.lowest.fill_(1.0e10)
            b.highest.fill_(-1.0e10)
            b.totals.zero_()
            particles = [b, m.particle_flags, state.particle_q, state.particle_qd, state.particle_f]
            wp.launch(_measure, m.particle_count, inputs=particles)
            for axis in (0, 1):
                for parity in (0, 1):
                    wp.launch(_relax, self.n, inputs=[b, axis, parity])
            wp.launch(_plan, self.n, inputs=[b, state.body_q, self.anchor])
            wp.launch(_reclaim, m.particle_count, inputs=[b, m.particle_flags, state.particle_q])
            h = state.mpm
            history = [
                h.particle_qd_grad,
                h.particle_elastic_strain,
                h.particle_Jp,
                h.particle_stress,
                h.particle_transform,
                m.mpm.particle_Jp,
            ]
            wp.launch(_emit, self.n, inputs=particles + history)
            wp.launch(_update_collider, self.n, inputs=[b, self.surface.points])
            self.surface.refit()

    def check_status(self):
        """Read back one device scalar and raise on any capacity overrun since construction."""
        deficit = int(self.bed.fault.numpy()[0])
        if deficit:
            raise RuntimeError(f"Soil streaming required {deficit} more particle slots. Discard rollout.")
