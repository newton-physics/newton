# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw a continuous surface over the soil stored in heightfield columns."""

import numpy as np
import warp as wp


@wp.kernel
def _update_surface(
    counts: wp.array[int],
    nx: int,
    ny: int,
    pitch: float,
    floor: float,
    vertices: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    x, y = i % (nx + 1), i // (nx + 1)
    left, right = wp.max(x - 1, 0), wp.min(x, nx - 1)
    lower, upper = wp.max(y - 1, 0) * nx, wp.min(y, ny - 1) * nx

    # Interpolate adjacent column centers at each shared corner. Always start
    # from the inventory so repeated rendering cannot erode a pile.
    h = pitch / 8.0
    a = h * float(counts[lower + left])
    b = h * float(counts[lower + right])
    c = h * float(counts[upper + left])
    d = h * float(counts[upper + right])
    z = floor + 0.25 * (a + b + c + d)
    vertices[i] = wp.vec3(float(x - nx // 2) * pitch, float(y - ny // 2) * pitch, z)
    normals[i] = wp.normalize(wp.vec3((a - b) + (c - d), (a - c) + (b - d), 2.0 * pitch))


class SoilSurface:
    """Display the dormant soil independently of its stepped collision mesh."""

    def __init__(self, shape: tuple[int, int], pitch: float, floor: float, device):
        nx, ny = shape
        self.shape = shape
        self.pitch = pitch
        self.floor = floor
        self.vertices = wp.empty((nx + 1) * (ny + 1), dtype=wp.vec3, device=device)
        self.normals = wp.empty_like(self.vertices)

        corners = np.arange(len(self.vertices), dtype=np.int32).reshape(ny + 1, nx + 1)
        offsets = np.array([0, 1, nx + 1, 1, nx + 2, nx + 1], dtype=np.int32)
        indices = corners[:-1, :-1, None] + offsets
        self.indices = wp.array(indices.ravel(), dtype=int, device=device)

    def update(self, counts: wp.array[int]):
        wp.launch(
            _update_surface,
            dim=len(self.vertices),
            inputs=[counts, *self.shape, self.pitch, self.floor],
            outputs=[self.vertices, self.normals],
            device=self.vertices.device,
        )
