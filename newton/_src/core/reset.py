# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared reset helpers."""

from __future__ import annotations

import numpy as np
import warp as wp


def mesh_reset_worlds(indices: wp.array2d[int], particle_world: wp.array[int]) -> tuple[wp.array[int], np.ndarray]:
    """Return reset worlds and indices of triangles or interior hinges spanning local worlds."""
    corners = indices.numpy()
    # Global anchors (-1) defer to the local world. Missing opposite vertices
    # of boundary edges are not particle indices.
    worlds = particle_world.numpy()[np.maximum(corners, 0)]
    worlds[corners < 0] = -1
    row_world = worlds.max(axis=1)
    mixed = ((worlds >= 0) & (worlds != row_world[:, None])).any(axis=1)
    # Preserve the original representative for rows without a unique local
    # world. Solvers decide which of these rows require plastic history.
    if corners.shape[1] == 4:
        boundary = (corners[:, :2] < 0).any(axis=1)
        row_world[boundary | mixed] = worlds[boundary | mixed, 2]
        mixed &= ~boundary
    else:
        row_world[mixed] = worlds[mixed, 0]
    return wp.array(row_world, dtype=wp.int32, device=indices.device), np.flatnonzero(mixed)


@wp.func
def reset_world_selected(world: int, world_mask: wp.array[wp.bool], world_count: int) -> bool:
    """Return whether an entity world is selected by a canonical reset mask."""
    if world >= 0 and world < world_count:
        return world_mask[world]
    return world == -1 and world_mask[world_count]


def normalize_reset_world_mask(
    world_mask: wp.array[wp.bool] | None,
    *,
    world_count: int,
    device: wp.Device,
) -> wp.array[wp.bool] | None:
    """Validate a reset mask with shape ``(world_count + 1,)``.

    The final entry selects global entities in world ``-1``. Returns the mask
    unchanged, or ``None`` if no mask was given.
    """
    if world_mask is None:
        return None
    if not isinstance(world_mask, wp.array):
        raise TypeError("'world_mask' must be a Warp array or None.")
    if world_mask.dtype != wp.bool:
        raise TypeError("'world_mask' must have dtype bool.")
    if world_mask.ndim != 1:
        raise ValueError("'world_mask' must be one-dimensional.")
    if world_mask.device != device:
        raise ValueError(f"'world_mask' device {world_mask.device} does not match expected device {device}.")
    mask_size = world_mask.shape[0]
    if mask_size != world_count + 1:
        raise ValueError(f"'world_mask' length {mask_size} must equal model.world_count + 1 ({world_count + 1}).")
    return world_mask
