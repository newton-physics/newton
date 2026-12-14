# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device-side minimum-index components with caller-owned scratch.

Reset the parent array, merge all coupling edges, then compress. Each
articulation should supply one dynamic node even when its endpoints use
different twist buffers. Exclude static nodes before merging.
"""

import warp as wp

from ..geometry.utils import WARP_DETERMINISM_OFF

wp.set_module_options(WARP_DETERMINISM_OFF)


@wp.func
def island_root(parent: wp.array[int], node: int):
    while parent[node] != node:
        node = parent[node]
    return node


@wp.func
def union_islands(parent: wp.array[int], a: int, b: int):
    while True:
        a = island_root(parent, a)
        b = island_root(parent, b)
        if a == b:
            break
        high, low = wp.max(a, b), wp.min(a, b)
        if wp.atomic_cas(parent, high, high, low) == high:
            break


@wp.kernel(enable_backward=False)
def reset_islands(parent: wp.array[int]):
    i = wp.tid()
    parent[i] = i


@wp.kernel(enable_backward=False)
def compress_islands(parent: wp.array[int]):
    i = wp.tid()
    parent[i] = island_root(parent, i)
