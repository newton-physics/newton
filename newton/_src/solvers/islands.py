# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Minimum-index components for fixed topology and device-side updates.

Reset the parent array, merge all coupling edges, then compress. Each
articulation should supply one dynamic node even when its endpoints use
different twist buffers. Exclude static nodes before merging.
"""

from collections.abc import Iterable

import warp as wp

from ..geometry.utils import WARP_DETERMINISM_OFF

wp.set_module_options(WARP_DETERMINISM_OFF)


def constraint_islands(edges: Iterable[Iterable[int]]) -> dict[int, int]:
    """Map participating dynamic nodes to their component's smallest node."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for edge in edges:
        root = None
        for node in edge:
            if node < 0:
                continue
            other = find(node)
            if root is None:
                root = other
            else:
                parent[max(root, other)] = min(root, other)
                root = min(root, other)
    return {node: find(node) for node in parent}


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


@wp.kernel
def _connect_jobs(
    start: int,
    ids: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    last: wp.array[int],
    parent: wp.array[int],
):
    i = start + wp.tid()
    item = ids[i]
    for side in range(2):
        node = wp.where(side == 0, left[item], right[item])
        if node >= 0:
            previous = wp.atomic_exch(last, node, i)
            if previous >= start:
                union_islands(parent, previous, i)


@wp.kernel
def _job_keys(parent: wp.array[int], keys: wp.array[wp.int64], order: wp.array[int]):
    i = wp.tid()
    keys[i] = (wp.int64(island_root(parent, i)) << wp.int64(32)) | wp.int64(i)
    order[i] = i


@wp.func
def island_run_end(keys: wp.array[wp.int64], i: int, stop: int):
    """Return an exclusive end for the leader and empty ranges for its followers."""
    if not keys:
        return i + 1
    root = keys[i] >> wp.int64(32)
    if i > 0 and keys[i - 1] >> wp.int64(32) == root:
        return i
    end = i + 1
    while end < stop and keys[end] >> wp.int64(32) == root:
        end += 1
    return end


class IslandRuns:
    """Group dependent pair jobs within each consecutive batch after endpoint edits.

    Each component's smallest job ID lies in its own batch. Sorting by that
    root and then job index keeps batch boundaries and execution order stable,
    independent of which thread claimed an endpoint first.
    """

    def __init__(self, jobs, nodes, device):
        self.last = wp.empty(nodes, dtype=int, device=device)
        self.parent = wp.empty(jobs, dtype=int, device=device)
        self.keys = wp.empty(2 * jobs, dtype=wp.int64, device=device)
        self.order = wp.empty(2 * jobs, dtype=int, device=device)

    def build(self, ids, left, right, batches):
        """Build runs for disjoint ascending (start, count) ranges. Omitted jobs stay singletons."""
        device = self.parent.device
        n = len(self.parent)
        self.last.fill_(-1)
        wp.launch(reset_islands, dim=n, inputs=[self.parent], device=device)
        for start, count in batches:
            wp.launch(_connect_jobs, dim=count, inputs=[start, ids, left, right, self.last, self.parent], device=device)
        wp.launch(_job_keys, dim=n, inputs=[self.parent, self.keys, self.order], device=device)
        wp.utils.radix_sort_pairs(self.keys, self.order, n)
