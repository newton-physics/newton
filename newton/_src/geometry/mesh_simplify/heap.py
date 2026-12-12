# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Binary min-heap of edge-collapse candidates, for single-threaded Warp kernels."""

import warp as wp


@wp.struct
class EdgeHeap:
    cost: wp.array[wp.float64]
    a: wp.array[wp.int32]
    b: wp.array[wp.int32]
    # vertex versions at push time, to discard stale entries
    va: wp.array[wp.int32]
    vb: wp.array[wp.int32]
    # size[0] is the number of entries
    size: wp.array[wp.int32]


def heap_create(capacity: int, device=None) -> EdgeHeap:
    h = EdgeHeap()
    h.cost = wp.zeros(capacity, dtype=wp.float64, device=device)
    h.a = wp.zeros(capacity, dtype=wp.int32, device=device)
    h.b = wp.zeros(capacity, dtype=wp.int32, device=device)
    h.va = wp.zeros(capacity, dtype=wp.int32, device=device)
    h.vb = wp.zeros(capacity, dtype=wp.int32, device=device)
    h.size = wp.zeros(1, dtype=wp.int32, device=device)
    return h


@wp.func
def _heap_set(h: EdgeHeap, i: int, cost: wp.float64, a: int, b: int, va: int, vb: int):
    h.cost[i] = cost
    h.a[i] = a
    h.b[i] = b
    h.va[i] = va
    h.vb[i] = vb


@wp.func
def heap_push(h: EdgeHeap, cost: wp.float64, a: int, b: int, va: int, vb: int):
    """Insert an entry. Returns False if the heap is full."""
    n = h.size[0]
    if n >= h.cost.shape[0]:
        return False
    h.size[0] = n + 1
    i = n
    while i > 0:
        p = (i - 1) // 2
        if h.cost[p] <= cost:
            break
        _heap_set(h, i, h.cost[p], h.a[p], h.b[p], h.va[p], h.vb[p])
        i = p
    _heap_set(h, i, cost, a, b, va, vb)
    return True


@wp.func
def heap_pop(h: EdgeHeap):
    """Remove the cheapest entry; returns (cost, a, b, va, vb). The heap must not be empty."""
    cost = h.cost[0]
    a = h.a[0]
    b = h.b[0]
    va = h.va[0]
    vb = h.vb[0]
    n = h.size[0] - 1
    h.size[0] = n
    last = h.cost[n]
    i = int(0)
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and h.cost[c + 1] < h.cost[c]:
            c += 1
        if h.cost[c] >= last:
            break
        _heap_set(h, i, h.cost[c], h.a[c], h.b[c], h.va[c], h.vb[c])
        i = c
    _heap_set(h, i, last, h.a[n], h.b[n], h.va[n], h.vb[n])
    return cost, a, b, va, vb
