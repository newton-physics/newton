# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic grid-wide matchings for a single large, dynamic pair graph."""

import warp as wp

from ..geometry.utils import WARP_DETERMINISM_OFF, _scan_scratch_size, scan_with_total

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.func
def _ticket(item: int, width: int, longest: bool, remaining: int):
    # A permutation of the ID space breaks long dependency chains between
    # adjacent rows. Keep ID uniqueness and the requested length priority.
    # Collision matching can put long runs of neighboring endpoints next to
    # one another. Mix across all bit positions to avoid correlated bids.
    priority = wp.uint32(item)
    priority = (priority ^ (priority >> wp.uint32(16))) * wp.uint32(0x7FEB352D)
    priority = (priority ^ (priority >> wp.uint32(15))) * wp.uint32(0x846CA68B)
    priority = priority ^ (priority >> wp.uint32(16))
    rank = wp.where(longest, 15 - wp.min(15, width), 0)
    return (wp.int64(remaining) << wp.int64(36)) | (wp.int64(rank) << wp.int64(32)) | wp.int64(priority)


@wp.kernel
def _begin(
    n: wp.array[int],
    ids: wp.array[int],
    widths: wp.array[int],
    longest: bool,
    left: wp.array[int],
    right: wp.array[int],
    cap: int,
    counts: wp.array[int],
    pending: wp.array[int],
    tickets: wp.array[wp.int64],
    best: wp.array[wp.int64],
    keys: wp.array[wp.int64],
    values: wp.array[int],
):
    i = wp.tid()
    count = wp.min(n[0], pending.shape[0])
    if i == 0:
        counts[0] = count
    values[i] = i
    keys[i] = wp.int64(9223372036854775807)
    if i >= count:
        return
    pending[i] = i
    ticket = _ticket(ids[i], widths[i], longest, cap)
    tickets[i] = ticket
    if left[i] >= 0:
        wp.atomic_min(best, left[i], ticket)
    if right[i] >= 0:
        wp.atomic_min(best, right[i], ticket)


@wp.kernel
def _match(
    c: int,
    cap: int,
    ids: wp.array[int],
    widths: wp.array[int],
    longest: bool,
    left: wp.array[int],
    right: wp.array[int],
    current: wp.array[int],
    following: wp.array[int],
    counts: wp.array[int],
    tickets: wp.array[wp.int64],
    best: wp.array[wp.int64],
    colors: wp.array[int],
    keys: wp.array[wp.int64],
):
    i = wp.tid()
    if i >= counts[c]:
        return
    u = current[i]
    ticket = tickets[u] - (wp.int64(c) << wp.int64(36))
    a = left[u]
    b = right[u]
    win = (a < 0 or best[a] == ticket) and (b < 0 or best[b] == ticket)
    if win or c == cap - 1:
        color = wp.where(win, c, cap)
        colors[u] = color
        rank = wp.where(longest, 15 - wp.min(15, widths[u]), 0)
        keys[u] = (wp.int64(color) << wp.int64(35)) | (wp.int64(rank) << wp.int64(31)) | wp.int64(ids[u])
        if not win:
            wp.atomic_add(counts, cap, 1)
    else:
        pos = wp.atomic_add(counts, c + 1, 1)
        following[pos] = u


@wp.kernel
def _bid(
    c: int,
    left: wp.array[int],
    right: wp.array[int],
    pending: wp.array[int],
    counts: wp.array[int],
    tickets: wp.array[wp.int64],
    best: wp.array[wp.int64],
):
    i = wp.tid()
    if i >= counts[c]:
        return
    u = pending[i]
    ticket = tickets[u] - (wp.int64(c) << wp.int64(36))
    if left[u] >= 0:
        wp.atomic_min(best, left[u], ticket)
    if right[u] >= 0:
        wp.atomic_min(best, right[u], ticket)


@wp.kernel
def _boundaries(counts: wp.array[int], offsets: wp.array[int]):
    c = wp.tid()
    # The queue size before each round includes all later colors.
    offsets[c] = counts[0] - counts[c]


@wp.kernel
def _widths(
    counts: wp.array[int],
    items: wp.array[int],
    ids: wp.array[int],
    widths: wp.array[int],
    ordered_ids: wp.array[int],
    ordered_widths: wp.array[int],
):
    i = wp.tid()
    if i < counts[0]:
        u = items[i]
        ordered_ids[i] = ids[u]
        ordered_widths[i] = widths[u]


@wp.kernel
def _scatter(counts: wp.array[int], ids: wp.array[int], starts: wp.array[int], slots: wp.array[int]):
    i = wp.tid()
    if i < counts[0]:
        slots[ids[i]] = starts[i]


class GridColoring:
    """Elect one edge per writable endpoint per round, then pack by color and stable ID.

    All arrays are caller-owned or allocated at construction. Negative endpoints
    are read-only. Every work item has a unique nonnegative int32 ID. The final
    segment is serial overflow. A new round has strictly smaller tickets, so
    stale bids need no per-round clearing. Queue order has no effect on winners.
    """

    def __init__(self, capacity, nodes, colors, device, *, longest_first=False):
        self.capacity = capacity
        self.colors = colors
        self.longest = longest_first
        self.device = device
        self.queues = tuple(wp.empty(capacity, dtype=int, device=device) for _ in range(2))
        self.counts = wp.zeros(colors + 2, dtype=int, device=device)
        self.tickets = wp.empty(capacity, dtype=wp.int64, device=device)
        self.best = wp.empty(nodes, dtype=wp.int64, device=device)
        self.keys = wp.empty(2 * capacity, dtype=wp.int64, device=device)
        self.values = wp.empty(2 * capacity, dtype=int, device=device)
        self.total = wp.empty(1, dtype=int, device=device)
        self.scratch = wp.zeros(_scan_scratch_size(capacity, device), dtype=wp.int64, device=device)

    def build(self, n, ids, left, right, widths, colors, slots, starts, offsets, ordered_ids):
        a, b = self.queues
        self.counts.zero_()
        self.best.fill_(9223372036854775807)
        wp.launch(
            _begin,
            dim=self.capacity,
            inputs=[
                n,
                ids,
                widths,
                self.longest,
                left,
                right,
                self.colors,
                self.counts,
                a,
                self.tickets,
                self.best,
                self.keys,
                self.values,
            ],
            device=self.device,
        )
        for c in range(self.colors):
            if c:
                wp.launch(
                    _bid,
                    dim=self.capacity,
                    inputs=[c, left, right, a, self.counts, self.tickets, self.best],
                    device=self.device,
                )
            wp.launch(
                _match,
                dim=self.capacity,
                inputs=[
                    c,
                    self.colors,
                    ids,
                    widths,
                    self.longest,
                    left,
                    right,
                    a,
                    b,
                    self.counts,
                    self.tickets,
                    self.best,
                    colors,
                    self.keys,
                ],
                device=self.device,
            )
            a, b = b, a
        wp.launch(_boundaries, dim=self.colors + 2, inputs=[self.counts, offsets], device=self.device)
        wp.utils.radix_sort_pairs(self.keys, self.values, self.capacity)
        wp.launch(
            _widths,
            dim=self.capacity,
            inputs=[self.counts, self.values, ids, widths, ordered_ids, a],
            device=self.device,
        )
        scan_with_total(a, starts, self.counts, self.total, self.scratch)
        wp.launch(_scatter, dim=self.capacity, inputs=[self.counts, ordered_ids, starts, slots], device=self.device)
