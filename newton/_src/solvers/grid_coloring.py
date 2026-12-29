# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic grid-wide matchings for a single large, dynamic pair graph."""

import functools

import warp as wp

from ..geometry.utils import WARP_DETERMINISM_OFF, _scan_scratch_size, scan_with_total
from .constraint_schedule import can_capture_condition
from .islands import island_root, reset_islands, union_islands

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
    rank = wp.where(longest, 2047 - wp.min(2047, width), 0)
    return (wp.int64(remaining) << wp.int64(43)) | (wp.int64(rank) << wp.int64(32)) | wp.int64(priority)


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
    stride: int,
    grouped: bool,
    masks: wp.array[int],
    histogram: wp.array[int],
    c: int,
    last_round: bool,
    ordered_limit: int,
    tie_mask: wp.int64,
    next_mask: wp.int64,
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
    next_best: wp.array[wp.int64],
    colors: wp.array[int],
    keys: wp.array[wp.int64],
    values: wp.array[int],
):
    for i in range(wp.tid(), counts[c], stride):
        u = current[i]
        ticket = tickets[u] - (wp.int64(c) << wp.int64(43))
        a = left[u]
        b = right[u]
        win = (a < 0 or best[a] == (ticket ^ tie_mask)) and (b < 0 or best[b] == (ticket ^ tie_mask))
        if win or last_round:
            cap = counts.shape[0] - 2
            color = wp.where(win, c, cap)
            if masks:
                # Only winners access masks. They have disjoint writable endpoints,
                # so both the read and the update are race-free within this round.
                if win:
                    taken = int(0)
                    if a >= 0:
                        taken = masks[a]
                    if b >= 0:
                        taken = taken | masks[b]
                    # Saturated pairs retain the unique round color (at least 31).
                    if taken != 2147483647:
                        color = int(0)
                        while (taken & (1 << color)) != 0:
                            color += 1
                        if a >= 0:
                            masks[a] = masks[a] | (1 << color)
                        if b >= 0:
                            masks[b] = masks[b] | (1 << color)
                if color >= ordered_limit:
                    color = cap
                wp.atomic_add(histogram, color, 1)
            colors[u] = color
            # Keep the longest grouped jobs first so consumers can distribute them across blocks.
            rank = wp.where(longest or (grouped and win), 2047 - wp.min(2047, widths[u]), 0)
            key = (wp.int64(wp.min(color, ordered_limit)) << wp.int64(42)) | (wp.int64(rank) << wp.int64(31))
            if grouped:
                # Group IDs are bounded by capacity. Stable sorting breaks ties by ID.
                keys[ids[u]] = key
                values[ids[u]] = u
            else:
                keys[u] = key | wp.int64(ids[u])
            if not win:
                wp.atomic_add(counts, cap, 1)
        else:
            pos = wp.atomic_add(counts, c + 1, 1)
            following[pos] = u
            # Bid while the losing edge is still in registers. The next round
            # reads a separate buffer, so current winners remain unchanged.
            bid = (ticket - (wp.int64(1) << wp.int64(43))) ^ next_mask
            if a >= 0:
                wp.atomic_min(next_best, a, bid)
            if b >= 0:
                wp.atomic_min(next_best, b, bid)


@wp.kernel
def _boundaries(counts: wp.array[int], offsets: wp.array[int], wide_tail: wp.array[int], compact: bool):
    c = wp.tid()
    if compact:
        # The scanned histogram now owns the order. Reuse its scratch to
        # count the jobs remaining at each color, including serial overflow.
        total = offsets[counts.shape[0] - 1]
        pending = total - offsets[c]
        counts[c] = pending
        wide_tail[c] = int(pending > 512 or offsets[64] < total)
    else:
        # The queue size before each round includes all later colors.
        offsets[c] = counts[0] - counts[c]
        if wide_tail:
            wide_tail[c] = int(counts[c] > 512 or counts[64] != 0)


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
def _encode_pairs(
    n: wp.array[int],
    ids: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    widths: wp.array[int],
    stride: int,
    keys: wp.array[wp.int64],
    values: wp.array[int],
    slots: wp.array[int],
    prefix: int,
    full: wp.array[int],
):
    i = wp.tid()
    if i < n[0]:
        # Scatter by ID so a stable sort on the oriented pair alone orders its members.
        item = ids[i]
        if item >= prefix:
            wp.atomic_max(full, 0, 1)
        keys[item] = wp.int64(left[i] + 1) * wp.int64(stride) + wp.int64(right[i] + 1)
        values[item] = item
        slots[item] = widths[i]


@wp.kernel
def _collect_pairs(
    n: wp.array[int],
    ids: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    widths: wp.array[int],
    stride: int,
    keys: wp.array[wp.int64],
    values: wp.array[int],
    slots: wp.array[int],
    groups: wp.array[int],
    members: wp.array[int],
):
    i = wp.tid()
    if i >= n[0]:
        return
    members[i] = values[i]
    cap = members.shape[0]
    pair = keys[i]
    if i > 0 and keys[i - 1] == pair:
        return
    width = int(0)
    for k in range(i, wp.min(n[0], cap)):
        if keys[k] != pair:
            break
        width += slots[values[k]]
    j = wp.atomic_add(groups, 0, 1)
    ids[j] = i
    left[j] = int(pair // wp.int64(stride)) - 1
    right[j] = int(pair % wp.int64(stride)) - 1
    widths[j] = width


@wp.kernel
def _scatter(
    counts: wp.array[int],
    ids: wp.array[int],
    starts: wp.array[int],
    slots: wp.array[int],
    members: wp.array[int],
    widths: wp.array[int],
):
    i = wp.tid()
    if i >= counts[0]:
        return
    k = ids[i]
    start = starts[i]
    if members.shape[0] == 0:
        slots[k] = start
        return
    # Each group owns a disjoint run. Replace the temporary widths by row offsets.
    stop = start + widths[i]
    while start < stop:
        item = members[k]
        width = slots[item]
        slots[item] = start
        start += width
        k += 1


@wp.struct
class IslandColors:
    """One block per island, shortest first. Each color ends at abs(ends[start]), negative for the last color."""

    keys: wp.array[wp.int64]  # Sorted by island root in the high 32 bits.
    starts: wp.array[int]
    jobs: wp.array[int]
    ends: wp.array[int]


@wp.kernel
def _tail_degrees(
    first: int,
    offsets: wp.array[int],
    order: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    degree: wp.array[int],
):
    i = offsets[first] + wp.tid()
    if i < offsets[offsets.shape[0] - 1]:
        j = order[i]
        if left[j] >= 0:
            wp.atomic_add(degree, left[j], 1)
        if right[j] >= 0:
            wp.atomic_add(degree, right[j], 1)


@wp.kernel
def _join_tail(
    first: int,
    offsets: wp.array[int],
    order: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    parent: wp.array[int],
):
    i = wp.tid()
    if i >= offsets[first] and i < offsets[offsets.shape[0] - 1]:
        j = order[i]
        if left[j] >= 0 and right[j] >= 0:
            union_islands(parent, left[j], right[j])


@wp.kernel
def _tail_keys(
    first: int,
    offsets: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    parent: wp.array[int],
    colors: wp.array[int],
    keys: wp.array[wp.int64],
    order: wp.array[int],
):
    i = wp.tid()
    keys[i] = wp.int64(9223372036854775807)
    if i >= offsets[first] and i < offsets[offsets.shape[0] - 1]:
        j = order[i]
        node = wp.max(0, wp.max(left[j], right[j]))
        root = island_root(parent, node)
        keys[i] = (wp.int64(root) << wp.int64(32)) | wp.int64(colors[j])
        order[i] = i


# Islands are ordered by job count, counted up to this many jobs.
_ISLAND_SIZE_BUCKETS = 64


@wp.kernel
def _tail_ranges(
    overflow: int,
    plan: IslandColors,
    limit: int,
    large: wp.array[int],
    found: wp.array[int],
    found_size: wp.array[int],
    bucket_counts: wp.array[int],
):
    keys = plan.keys
    i = wp.tid()
    if keys[i] == wp.int64(9223372036854775807):
        return
    root = keys[i] >> wp.int64(32)
    serial = (keys[i] & wp.int64(0xFFFFFFFF)) == wp.int64(overflow)
    # One thread per run. Keep overflow serial even if several jobs share a body.
    first = i == 0 or keys[i - 1] >> wp.int64(32) != root
    # Reject large islands before scanning long runs of the same color.
    # The global schedule retains the original ordering and needs no ranges.
    if large and i < plan.ends.shape[0] - limit and keys[i + limit] >> wp.int64(32) == root:
        if first:
            wp.atomic_max(large, 0, 1)
        return
    if first:
        size = int(1)
        while size < _ISLAND_SIZE_BUCKETS and i + size < plan.ends.shape[0] and keys[i + size] >> wp.int64(32) == root:
            size += 1
        island = wp.atomic_add(plan.starts, 0, 1)
        found[island] = i
        found_size[island] = size
        wp.atomic_add(bucket_counts, size, 1)
    elif not serial and keys[i - 1] == keys[i]:
        return
    end = i + 1
    n = plan.ends.shape[0]
    while end < n and keys[end] >> wp.int64(32) == root:
        if serial or keys[end] != keys[i]:
            plan.ends[i] = end
            return
        end += 1
    plan.ends[i] = -end


@wp.kernel
def _order_islands(plan: IslandColors, found: wp.array[int], found_size: wp.array[int], bucket_counts: wp.array[int]):
    """List the islands by ascending job count, the length of each island's serial path.

    Resident island blocks share their multiprocessor's issue rate. Short islands retire first and leave the long
    serial paths a less crowded multiprocessor; in the warehouse scenes this beat longest-first and arbitrary order.
    """
    island = wp.tid()
    if island >= plan.starts[0]:
        return
    size = found_size[island]
    position = int(0)
    for smaller in range(1, size):
        position += bucket_counts[smaller]
    # The second half counts the islands already placed in each bucket.
    position += wp.atomic_add(bucket_counts, _ISLAND_SIZE_BUCKETS + 1 + size, 1)
    plan.starts[1 + position] = found[island]


class GridColoring:
    """Elect one edge per writable endpoint per round, then pack by color and stable ID.

    All scratch storage is allocated at construction. Negative endpoints
    are read-only. Every work item has a unique nonnegative int32 ID. The final
    segment is serial overflow. A new round has strictly smaller tickets, so
    stale bids need no per-round clearing. Queue order has no effect on winners.

    With island_start set, build a second indexing of the remaining colors.
    Once the global prefix finishes, connected components can independently
    visit their occupied colors. Each component keeps its original row order.
    """

    def __init__(
        self,
        capacity,
        nodes,
        colors,
        device,
        *,
        longest_first=False,
        group_pairs=False,
        island_start=None,
        island_limit=None,
    ):
        if colors < 1:
            raise ValueError("colors must be positive")
        self.group_pairs = group_pairs
        self.stride = nodes + 1
        if group_pairs and self.stride**2 >= 2**63:
            raise ValueError("Endpoint pair exceeds the sort key range")
        self.members = wp.empty(capacity if group_pairs else 0, dtype=int, device=device)
        self.groups = wp.empty(1 if group_pairs else 0, dtype=int, device=device)
        self.capacity = capacity
        # Try one four-point manifold per node only if it at least halves the sort.
        self.sort_prefix = 4 * nodes
        self.full_sort = None
        if group_pairs and 0 < self.sort_prefix <= capacity // 2 and wp.get_device(device).is_cuda:
            self.full_sort = wp.empty(1, dtype=int, device=device)
        self.colors = colors
        self.longest = longest_first
        self.device = device
        self.counts = wp.zeros(colors + 2, dtype=int, device=device)
        self.island_limit = island_limit
        if island_limit is not None and (island_start is None or island_limit < 1 or colors <= 64):
            raise ValueError("A positive island limit requires an island start and more than 64 colors")
        self.large_island = wp.zeros(1, dtype=int, device=device) if island_limit is not None else None
        self.wide_tail = (
            wp.empty_like(self.counts) if colors > 64 and (island_start is None or island_limit is not None) else None
        )
        # A graph allocation would be inaccessible to an eager build before
        # the first replay if the first compact build occurred during capture.
        self.masks = wp.empty(nodes, dtype=int, device=device)
        self.histogram = wp.empty_like(self.counts)
        # CUDA conditional graphs cannot allocate scan scratch during capture.
        self.scan_storage = None
        if self.counts.device.is_cuda and hasattr(wp.utils, "array_scan_temp_storage_size"):
            size = wp.utils.array_scan_temp_storage_size(colors + 2, self.histogram.dtype, device)
            self.scan_storage = wp.empty(size, dtype=wp.uint8, device=device)
        self.best = wp.empty((2, nodes), dtype=wp.int64, device=device)
        self.keys = wp.empty(2 * capacity, dtype=wp.int64, device=device)
        self.values = wp.zeros(2 * capacity, dtype=int, device=device)
        # Radix sort uses the second half of each array as scratch. Between
        # sorts, matching can borrow those ranges without another allocation.
        self.tickets = self.keys[capacity:]
        self.scratch_values = self.values[capacity:]
        self.total = wp.empty(1, dtype=int, device=device)
        self.scratch = wp.zeros(_scan_scratch_size(capacity, device), dtype=wp.int64, device=device)

        self.islands = None
        if island_start is not None:
            if not 0 <= island_start <= colors or nodes < 1:
                raise ValueError("Expected an island start within the color range and positive node count")
            self.island_start = island_start
            self.parent = wp.empty(nodes, dtype=int, device=device)
            self.islands = IslandColors()
            self.islands.starts = wp.zeros(nodes + 1, dtype=int, device=device)
            # Each island's first job and size before ordering, and per size its count and placements.
            self._found = wp.empty(nodes, dtype=int, device=device)
            self._found_size = wp.empty(nodes, dtype=int, device=device)
            self._size_counts = wp.zeros(2 * (_ISLAND_SIZE_BUCKETS + 1), dtype=int, device=device)
            self.islands.keys = self.keys
            self.islands.jobs = self.values
            self.islands.ends = self.scratch_values

    def count_tail_degrees(self, first, offsets, left, right, degree):
        """Count incident jobs per writable endpoint after the first colors, once per grouped pair."""
        if self.islands is not None:
            raise ValueError("Island scheduling reuses the global permutation")
        degree.zero_()
        wp.launch(
            _tail_degrees,
            dim=self.capacity,
            inputs=[first, offsets, self.values, left, right, degree],
            device=self.device,
        )

    def schedule_tail(self, first: int, launch, *, compact: bool = False) -> None:
        """Choose the first single-block color on device during graph replay.

        The callback receives the cutoff for one or more sweeps of the same
        coloring. Adaptive scheduling can select an earlier cutoff at
        island_start when each island fits the local work budget. Otherwise
        one block handles colors from the cutoff onward and serial overflow.
        """
        if self.wide_tail is not None and first < 64 and can_capture_condition(self.counts.device):
            counts = self.histogram if compact else self.counts

            def extend():
                wp.capture_if(
                    counts[64:65],
                    on_true=lambda: launch(min(128, self.colors)),
                    on_false=lambda: launch(64),
                )

            def global_tail():
                wp.capture_if(self.wide_tail[first : first + 1], on_true=extend, on_false=lambda: launch(first))

            if self.large_island is None or first <= self.island_start:
                global_tail()
            else:
                wp.capture_if(self.large_island, on_true=global_tail, on_false=lambda: launch(self.island_start))
        else:
            launch(first)

    def build(
        self,
        n,
        ids,
        left,
        right,
        widths,
        colors,
        slots,
        starts,
        offsets,
        ordered_ids,
        *,
        compact=False,
        max_rounds=None,
        ordered_limit=None,
    ):
        """Pack work and return the row offset for each original item in slots.

        Pair grouping consumes the input arrays. It requires IDs below capacity,
        positive widths and -1 for read-only endpoints. The packed schedule then
        indexes pairs, with members ordered by their original ID within a pair.
        With compact=True, winners reuse the lowest available color among
        the first 31. This can reorder dependent work across rounds.
        For compact schedules, max_rounds sends unmatched items to the overflow
        segment. With ordered_limit, only the first ordered_limit colors
        stay separate. Sort all other pairs together by width in the overflow
        segment for a single parallel pass. The number of offsets stays fixed.
        """
        if ordered_limit is None:
            ordered_limit = self.colors
        elif not (compact and self.group_pairs and 0 < ordered_limit <= self.colors):
            raise ValueError("ordered_limit requires compact pair groups and a valid color count")
        rounds = self.colors if max_rounds is None else min(self.colors, max_rounds)
        if max_rounds is not None and (not compact or rounds < 1):
            raise ValueError("max_rounds requires compact coloring and a positive round limit")
        # Sorting a stable prefix is sufficient when every input ID fits.
        # Pair group IDs are offsets into that same prefix. Check on each replay.
        bounded = self.full_sort is not None and can_capture_condition(self.counts.device)
        prefix = self.sort_prefix if bounded else self.capacity

        def sort(begin, end):
            radix = functools.partial(wp.utils.radix_sort_pairs, self.keys, self.values, begin_bit=begin, end_bit=end)
            if bounded:
                wp.capture_if(self.full_sort, on_true=lambda: radix(self.capacity), on_false=lambda: radix(prefix))
            else:
                radix(self.capacity)

        if self.group_pairs:
            if bounded:
                self.full_sort.zero_()
            self.groups.zero_()
            self.keys[: self.capacity].fill_(9223372036854775807)
            args = [n, ids, left, right, widths, self.stride, self.keys, self.values, slots]
            wp.launch(_encode_pairs, dim=self.capacity, inputs=[*args, prefix, self.full_sort], device=self.device)
            # Include the exclusive upper bound so all-ones padding sorts last
            # even when the pair key space is exactly a power of two.
            pair_bits = (self.stride**2).bit_length()
            sort(0, pair_bits)
            wp.launch(_collect_pairs, dim=self.capacity, inputs=[*args, self.groups, self.members], device=self.device)
            n = self.groups
        # The final permutation is written only after matching has finished.
        queues = self.scratch_values, ordered_ids
        self.counts.zero_()
        if compact:
            self.histogram.zero_()
            self.masks.zero_()
        self.best.fill_(9223372036854775807)
        bids = self.best[0], self.best[1]
        wp.launch(
            _begin,
            dim=self.capacity,
            inputs=[
                n,
                ids,
                widths,
                self.longest or self.group_pairs,
                left,
                right,
                self.colors,
                self.counts,
                queues[0],
                self.tickets,
                bids[0],
                self.keys,
                self.values,
            ],
            device=self.device,
        )

        # Match only the live queue. Most rounds have far fewer contenders
        # than the capacity reserved for the original contacts.
        threads = min(self.capacity, 512 * self.counts.device.sm_count) if self.counts.device.is_cuda else self.capacity

        def tie_mask(c):
            # Keep ordered rounds stable, then break chains of losing bids. XOR preserves
            # uniqueness and leaves the round and length priorities intact.
            return (max(0, c - ordered_limit + 1) * 0x9E3779B9) & 0xFFFFFFFF

        def match_range(start, stop):
            for c in range(start, stop):
                a, b = queues[c % 2], queues[1 - c % 2]
                wp.launch(
                    _match,
                    dim=threads,
                    inputs=[
                        threads,
                        self.group_pairs,
                        self.masks if compact else None,
                        self.histogram if compact else None,
                        c,
                        c == rounds - 1,
                        ordered_limit,
                        tie_mask(c),
                        tie_mask(c + 1),
                        ids,
                        widths,
                        self.longest or ordered_limit < self.colors,
                        left,
                        right,
                        a,
                        b,
                        self.counts,
                        self.tickets,
                        bids[c % 2],
                        bids[1 - c % 2],
                        colors,
                        self.keys,
                        self.values,
                    ],
                    device=self.device,
                )

        # A small number of colors handles most pair graphs. Skip the remaining
        # launches on device when the queue empties. Outside a Warp capture,
        # capture_if would instead synchronize the host.
        if rounds > 16 and can_capture_condition(self.counts.device):
            match_range(0, 16)
            start = 16
            while start < rounds:
                # Limit unused full-capacity passes on dense graphs without adding
                # conditional nodes for every round of a high-degree tail.
                stop = min(2 * start, start + 32, rounds) if start < 128 else rounds
                wp.capture_if(self.counts[start : start + 1], on_true=functools.partial(match_range, start, stop))
                start = stop
        else:
            match_range(0, rounds)
        if compact:
            if self.scan_storage is None:
                wp.utils.array_scan(self.histogram, offsets, inclusive=False)
            else:
                wp.utils.array_scan(self.histogram, offsets, inclusive=False, temp_storage=self.scan_storage)
        if not compact or self.wide_tail is not None:
            wp.launch(
                _boundaries,
                dim=self.colors + 2,
                inputs=[self.histogram if compact else self.counts, offsets, self.wide_tail, compact],
                device=self.device,
            )
        # The 42 low bits hold width and ID. Include the overflow color
        # and keep the all-ones sentinel strictly above it. The sort key
        # packs overflow immediately after the ordered prefix.
        order_bits = 42 + (ordered_limit + 1).bit_length()
        sort(31 if self.group_pairs else 0, order_bits)
        ordered_widths = self.scratch_values
        wp.launch(
            _widths,
            dim=self.capacity,
            inputs=[self.counts, self.values, ids, widths, ordered_ids, ordered_widths],
            device=self.device,
        )
        scan_with_total(ordered_widths, starts, self.counts, self.total, self.scratch)
        wp.launch(
            _scatter,
            dim=self.capacity,
            inputs=[self.counts, ordered_ids, starts, slots, self.members, ordered_widths],
            device=self.device,
        )
        if self.islands is not None:
            if self.large_island is not None and not can_capture_condition(self.counts.device):
                # Eager sweeps always use the global schedule.
                return
            # Reuse the sort and queue buffers once all global slots are final.
            if self.large_island is not None:
                self.large_island.zero_()
            self.islands.starts.zero_()
            self._size_counts.zero_()
            wp.launch(reset_islands, dim=len(self.parent), inputs=[self.parent], device=self.device)
            wp.launch(
                _join_tail,
                dim=self.capacity,
                inputs=[self.island_start, offsets, self.values, left, right, self.parent],
                device=self.device,
            )
            wp.launch(
                _tail_keys,
                dim=self.capacity,
                inputs=[
                    self.island_start,
                    offsets,
                    left,
                    right,
                    self.parent,
                    colors,
                    self.keys,
                    self.values,
                ],
                device=self.device,
            )
            # Stable sort by root only. The low bits carry the original color,
            # preserving even the serial order of overflow jobs in each island.
            wp.utils.radix_sort_pairs(
                self.keys, self.values, self.capacity, begin_bit=32, end_bit=32 + len(self.parent).bit_length()
            )
            wp.launch(
                _tail_ranges,
                dim=self.capacity,
                inputs=[
                    self.colors,
                    self.islands,
                    self.island_limit or 0,
                    self.large_island,
                    self._found,
                    self._found_size,
                    self._size_counts,
                ],
                device=self.device,
            )
            wp.launch(
                _order_islands,
                dim=len(self._found),
                inputs=[self.islands, self._found, self._found_size, self._size_counts],
                device=self.device,
            )
