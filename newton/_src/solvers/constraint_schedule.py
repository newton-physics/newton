# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stable schedules for fixed topology and dynamic pairs of writable resources."""

from collections.abc import Iterable
from functools import cache

import numpy as np
import warp as wp

from ..geometry.utils import WARP_DETERMINISM_OFF


@wp.func_native("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
const auto key = (static_cast<unsigned long long>(index) << 32) | static_cast<unsigned>(width);
const unsigned peers = __match_any_sync(__activemask(), key);
const int lane = threadIdx.x & 31;
const int leader = __ffs(peers) - 1;
const int rank = __popc(peers & ((1u << lane) - 1u));
const int base = lane == leader ? wp::atomic_add(counters, index, width * __popc(peers)) : 0;
return __shfl_sync(peers, base, leader) + rank * width;
#else
return wp::atomic_add(counters, index, width);
#endif
""")
def reserve_rows(counters: wp.array[int], index: int, width: int) -> int:
    """Reserve consecutive rows in a contended, unordered list and return the first index.

    CUDA lanes requesting the same width from the same counter share an
    atomic reservation. The caller checks capacity per request.
    """
    ...


@wp.kernel(enable_backward=False)
def mark_endpoint_conflicts(
    start: int,
    jobs: wp.array[int],
    left: wp.array[int],
    right: wp.array[int],
    owner: wp.array[int],
    enabled: wp.array[bool],
    active: wp.array[bool],
    claimed: wp.array[int],
    conflict: wp.array[int],
):
    """Flag resource conflicts between active jobs. Clear both outputs before each launch."""
    job = jobs[start + wp.tid()]
    if enabled[job] and active[job]:
        # Both endpoints of a closure can belong to the same tree.
        previous = int(-1)
        for side in range(2):
            node = wp.where(side == 0, left[job], right[job])
            if node >= 0:
                tree = owner[node]
                if tree >= 0 and tree != previous and wp.atomic_exch(claimed, tree, 1) != 0:
                    wp.atomic_max(conflict, 0, 1)
                previous = tree


def color_constraints(resources: Iterable[Iterable[int]]) -> list[list[int]]:
    """Partition work in input order, ignoring negative (read-only) resources."""
    used = {}
    groups = []
    for index, endpoints in enumerate(resources):
        nodes = tuple(node for node in endpoints if node >= 0)
        occupied = 0
        for node in nodes:
            occupied |= used.get(node, 0)
        bit = (occupied + 1) & ~occupied
        color = bit.bit_length() - 1
        if color == len(groups):
            groups.append([])
        groups[color].append(index)
        for node in nodes:
            used[node] = used.get(node, 0) | bit
    return groups


def island_color_runs(colors: Iterable[Iterable[int]], *, max_colors: int | None = None) -> list[tuple[int, int, int]]:
    """Group consecutive colors with the same independent islands in the same lanes.

    Each color supplies the island ID per work item in execution order.
    Return (first item, lane count, color count) for each launch. A lane
    walks its colors at a stride of lane count without a global barrier.
    Multiple lanes for one island require a barrier after that color.
    Set max_colors to bound per-launch workspace for dependent colors.
    """
    if max_colors is not None and max_colors < 1:
        raise ValueError("max_colors must be positive")
    runs = []
    previous = None
    first = 0
    for color in colors:
        lanes = tuple(color)
        if not lanes:
            continue
        if lanes == previous and (max_colors is None or runs[-1][2] < max_colors):
            start, width, count = runs[-1]
            runs[-1] = (start, width, count + 1)
        else:
            runs.append((first, len(lanes), 1))
            previous = lanes if len(set(lanes)) == len(lanes) else None
        first += len(lanes)
    return runs


def wide_color_blocks(
    items: int,
    *,
    block_size: int,
    parallel_colors: int,
    variable_colors: int = 0,
    resident_blocks: int | None = None,
) -> tuple[int, ...]:
    """Launch a bounded grid per wide color and retain one block for the ordered tail.

    ``resident_blocks``, the blocks the device runs at once, caps the busiest colors' grid at one wave.
    """
    if items <= block_size or block_size <= 0 or parallel_colors < 0 or variable_colors < 0:
        raise ValueError("Expected multiple blocks and a nonnegative color count")
    blocks = min(512, (items + block_size - 1) // block_size)
    # For longest-first jobs distributed across blocks before lanes, spread
    # the busiest colors across more warps. Every block of a dense color
    # carries long jobs, so blocks past one wave wait for a whole job instead
    # of filling idle lanes.
    busy = blocks * 8
    if resident_blocks is not None:
        busy = max(blocks, min(busy, resident_blocks))
    prefix = min(parallel_colors, variable_colors)
    return (busy,) * prefix + (blocks,) * (parallel_colors - prefix) + (1,)


def can_capture_condition(device: wp.Device) -> bool:
    """Whether capture_if can branch on the GPU without reading the flag on the host."""
    # Match wp.capture_if's lookup in Warp's context.py. Stream.is_capturing
    # also reports external captures where Warp has no graph to attach a branch to.
    return device.is_cuda and device.captures.get(device.stream) is not None and wp.is_conditional_graph_supported()


def launch_color_passes(
    passes, launch, *, grid=None, compact_limit: int | None = None, tail_start: int | None = None, island_pass=None
) -> None:
    """Dispatch solver-supplied work in color order.

    Each entry describes a single color except the last, which processes
    all remaining colors and serial overflow. A dense pair graph can reuse
    the last parallel entry for extra colors before switching to the tail.
    For compacted colors, compact_limit bounds the initial parallel prefix.
    Pass tail_start when the grid has already selected the cutoff for a batch of sweeps.
    With island_pass, a cutoff at grid.island_start selects that pass for the entire tail.
    """
    head = len(passes) - 1
    if compact_limit is not None:
        head = min(head, compact_limit)
    # Only the prefix common to both schedules can run before the GPU
    # selects the tail. This applies to single sweeps and batched solves.
    prefix = grid.island_start if island_pass is not None else head
    for color in range(prefix):
        launch(passes[color], color)

    def finish(stop):
        if island_pass is not None and stop == prefix:
            launch(island_pass, stop)
            return
        for color in range(prefix, stop):
            launch(passes[color] if color < head else passes[-2], color)
        launch(passes[-1], stop)

    if tail_start is not None:
        finish(tail_start)
    elif head and grid is not None and grid.group_pairs:
        grid.schedule_tail(head, finish, compact=compact_limit is not None)
    else:
        finish(head)


@cache
def get_constraint_coloring_kernel(
    capacity: int,
    n_color_entries: int,
    block_dim: int,
    order_stride: int,
    device_arch: str,
    max_body_span: int = 0,
    longest_first: bool = False,
) -> "wp.Kernel":
    """Build the per-world coloring of the two-endpoint work items, run before the rows are built.

    Supply a distinct nonnegative item ID for each unit and negative endpoint
    IDs for read-only resources. Writable endpoints must belong to one world.
    Use a power-of-two order stride covering capacity. Scratch and outputs
    belong to the caller. Preserve offsets, row order and sorted IDs between
    launches when passing a nonempty previous array (capacity + 1 int4 per world).
    The penultimate offset starts a serial overflow segment.

    Each block owns one world: it sorts the units by item index, after row count (longest first)
    when ``longest_first`` is set, colors them first-fit over
    per-body used-color bitmasks, counting-sorts them by color and rewrites ``item_slot`` so
    every color's rows are contiguous. It also writes each unit's start slot in color order and
    the per-color unit offsets. The same item set gives the same coloring on every launch.
    """
    M = capacity
    NE = n_color_entries
    B = int(block_dim)
    cap = NE - 2  # color cap; index NE-2 is the tail bucket
    WORDS = (cap + 31) // 32  # used-color bitmask words per body
    OS = int(order_stride)  # per-world stride of the sort scratch, a power of two >= M
    # Span of body indices whose used-color masks fit in shared memory; a world whose
    # unit bodies span more keeps them in global memory. 0 always uses global memory.
    MBW = int(max_body_span)
    # Shared buffers follow the per-world unit capacity: with many small worlds one
    # block runs per world, and a fixed large footprint would cut occupancy.
    CH = min(512, OS)  # units staged in shared memory per chunk of the serial passes
    SORT_CAP = min(4096, OS)  # units a world may have for the sort to run on packed keys in shared memory
    # One raw buffer: the sort's keys first, then the masks and the staged chunks.
    RAW_WORDS = max(2 * SORT_CAP, max(MBW, 1) * WORDS + 4 * CH)
    # A color costs its longest unit, so longest_first sorts longer units first to share colors. The
    # rank takes 4 bits above the 31-bit item index; packed keys keep the unit in the low 12 bits.
    assert SORT_CAP <= 1 << 12

    def rank_key(u: str) -> str:
        rank = f"(15 - min(unit_len.data[world_base + {u}], 15))" if longest_first else "0"
        return f"(((unsigned long long){rank} << 31) | (unsigned long long)unit_id.data[world_base + {u}])"

    def greedy(mask: str, index_a: str, index_b: str) -> str:
        return f"""
                for (int i = 0; i < cnt; ++i) {{{{
                    const int ba = s_x[i];
                    const int bb = s_y[i];
                    const int ia = {index_a};
                    const int ib = {index_b};
                    int color = {cap};
                    for (int word = 0; word < {WORDS}; ++word) {{{{
                        unsigned used = 0u;
                        if (ba >= 0) used |= (unsigned){mask.format(x="ia")};
                        if (bb >= 0) used |= (unsigned){mask.format(x="ib")};
                        const unsigned free_bits = ~used;
                        if (free_bits != 0u) {{{{
                            const int bit = __ffs(free_bits) - 1;
                            const int c = word * 32 + bit;
                            if (c < {cap}) {{{{
                                color = c;
                                if (ba >= 0) {mask.format(x="ia")} |= (int)(1u << bit);
                                if (bb >= 0) {mask.format(x="ib")} |= (int)(1u << bit);
                            }}}}
                            break;
                        }}}}
                    }}}}
                    s_z[i] = color;
                    ++s_counts[color];
                }}}}"""

    greedy_global = greedy("body_used_mask.data[{x} * " + str(WORDS) + " + word]", "ba", "bb")
    greedy_shared = greedy("s_mask[{x} * " + str(WORDS) + " + word]", "ba - body_base", "bb - body_base")
    mask_decl = """    __shared__ int s_body_lo, s_body_hi;
    if (t == 0) { s_body_lo = 0x7FFFFFFF; s_body_hi = -1; }
    __syncthreads();"""

    snippet = f"""
#if defined(__CUDA_ARCH__)
    const int world = tile;
    if (world >= world_count) return;
    int n_units = world_unit_cursor.data[world];
    if (n_units > {M}) n_units = {M};
    const int t = threadIdx.x;
    const int header = world * ({M}+1);
    const bool cache = previous.shape[0] > 0;
    if (n_units < 512 && cache && !t) previous.data[header][0] = 0;
    if (n_units == 0) {{
        for (int c = t; c < {NE}; c += {B}) world_color_offsets.data[world * {NE} + c] = 0;
        return;
    }}
    const int world_base = world * {M};
    const int order_base = world * {OS};
    int n_pad = 1;
    while (n_pad < n_units) n_pad <<= 1;

    __shared__ int s_counts[{NE}];
    __shared__ int s_offsets[{NE}];

    __shared__ __align__(8) int s_raw[{RAW_WORDS}];
    int* s_mask = s_raw;
    int* s_u = s_raw + {max(MBW, 1) * WORDS};
    int* s_x = s_u + {CH};
    int* s_y = s_u + 2 * {CH};
    int* s_z = s_u + 3 * {CH};
{mask_decl}
    // Independent units already form a single color. When equal-length units occupy a
    // contiguous range of item indices the stable permutation is a direct scatter.
    // Use the otherwise idle sort scratch for atomic ownership of responding bodies.
    bool remember = false;
    int first_id = 0;
    if (n_units >= 512) {{
        int* owners = s_raw;
        const int width = unit_len.data[world_base];
        for (int k = t; k < {RAW_WORDS}; k += {B}) owners[k] = -1;
        __syncthreads();
        int lo = 0x7fffffff, hi = -1;
        bool conflict = false, mixed = false;
        for (int u = t; u < n_units; u += {B}) {{
            const int id = unit_id.data[world_base + u];
            lo = min(lo, id);
            hi = max(hi, id);
            mixed |= unit_len.data[world_base + u] != width;
            const int a = unit_body_a.data[world_base + u];
            const int b = unit_body_b.data[world_base + u];
            if (a >= 0) conflict |= atomicExch(&owners[a % {RAW_WORDS}], u) != -1;
            if (b >= 0) conflict |= atomicExch(&owners[b % {RAW_WORDS}], u) != -1;
        }}
        atomicMin(&s_body_lo, lo);
        atomicMax(&s_body_hi, hi);
        const int mixed_width = __syncthreads_or(mixed);
        const int any_conflict = __syncthreads_or(conflict || mixed);
        // The item list may be rebuilt in arbitrary order. Validate both endpoints
        // by stable ID before reusing a schedule. Row data itself is always rebuilt.
        if (cache) {{
            const bool contiguous = !mixed_width && s_body_hi - s_body_lo == n_units - 1;
            remember = contiguous;
            first_id = s_body_lo;
            const auto old = previous.data[header];
            bool changed = !contiguous || old[0] != n_units || old[1] != s_body_lo || old[2] != width;
            if (!changed) {{
                for (int u = t; u < n_units; u += {B}) {{
                    int rank = unit_id.data[world_base + u] - s_body_lo;
                    const auto rec = previous.data[header + 1 + rank];
                    changed |= rec[0] != unit_body_a.data[world_base + u] || rec[1] != unit_body_b.data[world_base + u];
                }}
            }}
            if (!__syncthreads_or(changed)) {{
                for (int u = t; u < n_units; u += {B}) {{
                    int id = unit_id.data[world_base + u];
                    int rank = id - s_body_lo;
                    const auto rec = previous.data[header + 1 + rank];
                    unit_order.data[order_base + rank] = u;
                    unit_color.data[world_base + u] = rec[2];
                    item_slot.data[id] = rec[3];
                }}
                return;
            }}
            if (!t) previous.data[header][0] = 0;
        }}
        if (!any_conflict && s_body_hi - s_body_lo == n_units - 1) {{
            for (int u = t; u < n_units; u += {B}) {{
                const int id = unit_id.data[world_base + u];
                const int rank = id - s_body_lo;
                unit_color.data[world_base + u] = 0;
                unit_order.data[order_base + rank] = u;
                sorted_ids.data[world_base + rank] = id;
                world_row_order.data[world_base + rank] = rank * width;
                item_slot.data[id] = rank * width;
            }}
            for (int c = t; c < {NE}; c += {B}) world_color_offsets.data[world * {NE} + c] = c ? n_units : 0;
            return;
        }}
        __syncthreads();
#if __CUDA_ARCH__ >= 700
        // Resolve first-fit dependencies in parallel. Each endpoint elects its earliest
        // pending unit. Elected pairs see all earlier colors and write disjoint masks.
        // Limit the number of rounds so long dependency chains use the serial fallback.
        bool large = false;
        for (int u = t; u < n_units; u += {B}) large |= max(unit_body_a.data[world_base + u],unit_body_b.data[world_base + u]) >= {RAW_WORDS};
        const int outside = __syncthreads_or(large);
        if (!outside && !mixed_width && s_body_hi - s_body_lo == n_units - 1 && n_units <= 16384 && {RAW_WORDS} >= 8192 && {B} == 256 && {cap} >= 16) {{
            int* order = unit_order.data + order_base;
            int* colors = unit_color.data + world_base;
            for (int u = t; u < n_units; u += {B}) {{
                order[unit_id.data[world_base + u] - s_body_lo] = u;
                colors[u] = -1;
            }}
            for (int k = t; k < {RAW_WORDS}; k += {B}) owners[k] = 0xffff;
            __syncthreads();
            bool done = false;
            for (int round = 0; round < 12; ++round) {{
                for (int u = t; u < n_units; u += {B}) {{
                    if (colors[u] >= 0) continue;
                    int id = unit_id.data[world_base + u] - s_body_lo;
                    int a = unit_body_a.data[world_base + u];
                    int b = unit_body_b.data[world_base + u];
                    if (a >= 0) atomicMin(owners + a % {RAW_WORDS}, (atomicAdd(owners + a % {RAW_WORDS}, 0) & ~65535) | id);
                    if (b >= 0) atomicMin(owners + b % {RAW_WORDS}, (atomicAdd(owners + b % {RAW_WORDS}, 0) & ~65535) | id);
                }}
                __syncthreads();
                bool pending = false;
                for (int u = t; u < n_units; u += {B}) {{
                    if (colors[u] >= 0) continue;
                    int id = unit_id.data[world_base + u] - s_body_lo;
                    int a = unit_body_a.data[world_base + u];
                    int b = unit_body_b.data[world_base + u];
                    int ma = a < 0 ? id : owners[a % {RAW_WORDS}];
                    int mb = b < 0 ? id : owners[b % {RAW_WORDS}];
                    int bit = __ffs(~((ma | mb) >> 16)) - 1;
                    if ((ma & 65535) == id && (mb & 65535) == id && bit < 15) colors[u] = bit;
                    else pending = true;
                }}
                if (!__syncthreads_or(pending)) {{ done = true; break; }}
                for (int k = t; k < {RAW_WORDS}; k += {B}) owners[k] |= 65535;
                __syncthreads();
                for (int u = t; u < n_units; u += {B}) {{
                    if (colors[u] < 0) continue;
                    int a = unit_body_a.data[world_base + u];
                    int b = unit_body_b.data[world_base + u];
                    int mask = 65536 << colors[u];
                    if (a >= 0) atomicOr(owners + a % {RAW_WORDS}, mask);
                    if (b >= 0) atomicOr(owners + b % {RAW_WORDS}, mask);
                }}
                __syncthreads();
            }}
            if (done) {{
                // Stable counting sort. Each warp owns a contiguous range of item IDs.
                const int lane = t % 32;
                const int span = (n_units + 31) / 32;
                for (int i = t; i < 16*span; i += {B}) s_raw[i] = 0;
                __syncthreads();
                for (int i = t; i < n_units; i += {B}) atomicAdd(s_raw + colors[order[i]] * span + i/32, 1);
                __syncthreads();
                if (t < 16) {{
                    int acc = 0;
                    for (int i = 0; i < span; ++i) {{
                        int pos = t*span+i;
                        int val = s_raw[pos];
                        s_raw[pos] = acc;
                        acc += val;
                    }}
                    s_counts[t] = acc;
                }}
                __syncthreads();
                for (int c = t; c < {NE}; c += {B}) {{
                    int acc = 0;
                    for (int j = 0; j < min(c,16); ++j) acc += s_counts[j];
                    world_color_offsets.data[world * {NE} + c] = acc;
                    s_offsets[c] = acc;
                }}
                __syncthreads();
                for (int i = t; i-lane < n_units; i += {B}) {{
                    const int color = i < n_units ? colors[order[i]] : -1;
                    const unsigned peers = __match_any_sync(0xffffffff, color);
                    if (i >= n_units) continue;
                    int rank = s_offsets[color] + s_raw[color*span+i/32] + __popc(peers & ((1u<<lane)-1));
                    int id = i + s_body_lo;
                    sorted_ids.data[world_base + rank] = id;
                    world_row_order.data[world_base + rank] = rank * width;
                    item_slot.data[id] = rank * width;
                    if (cache) {{
                        auto& rec = previous.data[header+1+i];
                        rec[0] = unit_body_a.data[world_base+order[i]];
                        rec[1] = unit_body_b.data[world_base+order[i]];
                        rec[2] = color;
                        rec[3] = rank * width;
                    }}
                }}
                if (cache && !t) {{
                    previous.data[header][0] = n_units;
                    previous.data[header][1] = s_body_lo;
                    previous.data[header][2] = width;
                }}
                return;
            }}
        }}

#endif
        if (t == 0) {{ s_body_lo = 0x7fffffff; s_body_hi = -1; }}
        __syncthreads();
    }}
    // Sort scratch holds the unit permutation, padded with -1 (sorts last).
    // The used-color masks hold one {WORDS}-word bitmask per body: in shared memory,
    // indexed from the world's first body, when every unit body lies in this world.
    for (int i = t; i < n_pad; i += {B}) unit_order.data[order_base + i] = (i < n_units) ? i : -1;
    for (int u = t; u < n_units; u += {B}) {{
        const int ba = unit_body_a.data[world_base + u];
        const int bb = unit_body_b.data[world_base + u];
        if (ba >= 0) {{ atomicMin(&s_body_lo, ba); atomicMax(&s_body_hi, ba); }}
        if (bb >= 0) {{ atomicMin(&s_body_lo, bb); atomicMax(&s_body_hi, bb); }}
    }}
    for (int c = t; c < {NE}; c += {B}) s_counts[c] = 0;
    __syncthreads();
    // Bitonic sort of the permutation by (length rank, global item index): the greedy
    // pass below is order-dependent, and this order is independent of the atomic list build.
    if (n_pad <= {SORT_CAP}) {{
        // Packed (rank, item index, unit) keys sort in shared memory; item indices are
        // unique per unit, so the order matches the permutation sort below.
        unsigned long long* s_key = reinterpret_cast<unsigned long long*>(s_raw);
        for (int i = t; i < n_pad; i += {B})
            s_key[i] = (i < n_units)
                ? ({rank_key("i")} << 12) | (unsigned long long)i
                : 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();
        for (int k = 2; k <= n_pad; k <<= 1) {{
            for (int j = k >> 1; j > 0; j >>= 1) {{
                for (int i = t; i < n_pad; i += {B}) {{
                    const int partner = i ^ j;
                    if (partner <= i) continue;
                    const unsigned long long ki = s_key[i];
                    const unsigned long long kp = s_key[partner];
                    if ((ki > kp) == ((i & k) == 0)) {{
                        s_key[i] = kp;
                        s_key[partner] = ki;
                    }}
                }}
                __syncthreads();
            }}
        }}
        for (int i = t; i < n_units; i += {B}) unit_order.data[order_base + i] = (int)(s_key[i] & 0xFFFull);
        __syncthreads();
    }} else {{
        for (int k = 2; k <= n_pad; k <<= 1) {{
            for (int j = k >> 1; j > 0; j >>= 1) {{
                for (int i = t; i < n_pad; i += {B}) {{
                    const int partner = i ^ j;
                    if (partner <= i) continue;
                    const int ui = unit_order.data[order_base + i];
                    const int up = unit_order.data[order_base + partner];
                    const unsigned long long ki = (ui >= 0) ? {rank_key("ui")} : 0xFFFFFFFFFFFFFFFFull;
                    const unsigned long long kp = (up >= 0) ? {rank_key("up")} : 0xFFFFFFFFFFFFFFFFull;
                    const bool ascending = (i & k) == 0;
                    if ((ki > kp) == ascending) {{
                        unit_order.data[order_base + i] = up;
                        unit_order.data[order_base + partner] = ui;
                    }}
                }}
                __syncthreads();
            }}
        }}
    }}

    // The sort keys are dead: clear the used-color masks where the greedy keeps them.
    const int body_base = s_body_lo;
    const bool shared_masks = {MBW} > 0 && s_body_hi - s_body_lo < {MBW};
    if (shared_masks) {{
        for (int i = t; i < {max(MBW, 1) * WORDS}; i += {B}) s_mask[i] = 0;
    }} else {{
        for (int u = t; u < n_units; u += {B}) {{
            const int ba = unit_body_a.data[world_base + u];
            const int bb = unit_body_b.data[world_base + u];
            for (int word = 0; word < {WORDS}; ++word) {{
                if (ba >= 0) body_used_mask.data[ba * {WORDS} + word] = 0;
                if (bb >= 0) body_used_mask.data[bb * {WORDS} + word] = 0;
            }}
        }}
    }}
    __syncthreads();

    // The serial passes below run on thread 0 over chunks of units that every thread
    // stages in shared memory first: thread 0 then touches no global memory, which on a
    // serial walk would put a dependent global round trip on every unit.
    for (int base = 0; base < n_units; base += {CH}) {{
        const int cnt = min({CH}, n_units - base);
        for (int i = t; i < cnt; i += {B}) {{
            const int u = unit_order.data[order_base + base + i];
            s_u[i] = u;
            s_x[i] = unit_body_a.data[world_base + u];
            s_y[i] = unit_body_b.data[world_base + u];
        }}
        __syncthreads();
        if (t == 0) {{
            // First-fit greedy edge coloring: a unit takes the lowest color neither of its
            // bodies uses yet, so every color is a near-maximal matching.
            if (shared_masks) {{
{greedy_shared}
            }} else {{
{greedy_global}
            }}
        }}
        __syncthreads();
        for (int i = t; i < cnt; i += {B}) unit_color.data[world_base + s_u[i]] = s_z[i];
        __syncthreads();
    }}

    if (t == 0) {{
        // Per-color unit offsets; entry NE-1 receives the unit total.
        int acc = 0;
        for (int c = 0; c < {NE}; ++c) {{
            s_offsets[c] = acc;
            world_color_offsets.data[world * {NE} + c] = acc;
            acc += s_counts[c];
        }}
    }}
    __syncthreads();

    // Stable counting sort by color in sorted unit order, so the serial tail
    // keeps a deterministic sweep order. world_row_order temporarily holds the
    // unit index at each color-ordered position until the slot prefix below.
    for (int base = 0; base < n_units; base += {CH}) {{
        const int cnt = min({CH}, n_units - base);
        for (int i = t; i < cnt; i += {B}) {{
            const int u = unit_order.data[order_base + base + i];
            s_u[i] = u;
            s_x[i] = unit_color.data[world_base + u];
        }}
        __syncthreads();
        if (t == 0) {{
            for (int i = 0; i < cnt; ++i) s_z[i] = s_offsets[s_x[i]]++;
        }}
        __syncthreads();
        for (int i = t; i < cnt; i += {B}) world_row_order.data[world_base + s_z[i]] = s_u[i];
        __syncthreads();
    }}

    // Slot prefix in color order: rows of consecutive units are adjacent, so every
    // color segment is contiguous row memory.
    __shared__ int s_row_acc;
    if (t == 0) s_row_acc = 0;
    __syncthreads();
    for (int base = 0; base < n_units; base += {CH}) {{
        const int cnt = min({CH}, n_units - base);
        for (int i = t; i < cnt; i += {B}) {{
            const int u = world_row_order.data[world_base + base + i];
            s_x[i] = unit_id.data[world_base + u];
            s_y[i] = unit_len.data[world_base + u];
        }}
        __syncthreads();
        if (t == 0) {{
            int row_acc = s_row_acc;
            for (int i = 0; i < cnt; ++i) {{
                s_z[i] = row_acc;
                row_acc += s_y[i];
            }}
            s_row_acc = row_acc;
        }}
        __syncthreads();
        for (int i = t; i < cnt; i += {B}) {{
            world_row_order.data[world_base + base + i] = s_z[i];
            sorted_ids.data[world_base + base + i] = s_x[i];
            item_slot.data[s_x[i]] = s_z[i];
        }}
        __syncthreads();
    }}
    // Large endpoint spans and long dependency chains use the general first-fit
    // pass. They can still reuse its result while all inputs match.
    if (remember) {{
        for (int u = t; u < n_units; u += {B}) {{
            int id = unit_id.data[world_base+u];
            auto& rec = previous.data[header + 1 + id - first_id];
            rec[0] = unit_body_a.data[world_base+u];
            rec[1] = unit_body_b.data[world_base+u];
            rec[2] = unit_color.data[world_base+u];
            rec[3] = item_slot.data[id];
        }}
        if (!t) {{
            previous.data[header][0] = n_units;
            previous.data[header][1] = first_id;
            previous.data[header][2] = unit_len.data[world_base];
        }}
    }}
#endif
"""

    @wp.func_native(snippet)
    def color_constraints_cuda_native(
        tile: int,
        world_count: int,
        world_unit_cursor: wp.array[int],
        unit_id: wp.array[int],
        unit_body_a: wp.array[int],
        unit_body_b: wp.array[int],
        unit_len: wp.array[int],
        body_used_mask: wp.array[int],
        unit_order: wp.array[int],
        unit_color: wp.array[int],
        item_slot: wp.array[int],
        world_row_order: wp.array[int],
        world_color_offsets: wp.array[int],
        sorted_ids: wp.array[int],
        previous: wp.array[wp.vec4i],
    ): ...

    def color_constraints_cuda_template(  # pragma: no cover - compiled by wp.kernel
        world_count: int,
        world_unit_cursor: wp.array[int],
        unit_id: wp.array[int],
        unit_body_a: wp.array[int],
        unit_body_b: wp.array[int],
        unit_len: wp.array[int],
        body_used_mask: wp.array[int],
        unit_order: wp.array[int],
        unit_color: wp.array[int],
        item_slot: wp.array[int],
        world_row_order: wp.array[int],
        world_color_offsets: wp.array[int],
        sorted_ids: wp.array[int],
        previous: wp.array[wp.vec4i],
    ):
        tile, _t = wp.tid()
        color_constraints_cuda_native(
            tile,
            world_count,
            world_unit_cursor,
            unit_id,
            unit_body_a,
            unit_body_b,
            unit_len,
            body_used_mask,
            unit_order,
            unit_color,
            item_slot,
            world_row_order,
            world_color_offsets,
            sorted_ids,
            previous,
        )

    name = f"color_constraints_cuda_{M}_{NE}_bd{B}_os{OS}_mbw{MBW}{'_lf' if longest_first else ''}"
    color_constraints_cuda_template.__name__ = name
    color_constraints_cuda_template.__qualname__ = name
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(
        color_constraints_cuda_template
    )


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __shared__ int warp_totals[32];
    const int lane = thread & 31;
    const int warp = thread >> 5;
    const int warp_count = blockDim.x >> 5;
    const int start = world_element_start.data[world];
    const int end = world_element_start.data[world + 1];
    int slot = world_slot_counter.data[world];
    for (int base = start; base < end; base += blockDim.x) {
        const int i = base + thread;
        int element = -1;
        int count = 0;
        if (i < end) {
            element = world_elements.data[i];
            count = element_row_cursor.data[element];
        }
        int inclusive = count;
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int below = __shfl_up_sync(0xFFFFFFFF, inclusive, offset);
            if (lane >= offset) inclusive += below;
        }
        if (warp_count == 1) {
            // One warp: the shuffle total carries the chunk, with no shared totals or barriers.
            if (i < end) element_row_cursor.data[element] = slot + inclusive - count;
            slot += __shfl_sync(0xFFFFFFFF, inclusive, 31);
            continue;
        }
        if (lane == 31) warp_totals[warp] = inclusive;
        __syncthreads();
        if (warp == 0) {
            int total = lane < warp_count ? warp_totals[lane] : 0;
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int below = __shfl_up_sync(0xFFFFFFFF, total, offset);
                if (lane >= offset) total += below;
            }
            warp_totals[lane] = total;
        }
        __syncthreads();
        const int warp_offset = warp > 0 ? warp_totals[warp - 1] : 0;
        if (i < end) element_row_cursor.data[element] = slot + warp_offset + inclusive - count;
        slot += warp_totals[warp_count - 1];
        // Every thread reads the totals before the next chunk overwrites them.
        __syncthreads();
    }
    if (thread == 0) world_slot_counter.data[world] = slot;
#endif
""")
def _reserve_world_row_slots(
    world: int,
    thread: int,
    world_element_start: wp.array[int],
    world_elements: wp.array[int],
    world_slot_counter: wp.array[int],
    element_row_cursor: wp.array[int],
):
    """Scan one world's element row counts into first slots with one block, a block's width at a time."""


# Its own module: each launch block size compiles this kernel alone, independent of the caller.
@wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)
def reserve_world_row_slots(
    worlds: wp.array[int],
    world_element_start: wp.array[int],
    world_elements: wp.array[int],
    # in/out
    world_slot_counter: wp.array[int],
    element_row_cursor: wp.array[int],
):
    """Turn a COUNT pass's row counts into first slots in world-element order and advance the world counters.

    Launch tiled with one block per entry of ``worlds`` and a multiple of 32 threads, at most 1024 (CUDA only).
    """
    block, thread = wp.tid()
    _reserve_world_row_slots(
        worlds[block], thread, world_element_start, world_elements, world_slot_counter, element_row_cursor
    )


@wp.kernel(enable_backward=False)
def reserve_world_row_slots_serial(
    world_element_start: wp.array[int],
    world_elements: wp.array[int],
    # in/out
    world_slot_counter: wp.array[int],
    element_row_cursor: wp.array[int],
):
    """The one-thread-per-world form of :func:`reserve_world_row_slots`, for CPU."""
    world = wp.tid()
    slot = world_slot_counter[world]
    for i in range(world_element_start[world], world_element_start[world + 1]):
        element = world_elements[i]
        count = element_row_cursor[element]
        element_row_cursor[element] = slot
        slot += count
    world_slot_counter[world] = slot


class WorldRowSchedule:
    """Group fixed elements by world and scan their changing row counts in input order.

    Negative world indices are excluded. Each CUDA launch groups worlds
    needing the same block width. Large worlds scan in chunks of 1024.
    """

    def __init__(self, element_world: np.ndarray, world_count: int, device):
        self.device = wp.get_device(device)
        self.world_count = world_count
        worlds = np.asarray(element_world, dtype=np.int64)
        listed = np.flatnonzero(worlds >= 0)
        elements = listed[np.argsort(worlds[listed], kind="stable")]
        if np.any(worlds >= world_count):
            raise ValueError("Element world index exceeds world count")
        counts = np.bincount(worlds[listed], minlength=world_count)
        self.starts = wp.array(np.concatenate(([0], np.cumsum(counts))), dtype=int, device=device)
        self.elements = wp.array(elements, dtype=int, device=device)
        active = np.flatnonzero(counts)
        widths = np.clip(1 << np.ceil(np.log2(counts[active])).astype(np.int64), 32, 1024)
        self.launches = (
            [(int(width), wp.array(active[widths == width], dtype=int, device=device)) for width in np.unique(widths)]
            if self.device.is_cuda
            else []
        )

    def reserve(self, counters: wp.array, cursor: wp.array) -> None:
        """Replace counts with exclusive offsets and advance per-world counters in place."""
        if self.device.is_cuda:
            for width, worlds in self.launches:
                wp.launch_tiled(
                    reserve_world_row_slots,
                    dim=[len(worlds)],
                    inputs=[worlds, self.starts, self.elements],
                    outputs=[counters, cursor],
                    block_dim=width,
                    device=self.device,
                )
        else:
            wp.launch(
                reserve_world_row_slots_serial,
                dim=self.world_count,
                inputs=[self.starts, self.elements],
                outputs=[counters, cursor],
                device=self.device,
            )
