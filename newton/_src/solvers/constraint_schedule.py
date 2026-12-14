# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stable schedules for fixed topology and dynamic pairs of writable resources."""

from collections.abc import Iterable
from functools import cache

import warp as wp

from ..geometry.utils import WARP_DETERMINISM_OFF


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


def wide_color_blocks(items: int, *, block_size: int, parallel_colors: int) -> tuple[int, ...]:
    """Launch a bounded grid per wide color and retain one block for the ordered tail."""
    if items <= block_size or block_size <= 0 or parallel_colors < 0:
        raise ValueError("Expected multiple blocks and a nonnegative color count")
    blocks = min(512, (items + block_size - 1) // block_size)
    return (blocks,) * parallel_colors + (1,)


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
