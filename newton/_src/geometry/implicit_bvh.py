# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Implicit (pointer-free) AABB tree, a GPU alternative to :class:`warp.Bvh`.

The tree is a complete binary heap: node ``1`` is the root, node ``i`` has
children ``2 i`` and ``2 i + 1``, and the ``leaf_base`` leaves are the nodes
``[leaf_base, 2 * leaf_base)`` (they span the two deepest levels). Topology is
implied by the node index, so a build is a sort plus a few launches, a refit is
a single launch, and traversal needs no child pointers.

Leaves are ordered along a Hilbert curve of the item centers. Each subtree is
split where its run of curve keys changes in the highest bit, i.e. at a curve
cell boundary as in an LBVH, as far as the subtree's leaf capacity allows; a
few spare leaf slots give room for such splits. Spare leaves have inverted
bounds and ``last_leaf == -1``, as do subtrees holding only them.

Internal module. Kernels take :attr:`ImplicitBvh.data` and iterate the items
whose boxes overlap a query box with :func:`implicit_bvh_query_aabb` /
:func:`implicit_bvh_query_aabb_next`; lanes that own disjoint subtrees of one
query can walk its hits in parallel with
:func:`implicit_bvh_query_aabb_next_in_subtree`.
"""

from __future__ import annotations

import math

import warp as wp

wp.set_module_options({"enable_backward": False})

_REDUCE_THREADS = 4096
_WARP_LEVELS = 5  # log2 of the warp size

# ---------------------------------------------------------------------------
# CUDA intrinsics
# ---------------------------------------------------------------------------


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__threadfence();
#endif
""")
def _thread_fence():
    """Make this thread's global writes visible before its later writes and atomics."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __float_as_int(value);
#else
int bits;
memcpy(&bits, &value, sizeof(bits));
return bits;
#endif
""")
def _float_bits(value: wp.float32) -> wp.int32:
    """Reinterpret the bits of a float as an int."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __clz(value);
#else
int n = 0;
while (n < 32 && !(value & (0x80000000u >> n))) ++n;
return n;
#endif
""")
def _clz(value: wp.uint32) -> wp.int32:
    """Count leading zero bits."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __shfl_xor_sync(0xffffffffu, value, lane_mask);
#else
return value;
#endif
""")
def _shfl_xor_f(value: wp.float32, lane_mask: wp.int32) -> wp.float32:
    """Exchange a float with lane ``lane ^ lane_mask`` of the warp."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __shfl_xor_sync(0xffffffffu, value, lane_mask);
#else
return value;
#endif
""")
def _shfl_xor_i(value: wp.int32, lane_mask: wp.int32) -> wp.int32:
    """Exchange an int with lane ``lane ^ lane_mask`` of the warp."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __all_sync(0xffffffffu, predicate);
#else
return false;
#endif
""")
def _warp_all(predicate: bool) -> bool:
    """Whether ``predicate`` holds on every lane of the warp; always false on the CPU, which has no warps."""
    ...


# ---------------------------------------------------------------------------
# Tree data
# ---------------------------------------------------------------------------


@wp.struct
class ImplicitBvhNode:
    """One 32-byte node record, so visiting a node touches one memory sector.

    ``max_span`` is the largest leaf AABB edge in the subtree and ``last_leaf``
    the largest leaf slot in the subtree (``-1`` for empty subtrees).
    """

    lower: wp.vec3
    max_span: wp.float32
    upper: wp.vec3
    last_leaf: wp.int32


# Typed 16-byte loads of one half of a node record. Warp reads ``wp.array`` elements
# with scalar loads (its vector types are 4-byte aligned), while node arrays are
# allocated by the tree, so their records are 16-byte aligned and contiguous.
@wp.func_native("""
const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const char*>(nodes.data) + (size_t)node * sizeof(*nodes.data));
#if defined(__CUDA_ARCH__)
const float4 v = __ldg(p + half);
#else
const float4 v = p[half];
#endif
return wp::vec4(v.x, v.y, v.z, v.w);
""")
def _node_half(nodes: wp.array[ImplicitBvhNode], node: wp.int32, half: wp.int32) -> wp.vec4:
    """Half ``half`` of record ``node``: ``(lower, max_span)`` or ``(upper, last_leaf bits)``."""
    ...


@wp.func_native("""
const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const char*>(nodes.data) + (size_t)node * sizeof(*nodes.data));
#if defined(__CUDA_ARCH__)
const float4 v = __ldcg(p + half);
#else
const float4 v = p[half];
#endif
return wp::vec4(v.x, v.y, v.z, v.w);
""")
def _node_half_coherent(nodes: wp.array[ImplicitBvhNode], node: wp.int32, half: wp.int32) -> wp.vec4:
    """:func:`_node_half` past L1, to read records other blocks wrote in the same launch."""
    ...


@wp.struct
class ImplicitBvhData:
    """Kernel-side view of an :class:`ImplicitBvh`."""

    nodes: wp.array[ImplicitBvhNode]
    leaf_item: wp.array[wp.int32]
    leaf_base: wp.int32
    item_count: wp.int32


@wp.func
def _node_load(tree: ImplicitBvhData, node: wp.int32) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.int32]:
    """Return ``(lower, upper, max_span, last_leaf)`` of ``node``."""
    a = _node_half(tree.nodes, node, wp.int32(0))
    b = _node_half(tree.nodes, node, wp.int32(1))
    return wp.vec3(a[0], a[1], a[2]), wp.vec3(b[0], b[1], b[2]), a[3], _float_bits(b[3])


@wp.func
def implicit_bvh_next_subtree(node: wp.int32) -> wp.int32:
    """Return the depth-first successor of ``node``'s subtree (``0`` when done)."""
    # Climb past the trailing right children (trailing one bits) in one step.
    lowest_zero = wp.uint32(node + wp.int32(1)) & ~wp.uint32(node)
    parent = node >> (wp.int32(31) - _clz(lowest_zero))
    return wp.where(parent > wp.int32(0), parent + wp.int32(1), wp.int32(0))


@wp.func
def aabb_disjoint(a_lower: wp.vec3, a_upper: wp.vec3, b_lower: wp.vec3, b_upper: wp.vec3) -> bool:
    """Whether two axis-aligned boxes are separated."""
    return (
        a_lower[0] > b_upper[0]
        or b_lower[0] > a_upper[0]
        or a_lower[1] > b_upper[1]
        or b_lower[1] > a_upper[1]
        or a_lower[2] > b_upper[2]
        or b_lower[2] > a_upper[2]
    )


# ---------------------------------------------------------------------------
# Build kernels
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _reset_bounds(bounds: wp.array[wp.vec3]):
    bounds[0] = wp.vec3(1.0e30, 1.0e30, 1.0e30)
    bounds[1] = wp.vec3(-1.0e30, -1.0e30, -1.0e30)


@wp.kernel(enable_backward=False)
def _center_bounds(lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3], count: int, bounds: wp.array[wp.vec3]):
    i = wp.tid()
    low = wp.vec3(1.0e30, 1.0e30, 1.0e30)
    high = wp.vec3(-1.0e30, -1.0e30, -1.0e30)
    while i < count:
        c = (lowers[i] + uppers[i]) * 0.5
        low = wp.min(low, c)
        high = wp.max(high, c)
        i += _REDUCE_THREADS
    if low[0] <= high[0]:
        wp.atomic_min(bounds, 0, low)
        wp.atomic_max(bounds, 1, high)


@wp.func
def _spread_10(v: wp.uint32) -> wp.uint32:
    v = (v * wp.uint32(0x00010001)) & wp.uint32(0xFF0000FF)
    v = (v * wp.uint32(0x00000101)) & wp.uint32(0x0F00F00F)
    v = (v * wp.uint32(0x00000011)) & wp.uint32(0xC30C30C3)
    v = (v * wp.uint32(0x00000005)) & wp.uint32(0x49249249)
    return v


@wp.func
def _hilbert_30(x: wp.uint32, y: wp.uint32, z: wp.uint32) -> wp.uint32:
    """30-bit 3D Hilbert index of 10-bit coordinates (Skilling's transpose algorithm).

    Consecutive Hilbert cells are face neighbors, so every run of consecutive
    leaves stays spatially compact; a Morton run that crosses a high-level cell
    boundary covers two distant regions instead.
    """
    q = wp.uint32(1) << wp.uint32(9)
    while q > wp.uint32(1):
        p = q - wp.uint32(1)
        if (x & q) != wp.uint32(0):
            x = x ^ p
        if (y & q) != wp.uint32(0):
            x = x ^ p
        else:
            t = (x ^ y) & p
            x = x ^ t
            y = y ^ t
        if (z & q) != wp.uint32(0):
            x = x ^ p
        else:
            t = (x ^ z) & p
            x = x ^ t
            z = z ^ t
        q = q >> wp.uint32(1)
    y = y ^ x
    z = z ^ y
    t = wp.uint32(0)
    q = wp.uint32(1) << wp.uint32(9)
    while q > wp.uint32(1):
        if (z & q) != wp.uint32(0):
            t = t ^ (q - wp.uint32(1))
        q = q >> wp.uint32(1)
    return (_spread_10(x ^ t) << wp.uint32(2)) | (_spread_10(y ^ t) << wp.uint32(1)) | _spread_10(z ^ t)


@wp.kernel(enable_backward=False)
def _hilbert_keys(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    bounds: wp.array[wp.vec3],
    keys: wp.array[wp.int32],
    values: wp.array[wp.int32],
):
    i = wp.tid()
    lo = bounds[0]
    extent = bounds[1] - lo
    # One scale for all axes: normalizing each axis separately would stretch
    # flat scenes (e.g. terrain) and let their thin axis dominate the curve.
    scale = 1023.0 / wp.max(wp.max(extent[0], extent[1]), wp.max(extent[2], 1.0e-30))
    c = (lowers[i] + uppers[i]) * 0.5 - lo
    x = wp.uint32(wp.clamp(c[0] * scale, 0.0, 1023.0))
    y = wp.uint32(wp.clamp(c[1] * scale, 0.0, 1023.0))
    z = wp.uint32(wp.clamp(c[2] * scale, 0.0, 1023.0))
    keys[i] = wp.int32(_hilbert_30(x, y, z))
    values[i] = i


@wp.kernel(enable_backward=False)
def _identity_order(values: wp.array[wp.int32]):
    i = wp.tid()
    values[i] = i


@wp.func
def _overlap(lo: int, hi: int, range_lo: int, range_hi: int) -> int:
    return wp.max(0, wp.min(hi, range_hi) - wp.max(lo, range_lo))


@wp.func
def _subtree_capacity(node: int, leaf_base: int, deep_start: int) -> int:
    """Number of leaves under ``node``.

    Leaves ``[deep_start, 2 leaf_base)`` are on the deepest level and
    ``[leaf_base, deep_start)`` one level up, where ``deep_start`` is the power
    of two ``>= leaf_base``.
    """
    if node >= leaf_base:
        return 1
    shift = _clz(wp.uint32(node)) - _clz(wp.uint32(deep_start))
    return _overlap(node << shift, (node + 1) << shift, deep_start, 2 * leaf_base) + _overlap(
        node << (shift - 1), (node + 1) << (shift - 1), leaf_base, deep_start
    )


@wp.kernel(enable_backward=False)
def _split_level(
    keys: wp.array[wp.int32],
    count: int,
    level_start: int,
    leaf_base: int,
    deep_start: int,
    node_start: wp.array[wp.int32],
):
    """Split the sorted item runs of one tree level.

    Internal node ``n`` holds the items ``[node_start[n], end)``, where ``end``
    is the next node's start on the same level (``count`` for the last). The run
    is split where the highest bit differing between its first and last key
    changes, i.e. at a curve cell boundary, clamped so that both children fit.
    """
    n = level_start + wp.tid()
    a = node_start[n]
    b = count
    if n + 1 < 2 * level_start:
        b = node_start[n + 1]
    m = (a + b) // 2
    if b - a >= 2:
        ka = keys[a]
        kb = keys[b - 1]
        if ka != kb:
            h = 31 - _clz(wp.uint32(ka ^ kb))
            value = (kb >> h) << h
            lo = a
            hi = b - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if keys[mid] < value:
                    lo = mid + 1
                else:
                    hi = mid
            m = lo
    left = _subtree_capacity(2 * n, leaf_base, deep_start)
    right = _subtree_capacity(2 * n + 1, leaf_base, deep_start)
    m = wp.clamp(wp.clamp(m, b - right, a + left), a, b)
    node_start[2 * n] = a
    node_start[2 * n + 1] = m


@wp.func
def _leaf_node(position: int, leaf_base: int, deep_start: int) -> int:
    """Heap index of the leaf at left-to-right ``position`` (deepest level first)."""
    deep_count = 2 * leaf_base - deep_start
    if position < deep_count:
        return deep_start + position
    return leaf_base + position - deep_count


@wp.kernel(enable_backward=False)
def _assign_leaves(
    order: wp.array[wp.int32],
    node_start: wp.array[wp.int32],
    count: int,
    split: int,
    leaf_base: int,
    deep_start: int,
    leaf_item: wp.array[wp.int32],
):
    """Place the sorted items on the leaves: by the split runs, or by rank."""
    position = wp.tid()
    node = _leaf_node(position, leaf_base, deep_start)
    item = wp.int32(-1)
    if split != 0:
        a = node_start[node]
        b = count
        if position + 1 < leaf_base:
            b = node_start[_leaf_node(position + 1, leaf_base, deep_start)]
        if b > a:
            item = order[a]
    elif position < count:
        item = order[position]
    leaf_item[node - leaf_base] = item


@wp.kernel(enable_backward=False)
def _clear_internal(node_ints: wp.array[wp.int32]):
    node_ints[wp.tid() * 8 + 7] = wp.int32(-1)


_ARRIVED = wp.constant(wp.int32(-(1 << 31)))
"""Mark the first child to arrive leaves in its parent's ``last_leaf`` during an update."""


@wp.func
def _climb(nodes: wp.array[ImplicitBvhNode], node_ints: wp.array[wp.int32], node: int):
    """Propagate bounds from a written ``node`` towards the root.

    Of a node's two children, the first to arrive marks the parent (an atomic
    exchange of its ``last_leaf``) and stops; the second computes the parent,
    whose new record replaces the mark, and continues. Children written by
    other blocks are read past L1, and every write is fenced before the next
    arrival.
    """
    _thread_fence()
    node = node >> 1
    while node >= 1:
        if wp.atomic_exch(node_ints, node * 8 + 7, _ARRIVED) != _ARRIVED:
            return
        l0 = _node_half_coherent(nodes, 2 * node, 0)
        l1 = _node_half_coherent(nodes, 2 * node, 1)
        r0 = _node_half_coherent(nodes, 2 * node + 1, 0)
        r1 = _node_half_coherent(nodes, 2 * node + 1, 1)
        record = ImplicitBvhNode()
        record.lower = wp.min(wp.vec3(l0[0], l0[1], l0[2]), wp.vec3(r0[0], r0[1], r0[2]))
        record.max_span = wp.max(l0[3], r0[3])
        record.upper = wp.max(wp.vec3(l1[0], l1[1], l1[2]), wp.vec3(r1[0], r1[1], r1[2]))
        record.last_leaf = wp.max(_float_bits(l1[3]), _float_bits(r1[3]))
        nodes[node] = record
        _thread_fence()
        node = node >> 1


@wp.func
def _make_leaf(lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3], item: wp.int32, slot: wp.int32) -> ImplicitBvhNode:
    record = ImplicitBvhNode()
    record.lower = wp.vec3(1.0e30, 1.0e30, 1.0e30)
    record.upper = wp.vec3(-1.0e30, -1.0e30, -1.0e30)
    record.max_span = wp.float32(-1.0)
    record.last_leaf = -1
    if item >= wp.int32(0):
        record.lower = lowers[item]
        record.upper = uppers[item]
        span = record.upper - record.lower
        record.max_span = wp.max(span[0], wp.max(span[1], span[2]))
        record.last_leaf = slot
    return record


@wp.kernel(enable_backward=False)
def _refit(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    leaf_item: wp.array[wp.int32],
    leaf_base: int,
    deep_start: int,
    nodes: wp.array[ImplicitBvhNode],
    node_ints: wp.array[wp.int32],
):
    """Write the leaves and update all internal nodes in one launch.

    Threads cover the deepest leaves ``[deep_start, 2 leaf_base)`` and then the
    heap range ``[leaf_base & ~31, deep_start)`` holding the leaves one level
    up, both starting at a multiple of 32. A warp of 32 leaves thus owns one
    complete subtree: it reduces the subtree's five lowest levels with register
    shuffles and only its first lane climbs on. Other warps climb per lane.
    """
    t = wp.tid()
    deep_count = 2 * leaf_base - deep_start
    deep_threads = (deep_count + 31) // 32 * 32
    node = deep_start + t
    active = t < deep_count
    if t >= deep_threads:
        node = (leaf_base // 32) * 32 + t - deep_threads
        active = node >= leaf_base and node < deep_start
    record = _make_leaf(lowers, uppers, wp.int32(-1), 0)
    if active:
        record = _make_leaf(lowers, uppers, leaf_item[node - leaf_base], node - leaf_base)
        nodes[node] = record
    if _warp_all(active and deep_start >= 32):
        lane = t & 31
        for k in range(_WARP_LEVELS):
            m = 1 << k
            other_lower = wp.vec3(
                _shfl_xor_f(record.lower[0], m), _shfl_xor_f(record.lower[1], m), _shfl_xor_f(record.lower[2], m)
            )
            other_upper = wp.vec3(
                _shfl_xor_f(record.upper[0], m), _shfl_xor_f(record.upper[1], m), _shfl_xor_f(record.upper[2], m)
            )
            record.lower = wp.min(record.lower, other_lower)
            record.upper = wp.max(record.upper, other_upper)
            record.max_span = wp.max(record.max_span, _shfl_xor_f(record.max_span, m))
            record.last_leaf = wp.max(record.last_leaf, _shfl_xor_i(record.last_leaf, m))
            node = node >> 1
            if (lane & ((m << 1) - 1)) == 0:
                nodes[node] = record
        if lane == 0:
            _climb(nodes, node_ints, node)
    elif active:
        _climb(nodes, node_ints, node)


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------


def _default_slack(item_capacity: int) -> float:
    """Leaf slots per item used when :class:`ImplicitBvh` is given no ``slack``.

    Spare slots let subtrees split at curve cell boundaries, which matters most
    for small and medium trees (1.75 up to 2^17 items); large trees gain little
    and taper to 1.15 at 2^20 items, about the memory of a ``wp.Bvh``.
    """
    lo, hi = 1 << 17, 1 << 20
    f = min(max(math.log(max(item_capacity, 1) / lo) / math.log(hi / lo), 0.0), 1.0)
    return 1.75 + f * (1.15 - 1.75)


class ImplicitBvh:
    """Bounding volume hierarchy over the boxes ``[lowers[i], uppers[i]]``, built on the GPU.

    :meth:`build` and :meth:`refit` only launch kernels on preallocated
    buffers, so they can be recorded in a CUDA graph. Rebuilding every step is
    cheap; :meth:`refit` keeps the leaf layout of the last build and only
    updates bounds. Pass :attr:`data` to kernels calling the
    ``implicit_bvh_query_*`` functions; items are box indices.

    Args:
        item_capacity: Largest item count passed to :meth:`build`.
        device: Device to allocate on.
        slack: Leaf slots per item; ``None`` chooses a value that favors query
            speed for small trees and memory for large ones.
        power_of_two: Round the leaf slots up to a power of two, which keeps all
            leaves on one level (leaf ``slot`` is then left-to-right position ``slot``).
    """

    def __init__(
        self,
        item_capacity: int,
        *,
        device: wp.DeviceLike = None,
        slack: float | None = None,
        power_of_two: bool = False,
    ) -> None:
        if item_capacity < 1:
            raise ValueError("item_capacity must be positive")
        slack = _default_slack(item_capacity) if slack is None else slack
        if slack < 1.0:
            raise ValueError("slack must be at least 1")
        self.device = wp.get_device(device)
        self.item_capacity = int(item_capacity)
        slots = max(2, math.ceil(self.item_capacity * slack))
        if power_of_two:
            slots = 1 << (slots - 1).bit_length()
        self.leaf_base = slots
        """Number of leaf slots; leaf ``slot`` is node ``leaf_base + slot``."""
        self.deep_start = 1 << (self.leaf_base - 1).bit_length()
        """First node of the deepest level; leaves ``[leaf_base, deep_start)`` are one level up."""
        self._depth = self.deep_start.bit_length() - 1
        self.item_count = 0
        """Item count of the last :meth:`build`."""
        self.nodes = wp.empty(2 * self.leaf_base, dtype=ImplicitBvhNode, device=self.device)
        self.leaf_item = wp.empty(self.leaf_base, dtype=wp.int32, device=self.device)
        self.bounds = wp.empty(2, dtype=wp.vec3, device=self.device)
        # The build scratch (sort keys and order, twice the item count each, and
        # the item run start of every node) occupies at most the first
        # ``3 leaf_base / 4`` internal records, which are only written after the
        # scratch is consumed; the leaf records start at ``leaf_base``.
        self._node_ints = wp.array(ptr=self.nodes.ptr, dtype=wp.int32, shape=(16 * self.leaf_base,), device=self.device)
        self._keys = self._node_ints[: 2 * self.item_capacity]
        self._order = self._node_ints[2 * self.item_capacity : 4 * self.item_capacity]
        self._node_start = self._node_ints[4 * self.item_capacity : 4 * self.item_capacity + 2 * self.leaf_base]
        self.data = ImplicitBvhData()
        """Kernel-side view to pass to kernels using the tree's query functions."""
        self.data.nodes = self.nodes
        self.data.leaf_item = self.leaf_item
        self.data.leaf_base = self.leaf_base
        self.data.item_count = 0
        self._clear_marks()

    @classmethod
    def from_boxes(
        cls, lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3], *, device: wp.DeviceLike = None
    ) -> ImplicitBvh:
        """Build a tree over the boxes ``[lowers[i], uppers[i]]`` with default settings."""
        tree = cls(max(len(lowers), 1), device=device if device is not None else lowers.device)
        tree.build(lowers, uppers)
        return tree

    @property
    def memory_bytes(self) -> int:
        """Bytes of device memory held by the tree, including build scratch."""
        return self.nodes.capacity + self.leaf_item.capacity + self.bounds.capacity

    def build(
        self,
        lowers: wp.array[wp.vec3],
        uppers: wp.array[wp.vec3],
        count: int | None = None,
        sort: bool = True,
    ) -> None:
        """Rebuild the tree over the first ``count`` boxes.

        Args:
            lowers: Lower box corners.
            uppers: Upper box corners.
            count: Number of items, at most ``item_capacity``; defaults to ``len(lowers)``.
            sort: Order the leaves along a Hilbert curve of the box centers. Without
                sorting the leaves keep the input order and are split by count,
                which only suits input that is already spatially coherent.
        """
        count = len(lowers) if count is None else int(count)
        if count > self.item_capacity:
            raise ValueError(f"count {count} exceeds item_capacity {self.item_capacity}")
        self.item_count = count
        self.data.item_count = count
        launch = {"device": self.device, "record_tape": False}
        sort = sort and count > 0
        if sort:
            wp.launch(_reset_bounds, dim=1, inputs=[self.bounds], **launch)
            wp.launch(
                _center_bounds, dim=min(count, _REDUCE_THREADS), inputs=[lowers, uppers, count, self.bounds], **launch
            )
            wp.launch(_hilbert_keys, dim=count, inputs=[lowers, uppers, self.bounds, self._keys, self._order], **launch)
            wp.utils.radix_sort_pairs(self._keys, self._order, count)
        elif count > 0:
            wp.launch(_identity_order, dim=count, inputs=[self._order], **launch)
        if sort:
            self._node_start[0:2].zero_()
            for level in range(self._depth):
                internal = min(2 << level, self.leaf_base) - (1 << level)
                if internal > 0:
                    wp.launch(
                        _split_level,
                        dim=internal,
                        inputs=[self._keys, count, 1 << level, self.leaf_base, self.deep_start, self._node_start],
                        **launch,
                    )
        wp.launch(
            _assign_leaves,
            dim=self.leaf_base,
            inputs=[self._order, self._node_start, count, int(sort), self.leaf_base, self.deep_start, self.leaf_item],
            **launch,
        )
        self._clear_marks()
        self.refit(lowers, uppers)

    def refit(self, lowers: wp.array[wp.vec3], uppers: wp.array[wp.vec3]) -> None:
        """Recompute all node bounds from moved boxes, keeping the leaf layout of the last build."""
        deep_threads = (2 * self.leaf_base - self.deep_start + 31) // 32 * 32
        shallow_threads = (self.deep_start - self.leaf_base // 32 * 32 + 31) // 32 * 32
        wp.launch(
            _refit,
            dim=deep_threads + shallow_threads,
            inputs=[
                lowers,
                uppers,
                self.leaf_item,
                self.leaf_base,
                self.deep_start,
                self.nodes,
                self._node_ints,
            ],
            device=self.device,
            record_tape=False,
        )

    def _clear_marks(self) -> None:
        """Reset the internal records' ``last_leaf``, which updates use as arrival marks."""
        wp.launch(_clear_internal, dim=self.leaf_base, inputs=[self._node_ints], device=self.device, record_tape=False)


# ---------------------------------------------------------------------------
# AABB overlap iterator
# ---------------------------------------------------------------------------


@wp.struct
class ImplicitBvhAabbQuery:
    """State of an AABB-overlap query; ``item`` is the current hit or ``-1``."""

    lower: wp.vec3
    upper: wp.vec3
    node: wp.int32
    item: wp.int32


@wp.func
def implicit_bvh_query_aabb_next(tree: ImplicitBvhData, query: ImplicitBvhAabbQuery) -> ImplicitBvhAabbQuery:
    """Advance ``query`` to its next overlapping item (``item == -1`` when exhausted)."""
    node = query.node
    item = wp.int32(-1)
    while node != wp.int32(0) and item < wp.int32(0):
        lower, upper, _span, _last = _node_load(tree, node)
        if aabb_disjoint(lower, upper, query.lower, query.upper):
            node = implicit_bvh_next_subtree(node)
        elif node < tree.leaf_base:
            node = node * wp.int32(2)
        else:
            item = tree.leaf_item[node - tree.leaf_base]
            node = implicit_bvh_next_subtree(node)
    result = query
    result.node = node
    result.item = item
    return result


@wp.func
def implicit_bvh_node_overlaps(tree: ImplicitBvhData, node: wp.int32, lower: wp.vec3, upper: wp.vec3) -> bool:
    """Whether the box of ``node`` (children of ``n`` are ``2n`` and ``2n + 1``) overlaps ``[lower, upper]``."""
    node_lower, node_upper, _span, _last = _node_load(tree, node)
    return not aabb_disjoint(node_lower, node_upper, lower, upper)


@wp.func
def implicit_bvh_query_aabb_next_in_subtree(
    tree: ImplicitBvhData, query: ImplicitBvhAabbQuery, root: wp.int32
) -> ImplicitBvhAabbQuery:
    """Advance ``query`` to its next overlapping item inside the subtree of ``root``.

    Start with ``query.node = root``. Lanes that own disjoint subtrees of one query
    thereby walk its hits in parallel.
    """
    node = query.node
    item = wp.int32(-1)
    root_depth = wp.int32(31) - _clz(wp.uint32(root))
    while node != wp.int32(0) and item < wp.int32(0):
        lower, upper, _span, _last = _node_load(tree, node)
        overlaps = not aabb_disjoint(lower, upper, query.lower, query.upper)
        if overlaps and node < tree.leaf_base:
            node = node * wp.int32(2)
        else:
            if overlaps:
                item = tree.leaf_item[node - tree.leaf_base]
            node = implicit_bvh_next_subtree(node)
            if node != wp.int32(0):
                shift = wp.int32(31) - _clz(wp.uint32(node)) - root_depth
                if shift < wp.int32(0):
                    node = wp.int32(0)
                elif (node >> shift) != root:
                    node = wp.int32(0)
    result = query
    result.node = node
    result.item = item
    return result


@wp.func
def implicit_bvh_query_aabb(tree: ImplicitBvhData, lower: wp.vec3, upper: wp.vec3) -> ImplicitBvhAabbQuery:
    """Start an AABB-overlap query positioned on the first hit (``item == -1`` if none).

    Iterate with::

        q = implicit_bvh_query_aabb(tree, lower, upper)
        while q.item >= 0:
            ...  # q.item overlaps [lower, upper]
            q = implicit_bvh_query_aabb_next(tree, q)
    """
    query = ImplicitBvhAabbQuery()
    query.lower = lower
    query.upper = upper
    query.node = wp.where(tree.item_count > wp.int32(0), wp.int32(1), wp.int32(0))
    query.item = wp.int32(-1)
    return implicit_bvh_query_aabb_next(tree, query)
