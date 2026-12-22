# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Broad phase on an implicit (pointer-free) bounding volume hierarchy.

Every launch rebuilds a complete binary tree over the colliding shapes: node
``1`` is the root, node ``i`` has children ``2 i`` and ``2 i + 1``, and leaf
slot ``s`` is node ``leaf_base + s``. Building sorts Morton codes and reduces
leaf bounds up the tree. Traversal needs no child pointers.

Leaves are sorted by world first, so each world owns a contiguous run of leaf
slots and global shapes (world ``-1``) the run starting at slot 0. A node's
slots follow from its index, which lets a query skip every subtree outside the
query's own world and the global run without loading it: replicated worlds at
the same location cost no more than distant ones.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import warp as wp

from ..core.types import Devicelike
from .broad_phase_common import build_exclusion_offsets, exclusion_range, test_group_pair
from .broad_phase_sap import _process_single_sap_pair
from .flags import ShapeFlags
from .utils import _INFINITE_PLANE_EXTENT, WARP_DETERMINISM_OFF

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})

# Query lanes loop over (leaf, level) work items.
_QUERY_MAX_THREADS = 1 << 21
# Lanes of the center bounds reduction.
_BOUNDS_THREADS = 4096
# Morton bits per axis; leaves sort by world, then by these 30 bits.
_AXIS_BITS = 10


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__threadfence();
#endif
""")
def _thread_fence(): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __float_as_int(value);
#else
int bits;
memcpy(&bits, &value, sizeof(bits));
return bits;
#endif
""")
def _float_bits(value: wp.float32) -> wp.int32: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __clz(value);
#else
int n = 0;
while (n < 32 && !(value & (0x80000000u >> n))) ++n;
return n;
#endif
""")
def _clz(value: wp.uint32) -> wp.int32: ...


@wp.struct
class _TreeNode:
    """A 32-byte node record, so visiting a node reads two 16-byte vectors of one memory sector.

    ``max_span`` is the largest leaf box edge in the subtree and ``last_leaf``
    its largest leaf slot (``-1`` when empty); they decide which leaf of an
    overlapping pair reports it.
    """

    lower: wp.vec3
    max_span: wp.float32
    upper: wp.vec3
    last_leaf: wp.int32


# Warp loads struct fields one scalar at a time; node records are 16-byte aligned, so load halves as float4.
# ``coherent`` reads past L1, for records that other blocks wrote in the same launch.
@wp.func_native("""
const float4* p = reinterpret_cast<const float4*>(reinterpret_cast<const char*>(nodes.data) + (size_t)node * sizeof(*nodes.data)) + half;
#if defined(__CUDA_ARCH__)
const float4 v = coherent ? __ldcg(p) : __ldg(p);
#else
const float4 v = *p;
#endif
return wp::vec4(v.x, v.y, v.z, v.w);
""")
def _node_half(nodes: wp.array[_TreeNode], node: wp.int32, half: wp.int32, coherent: bool) -> wp.vec4: ...


@wp.func
def _node_load(nodes: wp.array[_TreeNode], node: wp.int32) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.int32]:
    """Return ``(lower, upper, max_span, last_leaf)`` of ``node``."""
    a = _node_half(nodes, node, wp.int32(0), False)
    b = _node_half(nodes, node, wp.int32(1), False)
    return wp.vec3(a[0], a[1], a[2]), wp.vec3(b[0], b[1], b[2]), a[3], _float_bits(b[3])


@wp.func
def _next_subtree(node: wp.int32) -> wp.int32:
    """Return the depth-first successor of ``node``'s subtree (``0`` when done)."""
    # Climb past the trailing right children (trailing one bits) in one step.
    lowest_zero = wp.uint32(node + wp.int32(1)) & ~wp.uint32(node)
    parent = node >> (wp.int32(31) - _clz(lowest_zero))
    return wp.where(parent > wp.int32(0), parent + wp.int32(1), wp.int32(0))


@wp.func
def _disjoint(a_lower: wp.vec3, a_upper: wp.vec3, b_lower: wp.vec3, b_upper: wp.vec3) -> bool:
    return (
        a_lower[0] > b_upper[0]
        or b_lower[0] > a_upper[0]
        or a_lower[1] > b_upper[1]
        or b_lower[1] > a_upper[1]
        or a_lower[2] > b_upper[2]
        or b_lower[2] > a_upper[2]
    )


@wp.func
def _spread_bits(v: wp.uint64) -> wp.uint64:
    """Insert two zero bits after each of the low 21 bits of ``v``."""
    v = (v | (v << wp.uint64(32))) & wp.uint64(0x001F00000000FFFF)
    v = (v | (v << wp.uint64(16))) & wp.uint64(0x001F0000FF0000FF)
    v = (v | (v << wp.uint64(8))) & wp.uint64(0x100F00F00F00F00F)
    v = (v | (v << wp.uint64(4))) & wp.uint64(0x10C30C30C30C30C3)
    return (v | (v << wp.uint64(2))) & wp.uint64(0x1249249249249249)


@wp.func
def _center(shape: int, lower: wp.array[wp.vec3], upper: wp.array[wp.vec3], displacement: wp.array[wp.vec3]):
    center = (lower[shape] + upper[shape]) * 0.5
    if displacement.shape[0] > 0:
        center += displacement[shape] * 0.5
    return center


@wp.kernel
def _center_bounds(
    shape_index: wp.array[wp.int32],
    active_count: int,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    bounds: wp.array[wp.vec3],
):
    """Reduce ``bounds`` to ``(min center, -max center)``; both start at a large value."""
    low = wp.vec3(1.0e30)
    neg_high = wp.vec3(1.0e30)
    for i in range(wp.tid(), shape_index.shape[0], _BOUNDS_THREADS):
        shape = shape_index[i]
        if shape >= active_count:
            continue
        # Plane half-space AABBs are finite in the pipeline. Their centroids
        # can still collapse nearby shapes into a single Morton cell.
        if wp.max(upper[shape] - lower[shape]) >= _INFINITE_PLANE_EXTENT:
            continue
        center = _center(shape, lower, upper, displacement)
        if wp.max(wp.abs(center)) < 1.0e18:
            low = wp.min(low, center)
            neg_high = wp.min(neg_high, -center)
    wp.atomic_min(bounds, 0, low)
    wp.atomic_min(bounds, 1, neg_high)


@wp.func
def _quantize(x: float, low: float, scale: float) -> wp.uint64:
    cells = float(1 << _AXIS_BITS)
    return wp.uint64(wp.int32(wp.clamp(wp.floor((x - low) * scale), 0.0, cells - 1.0)))


@wp.kernel
def _morton_keys(
    shape_index: wp.array[wp.int32],
    shape_run: wp.array[wp.int32],
    active_count: int,
    collision_group: wp.array[wp.int32],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    bounds: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    values: wp.array[wp.int32],
):
    i = wp.tid()
    shape = shape_index[i]
    code = wp.uint64(0)
    # An invalid sweep can pass every separating-axis comparison and flood
    # the mesh midphase. Keep its world slot empty, as for inactive shapes.
    values[i] = -1
    # Group zero cannot produce a pair. Keep the world slot but leave the
    # leaf empty so dormant templates contribute no subtrees to traverse.
    if shape < active_count and collision_group[shape] != 0:
        center = _center(shape, lower, upper, displacement)
        valid = wp.isfinite(center)
        if valid:
            values[i] = shape
        low = bounds[0]
        extent = wp.max(-bounds[1] - low)
        # With no spatial extent, sort by world alone.
        if valid and extent > 0.0:
            scale = float(1 << _AXIS_BITS) / wp.max(extent, 1.0e-6)
            code = (
                (_spread_bits(_quantize(center[0], low[0], scale)) << wp.uint64(2))
                | (_spread_bits(_quantize(center[1], low[1], scale)) << wp.uint64(1))
                | _spread_bits(_quantize(center[2], low[2], scale))
            )
    # Inactive shapes retain their slots in the world run without reading an AABB.
    keys[i] = (wp.uint64(shape_run[shape]) << wp.uint64(3 * _AXIS_BITS)) | code


@wp.func
def _leaf_bounds(
    shape: int,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gap: wp.array[float],
    displacement: wp.array[wp.vec3],
) -> tuple[wp.vec3, wp.vec3]:
    """Return a box containing every overlap the exact pair test accepts for ``shape``."""
    margin = float(0.0)
    if gap.shape[0] > 0:
        margin = gap[shape]
    shift = wp.vec3(0.0)
    if displacement.shape[0] > 0:
        shift = displacement[shape]
    expand = wp.vec3(margin)
    low = wp.min(lower[shape], lower[shape] + shift) - expand
    high = wp.max(upper[shape], upper[shape] + shift) + expand
    # The exact test adds both gaps before comparing, which rounds differently at large coordinates.
    # Widen by a few ulps of the coordinate scale; the exact test still decides every pair.
    rounding = wp.max(wp.abs(low), wp.abs(high)) * 4.76837158e-7 + wp.vec3(1.0e-6)
    return low - rounding, high + rounding


@wp.kernel
def _write_leaves(
    sorted_values: wp.array[wp.int32],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gap: wp.array[float],
    displacement: wp.array[wp.vec3],
    leaf_count: int,
    nodes: wp.array[_TreeNode],
    leaf_shape: wp.array[wp.int32],
):
    slot = wp.tid()
    leaf_base = leaf_shape.shape[0]
    record = _TreeNode()
    # Unused slots hold an inverted box, which overlaps nothing.
    record.lower = wp.vec3(1.0e30)
    record.upper = wp.vec3(-1.0e30)
    record.max_span = -1.0
    record.last_leaf = -1
    shape = wp.int32(-1)
    if slot < leaf_count:
        shape = sorted_values[slot]
    if shape >= 0:
        low, high = _leaf_bounds(shape, lower, upper, gap, displacement)
        record.lower = low
        record.upper = high
        span = high - low
        record.max_span = wp.max(span[0], wp.max(span[1], span[2]))
        record.last_leaf = slot
    leaf_shape[slot] = shape
    nodes[leaf_base + slot] = record


@wp.kernel
def _update_internal(nodes: wp.array[_TreeNode], arrived: wp.array[wp.int32]):
    """Propagate leaf bounds to the root in one launch.

    Of a node's two children, the first to arrive marks the parent and stops;
    the second clears the mark, computes the parent, and climbs on. Children
    written by other blocks are read past L1 after a fence.
    """
    node = (arrived.shape[0] + wp.tid()) >> 1
    _thread_fence()
    while node >= 1:
        if wp.atomic_exch(arrived, node, 1) == 0:
            return
        arrived[node] = 0
        l0 = _node_half(nodes, 2 * node, 0, True)
        l1 = _node_half(nodes, 2 * node, 1, True)
        r0 = _node_half(nodes, 2 * node + 1, 0, True)
        r1 = _node_half(nodes, 2 * node + 1, 1, True)
        record = _TreeNode()
        record.lower = wp.min(wp.vec3(l0[0], l0[1], l0[2]), wp.vec3(r0[0], r0[1], r0[2]))
        record.max_span = wp.max(l0[3], r0[3])
        record.upper = wp.max(wp.vec3(l1[0], l1[1], l1[2]), wp.vec3(r1[0], r1[1], r1[2]))
        record.last_leaf = wp.max(_float_bits(l1[3]), _float_bits(r1[3]))
        nodes[node] = record
        _thread_fence()
        node = node >> 1


@cache
def _make_query(multiple_worlds: bool, indexed: bool):
    """Remove world clipping and exclusion indexing when the topology doesn't need them."""

    @wp.kernel(module="unique", enable_backward=False, module_options=WARP_DETERMINISM_OFF)
    def _query(
        nodes: wp.array[_TreeNode],
        leaf_shape: wp.array[wp.int32],
        leaf_count: int,
        depth: int,
        world_start: wp.array[wp.int32],
        thread_count: int,
        shape_lower: wp.array[wp.vec3],
        shape_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_displacement: wp.array[wp.vec3],
        collision_group: wp.array[int],
        shape_run: wp.array[wp.int32],
        filter_pairs: wp.array[wp.vec2i],
        num_filter_pairs: int,
        exclusion_offsets: wp.array[int],
        shape_body: wp.array[int],
        body_flags: wp.array[int],
        include_static_kinematic_pairs: bool,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        max_candidate_pair: int,
    ):
        """Report every overlapping pair once.

        The sibling subtrees along a leaf's path to the root hold every other leaf
        exactly once, so each (leaf, level) work item walks one of them; lanes of a
        warp share a level and walk neighboring subtrees. The leaf with the
        smaller span reports a pair, breaking ties by leaf index. With multiple
        worlds, only local leaves report pairs with global shapes.
        """
        leaf_base = leaf_shape.shape[0]
        for work in range(wp.tid(), leaf_count * depth, thread_count):
            level = work // leaf_count
            leaf = work - level * leaf_count
            shape1 = leaf_shape[leaf]
            if shape1 < 0:
                continue
            if wp.static(multiple_worlds):
                run = shape_run[shape1]
                own_begin = world_start[run]
                own_end = world_start[run + 1]
                global_end = wp.where(run > 0, world_start[1], 0)
            node = ((leaf_base + leaf) >> level) ^ 1
            stop = _next_subtree(node)
            loaded = bool(False)
            query_lower = wp.vec3(0.0)
            query_upper = wp.vec3(0.0)
            query_span = float(0.0)
            while node != stop:
                if wp.static(multiple_worlds):
                    height = depth - (31 - _clz(wp.uint32(node)))
                    first = (node << height) - leaf_base
                    end = first + (1 << height)
                    internal = height > 0
                    in_global = first < global_end
                    if not in_global and (end <= own_begin or first >= own_end):
                        node = _next_subtree(node)
                        continue
                else:
                    internal = node < leaf_base
                    in_global = False
                if not loaded:
                    query_lower, query_upper, query_span, _last = _node_load(nodes, leaf_base + leaf)
                    loaded = True
                lower, upper, max_span, last_leaf = _node_load(nodes, node)
                if (
                    last_leaf < 0
                    or _disjoint(lower, upper, query_lower, query_upper)
                    or (not in_global and (max_span < query_span or (max_span == query_span and last_leaf <= leaf)))
                ):
                    node = _next_subtree(node)
                elif internal:
                    node = 2 * node
                else:
                    shape2 = leaf_shape[node - leaf_base]
                    if test_group_pair(collision_group[shape1], collision_group[shape2]):
                        pair = wp.vec2i(wp.min(shape1, shape2), wp.max(shape1, shape2))
                        relevant = filter_pairs
                        count = num_filter_pairs
                        if wp.static(indexed):
                            low, high = exclusion_range(pair[0], filter_pairs, num_filter_pairs, exclusion_offsets)
                            count = high - low
                            if count > 0:
                                relevant = filter_pairs[low:high]
                        _process_single_sap_pair(
                            pair,
                            shape_lower,
                            shape_upper,
                            shape_gap,
                            shape_displacement,
                            candidate_pair,
                            candidate_pair_count,
                            max_candidate_pair,
                            relevant,
                            count,
                            shape_body,
                            body_flags,
                            include_static_kinematic_pairs,
                        )
                    node = _next_subtree(node)

    return _query


class _BroadPhaseImplicitTree:
    """Bounding volume hierarchy broad phase, rebuilt on every launch.

    Uses the same pair filters as :class:`BroadPhaseSAP`. For swept AABBs, the
    tree uses the full displacement and can yield extra candidates when SAP
    caps displacement along its sort axis. Three-axis pruning can improve
    performance in large worlds where many boxes share intervals on the SAP
    sweep axis, such as piles or scenes spread over a plane. A launch uses
    preallocated tree buffers and can be captured in a CUDA graph.

    .. experimental::
    """

    def __init__(
        self,
        shape_world: wp.array[wp.int32] | np.ndarray,
        shape_flags: wp.array[wp.int32] | np.ndarray | None = None,
        *,
        excluded: np.ndarray | None = None,
        device: Devicelike | None = None,
    ) -> None:
        """Allocate the tree for the colliding shapes.

        Args:
            shape_world: World index of each shape; ``-1`` marks global shapes that collide with every world.
            shape_flags: Optional shape flags; only shapes with
                :attr:`~newton.ShapeFlags.COLLIDE_SHAPES` enter the tree.
            excluded: Canonical sorted shape pairs used to accelerate the exclusion search.
            device: Device to allocate on. Defaults to the device of ``shape_world``, or the CPU for NumPy input.
        """
        if isinstance(shape_world, wp.array):
            world_np = shape_world.numpy()
            if device is None:
                device = shape_world.device
        else:
            world_np = np.asarray(shape_world)
            if device is None:
                device = "cpu"
        if np.any(world_np < -1):
            raise ValueError("shape_world IDs must be -1 or non-negative")
        if shape_flags is None:
            shapes = np.arange(len(world_np), dtype=np.int32)
        else:
            flags_np = shape_flags.numpy() if isinstance(shape_flags, wp.array) else np.asarray(shape_flags)
            if len(flags_np) != len(world_np):
                raise ValueError("shape_flags and shape_world must have the same length")
            shapes = np.flatnonzero(flags_np & ShapeFlags.COLLIDE_SHAPES).astype(np.int32)

        self.exclusion_offsets = build_exclusion_offsets(excluded, len(world_np), device)
        # Reserve run zero for global shapes, even when there are none.
        worlds, runs, counts = np.unique(world_np[shapes], return_inverse=True, return_counts=True)
        if len(worlds) == 0 or worlds[0] != -1:
            runs += 1
            counts = np.insert(counts, 0, 0)
        shape_run = np.zeros(len(world_np), dtype=np.int32)
        shape_run[shapes] = runs
        world_start = np.zeros(len(counts) + 1, dtype=np.int32)
        np.cumsum(counts, out=world_start[1:])
        self.world_index_map = wp.array(shapes, dtype=wp.int32, device=device)
        """Indices of colliding shapes in the topology selected at construction."""
        self._shape_run = wp.array(shape_run, dtype=wp.int32, device=device)
        self._world_start = wp.array(world_start, dtype=wp.int32, device=device)
        # With at most one local world, all leaves can interact across runs.
        self._query = _make_query(len(counts) > 2, self.exclusion_offsets is not None)
        self._key_bits = 3 * _AXIS_BITS + (len(counts) - 1).bit_length()
        self._leaf_count = len(shapes)
        # All leaves on one level, so the subtree of a node of height h spans 2**h slots.
        self._leaf_base = max(2, 1 << (self._leaf_count - 1).bit_length())
        self._depth = self._leaf_base.bit_length() - 1
        self._query_threads = max(1, min(self._leaf_count * self._depth, _QUERY_MAX_THREADS))
        self._nodes = wp.empty(2 * self._leaf_base, dtype=_TreeNode, device=device)
        self._leaf_shape = wp.empty(self._leaf_base, dtype=wp.int32, device=device)
        self._arrived = wp.zeros(self._leaf_base, dtype=wp.int32, device=device)
        self._bounds = wp.empty(2, dtype=wp.vec3, device=device)
        self._keys = wp.empty(2 * self._leaf_count, dtype=wp.uint64, device=device)
        self._values = wp.empty(2 * self._leaf_count, dtype=wp.int32, device=device)

    def launch(
        self,
        shape_lower: wp.array[wp.vec3],
        shape_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float] | None,
        shape_collision_group: wp.array[int],
        shape_count: int,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        *,
        device: Devicelike | None = None,
        filter_pairs: wp.array[wp.vec2i] | None = None,
        num_filter_pairs: int | None = None,
        skip_count_zero: bool = False,
        shape_body: wp.array[int] | None = None,
        body_flags: wp.array[int] | None = None,
        include_static_kinematic_pairs: bool = True,
        shape_displacement: wp.array[wp.vec3] | None = None,
    ) -> None:
        """Rebuild the tree and write the candidate pairs.

        World IDs and shape flags come from the constructor. Recreate the tree
        if either changes.

        Args:
            shape_lower: Lower bound of each shape's AABB [m].
            shape_upper: Upper bound of each shape's AABB [m].
            shape_gap: Optional per-shape gap added to the AABBs [m]; ``None`` for pre-expanded AABBs.
            shape_collision_group: Collision group of each shape.
            shape_count: Number of active shapes, starting at index zero. Fewer than two skips the launch.
            candidate_pair: Output shape pairs, each ``(lower index, higher index)``.
            candidate_pair_count: Single-element output with the number of pairs found, which may
                exceed the capacity of ``candidate_pair``.
            device: Device to launch on. Defaults to the device of ``shape_lower``.
            filter_pairs: Optional sorted shape pairs to exclude.
            num_filter_pairs: Number of valid entries in ``filter_pairs``; defaults to its length.
            skip_count_zero: Whether the caller already zeroed ``candidate_pair_count``.
            shape_body: Optional body of each shape, for same-body and immovable-pair filtering.
            body_flags: Optional body flags, to identify kinematic bodies.
            include_static_kinematic_pairs: Whether to keep static-kinematic and kinematic-kinematic pairs.
            shape_displacement: Optional displacement of each shape over the collision-update interval,
                for swept-AABB tests [m].
        """
        if device is None:
            device = shape_lower.device
        if not skip_count_zero:
            candidate_pair_count.zero_()
        active_limit = min(self._shape_run.shape[0], shape_lower.shape[0], shape_upper.shape[0])
        if not 0 <= shape_count <= active_limit:
            raise ValueError(f"shape_count must be in [0, {active_limit}], got {shape_count}")
        if shape_count < 2 or self._leaf_count < 2:
            return
        if shape_displacement is not None and shape_displacement.shape[0] != shape_lower.shape[0]:
            raise ValueError(
                "shape_displacement length must match the shape bounds "
                f"({shape_lower.shape[0]}), got {shape_displacement.shape[0]}"
            )
        if filter_pairs is None or filter_pairs.shape[0] == 0:
            filter_pairs, num_filter_pairs = None, 0
        elif num_filter_pairs is None:
            num_filter_pairs = filter_pairs.shape[0]
        launch = {"device": device, "record_tape": False}
        self._bounds.fill_(wp.vec3(1.0e30))
        wp.launch(
            _center_bounds,
            dim=_BOUNDS_THREADS,
            inputs=[self.world_index_map, shape_count, shape_lower, shape_upper, shape_displacement, self._bounds],
            **launch,
        )
        wp.launch(
            _morton_keys,
            dim=self._leaf_count,
            inputs=[
                self.world_index_map,
                self._shape_run,
                shape_count,
                shape_collision_group,
                shape_lower,
                shape_upper,
                shape_displacement,
                self._bounds,
                self._keys,
                self._values,
            ],
            **launch,
        )
        wp.utils.radix_sort_pairs(self._keys, self._values, self._leaf_count, end_bit=self._key_bits)
        wp.launch(
            _write_leaves,
            dim=self._leaf_base,
            inputs=[
                self._values,
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                self._leaf_count,
                self._nodes,
                self._leaf_shape,
            ],
            **launch,
        )
        wp.launch(_update_internal, dim=self._leaf_base, inputs=[self._nodes, self._arrived], **launch)
        wp.launch(
            self._query,
            dim=self._query_threads,
            inputs=[
                self._nodes,
                self._leaf_shape,
                self._leaf_count,
                self._depth,
                self._world_start,
                self._query_threads,
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                shape_collision_group,
                self._shape_run,
                filter_pairs,
                num_filter_pairs,
                self.exclusion_offsets,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                candidate_pair,
                candidate_pair_count,
                candidate_pair.shape[0],
            ],
            **launch,
        )
