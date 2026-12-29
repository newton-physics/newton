# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sweep and Prune (SAP) broad phase collision detection.

Provides O(N log N) broad phase by projecting AABBs onto an axis and using
sorted interval overlap tests. More efficient than NxN for larger scenes.

See Also:
    :class:`BroadPhaseAllPairs` in ``broad_phase_nxn.py`` for simpler O(N²) approach.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import warp as wp

from ..core.types import Devicelike
from .broad_phase_common import (
    binary_search,
    check_aabb_overlap_moving,
    is_pair_excluded,
    is_shape_pair_immovable_filtered,
    is_shape_pair_same_body_filtered,
    precompute_world_map,
    test_group_pair,
    test_world_and_group_pair,
    write_pair,
)
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


SAPSortMode = Literal["segmented", "tile", "auto"]


def _normalize_sort_mode(mode: str) -> SAPSortMode:
    normalized = mode.strip().lower()
    if normalized not in ("segmented", "tile", "auto"):
        raise ValueError(f"Unsupported SAP sort mode: {mode!r}. Expected 'segmented', 'tile', or 'auto'.")
    return normalized


@wp.func
def _sap_project_aabb(
    elementid: int,
    direction: wp.vec3,  # Must be normalized
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],  # Optional displacement over the collision-update interval [m]
    sort_axis_displacement_limit: float,
) -> wp.vec2:
    lower = shape_bounding_box_lower[elementid]
    upper = shape_bounding_box_upper[elementid]

    # Check if margins are provided (empty array means AABBs are pre-expanded)
    gap = 0.0
    if shape_gap.shape[0] > 0:
        gap = shape_gap[elementid]

    half_size = 0.5 * (upper - lower)
    half_size = wp.vec3(half_size[0] + gap, half_size[1] + gap, half_size[2] + gap)
    radius = wp.dot(wp.abs(direction), half_size)
    center = wp.dot(direction, 0.5 * (lower + upper))
    projection_lower = center - radius
    projection_upper = center + radius
    if shape_displacement.shape[0] > 0:
        projected_displacement = wp.dot(direction, shape_displacement[elementid])
        if sort_axis_displacement_limit >= 0.0:
            projected_displacement = wp.clamp(
                projected_displacement,
                -sort_axis_displacement_limit,
                sort_axis_displacement_limit,
            )
        projection_lower += wp.min(projected_displacement, 0.0)
        projection_upper += wp.max(projected_displacement, 0.0)
    return wp.vec2(projection_lower, projection_upper)


@wp.func
def binary_search_segment(
    arr: wp.array[float],
    base_idx: int,
    value: float,
    start: int,
    end: int,
) -> int:
    """Binary search in a segment of a 1D array.

    Args:
        arr: The array to search in
        base_idx: Base index offset for this segment
        value: Value to search for
        start: Start index (relative to base_idx)
        end: End index (relative to base_idx)

    Returns:
        Index (relative to base_idx) where value should be inserted
    """
    low = int(start)
    high = int(end)

    while low < high:
        mid = (low + high) // 2
        if arr[base_idx + mid] < value:
            low = mid + 1
        else:
            high = mid

    return low


def _create_tile_sort_kernel(tile_size: int):
    """Create a tile-based sort kernel for a specific tile size.

    This uses Warp's tile operations for efficient shared-memory sorting.
    Note: tile_size should match max_geoms_per_world and can be any value.

    Args:
        tile_size: Size of each tile (should match max_geoms_per_world)

    Returns:
        A Warp kernel that performs segmented tile-based sorting
    """

    @wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)
    def tile_sort_kernel(
        sap_projection_lower: wp.array[float],
        sap_sort_index: wp.array[int],
        max_geoms_per_world: int,
    ):
        """Tile-based segmented sort kernel.

        Each thread block processes one world's data using shared memory.
        Loads tile_size elements (equal to max_geoms_per_world).
        Padding values (1e30) will sort to the end automatically.
        """
        world_id = wp.tid()

        # Calculate base index for this world
        base_idx = world_id * max_geoms_per_world

        # Load data into tiles (shared memory)
        # tile_size is a closure variable, treated as compile-time constant by Warp
        keys = wp.tile_load(sap_projection_lower, shape=(tile_size,), offset=(base_idx,), storage="shared")
        values = wp.tile_load(sap_sort_index, shape=(tile_size,), offset=(base_idx,), storage="shared")

        # Perform in-place sorting on shared memory
        wp.tile_sort(keys, values)

        # Store sorted data back to global memory
        wp.tile_store(sap_projection_lower, keys, offset=(base_idx,))
        wp.tile_store(sap_sort_index, values, offset=(base_idx,))

    return tile_sort_kernel


@wp.kernel(enable_backward=False)
def _sap_project_kernel(
    direction: wp.vec3,  # Must be normalized
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],  # Optional displacement over the collision-update interval [m]
    sort_axis_displacement_limit: float,
    world_index_map: wp.array[int],
    world_slice_ends: wp.array[int],
    max_shapes_per_world: int,
    shape_count: int,
    # Outputs (1D arrays with manual indexing)
    sap_projection_lower_out: wp.array[float],
    sap_projection_upper_out: wp.array[float],
    sap_sort_index_out: wp.array[int],
):
    world_id, local_shape_id = wp.tid()

    # Calculate 1D index: world_id * max_shapes_per_world + local_shape_id
    idx = world_id * max_shapes_per_world + local_shape_id

    # Get slice boundaries for this world
    world_slice_start = 0
    if world_id > 0:
        world_slice_start = world_slice_ends[world_id - 1]
    world_slice_end = world_slice_ends[world_id]
    num_shapes_in_world = world_slice_end - world_slice_start

    # Check if this thread is within valid range
    if local_shape_id >= num_shapes_in_world:
        # Pad with invalid values
        sap_projection_lower_out[idx] = 1e30
        sap_projection_upper_out[idx] = 1e30
        sap_sort_index_out[idx] = -1
        return

    # Map to actual geometry index
    shape_id = world_index_map[world_slice_start + local_shape_id]
    if shape_id >= shape_count:
        sap_projection_lower_out[idx] = 1e30
        sap_projection_upper_out[idx] = 1e30
        sap_sort_index_out[idx] = -1
        return

    # Project AABB onto direction
    projection_range = _sap_project_aabb(
        shape_id,
        direction,
        shape_bounding_box_lower,
        shape_bounding_box_upper,
        shape_gap,
        shape_displacement,
        sort_axis_displacement_limit,
    )

    sap_projection_lower_out[idx] = projection_range[0]
    sap_projection_upper_out[idx] = projection_range[1]
    sap_sort_index_out[idx] = local_shape_id


@wp.kernel(enable_backward=False)
def _sap_range_kernel(
    world_slice_ends: wp.array[int],
    max_shapes_per_world: int,
    sap_projection_lower_in: wp.array[float],
    sap_projection_upper_in: wp.array[float],
    sap_sort_index_in: wp.array[int],
    sap_range_out: wp.array[int],
):
    world_id, local_shape_id = wp.tid()

    # Calculate 1D index
    idx = world_id * max_shapes_per_world + local_shape_id

    # Get number of geometries in this world
    world_slice_start = 0
    if world_id > 0:
        world_slice_start = world_slice_ends[world_id - 1]
    world_slice_end = world_slice_ends[world_id]
    num_shapes_in_world = world_slice_end - world_slice_start

    if local_shape_id >= num_shapes_in_world:
        sap_range_out[idx] = 0
        return

    # Current bounding shape (after sort, this is the original local geometry index)
    # Note: sap_sort_index_in[idx] contains the original local geometry index of the
    # geometry that's now at position local_shape_id in the sorted array
    sort_idx = sap_sort_index_in[idx]

    # Invalid shape (padding)
    if sort_idx < 0:
        sap_range_out[idx] = 0
        return

    # Get upper bound for this shape
    # sort_idx is the original local geometry index, so we use it to index into
    # sap_projection_upper_in (which is NOT sorted, only sap_projection_lower_in is sorted)
    upper_idx = world_id * max_shapes_per_world + sort_idx
    upper = sap_projection_upper_in[upper_idx]

    # Binary search for the limit in this world's segment
    # We need to search in the range [local_shape_id + 1, num_shapes_in_world)
    world_base_idx = world_id * max_shapes_per_world
    limit = binary_search_segment(
        sap_projection_lower_in, world_base_idx, upper, local_shape_id + 1, num_shapes_in_world
    )
    limit = wp.min(num_shapes_in_world, limit)

    # Range of shapes for the sweep and prune process
    sap_range_out[idx] = limit - local_shape_id - 1


@wp.func
def _process_single_sap_pair(
    pair: wp.vec2i,
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],  # Optional displacement over the collision-update interval [m]
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],  # Size one array
    max_candidate_pair: int,
    filter_pairs: wp.array[wp.vec2i],  # Sorted excluded pairs (empty if none)
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
):
    shape1 = pair[0]
    shape2 = pair[1]

    if is_shape_pair_same_body_filtered(shape1, shape2, shape_body):
        return

    if is_shape_pair_immovable_filtered(shape1, shape2, shape_body, body_flags, include_static_kinematic_pairs):
        return

    # Skip explicitly excluded pairs (e.g. shape_collision_filter_pairs)
    if num_filter_pairs > 0 and is_pair_excluded(pair, filter_pairs, num_filter_pairs):
        return

    # Check if margins are provided (empty array means AABBs are pre-expanded)
    gap1 = 0.0
    gap2 = 0.0
    if shape_gap.shape[0] > 0:
        gap1 = shape_gap[shape1]
        gap2 = shape_gap[shape2]

    if check_aabb_overlap_moving(
        shape1, shape2, shape_bounding_box_lower, shape_bounding_box_upper, gap1, gap2, shape_displacement
    ):
        write_pair(
            pair,
            candidate_pair,
            candidate_pair_count,
            max_candidate_pair,
        )


@wp.func
def _process_sweep_pair(
    pair: wp.vec2i,
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],
    shape_displacement: wp.array[wp.vec3],
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
    max_candidate_pair: int,
    filter_pairs: wp.array[wp.vec2i],
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
):
    """Like :func:`_process_single_sap_pair`, but test the bounds first.

    Most sweep intervals separate on another axis. Tree candidates already
    overlap, so they keep the cheaper filters first.
    """
    shape1 = pair[0]
    shape2 = pair[1]
    gap1 = 0.0
    gap2 = 0.0
    if shape_gap.shape[0] > 0:
        gap1 = shape_gap[shape1]
        gap2 = shape_gap[shape2]
    if not check_aabb_overlap_moving(
        shape1, shape2, shape_bounding_box_lower, shape_bounding_box_upper, gap1, gap2, shape_displacement
    ):
        return
    if is_shape_pair_same_body_filtered(shape1, shape2, shape_body):
        return
    if is_shape_pair_immovable_filtered(shape1, shape2, shape_body, body_flags, include_static_kinematic_pairs):
        return
    if num_filter_pairs > 0 and is_pair_excluded(pair, filter_pairs, num_filter_pairs):
        return
    write_pair(pair, candidate_pair, candidate_pair_count, max_candidate_pair)


@wp.func
def _process_sap_work_package(
    flat_id: int,
    workid: int,
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],
    shape_displacement: wp.array[wp.vec3],
    collision_group: wp.array[int],
    shape_world: wp.array[int],
    world_index_map: wp.array[int],
    world_slice_ends: wp.array[int],
    sap_sort_index_in: wp.array[int],
    sap_cumulative_sum_in: wp.array[int],
    max_shapes_per_world: int,
    num_regular_worlds: int,
    single_segment_identity_map: bool,
    filter_pairs: wp.array[wp.vec2i],
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
    max_candidate_pair: int,
):
    """Process one mapped SAP work package."""
    j = flat_id + workid + 1
    if flat_id > 0:
        j -= sap_cumulative_sum_in[flat_id - 1]

    # With no regular worlds, the map contains only the dedicated global
    # segment. Avoid per-pair segment arithmetic and redundant world reads.
    single_segment = num_regular_worlds == 0
    world_id = int(0)
    i = flat_id
    world_slice_start = int(0)
    if not single_segment:
        world_id = flat_id // max_shapes_per_world
        i = flat_id % max_shapes_per_world
        j = j % max_shapes_per_world
        if world_id > 0:
            world_slice_start = world_slice_ends[world_id - 1]
    world_slice_end = world_slice_ends[world_id]
    num_shapes_in_world = world_slice_end - world_slice_start

    if i >= num_shapes_in_world or j >= num_shapes_in_world:
        return
    if i >= j:
        return

    idx_i = world_id * max_shapes_per_world + i
    idx_j = world_id * max_shapes_per_world + j
    local_shape1 = sap_sort_index_in[idx_i]
    local_shape2 = sap_sort_index_in[idx_j]
    if local_shape1 < 0 or local_shape2 < 0:
        return

    shape1_tmp = local_shape1
    shape2_tmp = local_shape2
    if not single_segment_identity_map:
        shape1_tmp = world_index_map[world_slice_start + local_shape1]
        shape2_tmp = world_index_map[world_slice_start + local_shape2]
    if shape1_tmp == shape2_tmp:
        return

    shape1 = wp.min(shape1_tmp, shape2_tmp)
    shape2 = wp.max(shape1_tmp, shape2_tmp)

    col_group1 = collision_group[shape1]
    col_group2 = collision_group[shape2]
    process_pair = False
    if single_segment:
        process_pair = test_group_pair(col_group1, col_group2)
    else:
        world1 = shape_world[shape1]
        world2 = shape_world[shape2]
        is_dedicated_minus_one_segment = world_id >= num_regular_worlds
        if world1 == -1 and world2 == -1 and not is_dedicated_minus_one_segment:
            process_pair = False
        else:
            process_pair = test_world_and_group_pair(world1, world2, col_group1, col_group2)

    if process_pair:
        _process_sweep_pair(
            wp.vec2i(shape1, shape2),
            shape_bounding_box_lower,
            shape_bounding_box_upper,
            shape_gap,
            shape_displacement,
            candidate_pair,
            candidate_pair_count,
            max_candidate_pair,
            filter_pairs,
            num_filter_pairs,
            shape_body,
            body_flags,
            include_static_kinematic_pairs,
        )


@wp.func
def _advance_sap_chunk_base(chunk_base: int, chunk_stride: int, total_work_packages: int) -> int:
    """Advance a dense SAP chunk without overflowing signed int32 arithmetic."""
    if total_work_packages - chunk_base <= chunk_stride:
        return total_work_packages
    return chunk_base + chunk_stride


@wp.kernel(enable_backward=False)
def _sap_broadphase_kernel(
    # Input arrays
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],  # Optional displacement over the collision-update interval [m]
    collision_group: wp.array[int],
    shape_world: wp.array[int],  # World indices
    world_index_map: wp.array[int],
    world_slice_ends: wp.array[int],
    sap_sort_index_in: wp.array[int],  # 1D array with manual indexing
    sap_cumulative_sum_in: wp.array[int],  # Flattened [world_count * max_shapes]
    world_count: int,
    max_shapes_per_world: int,
    nsweep_in: int,
    num_regular_worlds: int,  # Number of regular world segments (excluding dedicated -1 segment)
    single_segment_identity_map: bool,
    filter_pairs: wp.array[wp.vec2i],  # Sorted excluded pairs (empty if none)
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    # Output arrays
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],  # Size one array
    max_candidate_pair: int,
):
    tid = wp.tid()

    total_work_packages = sap_cumulative_sum_in[world_count * max_shapes_per_world - 1]

    total_intervals = world_count * max_shapes_per_world

    # Keep chunk multiplications within signed int32 range.
    if total_work_packages <= nsweep_in or nsweep_in > 2147483647 // 4:
        workid = tid
        while workid < total_work_packages:
            flat_id = binary_search(sap_cumulative_sum_in, workid, 0, total_intervals)
            _process_sap_work_package(
                flat_id,
                workid,
                shape_bounding_box_lower,
                shape_bounding_box_upper,
                shape_gap,
                shape_displacement,
                collision_group,
                shape_world,
                world_index_map,
                world_slice_ends,
                sap_sort_index_in,
                sap_cumulative_sum_in,
                max_shapes_per_world,
                num_regular_worlds,
                single_segment_identity_map,
                filter_pairs,
                num_filter_pairs,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                candidate_pair,
                candidate_pair_count,
                max_candidate_pair,
            )
            workid += nsweep_in
        return

    # Reuse interval lookups only when the original threads would loop.
    # Amortize searches over longer runs when every thread has at least a full chunk.
    chunk_size = wp.where(nsweep_in <= total_work_packages // 12, 12, 4)
    chunk_base = tid * chunk_size
    chunk_stride = nsweep_in * chunk_size
    while chunk_base < total_work_packages:
        flat_id = binary_search(sap_cumulative_sum_in, chunk_base, 0, total_intervals)
        chunk_offset = int(0)  # noqa: RUF046, RUF100 - explicit cast required by Warp codegen
        chunk_end = wp.min(chunk_size, total_work_packages - chunk_base)
        while chunk_offset < chunk_end:
            workid = chunk_base + chunk_offset
            chunk_offset += 1
            if sap_cumulative_sum_in[flat_id] <= workid:
                flat_id = binary_search(sap_cumulative_sum_in, workid, flat_id + 1, total_intervals)
            _process_sap_work_package(
                flat_id,
                workid,
                shape_bounding_box_lower,
                shape_bounding_box_upper,
                shape_gap,
                shape_displacement,
                collision_group,
                shape_world,
                world_index_map,
                world_slice_ends,
                sap_sort_index_in,
                sap_cumulative_sum_in,
                max_shapes_per_world,
                num_regular_worlds,
                single_segment_identity_map,
                filter_pairs,
                num_filter_pairs,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                candidate_pair,
                candidate_pair_count,
                max_candidate_pair,
            )
        chunk_base = _advance_sap_chunk_base(chunk_base, chunk_stride, total_work_packages)


class BroadPhaseSAP:
    """Sweep and Prune (SAP) broad phase collision detection.

    This class implements the sweep and prune algorithm for broad phase collision detection.
    It efficiently finds potentially colliding pairs of objects by sorting their bounding box
    projections along a fixed axis and checking for overlaps.
    """

    def __init__(
        self,
        shape_world: wp.array[wp.int32] | np.ndarray,
        shape_flags: wp.array[wp.int32] | np.ndarray | None = None,
        sweep_thread_count_multiplier: int = 5,
        sort_type: SAPSortMode = "segmented",
        tile_block_dim: int | None = None,
        device: Devicelike | None = None,
    ) -> None:
        """Initialize arrays for sweep and prune broad phase collision detection.

        Args:
            shape_world: Array of world indices for each shape (numpy or warp array).
                Represents which world each shape belongs to for world-aware collision detection.
            shape_flags: Optional array of shape flags (numpy or warp array). If provided,
                only shapes with the COLLIDE_SHAPES flag will be included in collision checks.
                This efficiently filters out visual-only shapes.
            sweep_thread_count_multiplier: Multiplier for number of threads used in sweep phase
            sort_type: SAP sort mode. Use ``"segmented"`` (default) for general
                segmented sorting; a single segment uses equivalent ordinary radix sorting.
                Use ``"tile"`` for tile-based
                sorting via ``wp.tile_sort``, or ``"auto"`` to use one of
                five bounded tile sizes for worlds with up to 512 shapes.
            tile_block_dim: Block dimension for tile-based sorting (optional, auto-calculated if None).
                If None, will be set to next power of 2 >= ``max_shapes_per_world``, capped at 512.
                Minimum value is 32 (required by wp.tile_sort). If provided, will be clamped to [32, 1024].
            device: Device to store the precomputed arrays on. If None, uses CPU for numpy
                arrays or the device of the input warp array.
        """
        self.sweep_thread_count_multiplier = sweep_thread_count_multiplier
        self.sort_type = _normalize_sort_mode(sort_type)
        self.tile_block_dim_override = tile_block_dim  # Store user override if provided

        # Convert to numpy if it's a warp array
        if isinstance(shape_world, wp.array):
            shape_world_np = shape_world.numpy()
            if device is None:
                device = shape_world.device
        else:
            shape_world_np = shape_world
            if device is None:
                device = "cpu"

        # Convert shape_flags to numpy if provided
        shape_flags_np = None
        if shape_flags is not None:
            if isinstance(shape_flags, wp.array):
                shape_flags_np = shape_flags.numpy()
            else:
                shape_flags_np = shape_flags

        # Precompute the world map (filters out non-colliding shapes if flags provided)
        index_map_np, slice_ends_np = precompute_world_map(shape_world_np, shape_flags_np)

        # Calculate number of regular worlds (excluding dedicated -1 segment at end)
        # Must be derived from filtered slices since precompute_world_map applies flags
        # slice_ends_np has length (num_filtered_worlds + 1), where +1 is the dedicated -1 segment
        num_regular_worlds = max(0, len(slice_ends_np) - 1)

        # Store as warp arrays
        self.world_index_map = wp.array(index_map_np, dtype=wp.int32, device=device)
        self.world_slice_ends = wp.array(slice_ends_np, dtype=wp.int32, device=device)

        # Calculate world information
        self.world_count = len(slice_ends_np)
        self.num_regular_worlds = int(num_regular_worlds)
        self._single_segment_identity_map = self.num_regular_worlds == 0 and np.array_equal(
            index_map_np, np.arange(len(index_map_np), dtype=np.int32)
        )
        self.max_shapes_per_world = 0
        start_idx = 0
        for end_idx in slice_ends_np:
            num_shapes = end_idx - start_idx
            self.max_shapes_per_world = max(self.max_shapes_per_world, num_shapes)
            start_idx = end_idx

        # The collision pipeline uses auto mode. Restrict it to five fixed
        # tile sizes so arbitrary model sizes cannot create arbitrary kernel
        # variants. Small worlds avoid segmented-sort overhead with 32/64 tiles;
        # empty and large worlds retain the general segmented sort.
        if self.sort_type == "auto":
            if 1 <= self.max_shapes_per_world <= 512:
                self.sort_type = "tile"
                if self.max_shapes_per_world <= 32:
                    self.max_shapes_per_world = 32
                elif self.max_shapes_per_world < 64:
                    self.max_shapes_per_world = 64
                elif self.max_shapes_per_world <= 128:
                    self.max_shapes_per_world = 128
                elif self.max_shapes_per_world <= 256:
                    self.max_shapes_per_world = 256
                else:
                    self.max_shapes_per_world = 512
            else:
                self.sort_type = "segmented"

        # Create tile sort kernel if using tile-based sorting
        self.tile_sort_kernel = None
        if self.sort_type == "tile":
            # Calculate block_dim: next power of 2 >= max_shapes_per_world, capped at 512
            if self.tile_block_dim_override is not None:
                self.tile_block_dim = max(32, min(self.tile_block_dim_override, 1024))
            else:
                block_dim = 1
                while block_dim < self.max_shapes_per_world:
                    block_dim *= 2
                self.tile_block_dim = max(32, min(block_dim, 512))

            # tile_size should match max_shapes_per_world (actual data size)
            # tile_block_dim is for thread block configuration and can be larger
            self.tile_size = int(self.max_shapes_per_world)

            self.tile_sort_kernel = _create_tile_sort_kernel(self.tile_size)

        # Allocate 1D arrays for per-world SAP data
        # Note: projection_lower and sort_index need 2x space for radix-sort scratch memory
        total_elements = int(self.world_count * self.max_shapes_per_world)
        self.sap_projection_lower = wp.zeros(2 * total_elements, dtype=wp.float32, device=device)
        self.sap_projection_upper = wp.zeros(total_elements, dtype=wp.float32, device=device)
        self.sap_sort_index = wp.zeros(2 * total_elements, dtype=wp.int32, device=device)
        self.sap_range = wp.zeros(total_elements, dtype=wp.int32, device=device)
        self.sap_cumulative_sum = wp.zeros(total_elements, dtype=wp.int32, device=device)
        # Older Warp versions allocate internally and cannot capture SAP
        # inside conditional bodies. Reuse storage when the API supports it.
        self._scan_kwargs = {}
        if hasattr(wp.utils, "array_scan_temp_storage_size"):
            scan_bytes = wp.utils.array_scan_temp_storage_size(total_elements, self.sap_range.dtype, device)
            self._scan_kwargs["temp_storage"] = wp.empty(scan_bytes, dtype=wp.uint8, device=device)

        # Segment indices for the multi-world segmented sort
        # [0, max_shapes_per_world, 2*max_shapes_per_world, ..., world_count*max_shapes_per_world]
        segment_indices_np = np.array(
            [i * self.max_shapes_per_world for i in range(self.world_count + 1)], dtype=np.int32
        )
        self.segment_indices = wp.array(segment_indices_np, dtype=wp.int32, device=device)

    def launch(
        self,
        shape_lower: wp.array[wp.vec3],  # Lower bounds of shape bounding boxes
        shape_upper: wp.array[wp.vec3],  # Upper bounds of shape bounding boxes
        shape_gap: wp.array[float] | None,  # Optional per-shape effective gaps
        shape_collision_group: wp.array[int],  # Collision group ID per box
        shape_world: wp.array[int],  # World index per box
        shape_count: int,  # Number of active bounding boxes
        # Outputs
        candidate_pair: wp.array[wp.vec2i],  # Array to store overlapping shape pairs
        candidate_pair_count: wp.array[int],
        device: Devicelike | None = None,  # Device to launch on
        filter_pairs: wp.array[wp.vec2i] | None = None,  # Sorted excluded pairs
        num_filter_pairs: int | None = None,
        skip_count_zero: bool = False,  # Skip candidate_pair_count.zero_() if already zeroed by the caller
        *,
        shape_body: wp.array[int] | None = None,
        body_flags: wp.array[int] | None = None,
        include_static_kinematic_pairs: bool = True,
        shape_displacement: wp.array[wp.vec3] | None = None,
        sort_axis_displacement_limit: float | None = None,
    ) -> None:
        """Launch the sweep and prune broad phase collision detection with per-world segmented sort.

        This method performs collision detection between geometries using a sweep and prune algorithm along a fixed axis.
        It processes each world independently using segmented sort, which is more efficient than global sorting
        when geometries are organized into separate worlds.

        Args:
            shape_lower: Array of lower bounds for each shape's AABB
            shape_upper: Array of upper bounds for each shape's AABB
            shape_gap: Optional array of per-shape effective gaps. If None or empty array,
                assumes AABBs are pre-expanded (gaps = 0). If provided, gaps are added during overlap checks.
            shape_collision_group: Array of collision group IDs for each shape. Positive values indicate
                groups that only collide with themselves (and with negative groups). Negative values indicate
                groups that collide with everything except their negative counterpart. Zero indicates no collisions.
            shape_world: Array of world indices for each shape. Index -1 indicates global entities
                that collide with all worlds. Indices 0, 1, 2, ... indicate world-specific entities.
            shape_count: Number of active bounding boxes to check.
            candidate_pair: Output array to store overlapping shape pairs
            candidate_pair_count: Output array to store number of overlapping pairs found
            device: Device to launch on. If None, uses the device of the input arrays.
            filter_pairs: Optional sorted shape pairs to exclude.
            num_filter_pairs: Number of valid entries in ``filter_pairs``. If None, uses ``filter_pairs.shape[0]``.
            skip_count_zero: If True, skip the internal ``candidate_pair_count.zero_()``.
                The caller guarantees ``candidate_pair_count[0] == 0`` on entry (e.g. when
                the counter was zeroed by a preceding fused kernel).  Defaults to False so
                the launch remains self-contained.
            shape_body: Optional array mapping each shape to its body index. Negative body indices are static shapes.
                Omitting this array disables same-body and immovable-pair filtering for expert callers.
            body_flags: Optional body flag array used to identify kinematic bodies. An empty array is valid for
                an all-static model when ``shape_body`` is provided.
            include_static_kinematic_pairs: Whether to include static-kinematic and kinematic-kinematic pairs.
                Set to ``False`` to filter those pairs. Static-static pairs are always filtered.
            shape_displacement: Optional world-space displacement of each shape over the collision-update interval
                ``dt``,
                used for speculative-contact swept-AABB tests [m]. See
                :ref:`Speculative contacts <speculative-contacts>`. :class:`CollisionPipeline` computes it as the
                shape-origin velocity, including the angular contribution from its COM offset, times ``dt``; angular
                travel expands the supplied AABB separately.
            sort_axis_displacement_limit: Optional non-negative cap on each displacement projected onto the SAP sort
                axis [m]. This cap affects only candidate search; retained pairs are tested using the uncapped
                displacement. Displacements beyond the cap may cause pairs to be missed.

        The method will populate candidate_pair with the indices of shape pairs whose AABBs overlap
        (with optional margin expansion), whose collision groups allow interaction, and whose worlds are
        compatible (same world or at least one is global). Pairs in filter_pairs (if provided) are excluded.
        The number of pairs found will be written to candidate_pair_count[0].
        """
        # TODO: Choose an optimal direction
        # random fixed direction
        direction = wp.vec3(0.5935, 0.7790, 0.1235)
        direction = wp.normalize(direction)

        max_candidate_pair = candidate_pair.shape[0]
        if not skip_count_zero:
            candidate_pair_count.zero_()

        if device is None:
            device = shape_lower.device

        if shape_count < 0 or shape_count > shape_lower.shape[0]:
            raise ValueError(f"shape_count must be in [0, {shape_lower.shape[0]}], got {shape_count}")

        # Warp passes None arrays as zero-sized descriptors to the kernels.
        if shape_displacement is not None and shape_displacement.shape[0] != shape_lower.shape[0]:
            raise ValueError(
                "shape_displacement length must match the shape bounds "
                f"({shape_lower.shape[0]}), got {shape_displacement.shape[0]}"
            )
        if sort_axis_displacement_limit is None:
            projection_limit = -1.0
        else:
            if not np.isfinite(sort_axis_displacement_limit) or sort_axis_displacement_limit < 0.0:
                raise ValueError(
                    "sort_axis_displacement_limit must be a non-negative finite number, "
                    f"got {sort_axis_displacement_limit!r}"
                )
            projection_limit = sort_axis_displacement_limit

        # Exclusion filter: null array and 0 when not provided or empty
        if filter_pairs is None or filter_pairs.shape[0] == 0:
            filter_pairs_arr = None
            n_filter = 0
        else:
            filter_pairs_arr = filter_pairs
            n_filter = num_filter_pairs if num_filter_pairs is not None else filter_pairs.shape[0]

        # Project AABBs onto the sweep axis for each world
        wp.launch(
            kernel=_sap_project_kernel,
            dim=(self.world_count, self.max_shapes_per_world),
            inputs=[
                direction,
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                projection_limit,
                self.world_index_map,
                self.world_slice_ends,
                self.max_shapes_per_world,
                shape_count,
                self.sap_projection_lower,
                self.sap_projection_upper,
                self.sap_sort_index,
            ],
            device=device,
            record_tape=False,
        )

        # Sort projections while preserving independent world segments
        # Tile sorting handles bounded medium worlds; radix sorting handles the general cases.
        if self.sort_type == "tile" and self.tile_sort_kernel is not None:
            # Use tile-based sort with shared memory
            wp.launch_tiled(
                kernel=self.tile_sort_kernel,
                dim=self.world_count,
                inputs=[
                    self.sap_projection_lower,
                    self.sap_sort_index,
                    self.max_shapes_per_world,
                ],
                block_dim=self.tile_block_dim,
                device=device,
                record_tape=False,
            )
        elif self.world_count == 1:
            # A single segment does not need segmented-sort bookkeeping.
            wp.utils.radix_sort_pairs(
                keys=self.sap_projection_lower,
                values=self.sap_sort_index,
                count=self.max_shapes_per_world,
            )
        else:
            # The count is the number of actual elements to sort (not including scratch space)
            wp.utils.segmented_sort_pairs(
                keys=self.sap_projection_lower,
                values=self.sap_sort_index,
                count=self.world_count * self.max_shapes_per_world,
                segment_start_indices=self.segment_indices,
            )

        # Compute range of overlapping geometries for each geometry in each world
        wp.launch(
            kernel=_sap_range_kernel,
            dim=(self.world_count, self.max_shapes_per_world),
            inputs=[
                self.world_slice_ends,
                self.max_shapes_per_world,
                self.sap_projection_lower,
                self.sap_projection_upper,
                self.sap_sort_index,
                self.sap_range,
            ],
            device=device,
            record_tape=False,
        )

        # Compute cumulative sum of ranges
        wp.utils.array_scan(self.sap_range, self.sap_cumulative_sum, True, **self._scan_kwargs)

        # Estimate number of sweep threads
        total_elements = self.world_count * self.max_shapes_per_world
        nsweep_in = int(self.sweep_thread_count_multiplier * total_elements)

        # Perform the sweep and generate candidate pairs
        wp.launch(
            kernel=_sap_broadphase_kernel,
            dim=nsweep_in,
            inputs=[
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                shape_collision_group,
                shape_world,
                self.world_index_map,
                self.world_slice_ends,
                self.sap_sort_index,
                self.sap_cumulative_sum,
                self.world_count,
                self.max_shapes_per_world,
                nsweep_in,
                self.num_regular_worlds,
                self._single_segment_identity_map,
                filter_pairs_arr,
                n_filter,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
            ],
            outputs=[
                candidate_pair,
                candidate_pair_count,
                max_candidate_pair,
            ],
            device=device,
            record_tape=False,
        )
