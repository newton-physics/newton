# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NxN (all-pairs) broad phase collision detection.

Provides O(N^2) broad phase using AABB overlap tests. Simple and effective
for worlds with few shapes. For larger worlds, consider SAP broad phase.

See Also:
    :class:`BroadPhaseSAP` in ``broad_phase_sap.py`` for O(N log N) performance.
"""

from __future__ import annotations

import warnings

import numpy as np
import warp as wp

from ..core.types import Devicelike
from ..exceptions import NewtonWarning
from .broad_phase_common import (
    check_aabb_overlap_moving,
    is_pair_excluded,
    is_shape_pair_immovable_filtered,
    is_shape_pair_same_body_filtered,
    precompute_world_map,
    test_world_and_group_pair,
    write_pair,
)
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

_EXPLICIT_LARGE_PAIR_COUNT_PER_WORLD = 20_000
_EXPLICIT_LARGE_PAIR_COUNT_TOTAL = 100_000_000
# Warp array dimensions and thread indices are signed 32-bit.
_MAX_PAIR_COUNT = 2**31 - 1


@wp.kernel(enable_backward=False)
def _nxn_broadphase_precomputed_pairs(
    # Input arrays
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],  # Optional displacement over the collision-update interval [m]
    nxn_shape_pair: wp.array[wp.vec2i],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    body_active: wp.array[int],
    include_static_kinematic_pairs: bool,
    # Output arrays
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],  # Size one array
    max_candidate_pair: int,
):
    elementid = wp.tid()

    pair = nxn_shape_pair[elementid]
    shape1 = pair[0]
    shape2 = pair[1]

    if body_active:
        a = shape_body[shape1]
        b = shape_body[shape2]
        if (a >= 0 and body_active[a] == 0) or (b >= 0 and body_active[b] == 0):
            return

    if is_shape_pair_same_body_filtered(shape1, shape2, shape_body):
        return

    if is_shape_pair_immovable_filtered(shape1, shape2, shape_body, body_flags, include_static_kinematic_pairs):
        return

    # Check if gaps are provided (empty array means AABBs are pre-expanded)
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
def _get_lower_triangular_indices(index: int, matrix_size: int) -> tuple[int, int]:
    total = (wp.int64(matrix_size) * wp.int64(matrix_size - 1)) >> wp.int64(1)
    if index >= total:
        # In Warp, we can't throw, so return an invalid pair
        return -1, -1
    if index < 0:
        return -1, index + matrix_size

    # Invert the row prefix r * (2*n-r-1) / 2, then correct float rounding
    # using exact integer prefixes. Widen products before multiplication.
    b = wp.int64(2 * matrix_size - 1)
    discriminant = b * b - wp.int64(8) * wp.int64(index)
    r = wp.min(matrix_size - 2, wp.max(0, int(0.5 * (float(b) - wp.sqrt(float(discriminant))))))
    f = int((wp.int64(r) * wp.int64(2 * matrix_size - r - 1)) >> wp.int64(1))
    while f > index:
        r -= 1
        f = int((wp.int64(r) * wp.int64(2 * matrix_size - r - 1)) >> wp.int64(1))
    next_f = f + matrix_size - r - 1
    while next_f <= index:
        r += 1
        f = next_f
        next_f = f + matrix_size - r - 1
    c = (index - f) + r + 1
    return r, c


@wp.func
def _find_world_and_local_id(
    tid: int,
    world_cumsum_lower_tri: wp.array[int],
):
    """Binary search to find world ID and local ID from thread ID.

    Args:
        tid: Global thread ID
        world_cumsum_lower_tri: Cumulative sum of lower triangular elements per world

    Returns:
        tuple: (world_id, local_id) - World ID and local index within that world
    """
    world_count = world_cumsum_lower_tri.shape[0]

    # Find world_id using binary search
    # Declare as dynamic variables for loop mutation
    low = int(0)
    high = int(world_count - 1)
    world_id = int(0)

    while low <= high:
        mid = (low + high) >> 1
        if tid < world_cumsum_lower_tri[mid]:
            high = mid - 1
            world_id = mid
        else:
            low = mid + 1

    # Calculate local index within this world
    local_id = tid
    if world_id > 0:
        local_id = tid - world_cumsum_lower_tri[world_id - 1]

    return world_id, local_id


@wp.kernel(enable_backward=False)
def _nxn_broadphase_kernel(
    # Input arrays
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],  # Optional displacement over the collision-update interval [m]
    collision_group: wp.array[int],  # per-shape
    shape_world: wp.array[int],  # per-shape world indices
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    world_cumsum_lower_tri: wp.array[int],  # Cumulative sum of lower tri elements per world
    world_slice_ends: wp.array[int],  # End indices of each world slice
    world_index_map: wp.array[int],  # Index map into source geometry
    num_regular_worlds: int,  # Number of regular world segments (excluding dedicated -1 segment)
    filter_pairs: wp.array[wp.vec2i],  # Sorted excluded pairs (empty if none)
    num_filter_pairs: int,
    # Output arrays
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],  # Size one array
    max_candidate_pair: int,
):
    tid = wp.tid()

    # Find which world this thread belongs to and the local index within that world
    world_id, local_id = _find_world_and_local_id(tid, world_cumsum_lower_tri)

    # Get the slice boundaries for this world in the index map
    world_slice_start = 0
    if world_id > 0:
        world_slice_start = world_slice_ends[world_id - 1]
    world_slice_end = world_slice_ends[world_id]

    # Number of geometries in this world
    num_shapes_in_world = world_slice_end - world_slice_start

    # Convert local_id to pair indices within the world
    local_shape1, local_shape2 = _get_lower_triangular_indices(local_id, num_shapes_in_world)

    # Map to actual geometry indices using the world_index_map
    shape1_tmp = world_index_map[world_slice_start + local_shape1]
    shape2_tmp = world_index_map[world_slice_start + local_shape2]

    # Ensure canonical ordering (smaller index first)
    # After mapping, the indices might not preserve local_shape1 < local_shape2 ordering
    shape1 = wp.min(shape1_tmp, shape2_tmp)
    shape2 = wp.max(shape1_tmp, shape2_tmp)

    # Get world and collision groups
    world1 = shape_world[shape1]
    world2 = shape_world[shape2]
    collision_group1 = collision_group[shape1]
    collision_group2 = collision_group[shape2]

    # Skip pairs where both geometries are global (world -1), unless we're in the dedicated -1 segment
    # The dedicated -1 segment is the last segment (world_id >= num_regular_worlds)
    is_dedicated_minus_one_segment = world_id >= num_regular_worlds
    if world1 == -1 and world2 == -1 and not is_dedicated_minus_one_segment:
        return

    # Check both world and collision groups
    if not test_world_and_group_pair(world1, world2, collision_group1, collision_group2):
        return

    if is_shape_pair_same_body_filtered(shape1, shape2, shape_body):
        return

    if is_shape_pair_immovable_filtered(shape1, shape2, shape_body, body_flags, include_static_kinematic_pairs):
        return

    # Check if gaps are provided (empty array means AABBs are pre-expanded)
    gap1 = 0.0
    gap2 = 0.0
    if shape_gap.shape[0] > 0:
        gap1 = shape_gap[shape1]
        gap2 = shape_gap[shape2]

    if check_aabb_overlap_moving(
        shape1, shape2, shape_bounding_box_lower, shape_bounding_box_upper, gap1, gap2, shape_displacement
    ):
        # Skip explicitly excluded pairs (e.g. shape_collision_filter_pairs)
        if num_filter_pairs > 0 and is_pair_excluded(wp.vec2i(shape1, shape2), filter_pairs, num_filter_pairs):
            return
        write_pair(
            wp.vec2i(shape1, shape2),
            candidate_pair,
            candidate_pair_count,
            max_candidate_pair,
        )


class BroadPhaseAllPairs:
    """A broad phase collision detection class that performs N x N collision checks between all geometry pairs.

    This class performs collision detection between all possible pairs of geometries by checking for
    axis-aligned bounding box (AABB) overlaps. It uses a lower triangular matrix approach to avoid
    checking each pair twice.

    The collision checks take into account per-geometry cutoff distances and collision groups. Two geometries
    will only be considered as a candidate pair if:
    1. Their AABBs overlap when expanded by their cutoff distances
    2. Their collision groups allow interaction (determined by test_group_pair())

    The class outputs an array of candidate collision pairs that need more detailed narrow phase collision
    checking.
    """

    def __init__(
        self,
        shape_world: wp.array[wp.int32] | np.ndarray,
        shape_flags: wp.array[wp.int32] | np.ndarray | None = None,
        device: Devicelike | None = None,
    ) -> None:
        """Initialize the broad phase with world ID information.

        Args:
            shape_world: Array of world IDs (numpy or warp array).
                Positive/zero values represent distinct worlds, negative values represent
                shared entities that belong to all worlds.
            shape_flags: Optional array of shape flags (numpy or warp array). If provided,
                only shapes with the COLLIDE_SHAPES flag will be included in collision checks.
                This efficiently filters out visual-only shapes.
            device: Device to store the precomputed arrays on. If None, uses CPU for numpy
                arrays or the device of the input warp array.
        """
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

        # Calculate cumulative sum of lower triangular elements per world
        # For each world, compute n*(n-1)/2 where n is the number of geometries in that world
        world_count = len(slice_ends_np)
        world_cumsum_lower_tri_np = np.zeros(world_count, dtype=np.int64)

        start_idx = 0
        cumsum = 0
        for world_idx in range(world_count):
            # Use Python integers so the product cannot overflow before division.
            end_idx = int(slice_ends_np[world_idx])
            # Number of geometries in this world (including shared geometries)
            num_geoms_in_world = end_idx - start_idx
            # Number of lower triangular elements for this world
            num_lower_tri = (num_geoms_in_world * (num_geoms_in_world - 1)) // 2
            cumsum += num_lower_tri
            world_cumsum_lower_tri_np[world_idx] = cumsum
            start_idx = end_idx
        if cumsum > _MAX_PAIR_COUNT:
            raise ValueError(
                f"All-pairs broad phase would test {cumsum:,} shape pairs, more than its limit of "
                f"{_MAX_PAIR_COUNT:,}. Consider broad_phase='sap' for large worlds."
            )

        # Store as warp arrays
        self.world_index_map = wp.array(index_map_np, dtype=wp.int32, device=device)
        self.world_slice_ends = wp.array(slice_ends_np, dtype=wp.int32, device=device)
        self.world_cumsum_lower_tri = wp.array(world_cumsum_lower_tri_np, dtype=wp.int32, device=device)

        # Store total number of kernel threads needed (last element of cumsum)
        self.num_kernel_threads = int(world_cumsum_lower_tri_np[-1]) if world_count > 0 else 0

        # Store number of regular worlds (for distinguishing dedicated -1 segment)
        self.num_regular_worlds = int(num_regular_worlds)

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
    ) -> None:
        """Launch the N x N broad phase collision detection.

        This method performs collision detection between all possible pairs of geometries by checking for
        axis-aligned bounding box (AABB) overlaps. It uses a lower triangular matrix approach to avoid
        checking each pair twice.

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
            shape_count: Number of active bounding boxes to check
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

        The method will populate candidate_pair with the indices of shape pairs (i,j) where i < j whose AABBs overlap
        (with optional margin expansion), whose collision groups allow interaction, and whose world indices are
        compatible (same world or at least one is global). Pairs in filter_pairs (if provided) are excluded.
        The number of pairs found will be written to candidate_pair_count[0].
        """
        max_candidate_pair = candidate_pair.shape[0]

        if not skip_count_zero:
            candidate_pair_count.zero_()

        if device is None:
            device = shape_lower.device

        # Warp passes None arrays as zero-sized descriptors to the kernels.
        if shape_displacement is not None and shape_displacement.shape[0] != shape_lower.shape[0]:
            raise ValueError(
                "shape_displacement length must match the shape bounds "
                f"({shape_lower.shape[0]}), got {shape_displacement.shape[0]}"
            )

        # Exclusion filter: null array and 0 when not provided or empty
        if filter_pairs is None or filter_pairs.shape[0] == 0:
            filter_pairs_arr = None
            n_filter = 0
        else:
            filter_pairs_arr = filter_pairs
            n_filter = num_filter_pairs if num_filter_pairs is not None else filter_pairs.shape[0]

        # Launch with the precomputed number of kernel threads
        wp.launch(
            _nxn_broadphase_kernel,
            dim=self.num_kernel_threads,
            inputs=[
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                shape_collision_group,
                shape_world,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                self.world_cumsum_lower_tri,
                self.world_slice_ends,
                self.world_index_map,
                self.num_regular_worlds,
                filter_pairs_arr,
                n_filter,
            ],
            outputs=[candidate_pair, candidate_pair_count, max_candidate_pair],
            device=device,
            record_tape=False,
        )


class BroadPhaseExplicit:
    """A broad phase collision detection class that only checks explicitly provided geometry pairs.

    This class performs collision detection only between geometry pairs that are explicitly specified,
    rather than checking all possible pairs. This can be more efficient when the set of potential
    collision pairs is known ahead of time.

    The class checks for axis-aligned bounding box (AABB) overlaps between the specified geometry pairs,
    taking into account per-geometry cutoff distances.
    """

    def _warn_large_pair_count(
        self,
        shape_pairs: wp.array[wp.vec2i] | np.ndarray | None,
        shape_world: wp.array[wp.int32] | np.ndarray | None,
        world_count: int,
        pair_counts: np.ndarray | None = None,
    ) -> None:
        """Warn during setup when explicit pair testing is large per world.

        Args:
            pair_counts: Pair counts with globals in slot zero and world ``w`` in slot ``w + 1``.
                When given, ``shape_pairs`` and ``shape_world`` are not read, so a pair list can be
                checked before it is enumerated.

        Raises:
            ValueError: If the pair count exceeds the 32-bit limit of Warp arrays.
        """
        shape_pair_count = len(shape_pairs) if pair_counts is None else int(pair_counts.sum())
        if shape_pair_count > _MAX_PAIR_COUNT:
            raise ValueError(
                f"Explicit broad phase would test {shape_pair_count:,} shape pairs, more than its limit of "
                f"{_MAX_PAIR_COUNT:,}. Use broad_phase='sap' with shape_pairs_max for large worlds."
            )
        if shape_pair_count <= _EXPLICIT_LARGE_PAIR_COUNT_TOTAL:
            return
        if world_count <= 1:
            busiest_world = shape_pair_count
        else:
            if pair_counts is None:
                pairs = shape_pairs.numpy() if isinstance(shape_pairs, wp.array) else shape_pairs
                worlds = shape_world.numpy() if isinstance(shape_world, wp.array) else shape_world
                pair_counts = np.bincount(np.maximum(worlds[pairs[:, 0]], worlds[pairs[:, 1]]) + 1)
            busiest_world = int(pair_counts[0] + np.max(pair_counts[1:], initial=0))
        if busiest_world >= _EXPLICIT_LARGE_PAIR_COUNT_PER_WORLD:
            warnings.warn(
                f"Explicit broad phase tests {shape_pair_count:,} shape pairs per collision call "
                f"({busiest_world:,} in the busiest world). Consider broad_phase='sap' for large worlds.",
                NewtonWarning,
                stacklevel=3,
            )

    def launch(
        self,
        shape_lower: wp.array[wp.vec3],  # Lower bounds of shape bounding boxes
        shape_upper: wp.array[wp.vec3],  # Upper bounds of shape bounding boxes
        shape_gap: wp.array[float] | None,  # Optional per-shape effective gaps
        shape_pairs: wp.array[wp.vec2i],  # Precomputed pairs to check
        shape_pair_count: int,
        # Outputs
        candidate_pair: wp.array[wp.vec2i],  # Array to store overlapping shape pairs
        candidate_pair_count: wp.array[int],
        device: Devicelike | None = None,  # Device to launch on
        skip_count_zero: bool = False,  # Skip candidate_pair_count.zero_() if already zeroed
        *,
        shape_body: wp.array[int] | None = None,
        body_flags: wp.array[int] | None = None,
        body_active: wp.array[int] | None = None,
        include_static_kinematic_pairs: bool = True,
        shape_displacement: wp.array[wp.vec3] | None = None,
    ) -> None:
        """Launch the explicit pairs broad phase collision detection.

        This method checks for AABB overlaps only between explicitly specified shape pairs,
        rather than checking all possible pairs. It populates the candidate_pair array with
        indices of shape pairs whose AABBs overlap.

        Args:
            shape_lower: Array of lower bounds for shape bounding boxes
            shape_upper: Array of upper bounds for shape bounding boxes
            shape_gap: Optional array of per-shape effective gaps. If None or empty array,
                assumes AABBs are pre-expanded (gaps = 0). If provided, gaps are added during overlap checks.
            shape_pairs: Array of precomputed shape pairs to check
            shape_pair_count: Number of shape pairs to check
            candidate_pair: Output array to store overlapping shape pairs
            candidate_pair_count: Output array to store number of overlapping pairs found
            device: Device to launch on. If None, uses the device of the input arrays.
            skip_count_zero: If True, skip the internal ``candidate_pair_count.zero_()``.
                The caller guarantees ``candidate_pair_count[0] == 0`` on entry (e.g. when
                the counter was zeroed by a preceding fused kernel).  Defaults to False so
                the launch remains self-contained.
            shape_body: Optional array mapping each shape to its body index. Negative body indices are static shapes.
                Omitting this array disables same-body and immovable-pair filtering for expert callers.
            body_flags: Optional body flag array used to identify kinematic bodies. An empty array is valid for
                an all-static model when ``shape_body`` is provided.
            body_active: Optional per-body membership mask. Zero excludes the body's shapes.
                Requires shape_body and one entry per body in body_flags.

                .. experimental::

                    The ``body_active`` option may change without prior notice.
            include_static_kinematic_pairs: Whether to include static-kinematic and kinematic-kinematic pairs.
                Set to ``False`` to filter those pairs. Static-static pairs are always filtered.
            shape_displacement: Optional world-space displacement of each shape over the collision-update interval
                ``dt``,
                used for speculative-contact swept-AABB tests [m]. See
                :ref:`Speculative contacts <speculative-contacts>`. :class:`CollisionPipeline` computes it as the
                shape-origin velocity, including the angular contribution from its COM offset, times ``dt``; angular
                travel expands the supplied AABB separately.

        The method will populate candidate_pair with the indices of shape pairs whose AABBs overlap
        (with optional margin expansion), but only checking the explicitly provided pairs.
        """

        max_candidate_pair = candidate_pair.shape[0]

        if not skip_count_zero:
            candidate_pair_count.zero_()

        if device is None:
            device = shape_lower.device

        if body_active is not None and (
            shape_body is None
            or body_flags is None
            or body_active.shape != body_flags.shape
            or body_active.dtype != wp.int32
            or body_active.device != shape_lower.device
        ):
            raise ValueError(
                "body_active requires an int32 mask on the shape device, shape_body and a matching body_flags array"
            )

        # Warp passes None arrays as zero-sized descriptors to the kernels.
        if shape_displacement is not None and shape_displacement.shape[0] != shape_lower.shape[0]:
            raise ValueError(
                "shape_displacement length must match the shape bounds "
                f"({shape_lower.shape[0]}), got {shape_displacement.shape[0]}"
            )

        wp.launch(
            kernel=_nxn_broadphase_precomputed_pairs,
            dim=shape_pair_count,
            inputs=[
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                shape_pairs,
                shape_body,
                body_flags,
                body_active,
                include_static_kinematic_pairs,
                candidate_pair,
                candidate_pair_count,
                max_candidate_pair,
            ],
            device=device,
            record_tape=False,
        )
