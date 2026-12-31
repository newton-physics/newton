# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
import warnings
from math import sqrt
from unittest import mock

import numpy as np
import warp as wp

from newton import CollisionPipeline, ModelBuilder, NewtonWarning
from newton._src.geometry import broad_phase_nxn
from newton._src.geometry.broad_phase_sap import _advance_sap_chunk_base
from newton._src.geometry.broad_phase_tree import _BroadPhaseImplicitTree
from newton._src.geometry.flags import ShapeFlags
from newton.geometry import BroadPhaseAllPairs, BroadPhaseExplicit, BroadPhaseSAP
from newton.tests.unittest_utils import get_test_devices

# NOTE: The test_group_pair and test_world_and_group_pair functions below are copied
# from newton._src.geometry.broad_phase_common because they need to be available as
# host-side Python functions for testing/verification. The original functions are
# decorated with @wp.func for use in GPU kernels and can be called from host code,
# but the overhead is huge. This duplication allows us to verify that the GPU collision
# filtering logic matches the expected behavior efficiently without the overhead of
# calling @wp.func decorated functions from the host.


def test_group_pair(group_a: int, group_b: int) -> bool:
    """Test if two collision groups should interact.

    Args:
        group_a: First collision group ID. Positive values indicate groups that only collide with themselves (and with negative groups).
                Negative values indicate groups that collide with everything except their negative counterpart.
                Zero indicates no collisions.
        group_b: Second collision group ID. Same meaning as group_a.

    Returns:
        bool: True if the groups should collide, False if they should not.
    """
    if group_a == 0 or group_b == 0:
        return False
    if group_a > 0:
        return group_a == group_b or group_b < 0
    if group_a < 0:
        return group_a != group_b
    return False


def test_world_and_group_pair(world_a: int, world_b: int, collision_group_a: int, collision_group_b: int) -> bool:
    """Test if two entities should collide based on world indices and collision groups.

    World indices define which simulation world an entity belongs to:
    - Index -1: Global entities that collide with all worlds
    - Indices 0, 1, 2, ...: World-specific entities

    Collision rules:
    1. Entities from different worlds (except -1) do not collide
    2. Global entities (index -1) collide with all worlds
    3. Within the same world, collision groups determine interactions

    Args:
        world_a: World index of first entity
        world_b: World index of second entity
        collision_group_a: Collision group of first entity
        collision_group_b: Collision group of second entity

    Returns:
        bool: True if the entities should collide, False otherwise
    """
    # Check world indices first
    if world_a != -1 and world_b != -1 and world_a != world_b:
        return False

    # If same world or at least one is global (-1), check collision groups
    return test_group_pair(collision_group_a, collision_group_b)


def check_aabb_overlap_host(
    box1_lower: wp.vec3,
    box1_upper: wp.vec3,
    box1_cutoff: float,
    box2_lower: wp.vec3,
    box2_upper: wp.vec3,
    box2_cutoff: float,
) -> bool:
    cutoff_combined = max(box1_cutoff, box2_cutoff)
    return (
        box1_lower[0] <= box2_upper[0] + cutoff_combined
        and box1_upper[0] >= box2_lower[0] - cutoff_combined
        and box1_lower[1] <= box2_upper[1] + cutoff_combined
        and box1_upper[1] >= box2_lower[1] - cutoff_combined
        and box1_lower[2] <= box2_upper[2] + cutoff_combined
        and box1_upper[2] >= box2_lower[2] - cutoff_combined
    )


def find_overlapping_pairs_np(
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    cutoff: np.ndarray,
    collision_group: np.ndarray,
    shape_world: np.ndarray | None = None,
    shape_flags: np.ndarray | None = None,
):
    """
    Brute-force n^2 algorithm to find all overlapping bounding box pairs.
    Each box is axis-aligned, defined by min (lower) and max (upper) corners.
    Returns a list of (i, j) pairs with i < j, where boxes i and j overlap.

    Args:
        shape_flags: Optional array of shape flags. If provided, only geometries with
            COLLIDE_SHAPES flag set will participate in collision detection.
    """
    n = box_lower.shape[0]
    pairs = []
    for i in range(n):
        # Skip if shape_flags is provided and this geometry doesn't have COLLIDE_SHAPES flag
        if shape_flags is not None:
            if (shape_flags[i] & ShapeFlags.COLLIDE_SHAPES) == 0:
                continue

        for j in range(i + 1, n):
            # Skip if shape_flags is provided and this geometry doesn't have COLLIDE_SHAPES flag
            if shape_flags is not None:
                if (shape_flags[j] & ShapeFlags.COLLIDE_SHAPES) == 0:
                    continue

            # Check world and collision group compatibility
            if shape_world is not None:
                world_i = int(shape_world[i])
                world_j = int(shape_world[j])
                group_i = int(collision_group[i])
                group_j = int(collision_group[j])
                # Use the combined test function
                if not test_world_and_group_pair(world_i, world_j, group_i, group_j):
                    continue
            else:
                # No world information, just check collision groups
                if not test_group_pair(int(collision_group[i]), int(collision_group[j])):
                    continue

            # Check for overlap in all three axes
            cutoff_combined = max(cutoff[i], cutoff[j])
            if (
                box_lower[i, 0] <= box_upper[j, 0] + cutoff_combined
                and box_upper[i, 0] >= box_lower[j, 0] - cutoff_combined
                and box_lower[i, 1] <= box_upper[j, 1] + cutoff_combined
                and box_upper[i, 1] >= box_lower[j, 1] - cutoff_combined
                and box_lower[i, 2] <= box_upper[j, 2] + cutoff_combined
                and box_upper[i, 2] >= box_lower[j, 2] - cutoff_combined
            ):
                pairs.append((i, j))
    return pairs


def _sorting_broad_phase(shape_world, sort_type, shape_flags=None):
    """Return the implicit tree for ``sort_type="tree"``, otherwise SAP with that sort mode."""
    if sort_type == "tree":
        return _BroadPhaseImplicitTree(shape_world, shape_flags)
    return BroadPhaseSAP(shape_world, shape_flags=shape_flags, sort_type=sort_type)


@wp.kernel
def _test_advance_sap_chunk_base(
    chunk_base: int,
    chunk_stride: int,
    total_work_packages: int,
    result: wp.array[int],
):
    result[0] = _advance_sap_chunk_base(chunk_base, chunk_stride, total_work_packages)


@wp.kernel
def _test_nxn_pair_indices(indices: wp.array[int], sizes: wp.array[int], pairs: wp.array[wp.vec2i]):
    """Evaluate implicit pair indices without allocating a quadratic pair buffer."""
    tid = wp.tid()
    row, col = broad_phase_nxn._get_lower_triangular_indices(indices[tid], sizes[tid])
    pairs[tid] = wp.vec2i(row, col)


class TestBroadPhase(unittest.TestCase):
    def test_nxn_pair_index_boundaries(self):
        """Map row boundaries exactly through the largest int32 single-world pair count."""
        rng = np.random.default_rng(42)
        indices, sizes, expected = [], [], []
        for size in (0, 1, 2, 3, 8, 32, 257, 46341, 46342, 65536):
            rows = np.arange(size, dtype=np.int64)
            starts = rows * (2 * size - rows - 1) // 2
            total = size * (size - 1) // 2
            if total:
                selected = rows[np.unique([0, min(1, size - 1), size // 2, max(0, size - 2), size - 1])]
                boundaries = starts[selected]
                samples = np.unique(
                    np.clip(
                        np.concatenate((boundaries - 1, boundaries, boundaries + 1, rng.integers(total, size=100))),
                        0,
                        total - 1,
                    )
                )
                row = np.searchsorted(starts, samples, side="right") - 1
                indices.extend(samples)
                sizes.extend([size] * len(samples))
                expected.extend(zip(row, samples - starts[row] + row + 1, strict=True))
            indices.append(total)
            sizes.append(size)
            expected.append((-1, -1))
            indices.append(-1)
            sizes.append(size)
            expected.append((-1, size - 1))
        for device in get_test_devices():
            with self.subTest(device=device):
                broad_phase = BroadPhaseAllPairs(np.zeros(65536, dtype=np.int32), device=device)
                self.assertEqual(broad_phase.num_kernel_threads, 65536 * 65535 // 2)
                np.testing.assert_array_equal(broad_phase.world_cumsum_lower_tri.numpy(), [65536 * 65535 // 2] * 2)
                pairs = wp.empty(len(indices), dtype=wp.vec2i, device=device)
                wp.launch(
                    _test_nxn_pair_indices,
                    dim=len(indices),
                    inputs=[wp.array(indices, dtype=int, device=device), wp.array(sizes, dtype=int, device=device)],
                    outputs=[pairs],
                    device=device,
                )
                np.testing.assert_array_equal(pairs.numpy(), expected)
                # One more shape exceeds the int32 pair count.
                with self.assertRaisesRegex(ValueError, "2,147,516,416 shape pairs"):
                    BroadPhaseAllPairs(np.zeros(65537, dtype=np.int32), device=device)

    def test_explicit_large_pair_warning_thresholds(self):
        """Warn only when total and busiest-world pair thresholds are met."""
        cases = (
            ("total boundary", [0, 3, 1], 3, False, 0),
            ("below world threshold", [0, 2, 2], 4, False, 1),
            ("multiworld prefix", [0, 2, 3], 4, False, 1),
            ("world boundary", [0, 3, 1], 4, True, 1),
            ("shared globals", [1, 2, 1], 4, True, 1),
            ("many small worlds", [0, *([1] * 8)], 8, False, 1),
            ("global-only worlds", [4, 0, 0, 0], 4, True, 1),
            ("no regular worlds", [4], 4, True, 0),
            ("single world", [0, 4], 4, True, 0),
        )
        with (
            mock.patch.object(broad_phase_nxn, "_EXPLICIT_LARGE_PAIR_COUNT_TOTAL", 3),
            mock.patch.object(broad_phase_nxn, "_EXPLICIT_LARGE_PAIR_COUNT_PER_WORLD", 3),
            mock.patch.object(wp, "launch", side_effect=AssertionError("Launched warning kernel")),
        ):
            for device in get_test_devices():
                for label, counts, count, expected_warning, expected_reads in cases:
                    worlds = wp.array(np.repeat(np.arange(len(counts)) - 1, 2), dtype=wp.int32, device=device)
                    pairs = np.repeat(np.arange(0, 2 * len(counts), 2)[:, None] + [0, 1], counts, axis=0)
                    pairs = wp.array(pairs, dtype=wp.vec2i, device=device)[:count]
                    with (
                        self.subTest(device=device, case=label),
                        mock.patch.object(pairs, "numpy", wraps=pairs.numpy) as read_pairs,
                        mock.patch.object(worlds, "numpy", wraps=worlds.numpy) as read_worlds,
                        warnings.catch_warnings(record=True) as caught,
                    ):
                        warnings.filterwarnings("always", message="Explicit broad phase tests", category=NewtonWarning)
                        BroadPhaseExplicit()._warn_large_pair_count(pairs, worlds, len(counts) - 1)
                    self.assertEqual(len(caught), int(expected_warning))
                    self.assertEqual(read_pairs.call_count, expected_reads)
                    self.assertEqual(read_worlds.call_count, expected_reads)
                    if caught:
                        self.assertIn("broad_phase='sap'", str(caught[0].message))

    def test_sap_auto_sort_selection(self):
        """Select bounded tile sizes for small and medium-sized SAP worlds."""
        cases = (
            (0, "segmented", 0),
            (1, "tile", 32),
            (32, "tile", 32),
            (33, "tile", 64),
            (63, "tile", 64),
            (64, "tile", 128),
            (129, "tile", 256),
            (257, "tile", 512),
            (513, "segmented", 513),
        )
        for shape_count, expected_sort, expected_stride in cases:
            with self.subTest(shape_count=shape_count):
                shape_world = np.zeros(shape_count, dtype=np.int32)
                broad_phase = BroadPhaseSAP(shape_world, sort_type="auto", device="cpu")
                self.assertEqual(broad_phase.sort_type, expected_sort)
                self.assertEqual(broad_phase.max_shapes_per_world, expected_stride)

    def test_sap_single_segment_uses_radix_sort(self):
        """Use ordinary radix sorting when SAP has exactly one segment."""
        shape_count = 4
        device = wp.get_device()
        shape_lower = wp.full(shape_count, wp.vec3(-1.0), dtype=wp.vec3, device=device)
        shape_upper = wp.full(shape_count, wp.vec3(1.0), dtype=wp.vec3, device=device)
        # Exercise the all-global fast path's group filtering as well as sorting.
        shape_group = wp.array([0, 1, 1, -1], dtype=wp.int32, device=device)
        shape_world = wp.full(shape_count, -1, dtype=wp.int32, device=device)
        candidate_pair = wp.zeros(6, dtype=wp.vec2i, device=device)
        candidate_pair_count = wp.zeros(1, dtype=wp.int32, device=device)

        broad_phase = BroadPhaseSAP(shape_world, sort_type="segmented", device=device)
        self.assertEqual(broad_phase.world_count, 1)
        self.assertTrue(broad_phase._single_segment_identity_map)

        filtered_flags = np.full(shape_count, ShapeFlags.COLLIDE_SHAPES, dtype=np.int32)
        filtered_flags[1] = 0
        filtered_broad_phase = BroadPhaseSAP(
            shape_world,
            shape_flags=filtered_flags,
            sort_type="segmented",
            device=device,
        )
        self.assertFalse(filtered_broad_phase._single_segment_identity_map)

        with mock.patch.object(wp.utils, "radix_sort_pairs", wraps=wp.utils.radix_sort_pairs) as radix_sort:
            broad_phase.launch(
                shape_lower,
                shape_upper,
                None,
                shape_group,
                shape_world,
                shape_count,
                candidate_pair,
                candidate_pair_count,
                device=device,
            )

        radix_sort.assert_called_once_with(
            keys=broad_phase.sap_projection_lower,
            values=broad_phase.sap_sort_index,
            count=broad_phase.max_shapes_per_world,
        )
        self.assertEqual(int(candidate_pair_count.numpy()[0]), 3)

    def test_sap_broadphase_auto(self):
        """Generate correct SAP pairs with automatic sort selection."""
        for shape_count in (2, 31, 33, 63, 70, 150, 300):
            with self.subTest(shape_count=shape_count):
                self._test_sap_broadphase_impl("auto", shape_count)

    def test_sap_broadphase_multiple_worlds_auto(self):
        """Generate correct automatic-SAP pairs across multiple worlds."""
        self._test_sap_broadphase_multiple_worlds_impl("auto")

    def test_sap_broadphase_with_shape_flags_auto(self):
        """Respect shape flags when automatic SAP sorting is enabled."""
        self._test_sap_broadphase_with_shape_flags_impl("auto")

    def test_sap_edge_cases_auto(self):
        """Handle SAP edge cases with automatic sort selection."""
        self._test_sap_edge_cases_impl("auto")

    def test_tree_broadphase(self):
        """Generate the reference pairs with the implicit tree."""
        for shape_count in (2, 3, 33, 300):
            with self.subTest(shape_count=shape_count):
                self._test_sap_broadphase_impl("tree", shape_count)
        self._test_sap_broadphase_multiple_worlds_impl("tree")
        self._test_sap_broadphase_with_shape_flags_impl("tree")
        self._test_sap_edge_cases_impl("tree")

    def test_tree_respects_active_shape_prefix(self):
        """Exclude inactive shapes when reusing the tree for a shorter prefix."""
        for device in get_test_devices():
            with self.subTest(device=device):
                worlds = wp.array([0, -1, 0, 1, 1], dtype=wp.int32, device=device)
                lower = wp.zeros(5, dtype=wp.vec3, device=device)
                upper = wp.full(5, wp.vec3(1.0), dtype=wp.vec3, device=device)
                groups = wp.ones(5, dtype=wp.int32, device=device)
                pairs = wp.empty(10, dtype=wp.vec2i, device=device)
                count = wp.zeros(1, dtype=wp.int32, device=device)
                tree = _BroadPhaseImplicitTree(worlds)
                for active, expected in (
                    (2, {(0, 1)}),
                    (5, {(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (3, 4)}),
                    (0, set()),
                    (2, {(0, 1)}),
                ):
                    tree.launch(lower[:active], upper[:active], None, groups[:active], active, pairs, count)
                    actual = pairs.numpy()[: int(count.numpy()[0])]
                    self.assertEqual(len(actual), len(expected))
                    self.assertEqual({tuple(pair) for pair in actual}, expected)

                # Group zero disables arbitrary slots without changing world ranges.
                for group in (0, 1):
                    groups.assign(np.array([1, group, 1, 1, 1], dtype=np.int32))
                    tree.launch(lower, upper, None, groups, 5, pairs, count)
                    leaves = tree._leaf_shape.numpy()
                    self.assertEqual(1 in leaves, bool(group))
                    expected = {(0, 2), (3, 4)}
                    if group:
                        expected.update({(0, 1), (1, 2), (1, 3), (1, 4)})
                    actual = pairs.numpy()[: int(count.numpy()[0])]
                    self.assertEqual(sorted(map(tuple, actual)), sorted(expected))

    def test_tree_skips_invalid_bounds(self):
        """An invalid pose must not send spurious mesh pairs to the narrow phase."""
        for device in get_test_devices():
            with self.subTest(device=device):
                worlds = wp.zeros(3, dtype=wp.int32, device=device)
                bounds = np.zeros((3, 3), dtype=np.float32)
                bounds[1] = np.nan
                lower = wp.array(bounds, dtype=wp.vec3, device=device)
                upper = wp.array(bounds + 1.0, dtype=wp.vec3, device=device)
                groups = wp.ones(3, dtype=wp.int32, device=device)
                pairs = wp.empty(6, dtype=wp.vec2i, device=device)
                count = wp.zeros(1, dtype=wp.int32, device=device)
                tree = _BroadPhaseImplicitTree(worlds)
                motion = wp.array(bounds, dtype=wp.vec3, device=device)
                tree.launch(lower, upper, None, groups, 3, pairs, count, shape_displacement=motion)
                np.testing.assert_array_equal(pairs.numpy()[: int(count.numpy()[0])], [[0, 2]])

    def test_tree_accepts_sparse_world_ids(self):
        """Keep sparse worlds isolated and pair each one with global shapes."""
        device = wp.get_device()
        worlds = wp.array([0, 2147483647, -1, 2147483647], dtype=wp.int32, device=device)
        lower = wp.zeros(4, dtype=wp.vec3, device=device)
        upper = wp.full(4, wp.vec3(1.0), dtype=wp.vec3, device=device)
        groups = wp.ones(4, dtype=wp.int32, device=device)
        pairs = wp.empty(6, dtype=wp.vec2i, device=device)
        count = wp.zeros(1, dtype=wp.int32, device=device)
        _BroadPhaseImplicitTree(worlds).launch(lower, upper, None, groups, 4, pairs, count)
        actual = pairs.numpy()[: int(count.numpy()[0])]
        self.assertEqual(len(actual), 4)
        self.assertEqual({tuple(pair) for pair in actual}, {(0, 2), (1, 2), (1, 3), (2, 3)})

    def test_tree_ground_plane_preserves_morton_order(self):
        """Keep nearby shapes spatially sorted and retain their ground-plane pairs."""
        builder = ModelBuilder()
        plane = builder.add_ground_plane()
        boxes = []
        for x in (2.0, 0.0, 1.0):
            body = builder.add_link(xform=wp.transform(wp.vec3(x, 0.0, 0.2), wp.quat_identity()))
            boxes.append(builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25))
        for device in get_test_devices():
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                pipeline = CollisionPipeline(model, broad_phase="tree", shape_pairs_max=16, rigid_contact_max=32)
                pipeline.collide(model.state(), pipeline.contacts())
                count = int(pipeline.broad_phase_pair_count.numpy()[0])
                pairs = pipeline.broad_phase_shape_pairs.numpy()[:count]
                self.assertEqual(sorted(map(tuple, pairs)), [(plane, box) for box in boxes])
                leaves = pipeline.broad_phase._leaf_shape.numpy()
                self.assertEqual([leaf for leaf in leaves if leaf in boxes], [boxes[1], boxes[2], boxes[0]])

    def test_tree_matches_sap_on_coincident_worlds(self):
        """Match SAP pairs for many overlapping worlds with global shapes and all pair filters.

        Every world holds the same jittered boxes at the same place, so world runs and
        global shapes share tree nodes and only the world ranges keep worlds apart.
        """
        device = wp.get_device()
        rng = np.random.default_rng(7)
        world_count, per_world, global_count = 37, 11, 3
        world_shapes = world_count * per_world
        count = world_shapes + global_count
        centers = np.tile(rng.random((per_world, 3)), (world_count, 1)) + rng.normal(0.0, 0.01, (world_shapes, 3))
        centers = np.vstack([centers, rng.random((global_count, 3))])
        half = rng.uniform(0.05, 0.3, (count, 3))
        worlds = np.append(np.repeat(np.arange(world_count), per_world), [-1] * global_count).astype(np.int32)
        # Shapes 0 and 1 share a body, some shapes are static, and two pairs are excluded.
        shape_body = np.arange(count, dtype=np.int32)
        shape_body[1] = 0
        shape_body[rng.choice(count, 20, replace=False)] = -1
        shape_world = wp.array(worlds, device=device)
        args = (
            wp.array(centers - half, dtype=wp.vec3, device=device),
            wp.array(centers + half, dtype=wp.vec3, device=device),
            wp.array(rng.uniform(0.0, 0.05, count).astype(np.float32), device=device),
            wp.array(rng.choice([-1, 1, 2], count).astype(np.int32), device=device),
        )
        kwargs = {
            "filter_pairs": wp.array([(0, 2), (3, per_world + 3)], dtype=wp.vec2i, device=device),
            "shape_body": wp.array(shape_body, device=device),
            "body_flags": wp.zeros(count, dtype=wp.int32, device=device),
            "shape_displacement": wp.array(rng.normal(0.0, 0.1, (count, 3)), dtype=wp.vec3, device=device),
        }
        results = []
        for broad_phase in (BroadPhaseSAP(shape_world), _BroadPhaseImplicitTree(shape_world)):
            pairs = wp.zeros(count * count, dtype=wp.vec2i, device=device)
            pair_count = wp.zeros(1, dtype=wp.int32, device=device)
            world_args = (shape_world,) if isinstance(broad_phase, BroadPhaseSAP) else ()
            broad_phase.launch(*args, *world_args, count, pairs, pair_count, device=device, **kwargs)
            found = pairs.numpy()[: int(pair_count.numpy()[0])]
            results.append({tuple(pair) for pair in found})
            self.assertEqual(len(results[-1]), len(found))
        self.assertGreater(len(results[0]), world_shapes)
        self.assertEqual(results[1], results[0])

    def test_tree_graph_capture_follows_moving_shapes(self):
        """Replay a captured tree launch after the shapes moved."""
        device = wp.get_device()
        if not device.is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        count = 64
        centers = np.zeros((count, 3), dtype=np.float32)
        centers[:, 0] = np.arange(count) // 2
        lower = wp.array(centers - 0.1, dtype=wp.vec3, device=device)
        upper = wp.array(centers + 0.1, dtype=wp.vec3, device=device)
        groups = wp.ones(count, dtype=wp.int32, device=device)
        worlds = wp.zeros(count, dtype=wp.int32, device=device)
        pairs = wp.empty(count, dtype=wp.vec2i, device=device)
        pair_count = wp.zeros(1, dtype=wp.int32, device=device)
        broad_phase = _BroadPhaseImplicitTree(worlds)
        with wp.ScopedCapture(device=device) as capture:
            broad_phase.launch(lower, upper, None, groups, count, pairs, pair_count)
        for _ in range(2):
            wp.capture_launch(capture.graph)
            expected = {
                (i, j) for i in range(count) for j in range(i + 1, count) if abs(centers[i, 0] - centers[j, 0]) < 0.2
            }
            self.assertEqual({tuple(pair) for pair in pairs.numpy()[: int(pair_count.numpy()[0])]}, expected)
            # Move every odd shape onto the next pair.
            centers[1::2, 0] = np.minimum(centers[1::2, 0] + 1.0, count // 2 - 1)
            lower.assign(centers - 0.1)
            upper.assign(centers + 0.1)

    def test_sap_chunk_advance_avoids_int32_overflow(self):
        """Stop dense SAP scheduling before the next chunk would overflow."""
        result = wp.empty(1, dtype=wp.int32)
        wp.launch(
            _test_advance_sap_chunk_base,
            dim=1,
            inputs=[2_147_418_112, 262_140, 2_147_483_647, result],
        )
        self.assertEqual(int(result.numpy()[0]), 2_147_483_647)

        wp.launch(_test_advance_sap_chunk_base, dim=1, inputs=[100, 16, 1_000, result])
        self.assertEqual(int(result.numpy()[0]), 116)

    def test_public_launch_previous_positional_layout(self):
        """Preserve the previous positional layout of public launch methods."""
        device = wp.get_device()
        shape_lower = wp.array([wp.vec3(-1.0), wp.vec3(-0.5)], dtype=wp.vec3, device=device)
        shape_upper = wp.array([wp.vec3(1.0), wp.vec3(0.5)], dtype=wp.vec3, device=device)
        shape_group = wp.ones(2, dtype=wp.int32, device=device)
        shape_world = wp.zeros(2, dtype=wp.int32, device=device)
        candidate_pair = wp.zeros(1, dtype=wp.vec2i, device=device)
        candidate_pair_count = wp.zeros(1, dtype=wp.int32, device=device)

        BroadPhaseAllPairs(shape_world, device=device).launch(
            shape_lower,
            shape_upper,
            None,
            shape_group,
            shape_world,
            2,
            candidate_pair,
            candidate_pair_count,
            device,
            None,
            None,
            False,
        )
        self.assertEqual(int(candidate_pair_count.numpy()[0]), 1)

        explicit_pairs = wp.array([(0, 1)], dtype=wp.vec2i, device=device)
        BroadPhaseExplicit().launch(
            shape_lower,
            shape_upper,
            None,
            explicit_pairs,
            1,
            candidate_pair,
            candidate_pair_count,
            device,
            False,
        )
        self.assertEqual(int(candidate_pair_count.numpy()[0]), 1)

        BroadPhaseSAP(shape_world, device=device).launch(
            shape_lower,
            shape_upper,
            None,
            shape_group,
            shape_world,
            2,
            candidate_pair,
            candidate_pair_count,
            device,
            None,
            None,
            False,
        )
        self.assertEqual(int(candidate_pair_count.numpy()[0]), 1)

    def test_sap_adaptive_chunk_enumerates_dense_pairs(self):
        """Verify adaptive SAP chunks enumerate every overlapping pair exactly once."""
        device = wp.get_device()
        shape_count = 32
        expected_count = shape_count * (shape_count - 1) // 2
        shape_lower = wp.full(shape_count, wp.vec3(-1.0), dtype=wp.vec3, device=device)
        shape_upper = wp.full(shape_count, wp.vec3(1.0), dtype=wp.vec3, device=device)
        shape_group = wp.ones(shape_count, dtype=wp.int32, device=device)
        shape_world = wp.zeros(shape_count, dtype=wp.int32, device=device)
        candidate_pair = wp.zeros(expected_count, dtype=wp.vec2i, device=device)
        candidate_pair_count = wp.zeros(1, dtype=wp.int32, device=device)

        BroadPhaseSAP(shape_world, device=device).launch(
            shape_lower,
            shape_upper,
            None,
            shape_group,
            shape_world,
            shape_count,
            candidate_pair,
            candidate_pair_count,
            device=device,
        )

        count = int(candidate_pair_count.numpy()[0])
        self.assertEqual(count, expected_count)
        actual_pairs = {tuple(pair) for pair in candidate_pair.numpy()[:count]}
        expected_pairs = {(i, j) for i in range(shape_count) for j in range(i + 1, shape_count)}
        self.assertEqual(actual_pairs, expected_pairs)

    def test_swept_aabb_requires_simultaneous_overlap(self):
        """Reject swept-union overlap unless both AABBs overlap at one time."""
        device = wp.get_device()
        shape_world = wp.zeros(2, dtype=wp.int32, device=device)
        shape_group = wp.ones(2, dtype=wp.int32, device=device)
        explicit_pairs = wp.array([(0, 1)], dtype=wp.vec2i, device=device)
        candidate_pair = wp.zeros(1, dtype=wp.vec2i, device=device)
        candidate_pair_count = wp.zeros(1, dtype=wp.int32, device=device)

        def launch(broad_phase, lower, upper, displacement):
            if isinstance(broad_phase, BroadPhaseExplicit):
                broad_phase.launch(
                    lower,
                    upper,
                    None,
                    explicit_pairs,
                    1,
                    candidate_pair,
                    candidate_pair_count,
                    device,
                    shape_displacement=displacement,
                )
            else:
                world_args = () if isinstance(broad_phase, _BroadPhaseImplicitTree) else (shape_world,)
                broad_phase.launch(
                    lower,
                    upper,
                    None,
                    shape_group,
                    *world_args,
                    2,
                    candidate_pair,
                    candidate_pair_count,
                    device=device,
                    shape_displacement=displacement,
                )
            return int(candidate_pair_count.numpy()[0])

        half_extent = wp.vec3(0.1)
        lower = wp.array([-half_extent, wp.vec3(0.5, -0.5, 0.0) - half_extent], dtype=wp.vec3, device=device)
        upper = wp.array([half_extent, wp.vec3(0.5, -0.5, 0.0) + half_extent], dtype=wp.vec3, device=device)
        same_displacement = wp.array([wp.vec3(1.0, 1.0, 0.0), wp.vec3(1.0, 1.0, 0.0)], dtype=wp.vec3, device=device)
        union_lower = wp.array([-half_extent, wp.vec3(0.5, -0.5, 0.0) - half_extent], dtype=wp.vec3, device=device)
        union_upper = wp.array(
            [wp.vec3(1.0, 1.0, 0.0) + half_extent, wp.vec3(1.5, 0.5, 0.0) + half_extent],
            dtype=wp.vec3,
            device=device,
        )

        colliding_lower = wp.array([-half_extent, wp.vec3(1.0, 1.0, 0.0) - half_extent], dtype=wp.vec3, device=device)
        colliding_upper = wp.array([half_extent, wp.vec3(1.0, 1.0, 0.0) + half_extent], dtype=wp.vec3, device=device)
        colliding_displacement = wp.array([wp.vec3(1.0, 1.0, 0.0), wp.vec3(0.0)], dtype=wp.vec3, device=device)

        for broad_phase in (
            BroadPhaseAllPairs(shape_world, device=device),
            BroadPhaseSAP(shape_world, device=device),
            _BroadPhaseImplicitTree(shape_world, device=device),
            BroadPhaseExplicit(),
        ):
            with self.subTest(broad_phase=type(broad_phase).__name__):
                self.assertEqual(launch(broad_phase, union_lower, union_upper, None), 1)
                self.assertEqual(launch(broad_phase, lower, upper, same_displacement), 0)
                self.assertEqual(launch(broad_phase, colliding_lower, colliding_upper, colliding_displacement), 1)

        fast_lower = wp.array([-half_extent, wp.vec3(0.4, 0.0, 0.0) - half_extent], dtype=wp.vec3, device=device)
        fast_upper = wp.array([half_extent, wp.vec3(0.4, 0.0, 0.0) + half_extent], dtype=wp.vec3, device=device)
        fast_displacement = wp.array([wp.vec3(2.0, 0.0, 0.0), wp.vec3(1.7, 0.0, 0.0)], dtype=wp.vec3, device=device)
        BroadPhaseSAP(shape_world, device=device).launch(
            fast_lower,
            fast_upper,
            None,
            shape_group,
            shape_world,
            2,
            candidate_pair,
            candidate_pair_count,
            device,
            shape_displacement=fast_displacement,
            sort_axis_displacement_limit=0.25,
        )
        self.assertEqual(int(candidate_pair_count.numpy()[0]), 1)

    def test_shape_displacement_length_validation(self):
        """Reject shape displacements whose length differs from the shape bounds."""
        device = wp.get_device()
        shape_lower = wp.zeros(2, dtype=wp.vec3, device=device)
        shape_upper = wp.ones(2, dtype=wp.vec3, device=device)
        shape_group = wp.ones(2, dtype=wp.int32, device=device)
        shape_world = wp.zeros(2, dtype=wp.int32, device=device)
        shape_displacement = wp.zeros(1, dtype=wp.vec3, device=device)
        candidate_pair = wp.zeros(1, dtype=wp.vec2i, device=device)
        candidate_pair_count = wp.zeros(1, dtype=wp.int32, device=device)

        for broad_phase in (
            BroadPhaseAllPairs(shape_world, device=device),
            BroadPhaseSAP(shape_world, device=device),
        ):
            with (
                self.subTest(broad_phase=type(broad_phase).__name__),
                self.assertRaisesRegex(ValueError, "shape_displacement length must match"),
            ):
                broad_phase.launch(
                    shape_lower,
                    shape_upper,
                    None,
                    shape_group,
                    shape_world,
                    2,
                    candidate_pair,
                    candidate_pair_count,
                    device,
                    shape_displacement=shape_displacement,
                )

        with self.assertRaisesRegex(ValueError, "shape_displacement length must match"):
            BroadPhaseExplicit().launch(
                shape_lower,
                shape_upper,
                None,
                wp.array([(0, 1)], dtype=wp.vec2i, device=device),
                1,
                candidate_pair,
                candidate_pair_count,
                device,
                shape_displacement=shape_displacement,
            )

        BroadPhaseSAP(shape_world, device=device).launch(
            shape_lower,
            shape_upper,
            None,
            shape_group,
            shape_world,
            1,
            candidate_pair,
            candidate_pair_count,
            device,
        )
        self.assertEqual(int(candidate_pair_count.numpy()[0]), 0)

    def test_nxn_broadphase(self):
        verbose = False

        # Create random bounding boxes in min-max format
        ngeom = 30

        # Generate random centers and sizes using the new Generator API
        rng = np.random.Generator(np.random.PCG64(42))

        centers = rng.random((ngeom, 3)) * 3.0
        sizes = rng.random((ngeom, 3)) * 2.0  # box half-extent up to 1.0 in each direction
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)
        num_groups = 5  # The zero group does not need to be counted
        np_collision_group = rng.integers(1, num_groups + 1, size=ngeom, dtype=np.int32)

        # Overwrite n random elements with -1
        minus_one_count = int(sqrt(ngeom))  # Number of elements to overwrite with -1
        random_indices = rng.choice(ngeom, size=minus_one_count, replace=False)
        np_collision_group[random_indices] = -1

        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower, geom_bounding_box_upper, np_geom_cutoff, np_collision_group
        )

        if verbose:
            print("Numpy contact pairs:")
            for i, pair in enumerate(pairs_np):
                body_a, body_b = pair
                group_a = np_collision_group[body_a]
                group_b = np_collision_group[body_b]
                print(f"  Pair {i}: bodies ({body_a}, {body_b}) with collision groups ({group_a}, {group_b})")

        # The number of elements in the lower triangular part of an n x n matrix (excluding the diagonal)
        # is given by n * (n - 1) // 2
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2

        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        candidate_pair_count = wp.array(
            [
                0,
            ],
            dtype=wp.int32,
        )
        max_candidate_pair = num_lower_tri_elements
        candidate_pair = wp.array(np.zeros((max_candidate_pair, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Create shape world array with all shapes in global world (-1)
        shape_world = wp.array(np.full(ngeom, 0, dtype=np.int32), dtype=wp.int32)

        # Initialize BroadPhaseAllPairs with shape_world (which represents world grouping)
        nxn_broadphase = BroadPhaseAllPairs(shape_world)

        nxn_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            shape_world,
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        pairs_wp = candidate_pair.numpy()
        candidate_pair_count = candidate_pair_count.numpy()[0]

        if verbose:
            print("Warp contact pairs:")
            for i in range(candidate_pair_count):
                pair = pairs_wp[i]
                body_a, body_b = pair[0], pair[1]
                group_a = np_collision_group[body_a]
                group_b = np_collision_group[body_b]
                print(f"  Pair {i}: bodies ({body_a}, {body_b}) with collision groups ({group_a}, {group_b})")

            print("Checking if bounding boxes actually overlap:")
            for i in range(candidate_pair_count):
                pair = pairs_wp[i]
                body_a, body_b = pair[0], pair[1]

                # Get bounding boxes for both bodies
                box_a_lower = geom_bounding_box_lower[body_a]
                box_a_upper = geom_bounding_box_upper[body_a]
                box_b_lower = geom_bounding_box_lower[body_b]
                box_b_upper = geom_bounding_box_upper[body_b]

                # Get cutoffs for both bodies
                cutoff_a = np_geom_cutoff[body_a]
                cutoff_b = np_geom_cutoff[body_b]

                # Check overlap using the function
                overlap = check_aabb_overlap_host(
                    wp.vec3(box_a_lower[0], box_a_lower[1], box_a_lower[2]),
                    wp.vec3(box_a_upper[0], box_a_upper[1], box_a_upper[2]),
                    cutoff_a,
                    wp.vec3(box_b_lower[0], box_b_lower[1], box_b_lower[2]),
                    wp.vec3(box_b_upper[0], box_b_upper[1], box_b_upper[2]),
                    cutoff_b,
                )

                print(f"  Pair {i}: bodies ({body_a}, {body_b}) - overlap: {overlap}")

        if len(pairs_np) != candidate_pair_count:
            print(f"len(pairs_np)={len(pairs_np)}, candidate_pair_count={candidate_pair_count}")
            assert len(pairs_np) == candidate_pair_count

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:candidate_pair_count]:
            assert tuple(pair) in pairs_np_set, f"Pair {tuple(pair)} from Warp not found in numpy pairs"

        if verbose:
            print(len(pairs_np))

    def test_nxn_broadphase_multiple_worlds(self):
        """Test NxN broad phase with objects in different worlds and mixed collision groups."""
        verbose = False

        # Create random bounding boxes in min-max format
        ngeom = 50
        world_count = 4  # We'll distribute objects across 4 different worlds

        # Generate random centers and sizes using the new Generator API
        rng = np.random.Generator(np.random.PCG64(123))

        centers = rng.random((ngeom, 3)) * 5.0
        sizes = rng.random((ngeom, 3)) * 1.5  # box half-extent up to 1.5 in each direction
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)

        # Randomly assign collision groups (including some negative ones for shared entities)
        num_groups = 5
        np_collision_group = rng.integers(1, num_groups + 1, size=ngeom, dtype=np.int32)

        # Make some entities shared (negative collision group)
        num_shared = int(sqrt(ngeom))
        shared_indices = rng.choice(ngeom, size=num_shared, replace=False)
        np_collision_group[shared_indices] = -1

        # Randomly distribute objects across worlds
        # Some objects in specific worlds (0, 1, 2, 3), some global (-1)
        np_shape_world = rng.integers(0, world_count, size=ngeom, dtype=np.int32)

        # Make some entities global (world -1) - they should collide with all worlds
        num_global = max(3, ngeom // 10)
        global_indices = rng.choice(ngeom, size=num_global, replace=False)
        np_shape_world[global_indices] = -1

        if verbose:
            print("\nTest setup:")
            print(f"  Total geometries: {ngeom}")
            print(f"  Number of worlds: {world_count}")
            print(f"  Global entities (world=-1): {num_global}")
            print(f"  Shared entities (group=-1): {num_shared}")
            print("\nWorld distribution:")
            for world_id in range(-1, world_count):
                count = np.sum(np_shape_world == world_id)
                print(f"  World {world_id}: {count} objects")
            print("\nCollision group distribution:")
            unique_groups = np.unique(np_collision_group)
            for group in unique_groups:
                count = np.sum(np_collision_group == group)
                print(f"  Group {group}: {count} objects")

        # Compute expected pairs using numpy
        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower, geom_bounding_box_upper, np_geom_cutoff, np_collision_group, np_shape_world
        )

        if verbose:
            print(f"\nExpected number of pairs: {len(pairs_np)}")
            if len(pairs_np) <= 20:
                print("Numpy contact pairs:")
                for i, pair in enumerate(pairs_np):
                    body_a, body_b = pair
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    print(
                        f"  Pair {i}: bodies ({body_a}, {body_b}) "
                        f"worlds ({world_a}, {world_b}) groups ({group_a}, {group_b})"
                    )

        # Setup Warp arrays
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2
        max_candidate_pair = num_lower_tri_elements

        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        shape_world = wp.array(np_shape_world, dtype=wp.int32)
        candidate_pair_count = wp.array([0], dtype=wp.int32)
        candidate_pair = wp.array(np.zeros((max_candidate_pair, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Initialize BroadPhaseAllPairs with shape_world for precomputation
        nxn_broadphase = BroadPhaseAllPairs(shape_world)

        if verbose:
            print("\nPrecomputed world map info:")
            print(f"  Number of kernel threads: {nxn_broadphase.num_kernel_threads}")
            print(f"  World slice ends: {nxn_broadphase.world_slice_ends.numpy()}")
            print(f"  World cumsum lower tri: {nxn_broadphase.world_cumsum_lower_tri.numpy()}")

        # Launch broad phase
        nxn_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            shape_world,
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        # Get results
        pairs_wp = candidate_pair.numpy()
        num_candidate_pair_result = candidate_pair_count.numpy()[0]

        if verbose:
            print(f"\nWarp found {num_candidate_pair_result} pairs")
            if num_candidate_pair_result <= 20:
                print("Warp contact pairs:")
                for i in range(num_candidate_pair_result):
                    pair = pairs_wp[i]
                    body_a, body_b = pair[0], pair[1]
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    print(
                        f"  Pair {i}: bodies ({body_a}, {body_b}) "
                        f"worlds ({world_a}, {world_b}) groups ({group_a}, {group_b})"
                    )

        # Verify results
        if len(pairs_np) != num_candidate_pair_result:
            print(f"\nMismatch: Expected {len(pairs_np)} pairs, got {num_candidate_pair_result}")

            # Show missing or extra pairs for debugging
            pairs_np_set = {tuple(pair) for pair in pairs_np}
            pairs_wp_set = {tuple(pairs_wp[i]) for i in range(num_candidate_pair_result)}

            missing = pairs_np_set - pairs_wp_set
            extra = pairs_wp_set - pairs_np_set

            if missing:
                print(f"Missing pairs ({len(missing)}):")
                for pair in list(missing)[:10]:
                    body_a, body_b = pair
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    print(f"  {pair}: worlds ({world_a}, {world_b}) groups ({group_a}, {group_b})")

            if extra:
                print(f"Extra pairs ({len(extra)}):")
                for pair in list(extra)[:10]:
                    body_a, body_b = pair
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    print(f"  {pair}: worlds ({world_a}, {world_b}) groups ({group_a}, {group_b})")

            assert len(pairs_np) == num_candidate_pair_result

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:num_candidate_pair_result]:
            assert tuple(pair) in pairs_np_set, f"Pair {tuple(pair)} from Warp not found in numpy pairs"

        if verbose:
            print(f"\nTest passed! All {len(pairs_np)} pairs matched.")

    def test_nxn_broadphase_with_shape_flags(self):
        """Test NxN broad phase with ShapeFlags filtering.

        This test verifies that:
        - Shapes without COLLIDE_SHAPES flag are correctly filtered out
        - Filtering works correctly with multiple worlds
        - num_regular_worlds is correctly computed after filtering (tests bug fix)
        - Edge case: filtering out all positive-world geometries but keeping -1 (tests critical bug)
        """
        verbose = False

        # Create random bounding boxes in min-max format
        ngeom = 50
        world_count = 4  # We'll distribute objects across 4 different worlds

        # Generate random centers and sizes using the new Generator API
        rng = np.random.Generator(np.random.PCG64(456))

        centers = rng.random((ngeom, 3)) * 5.0
        sizes = rng.random((ngeom, 3)) * 1.5  # box half-extent up to 1.5 in each direction
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)

        # Randomly assign collision groups
        num_groups = 5
        np_collision_group = rng.integers(1, num_groups + 1, size=ngeom, dtype=np.int32)

        # Make some entities shared (negative collision group)
        num_shared = int(sqrt(ngeom))
        shared_indices = rng.choice(ngeom, size=num_shared, replace=False)
        np_collision_group[shared_indices] = -1

        # Randomly distribute objects across worlds
        # Some objects in specific worlds (0, 1, 2, 3), some global (-1)
        np_shape_world = rng.integers(0, world_count, size=ngeom, dtype=np.int32)

        # Make some entities global (world -1) - they should collide with all worlds
        num_global = max(3, ngeom // 10)
        global_indices = rng.choice(ngeom, size=num_global, replace=False)
        np_shape_world[global_indices] = -1

        # Create shape flags: some geometries will be visual-only (no COLLIDE_SHAPES flag)
        # Critical test case: filter out all positive-world geometries, keep only -1
        np_shape_flags = np.zeros(ngeom, dtype=np.int32)

        # Assign flags: ~70% will have COLLIDE_SHAPES flag, 30% will be visual-only
        colliding_indices = rng.choice(ngeom, size=int(0.7 * ngeom), replace=False)
        np_shape_flags[colliding_indices] = ShapeFlags.COLLIDE_SHAPES

        # Also set VISIBLE flag on some for completeness
        visible_indices = rng.choice(ngeom, size=int(0.8 * ngeom), replace=False)
        np_shape_flags[visible_indices] |= ShapeFlags.VISIBLE

        # CRITICAL TEST CASE: Filter out all geometries from world 0 (but keep world -1)
        # This tests the bug where num_regular_worlds was computed incorrectly after filtering
        world_0_mask = np_shape_world == 0
        np_shape_flags[world_0_mask] = 0  # Remove COLLIDE_SHAPES from all world 0 geometries

        # Count how many colliding geometries remain after filtering
        colliding_mask = (np_shape_flags & ShapeFlags.COLLIDE_SHAPES) != 0
        num_colliding = np.sum(colliding_mask)

        if verbose:
            print("\nTest setup with ShapeFlags:")
            print(f"  Total geometries: {ngeom}")
            print(f"  Geometries with COLLIDE_SHAPES flag: {num_colliding}")
            print(f"  Geometries filtered out: {ngeom - num_colliding}")
            print(f"  Number of worlds: {world_count}")
            print(f"  Global entities (world=-1): {num_global}")
            print(f"  World 0 geometries filtered: {np.sum(world_0_mask)}")
            print("\nWorld distribution (after filtering):")
            for world_id in range(-1, world_count):
                count_total = np.sum(np_shape_world == world_id)
                count_colliding = np.sum((np_shape_world == world_id) & colliding_mask)
                print(f"  World {world_id}: {count_total} total, {count_colliding} colliding")

        # Compute expected pairs using numpy (with shape flags filtering)
        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower,
            geom_bounding_box_upper,
            np_geom_cutoff,
            np_collision_group,
            np_shape_world,
            np_shape_flags,
        )

        if verbose:
            print(f"\nExpected number of pairs (after flag filtering): {len(pairs_np)}")
            if len(pairs_np) <= 20:
                print("Numpy contact pairs:")
                for i, pair in enumerate(pairs_np):
                    body_a, body_b = pair
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    flag_a, flag_b = np_shape_flags[body_a], np_shape_flags[body_b]
                    print(
                        f"  Pair {i}: bodies ({body_a}, {body_b}) "
                        f"worlds ({world_a}, {world_b}) groups ({group_a}, {group_b}) "
                        f"flags ({flag_a}, {flag_b})"
                    )

        # Setup Warp arrays
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2
        max_candidate_pair = num_lower_tri_elements

        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        shape_world = wp.array(np_shape_world, dtype=wp.int32)
        shape_flags = wp.array(np_shape_flags, dtype=wp.int32)
        candidate_pair_count = wp.array([0], dtype=wp.int32)
        candidate_pair = wp.array(np.zeros((max_candidate_pair, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Initialize BroadPhaseAllPairs with shape_world AND shape_flags
        nxn_broadphase = BroadPhaseAllPairs(shape_world, shape_flags=shape_flags)

        if verbose:
            print("\nPrecomputed world map info (with flags):")
            print(f"  Number of kernel threads: {nxn_broadphase.num_kernel_threads}")
            print(f"  Number of regular worlds: {nxn_broadphase.num_regular_worlds}")
            print(f"  World slice ends: {nxn_broadphase.world_slice_ends.numpy()}")
            print(f"  World cumsum lower tri: {nxn_broadphase.world_cumsum_lower_tri.numpy()}")

        # Verify num_regular_worlds is correct after filtering
        # It should be the number of worlds that have at least one colliding geometry
        colliding_worlds = np.unique(np_shape_world[colliding_mask])
        colliding_worlds = colliding_worlds[colliding_worlds >= 0]  # Exclude -1
        expected_num_regular_worlds = len(colliding_worlds)

        self.assertEqual(
            nxn_broadphase.num_regular_worlds,
            expected_num_regular_worlds,
            f"num_regular_worlds mismatch: expected {expected_num_regular_worlds} "
            f"(after filtering), got {nxn_broadphase.num_regular_worlds}",
        )

        # Launch broad phase
        nxn_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            shape_world,
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        # Get results
        pairs_wp = candidate_pair.numpy()
        num_candidate_pair_result = candidate_pair_count.numpy()[0]

        if verbose:
            print(f"\nWarp found {num_candidate_pair_result} pairs")
            if num_candidate_pair_result <= 20:
                print("Warp contact pairs:")
                for i in range(num_candidate_pair_result):
                    pair = pairs_wp[i]
                    body_a, body_b = pair[0], pair[1]
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    flag_a, flag_b = np_shape_flags[body_a], np_shape_flags[body_b]
                    print(
                        f"  Pair {i}: bodies ({body_a}, {body_b}) "
                        f"worlds ({world_a}, {world_b}) groups ({group_a}, {group_b}) "
                        f"flags ({flag_a}, {flag_b})"
                    )

        # Verify results
        if len(pairs_np) != num_candidate_pair_result:
            print(f"\nMismatch: Expected {len(pairs_np)} pairs, got {num_candidate_pair_result}")

            # Show missing or extra pairs for debugging
            pairs_np_set = {tuple(pair) for pair in pairs_np}
            pairs_wp_set = {tuple(pairs_wp[i]) for i in range(num_candidate_pair_result)}

            missing = pairs_np_set - pairs_wp_set
            extra = pairs_wp_set - pairs_np_set

            if missing:
                print(f"Missing pairs ({len(missing)}):")
                for pair in list(missing)[:10]:
                    body_a, body_b = pair
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    flag_a, flag_b = np_shape_flags[body_a], np_shape_flags[body_b]
                    print(
                        f"  {pair}: worlds ({world_a}, {world_b}) groups ({group_a}, {group_b}) "
                        f"flags ({flag_a}, {flag_b})"
                    )

            if extra:
                print(f"Extra pairs ({len(extra)}):")
                for pair in list(extra)[:10]:
                    body_a, body_b = pair
                    world_a, world_b = np_shape_world[body_a], np_shape_world[body_b]
                    group_a, group_b = np_collision_group[body_a], np_collision_group[body_b]
                    flag_a, flag_b = np_shape_flags[body_a], np_shape_flags[body_b]
                    print(
                        f"  {pair}: worlds ({world_a}, {world_b}) groups ({group_a}, {group_b}) "
                        f"flags ({flag_a}, {flag_b})"
                    )

            assert len(pairs_np) == num_candidate_pair_result

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:num_candidate_pair_result]:
            assert tuple(pair) in pairs_np_set, f"Pair {tuple(pair)} from Warp not found in numpy pairs"

        # Verify that no pairs contain filtered-out geometries
        for pair in pairs_wp[:num_candidate_pair_result]:
            body_a, body_b = pair[0], pair[1]
            flag_a = np_shape_flags[body_a]
            flag_b = np_shape_flags[body_b]
            assert (flag_a & ShapeFlags.COLLIDE_SHAPES) != 0, (
                f"Pair contains filtered geometry {body_a} with flag {flag_a}"
            )
            assert (flag_b & ShapeFlags.COLLIDE_SHAPES) != 0, (
                f"Pair contains filtered geometry {body_b} with flag {flag_b}"
            )

        if verbose:
            print(f"\nTest passed! All {len(pairs_np)} pairs matched, no filtered geometries included.")

    def test_explicit_pairs_broadphase(self):
        verbose = False

        # Create random bounding boxes in min-max format
        ngeom = 30

        # Generate random centers and sizes using the new Generator API
        rng = np.random.Generator(np.random.PCG64(42))

        centers = rng.random((ngeom, 3)) * 3.0
        sizes = rng.random((ngeom, 3)) * 2.0  # box half-extent up to 1.0 in each direction
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)

        # Create explicit pairs to check - we'll take a subset of all possible pairs
        # For example, check pairs (0,1), (1,2), (2,3), etc.
        num_pairs_to_check = ngeom - 1
        explicit_pairs = np.array([(i, i + 1) for i in range(num_pairs_to_check)], dtype=np.int32)

        # Get ground truth overlaps for these explicit pairs
        pairs_np = []
        for pair in explicit_pairs:
            body_a, body_b = pair[0], pair[1]

            # Get bounding boxes for both bodies
            box_a_lower = geom_bounding_box_lower[body_a]
            box_a_upper = geom_bounding_box_upper[body_a]
            box_b_lower = geom_bounding_box_lower[body_b]
            box_b_upper = geom_bounding_box_upper[body_b]

            # Get cutoffs for both bodies
            cutoff_a = np_geom_cutoff[body_a]
            cutoff_b = np_geom_cutoff[body_b]

            # Check overlap using the function
            if check_aabb_overlap_host(
                wp.vec3(box_a_lower[0], box_a_lower[1], box_a_lower[2]),
                wp.vec3(box_a_upper[0], box_a_upper[1], box_a_upper[2]),
                cutoff_a,
                wp.vec3(box_b_lower[0], box_b_lower[1], box_b_lower[2]),
                wp.vec3(box_b_upper[0], box_b_upper[1], box_b_upper[2]),
                cutoff_b,
            ):
                pairs_np.append(tuple(pair))

        if verbose:
            print("Numpy contact pairs:")
            for i, pair in enumerate(pairs_np):
                print(f"  Pair {i}: bodies {pair}")

        # Convert data to Warp arrays
        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        explicit_pairs_wp = wp.array(explicit_pairs, dtype=wp.vec2i)
        candidate_pair_count = wp.array(
            [
                0,
            ],
            dtype=wp.int32,
        )
        max_candidate_pair = num_pairs_to_check
        candidate_pair = wp.array(np.zeros((max_candidate_pair, 2), dtype=np.int32), dtype=wp.vec2i)

        explicit_broadphase = BroadPhaseExplicit()

        explicit_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            explicit_pairs_wp,
            num_pairs_to_check,
            candidate_pair,
            candidate_pair_count,
        )

        pairs_wp = candidate_pair.numpy()
        candidate_pair_count = candidate_pair_count.numpy()[0]

        if verbose:
            print("Warp contact pairs:")
            for i in range(candidate_pair_count):
                pair = pairs_wp[i]
                print(f"  Pair {i}: bodies ({pair[0]}, {pair[1]})")

            print("Checking if bounding boxes actually overlap:")
            for i in range(candidate_pair_count):
                pair = pairs_wp[i]
                body_a, body_b = pair[0], pair[1]

                # Get bounding boxes for both bodies
                box_a_lower = geom_bounding_box_lower[body_a]
                box_a_upper = geom_bounding_box_upper[body_a]
                box_b_lower = geom_bounding_box_lower[body_b]
                box_b_upper = geom_bounding_box_upper[body_b]

                # Get cutoffs for both bodies
                cutoff_a = np_geom_cutoff[body_a]
                cutoff_b = np_geom_cutoff[body_b]

                # Check overlap using the function
                overlap = check_aabb_overlap_host(
                    wp.vec3(box_a_lower[0], box_a_lower[1], box_a_lower[2]),
                    wp.vec3(box_a_upper[0], box_a_upper[1], box_a_upper[2]),
                    cutoff_a,
                    wp.vec3(box_b_lower[0], box_b_lower[1], box_b_lower[2]),
                    wp.vec3(box_b_upper[0], box_b_upper[1], box_b_upper[2]),
                    cutoff_b,
                )

                print(f"  Pair {i}: bodies ({body_a}, {body_b}) - overlap: {overlap}")

        if len(pairs_np) != candidate_pair_count:
            print(f"len(pairs_np)={len(pairs_np)}, candidate_pair_count={candidate_pair_count}")
            assert len(pairs_np) == candidate_pair_count

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:candidate_pair_count]:
            assert tuple(pair) in pairs_np_set, f"Pair {tuple(pair)} from Warp not found in numpy pairs"

        if verbose:
            print(len(pairs_np))

    def _test_sap_broadphase_impl(self, sort_type, ngeom=30):
        verbose = False

        # Create random bounding boxes in min-max format

        # Generate random centers and sizes using the new Generator API
        rng = np.random.Generator(np.random.PCG64(42))

        centers = rng.random((ngeom, 3)) * 3.0
        sizes = rng.random((ngeom, 3)) * 2.0  # box half-extent up to 1.0 in each direction
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)
        num_groups = 5  # The zero group does not need to be counted
        np_collision_group = rng.integers(1, num_groups + 1, size=ngeom, dtype=np.int32)

        # Overwrite n random elements with -1
        minus_one_count = int(sqrt(ngeom))  # Number of elements to overwrite with -1
        random_indices = rng.choice(ngeom, size=minus_one_count, replace=False)
        np_collision_group[random_indices] = -1

        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower, geom_bounding_box_upper, np_geom_cutoff, np_collision_group
        )

        if verbose:
            print("Numpy contact pairs:")
            for i, pair in enumerate(pairs_np):
                body_a, body_b = pair
                group_a = np_collision_group[body_a]
                group_b = np_collision_group[body_b]
                print(f"  Pair {i}: bodies ({body_a}, {body_b}) with collision groups ({group_a}, {group_b})")

        # The number of elements in the lower triangular part of an n x n matrix (excluding the diagonal)
        # is given by n * (n - 1) // 2
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2

        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        candidate_pair_count = wp.array(
            [
                0,
            ],
            dtype=wp.int32,
        )
        max_candidate_pair = num_lower_tri_elements
        candidate_pair = wp.array(np.zeros((max_candidate_pair, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Create shape world array with all shapes in world 0
        shape_world = wp.array(np.full(ngeom, 0, dtype=np.int32), dtype=wp.int32)

        # Initialize BroadPhaseSAP with shape_world for precomputation
        sap_broadphase = _sorting_broad_phase(shape_world, sort_type)

        sap_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            *((shape_world,) if sort_type != "tree" else ()),
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        pairs_wp = candidate_pair.numpy()
        candidate_pair_count = candidate_pair_count.numpy()[0]

        if verbose:
            print("Warp contact pairs:")
            for i in range(candidate_pair_count):
                pair = pairs_wp[i]
                body_a, body_b = pair[0], pair[1]
                group_a = np_collision_group[body_a]
                group_b = np_collision_group[body_b]
                print(f"  Pair {i}: bodies ({body_a}, {body_b}) with collision groups ({group_a}, {group_b})")

            print("Checking if bounding boxes actually overlap:")
            for i in range(candidate_pair_count):
                pair = pairs_wp[i]
                body_a, body_b = pair[0], pair[1]

                # Get bounding boxes for both bodies
                box_a_lower = geom_bounding_box_lower[body_a]
                box_a_upper = geom_bounding_box_upper[body_a]
                box_b_lower = geom_bounding_box_lower[body_b]
                box_b_upper = geom_bounding_box_upper[body_b]

                # Get cutoffs for both bodies
                cutoff_a = np_geom_cutoff[body_a]
                cutoff_b = np_geom_cutoff[body_b]

                # Check overlap using the function
                overlap = check_aabb_overlap_host(
                    wp.vec3(box_a_lower[0], box_a_lower[1], box_a_lower[2]),
                    wp.vec3(box_a_upper[0], box_a_upper[1], box_a_upper[2]),
                    cutoff_a,
                    wp.vec3(box_b_lower[0], box_b_lower[1], box_b_lower[2]),
                    wp.vec3(box_b_upper[0], box_b_upper[1], box_b_upper[2]),
                    cutoff_b,
                )

                print(f"  Pair {i}: bodies ({body_a}, {body_b}) - overlap: {overlap}")

        if len(pairs_np) != candidate_pair_count:
            print(f"len(pairs_np)={len(pairs_np)}, candidate_pair_count={candidate_pair_count}")
            # print("pairs_np:", pairs_np)
            # print("pairs_wp[:candidate_pair_count]:", pairs_wp[:candidate_pair_count])
            assert len(pairs_np) == candidate_pair_count

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:candidate_pair_count]:
            assert tuple(pair) in pairs_np_set, f"Pair {tuple(pair)} from Warp not found in numpy pairs"

        if verbose:
            print(len(pairs_np))

    def test_sap_broadphase_segmented(self):
        """Test SAP broad phase with segmented sort."""
        self._test_sap_broadphase_impl("segmented")

    def test_sap_broadphase_tile(self):
        """Test SAP broad phase with tile sort."""
        self._test_sap_broadphase_impl("tile")

    def _test_sap_broadphase_multiple_worlds_impl(self, sort_type):
        """Test SAP broad phase with objects in different worlds and mixed collision groups."""
        verbose = False

        # Create a scenario with multiple worlds
        ngeom = 40
        rng = np.random.Generator(np.random.PCG64(123))

        # Generate random centers and sizes
        centers = rng.random((ngeom, 3)) * 5.0
        sizes = rng.random((ngeom, 3)) * 1.5
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)

        # Create a mix of world IDs: some in world 0, some in world 1, some in world 2, some shared (-1)
        np_shape_world = np.zeros(ngeom, dtype=np.int32)

        # Distribute geometries across worlds
        world_0_count = ngeom // 3
        world_1_count = ngeom // 3

        np_shape_world[:world_0_count] = 0
        np_shape_world[world_0_count : world_0_count + world_1_count] = 1
        np_shape_world[world_0_count + world_1_count :] = -1  # Shared entities

        # Shuffle to make it more realistic
        rng.shuffle(np_shape_world)

        # Create collision groups (positive values for filtering within worlds)
        num_groups = 4
        np_collision_group = rng.integers(1, num_groups + 1, size=ngeom, dtype=np.int32)

        # Make some collision groups negative (shared across all worlds)
        minus_one_count = int(sqrt(ngeom))
        random_indices = rng.choice(ngeom, size=minus_one_count, replace=False)
        np_collision_group[random_indices] = -1

        if verbose:
            print("\nGeometry world assignments:")
            for i in range(ngeom):
                print(f"  Geom {i}: world={np_shape_world[i]}, collision_group={np_collision_group[i]}")

        # Find expected pairs using numpy
        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower, geom_bounding_box_upper, np_geom_cutoff, np_collision_group, np_shape_world
        )

        if verbose:
            print(f"\nNumpy found {len(pairs_np)} pairs:")
            for i, pair in enumerate(pairs_np):
                body_a, body_b = pair
                world_a = np_shape_world[body_a]
                world_b = np_shape_world[body_b]
                group_a = np_collision_group[body_a]
                group_b = np_collision_group[body_b]
                print(
                    f"  Pair {i}: bodies ({body_a}, {body_b}) worlds ({world_a}, {world_b}) groups ({group_a}, {group_b})"
                )

        # Setup Warp arrays
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2
        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        shape_world = wp.array(np_shape_world, dtype=wp.int32)
        candidate_pair_count = wp.array([0], dtype=wp.int32)
        max_candidate_pair = num_lower_tri_elements
        candidate_pair = wp.array(np.zeros((max_candidate_pair, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Initialize and launch SAP broad phase
        sap_broadphase = _sorting_broad_phase(shape_world, sort_type)
        sap_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            *((shape_world,) if sort_type != "tree" else ()),
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        pairs_wp = candidate_pair.numpy()
        num_candidate_pair_val = candidate_pair_count.numpy()[0]

        if verbose:
            print(f"\nWarp found {num_candidate_pair_val} pairs:")
            for i in range(num_candidate_pair_val):
                pair = pairs_wp[i]
                body_a, body_b = pair[0], pair[1]
                world_a = np_shape_world[body_a]
                world_b = np_shape_world[body_b]
                group_a = np_collision_group[body_a]
                group_b = np_collision_group[body_b]
                print(
                    f"  Pair {i}: bodies ({body_a}, {body_b}) worlds ({world_a}, {world_b}) groups ({group_a}, {group_b})"
                )

        # Verify results
        if len(pairs_np) != num_candidate_pair_val:
            print(f"\nMismatch: numpy found {len(pairs_np)} pairs, Warp found {num_candidate_pair_val} pairs")

            # Show missing pairs
            pairs_np_set = {tuple(pair) for pair in pairs_np}
            pairs_wp_set = {tuple(pairs_wp[i]) for i in range(num_candidate_pair_val)}

            missing_in_warp = pairs_np_set - pairs_wp_set
            extra_in_warp = pairs_wp_set - pairs_np_set

            if missing_in_warp:
                print(f"\nPairs in numpy but not in Warp ({len(missing_in_warp)}):")
                for pair in list(missing_in_warp)[:10]:  # Show first 10
                    a, b = pair
                    print(
                        f"  ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) groups ({np_collision_group[a]}, {np_collision_group[b]})"
                    )

            if extra_in_warp:
                print(f"\nPairs in Warp but not in numpy ({len(extra_in_warp)}):")
                for pair in list(extra_in_warp)[:10]:  # Show first 10
                    a, b = pair
                    print(
                        f"  ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) groups ({np_collision_group[a]}, {np_collision_group[b]})"
                    )

            assert len(pairs_np) == num_candidate_pair_val

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:num_candidate_pair_val]:
            pair_tuple = tuple(pair)
            assert pair_tuple in pairs_np_set, f"Pair {pair_tuple} from Warp not found in numpy pairs"

        if verbose:
            print(f"\nTest passed! Found {len(pairs_np)} valid collision pairs across multiple worlds.")

    def test_sap_broadphase_multiple_worlds_segmented(self):
        """Test SAP broad phase with multiple worlds using segmented sort."""
        self._test_sap_broadphase_multiple_worlds_impl("segmented")

    def test_sap_broadphase_multiple_worlds_tile(self):
        """Test SAP broad phase with multiple worlds using tile sort."""
        self._test_sap_broadphase_multiple_worlds_impl("tile")

    def _test_sap_broadphase_with_shape_flags_impl(self, sort_type):
        """Test SAP broad phase with ShapeFlags filtering.

        This test verifies that:
        - Shapes without COLLIDE_SHAPES flag are correctly filtered out
        - Filtering works correctly with multiple worlds
        - num_regular_worlds is correctly computed after filtering (tests bug fix)
        """
        verbose = False

        # Create random bounding boxes in min-max format
        ngeom = 40
        world_count = 4

        # Generate random centers and sizes
        rng = np.random.Generator(np.random.PCG64(789))

        centers = rng.random((ngeom, 3)) * 5.0
        sizes = rng.random((ngeom, 3)) * 1.5
        geom_bounding_box_lower = centers - sizes
        geom_bounding_box_upper = centers + sizes

        np_geom_cutoff = np.zeros(ngeom, dtype=np.float32)

        # Randomly assign collision groups
        num_groups = 5
        np_collision_group = rng.integers(1, num_groups + 1, size=ngeom, dtype=np.int32)

        # Make some entities shared (negative collision group)
        num_shared = int(sqrt(ngeom))
        shared_indices = rng.choice(ngeom, size=num_shared, replace=False)
        np_collision_group[shared_indices] = -1

        # Randomly distribute objects across worlds
        np_shape_world = rng.integers(0, world_count, size=ngeom, dtype=np.int32)

        # Make some entities global (world -1)
        num_global = max(3, ngeom // 10)
        global_indices = rng.choice(ngeom, size=num_global, replace=False)
        np_shape_world[global_indices] = -1

        # Create shape flags: some geometries will be visual-only
        np_shape_flags = np.zeros(ngeom, dtype=np.int32)

        # Assign flags: ~60% will have COLLIDE_SHAPES flag
        colliding_indices = rng.choice(ngeom, size=int(0.6 * ngeom), replace=False)
        np_shape_flags[colliding_indices] = ShapeFlags.COLLIDE_SHAPES

        # CRITICAL TEST CASE: Filter out all geometries from world 1
        world_1_mask = np_shape_world == 1
        np_shape_flags[world_1_mask] = 0  # Remove COLLIDE_SHAPES from all world 1 geometries

        # Count how many colliding geometries remain after filtering
        colliding_mask = (np_shape_flags & ShapeFlags.COLLIDE_SHAPES) != 0
        num_colliding = np.sum(colliding_mask)

        if verbose:
            print("\nSAP test setup with ShapeFlags:")
            print(f"  Total geometries: {ngeom}")
            print(f"  Geometries with COLLIDE_SHAPES flag: {num_colliding}")
            print(f"  Geometries filtered out: {ngeom - num_colliding}")

        # Compute expected pairs using numpy (with shape flags filtering)
        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower,
            geom_bounding_box_upper,
            np_geom_cutoff,
            np_collision_group,
            np_shape_world,
            np_shape_flags,
        )

        # Setup Warp arrays
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2
        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        shape_world = wp.array(np_shape_world, dtype=wp.int32)
        shape_flags = wp.array(np_shape_flags, dtype=wp.int32)
        candidate_pair_count = wp.array([0], dtype=wp.int32)
        candidate_pair = wp.array(np.zeros((num_lower_tri_elements, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Initialize SAP broad phase with shape_flags
        sap_broadphase = _sorting_broad_phase(shape_world, sort_type, shape_flags)

        # Verify num_regular_worlds is correct after filtering
        colliding_worlds = np.unique(np_shape_world[colliding_mask])
        colliding_worlds = colliding_worlds[colliding_worlds >= 0]  # Exclude -1
        expected_num_regular_worlds = len(colliding_worlds)

        if sort_type != "tree":
            self.assertEqual(
                sap_broadphase.num_regular_worlds,
                expected_num_regular_worlds,
                f"num_regular_worlds mismatch: expected {expected_num_regular_worlds} "
                f"(after filtering), got {sap_broadphase.num_regular_worlds}",
            )

        # Launch SAP broad phase
        sap_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            *((shape_world,) if sort_type != "tree" else ()),
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        # Get results
        pairs_wp = candidate_pair.numpy()
        num_candidate_pair_result = candidate_pair_count.numpy()[0]

        # Verify results
        if len(pairs_np) != num_candidate_pair_result:
            pairs_np_set = {tuple(pair) for pair in pairs_np}
            pairs_wp_set = {tuple(pairs_wp[i]) for i in range(num_candidate_pair_result)}

            missing = pairs_np_set - pairs_wp_set
            extra = pairs_wp_set - pairs_np_set

            if missing:
                print(f"\nMissing pairs ({len(missing)}):")
                for pair in list(missing)[:10]:
                    body_a, body_b = pair
                    print(f"  {pair}: worlds ({np_shape_world[body_a]}, {np_shape_world[body_b]})")

            if extra:
                print(f"\nExtra pairs ({len(extra)}):")
                for pair in list(extra)[:10]:
                    body_a, body_b = pair
                    print(f"  {pair}: worlds ({np_shape_world[body_a]}, {np_shape_world[body_b]})")

            assert len(pairs_np) == num_candidate_pair_result

        # Ensure every element in pairs_wp is also present in pairs_np
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:num_candidate_pair_result]:
            assert tuple(pair) in pairs_np_set, f"Pair {tuple(pair)} from Warp not found in numpy pairs"

        # Verify that no pairs contain filtered-out geometries
        for pair in pairs_wp[:num_candidate_pair_result]:
            body_a, body_b = pair[0], pair[1]
            flag_a = np_shape_flags[body_a]
            flag_b = np_shape_flags[body_b]
            assert (flag_a & ShapeFlags.COLLIDE_SHAPES) != 0, (
                f"Pair contains filtered geometry {body_a} with flag {flag_a}"
            )
            assert (flag_b & ShapeFlags.COLLIDE_SHAPES) != 0, (
                f"Pair contains filtered geometry {body_b} with flag {flag_b}"
            )

    def test_sap_broadphase_with_shape_flags_segmented(self):
        """Test SAP broad phase with ShapeFlags using segmented sort."""
        self._test_sap_broadphase_with_shape_flags_impl("segmented")

    def test_sap_broadphase_with_shape_flags_tile(self):
        """Test SAP broad phase with ShapeFlags using tile sort."""
        self._test_sap_broadphase_with_shape_flags_impl("tile")

    def test_nxn_edge_cases(self):
        """Test NxN broad phase with tricky edge cases to verify GPU code correctness.

        This test includes:
        - Boundary conditions (AABBs exactly touching)
        - Various cutoff distances that create/prevent overlaps
        - Complex world/group interactions
        - Duplicate pair prevention
        - Mixed global (-1) and world-specific entities
        - Large number of geometries to stress-test GPU code
        """
        verbose = False

        # Create a carefully crafted scenario with edge cases
        # Use larger number to really stress test the GPU code
        base_cases = 24  # Base edge cases
        num_clusters = 10  # Number of overlapping clusters
        cluster_size = 8  # Geometries per cluster
        num_isolated = 20  # Isolated geometries
        ngeom = base_cases + (num_clusters * cluster_size) + num_isolated  # Total: 124 geometries

        # Case 1: Two boxes exactly touching (boundary case) - should overlap with cutoff=0
        box1_lower = np.array([0.0, 0.0, 0.0])
        box1_upper = np.array([1.0, 1.0, 1.0])
        box2_lower = np.array([1.0, 0.0, 0.0])  # Exactly touching box1 on x-axis
        box2_upper = np.array([2.0, 1.0, 1.0])

        # Case 2: Two boxes very close but not touching - should overlap with cutoff > 0
        box3_lower = np.array([2.1, 0.0, 0.0])
        box3_upper = np.array([3.0, 1.0, 1.0])
        box4_lower = np.array([3.2, 0.0, 0.0])  # Gap of 0.2
        box4_upper = np.array([4.0, 1.0, 1.0])

        # Case 3: Three boxes in a row, all overlapping
        box5_lower = np.array([5.0, 0.0, 0.0])
        box5_upper = np.array([6.5, 1.0, 1.0])
        box6_lower = np.array([6.0, 0.0, 0.0])
        box6_upper = np.array([7.5, 1.0, 1.0])
        box7_lower = np.array([7.0, 0.0, 0.0])
        box7_upper = np.array([8.5, 1.0, 1.0])

        # Case 4: Multiple boxes in same location (stress test for duplicates)
        # All these boxes should collide with each other
        box8_lower = np.array([10.0, 0.0, 0.0])
        box8_upper = np.array([11.0, 1.0, 1.0])
        box9_lower = np.array([10.1, 0.1, 0.1])
        box9_upper = np.array([10.9, 0.9, 0.9])
        box10_lower = np.array([10.2, 0.2, 0.2])
        box10_upper = np.array([10.8, 0.8, 0.8])
        box11_lower = np.array([10.3, 0.3, 0.3])
        box11_upper = np.array([10.7, 0.7, 0.7])

        # Case 5: Global entities (-1 world) that should collide with multiple worlds
        box12_lower = np.array([15.0, 0.0, 0.0])
        box12_upper = np.array([16.0, 1.0, 1.0])
        box13_lower = np.array([15.2, 0.2, 0.2])
        box13_upper = np.array([15.8, 0.8, 0.8])

        # Case 6: Collision group filtering edge cases
        # Same location but different groups (some should collide, some shouldn't)
        box14_lower = np.array([20.0, 0.0, 0.0])
        box14_upper = np.array([21.0, 1.0, 1.0])
        box15_lower = np.array([20.1, 0.1, 0.1])
        box15_upper = np.array([20.9, 0.9, 0.9])
        box16_lower = np.array([20.2, 0.2, 0.2])
        box16_upper = np.array([20.8, 0.8, 0.8])
        box17_lower = np.array([20.3, 0.3, 0.3])
        box17_upper = np.array([20.7, 0.7, 0.7])

        # Case 7: Different worlds (should NOT collide even if overlapping)
        box18_lower = np.array([25.0, 0.0, 0.0])
        box18_upper = np.array([26.0, 1.0, 1.0])
        box19_lower = np.array([25.2, 0.2, 0.2])
        box19_upper = np.array([25.8, 0.8, 0.8])

        # Case 8: Isolated boxes (no collisions)
        box20_lower = np.array([30.0, 0.0, 0.0])
        box20_upper = np.array([31.0, 1.0, 1.0])
        box21_lower = np.array([35.0, 0.0, 0.0])
        box21_upper = np.array([36.0, 1.0, 1.0])
        box22_lower = np.array([40.0, 0.0, 0.0])
        box22_upper = np.array([41.0, 1.0, 1.0])

        # Case 9: Zero collision group (should never collide)
        box23_lower = np.array([45.0, 0.0, 0.0])
        box23_upper = np.array([46.0, 1.0, 1.0])
        box24_lower = np.array([45.2, 0.2, 0.2])
        box24_upper = np.array([45.8, 0.8, 0.8])

        # Build the base cases list
        base_lowers = [
            box1_lower,
            box2_lower,
            box3_lower,
            box4_lower,
            box5_lower,
            box6_lower,
            box7_lower,
            box8_lower,
            box9_lower,
            box10_lower,
            box11_lower,
            box12_lower,
            box13_lower,
            box14_lower,
            box15_lower,
            box16_lower,
            box17_lower,
            box18_lower,
            box19_lower,
            box20_lower,
            box21_lower,
            box22_lower,
            box23_lower,
            box24_lower,
        ]
        base_uppers = [
            box1_upper,
            box2_upper,
            box3_upper,
            box4_upper,
            box5_upper,
            box6_upper,
            box7_upper,
            box8_upper,
            box9_upper,
            box10_upper,
            box11_upper,
            box12_upper,
            box13_upper,
            box14_upper,
            box15_upper,
            box16_upper,
            box17_upper,
            box18_upper,
            box19_upper,
            box20_upper,
            box21_upper,
            box22_upper,
            box23_upper,
            box24_upper,
        ]

        # Case 10+: Add overlapping clusters (stress test for many-to-many collisions)
        # Each cluster has multiple overlapping geometries in the same location
        rng = np.random.Generator(np.random.PCG64(999))
        cluster_lowers = []
        cluster_uppers = []
        cluster_cutoffs = []
        cluster_groups = []
        cluster_worlds = []

        for cluster_id in range(num_clusters):
            # Random center for this cluster
            cluster_center = np.array([50.0 + cluster_id * 10.0, rng.random() * 5.0, rng.random() * 5.0])
            # Randomly assign world (mix of specific worlds and global)
            if cluster_id < 3:
                cluster_world = -1  # First 3 clusters are global
            else:
                cluster_world = cluster_id % 4  # Distribute across 4 worlds

            # Random collision group for this cluster
            cluster_group = (cluster_id % 3) + 1  # Groups 1, 2, 3

            for _ in range(cluster_size):
                # Create slightly offset overlapping boxes
                offset = rng.random(3) * 0.5
                lower = cluster_center - 0.5 + offset
                upper = cluster_center + 0.5 + offset
                cluster_lowers.append(lower)
                cluster_uppers.append(upper)
                cluster_cutoffs.append(0.0)
                cluster_groups.append(cluster_group)
                cluster_worlds.append(cluster_world)

        # Case 11+: Add isolated geometries (should have no collisions)
        isolated_lowers = []
        isolated_uppers = []
        isolated_cutoffs = []
        isolated_groups = []
        isolated_worlds = []

        for i in range(num_isolated):
            # Place far apart
            center = np.array([200.0 + i * 5.0, 0.0, 0.0])
            isolated_lowers.append(center - 0.3)
            isolated_uppers.append(center + 0.3)
            isolated_cutoffs.append(0.0)
            isolated_groups.append((i % 5) + 1)  # Varied groups
            isolated_worlds.append(i % 3)  # Distribute across worlds

        # Combine all geometries
        all_lowers = base_lowers + cluster_lowers + isolated_lowers
        all_uppers = base_uppers + cluster_uppers + isolated_uppers

        geom_bounding_box_lower = np.array(all_lowers)
        geom_bounding_box_upper = np.array(all_uppers)

        # Combine cutoffs
        base_cutoffs = [
            0.0,
            0.0,  # box1, box2: exactly touching
            0.0,
            0.15,  # box3, box4: gap of 0.2, cutoff 0.15 makes them overlap
            0.0,
            0.0,
            0.0,  # box5-7: overlapping chain
            0.0,
            0.0,
            0.0,
            0.0,  # box8-11: nested boxes
            0.0,
            0.0,  # box12-13: global entities
            0.0,
            0.0,
            0.0,
            0.0,  # box14-17: group filtering
            0.0,
            0.0,  # box18-19: different worlds
            0.0,
            0.0,
            0.0,  # box20-22: isolated
            0.0,
            0.0,  # box23-24: zero group
        ]
        np_geom_cutoff = np.array(base_cutoffs + cluster_cutoffs + isolated_cutoffs, dtype=np.float32)

        # Combine collision groups
        base_groups = [
            1,
            1,  # box1-2: same group, should collide
            2,
            2,  # box3-4: same group, should collide (with cutoff)
            1,
            1,
            1,  # box5-7: same group, chain collision
            1,
            1,
            1,
            1,  # box8-11: same group, all collide
            -1,
            -1,  # box12-13: negative group, collide with each other
            1,
            2,
            -1,
            -2,  # box14-17: mixed groups (1 w/ -1, 2 w/ -1, not 1 w/ 2, not -1 w/ -2)
            1,
            1,  # box18-19: same group but different worlds
            1,
            2,
            3,  # box20-22: different groups, no collision
            0,
            0,  # box23-24: zero group, never collide
        ]
        np_collision_group = np.array(base_groups + cluster_groups + isolated_groups, dtype=np.int32)

        # Combine worlds
        base_worlds = [
            0,
            0,  # box1-2: world 0
            0,
            0,  # box3-4: world 0
            0,
            0,
            0,  # box5-7: world 0
            0,
            0,
            0,
            0,  # box8-11: world 0
            -1,
            -1,  # box12-13: global, collide with all worlds
            0,
            0,
            0,
            0,  # box14-17: world 0
            0,
            1,  # box18-19: different worlds (should NOT collide)
            0,
            0,
            0,  # box20-22: world 0 (but different groups)
            0,
            0,  # box23-24: world 0 (but zero group)
        ]
        np_shape_world = np.array(base_worlds + cluster_worlds + isolated_worlds, dtype=np.int32)

        if verbose:
            print("\n=== NxN Edge Case Test Setup ===")
            print(f"Total geometries: {ngeom}")
            for i in range(ngeom):
                print(
                    f"  Geom {i}: world={np_shape_world[i]}, group={np_collision_group[i]}, "
                    f"cutoff={np_geom_cutoff[i]:.2f}"
                )

        # Compute expected pairs using numpy
        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower, geom_bounding_box_upper, np_geom_cutoff, np_collision_group, np_shape_world
        )

        if verbose:
            print(f"\nExpected {len(pairs_np)} pairs from numpy verification")
            for pair in pairs_np:
                a, b = pair
                print(
                    f"  Pair ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                    f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                )

        # Setup Warp arrays
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2
        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        shape_world = wp.array(np_shape_world, dtype=wp.int32)
        candidate_pair_count = wp.array([0], dtype=wp.int32)
        candidate_pair = wp.array(np.zeros((num_lower_tri_elements, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Initialize and launch NxN broad phase
        nxn_broadphase = BroadPhaseAllPairs(shape_world)
        nxn_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            shape_world,
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        # Get results
        pairs_wp = candidate_pair.numpy()
        num_candidate_pair_result = candidate_pair_count.numpy()[0]

        if verbose:
            print(f"\nWarp found {num_candidate_pair_result} pairs")
            for i in range(num_candidate_pair_result):
                pair = pairs_wp[i]
                a, b = pair[0], pair[1]
                print(
                    f"  Pair ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                    f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                )

        # Verify: check for duplicate pairs
        pairs_wp_set = {tuple(pairs_wp[i]) for i in range(num_candidate_pair_result)}
        self.assertEqual(
            len(pairs_wp_set), num_candidate_pair_result, "Duplicate pairs detected in NxN broad phase results"
        )

        # Verify: check count matches
        if len(pairs_np) != num_candidate_pair_result:
            pairs_np_set = {tuple(pair) for pair in pairs_np}
            missing = pairs_np_set - pairs_wp_set
            extra = pairs_wp_set - pairs_np_set

            if missing:
                print(f"\nMissing pairs ({len(missing)}):")
                for pair in list(missing):
                    a, b = pair
                    print(
                        f"  ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                        f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                    )

            if extra:
                print(f"\nExtra pairs ({len(extra)}):")
                for pair in list(extra):
                    a, b = pair
                    print(
                        f"  ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                        f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                    )

        self.assertEqual(
            len(pairs_np), num_candidate_pair_result, f"Expected {len(pairs_np)} pairs, got {num_candidate_pair_result}"
        )

        # Verify: all Warp pairs are in numpy pairs
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:num_candidate_pair_result]:
            pair_tuple = tuple(pair)
            self.assertIn(pair_tuple, pairs_np_set, f"Pair {pair_tuple} from Warp not found in numpy pairs")

        if verbose:
            print(f"\n✓ Test passed! All {len(pairs_np)} pairs matched, no duplicates.")

    def _test_sap_edge_cases_impl(self, sort_type):
        """Test SAP broad phase with tricky edge cases to verify GPU code correctness.

        This test includes:
        - Boundary conditions (AABBs exactly touching)
        - Various cutoff distances that create/prevent overlaps
        - Complex world/group interactions
        - Duplicate pair prevention (especially for shared geometries)
        - Mixed global (-1) and world-specific entities
        - Large number of geometries to stress-test GPU sorting and sweep
        """
        verbose = False

        # Create a carefully crafted scenario with edge cases
        # Use larger number to really stress test the SAP algorithm
        base_cases = 26  # Base edge cases
        num_clusters = 12  # Number of overlapping clusters (SAP stress test)
        cluster_size = 10  # Geometries per cluster (larger for SAP)
        num_isolated = 25  # Isolated geometries
        ngeom = base_cases + (num_clusters * cluster_size) + num_isolated  # Total: 171 geometries

        # Case 1: Two boxes exactly touching along sweep axis (x-axis) - should overlap
        box1_lower = np.array([0.0, 0.0, 0.0])
        box1_upper = np.array([1.0, 1.0, 1.0])
        box2_lower = np.array([1.0, 0.0, 0.0])  # Exactly touching box1 on x-axis
        box2_upper = np.array([2.0, 1.0, 1.0])

        # Case 2: Boxes with gap, but cutoff makes them overlap
        box3_lower = np.array([2.15, 0.0, 0.0])
        box3_upper = np.array([3.0, 1.0, 1.0])
        box4_lower = np.array([3.25, 0.0, 0.0])  # Gap of 0.25
        box4_upper = np.array([4.0, 1.0, 1.0])

        # Case 3: Overlapping chain (stress test for SAP sorting)
        box5_lower = np.array([5.0, 0.0, 0.0])
        box5_upper = np.array([6.5, 1.0, 1.0])
        box6_lower = np.array([6.0, 0.0, 0.0])
        box6_upper = np.array([7.5, 1.0, 1.0])
        box7_lower = np.array([7.0, 0.0, 0.0])
        box7_upper = np.array([8.5, 1.0, 1.0])
        box8_lower = np.array([8.0, 0.0, 0.0])
        box8_upper = np.array([9.5, 1.0, 1.0])

        # Case 4: Multiple boxes in same location (duplicate prevention test)
        box9_lower = np.array([10.0, 0.0, 0.0])
        box9_upper = np.array([11.0, 1.0, 1.0])
        box10_lower = np.array([10.1, 0.1, 0.1])
        box10_upper = np.array([10.9, 0.9, 0.9])
        box11_lower = np.array([10.2, 0.2, 0.2])
        box11_upper = np.array([10.8, 0.8, 0.8])

        # Case 5: Global entities that should appear in multiple worlds
        # Critical: these should only generate ONE pair total, not one per world
        box12_lower = np.array([15.0, 0.0, 0.0])
        box12_upper = np.array([16.0, 1.0, 1.0])
        box13_lower = np.array([15.2, 0.2, 0.2])
        box13_upper = np.array([15.8, 0.8, 0.8])

        # Case 6: Mixed global and world-specific entities
        box14_lower = np.array([18.0, 0.0, 0.0])
        box14_upper = np.array([19.0, 1.0, 1.0])
        box15_lower = np.array([18.2, 0.2, 0.2])
        box15_upper = np.array([18.8, 0.8, 0.8])
        box16_lower = np.array([18.4, 0.4, 0.4])
        box16_upper = np.array([18.6, 0.6, 0.6])

        # Case 7: Collision group edge cases at same location
        box17_lower = np.array([22.0, 0.0, 0.0])
        box17_upper = np.array([23.0, 1.0, 1.0])
        box18_lower = np.array([22.1, 0.1, 0.1])
        box18_upper = np.array([22.9, 0.9, 0.9])
        box19_lower = np.array([22.2, 0.2, 0.2])
        box19_upper = np.array([22.8, 0.8, 0.8])
        box20_lower = np.array([22.3, 0.3, 0.3])
        box20_upper = np.array([22.7, 0.7, 0.7])

        # Case 8: Different worlds, overlapping (should NOT collide)
        box21_lower = np.array([26.0, 0.0, 0.0])
        box21_upper = np.array([27.0, 1.0, 1.0])
        box22_lower = np.array([26.2, 0.2, 0.2])
        box22_upper = np.array([26.8, 0.8, 0.8])

        # Case 9: Reverse order in space (tests SAP sorting correctness)
        box23_lower = np.array([30.0, 0.0, 0.0])
        box23_upper = np.array([31.0, 1.0, 1.0])
        box24_lower = np.array([29.0, 0.0, 0.0])  # Lower x than box23
        box24_upper = np.array([30.5, 1.0, 1.0])

        # Case 10: Zero collision group (never collides)
        box25_lower = np.array([33.0, 0.0, 0.0])
        box25_upper = np.array([34.0, 1.0, 1.0])
        box26_lower = np.array([33.2, 0.2, 0.2])
        box26_upper = np.array([33.8, 0.8, 0.8])

        # Build the base cases list
        base_lowers = [
            box1_lower,
            box2_lower,
            box3_lower,
            box4_lower,
            box5_lower,
            box6_lower,
            box7_lower,
            box8_lower,
            box9_lower,
            box10_lower,
            box11_lower,
            box12_lower,
            box13_lower,
            box14_lower,
            box15_lower,
            box16_lower,
            box17_lower,
            box18_lower,
            box19_lower,
            box20_lower,
            box21_lower,
            box22_lower,
            box23_lower,
            box24_lower,
            box25_lower,
            box26_lower,
        ]
        base_uppers = [
            box1_upper,
            box2_upper,
            box3_upper,
            box4_upper,
            box5_upper,
            box6_upper,
            box7_upper,
            box8_upper,
            box9_upper,
            box10_upper,
            box11_upper,
            box12_upper,
            box13_upper,
            box14_upper,
            box15_upper,
            box16_upper,
            box17_upper,
            box18_upper,
            box19_upper,
            box20_upper,
            box21_upper,
            box22_upper,
            box23_upper,
            box24_upper,
            box25_upper,
            box26_upper,
        ]

        # Case 11+: Add overlapping clusters along the sweep axis (SAP stress test)
        # These will all have similar projections on the sweep axis, stressing the sorting
        rng = np.random.Generator(np.random.PCG64(888))
        cluster_lowers = []
        cluster_uppers = []
        cluster_cutoffs = []
        cluster_groups = []
        cluster_worlds = []

        for cluster_id in range(num_clusters):
            # Random center for this cluster, but align them along x-axis for SAP stress
            # This creates a challenging scenario where many boxes overlap in the sweep direction
            x_base = 100.0 + cluster_id * 8.0
            cluster_center = np.array([x_base, rng.random() * 10.0, rng.random() * 10.0])

            # Randomly assign world (mix of specific worlds and global)
            if cluster_id < 4:
                cluster_world = -1  # First 4 clusters are global (tests duplicate prevention)
            else:
                cluster_world = cluster_id % 5  # Distribute across 5 worlds

            # Random collision group for this cluster
            cluster_group = (cluster_id % 4) + 1  # Groups 1, 2, 3, 4

            for i in range(cluster_size):
                # Create overlapping boxes with variation along sweep axis
                offset = rng.random(3) * 0.6
                # Extend along x-axis to create overlaps in sweep direction
                lower = cluster_center - 0.6 + offset
                upper = cluster_center + 0.6 + offset
                cluster_lowers.append(lower)
                cluster_uppers.append(upper)
                cluster_cutoffs.append(0.0 if i % 3 != 0 else 0.1)  # Mix of cutoffs
                cluster_groups.append(cluster_group if i % 5 != 0 else -1)  # Some shared
                cluster_worlds.append(cluster_world)

        # Case 12+: Add isolated geometries along x-axis (tests SAP correctly skips far objects)
        isolated_lowers = []
        isolated_uppers = []
        isolated_cutoffs = []
        isolated_groups = []
        isolated_worlds = []

        for i in range(num_isolated):
            # Place far apart along x-axis
            center = np.array([300.0 + i * 6.0, rng.random() * 5.0, rng.random() * 5.0])
            isolated_lowers.append(center - 0.25)
            isolated_uppers.append(center + 0.25)
            isolated_cutoffs.append(0.0)
            isolated_groups.append((i % 6) + 1)  # Varied groups
            isolated_worlds.append(i % 4)  # Distribute across worlds

        # Combine all geometries
        all_lowers = base_lowers + cluster_lowers + isolated_lowers
        all_uppers = base_uppers + cluster_uppers + isolated_uppers

        geom_bounding_box_lower = np.array(all_lowers)
        geom_bounding_box_upper = np.array(all_uppers)

        # Combine cutoffs
        base_cutoffs = [
            0.0,
            0.0,  # box1-2: exactly touching
            0.0,
            0.15,  # box3-4: gap of 0.25, cutoff 0.15 makes them overlap (combined 0.3)
            0.0,
            0.0,
            0.0,
            0.0,  # box5-8: overlapping chain
            0.0,
            0.0,
            0.0,  # box9-11: nested boxes
            0.0,
            0.0,  # box12-13: global entities (duplicate prevention critical)
            0.0,
            0.0,
            0.0,  # box14-16: mixed global/world
            0.0,
            0.0,
            0.0,
            0.0,  # box17-20: group filtering
            0.0,
            0.0,  # box21-22: different worlds
            0.0,
            0.0,  # box23-24: reverse order
            0.0,
            0.0,  # box25-26: zero group
        ]
        np_geom_cutoff = np.array(base_cutoffs + cluster_cutoffs + isolated_cutoffs, dtype=np.float32)

        # Combine collision groups
        base_groups = [
            1,
            1,  # box1-2: same group
            2,
            2,  # box3-4: same group
            1,
            1,
            1,
            1,  # box5-8: same group, chain
            1,
            1,
            1,  # box9-11: same group, nested
            -1,
            -2,  # box12-13: both negative (SHOULD collide, different negative values)
            -1,
            1,
            2,  # box14-16: global collides with both groups
            1,
            2,
            -1,
            -2,  # box17-20: 1 w/ -1, 2 w/ -1, not 1 w/ 2, not -1 w/ -2
            1,
            1,  # box21-22: same group but different worlds
            1,
            1,  # box23-24: reverse order
            0,
            0,  # box25-26: zero group
        ]
        np_collision_group = np.array(base_groups + cluster_groups + isolated_groups, dtype=np.int32)

        # Combine worlds
        base_worlds = [
            0,
            0,  # box1-2
            0,
            0,  # box3-4
            0,
            0,
            0,
            0,  # box5-8
            0,
            0,
            0,  # box9-11
            -1,
            -1,  # box12-13: BOTH global (critical for duplicate prevention)
            -1,
            1,
            2,  # box14-16: global with world-specific
            0,
            0,
            0,
            0,  # box17-20
            0,
            1,  # box21-22: different worlds
            0,
            0,  # box23-24
            0,
            0,  # box25-26
        ]
        np_shape_world = np.array(base_worlds + cluster_worlds + isolated_worlds, dtype=np.int32)

        if verbose:
            print("\n=== SAP Edge Case Test Setup ===")
            print(f"Total geometries: {ngeom}")
            for i in range(ngeom):
                print(
                    f"  Geom {i}: world={np_shape_world[i]}, group={np_collision_group[i]}, "
                    f"cutoff={np_geom_cutoff[i]:.2f}"
                )

        # Compute expected pairs using numpy
        pairs_np = find_overlapping_pairs_np(
            geom_bounding_box_lower, geom_bounding_box_upper, np_geom_cutoff, np_collision_group, np_shape_world
        )

        if verbose:
            print(f"\nExpected {len(pairs_np)} pairs from numpy verification")
            for pair in pairs_np:
                a, b = pair
                print(
                    f"  Pair ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                    f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                )

        # Setup Warp arrays
        num_lower_tri_elements = ngeom * (ngeom - 1) // 2
        geom_lower = wp.array(geom_bounding_box_lower, dtype=wp.vec3)
        geom_upper = wp.array(geom_bounding_box_upper, dtype=wp.vec3)
        geom_cutoff = wp.array(np_geom_cutoff)
        collision_group = wp.array(np_collision_group)
        shape_world = wp.array(np_shape_world, dtype=wp.int32)
        candidate_pair_count = wp.array([0], dtype=wp.int32)
        candidate_pair = wp.array(np.zeros((num_lower_tri_elements, 2), dtype=wp.int32), dtype=wp.vec2i)

        # Initialize and launch SAP broad phase
        sap_broadphase = _sorting_broad_phase(shape_world, sort_type)
        sap_broadphase.launch(
            geom_lower,
            geom_upper,
            geom_cutoff,
            collision_group,
            *((shape_world,) if sort_type != "tree" else ()),
            ngeom,
            candidate_pair,
            candidate_pair_count,
        )

        # Get results
        pairs_wp = candidate_pair.numpy()
        num_candidate_pair_result = candidate_pair_count.numpy()[0]

        if verbose:
            print(f"\nWarp found {num_candidate_pair_result} pairs")
            for i in range(num_candidate_pair_result):
                pair = pairs_wp[i]
                a, b = pair[0], pair[1]
                print(
                    f"  Pair ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                    f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                )

        # Verify: check for duplicate pairs
        pairs_wp_set = {tuple(pairs_wp[i]) for i in range(num_candidate_pair_result)}
        self.assertEqual(
            len(pairs_wp_set), num_candidate_pair_result, "Duplicate pairs detected in SAP broad phase results"
        )

        # Verify: check count matches
        if len(pairs_np) != num_candidate_pair_result:
            pairs_np_set = {tuple(pair) for pair in pairs_np}
            missing = pairs_np_set - pairs_wp_set
            extra = pairs_wp_set - pairs_np_set

            if missing:
                print(f"\nMissing pairs ({len(missing)}):")
                for pair in list(missing):
                    a, b = pair
                    print(
                        f"  ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                        f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                    )

            if extra:
                print(f"\nExtra pairs ({len(extra)}):")
                for pair in list(extra):
                    a, b = pair
                    print(
                        f"  ({a}, {b}): worlds ({np_shape_world[a]}, {np_shape_world[b]}) "
                        f"groups ({np_collision_group[a]}, {np_collision_group[b]})"
                    )

        self.assertEqual(
            len(pairs_np), num_candidate_pair_result, f"Expected {len(pairs_np)} pairs, got {num_candidate_pair_result}"
        )

        # Verify: all Warp pairs are in numpy pairs
        pairs_np_set = {tuple(pair) for pair in pairs_np}
        for pair in pairs_wp[:num_candidate_pair_result]:
            pair_tuple = tuple(pair)
            self.assertIn(pair_tuple, pairs_np_set, f"Pair {pair_tuple} from Warp not found in numpy pairs")

        if verbose:
            print(f"\n✓ Test passed! All {len(pairs_np)} pairs matched, no duplicates.")

    def test_sap_edge_cases_segmented(self):
        """Test SAP edge cases with segmented sort."""
        self._test_sap_edge_cases_impl("segmented")

    def test_sap_edge_cases_tile(self):
        """Test SAP edge cases with tile sort."""
        self._test_sap_edge_cases_impl("tile")

    def test_per_shape_gap_broad_phase(self):
        """
        Test that all broad phase modes correctly handle per-shape contact gaps
        by applying them during AABB overlap checks (not pre-expanded).

        Setup two spheres (A and B) at different separations from a ground plane:
        - Sphere A: small margin, should NOT be detected by broad phase when far
        - Sphere B: large margin, SHOULD be detected by broad phase when at same distance

        This tests that the broad phase kernels correctly expand AABBs by the provided
        margins during overlap testing, not requiring pre-expanded AABBs.
        """
        # Create UNEXPANDED AABBs for: ground plane + 2 spheres
        # The margins will be passed separately to test that broad phase applies them correctly

        # Ground plane AABB (infinite in XY, at z=0) WITHOUT margin
        ground_aabb_lower = wp.vec3(-1000.0, -1000.0, 0.0)
        ground_aabb_upper = wp.vec3(1000.0, 1000.0, 0.0)

        # Sphere A (radius=0.2, center at z=0.24) WITHOUT margin
        # AABB: z range = [0.24-0.2, 0.24+0.2] = [0.04, 0.44]
        sphere_a_aabb_lower = wp.vec3(-0.2, -0.2, 0.04)
        sphere_a_aabb_upper = wp.vec3(0.2, 0.2, 0.44)

        # Sphere B (radius=0.2, center at z=0.24) WITHOUT margin
        # AABB: z range = [0.04, 0.44]
        sphere_b_aabb_lower = wp.vec3(10.0 - 0.2, -0.2, 0.04)
        sphere_b_aabb_upper = wp.vec3(10.0 + 0.2, 0.2, 0.44)

        aabb_lower = wp.array([ground_aabb_lower, sphere_a_aabb_lower, sphere_b_aabb_lower], dtype=wp.vec3)
        aabb_upper = wp.array([ground_aabb_upper, sphere_a_aabb_upper, sphere_b_aabb_upper], dtype=wp.vec3)

        # Pass per-shape margins to broad phase - it will apply them during overlap checks
        # ground=0.01, sphereA=0.02, sphereB=0.06
        # With margins applied:
        # - Ground AABB becomes [-0.01, 0.01] in z
        # - Sphere A AABB becomes [0.04-0.02, 0.44+0.02] = [0.02, 0.46] - does NOT overlap ground
        # - Sphere B AABB becomes [0.04-0.06, 0.44+0.06] = [-0.02, 0.50] - DOES overlap ground
        shape_gap = wp.array([0.01, 0.02, 0.06], dtype=wp.float32)

        # Use collision group 1 for all shapes (group -1 collides with everything, group 0 means no collision)
        collision_group = wp.array([1, 1, 1], dtype=wp.int32)
        shape_world = wp.array([0, 0, 0], dtype=wp.int32)

        # Test NXN broad phase
        nxn_bp = BroadPhaseAllPairs(shape_world)
        pairs_nxn = wp.zeros(100, dtype=wp.vec2i)
        pair_count_nxn = wp.zeros(1, dtype=wp.int32)

        nxn_bp.launch(
            aabb_lower,
            aabb_upper,
            shape_gap,
            collision_group,
            shape_world,
            3,
            pairs_nxn,
            pair_count_nxn,
        )

        pairs_np = pairs_nxn.numpy()
        count_nxn = pair_count_nxn.numpy()[0]

        # Check that sphere B-ground pair is detected, but sphere A-ground is not
        has_sphere_b_ground = any((p[0] == 0 and p[1] == 2) or (p[0] == 2 and p[1] == 0) for p in pairs_np[:count_nxn])
        has_sphere_a_ground = any((p[0] == 0 and p[1] == 1) or (p[0] == 1 and p[1] == 0) for p in pairs_np[:count_nxn])

        self.assertTrue(has_sphere_b_ground, "NXN: Sphere B (large margin) should overlap ground")
        self.assertFalse(has_sphere_a_ground, "NXN: Sphere A (small margin) should NOT overlap ground")

        # Test SAP broad phase
        sap_bp = BroadPhaseSAP(shape_world)
        pairs_sap = wp.zeros(100, dtype=wp.vec2i)
        pair_count_sap = wp.zeros(1, dtype=wp.int32)

        sap_bp.launch(
            aabb_lower,
            aabb_upper,
            shape_gap,
            collision_group,
            shape_world,
            3,
            pairs_sap,
            pair_count_sap,
        )

        pairs_np = pairs_sap.numpy()
        count_sap = pair_count_sap.numpy()[0]

        has_sphere_b_ground = any((p[0] == 0 and p[1] == 2) or (p[0] == 2 and p[1] == 0) for p in pairs_np[:count_sap])
        has_sphere_a_ground = any((p[0] == 0 and p[1] == 1) or (p[0] == 1 and p[1] == 0) for p in pairs_np[:count_sap])

        self.assertTrue(has_sphere_b_ground, "SAP: Sphere B (large margin) should overlap ground")
        self.assertFalse(has_sphere_a_ground, "SAP: Sphere A (small margin) should NOT overlap ground")

    def test_sap_conditional_capture_retains_overlapping_pairs(self):
        """Capture SAP without allocating scan storage inside a conditional body."""
        device = wp.get_device()
        if not device.is_cuda or not wp.is_conditional_graph_supported():
            self.skipTest("Conditional graph capture requires a supported CUDA device")
        if not hasattr(wp.utils, "array_scan_temp_storage_size"):
            self.skipTest("Conditional SAP capture requires Warp scan storage support")

        count = 128
        centers = np.zeros((count, 3), dtype=np.float32)
        centers[:, 0] = np.arange(count) // 2
        lower = wp.array(centers - 0.1, dtype=wp.vec3, device=device)
        upper = wp.array(centers + 0.1, dtype=wp.vec3, device=device)
        groups = wp.ones(count, dtype=wp.int32, device=device)
        worlds = wp.zeros(count, dtype=wp.int32, device=device)
        pairs = wp.empty(count // 2, dtype=wp.vec2i, device=device)
        pair_count = wp.zeros(1, dtype=wp.int32, device=device)
        enabled = wp.ones(1, dtype=wp.int32, device=device)
        broad_phase = BroadPhaseSAP(worlds, device=device)

        def launch():
            broad_phase.launch(lower, upper, None, groups, worlds, count, pairs, pair_count, device=device)

        launch()
        pair_count.zero_()
        with wp.ScopedCapture(device=device) as capture:
            wp.capture_if(enabled, on_true=launch)
        for _ in range(2):
            wp.capture_launch(capture.graph)
            actual_count = int(pair_count.numpy()[0])
            self.assertEqual(actual_count, count // 2)
            actual_pairs = {tuple(pair) for pair in pairs.numpy()[:actual_count]}
            self.assertEqual(actual_pairs, {(i, i + 1) for i in range(0, count, 2)})
        enabled.zero_()
        pair_count.zero_()
        wp.capture_launch(capture.graph)
        self.assertEqual(int(pair_count.numpy()[0]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
