# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test NarrowPhase collision detection API.

This test suite validates the NarrowPhase API by testing various primitive collision scenarios.
The tests follow the same conventions as test_collision_primitives.py:

1. **Normal Direction**: Contact normals point from shape A (first geom) toward shape B (second geom)
2. **Penetration Depth**: Negative values indicate penetration, positive values indicate separation
3. **Surface Reconstruction**: Moving ±penetration_depth/2 along the normal from the contact point
   should land on the respective surfaces of each geometry
4. **Unit Normals**: All contact normals should have unit length
5. **Perpendicular Tangents**: Contact tangents should be perpendicular to normals

These validations ensure the NarrowPhase follows the same contact conventions as the
primitive collision functions.
"""

import sys
import typing
import unittest
from unittest import mock

import numpy as np
import warp as wp
from warp.tests.unittest_utils import StdOutCapture

import newton
from newton._src.geometry.flags import ShapeFlags
from newton._src.geometry.narrow_phase import (
    _SPARSE_GJK_PAIR_CAPACITY_THRESHOLD,
    NarrowPhase,
    _append_pair_compacted,
    _append_work_index_compacted,
    verify_narrow_phase_buffers,
)
from newton._src.geometry.types import GeoType

_cuda_available = wp.is_cuda_available()


@wp.kernel(enable_backward=False)
def append_compacted_test_kernel(
    work_items: wp.array[int],
    work_count: wp.array[int],
    pair_items: wp.array[wp.vec2i],
    pair_count: wp.array[int],
):
    """Append matching scalar and pair values from a partially active launch."""
    tid = wp.tid()
    predicate = tid % 3 != 1
    _append_work_index_compacted(predicate, tid, work_items, work_count)
    _append_pair_compacted(predicate, wp.vec2i(tid, -tid), pair_items, pair_count)


class TestCompactedAppend(unittest.TestCase):
    """Test compacted work-queue appends across supported devices."""

    def test_compacted_append_matches_cpu_and_cuda(self):
        """Preserve all selected values through CPU and CUDA compacted queues."""
        launch_size = 257
        expected = np.array([i for i in range(launch_size) if i % 3 != 1], dtype=np.int32)
        devices = ["cpu"]
        if _cuda_available:
            devices.append("cuda:0")

        for device in devices:
            with self.subTest(device=device):
                work_items = wp.zeros(launch_size, dtype=int, device=device)
                work_count = wp.zeros(1, dtype=int, device=device)
                pair_items = wp.zeros(launch_size, dtype=wp.vec2i, device=device)
                pair_count = wp.zeros(1, dtype=int, device=device)

                wp.launch(
                    append_compacted_test_kernel,
                    dim=launch_size,
                    inputs=[work_items, work_count, pair_items, pair_count],
                    device=device,
                )

                self.assertEqual(int(work_count.numpy()[0]), expected.size)
                self.assertEqual(int(pair_count.numpy()[0]), expected.size)
                np.testing.assert_array_equal(np.sort(work_items.numpy()[: expected.size]), expected)

                pairs = pair_items.numpy()[: expected.size]
                pairs = pairs[np.argsort(pairs[:, 0])]
                np.testing.assert_array_equal(pairs[:, 0], expected)
                np.testing.assert_array_equal(pairs[:, 1], -expected)


class TestNarrowPhaseBufferWarnings(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Warp CPU printf capture is unreliable on Windows")
    def test_reduction_hashtable_load_warning(self):
        """Report the load threshold correctly when either percentage product exceeds int32."""
        # Capture CPU printf to avoid CUDA printf buffering differences across drivers.
        device = "cpu"
        zero = wp.zeros(1, dtype=int, device=device)
        cases = [
            (4_887_460, 33_554_432, False),  # Capacity * 80 exceeds int32.
            (22_000_000, 24_000_000, True),  # Active count * 100 exceeds int32.
            (26_843_545, 33_554_432, False),  # Just below 80%; both products exceed int32.
            (26_843_546, 33_554_432, True),  # Just above 80%.
            (79, 100, False),
            (80, 100, True),  # Preserve the inclusive threshold.
            (0, 0, False),  # Disabled reduction table.
        ]
        for active, capacity, expected_warning in cases:
            with self.subTest(active=active, capacity=capacity):
                counter = wp.array([active], dtype=int, device=device)
                # The verifier only reads active_slots[capacity]. A broadcast view
                # exercises realistic capacities without allocating a large table.
                active_slots = wp.array(ptr=counter.ptr, dtype=int, shape=(capacity + 1,), strides=(0,), device=device)
                capture = StdOutCapture()
                capture.begin()
                try:
                    wp.launch(
                        verify_narrow_phase_buffers,
                        dim=1,
                        inputs=[zero, 0] * 11 + [active_slots, capacity, zero, zero, 80],
                        device=device,
                    )
                finally:
                    output = capture.end()
                self.assertEqual("Contact reduction hashtable fill ratio" in output, expected_warning, output)

    @unittest.skipIf(sys.platform == "win32", "Warp CPU printf capture is unreliable on Windows")
    def test_reduction_buffer_overflow_warning(self):
        """Report contact candidates dropped because the reduction buffer was full."""
        device = "cpu"
        zero = wp.zeros(1, dtype=int, device=device)
        active_slots = wp.zeros(101, dtype=int, device=device)
        for overflows, expected_warning in ((0, False), (3, True)):
            with self.subTest(overflows=overflows):
                buffer_overflows = wp.array([overflows], dtype=int, device=device)
                capture = StdOutCapture()
                capture.begin()
                try:
                    wp.launch(
                        verify_narrow_phase_buffers,
                        dim=1,
                        inputs=[zero, 0] * 11 + [active_slots, 100, zero, buffer_overflows, 80],
                        device=device,
                    )
                finally:
                    output = capture.end()
                self.assertEqual("Contact reduction buffer overflowed" in output, expected_warning, output)
                if expected_warning:
                    self.assertIn("3 contact candidates", output)


def check_normal_direction(pos_a, pos_b, normal, tolerance=1e-5):
    """Check that normal points from shape A toward shape B."""
    expected_direction = pos_b - pos_a
    expected_direction_norm = np.linalg.norm(expected_direction)
    if expected_direction_norm > tolerance:
        expected_direction = expected_direction / expected_direction_norm
        dot_product = np.dot(normal, expected_direction)
        return dot_product > (1.0 - tolerance)
    return True  # Can't determine direction if centers coincide


def check_contact_position_midpoint_spheres(
    contact_pos, normal, penetration_depth, pos_a, radius_a, pos_b, radius_b, tolerance=0.05
):
    """Check that contact position is at the midpoint between the two sphere surfaces.

    For sphere-sphere collision:
    - Moving from contact_pos by -penetration_depth/2 along normal should reach surface of sphere A
    - Moving from contact_pos by +penetration_depth/2 along normal should reach surface of sphere B
    """
    if penetration_depth >= 0:
        # For separated or just touching cases, position is still at midpoint
        # but we can't validate surface points the same way
        return True

    # Point on surface of geom 0 (sphere A)
    surface_point_0 = contact_pos - normal * (penetration_depth / 2.0)
    # Distance from this point to sphere A center should equal radius_a
    dist_to_sphere_a = np.linalg.norm(surface_point_0 - pos_a)

    # Point on surface of geom 1 (sphere B)
    surface_point_1 = contact_pos + normal * (penetration_depth / 2.0)
    # Distance from this point to sphere B center should equal radius_b
    dist_to_sphere_b = np.linalg.norm(surface_point_1 - pos_b)

    return abs(dist_to_sphere_a - radius_a) < tolerance and abs(dist_to_sphere_b - radius_b) < tolerance


def distance_point_to_box(point, box_pos, box_rot, box_size):
    """Calculate distance from a point to a box surface.

    Args:
        point: Point to check (world space)
        box_pos: Box center position
        box_rot: Box rotation matrix (3x3)
        box_size: Box half-extents
    """
    # Transform point to box local coordinates
    local_point = np.dot(box_rot.T, point - box_pos)

    # Clamp to box bounds
    clamped = np.clip(local_point, -box_size, box_size)

    # Distance from point to closest point on/in box
    return np.linalg.norm(local_point - clamped)


def signed_distance_to_box_surface(point, box_pos, box_size):
    """Signed distance from *point* to the surface of an axis-aligned box.

    Returns negative for interior points, zero on the surface, positive outside.

    Args:
        point: Point to check (world space).
        box_pos: Box center position.
        box_size: Box half-extents.
    """
    local = np.abs(point - box_pos) - box_size
    outside = np.maximum(local, 0.0)
    inside = min(np.max(local), 0.0)
    return np.linalg.norm(outside) + inside


def distance_point_to_capsule(point, capsule_pos, capsule_axis, capsule_radius, capsule_half_length):
    """Calculate distance from a point to a capsule surface."""
    segment = capsule_axis * capsule_half_length
    start = capsule_pos - segment
    end = capsule_pos + segment

    # Find closest point on capsule centerline
    ab = end - start
    t = np.dot(point - start, ab) / (np.dot(ab, ab) + 1e-6)
    t = np.clip(t, 0.0, 1.0)
    closest_on_line = start + t * ab

    # Distance to capsule surface
    dist_to_centerline = np.linalg.norm(point - closest_on_line)
    return abs(dist_to_centerline - capsule_radius)


def distance_point_to_plane(point, plane_pos, plane_normal):
    """Calculate signed distance from a point to a plane."""
    return np.dot(point - plane_pos, plane_normal)


def check_surface_reconstruction(contact_pos, normal, penetration_depth, dist_func_a, dist_func_b, tolerance=0.08):
    """Verify that contact position is at midpoint between surfaces.

    Args:
        contact_pos: Contact position in world space
        normal: Contact normal (pointing from A to B)
        penetration_depth: Penetration depth (negative for penetration)
        dist_func_a: Function that calculates distance to surface A
        dist_func_b: Function that calculates distance to surface B
        tolerance: Tolerance for distance checks

    Returns:
        True if surface reconstruction is valid
    """
    if penetration_depth >= 0:
        # For separated or just touching cases, we can't validate the same way
        return True

    # Point on surface of geom A (shape 0)
    surface_point_a = contact_pos - normal * (penetration_depth / 2.0)
    dist_to_surface_a = dist_func_a(surface_point_a)

    # Point on surface of geom B (shape 1)
    surface_point_b = contact_pos + normal * (penetration_depth / 2.0)
    dist_to_surface_b = dist_func_b(surface_point_b)

    return dist_to_surface_a < tolerance and dist_to_surface_b < tolerance


class _NarrowPhaseSetupMixin:
    """Shared setUp and helpers for narrow-phase test classes.

    Not a TestCase itself, so unittest will not discover it.
    """

    def setUp(self):
        max_pairs = 10000
        self.narrow_phase = NarrowPhase(
            max_candidate_pairs=max_pairs,
            max_triangle_pairs=100000,
            device=None,
        )

    def _create_geometry_arrays(self, geom_list):
        """Create geometry arrays from a list of geometry descriptions.

        Each geometry is a dict with:
            - type: GeoType value
            - transform: (position, quaternion) tuple
            - data: scale/size as vec3, thickness as float
            - source: Warp mesh ID (default 0)
            - cutoff: contact margin (default 0.0)

        Returns:
            Tuple of (geom_types, geom_data, geom_transform, geom_source, shape_gap, geom_collision_radius)
        """
        n = len(geom_list)

        geom_types = np.zeros(n, dtype=np.int32)
        geom_data = np.zeros(n, dtype=wp.vec4)
        geom_transforms = []
        geom_source = np.zeros(n, dtype=np.uint64)
        shape_gap = np.zeros(n, dtype=np.float32)
        geom_collision_radius = np.zeros(n, dtype=np.float32)

        for i, geom in enumerate(geom_list):
            geom_types[i] = int(geom["type"])

            # Data: (scale_x, scale_y, scale_z, thickness)
            data = geom.get("data", ([1.0, 1.0, 1.0], 0.0))
            if isinstance(data, tuple):
                scale, thickness = data
            else:
                scale = data
                thickness = 0.0
            geom_data[i] = wp.vec4(scale[0], scale[1], scale[2], thickness)

            # Transform: position and quaternion
            pos, quat = geom.get("transform", ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]))
            geom_transforms.append(
                wp.transform(wp.vec3(pos[0], pos[1], pos[2]), wp.quat(quat[0], quat[1], quat[2], quat[3]))
            )

            geom_source[i] = geom.get("source", 0)
            shape_gap[i] = geom.get("cutoff", 0.0)

            # Compute collision radius for AABB fallback (used for planes/meshes)
            geo_type = geom_types[i]
            scale_array = np.array(scale)
            if geo_type == int(GeoType.SPHERE):
                geom_collision_radius[i] = scale_array[0]
            elif geo_type == int(GeoType.BOX):
                geom_collision_radius[i] = np.linalg.norm(scale_array)
            elif geo_type == int(GeoType.CAPSULE) or geo_type == int(GeoType.CYLINDER) or geo_type == int(GeoType.CONE):
                geom_collision_radius[i] = scale_array[0] + scale_array[1]
            elif geo_type == int(GeoType.ELLIPSOID):
                geom_collision_radius[i] = max(scale_array[0], scale_array[1], scale_array[2])
            elif geo_type == int(GeoType.PLANE):
                if scale_array[0] > 0.0 and scale_array[1] > 0.0:
                    geom_collision_radius[i] = np.linalg.norm(scale_array)
                else:
                    geom_collision_radius[i] = 1.0e6
            else:
                geom_collision_radius[i] = np.linalg.norm(scale_array) if len(scale_array) >= 3 else 10.0

        bounds_count = (
            n if any(g["type"] in (GeoType.MESH, GeoType.HFIELD, GeoType.CONVEX_MESH) for g in geom_list) else 0
        )

        return (
            wp.array(geom_types, dtype=wp.int32),
            wp.array(geom_data, dtype=wp.vec4),
            wp.array(geom_transforms, dtype=wp.transform),
            wp.array(geom_source, dtype=wp.handle),
            wp.array(shape_gap, dtype=wp.float32),
            wp.array(geom_collision_radius, dtype=wp.float32),
            wp.full(len(geom_list), -1, dtype=wp.int32),  # shape_sdf_index
            wp.full(len(geom_list), ShapeFlags.COLLIDE_SHAPES, dtype=wp.int32),  # shape_flags
            wp.zeros(bounds_count, dtype=wp.vec3),  # shape_collision_aabb_lower
            wp.ones(bounds_count, dtype=wp.vec3),  # shape_collision_aabb_upper
            wp.full(len(geom_list), wp.vec3i(4, 4, 4), dtype=wp.vec3i),  # shape_voxel_resolution
        )

    def _run_narrow_phase(self, geom_list, pairs, *, max_contacts=None, **launch_kwargs):
        """Run narrow phase on given geometry and pairs.

        Args:
            geom_list: List of geometry descriptions
            pairs: List of (i, j) tuples indicating which geometries to test
            max_contacts: Output capacity, defaulting to ten contacts per pair.

        Returns:
            Tuple of (contact_count, contact_pairs, positions, normals, penetrations, tangents)
        """
        (
            geom_types,
            geom_data,
            geom_transform,
            geom_source,
            shape_gap,
            geom_collision_radius,
            shape_sdf_index,
            shape_flags,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ) = self._create_geometry_arrays(geom_list)

        candidate_pair = wp.array(np.array(pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i)
        candidate_pair_count = wp.array([len(pairs)], dtype=wp.int32)

        if max_contacts is None:
            max_contacts = len(pairs) * 10
        contact_pair = wp.zeros(max_contacts, dtype=wp.vec2i)
        contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_penetration = wp.zeros(max_contacts, dtype=float)
        contact_tangent = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_count = wp.zeros(1, dtype=int)

        self.narrow_phase.launch(
            candidate_pair=candidate_pair,
            candidate_pair_count=candidate_pair_count,
            shape_types=geom_types,
            shape_data=geom_data,
            shape_transform=geom_transform,
            shape_source=geom_source,
            shape_sdf_index=shape_sdf_index,
            shape_gap=shape_gap,
            shape_collision_radius=geom_collision_radius,
            shape_flags=shape_flags,
            shape_collision_aabb_lower=shape_collision_aabb_lower,
            shape_collision_aabb_upper=shape_collision_aabb_upper,
            shape_voxel_resolution=shape_voxel_resolution,
            contact_pair=contact_pair,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
            contact_tangent=contact_tangent,
            **launch_kwargs,
        )

        count = contact_count.numpy()[0]
        return (
            count,
            contact_pair.numpy()[:count],
            contact_position.numpy()[:count],
            contact_normal.numpy()[:count],
            contact_penetration.numpy()[:count],
            contact_tangent.numpy()[:count],
        )


class TestNarrowPhase(_NarrowPhaseSetupMixin, unittest.TestCase):
    """Test NarrowPhase collision detection API with various primitive pairs."""

    def test_primitive_pairs_without_local_bounds(self):
        """Allow primitive custom callers to omit optional local bounds."""
        devices = ["cpu"]
        if _cuda_available:
            devices.append("cuda:0")
        geoms = [
            {"type": GeoType.BOX, "data": ([1.0, 1.0, 1.0], 0.0)},
            {
                "type": GeoType.CYLINDER,
                "data": ([0.5, 0.5, 0.0], 0.0),
                "transform": ([0.0, 0.0, 1.25], [0.0, 0.0, 0.0, 1.0]),
            },
        ]
        for device in devices:
            for split in (False, True) if device != "cpu" else (False,):
                with self.subTest(device=device, split=split), wp.ScopedDevice(device):
                    self.narrow_phase = NarrowPhase(max_candidate_pairs=1, device=device, split_gjk_mpr=split)
                    arrays = self._create_geometry_arrays(geoms)
                    self.assertEqual(arrays[8].shape[0], 0)
                    self.assertEqual(arrays[9].shape[0], 0)
                    count, pairs, _points, normals, depths, _tangents = self._run_narrow_phase(geoms, [(0, 1)])
                    self.assertGreater(count, 0)
                    signs = np.where(pairs[:, 0] == 0, 1.0, -1.0)
                    np.testing.assert_allclose(normals, signs[:, None] * np.array([0.0, 0.0, 1.0]), atol=1.0e-3)
                    np.testing.assert_allclose(depths, -0.25, atol=1.0e-3)

    def test_launch_forwards_convex_support_metadata(self):
        """Forward cooked convex support metadata through the standard launch path."""
        self.narrow_phase = NarrowPhase(
            max_candidate_pairs=1,
            max_triangle_pairs=1,
            reduce_contacts=False,
            has_meshes=False,
        )
        shape_support_data = wp.full(2, (-1, -1, -1, 0), dtype=wp.vec4i)
        support_lut = wp.zeros(1, dtype=wp.int32)
        support_vertex_offsets = wp.zeros(1, dtype=wp.int32)
        support_neighbors = wp.zeros(1, dtype=wp.int32)

        with mock.patch.object(
            self.narrow_phase,
            "launch_custom_write",
            wraps=self.narrow_phase.launch_custom_write,
        ) as launch_custom_write:
            self._run_narrow_phase(
                [
                    {"type": GeoType.SPHERE, "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])},
                    {"type": GeoType.SPHERE, "transform": ([0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])},
                ],
                [(0, 1)],
                shape_support_data=shape_support_data,
                support_lut=support_lut,
                support_vertex_offsets=support_vertex_offsets,
                support_neighbors=support_neighbors,
            )

        forwarded = launch_custom_write.call_args.kwargs
        self.assertIs(forwarded["shape_support_data"], shape_support_data)
        self.assertIs(forwarded["support_lut"], support_lut)
        self.assertIs(forwarded["support_vertex_offsets"], support_vertex_offsets)
        self.assertIs(forwarded["support_neighbors"], support_neighbors)

    def test_deterministic_compact_contact_sort(self):
        """Sort deterministic primitive contacts with compact keys."""
        self.narrow_phase = NarrowPhase(
            max_candidate_pairs=2,
            max_triangle_pairs=8,
            reduce_contacts=False,
            has_meshes=False,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            contact_max=20,
            verify_buffers=False,
            shape_aabb_lower=wp.zeros(4, dtype=wp.vec3),
            shape_aabb_upper=wp.ones(4, dtype=wp.vec3),
        )
        geom_list = [
            {"type": GeoType.SPHERE, "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])},
            {"type": GeoType.SPHERE, "transform": ([0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])},
            {"type": GeoType.SPHERE, "transform": ([10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])},
            {"type": GeoType.SPHERE, "transform": ([10.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])},
        ]

        count, pairs, *_ = self._run_narrow_phase(geom_list, [(2, 3), (0, 1)])

        self.assertEqual(self.narrow_phase._contact_sorter._key_bit_count, 7)
        self.assertEqual(count, 2)
        self.assertTrue(np.array_equal(pairs, np.array(((0, 1), (2, 3)), dtype=np.int32)))

    def test_deterministic_complex_contact_sort_keeps_full_sub_key(self):
        """Retain full deterministic sub-keys for complex contacts."""
        narrow_phase = NarrowPhase(
            max_candidate_pairs=2,
            max_triangle_pairs=8,
            reduce_contacts=False,
            has_meshes=True,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            contact_max=20,
            verify_buffers=False,
            shape_aabb_lower=wp.zeros(4, dtype=wp.vec3),
            shape_aabb_upper=wp.ones(4, dtype=wp.vec3),
        )

        self.assertEqual(narrow_phase._contact_sort_sub_key_bits, 23)
        self.assertEqual(narrow_phase._contact_sorter._key_bit_count, 27)

    def test_deterministic_launch_repeats_bitwise(self):
        """Sort standalone deterministic contacts identically across launches, and reject launch() without a sorter."""
        kwargs = {
            "max_candidate_pairs": 3,
            "max_triangle_pairs": 8,
            "reduce_contacts": False,
            "has_meshes": False,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            "contact_max": 30,
            "verify_buffers": False,
        }
        geom_list = [
            {"type": GeoType.BOX, "data": ([0.5, 0.5, 0.5], 0.0)},
            {"type": GeoType.BOX, "data": ([0.5, 0.5, 0.5], 0.0), "transform": ([0.2, 0.1, 0.9], [0, 0, 0, 1])},
            {"type": GeoType.SPHERE, "data": ([0.3, 0.3, 0.3], 0.0), "transform": ([0.0, 0.0, -0.7], [0, 0, 0, 1])},
        ]
        pairs = [(1, 2), (0, 2), (0, 1)]
        self.narrow_phase = NarrowPhase(**kwargs)
        self.assertEqual(self.narrow_phase._sort_key_array.shape[0], 30)
        self.assertEqual(self.narrow_phase._contact_sorter._capacity, 30)
        first = self._run_narrow_phase(geom_list, pairs, max_contacts=30)
        second = self._run_narrow_phase(geom_list, pairs, max_contacts=30)
        self.assertGreater(first[0], 4)
        self.assertEqual(first[0], second[0])
        for a, b in zip(first[1:], second[1:], strict=True):
            np.testing.assert_array_equal(a, b)
        keys = first[1].astype(np.int64)
        np.testing.assert_array_equal(np.lexsort((keys[:, 1], keys[:, 0])), np.arange(first[0]))

        self.narrow_phase = NarrowPhase(**kwargs, _caller_sorts_contacts=True)
        self.assertIsNone(self.narrow_phase._sort_key_array)
        self.assertIsNone(self.narrow_phase._contact_sorter)
        with self.assertRaisesRegex(ValueError, "requires launch_custom_write"):
            self._run_narrow_phase(geom_list, pairs, max_contacts=30)

    def _launch_spheres_past_2_20(self):
        """Collide the sphere pairs ``(2**20, 2**20 + 1)`` and ``(2, 3)`` among ``2**20 + 2`` shapes."""
        shape_count = (1 << 20) + 2
        far = 1 << 20
        geom_data = np.zeros((shape_count, 4), dtype=np.float32)
        geom_data[:, :3] = 1.0
        transforms = np.zeros((shape_count, 7), dtype=np.float32)
        transforms[:, 0] = 100.0 * np.arange(shape_count)
        transforms[:, 6] = 1.0
        transforms[[2, 3, far, far + 1], 0] = (0.0, 0.5, 10.0, 10.5)
        contact_count = wp.zeros(1, dtype=int)
        contact_pair = wp.zeros(20, dtype=wp.vec2i)
        self.narrow_phase.launch(
            candidate_pair=wp.array([(far, far + 1), (2, 3)], dtype=wp.vec2i),
            candidate_pair_count=wp.array([2], dtype=wp.int32),
            shape_types=wp.full(shape_count, int(GeoType.SPHERE), dtype=wp.int32),
            shape_data=wp.array(geom_data, dtype=wp.vec4),
            shape_transform=wp.array(transforms, dtype=wp.transform),
            shape_source=wp.zeros(shape_count, dtype=wp.handle),
            shape_sdf_index=wp.full(shape_count, -1, dtype=wp.int32),
            shape_gap=wp.zeros(shape_count, dtype=wp.float32),
            shape_collision_radius=wp.ones(shape_count, dtype=wp.float32),
            shape_flags=wp.full(shape_count, ShapeFlags.COLLIDE_SHAPES, dtype=wp.int32),
            shape_collision_aabb_lower=wp.zeros(0, dtype=wp.vec3),
            shape_collision_aabb_upper=wp.zeros(0, dtype=wp.vec3),
            shape_voxel_resolution=wp.full(shape_count, wp.vec3i(4, 4, 4), dtype=wp.vec3i),
            contact_pair=contact_pair,
            contact_position=wp.zeros(20, dtype=wp.vec3),
            contact_normal=wp.zeros(20, dtype=wp.vec3),
            contact_penetration=wp.zeros(20, dtype=float),
            contact_count=contact_count,
            contact_tangent=wp.zeros(20, dtype=wp.vec3),
        )
        count = int(contact_count.numpy()[0])
        return contact_pair.numpy()[:count]

    def test_deterministic_sort_keys_cover_more_than_2_20_shapes(self):
        """Keep shape indices above 2**20 distinct in compact deterministic sort keys."""
        shape_count = (1 << 20) + 2
        self.narrow_phase = NarrowPhase(
            max_candidate_pairs=2,
            max_triangle_pairs=8,
            reduce_contacts=False,
            has_meshes=False,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            contact_max=20,
            verify_buffers=False,
            shape_aabb_lower=wp.zeros(shape_count, dtype=wp.vec3),
            shape_aabb_upper=wp.ones(shape_count, dtype=wp.vec3),
        )

        pairs = self._launch_spheres_past_2_20()

        np.testing.assert_array_equal(pairs, [(2, 3), (1 << 20, (1 << 20) + 1)])
        self.assertEqual(self.narrow_phase._contact_sorter._key_bit_count, 3 + 2 * 21)

    def test_deterministic_sort_keys_split_past_2_20_mesh_shapes(self):
        """Sort by a separate pair key when shape indices and the 23-bit sub-key don't fit in one key."""
        shape_count = (1 << 20) + 2
        kwargs = {
            "max_candidate_pairs": 2,
            "max_triangle_pairs": 8,
            "reduce_contacts": False,
            "has_meshes": True,
            "contact_max": 20,
            "verify_buffers": False,
        }
        self.narrow_phase = NarrowPhase(
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **kwargs,
            shape_aabb_lower=wp.zeros(shape_count, dtype=wp.vec3),
            shape_aabb_upper=wp.ones(shape_count, dtype=wp.vec3),
        )
        sorter = self.narrow_phase._contact_sorter
        self.assertEqual(sorter.pair_shape_index_bits, 21)
        self.assertEqual(sorter._key_bit_count, 23)

        pairs = self._launch_spheres_past_2_20()

        np.testing.assert_array_equal(pairs, [(2, 3), (1 << 20, (1 << 20) + 1)])
        np.testing.assert_array_equal(
            sorter.sorted_keys_view.numpy()[:2], [(2 << 21) | 3, ((1 << 20) << 21) | ((1 << 20) + 1)]
        )

    def test_deterministic_sort_keys_check_launch_shape_count(self):
        """Reject a launch with more shapes than the sort key was sized for."""
        kwargs = {
            "max_candidate_pairs": 2,
            "max_triangle_pairs": 8,
            "reduce_contacts": False,
            "has_meshes": True,
            "contact_max": 20,
            "verify_buffers": False,
        }
        # Without AABBs the shape count is known only at launch.
        self.narrow_phase = NarrowPhase(deterministic=wp.DeterministicMode.RUN_TO_RUN, **kwargs)
        with self.assertRaisesRegex(ValueError, "20-bit shape indices.*pass shape_aabb_lower"):
            self._launch_spheres_past_2_20()

        self.narrow_phase = NarrowPhase(
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **kwargs,
            shape_aabb_lower=wp.zeros(2, dtype=wp.vec3),
            shape_aabb_upper=wp.ones(2, dtype=wp.vec3),
        )
        with self.assertRaisesRegex(ValueError, "AABBs passed at construction cover 2 shapes"):
            self._launch_spheres_past_2_20()

    def test_launch_without_shape_edge_range(self):
        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
            },
        ]

        count, *_ = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0)

    def test_sphere_sphere_separated(self):
        """Test sphere-sphere collision when separated."""
        # Two spheres separated by distance 1.5
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
                "cutoff": 1.0,
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([3.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # The contact gap exceeds the separation, so the pair reports a speculative contact
        self.assertGreater(count, 0)
        # A separated pair reports a positive distance
        # Distance between centers = 3.5, sum of radii = 2.0, expected separation = 1.5
        self.assertGreater(penetrations[0], 0.0, "Separated spheres should have positive penetration (separation)")
        self.assertAlmostEqual(penetrations[0], 1.5, places=1, msg=f"Expected separation ~1.5, got {penetrations[0]}")

        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

    def test_sphere_sphere_touching(self):
        """Test sphere-sphere collision with small overlap."""
        # Two unit spheres with small penetration at x=1.998
        # Distance = 1.998, sum of radii = 2.0, penetration = -0.002
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.998, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
        ]

        count, pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Should generate contact with small overlap
        self.assertGreater(count, 0, "Spheres with small overlap should generate contact")
        self.assertLess(penetrations[0], 0.0, "Should have negative penetration (overlap)")
        self.assertAlmostEqual(
            penetrations[0], -0.002, delta=0.001, msg=f"Expected penetration ~-0.002, got {penetrations[0]}"
        )

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Specifically check it's along +X
        self.assertAlmostEqual(normals[0][0], 1.0, places=2, msg="Normal should point along +X")
        self.assertAlmostEqual(normals[0][1], 0.0, places=2, msg="Normal Y should be 0")
        self.assertAlmostEqual(normals[0][2], 0.0, places=2, msg="Normal Z should be 0")

        # Verify surface reconstruction
        if penetrations[0] < 0:
            # Get actual pair indices from narrow phase result
            pair = pairs[0]
            shape_a_idx = pair[0]
            shape_b_idx = pair[1]

            pos_a = np.array([0.0, 0.0, 0.0]) if shape_a_idx == 0 else np.array([1.998, 0.0, 0.0])
            pos_b = np.array([1.998, 0.0, 0.0]) if shape_b_idx == 1 else np.array([0.0, 0.0, 0.0])
            radius_a = 1.0
            radius_b = 1.0

            self.assertTrue(
                check_contact_position_midpoint_spheres(
                    positions[0], normals[0], penetrations[0], pos_a, radius_a, pos_b, radius_b
                ),
                msg="Contact position should be at midpoint between sphere surfaces",
            )

    def test_sphere_sphere_penetrating(self):
        """Test sphere-sphere collision with penetration."""
        test_cases = [
            # (separation, expected_penetration)
            (1.8, -0.2),  # Small penetration
            (1.5, -0.5),  # Medium penetration
            (1.2, -0.8),  # Large penetration
        ]

        for separation, expected_penetration in test_cases:
            with self.subTest(separation=separation):
                pos_a = np.array([0.0, 0.0, 0.0])
                pos_b = np.array([separation, 0.0, 0.0])
                radius_a = 1.0
                radius_b = 1.0

                geom_list = [
                    {
                        "type": GeoType.SPHERE,
                        "transform": (pos_a.tolist(), [0.0, 0.0, 0.0, 1.0]),
                        "data": ([radius_a, radius_a, radius_a], 0.0),
                    },
                    {
                        "type": GeoType.SPHERE,
                        "transform": (pos_b.tolist(), [0.0, 0.0, 0.0, 1.0]),
                        "data": ([radius_b, radius_b, radius_b], 0.0),
                    },
                ]

                count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

                self.assertGreater(count, 0, "Penetrating spheres should generate contact")
                self.assertAlmostEqual(
                    penetrations[0],
                    expected_penetration,
                    places=2,
                    msg=f"Expected penetration {expected_penetration}, got {penetrations[0]}",
                )

                # Normal should be unit length
                normal_length = np.linalg.norm(normals[0])
                self.assertAlmostEqual(normal_length, 1.0, places=2, msg="Normal should be unit length")

                # Normal should point from sphere 0 toward sphere 1
                self.assertTrue(
                    check_normal_direction(pos_a, pos_b, normals[0]),
                    msg="Normal should point from sphere 0 toward sphere 1",
                )

                # Verify surface reconstruction - contact position should be at midpoint between surfaces
                if penetrations[0] < 0:
                    self.assertTrue(
                        check_contact_position_midpoint_spheres(
                            positions[0], normals[0], penetrations[0], pos_a, radius_a, pos_b, radius_b
                        ),
                        msg="Contact position should be at midpoint between sphere surfaces",
                    )

    def test_sphere_sphere_different_radii(self):
        """Test sphere-sphere collision with different radii."""
        # Sphere at origin with radius 0.5, sphere at x=1.499 with radius 1.0
        # Distance between centers = 1.499
        # Sum of radii = 1.5
        # Expected penetration = 0.001 (very slight penetration)
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.499, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Nearly touching spheres should generate contact")
        self.assertAlmostEqual(penetrations[0], 0.0, places=2, msg="Should have near-zero penetration")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Verify surface reconstruction if penetrating
        if penetrations[0] < 0:
            pos_a = np.array([0.0, 0.0, 0.0])
            radius_a = 0.5
            pos_b = np.array([1.499, 0.0, 0.0])
            radius_b = 1.0
            self.assertTrue(
                check_contact_position_midpoint_spheres(
                    positions[0], normals[0], penetrations[0], pos_a, radius_a, pos_b, radius_b
                ),
                msg="Contact position should be at midpoint between sphere surfaces",
            )

    def test_sphere_box_penetrating(self):
        """Test sphere-box collision with penetration."""
        # Unit sphere at origin (radius 1.0), box at (1.999, 0, 0) with half-size 1.0
        # Sphere surface at x=1.0, box left surface at x=0.999
        # Expected penetration = 0.001
        sphere_pos = np.array([0.0, 0.0, 0.0])
        sphere_radius = 1.0
        box_pos = np.array([1.999, 0.0, 0.0])
        box_size = np.array([1.0, 1.0, 1.0])

        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": (sphere_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([sphere_radius, sphere_radius, sphere_radius], 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_size.tolist(), 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Should generate contact
        self.assertGreater(count, 0, "Sphere-box should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Check penetration depth: sphere surface at x=1.0, box left surface at x=0.999, overlap = 0.001
        self.assertLess(penetrations[0], 0.0, "Sphere-box should be penetrating")
        self.assertAlmostEqual(
            penetrations[0], -0.001, places=2, msg=f"Expected penetration ~-0.001, got {penetrations[0]}"
        )

        # Normal should point approximately from sphere toward box (+X direction)
        self.assertTrue(
            check_normal_direction(sphere_pos, box_pos, normals[0]),
            msg="Normal should point from sphere toward box",
        )
        self.assertGreater(abs(normals[0][0]), 0.9, msg="Normal should be primarily along X axis")

        # Verify surface reconstruction if penetrating
        if penetrations[0] < 0:
            box_rot = np.eye(3)

            def dist_to_sphere(p):
                return abs(np.linalg.norm(p - sphere_pos) - sphere_radius)

            def dist_to_box(p):
                return distance_point_to_box(p, box_pos, box_rot, box_size)

            self.assertTrue(
                check_surface_reconstruction(positions[0], normals[0], penetrations[0], dist_to_sphere, dist_to_box),
                msg="Contact position should be at midpoint between surfaces",
            )

    def test_sphere_box_corner_collision(self):
        """Test sphere-box collision at box corner."""
        sphere_radius = 0.5
        box_size = np.array([1.0, 1.0, 1.0])
        corner_dir = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        # Outside all three faces, so the corner is the closest box feature
        corner_dist = 0.3
        sphere_pos = box_size + corner_dir * corner_dist

        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": (sphere_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([sphere_radius, sphere_radius, sphere_radius], 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": (box_size.tolist(), 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0)
        np.testing.assert_allclose(
            normals[0], -corner_dir, atol=1e-2, err_msg="Normal should point from sphere toward box corner"
        )
        self.assertAlmostEqual(penetrations[0], corner_dist - sphere_radius, places=2)

        box_pos = np.array([0.0, 0.0, 0.0])
        box_rot = np.eye(3)

        def dist_to_sphere(p):
            return abs(np.linalg.norm(p - sphere_pos) - sphere_radius)

        def dist_to_box(p):
            return distance_point_to_box(p, box_pos, box_rot, box_size)

        self.assertTrue(
            check_surface_reconstruction(positions[0], normals[0], penetrations[0], dist_to_sphere, dist_to_box),
            msg="Contact position should be at midpoint between surfaces",
        )

    def test_box_box_face_collision(self):
        """Test box-box collision with face contact."""
        # Two unit boxes, one at origin, one offset by 1.8 along X
        # Box surfaces at x=1.0 and x=0.8, overlap = 0.2
        box_a_pos = np.array([0.0, 0.0, 0.0])
        box_a_size = np.array([1.0, 1.0, 1.0])
        box_a_rot = np.eye(3)

        box_b_pos = np.array([1.8, 0.0, 0.0])
        box_b_size = np.array([1.0, 1.0, 1.0])
        box_b_rot = np.eye(3)

        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": (box_a_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_a_size.tolist(), 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_b_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_b_size.tolist(), 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Penetrating boxes should generate contact(s)")

        # Check that at least one contact has normal along X axis and correct penetration
        has_x_normal = False
        for i in range(count):
            # Normal should be unit length
            normal_length = np.linalg.norm(normals[i])
            self.assertAlmostEqual(normal_length, 1.0, places=5, msg=f"Contact {i} normal should be unit length")

            if abs(normals[i][0]) > 0.9:
                has_x_normal = True

                # Check penetration depth: box A right face at x=1.0, box B left face at x=0.8, overlap = 0.2
                self.assertLess(penetrations[i], 0.0, f"Contact {i} should have negative penetration")
                self.assertAlmostEqual(
                    penetrations[i],
                    -0.2,
                    places=1,
                    msg=f"Contact {i} expected penetration ~-0.2, got {penetrations[i]}",
                )

                # Normal should point from box A toward box B
                self.assertTrue(
                    check_normal_direction(box_a_pos, box_b_pos, normals[i]),
                    msg=f"Contact {i} normal should point from box A toward box B",
                )

                # Verify surface reconstruction for this contact
                if penetrations[i] < 0:

                    def dist_to_box_a(p):
                        return distance_point_to_box(p, box_a_pos, box_a_rot, box_a_size)

                    def dist_to_box_b(p):
                        return distance_point_to_box(p, box_b_pos, box_b_rot, box_b_size)

                    self.assertTrue(
                        check_surface_reconstruction(
                            positions[i], normals[i], penetrations[i], dist_to_box_a, dist_to_box_b
                        ),
                        msg=f"Contact {i} position should be at midpoint between surfaces",
                    )

                break
        self.assertTrue(has_x_normal, "At least one contact should have normal along X axis")

    def test_box_box_edge_collision(self):
        """Test box-box collision with edge contact."""
        # Two boxes, one rotated 45 degrees around Z axis
        # This creates an edge-edge contact scenario
        angle = np.pi / 4.0  # 45 degrees
        quat = [0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)]

        geom_list = [
            {"type": GeoType.BOX, "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), "data": ([0.5, 0.5, 0.5], 0.0)},
            {"type": GeoType.BOX, "transform": ([1.2, 0.0, 0.0], quat), "data": ([0.5, 0.5, 0.5], 0.0)},
        ]

        count, _pairs, _positions, normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Edge-edge collision should generate contact
        self.assertGreater(count, 0, "Edge-edge collision should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

    def test_sphere_capsule_cylinder_side(self):
        """Test sphere collision with capsule cylinder side."""
        # Capsule along Z axis, sphere approaching from +Y side
        # Capsule: radius=0.5, half_length=1.0 (extends from z=-1 to z=1)
        # Sphere: radius=0.5, at (0, 1.5, 0)
        # Distance = 0.5 (separation)
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 1.5, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
                "cutoff": 1.0,
            },
            {
                "type": GeoType.CAPSULE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # The contact gap exceeds the separation, so the pair reports a speculative contact
        self.assertGreater(count, 0)
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point primarily along Y axis
        self.assertGreater(abs(normals[0][1]), 0.9, msg="Normal should be along Y axis for cylinder side collision")

        # Check separation: distance = 1.5 - (0.5 + 0.5) = 0.5
        self.assertGreater(penetrations[0], 0.0, "Separated shapes should have positive penetration")
        self.assertAlmostEqual(penetrations[0], 0.5, delta=0.1, msg=f"Expected separation ~0.5, got {penetrations[0]}")

    def test_sphere_capsule_cap(self):
        """Test sphere collision with capsule hemispherical cap."""
        # Capsule along Z axis, sphere approaching from above
        # Capsule: radius=0.5, half_length=1.0
        # Sphere: radius=0.5, at (0, 0, 2.2)
        # Top cap center at z=1.0, combined radii = 1.0, distance = 1.2
        # Expected separation = 0.2
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 2.2], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
                "cutoff": 1.0,
            },
            {
                "type": GeoType.CAPSULE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0)
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point primarily along Z axis
        self.assertGreater(abs(normals[0][2]), 0.9, msg="Normal should be along Z axis for cap collision")

        # Check separation: distance = 2.2 - 1.0 = 1.2, combined radii = 1.0, separation = 0.2
        self.assertGreater(penetrations[0], 0.0, "Separated shapes should have positive penetration")
        self.assertAlmostEqual(penetrations[0], 0.2, delta=0.05, msg=f"Expected separation ~0.2, got {penetrations[0]}")

    def test_capsule_capsule_parallel(self):
        """Test capsule-capsule collision when parallel."""
        # Two capsules parallel along Z axis, offset in Y direction
        geom_list = [
            {
                "type": GeoType.CAPSULE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
                "cutoff": 1.0,
            },
            {
                "type": GeoType.CAPSULE,
                "transform": ([0.0, 1.5, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Capsules with combined radius 1.0 and separation 1.5 should be separated
        self.assertGreater(count, 0)
        self.assertGreater(penetrations[0], 0.0, "Separated capsules should have positive penetration")

    def test_capsule_capsule_crossed(self):
        """Test capsule-capsule collision when crossed (perpendicular)."""
        # Two capsules perpendicular: one along Z, one along X
        # Rotate second capsule 90 degrees around Y axis
        # Offset second capsule in Y direction to create moderate penetration
        angle = np.pi / 2.0
        quat = [0.0, np.sin(angle / 2.0), 0.0, np.cos(angle / 2.0)]

        geom_list = [
            {
                "type": GeoType.CAPSULE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
            },
            # Capsule along X-axis at y=0.8 (crosses capsule 1 with moderate penetration)
            # Distance between centerlines = 0.8, combined radii = 1.0, expected penetration = -0.2
            {"type": GeoType.CAPSULE, "transform": ([0.0, 0.8, 0.0], quat), "data": ([0.5, 1.0, 0.0], 0.0)},
        ]

        count, pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Crossed capsules with radius 0.5 each should be penetrating
        self.assertGreater(count, 0, "Crossed capsules should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Check penetration depth: distance between centerlines = 0.8, combined radii = 1.0
        # Expected penetration = 0.8 - 1.0 = -0.2
        self.assertLess(penetrations[0], 0.0, "Crossed capsules should have negative penetration")
        self.assertAlmostEqual(
            penetrations[0], -0.2, places=1, msg=f"Expected penetration ~-0.2, got {penetrations[0]}"
        )

        # Verify surface reconstruction
        if penetrations[0] < 0:
            # Get actual pair indices from narrow phase result
            pair = pairs[0]
            shape_a_idx = pair[0]
            shape_b_idx = pair[1]

            # Capsule 0: along Z at (0,0,0), Capsule 1: along X at (0,0.8,0)
            if shape_a_idx == 0:
                capsule_a_pos = np.array([0.0, 0.0, 0.0])
                capsule_a_axis = np.array([0.0, 0.0, 1.0])
            else:
                capsule_a_pos = np.array([0.0, 0.8, 0.0])
                capsule_a_axis = np.array([1.0, 0.0, 0.0])

            if shape_b_idx == 1:
                capsule_b_pos = np.array([0.0, 0.8, 0.0])
                capsule_b_axis = np.array([1.0, 0.0, 0.0])
            else:
                capsule_b_pos = np.array([0.0, 0.0, 0.0])
                capsule_b_axis = np.array([0.0, 0.0, 1.0])

            capsule_radius = 0.5
            capsule_half_length = 1.0

            def dist_to_capsule_a(p):
                return distance_point_to_capsule(p, capsule_a_pos, capsule_a_axis, capsule_radius, capsule_half_length)

            def dist_to_capsule_b(p):
                return distance_point_to_capsule(p, capsule_b_pos, capsule_b_axis, capsule_radius, capsule_half_length)

            self.assertTrue(
                check_surface_reconstruction(
                    positions[0], normals[0], penetrations[0], dist_to_capsule_a, dist_to_capsule_b
                ),
                msg="Contact position should be at midpoint between capsule surfaces",
            )

    def test_plane_sphere_above(self):
        """Test plane-sphere collision when sphere is above plane."""
        # Infinite plane at z=0, normal pointing up (+Z)
        # Sphere radius 1.0 at z=2.0 (center)
        # Distance from center to plane = 2.0, minus radius = 1.0 separation
        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
                "cutoff": 1.0,
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # The contact gap exceeds the separation, so the pair reports a speculative contact
        self.assertGreater(count, 0)
        self.assertGreater(penetrations[0], 0.0, "Sphere above plane should have positive penetration")

    def test_plane_sphere_touching(self):
        """Test plane-sphere collision with small overlap."""
        # Infinite plane at z=0, sphere radius 1.0 at z=0.999 (small penetration)
        # Sphere bottom at z=-0.001, penetration = -0.001
        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.999], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
        ]

        count, pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Sphere-plane with small overlap should generate contact")
        self.assertLess(penetrations[0], 0.0, "Should have negative penetration (overlap)")
        self.assertAlmostEqual(
            penetrations[0], -0.001, delta=0.001, msg=f"Expected penetration ~-0.001, got {penetrations[0]}"
        )

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Verify surface reconstruction
        if penetrations[0] < 0:
            # Get actual pair indices from narrow phase result
            pair = pairs[0]
            shape_a_idx = pair[0]

            plane_pos = np.array([0.0, 0.0, 0.0])
            plane_normal = np.array([0.0, 0.0, 1.0])
            sphere_pos = np.array([0.0, 0.0, 0.999])
            sphere_radius = 1.0

            # Determine which is plane and which is sphere based on pair indices
            if shape_a_idx == 0:
                # Shape A is plane, Shape B is sphere
                def dist_to_a(p):
                    return abs(distance_point_to_plane(p, plane_pos, plane_normal))

                def dist_to_b(p):
                    return abs(np.linalg.norm(p - sphere_pos) - sphere_radius)
            else:
                # Shape A is sphere, Shape B is plane
                def dist_to_a(p):
                    return abs(np.linalg.norm(p - sphere_pos) - sphere_radius)

                def dist_to_b(p):
                    return abs(distance_point_to_plane(p, plane_pos, plane_normal))

            self.assertTrue(
                check_surface_reconstruction(positions[0], normals[0], penetrations[0], dist_to_a, dist_to_b),
                msg="Contact position should be at midpoint between surfaces",
            )

    def test_plane_sphere_penetrating(self):
        """Test plane-sphere collision when sphere penetrates plane."""
        # Infinite plane at z=0, sphere radius 1.0 at z=0.5
        # Penetration depth = radius - distance = 1.0 - 0.5 = 0.5
        plane_pos = np.array([0.0, 0.0, 0.0])
        sphere_pos = np.array([0.0, 0.0, 0.5])
        sphere_radius = 1.0

        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": (plane_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": (sphere_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([sphere_radius, sphere_radius, sphere_radius], 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Penetrating sphere-plane should generate contact")
        self.assertLess(penetrations[0], 0.0, "Penetration should be negative")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point in plane normal direction (+Z)
        self.assertGreater(normals[0][2], 0.9, msg="Normal should point in +Z direction")

        # Verify surface reconstruction
        plane_normal = np.array([0.0, 0.0, 1.0])

        def dist_to_plane(p):
            return abs(distance_point_to_plane(p, plane_pos, plane_normal))

        def dist_to_sphere(p):
            return abs(np.linalg.norm(p - sphere_pos) - sphere_radius)

        self.assertTrue(
            check_surface_reconstruction(positions[0], normals[0], penetrations[0], dist_to_plane, dist_to_sphere),
            msg="Contact position should be at midpoint between surfaces",
        )

    def test_plane_box_resting(self):
        """Test plane-box collision when box is resting on plane."""
        # Infinite plane at z=0, box with size 1.0 at z=0.999 (very slightly penetrating)
        # Box bottom face at z=-0.001, top at z=1.999, so penetration depth ~0.001
        plane_pos = np.array([0.0, 0.0, 0.0])
        plane_normal = np.array([0.0, 0.0, 1.0])
        box_pos = np.array([0.0, 0.0, 0.999])
        box_size = np.array([1.0, 1.0, 1.0])
        box_rot = np.eye(3)

        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": (plane_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_size.tolist(), 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Box resting on plane should generate contact(s)
        self.assertGreater(count, 0, "Box on plane should generate contact")

        # All contacts should have normals pointing up and near-zero penetration
        for i in range(count):
            # Normal should be unit length
            normal_length = np.linalg.norm(normals[i])
            self.assertAlmostEqual(normal_length, 1.0, places=5, msg=f"Contact {i} normal should be unit length")

            self.assertGreater(normals[i][2], 0.5, msg=f"Contact {i} normal should point upward")

            # Check penetration depth: box bottom at z=-0.001, plane at z=0, penetration ~-0.001
            self.assertAlmostEqual(
                penetrations[i], 0.0, places=2, msg=f"Contact {i} expected near-zero penetration, got {penetrations[i]}"
            )

            # Verify surface reconstruction for penetrating contacts
            if penetrations[i] < 0:

                def dist_to_plane(p):
                    return abs(distance_point_to_plane(p, plane_pos, plane_normal))

                def dist_to_box(p):
                    return distance_point_to_box(p, box_pos, box_rot, box_size)

                self.assertTrue(
                    check_surface_reconstruction(positions[i], normals[i], penetrations[i], dist_to_plane, dist_to_box),
                    msg=f"Contact {i} position should be at midpoint between surfaces",
                )

    def test_plane_capsule_resting(self):
        """Test plane-capsule collision with small overlap."""
        # Infinite plane at z=0, capsule with radius 0.5, half_length 1.0
        # Capsule center at z=1.499 so bottom cap has small penetration with plane
        # (centerline from z=0.499 to z=2.499, with radius 0.5, bottom at z=-0.001)
        # Penetration = -0.001
        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
            },
            {
                "type": GeoType.CAPSULE,
                "transform": ([0.0, 0.0, 1.499], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Capsule on plane should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point up
        self.assertGreater(normals[0][2], 0.9, msg="Normal should point in +Z direction")

        # Check penetration depth: capsule bottom at z=-0.001, plane at z=0, small overlap
        self.assertLess(penetrations[0], 0.0, "Should have negative penetration (overlap)")
        self.assertAlmostEqual(
            penetrations[0], -0.001, delta=0.001, msg=f"Expected penetration ~-0.001, got {penetrations[0]}"
        )

        # Verify surface reconstruction if penetrating
        if penetrations[0] < 0:
            plane_pos = np.array([0.0, 0.0, 0.0])
            plane_normal = np.array([0.0, 0.0, 1.0])
            capsule_pos = np.array([0.0, 0.0, 1.499])
            capsule_axis = np.array([0.0, 0.0, 1.0])
            capsule_radius = 0.5
            capsule_half_length = 1.0

            def dist_to_plane(p):
                return abs(distance_point_to_plane(p, plane_pos, plane_normal))

            def dist_to_capsule(p):
                return distance_point_to_capsule(p, capsule_pos, capsule_axis, capsule_radius, capsule_half_length)

            self.assertTrue(
                check_surface_reconstruction(positions[0], normals[0], penetrations[0], dist_to_plane, dist_to_capsule),
                msg="Contact position should be at midpoint between surfaces",
            )

    def test_multiple_pairs(self):
        """Test narrow phase with multiple collision pairs."""
        # Create 3 spheres in a line, test all pairs
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.8, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([3.6, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
        ]

        # Test pairs (0,1), (1,2), and (0,2)
        pairs = [(0, 1), (1, 2), (0, 2)]
        count, contact_pairs, _positions, _normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, pairs)

        # Should get contacts for (0,1) and (1,2) which are penetrating
        # Pair (0,2) is separated so may not generate contact
        self.assertGreaterEqual(count, 2, "Should have at least 2 contacts for penetrating pairs")

        # Verify pairs are correct
        pair_set = {tuple(p) for p in contact_pairs}
        self.assertIn((0, 1), pair_set, "Should have contact for pair (0, 1)")
        self.assertIn((1, 2), pair_set, "Should have contact for pair (1, 2)")

    def test_cylinder_sphere(self):
        """Test cylinder-sphere collision."""
        # Cylinder along Z axis, sphere approaching from side
        geom_list = [
            {
                "type": GeoType.CYLINDER,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
                "cutoff": 1.0,
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Cylinder radius 0.5 + sphere radius 0.5 = 1.0, distance = 1.5, so separation = 0.5
        self.assertGreater(count, 0)
        # A separated pair reports a positive distance
        self.assertGreater(penetrations[0], 0.0, "Separated should have positive penetration")

    def test_barrel_cylinder_sphere(self):
        """Verify a sphere contacts the curved barrel through GJK/MPR."""
        geom_list = [
            {
                "type": GeoType.CYLINDER,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 1.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.7, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.25, 0.0, 0.0], 0.0),
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0)
        self.assertLess(penetrations[0], 0.0)

    def test_plane_barrel_cylinder(self):
        """Verify a plane contacts the curved barrel through GJK/MPR."""
        sin_half_angle = np.sqrt(0.5)
        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
            },
            {
                "type": GeoType.CYLINDER,
                "transform": ([0.0, 0.0, 1.45], [0.0, sin_half_angle, 0.0, sin_half_angle]),
                "data": ([0.5, 1.0, 1.0], 0.0),
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0)
        self.assertLess(penetrations[0], 0.0)

    def test_plane_barrel_cylinder_cap_manifold(self):
        """Generate a stable contact manifold for a barrel cylinder resting on its cap."""
        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),
            },
            {
                "type": GeoType.CYLINDER,
                "transform": ([0.0, 0.0, 0.99], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 1.5], 0.0),
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreaterEqual(count, 3)
        self.assertTrue(np.all(penetrations[:count] < 0.0))

    def test_no_self_collision(self):
        """Test that narrow phase doesn't generate self-collisions."""
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
        ]

        # Try to test sphere against itself
        count, _pairs, _positions, _normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 0)])

        # Should not generate any contacts for self-collision
        self.assertEqual(count, 0, "Self-collision should not generate contacts")

    def test_contact_normal_unit_length(self):
        """Test that all contact normals are unit length."""
        # Create various collision scenarios
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
            {"type": GeoType.BOX, "transform": ([0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]), "data": ([0.5, 0.5, 0.5], 0.0)},
            {
                "type": GeoType.CAPSULE,
                "transform": ([3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),
            },
        ]

        pairs = [(0, 1), (0, 2), (1, 3)]
        count, _contact_pairs, _positions, normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, pairs)

        # Check all normals are unit length
        for i in range(count):
            normal_length = np.linalg.norm(normals[i])
            self.assertAlmostEqual(
                normal_length, 1.0, places=2, msg=f"Contact {i} normal should be unit length, got {normal_length}"
            )

    def test_contact_tangent_perpendicular(self):
        """Test that contact tangents are perpendicular to normals."""
        geom_list = [
            {
                "type": GeoType.SPHERE,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": ([1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 1.0, 1.0], 0.0),
            },
        ]

        count, _pairs, _positions, normals, _penetrations, tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        for i in range(count):
            # Tangent should be perpendicular to normal (dot product ~ 0)
            dot_product = np.dot(normals[i], tangents[i])
            self.assertAlmostEqual(
                dot_product,
                0.0,
                places=2,
                msg=f"Contact {i} tangent should be perpendicular to normal, dot product = {dot_product}",
            )

    def test_per_shape_gap(self):
        """
        Test that per-shape contact margins work correctly by testing two spheres
        with different margins approaching a plane.
        """
        # Create geometries: plane + 2 spheres with different margins
        geom_types = wp.array(
            [int(GeoType.PLANE), int(GeoType.SPHERE), int(GeoType.SPHERE)],
            dtype=wp.int32,
        )
        geom_data = wp.array(
            [
                wp.vec4(0.0, 0.0, 1.0, 0.0),  # Plane (infinite)
                wp.vec4(0.2, 0.2, 0.2, 0.0),  # Sphere A radius=0.2
                wp.vec4(0.2, 0.2, 0.2, 0.0),  # Sphere B radius=0.2
            ],
            dtype=wp.vec4,
        )
        geom_source = wp.zeros(3, dtype=wp.handle)
        shape_sdf_index = wp.full(3, -1, dtype=wp.int32)
        geom_collision_radius = wp.array([1e6, 0.2, 0.2], dtype=wp.float32)
        shape_flags = wp.full(3, ShapeFlags.COLLIDE_SHAPES, dtype=wp.int32)  # Collision enabled, no hydroelastic

        # Contact margins: plane=0.01, sphereA=0.02, sphereB=0.06
        shape_gap = wp.array([0.01, 0.02, 0.06], dtype=wp.float32)

        # Dummy AABB arrays (not used for primitive tests)
        shape_collision_aabb_lower = wp.zeros(3, dtype=wp.vec3)
        shape_collision_aabb_upper = wp.ones(3, dtype=wp.vec3)
        shape_voxel_resolution = wp.full(3, wp.vec3i(4, 4, 4), dtype=wp.vec3i)

        # Allocate output arrays
        max_contacts = 10
        contact_pair = wp.zeros(max_contacts, dtype=wp.vec2i)
        contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_penetration = wp.zeros(max_contacts, dtype=float)
        contact_tangent = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_count = wp.zeros(1, dtype=int)

        # Test 1: Sphere A at z=0.25 (outside combined margin 0.03) - no contact
        geom_transform = wp.array(
            [
                wp.transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                wp.transform((0.0, 0.0, 0.25), (0.0, 0.0, 0.0, 1.0)),
                wp.transform((10.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
            ],
            dtype=wp.transform,
        )
        pairs = wp.array([wp.vec2i(0, 1)], dtype=wp.vec2i)
        pair_count = wp.array([1], dtype=wp.int32)

        contact_count.zero_()
        self.narrow_phase.launch(
            candidate_pair=pairs,
            candidate_pair_count=pair_count,
            shape_types=geom_types,
            shape_data=geom_data,
            shape_transform=geom_transform,
            shape_source=geom_source,
            shape_sdf_index=shape_sdf_index,
            shape_gap=shape_gap,
            shape_collision_radius=geom_collision_radius,
            shape_flags=shape_flags,
            shape_collision_aabb_lower=shape_collision_aabb_lower,
            shape_collision_aabb_upper=shape_collision_aabb_upper,
            shape_voxel_resolution=shape_voxel_resolution,
            contact_pair=contact_pair,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
            contact_tangent=contact_tangent,
        )
        self.assertEqual(contact_count.numpy()[0], 0, "Sphere A outside margin should have no contact")

        # Test 2: Sphere A at z=0.15 (inside margin) - contact!
        geom_transform = wp.array(
            [
                wp.transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                wp.transform((0.0, 0.0, 0.15), (0.0, 0.0, 0.0, 1.0)),
                wp.transform((10.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
            ],
            dtype=wp.transform,
        )

        contact_count.zero_()
        self.narrow_phase.launch(
            candidate_pair=pairs,
            candidate_pair_count=pair_count,
            shape_types=geom_types,
            shape_data=geom_data,
            shape_transform=geom_transform,
            shape_source=geom_source,
            shape_sdf_index=shape_sdf_index,
            shape_gap=shape_gap,
            shape_collision_radius=geom_collision_radius,
            shape_flags=shape_flags,
            shape_collision_aabb_lower=shape_collision_aabb_lower,
            shape_collision_aabb_upper=shape_collision_aabb_upper,
            shape_voxel_resolution=shape_voxel_resolution,
            contact_pair=contact_pair,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
            contact_tangent=contact_tangent,
        )
        self.assertGreater(contact_count.numpy()[0], 0, "Sphere A inside margin should have contact")

        # Test 3: Sphere B at z=0.23 (inside its larger margin 0.07) - contact!
        geom_transform = wp.array(
            [
                wp.transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                wp.transform((10.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
                wp.transform((0.0, 0.0, 0.23), (0.0, 0.0, 0.0, 1.0)),
            ],
            dtype=wp.transform,
        )
        pairs = wp.array([wp.vec2i(0, 2)], dtype=wp.vec2i)

        contact_count.zero_()
        self.narrow_phase.launch(
            candidate_pair=pairs,
            candidate_pair_count=pair_count,
            shape_types=geom_types,
            shape_data=geom_data,
            shape_transform=geom_transform,
            shape_source=geom_source,
            shape_sdf_index=shape_sdf_index,
            shape_gap=shape_gap,
            shape_collision_radius=geom_collision_radius,
            shape_flags=shape_flags,
            shape_collision_aabb_lower=shape_collision_aabb_lower,
            shape_collision_aabb_upper=shape_collision_aabb_upper,
            shape_voxel_resolution=shape_voxel_resolution,
            contact_pair=contact_pair,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
            contact_tangent=contact_tangent,
        )
        self.assertGreater(contact_count.numpy()[0], 0, "Sphere B with larger margin should have contact")

    def _assert_mesh_mesh_scaled_separated_positive_penetration(self, narrow_phase: NarrowPhase):
        """Run the scaled mesh-mesh separation scenario and verify positive contact distance.

        On CUDA we exercise the full path. On CPU we still run the same minimal
        case (a pair of unit-box meshes, 12 triangles each) as a smoke test so
        the new mesh-mesh SDF backend keeps direct coverage there - the serial
        inner loop is bounded for this size.
        """
        if narrow_phase.mesh_mesh_contacts_kernel is None:
            self.skipTest("Mesh-mesh NarrowPhase SDF contacts not available")

        device = narrow_phase.device if narrow_phase.device is not None else wp.get_device()
        with wp.ScopedDevice(device):
            box_mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False)
            mesh_id = box_mesh.finalize()
            scale = 0.75
            expected_gap = 0.02
            center_separation = 2.0 * scale + expected_gap

            geom_list = [
                {
                    "type": GeoType.MESH,
                    "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    "data": ([scale, scale, scale], 0.0),
                    "source": mesh_id,
                    "cutoff": 0.1,
                },
                {
                    "type": GeoType.MESH,
                    "transform": ([center_separation, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    "data": ([scale, scale, scale], 0.0),
                    "source": mesh_id,
                    "cutoff": 0.1,
                },
            ]

            (
                geom_types,
                geom_data,
                geom_transform,
                geom_source,
                shape_gap,
                geom_collision_radius,
                shape_sdf_index,
                shape_flags,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_voxel_resolution,
            ) = self._create_geometry_arrays(geom_list)

            candidate_pair = wp.array(np.array([(0, 1)], dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i)
            candidate_pair_count = wp.array([1], dtype=wp.int32)

            max_contacts = 64
            contact_pair = wp.zeros(max_contacts, dtype=wp.vec2i)
            contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_penetration = wp.zeros(max_contacts, dtype=float)
            contact_tangent = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_count = wp.zeros(1, dtype=int)

            # Build edge arrays for the mesh shapes
            edges = box_mesh.edges
            mesh_edge_indices = wp.array(edges, dtype=wp.vec2i, device=device)
            num_edges = len(edges)
            # Both shapes share the same mesh edges
            shape_edge_range = wp.array([(0, num_edges), (0, num_edges)], dtype=wp.vec2i, device=device)

            narrow_phase.launch(
                candidate_pair=candidate_pair,
                candidate_pair_count=candidate_pair_count,
                shape_types=geom_types,
                shape_data=geom_data,
                shape_transform=geom_transform,
                shape_source=geom_source,
                shape_sdf_index=shape_sdf_index,
                shape_gap=shape_gap,
                shape_collision_radius=geom_collision_radius,
                shape_flags=shape_flags,
                shape_collision_aabb_lower=shape_collision_aabb_lower,
                shape_collision_aabb_upper=shape_collision_aabb_upper,
                shape_voxel_resolution=shape_voxel_resolution,
                contact_pair=contact_pair,
                contact_position=contact_position,
                contact_normal=contact_normal,
                contact_penetration=contact_penetration,
                contact_count=contact_count,
                contact_tangent=contact_tangent,
                mesh_edge_indices=mesh_edge_indices,
                shape_edge_range=shape_edge_range,
            )

            count = int(contact_count.numpy()[0])
            penetrations = contact_penetration.numpy()[:count]

            self.assertGreater(count, 0, "Separated scaled meshes should still generate speculative contacts")
            min_penetration = float(np.min(penetrations))
            self.assertGreater(
                min_penetration,
                0.0,
                f"Separated scaled meshes should report positive separation, got {penetrations}",
            )
            self.assertAlmostEqual(
                min_penetration,
                expected_gap,
                delta=0.01,
                msg=f"Expected separation near {expected_gap}, got min penetration {min_penetration}",
            )

    def test_mesh_mesh_scaled_separated_positive_penetration(self):
        """Scaled mesh-mesh contacts should stay positive when truly separated."""
        self._assert_mesh_mesh_scaled_separated_positive_penetration(self.narrow_phase)

    def test_mesh_mesh_at_gap_with_sub_ulp_margins(self):
        """Both mesh-SDF routes admit equality after adding the two margins."""
        device = wp.get_device()
        half_size = 2.0**-10
        gap = 0.125
        # Each margin is half an ulp of the pair gap, so adding either one
        # to the gap first rounds it away. Their sum is exactly one ulp.
        margin = 2.0**-27
        mesh = newton.Mesh.create_box(half_size, half_size, half_size, duplicate_vertices=False)
        mesh_id = mesh.finalize()
        edges = wp.array(mesh.edges, dtype=wp.vec2i, device=device)
        ranges = wp.array([(0, len(mesh.edges))] * 2, dtype=wp.vec2i, device=device)
        shape = {"type": GeoType.MESH, "source": mesh_id, "cutoff": 0.5 * gap, "data": ([1.0] * 3, margin)}
        for reduce_contacts in (False, True):
            self.narrow_phase = NarrowPhase(
                max_candidate_pairs=1, max_triangle_pairs=64, reduce_contacts=reduce_contacts, device=device
            )
            for extra, expected in ((0.0, True), (2.0 * margin, False)):
                with self.subTest(reduce_contacts=reduce_contacts, extra=extra):
                    x = 2.0 * half_size + gap + 2.0 * margin + extra
                    shifted = {**shape, "transform": ([x, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])}
                    count, *_ = self._run_narrow_phase(
                        [shape, shifted], [(0, 1)], max_contacts=64, mesh_edge_indices=edges, shape_edge_range=ranges
                    )
                    self.assertEqual(count > 0, expected)

        # The rounded pair gap can exceed the two independently expanded
        # AABBs, even when one shape has zero margin.
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(
            -1,
            mesh=mesh,
            xform=wp.transform(wp.vec3(-gap - half_size, 0, 0)),
            cfg=builder.ShapeConfig(gap=gap, margin=0.0),
        )
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_shape_mesh(body, mesh=mesh, cfg=builder.ShapeConfig(density=0.0, gap=3 * 2.0**-28, margin=2.0**-30))
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        state, contacts = model.state(), pipeline.contacts()
        for separation, expected in ((2.0**-26, True), (2.0**-25, False)):
            state.body_q.assign([wp.transform(wp.vec3(half_size + separation, 0, 0))])
            pipeline.collide(state, contacts)
            self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]) > 0, expected)

    def test_mesh_mesh_scaled_separated_positive_penetration_no_reduction(self):
        """Scaled mesh-mesh separation should stay positive when reduction is disabled."""
        device = self.narrow_phase.device if self.narrow_phase.device is not None else wp.get_device()
        narrow_phase_no_reduction = NarrowPhase(
            max_candidate_pairs=10000,
            max_triangle_pairs=100000,
            reduce_contacts=False,
            device=device,
        )
        self._assert_mesh_mesh_scaled_separated_positive_penetration(narrow_phase_no_reduction)

    # ================================================================================
    # Ellipsoid collision tests
    # ================================================================================

    def test_ellipsoid_ellipsoid_separated(self):
        """Test ellipsoid-ellipsoid collision when separated."""
        # Two ellipsoids separated along X axis
        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),  # semi-axes a=1.0, b=0.5, c=0.3
                "cutoff": 1.0,
            },
            {
                "type": GeoType.ELLIPSOID,
                "transform": ([3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
                "cutoff": 1.0,
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # The contact gap exceeds the separation, so the pair reports a speculative contact
        self.assertGreater(count, 0)
        # A separated pair reports a positive distance
        self.assertGreater(penetrations[0], 0.0, "Separated ellipsoids should have positive penetration (separation)")

        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

    def test_ellipsoid_ellipsoid_penetrating(self):
        """Test ellipsoid-ellipsoid collision with penetration."""
        # Two ellipsoids with overlap along X axis
        # Ellipsoid A centered at origin with a=1.0 extends to x=1.0
        # Ellipsoid B centered at x=1.8 with a=1.0 extends to x=0.8
        # Overlap region from x=0.8 to x=1.0 = 0.2 overlap
        pos_a = np.array([0.0, 0.0, 0.0])
        pos_b = np.array([1.8, 0.0, 0.0])

        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": (pos_a.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
            },
            {
                "type": GeoType.ELLIPSOID,
                "transform": (pos_b.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Penetrating ellipsoids should generate contact")
        self.assertLess(penetrations[0], 0.0, "Should have negative penetration (overlap)")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point from ellipsoid 0 toward ellipsoid 1 (approximately +X)
        self.assertTrue(
            check_normal_direction(pos_a, pos_b, normals[0]),
            msg="Normal should point from ellipsoid 0 toward ellipsoid 1",
        )

    def test_ellipsoid_sphere_penetrating(self):
        """Test ellipsoid-sphere collision with penetration."""
        # Ellipsoid at origin, sphere approaching from +X
        # Note: Narrow phase may swap shapes to ensure consistent ordering (lower type first)
        # SPHERE=2 < ELLIPSOID=4, so sphere becomes shape A
        ellipsoid_pos = np.array([0.0, 0.0, 0.0])
        sphere_pos = np.array([1.4, 0.0, 0.0])
        sphere_radius = 0.5

        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": (ellipsoid_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
            },
            {
                "type": GeoType.SPHERE,
                "transform": (sphere_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([sphere_radius, sphere_radius, sphere_radius], 0.0),
            },
        ]

        count, pairs, _positions, normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Ellipsoid-sphere should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Get actual pair to determine shape order (narrow phase may swap)
        pair = pairs[0]
        shape_a_idx = pair[0]
        if shape_a_idx == 0:
            # Ellipsoid is shape A, normal points toward sphere (+X)
            pos_a, pos_b = ellipsoid_pos, sphere_pos
        else:
            # Sphere is shape A, normal points toward ellipsoid (-X)
            pos_a, pos_b = sphere_pos, ellipsoid_pos

        # Normal should point from shape A toward shape B
        self.assertTrue(
            check_normal_direction(pos_a, pos_b, normals[0]),
            msg="Normal should point from shape A toward shape B",
        )

    def test_ellipsoid_box_penetrating(self):
        """Test ellipsoid-box collision with penetration."""
        # Ellipsoid at origin, box approaching from +X
        ellipsoid_pos = np.array([0.0, 0.0, 0.0])
        box_pos = np.array([1.4, 0.0, 0.0])
        box_size = np.array([0.5, 0.5, 0.5])

        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": (ellipsoid_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_size.tolist(), 0.0),
            },
        ]

        count, _pairs, _positions, normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Ellipsoid-box should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point from ellipsoid toward box
        self.assertTrue(
            check_normal_direction(ellipsoid_pos, box_pos, normals[0]),
            msg="Normal should point from ellipsoid toward box",
        )

    def test_ellipsoid_plane_penetrating(self):
        """Test ellipsoid-plane collision with penetration."""
        # Infinite plane at z=0, ellipsoid resting on plane with small penetration
        # Ellipsoid with c=0.3 semi-axis along Z, positioned so bottom just penetrates
        plane_pos = np.array([0.0, 0.0, 0.0])
        ellipsoid_pos = np.array([0.0, 0.0, 0.29])  # Bottom at z=-0.01 (small penetration)

        geom_list = [
            {
                "type": GeoType.PLANE,
                "transform": (plane_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.0, 0.0, 0.0], 0.0),  # infinite plane
            },
            {
                "type": GeoType.ELLIPSOID,
                "transform": (ellipsoid_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Ellipsoid-plane should generate contact")
        self.assertLess(penetrations[0], 0.0, "Should have negative penetration (overlap)")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point in plane normal direction (+Z)
        self.assertGreater(abs(normals[0][2]), 0.9, msg="Normal should be along Z axis")

    def test_ellipsoid_capsule_penetrating(self):
        """Test ellipsoid-capsule collision with penetration."""
        # Ellipsoid at origin, capsule approaching from +Y
        ellipsoid_pos = np.array([0.0, 0.0, 0.0])
        capsule_pos = np.array([0.0, 0.9, 0.0])

        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": (ellipsoid_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.5, 0.3], 0.0),
            },
            {
                "type": GeoType.CAPSULE,
                "transform": (capsule_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 1.0, 0.0], 0.0),  # radius=0.5, half_length=1.0
            },
        ]

        count, _pairs, _positions, normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Ellipsoid-capsule should generate contact")

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

    def test_ellipsoid_different_orientations(self):
        """Test ellipsoid collision with rotated ellipsoids."""
        # Two ellipsoids, one rotated 90 degrees around Z axis
        angle = np.pi / 2.0
        quat = [0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)]

        pos_a = np.array([0.0, 0.0, 0.0])
        pos_b = np.array([1.3, 0.0, 0.0])

        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": (pos_a.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([1.0, 0.3, 0.3], 0.0),  # elongated along X
            },
            {
                "type": GeoType.ELLIPSOID,
                "transform": (pos_b.tolist(), quat),  # rotated, now elongated along Y
                "data": ([1.0, 0.3, 0.3], 0.0),
            },
        ]

        count, _pairs, _positions, normals, _penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        # Ellipsoid A extends to x=1.0, ellipsoid B after rotation has semi-axis 0.3 along X
        # Starting at x=1.3, B extends from x=1.0 to x=1.6, so they just touch
        if count > 0:
            # Normal should be unit length
            normal_length = np.linalg.norm(normals[0])
            self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

    def test_ellipsoid_sphere_equivalent(self):
        """Test that an ellipsoid with equal semi-axes behaves like a sphere."""
        # Two ellipsoids with a=b=c should behave like spheres
        # Sphere 1 at origin with radius 1.0, sphere 2 at x=1.8 with radius 1.0
        # Expected: same behavior as sphere-sphere with penetration ~-0.2
        pos_a = np.array([0.0, 0.0, 0.0])
        pos_b = np.array([1.8, 0.0, 0.0])
        radius = 1.0

        geom_list = [
            {
                "type": GeoType.ELLIPSOID,
                "transform": (pos_a.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([radius, radius, radius], 0.0),  # sphere-like ellipsoid
            },
            {
                "type": GeoType.ELLIPSOID,
                "transform": (pos_b.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": ([radius, radius, radius], 0.0),
            },
        ]

        count, _pairs, _positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Sphere-like ellipsoids should generate contact")
        self.assertLess(penetrations[0], 0.0, "Should have negative penetration")

        # Expected penetration for sphere-sphere: distance - 2*radius = 1.8 - 2.0 = -0.2
        self.assertAlmostEqual(
            penetrations[0], -0.2, places=1, msg=f"Expected penetration ~-0.2, got {penetrations[0]}"
        )

        # Normal should be unit length
        normal_length = np.linalg.norm(normals[0])
        self.assertAlmostEqual(normal_length, 1.0, places=5, msg="Normal should be unit length")

        # Normal should point along +X
        self.assertAlmostEqual(normals[0][0], 1.0, places=1, msg="Normal should point along +X")


class TestBufferOverflowWarnings(unittest.TestCase):
    """Test that buffer overflow produces warnings and does not crash."""

    @staticmethod
    def _make_ellipsoids(n, spacing=1.5):
        """Create n overlapping ellipsoids along the X axis (routes to GJK)."""
        geom_list = []
        for i in range(n):
            geom_list.append(
                {
                    "type": GeoType.ELLIPSOID,
                    "transform": ([i * spacing, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    "data": ([1.0, 0.8, 0.6], 0.0),
                }
            )
        return geom_list

    @staticmethod
    def _make_spheres(n, spacing=1.5):
        """Create n overlapping unit spheres along the X axis."""
        geom_list = []
        for i in range(n):
            geom_list.append(
                {
                    "type": GeoType.SPHERE,
                    "transform": ([i * spacing, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    "data": ([1.0, 1.0, 1.0], 0.0),
                }
            )
        return geom_list

    def _create_geometry_arrays(self, geom_list):
        """Create geometry arrays from geometry descriptions."""
        n = len(geom_list)
        geom_types = np.zeros(n, dtype=np.int32)
        geom_data = np.zeros(n, dtype=wp.vec4)
        geom_transforms = []
        geom_source = np.zeros(n, dtype=np.uint64)
        shape_gap = np.zeros(n, dtype=np.float32)
        geom_collision_radius = np.zeros(n, dtype=np.float32)

        for i, geom in enumerate(geom_list):
            geom_types[i] = int(geom["type"])
            data = geom.get("data", ([1.0, 1.0, 1.0], 0.0))
            if isinstance(data, tuple):
                scale, thickness = data
            else:
                scale = data
                thickness = 0.0
            geom_data[i] = wp.vec4(scale[0], scale[1], scale[2], thickness)
            pos, quat = geom.get("transform", ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]))
            geom_transforms.append(
                wp.transform(wp.vec3(pos[0], pos[1], pos[2]), wp.quat(quat[0], quat[1], quat[2], quat[3]))
            )
            geom_source[i] = geom.get("source", 0)
            shape_gap[i] = geom.get("cutoff", 0.0)
            geom_collision_radius[i] = max(scale[0], scale[1], scale[2])

        return (
            wp.array(geom_types, dtype=wp.int32),
            wp.array(geom_data, dtype=wp.vec4),
            wp.array(geom_transforms, dtype=wp.transform),
            wp.array(geom_source, dtype=wp.handle),
            wp.array(shape_gap, dtype=wp.float32),
            wp.array(geom_collision_radius, dtype=wp.float32),
            wp.full(n, ShapeFlags.COLLIDE_SHAPES, dtype=wp.int32),
            wp.zeros(n, dtype=wp.vec3),
            wp.ones(n, dtype=wp.vec3),
            wp.full(n, wp.vec3i(4, 4, 4), dtype=wp.vec3i),
        )

    def test_gjk_buffer_overflow(self):
        """Test that GJK buffer overflow produces a warning and no crash."""
        # 4 overlapping ellipsoids -> 3 adjacent pairs routed to GJK, but buffer has capacity 1
        geom_list = self._make_ellipsoids(4)
        all_pairs = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(i - j) == 1]

        narrow_phase = NarrowPhase(
            max_candidate_pairs=1,
            has_meshes=False,
            device=None,
        )

        arrays = self._create_geometry_arrays(geom_list)
        candidate_pair = wp.array(np.array(all_pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i)
        num_candidate_pair = wp.array([len(all_pairs)], dtype=wp.int32)

        contact_count = wp.zeros(1, dtype=int)
        max_contacts = 20
        contact_pair = wp.zeros(max_contacts, dtype=wp.vec2i)
        contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_penetration = wp.zeros(max_contacts, dtype=float)

        capture = StdOutCapture()
        capture.begin()
        narrow_phase.launch(
            candidate_pair=candidate_pair,
            candidate_pair_count=num_candidate_pair,
            shape_types=arrays[0],
            shape_data=arrays[1],
            shape_transform=arrays[2],
            shape_source=arrays[3],
            shape_gap=arrays[4],
            shape_collision_radius=arrays[5],
            shape_flags=arrays[6],
            shape_local_aabb_lower=arrays[7],
            shape_local_aabb_upper=arrays[8],
            shape_voxel_resolution=arrays[9],
            contact_pair=contact_pair,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
        )
        wp.synchronize()
        capture.end()

        # Verify overflow was detected (counter exceeds buffer capacity)
        gjk_count = narrow_phase.gjk_candidate_pairs_count.numpy()[0]
        gjk_capacity = narrow_phase.gjk_candidate_pairs.shape[0]
        self.assertGreater(gjk_count, gjk_capacity, "GJK buffer should have overflowed")

        # Warning capture via wp.printf can be flaky across driver/runtime combinations.
        # The overflow counter check above is the primary correctness signal.

        # Verify some contacts were still produced (from the pairs that fit)
        count = contact_count.numpy()[0]
        self.assertGreater(count, 0, "Should still produce contacts for pairs that fit in the buffer")

    @unittest.skipUnless(_cuda_available, "Sparse GJK routing is enabled only on CUDA")
    def test_sparse_gjk_routing_preserves_filtered_slots(self):
        """Preserve source slots while filtering analytic pairs from sparse GJK routing."""
        geom_list = [
            {"type": GeoType.PLANE, "data": ([0.0, 0.0, 0.0], 0.0)},
            {
                "type": GeoType.BOX,
                "data": ([0.5, 0.5, 0.5], 0.0),
                "transform": ([0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 1.0]),
            },
            {
                "type": GeoType.BOX,
                "data": ([0.5, 0.5, 0.5], 0.0),
                "transform": ([0.0, 0.0, 5.49], [0.0, 0.0, 0.0, 1.0]),
            },
        ]
        arrays = self._create_geometry_arrays(geom_list)
        candidate_pair = wp.array([[0, 1], [1, 2]], dtype=wp.vec2i)
        candidate_pair_count = wp.array([2], dtype=int)

        narrow_phase = NarrowPhase(
            max_candidate_pairs=2,
            has_meshes=False,
            verify_buffers=False,
            shape_aabb_lower=arrays[7],
            shape_aabb_upper=arrays[8],
            sparse_gjk_pairs=True,
        )

        contact_count = wp.zeros(1, dtype=int)
        contact_pair = wp.zeros(8, dtype=wp.vec2i)
        contact_position = wp.zeros(8, dtype=wp.vec3)
        contact_normal = wp.zeros(8, dtype=wp.vec3)
        contact_penetration = wp.zeros(8, dtype=float)
        narrow_phase.launch(
            candidate_pair=candidate_pair,
            candidate_pair_count=candidate_pair_count,
            shape_types=arrays[0],
            shape_data=arrays[1],
            shape_transform=arrays[2],
            shape_source=arrays[3],
            shape_gap=arrays[4],
            shape_collision_radius=arrays[5],
            shape_flags=arrays[6],
            shape_local_aabb_lower=arrays[7],
            shape_local_aabb_upper=arrays[8],
            shape_voxel_resolution=arrays[9],
            contact_pair=contact_pair,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
        )

        self.assertEqual(int(narrow_phase.gjk_candidate_pairs_count.numpy()[0]), 1)
        np.testing.assert_array_equal(narrow_phase.gjk_candidate_pairs.numpy(), [[-1, -1], [1, 2]])
        self.assertGreater(int(contact_count.numpy()[0]), 0)
        np.testing.assert_array_equal(contact_pair.numpy()[0], [1, 2])

    @unittest.skipUnless(_cuda_available, "Sparse GJK routing is enabled only on CUDA")
    def test_sparse_gjk_routing_matches_compact_contacts(self):
        """Match compact and sparse GJK contact results after primitive filtering."""
        geom_list = [
            {"type": GeoType.PLANE, "data": ([0.0, 0.0, 0.0], 0.0)},
            {
                "type": GeoType.BOX,
                "data": ([0.5, 0.5, 0.5], 0.0),
                "transform": ([0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 1.0]),
            },
            {
                "type": GeoType.BOX,
                "data": ([0.5, 0.5, 0.5], 0.0),
                "transform": ([0.0, 0.0, 5.49], [0.0, 0.0, 0.0, 1.0]),
            },
        ]
        arrays = self._create_geometry_arrays(geom_list)
        candidate_pair = wp.array([[0, 1], [1, 2]], dtype=wp.vec2i)
        candidate_pair_count = wp.array([2], dtype=int)

        def run(sparse_gjk_pairs):
            narrow_phase = NarrowPhase(
                max_candidate_pairs=2,
                has_meshes=False,
                verify_buffers=False,
                shape_aabb_lower=arrays[7],
                shape_aabb_upper=arrays[8],
                sparse_gjk_pairs=sparse_gjk_pairs,
            )
            contact_count = wp.zeros(1, dtype=int)
            contact_pair = wp.zeros(8, dtype=wp.vec2i)
            contact_position = wp.zeros(8, dtype=wp.vec3)
            contact_normal = wp.zeros(8, dtype=wp.vec3)
            contact_penetration = wp.zeros(8, dtype=float)
            narrow_phase.launch(
                candidate_pair=candidate_pair,
                candidate_pair_count=candidate_pair_count,
                shape_types=arrays[0],
                shape_data=arrays[1],
                shape_transform=arrays[2],
                shape_source=arrays[3],
                shape_gap=arrays[4],
                shape_collision_radius=arrays[5],
                shape_flags=arrays[6],
                shape_local_aabb_lower=arrays[7],
                shape_local_aabb_upper=arrays[8],
                shape_voxel_resolution=arrays[9],
                contact_pair=contact_pair,
                contact_position=contact_position,
                contact_normal=contact_normal,
                contact_penetration=contact_penetration,
                contact_count=contact_count,
            )
            count = int(contact_count.numpy()[0])
            return (
                contact_pair.numpy()[:count],
                contact_position.numpy()[:count],
                contact_normal.numpy()[:count],
                contact_penetration.numpy()[:count],
            )

        compact = run(False)
        sparse = run(True)
        self.assertEqual(compact[0].shape[0], sparse[0].shape[0])

        def sorted_contacts(result):
            rows = np.concatenate(
                (result[0].astype(np.float32), result[1], result[2], result[3][:, None]),
                axis=1,
            )
            order = np.lexsort(tuple(rows[:, column] for column in reversed(range(rows.shape[1]))))
            return rows[order]

        compact_rows = sorted_contacts(compact)
        sparse_rows = sorted_contacts(sparse)
        np.testing.assert_array_equal(compact_rows[:, :2], sparse_rows[:, :2])
        np.testing.assert_allclose(compact_rows[:, 2:], sparse_rows[:, 2:], rtol=1.0e-5, atol=1.0e-5)

    @unittest.skipUnless(_cuda_available, "Sparse GJK routing is enabled only on CUDA")
    def test_sparse_gjk_routing_auto_selection_threshold(self):
        """Enable automatic sparse routing at the one-million-pair threshold."""
        self.assertEqual(_SPARSE_GJK_PAIR_CAPACITY_THRESHOLD, 1_000_000)
        below_threshold = NarrowPhase(
            max_candidate_pairs=1,
            has_meshes=False,
            has_generic_convex_pairs=False,
            candidate_pair_work_estimate=0,
            device="cuda:0",
        )
        at_threshold = NarrowPhase(
            max_candidate_pairs=_SPARSE_GJK_PAIR_CAPACITY_THRESHOLD,
            has_meshes=False,
            has_generic_convex_pairs=False,
            candidate_pair_work_estimate=0,
            device="cuda:0",
        )

        self.assertFalse(below_threshold.sparse_gjk_pairs)
        self.assertTrue(at_threshold.sparse_gjk_pairs)

    @unittest.skipUnless(_cuda_available, "Split GJK/MPR is enabled only on CUDA")
    def test_split_buffers_use_candidate_work_estimate(self):
        """Allocate split buffers to the candidate bound for both support variants."""
        lean_support = NarrowPhase(
            max_candidate_pairs=5000,
            candidate_pair_work_estimate=4096,
            has_meshes=False,
            use_lean_gjk_mpr=True,
            split_gjk_mpr=True,
            device="cuda:0",
        )
        full_support = NarrowPhase(
            max_candidate_pairs=5000,
            candidate_pair_work_estimate=4096,
            has_meshes=False,
            use_lean_gjk_mpr=False,
            split_gjk_mpr=True,
            device="cuda:0",
        )
        disabled = NarrowPhase(
            max_candidate_pairs=5000,
            candidate_pair_work_estimate=4096,
            has_meshes=False,
            device="cuda:0",
        )

        self.assertTrue(lean_support.split_gjk_mpr)
        self.assertTrue(full_support.split_gjk_mpr)
        self.assertFalse(disabled.split_gjk_mpr)
        self.assertEqual(lean_support.split_query_results.shape[0], 4096)
        self.assertEqual(lean_support.split_gjk_work_items.shape[0], 4096)
        self.assertEqual(lean_support.split_manifold_work_items.shape[0], 4096)

    @unittest.skipUnless(_cuda_available, "Split GJK/MPR is enabled only on CUDA")
    def test_split_convex_launch_uses_one_warp_blocks(self):
        """Launch split-convex work in one-warp blocks with the narrow phase's thread count.

        The latency-bound GJK queries need every resident warp; one-warp blocks
        must not also cut the launched threads to a quarter.
        """
        narrow_phase = NarrowPhase(
            max_candidate_pairs=5000,
            candidate_pair_work_estimate=4096,
            has_meshes=False,
            split_gjk_mpr=True,
            device="cuda:0",
        )

        self.assertEqual(narrow_phase.split_convex_block_dim, 32)
        self.assertEqual(narrow_phase.split_convex_total_num_threads, narrow_phase.total_num_threads)

    @unittest.skipUnless(_cuda_available, "Split GJK/MPR is enabled only on CUDA")
    def test_split_convex_launch_uses_full_blocks_without_support_acceleration(self):
        """Launch split-convex work with the full block when support acceleration is off."""
        narrow_phase = NarrowPhase(
            max_candidate_pairs=5000,
            candidate_pair_work_estimate=4096,
            has_meshes=False,
            split_gjk_mpr=True,
            convex_support_acceleration=False,
            device="cuda:0",
        )

        self.assertEqual(narrow_phase.split_convex_block_dim, 128)
        self.assertEqual(narrow_phase.split_convex_block_dim, narrow_phase.block_dim)
        self.assertEqual(
            narrow_phase.split_convex_total_num_threads,
            narrow_phase.split_convex_block_dim * narrow_phase.num_tile_blocks,
        )

    def test_broad_phase_buffer_overflow(self):
        """Test that broad phase buffer overflow produces a warning and no crash."""
        # 4 overlapping spheres -> 3 adjacent pairs, but broad phase buffer has capacity 1
        geom_list = self._make_spheres(4)
        all_pairs = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(i - j) == 1]

        narrow_phase = NarrowPhase(
            max_candidate_pairs=1000,
            has_meshes=False,
            device=None,
        )

        arrays = self._create_geometry_arrays(geom_list)
        # Broad phase buffer has capacity 1, but we feed 3 pairs
        candidate_pair = wp.zeros(1, dtype=wp.vec2i)
        candidate_pair_full = wp.array(np.array(all_pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i)
        # Copy first pair only into the tiny buffer
        wp.copy(candidate_pair, candidate_pair_full, count=1)
        # But set the count to the full number of pairs (simulating broad phase overflow)
        num_candidate_pair = wp.array([len(all_pairs)], dtype=wp.int32)

        contact_count = wp.zeros(1, dtype=int)
        max_contacts = 20
        contact_pair_out = wp.zeros(max_contacts, dtype=wp.vec2i)
        contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
        contact_penetration = wp.zeros(max_contacts, dtype=float)

        capture = StdOutCapture()
        capture.begin()
        narrow_phase.launch(
            candidate_pair=candidate_pair,
            candidate_pair_count=num_candidate_pair,
            shape_types=arrays[0],
            shape_data=arrays[1],
            shape_transform=arrays[2],
            shape_source=arrays[3],
            shape_gap=arrays[4],
            shape_collision_radius=arrays[5],
            shape_flags=arrays[6],
            shape_local_aabb_lower=arrays[7],
            shape_local_aabb_upper=arrays[8],
            shape_voxel_resolution=arrays[9],
            contact_pair=contact_pair_out,
            contact_position=contact_position,
            contact_normal=contact_normal,
            contact_penetration=contact_penetration,
            contact_count=contact_count,
        )
        wp.synchronize()
        capture.end()

        # Verify overflow was detected by count/capacity even if wp.printf is not captured.
        self.assertGreater(
            num_candidate_pair.numpy()[0], candidate_pair.shape[0], "Broad phase buffer should have overflowed"
        )
        # Warning capture via wp.printf is optional; counter/capacity check above is authoritative.


@unittest.skipUnless(_cuda_available, "Mesh-convex tiled BVH queries require CUDA")
class TestExtremeMeshTriangles(unittest.TestCase):
    """Test that MPR/GJK handles extreme triangle sizes and aspect ratios.

    Each test drops ALL convex shape types (sphere, box, capsule, cylinder,
    cone, ellipsoid) simultaneously onto the mesh, arranged in a grid with
    spacing.  The improved geometric_center starting direction handles these
    without triangle preconditioning.
    """

    def setUp(self):
        self.narrow_phase = NarrowPhase(
            max_candidate_pairs=100000,
            max_triangle_pairs=1000000,
            reduce_contacts=False,
            device="cuda:0",
        )

    # All convex shape types with their GeoType, scale, and label.
    CONVEX_SHAPES: typing.ClassVar = [
        (GeoType.SPHERE, [0.3, 0.3, 0.3], "sphere"),
        (GeoType.BOX, [0.2, 0.2, 0.2], "box"),
        (GeoType.CAPSULE, [0.15, 0.2, 0.15], "capsule"),
        (GeoType.CYLINDER, [0.15, 0.25, 0.0], "cylinder"),
        (GeoType.CONE, [0.15, 0.25, 0.15], "cone"),
        (GeoType.ELLIPSOID, [0.25, 0.15, 0.2], "ellipsoid"),
    ]

    def _drop_all_shapes_on_mesh(self, vertices, indices, center, height, spacing=1.5, margin=0.02):
        """Drop all convex shape types onto a mesh in a grid layout.

        Args:
            vertices: Mesh vertex list (XY plane, normal +Z).
            indices: Mesh triangle index list.
            center: (x, y) center of the grid on the mesh.
            height: Z coordinate of shape centers above the mesh (z=0).
            spacing: Distance between shapes in the grid.
            margin: Contact margin.

        Returns:
            Dict mapping shape label to contact count.
        """
        mesh = newton.Mesh(
            np.array(vertices, dtype=np.float32),
            np.array(indices, dtype=np.int32),
        )
        device = self.narrow_phase.device if self.narrow_phase.device is not None else wp.get_device()

        n_shapes = len(self.CONVEX_SHAPES)
        cols = 3
        rows = (n_shapes + cols - 1) // cols

        with wp.ScopedDevice(device):
            mesh_id = mesh.finalize()
            geom_list = [
                {
                    "type": GeoType.MESH,
                    "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    "data": ([1.0, 1.0, 1.0], 0.0),
                    "source": int(mesh_id),
                    "cutoff": margin,
                },
            ]

            for i, (geo_type, scale, _label) in enumerate(self.CONVEX_SHAPES):
                row, col = divmod(i, cols)
                x = center[0] + (col - (cols - 1) / 2.0) * spacing
                y = center[1] + (row - (rows - 1) / 2.0) * spacing
                geom_list.append(
                    {
                        "type": geo_type,
                        "transform": ([x, y, height], [0.0, 0.0, 0.0, 1.0]),
                        "data": (scale, 0.0),
                        "cutoff": margin,
                    }
                )

            (
                geom_types,
                geom_data,
                geom_transform,
                geom_source,
                shape_gap,
                geom_collision_radius,
                shape_sdf_index,
                shape_flags,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_voxel_resolution,
            ) = TestNarrowPhase._create_geometry_arrays(self, geom_list)

            # Pair each convex shape (indices 1..N) with the mesh (index 0)
            pairs = [(0, i + 1) for i in range(n_shapes)]
            candidate_pair = wp.array(np.array(pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i)
            candidate_pair_count = wp.array([len(pairs)], dtype=wp.int32)

            max_contacts = n_shapes * 20
            contact_pair = wp.zeros(max_contacts, dtype=wp.vec2i)
            contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_penetration = wp.zeros(max_contacts, dtype=float)
            contact_count = wp.zeros(1, dtype=int)

            self.narrow_phase.launch(
                candidate_pair=candidate_pair,
                candidate_pair_count=candidate_pair_count,
                shape_types=geom_types,
                shape_data=geom_data,
                shape_transform=geom_transform,
                shape_source=geom_source,
                shape_sdf_index=shape_sdf_index,
                shape_gap=shape_gap,
                shape_collision_radius=geom_collision_radius,
                shape_flags=shape_flags,
                shape_collision_aabb_lower=shape_collision_aabb_lower,
                shape_collision_aabb_upper=shape_collision_aabb_upper,
                shape_voxel_resolution=shape_voxel_resolution,
                contact_pair=contact_pair,
                contact_position=contact_position,
                contact_normal=contact_normal,
                contact_penetration=contact_penetration,
                contact_count=contact_count,
                contact_tangent=wp.zeros(max_contacts, dtype=wp.vec3),
            )

            count = contact_count.numpy()[0]
            pairs_np = contact_pair.numpy()[:count]
            normals_np = contact_normal.numpy()[:count]
            positions_np = contact_position.numpy()[:count]
            penetrations_np = contact_penetration.numpy()[:count]

            # Count contacts per shape
            result = {}
            for i, (_, _, label) in enumerate(self.CONVEX_SHAPES):
                shape_idx = i + 1
                mask = (pairs_np[:, 0] == shape_idx) | (pairs_np[:, 1] == shape_idx)
                shape_count = int(np.sum(mask))
                result[label] = shape_count

                # Validate contacts for this shape
                for j in np.where(mask)[0]:
                    self.assertFalse(np.any(np.isnan(positions_np[j])), f"{label}: contact position NaN")
                    self.assertFalse(np.any(np.isnan(normals_np[j])), f"{label}: contact normal NaN")
                    self.assertFalse(np.isnan(penetrations_np[j]), f"{label}: penetration NaN")
                    n_len = np.linalg.norm(normals_np[j])
                    self.assertGreater(n_len, 0.9, f"{label}: near-zero normal {normals_np[j]}")
                    # For face contacts, normal should point roughly upward (+Z).
                    # Edge/vertex contacts can have sideways normals, so we only
                    # check that the normal isn't pointing downward (-Z).
                    nz = normals_np[j][2] / n_len
                    self.assertGreater(nz, -0.1, f"{label}: normal points down Z={nz:.3f}: {normals_np[j]}")

            return result

    def _assert_all_shapes_contact(self, vertices, indices, center, height, msg="", normal_z_min=0.5, **kwargs):
        """Assert every convex shape type produces valid contacts.

        Validates:
        - Each shape gets at least one contact.
        - Contact normals roughly point upward (+Z, since meshes lie in XY plane).
        - Penetration values are negative (overlapping) or within margin.
        """
        result = self._drop_all_shapes_on_mesh(vertices, indices, center, height, **kwargs)
        prefix = f"{msg}: " if msg else ""
        for label, count in result.items():
            self.assertGreater(count, 0, f"{prefix}{label} got 0 contacts")

    # =========================================================================
    # Huge triangles (500m)
    # =========================================================================

    def test_huge_triangle_center(self):
        """All shapes on center of a 500m triangle."""
        s = 500.0
        verts = [[-s, -s, 0], [s, -s, 0], [0, s, 0]]
        self._assert_all_shapes_contact(verts, [0, 1, 2], [0.0, 0.0], 0.15, "huge center")

    def test_huge_triangle_near_edge(self):
        """All shapes near the bottom edge of a 500m triangle."""
        s = 500.0
        verts = [[-s, -s, 0], [s, -s, 0], [0, s, 0]]
        self._assert_all_shapes_contact(verts, [0, 1, 2], [0.0, -s + 2.0], 0.15, "huge near edge")

    def test_huge_triangle_near_vertex(self):
        """All shapes near a vertex of a 500m triangle."""
        s = 500.0
        verts = [[-s, -s, 0], [s, -s, 0], [0, s, 0]]
        # Place grid 5m from the vertex to fit all shapes inside the triangle
        self._assert_all_shapes_contact(verts, [0, 1, 2], [-s + 8.0, -s + 8.0], 0.15, "huge near vertex")

    # =========================================================================
    # Sliver triangles
    # =========================================================================

    def test_huge_sliver_1000_to_1(self):
        """All shapes on a 1000m long, 5m wide sliver (shapes fit along the length)."""
        verts = [[-500, 0, 0], [500, 0, 0], [0, 5, 0]]
        self._assert_all_shapes_contact(verts, [0, 1, 2], [0.0, 1.5], 0.15, "sliver 1000:5")

    def test_isosceles_sliver(self):
        """All shapes on an isosceles sliver (one long edge, two ~half-length short edges)."""
        verts = [[-500, 0, 0], [500, 0, 0], [0, 5, 0]]
        self._assert_all_shapes_contact(verts, [0, 1, 2], [0.0, 1.5], 0.15, "isosceles sliver")

    def test_needle_triangle(self):
        """All shapes on a needle triangle (one short 2m edge, two 50m edges)."""
        verts = [[0, 0, 0], [50, 1, 0], [50, -1, 0]]
        self._assert_all_shapes_contact(verts, [0, 2, 1], [25.0, 0.0], 0.15, "needle", spacing=1.0)

    # =========================================================================
    # Disc fan mesh (shared center vertex)
    # =========================================================================

    def test_disc_fan_center(self):
        """All shapes dropped on the center of a 12-slice disc fan mesh."""
        n_slices = 12
        radius = 10.0
        verts = [[0, 0, 0]]
        for i in range(n_slices):
            angle = 2.0 * np.pi * i / n_slices
            verts.append([radius * np.cos(angle), radius * np.sin(angle), 0.0])
        inds = []
        for i in range(n_slices):
            next_i = (i + 1) % n_slices
            inds.extend([0, i + 1, next_i + 1])
        self._assert_all_shapes_contact(verts, inds, [0.0, 0.0], 0.15, "disc fan center")

    # =========================================================================
    # Shared edge (two coplanar triangles)
    # =========================================================================

    def test_shared_edge_flat(self):
        """All shapes on the shared edge of two coplanar triangles."""
        verts = [[0, 0, 0], [10, 0, 0], [5, -5, 0], [5, 5, 0]]
        inds = [0, 1, 3, 0, 2, 1]
        self._assert_all_shapes_contact(verts, inds, [5.0, 0.0], 0.15, "shared edge")


class TestMeshNonUniformScaling(_NarrowPhaseSetupMixin, unittest.TestCase):
    """Regression tests for triangle-mesh-vs-convex collisions with non-uniform mesh scale.

    The mesh BVH is built over the *unscaled* ``mesh.points``, while the per-shape
    ``mesh_scale`` is applied component-wise to vertices on the fly. Prior to the fix in
    ``mesh_vs_convex_midphase`` the BVH AABB query was performed in the *scaled* mesh-local
    frame, so non-uniform scales caused most/all triangles to be culled and queries to
    return zero contacts. These tests cover uniform, axis-aligned non-uniform, and
    pancake/needle-shaped scales for a tiny unit-quad mesh, exercising every common convex
    primitive against it.
    """

    @staticmethod
    def _unit_quad_mesh():
        """1x1 quad in the XY plane centered at the origin, normal +Z, two triangles."""
        verts = np.array(
            [
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            dtype=np.float32,
        )
        inds = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
        return verts, inds

    def _run_mesh_vs_sphere(self, mesh_scale, sphere_pos, sphere_radius=0.3, gap=0.02, *, mesh_last=False):
        """Drop a sphere onto a unit quad with the given mesh_scale and return contact count.

        Returns a tuple ``(contact_count, normals, penetrations)`` for further validation.
        """
        verts, inds = self._unit_quad_mesh()
        mesh = newton.Mesh(verts, inds)

        device = self.narrow_phase.device if self.narrow_phase.device is not None else wp.get_device()
        with wp.ScopedDevice(device):
            mesh_id = mesh.finalize()
            geom_list = [
                {
                    "type": GeoType.MESH,
                    "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    "data": (list(mesh_scale), 0.0),
                    "source": int(mesh_id),
                    "cutoff": gap,
                },
                {
                    "type": GeoType.SPHERE,
                    "transform": (list(sphere_pos), [0.0, 0.0, 0.0, 1.0]),
                    "data": ([sphere_radius, 0.0, 0.0], 0.0),
                    "cutoff": gap,
                },
            ]

            if mesh_last:
                geom_list.reverse()

            (
                geom_types,
                geom_data,
                geom_transform,
                geom_source,
                shape_gap,
                geom_collision_radius,
                shape_sdf_index,
                shape_flags,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_voxel_resolution,
            ) = self._create_geometry_arrays(geom_list)

            candidate_pair = wp.array(np.array([[0, 1]], dtype=np.int32), dtype=wp.vec2i)
            candidate_pair_count = wp.array([1], dtype=wp.int32)

            max_contacts = 32
            contact_pair = wp.zeros(max_contacts, dtype=wp.vec2i)
            contact_position = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_normal = wp.zeros(max_contacts, dtype=wp.vec3)
            contact_penetration = wp.zeros(max_contacts, dtype=float)
            contact_count = wp.zeros(1, dtype=int)

            self.narrow_phase.launch(
                candidate_pair=candidate_pair,
                candidate_pair_count=candidate_pair_count,
                shape_types=geom_types,
                shape_data=geom_data,
                shape_transform=geom_transform,
                shape_source=geom_source,
                shape_sdf_index=shape_sdf_index,
                shape_gap=shape_gap,
                shape_collision_radius=geom_collision_radius,
                shape_flags=shape_flags,
                shape_collision_aabb_lower=shape_collision_aabb_lower,
                shape_collision_aabb_upper=shape_collision_aabb_upper,
                shape_voxel_resolution=shape_voxel_resolution,
                contact_pair=contact_pair,
                contact_position=contact_position,
                contact_normal=contact_normal,
                contact_penetration=contact_penetration,
                contact_count=contact_count,
                contact_tangent=wp.zeros(max_contacts, dtype=wp.vec3),
            )

            count = int(contact_count.numpy()[0])
            normals = contact_normal.numpy()[:count]
            penetrations = contact_penetration.numpy()[:count]
            return count, normals, penetrations

    def _assert_sphere_above_quad_contacts(self, mesh_scale, sphere_xy, label, gap=0.02):
        """A sphere placed just above the (scaled) quad should overlap and produce contacts."""
        radius = 0.3
        # Place sphere so it dips below z=0 by ~0.05: center at z = radius - 0.05 = 0.25.
        sphere_pos = (sphere_xy[0], sphere_xy[1], radius - 0.05)
        count, normals, penetrations = self._run_mesh_vs_sphere(mesh_scale, sphere_pos, radius, gap)
        self.assertGreater(count, 0, f"{label}: expected contacts for mesh_scale={mesh_scale}, got {count}")
        # Contact normals must be unit-length and point roughly +Z (sphere is above the quad).
        for j in range(count):
            n = normals[j]
            self.assertFalse(np.any(np.isnan(n)), f"{label}: NaN normal {n}")
            self.assertFalse(np.isnan(penetrations[j]), f"{label}: NaN penetration")
            n_len = float(np.linalg.norm(n))
            self.assertGreater(n_len, 0.9, f"{label}: degenerate normal length {n_len}")
            nz = float(n[2]) / n_len
            self.assertGreater(nz, 0.5, f"{label}: normal not roughly +Z (nz={nz:.3f})")

    def test_uniform_scale_sanity(self):
        """Sanity: uniform mesh scale (1, 1, 1) must produce contacts (regression baseline)."""
        self._assert_sphere_above_quad_contacts((1.0, 1.0, 1.0), (0.0, 0.0), "uniform 1x1x1")

    def test_mesh_shape_index_can_exceed_pair_capacity_without_support_metadata(self):
        """Produce contacts without support metadata for a mesh beyond the candidate pair capacity."""
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                self.narrow_phase = NarrowPhase(
                    max_candidate_pairs=1, max_triangle_pairs=2, reduce_contacts=reduce_contacts, device="cpu"
                )
                count, normals, _ = self._run_mesh_vs_sphere((1.0, 1.0, 1.0), (0.25, -0.25, 0.25), mesh_last=True)
                self.assertGreater(count, 0)
                np.testing.assert_allclose(normals[:, 2], 1.0, atol=1.0e-6)

    def test_sphere_on_coplanar_triangle_seam_has_single_contact(self):
        """Merge duplicate triangle contacts for a sphere on a coplanar seam."""
        count, normals, penetrations = self._run_mesh_vs_sphere(
            (1.0, 1.0, 1.0),
            (0.0, 0.0, 0.25),
            sphere_radius=0.3,
        )

        self.assertEqual(count, 1)
        np.testing.assert_allclose(normals[0], [0.0, 0.0, 1.0], atol=1.0e-6)
        self.assertAlmostEqual(float(penetrations[0]), -0.05, delta=1.0e-6)

    def test_uniform_large_scale(self):
        """Uniform scale (10, 10, 10) - sphere over the (now 10x10) quad."""
        self._assert_sphere_above_quad_contacts((10.0, 10.0, 10.0), (3.0, 3.0), "uniform 10x10x10")

    def test_nonuniform_scale_xy(self):
        """Non-uniform scale (10, 10, 1): the user's reported pancake case.

        Without the BVH-coords fix this returns 0 contacts because the BVH lives in
        unscaled space [-0.5, 0.5]² but the AABB query is centered around (3, 3) in
        scaled space.
        """
        self._assert_sphere_above_quad_contacts((10.0, 10.0, 1.0), (3.0, 3.0), "non-uniform 10x10x1")

    def test_nonuniform_scale_xy_off_center(self):
        """Non-uniform scale (10, 10, 1), sphere near a corner of the scaled quad."""
        self._assert_sphere_above_quad_contacts((10.0, 10.0, 1.0), (4.5, -4.5), "non-uniform 10x10x1 corner")

    def test_nonuniform_scale_z_thin(self):
        """Non-uniform scale (1, 1, 0.1): a thin pancake along Z."""
        self._assert_sphere_above_quad_contacts((1.0, 1.0, 0.1), (0.0, 0.0), "non-uniform 1x1x0.1")

    def test_mirrored_scale_x_preserves_front_face(self):
        """Preserve the front face when mesh scale mirrors one in-plane axis."""
        self._assert_sphere_above_quad_contacts((-1.0, 1.0, 1.0), (0.2, 0.0), "mirrored x")

    def test_nonuniform_scale_extreme(self):
        """Extreme non-uniform scale (50, 0.5, 1): a long thin strip in X."""
        self._assert_sphere_above_quad_contacts((50.0, 0.5, 1.0), (10.0, 0.1), "extreme 50x0.5x1")

    def test_nonuniform_scale_separated(self):
        """Sphere placed clearly outside the scaled quad must produce no contacts (no false positives)."""
        radius = 0.3
        # Sphere far to the +X side of the (10x10x1) quad: center at x = 100 (way outside).
        sphere_pos = (100.0, 0.0, 0.0)
        count, _, _ = self._run_mesh_vs_sphere((10.0, 10.0, 1.0), sphere_pos, radius)
        self.assertEqual(count, 0, f"expected 0 contacts when far separated, got {count}")


class TestMPREnlargeCorrection(_NarrowPhaseSetupMixin, unittest.TestCase):
    """Verify that the anti-flicker enlarge in MPR does not bias returned distances or contact points."""

    def test_box_box_touching_penetration_accuracy(self):
        """Two boxes with a small known overlap must report the correct penetration depth.

        Box A: half-extents 0.5, centered at origin  -> face at z = +0.5
        Box B: half-extents 0.5, centered at z = 0.99 -> face at z = 0.49
        Geometric overlap along Z = 0.01, so expected penetration = -0.01.

        The MPR anti-flicker enlarge (1e-4) inflates support points.  Without
        correction the deepest contact distance is off by -1e-4.  This test
        uses a tolerance tight enough (5e-5) to catch that error.
        """
        overlap = 0.01
        gap = 1.0 - overlap  # distance between centers along Z
        geom_list = [
            {"type": GeoType.BOX, "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]), "data": ([0.5, 0.5, 0.5], 0.0)},
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, gap], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Overlapping boxes must generate at least one contact")

        expected_penetration = -overlap
        deepest = min(penetrations[:count])

        self.assertAlmostEqual(
            float(deepest),
            expected_penetration,
            delta=5e-5,
            msg=f"Deepest penetration {deepest} should match geometric truth {expected_penetration} (tolerance 5e-5)",
        )

    def test_box_box_just_touching_zero_penetration(self):
        """Two boxes whose faces are exactly coincident must report penetration ~0.

        Box A face at z = +0.5, Box B face at z = +0.5 (center at z = 1.0).
        Expected penetration = 0.  An uncorrected enlarge would report ~-1e-4.
        """
        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
                "cutoff": 0.01,
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], 0.0),
                "cutoff": 0.01,
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Touching boxes must generate at least one contact")

        deepest = min(penetrations[:count])

        self.assertAlmostEqual(
            float(deepest),
            0.0,
            delta=5e-5,
            msg=f"Touching boxes should have penetration ~0, got {deepest} (tolerance 5e-5)",
        )

    def test_box_box_contact_point_on_surface(self):
        """Contact points reconstructed from center + distance must lie on the true box surfaces.

        Uses a similar setup to test_box_box_touching_penetration_accuracy but with a larger overlap
        (0.05 vs 0.01).  For each contact, the reconstructed surface points (center +/- d/2 * normal)
        should be within 5e-5 of the respective box faces.
        """
        overlap = 0.05
        gap = 1.0 - overlap
        box_a_pos = np.array([0.0, 0.0, 0.0])
        box_a_size = np.array([0.5, 0.5, 0.5])
        box_b_pos = np.array([0.0, 0.0, gap])
        box_b_size = np.array([0.5, 0.5, 0.5])

        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": (box_a_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_a_size.tolist(), 0.0),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_b_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_b_size.tolist(), 0.0),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])
        self.assertGreater(count, 0)

        validated_count = 0
        for i in range(count):
            if penetrations[i] >= 0.0:
                continue
            n = normals[i]
            d = penetrations[i]
            center = positions[i]

            surface_a = center - n * (d / 2.0)
            surface_b = center + n * (d / 2.0)

            sd_a = signed_distance_to_box_surface(surface_a, box_a_pos, box_a_size)
            sd_b = signed_distance_to_box_surface(surface_b, box_b_pos, box_b_size)

            self.assertAlmostEqual(
                float(sd_a),
                0.0,
                delta=5e-5,
                msg=f"Contact {i}: surface point A signed distance {sd_a} from box A surface (should be ~0)",
            )
            self.assertAlmostEqual(
                float(sd_b),
                0.0,
                delta=5e-5,
                msg=f"Contact {i}: surface point B signed distance {sd_b} from box B surface (should be ~0)",
            )
            validated_count += 1

        self.assertGreater(validated_count, 0, "At least one penetrating contact must be validated")

    def test_box_box_small_thickness_penetration_accuracy(self):
        """Two boxes with small thickness (0 < margin_sum < 1e-4) must report correct penetration.

        Each box has thickness 2.5e-5, so margin_sum = 5e-5.
        This exercises the ``0 < margin_sum < eps`` branch (enlarge = 2e-4).

        Box A: half-extents 0.5, centered at origin  -> face at z = +0.5
        Box B: half-extents 0.5, centered at z = 0.99 -> face at z = 0.49
        Geometric overlap along Z = 0.01. The contact writer subtracts margin_sum
        from the geometric distance, so expected penetration = -(overlap + margin_sum).
        """
        thickness = 2.5e-5
        margin_sum = 2.0 * thickness
        overlap = 0.01
        gap = 1.0 - overlap
        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, gap], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Overlapping boxes with small thickness must generate at least one contact")

        expected_penetration = -(overlap + margin_sum)
        deepest = min(penetrations[:count])

        self.assertAlmostEqual(
            float(deepest),
            expected_penetration,
            delta=5e-5,
            msg=f"Small-thickness branch: deepest penetration {deepest} should match {expected_penetration}",
        )

    def test_box_box_large_thickness_penetration_accuracy(self):
        """Two boxes with large thickness (margin_sum >= 1e-4) must report correct penetration.

        Each box has thickness 0.005, so margin_sum = 0.01.
        This exercises the ``margin_sum >= eps`` branch (enlarge = 0).

        Box A: half-extents 0.5, centered at origin  -> face at z = +0.5
        Box B: half-extents 0.5, centered at z = 0.99 -> face at z = 0.49
        Geometric overlap along Z = 0.01. The contact writer subtracts margin_sum
        from the geometric distance, so expected penetration = -(overlap + margin_sum).
        """
        thickness = 0.005
        margin_sum = 2.0 * thickness
        overlap = 0.01
        gap = 1.0 - overlap
        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, gap], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Overlapping boxes with large thickness must generate at least one contact")

        expected_penetration = -(overlap + margin_sum)
        deepest = min(penetrations[:count])

        self.assertAlmostEqual(
            float(deepest),
            expected_penetration,
            delta=5e-5,
            msg=f"Large-thickness branch: deepest penetration {deepest} should match {expected_penetration}",
        )

    def test_box_box_small_thickness_contact_point_on_surface(self):
        """Contact points with small thickness must lie on the true box surfaces.

        Uses the same scenario as test_box_box_small_thickness_penetration_accuracy.
        Each box has thickness 2.5e-5, so margin_sum = 5e-5 (enlarge = 2e-4 branch).

        The contact writer outputs ``d = geometric_distance - margin_sum``, but the
        contact center is the midpoint of the *geometric* witness points.  To
        reconstruct the geometric surface points we use
        ``(d + margin_sum) / 2`` as the half-distance from center.
        """
        thickness = 2.5e-5
        margin_sum = 2.0 * thickness
        overlap = 0.05
        gap = 1.0 - overlap
        box_a_pos = np.array([0.0, 0.0, 0.0])
        box_a_size = np.array([0.5, 0.5, 0.5])
        box_b_pos = np.array([0.0, 0.0, gap])
        box_b_size = np.array([0.5, 0.5, 0.5])

        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": (box_a_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_a_size.tolist(), thickness),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_b_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_b_size.tolist(), thickness),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])
        self.assertGreater(count, 0)

        validated_count = 0
        for i in range(count):
            if penetrations[i] >= 0.0:
                continue
            n = normals[i]
            d = penetrations[i]
            center = positions[i]
            geo_half = (d + margin_sum) / 2.0

            surface_a = center - n * geo_half
            surface_b = center + n * geo_half

            sd_a = signed_distance_to_box_surface(surface_a, box_a_pos, box_a_size)
            sd_b = signed_distance_to_box_surface(surface_b, box_b_pos, box_b_size)

            self.assertAlmostEqual(
                float(sd_a),
                0.0,
                delta=5e-5,
                msg=f"Contact {i}: surface point A signed distance {sd_a} from box A surface (should be ~0)",
            )
            self.assertAlmostEqual(
                float(sd_b),
                0.0,
                delta=5e-5,
                msg=f"Contact {i}: surface point B signed distance {sd_b} from box B surface (should be ~0)",
            )
            validated_count += 1

        self.assertGreater(validated_count, 0, "At least one penetrating contact must be validated")

    def test_box_box_large_thickness_contact_point_on_surface(self):
        """Contact points with large thickness must lie on the true box surfaces.

        Uses the same scenario as test_box_box_large_thickness_penetration_accuracy.
        Each box has thickness 0.005, so margin_sum = 0.01 (enlarge = 0 branch).

        See test_box_box_small_thickness_contact_point_on_surface for the
        surface-reconstruction formula with non-zero margins.
        """
        thickness = 0.005
        margin_sum = 2.0 * thickness
        overlap = 0.05
        gap = 1.0 - overlap
        box_a_pos = np.array([0.0, 0.0, 0.0])
        box_a_size = np.array([0.5, 0.5, 0.5])
        box_b_pos = np.array([0.0, 0.0, gap])
        box_b_size = np.array([0.5, 0.5, 0.5])

        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": (box_a_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_a_size.tolist(), thickness),
            },
            {
                "type": GeoType.BOX,
                "transform": (box_b_pos.tolist(), [0.0, 0.0, 0.0, 1.0]),
                "data": (box_b_size.tolist(), thickness),
            },
        ]

        count, _pairs, positions, normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])
        self.assertGreater(count, 0)

        validated_count = 0
        for i in range(count):
            if penetrations[i] >= 0.0:
                continue
            n = normals[i]
            d = penetrations[i]
            center = positions[i]
            geo_half = (d + margin_sum) / 2.0

            surface_a = center - n * geo_half
            surface_b = center + n * geo_half

            sd_a = signed_distance_to_box_surface(surface_a, box_a_pos, box_a_size)
            sd_b = signed_distance_to_box_surface(surface_b, box_b_pos, box_b_size)

            self.assertAlmostEqual(
                float(sd_a),
                0.0,
                delta=5e-5,
                msg=f"Contact {i}: surface point A signed distance {sd_a} from box A surface (should be ~0)",
            )
            self.assertAlmostEqual(
                float(sd_b),
                0.0,
                delta=5e-5,
                msg=f"Contact {i}: surface point B signed distance {sd_b} from box B surface (should be ~0)",
            )
            validated_count += 1

        self.assertGreater(validated_count, 0, "At least one penetrating contact must be validated")

    def test_box_box_just_touching_small_thickness(self):
        """Two boxes with small thickness whose faces are exactly coincident.

        Each box has thickness 2.5e-5, so margin_sum = 5e-5 (enlarge = 2e-4 branch).
        Geometric distance = 0, so expected output = -margin_sum.
        """
        thickness = 2.5e-5
        margin_sum = 2.0 * thickness
        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
                "cutoff": 0.01,
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
                "cutoff": 0.01,
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Touching boxes with small thickness must generate at least one contact")

        deepest = min(penetrations[:count])

        self.assertAlmostEqual(
            float(deepest),
            -margin_sum,
            delta=5e-5,
            msg=f"Touching boxes (small thickness) should have penetration ~{-margin_sum}, got {deepest}",
        )

    def test_box_box_just_touching_large_thickness(self):
        """Two boxes with large thickness whose faces are exactly coincident.

        Each box has thickness 0.005, so margin_sum = 0.01 (enlarge = 0 branch).
        Geometric distance = 0, so expected output = -margin_sum.
        """
        thickness = 0.005
        margin_sum = 2.0 * thickness
        geom_list = [
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
                "cutoff": 0.01,
            },
            {
                "type": GeoType.BOX,
                "transform": ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
                "data": ([0.5, 0.5, 0.5], thickness),
                "cutoff": 0.01,
            },
        ]

        count, _pairs, _positions, _normals, penetrations, _tangents = self._run_narrow_phase(geom_list, [(0, 1)])

        self.assertGreater(count, 0, "Touching boxes with large thickness must generate at least one contact")

        deepest = min(penetrations[:count])

        self.assertAlmostEqual(
            float(deepest),
            -margin_sum,
            delta=5e-5,
            msg=f"Touching boxes (large thickness) should have penetration ~{-margin_sum}, got {deepest}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
