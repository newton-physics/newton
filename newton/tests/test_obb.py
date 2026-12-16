# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

from newton import Mesh, NewtonWarning
from newton._src.geometry.obb import compute_mesh_obb
from newton.tests.unittest_utils import assert_np_equal, requires


class TestOBB(unittest.TestCase):
    def test_empty_vertices(self):
        """Test OBB computation with empty vertices."""
        vertices = np.array([], dtype=np.float32).reshape(0, 3)

        transform, extents = compute_mesh_obb(vertices)
        assert_np_equal(np.array(transform[0:3]), np.zeros(3), tol=1e-6)
        assert_np_equal(np.array(extents), np.zeros(3), tol=1e-6)

    def test_single_vertex(self):
        """Test OBB computation with a single vertex."""
        vertices = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

        transform, extents = compute_mesh_obb(vertices)
        assert_np_equal(np.array(transform[0:3]), vertices[0], tol=1e-6)
        assert_np_equal(np.array(extents), np.zeros(3), tol=1e-6)

    @requires("scipy")
    def test_axis_aligned_box(self):
        """Test OBB computation on an axis-aligned box."""
        # Create vertices of a 2x3x4 box centered at origin
        vertices = np.array(
            [
                [-1, -1.5, -2],
                [1, -1.5, -2],
                [1, 1.5, -2],
                [-1, 1.5, -2],
                [-1, -1.5, 2],
                [1, -1.5, 2],
                [1, 1.5, 2],
                [-1, 1.5, 2],
            ],
            dtype=np.float32,
        )

        transform, extents = compute_mesh_obb(vertices)
        assert_np_equal(np.array(transform[0:3]), np.zeros(3), tol=1e-4)
        # Half-extents; sorted because the axis order may vary.
        expected_extents = np.array([1.0, 1.5, 2.0])
        assert_np_equal(np.sort(np.array(extents)), np.sort(expected_extents), tol=1e-4)

    @requires("scipy")
    def test_rotated_box(self):
        """Test OBB computation on a rotated box."""
        # Create a box and rotate it 45 degrees around Z axis
        angle = np.pi / 4
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])

        # Original box vertices (2x3x4)
        box_vertices = np.array(
            [
                [-1, -1.5, -2],
                [1, -1.5, -2],
                [1, 1.5, -2],
                [-1, 1.5, -2],
                [-1, -1.5, 2],
                [1, -1.5, 2],
                [1, 1.5, 2],
                [-1, 1.5, 2],
            ],
            dtype=np.float32,
        )

        # Rotate vertices
        vertices = (rotation @ box_vertices.T).T

        transform, extents = compute_mesh_obb(vertices)
        self.assertAlmostEqual(8.0 * np.prod(extents), 24.0, delta=1e-4)

        # Center should be at origin
        assert_np_equal(np.array(transform[0:3]), np.zeros(3), tol=1e-4)

        # Each box axis must align with one of the rotated source axes, up to sign and order.
        axes = np.asarray(wp.quat_to_matrix(transform.q)).reshape(3, 3)
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.max(np.abs(rotation.T @ axes), axis=1), np.ones(3), atol=1e-6)

    @requires("scipy")
    def test_rotated_square_plate(self):
        """Fit a rotated square plate tightly when two principal moments are equal."""
        plate = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-0.1, 0.1)])
        rotations = [((1.0, 2.0, 3.0), 0.7), ((-0.4, 1.0, 0.2), 2.1), ((0.3, -0.5, 1.0), 1.3)]
        for axis, angle in rotations:
            with self.subTest(axis=axis, angle=angle):
                rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(*axis)), angle)
                vertices = np.array([wp.quat_rotate(rotation, wp.vec3(*p)) for p in plate], dtype=np.float32)
                transform, extents = compute_mesh_obb(vertices)
                np.testing.assert_allclose(np.sort(extents), [0.1, 1.0, 1.0], rtol=1e-5, atol=0.0)
                inverse = wp.transform_inverse(transform)
                local = np.array([wp.transform_point(inverse, wp.vec3(*p)) for p in vertices])
                self.assertTrue(np.all(np.abs(local) <= np.asarray(extents) + 1e-6))

    @requires("scipy")
    def test_ellipsoid_principal_axis_fit(self):
        """Fit a rotated ellipsoid at least as tightly as a rotation about a principal axis."""
        from scipy.spatial.transform import Rotation

        sphere = Mesh.create_sphere(1.0, compute_inertia=False)
        ellipsoid = sphere.vertices * np.array([3.0, 1.0, 2.0])
        # Sampling a few rotations about each known principal axis gives an independent volume bound.
        bound = min(
            np.prod(np.ptp(Rotation.from_euler(axis, angle, degrees=True).apply(ellipsoid), axis=0))
            for axis in "xyz"
            for angle in (0, 2, 4, 6)
        )
        rotated = Rotation.from_euler("xyz", [19, -31, 47], degrees=True).apply(ellipsoid)
        for scale in (1.0, 2.0**30):
            with self.subTest(scale=scale):
                vertices = rotated * scale
                transform, extents = compute_mesh_obb(vertices)
                half_extents = np.asarray(extents, dtype=np.float64) / scale
                self.assertLessEqual(8.0 * np.prod(half_extents), bound * (1.0 + 2e-5))
                axes = np.asarray(wp.quat_to_matrix(transform.q), dtype=np.float64).reshape(3, 3)
                local = (vertices - np.asarray(transform.p)) @ axes
                self.assertTrue(np.all(np.abs(local / scale) <= half_extents + 1e-6))

    @requires("scipy")
    def test_depth_extrema_inside_projected_outline(self):
        """Measure the full hull depth when both tips project inside a bipyramid's outline."""
        angles = np.arange(96) * (2.0 * np.pi / 96)
        ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        vertices = np.vstack((ring, [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]))
        transform, extents = compute_mesh_obb(vertices)

        # An equatorial axis gives width <= 2 and a diamond inside a square of area 2.
        # Looking down the polar axis hides both tips and gives a box of volume almost 8.
        self.assertLessEqual(8.0 * np.prod(extents), 4.0 + 1e-5)
        axes = np.asarray(wp.quat_to_matrix(transform.q), dtype=np.float64).reshape(3, 3)
        self.assertTrue(np.all(np.abs((vertices - np.asarray(transform.p)) @ axes) <= np.asarray(extents) + 1e-6))

    @requires("scipy")
    def test_concave_mesh(self):
        """Test OBB computation on a concave shape (L-shaped)."""
        # Create an L-shaped point cloud
        vertices = []
        # Horizontal part of L
        for x in np.linspace(0, 4, 10):
            for y in np.linspace(0, 1, 5):
                vertices.append([x, y, 0])
                vertices.append([x, y, 1])
        # Vertical part of L
        for x in np.linspace(0, 1, 5):
            for y in np.linspace(1, 4, 10):
                vertices.append([x, y, 0])
                vertices.append([x, y, 1])

        vertices = np.array(vertices, dtype=np.float32)

        _transform, extents = compute_mesh_obb(vertices)
        half_extents = np.array(extents)

        # Basic sanity check - extents should be positive
        self.assertTrue(np.all(half_extents > 0))

        # The bounding box should encompass the L shape, whose arms are 4 long
        max_extents = np.max(half_extents) * 2  # Convert half-extent to full
        self.assertGreaterEqual(max_extents, 3.9)

    @requires("scipy")
    def test_rotated_cube(self):
        """Fit a tight box around a translated cube in arbitrary orientations."""
        from scipy.spatial.transform import Rotation

        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        center = np.array([2.0, -3.0, 0.5])
        for angles in ((17, -41, 23), (-63, 14, 57)):
            with self.subTest(angles=angles):
                rotation = Rotation.from_euler("xyz", angles, degrees=True)
                vertices = rotation.apply(corners) + center
                transform, extents = compute_mesh_obb(vertices)

                np.testing.assert_allclose(extents, np.ones(3), atol=1e-5)
                np.testing.assert_allclose(transform[:3], center, atol=1e-5)
                inverse = wp.transform_inverse(transform)
                local = np.array([wp.transform_point(inverse, wp.vec3(*v)) for v in vertices])
                self.assertTrue(np.all(np.abs(local) <= np.asarray(extents) + 1e-5))

    @requires("scipy")
    def test_rotated_box_integer_vertices(self):
        """Recover the box axes when adjacent corners nearly coincide in projection."""
        # The columns are mutually orthogonal box edges of lengths 14, 56, and 14.
        edges = np.array([[4, 48, -6], [-12, 24, 4], [-6, -16, -12]])
        corners = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
        vertices = ([-20, -7, 7] + corners @ edges.T).astype(np.float32)
        transform, extents = compute_mesh_obb(vertices)
        np.testing.assert_allclose(np.sort(extents), [7.0, 7.0, 28.0], rtol=1e-6)
        np.testing.assert_allclose(transform.p, vertices.mean(axis=0), atol=2e-6)

    @requires("scipy")
    def test_symmetric_shape(self):
        """Test OBB computation on a highly symmetric shape with equal variance on all axes."""
        # Create vertices of a regular octahedron (all axes have equal variance)
        vertices = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)

        # Add some copies to increase point density
        vertices = np.vstack([vertices] * 10)

        transform, extents = compute_mesh_obb(vertices)

        # Center should be at origin
        assert_np_equal(np.array(transform[0:3]), np.zeros(3), tol=1e-6)

        # Along a face normal the projection is a regular hexagon of radius sqrt(2/3).
        # Its rectangle gives an upper bound even if an inertia axis finds a tighter box.
        self.assertLessEqual(8.0 * np.prod(extents), 8.0 / 3.0 + 1e-5)
        axes = np.asarray(wp.quat_to_matrix(transform.q)).reshape(3, 3)
        self.assertTrue(np.all(np.abs((vertices - np.asarray(transform.p)) @ axes) <= np.asarray(extents) + 1e-6))

    @requires("scipy")
    def test_nearly_planar_mesh(self):
        """Enclose the height of an interior vertex omitted by the planar hull."""
        vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [1, 0.5, 5e-8]])
        with self.assertWarnsRegex(NewtonWarning, "coplanar"):
            transform, extents = compute_mesh_obb(vertices)
        np.testing.assert_allclose(np.sort(extents), [2.5e-8, 0.5, 1.0], rtol=1e-6, atol=1e-12)
        self.assertAlmostEqual(transform.p[2], 2.5e-8, delta=1e-12)

    @requires("scipy")
    def test_collinear_float32_bounds(self):
        """Enclose collinear endpoints when the center or half-extents round in float32."""
        for lo, hi in ((1e8, 1e8 + 8), (-(2.0**-25), 2.0)):
            with self.subTest(lo=lo, hi=hi):
                vertices = np.array([[lo, 0, 0], [hi, 0, 0]], dtype=np.float32)
                with self.assertWarnsRegex(NewtonWarning, "collinear"):
                    transform, extents = compute_mesh_obb(vertices)
                axes = np.asarray(wp.quat_to_matrix(transform.q), dtype=np.float64).reshape(3, 3)
                local = (vertices.astype(np.float64) - np.asarray(transform.p)) @ axes
                self.assertTrue(np.all(np.abs(local) <= np.asarray(extents)))
                tight = np.maximum(np.abs(local.min(axis=0)), np.abs(local.max(axis=0)))
                np.testing.assert_allclose(extents, tight, rtol=np.finfo(np.float32).eps, atol=0)

    @requires("scipy")
    def test_deterministic_results(self):
        """Test that OBB computation gives consistent results across multiple runs."""
        # Create a simple test shape
        vertices = np.array(
            [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [0.5, 0.5, 3], [1.5, 0.5, 3]], dtype=np.float32
        )

        # Run multiple times and check consistency
        for _ in range(5):
            tf1, ext1 = compute_mesh_obb(vertices)
            tf2, ext2 = compute_mesh_obb(vertices)

            # Results should be identical
            assert_np_equal(np.array(tf1), np.array(tf2), tol=1e-6)
            assert_np_equal(np.array(ext1), np.array(ext2), tol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
