# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for mesh/heightfield broadphase AABB computation and bounding-sphere radius."""

import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton import GeoType, Heightfield, Mesh, Model
from newton._src.geometry.utils import compute_shape_radius


def _make_box_mesh(lower, upper):
    """Return a closed box mesh spanning ``lower`` to ``upper``, away from the origin so its bounds are asymmetric."""
    lower = np.asarray(lower, dtype=np.float32)
    upper = np.asarray(upper, dtype=np.float32)
    box = Mesh.create_box(*((upper - lower) * 0.5).tolist(), duplicate_vertices=False, compute_inertia=False)
    return Mesh(np.asarray(box.vertices) + (upper + lower) * 0.5, np.asarray(box.indices), compute_inertia=False)


class TestMeshShapeAABB(unittest.TestCase):
    """Verify that broadphase AABBs for mesh shapes are tight (not bounding-sphere)."""

    def _build_model_with_mesh_at(self, mesh, body_pos, body_quat=None, scale=None):
        """Helper: build a model with a single mesh shape on a free body."""
        if body_quat is None:
            body_quat = wp.quat_identity()
        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform(body_pos, body_quat))
        kwargs = {}
        if scale is not None:
            kwargs["scale"] = scale
        builder.add_shape_mesh(body=body, mesh=mesh, **kwargs)
        builder.add_ground_plane()
        model = builder.finalize()
        return model

    def _get_shape_aabb(self, model, shape_idx=0):
        """Run collision pipeline and return the world-space AABB for a shape."""
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=100)
        contacts = pipeline.contacts()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline.collide(state, contacts)
        lo = pipeline.narrow_phase.shape_aabb_lower.numpy()[shape_idx]
        hi = pipeline.narrow_phase.shape_aabb_upper.numpy()[shape_idx]
        return lo, hi

    def test_axis_aligned_mesh_tight_aabb(self):
        """Axis-aligned box mesh AABB should be close to the actual box extents."""
        hx, hy, hz = 0.2, 0.2, 0.05
        mesh = Mesh.create_box(hx, hy, hz, compute_inertia=True)
        pos = wp.vec3(0.0, 0.0, 1.0)
        model = self._build_model_with_mesh_at(mesh, pos)
        lo, hi = self._get_shape_aabb(model)

        margin = model.shape_margin.numpy()[0] + model.shape_gap.numpy()[0]

        np.testing.assert_allclose(lo[0], pos[0] - hx - margin, atol=1e-4)
        np.testing.assert_allclose(hi[0], pos[0] + hx + margin, atol=1e-4)
        np.testing.assert_allclose(lo[1], pos[1] - hy - margin, atol=1e-4)
        np.testing.assert_allclose(hi[1], pos[1] + hy + margin, atol=1e-4)
        np.testing.assert_allclose(lo[2], pos[2] - hz - margin, atol=1e-4)
        np.testing.assert_allclose(hi[2], pos[2] + hz + margin, atol=1e-4)

    def test_off_center_mesh_no_false_broadphase(self):
        """A mesh far above a ground plane must NOT produce a broadphase pair.

        This is the core scenario from the bug report: a flat table mesh at z=0.05
        should not have a bounding sphere so large that it overlaps with a gripper
        mesh at z=0.375.
        """
        table_half = (0.2, 0.2, 0.05)
        table_mesh = Mesh.create_box(*table_half, compute_inertia=True)
        builder = newton.ModelBuilder()

        table_body = builder.add_body(
            xform=wp.transform(wp.vec3(0, 0, table_half[2]), wp.quat_identity()),
        )
        builder.add_shape_mesh(body=table_body, mesh=table_mesh)

        gripper_half = (0.03, 0.02, 0.04)
        gripper_mesh = Mesh.create_box(*gripper_half, compute_inertia=True)
        gripper_body = builder.add_body(
            xform=wp.transform(wp.vec3(0, 0, 0.375), wp.quat_identity()),
        )
        builder.add_shape_mesh(body=gripper_body, mesh=gripper_mesh)

        builder.add_ground_plane()
        model = builder.finalize()

        pipeline = newton.CollisionPipeline(model, rigid_contact_max=200)
        contacts = pipeline.contacts()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline.collide(state, contacts)

        table_hi = pipeline.narrow_phase.shape_aabb_upper.numpy()[0]
        margin = model.shape_margin.numpy()[0] + model.shape_gap.numpy()[0]
        self.assertLess(
            table_hi[2],
            table_half[2] * 2 + margin + 0.01,
            "Table AABB upper-z should be close to 0.1, not inflated by bounding sphere",
        )

        gripper_lo = pipeline.narrow_phase.shape_aabb_lower.numpy()[1]
        self.assertGreater(gripper_lo[2], table_hi[2], "Gripper and table AABBs should not overlap in z")

    def test_rotated_mesh_aabb(self):
        """A rotated mesh AABB should still tightly bound the geometry."""
        hx, hy, hz = 1.0, 0.1, 0.1
        mesh = Mesh.create_box(hx, hy, hz, compute_inertia=True)

        rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 2.0)
        pos = wp.vec3(0.0, 0.0, 2.0)
        model = self._build_model_with_mesh_at(mesh, pos, rot)
        lo, hi = self._get_shape_aabb(model)

        margin = model.shape_margin.numpy()[0] + model.shape_gap.numpy()[0]

        # After 90° Z rotation: X-extent ≈ hy, Y-extent ≈ hx
        np.testing.assert_allclose(hi[0] - lo[0], 2 * hy + 2 * margin, atol=0.02)
        np.testing.assert_allclose(hi[1] - lo[1], 2 * hx + 2 * margin, atol=0.02)
        np.testing.assert_allclose(hi[2] - lo[2], 2 * hz + 2 * margin, atol=0.02)

    def test_nonuniform_scale_mesh_aabb(self):
        """Non-uniform scale should be baked into the local AABB by the builder."""
        hx, hy, hz = 1.0, 1.0, 1.0
        mesh = Mesh.create_box(hx, hy, hz, compute_inertia=True)
        sx, sy, sz = 2.0, 0.5, 3.0
        pos = wp.vec3(0.0, 0.0, 5.0)
        model = self._build_model_with_mesh_at(mesh, pos, scale=(sx, sy, sz))
        lo, hi = self._get_shape_aabb(model)

        margin = model.shape_margin.numpy()[0] + model.shape_gap.numpy()[0]

        np.testing.assert_allclose(lo[0], pos[0] - hx * sx - margin, atol=1e-4)
        np.testing.assert_allclose(hi[0], pos[0] + hx * sx + margin, atol=1e-4)
        np.testing.assert_allclose(lo[1], pos[1] - hy * sy - margin, atol=1e-4)
        np.testing.assert_allclose(hi[1], pos[1] + hy * sy + margin, atol=1e-4)
        np.testing.assert_allclose(lo[2], pos[2] - hz * sz - margin, atol=1e-4)
        np.testing.assert_allclose(hi[2], pos[2] + hz * sz + margin, atol=1e-4)


class TestHeightfieldBoundingSphere(unittest.TestCase):
    """Verify heightfield bounding sphere handles asymmetric Z ranges correctly."""

    def test_asymmetric_z_range(self):
        """Asymmetric Z range [0, 10]: radius must use max(|min_z|, |max_z|), not half-range."""
        nrow, ncol = 4, 4
        data = np.zeros((nrow, ncol), dtype=np.float32)
        hf = Heightfield(data=data, nrow=nrow, ncol=ncol, hx=3.0, hy=4.0, min_z=0.0, max_z=10.0)
        radius = compute_shape_radius(GeoType.HFIELD, (1.0, 1.0, 1.0), hf)

        # Old code used (max_z - min_z)/2 = 5, giving sqrt(9+16+25) ≈ 7.07.
        # Correct: max(|0|, |10|) = 10, giving sqrt(9+16+100) ≈ 11.18.
        expected = np.sqrt(3.0**2 + 4.0**2 + 10.0**2)
        self.assertAlmostEqual(radius, expected, places=5)

    def test_radius_bounds_all_vertices(self):
        """Every heightfield corner vertex must lie within the bounding sphere.

        Uses min_z < 0 so |min_z| > |max_z|, exercising the negative-Z branch.
        """
        nrow, ncol = 4, 4
        data = np.zeros((nrow, ncol), dtype=np.float32)
        hf = Heightfield(data=data, nrow=nrow, ncol=ncol, hx=3.0, hy=4.0, min_z=-8.0, max_z=2.0)
        radius = compute_shape_radius(GeoType.HFIELD, (1.0, 1.0, 1.0), hf)

        corners = np.array(
            [
                [-3.0, -4.0, -8.0],
                [3.0, -4.0, -8.0],
                [-3.0, 4.0, -8.0],
                [3.0, 4.0, -8.0],
                [-3.0, -4.0, 2.0],
                [3.0, -4.0, 2.0],
                [-3.0, 4.0, 2.0],
                [3.0, 4.0, 2.0],
            ]
        )
        dists = np.linalg.norm(corners, axis=1)
        self.assertGreaterEqual(radius, np.max(dists) - 1e-6)


class TestHeightfieldLocalAABB(unittest.TestCase):
    """Verify shape_collision_aabb_lower/upper are correct for heightfields."""

    def test_heightfield_local_aabb(self):
        """Heightfield local AABB should reflect hx, hy, min_z, max_z."""
        nrow, ncol = 10, 10
        data = np.zeros((nrow, ncol), dtype=np.float32)
        hf = Heightfield(data=data, nrow=nrow, ncol=ncol, hx=5.0, hy=3.0, min_z=0.0, max_z=2.0)

        builder = newton.ModelBuilder()
        builder.add_shape_heightfield(heightfield=hf)
        model = builder.finalize()

        lo = model.shape_collision_aabb_lower.numpy()[0]
        hi = model.shape_collision_aabb_upper.numpy()[0]

        np.testing.assert_allclose(lo, [-5.0, -3.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(hi, [5.0, 3.0, 2.0], atol=1e-5)

    def test_heightfield_local_aabb_with_scale(self):
        """Heightfield local AABB should incorporate scale."""
        nrow, ncol = 4, 4
        data = np.zeros((nrow, ncol), dtype=np.float32)
        hf = Heightfield(data=data, nrow=nrow, ncol=ncol, hx=2.0, hy=3.0, min_z=-1.0, max_z=4.0)

        builder = newton.ModelBuilder()
        builder.add_shape_heightfield(heightfield=hf, scale=(2.0, 0.5, 3.0))
        model = builder.finalize()

        lo = model.shape_collision_aabb_lower.numpy()[0]
        hi = model.shape_collision_aabb_upper.numpy()[0]

        np.testing.assert_allclose(lo, [-4.0, -1.5, -3.0], atol=1e-5)
        np.testing.assert_allclose(hi, [4.0, 1.5, 12.0], atol=1e-5)


class TestSourceShapeLocalBounds(unittest.TestCase):
    """Verify the local AABB, interior point, and voxel resolution of shapes whose bounds come from a source."""

    @classmethod
    def setUpClass(cls):
        cls.mesh = _make_box_mesh((0.1, -0.2, 0.3), (0.5, 0.2, 0.9))
        cls.mesh_copy = Mesh(cls.mesh.vertices.copy(), cls.mesh.indices.copy(), compute_inertia=False)
        cls.other_mesh = _make_box_mesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
        cls.heightfield = Heightfield(
            data=np.zeros((4, 4), dtype=np.float32), nrow=4, ncol=4, hx=2.0, hy=3.0, min_z=-1.0, max_z=4.0
        )
        # Shapes that share a source are spread out, with primitives in between, so that a result
        # written to the wrong row shows up.
        world = newton.ModelBuilder()
        cls.sphere = world.add_shape_sphere(body=-1, radius=0.1)
        cls.mesh_first = world.add_shape_mesh(body=-1, mesh=cls.mesh)
        cls.hull_first = world.add_shape_convex_hull(body=-1, mesh=cls.mesh)
        cls.mesh_scaled = world.add_shape_mesh(body=-1, mesh=cls.mesh, scale=(2.0, 0.5, 3.0))
        cls.mesh_equal_content = world.add_shape_mesh(body=-1, mesh=cls.mesh_copy)
        cls.hull_scaled = world.add_shape_convex_hull(body=-1, mesh=cls.mesh, scale=(2.0, 0.5, 3.0))
        cls.box = world.add_shape_box(body=-1, hx=0.1, hy=0.2, hz=0.3)
        cls.mesh_again = world.add_shape_mesh(body=-1, mesh=cls.mesh)
        cls.mesh_mirrored = world.add_shape_mesh(body=-1, mesh=cls.mesh, scale=(-1.0, 1.0, 1.0))
        cls.mesh_scaled_y = world.add_shape_mesh(body=-1, mesh=cls.mesh, scale=(1.0, 0.5, 1.0))
        cls.mesh_scaled_z = world.add_shape_mesh(body=-1, mesh=cls.mesh, scale=(1.0, 1.0, 3.0))
        cls.mesh_other = world.add_shape_mesh(body=-1, mesh=cls.other_mesh)
        cls.hull_other = world.add_shape_convex_hull(body=-1, mesh=cls.other_mesh)
        cls.hull_again = world.add_shape_convex_hull(body=-1, mesh=cls.mesh)
        cls.world_shape_count = world.shape_count

        builder = newton.ModelBuilder()
        builder.replicate(world, 2)
        cls.heightfield_first = builder.add_shape_heightfield(heightfield=cls.heightfield)
        cls.heightfield_scaled = builder.add_shape_heightfield(heightfield=cls.heightfield, scale=(2.0, 0.5, 3.0))
        cls.heightfield_again = builder.add_shape_heightfield(heightfield=cls.heightfield)
        with warnings.catch_warnings():
            # The builder warns for any two heightfields, even static ones that never need to collide.
            warnings.filterwarnings(
                "ignore", "Heightfield-vs-heightfield collision is not supported", newton.NewtonWarning
            )
            model = builder.finalize(device="cpu")
        cls.lower = model.shape_collision_aabb_lower.numpy()
        cls.upper = model.shape_collision_aabb_upper.numpy()
        cls.interior = model._shape_interior_point.numpy()
        cls.voxel = model._shape_voxel_resolution.numpy()

    def test_shapes_sharing_a_source_share_bounds(self):
        """Verify that every shape of one mesh at one scale gets the mesh's bounds, in both replicated worlds."""
        second = self.world_shape_count
        np.testing.assert_allclose(self.lower[self.mesh_first], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_first], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_first], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_first], [4, 4, 6])
        np.testing.assert_allclose(self.lower[self.mesh_again], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_again], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_again], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_again], [4, 4, 6])
        np.testing.assert_allclose(self.lower[second + self.mesh_first], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_first], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_first], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_first], [4, 4, 6])
        np.testing.assert_allclose(self.lower[second + self.mesh_again], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_again], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_again], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_again], [4, 4, 6])

    def test_distinct_sources_with_equal_content_match(self):
        """Verify that a second mesh object with the same vertices gets the same bounds."""
        second = self.world_shape_count
        np.testing.assert_allclose(self.lower[self.mesh_equal_content], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_equal_content], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_equal_content], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_equal_content], [4, 4, 6])
        np.testing.assert_allclose(self.lower[second + self.mesh_equal_content], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_equal_content], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_equal_content], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_equal_content], [4, 4, 6])

    def test_scales_of_one_source_get_their_own_bounds(self):
        """Verify that each scale of one mesh gets its own bounds and voxel grid, on every axis.

        A mirrored scale swaps the bounds.
        """
        second = self.world_shape_count
        np.testing.assert_allclose(self.lower[self.mesh_scaled], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_scaled], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_scaled], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_scaled], [6, 1, 13])
        np.testing.assert_allclose(self.lower[self.mesh_mirrored], [-0.5, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_mirrored], [-0.1, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_mirrored], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_mirrored], [4, 4, 6])
        np.testing.assert_allclose(self.lower[self.mesh_scaled_y], [0.1, -0.1, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_scaled_y], [0.5, 0.1, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_scaled_y], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_scaled_y], [5, 3, 6])
        np.testing.assert_allclose(self.lower[self.mesh_scaled_z], [0.1, -0.2, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.mesh_scaled_z], [0.5, 0.2, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[self.mesh_scaled_z], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_scaled_z], [3, 3, 11])
        np.testing.assert_allclose(self.lower[second + self.mesh_scaled], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_scaled], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_scaled], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_scaled], [6, 1, 13])
        np.testing.assert_allclose(self.lower[second + self.mesh_mirrored], [-0.5, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_mirrored], [-0.1, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_mirrored], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_mirrored], [4, 4, 6])
        np.testing.assert_allclose(self.lower[second + self.mesh_scaled_y], [0.1, -0.1, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_scaled_y], [0.5, 0.1, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_scaled_y], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_scaled_y], [5, 3, 6])
        np.testing.assert_allclose(self.lower[second + self.mesh_scaled_z], [0.1, -0.2, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.mesh_scaled_z], [0.5, 0.2, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(self.interior[second + self.mesh_scaled_z], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[second + self.mesh_scaled_z], [3, 3, 11])

    def test_convex_hull_of_a_shared_source(self):
        """Verify that a convex hull of a mesh that mesh shapes also use gets the hull's centroid as interior point."""
        second = self.world_shape_count
        np.testing.assert_allclose(self.lower[self.hull_first], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.hull_first], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.interior[self.hull_first], [0.3, 0.0, 0.6], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(self.voxel[self.hull_first], [4, 4, 6])
        np.testing.assert_allclose(self.lower[self.hull_scaled], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.hull_scaled], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_allclose(self.interior[self.hull_scaled], [0.6, 0.0, 1.8], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(self.voxel[self.hull_scaled], [6, 1, 13])
        np.testing.assert_allclose(self.lower[self.hull_again], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.hull_again], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.interior[self.hull_again], [0.3, 0.0, 0.6], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(self.voxel[self.hull_again], [4, 4, 6])
        np.testing.assert_allclose(self.lower[second + self.hull_first], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.hull_first], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.interior[second + self.hull_first], [0.3, 0.0, 0.6], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(self.voxel[second + self.hull_first], [4, 4, 6])
        np.testing.assert_allclose(self.lower[second + self.hull_scaled], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.hull_scaled], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_allclose(self.interior[second + self.hull_scaled], [0.6, 0.0, 1.8], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(self.voxel[second + self.hull_scaled], [6, 1, 13])
        np.testing.assert_allclose(self.lower[second + self.hull_again], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.hull_again], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_allclose(self.interior[second + self.hull_again], [0.3, 0.0, 0.6], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(self.voxel[second + self.hull_again], [4, 4, 6])

    def test_distinct_sources_get_their_own_bounds(self):
        """Verify that a different mesh keeps its own bounds, as a mesh and as a convex hull."""
        np.testing.assert_array_equal(self.lower[self.mesh_other], [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(self.upper[self.mesh_other], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(self.interior[self.mesh_other], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.mesh_other], [4, 5, 5])
        np.testing.assert_array_equal(self.lower[self.hull_other], [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(self.upper[self.hull_other], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(self.interior[self.hull_other], [0.0, 0.0, 0.0], atol=1e-7)
        np.testing.assert_array_equal(self.voxel[self.hull_other], [4, 5, 5])

    def test_heightfield_bounds(self):
        """Verify that heightfields sharing one source get its extents, scaled per shape, and no interior point."""
        np.testing.assert_array_equal(self.lower[self.heightfield_first], [-2.0, -3.0, -1.0])
        np.testing.assert_array_equal(self.upper[self.heightfield_first], [2.0, 3.0, 4.0])
        np.testing.assert_array_equal(self.interior[self.heightfield_first], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.heightfield_first], [4, 5, 5])
        np.testing.assert_array_equal(self.lower[self.heightfield_scaled], [-4.0, -1.5, -3.0])
        np.testing.assert_array_equal(self.upper[self.heightfield_scaled], [4.0, 1.5, 12.0])
        np.testing.assert_array_equal(self.interior[self.heightfield_scaled], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.heightfield_scaled], [5, 2, 10])
        np.testing.assert_array_equal(self.lower[self.heightfield_again], [-2.0, -3.0, -1.0])
        np.testing.assert_array_equal(self.upper[self.heightfield_again], [2.0, 3.0, 4.0])
        np.testing.assert_array_equal(self.interior[self.heightfield_again], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.heightfield_again], [4, 5, 5])

    def test_primitives_between_source_shapes_keep_their_bounds(self):
        """Verify that primitive shapes between the source-dependent ones keep their own bounds."""
        second = self.world_shape_count
        np.testing.assert_allclose(self.lower[self.sphere], [-0.1, -0.1, -0.1], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.sphere], [0.1, 0.1, 0.1], rtol=1e-6)
        np.testing.assert_allclose(self.lower[self.box], [-0.1, -0.2, -0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[self.box], [0.1, 0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(self.lower[second + self.sphere], [-0.1, -0.1, -0.1], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.sphere], [0.1, 0.1, 0.1], rtol=1e-6)
        np.testing.assert_allclose(self.lower[second + self.box], [-0.1, -0.2, -0.3], rtol=1e-6)
        np.testing.assert_allclose(self.upper[second + self.box], [0.1, 0.2, 0.3], rtol=1e-6)

    def test_missing_source_keeps_default_bounds(self):
        """Verify that a shape whose source is gone keeps the unit default, and its neighbors their own bounds."""
        builder = newton.ModelBuilder()
        before = builder.add_shape_mesh(body=-1, mesh=self.mesh)
        missing = builder.add_shape_mesh(body=-1, mesh=self.other_mesh)
        after = builder.add_shape_mesh(body=-1, mesh=self.mesh, scale=(2.0, 0.5, 3.0))
        builder.shape_source[missing] = None
        # The shape BVH build dereferences every source, so it cannot run on this model.
        with mock.patch.object(Model, "bvh_build_shapes"):
            model = builder.finalize(device="cpu")
        lower = model.shape_collision_aabb_lower.numpy()
        upper = model.shape_collision_aabb_upper.numpy()
        interior = model._shape_interior_point.numpy()
        voxel = model._shape_voxel_resolution.numpy()
        np.testing.assert_array_equal(lower[missing], [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(upper[missing], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(interior[missing], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(voxel[missing], [1, 1, 1])
        np.testing.assert_allclose(lower[before], [0.1, -0.2, 0.3], rtol=1e-6)
        np.testing.assert_allclose(upper[before], [0.5, 0.2, 0.9], rtol=1e-6)
        np.testing.assert_array_equal(voxel[before], [4, 4, 6])
        np.testing.assert_allclose(lower[after], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(upper[after], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(voxel[after], [6, 1, 13])

    def test_bounds_follow_vertices_replaced_after_adding_shapes(self):
        """Verify that assigning new vertices to a mesh after its shapes were added gives them the new bounds."""
        mesh = _make_box_mesh((0.1, -0.2, 0.3), (0.5, 0.2, 0.9))
        builder = newton.ModelBuilder()
        mesh_shape = builder.add_shape_mesh(body=-1, mesh=mesh)
        hull_shape = builder.add_shape_convex_hull(body=-1, mesh=mesh)
        mesh.vertices = mesh.vertices * np.array([2.0, 0.5, 3.0], dtype=np.float32)
        model = builder.finalize(device="cpu")
        lower = model.shape_collision_aabb_lower.numpy()
        upper = model.shape_collision_aabb_upper.numpy()
        interior = model._shape_interior_point.numpy()
        voxel = model._shape_voxel_resolution.numpy()
        np.testing.assert_allclose(lower[mesh_shape], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(upper[mesh_shape], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(voxel[mesh_shape], [6, 1, 13])
        np.testing.assert_allclose(lower[hull_shape], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(upper[hull_shape], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_allclose(interior[hull_shape], [0.6, 0.0, 1.8], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(voxel[hull_shape], [6, 1, 13])

    def test_bounds_follow_vertices_edited_in_place_after_adding_shapes(self):
        """Verify that editing a mesh's vertices in place, then invalidating its cache, updates its shapes' bounds."""
        mesh = _make_box_mesh((0.1, -0.2, 0.3), (0.5, 0.2, 0.9))
        builder = newton.ModelBuilder()
        mesh_shape = builder.add_shape_mesh(body=-1, mesh=mesh)
        hull_shape = builder.add_shape_convex_hull(body=-1, mesh=mesh)
        mesh.vertices[:] *= np.array([2.0, 0.5, 3.0], dtype=np.float32)
        mesh.invalidate_cache()
        model = builder.finalize(device="cpu")
        lower = model.shape_collision_aabb_lower.numpy()
        upper = model.shape_collision_aabb_upper.numpy()
        interior = model._shape_interior_point.numpy()
        voxel = model._shape_voxel_resolution.numpy()
        np.testing.assert_allclose(lower[mesh_shape], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(upper[mesh_shape], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_array_equal(voxel[mesh_shape], [6, 1, 13])
        np.testing.assert_allclose(lower[hull_shape], [0.2, -0.1, 0.9], rtol=1e-6)
        np.testing.assert_allclose(upper[hull_shape], [1.0, 0.1, 2.7], rtol=1e-6)
        np.testing.assert_allclose(interior[hull_shape], [0.6, 0.0, 1.8], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(voxel[hull_shape], [6, 1, 13])


class TestPrimitiveLocalBounds(unittest.TestCase):
    """Verify the local AABB, interior point, and voxel resolution of primitive shapes."""

    @classmethod
    def setUpClass(cls):
        # The capsule, the cylinder, and the cone share one scale, so only their type tells them apart.
        # Every size is exact in single precision, so the bounds compare exactly.
        builder = newton.ModelBuilder()
        cls.capsule = builder.add_shape_capsule(body=-1, radius=0.25, half_height=1.0)
        cls.sphere = builder.add_shape_sphere(body=-1, radius=0.25)
        cls.cone = builder.add_shape_cone(body=-1, radius=0.25, half_height=1.0)
        cls.box = builder.add_shape_box(body=-1, hx=0.125, hy=0.25, hz=0.5)
        cls.cylinder = builder.add_shape_cylinder(body=-1, radius=0.25, half_height=1.0)
        cls.ellipsoid = builder.add_shape_ellipsoid(body=-1, rx=0.5, ry=0.25, rz=0.125)
        cls.capsule_again = builder.add_shape_capsule(body=-1, radius=0.25, half_height=1.0)
        cls.plane = builder.add_shape_plane(body=-1)
        model = builder.finalize(device="cpu")
        cls.lower = model.shape_collision_aabb_lower.numpy()
        cls.upper = model.shape_collision_aabb_upper.numpy()
        cls.interior = model._shape_interior_point.numpy()
        cls.voxel = model._shape_voxel_resolution.numpy()

    def test_sphere_bounds(self):
        """Verify that a sphere extends by its radius along every axis."""
        np.testing.assert_array_equal(self.lower[self.sphere], [-0.25, -0.25, -0.25])
        np.testing.assert_array_equal(self.upper[self.sphere], [0.25, 0.25, 0.25])
        np.testing.assert_array_equal(self.interior[self.sphere], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.sphere], [4, 5, 5])

    def test_box_bounds(self):
        """Verify that a box extends by its half-extent along each axis."""
        np.testing.assert_array_equal(self.lower[self.box], [-0.125, -0.25, -0.5])
        np.testing.assert_array_equal(self.upper[self.box], [0.125, 0.25, 0.5])
        np.testing.assert_array_equal(self.interior[self.box], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.box], [2, 5, 9])

    def test_ellipsoid_bounds(self):
        """Verify that an ellipsoid extends by its semi-axis along each axis."""
        np.testing.assert_array_equal(self.lower[self.ellipsoid], [-0.5, -0.25, -0.125])
        np.testing.assert_array_equal(self.upper[self.ellipsoid], [0.5, 0.25, 0.125])
        np.testing.assert_array_equal(self.interior[self.ellipsoid], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.ellipsoid], [9, 5, 2])

    def test_capsule_bounds_include_its_caps(self):
        """Verify that every capsule extends by its radius sideways, and by its half-height plus its radius along Z."""
        np.testing.assert_array_equal(self.lower[self.capsule], [-0.25, -0.25, -1.25])
        np.testing.assert_array_equal(self.upper[self.capsule], [0.25, 0.25, 1.25])
        np.testing.assert_array_equal(self.interior[self.capsule], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.capsule], [3, 3, 11])
        np.testing.assert_array_equal(self.lower[self.capsule_again], [-0.25, -0.25, -1.25])
        np.testing.assert_array_equal(self.upper[self.capsule_again], [0.25, 0.25, 1.25])
        np.testing.assert_array_equal(self.interior[self.capsule_again], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.capsule_again], [3, 3, 11])

    def test_cylinder_bounds(self):
        """Verify that a cylinder extends by its radius sideways, and by its half-height along Z."""
        np.testing.assert_array_equal(self.lower[self.cylinder], [-0.25, -0.25, -1.0])
        np.testing.assert_array_equal(self.upper[self.cylinder], [0.25, 0.25, 1.0])
        np.testing.assert_array_equal(self.interior[self.cylinder], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.cylinder], [3, 3, 11])

    def test_cone_bounds(self):
        """Verify that a cone extends by its base radius sideways, and by its half-height along Z."""
        np.testing.assert_array_equal(self.lower[self.cone], [-0.25, -0.25, -1.0])
        np.testing.assert_array_equal(self.upper[self.cone], [0.25, 0.25, 1.0])
        np.testing.assert_array_equal(self.interior[self.cone], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.cone], [3, 3, 11])

    def test_plane_keeps_default_bounds(self):
        """Verify that a plane, which has no finite extent, keeps the default bounds and a single voxel."""
        np.testing.assert_array_equal(self.lower[self.plane], [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(self.upper[self.plane], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(self.interior[self.plane], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(self.voxel[self.plane], [1, 1, 1])


class TestCylinderLocalAABB(unittest.TestCase):
    """Verify local cylinder bounds include an optional barrel profile."""

    def test_barrel_cylinder_local_aabb(self):
        """Verify barrel bulging expands the cylinder's radial bounds."""
        radius = 0.5
        half_height = 1.0
        barrel_radius = 2.0
        radial_extent = radius + barrel_radius - np.sqrt(barrel_radius**2 - half_height**2)

        builder = newton.ModelBuilder()
        builder.add_shape_cylinder(
            body=-1,
            radius=radius,
            half_height=half_height,
            barrel_radius=barrel_radius,
        )
        model = builder.finalize()

        lo = model.shape_collision_aabb_lower.numpy()[0]
        hi = model.shape_collision_aabb_upper.numpy()[0]
        np.testing.assert_allclose(lo, [-radial_extent, -radial_extent, -half_height], atol=1.0e-6)
        np.testing.assert_allclose(hi, [radial_extent, radial_extent, half_height], atol=1.0e-6)

    def test_barrel_cylinder_world_aabb(self):
        """Verify collision broadphase bounds include the barrel bulge."""
        radius = 0.5
        half_height = 1.0
        barrel_radius = 2.0
        radial_extent = radius + barrel_radius - np.sqrt(barrel_radius**2 - half_height**2)

        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 2.0)))
        builder.add_shape_cylinder(
            body=body,
            radius=radius,
            half_height=half_height,
            barrel_radius=barrel_radius,
        )
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        pipeline.collide(state, pipeline.contacts())

        lo = pipeline.narrow_phase.shape_aabb_lower.numpy()[0]
        hi = pipeline.narrow_phase.shape_aabb_upper.numpy()[0]
        margin = model.shape_margin.numpy()[0] + model.shape_gap.numpy()[0]
        np.testing.assert_allclose(lo, [-radial_extent - margin, -radial_extent - margin, 1.0 - margin], atol=1.0e-5)
        np.testing.assert_allclose(hi, [radial_extent + margin, radial_extent + margin, 3.0 + margin], atol=1.0e-5)


class TestPlaneBoundingSphere(unittest.TestCase):
    """Verify plane bounding-sphere radius uses half-diagonal for finite planes."""

    def test_finite_plane_radius(self):
        """Finite plane radius should be half the diagonal of the full extents."""
        radius = compute_shape_radius(GeoType.PLANE, (4.0, 6.0, 0.0), None)
        expected = np.linalg.norm([4.0, 6.0, 0.0]) * 0.5
        self.assertAlmostEqual(radius, expected, places=5)

    def test_infinite_plane_radius(self):
        """Infinite plane (zero extents) should return large sentinel radius."""
        radius = compute_shape_radius(GeoType.PLANE, (0.0, 0.0, 0.0), None)
        self.assertEqual(radius, 1.0e6)


class TestMeshMassPropertiesFollowGeometry(unittest.TestCase):
    """A mesh's mass properties describe its current vertices and indices."""

    @staticmethod
    def _body_mass_and_inertia(mesh):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_mesh(body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(density=1.0))
        model = builder.finalize(device="cpu")
        return model.body_mass.numpy()[body], np.diag(model.body_inertia.numpy()[body])

    def test_vertex_assignment_recomputes_mass_properties(self):
        """Verify that a 2 m cube made by assigning scaled vertices weighs 8 kg like a freshly built one."""
        mesh = Mesh.create_box(0.5, duplicate_vertices=False)
        mesh.vertices = mesh.vertices * 2.0
        mass, inertia = self._body_mass_and_inertia(mesh)
        self.assertAlmostEqual(mass, 8.0, places=4)
        np.testing.assert_allclose(inertia, [16.0 / 3.0] * 3, rtol=1e-4)

    def test_index_assignment_recomputes_mass_properties(self):
        """Verify that assigning new indices recomputes the mesh's mass properties."""
        mesh = Mesh.create_box(0.5, duplicate_vertices=False)
        full = mesh.indices.copy()
        mesh.indices = full[: len(full) // 2]
        expected = Mesh(mesh.vertices, mesh.indices)
        self.assertAlmostEqual(mesh.mass, expected.mass, places=6)
        np.testing.assert_allclose(np.array(mesh.inertia), np.array(expected.inertia), rtol=1e-6)

    def test_vertex_assignment_keeps_unused_inertia(self):
        """Verify that a mesh created without inertia stays without it after vertex assignment."""
        mesh = Mesh.create_box(0.5, duplicate_vertices=False, compute_inertia=False)
        mesh.vertices = mesh.vertices * 2.0
        self.assertFalse(mesh.has_inertia)
        self.assertEqual(mesh.mass, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
