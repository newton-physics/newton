# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for compact convex support-map acceleration."""

import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry.support_function import (
    AcceleratedSupportMapDataProvider,
    CooperativeAcceleratedSupportMapDataProvider,
    CooperativeSupportMapDataProvider,
    GenericShapeData,
    SupportMapDataProvider,
    _has_verified_hull,
    _support_map_convex_mesh_exhaustive,
    create_warp_cooperative_support,
    pack_mesh_ptr,
    support_map,
    support_map_accelerated,
)
from newton._src.sim import builder as builder_module
from newton._src.sim.builder import (
    _build_convex_support_acceleration,
    _convex_hull_adjacency,
    _deduplicate_convex_collision_mesh,
)
from newton.tests.unittest_utils import requires


@wp.kernel
def _accelerated_support_kernel(
    mesh_id: wp.handle,
    directions: wp.array[wp.vec3],
    shape_support_data: wp.array[wp.vec4i],
    support_lut: wp.array[int],
    support_vertex_offsets: wp.array[int],
    support_neighbors: wp.array[int],
    result: wp.array[wp.vec3],
):
    tid = wp.tid()
    shape = GenericShapeData()
    shape.shape_type = newton.GeoType.CONVEX_MESH
    shape.scale = wp.vec3(1.0)
    shape.auxiliary = pack_mesh_ptr(mesh_id)
    shape.center = wp.vec3(0.0)
    shape.shape_index = 0

    provider = AcceleratedSupportMapDataProvider()
    provider.shape_support_data = shape_support_data
    provider.support_lut = support_lut
    provider.support_vertex_offsets = support_vertex_offsets
    provider.support_neighbors = support_neighbors
    result[tid] = support_map_accelerated(shape, directions[tid], provider)


_warp_support = create_warp_cooperative_support(support_map)


@wp.kernel
def _warp_support_kernel(
    mesh_id: wp.handle,
    directions: wp.array[wp.vec3],
    warp_result: wp.array[wp.vec3],
    serial_result: wp.array[wp.vec3],
):
    tid = wp.tid()
    # One direction per block, which is one warp on CUDA.
    query = tid / wp.block_dim()
    shape = GenericShapeData()
    shape.shape_type = newton.GeoType.CONVEX_MESH
    shape.scale = wp.vec3(1.0, 2.0, 0.5)
    shape.auxiliary = pack_mesh_ptr(mesh_id)
    shape.center = wp.vec3(0.0)
    shape.shape_index = -1
    provider = CooperativeSupportMapDataProvider()
    # A one-thread block exercises the serial fallback.
    provider.scan_lanes = wp.block_dim()
    warp_result[tid] = _warp_support(shape, directions[query], provider)
    if tid % wp.block_dim() == 0:
        serial_result[query] = _support_map_convex_mesh_exhaustive(shape, directions[query])


_warp_accelerated_support = create_warp_cooperative_support(support_map_accelerated)


@wp.kernel
def _warp_accelerated_support_kernel(
    mesh_id: wp.handle,
    directions: wp.array[wp.vec3],
    shape_support_data: wp.array[wp.vec4i],
    support_lut: wp.array[int],
    support_vertex_offsets: wp.array[int],
    support_neighbors: wp.array[int],
    warp_result: wp.array[wp.vec3],
    serial_result: wp.array[wp.vec3],
):
    tid = wp.tid()
    # One direction per block, which is one warp on CUDA.
    query = tid / wp.block_dim()
    shape = GenericShapeData()
    shape.shape_type = newton.GeoType.CONVEX_MESH
    shape.scale = wp.vec3(1.0, 2.0, 0.5)
    shape.auxiliary = pack_mesh_ptr(mesh_id)
    shape.center = wp.vec3(0.0)
    shape.shape_index = 0
    provider = CooperativeAcceleratedSupportMapDataProvider()
    provider.shape_support_data = shape_support_data
    provider.support_lut = support_lut
    provider.support_vertex_offsets = support_vertex_offsets
    provider.support_neighbors = support_neighbors
    provider.scan_lanes = wp.block_dim()
    warp_result[tid] = _warp_accelerated_support(shape, directions[query], provider)
    if tid % wp.block_dim() == 0:
        provider.scan_lanes = 1
        serial_result[query] = support_map_accelerated(shape, directions[query], provider)


@wp.kernel
def _hull_validity_kernel(metadata: wp.array[wp.vec4i], result: wp.array[int]):
    shape = GenericShapeData()
    shape.shape_type = newton.GeoType.CONVEX_MESH
    shape.shape_index = wp.tid()
    provider = SupportMapDataProvider()
    provider.shape_support_data = metadata
    result[wp.tid()] = int(_has_verified_hull(shape, provider))


class TestConvexSupportAcceleration(unittest.TestCase):
    def test_nonpositive_resolution_disables_acceleration(self):
        """Keep legacy disabled metadata safe with empty acceleration buffers."""
        mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        device = wp.get_device()
        mesh_id = mesh.finalize(device=device)
        directions = wp.array([(1.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
        result = wp.empty(1, dtype=wp.vec3, device=device)
        empty = wp.empty(0, dtype=int, device=device)
        for packed in (-1, 0, 1 << 16):
            metadata = wp.array([(-1, -1, -1, packed)], dtype=wp.vec4i, device=device)
            wp.launch(
                _accelerated_support_kernel,
                dim=1,
                inputs=[mesh_id, directions, metadata, empty, empty, empty],
                outputs=[result],
                device=device,
            )
            self.assertEqual(float(result.numpy()[0, 0]), 1.0)
        metadata = wp.array([(-1, -1, -1, value) for value in (-1, 0, 32, 1 << 16, (1 << 16) | 32)], dtype=wp.vec4i)
        validity = wp.empty(5, dtype=int)
        wp.launch(_hull_validity_kernel, dim=5, inputs=[metadata], outputs=[validity])
        np.testing.assert_array_equal(validity.numpy(), [0, 0, 0, 1, 1])

    def test_hull_validation_checks_all_support_vertices(self):
        """Reject omitted extreme vertices while accepting unused interior support points."""
        mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        for scale in (1.0e-3, 1.0, 1.0e3):
            for x, valid in ((0.0, True), (1.000003, False)):
                with self.subTest(scale=scale, x=x):
                    source = newton.Mesh(
                        compute_inertia=False,
                        vertices=np.vstack((mesh.vertices, [x, 0.0, 0.0])).astype(np.float32) * scale,
                        indices=mesh.indices,
                    )
                    self.assertEqual(_convex_hull_adjacency(source) is not None, valid)

    def test_hull_adjacency_orients_mixed_windings_outward(self):
        """Orient both faces of each edge outward even with mixed input winding."""
        mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        triangles = np.asarray(mesh.indices).reshape(-1, 3).copy()
        triangles[::2] = triangles[::2, ::-1]
        # Degenerate faces must not misalign the face normals and triangles.
        triangles = np.vstack((triangles[:5], [0, 0, 0], triangles[5:]))
        for scale in (1.0e-3, 1.0, 1.0e3):
            with self.subTest(scale=scale):
                vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale
                source = newton.Mesh(compute_inertia=False, vertices=vertices, indices=triangles)
                result = _convex_hull_adjacency(source)
                self.assertIsNotNone(result)
                adjacency, edges = result
                center = vertices.mean(axis=0)
                a, b, c1, c2 = (vertices[edges[:, i]] for i in range(4))
                outward = a - center
                np.testing.assert_array_less(0.0, np.einsum("ij,ij->i", np.cross(b - a, c1 - a), outward))
                np.testing.assert_array_less(0.0, np.einsum("ij,ij->i", np.cross(c2 - a, b - a), outward))
                for a, b, _, _ in edges:
                    self.assertIn(b, adjacency[a])

    @requires("scipy")
    def test_hull_validation_does_not_weld_away_a_missing_small_face(self):
        """Keep a narrow opening visible when validating a nearly closed source mesh."""
        from scipy.spatial import ConvexHull

        mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        vertices = np.asarray(mesh.vertices)
        vertices = vertices[~np.all(vertices == 1.0, axis=1)]
        bevel = np.ones((3, 3)) - np.eye(3) * 3.0e-7
        points = np.vstack((vertices, bevel)).astype(np.float32)
        faces = ConvexHull(points).simplices
        faces = faces[~np.all(faces >= len(vertices), axis=1)]
        self.assertIsNone(_convex_hull_adjacency(newton.Mesh(compute_inertia=False, vertices=points, indices=faces)))

    def test_hull_validation_rejects_incomplete_and_degenerate_surfaces(self):
        """Reject partial, duplicated, and flat source surfaces without changing their support points."""
        mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        triangles = np.asarray(mesh.indices).reshape(-1, 3)
        for indices in (triangles[:-1], np.vstack((triangles, triangles[0]))):
            with self.subTest(triangles=len(indices)):
                self.assertIsNone(
                    _convex_hull_adjacency(newton.Mesh(compute_inertia=False, vertices=mesh.vertices, indices=indices))
                )
        flat = np.asarray(mesh.vertices).copy()
        flat[:, 2] = 0.0
        self.assertIsNone(_convex_hull_adjacency(newton.Mesh(compute_inertia=False, vertices=flat, indices=triangles)))

    def test_accelerated_support_matches_exhaustive_support_value(self):
        """Match exhaustive support values for accelerated convex meshes."""
        mesh = _deduplicate_convex_collision_mesh(
            newton.Mesh.create_sphere(
                0.5,
                num_latitudes=24,
                num_longitudes=48,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
        )
        acceleration = _build_convex_support_acceleration(mesh)
        self.assertIsNotNone(acceleration)
        lut, offsets, neighbors = acceleration

        rng = np.random.default_rng(123)
        directions = rng.normal(size=(32768, 3)).astype(np.float32)
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        device = wp.get_device()
        mesh_id = mesh.finalize(device=device)
        result = wp.empty(len(directions), dtype=wp.vec3, device=device)
        wp.launch(
            _accelerated_support_kernel,
            dim=len(directions),
            inputs=[
                mesh_id,
                wp.array(directions, dtype=wp.vec3, device=device),
                wp.array([(0, 0, 0, 32)], dtype=wp.vec4i, device=device),
                wp.array(lut, dtype=int, device=device),
                wp.array(offsets, dtype=int, device=device),
                wp.array(neighbors, dtype=int, device=device),
            ],
            outputs=[result],
            device=device,
        )

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        expected_dot = np.max(directions @ vertices.T, axis=1)
        actual_dot = np.einsum("ij,ij->i", result.numpy(), directions)
        np.testing.assert_allclose(actual_dot, expected_dot, rtol=2.0e-6, atol=2.0e-6)

    def test_warp_cooperative_support_matches_serial_scan(self):
        """Return the serial scan's first maximizing vertex from a warp-wide scan."""
        mesh = newton.Mesh.create_sphere(
            0.5,
            num_latitudes=12,
            num_longitudes=24,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        rng = np.random.default_rng(7)
        directions = rng.normal(size=(512, 3)).astype(np.float32)
        # Axis directions hit ties between the sphere's pole and ring vertices.
        directions[:6] = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        device = wp.get_device()
        mesh_id = mesh.finalize(device=device)
        block_dim = 32 if device.is_cuda else 1
        warp_result = wp.empty(len(directions) * block_dim, dtype=wp.vec3, device=device)
        serial_result = wp.empty(len(directions), dtype=wp.vec3, device=device)
        wp.launch(
            _warp_support_kernel,
            dim=len(directions) * block_dim,
            inputs=[mesh_id, wp.array(directions, dtype=wp.vec3, device=device)],
            outputs=[warp_result, serial_result],
            block_dim=block_dim,
            device=device,
        )
        np.testing.assert_array_equal(warp_result.numpy(), np.repeat(serial_result.numpy(), block_dim, axis=0))

    def test_warp_cooperative_walk_matches_serial_walk(self):
        """Return the serial accelerated walk's vertex from a warp-wide walk."""
        # The poles have 48 neighbors, more than one per lane.
        mesh = _deduplicate_convex_collision_mesh(
            newton.Mesh.create_sphere(
                0.5,
                num_latitudes=24,
                num_longitudes=48,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
        )
        acceleration = _build_convex_support_acceleration(mesh)
        self.assertIsNotNone(acceleration)
        lut, offsets, neighbors = acceleration
        rng = np.random.default_rng(11)
        directions = rng.normal(size=(1024, 3)).astype(np.float32)
        directions[:6] = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        device = wp.get_device()
        mesh_id = mesh.finalize(device=device)
        block_dim = 32 if device.is_cuda else 1
        warp_result = wp.empty(len(directions) * block_dim, dtype=wp.vec3, device=device)
        serial_result = wp.empty(len(directions), dtype=wp.vec3, device=device)
        wp.launch(
            _warp_accelerated_support_kernel,
            dim=len(directions) * block_dim,
            inputs=[
                mesh_id,
                wp.array(directions, dtype=wp.vec3, device=device),
                wp.array([(0, 0, 0, 32)], dtype=wp.vec4i, device=device),
                wp.array(lut, dtype=int, device=device),
                wp.array(offsets, dtype=int, device=device),
                wp.array(neighbors, dtype=int, device=device),
            ],
            outputs=[warp_result, serial_result],
            block_dim=block_dim,
            device=device,
        )
        np.testing.assert_array_equal(warp_result.numpy(), np.repeat(serial_result.numpy(), block_dim, axis=0))

    def test_nonconvex_topology_falls_back(self):
        """Reject acceleration data for unsupported nonconvex topology."""
        rng = np.random.default_rng(456)
        vertices = rng.normal(size=(300, 3)).astype(np.float32)
        vertices /= np.linalg.norm(vertices, axis=1)[:, None]
        # Arbitrary triangles through the point cloud are not supporting hull
        # faces, even though support mapping treats the point set as convex.
        indices = np.arange(300, dtype=np.int32).reshape(-1, 3)
        source = SimpleNamespace(vertices=vertices, indices=indices)
        self.assertIsNone(_build_convex_support_acceleration(source))

    def test_incomplete_hull_topology_falls_back(self):
        """Reject acceleration data when a connected convex hull has a missing face."""
        mesh = _deduplicate_convex_collision_mesh(
            newton.Mesh.create_sphere(
                0.5,
                num_latitudes=24,
                num_longitudes=48,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
        )
        incomplete = SimpleNamespace(
            vertices=mesh.vertices,
            indices=np.delete(np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3), 1, axis=0),
        )
        with self.assertLogs("newton", level="WARNING") as logs:
            self.assertIsNone(_build_convex_support_acceleration(incomplete))
        self.assertIn("complete closed hull topology", logs.output[0])

    def test_small_hulls_do_not_allocate_acceleration(self):
        """Skip support acceleration for small convex hulls."""
        mesh = newton.Mesh.create_sphere(
            0.5,
            num_latitudes=8,
            num_longitudes=16,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        self.assertIsNone(_build_convex_support_acceleration(mesh))

    def test_finalize_reuses_support_data_until_geometry_changes(self):
        """Reuse packed support tables across builders and rebuild them after edits."""
        box = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        sphere = newton.Mesh.create_sphere(
            0.5, num_latitudes=16, num_longitudes=24, compute_normals=False, compute_uvs=False, compute_inertia=False
        )

        def finalize(*meshes):
            builder = newton.ModelBuilder()
            for mesh in meshes:
                builder.add_shape_convex_hull(body=-1, mesh=mesh)
            model = builder.finalize(device="cpu")
            return (
                model._shape_support_data.numpy(),
                model._convex_support_lut.numpy(),
                model._convex_support_vertex_offsets.numpy(),
                model._convex_support_neighbors.numpy(),
            )

        for source in (box, sphere):
            with self.subTest(vertex_count=len(source.vertices)):
                # Give each face its own vertices so each finalize uses a derived collision mesh.
                mesh = newton.Mesh(
                    source.vertices[source.indices], np.arange(len(source.indices)), compute_inertia=False
                )
                prefix = newton.Mesh.create_box(0.5, 0.5, 0.5, duplicate_vertices=False, compute_inertia=False)
                cold = finalize(mesh)
                with patch.object(builder_module, "_convex_hull_adjacency", wraps=_convex_hull_adjacency) as build:
                    warm = finalize(prefix, mesh)
                    self.assertEqual(build.call_count, 1)  # Only the prefix needs preprocessing.
                self.assertGreater(warm[0][1, 2], cold[0][0, 2])
                for actual, expected in zip(warm, finalize(prefix, mesh.copy()), strict=True):
                    np.testing.assert_array_equal(actual, expected)

                if source is box:
                    mesh.indices = mesh.indices[3:]
                else:
                    mesh.vertices[:, 0] *= -1
                    mesh.invalidate_cache()
                edited = finalize(mesh)
                self.assertFalse(all(np.array_equal(a, b) for a, b in zip(cold, edited, strict=True)))
                for actual, expected in zip(edited, finalize(mesh.copy()), strict=True):
                    np.testing.assert_array_equal(actual, expected)

    def test_finalize_rebuilds_support_data_for_surface_velocity_layout(self):
        """Rebuild cached support tables when surface velocities keep duplicate vertices."""
        source = newton.Mesh.create_sphere(
            0.5, num_latitudes=16, num_longitudes=24, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        # Give each face its own vertices so deduplication changes the collision layout.
        mesh = newton.Mesh(source.vertices[source.indices], np.arange(len(source.indices)), compute_inertia=False)

        def finalize(mesh):
            builder = newton.ModelBuilder()
            builder.add_shape_convex_hull(body=-1, mesh=mesh)
            model = builder.finalize(device="cpu")
            return (
                model._shape_support_data.numpy(),
                model._convex_support_lut.numpy(),
                model._convex_support_vertex_offsets.numpy(),
                model._convex_support_neighbors.numpy(),
            )

        deduplicated = finalize(mesh)
        mesh.enable_surface_velocity = True
        layout_kept = finalize(mesh)
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(deduplicated, layout_kept, strict=True)))
        for actual, expected in zip(layout_kept, finalize(mesh.copy()), strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_finalize_accepts_mesh_pickled_without_support_cache(self):
        """Build support tables for a mesh whose serialized state predates the cache."""
        mesh = newton.Mesh.create_box(1.0, 1.0, 1.0, duplicate_vertices=False, compute_inertia=False)
        mesh.__dict__.pop("_convex_support_data", None)
        restored = pickle.loads(pickle.dumps(mesh))

        builder = newton.ModelBuilder()
        builder.add_shape_convex_hull(body=-1, mesh=restored)
        model = builder.finalize(device="cpu")
        self.assertEqual(model._shape_support_data.numpy()[0, 2], 0)
        self.assertGreater(model._convex_support_neighbors.numpy()[0], 0)

    def test_precomputed_support_data_survives_pickling(self):
        """Precompute support tables, pickle the meshes, and finalize without rebuilding them."""

        def sphere(radius):
            return newton.Mesh.create_sphere(
                radius,
                num_latitudes=16,
                num_longitudes=24,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )

        def box(half_extent):
            return newton.Mesh.create_box(
                half_extent, half_extent, half_extent, duplicate_vertices=False, compute_inertia=False
            )

        def make_meshes():
            return {"sphere": sphere(0.5), "box": box(1.0), "visual": box(0.5), "a": sphere(0.3), "b": box(0.2)}

        def build(meshes):
            # A sphere and a box hull, a non-colliding hull, and a body whose two variants hold
            # different convex hulls.
            builder = newton.ModelBuilder()
            builder.add_shape_convex_hull(body=-1, mesh=meshes["sphere"])
            builder.add_shape_convex_hull(body=-1, mesh=meshes["box"])
            visual_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
            builder.add_shape_convex_hull(body=-1, mesh=meshes["visual"], cfg=visual_cfg)
            variants = []
            for name in ("a", "b"):
                variant = newton.ModelBuilder()
                variant.add_shape_convex_hull(variant.add_body(), mesh=meshes[name])
                variants.append(variant)
            builder.add_body_variants(builder.add_body(), variants)
            return builder

        def support_arrays(model):
            return (
                model._shape_support_data.numpy(),
                model._convex_support_lut.numpy(),
                model._convex_support_vertex_offsets.numpy(),
                model._convex_support_neighbors.numpy(),
            )

        with patch.object(builder_module, "_convex_hull_adjacency", wraps=_convex_hull_adjacency) as hull:
            expected = support_arrays(build(make_meshes()).finalize(device="cpu"))
            finalize_calls = hull.call_count

        meshes = make_meshes()
        builder = build(meshes)
        with patch.object(builder_module, "_convex_hull_adjacency", wraps=_convex_hull_adjacency) as hull:
            builder.precompute_convex_support()
            self.assertEqual(hull.call_count, finalize_calls)  # The same work finalize would do.
            builder.precompute_convex_support()
            self.assertEqual(hull.call_count, finalize_calls)
        for name in ("sphere", "box", "a", "b"):
            self.assertIsNotNone(meshes[name]._convex_support_data, name)
        self.assertIsNone(meshes["visual"]._convex_support_data)  # Non-colliding hulls get no tables.

        restored = pickle.loads(pickle.dumps(meshes))
        with patch.object(builder_module, "_convex_hull_adjacency", wraps=_convex_hull_adjacency) as hull:
            actual = support_arrays(build(restored).finalize(device="cpu"))
            self.assertEqual(hull.call_count, 0)
        for actual_array, expected_array in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_array, expected_array)

    def test_pipeline_specializes_support_map_for_available_acceleration(self):
        """Specialize support mapping only when acceleration data exists."""

        def create_pipeline(num_latitudes, num_longitudes):
            builder = newton.ModelBuilder()
            mesh = newton.Mesh.create_sphere(
                0.5,
                num_latitudes=num_latitudes,
                num_longitudes=num_longitudes,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
            builder.add_shape_convex_hull(body=-1, mesh=mesh)
            model = builder.finalize(device="cpu")
            return newton.CollisionPipeline(model, broad_phase="explicit")

        small_pipeline = create_pipeline(8, 16)
        accelerated_pipeline = create_pipeline(24, 48)

        self.assertFalse(small_pipeline.narrow_phase.convex_support_acceleration)
        self.assertTrue(accelerated_pipeline.narrow_phase.convex_support_acceleration)

    def test_mesh_triangle_contacts_use_convex_support_acceleration(self):
        """Generate mesh-triangle contacts with accelerated convex support."""
        builder = newton.ModelBuilder()
        builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.5, compute_inertia=False))
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.75)))
        convex = newton.Mesh.create_sphere(
            0.5,
            num_latitudes=24,
            num_longitudes=48,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        builder.add_shape_convex_hull(body=body, mesh=convex)
        model = builder.finalize()
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                pipeline = newton.CollisionPipeline(
                    model,
                    broad_phase="explicit",
                    reduce_contacts=reduce_contacts,
                )
                contacts = pipeline.contacts()

                self.assertTrue(pipeline.narrow_phase.convex_support_acceleration)
                pipeline.collide(model.state(), contacts)
                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


if __name__ == "__main__":
    unittest.main()
