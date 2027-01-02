# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for USD mesh extraction from stage, path, URL, and prim sources."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.usd
from newton.sensors import SensorCamera
from newton.tests.unittest_utils import (
    assert_np_equal,
    requires,
)


def _create_referenced_mesh_stage(tmpdir: str) -> Path:
    """Create a USD stage with a referenced translated triangle mesh."""
    from pxr import Gf, Usd, UsdGeom

    asset_path = Path(tmpdir) / "asset.usda"
    asset_stage = Usd.Stage.CreateNew(str(asset_path))
    mesh = UsdGeom.Mesh.Define(asset_stage, "/Asset/Triangle")
    UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 1.0, 0.0),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    asset_stage.GetRootLayer().Save()

    stage_path = Path(tmpdir) / "marker.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    marker = UsdGeom.Xform.Define(stage, "/Marker")
    marker.GetPrim().GetReferences().AddReference("./asset.usda", "/Asset")
    stage.GetRootLayer().Save()
    return stage_path


def _define_triangle_mesh(stage, path="/Triangle"):
    """Define a simple triangle mesh prim on a USD stage."""
    from pxr import Gf, UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 1.0, 0.0),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    return mesh


def _define_folded_mesh(stage, path="/Fold", scheme=None):
    """Define two perpendicular triangles sharing an edge."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 3, 1])
    if scheme is not None:
        mesh.CreateSubdivisionSchemeAttr(scheme)
    return mesh


@requires("pxr.Usd")
class TestUsdMeshHelpers(unittest.TestCase):
    """Tests for loading Newton meshes from USD source variants."""

    def test_get_mesh_accepts_usd_file_with_reference(self):
        """Load a mesh from a USD file containing a referenced asset."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = _create_referenced_mesh_stage(tmpdir)

            mesh = newton.usd.get_mesh(stage_path, root_path="/Marker", compute_inertia=False)

        self.assertIsInstance(mesh, newton.Mesh)
        assert_np_equal(
            mesh.vertices,
            np.array(
                [
                    [1.0, 2.0, 3.0],
                    [2.0, 2.0, 3.0],
                    [1.0, 3.0, 3.0],
                ],
                dtype=np.float32,
            ),
        )
        assert_np_equal(mesh.indices, np.array([0, 1, 2], dtype=np.int32))

    def test_get_mesh_accepts_usd_stage_handle(self):
        """Load a mesh from an already-open USD stage handle."""
        from pxr import Usd

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = _create_referenced_mesh_stage(tmpdir)
            stage = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadAll)

            mesh = newton.usd.get_mesh(stage, root_path="/Marker", compute_inertia=False)

        self.assertIsInstance(mesh, newton.Mesh)
        self.assertEqual(len(mesh.vertices), 3)
        self.assertEqual(len(mesh.indices), 3)

    def test_get_mesh_rejects_http_urls(self):
        """Reject cleartext HTTP USD asset URLs."""
        with self.assertRaisesRegex(ValueError, "HTTP USD URLs are not supported"):
            newton.usd.get_mesh("http://example.com/marker.usda", compute_inertia=False)

    def test_get_mesh_prim_source_keeps_authored_units(self):
        """Keep authored coordinates when loading a single mesh prim."""
        from pxr import Gf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
        mesh = UsdGeom.Mesh.Define(stage, "/Triangle")
        mesh.CreatePointsAttr(
            [
                Gf.Vec3f(0.0, 0.0, 0.0),
                Gf.Vec3f(100.0, 0.0, 0.0),
                Gf.Vec3f(0.0, 100.0, 0.0),
            ]
        )
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])

        result = newton.usd.get_mesh(mesh.GetPrim(), compute_inertia=False)

        assert_np_equal(result.vertices[1], np.array([100.0, 0.0, 0.0], dtype=np.float32))

    def test_get_mesh_accepts_legacy_prim_keyword(self):
        """Keep the deprecated ``prim=`` working, with a deprecation warning."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        mesh_prim = _define_triangle_mesh(stage).GetPrim()

        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, r"get_mesh\(prim=\.\.\.\) is deprecated"):
            mesh = newton.usd.get_mesh(prim=mesh_prim, compute_inertia=False)

        self.assertIsInstance(mesh, newton.Mesh)
        assert_np_equal(mesh.indices, np.array([0, 1, 2], dtype=np.int32))

    def test_get_mesh_canonicalizes_shading(self):
        """Represent sharp and smooth USD shading with ordinary vertex normals."""
        from pxr import Usd, UsdGeom

        for scheme in (None, "none", "bilinear", "catmullClark", "loop"):
            with self.subTest(scheme=scheme):
                stage = Usd.Stage.CreateInMemory()
                source = _define_folded_mesh(stage, scheme=scheme)
                mesh = newton.usd.get_mesh(source.GetPrim(), load_normals=True, compute_inertia=False)
                self.assertIsNotNone(mesh.normals)
                mapped, _, point_indices = newton.usd.get_mesh(
                    source.GetPrim(), load_normals=True, return_source_point_indices=True, compute_inertia=False
                )
                np.testing.assert_array_equal(mapped.vertices, mesh.vertices)
                np.testing.assert_array_equal(mapped.normals, mesh.normals)
                np.testing.assert_array_equal(point_indices[mesh.indices], [0, 1, 2, 0, 3, 1])
                corners = mesh.normals[mesh.indices].reshape(2, 3, 3)
                if scheme in (UsdGeom.Tokens.none, UsdGeom.Tokens.bilinear):
                    np.testing.assert_allclose(corners, np.repeat([[(0, 0, 1)], [(0, 1, 0)]], 3, axis=1))
                else:
                    np.testing.assert_allclose(corners[:, 0], np.tile([0, 2**-0.5, 2**-0.5], (2, 1)), atol=1e-6)
                np.testing.assert_array_equal(mesh.copy().normals, mesh.normals)

                geometry = newton.usd.get_mesh(source.GetPrim(), load_normals=False, compute_inertia=False)
                self.assertEqual(len(geometry.vertices), 4)
                self.assertIsNone(geometry.normals)

    def test_get_mesh_preserves_mixed_shading_when_merged(self):
        """Keep sharp and smooth components intact when merging USD meshes."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        sources = [
            _define_folded_mesh(stage, f"/mesh_{scheme}", scheme) for scheme in ("none", "bilinear", "catmullClark")
        ]
        sources[0].CreateNormalsAttr([(1, 0, 0)] * 4)
        sources[0].SetNormalsInterpolation("vertex")
        meshes = [newton.usd.get_mesh(source.GetPrim(), load_normals=True, compute_inertia=False) for source in sources]
        merged = newton.usd.get_mesh(stage, load_normals=True, compute_inertia=False)
        self.assertIsNotNone(merged.normals)
        np.testing.assert_allclose(
            merged.normals[merged.indices], np.concatenate([mesh.normals[mesh.indices] for mesh in meshes])
        )
        np.testing.assert_allclose(
            merged.vertices[merged.indices], np.concatenate([mesh.vertices[mesh.indices] for mesh in meshes])
        )

    def test_uniform_normals_honor_conversion_policy(self):
        """Honor both averaging policies and the requested splitting threshold."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        source = _define_folded_mesh(stage, scheme="none")
        source.CreateNormalsAttr([(0, 0, 1), (0, 1, 0)])
        source.SetNormalsInterpolation("uniform")
        for policy, threshold, vertices in (
            ("vertex_averaging", 0, 4),
            ("angle_weighted", 0, 4),
            ("vertex_splitting", 0, 6),
            ("vertex_splitting", 100, 4),
        ):
            with self.subTest(policy=policy, threshold=threshold):
                options = {
                    "load_normals": True,
                    "compute_inertia": False,
                    "face_varying_normal_conversion": policy,
                    "vertex_splitting_angle_threshold_deg": threshold,
                }
                mesh = newton.usd.get_mesh(source.GetPrim(), **options)
                self.assertEqual(len(mesh.vertices), vertices)
                mapped, _, point_indices = newton.usd.get_mesh(
                    source.GetPrim(), return_source_point_indices=True, **options
                )
                np.testing.assert_array_equal(mapped.vertices, mesh.vertices)
                np.testing.assert_array_equal(point_indices[mapped.indices], [0, 1, 2, 0, 3, 1])

    def test_sensor_renders_resolved_shading(self):
        """Render sharp and smooth imported normals through the camera sensor."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        source = _define_folded_mesh(stage)
        for scheme in ("none", "catmullClark"):
            with self.subTest(scheme=scheme), wp.ScopedDevice("cpu"):
                source.CreateSubdivisionSchemeAttr(scheme)
                mesh = newton.usd.get_mesh(source.GetPrim(), load_normals=True, compute_inertia=False)
                builder = newton.ModelBuilder()
                builder.add_shape_mesh(-1, mesh=mesh)
                model = builder.finalize(device="cpu")
                sensor = SensorCamera(model)
                transforms = wp.array([wp.transform(wp.vec3(0.25, 0.25, 2.0), wp.quat_identity())], dtype=wp.transformf)
                rays = SensorCamera.compute_camera_rays_pinhole(1, 1, fov=0.5)
                image = sensor.allocate_image_normal(1, 1, 1)
                sensor.update(model.state(), transforms, rays, normal_image=image)
                normal = image.numpy()[0, 0, 0]
                if scheme == "none":
                    np.testing.assert_allclose(normal, [0, 0, 1], atol=1e-6)
                else:
                    expected = 0.75 * np.array([0, 2**-0.5, 2**-0.5]) + 0.25 * np.array([0, 0, 1])
                    expected /= np.linalg.norm(expected)
                    np.testing.assert_allclose(normal, expected, atol=1e-6)

    def test_generated_normals_preserve_uv_seams(self):
        """Generate shading before UV expansion and keep corner UVs aligned."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        source = _define_folded_mesh(stage)
        corner_uvs = np.array([(0, 0), (1, 0), (0, 1), (0.2, 0), (0.2, 1), (1, 0)], dtype=np.float32)
        UsdGeom.PrimvarsAPI(source).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(
            corner_uvs
        )
        for scheme in ("none", "catmullClark"):
            source.CreateSubdivisionSchemeAttr(scheme)
            for preserve in (False, True):
                with self.subTest(scheme=scheme, preserve=preserve):
                    mesh, uv_indices, point_indices = newton.usd.get_mesh(
                        source.GetPrim(),
                        load_normals=True,
                        load_uvs=True,
                        preserve_facevarying_uvs=preserve,
                        return_uv_indices=True,
                        return_source_point_indices=True,
                        compute_inertia=False,
                    )
                    np.testing.assert_allclose(mesh.uvs[uv_indices], corner_uvs)
                    np.testing.assert_array_equal(point_indices[mesh.indices], [0, 1, 2, 0, 3, 1])
                    # Requesting the mapping must not change the released (mesh, uv_indices) result.
                    plain_mesh, plain_uv_indices = newton.usd.get_mesh(
                        source.GetPrim(),
                        load_normals=True,
                        load_uvs=True,
                        preserve_facevarying_uvs=preserve,
                        return_uv_indices=True,
                        compute_inertia=False,
                    )
                    np.testing.assert_array_equal(plain_uv_indices, uv_indices)
                    np.testing.assert_array_equal(plain_mesh.vertices, mesh.vertices)
                    if scheme == "catmullClark":
                        np.testing.assert_allclose(
                            mesh.normals[mesh.indices[[0, 3]]], np.tile([0, 2**-0.5, 2**-0.5], (2, 1)), atol=1e-6
                        )

    def test_mesh_create_from_usd_accepts_legacy_prim_keyword(self):
        """Keep the deprecated ``Mesh.create_from_usd(prim=...)`` working, with a deprecation warning."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        mesh_prim = _define_triangle_mesh(stage).GetPrim()

        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, r"create_from_usd\(prim=\.\.\.\) is deprecated"):
            mesh = newton.Mesh.create_from_usd(prim=mesh_prim, compute_inertia=False)

        self.assertIsInstance(mesh, newton.Mesh)
        assert_np_equal(mesh.vertices[1], np.array([1.0, 0.0, 0.0], dtype=np.float32))

    def test_get_mesh_rejects_source_and_legacy_prim_keyword(self):
        """Reject ambiguous calls that provide both source names."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        mesh_prim = _define_triangle_mesh(stage).GetPrim()

        with self.assertRaisesRegex(TypeError, "received both 'source' and legacy 'prim'"):
            newton.usd.get_mesh(mesh_prim, prim=mesh_prim, compute_inertia=False)

    def test_mesh_create_from_usd_rejects_source_and_legacy_prim_keyword(self):
        """Reject ambiguous factory calls that provide both source names."""
        from pxr import Usd

        stage = Usd.Stage.CreateInMemory()
        mesh_prim = _define_triangle_mesh(stage).GetPrim()

        with self.assertRaisesRegex(TypeError, "received both 'source' and legacy 'prim'"):
            newton.Mesh.create_from_usd(mesh_prim, prim=mesh_prim, compute_inertia=False)

    def test_get_mesh_merges_multiple_mesh_prims(self):
        """Merge multiple mesh prims under a selected root."""
        from pxr import Gf, Usd, UsdGeom

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = Path(tmpdir) / "multi.usda"
            stage = Usd.Stage.CreateNew(str(stage_path))
            UsdGeom.Xform.Define(stage, "/Root")
            for name, tx in (("A", 0.0), ("B", 2.0)):
                mesh = UsdGeom.Mesh.Define(stage, f"/Root/{name}")
                UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(tx, 0.0, 0.0))
                mesh.CreatePointsAttr(
                    [
                        Gf.Vec3f(0.0, 0.0, 0.0),
                        Gf.Vec3f(1.0, 0.0, 0.0),
                        Gf.Vec3f(0.0, 1.0, 0.0),
                    ]
                )
                mesh.CreateFaceVertexCountsAttr([3])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            stage.GetRootLayer().Save()

            mesh = newton.usd.get_mesh(stage_path, root_path="/Root", compute_inertia=False)

        self.assertEqual(len(mesh.vertices), 6)
        assert_np_equal(mesh.indices, np.array([0, 1, 2, 3, 4, 5], dtype=np.int32))
        assert_np_equal(mesh.vertices[3:], np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]]))

    def test_get_mesh_requires_default_geometry(self):
        """Reject points or face topology authored only at an animation sample."""
        from pxr import Usd

        for attribute in ("points", "faceVertexIndices", "faceVertexCounts"):
            with self.subTest(attribute=attribute):
                stage = Usd.Stage.CreateInMemory()
                mesh = _define_triangle_mesh(stage)
                attr = mesh.GetPrim().GetAttribute(attribute)
                values = attr.Get()
                attr.Clear()
                attr.Set(values, Usd.TimeCode(1.0))
                with self.assertRaisesRegex(ValueError, "default-time points"):
                    newton.usd.get_mesh(mesh.GetPrim(), compute_inertia=False)

    def test_get_mesh_rejects_per_prim_indices_for_merged_sources(self):
        """Reject per-prim index and UV-preservation options when loading merged geometry."""
        from pxr import Usd

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = _create_referenced_mesh_stage(tmpdir)

            with self.assertRaisesRegex(ValueError, "preserve_facevarying_uvs is not supported"):
                newton.usd.get_mesh(
                    stage_path,
                    root_path="/Marker",
                    preserve_facevarying_uvs=True,
                    compute_inertia=False,
                )
            stage = Usd.Stage.Open(str(stage_path))
            for source in (stage_path, stage, stage.GetPrimAtPath("/Marker")):
                for option in ("return_uv_indices", "return_source_point_indices"):
                    with self.subTest(source=type(source).__name__, option=option):
                        with self.assertRaisesRegex(ValueError, f"{option} is only supported"):
                            newton.usd.get_mesh(source, **{option: True}, compute_inertia=False)

    def test_source_point_indices_follow_triangulated_corners(self):
        """Retain source point IDs through triangulation, winding, and UV splits."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        source = UsdGeom.Mesh.Define(stage, "/Quad")
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (9, 9, 9)]
        source.CreatePointsAttr(points)
        source.CreateFaceVertexCountsAttr([4])
        source.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
        UsdGeom.PrimvarsAPI(source).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(uvs)
        for orientation, corners in (("rightHanded", [0, 1, 2, 0, 2, 3]), ("leftHanded", [2, 1, 0, 3, 2, 0])):
            source.CreateOrientationAttr(orientation)
            for load_uvs in (False, True):
                for return_uv_indices in (False, True):
                    with self.subTest(orientation=orientation, load_uvs=load_uvs, return_uv_indices=return_uv_indices):
                        mesh, uv_indices, point_indices = newton.usd.get_mesh(
                            source.GetPrim(),
                            load_uvs=load_uvs,
                            return_uv_indices=return_uv_indices,
                            return_source_point_indices=True,
                            compute_inertia=False,
                        )
                        self.assertEqual(point_indices.dtype, np.dtype(np.int32))
                        np.testing.assert_array_equal(point_indices[mesh.indices], corners)
                        np.testing.assert_array_equal(mesh.vertices, np.asarray(points)[point_indices])
                        if load_uvs and return_uv_indices:
                            np.testing.assert_array_equal(mesh.uvs[uv_indices], np.asarray(uvs)[corners])
                        else:
                            self.assertIsNone(uv_indices)
                        if not load_uvs:
                            # No split: the identity map without the point no face references.
                            np.testing.assert_array_equal(point_indices, [0, 1, 2, 3])

        mesh, uv_indices, point_indices = newton.usd.get_mesh(
            source.GetPrim(), return_uv_indices=True, return_source_point_indices=True, compute_inertia=False
        )
        self.assertIsNone(uv_indices)
        np.testing.assert_array_equal(point_indices, [0, 1, 2, 3])
        mesh, uv_indices = newton.usd.get_mesh(source.GetPrim(), return_uv_indices=True, compute_inertia=False)
        self.assertIsNone(uv_indices)
        np.testing.assert_array_equal(mesh.indices, [2, 1, 0, 3, 2, 0])

    def test_get_mesh_drops_points_no_face_references(self):
        """Drop points no face references with their per-point data, but keep a face-less point cloud."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        source = UsdGeom.Mesh.Define(stage, "/Quad")
        points = np.array([(0, 0, 0), (9, 9, 9), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=np.float32)
        normals = np.array([(0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, -1), (0, -1, 0)], dtype=np.float32)
        uvs = np.array([(0, 0), (0.5, 0.5), (1, 0), (1, 1), (0, 1)], dtype=np.float32)
        source.CreatePointsAttr(points)
        source.CreateFaceVertexCountsAttr([4])
        source.CreateFaceVertexIndicesAttr([0, 2, 3, 4])
        source.CreateNormalsAttr(normals)
        source.SetNormalsInterpolation("vertex")
        UsdGeom.PrimvarsAPI(source).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(uvs)

        mesh, uv_indices, point_indices = newton.usd.get_mesh(
            source.GetPrim(),
            load_normals=True,
            load_uvs=True,
            return_uv_indices=True,
            return_source_point_indices=True,
        )

        used = [0, 2, 3, 4]
        np.testing.assert_array_equal(point_indices, used)
        np.testing.assert_array_equal(mesh.vertices, points[used])
        np.testing.assert_array_equal(mesh.indices, [0, 1, 2, 0, 2, 3])
        np.testing.assert_array_equal(mesh.normals, normals[used])
        np.testing.assert_array_equal(mesh.uvs, uvs[used])
        np.testing.assert_array_equal(uv_indices, mesh.indices)

        source.GetFaceVertexIndicesAttr().Set([0, 2, 3, -1])
        with self.assertRaisesRegex(ValueError, "negative index -1"):
            newton.usd.get_mesh(source.GetPrim(), compute_inertia=False)

        source.GetFaceVertexCountsAttr().Set([])
        source.GetFaceVertexIndicesAttr().Set([])
        mesh = newton.usd.get_mesh(source.GetPrim(), compute_inertia=False)
        np.testing.assert_array_equal(mesh.vertices, points)

    def test_get_mesh_applies_root_relative_transform_and_stage_units(self):
        """Apply root-relative transforms and authored stage units."""
        from pxr import Gf, Usd, UsdGeom

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = Path(tmpdir) / "units.usda"
            stage = Usd.Stage.CreateNew(str(stage_path))
            UsdGeom.SetStageMetersPerUnit(stage, 0.01)
            root = UsdGeom.Xform.Define(stage, "/Root")
            root.AddTranslateOp().Set(Gf.Vec3d(1000.0, 0.0, 0.0))
            mesh = UsdGeom.Mesh.Define(stage, "/Root/Triangle")
            UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(100.0, 0.0, 0.0))
            mesh.CreatePointsAttr(
                [
                    Gf.Vec3f(0.0, 0.0, 0.0),
                    Gf.Vec3f(100.0, 0.0, 0.0),
                    Gf.Vec3f(0.0, 100.0, 0.0),
                ]
            )
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            stage.GetRootLayer().Save()

            mesh = newton.usd.get_mesh(stage_path, root_path="/Root", compute_inertia=False)

        assert_np_equal(
            mesh.vertices,
            np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32),
        )

    def test_get_mesh_flips_winding_for_negative_scale(self):
        """Flip triangle winding when a merged transform mirrors handedness."""
        from pxr import Gf, Usd, UsdGeom

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = Path(tmpdir) / "mirror.usda"
            stage = Usd.Stage.CreateNew(str(stage_path))
            UsdGeom.Xform.Define(stage, "/Root")
            mesh = UsdGeom.Mesh.Define(stage, "/Root/Triangle")
            UsdGeom.Xformable(mesh.GetPrim()).AddScaleOp().Set(Gf.Vec3d(-1.0, 1.0, 1.0))
            mesh.CreatePointsAttr(
                [
                    Gf.Vec3f(0.0, 0.0, 0.0),
                    Gf.Vec3f(1.0, 0.0, 0.0),
                    Gf.Vec3f(0.0, 1.0, 0.0),
                ]
            )
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            stage.GetRootLayer().Save()

            mesh = newton.usd.get_mesh(stage_path, root_path="/Root", compute_inertia=False)

        assert_np_equal(mesh.indices, np.array([0, 2, 1], dtype=np.int32))
        assert_np_equal(mesh.vertices[1], np.array([-1.0, 0.0, 0.0], dtype=np.float32))

    def test_get_mesh_transforms_normals_with_rotation(self):
        """Transform authored normals with the same row-vector convention as points."""
        from pxr import Gf, Usd, UsdGeom

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = Path(tmpdir) / "normals.usda"
            stage = Usd.Stage.CreateNew(str(stage_path))
            UsdGeom.Xform.Define(stage, "/Root")
            mesh = UsdGeom.Mesh.Define(stage, "/Root/Triangle")
            UsdGeom.Xformable(mesh.GetPrim()).AddRotateZOp().Set(90.0)
            mesh.CreatePointsAttr(
                [
                    Gf.Vec3f(0.0, 0.0, 0.0),
                    Gf.Vec3f(1.0, 0.0, 0.0),
                    Gf.Vec3f(0.0, 1.0, 0.0),
                ]
            )
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            mesh.CreateNormalsAttr([Gf.Vec3f(1.0, 0.0, 0.0)] * 3)
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            stage.GetRootLayer().Save()

            mesh = newton.usd.get_mesh(stage_path, root_path="/Root", load_normals=True, compute_inertia=False)

        self.assertIsNotNone(mesh.normals)
        np.testing.assert_allclose(mesh.normals[0], np.array([0.0, 1.0, 0.0], dtype=np.float32), atol=1e-6)


def _scalar_cluster_split_groups(
    split_groups,
    starts,
    group_sizes,
    group_vertices,
    order,
    grouped_dirs,
    grouped_uvs,
    provisional_of_corner,
    *,
    first_id,
    cos_thresh,
):
    """Cluster each split vertex group with the original one-corner-at-a-time loop."""
    next_id = first_id
    split_creation, split_vertices, split_dir_sums, split_uvs = [], [], [], []
    for group in split_groups:
        begin = int(starts[group])
        end = begin + int(group_sizes[group])
        source_vertex = int(group_vertices[group])
        clusters = []
        for corner in range(begin, end):
            dir_x, dir_y, dir_z = (float(value) for value in grouped_dirs[corner])
            corner_uv = None if grouped_uvs is None else tuple(grouped_uvs[corner].tolist())
            for cluster in clusters:
                sum_x, sum_y, sum_z = cluster[0], cluster[1], cluster[2]
                scale = max(math.sqrt(sum_x * sum_x + sum_y * sum_y + sum_z * sum_z), 1e-30)
                if (sum_x * dir_x + sum_y * dir_y + sum_z * dir_z) / scale < cos_thresh:
                    continue
                if corner_uv is not None and cluster[3] != corner_uv:
                    continue
                cluster[0] = sum_x + dir_x
                cluster[1] = sum_y + dir_y
                cluster[2] = sum_z + dir_z
                provisional_of_corner[corner] = cluster[4]
                break
            else:
                clusters.append([dir_x, dir_y, dir_z, corner_uv, next_id])
                provisional_of_corner[corner] = next_id
                split_creation.append(int(order[corner]))
                split_vertices.append(source_vertex)
                if corner_uv is not None:
                    split_uvs.append(corner_uv)
                next_id += 1
        split_dir_sums.extend((cluster[0], cluster[1], cluster[2]) for cluster in clusters)
    uvs = None
    if grouped_uvs is not None:
        uvs = np.asarray(split_uvs, dtype=grouped_uvs.dtype).reshape(-1, grouped_uvs.shape[1])
    return (
        np.asarray(split_creation, dtype=np.int64),
        np.asarray(split_vertices, dtype=np.int64),
        np.asarray(split_dir_sums, dtype=np.float64).reshape(-1, 3),
        uvs,
    )


class TestSplitCornersIntoVertices(unittest.TestCase):
    """Batched clustering of split vertices must reproduce the sequential greedy loop exactly."""

    def test_matches_sequential_greedy_clustering(self):
        """Reproduce the sequential greedy loop bit for bit on fuzzed corner sets."""
        from newton._src.usd import _mesh_loading  # noqa: PLC0415

        rng = np.random.default_rng(11)
        for case in range(400):
            # Few vertices give high-valence groups that need many clustering rounds.
            vertex_count = int(rng.integers(1, 4 if case % 3 == 0 else 40))
            corner_count = int(rng.integers(1, 200))
            indices = rng.integers(0, vertex_count, corner_count).astype(np.int32 if case % 2 else np.int64)
            points = rng.normal(size=(vertex_count, 3)).astype(np.float32)
            base = rng.normal(size=(int(rng.integers(1, 6)), 3))
            noise = rng.choice([0.0, 1.0e-7, 0.05, 0.5])
            dirs = base[rng.integers(0, len(base), corner_count)] + rng.normal(scale=noise, size=(corner_count, 3))
            dirs = (dirs / np.linalg.norm(dirs, axis=1, keepdims=True)).astype(np.float32 if case % 4 else np.float64)
            uvs = None
            if case % 5 != 0:
                uvs = rng.integers(0, 3, size=(corner_count, int(rng.integers(1, 3)))).astype(np.float32) * 0.5
                uvs[rng.random(corner_count) < 0.2, 0] = -0.0
            if case % 7 == 0:
                dirs[rng.random(corner_count) < 0.1] = np.nan
                if uvs is not None:
                    uvs[rng.random(corner_count) < 0.1, 0] = np.nan
            threshold = float(rng.choice([0.0, 30.0, 45.0, 90.0, 180.0, rng.uniform(0.0, 180.0)]))

            with mock.patch.object(_mesh_loading, "_cluster_split_groups", _scalar_cluster_split_groups):
                expected = _mesh_loading._split_corners_into_vertices(points, indices, dirs, uvs, threshold)
            # Vary the batch budget and the sequential-tail cutoff so groups run across many
            # batches, entirely in lockstep rounds, entirely one corner at a time, or both.
            slots = 8 if case % 2 else _mesh_loading._CLUSTER_CHUNK_SLOTS
            sequential_groups = (0, 2, _mesh_loading._CLUSTER_SEQUENTIAL_GROUPS, 1 << 30)[(case // 2) % 4]
            with (
                mock.patch.object(_mesh_loading, "_CLUSTER_CHUNK_SLOTS", slots),
                mock.patch.object(_mesh_loading, "_CLUSTER_SEQUENTIAL_GROUPS", sequential_groups),
            ):
                actual = _mesh_loading._split_corners_into_vertices(points, indices, dirs, uvs, threshold)
            for name, want, got in zip(
                ("points", "indices", "normals", "uvs", "sources"), expected, actual, strict=True
            ):
                with self.subTest(case=case, output=name):
                    if want is None:
                        self.assertIsNone(got)
                        continue
                    self.assertEqual(got.dtype, want.dtype)
                    np.testing.assert_array_equal(got, want)


@requires("pxr.Usd")
class TestUsdConstantUvsAndOpacity(unittest.TestCase):
    """Tests for constant-interpolation UV primvars and merged-source opacity."""

    def test_constant_uv_primvar_broadcasts_to_vertices(self):
        """Expand constant-interpolation UV primvars to per-vertex UVs across normal modes."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh_prim = _define_folded_mesh(stage, "/Quad")
        primvars = UsdGeom.PrimvarsAPI(mesh_prim.GetPrim())
        st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.constant)
        st.Set([(0.25, 0.75)])

        mesh_no_normals = newton.usd.get_mesh(
            mesh_prim.GetPrim(), load_uvs=True, load_normals=False, compute_inertia=False
        )
        self.assertIsNotNone(mesh_no_normals.uvs)
        self.assertEqual(mesh_no_normals.uvs.shape, (len(mesh_no_normals.vertices), 2))
        assert_np_equal(mesh_no_normals.uvs, np.tile(np.array([[0.25, 0.75]], dtype=np.float32), (4, 1)))

        mesh_prim.GetNormalsAttr().Set(
            [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        )
        mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh_with_split = newton.usd.get_mesh(
            mesh_prim.GetPrim(), load_uvs=True, load_normals=True, compute_inertia=False
        )
        self.assertIsNotNone(mesh_with_split.uvs)
        self.assertEqual(mesh_with_split.uvs.shape, (len(mesh_with_split.vertices), 2))
        assert_np_equal(
            mesh_with_split.uvs,
            np.tile(np.array([[0.25, 0.75]], dtype=np.float32), (len(mesh_with_split.vertices), 1)),
        )

        # Invalid constant UV primvars with more than one value must raise ValueError.
        st.Set([(0.25, 0.75), (0.5, 0.5)])
        with self.assertRaisesRegex(ValueError, "Length of constant UVs"):
            newton.usd.get_mesh(mesh_prim.GetPrim(), load_uvs=True, load_normals=False, compute_inertia=False)

        # Uniform-interpolation UV primvars expand to one UV per face corner.
        st.SetInterpolation(UsdGeom.Tokens.uniform)
        st.Set([(0.1, 0.2), (0.8, 0.9)])
        mesh_uniform = newton.usd.get_mesh(
            mesh_prim.GetPrim(), load_uvs=True, load_normals=False, compute_inertia=False
        )
        self.assertIsNotNone(mesh_uniform.uvs)
        self.assertEqual(mesh_uniform.uvs.shape, (len(mesh_uniform.vertices), 2))
        assert_np_equal(
            mesh_uniform.uvs,
            np.array([[0.1, 0.2]] * 3 + [[0.8, 0.9]] * 3, dtype=np.float32),
        )

        # Invalid uniform UV primvars whose length does not match face count must raise ValueError.
        st.Set([(0.1, 0.2)])
        with self.assertRaisesRegex(ValueError, "Length of uniform UVs"):
            newton.usd.get_mesh(mesh_prim.GetPrim(), load_uvs=True, load_normals=False, compute_inertia=False)

    def test_get_mesh_from_source_preserves_opacity(self):
        """Preserve material opacity when loading a merged USD source."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Root")
        mesh_prim = _define_triangle_mesh(stage, "/Root/Triangle")
        material = UsdShade.Material.Define(stage, "/Root/Mat")
        shader = UsdShade.Shader.Define(stage, "/Root/Mat/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.35)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim()).Bind(material)

        direct = newton.usd.get_mesh(mesh_prim.GetPrim(), load_visual_materials=True, compute_inertia=False)
        merged = newton.usd.get_mesh(root.GetPrim(), load_visual_materials=True, compute_inertia=False)
        self.assertAlmostEqual(direct.opacity, 0.35, places=6)
        self.assertIsNotNone(merged.opacity)
        self.assertAlmostEqual(merged.opacity, 0.35, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
