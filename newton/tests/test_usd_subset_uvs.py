# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for UV primvar interpolation handling in USD material subset loading."""

import unittest

import numpy as np

from newton._src.usd._visuals import _UsdVisuals
from newton.tests.unittest_utils import assert_np_equal, requires


@requires("pxr.Usd")
class TestUsdSubsetUvs(unittest.TestCase):
    """Tests for _UsdVisuals.get_subset_uvs interpolation handling."""

    def test_constant_uv_broadcasts_to_subset_vertices(self):
        """Broadcast constant-interpolation UV primvars to every subset vertex."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.constant
        )
        st.Set([(0.25, 0.75)])

        uvs = _UsdVisuals(stage).get_subset_uvs(mesh.GetPrim(), np.array([0, 1, 2]), expected_count=3)
        self.assertIsNotNone(uvs)
        self.assertEqual(uvs.shape, (3, 2))
        assert_np_equal(uvs, np.tile(np.array([[0.25, 0.75]], dtype=np.float32), (3, 1)))

    def test_facevarying_uvs_are_not_indexed_as_vertex_uvs(self):
        """Skip faceVarying UV primvars instead of indexing corners by vertex indices."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0)])
        mesh.CreateFaceVertexCountsAttr([3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 1, 2, 3, 1, 4, 2])
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set([(0.0, 0.0), (1.0, 0.0), (0.5, 0.5)])
        st.SetIndices([0, 1, 2, 2, 1, 0, 0, 2, 1])

        # 5 vertices vs 9 face-varying indices: must not return scrambled corner entries.
        uvs = _UsdVisuals(stage).get_subset_uvs(mesh.GetPrim(), np.array([0, 1, 2, 3, 4]), expected_count=5)
        self.assertIsNone(uvs)

    def test_nonindexed_facevarying_does_not_raise_and_falls_back_to_vertex_uv(self):
        """Avoid IndexError on faceVarying UVs and still resolve a valid vertex-interpolated UV set."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr([(float(i), 0, 0) for i in range(8)])
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5])
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        st.Set([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 1.0), (1.0, 1.0)])
        uv2 = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        uv2.Set([(float(i) / 8.0, 0.5) for i in range(8)])

        # Vertex indices extend past the 6 faceVarying UV entries.
        used = np.array([0, 5, 7], dtype=np.int32)
        uvs = _UsdVisuals(stage).get_subset_uvs(mesh.GetPrim(), used, expected_count=3)
        self.assertIsNotNone(uvs)
        assert_np_equal(
            uvs,
            np.array([[0.0, 0.5], [5.0 / 8.0, 0.5], [7.0 / 8.0, 0.5]], dtype=np.float32),
        )

    def test_vertex_indexed_uv_still_resolves(self):
        """Keep vertex-interpolated indexed UV primvars working."""
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st.Set([(0.0, 0.0), (1.0, 1.0)])
        st.SetIndices([0, 1, 1, 0])

        uvs = _UsdVisuals(stage).get_subset_uvs(mesh.GetPrim(), np.array([0, 2, 3]), expected_count=3)
        self.assertIsNotNone(uvs)
        assert_np_equal(uvs, np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]], dtype=np.float32))

    def test_indexed_uv_bounds_validation_and_fallback(self):
        """Reject negative, out-of-range, or empty UV primvar indices and fall back cleanly."""
        from pxr import Sdf, Usd, UsdGeom

        used = np.array([0, 1, 2], dtype=np.int32)

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        st_neg = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st_neg.Set([(0.0, 0.0), (1.0, 1.0)])
        st_neg.SetIndices([-1, 0, 1])
        st_fallback = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st_fallback.Set([(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)])

        uvs = _UsdVisuals(stage).get_subset_uvs(mesh.GetPrim(), used, expected_count=3)
        self.assertIsNotNone(uvs)
        assert_np_equal(uvs, np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32))

        stage_oob = Usd.Stage.CreateInMemory()
        mesh_oob = UsdGeom.Mesh.Define(stage_oob, "/Mesh")
        mesh_oob.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        st_oob = UsdGeom.PrimvarsAPI(mesh_oob.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st_oob.Set([(0.0, 0.0), (1.0, 1.0)])
        st_oob.SetIndices([0, 1, 5])
        self.assertIsNone(_UsdVisuals(stage_oob).get_subset_uvs(mesh_oob.GetPrim(), used, expected_count=3))

        stage_empty = Usd.Stage.CreateInMemory()
        mesh_empty = UsdGeom.Mesh.Define(stage_empty, "/Mesh")
        mesh_empty.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        st_empty = UsdGeom.PrimvarsAPI(mesh_empty.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st_empty.Set([(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)])
        st_empty.SetIndices([])
        st_empty_fallback = UsdGeom.PrimvarsAPI(mesh_empty.GetPrim()).CreatePrimvar(
            "st1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        st_empty_fallback.Set([(0.2, 0.3), (0.4, 0.5), (0.6, 0.7)])
        uvs_empty = _UsdVisuals(stage_empty).get_subset_uvs(mesh_empty.GetPrim(), used, expected_count=3)
        self.assertIsNotNone(uvs_empty)
        assert_np_equal(uvs_empty, np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]], dtype=np.float32))

    def test_flat_shaded_constant_uv_subset_import(self):
        """Import material subsets on a flat-shaded mesh with a constant UV primvar."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.constant
        )
        st.Set([(0.25, 0.75)])

        mat = UsdShade.Material.Define(stage, "/Mat")
        shader = UsdShade.Shader.Define(stage, "/Mat/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        tex = UsdShade.Shader.Define(stage, "/Mat/DiffuseTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("albedo.png"))
        st_reader = UsdShade.Shader.Define(stage, "/Mat/PrimvarReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        subset = UsdGeom.Subset.Define(stage, "/Mesh/Subset0")
        subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
        subset.CreateIndicesAttr([0, 1])
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)

        submeshes = _UsdVisuals(stage).get_visual_material_subset_meshes(mesh.GetPrim())
        self.assertEqual(len(submeshes), 1)
        subset_path, submesh = submeshes[0]
        self.assertEqual(subset_path, "/Mesh/Subset0")
        self.assertEqual(len(submesh.vertices), 6)
        self.assertIsNotNone(submesh.uvs)
        assert_np_equal(submesh.uvs, np.tile(np.array([[0.25, 0.75]], dtype=np.float32), (6, 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
