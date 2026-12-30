# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Authored geometry checks run without creating a simulation or changing USD."""

import unittest

import newton.usd
from newton.tests.unittest_utils import requires


@requires("pxr.Usd")
class TestUsdDeformableValidation(unittest.TestCase):
    def setUp(self):
        from pxr import Usd

        self.stage = Usd.Stage.CreateInMemory()

    def test_cloth_connectivity(self):
        """Check oriented, manifold triangle adjacency without authoring any layer changes."""
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh.Define(self.stage, "/Shirt")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, -1, 0)])
        counts = mesh.CreateFaceVertexCountsAttr([3, 3])
        faces = mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 2, 1, 3])
        prim = mesh.GetPrim()
        before = self.stage.GetRootLayer().ExportToString()
        newton.usd.validate_cloth_mesh(prim)
        self.assertEqual(before, self.stage.GetRootLayer().ExportToString())
        for second, message in [([1, 2, 3], "winding"), ([2, 1, 0], "duplicate"), ([0, 1, 5], "index")]:
            with self.subTest(second=second):
                faces.Set([0, 1, 2, *second])
                with self.assertRaisesRegex(ValueError, "/Shirt.*" + message):
                    newton.usd.validate_cloth_mesh(prim)
        counts.Set([3, 3, 3])
        faces.Set([0, 1, 2, 1, 0, 4, 1, 0, 3])
        with self.assertRaisesRegex(ValueError, "non-manifold"):
            newton.usd.validate_cloth_mesh(prim)

    def test_shared_rest_topology(self):
        """Reject malformed rest indices and collapsed rest triangles on a valid live mesh."""
        from pxr import Sdf, UsdGeom

        mesh = UsdGeom.Mesh.Define(self.stage, "/Cloth")
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        prim = mesh.GetPrim()
        rest = prim.CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray)
        rest.Set(points)
        name = "physics:restTriVertexIndices"
        prim.CreateAttribute(name, Sdf.ValueTypeNames.FloatArray).Set([0, 1, 2])
        with self.assertRaisesRegex(ValueError, "/Cloth.*restTriVertexIndices"):
            newton.usd.validate_cloth_mesh(prim)
        prim.RemoveProperty(name)
        indices = prim.CreateAttribute(name, Sdf.ValueTypeNames.Int3Array)
        indices.Set([(0, 2, 1)])
        with self.assertRaisesRegex(ValueError, "/Cloth.*restTriVertexIndices"):
            newton.usd.validate_cloth_mesh(prim)
        indices.Set([(0, 1, 2)])
        newton.usd.validate_cloth_mesh(prim)
        rest.Set([*points[:2], (2, 0, 0)])
        with self.assertRaisesRegex(ValueError, "/Cloth.*restShapePoints.*degenerate"):
            newton.usd.validate_cloth_mesh(prim)

    def test_independent_cable_strands(self):
        """Check cable partitions and rest tangents independently for each strand."""
        from pxr import Sdf, UsdGeom

        curves = UsdGeom.BasisCurves.Define(self.stage, "/Lead")
        curves.CreateTypeAttr("linear")
        curves.CreateWrapAttr("nonperiodic")
        points = [(0, 0, 0), (1, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0)]
        curves.CreatePointsAttr(points)
        counts = curves.CreateCurveVertexCountsAttr([2, 3])
        prim = curves.GetPrim()
        newton.usd.validate_cable_curves(prim)
        counts.Set([5])
        with self.assertRaisesRegex(ValueError, "/Lead.*segment 1"):
            newton.usd.validate_cable_curves(prim)
        counts.Set([2, 2])
        with self.assertRaisesRegex(ValueError, "curveVertexCounts"):
            newton.usd.validate_cable_curves(prim)
        counts.Set([2, 3])
        rest = prim.CreateAttribute("physics:restShapePoints", Sdf.ValueTypeNames.Point3fArray)
        rest.Set([*points[:-1], (1, 0, 0)])
        with self.assertRaisesRegex(ValueError, "restShapePoints.*reversal"):
            newton.usd.validate_cable_curves(prim)

    def test_periodic_cable_seam(self):
        """Check the closing segment and the bend across a periodic strand's seam."""
        from pxr import UsdGeom

        curves = UsdGeom.BasisCurves.Define(self.stage, "/Loop")
        curves.CreateTypeAttr("linear")
        curves.CreateWrapAttr("periodic")
        curves.CreateCurveVertexCountsAttr([4])
        start = [(0, 0, 0), (1, 0, 0), (1, 1, 0)]
        points = curves.CreatePointsAttr([*start, (0, 1, 0)])
        prim = curves.GetPrim()
        newton.usd.validate_cable_curves(prim)
        for end, message in [((0, 0, 0), "segment 3"), ((0, 1e-9, 0), "segment 3"), ((2, 0, 0), "reversal")]:
            with self.subTest(end=end):
                points.Set([*start, end])
                with self.assertRaisesRegex(ValueError, "/Loop.*" + message):
                    newton.usd.validate_cable_curves(prim)

    def test_volume_shared_faces_and_orientation(self):
        """Check face winding and volume sign under authored handedness and reflection."""
        from pxr import UsdGeom

        mesh = UsdGeom.TetMesh.Define(self.stage, "/Pad")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1), (0, 0, 2)])
        cells = mesh.CreateTetVertexIndicesAttr([(0, 1, 2, 3), (0, 2, 1, 4)])
        prim = mesh.GetPrim()
        newton.usd.validate_tetmesh(prim)
        cells.Set([(0, 1, 2, 3), (0, 1, 2, 5)])
        with self.assertRaisesRegex(ValueError, "/Pad.*winding"):
            newton.usd.validate_tetmesh(prim)
        cells.Set([(0, 2, 1, 3)])
        with self.assertRaisesRegex(ValueError, "inverted"):
            newton.usd.validate_tetmesh(prim)
        mesh.CreateOrientationAttr("leftHanded")
        newton.usd.validate_tetmesh(prim)
        UsdGeom.Xformable(prim).AddScaleOp().Set((-1, 1, 1))
        newton.usd.validate_tetmesh(prim)


if __name__ == "__main__":
    unittest.main()
