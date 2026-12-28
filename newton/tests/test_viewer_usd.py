# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import inspect
import io
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.usd
from newton import NewtonWarning
from newton.tests.unittest_utils import has_module, requires
from newton.viewer import ViewerRTX, ViewerUSD

if has_module("pxr.Usd"):
    from pxr import Usd, UsdGeom, UsdShade


def _build_box_model() -> newton.Model:
    builder = newton.ModelBuilder()
    builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        label="b",
    )
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0)
    builder.add_shape(
        body=0,
        type=newton.GeoType.BOX,
        scale=wp.vec3(0.5, 0.5, 0.5),
        cfg=cfg,
    )
    return builder.finalize()


@requires("pxr.Usd")
class TestViewerUSD(unittest.TestCase):
    def _make_viewer(self):
        # Allocate a private work dir per test so the texture PNG and any
        # mkstemp siblings stay isolated from the system temp dir. Without
        # this, the .tmp check below is flaky on hosts where other tests or
        # processes also call mkstemp into the shared temp dir.
        work_dir = tempfile.mkdtemp(prefix="newton_test_viewer_usd_")
        self.addCleanup(lambda: shutil.rmtree(work_dir, ignore_errors=True))
        output_path = os.path.join(work_dir, "scene.usda")
        viewer = ViewerUSD(output_path=output_path, num_frames=1, points_as_spheres=False)
        self.addCleanup(lambda: viewer.close() if viewer.stage is not None else None)
        self.addCleanup(lambda: setattr(viewer, "output_path", ""))
        viewer._test_work_dir = work_dir
        return viewer

    def _logged_texture_path(self, viewer, mesh_name: str) -> str:
        prim = viewer.stage.GetPrimAtPath(viewer._get_path(mesh_name))
        material, _binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = UsdShade.Shader(material.GetPrim().GetChild("DiffuseTexture"))
        asset_path = shader.GetInput("file").Get()
        return asset_path.path if hasattr(asset_path, "path") else str(asset_path)

    def _get_bound_preview_surface(self, prim):
        material, _binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        self.assertTrue(material)
        shader = UsdShade.Shader(material.GetPrim().GetChild("PreviewSurface"))
        self.assertTrue(shader)
        return shader

    def test_close_collapses_only_constant_time_samples(self):
        """Save constant values as defaults while preserving animation and authored defaults."""
        from pxr import Sdf, Usd

        viewer = self._make_viewer()
        prim = viewer.stage.DefinePrim("/root/samples", "Xform")
        constant = prim.CreateAttribute("constant", Sdf.ValueTypeNames.Double)
        array = prim.CreateAttribute("array", Sdf.ValueTypeNames.FloatArray)
        animated = prim.CreateAttribute("animated", Sdf.ValueTypeNames.Double)
        default = prim.CreateAttribute("default", Sdf.ValueTypeNames.Double)
        blocked = prim.CreateAttribute("blocked", Sdf.ValueTypeNames.Double)
        blocked_default = prim.CreateAttribute("blockedDefault", Sdf.ValueTypeNames.Double)
        default.Set(9.0)
        blocked.Set(Sdf.ValueBlock(), 0)
        blocked_default.Set(Sdf.ValueBlock())
        for time in (0, 2):
            constant.Set(0.5, time)
            array.Set([1.0, 2.0], time)
            animated.Set(float(time), time)
            default.Set(1.0, time)

        copy = viewer.stage.DefinePrim("/root/copy")
        copy.GetReferences().AddInternalReference(prim.GetPath())
        for time in (0, 2):
            copy.GetAttribute("default").Set(3.0, time)
            copy.GetAttribute("blockedDefault").Set(4.0, time)
        asset_path = os.path.join(viewer._test_work_dir, "constant.usda")
        asset = Usd.Stage.CreateNew(asset_path)
        source = asset.DefinePrim("/source")
        source.CreateAttribute("value", Sdf.ValueTypeNames.Double).Set(2.0)
        source.CreateRelationship("dependency").AddTarget("/source")
        asset.GetRootLayer().Save()
        external = viewer.stage.DefinePrim("/root/external")
        external.GetReferences().AddReference(asset_path, "/source")
        for time in (0, 2):
            external.GetAttribute("value").Set(2.0, time)

        path = viewer.stage.GetRootLayer().identifier
        viewer.close()
        stage = Usd.Stage.Open(path)
        external_value = stage.GetAttributeAtPath("/root/external.value")
        self.assertEqual(external_value.Get(), 2.0)
        self.assertEqual(external_value.GetTimeSamples(), [])
        self.assertEqual(
            stage.GetPrimAtPath("/root/external").GetRelationship("dependency").GetTargets(),
            [Sdf.Path("/root/external")],
        )
        for name, value in (("constant", 0.5), ("array", [1.0, 2.0])):
            attr = stage.GetAttributeAtPath(f"/root/samples.{name}")
            self.assertEqual(attr.GetTimeSamples(), [])
            np.testing.assert_array_equal(attr.Get(), value)
            self.assertIsNone(stage.GetRootLayer().GetAttributeAtPath(f"/root/copy.{name}"))
        self.assertEqual(stage.GetAttributeAtPath("/root/samples.animated").GetTimeSamples(), [0.0, 2.0])
        self.assertEqual(stage.GetAttributeAtPath("/root/samples.animated").Get(1), 1.0)
        self.assertEqual(stage.GetAttributeAtPath("/root/samples.default").Get(), 9.0)
        self.assertEqual(stage.GetAttributeAtPath("/root/samples.default").Get(0), 1.0)
        self.assertEqual(stage.GetAttributeAtPath("/root/samples.blocked").GetTimeSamples(), [0.0])
        for name, authored, sampled in (("default", 9.0, 3.0), ("blockedDefault", None, 4.0)):
            attr = stage.GetAttributeAtPath(f"/root/copy.{name}")
            self.assertEqual(attr.Get(), authored)
            self.assertEqual(attr.Get(1), sampled)
            self.assertEqual(attr.GetTimeSamples(), [0.0, 2.0])

    def test_close_preserves_samples_overriding_spline(self):
        """Keep samples that would re-expose a spline if collapsed."""
        from pxr import Ts

        viewer = self._make_viewer()
        spline = Ts.Spline("double")
        for time, value in ((0.0, 2.0), (2.0, 5.0)):
            knot = Ts.Knot("double")
            knot.SetTime(time)
            knot.SetValue(value)
            knot.SetNextInterpolation(Ts.InterpLinear)
            spline.SetKnot(knot)

        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        radius = UsdGeom.Sphere.Get(viewer.stage, "/root/shape").GetRadiusAttr()
        radius.SetSpline(spline)
        for time in (0, 2):
            radius.Set(3.0, time)
        viewer.log_instances(
            "/copies", "/shape", wp.array([wp.transform_identity()], dtype=wp.transform), None, None, None
        )
        self.assertEqual([radius.Get(time) for time in (-1, 0, 1, 2, 3)], [3.0] * 5)
        default = radius.Get()

        # A default on a stronger spec can still override a weaker spline.
        weak = UsdGeom.Sphere.Define(viewer.stage, "/root/weak")
        weak.GetRadiusAttr().SetSpline(spline)
        copy = viewer.stage.DefinePrim("/root/copy")
        copy.GetReferences().AddInternalReference(weak.GetPath())
        for time in (0, 2):
            UsdGeom.Sphere(copy).GetRadiusAttr().Set(3.0, time)

        stage = self._save_stage(viewer)
        self.assertTrue(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())
        self.assertTrue(stage.GetRootLayer().GetAttributeAtPath("/root/shape/geom.radius").HasInfo("spline"))
        for path in ("/root/shape/geom", "/root/copies/instance_0/geom"):
            radius = UsdGeom.Sphere.Get(stage, path).GetRadiusAttr()
            self.assertEqual(radius.GetTimeSamples(), [0.0, 2.0])
            self.assertEqual(radius.Get(), default)
            self.assertEqual([radius.Get(time) for time in (-1, 0, 1, 2, 3)], [3.0] * 5)
        radius = UsdGeom.Sphere.Get(stage, "/root/copy").GetRadiusAttr()
        self.assertEqual(radius.GetTimeSamples(), [])
        self.assertEqual([radius.Get(time) for time in (-1, 0, 1, 2, 3)], [3.0] * 5)
        radius = UsdGeom.Sphere.Get(stage, "/root/weak").GetRadiusAttr()
        self.assertEqual([radius.Get(time) for time in (0, 1, 2)], [2.0, 3.5, 5.0])

    def test_close_preserves_animation_blocks(self):
        """Keep samples hidden by a stronger animation block through composition."""
        from pxr import Sdf

        for arc in ("reference", "payload"):
            with self.subTest(arc=arc):
                viewer = self._make_viewer()
                source = UsdGeom.Sphere.Define(viewer.stage, "/root/source")
                for time in (0, 2):
                    source.GetRadiusAttr().Set(3.0, time)
                copy = viewer.stage.DefinePrim("/root/copy")
                if arc == "reference":
                    copy.GetReferences().AddInternalReference(source.GetPath())
                else:
                    copy.GetPayloads().AddInternalPayload(source.GetPath())
                radius = UsdGeom.Sphere(copy).GetRadiusAttr()
                radius.Set(Sdf.AnimationBlock())
                expected = [radius.Get(time) for time in (0, 1, 2)]
                self.assertEqual(expected, [1.0] * 3)
                stage = self._save_stage(viewer)
                self.assertEqual(UsdGeom.Sphere.Get(stage, "/root/source").GetRadiusAttr().GetTimeSamples(), [0.0, 2.0])
                radius = UsdGeom.Sphere.Get(stage, "/root/copy").GetRadiusAttr()
                self.assertEqual([radius.Get(time) for time in (0, 1, 2)], expected)

    def test_close_preserves_array_edit_animation(self):
        """Keep sampled and default array edits and their weaker animation sources."""
        from pxr import Sdf, Vt

        if Usd.GetVersion() < (0, 26, 3):
            self.skipTest("Sparse array edit composition requires USD 26.03")

        def make_edit(values):
            builder = Vt.FloatArrayEditBuilder()
            for value in values:
                builder.Append(value)
            return builder.FinalizeAndReset()

        for mode in ("animated_source", "varying_edits", "default_edit"):
            with self.subTest(mode=mode):
                viewer = self._make_viewer()
                source = viewer.stage.DefinePrim("/root/source")
                attr = source.CreateAttribute("value", Sdf.ValueTypeNames.FloatArray)
                for time, value in ((0, 1.0), (1, 10.0), (2, 2.0)):
                    attr.Set([value if mode == "animated_source" else 1.0], time)
                copy = viewer.stage.DefinePrim("/root/copy")
                copy.GetReferences().AddInternalReference(source.GetPath())
                attr = copy.GetAttribute("value")
                if mode == "default_edit":
                    attr.Set(make_edit([3.0]))
                else:
                    attr.Set(make_edit([3.0]), 0)
                    attr.Set(make_edit([3.0, 4.0] if mode == "varying_edits" else [3.0]), 2)
                times = (-1, 0, 0.5, 1, 1.5, 2, 3)
                expected = [np.asarray(attr.Get(time)).copy() for time in times]
                stage = self._save_stage(viewer)
                layer = stage.GetRootLayer()
                self.assertEqual(layer.ListTimeSamplesForPath("/root/source.value"), [0.0, 1.0, 2.0])
                self.assertEqual(
                    layer.ListTimeSamplesForPath("/root/copy.value"),
                    [] if mode == "default_edit" else [0.0, 2.0],
                )
                attr = stage.GetAttributeAtPath("/root/copy.value")
                for time, value in zip(times, expected, strict=True):
                    np.testing.assert_array_equal(np.asarray(attr.Get(time)), value)

    def test_close_preserves_nonlinear_quaternion_samples(self):
        """Keep identical quaternion samples when USD interpolates them nonlinearly."""
        from pxr import Gf, Sdf

        viewer = self._make_viewer()
        prim = viewer.stage.DefinePrim("/root/source")
        for dtype, array_dtype, quat, vec in (
            (Sdf.ValueTypeNames.Quath, Sdf.ValueTypeNames.QuathArray, Gf.Quath, Gf.Vec3h),
            (Sdf.ValueTypeNames.Quatf, Sdf.ValueTypeNames.QuatfArray, Gf.Quatf, Gf.Vec3f),
            (Sdf.ValueTypeNames.Quatd, Sdf.ValueTypeNames.QuatdArray, Gf.Quatd, Gf.Vec3d),
        ):
            for value_type, value in ((dtype, quat(0.5, vec(0.5, 0, 0))), (array_dtype, [quat(0.5, vec(0.5, 0, 0))])):
                attr = prim.CreateAttribute(f"nonlinear_{str(value_type).replace('[]', 'Array')}", value_type)
                for time in (0, 2):
                    attr.Set(value, time)
            for value_type, value in ((dtype, quat(1.0)), (array_dtype, [quat(1.0)])):
                attr = prim.CreateAttribute(f"linear_{str(value_type).replace('[]', 'Array')}", value_type)
                for time in (0, 2):
                    attr.Set(value, time)
        times = (-1, 0, 0.5, 1, 1.5, 2, 3)
        expected = {attr.GetName(): [attr.Get(time) for time in times] for attr in prim.GetAttributes()}
        stage = self._save_stage(viewer)
        for name, values in expected.items():
            attr = stage.GetPrimAtPath("/root/source").GetAttribute(name)
            self.assertEqual(attr.GetTimeSamples(), [0.0, 2.0] if name.startswith("nonlinear") else [])
            self.assertEqual([attr.Get(time) for time in times], values)

    def test_close_collapses_referenced_visibility(self):
        """Collapse source and instance visibility without depending on traversal order."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for source, copies in (("/a", "/b"), ("/d", "/c")):
            viewer.log_geo(source, newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
            viewer.log_instances(copies, source, xforms, None, None, None)
        stage = self._save_stage(viewer)
        for source, copies in (("a", "b"), ("d", "c")):
            for path, value in ((f"/root/{source}", "invisible"), (f"/root/{copies}/instance_0", "inherited")):
                attr = UsdGeom.Imageable.Get(stage, path).GetVisibilityAttr()
                self.assertEqual(attr.Get(), value)
                self.assertEqual(attr.GetTimeSamples(), [])

    def test_close_preserves_animated_instance_default_visibility(self):
        """Keep an animated instance's default visibility when its source is constant."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for frame in (0, 1):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
            viewer.log_instances("/animated", "/shape", xforms, None, None, None, hidden=frame == 1)
            viewer.log_instances("/constant", "/shape", xforms, None, None, None)
        stage = self._save_stage(viewer)
        animated = UsdGeom.Imageable.Get(stage, "/root/animated/instance_0")
        constant = UsdGeom.Imageable.Get(stage, "/root/constant/instance_0")
        self.assertTrue(animated.GetPrim().IsInstance())
        self.assertTrue(constant.GetPrim().IsInstance())
        self.assertEqual(animated.ComputeVisibility(), "inherited")
        self.assertEqual([animated.ComputeVisibility(t) for t in (0, 0.5, 1)], ["inherited", "inherited", "invisible"])
        self.assertEqual(constant.GetVisibilityAttr().GetTimeSamples(), [])
        self.assertEqual(UsdGeom.Imageable.Get(stage, "/root/shape").GetVisibilityAttr().GetTimeSamples(), [0.0, 1.0])

    def test_close_preserves_animated_composition_defaults(self):
        """Retain source samples when independent reference or payload animation needs its default."""
        from pxr import Sdf, Ts

        viewer = self._make_viewer()
        for mode in ("reference", "payload", "inactive"):
            source = viewer.stage.DefinePrim(f"/root/{mode}/source", "Xform")
            sphere = UsdGeom.Sphere.Define(viewer.stage, source.GetPath().AppendChild("sphere"))
            for t in (0, 2):
                sphere.GetRadiusAttr().Set(0.5, t)
            copy = viewer.stage.DefinePrim(f"/root/{mode}/copy")
            if mode == "payload":
                copy.GetPayloads().AddInternalPayload(source.GetPath())
            else:
                copy.GetReferences().AddInternalReference(source.GetPath())
            radius = UsdGeom.Sphere.Get(viewer.stage, copy.GetPath().AppendChild("sphere")).GetRadiusAttr()
            for t, value in ((0, 0.75), (2, 1.25)):
                radius.Set(value, t)
            # A spline is also independent animation even without local time samples.
            scalar = sphere.GetPrim().CreateAttribute("customValue", Sdf.ValueTypeNames.Double)
            for t in (0, 2):
                scalar.Set(5.0, t)
            spline = Ts.Spline("double")
            for t, value in ((0, 2.0), (2, 4.0)):
                knot = Ts.Knot("double")
                knot.SetTime(t)
                knot.SetValue(value)
                knot.SetNextInterpolation(Ts.InterpLinear)
                spline.SetKnot(knot)
            copy.GetChild("sphere").GetAttribute("customValue").SetSpline(spline)
            if mode == "inactive":
                copy.SetActive(False)
        stage = self._save_stage(viewer)
        for mode in ("reference", "payload", "inactive"):
            root = f"/root/{mode}/copy"
            if mode == "inactive":
                stage.GetPrimAtPath(root).SetActive(True)
            sphere = UsdGeom.Sphere.Get(stage, f"{root}/sphere")
            self.assertEqual(sphere.GetRadiusAttr().Get(), 1.0)
            self.assertEqual([sphere.GetRadiusAttr().Get(t) for t in (0, 1, 2)], [0.75, 1.0, 1.25])
            scalar = sphere.GetPrim().GetAttribute("customValue")
            self.assertIsNone(scalar.Get())
            self.assertEqual([scalar.Get(t) for t in (0, 1, 2)], [2.0, 3.0, 4.0])
            if mode != "inactive":
                builder = newton.ModelBuilder()
                builder.add_usd(viewer.output_path, root_path=root)
                self.assertEqual(builder.shape_count, 1)
                self.assertEqual(builder.shape_type[0], newton.GeoType.SPHERE)
                np.testing.assert_allclose(builder.shape_scale[0], (1.0, 0.0, 0.0))

    def test_close_preserves_defaults_hidden_by_composition(self):
        """Keep sampled overrides when live stage settings conceal saved defaults."""
        from pxr import Sdf

        for mode in ("session", "muted", "unloaded"):
            with self.subTest(mode=mode):
                viewer = self._make_viewer()
                instance = viewer.stage.DefinePrim("/root/copy")
                if mode == "session":
                    source = viewer.stage.DefinePrim("/root/source")
                    source.CreateAttribute("value", Sdf.ValueTypeNames.Double).Set(9.0)
                    instance.GetReferences().AddInternalReference(source.GetPath())
                else:
                    asset_path = os.path.join(viewer._test_work_dir, "source.usda")
                    asset = Usd.Stage.CreateNew(asset_path)
                    source = asset.DefinePrim("/source")
                    source.CreateAttribute("value", Sdf.ValueTypeNames.Double).Set(9.0)
                    asset.GetRootLayer().Save()
                    if mode == "muted":
                        # Mute a sublayer so the referenced source is absent from the live stage.
                        viewer.stage.GetRootLayer().subLayerPaths.append(asset_path)
                        instance.GetReferences().AddInternalReference("/source")
                        viewer.stage.MuteLayer(asset_path)
                    else:
                        instance.GetPayloads().AddPayload(asset_path, "/source")
                        viewer.stage.Unload(instance.GetPath())
                attr = instance.CreateAttribute("value", Sdf.ValueTypeNames.Double)
                for time in (0, 2):
                    attr.Set(1.0, time)
                if mode == "session":
                    with Usd.EditContext(viewer.stage, viewer.stage.GetSessionLayer()):
                        attr.Set(1.0)
                stage = self._save_stage(viewer)
                saved = stage.GetAttributeAtPath("/root/copy.value")
                self.assertEqual(saved.Get(), 9.0)
                self.assertEqual(saved.Get(1), 1.0)
                self.assertEqual(saved.GetTimeSamples(), [0.0, 2.0])

    def test_close_preserves_variant_defaults(self):
        """Keep samples whose resolved defaults can change with variant selection."""
        from pxr import Sdf

        for mode in ("root", "sublayer", "reference", "payload"):
            with self.subTest(mode=mode):
                viewer = self._make_viewer()
                path = "/root/variants"
                if mode == "root":
                    asset = viewer.stage
                else:
                    asset_path = os.path.join(viewer._test_work_dir, "variants.usda")
                    asset = Usd.Stage.CreateNew(asset_path)
                source_path = path if mode in ("root", "sublayer") else "/source"
                prim = asset.DefinePrim(source_path)
                variants = prim.GetVariantSets().AddVariantSet("choice")
                for name, value in (("a", 9.0), ("b", 1.0)):
                    variants.AddVariant(name)
                    variants.SetVariantSelection(name)
                    with variants.GetVariantEditContext():
                        prim.CreateAttribute("value", Sdf.ValueTypeNames.Double).Set(value)
                if mode != "root":
                    asset.GetRootLayer().Save()
                    if mode == "sublayer":
                        viewer.stage.GetRootLayer().subLayerPaths.append(asset_path)
                    elif mode == "reference":
                        viewer.stage.DefinePrim(path).GetReferences().AddReference(asset_path, source_path)
                    else:
                        viewer.stage.DefinePrim(path).GetPayloads().AddPayload(asset_path, source_path)
                attr = viewer.stage.GetPrimAtPath(path).GetAttribute("value")
                attr.Set(1.0, 0)
                attr.Set(1.0, 2)
                self.assertEqual(attr.Get(), 1.0)

                xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
                viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
                viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                stage = self._save_stage(viewer)
                saved = stage.GetPrimAtPath(path)
                saved.GetVariantSet("choice").SetVariantSelection("a")
                attr = saved.GetAttribute("value")
                self.assertEqual(attr.Get(), 9.0)
                self.assertEqual(attr.Get(1), 1.0)
                self.assertEqual(attr.GetTimeSamples(), [0.0, 2.0])
                self.assertTrue(UsdGeom.Sphere.Get(stage, "/root/copies/instance_0"))

    def test_close_preserves_inactive_instancers(self):
        """Save inactive point, line, and shared-prototype instancers for later reactivation."""
        viewer = self._make_viewer()
        viewer.points_as_spheres = True
        points = wp.array([[1, 0, 0]], dtype=wp.vec3)
        ends = wp.array([[2, 0, 0]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_points("/group/points", points)
        viewer.log_lines("/group/lines", points, ends, None)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances_point_instancer("/group/batch", "/shape", xforms, None, None, None)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        viewer.stage.GetPrimAtPath("/root/group").SetActive(False)
        stage = self._save_stage(viewer)
        group = stage.GetPrimAtPath("/root/group")
        self.assertFalse(group.IsActive())
        group.SetActive(True)
        for name, expected in (("points", [[1, 0, 0]]), ("lines", [[1.5, 0, 0]]), ("batch", [[0, 0, 0]])):
            instancer = UsdGeom.PointInstancer.Get(stage, f"/root/group/{name}")
            self.assertTrue(instancer)
            np.testing.assert_allclose(instancer.GetPositionsAttr().Get(0), expected)
            self.assertTrue(all(stage.GetPrimAtPath(path) for path in instancer.GetPrototypesRel().GetTargets()))
        self.assertTrue(UsdGeom.Sphere.Get(stage, "/root/shape"))

    def _save_stage(self, viewer):
        path = viewer.output_path
        viewer.close()
        return Usd.Stage.Open(path)

    def test_nested_override(self):
        """Preserve inherited child mesh overrides without duplicating geometry."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        larger = wp.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        viewer.log_mesh("/parent", points, indices)
        viewer.log_mesh("/parent/child", points, indices)
        viewer.log_instances("/copies", "/parent", xforms, None, None, None)
        viewer.log_mesh("/copies/instance_0/child", larger, indices)
        stage = self._save_stage(viewer)
        for i, expected in enumerate((larger, points)):
            root = stage.GetPrimAtPath(f"/root/copies/instance_{i}/child")
            meshes = [a for a in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if a.IsA(UsdGeom.Mesh)]
            self.assertEqual(len(meshes), 1)
            np.testing.assert_array_equal(UsdGeom.Mesh(meshes[0]).GetPointsAttr().Get(0), expected.numpy())

    def test_manual_override_then_nested_name(self):
        """Preserve a manual radius override when logging a separate child."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        UsdGeom.Sphere.Get(viewer.stage, "/root/copies/instance_0").GetRadiusAttr().Set(2.0, 0)
        viewer.log_points("/shape/geom", points)
        stage = self._save_stage(viewer)
        for i, expected in enumerate((2.0, 0.5)):
            sphere = UsdGeom.Sphere.Get(stage, f"/root/copies/instance_{i}")
            self.assertAlmostEqual(sphere.GetRadiusAttr().Get(0), expected)
            self.assertTrue(sphere.GetPrim().GetChild("geom").IsA(UsdGeom.Points))

    def test_local_geometry_override_without_collision(self):
        """Keep independently authored geometry on plain references."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        UsdGeom.Sphere.Get(viewer.stage, "/root/copies/instance_0").GetRadiusAttr().Set(2.0, 0)
        stage = self._save_stage(viewer)
        self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/copies/instance_0").GetRadiusAttr().Get(0), 2)
        self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/copies/instance_1").GetRadiusAttr().Get(0), 0.5)

    def test_shared_geometry_animation_and_materials(self):
        """Share animated geometry while preserving per-instance appearance and import."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        colors = wp.array([[1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        scales = wp.array([[1, 1, 1], [-1, 1, 1]], dtype=wp.vec3)
        opacity = wp.array([0.25, 0.75], dtype=float)
        for frame, radius in ((0, 0.5), (2, 0.25)):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_geo("/shape", newton.GeoType.SPHERE, (radius,), 0, True, hidden=True)
            viewer.log_instances("/copies", "/shape", xforms, scales, colors, None, opacities=opacity)
        # Import reads default-time values, so give the animated radius an authored default.
        UsdGeom.Sphere.Get(viewer.stage, "/root/shape").GetRadiusAttr().Set(0.75)
        self.assertTrue(UsdGeom.Sphere.Get(viewer.stage, "/root/copies/instance_0"))
        self.assertFalse(viewer.stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())
        stage = self._save_stage(viewer)
        roots = [stage.GetPrimAtPath(f"/root/copies/instance_{i}") for i in range(2)]
        self.assertTrue(all(p.IsInstance() for p in roots))
        self.assertEqual(roots[0].GetPrototype(), roots[1].GetPrototype())
        for i, root in enumerate(roots):
            geom = root.GetChild("geom")
            self.assertAlmostEqual(UsdGeom.Sphere(geom).GetRadiusAttr().Get(), 0.75)
            self.assertAlmostEqual(UsdGeom.Sphere(geom).GetRadiusAttr().Get(1), 0.375)
            self.assertEqual(UsdGeom.Imageable(geom).ComputeVisibility(0), "inherited")
            color = UsdGeom.PrimvarsAPI(geom).FindPrimvarWithInheritance("displayColor").Get(0)
            np.testing.assert_allclose(color, colors.numpy()[i : i + 1])
            mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()
            shader = UsdShade.Shader(mat.GetPrim().GetChild("PreviewSurface"))
            self.assertAlmostEqual(shader.GetInput("opacity").Get(), opacity.numpy()[i])
        self.assertEqual(roots[0].GetAttribute("xformOp:scale").GetTimeSamples(), [])
        bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_]).ComputeWorldBound(roots[1]).ComputeAlignedRange()
        np.testing.assert_allclose(bounds.GetMin(), [1.5, -0.5, -0.5])
        np.testing.assert_allclose(bounds.GetMax(), [2.5, 0.5, 0.5])
        builder = newton.ModelBuilder()
        builder.add_usd(viewer.output_path, root_path="/root/copies")
        self.assertEqual(builder.shape_count, 2)
        for root, expected_xform in zip(roots, xforms.numpy(), strict=True):
            shape = builder.shape_label.index(str(root.GetChild("geom").GetPath()))
            self.assertEqual(builder.shape_body[shape], -1)
            self.assertEqual(builder.shape_type[shape], newton.GeoType.SPHERE)
            np.testing.assert_allclose(builder.shape_scale[shape], (0.75, 0.0, 0.0))
            np.testing.assert_allclose(builder.shape_transform[shape], expected_xform, atol=1.0e-6)

    def test_import_saved_native_mesh(self):
        """Import compacted mesh points, topology, transforms, and material colors."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0], [2, 0, 0], [0, 3, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 3, 4), wp.quat_identity())], dtype=wp.transform)
        colors = wp.array([[1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        viewer.log_mesh("/mesh", points, indices, hidden=True)
        viewer.log_instances("/copies", "/mesh", xforms, None, colors, None)
        stage = self._save_stage(viewer)
        builder = newton.ModelBuilder()
        builder.add_usd(viewer.output_path, root_path="/root/copies")
        self.assertEqual(builder.shape_count, 2)
        for i in range(2):
            root = stage.GetPrimAtPath(f"/root/copies/instance_{i}")
            self.assertTrue(root.IsInstance())
            mesh = UsdGeom.Mesh(root.GetChild("geom"))
            np.testing.assert_array_equal(mesh.GetPointsAttr().Get(), points.numpy())
            shape = builder.shape_label.index(str(mesh.GetPath()))
            self.assertEqual(builder.shape_type[shape], newton.GeoType.MESH)
            src = builder.shape_source[shape]
            np.testing.assert_array_equal(src.vertices, points.numpy())
            np.testing.assert_array_equal(src.indices, indices.numpy())
            np.testing.assert_allclose(builder.shape_transform[shape], xforms.numpy()[i], atol=1.0e-6)
            np.testing.assert_allclose(builder.shape_color[shape], colors.numpy()[i], atol=1.0e-6)

    def test_point_instancer_shares_wrapped_geometry(self):
        """Preserve native instances and point-instancer bounds with either edit target."""
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)
        for geo_type, scale in ((newton.GeoType.SPHERE, (0.5,)), (newton.GeoType.BOX, (0.5, 0.5, 0.5))):
            for use_session in (False, True):
                with self.subTest(geo_type=geo_type, use_session=use_session):
                    viewer = self._make_viewer()
                    viewer.log_geo("/shape", geo_type, scale, 0, True)
                    viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                    viewer.log_instances_point_instancer("/batch", "/shape", xforms, None, None, None)

                    live_stage = viewer.stage
                    session = live_stage.GetSessionLayer()
                    if use_session:
                        live_stage.SetEditTarget(session)
                    self.assertTrue(session.empty)
                    stage = self._save_stage(viewer)
                    roots = [stage.GetPrimAtPath(f"/root/copies/instance_{i}") for i in range(2)]
                    self.assertTrue(all(root.IsInstance() for root in roots))
                    self.assertEqual(roots[0].GetPrototype(), roots[1].GetPrototype())
                    self.assertTrue(session.empty)
                    for root in roots:
                        self.assertTrue(stage.GetRootLayer().GetPrimAtPath(root.GetPath()).instanceable)
                    inst = UsdGeom.PointInstancer.Get(stage, "/root/batch")
                    np.testing.assert_allclose(
                        UsdGeom.PointInstancer.ComputeExtentAtTime(inst, 0, 0),
                        [[-0.5, -0.5, -0.5], [2.5, 0.5, 0.5]],
                    )

    def test_preserve_geometry_property_dependency(self):
        """Preserve property targets while allowing instancing for root properties."""
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for target_path, value, instanceable in (
            ("/root/shape.radius", 0.5, False),
            ("/root/copies/instance_0.radius", 0.5, False),
            ("/root/shape.visibility", "invisible", True),
            ("/root/copies/instance_0.visibility", "inherited", True),
        ):
            with self.subTest(target=target_path):
                viewer = self._make_viewer()
                viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0.0, True, hidden=True)
                viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                relation = viewer.stage.DefinePrim("/root/consumer").CreateRelationship("geometryProperty")
                relation.SetTargets([target_path])
                stage = self._save_stage(viewer)
                target = stage.GetPrimAtPath("/root/consumer").GetRelationship("geometryProperty").GetTargets()[0]
                self.assertEqual(target.pathString, target_path)
                self.assertEqual(stage.GetAttributeAtPath(target).Get(0), value)
                self.assertEqual(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance(), instanceable)

    def test_preserve_relocated_geometry_dependencies(self):
        """Preserve authored relationship and connection paths when moving geometry."""
        from pxr import Sdf

        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)
        for target_name, value_type, values, instanceable in (
            ("visibility", Sdf.ValueTypeNames.Token, ("inherited", "invisible"), True),
            ("radius", Sdf.ValueTypeNames.Double, (0.5, 0.25), False),
        ):
            for field in (
                "explicitItems",
                "prependedItems",
                "appendedItems",
                "addedItems",
                "deletedItems",
                "orderedItems",
            ):
                with self.subTest(target=target_name, field=field):
                    viewer = self._make_viewer()
                    for frame, radius in ((0, 0.5), (2, 0.25)):
                        viewer.begin_frame(frame / viewer.fps)
                        viewer.log_geo("/shape", newton.GeoType.SPHERE, (radius,), 0, True, hidden=True)
                        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                    live_stage = viewer.stage
                    source = live_stage.GetPrimAtPath("/root/shape")
                    live_stage.GetPrimAtPath("/root/copies/instance_1").GetAttribute("visibility").Set("invisible", 0)
                    other = live_stage.DefinePrim("/root/other")
                    other.CreateAttribute("value", value_type).Set(values[0])
                    relationship = source.CreateRelationship("dependency")
                    attribute = source.CreateAttribute("connection", value_type)
                    attribute.SetCustomDataByKey("marker", "keep")
                    for time, value in zip((0, 2), values, strict=True):
                        attribute.Set(value, time)

                    layer = live_stage.GetRootLayer()
                    rel_spec = layer.GetRelationshipAtPath(relationship.GetPath())
                    attr_spec = layer.GetAttributeAtPath(attribute.GetPath())
                    targets = [Sdf.Path(f".{target_name}"), Sdf.Path("../other.value")]
                    setattr(rel_spec.targetPathList, field, targets)
                    setattr(attr_spec.connectionPathList, field, targets)
                    original_rel_op = rel_spec.GetInfo(Sdf.RelationshipSpec.TargetsKey)
                    original_attr_op = attr_spec.GetInfo(Sdf.AttributeSpec.ConnectionPathsKey)

                    stage = self._save_stage(viewer)
                    roots = [
                        stage.GetPrimAtPath(path)
                        for path in ("/root/shape", "/root/copies/instance_0", "/root/copies/instance_1")
                    ]
                    self.assertTrue(all(root.IsInstance() == instanceable for root in roots[1:]))
                    if instanceable:
                        self.assertEqual(roots[1].GetPrototype(), roots[2].GetPrototype())
                    for root, visibility in zip(roots, ("invisible", "inherited", "invisible"), strict=True):
                        geom = root.GetChild("geom") if instanceable else root
                        expected = [root.GetPath().AppendProperty(target_name), Sdf.Path("/root/other.value")]
                        if field in ("deletedItems", "orderedItems"):
                            expected = []
                        self.assertEqual(geom.GetRelationship("dependency").GetTargets(), expected)
                        connection = geom.GetAttribute("connection")
                        self.assertEqual(connection.GetConnections(), expected)
                        self.assertEqual(connection.GetCustomDataByKey("marker"), "keep")
                        self.assertEqual(connection.GetTimeSamples(), [0.0, 2.0])
                        self.assertAlmostEqual(UsdGeom.Sphere(geom).GetRadiusAttr().Get(1), 0.375)
                        self.assertEqual(root.GetAttribute("visibility").Get(0), visibility)

                    geom = roots[0].GetChild("geom") if instanceable else roots[0]
                    saved_layer = stage.GetRootLayer()
                    saved_rel = saved_layer.GetRelationshipAtPath(geom.GetPath().AppendProperty("dependency"))
                    saved_attr = saved_layer.GetAttributeAtPath(geom.GetPath().AppendProperty("connection"))
                    self.assertEqual(saved_rel.GetInfo(Sdf.RelationshipSpec.TargetsKey), original_rel_op)
                    self.assertEqual(saved_attr.GetInfo(Sdf.AttributeSpec.ConnectionPathsKey), original_attr_op)

    def test_preserve_nested_reference_override(self):
        """Preserve geometry overrides composed through a second reference."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_geo("/inner", newton.GeoType.SPHERE, (0.5,), 0.0, True, hidden=True)
        viewer.log_geo("/outer", newton.GeoType.SPHERE, (1.0,), 0.0, True, hidden=True)
        viewer.log_instances("/outer/nested", "/inner", xforms, None, None, None)
        viewer.log_instances("/copies", "/outer", xforms, None, None, None)
        nested_path = "/root/copies/instance_0/nested/instance_0"
        UsdGeom.Sphere.Get(viewer.stage, nested_path).GetRadiusAttr().Set(2.0, 0)
        stage = self._save_stage(viewer)
        self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, nested_path).GetRadiusAttr().Get(0), 2.0)
        self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/outer/nested/instance_0").GetRadiusAttr().Get(0), 0.5)

    def test_preserve_layer_qualified_geometry_dependencies(self):
        """Resolve reference and payload dependencies on the recording's own layer."""
        from pxr import Sdf

        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for arc in ("reference", "payload"):
            for mode in (
                "internal",
                "absolute",
                "relative",
                "internal_default",
                "external_default",
                "source_default",
                "external_source_default",
                "unrelated",
            ):
                with self.subTest(arc=arc, mode=mode):
                    viewer = self._make_viewer()
                    for name in ("shape", "other"):
                        viewer.log_geo(f"/{name}", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
                        viewer.log_instances(f"/{name}_copies", f"/{name}", xforms, None, None, None)
                    target = Sdf.Path("/root/shape")
                    asset_path = ""
                    custom_path = "/root/custom"
                    if mode in ("absolute", "relative", "external_default", "external_source_default"):
                        asset_path = viewer.output_path if mode == "absolute" else os.path.basename(viewer.output_path)
                    if mode in ("internal_default", "external_default"):
                        target = Sdf.Path.emptyPath
                        custom_path = "/custom"
                    elif mode in ("source_default", "external_source_default"):
                        viewer.stage.SetDefaultPrim(viewer.stage.GetPrimAtPath("/root/shape"))
                        target = Sdf.Path.emptyPath
                    elif mode == "unrelated":
                        asset_path = os.path.join(viewer._test_work_dir, "unrelated.usda")
                        asset = Usd.Stage.CreateNew(asset_path)
                        UsdGeom.Sphere.Define(asset, target).GetRadiusAttr().Set(1.0)
                        asset.GetRootLayer().Save()
                    custom = viewer.stage.DefinePrim(custom_path)
                    if arc == "reference":
                        if target:
                            custom.GetReferences().AddReference(asset_path, target)
                        else:
                            custom.GetReferences().AddReference(asset_path)
                    else:
                        if target:
                            custom.GetPayloads().AddPayload(asset_path, target)
                        else:
                            custom.GetPayloads().AddPayload(asset_path)
                    geometry_path = f"{custom_path}/shape" if custom_path == "/custom" else custom_path
                    UsdGeom.Sphere.Get(viewer.stage, geometry_path).GetRadiusAttr().Set(2.0, 0)
                    stage = self._save_stage(viewer)

                    self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, geometry_path).GetRadiusAttr().Get(0), 2.0)
                    self.assertEqual(
                        stage.GetPrimAtPath("/root/shape_copies/instance_0").IsInstance(), mode == "unrelated"
                    )
                    # Direct dependencies on one source must not prevent safe instancing of another.
                    self.assertEqual(
                        stage.GetPrimAtPath("/root/other_copies/instance_0").IsInstance(), custom_path != "/custom"
                    )

    def test_preserve_instance_composition_dependencies(self):
        """Keep overrides composed through a viewer instance rather than its source."""
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for arc in ("reference", "payload", "inherit", "specializes"):
            with self.subTest(arc=arc):
                viewer = self._make_viewer()
                viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
                viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                target = "/root/copies/instance_0"
                custom = viewer.stage.DefinePrim("/root/custom")
                if arc == "reference":
                    custom.GetReferences().AddInternalReference(target)
                elif arc == "payload":
                    custom.GetPayloads().AddInternalPayload(target)
                elif arc == "inherit":
                    custom.GetInherits().AddInherit(target)
                else:
                    custom.GetSpecializes().AddSpecialize(target)
                UsdGeom.Sphere(custom).GetRadiusAttr().Set(2.0, 0)
                stage = self._save_stage(viewer)
                self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/custom").GetRadiusAttr().Get(0), 2.0)
                self.assertFalse(stage.GetPrimAtPath(target).IsInstance())

    def test_preserve_indirect_layer_dependencies(self):
        """Keep overrides through a contributing, inactive, or stale external layer."""
        from pxr import Sdf

        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for mode in ("active", "inactive", "stale"):
            with self.subTest(mode=mode):
                viewer = self._make_viewer()
                viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
                viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                bridge_path = os.path.join(viewer._test_work_dir, "bridge.usda")
                bridge = Usd.Stage.CreateNew(bridge_path)
                source = bridge.DefinePrim("/bridge")
                if mode == "stale":
                    UsdGeom.Sphere.Define(bridge, "/bridge")
                else:
                    source.GetReferences().AddReference(os.path.basename(viewer.output_path), "/root/shape")
                UsdGeom.Sphere(source).GetRadiusAttr().Set(2.0, 0)
                bridge.GetRootLayer().Save()
                custom = viewer.stage.DefinePrim("/root/custom")
                custom.GetReferences().AddReference(bridge_path, "/bridge")
                custom.SetActive(mode != "inactive")
                if mode == "stale":
                    # The saved bridge now references the recording, while
                    # the live stage still sees the independently defined sphere.
                    replacement = Sdf.Layer.CreateAnonymous()
                    replacement.TransferContent(bridge.GetRootLayer())
                    spec = replacement.GetPrimAtPath("/bridge")
                    spec.ClearInfo("typeName")
                    spec.referenceList.prependedItems = [
                        Sdf.Reference(os.path.basename(viewer.output_path), "/root/shape")
                    ]
                    replacement_path = os.path.join(viewer._test_work_dir, "replacement.usda")
                    replacement.Export(replacement_path)
                    os.replace(replacement_path, bridge_path)
                stage = self._save_stage(viewer)
                if mode == "stale":
                    bridge.GetRootLayer().Reload(True)
                stage.GetPrimAtPath("/root/custom").SetActive(True)
                self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/custom").GetRadiusAttr().Get(0), 2.0)
                self.assertFalse(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())

    def test_preserve_aliased_recording_dependency(self):
        """Preserve overrides from a second layer handle for the recording file."""
        from pxr import Sdf

        viewer = self._make_viewer()
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances(
            "/copies", "/shape", wp.array([wp.transform_identity()], dtype=wp.transform), None, None, None
        )
        layer = viewer.stage.GetRootLayer()
        layer.Save()
        alias = os.path.join(viewer._test_work_dir, "alias.usda")
        try:
            os.symlink(viewer.output_path, alias)
        except OSError as exc:
            self.skipTest(f"Symbolic links are unavailable: {exc}")
        custom = viewer.stage.DefinePrim("/root/custom")
        custom.GetReferences().AddReference(alias, "/root/shape")
        UsdGeom.Sphere(custom).GetRadiusAttr().Set(2.0, 0)
        stage = self._save_stage(viewer)
        # Reload the separately cached layer as a consumer reopening the saved file would.
        alias_layer = Sdf.Layer.FindRelativeToLayer(stage.GetRootLayer(), alias)
        self.assertTrue(alias_layer)
        alias_layer.Reload(True)
        self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/custom").GetRadiusAttr().Get(0), 2.0)
        self.assertFalse(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())

    def test_close_preserves_defaults_across_composition_branches(self):
        """Keep weaker authored defaults visible alongside stronger numeric samples."""
        from pxr import Sdf

        for arc in ("reference", "payload", "specializes"):
            with self.subTest(arc=arc):
                viewer = self._make_viewer()
                source = viewer.stage.DefinePrim("/root/source")
                attr = source.CreateAttribute("value", Sdf.ValueTypeNames.Double)
                attr.Set(1.0, 0)
                attr.Set(1.0, 2)
                weaker = viewer.stage.DefinePrim("/root/weaker")
                weaker.CreateAttribute("value", Sdf.ValueTypeNames.Double).Set(9.0)
                copy = viewer.stage.DefinePrim("/root/copy")
                copy.GetReferences().AddInternalReference(source.GetPath())
                if arc == "reference":
                    copy.GetReferences().AddInternalReference(weaker.GetPath())
                elif arc == "payload":
                    copy.GetPayloads().AddInternalPayload(weaker.GetPath())
                else:
                    copy.GetSpecializes().AddSpecialize(weaker.GetPath())
                stage = self._save_stage(viewer)
                saved = stage.GetAttributeAtPath("/root/copy.value")
                self.assertEqual(saved.Get(), 9.0)
                self.assertEqual(saved.Get(1), 1.0)
                self.assertEqual(saved.GetTimeSamples(), [0.0, 2.0])

    def test_close_preserves_local_sublayer_defaults(self):
        """Collapse local samples when composed sublayer defaults agree."""
        from pxr import Sdf

        viewer = self._make_viewer()
        asset_path = os.path.join(viewer._test_work_dir, "defaults.usdc")
        asset = Usd.Stage.CreateNew(asset_path)
        source = asset.DefinePrim("/root/source")
        for name, value in (("constant", 1.0), ("distinct", 9.0)):
            source.CreateAttribute(name, Sdf.ValueTypeNames.Double).Set(value)
        asset.GetRootLayer().Save()
        viewer.stage.GetRootLayer().subLayerPaths.append(asset_path)
        source = viewer.stage.GetPrimAtPath("/root/source")
        for name in ("constant", "distinct"):
            attr = source.GetAttribute(name)
            for time in (0, 2):
                attr.Set(1.0, time)
        stage = self._save_stage(viewer)
        constant = stage.GetAttributeAtPath("/root/source.constant")
        self.assertEqual(constant.GetTimeSamples(), [])
        self.assertEqual(constant.Get(), 1.0)
        distinct = stage.GetAttributeAtPath("/root/source.distinct")
        self.assertEqual(distinct.GetTimeSamples(), [0.0, 2.0])
        self.assertEqual(distinct.Get(), 9.0)
        self.assertEqual(distinct.Get(1), 1.0)

    def test_close_preserves_samples_with_unsaved_dependency(self):
        """Keep samples when contributing layer contents differ from disk."""
        from pxr import Sdf

        for arc in ("reference", "payload", "sublayer"):
            for dirty in (True, False):
                with self.subTest(arc=arc, dirty=dirty):
                    viewer = self._make_viewer()
                    asset_path = os.path.join(viewer._test_work_dir, "defaults.usda")
                    asset = Usd.Stage.CreateNew(asset_path)
                    source = asset.DefinePrim("/root/source")
                    value = source.CreateAttribute("value", Sdf.ValueTypeNames.Double)
                    value.Set(1.0 if dirty else 9.0)
                    asset_layer = asset.GetRootLayer()
                    asset_layer.Save()
                    if dirty:
                        value.Set(9.0)
                    if arc == "sublayer":
                        viewer.stage.GetRootLayer().subLayerPaths.append(asset_path)
                        copy = viewer.stage.GetPrimAtPath("/root/source")
                    else:
                        copy = viewer.stage.DefinePrim("/root/source")
                        if arc == "reference":
                            copy.GetReferences().AddReference(asset_path, "/root/source")
                        else:
                            copy.GetPayloads().AddPayload(asset_path, "/root/source")
                    attr = copy.GetAttribute("value")
                    for time in (0, 2):
                        attr.Set(9.0, time)
                    if not dirty:
                        replacement = Sdf.Layer.CreateAnonymous()
                        replacement.TransferContent(asset_layer)
                        replacement.GetAttributeAtPath("/root/source.value").default = 1.0
                        replacement_path = os.path.join(viewer._test_work_dir, "replacement.usda")
                        replacement.Export(replacement_path)
                        os.replace(replacement_path, asset_path)
                    self.assertEqual(asset_layer.dirty, dirty)
                    self.assertEqual(attr.Get(), 9.0)
                    viewer.close()
                    # Reopen against the persisted dependency as a new process would.
                    asset_layer.Reload(True)
                    stage = Usd.Stage.Open(viewer.output_path)
                    attr = stage.GetAttributeAtPath("/root/source.value")
                    self.assertEqual(attr.Get(), 1.0)
                    self.assertEqual(attr.Get(1), 9.0)
                    self.assertEqual(attr.GetTimeSamples(), [0.0, 2.0])

    def test_close_preserves_samples_with_custom_resolver_context(self):
        """Keep samples when the recording is composed with a different search context."""
        from pxr import Ar, Sdf

        viewer = self._make_viewer()
        contexts = []
        for name, default in (("recording", 9.0), ("reopened", 1.0)):
            directory = os.path.join(viewer._test_work_dir, name)
            os.mkdir(directory)
            asset = Usd.Stage.CreateNew(os.path.join(directory, "defaults.usda"))
            asset.DefinePrim("/source").CreateAttribute("value", Sdf.ValueTypeNames.Double).Set(default)
            asset.GetRootLayer().Save()
            contexts.append(Ar.ResolverContext(Ar.DefaultResolverContext([directory])))
        viewer.stage = Usd.Stage.Open(viewer.stage.GetRootLayer(), contexts[0])
        copy = viewer.stage.DefinePrim("/root/copy")
        copy.GetReferences().AddReference("defaults.usda", "/source")
        attr = copy.GetAttribute("value")
        self.assertEqual(attr.Get(), 9.0)
        for time in (0, 2):
            attr.Set(9.0, time)
        viewer.close()
        stage = Usd.Stage.Open(viewer.output_path, contexts[1])
        attr = stage.GetAttributeAtPath("/root/copy.value")
        self.assertEqual(attr.Get(), 1.0)
        self.assertEqual(attr.Get(1), 9.0)
        self.assertEqual(attr.GetTimeSamples(), [0.0, 2.0])

    def test_close_preserves_reference_time_offset(self):
        """Preserve animation on a simple reference with a layer offset."""
        from pxr import Sdf

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for frame, radius in ((0, 0.5), (2, 0.25)):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_geo("/shape", newton.GeoType.SPHERE, (radius,), 0, True, hidden=True)
            viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        root = viewer.stage.GetPrimAtPath("/root/copies/instance_0")
        root.GetReferences().SetReferences([Sdf.Reference("", "/root/shape", Sdf.LayerOffset(3, 2))])
        radius = UsdGeom.Sphere(root).GetRadiusAttr()
        expected = [radius.Get(t) for t in (3, 5, 7)]
        stage = self._save_stage(viewer)
        root = stage.GetPrimAtPath("/root/copies/instance_0")
        self.assertTrue(root.IsInstance())
        radius = UsdGeom.Sphere(root.GetChild("geom")).GetRadiusAttr()
        np.testing.assert_allclose([radius.Get(t) for t in (3, 5, 7)], expected)

    def test_close_preserves_composition_list_edits(self):
        """Retain the recorded hierarchy when composition list edits are authored."""
        from pxr import Sdf

        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for arc in ("reference", "payload"):
            for field in ("deletedItems", "orderedItems"):
                with self.subTest(arc=arc, field=field):
                    viewer = self._make_viewer()
                    viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
                    viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                    custom = viewer.stage.DefinePrim("/root/custom")
                    spec = viewer.stage.GetRootLayer().GetPrimAtPath(custom.GetPath())
                    if arc == "reference":
                        key = Sdf.PrimSpec.ReferencesKey
                        setattr(spec.referenceList, field, [Sdf.Reference("", "/root/shape")])
                    else:
                        key = Sdf.PrimSpec.PayloadKey
                        setattr(spec.payloadList, field, [Sdf.Payload("", "/root/shape")])
                    original = spec.GetInfo(key)
                    stage = self._save_stage(viewer)
                    self.assertTrue(UsdGeom.Sphere.Get(stage, "/root/shape"))
                    self.assertFalse(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())
                    saved = stage.GetRootLayer().GetPrimAtPath("/root/custom")
                    self.assertEqual(saved.GetInfo(key), original)

    def test_close_preserves_value_clips(self):
        """Preserve geometry whose animated values come from a clip namespace."""
        from pxr import Sdf

        viewer = self._make_viewer()
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances(
            "/copies", "/shape", wp.array([wp.transform_identity()], dtype=wp.transform), None, None, None
        )
        clip_path = os.path.join(viewer._test_work_dir, "clip.usda")
        clip = Usd.Stage.CreateNew(clip_path)
        radius = UsdGeom.Sphere.Define(clip, "/clip").GetRadiusAttr()
        radius.Set(0.5, 0)
        radius.Set(2.0, 2)
        clip.GetRootLayer().Save()
        viewer.stage.GetRootLayer().EraseTimeSample("/root/shape.radius", 0)
        clips = Usd.ClipsAPI(viewer.stage.GetPrimAtPath("/root/shape"))
        clips.SetClipAssetPaths([Sdf.AssetPath(clip_path)])
        clips.SetClipPrimPath("/clip")
        clips.SetClipActive([(0, 0)])
        clips.SetClipTimes([(0, 0), (2, 2)])
        stage = self._save_stage(viewer)
        for path in ("/root/shape", "/root/copies/instance_0"):
            sphere = UsdGeom.Sphere.Get(stage, path)
            self.assertTrue(sphere)
            self.assertAlmostEqual(sphere.GetRadiusAttr().Get(2), 2.0)

    def test_close_preserves_relocated_instance_geometry(self):
        """Preserve a composed relocation beneath an instance root."""
        from pxr import Sdf

        viewer = self._make_viewer()
        viewer.log_geo("/box", newton.GeoType.BOX, (0.5, 0.5, 0.5), 0, True, hidden=True)
        viewer.log_instances(
            "/copies", "/box", wp.array([wp.transform_identity()], dtype=wp.transform), None, None, None
        )
        old = Sdf.Path("/root/copies/instance_0/geom")
        new = Sdf.Path("/root/copies/instance_0/relocated")
        viewer.stage.GetRootLayer().relocates = [(old, new)]
        stage = self._save_stage(viewer)
        self.assertFalse(stage.GetPrimAtPath(old))
        self.assertTrue(UsdGeom.Cube.Get(stage, new))

    def test_close_preserves_collection_expression(self):
        """Preserve geometry selected by an authored path expression."""
        from pxr import Sdf

        viewer = self._make_viewer()
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances(
            "/copies", "/shape", wp.array([wp.transform_identity()], dtype=wp.transform), None, None, None
        )
        root = viewer.stage.GetPrimAtPath("/root")
        collection = Usd.CollectionAPI.Apply(root, "selected")
        collection.CreateMembershipExpressionAttr().Set(Sdf.PathExpression("/root/shape"))
        stage = self._save_stage(viewer)
        collection = Usd.CollectionAPI.Get(stage.GetPrimAtPath("/root"), "selected")
        self.assertTrue(collection.ComputeMembershipQuery().IsPathIncluded(Sdf.Path("/root/shape")))
        self.assertTrue(UsdGeom.Sphere.Get(stage, "/root/shape"))

    def test_preserve_connected_display_primvars(self):
        """Keep connections on geometry when display values cannot be inherited."""
        from pxr import Sdf

        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for name, value_type, value in (
            ("displayColor", Sdf.ValueTypeNames.Color3fArray, [(1, 0, 0)]),
            ("displayOpacity", Sdf.ValueTypeNames.FloatArray, [0.5]),
        ):
            for root in ("/root/shape", "/root/copies/instance_0"):
                for indices in (False, True):
                    with self.subTest(name=name, root=root, indices=indices):
                        viewer = self._make_viewer()
                        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
                        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
                        driver = viewer.stage.DefinePrim("/root/driver")
                        pv = UsdGeom.PrimvarsAPI(viewer.stage.GetPrimAtPath(root)).CreatePrimvar(
                            name, value_type, UsdGeom.Tokens.constant
                        )
                        if indices:
                            pv.Set(value)
                            attr = pv.CreateIndicesAttr()
                            target = driver.CreateAttribute("indices", Sdf.ValueTypeNames.IntArray)
                            target.Set([0])
                        else:
                            attr = pv.GetAttr()
                            attr.Clear()
                            target = driver.CreateAttribute("value", value_type)
                            target.Set(value)
                        attr.AddConnection(target.GetPath())
                        attr_path = attr.GetPath()
                        target_path = target.GetPath()
                        stage = self._save_stage(viewer)
                        self.assertTrue(UsdGeom.Sphere.Get(stage, root))
                        self.assertTrue(UsdGeom.Sphere.Get(stage, "/root/copies/instance_0"))
                        self.assertEqual(stage.GetAttributeAtPath(attr_path).GetConnections(), [target_path])

    def test_preserve_nonconstant_display_primvar(self):
        """Keep nonconstant display primvars on the original geometry."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        viewer.log_mesh("/shape", points, indices, hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        mesh = UsdGeom.Mesh.Get(viewer.stage, "/root/shape")
        mesh.GetDisplayColorAttr().Set([(1, 0, 0), (0, 1, 0), (0, 0, 1)], 0)
        UsdGeom.Primvar(mesh.GetDisplayColorAttr()).SetInterpolation(UsdGeom.Tokens.vertex)
        stage = self._save_stage(viewer)
        geom = UsdGeom.Mesh.Get(stage, "/root/copies/instance_0")
        np.testing.assert_allclose(geom.GetDisplayColorAttr().Get(0), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_preserve_geometry_with_custom_schema(self):
        """Keep registered and unregistered schemas on their original geometry prims."""
        from pxr import Sdf, UsdPhysics

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0.0, True, hidden=True)
        prim = viewer.stage.GetPrimAtPath("/root/shape")
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        viewer.log_mesh("/mesh", points, indices, hidden=True)
        mesh = viewer.stage.GetPrimAtPath("/root/mesh")
        mesh.AddAppliedSchema("PhysicsDeformablePoseAPI:rest")
        mesh.CreateAttribute("physics:deformablePose:rest:purposes", Sdf.ValueTypeNames.TokenArray).Set(["bindPose"])
        bind_points = points.numpy() * 2
        mesh.CreateAttribute("physics:deformablePose:rest:points", Sdf.ValueTypeNames.Point3fArray).Set(bind_points)
        viewer.log_instances("/mesh_copies", "/mesh", xforms, None, None, None)
        stage = self._save_stage(viewer)
        for path in ("/root/shape", "/root/copies/instance_0"):
            sphere = UsdGeom.Sphere.Get(stage, path)
            self.assertTrue(sphere)
            self.assertTrue(UsdPhysics.CollisionAPI(sphere.GetPrim()).GetCollisionEnabledAttr().Get())
        for path in ("/root/mesh", "/root/mesh_copies/instance_0"):
            mesh = UsdGeom.Mesh.Get(stage, path)
            self.assertTrue(mesh)
            np.testing.assert_array_equal(newton.usd.get_deformable_bind_pose(mesh.GetPrim()), bind_points)

    def test_preserve_model_hierarchy(self):
        """Preserve model bounds, draw mode, asset metadata, and constraint targets."""
        from pxr import Gf, Kind, Sdf, Vt

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform((3, 0, 0), wp.quat_identity())], dtype=wp.transform)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        stage = viewer.stage
        Usd.ModelAPI(stage.GetPrimAtPath("/root")).SetKind(Kind.Tokens.assembly)
        Usd.ModelAPI(stage.GetPrimAtPath("/root/copies")).SetKind(Kind.Tokens.assembly)
        source = stage.GetPrimAtPath("/root/shape")
        model = Usd.ModelAPI(source)
        model.SetKind(Kind.Tokens.component)
        model.SetAssetIdentifier(Sdf.AssetPath("model.usda"))
        model.SetAssetName("shape")
        model.SetAssetVersion("1")
        model.SetPayloadAssetDependencies([Sdf.AssetPath("payload.usda")])
        geom_model = UsdGeom.ModelAPI(source)
        geom_model.SetExtentsHint(Vt.Vec3fArray([Gf.Vec3f(-2), Gf.Vec3f(2)]))
        geom_model.CreateModelDrawModeAttr(UsdGeom.Tokens.bounds)
        geom_model.CreateModelApplyDrawModeAttr(True)
        target = geom_model.CreateConstraintTarget("attachment")
        target.GetAttr().Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(1, 2, 3)))
        target.SetIdentifier("attachment")
        self.assertFalse(source.HasAPI(UsdGeom.ModelAPI))

        def model_data(stage, path):
            prim = stage.GetPrimAtPath(path)
            api = UsdGeom.ModelAPI(prim)
            bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_], useExtentsHint=True).ComputeWorldBound(prim)
            target = api.GetConstraintTarget("attachment")
            self.assertTrue(target)
            return (
                bounds.ComputeAlignedRange(),
                api.ComputeModelDrawMode(),
                Usd.ModelAPI(prim).GetAssetInfo(),
                target.GetIdentifier(),
                target.ComputeInWorldSpace(0),
            )

        paths = ("/root/shape", "/root/copies/instance_0")
        expected = [model_data(stage, path) for path in paths]
        self.assertEqual(expected[0][0], Gf.Range3d(Gf.Vec3d(-2), Gf.Vec3d(2)))
        self.assertEqual(expected[0][1], UsdGeom.Tokens.bounds)
        stage = self._save_stage(viewer)
        for path, data in zip(paths, expected, strict=True):
            self.assertTrue(UsdGeom.Sphere.Get(stage, path))
            self.assertFalse(stage.GetPrimAtPath(path).IsInstance())
            self.assertEqual(model_data(stage, path), data)

    def test_preserve_unapplied_model_properties(self):
        """Keep model properties even when a prim has no model kind or applied API."""
        from pxr import Gf, Sdf, Vt

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        values = {
            "model:drawMode": "cards",
            "model:applyDrawMode": True,
            "model:drawModeColor": Gf.Vec3f(0.2, 0.3, 0.4),
            "model:cardGeometry": "box",
            "model:cardVisibility": "full",
        }
        authored = {}
        for i, name in enumerate(UsdGeom.ModelAPI.GetSchemaAttributeNames()):
            path = f"/root/shape_{i}"
            viewer.log_geo(path.removeprefix("/root"), newton.GeoType.SPHERE, (0.5,), 0, True)
            viewer.log_instances(f"/copies_{i}", path.removeprefix("/root"), xforms, None, None, None)
            prim = viewer.stage.GetPrimAtPath(path)
            api = UsdGeom.ModelAPI(prim)
            suffix = name.split(":")[1]
            create = getattr(api, f"CreateModel{suffix[0].upper()}{suffix[1:]}Attr")
            attr = create()
            value = values.get(name, Sdf.AssetPath("card.png"))
            attr.Set(value)
            authored[path] = (name, attr.Get())

        for name in ("extentsHint", "constraintTargets:attachment"):
            i = len(authored)
            path = f"/root/shape_{i}"
            viewer.log_geo(path.removeprefix("/root"), newton.GeoType.SPHERE, (0.5,), 0, True)
            viewer.log_instances(f"/copies_{i}", path.removeprefix("/root"), xforms, None, None, None)
            api = UsdGeom.ModelAPI(viewer.stage.GetPrimAtPath(path))
            if name == "extentsHint":
                api.SetExtentsHint(Vt.Vec3fArray([Gf.Vec3f(-2), Gf.Vec3f(2)]))
            else:
                api.CreateConstraintTarget("attachment").GetAttr().Set(Gf.Matrix4d(1))
            attr = viewer.stage.GetPrimAtPath(path).GetAttribute(name)
            authored[path] = (name, attr.Get())

        stage = self._save_stage(viewer)
        for i, (path, (name, value)) in enumerate(authored.items()):
            with self.subTest(property=name):
                self.assertTrue(UsdGeom.Sphere.Get(stage, path))
                self.assertEqual(stage.GetPrimAtPath(path).GetAttribute(name).Get(), value)
                self.assertFalse(stage.GetPrimAtPath(f"/root/copies_{i}/instance_0").IsInstance())

    def test_preserve_unapplied_collection_and_proxy(self):
        """Keep hierarchy associations on their original owning prims."""
        from pxr import Gf, Kind, Sdf, Vt

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for name in ("render_shape", "selection_shape", "ordinary"):
            viewer.log_geo(f"/{name}", newton.GeoType.SPHERE, (0.5,), 0, True)
            viewer.log_instances(f"/{name}_copies", f"/{name}", xforms, None, None, None)
        stage = viewer.stage
        root = stage.GetPrimAtPath("/root")
        Usd.ModelAPI(root).SetKind(Kind.Tokens.assembly)
        UsdGeom.ModelAPI(root).CreateModelDrawModeAttr(UsdGeom.Tokens.bounds)
        UsdGeom.ModelAPI(root).SetExtentsHint(Vt.Vec3fArray([Gf.Vec3f(-3), Gf.Vec3f(3)]))
        proxy = UsdGeom.Sphere.Define(stage, "/root/proxy")
        proxy.CreatePurposeAttr(UsdGeom.Tokens.proxy)
        render = UsdGeom.Imageable(stage.GetPrimAtPath("/root/render_shape"))
        render.CreatePurposeAttr(UsdGeom.Tokens.render)
        render.GetProxyPrimRel().SetTargets([proxy.GetPath()])
        collection = Usd.CollectionAPI(stage.GetPrimAtPath("/root/selection_shape"), "selection")
        collection.CreateIncludesRel().SetTargets([proxy.GetPath()])
        expected_proxy = [prim.GetPath() for prim in render.ComputeProxyPrim()]
        self.assertTrue(collection.ComputeMembershipQuery().IsPathIncluded(Sdf.Path("/root/proxy")))

        stage = self._save_stage(viewer)
        render = UsdGeom.Imageable(stage.GetPrimAtPath("/root/render_shape"))
        collection = Usd.CollectionAPI(stage.GetPrimAtPath("/root/selection_shape"), "selection")
        proxy_pair = render.ComputeProxyPrim()
        self.assertIsNotNone(proxy_pair)
        self.assertEqual([prim.GetPath() for prim in proxy_pair], expected_proxy)
        self.assertTrue(collection.ComputeMembershipQuery().IsPathIncluded(Sdf.Path("/root/proxy")))
        for name in ("render_shape", "selection_shape"):
            self.assertTrue(UsdGeom.Sphere.Get(stage, f"/root/{name}"))
            self.assertFalse(stage.GetPrimAtPath(f"/root/{name}_copies/instance_0").IsInstance())
        self.assertTrue(stage.GetPrimAtPath("/root/ordinary_copies/instance_0").IsInstance())
        root = stage.GetPrimAtPath("/root")
        self.assertEqual(UsdGeom.ModelAPI(root).ComputeModelDrawMode(), UsdGeom.Tokens.bounds)
        bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_], useExtentsHint=True).ComputeWorldBound(root)
        self.assertEqual(bounds.ComputeAlignedRange(), Gf.Range3d(Gf.Vec3d(-3), Gf.Vec3d(3)))

    def test_preserve_model_metadata_on_shared_geometry(self):
        """Protect declared model hierarchy on sources, instances, and wrapped children."""
        from pxr import Kind

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for name, geo_type, size in (
            ("source_kind", newton.GeoType.SPHERE, (0.5,)),
            ("instance_kind", newton.GeoType.SPHERE, (0.5,)),
            ("wrapped_asset", newton.GeoType.BOX, (0.5, 0.5, 0.5)),
        ):
            viewer.log_geo(f"/{name}", geo_type, size, 0, True)
            viewer.log_instances(f"/{name}_copies", f"/{name}", xforms, None, None, None)
        stage = viewer.stage
        Usd.ModelAPI(stage.GetPrimAtPath("/root")).SetKind(Kind.Tokens.assembly)
        Usd.ModelAPI(stage.GetPrimAtPath("/root/instance_kind_copies")).SetKind(Kind.Tokens.assembly)
        paths = ("/root/source_kind", "/root/instance_kind_copies/instance_0", "/root/wrapped_asset/geom")
        Usd.ModelAPI(stage.GetPrimAtPath(paths[0])).SetKind(Kind.Tokens.component)
        Usd.ModelAPI(stage.GetPrimAtPath(paths[1])).SetKind(Kind.Tokens.component)
        Usd.ModelAPI(stage.GetPrimAtPath(paths[2])).SetAssetName("box")

        stage = self._save_stage(viewer)
        for name in ("source_kind", "instance_kind", "wrapped_asset"):
            self.assertFalse(stage.GetPrimAtPath(f"/root/{name}_copies/instance_0").IsInstance())
        for path in paths[:2]:
            prim = stage.GetPrimAtPath(path)
            self.assertTrue(UsdGeom.Sphere(prim))
            self.assertEqual(Usd.ModelAPI(prim).GetKind(), Kind.Tokens.component)
        child = stage.GetPrimAtPath(paths[2])
        self.assertTrue(UsdGeom.Cube(child))
        self.assertEqual(Usd.ModelAPI(child).GetAssetName(), "box")

    @requires("PIL")
    def test_saved_texture_and_instance_material(self):
        """Preserve texture refresh, UVs, and instance opacity after export."""
        from PIL import Image

        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        larger = wp.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        uvs = wp.array([[0, 0], [1, 0], [0, 1]], dtype=wp.vec2)
        opacity = wp.array([0.25, 0.75], dtype=float)
        viewer.log_mesh("/shape", points, indices, uvs=uvs, texture=np.full((2, 2, 3), 255, np.uint8), hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None, opacities=opacity)
        viewer.begin_frame(1 / viewer.fps)
        viewer.log_mesh("/shape", larger, indices, uvs=uvs, texture=np.zeros((2, 2, 3), np.uint8), hidden=True)
        stage = self._save_stage(viewer)
        for i in range(2):
            root = stage.GetPrimAtPath(f"/root/copies/instance_{i}")
            self.assertTrue(root.IsInstance())
            geom = root.GetChild("geom")
            np.testing.assert_allclose(UsdGeom.PrimvarsAPI(geom).GetPrimvar("st").Get(), uvs.numpy())
            np.testing.assert_allclose(UsdGeom.Mesh(geom).GetPointsAttr().Get(1), larger.numpy())
            mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()
            shader = UsdShade.Shader(mat.GetPrim().GetChild("PreviewSurface"))
            self.assertAlmostEqual(shader.GetInput("opacity").Get(), opacity.numpy()[i])
            texture = UsdShade.Shader(mat.GetPrim().GetChild("DiffuseTexture"))
            with Image.open(texture.GetInput("file").Get().path) as im:
                self.assertFalse(np.any(np.array(im)))

    def test_preserve_direct_geometry_relationship(self):
        """Preserve relationships targeting a referenced geometry prim."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        viewer.stage.DefinePrim("/root/consumer").CreateRelationship("geometry").SetTargets(["/root/copies/instance_0"])
        stage = self._save_stage(viewer)
        self.assertTrue(UsdGeom.Sphere.Get(stage, "/root/copies/instance_0"))

    def test_preserve_scaled_child_override(self):
        """Preserve a local child scale override on an existing wrapped prototype."""
        from pxr import Gf

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)

        viewer.log_geo("/box", newton.GeoType.BOX, (0.5, 0.5, 0.5), 0, True, hidden=True)
        viewer.log_instances("/copies", "/box", xforms, None, None, None)
        child = viewer.stage.GetPrimAtPath("/root/copies/instance_0/geom")
        child.GetAttribute("xformOp:scale").Set(Gf.Vec3f(2, 2, 2), 0)
        stage = self._save_stage(viewer)
        self.assertEqual(
            tuple(stage.GetPrimAtPath("/root/copies/instance_0/geom").GetAttribute("xformOp:scale").Get(0)), (2, 2, 2)
        )
        self.assertEqual(
            tuple(stage.GetPrimAtPath("/root/copies/instance_1/geom").GetAttribute("xformOp:scale").Get(0)),
            (0.5, 0.5, 0.5),
        )

    def test_log_mesh_exports_canonical_normals(self):
        """Export imported normals on polygonal meshes without source subdivision."""
        from pxr import Usd

        viewer = self._make_viewer()
        viewer.begin_frame(0.0)

        for scheme in (None, UsdGeom.Tokens.none, UsdGeom.Tokens.bilinear, UsdGeom.Tokens.catmullClark):
            with self.subTest(scheme=scheme):
                stage = Usd.Stage.CreateInMemory()
                source = UsdGeom.Mesh.Define(stage, "/mesh")
                source.CreatePointsAttr([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                source.CreateFaceVertexCountsAttr([3])
                source.CreateFaceVertexIndicesAttr([0, 1, 2])
                if scheme is not None:
                    source.CreateSubdivisionSchemeAttr().Set(scheme)
                mesh = newton.usd.get_mesh(source.GetPrim(), load_normals=True, compute_inertia=False)

                name = f"/mesh_{scheme}"
                viewer.log_geo(name, newton.GeoType.MESH, (1.0, 1.0, 1.0), 0.0, True, mesh)

                mesh_prim = UsdGeom.Mesh.Get(viewer.stage, f"/root{name}")
                attr = mesh_prim.GetSubdivisionSchemeAttr()
                self.assertEqual(attr.Get(), UsdGeom.Tokens.none)
                np.testing.assert_allclose(mesh_prim.GetNormalsAttr().Get(viewer._frame_index), mesh.normals)

    def test_log_mesh_replaces_shading_on_reused_name(self):
        """Replace old subdivision and normals when a mesh name is reused."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        normals = wp.array([[0, 1, 0]] * 3, dtype=wp.vec3)
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                name = f"/reuse_{dynamic}"
                viewer.begin_frame(0.0)
                viewer.log_mesh(name, points, indices, normals=normals, dynamic=dynamic)
                prim = UsdGeom.Mesh.Get(viewer.stage, f"/root{name}")
                prim.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.bilinear)
                viewer.begin_frame(1.0)
                viewer.log_mesh(name, points, indices, dynamic=dynamic)
                self.assertEqual(prim.GetSubdivisionSchemeAttr().Get(), UsdGeom.Tokens.none)
                np.testing.assert_allclose(prim.GetNormalsAttr().Get(viewer._frame_index), [[0, 0, 1]] * 3)

    def test_log_mesh_replaces_split_topology_on_reused_name(self):
        """Replace a static prototype when sharp-to-smooth import changes topology."""
        from pxr import Usd

        viewer = self._make_viewer()
        stage = Usd.Stage.CreateInMemory()
        source = UsdGeom.Mesh.Define(stage, "/mesh")
        source.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
        source.CreateFaceVertexCountsAttr([3, 3])
        source.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 3, 1])
        for scheme in ("none", "catmullClark", "bilinear"):
            with self.subTest(scheme=scheme):
                source.CreateSubdivisionSchemeAttr(scheme)
                mesh = newton.usd.get_mesh(source.GetPrim(), load_normals=True, compute_inertia=False)
                viewer.begin_frame(0.0)
                viewer.log_geo("/mesh", newton.GeoType.MESH, (1, 1, 1), 0.0, True, mesh)
                exported = UsdGeom.Mesh.Get(viewer.stage, "/root/mesh")
                np.testing.assert_array_equal(exported.GetFaceVertexIndicesAttr().Get(), mesh.indices)
                np.testing.assert_allclose(exported.GetNormalsAttr().Get(viewer._frame_index), mesh.normals)

    def test_log_mesh_authors_extent_per_frame(self):
        """Author extent alongside deforming mesh points."""
        viewer = self._make_viewer()
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        frames = (
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            [[-1.0, 0.0, 0.0], [1.0, 0.0, 3.0], [0.0, 2.0, 0.0]],
        )
        for frame, points in enumerate(frames):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_mesh("/deforming", wp.array(points, dtype=wp.vec3), indices)

        stage = self._save_stage(viewer)
        mesh = UsdGeom.Mesh.Get(stage, "/root/deforming")
        extent = mesh.GetExtentAttr()
        self.assertEqual(mesh.GetPointsAttr().GetTimeSamples(), [0.0, 1.0])
        self.assertEqual(mesh.GetFaceVertexIndicesAttr().GetTimeSamples(), [])
        for frame, points in enumerate(frames):
            np.testing.assert_allclose(extent.Get(frame), [np.min(points, axis=0), np.max(points, axis=0)])

    def test_log_points_keeps_per_point_wp_vec3_colors_for_three_points(self):
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0]],
            dtype=wp.vec3,
        )
        colors = wp.array(
            [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]],
            dtype=wp.vec3,
        )

        viewer.begin_frame(0.0)
        path = viewer.log_points("/points_per_point", points, radii=0.01, colors=colors)

        points_prim = UsdGeom.Points.Get(viewer.stage, path)
        display_color = np.asarray(points_prim.GetDisplayColorAttr().Get(viewer._frame_index), dtype=np.float32)
        interpolation = UsdGeom.Primvar(points_prim.GetDisplayColorAttr()).GetInterpolation()

        self.assertEqual(interpolation, UsdGeom.Tokens.vertex)
        np.testing.assert_allclose(display_color, colors.numpy(), atol=1e-6)

    def test_reuses_existing_layer_for_same_output_path(self):
        """Keep a replacement recording intact when the previous viewer closes."""
        temp_file = tempfile.NamedTemporaryFile(suffix=".usda", delete=False)
        temp_file.close()
        self.addCleanup(lambda: os.path.exists(temp_file.name) and os.remove(temp_file.name))

        # Create first viewer and write some data into the stage.
        viewer1 = ViewerUSD(output_path=temp_file.name, num_frames=1, points_as_spheres=False)
        self.addCleanup(lambda: viewer1.close() if viewer1.stage is not None else None)
        self.addCleanup(lambda: setattr(viewer1, "output_path", ""))

        viewer1.begin_frame(0.0)
        points = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        colors = wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3)
        path = viewer1.log_points("/points_from_viewer1", points, radii=0.01, colors=colors)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer1.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer1.log_instances("/copies", "/shape", xforms, None, None, None)

        # Ensure the prim written by viewer1 is present before creating viewer2.
        prim_before = UsdGeom.Points.Get(viewer1.stage, path).GetPrim()
        self.assertTrue(prim_before.IsValid())

        # Create second viewer for the same output path; this should reuse the same
        # underlying layer and clear any previous contents.
        viewer2 = ViewerUSD(output_path=temp_file.name, num_frames=1, points_as_spheres=False)
        self.addCleanup(lambda: viewer2.close() if viewer2.stage is not None else None)
        self.addCleanup(lambda: setattr(viewer2, "output_path", ""))

        # Verify that the stage/layer reuse actually occurred.
        self.assertIsNotNone(viewer2.stage)
        self.assertIs(viewer1.stage.GetRootLayer(), viewer2.stage.GetRootLayer())

        # Verify that viewer2 cleared/overwrote viewer1's data.
        prim_after = UsdGeom.Points.Get(viewer2.stage, path).GetPrim()
        self.assertFalse(prim_after.IsValid())
        self.assertTrue(os.path.exists(temp_file.name))

        # Both viewers still hold the layer, including paths tracked by viewer1.
        viewer2.begin_frame(0.0)
        points_path = viewer2.log_points("/points", points, radii=0.01, colors=colors)
        viewer2.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer2.log_instances("/copies", "/shape", xforms, None, None, None)
        layer = viewer2.stage.GetRootLayer()
        recorded = layer.ExportToString()
        with open(temp_file.name, "rb") as file:
            persisted = file.read()
        # Superseded viewers may discard their model but cannot write to the replacement.
        viewer1.clear_model()
        self.assertFalse(viewer1.is_running())
        self.assertEqual(layer.ExportToString(), recorded)
        for operation in (
            lambda: viewer1.begin_frame(1.0),
            lambda: viewer1.log_state(None),
            lambda: viewer1.log_points("/stale", points),
            lambda: viewer1.log_lines("/stale", points, points, None),
            lambda: viewer1.log_geo("/stale", newton.GeoType.SPHERE, (1.0,), 0, True),
            lambda: viewer1.log_instances("/copies", "/shape", xforms, None, None, None),
            lambda: viewer1.log_instances_point_instancer("/batch", "/shape", xforms, None, None, None),
            lambda: viewer1.log_mesh("/stale", points, wp.array([0, 0, 0], dtype=wp.int32)),
            lambda: viewer1.set_model(None),
        ):
            with self.assertRaisesRegex(RuntimeError, "superseded"):
                operation()
        self.assertEqual(layer.ExportToString(), recorded)
        viewer1.close()
        self.assertIsNone(viewer1.stage)
        self.assertEqual(layer.ExportToString(), recorded)
        with open(temp_file.name, "rb") as file:
            self.assertEqual(file.read(), persisted)
        self.assertTrue(UsdGeom.Sphere.Get(viewer2.stage, "/root/shape"))
        self.assertFalse(viewer2.stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())

        viewer2.begin_frame(1.0 / viewer2.fps)
        viewer2.log_points("/points", wp.array([[1.0, 0.0, 0.0]], dtype=wp.vec3), radii=0.01, colors=colors)
        stage = self._save_stage(viewer2)
        positions = UsdGeom.Points.Get(stage, points_path).GetPointsAttr()
        self.assertEqual(positions.GetTimeSamples(), [0.0, 1.0])
        np.testing.assert_allclose(positions.Get(0), [[0, 0, 0]])
        np.testing.assert_allclose(positions.Get(1), [[1, 0, 0]])
        self.assertTrue(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())

    def test_superseded_viewer_preserves_replacement_layers(self):
        """Allow stale layer cleanup without clearing a replacement recording."""
        viewer = self._make_viewer()
        points = wp.array([[1, 2, 3]], dtype=wp.vec3)
        viewer.activate("shared")
        viewer.log_points("/points", points)
        replacement = ViewerUSD(output_path=viewer.output_path, points_as_spheres=False)
        self.addCleanup(lambda: replacement.close() if replacement.stage is not None else None)
        replacement.activate("shared")
        path = replacement.log_points("/points", points)
        recorded = replacement.stage.GetRootLayer().ExportToString()
        viewer.remove_layer("shared")
        viewer.clear_all_layers()
        self.assertEqual(replacement.stage.GetRootLayer().ExportToString(), recorded)
        stage = self._save_stage(replacement)
        viewer.clear_model()
        viewer.close()
        saved = Usd.Stage.Open(replacement.output_path)
        self.assertEqual(saved.GetRootLayer().ExportToString(), stage.GetRootLayer().ExportToString())
        np.testing.assert_array_equal(UsdGeom.Points.Get(saved, path).GetPointsAttr().Get(), points.numpy())

    def test_output_symlink_shares_recording_owner(self):
        """Keep a replacement opened through a symlink from being overwritten."""
        viewer = self._make_viewer()
        alias = os.path.join(viewer._test_work_dir, "alias.usda")
        try:
            os.symlink(viewer.output_path, alias)
        except OSError as exc:
            self.skipTest(f"Cannot create a symlink: {exc}")
        points = wp.array([[1, 2, 3]], dtype=wp.vec3)
        viewer.log_points("/old", points)
        replacement = ViewerUSD(output_path=alias, points_as_spheres=False)
        self.addCleanup(lambda: replacement.close() if replacement.stage is not None else None)
        self.assertIs(viewer.stage.GetRootLayer(), replacement.stage.GetRootLayer())
        path = replacement.log_points("/new", points)
        self._save_stage(replacement)
        viewer.close()
        saved = Usd.Stage.Open(alias)
        self.assertFalse(saved.GetPrimAtPath("/root/old"))
        np.testing.assert_array_equal(UsdGeom.Points.Get(saved, path).GetPointsAttr().Get(), points.numpy())

    def test_failed_recording_takeover_preserves_current_owner(self):
        """Keep the existing recorder usable if a new viewer cannot clear its layer."""
        from pxr import Tf

        viewer = self._make_viewer()
        layer = viewer.stage.GetRootLayer()
        layer.SetPermissionToEdit(False)
        try:
            with self.assertRaises(Tf.ErrorException):
                ViewerUSD(output_path=viewer.output_path)
        finally:
            layer.SetPermissionToEdit(True)
        self.assertTrue(viewer.is_running())
        points = wp.array([[1, 2, 3]], dtype=wp.vec3)
        path = viewer.log_points("/points", points)
        stage = self._save_stage(viewer)
        np.testing.assert_array_equal(UsdGeom.Points.Get(stage, path).GetPointsAttr().Get(), points.numpy())

    def test_failed_save_retains_finalized_recording(self):
        """Retry a failed save without allowing logging to overwrite finalized geometry."""
        from pxr import Tf

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        layer = viewer.stage.GetRootLayer()
        layer.SetPermissionToSave(False)
        try:
            with self.assertRaises(Tf.ErrorException):
                viewer.close()
        finally:
            layer.SetPermissionToSave(True)
        recorded = layer.ExportToString()
        self.assertFalse(viewer.is_running())
        with self.assertRaisesRegex(RuntimeError, "finalized"):
            viewer.log_geo("/shape", newton.GeoType.SPHERE, (2.0,), 0, True, hidden=True)
        viewer.clear_model()
        self.assertEqual(layer.ExportToString(), recorded)
        stage = self._save_stage(viewer)
        self.assertEqual(stage.GetRootLayer().ExportToString(), recorded)
        root = stage.GetPrimAtPath("/root/copies/instance_0")
        self.assertTrue(root.IsInstance())
        self.assertEqual(UsdGeom.Sphere(root.GetChild("geom")).GetRadiusAttr().Get(), 0.5)

    def test_close_saves_edit_locked_layer(self):
        """Save recorded data even when the root layer no longer permits optimization."""
        viewer = self._make_viewer()
        points = wp.array([[1, 2, 3]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        path = viewer.log_points("/points", points)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances("/copies", "/shape", xforms, None, None, None)
        layer = viewer.stage.GetRootLayer()
        recorded = layer.ExportToString()
        layer.SetPermissionToEdit(False)
        try:
            stage = self._save_stage(viewer)
        finally:
            if viewer.stage is not None:
                viewer.stage.GetRootLayer().SetPermissionToEdit(True)
        self.assertEqual(stage.GetRootLayer().ExportToString(), recorded)
        self.assertFalse(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())
        np.testing.assert_array_equal(UsdGeom.Points.Get(stage, path).GetPointsAttr().Get(0), points.numpy())

    def test_partial_texture_write_can_be_retried(self):
        """Keep failed exports unpublished so a retry writes a complete image."""
        from PIL import Image

        viewer = self._make_viewer()
        mesh_name = "/textured_mesh"
        points = wp.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        uvs = wp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=wp.vec2)
        texture = np.array(
            [
                [[255, 0, 0, 255], [0, 255, 0, 255]],
                [[0, 0, 255, 255], [255, 255, 255, 255]],
            ],
            dtype=np.uint8,
        )

        viewer.begin_frame(0.0)
        viewer.log_mesh(mesh_name, points, indices, uvs=uvs, texture=texture)
        viewer.log_instances(
            "/copy",
            mesh_name,
            wp.array([wp.transform_identity()], dtype=wp.transform),
            None,
            wp.array([[1, 1, 1]], dtype=wp.vec3),
            None,
        )
        tex_path = self._logged_texture_path(viewer, mesh_name)
        with open(tex_path, "rb") as published_file:
            published = published_file.read()

        real_save = Image.Image.save
        fail_next_save = True

        def partial_save(image, file_path, *args, **kwargs):
            nonlocal fail_next_save
            if not fail_next_save:
                return real_save(image, file_path, *args, **kwargs)
            fail_next_save = False
            buffer = io.BytesIO()
            kwargs.setdefault("format", "PNG")
            real_save(image, buffer, *args, **kwargs)
            partial_png = buffer.getvalue()
            with open(file_path, "wb") as partial_file:
                partial_file.write(partial_png[: len(partial_png) // 2])
            # Only the prototype export fails; an accidental instance retry would succeed.
            raise OSError("simulated crash mid-write")

        # Exports are named by content, so a crash can only hit a new image's file.
        replacement = np.ascontiguousarray(255 - texture)
        with mock.patch("PIL.Image.Image.save", partial_save), self.assertWarns(UserWarning):
            viewer.log_mesh(mesh_name, points, indices, uvs=uvs, texture=replacement)

        for path in ("/root/textured_mesh", "/root/copy/instance_0"):
            shader = self._get_bound_preview_surface(viewer.stage.GetPrimAtPath(path))
            self.assertFalse(shader.GetInput("diffuseColor").HasConnectedSource())

        with open(tex_path, "rb") as published_file:
            self.assertEqual(published_file.read(), published)
        leaked = sorted(name for name in os.listdir(viewer._test_work_dir) if name.endswith(".tmp"))
        self.assertEqual(leaked, [])
        self.assertEqual(
            sorted(name for name in os.listdir(viewer._test_work_dir) if name.endswith(".png")),
            [os.path.basename(tex_path)],
        )
        viewer.log_mesh(mesh_name, points, indices, uvs=uvs, texture=replacement)
        replacement_path = self._logged_texture_path(viewer, mesh_name)
        self.assertNotEqual(replacement_path, tex_path)
        with Image.open(replacement_path) as image:
            np.testing.assert_array_equal(np.asarray(image), replacement)

    def test_save_texture_atomic_cleans_up_tmp_on_failure(self):
        """A failure during the temp-file write must not leave a `.tmp` sibling behind."""
        viewer = self._make_viewer()
        tex_path = os.path.join(viewer._test_work_dir, "tex.png")
        tex_array = np.zeros((2, 2, 3), dtype=np.uint8)

        # Force os.replace to fail after the PNG has been written to the
        # temp file, so the finally cleanup branch in _save_texture_atomic
        # must run to remove the .tmp sibling.
        with mock.patch("newton._src.viewer.viewer_usd.os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                ViewerUSD._save_texture_atomic(tex_array, tex_path)

        leaked = [name for name in os.listdir(viewer._test_work_dir) if name.endswith(".tmp")]
        self.assertEqual(leaked, [])

    def test_log_points_treats_wp_float_triplet_as_single_constant_color(self):
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0]],
            dtype=wp.vec3,
        )
        color_triplet = wp.array([0.25, 0.5, 0.75], dtype=wp.float32)

        viewer.begin_frame(0.0)
        path = viewer.log_points("/points_constant", points, radii=0.01, colors=color_triplet)

        points_prim = UsdGeom.Points.Get(viewer.stage, path)
        display_color = np.asarray(points_prim.GetDisplayColorAttr().Get(viewer._frame_index), dtype=np.float32)
        interpolation = UsdGeom.Primvar(points_prim.GetDisplayColorAttr()).GetInterpolation()

        self.assertEqual(interpolation, UsdGeom.Tokens.constant)
        np.testing.assert_allclose(display_color, np.array([[0.25, 0.5, 0.75]], dtype=np.float32), atol=1e-6)

    def test_log_points_defaults_radii_when_omitted(self):
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0]],
            dtype=wp.vec3,
        )

        viewer.begin_frame(0.0)
        path = viewer.log_points("/points_default_radii", points)

        points_prim = UsdGeom.Points.Get(viewer.stage, path)
        widths = np.asarray(points_prim.GetWidthsAttr().Get(viewer._frame_index), dtype=np.float32)
        interpolation = UsdGeom.Primvar(points_prim.GetWidthsAttr()).GetInterpolation()

        self.assertEqual(interpolation, UsdGeom.Tokens.constant)
        np.testing.assert_allclose(widths, np.array([0.2], dtype=np.float32), atol=1e-6)

    def test_log_points_hides_existing_prim_with_empty_points_and_hidden(self):
        viewer = self._make_viewer()

        viewer.begin_frame(0.0)
        points = wp.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=wp.vec3)
        path = viewer.log_points("/particles", points, radii=0.01)

        points_prim = UsdGeom.Points.Get(viewer.stage, path)
        self.assertEqual(
            points_prim.GetVisibilityAttr().Get(viewer._frame_index),
            UsdGeom.Tokens.inherited,
        )

        viewer.begin_frame(1.0 / 60.0)
        empty = wp.empty(0, dtype=wp.vec3)
        viewer.log_points("/particles", empty, hidden=True)

        self.assertEqual(
            points_prim.GetVisibilityAttr().Get(viewer._frame_index),
            UsdGeom.Tokens.invisible,
        )

    def test_log_points_renders_as_point_instancer_by_default(self):
        temp_file = tempfile.NamedTemporaryFile(suffix=".usda", delete=False)
        temp_file.close()
        self.addCleanup(lambda: os.path.exists(temp_file.name) and os.remove(temp_file.name))
        viewer = ViewerUSD(output_path=temp_file.name, num_frames=1)
        self.addCleanup(viewer.close)
        self.addCleanup(lambda: setattr(viewer, "output_path", ""))

        viewer.begin_frame(0.0)
        points = wp.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
            dtype=wp.vec3,
        )
        path = viewer.log_points("/spheres", points, radii=0.05)

        instancer = UsdGeom.PointInstancer.Get(viewer.stage, path)
        self.assertTrue(instancer)
        self.assertFalse(UsdGeom.Points.Get(viewer.stage, path))
        sphere = UsdGeom.Sphere.Get(viewer.stage, path.AppendChild("sphere"))
        self.assertTrue(sphere)
        self.assertEqual(sphere.GetRadiusAttr().Get(), 1.0)

        scales = np.asarray(instancer.GetScalesAttr().Get(viewer._frame_index), dtype=np.float32)
        np.testing.assert_allclose(scales, np.full((3, 3), 0.05, dtype=np.float32), atol=1e-6)

        hidden_path = viewer.log_points("/spheres", None)
        self.assertEqual(hidden_path, path)
        self.assertEqual(instancer.GetVisibilityAttr().Get(viewer._frame_index), UsdGeom.Tokens.invisible)

    def test_log_instances_authors_display_opacity(self):
        """Author displayOpacity on individually referenced instances."""
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=wp.vec3)
        opacities = wp.array([0.25, 0.75], dtype=wp.float32)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/opacity_mesh", points, indices)
        viewer.log_instances("/opacity_instances", "/opacity_mesh", xforms, scales, None, None, opacities=opacities)

        for i, expected in enumerate((0.25, 0.75)):
            prim = viewer.stage.GetPrimAtPath(f"/root/opacity_instances/instance_{i}")
            display_opacity = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayOpacity")

            self.assertTrue(display_opacity)
            np.testing.assert_allclose(
                np.asarray(display_opacity.Get(viewer._frame_index), dtype=np.float32),
                np.array([expected], dtype=np.float32),
                atol=1e-6,
            )

    def test_log_instances_authors_preview_surface_opacity(self):
        """Author per-instance PreviewSurface appearance."""
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=wp.vec3)
        colors = wp.array([[0.2, 0.4, 0.6], [0.8, 0.3, 0.1]], dtype=wp.vec3)
        materials = wp.array([[0.25, 0.1, 0.0, 0.0], [0.75, 0.4, 0.0, 0.0]], dtype=wp.vec4)
        opacities = wp.array([0.25, 0.75], dtype=wp.float32)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/opacity_mesh", points, indices, roughness=0.1, metallic=0.7)
        viewer.log_instances("/inherited_instances", "/opacity_mesh", xforms, scales, None, None)
        viewer.log_instances(
            "/opacity_instances",
            "/opacity_mesh",
            xforms,
            scales,
            colors,
            materials,
            opacities=opacities,
        )

        for i, expected in enumerate((0.25, 0.75)):
            prim = viewer.stage.GetPrimAtPath(f"/root/opacity_instances/instance_{i}")
            shader = self._get_bound_preview_surface(prim)
            self.assertAlmostEqual(shader.GetInput("opacity").Get(), expected, places=6)

        shader0 = self._get_bound_preview_surface(viewer.stage.GetPrimAtPath("/root/opacity_instances/instance_0"))
        np.testing.assert_allclose(np.asarray(shader0.GetInput("diffuseColor").Get()), [0.2, 0.4, 0.6], atol=1e-6)
        self.assertAlmostEqual(shader0.GetInput("roughness").Get(), 0.25, places=6)
        self.assertAlmostEqual(shader0.GetInput("metallic").Get(), 0.1, places=6)

        viewer.log_instances("/default_instances", "/opacity_mesh", xforms, scales, colors, None)
        default_prim = viewer.stage.GetPrimAtPath("/root/default_instances/instance_0")
        default_shader = self._get_bound_preview_surface(default_prim)
        self.assertAlmostEqual(default_shader.GetInput("roughness").Get(), 0.5)
        self.assertAlmostEqual(default_shader.GetInput("metallic").Get(), 0.0)
        self.assertFalse(default_shader.GetInput("diffuseColor").HasConnectedSource())
        viewer.log_mesh(
            "/opacity_mesh",
            points,
            indices,
            uvs=wp.array([[0, 0], [1, 0], [0, 1]], dtype=wp.vec2),
            texture=np.full((2, 2, 3), 255, dtype=np.uint8),
        )
        for prim, roughness, metallic in (
            (default_prim, 0.5, 0.0),
            (viewer.stage.GetPrimAtPath("/root/opacity_instances/instance_0"), 0.25, 0.1),
            (viewer.stage.GetPrimAtPath("/root/inherited_instances/instance_0"), 0.1, 0.7),
        ):
            shader = self._get_bound_preview_surface(prim)
            self.assertAlmostEqual(shader.GetInput("roughness").Get(), roughness, places=6)
            self.assertAlmostEqual(shader.GetInput("metallic").Get(), metallic, places=6)
        default_shader = self._get_bound_preview_surface(default_prim)
        texture_source = default_shader.GetInput("diffuseColor").GetConnectedSource()
        self.assertIsNotNone(texture_source)
        self.assertEqual(texture_source[0].GetPrim().GetName(), "DiffuseTexture")

        other_points = wp.array(points.numpy() + np.array([2.0, 0.0, 0.0]), dtype=wp.vec3)
        uvs = wp.array([[0, 0], [1, 0], [0, 1]], dtype=wp.vec2)
        viewer.log_mesh("/other_mesh", other_points, indices, uvs=uvs, texture=np.zeros((2, 2, 3), dtype=np.uint8))
        previous_material, _ = UsdShade.MaterialBindingAPI(default_prim).ComputeBoundMaterial()
        # USD currently keeps the old prototype when a group name is reused.
        # A texture refresh must not apply the new prototype's material to it.
        viewer.log_instances("/default_instances", "/other_mesh", xforms, scales, None, None)
        viewer.log_mesh("/other_mesh", other_points, indices, uvs=uvs, texture=np.full((2, 2, 3), 127, dtype=np.uint8))
        current_material, _ = UsdShade.MaterialBindingAPI(default_prim).ComputeBoundMaterial()
        self.assertEqual(current_material.GetPath(), previous_material.GetPath())

    def test_log_instances_rejects_mismatched_opacity_count(self):
        """Reject opacity arrays that do not match instance count."""
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=wp.vec3)
        opacities = wp.array([0.25, 0.5, 0.75], dtype=wp.float32)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/opacity_mesh", points, indices)
        with self.assertRaisesRegex(ValueError, "Opacity arrays"):
            viewer.log_instances("/opacity_instances", "/opacity_mesh", xforms, scales, None, None, opacities=opacities)

    def test_log_mesh_authors_display_opacity(self):
        """Author displayOpacity on standalone meshes."""
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/opacity_mesh_standalone", points, indices, opacity=0.35)

        prim = viewer.stage.GetPrimAtPath("/root/opacity_mesh_standalone")
        display_opacity = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayOpacity")

        self.assertTrue(display_opacity)
        np.testing.assert_allclose(
            np.asarray(display_opacity.Get(viewer._frame_index), dtype=np.float32),
            np.array([0.35], dtype=np.float32),
            atol=1e-6,
        )

    def test_log_mesh_authors_double_sided_from_backface_culling(self):
        """Map disabled backface culling to double-sided USD meshes."""
        viewer = self._make_viewer()
        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/two_sided", points, indices, backface_culling=False)
        viewer.log_mesh("/single_sided", points, indices, backface_culling=True)

        two_sided = UsdGeom.Mesh.Get(viewer.stage, "/root/two_sided")
        single_sided = UsdGeom.Mesh.Get(viewer.stage, "/root/single_sided")
        self.assertTrue(two_sided.GetDoubleSidedAttr().Get())
        self.assertFalse(single_sided.GetDoubleSidedAttr().Get())

    def test_log_mesh_authors_preview_surface_opacity(self):
        """Author standalone PreviewSurface appearance."""
        viewer = self._make_viewer()

        points = wp.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)

        viewer.begin_frame(0.0)
        viewer.log_mesh(
            "/opacity_mesh_standalone",
            points,
            indices,
            opacity=0.35,
            color=(0.1, 0.2, 0.3),
            roughness=0.2,
            metallic=0.4,
        )

        prim = viewer.stage.GetPrimAtPath("/root/opacity_mesh_standalone")
        shader = self._get_bound_preview_surface(prim)

        self.assertAlmostEqual(shader.GetInput("opacity").Get(), 0.35, places=6)
        self.assertEqual(shader.GetInput("opacityMode").Get(), "transparent")
        self.assertAlmostEqual(shader.GetInput("opacityThreshold").Get(), 0.0, places=6)
        np.testing.assert_allclose(np.asarray(shader.GetInput("diffuseColor").Get()), [0.1, 0.2, 0.3], atol=1e-6)
        self.assertAlmostEqual(shader.GetInput("roughness").Get(), 0.2, places=6)
        self.assertAlmostEqual(shader.GetInput("metallic").Get(), 0.4, places=6)

    def test_viewer_rtx_accepts_opacity_arguments(self):
        """Keep ViewerRTX opacity parameters aligned with the common API."""
        log_mesh_params = inspect.signature(ViewerRTX.log_mesh).parameters
        log_instances_params = inspect.signature(ViewerRTX.log_instances).parameters

        self.assertIn("opacity", log_mesh_params)
        self.assertIn("opacities", log_instances_params)

    def test_viewer_rtx_compensates_preview_surface_opacity(self):
        """Compensate PreviewSurface opacity for RTX rendering layers."""
        viewer = ViewerRTX.__new__(ViewerRTX)
        viewer._uses_fractional_opacity = False

        self.assertAlmostEqual(viewer._preview_surface_opacity_value(1.0), 1.0, places=6)
        self.assertFalse(viewer._uses_fractional_opacity)

        opacity = viewer._preview_surface_opacity_value(0.35)

        self.assertLess(opacity, 0.35)
        self.assertAlmostEqual(1.0 - (1.0 - opacity) ** viewer._PREVIEW_SURFACE_OPACITY_LAYERS, 0.35, places=6)
        self.assertEqual(viewer._preview_surface_ior_value(0.35), 1.0)
        self.assertTrue(viewer._uses_fractional_opacity)

    def test_named_layers_write_distinct_prim_namespaces(self):
        viewer = self._make_viewer()

        viewer.activate("solverA")
        viewer.set_model(_build_box_model())
        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        viewer.activate("solverB")
        viewer.set_model(_build_box_model())
        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        prim_a = viewer.stage.GetPrimAtPath("/root/layers/solverA/model/shapes/shape_0/instance_0")
        prim_b = viewer.stage.GetPrimAtPath("/root/layers/solverB/model/shapes/shape_0/instance_0")

        self.assertTrue(prim_a.IsValid())
        self.assertTrue(prim_b.IsValid())

    def test_remove_layer_preserves_sibling_usd_prims(self):
        """Remove one layer's geometry and materials without touching its sibling."""
        viewer = self._make_viewer()

        viewer.activate("solverA")
        viewer.set_model(_build_box_model())
        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        viewer.activate("solverB")
        viewer.set_model(_build_box_model())
        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        prim_a = viewer.stage.GetPrimAtPath("/root/layers/solverA/model/shapes/shape_0/instance_0")
        prim_b = viewer.stage.GetPrimAtPath("/root/layers/solverB/model/shapes/shape_0/instance_0")
        material_a, _ = UsdShade.MaterialBindingAPI(prim_a).ComputeBoundMaterial()
        material_b, _ = UsdShade.MaterialBindingAPI(prim_b).ComputeBoundMaterial()
        material_a_path = material_a.GetPath()
        material_b_path = material_b.GetPath()

        viewer.remove_layer("solverA")

        prim_a = viewer.stage.GetPrimAtPath("/root/layers/solverA/model/shapes/shape_0/instance_0")
        prim_b = viewer.stage.GetPrimAtPath("/root/layers/solverB/model/shapes/shape_0/instance_0")

        self.assertFalse(prim_a.IsValid())
        self.assertTrue(prim_b.IsValid())
        self.assertFalse(viewer.stage.GetPrimAtPath(material_a_path).IsValid())
        self.assertTrue(viewer.stage.GetPrimAtPath(material_b_path).IsValid())

    def test_layer_visibility_hides_usd_instances(self):
        viewer = self._make_viewer()
        viewer.activate("solverA")
        viewer.set_model(_build_box_model())

        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        viewer.set_layer_visible("solverA", False)
        viewer.begin_frame(0.1)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        prim = viewer.stage.GetPrimAtPath("/root/layers/solverA/model/shapes/shape_0/instance_0")
        visibility = UsdGeom.Imageable(prim).GetVisibilityAttr().Get(viewer._frame_index)

        self.assertEqual(visibility, "invisible")

    def test_log_mesh_dynamic_time_samples_topology(self):
        """Time-sample changing mesh topology when dynamic is enabled."""
        viewer = self._make_viewer()

        points0 = wp.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=wp.vec3,
        )
        indices0 = wp.array([0, 1, 2], dtype=wp.int32)
        points1 = wp.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=wp.vec3,
        )
        indices1 = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/dynamic_mesh", points0, indices0, dynamic=True)
        viewer.begin_frame(1.0 / viewer.fps)
        viewer.log_mesh("/dynamic_mesh", points1, indices1, dynamic=True)

        mesh = UsdGeom.Mesh.Get(viewer.stage, viewer._get_path("/dynamic_mesh"))
        face_counts = mesh.GetFaceVertexCountsAttr()
        face_indices = mesh.GetFaceVertexIndicesAttr()

        self.assertEqual(list(face_counts.Get(0)), [3])
        self.assertEqual(list(face_indices.Get(0)), [0, 1, 2])
        self.assertEqual(list(face_counts.Get(1)), [3, 3])
        self.assertEqual(list(face_indices.Get(1)), [0, 1, 2, 0, 2, 3])

    def test_log_mesh_dynamic_recomputes_missing_normals(self):
        """Replace stale normals with generated normals on a dynamic update."""
        viewer = self._make_viewer()
        points = wp.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=wp.vec3,
        )
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        normals = wp.array([[0.0, 1.0, 0.0]] * 3, dtype=wp.vec3)

        viewer.begin_frame(0.0)
        viewer.log_mesh("/dynamic_mesh", points, indices, normals=normals, dynamic=True)
        viewer.begin_frame(1.0 / viewer.fps)
        viewer.log_mesh("/dynamic_mesh", points, indices, normals=None, dynamic=True)

        mesh = UsdGeom.Mesh.Get(viewer.stage, viewer._get_path("/dynamic_mesh"))
        self.assertEqual(len(mesh.GetNormalsAttr().Get(0)), 3)
        np.testing.assert_allclose(mesh.GetNormalsAttr().Get(1), [[0, 0, 1]] * 3)

    def test_log_geo_exports_gprims(self):
        """Write analytic shapes as Gprims and keep meshes for the rest."""
        viewer = self._make_viewer()
        viewer.begin_frame(0.0)
        viewer.log_geo("/sphere", newton.GeoType.SPHERE, (0.5,), 0.0, True)
        for geo_type in (newton.GeoType.CAPSULE, newton.GeoType.CYLINDER, newton.GeoType.CONE):
            viewer.log_geo(f"/{geo_type.name.lower()}", geo_type, (0.2, 0.3), 0.0, True)
        viewer.log_geo("/box", newton.GeoType.BOX, (0.1, 0.2, 0.3), 0.0, True)
        viewer.log_geo("/ellipsoid", newton.GeoType.ELLIPSOID, (0.1, 0.2, 0.3), 0.0, True)
        viewer.log_geo("/barrel", newton.GeoType.CYLINDER, (0.2, 0.3, 0.5), 0.0, True)
        viewer.log_geo("/plane", newton.GeoType.PLANE, (1.0, 1.0), 0.0, True)

        stage = viewer.stage
        self.assertAlmostEqual(UsdGeom.Sphere.Get(stage, "/root/sphere").GetRadiusAttr().Get(0), 0.5)
        for name, schema in (("capsule", UsdGeom.Capsule), ("cylinder", UsdGeom.Cylinder), ("cone", UsdGeom.Cone)):
            gprim = schema.Get(stage, f"/root/{name}")
            self.assertAlmostEqual(gprim.GetRadiusAttr().Get(0), 0.2, places=6)
            self.assertAlmostEqual(gprim.GetHeightAttr().Get(0), 0.6, places=6)
            self.assertEqual(gprim.GetAxisAttr().Get(), UsdGeom.Tokens.z)
        for name, schema in (("box", UsdGeom.Cube), ("ellipsoid", UsdGeom.Sphere)):
            gprim = schema.Get(stage, f"/root/{name}/geom")
            bound = gprim.ComputeLocalBound(0, UsdGeom.Tokens.default_).ComputeAlignedRange()
            np.testing.assert_allclose(bound.GetMax(), [0.1, 0.2, 0.3], rtol=1e-6)
        self.assertTrue(stage.GetPrimAtPath("/root/barrel").IsA(UsdGeom.Mesh))
        self.assertTrue(stage.GetPrimAtPath("/root/plane").IsA(UsdGeom.Mesh))

    def test_log_geo_replaces_prototype_of_another_type(self):
        """Re-log a name with a new type without stale children, and keep the unit ellipsoid default."""
        viewer = self._make_viewer()
        viewer.begin_frame(0.0)
        stage = viewer.stage

        viewer.log_geo("/shape", newton.GeoType.ELLIPSOID, (), 0.0, True)
        bound = UsdGeom.Sphere.Get(stage, "/root/shape/geom").ComputeLocalBound(0, UsdGeom.Tokens.default_)
        np.testing.assert_allclose(bound.ComputeAlignedRange().GetMax(), [1.0, 1.0, 1.0], rtol=1e-6)

        with self.assertWarns(NewtonWarning):
            viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0.0, True)
        self.assertTrue(stage.GetPrimAtPath("/root/shape").IsA(UsdGeom.Sphere))
        self.assertFalse(stage.GetPrimAtPath("/root/shape/geom"))

        with self.assertWarns(NewtonWarning):
            viewer.log_geo("/shape", newton.GeoType.PLANE, (1.0, 1.0), 0.0, True)
        self.assertTrue(stage.GetPrimAtPath("/root/shape").IsA(UsdGeom.Mesh))

        viewer.log_geo("/gprim", newton.GeoType.SPHERE, (0.5,), 0.0, True)
        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        with self.assertWarns(NewtonWarning):
            viewer.log_mesh("/gprim", points, indices)
        self.assertTrue(stage.GetPrimAtPath("/root/gprim").IsA(UsdGeom.Mesh))

    def test_log_geo_replaces_scaled_prototype_of_another_type(self):
        """Swapping box and ellipsoid replaces the prototype instead of keeping the old scale samples."""
        viewer = self._make_viewer()
        stage = viewer.stage
        viewer.begin_frame(0.0)
        viewer.log_geo("/shape", newton.GeoType.BOX, (0.1, 0.2, 0.3), 0.0, True)

        for frame, (geo_type, schema) in enumerate(
            ((newton.GeoType.ELLIPSOID, UsdGeom.Sphere), (newton.GeoType.BOX, UsdGeom.Cube)), start=1
        ):
            viewer.begin_frame(frame / viewer.fps)
            with self.assertWarns(NewtonWarning):
                viewer.log_geo("/shape", geo_type, (0.4, 0.5, 0.6), 0.0, True)
            gprim = stage.GetPrimAtPath("/root/shape/geom")
            self.assertTrue(gprim.IsA(schema))
            # The replacement's first sample also holds for earlier frames.
            bound = schema(gprim).ComputeLocalBound(0, UsdGeom.Tokens.default_).ComputeAlignedRange()
            np.testing.assert_allclose(bound.GetMax(), [0.4, 0.5, 0.6], rtol=1e-6)

    def test_log_geo_drops_appearance_of_replaced_mesh(self):
        """A Gprim replacing a colored mesh prototype does not inherit the mesh's appearance."""
        viewer = self._make_viewer()
        viewer.begin_frame(0.0)
        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        viewer.log_mesh("/shape", points, indices, color=(0.9, 0.1, 0.1), opacity=0.5)
        with self.assertWarns(NewtonWarning):
            viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0.0, True)

        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_instances("/instances", "/shape", xforms, None, None, None)
        instance = viewer.stage.GetPrimAtPath("/root/instances/instance_0")
        material, _binding = UsdShade.MaterialBindingAPI(instance).ComputeBoundMaterial()
        self.assertFalse(material)

    def test_log_geo_animates_gprim_size(self):
        """Re-logging a Gprim prototype keeps earlier sizes as time samples."""
        viewer = self._make_viewer()
        for frame, radius in ((0, 0.5), (1, 0.25)):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_geo("/sphere", newton.GeoType.SPHERE, (radius,), 0.0, True)
            viewer.log_geo("/box", newton.GeoType.BOX, (radius, radius, radius), 0.0, True)

        sphere = UsdGeom.Sphere.Get(viewer.stage, "/root/sphere")
        cube = UsdGeom.Cube.Get(viewer.stage, "/root/box/geom")
        for frame, radius in ((0, 0.5), (1, 0.25)):
            self.assertAlmostEqual(sphere.GetRadiusAttr().Get(frame), radius)
            np.testing.assert_allclose(sphere.GetExtentAttr().Get(frame)[1], [radius] * 3)
            bound = cube.ComputeLocalBound(frame, UsdGeom.Tokens.default_).ComputeAlignedRange()
            np.testing.assert_allclose(bound.GetMax(), [radius] * 3, rtol=1e-6)

    def test_log_shapes_instances_gprim_prototypes(self):
        """Render Gprim instances with their color while prototypes stay hidden."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_identity())], dtype=wp.transform)
        colors = wp.array([wp.vec3(0.9, 0.1, 0.1)], dtype=wp.vec3)

        viewer.begin_frame(0.0)
        viewer.log_shapes("/spheres", newton.GeoType.SPHERE, (0.5,), xforms, colors)
        viewer.log_shapes("/boxes", newton.GeoType.BOX, (0.1, 0.2, 0.3), xforms, colors)

        sphere = viewer.stage.GetPrimAtPath("/root/spheres/instance_0")
        cube = viewer.stage.GetPrimAtPath("/root/boxes/instance_0/geom")
        self.assertTrue(sphere.IsA(UsdGeom.Sphere))
        self.assertTrue(cube.IsA(UsdGeom.Cube))
        for prim in (sphere, cube):
            self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(0), UsdGeom.Tokens.inherited)
            color = UsdGeom.PrimvarsAPI(prim).FindPrimvarWithInheritance("displayColor").Get(0)
            np.testing.assert_allclose(color, [[0.9, 0.1, 0.1]], rtol=1e-6)
        bound = UsdGeom.Imageable(cube).ComputeWorldBound(0, UsdGeom.Tokens.default_).ComputeAlignedRange()
        np.testing.assert_allclose(bound.GetMin(), [0.9, 1.8, 2.7], rtol=1e-6)
        np.testing.assert_allclose(bound.GetMax(), [1.1, 2.2, 3.3], rtol=1e-6)
        for prototype in viewer.stage.GetPrimAtPath("/root/geometry").GetChildren():
            self.assertEqual(UsdGeom.Imageable(prototype).ComputeVisibility(0), UsdGeom.Tokens.invisible)

    def test_accumulated_frame_time_maps_to_consecutive_time_codes(self):
        """Author one time code per frame when time is accumulated from a float step."""
        num_frames = 32
        for steps_per_frame in (1, 2):
            with self.subTest(steps_per_frame=steps_per_frame):
                viewer = self._make_viewer()
                step_dt = 1.0 / (viewer.fps * steps_per_frame)
                sim_time = 0.0
                for step in range(num_frames * steps_per_frame):
                    viewer.begin_frame(sim_time)
                    points = wp.array([[float(step), 0.0, 0.0]], dtype=wp.vec3)
                    path = viewer.log_points("/points", points, radii=0.01)
                    viewer.end_frame()
                    sim_time += step_dt

                points_attr = UsdGeom.Points.Get(viewer.stage, path).GetPointsAttr()
                self.assertEqual([int(t) for t in points_attr.GetTimeSamples()], list(range(num_frames)))
                # Each time code holds the last step logged within its frame.
                last_steps = [int(points_attr.Get(frame)[0][0]) for frame in range(num_frames)]
                self.assertEqual(last_steps, [(frame + 1) * steps_per_frame - 1 for frame in range(num_frames)])
                self.assertEqual(viewer.stage.GetEndTimeCode(), num_frames - 1)

    def test_frame_time_maps_to_the_frame_containing_it(self):
        """Map negative, zero and fractional times to the time code of the frame that contains them."""
        viewer = self._make_viewer()
        frame_codes = [-2.0, -1.5, -1.0, 0.0, 0.5]
        for step, frame_code in enumerate(frame_codes):
            viewer.begin_frame(frame_code / viewer.fps)
            points = wp.array([[float(step), 0.0, 0.0]], dtype=wp.vec3)
            path = viewer.log_points("/points", points, radii=0.01)
            viewer.end_frame()

        points_attr = UsdGeom.Points.Get(viewer.stage, path).GetPointsAttr()
        self.assertEqual([int(t) for t in points_attr.GetTimeSamples()], [-2, -1, 0])
        self.assertEqual([int(points_attr.Get(code)[0][0]) for code in (-2, -1, 0)], [1, 2, 4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
