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
        self.addCleanup(viewer.close)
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

    def _save_stage(self, viewer):
        path = viewer.output_path
        viewer.close()
        return Usd.Stage.Open(path)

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

        extent = UsdGeom.Mesh.Get(viewer.stage, "/root/deforming").GetExtentAttr()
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
        """Protect a replacement recording from the superseded viewer."""
        temp_file = tempfile.NamedTemporaryFile(suffix=".usda", delete=False)
        temp_file.close()
        self.addCleanup(lambda: os.path.exists(temp_file.name) and os.remove(temp_file.name))

        # Create first viewer and write some data into the stage.
        viewer1 = ViewerUSD(output_path=temp_file.name, num_frames=1, points_as_spheres=False)
        self.addCleanup(viewer1.close)
        self.addCleanup(lambda: setattr(viewer1, "output_path", ""))

        viewer1.begin_frame(0.0)
        points = wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3)
        colors = wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3)
        path = viewer1.log_points("/points_from_viewer1", points, radii=0.01, colors=colors)

        # Ensure the prim written by viewer1 is present before creating viewer2.
        prim_before = UsdGeom.Points.Get(viewer1.stage, path).GetPrim()
        self.assertTrue(prim_before.IsValid())

        # Create second viewer for the same output path; this should reuse the same
        # underlying layer and clear any previous contents.
        viewer2 = ViewerUSD(
            output_path=temp_file.name, fps=24, up_axis="Y", scaling=2.0, num_frames=1, points_as_spheres=False
        )
        self.addCleanup(viewer2.close)
        self.addCleanup(lambda: setattr(viewer2, "output_path", ""))

        # Verify that the stage/layer reuse actually occurred.
        self.assertIsNotNone(viewer2.stage)
        self.assertIs(viewer1.stage.GetRootLayer(), viewer2.stage.GetRootLayer())
        self.assertEqual(viewer2.stage.GetTimeCodesPerSecond(), 24.0)
        self.assertEqual(UsdGeom.GetStageUpAxis(viewer2.stage), "Y")
        np.testing.assert_array_equal(viewer2.root.GetOrderedXformOps()[0].Get(), [2.0, 2.0, 2.0])

        # Verify that viewer2 cleared/overwrote viewer1's data.
        prim_after = UsdGeom.Points.Get(viewer2.stage, path).GetPrim()
        self.assertFalse(prim_after.IsValid())
        self.assertTrue(os.path.exists(temp_file.name))

        replacement = viewer2.log_points("/replacement", points)
        layer = viewer2.stage.GetRootLayer()
        recorded = layer.ExportToString()
        viewer1.clear_model()
        viewer1.close()
        self.assertEqual(layer.ExportToString(), recorded)
        stage = self._save_stage(viewer2)
        np.testing.assert_array_equal(UsdGeom.Points.Get(stage, replacement).GetPointsAttr().Get(), points.numpy())

    def test_failed_replacement_preserves_recording(self):
        """Keep the previous viewer usable when a same-path replacement fails to initialize."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        path = viewer.log_points("/points", points)
        viewer.log_shapes("/spheres", newton.GeoType.SPHERE, 0.5, xforms)
        layer = viewer.stage.GetRootLayer()
        original = layer.ExportToString()

        with mock.patch.object(ViewerUSD, "set_model", side_effect=RuntimeError("initialization failed")):
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                ViewerUSD(output_path=viewer.output_path)
        self.assertEqual(layer.ExportToString(), original)

        viewer.begin_frame(1.0 / viewer.fps)
        moved = wp.array([[1, 0, 0]], dtype=wp.vec3)
        viewer.log_points("/points", moved)
        moved_xforms = wp.array([wp.transform((1, 0, 0), wp.quat_identity())], dtype=wp.transform)
        viewer.log_shapes("/spheres", newton.GeoType.SPHERE, 0.5, moved_xforms)
        stage = self._save_stage(viewer)
        attr = UsdGeom.Points.Get(stage, path).GetPointsAttr()
        np.testing.assert_array_equal(attr.Get(0), points.numpy())
        np.testing.assert_array_equal(attr.Get(1), moved.numpy())
        root = stage.GetPrimAtPath("/root/spheres/instance_0")
        self.assertTrue(root.IsInstance())
        translate = root.GetAttribute("xformOp:translate")
        np.testing.assert_array_equal(translate.Get(0), points.numpy()[0])
        np.testing.assert_array_equal(translate.Get(1), moved.numpy()[0])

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

        sphere = viewer.stage.GetPrimAtPath("/root/spheres/instance_0/geom")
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
        stage = self._save_stage(viewer)
        for name in ("spheres", "boxes"):
            root = stage.GetPrimAtPath(f"/root/{name}/instance_0")
            self.assertTrue(root.IsInstance())
            self.assertEqual(root.GetAttribute("xformOp:translate").GetTimeSamples(), [])
            self.assertEqual(UsdGeom.Imageable(root).ComputeVisibility(), "inherited")
        self.assertEqual(UsdGeom.Sphere.Get(stage, "/root/spheres/instance_0/geom").GetRadiusAttr().Get(), 0.5)

    def test_cached_geometry_preserves_animated_visibility_and_import(self):
        """Keep instance defaults independent of hidden cached geometry and import native shapes."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        points = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0]], dtype=np.float32)
        indices = np.array([0, 1, 2], dtype=np.int32)
        mesh = newton.Mesh(points, indices, compute_inertia=False)
        color = wp.array([[0.2, 0.5, 0.7]], dtype=wp.vec3)
        for frame in (0, 1):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_shapes("/spheres", newton.GeoType.SPHERE, 0.5, xforms, hidden=frame == 1)
            viewer.log_shapes("/meshes", newton.GeoType.MESH, (1, 1, 1), xforms, color, geo_src=mesh)
        stage = self._save_stage(viewer)
        root = stage.GetPrimAtPath("/root/spheres/instance_0")
        self.assertTrue(root.IsInstance())
        imageable = UsdGeom.Imageable(root)
        self.assertEqual(imageable.ComputeVisibility(), "inherited")
        self.assertEqual([imageable.ComputeVisibility(t) for t in (0, 0.5, 1)], ["inherited", "inherited", "invisible"])
        self.assertEqual(imageable.GetVisibilityAttr().GetTimeSamples(), [0.0, 1.0])
        for name, kind in (("spheres", newton.GeoType.SPHERE), ("meshes", newton.GeoType.MESH)):
            root = stage.GetPrimAtPath(f"/root/{name}/instance_0")
            self.assertTrue(root.IsInstance())
            builder = newton.ModelBuilder()
            builder.add_usd(viewer.output_path, root_path=f"/root/{name}")
            self.assertEqual(builder.shape_count, 1)
            self.assertEqual(builder.shape_type[0], kind)
            np.testing.assert_allclose(builder.shape_transform[0], xforms.numpy()[0])
            if kind == newton.GeoType.MESH:
                np.testing.assert_array_equal(builder.shape_source[0].vertices, points)
                np.testing.assert_array_equal(builder.shape_source[0].indices, indices)
                np.testing.assert_allclose(
                    builder.shape_color[0], newton.utils.color_linear_to_srgb(color.numpy()[0]), atol=1.0e-6
                )
            else:
                np.testing.assert_allclose(builder.shape_scale[0], (0.5, 0.0, 0.0))

    def test_direct_logging_retains_editable_geometry(self):
        """Keep manually logged prototype paths, descendant edits, and animated sizes."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)
        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        edited = wp.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        viewer.log_mesh("/parent", points, indices)
        viewer.log_mesh("/parent/child", points, indices)
        viewer.log_instances("/manual", "/parent", xforms, None, None, None)
        viewer.log_mesh("/manual/instance_0/child", edited, indices)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        viewer.log_instances("/overrides", "/shape", xforms, None, None, None)
        UsdGeom.Sphere.Get(viewer.stage, "/root/overrides/instance_0").GetRadiusAttr().Set(2.0, 0)
        viewer.log_points("/shape/geom", points)
        # A manually logged object in the geometry namespace must not be hidden by the cache.
        viewer.log_mesh("/geometry/sphere_0", points, indices)
        viewer.log_shapes("/cached", newton.GeoType.SPHERE, 0.5, xforms)
        viewer.begin_frame(1.0 / viewer.fps)
        viewer.log_geo("/shape", newton.GeoType.SPHERE, (0.75,), 0, True, hidden=True)
        viewer.log_instances("/overrides", "/shape", xforms, None, None, None, hidden=True)
        stage = self._save_stage(viewer)
        for i, expected in enumerate((edited, points)):
            root = stage.GetPrimAtPath(f"/root/manual/instance_{i}/child")
            meshes = [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if prim.IsA(UsdGeom.Mesh)]
            self.assertEqual(len(meshes), 1)
            np.testing.assert_array_equal(UsdGeom.Mesh(meshes[0]).GetPointsAttr().Get(0), expected.numpy())
            sphere = UsdGeom.Sphere.Get(stage, f"/root/overrides/instance_{i}")
            self.assertEqual(sphere.GetRadiusAttr().Get(0), 2.0 if i == 0 else 0.5)
            self.assertEqual(sphere.GetRadiusAttr().Get(), 1.0)
            self.assertEqual(sphere.ComputeVisibility(), "inherited")
            self.assertEqual([sphere.ComputeVisibility(t) for t in (0, 1)], ["inherited", "invisible"])
            self.assertTrue(sphere.GetPrim().GetChild("geom").IsA(UsdGeom.Points))
        manual = UsdGeom.Mesh.Get(stage, "/root/geometry/sphere_0")
        self.assertEqual(manual.ComputeVisibility(0), "inherited")
        self.assertEqual(manual.GetPointsAttr().GetTimeSamples(), [0.0])

    def test_custom_composition_skips_recording_optimization(self):
        """Preserve a recording when the caller introduces additional USD composition."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        for frame in (0, 1):
            viewer.begin_frame(frame / viewer.fps)
            viewer.log_shapes("/spheres", newton.GeoType.SPHERE, 0.5, xforms)
        source = viewer.stage.GetPrimAtPath("/root/spheres/instance_0")
        custom = viewer.stage.DefinePrim("/root/custom")
        custom.GetReferences().AddInternalReference(source.GetPath())
        custom.GetAttribute("visibility").Set("invisible", 1)
        stage = self._save_stage(viewer)
        root = stage.GetPrimAtPath(source.GetPath())
        self.assertFalse(root.IsInstance())
        self.assertEqual(UsdGeom.Imageable(root).GetVisibilityAttr().GetTimeSamples(), [0.0, 1.0])
        self.assertEqual(UsdGeom.Imageable.Get(stage, "/root/custom").ComputeVisibility(), "inherited")

    def test_cached_point_instancer_preserves_extent(self):
        """Use a hidden cached prototype in both native and point instancers."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)
        viewer.log_shapes("/copies", newton.GeoType.SPHERE, 0.5, xforms)
        mesh = next(iter(viewer._geometry_cache.values()))
        viewer.log_instances_point_instancer("/batch", mesh, xforms, None, None, None)
        viewer.log_geo("/direct", newton.GeoType.SPHERE, (0.25,), 0, True, hidden=True)
        viewer.log_instances("/manual", "/direct", xforms, None, None, None)
        stage = self._save_stage(viewer)
        self.assertTrue(stage.GetPrimAtPath("/root/copies/instance_0").IsInstance())
        manual = UsdGeom.Sphere.Get(stage, "/root/manual/instance_0")
        self.assertTrue(manual)
        self.assertFalse(manual.GetPrim().IsInstance())
        self.assertEqual(manual.GetRadiusAttr().GetTimeSamples(), [0.0])
        instancer = UsdGeom.PointInstancer.Get(stage, "/root/batch")
        np.testing.assert_allclose(instancer.ComputeExtentAtTime(0, 0), [[-0.5, -0.5, -0.5], [2.5, 0.5, 0.5]])
        self.assertEqual(instancer.GetPositionsAttr().GetTimeSamples(), [])

    def test_debug_motion_preserves_sample_times(self):
        """Preserve motion evaluated from sample times on points, lines and point instancers."""
        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0]], dtype=wp.vec3)
        ends = wp.array([[0, 0, 1]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_geo("/source", newton.GeoType.SPHERE, (0.5,), 0, True, hidden=True)
        for frame in (0, 2):
            viewer.begin_frame(frame / viewer.fps)
            viewer.points_as_spheres = False
            viewer.log_points("/points", points)
            viewer.points_as_spheres = True
            viewer.log_points("/spheres", points)
            viewer.log_points("/static", points)
            viewer.log_lines("/lines", points, ends, None)
            viewer.log_instances_point_instancer("/batch", "/source", xforms, None, None, None)

        point_geom = UsdGeom.Points.Get(viewer.stage, "/root/points")
        spheres = UsdGeom.PointInstancer.Get(viewer.stage, "/root/spheres")
        lines = UsdGeom.PointInstancer.Get(viewer.stage, "/root/lines")
        batch = UsdGeom.PointInstancer.Get(viewer.stage, "/root/batch")
        for frame in (0, 2):
            point_geom.GetVelocitiesAttr().Set([(1, 0, 0)], frame)
            spheres.GetVelocitiesAttr().Set([(0, 0, 0)], frame)
            spheres.GetAccelerationsAttr().Set([(2, 0, 0)], frame)
            lines.GetAngularVelocitiesAttr().Set([(0, 90, 0)], frame)
            batch.GetVelocitiesAttr().Set([(1, 0, 0)], frame)

        expected_points = np.asarray(point_geom.ComputePointsAtTime(1, 0))
        np.testing.assert_allclose(expected_points, [[1 / viewer.fps, 0, 0]], atol=1.0e-7)
        expected_transforms = {}
        for instancer in (spheres, lines, batch):
            expected = np.asarray(instancer.ComputeInstanceTransformsAtTime(1, 0))
            self.assertFalse(np.allclose(expected, np.asarray(instancer.ComputeInstanceTransformsAtTime(0, 0))))
            expected_transforms[instancer.GetPath()] = expected

        stage = self._save_stage(viewer)
        point_geom = UsdGeom.Points.Get(stage, "/root/points")
        self.assertEqual(point_geom.GetPointsAttr().GetTimeSamples(), [0.0, 2.0])
        np.testing.assert_allclose(point_geom.ComputePointsAtTime(1, 0), expected_points)
        for path, expected in expected_transforms.items():
            with self.subTest(path=path):
                instancer = UsdGeom.PointInstancer.Get(stage, path)
                self.assertEqual(instancer.GetPositionsAttr().GetTimeSamples(), [0.0, 2.0])
                np.testing.assert_allclose(instancer.ComputeInstanceTransformsAtTime(1, 0), expected)
        self.assertEqual(UsdGeom.PointInstancer.Get(stage, "/root/static").GetPositionsAttr().GetTimeSamples(), [])

    @requires("PIL")
    def test_cached_textured_mesh_instance_materials(self):
        """Keep cache-owned mesh UVs and per-instance material overrides on native instances."""
        viewer = self._make_viewer()
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        indices = np.array([0, 1, 2], dtype=np.int32)
        uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        texture = np.full((2, 2, 3), 127, dtype=np.uint8)
        mesh = newton.Mesh(points, indices, uvs=uvs, texture=texture, compute_inertia=False)
        transforms = wp.array(
            [wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform
        )
        colors = wp.array([[1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        materials = wp.array([[0.5, 0, 0, 1], [0.5, 0, 0, 0]], dtype=wp.vec4)
        viewer.log_shapes("/meshes", newton.GeoType.MESH, (1, 1, 1), transforms, colors, materials, geo_src=mesh)
        stage = self._save_stage(viewer)
        for i in range(2):
            root = stage.GetPrimAtPath(f"/root/meshes/instance_{i}")
            self.assertTrue(root.IsInstance())
            geom = root.GetChild("geom")
            np.testing.assert_array_equal(UsdGeom.PrimvarsAPI(geom).GetPrimvar("st").Get(), uvs)
            shader = self._get_bound_preview_surface(geom)
            self.assertEqual(shader.GetInput("diffuseColor").HasConnectedSource(), i == 0)
            if i == 1:
                np.testing.assert_allclose(shader.GetInput("diffuseColor").Get(), [0, 1, 0])

    def test_cached_geometry_with_local_descendant_override(self):
        """Keep an edited generated instance as a plain reference without changing its geometry."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity(), wp.transform((2, 0, 0), wp.quat_identity())], dtype=wp.transform)
        viewer.log_shapes("/copies", newton.GeoType.SPHERE, 0.5, xforms)
        UsdGeom.Sphere.Get(viewer.stage, "/root/copies/instance_0/geom").GetRadiusAttr().Set(2.0)
        stage = self._save_stage(viewer)
        for i, value in enumerate((2.0, 0.5)):
            root = stage.GetPrimAtPath(f"/root/copies/instance_{i}")
            self.assertEqual(root.IsInstance(), i == 1)
            self.assertEqual(UsdGeom.Sphere(root.GetChild("geom")).GetRadiusAttr().Get(), value)

    def test_recording_save_failure_preserves_samples(self):
        """Restore recording edits if saving fails and permit a later retry."""
        from pxr import Tf

        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_shapes("/sphere", newton.GeoType.SPHERE, 0.5, xforms)
        layer = viewer.stage.GetRootLayer()
        original = layer.ExportToString()
        layer.SetPermissionToSave(False)
        try:
            with self.assertRaises(Tf.ErrorException):
                viewer.close()
        finally:
            layer.SetPermissionToSave(True)
        self.assertEqual(layer.ExportToString(), original)
        # A retry can still log another frame before closing.
        viewer.begin_frame(1.0 / viewer.fps)
        viewer.log_shapes("/sphere", newton.GeoType.SPHERE, 0.5, xforms, hidden=True)
        stage = self._save_stage(viewer)
        root = UsdGeom.Imageable.Get(stage, "/root/sphere/instance_0")
        self.assertTrue(root.GetPrim().IsInstance())
        self.assertEqual([root.ComputeVisibility(t) for t in (0, 1)], ["inherited", "invisible"])

    def test_interrupted_finalization_preserves_samples(self):
        """Restore erased time samples when finalization is interrupted and recording resumes."""
        from pxr import Sdf

        viewer = self._make_viewer()
        points = wp.array([[0, 0, 0]], dtype=wp.vec3)
        for frame in (0, 2):
            viewer.begin_frame(frame / viewer.fps)
            path = viewer.log_points("/points", points)
        layer = viewer.stage.GetRootLayer()
        original = layer.ExportToString()
        erase_sample = Sdf.Layer.EraseTimeSample

        def interrupt(layer, path, time):
            erase_sample(layer, path, time)
            if path.name == "points" and time == 2.0:
                raise KeyboardInterrupt()

        with mock.patch.object(Sdf.Layer, "EraseTimeSample", interrupt), self.assertRaises(KeyboardInterrupt):
            viewer.close()
        self.assertEqual(layer.ExportToString(), original)

        viewer.begin_frame(4.0 / viewer.fps)
        moved = wp.array([[4, 0, 0]], dtype=wp.vec3)
        viewer.log_points("/points", moved)
        stage = self._save_stage(viewer)
        attr = UsdGeom.Points.Get(stage, path).GetPointsAttr()
        self.assertEqual(attr.GetTimeSamples(), [0.0, 2.0, 4.0])
        np.testing.assert_array_equal(attr.Get(0), points.numpy())
        np.testing.assert_array_equal(attr.Get(2), points.numpy())
        np.testing.assert_array_equal(attr.Get(4), moved.numpy())

    def test_close_saves_edit_locked_recording(self):
        """Save without optimization when a caller has locked the layer for editing."""
        viewer = self._make_viewer()
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        viewer.log_shapes("/sphere", newton.GeoType.SPHERE, 0.5, xforms)
        layer = viewer.stage.GetRootLayer()
        original = layer.ExportToString()
        layer.SetPermissionToEdit(False)
        try:
            stage = self._save_stage(viewer)
        finally:
            if viewer.stage is not None:
                viewer.stage.GetRootLayer().SetPermissionToEdit(True)
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)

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
