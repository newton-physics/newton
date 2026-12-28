# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import warp as wp

import newton
from newton._src.viewer.gl.frame_cache import FrameCache
from newton._src.viewer.gui.viewport import ViewportControls
from newton._src.viewer.gui.workspace import ViewerWorkspace
from newton._src.viewer.viewer import ViewerBase
from newton._src.viewer.viewer_rtx import ViewerRTX
from newton._src.viewer.viewer_viser import ViewerViser
from newton.tests.test_viewer_get_frame import _make_headless_viewer_gl_or_skip
from newton.tests.unittest_utils import requires
from newton.viewer import ViewerNull


class _RecordingViewer(ViewerNull):
    """Records every name passed to ``log_instances`` / ``log_mesh``.

    Used by the layer tests to verify that the active layer prefixes
    every backend object name with ``/layers/<layer_id>``.
    """

    def __init__(self):
        super().__init__(num_frames=1)
        self.instance_calls: list[tuple[str, bool]] = []
        self.instance_xforms: list[tuple[str, object]] = []
        self.mesh_calls: list[tuple[str, bool]] = []

    def log_instances(self, name, mesh, xforms, scales, colors, materials, hidden=False, opacities=None):
        self.instance_calls.append((name, hidden))
        if xforms is not None:
            self.instance_xforms.append((name, xforms.numpy().copy()))

    def log_mesh(
        self,
        name,
        points,
        indices,
        normals=None,
        uvs=None,
        texture=None,
        hidden=False,
        backface_culling=True,
        color=None,
        roughness=None,
        metallic=None,
        dynamic=False,
        opacity=None,
    ):
        self.mesh_calls.append((name, hidden))


def _build_box_model() -> newton.Model:
    """Build a minimal single-body model with one box shape."""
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


class _MinimalRTXViewer(ViewerRTX):
    """Minimal RTX instance for layer-management tests without OVRTX startup."""

    def __init__(self):
        self.gui = None
        self._write_lock = threading.RLock()
        self._recording_state = "recording"
        self._render_result = None
        self._render_products = None
        self._displayed_frame = FrameCache()
        self._rtx = None
        self._ovstage = None
        self._ovstage_attached = False
        self._ovstage_paths = None
        self._ovstage_queries = {}
        self._ovstage_ordinal = 0
        self._ovstage_population_dirty = False
        self._pending_transform_matrices = {}
        self._render_width = 640
        self._render_height = 480
        self._up_axis = "Z"
        ViewerBase.__init__(self)


class TestViewerLayers(unittest.TestCase):
    def test_gl_picking_ignores_hidden_particles(self) -> None:
        """Hidden particles cannot steal rigid hits, while visible cloth remains selectable."""
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        workspace = ViewerWorkspace(
            SimpleNamespace(
                _viewer=viewer,
                ui=SimpleNamespace(dpi_scale=1.0),
                console_capture=None,
                stop_following_selection=lambda: None,
            )
        )
        workspace.rect = (0, 0, 64, 48)
        for device in [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]:
            for kind in ("primary", "cloth"):
                with self.subTest(device=device, kind=kind):
                    builder = newton.ModelBuilder()
                    body = builder.add_body(xform=wp.transform((0, 1, 0), wp.quat_identity()))
                    builder.add_shape_sphere(body, radius=0.3)
                    points = ((-1, -1, -1), (1, -1, -1), (0, -1, 1)) if kind == "cloth" else ((0, -1, 0),)
                    for position in points:
                        builder.add_particle(pos=wp.vec3(position), vel=wp.vec3(0), mass=1.0, radius=0.1)
                    if kind == "cloth":
                        builder.add_triangle(0, 1, 2)
                    model = builder.finalize(device=device)
                    viewer.set_model(model)
                    workspace.bind()
                    viewer.show_triangles = True
                    workspace.selection_mode = "body" if kind == "cloth" else "particle"
                    viewer.set_camera((0, -4, 0), 0, 0)
                    viewer.camera.look_at((0, 0, 0))
                    for visible in (True, False, True):
                        viewer.show_particles = visible
                        viewer.begin_frame(0.0)
                        viewer.log_state(model.state())
                        workspace._ensure_tree()
                        viewer.end_frame()
                        workspace.select_from_screen(32, 24, lambda x, y: (x, y))
                        if kind == "cloth":
                            self.assertEqual(workspace.selected[0], "surface")
                        else:
                            self.assertEqual(workspace.selected, ("particle", 0) if visible else ("body", body))
                    if kind == "cloth":
                        viewer.show_particles = viewer.show_triangles = False
                        viewer.log_state(model.state())
                        workspace.select_from_screen(32, 24, lambda x, y: (x, y))
                        self.assertEqual(workspace.selected, ("body", body))

    def test_gl_hidden_particles_allocate_no_display_buffers(self) -> None:
        """Keep particle-only display buffers lazy until particles are shown."""
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        builder = newton.ModelBuilder()
        for i in range(4):
            builder.add_particle(pos=wp.vec3(float(i), 0.0, 0.0), vel=wp.vec3(0), mass=1.0, radius=0.1)
        viewer.set_model(builder.finalize(device="cpu"))
        state = viewer.model.state()
        viewer.show_particles = False
        viewer.log_state(state)
        self.assertIsNone(viewer._workspace_deformables)
        viewer.show_particles = True
        viewer.log_state(state)
        self.assertIsNotNone(viewer._workspace_deformables)

    def test_gl_viewport_modes_cover_all_model_layers(self) -> None:
        """Apply global modes and grids to inactive layers, including replacement models."""
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        controls = ViewportControls(SimpleNamespace(viewer=viewer))
        states = {}
        for name, size in (("large", 2.0), ("small", 0.1)):
            builder = newton.ModelBuilder()
            body = builder.add_body()
            builder.add_shape_box(
                body, hx=size, hy=size, hz=size, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False)
            )
            builder.add_shape_box(
                body,
                hx=size,
                hy=size,
                hz=size,
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False),
            )
            viewer.activate(name)
            viewer.set_model(builder.finalize(device="cpu"))
            states[name] = viewer.model.state()
            viewer.log_state(states[name])

        # Until the user picks a mode, the application's display settings apply.
        viewer.show_visual = False
        viewer.renderer.draw_wireframe = True
        controls.sync()
        self.assertFalse(viewer.show_visual)
        self.assertTrue(viewer.renderer.draw_wireframe)
        self.assertEqual(controls.mode, "wire")
        viewer.show_visual = True
        viewer.renderer.draw_wireframe = False
        controls._mode_chosen = True

        for mode in ("xray", "collision", "wire", "visual"):
            with self.subTest(mode=mode):
                controls.set_mode(mode)
                controls.sync()
                for name, state in states.items():
                    viewer.activate(name)
                    self.assertEqual(viewer.show_visual, mode in ("visual", "xray", "wire"))
                    self.assertEqual(viewer.show_collision, mode in ("collision", "xray"))
                    viewer.log_state(state)
                    roles = set()
                    for batch in viewer._shape_instances.values():
                        obj = viewer.objects[batch.name]
                        role = getattr(obj, "_physics_role", None)
                        roles.add(role)
                        self.assertEqual(obj._surface_grid, 1)
                        self.assertEqual(
                            obj.hidden, not (viewer.show_visual if role == "visual" else viewer.show_collision)
                        )
                    self.assertEqual(roles, {"visual", "collision"})
                if mode == "xray":
                    self.assertAlmostEqual(viewer.renderer._xray_inspection_radius, 2 * np.sqrt(3), places=5)
                    viewer.set_layer_visible("large", False)
                    controls.sync()
                    self.assertAlmostEqual(viewer.renderer._xray_inspection_radius, 0.1 * np.sqrt(3), places=5)
                    viewer.set_layer_visible("large", True)
                    controls.sync()
                viewer.begin_frame(0.0)
                viewer.end_frame()

        # Replacing an inactive model must refresh its roles without changing
        # the active model or the number of layers.
        viewer.activate("large")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        viewer.set_model(builder.finalize(device="cpu"))
        viewer.log_state(viewer.model.state())
        plane = next(iter(viewer._shape_instances.values()))
        viewer.activate("small")
        controls.set_mode("xray")
        controls.sync()
        self.assertEqual(viewer.objects[plane.name]._physics_role, "ground")
        self.assertEqual(viewer.objects[plane.name]._surface_grid, 2)
        self.assertAlmostEqual(viewer.renderer._xray_inspection_radius, 0.1 * np.sqrt(3), places=5)

        # Shape-property edits retain Model identity; their explicit
        # notification must invalidate the otherwise persistent sizing cache.
        viewer.model.shape_collision_radius.fill_(0.5)
        controls.invalidate_shapes()
        controls.sync()
        self.assertAlmostEqual(viewer.renderer._xray_inspection_radius, 0.5, places=5)

    def test_default_layer_uses_unprefixed_names(self):
        """Without activate(), object names remain unprefixed (legacy behavior)."""
        viewer = _RecordingViewer()
        viewer.set_model(_build_box_model())

        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        names = [n for n, _ in viewer.instance_calls]
        # Shape instance names should be /model/shapes/shape_N (no layer prefix).
        self.assertTrue(any(n.startswith("/model/shapes/") for n in names))
        self.assertFalse(any(n.startswith("/layers/") for n in names))

    def test_two_layers_get_distinct_prefixes(self):
        """Two activated layers emit names under their own ``/layers/<id>/`` namespace."""
        viewer = _RecordingViewer()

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

        prefixed_a = [n for n, _ in viewer.instance_calls if n.startswith("/layers/solverA/")]
        prefixed_b = [n for n, _ in viewer.instance_calls if n.startswith("/layers/solverB/")]
        self.assertTrue(prefixed_a, "expected at least one /layers/solverA/ object")
        self.assertTrue(prefixed_b, "expected at least one /layers/solverB/ object")
        # And no cross-contamination with the default namespace.
        unprefixed = [
            n for n, _ in viewer.instance_calls if not n.startswith("/layers/") and n.startswith("/model/shapes")
        ]
        self.assertFalse(unprefixed, "unexpected unprefixed shape names alongside named layers")

    def test_activate_preserves_state_across_switches(self):
        """Switching back to a layer restores its model and shape batches."""
        viewer = _RecordingViewer()

        viewer.activate("A")
        viewer.set_model(_build_box_model())
        model_a = viewer.model
        batches_a = viewer._shape_instances

        viewer.activate("B")
        viewer.set_model(_build_box_model())
        self.assertIsNot(viewer.model, model_a)
        self.assertIsNot(viewer._shape_instances, batches_a)

        viewer.activate("A")
        self.assertIs(viewer.model, model_a)
        self.assertIs(viewer._shape_instances, batches_a)

    def test_layer_owns_custom_state_from_snapshot(self):
        """Backend layer fields included in the snapshot route through the viewer."""

        class _CustomLayerStateViewer(_RecordingViewer):
            def _init_extra_layer_state(self, layer):
                super()._init_extra_layer_state(layer)
                layer.custom_cache = {}

        viewer = _CustomLayerStateViewer()

        viewer.activate("A")
        viewer.custom_cache["value"] = "A"
        cache_a = viewer.layer.custom_cache

        viewer.activate("B")
        viewer.custom_cache["value"] = "B"
        self.assertIsNot(viewer.custom_cache, cache_a)

        viewer.activate("A")
        self.assertIs(viewer.custom_cache, cache_a)
        self.assertEqual(viewer.custom_cache["value"], "A")

    def test_layer_runtime_fields_are_snapshotted(self):
        """Layer-owned runtime fields are an explicit allowlist."""
        viewer = _RecordingViewer()

        self.assertIn("model", viewer._layer_runtime_fields)
        self.assertIn("_shape_instances", viewer._layer_runtime_fields)
        self.assertNotIn("layer_id", viewer._layer_runtime_fields)
        self.assertNotIn("visible", viewer._layer_runtime_fields)
        self.assertNotIn("xform", viewer._layer_runtime_fields)

    def test_unseeded_self_attribute_is_viewer_global(self):
        """A self-only attribute should not become accidental layer state."""
        viewer = _RecordingViewer()

        viewer.activate("A")
        viewer.future_cache = "A"

        viewer.activate("B")
        viewer.future_cache = "B"

        viewer.activate("A")
        self.assertEqual(viewer.future_cache, "B")

    def test_set_layer_visible_hides_instances(self):
        """Hiding the active layer causes log_state to emit hidden=True for shapes."""
        viewer = _RecordingViewer()
        viewer.activate("solverA")
        viewer.set_model(_build_box_model())

        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()
        before_hidden = [hidden for name, hidden in viewer.instance_calls if "/model/shapes/" in name]
        self.assertIn(False, before_hidden, "first frame should render at least one visible shape")

        viewer.set_layer_visible("solverA", False)
        viewer.instance_calls.clear()
        viewer.begin_frame(0.01)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()
        after_hidden = [hidden for name, hidden in viewer.instance_calls if "/model/shapes/" in name]
        self.assertTrue(after_hidden, "hidden layer should still emit log_instances")
        self.assertTrue(all(after_hidden), "all shape instance calls must be hidden=True")

    def test_layer_transform_offsets_logged_state_instances(self):
        """Layer transforms are applied before instance transforms reach a backend."""
        viewer = _RecordingViewer()
        viewer.activate("solverA")
        viewer.set_model(_build_box_model())
        viewer.set_layer_transform("solverA", (2.0, 3.0, 4.0))

        viewer.begin_frame(0.0)
        viewer.log_state(viewer.model.state())
        viewer.end_frame()

        shape_xforms = [xforms for name, xforms in viewer.instance_xforms if "/model/shapes/" in name]
        self.assertTrue(shape_xforms, "expected at least one shape instance transform")
        self.assertEqual(tuple(shape_xforms[0][0][:3]), (2.0, 3.0, 5.0))

    def test_remove_layer(self):
        """Removing a layer drops it and falls back to the default."""
        viewer = _RecordingViewer()
        viewer.activate("X")
        self.assertIn("X", viewer.layers)
        viewer.remove_layer("X")
        self.assertNotIn("X", viewer.layers)
        # Active layer falls back to default sentinel.
        self.assertEqual(viewer.layer.name_prefix, "")

    def test_remove_inactive_layer_preserves_active(self):
        """Removing a non-active layer keeps the previously active layer active."""
        viewer = _RecordingViewer()
        viewer.activate("X")
        viewer.activate("Y")
        viewer.remove_layer("X")
        self.assertNotIn("X", viewer.layers)
        self.assertEqual(viewer._active_layer_id, "Y")

    def test_remove_layer_clears_backend_state(self):
        """remove_layer() should run clear_model() so the layer's resources
        are released by the backend, not just dropped from the registry."""

        clear_calls: list[str] = []

        class _ClearTrackingViewer(_RecordingViewer):
            def clear_model(self):
                # Record which layer owned the call when clear_model fires.
                clear_calls.append(self._active_layer_id)
                super().clear_model()

        viewer = _ClearTrackingViewer()
        viewer.activate("X")
        viewer.set_model(_build_box_model())
        clear_calls.clear()

        viewer.remove_layer("X")

        self.assertIn("X", clear_calls, "remove_layer must run clear_model under the removed layer")

    def test_clear_all_layers_clears_every_layer(self):
        """Full-scene clearing must release inactive layers, not only the active one."""
        clear_calls: list[str] = []

        class _ClearTrackingViewer(_RecordingViewer):
            def clear_model(self):
                clear_calls.append(self._active_layer_id)
                super().clear_model()

        viewer = _ClearTrackingViewer()
        for layer_id in ("A", "B", "C"):
            viewer.activate(layer_id)
            viewer.set_model(_build_box_model())
        clear_calls.clear()

        viewer.clear_all_layers()

        self.assertEqual(clear_calls, ["A", "B", "C", "__default__"])
        self.assertEqual(list(viewer.layers), ["__default__"])
        self.assertEqual(viewer.layer.name_prefix, "")

    @requires("pyglet")
    def test_rtx_remove_layer_with_sibling_fails_loudly(self):
        """RTX should not silently wipe sibling layers during clear_model()."""
        viewer = _MinimalRTXViewer()
        viewer.activate("A")
        viewer.activate("B")

        with self.assertRaisesRegex(RuntimeError, "other user layers"):
            viewer.remove_layer("A")

        self.assertIn("A", viewer.layers)
        self.assertIn("B", viewer.layers)

    @requires("pyglet")
    def test_rtx_borrowed_stage_disables_deformable_overlays(self):
        """Leave a borrowed stage's deformable presentation visible by itself."""
        viewer = _MinimalRTXViewer()
        viewer._borrowed_stage = object()
        viewer.clear_model()
        self.assertFalse(viewer.show_triangles)
        self.assertFalse(viewer.show_deformable_visual_meshes)

    @requires("pyglet")
    def test_rtx_deformable_state_hides_and_restores_geometry(self):
        """Queue current skinned points when a hidden runtime mesh is shown again."""
        builder = newton.ModelBuilder()
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        for point in vertices:
            builder.add_particle(tuple(point), (0, 0, 0), mass=1.0)
        builder.add_deformable_visual_mesh(vertices, [0, 1, 2], kind="particle", parent=[0, 1, 2])
        model = builder.finalize(device="cpu")
        state = model.state()
        viewer = _MinimalRTXViewer()
        viewer.clear_model()
        viewer.model = model
        viewer.device = model.device
        viewer._phase = viewer._PHASE_RENDER
        name = "/model/deformable_visual_meshes/mesh_0"
        viewer._mesh_prim_paths[name] = "/root" + name
        viewer._point_batch_paths["/model/particles"] = "/root/model/particles"
        viewer.show_deformable_visual_meshes = False
        viewer.log_state(state)
        self.assertFalse(viewer._pending_mesh_visibility[name])
        self.assertNotIn(name, viewer._pending_mesh_points)
        state.particle_q.assign(vertices + np.array([0, 0, 2], dtype=np.float32))
        viewer.show_deformable_visual_meshes = True
        viewer.log_state(state)
        self.assertTrue(viewer._pending_mesh_visibility[name])
        np.testing.assert_array_equal(viewer._pending_mesh_points[name], [[0, 0, 2], [1, 0, 2], [0, 1, 2]])

    @requires("pyglet")
    def test_rtx_clear_all_layers_allows_layered_scene_reset(self):
        """RTX can reset a complete layered scene while keeping single-layer clear guarded."""
        viewer = _MinimalRTXViewer()
        viewer.activate("A")
        viewer.activate("B")

        viewer.clear_all_layers()

        self.assertEqual(list(viewer.layers), ["__default__"])
        self.assertEqual(viewer.layer.name_prefix, "")

    def test_activate_rejects_default_layer_id(self):
        """The internal default-layer id is reserved for legacy unprefixed output."""
        viewer = _RecordingViewer()
        with self.assertRaises(ValueError):
            viewer.activate("__default__")

    def test_cannot_remove_default_layer(self):
        viewer = _RecordingViewer()
        with self.assertRaises(ValueError):
            viewer.remove_layer("__default__")

    def test_activate_rejects_empty_id(self):
        viewer = _RecordingViewer()
        with self.assertRaises(ValueError):
            viewer.activate("")

    def test_new_layer_activation_preserves_global_picking_enabled(self):
        """Creating a new layer must not reset the viewer-wide picking toggle."""
        viewer = _RecordingViewer()
        viewer.picking_enabled = False

        viewer.activate("solverA")

        self.assertFalse(viewer.picking_enabled)

    def test_default_layer_owns_orphan_layer_namespace_paths(self):
        """Default clear ownership includes /layers paths not claimed by a live layer."""
        viewer = _RecordingViewer()

        self.assertTrue(viewer._is_layer_owned_path("/layers/orphan/probe"))

    def test_log_shapes_user_name_is_layer_qualified(self):
        """Two layers calling log_shapes with the same user-supplied name
        must end up under their respective ``/layers/<id>/`` namespace so
        they do not overwrite each other in the backend."""

        viewer = _RecordingViewer()
        viewer.set_model(_build_box_model())  # required to estimate scene scale, etc.

        xforms = wp.array([wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())], dtype=wp.transform)

        viewer.activate("A")
        viewer.log_shapes("/user/probe", int(newton.GeoType.SPHERE), 1.0, xforms)
        viewer.activate("B")
        viewer.log_shapes("/user/probe", int(newton.GeoType.SPHERE), 1.0, xforms)

        names = [n for n, _ in viewer.instance_calls]
        self.assertIn("/layers/A/user/probe", names)
        self.assertIn("/layers/B/user/probe", names)


class TestViewerLayerBackends(unittest.TestCase):
    def _make_viser_viewer(self):
        captured_calls = {}

        class GuiHandle:
            def __init__(self, value=None, disabled=False):
                self.value = value
                self.disabled = disabled

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def on_update(self, callback):
                return callback

            def on_click(self, callback):
                return callback

            def remove(self):
                return None

        class Gui:
            def add_folder(self, _name, **_kwargs):
                return GuiHandle()

            def add_checkbox(self, _label, initial_value, **_kwargs):
                return GuiHandle(initial_value)

            def add_button(self, _label, **kwargs):
                return GuiHandle(disabled=kwargs.get("disabled", False))

        def add_mesh_simple(name, vertices, faces, color, wireframe, side):
            captured_calls["add_mesh_simple"] = {
                "name": name,
                "vertices": vertices,
                "faces": faces,
                "color": color,
                "wireframe": wireframe,
                "side": side,
            }
            return Mock()

        def add_batched_meshes_simple(
            name,
            vertices,
            faces,
            batched_positions,
            batched_wxyzs,
            batched_scales,
            batched_colors,
            batched_opacities,
            wireframe,
            lod,
        ):
            captured_calls["add_batched_meshes_simple"] = {
                "name": name,
                "vertices": vertices,
                "faces": faces,
                "batched_positions": batched_positions,
                "batched_wxyzs": batched_wxyzs,
                "batched_scales": batched_scales,
                "batched_colors": batched_colors,
                "lod": lod,
            }
            return Mock()

        scene = Mock()
        scene.captured_calls = captured_calls
        scene.add_mesh_simple = add_mesh_simple
        scene.add_batched_meshes_simple = add_batched_meshes_simple
        scene.add_light_ambient = Mock()
        scene.configure_environment_map = Mock()

        server = Mock()
        server.scene = scene
        server.gui = Gui()
        server.on_client_connect = Mock()
        server.on_client_disconnect = Mock()
        server.get_scene_serializer = Mock(return_value=None)
        server.get_clients = Mock(return_value={})
        server.stop = Mock()

        fake_viser = Mock()
        fake_viser.ViserServer = Mock(return_value=server)

        patches = [
            patch.object(ViewerViser, "_get_viser", return_value=fake_viser),
            patch("newton._src.viewer.viewer_viser.is_jupyter_notebook", return_value=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        viewer = ViewerViser(verbose=False)
        self.addCleanup(viewer.close)
        return viewer, scene

    def test_viser_log_mesh_uses_layer_namespace(self):
        viewer, scene = self._make_viser_viewer()
        viewer.activate("solverA")

        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.uint32)

        viewer.log_mesh("mesh", points, indices)

        self.assertIn("/layers/solverA/mesh", viewer._meshes)
        self.assertEqual(scene.captured_calls["add_mesh_simple"]["name"], "/layers/solverA/mesh")

    def test_viser_log_instances_uses_layer_namespace(self):
        viewer, scene = self._make_viser_viewer()
        viewer.activate("solverA")

        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.uint32)
        viewer.log_mesh("mesh", points, indices)

        xforms = wp.array([wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_identity())], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3)

        viewer.log_instances("instances", "mesh", xforms, scales, colors=None, materials=None)

        self.assertIn("/layers/solverA/instances", viewer._instances)
        self.assertEqual(
            scene.captured_calls["add_batched_meshes_simple"]["name"],
            "/layers/solverA/instances",
        )

    def test_viser_set_camera_preserves_orientation_when_omitted(self):
        """Verify set_camera keeps the last angle for each axis omitted as None.

        Covers omitting both angles, omitting only one, and passing an
        explicit 0.0 (which must be applied, not treated as missing).
        """
        viewer, _ = self._make_viser_viewer()

        viewer.set_camera(wp.vec3(4.0, 5.0, 6.0), pitch=20.0, yaw=90.0)
        self.assertEqual(viewer._camera_pitch, 20.0)
        self.assertEqual(viewer._camera_yaw, 90.0)

        viewer.set_camera(wp.vec3(7.0, 8.0, 9.0))
        self.assertEqual(viewer._camera_pitch, 20.0)
        self.assertEqual(viewer._camera_yaw, 90.0)

        viewer.set_camera(wp.vec3(0.0, 0.0, 0.0), pitch=-15.0)
        self.assertEqual(viewer._camera_pitch, -15.0)
        self.assertEqual(viewer._camera_yaw, 90.0)

        viewer.set_camera(wp.vec3(0.0, 0.0, 0.0), yaw=45.0)
        self.assertEqual(viewer._camera_pitch, -15.0)
        self.assertEqual(viewer._camera_yaw, 45.0)

        viewer.set_camera(wp.vec3(0.0, 0.0, 0.0), pitch=0.0, yaw=0.0)
        self.assertEqual(viewer._camera_pitch, 0.0)
        self.assertEqual(viewer._camera_yaw, 0.0)

        viewer.set_camera(wp.vec3(1.0, 1.0, 1.0))
        self.assertEqual(viewer._camera_pitch, 0.0)
        self.assertEqual(viewer._camera_yaw, 0.0)


if __name__ == "__main__":
    unittest.main()
