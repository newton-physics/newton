# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
import logging
import os
import sys
import time
import unittest
from importlib import import_module
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.viewer
from newton._src.viewer import viewer_gl
from newton._src.viewer.gl import opengl
from newton._src.viewer.gl.opengl import RendererGL
from newton._src.viewer.gui.viewport import ViewportControls
from newton._src.viewer.gui.workspace import ViewerWorkspace
from newton._src.viewer.kernels import compact
from newton._src.viewer.viewer_gl import ViewerGL
from newton._src.viewer.viewer_joint_selection import _JointDrawList
from newton._src.viewer.viewer_navigation import SelectionNavigation
from newton.tests.unittest_utils import import_pyglet_window, requires


def _viewer_gl_unavailable_error_types(test: unittest.TestCase) -> tuple[type[BaseException], ...]:
    try:
        __import__("pyglet")
    except ImportError as exc:
        test.skipTest(f"ViewerGL dependencies not available: {exc}")

    unavailable_errors = []
    for module_name, exception_names in (
        ("pyglet.gl", ("ConfigException", "ContextException")),
        ("pyglet.gl.lib", ("MissingFunctionException",)),
        ("pyglet.window", ("NoSuchConfigException", "NoSuchDisplayException")),
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        unavailable_errors.extend(
            exception_type
            for exception_name in exception_names
            if isinstance(exception_type := getattr(module, exception_name, None), type)
        )

    return tuple(dict.fromkeys(unavailable_errors))


def _is_viewer_gl_unavailable_error(test: unittest.TestCase, exc: Exception) -> bool:
    if isinstance(exc, _viewer_gl_unavailable_error_types(test)):
        return True

    # Some pyglet platform backends raise their own NoSuchDisplayException
    # while importing pyglet.window, before the window-level class exists.
    return type(exc).__module__.startswith("pyglet.") and type(exc).__name__ in {
        "ConfigException",
        "ContextException",
        "MissingFunctionException",
        "NoSuchConfigException",
        "NoSuchDisplayException",
    }


def _make_headless_viewer_gl_or_skip(test: unittest.TestCase, *, width: int = 64, height: int = 48):
    _viewer_gl_unavailable_error_types(test)

    try:
        return newton.viewer.ViewerGL(width=width, height=height, headless=True)
    except Exception as exc:
        if _is_viewer_gl_unavailable_error(test, exc):
            test.skipTest(f"ViewerGL display/backend not available: {exc}")
        raise


def _skip_on_software_renderer(test: unittest.TestCase) -> None:
    """Skip a pixel comparison on a software OpenGL renderer.

    Apple's software renderer, which hosted macOS CI runners use, drops ground
    triangles that pass behind the camera, even 32 m quads, so its frames do
    not show what the viewer draws.
    """
    from pyglet import gl

    renderer = ctypes.cast(gl.glGetString(gl.GL_RENDERER), ctypes.c_char_p).value.decode()
    if "software" in renderer.lower():
        test.skipTest(f"{renderer} drops triangles that pass behind the camera")


def _diag_state(viewer) -> dict:
    r, cam, gui = viewer.renderer, viewer.camera, viewer.gui
    ws = gui.workspace
    return {
        "rect": r._workspace_rect,
        "screen": (r._screen_width, r._screen_height),
        "window": tuple(r.window.get_size()),
        "framebuffer": tuple(r.window.get_framebuffer_size()),
        "camera": {
            "pos": [float(x) for x in cam.pos],
            "pitch": float(cam.pitch),
            "yaw": float(cam.yaw),
            "fov": float(cam.fov),
            "near": float(cam.near),
            "far": float(cam.far),
            "size": (cam.width, cam.height),
        },
        "show_ui": viewer.show_ui,
        "scene_rendered": viewer._scene_rendered,
        "splash": gui._loading_splash_active,
        "console_open": None if ws is None else ws.console.open,
        "viewport_visible": None if ws is None else ws.dockspace.viewport_visible,
        "selection": None if ws is None else sorted(map(str, ws.selection)),
        "selection_instances": len(r._selection_instances),
        "joint_triangles": r._joint_triangles is not None,
        "contact_labels": len(r._contact_labels),
        "msaa": (getattr(r, "msaa_samples", None), r._frame_msaa_fbo is not None),
        "flags": {
            name: getattr(r, name, None)
            for name in (
                "draw_sky",
                "draw_shadows",
                "draw_edges",
                "draw_wireframe",
                "_physics_xray",
                "_surface_grid_enabled",
            )
        },
        "objects": {name: bool(obj.hidden) for name, obj in viewer.objects.items()},
        "lines": len(viewer.lines or ()),
        "arrows": len(viewer.arrows or ()),
        "wireframe_shapes": len(viewer.wireframe_shapes or ()),
    }


def _diag_docked_capture(viewer, frame, images: dict, states: dict, times: list) -> None:
    """Temporary diagnostic: report and dump the captures of the docked capture test."""
    out = os.environ.get("NEWTON_DIAG_DIR")
    if not out:
        return
    from pyglet import gl

    def count(a, b):
        return int(np.any(np.abs(a.astype(np.int16) - b) > 3, axis=-1).sum())

    docked, full = images["docked"], images["full"]
    differs = np.any(np.abs(full.astype(np.int16) - docked) > 3, axis=-1)
    info = {
        "pid": os.getpid(),
        "n": int(differs.sum()),
        "shape": docked.shape,
        "renderer": ctypes.cast(gl.glGetString(gl.GL_RENDERER), ctypes.c_char_p).value.decode(),
        "version": ctypes.cast(gl.glGetString(gl.GL_VERSION), ctypes.c_char_p).value.decode(),
        "frame_seconds": times,
        "states": states,
    }
    ys, xs = np.nonzero(differs)
    if len(xs):
        info["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        for name in ("docked", "full"):
            colors, counts = np.unique(images[name][differs].reshape(-1, 3), axis=0, return_counts=True)
            top = np.argsort(-counts)[:8]
            info[f"{name}_colors"] = [(colors[i].tolist(), int(counts[i])) for i in top]

    # Is each capture stable when repeated?
    frame()
    images["full2"] = viewer.get_frame().numpy().copy()
    viewer.show_ui = True
    for _ in range(3):
        frame()
    states["docked2"] = _diag_state(viewer)
    images["docked2"] = viewer.get_frame().numpy().copy()
    images["docked3"] = viewer.get_frame().numpy().copy()
    viewer.show_ui = False
    frame()
    states["full3"] = _diag_state(viewer)
    images["full3"] = viewer.get_frame().numpy().copy()
    info["pairs"] = {
        f"{a}-{b}": count(images[a], images[b])
        for a, b in (
            ("docked", "full"),
            ("full", "full2"),
            ("full", "full3"),
            ("docked", "docked2"),
            ("docked2", "docked3"),
            ("docked2", "full3"),
            ("docked", "full3"),
            ("docked2", "full"),
        )
    }
    # Does the difference come back, and does it need the sky dome on the far plane?
    r = viewer.renderer
    clear = np.array([round(x * 255) for x in r.sky_upper])
    update = r._sky_shader.update

    def half_far(**kwargs):
        kwargs["camera_far"] *= 0.5
        update(**kwargs)

    def holes(image):
        return int(np.all(np.abs(image.astype(np.int16) - clear) <= 3, axis=-1).sum())

    info["holes"] = {name: holes(image) for name, image in images.items() if name != "displayed"}
    cycles = []
    try:
        for _ in range(6):
            for variant in ("normal", "no_sky", "half_sky"):
                r.draw_sky = variant != "no_sky"
                r._sky_shader.update = half_far if variant == "half_sky" else update
                viewer.show_ui = True
                for _ in range(3):
                    frame()
                a = viewer.get_frame().numpy().copy()
                viewer.show_ui = False
                frame()
                b = viewer.get_frame().numpy().copy()
                n = count(a, b)
                cycles.append((variant, n, holes(a), holes(b)))
                if n and f"{variant}_docked" not in images:
                    images[f"{variant}_docked"], images[f"{variant}_full"] = a, b
    finally:
        r.draw_sky = True
        del r._sky_shader.update
    info["cycles"] = cycles
    os.makedirs(out, exist_ok=True)
    tag = f"{os.getpid()}_{time.time_ns()}"
    print("DIAG " + json.dumps(info, default=str), file=sys.stderr, flush=True)
    with open(os.path.join(out, f"{tag}.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    if any(info["pairs"].values()) or any(n for _, n, _, _ in cycles):
        np.savez_compressed(os.path.join(out, f"{tag}.npz"), **images)


def _make_box_model(device: wp.DeviceLike):
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, color=(1.0, 0.0, 0.0))
    return builder.finalize(device=device)


class TestRenderingPauseGL(unittest.TestCase):
    def test_freeze_capture_resize_and_resume(self):
        """Keep an image stable through logging, resize, and UI-driven toggles."""
        with wp.ScopedDevice("cpu"):
            viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        model = _make_box_model("cpu")
        viewer.set_model(model)
        state = model.state()
        before = np.zeros((48, 64, 3), dtype=np.uint8)
        before[:24, :, 0] = 255
        before[24:, :, 1] = 255
        after = np.zeros_like(before)
        after[:, :, 2] = 255

        viewer.set_rendering_paused(True)
        viewer.begin_frame(0.0)
        viewer.end_frame()
        with self.assertRaisesRegex(RuntimeError, "displayed frame"):
            viewer.get_frame()
        viewer.set_rendering_paused(False)
        viewer.begin_frame(1.0)
        viewer.log_image("sensor", before, fullscreen=True)
        viewer.end_frame()
        reference = viewer.get_frame().numpy().copy()
        np.testing.assert_array_equal(reference, before)

        gui = mock.Mock(workspace_enabled=False, workspace=None, _frame_camera_pending=False)
        gui.prepare_frame.side_effect = lambda: viewer.set_rendering_paused(True)
        viewer.gui = gui
        viewer.begin_frame(2.0)
        viewer.log_state(state)
        with mock.patch.object(viewer.renderer, "render", wraps=viewer.renderer.render) as render:
            viewer.end_frame()
            render.assert_not_called()
        np.testing.assert_array_equal(viewer.get_frame().numpy(), reference)
        np.testing.assert_array_equal(viewer._displayed_frame.pixels()[::-1, :, :3], reference)
        gui.render_prepared_frame.assert_called_once()
        viewer.gui = None

        viewer.renderer.window.set_size(128, 96)
        viewer.renderer._on_window_resize(128, 96)
        viewer.begin_frame(3.0)
        viewer.log_image("sensor", after, fullscreen=True)
        viewer.end_frame()
        resized = viewer.get_frame().numpy()
        self.assertEqual(resized.shape, (96, 128, 3))
        np.testing.assert_array_equal(resized[10, 10], [255, 0, 0])
        np.testing.assert_array_equal(resized[80, 10], [0, 255, 0])

        viewer.set_rendering_paused(False)
        viewer.begin_frame(4.0)
        viewer.log_image("sensor", after, fullscreen=True)
        viewer.end_frame()
        np.testing.assert_array_equal(viewer.get_frame().numpy()[10, 10], [0, 0, 255])
        viewer.set_rendering_paused(True)
        viewer.clear_model()
        viewer.begin_frame(5.0)
        viewer.end_frame()
        self.assertTrue(viewer.is_rendering_paused())
        with self.assertRaises(RuntimeError):
            viewer.get_frame()


class _FakeGL:
    GL_PIXEL_PACK_BUFFER = 0x88EB
    GL_STREAM_READ = 0x88E1
    GL_PACK_ALIGNMENT = 0x0D05
    GL_FRAMEBUFFER = 0x8D40
    GL_RGB = 0x1907
    GL_UNSIGNED_BYTE = 0x1401

    GLuint = ctypes.c_uint
    GLsizeiptr = ctypes.c_size_t

    def __init__(self, pixels: np.ndarray):
        self.pixels = pixels
        self.bound_buffer = 0
        self.readback_count = 0

    def glGenBuffers(self, count, buffers):
        buffers[0] = 17

    def glBindBuffer(self, target, buffer):
        self.bound_buffer = int(buffer)

    def glBufferData(self, target, size, data, usage):
        pass

    def glPixelStorei(self, name, value):
        pass

    def glBindFramebuffer(self, target, framebuffer):
        pass

    def glReadPixels(self, x, y, width, height, pixel_format, pixel_type, data):
        pass

    def glGetBufferSubData(self, target, offset, size, data):
        if self.bound_buffer == 0:
            raise RuntimeError("pixel buffer must be bound during readback")
        ctypes.memmove(data, self.pixels.ctypes.data, self.pixels.nbytes)
        self.readback_count += 1


def _gl_gen_texture(gl: ModuleType) -> int:
    """Create a texture name with pyglet's GL bindings."""
    texture = gl.GLuint()
    gl.glGenTextures(1, ctypes.byref(texture))
    return texture.value


def _gl_get_integer(gl: ModuleType, name: int) -> int:
    """Read one integer of GL state with pyglet's GL bindings."""
    value = gl.GLint()
    gl.glGetIntegerv(name, ctypes.byref(value))
    return value.value


def _gl_read_rgba(gl: ModuleType, width: int, height: int) -> np.ndarray:
    """Read the bound framebuffer as bottom-up RGBA rows."""
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pixels.ctypes.data_as(ctypes.c_void_p))
    return pixels


class TestViewerGLGetFrame(unittest.TestCase):
    def test_contact_label_leaders_ignore_pixel_rounding(self) -> None:
        """Only displaced labels add leader geometry at integer or fractional DPI."""
        with wp.ScopedDevice("cpu"):
            viewer = _make_headless_viewer_gl_or_skip(self, width=400, height=300)
        self.addCleanup(viewer.close)
        viewer.set_camera(pos=(1.0, 1.0, 1.0), pitch=0.0, yaw=0.0)
        viewer.camera.look_at((0.0, 0.0, 0.0))
        point = ((0.013, 0.017, 0.0),)
        for scale in (1.0, 1.5, 2.0):
            viewer.renderer._contact_label_scale = scale
            for labels in ([(point, "1", False)], [(point, "1", False), (point, "2", True)]):
                viewer.renderer._contact_labels = labels
                viewer.begin_frame(0.0)
                viewer.end_frame()
                shader = viewer.renderer._contact_label_shader
                self.assertEqual(len(shader.layout), len(labels))
                if len(labels) == 1:
                    self.assertEqual(shader.count, 6)
                else:
                    self.assertGreater(shader.count, 12)

    def test_shape_graph_capture_requires_buffer_reuse(self) -> None:
        """One-shot States avoid capture; recurring buffers replay with current transforms."""
        if not wp.is_cuda_available():
            self.skipTest("CUDA graph capture requires CUDA")
        with wp.ScopedDevice("cuda:0"):
            viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        model = _make_box_model("cuda:0")
        viewer.set_model(model)
        states = [model.state() for _ in range(8)]
        with mock.patch.object(wp, "ScopedCapture", wraps=wp.ScopedCapture) as capture:
            for index, state in enumerate(states):
                state.body_q.assign([[index, 0, 0, 0, 0, 0, 1]])
                viewer.log_state(state)
                np.testing.assert_allclose(viewer._packed_world_xforms.numpy()[0, :3], [index, 0, 0])
            self.assertEqual(capture.call_count, 0)
            for index in range(6):
                state = states[-1 - index % 2]
                state.body_q.assign([[10 + index, 0, 0, 0, 0, 0, 1]])
                viewer.log_state(state)
                np.testing.assert_allclose(viewer._packed_world_xforms.numpy()[0, :3], [10 + index, 0, 0])
            self.assertEqual(capture.call_count, 2)
            self.assertLessEqual(len(viewer._shape_prepare_graphs), 4)

    def test_variant_batches_resize_and_clear(self) -> None:
        """Keep GL batches valid when variant switches grow or empty their instance lists."""
        variants = []
        for capsules in (False, True):
            variant = newton.ModelBuilder()
            visual = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
            body = variant.add_body()
            if capsules:
                for x in (-0.3, 0.3):
                    variant.add_shape_capsule(
                        body, xform=wp.transform((x, 0, 0), wp.quat_identity()), radius=0.1, half_height=0.6, cfg=visual
                    )
            else:
                variant.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5, cfg=visual)
            variants.append(variant)
        world = newton.ModelBuilder()
        world.add_body_variants(world.add_body(), variants)
        builder = newton.ModelBuilder()
        builder.replicate(world, 3)
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        controls = ViewportControls(SimpleNamespace(viewer=viewer))
        for device in [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]:
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                viewer.set_model(model)
                for choice, expected in (([0, 0, 0], 3), ([1, 0, 0], 4), ([1, 1, 1], 6), ([0, 0, 0], 3)):
                    flags = model.select_body_variants(wp.array(choice, dtype=int, device=device))
                    viewer.notify_model_changed(flags)
                    viewer.begin_frame(0.0)
                    viewer.log_state(model.state())
                    # Run the workspace's actual batch classification even in
                    # this hidden context, including empty and multi-shape batches.
                    controls.sync()
                    viewer.end_frame()
                    actual = 0
                    for batch in viewer._shape_instances.values():
                        count = len(batch.model_shapes)
                        instancer = viewer.objects.get(batch.name)
                        if count:
                            self.assertFalse(instancer.hidden)
                            self.assertEqual(instancer._physics_role, "visual")
                            self.assertGreaterEqual(instancer.num_instances, count)
                            actual += count
                            if batch.geo_type == newton.GeoType.CAPSULE:
                                np.testing.assert_allclose(
                                    batch.scales.numpy(), np.tile((0.1, 0.1, 0.6), (count, 1)), atol=1e-6
                                )
                        elif instancer is not None:
                            self.assertTrue(instancer.hidden)
                    self.assertEqual(actual, expected)

    def test_workspace_picking_and_selection_batches(self) -> None:
        """Pick and outline current plain, variant, and SDF instances through the workspace."""
        variant = newton.ModelBuilder()
        body = variant.add_body()
        variant.add_shape_sphere(body, radius=0.4)
        expanded = newton.ModelBuilder()
        body = expanded.add_body()
        for x in (0.0, 2.0):
            expanded.add_shape_sphere(body, xform=wp.transform((x, 0, 0), wp.quat_identity()), radius=0.4)
        builder = newton.ModelBuilder()
        builder.add_body_variants(builder.add_body(), [variant, expanded])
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
        for device in [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]:
            for variants in (False, True):
                with self.subTest(device=device, variants=variants):
                    model = (builder if variants else variant).finalize(device=device)
                    workspace.hide_properties_by_default(model)
                    viewer.set_model(model)
                    workspace.bind()
                    self.assertFalse(workspace.show_right)
                    for choice in (1, 0, 1) if variants else (0,):
                        if variants:
                            changed = model.select_body_variants(wp.array([choice], dtype=int, device=device))
                            viewer.notify_model_changed(changed)
                        viewer.begin_frame(0.0)
                        viewer.log_state(model.state())
                        viewer.end_frame()
                        for x in (0.0, 2.0):
                            viewer.set_camera((x, -3, 0), 0, 0)
                            viewer.camera.look_at((x, 0, 0))
                            workspace.select_from_screen(32, 24, lambda x, y: (x, y))
                            expected = ("body", 0) if x == 0 or (variants and choice == 1) else None
                            self.assertEqual(workspace.selected, expected)
                            if expected is not None:
                                self.assertTrue(workspace.show_right)
                            workspace._sync_selection_outline()
                            self.assertEqual(bool(viewer.renderer._selection_instances), expected is not None)

        if wp.is_cuda_available():
            with wp.ScopedDevice("cuda:0"):
                mesh = newton.Mesh.create_box(0.3, 0.3, 0.3)
                mesh.build_sdf(max_resolution=8)
                builder = newton.ModelBuilder()
                # A non-SDF shape in the selection must be skipped by the SDF lookup.
                plain = builder.add_shape_sphere(-1, radius=0.2)
                shapes = [
                    builder.add_shape_mesh(-1, mesh=mesh, xform=wp.transform((x, 0, 0), wp.quat_identity()))
                    for x in (1.0, 2.0)
                ]
                model = builder.finalize()
            viewer.set_model(model)
            workspace.bind()
            viewer.show_collision = True
            viewer.show_visual = False
            viewer.begin_frame(0.0)
            viewer.log_state(model.state())
            viewer.end_frame()
            workspace.select(("shape", plain))
            workspace.select(("shape", shapes[1]), toggle=True)
            workspace._sync_selection_outline()
            batch = next(iter(viewer._sdf_isomesh_instances.values()))
            self.assertIn((viewer.objects[batch.name], 1), viewer.renderer._selection_instances)

    def test_workspace_contact_selection_filter(self) -> None:
        """Filter every contact glyph by either selected witness without changing contact slots."""
        builder = newton.ModelBuilder()
        builder.begin_world()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.2)
        builder.add_shape_sphere(body, radius=0.3)
        builder.add_shape_sphere(builder.add_body(), radius=0.4)
        builder.add_shape_sphere(-1, radius=0.5)
        builder.add_body()  # Selecting a body with no shapes must show no contacts.
        builder.end_world()
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        gui = SimpleNamespace(
            _viewer=viewer,
            ui=SimpleNamespace(dpi_scale=1.0),
            console_capture=None,
            stop_following_selection=lambda: None,
            workspace_enabled=True,
        )
        workspace = ViewerWorkspace(gui)
        gui.workspace = workspace
        for device in [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]:
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                viewer.set_model(model)
                workspace.bind()
                state = model.state()
                contacts = newton.Contacts(4, 0, device=device)
                contacts.rigid_contact_count.assign([3])
                contacts.rigid_contact_shape0.assign([0, 1, 2, 0])
                contacts.rigid_contact_shape1.assign([2, 3, 3, 0])
                contacts.rigid_contact_normal.fill_(wp.vec3(0, 0, 1))
                solver = newton.solvers.SolverXPBD(model)
                obs = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
                obs.contact_f = wp.array(
                    [wp.spatial_vector(0, 0, 1, 0, 0, 0)] * 4, dtype=wp.spatial_vector, device=device
                )
                viewer.show_contacts = viewer.show_contact_forces = True

                def check(
                    expected: tuple[int, ...],
                    *,
                    contacts: newton.Contacts = contacts,
                    state: newton.State = state,
                    obs: newton.solvers.SolverBase.Observables = obs,
                ) -> None:
                    """Check the actual kernel outputs, including capacity beyond the live count."""
                    with mock.patch.object(viewer, "gui", gui):
                        viewer.log_contacts(contacts, state, observables=obs)
                    visible = np.zeros(4, dtype=bool)
                    visible[list(expected)] = True
                    for points in (
                        viewer._contact_points0,
                        viewer._contact_points1,
                        viewer._contact_opposing_points,
                        viewer._contact_force_starts,
                        viewer._contact_force_ends,
                    ):
                        np.testing.assert_array_equal(np.isfinite(points.numpy()).all(axis=1), visible)
                    scales = viewer._contact_disk_scales.numpy().reshape(4, 2, 3)
                    np.testing.assert_array_equal(np.any(scales != 0, axis=2), np.repeat(visible[:, None], 2, axis=1))

                check((0, 1, 2))
                workspace.select(("shape", 2))  # First or second witness must match.
                check((0, 2))
                self.assertTrue(viewer.contact_selection_only)
                with mock.patch.object(viewer, "gui", gui):
                    mask = viewer._get_contact_shape_mask()
                    self.assertIs(viewer._get_contact_shape_mask(), mask)
                workspace.select(("body", 0))
                check((0, 1))
                with viewer._track_display_options():
                    viewer.contact_selection_only = False
                with viewer._preserve_display_options(switching=True):
                    viewer.contact_selection_only = True
                self.assertFalse(viewer.contact_selection_only)
                check((0, 1, 2))
                viewer.contact_selection_only = True
                check((0, 1))
                workspace.select(("shape", 3), toggle=True)
                check((0, 1, 2))
                workspace.select(("body", 2))
                check(())
                workspace.select(("shape", 0))
                viewer._visible_worlds_mask = wp.array([0], dtype=int, device=device)
                check(())
                viewer._visible_worlds_mask = None
                check((0,))
                # Reordered live contact buffers must be filtered afresh on device.
                contacts.rigid_contact_shape0.assign([2, 1, 0, 0])
                contacts.rigid_contact_shape1.assign([3, 3, 2, 0])
                check((2,))
                workspace.select(("root", 0))
                check((0, 1, 2))
                workspace.select(None)
                check((0, 1, 2))
                workspace.select(("body", 0))
                gui.workspace_enabled = False
                check((0, 1, 2))
                gui.workspace_enabled = True

    def test_properties_panel_scene_default(self) -> None:
        """Scope the initial Properties layout to a model and prefer the user's toggle."""
        viewer = newton.viewer.ViewerNull()
        workspace = ViewerWorkspace(SimpleNamespace(_viewer=viewer, ui=None, console_capture=None))
        arm, other = (newton.ModelBuilder().finalize(device="cpu") for _ in range(2))
        workspace.hide_properties_by_default(arm)
        viewer.set_model(arm)
        self.assertFalse(workspace.show_right)
        viewer.set_model(other)
        self.assertTrue(workspace.show_right)

        workspace.show_right = True
        viewer.set_model(arm)
        self.assertTrue(workspace.show_right)
        workspace.show_right = False
        viewer.set_model(other)
        self.assertFalse(workspace.show_right)

        workspace._reset_panel_layout()
        self.assertTrue(workspace.show_right)
        viewer.set_model(arm)
        workspace.show_right = True
        workspace._reset_panel_layout()
        self.assertFalse(workspace.show_right)

    def test_workspace_variant_resource_notification(self) -> None:
        """Keep resource selection and metadata current through the public viewer notification."""
        mesh = newton.Mesh.create_box(0.3)
        mesh.texture = np.full((2, 2, 3), 255, dtype=np.uint8)
        textured = newton.ModelBuilder()
        textured.add_shape_mesh(textured.add_body(), mesh=mesh)
        plain = newton.ModelBuilder()
        plain.add_shape_sphere(plain.add_body(), radius=0.3)
        builder = newton.ModelBuilder()
        builder.add_body_variants(builder.add_body(), [textured, plain])
        builder.add_shape_sphere(builder.add_body(), radius=0.2)
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        gui = SimpleNamespace(
            _viewer=viewer,
            ui=SimpleNamespace(dpi_scale=1.0),
            console_capture=None,
            stop_following_selection=mock.Mock(),
        )
        workspace = ViewerWorkspace(gui)
        gui.workspace = workspace
        for device in [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]:
            with self.subTest(device=device):
                model = builder.finalize(device=device)
                viewer.set_model(model)
                workspace.bind()
                workspace.select(("body", 1))
                workspace.select(("shape_texture", 0), toggle=True)
                tree = workspace.tree
                tree.expanded.add(("shape", 0))
                flags = model.select_body_variants(wp.array([1, 0], dtype=int, device=device))
                # The hidden GL context uses the same notification dispatch as
                # the interactive viewer, without drawing a synthetic GUI.
                with mock.patch.object(viewer, "gui", gui):
                    viewer.notify_model_changed(flags)
                self.assertIs(workspace.tree, tree)
                self.assertEqual(workspace.selected, ("shape", 0))
                self.assertEqual(workspace.selection, {("shape", 0), ("body", 1)})
                self.assertNotIn(("shape_texture", 0), tree.labels)
                self.assertEqual(tree.meta[("shape", 0)]["type"], int(newton.GeoType.SPHERE))
                gui.stop_following_selection.reset_mock()
                flags = model.select_body_variants(wp.array([0, 0], dtype=int, device=device))
                with mock.patch.object(viewer, "gui", gui):
                    viewer.notify_model_changed(flags)
                self.assertEqual(workspace.selected, ("shape", 0))
                self.assertEqual(workspace.selection, {("shape", 0), ("body", 1)})
                self.assertIn(("shape", 0), tree.expanded)
                self.assertIn(("shape_texture", 0), tree.labels)
                self.assertIs(tree.resources.source(0), mesh)
                gui.stop_following_selection.assert_not_called()

    def test_point_prototypes_follow_model_device(self) -> None:
        """Reuse device-local point/splat meshes across CPU/CUDA model changes."""
        if not wp.is_cuda_available():
            self.skipTest("Device switching requires CUDA")
        with wp.ScopedDevice("cpu"):
            viewer = _make_headless_viewer_gl_or_skip(self)
        gaussian = newton.Gaussian(positions=np.array([[0.5, 0.0, 0.0]], dtype=np.float32))
        prototypes = {}
        try:
            for device in (wp.get_device("cpu"), wp.get_device("cuda:0"), wp.get_device("cpu")):
                viewer.set_model(_make_box_model(device))
                viewer.begin_frame(0.0)
                viewer.log_state(viewer.model.state())
                viewer.log_gaussian("splats", gaussian)
                viewer.end_frame()
                point = viewer.objects["/model/com"]
                splat = viewer.objects["splats"]
                self.assertEqual(point.device, device)
                self.assertEqual(splat.device, device)
                np.testing.assert_allclose(point.world_xforms.numpy()[0, 3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
                key = str(device)
                if key in prototypes:
                    self.assertIs(point.mesh, prototypes[key][0])
                    self.assertIs(splat.mesh, prototypes[key][1])
                prototypes[key] = (point.mesh, splat.mesh)
        finally:
            viewer.close()
        self.assertFalse(viewer._point_meshes)
        self.assertFalse(viewer._gaussian_meshes)

    def test_nonworkspace_viewers_leave_optional_kernels_lazy(self) -> None:
        """Headless and legacy viewers compile only the features their scenes use."""
        _viewer_gl_unavailable_error_types(self)
        modules = [
            wp.get_module(import_module(name).__name__)
            for name in (
                "newton._src.geometry.sdf_texture",
                "newton._src.geometry.raycast",
                "newton._src.sim.articulation",
                "newton._src.viewer.wind",
                "newton._src.viewer.viewer_navigation",
                "newton._src.viewer.viewer_history",
            )
        ]
        initialize_renderer = RendererGL.__init__

        def initialize_offscreen(renderer: RendererGL, **kwargs: object) -> None:
            kwargs["headless"] = True
            initialize_renderer(renderer, **kwargs)

        for headless in (True, False):
            with self.subTest(headless=headless):
                for module in modules:
                    module.unload()
                try:
                    with wp.ScopedDevice("cpu"), mock.patch.object(RendererGL, "__init__", initialize_offscreen):
                        viewer = ViewerGL(width=64, height=48, headless=headless, legacy_gui=True)
                except Exception as exc:
                    if _is_viewer_gl_unavailable_error(self, exc):
                        self.skipTest(f"ViewerGL display/backend not available: {exc}")
                    raise
                try:
                    if viewer.gui is not None and viewer.gui.is_available:
                        viewer.gui.ui.io.set_ini_filename("")
                    self.assertIsNone(viewer.renderer._selection_outline)
                    devices = [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]
                    for device in devices:
                        with self.subTest(device=device):
                            for module in modules:
                                self.assertFalse(module.execs, f"Eagerly loaded {module.name}")
                            viewer.set_model(_make_box_model(device))
                            for module in modules:
                                self.assertFalse(module.execs, f"Model binding loaded unused {module.name}")
                            # Lazy compilation must still support rendering and graph reuse.
                            state = viewer.model.state()
                            for frame in range(2):
                                viewer.begin_frame(float(frame))
                                viewer.log_state(state)
                                viewer.end_frame()
                            self.assertEqual(viewer.get_frame().shape[-1], 3)
                finally:
                    viewer.close()

    def test_gui_preloads_interaction_kernels(self) -> None:
        """First selection and particle filtering reuse startup-compiled CPU/CUDA modules."""
        try:
            __import__("imgui_bundle")
        except ImportError as exc:
            self.skipTest(f"Viewer UI dependencies not available: {exc}")
        _viewer_gl_unavailable_error_types(self)
        modules = [
            wp.get_module(import_module(f"newton._src.viewer.{name}").__name__)
            for name in (
                "viewer_navigation",
                "viewer_joint_selection",
                "viewer_deformables",
                "viewer_bvh",
                "viewer_history",
                "gui.collision",
                "gui.workspace",
                "kernels",
            )
        ]
        # Earlier tests may have launched these kernels. Discard only their
        # in-process executables so this test cannot pass because of test order.
        for module in modules:
            module.unload()
        initialize_renderer = RendererGL.__init__

        def initialize_offscreen(renderer: RendererGL, **kwargs: object) -> None:
            kwargs["headless"] = True
            initialize_renderer(renderer, **kwargs)

        try:
            with wp.ScopedDevice("cpu"), mock.patch.object(RendererGL, "__init__", initialize_offscreen):
                viewer = ViewerGL(width=800, height=600)
        except Exception as exc:
            if _is_viewer_gl_unavailable_error(self, exc):
                self.skipTest(f"ViewerGL display/backend not available: {exc}")
            raise
        self.addCleanup(viewer.close)
        self.assertTrue(viewer.gui.is_available)
        viewer.gui.ui.io.set_ini_filename("")
        self.assertIsNone(viewer.gui.workspace)
        for name in (
            "_selection_outline",
            "_selection_surface_shader",
            "_joint_shader",
            "_contact_label_shader",
            "_physics_contact_shader",
            "_surface_grid_shader",
            "_physics_collision_shader",
            "_physics_shell_shader",
            "_oit_resolve_shader",
            "_shape_transparent_shader",
        ):
            self.assertIsNotNone(getattr(viewer.renderer, name, None), f"{name} was not preloaded")
        self.assertIsNone(viewer.renderer._selection_outline.size)
        self.assertIsNone(viewer.renderer._oit_fbo)

        devices = [wp.get_device("cpu"), *wp.get_cuda_devices()[:1]]
        for device in devices:
            with self.subTest(device=device):
                # CPU compilation must finish in the constructor, before a
                # model or the first GUI frame. A model switch warms its device.
                if device.is_cuda:
                    viewer.set_model(_make_box_model(device))
                for module in modules:
                    self.assertTrue(
                        any(executable.device == device for executable in module.execs.values()),
                        f"{module.name} was not preloaded on {device}",
                    )
                executables = [dict(module.execs) for module in modules]
                if device.is_cpu:
                    viewer.set_model(_make_box_model(device))
                # Exercise navigation independently of draw-buffer creation.
                viewer._last_state = viewer.model.state()
                navigation = SelectionNavigation(
                    SimpleNamespace(viewer=viewer, model=viewer.model, _selection_shapes=(0,))
                )
                self.assertAlmostEqual(navigation(wp.vec3(0.5, 0, 0), wp.vec3(0.4, 0, 0), reference=1.0), 0.0625)

                mask = wp.array([1, 0, 1], dtype=int, device=device)
                offsets = wp.array([0, 1, 1], dtype=int, device=device)
                for dtype in (float, wp.vec3):
                    values = [1.0, 2.0, 3.0] if dtype is float else [(1.0, 2.0, 3.0)] * 3
                    source = wp.array(values, dtype=dtype, device=device)
                    output = wp.empty(2, dtype=dtype, device=device)
                    wp.launch(compact, dim=3, inputs=[source, mask, offsets, output], device=device)
                    np.testing.assert_array_equal(output.numpy(), source.numpy()[[0, 2]])
                # Adding a generic overload on first use invalidates the whole
                # module, even if load_module had already been called at startup.
                for module, before in zip(modules, executables, strict=True):
                    self.assertEqual(module.execs, before, f"{module.name} reloaded on first interaction")

        # Closing releases every preloaded inspection program, including the X-ray passes.
        renderer = viewer.renderer
        xray = [renderer._physics_collision_shader, renderer._physics_shell_shader]
        viewer.close()
        for name in RendererGL._INSPECTION_SHADERS:
            self.assertIsNone(getattr(renderer, name), f"{name} was not released")
        for shader in xray:
            self.assertIsNone(shader.shader_program)

    def test_gui_history_records_public_logging_calls(self) -> None:
        """Record logged frames through ViewerGL and replay them without the application's objects."""
        try:
            import imgui_bundle  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"Viewer UI dependencies not available: {exc}")
        _viewer_gl_unavailable_error_types(self)
        initialize_renderer = RendererGL.__init__

        def initialize_offscreen(renderer: RendererGL, **kwargs: object) -> None:
            kwargs["headless"] = True
            initialize_renderer(renderer, **kwargs)

        try:
            with wp.ScopedDevice("cpu"), mock.patch.object(RendererGL, "__init__", initialize_offscreen):
                viewer = ViewerGL(width=800, height=600)
        except Exception as exc:
            if _is_viewer_gl_unavailable_error(self, exc):
                self.skipTest(f"ViewerGL display/backend not available: {exc}")
            raise
        self.addCleanup(viewer.close)
        viewer.gui.ui.io.set_ini_filename("")
        model = _make_box_model("cpu")
        viewer.set_model(model)
        state = model.state()
        contacts = newton.Contacts(4, 0, device="cpu")
        lines = wp.array([(0.0, 0.0, 0.0)], dtype=wp.vec3, device="cpu")

        def frame(time: float) -> None:
            viewer.begin_frame(time)
            viewer.log_state(state)
            viewer.log_contacts(contacts, state)
            viewer.log_lines("trail", lines, lines, (1.0, 0.0, 0.0))
            viewer.end_frame()

        frame(0.0)
        history = viewer.gui.workspace.history
        self.assertIs(viewer._history, history)
        # Recording is opt-in, so the default live path takes no snapshots.
        self.assertFalse(history.recording)
        self.assertFalse(history.frames)
        history.set_recording(True)
        for step in range(3):
            state.body_q.fill_(wp.transform(wp.vec3(float(step), 0.0, 0.0), wp.quat_identity()))
            frame(step / 60)
        self.assertEqual(len(history.frames), 3)
        recorded = history.frames[0]
        layer = viewer._active_layer_id
        # Only the application's own calls are recorded, not lines drawn by log_contacts().
        self.assertEqual(set(recorded.arrays), {("lines", layer, "trail")})
        self.assertEqual(len(recorded.states), 1)
        self.assertEqual(len(recorded.contact_records), 1)

        # Replay displays the recorded frame for the same calls; stepping
        # advances playback and resumes only at the newest frame.
        history.select(0)
        viewer._paused = False
        frame(2 / 60)
        self.assertIsNot(viewer._last_state, state)
        np.testing.assert_allclose(viewer._last_state.body_q.numpy()[0, :3], [0, 0, 0])
        np.testing.assert_allclose(state.body_q.numpy()[0, :3], [2, 0, 0])
        self.assertEqual(len(history.frames), 3)
        self.assertFalse(viewer.should_step())
        self.assertEqual(history.index, 1)
        self.assertFalse(viewer.should_step())
        self.assertEqual(history.index, 2)
        self.assertTrue(viewer.should_step())
        frame(3 / 60)
        self.assertIs(viewer._last_state, state)
        self.assertEqual(len(history.frames), 4)

    def test_workspace_scene_capture_fills_frame(self) -> None:
        """Capture the scene at full window size while the workspace docks it in a viewport."""
        try:
            import imgui_bundle  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"Viewer UI dependencies not available: {exc}")
        _viewer_gl_unavailable_error_types(self)
        initialize_renderer = RendererGL.__init__

        def initialize_offscreen(renderer: RendererGL, **kwargs: object) -> None:
            kwargs["headless"] = True
            initialize_renderer(renderer, **kwargs)

        try:
            with wp.ScopedDevice("cpu"), mock.patch.object(RendererGL, "__init__", initialize_offscreen):
                viewer = ViewerGL(width=800, height=600)
        except Exception as exc:
            if _is_viewer_gl_unavailable_error(self, exc):
                self.skipTest(f"ViewerGL display/backend not available: {exc}")
            raise
        self.addCleanup(viewer.close)
        # The docked and full-window captures differ in which ground triangles
        # the software renderer drops behind the camera.
        _skip_on_software_renderer(self)
        viewer.gui.ui.io.set_ini_filename("")
        viewer.gui.ui.refresh_dpi(1.0)
        model = _make_box_model("cpu")
        viewer.set_model(model)
        state = model.state()
        viewer.set_camera(wp.vec3(4.0, -4.0, 3.0), pitch=-25.0, yaw=135.0)

        def frame() -> None:
            viewer.begin_frame(0.0)
            viewer.log_state(state)
            viewer.end_frame()

        diag = bool(os.environ.get("NEWTON_DIAG_DIR"))
        diag_states, diag_times = {}, []
        for _ in range(3):
            start = time.perf_counter()
            frame()
            diag_times.append(time.perf_counter() - start)
        _, _, width, height = viewer.renderer._workspace_rect
        self.assertLess(width * height, 0.8 * 800 * 600)
        if diag:
            diag_states["before_docked"] = _diag_state(viewer)
        docked = viewer.get_frame().numpy().copy()
        # The window as displayed, captured after the scene-only capture,
        # still shows the scene inside the docked viewport.
        displayed = viewer.get_frame(render_ui=True).numpy().copy()
        self.assertGreater(np.mean(np.any(displayed != docked, axis=-1)), 0.2)
        self.assertEqual((viewer.camera.width, viewer.camera.height), (width, height))

        # Without the workspace the scene fills the window; both captures match.
        viewer.show_ui = False
        start = time.perf_counter()
        frame()
        diag_times.append(time.perf_counter() - start)
        if diag:
            diag_states["before_full"] = _diag_state(viewer)
        full = viewer.get_frame().numpy().copy()
        differs = np.any(np.abs(full.astype(np.int16) - docked) > 3, axis=-1)
        if diag:
            images = {"docked": docked, "displayed": displayed, "full": full}
            _diag_docked_capture(viewer, frame, images, diag_states, diag_times)
        self.assertLess(np.mean(differs), 0.01)

    def test_gui_mode_and_legacy_callbacks(self) -> None:
        """Render the default workspace and opt-in legacy panels with real ImGui callbacks."""
        try:
            from imgui_bundle import imgui
        except ImportError as exc:
            self.skipTest(f"Viewer UI dependencies not available: {exc}")
        _viewer_gl_unavailable_error_types(self)
        initialize_renderer = RendererGL.__init__

        def initialize_offscreen(renderer: RendererGL, **kwargs: object) -> None:
            # Exercise ViewerGL's windowed GUI selection using a real hidden GL
            # context, so the test works on CI without opening desktop windows.
            kwargs["headless"] = True
            initialize_renderer(renderer, **kwargs)

        model = _make_box_model("cpu")
        state = model.state()
        for legacy in (True, False):
            with self.subTest(legacy=legacy):
                options = {"legacy_gui": True} if legacy else {}
                try:
                    with wp.ScopedDevice("cpu"), mock.patch.object(RendererGL, "__init__", initialize_offscreen):
                        viewer = ViewerGL(width=800, height=600, **options)
                except Exception as exc:
                    if _is_viewer_gl_unavailable_error(self, exc):
                        self.skipTest(f"ViewerGL display/backend not available: {exc}")
                    raise
                image_texture = None
                try:
                    viewer.set_model(model)
                    gui = viewer.gui
                    self.assertTrue(gui.is_available)
                    # Native GUI tests must neither load nor overwrite a user's
                    # persisted window sizes in the working directory.
                    gui.ui.io.set_ini_filename("")
                    # Use pyglet's GL bindings, like the viewer; PyOpenGL is not a dependency.
                    from pyglet import gl

                    image_texture = _gl_gen_texture(gl)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, image_texture)
                    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
                    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
                    pixels = np.array(
                        [[[255, 0, 0, 255], [0, 255, 0, 255]], [[0, 0, 255, 255], [255, 255, 255, 255]]], dtype=np.uint8
                    )
                    gl.glTexImage2D(
                        gl.GL_TEXTURE_2D,
                        0,
                        gl.GL_RGBA8,
                        2,
                        2,
                        0,
                        gl.GL_RGBA,
                        gl.GL_UNSIGNED_BYTE,
                        pixels.ctypes.data_as(ctypes.c_void_p),
                    )
                    calls = []
                    for position in ("panel", "side", "stats", "free"):

                        def callback(
                            ui: ModuleType,
                            position: str = position,
                            calls: list[str] = calls,
                            texture: int = image_texture,
                        ) -> None:
                            ui.text(f"Custom {position} callback")
                            calls.append(position)
                            if position == "free":
                                # Exercise switches between font and user-image textures.
                                ui.get_foreground_draw_list().add_image(
                                    ui.ImTextureRef(texture), ui.ImVec2(16, 400), ui.ImVec2(80, 464)
                                )

                        viewer.register_ui_callback(callback, position=position)

                    def timeline_gui(ui: ModuleType, calls: list[str] = calls) -> None:
                        # User callbacks must not be filtered by their Python name.
                        ui.get_foreground_draw_list().add_text((16, 480), 0xFFFFFFFF, "Custom timeline")
                        calls.append("timeline_gui")

                    viewer.register_ui_callback(timeline_gui, position="free")
                    if not legacy:
                        # Keep the inspector docked in this 800 px window on HiDPI desktops too.
                        gui.ui.refresh_dpi(1.0)
                    for frame in range(2):
                        viewer.begin_frame(frame / 60)
                        viewer.log_state(state)
                        viewer.end_frame()
                    self.assertFalse(gui.ui.section_errors)
                    self.assertGreater(gui.ui.imgui.get_draw_data().total_vtx_count, 0)
                    if legacy:
                        self.assertIsNone(gui.ui.io.font_default)
                        self.assertIsNone(gui.ui.number_font)
                        self.assertIsNone(gui.workspace)
                        self.assertIsNone(gui.console_capture)
                        self.assertIsNone(viewer.renderer._workspace_rect)
                        self.assertEqual(calls, ["panel", "side", "stats", "free", "timeline_gui"] * 2)
                        sidebar = gui.ui.imgui.internal.find_window_by_name(f"Newton Viewer v{newton.__version__}")
                        self.assertIsNotNone(sidebar)
                        self.assertEqual(sidebar.size.x, 300 * gui.ui.dpi_scale)
                    else:
                        self.assertIsNotNone(gui.workspace)
                        self.assertIsNotNone(viewer.renderer._workspace_rect)
                        # Only the application may opt into mirroring Newton logs.
                        self.assertFalse(gui.console_capture.attached)
                        self.assertNotIn(gui.console_capture.buffer, logging.getLogger("newton").handlers)
                        # Custom loops without newton.examples.run() still draw
                        # every registered position, including the default "side".
                        self.assertEqual(calls[-5:], ["panel", "side", "stats", "free", "timeline_gui"])
                        self.assertFalse(gui.workspace.timeline_options["recording"])
                        # The console panel and its resize handle must keep ImGui's
                        # window stack balanced; skip its open animation.
                        gui.workspace.console.open = True
                        gui.workspace._console_pixels = gui.workspace.console_height
                        for frame in range(2, 4):
                            viewer.begin_frame(frame / 60)
                            viewer.log_state(state)
                            viewer.end_frame()
                        self.assertFalse(gui.ui.section_errors)
                        gui.workspace.console.open = False
                        gui.workspace._console_pixels = 0.0

                    # Render clipped text, widgets, and user images into an isolated target.
                    previous_fbo = _gl_get_integer(gl, gl.GL_FRAMEBUFFER_BINDING)
                    texture = _gl_gen_texture(gl)
                    framebuffer = gl.GLuint()
                    gl.glGenFramebuffers(1, ctypes.byref(framebuffer))
                    try:
                        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
                        gl.glTexImage2D(
                            gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, 800, 600, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None
                        )
                        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, framebuffer)
                        gl.glFramebufferTexture2D(
                            gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, texture, 0
                        )
                        self.assertEqual(gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER), gl.GL_FRAMEBUFFER_COMPLETE)
                        gl.glDisable(gl.GL_SCISSOR_TEST)
                        gl.glClearColor(0.1, 0.2, 0.3, 1.0)
                        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                        gui.ui.render()
                        image = _gl_read_rgba(gl, 800, 600)
                        # The native renderer may filter user images linearly; allow
                        # half-pixel blending with the neighboring texel.
                        np.testing.assert_allclose(image[600 - 416, 32], [255, 0, 0, 255], atol=8)

                        # Rendering the UI must preserve independent alpha blend
                        # factors used by scene transparency passes.
                        gl.glBlendFuncSeparate(gl.GL_ONE, gl.GL_ZERO, gl.GL_ZERO, gl.GL_ONE)
                        gui.ui.render()
                        for name, value in (
                            (gl.GL_BLEND_SRC_RGB, gl.GL_ONE),
                            (gl.GL_BLEND_DST_RGB, gl.GL_ZERO),
                            (gl.GL_BLEND_SRC_ALPHA, gl.GL_ZERO),
                            (gl.GL_BLEND_DST_ALPHA, gl.GL_ONE),
                        ):
                            self.assertEqual(_gl_get_integer(gl, name), value)

                        if not legacy:
                            # Reuse this context to check actual cached-icon
                            # pixels, including mid-frame font texture growth and DPI
                            # changes. Merely comparing two renderers could miss
                            # blank or incorrectly mapped icon textures.
                            atlas = gui.ui.icon_atlas
                            fonts = imgui.get_io().fonts
                            for scale in (1.0, 2.0, 1.5):
                                size = int(16 * scale)
                                gui.ui.begin_frame()
                                draw = imgui.get_foreground_draw_list()
                                vertices = draw.vtx_buffer.size()
                                for copy in range(3):
                                    if scale == 1.0 and copy == 1:
                                        previous_size = fonts.tex_data.width, fonts.tex_data.height
                                        rect = imgui.ImFontAtlasRect()
                                        fonts.add_custom_rect(*previous_size, rect)
                                        self.assertNotEqual(
                                            (fonts.tex_data.width, fonts.tex_data.height), previous_size
                                        )
                                    self.assertTrue(
                                        atlas.draw(
                                            draw,
                                            "body",
                                            (100 + 40 * copy, 100),
                                            size,
                                            scale=scale,
                                            color=imgui.get_color_u32((1.0, 0.5, 0.25, 1.0)),
                                            solid=True,
                                        )
                                    )
                                self.assertEqual(draw.vtx_buffer.size() - vertices, 12)
                                self.assertFalse(
                                    atlas.draw(draw, "unknown", (0, 0), size, scale=scale, color=0xFFFFFFFF)
                                )
                                gui.ui.end_frame()
                                gl.glDisable(gl.GL_SCISSOR_TEST)
                                gl.glClearColor(0, 0, 0, 1)
                                gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                                gui.ui.render()
                                pixels = _gl_read_rgba(gl, 800, 600)[::-1]
                                first = pixels[100 : 100 + size, 100 : 100 + size, :3]
                                self.assertGreater(np.count_nonzero(first[..., 0] > 128), size * size // 4)
                                self.assertGreater(first[..., 0].sum(), first[..., 1].sum())
                                self.assertGreater(first[..., 1].sum(), first[..., 2].sum())
                                # Drivers may round edge coverage differently at
                                # another screen offset, so allow a few levels.
                                for copy in (1, 2):
                                    np.testing.assert_allclose(
                                        pixels[100 : 100 + size, 100 + 40 * copy : 100 + 40 * copy + size, :3].astype(
                                            np.int16
                                        ),
                                        first.astype(np.int16),
                                        atol=2,
                                        rtol=0,
                                    )
                            # Clipped property labels should still batch as text,
                            # without a separate GPU scissor command per field.
                            # Check actual pixels as well as command count so a
                            # faster path cannot silently remove label clipping.
                            for label_width in (70, 150):
                                gui.ui.begin_frame()
                                imgui.set_next_window_pos((40, 40))
                                imgui.set_next_window_size((300, 350))
                                imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
                                imgui.push_style_var(imgui.StyleVar_.window_border_size, 0)
                                imgui.begin(
                                    "##label_batch",
                                    flags=imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_background,
                                )
                                origin = imgui.get_cursor_screen_pos()
                                for _ in range(6):
                                    gui.workspace.widgets._fixed_label(
                                        "A very long property name for clipping", label_width
                                    )
                                draw = imgui.get_window_draw_list()
                                command_count = sum(command.elem_count > 0 for command in draw.cmd_buffer)
                                imgui.end()
                                imgui.pop_style_var(2)
                                gui.ui.end_frame()
                                gl.glDisable(gl.GL_SCISSOR_TEST)
                                gl.glClearColor(0, 0, 0, 1)
                                gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                                gui.ui.render()
                                pixels = _gl_read_rgba(gl, 800, 600)[::-1, :, :3]
                                x, y = int(origin.x), int(origin.y)
                                self.assertGreater(np.count_nonzero(pixels[y : y + 200, x : x + label_width]), 0)
                                self.assertEqual(np.count_nonzero(pixels[y : y + 200, x + label_width : x + 280]), 0)
                                self.assertEqual(command_count, 1)
                    finally:
                        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous_fbo)
                        gl.glDeleteFramebuffers(1, ctypes.byref(framebuffer))
                        gl.glDeleteTextures(1, ctypes.byref(gl.GLuint(texture)))

                    # Model switches clear old images but must keep the image
                    # presentation alive for the next example in both GUIs.
                    for reset in (False, True):
                        if reset:
                            viewer.clear_model()
                        for frame in range(3):
                            viewer.begin_frame(frame / 60)
                            viewer.log_image("sensor", np.full((16, 16, 3), 150, dtype=np.uint8))
                            viewer.end_frame()
                        texture_id, _, _ = viewer._image_logger.get_texture("sensor")
                        commands = (
                            command for draw_list in imgui.get_draw_data().cmd_lists for command in draw_list.cmd_buffer
                        )
                        self.assertTrue(any(command.get_tex_id() == texture_id for command in commands))

                    if not legacy:
                        dock = gui.workspace.dockspace
                        image_name = dock.image_name("sensor")

                        def draw_forces(ui: ModuleType, dock=dock) -> None:
                            dock.set_next_window_by_image("Forces", "sensor", width=64)
                            ui.begin("Forces")
                            ui.text("Force")
                            ui.end()

                        viewer.register_ui_callback(draw_forces, position="free")
                        for image_open in (True, False, True):
                            dock._open[image_name] = image_open
                            if not image_open:
                                dock.reset()
                            for _ in range(3):
                                viewer.begin_frame(0.0)
                                viewer.end_frame()
                            self.assertFalse(gui.ui.section_errors)
                            forces = imgui.internal.find_window_by_name("Forces")
                            viewport = imgui.internal.find_window_by_name(dock.viewport_name)
                            self.assertGreaterEqual(forces.pos.x, viewport.pos.x + viewport.size.x)
                            if image_open:
                                image = imgui.internal.find_window_by_name(image_name)
                                self.assertGreaterEqual(image.pos.x, forces.pos.x + forces.size.x)
                                self.assertEqual(image.dock_node.visible_window.id_, image.id_)
                            self.assertEqual(forces.dock_node.visible_window.id_, forces.id_)
                finally:
                    if image_texture is not None:
                        gl.glDeleteTextures(1, ctypes.byref(gl.GLuint(image_texture)))
                    icon_texture = viewer.gui.ui.icon_atlas._texture
                    icon_texture_id = icon_texture.id if icon_texture is not None else None
                    viewer.gui.ui.shutdown()
                    if icon_texture_id is not None:
                        self.assertFalse(gl.glIsTexture(icon_texture_id))
                    # Shutdown also destroys the viewer's ImGui context, so GUI
                    # fonts, style and time do not leak into other ImGui tests.
                    viewer.close()

    def test_joint_stroke_outline_preserves_arc_color_and_occlusion(self) -> None:
        """Keep tilted angle arcs clear at different zooms without drawing through geometry."""
        with wp.ScopedDevice("cpu"):
            viewer = _make_headless_viewer_gl_or_skip(self, width=400, height=300)
        self.addCleanup(viewer.close)
        renderer = viewer.renderer
        renderer.draw_sky = renderer.draw_shadows = renderer.draw_grid = False
        renderer.sky_upper = (0.13, 0.13, 0.13)
        # Supply viewport metrics without starting an ImGui event loop. Both
        # triangulation and opaque/transparent rasterization use the real GL path.
        workspace = SimpleNamespace(viewer=viewer, widgets=SimpleNamespace(scale=1.0), rect=(0, 0, 400, 300))
        angles = np.linspace(0, np.pi * 1.6, 65)
        circle = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        for distance in (3.0, 30.0, 300.0):
            viewer.set_camera(wp.vec3(distance, -distance, distance), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0.0, 0.0, 0.0))
            for radius_pixels, thickness, alpha in ((42, 3.0, 1.0), (12, 1.5, 0.45)):
                with self.subTest(distance=distance, radius=radius_pixels, alpha=alpha):
                    frames = []
                    for halo in (False, True):
                        draw = _JointDrawList(workspace)
                        radius = np.linalg.norm(np.asarray(viewer.camera.pos)) * draw.radius_per_depth * radius_pixels
                        draw.lines(
                            (circle * radius)[None, ...], np.array([[1.0, 0.6, 0.2, alpha]]), thickness, halo=halo
                        )
                        draw.flush()
                        renderer.render(viewer.camera, {})
                        frames.append(viewer.get_frame().numpy().copy())
                    core = frames[0][..., 0] >= int(frames[0][..., 0].max()) - 2
                    self.assertGreater(np.count_nonzero(core), 10)
                    error = np.abs(frames[1][core].astype(int) - frames[0][core].astype(int))
                    self.assertLessEqual(int(error.max()), 2, "the outline painted over the arc")

        # Move a real box in front of the diagnostic. Its depth must still hide
        # the arc and its border; fixing self-overlap must not make an overlay.
        builder = newton.ModelBuilder()
        builder.add_shape_box(-1, xform=wp.transform((150.0, -150.0, 150.0), wp.quat_identity()), hx=70, hy=70, hz=70)
        model = builder.finalize(device="cpu")
        viewer.set_model(model)
        viewer.log_state(model.state())
        triangles = renderer._joint_triangles
        renderer._joint_triangles = None
        renderer.render(viewer.camera, viewer.objects)
        scene = viewer.get_frame().numpy().copy()
        renderer._joint_triangles = triangles
        renderer.render(viewer.camera, viewer.objects)
        np.testing.assert_array_equal(viewer.get_frame().numpy(), scene)

    @requires("pyglet")
    def test_backend_error_types_do_not_force_window_import(self):
        """Verify backend error discovery does not import pyglet.window."""
        import pyglet

        class _WindowProxy:
            _module = None

            def __getattr__(self, name):
                raise AssertionError("pyglet.window must not be imported")

        with mock.patch.object(pyglet, "window", _WindowProxy()):
            _viewer_gl_unavailable_error_types(self)

    def test_headless_frame_capture_across_devices(self):
        """Verify headless frame capture follows the active model device."""
        cuda_devices = wp.get_cuda_devices()
        if cuda_devices:
            wp.zeros(1, dtype=wp.float32, device=cuda_devices[0])

        viewer = _make_headless_viewer_gl_or_skip(self)

        try:
            cpu_device = wp.get_device("cpu")
            cpu_model = _make_box_model(cpu_device)
            viewer.set_model(cpu_model)
            self.assertEqual(viewer.device, cpu_device)

            viewer.set_camera(pos=wp.vec3(2.0, -3.0, 2.0), pitch=-25.0, yaw=35.0)
            viewer.begin_frame(0.0)
            viewer.log_state(cpu_model.state())
            viewer.end_frame()

            frame = viewer.get_frame()
            self.assertEqual(frame.shape, (48, 64, 3))
            self.assertEqual(frame.dtype, wp.uint8)
            self.assertEqual(frame.device, cpu_device)
            self.assertGreater(np.ptp(frame.numpy()), 0)

            target = wp.empty(shape=(48, 64, 3), dtype=wp.uint8, device=cpu_device)
            self.assertIs(viewer.get_frame(output=target), target)

            viewer._invalidate_pbo()
            self.assertEqual(viewer.get_frame().shape, (48, 64, 3))

            for cuda_device in cuda_devices[:2]:
                viewer.set_model(_make_box_model(cuda_device))
                self.assertEqual(viewer.device, cuda_device)

                # Capture the existing framebuffer to isolate PBO rebinding
                # from model-geometry updates.
                cuda_frame = viewer.get_frame()
                self.assertEqual(cuda_frame.shape, (48, 64, 3))
                self.assertEqual(cuda_frame.dtype, wp.uint8)
                self.assertEqual(cuda_frame.device, cuda_device)
                self.assertGreater(np.ptp(cuda_frame.numpy()), 0)

            # Wide contact connectors must retain their visible portion when
            # either witness crosses behind the eye. Compare against an
            # explicitly clipped segment using the same native framebuffer.
            viewer.clear_all_layers()
            viewer.set_model(newton.ModelBuilder().finalize(device="cpu"))
            viewer.show_ground_plane = False
            viewer.renderer.draw_sky = False
            viewer.camera.near = 0.1
            viewer.set_camera(pos=wp.vec3(0, -2, 1), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0, 0, 1))
            eye = np.asarray(viewer.camera.pos)
            forward, right = np.asarray(viewer.camera.get_front()), np.asarray(viewer.camera.get_right())
            start = eye + 2 * forward - 0.3 * right
            end = eye - 0.5 * forward + 0.2 * right
            clipped = start + (end - start) * ((2 - 0.100001) / 2.5)

            def draw_segment(
                a: tuple[float, float, float], b: tuple[float, float, float], *, arrows: bool = False
            ) -> np.ndarray:
                begins = wp.array([a], dtype=wp.vec3, device="cpu")
                ends = wp.array([b], dtype=wp.vec3, device="cpu")
                viewer.begin_frame(1.0)
                if arrows:
                    viewer.log_lines("/contacts/witnesses", None, None, None)
                    viewer.log_arrows("/contacts/normals", begins, ends, (0, 1, 0))
                else:
                    viewer.log_lines("/contacts/witnesses", begins, ends, (1, 1, 0))
                viewer.end_frame()
                return viewer.get_frame().numpy().copy()

            for xray in (False, True):
                viewer.renderer._physics_xray = xray
                viewer.renderer._xray_inspection_radius = 1.0
                viewer.renderer._xray_proximity_range = 3.0
                reference = draw_segment(start, clipped)
                yellow = (reference[:, :, 0] > 100) & (reference[:, :, 1] > 100) & (reference[:, :, 2] < 80)
                self.assertGreater(np.count_nonzero(yellow), 10)
                for a, b in ((start, end), (end, start)):
                    actual = draw_segment(a, b)
                    np.testing.assert_allclose(actual, reference, atol=2)

            for a, b in ((start, end), (end, start)):
                actual = draw_segment(a, b, arrows=True)
                green = (actual[:, :, 1] > 150) & (actual[:, :, 0] < 80) & (actual[:, :, 2] < 80)
                self.assertGreater(np.count_nonzero(green), 5)
            actual = draw_segment(eye - forward, end, arrows=True)
            green = (actual[:, :, 1] > 150) & (actual[:, :, 0] < 80) & (actual[:, :, 2] < 80)
            self.assertEqual(np.count_nonzero(green), 0)
            # Zero force (or a disabled length scale) must not produce the
            # camera-facing arrowhead used for nonzero view-aligned vectors.
            actual = draw_segment(start, start, arrows=True)
            green = (actual[:, :, 1] > 150) & (actual[:, :, 0] < 80) & (actual[:, :, 2] < 80)
            self.assertEqual(np.count_nonzero(green), 0)
        finally:
            viewer.close()

    def test_large_quad_is_stable_under_parallel_camera_translation(self):
        """Keep a large uniform quad stable while translating the camera parallel to it."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=400, height=300)

        try:
            _skip_on_software_renderer(self)
            viewer.renderer.draw_sky = False
            viewer.renderer.sky_upper = (0.0, 0.0, 0.0)
            viewer.renderer.sky_lower = (0.0, 0.0, 0.0)
            viewer.renderer.specular_scale = 0.0
            viewer.renderer.spotlight_enabled = False

            points = wp.array(
                [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)],
                dtype=wp.vec3,
                device=viewer.device,
            )
            indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=viewer.device)
            normals = wp.array([(0.0, 0.0, 1.0)] * 4, dtype=wp.vec3, device=viewer.device)
            # Deliberately offset the giant triangle pair from the camera. This mirrors
            # imported USD ground assets and exposes clip-depth interpolation error that
            # a perfectly centered quad can accidentally hide.
            xforms = wp.array(
                [wp.transform((-850000.0, 850000.0, 0.0), wp.quat_identity())],
                dtype=wp.transform,
                device=viewer.device,
            )
            scales = wp.array([(2.0e8, 2.0e8, 1.0)], dtype=wp.vec3, device=viewer.device)
            colors = wp.array([(0.7, 0.7, 0.7)], dtype=wp.vec3, device=viewer.device)
            materials = wp.array([(0.5, 0.0, 0.0, 0.0)], dtype=wp.vec4, device=viewer.device)
            viewer.log_mesh("/test/quad", points, indices, normals, backface_culling=False)
            viewer.log_instances("/test/ground", "/test/quad", xforms, scales, colors, materials)
            viewer.log_geo("/test/box", newton.GeoType.BOX, (0.6, 0.6, 1.5), 0.0, True, hidden=True)
            target_colors = wp.array(
                [(0.9, 0.1, 0.1), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9)], dtype=wp.vec3, device=viewer.device
            )
            target_materials = wp.array([(0.5, 0.0, 0.0, 0.0)] * 3, dtype=wp.vec4, device=viewer.device)
            target_scales = wp.array([(1.0, 1.0, 1.0)] * 3, dtype=wp.vec3, device=viewer.device)

            frames_by_render_mode = {}
            for draw_shadows, draw_edges in ((False, False), (True, False), (False, True)):
                viewer.renderer.draw_shadows = draw_shadows
                viewer.renderer.draw_edges = draw_edges
                viewer.renderer.diffuse_scale = 1.0
                frames = []
                for frame_index, offset in enumerate((0.0, 1.0)):
                    target_xforms = wp.array(
                        [
                            wp.transform((offset, -1.0, 3.0), wp.quat_identity()),
                            wp.transform((offset, 0.0, 3.0), wp.quat_identity()),
                            wp.transform((offset, 1.0, 3.0), wp.quat_identity()),
                        ],
                        dtype=wp.transform,
                        device=viewer.device,
                    )
                    viewer.log_instances(
                        "/test/targets",
                        "/test/box",
                        target_xforms,
                        target_scales,
                        target_colors,
                        target_materials,
                    )
                    viewer.set_camera(wp.vec3(offset + 8.0, -8.0, 6.0), pitch=0.0, yaw=0.0)
                    viewer.camera.look_at((offset, 0.0, 0.0))
                    for _ in range(2):
                        viewer.begin_frame(float(frame_index))
                        viewer.end_frame()
                    frames.append(viewer.get_frame().numpy().copy())

                delta = np.abs(frames[0].astype(np.int16) - frames[1].astype(np.int16))
                changed_pixel_fraction = np.mean(np.any(delta > 2, axis=-1))
                mean_absolute_delta = np.mean(delta)
                message_suffix = f" with draw_shadows={draw_shadows}, draw_edges={draw_edges}"
                self.assertLess(
                    changed_pixel_fraction,
                    0.01,
                    f"camera translation changed {changed_pixel_fraction:.2%} of pixels{message_suffix}",
                )
                self.assertLess(
                    mean_absolute_delta,
                    2.0,
                    f"mean absolute pixel delta was {mean_absolute_delta:.3f}{message_suffix}",
                )
                frames_by_render_mode[draw_shadows, draw_edges] = frames

            shadow_delta = np.abs(
                frames_by_render_mode[True, False][0].astype(np.int16)
                - frames_by_render_mode[False, False][0].astype(np.int16)
            )
            shadow_changed_fraction = np.mean(np.any(shadow_delta > 2, axis=-1))
            self.assertGreater(shadow_changed_fraction, 0.001, "the target boxes cast no visible shadows")
            self.assertLess(
                shadow_changed_fraction,
                0.1,
                f"shadows changed {shadow_changed_fraction:.2%} of the frame instead of remaining local",
            )
            edge_delta = np.abs(
                frames_by_render_mode[False, True][0].astype(np.int16)
                - frames_by_render_mode[False, False][0].astype(np.int16)
            )
            edge_changed_fraction = np.mean(np.any(edge_delta > 2, axis=-1))
            self.assertGreater(edge_changed_fraction, 0.001, "the target boxes have no visible edge overlay")
        finally:
            viewer.close()

    def test_huge_ground_renders_like_a_small_ground(self):
        """Render huge instanced and direct ground meshes like a small ground under shadowing boxes."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=160, height=120)

        try:
            _skip_on_software_renderer(self)
            device = viewer.device
            renderer = viewer.renderer
            renderer.draw_sky = False
            renderer.sky_upper = (0.0, 0.0, 0.0)
            renderer.sky_lower = (0.0, 0.0, 0.0)
            renderer.specular_scale = 0.0
            renderer.spotlight_enabled = False
            renderer.draw_shadows = True

            quad = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]
            indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=device)
            normals = wp.array([(0.0, 0.0, 1.0)] * 4, dtype=wp.vec3, device=device)
            viewer.log_mesh("/test/quad", wp.array(quad, dtype=wp.vec3, device=device), indices, normals, hidden=True)
            color = wp.array([(0.7, 0.7, 0.7)], dtype=wp.vec3, device=device)
            material = wp.array([(0.5, 0.0, 0.0, 0.0)], dtype=wp.vec4, device=device)
            # Offset the huge grounds from the camera like imported USD ground assets.
            center = (-850000.0, 850000.0, 0.0)
            for name, size, position in (
                ("/test/reference", 2.0e3, (0.0, 0.0, 0.0)),
                ("/test/huge_instance", 2.0e8, center),
            ):
                viewer.log_instances(
                    name,
                    "/test/quad",
                    wp.array([wp.transform(position, wp.quat_identity())], dtype=wp.transform, device=device),
                    wp.array([(size, size, 1.0)], dtype=wp.vec3, device=device),
                    color,
                    material,
                )
            huge_points = [(x * 2.0e8 + center[0], y * 2.0e8 + center[1], 0.0) for x, y, _ in quad]
            viewer.log_mesh(
                "/test/huge_mesh",
                wp.array(huge_points, dtype=wp.vec3, device=device),
                indices,
                normals,
                color=(0.7, 0.7, 0.7),
                roughness=0.5,
                metallic=0.0,
            )
            viewer.log_geo("/test/box", newton.GeoType.BOX, (0.6, 0.6, 1.5), 0.0, True, hidden=True)
            viewer.log_instances(
                "/test/boxes",
                "/test/box",
                wp.array(
                    [wp.transform((0.0, y, 3.0), wp.quat_identity()) for y in (-1.5, 0.0, 1.5)],
                    dtype=wp.transform,
                    device=device,
                ),
                wp.array([(1.0, 1.0, 1.0)] * 3, dtype=wp.vec3, device=device),
                wp.array([(0.9, 0.1, 0.1), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9)], dtype=wp.vec3, device=device),
                wp.array([(0.5, 0.0, 0.0, 0.0)] * 3, dtype=wp.vec4, device=device),
            )

            grounds = ("/test/reference", "/test/huge_instance", "/test/huge_mesh")
            # The last camera stands on the diagonal of the 8 km square that a
            # single clip box around it would produce; such a square shows
            # shadow acne there on Apple's OpenGL.
            cameras = (
                ((8.0, -8.0, 6.0), (0.0, 0.0, 0.0)),
                ((0.0, -12.0, 1.2), (0.0, 10.0, 0.4)),
                ((0.0, 0.0, 2.0), (0.0, 6.0, 0.0)),
            )
            for camera_pos, target in cameras:
                frames = {}
                for ground in grounds:
                    for name in grounds:
                        viewer.objects[name].hidden = name != ground
                    viewer.set_camera(wp.vec3(*camera_pos), pitch=0.0, yaw=0.0)
                    viewer.camera.look_at(target)
                    for _ in range(2):
                        viewer.begin_frame(0.0)
                        viewer.end_frame()
                    frames[ground] = viewer.get_frame().numpy().copy()

                reference = frames["/test/reference"].astype(np.int16)
                self.assertGreater(np.mean(reference.max(axis=-1) > 10), 0.5, "the reference ground is not visible")
                for ground in grounds[1:]:
                    delta = np.abs(frames[ground].astype(np.int16) - reference)
                    changed_fraction = np.mean(np.any(delta > 2, axis=-1))
                    self.assertLess(
                        changed_fraction,
                        0.01,
                        f"{ground} differs from a small ground in {changed_fraction:.2%} of the frame "
                        f"seen from {camera_pos}",
                    )

            # The source edges of the offset grounds are far away, so the edge
            # overlay and wireframe mode must not show the edges that clipping adds.
            viewer.objects["/test/boxes"].hidden = True
            renderer.draw_shadows = False
            # Look almost straight down so any diagonal through the clip box center is in view.
            viewer.set_camera(wp.vec3(1.0, -1.0, 30.0), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0.0, 0.0, 0.0))
            for ground in grounds[1:]:
                for name in grounds:
                    viewer.objects[name].hidden = name != ground
                frames = {}
                for mode in ("fill", "edges", "wireframe"):
                    renderer.draw_edges = mode == "edges"
                    renderer.draw_wireframe = mode == "wireframe"
                    for _ in range(2):
                        viewer.begin_frame(0.0)
                        viewer.end_frame()
                    frames[mode] = viewer.get_frame().numpy().astype(np.int16)
                renderer.draw_edges = renderer.draw_wireframe = False
                edge_fraction = np.mean(np.any(np.abs(frames["edges"] - frames["fill"]) > 2, axis=-1))
                self.assertLess(edge_fraction, 0.001, f"{ground} shows edges that are not in the source mesh")
                self.assertLess(
                    np.mean(frames["wireframe"].max(axis=-1) > 10),
                    0.001,
                    f"{ground} wireframe shows edges that are not in the source mesh",
                )
        finally:
            viewer.close()

    def _render_edge_fraction(self, viewer, name, names):
        """Render ``name`` alone and return the fraction of the frame the edge overlay changes."""
        for other in names:
            viewer.objects[other].hidden = other != name
        frames = []
        for draw_edges in (False, True):
            viewer.renderer.draw_edges = draw_edges
            for _ in range(2):
                viewer.begin_frame(0.0)
                viewer.end_frame()
            frames.append(viewer.get_frame().numpy().astype(np.int16))
        viewer.renderer.draw_edges = False
        return np.mean(np.any(np.abs(frames[1] - frames[0]) > 2, axis=-1))

    def test_clipped_mesh_keeps_its_small_triangles_and_their_edges(self):
        """Clip only the huge triangles of a mesh and keep drawing the others with their edge overlay."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=200, height=150)

        try:
            _skip_on_software_renderer(self)
            device = viewer.device
            renderer = viewer.renderer
            renderer.draw_sky = False
            renderer.sky_upper = renderer.sky_lower = (0.0, 0.0, 0.0)
            renderer.specular_scale = 0.0
            renderer.spotlight_enabled = False
            renderer.draw_shadows = False

            # A 10 x 10 grid of 1 m cells, alone and with one triangle over 10 km behind the camera.
            n = 11
            x, y = np.meshgrid(np.arange(n) - 5.0, np.arange(n) - 5.0)
            grid = np.stack((x.ravel(), y.ravel(), np.zeros(n * n)), axis=1)
            cell = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
            cells = np.stack((cell, cell + 1, cell + n + 1, cell, cell + n + 1, cell + n), axis=1).reshape(-1, 3)
            huge = np.array(((-1.0e6, -2.0e6, 0.0), (1.0e6, -2.0e6, 0.0), (0.0, -5.0e5, 0.0)))
            for name, points, triangles in (
                ("/test/grid", grid, cells),
                (
                    "/test/grid_and_huge",
                    np.concatenate((grid, huge)),
                    np.concatenate((cells, [(n * n, n * n + 1, n * n + 2)])),
                ),
            ):
                viewer.log_mesh(
                    name,
                    wp.array(points, dtype=wp.vec3, device=device),
                    wp.array(triangles.reshape(-1), dtype=wp.int32, device=device),
                    wp.array([(0.0, 0.0, 1.0)] * len(points), dtype=wp.vec3, device=device),
                    backface_culling=False,
                )
            viewer.set_camera(wp.vec3(6.0, -8.0, 7.0), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0.0, 0.0, 0.0))

            names = ("/test/grid", "/test/grid_and_huge")
            fractions = {name: self._render_edge_fraction(viewer, name, names) for name in names}
            clip = viewer.objects["/test/grid_and_huge"]._camera_clip
            self.assertTrue(clip.active)
            self.assertEqual(clip.num_kept_indices, cells.size)
            # The ring boxes cut the one huge triangle into a few dozen pieces at most.
            self.assertLess(clip.num_indices, 3 * 200)
            self.assertGreater(fractions["/test/grid"], 0.05, "the grid shows no edges")
            self.assertAlmostEqual(
                fractions["/test/grid_and_huge"],
                fractions["/test/grid"],
                delta=0.05 * fractions["/test/grid"],
                msg="clipping changed the edge overlay of the small triangles",
            )
        finally:
            viewer.close()

    def test_clipped_source_edges_are_drawn_like_small_mesh_edges(self):
        """Draw a visible source edge of a huge triangle as fully as the same edge of a small mesh."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=200, height=150)

        try:
            _skip_on_software_renderer(self)
            device = viewer.device
            renderer = viewer.renderer
            renderer.draw_sky = False
            renderer.sky_upper = renderer.sky_lower = (0.0, 0.0, 0.0)
            renderer.specular_scale = 0.0
            renderer.spotlight_enabled = False
            renderer.draw_shadows = False

            # The shared diagonal of both quads passes through the view, and their borders lie beyond
            # the far plane. Only the huge quad is clipped.
            quad = np.array(((-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)))
            names = ("/test/small", "/test/huge")
            for name, size in zip(names, (2.0e3, 2.0e8), strict=True):
                viewer.log_mesh(
                    name,
                    wp.array(quad * size, dtype=wp.vec3, device=device),
                    wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=device),
                    wp.array([(0.0, 0.0, 1.0)] * 4, dtype=wp.vec3, device=device),
                    backface_culling=False,
                )
            viewer.set_camera(wp.vec3(-1.0, -6.0, 3.0), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0.0, 0.0, 0.0))

            fractions = {name: self._render_edge_fraction(viewer, name, names) for name in names}
            self.assertTrue(viewer.objects["/test/huge"]._camera_clip.active)
            self.assertGreater(fractions["/test/small"], 0.002, "the small quad's diagonal is not visible")
            self.assertGreater(
                fractions["/test/huge"],
                0.9 * fractions["/test/small"],
                "the clipped diagonal is broken up, as when the lines z-fight with the surface",
            )
        finally:
            viewer.close()

    def test_camera_clip_follows_instance_and_mesh_updates(self):
        """Track instance transforms through ineligible frames and skip read-backs of small animated meshes."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=64, height=48)

        try:
            device = viewer.device
            quad = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]
            indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=device)
            viewer.log_mesh("/test/quad", wp.array(quad, dtype=wp.vec3, device=device), indices, hidden=True)

            def log_ground(positions, size, hidden=False):
                count = len(positions)
                viewer.log_instances(
                    "/test/ground",
                    "/test/quad",
                    wp.array(
                        [wp.transform(p, wp.quat_identity()) for p in positions], dtype=wp.transform, device=device
                    ),
                    wp.array([(size, size, 1.0)] * count, dtype=wp.vec3, device=device),
                    wp.array([(0.7, 0.7, 0.7)] * count, dtype=wp.vec3, device=device),
                    wp.array([(0.5, 0.0, 0.0, 0.0)] * count, dtype=wp.vec4, device=device),
                    hidden=hidden,
                )

            def render():
                viewer.begin_frame(0.0)
                viewer.end_frame()

            viewer.set_camera(wp.vec3(8.0, -8.0, 6.0), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0.0, 0.0, 0.0))
            ground = None
            # Each ineligible frame must not stop later frames from clipping.
            for positions, size, hidden in (
                ([(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)], 2.0e8, False),
                ([(0.0, 0.0, 0.0)], 1.0, False),
                ([(0.0, 0.0, 0.0)], 2.0e8, True),
            ):
                log_ground(positions, size, hidden)
                render()
                ground = viewer.objects["/test/ground"]
                self.assertFalse(ground._camera_clip.active, f"clipped {len(positions)} instances of size {size}")

            log_ground([(0.0, 0.0, -0.5)], 2.0e8)
            render()
            self.assertTrue(ground._camera_clip.active)
            log_ground([(0.0, 0.0, 0.5)], 2.0e8)
            render()
            np.testing.assert_allclose(ground._clip_xform[3, :3], (0.0, 0.0, 0.5))

            # A camera far above the ground still gets the ground below it.
            viewer.camera.far = 1.0e5
            viewer.set_camera(wp.vec3(0.0, 0.0, 6000.0), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((3000.0, 0.0, 0.0))
            render()
            self.assertTrue(ground._camera_clip.active)
            self.assertGreater(ground._camera_clip.num_indices, 0)

            # A transparent ground is clipped to boxes that do not overlap, so it blends once.
            with mock.patch.object(opengl, "_camera_clip_boxes", wraps=opengl._camera_clip_boxes) as boxes:
                viewer.log_instances(
                    "/test/ground",
                    "/test/quad",
                    wp.array([wp.transform((0.0, 0.0, 0.0), wp.quat_identity())], dtype=wp.transform, device=device),
                    wp.array([(2.0e8, 2.0e8, 1.0)], dtype=wp.vec3, device=device),
                    wp.array([(0.7, 0.7, 0.7)], dtype=wp.vec3, device=device),
                    wp.array([(0.5, 0.0, 0.0, 0.0)], dtype=wp.vec4, device=device),
                    opacities=wp.array([0.5], dtype=wp.float32, device=device),
                )
                render()
            self.assertTrue(ground._camera_clip.active)
            self.assertFalse(boxes.call_args.kwargs["overlap"])
            # The boxes reach the far corners of the view frustum, padded by the
            # distance the camera may move before the next re-clip.
            camera = viewer.camera
            tan_half_fov = np.tan(np.radians(camera.fov) / 2.0)
            corner = camera.far * np.sqrt(1.0 + tan_half_fov**2 * ((camera.width / camera.height) ** 2 + 1.0))
            self.assertAlmostEqual(
                boxes.call_args.args[1], corner + opengl._CAMERA_CLIP_RECENTER_DISTANCE, delta=1.0e-6 * corner
            )

            # Meshes that never need clipping keep only their triangle size on the host.
            viewer.log_geo("/test/box", newton.GeoType.BOX, (0.5, 0.5, 0.5), 0.0, True)
            render()
            box = viewer.objects["/test/box"]
            self.assertIsNotNone(box._local_size)
            self.assertIsNone(box._host_triangles)

            # Scaling the clipped ground down frees the mesh's host copy.
            mesh = viewer.objects["/test/quad"]
            self.assertIsNotNone(mesh._host_triangles)
            log_ground([(0.0, 0.0, 0.0)], 1.0)
            render()
            self.assertFalse(ground._camera_clip.active)
            self.assertIsNone(mesh._host_triangles)

            # A small mesh measured once is not read back again when its points change.
            with mock.patch.object(
                opengl.MeshGL,
                "_read_positions_and_triangles",
                autospec=True,
                side_effect=opengl.MeshGL._read_positions_and_triangles,
            ) as read_back:
                for offset in (0.1, 0.2):
                    points = [(x, y, z + offset) for x, y, z in quad]
                    viewer.log_mesh("/test/quad", wp.array(points, dtype=wp.vec3, device=device), indices, hidden=True)
                    log_ground([(0.0, 0.0, 0.0)], 1.0)
                    render()
            read_back.assert_not_called()
        finally:
            viewer.close()

    def test_contact_shadows_on_planar_and_concave_receivers(self):
        """Keep box shadows attached without darkening unobstructed ramps or bowls."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=400, height=300)
        try:
            viewer.renderer.draw_sky = False
            viewer.renderer.sky_upper = (0.0, 0.0, 0.0)
            viewer.renderer.sky_lower = (0.0, 0.0, 0.0)
            viewer.renderer.draw_edges = False
            viewer.renderer.specular_scale = 0.0
            viewer.renderer.spotlight_enabled = False
            self._check_small_box_contact_shadows(viewer)
            self._check_bowl_shadows(viewer)
        finally:
            viewer.close()

    def _check_small_box_contact_shadows(self, viewer):
        """Keep small shadows attached and bare receivers lit using the existing GL context."""
        viewer.clear_model()
        viewer.renderer.draw_edges = False
        width = viewer.renderer._screen_width
        height = viewer.renderer._screen_height
        for slope in (20.0, 45.0):
            with self.subTest(slope=slope):
                rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(np.deg2rad(slope)))

                def rotate(point, rotation=rotation):
                    """Rotate a point into the ramp's coordinate system."""
                    return wp.quat_rotate(rotation, wp.vec3(point))

                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                # Keep the receiver inside the view: clipped triangles can vanish
                # on software rasterizers. The large-quad test covers clipping.
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(rotate((0.0, 0.0, -0.005)), rotation),
                    hx=0.12,
                    hy=0.12,
                    hz=0.005,
                    color=(0.2, 0.5, 0.8),
                )
                # A 0.5 mm gap places the shadow immediately beside the small box.
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(rotate((0.0, 0.0, 0.0155)), rotation),
                    hx=0.02,
                    hy=0.02,
                    hz=0.015,
                    color=(0.9, 0.2, 0.1),
                )
                model = builder.finalize(device=viewer.device)
                viewer.set_model(model)
                viewer.renderer._sun_direction = np.array(rotate((0.0, -1.0, 1.0))) / np.sqrt(2.0)
                viewer.set_camera(pos=rotate((0.0, 0.16, 0.35)), pitch=0.0, yaw=0.0)
                viewer.camera.near = 0.005
                viewer.camera.look_at((0.0, 0.0, 0.0))
                frames = []
                for shadows in (False, True):
                    viewer.renderer.draw_shadows = shadows
                    viewer.begin_frame(0.0)
                    viewer.log_state(model.state())
                    viewer.end_frame()
                    frames.append(viewer.get_frame().numpy().astype(np.float32))

                def sample_patch(frame, xmin, xmax, ymin, ymax):
                    """Sample a rectangular patch on the ramp."""
                    points = np.array(
                        [
                            (*rotate((x, y, 0.0)), 1.0)
                            for x in np.linspace(xmin, xmax, 9)
                            for y in np.linspace(ymin, ymax, 9)
                        ]
                    )
                    view = viewer.camera.get_view_matrix().reshape(4, 4).T
                    projection = viewer.camera.get_projection_matrix().reshape(4, 4).T
                    clip = points @ (projection @ view).T
                    ndc = clip[:, :2] / clip[:, 3:4]
                    pixels = np.floor((ndc * (0.5, -0.5) + 0.5) * (width, height)).astype(int)
                    return frame[pixels[:, 1], pixels[:, 0]]

                near_contact = [sample_patch(frame, -0.005, 0.005, 0.024, 0.032) for frame in frames]
                self.assertTrue(np.all(near_contact[0][:, 2] > near_contact[0][:, 0]), "patch misses the ramp")
                self.assertGreater(
                    float(np.mean(near_contact[0] - near_contact[1])),
                    20.0,
                    "the small box's shadow is detached from its contact with the ramp",
                )
                unoccluded = [sample_patch(frame, 0.07, 0.10, 0.04, 0.08) for frame in frames]
                self.assertLess(
                    float(np.mean(np.abs(unoccluded[0] - unoccluded[1]))),
                    2.0,
                    "the unobstructed receiver incorrectly shadows itself",
                )

    def _check_bowl_shadows(self, viewer):
        """Keep an unobstructed bowl unchanged when shadows are enabled."""
        viewer.clear_model()
        coordinates = np.linspace(-0.25, 0.25, 65)
        vertices = np.array([(x, y, 4.0 * (x * x + y * y)) for y in coordinates for x in coordinates], dtype=np.float32)
        normals = np.column_stack((-8.0 * vertices[:, 0], -8.0 * vertices[:, 1], np.ones(len(vertices))))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        corners = np.array([y * 65 + x for y in range(64) for x in range(64)])
        indices = np.column_stack((corners, corners + 1, corners + 66, corners, corners + 66, corners + 65))
        mesh = newton.Mesh(vertices, indices.ravel(), normals=normals, compute_inertia=False)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_shape_mesh(-1, mesh=mesh, color=(0.2, 0.5, 0.8))
        model = builder.finalize(device=viewer.device)
        viewer.set_model(model)
        # Every point on this bowl can see the light, despite its curvature.
        viewer.renderer._sun_direction = np.array((0.0, -0.2, 1.0)) / np.sqrt(1.04)
        viewer.set_camera(pos=wp.vec3(0.0, 0.65, 0.9), pitch=0.0, yaw=0.0)
        viewer.camera.near = 0.005
        viewer.camera.look_at((0.0, 0.0, 0.1))

        frames = []
        for shadows in (False, True):
            viewer.renderer.draw_shadows = shadows
            viewer.begin_frame(0.0)
            viewer.log_state(model.state())
            viewer.end_frame()
            frames.append(viewer.get_frame().numpy().astype(np.float32))

        bowl = frames[0][:, :, 2] > frames[0][:, :, 0]
        self.assertTrue(np.any(bowl), "the bowl is not visible")
        self.assertLess(
            float(np.mean(np.abs(frames[0][bowl] - frames[1][bowl]))),
            2.0,
            "the unobstructed bowl incorrectly shadows itself",
        )

    def test_headless_capture_main_image_frame(self):
        """Verify get_frame captures a main image rendered headlessly."""
        viewer = _make_headless_viewer_gl_or_skip(self)

        try:
            width = viewer.renderer._screen_width
            height = viewer.renderer._screen_height
            image = np.empty((height, width, 3), dtype=np.uint8)
            image[..., 0] = np.arange(width, dtype=np.uint8)
            image[..., 1] = np.arange(height, dtype=np.uint8)[:, None]
            image[..., 2] = 191
            regular = np.zeros((2, 3, 5, 4), dtype=np.uint8)

            viewer.begin_frame(0.0)
            viewer.log_image("color", regular)
            viewer.log_image("color", image, fullscreen=True)
            viewer.end_frame()

            regular_texture = viewer._image_logger.get_texture("color")
            fullscreen_texture = viewer._image_logger.get_texture("color", fullscreen=True)

            self.assertIsNotNone(regular_texture)
            self.assertIsNotNone(fullscreen_texture)
            self.assertEqual(regular_texture[1:], (10, 3))
            self.assertEqual(fullscreen_texture[1:], (width, height))
            np.testing.assert_array_equal(viewer.get_frame().numpy(), image)
        finally:
            viewer.close()

    def test_recreated_viewer_renders_frame(self):
        """Verify a viewer renders after a previous viewer was closed."""
        for cycle in range(2):
            with self.subTest(cycle=cycle):
                viewer = _make_headless_viewer_gl_or_skip(self)
                try:
                    self.assertTrue(viewer.is_running())
                    width = viewer.renderer._screen_width
                    height = viewer.renderer._screen_height
                    image = np.full((height, width, 3), (31, 127, 223), dtype=np.uint8)

                    viewer.begin_frame(0.0)
                    viewer.log_image("color", image, fullscreen=True)
                    viewer.end_frame()

                    np.testing.assert_array_equal(viewer.get_frame().numpy(), image)
                finally:
                    viewer.close()

    def test_vsync_restore_after_window_close(self):
        """Restore vsync without raising after the user closed the window."""
        viewer = _make_headless_viewer_gl_or_skip(self)
        self.addCleanup(viewer.close)
        viewer.renderer.window.close()
        self.assertIsNone(viewer.renderer.window.context)
        viewer.vsync = True

    def test_failed_viewer_setup_closes_its_window(self):
        """Close the window when renderer or viewer setup fails after creating it."""
        _make_headless_viewer_gl_or_skip(self).close()
        import pyglet

        open_windows = len(pyglet.app.windows)
        for module, name in ((opengl, "ShaderShape"), (viewer_gl, "ImageLogger")):
            with (
                self.subTest(failure=name),
                mock.patch.object(module, name, side_effect=RuntimeError("setup failed")),
            ):
                with self.assertRaisesRegex(RuntimeError, "setup failed"):
                    ViewerGL(width=64, height=48, headless=True)
                self.assertEqual(len(pyglet.app.windows), open_windows)

    def test_viewer_constructor_known_backend_error_skips(self):
        """Verify unavailable display/backend errors skip GL-dependent coverage."""
        unavailable_error = type(
            "ConfigException",
            (Exception,),
            {"__module__": "pyglet.gl"},
        )

        with (
            mock.patch.object(newton.viewer, "ViewerGL", side_effect=unavailable_error("no GL config")),
            self.assertRaises(unittest.SkipTest),
        ):
            _make_headless_viewer_gl_or_skip(self)

    def test_viewer_constructor_pyglet_backend_display_error_skips(self):
        """Verify pyglet backend display errors skip GL-dependent coverage."""
        unavailable_error = type(
            "NoSuchDisplayException",
            (Exception,),
            {"__module__": "pyglet.display.xlib"},
        )

        with (
            mock.patch.object(newton.viewer, "ViewerGL", side_effect=unavailable_error("no display")),
            self.assertRaises(unittest.SkipTest),
        ):
            _make_headless_viewer_gl_or_skip(self)

    def test_viewer_constructor_pyglet_missing_function_error_skips(self):
        """Verify pyglet missing GL function errors skip GL-dependent coverage."""
        unavailable_error = type(
            "MissingFunctionException",
            (Exception,),
            {"__module__": "pyglet.gl.lib"},
        )

        with (
            mock.patch.object(newton.viewer, "ViewerGL", side_effect=unavailable_error("glCreateShader unavailable")),
            self.assertRaises(unittest.SkipTest),
        ):
            _make_headless_viewer_gl_or_skip(self)

    def test_viewer_constructor_unexpected_error_raises(self):
        """Verify unexpected ViewerGL constructor errors fail the test."""
        with (
            mock.patch.object(newton.viewer, "ViewerGL", side_effect=RuntimeError("initialization regression")),
            self.assertRaisesRegex(RuntimeError, "initialization regression"),
        ):
            _make_headless_viewer_gl_or_skip(self)

    def test_cpu_viewer_uses_host_pbo_readback(self):
        """Verify CPU get_frame uses host PBO readback without CUDA interop."""
        pixels = np.array(
            [
                [10, 11, 12],
                [20, 21, 22],
                [30, 31, 32],
                [40, 41, 42],
            ],
            dtype=np.uint8,
        ).reshape(-1)
        fake_gl = _FakeGL(pixels)
        viewer = ViewerGL.__new__(ViewerGL)
        viewer._rendering_paused = False
        viewer.device = wp.get_device("cpu")
        viewer.renderer = SimpleNamespace(
            _screen_width=2,
            _screen_height=2,
            _frame_fbo=3,
            _workspace_rect=None,
        )
        viewer.gui = None
        viewer._pbo = None
        viewer._wp_pbo = None
        viewer._pbo_host_buffer = None

        with (
            mock.patch.object(RendererGL, "gl", fake_gl),
            mock.patch.object(
                wp,
                "RegisteredGLBuffer",
                side_effect=AssertionError("CPU readback must not use CUDA-GL interop"),
            ),
        ):
            frame = viewer.get_frame()
            output = wp.empty_like(frame)
            self.assertIs(viewer.get_frame(output=output), output)
            np.testing.assert_array_equal(output.numpy(), frame.numpy())

        np.testing.assert_array_equal(
            frame.numpy(),
            np.array(
                [
                    [[30, 31, 32], [40, 41, 42]],
                    [[10, 11, 12], [20, 21, 22]],
                ],
                dtype=np.uint8,
            ),
        )
        self.assertEqual(frame.device, wp.get_device("cpu"))
        self.assertEqual(fake_gl.readback_count, 2)

    def test_texture_affine_transform_matches_authored_coordinates(self):
        """Apply a UsdTransform2d affine mapping exactly once before GL sampling."""
        viewer = _make_headless_viewer_gl_or_skip(self, width=320, height=240)

        try:
            renderer = viewer.renderer
            renderer.draw_sky = False
            renderer.sky_upper = (0.0, 0.0, 0.0)
            renderer.sky_lower = (0.0, 0.0, 0.0)
            renderer.draw_shadows = False
            renderer.diffuse_scale = 0.0
            renderer.specular_scale = 0.0
            renderer.spotlight_enabled = False
            renderer.ambient_sky = (1.0, 1.0, 1.0)
            renderer.ambient_ground = (1.0, 1.0, 1.0)
            renderer.exposure = 1.0
            viewer.set_camera(wp.vec3(0.0, -3.0, 2.5), pitch=0.0, yaw=0.0)
            viewer.camera.look_at((0.0, 0.0, 0.0))

            points = np.array(
                [(-1.0, -0.8, 0.0), (1.0, -0.8, 0.0), (1.0, 0.8, 0.0), (-1.0, 0.8, 0.0)],
                dtype=np.float32,
            )
            indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
            normals = np.array([(0.0, 0.0, 1.0)] * 4, dtype=np.float32)
            source_uvs = np.array([(0.08, 0.13), (1.21, 0.19), (1.14, 1.08), (0.03, 1.02)], dtype=np.float32)
            y, x = np.mgrid[:72, :96]
            texture = np.stack(
                (
                    32 + 192 * ((x // 12 + 2 * (y // 18)) % 2),
                    24 + 208 * ((y // 9) % 2),
                    16 + ((5 * x + 3 * y) % 60) * 4,
                ),
                axis=-1,
            ).astype(np.uint8)
            xforms = wp.array([wp.transform_identity()], dtype=wp.transform, device=viewer.device)
            scales = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=viewer.device)
            colors = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=viewer.device)
            materials = wp.array([(0.5, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=viewer.device)

            def render(uvs: np.ndarray, texture_transform=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))) -> np.ndarray:
                mesh = newton.Mesh(
                    points,
                    indices,
                    normals=normals,
                    uvs=uvs,
                    compute_inertia=False,
                    texture=texture,
                    texture_transform=texture_transform,
                )
                viewer.log_geo(
                    "/test/texture_transform",
                    newton.GeoType.MESH,
                    (1.0, 1.0, 1.0),
                    0.0,
                    True,
                    geo_src=mesh,
                    hidden=True,
                )
                viewer.log_instances(
                    "/test/texture_transform_instance",
                    "/test/texture_transform",
                    xforms,
                    scales,
                    colors,
                    materials,
                )
                for _ in range(2):
                    viewer.begin_frame(0.0)
                    viewer.end_frame()
                return viewer.get_frame().numpy()

            scale = np.array((0.7, 1.3), dtype=np.float32)
            translate = np.array((0.13, 0.27), dtype=np.float32)
            rotate = 37.0

            angle = np.deg2rad(rotate)
            cosine, sine = np.cos(angle), np.sin(angle)
            scaled = source_uvs * scale
            expected_uvs = (
                np.column_stack(
                    (
                        cosine * scaled[:, 0] - sine * scaled[:, 1],
                        sine * scaled[:, 0] + cosine * scaled[:, 1],
                    )
                )
                + translate
            )
            texture_transform = (
                (scale[0] * cosine, -scale[1] * sine, translate[0]),
                (scale[0] * sine, scale[1] * cosine, translate[1]),
            )
            actual = render(source_uvs, texture_transform=texture_transform)
            expected = render(expected_uvs.astype(np.float32))

            visible = np.any(expected > 8, axis=2)
            self.assertGreater(np.std(expected[visible]), 30.0, "the texture control was not visibly asymmetric")
            self.assertLess(np.abs(actual.astype(np.int16) - expected.astype(np.int16))[visible].mean(), 2.0)
        finally:
            viewer.close()


class TestCameraClip(unittest.TestCase):
    def setUp(self):
        # A 2e8 m quad with UVs, offset like an imported USD ground.
        self.vertices = np.array(
            [
                (-0.5, -0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                (0.5, -0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
                (0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
                (-0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
            ]
        )
        self.triangles = np.array([(0, 1, 2), (0, 2, 3)])
        # Column-major layout of the instance buffer: row 3 holds the translation.
        self.xform = np.diag([2.0e8, 2.0e8, 1.0, 1.0])
        self.xform[3, :3] = (-850000.0, 850000.0, 0.0)

    def test_clip_keeps_the_ground_inside_the_box(self):
        """Clip huge triangles to the box and keep their attributes consistent."""
        lower = np.array((-7.0, -12.0, -10.0))
        upper = np.array((13.0, 8.0, 10.0))
        vertices, indices, lines = opengl._clip_triangles_to_box(
            self.vertices, self.triangles, self.xform, lower, upper
        )

        # The source edges are far from the box, so clipping must not add edges.
        self.assertEqual(len(lines), 0)
        local = vertices[:, :3].astype(np.float64)
        world = local @ self.xform[:3, :3] + self.xform[3, :3]
        # Float32 local coordinates scaled by 2e8 resolve world positions to about 0.1 m.
        self.assertTrue(np.all((world > lower - 0.2) & (world < upper + 0.2)), f"clipped vertices {world}")
        np.testing.assert_allclose(vertices[:, 3:6], np.tile((0.0, 0.0, 1.0), (len(vertices), 1)))
        np.testing.assert_allclose(vertices[:, 6:], local[:, :2] + 0.5, atol=1.0e-6)

        corners = world[indices.reshape(-1, 3)]
        area = 0.5 * np.abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]).sum()
        self.assertAlmostEqual(area, 400.0, delta=8.0)

    def test_clip_drops_triangles_outside_the_box(self):
        """Return no geometry when the box does not reach the ground."""
        vertices, indices, lines = opengl._clip_triangles_to_box(
            self.vertices, self.triangles, self.xform, np.array((-10.0, -10.0, 90.0)), np.array((10.0, 10.0, 110.0))
        )
        self.assertEqual(vertices.shape, (0, 8))
        self.assertEqual(len(indices), 0)
        self.assertEqual(len(lines), 0)

    def test_clip_boxes_cover_the_reach_in_growing_rings(self):
        """Cover the reach with a small box at the camera and rings of larger boxes around it."""
        center = np.array((3.0, -2.0, 1.0))
        boxes = opengl._camera_clip_boxes(center, 2000.0)
        half_sizes = np.array([np.max(upper - lower) / 2.0 for lower, upper in boxes])

        self.assertEqual(half_sizes[0], opengl.CAMERA_CLIP_HALF_SIZE)
        self.assertEqual(len(boxes), 1 + 26 * 2)
        lowers = np.array([lower for lower, _ in boxes])
        uppers = np.array([upper for _, upper in boxes])
        # Rings grow from 256 m to 1024 m, and the outermost one stops at 2048 m
        # instead of overshooting the 2000 m reach to 4096 m.
        np.testing.assert_allclose(lowers.min(axis=0), center - 2048.0)
        np.testing.assert_allclose(uppers.max(axis=0), center + 2048.0)

        rng = np.random.default_rng(0)
        points = center + rng.uniform(-2000.0, 2000.0, size=(2000, 3))
        covered = np.any(np.all((points[:, None] >= lowers) & (points[:, None] <= uppers), axis=-1), axis=1)
        self.assertTrue(covered.all(), "some points within the reach are not covered")
        # Pieces far from the camera may be larger than the pieces near it.
        distance = np.array([np.max(np.maximum(lower - center, center - upper)) for lower, upper in boxes[1:]])
        self.assertTrue(np.all(half_sizes[1:] <= 4.0 * np.maximum(distance, opengl.CAMERA_CLIP_HALF_SIZE)))

    def test_clip_boxes_without_overlap_cover_the_ground_once(self):
        """Tile the ground exactly once for transparent surfaces and with a small overlap otherwise."""
        xform = np.diag([2.0e8, 2.0e8, 1.0, 1.0])
        # At 256 m the ground lies exactly on faces that neighboring boxes share.
        for height in (1.0, 256.0):
            areas = {}
            for overlap in (False, True):
                boxes = opengl._camera_clip_boxes(np.array((0.0, 0.0, height)), 2000.0, overlap=overlap)
                vertices, indices, _ = opengl._clip_triangles_to_boxes(self.vertices, self.triangles, xform, boxes)
                corners = vertices[indices.reshape(-1, 3), :2].astype(np.float64) * 2.0e8
                edges = corners[:, 1:] - corners[:, :1]
                cross = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
                areas[overlap] = 0.5 * np.abs(cross).sum()

            self.assertAlmostEqual(areas[False] / 4096.0**2, 1.0, places=5, msg=f"camera at {height} m")
            self.assertGreater(areas[True] / 4096.0**2, 1.0 + 1.0e-5, msg=f"camera at {height} m")

    def test_clip_keeps_only_source_edges(self):
        """Report the source diagonal inside the box but none of the edges that clipping adds."""
        xform = np.diag([2.0e8, 2.0e8, 1.0, 1.0])
        vertices, _, lines = opengl._clip_triangles_to_box(
            self.vertices, self.triangles, xform, np.array((-10.0, -10.0, -10.0)), np.array((10.0, 10.0, 10.0))
        )

        # Both triangles share the diagonal x == y, which crosses the whole box.
        segments = vertices[lines.reshape(-1, 2), :2].astype(np.float64) * 2.0e8
        self.assertEqual(len(segments), 2)
        np.testing.assert_allclose(segments[..., 0], segments[..., 1], atol=0.1)
        np.testing.assert_allclose(np.sort(np.abs(segments[..., 0]), axis=-1), np.full((2, 2), 10.0), atol=0.1)


class TestViewerGLMinimumVersion(unittest.TestCase):
    def setUp(self):
        try:
            pyglet = import_pyglet_window()
        except Exception as exc:
            if not _is_viewer_gl_unavailable_error(self, exc):
                raise
            self.skipTest(f"pyglet window backend not available: {exc}")
        self.pyglet = pyglet
        # RendererGL caches its GL module, which is not pyglet.gl after a failed pyglet import.
        RendererGL.initialize_gl()

    @staticmethod
    def _gl_1_1_context():
        info = mock.Mock()
        info.have_version.return_value = False
        info.get_version_string.return_value = "1.1.0"
        info.get_renderer.return_value = "GDI Generic"
        return mock.Mock(**{"get_info.return_value": info})

    def test_old_driver_is_rejected_before_opening_a_window(self):
        """Verify a driver below the minimum OpenGL version is rejected without opening a window."""
        pyglet = self.pyglet
        with (
            mock.patch.object(RendererGL.gl, "current_context", self._gl_1_1_context()),
            mock.patch.object(pyglet.window, "Window") as window,
            self.assertRaisesRegex(pyglet.gl.ContextException, r"OpenGL 3\.3 .*OpenGL 1\.1\.0 \(GDI Generic\)"),
        ):
            RendererGL(headless=True)
        window.assert_not_called()

    def test_old_window_context_is_rejected_and_closed(self):
        """Verify a window whose context is below the minimum OpenGL version is closed."""
        pyglet = self.pyglet
        window = mock.Mock(context=self._gl_1_1_context())
        with (
            mock.patch.object(RendererGL.gl, "current_context", None),
            mock.patch.object(pyglet.window, "Window", return_value=window),
            self.assertRaises(pyglet.gl.ContextException),
        ):
            RendererGL(headless=True)
        window.close.assert_called_once()


class TestViewerGLMultisampling(unittest.TestCase):
    def test_window_config_requests_the_scene_sample_count(self):
        """Verify the window config is negotiated at the scene's sample count.

        The scene is never drawn into the window's own buffer: it is rendered
        into the multi-sampled framebuffer allocated at ``msaa_samples`` and
        resolved into a texture. Requesting a different count from the window
        therefore buys a default framebuffer that goes unused, and narrows the
        set of drivers that can match the request.
        """
        viewer = _make_headless_viewer_gl_or_skip(self)

        try:
            # A driver offering no multi-sampled config at all reports 0, and a
            # backend that leaves the attribute unset reports None; any other
            # value has to agree with what the scene is rendered at.
            granted = viewer.renderer.window.config.samples or 0
            self.assertIn(granted, (0, viewer.renderer.msaa_samples))
        finally:
            viewer.close()

    def test_scene_keeps_msaa_without_a_multisampled_window_config(self):
        """Verify the scene stays anti-aliased when the window config has no MSAA."""
        try:
            pyglet = import_pyglet_window()
        except Exception as exc:
            if not _is_viewer_gl_unavailable_error(self, exc):
                raise
            self.skipTest(f"pyglet window backend not available: {exc}")

        real_window = pyglet.window.Window
        requested_samples = []

        def _reject_multisampled_config(*args, **kwargs):
            """Stand in for a driver that matches no multi-sampled window config."""
            config = kwargs.pop("config", None)
            if config is not None:
                requested_samples.append(config.samples)
                raise pyglet.window.NoSuchConfigException("no multi-sampled config")
            return real_window(*args, **kwargs)

        with mock.patch.object(pyglet.window, "Window", _reject_multisampled_config):
            viewer = _make_headless_viewer_gl_or_skip(self)

        try:
            # _setup_frame_buffer creates the multi-sampled framebuffer before
            # checking it, so a driver that cannot complete one leaves the
            # framebuffer behind and only zeroes the sample count. A missing
            # framebuffer instead means the window-config fallback disabled the
            # scene's MSAA, which is the regression under test.
            self.assertIsNotNone(viewer.renderer._frame_msaa_fbo)
            if viewer.renderer.msaa_samples == 0:
                self.skipTest("no complete multi-sampled framebuffer at this size")
            self.assertEqual(viewer.renderer.msaa_samples, RendererGL.MSAA_SAMPLES)
            self.assertEqual(requested_samples, [RendererGL.MSAA_SAMPLES])
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
