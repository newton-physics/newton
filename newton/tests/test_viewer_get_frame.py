# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import ctypes
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.viewer
from newton._src.viewer import viewer_gl
from newton._src.viewer.gl import opengl
from newton._src.viewer.gl.opengl import RendererGL
from newton._src.viewer.viewer_gl import ViewerGL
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

        gui = mock.Mock()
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


class TestViewerGLGetFrame(unittest.TestCase):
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

    def test_clip_copies_triangles_inside_the_box(self):
        """Copy triangles inside the box unchanged with all their edges, next to clipped ones."""
        small = np.array(
            [
                (1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.3),
                (2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.4, 0.3),
                (1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.5),
            ]
        )
        vertices = np.concatenate((self.vertices * (2.0e8, 2.0e8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), small))
        triangles = np.concatenate((self.triangles, [(4, 5, 6)]))
        clipped, indices, lines = opengl._clip_triangles_to_box(
            vertices, triangles, np.eye(4), np.array((-10.0, -10.0, -10.0)), np.array((10.0, 10.0, 10.0))
        )

        np.testing.assert_allclose(clipped[:3], small)
        np.testing.assert_array_equal(indices[:3], (0, 1, 2))
        np.testing.assert_array_equal(lines[:6], (0, 1, 1, 2, 2, 0))
        # The huge triangles still clip to the box, and only their shared diagonal is a source edge.
        self.assertEqual(len(indices), 3 + 4 * 3)
        self.assertEqual(len(lines), 6 + 2 * 2)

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
