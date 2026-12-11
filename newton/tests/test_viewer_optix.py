# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import ctypes
import inspect
import threading
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.viewer.optix_recording import LiveMp4Recorder
from newton._src.viewer.picking import Picking
from newton._src.viewer.viewer_optix import _load_cuda_stream_driver
from newton.tests.unittest_utils import requires
from newton.viewer import ViewerBase, ViewerGL, ViewerOptix

try:
    import warp_optix
except ImportError:
    warp_optix = None


class _FakeScene:
    def __init__(self):
        self._meshes = []
        self._instances = []

    def set_instance_material_ids_host(self, material_ids):
        del material_ids


class _FakeOptixApi:
    def __init__(self, width: int = 8, height: int = 6):
        self.width = width
        self.height = height
        self.scene = _FakeScene()
        self.viewer = type("FakePathTracer", (), {"tonemapped_output": None})()
        self.temporal_reset_count = 0
        self.tonemap_exposure = 1.0
        self.tonemap_contrast = 1.0
        self.tonemap_saturation = 1.0
        self.sky_parameters = None
        self.camera_look_at = None
        self.max_bounces = 3
        self.max_compiled_bounces = 3

    def initialize(self):
        return True

    def set_use_procedural_sky(self, enabled):
        del enabled

    def set_ray_budget(self, *, max_bounces=None, **kwargs):
        del kwargs
        if max_bounces is not None:
            self.max_bounces = max_bounces

    def set_sky_parameters(self, **kwargs):
        self.sky_parameters = kwargs

    def set_camera_look_at(self, position, target, up, fov):
        self.camera_look_at = (
            np.asarray(position),
            np.asarray(target),
            np.asarray(up),
            float(fov),
        )

    def get_frame_uint8(self):
        return np.full((self.height, self.width, 4), 127, dtype=np.uint8)

    def reset_temporal_history(self):
        self.temporal_reset_count += 1

    def clear_scene(self):
        self.scene = _FakeScene()

    def close(self):
        return


class TestViewerOptix(unittest.TestCase):
    @requires("warp_optix")
    def test_multi_world_pick_without_drag(self):
        """Keep mouse-down forces gentle and isolated to the picked world."""
        world = newton.ModelBuilder()
        body = world.add_body(
            mass=1.0, inertia=wp.mat33(0.004, 0.0, 0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.004), lock_inertia=True
        )
        world.add_shape_sphere(body, radius=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(world, 4)
        model = builder.finalize(device="cpu")
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=_FakeOptixApi())
        try:
            # Exercise the backend picking initialization without building an OptiX scene.
            viewer.model = model
            viewer._initialize_picking(model)
            viewer.set_world_offsets((0.65, 0.65, 0.0))
            reference = Picking(model, world_offsets=viewer.world_offsets)
            for index, offset in enumerate(viewer.world_offsets.numpy()):
                for speed in (0.0, 0.001):
                    with self.subTest(world=index, speed=speed):
                        state = model.state()
                        velocity = np.zeros((4, 6), dtype=np.float32)
                        velocity[index, 2] = speed
                        state.body_qd.assign(velocity)
                        origin = wp.vec3(*offset) + wp.vec3(0.0, 0.0, 1.0)
                        direction = wp.vec3(0.0, 0.0, -1.0)
                        viewer.picking.pick(state, origin, direction)
                        self.assertEqual(viewer.picking.pick_body, index)
                        viewer.picking.update(origin, direction)
                        viewer.apply_forces(state)
                        actual = state.body_f.numpy().copy()
                        state.clear_forces()
                        reference.pick(state, origin, direction)
                        reference.update(origin, direction)
                        reference._apply_picking_force(state)
                        np.testing.assert_allclose(actual, state.body_f.numpy(), atol=1.0e-6)
                        np.testing.assert_array_equal(np.delete(actual, index, axis=0), 0.0)
                        if speed:
                            next_speed = speed + actual[index, 2] / float(model.body_mass.numpy()[index]) / 120.0
                            self.assertGreaterEqual(next_speed, 0.0)
                            self.assertLess(next_speed, speed)
                        else:
                            np.testing.assert_allclose(actual, 0.0, atol=1.0e-6)
                        # Dragging still produces the standard spring force.
                        moved_origin = origin + wp.vec3(0.001, 0.0, 0.0)
                        state.clear_forces()
                        viewer.picking.update(moved_origin, direction)
                        viewer.apply_forces(state)
                        actual = state.body_f.numpy().copy()
                        state.clear_forces()
                        reference.update(moved_origin, direction)
                        reference._apply_picking_force(state)
                        np.testing.assert_allclose(actual, state.body_f.numpy(), atol=1.0e-6)
                        self.assertGreater(actual[index, 0], 0.0)
        finally:
            viewer.close()

    def test_authored_mesh_material_detection(self):
        """Apply fallback materials only to meshes without authored PBR data."""
        model = SimpleNamespace(
            shape_source=[
                SimpleNamespace(roughness=None, metallic=None, texture=None),
                SimpleNamespace(roughness=0.2, metallic=None, texture=None),
            ]
        )
        batch = SimpleNamespace(geo_type=newton.GeoType.MESH, model_shapes=[0])
        self.assertFalse(ViewerOptix._has_authored_mesh_material(model, batch))

        batch.model_shapes = [1]
        self.assertTrue(ViewerOptix._has_authored_mesh_material(model, batch))

    @requires("warp_optix")
    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_packed_model_updates_preserve_live_state(self):
        """Batch different meshes while retaining world offsets and live colors."""
        world = newton.ModelBuilder()
        for i in range(3):
            body = world.add_body(xform=wp.transform(wp.vec3(float(i), 0.0, 1.0), wp.quat_identity()))
            world.add_shape_box(body, hx=0.1 + 0.01 * i, hy=0.1, hz=0.1)
        world.add_shape_capsule(body, radius=0.05, half_height=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(world, 2)
        builder.add_ground_plane()
        model = builder.finalize(device="cuda:0")
        viewer = ViewerOptix(
            width=64,
            height=48,
            device="cuda:0",
            headless=True,
            num_frames=9,
            enable_imgui=False,
            enable_dlss_rr=False,
        )
        try:
            self.assertEqual(viewer.active_denoiser, "none")
            viewer.dlss_quality = "quality"
            self.assertEqual(viewer.dlss_quality, "quality")
            self.assertEqual(viewer._api.dlss_quality, "max_quality")
            viewer.dlss_quality = "native"
            self.assertEqual(viewer.dlss_quality, "native")
            self.assertEqual(viewer._api.dlss_quality, "dlaa")
            viewer.dlss_quality = "performance"
            self.assertEqual(viewer.dlss_quality, "performance")
            self.assertEqual(viewer._api.dlss_quality, "max_perf")
            viewer.set_model(model)
            with self.assertRaisesRegex(NotImplementedError, "single scene layer"):
                viewer.activate("second")
            self.assertIs(viewer.model, model)
            viewer.set_world_offsets((4.0, 0.0, 0.0))
            state = model.state()
            for _ in range(4):
                viewer.begin_frame(0.0)
                viewer.log_state(state)
                viewer.end_frame()
            poses = state.body_q.numpy()
            poses[:, 2] += 0.25
            state.body_q.assign(poses)
            colors = np.tile((0.2, 0.7, 0.4), (model.shape_count, 1)).astype(np.float32)
            model.shape_color.assign(colors)
            with (
                mock.patch.object(
                    viewer._api, "set_instance_transform_arrays", wraps=viewer._api.set_instance_transform_arrays
                ) as transforms,
                mock.patch.object(
                    viewer._api, "set_instance_material_arrays", wraps=viewer._api.set_instance_material_arrays
                ) as materials,
            ):
                viewer.begin_frame(1.0 / 60.0)
                viewer.log_state(state)
                viewer.end_frame()
                self.assertEqual(transforms.call_count, 1)
                self.assertEqual(materials.call_count, 1)
            packed = viewer._shape_instance_arrays
            expected = model.shape_transform.numpy()[viewer._slot_to_shape].copy()
            parents = model.shape_body.numpy()[viewer._slot_to_shape]
            movable = parents >= 0
            expected[movable, :3] += poses[parents[movable], :3]
            worlds = model.shape_world.numpy()[viewer._slot_to_shape]
            local = worlds >= 0
            expected[local, :3] += viewer.world_offsets.numpy()[worlds[local]]
            np.testing.assert_allclose(packed["world_xforms"].numpy(), expected, atol=1e-6)
            cached = viewer._packed_shape_updates[viewer._active_layer_id]
            expected_colors = colors[viewer._slot_to_shape].copy()
            expected_colors[cached[-3].numpy() != 0] = viewer._ground_color
            np.testing.assert_allclose(cached[-2].numpy(), expected_colors, atol=1e-6)
            np.testing.assert_allclose(viewer.model_shape_color.numpy(), colors[viewer._slot_to_shape], atol=1e-6)
            for visible in (False, True):
                viewer.set_layer_visible(viewer._active_layer_id, visible)
                viewer.begin_frame(0.0)
                viewer.log_state(state)
                viewer.end_frame()
                self.assertTrue(all(b.hidden != visible for b in viewer._batches.values()))
            for visible_worlds, total in (([1], 5), (None, 9)):
                viewer.set_visible_worlds(visible_worlds, reflow=False)
                viewer.begin_frame(0.0)
                viewer.log_state(state)
                viewer.end_frame()
                self.assertEqual(sum(b.active_count for b in viewer._batches.values()), total)
            self.assertFalse(viewer.is_running())
            output = wp.empty((48, 64, 3), dtype=wp.uint8, device=viewer.device)
            self.assertIs(viewer.get_frame(output=output), output)
            with self.assertRaisesRegex(NotImplementedError, "does not include the UI"):
                viewer.get_frame(render_ui=True)
            frame = output.numpy()
            expected_frame = viewer._api.get_frame_uint8()[::-1, :, :3]
            np.testing.assert_allclose(frame, expected_frame, atol=1)
            self.assertEqual(frame.shape, (48, 64, 3))
            self.assertGreater(int(np.ptp(frame)), 0)
        finally:
            viewer.close()

    def test_log_state_draws_picking_line(self):
        """Draw the shared cyan pick line from the picked point to the target, then clear it."""
        world = newton.ModelBuilder()
        body = world.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), mass=1.0)
        world.add_shape_sphere(body, radius=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(world, 2)
        model = builder.finalize(device="cpu")
        state = model.state()
        offsets = wp.array([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)], dtype=wp.vec3, device="cpu")

        viewer = ViewerOptix.__new__(ViewerOptix)
        viewer.device = model.device
        viewer.model = model
        viewer.model_changed = False
        viewer._rendering_paused = False
        viewer.world_offsets = offsets
        viewer.picking_enabled = True
        viewer._picking = Picking(model, world_offsets=offsets)
        # Pick the body in the second world through its visual (offset) position.
        viewer._picking.pick(state, wp.vec3(2.0, 0.0, 2.0), wp.vec3(0.0, 0.0, -1.0))
        self.assertEqual(viewer.picking.pick_body, 1)
        viewer._picking.update(wp.vec3(2.0, 0.0, 2.0) + wp.vec3(0.0, 0.3, 0.0), wp.vec3(0.0, 0.0, -1.0))

        with (
            mock.patch.object(viewer, "_log_shapes_packed", return_value=True),
            mock.patch.object(viewer, "_log_gaussian_shapes"),
            mock.patch.object(viewer, "_log_non_shape_state"),
            mock.patch.object(viewer, "log_lines") as log_lines,
        ):
            viewer.log_state(state)
            name, starts, ends, colors = log_lines.call_args.args
            self.assertEqual(name, "picking_line")
            self.assertFalse(log_lines.call_args.kwargs["hidden"])
            offset = offsets.numpy()[1]
            np.testing.assert_allclose(starts.numpy()[0], np.asarray(viewer.picking.pick_point) + offset, atol=1.0e-6)
            np.testing.assert_allclose(ends.numpy()[0], np.asarray(viewer.picking.pick_target) + offset, atol=1.0e-6)
            np.testing.assert_allclose(starts.numpy()[0], (2.0, 0.0, 0.6), atol=1.0e-5)
            np.testing.assert_allclose(colors.numpy()[0], (0.0, 1.0, 1.0))

            viewer._picking.release()
            viewer.log_state(state)
            log_lines.assert_called_with("picking_line", None, None, None)

    def test_snapshot_wait_does_not_drain_physics(self):
        """Rendering waits for the snapshot, while the next step remains asynchronous."""
        calls = []
        render_stream, simulation_stream = SimpleNamespace(wait_stream=calls.append), object()
        viewer = SimpleNamespace(
            supports_simulation_render_overlap=True,
            _deferred_simulation_in_flight=False,
            _deferred_simulation_stream=simulation_stream,
            device=object(),
        )
        with (
            mock.patch.object(wp, "get_stream", return_value=render_stream),
            mock.patch.object(wp, "ScopedStream", side_effect=lambda *args, **kwargs: nullcontext()),
            mock.patch.object(wp, "wait_stream", side_effect=calls.append),
        ):
            ViewerOptix.launch_simulation_step(
                viewer,
                lambda: calls.append("step"),
                prepare_render_state=lambda: calls.append("snapshot"),
            )
        self.assertEqual(calls, ["snapshot", simulation_stream, "step"])
        self.assertTrue(viewer._deferred_simulation_in_flight)

    @requires("warp_optix")
    @unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
    def test_simulation_stream_uses_highest_available_priority(self):
        """Verify snapshot ordering and the installed driver's nonblocking stream flags."""
        viewer = ViewerOptix(width=64, height=48, device="cuda:0", headless=True, enable_dlss_rr=False)
        self.addCleanup(viewer.close)
        self.assertTrue(viewer.supports_simulation_render_overlap)
        values = wp.full(1, 3, dtype=wp.int32, device=viewer.device)
        snapshot = wp.zeros_like(values)
        wp.synchronize_device(viewer.device)  # the snapshot copy runs on another stream
        viewer.launch_simulation_step(lambda: values.fill_(7), prepare_render_state=lambda: wp.copy(snapshot, values))
        np.testing.assert_array_equal(snapshot.numpy(), [3])
        viewer.synchronize_simulation_step()
        np.testing.assert_array_equal(values.numpy(), [7])

        driver = _load_cuda_stream_driver()
        pointer = ctypes.c_void_p(viewer._deferred_simulation_stream.cuda_stream)
        flags = ctypes.c_uint()
        priority = ctypes.c_int()
        highest = ctypes.c_int()
        with wp.ScopedDevice(viewer.device):
            self.assertEqual(driver.cuStreamGetFlags(pointer, ctypes.byref(flags)), 0)
            self.assertEqual(driver.cuStreamGetPriority(pointer, ctypes.byref(priority)), 0)
            self.assertEqual(driver.cuCtxGetStreamPriorityRange(None, ctypes.byref(highest)), 0)
        self.assertEqual(flags.value, 1)
        self.assertEqual(priority.value, highest.value)

    def test_failed_simulation_callback_keeps_stream_in_flight(self):
        """A callback that raises can leave queued GPU work for the next synchronization."""
        viewer = SimpleNamespace(
            supports_simulation_render_overlap=True,
            _deferred_simulation_in_flight=False,
            _deferred_simulation_stream=object(),
            device=object(),
        )
        with (
            mock.patch.object(wp, "get_stream", return_value=object()),
            mock.patch.object(wp, "ScopedStream", return_value=nullcontext()),
            mock.patch.object(wp, "wait_stream"),
            self.assertRaisesRegex(RuntimeError, "failed step"),
        ):
            ViewerOptix.launch_simulation_step(viewer, mock.Mock(side_effect=RuntimeError("failed step")))
        self.assertTrue(viewer._deferred_simulation_in_flight)

    def test_recording_drops_frames_without_waiting_on_render_thread(self):
        """The capture path only queues GPU work, even when the writer has not consumed a slot."""
        recorder = LiveMp4Recorder()
        recorder._proc = object()
        recorder._shape = (32, 32)
        recorder._copy_stream = mock.Mock()
        recorder._slots = [
            SimpleNamespace(gpu=object(), host=object(), packed=object(), copied=object()) for _ in range(2)
        ]
        for slot in recorder._slots:
            recorder._free.put(slot)
        ldr = SimpleNamespace(shape=recorder._shape)
        stream = mock.Mock()
        with (
            mock.patch.object(wp, "ScopedStream", return_value=nullcontext()),
            mock.patch.object(wp, "launch"),
            mock.patch.object(wp, "copy"),
            mock.patch.object(wp, "synchronize_event") as wait,
        ):
            recorder.capture(ldr, stream, 0.0)
            recorder.capture(ldr, stream, 1.0 / 60.0)
            recorder.capture(ldr, stream, 2.0 / 60.0)
        wait.assert_not_called()
        for slot in recorder._slots:
            self.assertIs(recorder._ready.get_nowait(), slot)
        self.assertEqual(recorder.dropped, 1)

        # The next accepted frame covers the dropped interval, so the video keeps its length.
        recorder._free.put(recorder._slots[0])
        with (
            mock.patch.object(wp, "ScopedStream", return_value=nullcontext()),
            mock.patch.object(wp, "launch"),
            mock.patch.object(wp, "copy"),
        ):
            recorder.capture(ldr, stream, 3.0 / 60.0)
        self.assertEqual(recorder._ready.get_nowait().repeats, 2)

    def test_recording_continues_after_simulation_time_restarts(self):
        """A reset that restarts simulation time continues the video instead of dropping frames."""
        recorder = LiveMp4Recorder()
        recorder._proc = object()
        recorder._shape = (32, 32)
        recorder._copy_stream = mock.Mock()
        recorder._slots = [
            SimpleNamespace(gpu=object(), host=object(), packed=object(), copied=object()) for _ in range(4)
        ]
        ldr = SimpleNamespace(shape=recorder._shape)
        stream = mock.Mock()
        with (
            mock.patch.object(wp, "ScopedStream", return_value=nullcontext()),
            mock.patch.object(wp, "launch"),
            mock.patch.object(wp, "copy"),
        ):
            for time in (5.0, 5.0 + 1.0 / 60.0, 0.0, 1.0 / 60.0):
                recorder._free.put(recorder._slots[0])
                recorder.capture(ldr, stream, time)
        repeats = [recorder._ready.get_nowait().repeats for _ in range(4)]
        self.assertEqual(repeats, [1, 1, 1, 1])
        self.assertEqual(recorder._next_frame, 4)
        self.assertEqual(recorder.dropped, 0)

    def test_stop_drains_recording_slots_before_releasing_buffers(self):
        """Closing drains pending copies on the encoder thread before freeing frame buffers."""
        recorder = LiveMp4Recorder()
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.return_value = 0
        recorder._proc = process
        recorder._output_path = Path("recording.mp4")
        device = np.zeros((2, 2, 3), dtype=np.uint8)
        host = np.ones((2, 2, 3), dtype=np.uint8)
        device_ref, host_ref = weakref.ref(device), weakref.ref(host)
        event = object()
        recorder._slots = [
            SimpleNamespace(
                gpu=device, host=SimpleNamespace(numpy=mock.Mock(return_value=host)), copied=event, repeats=1
            )
        ]
        del device, host
        recorder._ready.put(recorder._slots[0])
        calls = []

        def wait_for_copy(copy_event):
            calls.append(("copy", copy_event, threading.get_ident(), device_ref() is not None, host_ref() is not None))

        process.stdin.write.side_effect = lambda frame: calls.append(("write", frame.tobytes()))
        process.stdin.close.side_effect = lambda: calls.append(("close",))
        recorder._writer = threading.Thread(
            target=recorder._writer_loop,
            args=(process, recorder._ready, recorder._free, None),
            daemon=True,
        )
        with mock.patch.object(wp, "synchronize_event", side_effect=wait_for_copy):
            recorder._writer.start()
            worker_id = recorder._writer.ident
            self.assertEqual(recorder.stop(), Path("recording.mp4"))
        self.assertNotEqual(worker_id, threading.get_ident())
        self.assertEqual(calls, [("copy", event, worker_id, True, True), ("write", bytes([1]) * 12), ("close",)])
        self.assertFalse(recorder.is_recording)
        self.assertEqual(recorder._slots, [])

    def test_public_viewer_and_example_option(self):
        """Expose ViewerOptix through the public API and example parser."""
        self.assertTrue(issubclass(ViewerOptix, ViewerBase))
        parser = newton.examples.create_parser()
        viewer_action = next(action for action in parser._actions if action.dest == "viewer")
        self.assertIn("optix", viewer_action.choices)
        gl_parameters = inspect.signature(ViewerGL).parameters
        args = parser.parse_args([])
        self.assertEqual(args.optix_dlss_quality, "performance")
        self.assertEqual(args.optix_max_bounces, 3)
        self.assertEqual(args.optix_direct_light_samples, 1)
        self.assertEqual(args.optix_samples_per_frame, 1)
        self.assertEqual(args.optix_max_instances, 16384)
        self.assertEqual(parser.parse_args(["--optix-max-instances", "192001"]).optix_max_instances, 192001)
        self.assertFalse(args.optix_texture_mipmaps)
        self.assertTrue(parser.parse_args(["--optix-texture-mipmaps"]).optix_texture_mipmaps)
        optix_parameters = inspect.signature(ViewerOptix).parameters
        self.assertEqual(optix_parameters["width"].default, gl_parameters["width"].default)
        self.assertEqual(optix_parameters["height"].default, gl_parameters["height"].default)
        self.assertEqual(optix_parameters["max_instances"].default, 16384)
        self.assertEqual(optix_parameters["dlss_quality"].default, "performance")
        self.assertEqual(optix_parameters["max_bounces"].default, 3)
        self.assertEqual(optix_parameters["direct_light_samples"].default, 1)
        self.assertEqual(optix_parameters["samples_per_frame"].default, 1)
        self.assertEqual(optix_parameters["ground_checker_size"].default, 1.0)

    def test_ground_checker_subdivisions_use_metric_plane_extents(self):
        """Size plane checker subdivisions in meters and support disabling them."""
        viewer = ViewerOptix.__new__(ViewerOptix)
        viewer._ground_checker_size = 1.0
        viewer._mesh_ids = {"ground": 0}
        viewer._api = SimpleNamespace(
            scene=SimpleNamespace(
                _meshes=[
                    SimpleNamespace(
                        vertices=np.asarray(
                            ((-5.0, -3.0, 0.0), (5.0, -3.0, 0.0), (5.0, 3.0, 0.0), (-5.0, 3.0, 0.0)),
                            dtype=np.float32,
                        )
                    )
                ]
            )
        )

        self.assertEqual(viewer._checker_subdivisions_for_mesh("ground"), (10.0, 6.0))
        viewer._ground_checker_size = None
        self.assertEqual(viewer._checker_subdivisions_for_mesh("ground"), (0.0, 0.0))

    @requires("warp_optix")
    def test_manually_logged_plane_uses_metric_checkers(self):
        """Apply metric checkers to planes logged outside the active model."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api)
        try:
            xforms = wp.array([wp.transform_identity()], dtype=wp.transform, device="cpu")
            materials = wp.array([wp.vec4(0.8, 0.2, 0.0, 0.0)], dtype=wp.vec4, device="cpu")
            with mock.patch.object(ViewerBase, "log_shapes", autospec=True) as log_shapes:
                viewer.log_shapes(
                    "/manual/ground",
                    newton.GeoType.PLANE,
                    (10.0, 6.0),
                    xforms,
                    materials=materials,
                )

            forwarded = log_shapes.call_args.args[6].numpy()[0]
            np.testing.assert_allclose(forwarded, (0.8, 0.2, 10.0, 6.0))
        finally:
            viewer.close()

    @requires("warp_optix")
    def test_set_camera_updates_backend_pose(self):
        """Keep the configured camera pose through the first input update."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api)
        try:
            viewer.set_camera(wp.vec3(1.2, 0.75, 0.4), pitch=-12.0, yaw=180.0)
            viewer._update_camera_from_input(0.0)

            np.testing.assert_allclose(viewer._camera_position, (1.2, 0.75, 0.4))
            np.testing.assert_allclose(np.asarray(viewer.camera.pos), (1.2, 0.75, 0.4))
            self.assertAlmostEqual(viewer._camera_pitch, -12.0)
            self.assertAlmostEqual(viewer._camera_yaw, -180.0)
            viewer.set_camera(wp.vec3(2.0, 1.0, 0.5))
            np.testing.assert_allclose(viewer._camera_position, (2.0, 1.0, 0.5))
            self.assertAlmostEqual(viewer._camera_pitch, -12.0)
            self.assertAlmostEqual(viewer._camera_yaw, -180.0)
        finally:
            viewer.close()

    @requires("warp_optix")
    def test_set_camera_look_at_updates_shared_camera(self):
        """Apply authored look-at cameras through the shared Newton camera."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api)
        try:
            viewer.set_up_axis("Y")
            viewer.camera.up_axis = newton.Axis.Y
            viewer.set_camera_look_at((1.0, 3.0, 8.0), (1.0, 0.0, 0.0), fov=52.0, renderer_space=True)

            np.testing.assert_allclose(np.asarray(viewer.camera.pos), (1.0, 3.0, 8.0))
            self.assertEqual(viewer.camera.up_axis, newton.Axis.Y)
            self.assertAlmostEqual(viewer.camera.fov, 52.0)
            camera_direction = api.camera_look_at[1] - api.camera_look_at[0]
            self.assertAlmostEqual(float(np.dot(camera_direction, api.camera_look_at[2])), 0.0, places=6)
            self.assertGreater(api.camera_look_at[2][1], 0.0)
        finally:
            viewer.close()

    @requires("warp_optix")
    def test_usd_load_syncs_converted_up_axis(self):
        """Use renderer Y-up after converting the authored USD stage axis."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api)
        backend_type = ViewerOptix.__mro__[1]
        try:
            viewer.set_up_axis("Z")
            viewer.camera.up_axis = newton.Axis.Z
            with mock.patch.object(backend_type, "load_scene_from_usd", return_value=True):
                self.assertTrue(viewer.load_scene_from_usd("scene.usd"))

            self.assertEqual(viewer._up_axis, newton.Axis.Y)
            self.assertEqual(viewer.camera.up_axis, newton.Axis.Y)
        finally:
            viewer.close()

    @requires("warp_optix")
    def test_default_color_palette(self):
        """Remap automatic colors while preserving explicit and authored colors."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api)
        try:
            default_colors = np.asarray([ViewerBase._shape_color_map(i) for i in range(3)], dtype=np.float32)
            explicit_color = np.array((0.21, 0.43, 0.65), dtype=np.float32)
            default_colors[1] = explicit_color
            viewer.model = SimpleNamespace(shape_source=[None, None, SimpleNamespace(color=tuple(default_colors[2]))])
            viewer._optix_model_shape_batches["shapes"] = SimpleNamespace(model_shapes=[0, 1, 2])

            mapped = viewer._palette_colors("shapes", wp.array(default_colors, dtype=wp.vec3, device="cpu"))
            mapped_numpy = mapped.numpy()
            np.testing.assert_allclose(mapped_numpy[0], ViewerOptix._DEFAULT_COLOR_PALETTE[0])
            np.testing.assert_allclose(mapped_numpy[1], explicit_color)
            np.testing.assert_allclose(mapped_numpy[2], default_colors[2])

            viewer.set_default_color_palette(((0.9, 0.3, 0.0),))
            mapped = viewer._palette_colors("shapes", wp.array(default_colors, dtype=wp.vec3, device="cpu"))
            np.testing.assert_allclose(mapped.numpy()[0], (0.9, 0.3, 0.0))
            with self.assertRaises(ValueError):
                viewer.set_default_color_palette(())
        finally:
            viewer.close()

    @requires("warp_optix")
    def test_time_of_day_updates_sky(self):
        """Move the procedural sun and reset temporal history when time changes."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api)
        try:
            self.assertAlmostEqual(viewer.time_of_day, 12.0)
            self.assertAlmostEqual(viewer.sky_azimuth, 0.0)
            self.assertAlmostEqual(viewer.sky_intensity, 1.0)
            self.assertAlmostEqual(viewer.grayscale_sky, 0.0)
            self.assertIsNotNone(api.sky_parameters)
            self.assertEqual(api.temporal_reset_count, 0)
            np.testing.assert_allclose(api.sky_parameters["ground_color"], (0.4, 0.4, 0.4), atol=1.0e-5)
            self.assertAlmostEqual(api.sky_parameters["sun_glow_intensity"], 1.0)
            self.assertAlmostEqual(api.sky_parameters["grayscale"], 0.0)

            viewer.time_of_day = 0.0
            self.assertGreater(api.sky_parameters["sun_disk_intensity"], 0.0)
            night_peak = max(api.sky_parameters["night_color"])
            self.assertGreater(night_peak, 0.0)
            self.assertLess(night_peak, 0.001)

            viewer.grayscale_sky = 0.4
            self.assertEqual(api.temporal_reset_count, 2)
            self.assertAlmostEqual(api.sky_parameters["grayscale"], 0.4)
            viewer.sky_intensity = 1.5
            self.assertEqual(api.temporal_reset_count, 3)
            self.assertAlmostEqual(api.sky_parameters["multiplier"], 0.015)
            viewer.time_of_day = 18.0
            self.assertEqual(api.temporal_reset_count, 4)
            np.testing.assert_allclose(api.sky_parameters["sun_direction"], (1.0, 0.0, 0.0), atol=1.0e-6)
            viewer.sky_azimuth = -90.0
            self.assertEqual(api.temporal_reset_count, 5)
            np.testing.assert_allclose(api.sky_parameters["sun_direction"], (0.0, 0.0, 1.0), atol=1.0e-6)
            with self.assertRaises(ValueError):
                viewer.time_of_day = 25.0
            with self.assertRaises(ValueError):
                viewer.sky_azimuth = 181.0
            with self.assertRaises(ValueError):
                viewer.sky_intensity = -1.0
        finally:
            with self.assertRaises(ValueError):
                viewer.grayscale_sky = 1.1
            viewer.close()

    @requires("warp_optix")
    def test_headlight_and_bounce_options(self):
        """Keep the requested bounces and validate the opt-in camera headlight."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=api, max_bounces=5)
        try:
            self.assertEqual(api.max_bounces, 5)
            self.assertEqual(viewer.headlight_intensity, 0.0)
            self.assertIsNone(viewer._headlight_index)
            viewer.headlight_intensity = 2.0
            self.assertEqual(viewer.headlight_intensity, 2.0)
            _position, radius, _color, radiance = viewer._headlight_entry()
            # The light adds the requested irradiance 1 m away: L * pi * r^2 = intensity.
            self.assertAlmostEqual(radiance * np.pi * radius**2, 2.0, places=5)
            with self.assertRaises(ValueError):
                viewer.headlight_intensity = -1.0
        finally:
            viewer.close()
        with self.assertRaises(ValueError):
            ViewerOptix(device="cpu", headless=True, enable_imgui=False, api=_FakeOptixApi(), max_bounces=0)

    @unittest.skipIf(warp_optix is not None, "Exercise the missing-dependency path only without warp_optix")
    def test_missing_backend_error(self):
        """Report how to install the optional backend when it is unavailable."""
        with self.assertRaisesRegex(ImportError, "warp-optix"):
            ViewerOptix(headless=True)

    @requires("warp_optix")
    def test_pause_step_and_frame_extraction(self):
        """Match ViewerGL pause, single-step, and frame-extraction behavior."""
        api = _FakeOptixApi()
        viewer = ViewerOptix(
            width=api.width,
            height=api.height,
            device="cpu",
            headless=True,
            paused=True,
            enable_imgui=False,
            api=api,
        )
        try:
            self.assertFalse(viewer.should_step())
            viewer._step_requested = True
            self.assertTrue(viewer.should_step())
            self.assertFalse(viewer.should_step())

            reset_calls = []
            viewer.set_reset_callback(lambda: reset_calls.append(True))
            viewer._reset_callback()
            self.assertAlmostEqual(viewer.exposure, 0.68)
            self.assertEqual(viewer._ground_color, (0.7, 0.7, 0.7))
            self.assertAlmostEqual(viewer._ground_roughness, 0.8)
            self.assertAlmostEqual(viewer._ground_checker_size, 1.0)
            self.assertAlmostEqual(viewer._default_roughness, 0.42)
            self.assertAlmostEqual(viewer._default_ior, 1.46)
            self.assertAlmostEqual(viewer._default_specular, 0.75)
            self.assertAlmostEqual(viewer._default_clearcoat, 0.03)
            self.assertAlmostEqual(viewer._default_clearcoat_roughness, 0.4)
            self.assertAlmostEqual(viewer.tonemap_saturation, 1.1)
            self.assertAlmostEqual(viewer.tonemap_contrast, 1.08)
            self.assertEqual(reset_calls, [True])
            self.assertEqual(api.temporal_reset_count, 1)

            pixels = np.full((api.height, api.width, 4), 127, dtype=np.uint8)
            pixels[0, :, :3] = (255, 0, 0)
            pixels[-1, :, :3] = (0, 0, 255)
            api.get_frame_uint8 = lambda: pixels
            frame = viewer.get_frame()
            self.assertEqual(frame.shape, (api.height, api.width, 3))
            self.assertEqual(frame.dtype, wp.uint8)
            np.testing.assert_array_equal(frame.numpy(), pixels[::-1, :, :3])
        finally:
            viewer.close()

    @requires("warp_optix")
    def test_rendering_pause_skips_uploads_and_tracing(self):
        """A paused image neither uploads shape state nor traces; resuming traces again."""
        world = newton.ModelBuilder()
        body = world.add_body(mass=1.0)
        world.add_shape_sphere(body, radius=0.1)
        model = world.finalize(device="cpu")
        api = _FakeOptixApi()
        api.render_frame = mock.Mock()
        viewer = ViewerOptix(
            width=api.width, height=api.height, device="cpu", headless=True, enable_imgui=False, api=api
        )
        try:
            viewer.model = model
            with (
                mock.patch.object(viewer, "_log_shapes_packed", return_value=True) as log_shapes,
                mock.patch.object(viewer, "_log_gaussian_shapes"),
                mock.patch.object(viewer, "_log_non_shape_state"),
                mock.patch.object(viewer, "_flush_scene"),
            ):
                viewer.set_rendering_paused(True)
                self.assertTrue(viewer.is_rendering_paused())
                paused_state = model.state()
                viewer.begin_frame(0.0)
                viewer.log_state(paused_state)
                viewer.end_frame()
                log_shapes.assert_not_called()
                api.render_frame.assert_not_called()
                self.assertEqual(viewer.frame_index, 1)

                # Resuming uploads the state logged while paused.
                viewer.set_rendering_paused(False)
                log_shapes.assert_called_once_with(paused_state)
                viewer.begin_frame(0.0)
                viewer.log_state(model.state())
                viewer.end_frame()
                self.assertEqual(log_shapes.call_count, 2)
                api.render_frame.assert_called_once()
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
