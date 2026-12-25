# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.geometry.types import SH_C0
from newton.examples import _ExampleBrowser
from newton.examples.basic.example_basic_pendulum import Example as PendulumExample
from newton.tests.unittest_utils import requires
from newton.viewer import ViewerViser


@requires("viser")
class TestViewerViserInteraction(unittest.TestCase):
    def test_contact_disks_reuse_mesh_when_contact_count_changes(self) -> None:
        """Changing active contacts updates instances without replacing Viser geometry."""
        builder = newton.ModelBuilder()
        builder.add_shape_sphere(-1, radius=0.2)
        builder.add_shape_sphere(-1, radius=0.2)
        model = builder.finalize(device="cpu")
        contacts = newton.CollisionPipeline(model, rigid_contact_max=2, soft_contact_max=0).contacts()
        contacts.rigid_contact_shape0.assign([0, 0])
        contacts.rigid_contact_shape1.assign([1, 1])
        contacts.rigid_contact_normal.assign([(0.0, 0.0, 1.0)] * 2)
        self.viewer.set_model(model)
        self.viewer.show_contacts = True
        state = model.state()
        handles = None
        for count in (2, 1, 2):
            contacts.rigid_contact_count.assign([count])
            self.viewer.log_contacts(contacts, state)
            current = {name: self.viewer._scene_handles[name] for name in self.viewer._instances}
            self.assertTrue(current)
            if handles is not None:
                self.assertEqual(current.keys(), handles.keys())
                for name, handle in current.items():
                    self.assertTrue(handle is handles[name], f"Replaced mesh: {name}")
            handles = current

    def setUp(self):
        """Start a real Viser server and connect through its WebSocket protocol."""
        import msgspec  # noqa: PLC0415
        import viser
        import zstandard  # noqa: PLC0415
        from websockets.exceptions import ConnectionClosed  # noqa: PLC0415
        from websockets.sync.client import connect  # noqa: PLC0415

        self.viewer = ViewerViser(port=0, verbose=False)
        self.addCleanup(self.viewer.close)
        self.server = self.viewer._server
        self.socket = connect(
            f"ws://localhost:{self.server.get_port()}", max_size=None, subprotocols=[f"viser-v{viser.__version__}"]
        )
        self.addCleanup(self.socket.close)
        self.messages = []

        def receive():
            try:
                for payload in self.socket:
                    size = int.from_bytes(payload[8:16], "little")
                    metadata = zstandard.ZstdDecompressor().decompress(payload[16 : 16 + size])
                    self.messages.extend(msgspec.msgpack.decode(metadata)["messages"])
            except ConnectionClosed:
                # The connection is closed during test cleanup.
                return

        self.receiver = threading.Thread(target=receive, daemon=True)
        self.receiver.start()
        self.send(
            "ViewerCameraMessage",
            wxyz=(1.0, 0.0, 0.0, 0.0),
            position=(5.0, 0.0, 2.0),
            fov=0.8,
            near=0.01,
            far=1000.0,
            image_height=800,
            image_width=1000,
            look_at=(0.0, 0.0, 0.0),
            up_direction=(0.0, 0.0, 1.0),
        )
        self.wait_for(lambda: bool(self.server.get_clients()))

    def send(self, message_type, **fields):
        """Send a real browser protocol message to the server."""
        import msgspec  # noqa: PLC0415

        self.socket.send(msgspec.msgpack.encode({"type": message_type, **fields}))

    def wait_for(self, predicate):
        """Pump queued interactions until an observable condition is satisfied."""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self.viewer._process_interaction_events()
            if predicate():
                return
            time.sleep(0.01)
        self.fail("Timed out waiting for Viser state")

    def update_gui(self, handle, value):
        """Send a GUI update through the same path used by the browser."""
        self.send("GuiUpdateMessage", uuid=handle._impl.uuid, updates={"value": value})

    def make_model(self, device="cpu", *, static_box=False):
        """Create two colored bodies with different shapes and a ground plane."""
        builder = newton.ModelBuilder()
        if static_box:
            builder.add_shape_box(-1, hx=0.2, hy=0.2, hz=0.2)
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2)
        body = builder.add_body(xform=wp.transform((1.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.2)
        builder.add_ground_plane()
        model = builder.finalize(device=device)
        model.shape_color.assign(np.tile((0.8, 0.2, 0.1), (model.shape_count, 1)))
        self.viewer.set_model(model)
        return model

    def test_gaussian_colors_follow_sh_color_space(self):
        """Display linear Gaussian radiance sRGB-encoded and sRGB radiance as is, clamped to [0, 1], from the DC term."""
        # Radiance of (0.2, 10.0, -10.0) per channel: in range, above range and below range.
        dc = (np.array([[0.2, 10.0, -10.0]], dtype=np.float32) - 0.5) / SH_C0
        # Higher-order coefficients must not affect the displayed color.
        sh = np.concatenate([dc, np.full((1, 6), 5.0, dtype=np.float32)], axis=1)
        for color_space, expected in (
            (newton.utils.ColorSpace.SRGB, [0.2, 1.0, 0.0]),
            (newton.utils.ColorSpace.LINEAR, [newton.utils.color_linear_to_srgb([0.2] * 3)[0], 1.0, 0.0]),
        ):
            gaussian = newton.Gaussian(
                positions=np.zeros((1, 3), dtype=np.float32), sh_coeffs=sh, sh_color_space=color_space
            )
            with mock.patch.object(self.viewer._server.scene, "add_gaussian_splats") as add_splats:
                self.viewer.log_gaussian(f"/gaussian_{int(color_space)}", gaussian)
            np.testing.assert_allclose(add_splats.call_args.kwargs["rgbs"], [expected], atol=1e-5)

    def test_gaussian_world_visibility_preserves_handles(self):
        """Hide excluded Gaussian handles and reuse them when worlds become visible again."""
        builder = newton.ModelBuilder()
        gaussian = newton.Gaussian(positions=np.zeros((1, 3), dtype=np.float32))
        builder.add_shape_gaussian(-1, gaussian=gaussian)
        for world in range(2):
            builder.begin_world()
            body = builder.add_body(xform=wp.transform((float(world), 0.0, 1.0), wp.quat_identity()))
            builder.add_shape_gaussian(body, gaussian=gaussian)
            builder.end_world()
        model = builder.finalize(device="cpu")
        self.viewer.set_model(model)
        self.viewer.show_gaussians = True
        state = model.state()
        self.viewer.log_state(state)

        names = {world: name for name, _, _, _, world, _, _ in self.viewer._gaussian_instances}
        handles = {world: self.viewer._scene_handles[name] for world, name in names.items()}
        self.assertEqual(set(names), {-1, 0, 1})
        for worlds in ([1], [], [0], None, [1], None):
            with self.subTest(worlds=worlds):
                self.viewer.set_visible_worlds(worlds)
                self.viewer.log_state(state)
                visible_worlds = {-1, 0, 1} if worlds is None else {-1, *worlds}
                active_names = {world: name for name, _, _, _, world, _, _ in self.viewer._gaussian_instances}
                self.assertEqual(active_names, {world: names[world] for world in visible_worlds})
                self.assertEqual(set(self.viewer._gaussian_splats), set(names.values()))
                for world, handle in handles.items():
                    self.assertIs(self.viewer._scene_handles[names[world]], handle)
                    self.assertEqual(handle.visible, world in visible_worlds)

    def test_hidden_shapes_preserve_colors(self):
        """Restore colored rigid geometry after toggling visual and collision layers."""
        model = self.make_model(static_box=True)
        state = model.state()
        self.viewer.log_state(state)
        original = {
            name: h.batched_colors.copy()
            for name, h in self.viewer._scene_handles.items()
            if hasattr(h, "batched_colors")
        }
        handles = {name: self.viewer._scene_handles[name] for name in original}
        self.assertTrue(original)
        from newton._src.viewer.viewer_viser import to_numpy  # noqa: PLC0415

        positions = {name: handle.batched_positions.copy() for name, handle in handles.items()}
        static_names = {batch.name for batch in self.viewer._shape_instances.values() if batch.static}
        self.assertTrue(static_names.intersection(handles))
        body_q = state.body_q.numpy().copy()
        body_q[:, 0] += 1.0
        state.body_q.assign(body_q)
        with mock.patch("newton._src.viewer.viewer_viser.to_numpy", wraps=to_numpy) as transfer:
            self.viewer.log_state(state)
        transforms = [call.args[0] for call in transfer.call_args_list if call.args[0].dtype == wp.transform]
        self.assertEqual(sum(len(array) for array in transforms), model.body_count)
        for name, position in positions.items():
            offset = (0.0, 0.0, 0.0) if name in static_names else (1.0, 0.0, 0.0)
            np.testing.assert_allclose(handles[name].batched_positions, position + offset)
        positions = {name: handle.batched_positions.copy() for name, handle in handles.items()}
        self.viewer.set_layer_transform(self.viewer.layer.layer_id, (3.0, 0.0, 0.0))
        self.viewer.log_state(state)
        for name, position in positions.items():
            np.testing.assert_allclose(handles[name].batched_positions, np.add(position, (3.0, 0.0, 0.0)))
        self.viewer.show_visual = False
        self.viewer.show_collision = False
        self.viewer.log_state(state)
        self.viewer.show_visual = True
        self.viewer.log_state(state)
        for name, colors in original.items():
            self.assertIs(self.viewer._scene_handles[name], handles[name])
            np.testing.assert_array_equal(self.viewer._scene_handles[name].batched_colors, colors)

    def test_missing_shape_appearance_uses_fallbacks(self):
        """Preserve fallback appearance when either model appearance array is absent."""
        builder = newton.ModelBuilder()
        builder.add_shape_box(-1, hx=0.2, hy=0.2, hz=0.2)
        model = builder.finalize(device="cpu")
        colors, opacities = model.shape_color, model.shape_opacity
        colors.assign([(0.2, 0.4, 0.8)])
        opacities.assign([0.4])
        for missing_color, missing_opacity in ((True, False), (False, True), (True, True)):
            with self.subTest(missing_color=missing_color, missing_opacity=missing_opacity):
                model.shape_color = None if missing_color else colors
                model.shape_opacity = None if missing_opacity else opacities
                self.viewer.set_model(model)
                expected_colors = (self.viewer.model_shape_color.numpy() * 255).astype(np.uint8)
                expected_opacities = self.viewer.model_shape_opacity.numpy().copy()
                for _ in range(2):
                    self.viewer.log_state(model.state())
                    handle = next(h for h in self.viewer._scene_handles.values() if hasattr(h, "batched_colors"))
                    np.testing.assert_array_equal(handle.batched_colors, expected_colors)
                    np.testing.assert_allclose(handle.batched_opacities, expected_opacities)

    def test_revealed_collision_shapes_use_current_colors(self):
        """Keep model colors when collision batches first appear or change while hidden."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.2, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False))
        model = builder.finalize(device="cpu")
        self.viewer.activate("collision")
        self.viewer.set_model(model)
        state = model.state()
        for color in ((0.8, 0.2, 0.1), (0.1, 0.4, 0.9)):
            with self.subTest(color=color):
                self.viewer.show_collision = False
                self.viewer.log_state(state)
                model.shape_color.assign([color])
                self.viewer.log_state(state)
                self.viewer.log_state(state)
                self.viewer.show_collision = True
                self.viewer.log_state(state)
                handles = [h for h in self.viewer._scene_handles.values() if hasattr(h, "batched_colors")]
                self.assertEqual(len(handles), 1)
                self.assertTrue(handles[0].visible)
                expected = (model.shape_color.numpy() * 255).astype(np.uint8)
                np.testing.assert_array_equal(handles[0].batched_colors, expected)

    def test_visible_worlds_rebuild_instance_scales(self):
        """Resize real Viser batches when narrowing and restoring visible worlds."""
        world = newton.ModelBuilder()
        body = world.add_body()
        world.add_shape_box(body, hx=0.2, hy=0.3, hz=0.4)
        builder = newton.ModelBuilder()
        builder.replicate(world, 3)
        model = builder.finalize(device="cpu")
        self.viewer.set_model(model)
        state = model.state()
        self.viewer.log_state(state)
        for worlds, count in (([0], 1), (None, 3), ([1, 2], 2), ([0, 2], 2), ([], 0), (None, 3)):
            with self.subTest(worlds=worlds):
                self.viewer.set_visible_worlds(worlds)
                self.viewer.log_state(state)
                handles = [h for h in self.viewer._scene_handles.values() if hasattr(h, "batched_scales") and h.visible]
                if count == 0:
                    self.assertEqual(handles, [])
                    continue
                self.assertEqual(len(handles), 1)
                self.assertEqual(handles[0].batched_positions.shape, (count, 3))
                np.testing.assert_allclose(handles[0].batched_scales, np.ones((count, 3)))

    def test_clear_releases_hidden_mesh_assets(self):
        """Release cached model geometry after clearing the scene for an example switch."""
        model = self.make_model()
        self.viewer.log_state(model.state())
        self.assertTrue(self.viewer._meshes)
        self.viewer.clear_model()
        self.assertFalse(self.viewer._meshes)
        self.assertFalse(self.viewer._instances)

    def test_scene_switch_resets_camera_but_layer_clear_preserves_it(self):
        """Reset a whole-scene camera while preserving it for individual layer clears."""
        default = tuple(value.copy() for value in self.viewer._camera_request)
        self.viewer.set_camera(wp.vec3(1.0, 2.0, 3.0), pitch=-30.0, yaw=45.0)
        self.viewer.clear_model()
        np.testing.assert_allclose(self.viewer._camera_request[0], (1.0, 2.0, 3.0))
        self.viewer.clear_all_layers()
        for actual, expected in zip(self.viewer._camera_request, default, strict=True):
            np.testing.assert_allclose(actual, expected)
        self.assertAlmostEqual(self.viewer._camera_fov_radians, np.deg2rad(45.0))

    def test_pause_step_and_example_selection(self):
        """Apply browser pause, single-step, reset and example-selection commands."""
        selected = []
        resets = []
        self.viewer._configure_example_browser({"basic": [("A", "module.a"), ("B", "module.b")]}, selected.append)
        self.viewer.set_reset_callback(lambda: resets.append(True))
        self.update_gui(self.viewer._simulation_gui_handles["pause"], True)
        self.wait_for(self.viewer.is_paused)
        self.assertFalse(self.viewer.should_step())
        self.update_gui(self.viewer._simulation_gui_handles["step"], True)
        self.wait_for(lambda: self.viewer._step_requested)
        self.assertTrue(self.viewer.should_step())
        self.assertFalse(self.viewer.should_step())
        self.update_gui(self.viewer._simulation_gui_handles["reset"], True)
        self.wait_for(lambda: bool(resets))
        self.update_gui(self.viewer._example_browser_handles["dropdown"], "basic / B")
        self.wait_for(lambda: self.viewer._example_browser_handles["dropdown"].value == "basic / B")
        self.update_gui(self.viewer._example_browser_handles["load"], True)
        self.wait_for(lambda: bool(selected))
        self.assertEqual(selected, ["module.b"])

    def test_pause_update_survives_busy_callback_workers(self):
        """Preserve a real browser pause update while Viser's callback workers are busy."""
        executor = self.server._thread_executor
        started = threading.Barrier(executor._max_workers + 1)
        release = threading.Event()

        def occupy_worker():
            started.wait(timeout=5.0)
            release.wait(timeout=10.0)

        jobs = [executor.submit(occupy_worker) for _ in range(executor._max_workers)]
        try:
            started.wait(timeout=5.0)
            pause = self.viewer._simulation_gui_handles["pause"]
            self.update_gui(pause, True)
            deadline = time.monotonic() + 5.0
            while not pause.value and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertTrue(pause.value)
            # Run a frame before a deferred worker callback could capture the value.
            self.viewer.should_step()
        finally:
            release.set()
            for job in jobs:
                job.result(timeout=5.0)
        self.wait_for(self.viewer.is_paused)
        self.assertFalse(self.viewer.should_step())

    def test_example_switch_and_reset_restore_picking(self):
        """Restore picking and real mesh click handlers when entering a new example."""
        browser = _ExampleBrowser(self.viewer)
        with wp.ScopedDevice("cpu"):
            self.viewer.picking_enabled = False
            browser.switch_target = "newton.examples.basic.example_basic_pendulum"
            example, example_class = browser.switch(PendulumExample)
            self.assertIsNotNone(example)
            self.assertTrue(self.viewer.picking_enabled)
            example.render()
            self.assertTrue(self.viewer._picking_click_callbacks)
            self.update_gui(self.viewer._viewer_option_handles["show_particles"], True)
            self.wait_for(lambda: self.viewer.show_particles)
            self.update_gui(self.viewer._viewer_option_handles["show_contacts"], True)
            self.wait_for(lambda: self.viewer.show_contacts)
            self.update_gui(self.viewer._viewer_option_handles["wireframe"], True)
            self.wait_for(lambda: self.viewer._wireframe)
            self.viewer.picking_enabled = False
            self.assertFalse(self.viewer._picking_click_callbacks)
            self.viewer.set_camera(wp.vec3(8.0, 9.0, 4.0), pitch=-10.0, yaw=30.0)
            camera_request = tuple(value.copy() for value in self.viewer._camera_request)
            self.viewer._set_camera_request(*camera_request, fov=65.0)
            # Browser navigation is client-local and does not update the cached
            # programmatic request. Preserve both across reset.
            client = next(iter(self.server.get_clients().values()))
            self.send(
                "ViewerCameraMessage",
                wxyz=(1.0, 0.0, 0.0, 0.0),
                position=(2.0, 3.0, 8.0),
                look_at=(2.0, 3.0, 0.0),
                up_direction=(0.0, 1.0, 0.0),
                fov=1.1,
                near=0.12,
                far=77.0,
                image_height=800,
                image_width=1000,
            )
            self.wait_for(lambda: np.allclose(client.camera.position, (2.0, 3.0, 8.0)))
            del example
            example = browser.reset(example_class)
            self.assertIsNotNone(example)
            self.assertTrue(self.viewer.picking_enabled)
            example.render()
            self.assertTrue(self.viewer._picking_click_callbacks)
            self.assertTrue(self.viewer.show_contacts)
            self.assertTrue(self.viewer.show_particles)
            self.assertIn("show_particles", self.viewer._display_options_user)
            with self.subTest(camera="programmatic"):
                for actual, expected in zip(self.viewer._camera_request, camera_request, strict=True):
                    np.testing.assert_allclose(actual, expected)
                self.assertAlmostEqual(self.viewer._camera_fov_radians, np.deg2rad(65.0))
                self.assertEqual((self.viewer._camera_pitch, self.viewer._camera_yaw), (-10.0, 30.0))
            with self.subTest(camera="client"):
                np.testing.assert_allclose(client.camera.position, (2.0, 3.0, 8.0))
                np.testing.assert_allclose(client.camera.look_at, (2.0, 3.0, 0.0))
                np.testing.assert_allclose(client.camera.up_direction, (0.0, 1.0, 0.0))
                self.assertAlmostEqual(client.camera.fov, 1.1)
                self.assertAlmostEqual(client.camera.near, 0.12)
                self.assertAlmostEqual(client.camera.far, 77.0)

            # A failed native browser selection must show the error and retry
            # that selection, rather than resetting the previously loaded class.
            model = example.model
            del example

            class SelectedExample:
                fail = True

                def __init__(self, viewer: ViewerViser, args: object) -> None:
                    viewer.set_model(model)
                    viewer.show_contacts = False
                    viewer._set_wireframe(False)
                    viewer.set_camera(wp.vec3(-2.0, 1.0, 3.0), pitch=-20.0, yaw=-60.0)
                    if self.fail:
                        raise SystemExit("bad *setting*\n[details]")

            browser.switch_target = "test.selected"
            with mock.patch(
                "newton.examples.importlib.import_module", return_value=SimpleNamespace(Example=SelectedExample)
            ):
                with self.assertLogs("newton", level="ERROR"):
                    example, _ = browser.switch(example_class)
                self.assertIsNone(example)
                self.viewer.begin_frame(0.0)
                self.viewer.end_frame()
                error_widgets = list(self.viewer._example_gui_handles.values())
                error_text = next(handle.content for _, handle in error_widgets if hasattr(handle, "content"))
                self.assertIn("SystemExit: bad \\*setting\\*  \n\\[details\\]", error_text)
                retry = next(handle for _, handle in error_widgets if getattr(handle, "label", "").startswith("Retry"))
                self.update_gui(retry, True)
                self.wait_for(lambda: bool(self.viewer._example_gui_pending))
                self.viewer.begin_frame(0.0)
                self.viewer.end_frame()
                self.assertEqual(browser.switch_target, "test.selected")
                SelectedExample.fail = False
                example, _ = browser.switch(example_class)
                self.assertIsInstance(example, SelectedExample)
                self.assertIsNone(browser.load_error)
                self.assertTrue(self.viewer.show_contacts)
                self.assertTrue(self.viewer._wireframe)
                np.testing.assert_allclose(client.camera.position, (-2.0, 1.0, 3.0))
                self.assertAlmostEqual(client.camera.fov, np.deg2rad(45.0))
                example = None
                self.assertIsNotNone(browser.reset(SelectedExample))
                self.assertTrue(self.viewer._wireframe)
                self.viewer.begin_frame(0.0)
                self.viewer.end_frame()
                self.assertFalse(self.viewer._example_gui_handles)

    def test_gizmo_roundtrip_and_disconnect(self):
        """Mutate a caller-owned transform through real drag messages and release on disconnect."""
        transform = wp.transform_identity()
        snap = wp.transform((1.0, 2.0, 3.0), wp.quat_identity())
        self.viewer.log_gizmo("target", transform, snap_to=snap)
        handle = self.viewer._gizmo_handles["target"]["handles"]["translate"]
        self.send("TransformControlsDragStartMessage", name=handle.name)
        self.wait_for(lambda: self.viewer.gizmo_is_using)
        self.send(
            "TransformControlsUpdateMessage", name=handle.name, position=(4.0, 5.0, 6.0), wxyz=(1.0, 0.0, 0.0, 0.0)
        )
        self.wait_for(lambda: np.allclose(np.asarray(transform)[:3], (4.0, 5.0, 6.0)))
        self.socket.close()
        self.wait_for(lambda: not self.viewer.gizmo_is_using)
        np.testing.assert_allclose(np.asarray(transform), np.asarray(snap))

    def test_image_atlas_and_transport(self):
        """Encode real image atlases and preserve transparency when switching streams."""
        from PIL import Image

        image = np.zeros((2, 8, 8, 4), dtype=np.uint8)
        image[0, ..., 0] = 255
        image[1, ..., 1] = 255
        image[..., 3] = 255
        self.viewer.log_image("color", image)
        self.viewer.log_image("alpha", image)
        self.update_gui(self.viewer._image_selector, "alpha")
        self.wait_for(lambda: self.viewer._selected_image_name == "alpha")
        image[..., 3] = 64
        self.viewer.log_image("alpha", image)
        self.server.flush()
        image_uuid = self.viewer._image_handle._impl.uuid

        def received_image():
            # Viser may send the widget before the encoded image prop update.
            props = {}
            for message in tuple(self.messages):
                if message.get("uuid") != image_uuid:
                    continue
                if message["type"] == "GuiImageMessage":
                    props.update(message["props"])
                elif message["type"] == "GuiUpdateMessage":
                    props.update(message["updates"])
            return props

        self.wait_for(lambda: received_image().get("_data") is not None)
        props = received_image()
        self.assertEqual(props["_format"], "png")
        decoded = np.asarray(Image.open(io.BytesIO(props["_data"])))
        self.assertEqual(decoded.shape, (8, 16, 4))
        np.testing.assert_array_equal(decoded[:, :8], image[0])
        np.testing.assert_array_equal(decoded[:, 8:], image[1])

    def test_geometry_updates_and_clear(self):
        """Update real mesh and particle handles then remove model-owned scene nodes."""
        points = wp.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=wp.vec3, device="cpu")
        indices = wp.array((0, 1, 2), dtype=wp.int32, device="cpu")
        self.viewer.log_mesh("cloth", points, indices, backface_culling=False)
        mesh = self.viewer._scene_handles["cloth"]
        points.assign(((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)))
        self.viewer.log_mesh("cloth", points, indices, backface_culling=False)
        self.assertIs(mesh, self.viewer._scene_handles["cloth"])
        np.testing.assert_allclose(mesh.vertices, points.numpy())
        self.viewer._set_wireframe(True)
        self.assertTrue(mesh.wireframe)
        self.viewer.log_points("particles", points, radii=0.1, colors=(0.8, 0.2, 0.1))
        cloud = self.viewer._scene_handles["particles"]
        self.viewer.log_points("particles", points, hidden=True)
        self.assertFalse(cloud.visible)
        self.viewer.log_points("particles", points, radii=0.1)
        self.assertTrue(cloud.visible)
        np.testing.assert_array_equal(cloud.colors, (204, 51, 26))
        self.viewer.clear_model()
        self.assertFalse(self.viewer._scene_handles)

    def test_line_width_updates_without_deprecated_api(self):
        """Update real line geometry and screen thickness without deprecation warnings."""
        starts = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        ends = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            self.viewer.log_lines("line", starts, ends, (1.0, 0.0, 0.0), width=0.01)
            handle = self.viewer._scene_handles["line"]
            self.viewer.log_lines("line", starts, ends * 2.0, (0.0, 1.0, 0.0), width=0.02)
            self.assertIs(self.viewer._scene_handles["line"], handle)
            self.assertEqual(handle.thickness, 2.0)
            self.assertEqual(handle.thickness_units, "screen")
            np.testing.assert_array_equal(handle.points, np.stack((starts, ends * 2.0), axis=1))

    @staticmethod
    def read_glb_material(handle):
        """Read the material actually serialized into Viser's GLB payload."""
        data = handle.glb_data
        size = int.from_bytes(data[12:16], "little")
        return json.loads(data[20 : 20 + size])["materials"][0]

    def test_textured_mesh_alpha_and_opacity(self):
        """Serialize texture alpha and display opacity into a real glTF blend material."""
        points = wp.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=wp.vec3, device="cpu")
        indices = wp.array((0, 1, 2), dtype=wp.int32, device="cpu")
        uvs = wp.array(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=wp.vec2, device="cpu")
        texture = np.full((2, 2, 4), 255, dtype=np.uint8)
        texture[..., 3] = 128
        for opacity in (1.0, 0.4):
            with self.subTest(opacity=opacity), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.viewer.log_mesh("textured", points, indices, uvs=uvs, texture=texture, opacity=opacity)
                material = self.read_glb_material(self.viewer._scene_handles["textured"])
                self.assertEqual(material["alphaMode"], "BLEND")
                self.assertAlmostEqual(material["pbrMetallicRoughness"]["baseColorFactor"][3], opacity)

    def test_deformable_visual_meshes_are_unsupported(self):
        """Reject visible skins, but let Viser display their simulation geometry."""
        for texture in (None, np.full((2, 2, 3), 255, dtype=np.uint8)):
            builder = newton.ModelBuilder()
            builder.begin_world()
            vertices = ((0, 0, 0), (1, 0, 0), (0, 1, 0))
            for point in vertices:
                builder.add_particle(point, (0, 0, 0), mass=1.0)
            builder.add_deformable_visual_mesh(
                vertices,
                (0, 1, 2),
                kind="particle",
                parent=(0, 1, 2),
                uvs=((0, 0), (1, 0), (0, 1)),
                texture=texture,
            )
            builder.end_world()
            model = builder.finalize(device="cpu")
            state = model.state()
            self.viewer.activate("skin")
            self.viewer.set_model(model)
            name = "/layers/skin/model/deformable_visual_meshes/mesh_0"
            self.viewer.show_deformable_visual_meshes = True
            with self.assertRaisesRegex(NotImplementedError, "ViewerViser does not draw"):
                self.viewer.log_state(state)
            self.assertIsNone(self.viewer._deformable_visuals)

            # Supplying evaluated output must not bypass the backend limitation.
            self.viewer.set_deformable_visuals(newton.geometry.DeformableVisuals(model))
            with self.assertRaisesRegex(NotImplementedError, "ViewerViser does not draw"):
                self.viewer.log_state(state)
            self.viewer.set_deformable_visuals(None)

            self.viewer.show_deformable_visual_meshes = False
            self.viewer.log_state(state)
            self.viewer.show_deformable_visual_meshes = True
            self.viewer.set_visible_worlds([])
            self.viewer.log_state(state)
            self.viewer.set_visible_worlds(None)
            self.viewer.set_layer_visible("skin", False)
            self.viewer.log_state(state)
            self.viewer.set_layer_visible("skin", True)
            self.assertIsNone(self.server.scene.get_handle_by_name(name))
            self.assertIsNone(self.viewer._deformable_visuals)
        self.assertNotIn("show_deformable_visual_meshes", self.viewer._viewer_option_handles)

    def test_textured_batches_update_uniform_opacity(self):
        """Keep opaque textured models quiet and update their real GLB material on opacity changes."""
        builder = newton.ModelBuilder()
        mesh = newton.Mesh(
            vertices=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            indices=(0, 1, 2),
            uvs=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
            texture=np.full((2, 2, 3), 255, dtype=np.uint8),
        )
        for x in (0.0, 2.0):
            body = builder.add_body(xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
            builder.add_shape_mesh(body, mesh=mesh)
        builder.add_shape_box(-1, hx=0.2, hy=0.2, hz=0.2)
        model = builder.finalize(device="cpu")
        self.viewer.set_model(model)
        state = model.state()
        handle = None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for opacity in (1.0, 0.4, 0.8, 1.0):
                model.shape_opacity.fill_(opacity)
                self.viewer.log_state(state)
                handles = [h for h in self.viewer._scene_handles.values() if hasattr(h, "glb_data")]
                self.assertEqual(len(handles), 1)
                if handle is not None:
                    self.assertIs(handles[0], handle)
                handle = handles[0]
                material = self.read_glb_material(handle)
                self.assertAlmostEqual(material["pbrMetallicRoughness"]["baseColorFactor"][3], opacity, places=6)
                self.assertEqual(material["alphaMode"], "OPAQUE" if opacity == 1.0 else "BLEND")
                payload = handle.glb_data
                self.viewer.log_state(state)
                self.assertIs(handle.glb_data, payload)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.shape_opacity.assign((0.4, 0.8, 0.3))
            model.shape_color.fill_(wp.vec3(0.2, 0.4, 0.8))
            with warnings.catch_warnings():
                warnings.simplefilter("error", newton.NewtonWarning)
                with self.assertRaisesRegex(newton.NewtonWarning, "varying per-instance opacity"):
                    self.viewer.log_state(state)
            for _ in range(3):
                self.viewer.log_state(state)
            self.assertEqual(len(caught), 1)
            self.assertIn("varying per-instance opacity", str(caught[0].message))
        box = next(h for h in self.viewer._scene_handles.values() if hasattr(h, "batched_colors"))
        np.testing.assert_array_equal(box.batched_colors, [[51, 102, 204]])
        np.testing.assert_allclose(box.batched_opacities, [0.3])

    def test_scalar_plot_real_protocol(self):
        """Send only committed finite samples to Viser's real plot serializer."""
        for value in (2.0, 4.0, 6.0, 8.0):
            self.viewer.log_scalar("force", value, smoothing=2)
        self.viewer.begin_frame(0.1)
        self.viewer.end_frame()
        self.assertIn("force", self.viewer._plot_handles)
        x, y = self.viewer._plot_handles["force"].data
        np.testing.assert_allclose(y, (3.0, 7.0))
        self.assertTrue(np.isfinite(x).all())

    def test_url_uses_bound_port(self):
        """Report the actual listening port when Viser selects an available port."""
        self.assertEqual(self.viewer.url, f"http://localhost:{self.server.get_port()}")

    def test_picking_applies_force_to_hit_body(self):
        """Raycast browser clicks and apply a real spring force only to the hit body."""
        for device in ("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",):
            with self.subTest(device=device):
                self.viewer.clear_model()
                model = self.make_model(device)
                state = model.state()
                self.viewer.log_state(state)
                graph = None
                if model.device.is_cuda:
                    # Examples capture before the first browser pick. The
                    # captured kernel must observe later pick-state changes.
                    with wp.ScopedCapture(device=model.device) as capture:
                        state.clear_forces()
                        self.viewer.apply_forces(state)
                    graph = capture.graph
                batch = next(b for b in self.viewer._shape_instances.values() if b.geo_type == newton.GeoType.BOX)
                self.send(
                    "SceneNodeClickMessage",
                    name=batch.name,
                    instance_index=0,
                    ray_origin=(0.0, -3.0, 1.0),
                    ray_direction=(0.0, 1.0, 0.0),
                    screen_pos=(0.5, 0.5),
                    modifier=None,
                )
                self.wait_for(self.viewer.picking.is_picking)
                self.assertEqual(self.viewer.picking.pick_body, 0)
                handle = self.viewer._picking_controls[self.viewer.layer.layer_id]
                self.send(
                    "TransformControlsUpdateMessage",
                    name=handle.name,
                    position=(0.0, -1.0, 1.0),
                    wxyz=(1.0, 0.0, 0.0, 0.0),
                )
                self.wait_for(lambda: np.isclose(self.viewer.picking.pick_target[1], -1.0))
                state.clear_forces()
                if graph is None:
                    self.viewer.apply_forces(state)
                else:
                    wp.capture_launch(graph)
                force = state.body_f.numpy()
                self.assertGreater(np.linalg.norm(force[0]), 0.0)
                np.testing.assert_array_equal(force[1], 0.0)
                self.send("TransformControlsDragEndMessage", name=handle.name)
                self.wait_for(lambda: not self.viewer.picking.is_picking())
                state.clear_forces()
                self.viewer.apply_forces(state)
                np.testing.assert_array_equal(state.body_f.numpy(), 0.0)

    def test_example_callbacks_run_once_per_frame(self):
        """Run example callbacks once per rendered frame, including paused frames."""
        calls = []
        self.viewer.register_ui_callback(lambda ui: calls.append(self.viewer.time))
        for paused in (False, True):
            with self.subTest(paused=paused):
                self.update_gui(self.viewer._simulation_gui_handles["pause"], paused)
                self.wait_for(lambda expected=paused: self.viewer.is_paused() == expected)
                calls.clear()
                for frame in range(3):
                    self.viewer.should_step()
                    self.viewer.begin_frame(frame / 60.0)
                    self.viewer.end_frame()
                self.assertEqual(len(calls), 3)

    def test_example_hold_and_replacement(self):
        """Drive press-and-hold controls and discard events for replaced widgets."""
        state = {"label": "Forward", "active": False, "disabled": False}

        def gui(ui):
            ui.begin_disabled(state["disabled"])
            ui.button(state["label"])
            state["active"] = ui.is_item_active()
            ui.end_disabled()

        def render_gui():
            self.viewer.should_step()
            self.viewer.begin_frame(0.0)
            self.viewer.end_frame()

        self.viewer.register_ui_callback(gui)
        render_gui()
        handle = self.viewer._example_gui_handles[(0, 0)][1]
        self.send("GuiButtonHoldMessage", uuid=handle._impl.uuid, frequency=30.0)
        self.wait_for(lambda: bool(self.viewer._example_gui_held))
        render_gui()
        self.assertTrue(state["active"])
        state["label"] = "Backward"
        render_gui()
        self.assertFalse(state["active"])
        self.viewer._interaction_events.put(("example_gui", (0, 0), handle, True))
        self.viewer._interaction_events.put(("example_hold", (0, 0), handle, 0, time.monotonic()))
        render_gui()
        self.assertFalse(state["active"])
        self.assertFalse(self.viewer._example_gui_pending)
        replacement = self.viewer._example_gui_handles[(0, 0)][1]
        self.send("GuiButtonHoldMessage", uuid=replacement._impl.uuid, frequency=30.0)
        self.wait_for(lambda: bool(self.viewer._example_gui_held))
        self.socket.close()
        self.wait_for(lambda: not self.viewer._example_gui_held)
        render_gui()
        self.assertFalse(state["active"])

    def test_picking_does_not_cross_simulation_layers(self):
        """Keep picking forces in their owning model across layer activation and graph replay."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        layers = []
        for name in ("first", "second"):
            self.viewer.activate(name)
            model = self.make_model(device)
            state = model.state()
            self.viewer.log_state(state)
            graph = None
            if model.device.is_cuda:
                with wp.ScopedCapture(device=model.device) as capture:
                    state.clear_forces()
                    self.viewer.apply_forces(state)
                graph = capture.graph
            layers.append((name, state, graph))

        self.viewer._start_picking("first", (0.0, -3.0, 1.0), (0.0, 1.0, 0.0))
        self.assertTrue(self.viewer._layers["first"].picking.is_picking())
        self.viewer._set_picking_target("first", (0.0, -1.0, 1.0))
        for name, state, graph in layers:
            self.viewer.activate(name)
            if graph is None:
                state.clear_forces()
                self.viewer.apply_forces(state)
            else:
                wp.capture_launch(graph)
        self.assertGreater(np.linalg.norm(layers[0][1].body_f.numpy()), 0.0)
        np.testing.assert_array_equal(layers[1][1].body_f.numpy(), 0.0)
        self.viewer.picking_enabled = False
        name, state, graph = layers[0]
        self.viewer.activate(name)
        if graph is None:
            state.clear_forces()
            self.viewer.apply_forces(state)
        else:
            wp.capture_launch(graph)
        np.testing.assert_array_equal(state.body_f.numpy(), 0.0)

    def test_stale_gizmo_does_not_mutate_replacement(self):
        """Discard queued drag events after replacing a same-named gizmo."""
        original = wp.transform_identity()
        self.viewer.log_gizmo("target", original)
        handles = self.viewer._gizmo_handles["target"]["handles"]
        self.viewer.clear_model()
        replacement = wp.transform_identity()
        self.viewer.log_gizmo("target", replacement)
        self.viewer._interaction_events.put(("gizmo_update", "target", handles, (4.0, 5.0, 6.0), (1.0, 0.0, 0.0, 0.0)))
        self.viewer._interaction_events.put(("gizmo_drag_start", "target", handles, 0))
        self.viewer.should_step()
        np.testing.assert_array_equal(np.asarray(replacement), np.asarray(wp.transform_identity()))
        self.assertFalse(self.viewer.gizmo_is_using)

    def test_layer_controls_hide_and_restore_real_geometry(self):
        """Toggle a model layer through the browser and discard controls on scene clear."""
        self.viewer.activate("XPBD")
        model = self.make_model()
        state = model.state()
        self.viewer.log_state(state)
        self.viewer.should_step()
        control = self.viewer._layer_gui_handles["XPBD"][1]
        handles = dict(self.viewer._scene_handles)
        self.update_gui(control, False)
        self.wait_for(lambda: not self.viewer.layer.visible)
        self.viewer.log_state(state)
        self.assertTrue(handles)
        self.assertFalse(any(handle.visible for handle in handles.values()))
        self.update_gui(control, True)
        self.wait_for(lambda: self.viewer.layer.visible)
        self.viewer.log_state(state)
        self.assertTrue(any(handle.visible for handle in handles.values()))
        self.viewer.clear_all_layers()
        self.viewer.should_step()
        self.assertFalse(self.viewer._layer_gui_handles)
        self.assertFalse(self.viewer._layer_gui_folder.visible)

    def test_recording_survives_time_reset(self):
        """Keep recording timestamps monotonic when an example resets its simulation clock."""
        import msgspec  # noqa: PLC0415
        import zstandard  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reset.viser"
            viewer = ViewerViser(port=0, verbose=False, record_to_viser=str(path))
            try:
                for t in (0.0, 0.1, 0.2, 0.0, 0.1):
                    viewer.begin_frame(t)
                    viewer.log_gizmo("target", wp.transform((t, 0.0, 0.0), wp.quat_identity()))
                    viewer.end_frame()
                viewer.save_recording()
                data = zstandard.ZstdDecompressor().decompress(path.read_bytes()[8:])
                size = int.from_bytes(data[:8], "little")
                recording = msgspec.msgpack.decode(data[8 : 8 + size])
                timestamps = [t for t, _message in recording["messages"]]
                self.assertEqual(timestamps, sorted(timestamps))
                self.assertAlmostEqual(recording["durationSeconds"], 0.3)
            finally:
                viewer.close()


@requires("trimesh", "PIL")
class TestViewerViserTextures(unittest.TestCase):
    def _roundtrip_textured_mesh(self, channels):
        import trimesh

        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        indices = np.array([[0, 1, 2]], dtype=np.uint32)
        uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        texture = np.arange(2 * 2 * channels, dtype=np.uint8).reshape(2, 2, channels) * 16
        mesh = ViewerViser._build_trimesh_mesh(points, indices, uvs, texture)
        self.assertIsNotNone(mesh)

        # Exercise the actual glTF export/import used by Viser, including glTF defaults.
        scene = trimesh.load_scene(io.BytesIO(mesh.export(file_type="glb")), file_type="glb", process=False)
        loaded = next(iter(scene.geometry.values()))
        np.testing.assert_array_equal(loaded.visual.material.baseColorTexture, texture)
        np.testing.assert_allclose(loaded.visual.uv, uvs)
        return loaded.visual.material

    def test_textured_mesh_preserves_texture_brightness(self):
        """Export RGB and RGBA textures without an unintended gray multiplier."""
        for channels in (3, 4):
            with self.subTest(channels=channels):
                material = self._roundtrip_textured_mesh(channels)
                np.testing.assert_array_equal(material.baseColorFactor, [255, 255, 255, 255])

    def test_textured_mesh_is_nonmetallic(self):
        """Keep textured meshes nonmetallic after glTF applies material defaults."""
        material = self._roundtrip_textured_mesh(3)
        self.assertEqual(material.metallicFactor, 0.0)


@requires("viser")
class TestViewerViserBindHost(unittest.TestCase):
    """``host`` controls the bind address and has to be reflected in the browser URL."""

    # Newton prints its own URL after viser has spoken, so anything asserted
    # against the whole buffer can match Newton's line instead of viser's.
    _NEWTON_URL_LINE = re.compile(r"^.*Viser server running at:.*$", re.MULTILINE)

    def _viewer(self, **kwargs):
        kwargs.setdefault("verbose", False)
        viewer = ViewerViser(port=0, **kwargs)
        self.addCleanup(viewer.close)
        return viewer

    def _viser_startup_output(self, host):
        """Return the viewer and the startup output viser itself produced."""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            viewer = self._viewer(host=host, verbose=True)
        return viewer, self._NEWTON_URL_LINE.split(buffer.getvalue(), maxsplit=1)[0]

    def test_default_host_url_uses_localhost(self):
        """Report localhost for the default wildcard bind."""
        viewer = self._viewer()
        self.assertEqual(viewer.url, f"http://localhost:{viewer._server.get_port()}")

    def test_loopback_host_url_uses_loopback(self):
        """Report a specific bind address verbatim in the URL."""
        viewer = self._viewer(host="127.0.0.1")
        self.assertEqual(viewer.url, f"http://127.0.0.1:{viewer._server.get_port()}")

    def test_loopback_host_is_reachable_at_the_reported_url(self):
        """Accept connections at the URL reported for a loopback bind."""
        from urllib.parse import urlparse  # noqa: PLC0415
        from urllib.request import urlopen  # noqa: PLC0415

        viewer = self._viewer(host="127.0.0.1")
        parsed = urlparse(viewer.url)
        with urlopen(f"http://{parsed.hostname}:{parsed.port}/", timeout=10) as response:
            self.assertLess(response.status, 400)

    def test_verbose_line_uses_the_bound_host(self):
        """Print the bound host in the verbose startup line."""
        viewer, viser_output = self._viser_startup_output("127.0.0.1")
        self.assertIn(f"http://127.0.0.1:{viewer._server.get_port()}", viser_output)

    def test_url_matches_the_url_viser_prints(self):
        """Report the same host viser's own startup message does, for both bind styles."""
        for host, expected_host in (("0.0.0.0", "localhost"), ("127.0.0.1", "127.0.0.1")):
            with self.subTest(host=host):
                viewer, viser_output = self._viser_startup_output(host)
                url = f"http://{expected_host}:{viewer._server.get_port()}"
                self.assertEqual(viewer.url, url)
                self.assertIn(url, viser_output)

    def test_notebook_fallback_uses_the_bound_host(self):
        """Use the bound host when a notebook has no Jupyter proxy route to offer."""
        viewer = self._viewer(host="127.0.0.1")
        viewer.is_jupyter_notebook = True
        with mock.patch.object(ViewerViser, "_get_jupyter_proxy_base_url", return_value=None):
            url = viewer.url
        self.assertTrue(url.startswith(f"http://127.0.0.1:{viewer._server.get_port()}"), url)

    def test_ipv6_host_url_is_bracketed(self):
        """Bracket IPv6 bind addresses and report the loopback for the IPv6 wildcard."""
        from urllib.parse import urlsplit  # noqa: PLC0415

        viewer = self._viewer(host="127.0.0.1")
        port = viewer._server.get_port()
        for host, expected_host in (("::1", "[::1]"), ("::", "[::1]")):
            with self.subTest(host=host), mock.patch.object(viewer._server, "get_host", return_value=host):
                url = viewer.url
                self.assertEqual(url, f"http://{expected_host}:{port}")
                self.assertEqual(urlsplit(url).port, port)


if __name__ == "__main__":
    unittest.main()
