# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import contextlib
import inspect
import os
import tempfile
import unittest
import warnings
from unittest.mock import Mock, call, patch

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import requires

# ruff: noqa: PLC0415


class TestViewerRerunHidden(unittest.TestCase):
    """Regression tests for the hidden parameter in ViewerRerun log_mesh/log_instances."""

    def _create_viewer(self):
        """Create a ViewerRerun with mocked rerun backend."""
        self.mock_rr = Mock()
        self.mock_rr.init = Mock()
        self.mock_rr.spawn = Mock()
        self.mock_rr.connect_grpc = Mock()
        self.mock_rr.set_time = Mock()
        self.mock_rr.save = Mock()
        self.mock_rr.log = Mock()
        self.mock_rr.Clear = Mock(return_value=Mock())
        mesh3d_params = [
            "vertex_positions",
            "triangle_indices",
            "vertex_normals",
            "vertex_colors",
            "vertex_texcoords",
            "albedo_texture",
            "albedo_texture_buffer",
            "albedo_texture_format",
            "albedo_factor",
            "class_ids",
        ]
        mesh3d_signature = inspect.Signature(
            [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None) for name in mesh3d_params]
        )
        self.mock_rr.Mesh3D = Mock(return_value=Mock())
        self.mock_rr.Mesh3D.__signature__ = mesh3d_signature
        self.mock_rr.InstancePoses3D = Mock(return_value=Mock())

        self.mock_rrb = Mock()
        self.mock_rrb.Blueprint = Mock(return_value=Mock())
        self.mock_rrb.Horizontal = Mock(return_value=Mock())
        self.mock_rrb.Spatial3DView = Mock(return_value=Mock())
        self.mock_rrb.TimePanel = Mock(return_value=Mock())
        self.mock_rrb.TimeSeriesView = Mock(return_value=Mock())

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            with patch("newton._src.viewer.viewer_rerun.rrb", self.mock_rrb):
                with patch("newton._src.viewer.viewer_rerun.is_jupyter_notebook", return_value=False):
                    from newton._src.viewer.viewer_rerun import ViewerRerun

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        viewer = ViewerRerun(serve_web_viewer=False)

        return viewer

    def test_skinned_visibility_and_cached_path_texture(self):
        """Hide and show a skin in Rerun without decoding its path texture again."""
        viewer = self._create_viewer()
        builder = newton.ModelBuilder()
        for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0)):
            builder.add_particle(point, (0, 0, 0), mass=1)
        builder.add_deformable_visual_mesh(
            builder.particle_q,
            [0, 1, 2],
            kind="particle",
            parent=[0, 1, 2],
            uvs=[[0, 0], [1, 0], [0, 1]],
            texture="texture.png",
        )
        model = builder.finalize("cpu")
        state = model.state()
        with (
            patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr),
            patch("newton._src.viewer.utils.prepare_viewer_texture", return_value=np.zeros((2, 2, 3))) as decode,
        ):
            viewer.set_model(model)
            viewer.show_particles = False
            for visible in (True, True, False, False, True):
                viewer.show_deformable_visual_meshes = visible
                viewer.log_state(state)
            self.assertEqual(decode.call_count, 1)
            self.mock_rr.Clear.assert_called()
            self.assertTrue(viewer._meshes["/model/deformable_visual_meshes/mesh_0"]["visible"])
            viewer.close()

    def test_constructor_filter_does_not_retry_failures(self):
        """Propagate constructor failures without retrying unsupported arguments."""
        from newton._src.viewer.viewer_rerun import ViewerRerun

        calls = []

        def constructor(*, supported=None):
            calls.append(supported)
            raise RuntimeError("constructor failed")

        with self.assertRaisesRegex(RuntimeError, "constructor failed"):
            ViewerRerun._call_rr_constructor(constructor, supported=1, ignored=2)

        self.assertEqual(calls, [1])

    def _make_mock_wp_array(self, data):
        """Create a mock warp array that behaves enough for ViewerRerun."""
        arr = Mock()
        np_data = np.array(data, dtype=np.float32)
        arr.numpy.return_value = np_data
        arr.dtype = Mock()
        arr.device = "cpu"
        arr.shape = np_data.shape
        arr.__len__ = lambda self_: len(np_data)
        return arr

    def test_log_mesh_hidden_skips_log(self):
        """log_mesh(hidden=True) should store the mesh in _meshes but not render them."""
        viewer = self._create_viewer()

        points = self._make_mock_wp_array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        indices = self._make_mock_wp_array([0, 1, 2])

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("hidden_mesh", points, indices, hidden=True)

        self.assertIn("hidden_mesh", viewer._meshes)
        self.mock_rr.log.assert_not_called()

    def test_log_mesh_hidden_uses_layer_namespace(self):
        """Layer-qualified hidden mesh templates should not collide across layers."""
        viewer = self._create_viewer()
        viewer.activate("solverA")

        points = self._make_mock_wp_array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        indices = self._make_mock_wp_array([0, 1, 2])

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("hidden_mesh", points, indices, hidden=True)

        self.assertIn("/layers/solverA/hidden_mesh", viewer._meshes)
        self.mock_rr.log.assert_not_called()

    def test_log_mesh_hidden_clears_previously_visible_entity(self):
        """Clear a mesh entity when a visible mesh becomes hidden."""
        viewer = self._create_viewer()

        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("mesh", points, indices)
            self.mock_rr.log.reset_mock()
            self.mock_rr.Clear.reset_mock()
            viewer.log_mesh("mesh", points, indices, hidden=True)

        self.mock_rr.Clear.assert_called_once_with(recursive=False)
        self.mock_rr.log.assert_called_once_with("mesh", self.mock_rr.Clear.return_value)

    def test_log_mesh_hidden_preserves_uvs_and_texture(self):
        """Hidden mesh templates should retain shading data for later instancing."""
        viewer = self._create_viewer()

        points = self._make_mock_wp_array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        indices = self._make_mock_wp_array([0, 1, 2])
        normals = self._make_mock_wp_array([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
        uvs = self._make_mock_wp_array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        texture = np.array(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [255, 255, 255]],
            ],
            dtype=np.uint8,
        )

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh(
                "hidden_mesh_textured", points, indices, normals=normals, uvs=uvs, texture=texture, hidden=True
            )

        mesh_data = viewer._meshes["hidden_mesh_textured"]
        self.assertIsNotNone(mesh_data["normals"])
        self.assertIsNotNone(mesh_data["uvs"])
        self.assertIsNotNone(mesh_data["texture_image"])
        np.testing.assert_allclose(mesh_data["uvs"][:, 1], np.array([0.8, 0.6, 0.4], dtype=np.float32))
        self.mock_rr.log.assert_not_called()

    def test_log_mesh_opacity_uses_albedo_factor_alpha(self):
        """Rerun uses albedo_factor alpha for mesh transparency."""
        viewer = self._create_viewer()

        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        normals = wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=wp.vec3)

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("transparent_mesh", points, indices, normals=normals, opacity=0.5, color=(0.2, 0.4, 0.6))

        mesh_kwargs = self.mock_rr.Mesh3D.call_args.kwargs
        self.assertEqual(mesh_kwargs["albedo_factor"], (255, 255, 255, 128))
        self.assertEqual(mesh_kwargs["vertex_colors"].shape, (3, 3))
        np.testing.assert_array_equal(mesh_kwargs["vertex_colors"][0], np.array([51, 102, 153], dtype=np.uint8))

    def test_log_instances_opacity_uses_albedo_factor_alpha(self):
        """Instanced Rerun meshes bake supported batch opacity into albedo_factor."""
        viewer = self._create_viewer()

        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        normals = wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3)
        opacities = wp.array([0.25], dtype=wp.float32)

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("transparent_template", points, indices, normals=normals, hidden=True)
            self.mock_rr.Mesh3D.reset_mock()
            viewer.log_instances(
                "transparent_instances",
                "transparent_template",
                xforms,
                scales,
                colors=None,
                materials=None,
                opacities=opacities,
            )

        mesh_kwargs = self.mock_rr.Mesh3D.call_args.kwargs
        self.assertEqual(mesh_kwargs["albedo_factor"], (255, 255, 255, 64))
        self.assertEqual(mesh_kwargs["vertex_colors"].shape, (3, 3))

    def test_opacity_only_instance_update_preserves_previous_color(self):
        """Preserve cached color when only instance opacity changes."""
        viewer = self._create_viewer()
        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        normals = wp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=wp.vec3)
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0]], dtype=wp.vec3)
        colors = wp.array([[0.2, 0.4, 0.6]], dtype=wp.vec3)

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("template", points, indices, normals=normals, hidden=True)
            viewer.log_instances(
                "instances",
                "template",
                xforms,
                scales,
                colors=colors,
                materials=None,
                opacities=wp.array([0.5], dtype=wp.float32),
            )
            previous_colors = self.mock_rr.Mesh3D.call_args.kwargs["vertex_colors"].copy()
            self.mock_rr.Mesh3D.reset_mock()

            viewer.log_instances(
                "instances",
                "template",
                xforms,
                scales,
                colors=None,
                materials=None,
                opacities=wp.array([0.25], dtype=wp.float32),
            )

        mesh_kwargs = self.mock_rr.Mesh3D.call_args.kwargs
        np.testing.assert_array_equal(mesh_kwargs["vertex_colors"], previous_colors)
        self.assertEqual(mesh_kwargs["albedo_factor"], (255, 255, 255, 64))

    def test_varying_instance_opacity_warns_about_uniform_fallback(self):
        """Warn when Rerun can only apply the first batch opacity."""
        viewer = self._create_viewer()
        points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=wp.vec3)
        indices = wp.array([0, 1, 2], dtype=wp.int32)
        xforms = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform)
        scales = wp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=wp.vec3)

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_mesh("template", points, indices, hidden=True)
            with self.assertWarnsRegex(UserWarning, "first opacity"):
                viewer.log_instances(
                    "instances",
                    "template",
                    xforms,
                    scales,
                    colors=None,
                    materials=None,
                    opacities=wp.array([0.25, 0.75], dtype=wp.float32),
                )

        self.assertEqual(self.mock_rr.Mesh3D.call_args.kwargs["albedo_factor"], (255, 255, 255, 64))

    def test_log_instances_hidden_clears_entity(self):
        """log_instances(hidden=True) should clear a previously visible entity."""
        viewer = self._create_viewer()

        # Manually register a mesh and instance so log_instances sees them
        viewer._meshes["my_mesh"] = {
            "points": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            "indices": np.array([[0, 1, 2]], dtype=np.uint32),
            "normals": np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32),
            "uvs": None,
            "texture_image": None,
            "texture_buffer": None,
            "texture_format": None,
        }
        viewer._instances["my_instance"] = Mock()

        xforms = self._make_mock_wp_array([[0, 0, 0, 0, 0, 0, 1]])
        scales = self._make_mock_wp_array([[1, 1, 1]])

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_instances("my_instance", "my_mesh", xforms, scales, colors=None, materials=None, hidden=True)

        # Verify rr.Clear was constructed and logged
        self.mock_rr.Clear.assert_called_once_with(recursive=False)
        self.mock_rr.log.assert_called_once_with("my_instance", self.mock_rr.Clear.return_value)

    def test_log_instances_hidden_clears_layer_entity(self):
        """Hidden instance updates should clear the active layer's entity path."""
        viewer = self._create_viewer()
        viewer.activate("solverA")

        viewer._meshes["/layers/solverA/my_mesh"] = {
            "points": np.array([[0, 0, 0]], dtype=np.float32),
            "indices": np.array([[0, 0, 0]], dtype=np.uint32),
            "normals": np.array([[0, 0, 1]], dtype=np.float32),
            "uvs": None,
            "texture_image": None,
            "texture_buffer": None,
            "texture_format": None,
        }
        viewer._instances["/layers/solverA/my_instance"] = Mock()

        xforms = self._make_mock_wp_array([[0, 0, 0, 0, 0, 0, 1]])

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_instances(
                "my_instance", "my_mesh", xforms, scales=None, colors=None, materials=None, hidden=True
            )

        self.mock_rr.Clear.assert_called_once_with(recursive=False)
        self.mock_rr.log.assert_called_once_with("/layers/solverA/my_instance", self.mock_rr.Clear.return_value)

    def test_remove_layer_clears_rerun_layer_entities(self):
        """Removing a layer should clear each of its entities from the Rerun stream."""
        viewer = self._create_viewer()
        viewer.activate("solverA")
        viewer._meshes["/layers/solverA/my_mesh"] = Mock()
        viewer._instances["/layers/solverA/my_instance"] = Mock()
        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            viewer.log_points("my_points", np.zeros((2, 3), dtype=np.float32))
        viewer.activate("solverB")
        viewer._meshes["/layers/solverB/my_mesh"] = Mock()

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            self.mock_rr.log.reset_mock()
            self.mock_rr.Clear.reset_mock()

            viewer.remove_layer("solverA")

        self.assertEqual(self.mock_rr.Clear.call_args_list, [call(recursive=False)] * 3)
        self.assertEqual(
            [log_call.args[0] for log_call in self.mock_rr.log.call_args_list],
            ["/layers/solverA/my_instance", "/layers/solverA/my_mesh", "/layers/solverA/my_points"],
        )
        self.assertNotIn("/layers/solverA/my_mesh", viewer._meshes)
        self.assertNotIn("/layers/solverA/my_instance", viewer._instances)
        self.assertIn("/layers/solverB/my_mesh", viewer._meshes)

    @staticmethod
    def _is_visible(chunks, entity_path: str, component: str, time: float) -> bool:
        """Return whether a latest-at query at ``time`` [s] finds ``component`` data that no clear hides.

        Read the raw chunks, because the dataframe queries of Rerun need
        ``datafusion``, which Newton does not install.
        """
        events = []  # (time [ns], row ID, is data instead of a clear)
        for chunk in chunks:
            if chunk.entity_path != entity_path or "time" not in chunk.timeline_names:
                continue
            batch = chunk.to_record_batch()
            times = batch["time"].cast("int64").to_pylist()
            row_ids = batch["rerun.controls.RowId"].to_pylist()
            for column, is_data in ((component, True), ("Clear:is_recursive", False)):
                if column in batch.schema.names:
                    is_logged = batch[column].is_valid().to_pylist()
                    events += [
                        (event_time, row_id, is_data)
                        for event_time, row_id, logged in zip(times, row_ids, is_logged, strict=True)
                        if logged and event_time <= time * 1e9
                    ]
        return max(events, default=(0, b"", False))[2]

    @requires("rerun.chunk")
    def test_remove_layer_clears_entities_dropped_from_caches(self):
        """Clear entities that were hidden or cleared at a later time when removing their layer.

        Record with the real Rerun SDK. Hiding and ``clear_model()`` log their
        clears at time 2 and drop the entities from the viewer's caches, so
        only the clears that the layer removals log at time 1 hide the entities
        from a query at time 1.5. A layer removed at time 2 stays visible at
        time 1.5, even after the default layer is cleared at time 1. Points that
        solverC logs into solverD's namespace belong to solverD: removing solverC
        at time 2 leaves them, and removing solverD at time 3 clears them.
        """
        import rerun as rr

        from newton._src.viewer.viewer_rerun import ViewerRerun

        points = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device="cpu")
        indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
        normals = wp.array([[0, 0, 1]] * 3, dtype=wp.vec3, device="cpu")
        xforms = wp.array([wp.transform_identity()], dtype=wp.transform, device="cpu")

        with tempfile.TemporaryDirectory() as tmp_dir:
            rrd_path = os.path.join(tmp_dir, "recording.rrd")
            # In a notebook, the viewer starts no server and spawns no viewer process.
            with patch("newton._src.viewer.viewer_rerun.is_jupyter_notebook", return_value=True):
                viewer = ViewerRerun(record_to_rrd=rrd_path, keep_historical_data=True)
            with contextlib.closing(viewer):
                viewer.begin_frame(0.0)
                viewer.activate("solverA")
                viewer.log_mesh("my_mesh", points, indices, normals=normals, hidden=True)
                viewer.log_instances("my_instance", "my_mesh", xforms, scales=None, colors=None, materials=None)
                viewer.activate("solverB")
                viewer.log_points("my_points", points)
                viewer.activate("solverC")
                viewer.log_points("my_points", points)
                viewer.activate("solverD")
                viewer.activate("solverC")
                viewer.log_points("/layers/solverD/my_points", points)

                viewer.begin_frame(2.0)
                viewer.activate("solverA")
                viewer.log_instances(
                    "my_instance", "my_mesh", xforms, scales=None, colors=None, materials=None, hidden=True
                )
                viewer.activate("solverB")
                viewer.clear_model()
                viewer.remove_layer("solverC")

                viewer.begin_frame(1.0)
                viewer.remove_layer("solverA")
                viewer.remove_layer("solverB")
                # The default layer must not clear the entities of the removed layer solverC.
                viewer.clear_model()

                viewer.begin_frame(3.0)
                viewer.remove_layer("solverD")

            chunks = rr.chunk.RrdReader(rrd_path).stream().to_chunks()
            is_visible = {
                entity_path: [self._is_visible(chunks, entity_path, component, time) for time in times]
                for entity_path, component, times in (
                    ("/layers/solverA/my_instance", "Mesh3D:vertex_positions", (0.5, 1.5)),
                    ("/layers/solverB/my_points", "Points3D:positions", (0.5, 1.5)),
                    ("/layers/solverC/my_points", "Points3D:positions", (0.5, 1.5)),
                    ("/layers/solverD/my_points", "Points3D:positions", (2.5, 3.5)),
                )
            }

        self.assertEqual(
            is_visible,
            {
                "/layers/solverA/my_instance": [True, False],
                "/layers/solverB/my_points": [True, False],
                "/layers/solverC/my_points": [True, True],
                "/layers/solverD/my_points": [True, False],
            },
        )

    def test_log_instances_hidden_noop_when_not_created(self):
        """log_instances(hidden=True) for a never-visible entity should not crash or log."""
        viewer = self._create_viewer()

        # Register a mesh but do NOT create any instances
        viewer._meshes["my_mesh"] = {
            "points": np.array([[0, 0, 0]], dtype=np.float32),
            "indices": np.array([[0, 0, 0]], dtype=np.uint32),
            "normals": np.array([[0, 0, 1]], dtype=np.float32),
            "uvs": None,
            "texture_image": None,
            "texture_buffer": None,
            "texture_format": None,
        }

        xforms = self._make_mock_wp_array([[0, 0, 0, 0, 0, 0, 1]])

        with patch("newton._src.viewer.viewer_rerun.rr", self.mock_rr):
            # Reset mock to track only calls from this point
            self.mock_rr.log.reset_mock()
            viewer.log_instances(
                "new_instance", "my_mesh", xforms, scales=None, colors=None, materials=None, hidden=True
            )

        # No rr.log call should have been made
        self.mock_rr.log.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
