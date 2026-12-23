# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest
from types import SimpleNamespace

import newton
from newton._src.viewer.gui.viewer_gui import ViewerGui
from newton._src.viewer.gui.workspace import ViewerWorkspace
from newton._src.viewer.viewer_gl import ViewerGL
from newton._src.viewer.viewer_history import FrameHistory
from newton._src.viewer.viewer_null import ViewerNull
from newton._src.viewer.viewer_rtx import ViewerRTX


def _make_simple_model_and_control():
    builder = newton.ModelBuilder()
    body = builder.add_link()
    joint = builder.add_joint_revolute(
        parent=-1,
        child=body,
        axis=(0.0, 0.0, 1.0),
    )
    builder.add_articulation([joint])
    model = builder.finalize(device="cpu")
    state = model.state()
    control = model.control()
    return model, state, control


def _make_stub_viewer(model=None, *, gui=None):
    """Lightweight ViewerGL instance bypassing OpenGL window creation."""
    viewer = ViewerGL.__new__(ViewerGL)
    viewer.model = model
    viewer.gui = gui
    viewer._paused = False
    viewer._step_requested = False
    viewer._history = None
    viewer._history_depth = 0
    viewer._control_editing_policy = None
    viewer._reset_callback = None
    viewer._world_offsets = None
    viewer._world_offsets_array = None
    viewer._visible_worlds = None
    viewer.picking = None
    viewer.show_ui = True
    viewer._active_layer_id = None
    viewer._bindings = SimpleNamespace(control=None)
    viewer._layers = {}
    viewer._inspection_components = {}
    return viewer


def _make_stub_gui(viewer, *, workspace_enabled: bool = True):
    gui = ViewerGui.__new__(ViewerGui)
    gui._viewer = viewer
    gui.ui = SimpleNamespace(is_available=False, imgui=None)
    gui.workspace = None
    gui.workspace_enabled = workspace_enabled
    gui._example_tree = None
    gui._example_switch = None
    gui._example_current = None
    gui._ui_callbacks = {"panel": [], "side": [], "stats": [], "free": [], "rendering": []}
    viewer.gui = gui
    return gui


def _make_workspace_for_edit_tests(viewer, control):
    ws = ViewerWorkspace.__new__(ViewerWorkspace)
    ws.viewer = viewer
    ws.gui = viewer.gui
    ws.history = viewer._history
    viewer._inspection_components = {"control": control}
    ws._bindings = None
    ws._bindings_components = None
    ws._live_cache = {}
    ws._undo_stack = []
    ws._redo_stack = []
    ws._drafts = {}
    ws._control_owner = None
    ws._control_initial = {}
    ws.message = ""
    return ws


def _record_two_frames(viewer, state):
    history = FrameHistory(viewer)
    for t in (0.0, 0.1):
        history.begin_frame(t)
        history.state(state)
        history.end_frame()
    viewer._history = history
    return history


class TestViewerWorkspaceHooks(unittest.TestCase):
    def test_viewer_base_defaults(self):
        """Report the ViewerBase history and step defaults and ignore clear_history."""
        viewer = ViewerNull()
        self.assertFalse(viewer.is_step_requested())
        self.assertFalse(viewer.is_live_step_requested())
        self.assertFalse(viewer.is_replaying_history())
        # clear_history is a safe no-op on backends without history.
        viewer.clear_history()

    def test_control_editing_policy_bool_callable_and_validation(self):
        """Enforce bool and callable control editing policies while keeping replay read-only."""
        model, state, control = _make_simple_model_and_control()
        viewer = _make_stub_viewer(model)
        _make_stub_gui(viewer)

        # Policy can be configured before ViewerWorkspace is created.
        viewer.set_control_editing_policy(False)
        ws = _make_workspace_for_edit_tests(viewer, control)
        self.assertFalse(ws.can_edit_control())

        initial_val = float(control.joint_f.numpy()[0])
        self.assertFalse(ws.apply_edit(control, "joint_f", 0, [5.0]))
        self.assertEqual(ws.message, "Control inputs are read only.")
        self.assertAlmostEqual(float(control.joint_f.numpy()[0]), initial_val)

        self.assertFalse(ws.reset_control(zero=True))
        self.assertEqual(ws.message, "Control inputs are read only.")

        # Dynamic callable policy is evaluated on each check.
        allow = [False]
        viewer.set_control_editing_policy(lambda: allow[0])
        self.assertFalse(ws.can_edit_control())
        allow[0] = True
        self.assertTrue(ws.can_edit_control())
        self.assertTrue(ws.apply_edit(control, "joint_f", 0, [3.25]))
        self.assertAlmostEqual(float(control.joint_f.numpy()[0]), 3.25, places=5)

        # Historical replay always blocks editing, even when policy allows it.
        history = _record_two_frames(viewer, state)
        ws.history = history
        history.select(0)
        self.assertTrue(viewer.is_replaying_history())
        self.assertFalse(ws.can_edit_control())
        self.assertFalse(ws.apply_edit(control, "joint_f", 0, [9.0]))
        self.assertIn("live frame", ws.message)

        viewer.set_control_editing_policy(True)
        self.assertFalse(ws.can_edit_control())

        # Restoring None returns to default live-editable behavior.
        viewer.clear_history()
        viewer.set_control_editing_policy(None)
        self.assertTrue(ws.can_edit_control())

        with self.assertRaises(TypeError):
            viewer.set_control_editing_policy("readonly")  # type: ignore[arg-type]

    def test_configure_example_browser_sets_current_without_firing_callback(self):
        """Highlight the configured current program without invoking the selection callback."""
        viewer = _make_stub_viewer()
        gui = _make_stub_gui(viewer, workspace_enabled=True)
        selected: list[str] = []
        catalog = {
            "basic": [
                ("pendulum", "newton.examples.basic.example_basic_pendulum"),
                ("urdf", "newton.examples.basic.example_basic_urdf"),
            ],
            "robot": [("g1", "newton.examples.robot.example_robot_g1")],
        }

        viewer.configure_example_browser(
            catalog,
            selected.append,
            current="newton.examples.robot.example_robot_g1",
        )
        self.assertEqual(gui._example_current, "newton.examples.robot.example_robot_g1")
        self.assertEqual(selected, [])

        # Rebuilding workspace rows expands the active program's ancestor folders.
        ws = ViewerWorkspace.__new__(ViewerWorkspace)
        ws.gui = gui
        ws.example_search = ""
        ws._example_expanded = set()
        ws._example_rows = []
        ws._example_all_folders = ()
        ws._example_stats = (0, 0, 0)
        ws._example_query = None
        ws._example_last_current = None
        ws._rebuild_example_rows(catalog)
        self.assertIn("robot", ws._example_expanded)

        # Explicitly selecting an example still invokes the callback.
        gui.select_example("newton.examples.basic.example_basic_urdf")
        self.assertEqual(selected, ["newton.examples.basic.example_basic_urdf"])
        self.assertEqual(gui._example_current, "newton.examples.basic.example_basic_urdf")

        # Clearing current via configure_example_browser does not fire the callback.
        viewer._configure_example_browser(catalog, selected.append, current=None)
        self.assertIsNone(gui._example_current)
        self.assertEqual(selected, ["newton.examples.basic.example_basic_urdf"])

    def test_configure_example_browser_keeps_highlight_when_current_is_omitted(self):
        """Keep the active highlight when the browser is reconfigured without current."""
        viewer = _make_stub_viewer()
        gui = _make_stub_gui(viewer, workspace_enabled=True)
        selected: list[str] = []
        catalog = {"basic": [("pendulum", "newton.examples.basic.example_basic_pendulum")]}

        viewer.configure_example_browser(
            catalog, selected.append, current="newton.examples.basic.example_basic_pendulum"
        )
        self.assertEqual(gui._example_current, "newton.examples.basic.example_basic_pendulum")
        viewer._configure_example_browser(catalog, selected.append)
        self.assertEqual(gui._example_current, "newton.examples.basic.example_basic_pendulum")
        self.assertEqual(selected, [])

        # An explicit None still clears the highlight.
        viewer.configure_example_browser(catalog, selected.append, current=None)
        self.assertIsNone(gui._example_current)

    def test_clear_history_during_open_frame_drops_active_snapshots(self):
        """Stop showing or committing snapshots captured before history was cleared mid-frame."""
        model, state, _ = _make_simple_model_and_control()
        viewer = _make_stub_viewer(model)

        # Replay: the snapshot captured by begin_frame() must not survive the clear.
        history = _record_two_frames(viewer, state)
        history.select(0)
        history.begin_frame(0.0)
        self.assertIsNotNone(history._replay)
        viewer.clear_history()
        self.assertIsNone(history._replay)
        self.assertIs(history.state(state), state)
        history.end_frame()
        self.assertEqual(len(history.frames), 0)

        # Recording: the pending snapshot must not be committed after the clear.
        history = _record_two_frames(viewer, state)
        history.begin_frame(0.2)
        history.state(state)
        self.assertIsNotNone(history._pending)
        viewer.clear_history()
        history.end_frame()
        self.assertEqual(len(history.frames), 0)

        # Recording continues on the next frame.
        history.begin_frame(0.3)
        history.state(state)
        history.end_frame()
        self.assertEqual(len(history.frames), 1)

    def test_history_query_clear_and_non_consuming_step_inspection(self):
        """Inspect pending steps and history playback without consuming requests, and clear history."""
        model, state, _ = _make_simple_model_and_control()
        viewer = _make_stub_viewer(model)

        # Safe when no history is bound.
        self.assertFalse(viewer.is_replaying_history())
        viewer.clear_history()

        # Live single-step request: inspectable without consuming it.
        viewer._paused = True
        viewer._step_requested = False
        self.assertFalse(viewer.is_step_requested())
        self.assertFalse(viewer.is_live_step_requested())

        viewer._step_requested = True
        self.assertTrue(viewer.is_step_requested())
        self.assertTrue(viewer.is_live_step_requested())
        # Repeated inspection must not consume the request.
        self.assertTrue(viewer.is_step_requested())
        self.assertTrue(viewer.is_live_step_requested())
        self.assertTrue(viewer.should_step())
        self.assertFalse(viewer.is_step_requested())
        self.assertFalse(viewer.is_live_step_requested())

        # History playback: distinguish pending replay step from live step
        # without consuming the request or advancing history.
        history = _record_two_frames(viewer, state)
        history.select(0)
        index_before = history.index
        self.assertTrue(viewer.is_replaying_history())

        viewer._step_requested = True
        self.assertTrue(viewer.is_step_requested())
        self.assertFalse(viewer.is_live_step_requested())
        self.assertEqual(history.index, index_before)
        # Calling again still leaves both flag and cursor untouched.
        self.assertTrue(viewer.is_step_requested())
        self.assertFalse(viewer.is_live_step_requested())
        self.assertEqual(history.index, index_before)

        # should_step consumes the request and advances replay instead of live physics.
        self.assertFalse(viewer.should_step())
        self.assertFalse(viewer.is_step_requested())
        self.assertGreater(history.index, index_before)

        # clear_history resets playback and discards recorded frames.
        history.select(0)
        self.assertTrue(viewer.is_replaying_history())
        viewer.clear_history()
        self.assertFalse(viewer.is_replaying_history())
        self.assertEqual(len(history.frames), 0)

    def test_viewer_rtx_step_request_inspection(self):
        """Inspect a pending ViewerRTX step request without consuming it."""
        rtx = ViewerRTX.__new__(ViewerRTX)
        rtx._paused = True
        rtx._step_requested = False
        self.assertFalse(rtx.is_step_requested())
        self.assertFalse(rtx.is_live_step_requested())
        rtx._step_requested = True
        self.assertTrue(rtx.is_step_requested())
        self.assertTrue(rtx.is_live_step_requested())
        # Non-consuming check leaves should_step() returning True once.
        self.assertTrue(rtx.should_step())
        self.assertFalse(rtx.is_step_requested())

    def test_example_browser_expands_current_program_when_catalog_lists_it_later(self):
        """Expand the current program's folders once a later catalog lists it."""
        viewer = _make_stub_viewer()
        gui = _make_stub_gui(viewer, workspace_enabled=True)
        viewer.configure_example_browser({}, lambda _m: None, current="newton.examples.robot.example_robot_g1")

        ws = ViewerWorkspace.__new__(ViewerWorkspace)
        ws.gui = gui
        ws.example_search = ""
        ws._example_expanded = set()
        ws._example_rows = []
        ws._example_all_folders = ()
        ws._example_stats = (0, 0, 0)
        ws._example_query = None
        ws._example_last_current = None
        ws._example_revealed_key = None

        ws._rebuild_example_rows({"basic": [("pendulum", "newton.examples.basic.example_basic_pendulum")]})
        self.assertNotIn("robot", ws._example_expanded)

        catalog = {"robot": [("g1", "newton.examples.robot.example_robot_g1")]}
        viewer.configure_example_browser(catalog, lambda _m: None)
        ws._rebuild_example_rows(catalog)
        self.assertIn("robot", ws._example_expanded)

        # A collapsed folder stays collapsed on an unchanged reconfiguration.
        ws._example_expanded.discard("robot")
        ws._rebuild_example_rows(catalog)
        self.assertNotIn("robot", ws._example_expanded)

    def test_example_browser_reveals_current_program_when_its_category_changes(self):
        """Reveal the current program's folders again when a new catalog moves it to another category."""
        viewer = _make_stub_viewer()
        gui = _make_stub_gui(viewer, workspace_enabled=True)
        path = "custom.programs.arm"
        viewer.configure_example_browser({"Robots/Arms": [("arm", path)]}, lambda _m: None, current=path)

        ws = ViewerWorkspace.__new__(ViewerWorkspace)
        ws.gui = gui
        ws.example_search = ""
        ws._example_expanded = set()
        ws._example_rows = []
        ws._example_all_folders = ()
        ws._example_stats = (0, 0, 0)
        ws._example_query = None
        ws._example_last_current = None
        ws._example_revealed_key = None

        ws._rebuild_example_rows({"Robots/Arms": [("arm", path)]})
        self.assertIn("Robots/Arms", ws._example_expanded)

        moved = {"Tools/Arms": [("arm", path)]}
        viewer.configure_example_browser(moved, lambda _m: None)
        ws._rebuild_example_rows(moved)
        self.assertIn("Tools", ws._example_expanded)
        self.assertIn("Tools/Arms", ws._example_expanded)

        # A collapsed folder stays collapsed while the ancestors are unchanged.
        ws._example_expanded.discard("Tools/Arms")
        ws._rebuild_example_rows(moved)
        self.assertNotIn("Tools/Arms", ws._example_expanded)


if __name__ == "__main__":
    unittest.main()
