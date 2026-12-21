# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import logging
import unittest
from types import SimpleNamespace
from unittest import mock

import newton.examples


class _RecordingViewer:
    """Stub viewer recording observable calls, used by the lifecycle tests."""

    def __init__(self):
        self.calls = []

    def show_loading_splash(self, text=None):
        self.calls.append(("show_loading_splash", text))

    def hide_loading_splash(self):
        self.calls.append(("hide_loading_splash",))

    def begin_frame(self, t):
        self.calls.append(("begin_frame", t))

    def end_frame(self):
        self.calls.append(("end_frame",))

    def is_running(self):
        return False

    def is_paused(self):
        return False

    def close(self):
        self.calls.append(("close",))


class TestExampleRunnerLifecycle(unittest.TestCase):
    """Test example initialization and execution lifecycle behavior."""

    def _args(self, **overrides):
        defaults = {
            "viewer": "gl",
            "headless": False,
            "paused": False,
            "device": None,
            "quiet": True,
            "warp_config": [],
            "benchmark": False,
            "realtime": False,
            "output_path": None,
            "num_frames": 1,
            "rerun_address": None,
            "test": False,
        }
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _run_init(self, args):
        stub = _RecordingViewer()
        parser = mock.MagicMock()
        parser.parse_args.return_value = args
        with (
            mock.patch("newton.viewer.ViewerGL", return_value=stub),
            mock.patch("newton.examples._apply_warp_config"),
        ):
            newton.examples.init(parser=parser)
        return stub

    def test_init_shows_splash_for_visible_gl(self):
        """Verify initialization shows the loading splash for a visible GL viewer."""
        viewer = self._run_init(self._args())
        self.assertIn(("show_loading_splash", "Loading..."), viewer.calls)

    def test_init_leaves_configured_logging_alone(self):
        """Verify initialization keeps the logger levels of a script that configured logging."""
        main_logger, root = logging.getLogger("__main__"), logging.getLogger()
        self.addCleanup(setattr, main_logger, "handlers", main_logger.handlers[:])
        self.addCleanup(main_logger.setLevel, main_logger.level)
        main_logger.handlers = []
        main_logger.setLevel(logging.NOTSET)
        handler = logging.NullHandler()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)

        self._run_init(self._args(headless=True))

        self.assertEqual(main_logger.level, logging.NOTSET)
        self.assertEqual(main_logger.handlers, [])

    def test_init_skips_splash_for_headless(self):
        """Verify initialization skips the loading splash for a headless viewer."""
        viewer = self._run_init(self._args(headless=True))
        self.assertNotIn(("show_loading_splash", "Loading..."), viewer.calls)

    def test_run_hides_splash(self):
        """Verify the runner hides the loading splash before execution."""
        viewer = _RecordingViewer()
        example = SimpleNamespace(
            viewer=viewer,
            step=lambda: None,
            render=lambda: None,
        )
        args = SimpleNamespace(test=False)
        newton.examples.run(example, args)
        self.assertIn(("hide_loading_splash",), viewer.calls)

    def test_run_requires_test_final_in_test_mode(self):
        """Ensure per-step checks cannot replace the required completion check."""
        viewer = _RecordingViewer()
        example = SimpleNamespace(
            viewer=viewer,
            step=lambda: None,
            render=lambda: None,
            test_post_step=lambda: None,
        )
        args = SimpleNamespace(test=True)

        with self.assertRaisesRegex(NotImplementedError, "test_final"):
            newton.examples.run(example, args)


class _WindowedViewer(_RecordingViewer):
    """Stub of a windowed viewer that runs a fixed number of frames."""

    _stops_when_window_closes = True

    def __init__(self, frames):
        super().__init__()
        self._frames = frames
        self._paused = False
        self._step_requested = False

    def register_ui_callback(self, *args, **kwargs):
        pass

    def is_running(self):
        self._frames -= 1
        return self._frames >= 0

    def should_step(self):
        return not self._paused


class TestExampleRunnerFailedCheck(unittest.TestCase):
    """Test how the runner reports a failed per-step test check."""

    def _example(self, viewer, fail_on_step=3):
        counts = {"step": 0, "render": 0, "final": 0}

        def step():
            counts["step"] += 1

        def render():
            counts["render"] += 1

        def test_post_step():
            if counts["step"] >= fail_on_step:
                raise AssertionError("box fell through the floor")

        def test_final():
            counts["final"] += 1

        example = SimpleNamespace(
            viewer=viewer, step=step, render=render, test_post_step=test_post_step, test_final=test_final
        )
        return example, counts

    def test_windowed_run_holds_failed_check_until_window_closes(self):
        """Verify a windowed test run pauses on the failing state and raises after the window closes."""
        viewer = _WindowedViewer(frames=8)
        example, counts = self._example(viewer)
        args = SimpleNamespace(test=True, headless=False, benchmark=False)

        with self.assertLogs("newton", level="ERROR"), self.assertRaisesRegex(AssertionError, "floor"):
            newton.examples.run(example, args)

        self.assertEqual(counts["step"], 3)
        self.assertEqual(counts["render"], 8)
        self.assertEqual(counts["final"], 0)
        self.assertTrue(viewer._paused)
        self.assertIn(("close",), viewer.calls)

    def test_held_failure_ignores_play_and_step_clicks(self):
        """Verify play and step clicks during a hold do not leave the viewer looking unpaused."""
        viewer = _WindowedViewer(frames=8)
        example, counts = self._example(viewer)
        args = SimpleNamespace(test=True, headless=False, benchmark=False)
        render = example.render
        seen = []

        def clicking_render():
            render()
            if counts["step"] >= 3:
                seen.append((viewer._paused, viewer._step_requested))
                # Simulate the user pressing play and next-frame after the frame is drawn.
                viewer._paused = False
                viewer._step_requested = True

        example.render = clicking_render

        with self.assertLogs("newton", level="ERROR"), self.assertRaisesRegex(AssertionError, "floor"):
            newton.examples.run(example, args)

        self.assertEqual(counts["step"], 3)
        self.assertEqual(seen, [(True, False)] * 6)

    def test_render_error_during_hold_keeps_held_failure(self):
        """Verify a render error while a failure is held still reports the held assertion and closes the viewer."""
        viewer = _WindowedViewer(frames=8)
        example, counts = self._example(viewer)
        args = SimpleNamespace(test=True, headless=False, benchmark=False)
        render = example.render

        def failing_render():
            render()
            if counts["step"] >= 3:
                raise RuntimeError("render broke")

        example.render = failing_render

        with self.assertLogs("newton", level="ERROR"), self.assertRaisesRegex(AssertionError, "floor") as ctx:
            newton.examples.run(example, args)

        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)
        self.assertIn(("close",), viewer.calls)

    def test_viewer_close_error_keeps_held_failure(self):
        """Verify a viewer cleanup error does not replace the held assertion."""
        viewer = _WindowedViewer(frames=8)

        def failing_close():
            raise RuntimeError("cleanup broke")

        viewer.close = failing_close
        example, _ = self._example(viewer)
        args = SimpleNamespace(test=True, headless=False, benchmark=False)

        with self.assertLogs("newton", level="ERROR") as logs, self.assertRaisesRegex(AssertionError, "floor"):
            newton.examples.run(example, args)

        self.assertIn("Viewer cleanup failed", logs.output[-1])

    def test_viewer_without_window_close_signal_raises_failed_check_immediately(self):
        """Verify a windowed viewer that cannot end a held run still raises at the failing step."""
        viewer = _WindowedViewer(frames=8)
        viewer._stops_when_window_closes = False
        example, counts = self._example(viewer)
        args = SimpleNamespace(test=True, headless=False, benchmark=False)

        with self.assertRaisesRegex(AssertionError, "floor"):
            newton.examples.run(example, args)

        self.assertEqual(counts["step"], 3)
        self.assertEqual(counts["render"], 2)
        self.assertFalse(viewer._paused)

    def test_headless_run_raises_failed_check_immediately(self):
        """Verify a headless test run still raises at the failing step."""
        viewer = _WindowedViewer(frames=8)
        example, counts = self._example(viewer)
        args = SimpleNamespace(test=True, headless=True, benchmark=False)

        with self.assertRaisesRegex(AssertionError, "floor"):
            newton.examples.run(example, args)

        self.assertEqual(counts["step"], 3)
        self.assertEqual(counts["render"], 2)
        self.assertFalse(viewer._paused)

    def test_windowed_run_raises_assertion_from_step(self):
        """Verify an assertion raised by step() is not held, only failed checks are."""
        viewer = _WindowedViewer(frames=8)
        example, counts = self._example(viewer, fail_on_step=99)

        def step():
            raise AssertionError("step failed")

        example.step = step
        args = SimpleNamespace(test=True, headless=False, benchmark=False)

        with self.assertRaisesRegex(AssertionError, "step failed"):
            newton.examples.run(example, args)

        self.assertEqual(counts["render"], 0)
        self.assertFalse(viewer._paused)

    def test_windowed_run_without_failure_runs_final_check(self):
        """Verify a passing windowed test run still calls the final check."""
        viewer = _WindowedViewer(frames=4)
        example, counts = self._example(viewer, fail_on_step=99)
        args = SimpleNamespace(test=True, headless=False, benchmark=False)

        newton.examples.run(example, args)

        self.assertEqual(counts["step"], 4)
        self.assertEqual(counts["final"], 1)


if __name__ == "__main__":
    unittest.main()
