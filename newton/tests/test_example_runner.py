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

    def test_run_closes_viewer_after_interruption(self):
        """Close the viewer when the example is interrupted."""
        viewer = _RecordingViewer()
        viewer.is_running = lambda: True
        viewer.should_step = lambda: False

        def interrupt():
            raise KeyboardInterrupt

        example = SimpleNamespace(viewer=viewer, render=interrupt)
        with self.assertRaises(KeyboardInterrupt):
            newton.examples.run(example, self._args(headless=True))
        self.assertEqual(viewer.calls[-1], ("close",))


if __name__ == "__main__":
    unittest.main()
