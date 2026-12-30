# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import unittest
from unittest import mock

import newton
import newton.tests.unittest_utils
from newton._src import solvers as internal_solvers


def _run_in_fresh_interpreter(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONWARNINGS", None)
    result = subprocess.run(
        [sys.executable, *newton.tests.unittest_utils.get_strict_warning_args(), "-c", code],
        capture_output=True,
        env=env,
        text=True,
        check=True,
    )
    sys.stderr.write(result.stderr)
    return result


class TestLazySolverImports(unittest.TestCase):
    def test_fresh_interpreter_propagates_strict_warning_policy(self):
        """Propagate allowed and unacknowledged deprecations to a fresh interpreter."""
        allowed_prefix = "dependency.old_api is deprecated"

        def warning_code(message: str) -> str:
            source = f"warnings.warn({message!r}, DeprecationWarning)"
            return (
                "import warnings; "
                f"exec(compile({source!r}, 'dependency.py', 'exec'), "
                "{'__name__': 'dependency', 'warnings': warnings})"
            )

        with (
            mock.patch.object(newton.tests.unittest_utils, "strict_warnings", True),
            mock.patch.object(
                newton.tests.unittest_utils,
                "allowed_deprecation_warnings",
                (allowed_prefix,),
            ),
        ):
            allowed_result = _run_in_fresh_interpreter(warning_code(f"{allowed_prefix}; use new_api instead"))
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                _run_in_fresh_interpreter(warning_code("unexpected dependency deprecation"))

        self.assertEqual(allowed_result.returncode, 0)
        self.assertIn(allowed_prefix, allowed_result.stderr)
        self.assertIn("unexpected dependency deprecation", raised.exception.stderr)

    def test_import_newton_does_not_import_solvers(self):
        """Verify that importing newton does not import any solver backend module."""
        backends = (
            "coupled",
            "featherstone",
            "implicit_mpm",
            "kamino",
            "mujoco",
            "semi_implicit",
            "style3d",
            "vbd",
            "xpbd",
        )
        code = (
            "import sys; import newton; "
            f"prefixes = tuple(f'newton._src.solvers.{{name}}' for name in {backends!r}); "
            "loaded = [m for m in sys.modules if m.startswith(prefixes)]; "
            "print(','.join(loaded))"
        )
        result = _run_in_fresh_interpreter(code)
        self.assertEqual(result.stdout.strip(), "", f"solver modules imported eagerly: {result.stdout.strip()}")

    def test_import_newton_defers_submodules(self):
        """Verify that importing newton defers its submodules until first access.

        The same interpreter checks that an unusable optional viewer backend
        does not affect the null viewer without a display.
        """
        # The core imports newton.config and the implementation of the other submodules itself.
        deferred = {
            "actuators": "newton._src.actuators",
            "controllers": "newton._src.controllers",
            "ik": "newton._src.sim.ik",
            "selection": "newton._src.utils.selection",
            "sensors": "newton._src.sensors",
            "viewer": "newton._src.viewer",
        }
        submodules = (*deferred, "config", "geometry", "math", "solvers", "usd", "utils")
        backend = (
            "import contextlib, importlib.abc, io, os, warp\n"
            # The null viewer initializes Warp; keep its banner out of the parsed output.
            "with contextlib.redirect_stdout(io.StringIO()): warp.init()\n"
            "for name in ('DISPLAY', 'WAYLAND_DISPLAY', 'PYGLET_HEADLESS'): os.environ.pop(name, None)\n"
            "class UnavailableBackend(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'rerun': raise RuntimeError('The unused Rerun backend cannot initialize')\n"
        )
        code = backend + (
            "import sys; sys.meta_path.insert(0, UnavailableBackend()); import newton; "
            f"deferred = {deferred!r}; submodules = {submodules!r}; "
            "prefixes = tuple(f'newton.{name}' for name in submodules if name != 'config') + tuple(deferred.values()); "
            "print(','.join(m for m in sys.modules if m.startswith(prefixes))); "
            "print(set(submodules) <= set(dir(newton))); "
            "import newton.viewer; print('newton.selection' in sys.modules); "
            "viewer = newton.viewer.ViewerNull(num_frames=1); running = viewer.is_running(); "
            "viewer.begin_frame(0.0); viewer.end_frame(); print(running and not viewer.is_running()); viewer.close(); "
            "print(all(getattr(newton, name) is sys.modules[f'newton.{name}'] for name in submodules))"
        )
        lines = _run_in_fresh_interpreter(code).stdout.splitlines()
        loaded, listed, viewer_loads_selection, null_viewer_ran, resolved = lines
        self.assertEqual(loaded, "", f"submodules imported eagerly: {loaded}")
        self.assertEqual(listed, "True")
        self.assertEqual(viewer_loads_selection, "False")
        self.assertEqual(null_viewer_ran, "True")
        self.assertEqual(resolved, "True")

    def test_public_exports_match_internal_exports(self):
        """Expose the internal solver surface through the public module."""
        self.assertEqual(set(newton.solvers.__all__), set(internal_solvers.__all__) | {"experimental"})

    def test_lazy_attributes_resolve(self):
        """Verify that every public solver symbol resolves to the implementation object."""
        for name in newton.solvers.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(newton.solvers, name))
                self.assertIn(name, dir(newton.solvers))
        self.assertTrue(issubclass(newton.solvers.SolverSemiImplicit, newton.solvers.SolverBase))
        with self.assertRaises(AttributeError):
            _ = newton.solvers.SolverNonexistent

    def test_experimental_coupled_import(self):
        """Verify that the experimental coupled-solver package imports lazily in a fresh interpreter."""
        code = (
            "from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy; "
            "import newton.solvers.experimental.coupled as coupled; "
            "assert coupled.SolverCoupled is SolverCoupled; "
            "print('ok')"
        )
        result = _run_in_fresh_interpreter(code)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_missing_usd_schema_plugin_does_not_pin_caller(self):
        """Release the importing frame while preserving the missing USD schema diagnostic."""
        code = (
            "import gc, sys, weakref\n"
            "sys.modules['newton_usd_schemas'] = None\n"
            "class Local: pass\n"
            "def caller():\n"
            "    local = Local()\n"
            "    try:\n"
            "        raise ValueError\n"
            "    except ValueError as handled:  # becomes the schema import error's context\n"
            "        import newton.usd\n"
            "        assert handled.__traceback__ is not None\n"
            "    return weakref.ref(local)\n"
            "ref = caller()\n"
            "gc.collect()\n"
            "print('released' if ref() is None else 'pinned')\n"
            "from newton._src.usd import require_newton_usd_schemas\n"
            "try:\n"
            "    require_newton_usd_schemas(object())\n"
            "except ImportError as exc:\n"
            "    print(type(exc.__cause__).__name__, exc.__cause__.name)\n"
            "    print(exc)\n"
        )
        result = _run_in_fresh_interpreter(code)
        self.assertIn("newton[importers]", result.stdout)
        self.assertIn("ModuleNotFoundError newton_usd_schemas", result.stdout)
        self.assertIn("released", result.stdout.splitlines())

    @newton.tests.unittest_utils.requires(*newton.tests.unittest_utils.MUJOCO_MODULES)
    def test_first_mujoco_import_does_not_pin_caller(self):
        """Verify that the first MuJoCo import releases the stack that triggered it."""
        code = (
            "import gc, os, sys, weakref\n"
            "import newton\n"
            "os.environ['MUJOCO_GL'] = 'glfw'\n"
            "sys.modules['glfw'] = None  # MuJoCo only stores the error when its GL backend fails to import\n"
            "class Local: pass\n"
            "def caller():\n"
            "    local = Local()\n"
            "    try:\n"
            "        raise ValueError\n"
            "    except ValueError as handled:  # becomes the context of the error MuJoCo stores\n"
            "        newton.solvers.SolverMuJoCo.import_mujoco()\n"
            "        assert handled.__traceback__ is not None\n"
            "    return weakref.ref(local)\n"
            "ref = caller()\n"
            "gc.collect()\n"
            "print('released' if ref() is None else 'pinned')\n"
        )
        result = _run_in_fresh_interpreter(code)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "released")


if __name__ == "__main__":
    unittest.main(verbosity=2)
