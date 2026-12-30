# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test examples in the newton.examples package.

Currently, this script mainly checks that the examples can run. When the test
runner is invoked with ``--strict-warnings`` (as CI does), example subprocesses
treat non-allowlisted deprecation warnings as failures so examples do not regress
onto deprecated APIs; otherwise deprecations are non-fatal. (The broader newton.*
escalation of ``--strict-warnings`` applies to the in-process tests, not example
subprocesses.)

The test parameters are typically tuned so that each test can run in 10 seconds
or less, ignoring module compilation time. A notable exception is the robot
manipulating cloth example, which takes approximately 35 seconds to run on a
CUDA device.
"""

import contextlib
import importlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import call, create_autospec, patch

import numpy as np
import warp as wp

import newton.examples
import newton.tests.unittest_utils
from newton.examples.robot.example_robot_cartpole import Example as RobotCartpoleExample
from newton.tests.test_viewer_get_frame import _make_headless_viewer_gl_or_skip
from newton.tests.unittest_utils import (
    ASSET_CACHE_REFRESH_OUTPUT_RE,
    INFO_LOG_PREFIX_RE,
    MODULE_LOAD_OUTPUT_RE,
    MUJOCO_MODULES,
    NEWTON_ASSET_DOWNLOAD_OUTPUT_RE,
    PXR_WORK_THREAD_LIMIT_OUTPUT_RE,
    NewtonTestCase,
    add_function_test,
    get_selected_cuda_test_devices,
    get_test_devices,
    has_module,
    missing_modules,
    requires,
    sanitize_identifier,
)
from newton.viewer import ViewerNull

_WARP_CUDA_UNAVAILABLE_OUTPUT_RE = (
    r"(?:"
    r"Warp CUDA warning: Could not find or load the NVIDIA CUDA driver\. "
    r"GPU execution will not be available\."
    r"|"
    r"Warp CUDA error \d+(?:: [^\n]*)? "
    r"\(in function init_cuda_driver, [^\n]*cuda_util\.cpp:\d+\)"
    r")\n?"
)
_ISAACGYM_ASSET_DOWNLOAD_OUTPUT_RE = (
    ASSET_CACHE_REFRESH_OUTPUT_RE + INFO_LOG_PREFIX_RE + r"Cloning https://github\.com/isaac-sim/IsaacGymEnvs\.git "
    r"\(ref: main\)\.\.\.\n" + INFO_LOG_PREFIX_RE + r"Successfully downloaded folder to: [^\n]+\n?"
)
_NUT_BOLT_DOWNLOAD_START_OUTPUT_RE = r"Downloading nut/bolt assets\.\.\.\n?"
_NUT_BOLT_DOWNLOAD_DONE_OUTPUT_RE = r"Assets downloaded to: [^\n]+\n?"
_PYRAMID_BUILD_OUTPUT_RE = r"Built 3 pyramids x 5 rows = 45 boxes\n?"
_MATPLOTLIB_FONT_CACHE_OUTPUT_RE = r"Matplotlib is building the font cache; this may take a moment\.\n?"
_DIFFSIM_BALL_GRADIENT_OUTPUT_RE = r"(?:numeric grad: \[[^\n]+\]\nanalytic grad: \[[^\n]+\]\n?){2}"
_DIFFSIM_DRONE_LOSS_LINE_RE = r"\[\s*\d{1,3}/360\] loss=-?\d+\.\d{8}\n?"
_DIFFSIM_DRONE_LOSS_OUTPUT_RE = rf"(?:{_DIFFSIM_DRONE_LOSS_LINE_RE}){{10}}"
_DIFFSIM_BACKFLIP_GRADIENT_OUTPUT_RE = (
    r"settle done: z_stand=\d\.\d{4}\n"
    r"(?:grad check qd?\[\d+\]: tape=-?\d\.\d{5}e[+-]\d{2} fd=-?\d\.\d{5}e[+-]\d{2} rel=\d\.\d{2}e[+-]\d{2}\n?){6}"
    r"gradient check passed"
)
_BASIC_PLOTTING_OUTPUT_RE = (
    r"(?:"
    r"Diagnostics plot saved to solver_convergence\.png\n?"
    r"|"
    r"\n?Simulation diagnostics summary \(\d+ steps\):\n"
    r"  Iterations \(max\):   mean=[^\n]*\n"
    r"  Kinetic E \[J\]:    final=[^\n]*\n"
    r"  Potential E \[J\]:  final=[^\n]*\n"
    r"  Constraints:        mean=[^\n]*\n?"
    r")"
)
_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE = (
    r"(?m)"
    r"(?:^.*wp_sdf_contact_write_contact_to_reducer_[^\n]*\.cpp:\d+:\d+: warning: "
    r"implicit conversion from 'long' to 'const wp::int32'.*\n"
    r"^.*\n"
    r"^.*\n"
    r")+"
    r"^\d+ warnings? generated\.\n?"
)
# Warp types the literal in mujoco-warp's `wp.uint32(0x80000000)` as int32, so the CPU compiler warns
# whenever an example compiles the sensor module on a cold kernel cache. Remove once
# https://github.com/NVIDIA/warp/issues/2499 is fixed.
_MUJOCO_WARP_SENSOR_CONSTANT_CONVERSION_WARNING_RE = (
    r"(?m)"
    r"(?:^.*wp_mujoco_warp\._src\.sensor_[^\n]*\.cpp:\d+:\d+: warning: "
    r"implicit conversion from 'long' to 'const wp::int32'.*\n"
    r"^.*\n"
    r"^.*\n"
    r")+"
    r"^\d+ warnings? generated\.\n?"
)
_KAMINO_NON_FLOATING_ROOT_WARNING_RE = (
    r"(?m)^.*Model has articulations whose root is not a free joint attached to the world, "
    r"disabling floating base resets for those worlds\..*\n?"
)
_ANYMAL_TEXTURE_WITHOUT_UVS_WARNING_RE = (
    r"^.*newton[/\\]_src[/\\]utils[/\\]import_urdf\.py:\d+: NewtonWarning: Mesh "
    r"[^\n]*[/\\]base\.dae has a texture but no UVs; texture will be ignored\.\n"
    r"  parse_shapes\(link, visuals, density=0\.0, just_visual=True, visible=not hide_visuals\)\n?"
)
_KIT_ORTHOGRAPHIC_CAMERA_WARNING_RE = (
    r"^Warning: Orthographic camera /OmniverseKit_(?:Front|Top|Right) is not supported; skipping\.\n?"
)
_MUJOCO_SOLVER_LIMIT_OUTPUT_RE = (
    r"^solver iterations limit reached - please increase iterations beyond \d+\n"
    r"To disable the print warning: m\.opt\.warn_overflow &= ~mjw\.OverflowType\.ITERATIONS "
    r"\(or = 0 for all\)\n?"
)
_EXAMPLE_ALLOW_OUTPUT_REGEXES = [
    (PXR_WORK_THREAD_LIMIT_OUTPUT_RE, "stderr"),
    (NEWTON_ASSET_DOWNLOAD_OUTPUT_RE, "stdout"),
]
_OutputRegexSpec = str | tuple[str, str]
_GRAPH_CAPTURE_OUTPUT_RE = INFO_LOG_PREFIX_RE + r"Using graph capture\n?"
_registered_examples: set[str] = set()


def _material_binding_warning_re(prim_root: str) -> str:
    """Match OpenUSD material-binding diagnostics below one prim root."""
    return (
        r"Warning: in BindingsAtPrim at line \d+ of [^\n]*materialBindingAPI\.cpp -- Found material bindings on "
        rf"prim at path \({re.escape(prim_root)}/[^\n]+\) but MaterialBindingAPI is not applied on the prim\n?"
    )


def _robot_policy_info_output_re(
    robot: str,
    asset_dir: str,
    num_dofs: int,
    policy_file: str,
) -> str:
    """Match the deterministic startup summary for one robot policy."""
    return (
        rf"{INFO_LOG_PREFIX_RE}Selected robot: {re.escape(robot)}\n"
        rf"(?:{NEWTON_ASSET_DOWNLOAD_OUTPUT_RE})?"
        rf"{INFO_LOG_PREFIX_RE}Asset directory: [^\n]*[/\\]{re.escape(asset_dir)}\n"
        rf"{INFO_LOG_PREFIX_RE}Loaded config with {num_dofs} DOFs\n"
        rf"{INFO_LOG_PREFIX_RE}Loading policy from: [^\n]*[/\\]{re.escape(policy_file)}\n?"
    )


def _build_command_line_options(test_options: dict[str, Any]) -> list:
    """Helper function to build command-line options from the test options dictionary."""
    additional_options = []

    for key, value in test_options.items():
        if isinstance(value, bool):
            # Default behavior expecting argparse.BooleanOptionalAction support
            additional_options.append(f"--{'no-' if not value else ''}{key.replace('_', '-')}")
        elif isinstance(value, list):
            additional_options.extend([f"--{key.replace('_', '-')}"] + [str(v) for v in value])
        else:
            # Just add --key value
            additional_options.extend(["--" + key.replace("_", "-"), str(value)])

    return additional_options


def _merge_options(base_options: dict[str, Any], device_options: dict[str, Any]) -> dict[str, Any]:
    """Helper function to merge base test options with device-specific test options."""
    merged_options = base_options.copy()

    #  Update options with device-specific dictionary, overwriting existing keys with the more-specific values
    merged_options.update(device_options)
    return merged_options


def _warning_args(allow_deprecation_warnings):
    return [] if allow_deprecation_warnings else newton.tests.unittest_utils.get_strict_warning_args()


def _run_example_subprocess(module, argv, timeout, *, allow_deprecation_warnings=False):
    env = os.environ.copy()
    env.pop("PYTHONWARNINGS", None)
    if wp.config.kernel_cache_dir is not None:
        env["WARP_CACHE_PATH"] = os.path.dirname(wp.config.kernel_cache_dir)
    command = [sys.executable, *_warning_args(allow_deprecation_warnings)]
    if newton.tests.unittest_utils.coverage_enabled:
        with tempfile.NamedTemporaryFile(dir=newton.tests.unittest_utils.coverage_temp_dir, delete=False) as coverage:
            pass
        command.extend(["-m", "coverage", "run", f"--data-file={coverage.name}"])
        if newton.tests.unittest_utils.coverage_branch:
            command.append("--branch")
    command.extend(["-m", module, *argv])
    return subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout, check=False)


def add_example_test(
    cls: type,
    name: str,
    devices: list | None = None,
    test_options: dict[str, Any] | None = None,
    test_options_cpu: dict[str, Any] | None = None,
    test_options_cuda: dict[str, Any] | None = None,
    use_viewer: bool = False,
    test_suffix: str | None = None,
    expect_output_regexes: list[_OutputRegexSpec] | None = None,
    allow_output_regexes: list[_OutputRegexSpec] | None = None,
    *,
    variants: list[dict[str, Any]] | None = None,
):
    """Register an example, optionally sharing a subprocess across argument variants."""
    if variants is None:
        variants = [
            {
                "test_options": test_options or {},
                "test_options_cpu": test_options_cpu or {},
                "test_options_cuda": test_options_cuda or {},
                "expect_output_regexes": expect_output_regexes,
                "allow_output_regexes": allow_output_regexes,
                "test_suffix": test_suffix,
            }
        ]
    if not issubclass(cls, NewtonTestCase) and any(
        variant.get(key) is not None
        for variant in variants
        for key in ("expect_output_regexes", "allow_output_regexes")
    ):
        raise TypeError("Output regex expectations require a NewtonTestCase subclass")
    examples_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    if not os.path.exists(os.path.join(examples_dir, f"{name.replace('.', '/')}.py")):
        raise ValueError(f"Example {name} does not exist")
    _registered_examples.add(name)

    def run(test, device):
        is_cuda = wp.get_device(device).is_cuda
        cases = []
        for variant in variants:
            with test.subTest(variant=variant.get("test_suffix")):
                options = _merge_options(
                    variant.get("test_options", {}),
                    variant.get("test_options_cuda" if is_cuda else "test_options_cpu", {}),
                )
                missing = missing_modules(options.pop("requires", ()))
                if missing:
                    test.skipTest(f"Requires {', '.join(missing)}")
                timeout = options.pop("test_timeout", 600)
                allow_deprecations = options.pop("allow_deprecation_warnings", False)
                argv = ["--device", str(device), "--test", "--quiet"]
                for entry in newton.tests.unittest_utils.warp_config_overrides:
                    argv.extend(["--warp-config", entry])
                stage_path = None
                if use_viewer:
                    argv.extend(["--viewer", "null"])
                    options.pop("viewer", None)
                    options.pop("stage_path", None)
                else:
                    stage_path = (
                        options.pop(
                            "stage_path",
                            os.path.join(
                                os.path.dirname(__file__), f"outputs/{name}_{sanitize_identifier(device)}.usd"
                            ),
                        )
                        if has_module("pxr.Usd")
                        else "None"
                    )
                    if stage_path:
                        argv.extend(["--stage-path", stage_path])
                        with contextlib.suppress(OSError):
                            os.remove(stage_path)
                argv.extend(_build_command_line_options(options))
                cases.append(
                    {
                        "variant": variant,
                        "argv": argv,
                        "stage_path": stage_path,
                        "timeout": timeout,
                        "allow_deprecation_warnings": allow_deprecations,
                    }
                )
        if not cases:
            return

        module = f"newton.examples.{name}"
        if len(cases) == 1:
            case = cases[0]
            results = [
                _run_example_subprocess(
                    module,
                    case["argv"],
                    case["timeout"],
                    allow_deprecation_warnings=case["allow_deprecation_warnings"],
                )
            ]
        else:
            with tempfile.TemporaryDirectory() as directory:
                manifest = os.path.join(directory, "variants.json")
                output = os.path.join(directory, "results.json")
                with open(manifest, "w", encoding="utf-8") as stream:
                    json.dump(
                        {
                            "module": module,
                            "cases": [
                                {"argv": case["argv"], "allow_deprecation_warnings": case["allow_deprecation_warnings"]}
                                for case in cases
                            ],
                        },
                        stream,
                    )
                batch = _run_example_subprocess(
                    "newton.tests.example_batch", [manifest, output], sum(case["timeout"] for case in cases)
                )
                _check_example_result(test, batch, is_cuda=is_cuda)
                with open(output, encoding="utf-8") as stream:
                    results = [
                        subprocess.CompletedProcess(
                            args=[
                                sys.executable,
                                *_warning_args(case["allow_deprecation_warnings"]),
                                "-m",
                                module,
                                *case["argv"],
                            ],
                            **result,
                        )
                        for case, result in zip(cases, json.load(stream), strict=True)
                    ]

        for case, result in zip(cases, results, strict=True):
            with test.subTest(variant=case["variant"].get("test_suffix")):
                _check_example_result(test, result, is_cuda=is_cuda, variant=case["variant"])
                if case["stage_path"] and case["stage_path"] != "None":
                    with contextlib.suppress(OSError):
                        os.remove(case["stage_path"])

    test_name = f"test_{name}_{test_suffix}" if test_suffix else f"test_{name}"
    add_function_test(cls, test_name, run, devices=devices, check_output=False)


def _check_example_result(test, result, *, is_cuda, variant=None):
    test.assertEqual(
        result.returncode,
        0,
        f"Example failed. Reproduce with:\n{shlex.join(result.args)}\n\n{result.stdout}\n{result.stderr}",
    )
    if not isinstance(test, NewtonTestCase):
        if result.stderr:
            print(result.stderr)
        return
    variant = variant or {}
    output = newton.tests.unittest_utils._OutputCapture()
    _register_output_regexes(output, variant.get("expect_output_regexes"), required=True)
    _register_example_allow_output_regexes(output, is_cuda=is_cuda)
    _register_output_regexes(output, variant.get("allow_output_regexes"), required=False)
    output.record("stdout", result.stdout)
    output.record("stderr", result.stderr)
    failure = output._check_output()
    if failure:
        test.fail(failure)


def _register_output_regexes(output, regexes: list[_OutputRegexSpec] | None, *, required: bool):
    for regex_spec in regexes or ():
        regex, stream = regex_spec if isinstance(regex_spec, tuple) else (regex_spec, "any")
        output.add_pattern(regex, stream=stream, required=required)


def _register_example_allow_output_regexes(output, *, is_cuda: bool) -> None:
    _register_output_regexes(output, _EXAMPLE_ALLOW_OUTPUT_REGEXES, required=False)
    if not is_cuda:
        output.add_pattern(_WARP_CUDA_UNAVAILABLE_OUTPUT_RE, stream="stderr", required=False)
        output.add_pattern(_MUJOCO_WARP_SENSOR_CONSTANT_CONVERSION_WARNING_RE, stream="stderr", required=False)


def add_example_batch(cls: type, name: str, variants: list[dict[str, Any]]):
    """Share a subprocess across an example's variants on each device."""
    devices = {str(device): device for variant in variants for device in variant["devices"]}
    if not devices:
        add_example_test(cls, name, devices=[], use_viewer=True, test_suffix="batch", variants=variants)
    for device in devices.values():
        selected = [variant for variant in variants if str(device) in map(str, variant["devices"])]
        suffix = selected[0].get("test_suffix") if len(selected) == 1 else "batch"
        add_example_test(cls, name, devices=[device], use_viewer=True, test_suffix=suffix, variants=selected)


class TestExampleOutputRegexes(unittest.TestCase):
    def test_robot_policy_info_output_allows_asset_download(self):
        """Allow a cold-cache asset download inside the startup summary."""
        output = (
            "Selected robot: g1_29dof\n"
            f"Cloning https://github.com/newton-physics/newton-assets.git (ref: {'0' * 40})...\n"
            "Successfully downloaded folder to: /tmp/newton-assets/unitree_g1\n"
            "Asset directory: /tmp/newton-assets/unitree_g1\n"
            "Loaded config with 43 DOFs\n"
            "Loading policy from: /tmp/newton-assets/unitree_g1/mjw_g1_29DOF.onnx\n"
        )

        self.assertIsNotNone(
            re.fullmatch(
                _robot_policy_info_output_re("g1_29dof", "unitree_g1", 43, "mjw_g1_29DOF.onnx"),
                output,
            )
        )

    def _run_example_with_stderr(self, stderr: str, allowed_prefix: str) -> unittest.TestResult:
        process_result = subprocess.CompletedProcess(
            args=[sys.executable, "-m", "newton.examples.basic.example_basic_pendulum"],
            returncode=0,
            stdout="",
            stderr=stderr,
        )

        class ExampleWithAllowedDeprecation(NewtonTestCase):
            pass

        add_example_test(
            ExampleWithAllowedDeprecation,
            name="basic.example_basic_pendulum",
            use_viewer=True,
        )

        with (
            mock.patch.object(subprocess, "run", return_value=process_result),
            mock.patch.object(newton.tests.unittest_utils, "strict_warnings", True),
            mock.patch.object(
                newton.tests.unittest_utils,
                "allowed_deprecation_warnings",
                (allowed_prefix,),
            ),
        ):
            result = unittest.TestResult()
            unittest.defaultTestLoader.loadTestsFromTestCase(ExampleWithAllowedDeprecation).run(result)

        return result

    def test_allowlisted_deprecation_from_example_subprocess_is_allowed(self):
        """Allow an acknowledged deprecation emitted by an example subprocess."""
        allowed_prefix = "dependency.old_api is deprecated"
        allowed_message = f"{allowed_prefix}; use dependency.new_api instead"
        stderr = (
            f"{__file__}:1: DeprecationWarning: {allowed_message}\n"
            "  # SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers\n"
        )
        output = io.StringIO()

        with contextlib.redirect_stderr(output):
            result = self._run_example_with_stderr(stderr, allowed_prefix)

        self.assertTrue(result.wasSuccessful(), result.failures)
        self.assertEqual(output.getvalue(), stderr)

    def test_allowlisted_warp_deprecation_from_example_subprocess_is_allowed(self):
        """Allow an acknowledged deprecation emitted in Warp's log format."""
        allowed_prefix = "dependency.old_api is deprecated"
        stderr = f"Warp DeprecationWarning: {allowed_prefix}; use dependency.new_api instead\n"
        output = io.StringIO()

        with contextlib.redirect_stderr(output):
            result = self._run_example_with_stderr(stderr, allowed_prefix)

        self.assertTrue(result.wasSuccessful(), result.failures)
        self.assertEqual(output.getvalue(), stderr)

    def test_mujoco_warp_sensor_compile_warning_is_allowed_on_cpu(self):
        """Allow the CPU compiler's warning about mujoco-warp's sensor constant, and only on CPU."""
        source = "/cache/1.19.0/wp_mujoco_warp._src.sensor_018a8d0_p1_t2/wp_mujoco_warp._src.sensor_018a8d0.cpp"
        stderr = "".join(
            f"{source}:{line}:29: warning: implicit conversion from 'long' to 'const wp::int32' "
            "(aka 'const int') changes value from 2147483648 to -2147483648 [-Wconstant-conversion]\n"
            f" {line} |     const wp::int32 var_0 = 2147483648;\n"
            "       |                     ~~~~~   ^~~~~~~~~~\n"
            for line in (9985, 9992)
        )
        stderr += "2 warnings generated.\n"
        for is_cuda, allowed in ((False, True), (True, False)):
            with self.subTest(is_cuda=is_cuda):
                output = newton.tests.unittest_utils._OutputCapture()
                _register_example_allow_output_regexes(output, is_cuda=is_cuda)
                output.record("stderr", stderr)
                self.assertEqual(output._check_output() is None, allowed)

    def test_allowlisted_deprecation_does_not_hide_other_example_stderr(self):
        """Reject unrelated stderr following an acknowledged deprecation."""
        allowed_prefix = "dependency.old_api is deprecated"
        stderr = (
            f"{__file__}:1: DeprecationWarning: {allowed_prefix}; use dependency.new_api instead\n"
            "  # SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers\n"
            "unexpected stderr\n"
        )

        result = self._run_example_with_stderr(stderr, allowed_prefix)

        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.failures), 1)
        self.assertIn("Unexpected stderr:\nunexpected stderr", result.failures[0][1])
        self.assertNotIn(allowed_prefix, result.failures[0][1])

    def test_unlisted_example_deprecations_remain_failures(self):
        """Reject a deprecation record whose message does not match the allowlist."""
        stderr = "<string>:1: DeprecationWarning: unexpected deprecation\n"
        result = self._run_example_with_stderr(stderr, "dependency.old_api is deprecated")

        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.failures), 1)
        self.assertIn(f"Unexpected stderr:\n{stderr.rstrip()}", result.failures[0][1])

    def test_warp_cuda_unavailable_output_is_registered_only_for_cpu(self):
        """Register CUDA driver initialization diagnostics only for CPU examples."""
        cpu_test = create_autospec(newton.tests.unittest_utils._OutputCapture, instance=True)
        cuda_test = create_autospec(newton.tests.unittest_utils._OutputCapture, instance=True)

        _register_example_allow_output_regexes(cpu_test, is_cuda=False)
        _register_example_allow_output_regexes(cuda_test, is_cuda=True)

        warp_cuda_call = call(_WARP_CUDA_UNAVAILABLE_OUTPUT_RE, stream="stderr", required=False)
        self.assertIn(warp_cuda_call, cpu_test.add_pattern.call_args_list)
        self.assertNotIn(warp_cuda_call, cuda_test.add_pattern.call_args_list)

    def test_warp_cuda_unavailable_output_is_allowed(self):
        """Allow CUDA driver initialization diagnostics emitted on CPU-only systems."""
        outputs = (
            "Warp CUDA warning: Could not find or load the NVIDIA CUDA driver. GPU execution will not be available.\n",
            "Warp CUDA error 100: no CUDA-capable device is detected "
            "(in function init_cuda_driver, /builds/omniverse/warp/warp/native/cuda_util.cpp:319)\n",
            "Warp CUDA error 999: unknown error "
            "(in function init_cuda_driver, /builds/omniverse/warp/warp/native/cuda_util.cpp:333)\n",
        )

        for output in outputs:
            with self.subTest(output=output):
                unmatched_output = re.sub(_WARP_CUDA_UNAVAILABLE_OUTPUT_RE, "", output, flags=re.MULTILINE)
                self.assertEqual(unmatched_output, "")

    def test_warp_cuda_non_initialization_output_is_not_allowed(self):
        """Keep CUDA diagnostics outside driver initialization visible to tests."""
        output = (
            "Warp CUDA error 999: unknown error "
            "(in function wp_cuda_graphics_register_gl_buffer, /builds/omniverse/warp/warp/native/warp.cu:4419)\n"
        )

        unmatched_output = re.sub(_WARP_CUDA_UNAVAILABLE_OUTPUT_RE, "", output, flags=re.MULTILINE)

        self.assertEqual(unmatched_output, output)

    def test_basic_plotting_output_does_not_consume_trailing_output(self):
        unexpected_output = "unexpected output\n"
        output = (
            "Simulation diagnostics summary (3 steps):\n"
            "  Iterations (max):   mean=1.0, peak=2\n"
            "  Kinetic E [J]:    final=2.0\n"
            "  Potential E [J]:  final=3.0\n"
            "  Constraints:        mean=4.0, peak=5.0\n" + unexpected_output
        )

        unmatched_output = re.sub(_BASIC_PLOTTING_OUTPUT_RE, "", output, flags=re.MULTILINE)

        self.assertEqual(unmatched_output, unexpected_output)

    def test_asset_download_output_is_allowed_in_both_console_formats(self):
        """Allow asset download log records in the plain and rich console formats."""
        lines = (
            "New version of newton-assets found (cached: 0123abcd, latest: 4567cdef). Refreshing...",
            f"Cloning https://github.com/newton-physics/newton-assets.git (ref: {'a' * 40})...",
            "Successfully downloaded folder to: /cache/newton-assets",
        )
        rich_prefix = "[2026-11-02 10:15:42,108][download_assets.py:423][INFO]: "

        for prefix in ("", rich_prefix):
            with self.subTest(prefix=prefix):
                output = "".join(prefix + line + "\n" for line in lines)
                unmatched_output = re.sub(NEWTON_ASSET_DOWNLOAD_OUTPUT_RE, "", output, flags=re.MULTILINE)
                self.assertEqual(unmatched_output, "")

        output = "".join("[unexpected][fields][INFO]: " + line + "\n" for line in lines)
        unmatched_output = re.sub(NEWTON_ASSET_DOWNLOAD_OUTPUT_RE, "", output, flags=re.MULTILINE)
        self.assertNotEqual(unmatched_output, "")


cuda_test_devices = get_selected_cuda_test_devices(mode="basic")  # Don't test on multiple GPUs to save time
# CPU CI runs the CPU example variants, so hosts with a GPU run examples on CUDA only. Set
# NEWTON_TEST_CPU_EXAMPLES=1 (or CUDA_VISIBLE_DEVICES=) to run the CPU variants on a GPU host.
if cuda_test_devices and os.environ.get("NEWTON_TEST_CPU_EXAMPLES") != "1":
    test_devices = cuda_test_devices
else:
    test_devices = get_test_devices(mode="basic")


class TestBasicExamples(NewtonTestCase):
    pass


def add_basic_example_test(**kwargs):
    add_example_test(TestBasicExamples, **kwargs)


add_basic_example_test(name="basic.example_basic_pendulum", devices=test_devices, use_viewer=True)
add_basic_example_test(
    name="basic.example_basic_pendulum",
    devices=cuda_test_devices,
    test_options={"solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
    allow_output_regexes=[(_KAMINO_NON_FLOATING_ROOT_WARNING_RE, "stderr")],
)

add_basic_example_test(
    name="basic.example_recording",
    devices=test_devices,
    use_viewer=True,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 120, "world-count": 8},
)

add_example_batch(
    TestBasicExamples,
    name="basic.example_basic_urdf",
    variants=[
        {
            "devices": test_devices,
            "test_options": {"num-frames": 200},
            "test_options_cpu": {"world_count": 16},
            "test_options_cuda": {"world_count": 64},
            "test_suffix": "xpbd",
        },
        {
            "devices": test_devices,
            "test_options": {"num-frames": 200, "solver": "vbd"},
            "test_options_cpu": {"world_count": 16},
            "test_options_cuda": {"world_count": 64},
            "test_suffix": "vbd",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"num-frames": 200, "solver": "kamino", "world-count": 4},
            "test_suffix": "kamino",
        },
        {
            "devices": test_devices,
            "test_options": {"num-frames": 200, "solver": "style3d", "world-count": 4},
            "test_suffix": "style3d",
        },
    ],
)

add_basic_example_test(
    name="basic.example_basic_viewer", devices=test_devices, use_viewer=True, test_options={"requires": ("pxr.Usd",)}
)

add_example_batch(
    TestBasicExamples,
    name="basic.example_basic_joints",
    variants=[
        {"devices": test_devices, "test_suffix": "xpbd"},
        {"devices": test_devices, "test_options": {"solver": "vbd"}, "test_suffix": "vbd"},
        {
            "devices": cuda_test_devices,
            "test_options": {"solver": "kamino"},
            "test_suffix": "kamino",
            "allow_output_regexes": [(_KAMINO_NON_FLOATING_ROOT_WARNING_RE, "stderr")],
        },
        {
            "devices": test_devices,
            "test_options": {"solver": "style3d"},
            "test_suffix": "style3d",
        },
    ],
)

add_example_batch(
    TestBasicExamples,
    name="basic.example_basic_mimic_joint",
    variants=[
        {
            "devices": test_devices,
            "test_options": {
                "num-frames": 120,
                "solver": solver,
                "requires": MUJOCO_MODULES if solver == "mujoco" else (),
            },
            "test_suffix": solver,
        }
        for solver in ("featherstone", "semi_implicit", "xpbd", "mujoco", "vbd")
    ],
)

add_example_batch(
    TestBasicExamples,
    name="basic.example_basic_shapes",
    variants=[
        {
            "devices": test_devices,
            "test_options": {"requires": ("pxr.Usd",), "num-frames": 150, "solver": "xpbd"},
            "test_suffix": "xpbd",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"requires": ("pxr.Usd",), "num-frames": 150, "solver": "kamino"},
            "test_suffix": "kamino",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
        {
            "devices": test_devices,
            "test_options": {"requires": ("pxr.Usd",), "num-frames": 150, "solver": "vbd"},
            "test_suffix": "vbd",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
        {
            "devices": test_devices,
            "test_options": {"requires": ("pxr.Usd",), "num-frames": 150, "solver": "style3d"},
            "test_suffix": "style3d",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
    ],
)

add_basic_example_test(
    name="basic.example_basic_heightfield",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 120, "solver": "kamino"},
    test_suffix="kamino",
)

add_basic_example_test(
    name="basic.example_basic_heightfield",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 120, "solver": "style3d"},
    test_suffix="style3d",
)

add_basic_example_test(
    name="basic.example_basic_conveyor",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 100},
    allow_output_regexes=[(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
)
add_basic_example_test(
    name="basic.example_basic_conveyor",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 100, "solver": "kamino"},
    test_suffix="kamino",
    allow_output_regexes=[(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
)
add_basic_example_test(
    name="basic.example_basic_conveyor",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 100, "solver": "style3d"},
    test_suffix="style3d",
    allow_output_regexes=[(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
)
add_example_batch(
    TestBasicExamples,
    name="basic.example_basic_conveyor_forces",
    variants=[
        {
            "devices": test_devices,
            "test_options": {"num-frames": 600, "solver": "xpbd"},
            "test_options_cpu": {"num-frames": 100},
            "test_suffix": "xpbd",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"num-frames": 600, "solver": "vbd"},
            "test_suffix": "vbd",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"num-frames": 600, "solver": "mujoco", "requires": MUJOCO_MODULES},
            "test_suffix": "mujoco",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"num-frames": 600, "solver": "kamino"},
            "test_suffix": "kamino",
            "allow_output_regexes": [(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
        },
    ],
)
add_example_batch(
    TestBasicExamples,
    name="basic.example_basic_dzhanibekov",
    variants=[
        {"devices": test_devices, "test_options": {"num-frames": 230, "solver": "vbd"}, "test_suffix": "vbd"},
        {"devices": test_devices, "test_options": {"num-frames": 230, "solver": "xpbd"}, "test_suffix": "xpbd"},
        {
            "devices": test_devices,
            "test_options": {"num-frames": 230, "solver": "mujoco", "requires": MUJOCO_MODULES},
            "test_suffix": "mujoco",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"num-frames": 230, "solver": "kamino"},
            "test_suffix": "kamino",
        },
        {
            "devices": test_devices,
            "test_options": {"num-frames": 230, "solver": "style3d"},
            "test_suffix": "style3d",
        },
    ],
)

add_basic_example_test(
    name="basic.example_basic_multi_solver_overlay",
    devices=test_devices,
    use_viewer=True,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 50},
    allow_output_regexes=[(_KAMINO_NON_FLOATING_ROOT_WARNING_RE, "stderr")],
)


class TestCableExamples(NewtonTestCase):
    pass


add_example_test(
    TestCableExamples,
    name="cable.example_cable_twist",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 20},
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_twist",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 20, "solver": "kamino"},
    test_suffix="kamino",
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_y_junction",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 20},
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_y_junction",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 20, "solver": "kamino"},
    test_suffix="kamino",
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_y_junction",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 20, "solver": "kamino", "kamino-backend": "scc"},
    test_suffix="kamino_scc",
)
add_example_batch(
    TestCableExamples,
    name="cable.example_cable_bundle_hysteresis",
    variants=[
        {"devices": test_devices, "test_options": {"num-frames": 20}},
        {
            "devices": test_devices,
            "test_options": {"num-frames": 150, "eps-max": 2.0, "tau": 0.1},
            "test_suffix": "dahl_retention",
        },
        {
            "devices": test_devices,
            "test_options": {"num-frames": 150, "no-dahl": True},
            "test_suffix": "no_dahl_recovery",
        },
    ],
)
add_example_test(
    TestCableExamples,
    name="vbd.example_cable_viscoelastic_release",
    devices=test_devices,
    use_viewer=True,
    variants=[
        {
            "test_suffix": name,
            # 0.07 s lies on the substep grid and leaves exactly 0.2 s to measure.
            "test_options": {"num-frames": 54, "release-time": 0.07, **options},
            "expect_output_regexes": [
                (
                    INFO_LOG_PREFIX_RE
                    + r"Peak tip drop over 0\.20 s: equilibrium [\d.]+ mm, relaxing [\d.]+ mm, instantaneous [\d.]+ mm\. "
                    + rf"{criterion}:[^\n]*\n?",
                    "stdout",
                )
            ],
        }
        for name, criterion, options in (
            ("reference", "Reference motion", {}),
            ("fast_limit", "Fast relaxation", {"visco-tau": [1e-8, 1e-8]}),
        )
    ],
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_cross_slide_table",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 540},
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_initial_rest_pose",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 120},
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_initial_rest_pose",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 120, "solver": "kamino"},
    test_suffix="kamino",
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_initial_rest_pose",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 120, "solver": "kamino", "kamino-backend": "padmm"},
    test_suffix="kamino_padmm",
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_pile",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 20},
)
add_example_test(
    TestCableExamples,
    name="cable.example_cable_plectoneme",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"num-frames": 20},
)


class TestTendonExamples(unittest.TestCase):
    """Exercise the experimental massless tendon examples."""


add_example_test(
    TestTendonExamples,
    name="tendon.example_tendon_arm",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 360},  # Reach the firm press after the light press at 4.5 s.
)
add_example_test(
    TestTendonExamples,
    name="tendon.example_tendon_pulley",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 30},
)
add_example_test(
    TestTendonExamples,
    name="tendon.example_tendon_pinhole",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 30},
)
add_example_test(
    TestTendonExamples,
    name="tendon.example_tendon_capstan_friction",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 45},
)
add_example_test(
    TestTendonExamples,
    name="tendon.example_tendon_mujoco_switch",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 210},
)
add_example_test(
    TestTendonExamples,
    name="tendon.example_tendon_3d_routing",
    devices=test_devices,
    use_viewer=True,
    test_options={"num-frames": 120},
)


class TestClothExamples(unittest.TestCase):
    def test_cloth_hanging_width_and_height_mapping(self):
        """Verify the cloth_hanging grid spans the requested width across the pinned edge and height along the cloth."""
        from newton.examples.cloth.example_cloth_hanging import Example  # noqa: PLC0415

        args = SimpleNamespace(solver="vbd", width=12, height=24)
        with wp.ScopedDevice("cpu"):
            example = Example(ViewerNull(num_frames=0), args)
            positions = example.state_0.particle_q.numpy()
        span_x = positions[:, 0].max() - positions[:, 0].min()
        span_y = positions[:, 1].max() - positions[:, 1].min()
        np.testing.assert_allclose(span_x / span_y, args.width / args.height, rtol=1.0e-5)
        np.testing.assert_allclose(span_x / args.width, span_y / args.height, rtol=1.0e-5)

    def test_cloth_hanging_default_cloth_reaches_the_ground(self):
        """Verify the default cloth_hanging cloth hangs low enough to reach the ground plane."""
        from newton.examples.cloth.example_cloth_hanging import Example  # noqa: PLC0415

        args = Example.create_parser().parse_args([])

        with wp.ScopedDevice("cpu"):
            example = Example(ViewerNull(num_frames=0), args)
            positions = example.state_0.particle_q.numpy()
            flags = example.model.particle_flags.numpy()
            shape_type = example.model.shape_type.numpy()
            shape_transform = example.model.shape_transform.numpy()

        ground = shape_transform[shape_type == int(newton.GeoType.PLANE)]
        self.assertGreater(len(ground), 0, "the example is expected to add a ground plane")
        ground_normal = wp.quat_rotate(wp.quat(*ground[0, 3:7]), wp.vec3(0.0, 0.0, 1.0))
        self.assertAlmostEqual(float(ground_normal[2]), 1.0, places=6, msg="the ground plane is expected to face up")
        ground_z = float(ground[:, 2].min())

        pinned = positions[(flags & int(newton.ParticleFlags.ACTIVE)) == 0]
        self.assertGreater(len(pinned), 0, "the example is expected to pin one edge of the cloth")
        center = pinned.mean(axis=0)
        edge = pinned - center
        along = edge[np.argmax(np.linalg.norm(edge, axis=1))]
        across = np.cross(along / np.linalg.norm(along), (0.0, 0.0, 1.0))
        free_length = float(np.max(np.abs((positions - center) @ across)))
        pinned_height = float(pinned[:, 2].max())
        self.assertLessEqual(
            pinned_height - free_length,
            ground_z,
            "the cloth cannot reach the ground plane",
        )


add_example_test(
    TestClothExamples,
    name="cloth.example_cloth_bending",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 400},
    use_viewer=True,
)
add_example_batch(
    TestClothExamples,
    name="cloth.example_cloth_hanging",
    variants=[
        {
            "devices": test_devices,
            "test_options": {},
            "test_options_cpu": {"width": 32, "height": 16, "num-frames": 10},
            "test_suffix": "vbd",
        },
        {
            "devices": test_devices,
            "test_options": {"solver": "style3d"},
            "test_options_cpu": {"width": 32, "height": 16, "num-frames": 10},
            "test_suffix": "style3d",
        },
    ],
)
add_example_test(
    TestClothExamples,
    name="cloth.example_cloth_style3d",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",)},
    test_options_cuda={"num-frames": 32},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="cloth.example_cloth_h1",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",)},
    test_options_cuda={"num-frames": 32},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="cloth.example_cloth_franka",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "trimesh", "collada"), "num-frames": 50},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="cloth.example_cloth_twist",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 100},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="cloth.example_cloth_rollers",
    devices=cuda_test_devices,
    test_options={"num-frames": 200},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="vbd.example_cloth_stiff_material_hanging",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 360},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="vbd.example_cloth_stiff_material_stretch",
    devices=cuda_test_devices,
    test_options={"num-frames": 360},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="vbd.example_vbd_gripper_soft_triangle",
    devices=cuda_test_devices,
    test_options={"num-frames": 360},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="vbd.example_vbd_gripper_soft_grid",
    devices=cuda_test_devices,
    test_options={"num-frames": 360},
    use_viewer=True,
)
add_example_test(
    TestClothExamples,
    name="vbd.example_vbd_gripper_soft_grid",
    devices=cuda_test_devices,
    test_options={"num-frames": 360, "finger-mesh": True},
    use_viewer=True,
    test_suffix="finger_mesh",
)


class TestRobotExamples(NewtonTestCase):
    pass


class TestRobotExampleBehavior(unittest.TestCase):
    def test_style3d_rejects_mujoco_contacts(self):
        """Reject incompatible contacts before building a model or downloading assets."""
        for robot in ("anymal_d", "g1", "h1"):
            with self.subTest(robot=robot), mock.patch.object(newton, "ModelBuilder", side_effect=AssertionError):
                module = importlib.import_module(f"newton.examples.robot.example_robot_{robot}")
                args = module.Example.create_parser().parse_args(["--solver", "style3d", "--use-mujoco-contacts"])
                with self.assertRaisesRegex(ValueError, "--use-mujoco-contacts requires --solver mujoco"):
                    module.Example(None, args)

    def test_g1_kamino_velocity_validation(self):
        """Reject moving bodies even when Warp extracts a lambda from source."""
        from newton.examples.robot.example_robot_g1 import Example  # noqa: PLC0415

        example = Example.__new__(Example)
        example.solver_type = "kamino"
        example.model = SimpleNamespace(body_count=1, body_label=["moving_body"])
        example.state_0 = SimpleNamespace(
            body_q=wp.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]], dtype=wp.transform, device="cpu"),
            body_qd=wp.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.2]], dtype=wp.spatial_vector, device="cpu"),
        )
        with self.assertRaisesRegex(ValueError, "all body velocities are small"):
            example.test_final()
        example.state_0.body_qd.zero_()
        example.test_final()


@requires("pxr.Usd")
def _test_robot_cartpole_capture_matches_eager(test, device):
    args = SimpleNamespace(world_count=1, solver="kamino")
    with wp.ScopedDevice(device):
        with patch.object(RobotCartpoleExample, "capture", lambda example: setattr(example, "graph", None)):
            eager = RobotCartpoleExample(ViewerNull(num_frames=2), args)
        eager_frames = []
        for _ in range(2):
            eager.step()
            eager_frames.append((eager.state_0.body_q.numpy(), eager.state_0.body_qd.numpy()))

        captured = RobotCartpoleExample(ViewerNull(num_frames=2), args)
        for frame, (eager_q, eager_qd) in enumerate(eager_frames):
            captured.step()
            wp.synchronize_device(device)
            np.testing.assert_allclose(
                captured.state_0.body_q.numpy(),
                eager_q,
                rtol=1.0e-5,
                atol=1.0e-6,
                err_msg=f"body positions differ after frame {frame}",
            )
            np.testing.assert_allclose(
                captured.state_0.body_qd.numpy(),
                eager_qd,
                rtol=1.0e-5,
                atol=1.0e-6,
                err_msg=f"body velocities differ after frame {frame}",
            )


add_function_test(
    TestRobotExampleBehavior,
    "test_robot_cartpole_capture_matches_eager",
    _test_robot_cartpole_capture_matches_eager,
    devices=cuda_test_devices,
    check_output=False,
)


add_example_test(
    TestRobotExamples,
    name="robot.example_robot_cartpole",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 100},
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_anymal_c_walk",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "onnx", "warp_nn", "trimesh", "collada", *MUJOCO_MODULES), "num-frames": 500},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_anymal_c_walk",
    devices=cuda_test_devices,
    test_options={
        "requires": ("pxr.Usd", "git", "onnx", "warp_nn", "trimesh", "collada"),
        "num-frames": 500,
        "solver": "style3d",
    },
    use_viewer=True,
    test_suffix="style3d",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_anymal_d",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 500},
    test_options_cpu={"num-frames": 10},
    allow_output_regexes=[(_material_binding_warning_re("/anymal"), "stderr")],
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_anymal_d",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 500, "world-count": 1, "solver": "kamino"},
    allow_output_regexes=[(_material_binding_warning_re("/anymal"), "stderr")],
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_anymal_d",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "git"), "num-frames": 100, "world-count": 1, "solver": "style3d"},
    allow_output_regexes=[(_material_binding_warning_re("/anymal"), "stderr")],
    use_viewer=True,
    test_suffix="style3d",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_g1",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 500},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_g1",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "git"), "num-frames": 500, "world-count": 4, "solver": "style3d"},
    use_viewer=True,
    test_suffix="style3d",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_g1",
    devices=cuda_test_devices,
    use_viewer=True,
    test_suffix="kamino",
    variants=[
        {
            "test_suffix": f"kamino_{backend}_{ordering or 'default'}",
            "test_options": {
                "requires": ("pxr.Usd",),
                "num-frames": 500,
                "world-count": 4,
                "solver": "kamino",
                "bilateral-solver-type": backend,
                **({"ldl-ordering": ordering} if ordering else {}),
            },
        }
        for backend, ordering in (("LLTBRCM", None), ("LDL", "meca"))
    ],
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_h1",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 500},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_h1",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "git"), "num-frames": 500, "world-count": 4, "solver": "style3d"},
    use_viewer=True,
    test_suffix="style3d",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_h1",
    devices=cuda_test_devices,
    use_viewer=True,
    test_suffix="kamino",
    variants=[
        {
            "test_suffix": f"kamino_{backend}_{ordering or 'default'}",
            "test_options": {
                "requires": ("pxr.Usd",),
                "num-frames": 500,
                "world-count": 4,
                "solver": "kamino",
                "bilateral-solver-type": backend,
                **({"ldl-ordering": ordering} if ordering else {}),
            },
        }
        for backend, ordering in (("LLTBRCM", None), ("LDL", "rcm"))
    ],
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_omniwheel",
    devices=cuda_test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 500},
    allow_output_regexes=[(_MUJOCO_SOLVER_LIMIT_OUTPUT_RE, "stdout")],
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_asroballet",
    devices=cuda_test_devices,
    test_options={"requires": ("onnx", "warp_nn", *MUJOCO_MODULES), "num-frames": 500},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_asroballet",
    devices=cuda_test_devices,
    test_options={"requires": ("scipy", *MUJOCO_MODULES), "controller": "lqr", "num-frames": 500},
    use_viewer=True,
    test_suffix="LQR",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_ur10",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 500},
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_ur10",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 100, "world-count": 2, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_allegro_hand",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 500, "world-count": 18},
    allow_output_regexes=[
        (_material_binding_warning_re("/World/envs/env_0/object/DexCube"), "stderr"),
        (_KIT_ORTHOGRAPHIC_CAMERA_WARNING_RE, "stderr"),
    ],
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_allegro_hand",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 500, "world-count": 2, "solver": "kamino"},
    allow_output_regexes=[
        (_material_binding_warning_re("/World/envs/env_0/object/DexCube"), "stderr"),
        (_KIT_ORTHOGRAPHIC_CAMERA_WARNING_RE, "stderr"),
    ],
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_panda_hydro",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "trimesh", "collada", *MUJOCO_MODULES), "num-frames": 720},
    allow_output_regexes=[(_MUJOCO_SOLVER_LIMIT_OUTPUT_RE, "stdout")],
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_panda_hydro",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "git", "trimesh", "collada"), "num-frames": 720, "solver": "style3d"},
    use_viewer=True,
    test_suffix="style3d",
)

_TASKS_UNAVAILABLE_WARNING_RE = (
    r"(?m)^Warning: --tasks [a-z-]+ is unavailable: Warp [^\n]* has no task groups\. "
    r"Capturing the frame as a chain\.\n?"
)


class TestRobotActuatorNetworkExamples(NewtonTestCase):
    pass


add_example_batch(
    TestRobotActuatorNetworkExamples,
    name="robot.example_robot_actuator_networks",
    variants=[
        {
            "devices": test_devices,
            "test_options": {"requires": ("onnx", "warp_nn"), "num-frames": 200, "world-count": 4},
            "test_suffix": "limbs",
            # Released Warp versions have no task groups: the example says so and captures the frame as a chain.
            "allow_output_regexes": [(_TASKS_UNAVAILABLE_WARNING_RE, "stderr")],
        },
        {
            "devices": test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn"),
                "num-frames": 200,
                "world-count": 4,
                "structure": "coordination",
            },
            "test_suffix": "coordination",
            # Released Warp versions have no task groups: the example says so and captures the frame as a chain.
            "allow_output_regexes": [(_TASKS_UNAVAILABLE_WARNING_RE, "stderr")],
        },
        {
            "devices": test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn"),
                "num-frames": 200,
                "world-count": 4,
                "structure": "coordination",
                "tasks": "fork-join",
            },
            "test_suffix": "coordination_fork_join",
            # Released Warp versions have no task groups: the example says so and captures the frame as a chain.
            "allow_output_regexes": [(_TASKS_UNAVAILABLE_WARNING_RE, "stderr")],
        },
        {
            "devices": test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn"),
                "num-frames": 200,
                "world-count": 4,
                "structure": "coordination",
                "tasks": "none",
            },
            "test_suffix": "coordination_chain",
        },
    ],
)


class TestRobotPolicyExamples(NewtonTestCase):
    pass


add_example_batch(
    TestRobotPolicyExamples,
    name="robot.example_robot_policy",
    variants=[
        {
            "devices": cuda_test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES),
                "num-frames": 500,
                "robot": "g1_29dof",
            },
            "test_options_cpu": {"num-frames": 10},
            "expect_output_regexes": [
                (_robot_policy_info_output_re("g1_29dof", "unitree_g1", 43, "mjw_g1_29DOF.onnx"), "stdout")
            ],
            "allow_output_regexes": [(_GRAPH_CAPTURE_OUTPUT_RE, "stdout")],
            "test_suffix": "G1_29dof",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn", "pxr.Usd", "git"),
                "num-frames": 100,
                "solver": "style3d",
            },
            "expect_output_regexes": [
                (_robot_policy_info_output_re("g1_29dof", "unitree_g1", 43, "mjw_g1_29DOF.onnx"), "stdout")
            ],
            "allow_output_regexes": [(_GRAPH_CAPTURE_OUTPUT_RE, "stdout")],
            "test_suffix": "G1_29dof_style3d",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES),
                "num-frames": 500,
                "robot": "g1_23dof",
            },
            "expect_output_regexes": [
                (_robot_policy_info_output_re("g1_23dof", "unitree_g1", 37, "mjw_g1_23DOF.onnx"), "stdout")
            ],
            "allow_output_regexes": [
                (_GRAPH_CAPTURE_OUTPUT_RE, "stdout"),
                (_material_binding_warning_re("/g1"), "stderr"),
            ],
            "test_suffix": "G1_23dof",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES),
                "num-frames": 500,
                "robot": "g1_23dof",
                "physx": True,
            },
            "expect_output_regexes": [
                (_robot_policy_info_output_re("g1_23dof", "unitree_g1", 37, "physx_g1_23DOF.onnx"), "stdout")
            ],
            "allow_output_regexes": [
                (_GRAPH_CAPTURE_OUTPUT_RE, "stdout"),
                (_material_binding_warning_re("/g1"), "stderr"),
            ],
            "test_suffix": "G1_23dof_Physx",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES),
                "num-frames": 500,
                "robot": "anymal",
            },
            "expect_output_regexes": [
                (_robot_policy_info_output_re("anymal", "anybotics_anymal_c", 12, "mjw_anymal.onnx"), "stdout")
            ],
            "allow_output_regexes": [
                (_GRAPH_CAPTURE_OUTPUT_RE, "stdout"),
                (_material_binding_warning_re("/anymal"), "stderr"),
            ],
            "test_suffix": "Anymal",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {
                "requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES),
                "num-frames": 500,
                "robot": "anymal",
                "physx": True,
            },
            "expect_output_regexes": [
                (_robot_policy_info_output_re("anymal", "anybotics_anymal_c", 12, "physx_anymal.onnx"), "stdout")
            ],
            "allow_output_regexes": [
                (_GRAPH_CAPTURE_OUTPUT_RE, "stdout"),
                (_material_binding_warning_re("/anymal"), "stderr"),
            ],
            "test_suffix": "Anymal_Physx",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES)},
            "test_options_cuda": {"num-frames": 500, "robot": "go2"},
            "expect_output_regexes": [
                (_robot_policy_info_output_re("go2", "unitree_go2", 12, "mjw_go2.onnx"), "stdout")
            ],
            "allow_output_regexes": [
                (_GRAPH_CAPTURE_OUTPUT_RE, "stdout"),
                (_material_binding_warning_re("/go2_description"), "stderr"),
            ],
            "test_suffix": "Go2",
        },
        {
            "devices": cuda_test_devices,
            "test_options": {"requires": ("onnx", "warp_nn", "pxr.Usd", *MUJOCO_MODULES)},
            "test_options_cuda": {"num-frames": 500, "robot": "go2", "physx": True},
            "expect_output_regexes": [
                (_robot_policy_info_output_re("go2", "unitree_go2", 12, "physx_go2.onnx"), "stdout")
            ],
            "allow_output_regexes": [
                (_GRAPH_CAPTURE_OUTPUT_RE, "stdout"),
                (_material_binding_warning_re("/go2_description"), "stderr"),
            ],
            "test_suffix": "Go2_Physx",
        },
    ],
)


class TestAdvancedRobotExamples(NewtonTestCase):
    pass


add_example_test(
    TestAdvancedRobotExamples,
    name="mpm.example_mpm_anymal",
    devices=cuda_test_devices,
    test_options={"requires": ("onnx", "warp_nn", "trimesh", "collada", *MUJOCO_MODULES), "num-frames": 100},
    allow_output_regexes=[(_ANYMAL_TEXTURE_WITHOUT_UVS_WARNING_RE, "stderr")],
    use_viewer=True,
)


class TestIKExamples(unittest.TestCase):
    pass


add_example_test(
    TestIKExamples,
    name="ik.example_ik_franka",
    devices=test_devices,
    use_viewer=True,
    test_options={"requires": ("git", "trimesh", "collada")},
)

add_example_test(
    TestIKExamples, name="ik.example_ik_h1", devices=test_devices, use_viewer=True, test_options={"requires": ("git",)}
)

add_example_test(
    TestIKExamples,
    name="ik.example_ik_custom",
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"requires": ("git", "trimesh", "collada")},
)

add_example_test(
    TestIKExamples,
    name="ik.example_ik_cube_stacking",
    test_options_cuda={"world-count": 16, "num-frames": 2000},
    devices=cuda_test_devices,
    use_viewer=True,
    test_options={"requires": ("git", "trimesh", "collada", *MUJOCO_MODULES)},
)


class TestMuJoCoExamples(unittest.TestCase):
    pass


add_example_test(
    TestMuJoCoExamples,
    name="mujoco.example_mujoco_sleeping",
    devices=cuda_test_devices,
    test_options={"requires": MUJOCO_MODULES, "stack-count": 2, "num-frames": 300},
    use_viewer=True,
)

add_example_test(
    TestMuJoCoExamples,
    name="mujoco.example_mujoco_flex",
    devices=cuda_test_devices,
    test_options={"requires": MUJOCO_MODULES, "world-count": 2, "num-frames": 200},
    use_viewer=True,
)


class TestSteelExamples(NewtonTestCase):
    pass


def test_steel_determinism_contact_capacity(test, device):
    """Check that every arm copy uses the example's contact budget and the default uses automatic sizing."""
    from newton._src.sim.collide import _estimate_rigid_contact_max  # noqa: PLC0415
    from newton.examples.steel import example_steel_determinism_arms as arms  # noqa: PLC0415
    from newton.examples.steel._determinism import DeterminismExample  # noqa: PLC0415

    # Allocation happens before graph capture. A single box avoids downloading the arm meshes.
    test.allowOutputRegex(MODULE_LOAD_OUTPUT_RE, stream="stdout")
    with wp.ScopedDevice(device), patch.object(DeterminismExample, "capture"):
        scene = newton.ModelBuilder()
        scene.add_shape_box(scene.add_body(), hx=0.1, hy=0.1, hz=0.1)
        with patch.object(arms, "build_scene", return_value=scene):
            arms_example = arms.Example(ViewerNull(), args=None)
        automatic = DeterminismExample(ViewerNull(), scene, {}, (0.0, 0.0, 0.0), {"pos": wp.vec3(0.0)})

        for example in (arms_example, automatic):
            for copies in example.copies.values():
                for copy in copies:
                    expected = 512 if example is arms_example else _estimate_rigid_contact_max(copy.model)
                    with test.subTest(example=type(example).__name__, layer=copy.layer_id):
                        test.assertEqual(copy.contacts.rigid_contact_max, expected)
                        test.assertEqual(copy.solver._friction_patches.capacity, expected)


add_function_test(
    TestSteelExamples,
    "test_steel_determinism_contact_capacity",
    test_steel_determinism_contact_capacity,
    devices=cuda_test_devices,
)


add_example_test(
    TestSteelExamples,
    name="steel.example_steel_cube_pile",
    devices=cuda_test_devices,
    test_options={"num-frames": 132, "max-cubes": 1024},
    use_viewer=True,
)

add_example_test(
    TestSteelExamples,
    name="steel.example_steel_determinism_arms",
    devices=cuda_test_devices,
    test_options={"requires": ("git", "trimesh", "collada"), "num-frames": 20},
    use_viewer=True,
)

add_example_test(
    TestSteelExamples,
    name="steel.example_steel_sleeping",
    devices=cuda_test_devices,
    test_options={"num-frames": 340},
    use_viewer=True,
)


class TestSelectionAPIExamples(unittest.TestCase):
    pass


add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_articulations",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 100},
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_articulations",
    devices=cuda_test_devices,
    test_options={"num-frames": 100, "world-count": 2, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_cartpole",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 100},
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_cartpole",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 100, "world-count": 2, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestRobotExamples,
    name="robot.example_robot_cartpole",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 100, "world-count": 2, "solver": "style3d"},
    use_viewer=True,
    test_suffix="style3d",
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_cartpole",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 100, "world-count": 2, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_materials",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 100},
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_materials",
    devices=cuda_test_devices,
    test_options={"num-frames": 100, "world-count": 2, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_multiple",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 100},
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
)
add_example_test(
    TestSelectionAPIExamples,
    name="selection.example_selection_multiple",
    devices=cuda_test_devices,
    test_options={"num-frames": 100, "world-count": 2, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)


class TestDiffSimExamples(NewtonTestCase):
    pass


def add_diffsim_example_test(**kwargs: Any) -> None:
    extra_allow_output_regexes = kwargs.pop("allow_output_regexes", None) or ()
    allow_output_regexes = [
        (PXR_WORK_THREAD_LIMIT_OUTPUT_RE, "stderr"),
        *extra_allow_output_regexes,
    ]
    add_example_test(TestDiffSimExamples, allow_output_regexes=allow_output_regexes, **kwargs)


add_diffsim_example_test(
    name="diffsim.example_diffsim_ball",
    devices=test_devices,
    test_options={"num-frames": 4 * 36},  # train_iters * sim_steps
    test_options_cpu={"num-frames": 2 * 36},
    use_viewer=True,
    expect_output_regexes=[(_DIFFSIM_BALL_GRADIENT_OUTPUT_RE, "stdout")],
)

add_diffsim_example_test(
    name="diffsim.example_diffsim_anymal_backflip",
    devices=test_devices,
    # --test mode: settle + gradient check only (the full optimization is a
    # deliberate multi-minute interactive run and is never executed by CI).
    # Measured --test runtimes: ~12 s CUDA, ~9 s CPU - the default 600 s
    # timeout is plenty.
    test_options={"requires": ("pxr.Usd",), "num-frames": 2},
    test_options_cpu={"num-frames": 1},
    use_viewer=True,
    expect_output_regexes=[(_DIFFSIM_BACKFLIP_GRADIENT_OUTPUT_RE, "stdout")],
    allow_output_regexes=[(_material_binding_warning_re("/anymal"), "stderr")],
)

add_diffsim_example_test(
    name="diffsim.example_diffsim_cloth",
    devices=test_devices,
    test_options={"num-frames": 4 * 120},  # train_iters * sim_steps
    test_options_cpu={"num-frames": 2 * 120},
    use_viewer=True,
)

add_diffsim_example_test(
    name="diffsim.example_diffsim_drone",
    devices=test_devices,
    test_options={"num-frames": 180},  # sim_steps
    test_options_cpu={"num-frames": 10},
    use_viewer=True,
    expect_output_regexes=[(_DIFFSIM_DRONE_LOSS_OUTPUT_RE, "stdout")],
)

add_diffsim_example_test(
    name="diffsim.example_diffsim_spring_cage",
    devices=test_devices,
    test_options={"num-frames": 4 * 30},  # train_iters * sim_steps
    test_options_cpu={"num-frames": 2 * 30},
    use_viewer=True,
)

add_diffsim_example_test(
    name="diffsim.example_diffsim_soft_body",
    devices=test_devices,
    test_options={"num-frames": 4 * 60},  # train_iters * sim_steps
    test_options_cpu={"num-frames": 2 * 60},
    use_viewer=True,
)

add_diffsim_example_test(
    name="diffsim.example_diffsim_bear",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 4 * 120, "sim-steps": 120},  # train_iters * sim_steps
    test_options_cpu={"num-frames": 2, "sim-steps": 10},
    use_viewer=True,
)


class TestDiffSimPausedStep(unittest.TestCase):
    def test_single_step_redraws(self):
        """Show the iteration trained by a single step in a paused ViewerGL, then idle again."""
        for name in ("ball", "bear", "cloth", "soft_body", "spring_cage"):
            with self.subTest(example=name):
                if name == "bear" and not has_module("pxr.Usd"):
                    self.skipTest("Requires pxr.Usd")
                module = importlib.import_module(f"newton.examples.diffsim.example_diffsim_{name}")
                args = newton.examples.default_args(module.Example.create_parser())
                args.sim_steps = 10  # read by the bear example only
                viewer = _make_headless_viewer_gl_or_skip(self, width=320, height=240)
                try:
                    viewer._paused = True
                    example = module.Example(viewer, args)
                    example.render()
                    # Ball, cloth, and soft body skip drawing the second iteration while running.
                    for train_iter in (1, 2):
                        before = viewer.get_frame().numpy().copy()
                        viewer._step_requested = True
                        self.assertTrue(viewer.should_step())
                        example.step()
                        example.render()
                        self.assertFalse(
                            np.array_equal(viewer.get_frame().numpy(), before),
                            f"image unchanged after training iteration {train_iter}",
                        )

                        replayed_frames = example.frame
                        example.render()
                        self.assertEqual(example.frame, replayed_frames)
                finally:
                    viewer.close()


class TestSensorExamples(unittest.TestCase):
    pass


add_example_test(
    TestSensorExamples,
    name="sensors.example_sensor_contact",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 160},  # required for ball to reach plate
    use_viewer=True,
)
add_example_test(
    TestSensorExamples,
    name="sensors.example_sensor_contact",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 160, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)

add_example_test(
    TestSensorExamples,
    name="sensors.example_sensor_camera",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "trimesh", "collada"), "num-frames": 4 * 36},  # train_iters * sim_steps
    use_viewer=True,
)

add_example_test(
    TestSensorExamples,
    name="sensors.example_sensor_imu",
    devices=test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 200},  # allow cubes to settle
    use_viewer=True,
)
add_example_test(
    TestSensorExamples,
    name="sensors.example_sensor_imu",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 200, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)

# The first 100 of 209 frames: first contact, the grasp and every digit's deepest press.
add_example_test(
    TestSensorExamples,
    name="sensors.example_sensor_tactile",
    devices=cuda_test_devices,
    test_options={"requires": ("git", "pxr.Usd", "PIL"), "num-frames": 100},
    use_viewer=True,
)


class TestMPMExamples(unittest.TestCase):
    pass


add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_granular",
    devices=cuda_test_devices,
    test_options={"num-frames": 100},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_granular",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 5, "from_usd": True},
    use_viewer=True,
    test_suffix="authored_usd",
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_multi_material",
    devices=cuda_test_devices,
    test_options={"num-frames": 10},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_grain_rendering",
    devices=cuda_test_devices,
    test_options={"num-frames": 10},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_water_dam_break",
    devices=cuda_test_devices,
    test_options={
        "num-frames": 10,
        "voxel-size": 0.15,
        "surface-voxel-size": 0.075,
        "surface-max-grid-cells": 300_000,
        "particles-per-cell": 1,
        "world-count": 2,
    },
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_twoway_coupling",
    devices=cuda_test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 80},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_beam_twist",
    devices=cuda_test_devices,
    test_options={"num-frames": 100},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_snow_ball",
    devices=cuda_test_devices,
    test_options={"num-frames": 30, "voxel-size": 0.2},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_viscous",
    devices=cuda_test_devices,
    test_options={"num-frames": 30, "voxel-size": 0.01},
    use_viewer=True,
)

add_example_test(
    TestMPMExamples,
    name="mpm.example_mpm_pinch_carry",
    devices=cuda_test_devices,
    test_options={"num-frames": 300, "spacing": 0.002, "substeps": 2, "travel-scale": 0.25},
    use_viewer=True,
)


add_basic_example_test(
    name="basic.example_basic_plotting",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 200},
    use_viewer=True,
    expect_output_regexes=[(_BASIC_PLOTTING_OUTPUT_RE, "stdout")],
    allow_output_regexes=[(_MATPLOTLIB_FONT_CACHE_OUTPUT_RE, "stderr")],
)


class TestContactsExamples(NewtonTestCase):
    pass


def test_pyramid_kamino_impact(test, device):
    """Check Kamino pyramid ground clearance through the wrecking-ball impact."""
    from newton.examples.contacts.example_pyramid import (  # noqa: PLC0415
        CUBE_HALF,
        RAMP_THICKNESS,
        WRECKING_BALL_RADIUS,
        Y_STACK,
        Example,
    )

    with contextlib.redirect_stdout(io.StringIO()), wp.ScopedDevice(device):
        example = Example(
            ViewerNull(),
            SimpleNamespace(
                test=False,
                world_count=1,
                solver="kamino",
                num_pyramids=1,
                pyramid_size=20,
                broad_phase="sap",
            ),
        )
        # Start near the ramp's foot at approximately the normal impact speed.
        # Retain the post-impact rollout while skipping the ramp traversal.
        ramp = example.model.shape_transform.numpy()[-1]
        ramp_pose = wp.transform(wp.vec3(*ramp[:3]), wp.quat(*ramp[3:]))
        poses = example.state_0.body_q.numpy()
        velocities = example.state_0.body_qd.numpy()
        ball_speed = 9.5
        poses[example.box_count, :3] = wp.transform_point(
            ramp_pose, wp.vec3(0.0, -7.0, WRECKING_BALL_RADIUS + 0.5 * RAMP_THICKNESS)
        )
        velocities[example.box_count, :3] = wp.transform_vector(ramp_pose, wp.vec3(0.0, -ball_speed, 0.0))
        velocities[example.box_count, 3:] = (ball_speed / WRECKING_BALL_RADIUS, 0.0, 0.0)
        example.state_0.body_q.assign(poses)
        example.state_0.body_qd.assign(velocities)

        num_frames = 160
        for frame in range(num_frames + 1):
            poses = example.state_0.body_q.numpy()[: example.box_count]
            bottom = min(
                pose[2] - CUBE_HALF * np.abs(np.asarray(wp.quat_to_matrix(wp.quat(*pose[3:7]))).reshape(3, 3)[2]).sum()
                for pose in poses
            )
            test.assertGreater(bottom, -0.05, f"Frame {frame}: a cube penetrated the ground by {-bottom:.3f} m")
            if frame < num_frames:
                example.step()
        ball_y = example.state_0.body_q.numpy()[example.box_count, 1]
        test.assertLess(ball_y, Y_STACK - 5.0, "The wrecking ball did not pass through the pyramid")


add_function_test(
    TestContactsExamples,
    "test_pyramid_kamino_impact",
    test_pyramid_kamino_impact,
    devices=cuda_test_devices,
)


_CONTACT_EXAMPLE_ALLOW_OUTPUT_REGEXES = [
    (PXR_WORK_THREAD_LIMIT_OUTPUT_RE, "stderr"),
]


def add_contact_example_test(**kwargs: Any) -> None:
    extra_allow_output_regexes = kwargs.pop("allow_output_regexes", None) or ()
    allow_output_regexes = [*_CONTACT_EXAMPLE_ALLOW_OUTPUT_REGEXES, *extra_allow_output_regexes]
    add_example_test(TestContactsExamples, allow_output_regexes=allow_output_regexes, **kwargs)


for example_name in (
    "contacts.example_balance_bird",
    "contacts.example_domino_spiral",
    "contacts.example_newton_cradle",
):
    for solver in ("xpbd", "vbd"):
        add_contact_example_test(
            name=example_name,
            devices=cuda_test_devices,
            test_options={"num-frames": 60, "solver": solver},
            use_viewer=True,
            test_suffix=solver,
        )


for example_name in ("contacts.example_balance_bird", "contacts.example_domino_spiral"):
    add_contact_example_test(
        name=example_name,
        devices=cuda_test_devices,
        test_options={"num-frames": 60, "solver": "style3d"},
        use_viewer=True,
        test_suffix="style3d",
    )


add_contact_example_test(
    name="contacts.example_adaptive_collision",
    devices=cuda_test_devices,
    test_options={"num-frames": 45},
    use_viewer=True,
)
add_contact_example_test(
    name="contacts.example_adaptive_collision",
    devices=cuda_test_devices,
    test_options={"num-frames": 45, "scheduler": False},
    use_viewer=True,
    test_suffix="no_scheduler",
)
add_contact_example_test(
    name="contacts.example_nut_bolt_sdf",
    devices=cuda_test_devices,
    test_options={"requires": ("trimesh", *MUJOCO_MODULES), "num-frames": 120, "world-count": 1},
    use_viewer=True,
    expect_output_regexes=[
        (_NUT_BOLT_DOWNLOAD_START_OUTPUT_RE, "stdout"),
        (_NUT_BOLT_DOWNLOAD_DONE_OUTPUT_RE, "stdout"),
    ],
    allow_output_regexes=[(_ISAACGYM_ASSET_DOWNLOAD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_nut_bolt_sdf",
    devices=cuda_test_devices,
    test_options={"requires": ("trimesh",), "num-frames": 120, "world-count": 1, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
    expect_output_regexes=[
        (_NUT_BOLT_DOWNLOAD_START_OUTPUT_RE, "stdout"),
        (_NUT_BOLT_DOWNLOAD_DONE_OUTPUT_RE, "stdout"),
    ],
    allow_output_regexes=[(_ISAACGYM_ASSET_DOWNLOAD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_nut_bolt_hydro",
    devices=cuda_test_devices,
    test_options={"requires": ("trimesh", *MUJOCO_MODULES), "num-frames": 120, "world-count": 1},
    use_viewer=True,
    expect_output_regexes=[
        (_NUT_BOLT_DOWNLOAD_START_OUTPUT_RE, "stdout"),
        (_NUT_BOLT_DOWNLOAD_DONE_OUTPUT_RE, "stdout"),
    ],
    allow_output_regexes=[(_ISAACGYM_ASSET_DOWNLOAD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_nut_bolt_hydro",
    devices=cuda_test_devices,
    # The nut starts threading at a run-dependent frame and has passed 45 degrees by frame 140 at the latest.
    test_options={"requires": ("trimesh",), "num-frames": 240, "world-count": 1, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
    expect_output_regexes=[
        (_NUT_BOLT_DOWNLOAD_START_OUTPUT_RE, "stdout"),
        (_NUT_BOLT_DOWNLOAD_DONE_OUTPUT_RE, "stdout"),
    ],
    allow_output_regexes=[(_ISAACGYM_ASSET_DOWNLOAD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_brick_stacking",
    devices=cuda_test_devices,
    test_options={"requires": ("git", "trimesh", "collada", *MUJOCO_MODULES), "num-frames": 1200},
    use_viewer=True,
    allow_output_regexes=[(NEWTON_ASSET_DOWNLOAD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_pyramid",
    devices=cuda_test_devices,
    test_options={"num-frames": 120, "num-pyramids": 3, "pyramid-size": 5},
    use_viewer=True,
    expect_output_regexes=[(_PYRAMID_BUILD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_pyramid",
    devices=cuda_test_devices,
    test_options={"num-frames": 120, "num-pyramids": 3, "pyramid-size": 5, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
    expect_output_regexes=[(_PYRAMID_BUILD_OUTPUT_RE, "stdout")],
)
add_contact_example_test(
    name="contacts.example_pyramid",
    devices=cuda_test_devices,
    test_options={"num-frames": 120, "num-pyramids": 3, "pyramid-size": 5, "solver": "style3d"},
    use_viewer=True,
    test_suffix="style3d",
    expect_output_regexes=[(_PYRAMID_BUILD_OUTPUT_RE, "stdout")],
)


class TestMultiphysicsExamples(NewtonTestCase):
    def test_parcel_belt_material(self):
        """The massless belt deck inherits the configured impact stiffness and damping."""
        from newton.examples.multiphysics import example_parcel_sorting_conveyor as conveyor  # noqa: PLC0415

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.ke = 1.0e5
        builder.default_shape_cfg.kd = 700.0
        sections = [conveyor._straight_section(x, 0.0, conveyor.LOW_Z, 1) for x in (0.0, 1.0)]
        conveyor._add_belt(builder, [], "return", sections, conveyor.BELT_SPEED, guard_sides=())
        np.testing.assert_array_equal(builder.shape_material_ke, [1.0e5])
        np.testing.assert_array_equal(builder.shape_material_kd, [700.0])
        np.testing.assert_array_equal(builder.body_mass, [0.0])

    def test_parcel_gate_routing(self):
        """A parcel routed to the second gate passes the first while the second opens."""
        from newton.examples.multiphysics import example_parcel_sorting_conveyor as conveyor  # noqa: PLC0415

        self.allowOutputRegex(MODULE_LOAD_OUTPUT_RE, stream="stdout")
        dt = 1.0 / 120.0
        lead = 0.24 + conveyor.BELT_SPEED * conveyor.GATE_ANGLE / conveyor.GATE_RATE
        # This position is in the approach zones of both gates.
        pos = (conveyor.GATE_PIVOTS_X[0], conveyor.UPPER_LANE_Y, conveyor.HIGH_Z + 0.1)
        with wp.ScopedDevice("cpu"):
            poses = wp.array([wp.transform(pos, wp.quat_identity())], dtype=wp.transform)
            parcels = wp.array([0], dtype=int)
            routes = wp.array([1], dtype=int)
            hinges = wp.array([0, 1], dtype=int)
            pivots = wp.array(
                [wp.transform((x, 0.0, 0.0), wp.quat_identity()) for x in conveyor.GATE_PIVOTS_X[:2]],
                dtype=wp.transform,
            )
            q, qd = wp.zeros(2, dtype=float), wp.zeros(2, dtype=float)
            next_q, next_qd = wp.zeros_like(q), wp.zeros_like(qd)
            steps = int(np.ceil(conveyor.GATE_ANGLE / (conveyor.GATE_RATE * dt)))
            for step in range(steps + 1):
                wp.launch(
                    conveyor._drive_gates,
                    dim=2,
                    inputs=[poses, parcels, routes, hinges, pivots, hinges, hinges, lead, dt, q],
                    outputs=[qd, next_q, next_qd],
                )
                expected = min((step + 1) * conveyor.GATE_RATE * dt, conveyor.GATE_ANGLE)
                np.testing.assert_allclose(next_q.numpy(), [0.0, expected], atol=2e-7)
                np.testing.assert_allclose(q.numpy() + dt * qd.numpy(), next_q.numpy(), atol=1e-7)
                np.testing.assert_array_equal(next_qd.numpy(), qd.numpy())
                q, next_q = next_q, q
                qd, next_qd = next_qd, qd


add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_g1_trampoline",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "git"), "num-frames": 600},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_g1_trampoline",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "git"), "num-frames": 120, "world-count": 2},
    test_suffix="multi_world",
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_parcel_sorting_conveyor",
    devices=test_devices,
    use_viewer=True,
    # By frame 8 the flat parcel has contacted the belt and started moving.
    test_options={"num-frames": 8, "seed": 0},
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_balls_dropped_into_bag",
    devices=test_devices,
    test_options={"num-frames": 180},
    test_options_cpu={"num-frames": 60},
    use_viewer=True,
)


add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_softbody_gift",
    devices=test_devices,
    test_options={"num-frames": 200},
    test_options_cpu={"num-frames": 2},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="cloth.example_cloth_poker_cards",
    devices=test_devices,
    test_options={"num-frames": 30},
    test_options_cpu={"num-frames": 2},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_softbody_dropping_to_cloth",
    devices=test_devices,
    test_options={"num-frames": 200},
    test_options_cpu={"num-frames": 2},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_softbody_dropping_to_cloth",
    devices=test_devices,
    test_options={"num-frames": 2, "solver": "coupled", "vbd-iterations": 2},
    use_viewer=True,
    test_suffix="coupled",
)
add_example_batch(
    TestMultiphysicsExamples,
    name="multiphysics.example_rigid_soft_contact",
    variants=[
        {
            "devices": test_devices,
            "test_options": {"num-frames": 180, "solver": "xpbd"},
            "test_options_cpu": {"num-frames": 2},
            "test_suffix": "xpbd",
        },
        {
            "devices": test_devices,
            "test_options": {"num-frames": 180, "solver": "semi_implicit"},
            "test_options_cpu": {"num-frames": 2},
            "test_suffix": "semi_implicit",
        },
        {
            "devices": test_devices,
            "test_options": {"num-frames": 180, "solver": "vbd"},
            "test_options_cpu": {"num-frames": 2},
            "test_suffix": "vbd",
        },
        {
            "devices": test_devices,
            "test_options": {
                "num-frames": 2,
                "solver": "coupled",
                "rigid-solver": "mjc",
                "vbd-iterations": 1,
                "requires": MUJOCO_MODULES,
            },
            "test_suffix": "coupled_mjc",
        },
    ],
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_mujoco_vbd_admm_solver",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 30},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_admm_contact_solver",
    devices=test_devices,
    test_options={"num-frames": 120},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_kamino_mujoco_admm_solver",
    devices=["cpu"],
    test_options={"requires": MUJOCO_MODULES, "num-frames": 30, "world-count": 4},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_xpbd_vbd_coupled_solver",
    devices=test_devices,
    test_options={"num-frames": 5, "xpbd-iterations": 4, "vbd-iterations": 2},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_mujoco_franka_vbd_cable_admm_solver",
    devices=cuda_test_devices,
    test_options={
        "requires": ("git", "trimesh", "collada", *MUJOCO_MODULES),
        "num-frames": 2,
        "world-count": 1,
        "substeps": 1,
        "admm-iterations": 1,
        "payload-segments": 3,
        "xpbd-iterations": 2,
        "graph-capture": False,
    },
    use_viewer=True,
    allow_output_regexes=[(_WARP_SDF_CONSTANT_CONVERSION_WARNING_RE, "stderr")],
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_mujoco_mpm_coupled_solver",
    devices=cuda_test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 2, "rigid-substeps": 1, "proxy-iterations": 1},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_mujoco_vbd_coupled_solver",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 2, "proxy-iterations": 1},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_mujoco_xpbd_coupled_solver",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 2, "proxy-iterations": 1},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_proxy_joint_gripper",
    devices=test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 120},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_franka_cable_ik_pick_place",
    devices=cuda_test_devices,
    test_options={"requires": ("git", "trimesh", "collada", *MUJOCO_MODULES)},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_vbd_mpm_coupled_solver",
    devices=cuda_test_devices,
    test_options={"num-frames": 2, "proxy-iterations": 1, "vbd-iterations": 2, "mpm-iterations": 1},
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_xpbd_mpm_coupled_solver",
    devices=cuda_test_devices,
    test_options={
        "num-frames": 2,
        "proxy-iterations": 1,
        "xpbd-iterations": 2,
        "xpbd-dim-x": 2,
        "xpbd-dim-y": 2,
        "xpbd-dim-z": 2,
        "mpm-iterations": 1,
        "grid-padding": 8,
        "substeps": 1,
    },
    use_viewer=True,
)
add_example_test(
    TestMultiphysicsExamples,
    name="multiphysics.example_vbd_dat_rigid_soft",
    devices=cuda_test_devices,
    test_options={"num-frames": 300},
    use_viewer=True,
)


class TestSoftbodyExamples(NewtonTestCase):
    pass


add_example_test(
    TestSoftbodyExamples,
    name="softbody.example_softbody_hanging",
    devices=test_devices,
    test_options={"num-frames": 120},
    test_options_cpu={"num-frames": 2},
    use_viewer=True,
)


class TestKaminoExamples(unittest.TestCase):
    pass


add_example_test(
    TestKaminoExamples,
    name="kamino.example_kamino_earworm_flowers",
    devices=cuda_test_devices,
    use_viewer=True,
    variants=[
        {
            "test_suffix": "original",
            # Two full-height flowers exercise world indexing and variations.
            "test_options": {"num-frames": 120, "world-count": 2},
        },
        {
            "test_suffix": "fine",
            # Exercise the finer rings' adapted compaction stroke on a short tower.
            # At 220 frames the opening is about -0.15 rad, past the 0.04 rad check.
            "test_options": {"num-frames": 220, "world-count": 1, "stage-count": 2, "flower-resolution": 3},
        },
    ],
)
add_example_test(
    TestKaminoExamples,
    name="kamino.example_kamino_basic_fourbar",
    devices=cuda_test_devices,
    # Cover both orderings for dense PADMM on one representative closed loop.
    variants=[
        {"test_options": {"requires": ("pxr.Usd",), "num-frames": 120}},
        *[
            {
                "test_suffix": f"ldl_{ordering}",
                "test_options": {"requires": ("pxr.Usd",), "num-frames": 120, "ldl": True, "ldl-ordering": ordering},
            }
            for ordering in ("meca", "rcm")
        ],
        # Resting on its side, the boxes must settle without contact chatter.
        {"test_suffix": "on_side", "test_options": {"requires": ("pxr.Usd",), "num-frames": 40, "on-side": True}},
    ],
    use_viewer=True,
)
add_example_test(
    TestKaminoExamples,
    name="kamino.example_kamino_basic_heterogeneous",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd",), "num-frames": 120},
    use_viewer=True,
)
add_example_test(
    TestKaminoExamples,
    name="kamino.example_kamino_basic_dr_testmech",
    devices=cuda_test_devices,
    test_options={"requires": ("git", "pxr.Usd"), "num-frames": 120},
    use_viewer=True,
)
add_example_test(
    TestKaminoExamples,
    name="kamino.example_kamino_robot_dr_legs",
    devices=cuda_test_devices,
    variants=[
        {"test_options": {"requires": ("git", "pxr.Usd"), "num-frames": 120}},
        {
            "test_suffix": "scc_ldl_meca",
            "test_options": {
                "requires": ("git", "pxr.Usd"),
                "num-frames": 120,
                "dynamics-solver": "scc",
                "ldl": True,
            },
        },
        {
            "test_suffix": "scc_moreau",
            "test_options": {
                "requires": ("git", "pxr.Usd"),
                "num-frames": 120,
                "dynamics-solver": "scc",
                "integrator": "moreau",
            },
        },
    ],
    use_viewer=True,
)
add_example_test(
    TestKaminoExamples,
    name="kamino.example_kamino_robot_anymal_d",
    devices=cuda_test_devices,
    # The robot comes to rest after about 65 frames.
    test_options={"requires": ("git", "pxr.Usd"), "num-frames": 150},
    use_viewer=True,
)
for example_name, num_frames in (
    ("kamino.example_kamino_robot_dr_legs", 120),
    ("kamino.example_kamino_robot_anymal_d", 500),
):
    add_example_test(
        TestKaminoExamples,
        name=example_name,
        devices=cuda_test_devices,
        test_options={"requires": ("git", "pxr.Usd"), "num-frames": num_frames, "dynamics-solver": "lox"},
        use_viewer=True,
        test_suffix="lox",
    )


class TestControllersExamples(unittest.TestCase):
    pass


add_example_test(
    TestControllersExamples,
    name="controllers.example_controller_joint_impedance_heterogeneous",
    devices=cuda_test_devices,
    test_options={"requires": MUJOCO_MODULES, "num-frames": 120},
    use_viewer=True,
)
add_example_test(
    TestControllersExamples,
    name="controllers.example_controller_joint_impedance_heterogeneous",
    devices=cuda_test_devices,
    test_options={"num-frames": 360, "solver": "kamino"},
    use_viewer=True,
    test_suffix="kamino",
)
add_example_test(
    TestControllersExamples,
    name="controllers.example_controller_operational_space_hybrid_force_motion",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "trimesh", "collada", *MUJOCO_MODULES), "num-frames": 600},
    use_viewer=True,
)
add_example_test(
    TestControllersExamples,
    name="controllers.example_controller_differential_ik",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "trimesh", "collada"), "num-frames": 100},
    use_viewer=True,
)


class TestUSDDependentExamples(unittest.TestCase):
    pass


add_example_test(
    TestUSDDependentExamples,
    name="softbody.example_softbody_franka",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", "trimesh", "collada")},
    use_viewer=True,
)
# 120 frames reaches the first engagement (~1.0 s) and holds the panel well past the seal settling,
# so test_final can assert that the pads latched and the seal quality stayed healthy. test_final is valid
# for any run length, but the default plays the whole ~26 s recording, which is too slow for CI.
add_example_test(
    TestUSDDependentExamples,
    name="surface_gripper.example_surface_gripper",
    devices=cuda_test_devices,
    test_options={"requires": ("pxr.Usd", *MUJOCO_MODULES), "num-frames": 120},
    use_viewer=True,
)
for example_name in (
    "contacts.example_contacts_rj45_plug",
    "vbd.example_vbd_rigid_rigid_contact",
    "vbd.example_vbd_soft_rigid_contact",
    "vbd.example_vbd_soft_rigid_mix_contact",
):
    add_example_test(
        TestUSDDependentExamples,
        name=example_name,
        devices=cuda_test_devices,
        test_options={"requires": ("pxr.Usd",)},
        use_viewer=True,
    )


class TestAutoDiscoveredExamples(unittest.TestCase):
    pass


for example_module in newton.examples.get_examples().values():
    example_name = example_module.removeprefix("newton.examples.")
    if example_name not in _registered_examples:
        add_example_test(
            TestAutoDiscoveredExamples,
            name=example_name,
            devices=cuda_test_devices,
            use_viewer=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
