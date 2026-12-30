# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check runner attribution contracts using local workflow source.

These tests catch missing tags and incorrect trigger-category wiring across
the shared runner launch action, its workflows, and their callers. They do
not contact GitHub or AWS, launch an EC2 instance, or verify that AWS applies
the requested tags.
Those behaviors require a live smoke test.
"""

import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
START_RUNNER_ACTION = ROOT / ".github" / "actions" / "start-aws-gpu-runner" / "action.yml"
GPU_TESTS_WORKLOAD = (
    "${{ env.DEPENDENCY_SET == 'locked' && 'gpu-unit-tests' || format('{0}-tests', env.DEPENDENCY_SET) }}"
)
WORKLOADS = {
    ".github/workflows/aws_gpu_tests.yml": GPU_TESTS_WORKLOAD,
    ".github/workflows/aws_gpu_benchmarks.yml": "gpu-benchmarks",
}
DEPENDENCY_SET_CALLERS = {
    ".github/workflows/minimum_deps_tests.yml": "minimum-deps",
    ".github/workflows/warp_nightly_tests.yml": "warp-nightly",
}
REUSABLE_CALLERS = {
    ".github/workflows/pr_target_aws_gpu_tests.yml": ("./.github/workflows/aws_gpu_tests.yml", "pull-request"),
    ".github/workflows/pr_target_aws_gpu_benchmarks.yml": (
        "./.github/workflows/aws_gpu_benchmarks.yml",
        "pull-request",
    ),
    ".github/workflows/merge_queue_aws_gpu.yml": ("./.github/workflows/aws_gpu_tests.yml", "merge-queue"),
    ".github/workflows/push_aws_gpu.yml": ("./.github/workflows/aws_gpu_tests.yml", "push"),
}
SCHEDULED_CALLERS = (
    "aws_gpu_tests.yml",
    "minimum_deps_tests.yml",
    "warp_nightly_tests.yml",
    "aws_gpu_benchmarks.yml",
)


class TestRunnerWorkflowContract(unittest.TestCase):
    def test_gpu_gate_requires_successful_tests(self):
        """Reject failed, skipped, or cancelled GPU tests under the required check name."""
        workflow = (ROOT / ".github/workflows/aws_gpu_tests.yml").read_text(encoding="utf-8")
        gate = self._event_block(workflow, "gpu-unit-tests-gate", "\n  codecov-upload:")
        self.assertIn("    name: Run GPU Unit Tests on AWS EC2\n", gate)
        self.assertEqual(workflow.count("    name: Run GPU Unit Tests on AWS EC2\n"), 1)
        self.assertIn("    needs: gpu-unit-tests\n", gate)
        self.assertIn("    if: always() && github.repository == 'newton-physics/newton'\n", gate)
        self.assertIn("          RESULT: ${{ needs.gpu-unit-tests.result }}\n", gate)
        script = textwrap.dedent(gate.split("        run: |\n", 1)[1])
        for result in ("success", "failure", "skipped", "cancelled"):
            with self.subTest(result=result):
                completed = subprocess.run(
                    ["bash", "-e", "-c", script],
                    env={**os.environ, "RESULT": result},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(completed.returncode == 0, result == "success", completed.stdout + completed.stderr)

    def test_dependency_sets_select_install_and_test_commands(self):
        """Map each dependency set to its install commands and test invocation."""
        workflow = (ROOT / ".github/workflows/aws_gpu_tests.yml").read_text(encoding="utf-8")
        step = workflow[workflow.index("      - name: Select dependency set\n") :]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n\n      - name:", 1)[0])
        run_tests = step[step.index("      - name: Run Tests\n") :].split("        run: ", 1)[1].split("\n", 1)[0]
        self.assertTrue(run_tests.startswith("$UV_RUN -m newton.tests "), run_tests)
        self.assertIn(" $TEST_ARGS ", run_tests)
        allowlist = "--deprecation-allowlist scripts/ci/deprecation_allowlists/warp_nightly.txt"
        expected = {
            "locked": ([], "uv run --extra dev --extra torch-cu13 --extra rtx --extra optix", "", False),
            "minimum-deps": (
                ["sync --extra dev --extra rtx --resolution lowest-direct", "tree --depth 1 --frozen"],
                "uv run --no-sync",
                "",
                True,
            ),
            "warp-nightly": (
                ["lock -P warp-lang --prerelease allow"],
                "uv run --extra dev --extra torch-cu13",
                allowlist,
                True,
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            uv = Path(directory) / "uv"
            uv.write_text('#!/bin/sh\necho "$*" >> "$UV_CALLS"\n', encoding="utf-8")
            uv.chmod(0o755)
            for dependency_set in (*expected, "unknown"):
                with self.subTest(dependency_set=dependency_set):
                    calls = Path(directory) / f"{dependency_set}.calls"
                    github_env = Path(directory) / f"{dependency_set}.env"
                    calls.touch()
                    completed = subprocess.run(
                        ["bash", "-e", "-c", script],
                        env={
                            **os.environ,
                            "PATH": f"{directory}{os.pathsep}{os.environ['PATH']}",
                            "DEPENDENCY_SET": dependency_set,
                            "GITHUB_ENV": str(github_env),
                            "UV_CALLS": str(calls),
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if dependency_set not in expected:
                        self.assertNotEqual(completed.returncode, 0)
                        continue
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    uv_calls, uv_run, test_args, cpu_examples = expected[dependency_set]
                    self.assertEqual(calls.read_text(encoding="utf-8").splitlines(), uv_calls)
                    environment = github_env.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(environment[:2], [f"UV_RUN={uv_run}", f"TEST_ARGS={test_args}"])
                    self.assertEqual(environment[2:], ["NEWTON_TEST_CPU_EXAMPLES=1"] if cpu_examples else [])

    def test_dependency_set_callers_reuse_gpu_tests(self):
        """Run each nightly dependency set through the shared GPU test workflow."""
        for path, dependency_set in DEPENDENCY_SET_CALLERS.items():
            with self.subTest(path=path):
                workflow = (ROOT / path).read_text(encoding="utf-8")
                dispatch = self._event_block(workflow, "workflow_dispatch", "\njobs:")
                dispatch_input = self._input_block(dispatch, "trigger-category")
                self.assertIn("        options:\n          - manual\n          - scheduled-nightly\n", dispatch_input)
                start = workflow.index("    uses: ./.github/workflows/aws_gpu_tests.yml\n")
                call = workflow[start : workflow.index("    secrets:", start)]
                self.assertIn(f"      dependency-set: {dependency_set}\n", call)
                self.assertIn("      trigger-category: ${{ inputs.trigger-category }}\n", call)

    @staticmethod
    def _event_block(workflow: str, event: str, next_marker: str) -> str:
        start = workflow.index(f"  {event}:")
        end = workflow.index(next_marker, start)
        return workflow[start:end]

    @staticmethod
    def _input_block(event_block: str, name: str) -> str:
        start = event_block.index(f"      {name}:\n")
        lines = event_block[start:].splitlines(keepends=True)
        block = [lines[0]]
        for line in lines[1:]:
            indentation = len(line) - len(line.lstrip())
            if line.strip() and indentation <= 6:
                break
            block.append(line)
        return "".join(block)

    @staticmethod
    def _resource_tag_blocks(action: str) -> list[str]:
        blocks = []
        start = action.find("        aws-resource-tags: >\n")
        while start != -1:
            end = action.index("\n          ]", start) + len("\n          ]")
            blocks.append(action[start:end])
            start = action.find("        aws-resource-tags: >\n", end)
        return blocks

    @classmethod
    def _parse_resource_tags(cls, tags: str, trigger_category: str, workload: str) -> list[dict[str, str]]:
        substitutions = {
            "${{ github.repository }}": "newton-physics/newton",
            "${{ toJSON(inputs['trigger-category']) }}": json.dumps(trigger_category),
            "${{ toJSON(inputs.workload) }}": json.dumps(workload),
            "${{ github.run_id }}": "123456",
            "${{ github.run_attempt }}": "2",
        }
        for expression, value in substitutions.items():
            tags = tags.replace(expression, value)
        return json.loads(tags[tags.index("[") :])

    def test_leaf_workflows_define_attribution_contract(self):
        """Require each runner workflow to supply its attribution metadata."""
        for path, workload in WORKLOADS.items():
            with self.subTest(path=path):
                workflow = (ROOT / path).read_text(encoding="utf-8")
                call = self._event_block(workflow, "workflow_call", "  workflow_dispatch:")
                call_input = self._input_block(call, "trigger-category")
                self.assertIn("        required: true\n", call_input)
                self.assertIn("        type: string\n", call_input)

                dispatch = self._event_block(workflow, "workflow_dispatch", "\njobs:")
                dispatch_input = self._input_block(dispatch, "trigger-category")
                self.assertIn("        type: choice\n", dispatch_input)
                self.assertIn(
                    "        options:\n          - manual\n          - scheduled-nightly\n",
                    dispatch_input,
                )
                self.assertIn("        default: 'manual'\n", dispatch_input)

                self.assertIn("        uses: ./.github/actions/start-aws-gpu-runner\n", workflow)
                self.assertIn(f"          workload: {workload}\n", workflow)
                self.assertIn("          trigger-category: ${{ inputs.trigger-category }}\n", workflow)

    def test_runner_action_tags_every_launch(self):
        """Apply the same attribution tags to primary and fallback launches."""
        action = START_RUNNER_ACTION.read_text(encoding="utf-8")
        blocks = self._resource_tag_blocks(action)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0], blocks[1])
        expected_tags = (
            '"created-by", "Value": "github-actions-newton-role"',
            '"GitHub-Repository", "Value": "${{ github.repository }}"',
            '"Newton-Workload", "Value": ${{ toJSON(inputs.workload) }}',
            '"GitHub-Run-ID", "Value": "${{ github.run_id }}"',
            '"GitHub-Run-Attempt", "Value": "${{ github.run_attempt }}"',
        )
        for expected_tag in expected_tags:
            self.assertIn(expected_tag, blocks[0])

    def test_runner_action_reports_instance_on_cancellation(self):
        """Set the instance ID output even when the run is cancelled after launch."""
        action = START_RUNNER_ACTION.read_text(encoding="utf-8")
        start = action.index("    - name: Select launched runner\n")
        step = action[start : action.index("      run: |\n", start)]
        self.assertIn("      if: always()\n", step)
        for output in ("label", "ec2-instance-id", "region", "instance-type", "ready"):
            self.assertIn(f"    value: ${{{{ steps.select.outputs.{output} }}}}\n", action)

    def test_empty_fallback_input_disables_fallback(self):
        """Pass the fallback input through unchanged so an empty value disables fallback."""
        for path in WORKLOADS:
            workflow = (ROOT / path).read_text(encoding="utf-8")
            if "      fallback-instance-type:\n" not in workflow:
                continue
            with self.subTest(path=path):
                self.assertIn("  AWS_FALLBACK_INSTANCE_TYPE: ${{ inputs.fallback-instance-type }}\n", workflow)

    def test_trigger_category_is_json_encoded(self):
        """Preserve arbitrary trigger-category strings in resource tag JSON."""
        trigger_category = 'manual "quoted"\ncategory'
        action = START_RUNNER_ACTION.read_text(encoding="utf-8")
        for workload in WORKLOADS.values():
            with self.subTest(workload=workload):
                tags = self._parse_resource_tags(self._resource_tag_blocks(action)[0], trigger_category, workload)
                trigger_tag = next(tag for tag in tags if tag["Key"] == "Newton-Trigger")
                self.assertEqual(trigger_tag["Value"], trigger_category)
                workload_tag = next(tag for tag in tags if tag["Key"] == "Newton-Workload")
                self.assertEqual(workload_tag["Value"], workload)

    def test_callers_pass_expected_trigger_categories(self):
        """Map each runner caller to its normalized trigger category."""
        for path, (called_workflow, trigger) in REUSABLE_CALLERS.items():
            with self.subTest(path=path):
                workflow = (ROOT / path).read_text(encoding="utf-8")
                start = workflow.index(f"    uses: {called_workflow}\n")
                end = workflow.index("    secrets:", start)
                self.assertIn(f"      trigger-category: {trigger}\n", workflow[start:end])

        scheduled = (ROOT / ".github/workflows/scheduled_nightly.yml").read_text(encoding="utf-8")
        for called_workflow in SCHEDULED_CALLERS:
            with self.subTest(path=".github/workflows/scheduled_nightly.yml", workflow=called_workflow):
                dispatches = [
                    line
                    for line in scheduled.splitlines()
                    if f"dispatch_workflow_and_wait.py {called_workflow}" in line
                ]
                self.assertTrue(dispatches)
                for dispatch in dispatches:
                    self.assertIn('-f "inputs[trigger-category]=scheduled-nightly"', dispatch)


if __name__ == "__main__":
    unittest.main(verbosity=2)
