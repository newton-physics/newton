# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import itertools
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import warp as wp
from asv_runner.benchmarks.time import TimeBenchmark
from asv_runner.statistics import compute_stats

from newton.tests.unittest_utils import patch_sys_module

ASV_DIR = Path(__file__).parents[1]
ROOT = ASV_DIR.parent
BENCHMARK_DIR = ASV_DIR / "benchmarks"
sys.path.insert(0, str(ASV_DIR))
sys.path.insert(0, str(BENCHMARK_DIR))


_WARP_CONFIG_FIELDS = ("enable_backward", "log_level")
_WARP_CONFIG_BEFORE_BENCHMARK_IMPORTS = {name: getattr(wp.config, name) for name in _WARP_CONFIG_FIELDS}
_DEFERRED_WORKLOAD_MODULES = (
    "benchmark_kamino",
    "benchmark_mujoco",
    "newton.examples.basic.example_basic_urdf",
    "newton.examples.robot.example_robot_anymal_c_walk",
)
_DEFERRED_WORKLOAD_MODULES_BEFORE_IMPORT = {name: name in sys.modules for name in _DEFERRED_WORKLOAD_MODULES}

try:
    from benchmark_config import pr_gate_repeat
    from benchmark_metrics import SimulationMetrics
    from run_pr_benchmarks import build_pr_config, load_benchmark_patterns
    from simulation import (
        bench_anymal,
        bench_cloth,
        bench_contacts,
        bench_kamino,
        bench_mujoco,
        bench_quadruped_xpbd,
        bench_selection,
        bench_sensor_camera,
        bench_vbd_gradients,
    )

    _DEFERRED_WORKLOAD_MODULES_AFTER_METRIC_IMPORT = {name: name in sys.modules for name in _DEFERRED_WORKLOAD_MODULES}

    import benchmark_kamino
    from benchmark_kamino import DRLegsBenchmarkWorkload
    from benchmark_mujoco import Example as MuJoCoExample
    from setup import bench_model
finally:
    for _name, _value in _WARP_CONFIG_BEFORE_BENCHMARK_IMPORTS.items():
        setattr(wp.config, _name, _value)


class TestSimulationBenchmarks(unittest.TestCase):
    _discovery_cache: ClassVar[dict[bool, list[dict]]] = {}

    @classmethod
    def _discover_benchmarks(cls, *, pr_gate: bool) -> list[dict]:
        """Discover the ASV inventory in an isolated process."""
        if pr_gate not in cls._discovery_cache:
            script = (
                "import json; "
                "import warp as wp; "
                "wp.get_cuda_device_count = lambda: 1; "
                "from asv_runner.discovery import disc_benchmarks, update_sys_path; "
                f"root = {str(BENCHMARK_DIR)!r}; "
                "update_sys_path(root); "
                "benchmarks = disc_benchmarks(root); "
                "data = [{key: getattr(benchmark, key, None) "
                "for key in ('name', 'params', 'repeat', 'rounds', 'timeout', 'setup_cache_key')} "
                "for benchmark in benchmarks]; "
                "print('ASV_INVENTORY=' + json.dumps(data))"
            )
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            if pr_gate:
                env["NEWTON_ASV_PR_GATE"] = "1"
            else:
                env.pop("NEWTON_ASV_PR_GATE", None)
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode:
                raise AssertionError(result.stderr)
            payload = next(
                line.removeprefix("ASV_INVENTORY=")
                for line in result.stdout.splitlines()
                if line.startswith("ASV_INVENTORY=")
            )
            cls._discovery_cache[pr_gate] = json.loads(payload)
        return cls._discovery_cache[pr_gate]

    class _FakeArray:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def numpy(self):
            return self.values

    def _make_anymal_workload(self, root_y, root_z):
        state = SimpleNamespace(
            joint_q=self._FakeArray([0.0, root_y, root_z, 0.0, 0.0, 0.0, 1.0]),
            joint_qd=self._FakeArray([0.0] * 6),
            body_q=self._FakeArray([[0.0, root_y, root_z, 0.0, 0.0, 0.0, 1.0]]),
            body_qd=self._FakeArray([[0.0] * 6]),
        )
        return SimpleNamespace(state_0=state)

    def test_asv_runner_resolves_benchmark_support_modules(self):
        """Resolve shared modules through ASV's isolated import path."""
        script = (
            "import importlib; "
            "from asv_runner.discovery import update_sys_path; "
            f"update_sys_path({str(BENCHMARK_DIR)!r}); "
            "importlib.import_module('benchmarks.simulation.bench_cloth'); "
            "importlib.import_module('benchmarks.simulation.bench_contacts'); "
            "importlib.import_module('benchmarks.simulation.bench_selection')"
        )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["NEWTON_ASV_PR_GATE"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=BENCHMARK_DIR.parents[1],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_benchmark_imports_preserve_warp_config(self):
        """Preserve Warp global configuration across benchmark imports."""
        self.assertEqual(
            {name: getattr(wp.config, name) for name in _WARP_CONFIG_FIELDS},
            _WARP_CONFIG_BEFORE_BENCHMARK_IMPORTS,
        )

    def test_benchmark_modules_defer_workload_imports(self):
        """Defer workload-only imports until benchmark setup."""
        for name in _DEFERRED_WORKLOAD_MODULES:
            if not _DEFERRED_WORKLOAD_MODULES_BEFORE_IMPORT[name]:
                self.assertFalse(_DEFERRED_WORKLOAD_MODULES_AFTER_METRIC_IMPORT[name], name)

        self.assertFalse(hasattr(bench_anymal, "Example"))
        self.assertFalse(hasattr(bench_anymal, "newton"))
        self.assertFalse(hasattr(bench_kamino, "DRLegsBenchmarkWorkload"))
        self.assertFalse(hasattr(bench_kamino, "newton"))
        self.assertFalse(hasattr(bench_mujoco, "EventTracer"))
        self.assertFalse(hasattr(bench_mujoco, "Example"))
        self.assertFalse(hasattr(bench_quadruped_xpbd, "Example"))
        self.assertFalse(hasattr(bench_quadruped_xpbd, "newton"))

    def test_convex_benchmark_covers_types_and_scales(self):
        """Cover selector crossovers, duplicate-heavy hulls, and every convex type."""
        self.assertEqual(
            tuple(bench_contacts.FastConvexCollision.params[0]),
            (
                ("hulls", 56),
                ("hulls_duplicate", 192),
                ("mixed", 64),
                ("mixed", 153),
                ("mixed", 191),
                ("plane_hulls", 64),
                ("plane_hulls", 512),
                ("hulls_plane", 4),
                ("hulls_plane", 56),
                ("mixed_plane", 16),
                ("mixed_plane", 64),
                ("penetrating_hulls", 8),
                ("penetrating_large_hulls", 8),
                ("penetrating_large_hulls", 32),
                ("penetrating_large_hulls", 512),
                ("large_hulls", 8),
            ),
        )
        self.assertEqual(
            tuple(bench_contacts.SplitConvexCollision.params[0]),
            (("hulls_split", 4096), ("penetrating_split", 4096)),
        )
        self.assertEqual(
            {shape for pair in bench_contacts.MIXED_CONVEX_PAIR_TYPES for shape in pair},
            {"sphere", "box", "capsule", "ellipsoid", "cylinder", "cone", "hull"},
        )

        for vertex_count in bench_contacts.IRREGULAR_ROCK_VERTEX_COUNTS:
            with self.subTest(vertex_count=vertex_count):
                mesh = bench_contacts._make_irregular_rock(vertex_count, seed=100)
                self.assertEqual(len(mesh.vertices), vertex_count)
                self.assertEqual(len(mesh.indices), 6 * (vertex_count - 2))

        duplicate_mesh = bench_contacts._make_irregular_rock(10, seed=100, triangle_local_vertices=True)
        self.assertEqual(len(duplicate_mesh.vertices), len(duplicate_mesh.indices))
        self.assertEqual(len(np.unique(duplicate_mesh.vertices, axis=0)), 10)

    def test_convex_benchmark_scenes_overlap_as_described(self):
        """Build hulls of the stated sizes, overlapping deeply or slightly as each case describes."""
        hull_type = int(bench_contacts.newton.GeoType.CONVEX_MESH)
        box_type = int(bench_contacts.newton.GeoType.BOX)
        for scene, vertex_count in (("penetrating_hulls", 64), ("penetrating_large_hulls", 512)):
            with self.subTest(scene=scene):
                model = bench_contacts._build_fast_convex_scene(scene, 1)
                self.assertTrue(np.all(model.shape_type.numpy() == hull_type))
                self.assertEqual({len(mesh.vertices) for mesh in model.shape_source}, {vertex_count})
                # Pair centers 0.3 m apart are well inside the 0.8 m rock diameter.
                positions = model.body_q.numpy()[:, :3]
                self.assertTrue(np.allclose(np.linalg.norm(positions[1::2] - positions[0::2], axis=1), 0.3, atol=0.05))
                # The jagged rocks are not convex, so they keep exhaustive support.
                self.assertEqual(model._convex_support_lut.shape[0], 1)  # placeholder only

        model = bench_contacts._build_fast_convex_scene("large_hulls", 1)
        self.assertEqual(model.shape_type.numpy().tolist(), [box_type, hull_type])
        sphere = model.shape_source[1]
        # The sphere hull is cooked for accelerated support.
        self.assertGreater(model._convex_support_lut.shape[0], 1)
        self.assertEqual(len(sphere.vertices), bench_contacts.LARGE_HULL_RINGS * bench_contacts.LARGE_HULL_SEGMENTS + 2)
        # The hull overlaps the box face by a few millimeters.
        radius = float(np.max(np.linalg.norm(sphere.vertices, axis=1)))
        gap = float(model.body_q.numpy()[1, 0] - model.body_q.numpy()[0, 0]) - 0.48 - radius
        self.assertLess(gap, 0.0)
        self.assertGreater(gap, -0.01)

    def test_nightly_collision_benchmarks_cover_distinct_pipeline_paths(self):
        """Keep broad-phase, complex-contact, and MuJoCo Warp scene coverage in separate nightly results."""
        self.assertEqual(
            tuple(bench_contacts.BroadPhaseCollision.params[0]),
            (("sap", 10_000), ("nxn", 1_000), ("explicit", 10_000)),
        )
        self.assertFalse(bench_contacts.BroadPhaseCollision.__name__.startswith("Fast"))
        self.assertFalse(bench_contacts.ComplexContactCollision.__name__.startswith("Fast"))
        self.assertEqual(
            tuple(bench_contacts.ComplexContactCollision.params[0]),
            ("mesh_convex", "mesh_sdf", "mesh_sparse", "mesh_flyby", "parallel_cylinders"),
        )

        robot_benchmark = "simulation.bench_robot_collision.MuJoCoWarpSceneCollision.time_collide"
        benchmark_names = (
            "simulation.bench_contacts.BroadPhaseCollision.time_collide",
            "simulation.bench_contacts.ComplexContactCollision.time_collide",
            robot_benchmark,
        )
        inventory = {entry["name"]: entry["params"] for entry in self._discover_benchmarks(pr_gate=False)}
        self.assertIn(robot_benchmark, inventory)
        self.assertEqual(inventory[robot_benchmark], [["'aloha_pot'", "'unitree_g1_flat'"]])
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        for benchmark_name in benchmark_names:
            self.assertIn(benchmark_name, inventory)
            names = [benchmark_name] + [
                f"{benchmark_name}({', '.join(case)})" for case in itertools.product(*inventory[benchmark_name])
            ]
            for name in names:
                self.assertFalse(any(pattern.search(name) for pattern in patterns), name)

    def test_steel_benchmarks_stay_out_of_pr_gate(self):
        """Discover every Steel benchmark and keep them all out of the PR gate."""
        benchmark_names = (
            "simulation.bench_steel.SteelFrictionPatches.time_simulate",
            "simulation.bench_steel.SteelFrictionPatchBuild.time_build",
            "simulation.bench_steel.SteelFrictionPair.time_pair_update",
            "simulation.bench_steel.SteelContactTorsionPreparation.time_prepare",
        )
        inventory = {entry["name"]: entry["params"] for entry in self._discover_benchmarks(pr_gate=False)}
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        for benchmark_name in benchmark_names:
            with self.subTest(benchmark_name=benchmark_name):
                self.assertIn(benchmark_name, inventory)
                # ASV also matches --bench against each parameterized name, e.g. "name(4, 'patch')".
                names = [benchmark_name] + [
                    f"{benchmark_name}({', '.join(case)})" for case in itertools.product(*inventory[benchmark_name])
                ]
                self.assertGreater(len(names), 1)
                for name in names:
                    self.assertFalse(any(pattern.search(name) for pattern in patterns), name)

    def test_deformable_rigid_collision_benchmarks_stay_out_of_pr_gate(self):
        """Keep nightly collisions out of the gate with finite timing statistics."""
        benchmark_names = (
            "simulation.bench_cloth.DeformableRigidCollision.time_collide",
            "simulation.bench_cloth.DeformableRigidMeshBackendScaling.time_simulate",
            "simulation.bench_cloth.DeformableRigidCollisionScale.time_collide",
        )
        inventory = {entry["name"]: entry for entry in self._discover_benchmarks(pr_gate=False)}
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        for benchmark_name in benchmark_names:
            with self.subTest(benchmark_name=benchmark_name):
                self.assertIn(benchmark_name, inventory)
                self.assertFalse(any(pattern.search(benchmark_name) for pattern in patterns))
                benchmark = inventory[benchmark_name]
                sample_count = benchmark["rounds"] * benchmark["repeat"]
                samples = [0.01 + 0.001 * index for index in range(sample_count)]
                _, stats = compute_stats(samples, number=1)
                self.assertTrue(np.isfinite([stats["ci_99_a"], stats["ci_99_b"]]).all())
        coarse_name = "simulation.bench_cloth.FastDeformableRigidCoarseCloth.time_collide"
        self.assertIn(coarse_name, inventory)
        self.assertEqual(inventory[coarse_name]["rounds"], 2)
        self.assertTrue(any(pattern.search(coarse_name) for pattern in patterns))
        self.assertEqual(
            {case[1] for case in bench_cloth.FastDeformableRigidCoarseCloth.params[0]},
            {"box", "capsule", "mesh"},
        )
        vbd_name = "simulation.bench_cloth.FastDeformableRigidCoarseClothVBD.time_simulate"
        self.assertIn(vbd_name, inventory)
        self.assertEqual(inventory[vbd_name]["rounds"], 2)
        self.assertTrue(any(pattern.search(vbd_name) for pattern in patterns))
        self.assertIn(
            ("box_coarse_cloth_256", "box", 8, 256, 1, False),
            bench_cloth.FastDeformableRigidCoarseClothVBD.params[0],
        )

    def test_sdf_mesh_backend_benchmarks_repeat_mesh_cases(self):
        """Repeat only existing mesh cases with the "sdf" back-end and skip revisions without it."""
        inventory = {entry["name"] for entry in self._discover_benchmarks(pr_gate=True)}
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        for benchmark, base, method in (
            (
                bench_cloth.FastDeformableRigidCoarseClothSdfMesh,
                bench_cloth.FastDeformableRigidCoarseCloth,
                "time_collide",
            ),
            (
                bench_cloth.FastDeformableRigidCoarseClothVBDSdfMesh,
                bench_cloth.FastDeformableRigidCoarseClothVBD,
                "time_simulate",
            ),
        ):
            with self.subTest(benchmark=benchmark.__name__):
                name = f"simulation.bench_cloth.{benchmark.__name__}.{method}"
                self.assertIn(name, inventory)
                self.assertTrue(any(pattern.search(name) for pattern in patterns))
                self.assertEqual(base.mesh_backend, "bvh")
                self.assertEqual(benchmark.mesh_backend, "sdf")
                cases = benchmark.params[0]
                self.assertTrue(cases)
                self.assertLessEqual(set(cases), set(base.params[0]))
                self.assertEqual({case[1] for case in cases}, {"mesh"})

        scaling = bench_cloth.DeformableRigidMeshBackendScaling
        self.assertEqual(scaling.params[3], ("bvh", "sdf"))
        self.assertEqual(scaling.param_names, ["cloth_particles", "rigid_triangles", "contact", "mesh_backend"])
        self.assertLessEqual(set(bench_cloth.WRAPPED_CLOTH_SOFT_CONTACT_MAX), set(itertools.product(*scaling.params)))

        benchmark = bench_cloth.FastDeformableRigidCoarseClothSdfMesh()
        self.assertEqual(bench_cloth.DeformableRigidCollision()._mesh_backend_args(), {})
        self.assertEqual(benchmark._mesh_backend_args(), {"rigid_soft_full_surface_mesh_backend": "sdf"})

        class PipelineWithoutBackendArgument:
            def __init__(self, model, enable_rigid_soft_full_surface_contact=False):
                pass

        with patch.object(bench_cloth.newton, "CollisionPipeline", PipelineWithoutBackendArgument):
            self.assertEqual(bench_cloth.DeformableRigidCollision()._mesh_backend_args(), {})
            with self.assertRaises(bench_cloth.SkipNotImplemented):
                benchmark._mesh_backend_args()

    def test_deformable_rigid_benchmark_rejects_overflow(self):
        """Reject each truncated contact stream but allow exactly full buffers."""
        benchmark = bench_cloth.DeformableRigidCollision()
        benchmark.pipeline = SimpleNamespace(broad_phase_pair_count=self._FakeArray([8]), shape_pairs_max=8)
        benchmark.contacts = SimpleNamespace(
            rigid_contact_count=self._FakeArray([8]),
            rigid_contact_max=8,
            soft_contact_count=self._FakeArray([8]),
            soft_contact_max=8,
        )
        benchmark._verify_contact_capacity()
        for label, counter in (
            ("candidate pairs", benchmark.pipeline.broad_phase_pair_count),
            ("rigid contacts", benchmark.contacts.rigid_contact_count),
            ("soft contacts", benchmark.contacts.soft_contact_count),
        ):
            with self.subTest(counter=label):
                counter.values[0] = 9
                with self.assertRaisesRegex(RuntimeError, f"overflows {label}: 9 > 8"):
                    benchmark._verify_contact_capacity()
                counter.values[0] = 8

    def test_deformable_collision_benchmark_is_in_pr_gate(self):
        """Keep the large-scene deformable collision benchmark in the PR gate."""
        benchmark_name = "simulation.bench_cloth.FastDeformableSelfCollision.time_detect"
        inventory = {entry["name"] for entry in self._discover_benchmarks(pr_gate=True)}
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        self.assertIn(benchmark_name, inventory)
        self.assertTrue(any(pattern.search(benchmark_name) for pattern in patterns), benchmark_name)

    def test_vbd_gradient_benchmark_replay(self):
        """Start every sample from the same beam and clear gradients before timing backward."""
        if not wp.get_cuda_device_count() or not wp.is_mempool_enabled("cuda:0"):
            self.skipTest("CUDA graph capture requires a CUDA device with a memory pool")

        workload = bench_vbd_gradients.VBDGradients()
        reference = None
        with patch.object(wp.config, "enable_backward", False):
            with patch_sys_module("newton._src.solvers.vbd.particle_derivatives", None):
                workload.setup(1, 1, 2, "forward")
                for phase in ("recorded_forward", "backward"):
                    with self.subTest(phase=phase), self.assertRaises(bench_vbd_gradients.SkipNotImplemented):
                        workload.setup(1, 1, 2, phase)

            for phase, sample in itertools.product(("forward", "recorded_forward", "backward"), range(2)):
                with self.subTest(phase=phase, sample=sample):
                    args = 1, 1, 2, phase
                    workload.setup(*args)
                    self.assertFalse(wp.config.enable_backward)
                    model = workload.model
                    self.assertEqual(model.requires_grad, phase != "forward")
                    initial = model.particle_q.numpy()
                    np.testing.assert_array_equal(workload.states[0].particle_q.numpy(), initial)
                    if phase == "backward":
                        np.testing.assert_array_equal(model.tet_materials.grad.numpy(), 0.0)
                    else:
                        # A missing replay would otherwise leave the warmup result in place.
                        workload.states[-1].particle_q.zero_()

                    workload.time_rollout(*args)
                    positions = workload.states[-1].particle_q.numpy()
                    if reference is None:
                        self.assertFalse(np.array_equal(positions, initial))
                        reference = positions
                    else:
                        np.testing.assert_array_equal(positions, reference)
                    if phase == "backward":
                        self.assertGreater(np.linalg.norm(model.tet_materials.grad.numpy()), 0.0)

    def test_fast_kitchen_g1_validates_kitchen_body_count(self):
        """Validate the configured kitchen body count at runtime."""
        benchmark = bench_mujoco.FastKitchenG1()
        world_count = benchmark.params[0][0]
        kitchen_workload = SimpleNamespace(
            model=SimpleNamespace(body_count=benchmark.expected_bodies_per_world * world_count),
            test_final=Mock(),
        )
        benchmark._validate_workload(kitchen_workload, world_count)
        kitchen_workload.test_final.assert_called_once_with()

        incomplete_kitchen_workload = SimpleNamespace(
            model=SimpleNamespace(body_count=(benchmark.expected_bodies_per_world - 1) * world_count),
            test_final=Mock(),
        )
        with self.assertRaisesRegex(RuntimeError, "bodies per world for kitchen"):
            benchmark._validate_workload(incomplete_kitchen_workload, world_count)

    def test_random_init_stays_in_limits_and_matches_targets(self):
        """Keep randomized poses from saturating the joint drives."""
        world_count, root_coords, root_dofs = 3, 7, 6

        def build_and_check(target_name, target_start):
            builder = MuJoCoExample.create_model_builder("humanoid", world_count, randomize=True, seed=123)
            joint_q = np.array(builder.joint_q).reshape(world_count, -1)[:, root_coords:]
            target = np.array(getattr(builder, target_name)).reshape(world_count, -1)[:, target_start:]
            lower = np.array(builder.joint_limit_lower).reshape(world_count, -1)[:, root_dofs:]
            upper = np.array(builder.joint_limit_upper).reshape(world_count, -1)[:, root_dofs:]

            self.assertTrue(np.all(joint_q >= lower) and np.all(joint_q <= upper))
            np.testing.assert_array_equal(target, joint_q)
            self.assertFalse(np.array_equal(joint_q[0], joint_q[1]))

        build_and_check("joint_target_q", root_coords)
        # Older Newton revisions keep the position targets in dof layout; the velocity targets stand in for them.
        with patch("benchmark_mujoco._target_q", lambda owner: owner.joint_target_qd):
            build_and_check("joint_target_qd", root_dofs)

    def test_mujoco_step_falls_back_when_cuda_graph_is_unavailable(self):
        """Fall back to eager MuJoCo stepping without a captured graph."""
        example = MuJoCoExample.__new__(MuJoCoExample)
        example.actuation = "None"
        example.use_cuda_graph = True
        example.graph = None
        example.simulate = Mock()
        example.benchmark_time = 0.0
        example.sim_time = 0.0
        example.frame_dt = 0.01

        with (
            patch("benchmark_mujoco.time.perf_counter", side_effect=(1.0, 1.25)),
            patch.object(bench_mujoco.wp, "synchronize_device"),
            patch.object(bench_mujoco.wp, "capture_launch") as capture_launch,
        ):
            example.step()

        example.simulate.assert_called_once_with()
        capture_launch.assert_not_called()
        self.assertEqual(example.benchmark_time, 0.25)
        self.assertEqual(example.sim_time, 0.01)

    def test_mujoco_contact_observables_only_update_on_last_substep(self):
        """Pass final-substep contact observables to the sensor without legacy exports."""
        for substeps in (1, 2, 3):
            with self.subTest(substeps=substeps):
                example = MuJoCoExample.__new__(MuJoCoExample)
                example.sim_substeps = substeps
                example.sim_dt = 0.01
                example.state_0, example.state_1 = Mock(), Mock()
                example.control = Mock()
                example.contacts = Mock()
                example.solver = Mock()
                example.sensor_contact = Mock()
                example.solver_observables = Mock()

                example.simulate()

                self.assertEqual(example.solver.step.call_count, substeps)
                for step_call in example.solver.step.call_args_list[:-1]:
                    self.assertEqual(step_call.kwargs, {})
                self.assertEqual(example.solver.step.call_args.kwargs, {"observables": example.solver_observables})
                example.sensor_contact.update.assert_called_once_with(
                    example.state_0, example.contacts, observables=example.solver_observables
                )
                example.solver.update_contacts.assert_not_called()

    def test_mujoco_benchmark_supports_sensorless_steps(self):
        """Keep sensorless workloads free of observable requests and contact exports."""
        for substeps in (1, 2, 3):
            with self.subTest(substeps=substeps):
                example = MuJoCoExample.__new__(MuJoCoExample)
                example.sim_substeps = substeps
                example.sim_dt = 0.01
                example.state_0, example.state_1 = Mock(), Mock()
                example.control = Mock()
                example.contacts = None
                example.solver = Mock()
                example.sensor_contact = None
                example.solver_observables = None

                example.simulate()

                self.assertEqual(example.solver.step.call_count, example.sim_substeps)
                for step_call in example.solver.step.call_args_list:
                    self.assertEqual(step_call.kwargs, {})
                example.solver.update_contacts.assert_not_called()

    def test_mujoco_kpi_requires_cuda_graph(self):
        """Reject KPI workloads that fail CUDA graph capture."""
        benchmark = bench_mujoco.FastCartpole()
        with (
            patch("benchmark_mujoco.Example", return_value=SimpleNamespace(graph=None)),
            self.assertRaisesRegex(RuntimeError, "requires CUDA graph capture"),
        ):
            benchmark._create_workload(Mock(), world_count=1)

    def test_mujoco_metrics_include_solver_iterations(self):
        """Publish mean and maximum MuJoCo solver iterations."""
        benchmark = bench_mujoco.FastCartpole()
        workloads = []

        class FakeArray:
            def __init__(self, values):
                self.values = np.asarray(values)

            def numpy(self):
                return self.values

        def collect_metrics(**kwargs):
            for values in ([2, 4], [1, 5]):
                workload = SimpleNamespace(
                    solver=SimpleNamespace(mjw_data=SimpleNamespace(solver_niter=FakeArray(values))),
                    test_final=Mock(),
                )
                workloads.append(workload)
                kwargs["validate"](workload)
            return SimulationMetrics(1.0, 2.0, 3.0, 4.0, 5.0, 0.01, 2)

        with (
            patch.object(bench_mujoco.wp, "get_cuda_device_count", return_value=1),
            patch.object(MuJoCoExample, "create_model_builder", return_value=Mock()),
            patch.object(bench_mujoco, "collect_simulation_metrics", side_effect=collect_metrics),
        ):
            metrics = benchmark._collect_metrics()[8192]

        self.assertTrue(all(workload.test_final.call_count == 1 for workload in workloads))
        self.assertEqual(metrics.solver_niter_mean, 3.0)
        self.assertEqual(metrics.solver_niter_max, 5.0)

    def test_initialize_kpis_discard_a_matching_warmup_sample(self):
        """Warm each measured configuration and exclude its first sample from the phase averages."""
        cases = []

        def create_example(**kwargs):
            self.assertFalse(kwargs["randomize"])
            case = (kwargs["robot"], kwargs["world_count"])
            scale = 100.0 if case not in cases else 1.0
            cases.append(case)
            kwargs["startup_phase_times"].update(
                model=4.0 * scale, replication=1.0 * scale, finalize=2.0 * scale, solver=3.0 * scale
            )
            return SimpleNamespace(graph=object(), step=Mock())

        model = bench_model.KpiInitializeModel()
        robots = ("humanoid", "g1", "cartpole", "ant")
        world_counts = (256, 8192)
        with (
            patch.object(bench_model._KpiInitialize, "params", (robots, world_counts)),
            patch.object(bench_model.wp, "get_cuda_device_count", return_value=1),
            patch.object(bench_model, "Example", side_effect=create_example),
            patch("benchmark_metrics.wp.synchronize_device"),
        ):
            metrics = model.setup_cache()

        self.assertEqual(
            cases,
            [(robot, count) for robot in robots for count in world_counts for _ in range(model.samples + 1)],
        )
        self.assertEqual(set(metrics), {(robot, count) for robot in robots for count in world_counts})
        for robot, count in metrics:
            with self.subTest(robot=robot, world_count=count):
                self.assertEqual(model.track_initialize_model(metrics, robot, count), 4.0)
                self.assertEqual(model.track_mean_replication_time(metrics, robot, count), 1.0)
                self.assertEqual(model.track_mean_finalize_time(metrics, robot, count), 2.0)
                self.assertGreater(model.track_mean_startup_time(metrics, robot, count), 0.0)
                self.assertEqual(bench_model.KpiInitializeSolver().track_initialize_solver(metrics, robot, count), 3.0)

    def test_initialize_kpis_share_one_cache(self):
        """Collect the model and solver KPIs once, since ASV shares an inherited ``setup_cache``."""
        inventory = {entry["name"]: entry for entry in self._discover_benchmarks(pr_gate=False)}
        model_key, solver_key = (
            inventory[f"setup.bench_model.KpiInitialize{kind}.track_initialize_{kind.lower()}"]["setup_cache_key"]
            for kind in ("Model", "Solver")
        )
        self.assertIsNotNone(model_key)
        self.assertEqual(model_key, solver_key)

    def test_large_world_startup_phases(self):
        """Include finalization in model time and collision setup in solver time."""
        benchmark = bench_model.KpiInitializeModelLargeWorld()
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds
            return Mock()

        builder = Mock()
        builder.add_body.side_effect = lambda **kwargs: advance(1.0)
        builder.finalize.side_effect = lambda: advance(2.0)
        phases = {}
        with (
            patch.object(bench_model.newton, "ModelBuilder", return_value=builder),
            patch.object(bench_model.newton.Mesh, "create_box"),
            patch.object(bench_model.newton, "CollisionPipeline", side_effect=lambda *args, **kwargs: advance(3.0)),
            patch.object(bench_model, "SolverXPBD", side_effect=lambda *args: advance(4.0)),
            patch("time.perf_counter", side_effect=lambda: clock[0]),
            patch.object(wp, "synchronize_device", side_effect=lambda: advance(0.5)),
        ):
            benchmark._initialize(4, phases)

        self.assertEqual(phases, {"finalize": 2.5, "model": 7.0, "solver": 7.5})

    def test_large_world_startup_cache_excludes_warmup(self):
        """Average matching warm samples and expose each initialization metric."""
        benchmark = bench_model.KpiInitializeModelLargeWorld()
        cases = []
        clock = [0.0]

        def initialize(shape_count, phase_times=None):
            cases.append(shape_count)
            clock[0] += 100.0 if phase_times is None else 10.0
            if phase_times is not None:
                scale = len(cases) - 2
                phase_times.update(model=4.0 * scale, finalize=2.0 * scale, solver=3.0 * scale)
            return Mock(), Mock(), Mock()

        with (
            patch.object(benchmark, "_initialize", side_effect=initialize),
            patch.object(wp, "get_cuda_device_count", return_value=1),
            patch.object(wp, "ScopedDevice"),
            patch.object(wp, "synchronize_device"),
            patch("time.perf_counter", side_effect=lambda: clock[0]),
        ):
            metrics = benchmark.setup_cache()

        self.assertEqual(cases, [4, 10000, 10000, 10000, 10000])
        self.assertEqual(benchmark.track_initialize_model(metrics), 8.0)
        self.assertEqual(benchmark.track_mean_finalize_time(metrics), 4.0)
        self.assertEqual(benchmark.track_initialize_solver(metrics), 6.0)
        self.assertEqual(benchmark.track_mean_startup_time(metrics), 10.0)

    def test_large_world_cpu_memory_accepts_startup_cache(self):
        """Warm only CPU without CUDA and accept optional cached timing metrics."""
        benchmark = bench_model.KpiInitializeModelLargeWorld()
        with (
            patch.object(benchmark, "_initialize", return_value=(Mock(), Mock(), Mock())) as initialize,
            patch.object(wp, "get_cuda_device_count", return_value=0),
            patch.object(wp, "ScopedDevice") as scoped_device,
            patch.object(wp, "synchronize_device"),
        ):
            self.assertIsNone(benchmark.setup_cache())
            initialize.assert_called_once_with(4)
            scoped_device.assert_called_once_with("cpu")
            for metrics in (None, {"model": 1.0}):
                benchmark.peakmem_initialize_model_cpu(metrics)
            self.assertEqual(initialize.call_count, 3)
            self.assertEqual(initialize.call_args.args, (10000,))

    def test_large_world_startup_metrics_share_one_cache(self):
        """Discover the phase metrics and CPU peak memory with a shared startup cache."""
        prefix = "setup.bench_model.KpiInitializeModelLargeWorld."
        inventory = {
            entry["name"].removeprefix(prefix): entry
            for entry in self._discover_benchmarks(pr_gate=False)
            if entry["name"].startswith(prefix)
        }
        self.assertEqual(
            set(inventory),
            {
                "track_initialize_model",
                "track_mean_finalize_time",
                "track_initialize_solver",
                "track_mean_startup_time",
                "peakmem_initialize_model_cpu",
            },
        )
        cache_keys = {entry["setup_cache_key"] for entry in inventory.values()}
        self.assertEqual(len(cache_keys), 1)
        self.assertNotIn(None, cache_keys)

    def test_metric_setup_caches_skip_without_cuda(self):
        """Skip metric caches without constructing CPU workloads."""
        with (
            patch.object(bench_mujoco.wp, "get_cuda_device_count", return_value=0),
            patch.object(MuJoCoExample, "create_model_builder") as create_mujoco_builder,
            patch.object(DRLegsBenchmarkWorkload, "create_model_builder") as create_kamino_builder,
            patch.object(bench_anymal, "_create_example") as create_anymal,
            patch.object(bench_quadruped_xpbd, "_create_example") as create_quadruped,
        ):
            self.assertIsNone(bench_mujoco.FastCartpole().setup_cache())
            self.assertIsNone(bench_model.KpiInitializeModel().setup_cache())
            self.assertIsNone(bench_kamino.KpiDRLegs().setup_cache())
            self.assertIsNone(bench_anymal.FastMetricsExampleAnymalPretrained().setup_cache())
            self.assertIsNone(bench_quadruped_xpbd.FastMetricsExampleQuadrupedXPBD().setup_cache())

        create_mujoco_builder.assert_not_called()
        create_kamino_builder.assert_not_called()
        create_anymal.assert_not_called()
        create_quadruped.assert_not_called()

    def test_cold_benchmark_timeouts(self):
        """Allow cold kernel compilation before timing the workloads."""
        config = json.loads((BENCHMARK_DIR.parents[1] / "asv.conf.json").read_text(encoding="utf-8"))
        self.assertGreater(bench_kamino.KpiDRLegs.setup_cache.timeout, config["default_benchmark_timeout"])
        inventory = {b["name"]: b for b in self._discover_benchmarks(pr_gate=True)}
        convex = inventory["simulation.bench_contacts.FastConvexCollision.time_collide"]
        self.assertGreater(convex["timeout"] or config["default_benchmark_timeout"], 794)

    def test_fast_dr_legs_solver_does_not_import_torch(self):
        """Construct the fast DR Legs solver without importing PyTorch."""
        config_cls = benchmark_kamino.newton.solvers.SolverKamino.Config
        with (
            patch.dict(sys.modules, {"torch": None}),
            patch.object(benchmark_kamino.newton.solvers, "SolverKamino") as solver_cls,
            patch.object(benchmark_kamino.newton, "CollisionPipeline") as pipeline_cls,
        ):
            solver_cls.Config = config_cls
            DRLegsBenchmarkWorkload.create_solver(Mock(), 0.005)

        solver_cls.assert_called_once()
        self.assertIs(solver_cls.call_args.kwargs["collision_pipeline"], pipeline_cls.return_value)

    def test_g1_scc_remains_available_outside_pr_gate(self):
        """Keep small and large G1 batches outside the PR gate with bounded sampling."""
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        for pr_gate in (False, True):
            inventory = self._discover_benchmarks(pr_gate=pr_gate)
            benchmarks = [benchmark for benchmark in inventory if "G1SCC" in benchmark["name"]]
            self.assertEqual(len(benchmarks), 1)
            benchmark = benchmarks[0]
            self.assertFalse(any(pattern.search(benchmark["name"]) for pattern in patterns))
            self.assertEqual(benchmark["params"], [["4", "512"]])
            self.assertEqual((benchmark["rounds"], benchmark["repeat"]), (1, 3))

    def test_g1_scc_builds_once_per_world_count(self):
        """Avoid rebuilding and warming G1 for each ASV timing sample."""
        workload = bench_kamino.G1SCC()
        with (
            patch("newton.examples.robot.example_robot_g1.Example") as example_cls,
            patch.object(wp, "get_cuda_device_count", return_value=1),
            patch.object(wp, "ScopedDevice"),
            patch.object(wp, "synchronize_device"),
        ):
            benchmark = TimeBenchmark("time_simulate", workload.time_simulate, [workload])
            benchmark.set_param_idx(0)
            benchmark.do_setup()
            result = benchmark.do_run()
            benchmark.do_teardown()

            self.assertEqual(len(result["samples"]), 3)
            self.assertEqual(example_cls.call_count, 1)
            self.assertEqual(example_cls.return_value.step.call_count, 100 + 3 * 200)
            self.assertEqual(example_cls.return_value.test_final.call_count, 3)

            workload.setup(512)
            self.assertEqual(example_cls.call_count, 2)
            with patch.object(wp, "get_cuda_device_count", return_value=0):
                with self.assertRaises(NotImplementedError):
                    workload.setup(512)

    def test_aws_benchmark_comparison_gates_only_runtime_metrics(self):
        """Gate discovered PR runtimes while retaining dashboard-only metrics."""
        workflow_path = ROOT / ".github" / "workflows" / "aws_gpu_benchmarks.yml"
        workflow = workflow_path.read_text(encoding="utf-8")
        self.assertIn("uv run --no-project asv/run_pr_benchmarks.py", workflow)
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        inventory = {benchmark["name"]: benchmark for benchmark in self._discover_benchmarks(pr_gate=False)}

        blocking_benchmarks = (
            "simulation.bench_reset.FastPartialResetStepHumanoidMuJoCo.time_reset_and_first_step",
            "simulation.bench_mujoco.FastG1.track_simulate",
            "simulation.bench_mujoco.FastG1.track_p95_step_time",
            "simulation.bench_anymal.FastMetricsExampleAnymalPretrained.track_mean_world_step_time",
            "simulation.bench_teleop_mujoco.FastTeleopMuJoCo.time_teleop_loop",
            "simulation.bench_teleop_mujoco.FastTeleopMuJoCo.track_p95_loop_ms",
            "simulation.bench_kamino.FastMetricsDRLegs.track_mean_world_step_time",
            "setup.bench_model.FastInitializeViewerGL.time_initialize_renderer",
            "simulation.bench_viewer.FastViewerGL.time_rendering_frame",
            "simulation.bench_mujoco.FastAllegro.track_p95_step_time",
            "simulation.bench_mujoco.FastAllegro.track_simulate",
            "simulation.bench_sensor_camera.FastSensorCamera.track_render_color_depth",
            "simulation.bench_sensor_camera.FastSensorCameraCloth.track_render_color_depth",
            "simulation.bench_inverse_dynamics.FastInverseDynamics.time_eval_inverse_dynamics_force",
        )
        dashboard_benchmarks = (
            "simulation.bench_reset.FullResetHumanoidMuJoCo.time_reset",
            "simulation.bench_mujoco.FastG1.track_solver_niter_mean",
            "simulation.bench_mujoco.FastG1.track_solver_niter_max",
            "simulation.bench_mujoco.FastG1.track_simulation_steps_per_second",
            "simulation.bench_mujoco.FastG1.track_real_time_factor",
            "simulation.bench_mujoco.FastG1.track_steady_state_gpu_memory",
            "simulation.bench_mujoco.FastG1.track_sim_dt",
            "simulation.bench_mujoco.FastG1.track_sim_substeps",
            "simulation.bench_mujoco.FastNewtonOverheadG1.track_simulate",
            "setup.bench_model.KpiInitializeModel.track_initialize_model",
            "setup.bench_model.KpiInitializeModel.track_mean_replication_time",
            "setup.bench_model.KpiInitializeModel.track_mean_finalize_time",
            "setup.bench_model.KpiInitializeModel.track_mean_startup_time",
            "setup.bench_model.KpiInitializeSolver.track_initialize_solver",
            "simulation.bench_teleop_mujoco.TeleopMuJoCo.track_frame_overrun_pct",
            "simulation.bench_teleop_mujoco.FastTeleopMuJoCo.track_mean_loop_ms",
            "simulation.bench_actuators.ActuatorG1.time_step",
        )

        for benchmark in blocking_benchmarks + dashboard_benchmarks:
            self.assertIn(benchmark, inventory)
        self.assertEqual(inventory["simulation.bench_mujoco.FastG1.track_simulate"]["params"], [["8192"]])
        for benchmark in blocking_benchmarks:
            with self.subTest(benchmark=benchmark):
                self.assertTrue(any(pattern.search(benchmark) for pattern in patterns), benchmark)
        for benchmark in dashboard_benchmarks:
            with self.subTest(benchmark=benchmark):
                self.assertFalse(any(pattern.search(benchmark) for pattern in patterns), benchmark)

    def test_pr_gate_caps_repeats_without_dropping_cases(self):
        """Keep full workloads with two timing samples per round in the PR gate."""
        cases = (
            (bench_selection.FastExampleSelectionCartpoleMuJoCo, 10),
            (bench_contacts.FastConvexCollision, 5),
        )
        for benchmark_cls, full_repeat in cases:
            with self.subTest(benchmark=benchmark_cls.__name__):
                self.assertEqual(benchmark_cls.repeat, pr_gate_repeat(full_repeat))
                with patch.dict("os.environ", {"NEWTON_ASV_PR_GATE": "1"}):
                    self.assertEqual(pr_gate_repeat(full_repeat), 2)
                with patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(pr_gate_repeat(full_repeat), full_repeat)

    def test_pr_gate_sample_counts_can_reach_significance(self):
        """Sample ViewerGL across processes and avoid ASV's six-sample blind spot."""
        patterns = tuple(re.compile(selection) for selection in load_benchmark_patterns())
        checked = 0
        for benchmark in self._discover_benchmarks(pr_gate=True):
            name, repeat = benchmark["name"], benchmark["repeat"]
            if ".time_" not in name or not any(pattern.search(name) for pattern in patterns):
                continue
            with self.subTest(benchmark=name):
                if "ViewerGL." in name:
                    self.assertEqual((benchmark["rounds"], repeat), (2, 2))
                if not isinstance(repeat, int) or repeat <= 0:
                    continue  # ASV picks the sample count at run time.
                checked += 1
                # At 6 vs 6 the smallest Mann-Whitney p-value, 2/924, exceeds ASV's 0.002 threshold.
                self.assertNotEqual(repeat * benchmark["rounds"], 6)
        self.assertGreater(checked, 0)

    def test_fast_allegro_uses_representative_pr_workload(self):
        """Keep Allegro coverage while reducing duplicated PR sampling."""
        benchmark = bench_mujoco.FastAllegro()
        self.assertEqual((benchmark.num_frames, benchmark.samples), (300, 2))

        with (
            patch.dict("os.environ", {"NEWTON_ASV_PR_GATE": "1"}),
            patch.object(benchmark, "_collect_metrics", return_value={}) as collect_metrics,
        ):
            self.assertEqual(benchmark.setup_cache(), {})

        self.assertEqual((benchmark.num_frames, benchmark.samples), (200, 1))
        collect_metrics.assert_called_once_with()

    def test_pr_asv_config_only_omits_torch(self):
        """Derive the PR environment from the full ASV dependency pins."""
        full_config = json.loads((ROOT / "asv.conf.json").read_text(encoding="utf-8"))
        pr_config = build_pr_config()

        for config in (full_config, pr_config):
            commands = config["install_command"]
            pinned_stack_index = next(i for i, command in enumerate(commands) if "warp-lang==" in command)
            newton_index = next(i for i, command in enumerate(commands) if "{wheel_file}" in command)
            self.assertLess(pinned_stack_index, newton_index)
            self.assertIn("[examples]", commands[newton_index])
            self.assertNotIn("[dev]", commands[newton_index])

        expected_pr_config = json.loads(json.dumps(full_config))
        expected_pr_config["env_dir"] = "asv/pr-env"
        torch_commands = [command for command in expected_pr_config["install_command"] if "torch==" in command]
        self.assertEqual(len(torch_commands), 1)
        expected_pr_config["install_command"].remove(torch_commands[0])

        self.assertEqual(pr_config, expected_pr_config)
        self.assertFalse((ROOT / "asv-pr.conf.json").exists())

    def test_anymal_short_horizon_validation(self):
        """Validate short-horizon ANYmal posture and forward progress."""
        bench_anymal._validate_workload(self._make_anymal_workload(root_y=0.719, root_z=0.530))

        with self.assertRaisesRegex(RuntimeError, "forward progress"):
            bench_anymal._validate_workload(self._make_anymal_workload(root_y=0.0, root_z=0.530))

        with self.assertRaisesRegex(RuntimeError, "base height"):
            bench_anymal._validate_workload(self._make_anymal_workload(root_y=0.719, root_z=0.200))

    def test_camera_recordings_keep_every_frame(self):
        """Recorded camera scenes keep a distinct snapshot of each frame on CPU, where ``numpy()`` returns a view."""
        recorders = (
            (bench_sensor_camera._build_cloth, bench_sensor_camera._simulate_cloth),
            (bench_sensor_camera._build_particles, bench_sensor_camera._simulate_granular),
        )
        for build, record in recorders:
            with (
                self.subTest(record.__name__),
                wp.ScopedDevice("cpu"),
                patch.object(bench_sensor_camera, "MOTION_FRAME_COUNT", 3),
            ):
                _, frames = record(build())
                self.assertEqual(len({frame.tobytes() for frame in frames}), 3)


if __name__ == "__main__":
    unittest.main()
