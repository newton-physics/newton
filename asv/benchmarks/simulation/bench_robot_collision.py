# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Time the Newton collision pipeline on contact-active robot scenes."""

import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import warp as wp
from asv_runner.benchmarks.mark import SkipNotImplemented, skip_benchmark_if

import newton
import newton.examples

sys.path.append(str(Path(__file__).resolve().parents[1]))

# The ALOHA model and lift keyframes come from the MuJoCo Warp benchmark.
# https://github.com/google-deepmind/mujoco_warp/tree/d3c196cf5ca7d3a6c0eb7549b8c733319f982c5a/benchmarks/aloha
_MJWARP_REVISION = "d3c196cf5ca7d3a6c0eb7549b8c733319f982c5a"
_MENAGERIE_REVISION = "affef0836947b64cc06c4ab1cbf0152835693374"
_ALOHA_KEYFRAMES = {
    "initial_contact": "lift_pot2",
    "grasp": "lift_pot4",
    "lift": "lift_pot7",
}
_WORLD_COUNTS = (1, 128)


class _RobotCollisionBenchmark:
    """Capture collision alone and time 20 GPU graph replays per sample."""

    number = 1
    repeat = 5
    launch_count = 20

    def _capture(self, builder, world_count, shape_labels):
        device = wp.get_device()
        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase="sap")
        self.contacts = self.pipeline.contacts()
        self.pipeline.collide(self.state, self.contacts)
        wp.synchronize_device(device)

        with wp.ScopedCapture(device=device) as capture:
            self.pipeline.collide(self.state, self.contacts)
        self.graph = capture.graph
        wp.capture_launch(self.graph)

        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if count <= 0 or count >= self.pipeline.rigid_contact_max:
            raise RuntimeError(f"Invalid rigid contact count {count} for capacity {self.pipeline.rigid_contact_max}")

        # Require the named task contacts in each world. Contacts elsewhere in the
        # scene must not make an inactive grasp or standing pose look valid.
        first = self.contacts.rigid_contact_shape0.numpy()[:count]
        second = self.contacts.rigid_contact_shape1.numpy()[:count]
        left, right = [np.array([part in label for label in self.model.shape_label]) for part in shape_labels]
        matches = (left[first] & right[second]) | (left[second] & right[first])
        shape_world = self.model.shape_world.numpy()
        worlds = np.maximum(shape_world[first[matches]], shape_world[second[matches]])
        if not np.array_equal(np.unique(worlds), np.arange(world_count)):
            raise RuntimeError(f"Expected contacts between {shape_labels} in all {world_count} worlds")

    def teardown(self, *_args):
        self.graph = self.contacts = self.pipeline = self.state = self.model = None

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def time_collide(self, *_args):
        for _ in range(self.launch_count):
            wp.capture_launch(self.graph)
        wp.synchronize_device()


class AlohaPotCollision(_RobotCollisionBenchmark):
    """Benchmark convex contacts during ALOHA's recorded pot grasp and lift."""

    params = (tuple(_ALOHA_KEYFRAMES), _WORLD_COUNTS)
    param_names = ["pose", "world_count"]

    def setup_cache(self):
        scene = newton.examples.download_external_git_folder(
            "https://github.com/google-deepmind/mujoco_warp.git",
            "benchmarks/aloha",
            ref=_MJWARP_REVISION,
        )
        robot_meshes = newton.examples.download_external_git_folder(
            "https://github.com/google-deepmind/mujoco_menagerie.git",
            "aloha/assets",
            ref=_MENAGERIE_REVISION,
        )
        return scene, robot_meshes

    def setup(self, assets, pose, world_count):
        if not wp.get_device().is_cuda:
            raise SkipNotImplemented
        scene, robot_meshes = assets
        mjcf = scene / "scene_pot.xml"

        def resolve_asset(base_dir, file_path):
            path = Path(base_dir) / file_path
            if not path.is_file():
                path = robot_meshes / path.name
                if not path.is_file():
                    raise FileNotFoundError(f"Missing ALOHA mesh {file_path}")
            return str(path)

        # Match the source MJCF's zero detection gap for shapes without an
        # authored gap. The collision meshes in this scene are convex pieces.
        template = newton.ModelBuilder()
        template.rigid_gap = 0.0
        template.add_mjcf(str(mjcf), parse_visuals=False, path_resolver=resolve_asset)
        template.approximate_meshes("convex_hull", raise_on_failure=True)

        key = ElementTree.parse(mjcf).find(f"./keyframe/key[@name='{_ALOHA_KEYFRAMES[pose]}']")
        qpos = np.fromstring(key.attrib["qpos"], sep=" ")
        # The pinned scene orders both grippers' scalar coordinates before the
        # pot's free joint and lid hinge. Convert its quaternion from wxyz to xyzw.
        free_starts = [
            template.joint_q_start[j] for j, kind in enumerate(template.joint_type) if kind == newton.JointType.FREE
        ]
        if free_starts != [16] or len(qpos) != len(template.joint_q):
            raise RuntimeError("The ALOHA keyframe and imported joint layouts differ")
        quaternion = qpos[19:23]
        qpos[19:23] = np.roll(quaternion / np.linalg.norm(quaternion), -1)
        template.joint_q[:] = qpos.tolist()

        builder = newton.ModelBuilder()
        builder.replicate(template, world_count)
        self._capture(builder, world_count, ("finger_link", "partnet_100015/"))


class G1KitchenCollision(_RobotCollisionBenchmark):
    """Benchmark the standing Unitree G1 in Newton's existing kitchen scene."""

    params = (_WORLD_COUNTS,)
    param_names = ["world_count"]

    def setup(self, world_count):
        if not wp.get_device().is_cuda:
            raise SkipNotImplemented
        from benchmark_mujoco import Example  # noqa: PLC0415

        # The kitchen has its own floor. Move the standing pose down 15 mm
        # from the existing throughput benchmark to put the soles in contact.
        builder = Example.create_model_builder(
            "g1", world_count, environment="kitchen", rigid_gap=0.0, add_ground_plane=False
        )
        for joint, kind in enumerate(builder.joint_type):
            if kind == newton.JointType.FREE:
                body = builder.joint_child[joint]
                if builder.body_label[body].startswith("/g1_"):
                    builder.joint_q[builder.joint_q_start[joint] + 2] -= 0.015
        self._capture(builder, world_count, ("ankle_roll_link", "floor_room"))
