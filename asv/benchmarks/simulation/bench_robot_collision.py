# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Time Newton's collision pipeline on MuJoCo Warp benchmark scenes.

MuJoCo Warp times each step of a control replay with 8192 synchronized worlds.
These benchmarks roll out the same replay once with MuJoCo, spread the 8192
worlds evenly along the trajectory, and time Newton collision detection alone.
"""

import shutil
import tempfile
from pathlib import Path
from typing import ClassVar

import numpy as np
import warp as wp
from asv_runner.benchmarks.mark import SkipNotImplemented, skip_benchmark_if

import newton
import newton.examples

# https://github.com/google-deepmind/mujoco_warp/tree/d3c196cf5ca7d3a6c0eb7549b8c733319f982c5a/benchmarks
_MJWARP_URL = "https://github.com/google-deepmind/mujoco_warp.git"
_MJWARP_REVISION = "d3c196cf5ca7d3a6c0eb7549b8c733319f982c5a"
_MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
_MENAGERIE_REVISION = "affef0836947b64cc06c4ab1cbf0152835693374"

# Folder, Menagerie assets, MJCF, control replay, and contacts per world from
# MuJoCo Warp's benchmark definitions. The body-name pair marks the task contact
# that setup validates; "world" matches static shapes.
_SCENES = {
    "aloha_pot": ("aloha", "aloha/assets", "scene_pot.xml", "lift_pot.npz", 24, ("finger_link", "partnet_100015/")),
    "unitree_g1_flat": (
        "unitree_g1",
        "unitree_g1/assets",
        "scene_flat.xml",
        "shuffle_dance.npz",
        48,
        ("ankle_roll_link", "world"),
    ),
}
_WORLD_COUNT = 8192

# MuJoCo and Newton may disagree on grazing contacts. The deepest such miss
# measured on these trajectories is 0.04 mm.
_GRAZING_DEPTH = 1.0e-4  # [m]


def _replay_controls(replay, timestep):
    """Sample the recorded controls at the model timestep with zero-order hold, as MuJoCo Warp does."""
    ctrl, times = replay["ctrl"], replay["times"]
    if len(times) == len(ctrl):
        times = np.append(times, times[-1] + (times[-1] - times[-2]))
    step_count = round((times[-1] - times[0]) / timestep)
    sample_times = times[0] + (np.arange(step_count) + 1.0e-7) * timestep
    return ctrl[np.searchsorted(times, sample_times, side="right") - 1]


def _roll_out(scene, menagerie, mjcf, replay_file, task_bodies):
    """Return replay states, signed task-contact depths, and free-joint qpos addresses.

    Positive depths indicate penetration. Gaps are negative and capped at twice the grazing tolerance.
    """
    import mujoco  # noqa: PLC0415

    # MuJoCo Warp copies the Menagerie assets next to the scene in the same way.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "scene"
        shutil.copytree(scene, root)
        shutil.copytree(menagerie, root / "assets", dirs_exist_ok=True)
        mj_model = mujoco.MjModel.from_xml_path(str(root / mjcf))
    mj_data = mujoco.MjData(mj_model)
    replay = np.load(scene / replay_file)
    mj_data.qpos[:] = replay["qpos"][0]
    mj_data.qvel[:] = replay["qvel"][0]

    def body_name(geom):
        return mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, mj_model.geom_bodyid[geom])

    left, right = ([g for g in range(mj_model.ngeom) if part in body_name(g)] for part in task_bodies)
    task_pairs = {
        (a, b)
        for a in left
        for b in right
        if (mj_model.geom_contype[a] & mj_model.geom_conaffinity[b])
        or (mj_model.geom_contype[b] & mj_model.geom_conaffinity[a])
    }
    if not task_pairs:
        raise RuntimeError(f"No collidable geometry pairs for {task_bodies} in {mjcf}")
    states, depths = [], []
    for ctrl in _replay_controls(replay, mj_model.opt.timestep):
        mj_data.ctrl[:] = ctrl
        mujoco.mj_step(mj_model, mj_data)
        # mj_step detects contacts before it integrates, so detect them again at the new state.
        mujoco.mj_forward(mj_model, mj_data)
        depth = -np.inf
        for (geom_a, geom_b), distance in zip(mj_data.contact.geom, mj_data.contact.dist, strict=True):
            if (geom_a, geom_b) in task_pairs or (geom_b, geom_a) in task_pairs:
                depth = max(depth, -distance)
        if depth == -np.inf:
            # mj_geomDistance returns its cutoff for distant pairs. Keep it outside the grazing band.
            depth = -min(
                mujoco.mj_geomDistance(mj_model, mj_data, a, b, 2 * _GRAZING_DEPTH, None) for a, b in task_pairs
            )
        states.append(mj_data.qpos.copy())
        depths.append(depth)

    free_joints = mj_model.jnt_type == mujoco.mjtJoint.mjJNT_FREE
    return np.array(states), np.array(depths), mj_model.jnt_qposadr[free_joints].tolist()


class MuJoCoWarpSceneCollision:
    """Benchmark Newton collision on MuJoCo Warp's ALOHA pot lift and Unitree G1 dance."""

    params = (tuple(_SCENES),)
    param_names: ClassVar[list[str]] = ["scene"]
    number = 1
    repeat = 3
    launch_count = 20

    def setup_cache(self):
        if wp.get_cuda_device_count() == 0:
            return None
        cache = {}
        for name, (folder, menagerie, mjcf, replay, _, task_bodies) in _SCENES.items():
            scene = newton.examples.download_external_git_folder(
                _MJWARP_URL, f"benchmarks/{folder}", ref=_MJWARP_REVISION
            )
            assets = newton.examples.download_external_git_folder(_MENAGERIE_URL, menagerie, ref=_MENAGERIE_REVISION)
            cache[name] = (scene, assets, *_roll_out(scene, assets, mjcf, replay, task_bodies))
        return cache

    def setup(self, cache, name):
        device = wp.get_device()
        if cache is None or not device.is_cuda:
            raise SkipNotImplemented
        scene, assets, states, depths, free_starts = cache[name]
        _, _, mjcf, _, contacts_per_world, task_bodies = _SCENES[name]

        def resolve_asset(base_dir, file_path):
            for path in (
                Path(base_dir) / file_path,
                scene / "assets" / Path(file_path).name,
                assets / Path(file_path).name,
            ):
                if path.is_file():
                    return str(path)
            raise FileNotFoundError(f"Missing {name} asset {file_path}")

        # The scenes author no contact margin, so detect only touching or
        # penetrating shapes. MuJoCo collides meshes as their convex hulls.
        template = newton.ModelBuilder()
        template.rigid_gap = 0.0
        template.add_mjcf(str(scene / mjcf), parse_visuals=False, path_resolver=resolve_asset)
        template.approximate_meshes("convex_hull", raise_on_failure=True)
        newton_free_starts = [
            template.joint_q_start[j] for j, kind in enumerate(template.joint_type) if kind == newton.JointType.FREE
        ]
        if newton_free_starts != free_starts or len(template.joint_q) != states.shape[1]:
            raise RuntimeError(f"The {name} MuJoCo and Newton joint layouts differ")

        steps = np.arange(_WORLD_COUNT) * len(states) // _WORLD_COUNT
        joint_q = states[steps]
        for start in free_starts:
            # Convert free-joint quaternions from MuJoCo's wxyz to Newton's xyzw.
            joint_q[:, start + 3 : start + 7] = np.roll(joint_q[:, start + 3 : start + 7], -1, axis=1)
        builder = newton.ModelBuilder()
        builder.replicate(template, _WORLD_COUNT)
        builder.joint_q[:] = joint_q.reshape(-1).tolist()

        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        # Size contacts as MuJoCo Warp sizes nconmax for the scene.
        self.pipeline = newton.CollisionPipeline(self.model, rigid_contact_max=contacts_per_world * _WORLD_COUNT)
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

        # Require agreement outside the grazing band on either side of touching.
        first = self.contacts.rigid_contact_shape0.numpy()[:count]
        second = self.contacts.rigid_contact_shape1.numpy()[:count]
        shape_body = self.model.shape_body.numpy()
        owners = [self.model.body_label[body] if body >= 0 else "world" for body in shape_body]
        left, right = (np.array([part in owner for owner in owners]) for part in task_bodies)
        matches = (left[first] & right[second]) | (left[second] & right[first])
        shape_world = self.model.shape_world.numpy()
        newton_task = np.zeros(_WORLD_COUNT, dtype=bool)
        newton_task[np.maximum(shape_world[first[matches]], shape_world[second[matches]])] = True
        mujoco_depth = depths[steps]
        if np.any(newton_task & (mujoco_depth < -_GRAZING_DEPTH)) or np.any(
            ~newton_task & (mujoco_depth > _GRAZING_DEPTH)
        ):
            raise RuntimeError(f"Newton and MuJoCo disagree on {task_bodies} contacts in {name}")

    def teardown(self, *_args):
        self.graph = self.contacts = self.pipeline = self.state = self.model = None

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def time_collide(self, *_args):
        for _ in range(self.launch_count):
            wp.capture_launch(self.graph)
        wp.synchronize_device()
