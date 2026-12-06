# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rendering benchmarks for the site-backed camera sensor.

``FastSensorCamera`` and ``FastSensorCameraPixel`` measure a Franka opening a
kitchen drawer with tiled and pixel-priority rendering in CI. The other scene
benchmarks cover varying visual complexity and are intended for hill-climbing
renderer performance:

- ``franka_cabinet``: part of the newton-assets kitchen's counter run; a Franka pulls a drawer open and pushes it shut.
- ``quadruped``: an ANYmal C quadruped turning in place under Newton's trained locomotion policy.
- ``shapes_256``: 256 primitive shapes raining onto the ground and tumbling as they land.
- ``cloth``: a 32x32-vertex cloth (1,922 triangles) dropping onto a sphere and draping over it.
- ``particles``: a block of granular material collapsing onto a box and the ground.
- ``gaussians``: the camera circling a potted plant made of 20,000 Gaussian splats on a table.

Like MuJoCo Warp's render benchmarks, every scene moves, and only the shape and particle BVH
refit and the color and depth render, including the deformable sync it performs, are timed.
Between timed frames, the robot and rigid scenes step their physics live, as MuJoCo Warp
does: the Franka follows its task's joint targets and the ANYmal its locomotion policy, both
with small per-world control noise so worlds drift apart, and the shapes fall under XPBD. Simulating the cloth and the granular
material at every benchmark world count would take minutes, so one world's motion is
simulated at setup and replayed into every world at a different phase. Physics never runs
inside the timed region, so solver speed does not move the rendering numbers, though a
change in how a scene moves still changes what is rendered.

Each scene is described once as a :class:`ScenePreset` in :data:`SCENES` and is
shared between the ASV benchmark classes and the preview generator, so
previews show exactly what is benchmarked.

Run directly to benchmark, or to write animated GIF previews of each scene (a
single-world view and a 4x4 grid of 16 worlds)::

    uv run asv/benchmarks/simulation/bench_sensor_camera.py
    uv run asv/benchmarks/simulation/bench_sensor_camera.py --preview
"""

import warp as wp
from asv_runner.benchmarks.mark import skip_benchmark_if

wp.config.enable_backward = False
wp.config.log_level = wp.LOG_WARNING

import copy
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

import newton
import newton.utils
from newton import JointTargetMode, JointType, ShapeFlags
from newton.sensors import SensorCamera

SKY_COLOR = 0x00FFA144
"""Packed RGBA background: the sky blue of Newton's viewer, transparent so previews can paint a gradient behind it."""

SKY_ZENITH = (68.0, 161.0, 255.0)
"""sRGB sky color overhead in previews, the sky blue of Newton's viewer."""

SKY_HORIZON = (196.0, 220.0, 242.0)
"""sRGB sky and haze color at the horizon in previews."""

HAZE_DISTANCE = 25.0
"""Distance over which the ground fades into the horizon haze in previews [m]."""

# Renderer configuration applied to every scene benchmark. These are benchmark
# settings, not library defaults: SAH builds a higher-quality shape BVH
# (slower one-time build, faster ray traversal), and rendering uses the tiled
# traversal order with 8x8 pixel tiles.
BVH_CONSTRUCTOR = "sah"
KERNEL_BLOCK_DIM = 64
RENDER_ORDER = SensorCamera.RenderOrder.TILED
RENDER_TILE_WIDTH = 8
RENDER_TILE_HEIGHT = 8

# Arm "ready" pose of Isaac Lab's Franka cabinet task [rad], from FrankaCabinetEnvCfg.
_FRANKA_READY = [1.157, -1.066, -0.155, -2.239, -1.841, 1.003, 0.469]
_FRANKA_FINGERS_OPEN = 0.04
"""Finger joint position [m] with the gripper open."""

_MANY_SHAPES_COUNT = 256
_MANY_SHAPES_COLORS = (
    (0.27, 0.47, 0.67),
    (0.40, 0.80, 0.93),
    (0.13, 0.53, 0.20),
    (0.80, 0.73, 0.27),
    (0.93, 0.40, 0.47),
)


def _set_joint_positions(builder: newton.ModelBuilder, joint_positions: dict[str, float]) -> None:
    """Set initial positions of single-DOF joints by joint name.

    Importers produce hierarchical labels like ``"fr3/fr3_joint1"``, so names
    are matched against the last path component of each joint label.
    """
    remaining = dict(joint_positions)
    for joint_index, label in enumerate(builder.joint_label):
        value = remaining.pop(label.rsplit("/", 1)[-1], None)
        if value is not None:
            builder.joint_q[builder.joint_q_start[joint_index]] = value
    if remaining:
        raise ValueError(f"Joints not found in builder: {sorted(remaining)}")


def _drive_joints(builder: newton.ModelBuilder, ke: float, kd: float, match: Callable[[str], bool]) -> None:
    """Add position drives with gains ``ke`` and ``kd`` to the DOFs of joints whose label ``match`` accepts."""
    for joint, joint_type in enumerate(builder.joint_type):
        if joint_type in (JointType.FREE, JointType.FIXED) or not match(builder.joint_label[joint]):
            continue
        start = builder.joint_qd_start[joint]
        for dof in range(start, start + sum(builder.joint_dof_dim[joint])):
            builder.joint_target_ke[dof] = ke
            builder.joint_target_kd[dof] = kd
            builder.joint_target_mode[dof] = int(JointTargetMode.POSITION)


def _disable_collision_handling(builder: newton.ModelBuilder) -> None:
    """Strip collision flags so finalization skips collision-pair generation.

    Rendering does not consume collision state, and pair enumeration dominates
    model build time at benchmark world counts.
    """
    collide = int(ShapeFlags.COLLIDE_SHAPES) | int(ShapeFlags.COLLIDE_PARTICLES)
    builder.shape_flags = [int(flags) & ~collide for flags in builder.shape_flags]
    builder.shape_collision_filter_pairs = []


def _anymal_policy_config() -> tuple[Path, dict]:
    """The newton-assets ANYmal C folder and its RL policy's configuration."""
    import yaml  # noqa: PLC0415  # part of the examples extra, like the policy runtime

    asset_path = newton.utils.download_asset("anybotics_anymal_c")
    with open(asset_path / "rl_policies" / "anymal.yaml", encoding="utf-8") as f:
        return asset_path, yaml.safe_load(f)


def _build_quadruped() -> newton.ModelBuilder:
    """An ANYmal C quadruped standing on the ground, set up like ``example_robot_policy``."""
    asset_path, config = _anymal_policy_config()
    builder = newton.ModelBuilder()
    builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(armature=0.1, limit_ke=1.0e2, limit_kd=1.0e0)
    builder.default_shape_cfg.mu = 0.75
    builder.rigid_gap = 0.0
    builder.add_usd(
        str(asset_path / "usd" / "anymal_c.usda"),
        collapse_fixed_joints=False,
        enable_self_collisions=False,
        joint_ordering="dfs",
        hide_collision_shapes=True,
    )
    builder.approximate_meshes("convex_hull")
    builder.joint_q[:7] = [0.0, 0.0, 0.62, 0.0, 0.0, 0.0, 1.0]
    builder.joint_q[7:] = config["mjw_joint_pos"]
    for i, (ke, kd, armature) in enumerate(
        zip(config["mjw_joint_stiffness"], config["mjw_joint_damping"], config["mjw_joint_armature"], strict=True)
    ):
        builder.joint_target_ke[6 + i], builder.joint_target_kd[6 + i] = ke, kd
        builder.joint_armature[6 + i] = armature
        builder.joint_target_mode[6 + i] = int(JointTargetMode.POSITION)
    return builder


def _add_franka(builder: newton.ModelBuilder, xform: wp.transform) -> None:
    """Add the newton-assets Franka with its hand at ``xform`` in its ready pose."""
    builder.add_urdf(
        newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
        xform=xform,
        floating=False,
        joint_damping_mode="passive",
    )
    _set_joint_positions(
        builder,
        {
            **{f"fr3_joint{i + 1}": value for i, value in enumerate(_FRANKA_READY)},
            "fr3_finger_joint1": _FRANKA_FINGERS_OPEN,
            "fr3_finger_joint2": _FRANKA_FINGERS_OPEN,
        },
    )
    # Arm and finger gains from the Panda pick-and-place example.
    _drive_joints(builder, 650.0, 100.0, lambda label: "fr3_joint" in label)
    _drive_joints(builder, 400.0, 20.0, lambda label: "fr3_finger" in label)


# The kitchen parts the drawer task keeps, so the scene stays small and loads fast: the back wall
# and the counter run beside the robot, with its drawers, upper cabinet and window. The island,
# the side walls, the floor (the ground plane replaces it) and the stovetop end are left out.
_KITCHEN_PARTS = (
    "wall_room_main",
    "counter_corner_main_group",
    "counter_1_main_group",
    "stack_1_main_group",
    "stack_2_main_group",
    "cab_corner_main_group",
    "cab_corner_2_main_group",
    "cab_1_main_group",
    "window_group_main_group",
    "paper_towel_main_group",
)


def _build_franka_cabinet() -> newton.ModelBuilder:
    """A Franka facing a drawer in part of the newton-assets kitchen's counter run."""
    builder = newton.ModelBuilder()
    builder.add_mjcf(
        str(newton.utils.download_asset("kitchen") / "mjcf/kitchen.xml"),
        ignore_names=(f"^(?!({'|'.join(_KITCHEN_PARTS)}))",),
        floating=False,
        parse_sites=False,
        # Render the visual geometry once instead of with a hidden collision copy of each part.
        parse_visuals_as_colliders=True,
    )
    _add_franka(
        builder, wp.transform(wp.vec3(0.95, -1.3, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * math.pi))
    )
    # Most kitchen parts hang off fixed joints; merging them leaves only the moving bodies.
    builder.collapse_fixed_joints()
    # The task drives the drawer along with the arm, so nothing needs to collide.
    _disable_collision_handling(builder)
    # The kitchen's doors and drawers carry no inertia; give them some so they can be simulated,
    # and hold them in place, except the drawer the task moves.
    for body, mass in enumerate(builder.body_mass):
        if mass <= 0.0:
            builder.body_mass[body], builder.body_inv_mass[body] = 0.5, 2.0
            builder.body_inertia[body] = wp.mat33(np.eye(3) * 0.01)
            builder.body_inv_inertia[body] = wp.mat33(np.eye(3) * 100.0)
    _drive_joints(builder, 200.0, 20.0, lambda label: not label.startswith("fr3"))
    return builder


def _build_shapes_256() -> newton.ModelBuilder:
    """A 16x16 grid of primitive shapes (spheres, boxes, capsules, cylinders) dropped from 3-5 m, spinning."""
    builder = newton.ModelBuilder()
    rng = random.Random(1234)
    grid = math.isqrt(_MANY_SHAPES_COUNT)
    spacing = 0.8
    for index in range(_MANY_SHAPES_COUNT):
        row, col = divmod(index, grid)
        position = wp.vec3(
            (col - (grid - 1) / 2.0) * spacing,
            (row - (grid - 1) / 2.0) * spacing,
            rng.uniform(3.0, 5.0),
        )
        orientation = wp.quat_rpy(
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
        )
        body = builder.add_body(xform=wp.transform(position, orientation))
        start = builder.joint_qd_start[-1]
        builder.joint_qd[start + 3 : start + 6] = [rng.gauss(0.0, 4.0) for _ in range(3)]
        color = rng.choice(_MANY_SHAPES_COLORS)
        kind = index % 4
        if kind == 0:
            builder.add_shape_sphere(body, radius=0.18, color=color)
        elif kind == 1:
            builder.add_shape_box(body, hx=0.16, hy=0.16, hz=0.16, color=color)
        elif kind == 2:
            builder.add_shape_capsule(body, radius=0.1, half_height=0.15, color=color)
        else:
            builder.add_shape_cylinder(body, radius=0.14, half_height=0.15, color=color)
    return builder


_CLOTH_VERTICES = 32
_GRANULAR_EXTENT = 0.6
"""Side of the cube of granular material [m]."""
_GRANULAR_VOXEL_SIZE = 0.05
"""MPM grid spacing [m]; one particle per cell along each axis."""
_GAUSSIAN_SPLATS = 20000
_PLANT_LEAVES = 16
_POT_HEIGHT = 0.2
_GAUSSIAN_LIGHT_DIRECTION = (-0.6, -0.4, -1.0)
"""Directional-light travel direction in the Gaussian scene, also baked into the splat colors."""
_TABLE_HEIGHT = 0.4


def _build_cloth() -> newton.ModelBuilder:
    """A 32x32-vertex cloth held flat above a sphere, set up for the VBD solver like the cloth examples."""
    builder = newton.ModelBuilder()
    builder.add_shape_sphere(
        -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), radius=0.45, color=(0.27, 0.47, 0.67)
    )
    cell = 1.6 / (_CLOTH_VERTICES - 1)
    builder.add_cloth_grid(
        pos=wp.vec3(-0.8, -0.8, 1.3),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=_CLOTH_VERTICES - 1,
        dim_y=_CLOTH_VERTICES - 1,
        cell_x=cell,
        cell_y=cell,
        mass=0.01,
        tri_ke=1.0e4,
        tri_ka=1.0e4,
        tri_kd=1.0e1,
        edge_ke=1.0,
        particle_radius=0.02,
        color=(0.93, 0.40, 0.47),
    )
    return builder


def _build_particles() -> newton.ModelBuilder:
    """A cube of granular material above a box collider, like ``example_mpm_granular`` at a third of its size."""
    from newton.solvers import SolverImplicitMPM  # noqa: PLC0415

    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    cells = round(_GRANULAR_EXTENT / _GRANULAR_VOXEL_SIZE)
    builder.add_particle_grid(
        pos=wp.vec3(-0.5 * _GRANULAR_EXTENT, -0.5 * _GRANULAR_EXTENT, 0.45),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=cells + 1,
        dim_y=cells + 1,
        dim_z=cells + 1,
        cell_x=_GRANULAR_VOXEL_SIZE,
        cell_y=_GRANULAR_VOXEL_SIZE,
        cell_z=_GRANULAR_VOXEL_SIZE,
        mass=1000.0 * _GRANULAR_VOXEL_SIZE**3,
        jitter=_GRANULAR_VOXEL_SIZE,
        radius_mean=0.5 * _GRANULAR_VOXEL_SIZE,
    )
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0.225, 0.0, 0.24), wp.quat_identity()),
        hx=0.15,
        hy=0.6,
        hz=0.24,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.1),
        color=(0.6, 0.6, 0.65),
    )
    return builder


def _plant_splats() -> newton.Gaussian:
    """A potted plant of Gaussian splats with baked lighting, like a scanned object."""
    rng = np.random.default_rng(1)
    pot_splats, soil_splats = 4500, 1100
    leaf_splats = (_GAUSSIAN_SPLATS - pot_splats - soil_splats) // _PLANT_LEAVES
    to_light = -np.asarray(_GAUSSIAN_LIGHT_DIRECTION) / np.linalg.norm(_GAUSSIAN_LIGHT_DIRECTION)

    def lit(albedo, normals, two_sided=False):
        # Bake a key light and a sky/ground ambient term into the splat colors.
        key = np.abs(normals @ to_light) * 0.8 if two_sided else np.maximum(normals @ to_light, 0.0)
        sky = 0.5 + 0.5 * normals[:, 2]
        return albedo * (0.35 * sky + 0.12 * (1.0 - sky) + 0.75 * key)[:, None]

    # Terracotta pot: a cone widening from 10 to 14 cm radius, with a rim band, darker near its base.
    s, angle = rng.random(pot_splats), rng.uniform(0.0, 2.0 * np.pi, pot_splats)
    z = _POT_HEIGHT * s
    rim = z > _POT_HEIGHT - 0.03
    r = 0.10 + 0.04 * s + 0.012 * rim
    pot_pos = np.stack([r * np.cos(angle), r * np.sin(angle), z], 1)
    pot_normal = np.stack([np.cos(angle), np.sin(angle), np.full(pot_splats, -0.2)], 1)
    pot_normal /= np.linalg.norm(pot_normal, axis=1, keepdims=True)
    terracotta = [0.78, 0.40, 0.24] * (1.0 + 0.08 * rim[:, None] + rng.uniform(-0.06, 0.06, (pot_splats, 1)))
    pot_color = lit(terracotta, pot_normal) * (0.6 + 0.4 * np.clip(z / 0.06, 0.0, 1.0))[:, None]

    # Soil filling the pot just below its rim.
    r, angle = 0.135 * np.sqrt(rng.random(soil_splats)), rng.uniform(0.0, 2.0 * np.pi, soil_splats)
    soil_pos = np.stack(
        [r * np.cos(angle), r * np.sin(angle), _POT_HEIGHT - 0.02 + rng.normal(0.0, 0.003, soil_splats)], 1
    )
    soil_normal = np.tile([0.0, 0.0, 1.0], (soil_splats, 1))
    soil_color = 0.8 * lit([0.22, 0.14, 0.09] * (1.0 + rng.uniform(-0.25, 0.25, (soil_splats, 1))), soil_normal)

    # Leaves: blades whose midlines leave the soil steeply and droop toward their tips, integrated
    # in 63 steps; s runs along each blade and t across it.
    azimuth = 2.0 * np.pi * np.arange(_PLANT_LEAVES) / _PLANT_LEAVES + rng.uniform(-0.2, 0.2, _PLANT_LEAVES)
    length, width = rng.uniform(0.32, 0.48, _PLANT_LEAVES), rng.uniform(0.045, 0.065, _PLANT_LEAVES)
    elevation = (
        rng.uniform(1.15, 1.45, (_PLANT_LEAVES, 1))
        - rng.uniform(1.4, 2.0, (_PLANT_LEAVES, 1)) * (np.arange(64) / 63) ** 1.6
    )
    out = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros(_PLANT_LEAVES)], 1)
    steps = np.cos(elevation)[..., None] * out[:, None] + np.sin(elevation)[..., None] * [0.0, 0.0, 1.0]
    midline = np.cumsum(np.concatenate([np.zeros((_PLANT_LEAVES, 1, 3)), steps[:, :-1]], 1), 1)
    midline = midline * (length / 63)[:, None, None] + (0.015 * out + [0.0, 0.0, _POT_HEIGHT - 0.02])[:, None]
    leaf = np.repeat(np.arange(_PLANT_LEAVES), leaf_splats)
    s, t = rng.random(len(leaf)) ** 0.85, rng.uniform(-1.0, 1.0, len(leaf))
    step = np.minimum((s * 63).astype(int), 62)
    blend = (s * 63 - step)[:, None]
    center = (1.0 - blend) * midline[leaf, step] + blend * midline[leaf, step + 1]
    side = np.stack([-np.sin(azimuth), np.cos(azimuth), np.zeros(_PLANT_LEAVES)], 1)[leaf]
    width = width[leaf]
    normal = np.cross(side, steps[leaf, step])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    across = t * width * np.sin(np.pi * s) ** 0.7 * (1.0 - 0.3 * s)
    leaf_pos = center + across[:, None] * side + (0.75 * across**2 / width)[:, None] * normal
    leaf_normal = normal - (0.6 * t)[:, None] * side
    leaf_normal /= np.linalg.norm(leaf_normal, axis=1, keepdims=True)
    green = (1.0 - s[:, None]) * [0.10, 0.32, 0.10] + s[:, None] * [0.38, 0.62, 0.18]
    midrib, edge = (np.abs(t) < 0.08)[:, None], (np.abs(t) > 0.88)[:, None]
    green = np.where(midrib, 1.35 * green + [0.05, 0.05, 0.0], np.where(edge, 1.15 * green + [0.06, 0.04, 0.0], green))
    green *= 1.0 + rng.uniform(-0.07, 0.07, (len(leaf), 1))
    # Inner leaves are shaded by the outer ones.
    leaf_color = 1.25 * lit(green, leaf_normal, two_sided=True) * (0.65 + 0.35 * np.clip(s / 0.35, 0.0, 1.0))[:, None]

    positions = np.concatenate([pot_pos, soil_pos, leaf_pos])
    normals = np.concatenate([pot_normal, soil_normal, leaf_normal])
    color = np.clip(np.concatenate([pot_color, soil_color, leaf_color]), 0.0, 1.0)
    radius = np.concatenate([np.full(pot_splats, 0.0075), np.full(soil_splats, 0.008), np.full(len(leaf), 0.0045)])

    # Flat splats: rotate each one's thin z axis onto its normal.
    half = normals + np.array([0.0, 0.0, 1.0])
    half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1.0e-6)
    rotations = np.concatenate([np.cross([0.0, 0.0, 1.0], half), half[:, 2:]], 1)
    rotations[normals[:, 2] < -0.999] = [1.0, 0.0, 0.0, 0.0]
    return newton.Gaussian(
        positions=positions.astype(np.float32),
        rotations=rotations.astype(np.float32),
        scales=(radius[:, None] * [1.0, 1.0, 0.2]).astype(np.float32),
        opacities=np.full(len(positions), 0.95, dtype=np.float32),
        # Degree-0 spherical harmonics coefficients of ``color``.
        sh_coeffs=((color - 0.5) / 0.28209479177387814).astype(np.float32),
    )


def _build_gaussians() -> newton.ModelBuilder:
    """A potted plant made of Gaussian splats, standing on a table."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * _TABLE_HEIGHT), wp.quat_identity()),
        hx=0.45,
        hy=0.45,
        hz=0.5 * _TABLE_HEIGHT,
        color=(0.62, 0.45, 0.3),
    )
    builder.add_shape_gaussian(
        -1,
        xform=wp.transform(wp.vec3(0.0, 0.0, _TABLE_HEIGHT), wp.quat_identity()),
        gaussian=_plant_splats(),
    )
    return builder


# A motion maps one world's builder and a loop phase in [0, 1) to that world's joint coordinates:
# the joint position targets a robot follows.
Motion = Callable[[newton.ModelBuilder, float], np.ndarray]

# A recorder records one world's motion over a loop of MOTION_FRAME_COUNT frames, from the
# scene's builder: body poses ``[frame, body, 7]`` and particle positions ``[frame, particle, 3]``,
# ``None`` where the world has none.
Recorder = Callable[[newton.ModelBuilder], tuple[np.ndarray | None, np.ndarray | None]]

MOTION_FRAME_COUNT = 120
"""Frames in one loop of a scene's motion, and frames each benchmark times."""

MOTION_FPS = 60.0
"""Frame rate [Hz] at which the scenes move."""


def _keyframes(t: float, times: list[float], values: list[list[float]]) -> np.ndarray:
    """Interpolate each column of ``values`` linearly between keyframes at ``times``."""
    return np.array([np.interp(t, times, column) for column in np.asarray(values, dtype=np.float64).T])


def _joint_coordinates(builder: newton.ModelBuilder) -> dict[str, int]:
    """First coordinate index of each joint, by the last path component of its label."""
    return {label.rsplit("/", 1)[-1]: builder.joint_q_start[j] for j, label in enumerate(builder.joint_label)}


# Arm joint values [rad] from inverse kinematics on the hand's TCP: hovering in front of the
# upper left drawer's handle, then holding the handle with the drawer opened by 0, 0.1, 0.2 and 0.3 m.
_FRANKA_PREGRASP = [1.762, -1.287, -0.741, -1.984, -2.073, 2.091, 0.118]
_FRANKA_PULL = [
    [2.027, -1.214, -0.94, -1.621, -2.167, 2.23, 0.042],
    [1.797, -1.27, -0.777, -1.931, -2.091, 2.117, 0.112],
    [1.63, -1.351, -0.593, -2.164, -1.972, 2.006, 0.135],
    [1.516, -1.441, -0.388, -2.328, -1.81, 1.892, 0.13],
]


def _franka_cabinet_motion(builder: newton.ModelBuilder, t: float) -> np.ndarray:
    """Reach the drawer, grasp its handle, pull it open, push it shut, release and return."""
    opened, closed = _FRANKA_FINGERS_OPEN, 0.012
    # Columns: drawer opening [m], seven arm joints [rad], finger opening [m].
    frames = [
        (0.00, 0.0, _FRANKA_READY, opened),
        (0.14, 0.0, _FRANKA_PREGRASP, opened),
        (0.22, 0.0, _FRANKA_PULL[0], opened),
        (0.28, 0.0, _FRANKA_PULL[0], closed),
        *((0.28 + 0.08 * k, 0.1 * k, _FRANKA_PULL[k], closed) for k in (1, 2, 3)),
        *((0.60 + 0.08 * k, 0.1 * (3 - k), _FRANKA_PULL[3 - k], closed) for k in (1, 2, 3)),
        (0.90, 0.0, _FRANKA_PULL[0], opened),
        (0.95, 0.0, _FRANKA_PREGRASP, opened),
        (1.00, 0.0, _FRANKA_READY, opened),
    ]
    drawer, *arm, fingers = _keyframes(t, [f[0] for f in frames], [[f[1], *f[2], f[3]] for f in frames])
    coords = _joint_coordinates(builder)
    q = np.array(builder.joint_q)
    # The drawer slides open along -y.
    q[coords["stack_1_main_group_2_slidejoint"]] = -drawer
    q[[coords[f"fr3_joint{i}"] for i in range(1, 8)]] = arm
    q[[coords["fr3_finger_joint1"], coords["fr3_finger_joint2"]]] = fingers
    return q


def _simulate_cloth(world: newton.ModelBuilder) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Drop the cloth onto the sphere with the VBD solver, as in the cloth examples, and let it drape."""
    world.add_ground_plane()
    world.color(include_bending=True)
    model = world.finalize()
    model.soft_contact_ke = 1.0e2
    model.soft_contact_kd = 1.0e2
    model.soft_contact_mu = 1.0
    solver = newton.solvers.SolverVBD(model, iterations=10)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    substeps = 10
    dt = 1.0 / (MOTION_FPS * substeps)
    frames = []
    for _ in range(MOTION_FRAME_COUNT):
        frames.append(state_0.particle_q.numpy())
        for _ in range(substeps):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
    return None, np.stack(frames)


def _simulate_granular(world: newton.ModelBuilder) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Collapse the granular cube onto the box and the ground with the implicit MPM solver.

    Material and solver settings follow ``example_mpm_granular``'s defaults.
    """
    from newton.solvers import SolverImplicitMPM  # noqa: PLC0415

    world.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    model = world.finalize()
    model.set_gravity((0.0, 0.0, -10.0))
    model.mpm.friction.fill_(0.68)
    model.mpm.yield_pressure.fill_(1.0e12)
    config = SolverImplicitMPM.Config()
    config.voxel_size = _GRANULAR_VOXEL_SIZE
    config.air_drag = 1.0
    solver = SolverImplicitMPM(model, config=config)
    state_0, state_1 = model.state(), model.state()
    dt = 1.0 / MOTION_FPS
    frames = []
    for _ in range(MOTION_FRAME_COUNT):
        frames.append(state_0.particle_q.numpy())
        solver.step(state_0, state_1, None, None, dt)
        solver.project_outside(state_1, state_1, dt)
        state_0, state_1 = state_1, state_0
    return None, np.stack(frames)


WORLD_PHASE_STRIDE = 37
"""Frames between the motion phases of neighboring worlds in replayed and orbiting scenes."""

CONTROL_NOISE_STD = 0.01
"""Standard deviation of the joint target noise, as a fraction of each joint's half range (MuJoCo Warp's default)."""

CONTROL_NOISE_RATE = 0.1
"""Time constant [s] of the joint target noise (MuJoCo Warp's default)."""

QUADRUPED_COMMAND = (0.0, 0.0, 1.5)
"""The ANYmal's velocity command, forward [m/s], lateral [m/s] and turning [rad/s]: turn in place."""


@wp.kernel(enable_backward=False)
def replay_motion(frames: wp.array2d[Any], frame: wp.int32, out: wp.array[Any]):
    """Write one world's recorded ``frames`` into every world of ``out``, each at its own phase."""
    i = wp.tid()
    world, index = i // frames.shape[1], i % frames.shape[1]
    out[i] = frames[(frame + world * WORLD_PHASE_STRIDE) % frames.shape[0], index]


@wp.func
def ou_noise(previous: float, rate: float, scale: float, seed: wp.int32) -> float:
    """One Ornstein-Uhlenbeck step, as MuJoCo Warp's benchmarks add to their controls."""
    rng = wp.rand_init(1234, seed)
    return rate * previous + scale * (2.0 * wp.randf(rng) - 1.0)


@wp.kernel(enable_backward=False)
def noisy_joint_targets(
    centers: wp.array2d[wp.float32],
    coords: wp.array[wp.int32],
    half_range: wp.array[wp.float32],
    coords_per_world: wp.int32,
    frame: wp.int32,
    rate: wp.float32,
    scale: wp.float32,
    noise: wp.array2d[wp.float32],
    targets: wp.array[wp.float32],
):
    """Set each world's driven joint targets to the task's targets at ``frame`` plus noise.

    The noise is an Ornstein-Uhlenbeck process, like the one MuJoCo Warp's benchmarks add to
    their controls, kept separate so it does not low-pass filter the task's targets.
    """
    world, k = wp.tid()
    seed = (frame * noise.shape[0] + world) * noise.shape[1] + k
    noise[world, k] = ou_noise(noise[world, k], rate, scale * half_range[k], seed)
    targets[world * coords_per_world + coords[k]] = centers[frame % centers.shape[0], k] + noise[world, k]


@wp.kernel(enable_backward=False)
def quadruped_observations(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    default_q: wp.array[wp.float32],
    command: wp.vec3,
    previous_action: wp.array2d[wp.float32],
    obs: wp.array2d[wp.float32],
):
    """Each world's ANYmal policy observation, as in ``example_robot_policy``."""
    world = wp.tid()
    dofs = default_q.shape[0]
    q0, qd0 = world * (7 + dofs), world * (6 + dofs)
    rotation = wp.quat(joint_q[q0 + 3], joint_q[q0 + 4], joint_q[q0 + 5], joint_q[q0 + 6])
    velocity = wp.quat_rotate_inv(rotation, wp.vec3(joint_qd[qd0], joint_qd[qd0 + 1], joint_qd[qd0 + 2]))
    angular = wp.quat_rotate_inv(rotation, wp.vec3(joint_qd[qd0 + 3], joint_qd[qd0 + 4], joint_qd[qd0 + 5]))
    gravity = wp.quat_rotate_inv(rotation, wp.vec3(0.0, 0.0, -1.0))
    for k in range(3):
        obs[world, k] = velocity[k]
        obs[world, 3 + k] = angular[k]
        obs[world, 6 + k] = gravity[k]
        obs[world, 9 + k] = command[k]
    for k in range(dofs):
        obs[world, 12 + k] = joint_q[q0 + 7 + k] - default_q[k]
        obs[world, 12 + dofs + k] = joint_qd[qd0 + 6 + k]
        obs[world, 12 + 2 * dofs + k] = previous_action[world, k]


@wp.kernel(enable_backward=False)
def quadruped_targets(
    action: wp.array2d[wp.float32],
    default_q: wp.array[wp.float32],
    action_scale: wp.float32,
    frame: wp.int32,
    rate: wp.float32,
    scale: wp.float32,
    half_range: wp.array[wp.float32],
    noise: wp.array2d[wp.float32],
    previous_action: wp.array2d[wp.float32],
    targets: wp.array[wp.float32],
):
    """Turn each world's policy action into joint position targets, plus control noise."""
    world, k = wp.tid()
    dofs = default_q.shape[0]
    previous_action[world, k] = action[world, k]
    seed = (frame * noise.shape[0] + world) * dofs + k
    noise[world, k] = ou_noise(noise[world, k], rate, scale * half_range[k], seed)
    targets[world * (7 + dofs) + 7 + k] = default_q[k] + action_scale * action[world, k] + noise[world, k]


class SceneMotion(ABC):
    """Moves a replicated scene between timed frames."""

    @abstractmethod
    def prepare(self, world: newton.ModelBuilder) -> None:
        """Adjust one world's builder before it is replicated."""

    @abstractmethod
    def start(self, rig: "SceneRig") -> None:
        """Set the rig's scene to frame 0."""

    @abstractmethod
    def advance(self, rig: "SceneRig", frame: int) -> None:
        """Move the rig's scene to ``frame``."""


class Replay(SceneMotion):
    """Simulate one world at setup and replay it into every world, each at its own phase."""

    def __init__(self, record: Recorder):
        self.record = record

    def prepare(self, world: newton.ModelBuilder) -> None:
        # Record from a copy, since recording may simulate with collisions.
        self.frames = self.record(copy.deepcopy(world))
        _disable_collision_handling(world)

    def start(self, rig: "SceneRig") -> None:
        self.frames = [
            wp.array(f, dtype=dtype, device=rig.model.device) if f is not None else None
            for f, dtype in zip(self.frames, (wp.transformf, wp.vec3f), strict=True)
        ]
        self.advance(rig, 0)

    def advance(self, rig: "SceneRig", frame: int) -> None:
        for frames, out in zip(self.frames, (rig.state.body_q, rig.state.particle_q), strict=True):
            if frames is not None:
                wp.launch(replay_motion, dim=len(out), inputs=[frames, frame], outputs=[out], device=rig.model.device)


class Simulate(SceneMotion):
    """Step physics live, following a task's joint targets with per-world control noise.

    Args:
        solver: Creates the solver for the replicated model.
        targets: The task's joint position targets; ``None`` for scenes without actuation.
        substeps: Solver steps per frame.
        collide: Whether to run Newton's collision pipeline before each step, for solvers
            without their own collision detection.
    """

    def __init__(
        self,
        solver: Callable[[newton.Model], newton.solvers.SolverBase],
        targets: Motion | None = None,
        substeps: int = 4,
        collide: bool = False,
    ):
        self.solver_factory, self.targets, self.substeps, self.collide = solver, targets, substeps, collide

    def prepare(self, world: newton.ModelBuilder) -> None:
        self.coords_per_world = len(world.joint_q)
        self.driven = []
        if self.targets is not None:
            centers = np.stack([self.targets(world, f / MOTION_FRAME_COUNT) for f in range(MOTION_FRAME_COUNT)])
            for joint, joint_type in enumerate(world.joint_type):
                if joint_type in (JointType.FREE, JointType.FIXED):
                    continue
                for k in range(sum(world.joint_dof_dim[joint])):
                    dof = world.joint_qd_start[joint] + k
                    if world.joint_target_mode[dof] == int(JointTargetMode.POSITION):
                        limits = world.joint_limit_upper[dof] - world.joint_limit_lower[dof]
                        half_range = 0.5 * limits if 0.0 < limits < 1.0e3 else 1.0
                        self.driven.append((world.joint_q_start[joint] + k, half_range))
            self.centers = centers[:, [coord for coord, _ in self.driven]]

    def start(self, rig: "SceneRig") -> None:
        model = rig.model
        self.solver = self.solver_factory(model)
        self.state_1, self.control = model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, rig.state)
        self.pipeline = newton.CollisionPipeline(model) if self.collide else None
        self.contacts = self.pipeline.contacts() if self.collide else None
        if self.driven:
            wp.copy(self.control.joint_target_q, model.joint_q)
            device = model.device
            self.centers = wp.array(self.centers, dtype=wp.float32, device=device)
            self.coords = wp.array([c for c, _ in self.driven], dtype=wp.int32, device=device)
            self.half_range = wp.array([h for _, h in self.driven], dtype=wp.float32, device=device)
            self.noise = wp.zeros((rig.world_count, len(self.driven)), dtype=wp.float32, device=device)
            self.rate = math.exp(-1.0 / (MOTION_FPS * CONTROL_NOISE_RATE))
            self.scale = CONTROL_NOISE_STD * math.sqrt(1.0 - self.rate**2)

    def advance(self, rig: "SceneRig", frame: int) -> None:
        if self.driven:
            wp.launch(
                noisy_joint_targets,
                dim=(rig.world_count, len(self.driven)),
                inputs=[
                    self.centers,
                    self.coords,
                    self.half_range,
                    self.coords_per_world,
                    frame,
                    self.rate,
                    self.scale,
                    self.noise,
                ],
                outputs=[self.control.joint_target_q],
                device=rig.model.device,
            )
        dt = 1.0 / (MOTION_FPS * self.substeps)
        for _ in range(self.substeps):
            if self.pipeline is not None:
                self.pipeline.collide(rig.state, self.contacts)
            rig.state.clear_forces()
            self.solver.step(rig.state, self.state_1, self.control, self.contacts, dt)
            rig.state, self.state_1 = self.state_1, rig.state


class QuadrupedPolicy(SceneMotion):
    """Walk the ANYmal with Newton's MuJoCo Warp-trained locomotion policy, as ``example_robot_policy`` does.

    The policy acts every frame on a fixed velocity command, with control noise on its joint targets.

    Args:
        command: Forward [m/s], lateral [m/s] and turning [rad/s] velocity command.
    """

    def __init__(self, command: tuple[float, float, float]):
        self.command = wp.vec3(*command)

    def prepare(self, world: newton.ModelBuilder) -> None:
        asset_path, self.config = _anymal_policy_config()
        self.policy_path = asset_path / "rl_policies" / "mjw_anymal.onnx"
        dofs = self.config["num_dofs"]
        lower, upper = np.array(world.joint_limit_lower[6:]), np.array(world.joint_limit_upper[6:])
        self.half_range = np.where((upper > lower) & (upper - lower < 1.0e3), 0.5 * (upper - lower), 1.0)[:dofs]

    def start(self, rig: "SceneRig") -> None:
        from warp_nn.runtime import OnnxRuntime  # noqa: PLC0415  # part of the examples extra

        model, device = rig.model, rig.model.device
        dofs = self.config["num_dofs"]
        self.solver = newton.solvers.SolverMuJoCo(model, solver="newton", nconmax=30, njmax=100)
        self.state_1, self.control = model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, rig.state)
        wp.copy(self.control.joint_target_q, model.joint_q)
        self.policy = OnnxRuntime(str(self.policy_path), device=device)
        self.input_name, self.output_name = self.policy.inputs[0].name, self.policy.outputs[0].name
        self.obs = wp.zeros((rig.world_count, 12 + 3 * dofs), dtype=wp.float32, device=device)
        self.policy.prepare({self.input_name: self.obs})
        self.default_q = wp.array(self.config["mjw_joint_pos"], dtype=wp.float32, device=device)
        self.previous_action = wp.zeros((rig.world_count, dofs), dtype=wp.float32, device=device)
        self.noise = wp.zeros((rig.world_count, dofs), dtype=wp.float32, device=device)
        self.half_range = wp.array(self.half_range, dtype=wp.float32, device=device)
        self.rate = math.exp(-1.0 / (MOTION_FPS * CONTROL_NOISE_RATE))
        self.scale = CONTROL_NOISE_STD * math.sqrt(1.0 - self.rate**2)

    def advance(self, rig: "SceneRig", frame: int) -> None:
        device = rig.model.device
        wp.launch(
            quadruped_observations,
            dim=rig.world_count,
            inputs=[rig.state.joint_q, rig.state.joint_qd, self.default_q, self.command, self.previous_action],
            outputs=[self.obs],
            device=device,
        )
        action = self.policy({self.input_name: self.obs})[self.output_name]
        wp.launch(
            quadruped_targets,
            dim=self.previous_action.shape,
            inputs=[
                action,
                self.default_q,
                float(self.config["action_scale"]),
                frame,
                self.rate,
                self.scale,
                self.half_range,
                self.noise,
                self.previous_action,
            ],
            outputs=[self.control.joint_target_q],
            device=device,
        )
        # The policy was trained acting every 4 physics steps.
        dt = 1.0 / (MOTION_FPS * 4)
        for _ in range(4):
            rig.state.clear_forces()
            self.solver.step(rig.state, self.state_1, self.control, None, dt)
            rig.state, self.state_1 = self.state_1, rig.state


class Orbit(SceneMotion):
    """Circle the camera around its target once per loop, each world at its own phase."""

    def prepare(self, world: newton.ModelBuilder) -> None:
        _disable_collision_handling(world)

    def start(self, rig: "SceneRig") -> None:
        eye, target = np.asarray(rig.preset.camera_eye), np.asarray(rig.preset.camera_target)
        radius, angle0 = np.hypot(*(eye - target)[:2]), math.atan2(*(eye - target)[1::-1])
        poses = []
        for f in range(MOTION_FRAME_COUNT):
            angle = angle0 + 2.0 * math.pi * f / MOTION_FRAME_COUNT
            orbit_eye = (target[0] + radius * math.cos(angle), target[1] + radius * math.sin(angle), eye[2])
            camera = _look_at_transform(orbit_eye, tuple(target))
            poses.append([[camera[i] for i in range(7)]])
        self.poses = wp.array(np.array(poses, dtype=np.float32), dtype=wp.transformf, device=rig.model.device)
        self.advance(rig, 0)

    def advance(self, rig: "SceneRig", frame: int) -> None:
        wp.launch(
            replay_motion,
            dim=rig.world_count,
            inputs=[self.poses, frame],
            outputs=[rig.camera_transforms],
            device=rig.model.device,
        )


@dataclass(frozen=True)
class ScenePreset:
    """A benchmark scene: one world's worth of content, how it moves, and a camera pose."""

    build: Callable[[], newton.ModelBuilder]
    """Builds a ModelBuilder holding a single world of scene content."""

    motion: Callable[[], SceneMotion]
    """Creates the scene's motion."""

    camera_eye: tuple[float, float, float]
    """Camera position [m]."""

    camera_target: tuple[float, float, float]
    """Point the camera looks at [m]."""

    light_direction: tuple[float, float, float] | None = None
    """Directional-light travel direction; ``None`` uses the sensor default."""


SCENES: dict[str, ScenePreset] = {
    "quadruped": ScenePreset(
        _build_quadruped,
        lambda: QuadrupedPolicy(command=QUADRUPED_COMMAND),
        camera_eye=(2.2, 2.2, 1.1),
        camera_target=(0.0, 0.0, 0.45),
    ),
    "franka_cabinet": ScenePreset(
        _build_franka_cabinet,
        lambda: Simulate(
            lambda model: newton.solvers.SolverMuJoCo(model, nconmax=1, njmax=64), targets=_franka_cabinet_motion
        ),
        camera_eye=(0.1, -3.6, 1.9),
        camera_target=(1.2, -0.7, 0.65),
        light_direction=(-0.4, 1.0, -0.8),
    ),
    "shapes_256": ScenePreset(
        _build_shapes_256,
        lambda: Simulate(lambda model: newton.solvers.SolverXPBD(model, iterations=2), collide=True),
        camera_eye=(9.0, 9.0, 6.0),
        camera_target=(0.0, 0.0, 0.0),
    ),
    "cloth": ScenePreset(
        _build_cloth, lambda: Replay(_simulate_cloth), camera_eye=(2.0, 1.6, 1.6), camera_target=(0.0, 0.0, 0.5)
    ),
    "particles": ScenePreset(
        _build_particles, lambda: Replay(_simulate_granular), camera_eye=(1.6, -1.4, 1.2), camera_target=(0.0, 0.0, 0.3)
    ),
    "gaussians": ScenePreset(
        _build_gaussians,
        Orbit,
        camera_eye=(1.25, 0.0, 1.15),
        camera_target=(0.0, 0.0, 0.6),
        light_direction=_GAUSSIAN_LIGHT_DIRECTION,
    ),
}


def _look_at_transform(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> wp.transformf:
    """Camera-to-world transform at *eye* looking toward *target* (camera space: -Z forward, +Y up)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye_v
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    camera_up = np.cross(right, forward)
    rotation = np.stack([right, camera_up, -forward], axis=1)
    return wp.transformf(wp.vec3f(*eye), wp.quat_from_matrix(wp.mat33f(rotation.flatten())))


class SceneRig:
    """A moving scene replicated across worlds with a camera sensor ready to render."""

    def __init__(
        self,
        preset: ScenePreset,
        world_count: int,
        resolution: int,
        render_order: SensorCamera.RenderOrder,
        camera_fov_deg: float = 45.0,
        *,
        backend: Literal["warp", "optix"] = "warp",
    ):
        self.preset, self.world_count, self.backend = preset, world_count, backend
        world = preset.build()
        self.motion = preset.motion()
        self.motion.prepare(world)

        scene = newton.ModelBuilder()
        scene.default_bvh_cfg.mesh_constructor = "cubql"
        scene.replicate(world, world_count)
        ground = scene.add_ground_plane(color=(0.6, 0.6, 0.6))

        self.model = scene.finalize()
        self.state = self.model.state()

        light_direction = wp.vec3f(*preset.light_direction) if preset.light_direction is not None else None
        self.sensor = SensorCamera(
            self.model, backend=backend, default_clear_data=SensorCamera.ClearData(clear_color=SKY_COLOR)
        )
        self.sensor.create_default_light(enable_shadows=True, direction=light_direction)
        # The ground shows a checkerboard, as in Newton's viewer. The checkerboard clears every other
        # shape's texture, so scenes whose assets author textures (the ANYmal USD) keep a plain ground.
        if not any(
            isinstance(source, newton.Mesh) and source.texture is not None for source in self.model.shape_source
        ):
            self.sensor.assign_checkerboard_material(shape_indices=[ground])
        self.sensor.default_render_config.render_order = render_order
        self.sensor.default_render_config.tile_width = RENDER_TILE_WIDTH
        self.sensor.default_render_config.tile_height = RENDER_TILE_HEIGHT
        self.sensor.default_render_config.enable_shadows = True
        self.sensor.default_render_config.enable_textures = True
        self.sensor.default_render_config.block_dim = KERNEL_BLOCK_DIM

        # The caller owns the rays and the per-view transforms passed to update().
        self.rays = SensorCamera.compute_camera_rays_pinhole(
            resolution, resolution, camera_fov=math.radians(camera_fov_deg), device=self.model.device
        )
        camera = _look_at_transform(preset.camera_eye, preset.camera_target)
        camera_row = np.array([camera[i] for i in range(7)], dtype=np.float32)
        self.camera_transforms = wp.array(
            np.tile(camera_row, (world_count, 1)), dtype=wp.transformf, device=self.model.device
        )

        self.color_image = self.sensor.allocate_image_color(world_count, resolution, resolution)
        self.depth_image = self.sensor.allocate_image_depth(world_count, resolution, resolution)

        self.motion.start(self)
        self.model.bvh_build_shapes(self.state, bvh_constructor=BVH_CONSTRUCTOR)
        if backend == "optix":
            self.model.bvh_build_shapes(self.state, backend="optix")
        self.model.bvh_build_particles(self.state, bvh_constructor=BVH_CONSTRUCTOR)

    def advance(self, frame: int):
        """Move the scene to ``frame``: step its physics, replay its motion or move its camera."""
        self.motion.advance(self, frame)

    def refit(self):
        """Refit the shape and particle BVHs the camera traverses to the current poses."""
        self.model.bvh_refit_shapes(self.state, backend=self.backend)
        if self.model.particle_count:
            self.model.bvh_refit_particles(self.state)

    def render(self):
        """Render color and depth of the current state, syncing the deformable surfaces it moved."""
        self.sensor.update(
            self.state, self.camera_transforms, self.rays, color_image=self.color_image, depth_image=self.depth_image
        )


class SceneBenchmark(ABC):
    """Shared ASV harness; subclasses pick a scene from :data:`SCENES` and their params.

    Abstract until a subclass names its scene, so ASV does not collect it as a benchmark.
    """

    param_names = ["resolution", "world_count", "iterations"]
    render_order = RENDER_ORDER
    backend = "warp"

    @property
    @abstractmethod
    def scene(self) -> str:
        """Key of the benchmarked scene in :data:`SCENES`."""

    def setup(self, resolution: int, world_count: int, iterations: int):
        self.rig = SceneRig(SCENES[self.scene], world_count, resolution, self.render_order, backend=self.backend)
        # Compile and warm the motion, the refit and the render.
        self.rig.advance(0)
        self.rig.refit()
        self.rig.render()
        wp.synchronize()

    def run(self, iterations: int) -> float:
        """Mean time [ms] to refit and render each of the first ``iterations`` motion frames.

        CUDA events time only the BVH refit and the render; the physics step, replay or camera
        move of each frame runs between the timed regions, so the result is the camera's cost alone.
        """
        events = [(wp.Event(enable_timing=True), wp.Event(enable_timing=True)) for _ in range(iterations)]
        for frame, (start, end) in enumerate(events):
            self.rig.advance(frame)
            wp.record_event(start)
            self.rig.refit()
            self.rig.render()
            wp.record_event(end)
        wp.synchronize()
        return sum(wp.get_event_elapsed_time(start, end) for start, end in events) / iterations

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_render_color_depth(self, resolution: int, world_count: int, iterations: int) -> float:
        return self.run(iterations)

    track_render_color_depth.unit = "ms/frame"


class SensorCameraQuadruped(SceneBenchmark):
    scene = "quadruped"
    params = ([64], [4096], [MOTION_FRAME_COUNT])


class FastSensorCamera(SceneBenchmark):
    scene = "franka_cabinet"
    params = ([64], [4096], [MOTION_FRAME_COUNT])


class FastSensorCameraPixel(SceneBenchmark):
    scene = "franka_cabinet"
    render_order = SensorCamera.RenderOrder.PIXEL_PRIORITY
    params = ([64], [4096], [MOTION_FRAME_COUNT])


class SensorCameraShapes256(SceneBenchmark):
    scene = "shapes_256"
    params = ([64], [4096], [MOTION_FRAME_COUNT])


class SensorCameraCloth(SceneBenchmark):
    scene = "cloth"
    params = ([64], [4096], [MOTION_FRAME_COUNT])


class SensorCameraParticles(SceneBenchmark):
    scene = "particles"
    params = ([64], [4096], [MOTION_FRAME_COUNT])


class SensorCameraGaussians(SceneBenchmark):
    scene = "gaussians"
    params = ([64], [4096], [MOTION_FRAME_COUNT])


PREVIEW_WORLD_COUNTS = (1, 16)


def _preview_sky(rig: SceneRig, views_per_row: int) -> np.ndarray:
    """Sky colors behind a preview grid, blending from the horizon to the zenith with ray elevation."""
    directions = rig.rays.numpy()[:, :, 0, 1]
    rotation = np.array(wp.quat_to_matrix(wp.quatf(*rig.camera_transforms.numpy()[0, 3:7])), dtype=np.float32).reshape(
        3, 3
    )
    elevation = directions @ rotation[2] / np.linalg.norm(directions, axis=-1)
    blend = np.clip(elevation / 0.5, 0.0, 1.0)[..., None] ** 0.7
    zenith, horizon = np.array(SKY_ZENITH, dtype=np.float32), np.array(SKY_HORIZON, dtype=np.float32)
    return np.tile(horizon + (zenith - horizon) * blend, (views_per_row, views_per_row, 1))


def write_preview_images(
    scene_names: list[str], output_dir: Path, image_size: int = 512, backend: Literal["warp", "optix"] = "warp"
) -> list[Path]:
    """Write an animated GIF of one motion loop of each scene for every entry in :data:`PREVIEW_WORLD_COUNTS`.

    Single-world previews render at ``image_size``; multi-world previews tile a
    square grid of per-world renders into the same overall image size.
    """
    from PIL import Image  # noqa: PLC0415  # only needed for previews (part of the examples extra)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for name in scene_names:
        for world_count in PREVIEW_WORLD_COUNTS:
            views_per_row = math.isqrt(world_count)
            rig = SceneRig(SCENES[name], world_count, image_size // views_per_row, RENDER_ORDER, backend=backend)
            sky = _preview_sky(rig, views_per_row)
            horizon = np.array(SKY_HORIZON, dtype=np.float32)
            images = []
            for frame in range(MOTION_FRAME_COUNT):
                rig.advance(frame)
                if frame % 2:
                    continue
                rig.refit()
                rig.render()
                rgba = SensorCamera.Utils.flatten_color_image_to_rgba(rig.color_image, views_per_row=views_per_row)
                rgba = rgba.numpy().astype(np.float32)
                # Paint the sky behind each view (background pixels have alpha 0) and fade distant
                # surfaces into the horizon haze, as Newton's viewer does with its sky and fog.
                alpha = rgba[..., 3:] / 255.0
                depth = rig.depth_image.numpy()
                depth = depth.reshape(views_per_row, views_per_row, *depth.shape[1:]).swapaxes(1, 2)
                haze = 1.0 - np.exp(-((depth.reshape(alpha.shape) / HAZE_DISTANCE) ** 2))
                surface = rgba[..., :3] + (horizon - rgba[..., :3]) * haze
                rgb = surface * alpha + sky * (1.0 - alpha)
                images.append(Image.fromarray(rgb.round().astype(np.uint8)))
            path = output_dir / f"{name}_{world_count}_world{'s' if world_count > 1 else ''}.gif"
            images[0].save(path, save_all=True, append_images=images[1:], duration=66, loop=0)
            written.append(path)
    return written


def print_fps(name: str, frame_ms: float, resolution: int, world_count: int, iterations: int):
    """Print a benchmark's refit and render time per frame and the camera frames rendered per second."""
    title = f"{name} average"
    average = f"{frame_ms:.2f} ms"
    fps = f"({world_count * 1000.0 / frame_ms:,.2f} fps)"
    print(f"{title} {'.' * (50 - len(title) - len(average))} {average} {fps}")


def print_fps_results(results: dict[tuple[str, tuple[int, int, int]], float]):
    print()
    print("=== Benchmark Results (FPS) ===")
    for (method_name, params), avg in results.items():
        print_fps(method_name, avg, *params)
    print()


if __name__ == "__main__":
    import argparse

    from newton.utils import run_benchmark

    benchmark_list = {
        "FastSensorCamera": FastSensorCamera,
        "FastSensorCameraPixel": FastSensorCameraPixel,
        "SensorCameraQuadruped": SensorCameraQuadruped,
        "SensorCameraShapes256": SensorCameraShapes256,
        "SensorCameraCloth": SensorCameraCloth,
        "SensorCameraParticles": SensorCameraParticles,
        "SensorCameraGaussians": SensorCameraGaussians,
    }

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "-b",
        "--bench",
        default=None,
        action="append",
        choices=benchmark_list.keys(),
        help="Run a specific benchmark; may be repeated to run multiple (e.g., --bench A --bench B).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Write GIF previews of each scene (single world and 4x4 world grid) instead of benchmarking.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("sensor_camera_previews"),
        help="Directory for preview images.",
    )
    parser.add_argument(
        "--preview-size",
        type=int,
        default=512,
        help="Preview image width and height [px].",
    )
    parser.add_argument(
        "--backend",
        choices=["warp", "optix"],
        default="warp",
        help="Camera shape-traversal backend.",
    )
    args = parser.parse_known_args()[0]

    if args.preview:
        for path in write_preview_images(
            sorted(SCENES), args.preview_dir, image_size=args.preview_size, backend=args.backend
        ):
            print(f"Wrote {path}")
    else:
        for key in args.bench or benchmark_list.keys():
            benchmark_list[key].backend = args.backend
            try:
                result = run_benchmark(benchmark_list[key])
            except RuntimeError as error:
                # OptiX rejects content it cannot trace yet (particles, deformables, Gaussians).
                if args.backend != "optix":
                    raise
                print(f"Skipping {key} on OptiX: {error}")
                continue
            print_fps_results(result)
