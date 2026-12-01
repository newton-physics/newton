# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rendering benchmarks for the site-backed camera sensor.

``FastSensorCamera`` and ``FastSensorCameraPixel`` measure a Franka opening a
kitchen drawer with tiled and pixel-priority rendering in CI. The other scene
benchmarks cover varying visual complexity and are intended for hill-climbing
renderer performance:

- ``franka_cabinet``: part of the newton-assets kitchen's counter run; a Franka pulls a drawer open and pushes it shut.
- ``quadruped``: an ANYmal D quadruped trotting in place while turning.
- ``shapes_256``: 256 primitive shapes raining onto the ground and tumbling as they fall.
- ``cloth``: a 32x32-vertex cloth (1,922 triangles) dropping onto a sphere and draping over it.
- ``particles``: a block of granular material collapsing onto a box and the ground.
- ``gaussians``: the Franka picking up a rubber duck made of 20,000 Gaussian splats from a table and putting it down.

Like MuJoCo Warp's render benchmarks, which replay recorded task trajectories, every scene moves:
one world's motion is recorded at setup, by keyframes or by simulating the cloth and the
granular material, and each frame replays it into every world at a different phase. Only the
shape and particle BVH refit and the render, including the deformable sync it performs, are
timed. Replaying the motion and the simulation that recorded it are not, so solver speed
does not move the rendering numbers; a change in how the cloth or granular material moves
still changes what is rendered.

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
import os
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

import newton
import newton.utils
from newton import ShapeFlags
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

# Nominal standing configuration, from Isaac Lab's ANYmal locomotion configs.
_ANYMAL_STANDING_POSE = {
    "LF_HAA": 0.0,
    "LF_HFE": 0.4,
    "LF_KFE": -0.8,
    "RF_HAA": 0.0,
    "RF_HFE": 0.4,
    "RF_KFE": -0.8,
    "LH_HAA": 0.0,
    "LH_HFE": -0.4,
    "LH_KFE": 0.8,
    "RH_HAA": 0.0,
    "RH_HFE": -0.4,
    "RH_KFE": 0.8,
}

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


def _disable_collision_handling(builder: newton.ModelBuilder) -> None:
    """Strip collision flags so finalization skips collision-pair generation.

    Rendering does not consume collision state, and pair enumeration dominates
    model build time at benchmark world counts.
    """
    collide = int(ShapeFlags.COLLIDE_SHAPES) | int(ShapeFlags.COLLIDE_PARTICLES)
    builder.shape_flags = [int(flags) & ~collide for flags in builder.shape_flags]
    builder.shape_collision_filter_pairs = []


def _build_quadruped() -> newton.ModelBuilder:
    """An ANYmal D quadruped standing on the ground."""
    builder = newton.ModelBuilder()
    asset_path = newton.utils.download_asset("anybotics_anymal_d")
    builder.add_usd(
        str(asset_path / "usd" / "anymal_d.usda"),
        enable_self_collisions=False,
        hide_collision_shapes=True,
    )
    builder.joint_q[:3] = [0.0, 0.0, 0.62]
    _set_joint_positions(builder, _ANYMAL_STANDING_POSE)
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
    return builder


def _build_shapes_256() -> newton.ModelBuilder:
    """A 16x16 grid of primitive shapes (spheres, boxes, capsules, cylinders) resting on the ground."""
    builder = newton.ModelBuilder()
    rng = random.Random(1234)
    grid = math.isqrt(_MANY_SHAPES_COUNT)
    spacing = 0.8
    for index in range(_MANY_SHAPES_COUNT):
        row, col = divmod(index, grid)
        position = wp.vec3(
            (col - (grid - 1) / 2.0) * spacing,
            (row - (grid - 1) / 2.0) * spacing,
            0.25,
        )
        orientation = wp.quat_rpy(
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
        )
        body = builder.add_body(xform=wp.transform(position, orientation))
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
_DUCK_SCALE = 1.25
"""Scale of the rubber duck, which is 6.2 cm long at scale 1."""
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


def _duck_splats() -> newton.Gaussian:
    """The newton-assets rubber duck as Gaussian splats lying flat on its surface, like a scanned object."""
    from pxr import Usd, UsdGeom  # noqa: PLC0415

    stage = Usd.Stage.Open(str(newton.utils.download_asset("manipulation_objects/rubber_duck") / "model.usda"))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/root/Model/SurfaceMesh"))
    to_world = UsdGeom.Xformable(mesh.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    points = _DUCK_SCALE * np.array([to_world.Transform(p) for p in mesh.GetPointsAttr().Get()])
    triangles = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]

    # Sample the surface uniformly by area.
    rng = np.random.default_rng(1)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    faces = rng.choice(len(triangles), _GAUSSIAN_SPLATS, p=area / area.sum())
    u, v = rng.random((2, _GAUSSIAN_SPLATS))
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    corners = triangles[faces]
    positions = (
        corners[:, 0] + u[:, None] * (corners[:, 1] - corners[:, 0]) + v[:, None] * (corners[:, 2] - corners[:, 0])
    )

    # Flat splats: rotate each one's thin z axis onto its face normal.
    normals = cross[faces] / np.linalg.norm(cross[faces], axis=1, keepdims=True)
    half = normals + np.array([0.0, 0.0, 1.0])
    half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1.0e-6)
    rotations = np.concatenate([np.cross([0.0, 0.0, 1.0], half), np.sum(half * [0.0, 0.0, 1.0], 1, keepdims=True)], 1)
    rotations[normals[:, 2] < -0.999] = [1.0, 0.0, 0.0, 0.0]
    radius = 1.2 * math.sqrt(area.sum() / _GAUSSIAN_SPLATS)

    # A yellow duck with an orange bill on the front (-y) of its head.
    head = positions[:, 2] > positions[:, 2].min() + 0.5 * np.ptp(positions[:, 2])
    head_z, head_y = positions[head, 2], positions[head, 1]
    beak = (
        head
        & (positions[:, 1] < head_y.min() + 0.3 * np.ptp(head_y))
        & (positions[:, 2] > head_z.min() + 0.1 * np.ptp(head_z))
        & (positions[:, 2] < head_z.min() + 0.55 * np.ptp(head_z))
    )
    color = np.where(beak[:, None], [0.95, 0.45, 0.1], [0.98, 0.82, 0.15]) + rng.uniform(
        -0.04, 0.04, (_GAUSSIAN_SPLATS, 3)
    )
    return newton.Gaussian(
        positions=positions.astype(np.float32),
        rotations=rotations.astype(np.float32),
        scales=np.tile([radius, radius, 0.2 * radius], (_GAUSSIAN_SPLATS, 1)).astype(np.float32),
        opacities=np.full(_GAUSSIAN_SPLATS, 0.95, dtype=np.float32),
        # Degree-0 spherical harmonics coefficients of ``color``.
        sh_coeffs=((color - 0.5) / 0.28209479177387814).astype(np.float32),
    )


def _build_gaussians() -> newton.ModelBuilder:
    """The Franka at a table, beside a rubber duck made of Gaussian splats."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0.45, 0.0, 0.5 * _TABLE_HEIGHT), wp.quat_identity()),
        hx=0.5,
        hy=0.55,
        hz=0.5 * _TABLE_HEIGHT,
        color=(0.62, 0.45, 0.3),
    )
    _add_franka(builder, wp.transform(wp.vec3(0.0, 0.0, _TABLE_HEIGHT), wp.quat_identity()))
    duck = builder.add_body(xform=wp.transform(wp.vec3(*_DUCK_PICK, _DUCK_HEIGHT), wp.quat_identity()), label="duck")
    builder.add_shape_gaussian(duck, gaussian=_duck_splats())
    return builder


# A motion maps a one-world model and a loop phase in [0, 1) to that world's joint
# coordinates, which become body poses.
Motion = Callable[[newton.Model, float], np.ndarray]

# A recorder records one world's motion over a loop of MOTION_FRAME_COUNT frames, from the
# scene's builder: body poses ``[frame, body, 7]`` and particle positions ``[frame, particle, 3]``,
# ``None`` where the world has none.
Recorder = Callable[[newton.ModelBuilder], tuple[np.ndarray | None, np.ndarray | None]]

MOTION_FRAME_COUNT = 120
"""Frames in one loop of a scene's motion."""

MOTION_FPS = 60.0
"""Frame rate [Hz] at which the simulated motions are recorded."""


def _keyframes(t: float, times: list[float], values: list[list[float]]) -> np.ndarray:
    """Interpolate each column of ``values`` linearly between keyframes at ``times``."""
    return np.array([np.interp(t, times, column) for column in np.asarray(values, dtype=np.float64).T])


def _joint_coordinates(model: newton.Model) -> dict[str, int]:
    """First coordinate index of each joint, by the last path component of its label."""
    starts = model.joint_q_start.numpy()
    return {label.rsplit("/", 1)[-1]: int(starts[j]) for j, label in enumerate(model.joint_label)}


def _quat_about_z(angle: float) -> list[float]:
    return [0.0, 0.0, math.sin(0.5 * angle), math.cos(0.5 * angle)]


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton products of ``(..., 4)`` xyzw quaternions."""
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - np.sum(av * bv, -1, keepdims=True)], -1)


def _fall(t: np.ndarray, start: np.ndarray, duration: float) -> np.ndarray:
    """Remaining fall height fraction in [0, 1]: 1 before ``start``, easing to 0 like a dropped object."""
    return 1.0 - np.clip((t - start) / duration, 0.0, 1.0) ** 2


# Arm joint values [rad] from inverse kinematics on the hand's TCP: hovering in front of the
# upper left drawer's handle, then holding the handle with the drawer opened by 0, 0.1, 0.2 and 0.3 m.
_FRANKA_PREGRASP = [1.762, -1.287, -0.741, -1.984, -2.073, 2.091, 0.118]
_FRANKA_PULL = [
    [2.027, -1.214, -0.94, -1.621, -2.167, 2.23, 0.042],
    [1.797, -1.27, -0.777, -1.931, -2.091, 2.117, 0.112],
    [1.63, -1.351, -0.593, -2.164, -1.972, 2.006, 0.135],
    [1.516, -1.441, -0.388, -2.328, -1.81, 1.892, 0.13],
]


def _set_franka(q: np.ndarray, coords: dict[str, int], arm: list[float] | np.ndarray, fingers: float) -> None:
    q[[coords[f"fr3_joint{i}"] for i in range(1, 8)]] = arm
    q[[coords["fr3_finger_joint1"], coords["fr3_finger_joint2"]]] = fingers


def _franka_cabinet_motion(model: newton.Model, t: float) -> np.ndarray:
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
    coords = _joint_coordinates(model)
    q = model.joint_q.numpy()
    # The drawer slides open along -y.
    q[coords["stack_1_main_group_2_slidejoint"]] = -drawer
    _set_franka(q, coords, arm, fingers)
    return q


def _quadruped_motion(model: newton.Model, t: float) -> np.ndarray:
    """Trot in place, diagonal leg pairs swinging in turn, while turning once per loop."""
    coords = _joint_coordinates(model)
    q = model.joint_q.numpy()
    phase = 2.0 * math.pi * 6.0 * t
    q[2] += 0.015 * math.cos(2.0 * phase)
    q[3:7] = _quat_about_z(2.0 * math.pi * t)
    for leg, pair in (("LF", 0), ("RH", 0), ("RF", 1), ("LH", 1)):
        swing = max(0.0, math.sin(phase + math.pi * pair))
        side = 1.0 if leg[1] == "F" else -1.0
        # Flex the hip and knee to lift the foot; hind legs bend the opposite way.
        q[coords[f"{leg}_HFE"]] = _ANYMAL_STANDING_POSE[f"{leg}_HFE"] + side * 0.35 * swing
        q[coords[f"{leg}_KFE"]] = _ANYMAL_STANDING_POSE[f"{leg}_KFE"] - side * 0.7 * swing
    return q


def _shapes_256_motion(model: newton.Model, t: float) -> np.ndarray:
    """Rain every shape onto the ground from 3 m, tumbling about its own axis until it lands."""
    rng = np.random.default_rng(7)
    start = rng.uniform(0.0, 0.6, _MANY_SHAPES_COUNT)
    axes = rng.normal(size=(_MANY_SHAPES_COUNT, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    q = model.joint_q.numpy().reshape(_MANY_SHAPES_COUNT, 7)
    fall = _fall(t, start, 0.25)
    q[:, 2] += 3.0 * fall
    angle = 6.0 * fall[:, None]
    q[:, 3:] = _quat_multiply(np.concatenate([axes * np.sin(0.5 * angle), np.cos(0.5 * angle)], 1), q[:, 3:])
    return q.reshape(-1)


# The duck is picked at _DUCK_PICK and put down at _DUCK_PLACE [m] on the table.
_DUCK_PICK = (0.5, -0.22)
_DUCK_PLACE = (0.5, 0.22)
_DUCK_HEIGHT = _TABLE_HEIGHT + _DUCK_SCALE * 0.04
"""Height of the duck's center [m] when it rests on the table."""

# Arm joint values [rad] of Isaac Lab's lift task home pose, and from inverse kinematics on the
# hand's TCP pointing down: 0.18 m above the duck at its pick and place poses, and grasping it there.
_FRANKA_HOME = [0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741]
_FRANKA_ABOVE_PICK = [-0.371, 0.116, -0.044, -2.192, 0.007, 2.308, 0.366]
_FRANKA_AT_PICK = [-0.357, 0.489, -0.052, -2.216, 0.057, 2.704, 0.33]
_FRANKA_ABOVE_PLACE = [0.371, 0.116, 0.044, -2.192, -0.007, 2.308, -0.366]
_FRANKA_AT_PLACE = [0.357, 0.489, 0.052, -2.216, -0.057, 2.704, -0.33]


def _hand_pose(model: newton.Model, q: np.ndarray) -> np.ndarray:
    state = model.state()
    newton.eval_fk(model, wp.array(q, dtype=wp.float32, device=model.device), model.joint_qd, state)
    hand = next(i for i, label in enumerate(model.body_label) if label.endswith("fr3_hand"))
    return state.body_q.numpy()[hand]


def _gaussians_motion(model: newton.Model, t: float) -> np.ndarray:
    """Pick the splat duck up, put it down turned at the other end of the table, then bring it back."""
    opened, closed = _FRANKA_FINGERS_OPEN, 0.033
    # Each half loop carries the duck from ``src`` to ``dst``. Columns: phase in the half loop,
    # arm joints [rad], finger opening [m].
    half = 0 if t < 0.5 else 1
    src, dst = ((_FRANKA_ABOVE_PICK, _FRANKA_AT_PICK), (_FRANKA_ABOVE_PLACE, _FRANKA_AT_PLACE))[:: 1 - 2 * half]
    frames = [
        (0.00, _FRANKA_HOME, opened),
        (0.12, src[0], opened),
        (0.24, src[1], opened),
        (0.32, src[1], closed),
        (0.46, src[0], closed),
        (0.62, dst[0], closed),
        (0.74, dst[1], closed),
        (0.82, dst[1], opened),
        (0.94, dst[0], opened),
        (1.00, _FRANKA_HOME, opened),
    ]
    phase = 2.0 * t - half
    *arm, fingers = _keyframes(phase, [f[0] for f in frames], [[*f[1], f[2]] for f in frames])
    coords = _joint_coordinates(model)
    q = model.joint_q.numpy()
    _set_franka(q, coords, arm, fingers)

    # The duck rides in the closed hand and stays where the hand puts it, so it rests where
    # the first half loop put it down at the start of the second one.
    def carried(duck: wp.transform, grasp: list[float], hand: list[float] | np.ndarray) -> wp.transform:
        held = wp.transform_multiply(
            wp.transform_inverse(wp.transform(*_hand_pose(model, _with_arm(q, coords, grasp)))), duck
        )
        return wp.transform_multiply(wp.transform(*_hand_pose(model, _with_arm(q, coords, hand))), held)

    duck = wp.transform(wp.vec3(*_DUCK_PICK, _DUCK_HEIGHT), wp.quat_identity())
    if half:
        duck = carried(duck, _FRANKA_AT_PICK, _FRANKA_AT_PLACE)
    if phase >= 0.32:
        duck = carried(duck, src[1], dst[1] if phase >= 0.74 else arm)
    q[coords["duck_free_joint"] : coords["duck_free_joint"] + 7] = list(duck)
    return q


def _with_arm(q: np.ndarray, coords: dict[str, int], arm: list[float] | np.ndarray) -> np.ndarray:
    q = q.copy()
    q[[coords[f"fr3_joint{i}"] for i in range(1, 8)]] = arm
    return q


def keyframed(motion: Motion) -> Recorder:
    """Record a joint-space ``motion`` by evaluating forward kinematics at each frame."""

    def record(world: newton.ModelBuilder) -> tuple[np.ndarray | None, np.ndarray | None]:
        model = world.finalize()
        state = model.state()
        body_q = []
        for frame in range(MOTION_FRAME_COUNT):
            joint_q = motion(model, frame / MOTION_FRAME_COUNT)
            newton.eval_fk(model, wp.array(joint_q, dtype=wp.float32, device=model.device), model.joint_qd, state)
            body_q.append(state.body_q.numpy())
        return np.stack(body_q), None

    return record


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


@dataclass(frozen=True)
class ScenePreset:
    """A benchmark scene: one world's worth of content plus a camera pose."""

    build: Callable[[], newton.ModelBuilder]
    """Builds a ModelBuilder holding a single world of scene content."""

    record: Recorder
    """Records the scene's looping task motion from a fresh :attr:`build`."""

    camera_eye: tuple[float, float, float]
    """Camera position [m]."""

    camera_target: tuple[float, float, float]
    """Point the camera looks at [m]."""

    light_direction: tuple[float, float, float] | None = None
    """Directional-light travel direction; ``None`` uses the sensor default."""


SCENES: dict[str, ScenePreset] = {
    "quadruped": ScenePreset(
        _build_quadruped, keyframed(_quadruped_motion), camera_eye=(2.2, 2.2, 1.1), camera_target=(0.0, 0.0, 0.45)
    ),
    "franka_cabinet": ScenePreset(
        _build_franka_cabinet,
        keyframed(_franka_cabinet_motion),
        camera_eye=(0.1, -3.6, 1.9),
        camera_target=(1.2, -0.7, 0.65),
        light_direction=(-0.4, 1.0, -0.8),
    ),
    "shapes_256": ScenePreset(
        _build_shapes_256, keyframed(_shapes_256_motion), camera_eye=(9.0, 9.0, 6.0), camera_target=(0.0, 0.0, 0.0)
    ),
    "cloth": ScenePreset(_build_cloth, _simulate_cloth, camera_eye=(2.0, 1.6, 1.6), camera_target=(0.0, 0.0, 0.5)),
    "particles": ScenePreset(
        _build_particles, _simulate_granular, camera_eye=(1.6, -1.4, 1.2), camera_target=(0.0, 0.0, 0.3)
    ),
    "gaussians": ScenePreset(
        _build_gaussians,
        keyframed(_gaussians_motion),
        camera_eye=(1.35, -0.85, 1.0),
        camera_target=(0.35, 0.0, 0.5),
        light_direction=(-0.6, -0.4, -1.0),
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


WORLD_PHASE_STRIDE = 37
"""Frames between the motion phases of neighboring worlds, so worlds show different poses."""


@wp.kernel(enable_backward=False)
def replay_motion(frames: wp.array2d[Any], frame: wp.int32, out: wp.array[Any]):
    """Write one world's recorded ``frames`` into every world of ``out``, each at its own phase."""
    i = wp.tid()
    world, index = i // frames.shape[1], i % frames.shape[1]
    out[i] = frames[(frame + world * WORLD_PHASE_STRIDE) % frames.shape[0], index]


def record_motion(
    preset: ScenePreset, device: wp.DeviceLike, world: newton.ModelBuilder | None = None
) -> tuple[wp.array | None, wp.array | None]:
    """Record one world's body and particle poses over a loop; ``None`` where it has none.

    Records from ``world``, which it may modify, or from a fresh :attr:`ScenePreset.build`.
    """
    with wp.ScopedDevice(device):
        frames = preset.record(world if world is not None else preset.build())
    return tuple(
        wp.array(f, dtype=dtype, device=device) if f is not None else None
        for f, dtype in zip(frames, (wp.transformf, wp.vec3f), strict=True)
    )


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
        world = preset.build()
        # Record from a copy, since recording may simulate with collisions.
        self.body_frames, self.particle_frames = record_motion(preset, wp.get_device(), copy.deepcopy(world))
        _disable_collision_handling(world)

        camera = _look_at_transform(preset.camera_eye, preset.camera_target)

        scene = newton.ModelBuilder()
        scene.default_bvh_cfg.mesh_constructor = "cubql"
        scene.replicate(world, world_count)
        ground = scene.add_ground_plane(color=(0.6, 0.6, 0.6))

        self.model = scene.finalize()
        self.state = self.model.state()
        self.backend = backend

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
        # World-fixed camera: point every world's view from the same look-at pose.
        camera_row = np.array([camera[i] for i in range(7)], dtype=np.float32)
        self.camera_transforms = wp.array(
            np.tile(camera_row, (world_count, 1)), dtype=wp.transformf, device=self.model.device
        )

        self.color_image = self.sensor.allocate_image_color(world_count, resolution, resolution)
        self.depth_image = self.sensor.allocate_image_depth(world_count, resolution, resolution)

        self.pose(0)
        self.model.bvh_build_shapes(self.state, bvh_constructor=BVH_CONSTRUCTOR)
        if backend == "optix":
            self.model.bvh_build_shapes(self.state, backend="optix")
        self.model.bvh_build_particles(self.state, bvh_constructor=BVH_CONSTRUCTOR)

    def pose(self, frame: int):
        """Replay motion ``frame`` into every world's bodies and particles."""
        for frames, out in ((self.body_frames, self.state.body_q), (self.particle_frames, self.state.particle_q)):
            if frames is not None:
                wp.launch(replay_motion, dim=len(out), inputs=[frames, frame], outputs=[out], device=self.model.device)

    def refit(self):
        """Refit the shape and particle BVHs the camera traverses to the current poses."""
        self.model.bvh_refit_shapes(self.state, backend=self.backend)
        if self.model.particle_count:
            self.model.bvh_refit_particles(self.state)

    def step(self, frame: int):
        """Move the scene to motion ``frame`` and refit the BVHs the camera traverses."""
        self.pose(frame)
        self.refit()

    def render(self, color: bool = True, depth: bool = True):
        """Render the current state, syncing the deformable surfaces it moved."""
        self.sensor.update(
            self.state,
            self.camera_transforms,
            self.rays,
            color_image=self.color_image if color else None,
            depth_image=self.depth_image if depth else None,
        )


def _pr_gate_skips_output(color: bool, depth: bool, selected_modes: tuple[tuple[bool, bool], ...]) -> bool:
    return bool(os.environ.get("NEWTON_ASV_PR_GATE")) and (color, depth) not in selected_modes


class SceneBenchmark(ABC):
    """Shared ASV harness; subclasses pick a scene from :data:`SCENES` and their params.

    Abstract until a subclass names its scene, so ASV does not collect it as a benchmark.
    """

    param_names = ["resolution", "world_count", "iterations"]
    render_order = RENDER_ORDER
    backend = "warp"
    pr_gate_output_modes: tuple[tuple[bool, bool], ...] | None = None

    @property
    @abstractmethod
    def scene(self) -> str:
        """Key of the benchmarked scene in :data:`SCENES`."""

    def setup(self, resolution: int, world_count: int, iterations: int):
        self.rig = SceneRig(SCENES[self.scene], world_count, resolution, self.render_order, backend=self.backend)
        output_modes = ((True, True), (True, False), (False, True))
        if os.environ.get("NEWTON_ASV_PR_GATE") and self.pr_gate_output_modes is not None:
            output_modes = self.pr_gate_output_modes
        # Compile and warm the update and each output combination selected by this ASV run.
        self.rig.step(0)
        for color, depth in output_modes:
            self.rig.render(color=color, depth=depth)
        wp.synchronize()

    def run(self, iterations: int, color: bool, depth: bool) -> float:
        """Mean time [ms] to refit and render each of the first ``iterations`` motion frames.

        CUDA events time only the BVH refit and the render; replaying each frame's poses runs
        between the timed regions, so the result is the camera's cost alone.
        """
        events = [(wp.Event(enable_timing=True), wp.Event(enable_timing=True)) for _ in range(iterations)]
        for frame, (start, end) in enumerate(events):
            self.rig.pose(frame)
            wp.record_event(start)
            self.rig.refit()
            self.rig.render(color=color, depth=depth)
            wp.record_event(end)
        wp.synchronize()
        return sum(wp.get_event_elapsed_time(start, end) for start, end in events) / iterations

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_render_color_depth(self, resolution: int, world_count: int, iterations: int) -> float:
        return self.run(iterations, color=True, depth=True)

    track_render_color_depth.unit = "ms/frame"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_render_color_only(self, resolution: int, world_count: int, iterations: int) -> float:
        return self.run(iterations, color=True, depth=False)

    track_render_color_only.unit = "ms/frame"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0)
    def track_render_depth_only(self, resolution: int, world_count: int, iterations: int) -> float:
        return self.run(iterations, color=False, depth=True)

    track_render_depth_only.unit = "ms/frame"


class SensorCameraQuadruped(SceneBenchmark):
    scene = "quadruped"
    params = ([64], [4096], [50])


class FastSensorCamera(SceneBenchmark):
    scene = "franka_cabinet"
    pr_gate_output_modes = ((True, True), (False, True))
    params = ([64], [4096], [50])

    @skip_benchmark_if(wp.get_cuda_device_count() == 0 or _pr_gate_skips_output(True, False, pr_gate_output_modes))
    def track_render_color_only(self, resolution: int, world_count: int, iterations: int) -> float:
        return super().track_render_color_only(resolution, world_count, iterations)

    track_render_color_only.unit = "ms/frame"


class FastSensorCameraPixel(SceneBenchmark):
    scene = "franka_cabinet"
    render_order = SensorCamera.RenderOrder.PIXEL_PRIORITY
    pr_gate_output_modes = ((True, True),)
    params = ([64], [4096], [50])

    @skip_benchmark_if(wp.get_cuda_device_count() == 0 or _pr_gate_skips_output(True, False, pr_gate_output_modes))
    def track_render_color_only(self, resolution: int, world_count: int, iterations: int) -> float:
        return super().track_render_color_only(resolution, world_count, iterations)

    track_render_color_only.unit = "ms/frame"

    @skip_benchmark_if(wp.get_cuda_device_count() == 0 or _pr_gate_skips_output(False, True, pr_gate_output_modes))
    def track_render_depth_only(self, resolution: int, world_count: int, iterations: int) -> float:
        return super().track_render_depth_only(resolution, world_count, iterations)

    track_render_depth_only.unit = "ms/frame"


class SensorCameraShapes256(SceneBenchmark):
    scene = "shapes_256"
    params = ([64], [4096], [50])


class SensorCameraCloth(SceneBenchmark):
    scene = "cloth"
    params = ([64], [4096], [50])


class SensorCameraParticles(SceneBenchmark):
    scene = "particles"
    params = ([64], [4096], [50])


class SensorCameraGaussians(SceneBenchmark):
    scene = "gaussians"
    params = ([64], [4096], [50])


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
            for frame in range(0, MOTION_FRAME_COUNT, 2):
                rig.step(frame)
                rig.render(color=True, depth=True)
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
