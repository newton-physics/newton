# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example G1 Trampoline

A free-floating Unitree G1 drops onto a tensioned cloth disk. A trained
feedback policy commands the joints at 60 Hz. Style3D solves the robot,
trampoline and their contacts together at 240 Hz.

Success criteria:
- The heels start at 0.55 m above the ground, over the center of the disk.
- The mat deflects on landing while its fixed rim stays at 0.5 m.
- Both feet repeatedly leave the mat and land again with the pelvis upright.

Runs:
- `python -m newton.examples g1_trampoline`
- `python -m newton.examples g1_trampoline --world-count 4`
  - Each world has its own G1 jumping on a separate mat.
"""

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
from newton.solvers import SolverStyle3D, style3d

_MAT_HEIGHT = 0.5
_SOLE_CENTER = wp.vec3(0.035, 0.0, -0.035)
_HEEL = wp.vec3(-0.05, 0.0, -0.035)
_DEFAULT_PERIOD = 38

# Keep the trained coefficients grouped in _jump input order.
# fmt: off
_DEFAULT_WEIGHTS = (
    0.04509112, 0.3462869, 0.46091932, 0.042186007, -0.09225372, 0.028963229,  # knee waveform and vertical velocity
    0.031234814, -0.015329339, 0.023843244, -0.017038388, -0.03843018, 0.00016837873,  # hip and toe waveforms
    3.7155666, 0.39982957, 0.31464323, -0.08455154,  # ankle pitch
    -0.027856503, 0.008998855, -0.1531105, -0.11559381,  # hip pitch
    1.0690655, 0.012323814, 0.8933759, -0.042461224,  # ankle roll
    -0.82355535, -0.061224405, -0.34538314, -0.04199648,  # hip roll
    0.15359198, -0.015351565, 0.026265845, -0.086248025,  # differential knee flexion
    -0.15835989, -0.017272685, -0.16945112, 0.082372114,  # heading and arm swing
    0.16412291, -0.14188136, -0.15079473, -0.024876088, -0.041246857,  # center of mass velocity
    -0.048731226, -0.043851398, -0.009027389, -0.039501425, 0.04677885,  # heading and lateral balance
    0.15299486, 0.012072526,  # fore-aft foot placement
)
# fmt: on


def _add_trampoline(builder, stiffness):
    """Triangulate six sectors of the unit disk with denser sampling near the feet."""
    rings = 18
    points = [(0.0, 0.0, 0.0)]
    triangles = []
    for ring in range(1, rings + 1):
        first = len(points)
        prev = first - 6 * (ring - 1)
        radius = (ring / rings) ** 1.22
        for j in range(6 * ring):
            theta = j * np.pi / (3 * ring)
            points.append((radius * np.cos(theta), radius * np.sin(theta), 0.0))

        # Each sector gains one edge per ring. Alternate outer and inner edges.
        for sector in range(6):
            for j in range(ring):
                outer = sector * ring + j
                inner = sector * (ring - 1) + j
                a = first + outer
                b = first + (outer + 1) % (6 * ring)
                c = prev + inner % (6 * (ring - 1)) if ring > 1 else 0
                triangles.append((c, a, b))
                if j:
                    triangles.append((prev + inner - 1, a, c))

    vertices = np.asarray(points, dtype=np.float32)
    indices = np.asarray(triangles, dtype=np.int32)
    style3d.add_cloth_mesh(
        builder,
        pos=(0.0, 0.0, _MAT_HEIGHT),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        vertices=vertices,
        indices=indices,
        # The unloaded panel is smaller than the frame, giving the mat its tension.
        panel_verts=0.9 * vertices[:, :2],
        density=1.1,
        tri_aniso_ke=wp.vec3(stiffness, stiffness, 0.35 * stiffness),
        edge_aniso_ke=wp.vec3(1.0e-4),
        tri_kd=0.0,
        # Leave clearance for the cloth spans between particles at the toes.
        particle_radius=0.015,
        label="trampoline",
    )
    for i in range(first, len(points)):
        builder.particle_flags[i] &= ~newton.ParticleFlags.ACTIVE
    return first


def _make_mat_texture():
    """Create a rubber tread and molded rings in the mat's rest space."""
    axis = np.linspace(-1.0, 1.0, 512, dtype=np.float32)
    x, y = axis[None, :], axis[:, None]
    radius = np.hypot(x, y)

    # Crossed diagonal grooves form the diamonds. Fade the tread into the smooth rim.
    grooves = np.minimum(np.abs(np.sin(68.0 * (x + y))), np.abs(np.sin(68.0 * (x - y))))
    tread = np.clip((grooves - 0.04) / 0.34, 0.0, 1.0) * np.clip((0.91 - radius) / 0.04, 0.0, 1.0)
    color = np.array([24.0, 27.0, 30.0]) + tread[..., None] * 10.0
    for center, width, tint in (
        (0.36, 0.009, (20.0, 24.0, 28.0)),
        (0.89, 0.006, (-7.0, -7.0, -7.0)),
        (0.94, 0.010, (24.0, 21.0, 16.0)),
        (0.967, 0.005, (10.0, 9.0, 8.0)),
    ):
        band = np.clip((width - np.abs(radius - center)) / 0.005, 0.0, 1.0)
        color += band[..., None] * np.asarray(tint)
    return np.rint(color).astype(np.uint8)


def _add_g1(builder, asset):
    builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(limit_ke=1.0e3, limit_kd=10.0, friction=1.0e-5)
    builder.default_shape_cfg.ke = 1.0e3
    builder.default_shape_cfg.kd = 200.0
    builder.default_shape_cfg.kf = 1.0e3
    builder.default_shape_cfg.mu = 0.75
    builder.add_usd(
        str(asset / "usd_structured" / "g1_29dof_with_hand_rev_1_0.usda"),
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.2)),
        collapse_fixed_joints=True,
        enable_self_collisions=False,
        hide_collision_shapes=True,
        skip_mesh_approximation=True,
        ignore_paths=[".*/Physics/.*_joint$"],
    )
    builder.approximate_meshes("bounding_box")

    # The four 5 mm spheres on each foot can slip between cloth particles.
    # Span the sole with a particle-only collider without changing its inertia.
    sole = builder.default_shape_cfg.copy()
    sole.is_visible = False
    sole.has_shape_collision = False
    sole.density = 0.0
    feet = [i for i, name in enumerate(builder.body_label) if name.endswith("ankle_roll_link")]
    for foot in feet:
        builder.add_shape_box(
            foot,
            xform=wp.transform(wp.vec3(0.035, 0.0, -0.010), wp.quat_identity()),
            hx=0.105,
            hy=0.052,
            hz=0.025,
            cfg=sole,
        )

    home = {
        "hip_pitch": -0.25,
        "knee": 0.5,
        "ankle_pitch": -0.25,
        "shoulder_roll": 0.38,
        "elbow": 0.26,
        "shoulder_pitch": 0.12,
    }
    gains = {
        "hip_pitch": 550.0,
        "hip_roll": 550.0,
        "hip_yaw": 550.0,
        "knee": 650.0,
        "ankle_pitch": 450.0,
        "ankle_roll": 450.0,
    }
    indices = {}
    for i, label in enumerate(builder.joint_label):
        if builder.joint_type[i] != newton.JointType.REVOLUTE:
            continue
        name = label.rsplit("/", 1)[-1].removesuffix("_joint")
        key = name.removeprefix("left_").removeprefix("right_")
        dof = builder.joint_qd_start[i]
        coord = builder.joint_q_start[i]
        indices[name] = coord
        builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
        builder.joint_target_ke[dof] = gains.get(key, 500.0 if key.startswith("waist") else 120.0)
        builder.joint_target_kd[dof] = 14.0 if key in gains else 6.0
        builder.joint_armature[dof] = 0.04 if key in gains else 0.01
        sign = -1.0 if name == "right_shoulder_roll" else 1.0
        builder.joint_q[coord] = builder.joint_target_q[coord] = sign * home.get(key, 0.0)

    joints = [*gains, "shoulder_pitch"]
    actuators = np.array([[indices[f"{side}_{name}"] for name in joints] for side in ("left", "right")])
    return feet, actuators


@wp.func
def _feedback(weights: wp.array[float], i: int, features: wp.vec4):
    gains = wp.vec4(weights[i], weights[i + 1], weights[i + 2], weights[i + 3])
    return wp.dot(gains, features)


@wp.kernel
def _jump(
    joint_q: wp.array2d[float],
    joint_qd: wp.array2d[float],
    body_qd: wp.array2d[wp.spatial_vector],
    mass_fraction: wp.array[float],
    origin_x: float,
    joints: wp.array2d[int],
    home: wp.array2d[float],
    w: wp.array[float],
    period: int,
    frame: wp.array[int],
    target: wp.array2d[float],
):
    world = wp.tid()
    q = joint_q[world]
    qd = joint_qd[world]

    # Resolve the pelvis's displacement, velocity and tilt in its heading frame.
    orientation = wp.quat(q[3], q[4], q[5], q[6])
    front = wp.quat_rotate(orientation, wp.vec3(1.0, 0.0, 0.0))
    up = wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0))
    forward = wp.vec2(front[0], front[1])
    right = wp.vec2(front[1], -front[0])
    position = wp.vec2(q[0] - origin_x, q[1])
    velocity = wp.vec2(qd[0], qd[1])
    lean = wp.vec2(up[0], up[1])
    rates = wp.vec2(qd[4], -qd[3])
    pitch = wp.vec4(wp.dot(forward, lean), wp.dot(forward, rates), wp.dot(forward, position), wp.dot(forward, velocity))
    roll = wp.vec4(wp.dot(right, lean), wp.dot(right, rates), wp.dot(right, position), wp.dot(right, velocity))
    yaw = front[1]
    v = wp.vec2(0.0)
    for i in range(mass_fraction.shape[0]):
        v += mass_fraction[i] * wp.vec2(body_qd[world, i][0], body_qd[world, i][1])
    vx = wp.dot(forward, v)
    vy = -wp.dot(right, v)

    # A periodic knee drive and its second harmonic set the jump cadence.
    phase = 2.0 * wp.pi * float(frame[world] % period) / float(period) + w[2]
    sn = wp.sin(phase)
    cs = wp.cos(phase)
    bend = w[0] + w[1] * sn + w[3] * 2.0 * cs * sn + w[4] * (cs * cs - sn * sn) + w[5] * qd[2]
    knee = wp.clamp(bend, -0.42, 0.80)
    hip = wp.clamp(w[6] + w[7] * sn + w[8] * cs + _feedback(w, 16, pitch) + w[37] * vx, -0.27, 0.27)
    toe = wp.clamp(w[9] + w[10] * sn + w[11] * cs + _feedback(w, 12, pitch) + w[36] * vx, -0.35, 0.35)
    hip_roll = wp.clamp(_feedback(w, 24, roll) + w[39] * vy, -0.10, 0.10)
    ankle_roll = wp.clamp(_feedback(w, 20, roll) + w[38] * vy + w[45] * yaw - hip_roll, -0.18, 0.18)
    diff = wp.clamp(_feedback(w, 28, roll) + w[40] * vy, -0.12, 0.12)
    heading = w[32] * yaw + w[33] * qd[5] + w[41] * roll[0] + w[42] * vy + w[43] * roll[1] + w[44] * cs * yaw
    scissor = wp.clamp(w[46] * yaw + w[47] * qd[5], -0.04, 0.04)
    arms = w[34] * sn + w[35] * cs

    # Share knee flexion between hip and ankle to keep the sole level.
    for leg in range(2):
        side = 1.0 - 2.0 * float(leg)
        flexion = knee + side * diff
        offset = hip + side * scissor
        delta = wp.spatial_vector(
            -0.5 * flexion + offset,
            hip_roll,
            wp.clamp(heading, -0.2, 0.2),
            flexion,
            -0.5 * flexion - offset + toe,
            ankle_roll,
        )
        for j in range(6):
            index = joints[leg, j]
            target[world, index] = home[world, index] + delta[j]
        shoulder = joints[leg, 6]
        target[world, shoulder] = home[world, shoulder] + arms
    frame[world] = (frame[world] + 1) % period


@wp.kernel
def _offset_mat_vertices(
    positions: wp.array[wp.vec3],
    worlds: wp.array[int],
    offsets: wp.array[wp.vec3],
    vertices: wp.array[wp.vec3],
):
    i = wp.tid()
    vertices[i] = positions[i] + offsets[worlds[i]]


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.frame = 0
        self.world_count = args.world_count

        if self.world_count < 1:
            raise ValueError("World count must be positive.")
        if not np.isfinite(args.mat_stiffness) or args.mat_stiffness <= 0.0:
            raise ValueError("Mat stretch stiffness must be positive and finite.")
        if not np.isfinite(args.mat_friction) or args.mat_friction < 0.0:
            raise ValueError("Mat friction must be nonnegative and finite.")
        asset = newton.utils.download_asset("unitree_g1")
        self.period = _DEFAULT_PERIOD

        scene = newton.ModelBuilder()
        SolverStyle3D.register_custom_attributes(scene)
        feet, joints = _add_g1(scene, asset)
        self.rim = _add_trampoline(scene, args.mat_stiffness)
        self.feet = np.arange(self.world_count)[:, None] * scene.body_count + feet
        builder = newton.ModelBuilder()
        builder.add_ground_plane(cfg=scene.default_shape_cfg)
        builder.replicate(scene, copy_count=self.world_count)
        self.model = model = builder.finalize()
        model.soft_contact_ke = 60000.0
        model.soft_contact_kd = 20.0
        model.soft_contact_kf = 450.0
        model.soft_contact_mu = args.mat_friction

        self.state_0 = model.state()
        self.state_1 = model.state()
        self.control = model.control()
        self.control.joint_target_q = wp.clone(model.joint_target_q)

        # All copies start in the same local pose, so the first G1 gives the offset for every world.
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        poses = self.state_0.body_q[: scene.body_count].list()
        heels = [wp.transform_point(poses[i], _HEEL) for i in feet]
        soles = [wp.transform_point(poses[i], _SOLE_CENTER) for i in feet]
        q = model.joint_q.numpy().copy().reshape(self.world_count, -1)
        q[:, :2] -= np.mean(soles, axis=0)[:2]
        q[:, 2] += 0.55 - min(heel[2] for heel in heels)
        self.origin_x = float(q[0, 0])
        model.joint_q.assign(q.ravel())
        wp.copy(self.state_0.joint_q, model.joint_q)
        wp.copy(self.state_0.joint_qd, model.joint_qd)
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        initial_poses = self.state_0.body_q.list()
        self.initial_heel_z = self._foot_points(initial_poses, _HEEL)[:, :, 2]
        self.initial_sole_center = self._foot_points(initial_poses, _SOLE_CENTER).mean(axis=1)
        self.joints = wp.array(joints, dtype=wp.int32, device=model.device)
        self.weights = wp.array(_DEFAULT_WEIGHTS, dtype=wp.float32, device=model.device)
        self.phase = wp.zeros(self.world_count, dtype=wp.int32, device=model.device)
        mass = model.body_mass[: scene.body_count].numpy()
        self.mass_fraction = wp.array(mass / mass.sum(), dtype=wp.float32, device=model.device)

        # RUN_TO_RUN sorts rigid contacts. Foot-mat contacts use the unsorted soft-contact path.
        self.pipeline = newton.CollisionPipeline(
            model,
            soft_contact_gap=0.035,
            soft_contact_max=192 * self.world_count,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
        self.contacts = self.pipeline.contacts()
        self.solver = SolverStyle3D(
            model,
            dynamics=SolverStyle3D.Dynamics.ALL,
            config=SolverStyle3D.Config(
                augmented_lagrangian_rho_scale=1e3,
                linear_iterations=20,
                iterations=10,
            ),
        )
        # The tensioned single layer needs only particle-body contacts.
        self.solver.collision.stiff_vf = 0.0
        self.solver.collision.stiff_ee = 0.0
        self.solver.collision.stiff_ef = 0.0
        self.observables = self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.viewer.set_model(model)
        self.viewer.set_world_offsets((2.5, 2.5, 0.0))
        # Draw the mat with an explicit material instead of the simulation triangle overlay.
        self.viewer.show_triangles = False
        self.mat_vertices = wp.empty_like(model.particle_q) if self.world_count > 1 else None
        self.mat_indices = model.tri_indices.flatten()
        # Bind UVs to the undeformed particles so the pattern moves with the mat.
        self.mat_uvs = wp.array(0.5 * (model.particle_q.numpy()[:, :2] + 1.0), dtype=wp.vec2, device=model.device)
        self.mat_texture = _make_mat_texture()
        self.mat_uses_instance = isinstance(viewer, newton.viewer.ViewerGL)
        if self.mat_uses_instance:
            self.mat_xform = wp.array([wp.transform_identity()], dtype=wp.transform, device=model.device)
            self.mat_color = wp.array([(1.0, 1.0, 1.0)], dtype=wp.vec3, device=model.device)
            # Roughness, metallic, checker, texture enable.
            self.mat_material = wp.array([(0.92, 0.0, 0.0, 1.0)], dtype=wp.vec4, device=model.device)
        if self.world_count == 1:
            self.viewer.set_camera(wp.vec3(2.8, -2.15, 1.8), -15.0, 142.5)
        else:
            side = float(np.ceil(np.sqrt(self.world_count)))
            self.viewer.set_camera(wp.vec3(2.4 * side, -2.4 * side, 0.8 + 2.4 * side), -35.0, 135.0)
        self._make_frame()
        self.rest_rim = model.particle_q.numpy().reshape(self.world_count, -1, 3)[:, self.rim :].copy()
        self.shape_body = model.shape_body.numpy()
        self.jumps = np.zeros(self.world_count, dtype=int)
        self.in_flight = np.zeros(self.world_count, dtype=bool)
        self.landed = np.zeros(self.world_count, dtype=bool)
        self.last_jump = np.zeros(self.world_count, dtype=int)
        self.graph = None
        if model.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def _foot_points(self, poses, point):
        return np.asarray([[wp.transform_point(poses[i], point) for i in feet] for feet in self.feet])

    def _make_frame(self):
        # Render-only rails and legs leave the cloth as the only support.
        rails = []
        legs = []
        count = self.model.particle_count // self.world_count - self.rim
        self.rail_half_length = np.pi / count
        offsets = self.viewer.world_offsets.list()
        for i in range(count):
            angle = 2.0 * np.pi * (i + 0.5) / count
            x, y = float(np.cos(angle)), float(np.sin(angle))
            rotation = wp.quat_from_axis_angle(wp.vec3(-x, -y, 0.0), 0.5 * wp.pi)
            for offset in offsets:
                rails.append(wp.transform(offset + wp.vec3(x, y, _MAT_HEIGHT), rotation))
                if i % (count // 6) == 0:
                    legs.append(wp.transform(offset + wp.vec3(x, y, _MAT_HEIGHT / 2), wp.quat_identity()))
        self.rails = wp.array(rails, dtype=wp.transform, device=self.model.device)
        self.legs = wp.array(legs, dtype=wp.transform, device=self.model.device)
        self.frame_color = wp.array([(0.68, 0.73, 0.79)], dtype=wp.vec3, device=self.model.device)
        # Material channels are roughness, metallic, checker, and texture enable.
        self.frame_material = wp.array([(0.31, 1.0, 0.0, 0.0)], dtype=wp.vec4, device=self.model.device)

    def simulate(self):
        wp.launch(
            _jump,
            dim=self.world_count,
            inputs=[
                self.state_0.joint_q.reshape((self.world_count, -1)),
                self.state_0.joint_qd.reshape((self.world_count, -1)),
                self.state_0.body_qd.reshape((self.world_count, -1)),
                self.mass_fraction,
                self.origin_x,
                self.joints,
                self.model.joint_target_q.reshape((self.world_count, -1)),
                self.weights,
                self.period,
            ],
            outputs=[self.phase, self.control.joint_target_q.reshape((self.world_count, -1))],
            device=self.model.device,
        )
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
                observables=self.observables if substep == self.sim_substeps - 1 else None,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
        # The jump controller reads joint positions and velocities once per frame.
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)

    def step(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.frame += 1
        self.sim_time = self.frame * self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        mat_path = "/trampoline/mat"
        vertices = self.state_0.particle_q
        if self.mat_vertices is not None:
            wp.launch(
                _offset_mat_vertices,
                dim=self.model.particle_count,
                inputs=[vertices, self.model.particle_world, self.viewer.world_offsets],
                outputs=[self.mat_vertices],
                device=self.model.device,
            )
            vertices = self.mat_vertices
        self.viewer.log_mesh(
            f"{mat_path}_mesh" if self.mat_uses_instance else mat_path,
            vertices,
            self.mat_indices,
            uvs=self.mat_uvs,
            texture=self.mat_texture,
            hidden=self.mat_uses_instance,
            backface_culling=False,
            color=(0.075, 0.078, 0.082),
            roughness=0.92,
            metallic=0.0,
            dynamic=True,
        )
        if self.mat_uses_instance:
            # ViewerGL's instance material explicitly enables the texture sampler.
            self.viewer.log_instances(
                mat_path, f"{mat_path}_mesh", self.mat_xform, None, self.mat_color, self.mat_material
            )
        self.viewer.log_shapes(
            "/frame/rail",
            newton.GeoType.CAPSULE,
            (0.027, self.rail_half_length),
            self.rails,
            colors=self.frame_color,
            materials=self.frame_material,
        )
        self.viewer.log_shapes(
            "/frame/legs",
            newton.GeoType.CYLINDER,
            (0.023, _MAT_HEIGHT / 2, 0.0),
            self.legs,
            colors=self.frame_color,
            materials=self.frame_material,
        )
        self.viewer.log_contacts(self.contacts, self.state_0, observables=self.observables)
        self.viewer.end_frame()

    def test_post_step(self):
        """Count complete flights and fail on a fall, a moving rim, or missed landings."""
        particles = self.state_0.particle_q.numpy().reshape(self.world_count, -1, 3)
        poses = self.state_0.body_q.list()
        q = self.state_0.joint_q.numpy().reshape(self.world_count, -1)
        assert np.isfinite(q).all() and np.isfinite(particles).all()
        assert np.array_equal(particles[:, self.rim :], self.rest_rim), "Rim moved"
        center = self._foot_points(poses, _SOLE_CENTER).mean(axis=1)
        assert np.all(np.linalg.norm(center[:, :2], axis=1) < 0.2), "G1 drifted away from the center"
        upright = 1.0 - 2.0 * (q[:, 3] ** 2 + q[:, 4] ** 2)
        assert np.all((np.linalg.norm(q[:, :2], axis=1) < 0.3) & (q[:, 2] > 0.9) & (upright > 0.94)), "G1 fell"

        count = int(self.contacts.soft_contact_count.numpy()[0])
        assert count <= self.contacts.soft_contact_max, "Cloth contact capacity exceeded"
        start = self.contacts.rigid_contact_max
        forces = self.observables.contact_f.numpy()[start : start + count, :3]
        bodies = self.shape_body[self.contacts.soft_contact_shape.numpy()[:count]]
        # Reserve bin zero for static shapes (body -1).
        loads = np.bincount(bodies + 1, weights=np.linalg.norm(forces, axis=1), minlength=self.model.body_count + 1)
        foot_loads = loads[self.feet + 1]
        height = particles[:, :, 2]
        landing = (foot_loads.min(axis=1) > 20.0) & (height.min(axis=1) < _MAT_HEIGHT - 0.03)
        completed = landing & self.in_flight
        self.jumps[completed] += 1
        self.last_jump[completed] = self.frame
        self.landed[landing] = True
        self.in_flight[landing] = False
        for world in np.flatnonzero(self.landed & ~self.in_flight & (foot_loads.sum(axis=1) < 1.0)):
            lowest = min(
                wp.transform_point(poses[i], wp.vec3(x, y, -0.035))[2]
                for i in self.feet[world]
                for x in (-0.07, 0.14)
                for y in (-0.052, 0.052)
            )
            if lowest > height[world].max() + 0.025:
                self.in_flight[world] = True
        assert np.all(self.frame - self.last_jump < 2 * self.period), "G1 stopped jumping"

    def test_final(self):
        """Require repeated landings at the learned cadence."""
        assert np.allclose(self.initial_heel_z, 0.55, atol=1.0e-6), "Heels did not start at 0.55 m"
        assert np.all(np.linalg.norm(self.initial_sole_center[:, :2], axis=1) < 1.0e-6), (
            "G1 did not start over the mat center"
        )
        assert np.all(self.jumps >= self.frame // self.period - 1), f"Only {self.jumps} jumps in {self.frame} frames"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--mat-stiffness", type=float, default=18000.0, help="Stretch stiffness along both cloth axes."
        )
        parser.add_argument("--mat-friction", type=float, default=0.9, help="Cloth friction coefficient.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
