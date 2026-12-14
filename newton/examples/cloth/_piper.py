# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bimanual workspace control for two AgileX PiPER arms with their stock grippers."""

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull

import newton
import newton.examples
import newton.ik as ik


def ramp(time, start, end):
    """Interpolate a waypoint with zero velocity at both ends."""
    u = np.clip((time - start) / (end - start), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def tool_rotation(forward, closing):
    """Orient link6 with local +Z pointing toward the tip and local Y across the jaws."""
    z = wp.normalize(wp.vec3(*forward))
    x = wp.normalize(wp.cross(wp.vec3(*closing), z))
    return wp.quat_from_matrix(wp.matrix_from_cols(x, wp.cross(z, x), z))


def upright_grasp_rotation(previous):
    """Choose the nearest vertical wrist pose with the stock jaws closing along X."""
    # Swapping the two fingers preserves the pinch axis. Asking a wrist for
    # a needless half-turn can drive joint 6 into its stop before contact.
    poses = (tool_rotation((0, 0, -1), (1, 0, 0)), tool_rotation((0, 0, -1), (-1, 0, 0)))
    return max(poses, key=lambda q: abs(wp.dot(q, previous)))


@wp.kernel
def _rack_force(
    fingers: wp.array2d[int],
    goals: wp.array[float],
    positions: wp.array[float],
    velocities: wp.array[float],
    forces: wp.array[float],
):
    arm = wp.tid()
    first = fingers[arm, 0]
    second = fingers[arm, 1]
    travel = 0.5 * (positions[first] - positions[second])
    speed = 0.5 * (velocities[first] - velocities[second])
    error = 0.5 * wp.clamp(goals[arm], 0.0, 0.070) - travel
    # The final 4 mm of the close command progressively engage the asset
    # actuator force limit against material that holds the racks apart.
    squeeze = 10.0 * wp.clamp(1.0 - goals[arm] / 0.004, 0.0, 1.0)
    damping = 12.0
    if squeeze > 0.0:
        # When material slips out, the unloaded racks can reach their goal
        # in a few milliseconds. Brake the approaching fingers and unload
        # the grip motor as the measured aperture reaches the command.
        remaining = -error + 0.004 * wp.min(speed, 0.0)
        preload = wp.clamp(remaining / 0.0008, 0.0, 1.0)
        squeeze *= preload
        damping += 10.0 * (1.0 - preload)
    effort = wp.clamp(2500.0 * error - damping * speed - squeeze, -10.0, 10.0)
    # One motor drives both racks. Distribute its force through the gradient
    # of the travel coordinate to preserve its work and balance the housing load.
    forces[first] = 0.5 * effort
    forces[second] = -0.5 * effort


@wp.kernel
def _track_tip(
    index: int,
    wrist: int,
    poses: wp.array[wp.transform],
    offset: wp.vec3,
    goals: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    trim: wp.array[wp.vec3],
    solver_target: wp.array[wp.vec3],
    gain: float,
):
    # Account for the compliance between driven joint coordinates and the
    # physical TCP. Bound the trim while a fingertip presses against the table.
    error = previous[index] - wp.transform_point(poses[wrist], offset)
    adjust = trim[index] + gain * error
    adjust = adjust * wp.min(1.0, 0.004 / wp.max(wp.length(adjust), 1.0e-8))
    trim[index] = adjust
    previous[index] = goals[index]
    solver_target[0] = goals[index] + adjust


@wp.kernel
def _drive_reference(
    targets: wp.array[float],
    previous: wp.array[float],
    velocity: wp.array[float],
    gravity: wp.array[float],
    stiffness: wp.array[float],
    inv_dt: float,
):
    i = wp.tid()
    velocity[i] = (targets[i] - previous[i]) * inv_dt
    previous[i] = targets[i]
    if stiffness[i] > 0.0:
        targets[i] += gravity[i] / stiffness[i]


class PiperArms:
    # The jaw CAD nose is at 140 mm. This control point is 10 mm back,
    # on the flat opposing surfaces that pinch the fabric.
    tip_offset = wp.vec3(0, 0, 0.13003)

    def __init__(self, builder, bases=None):
        if bases is None:
            # The hands start over opposite sleeves. Offset both mounts
            # toward the hem to leave room to roll the wrists over the cuffs.
            angle = float(np.arctan2(0.060, 0.240))
            bases = (
                wp.transform((-0.240, -0.060, 0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), angle)),
                wp.transform((0.240, -0.060, 0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), wp.pi - angle)),
            )
        self.base_xy = np.array([np.asarray(base.p)[:2] for base in bases])
        source = newton.examples.download_external_git_folder(
            "https://github.com/google-deepmind/mujoco_menagerie",
            "agilex_piper",
            ref="fb36886b3023db08c198264e1e9956ab202c3e3b",
        )
        arm = newton.ModelBuilder()
        arm.add_mjcf(str(source / "piper.xml"), floating=False)
        bodies = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(arm.body_label)}
        joints = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(arm.joint_label)}
        fingers = [bodies["link7"], bodies["link8"]]
        racks = [joints["joint7"], joints["joint8"]]
        # The MJCF defines the coupling as a MuJoCo equality. VBD reads
        # joint-owned mimic rows, using the same opposed travel and ratio.
        arm.set_joint_mimic(racks[1], racks[0], coeffs=(0.0, -1.0))
        # The stock fingertip boxes stop short of the noses, and the fitted
        # wrist capsule leaves the edges of the visible housing exposed.
        contact_flags = int(newton.ShapeFlags.COLLIDE_PARTICLES | newton.ShapeFlags.COLLIDE_SHAPES)
        for shape, body in enumerate(arm.shape_body):
            if body not in (bodies["link6"], *fingers):
                continue
            if arm.shape_type[shape] == newton.GeoType.MESH:
                if body == bodies["link6"]:
                    arm.shape_flags[shape] |= int(newton.ShapeFlags.COLLIDE_PARTICLES)
                    arm.shape_flags[shape] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
                else:
                    arm.shape_flags[shape] |= contact_flags
                    # Damping in N s/m per contact. A rigid-body default on
                    # every triangle resists even slow closure of the racks.
                    arm.shape_material_kd[shape] = 0.12
                    # High-friction pad against knit fabric, as in cloth_franka.
                    arm.shape_material_mu[shape] = 1.5
            else:
                arm.shape_flags[shape] &= ~contact_flags
        # Keep the stock mesh support points in the TCP frame. The two racks
        # translate their respective parts along local -Y and +Y.
        self.pad_hulls = []
        self.finger_surfaces = []
        self.body_hulls = []
        for body, rack in zip([bodies["link6"], *fingers], [None, *racks], strict=True):
            shape = next(
                i for i, b in enumerate(arm.shape_body) if b == body and arm.shape_type[i] == newton.GeoType.MESH
            )
            mount = wp.transform_identity()
            if rack is not None:
                mount = wp.transform_multiply(arm.joint_X_p[rack], wp.transform_inverse(arm.joint_X_c[rack]))
            pose = wp.transform_multiply(mount, arm.shape_transform[shape])
            vertices = np.asarray(arm.shape_source[shape].vertices) * np.asarray(arm.shape_scale[shape])
            mesh_pose = arm.shape_transform[shape]
            basis = np.asarray(wp.quat_to_matrix(mesh_pose.q)).reshape(3, 3)
            body_vertices = vertices @ basis.T + np.asarray(mesh_pose.p)
            if rack is not None:
                faces = body_vertices[np.asarray(arm.shape_source[shape].indices).reshape(-1, 3)]
                origin = faces[:, 0]
                side1, side2 = faces[:, 1] - origin, faces[:, 2] - origin
                normal = np.cross(side1, side2)
                self.finger_surfaces.append((origin, side1, side2, normal, np.linalg.norm(normal, axis=1)))
            hull = ConvexHull(vertices)
            self.body_hulls.append(body_vertices[hull.vertices])
            indices = np.empty(len(vertices), dtype=int)
            indices[hull.vertices] = np.arange(len(hull.vertices))
            triangles = indices[hull.simplices]
            vertices = vertices[hull.vertices]
            if rack is None:
                # The solid exterior of the stock housing extends beyond its
                # MJCF capsule. Use its convex hull for rigid contacts and
                # keep the detailed surface for fabric contacts.
                tri = vertices[triangles]
                normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                reverse = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
                triangles[reverse] = triangles[reverse, ::-1]
                housing = newton.Mesh(vertices, triangles.flatten(), compute_inertia=False)
                proxy = next(
                    i
                    for i, owner in enumerate(arm.shape_body)
                    if owner == body and arm.shape_type[i] != newton.GeoType.MESH
                )
                cfg = newton.ModelBuilder.ShapeConfig(
                    density=0.0,
                    ke=arm.shape_material_ke[proxy],
                    kd=arm.shape_material_kd[proxy],
                    mu=arm.shape_material_mu[proxy],
                    collision_group=arm.shape_collision_group[proxy],
                    has_particle_collision=False,
                    is_visible=False,
                )
                collider = arm.add_shape_convex_hull(body, xform=pose, mesh=housing, cfg=cfg, label="link6_housing")
                for a, b in list(arm.shape_collision_filter_pairs):
                    if proxy in (a, b):
                        arm.add_shape_collision_filter_pair(collider, b if proxy == a else a)
            basis = np.asarray(wp.quat_to_matrix(pose.q)).reshape(3, 3)
            self.pad_hulls.append(vertices @ basis.T + np.asarray(pose.p) - np.asarray(self.tip_offset))
        arm.joint_target_ke[:] = [900.0] * 3 + [150.0] * 3 + [0.0, 0.0]
        arm.joint_target_kd[:] = [60.0] * 3 + [12.0] * 3 + [0.0, 0.0]
        # Start with the tool center points vertical and 65 mm above the table.
        self.tip_bodies = []
        self.finger_bodies = []
        self.finger_dofs = []
        for arm_id, base in enumerate(bases):
            sign = 1 - 2 * arm_id
            arm.joint_q[:] = [sign * 0.88, 1.401655, -0.723943, 0, 0.980331, -sign * 0.4458, 0.019, -0.019]
            arm.joint_target_q[:] = arm.joint_q
            self.tip_bodies.append(builder.body_count + bodies["link6"])
            self.finger_bodies.append([builder.body_count + finger for finger in fingers])
            self.finger_dofs.append([builder.joint_dof_count + arm.joint_qd_start[joint] for joint in racks])
            builder.add_builder(arm, xform=base, label_prefix=f"piper_{arm_id}")

    def lowest_point(self, hand, poses):
        """Check the actual housing and both sliding fingers against the level tabletop."""
        bodies = (self.tip_bodies[hand], *self.finger_bodies[hand])
        lowest = np.inf
        for body, points in zip(bodies, self.body_hulls, strict=True):
            pose = poses[body]
            up = wp.quat_rotate_inv(wp.quat(*pose[3:]), wp.vec3(0, 0, 1))
            lowest = min(lowest, pose[2] + np.min(points @ np.asarray(up)))
        return lowest

    def _oriented_pads(self, rotation, opening):
        basis = np.asarray(wp.quat_to_matrix(rotation)).reshape(3, 3)
        return [
            points @ basis.T + shift * opening * basis[:, 1]
            for points, shift in zip(self.pad_hulls, (0.0, -0.5, 0.5), strict=True)
        ]

    def pad_support(self, rotation, opening):
        """Return the lower stock fingertip's XY offset and the TCP height at table contact."""
        hulls = self._oriented_pads(rotation, opening)
        finger = min(hulls[1:], key=lambda points: points[:, 2].min())
        nose = finger[finger[:, 2] <= finger[:, 2].min() + 0.001]
        return nose[:, :2].mean(axis=0), -min(points[:, 2].min() for points in hulls)

    def between_finger_surfaces(self, hand, points, poses):
        """Test each world point against the opposing stock finger meshes along the closing axis."""
        wrist = wp.quat(*poses[self.tip_bodies[hand], 3:])
        across = np.asarray(wp.quat_rotate(wrist, wp.vec3(0, 1, 0)))
        enclosed = np.ones(len(points), dtype=bool)
        for sign, body, surface in zip((-1.0, 1.0), self.finger_bodies[hand], self.finger_surfaces, strict=True):
            pose = poses[body]
            basis = np.asarray(wp.quat_to_matrix(wp.quat(*pose[3:]))).reshape(3, 3)
            ray = (sign * across) @ basis
            local = (points - pose[:3]) @ basis
            origin, edge1, edge2, normals, areas = surface
            determinant = -(normals @ ray)
            # A ray cast outward from the stitch must meet an inward-facing
            # pad triangle on each jaw. Side walls and back faces do not pinch.
            front = determinant > 0.55 * areas
            a = origin[front]
            delta = local[:, None, :] - a
            u = np.einsum("pfi,fi->pf", delta, np.cross(ray, edge2[front]))
            v = np.einsum("pfi,fi->pf", delta, np.cross(edge1[front], ray))
            distance = np.einsum("pfi,fi->pf", delta, normals[front])
            det = determinant[front]
            epsilon = 1.0e-6 * det
            hit = (u >= -epsilon) & (v >= -epsilon) & (u + v <= det + epsilon) & (distance >= -1.0e-6 * det)
            enclosed &= np.any(hit, axis=1)
        return enclosed

    def setup(self, model):
        self.model = model
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)
        wrists = [wp.transform(*row) for row in model.body_q.numpy()[self.tip_bodies]]
        self.initial_positions = np.array([wp.transform_point(wrist, self.tip_offset) for wrist in wrists])
        self.initial_rotations = np.array([wrist.q for wrist in wrists])
        self.initial_openings = np.full(len(wrists), 0.038)
        self.openings = wp.array(self.initial_openings, dtype=float, device=model.device)
        self.goals = wp.array(self.initial_positions, dtype=wp.vec3, device=model.device)
        self.previous_positions = wp.clone(self.goals)
        self.tip_trim = wp.zeros_like(self.goals)
        self.racks = wp.array(self.finger_dofs, dtype=int, device=model.device)
        self.ik_q = wp.clone(model.joint_q).reshape((1, -1))
        self.previous_q = wp.clone(model.joint_q)
        self.gravity = wp.zeros_like(model.joint_qd)
        self.positions = []
        self.rotations = []
        for body, position, rotation in zip(
            self.tip_bodies, self.initial_positions, self.initial_rotations, strict=True
        ):
            self.positions.append(
                ik.IKObjectivePosition(body, self.tip_offset, wp.array([position], dtype=wp.vec3, device=model.device))
            )
            self.rotations.append(
                ik.IKObjectiveRotation(
                    body, wp.quat_identity(), wp.array([rotation], dtype=wp.vec4, device=model.device), weight=0.12
                )
            )
        self.ik = ik.IKSolver(
            model=model,
            n_problems=1,
            objectives=[
                *self.positions,
                *self.rotations,
                ik.IKObjectiveJointLimit(model.joint_limit_lower, model.joint_limit_upper, weight=2.0),
            ],
            lambda_initial=0.01,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

    def set_targets(self, positions, rotations, openings):
        self.goals.assign(np.asarray(positions, dtype=np.float32))
        for goal, rotation in zip(self.rotations, rotations, strict=True):
            goal.set_target_rotation(0, wp.vec4(*rotation))
        self.openings.assign(np.asarray(openings, dtype=np.float32))

    def solve(self, state, control, frame_dt=1.0 / 60):
        for index, wrist in enumerate(self.tip_bodies):
            wp.launch(
                _track_tip,
                1,
                [
                    index,
                    wrist,
                    state.body_q,
                    self.tip_offset,
                    self.goals,
                    self.previous_positions,
                    self.tip_trim,
                    self.positions[index].target_positions,
                    10.0 * frame_dt,
                ],
            )
        self.ik.step(self.ik_q, self.ik_q, iterations=8)
        wp.copy(control.joint_target_q, self.ik_q.flatten())
        newton.eval_ik(self.model, state, state.joint_q, state.joint_qd)
        newton.eval_inverse_dynamics_passive(self.model, state, gravity_force=self.gravity)
        wp.launch(
            _drive_reference,
            self.model.joint_dof_count,
            [
                control.joint_target_q,
                self.previous_q,
                control.joint_target_qd,
                self.gravity,
                self.model.joint_target_ke,
                1.0 / frame_dt,
            ],
        )

    def apply_gripper_control(self, state, control):
        """Apply the force-limited stock gripper actuator before each VBD substep."""
        newton.eval_ik(self.model, state, state.joint_q, state.joint_qd)
        wp.launch(
            _rack_force,
            len(self.tip_bodies),
            [self.racks, self.openings, state.joint_q, state.joint_qd, control.joint_f],
        )
