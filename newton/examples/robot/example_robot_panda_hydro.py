# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Panda Hydro

Shows how to set up a pick-and-place manipulation simulation using a
Franka Panda arm with SDF hydroelastic contacts and inverse kinematics.
Supports different scene configurations: pen or cube.

Success criteria:
- Each world shows a Franka arm, a support box, a cup, and the selected grasp object.
- The arm lifts and transports the object while the cup remains upright.
- The pen stays within 20 degrees of horizontal during the first lift and transport,
  until the grip starts loosening above the cup.

Runs:
- `python -m newton.examples robot_panda_hydro --solver style3d`
  - The arm uses Style3D to pick up the pen and place it in the cup.
- `python -m newton.examples robot_panda_hydro --world-count 2 --scene cube`
  - The arm grasps the cube and releases it on top of the cup.
  - Two worlds appear.
- `python -m newton.examples robot_panda_hydro --world-count 2 --scene pen`
  - The arm grasps the pen, brings it above the cup, loosens its grip to let the pen rotate
    downward, then drops it inside the cup.
  - Two worlds appear.
- `python -m newton.examples robot_panda_hydro --scene pen --world-count 1`
  - One world appears.
  - The arm grasps the pen, brings it above the cup, loosens its grip to let the pen rotate
    downward, then drops it inside the cup.
"""

import argparse
import copy
from dataclasses import replace
from enum import Enum

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.ik as ik
import newton.usd
import newton.utils
from newton.geometry import HydroelasticSDF


class SceneType(Enum):
    PEN = "pen"
    CUBE = "cube"


GRIPPER_PAD_OPACITY = 0.6
CUP_OPACITY = 0.5


def quat_to_vec4(q: wp.quat) -> wp.vec4:
    """Convert a quaternion to a vec4."""
    return wp.vec4(q[0], q[1], q[2], q[3])


@wp.kernel
def broadcast_ik_solution_kernel(
    ik_solution: wp.array2d[wp.float32],
    joint_targets: wp.array2d[wp.float32],
    gripper_value: float,
):
    world_idx = wp.tid()
    for j in range(7):
        joint_targets[world_idx, j] = ik_solution[0, j]
    joint_targets[world_idx, 7] = gripper_value
    joint_targets[world_idx, 8] = gripper_value


class Example:
    def __init__(self, viewer, args):
        self.scene = SceneType(args.scene)
        self.test_mode = args.test
        self.deterministic = args.deterministic
        use_style3d = args.solver == "style3d"
        if use_style3d and args.deterministic_solver:
            raise ValueError("--deterministic-solver requires --solver mujoco")
        self.show_isosurface = False  # Disabled by default for performance
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.collide_substeps = 1 if use_style3d else 2
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.world_count = args.world_count
        self.viewer = viewer
        self.viewer.picking_enabled = True

        sdf_max_resolution = 64
        sdf_narrow_band_range = (-0.01, 0.01)

        shape_cfg = newton.ModelBuilder.ShapeConfig(
            # Style3D applies the hydroelastic patch stiffness directly as a penalty.
            kh=1.0e8 if use_style3d else 1.0e11,
            gap=0.01,
            mu_torsional=0.0,
            mu_rolling=0.0,
        )
        # meshes need explicit call to build_sdf with sdf parameters, while primitive sdf are configured directly via shape config flags
        shape_cfg_meshes = replace(shape_cfg, is_hydroelastic=True)
        shape_cfg_primitives = replace(
            shape_cfg,
            is_hydroelastic=True,
            sdf_max_resolution=sdf_max_resolution,
            sdf_narrow_band_range=sdf_narrow_band_range,
        )

        builder = newton.ModelBuilder()
        # URDF mesh colliders are imported as plain meshes; keep hydroelastic disabled
        # for import-time shapes unless they provide explicit mesh.sdf payloads.
        builder.default_shape_cfg = shape_cfg

        builder.add_urdf(
            newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform((-0.5, -0.5, 0.05), wp.quat_identity()),
            enable_self_collisions=False,
            parse_visuals_as_colliders=True,
            joint_damping_mode="passive",
        )

        def find_body(name):
            return next(i for i, lbl in enumerate(builder.body_label) if lbl.endswith(f"/{name}"))

        # Set SDF collisions on panda hand and fingers for hydroelastic contact
        finger_body_indices = {
            find_body("fr3_leftfinger"),
            find_body("fr3_rightfinger"),
            find_body("fr3_hand"),
        }
        non_finger_shape_indices = []
        for shape_idx, body_idx in enumerate(builder.shape_body):
            if body_idx in finger_body_indices and builder.shape_type[shape_idx] == newton.GeoType.MESH:
                mesh = builder.shape_source[shape_idx]
                if mesh is not None and mesh.sdf is None:
                    shape_scale = np.asarray(builder.shape_scale[shape_idx], dtype=np.float32)
                    if not np.allclose(shape_scale, 1.0):
                        # Hydroelastic mesh SDFs must be scale-baked for non-unit shape scale.
                        mesh = mesh.copy(vertices=mesh.vertices * shape_scale, recompute_inertia=True)
                        builder.shape_source[shape_idx] = mesh
                        builder.shape_scale[shape_idx] = (1.0, 1.0, 1.0)
                    mesh.build_sdf(
                        max_resolution=sdf_max_resolution,
                        narrow_band_range=sdf_narrow_band_range,
                        margin=shape_cfg.gap,
                    )
                builder.shape_flags[shape_idx] |= newton.ShapeFlags.HYDROELASTIC
            elif body_idx not in finger_body_indices:
                non_finger_shape_indices.append(shape_idx)

        # Convert non-finger shapes to convex hulls
        builder.approximate_meshes(
            method="convex_hull", shape_indices=non_finger_shape_indices, keep_visual_shapes=True
        )

        init_q = [
            -3.6802115e-03,
            2.3901723e-02,
            3.6804110e-03,
            -2.3683236e00,
            -1.2918962e-04,
            2.3922248e00,
            7.8549200e-01,
        ]
        builder.joint_q[:9] = [*init_q, 0.04, 0.04]
        builder.joint_target_q[:9] = builder.joint_q[:9]

        # Compliant finger drives avoid releasing stored squeeze energy into lightweight objects.
        builder.joint_target_ke[:7] = [650.0] * 7
        builder.joint_target_ke[7:9] = [400.0] * 2
        builder.joint_target_kd[:7] = [100.0] * 7
        builder.joint_target_kd[7:9] = [20.0] * 2
        builder.joint_effort_limit[:7] = [80.0] * 7
        builder.joint_effort_limit[7:9] = [10.0] * 2
        builder.joint_armature[:7] = [0.1] * 7
        builder.joint_armature[7:9] = [0.5] * 2

        # Add gripper pads
        left_finger_idx = find_body("fr3_leftfinger")
        right_finger_idx = find_body("fr3_rightfinger")

        pad_asset_path = newton.utils.download_asset("manipulation_objects/pad")
        pad_stage = Usd.Stage.Open(str(pad_asset_path / "model.usda"))
        pad_mesh = newton.usd.get_mesh(
            pad_stage.GetPrimAtPath("/root/Model/Model"),
            load_normals=True,
            face_varying_normal_conversion="vertex_splitting",
        )
        pad_scale = np.asarray(newton.usd.get_scale(pad_stage.GetPrimAtPath("/root/Model")), dtype=np.float32)
        if not np.allclose(pad_scale, 1.0):
            # Hydroelastic mesh SDFs must be scale-baked for non-unit shape scale.
            pad_mesh = pad_mesh.copy(vertices=pad_mesh.vertices * pad_scale, recompute_inertia=True)
        pad_mesh.build_sdf(
            max_resolution=sdf_max_resolution,
            narrow_band_range=sdf_narrow_band_range,
            margin=shape_cfg.gap,
        )
        pad_xform = wp.transform(
            wp.vec3(0.0, 0.005, 0.045),
            wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -np.pi),
        )
        builder.add_shape_mesh(
            body=left_finger_idx,
            mesh=pad_mesh,
            xform=pad_xform,
            cfg=shape_cfg_meshes,
            opacity=GRIPPER_PAD_OPACITY,
        )
        builder.add_shape_mesh(
            body=right_finger_idx,
            mesh=pad_mesh,
            xform=pad_xform,
            cfg=shape_cfg_meshes,
            opacity=GRIPPER_PAD_OPACITY,
        )

        # Table
        box_size = 0.05
        table_half_extents = (box_size * 2, box_size * 2, box_size)  # half-extents
        table_mesh = newton.Mesh.create_box(
            table_half_extents[0],
            table_half_extents[1],
            table_half_extents[2],
            duplicate_vertices=True,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=True,
        )
        table_mesh.build_sdf(
            max_resolution=sdf_max_resolution,
            narrow_band_range=sdf_narrow_band_range,
            margin=shape_cfg.gap,
        )
        builder.add_shape_mesh(
            body=-1,
            mesh=table_mesh,
            xform=wp.transform(wp.vec3(0.08, -0.5, box_size), wp.quat_identity()),
            cfg=shape_cfg_meshes,
        )

        # Object to manipulate
        self.put_in_cup = True
        self.cup_body_local = None

        if self.scene == SceneType.PEN:
            radius = 0.005
            length = 0.14
            self.object_pos = [0.0, -0.5, 2 * box_size + radius + 0.001]
            object_xform = wp.transform(
                wp.vec3(self.object_pos),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2),
            )
            self.object_body_local = builder.add_body(xform=object_xform, label="object")
            builder.add_shape_capsule(
                body=self.object_body_local, radius=radius, half_height=length / 2, cfg=shape_cfg_primitives
            )
            self.grasping_offset = [-0.03, 0.0, 0.13]
            self.place_offset = 0.01

        elif self.scene == SceneType.CUBE:
            size = 0.04
            self.object_pos = [0.0, -0.5, 2 * box_size + 0.5 * size]
            object_xform = wp.transform(wp.vec3(self.object_pos), wp.quat_identity())
            self.object_body_local = builder.add_body(xform=object_xform, label="object")
            builder.add_shape_box(
                body=self.object_body_local, hx=size / 2, hy=size / 2, hz=size / 2, cfg=shape_cfg_primitives
            )
            self.grasping_offset = [0.03, 0.0, 0.14]
            self.place_offset = 0.0

        if self.put_in_cup:
            self.cup_pos = [0.13, -0.5, box_size + 0.1]

            cup_asset_path = newton.utils.download_asset("manipulation_objects/cup")
            cup_stage = Usd.Stage.Open(str(cup_asset_path / "model.usda"))
            prim = cup_stage.GetPrimAtPath("/root/Model/Model")
            cup_mesh = newton.usd.get_mesh(prim, load_normals=True, face_varying_normal_conversion="vertex_splitting")
            cup_scale = np.asarray(newton.usd.get_scale(cup_stage.GetPrimAtPath("/root/Model")), dtype=np.float32)
            if not np.allclose(cup_scale, 1.0):
                # Hydroelastic mesh SDFs must be scale-baked for non-unit shape scale.
                cup_mesh = cup_mesh.copy(vertices=cup_mesh.vertices * cup_scale, recompute_inertia=True)
            cup_mesh.build_sdf(
                max_resolution=sdf_max_resolution,
                narrow_band_range=sdf_narrow_band_range,
                margin=shape_cfg.gap,
            )
            cup_xform = wp.transform(
                wp.vec3(self.cup_pos),
                wp.quat_identity(),
            )
            self.cup_body_local = builder.add_body(label="cup", xform=cup_xform)
            builder.add_shape_mesh(body=self.cup_body_local, mesh=cup_mesh, cfg=shape_cfg_meshes, opacity=CUP_OPACITY)

        # build model for IK
        self.model_single = copy.deepcopy(builder).finalize()

        if use_style3d:
            # Merge the massless wrist link for dynamics while keeping the hand frame for IK.
            remap = builder.collapse_fixed_joints()["body_remap"]
            self.object_body_local = remap[self.object_body_local]
            if self.cup_body_local is not None:
                self.cup_body_local = remap[self.cup_body_local]

        # Store bodies per world before replication
        self.bodies_per_world = builder.body_count

        scene = newton.ModelBuilder()
        scene.add_ground_plane(cfg=shape_cfg)
        scene.replicate(builder, self.world_count)

        self.model = scene.finalize()

        # num_hydroelastic = (self.model.shape_flags.numpy() & newton.ShapeFlags.HYDROELASTIC).astype(bool).sum()
        # print(f"Number of hydroelastic shapes: {num_hydroelastic} / {self.model.shape_count}")

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        # Create collision pipeline with SDF hydroelastic config
        # Enable output_contact_surface so the kernel code is compiled (allows runtime toggle)
        sdf_hydroelastic_config = HydroelasticSDF.Config(
            output_contact_surface=hasattr(viewer, "renderer"),  # Compile in if viewer supports it
        )
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            reduce_contacts=True,
            # Style3D iterates over the full contact buffer during each linear solve.
            rigid_contact_max=1024 * self.world_count if use_style3d else None,
            broad_phase="explicit",
            sdf_hydroelastic_config=sdf_hydroelastic_config,
            deterministic=wp.DeterministicMode.RUN_TO_RUN
            if self.deterministic
            else wp.DeterministicMode.NOT_GUARANTEED,
        )
        self.contacts = self.collision_pipeline.contacts()

        if use_style3d:
            self.solver = newton.solvers.SolverStyle3D(
                self.model,
                dynamics=newton.solvers.SolverStyle3D.Dynamics.AFFINE_BODY,
                config=newton.solvers.SolverStyle3D.Config(
                    augmented_lagrangian_rho_scale=1000.0,
                    linear_iterations=20,
                ),
            )
        else:
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                use_mujoco_contacts=False,
                disable_sensors=True,
                solver="newton",
                integrator="implicitfast",
                cone="elliptic",
                njmax=500,
                nconmax=500,
                iterations=15,
                ls_iterations=100,
                impratio=1000.0,
                deterministic=wp.DeterministicMode.RUN_TO_RUN
                if args.deterministic_solver
                else wp.DeterministicMode.NOT_GUARANTEED,
            )

        self.viewer.set_model(self.model)
        if hasattr(self.viewer, "renderer"):
            self.viewer.set_camera(wp.vec3(0.5, 0.0, 0.5), -15, -140)
            self.viewer.set_world_offsets(wp.vec3(1.0, 1.0, 0.0))
            self.viewer.show_hydro_contact_surface = self.show_isosurface
        if hasattr(self.viewer, "register_ui_callback"):
            self.viewer.register_ui_callback(self.render_ui, position="side")

        # Initialize state for IK setup
        self.state = self.model_single.state()
        newton.eval_fk(self.model_single, self.model.joint_q, self.model.joint_qd, self.state)

        self.setup_ik()
        self.control = self.model.control()
        self.joint_target_shape = self.control.joint_target_q.reshape((self.world_count, -1)).shape
        self.joint_targets_2d = wp.zeros(self.joint_target_shape, dtype=wp.float32)

        # Track maximum object height for testing (only in test mode)
        self.object_max_z = [self.object_pos[2]] * self.world_count if self.test_mode else None

        self.capture()
        self.capture_ik()

    def set_joint_targets(self):
        self.time_in_waypoint += self.frame_dt

        # interpolate between waypoints
        t = self.time_in_waypoint / self.waypoints[self.current_waypoint][1]
        next_waypoint = (self.current_waypoint + 1) % len(self.waypoints)
        target_position = self.waypoints[self.current_waypoint][0] * (1 - t) + self.waypoints[next_waypoint][0] * t

        target_angle_z = self.waypoints[self.current_waypoint][-1] * (1 - t) + self.waypoints[next_waypoint][-1] * t
        target_rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi)
        target_rotation = wp.mul(target_rotation, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), target_angle_z))

        self.pos_obj.set_target_positions(wp.array([target_position], dtype=wp.vec3))
        self.rot_obj.set_target_rotations(wp.array([quat_to_vec4(target_rotation)], dtype=wp.vec4))

        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)

        # Broadcast single IK solution to all worlds
        t_gripper = self.waypoints[self.current_waypoint][2] * (1 - t) + self.waypoints[next_waypoint][2] * t
        gripper_value = wp.clamp(0.06 * (1 - t_gripper), 0.0, 0.04)
        wp.launch(
            broadcast_ik_solution_kernel,
            dim=self.world_count,
            inputs=[self.joint_q_ik, self.joint_targets_2d, gripper_value],
        )
        wp.copy(self.control.joint_target_q, self.joint_targets_2d.flatten())

        if self.time_in_waypoint >= self.waypoints[self.current_waypoint][1]:
            self.current_waypoint = (self.current_waypoint + 1) % len(self.waypoints)
            self.time_in_waypoint = 0.0

    def capture_ik(self):
        self.graph_ik = None
        with wp.ScopedCapture() as capture:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)
        self.graph_ik = capture.graph

    def capture(self):
        self.graph = None
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        self.state_0.clear_forces()
        self.state_1.clear_forces()
        self.viewer.apply_forces(self.state_0)

        for i in range(self.sim_substeps):
            if i % self.collide_substeps == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        self.set_joint_targets()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

    def test_post_step(self):
        """Check pen orientation before release and track lift height."""
        # Track maximum object height for testing (only in test mode)
        body_q = self.state_0.body_q.numpy()
        check_pen_grip = (
            self.scene == SceneType.PEN and self.first_lift_start <= self.sim_time < self.first_release_start
        )
        max_axis_z = np.sin(np.deg2rad(20.0))

        for world_idx in range(self.world_count):
            object_body_idx = world_idx * self.bodies_per_world + self.object_body_local
            object_pose = body_q[object_body_idx]
            self.object_max_z[world_idx] = max(self.object_max_z[world_idx], float(object_pose[2]))

            if check_pen_grip:
                qx, qy = object_pose[3:5]
                pen_axis_z = abs(1.0 - 2.0 * (qx**2 + qy**2))
                assert pen_axis_z < max_axis_z, (
                    f"World {world_idx}: Pen rotated before the grip loosened above the cup. "
                    f"Time={self.sim_time:.3f}, vertical axis component={pen_axis_z:.3f} "
                    f"(expected < {max_axis_z:.3f}, within 20 degrees of horizontal)"
                )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        # Always call log_hydro_contact_surface - it handles show_hydro_contact_surface internally
        # and will clear the lines when disabled
        self.viewer.log_hydro_contact_surface(
            (
                self.collision_pipeline.hydroelastic_sdf.get_contact_surface()
                if self.collision_pipeline.hydroelastic_sdf is not None
                else None
            ),
            penetrating_only=True,
        )
        self.viewer.end_frame()

    def render_ui(self, imgui):
        changed, self.show_isosurface = imgui.checkbox("Show Isosurface", self.show_isosurface)
        if changed:
            self.viewer.show_hydro_contact_surface = self.show_isosurface

    def test_final(self):
        """Verify that the object is lifted and placed in the upright cup."""
        # Verify that the object was picked up by checking the maximum height reached
        initial_z = self.object_pos[2]
        min_lift_height = 0.15  # Object should be lifted at least 15cm above initial position

        for world_idx in range(self.world_count):
            max_z = self.object_max_z[world_idx]
            max_lift = max_z - initial_z

            assert max_lift > min_lift_height, (
                f"World {world_idx}: Object was not picked up high enough. "
                f"Initial z={initial_z:.3f}, max z reached={max_z:.3f}, "
                f"max lift={max_lift:.3f} (expected > {min_lift_height})"
            )

        if self.cup_body_local is None:
            return

        body_q = self.state_0.body_q.numpy()
        tolerance_xy = 0.02
        min_cup_up_z = 0.95

        for world_idx in range(self.world_count):
            body_offset = world_idx * self.bodies_per_world
            object_position = body_q[body_offset + self.object_body_local][:3]
            cup_pose = body_q[body_offset + self.cup_body_local]
            cup_position = cup_pose[:3]
            cup_rotation = cup_pose[3:]
            cup_up_z = 1.0 - 2.0 * (cup_rotation[0] ** 2 + cup_rotation[1] ** 2)
            horizontal_offset = float(np.linalg.norm(object_position[:2] - cup_position[:2]))

            assert cup_up_z > min_cup_up_z, (
                f"World {world_idx}: Cup fell over. "
                f"Cup pose={cup_pose.tolist()}, up_z={cup_up_z:.3f} "
                f"(expected > {min_cup_up_z})"
            )
            assert horizontal_offset < tolerance_xy and object_position[2] > cup_position[2] - 0.05, (
                f"World {world_idx}: Object is not in the cup. "
                f"Object pos={object_position.tolist()}, cup pos={cup_position.tolist()}, "
                f"horizontal offset={horizontal_offset:.3f} (expected < {tolerance_xy})"
            )

    def setup_ik(self):
        self.ee_index = 10
        body_q_np = self.state.body_q.numpy()
        self.ee_tf = wp.transform(*body_q_np[self.ee_index])

        # Position objective (single IK problem)
        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.ee_index,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([wp.transform_get_translation(self.ee_tf)], dtype=wp.vec3),
        )

        # Rotation objective (single IK problem)
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.ee_index,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([quat_to_vec4(wp.transform_get_rotation(self.ee_tf))], dtype=wp.vec4),
        )

        # Joint limit objective
        self.obj_joint_limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.model_single.joint_limit_lower,
            joint_limit_upper=self.model_single.joint_limit_upper,
        )

        # Variables the solver will update (single IK problem)
        self.joint_q_ik = wp.array(self.model_single.joint_q, shape=(1, self.model_single.joint_coord_count))

        self.ik_iters = 24
        self.ik_solver = ik.IKSolver(
            model=self.model_single,
            n_problems=1,
            objectives=[self.pos_obj, self.rot_obj, self.obj_joint_limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.time_in_waypoint = 0.0
        self.current_waypoint = 0
        self.z_rest = 0.5
        grasping_pos = wp.vec3(self.object_pos) + wp.vec3(self.grasping_offset)
        resting_pos = wp.vec3([grasping_pos[0], grasping_pos[1], self.z_rest])
        grasp_pos = 1.0
        no_grasp_pos = 0.0
        rot_hand = 0.0
        self.waypoints = [
            [resting_pos, 1.0, no_grasp_pos, rot_hand],
            [grasping_pos, 1.0, no_grasp_pos, rot_hand],
        ]
        self.first_lift_start = sum(waypoint[1] for waypoint in self.waypoints)
        self.waypoints.extend(
            [
                [grasping_pos, 1.0, grasp_pos, rot_hand],
                [resting_pos, 1.0, grasp_pos, rot_hand],
            ]
        )
        self.first_release_start = sum(waypoint[1] for waypoint in self.waypoints)

        if self.put_in_cup:
            loose_pos = 0.69
            wps = []
            cup_pos_higher = wp.vec3([self.cup_pos[0] + self.place_offset, self.cup_pos[1], self.z_rest])
            cup_pos_lower = wp.vec3([self.cup_pos[0] + self.place_offset, self.cup_pos[1], self.z_rest - 0.1])
            wps.extend(
                [
                    [cup_pos_higher, 2.0, grasp_pos, rot_hand],
                    [cup_pos_higher, 0.25, loose_pos, rot_hand],
                    [cup_pos_higher, 1.0, grasp_pos, rot_hand],
                    [cup_pos_lower, 1.0, grasp_pos, rot_hand],
                    [cup_pos_lower, 1.0, no_grasp_pos, rot_hand],
                ]
            )
            self.waypoints.extend(wps)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument("--solver", choices=("mujoco", "style3d"), default="mujoco")
        parser.set_defaults(num_frames=720)
        parser.set_defaults(world_count=1)
        parser.add_argument(
            "--deterministic",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Make contact generation and ordering reproducible across runs on the same GPU. "
                "Enabled by default to keep the pick-and-place sequence stable; costs a few percent of step time."
            ),
        )
        parser.add_argument(
            "--deterministic-solver",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Additionally make the MuJoCo solver bit-exact. Separate from --deterministic because "
                "it instruments every atomic scatter in the solver and costs ~7x step time, "
                "while contact ordering is what varies between runs."
            ),
        )
        parser.add_argument(
            "--scene",
            type=str,
            choices=[scene.value for scene in SceneType],
            default=SceneType.PEN.value,
            help="Scene type to load (pen, cube)",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    newton.examples.run(Example(viewer, args), args)
