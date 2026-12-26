# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Robot Anymal D

Shows how to simulate ANYmal D in multiple worlds using MuJoCo, Kamino, or Style3D.

Success criteria:
- ANYmal D robots appear standing on the ground.
- The user can grasp every robot with a right click and move them around.
- The robots do not interact with each other but collide properly with the ground plane.

Runs:
- `python -m newton.examples robot_anymal_d --world-count 4`
  - 4 ANYmal D robots appear.
- `python -m newton.examples robot_anymal_d --world-count 16`
  - 16 ANYmal D robots appear.
- `python -m newton.examples robot_anymal_d --solver kamino`
- `python -m newton.examples robot_anymal_d --solver style3d`
"""

import warp as wp

import newton
import newton.examples
import newton.utils
from newton import JointTargetMode, JointType
from newton.examples.kamino.utils.ldl import add_ldl_arguments, configure_ldl


class Example:
    def __init__(self, viewer, args):
        """Build the ANYmal D robot simulation with the requested solver options."""
        self.fps = 50
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.world_count = args.world_count
        self.solver_type = args.solver
        use_mujoco_contacts = getattr(args, "use_mujoco_contacts", False)
        if use_mujoco_contacts and self.solver_type != "mujoco":
            raise ValueError("--use-mujoco-contacts requires --solver mujoco")
        if self.solver_type != "kamino":
            configure_ldl(None, args)

        self.viewer = viewer

        self.device = wp.get_device()

        articulation_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        if self.solver_type == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(articulation_builder)
        elif self.solver_type == "mujoco":
            newton.solvers.SolverMuJoCo.register_custom_attributes(articulation_builder)
        articulation_builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
            limit_ke=1.0e3, limit_kd=1.0e1, friction=1e-5
        )
        if self.solver_type == "style3d":
            # Style3D averages the two shapes' gains. A high tangential gain limits creep under load.
            ground_cfg = newton.ModelBuilder.ShapeConfig(ke=2.0e5, kd=1.0e3, kf=1.0e5, mu=1.2)
            articulation_builder.default_shape_cfg = ground_cfg.copy()
        else:
            ground_cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e3, kd=1.0e2)
            articulation_builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
                ke=2.0e3, kd=1.0e2, kf=1.0e3, mu=0.75
            )

        asset_path = newton.utils.download_asset("anybotics_anymal_d")
        asset_file = str(asset_path / "usd" / "anymal_d.usda")
        articulation_builder.add_usd(
            asset_file,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )

        articulation_builder.joint_q[:3] = [0.0, 0.0, 0.68]
        if len(articulation_builder.joint_q) > 6:
            articulation_builder.joint_q[3:7] = [0.0, 0.0, 0.0, 1.0]

        for joint_id, joint_type in enumerate(articulation_builder.joint_type):
            if joint_type != JointType.REVOLUTE:
                continue
            dof_start = articulation_builder.joint_qd_start[joint_id]
            dof_end = (
                articulation_builder.joint_qd_start[joint_id + 1]
                if joint_id + 1 < articulation_builder.joint_count
                else articulation_builder.joint_dof_count
            )
            for dof_id in range(dof_start, dof_end):
                articulation_builder.joint_target_ke[dof_id] = 150
                articulation_builder.joint_target_kd[dof_id] = 5
                articulation_builder.joint_target_mode[dof_id] = int(JointTargetMode.POSITION)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(self.world_count):
            builder.add_world(articulation_builder)

        self.root_dof_indices = []
        for root_joint_id in builder.articulation_start:
            root_dof_start = builder.joint_qd_start[root_joint_id]
            root_dof_end = builder.joint_qd_start[root_joint_id + 1]
            self.root_dof_indices.extend(range(root_dof_start, root_dof_end))

        builder.add_ground_plane(cfg=ground_cfg)

        self.model = builder.finalize()
        if self.solver_type == "kamino":
            solver_config = newton.solvers.SolverKamino.Config.from_model(
                self.model, dynamics_solver="scc", sparse_dynamics=True, sparse_jacobian=True
            )
            # Eliminate bilateral rows once before the projected inequality sweeps.
            solver_config.scc.max_alternating_iterations = 32
            solver_config.scc.use_schur_complement = True
            configure_ldl(solver_config, args)
            self.solver = newton.solvers.SolverKamino(self.model, config=solver_config)
        elif self.solver_type == "style3d":
            self.solver = newton.solvers.SolverStyle3D(
                self.model,
                dynamics=newton.solvers.SolverStyle3D.Dynamics.AFFINE_BODY,
                config=newton.solvers.SolverStyle3D.Config(
                    augmented_lagrangian_rho_scale=1e3,
                    linear_iterations=15,
                ),
            )
        else:
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                cone="elliptic",
                impratio=100,
                iterations=100,
                ls_iterations=50,
                nconmax=45,
                njmax=100,
                use_mujoco_contacts=use_mujoco_contacts,
            )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Evaluate forward kinematics for collision detection
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.use_mujoco_contacts = use_mujoco_contacts
        if use_mujoco_contacts:
            self.collision_pipeline = newton.CollisionPipeline(
                self.model, rigid_contact_max=self.solver.get_max_contact_count(), soft_contact_max=0
            )
            self.contacts = self.collision_pipeline.contacts()
        else:
            self.collision_pipeline = newton.CollisionPipeline(self.model)
            self.contacts = self.collision_pipeline.contacts()
        self.solver_observables = self.solver.observables(
            contacts=self.contacts, kinds={self.solver.ObservableKind.CONTACT_F}
        )

        # ensure this is called at the end of the Example constructor
        self.viewer.set_model(self.model)

        # put graph capture into it's own function
        self.capture()

    def capture(self):
        self.graph = None
        if self.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    # simulate() performs one frame's worth of updates
    def simulate(self):
        if not self.use_mujoco_contacts:
            self.collision_pipeline.collide(self.state_0, self.contacts)
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model for picking, wind, etc
            self.viewer.apply_forces(self.state_0)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
                observables=self.solver_observables if substep == self.sim_substeps - 1 else None,
            )
            # swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0, observables=self.solver_observables)
        self.viewer.end_frame()

    def test_final(self):
        """Verify the robot settles without actuating its floating base."""
        target_mode = self.model.joint_target_mode.numpy()
        target_ke = self.model.joint_target_ke.numpy()
        target_kd = self.model.joint_target_kd.numpy()
        if any(
            target_mode[dof_id] != int(JointTargetMode.NONE) or target_ke[dof_id] != 0.0 or target_kd[dof_id] != 0.0
            for dof_id in self.root_dof_indices
        ):
            raise AssertionError("floating-base DOFs must remain unactuated")

        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "all bodies are above the ground",
            lambda q, qd: q[2] > -0.006,
        )
        # Only check velocities on CUDA where we run 500 frames (enough time to settle)
        # On CPU we only run 10 frames and the robot is still falling (~0.65 m/s)
        if self.device.is_cuda:
            # Relaxed from 0.1 - collision pipeline has residual velocities up to ~0.2
            newton.examples.test_body_state(
                self.model,
                self.state_0,
                "body velocities are small",
                lambda q, qd: max(abs(qd)) < 0.25,
            )

        if self.solver_type in ("kamino", "style3d"):
            body_q = self.state_0.body_q.numpy()
            base_heights = [body_q[i, 2] for i, label in enumerate(self.model.body_label) if label.endswith("/base")]
            foot_heights = [body_q[i, 2] for i, label in enumerate(self.model.body_label) if label.endswith("_FOOT")]
            if not base_heights or min(base_heights) < 0.6:
                raise AssertionError(f"ANYmal D collapsed: base heights {base_heights}")
            if not foot_heights or min(foot_heights) < -0.01:
                raise AssertionError(f"ANYmal D feet sank into the ground: foot heights {foot_heights}")

    @staticmethod
    def create_parser():
        """Create simulation arguments, including optional Kamino LDL backend and ordering selection."""
        parser = newton.examples.create_parser()
        add_ldl_arguments(parser)
        newton.examples.add_world_count_arg(parser)
        newton.examples.add_mujoco_contacts_arg(parser)
        parser.add_argument("--solver", choices=["mujoco", "kamino", "style3d"], default="mujoco")
        parser.set_defaults(world_count=8)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    newton.examples.run(Example(viewer, args), args)
