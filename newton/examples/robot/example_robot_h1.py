# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Robot H1

Shows how to set up a simulation of a H1 articulation
from a USD file using newton.ModelBuilder.add_usd().

Success criteria:
- H1 humanoid robots appear standing on the ground and then collapse on the ground.
- The user can grasp every robot with a right click and move them around.
- The robots do not interact with each other but collide properly with the ground plane.

Runs:
- `python -m newton.examples robot_h1 --world-count 5`
  - 5 H1 humanoid robots appear.
- `python -m newton.examples robot_h1 --world-count 16`
  - 16 H1 humanoid robots appear.
- `python -m newton.examples robot_h1 --solver kamino`
- `python -m newton.examples robot_h1 --solver style3d`
"""

import warp as wp

import newton
import newton.examples
import newton.utils
from newton import JointTargetMode, JointType
from newton.examples.kamino.utils.ldl import add_ldl_arguments, configure_ldl


class Example:
    def __init__(self, viewer, args):
        """Build the H1 robot simulation with the requested solver options."""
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

        h1 = newton.ModelBuilder()
        if self.solver_type == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(h1)
        else:
            newton.solvers.SolverMuJoCo.register_custom_attributes(h1)
        h1.default_joint_cfg = newton.ModelBuilder.JointDofConfig(limit_ke=1.0e3, limit_kd=1.0e1, friction=1e-5)
        h1.default_shape_cfg.ke = 2.0e3
        h1.default_shape_cfg.kd = 1.0e2
        h1.default_shape_cfg.kf = 1.0e3
        h1.default_shape_cfg.mu = 0.75

        asset_path = newton.utils.download_asset("unitree_h1")
        asset_file = str(asset_path / "usd_structured" / "h1.usda")
        h1.add_usd(
            asset_file,
            ignore_paths=["/GroundPlane"],
            enable_self_collisions=False,
        )
        # approximate meshes for faster collision detection
        h1.approximate_meshes("bounding_box")

        for joint_id, joint_type in enumerate(h1.joint_type):
            if joint_type != JointType.REVOLUTE:
                continue
            dof_start = h1.joint_qd_start[joint_id]
            dof_end = h1.joint_qd_start[joint_id + 1] if joint_id + 1 < h1.joint_count else h1.joint_dof_count
            for dof_id in range(dof_start, dof_end):
                h1.joint_target_ke[dof_id] = 500 if self.solver_type == "kamino" else 150
                h1.joint_target_kd[dof_id] = 10 if self.solver_type == "kamino" else 5
                h1.joint_target_mode[dof_id] = int(JointTargetMode.POSITION)

        builder = newton.ModelBuilder()
        if self.solver_type == "style3d":
            builder.default_shape_cfg.ke = 1.0e5
            builder.default_shape_cfg.kd = 1.0e2
        else:
            builder.default_shape_cfg.ke = 1.0e3
            builder.default_shape_cfg.kd = 1.0e2
        builder.add_ground_plane()

        builder.replicate(h1, self.world_count)

        self.root_dof_indices = []
        for root_joint_id in builder.articulation_start:
            root_dof_start = builder.joint_qd_start[root_joint_id]
            root_dof_end = builder.joint_qd_start[root_joint_id + 1]
            self.root_dof_indices.extend(range(root_dof_start, root_dof_end))

        self.model = builder.finalize()
        if self.solver_type == "kamino":
            solver_config = newton.solvers.SolverKamino.Config.from_model(
                self.model, dynamics_solver="scc", sparse_dynamics=True, sparse_jacobian=True
            )
            solver_config.scc.max_alternating_iterations = 8
            solver_config.scc.bilateral_solve_interval = 8
            solver_config.scc.bilateral_solver_type = args.bilateral_solver_type or "LLTBRCM"
            configure_ldl(solver_config, args)
            solver_config.scc.omega = 1.2
            solver_config.scc.contact_warmstart_method = (
                "key_and_position_with_net_force_backup_and_tangential_net_force"
            )
            solver_config.scc.use_schur_complement = True
            self.solver = newton.solvers.SolverKamino(self.model, config=solver_config)
        elif self.solver_type == "style3d":
            self.solver = newton.solvers.SolverStyle3D(
                self.model,
                dynamics=newton.solvers.SolverStyle3D.Dynamics.AFFINE_BODY,
                config=newton.solvers.SolverStyle3D.Config(
                    augmented_lagrangian_rho_scale=1e2,
                    affine_rigidity_ratio=1e2,
                    joint_stiffness_ratio=1e2,
                    linear_iterations=10,
                    iterations=10,
                ),
            )
        else:
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                iterations=100,
                ls_iterations=50,
                njmax=100,
                nconmax=210,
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

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((3.0, 3.0, 0.0))

        self.capture()

    def capture(self):
        self.graph = None
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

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

        velocity_limit = 0.015 if self.solver_type == "kamino" else 5e-3
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "all bodies are above the ground",
            lambda q, qd: q[2] > 0.0,
        )
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "all body velocities are small",
            lambda q, qd: max(abs(qd)) < velocity_limit,
        )

    def test_post_step(self):
        """Verify Kamino remains settled after the initial eight seconds."""
        if self.solver_type == "kamino" and self.sim_time >= 8.0:
            newton.examples.test_body_state(
                self.model,
                self.state_0,
                "body velocities remain small after settling",
                lambda q, qd: max(abs(qd)) < 0.015,
            )

    @staticmethod
    def create_parser():
        """Create simulation arguments, including optional Kamino LDL backend and ordering selection."""
        parser = newton.examples.create_parser()
        add_ldl_arguments(parser)
        newton.examples.add_world_count_arg(parser)
        newton.examples.add_mujoco_contacts_arg(parser)
        parser.add_argument("--solver", choices=["mujoco", "kamino", "style3d"], default="mujoco")
        parser.add_argument(
            "--bilateral-solver-type",
            choices=("LDL", "LLTB", "LLTBRCM"),
            default=None,
            help="SCC bilateral solver (default: LLTBRCM).",
        )
        parser.set_defaults(world_count=4)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)

    newton.examples.run(Example(viewer, args), args)
