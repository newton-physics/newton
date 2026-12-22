# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example for basic four-bar mechanism

Shows how to simulate a basic four-bar linkage with multiple worlds using SolverKamino.

Success criteria:
- Each setup consists of a table with a four-bar linkage sitting on top.
- The user can grasp the four bar linkage, move it, and the four bar system react to external forces
  while maintaining its integrity.
- The four-bar comes to rest without jittering, both upright and on its side (`--on-side`). In test
  mode, the largest body speed stays below 1e-3 from 4 s to 7 s upright, and below 1e-4 from 0.5 s
  to 0.8 s on its side; shorter runs skip this check.

Runs:
- `python -m newton.examples kamino_basic_fourbar`
- `python -m newton.examples kamino_basic_fourbar --world-count 16`
- `python -m newton.examples kamino_basic_fourbar --on-side`
"""

import argparse
import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.kamino.utils.ldl import add_ldl_arguments, configure_ldl
from newton.tests import get_kamino_basics_asset
from newton.tests.utils import basics


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        """Build the Kamino four-bar linkage simulation with the requested solver options."""
        # Set simulation run-time configurations
        self.fps = 50
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = max(1, round(self.frame_dt / 0.0025))
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.world_count = args.world_count if args else 1
        self.on_side = bool(args.on_side) if args else False

        # At-rest check of test mode: the largest body speed, in m/s (linear) and rad/s
        # (angular), must stay below rest_speed over the rest_window seconds before settle_time
        if self.on_side:
            # Lying flat, the boxes settle within half a second of landing
            self.settle_time, self.rest_window, self.rest_speed = 0.8, 0.3, 1.0e-4
        else:
            # Upright, the four-bar collapses onto its joint limits within about 3 s
            self.settle_time, self.rest_window, self.rest_speed = 7.0, 3.0, 1.0e-3
        self.viewer = viewer
        self.device = wp.get_device()

        # Create a single-robot model builder and register the Kamino-specific custom attributes
        robot_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverKamino.register_custom_attributes(robot_builder)
        robot_builder.default_shape_cfg.margin = 0.0
        robot_builder.default_shape_cfg.gap = 0.01
        # Load the basic four-bar mechanism either from USD or by manually building it
        # with the builder API, depending on the command-line argument `--from-usd`
        if args is not None and args.from_usd:
            # Load the basic four-bar USD and add it to the builder
            asset_file = get_kamino_basics_asset("boxes_fourbar.usda")
            robot_builder.add_usd(
                asset_file,
                force_show_colliders=True,
                force_position_velocity_actuation=True,
                enable_self_collisions=False,
                hide_collision_shapes=False,
            )
        else:
            # Manually build the basic four-bar mechanism using the builder API
            basics.build_boxes_fourbar(builder=robot_builder, use_custom_shape_cfg=True)

        # Create the multi-world model by duplicating the single-robot
        # builder for the specified number of worlds
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(self.world_count):
            builder.add_world(robot_builder)

        # Create the model from the builder
        self.model = builder.finalize(skip_validation_joints=True)

        # Set ad-hoc softer joint PD gains to make the
        # four-bar more "squishy", i.e. more compliant
        self.model.joint_target_ke.fill_(1.0)
        self.model.joint_target_kd.fill_(0.001)

        # Create and configure settings for SolverKamino
        solver_config = newton.solvers.SolverKamino.Config.from_model(self.model)
        solver_config.use_fk_solver = True
        solver_config.dynamics.preconditioning = True
        # Tight tolerance to ensure joints don't oscillate in and out of limits at rest
        solver_config.padmm.primal_tolerance = 1e-5
        solver_config.padmm.dual_tolerance = 1e-5
        solver_config.padmm.max_iterations = 200
        solver_config.padmm.rho_0 = 0.1
        solver_config.padmm.use_acceleration = True
        solver_config.padmm.warmstart_mode = "containers"
        solver_config.padmm.contact_warmstart_method = "geom_pair_net_force"

        # Create the Kamino solver for the given model
        configure_ldl(solver_config, args)
        self.solver = newton.solvers.SolverKamino(model=self.model, config=solver_config)

        # Create state, control, and contacts data containers
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        self.solver_observables = self.solver.observables(
            contacts=self.contacts, kinds={self.solver.ObservableKind.CONTACT_F}
        )

        # Attach the model to the viewer for visualization
        self.viewer.set_model(self.model)

        # Reset the simulation state to a valid initial configuration above the ground
        self.base_q = wp.zeros(shape=(self.world_count,), dtype=wp.transformf)
        if self.on_side:
            # Roll the four-bar onto its side, so that all four boxes rest flat on the ground
            q_b = wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), 0.5 * math.pi)
            q_base = wp.transformf((0.0, 0.0, 0.02), q_b)
        else:
            q_b = wp.quat_identity(dtype=wp.float32)
            q_base = wp.transformf((0.0, 0.0, 0.1), q_b)
        q_base = np.array(q_base)
        q_base = np.tile(q_base, (self.world_count, 1))
        for w in range(self.world_count):
            q_base[w, :3] += np.array([0.0, 0.0, 0.2]) * float(w)
        self.base_q.assign(q_base)
        reset_config = newton.solvers.SolverKamino.ResetConfig(
            base_pose=newton.solvers.SolverKamino.ResetConfig.FromBaseQ(self.base_q),
        )
        self.solver.reset(state=self.state_0, config=reset_config)

        # Largest body speed of each frame in the rest window, recorded in test mode
        self.frame_count = 0
        self.rest_end_frame = round(self.settle_time * self.fps)
        self.rest_start_frame = self.rest_end_frame - round(self.rest_window * self.fps)
        self.rest_speeds = []

        # Capture the simulation graph if running on CUDA
        # NOTE: This only has an effect on GPU devices
        self.capture()

        # If only a single-world is created, set initial
        # camera position for better view of the system
        if self.world_count == 1 and hasattr(self.viewer, "set_camera"):
            camera_pos = wp.vec3(-0.5, -1.0, 0.2)
            pitch = -5.0
            yaw = 70.0
            self.viewer.set_camera(camera_pos, pitch, yaw)

    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    # simulate() performs one frame's worth of updates
    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
                observables=self.solver_observables,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self.frame_count += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        # Since rendering is called after stepping the simulation, the previous and next
        # states correspond to self.state_1 and self.state_0 due to the reference swaps,
        # so contacts are rendered with self.state_1 to match the body positions at the
        # time of contact generation.
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_1, observables=self.solver_observables)
        self.viewer.end_frame()

    def test_post_step(self):
        """Record the largest body speed of the frame for the at-rest check."""
        if self.rest_start_frame < self.frame_count <= self.rest_end_frame:
            self.rest_speeds.append(float(np.abs(self.state_0.body_qd.numpy()).max()))

    def test_final(self):
        """Verify final body poses and velocities remain finite, and that the four-bar is at rest."""
        assert np.isfinite(self.state_0.body_q.numpy()).all(), "Body poses must remain finite"
        assert np.isfinite(self.state_0.body_qd.numpy()).all(), "Body velocities must remain finite"
        if self.frame_count >= self.rest_end_frame:
            max_speed = max(self.rest_speeds)
            rest_start = self.settle_time - self.rest_window
            assert max_speed < self.rest_speed, (
                f"The four-bar must be at rest, but its largest body speed from {rest_start:g} s to "
                f"{self.settle_time:g} s is {max_speed:.3e}"
            )

    @staticmethod
    def create_parser():
        """Create simulation arguments, including optional Kamino LDL backend and ordering selection."""
        parser = newton.examples.create_parser()
        add_ldl_arguments(parser)
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument(
            "--from-usd",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Load the basic four-bar mechanism from USD (otherwise build it manually).",
        )
        parser.add_argument(
            "--on-side",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Rest the four-bar on its side instead of upright.",
        )
        return parser


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
