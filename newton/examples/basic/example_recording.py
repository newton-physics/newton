# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Recording

Shows how to record a simulation using ViewerFile for automatic recording
of model structure and state data during simulation.

Recording happens automatically - ViewerFile captures all logged states
and saves them when the viewer is closed.

Success criteria:
- The command finishes after its configured simulation frames and writes humanoid_recording.bin by
  default.
- The default recording contains 1000 frames of 100 humanoid worlds and can be loaded by
  replay_viewer.

Runs:
- `python -m newton.examples recording`
"""

import logging

import numpy as np
import warp as wp

import newton
import newton.examples

logger = logging.getLogger(__name__)


class Example:
    def __init__(self, viewer, args):
        # Setup simulation parameters
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.viewer = viewer
        self.world_count = args.world_count

        # Set numpy random seed for reproducibility
        self.seed = 123
        self.rng = np.random.default_rng(self.seed)

        start_rot = wp.quat_from_axis_angle(wp.normalize(wp.vec3(*self.rng.uniform(-1.0, 1.0, size=3))), -wp.pi * 0.5)

        mjcf_filename = newton.examples.get_asset("nv_humanoid.xml")

        articulation_builder = newton.ModelBuilder()
        articulation_builder.default_shape_cfg.gap = 0.0
        articulation_builder.add_mjcf(
            mjcf_filename,
            ignore_names=["floor", "ground"],
            up_axis="Z",
        )

        # Joint initial positions
        articulation_builder.joint_q[:7] = [0.0, 0.0, 1.5, *start_rot]

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.gap = 0.0
        for _i in range(self.world_count):
            articulation_builder.joint_q[7:] = self.rng.uniform(
                -1.0, 1.0, size=(len(articulation_builder.joint_q) - 7,)
            ).tolist()
            builder.add_world(articulation_builder)
        builder.add_ground_plane()

        # Finalize model
        self.model = builder.finalize()
        self.control = self.model.control()

        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=False,
            solver="newton",
            integrator="euler",
            iterations=10,
            njmax=100,
        )

        self.state_0, self.state_1 = self.model.state(), self.model.state()

        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

        # Set model in viewer (ViewerFile will automatically record it)
        self.viewer.set_model(self.model)

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        with wp.ScopedTimer("step", active=False):
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)  # ViewerFile automatically records this
        self.viewer.end_frame()

    def test_final(self):
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "body origins remain above the ground",
            lambda q, qd: q[2] > -0.1,
        )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument("recording_file", nargs="?", default="humanoid_recording.bin")
        parser.set_defaults(num_frames=1000, world_count=100)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    test_args, _ = parser.parse_known_args()

    if test_args.test:
        viewer, args = newton.examples.init(parser)
        newton.examples.run(Example(viewer, args), args)
        raise SystemExit(0)

    args = parser.parse_args()
    # This path skips newton.examples.init(), which prints the script's INFO records.
    newton.utils.setup_console_logging(rich=False)
    logger.info("Recording simulation to: %s", args.recording_file)
    logger.info("ViewerFile will automatically save when the simulation ends.")

    # Create ViewerFile with auto_save=False to only save at the end
    viewer = newton.viewer.ViewerFile(args.recording_file, auto_save=False)

    # Create example
    example = Example(viewer, args)

    # Run for a reasonable number of frames
    frame_count = 0

    while frame_count < args.num_frames:
        example.step()
        example.render()
        frame_count += 1

        if frame_count % 100 == 0:
            logger.info("Frame %d/%d", frame_count, args.num_frames)

    # Close viewer (automatically saves recording)
    viewer.close()
    logger.info("Recording completed: %s", args.recording_file)
