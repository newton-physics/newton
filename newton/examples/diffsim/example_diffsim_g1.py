# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit the Unitree G1's joint armature scale to a recorded dance.

Requires MuJoCo Warp's differentiable `step` (PR #1535).

Success criteria:
- Pose error decreases and gradients stay finite.
- The nominal model reproduces the recorded poses, including held-out frames.
- After 400 iterations, the pelvis stays within 1 cm of the blue reference.

Runs:
- `python -m newton.examples diffsim_g1`
- `python -m newton.examples diffsim_g1 --viewer usd --output-path g1.usd`
"""

import logging
import xml.etree.ElementTree as ET

import numpy as np
import warp as wp
from warp.optim import Adam

import newton
import newton.examples
import newton.utils

logger = logging.getLogger(__name__)


@wp.kernel
def set_armature(base: wp.array[float], scale: wp.array[float], armature: wp.array[float]):
    i = wp.tid()
    armature[i] = base[i] * scale[i // 35]


@wp.kernel
def trajectory_loss(q: wp.array[float], reference: wp.array2d[float], frame: int, scale: float, loss: wp.array[float]):
    world, coord = wp.tid()
    # Include the floating base: matching joint angles alone can hide root drift.
    error = q[world * 36 + coord] - reference[frame, coord]
    wp.atomic_add(loss, 0, scale * error * error)


@wp.kernel
def accumulate_gradient(gradient: wp.array[float], total: wp.array[float]):
    i = wp.tid()
    total[i] += gradient[i]


@wp.kernel
def project_parameter(parameter: wp.array[float]):
    i = wp.tid()
    parameter[i] = wp.clamp(parameter[i], 0.1, 10.0)


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.world_count = args.world_count
        self.sim_steps = args.sim_steps
        self.eval_steps = args.eval_steps
        self.window = self.sim_steps if args.tbptt is None else min(args.tbptt, self.sim_steps)
        self.render_every = args.render_every
        self.sim_dt = 0.005
        self.frame_dt = 0.02
        self.repeat = 4
        self.sim_time = 0.0
        self.verbose = args.verbose
        self.loss_history = []
        self.eval_loss_history = []
        self.render_rollout = True
        if min(self.world_count, self.sim_steps, self.window, self.render_every) < 1 or self.eval_steps < 0:
            raise ValueError("World count, fit steps, TBPTT window, and render interval must be positive")
        if self.sim_steps % self.repeat or self.eval_steps % self.repeat or self.window % self.repeat:
            raise ValueError("Fit steps, evaluation steps, and TBPTT window must be multiples of 4 motion substeps")

        benchmark = newton.examples.download_external_git_folder(
            "https://github.com/google-deepmind/mujoco_warp.git",
            "benchmarks/unitree_g1",
            ref="b65502674223a3c13b1a3a674c8c73333b9f9438",
        )
        with np.load(benchmark / "shuffle_dance.npz") as motion:
            qpos = motion["qpos"]
            qvel0 = motion["qvel"][0].copy()
            targets = motion["ctrl"]
        total_frames = (self.sim_steps + self.eval_steps) // self.repeat
        if total_frames > len(targets):
            raise ValueError(f"The recording provides at most {len(targets) * self.repeat} physics steps")
        qpos = qpos[: total_frames + 1]
        # MuJoCo stores wxyz quaternions; Newton stores xyzw.
        qpos[:, 3:7] = qpos[:, [4, 5, 6, 3]]

        # The benchmark MJCF defines the recorded armatures, drives and foot
        # contacts. It references the G1 meshes without distributing them.
        xml = ET.parse(benchmark / "unitree_g1_mjlab.xml").getroot()
        meshes = newton.utils.download_asset("unitree_g1") / "meshes"
        xml.find("compiler").set("meshdir", str(meshes))
        robot = newton.ModelBuilder()
        robot.default_shape_cfg.gap = 0.0
        robot.add_mjcf(ET.tostring(xml, encoding="unicode"), enable_self_collisions=False)

        joint_names = [joint.attrib["name"] for joint in xml.findall("worldbody//joint")]
        control_joints = [actuator.attrib["joint"] for actuator in xml.findall("actuator/position")]
        assert robot.joint_dof_count - 6 == 29, "Expected the G1 with 29 actuated joints and a floating base"
        assert robot.joint_coord_count == qpos.shape[1] == 36
        assert len(joint_names) == len(control_joints) == 29
        joints = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(robot.joint_label)}
        coords = np.array([robot.joint_q_start[joints[name]] for name in joint_names])
        dofs = np.array([robot.joint_qd_start[joints[name]] for name in joint_names])
        # Both poses and controls are name-mapped; their recorded orders differ.
        qpos[:, coords] = qpos[:, 7:].copy()
        qvel0[dofs] = qvel0[6:].copy()
        target_coords = [robot.joint_q_start[joints[name]] for name in control_joints]
        robot.joint_q[:] = qpos[0].tolist()
        # MuJoCo's free velocity is at the body origin with body-frame angular
        # velocity. Newton's is at the COM, both components in the parent frame
        # (world for this model's identity root joint anchors).
        rotation = wp.quat(qpos[0, 3:7])
        angular = np.array(wp.quat_rotate(rotation, wp.vec3(qvel0[3:6])))
        com = np.array(wp.quat_rotate(rotation, wp.vec3(robot.body_com[0])))
        qvel0[:3] += np.cross(angular, com)
        qvel0[3:6] = angular
        robot.joint_qd[:] = qvel0.tolist()

        builder = newton.ModelBuilder()
        builder.default_shape_cfg.gap = 0.0
        builder.replicate(robot, self.world_count)
        self.ghost_model = builder.finalize()
        self.ghost_model.shape_color.fill_(wp.vec3(0.2, 0.65, 1.0))
        self.ghost_model.shape_opacity.fill_(0.25)
        builder.add_ground_plane()
        self.model = builder.finalize(requires_grad=True)
        # Four friction rows for each of up to 28 sole contacts, plus joint limits.
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, integrator="implicitfast", cone="pyramidal", iterations=10, ls_iterations=20, njmax=160
        )
        self.states = [self.model.state() for _ in range(self.window + 1)]
        self.initial_q = wp.clone(self.model.joint_q, requires_grad=False)
        self.initial_qd = wp.clone(self.model.joint_qd, requires_grad=False)
        self.controls = []
        for target in targets[:total_frames]:
            control = self.model.control(requires_grad=False)
            joint_target = np.zeros(robot.joint_coord_count, dtype=np.float32)
            joint_target[target_coords] = target
            control.joint_target_q.assign(np.tile(joint_target, self.world_count))
            self.controls.append(control)

        self.reference = wp.array(qpos, dtype=float)
        self.history = [self.model.state(requires_grad=False) for _ in range(total_frames + 1)]
        self.ghosts = [self.ghost_model.state() for _ in range(total_frames + 1)]
        for frame, ghost in enumerate(self.ghosts):
            ghost.joint_q.assign(np.tile(qpos[frame], self.world_count))
            newton.eval_fk(self.ghost_model, ghost.joint_q, ghost.joint_qd, ghost)
        newton.eval_fk(self.model, self.initial_q, self.initial_qd, self.history[0])

        self.base_armature = wp.clone(self.model.joint_armature, requires_grad=False)
        scales = np.linspace(0.5, 3.5, self.world_count) if self.world_count > 1 else np.array([2.0])
        self.parameter = wp.array(scales, dtype=float, requires_grad=True)
        self.gradient = wp.zeros_like(self.parameter, requires_grad=False)
        self.loss = wp.zeros(1, requires_grad=True)
        self.eval_loss = wp.zeros(1)
        self.optimizer = Adam([self.parameter], lr=args.learning_rate)
        self.project()

        # Warm up all per-step storage before capture. Each truncated window
        # finishes backward before reusing its states, bounding adjoint memory.
        self.forward_backward()
        self.initial_loss = float(self.loss.numpy()[0])
        self.evaluate()
        self.initial_eval_loss = float(self.eval_loss.numpy()[0])
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.forward_backward()
            self.graph = capture.graph

        self.viewer.activate("reference")
        self.viewer.set_model(self.ghost_model)
        self.viewer.set_world_offsets((2.7, 2.7, 0.0))
        self.viewer.activate("simulation")
        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((2.7, 2.7, 0.0))
        self.viewer.set_camera(wp.vec3(3.0, -4.0, 2.0), pitch=-18.0, yaw=130.0)

    def set_armature(self):
        wp.launch(
            set_armature,
            self.model.joint_dof_count,
            inputs=[self.base_armature, self.parameter],
            outputs=[self.model.joint_armature],
        )

    def project(self):
        wp.launch(project_parameter, self.parameter.size, inputs=[self.parameter])
        self.set_armature()
        # Reference-pose inverse weights are refreshed between optimizer steps,
        # outside the tape, following MuJoCo Warp's parameter-gradient convention.
        self.solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES)

    def forward_backward(self):
        self.loss.zero_()
        self.gradient.zero_()
        wp.copy(self.states[0].joint_q, self.initial_q)
        wp.copy(self.states[0].joint_qd, self.initial_qd)
        for start in range(0, self.sim_steps, self.window):
            count = min(self.window, self.sim_steps - start)
            tape = wp.Tape()
            with tape:
                self.set_armature()
                for i in range(count):
                    step = start + i
                    self.solver.step(
                        self.states[i], self.states[i + 1], self.controls[step // self.repeat], None, self.sim_dt
                    )
                    if (step + 1) % self.repeat == 0:
                        frame = (step + 1) // self.repeat
                        wp.launch(
                            trajectory_loss,
                            (self.world_count, 36),
                            inputs=[self.states[i + 1].joint_q, self.reference, frame, 1.0 / self.world_count],
                            outputs=[self.loss],
                        )
                        wp.copy(self.history[frame].body_q, self.states[i + 1].body_q)
            tape.backward(self.loss)
            wp.launch(accumulate_gradient, self.world_count, inputs=[self.parameter.grad], outputs=[self.gradient])
            tape.zero()
            # Carry values into the next window after backward, detaching history.
            wp.copy(self.states[0].joint_q, self.states[count].joint_q)
            wp.copy(self.states[0].joint_qd, self.states[count].joint_qd)

    def evaluate(self):
        """Continue from the fitted horizon without adding gradients or resetting state."""
        self.eval_loss.zero_()
        for step in range(self.sim_steps, self.sim_steps + self.eval_steps):
            self.solver.step(self.states[0], self.states[1], self.controls[step // self.repeat], None, self.sim_dt)
            if (step + 1) % self.repeat == 0:
                frame = (step + 1) // self.repeat
                wp.launch(
                    trajectory_loss,
                    (self.world_count, 36),
                    inputs=[self.states[1].joint_q, self.reference, frame, 1.0 / self.world_count],
                    outputs=[self.eval_loss],
                )
                wp.copy(self.history[frame].body_q, self.states[1].body_q)
            wp.copy(self.states[0].joint_q, self.states[1].joint_q)
            wp.copy(self.states[0].joint_qd, self.states[1].joint_qd)

    def step(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.forward_backward()
        loss = float(self.loss.numpy()[0])
        if not np.isfinite(loss) or not np.all(np.isfinite(self.gradient.numpy())):
            raise RuntimeError("Non-finite G1 loss or gradient")
        self.loss_history.append(loss)
        self.render_rollout = len(self.loss_history) == 1 or len(self.loss_history) % self.render_every == 0
        if self.render_rollout:
            self.evaluate()
            self.eval_loss_history.append(float(self.eval_loss.numpy()[0]))
            if self.verbose:
                logger.info(
                    "Iteration %d: fit=%.6g, held-out=%.6g, scales=%s",
                    len(self.loss_history),
                    loss,
                    self.eval_loss_history[-1],
                    str(self.parameter.numpy()),
                )
        self.optimizer.step([self.gradient])
        self.project()

    def render(self):
        if not self.render_rollout:
            return
        for state, ghost in zip(self.history, self.ghosts, strict=True):
            self.viewer.begin_frame(self.sim_time)
            self.viewer.activate("reference")
            self.viewer.log_state(ghost)
            self.viewer.activate("simulation")
            self.viewer.log_state(state)
            self.viewer.log_scalar("fit_loss", self.loss_history[-1] if self.loss_history else self.initial_loss)
            self.viewer.log_scalar(
                "held_out_loss", self.eval_loss_history[-1] if self.eval_loss_history else self.initial_eval_loss
            )
            self.viewer.end_frame()
            self.sim_time += self.frame_dt

    def test_final(self):
        """Check learning and require the calibrated model to reproduce the recording."""
        assert len(self.loss_history) >= 2, "Run at least two optimization iterations"
        assert np.all(np.isfinite(self.loss_history))
        assert np.all(np.isfinite(self.eval_loss_history))
        assert min(self.loss_history[1:]) < self.initial_loss, "Training did not reduce the recorded-motion error"
        assert np.all(np.isfinite(self.history[-1].body_q.numpy()))
        # Short CI runs check learning and nominal replay below. A complete run
        # must also match the recording with the parameters actually learned.
        if len(self.loss_history) >= 400:
            for state, ghost in zip(self.history, self.ghosts, strict=True):
                actual = state.body_q.numpy().reshape(self.world_count, -1, 7)[:, 0, :3]
                reference = ghost.body_q.numpy().reshape(self.world_count, -1, 7)[:, 0, :3]
                assert np.max(np.linalg.norm(actual - reference, axis=1)) < 0.01, (
                    "The fitted G1 pelvis drifts over 1 cm"
                )

        # A decreasing loss alone can hide a model mismatch that armature cannot
        # correct. The recording's nominal armature must reproduce its motion,
        # including the floating base and the unfitted continuation.
        fitted_parameter = self.parameter.numpy()
        self.parameter.fill_(1.0)
        self.project()
        wp.copy(self.states[0].joint_q, self.initial_q)
        wp.copy(self.states[0].joint_qd, self.initial_qd)
        reference = self.reference.numpy()
        try:
            for step in range(self.sim_steps + self.eval_steps):
                self.solver.step(self.states[0], self.states[1], self.controls[step // self.repeat], None, self.sim_dt)
                if (step + 1) % self.repeat == 0:
                    frame = (step + 1) // self.repeat
                    actual = self.states[1].joint_q.numpy().reshape(self.world_count, 36)
                    np.testing.assert_allclose(
                        actual,
                        np.broadcast_to(reference[frame], actual.shape),
                        atol=2.0e-3,
                        rtol=0.0,
                        err_msg=f"The calibrated G1 model does not reproduce recording frame {frame}",
                    )
                wp.copy(self.states[0].joint_q, self.states[1].joint_q)
                wp.copy(self.states[0].joint_qd, self.states[1].joint_qd)
        finally:
            self.parameter.assign(fitted_parameter)
            self.project()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(num_frames=900, world_count=4)
        parser.add_argument("--sim-steps", type=int, default=200, help="Physics steps used for fitting.")
        parser.add_argument("--eval-steps", type=int, default=200, help="Held-out continuation steps.")
        parser.add_argument(
            "--tbptt", type=int, help="Backward window in physics steps; defaults to the full fit horizon."
        )
        parser.add_argument(
            "--render-every", type=int, default=50, help="Optimizer iterations between rendered rollouts."
        )
        parser.add_argument("--learning-rate", type=float, default=0.03)
        parser.add_argument("--verbose", action="store_true", help="Print losses and fitted armature scales.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
