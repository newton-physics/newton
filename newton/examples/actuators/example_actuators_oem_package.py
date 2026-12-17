# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Actuators OEM Package

Shows how an actuator vendor ships its own actuator model as a Python package, so that users
can simulate USD assets with it after ``pip install``. A fictional vendor
publishes the package ``custom_actuator_package/``, which contains:

- ``custom_actuator/generatedSchema.usda`` and ``plugInfo.json``: the USD API schema
  ``CustomCascadeControlAPI`` with its attributes in the ``custom:`` namespace.
- ``custom_actuator/control_cascade.py``: ``CustomCascadeControl``, a subclass of
  :class:`newton.actuators.ActuatorControlBase` with a cascaded position and velocity loop.
- ``custom_actuator/__init__.py``: ``register()``, which registers the schema with Newton's
  actuator parser through :func:`newton.actuators.register_actuator_component`.
- ``pyproject.toml``: the ``newton.actuators`` entry point naming ``register()``.

The vendor uploads the package to SimReady, and the user installs it from there, e.g. with
``pip install --index-url <SimReady index> custom-actuator``. Newton then finds the package by its
entry point: it registers the USD schema on ``import newton`` and calls ``register()`` before it
imports the first actuator from USD. The user never imports the package.

The vendor also publishes the calibrated servos as the USD asset ``custom_servos.usda``, separate from
any robot. Each servo applies ``CustomCascadeControlAPI`` together with Newton's
``NewtonMaxEffortClampingAPI`` and names the package in ``customData`` ``newton:requires``:
without it, Newton reports the ``pip install`` command. The user attaches a servo to a joint of
their own robot, here ``two_link_arm.usda``, by adding an actuator prim that references the
servo and targets the joint. The code of this example is exactly what the user writes.

The arm tracks sinusoidal shoulder and elbow trajectories against gravity. The red point is the
target position of the hand.

Success criteria:
- Both joints follow their targets with an error below 0.02 rad after the first second.
- The arm stays in its vertical plane.

Runs (the first command stands in for the install from SimReady):
- `pip install newton/examples/actuators/custom_actuator_package`
- `python -m newton.examples actuators_oem_package`
"""

import numpy as np
import warp as wp

import newton
import newton.examples

AMPLITUDE = wp.constant(wp.vec2(0.6, 0.8))
FREQUENCY = wp.constant(wp.vec2(0.5, 0.7))
OFFSET = wp.constant(wp.vec2(-0.3, 0.6))
LINK_LENGTH = 0.4
SHOULDER_HEIGHT = 1.0


@wp.kernel
def set_targets(
    sim_time: wp.array[float],
    dt: float,
    target_q: wp.array[float],
    target_qd: wp.array[float],
    hand: wp.array[wp.vec3],
):
    t = sim_time[0]
    q = wp.vec2()
    for i in range(2):
        w = 2.0 * wp.pi * FREQUENCY[i]
        q[i] = OFFSET[i] + AMPLITUDE[i] * wp.sin(w * t)
        target_q[i] = q[i]
        target_qd[i] = AMPLITUDE[i] * w * wp.cos(w * t)
    x = LINK_LENGTH * (wp.cos(q[0]) + wp.cos(q[0] + q[1]))
    z = SHOULDER_HEIGHT - LINK_LENGTH * (wp.sin(q[0]) + wp.sin(q[0] + q[1]))
    hand[0] = wp.vec3(x, 0.0, z)
    sim_time[0] = t + dt


class Example:
    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer

        from pxr import Usd  # noqa: PLC0415

        stage = Usd.Stage.Open(newton.examples.get_asset("two_link_arm.usda"))
        servos = newton.examples.get_asset("custom_servos.usda")
        for joint, servo in (("Shoulder", "ServoX200"), ("Elbow", "ServoX50")):
            actuator = stage.DefinePrim(f"/World/Arm/{joint}Actuator")
            actuator.GetReferences().AddReference(servos, f"/{servo}")
            actuator.CreateRelationship("newton:targets").SetTargets([f"/World/Arm/{joint}"])

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        self.model = builder.finalize()

        self.solver = newton.solvers.SolverMuJoCo(self.model)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.act_states = [actuator.state() for actuator in self.model.actuators]
        self.next_act_states = [actuator.state() for actuator in self.model.actuators]
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.device_time = wp.zeros(1, dtype=float)
        self.hand_target = wp.zeros(1, dtype=wp.vec3)
        self.hand_color = wp.array([wp.vec3(1.0, 0.1, 0.1)], dtype=wp.vec3)
        self.max_error = 0.0

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.3, -1.4, 0.9), pitch=0.0, yaw=90.0)

        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            wp.launch(
                set_targets,
                dim=1,
                inputs=[self.device_time, self.sim_dt],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd, self.hand_target],
            )
            self.control.joint_f.zero_()
            for actuator, act_state, next_act_state in zip(
                self.model.actuators, self.act_states, self.next_act_states, strict=True
            ):
                actuator.step(self.state_0, self.control, act_state, next_act_state, dt=self.sim_dt)
            self.act_states, self.next_act_states = self.next_act_states, self.act_states
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def test_post_step(self):
        if self.sim_time > 1.0:
            q = self.state_0.joint_q.numpy()
            target = self.control.joint_target_q.numpy()
            self.max_error = max(self.max_error, float(np.max(np.abs(q - target))))

    def test_final(self):
        if self.max_error > 0.02:
            raise ValueError(f"Joint tracking error {self.max_error:.4f} rad exceeds 0.02 rad")
        newton.examples.test_body_state(
            self.model,
            self.state_0,
            "arm stays in its vertical plane",
            lambda q, qd: abs(q[1]) < 1e-3,
        )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_points("/hand_target", self.hand_target, 0.03, self.hand_color)
        self.viewer.end_frame()


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
