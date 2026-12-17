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
their own robot, here a UR10, by adding an actuator prim that references the servo and targets
the joint. The servos come in three sizes, ``ServoL``, ``ServoM`` and ``ServoS``, like the
joints of the UR10. The user also replaces the robot's own joint drives with the servos and
sets each joint's armature to the reflected rotor inertia of its servo. The code of this
example is exactly what the user writes.

The UR10 tracks sinusoidal trajectories of all six joints against gravity.

Success criteria:
- All joints follow their targets with an error below 0.02 rad after the first second.
- The robot stays above the ground.

Runs (the first command stands in for the install from SimReady):
- `pip install newton/examples/actuators/custom_actuator_package`
- `python -m newton.examples actuators_oem_package`
"""

import numpy as np
import warp as wp

import newton
import newton.examples

HOME = wp.constant(wp.types.vector(6, float)(0.0, -1.2, 1.5, -1.9, -1.57, 0.0))
AMPLITUDE = wp.constant(wp.types.vector(6, float)(0.8, 0.4, 0.5, 0.6, 0.6, 1.0))
FREQUENCY = wp.constant(wp.types.vector(6, float)(0.2, 0.25, 0.3, 0.35, 0.4, 0.45))

# Joints of the UR10 and the servo the user attaches to each, with the servo's reflected rotor
# inertia from its datasheet.
SERVOS = {
    "base_link/shoulder_pan_joint": ("ServoL", 0.3),
    "shoulder_link/shoulder_lift_joint": ("ServoL", 0.3),
    "upper_arm_link/elbow_joint": ("ServoM", 0.2),
    "forearm_link/wrist_1_joint": ("ServoS", 0.05),
    "wrist_1_link/wrist_2_joint": ("ServoS", 0.05),
    "wrist_2_link/wrist_3_joint": ("ServoS", 0.05),
}


@wp.kernel
def set_targets(
    sim_time: wp.array[float],
    dt: float,
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    i = wp.tid()
    t = sim_time[0]
    w = 2.0 * wp.pi * FREQUENCY[i]
    target_q[i] = HOME[i] + AMPLITUDE[i] * wp.sin(w * t)
    target_qd[i] = AMPLITUDE[i] * w * wp.cos(w * t)


@wp.kernel
def advance_time(sim_time: wp.array[float], dt: float):
    sim_time[0] = sim_time[0] + dt


class Example:
    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer

        from pxr import Sdf, Usd, UsdPhysics  # noqa: PLC0415

        # The user's robot and the vendor's servo catalog, both downloaded USD assets.
        robot = newton.utils.download_asset("universal_robots_ur10")
        stage = Usd.Stage.Open(str(robot / "usd" / "ur10_instanceable.usda"))
        servos = newton.examples.get_asset("custom_servos.usda")

        for joint_path, (servo, armature) in SERVOS.items():
            joint = stage.GetPrimAtPath(f"/ur10/{joint_path}")
            joint.RemoveAPI(UsdPhysics.DriveAPI, "angular")
            joint.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(armature)
            name = joint.GetName().removesuffix("_joint")
            actuator = stage.DefinePrim(f"/ur10/{name}_actuator")
            actuator.GetReferences().AddReference(servos, f"/{servo}")
            actuator.CreateRelationship("newton:targets").SetTargets([joint.GetPath()])

        height = 1.2
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(
            stage,
            xform=wp.transform(wp.vec3(0.0, 0.0, height)),
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )
        builder.add_shape_cylinder(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, height / 2)), half_height=height / 2, radius=0.08
        )
        builder.add_ground_plane()
        builder.joint_q[:6] = [0.0, -1.2, 1.5, -1.9, -1.57, 0.0]
        self.model = builder.finalize()

        self.solver = newton.solvers.SolverMuJoCo(self.model)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.act_states = [actuator.state() for actuator in self.model.actuators]
        self.next_act_states = [actuator.state() for actuator in self.model.actuators]
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.device_time = wp.zeros(1, dtype=float)
        self.max_error = 0.0

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(2.6, -2.6, 2.4), pitch=-15.0, yaw=135.0)

        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            wp.launch(
                set_targets,
                dim=6,
                inputs=[self.device_time, self.sim_dt],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
            )
            wp.launch(advance_time, dim=1, inputs=[self.device_time, self.sim_dt])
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
            "robot stays above the ground",
            lambda q, qd: q[2] > 0.0,
        )

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
