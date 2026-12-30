# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Controllers — Admittance Surface Following

Demonstrates ControllerAdmittance on a position-controlled Franka Panda
sliding a ball-tipped tool back and forth across a table while pressing
on it with a set force -- without ever being told where the table is, or
about the two speed bumps across its path. The reference pose sweeps
along x at a fixed height above the table; the admittance controller
turns the measured contact force into a compliant pose that settles onto
the table and rides up and over each bump.

The controller stack is the classic one for position-controlled arms:

  contact force --> ControllerAdmittance --> compliant tool pose
                --> ControllerDifferentialIK --> joint position targets
                --> the solver's joint PD

The admittance output is bound directly to the IK's input array, so the
two controllers compose with no copy in between, and the whole loop --
reference, contact sensing, both controllers, and physics -- runs at the
physics rate inside one CUDA graph.

The admittance gains differ per axis: x/y are a stiff spring-damper
around the sweeping reference, while z has zero stiffness and a reference
press force, which makes it a pure force-tracking axis -- the only steady
state is "measured force == reference force", whatever the surface height.
Its damping is also varied online (variable admittance), by a small
kernel that picks it from the measured force every step: high in free
space, for a slow approach and a soft touchdown, and lower in contact, so
the tool keeps up with the surface. Switching the damping adds no energy
to the virtual mass-spring-damper, so doing it abruptly is safe.

Sliders set the press force and both damping values; the GUI shows the
measured force. Two lines are drawn: the straight path of the reference,
and the admittance displacement from it down to the compliant pose.

Success criteria:
- The tool comes down onto the table within about two seconds and stays on it, riding over both
  bumps in both directions without hopping.
- The measured press force matches the set force on the flat parts and stays within a few newtons of
  it on the bumps, apart from short peaks where a bump meets the table.
- Moving the press force slider moves the measured force with it.

Runs:
- `python -m newton.examples controller_admittance_surface_following`
"""

import numpy as np
import warp as wp

import newton
import newton.examples
import newton.utils
from newton import JointTargetMode
from newton.controllers import ControllerAdmittance, ControllerDifferentialIK
from newton.sensors import SensorContact

# ---------------------------------------------------------------------------
# Robot configuration
# ---------------------------------------------------------------------------

# Franka's standard "ready" pose.
FRANKA_READY_POSE = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
FRANKA_ARM_DOFS = len(FRANKA_READY_POSE)

# Joint position-control gains, making the Franka a stiff position-controlled
# robot -- the setting admittance control is designed for.
JOINT_KE = 4000.0  # [N·m/rad]
JOINT_KD = 200.0  # [N·m·s/rad]
# Motor inertia at each joint, which the URDF leaves out. Without it the wrist
# is so light that, with this much joint damping, the simulated contact force
# is wrong enough to make the tool hop on slopes.
JOINT_ARMATURE = [0.3] * 4 + [0.11] * 3  # [kg·m²]

# A small ball fixed to fr3_hand_tcp, offset out along its local +Z past
# the fingertip pads, as the pressing tool.
TOOL_BALL_RADIUS = 0.02
TOOL_BALL_OFFSET = 0.04
# Practically frictionless: with friction, MuJoCo's soft contacts lift a
# sliding ball slightly, which breaks a contact this light for single steps.
TOOL_SURFACE_CFG = newton.ModelBuilder.ShapeConfig(mu=0.001)

# ---------------------------------------------------------------------------
# Surface and reference
# ---------------------------------------------------------------------------

# A table whose top is at TABLE_TOP_HEIGHT, with two speed bumps across the
# sweep: large cylinders lying along y, sunk into the table so that only a
# low cap of each protrudes. The controller never sees any of it.
TABLE_TOP_HEIGHT = 0.40
TABLE_CENTER_X = 0.45
TABLE_HALF_EXTENTS = (0.25, 0.2, 0.2)  # a solid block down to the floor
BUMPS = ((0.40, 0.12, 0.02), (0.535, 0.08, 0.012))  # (x [m], cylinder radius [m], bump height [m])


def tool_center_height_on_surface(x):
    """Height [m] of the ball tool's center when resting on the table or a bump, at world x [m]."""
    height = TABLE_TOP_HEIGHT + TOOL_BALL_RADIUS
    for bump_x, bump_radius, bump_height in BUMPS:
        reach = bump_radius + TOOL_BALL_RADIUS
        if abs(x - bump_x) < reach:
            axis_height = TABLE_TOP_HEIGHT + bump_height - bump_radius
            height = max(height, axis_height + np.sqrt(reach**2 - (x - bump_x) ** 2))
    return height


# The reference sweeps x back and forth from the tool's starting pose, and
# stays at that pose's height, a few centimeters above the table.
SWEEP_LENGTH = 0.28  # [m]
SWEEP_PERIOD = 20.0  # [s]

# ---------------------------------------------------------------------------
# Admittance gains (operational frame = world frame)
# ---------------------------------------------------------------------------

TRANSLATION_MASS = 3.0  # [kg]
LATERAL_STIFFNESS = 1500.0  # [N/m]
LATERAL_DAMPING = 2.0 * np.sqrt(LATERAL_STIFFNESS * TRANSLATION_MASS)  # critically damped
ROTATION_MASS = 0.05  # [kg·m²]
ROTATION_STIFFNESS = 50.0  # [N·m/rad]
ROTATION_DAMPING = 2.0 * np.sqrt(ROTATION_STIFFNESS * ROTATION_MASS)

# Once the tool touches the table, the virtual mass and damper of the press
# axis act against the arm's own compliance, a spring of roughly 10 kN/m. Too
# little contact damping or much more virtual mass makes them ring until the
# tool hops, the more so if the force is delayed by a filter; it is used
# unfiltered here. More damping than needed costs accuracy instead: on a
# slope, the force error is the contact damping times the tool's vertical speed.
DEFAULT_CONTACT_DAMPING = 150.0  # [N·s/m]
# In free space, the tool comes down at the press force over this damping.
DEFAULT_FREE_DAMPING = 600.0  # [N·s/m]
CONTACT_FORCE_THRESHOLD = 1.0  # [N]

DEFAULT_PRESS_FORCE = 10.0  # [N]
PRESS_FORCE_MAX = 30.0  # [N]


@wp.kernel
def _sweep_reference_kernel(
    frame_time: wp.array[wp.float32],  # (1,) time at the start of the frame [s]
    time_in_frame: float,  # [s]
    start_pose: wp.transform,
    # outputs
    reference_tool_pose_operational: wp.array[wp.transform],  # (robot_count,)
):
    robot = wp.tid()
    phase = 2.0 * wp.pi * (frame_time[0] + time_in_frame) / SWEEP_PERIOD
    sweep = wp.vec3(0.5 * SWEEP_LENGTH * (1.0 - wp.cos(phase)), 0.0, 0.0)
    reference_tool_pose_operational[robot] = wp.transform(
        wp.transform_get_translation(start_pose) + sweep, wp.transform_get_rotation(start_pose)
    )


@wp.kernel
def _measure_wrench_kernel(
    contact_force_on_tool: wp.array[wp.vec3],  # (robot_count,) environment on tool, world frame
    substep: int,
    # outputs
    measured_wrench_world: wp.array[wp.spatial_vector],  # (robot_count,) tool on environment
    press_force: wp.array2d[wp.float32],  # (robot_count, sim_substeps) at each substep of the frame [N]
):
    # ControllerAdmittance, like ControllerOperationalSpace, takes the
    # wrench the tool exerts on its environment: the sensor's reaction
    # force, negated (Newton's third law). The tool point is the center of
    # the ball, and with next to no friction the contact force passes
    # through it, so the moment about it is left at zero.
    robot = wp.tid()
    measured_wrench_world[robot] = wp.spatial_vector(-contact_force_on_tool[robot], wp.vec3(0.0))
    press_force[robot, substep] = contact_force_on_tool[robot][2]


@wp.kernel
def _schedule_press_damping_kernel(
    measured_wrench_world: wp.array[wp.spatial_vector],  # (robot_count,)
    damping_free: wp.array[wp.float32],  # (1,) press-axis damping without contact [N·s/m]
    damping_contact: wp.array[wp.float32],  # (1,) press-axis damping in contact [N·s/m]
    lateral_damping: float,
    rotation_damping: float,
    contact_force_threshold: float,
    # outputs
    virtual_damping: wp.array[wp.spatial_vector],  # (robot_count,)
):
    robot = wp.tid()
    press_damping = damping_free[0]
    if wp.length(wp.spatial_top(measured_wrench_world[robot])) > contact_force_threshold:
        press_damping = damping_contact[0]
    virtual_damping[robot] = wp.spatial_vector(
        lateral_damping, lateral_damping, press_damping, rotation_damping, rotation_damping, rotation_damping
    )


class Example:
    @staticmethod
    def create_parser():
        return newton.examples.create_parser()

    def __init__(self, viewer, args):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        # Even, so state_0/state_1 are back in place after every frame, as
        # replaying the captured graph requires.
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.device = wp.get_device()

        # ---- Physics scene ---------------------------------------------------
        franka_urdf_path = str(newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf")
        builder = newton.ModelBuilder()
        arm_joints, tool_body, self._tool_site_transform = self._add_franka(builder, franka_urdf_path)
        self._tool_body = tool_body

        builder.add_shape_box(
            -1,
            xform=wp.transform(
                wp.vec3(TABLE_CENTER_X, 0.0, TABLE_TOP_HEIGHT - TABLE_HALF_EXTENTS[2]), wp.quat_identity()
            ),
            hx=TABLE_HALF_EXTENTS[0],
            hy=TABLE_HALF_EXTENTS[1],
            hz=TABLE_HALF_EXTENTS[2],
            cfg=TOOL_SURFACE_CFG,
        )
        # Cylinders extend along their local z; turn it onto world y, and end
        # them just inside the table's sides (exactly flush would z-fight).
        across_sweep = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
        for bump_x, bump_radius, bump_height in BUMPS:
            builder.add_shape_cylinder(
                -1,
                xform=wp.transform(wp.vec3(bump_x, 0.0, TABLE_TOP_HEIGHT + bump_height - bump_radius), across_sweep),
                radius=bump_radius,
                half_height=TABLE_HALF_EXTENTS[1] - 0.002,
                cfg=TOOL_SURFACE_CFG,
            )
        builder.add_ground_plane()

        # Arm DOFs are position-controlled by the solver's joint PD; the
        # finger DOFs keep the URDF's own targets and gains.
        for dof in range(FRANKA_ARM_DOFS):
            builder.joint_armature[dof] = JOINT_ARMATURE[dof]
            builder.joint_target_ke[dof] = JOINT_KE
            builder.joint_target_kd[dof] = JOINT_KD
            builder.joint_target_mode[dof] = int(JointTargetMode.POSITION)

        self.model = builder.finalize(device=self.device)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.control.joint_target_q.assign(self.model.joint_q)

        # The default pyramidal friction cone does not suit low friction: it
        # scales the softness of a contact with the square of the friction.
        self.solver = newton.solvers.SolverMuJoCo(self.model, nconmax=200, njmax=200, cone="elliptic")

        self.force_sensor = SensorContact(self.model, sensing_bodies=[tool_body])
        self.collision_pipeline = newton.CollisionPipeline(
            self.model, rigid_contact_max=self.solver.get_max_contact_count(), soft_contact_max=0
        )
        self.contacts = self.collision_pipeline.contacts()
        self.solver_observables = self.solver.observables(
            contacts=self.contacts, kinds=self.force_sensor.solver_observable_kinds
        )

        body_pose_world = wp.transform(*self.state_0.body_q.numpy()[tool_body].tolist())
        self._start_pose_world = body_pose_world * self._tool_site_transform

        # ---- Admittance controller -------------------------------------------
        # Stiffness and mass are fixed per axis; damping is live, rewritten
        # every step by _schedule_press_damping_kernel. Zero stiffness on z
        # plus a reference wrench makes z a force-tracking axis.
        self.admittance = ControllerAdmittance(
            controlled_robot_count=1,
            virtual_stiffness=wp.spatial_vector(
                LATERAL_STIFFNESS,
                LATERAL_STIFFNESS,
                0.0,
                ROTATION_STIFFNESS,
                ROTATION_STIFFNESS,
                ROTATION_STIFFNESS,
            ),
            virtual_damping=None,
            virtual_mass=wp.spatial_vector(
                TRANSLATION_MASS, TRANSLATION_MASS, TRANSLATION_MASS, ROTATION_MASS, ROTATION_MASS, ROTATION_MASS
            ),
            use_reference_wrench=True,
        )
        self._admittance_input = self.admittance.input()
        self._admittance_output = self.admittance.output()
        # Advance the admittance state in place.
        self._admittance_output.displacement_operational = self._admittance_input.displacement_operational
        self._admittance_output.displacement_twist_operational = self._admittance_input.displacement_twist_operational

        # ---- Differential IK controller --------------------------------------
        self.ik = ControllerDifferentialIK(
            self.model,
            joints=arm_joints,
            tool_sites="tool_site",
            # A full Gauss-Newton step toward the compliant pose each step:
            # joint_q_target = joint_q + bandwidth * dt * J⁺ · error.
            bandwidth=1.0 / self.sim_dt,
            damping=0.05,
            use_null_space_posture_control=True,
            null_space_stiffness=2.0,
            null_space_damping=0.05,
        )
        self._ik_input = self.ik.input()
        self._ik_output = self.ik.output()
        self._ik_input.q_des_null.assign(np.array(FRANKA_READY_POSE, dtype=np.float32))
        # The composition: the IK tracks the admittance's compliant pose
        # directly, reading the very array the admittance writes.
        self._ik_input.desired_tool_pose_world = self._admittance_output.compliant_tool_pose_world
        self._ik_output.joint_q_target = self.control.joint_target_q[self.ik.q_start]
        # Position mode ignores velocity targets, so the IK's own velocity
        # output goes to a scratch buffer.
        self._ik_output.joint_qd_target = wp.zeros(self.ik.total_controlled_dofs, dtype=wp.float32)

        # ---- GUI-driven parameters ---------------------------------------------
        self.press_force = DEFAULT_PRESS_FORCE
        self.free_damping = DEFAULT_FREE_DAMPING
        self.contact_damping = DEFAULT_CONTACT_DAMPING
        self._frame_time_buf = wp.zeros(1, dtype=wp.float32)
        self._free_damping_buf = wp.array([self.free_damping], dtype=wp.float32)
        self._contact_damping_buf = wp.array([self.contact_damping], dtype=wp.float32)
        self._press_force_buf = wp.zeros((1, self.sim_substeps), dtype=wp.float32)
        self.measured_press_force = 0.0
        # Per frame, filled by test_post_step(): (time, reference press force,
        # tool x, tool z, then the measured press force at each substep).
        self._test_log = []

        self._line_starts = wp.zeros(2, dtype=wp.vec3)
        self._line_ends = wp.zeros(2, dtype=wp.vec3)

        self._graph = None
        if self.device.is_cuda and self.admittance.is_graphable() and self.ik.is_graphable():
            with wp.ScopedCapture() as capture:
                self._gpu_step()
            self._graph = capture.graph

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.35, -1.2, 0.85), pitch=-20.0, yaw=90.0)

    @staticmethod
    def _add_franka(builder, urdf_path):
        """Load the Franka at the origin in its ready pose, and add its pressing-tool ball and site.

        Returns:
            Tuple of (arm joint indices, fr3_hand_tcp body index, tool site's
            body-local transform).
        """
        joint_count_before = builder.joint_count
        body_count_before = builder.body_count
        shape_count_before = builder.shape_count
        builder.add_urdf(urdf_path, xform=wp.transform_identity(), floating=False)

        # Only the ball added below touches anything, so leave out the robot's
        # own collision shapes. Each further pair of shape types that can
        # collide needs another large solver kernel, and together these would
        # more than double the time a first run on a GPU spends compiling.
        for shape in range(shape_count_before, builder.shape_count):
            builder.shape_flags[shape] &= ~newton.ShapeFlags.COLLIDE_SHAPES

        # fr3_joint1..7 follow the URDF's two fixed base/mount joints.
        arm_joints = [joint_count_before + 2 + i for i in range(FRANKA_ARM_DOFS)]
        for coord, angle in enumerate(FRANKA_READY_POSE):
            builder.joint_q[coord] = angle

        # Body 11 this URDF adds is fr3_hand_tcp, whose local +Z points away
        # from the fingers.
        tool_body = body_count_before + 11
        tool_site_transform = wp.transform(wp.vec3(0.0, 0.0, TOOL_BALL_OFFSET), wp.quat_identity())
        builder.add_shape_sphere(tool_body, xform=tool_site_transform, radius=TOOL_BALL_RADIUS, cfg=TOOL_SURFACE_CFG)
        builder.add_site(tool_body, xform=tool_site_transform, label="tool_site")
        return arm_joints, tool_body, tool_site_transform

    def _gpu_step(self):
        """Sense, control, and simulate for one frame, all on the GPU. Safe to graph-capture."""
        for substep in range(self.sim_substeps):
            # Moving the reference every substep, not once per frame, avoids
            # jerking the arm, which the press force would show.
            wp.launch(
                _sweep_reference_kernel,
                dim=1,
                inputs=[self._frame_time_buf, substep * self.sim_dt, self._start_pose_world],
                outputs=[self._admittance_input.reference_tool_pose_operational],
            )
            # The contacts belong to the state that the last solver step
            # started from, which is state_1 since the swap.
            self.force_sensor.update(self.state_1, self.contacts, observables=self.solver_observables)
            wp.launch(
                _measure_wrench_kernel,
                dim=1,
                inputs=[self.force_sensor.total_force, substep],
                outputs=[self._admittance_input.measured_wrench_world, self._press_force_buf],
            )
            wp.launch(
                _schedule_press_damping_kernel,
                dim=1,
                inputs=[
                    self._admittance_input.measured_wrench_world,
                    self._free_damping_buf,
                    self._contact_damping_buf,
                    LATERAL_DAMPING,
                    ROTATION_DAMPING,
                    CONTACT_FORCE_THRESHOLD,
                ],
                outputs=[self._admittance_input.virtual_damping],
            )
            self.admittance.step(inputs=self._admittance_input, outputs=self._admittance_output, dt=self.sim_dt)
            # state_0 and state_1 swap every substep, so rebind the IK's
            # state ports to whichever currently holds the latest state; a
            # graph capture records each launch with the arrays bound then.
            self._ik_input.joint_q = self.state_0.joint_q
            self._ik_input.joint_qd = self.state_0.joint_qd
            self.ik.step(inputs=self._ik_input, outputs=self._ik_output, dt=self.sim_dt)

            self.state_0.clear_forces()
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
        self._frame_time_buf.fill_(self.sim_time)
        self._admittance_input.reference_wrench_operational.fill_(
            wp.spatial_vector(0.0, 0.0, -self.press_force, 0.0, 0.0, 0.0)
        )
        self._free_damping_buf.fill_(self.free_damping)
        self._contact_damping_buf.fill_(self.contact_damping)

        if self._graph:
            wp.capture_launch(self._graph)
        else:
            self._gpu_step()

        self.sim_time += self.frame_dt
        self.measured_press_force = float(self._press_force_buf.numpy()[0, -1])

    def gui(self, ui):
        _, self.press_force = ui.slider_float("press force [N]", self.press_force, 0.0, PRESS_FORCE_MAX)
        _, self.free_damping = ui.slider_float("free-space z damping [N·s/m]", self.free_damping, 50.0, 1000.0)
        _, self.contact_damping = ui.slider_float("contact z damping [N·s/m]", self.contact_damping, 10.0, 1000.0)
        ui.text(f"measured press force: {self.measured_press_force:.1f} N   (reference {self.press_force:.1f} N)")

    def render(self):
        # The straight path of the reference, and from it the displacement to
        # the compliant pose.
        sweep_start = np.array(wp.transform_get_translation(self._start_pose_world))
        sweep_end = sweep_start + np.array([SWEEP_LENGTH, 0.0, 0.0])
        reference = self._admittance_input.reference_tool_pose_operational.numpy()[0, :3]
        compliant = self._admittance_output.compliant_tool_pose_world.numpy()[0, :3]
        self._line_starts.assign(np.array([sweep_start, reference]))
        self._line_ends.assign(np.array([sweep_end, compliant]))

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_lines("/admittance_displacement", self._line_starts, self._line_ends, (1.0, 0.6, 0.0))
        self.viewer.end_frame()

    def test_post_step(self):
        """Log the press force at every physics step of the frame, and the tool's position after it."""
        tool_pose = wp.transform(*self.state_0.body_q.numpy()[self._tool_body].tolist()) * self._tool_site_transform
        tool_x, _, tool_z = wp.transform_get_translation(tool_pose)
        self._test_log.append((self.sim_time, self.press_force, tool_x, tool_z, *self._press_force_buf.numpy()[0]))

    def test_final(self):
        """Verify the tool touched down softly, then held the press force over the table and both bumps."""
        joint_q = self.state_0.joint_q.numpy()
        assert np.all(np.isfinite(joint_q)), f"joint_q has NaN/Inf: {joint_q}"

        # The logged force is unfiltered and covers every physics step, so a
        # tool that hops across the surface fails these checks even if its
        # mean force is right.
        log = np.array(self._test_log)
        peak_force = np.max(log[:, 4:])
        assert peak_force < 3.0 * self.press_force, f"press force peaked at {peak_force:.1f} N"

        # Skip the approach; check the sweep that follows.
        log = log[log[:, 0] > 2.5]
        assert log.shape[0] > 0, "the example must run for more than 2.5 s of simulated time to be tested"
        reference_force, tool_x, tool_z = log[:, 1:4].T
        force = log[:, 4:]
        rms_force_error = np.sqrt(np.mean((force - reference_force[:, None]) ** 2))
        assert rms_force_error < 2.5, f"RMS press force error is {rms_force_error:.2f} N"
        in_contact = np.mean(force > 0.0)
        assert in_contact > 0.99, f"the tool was in contact for only {100.0 * in_contact:.1f}% of the sweep"

        # The tool rides on the surface -- table and bumps alike -- rather
        # than hovering at the reference height or digging in.
        surface_error = tool_z - np.array([tool_center_height_on_surface(x) for x in tool_x])
        assert np.max(np.abs(surface_error)) < 0.001, f"tool left the surface by {np.max(np.abs(surface_error)):.4f} m"
        for bump_x, _, _ in BUMPS:
            assert np.min(tool_x) < bump_x < np.max(tool_x), f"the sweep did not cross the bump at x = {bump_x} m"


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
