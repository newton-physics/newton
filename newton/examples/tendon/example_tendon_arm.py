# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Example Tendon Arm

Two pairs of tendons drive a two-joint arm around a peg and into a sprung pad.
The elbow tendons pass through pinholes on the shoulder axis so rotating the
shoulder alone does not change their length. The viewer plots the tension at
each tendon's link attachment alongside the pad's contact force. The reach
and press repeat every 10 seconds while the tendons stay preloaded.

Success criteria:
- The arm clears the peg and presses the pad gently, then more firmly.
- The pad load agrees with its spring deflection at both steady presses.
- The arm returns to its initial pose at the end of a full 10-second cycle.

Runs:
- `python -m newton.examples tendon_arm`
"""

from itertools import pairwise

import numpy as np
import warp as wp

import newton
import newton.examples


class Example:
    fps, substeps = 60, 4
    cycle_seconds = 10
    L, tip, z = 0.12, 0.094, 0.044
    names = ("Shoulder +", "Shoulder -", "Elbow +", "Elbow -")
    colors = ((1.0, 0.47, 0.12), (0.91, 0.21, 0.36), (0.07, 0.82, 0.71), (0.37, 0.56, 1.0))
    metal = (0.26, 0.34, 0.42)
    silver = (0.72, 0.79, 0.83)
    actuator_x = -0.145
    shoulder_anchor_y, elbow_anchor_y = 0.034, 0.025
    crossbar_top, slider_top = 0.008, 0.010
    anchor_radius = 0.003
    route_heights = (0.014, 0.014, 0.016, 0.020)

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame = 0
        self.model, drive_joints = self._build_model()

        self.solver = newton.solvers.SolverVBD(self.model, iterations=8)
        self.state, self.next = self.model.state(), self.model.state()
        self.control = self.model.control()
        target_starts = self.model.joint_target_q_start.numpy()
        self.targets = [
            self.control.joint_target_q[int(start) : int(start) + 1] for start in target_starts[drive_joints]
        ]
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()

        # Allocate the plot buffers once: one tension per tendon segment and one force per rigid contact.
        # Only the contact forces need the pipeline's contacts buffer.
        kinds = self.solver.ObservableKind
        self.obs = self.solver.observables({kinds.TENDON_SEGMENT_TENSION, kinds.CONTACT_F}, contacts=self.contacts)
        # Each route runs from slider to arm. Its link-side segment is just before its end offset.
        self.link_segments = self.model.tendon_segment_start.numpy()[1:] - 1

        self._setup_viewer()
        self.graph = None
        if self.model.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture(device=self.model.device) as cap:
                self.simulate()
            self.graph = cap.graph

    def simulate(self):
        for sub in range(self.substeps):
            self.state.clear_forces()
            self.viewer.apply_forces(self.state)
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(
                self.state,
                self.next,
                self.control,
                self.contacts,
                1 / (self.fps * self.substeps),
                # The plots sample once per frame, so only the last substep needs to write the buffers.
                observables=self.obs if sub == self.substeps - 1 else None,
            )
            self.state, self.next = self.next, self.state

    @staticmethod
    def ramp(t, a, b):
        u = np.clip((t - a) / (b - a), 0, 1)
        return u * u * (3 - 2 * u)

    def desired(self, t):
        def r(a, b):
            return self.ramp(t, a, b)

        shoulder = 45 * (r(2.4, 4.1) - r(6.7, 8.1)) + 14 * (r(4.8, 5.8) - r(6.2, 6.7))
        elbow = 68 * (r(0.6, 1.9) - r(8.25, 9.5))
        return shoulder, elbow

    def commands(self, t):
        # Inverse geometry for the four slider targets. Nothing commands a hinge angle.
        shoulder, elbow = np.radians(self.desired(t % self.cycle_seconds))
        # Take up slack only at startup; releasing the preload would jerk the sliders at each wrap.
        preload = 0.0015 * self.ramp(t, 0, 0.5)

        def rot(a):
            return np.array(((np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))))

        pulls = []
        for i, (sy, end) in enumerate(self.routes):
            if i < 2:
                tip = rot(shoulder) @ end
                total = np.hypot(end[0] - self.actuator_x, end[1] - sy) + preload
                slide = self.actuator_x - tip[0] + np.sqrt(total**2 - (tip[1] - sy) ** 2)
            else:
                # From the shoulder pivot to an anchor on the elbow crossbar.
                hinge = np.array((self.L, 0.0))
                first = (
                    np.hypot(self.actuator_x, sy)
                    + preload
                    + np.linalg.norm(hinge + end)
                    - np.linalg.norm(hinge + rot(elbow) @ end)
                )
                slide = self.actuator_x + np.sqrt(first**2 - sy**2)
            pulls.append(slide)
        return pulls

    def step(self):
        self.frame += 1
        t = self.frame / self.fps
        for target, command in zip(self.targets, self.commands(t), strict=True):
            target.fill_(float(command))
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)

        # Read the device buffers on the CPU for plotting, outside CUDA graph capture.
        self.tensions = self.obs.tendon_segment_tension.numpy()[self.link_segments]
        n = int(self.contacts.rigid_contact_count.numpy()[0])
        s0 = self.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = self.contacts.rigid_contact_shape1.numpy()[:n]
        f = self.obs.contact_f.numpy()[:n, :3]  # Newton reports force on shape 0
        a, b = s0 == self.pad, s1 == self.pad
        self.load = float(f[b, 0].sum() - f[a, 0].sum())  # the tip pushes the pad toward negative world X
        self.wrong_pad = bool(np.any(s1[a] != self.probe) or np.any(s0[b] != self.probe))
        self.peg_load = float(np.linalg.norm(f[s0 == self.peg].sum(axis=0) - f[s1 == self.peg].sum(axis=0)))
        for name, tension in zip(self.names, self.tensions, strict=True):
            self.viewer.log_scalar(f"{name} tendon tension at link [N]", tension, clear=self.frame == 1)
        self.viewer.log_scalar("Pad normal force [N]", self.load, clear=self.frame == 1)

    def render(self):
        self.viewer.begin_frame(self.frame / self.fps)
        self.viewer.log_state(self.state)
        # The arm only uses anchors and pinholes, so straight lines join their centers.
        wp.launch(
            guide_positions,
            dim=self.model.tendon_guide_count,
            inputs=[self.state.body_q, self.model.tendon_guide_body, self.model.tendon_guide_offset],
            outputs=[self.points],
            device=self.model.device,
        )
        for name, color, (start, end) in zip(self.names, self.colors, self.guide_ranges, strict=True):
            self.viewer.log_lines(
                name,
                self.points[int(start) : int(end) - 1],
                self.points[int(start) + 1 : int(end)],
                colors=color,
                width=0.0016,
            )
        self.viewer.end_frame()

    def test_post_step(self):
        t = (self.frame / self.fps) % self.cycle_seconds
        assert np.isfinite(self.tensions).all() and (self.tensions >= 0.0).all()
        assert self.peg_load < 0.03 and not self.wrong_pad
        if 4.43 <= t <= 4.76 or 5.94 <= t <= 6.19:
            pad_x = self.state.body_q.numpy()[self.pad_body, 0]
            spring_load = self.pad_stiffness * (self.pad_x - pad_x)
            assert self.load > 0.2 and abs(self.load - spring_load) < 0.08
            if t < 5:
                self.light_press = self.load
            else:
                assert self.load > 1.5 * self.light_press

    def test_final(self):
        if self.frame > 0 and self.frame % (self.fps * self.cycle_seconds) == 0:
            body_q = self.state.body_q.numpy()
            for body in self.moving:
                direction = wp.quat_rotate(wp.quat(*body_q[body, 3:]), wp.vec3(1, 0, 0))
                assert abs(np.degrees(np.arctan2(direction[1], direction[0]))) < 1.0

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=Example.fps * Example.cycle_seconds)
        return parser

    def _build_model(self):
        builder = newton.ModelBuilder()
        visual = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        collider = builder.ShapeConfig(density=0, mu=0.20, ke=4500.0, kd=4.0, gap=0.0001)

        self._add_base_peg_and_pad(builder, visual, collider)
        self._add_arm(builder, visual, collider)
        drive_joints = self._add_tendon_drives(builder, visual)
        builder.color()
        return builder.finalize(), drive_joints

    def _add_base_peg_and_pad(self, builder, visual, collider):
        z = self.z
        _add_box(builder, -1, (-0.090, 0, z - 0.016), (0.110, 0.014, 0.008), self.metal, visual)
        _add_box(builder, -1, (self.actuator_x, 0, z - 0.018), (0.050, 0.049, 0.006), self.metal, visual)
        _add_disc(builder, -1, (0, 0, z - 0.012), 0.014, 0.006, self.silver, visual)

        peg_angle = np.radians(38.0)
        peg_center = (0.201 * np.cos(peg_angle), 0.201 * np.sin(peg_angle), z)
        self.peg = _add_disc(builder, -1, peg_center, 0.011, 0.013, (0.85, 0.29, 0.15), collider)

        self.pad_x, self.pad_stiffness = 0.046, 450.0
        pad_pose = wp.transform(p=(self.pad_x, 0.169, z))
        self.pad_body = builder.add_link(
            xform=pad_pose, mass=0.055, inertia=wp.diag(wp.vec3(2e-5)), lock_inertia=True, label="load_cell"
        )
        spring = builder.add_joint_prismatic(
            -1,
            self.pad_body,
            parent_xform=pad_pose,
            axis=(-1, 0, 0),
            target_ke=self.pad_stiffness,
            target_kd=6.0,
            label="pad_return_spring",
        )
        builder.add_articulation([spring])
        self.pad = _add_box(builder, self.pad_body, (0, 0, 0), (0.006, 0.026, 0.012), (0.72, 0.74, 0.25), collider)
        _add_box(builder, -1, (0.024, 0.169, z - 0.004), (0.007, 0.022, 0.009), self.metal, visual)
        _add_box(builder, -1, (0.035, 0.169, z - 0.005), (0.010, 0.005, 0.003), self.silver, visual)

    def _add_arm(self, builder, visual, collider):
        self.moving = []
        joints = []
        for k, (length, mass) in enumerate(((self.L, 0.082), (self.tip, 0.044))):
            pos = (0 if k == 0 else self.L, 0, self.z)
            inertia = mass * length**2 / 12
            body = builder.add_link(
                xform=wp.transform(p=pos),
                com=(length / 2, 0, 0),
                mass=mass,
                inertia=wp.diag(wp.vec3(mass * 0.008**2 / 2, inertia, inertia)),
                lock_inertia=True,
                label=("upper_arm", "forearm")[k],
            )
            joint = builder.add_joint_revolute(
                -1 if k == 0 else self.moving[0],
                body,
                parent_xform=wp.transform(p=pos if k == 0 else (self.L, 0, 0)),
                axis=(0, 0, 1),
                target_ke=0.0,
                target_kd=0.004,
                label=("shoulder", "elbow")[k],
            )
            self.moving.append(body)
            joints.append(joint)
            builder.add_shape_capsule(
                body,
                xform=wp.transform(p=(length / 2, 0, 0), q=wp.quat_from_axis_angle(wp.vec3(0, 1, 0), wp.pi / 2)),
                radius=0.0065,
                half_height=length / 2 - 0.0065,
                color=(0.30, 0.53, 0.61) if k == 0 else (0.41, 0.62, 0.69),
                cfg=collider,
            )
            _add_disc(builder, body, (0, 0, 0.002), 0.013, 0.008, self.metal, visual)
            _add_disc(builder, body, (0, 0, 0.010), 0.005, 0.0018, self.silver, visual)
        builder.add_articulation(joints)

        upper_arm, forearm = self.moving
        self.probe = builder.add_shape_sphere(
            forearm, xform=wp.transform(p=(self.tip, 0, 0)), radius=0.009, color=(0.93, 0.90, 0.73), cfg=collider
        )
        for body, x, anchor_y in ((upper_arm, 0.008, self.shoulder_anchor_y), (forearm, 0.0, self.elbow_anchor_y)):
            _add_box(
                builder,
                body,
                (x, 0, self.crossbar_top - 0.003),
                (0.004, anchor_y + self.anchor_radius, 0.003),
                self.metal,
                visual,
            )

    def _add_tendon_drives(self, builder, visual):
        upper_arm, forearm = self.moving
        drive_joints = []
        self.routes = []
        route_compliance = 0.00048
        # Both elbow pinholes lie on one stationary post along the shoulder axis.
        self._add_peg_stem(builder, -1, (0, 0), self.z + 0.010, self.z + max(self.route_heights), visual)
        for i, (name, color) in enumerate(zip(self.names, self.colors, strict=True)):
            sign = 1 if i % 2 == 0 else -1
            elbow = i >= 2
            slider_y = sign * (0.013 if elbow else self.shoulder_anchor_y)
            slider, joint = self._add_slider(builder, name, color, slider_y, visual)
            drive_joints.append(joint)

            height = self.route_heights[i]
            # Both segments of an elbow tendon act in series.
            compliance = route_compliance / 2 if elbow else route_compliance
            start = (0, 0, height)
            guides = [newton.TendonGuide(body=slider, offset=start)]
            self._add_anchor_peg(builder, slider, start, self.slider_top, color, visual)
            if elbow:
                pinhole = (0, 0, self.z + height)
                guides.append(
                    newton.TendonGuide(
                        body=-1,
                        guide_type=newton.TendonGuideType.PINHOLE,
                        offset=pinhole,
                        compliance=compliance,
                    )
                )
                _add_disc(builder, -1, pinhole, self.anchor_radius, 0.0015, color, visual)
                end_body, end = forearm, (0.0, sign * self.elbow_anchor_y, height)
            else:
                end_body, end = upper_arm, (0.008, sign * self.shoulder_anchor_y, height)
            guides.append(newton.TendonGuide(body=end_body, offset=end, compliance=compliance))
            self._add_anchor_peg(builder, end_body, end, self.crossbar_top, color, visual)
            builder.add_tendon(guides, label=name)
            self.routes.append((slider_y, np.array(end[:2])))
        return drive_joints

    def _add_anchor_peg(self, builder, body, anchor, mount_top, color, visual):
        self._add_peg_stem(builder, body, anchor[:2], mount_top, anchor[2], visual)
        _add_disc(builder, body, anchor, self.anchor_radius, 0.002, color, visual)

    def _add_peg_stem(self, builder, body, xy, bottom, top, visual):
        _add_disc(builder, body, (*xy, (bottom + top) / 2), 0.002, (top - bottom) / 2, self.silver, visual)

    def _add_slider(self, builder, name, color, y, visual):
        pose = wp.transform(p=(self.actuator_x, y, self.z))
        body = builder.add_link(
            xform=pose, mass=0.065, inertia=wp.diag(wp.vec3(1e-5)), lock_inertia=True, label=name + "_slider"
        )
        joint = builder.add_joint_prismatic(
            -1, body, parent_xform=pose, axis=(-1, 0, 0), target_ke=15000.0, target_kd=58.0
        )
        builder.add_articulation([joint])
        _add_box(builder, -1, (self.actuator_x, y, self.z - 0.007), (0.046, 0.0028, 0.003), self.silver, visual)
        _add_box(builder, body, (0, 0, self.slider_top - 0.007), (0.006, 0.004, 0.007), color, visual)
        return body, joint

    def _setup_viewer(self):
        starts = self.model.tendon_start.numpy()
        self.guide_ranges = list(pairwise(starts))
        self.points = wp.empty(self.model.tendon_guide_count, dtype=wp.vec3, device=self.model.device)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.011, 0.014, 0.72), pitch=-85.0, yaw=90.0)
        gui = getattr(self.viewer, "gui", None)
        if gui is not None and gui.workspace is not None:
            gui.workspace.hide_properties_by_default(self.model)  # Leave room for the tension plots.


def _add_box(builder, body, center, half_extents, color, cfg):
    hx, hy, hz = half_extents
    return builder.add_shape_box(body, xform=wp.transform(p=center), hx=hx, hy=hy, hz=hz, color=color, cfg=cfg)


def _add_disc(builder, body, center, radius, half_height, color, cfg):
    return builder.add_shape_cylinder(
        body, xform=wp.transform(p=center), radius=radius, half_height=half_height, color=color, cfg=cfg
    )


@wp.kernel
def guide_positions(
    body_q: wp.array[wp.transform],
    body: wp.array[int],
    offset: wp.array[wp.vec3],
    position: wp.array[wp.vec3],
):
    g = wp.tid()
    p = offset[g]
    if body[g] >= 0:
        p = wp.transform_point(body_q[body[g]], p)
    position[g] = p


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
