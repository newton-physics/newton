# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable Viscoelastic Release Validation

Watch the free tips when the three cables are released together under gravity.
Does the blue tip fall farther than the stiff purple tip, but less than the soft
gold tip? The viewer plots all three measured drops on one scale and keeps the
first 0.2 s visible after the cables rebound. Only the material differs:

- Gold: elastic at the equilibrium stiffness k.
- Blue: the same k plus relaxing branches with the requested ratios and times.
- Purple: elastic at the instantaneous stiffness k * (1 + sum(active ratios)).

Success criteria:
- The three tip holds release, the cable states stay finite and the gold tip
  falls below its initial height.

Runs:
- `python -m newton.examples cable_viscoelastic_release`
  - The largest tip drop in the first 0.2 s after release is greatest for gold,
    intermediate for blue and smallest for purple. Both gaps exceed 5 mm and
    purple drops more than 10 mm.
- `python -m newton.examples cable_viscoelastic_release --viewer null --test`
  - The same reference criteria, checked without a window.
- `python -m newton.examples cable_viscoelastic_release --no-visco`
  - The three tips move together: their drops stay within 0.5 mm of each other.
- `python -m newton.examples cable_viscoelastic_release --visco-tau 1e-8 1e-8 --viewer null --test`
  - With both relaxation times much shorter than a substep, blue's peak drop
    agrees with gold's to within 0.5 mm.
- `python -m newton.examples cable_viscoelastic_release --visco-ratio 3 --visco-tau 0.5 --viewer null --test`
  - The backward-Euler bend-history update matches the bend of the accepted pose.
"""

import logging
import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.vbd._viewer import set_viewer_camera

logger = logging.getLogger(__name__)


class Example:
    """Compare the tip motion of a relaxing cable and its two elastic controls."""

    DROP_WINDOW = 0.2  # seconds after release
    CASE_NAMES = ("Equilibrium elastic (gold)", "Relaxing (blue)", "Instantaneous elastic (purple)")
    CASE_COLORS = ((0.95, 0.64, 0.16), (0.22, 0.68, 0.95), (0.70, 0.36, 0.90))

    def __init__(self, viewer, args):
        if args.segments < 2:
            raise ValueError("--segments must be at least 2 to create a rod joint.")
        if args.iterations < 1 or args.substeps < 1:
            raise ValueError("--iterations and --substeps must both be positive.")
        self.viewer = viewer
        self.args = args

        self.fps = 200
        self.frame_dt = 1.0 / self.fps
        self.frame = 0
        self.sim_time = 0.0
        self.sim_substeps = args.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # Round up between substeps, allowing for rounding in both the time and the step size.
        release_steps = args.release_time / self.sim_dt
        self.release_step = max(0, math.ceil(release_steps - 2 * math.ulp(release_steps)))
        self.release_time = self.release_step * self.sim_dt

        # Illustrative cable geometry and mass distribution.
        self.cable_length = 0.4
        self.cable_radius = 0.0032
        self.linear_density = 0.01714
        self.num_segments = args.segments
        self.segment_length = self.cable_length / self.num_segments

        if len(args.visco_ratio) != len(args.visco_tau) or len(args.visco_tau) > 4:
            raise ValueError("--visco-ratio and --visco-tau need the same number of values, at most 4.")
        ratios, times = np.zeros(4), np.zeros(4)
        if not args.no_visco:
            ratios[: len(args.visco_ratio)] = args.visco_ratio
            times[: len(args.visco_tau)] = args.visco_tau
        k = args.bend_rigidity / self.segment_length
        self.bend_branches = np.flatnonzero((k > 0.0) & (ratios > 0.0) & (times > 0.0))
        k_instant = k * (1.0 + ratios[self.bend_branches].sum())

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        material = None
        if not args.no_visco:
            newton.solvers.SolverVBD.register_custom_attributes(builder)
            material = builder.add_rod_material(
                custom_attributes={
                    "vbd:rod_material_relaxation_time": times,
                    "vbd:rod_material_bend_relaxation_ratio": ratios,
                    "vbd:rod_material_twist_relaxation_ratio": ratios,
                }
            )
        gold = self._add_cable(builder, "equilibrium", -0.10, wp.vec3(*self.CASE_COLORS[0]), k)
        blue = self._add_cable(builder, "relaxing", 0.0, wp.vec3(*self.CASE_COLORS[1]), k, material=material)
        purple = self._add_cable(builder, "instantaneous", 0.10, wp.vec3(*self.CASE_COLORS[2]), k_instant)
        cables = (gold, blue, purple)
        self.tip_bodies = [bodies[-1] for bodies, _, _ in cables]
        self.rod_bodies = [bodies for bodies, _, _ in cables]
        self.rod_joints = blue[1]
        self.hold_joints = [hold for _, _, hold in cables]

        builder.color(balance_colors=False)
        self.model = builder.finalize(device=args.device)
        self.solver = newton.solvers.SolverVBD(self.model, iterations=args.iterations)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        tips = self._tip_positions()
        self.initial_tip_z = tips[:, 2]
        # A stationary line joins the initial tips so their drop remains visible after release.
        self.tip_height_line = wp.array(tips[[0, -1]], dtype=wp.vec3, device=self.model.device)
        self.tip_drop = np.zeros(3)
        self.peak_drop = np.zeros(3)
        self.max_spread = 0.0
        self.plot_samples = [(0.0, self.tip_drop)] if self.release_step == 0 else []
        # The dynamic ordering and margins are calibrated for the reference setup.
        parser = self.create_parser()
        reference_setup = not args.no_visco and all(
            getattr(args, key) == parser.get_default(key)
            for key in (
                "visco_ratio",
                "bend_rigidity",
                "bend_damping",
                "segments",
                "substeps",
                "iterations",
            )
        )
        self.reference_case = reference_setup and args.visco_tau == parser.get_default("visco_tau")
        self.fast_limit_case = reference_setup and 0.0 < max(args.visco_tau) <= 1.0e-4 * self.sim_dt

        self.viewer.set_model(self.model)
        self.has_plot_window = bool(getattr(getattr(viewer, "ui", None), "is_available", False))
        if hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(self._draw_validation, position="free")
        set_viewer_camera(
            self.viewer,
            pos=wp.vec3(0.35, -0.90, 1.13),
            target=wp.vec3(0.0, 0.0, 0.52),
            fov=34.0,
        )
        self.capture()

    def _add_cable(self, builder, label, y, color, bend_stiffness, *, material=None):
        cable_cfg = builder.default_shape_cfg.copy()
        cable_cfg.has_shape_collision = False

        # The held cable is nearly horizontal and raised slightly at the free end.
        held_angle = math.radians(8.0)
        start = wp.vec3(-0.2, y, 0.65)
        direction = wp.vec3(math.cos(held_angle), 0.0, math.sin(held_angle))
        rod = newton.Rod.create_straight(
            start=start,
            direction=direction,
            length=self.cable_length,
            segment_count=self.num_segments,
            radius=self.cable_radius,
            twist_total=0.0,
        )

        points, quaternions = rod.points, rod.quaternions
        rod_bodies, rod_joints = builder.add_rod(
            rod=rod,
            rod_material_id=material,
            cfg=cable_cfg,
            total_mass=self.linear_density * self.cable_length,
            stretch_stiffness=200.0 / self.segment_length,
            bend_stiffness=bend_stiffness,
            bend_damping=self.args.bend_damping / self.segment_length,
            wrap_in_articulation=False,
            color=color,
            label=label,
        )

        # A visible kinematic clamp fixes the cable's first endpoint and frame.
        clamp = builder.add_link(xform=wp.transform(start, quaternions[0]), is_kinematic=True, label=f"{label}_anchor")
        clamp_cfg = builder.default_shape_cfg.copy()
        clamp_cfg.density = 0.0
        clamp_cfg.has_shape_collision = False
        builder.add_shape_box(
            clamp,
            xform=wp.transform(wp.vec3(0.0, 0.0, -0.012), wp.quat_identity()),
            hx=0.012,
            hy=0.012,
            hz=0.018,
            cfg=clamp_cfg,
            color=color,
        )
        endpoint_local_start = wp.vec3(0.0, 0.0, -0.5 * self.segment_length)
        clamp_joint = builder.add_joint_fixed(
            parent=clamp,
            child=rod_bodies[0],
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform(endpoint_local_start, wp.quat_identity()),
            label=f"{label}_clamp",
        )
        builder.add_articulation([*rod_joints, clamp_joint])

        # The temporary world joint holds the free endpoint until release.
        endpoint_local_end = wp.vec3(0.0, 0.0, 0.5 * self.segment_length)
        hold = builder.add_joint_ball(
            parent=-1,
            child=rod_bodies[-1],
            parent_xform=wp.transform(points[-1], quaternions[-1]),
            child_xform=wp.transform(endpoint_local_end, wp.quat_identity()),
            label=f"{label}_tip_hold",
        )

        return rod_bodies, rod_joints, hold

    def _tip_positions(self):
        """Return the world positions of the free endpoints, half a segment beyond each body origin."""
        poses = self.state_0.body_q.numpy()[self.tip_bodies]
        tip = wp.vec3(0.0, 0.0, 0.5 * self.segment_length)
        return np.array([wp.transform_point(wp.transform(*pose), tip) for pose in poses])

    def capture(self):
        if self.solver.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self, release_substep=None):
        for substep in range(self.sim_substeps):
            if substep == release_substep:
                enabled = self.model.joint_enabled.numpy().copy()
                enabled[self.hold_joints] = False
                self.model.joint_enabled.assign(enabled)
                self.solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            # A captured frame must end in its starting buffers, including material history.
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        release_substep = self.release_step - self.frame * self.sim_substeps
        if 0 <= release_substep < self.sim_substeps:
            # Release and refresh the three joints once, outside CUDA graph capture.
            self.simulate(release_substep)
        elif self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.frame += 1
        self.sim_time = self.frame * self.frame_dt
        self.tip_drop = self.initial_tip_z - self._tip_positions()[:, 2]
        if not np.isfinite(self.tip_drop).all():
            self.max_spread = math.inf
            return
        self.max_spread = max(self.max_spread, float(np.ptp(self.tip_drop)))
        elapsed = self.sim_time - self.release_time
        if 0.0 <= elapsed <= self.DROP_WINDOW + 1.0e-9:
            self.plot_samples.append((elapsed, self.tip_drop))
            if elapsed > 0.0:
                self.peak_drop = np.maximum(self.peak_drop, self.tip_drop)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_lines(
            "initial_tip_height", self.tip_height_line[:1], self.tip_height_line[1:], (0.55, 0.58, 0.62), width=0.0006
        )
        if not self.has_plot_window:
            for name, drop in zip(self.CASE_NAMES, self.tip_drop, strict=True):
                self.viewer.log_scalar(f"{name} tip drop [mm]", 1000.0 * drop)
        self.viewer.end_frame()

    def _motion_check(self):
        """Return the measured result and the criterion for this release experiment."""
        gold, blue, purple = self.peak_drop * 1000.0
        if not math.isfinite(self.max_spread) or (
            self.sim_time - self.release_time >= self.DROP_WINDOW - 1.0e-9 and gold <= 0.0
        ):
            return False, "Expected finite tip drops and a downward gold tip."
        if self.reference_case:
            gap = min(gold - blue, blue - purple)
            return gap > 5.0 and purple > 10.0, (
                f"Reference motion: smaller gap {gap:.1f} mm (need > 5 mm).\nPurple must also drop more than 10 mm."
            )
        if self.fast_limit_case:
            gap = abs(blue - gold)
            return (
                gap < 0.5,
                f"Fast relaxation: blue should match gold.\nPeak difference: {gap:.2f} mm (need < 0.5 mm).",
            )
        if not self.bend_branches.size:
            spread = self.max_spread * 1000.0
            return (
                spread < 0.5,
                f"All three tips should move together.\nLargest spread: {spread:.2f} mm (need < 0.5 mm).",
            )
        return None, "Custom material: compare the measured peaks."

    def _draw_validation(self, ui):
        """Show a persistent result beside the cables, with a text view for Viser."""
        if self.has_plot_window:
            viewport = ui.get_main_viewport()
            corner = viewport.work_pos + viewport.work_size
            font = ui.get_font_size()
            ui.set_next_window_pos((corner.x - font, corner.y - font), pivot=(1, 1))
            ui.set_next_window_size((min(30 * font, viewport.work_size.x - 2 * font), 0))
            flags = ui.WindowFlags_.no_move | ui.WindowFlags_.no_resize | ui.WindowFlags_.no_saved_settings
            expanded, _ = ui.begin("Cable release | bending under gravity", flags=flags)
            if not expanded:
                ui.end()
                return

        elapsed = self.sim_time - self.release_time
        passed, rule = self._motion_check()
        if elapsed <= 0.0:
            status = f"HELD   |   Release in {-elapsed:.2f} s"
        elif elapsed < self.DROP_WINDOW - 1.0e-9:
            status = f"MEASURING   |   {elapsed * 1000:.0f} of {self.DROP_WINDOW * 1000:.0f} ms"
        elif passed is None:
            status = "MEASURED   |   Custom material"
        else:
            period = "First 200 ms after release" if self.bend_branches.size else "Entire run"
            status = ("PASS" if passed else "FAIL") + "   |   " + period
        if self.has_plot_window and elapsed >= self.DROP_WINDOW - 1.0e-9 and passed is not None:
            ui.text_colored((0.48, 0.88, 0.60, 1.0) if passed else (1.0, 0.48, 0.40, 1.0), status)
        else:
            ui.text(status)
        ui.text("The gray line marks the initial tip height.")
        if self.reference_case:
            ui.text("Blue should fall between soft gold and stiff purple.")
        if self.has_plot_window and np.isfinite(self.peak_drop).all():
            self._draw_drop_plot(ui)
        ui.text("Peak drop in the first 0.20 s")
        for name, color, drop in zip(self.CASE_NAMES, self.CASE_COLORS, self.peak_drop, strict=True):
            row = f"{drop * 1000:5.1f} mm   {name}"
            if self.has_plot_window:
                ui.text_colored((*color, 1.0), row)
            else:
                ui.text(row)
        ui.separator()
        ui.text(rule)
        if self.has_plot_window:
            ui.end()

    def _draw_drop_plot(self, ui):
        """Draw measured tip trajectories on common time and displacement axes, positive down."""
        font = ui.get_font_size()
        origin = ui.get_cursor_screen_pos()
        width = ui.get_content_region_avail().x
        left, right = origin.x + 4 * font, origin.x + width - font
        top, height = origin.y + font, 7 * font
        # Keep the scale fixed for the reference setup and expand for larger custom drops.
        limit_mm = max(250.0, 50.0 * math.ceil(self.peak_drop.max() * 1000.0 / 50.0))
        draw = ui.get_window_draw_list()
        ink = ui.get_color_u32(ui.Col_.text, 0.8)
        grid = ui.get_color_u32(ui.Col_.border)
        for fraction in (0.0, 0.5, 1.0):
            y = top + height * fraction
            draw.add_line((left, y), (right, y), grid)
            draw.add_text((origin.x, y - 0.5 * font), ink, f"{fraction * limit_mm:.0f} mm")
        draw.add_text((left, top + height + 0.4 * font), ink, "0 ms (release)")
        end_label = f"{self.DROP_WINDOW * 1000:.0f} ms"
        draw.add_text((right - ui.calc_text_size(end_label).x, top + height + 0.4 * font), ink, end_label)
        for index, color in enumerate(self.CASE_COLORS):
            points = [
                ui.ImVec2(left + t / self.DROP_WINDOW * (right - left), top + drop[index] * 1000.0 / limit_mm * height)
                for t, drop in self.plot_samples
            ]
            if len(points) > 1:
                draw.add_polyline(points, ui.get_color_u32((*color, 1.0)), thickness=2.0, flags=0)
        ui.dummy((width, 10 * font))

    def test_final(self):
        """Check the reference tip motion or the bend-history update for a custom material."""
        if self.state_0.body_q is None or self.state_0.body_qd is None:
            raise RuntimeError("Body state is not available.")

        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        if not np.all(np.isfinite(body_q)) or not np.all(np.isfinite(body_qd)):
            raise ValueError("Non-finite cable state after release.")

        if self.model.joint_enabled.numpy()[self.hold_joints].any():
            raise ValueError("A temporary tip joint did not release.")
        if self.sim_time - self.release_time < self.DROP_WINDOW - 1.0e-9:
            raise ValueError("Run at least 0.2 s after release to measure the complete tip-drop window.")

        mass = self.model.body_mass.numpy()
        for bodies in self.rod_bodies:
            np.testing.assert_allclose(mass[bodies].sum(), self.linear_density * self.cable_length, rtol=0.02)
        equilibrium, relaxing, instantaneous = self.peak_drop
        passed, rule = self._motion_check()
        if passed is not None:
            assert passed, rule
        else:
            self._check_bend_history()
            rule = "Bend history follows the backward-Euler update."

        logger.info(
            "Peak tip drop over %.2f s: equilibrium %.1f mm, relaxing %.1f mm, instantaneous %.1f mm. %s",
            self.DROP_WINDOW,
            equilibrium * 1000.0,
            relaxing * 1000.0,
            instantaneous * 1000.0,
            " ".join(rule.splitlines()),
        )

    def _check_bend_history(self):
        """Check one substep from the released cable without moving its displayed pose."""
        start, probe = self.model.state(), self.model.state()
        start.assign(self.state_0)
        start.clear_forces()
        self.solver.step(start, probe, self.control, None, self.sim_dt)
        before = start.vbd.relaxation_history.numpy()[self.rod_joints, :, :2]
        after = probe.vbd.relaxation_history.numpy()[self.rod_joints, :, :2]
        # Relaxing the probe exposes its accepted geometric bend in material coordinates.
        self.solver.reset_relaxation_history(probe)
        bend = probe.vbd.relaxation_history.numpy()[self.rod_joints, 0, :2]
        assert np.any(bend), "The released cable must bend to exercise relaxation."
        for branch in self.bend_branches:
            fraction = self.sim_dt / (self.args.visco_tau[branch] + self.sim_dt)
            expected = before[:, branch] + fraction * (bend - before[:, branch])
            np.testing.assert_allclose(after[:, branch], expected, rtol=1.0e-5, atol=1.0e-7, equal_nan=False)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--iterations", type=int, default=24, help="VBD iterations per substep")
        parser.add_argument("--segments", type=int, default=10, help="Number of cable segments")
        parser.add_argument("--substeps", type=int, default=8, help="Simulation substeps per frame")
        parser.add_argument("--release-time", type=float, default=0.5, help="Tip release time [s]")
        parser.add_argument("--no-visco", action="store_true", help="Disable the transient branches")
        parser.add_argument(
            "--bend-rigidity",
            type=float,
            default=0.0012,
            help="Equilibrium bending rigidity EI [N*m^2]",
        )
        parser.add_argument(
            "--visco-ratio",
            type=float,
            nargs="+",
            default=[2.3, 0.7],
            help="Transient-to-relaxed bend and twist stiffness ratio of each branch [dimensionless] (at most 4)",
        )
        parser.add_argument(
            "--bend-damping",
            type=float,
            default=4.0e-5,
            help="Bending viscosity [N*m^2*s], divided by segment length",
        )
        parser.add_argument(
            "--visco-tau",
            type=float,
            nargs="+",
            default=[0.12, 5.6],
            help="Relaxation time of each branch [s] (at most 4)",
        )
        parser.set_defaults(num_frames=360)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
