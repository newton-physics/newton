# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Sensor Tactile

Shows how to read tactile maps with :class:`newton.sensors.SensorTactile`. The sensor
reports, for every taxel of a sensing shape, how far another shape presses the skin. It
needs hydroelastic shapes with SDFs on both sides of the contact and the bodies' poses;
no solver has to run.

The scene is a robot hand on an arm that picks up a peg and inserts it into a board (a
Sharpa Wave hand on a Flexiv Rizon 4s). The example replays recorded joint positions and
computes the five fingertip maps each frame. Each fingertip pad is a coarse collider
that carries the SDF of the detailed fingertip skin, loaded from a file with
:meth:`newton.SDF.create_from_file`. Texture SDFs need a CUDA device.

The viewer shows the five 240x240 tactile depth maps (thumb to pinky), the pressed
taxels as points on the fingertips and, in the GL viewer, the recorded contact force
on each pad. The GL workspace docks the force plots to the left of the maps when the
output pane is wide enough, or below them when space is tight. In the legacy GL viewer,
the maps and plots open in movable windows on the right.

Success criteria:
- The hand closes on the peg, lifts it and inserts it into the board.
- The tactile maps stay dark until the fingers touch the peg (about one second in), then
  show bright patches on the thumb and middle finger maps while the peg is held.
- Colored points appear on the fingertips where they press the peg, seen through the peg,
  and move with the hand.
- The force plots rise when the grasp closes and return to zero after the release.

Runs:
- `python -m newton.examples sensor_tactile`
- `python -m newton.examples sensor_tactile --viewer null --test --num-frames 209`
  - Replays the whole recording. Every map matches it: peak depth, and where it is pressed.
- `python -m newton.examples sensor_tactile --asset-dir <folder>`
  - Reads a local copy of the asset folder.
"""

from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.usd
import newton.utils
import newton.viewer
from newton.sensors import SensorTactile

ASSET = "flexiv_rizon4s_sharpa_wave"
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
MAP_SIZE = 240  # each fingertip layout is a 240x240 grid; pixels off the skin are masked out

HYDRO_KH = 1.0e9  # hydroelastic stiffness of pads and peg [Pa/m]
HYDRO_GAP = 0.001  # contact gap of pads and peg; their SDFs must extend at least this far [m]
PEG_SDF = {"max_resolution": 64, "narrow_band_range": (-0.005, 0.005), "margin": 0.0101}  # [m]
REFERENCE_SEARCH = 0.002  # distance searched along each taxel normal for the undeformed skin [m]

# Drawing.
DEPTH_SCALE_MM = 1.0  # deformation drawn at full color [mm]
MIN_POINT_DEPTH_MM = 0.15  # pressed taxels are drawn at least this bright, so light touches show
POINT_RADIUS = 2.5e-4  # drawn taxel radius [m]
POINT_LIFT = 3.0e-4  # taxels are drawn this far above the skin, so the skin mesh does not hide them [m]
OFF_SKIN_GRAY = 0.16  # map pixels that are not taxels
PEG_COLOR = (0.16, 0.42, 0.78)
PEG_OPACITY = 0.5  # the pressed taxels lie inside the peg
BOARD_COLOR = (0.22, 0.6, 0.3)

# Test tolerances against the recording.
PEAK_TOLERANCE_MM = 0.01  # the sensor's default resolution
CONTACT_MM = 0.05  # maps pressed deeper than this are compared
CENTROID_TOLERANCE_PX = 0.5  # where each map is pressed [pixel]
PEG_GAP_TOLERANCE = 0.002  # drawn taxels may lie this far outside the peg's bounds [m]
MAX_UNRESOLVED_FRACTION = 1.0e-3  # unresolved readings allowed per reading in contact
COLOR_STOPS = np.array(
    [[0.0, 0.0, 0.02], [0.26, 0.04, 0.41], [0.73, 0.22, 0.33], [0.98, 0.55, 0.04], [0.99, 1.0, 0.64]], np.float32
)


def transform_points(q: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply the transform ``q`` (xyz, quaternion xyzw) to an ``(n, 3)`` array of points."""
    v, w = q[3:6], q[6]
    t = 2.0 * np.cross(v, points)
    return points + w * t + np.cross(v, t) + q[:3]


def inverse_transform_points(q: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Express world ``points`` in the frame of transform ``q`` (xyz, quaternion xyzw)."""
    v, w = -q[3:6], q[6]
    p = points - q[:3]
    t = 2.0 * np.cross(v, p)
    return p + w * t + np.cross(v, t)


def load_object(path: Path) -> newton.Mesh:
    """Load the mesh at the default prim of a USD file."""
    stage = Usd.Stage.Open(str(path))
    return newton.usd.get_mesh(stage.GetDefaultPrim())


def load_pad(folder: Path, family: str) -> newton.Mesh:
    """Load a fingertip pad: a coarse collider carrying the saved SDF of the detailed pad."""
    with np.load(folder / f"{family}_mesh.npz") as data:
        vertices, faces = data["vertices"], data["faces"]
    sdf = newton.SDF.create_from_file(folder / f"{family}.newton_sdf.npz")
    return newton.Mesh(vertices, faces.ravel(), compute_inertia=False, sdf=sdf)


def map_centroids(depth_mm: np.ndarray) -> np.ndarray:
    """Depth-weighted (row, column) centroid of each map [pixel], NaN where nothing presses."""
    rows, cols = np.indices(depth_mm.shape[1:])
    total = depth_mm.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = np.stack([(depth_mm * rows).sum(axis=(1, 2)), (depth_mm * cols).sum(axis=(1, 2))], axis=1)
        return np.where(total[:, None] > 0, centroid / total[:, None], np.nan).astype(np.float32)


def depth_colors(depth_mm: np.ndarray) -> np.ndarray:
    """Map deformation [mm] to RGB, black at zero and white at ``DEPTH_SCALE_MM``."""
    x = np.clip(depth_mm / DEPTH_SCALE_MM, 0.0, 1.0) * (len(COLOR_STOPS) - 1)
    low = np.minimum(x.astype(np.int32), len(COLOR_STOPS) - 2)
    t = (x - low.astype(np.float32))[..., None]
    return (COLOR_STOPS[low] * (1.0 - t) + COLOR_STOPS[low + 1] * t).astype(np.float32)


def map_labels() -> np.ndarray:
    """Mask of each digit's name, drawn in the top-left corner of its tactile map."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    font = ImageFont.load_default(size=24)
    labels = np.zeros((len(DIGITS), MAP_SIZE, MAP_SIZE), bool)
    for digit, name in enumerate(DIGITS):
        tile = Image.new("L", (MAP_SIZE, MAP_SIZE))
        ImageDraw.Draw(tile).text((8, 4), name, fill=255, font=font)
        labels[digit] = np.asarray(tile) > 127
    return labels


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        folder = Path(args.asset_dir) if args.asset_dir else newton.utils.download_asset(ASSET)
        with np.load(folder / "recordings" / "peg_insertion.npz") as data:
            rec = {key: data[key] for key in data.files}
        self.joint_q = rec["joint_q"]  # (frames, coords) robot joints, then the peg and board poses
        self.recorded_peak_mm = rec["recorded_peak_mm"]  # (frames, 5) deepest deformation of each map
        self.recorded_centroid_px = rec["recorded_centroid_px"]  # (frames, 5, 2) where each map is pressed
        force = rec["pad_force"]  # (frames, 5, 3) recorded contact force on each pad [N], pad frame
        self.plot_time = np.arange(len(force), dtype=np.float32) * float(rec["dt"])
        self.plot_force = np.ascontiguousarray(force.transpose(1, 2, 0), dtype=np.float32)
        self.frame_dt = float(rec["dt"])
        self.frame_count = len(self.joint_q)
        self.frame = 0
        self.started = False
        self.sim_time = 0.0

        builder = newton.ModelBuilder()
        builder.add_usd(
            str(folder / "usd_structured" / "rizon4s_sharpa_wave.usda"),
            xform=wp.transform(*rec["robot_xform"]),
            floating=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )

        # Scenery is only drawn.
        draw = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, density=0.0)
        builder.add_ground_plane(cfg=draw)
        hx, hy, hz = (float(v) for v in rec["table_half_extents"])
        table_xform = wp.transform(*rec["table_xform"])
        builder.add_shape_box(-1, xform=table_xform, hx=hx, hy=hy, hz=hz, cfg=draw, color=(0.61, 0.57, 0.51))

        # Tactile sensing needs hydroelastic shapes with SDFs on both sides of the contact:
        # the fingertip pads (the sensors) and the peg (what they touch).
        hydro = newton.ModelBuilder.ShapeConfig(
            is_hydroelastic=True, kh=HYDRO_KH, margin=0.0, gap=HYDRO_GAP, density=0.0
        )
        peg = load_object(folder / "objects" / "peg.usd")
        peg.build_sdf(**PEG_SDF)
        self.peg_bounds = (peg.vertices.min(axis=0), peg.vertices.max(axis=0))  # in the peg frame
        # The peg and the board are free bodies; their joint coordinates follow the robot's.
        self.peg_body = builder.add_body(label="peg")
        peg_shape = builder.add_shape_mesh(self.peg_body, mesh=peg, cfg=hydro, color=PEG_COLOR, opacity=PEG_OPACITY)
        # The board is a mesh collider. It has no SDF, so the sensors do not read it.
        board = load_object(folder / "objects" / "board.usd")
        collide = newton.ModelBuilder.ShapeConfig(density=0.0)
        builder.add_shape_mesh(builder.add_body(label="board"), mesh=board, cfg=collide, color=BOARD_COLOR)

        # One pad for the thumb and one shared by the four fingers, on the robot's elastomer
        # bodies. They are hidden: the hand's skin meshes are drawn instead.
        pad_cfg = hydro.copy()
        pad_cfg.is_visible = False
        pads = {family: load_pad(folder / "pads", family) for family in ("thumb", "4f")}
        self.pad_body = []
        for digit in DIGITS:
            (body,) = [i for i, label in enumerate(builder.body_label) if label.endswith(f"right_{digit}_elastomer")]
            pad = pads["thumb" if digit == "thumb" else "4f"]
            builder.add_shape_mesh(body, mesh=pad, cfg=pad_cfg, label=f"{digit}_pad")
            self.pad_body.append(body)

        self.model = builder.finalize()
        self.state = self.model.state()
        # The sensor takes the hydroelastic settings and the pad-peg pairs from the collision
        # pipeline; collide() is never called.
        self.collision_pipeline = newton.CollisionPipeline(self.model)

        # One sensor per taxel layout. A layout gives each taxel a point and an outward
        # normal in the pad frame; masked-out pixels of the 240x240 grid are not taxels. Every
        # taxel here finds the undeformed skin along its normal.
        with np.load(folder / "pads" / "taxel_layouts.npz") as data:
            layouts = {key: data[key] for key in data.files}
        self.sensors = []
        for family, digits in (("thumb", DIGITS[:1]), ("finger", DIGITS[1:])):
            mask = layouts[f"{family}_mask"]
            points, normals = layouts[f"{family}_points"], layouts[f"{family}_normals"]
            sensor = SensorTactile(
                self.model,
                self.collision_pipeline,
                [f"{d}_pad" for d in digits],
                points,
                normals,
                counterpart_shapes=[peg_shape],
                reference_search=REFERENCE_SEARCH,
            )
            # Pressed taxels are drawn at their layout points, lifted along the normal so the skin
            # mesh does not hide them.
            normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
            surface = points + POINT_LIFT * normals
            self.sensors.append((sensor, mask, [DIGITS.index(d) for d in digits], surface))

        self.depth_mm = np.zeros((len(DIGITS), MAP_SIZE, MAP_SIZE), np.float32)
        self.on_skin = np.zeros((len(DIGITS), MAP_SIZE, MAP_SIZE), bool)
        for _, mask, rows, _ in self.sensors:
            self.on_skin[rows] = mask
        self.labels = map_labels()
        self.peak_mm = np.zeros((self.frame_count, len(DIGITS)), np.float32)
        self.visited = np.zeros(self.frame_count, bool)
        self.centroid_px = np.full((self.frame_count, len(DIGITS), 2), np.nan, np.float32)
        self.max_peg_gap = 0.0  # farthest a drawn taxel lies outside the peg's bounds [m]
        self.status_count = dict.fromkeys(SensorTactile.Status, 0)  # taxel readings carrying each flag
        self.non_finite = 0
        self.pressed_points = None
        self.pressed_colors = None

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(1.0, -0.55, 0.66), pitch=-25.0, yaw=127.0)
        # The force window draws with ImPlot, which needs the GL viewer's full ImGui context.
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            self._legacy_layout_placed = False
            self.viewer.register_ui_callback(self.force_window, position="free")
        self.read_tactile()

    def read_tactile(self):
        """Pose the scene at the current frame and update every tactile map."""
        self.state.joint_q.assign(self.joint_q[self.frame])
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        body_q = self.state.body_q.numpy()
        points, colors = [], []
        # A geometric miss, an unresolved reading and a reading at the depth limit only bound
        # the depth from below, so they are shown as no contact.
        flags = SensorTactile.Status
        lower_bound = flags.GEOMETRIC_MISS | flags.UNRESOLVED | flags.DEPTH_LIMIT
        for sensor, mask, rows, surface in self.sensors:
            sensor.update(self.state)
            depth = sensor.deformation.numpy() * 1.0e3  # (pads, taxels) [mm]
            status = sensor.status.numpy()
            self.non_finite += np.count_nonzero(~np.isfinite(depth))
            for flag in self.status_count:
                self.status_count[flag] += np.count_nonzero(status & flag)
            depth[(status & lower_bound) != 0] = 0.0
            for i, digit in enumerate(rows):
                self.depth_mm[digit][mask] = depth[i]
                pressed = depth[i] > 0.0
                if pressed.any():
                    pad_q = body_q[self.pad_body[digit]]  # pads sit at their body origin
                    points.append(transform_points(pad_q, surface[pressed]))
                    colors.append(depth_colors(np.maximum(depth[i][pressed], MIN_POINT_DEPTH_MM)))
        self.peak_mm[self.frame] = self.depth_mm.reshape(len(DIGITS), -1).max(axis=1)
        self.visited[self.frame] = True
        # The viewer draws points from Warp arrays on the model's device.
        self.pressed_points = self.pressed_colors = None
        if points:
            device = self.model.device
            self.pressed_points = wp.array(np.concatenate(points).astype(np.float32), dtype=wp.vec3, device=device)
            self.pressed_colors = wp.array(np.concatenate(colors), dtype=wp.vec3, device=device)
        self.centroid_px[self.frame] = map_centroids(self.depth_mm)
        if points:  # how far the drawn taxels lie outside the peg, in the peg's frame
            local = inverse_transform_points(body_q[self.peg_body], np.concatenate(points))
            low, high = self.peg_bounds
            gap = np.linalg.norm(np.maximum(np.maximum(low - local, local - high), 0.0), axis=1).max()
            self.max_peg_gap = max(self.max_peg_gap, float(gap))

    def step(self):
        # The first step keeps frame 0, so the recording plays from its first frame.
        if self.started:
            self.frame = (self.frame + 1) % self.frame_count
            self.sim_time += self.frame_dt
            self.read_tactile()
        self.started = True

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        hidden = self.pressed_points is None
        self.viewer.log_points(
            "/tactile/pressed_taxels", self.pressed_points, POINT_RADIUS, self.pressed_colors, hidden=hidden
        )
        image = depth_colors(self.depth_mm)
        image[~self.on_skin] = OFF_SKIN_GRAY
        image[self.labels] = 1.0
        self.viewer.log_image("tactile_depth", image)
        self.viewer.end_frame()

    def force_window(self, imgui):
        """One plot per fingertip of the recorded contact force, Fx/Fy/Fz sharing one legend."""
        from imgui_bundle import implot  # noqa: PLC0415

        if implot.get_current_context() is None:
            implot.create_context()
        title = "Contact force on each fingertip pad [N], pad frame"
        workspace = self.viewer.gui.workspace
        if workspace is not None:
            workspace.dockspace.set_next_window_by_image(title, "tactile_depth", width=24 * imgui.get_font_size())
        expanded, _ = imgui.begin(title)
        if workspace is None and not self._legacy_layout_placed:
            # Free callbacks run after the stats overlay and the logged-image window.
            viewport = imgui.get_main_viewport()
            gap = imgui.get_style().window_padding.x
            right, bottom = viewport.work_pos + viewport.work_size
            top = viewport.work_pos.y + gap
            right -= gap
            stats = imgui.internal.find_window_by_name("Performance Stats")
            stats_width, stats_height = imgui.internal.calc_window_next_auto_fit_size(stats) if stats else (0.0, 0.0)

            font = imgui.get_font_size()
            panel_height = min(55 * font, max(font, bottom - top - gap))
            map_right = right
            map_top = top + stats_height + gap
            map_height = min(panel_height, bottom - map_top - gap)
            padding = imgui.get_frame_height() + 2 * gap
            compact = map_height < padding + len(DIGITS) * (MAP_SIZE / 4)
            if compact:
                # Beside tall stats, leave the lower part of the column for the force plots.
                map_right -= stats_width + gap
                map_top = top
                map_height = 0.6 * panel_height

            map_width = max(font, (map_height - padding) / len(DIGITS)) + 2 * gap
            imgui.set_window_pos("tactile_depth", (map_right - map_width, map_top))
            imgui.set_window_size("tactile_depth", (map_width, map_height))

            plot_width = min(35 * font, viewport.work_size.x / 4)
            plot_top = top + map_height + gap if compact else top
            plot_right = map_right if compact else right - max(stats_width, map_width) - gap
            imgui.set_window_pos((plot_right - plot_width, plot_top))
            imgui.set_window_size((plot_width, min(panel_height, bottom - plot_top - gap)))
            self._legacy_layout_placed = True
        if expanded:
            # share_items: one legend for all five plots, Fx/Fy/Fz keep the same colors.
            flags = implot.SubplotFlags_.share_items
            plot_height = max(imgui.get_content_region_avail().y, 6 * imgui.get_font_size() * len(DIGITS))
            if implot.begin_subplots("##pad forces", len(DIGITS), 1, imgui.ImVec2(-1, plot_height), flags):
                now = np.array([self.frame * self.frame_dt], np.float64)
                end = float(self.plot_time[-1])
                for digit, name in enumerate(DIGITS):
                    if implot.begin_plot(name):
                        # Fixed time range (the whole recording); force range refit every frame.
                        x_label = "time [s]" if digit == len(DIGITS) - 1 else ""
                        implot.setup_axes(x_label, "N", 0, implot.AxisFlags_.auto_fit)
                        implot.setup_axis_limits(implot.ImAxis_.x1, 0.0, end, implot.Cond_.always)
                        for axis, label in enumerate(("Fx", "Fy", "Fz")):
                            implot.plot_line(label, self.plot_time, self.plot_force[digit, axis])
                        implot.plot_inf_lines("##now", now)  # current frame
                        implot.end_plot()
                implot.end_subplots()
        imgui.end()

    def test_final(self):
        flags = SensorTactile.Status
        counts = ", ".join(f"{flag.name} {count}" for flag, count in self.status_count.items())
        invalid = self.non_finite + self.status_count[flags.NO_REFERENCE]
        assert invalid == 0, f"invalid tactile readings: {self.non_finite} non-finite; status counts: {counts}"
        unresolved = self.status_count[flags.UNRESOLVED] + self.status_count[flags.DEPTH_LIMIT]
        limit = MAX_UNRESOLVED_FRACTION * self.status_count[flags.HIT]
        assert unresolved <= limit, f"too many unresolved tactile readings; status counts: {counts}"
        live, recorded = self.peak_mm[self.visited], self.recorded_peak_mm[self.visited]
        error = np.abs(live - recorded).max()
        assert error < PEAK_TOLERANCE_MM, f"peak depth differs from the recording by {error:.4f} mm"
        # Where the maps are pressed, for every map the recording shows in clear contact.
        pressed = recorded > CONTACT_MM
        assert pressed.any(), "no fingertip contact in the replayed frames; replay at least 31 frames"
        shift = np.abs(self.centroid_px[self.visited] - self.recorded_centroid_px[self.visited])[pressed]
        assert np.isfinite(shift).all(), "a map the recording shows in contact is not pressed"
        assert shift.max() < CENTROID_TOLERANCE_PX, f"maps are pressed {shift.max():.2f} px away from the recording"
        assert self.max_peg_gap < PEG_GAP_TOLERANCE, f"drawn taxels lie {self.max_peg_gap * 1e3:.1f} mm off the peg"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--asset-dir", type=str, default=None, help="Local copy of the example's asset folder.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
