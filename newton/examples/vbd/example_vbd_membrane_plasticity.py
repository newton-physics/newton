# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare elastic and elastoplastic VBD cloth after the same prescribed stretch.

The two sheets have four by four cells with alternating diagonals and hang
from fixed upper edges.
The lower edges are driven until both sheets are 1.40 m long, held briefly,
then released. Gravity is disabled so the unloaded shapes show the effect
of plasticity directly. The pale lines mark the fixed upper edges and the
original positions of the lower edges.

Success criteria:
- The blue sheet on the left and the orange sheet on the right reach the same 1.40 m length.
- After unloading, the blue sheet recovers its original length and the orange sheet retains visible elongation.
- The orange sheet is left-right symmetric after unloading.
- The simulation stops once both sheets settle, leaving the final shapes visible.

Runs:
- `python -m newton.examples vbd_membrane_plasticity`
"""

import math

import numpy as np
import warp as wp

import newton
import newton.examples


@wp.kernel
def _update_targets_and_apply_drag(
    hem_heights: wp.array[wp.vec2],
    substep_fraction: float,
    flags: wp.array[wp.int32],
    velocity_scale: float,
    targets: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
):
    particle = wp.tid()
    if flags[particle] & newton.ParticleFlags.KINEMATIC:
        target = targets[particle]
        target[2] = wp.lerp(hem_heights[0][0], hem_heights[0][1], substep_fraction)
        targets[particle] = target
    velocities[particle] = velocity_scale * velocities[particle]


class Example:
    GRID_CELLS = 4
    CELL_SIZE = 0.25
    TOP_HEIGHT = 2.0
    YIELD_STRAIN = 0.075
    TARGET_LENGTH = 1.40  # m, measured vertically from the fixed edge to the grip.
    RAMP_FRAMES = 24
    HOLD_FRAMES = 8
    DRAG_RATE = 10.0  # Mass-proportional damping, in 1/s.
    SETTLE_SPEED = 5.0e-3  # m/s
    SETTLE_FRAMES = 8

    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.frame_dt = 1.0 / 40.0
        self.substeps = 6  # An even count returns the CUDA graph to its starting buffer.
        self.dt = self.frame_dt / self.substeps
        self.velocity_scale = math.exp(-self.DRAG_RATE * self.dt)
        self.frame = 0
        self.release_frame = self.RAMP_FRAMES + self.HOLD_FRAMES
        self.settling_frames = 0
        self.settled = False
        self.rest_length = self.GRID_CELLS * self.CELL_SIZE
        self.hem_height = self.TOP_HEIGHT - self.rest_length
        self.lengths = np.full(2, self.rest_length)
        self.held_lengths = None

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)
        stride = self.GRID_CELLS + 1
        vertices = [wp.vec3(x * self.CELL_SIZE, y * self.CELL_SIZE, 0.0) for y in range(stride) for x in range(stride)]
        indices = []
        # Alternating the diagonals preserves left-right symmetry across the even grid.
        for y in range(self.GRID_CELLS):
            for x in range(self.GRID_CELLS):
                a = y * stride + x
                b, c, d = a + 1, a + stride + 1, a + stride
                if (x + y) % 2:
                    indices.extend((a, b, c, a, c, d))
                else:
                    indices.extend((a, b, d, b, c, d))
        checker = np.repeat(np.indices((self.GRID_CELLS, self.GRID_CELLS)).sum(axis=0).reshape(-1) % 2, 2)
        particle_mass = 0.15
        self.lower_edges = []
        sheet_offsets = (-1.2, 0.2)
        for left, color, yield_strain in zip(
            sheet_offsets, ((0.19, 0.56, 0.79), (0.93, 0.49, 0.22)), (math.inf, self.YIELD_STRAIN), strict=True
        ):
            first = builder.particle_count
            self.lower_edges.append(slice(first, first + stride))
            palette = np.asarray(color, dtype=np.float32) * np.array((0.76, 1.0), dtype=np.float32)[:, None]
            builder.add_cloth_mesh(
                pos=(left, 0.0, self.TOP_HEIGHT - self.rest_length),
                rot=rotation,
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                vertices=vertices,
                indices=indices,
                density=particle_mass * len(vertices) / self.rest_length**2,
                tri_ke=300.0,
                tri_ka=300.0,
                tri_kd=0.20,
                edge_ke=0.02,
                edge_kd=0.01,
                color=palette[checker],
                custom_attributes_triangles={"vbd:tri_membrane_yield_strain": yield_strain},
            )
            # Retain the regular grid's uniform particle masses and fixed upper edge.
            end = builder.particle_count
            top = end - stride
            builder.particle_mass[first:top] = [particle_mass] * (top - first)
            for particle in range(top, end):
                builder.particle_mass[particle] = 0.0
                builder.particle_flags[particle] &= ~int(newton.ParticleFlags.ACTIVE)

        for edge in self.lower_edges:
            for particle in range(edge.start, edge.stop):
                builder.particle_flags[particle] |= int(newton.ParticleFlags.KINEMATIC)
        builder.color(include_bending=True)
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverVBD(self.model, iterations=16)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.hem_heights = wp.array([(self.hem_height, self.hem_height)], dtype=wp.vec2, device=self.model.device)

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self.simulate()
            self.graph = capture.graph

        heights = (self.TOP_HEIGHT, self.TOP_HEIGHT - self.rest_length)
        reference_starts = np.array([(x, -0.006, z) for z in heights for x in sheet_offsets], dtype=np.float32)
        reference_ends = reference_starts.copy()
        reference_ends[:, 0] += self.rest_length
        self.reference_starts = wp.array(reference_starts, dtype=wp.vec3, device=self.model.device)
        self.reference_ends = wp.array(reference_ends, dtype=wp.vec3, device=self.model.device)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.0, -4.8, 1.42), pitch=0.0, yaw=90.0)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.fov = 34.0

    def simulate(self):
        for substep in range(self.substeps):
            wp.launch(
                _update_targets_and_apply_drag,
                dim=self.model.particle_count,
                inputs=[
                    self.hem_heights,
                    (substep + 1) / self.substeps,
                    self.model.particle_flags,
                    self.velocity_scale,
                ],
                outputs=[self.control.particle_target_q, self.state_0.particle_qd],
                device=self.model.device,
            )
            self.solver.step(self.state_0, self.state_1, self.control, None, self.dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.settled:
            return

        self.frame += 1
        if self.frame <= self.release_frame:
            fraction = min(self.frame / self.RAMP_FRAMES, 1.0)
            eased = fraction**2 * (3.0 - 2.0 * fraction)
            height = self.TOP_HEIGHT - self.rest_length - eased * (self.TARGET_LENGTH - self.rest_length)
            self.hem_heights.fill_(wp.vec2(self.hem_height, height))
            self.hem_height = height
        elif self.frame == self.release_frame + 1:
            # The grip has been held stationary. Release it in place without a velocity jump.
            for edge in self.lower_edges:
                self.model.particle_flags[edge].fill_(int(newton.ParticleFlags.ACTIVE))

        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)

        positions = self.state_0.particle_q.numpy()
        lengths = np.stack([self.TOP_HEIGHT - positions[edge, 2] for edge in self.lower_edges])
        self.lengths[:] = lengths.mean(axis=1)
        if self.frame == self.release_frame:
            self.held_lengths = lengths
        elif self.frame > self.release_frame:
            speed = np.linalg.norm(self.state_0.particle_qd.numpy(), axis=1).max()
            self.settling_frames = self.settling_frames + 1 if speed < self.SETTLE_SPEED else 0
            self.settled = self.settling_frames >= self.SETTLE_FRAMES

    def render(self):
        self.viewer.begin_frame(self.frame * self.frame_dt)
        self.viewer.log_state(self.state_0)
        self.viewer.log_lines(
            "Fixed edges and original hems", self.reference_starts, self.reference_ends, (0.82, 0.85, 0.89)
        )
        self.viewer.end_frame()

    def gui(self, ui):
        if self.frame <= self.release_frame:
            ui.text(f"Prescribed length per sheet  {self.TOP_HEIGHT - self.hem_height:.3f} m")
        else:
            ui.text("Settled after release" if self.settled else "Lower edges released")
        ui.text(f"Right sheet yield threshold  {self.YIELD_STRAIN:.3f}")
        for name, length in zip(("Elastic (left)", "Elastoplastic (right)"), self.lengths, strict=True):
            strain_percent = 100.0 * (length / self.rest_length - 1.0)
            ui.text(f"{name}  {length:.3f} m ({strain_percent:+.1f}%)")

    def test_final(self):
        if not self.settled or self.held_lengths is None:
            raise ValueError("The sheets must settle after release.")
        np.testing.assert_allclose(self.held_lengths, self.TARGET_LENGTH, atol=5.0e-6, rtol=0.0)
        flags = self.model.particle_flags.numpy()
        for edge in self.lower_edges:
            np.testing.assert_array_equal(flags[edge], int(newton.ParticleFlags.ACTIVE))

        elastic, plastic = np.split(self.state_0.vbd.tri_membrane_plastic_metric.numpy(), 2)
        identity = (1.0, 0.0, 1.0)
        np.testing.assert_array_equal(elastic - identity, 0.0)
        if np.max(np.abs(plastic - identity)) < 0.05:
            raise ValueError("The right sheet must retain a nontrivial plastic metric.")
        if (
            abs(self.lengths[0] - self.rest_length) > 0.005
            or not 1.10 * self.rest_length < self.lengths[1] < self.TARGET_LENGTH
        ):
            raise ValueError(f"Expected elastic recovery and visible plastic elongation, got lengths {self.lengths}.")

        stride = self.GRID_CELLS + 1
        rest = self.model.particle_q.numpy().reshape(2, stride, stride, 3)
        positions = self.state_0.particle_q.numpy().reshape(2, stride, stride, 3)
        center_x = 0.5 * (rest[:, 0, 0, 0] + rest[:, 0, -1, 0])
        reflected = positions[:, :, ::-1].copy()
        reflected[..., 0] = 2.0 * center_x[:, None, None] - reflected[..., 0]
        np.testing.assert_allclose(positions, reflected, atol=5.0e-4, rtol=0.0, err_msg="Asymmetry after unloading")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(render_fps=30)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
