# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Excavate a sand bed, carry a bucketful across it and tip the soil into a pile.

Live particles move with the implicit MPM solver. A heightfield stores settled soil
outside the moving window as integer counts, preserving mass and the overall relief.
Re-emitted particles start with fresh material history. The smooth display mesh is
independent of the stepped collision surface. Adjacent settled columns exchange
grains on steep slopes, so small features can soften.

The bucket follows a prescribed path. This single-world example uses equal masses,
a flat base and a fixed pool. It does not preserve individual grains in storage.

Success criteria:
- The bucket cuts a trench on the left, lifts sand and empties on the right.
- The trench and pile remain visible as the bucket returns for a second pass.
- The combined number of active and stored grains stays constant.

Runs:
- `python -m newton.examples mpm_excavation --num-frames 450`
  - Observe two trips over nine simulated seconds.
"""

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.mpm.heightfield_soil import HeightfieldStreaming
from newton.examples.mpm.soil_surface import SoilSurface
from newton.solvers import SolverImplicitMPM

# The floor center is the local origin. The mouth faces +X.
BOXES = (
    ((0.0, 0.0, 0.0), (0.16, 0.16, 0.02)),
    ((-0.14, 0.0, 0.10), (0.02, 0.16, 0.08)),
    ((0.02, -0.14, 0.10), (0.14, 0.02, 0.08)),
    ((0.02, 0.14, 0.10), (0.14, 0.02, 0.08)),
)


def add_bucket(builder, body):
    for center, (hx, hy, hz) in BOXES:
        builder.add_shape_box(
            body,
            xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
            hx=hx,
            hy=hy,
            hz=hz,
            color=(0.02, 0.38, 0.46),
        )


def make_path(device):
    cycle = 900
    # Uniformly timed Catmull-Rom control points (x [m], z [m], pitch [degrees]).
    keys = np.array(
        [
            [-0.79, 0.48, 36],
            [-0.74, 0.055, 30],
            [-0.57, -0.053, 11],
            [-0.36, -0.061, -3],
            [-0.25, 0.084, -33],
            [-0.14, 0.315, -38],
            [0.15, 0.38, -32],
            [0.40, 0.39, -15],
            [0.49, 0.39, 35],
            [0.52, 0.39, 94],
            [0.50, 0.405, 123],
            [0.40, 0.47, 67],
            [0.08, 0.50, 15],
            [-0.30, 0.49, 7],
            [-0.65, 0.53, 25],
        ]
    )
    keys[:, 2] = np.deg2rad(keys[:, 2])
    phase = np.arange(cycle) * (len(keys) / cycle)
    index = phase.astype(int)
    t = (phase - index)[:, None]
    a, b, c, d = (keys[(index + offset) % len(keys)] for offset in (-1, 0, 1, 2))
    samples = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
    return wp.array(samples, dtype=wp.vec3, device=device)


@wp.kernel
def drive(
    tick: wp.array[int],
    path: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    dt: float,
):
    i = tick[0]
    j = (i + 1) % path.shape[0]
    tick[0] = j
    p = path[i]
    rate = (path[j] - path[(i + path.shape[0] - 1) % path.shape[0]]) / (2.0 * dt)
    axis = wp.vec3(0.0, 1.0, 0.0)
    rotation = wp.quat_from_axis_angle(axis, p[2])
    omega = axis * rate[2]
    velocity = wp.vec3(rate[0], 0.0, rate[1]) + wp.cross(omega, wp.quat_rotate(rotation, body_com[0]))
    body_q[0] = wp.transform(wp.vec3(p[0], 0.0, p[1]), rotation)
    body_qd[0] = wp.spatial_vector(velocity, omega)


class Example:
    shape = (64, 32)
    layers = 32
    pitch = 0.04
    sim_dt = 0.005
    substeps = 4

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.sim_time = 0.0
        self.frame = 0
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        bucket = builder.add_body(is_kinematic=True)
        add_bucket(builder, bucket)

        # Two grains per voxel edge. The reservoir owns these reusable particle slots.
        spacing = self.pitch / 2
        slots = 16384
        builder.add_particles(
            pos=[(0.0, 0.0, 0.0)] * slots,
            vel=[(0.0, 0.0, 0.0)] * slots,
            mass=[1500.0 * spacing**3] * slots,
            radius=[spacing / 2] * slots,
        )
        self.model = builder.finalize()
        self.state = self.model.state()
        self.tick = wp.zeros(1, dtype=int)
        self.path = make_path(self.model.device)
        self.soil = HeightfieldStreaming(
            self.model, anchor=bucket, shape=self.shape, layers=self.layers, pitch=self.pitch
        )
        self.surface = SoilSurface(self.shape, self.pitch, self.soil.bed.floor, self.model.device)

        # Start above the bed with all the material stored in columns.
        self.drive_bucket()
        config = SolverImplicitMPM.Config(
            grid_type="sparse",
            max_active_cell_count=6144,
            # The initially quiet bed can later occupy all eight octants about the origin.
            max_leaf_node_count=256,
            max_upper_node_count=8,
            max_lower_node_count=8,
            voxel_size=self.pitch,
            velocity_basis="Q1",
            strain_basis="P0",
            collider_basis="Q1",
            max_iterations=15,
            warmstart_mode="none",
            transfer_scheme="pic",
        )
        self.solver = SolverImplicitMPM(self.model, config)
        self.solver.setup_collider(
            collider_meshes=[self.soil.surface, None], collider_body_ids=[None, bucket], collider_friction=[0.7, 0.4]
        )
        self.viewer.set_model(self.model)
        self.viewer.show_particles = True
        self.viewer.set_camera(pos=wp.vec3(0.86, -1.59, 1.36), pitch=-34.0, yaw=118.0)

        self.graph = None
        device = self.model.device
        if device.is_cuda and wp.is_mempool_enabled(device) and wp.is_conditional_graph_supported():
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def drive_bucket(self):
        wp.launch(
            drive,
            dim=1,
            inputs=[self.tick, self.path, self.state.body_q, self.state.body_qd, self.model.body_com, self.sim_dt],
        )

    def simulate(self):
        for _ in range(self.substeps):
            self.soil.pre_step(self.state)
            self.solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
            self.solver.step(self.state, self.state, None, None, self.sim_dt)
            self.solver.project_outside(self.state, self.state, self.sim_dt)
            # Projection extrapolates the collider by dt. Advance the displayed pose to match.
            self.drive_bucket()

    def step(self):
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.frame += 1
        self.sim_time = self.frame * self.substeps * self.sim_dt
        self.soil.check_status()
        self.solver.check_sparse_grid_rebuild_status()

    def render(self):
        self.surface.update(self.soil.bed.count)
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        self.viewer.log_mesh(
            "/soil",
            self.surface.vertices,
            self.surface.indices,
            self.surface.normals,
            dynamic=True,
            color=(0.48, 0.34, 0.21),
            roughness=0.9,
        )
        self.viewer.end_frame()

    def test_post_step(self):
        if self.frame == 90:  # First carry, before the bucket tips.
            active = (self.model.particle_flags.numpy() & newton.ParticleFlags.ACTIVE) != 0
            pose = self.state.body_q.numpy()[0]
            rotation = np.array(wp.quat_to_matrix(wp.quat(*pose[3:]))).reshape(3, 3)
            local = (self.state.particle_q.numpy()[active] - pose[:3]) @ rotation
            inside = (local > [-0.12, -0.12, 0.02]) & (local < [0.16, 0.12, 0.18])
            if not np.any(np.all(inside, axis=1)):
                raise AssertionError("The bucket did not lift any soil")
        if self.frame * self.substeps == len(self.path):
            nx, ny = self.shape
            right = self.soil.bed.count.numpy().reshape(ny, nx)[:, nx // 2 :]
            if right.sum() <= right.size * self.layers * 4:
                raise AssertionError("Expected a settled pile on the right after the first trip")

    def test_final(self):
        active = (self.model.particle_flags.numpy() & newton.ParticleFlags.ACTIVE) != 0
        q = self.state.particle_q.numpy()[active]
        counts = self.soil.bed.count.numpy()
        if not np.isfinite(q).all() or np.any(counts < 0) or counts.sum() + len(q) != counts.size * self.layers * 4:
            raise AssertionError("Excavation lost soil or produced invalid particles")


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=225)
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
