# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Visualize body-frame accelerometer readings as colors on three oriented cubes.

Success criteria:
- Three cubes with X, Y, and Z face markings drop to the ground in different orientations.
- After settling, the color depends on which body axis is aligned with gravity and is consistent
  across cubes.
- Right-drag and reorient a cube, then release and let it settle; its color changes consistently
  with the new orientation.

Runs:
- `python -m newton.examples sensor_imu`
"""

import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.usd


@wp.kernel
def acc_to_color(
    alpha: float,
    imu_acc: wp.array[wp.vec3],
    buffer: wp.array[wp.vec3],
    color: wp.array[wp.vec3],
):
    """Kernel mapping an acceleration to a color, with exponential smoothing."""
    idx = wp.tid()
    if idx >= len(imu_acc):
        return

    stored = buffer[idx]

    limit = wp.vec3(80.0)
    acc = wp.max(wp.min(imu_acc[idx], limit), -limit)

    smoothed = (1.0 - alpha) * stored + alpha * acc
    buffer[idx] = smoothed

    c = wp.vec3(0.5) + 0.5 * (0.1 * wp.min(wp.abs(smoothed), wp.vec3(20.0)) - wp.vec3(0.5))
    color[idx] = wp.max(wp.min(c, wp.vec3(1.0)), wp.vec3(0.0))


class Example:
    def __init__(self, viewer, args):
        # setup simulation parameters first
        self.fps = 200
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.viewer = viewer
        self.solver_type = getattr(args, "solver", "mujoco")
        if self.solver_type == "kamino":
            self.sim_substeps = 2
            self.sim_dt = self.frame_dt / self.sim_substeps

        builder = newton.ModelBuilder()
        if self.solver_type == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)

        # add ground plane
        builder.add_ground_plane()

        # pendulum
        usd_stage = Usd.Stage.Open(newton.examples.get_asset("axis_cube.usda"))
        axis_cube_mesh = newton.usd.get_mesh(usd_stage.GetPrimAtPath("/AxisCube/VisualCube"))

        self.visual_cubes = []
        self.visual_fillers = []
        self.imu_sites = []

        self.n_cubes = 3

        for cube_idx in range(self.n_cubes):
            scale = 0.2
            body = builder.add_body(
                xform=wp.transform(
                    wp.vec3(0, 0.7 * (cube_idx - 1), 1),
                    wp.quat_from_axis_angle(
                        wp.vec3(cube_idx % 3 == 0, cube_idx % 3 == 1, cube_idx % 3 == 2), wp.pi / 2
                    ),
                )
            )

            visual_cube = builder.add_shape_mesh(
                body,
                scale=wp.vec3(scale),
                mesh=axis_cube_mesh,
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False, density=0, ke=1e3, kd=1e2),
            )

            scale_filler = scale * 0.98

            visual_filler = builder.add_shape_box(
                body,
                hx=scale_filler,
                hy=scale_filler,
                hz=scale_filler,
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False, density=0),
                color=(0.1, 0.1, 0.1),
            )
            builder.add_shape_box(
                body, hx=scale, hy=scale, hz=scale, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False, density=200)
            )
            imu_site = builder.add_site(body, label=f"imu_site_{cube_idx}")

            self.visual_cubes.append(visual_cube)
            self.visual_fillers.append(visual_filler)
            self.imu_sites.append(imu_site)

        # finalize model
        self.model = builder.finalize()

        self.imu = newton.sensors.SensorIMU(self.model, self.imu_sites)

        if self.solver_type == "kamino":
            solver_config = newton.solvers.SolverKamino.Config.from_model(
                self.model, dynamics_solver="scc", sparse_dynamics=True, sparse_jacobian=True
            )
            solver_config.integrator = "moreau"
            solver_config.scc.max_alternating_iterations = 8
            self.solver = newton.solvers.SolverKamino(
                self.model,
                config=solver_config,
                collision_pipeline=newton.CollisionPipeline(self.model, soft_contact_max=0),
            )
            self.collision_pipeline = None
            self.contacts = self.solver.contacts
        else:
            self.solver = newton.solvers.SolverMuJoCo(self.model, njmax=100)
            self.collision_pipeline = newton.CollisionPipeline(
                self.model, rigid_contact_max=self.solver.get_max_contact_count(), soft_contact_max=0
            )
            self.contacts = self.collision_pipeline.contacts()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        observable_kinds = self.imu.solver_observable_kinds | {newton.solvers.SolverBase.ObservableKind.CONTACT_F}
        self.solver_observables = self.solver.observables(kinds=observable_kinds, contacts=self.contacts)
        self.imu_observables = self.solver_observables.select(self.imu.solver_observable_kinds)

        self.buffer = wp.zeros(self.n_cubes, dtype=wp.vec3)
        self.colors = wp.zeros(self.n_cubes, dtype=wp.vec3)

        self.viewer.set_model(self.model)

        if isinstance(self.viewer, newton.viewer.ViewerGL):
            self.viewer.set_camera(wp.vec3(3.0, 0.0, 2.0), -20.0, self.viewer.camera.yaw)

        # Warm up: run one simulate() step before graph capture to ensure the collision
        # pipeline (and any D2H copies it needs) is initialized outside of capture.
        self.simulate()
        self.capture()

    def capture(self):
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()

            # apply forces to the model
            self.viewer.apply_forces(self.state_0)

            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                None if self.collision_pipeline is None else self.contacts,
                self.sim_dt,
                # Sample IMU every substep; export viewer contact forces only on the last.
                observables=self.solver_observables if substep == self.sim_substeps - 1 else self.imu_observables,
            )

            # swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

            # read IMU acceleration
            self.imu.update(self.state_0, observables=self.solver_observables)
            # average and compute color
            wp.launch(acc_to_color, dim=self.n_cubes, inputs=[0.025, self.imu.accelerometer, self.buffer, self.colors])

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt
        cube_colors = self.colors.numpy()
        for i, cube in enumerate(self.visual_cubes):
            self.model.shape_color[cube : cube + 1].fill_(wp.vec3(cube_colors[i]))

    def test(self):
        pass

    def test_final(self):
        acc = self.imu.accelerometer.numpy()
        gravity_mag = np.linalg.norm(self.model.gravity.numpy()[-1])

        # Cubes settle with different faces up: cube 0 → Y, cube 1 → X, cube 2 → Z
        expected_axes = [1, 0, 2]

        for i, expected_axis in enumerate(expected_axes):
            np.testing.assert_allclose(np.linalg.norm(acc[i]), gravity_mag, rtol=0.05)
            assert abs(acc[i][expected_axis]) > gravity_mag * 0.95

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_1, observables=self.solver_observables)
        self.viewer.end_frame()


if __name__ == "__main__":
    # Parse arguments and initialize viewer
    parser = newton.examples.create_parser()
    parser.add_argument("--solver", choices=["mujoco", "kamino"], default="mujoco")
    viewer, args = newton.examples.init(parser)

    # Create viewer and run
    newton.examples.run(Example(viewer, args), args)
