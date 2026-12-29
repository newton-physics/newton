# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Basic Heightfield

Demonstrates heightfield terrain with objects dropped onto it.
Supports XPBD, MuJoCo, Kamino SCC, and Style3D solvers.

Success criteria:
- Five spheres start above a wavy heightfield and drop onto its surface.
- Spheres roll along the terrain; some may roll off its edges while others come to rest on the
  surface.
- Spheres that come to rest on the terrain remain stable without persistent visible contact jitter;
  other spheres may continue rolling smoothly.

Runs:
- `python -m newton.examples basic_heightfield`
- `python -m newton.examples basic_heightfield --solver mujoco`
- `python -m newton.examples basic_heightfield --solver kamino`
- `python -m newton.examples basic_heightfield --solver style3d`
"""

import numpy as np
import warp as wp

import newton
import newton.examples

SUBSTEPS = {
    "xpbd": 10,
    "mujoco": 10,
    "kamino": 3,
    "style3d": 4,
}


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.solver_type = args.solver if hasattr(args, "solver") and args.solver else "xpbd"

        self.fps = 100
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = SUBSTEPS[self.solver_type]
        self.sim_dt = self.frame_dt / self.sim_substeps

        builder = newton.ModelBuilder()
        if self.solver_type == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        elif self.solver_type == "style3d":
            # Penalty contacts need stiff materials to support the spheres without visible sinking.
            builder.default_shape_cfg.ke = 1.0e8
            builder.default_shape_cfg.kd = 5.0e5

        # Create a wave-like heightfield terrain
        nrow, ncol = 50, 50
        hx, hy = 5.0, 5.0
        x = np.linspace(-hx, hx, ncol)
        y = np.linspace(-hy, hy, nrow)
        xx, yy = np.meshgrid(x, y)
        elevation = np.sin(xx * 1.0) * np.cos(yy * 1.0) * 0.5

        hfield = newton.Heightfield(
            data=elevation,
            nrow=nrow,
            ncol=ncol,
            hx=hx,
            hy=hy,
        )
        builder.add_shape_heightfield(heightfield=hfield)

        # Drop several spheres onto the terrain
        drop_z = 1.0
        self.sphere_bodies = []
        positions = [
            (-2.0, -2.0),
            (0.0, 0.0),
            (2.0, 2.0),
            (-1.0, 1.5),
            (1.5, -1.0),
        ]
        for x_pos, y_pos in positions:
            body = builder.add_body(
                xform=wp.transform(p=wp.vec3(x_pos, y_pos, drop_z), q=wp.quat_identity()),
            )
            builder.add_shape_sphere(body=body, radius=0.3)
            self.sphere_bodies.append(body)

        self.model = builder.finalize()

        if self.solver_type == "mujoco":
            self.solver = newton.solvers.SolverMuJoCo(self.model)
        elif self.solver_type == "kamino":
            solver_config = newton.solvers.SolverKamino.Config.from_model(
                self.model,
                dynamics_solver="scc",
                sparse_dynamics=True,
                sparse_jacobian=True,
            )
            solver_config.integrator = "moreau"
            solver_config.scc.max_alternating_iterations = 8
            self.solver = newton.solvers.SolverKamino(
                self.model,
                config=solver_config,
                collision_pipeline=newton.CollisionPipeline(self.model, soft_contact_max=0),
            )
        elif self.solver_type == "style3d":
            self.solver = newton.solvers.SolverStyle3D(
                self.model,
                dynamics=newton.solvers.SolverStyle3D.Dynamics.AFFINE_BODY,
            )
        else:
            self.solver = newton.solvers.SolverXPBD(self.model, iterations=10)
        if self.solver_type == "kamino":
            self.collision_pipeline = None
            self.contacts = self.solver.contacts
        else:
            self.collision_pipeline = newton.CollisionPipeline(
                self.model,
                rigid_contact_max=self.solver.get_max_contact_count() if self.solver_type == "mujoco" else None,
                soft_contact_max=0,
            )
            self.contacts = self.collision_pipeline.contacts()
        self.solver_observables = self.solver.observables(
            contacts=self.contacts, kinds={self.solver.ObservableKind.CONTACT_F}
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.contact_state = newton.State()
        self.contact_state.body_q = wp.clone(self.state_0.body_q)
        self.contact_state.body_qd = wp.clone(self.state_0.body_qd)
        self.control = self.model.control()

        self.viewer.set_model(self.model)

        self.capture()

    def capture(self):
        if (wp.get_device().is_cuda or self.solver_type != "kamino") and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        if self.solver_type == "xpbd":
            self.collision_pipeline.collide(self.state_0, self.contacts)
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            if self.solver_type == "style3d":
                self.collision_pipeline.collide(self.state_0, self.contacts)
            last_substep = substep == self.sim_substeps - 1
            if last_substep:
                # Preserve contact input poses across odd-substep state copies.
                wp.copy(self.contact_state.body_q, self.state_0.body_q)
                wp.copy(self.contact_state.body_qd, self.state_0.body_qd)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                None if self.collision_pipeline is None else self.contacts,
                self.sim_dt,
                observables=self.solver_observables if last_substep else None,
            )
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.contact_state, observables=self.solver_observables)
        self.viewer.end_frame()

    def test_final(self):
        """Verify all spheres are resting on the heightfield (not fallen through)."""
        body_q = self.state_0.body_q.numpy()
        for body_idx in self.sphere_bodies:
            z = float(body_q[body_idx, 2])
            assert z > -1.0, f"Sphere body {body_idx} fell through heightfield: z={z:.4f}"


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument(
        "--solver",
        type=str,
        default="xpbd",
        choices=["xpbd", "mujoco", "kamino", "style3d"],
        help="Solver type: xpbd (default), mujoco, kamino, or style3d",
    )
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
