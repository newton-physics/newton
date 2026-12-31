# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit Young's modulus from the tip motion of a clamped beam with SolverVBD.

Each of the nine tip vertices carries a downward load of 3 N. Orange
markers show the tip positions of a reference beam with a modulus of 52 kPa.
Starting at 26 kPa, the fit differentiates through four VBD iterations
per step over twelve time steps. The Poisson ratio stays fixed at 0.3.

Success criteria:
- The blue end stays fixed and the free end bends toward the orange markers.
- The mean squared height error drops by at least three orders of magnitude.
- The fitted modulus is within one percent of 52 kPa.

Runs:
- `python -m newton.examples diffsim_vbd_beam --render-fps 24 --verbose`
- `python -m newton.examples diffsim_vbd_beam --viewer null --test`
"""

import itertools
import logging
import math

import numpy as np
import warp as wp

import newton
import newton.examples

logger = logging.getLogger(__name__)


@wp.kernel
def _set_stiffness(log_modulus: wp.array[float], materials: wp.array2d[float]):
    i = wp.tid()
    nu = 0.3
    mu = wp.exp(log_modulus[0]) / (2.0 * (1.0 + nu))
    materials[i, 0] = mu
    materials[i, 1] = 2.0 * nu * mu / (1.0 - 2.0 * nu)


@wp.kernel
def _tip_height_loss(
    positions: wp.array[wp.vec3],
    tips: wp.array[int],
    target: wp.array[wp.vec3],
    weight: float,
    loss: wp.array[float],
):
    i = wp.tid()
    error_mm = 1000.0 * (positions[tips[i]][2] - target[i][2])
    wp.atomic_add(loss, 0, weight * error_mm * error_mm)


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.verbose = args.verbose
        self.frame = 0
        self.steps = 12
        self.dt = 1.0 / 120.0

        # The reference Lamé parameters give E = 52 kPa at a Poisson ratio of 0.3.
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_soft_grid(
            pos=(-0.2, -0.05, 0.3),
            rot=wp.quat_identity(),
            vel=(0.0, 0.0, 0.0),
            dim_x=8,
            dim_y=2,
            dim_z=2,
            cell_x=0.05,
            cell_y=0.05,
            cell_z=0.05,
            density=1000.0,
            k_mu=2.0e4,
            k_lambda=3.0e4,
            k_damp=1.0,
            fix_left=True,
            add_surface_mesh_edges=False,
        )
        builder.color()
        self.model = builder.finalize(requires_grad=True)
        self.solver = newton.solvers.SolverVBD(self.model, iterations=4)
        # The loss and shared modulus reductions may have been imported before the mode was selected.
        if wp.get_module_options()["deterministic"] != wp.config.deterministic:
            wp.set_module_options({"deterministic": wp.config.deterministic})
        self.states = [self.model.state() for _ in range(self.steps + 1)]

        rest = np.asarray(builder.particle_q)
        x = rest[:, 0]
        self.tips = wp.array(np.flatnonzero(x == x.max()), dtype=wp.int32)
        for state in self.states[:-1]:
            state.particle_f[self.tips].fill_(wp.vec3(0.0, 0.0, -3.0))

        # Without gradient recording, VBD overwrites the input positions.
        # Save each observation before the next step.
        self.targets = [wp.clone(q[self.tips], requires_grad=False) for q in self.rollout()]
        self.states[0].particle_q.assign(self.model.particle_q)
        self.modulus = 26000.0
        self.log_modulus = wp.empty(1, requires_grad=True)
        self.loss = wp.zeros(1, requires_grad=True)
        self.loss_history = []

        self.clamp = wp.array(rest[x == x.min()], dtype=wp.vec3)
        self.marker_radii = wp.full(self.tips.size, 0.007)
        self.clamp_colors = wp.full(self.clamp.size, wp.vec3(0.05, 0.36, 0.92))
        self.tip_colors = wp.full(self.tips.size, wp.vec3(0.95, 0.23, 0.03))
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(0.40, -0.43, 0.43), pitch=-13.0, yaw=130.0)

    def rollout(self):
        for state_in, state_out in itertools.pairwise(self.states):
            self.solver.step(state_in, state_out, None, None, self.dt)
            yield state_out.particle_q

    def fit(self):
        """Evaluate the loss and its derivative at the next estimate of Young's modulus."""
        if self.loss_history:
            # Newton's step for sqrt(loss) is -2 * loss / gradient. Fit log(E) to keep E positive.
            self.modulus *= math.exp(-2.0 * self.loss_history[-1] / self.gradient)

        self.log_modulus.fill_(math.log(self.modulus))
        self.loss.zero_()
        weight = 1.0 / (self.steps * self.tips.size)
        with wp.Tape() as tape:
            wp.launch(
                _set_stiffness, dim=self.model.tet_count, inputs=[self.log_modulus], outputs=[self.model.tet_materials]
            )
            for q, target in zip(self.rollout(), self.targets, strict=True):
                wp.launch(
                    _tip_height_loss, dim=self.tips.size, inputs=[q, self.tips, target, weight], outputs=[self.loss]
                )

        tape.backward(self.loss)
        self.gradient = float(self.log_modulus.grad.numpy()[0])
        self.loss_history.append(float(self.loss.numpy()[0]))
        tape.zero()
        if self.verbose:
            logger.info(
                "E = %.6g kPa   loss = %.6g mm²   dL/dlog(E) = %.6g mm²",
                self.modulus / 1000.0,
                self.loss_history[-1],
                self.gradient,
            )

    def step(self):
        if self.frame % self.steps == 0:
            # Hold the final pose once the RMS tip error falls below one micrometer.
            if self.loss_history and self.loss_history[-1] < 1.0e-6:
                return
            self.fit()
        self.frame += 1

    def test_final(self):
        assert self.loss_history[-1] < 0.001 * self.loss_history[0]
        assert abs(self.modulus / 52000.0 - 1.0) < 0.01

    def gui(self, ui):
        ui.text(f"Young's modulus   {self.modulus / 1000.0:.3f} kPa")
        if self.loss_history:
            ui.text(f"Tip RMS error   {math.sqrt(self.loss_history[-1]):.4f} mm")

    def render(self):
        step = (self.frame - 1) % self.steps + 1 if self.frame else 0
        self.viewer.begin_frame(self.frame * self.dt)
        self.viewer.log_state(self.states[step])
        self.viewer.log_points("/clamp", self.clamp, radii=self.marker_radii, colors=self.clamp_colors)
        if step:
            self.viewer.log_points(
                "/observed_tip", self.targets[step - 1], radii=self.marker_radii, colors=self.tip_colors
            )
        self.viewer.end_frame()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--verbose", action="store_true", help="Print the modulus, loss and gradient for each fit.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
