# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Diffsim Spring Cage

A single particle is attached with springs to each point of a cage.
The objective is to optimize the rest length of the springs in order
for the particle to be pulled towards a target position.

Success criteria:
- A cage of anchor spheres, a spring-connected particle, and a red target appear.
- With --verbose, training iterations and loss values are printed.
- As training converges, the particle approaches its target and loss reaches below 1e-6.

Runs:
- `python -m newton.examples diffsim_spring_cage --verbose`
- `python -m newton.examples diffsim_spring_cage`
"""

import logging

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.tests.unittest_utils import most
from newton.utils import bourke_color_map

logger = logging.getLogger(__name__)


@wp.kernel
def compute_loss_kernel(
    pos: wp.array[wp.vec3],
    target_pos: wp.vec3,
    loss: wp.array[float],
):
    loss[0] = wp.length_sq(pos[0] - target_pos)


@wp.kernel()
def apply_gradient_kernel(
    spring_rest_lengths_grad: wp.array[float],
    train_rate: float,
    spring_rest_lengths: wp.array[float],
):
    tid = wp.tid()

    spring_rest_lengths[tid] -= spring_rest_lengths_grad[tid] * train_rate


class Example:
    def __init__(self, viewer, args):
        # setup simulation parameters first
        self.fps = 30
        self.frame = 0
        self.frame_dt = 1.0 / self.fps
        self.sim_steps = 30  # 1.0 seconds
        self.sim_substeps = 1
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.verbose = args.verbose

        # setup training parameters
        self.train_iter = 0
        self.rendered_iter = 0

        # Factor by which the rest lengths of the springs are adjusted after each
        # iteration, relatively to the corresponding gradients. Lower values
        # converge more slowly but have less chances to miss the local minimum.
        self.train_rate = 0.5

        # Target position that we want the main particle to reach by optimising
        # the rest lengths of the springs.
        self.target_pos = (0.375, 0.125, 0.25)

        # Initialize a loss value that will represent the distance of the main
        # particle to the target position. It needs to be defined as an array
        # so that it can be written out by a kernel.
        self.loss = wp.zeros(1, dtype=float, requires_grad=True)
        self.loss_history = []

        # setup rendering
        self.viewer = viewer

        # setup simulation scene (spring cage)
        scene = newton.ModelBuilder()

        # define main particle at the origin
        particle_mass = 1.0
        scene.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), particle_mass)

        # Define the cage made of points that will be pulling our main particle
        # using springs.
        # fmt: off
        scene.add_particle(( 0.2, -0.7,  0.8), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle(( 1.1,  0.0,  0.2), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle((-1.2,  0.1,  0.1), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle(( 0.4,  0.6,  0.4), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle((-0.2,  0.7, -0.9), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle(( 0.1, -0.8, -0.8), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle((-0.8, -0.9,  0.2), (0.0, 0.0, 0.0), 0.0)
        scene.add_particle((-0.1,  1.0,  0.4), (0.0, 0.0, 0.0), 0.0)
        # fmt: on

        # Define the spring constraints between the main particle and the cage points.
        spring_elastic_stiffness = 100.0
        spring_elastic_damping = 10.0
        for i in range(1, scene.particle_count):
            scene.add_spring(0, i, spring_elastic_stiffness, spring_elastic_damping, 0)

        # finalize model
        # use `requires_grad=True` to create a model for differentiable simulation
        self.model = scene.finalize(requires_grad=True)

        # Use the SemiImplicit integrator for stepping through the simulation.
        self.solver = newton.solvers.SolverSemiImplicit(self.model)

        # allocate sim states for trajectory (control and contacts are not used in this example)
        self.states = [self.model.state() for _ in range(self.sim_steps * self.sim_substeps + 1)]
        self.control = self.model.control()
        self.contacts = None

        # rendering
        self.viewer.set_model(self.model)

        # capture forward/backward passes
        self.capture()

    def capture(self):
        # Capture all the kernel launches into a graph so that they can all be
        # run in a single graph launch, which helps with performance.
        with wp.ScopedCapture() as capture:
            self.forward_backward()
        self.graph = capture.graph

    def forward_backward(self):
        self.tape = wp.Tape()
        with self.tape:
            self.forward()
        self.tape.backward(self.loss)

    def forward(self):
        # run simulation loop
        for sim_step in range(self.sim_steps):
            self.simulate(sim_step)

        wp.launch(
            compute_loss_kernel,
            dim=1,
            inputs=(
                self.states[-1].particle_q,
                self.target_pos,
            ),
            outputs=(self.loss,),
        )

        return self.loss

    def simulate(self, sim_step):
        for i in range(self.sim_substeps):
            t = sim_step * self.sim_substeps + i
            self.states[t].clear_forces()
            self.solver.step(self.states[t], self.states[t + 1], self.control, self.contacts, self.sim_dt)

    def check_grad(self):
        param = self.model.spring_rest_length
        x_c = param.numpy().flatten()
        x_grad_numeric = np.zeros_like(x_c)
        for i in range(len(x_c)):
            eps = 1.0e-3
            step = np.zeros_like(x_c)
            step[i] = eps
            x_1 = x_c + step
            x_0 = x_c - step
            param.assign(x_1)
            l_1 = self.forward().numpy()[0]
            param.assign(x_0)
            l_0 = self.forward().numpy()[0]
            dldx = (l_1 - l_0) / (eps * 2.0)
            x_grad_numeric[i] = dldx
        param.assign(x_c)
        tape = wp.Tape()
        with tape:
            l = self.forward()
        tape.backward(l)
        x_grad_analytic = param.grad.numpy()[0].copy()
        return x_grad_numeric, x_grad_analytic

    def test_final(self):
        x_grad_numeric, x_grad_analytic = self.check_grad()
        assert np.allclose(x_grad_numeric, x_grad_analytic, atol=0.2)
        assert all(np.array(self.loss_history) < 0.3)
        assert most(np.diff(self.loss_history) < -0.0, min_ratio=0.5)

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.forward_backward()
        self.loss_history.append(self.loss.numpy()[0])

        x = self.model.spring_rest_length

        if self.verbose:
            x_np = x.flatten().numpy()
            x_grad_np = x.grad.flatten().numpy()
            logger.info(
                "Train iter: %s Loss: %s\n    x_min: %s x_max: %s g_min: %s g_max: %s",
                self.train_iter,
                str(self.loss),  # formatted now: a buffering handler would see a later iteration's loss
                x_np.min(),
                x_np.max(),
                x_grad_np.min(),
                x_grad_np.max(),
            )

        # gradient descent step
        wp.launch(
            apply_gradient_kernel,
            dim=self.model.spring_count,
            inputs=[
                x.grad,
                self.train_rate,
            ],
            outputs=[x],
        )

        # clear grads for next iteration
        self.tape.zero()

        self.train_iter += 1

    def render(self):
        # A single step while paused trains an iteration that is not shown yet.
        stepped = self.train_iter != self.rendered_iter
        self.rendered_iter = self.train_iter

        if self.viewer.is_paused() and not stepped:
            self.viewer.begin_frame(self.viewer.time)
            self.viewer.end_frame()
            return

        # for interactive viewing, we just render the final state at every frame
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            start_frame = self.sim_steps
        else:
            start_frame = 0

        for i in range(start_frame, self.sim_steps + 1):
            state = self.states[i]
            self.viewer.begin_frame(self.frame * self.frame_dt)
            self.viewer.log_state(state)
            self.viewer.log_shapes(
                "/target",
                newton.GeoType.BOX,
                (0.1, 0.1, 0.1),
                wp.array([wp.transform(self.target_pos, wp.quat_identity())], dtype=wp.transform),
                wp.array([wp.vec3(1.0, 0.0, 0.0)], dtype=wp.vec3),
            )

            # TODO: Draw springs inside log_state()
            q = state.particle_q.numpy()

            lines_starts = []
            lines_ends = []
            half_lengths = []
            colors = []

            for j in range(1, len(q)):
                lines_starts.append(q[0])
                lines_ends.append(q[j])
                half_lengths.append(0.5 * np.linalg.norm(q[0] - q[j]))

            min_length = min(half_lengths)
            max_length = max(half_lengths)
            for l in range(len(half_lengths)):
                color = bourke_color_map(min_length, max_length, half_lengths[l])
                colors.append(color)

            # Draw line as sanity check
            self.viewer.log_lines(
                "/springs_lines",
                wp.array(lines_starts, dtype=wp.vec3),
                wp.array(lines_ends, dtype=wp.vec3),
                wp.array(colors, dtype=wp.vec3),
                0.02,
            )
            self.viewer.end_frame()

            self.frame += 1

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument(
            "--verbose", action="store_true", help="Print out additional status messages during execution."
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    if isinstance(viewer, newton.viewer.ViewerGL):
        viewer.show_particles = True

    newton.examples.run(Example(viewer, args), args)
