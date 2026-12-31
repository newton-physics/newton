# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph replay for a clamped tetrahedral beam under a tip load."""

from importlib.util import find_spec

import numpy as np
import warp as wp
from asv_runner.benchmarks.mark import SkipNotImplemented


def _beam_builder(refinement):
    import newton  # noqa: PLC0415

    grid = newton.ModelBuilder()
    dx = 0.05 / refinement
    grid.add_soft_grid(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=8 * refinement,
        dim_y=2 * refinement,
        dim_z=2 * refinement,
        cell_x=dx,
        cell_y=dx,
        cell_z=dx,
        density=1000.0,
        k_mu=2.0e4,
        k_lambda=3.0e4,
        k_damp=1.0,
        fix_left=True,
        add_surface_mesh_edges=False,
    )

    # add_soft_grid also creates surface triangles. Record only the volume elements.
    builder = newton.ModelBuilder()
    builder.add_particles(pos=grid.particle_q, vel=grid.particle_qd, mass=grid.particle_mass)
    for indices, (mu, lam, damping) in zip(grid.tet_indices, grid.tet_materials, strict=True):
        builder.add_tetrahedron(*indices, k_mu=mu, k_lambda=lam, k_damp=damping)
    builder.color()
    return builder


class VBDGradients:
    """Time one CUDA graph replay, excluding compilation, capture and gradient clearing."""

    params = [[1, 4], [1, 4], [2, 8], ["forward", "recorded_forward", "backward"]]
    param_names = ["refinement", "iterations", "steps", "phase"]
    number = 1
    repeat = 7
    rounds = 2
    warmup_time = 0

    def setup(self, refinement, iterations, steps, phase):
        if not wp.get_cuda_device_count() or not wp.is_mempool_enabled("cuda:0"):
            raise SkipNotImplemented

        with wp.ScopedDevice("cuda:0"):
            case = refinement, iterations, steps, phase
            if getattr(self, "_case", None) != case:
                # Other ASV modules disable backward during discovery.
                previous = wp.config.enable_backward
                try:
                    wp.config.enable_backward = True
                    self._capture(*case)
                finally:
                    wp.config.enable_backward = previous
                self._case = case
            if phase == "forward":
                # Without gradient recording, VBD overwrites the input positions.
                wp.copy(self.states[0].particle_q, self.model.particle_q)
            elif phase == "backward":
                self.tape.zero()
            wp.synchronize_device()

    def _build(self, refinement, iterations, steps, requires_grad):
        import newton  # noqa: PLC0415

        # ASV runs the current benchmarks against older Newton revisions too.
        if requires_grad and find_spec("newton._src.solvers.vbd.particle_derivatives") is None:
            raise SkipNotImplemented

        builder = _beam_builder(refinement)
        self.model = builder.finalize(requires_grad=requires_grad)
        self.solver = newton.solvers.SolverVBD(self.model, iterations=iterations)
        self.control = self.model.control()
        self.states = [self.model.state() for _ in range(steps + 1)]

        # Keep the total force and the mean tip height loss independent of mesh resolution.
        points = np.asarray(builder.particle_q)
        tip = points[:, 0] == points[:, 0].max()
        weights = np.zeros_like(points)
        weights[tip, 2] = 1.0 / tip.sum()
        for state in self.states[:-1]:
            state.particle_f.assign(-12.0 * weights)
        self.seeds = {self.states[-1].particle_q: wp.array(weights, dtype=wp.vec3)} if requires_grad else None

    def _advance(self):
        for i in range(len(self.states) - 1):
            self.solver.step(self.states[i], self.states[i + 1], self.control, None, 1.0 / 120.0)

    def _capture(self, refinement, iterations, steps, phase):
        self.tape = None
        self._build(refinement, iterations, steps, requires_grad=phase != "forward")
        if phase == "forward":
            self._advance()
            wp.copy(self.states[0].particle_q, self.model.particle_q)
        else:
            with wp.Tape() as tape:
                self._advance()
            tape.backward(grads=self.seeds)
            gradient = self.model.tet_materials.grad.numpy()
            if not np.isfinite(gradient).all() or not np.any(gradient):
                raise RuntimeError("Expected a finite, nonzero VBD material gradient")
            tape.zero()
            self.tape = tape if phase == "backward" else wp.Tape()

        with wp.ScopedCapture() as capture:
            if phase == "forward":
                self._advance()
            elif phase == "recorded_forward":
                with self.tape:
                    self._advance()
            else:
                # Replay the adjoint of the fixed trajectory saved during warmup.
                self.tape.backward(grads=self.seeds)
        self.graph = capture.graph
        wp.capture_launch(self.graph)

    def time_rollout(self, refinement, iterations, steps, phase):
        wp.capture_launch(self.graph)
        wp.synchronize_device(self.model.device)
