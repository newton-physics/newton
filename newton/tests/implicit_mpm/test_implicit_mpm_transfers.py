# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import free_velocity
from newton.solvers import SolverImplicitMPM
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_empty_velocity_node(test, device):
    """Keep empty nodes finite when drag is disabled and preserve regularized mass with drag."""
    momentum = wp.array([(0.0, 0.0, 0.0), (3.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
    mass = wp.array([0.0, 2.0], dtype=float, device=device)
    inverse = wp.empty_like(mass)
    velocity = wp.empty_like(momentum)
    for drag, expected in ((0.0, [0.0, 0.5]), (1.0, [1.0, 1.0 / 3.0])):
        with test.subTest(drag=drag):
            wp.launch(free_velocity, dim=2, inputs=[momentum, mass, drag], outputs=[inverse, velocity], device=device)
            np.testing.assert_allclose(inverse.numpy(), expected)
            np.testing.assert_allclose(velocity.numpy(), momentum.numpy() * np.asarray(expected)[:, None])


def test_empty_nodal_contact(test, device):
    """A plane can activate Q1 nodes that receive no mass from a particle on a cell face."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle(pos=(1.0, 1.25, 1.25), vel=(1.0, 0.0, 0.0), mass=1.0, radius=0.2)
    builder.add_ground_plane(height=1.1)
    model = builder.finalize(device=device)
    config = SolverImplicitMPM.Config(
        voxel_size=1.0,
        grid_type="dense",
        grid_padding=1,
        velocity_basis="Q1",
        collider_basis="Q1",
        air_drag=0.0,
        solver="gs",
        max_iterations=5,
    )
    solver = SolverImplicitMPM(model, config)
    state = model.state()
    solver.step(state, state, None, None, 0.01)
    test.assertTrue(np.isfinite(state.particle_q.numpy()).all())
    test.assertTrue(np.isfinite(state.particle_qd.numpy()).all())
    test.assertTrue(np.isfinite(solver._scratchpad.impulse_field.dof_values.numpy()).all())


def test_massless_particle_advection(test, device):
    """Preserve prescribed boundary motion even when several particles share a grid cell."""
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particles(
        pos=[(0.025, 0.025, 0.025), (0.075, 0.025, 0.025), (0.025, 0.075, 0.025), (0.075, 0.075, 0.025)],
        vel=[(0.0, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, -0.25, 0.0), (0.0, 0.0, -1.0)],
        mass=[0.0, 0.0, 0.0, 0.1],
        radius=[0.025] * 4,
    )
    model = builder.finalize(device=device)
    flags = model.particle_flags.numpy()
    flags[2] &= ~int(newton.ParticleFlags.ACTIVE)
    model.particle_flags.assign(flags)
    dt = 1.0 / 128.0
    for integration in ("pic", "gimp", "cell"):
        with test.subTest(integration=integration):
            config = SolverImplicitMPM.Config(
                voxel_size=0.1, grid_type="dense", integration_scheme=integration, solver="gs", max_iterations=4
            )
            solver = SolverImplicitMPM(model, config)
            src, dst = model.state(), model.state()
            grad = np.zeros((4, 3, 3), dtype=np.float32)
            grad[1, 1, 0] = 0.125
            src.mpm.particle_qd_grad.assign(grad)
            pos = src.particle_q.numpy()[:3].copy()
            vel = src.particle_qd.numpy()[:3].copy()
            # The in-place step also exercises the particle speed limit.
            for limit in (1.0, 0.125):
                model.particle_max_velocity = limit
                solver.step(src, dst, None, None, dt)
                vel[1, 1] = min(vel[1, 1], limit)
                pos[1] += dt * vel[1]
                np.testing.assert_array_equal(dst.particle_q.numpy()[:3], pos)
                np.testing.assert_array_equal(dst.particle_qd.numpy()[:3], vel)
                np.testing.assert_array_equal(dst.mpm.particle_qd_grad.numpy()[:3], grad[:3])
                src = dst


class TestImplicitMPMTransfers(unittest.TestCase):
    pass


for func in (test_empty_velocity_node, test_empty_nodal_contact, test_massless_particle_advection):
    add_function_test(TestImplicitMPMTransfers, func.__name__, func, devices=get_test_devices(mode="basic"))


if __name__ == "__main__":
    unittest.main()
