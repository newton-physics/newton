# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise the same-color Hessian scaling of VBD soft self-contact."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.vbd.particle_vbd_kernels import (
    accumulate_self_contact_force_and_hessian,
    same_color_contact_hessian_scales,
)
from newton.tests.unittest_utils import NewtonTestCase, add_function_test, get_test_devices

_CONTACT_MARGIN = 0.02
_CONTACT_KE = 1000.0
_ROW_COUNT = 4


@wp.kernel
def _scales_kernel(weights: wp.array[wp.vec4], same_color: wp.array[wp.vec4], scales: wp.array[wp.vec4]):
    i = wp.tid()
    scales[i] = same_color_contact_hessian_scales(weights[i], same_color[i])


def _pressed_pair(device, mass):
    """Create a free vertex over the center vertex of a four-triangle fan with pinned corners.

    The two free vertices share four vertex-triangle contacts and no material element. Both
    are in color 0, so one VBD color pass moves both ends of every contact.
    """
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_particle(wp.vec3(0.0), wp.vec3(0.0), mass)
    builder.add_particle(wp.vec3(0.0, 0.0, 0.015), wp.vec3(0.0), mass)
    for x, y in ((0.25, 0.0), (0.0, 0.25), (-0.25, 0.0), (0.0, -0.25)):
        builder.add_particle(wp.vec3(x, y, 0.0), wp.vec3(0.0), 0.0)
    for i in range(_ROW_COUNT):
        builder.add_triangle(0, 2 + i, 2 + (i + 1) % 4, tri_ke=0.0, tri_ka=0.0, tri_kd=0.0)
    builder.set_coloring([[0, 1], [2, 4], [3, 5]])
    model = builder.finalize(device=device)
    model.soft_contact_ke = _CONTACT_KE
    model.soft_contact_kd = 0.0
    model.soft_contact_mu = 0.0
    return model


def _solver(model, hessian_scaling, iterations):
    return newton.solvers.SolverVBD(
        model,
        iterations=iterations,
        particle_enable_self_contact=True,
        particle_self_contact_hessian_scaling=hessian_scaling,
        particle_self_contact_margin=_CONTACT_MARGIN,
        particle_self_contact_gap=_CONTACT_MARGIN,
        particle_topological_contact_filter_threshold=1,
    )


def test_hessian_scales_bound_coupled_contact_blocks(test, device):
    """The scaled blocks |w_i| S B majorize the coupled blocks w_i w_j B; the blocks w_i^2 B do not."""
    rng = np.random.default_rng(5)
    trial_count = 40
    weights = np.zeros((trial_count, 4))
    same_color = np.zeros((trial_count, 4))
    for trial in range(trial_count):
        if trial % 2 == 0:
            bary = rng.dirichlet(np.ones(3))
            weights[trial] = (-bary[0], -bary[1], -bary[2], 1.0)
        else:
            s, t = rng.uniform(0.0, 1.0, size=2)
            weights[trial] = (1.0 - s, s, t - 1.0, -t)
        same_color[trial] = rng.integers(0, 2, size=4)
        same_color[trial, rng.integers(0, 4)] = 1.0
    scales = wp.zeros(trial_count, dtype=wp.vec4, device=device)
    wp.launch(
        _scales_kernel,
        dim=trial_count,
        inputs=[
            wp.array(weights, dtype=wp.vec4, device=device),
            wp.array(same_color, dtype=wp.vec4, device=device),
        ],
        outputs=[scales],
        device=device,
    )
    scales_np = scales.numpy().astype(np.float64)

    for trial in range(trial_count):
        w = weights[trial]
        moving = np.flatnonzero(same_color[trial])
        weight_sum = np.abs(w[moving]).sum()
        a = rng.normal(size=(3, 3))
        pair_matrix = a @ a.T
        coupled = np.zeros((12, 12))
        unscaled = np.zeros((12, 12))
        scaled = np.zeros((12, 12))
        for i in range(4):
            block = slice(3 * i, 3 * i + 3)
            if i not in moving:
                # A vertex that does not move in this color keeps its block.
                test.assertEqual(scales_np[trial, i], 1.0)
                continue
            test.assertAlmostEqual(scales_np[trial, i] * w[i] ** 2, abs(w[i]) * weight_sum, delta=1.0e-5)
            unscaled[block, block] = w[i] ** 2 * pair_matrix
            scaled[block, block] = scales_np[trial, i] * w[i] ** 2 * pair_matrix
            for j in moving:
                coupled[block, slice(3 * j, 3 * j + 3)] = w[i] * w[j] * pair_matrix
        tolerance = 1.0e-5 * float(np.linalg.eigvalsh(pair_matrix).max())
        test.assertGreaterEqual(float(np.linalg.eigvalsh(scaled - coupled).min()), -tolerance)
        if len(moving) >= 2:
            test.assertLess(float(np.linalg.eigvalsh(unscaled - coupled).min()), -tolerance)

    # No marked vertex means no scaling.
    disabled = wp.zeros(1, dtype=wp.vec4, device=device)
    wp.launch(
        _scales_kernel,
        dim=1,
        inputs=[
            wp.array(weights[:1], dtype=wp.vec4, device=device),
            wp.zeros(1, dtype=wp.vec4, device=device),
        ],
        outputs=[disabled],
        device=device,
    )
    np.testing.assert_array_equal(disabled.numpy(), 1.0)


def test_hessian_scaling_in_self_contact_kernel(test, device):
    """The self-contact kernel doubles the blocks of two same-color vertices and keeps every force."""
    dt = 1.0 / 600.0
    model = _pressed_pair(device, mass=1.0)
    solver = _solver(model, hessian_scaling=False, iterations=1)
    state_in, state_out = model.state(), model.state()
    solver.step(state_in, state_out, None, None, dt)
    info = solver.trimesh_collision_info
    test.assertEqual(int(info.vertex_colliding_triangles_count.numpy().sum()), _ROW_COUNT)

    responses = []
    for hessian_scaling in (False, True):
        forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        hessians = wp.zeros(model.particle_count, dtype=wp.mat33, device=device)
        wp.launch(
            accumulate_self_contact_force_and_hessian,
            dim=solver.particle_self_contact_evaluation_kernel_launch_size,
            inputs=[
                dt,
                0,
                solver.particle_q_prev,
                state_out.particle_q,
                model.particle_colors,
                model.tri_indices,
                model.edge_indices,
                info,
                solver.particle_self_contact_margin,
                model.soft_contact_ke,
                model.soft_contact_kd,
                model.soft_contact_mu,
                solver.friction_epsilon,
                solver.soft_contact_damping_bidirectional,
                solver._self_contact_edge_edge_parallel_epsilon,
                hessian_scaling,
                model.particle_flags,
                model.particle_mass,
            ],
            outputs=[forces, hessians],
            device=device,
        )
        responses.append((forces.numpy(), hessians.numpy()))
    (forces_unscaled, hessians_unscaled), (forces_scaled, hessians_scaled) = responses

    # Each of the four rows pushes the two free vertices apart with ke times the penetration.
    q = state_out.particle_q.numpy()
    push = _ROW_COUNT * _CONTACT_KE * (_CONTACT_MARGIN - float(q[1, 2] - q[0, 2]))
    test.assertGreater(push, 15.0)
    np.testing.assert_allclose(forces_unscaled[:2, 2], [-push, push], rtol=1.0e-3)
    np.testing.assert_allclose(hessians_unscaled[:2, 2, 2], _ROW_COUNT * _CONTACT_KE, rtol=1.0e-3)
    np.testing.assert_array_equal(forces_scaled, forces_unscaled)
    # The free vertices have the weights +1 and -1 in every row: S = 2 doubles their blocks.
    np.testing.assert_allclose(hessians_scaled[:2], 2.0 * hessians_unscaled[:2], rtol=1.0e-4, atol=1.0e-2)


def test_hessian_scaling_converges_same_color_pair(test, device):
    """Two light same-color vertices pressed together reach the penalty equilibrium only with the scaling.

    With the scaling the equilibrium error falls as the iteration count grows. Without it the two
    vertices overshoot together in every iteration, so more iterations do not help.
    """
    load, dt = 12.0, 1.0 / 600.0
    # Four rows of ke = 1000 N/m carry the load at a compression of load / (4 ke) = 3 mm.
    expected_distance = _CONTACT_MARGIN - load / (_ROW_COUNT * _CONTACT_KE)
    iteration_counts = (2, 5, 20, 80)
    errors = {False: [], True: []}
    for hessian_scaling in (False, True):
        for iterations in iteration_counts:
            # m / dt^2 = 36 N/m is far below the contact stiffness, so the contact couples the two solves.
            model = _pressed_pair(device, mass=1.0e-4)
            solver = _solver(model, hessian_scaling, iterations)
            state_in, state_out = model.state(), model.state()
            external = np.zeros((model.particle_count, 3), dtype=np.float32)
            external[:2, 2] = (load, -load)
            for _ in range(20):
                state_in.particle_f.assign(external)
                solver.step(state_in, state_out, None, None, dt)
                state_in, state_out = state_out, state_in
            q = state_in.particle_q.numpy()
            errors[hessian_scaling].append(abs(float(q[1, 2] - q[0, 2]) - expected_distance))
    for fewer, more in itertools.pairwise(errors[True]):
        test.assertLessEqual(more, fewer)
    test.assertLess(errors[True][-1], 1.0e-6)
    # The unscaled solve stays more than 100 times farther from the equilibrium at every count above two.
    for unscaled, scaled in zip(errors[False][1:], errors[True][1:], strict=True):
        test.assertGreater(unscaled, 100.0 * scaled)


class TestVBDSelfContactHessianScaling(NewtonTestCase):
    def setUp(self):
        self.allowOutputRegex(r"^Module .* load on device .*\n?", stream="stdout")


for fn in (
    test_hessian_scales_bound_coupled_contact_blocks,
    test_hessian_scaling_in_self_contact_kernel,
    test_hessian_scaling_converges_same_color_pair,
):
    add_function_test(TestVBDSelfContactHessianScaling, fn.__name__, fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
