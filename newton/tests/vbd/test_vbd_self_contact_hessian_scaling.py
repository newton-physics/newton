# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise the same-color Hessian scaling of VBD soft self-contact."""

import itertools
import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.vbd.particle_vbd_kernels import (
    make_accumulate_self_contact_force_and_hessian,
    same_color_contact_hessian_scales,
)
from newton.tests.unittest_utils import NewtonTestCase, add_function_test, get_test_devices

_CONTACT_MARGIN = 0.02
_CONTACT_KE = 1000.0
_ROW_COUNT = 4

_STACK_CONTACT_MARGIN = 0.008
_STACK_PARTICLE_RADIUS = 0.004
_STACK_DT = 1.0 / 480.0
_STACK_SETTLE_STEPS = 120
_STACK_REST_STEPS = 120
_JITTER_STRIDE = 16
"""Steps between the three positions of one jitter sample: 1/30 s."""
_REST_JITTER_LIMIT = 1.5e-6
"""Largest accepted rest jitter of the cloth stack [m].

The limit has a factor of at least four to each side. It comes from 444 runs of the stack
on a CPU and on a CUDA device. To stand in for the rounding differences between platforms
and for the nondeterministic CUDA summation order, most runs moved each start position by a
random offset of up to 1 um or 0.1 mm:

- with the scaling the jitter was 0.014 um to 0.37 um (the lower value is float32 rounding);
- without the scaling the jitter was 13 um to 29 um.
"""
_STEP_JITTER_LIMIT = 1.0e-6
"""Largest accepted step-to-step rest jitter of the cloth stack [m].

The jitter with a stride of one step catches a vertex that alternates between two positions
from step to step, which the stride of 1/30 s cannot see. The limit has a factor of more
than five to each side. It comes from 60 runs of the stack on a CPU and on a CUDA device,
with each start position moved by a random offset of up to 1 um or 0.1 mm:

- with the scaling the jitter was 0.015 um to 0.18 um;
- without the scaling the jitter was 5.8 um to 6.4 um.
"""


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


def _crossed_edges(device, pin_partner):
    """Create two free crossing edges 15 mm apart and a pinned triangle far away from them.

    The edges share no element and touch at their midpoints, so each edge-edge contact has
    the weights (0.5, 0.5, -0.5, -0.5). The first vertex of each edge is in color 0, so one
    VBD color pass moves one end of both edges. With ``pin_partner``, the first vertex of
    the upper edge has no mass, so it does not move although it is in color 0. The
    triangle only gives the collision detector a triangle mesh.
    """
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    for position in ((-0.1, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, -0.1, 0.015), (0.0, 0.1, 0.015)):
        builder.add_particle(wp.vec3(*position), wp.vec3(0.0), 1.0)
    if pin_partner:
        builder.particle_mass[2] = 0.0
    for position in ((1.0, 0.0, -1.0), (1.1, 0.0, -1.0), (1.0, 0.1, -1.0)):
        builder.add_particle(wp.vec3(*position), wp.vec3(0.0), 0.0)
    builder.add_triangle(4, 5, 6, tri_ke=0.0, tri_ka=0.0, tri_kd=0.0)
    builder.add_edge(-1, -1, 0, 1, edge_ke=0.0, edge_kd=0.0)
    builder.add_edge(-1, -1, 2, 3, edge_ke=0.0, edge_kd=0.0)
    builder.set_coloring([[0, 2], [1, 3, 4], [5], [6]])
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


def _first_self_contact_response(solver, state_in, state_out, dt):
    """Step the solver once and return what its first self-contact launch adds.

    Returns:
        The particle forces [N] and the particle Hessian blocks [N/m] that the first launch of
        the self-contact kernel adds to the solver's accumulators.
    """
    responses = []
    launch = wp.launch
    kernel = make_accumulate_self_contact_force_and_hessian(solver.particle_self_contact_hessian_scaling)

    def record(*args, **kwargs):
        if kwargs.get("kernel") is not kernel or responses:
            return launch(*args, **kwargs)
        before = [output.numpy().copy() for output in kwargs["outputs"]]
        result = launch(*args, **kwargs)
        responses.append([output.numpy() - start for output, start in zip(kwargs["outputs"], before, strict=True)])
        return result

    with mock.patch.object(wp, "launch", record):
        solver.step(state_in, state_out, None, None, dt)
    return responses[0]


def _self_contact_responses(make_model):
    """Return the first self-contact response without and with the scaling, and the solver of the latter."""
    responses = []
    for hessian_scaling in (False, True):
        model = make_model()
        solver = _solver(model, hessian_scaling, iterations=1)
        responses.append(_first_self_contact_response(solver, model.state(), model.state(), 1.0 / 600.0))
    return responses, solver


def test_hessian_scaling_in_self_contact_kernel(test, device):
    """The self-contact kernel doubles the blocks of two same-color vertices and keeps every force.

    Covers vertex-triangle and edge-edge contacts, and a same-color contact vertex that is
    pinned and therefore keeps the blocks of its partners unscaled.
    """
    # Vertex-triangle contacts.
    responses, solver = _self_contact_responses(lambda: _pressed_pair(device, mass=1.0))
    info = solver.trimesh_collision_info
    test.assertEqual(int(info.vertex_colliding_triangles_count.numpy().sum()), _ROW_COUNT)
    test.assertEqual(int(info.edge_colliding_edges_count.numpy().sum()), 0)
    (forces_unscaled, hessians_unscaled), (forces_scaled, hessians_scaled) = responses

    # The first launch sees the start state: the free vertices are 15 mm apart. Each of the four
    # rows pushes them apart with ke times the penetration.
    push = _ROW_COUNT * _CONTACT_KE * (_CONTACT_MARGIN - 0.015)
    np.testing.assert_allclose(forces_unscaled[:2, 2], [-push, push], rtol=1.0e-3)
    np.testing.assert_allclose(hessians_unscaled[:2, 2, 2], _ROW_COUNT * _CONTACT_KE, rtol=1.0e-3)
    np.testing.assert_allclose(forces_scaled, forces_unscaled, rtol=1.0e-6, atol=1.0e-6)
    # The free vertices have the weights +1 and -1 in every row: S = 2 doubles their blocks.
    np.testing.assert_allclose(hessians_scaled[:2], 2.0 * hessians_unscaled[:2], rtol=1.0e-4, atol=1.0e-2)

    # Edge-edge contacts: each edge sees the other one, and color 0 moves vertices 0 and 2.
    responses, solver = _self_contact_responses(lambda: _crossed_edges(device, pin_partner=False))
    info = solver.trimesh_collision_info
    test.assertEqual(int(info.edge_colliding_edges_count.numpy().sum()), 2)
    test.assertEqual(int(info.vertex_colliding_triangles_count.numpy().sum()), 0)
    (forces_unscaled, hessians_unscaled), (forces_scaled, hessians_scaled) = responses

    # Each edge end carries half of ke times the penetration, with the block (1/2)^2 ke.
    push = 0.5 * _CONTACT_KE * (_CONTACT_MARGIN - 0.015)
    np.testing.assert_allclose(forces_unscaled[[0, 2], 2], [-push, push], rtol=1.0e-3)
    np.testing.assert_allclose(hessians_unscaled[[0, 2], 2, 2], 0.25 * _CONTACT_KE, rtol=1.0e-3)
    np.testing.assert_allclose(forces_scaled, forces_unscaled, rtol=1.0e-6, atol=1.0e-6)
    # Two same-color vertices with |w| = 1/2 give S = 1, which doubles their blocks.
    np.testing.assert_allclose(hessians_scaled, 2.0 * hessians_unscaled, rtol=1.0e-4, atol=1.0e-2)

    # A pinned same-color vertex does not move, so the contact has one moving vertex in the
    # color and every block keeps its size.
    responses, _ = _self_contact_responses(lambda: _crossed_edges(device, pin_partner=True))
    (forces_unscaled, hessians_unscaled), (forces_scaled, hessians_scaled) = responses
    np.testing.assert_allclose(hessians_unscaled[0, 2, 2], 0.25 * _CONTACT_KE, rtol=1.0e-3)
    np.testing.assert_allclose(forces_scaled, forces_unscaled, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(hessians_scaled, hessians_unscaled, rtol=1.0e-6, atol=1.0e-6)


def test_hessian_scaling_converges_same_color_pair(test, device):
    """Two light same-color vertices pressed together reach the penalty equilibrium only with the scaling.

    With the scaling the equilibrium error falls as the iteration count grows. Without it the two
    vertices overshoot together in every iteration, so they stay far from the equilibrium.
    """
    load, dt = 12.0, 1.0 / 600.0
    # Four rows of ke = 1000 N/m carry the load at a compression of load / (4 ke) = 3 mm.
    expected_distance = _CONTACT_MARGIN - load / (_ROW_COUNT * _CONTACT_KE)
    iteration_counts = (2, 20)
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
    # The unscaled solve stays more than 100 times farther from the equilibrium at 20 iterations.
    for unscaled, scaled in zip(errors[False][1:], errors[True][1:], strict=True):
        test.assertGreater(unscaled, 100.0 * scaled)


def _resting_cloth_stack():
    """Create three free cloth sheets that lie on each other and on a ground plane.

    Each sheet is smaller than the sheet below it, turned by 4 degrees and moved sideways,
    so that every vertex has a triangle below it and no two contact edges are parallel.
    The sheets start 0.1 mm above the distance at which contact starts.

    Returns:
        The model builder and the particle index range ``(begin, end)`` of each sheet,
        from the lowest sheet to the highest.
    """
    builder = newton.ModelBuilder()
    sheets = []
    for sheet in range(3):
        cell = 0.075 - 0.009 * sheet
        rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(np.radians(4.0 * sheet)))
        corner = wp.quat_rotate(rot, wp.vec3(-2.0 * cell, -2.0 * cell, 0.0))
        begin = builder.particle_count
        builder.add_cloth_grid(
            pos=wp.vec3(corner[0] + 0.003 * sheet, corner[1] + 0.002 * sheet, 0.0041 + 0.0081 * sheet),
            rot=rot,
            vel=wp.vec3(0.0),
            dim_x=4,
            dim_y=4,
            cell_x=cell,
            cell_y=cell,
            mass=0.002,
            tri_ke=2000.0,
            tri_ka=2000.0,
            tri_kd=0.05,
            edge_ke=0.02,
            edge_kd=0.00005,
            particle_radius=_STACK_PARTICLE_RADIUS,
        )
        sheets.append((begin, builder.particle_count))
    builder.add_ground_plane()
    builder.color(include_bending=True)
    return builder, sheets


def _simulate_resting_cloth_stack(builder, device, hessian_scaling):
    """Let the cloth stack settle, then return the particle positions of every rest step [m]."""
    model = builder.finalize(device=device)
    # m / dt^2 = 461 N/m is far below the contact stiffness, so each contact couples its vertices.
    model.soft_contact_ke = 30000.0
    model.soft_contact_kd = 0.1
    model.soft_contact_mu = 0.5
    solver = newton.solvers.SolverVBD(
        model,
        iterations=10,
        particle_enable_self_contact=True,
        particle_self_contact_hessian_scaling=hessian_scaling,
        particle_self_contact_margin=_STACK_CONTACT_MARGIN,
        particle_self_contact_gap=_STACK_CONTACT_MARGIN,
    )
    pipeline = newton.CollisionPipeline(model, soft_contact_gap=_STACK_CONTACT_MARGIN)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    control = model.control()
    positions = []
    for step in range(_STACK_SETTLE_STEPS + _STACK_REST_STEPS):
        state_in.clear_forces()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, control, contacts, _STACK_DT)
        state_in, state_out = state_out, state_in
        if step >= _STACK_SETTLE_STEPS - 1:
            positions.append(state_in.particle_q.numpy().astype(np.float64))
    return np.stack(positions)


def _rest_jitter(positions, stride):
    """Return the RMS distance of each vertex from the midpoint of its earlier and later position [m].

    The earlier and the later position are ``stride`` steps away. A vertex that does not move
    or that moves at a constant velocity has no distance from this midpoint.
    """
    offset = positions[stride:-stride] - 0.5 * (positions[: -2 * stride] + positions[2 * stride :])
    return float(np.sqrt(np.mean(np.sum(offset * offset, axis=-1))))


def test_hessian_scaling_keeps_resting_cloth_stack_quiet(test, device):
    """A resting cloth stack does not jitter with the scaling."""
    builder, sheets = _resting_cloth_stack()
    positions = _simulate_resting_cloth_stack(builder, device, hessian_scaling=True)
    test.assertTrue(np.isfinite(positions).all())

    # The stack rests in contact: the lowest sheet is on the ground, and each sheet is one
    # contact margin above the sheet below it.
    heights = [float(positions[-1, begin:end, 2].mean()) for begin, end in sheets]
    test.assertGreater(heights[0], _STACK_PARTICLE_RADIUS - 0.3e-3)
    test.assertLess(heights[0], _STACK_PARTICLE_RADIUS + 0.05e-3)
    for lower, upper in itertools.pairwise(heights):
        test.assertGreater(upper - lower, _STACK_CONTACT_MARGIN - 0.2e-3)
        test.assertLess(upper - lower, _STACK_CONTACT_MARGIN + 0.05e-3)

    test.assertLess(_rest_jitter(positions, _JITTER_STRIDE), _REST_JITTER_LIMIT)
    test.assertLess(_rest_jitter(positions, 1), _STEP_JITTER_LIMIT)


class TestVBDSelfContactHessianScaling(NewtonTestCase):
    def setUp(self):
        self.allowOutputRegex(r"^Module .* load on device .*\n?", stream="stdout")


class TestVBDSelfContactHessianScalingRestingStack(NewtonTestCase):
    """The resting cloth stack, the most expensive scenario, in its own class so it runs in parallel."""

    def setUp(self):
        self.allowOutputRegex(r"^Module .* load on device .*\n?", stream="stdout")


for fn in (
    test_hessian_scales_bound_coupled_contact_blocks,
    test_hessian_scaling_in_self_contact_kernel,
    test_hessian_scaling_converges_same_color_pair,
):
    add_function_test(TestVBDSelfContactHessianScaling, fn.__name__, fn, devices=get_test_devices())
add_function_test(
    TestVBDSelfContactHessianScalingRestingStack,
    test_hessian_scaling_keeps_resting_cloth_stack_quiet.__name__,
    test_hessian_scaling_keeps_resting_cloth_stack_quiet,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
