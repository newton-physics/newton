# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test VBD membrane plasticity under loading, unloading, and state changes."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.vbd.membrane_plasticity import BOUND_LIMITED, ELASTIC_FAST_PATH, INVALID
from newton.solvers.experimental.coupled import SolverCoupled
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _triangle_builder(mass, tri_ke, tri_ka, *, yield_strain=math.inf, bounds=(0.0, math.inf)):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    attributes = None
    if yield_strain != math.inf or bounds != (0.0, math.inf):
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        attributes = {
            "vbd:tri_membrane_yield_strain": yield_strain,
            "vbd:tri_membrane_plastic_stretch_bounds": wp.vec2(*bounds),
        }
    origin = builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0)
    tip = builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=mass)
    transverse = builder.add_particle(pos=(0.0, 1.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0)
    area = builder.add_triangle(
        origin, tip, transverse, tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=0.0, custom_attributes=attributes
    )
    builder.color()
    return builder, tip, area


def test_vbd_elastic_membrane_uniaxial_unload(test, device):
    """Recover the original length after loading and unloading an elastic triangle."""
    _uniaxial_unload(test, device)


def test_vbd_plastic_membrane_uniaxial_unload(test, device, *, particle_enable_tile_solve=True):
    """Commit the plastic metric after the elastic solve and retain the predicted residual stretch."""
    _uniaxial_unload(test, device, yield_strain=0.02, particle_enable_tile_solve=particle_enable_tile_solve)


def _uniaxial_unload(test, device, *, yield_strain=math.inf, particle_enable_tile_solve=True):
    peak_log_strain = 0.06
    dt = 0.1
    mass = 0.1
    tri_ke = 500.0
    tri_ka = 1000.0
    builder, tip, area = _triangle_builder(mass, tri_ke, tri_ka, yield_strain=yield_strain)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=4, particle_enable_tile_solve=particle_enable_tile_solve)
    test.assertEqual(solver.use_particle_tile_solve, model.device.is_cuda and particle_enable_tile_solve)
    state, other = model.state(), model.state()
    plastic = math.isfinite(yield_strain)
    identity = (1.0, 0.0, 1.0)

    # With the transverse stretch held at one, the NH axial force is
    # -axial_stiffness * (length - 1) for this unit reference length.
    axial_stiffness = area * (2.0 * tri_ke + tri_ka)
    inertia = mass / dt**2
    position_atol = 2.0e-6
    previous_target = 1.0

    for step, log_strain in enumerate((0.01, peak_log_strain), start=1):
        with test.subTest(log_strain=log_strain):
            target_length = math.exp(log_strain)
            state.particle_qd.zero_()
            # Balance the analytic membrane force and the implicit Euler inertia at the target.
            axial_load = axial_stiffness * (target_length - 1.0) + inertia * (target_length - previous_target)
            previous_target = target_length
            state.particle_f[tip : tip + 1].fill_(wp.vec3(axial_load, 0.0, 0.0))
            solver.step(state, other, None, None, dt)
            if plastic:
                np.testing.assert_allclose(state.vbd.tri_membrane_plastic_metric.numpy()[0], identity, atol=0, rtol=0)
                if step == 1:
                    test.assertEqual(int(solver._membrane_plasticity_status.numpy()[0]), ELASTIC_FAST_PATH)
                expected = (math.exp(2.0 * max(0.0, log_strain - yield_strain)), 0.0, 1.0)
                np.testing.assert_allclose(
                    other.vbd.tri_membrane_plastic_metric.numpy()[0], expected, atol=position_atol, rtol=0.0
                )
            state, other = other, state
            tip_position = state.particle_q.numpy()[tip]
            np.testing.assert_allclose(tip_position, (target_length, 0.0, 0.0), atol=position_atol, rtol=0.0)

    # Release from the peak at zero velocity. Stiffness dominates inertia for this
    # step size, so implicit Euler also damps the small remaining free oscillation.
    state.particle_qd.zero_()
    rest_length = math.exp(max(0.0, peak_log_strain - yield_strain))
    effective_stiffness = axial_stiffness / rest_length**2
    expected_first_unloaded_length = (inertia * float(tip_position[0]) + effective_stiffness * rest_length) / (
        inertia + effective_stiffness
    )
    for step in range(5):
        state.clear_forces()
        solver.step(state, other, None, None, dt)
        state, other = other, state
        if step == 0:
            test.assertAlmostEqual(
                float(state.particle_q.numpy()[tip, 0]), expected_first_unloaded_length, delta=position_atol
            )

    np.testing.assert_allclose(state.particle_q.numpy()[tip], (rest_length, 0.0, 0.0), atol=position_atol, rtol=0.0)
    if plastic:
        np.testing.assert_allclose(
            state.vbd.tri_membrane_plastic_metric.numpy()[0], (rest_length**2, 0.0, 1.0), atol=position_atol, rtol=0.0
        )
        solver.reset(state, flags=newton.StateFlags.PARTICLE_QD)
        np.testing.assert_allclose(
            state.vbd.tri_membrane_plastic_metric.numpy()[0], (rest_length**2, 0.0, 1.0), atol=position_atol, rtol=0.0
        )
        solver.reset(state, flags=newton.StateFlags.PARTICLE_Q)
        np.testing.assert_allclose(state.vbd.tri_membrane_plastic_metric.numpy()[0], identity, atol=0, rtol=0)


def test_vbd_membrane_plasticity_rejects_energy_increase(test, device):
    """Reject a bounded candidate that raises NH energy and accept the unconstrained projection."""
    for bounded in (False, True):
        with test.subTest(bounded=bounded):
            upper = 1.08
            bounds = (0.0, upper) if bounded else (0.0, math.inf)
            builder, _, _ = _triangle_builder(0.0, 1.0, 1.0, yield_strain=0.004, bounds=bounds)
            model = builder.finalize(device=device)
            solver = newton.solvers.SolverVBD(model, iterations=2)
            state, other = model.state(), model.state()
            old = (upper**2, 0.0, 1.0)
            state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(*old))
            trial = np.array((0.012, -0.003))
            state.particle_q.assign(
                np.array(
                    ((0.0, 0.0, 0.0), (upper * np.exp(trial[0]), 0.0, 0.0), (0.0, np.exp(trial[1]), 0.0)),
                    dtype=np.float32,
                )
            )
            solver.step(state, other, None, None, 0.1)
            expected = old
            if not bounded:
                delta = trial * (1.0 - 0.004 / np.linalg.norm(trial))
                expected = (upper**2 * np.exp(2.0 * delta[0]), 0.0, np.exp(2.0 * delta[1]))
            np.testing.assert_allclose(other.vbd.tri_membrane_plastic_metric.numpy()[0], expected, atol=2.0e-6, rtol=0)
            test.assertEqual(int(solver._membrane_plasticity_status.numpy()[0]), 2 if bounded else 0)


def test_vbd_membrane_plasticity_commits_bounded_history(test, device):
    """Commit the clipped metric at either stretch bound when the membrane energy decreases."""
    lower, upper = 0.9, 1.1
    yield_strain = 0.02
    builder, tip, _ = _triangle_builder(0.0, 1.0, 1.0, yield_strain=yield_strain, bounds=(lower, upper))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    for stretch, bound in ((0.8, lower), (1.2, upper)):
        with test.subTest(stretch=stretch, bound=bound):
            state, other = model.state(), model.state()
            positions = state.particle_q.numpy()
            positions[tip, 0] = stretch
            state.particle_q.assign(positions)
            solver.step(state, other, None, None, 0.1)

            np.testing.assert_array_equal(state.vbd.tri_membrane_plastic_metric.numpy()[0], (1.0, 0.0, 1.0))
            metric = other.vbd.tri_membrane_plastic_metric.numpy()[0]
            np.testing.assert_allclose(metric, (bound**2, 0.0, 1.0), atol=2.0e-6, rtol=0.0)
            test.assertEqual(int(solver._membrane_plasticity_status.numpy()[0]), BOUND_LIMITED)

            # With unit transverse stretch, the NH energy is proportional to (elastic_stretch - 1)^2.
            elastic_stretch = float(positions[tip, 0]) / math.sqrt(float(metric[0]))
            test.assertLess((elastic_stretch - 1.0) ** 2, (float(positions[tip, 0]) - 1.0) ** 2)


def test_vbd_membrane_plasticity_rounded_bounds(test, device):
    """Reject a stored metric whose small principal stretch falls below the configured bound."""
    builder, _, _ = _triangle_builder(0.0, 1.0, 1.0, yield_strain=0.0, bounds=(0.97, math.inf))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    y = 0.8 / math.sqrt(2.0)
    # At 45 degrees the small eigenvalue is the difference of two nearly equal entries.
    # For the larger load, float32 packing reduces it from 0.97**2 to 0.5.
    for x, expected_status in ((1.0, BOUND_LIMITED), (2235.3359375, INVALID)):
        with test.subTest(x=x):
            state, other = model.state(), model.state()
            other.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(4.0, 0.0, 4.0))
            state.particle_q.assign(np.array([[0, 0, 0], [x, -y, 0], [x, y, 0]], dtype=np.float32))
            solver.step(state, other, None, None, 0.1)
            metric = other.vbd.tri_membrane_plastic_metric.numpy()[0]
            if expected_status == INVALID:
                np.testing.assert_array_equal(metric, state.vbd.tri_membrane_plastic_metric.numpy()[0])
            else:
                a, b, d = metric.astype(np.float64)
                stretches = np.sqrt(np.linalg.eigvalsh([[a, b], [b, d]]))
                np.testing.assert_allclose(stretches, (0.97, math.sqrt(2.0)), atol=1.0e-6, rtol=0.0)
            test.assertEqual(int(solver._membrane_plasticity_status.numpy()[0]), expected_status)


def test_vbd_membrane_plasticity_parameter_lifetime(test, device):
    """Check that solvers retain their material settings and tightening bounds preserves existing history."""
    builder, tip, _ = _triangle_builder(0.0, 1.0, 1.0, bounds=(0.9, 1.1))
    model = builder.finalize(device=device)
    elastic = newton.solvers.SolverVBD(model, iterations=1)
    model.vbd.tri_membrane_yield_strain.fill_(0.02)
    bounded = newton.solvers.SolverVBD(model, iterations=1)
    model.vbd.tri_membrane_yield_strain.fill_(0.04)
    model.vbd.tri_membrane_plastic_stretch_bounds.fill_(wp.vec2(0.9, 1.25))
    rebuilt = newton.solvers.SolverVBD(model, iterations=1)

    # The smaller load isolates the threshold. The larger one reaches only the original bound.
    for stretch in (1.08, 1.2):
        for solver, threshold, limit in ((elastic, math.inf, 1.1), (bounded, 0.02, 1.1), (rebuilt, 0.04, 1.25)):
            with test.subTest(stretch=stretch, threshold=threshold):
                state, other = model.state(), model.state()
                state.particle_q[tip : tip + 1].fill_(wp.vec3(stretch, 0.0, 0.0))
                solver.step(state, other, None, None, 0.1)
                expected = min(limit, max(1.0, stretch * math.exp(-threshold)))
                np.testing.assert_allclose(
                    other.vbd.tri_membrane_plastic_metric.numpy()[0], (expected**2, 0.0, 1.0), atol=2.0e-6
                )

    lower, upper = 0.97, 1.03
    model.vbd.tri_membrane_plastic_stretch_bounds.fill_(wp.vec2(lower, upper))
    tightened = newton.solvers.SolverVBD(model, iterations=1)
    for stretch, bound in ((0.9, lower), (1.2, upper)):
        with test.subTest(stretch=stretch, bound=bound):
            state, other = model.state(), model.state()
            state.particle_q[tip : tip + 1].fill_(wp.vec3(stretch, 0.0, 0.0))
            rebuilt.step(state, other, None, None, 0.1)
            previous = other.vbd.tri_membrane_plastic_metric.numpy()[0].copy()
            expected = stretch * math.exp(0.04 if stretch < 1.0 else -0.04)
            np.testing.assert_allclose(previous, (expected**2, 0.0, 1.0), atol=2.0e-6, rtol=0.0)

            # Holding the deformation at yield must not retroactively clip the old metric.
            tightened.step(other, state, None, None, 0.1)
            np.testing.assert_array_equal(state.vbd.tri_membrane_plastic_metric.numpy()[0], previous)

            tightened.reset(state, flags=newton.StateFlags.PARTICLE_Q)
            np.testing.assert_array_equal(state.particle_q.numpy()[tip], (1.0, 0.0, 0.0))
            np.testing.assert_array_equal(state.vbd.tri_membrane_plastic_metric.numpy()[0], (1.0, 0.0, 1.0))
            state.particle_q[tip : tip + 1].fill_(wp.vec3(stretch, 0.0, 0.0))
            tightened.step(state, other, None, None, 0.1)
            np.testing.assert_allclose(
                other.vbd.tri_membrane_plastic_metric.numpy()[0], (bound**2, 0.0, 1.0), atol=2.0e-6, rtol=0.0
            )


def test_vbd_membrane_plasticity_invalid_configuration(test, device):
    """Reject invalid membrane plasticity parameters when constructing VBD."""
    defaults = {"mass": 0.0, "tri_ke": 1.0, "tri_ka": 1.0, "yield_strain": 0.02, "requires_grad": False}
    for overrides, message in (
        ({"yield_strain": -0.02}, "yield strains"),
        ({"yield_strain": math.nan}, "yield strains"),
        ({"bounds": (-0.1, 1.1)}, "plastic stretch bounds"),
        ({"bounds": (1.1, 1.2)}, "plastic stretch bounds"),
        ({"bounds": (0.8, 0.9)}, "plastic stretch bounds"),
        ({"bounds": (0.9, math.nan)}, "plastic stretch bounds"),
        ({"tri_ke": -0.5}, "nonnegative stiffnesses"),
        ({"tri_ka": math.inf}, "finite, nonnegative stiffnesses"),
        ({"tri_ke": 0.0, "tri_ka": 0.0}, "positive bulk stiffness"),
        ({"requires_grad": True}, "does not support differentiation"),
    ):
        with test.subTest(**overrides):
            parameters = defaults | overrides
            requires_grad = parameters.pop("requires_grad")
            builder, _, _ = _triangle_builder(**parameters)
            model = builder.finalize(device=device, requires_grad=requires_grad)
            with test.assertRaisesRegex(ValueError, message):
                newton.solvers.SolverVBD(model, iterations=2)


def test_vbd_membrane_plasticity_multiworld(test, device):
    """Isolate yielding and masked resets across worlds, including mutable masks in CUDA graph replay."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for threshold in (0.02, 0.04, math.inf):
        triangle, _, _ = _triangle_builder(0.1, 500.0, 1000.0, yield_strain=threshold)
        builder.add_world(triangle)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=4)
    state, other = model.state(), model.state()
    rest_positions = model.particle_q.numpy()
    worlds = model.particle_world.numpy()
    tips = model.tri_indices.numpy()[:, 1]
    np.testing.assert_array_equal(worlds[tips], (0, 1, 2))
    np.testing.assert_allclose(model.vbd.tri_membrane_yield_strain.numpy(), (0.02, 0.04, math.inf))

    identity = (1.0, 0.0, 1.0)
    metrics = np.tile(identity, (3, 1))
    for log_strain, plastic_log_strain in (
        ((0.06, 0.01, 0.06), (0.04, 0.0, 0.0)),
        ((0.06, 0.07, 0.06), (0.04, 0.03, 0.0)),
    ):
        lengths = np.exp(log_strain)
        positions = rest_positions.copy()
        positions[tips, 0] = lengths
        stretch = np.sqrt(metrics[:, 0])
        forces = np.zeros_like(positions)
        # Balance the axial NH force using each world's committed plastic stretch.
        forces[tips, 0] = 1000.0 / stretch * (lengths / stretch - 1.0)
        state.particle_q.assign(positions)
        state.particle_qd.zero_()
        state.particle_f.assign(forces)
        solver.step(state, other, None, None, 0.1)
        np.testing.assert_allclose(other.particle_q.numpy()[tips, 0], lengths, atol=2.0e-6, rtol=0.0)
        np.testing.assert_allclose(state.vbd.tri_membrane_plastic_metric.numpy(), metrics, atol=2.0e-6, rtol=0.0)
        metrics[:, 0] = np.exp(2.0 * np.asarray(plastic_log_strain))
        np.testing.assert_allclose(other.vbd.tri_membrane_plastic_metric.numpy(), metrics, atol=2.0e-6, rtol=0.0)
        state, other = other, state

    expected_positions = state.particle_q.numpy().copy()
    mask_values = np.array([True, False, False, False])  # The final slot selects global particles.
    mask = wp.array(mask_values, dtype=wp.bool, device=device)
    graph = None
    if model.device.is_cuda:
        with wp.ScopedCapture(device=model.device) as capture:
            solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
        graph = capture.graph

    for world in (0, 1):
        with test.subTest(reset_world=world):
            mask_values[:] = False
            mask_values[world] = True
            mask.assign(mask_values)
            if graph is None:
                solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
            else:
                wp.capture_launch(graph)
            metrics[world] = identity
            expected_positions[worlds == world] = rest_positions[worlds == world]
            np.testing.assert_allclose(state.vbd.tri_membrane_plastic_metric.numpy(), metrics, atol=2.0e-6, rtol=0.0)
            np.testing.assert_array_equal(state.particle_q.numpy(), expected_positions)

    # A rejected reset must leave both particle fields intact.
    state.particle_qd.fill_(wp.vec3(1.0, 0.0, 0.0))
    velocities = state.particle_qd.numpy().copy()
    state.vbd.tri_membrane_plastic_metric = None
    with test.assertRaisesRegex(ValueError, "State history"):
        solver.reset(state)
    np.testing.assert_array_equal(state.particle_q.numpy(), expected_positions)
    np.testing.assert_array_equal(state.particle_qd.numpy(), velocities)


def test_vbd_membrane_plasticity_coupled_history(test, device):
    """Update VBD history and preserve XPBD-owned and unowned history through stepping and masked reset."""
    template, _, _ = _triangle_builder(0.0, 1.0, 1.0, yield_strain=0.02)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(template, 3)
    builder.color()
    model = builder.finalize(device=device)
    # Only the VBD-owned triangle needs positive bulk stiffness for plastic updates.
    model.tri_materials[1:3].zero_()
    coupled = SolverCoupled(
        model,
        entries=[
            SolverCoupled.Entry(name="plastic", solver=newton.solvers.SolverVBD, particles=[0, 1, 2]),
            SolverCoupled.Entry(name="xpbd", solver=newton.solvers.SolverXPBD, particles=[6, 7, 8]),
        ],
    )
    xpbd = coupled._entries["xpbd"]
    xpbd_metrics = [entry_state.vbd.tri_membrane_plastic_metric for entry_state in (xpbd.state_0, xpbd.state_1)]
    initial_xpbd_metrics = [metric.numpy().copy() for metric in xpbd_metrics]
    state, other = model.state(), model.state()
    positions = state.particle_q.numpy()
    positions[1, 0] = math.exp(0.035)
    state.particle_q.assign(positions)
    old_metric = np.array(((math.exp(0.04), 0.0, 1.0), (0.9, 0.0, 1.0), (1.21, 0.0, 1.0)), dtype=np.float32)
    state.vbd.tri_membrane_plastic_metric.assign(old_metric)
    coupled.step(state, other, None, None, 0.1)
    np.testing.assert_allclose(other.vbd.tri_membrane_plastic_metric.numpy(), old_metric, atol=2.0e-6, rtol=0)
    state, other = other, state
    positions[1, 0] = math.exp(0.06)
    state.particle_q.assign(positions)
    state.vbd.tri_membrane_plastic_metric[2:3].fill_(wp.vec3(1.44, 0.0, 1.0))
    coupled.step(state, other, None, None, 0.1)
    expected = old_metric.copy()
    expected[0, 0] = math.exp(0.08)
    expected[2, 0] = 1.44
    np.testing.assert_allclose(other.vbd.tri_membrane_plastic_metric.numpy(), expected, atol=2.0e-6, rtol=0)
    for metric, initial in zip(xpbd_metrics, initial_xpbd_metrics, strict=True):
        np.testing.assert_array_equal(metric.numpy(), initial)

    mask = wp.array([True, False, False, False], dtype=wp.bool, device=device)
    coupled.reset(other, world_mask=mask, flags=newton.StateFlags.PARTICLE_QD)
    np.testing.assert_allclose(other.vbd.tri_membrane_plastic_metric.numpy(), expected, atol=2.0e-6, rtol=0)
    coupled.reset(other, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(other.vbd.tri_membrane_plastic_metric.numpy(), expected, atol=2.0e-6, rtol=0)


def test_vbd_membrane_plasticity_attachment_reference(test, device):
    """Match the attachment penalty and motion of an equivalent fixed-reference membrane."""
    stretch = 1.12
    results = []
    for plastic in (False, True):
        builder, tip, _ = _triangle_builder(0.1, 500.0, 1000.0, yield_strain=0.1 if plastic else math.inf)
        body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        builder.add_attachment_particle_body(tip, body, body_point=(1.13, 0.0, 0.0))
        builder.color()
        model = builder.finalize(device=device)
        if not plastic:
            model.tri_poses.fill_(wp.mat22(1.0 / stretch, 0.0, 0.0, 1.0))
        state, other = model.state(), model.state()
        state.particle_q[tip : tip + 1].fill_(wp.vec3(stretch, 0.0, 0.0))
        if plastic:
            state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(stretch**2, 0.0, 1.0))
        solver = newton.solvers.SolverVBD(model, iterations=4)
        solver.step(state, other, None, None, 0.1)
        results.append((solver._attachment_particle_body_rho.numpy(), other.particle_q.numpy()))
    test.assertGreater(float(results[0][0][0]), 0.0)
    np.testing.assert_allclose(results[1][0], results[0][0], rtol=2.0e-6)
    np.testing.assert_allclose(results[1][1], results[0][1], atol=2.0e-6, rtol=0.0)


def test_vbd_membrane_plasticity_noncoaxial_update(test, device):
    """Evaluate the full yield criterion and preserve history on collapse."""
    threshold = 0.02
    builder, _, _ = _triangle_builder(0.0, 1.0, 1.0, yield_strain=threshold)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=2)
    state = model.state()
    stretch = np.diag((1.05, 0.93))
    axes = np.array(((0.8, -0.6), (0.6, 0.8)))
    # Rotate the triangle out of plane and translate it without changing the return map.
    rotation = np.array(((0.0, 0.0), (0.0, 1.0), (-1.0, 0.0)))
    # The near-boundary cases require the full norm even though each principal strain is below yield.
    for principal_strain in ((0.019, 0.0), (0.015, -0.015), (0.07, -0.035)):
        with test.subTest(principal_strain=principal_strain):
            strain = np.asarray(principal_strain)
            total = rotation @ np.diag(np.exp(strain)) @ axes.T @ stretch
            positions = np.vstack((np.zeros(3), total.T))
            positions += (0.6, -0.7, 0.4)
            state.particle_q.assign(positions.astype(np.float32))
            state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.05**2, 0.0, 0.93**2))
            solver.step(state, state, None, None, 0.1)

            scale = max(0.0, 1.0 - threshold / np.linalg.norm(strain))
            increment = axes @ np.diag(np.exp(2.0 * strain * scale)) @ axes.T
            expected = stretch @ increment @ stretch
            packed = expected[0, 0], expected[0, 1], expected[1, 1]
            np.testing.assert_allclose(state.vbd.tri_membrane_plastic_metric.numpy()[0], packed, atol=2.0e-6, rtol=0.0)
            test.assertEqual(int(solver._membrane_plasticity_status.numpy()[0]), 0)

    positions[2] = positions[1]
    state.particle_q.assign(positions.astype(np.float32))
    solver.step(state, state, None, None, 0.1)
    test.assertEqual(int(solver._membrane_plasticity_status.numpy()[0]), 1)
    np.testing.assert_allclose(state.vbd.tri_membrane_plastic_metric.numpy()[0], packed, atol=2.0e-6, rtol=0.0)


def test_vbd_membrane_indentation_unload(test, device):
    """Retain a dent in the yielding film while the elastic film recovers from the same displacement."""
    # A 5x5 grid leaves the center and its neighbors free to form a dent inside the fixed rim.
    size = 5
    axis = np.linspace(-0.15, 0.15, size)
    vertices = [(x, y, 0.0) for y in axis for x in axis]
    indices = []
    rim = []
    for j in range(size):
        for i in range(size):
            a = j * size + i
            if i in (0, size - 1) or j in (0, size - 1):
                rim.append(a)
            if i == size - 1 or j == size - 1:
                continue
            # Alternate the cell diagonals to keep the grid symmetric about its center.
            if (i + j) % 2:
                indices.extend((a, a + 1, a + size, a + 1, a + size + 1, a + size))
            else:
                indices.extend((a, a + 1, a + size + 1, a, a + size + 1, a + size))

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    centers = []
    for offset, threshold in ((0.0, math.inf), (0.5, 0.025)):
        start = builder.particle_count
        builder.add_cloth_mesh(
            pos=(offset, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            vertices=vertices,
            indices=indices,
            density=0.30,
            tri_ke=300.0,
            tri_ka=300.0,
            tri_kd=0.1,
            edge_ke=0.015,
            edge_kd=0.02,
            custom_attributes_triangles={"vbd:tri_membrane_yield_strain": threshold},
        )
        for index in rim:
            builder.particle_mass[start + index] = 0.0
        center = start + size * size // 2
        centers.append(center)
        builder.particle_flags[center] |= int(newton.ParticleFlags.KINEMATIC)

    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    # At 1/240 s, 48 sweeps keep the peak residual below 1e-8 during indentation and release.
    dt = 1.0 / 240.0
    solver = newton.solvers.SolverVBD(model, iterations=48)
    observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL})
    state, other = model.state(), model.state()
    control = model.control()
    targets = model.particle_q.numpy().copy()
    control.particle_target_q.assign(targets)
    graphs = []
    if model.device.is_cuda:
        # Warm the kernels on separate states, then reuse one graph for each buffer order.
        solver.step(model.state(), model.state(), control, None, dt, observables=observables)
        for source, target in ((state, other), (other, state)):
            with wp.ScopedCapture(device=device) as capture:
                solver.step(source, target, control, None, dt, observables=observables)
            graphs.append(capture.graph)

    depth = 0.05
    ramp, hold, settle = 20, 10, 260
    end = ramp + hold + settle
    residuals = wp.empty(end, dtype=float, device=device)
    for step in range(1, end + 1):
        if step <= ramp:
            t = step / ramp
            targets[centers, 2] = -depth * t**2 * (3.0 - 2.0 * t)
            control.particle_target_q.assign(targets)
        elif step == ramp + hold + 1:
            # Release after the stationary hold so the indenter imparts no velocity jump.
            np.testing.assert_allclose(state.particle_q.numpy()[centers, 2], -depth, atol=1.0e-7, rtol=0.0)
            for center in centers:
                model.particle_flags[center : center + 1].fill_(int(newton.ParticleFlags.ACTIVE))

        if graphs:
            wp.capture_launch(graphs[(step - 1) % 2])
        else:
            solver.step(state, other, control, None, dt, observables=observables)
        wp.copy(residuals, observables.solver_residual, dest_offset=step - 1, src_offset=model.world_count, count=1)
        state, other = other, state
        if step == end - 40:
            # Check depth stability over the final 1/6 s.
            previous_depths = -state.particle_q.numpy()[centers, 2]

    positions = state.particle_q.numpy()
    elastic_depth, plastic_depth = -positions[centers, 2]
    test.assertLess(float(residuals.numpy().max()), 1.0e-8)
    speeds = np.linalg.norm(state.particle_qd.numpy(), axis=1).reshape(2, -1)
    test.assertLess(float(speeds[0].max()), 2.0e-3)
    test.assertLess(float(speeds[1].max()), 1.0e-3)
    test.assertAlmostEqual(elastic_depth, previous_depths[0], delta=5.0e-4)
    test.assertAlmostEqual(plastic_depth, previous_depths[1], delta=1.0e-4)
    rest = model.particle_q.numpy().reshape(2, -1, 3)
    np.testing.assert_allclose(positions.reshape(2, -1, 3)[:, rim], rest[:, rim], atol=1.0e-7, rtol=0.0)

    test.assertLess(float(np.abs(positions[: size * size, 2]).max()), 2.0e-3)
    # A 50 mm indentation leaves about 36 mm at the center after springback.
    test.assertAlmostEqual(plastic_depth, 0.036, delta=5.0e-4)
    center = centers[1]
    neighbors = [center - 1, center + 1, center - size, center + size]
    test.assertLess(float(positions[neighbors, 2].mean()), -0.25 * plastic_depth)
    elastic, plastic = np.split(state.vbd.tri_membrane_plastic_metric.numpy(), 2)
    np.testing.assert_array_equal(elastic - (1.0, 0.0, 1.0), 0.0)
    test.assertGreater(float(np.max(np.abs(plastic - (1.0, 0.0, 1.0)))), 0.05)


class TestSolverVBDMembranePlasticity(unittest.TestCase):
    """Test the load and unload response of one VBD membrane."""


add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_elastic_membrane_uniaxial_unload",
    test_vbd_elastic_membrane_uniaxial_unload,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_plastic_membrane_uniaxial_unload",
    test_vbd_plastic_membrane_uniaxial_unload,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_plastic_membrane_uniaxial_unload_scalar",
    test_vbd_plastic_membrane_uniaxial_unload,
    devices=get_cuda_test_devices(),
    particle_enable_tile_solve=False,
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_rejects_energy_increase",
    test_vbd_membrane_plasticity_rejects_energy_increase,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_commits_bounded_history",
    test_vbd_membrane_plasticity_commits_bounded_history,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_rounded_bounds",
    test_vbd_membrane_plasticity_rounded_bounds,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_parameter_lifetime",
    test_vbd_membrane_plasticity_parameter_lifetime,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_invalid_configuration",
    test_vbd_membrane_plasticity_invalid_configuration,
    devices=[device for device in get_test_devices() if device.is_cpu],
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_multiworld",
    test_vbd_membrane_plasticity_multiworld,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_coupled_history",
    test_vbd_membrane_plasticity_coupled_history,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_attachment_reference",
    test_vbd_membrane_plasticity_attachment_reference,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_plasticity_noncoaxial_update",
    test_vbd_membrane_plasticity_noncoaxial_update,
    devices=get_test_devices(),
)
add_function_test(
    TestSolverVBDMembranePlasticity,
    "test_vbd_membrane_indentation_unload",
    test_vbd_membrane_indentation_unload,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
