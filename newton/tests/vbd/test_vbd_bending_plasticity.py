# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise VBD bending plasticity with a two-triangle hinge fixture."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverVBD, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM, SolverCoupledProxy
from newton.tests.unittest_utils import add_function_test, get_test_devices

devices = get_test_devices()
cpu_devices = [device for device in devices if device.is_cpu]


def _plastic_hinge_points(angle):
    return np.array(
        [[0.0, 1.0, 0.0], [0.0, -math.cos(angle), -math.sin(angle)], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float32,
    )


def _plastic_hinge_builder(*, yield_angle=0.2, yield_strain=math.inf, scale=1.0, aspect=1.0):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverVBD.register_custom_attributes(builder)
    for point in _plastic_hinge_points(0.0) * np.array([scale, scale * aspect, scale * aspect]):
        builder.add_particle(wp.vec3(point), wp.vec3(0.0), 0.0)
    for face in ((0, 2, 3), (1, 3, 2)):
        builder.add_triangle(
            *face,
            tri_ke=1.0 if math.isfinite(yield_strain) else 0.0,
            tri_ka=0.0,
            tri_kd=0.0,
            custom_attributes={"vbd:tri_membrane_yield_strain": yield_strain},
        )
    builder.add_edge(
        0, 1, 2, 3, rest=0.0, edge_ke=1.0, edge_kd=0.0, custom_attributes={"vbd:edge_bending_yield_angle": yield_angle}
    )
    return builder


def _make_plastic_hinge(device):
    builder = _plastic_hinge_builder()
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    solver = SolverVBD(model, iterations=1, particle_enable_tile_solve=False)
    return model, solver, model.state(), model.state()


def _step_plastic_hinge(solver, state_in, state_out, angle):
    state_in.particle_q.assign(_plastic_hinge_points(angle))
    solver.step(state_in, state_out, None, None, 1.0 / 240.0)


def _bending_plasticity_loading(test, device):
    """Verify yield limits and state-local material history on one hinge."""
    builder = _plastic_hinge_builder()
    builder.particle_mass[1] = 1.0
    for opposite, stiffness, threshold in ((0, 1.0, 0.0), (0, 1.0, math.inf), (-1, 1.0, 0.2), (0, 0.0, 0.2)):
        builder.add_edge(
            opposite,
            1,
            2,
            3,
            rest=0.0,
            edge_ke=stiffness,
            edge_kd=0.0,
            custom_attributes={"vbd:edge_bending_yield_angle": threshold},
        )
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    model.particle_flags.zero_()
    solver = SolverVBD(model, iterations=1, particle_enable_tile_solve=False)
    a, b = model.state(), model.state()
    a.vbd.edge_plastic_angle.assign(np.array([0.0, 0.0, 0.0, 0.3, 0.5], dtype=np.float32))
    for angle, expected in ((0.1, 0.0), (1.0, 0.8), (1.0, 0.8), (0.8, 0.8), (-1.0, -0.8), (-1.0, -0.8)):
        with test.subTest(angle=angle, expected=expected):
            _step_plastic_hinge(solver, a, b, angle)
            np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [expected, angle, 0.0, 0.3, 0.5], atol=1.0e-6)
            a, b = b, a
    np.testing.assert_array_equal(model.edge_rest_angle.numpy(), np.zeros(model.edge_count))
    retained = a.vbd.edge_plastic_angle.numpy().copy()
    solver.step(a, a, None, None, 1.0 / 240.0)
    np.testing.assert_array_equal(a.vbd.edge_plastic_angle.numpy(), retained)
    fresh_a, fresh_b = model.state(), model.state()
    _step_plastic_hinge(solver, fresh_a, fresh_b, 0.1)
    np.testing.assert_allclose(fresh_b.vbd.edge_plastic_angle.numpy(), [0.0, 0.1, 0.0, 0.0, 0.0], atol=1.0e-6)
    np.testing.assert_array_equal(a.vbd.edge_plastic_angle.numpy(), retained)
    a.particle_q.zero_()
    solver.step(a, b, None, None, 1.0 / 240.0)
    np.testing.assert_array_equal(b.vbd.edge_plastic_angle.numpy(), retained)


def _bending_plasticity_parameter_lifetime(test, device):
    """Apply edits only on reconstruction and retain the crease in the existing state."""
    builder = _plastic_hinge_builder(yield_angle=0.2)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    solver = SolverVBD(model, iterations=1)
    state = model.state()
    dt = 1.0 / 240.0
    solver.step(state, state, None, None, dt)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, state, None, None, dt)

    model.vbd.edge_bending_yield_angle.fill_(math.inf)
    state.particle_q.assign(_plastic_hinge_points(1.0))
    if device.is_cuda:
        wp.capture_launch(capture.graph)
    else:
        solver.step(state, state, None, None, dt)
    np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.8], atol=1.0e-6)

    model.vbd.edge_bending_yield_angle.fill_(math.pi)
    frozen = SolverVBD(model, iterations=1)
    model.vbd.edge_bending_yield_angle.assign(np.array([0.3], dtype=np.float32))
    state.particle_q.assign(_plastic_hinge_points(0.0))
    frozen.step(state, state, None, None, dt)
    np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.8], atol=1.0e-6)

    rebuilt = SolverVBD(model, iterations=1)
    rebuilt.step(state, state, None, None, dt)
    np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.3], atol=1.0e-6)


def _bending_plasticity_with_membrane(test, device):
    """Yield independently or together and carry disabled histories through buffered steps."""
    for scale, aspect, membrane, bending in (
        (1.0, 1.0, False, False),
        (1.0, 1.0, True, False),
        (1.0, 1.0, False, True),
        (1.0, 1.0, True, True),
        (5.0e-4, 1.0, True, True),
        (1.0, 0.005, True, True),
    ):
        with test.subTest(scale=scale, aspect=aspect, membrane=membrane, bending=bending):
            builder = _plastic_hinge_builder(
                yield_angle=0.2 if bending else math.inf,
                yield_strain=0.02 if membrane else math.inf,
                scale=scale,
                aspect=aspect,
            )
            builder.color(include_bending=True)
            model = builder.finalize(device=device)
            solver = SolverVBD(model, iterations=1)
            state, other = model.state(), model.state()
            if not membrane:
                state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.25, 0.125, 1.0))
                other.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.5, 0.0, 1.0))
            if not bending:
                state.vbd.edge_plastic_angle.fill_(0.25)
                other.vbd.edge_plastic_angle.fill_(-0.5)
            state.particle_q.assign(
                (_plastic_hinge_points(0.8) * np.array([1.2 * scale, scale * aspect, scale * aspect])).astype(
                    np.float32
                )
            )
            if device.is_cuda and not (membrane or bending):
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state, other, None, None, 0.01)
                wp.capture_launch(capture.graph)
            else:
                solver.step(state, other, None, None, 0.01)
            metrics = other.vbd.tri_membrane_plastic_metric.numpy()
            if membrane:
                np.testing.assert_allclose(metrics[:, 0] + metrics[:, 2], 1.0 + 1.2**2 * math.exp(-0.04), atol=2.0e-6)
            else:
                np.testing.assert_array_equal(metrics, [(1.25, 0.125, 1.0)] * 2)
            expected_angle = (0.6 if aspect >= 0.01 else 0.0) if bending else 0.25
            np.testing.assert_allclose(other.vbd.edge_plastic_angle.numpy(), [expected_angle], atol=1.0e-6)


def _bending_plasticity_springback(test, device):
    """Recover the elastic part of a released crease with the actual bending forces."""
    builder = _plastic_hinge_builder()
    builder.particle_mass[1] = 1.0
    builder.edge_bending_properties[0] = (100.0, 20.0)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    model.particle_flags.assign(np.zeros(4, dtype=np.int32))
    solver = SolverVBD(model, iterations=4, particle_enable_tile_solve=device.is_cuda)
    a, b = model.state(), model.state()
    _step_plastic_hinge(solver, a, b, 1.0)
    a, b = b, a
    np.testing.assert_allclose(a.vbd.edge_plastic_angle.numpy(), [0.8], atol=1.0e-6)
    model.particle_flags.assign(np.full(4, int(newton.ParticleFlags.ACTIVE), dtype=np.int32))
    model.vbd.edge_bending_yield_angle.fill_(math.inf)
    elastic_solver = SolverVBD(model, iterations=4, particle_enable_tile_solve=device.is_cuda)
    elastic_a, elastic_b = model.state(), model.state()
    elastic_a.particle_q.assign(_plastic_hinge_points(1.0))
    for _ in range(120):
        solver.step(a, b, None, None, 1.0 / 60.0)
        a, b = b, a
        elastic_solver.step(elastic_a, elastic_b, None, None, 1.0 / 60.0)
        elastic_a, elastic_b = elastic_b, elastic_a
    for state, expected in ((a, 0.8), (elastic_a, 0.0)):
        p = state.particle_q.numpy()[1]
        v = state.particle_qd.numpy()[1]
        angular_velocity = (p[1] * v[2] - p[2] * v[1]) / (p[1] ** 2 + p[2] ** 2)
        test.assertAlmostEqual(math.atan2(-p[2], -p[1]), expected, delta=0.01)
        test.assertLess(abs(float(angular_velocity)), 0.02)
    np.testing.assert_allclose(a.vbd.edge_plastic_angle.numpy(), [0.8], atol=1.0e-5)
    np.testing.assert_array_equal(elastic_a.vbd.edge_plastic_angle.numpy(), [0.0])
    np.testing.assert_array_equal(model.edge_rest_angle.numpy(), [0.0])

    # The existing elastic solver must see a replacement rest-angle array.
    model.edge_rest_angle = wp.full_like(model.edge_rest_angle, 0.5)
    _step_plastic_hinge(elastic_solver, model.state(), elastic_b, 0.5)
    np.testing.assert_allclose(elastic_b.particle_q.numpy(), _plastic_hinge_points(0.5), atol=1.0e-6)


def _bending_plasticity_angle_branch(test, device):
    """Keep crease history and bending forces continuous across the dihedral branch cut."""
    builder = _plastic_hinge_builder()
    builder.particle_mass[1] = 1.0
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    solver = SolverVBD(model, iterations=8, particle_enable_tile_solve=device.is_cuda)
    model.particle_flags.zero_()
    a, b = model.state(), model.state()
    a.vbd.edge_plastic_angle.fill_(math.pi - 0.1)
    _step_plastic_hinge(solver, a, b, -math.pi + 0.05)
    np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [math.pi - 0.1], atol=1.0e-6)
    _step_plastic_hinge(solver, b, a, -math.pi + 0.3)
    np.testing.assert_allclose(a.vbd.edge_plastic_angle.numpy(), [math.pi + 0.1], atol=1.0e-6)
    # Equal rest curvatures separated by 2*pi must produce equal physical motion.
    model.particle_flags.fill_(int(newton.ParticleFlags.ACTIVE))
    outputs = []
    for angle in (math.pi - 0.01, -math.pi - 0.01):
        a, b = model.state(), model.state()
        a.particle_q.assign(_plastic_hinge_points(-math.pi + 0.01))
        a.vbd.edge_plastic_angle.fill_(angle)
        solver.step(a, b, None, None, 0.01)
        outputs.append(b.particle_q.numpy())
    np.testing.assert_allclose(outputs[0], outputs[1], atol=1.0e-6)
    test.assertGreater(float(np.linalg.norm(outputs[0] - _plastic_hinge_points(-math.pi + 0.01))), 1.0e-7)


def _bending_plasticity_mixed_angles(test, device):
    """Wrap only finite-yield hinges and preserve inactive creases across position resets."""
    template = _plastic_hinge_builder()
    template.particle_mass[1] = 1.0
    template.edge_rest_angle[0] = math.pi - 0.01
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(template, copy_count=3, spacing=(2.0, 0.0, 0.0))
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    model.vbd.edge_bending_yield_angle.assign(np.array([0.2, math.inf, math.pi], dtype=np.float32))
    positions = model.particle_q.numpy().copy()
    positions[1::4, 1:] = _plastic_hinge_points(-math.pi + 0.01)[1, 1:]
    history = np.array([0.0, -2.0 * math.pi, 0.04], dtype=np.float32)
    for tiled in (False, True) if device.is_cuda else (False,):
        solver = SolverVBD(model, iterations=1, particle_enable_tile_solve=tiled)
        a, b = model.state(), model.state()
        a.particle_q.assign(positions)
        a.vbd.edge_plastic_angle.assign(history)
        solver.step(a, b, None, None, 0.05)
        dz = b.particle_q.numpy()[1::4, 2] - positions[1::4, 2]
        # Residuals are +0.02, -2*pi + 0.02 (ignore history), and -0.02 (retain crease).
        test.assertLess(dz[0], -1.0e-5)
        test.assertGreater(dz[1], 1.0e-3)
        test.assertAlmostEqual(dz[2], -dz[0], delta=1.0e-6)
        np.testing.assert_array_equal(b.vbd.edge_plastic_angle.numpy(), history)
        solver.reset(b, flags=newton.StateFlags.PARTICLE_Q)
        np.testing.assert_array_equal(b.vbd.edge_plastic_angle.numpy(), [0.0, history[1], 0.0])


def _bending_plasticity_validation(test, device):
    """Reject unsupported material and state inputs before mutating particle positions."""
    for threshold in (-0.1, math.nan):
        with test.subTest(yield_angle=threshold):
            builder = _plastic_hinge_builder(yield_angle=threshold)
            builder.color(include_bending=True)
            model = builder.finalize(device=device)
            with test.assertRaisesRegex(ValueError, "edge_bending_yield_angle"):
                SolverVBD(model)
    _, solver, a, b = _make_plastic_hinge(device)
    a.particle_q.assign(_plastic_hinge_points(1.0))
    a.vbd.edge_plastic_angle = wp.zeros(0, dtype=float, device=device)
    before = a.particle_q.numpy().copy()
    for action in (lambda: solver.step(a, b, None, None, 0.01), lambda: solver.reset(a)):
        with test.assertRaisesRegex(ValueError, "edge_plastic_angle"):
            action()
        np.testing.assert_array_equal(a.particle_q.numpy(), before)
    builder = _plastic_hinge_builder()
    builder.color(include_bending=True)
    with test.assertRaisesRegex(ValueError, "automatic differentiation"):
        SolverVBD(builder.finalize(device=device, requires_grad=True))
    model, solver, a, _ = _make_plastic_hinge(device)
    with test.assertRaisesRegex(ValueError, "automatic differentiation"):
        solver.step(a, model.state(requires_grad=True), None, None, 0.01)
    model = newton.ModelBuilder().finalize(device=device)
    solver = SolverVBD(model)
    solver.step(model.state(), model.state(), None, None, 0.01)
    solver.reset(model.state())


def _bending_plasticity_coupled_reset(test, device):
    """Gather and reset plastic material history through the native proxy coupler."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(_plastic_hinge_builder(yield_strain=0.02), copy_count=2, spacing=(2.0, 0.0, 0.0))
    builder.add_builder(_plastic_hinge_builder(), xform=wp.transform((4.0, 0.0, 0.0), wp.quat_identity()))
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    model.vbd.edge_bending_yield_angle.assign(np.array([0.2, 0.4, 0.2], dtype=np.float32))
    # Only the shared endpoint of the first hinge is assigned. The other vertices
    # stay fixed in the shell view, even after a parent mass and flags refresh.
    particles = [2, 4, 5, 6, 7]
    solver = SolverCoupledProxy(
        model,
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="shell", destination="proxy", particles=particles)],
            iterations=3,
        ),
        entries=[
            SolverCoupledProxy.Entry(
                name="shell",
                particles=particles,
                solver=lambda view: SolverVBD(view, particle_enable_tile_solve=False),
            ),
            SolverCoupledProxy.Entry(name="proxy", solver=lambda view: SolverXPBD(view, iterations=0)),
        ],
    )
    # Parent model edits must leave the shell solver's original per-edge thresholds intact.
    model.vbd.edge_bending_yield_angle.fill_(math.inf)
    model.particle_mass[0:2].fill_(1.0)
    model.particle_inv_mass[0:2].fill_(1.0)
    model.particle_flags[0:1].fill_(0)
    solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
    a, b = model.state(), model.state()
    a.particle_q.assign(
        np.vstack(
            [
                _plastic_hinge_points(angle) * np.array([1.2, 1.0, 1.0]) + np.array([offset, 0.0, 0.0])
                for angle, offset in ((1.0, 0.0), (-0.9, 2.0), (0.0, 4.0))
            ]
        )
    )
    a.vbd.edge_plastic_angle.assign(np.array([0.0, 0.0, 0.6], dtype=np.float32))
    b.vbd.edge_plastic_angle.assign(np.array([0.0, 0.0, -0.2], dtype=np.float32))
    solver.step(a, b, None, None, 0.01)
    np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [0.8, -0.5, 0.6], atol=1.0e-6)
    metrics = b.vbd.tri_membrane_plastic_metric.numpy().copy()
    np.testing.assert_allclose(metrics[:4, 0] + metrics[:4, 2], 1.0 + 1.2**2 * math.exp(-0.04), atol=2.0e-6)
    np.testing.assert_array_equal(metrics[4:], [(1.0, 0.0, 1.0)] * 2)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            solver.step(a, b, None, None, 0.01)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [0.8, -0.5, 0.6], atol=1.0e-6)
        np.testing.assert_allclose(b.vbd.tri_membrane_plastic_metric.numpy(), metrics, atol=2.0e-6)
    mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    for flags in (newton.StateFlags.PARTICLE_QD, 0):
        for history in ((0.8, -0.5, 0.6), (0.35, -0.65, 0.7)):
            with test.subTest(flags=flags, history=history):
                b.vbd.edge_plastic_angle.assign(np.array(history, dtype=np.float32))
                solver.reset(b, world_mask=mask, flags=flags)
                np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), history, atol=1.0e-6)
                np.testing.assert_array_equal(b.vbd.tri_membrane_plastic_metric.numpy(), metrics)

    # The proxy must see the owner's reset immediately in both buffers.
    # Its unselected rows still belong to the previous local state.
    proxy_states = [solver.entry_state("proxy", phase).vbd for phase in ("input", "output")]
    for local in proxy_states:
        local.edge_plastic_angle.fill_(0.25)
        local.tri_membrane_plastic_metric.fill_(wp.vec3(1.5, 0.0, 1.0))

    def check_proxy_reset():
        for local in proxy_states:
            np.testing.assert_array_equal(local.edge_plastic_angle.numpy(), [0.0, 0.25, 0.25])
            np.testing.assert_array_equal(
                local.tri_membrane_plastic_metric.numpy(), [(1.0, 0.0, 1.0)] * 2 + [(1.5, 0.0, 1.0)] * 4
            )

    b.vbd.edge_plastic_angle.assign(np.array([0.8, -0.5, 0.6], dtype=np.float32))
    solver.reset(b, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
    np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [0.0, -0.5, 0.6], atol=1.0e-6)
    np.testing.assert_array_equal(b.vbd.tri_membrane_plastic_metric.numpy()[:2], [(1.0, 0.0, 1.0)] * 2)
    np.testing.assert_array_equal(b.vbd.tri_membrane_plastic_metric.numpy()[2:], metrics[2:])
    check_proxy_reset()
    if device.is_cuda:
        b.vbd.edge_plastic_angle.assign(np.array([0.8, -0.5, 0.6], dtype=np.float32))
        b.vbd.tri_membrane_plastic_metric.assign(metrics)
        with wp.ScopedCapture(device=device) as reset_capture:
            solver.reset(b, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
        wp.capture_launch(reset_capture.graph)
        np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [0.0, -0.5, 0.6], atol=1.0e-6)
        check_proxy_reset()

    # The last hinge has no owner. Resetting VBD must retain its parent history.
    b.vbd.tri_membrane_plastic_metric[4:6].fill_(wp.vec3(1.25, 0.0, 1.0))
    solver.reset(b)
    np.testing.assert_array_equal(b.vbd.edge_plastic_angle.numpy(), np.array([0.0, 0.0, 0.6], dtype=np.float32))
    np.testing.assert_array_equal(b.vbd.tri_membrane_plastic_metric.numpy()[4:], [(1.25, 0.0, 1.0)] * 2)
    for name in solver.entry_names():
        for phase in ("input", "output"):
            local = solver.entry_state(name, phase).vbd
            np.testing.assert_array_equal(local.edge_plastic_angle.numpy(), b.vbd.edge_plastic_angle.numpy())
            np.testing.assert_array_equal(
                local.tri_membrane_plastic_metric.numpy(), b.vbd.tri_membrane_plastic_metric.numpy()
            )


def _bending_plasticity_proxy_crease(test, device):
    """Use the owner's crease for proxy forces while only the owner accumulates new plastic rotation."""
    builder = _plastic_hinge_builder()
    builder.particle_mass[1] = 1.0
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    particles = [0, 1, 2, 3]
    solver = SolverCoupledProxy(
        model,
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="owner", destination="proxy", particles=particles)],
            iterations=1,
        ),
        entries=[
            SolverCoupledProxy.Entry(name="owner", particles=particles, solver=SolverVBD),
            SolverCoupledProxy.Entry(name="proxy", solver=SolverVBD),
        ],
    )
    state, other = model.state(), model.state()
    state.vbd.edge_plastic_angle.fill_(0.8)
    # Both views are in equilibrium at the creased angle. Ignoring the crease moves the tip by ~0.002.
    rest = _plastic_hinge_points(0.8)
    state.particle_q.assign(rest)
    solver.step(state, other, None, None, 0.05)
    np.testing.assert_allclose(other.particle_q.numpy(), rest, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(solver.entry_state("proxy").particle_q.numpy(), rest, atol=1.0e-6, rtol=0)

    state.particle_q.assign(_plastic_hinge_points(1.2))
    solver.step(state, other, None, None, 0.05)
    test.assertGreater(float(other.vbd.edge_plastic_angle.numpy()[0]), 0.9)
    np.testing.assert_array_equal(solver.entry_state("proxy").vbd.edge_plastic_angle.numpy(), [np.float32(0.8)])


def _bending_plasticity_split_ownership(test, device):
    """Reject only yielding elements shared by distinct particle owners."""
    builder = _plastic_hinge_builder(yield_strain=0.02)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)

    def coupled():
        return SolverCoupled(
            model,
            entries=[
                SolverCoupled.Entry(
                    name="shell",
                    particles=[0, 2, 3],
                    solver=lambda view: SolverVBD(view, iterations=1),
                ),
                SolverCoupled.Entry(name="other", particles=[1], solver=lambda view: SolverXPBD(view, iterations=0)),
            ],
        )

    with test.subTest(element="triangle"), test.assertRaisesRegex(ValueError, "triangle 1.*multiple"):
        coupled()
    model.vbd.tri_membrane_yield_strain[1:2].fill_(math.inf)
    with test.subTest(element="hinge"), test.assertRaisesRegex(ValueError, "hinge 0.*multiple"):
        coupled()
    model.vbd.edge_bending_yield_angle.fill_(math.inf)
    solver = coupled()
    state, other = model.state(), model.state()
    state.particle_q.assign(_plastic_hinge_points(1.0) * np.array([1.2, 1.0, 1.0]))
    state.vbd.edge_plastic_angle.fill_(0.4)
    solver.step(state, other, None, None, 0.01)
    np.testing.assert_allclose(other.vbd.edge_plastic_angle.numpy(), [0.4], atol=1.0e-6)
    metrics = other.vbd.tri_membrane_plastic_metric.numpy()
    test.assertGreater(float(metrics[0, 0] + metrics[0, 2]), 2.3)
    np.testing.assert_array_equal(metrics[1], (1.0, 0.0, 1.0))


def _bending_plasticity_coupled_missing_history(test, device):
    """Reject missing parent histories before a reused entry can consume stale plasticity."""
    builder = _plastic_hinge_builder(yield_strain=0.02)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    entry = SolverCoupled.Entry(
        name="shell",
        solver=lambda view: SolverVBD(view, iterations=1),
        particles=list(range(model.particle_count)),
    )
    solver = SolverCoupled(model, entries=[entry])
    state, other = model.state(), model.state()
    state.particle_q.assign(_plastic_hinge_points(1.0))
    state.vbd.edge_plastic_angle.fill_(0.9)
    state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.01, 0.0, 1.0))
    solver.step(state, other, None, None, 0.01)

    for name in ("edge_plastic_angle", "tri_membrane_plastic_metric"):
        broken = model.state()
        broken.particle_q.assign(_plastic_hinge_points(0.5))
        setattr(broken.vbd, name, None)
        for action, operation, args in (
            ("input", solver.step, (broken, other, None, None, 0.01)),
            ("output", solver.step, (state, broken, None, None, 0.01)),
            ("sync", solver.sync_entry_states, (broken,)),
            ("reset", solver.reset, (broken,)),
        ):
            with test.subTest(history=name, action=action):
                with test.assertRaisesRegex(ValueError, name):
                    operation(*args)
                np.testing.assert_array_equal(broken.particle_q.numpy(), _plastic_hinge_points(0.5))
                np.testing.assert_allclose(other.vbd.edge_plastic_angle.numpy(), [0.9], atol=1.0e-6)

    for size, dtype in ((0, wp.float32), (model.edge_count, wp.int32)):
        broken = model.state()
        broken.vbd.edge_plastic_angle = wp.zeros(size, dtype=dtype, device=device)
        with test.assertRaisesRegex(ValueError, "edge_plastic_angle"):
            solver.step(broken, other, None, None, 0.01)

    state.vbd.edge_plastic_angle.zero_()
    solver.step(state, other, None, None, 0.01)
    np.testing.assert_allclose(other.vbd.edge_plastic_angle.numpy(), [0.8], atol=1.0e-6)


def _bending_plasticity_coupled_gradients(test, device):
    """Check parent gradient flags before distribution, only for active plasticity."""
    builder = _plastic_hinge_builder(yield_strain=0.02)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    for membrane, bending in ((False, False), (True, False), (False, True), (True, True)):
        model.vbd.tri_membrane_yield_strain.fill_(0.02 if membrane else math.inf)
        model.vbd.edge_bending_yield_angle.fill_(0.2 if bending else math.inf)
        entry = SolverCoupled.Entry(
            name="shell",
            solver=lambda view: SolverVBD(view, iterations=1),
            particles=list(range(model.particle_count)),
        )
        solver = SolverCoupled(model, entries=[entry])
        state, other = model.state(), model.state()
        state.particle_q.assign(_plastic_hinge_points(1.0))
        state.vbd.edge_plastic_angle.fill_(0.25)
        state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.25, 0.0, 1.0))
        state.particle_qd.requires_grad = True
        state.particle_q.requires_grad = not (membrane or bending)
        state.vbd.tri_membrane_plastic_metric.requires_grad = not membrane
        state.vbd.edge_plastic_angle.requires_grad = not bending
        solver.step(state, other, None, None, 0.01)
        np.testing.assert_allclose(other.vbd.edge_plastic_angle.numpy(), [0.8 if bending else 0.25], atol=1.0e-6)
        if not membrane:
            np.testing.assert_array_equal(other.vbd.tri_membrane_plastic_metric.numpy(), [(1.25, 0.0, 1.0)] * 2)
        if not (membrane or bending):
            continue

        # Synchronization and velocity-only resets do not evolve plastic history.
        grad = model.state(requires_grad=True)
        grad.particle_q.assign(_plastic_hinge_points(0.5))
        grad.particle_qd.fill_(wp.vec3(1.0))
        solver.sync_entry_states(grad)
        solver.reset(grad, flags=newton.StateFlags.PARTICLE_QD)
        np.testing.assert_array_equal(grad.particle_qd.numpy(), 0.0)
        with test.subTest(membrane=membrane, bending=bending, action="reset"):
            with test.assertRaisesRegex(ValueError, "differentiation"):
                solver.reset(grad, flags=newton.StateFlags.PARTICLE_Q)
            np.testing.assert_array_equal(grad.particle_q.numpy(), _plastic_hinge_points(0.5))

        fields = ["particle_q"]
        if membrane:
            fields.append("tri_membrane_plastic_metric")
        if bending:
            fields.append("edge_plastic_angle")
        for field in fields:
            bad = model.state()
            getattr(bad if field == "particle_q" else bad.vbd, field).requires_grad = True
            for action, src, dst in (("input", bad, other), ("output", state, bad), ("in_place", bad, bad)):
                with test.subTest(membrane=membrane, bending=bending, field=field, action=action):
                    with test.assertRaisesRegex(ValueError, "differentiation"):
                        solver.step(src, dst, None, None, 0.01)
        # None of the rejected steps should have overwritten the synchronized input.
        entry_state = solver.entry_state("shell", "input")
        np.testing.assert_array_equal(entry_state.particle_q.numpy(), _plastic_hinge_points(0.5))


def _bending_plasticity_admm_restart(test, device):
    """Keep membrane and bending history independent of ADMM restarts on an isolated shell."""
    builder = _plastic_hinge_builder(yield_strain=0.02)
    builder.particle_mass[1] = 1.0
    builder.edge_bending_properties[0] = (100.0, 0.0)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)

    def advance(iterations, in_place, particles):
        entry = SolverCoupledADMM.Entry(
            name="shell",
            solver=lambda view: SolverVBD(view, iterations=4),
            particles=particles,
            in_place=in_place,
        )
        solver = SolverCoupledADMM(model, entries=[entry], coupling=SolverCoupledADMM.Config(iterations=iterations))
        state, other = model.state(), model.state()
        state.vbd.edge_plastic_angle.fill_(0.1)
        state.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.05, 0.0, 1.0))
        state.particle_f[1:2].fill_(wp.vec3(0.0, 0.0, -80.0))
        solver.step(state, other, None, None, 0.1)
        return other

    # Without an interface force, every ADMM iteration solves the same physical step.
    reference = advance(1, False, [0, 1, 2, 3])
    angles = reference.vbd.edge_plastic_angle.numpy()
    metrics = reference.vbd.tri_membrane_plastic_metric.numpy()
    test.assertGreater(float(angles[0]), 0.1)
    test.assertGreater(float(np.max(np.abs(metrics - (1.05, 0.0, 1.0)))), 0.01)
    actual = advance(3, True, [1, 2])
    np.testing.assert_allclose(actual.vbd.edge_plastic_angle.numpy(), angles, atol=1.0e-6)
    np.testing.assert_allclose(actual.vbd.tri_membrane_plastic_metric.numpy(), metrics, atol=2.0e-6)
    np.testing.assert_allclose(actual.particle_q.numpy(), reference.particle_q.numpy(), atol=2.0e-6)


def _bending_plasticity_mixed_worlds(test, device):
    """Reset anchored elements with their local world and reject plasticity across two local worlds."""
    for split in (False, True):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverVBD.register_custom_attributes(builder)
        # Put the global anchor first on the shared edge. For the split case only an
        # opposite corner belongs to the first world, so checking endpoints is insufficient.
        order = [0, 1, 2, 3] if split else [2, 3, 0, 1]
        points = _plastic_hinge_points(0.0)[order]
        if split:
            builder.begin_world()
        builder.add_particle(wp.vec3(points[0]), wp.vec3(0.0), 0.0)
        if split:
            builder.end_world()
        builder.begin_world()
        for point in points[1:]:
            builder.add_particle(wp.vec3(point), wp.vec3(0.0), 0.1)
        i, j, k, l = order
        for face in ((k, l, i), (j, l, k)):
            builder.add_triangle(*face, tri_ke=1.0, custom_attributes={"vbd:tri_membrane_yield_strain": 0.02})
        builder.add_edge(i, j, k, l, edge_ke=1.0, custom_attributes={"vbd:edge_bending_yield_angle": 0.2})
        builder.end_world()
        builder.color(include_bending=True)
        model = builder.finalize(device=device)

        def make_solver(view):
            return SolverVBD(view, iterations=1)

        def coupled(parent):
            entry = SolverCoupled.Entry(name="shell", particles=[1, 2, 3], solver=make_solver)
            return SolverCoupled(parent, entries=[entry])

        for factory in (make_solver, coupled):
            if split:
                model.vbd.tri_membrane_yield_strain.fill_(0.02)
                model.vbd.edge_bending_yield_angle.fill_(0.2)
                with test.subTest(solver=factory.__name__, element="triangle"):
                    with test.assertRaisesRegex(ValueError, "triangle 0.*multiple local worlds"):
                        factory(model)
                model.vbd.tri_membrane_yield_strain.fill_(math.inf)
                model.vbd.edge_bending_yield_angle.fill_(math.inf)
                factory(model)
                for threshold in (0.2, math.pi):
                    model.vbd.edge_bending_yield_angle.fill_(threshold)
                    with test.subTest(solver=factory.__name__, element="hinge", threshold=threshold):
                        with test.assertRaisesRegex(ValueError, "hinge 0.*multiple local worlds"):
                            factory(model)
                continue

            solver = factory(model)
            state = model.state()
            state.particle_q.assign(_plastic_hinge_points(1.0)[order] * np.array([1.2, 1.0, 1.0]))
            solver.step(state, state, None, None, 0.001)
            metric = state.vbd.tri_membrane_plastic_metric.numpy().copy()
            angle = state.vbd.edge_plastic_angle.numpy().copy()
            test.assertTrue(np.all(metric[:, 0] + metric[:, 2] > 2.3))
            test.assertGreater(angle[0], 0.7)
            for local in (False, True):
                state.vbd.tri_membrane_plastic_metric.assign(metric)
                state.vbd.edge_plastic_angle.assign(angle)
                mask = wp.array([local, not local], dtype=wp.bool, device=device)
                solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
                with test.subTest(solver=factory.__name__, local=local):
                    np.testing.assert_array_equal(
                        state.vbd.tri_membrane_plastic_metric.numpy(), [(1.0, 0.0, 1.0)] * 2 if local else metric
                    )
                    np.testing.assert_array_equal(state.vbd.edge_plastic_angle.numpy(), [0.0] if local else angle)


def _bending_plasticity_reset_worlds(test, device):
    """Reset selected worlds' creases with particle positions and preserve other worlds."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(_plastic_hinge_builder(), copy_count=2, spacing=(2.0, 0.0, 0.0))
    builder.add_builder(_plastic_hinge_builder(), xform=wp.transform((4.0, 0.0, 0.0), wp.quat_identity()))
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    solver = SolverVBD(model, particle_enable_tile_solve=device.is_cuda)
    state = model.state()
    state.vbd.edge_plastic_angle.fill_(0.8)
    mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE_QD)
    np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.8, 0.8, 0.8])
    solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
    np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.0, 0.8, 0.8])
    solver.reset(state, world_mask=wp.array([False, False, True], dtype=wp.bool, device=device))
    np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.0, 0.8, 0.0])
    solver.reset(state)
    np.testing.assert_array_equal(state.vbd.edge_plastic_angle.numpy(), np.zeros(3))
    if device.is_cuda:
        positions = np.vstack([_plastic_hinge_points(1.0) + np.array([offset, 0.0, 0.0]) for offset in (0.0, 2.0, 4.0)])
        state.particle_q.assign(positions)
        other = model.state()
        solver.step(state, other, None, None, 1.0 / 240.0)
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, other, None, None, 1.0 / 240.0)
            solver.step(other, state, None, None, 1.0 / 240.0)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.8, 0.8, 0.8], atol=1.0e-6)
        with wp.ScopedCapture(device=device) as reset_capture:
            solver.reset(state, world_mask=mask, flags=newton.StateFlags.PARTICLE_Q)
        wp.capture_launch(reset_capture.graph)
        np.testing.assert_allclose(state.vbd.edge_plastic_angle.numpy(), [0.0, 0.8, 0.8], atol=1.0e-6)


class TestSolverVBDBendingPlasticity(unittest.TestCase):
    """Test hinge yield, springback, and plastic history in VBD."""


for _plasticity_test in (
    _bending_plasticity_loading,
    _bending_plasticity_parameter_lifetime,
    _bending_plasticity_with_membrane,
    _bending_plasticity_springback,
    _bending_plasticity_angle_branch,
    _bending_plasticity_mixed_angles,
    _bending_plasticity_coupled_reset,
    _bending_plasticity_proxy_crease,
    _bending_plasticity_split_ownership,
    _bending_plasticity_coupled_missing_history,
    _bending_plasticity_coupled_gradients,
    _bending_plasticity_admm_restart,
    _bending_plasticity_mixed_worlds,
    _bending_plasticity_reset_worlds,
):
    add_function_test(
        TestSolverVBDBendingPlasticity, f"test{_plasticity_test.__name__}", _plasticity_test, devices=devices
    )
add_function_test(
    TestSolverVBDBendingPlasticity,
    "test_bending_plasticity_validation",
    _bending_plasticity_validation,
    devices=cpu_devices,
)
