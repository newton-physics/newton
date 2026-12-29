# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for viscoelastic relaxation of VBD rod joints."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.vbd.rod_relaxation_kernels import (
    visco_step_stiffness,
    visco_update_history,
)
from newton.tests._usd_deformable_test_utils import _add_cable_curve, _bind_deformable_material, _deformable_stage
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires

_BEND, _TWIST, _AXIAL = slice(0, 2), 2, 3

_HELD_RATIO, _HELD_TAU, _HELD_STIFFNESS, _HELD_THETA, _HELD_EXTENSION = 3.0, 0.4, 1.0e3, 0.2, 0.02
_HELD_FRAME = wp.transform(wp.vec3(0.15, -0.2, 0.25), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.7))
_HELD_BEND = 2.0 * np.tan(_HELD_THETA / 2)


def _branches(*values):
    """Return a ``wp.vec4`` with one value per relaxation branch and trailing zeros."""
    return wp.vec4(*values, *([0.0] * (4 - len(values))))


def _axial_rod(
    device,
    *,
    stiffness,
    damping,
    mass,
    ratio,
    tau,
    gravity,
    shear_stiffness=None,
    bend_stiffness=1.0,
    bend_ratio=0.0,
    twist_ratio=0.0,
    twist_stiffness=None,
    inertia=1.0e-3,
    frame=None,
    parent_body=False,
):
    """Build one rod joint loaded along its +Z axis by gravity."""
    frame = wp.transform_identity() if frame is None else frame
    builder = newton.ModelBuilder(gravity=tuple(wp.transform_vector(frame, wp.vec3(0.0, 0.0, gravity))))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    origin = frame * wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
    parent = -1
    if parent_body:
        parent = builder.add_link(xform=origin)
        builder.body_flags[parent] = int(newton.BodyFlags.KINEMATIC)
    link = builder.add_link(xform=origin, mass=mass, inertia=wp.mat33(np.eye(3) * inertia))
    material = builder.add_rod_material(
        custom_attributes={
            "vbd:rod_material_relaxation_time": _branches(*np.atleast_1d(tau)),
            "vbd:rod_material_stretch_relaxation_ratio": _branches(*np.atleast_1d(ratio)),
            "vbd:rod_material_bend_relaxation_ratio": _branches(*np.atleast_1d(bend_ratio)),
            "vbd:rod_material_twist_relaxation_ratio": _branches(*np.atleast_1d(twist_ratio)),
        }
    )
    joint = builder.add_joint_rod(
        parent,
        link,
        rod_material_id=material,
        parent_xform=wp.transform_identity() if parent_body else origin,
        child_xform=wp.transform_identity(),
        stretch_stiffness=stiffness,
        shear_stiffness=shear_stiffness,
        stretch_damping=damping,
        bend_stiffness=bend_stiffness,
        twist_stiffness=twist_stiffness,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    return model, link


def _creep(model, link, solver, steps, dt, *, stiffness, damping, mass, ratio, tau, load):
    """Verify each step against the float64 backward-Euler recurrence and return the final extension."""
    state_0, state_1 = model.state(), model.state()
    initial_pose = state_0.body_q.numpy()[link].copy()
    axis = np.asarray(wp.quat_rotate(wp.quat(*initial_pose[3:]), wp.vec3(0.0, 0.0, 1.0)))
    tau = np.atleast_1d(tau)
    branch = np.atleast_1d(ratio) * stiffness
    decay = tau / (tau + dt)
    measured_extension = 0.0
    u, v, maxwell = 0.0, 0.0, np.zeros_like(decay)
    for _ in range(steps):
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
        lhs = mass / dt**2 + damping / dt + stiffness + np.sum(decay * branch)
        rhs = mass / dt**2 * u + mass / dt * v + damping / dt * u + load + np.sum(decay * (branch * u - maxwell))
        u_next = rhs / lhs
        maxwell = decay * (maxwell + branch * (u_next - u))
        v, u = (u_next - u) / dt, u_next
        displacement = state_0.body_q.numpy()[link, :3] - initial_pose[:3]
        np.testing.assert_allclose(displacement, u * axis, atol=1.0e-7)
        measured_extension = np.dot(displacement, axis)
    return measured_extension


def _held_link(device):
    """Return ``(model, link, solver, state_0, state_1, pose)`` posed in a bent and stretched configuration."""
    model, link = _axial_rod(
        device,
        stiffness=_HELD_STIFFNESS,
        damping=0.0,
        mass=1.0,
        ratio=_HELD_RATIO,
        tau=_HELD_TAU,
        gravity=0.0,
        bend_ratio=_HELD_RATIO,
        inertia=0.1,
        frame=_HELD_FRAME,
    )
    solver = newton.solvers.SolverVBD(model, iterations=20)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    pose[link] = _HELD_FRAME * wp.transform(
        wp.vec3(0.0, 0.0, 0.1 + _HELD_EXTENSION), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), _HELD_THETA)
    )
    state_0.body_q.assign(pose)
    return model, link, solver, state_0, state_1, pose


def _held_load(model, link, factor):
    """Return ``body_f`` holding the tilted link when rows act with ``factor`` times equilibrium stiffness."""
    rotation = wp.transform_get_rotation(_HELD_FRAME)
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[link, :3] = wp.quat_rotate(rotation, wp.vec3(0, 0, _HELD_STIFFNESS * _HELD_EXTENSION * factor))
    force[link, 3:] = wp.quat_rotate(rotation, wp.vec3(_HELD_BEND / np.cos(_HELD_THETA / 2) ** 2 * factor, 0, 0))
    return force


def _relative_angle(q_a, q_b):
    """Return the sign-invariant rotation angle [rad] between two unit xyzw quaternions."""
    _, angle = wp.quat_to_axis_angle(wp.quat_inverse(wp.quatd(*q_a)) * wp.quatd(*q_b))
    return float(angle)


@wp.kernel
def _visco_primitives_kernel(
    parameters: wp.array[wp.vec4],
    response: wp.array2d[wp.vec3],
):
    material = wp.tid()
    p = parameters[material]
    history = float(0.0)
    for step in range(16):
        deformation = 0.02 * p[3]
        dt = float(0.01)
        if step >= 8:
            deformation = 0.0
            dt = 0.025
        force = p[0] * deformation + visco_step_stiffness(p[0] * p[1], p[2], dt) * (deformation - history)
        history = visco_update_history(deformation, history, p[2], dt)
        energy = 0.5 * p[0] * (deformation * deformation + p[1] * (deformation - history) ** 2.0)
        response[material, step] = wp.vec3(force, history, energy)


def test_visco_primitives(test, device):
    """Verify constitutive hold/unload forces, energy decay, and coordinate scaling."""
    parameters = wp.array(
        [
            (1000.0, 3.0, 0.4, 1.0),
            (100.0, 3.0, 0.4, 10.0),
            (1000.0, 0.0, 0.4, 1.0),
            (1000.0, 3.0, 0.0, 1.0),
            (1000.0, 3.0, 0.0001, 1.0),
        ],
        dtype=wp.vec4,
        device=device,
    )
    response = wp.empty((len(parameters), 16), dtype=wp.vec3, device=device)
    wp.launch(_visco_primitives_kernel, dim=len(parameters), inputs=[parameters], outputs=[response], device=device)
    values = response.numpy()
    n = np.arange(1, 9)
    a, b = 0.4 / 0.41, 0.4 / 0.425
    expected_hold = 20.0 * (1.0 + 3.0 * a**n)
    expected_unload = -60.0 * (1.0 - a**8) * b**n
    np.testing.assert_allclose(values[0, :, 0], np.concatenate((expected_hold, expected_unload)), atol=5.0e-5)
    test.assertLess(values[0, 8, 0], 0.0)
    for start in (0, 8):
        test.assertTrue(np.all(np.diff(values[0, start : start + 8, 2]) <= 0.0))
    np.testing.assert_allclose(values[1, :, 0], values[0, :, 0], atol=5.0e-5)
    np.testing.assert_allclose(values[1, :, 1], 10.0 * values[0, :, 1], atol=2.0e-7)
    np.testing.assert_allclose(0.1 * values[1, :, 2], values[0, :, 2], atol=1.0e-6)
    # The first unloaded step retains a small part of a rapidly relaxing branch's previous strain.
    expected = values[4, 7, 1] * (0.0001 / (0.0001 + 0.025))
    np.testing.assert_allclose(values[4, 8, 1], expected, rtol=1.0e-6, atol=0.0)
    for inactive in (2, 3):
        np.testing.assert_allclose(values[inactive, :, 0], np.repeat([20.0, 0.0], 8), atol=1.0e-6)


def test_relaxation_parameters_enable_and_validate(test, device):
    """Check branch activation and reject invalid material or history edits."""
    model, _ = _axial_rod(device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=2.0, tau=0.5, gravity=0.0)
    for ratio, tau in (((0.0,), (0.5,)), ((2.0,), (0.0,)), ((0.0, 2.0), (0.5, 0.0))):
        model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(*ratio))
        model.vbd.rod_material_relaxation_time.fill_(_branches(*tau))
        test.assertEqual(newton.solvers.SolverVBD(model)._joint_visco.shape[0], 0)

    model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(0.0, 2.0))
    model.vbd.rod_material_relaxation_time.fill_(_branches(0.5, 0.5))
    solver = newton.solvers.SolverVBD(model, iterations=4)
    test.assertGreater(solver._joint_visco.shape[0], 0)

    for name in (
        "relaxation_time",
        "bend_relaxation_ratio",
        "twist_relaxation_ratio",
        "stretch_relaxation_ratio",
    ):
        test.assertEqual(
            model.get_attribute_notify_flags(f"vbd:rod_material_{name}"), newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        )
        array = getattr(model.vbd, f"rod_material_{name}")
        saved = array.numpy().copy()
        for invalid in (-1.0, float("nan"), float("inf")):
            array.fill_(_branches(0.0, 0.0, 0.0, invalid))
            with test.assertRaisesRegex(ValueError, rf"model\.vbd\.rod_material_{name} "):
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        array.assign(saved)

    # Finite inputs can still produce an unrepresentable branch or instantaneous stiffness.
    packed = solver._joint_visco.numpy().copy()
    material = solver.joint_material_k.numpy().copy()
    authored = model.joint_target_ke.numpy().copy()
    largest = float(np.finfo(np.float32).max)
    edited = authored.copy()
    for equilibrium, ratio, message in (
        (1.0e-25, (1.0e-25,), "branch stiffness is too small"),
        (1.0e3, (largest,), "branch stiffness must not exceed"),
        # Every term fits but the combined stiffness has a subnormal reciprocal.
        (largest / 8, (1.0, 1.0), "instantaneous stiffness must not exceed"),
    ):
        edited[2] = equilibrium
        model.joint_target_ke.assign(edited)
        model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(*ratio))
        model.vbd.rod_material_relaxation_time.fill_(wp.vec4(0.4))
        with test.assertRaisesRegex(ValueError, message):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_array_equal(solver._joint_visco.numpy(), packed)
    np.testing.assert_array_equal(solver.joint_material_k.numpy(), material)

    # A zero-time branch must be ignored before the overflow checks.
    model.vbd.rod_material_relaxation_time.fill_(_branches(0.4))
    model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(1.0, largest))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_array_equal(solver._joint_visco.numpy()[0, :, 3], (edited[2], 0.0, 0.0, 0.0))

    model.joint_target_ke.assign(authored)
    model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(0.0, 2.0))
    model.vbd.rod_material_relaxation_time.fill_(_branches(0.5, 0.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Invalid output State must fail before forward prediction mutates input State.
    state_in = model.state()
    state_in.body_qd.fill_(wp.spatial_vector(0, 0, 0.1, 0, 0, 0.2))
    solver.reset_relaxation_history(state_in)
    inputs = (
        state_in.body_q,
        state_in.body_qd,
        state_in.vbd.relaxation_history,
        state_in.vbd.relaxation_twist_reference,
    )
    saved_inputs = [arr.numpy().copy() for arr in inputs]
    indices = wp.array([0], dtype=wp.int32, device=device)
    for name in ("relaxation_history", "relaxation_twist_reference"):
        array = getattr(state_in.vbd, name)
        for invalid in (None, wp.zeros(model.joint_count + 1, dtype=array.dtype, device=device), array[indices]):
            state_out = model.state()
            setattr(state_out.vbd, name, invalid)
            with test.assertRaisesRegex(ValueError, name):
                solver.step(state_in, state_out, None, None, 0.01)
            for arr, saved in zip(inputs, saved_inputs, strict=True):
                np.testing.assert_array_equal(arr.numpy(), saved)

    # External rigid solvers can use infinite stiffness while relaxation is inactive.
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    model.vbd.rod_material_relaxation_time.zero_()
    model.vbd.rod_material_stretch_relaxation_ratio.zero_()
    external_ke = model.joint_target_ke.numpy().copy()
    external_ke[2] = float("inf")
    model.joint_target_ke.assign(external_ke)
    external_solver = newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    test.assertTrue(external_solver.is_notify_model_changed_graphable(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES))
    model.vbd.rod_material_relaxation_time.fill_(_branches(0.5))
    model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(2.0))
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # The external integrator can have Y stiffness alone. Only a matching live ratio needs VBD.
    model.vbd.rod_material_stretch_relaxation_ratio.zero_()
    external_ke[2:6] = (0.0, 0.0, 3.0, 0.0)
    model.joint_target_ke.assign(external_ke)
    model.vbd.rod_material_bend_relaxation_ratio.fill_(_branches(0.0, 2.0))
    external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    model.vbd.rod_material_bend_relaxation_ratio.fill_(_branches(2.0))
    with test.assertRaisesRegex(ValueError, "requires isotropic ROD shear and bend"):
        newton.solvers.SolverVBD(model)
    with test.assertRaisesRegex(ValueError, "requires isotropic ROD shear and bend"):
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Reset must validate rod relaxation state before mutating particle state.
    mixed_builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(mixed_builder)
    mixed_builder.add_particle(pos=wp.vec3(0.0, 0.0, 1.0), vel=wp.vec3(0.0), mass=1.0)
    mixed_link = mixed_builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    mixed_material = mixed_builder.add_rod_material(
        custom_attributes={
            "vbd:rod_material_relaxation_time": _branches(0.5),
            "vbd:rod_material_stretch_relaxation_ratio": _branches(2.0),
        }
    )
    test.assertNotIn("vbd:relaxation_history", mixed_builder.finalize(device=device).attribute_specs)
    mixed_joint = mixed_builder.add_joint_rod(-1, mixed_link, stretch_stiffness=1.0e3, rod_material_id=mixed_material)
    mixed_builder.add_articulation([mixed_joint])
    mixed_builder.color()
    mixed_model = mixed_builder.finalize(device=device)
    mixed_model.vbd.rod_material_relaxation_time.zero_()
    inactive_solver = newton.solvers.SolverVBD(mixed_model)
    test.assertFalse(inactive_solver._enable_rod_visco)
    mixed_model.vbd.rod_material_relaxation_time.fill_(_branches(0.5))
    mixed_model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(2.0))
    mixed_solver = newton.solvers.SolverVBD(mixed_model)
    bad_state = mixed_model.state()
    bad_state.particle_q.fill_(wp.vec3(3.0, 4.0, 5.0))
    bad_state.vbd.relaxation_history = None
    for reset_solver in (inactive_solver, mixed_solver):
        with test.assertRaisesRegex(ValueError, "relaxation_history"):
            reset_solver.reset(bad_state)
        np.testing.assert_array_equal(bad_state.particle_q.numpy(), [[3.0, 4.0, 5.0]])


def test_rod_creep_matches_backward_euler(test, device):
    """Match axial creep under a step load to the float64 backward-Euler recurrence."""
    params = {
        "stiffness": 1.0e3,
        "damping": 5.0,
        "mass": 1.0e-3,
        "ratio": (3.0, 0.0, 0.0, 1.0),
        "tau": (0.1, 0.0, 0.0, 0.5),
    }
    model, link = _axial_rod(device, gravity=9810.0, parent_body=True, **params)
    u = _creep(model, link, newton.solvers.SolverVBD(model, iterations=6), 30, 0.02, load=9.81, **params)
    test.assertGreater(u, 2.0 * 9.81 / (1.0e3 * (1.0 + 4.0)))

    # Large shear stiffness can erase the axial tangent with or without relaxation.
    for ratio, mass, iterations in ((0.0, 0.0025, 4), (5.0, 0.02, 20)):
        with test.subTest(ratio=ratio):
            weak = {"stiffness": 1.0, "damping": 0.0, "mass": mass, "tau": 0.1, "ratio": ratio}
            model, link = _axial_rod(device, gravity=1.0, shear_stiffness=9.0e7, **weak)
            solver = newton.solvers.SolverVBD(model, iterations=iterations)
            _creep(model, link, solver, 1, 0.1, load=mass, **weak)


def test_rod_relaxation_after_load_reversal(test, device):
    """Preserve the unloading force when two relaxation branches carry opposing histories."""
    # Both step stiffnesses are 128 N/m at release,
    # so a 1 nm displacement near equilibrium exercises a small but resolvable net force.
    hold_dt, release_dt, preload = 1 / 512, 27 / 512, 0.125
    mass = 256.0 * release_dt**2
    equilibrium = 1.0
    for direction in (1, -1):
        tau = hold_dt * np.array([0.5, 2.0])[::direction]
        stiffness = 128.0 * (1.0 + release_dt / tau)
        model, link = _axial_rod(
            device, stiffness=equilibrium, damping=0.0, mass=mass, ratio=stiffness / equilibrium, tau=tau, gravity=0.0
        )
        model.joint_X_p.fill_(wp.transform_identity())
        solver = newton.solvers.SolverVBD(model, iterations=6)
        state_0, state_1 = model.state(), model.state()
        state_0.body_q.fill_(wp.transform((0.0, 0.0, preload), wp.quat_identity()))
        solver.reset_relaxation_history(state_0)
        state_0.body_q.fill_(wp.transform((0.0, 0.0, -preload), wp.quat_identity()))
        decay = tau / (tau + hold_dt)
        hold_force = -preload * (equilibrium + 2.0 * np.sum(stiffness * decay))
        state_0.body_f.fill_(wp.spatial_vector(0.0, 0.0, hold_force, 0.0, 0.0, 0.0))
        solver.step(state_0, state_1, None, None, hold_dt)
        accepted = float(state_1.body_q.numpy()[link, 2])
        history = state_1.vbd.relaxation_history.numpy()[0, :2, _AXIAL]
        np.testing.assert_allclose(history - accepted, (preload - accepted) * decay, rtol=1.0e-9, atol=0.0)

        displacement = 1.0e-9
        state_1.body_q.fill_(wp.transform((0.0, 0.0, displacement), wp.quat_identity()))
        state_1.body_qd.zero_()
        state_1.body_f.zero_()
        solver.step(state_1, state_0, None, None, release_dt)
        gains = stiffness * tau / (tau + release_dt)
        inertial_stiffness = mass / release_dt**2
        expected = (inertial_stiffness * displacement + np.dot(gains, history)) / (
            inertial_stiffness + equilibrium + np.sum(gains)
        )
        np.testing.assert_allclose(state_0.body_q.numpy()[link, 2], expected, rtol=2.0e-6, atol=0.0)


def test_relaxation_restarts_from_a_state_copy(test, device):
    """Continue from a copied State on a new solver, including a posed twist crossing after the copy."""
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=5.0,
        mass=1.0e-3,
        ratio=(3.0, 1.0),
        twist_stiffness=0.01,
        twist_ratio=(50.0, 10.0),
        tau=(0.2, 1.0),
        inertia=0.1,
        gravity=9810.0,
    )
    solver = newton.solvers.SolverVBD(model, iterations=20)
    initial = model.state()
    pose = initial.body_q.numpy().copy()
    pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.13))
    initial.body_q.assign(pose)
    solver.reset_relaxation_history(initial)

    def advance(active_solver, state_0, steps):
        state_1 = model.state()
        for _ in range(steps):
            active_solver.step(state_0, state_1, None, None, 0.01)
            state_0, state_1 = state_1, state_0
        return state_0

    middle = advance(solver, initial, 10)
    checkpoint = model.state()
    checkpoint.assign(middle)

    def cross_boundary(state):
        q = state.body_q.numpy().copy()
        q[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.15))
        state.body_q.assign(q)

    cross_boundary(middle)
    solver.coupling_notify_input_state_update(middle, newton.StateFlags.BODY_Q | newton.StateFlags.BODY_QD)
    reference = advance(solver, middle, 10)
    test.assertLess(reference.vbd.relaxation_twist_reference.numpy()[0], -3.0)

    for omitted in (None, "relaxation_history", "relaxation_twist_reference"):
        restart = model.state()
        restart.assign(checkpoint)
        if omitted is not None:
            getattr(restart.vbd, omitted).zero_()
        cross_boundary(restart)
        continued = advance(newton.solvers.SolverVBD(model, iterations=20), restart, 10)
        if omitted is None:
            np.testing.assert_allclose(continued.body_q.numpy(), reference.body_q.numpy(), atol=1.0e-6)
            np.testing.assert_allclose(
                continued.vbd.relaxation_history.numpy(), reference.vbd.relaxation_history.numpy(), atol=1.0e-6
            )
        else:
            test.assertGreater(
                _relative_angle(continued.body_q.numpy()[link, 3:], reference.body_q.numpy()[link, 3:]), 0.01
            )


def test_held_bend_twist_and_stretch_relaxation(test, device):
    """Balance held bend, twist, and stretch loads across changing timesteps."""
    model, link, solver, state_0, state_1, pose = _held_link(device)
    decay_product = 1.0
    for dt in [0.01] * 4 + [0.025] * 4:
        before = state_0.vbd.relaxation_history.numpy().copy()
        decay_product *= _HELD_TAU / (_HELD_TAU + dt)
        state_0.body_f.assign(_held_load(model, link, 1.0 + _HELD_RATIO * decay_product))
        solver.step(state_0, state_1, None, None, dt)
        np.testing.assert_array_equal(state_0.vbd.relaxation_history.numpy(), before)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        expected = np.array([_HELD_BEND, 0.0, _HELD_EXTENSION]) * (1.0 - decay_product)
        np.testing.assert_allclose(state_1.vbd.relaxation_history.numpy()[0, 0, [0, 1, _AXIAL]], expected, atol=2.0e-6)
        state_0, state_1 = state_1, state_0

    # Two time scales contribute to the same twist moment.
    ratio, tau, phi = np.array([2.3, 0.7]), np.array([0.12, 5.6]), 0.3
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=0.0,
        mass=1.0,
        ratio=0.0,
        tau=tau,
        gravity=0.0,
        inertia=0.1,
        twist_ratio=ratio,
    )
    solver = newton.solvers.SolverVBD(model, iterations=20)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    pose[link, 3:] = (0.0, 0.0, np.sin(0.5 * phi), np.cos(0.5 * phi))
    state_0.body_q.assign(pose)
    decay = np.ones(2)
    for dt in [0.01] * 4 + [0.025] * 4:
        decay *= tau / (tau + dt)
        force = np.zeros((model.body_count, 6), dtype=np.float32)
        force[link, 5] = phi * (1.0 + np.sum(ratio * decay))
        state_0.body_f.assign(force)
        solver.step(state_0, state_1, None, None, dt)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        history = state_1.vbd.relaxation_history.numpy()[0]
        np.testing.assert_allclose(history[:2, _TWIST], phi * (1.0 - decay), atol=4.0e-6)
        np.testing.assert_allclose(history[2:, _TWIST], phi, atol=4.0e-6)
        np.testing.assert_allclose(history[:, [0, 1, _AXIAL]], 0.0, atol=2.0e-6)
        state_0, state_1 = state_1, state_0

    # Resolve the release force from a small pulse on a preloaded rod.
    dt, tau, branch_ke, mass, equilibrium = 1.0 / 1600.0, 5.6, 2.0e4, 0.1, 1.0e-3
    model, link = _axial_rod(
        device, stiffness=equilibrium, damping=0.0, mass=mass, ratio=branch_ke / equilibrium, tau=tau, gravity=0.0
    )
    # Set the relaxed extension to 1 mm with the body at the origin so the release displacement is measurable.
    model.joint_X_p.fill_(wp.transform(wp.vec3(0.0, 0.0, -0.001), wp.quat_identity()))
    solver = newton.solvers.SolverVBD(model, iterations=1)
    state_0, state_1 = model.state(), model.state()
    state_0.body_q.fill_(wp.transform_identity())
    solver.reset_relaxation_history(state_0)
    preload = float(state_0.vbd.relaxation_history.numpy()[0, 0, _AXIAL])
    gain = branch_ke * tau / (tau + dt)
    diagonal = mass / dt**2 + equilibrium + gain
    state_0.body_f.fill_(wp.spatial_vector(0.0, 0.0, diagonal * 4.0e-7 + equilibrium * preload, 0.0, 0.0, 0.0))
    solver.step(state_0, state_1, None, None, dt)
    # An inactive branch tracks the actual extension at the end of the pulse.
    history = state_1.vbd.relaxation_history.numpy()[0, :, _AXIAL]
    extension = np.float32(preload + float(state_1.body_q.numpy()[link, 2]))
    test.assertEqual(history[1], extension)
    increment = (float(extension) - preload) * dt / (tau + dt)
    test.assertGreater(increment, 0.0)
    np.testing.assert_allclose(history[0] - preload, increment, rtol=1.0e-5, atol=0.0)

    state_1.body_q.fill_(wp.transform_identity())
    state_1.body_qd.zero_()
    state_1.body_f.zero_()
    solver.step(state_1, state_0, None, None, dt)
    release_displacement = float(state_0.body_q.numpy()[link, 2])
    np.testing.assert_allclose(
        diagonal * release_displacement, gain * increment - equilibrium * preload, rtol=1.0e-4, atol=1.0e-12
    )


def test_twist_relaxation_across_principal_angle_and_bodies(test, device):
    """Preserve unwrapped multi-turn twist across +/-pi and balance equal-and-opposite body moments."""
    # A weak equilibrium spring keeps the step on the far side of the angle cut.
    twist_stiffness = 0.01
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=0.0,
        mass=1.0,
        ratio=0.0,
        tau=0.5,
        gravity=0.0,
        inertia=0.1,
        twist_stiffness=twist_stiffness,
        twist_ratio=2.0 / twist_stiffness,
    )
    for sign in (1.0, -1.0):
        solver = newton.solvers.SolverVBD(model, iterations=20)
        state_0, state_1 = model.state(), model.state()
        pose = state_0.body_q.numpy().copy()
        pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), sign * 3.13))
        state_0.body_q.assign(pose)
        solver.reset_relaxation_history(state_0)
        pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), sign * 3.15))
        state_0.body_q.assign(pose)
        force = np.zeros((model.body_count, 6), dtype=np.float32)
        force[link, 5] = sign * (twist_stiffness * (3.15 - 2 * np.pi) + 2.0 * 0.5 / 0.6 * 0.02)
        state_0.body_f.assign(force)
        solver.step(state_0, state_1, None, None, 0.1)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        np.testing.assert_allclose(
            state_1.vbd.relaxation_twist_reference.numpy(), sign * (3.15 - 2 * np.pi), atol=1.0e-6
        )

    # Returning from two radians to near zero stays in the same twist chart.
    model.vbd.rod_material_twist_relaxation_ratio.fill_(_branches(1.0e8 / twist_stiffness))
    solver = newton.solvers.SolverVBD(model, iterations=8)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 2.0))
    state_0.body_q.assign(pose)
    solver.step(state_0, state_1, None, None, 0.5)
    # Inertial torque balances the equilibrium spring and the branch at half stiffness.
    angle = float(state_1.vbd.relaxation_twist_reference.numpy()[0])
    expected = 0.4 * 2.0 / (0.4 + twist_stiffness + 5.0e7)
    np.testing.assert_allclose(angle, expected, rtol=2.0e-6, atol=0.0)
    np.testing.assert_allclose(state_1.vbd.relaxation_history.numpy()[0, 0, _TWIST], 0.5 * angle, rtol=2.0e-6, atol=0.0)

    # Accumulate > pi of elastic twist on a slow branch across multiple turns.
    tau, branch_ke, dt = np.array([4.0, 0.5]), np.array([2.0, 1.0]), 0.05
    model.vbd.rod_material_relaxation_time.fill_(_branches(*tau))
    model.vbd.rod_material_twist_relaxation_ratio.fill_(_branches(*(branch_ke / twist_stiffness)))
    solver = newton.solvers.SolverVBD(model, iterations=0)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    expected_z = np.zeros(2)
    theta = 0.0
    for step in range(1, 21):
        theta = step * 0.7  # Cross both pi and 3*pi while every increment stays below half a turn.
        pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), theta))
        state_0.body_q.assign(pose)
        state_0.body_qd.zero_()
        solver.step(state_0, state_1, None, None, dt)
        expected_z += dt / (tau + dt) * (theta - expected_z)
        state_0, state_1 = state_1, state_0
    reference = float(state_0.vbd.relaxation_twist_reference.numpy()[0])
    unwrapped_z = state_0.vbd.relaxation_history.numpy()[0, :2, _TWIST] + (theta - reference)
    np.testing.assert_allclose(unwrapped_z, expected_z, atol=1.0e-5)
    test.assertGreater(theta - expected_z[0], np.pi)

    dt_hold = 0.001
    theta += 0.02
    pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), theta))
    state_0.body_q.assign(pose)
    state_0.body_qd.zero_()
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[link, 5] = twist_stiffness * (theta - 4 * np.pi) + np.sum(
        branch_ke * tau / (tau + dt_hold) * (theta - expected_z)
    )
    state_0.body_f.assign(force)
    solver.coupling_notify_input_state_update(state_0, newton.StateFlags.BODY_Q | newton.StateFlags.BODY_QD, dt=dt_hold)
    solver.iterations = 20
    solver.step(state_0, state_1, None, None, dt_hold)
    np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)

    # Free two-body angular momentum balance under a transient twist branch.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    inertia = np.array([0.2, 0.1])
    bodies = [builder.add_link(xform=_HELD_FRAME, mass=1.0, inertia=wp.mat33(np.eye(3) * val)) for val in inertia]
    joints = [
        builder.add_joint_free(bodies[0]),
        builder.add_joint_rod(
            bodies[0],
            bodies[1],
            stretch_stiffness=1.0e3,
            bend_stiffness=1.0,
            twist_stiffness=1.0,
            rod_material_id=builder.add_rod_material(
                custom_attributes={
                    "vbd:rod_material_relaxation_time": _branches(0.5),
                    "vbd:rod_material_twist_relaxation_ratio": _branches(2.0),
                }
            ),
        ),
    ]
    builder.add_articulation(joints)
    builder.color()
    pair_model = builder.finalize(device=device)
    pair_solver = newton.solvers.SolverVBD(pair_model, iterations=20)
    s0, s1 = pair_model.state(), pair_model.state()
    axis = np.asarray(wp.quat_rotate(wp.transform_get_rotation(_HELD_FRAME), wp.vec3(0.0, 0.0, 1.0)))
    velocity = s0.body_qd.numpy()
    velocity[bodies[1], 3:] = axis
    s0.body_qd.assign(velocity)
    for _ in range(16):
        pair_solver.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
    spin = s0.body_qd.numpy()[bodies, 3:]
    test.assertGreater(spin[0] @ axis, 0.1)
    np.testing.assert_allclose(inertia @ spin, inertia[1] * axis, atol=1.0e-4)


def test_notify_row_isolation_and_dahl_composition(test, device):
    """Apply live notify edits, isolate bend/twist rows, and compose independently with Dahl hysteresis."""
    params = {"stiffness": 1.0e3, "damping": 5.0, "mass": 1.0e-3, "tau": 0.2}
    model, link = _axial_rod(device, gravity=9810.0, ratio=3.0, **params)
    solver = newton.solvers.SolverVBD(model, iterations=12)
    model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(1.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    test.assertEqual(solver._joint_visco.numpy()[0, 0, 3], 3.0e3)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    _creep(model, link, solver, 15, 0.01, load=9.81, ratio=1.5, **params)
    # Switching the last branch off on a live solver keeps the buffer, with zero gains.
    model.vbd.rod_material_stretch_relaxation_ratio.zero_()
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_array_equal(solver._joint_visco.numpy(), 0.0)
    solver.reset(model.state())
    _creep(model, link, solver, 5, 0.01, load=9.81, ratio=0.0, **params)

    # With gravity balanced by the equilibrium spring, re-enabling a relaxed branch must not move the link.
    state_in, state_out = model.state(), model.state()
    solver.reset(state_in)
    extension = 9.81 / params["stiffness"]
    pose = state_in.body_q.numpy()
    pose[link, 2] += extension
    state_in.body_q.assign(pose)
    solver.step(state_in, state_out, None, None, 0.01)
    np.testing.assert_allclose(state_out.vbd.relaxation_history.numpy()[0, 0, _AXIAL], extension, atol=1.0e-7)
    model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(1.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    solver.step(state_out, state_in, None, None, 0.01)
    np.testing.assert_allclose(state_in.body_q.numpy()[link, 2], 0.1 + extension, atol=1.0e-7)

    # Stretch has zero ratio and twist has zero equilibrium stiffness. Neither needs history.
    zero_model, _ = _axial_rod(device, gravity=0.0, ratio=0.0, twist_stiffness=0.0, twist_ratio=2.0, **params)
    test.assertNotIn("vbd:relaxation_history", zero_model.attribute_specs)
    test.assertFalse(newton.solvers.SolverVBD(zero_model)._enable_rod_visco)
    zero_model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(1.0))
    with test.assertRaisesRegex(ValueError, "SolverVBD.register_custom_attributes"):
        newton.solvers.SolverVBD(zero_model)

    inactive_model, _ = _axial_rod(device, gravity=0.0, ratio=1.0, **params)
    inactive_model.vbd.rod_material_stretch_relaxation_ratio.zero_()
    inactive_solver = newton.solvers.SolverVBD(inactive_model)
    external = newton.solvers.SolverVBD(inactive_model, integrate_with_external_rigid_solver=True)
    inactive_model.vbd.rod_material_stretch_relaxation_ratio.fill_(_branches(1.0))
    inactive_solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    with test.assertRaisesRegex(ValueError, "new SolverVBD"):
        inactive_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Explicit initialization and reset work on reserved history while stepping remains elastic.
    inactive_state = inactive_model.state()
    inactive_state.body_q.fill_(wp.transform(wp.vec3(0.0, 0.0, 0.125), wp.quat_identity()))
    with wp.ScopedCapture(device=device) as captured_notify:
        inactive_model.vbd.rod_material_stretch_relaxation_ratio.zero_()
        external.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        inactive_solver.reset_relaxation_history(inactive_state)
    wp.capture_launch(captured_notify.graph)
    np.testing.assert_array_equal(inactive_model.vbd.rod_material_stretch_relaxation_ratio.numpy(), 0.0)
    np.testing.assert_allclose(
        inactive_state.vbd.relaxation_history.numpy()[0, :, _AXIAL], 0.025, rtol=0.0, atol=1.0e-8
    )
    # Swapping States after an elastic step must preserve both reserved history fields.
    inactive_state.vbd.relaxation_twist_reference.fill_(0.25)
    next_state = inactive_model.state()
    inactive_solver.step(inactive_state, next_state, None, None, 0.01)
    np.testing.assert_array_equal(
        next_state.vbd.relaxation_history.numpy(), inactive_state.vbd.relaxation_history.numpy()
    )
    np.testing.assert_array_equal(next_state.vbd.relaxation_twist_reference.numpy(), 0.25)
    inactive_solver.reset(inactive_state, flags=0)
    np.testing.assert_array_equal(
        inactive_state.vbd.relaxation_history.numpy(), inactive_model.vbd.relaxation_history.numpy()
    )

    # Bend-only branch ignores pure twist and twist-only branch ignores pure bend.
    for relaxed_row, angular_axis in (("bend_ratio", 5), ("twist_ratio", 3)):
        poses = []
        for ratio in (0.0, 5.0):
            row_model, row_link = _axial_rod(
                device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=0.0, tau=0.5, gravity=0.0, **{relaxed_row: ratio}
            )
            row_solver = newton.solvers.SolverVBD(row_model, iterations=8)
            s0, s1 = row_model.state(), row_model.state()
            qd = s0.body_qd.numpy()
            qd[row_link, angular_axis] = 1.0
            s0.body_qd.assign(qd)
            for _ in range(8):
                row_solver.step(s0, s1, None, None, 0.01)
                s0, s1 = s1, s0
            poses.append(s0.body_q.numpy()[row_link])
        np.testing.assert_allclose(poses[0], poses[1], atol=1.0e-6)

    # Dahl friction and viscoelastic relaxation evolve independent histories and both act on release.
    runs = {}
    cycle = np.concatenate((np.linspace(0.0, 0.3, 6), np.linspace(0.3, 0.12, 4)))
    for name, eps_max, ratio in (("dahl", 0.05, 0.0), ("sls", 0.0, 5.0), ("both", 0.05, 5.0)):
        d_model, d_link = _axial_rod(
            device, stiffness=1.0e4, damping=0.0, mass=1.0, ratio=0.0, tau=0.3, gravity=0.0, bend_ratio=ratio
        )
        d_model.vbd.dahl_eps_max.fill_(eps_max)
        d_model.vbd.dahl_tau.fill_(0.2 if eps_max > 0.0 else 0.0)
        d_solver = newton.solvers.SolverVBD(d_model, iterations=0)
        s0, s1 = d_model.state(), d_model.state()
        for theta in cycle:
            pose = s0.body_q.numpy()
            pose[d_link, 3:] = (np.sin(0.5 * theta), 0.0, 0.0, np.cos(0.5 * theta))
            s0.body_q.assign(pose)
            s0.body_qd.zero_()
            d_solver.step(s0, s1, None, None, 0.025)
            s0, s1 = s1, s0
        relaxation = s0.vbd.relaxation_history.numpy().copy() if ratio else None
        histories = (relaxation, d_solver.joint_sigma_prev.numpy().copy())
        d_solver.iterations = 15
        for _ in range(12):
            d_solver.step(s0, s1, None, None, 0.01)
            s0, s1 = s1, s0
        runs[name] = (histories, s0.body_q.numpy()[d_link].copy())

    np.testing.assert_array_equal(runs["both"][0][0], runs["sls"][0][0])
    np.testing.assert_array_equal(runs["both"][0][1], runs["dahl"][0][1])
    test.assertGreater(_relative_angle(runs["both"][1][3:], runs["dahl"][1][3:]), 0.01)
    test.assertGreater(_relative_angle(runs["both"][1][3:], runs["sls"][1][3:]), 1.0e-3)


def test_relaxation_history_reset_capture_and_pose_init(test, device):
    """Verify masked reset, CUDA graph capture parity, and pose-based reset_relaxation_history initialization."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverVBD.register_custom_attributes(template)
    rod = newton.Rod.create_straight(
        start=wp.vec3(0.0, 0.0, 1.0), direction=wp.vec3(1.0, 0.0, 0.0), length=0.4, segment_count=4, radius=0.004
    )
    material = template.add_rod_material(
        custom_attributes={
            "vbd:rod_material_relaxation_time": _branches(0.2, 0.3),
            "vbd:rod_material_bend_relaxation_ratio": _branches(2.0),
            "vbd:rod_material_twist_relaxation_ratio": _branches(1.5),
            "vbd:rod_material_stretch_relaxation_ratio": _branches(0.0, 3.0),
        }
    )
    bodies, _ = template.add_rod(rod=rod, rod_material_id=material, stretch_stiffness=2.0e3, bend_stiffness=0.05)
    template.body_flags[bodies[0]] = int(newton.BodyFlags.KINEMATIC)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()))
    builder.color()

    results = []
    for captured in (False, True) if wp.get_device(device).is_cuda else (False,):
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverVBD(model, iterations=8)
        state_0, state_1 = model.state(), model.state()
        world = model.joint_world.numpy()
        child = model.joint_child.numpy()
        pose = state_0.body_q.numpy().copy()
        for world_id in (0, 1):
            tip = int(child[np.flatnonzero(world == world_id)[-1]])
            pose[tip, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.2) * wp.quat(*pose[tip, 3:]))
        state_0.body_q.assign(pose)
        dt = 1.0 / 300.0
        if captured:
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state_0, state_1, None, None, dt)
                solver.step(state_1, state_0, None, None, dt)
        for step in range(6):
            if step in (2, 4):
                # Rebind one world without resetting its State or rebuilding a captured graph.
                history = state_0.vbd.relaxation_history.numpy().copy()
                bindings = model.joint_rod_material.numpy().copy()
                selected = (world == 1) & (bindings >= 0)
                bindings[selected] = 0 if step == 2 else 1
                model.joint_rod_material.assign(bindings)
                model.vbd.rod_material_stretch_relaxation_ratio.assign([[0, 0, 0, 0], [0, 3, 0, 0]])
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
                np.testing.assert_array_equal(state_0.vbd.relaxation_history.numpy(), history)
                np.testing.assert_array_equal(
                    solver._joint_visco.numpy()[selected, 1, _AXIAL], 0 if step == 2 else 6.0e3
                )
            if captured:
                wp.capture_launch(capture.graph)
            else:
                solver.step(state_0, state_1, None, None, dt)
                solver.step(state_1, state_0, None, None, dt)
        results.append(
            (
                state_0.body_q.numpy().copy(),
                state_0.vbd.relaxation_history.numpy().copy(),
                state_0.vbd.relaxation_twist_reference.numpy().copy(),
            )
        )

        copied = model.state()
        copied.assign(state_0)
        solver.reset_relaxation_history(copied)
        relaxed = copied.vbd.relaxation_history.numpy().copy()
        previous = state_0.vbd.relaxation_history.numpy().copy()
        mask = wp.array([True, False, False], dtype=wp.bool, device=device)
        state_0.vbd.relaxation_twist_reference.fill_(
            0.3
        )  # Distinguish a preserved reference from this near-zero twist.
        if captured:
            with wp.ScopedCapture(device=device) as init_cap:
                solver.reset_relaxation_history(state_0, world_mask=mask)
            wp.capture_launch(init_cap.graph)
        else:
            solver.reset_relaxation_history(state_0, world_mask=mask)
        np.testing.assert_array_equal(state_0.vbd.relaxation_history.numpy()[world == 0], relaxed[world == 0])
        np.testing.assert_array_equal(state_0.vbd.relaxation_history.numpy()[world == 1], previous[world == 1])
        reference = state_0.vbd.relaxation_twist_reference.numpy()
        selected_rods = (world == 0) & (model.joint_type.numpy() == int(newton.JointType.ROD))
        np.testing.assert_array_equal(
            reference[selected_rods], copied.vbd.relaxation_twist_reference.numpy()[selected_rods]
        )
        np.testing.assert_array_equal(reference[~selected_rods], np.float32(0.3))

        before = state_0.vbd.relaxation_history.numpy().copy()
        state_0.vbd.relaxation_twist_reference.fill_(0.3)
        solver.reset(state_0, world_mask=mask, flags=0)
        np.testing.assert_array_equal(state_0.vbd.relaxation_history.numpy()[world == 0], 0.0)
        np.testing.assert_array_equal(state_0.vbd.relaxation_history.numpy()[world == 1], before[world == 1])
        reference = state_0.vbd.relaxation_twist_reference.numpy()
        np.testing.assert_array_equal(reference[world == 0], 0.0)
        np.testing.assert_array_equal(reference[world == 1], np.float32(0.3))

    if len(results) == 2:
        for eager_arr, captured_arr in zip(results[0], results[1], strict=True):
            np.testing.assert_array_equal(eager_arr, captured_arr)

    # Relaxed deformed pose stays stationary under equilibrium load alone, whereas unrelaxed history drifts.
    relaxed_history = np.tile([_HELD_BEND, 0.0, 0.0, _HELD_EXTENSION], (4, 1))
    drift = {}
    for relaxed in (True, False):
        h_model, h_link, h_solver, s0, s1, h_pose = _held_link(device)
        if relaxed:
            with test.assertRaisesRegex(ValueError, "required"):
                h_solver.reset_relaxation_history(None)
            h_solver.reset_relaxation_history(s0)
            np.testing.assert_allclose(s0.vbd.relaxation_history.numpy()[0], relaxed_history, atol=2.0e-6)
        force = _held_load(h_model, h_link, 1.0)
        s0.body_f.assign(force)
        h_solver.step(s0, s1, None, None, 0.02)
        q = s1.body_q.numpy()[h_link]
        drift[relaxed] = float(
            max(np.abs(q[:3] - h_pose[h_link, :3]).max(), _relative_angle(q[3:], h_pose[h_link, 3:]))
        )
    test.assertLess(drift[True], 2.0e-6)
    test.assertGreater(drift[False], 1.0e-3)


@requires("pxr.Usd", "newton_usd_schemas")
def test_usd_cable_material_authors_relaxation(test, device):
    """Match a loaded USD cable's pose and relaxation history to an identical builder-authored material."""
    from pxr import Gf, Sdf, UsdGeom

    stage = _deformable_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # Use values exactly representable in float32 so USD and the builder compute the same masses and stiffnesses.
    points = [(0.0, 0.0, 1.0), (0.125, 0.0, 1.0), (0.3125, 0.0, 1.0), (0.375, 0.0, 1.0)]
    radius, youngs, poissons = 1.0 / 128.0, 1.0e6, 0.25
    prim = _add_cable_curve(stage, "/World/Cable", points, thickness=2.0 * radius).GetPrim()
    material = _bind_deformable_material(stage, prim, "/World/Material", youngsModulus=youngs, poissonsRatio=poissons)
    material.GetPrim().AddAppliedSchema("NewtonVbdCurvesMaterialAPI")
    authored = {
        "relaxation_time": (3.5, 0.5, 0.0, 0.0),
        "bend_relaxation_ratio": (9.9, 0.0, 0.0, 0.0),
        "twist_relaxation_ratio": (4.0, 0.0, 0.0, 0.0),
        "stretch_relaxation_ratio": (0.0, 2.0, 0.0, 0.0),
    }
    for name, usd_name in (
        ("relaxation_time", "vbd:rod:relaxationTime"),
        ("bend_relaxation_ratio", "vbd:rod:bendRelaxationRatio"),
        ("twist_relaxation_ratio", "vbd:rod:twistRelaxationRatio"),
        ("stretch_relaxation_ratio", "vbd:rod:stretchRelaxationRatio"),
    ):
        material.GetPrim().CreateAttribute(f"newton:{usd_name}", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*authored[name])
        )
    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    cables = builder.add_usd(stage, return_deformable_results=True)["path_cable_map"]
    bodies, joints = cables["/World/Cable"]
    control_material = builder.add_rod_material(
        custom_attributes={f"vbd:rod_material_{key}": value for key, value in authored.items()}
    )
    control_bodies, control_joints = builder.add_rod(
        rod=newton.Rod(points, radius=radius, youngs_modulus=youngs, poissons_ratio=poissons),
        rod_material_id=control_material,
    )
    builder.color()
    model = builder.finalize(device=device)
    test.assertEqual(len(joints), 2)

    # Give both rods the same bend, twist and axial displacement. Free fall alone would leave the branches unloaded.
    solver = newton.solvers.SolverVBD(model, iterations=2)
    packed = solver._joint_visco.numpy()
    np.testing.assert_allclose(packed[joints], packed[control_joints], rtol=1.0e-6)
    lengths = np.array([0.15625, 0.125])
    # The same ratio follows each joint's equilibrium stiffness on a nonuniform cable.
    bend_rigidity = youngs * np.pi * radius**4 / 4
    np.testing.assert_allclose(
        packed[joints, 0, 1], authored["bend_relaxation_ratio"][0] * bend_rigidity / lengths, rtol=1.0e-6
    )
    state_in, state_out = model.state(), model.state()
    pose = state_in.body_q.numpy()
    children = model.joint_child.numpy()
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 0.0)), 0.1)
    for child in children[[joints[0], control_joints[0]]]:
        pose[child, 0] += 0.01
        pose[child, 3:] = rotation * wp.quat(*pose[child, 3:])
    state_in.body_q.assign(pose)
    solver.step(state_in, state_out, None, None, 0.001)
    history = state_out.vbd.relaxation_history.numpy()
    test.assertGreater(np.max(np.abs(history[joints, 0, _BEND])), 1.0e-6)
    test.assertGreater(np.max(np.abs(history[joints, 0, _TWIST])), 1.0e-6)
    test.assertGreater(np.max(np.abs(history[joints, 1, _AXIAL])), 1.0e-7)
    np.testing.assert_allclose(history[joints], history[control_joints], atol=1.0e-7)
    poses = state_out.body_q.numpy()
    np.testing.assert_allclose(poses[bodies], poses[control_bodies], atol=1.0e-7)


class TestVBDRelaxation(unittest.TestCase):
    def test_rod_material_coefficients(self):
        """Reject invalid coefficients before float32 conversion can hide an invalid or inactive branch."""
        tiny = np.finfo(np.longdouble).tiny
        for value, message in (
            ((1.0,), "four branch values"),
            (wp.vec4h(-0.5, 0.0, 0.0, 0.0), "nonnegative"),
            ((0.5 + 1j, 0.0, 0.0, 0.0), "nonnegative"),
            ((-tiny, 0.0, 0.0, 0.0), "nonnegative"),
            ((tiny, 0.0, 0.0, 0.0), "round.*zero"),
        ):
            with self.subTest(value=value):
                builder = newton.ModelBuilder()
                newton.solvers.SolverVBD.register_custom_attributes(builder)
                builder.add_rod_material(custom_attributes={"vbd:rod_material_relaxation_time": value})
                with self.assertRaisesRegex(ValueError, f"relaxation_time.*{message}"):
                    builder.finalize(device="cpu")

    def test_rod_material_default(self):
        """A registered default activates history on bound rows unless explicitly overridden."""
        builder = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        time = "vbd:rod_material_relaxation_time"
        builder.custom_attributes[time].default = _branches(0.5)
        builder.custom_attributes["vbd:rod_material_stretch_relaxation_ratio"].default = _branches(2.0)
        for attrs in (None, {time: _branches(0.0)}):
            material = builder.add_rod_material(custom_attributes=attrs)
            link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joint = builder.add_joint_rod(-1, link, stretch_stiffness=100.0, rod_material_id=material)
            builder.add_articulation([joint])
        builder.color()
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverVBD(model)
        np.testing.assert_array_equal(solver._joint_visco.numpy()[:, 0, _AXIAL], [200.0, 0.0])

    def test_rod_material_history_ownership(self):
        """A foreign history declaration cannot supply or override VBD's State templates."""
        builder = newton.ModelBuilder()
        rod = newton.Rod.create_straight(start=(0, 0, 0), direction=(1, 0, 0), length=0.5, segment_count=3, radius=0.01)
        _, joints = builder.add_rod(rod=rod, bend_stiffness=1.0)
        batch = newton.ModelBuilder()
        newton.solvers.SolverVBD.register_custom_attributes(batch)
        material = batch.add_rod_material(
            custom_attributes={
                "vbd:rod_material_relaxation_time": _branches(0.5),
                "vbd:rod_material_bend_relaxation_ratio": _branches(2.0),
            }
        )
        batch.add_rod(rod=rod, rod_material_id=material, bend_stiffness=1.0)
        # This foreign default compares equal to VBD's scalar zero but builds a 2-D array.
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="relaxation_twist_reference",
                namespace="vbd",
                dtype=wp.float32,
                frequency=newton.Model.AttributeFrequency.JOINT,
                assignment=newton.Model.AttributeAssignment.STATE,
                default=np.zeros(1, dtype=np.float32),
            )
        )
        builder.color()
        with self.assertRaisesRegex(ValueError, "reserved for VBD rod"):
            newton.solvers.SolverVBD.register_custom_attributes(builder)
        builder.add_builder(batch)
        with self.assertRaisesRegex(ValueError, "reserved for VBD rod"):
            builder.finalize(device="cpu")

        # A registered destination rejects history rows copied from another builder.
        builder.custom_attributes["vbd:relaxation_twist_reference"].values[joints[0]] = 0.25
        batch.add_builder(builder)
        with self.assertRaisesRegex(ValueError, r"model\.vbd\.relaxation_twist_reference"):
            batch.finalize(device="cpu")


devices = get_test_devices()
add_function_test(TestVBDRelaxation, "test_visco_primitives", test_visco_primitives, devices=devices)
add_function_test(
    TestVBDRelaxation,
    "test_relaxation_parameters_enable_and_validate",
    test_relaxation_parameters_enable_and_validate,
    devices=["cpu"],
)
add_function_test(
    TestVBDRelaxation,
    "test_rod_creep_matches_backward_euler",
    test_rod_creep_matches_backward_euler,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_rod_relaxation_after_load_reversal",
    test_rod_relaxation_after_load_reversal,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_relaxation_restarts_from_a_state_copy",
    test_relaxation_restarts_from_a_state_copy,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_held_bend_twist_and_stretch_relaxation",
    test_held_bend_twist_and_stretch_relaxation,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_twist_relaxation_across_principal_angle_and_bodies",
    test_twist_relaxation_across_principal_angle_and_bodies,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_notify_row_isolation_and_dahl_composition",
    test_notify_row_isolation_and_dahl_composition,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_relaxation_history_reset_capture_and_pose_init",
    test_relaxation_history_reset_capture_and_pose_init,
    devices=devices,
)
add_function_test(
    TestVBDRelaxation,
    "test_usd_cable_material_authors_relaxation",
    test_usd_cable_material_authors_relaxation,
    devices=["cpu"],
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
