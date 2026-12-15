# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for viscoelastic relaxation of VBD rod joints."""

import unittest
from dataclasses import replace

import numpy as np
import warp as wp

import newton
from newton._src.solvers.vbd.rod_relaxation_kernels import (
    visco_step_stiffness,
    visco_update_history,
)
from newton.solvers.experimental.coupled import ModelView, SolverCoupled, SolverCoupledProxy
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
    bend_ke=0.0,
    twist_ke=0.0,
    ke=0.0,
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
        **{
            name: _branches(*np.atleast_1d(value))
            for name, value in (
                ("relaxation_time", tau),
                ("stretch_relaxation_ratio", ratio),
                ("stretch_relaxation_rigidity", ke),
                ("bend_relaxation_ratio", bend_ratio),
                ("twist_relaxation_ratio", twist_ratio),
                ("bend_relaxation_rigidity", bend_ke),
                ("twist_relaxation_rigidity", twist_ke),
            )
        }
    )
    joint = builder.add_joint_rod(
        parent,
        link,
        rod_material_id=material,
        dual_length=1.0,  # a rigidity of X N or N*m^2 then gives a joint stiffness of X
        parent_xform=wp.transform_identity() if parent_body else origin,
        child_xform=wp.transform_identity(),
        stretch_stiffness=stiffness,
        shear_stiffness=shear_stiffness,
        stretch_damping=damping,
        bend_stiffness=bend_stiffness,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    return model, link


def _creep(model, link, solver, steps, dt, *, stiffness, damping, mass, ratio, tau, load, ke=0.0):
    """Verify each step against the float64 backward-Euler recurrence and return the final extension."""
    state_0, state_1 = model.state(), model.state()
    initial_pose = state_0.body_q.numpy()[link].copy()
    axis = np.asarray(wp.quat_rotate(wp.quat(*initial_pose[3:]), wp.vec3(0.0, 0.0, 1.0)))
    tau = np.atleast_1d(tau)
    branch = np.atleast_1d(ratio) * stiffness + np.atleast_1d(ke)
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
    """Activate only branches with positive time and stiffness, enforce mutual exclusion, and reject invalid inputs."""
    model, _ = _axial_rod(device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=2.0, tau=0.5, gravity=0.0)
    for ratio, tau in (((0.0,), (0.5,)), ((2.0,), (0.0,)), ((0.0, 2.0), (0.5, 0.0))):
        model.rod_material_stretch_relaxation_ratio.fill_(_branches(*ratio))
        model.rod_material_relaxation_time.fill_(_branches(*tau))
        test.assertEqual(newton.solvers.SolverVBD(model)._joint_visco.shape[0], 0)

    model.rod_material_stretch_relaxation_ratio.fill_(_branches(0.0, 2.0))
    model.rod_material_relaxation_time.fill_(_branches(0.5, 0.5))
    solver = newton.solvers.SolverVBD(model, iterations=4)
    test.assertGreater(solver._joint_visco.shape[0], 0)

    for name in (
        "relaxation_time",
        "bend_relaxation_ratio",
        "twist_relaxation_ratio",
        "stretch_relaxation_ratio",
        "bend_relaxation_rigidity",
        "twist_relaxation_rigidity",
        "stretch_relaxation_rigidity",
    ):
        test.assertEqual(
            model.get_attribute_notify_flags(f"rod_material_{name}"), newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        )
        array = getattr(model, f"rod_material_{name}")
        saved = array.numpy().copy()
        for invalid in (-1.0, float("nan"), float("inf")):
            array.fill_(_branches(0.0, 0.0, 0.0, invalid))
            with test.assertRaisesRegex(ValueError, rf"model\.rod_material_{name} "):
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        array.assign(saved)

    # Inputs can be finite even when converting a ratio or adding the rounded branch stiffness overflows.
    packed = solver._joint_visco.numpy().copy()
    material = solver.joint_material_k.numpy().copy()
    authored = model.joint_target_ke.numpy().copy()
    largest = np.finfo(np.float32).max
    gap = float(largest) - float(np.nextafter(largest, np.float32(0.0)))
    half = float(largest) / 2
    edited = authored.copy()
    for equilibrium, ratio, absolute, message in (
        (1.0e3, (largest,), (), "branch stiffness"),
        (largest, (), (largest,), "instantaneous stiffness"),
        (half - 2 * gap, (), (half, gap, gap), "instantaneous stiffness"),
    ):
        edited[2] = equilibrium
        model.joint_target_ke.assign(edited)
        model.rod_material_stretch_relaxation_ratio.fill_(_branches(*ratio))
        model.rod_material_stretch_relaxation_rigidity.fill_(_branches(*absolute))
        model.rod_material_relaxation_time.fill_(wp.vec4(0.4))
        with test.assertRaisesRegex(ValueError, f"{message} must not exceed the float32 maximum"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_array_equal(solver._joint_visco.numpy(), packed)
    np.testing.assert_array_equal(solver.joint_material_k.numpy(), material)

    # A zero-time coefficient contributes no stiffness, even when an adjacent branch uses rigidity.
    model.joint_rod_dual_length.fill_(0.5)
    model.rod_material_relaxation_time.fill_(_branches(0.4))
    for ratio, rigidity in (((0.0, largest), (1.0,)), ((), (1.0, largest))):
        model.rod_material_stretch_relaxation_ratio.fill_(_branches(*ratio))
        model.rod_material_stretch_relaxation_rigidity.fill_(_branches(*rigidity))
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        np.testing.assert_array_equal(solver._joint_visco.numpy()[0, :, 3], (2.0, 0.0, 0.0, 0.0))
    model.joint_rod_dual_length.fill_(1.0)

    # Rounding the branch sum once, as the kernel does, keeps this neighboring tangent finite.
    safe = _branches(half, gap / 4, 1.5 * gap)
    model.rod_material_stretch_relaxation_rigidity.fill_(safe)
    model.rod_material_stretch_relaxation_ratio.zero_()
    model.rod_material_relaxation_time.fill_(wp.vec4(0.4))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_array_equal(solver._joint_visco.numpy()[0, :, 3], np.asarray(safe))
    model.joint_target_ke.assign(authored)
    model.rod_material_stretch_relaxation_ratio.fill_(_branches(0.0, 2.0))
    model.rod_material_stretch_relaxation_rigidity.zero_()
    model.rod_material_relaxation_time.fill_(_branches(0.5, 0.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Mutual exclusion per (material, mode, branch), while mixing across branches/modes is valid.
    for mode in ("bend", "twist", "stretch"):
        ratio_arr = getattr(model, f"rod_material_{mode}_relaxation_ratio")
        ke_arr = getattr(model, f"rod_material_{mode}_relaxation_rigidity")
        saved_r, saved_k = ratio_arr.numpy().copy(), ke_arr.numpy().copy()
        ratio_arr.fill_(_branches(1.0))
        ke_arr.fill_(_branches(1.0))
        with test.assertRaisesRegex(ValueError, f"{mode}_relaxation_ratio"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        ratio_arr.assign(saved_r)
        ke_arr.assign(saved_k)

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

    # External rigid solver: active relaxation or Dahl fails; inactive values permit infinite external rod stiffness.
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    model.rod_material_relaxation_time.zero_()
    model.rod_material_stretch_relaxation_ratio.zero_()
    external_ke = model.joint_target_ke.numpy().copy()
    external_ke[2] = float("inf")
    model.joint_target_ke.assign(external_ke)
    model.rod_material_dahl_transition_curvature.fill_(0.5)
    external_solver = newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    test.assertTrue(external_solver.is_notify_model_changed_graphable(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES))
    model.rod_material_dahl_max_persistent_curvature.fill_(1.0)
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    # A positive Dahl pair has no moment when both angular stiffnesses vanish.
    external_ke[3:6] = 0.0
    model.joint_target_ke.assign(external_ke)
    external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    model.rod_material_dahl_max_persistent_curvature.zero_()
    model.rod_material_dahl_transition_curvature.zero_()
    model.rod_material_relaxation_time.fill_(_branches(0.5))
    model.rod_material_stretch_relaxation_rigidity.fill_(_branches(2.0))
    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # The external integrator can have Y stiffness alone. Only a matching live ratio needs VBD.
    model.rod_material_stretch_relaxation_rigidity.zero_()
    external_ke[2:6] = (0.0, 0.0, 3.0, 0.0)
    model.joint_target_ke.assign(external_ke)
    model.rod_material_bend_relaxation_ratio.fill_(_branches(0.0, 2.0))
    external_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    model.rod_material_bend_relaxation_ratio.fill_(_branches(2.0))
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
        relaxation_time=_branches(0.5), stretch_relaxation_ratio=_branches(2.0)
    )
    test.assertNotIn("vbd:relaxation_history", mixed_builder.finalize(device=device).attribute_specs)
    mixed_joint = mixed_builder.add_joint_rod(-1, mixed_link, stretch_stiffness=1.0e3, rod_material_id=mixed_material)
    mixed_builder.add_articulation([mixed_joint])
    mixed_builder.color()
    mixed_model = mixed_builder.finalize(device=device)
    mixed_model.rod_material_relaxation_time.zero_()
    inactive_solver = newton.solvers.SolverVBD(mixed_model)
    test.assertFalse(inactive_solver._enable_rod_visco)
    mixed_model.rod_material_relaxation_time.fill_(_branches(0.5))
    mixed_model.rod_material_stretch_relaxation_ratio.fill_(_branches(2.0))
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
        "ratio": (3.0, 0.0, 0.0, 0.0),
        "ke": (0.0, 0.0, 0.0, 1.0e3),
        "tau": (0.1, 0.0, 0.0, 0.5),
    }
    model, link = _axial_rod(device, gravity=9810.0, **params)
    u = _creep(model, link, newton.solvers.SolverVBD(model, iterations=6), 30, 0.02, load=9.81, **params)
    test.assertGreater(u, 2.0 * 9.81 / (1.0e3 * (1.0 + 4.0)))

    pure_maxwell = {
        "stiffness": 0.0,
        "damping": 5.0,
        "mass": 1.0e-3,
        "ratio": 0.0,
        "tau": (0.1, 0.5),
        "ke": (3.0e3, 1.0e3),
    }
    model, link = _axial_rod(device, gravity=9810.0, parent_body=True, **pure_maxwell)
    u_maxwell = _creep(model, link, newton.solvers.SolverVBD(model, iterations=6), 30, 0.02, load=9.81, **pure_maxwell)
    test.assertGreater(u_maxwell, 2.0 * 9.81 / 4.0e3)

    # Repeat the weak-axis check for a rotated rod at a timestep that resolves its axial response.
    weak_axial = {"stiffness": 1.0, "damping": 0.0, "mass": 0.0025, "ratio": 0.0, "tau": 0.1}
    for branch_ke, frame, dt in ((0.0, None, 0.1), (2.0, None, 0.1), (2.0, _HELD_FRAME, 0.00625)):
        with test.subTest(branch_ke=branch_ke, dt=dt):
            model, link = _axial_rod(
                device, shear_stiffness=9.0e7, gravity=1.0, ke=branch_ke, frame=frame, **weak_axial
            )
            solver = newton.solvers.SolverVBD(model, iterations=4)
            _creep(model, link, solver, 1, dt, load=0.0025, ke=branch_ke, **weak_axial)


def test_rod_relaxation_after_load_reversal(test, device):
    """Preserve the unloading force when two relaxation branches carry opposing histories."""
    # Both step stiffnesses are 128 N/m at release,
    # so a 1 nm displacement near equilibrium exercises a small but resolvable net force.
    hold_dt, release_dt, preload = 1 / 512, 27 / 512, 0.125
    mass = 256.0 * release_dt**2
    for direction in (1, -1):
        tau = hold_dt * np.array([0.5, 2.0])[::direction]
        stiffness = 128.0 * (1.0 + release_dt / tau)
        model, link = _axial_rod(
            device, stiffness=0.0, damping=0.0, mass=mass, ratio=0.0, ke=stiffness, tau=tau, gravity=0.0
        )
        model.joint_X_p.fill_(wp.transform_identity())
        solver = newton.solvers.SolverVBD(model, iterations=1)
        state_0, state_1 = model.state(), model.state()
        state_0.body_q.fill_(wp.transform((0.0, 0.0, preload), wp.quat_identity()))
        solver.reset_relaxation_history(state_0)
        state_0.body_q.fill_(wp.transform((0.0, 0.0, -preload), wp.quat_identity()))
        decay = tau / (tau + hold_dt)
        hold_force = -2.0 * preload * np.sum(stiffness * decay)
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
        expected = (inertial_stiffness * displacement + np.dot(gains, history)) / (inertial_stiffness + np.sum(gains))
        np.testing.assert_allclose(state_0.body_q.numpy()[link, 2], expected, rtol=2.0e-6, atol=0.0)


def test_relaxation_restarts_from_a_state_copy(test, device):
    """Continue from a copied State on a new solver, including a posed twist crossing after the copy."""
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=5.0,
        mass=1.0e-3,
        ratio=(3.0, 0.0),
        ke=(0.0, 1.0e3),
        twist_ke=(0.5, 0.1),
        tau=(0.2, 1.0),
        inertia=0.1,
        gravity=9810.0,
    )
    stiffness = model.joint_target_ke.numpy().copy()
    stiffness[5] = 0.0
    model.joint_target_ke.assign(stiffness)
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


def test_relaxation_as_coupled_entry(test, device):
    """Creep through SolverCoupled, replay restarted intervals, and propagate compact ModelView updates."""
    params = {"stiffness": 1.0e3, "damping": 5.0, "mass": 1.0e-3, "ratio": (3.0, 1.0), "tau": (0.2, 1.0)}
    for in_place in (False, True):
        model, link = _axial_rod(device, gravity=9810.0, **params)
        entry = SolverCoupled.Entry(
            name="rod",
            solver=lambda view: newton.solvers.SolverVBD(view, iterations=20),
            bodies=range(model.body_count),
            joints=range(model.joint_count),
            in_place=in_place,
        )
        coupled = SolverCoupled(model, entries=[entry])
        _creep(model, link, coupled, 15, 0.01, load=9.81, **params)
        edited = dict(params, ratio=(0.5, 0.25), tau=(0.1, 0.5))
        model.rod_material_stretch_relaxation_ratio.fill_(_branches(*edited["ratio"]))
        model.rod_material_relaxation_time.fill_(_branches(*edited["tau"]))
        coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        coupled.reset(model.state())
        _creep(model, link, coupled, 8, 0.01, load=9.81, **edited)

    def run_intervals(restart):
        """Drive three two-substep intervals through coupling hooks; with ``restart`` solve each interval twice."""
        model, link = _axial_rod(device, gravity=9810.0, twist_ratio=(2.0, 1.0), **params)
        solver = newton.solvers.SolverVBD(model, iterations=0)
        solver.coupling_notify_iteration_restarts(restart)
        states = [model.state(), model.state()]
        q, qd = states[0].body_q.numpy().copy(), states[0].body_qd.numpy().copy()
        q[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.13))
        qd[link, 5] = 1.0
        states[0].body_q.assign(q)
        solver.reset_relaxation_history(states[0])
        for _ in range(3):
            history_start = solver._rod_visco_history(states[0]).numpy().copy()
            reference_start = solver._rod_visco_history(states[0], "relaxation_twist_reference").numpy().copy()
            for attempt in range(2 if restart else 1):
                state_in, state_out = states
                state_in.body_q.assign(q)
                state_in.body_qd.assign(qd)
                if attempt > 0:
                    solver.coupling_notify_input_state_update(state_in, 0, iteration_restart=True, dt=0.03)
                    np.testing.assert_array_equal(solver._rod_visco_history(state_in).numpy(), history_start)
                    np.testing.assert_array_equal(
                        solver._rod_visco_history(state_in, "relaxation_twist_reference").numpy(), reference_start
                    )
                solver.coupling_notify_input_state_update(
                    state_in,
                    newton.StateFlags.BODY_Q | newton.StateFlags.BODY_QD,
                    iteration_restart=attempt > 0,
                    dt=0.03,
                )
                for _ in range(2):
                    solver.step(state_in, state_out, None, None, 0.015)
                    state_in, state_out = state_out, state_in
                solver.coupling_notify_input_state_update(
                    state_in, newton.StateFlags.BODY_F | newton.StateFlags.BODY_QD, iteration_restart=False, dt=0.03
                )
            q, qd = state_in.body_q.numpy().copy(), state_in.body_qd.numpy().copy()
        return (
            solver._rod_visco_history(states[0]).numpy()[0, :2, [_TWIST, _AXIAL]],
            solver._rod_visco_history(states[0], "relaxation_twist_reference").numpy(),
        )

    single = run_intervals(False)
    test.assertGreater(np.abs(single[0]).min(), 1.0e-4)  # The replay comparison below is not of zeros.
    test.assertLess(single[1][0], -3.0)
    repeated = run_intervals(True)
    np.testing.assert_allclose(repeated[0], single[0], rtol=1.0e-6)
    np.testing.assert_array_equal(repeated[1], single[1])

    # Compact two-entry ModelView: notify_model_changed, entry reset_relaxation_history, and captured coupled reset.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    other_body = builder.add_body(
        xform=wp.transform(wp.vec3(5.0, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-2)
    )
    origin = wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
    rod_body = builder.add_link(xform=origin, mass=1.0e-3, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    builder.add_rod_material()
    rod_material = builder.add_rod_material(relaxation_time=_branches(0.4), stretch_relaxation_ratio=_branches(3.0))
    rod_joint = builder.add_joint_rod(
        -1,
        rod_body,
        parent_xform=origin,
        child_xform=wp.transform_identity(),
        stretch_stiffness=1.0e3,
        stretch_damping=5.0,
        rod_material_id=rod_material,
        dual_length=0.1,
        twist_stiffness=1.0,
    )
    builder.add_articulation([rod_joint])
    builder.color()
    coupled_model = builder.finalize(device=device)

    entries = [
        SolverCoupled.Entry(
            name="other", solver=lambda v: newton.solvers.SolverVBD(v, iterations=2), bodies=[other_body], joints=[0]
        ),
        SolverCoupled.Entry(
            name="rod",
            solver=lambda v: newton.solvers.SolverVBD(v, iterations=20),
            bodies=[rod_body],
            joints=[rod_joint],
        ),
    ]
    coupled = SolverCoupled(coupled_model, entries)
    np.testing.assert_array_equal(coupled.view("rod").joint_rod_material_id.numpy(), [rod_material])
    coupled_model.rod_material_stretch_relaxation_ratio.fill_(_branches(0.5))
    coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    fresh = SolverCoupled(coupled_model, entries)
    s0, s1 = coupled_model.state(), coupled_model.state()
    f0, f1 = coupled_model.state(), coupled_model.state()
    for _ in range(8):
        coupled.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        fresh.step(f0, f1, None, None, 0.01)
        f0, f1 = f1, f0
    np.testing.assert_allclose(s0.body_q.numpy(), f0.body_q.numpy(), atol=1.0e-7)

    pose = s0.body_q.numpy()
    pose[rod_body, 2] = 0.12
    pose[rod_body, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.2))
    s0.body_q.assign(pose)
    s0.body_qd.zero_()
    coupled.sync_entry_states(s0)
    rod_solver = coupled.solver("rod")
    rod_solver.reset_relaxation_history(coupled.entry_state("rod", "input"))
    np.testing.assert_allclose(rod_solver._coupling_relaxation_history.numpy()[0, 0, _AXIAL], 0.02, atol=1.0e-6)
    np.testing.assert_allclose(rod_solver._coupling_relaxation_twist_reference.numpy(), 0.2, atol=1.0e-6)
    s0.vbd.relaxation_history.fill_(wp.mat44(1.0))
    s0.vbd.relaxation_twist_reference.fill_(0.4)
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as reset_cap:
            coupled.reset(s0)
        wp.capture_launch(reset_cap.graph)
    else:
        coupled.reset(s0)
    np.testing.assert_array_equal(rod_solver._coupling_relaxation_history.numpy(), 0.0)
    np.testing.assert_array_equal(rod_solver._coupling_relaxation_twist_reference.numpy(), 0.0)
    np.testing.assert_array_equal(s0.vbd.relaxation_history.numpy()[rod_joint], 0.0)
    np.testing.assert_array_equal(s0.vbd.relaxation_twist_reference.numpy()[rod_joint], 0.0)

    if wp.get_device(device).is_cpu:
        forward = SolverCoupledProxy.Proxy(source="other", destination="rod", bodies=[other_body])
        reverse = SolverCoupledProxy.Proxy(source="rod", destination="other", bodies=[rod_body])
        # The proxy bodies are disjoint from the rod, so a second pass must replay the same material interval.
        proxy_pose = coupled_model.body_q.numpy().copy()
        proxy_pose[rod_body, 2] += 0.02
        proxy_pose[rod_body, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.2))
        velocity = coupled_model.body_qd.numpy().copy()
        velocity[rod_body, 5] = 4.0
        coupled_model.rod_material_dahl_max_persistent_curvature.fill_(1.0)
        coupled_model.rod_material_dahl_transition_curvature.fill_(0.5)

        def nested_rod(view):
            leaf = replace(entries[1], name="leaf", bodies=range(view.body_count), joints=range(view.joint_count))
            return SolverCoupled(view, [leaf])

        nested = [entries[0], replace(entries[1], solver=nested_rod)]
        two_substeps = [entries[0], replace(nested[1], substeps=2)]
        outputs = []
        for solvers, directions, passes in (
            (entries, [forward], 1),
            (entries, [forward], 2),
            (entries, [forward, reverse], 2),
            (nested, [forward], 2),
            (nested, [forward, reverse], 2),
            (two_substeps, [forward], 1),
            (two_substeps, [forward, reverse], 2),
        ):
            config = SolverCoupledProxy.Config(proxies=directions, iterations=passes)
            proxy = SolverCoupledProxy(coupled_model, solvers, config)
            start, end = coupled_model.state(), coupled_model.state()
            start.body_q.assign(proxy_pose)
            start.body_qd.assign(velocity)
            rod_solver = proxy.solver("rod")
            if solvers is not entries:
                rod_solver = rod_solver.solver("leaf")
            intervals = []
            for _ in range(2):
                proxy.step(start, end, None, None, 0.01)
                intervals.append(
                    (
                        end.body_q.numpy()[rod_body, 2],
                        rod_solver.joint_sigma_prev.numpy()[0, 2],
                        rod_solver._coupling_relaxation_history.numpy()[0, 0, _AXIAL],
                    )
                )
                start, end = end, start
            outputs.append(intervals)
        test.assertGreater(abs(outputs[0][0][0] - proxy_pose[rod_body, 2]), 1.0e-3)
        test.assertGreater(abs(outputs[0][0][1]), 1.0e-4)
        test.assertGreater(abs(outputs[0][0][2]), 1.0e-6)
        np.testing.assert_allclose(outputs[-2], outputs[-1], rtol=0, atol=1.0e-7)
        for repeated in outputs[1:-2]:
            np.testing.assert_allclose(repeated, outputs[0], rtol=0, atol=1.0e-7)

    disabled_view = ModelView(coupled_model, "disabled")
    disabled_joints = wp.array([rod_joint], dtype=int, device=device)
    disabled_view.disable_joints(disabled_joints)
    test.assertEqual(int(disabled_view.joint_rod_material_id.numpy()[rod_joint]), -1)
    test.assertEqual(int(coupled_model.joint_rod_material_id.numpy()[rod_joint]), rod_material)
    disabled_solver = newton.solvers.SolverVBD(disabled_view, iterations=1)
    wp.copy(disabled_view.joint_rod_material_id, coupled_model.joint_rod_material_id)
    disabled_view.disable_joints(disabled_joints)
    test.assertEqual(int(disabled_view.joint_rod_material_id.numpy()[rod_joint]), -1)
    disabled_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)


def test_held_bend_twist_and_stretch_relaxation(test, device):
    """Balance held bend, twist, and stretch loads across changing timesteps for SLS and pure-Maxwell rows."""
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

    # Two-branch twist (SLS and pure Maxwell) plus pure-Maxwell bend.
    ratio, tau, phi = np.array([2.3, 0.7]), np.array([0.12, 5.6]), 0.3
    for equilibrium_k, twist_kwargs in ((1.0, {"twist_ratio": ratio}), (0.0, {"twist_ke": ratio})):
        model, link = _axial_rod(
            device,
            stiffness=1.0e3,
            damping=0.0,
            mass=1.0,
            ratio=0.0,
            tau=tau,
            gravity=0.0,
            bend_stiffness=equilibrium_k,
            inertia=0.1,
            **twist_kwargs,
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
            force[link, 5] = phi * (equilibrium_k + np.sum(ratio * decay))
            state_0.body_f.assign(force)
            solver.step(state_0, state_1, None, None, dt)
            np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
            history = state_1.vbd.relaxation_history.numpy()[0]
            np.testing.assert_allclose(history[:2, _TWIST], phi * (1.0 - decay), atol=4.0e-6)
            np.testing.assert_allclose(history[2:, _TWIST], phi, atol=4.0e-6)
            np.testing.assert_allclose(history[:, [0, 1, _AXIAL]], 0.0, atol=2.0e-6)
            state_0, state_1 = state_1, state_0

    # Pure-Maxwell bend: a row without stiffness of its own is driven by ``bend_relaxation_rigidity`` alone.
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=0.0,
        mass=1.0,
        ratio=0.0,
        tau=tau,
        gravity=0.0,
        bend_stiffness=0.0,
        bend_ke=ratio,
        inertia=0.1,
    )
    solver = newton.solvers.SolverVBD(model, iterations=20)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    pose[link, 3:] = (np.sin(0.5 * _HELD_THETA), 0.0, 0.0, np.cos(0.5 * _HELD_THETA))
    state_0.body_q.assign(pose)
    decay = np.ones(2)
    for dt in [0.01] * 4 + [0.025] * 4:
        decay *= tau / (tau + dt)
        force = np.zeros((model.body_count, 6), dtype=np.float32)
        force[link, 3] = _HELD_BEND / np.cos(_HELD_THETA / 2) ** 2 * np.sum(ratio * decay)
        state_0.body_f.assign(force)
        solver.step(state_0, state_1, None, None, dt)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        history = state_1.vbd.relaxation_history.numpy()[0]
        np.testing.assert_allclose(history[:2, 0], _HELD_BEND * (1.0 - decay), atol=4.0e-6)
        state_0, state_1 = state_1, state_0

    # A small pulse on a preloaded Maxwell rod persists in the history and gives a restoring force on release.
    dt, tau, branch_ke, mass = 1.0 / 1600.0, 5.6, 2.0e4, 0.1
    for equilibrium in (0.0, 1.0e-3):
        model, link = _axial_rod(
            device, stiffness=equilibrium, damping=0.0, mass=mass, ratio=0.0, ke=branch_ke, tau=tau, gravity=0.0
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
    model, link = _axial_rod(
        device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=0.0, tau=0.5, gravity=0.0, inertia=0.1, twist_ke=2.0
    )
    stiffness = model.joint_target_ke.numpy().copy()
    stiffness[5] = 0.0
    model.joint_target_ke.assign(stiffness)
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
        force[link, 5] = sign * 2.0 * 0.5 / 0.6 * 0.02
        state_0.body_f.assign(force)
        solver.step(state_0, state_1, None, None, 0.1)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        np.testing.assert_allclose(
            state_1.vbd.relaxation_twist_reference.numpy(), sign * (3.15 - 2 * np.pi), atol=1.0e-6
        )

    # Returning from two radians to near zero stays in the same twist chart.
    model.rod_material_twist_relaxation_rigidity.fill_(_branches(1.0e8))
    solver = newton.solvers.SolverVBD(model, iterations=8)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 2.0))
    state_0.body_q.assign(pose)
    solver.step(state_0, state_1, None, None, 0.5)
    # Inertial torque I * (2 - angle) / dt**2 balances the Maxwell torque K * angle / 2.
    angle = float(state_1.vbd.relaxation_twist_reference.numpy()[0])
    expected = 0.4 * 2.0 / (0.4 + 5.0e7)
    np.testing.assert_allclose(angle, expected, rtol=2.0e-6, atol=0.0)
    np.testing.assert_allclose(state_1.vbd.relaxation_history.numpy()[0, 0, _TWIST], 0.5 * angle, rtol=2.0e-6, atol=0.0)

    # Accumulate > pi of elastic twist on a slow branch across multiple turns.
    tau, branch_ke, dt = np.array([4.0, 0.5]), np.array([2.0, 1.0]), 0.05
    model.rod_material_relaxation_time.fill_(_branches(*tau))
    model.rod_material_twist_relaxation_rigidity.fill_(_branches(*branch_ke))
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
    force[link, 5] = np.sum(branch_ke * tau / (tau + dt_hold) * (theta - expected_z))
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
            twist_stiffness=0.0,
            rod_material_id=builder.add_rod_material(
                relaxation_time=_branches(0.5), twist_relaxation_rigidity=_branches(2.0)
            ),
            dual_length=1.0,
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
    model.rod_material_stretch_relaxation_ratio.fill_(_branches(1.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    _creep(model, link, solver, 15, 0.01, load=9.81, ratio=1.5, **params)
    # Switching the last branch off on a live solver keeps the buffer, with zero gains.
    model.rod_material_stretch_relaxation_ratio.zero_()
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
    model.rod_material_stretch_relaxation_ratio.fill_(_branches(1.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    solver.step(state_out, state_in, None, None, 0.01)
    np.testing.assert_allclose(state_in.body_q.numpy()[link, 2], 0.1 + extension, atol=1.0e-7)

    zero_model, _ = _axial_rod(device, gravity=0.0, ratio=0.0, **params)
    test.assertNotIn("vbd:relaxation_history", zero_model.attribute_specs)
    zero_model.rod_material_stretch_relaxation_ratio.fill_(_branches(1.0))
    with test.assertRaisesRegex(ValueError, "SolverVBD.register_custom_attributes"):
        newton.solvers.SolverVBD(zero_model)

    inactive_model, _ = _axial_rod(device, gravity=0.0, ratio=1.0, **params)
    inactive_model.rod_material_stretch_relaxation_ratio.zero_()
    inactive_solver = newton.solvers.SolverVBD(inactive_model)
    external = newton.solvers.SolverVBD(inactive_model, integrate_with_external_rigid_solver=True)
    inactive_model.rod_material_stretch_relaxation_ratio.fill_(_branches(1.0))
    inactive_solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    with test.assertRaisesRegex(ValueError, "new SolverVBD"):
        inactive_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Explicit initialization and reset work on reserved history while stepping remains elastic.
    inactive_state = inactive_model.state()
    inactive_state.body_q.fill_(wp.transform(wp.vec3(0.0, 0.0, 0.125), wp.quat_identity()))
    with wp.ScopedCapture(device=device) as captured_notify:
        inactive_model.rod_material_stretch_relaxation_ratio.zero_()
        external.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        inactive_solver.reset_relaxation_history(inactive_state)
    wp.capture_launch(captured_notify.graph)
    np.testing.assert_array_equal(inactive_model.rod_material_stretch_relaxation_ratio.numpy(), 0.0)
    np.testing.assert_allclose(
        inactive_state.vbd.relaxation_history.numpy()[0, :, _AXIAL], 0.025, rtol=0.0, atol=1.0e-8
    )
    inactive_solver.reset(inactive_state, flags=0)
    np.testing.assert_array_equal(
        inactive_state.vbd.relaxation_history.numpy(), inactive_model.vbd.relaxation_history.numpy()
    )

    # A joint notification leaves a pending rod material edit unpublished.
    mixed, _ = _axial_rod(device, gravity=0.0, ratio=1.0, **params)
    mixed.rod_material_dahl_max_persistent_curvature.fill_(0.1)
    mixed.rod_material_dahl_transition_curvature.fill_(0.2)
    combined = newton.solvers.SolverVBD(mixed)
    mixed.rod_material_dahl_max_persistent_curvature.fill_(0.4)
    mixed.rod_material_stretch_relaxation_ratio.fill_(_branches(2.0))
    combined.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    test.assertAlmostEqual(combined.joint_dahl_eps_max.numpy()[0], 0.1)
    test.assertEqual(combined._joint_visco.numpy()[0, 0, 3], 1.0e3)
    combined.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    test.assertAlmostEqual(combined.joint_dahl_eps_max.numpy()[0], 0.4)
    test.assertEqual(combined._joint_visco.numpy()[0, 0, 3], 2.0e3)

    # One flag covers both Dahl sources: a conflicting pair is rejected before either is published.
    mixed.vbd.dahl_eps_max.fill_(0.3)
    mixed.vbd.dahl_tau.fill_(0.1)
    with test.assertRaisesRegex(ValueError, "Conflicting Dahl inputs"):
        combined.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    test.assertAlmostEqual(combined.joint_dahl_eps_max.numpy()[0], 0.4)
    mixed.rod_material_dahl_max_persistent_curvature.zero_()
    mixed.rod_material_dahl_transition_curvature.zero_()
    combined.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    test.assertAlmostEqual(combined.joint_dahl_eps_max.numpy()[0], 0.3)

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
        relaxation_time=_branches(0.2, 0.3),
        bend_relaxation_ratio=_branches(2.0),
        twist_relaxation_ratio=_branches(1.5),
        stretch_relaxation_ratio=_branches(0.0, 3.0),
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
                model.rod_material_stretch_relaxation_ratio.fill_(_branches(0.0, 0.0 if step == 2 else 3.0))
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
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
    points = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.25, 0.0, 1.0), (0.3, 0.0, 1.0)]
    radius, youngs, poissons = 0.01, 1.0e6, 0.3
    prim = _add_cable_curve(stage, "/World/Cable", points, thickness=2.0 * radius).GetPrim()
    material = _bind_deformable_material(stage, prim, "/World/Material", youngsModulus=youngs, poissonsRatio=poissons)
    material.GetPrim().AddAppliedSchema("NewtonCurvesDeformableMaterialAPI")
    authored = {
        "relaxation_time": (3.5, 0.5, 0.0, 0.0),
        "bend_relaxation_ratio": (9.9, 0.0, 0.0, 0.0),
        "twist_relaxation_ratio": (4.0, 0.0, 0.0, 0.0),
        "stretch_relaxation_ratio": (0.0, 2.0, 0.0, 0.0),
        "bend_relaxation_rigidity": (0.0, 0.02, 0.0, 0.0),
        "twist_relaxation_rigidity": (0.0, 0.01, 0.0, 0.0),
        "stretch_relaxation_rigidity": (1.5, 0.0, 0.0, 0.0),
    }
    for name, usd_name in (
        ("relaxation_time", "curvesRelaxationTime"),
        ("bend_relaxation_ratio", "curvesBendRelaxationRatio"),
        ("twist_relaxation_ratio", "curvesTwistRelaxationRatio"),
        ("stretch_relaxation_ratio", "curvesStretchRelaxationRatio"),
        ("bend_relaxation_rigidity", "curvesBendRelaxationStiffness"),
        ("twist_relaxation_rigidity", "curvesTwistRelaxationStiffness"),
        ("stretch_relaxation_rigidity", "curvesStretchRelaxationStiffness"),
    ):
        material.GetPrim().CreateAttribute(f"newton:{usd_name}", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*authored[name])
        )
    for usd_name, value in (("curvesDahlMaxPersistentCurvature", 0.1), ("curvesDahlTransitionCurvature", 0.05)):
        material.GetPrim().CreateAttribute(f"newton:{usd_name}", Sdf.ValueTypeNames.Float).Set(value)
    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    builder.add_custom_attribute(
        newton.ModelBuilder.CustomAttribute(
            name="wildcard",
            frequency=newton.Model.AttributeFrequency.JOINT,
            dtype=wp.float32,
            default=0.0,
            namespace="test",
            usd_attribute_name="*",
            usd_value_transformer=lambda _value, _context: 7.0,
        )
    )
    cables = builder.add_usd(stage, return_deformable_results=True)["path_cable_map"]
    bodies, joints = cables["/World/Cable"]
    control_material = builder.add_rod_material(
        **authored,
        dahl_max_persistent_curvature=0.1,
        dahl_transition_curvature=0.05,
    )
    control_bodies, control_joints = builder.add_rod(
        rod=newton.Rod(points, radius=radius, youngs_modulus=youngs, poissons_ratio=poissons),
        rod_material_id=control_material,
    )
    builder.color()
    model = builder.finalize(device=device)
    test.assertEqual(len(joints), 2)
    np.testing.assert_array_equal(model.test.wildcard.numpy()[joints], 0.0)

    # Give both rods the same bend, twist and axial displacement. Free fall alone would leave the branches unloaded.
    solver = newton.solvers.SolverVBD(model, iterations=2)
    packed = solver._joint_visco.numpy()
    np.testing.assert_allclose(packed[joints], packed[control_joints], rtol=1.0e-6)
    # Half the sums of adjacent rest segments: (0.10 + 0.15)/2 and (0.15 + 0.05)/2.
    lengths = np.array([0.125, 0.10] * 2)
    np.testing.assert_allclose(solver.joint_dahl_eps_max.numpy()[joints + control_joints], 0.1 * lengths)
    np.testing.assert_allclose(solver.joint_dahl_tau.numpy()[joints + control_joints], 0.05 * lengths)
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


def test_relaxation_rigidity_follows_dual_length(test, device):
    """Verify absolute branch rigidity scales with the inverse of each joint's dual rest length."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    material = builder.add_rod_material(relaxation_time=_branches(0.5), bend_relaxation_rigidity=_branches(0.03))
    # Rest segments 0.05, 0.05, 0.1 and 0.2 m give dual lengths 0.05, 0.075 and 0.15 m.
    points = np.array([[0.0, 0.0, z] for z in (0.0, 0.05, 0.1, 0.2, 0.4)])
    rod = newton.Rod(
        points, radius=0.005, stretch_rigidity=12.5, shear_rigidity=9.0, bend_rigidity=0.03, twist_rigidity=0.02
    )
    _, joints = builder.add_rod(rod=rod, rod_material_id=material)
    builder.color()
    model = builder.finalize(device=device)
    prefix = newton.solvers.experimental.coupled.ModelView(model, "prefix")
    prefix.joint_count = model.joint_count - 1
    prefix_state = prefix.state()
    test.assertEqual(prefix_state.vbd.relaxation_history.shape, (prefix.joint_count,))
    test.assertEqual(prefix_state.vbd.relaxation_twist_reference.shape, (prefix.joint_count,))
    nested = ModelView(prefix, "nested")
    nested_state = nested.state()
    test.assertEqual(nested_state.vbd.relaxation_history.shape, (prefix.joint_count,))
    test.assertEqual(nested_state.vbd.relaxation_twist_reference.shape, (prefix.joint_count,))
    prefix_solver = newton.solvers.SolverVBD(prefix, iterations=1)
    prefix_solver.coupling_notify_iteration_restarts(True)
    prefix_solver.reset_relaxation_history(prefix_state)
    solver = newton.solvers.SolverVBD(model, iterations=1)
    # Packed per joint as [branch][time, bend, twist, stretch].
    np.testing.assert_allclose(
        solver._joint_visco.numpy()[joints, 0, 1], 0.03 / np.array([0.05, 0.075, 0.15]), rtol=1.0e-6
    )

    # A hand-built joint has no length to divide by unless the caller supplies one.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    material = builder.add_rod_material(relaxation_time=_branches(0.5), bend_relaxation_rigidity=_branches(0.03))
    link = builder.add_link(xform=wp.transform_identity(), mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    builder.add_articulation([builder.add_joint_rod(-1, link, rod_material_id=material)])
    builder.color()
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(
        ValueError, "relaxation rigidity requires a finite, positive model.joint_rod_dual_length"
    ):
        newton.solvers.SolverVBD(model, iterations=1)


class TestVBDRelaxation(unittest.TestCase):
    pass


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
    "test_relaxation_as_coupled_entry",
    test_relaxation_as_coupled_entry,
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
    "test_relaxation_rigidity_follows_dual_length",
    test_relaxation_rigidity_follows_dual_length,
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
