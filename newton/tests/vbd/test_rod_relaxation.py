# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Viscoelastic relaxation of VBD rods."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    visco_step_fraction,
    visco_step_stiffness,
    visco_update_history,
)
from newton.solvers.experimental.coupled import SolverCoupled
from newton.tests._usd_deformable_test_utils import _add_cable_curve, _deformable_stage
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires

# Columns of one branch's relaxation history.
_BEND, _TWIST, _AXIAL = slice(0, 2), 2, 3


def _branches(*values):
    """Return a per-joint ``wp.vec4`` with one value per relaxation branch, unused branches zero."""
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
    """One rod joint from the world to a link, loaded along the joint +Z axis by gravity.

    ``ratio`` and ``ke`` (stretch), ``bend_ratio``, ``bend_ke``, ``twist_ratio``, ``twist_ke`` and ``tau``
    are one value or one per branch. With ``parent_body`` the joint hangs from a kinematic body.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    origin = wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
    if frame is not None:
        origin = frame * origin
    parent = -1
    if parent_body:
        parent = builder.add_link(xform=origin)
        builder.body_flags[parent] = int(newton.BodyFlags.KINEMATIC)
    link = builder.add_link(
        xform=origin,
        mass=mass,
        inertia=wp.mat33(np.eye(3) * inertia),
    )
    joint = builder.add_joint_rod(
        parent,
        link,
        parent_xform=wp.transform_identity() if parent_body else origin,
        child_xform=wp.transform_identity(),
        stretch_stiffness=stiffness,
        stretch_damping=damping,
        bend_stiffness=bend_stiffness,
    )
    builder.add_articulation([joint])
    builder.color()
    model = builder.finalize(device=device)
    for name, value in (
        ("visco_tau", tau),
        ("visco_stretch_ratio", ratio),
        ("visco_stretch_ke", ke),
        ("visco_bend_ratio", bend_ratio),
        ("visco_bend_ke", bend_ke),
        ("visco_twist_ratio", twist_ratio),
        ("visco_twist_ke", twist_ke),
    ):
        getattr(model.vbd, name).fill_(_branches(*np.atleast_1d(value)))
    return model, link


def _creep(model, link, solver, steps, dt, *, stiffness, damping, mass, ratio, tau, load, ke=0.0):
    """Step the solver and the float64 backward-Euler recurrence of its branches together; return the strain."""
    state_0, state_1 = model.state(), model.state()
    tau = np.atleast_1d(tau)
    branch = np.atleast_1d(ratio) * stiffness + np.atleast_1d(ke)  # each branch's stiffness
    decay = tau / (tau + dt)
    u, v, maxwell = 0.0, 0.0, np.zeros_like(decay)
    for _ in range(steps):
        solver.step(state_0, state_1, None, None, dt)
        state_0, state_1 = state_1, state_0
        lhs = mass / dt**2 + damping / dt + stiffness + np.sum(decay * branch)
        rhs = mass / dt**2 * u + mass / dt * v + damping / dt * u + load
        rhs += np.sum(decay * (branch * u - maxwell))
        u_next = rhs / lhs
        maxwell = decay * (maxwell + branch * (u_next - u))
        v, u = (u_next - u) / dt, u_next
        np.testing.assert_allclose(state_0.body_q.numpy()[link, 2] - 0.1, u, atol=1.0e-7)
    return u


# Held single link: a tilted rod joint bent by _HELD_THETA [rad] and stretched by _HELD_EXTENSION [m].
_HELD_RATIO, _HELD_TAU, _HELD_STIFFNESS, _HELD_THETA, _HELD_EXTENSION = 3.0, 0.4, 1.0e3, 0.2, 0.02
_HELD_FRAME = wp.transform(wp.vec3(0.15, -0.2, 0.25), wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.7))
# Planar geometric bend coordinate of _HELD_THETA, independent of Warp helpers.
_HELD_BEND = 2.0 * np.tan(_HELD_THETA / 2)


def _held_link(device):
    """Return ``model, link, solver, state_0, state_1, pose`` with ``state_0`` posed in the held configuration."""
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
    """Return ``body_f`` holding the held link when its rows act with ``factor`` times the authored stiffness."""
    rotation = wp.transform_get_rotation(_HELD_FRAME)
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[link, :3] = wp.quat_rotate(rotation, wp.vec3(0, 0, _HELD_STIFFNESS * _HELD_EXTENSION * factor))
    # Bend stiffness is 1 N*m; the bend coordinate's angle derivative maps it to a moment in the material frame.
    force[link, 3:] = wp.quat_rotate(rotation, wp.vec3(_HELD_BEND / np.cos(_HELD_THETA / 2) ** 2 * factor, 0, 0))
    return force


def _relative_angle(q_a, q_b):
    """Return the sign-invariant rotation angle [rad] between two unit xyzw quaternions."""
    return 2.0 * np.arccos(np.clip(abs(np.dot(q_a, q_b)), 0.0, 1.0))


@wp.kernel
def _hold_and_unload(
    parameters: wp.array[wp.vec4],  # equilibrium stiffness, ratio, tau, coordinate scale
    response: wp.array2d[wp.vec3],  # force, history, stored energy
):
    material = wp.tid()
    p = parameters[material]
    history = float(0.0)
    for step in range(40):
        deformation = 0.02 * p[3]
        dt = float(0.01)
        if step >= 20:
            deformation = 0.0
            dt = 0.025
        force = p[0] * deformation + p[0] * visco_step_stiffness(p[1], p[2], dt) * (deformation - history)
        history = visco_update_history(deformation, history, visco_step_fraction(p[2], dt))
        energy = 0.5 * p[0] * (deformation * deformation + p[1] * (deformation - history) ** 2.0)
        response[material, step] = wp.vec3(force, history, energy)


@wp.kernel
def _history_numerical_limits(response: wp.array[float]):
    history = float(0.0)
    fraction = visco_step_fraction(100.0, 1.0e-6)
    for _ in range(100000):
        history = visco_update_history(0.02, history, fraction)
    response[0] = history
    response[1] = visco_update_history(1.0e8, 1.0e-8, 0.0)
    response[2] = visco_update_history(1.0e-8, 1.0e8, 1.0)


def test_sls_material_point_hold_unload_and_coordinate_units(test, device):
    """Match analytic hold/unload, dissipation, elastic limits, and strain/extension coordinates.

    Rod solver tests cover geometry and lifecycle. This independent material-point test
    covers the constitutive law, including the signed force of a bilateral row on unloading.
    """
    parameters = wp.array(
        [(1000.0, 3.0, 0.4, 1.0), (100.0, 3.0, 0.4, 10.0), (1000.0, 0.0, 0.4, 1.0), (1000.0, 3.0, 0.0, 1.0)],
        dtype=wp.vec4,
        device=device,
    )
    response = wp.empty((4, 40), dtype=wp.vec3, device=device)
    wp.launch(_hold_and_unload, dim=4, inputs=[parameters], outputs=[response], device=device)
    values = response.numpy()
    n = np.arange(1, 21)
    a, b = 0.4 / 0.41, 0.4 / 0.425
    expected_hold = 20.0 * (1.0 + 3.0 * a**n)
    expected_unload = -60.0 * (1.0 - a**20) * b**n
    np.testing.assert_allclose(values[0, :, 0], np.concatenate((expected_hold, expected_unload)), atol=5.0e-5)
    test.assertLess(values[0, 20, 0], 0.0)  # The constitutive law itself is bilateral.
    for start in (0, 20):
        test.assertTrue(np.all(np.diff(values[0, start : start + 20, 2]) <= 0.0))

    # L0=0.1 m: k=EA/L0 with extension, or EA with strain. Physical forces agree.
    np.testing.assert_allclose(values[1, :, 0], values[0, :, 0], atol=5.0e-5)
    np.testing.assert_allclose(values[1, :, 1], 10.0 * values[0, :, 1], atol=2.0e-7)
    # The strain-coordinate energy is per reference length; multiply by L0 for physical energy.
    np.testing.assert_allclose(0.1 * values[1, :, 2], values[0, :, 2], atol=1.0e-6)
    for material in (2, 3):
        np.testing.assert_allclose(values[material, :, 0], np.repeat([20.0, 0.0], 20), atol=1.0e-6)


def test_sls_history_small_step_and_endpoint_precision(test, device):
    """Advance long-time relaxation and preserve exact zero/full-fraction history endpoints."""
    response = wp.empty(3, dtype=float, device=device)
    wp.launch(_history_numerical_limits, dim=1, outputs=[response], device=device)
    values = response.numpy()
    expected = 0.02 * -np.expm1(-100000 * np.log1p(1.0e-6 / 100.0))
    # Float32 incremental accumulation differs by about 0.08%; decay subtraction stays zero.
    np.testing.assert_allclose(values[0], expected, rtol=0.002, atol=0.0)
    np.testing.assert_array_equal(values[1:], np.array([1.0e-8, 1.0e-8], dtype=np.float32))


def test_relaxation_parameters_enable_and_validate(test, device):
    """Activate only branches with positive time and stiffness, enforce mutual exclusion, and reject invalid values."""
    for ratio, tau, active in (((0.0,), (0.5,), False), ((2.0,), (0.0,), False), ((0.0, 2.0), (0.5, 0.0), False)):
        model, _ = _axial_rod(device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=ratio, tau=tau, gravity=0.0)
        test.assertEqual(newton.solvers.SolverVBD(model).joint_visco.shape[0] > 0, active)
    model, _ = _axial_rod(device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=(0.0, 2.0), tau=(0.5, 0.5), gravity=0.0)
    test.assertGreater(newton.solvers.SolverVBD(model).joint_visco.shape[0], 0)
    all_attrs = (
        "visco_tau",
        "visco_bend_ratio",
        "visco_twist_ratio",
        "visco_stretch_ratio",
        "visco_bend_ke",
        "visco_twist_ke",
        "visco_stretch_ke",
    )
    for name in all_attrs:
        test.assertEqual(
            model.get_attribute_notify_flags(f"vbd:{name}"),
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
        )
        array = getattr(model.vbd, name)
        valid = array.numpy().copy()
        for invalid in (-1.0, float("nan"), float("inf")):
            array.fill_(_branches(0.0, 0.0, 0.0, invalid))
            with test.assertRaisesRegex(ValueError, name):
                newton.solvers.SolverVBD(model)
        array.assign(valid)
    # Finite authored values can overflow in conversion or the instantaneous total.
    solver = newton.solvers.SolverVBD(model)
    packed = solver.joint_visco.numpy().copy()
    material = solver.joint_material_k.numpy().copy()
    authored = model.joint_target_ke.numpy().copy()
    for stiffness, ratio, absolute, branch_overflow in (
        (1.0e3, (1.0e38,), (0.0,), True),  # ratio times equilibrium stiffness
        (1.0e3, (0.0,), (2.0e38, 2.0e38), False),  # sum of two active branches
        (2.0e38, (0.0,), (2.0e38,), False),  # equilibrium plus the branch
    ):
        with test.subTest(stiffness=stiffness, ratio=ratio, absolute=absolute):
            edited = authored.copy()
            edited[2] = stiffness
            model.joint_target_ke.assign(edited)
            model.vbd.visco_stretch_ratio.fill_(_branches(*ratio))
            model.vbd.visco_stretch_ke.fill_(_branches(*absolute))
            model.vbd.visco_tau.fill_(_branches(0.4, 0.4))
            with test.assertRaisesRegex(ValueError, "Rod relaxation.*float32 maximum"):
                newton.solvers.SolverVBD(model)
            with test.assertRaisesRegex(ValueError, "Rod relaxation.*float32 maximum"):
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
            np.testing.assert_array_equal(solver.joint_visco.numpy(), packed)
            # A rejected edit must not take over the equilibrium stiffness edited with it.
            np.testing.assert_array_equal(solver.joint_material_k.numpy(), material)
            # Each resolved branch stiffness must be representable even while disabled.
            # Zero time removes valid branches from the active instantaneous total.
            model.vbd.visco_tau.zero_()
            if branch_overflow:
                with test.assertRaisesRegex(ValueError, "Rod relaxation.*float32 maximum"):
                    newton.solvers.SolverVBD(model)
            else:
                test.assertEqual(newton.solvers.SolverVBD(model).joint_visco.shape[0], 0)
    model.joint_target_ke.assign(authored)
    model.vbd.visco_stretch_ratio.fill_(_branches(0.0, 2.0))
    model.vbd.visco_stretch_ke.zero_()
    model.vbd.visco_tau.fill_(_branches(0.5, 0.5))

    # Ratio and direct _ke are mutually exclusive per (rod joint, row, branch), while mixing across rows/branches works.
    for mode in ("bend", "twist", "stretch"):
        ratio_arr = getattr(model.vbd, f"visco_{mode}_ratio")
        ke_arr = getattr(model.vbd, f"visco_{mode}_ke")
        saved_r, saved_k = ratio_arr.numpy().copy(), ke_arr.numpy().copy()
        ratio_arr.fill_(_branches(1.0))
        ke_arr.fill_(_branches(1.0))
        with test.assertRaisesRegex(ValueError, f"visco_{mode}_ratio"):
            newton.solvers.SolverVBD(model)
        ratio_arr.assign(saved_r)
        ke_arr.assign(saved_k)
    mixed, _ = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=0.0,
        mass=1.0,
        ratio=(2.0, 0.0),
        ke=(0.0, 500.0),
        bend_ratio=(1.5, 0.0),
        twist_ke=(0.8, 0.0),
        tau=(0.4, 0.8),
        gravity=0.0,
    )
    mixed_solver = newton.solvers.SolverVBD(mixed)
    mixed.vbd.visco_stretch_ke.fill_(_branches(100.0, 500.0))
    with test.assertRaisesRegex(ValueError, "visco_stretch_ratio"):
        mixed_solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Invalid output history must fail before prediction mutates the input pose or velocities.
    solver = newton.solvers.SolverVBD(model, iterations=20)
    state_in = model.state()
    pose = state_in.body_q.numpy().copy()
    pose[0, 2] += 0.02
    pose[0, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.13))
    state_in.body_q.assign(pose)
    state_in.body_qd.fill_(wp.spatial_vector(0, 0, 0.1, 0, 0, 0.2))
    solver.relax_rod_history(state_in)
    inputs = (state_in.body_q, state_in.body_qd, state_in.vbd.visco_history, state_in.vbd.visco_twist_reference)
    saved_inputs = [array.numpy().copy() for array in inputs]
    for name in ("visco_history", "visco_twist_reference"):
        dtype = getattr(state_in.vbd, name).dtype
        for invalid in (None, wp.zeros(model.joint_count + 1, dtype=dtype, device=device)):
            with test.subTest(output=name, missing=invalid is None):
                state_out = model.state()
                setattr(state_out.vbd, name, invalid)
                with test.assertRaisesRegex(ValueError, name):
                    solver.step(state_in, state_out, None, None, 0.01)
                for array, saved in zip(inputs, saved_inputs, strict=True):
                    np.testing.assert_array_equal(array.numpy(), saved)

    with test.assertRaisesRegex(ValueError, "integrate the rigid bodies"):
        newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    # With an external rigid solver this notification is graph-capturable, so it must not read the values.
    model.vbd.visco_tau.zero_()
    solver = newton.solvers.SolverVBD(model, integrate_with_external_rigid_solver=True)
    test.assertTrue(solver.is_notify_model_changed_graphable(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES))
    model.vbd.visco_tau.fill_(_branches(float("nan")))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)


def test_rod_creep_matches_backward_euler(test, device):
    """Match axial creep under a step load to the float64 backward-Euler recurrence of a fast and a slow branch."""
    params = {
        "stiffness": 1.0e3,
        "damping": 5.0,
        "mass": 1.0e-3,
        "ratio": (3.0, 0.0),
        "ke": (0.0, 1.0e3),
        "tau": (0.4, 2.0),
    }
    model, link = _axial_rod(device, gravity=9810.0, **params)
    solver = newton.solvers.SolverVBD(model, iterations=20)
    u = _creep(model, link, solver, 200, 0.01, load=9.81, **params)
    # After 2 s the strain has crept well past the instantaneous response 9.81 / (k (1 + 3 + 1)).
    test.assertGreater(u, 2.0 * 9.81 / (1.0e3 * (1.0 + 4.0)))
    # With a body parent, deformation must use its joint frame rather than the world frame.
    model, link = _axial_rod(device, gravity=9810.0, parent_body=True, **params)
    _creep(model, link, newton.solvers.SolverVBD(model, iterations=20), 50, 0.01, load=9.81, **params)
    # A pure Maxwell row: the branches act through their absolute stiffness on a row without stiffness of its own.
    params = {"stiffness": 0.0, "damping": 5.0, "mass": 1.0e-3, "ratio": 0.0, "tau": (0.4, 2.0), "ke": (3.0e3, 1.0e3)}
    model, link = _axial_rod(device, gravity=9810.0, **params)
    solver = newton.solvers.SolverVBD(model, iterations=20)
    test.assertGreater(_creep(model, link, solver, 200, 0.01, load=9.81, **params), 2.0 * 9.81 / 4.0e3)


def test_relaxation_restarts_from_a_state_copy(test, device):
    """A copied State continues with a new solver, including a posed twist crossing after the copy."""
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=5.0,
        mass=1.0e-3,
        ratio=(3.0, 0.0),
        ke=(0.0, 1.0e3),
        twist_ke=(0.5, 0.1),
        tau=(0.4, 2.0),
        inertia=0.1,
        gravity=9810.0,
    )
    stiffness = model.joint_target_ke.numpy().copy()
    stiffness[5] = 0.0  # Isolate the lifted Maxwell twist from the principal equilibrium spring.
    model.joint_target_ke.assign(stiffness)
    solver = newton.solvers.SolverVBD(model, iterations=20)
    initial = model.state()
    pose = initial.body_q.numpy().copy()
    pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.13))
    initial.body_q.assign(pose)
    solver.relax_rod_history(initial)

    def advance(solver, state_0, steps):
        state_1 = model.state()
        for _ in range(steps):
            solver.step(state_0, state_1, None, None, 0.01)
            state_0, state_1 = state_1, state_0
        return state_0

    middle = advance(solver, initial, 30)
    checkpoint = model.state()
    checkpoint.assign(middle)
    test.assertGreater(checkpoint.vbd.visco_history.numpy()[0, 0, _AXIAL], 1.0e-4)
    np.testing.assert_allclose(checkpoint.vbd.visco_twist_reference.numpy(), 3.13, atol=1.0e-6)

    def cross_boundary(state):
        pose = state.body_q.numpy().copy()
        pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.15))
        state.body_q.assign(pose)

    cross_boundary(middle)
    # Rebaseline the old solver's pose without deriving a velocity from this prescribed edit.
    solver.coupling_notify_input_state_update(middle, newton.StateFlags.BODY_Q | newton.StateFlags.BODY_QD)
    reference = advance(solver, middle, 30)
    test.assertLess(reference.vbd.visco_twist_reference.numpy()[0], -3.0)
    for omitted in (None, "visco_history", "visco_twist_reference"):
        with test.subTest(omitted=omitted):
            restart = model.state()
            restart.assign(checkpoint)
            if omitted is not None:
                getattr(restart.vbd, omitted).zero_()
            cross_boundary(restart)
            continued = advance(newton.solvers.SolverVBD(model, iterations=20), restart, 30)
            if omitted is None:
                np.testing.assert_allclose(continued.body_q.numpy(), reference.body_q.numpy(), atol=1.0e-6)
                np.testing.assert_allclose(continued.body_qd.numpy(), reference.body_qd.numpy(), atol=1.0e-5)
                np.testing.assert_allclose(
                    continued.vbd.visco_history.numpy(), reference.vbd.visco_history.numpy(), atol=1.0e-6
                )
                np.testing.assert_allclose(
                    continued.vbd.visco_twist_reference.numpy(),
                    reference.vbd.visco_twist_reference.numpy(),
                    atol=1.0e-6,
                )
            else:
                test.assertGreater(
                    _relative_angle(continued.body_q.numpy()[link, 3:], reference.body_q.numpy()[link, 3:]), 0.01
                )


def test_relaxation_as_coupled_entry(test, device):
    """Creep through SolverCoupled as the direct solver does, and replay the history of a restarted interval."""
    params = {"stiffness": 1.0e3, "damping": 5.0, "mass": 1.0e-3, "ratio": (3.0, 1.0), "tau": (0.4, 2.0)}
    # The coupler refills its entry states every interval, so a history left on them would never advance.
    for in_place in (False, True):
        with test.subTest(in_place=in_place):
            model, link = _axial_rod(device, gravity=9810.0, **params)
            entry = SolverCoupled.Entry(
                name="rod",
                solver=lambda view: newton.solvers.SolverVBD(view, iterations=20),
                bodies=range(model.body_count),
                joints=range(model.joint_count),
                in_place=in_place,
            )
            coupled = SolverCoupled(model, entries=[entry])
            _creep(model, link, coupled, 50, 0.01, load=9.81, **params)
            edited = dict(params, ratio=(0.5, 0.25), tau=(0.2, 1.0))
            model.vbd.visco_stretch_ratio.fill_(_branches(*edited["ratio"]))
            model.vbd.visco_tau.fill_(_branches(*edited["tau"]))
            coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
            coupled.reset(model.state())
            _creep(model, link, coupled, 10, 0.01, load=9.81, **edited)

    def run(restart, substeps):
        """Four intervals driven through the coupling hooks; with ``restart`` every interval is solved twice."""
        model, link = _axial_rod(device, gravity=9810.0, twist_ratio=(2.0, 1.0), **params)
        solver = newton.solvers.SolverVBD(model, iterations=0)
        solver.coupling_notify_iteration_restarts(restart)
        states = [model.state(), model.state()]
        q, qd = states[0].body_q.numpy().copy(), states[0].body_qd.numpy().copy()
        q[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 3.13))
        qd[link, 5] = 1.0
        states[0].body_q.assign(q)
        solver.relax_rod_history(states[0])
        for _ in range(4):
            history_start = solver._rod_visco_history(states[0]).numpy().copy()
            reference_start = solver._rod_visco_history(states[0], "visco_twist_reference").numpy().copy()
            for attempt in range(2 if restart else 1):
                state_in, state_out = states
                state_in.body_q.assign(q)
                state_in.body_qd.assign(qd)
                if attempt > 0:
                    # An explicit restart remains meaningful when no public array changed.
                    solver.coupling_notify_input_state_update(state_in, 0, iteration_restart=True, dt=0.03)
                    np.testing.assert_array_equal(solver._rod_visco_history(state_in).numpy(), history_start)
                    np.testing.assert_array_equal(
                        solver._rod_visco_history(state_in, "visco_twist_reference").numpy(), reference_start
                    )
                solver.coupling_notify_input_state_update(
                    state_in,
                    newton.StateFlags.BODY_Q | newton.StateFlags.BODY_QD,
                    iteration_restart=attempt > 0,
                    dt=0.03,
                )
                for _ in range(substeps):
                    solver.step(state_in, state_out, None, None, 0.03 / substeps)
                    state_in, state_out = state_out, state_in
                # Non-pose coupling notifications (such as ADMM/proxy force updates) must not overwrite start history.
                solver.coupling_notify_input_state_update(
                    state_in,
                    newton.StateFlags.BODY_F | newton.StateFlags.BODY_QD,
                    iteration_restart=False,
                    dt=0.03,
                )
            q, qd = state_in.body_q.numpy().copy(), state_in.body_qd.numpy().copy()
        return (
            solver._rod_visco_history(states[0]).numpy()[0, :2, [_TWIST, _AXIAL]],
            solver._rod_visco_history(states[0], "visco_twist_reference").numpy(),
        )

    # A second attempt that started from the first attempt's result would relax every interval twice.
    for substeps in (1, 3):
        with test.subTest(substeps=substeps):
            single = run(False, substeps)
            test.assertGreater(np.abs(single[0]).min(), 1.0e-4)
            test.assertLess(single[1][0], -3.0)  # The accepted pose crossed the positive-pi boundary.
            repeated = run(True, substeps)
            np.testing.assert_allclose(repeated[0], single[0], rtol=1.0e-6)
            np.testing.assert_array_equal(repeated[1], single[1])

    # Compact ModelView notify_model_changed, entry relax_rod_history, and coupled reset (including CUDA capture).
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    other_body = builder.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)
    origin = wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity())
    rod_body = builder.add_link(xform=origin, mass=1.0e-3, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    rod_joint = builder.add_joint_rod(
        -1,
        rod_body,
        parent_xform=origin,
        child_xform=wp.transform_identity(),
        stretch_stiffness=1.0e3,
        stretch_damping=5.0,
        bend_stiffness=1.0,
    )
    builder.add_articulation([rod_joint])
    builder.color()
    coupled_model = builder.finalize(device=device)
    coupled_model.vbd.visco_tau.fill_(_branches(0.4))
    coupled_model.vbd.visco_stretch_ratio.fill_(_branches(3.0))

    def make_coupled(m):
        return SolverCoupled(
            m,
            entries=[
                SolverCoupled.Entry(
                    name="other",
                    solver=newton.solvers.SolverSemiImplicit,
                    bodies=[other_body],
                    joints=[0],
                ),
                SolverCoupled.Entry(
                    name="rod",
                    solver=lambda v: newton.solvers.SolverVBD(v, iterations=20),
                    bodies=[rod_body],
                    joints=[rod_joint],
                ),
            ],
        )

    coupled = make_coupled(coupled_model)
    coupled_model.vbd.visco_stretch_ratio.fill_(_branches(0.5))
    coupled.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    fresh = make_coupled(coupled_model)
    s0, s1 = coupled_model.state(), coupled_model.state()
    f0, f1 = coupled_model.state(), coupled_model.state()
    for _ in range(15):
        coupled.step(s0, s1, None, None, 0.01)
        s0, s1 = s1, s0
        fresh.step(f0, f1, None, None, 0.01)
        f0, f1 = f1, f0
    np.testing.assert_allclose(s0.body_q.numpy(), f0.body_q.numpy(), atol=1.0e-7)

    # Relaxing entry state initializes coupled history; coupled.reset clears both solver and parent state histories.
    pose = s0.body_q.numpy()
    pose[rod_body, 2] = 0.12
    pose[rod_body, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.2))
    s0.body_q.assign(pose)
    s0.body_qd.zero_()
    coupled.sync_entry_states(s0)
    rod_solver = coupled.solver("rod")
    rod_solver.relax_rod_history(coupled.entry_state("rod", "input"))
    np.testing.assert_allclose(rod_solver._coupling_visco_history.numpy()[0, 0, _AXIAL], 0.02, atol=1.0e-6)
    np.testing.assert_allclose(rod_solver._coupling_visco_twist_reference.numpy(), 0.2, atol=1.0e-6)
    s0.vbd.visco_history.fill_(wp.mat44(1.0))
    s0.vbd.visco_twist_reference.fill_(0.4)
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as reset_cap:
            coupled.reset(s0)
        wp.capture_launch(reset_cap.graph)
    else:
        coupled.reset(s0)
    np.testing.assert_array_equal(rod_solver._coupling_visco_history.numpy(), 0.0)
    np.testing.assert_array_equal(rod_solver._coupling_visco_twist_reference.numpy(), 0.0)
    np.testing.assert_array_equal(s0.vbd.visco_history.numpy()[rod_joint], 0.0)
    np.testing.assert_array_equal(s0.vbd.visco_twist_reference.numpy()[rod_joint], 0.0)


def test_held_bend_and_stretch_relaxation(test, device):
    """Balance the actual rod forces with analytic relaxing loads, including a changing timestep.

    Creep alone does not cover bending forces or verify that input history stays frozen during
    a solve. A single link held by independently known axial force and bending torque covers both.
    """
    model, link, solver, state_0, state_1, pose = _held_link(device)
    ratio, tau = _HELD_RATIO, _HELD_TAU
    decay_product = 1.0
    for dt in [0.01] * 10 + [0.025] * 10:
        before = state_0.vbd.visco_history.numpy().copy()
        decay_product *= tau / (tau + dt)
        state_0.body_f.assign(_held_load(model, link, 1.0 + ratio * decay_product))
        solver.step(state_0, state_1, None, None, dt)
        np.testing.assert_array_equal(state_0.vbd.visco_history.numpy(), before)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        expected = np.array([_HELD_BEND, 0.0, _HELD_EXTENSION]) * (1.0 - decay_product)
        np.testing.assert_allclose(state_1.vbd.visco_history.numpy()[0, 0, [0, 1, _AXIAL]], expected, atol=2.0e-6)
        state_0, state_1 = state_1, state_0


def test_held_twist_relaxation_with_two_branches(test, device):
    """Hold pure twist (SLS and pure Maxwell) and pure-Maxwell bend with analytic two-branch loads."""
    ratio, tau, phi = np.array([2.3, 0.7]), np.array([0.12, 5.6]), 0.3
    for equilibrium_k, twist_kwargs in ((1.0, {"twist_ratio": ratio}), (0.0, {"twist_ke": ratio})):
        with test.subTest(equilibrium_k=equilibrium_k):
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
            decay_product = np.ones(2)
            for dt in [0.01] * 10 + [0.025] * 10:
                input_reference = state_0.vbd.visco_twist_reference.numpy().copy()
                decay_product *= tau / (tau + dt)
                # The twist coordinate of a pure twist is phi; when equilibrium_k == 0 only the Maxwell branches act.
                force = np.zeros((model.body_count, 6), dtype=np.float32)
                force[link, 5] = phi * (equilibrium_k + np.sum(ratio * decay_product))
                state_0.body_f.assign(force)
                solver.step(state_0, state_1, None, None, dt)
                np.testing.assert_array_equal(state_0.vbd.visco_twist_reference.numpy(), input_reference)
                np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
                history = state_1.vbd.visco_history.numpy()[0]
                # 4e-6 rad is the twist angle of the 2e-6 quaternion tolerance above.
                np.testing.assert_allclose(history[:2, _TWIST], phi * (1.0 - decay_product), atol=4.0e-6)
                np.testing.assert_allclose(history[2:, _TWIST], phi, atol=4.0e-6)
                np.testing.assert_allclose(history[:, [0, 1, _AXIAL]], 0.0, atol=2.0e-6)
                state_0, state_1 = state_1, state_0

    # Pure-Maxwell bend row (bend_stiffness == 0, visco_bend_ke > 0): held moment decays toward zero.
    bend_ke = np.array([3.0, 1.0])
    model, link = _axial_rod(
        device,
        stiffness=1.0e3,
        damping=0.0,
        mass=1.0,
        ratio=0.0,
        tau=tau,
        gravity=0.0,
        bend_stiffness=0.0,
        bend_ke=bend_ke,
        inertia=0.1,
    )
    solver = newton.solvers.SolverVBD(model, iterations=20)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    pose[link, 3:] = (np.sin(0.5 * _HELD_THETA), 0.0, 0.0, np.cos(0.5 * _HELD_THETA))
    state_0.body_q.assign(pose)
    decay_product = np.ones(2)
    bend_jacobian = _HELD_BEND / np.cos(_HELD_THETA / 2) ** 2
    for dt in [0.01] * 10 + [0.025] * 10:
        input_reference = state_0.vbd.visco_twist_reference.numpy().copy()
        decay_product *= tau / (tau + dt)
        force = np.zeros((model.body_count, 6), dtype=np.float32)
        force[link, 3] = bend_jacobian * np.sum(bend_ke * decay_product)
        state_0.body_f.assign(force)
        solver.step(state_0, state_1, None, None, dt)
        np.testing.assert_array_equal(state_0.vbd.visco_twist_reference.numpy(), input_reference)
        np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
        history = state_1.vbd.visco_history.numpy()[0]
        np.testing.assert_allclose(history[:2, 0], _HELD_BEND * (1.0 - decay_product), atol=4.0e-6)
        state_0, state_1 = state_1, state_0


def test_twist_relaxation_across_principal_angle(test, device):
    """Keep each branch's elastic twist across the principal-angle boundary and over several turns."""
    # A relaxed branch sees a small increment across either principal-angle boundary.
    model, link = _axial_rod(
        device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=0.0, tau=0.5, gravity=0.0, inertia=0.1
    )
    stiffness = model.joint_target_ke.numpy().copy()
    stiffness[5] = 0.0  # Isolate the Maxwell twist row from the equilibrium spring.
    model.joint_target_ke.assign(stiffness)
    model.vbd.visco_twist_ke.fill_(_branches(2.0))
    for sign in (1.0, -1.0):
        with test.subTest(twist_boundary=sign):
            solver = newton.solvers.SolverVBD(model, iterations=20)
            state_0, state_1 = model.state(), model.state()
            pose = state_0.body_q.numpy().copy()
            pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), sign * 3.13))
            state_0.body_q.assign(pose)
            solver.relax_rod_history(state_0)
            pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), sign * 3.15))
            state_0.body_q.assign(pose)
            force = np.zeros((model.body_count, 6), dtype=np.float32)
            force[link, 5] = sign * 2.0 * 0.5 / 0.6 * 0.02
            state_0.body_f.assign(force)
            solver.step(state_0, state_1, None, None, 0.1)
            np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)
            np.testing.assert_allclose(state_1.body_qd.numpy()[link], 0.0, atol=5.0e-6)
            np.testing.assert_allclose(
                state_1.vbd.visco_twist_reference.numpy(), sign * (3.15 - 2 * np.pi), atol=1.0e-6
            )
            np.testing.assert_allclose(
                state_1.vbd.visco_history.numpy()[0, 0, _TWIST], sign * (3.13 + 0.02 / 6 - 2 * np.pi), atol=1.0e-6
            )

    # A slowly relaxing branch retains more than pi of elastic twist: wrapping each branch
    # independently would discard its stress even though every observed increment is only 0.12 rad.
    tau = np.array([3.0, 0.5])
    branch_ke = np.array([2.0, 1.0])
    model.vbd.visco_tau.fill_(_branches(*tau))
    model.vbd.visco_twist_ke.fill_(_branches(*branch_ke))
    solver = newton.solvers.SolverVBD(model, iterations=0)
    state_0, state_1 = model.state(), model.state()
    pose = state_0.body_q.numpy().copy()
    expected_z = np.zeros(2)
    dt = 0.1
    for step in range(1, 501):
        theta = step * 0.12
        pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), theta))
        state_0.body_q.assign(pose)
        state_0.body_qd.zero_()
        solver.step(state_0, state_1, None, None, dt)
        expected_z += dt / (tau + dt) * (theta - expected_z)
        reference = float(state_1.vbd.visco_twist_reference.numpy()[0])
        unwrapped_z = state_1.vbd.visco_history.numpy()[0, :2, _TWIST] + (theta - reference)
        # Float32 chart shifts and 500 increments accumulate a few microradians of roundoff.
        np.testing.assert_allclose(unwrapped_z, expected_z, atol=1.0e-5)
        state_0, state_1 = state_1, state_0
    test.assertGreater(theta - expected_z[0], np.pi)
    # Constant angular speed has the closed-form BE torque K*tau*omega*(1-decay**step).
    # Both branches have reached K*tau*omega, with tau*omega > pi for the slow branch.
    omega = 0.12 / dt
    moment = branch_ke * (theta - unwrapped_z)
    np.testing.assert_allclose(moment, branch_ke * tau * omega * (1.0 - (tau / (tau + dt)) ** step), atol=2.0e-5)
    np.testing.assert_allclose(moment, branch_ke * tau * omega, atol=2.0e-5)
    copied = model.state()
    copied.assign(state_0)
    np.testing.assert_array_equal(copied.vbd.visco_twist_reference.numpy(), state_0.vbd.visco_twist_reference.numpy())
    np.testing.assert_array_equal(copied.vbd.visco_history.numpy(), state_0.vbd.visco_history.numpy())

    # The real force assembly must hold the next posed increment with the unwrapped analytic load.
    dt = 0.001  # Keep the inertial prediction's angular excursion small under the accumulated torque.
    theta += 0.02
    pose[link, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), theta))
    copied.body_q.assign(pose)
    copied.body_qd.zero_()
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[link, 5] = np.sum(branch_ke * tau / (tau + dt) * (theta - expected_z))
    copied.body_f.assign(force)
    solver.coupling_notify_input_state_update(copied, newton.StateFlags.BODY_Q | newton.StateFlags.BODY_QD, dt=dt)
    solver.iterations = 20
    solver.step(copied, state_1, None, None, dt)
    np.testing.assert_allclose(state_1.body_q.numpy()[link], pose[link], atol=2.0e-6)


def test_twist_relaxation_moments_balance_between_bodies(test, device):
    """Apply equal and opposite transient twist moments to the two bodies of a rod joint."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    inertia = np.array([0.2, 0.1])
    bodies = [builder.add_link(xform=_HELD_FRAME, mass=1.0, inertia=wp.mat33(np.eye(3) * value)) for value in inertia]
    # Twist is carried by one Maxwell branch alone, authored on the joint.
    joints = [
        builder.add_joint_free(bodies[0]),
        builder.add_joint_rod(
            bodies[0],
            bodies[1],
            stretch_stiffness=1.0e3,
            bend_stiffness=1.0,
            twist_stiffness=0.0,
            custom_attributes={"vbd:visco_tau": _branches(0.5), "vbd:visco_twist_ke": _branches(2.0)},
        ),
    ]
    builder.add_articulation(joints)
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverVBD(model, iterations=20)
    state_0, state_1 = model.state(), model.state()
    axis = np.asarray(wp.quat_rotate(wp.transform_get_rotation(_HELD_FRAME), wp.vec3(0.0, 0.0, 1.0)))
    velocity = state_0.body_qd.numpy()
    velocity[bodies[1], 3:] = axis  # Spin the child about the rod axis.
    state_0.body_qd.assign(velocity)
    for _ in range(50):
        solver.step(state_0, state_1, None, None, 0.01)
        state_0, state_1 = state_1, state_0
    spin = state_0.body_qd.numpy()[bodies, 3:]
    test.assertGreater(spin[0] @ axis, 0.1)  # The branch drags the parent along.
    # The drift is about 1e-5; a moment missing or mirrored on the parent changes the momentum by about 0.1.
    np.testing.assert_allclose(inertia @ spin, inertia[1] * axis, atol=1.0e-4)


def test_relaxation_edits_apply_through_notify(test, device):
    """Apply edited parameters through notify_model_changed without rebuilding the solver."""
    params = {"stiffness": 1.0e3, "damping": 5.0, "mass": 1.0e-3, "tau": 0.4}
    model, link = _axial_rod(device, gravity=9810.0, ratio=3.0, **params)
    solver = newton.solvers.SolverVBD(model, iterations=20)
    model.vbd.visco_stretch_ratio.fill_(_branches(1.5))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    _creep(model, link, solver, 50, 0.01, load=9.81, ratio=1.5, **params)
    # Enabling relaxation on a solver built without it requires a new solver.
    model, _ = _axial_rod(device, gravity=0.0, ratio=0.0, **params)
    solver = newton.solvers.SolverVBD(model)
    model.vbd.visco_stretch_ratio.fill_(_branches(1.0))
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)  # Frame edits do not re-read the material.
    with test.assertRaisesRegex(ValueError, "new SolverVBD"):
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    # Disabling axial relaxation must not depend on an unrelated, unstrained bend branch.
    released = []
    for keep_bend in (False, True):
        model, link = _axial_rod(
            device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=3.0, tau=0.4, gravity=0.0, bend_ratio=2.0
        )
        solver = newton.solvers.SolverVBD(model, iterations=0)
        state_0, state_1 = model.state(), model.state()
        model.vbd.visco_stretch_ratio.zero_()
        if not keep_bend:
            model.vbd.visco_bend_ratio.zero_()
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        pose = state_0.body_q.numpy()
        pose[link, 2] += 0.04
        state_0.body_q.assign(pose)
        for _ in range(10):
            solver.step(state_0, state_1, None, None, 0.01)
            state_0, state_1 = state_1, state_0
        np.testing.assert_allclose(state_0.vbd.visco_history.numpy()[0, 0, _AXIAL], 0.04, atol=1.0e-7)
        model.vbd.visco_stretch_ratio.fill_(_branches(3.0))
        model.vbd.visco_bend_ratio.zero_()
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        solver.iterations = 20
        solver.step(state_0, state_1, None, None, 0.01)
        released.append(state_1.body_qd.numpy().copy())
    test.assertGreater(abs(released[0][link, 2]), 0.01)
    np.testing.assert_array_equal(released[0], released[1])


def test_bend_and_twist_relaxation_stay_on_their_rows(test, device):
    """A bend-only branch leaves a pure twist motion unchanged, and a twist-only branch a pure bend motion."""
    for relaxed_row, angular_axis in (("bend_ratio", 5), ("twist_ratio", 3)):
        poses = []
        for ratio in (0.0, 5.0):
            model, link = _axial_rod(
                device, stiffness=1.0e3, damping=0.0, mass=1.0, ratio=0.0, tau=0.5, gravity=0.0, **{relaxed_row: ratio}
            )
            solver = newton.solvers.SolverVBD(model, iterations=10)
            state_0, state_1 = model.state(), model.state()
            qd = state_0.body_qd.numpy()
            qd[link, angular_axis] = 1.0
            state_0.body_qd.assign(qd)
            for _ in range(20):
                solver.step(state_0, state_1, None, None, 0.01)
                state_0, state_1 = state_1, state_0
            poses.append(state_0.body_q.numpy()[link])
        with test.subTest(relaxed_row=relaxed_row):
            np.testing.assert_allclose(poses[0], poses[1], atol=1.0e-6)


def test_dahl_and_relaxation_compose(test, device):
    """Keep Dahl and bend relaxation histories independent on one rod, with both acting in a release."""
    runs = {}
    for name, eps_max, ratio in (("dahl", 0.05, 0.0), ("sls", 0.0, 5.0), ("both", 0.05, 5.0)):
        model, link = _axial_rod(
            device, stiffness=1.0e4, damping=0.0, mass=1.0, ratio=0.0, tau=0.3, gravity=0.0, bend_ratio=ratio
        )
        model.vbd.dahl_eps_max.fill_(eps_max)
        model.vbd.dahl_tau.fill_(0.2 if eps_max > 0.0 else 0.0)
        solver = newton.solvers.SolverVBD(model, iterations=0)
        state_0, state_1 = model.state(), model.state()
        # Common prescribed bending: histories are acquired without solving.
        for theta in np.concatenate((np.linspace(0.0, 0.3, 15), np.linspace(0.3, 0.12, 10))):
            pose = state_0.body_q.numpy()
            pose[link, 3:] = (np.sin(0.5 * theta), 0.0, 0.0, np.cos(0.5 * theta))
            state_0.body_q.assign(pose)
            state_0.body_qd.zero_()
            solver.step(state_0, state_1, None, None, 0.01)
            state_0, state_1 = state_1, state_0
        histories = (state_0.vbd.visco_history.numpy().copy(), solver.joint_sigma_prev.numpy().copy())
        # Release from the held pose.
        solver.iterations = 20
        for _ in range(30):
            solver.step(state_0, state_1, None, None, 0.01)
            state_0, state_1 = state_1, state_0
        runs[name] = (histories, state_0.body_q.numpy()[link].copy())

    # Both mechanisms acquire nonzero history, and neither changes the other's.
    test.assertGreater(np.abs(runs["sls"][0][0][0, 0, _BEND]).max(), 0.05)
    test.assertGreater(np.abs(runs["dahl"][0][1][0]).max(), 5.0e-3)
    np.testing.assert_array_equal(runs["both"][0][0], runs["sls"][0][0])
    np.testing.assert_array_equal(runs["both"][0][1], runs["dahl"][0][1])
    test.assertTrue(np.all(np.isfinite(runs["both"][1])))
    # The release rotates the link about its fixed anchor; each mechanism changes that rotation.
    test.assertGreater(_relative_angle(runs["both"][1][3:], runs["dahl"][1][3:]), 0.03)
    test.assertGreater(_relative_angle(runs["both"][1][3:], runs["sls"][1][3:]), 1.0e-3)


def test_relaxation_history_reset_and_capture(test, device):
    """Restore only selected worlds on masked reset and match eager steps bitwise under capture."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverVBD.register_custom_attributes(template)
    rod = newton.Rod.create_straight(
        start=wp.vec3(0.0, 0.0, 1.0), direction=wp.vec3(1.0, 0.0, 0.0), length=0.5, segment_count=10, radius=0.004
    )
    bodies, _ = template.add_rod(rod=rod, stretch_stiffness=2.0e3, bend_stiffness=0.05)
    template.body_flags[bodies[0]] = int(newton.BodyFlags.KINEMATIC)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    builder.add_world(template)
    builder.add_world(template, xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()))
    builder.color()

    results = []
    for captured in (False, True) if wp.get_device(device).is_cuda else (False,):
        model = builder.finalize(device=device)
        # Branch 0 relaxes bend and twist, branch 1 stretch, each with its own time.
        model.vbd.visco_tau.fill_(_branches(0.2, 0.3))
        model.vbd.visco_bend_ratio.fill_(_branches(2.0))
        model.vbd.visco_twist_ratio.fill_(_branches(1.5))
        model.vbd.visco_stretch_ratio.fill_(_branches(0.0, 3.0))
        solver = newton.solvers.SolverVBD(model, iterations=10)
        state_0, state_1 = model.state(), model.state()
        world = model.joint_world.numpy()
        child = model.joint_child.numpy()
        pose = state_0.body_q.numpy().copy()
        for world_id in (0, 1):
            tip = int(child[np.flatnonzero(world == world_id)[-1]])
            pose[tip, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.2) * wp.quat(*pose[tip, 3:]))
        state_0.body_q.assign(pose)
        dt = 1.0 / 600.0
        if captured:
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state_0, state_1, None, None, dt)
                solver.step(state_1, state_0, None, None, dt)
        for step in range(30):
            if step in (10, 20):
                model.vbd.visco_stretch_ratio.fill_(_branches(0.0, 0.0 if step == 10 else 3.0))
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
            if captured:
                wp.capture_launch(capture.graph)
            else:
                solver.step(state_0, state_1, None, None, dt)
                solver.step(state_1, state_0, None, None, dt)
        results.append(
            (
                state_0.body_q.numpy().copy(),
                state_0.vbd.visco_history.numpy().copy(),
                state_0.vbd.visco_twist_reference.numpy().copy(),
            )
        )
        copied = model.state()
        copied.assign(state_0)
        np.testing.assert_array_equal(copied.vbd.visco_history.numpy(), state_0.vbd.visco_history.numpy())
        np.testing.assert_array_equal(
            copied.vbd.visco_twist_reference.numpy(), state_0.vbd.visco_twist_reference.numpy()
        )

        # Pose-based initialization uses the same world selection and can be captured independently.
        solver.relax_rod_history(copied)
        relaxed = copied.vbd.visco_history.numpy().copy()
        relaxed_reference = copied.vbd.visco_twist_reference.numpy().copy()
        previous = state_0.vbd.visco_history.numpy().copy()
        previous_reference = state_0.vbd.visco_twist_reference.numpy().copy()
        mask = wp.array([True, False, False], dtype=wp.bool, device=device)
        if captured:
            with wp.ScopedCapture(device=device) as initialize:
                solver.relax_rod_history(state_0, world_mask=mask)
            wp.capture_launch(initialize.graph)
        else:
            solver.relax_rod_history(state_0, world_mask=mask)
        initialized = state_0.vbd.visco_history.numpy()
        np.testing.assert_array_equal(initialized[world == 0], relaxed[world == 0])
        np.testing.assert_array_equal(initialized[world == 1], previous[world == 1])
        initialized_reference = state_0.vbd.visco_twist_reference.numpy()
        np.testing.assert_array_equal(initialized_reference[world == 0], relaxed_reference[world == 0])
        np.testing.assert_array_equal(initialized_reference[world == 1], previous_reference[world == 1])

        before = state_0.vbd.visco_history.numpy().copy()
        reference_before = state_0.vbd.visco_twist_reference.numpy().copy()
        solver.reset(state_0, world_mask=mask, flags=0)
        after = state_0.vbd.visco_history.numpy()
        test.assertGreater(np.abs(before[world == 0]).max(), 0.0)
        np.testing.assert_array_equal(after[world == 0], 0.0)
        np.testing.assert_array_equal(after[world == 1], before[world == 1])
        reference_after = state_0.vbd.visco_twist_reference.numpy()
        test.assertGreater(np.abs(reference_before[world == 0]).max(), 1.0e-6)
        np.testing.assert_array_equal(reference_after[world == 0], 0.0)
        np.testing.assert_array_equal(reference_after[world == 1], reference_before[world == 1])
        solver.reset(state_0, flags=0)
        np.testing.assert_array_equal(state_0.vbd.visco_history.numpy(), 0.0)
        np.testing.assert_array_equal(state_0.vbd.visco_twist_reference.numpy(), 0.0)

    if len(results) == 2:
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        np.testing.assert_array_equal(results[0][2], results[1][2])


def test_relax_history_holds_current_pose(test, device):
    """Start relaxed in a deformed pose: the equilibrium load alone then holds that pose.

    A virgin (zero) history in the same pose loads the transient branch, so the same load moves it.
    """
    # Every branch row holds the pose's deformation; this pose has no twist.
    relaxed_history = np.tile([_HELD_BEND, 0.0, 0.0, _HELD_EXTENSION], (4, 1))
    drift = {}
    for relaxed in (True, False):
        model, link, solver, state_0, state_1, pose = _held_link(device)
        if relaxed:
            with test.assertRaisesRegex(ValueError, "required"):
                solver.relax_rod_history(None)
            state_1.body_q = None
            with test.assertRaisesRegex(ValueError, "body_q"):
                solver.relax_rod_history(state_1)
            state_1 = model.state()
            solver.relax_rod_history(state_0, world_mask=wp.array([False, False], dtype=wp.bool, device=device))
            np.testing.assert_array_equal(state_0.vbd.visco_history.numpy(), 0.0)
            solver.relax_rod_history(state_0)
            np.testing.assert_allclose(state_0.vbd.visco_history.numpy()[0], relaxed_history, atol=2.0e-6)
        force = _held_load(model, link, 1.0)
        drift[relaxed] = 0.0
        for dt in [0.01] * 5 + [0.025] * 5:
            state_0.body_f.assign(force)
            solver.step(state_0, state_1, None, None, dt)
            q = state_1.body_q.numpy()[link]
            moved = max(np.abs(q[:3] - pose[link, :3]).max(), _relative_angle(q[3:], pose[link, 3:]))
            drift[relaxed] = max(drift[relaxed], float(moved))
            state_0, state_1 = state_1, state_0
        if relaxed:
            np.testing.assert_allclose(state_0.vbd.visco_history.numpy()[0], relaxed_history, atol=2.0e-6)
    test.assertLess(drift[True], 2.0e-6)
    test.assertGreater(drift[False], 1.0e-3)


@requires("pxr.Usd")
def test_usd_cable_curve_authors_relaxation(test, device):
    """Apply relaxation attributes authored on a USD cable curve to every rod joint generated from it."""
    from pxr import Gf, Sdf, UsdGeom

    stage = _deformable_stage()
    # Newton currently supports SI stages. Ratios are dimensionless and tau is seconds.
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    points = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.25, 0.0, 1.0), (0.3, 0.0, 1.0)]
    prim = _add_cable_curve(stage, "/World/Cable", points).GetPrim()
    # Branch 0 relaxes bend and twist by ratio; branch 1 relaxes bend by direct _ke and stretch by ratio.
    authored = {
        "visco_tau": (3.5, 0.5, 0.0, 0.0),
        "visco_bend_ratio": (9.9, 0.0, 0.0, 0.0),
        "visco_twist_ratio": (4.0, 0.0, 0.0, 0.0),
        "visco_stretch_ratio": (0.0, 2.0, 0.0, 0.0),
        "visco_bend_ke": (0.0, 0.02, 0.0, 0.0),
        "visco_twist_ke": (0.0, 0.2, 0.0, 0.0),
        "visco_stretch_ke": (3.0, 0.0, 0.0, 0.0),
    }
    for name, value in authored.items():
        prim.CreateAttribute(f"newton:vbd:{name}", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*value))
    stage.DefinePrim("/World/Copy").GetReferences().AddInternalReference("/World/Cable")
    builder = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    # A wildcard joint attribute derives its value from joint prims and must not apply to curves.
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
    cable_map = builder.add_usd(stage, return_deformable_results=True)["path_cable_map"]
    joints = cable_map["/World/Cable"][1]
    builder.color()
    model = builder.finalize(device=device)
    test.assertEqual(len(joints), 2)
    for name, value in authored.items():
        np.testing.assert_allclose(getattr(model.vbd, name).numpy()[joints], [value, value], rtol=1.0e-6)
    np.testing.assert_array_equal(model.vbd.visco_history.numpy(), 0.0)
    np.testing.assert_array_equal(model.test.wildcard.numpy()[joints], 0.0)
    copied_joints = cable_map["/World/Copy"][1]
    np.testing.assert_array_equal(
        model.vbd.visco_bend_ratio.numpy()[joints], model.vbd.visco_bend_ratio.numpy()[copied_joints]
    )
    # Keep geometry fixed and author the same material directly through builder overrides.
    direct = newton.ModelBuilder()
    newton.solvers.SolverVBD.register_custom_attributes(direct)
    direct.add_builder(builder)
    rod_indices = np.flatnonzero(model.joint_type.numpy() == int(newton.JointType.ROD))
    for name, value in authored.items():
        direct.custom_attributes[f"vbd:{name}"].values = dict.fromkeys(rod_indices, wp.vec4(*value))
    direct.color()
    copied_model = direct.finalize(device=device)
    results = []
    for candidate in (model, copied_model):
        solver = newton.solvers.SolverVBD(candidate, iterations=2)
        state_0, state_1 = candidate.state(), candidate.state()
        # Load a rod so equivalence exercises the material, not just free fall.
        q = state_0.body_q.numpy()
        child = int(candidate.joint_child.numpy()[joints[0]])
        q[child, 0] += 0.01
        q[child, 3:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.1) * wp.quat(*q[child, 3:]))
        state_0.body_q.assign(q)
        solver.step(state_0, state_1, None, None, 0.001)
        history = state_1.vbd.visco_history.numpy()
        test.assertGreater(np.max(np.abs(history[joints, 0, _BEND])), 1.0e-6)
        test.assertGreater(np.max(np.abs(history[joints, 1, _AXIAL])), 1.0e-7)
        results.append((state_1.body_q.numpy().copy(), state_1.vbd.visco_history.numpy().copy()))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


class TestVBDRelaxation(unittest.TestCase):
    pass


devices = get_test_devices()
for _name, _func in list(globals().items()):
    if _name.startswith("test_") and callable(_func):
        add_function_test(TestVBDRelaxation, _name, _func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
