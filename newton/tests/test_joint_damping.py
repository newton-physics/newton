# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)


class TestJointDamping(unittest.TestCase):
    pass


def _build_revolute_model(device, damping: float):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        lock_inertia=True,
    )
    joint = builder.add_joint_revolute(
        parent=-1,
        child=body,
        axis=newton.Axis.Z,
        target_ke=0.0,
        target_kd=0.0,
        damping=damping,
        limit_lower=-1.0e6,
        limit_upper=1.0e6,
        limit_ke=0.0,
        limit_kd=0.0,
        armature=0.0,
        friction=0.0,
    )
    builder.add_articulation([joint])
    builder.joint_qd[0] = 1.0

    return builder.finalize(device=device)


def _build_ball_model(
    device,
    damping: float,
    initial_qd: tuple[float, float, float] = (1.0, 0.0, 0.0),
    use_public_helper: bool = False,
    parent_xform: wp.transform | None = None,
    child_xform: wp.transform | None = None,
):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        lock_inertia=True,
    )

    if use_public_helper:
        joint = builder.add_joint_ball(
            parent=-1,
            child=body,
            parent_xform=parent_xform,
            child_xform=child_xform,
            damping=damping,
        )
    else:
        joint = builder.add_joint(
            newton.JointType.BALL,
            parent=-1,
            child=body,
            parent_xform=parent_xform,
            child_xform=child_xform,
            angular_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, damping=damping, armature=0.0, friction=0.0),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y, damping=damping, armature=0.0, friction=0.0),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z, damping=damping, armature=0.0, friction=0.0),
            ],
        )

    builder.add_articulation([joint])
    builder.joint_qd[0:3] = list(initial_qd)

    return builder.finalize(device=device)


def _simulate_joint_damping(device, solver_fn, damping: float, sync_joint_qd: bool) -> tuple[float, float]:
    model = _build_revolute_model(device, damping)
    solver = solver_fn(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    initial_qd = float(state_0.joint_qd.numpy()[0])
    for _ in range(8):
        solver.step(state_0, state_1, control, None, 0.01)
        state_0, state_1 = state_1, state_0

    if sync_joint_qd:
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)

    return initial_qd, float(state_0.joint_qd.numpy()[0])


def _simulate_ball_joint_damping(
    device,
    solver_fn,
    damping: float,
    initial_qd: tuple[float, float, float] = (1.0, 0.0, 0.0),
    use_public_helper: bool = False,
    parent_xform: wp.transform | None = None,
    child_xform: wp.transform | None = None,
) -> tuple[float, float]:
    model = _build_ball_model(
        device,
        damping,
        initial_qd=initial_qd,
        use_public_helper=use_public_helper,
        parent_xform=parent_xform,
        child_xform=child_xform,
    )
    solver = solver_fn(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    initial_speed = float(np.linalg.norm(state_0.joint_qd.numpy()[0:3]))
    for _ in range(8):
        solver.step(state_0, state_1, control, None, 0.01)
        state_0, state_1 = state_1, state_0

    newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
    return initial_speed, float(np.linalg.norm(state_0.joint_qd.numpy()[0:3]))


def test_revolute_joint_damping_decays_velocity(test: TestJointDamping, device, solver_fn, sync_joint_qd):
    undamped_initial, undamped_final = _simulate_joint_damping(
        device, solver_fn, damping=0.0, sync_joint_qd=sync_joint_qd
    )
    damped_initial, damped_final = _simulate_joint_damping(device, solver_fn, damping=3.0, sync_joint_qd=sync_joint_qd)

    np.testing.assert_allclose(undamped_final, undamped_initial, atol=1.0e-5, rtol=1.0e-5)
    test.assertLess(abs(damped_final), abs(damped_initial) * 0.85)


def test_semi_implicit_ball_joint_damping_decays_velocity(test: TestJointDamping, device):
    def solver_fn(model):
        return newton.solvers.SolverSemiImplicit(model, angular_damping=0.0)

    cases = (
        ((1.0, 0.0, 0.0), False, None, None),
        ((0.0, 1.0, 0.0), False, None, None),
        ((0.0, 0.0, 1.0), False, None, None),
        ((0.5, -0.25, 1.0), False, None, None),
        (
            (0.5, -0.25, 1.0),
            True,
            wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.3)),
            wp.transform_identity(),
        ),
    )

    for initial_qd, use_public_helper, parent_xform, child_xform in cases:
        with test.subTest(initial_qd=initial_qd, use_public_helper=use_public_helper):
            undamped_initial, undamped_final = _simulate_ball_joint_damping(
                device,
                solver_fn,
                damping=0.0,
                initial_qd=initial_qd,
                use_public_helper=use_public_helper,
                parent_xform=parent_xform,
                child_xform=child_xform,
            )
            damped_initial, damped_final = _simulate_ball_joint_damping(
                device,
                solver_fn,
                damping=3.0,
                initial_qd=initial_qd,
                use_public_helper=use_public_helper,
                parent_xform=parent_xform,
                child_xform=child_xform,
            )

            np.testing.assert_allclose(undamped_final, undamped_initial, atol=1.0e-5, rtol=1.0e-5)
            test.assertLess(damped_final, damped_initial * 0.85)


def test_featherstone_ball_joint_damping_decays_velocity(test: TestJointDamping, device):
    def solver_fn(model):
        return newton.solvers.SolverFeatherstone(model, angular_damping=0.0)

    undamped_initial, undamped_final = _simulate_ball_joint_damping(device, solver_fn, damping=0.0)
    damped_initial, damped_final = _simulate_ball_joint_damping(device, solver_fn, damping=3.0)

    np.testing.assert_allclose(undamped_final, undamped_initial, atol=1.0e-5, rtol=1.0e-5)
    test.assertLess(damped_final, damped_initial * 0.85)


def test_steel_ball_joint_damping_matches_featherstone(test: TestJointDamping, device):
    """Decay Steel ball-joint speed with joint damping, as SolverFeatherstone does."""

    def solver_fn(model):
        return newton.solvers.SolverSteel(model)

    def featherstone_fn(model):
        return newton.solvers.SolverFeatherstone(model, angular_damping=0.0)

    rotated = wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.3))
    cases = (
        ((1.0, 0.0, 0.0), None),
        ((0.0, 1.0, 0.0), None),
        ((0.0, 0.0, 1.0), None),
        ((0.5, -0.25, 1.0), None),
        ((0.5, -0.25, 1.0), rotated),
    )
    for initial_qd, parent_xform in cases:
        with test.subTest(initial_qd=initial_qd, rotated=parent_xform is not None):
            kwargs = {"initial_qd": initial_qd, "parent_xform": parent_xform}
            undamped_initial, undamped_final = _simulate_ball_joint_damping(device, solver_fn, damping=0.0, **kwargs)
            damped_initial, damped_final = _simulate_ball_joint_damping(device, solver_fn, damping=3.0, **kwargs)
            _, reference_final = _simulate_ball_joint_damping(device, featherstone_fn, damping=3.0, **kwargs)

            np.testing.assert_allclose(undamped_final, undamped_initial, atol=1.0e-5, rtol=1.0e-5)
            test.assertLess(damped_final, damped_initial * 0.85)
            np.testing.assert_allclose(damped_final, reference_final, rtol=0.02)


def _xpbd(model):
    return newton.solvers.SolverXPBD(model, angular_damping=0.0)


def _featherstone(model):
    return newton.solvers.SolverFeatherstone(model, angular_damping=0.0)


def test_xpbd_ball_joint_damping_matches_featherstone(test: TestJointDamping, device):
    """Decay XPBD ball-joint speed with joint damping, as SolverFeatherstone does."""
    rotated = wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.3))
    cases = (
        ((1.0, 0.0, 0.0), None),
        ((0.0, 1.0, 0.0), None),
        ((0.0, 0.0, 1.0), None),
        ((0.5, -0.25, 1.0), None),
        ((0.5, -0.25, 1.0), rotated),
    )
    for initial_qd, parent_xform in cases:
        with test.subTest(initial_qd=initial_qd, rotated=parent_xform is not None):
            kwargs = {"initial_qd": initial_qd, "parent_xform": parent_xform}
            undamped_initial, undamped_final = _simulate_ball_joint_damping(device, _xpbd, damping=0.0, **kwargs)
            damped_initial, damped_final = _simulate_ball_joint_damping(device, _xpbd, damping=3.0, **kwargs)
            _, reference_final = _simulate_ball_joint_damping(device, _featherstone, damping=3.0, **kwargs)

            np.testing.assert_allclose(undamped_final, undamped_initial, atol=1.0e-5, rtol=1.0e-5)
            test.assertLess(damped_final, damped_initial * 0.85)
            np.testing.assert_allclose(damped_final, reference_final, rtol=0.02)


def _simulate_d6_joint_damping(device, solver_fn, linear_axes, angular_axes, damping, initial_qd) -> np.ndarray:
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        lock_inertia=True,
    )

    def dof(axis, k):
        return newton.ModelBuilder.JointDofConfig(axis=axis, damping=damping[k], armature=0.0, friction=0.0)

    joint = builder.add_joint_d6(
        parent=-1,
        child=body,
        linear_axes=[dof(axis, k) for k, axis in enumerate(linear_axes)],
        angular_axes=[dof(axis, len(linear_axes) + k) for k, axis in enumerate(angular_axes)],
    )
    builder.add_articulation([joint])
    builder.joint_qd[0 : len(initial_qd)] = list(initial_qd)
    model = builder.finalize(device=device)
    solver = solver_fn(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    for _ in range(8):
        solver.step(state_0, state_1, control, None, 0.01)
        state_0, state_1 = state_1, state_0

    newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
    return state_0.joint_qd.numpy()


def test_xpbd_d6_joint_damping_matches_featherstone(test: TestJointDamping, device):
    """Damp each XPBD D6 DOF (linear, one, two and three angular axes) by its own coefficient, as Featherstone does."""
    X, Y, Z = newton.Axis.X, newton.Axis.Y, newton.Axis.Z
    cases = {
        "prismatic": ([X], [], (2.0,), (1.0,)),
        "linear_and_hinge": ([X, Y], [Z], (2.0, 0.0, 3.0), (1.0, -0.5, 1.0)),
        "two_angular": ([], [X, Y], (3.0, 1.0), (0.4, -0.3)),
        "three_angular": ([], [X, Y, Z], (3.0, 1.0, 0.0), (0.4, -0.3, 0.2)),
    }
    for name, (linear_axes, angular_axes, damping, initial_qd) in cases.items():
        with test.subTest(case=name):
            # Coordinate rates of a multi-axis angular joint drift even without damping, so the undamped run is
            # compared with Featherstone too rather than with the initial rates.
            undamped_damping = (0.0,) * len(damping)
            undamped = _simulate_d6_joint_damping(
                device, _xpbd, linear_axes, angular_axes, undamped_damping, initial_qd
            )
            undamped_reference = _simulate_d6_joint_damping(
                device, _featherstone, linear_axes, angular_axes, undamped_damping, initial_qd
            )
            damped = _simulate_d6_joint_damping(device, _xpbd, linear_axes, angular_axes, damping, initial_qd)
            reference = _simulate_d6_joint_damping(
                device, _featherstone, linear_axes, angular_axes, damping, initial_qd
            )

            np.testing.assert_allclose(undamped, undamped_reference, rtol=0.02, atol=1.0e-4)
            np.testing.assert_allclose(damped, reference, rtol=0.02, atol=1.0e-4)
            for k, d in enumerate(damping):
                if d > 0.0:
                    test.assertLess(abs(damped[k]), abs(undamped[k]) * 0.95)


def test_xpbd_joint_damping_ignores_common_rotation(test: TestJointDamping, device):
    """XPBD damps the child's velocity relative to its parent, so two bodies spinning together keep spinning."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    root = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
    child = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
    root_joint = builder.add_joint_free(child=root)
    hinge = builder.add_joint_revolute(parent=root, child=child, axis=newton.Axis.Z, damping=3.0)
    builder.add_articulation([root_joint, hinge])
    builder.joint_qd[0:6] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    model = builder.finalize(device=device)
    solver = _xpbd(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    for _ in range(8):
        solver.step(state_0, state_1, control, None, 0.01)
        state_0, state_1 = state_1, state_0

    body_w = state_0.body_qd.numpy()[:, 3:6]
    np.testing.assert_allclose(body_w, [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1.0e-4)


def test_xpbd_stiff_joint_damping_is_stable(test: TestJointDamping, device):
    """Damping far beyond the explicit limit (d * dt / I = 100) stops XPBD joints without overshoot or NaN."""
    _, ball_final = _simulate_ball_joint_damping(device, _xpbd, damping=1.0e4, initial_qd=(0.5, -0.25, 1.0))
    test.assertTrue(np.isfinite(ball_final))
    test.assertLess(ball_final, 1.0e-2)

    qd = _simulate_d6_joint_damping(
        device, _xpbd, [newton.Axis.X], [newton.Axis.X, newton.Axis.Y], (1.0e4, 1.0e4, 1.0e4), (1.0, 0.4, -0.3)
    )
    test.assertTrue(np.all(np.isfinite(qd)))
    np.testing.assert_allclose(qd, 0.0, atol=1.0e-2)


def _step(model, solver, state_0, state_1, control, steps: int, dt: float = 0.01):
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    return state_0, state_1


def test_xpbd_stiff_ball_joint_damping_on_anisotropic_body(test: TestJointDamping, device):
    """Stiff damping of a BALL joint couples its three axes on an anisotropic body; XPBD must still only dissipate."""
    # Principal inertia 0.001 about (1, 1, 1) and 1 about the perpendicular axes: the world inverse inertia has
    # diagonal 334 and off-diagonals 333. Damping each axis on its own diagonal inverse inertia flips and grows
    # a spin about (1, 1, 1) by a factor of about 2 per step.
    u = np.ones(3) / np.sqrt(3.0)
    inertia = np.eye(3) - (1.0 - 1.0e-3) * np.outer(u, u)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(*inertia.flatten()), lock_inertia=True)
    joint = builder.add_joint_ball(parent=-1, child=body, damping=1.0e4)
    builder.add_articulation([joint])
    builder.joint_qd[0:3] = [1.0, 1.0, 1.0]
    model = builder.finalize(device=device)
    solver = _xpbd(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    speeds = []
    for _ in range(8):
        state_0, state_1 = _step(model, solver, state_0, state_1, control, 1)
        speeds.append(float(np.linalg.norm(state_0.body_qd.numpy()[0, 3:6])))

    test.assertTrue(np.all(np.isfinite(speeds)))
    test.assertLess(max(speeds), np.sqrt(3.0))
    test.assertLess(speeds[-1], 1.0e-2)


def test_xpbd_d6_linear_damping_ignores_common_rotation(test: TestJointDamping, device):
    """D6 linear rates are measured in the rotating parent frame, so a translated slider that turns with its parent
    is not damped as if it slid: XPBD matches Featherstone, which damps the generalized rates."""

    def simulate(solver_fn):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
        inertia = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        root = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        child = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        root_joint = builder.add_joint_free(child=root)
        dofs = [
            newton.ModelBuilder.JointDofConfig(axis=axis, damping=3.0, armature=0.0, friction=0.0)
            for axis in (newton.Axis.X, newton.Axis.Y)
        ]
        slider = builder.add_joint_d6(parent=root, child=child, linear_axes=dofs)
        builder.add_articulation([root_joint, slider])
        # the child sits 1 m along the parent's Y axis, and both bodies spin about Z with zero slider rates
        builder.joint_q[7:9] = [0.0, 1.0]
        builder.joint_qd[0:6] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        model = builder.finalize(device=device)
        solver = solver_fn(model)

        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, control, 8)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        return state_0.joint_qd.numpy()[6:8]

    np.testing.assert_allclose(simulate(_xpbd), simulate(_featherstone), atol=5.0e-3)


def test_xpbd_stiff_joint_damping_holds_force_balance(test: TestJointDamping, device):
    """Under a constant joint_f, stiffly damped XPBD joints settle at the speed F / d where damping balances it."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), lock_inertia=True)
    joint = builder.add_joint_prismatic(parent=-1, child=body, axis=newton.Axis.X, damping=1.0e4)
    builder.add_articulation([joint])
    model = builder.finalize(device=device)
    solver = _xpbd(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    control.joint_f.assign(np.array([1.0], dtype=np.float32))
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    state_0, _ = _step(model, solver, state_0, state_1, control, 20)
    newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
    np.testing.assert_allclose(state_0.joint_qd.numpy()[0], 1.0e-4, rtol=1.0e-2)


def test_xpbd_extreme_joint_damping_stops_a_tiny_body(test: TestJointDamping, device):
    """Damping 1e6 on a BALL joint of a body with inertia 1e-9 still stops it: the solve does not overflow."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-9), lock_inertia=True)
    joint = builder.add_joint_ball(parent=-1, child=body, damping=1.0e6)
    builder.add_articulation([joint])
    builder.joint_qd[0:3] = [1.0, 0.0, 0.0]
    model = builder.finalize(device=device)
    solver = _xpbd(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    state_0, _ = _step(model, solver, state_0, state_1, control, 1)
    speed = float(np.linalg.norm(state_0.body_qd.numpy()[0, 3:6]))
    test.assertTrue(np.isfinite(speed))
    test.assertLess(speed, 1.0e-3)


def test_xpbd_extreme_hinge_damping_stops_a_tiny_body(test: TestJointDamping, device):
    """Damping 1e13 on a hinge of a body with inertia 1e-9 still stops it.

    The solve's matrix is about diag(1e20, 1, 1): squaring its largest entry overflows float32, and normalizing by it
    underflows the determinant.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-9), lock_inertia=True)
    joint = builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z, damping=1.0e13)
    builder.add_articulation([joint])
    builder.joint_qd[0] = 1.0
    model = builder.finalize(device=device)
    solver = _xpbd(model)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    state_0, _ = _step(model, solver, state_0, state_1, control, 1)
    speed = float(np.linalg.norm(state_0.body_qd.numpy()[0, 3:6]))
    test.assertTrue(np.isfinite(speed))
    test.assertLess(speed, 1.0e-3)


def test_xpbd_joint_f_and_damping_on_offset_slider(test: TestJointDamping, device):
    """Push a D6 slider 1 m from its free parent's origin with joint_f against damping.

    A linear DOF's force acts on the parent where it acts on the child, so the pair has no net torque and the slider
    moves as in Featherstone. With damping too stiff for Featherstone, the slider still moves the way it is pushed.
    """

    def simulate(solver_fn, damping, steps=20):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
        inertia = wp.mat33(np.eye(3))
        root = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        child = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        root_joint = builder.add_joint_free(child=root)
        lin = [
            newton.ModelBuilder.JointDofConfig(axis=axis, damping=d, armature=0.0, friction=0.0)
            for axis, d in ((newton.Axis.X, damping), (newton.Axis.Y, 0.0))
        ]
        slider = builder.add_joint_d6(parent=root, child=child, linear_axes=lin)
        builder.add_articulation([root_joint, slider])
        builder.joint_q[7:9] = [0.0, 1.0]
        model = builder.finalize(device=device)
        solver = solver_fn(model)

        state_0, state_1 = model.state(), model.state()
        control = model.control()
        joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
        joint_f[6] = 1.0
        control.joint_f.assign(joint_f)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, control, steps)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        return state_0.joint_qd.numpy()

    for damping in (0.0, 10.0):
        with test.subTest(damping=damping):
            np.testing.assert_allclose(
                simulate(_xpbd, damping), simulate(_featherstone, damping), rtol=0.05, atol=2.0e-3
            )
    slider_rate = simulate(_xpbd, 1.0e4)[6]
    test.assertGreater(slider_rate, 0.0)
    test.assertLess(slider_rate, 2.0e-4)


def test_xpbd_disabled_joint_does_not_change_damping(test: TestJointDamping, device):
    """A disabled joint applies no damping, so it must not weaken the damping of enabled joints on the same body."""

    def simulate(with_disabled_joint):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
        inertia = wp.mat33(np.eye(3))
        body = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        joints = [builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z, damping=1.0e3)]
        if with_disabled_joint:
            other = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
            joints.append(builder.add_joint_revolute(parent=body, child=other, axis=newton.Axis.Z, enabled=False))
        builder.add_articulation(joints)
        builder.joint_qd[0] = 1.0
        model = builder.finalize(device=device)
        solver = _xpbd(model)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, control, 1, dt=0.1)
        return state_0.body_qd.numpy()[0, 5]

    np.testing.assert_allclose(simulate(True), simulate(False), rtol=1.0e-4, atol=1.0e-7)


def test_xpbd_undamped_joint_does_not_change_damping(test: TestJointDamping, device):
    """A joint without damping must not weaken the damping of other joints on the same body."""

    def simulate(with_free_d6):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
        inertia = wp.mat33(np.eye(3))
        body = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        joints = [builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z, damping=1.0e3)]
        if with_free_d6:
            # six free DOFs, so the joint itself never pushes on the body
            other = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
            dofs = [
                newton.ModelBuilder.JointDofConfig(axis=axis, damping=0.0, armature=0.0, friction=0.0)
                for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
            ]
            joints.append(builder.add_joint_d6(parent=body, child=other, linear_axes=dofs, angular_axes=dofs))
        builder.add_articulation(joints)
        builder.joint_qd[0] = 1.0
        model = builder.finalize(device=device)
        solver = _xpbd(model)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, control, 1, dt=0.1)
        return float(state_0.body_qd.numpy()[0, 5])

    np.testing.assert_allclose(simulate(True), simulate(False), rtol=1.0e-3, atol=1.0e-6)


def test_xpbd_huge_joint_damping_stays_finite(test: TestJointDamping, device):
    """Damping whose product with a tiny body's inverse inertia overflows float32 acts like merely stiff damping."""
    results = {}
    for damping in (1.0e10, 1.0e29, 1.0e35):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        bodies = [
            builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
            for inertia in (1.0e-9, 1.0e-9, 1.0)
        ]
        joints = [
            builder.add_joint_ball(parent=-1, child=bodies[0]),
            builder.add_joint_ball(parent=bodies[0], child=bodies[1], damping=damping),
            builder.add_joint_ball(parent=bodies[0], child=bodies[2], damping=3.0),
        ]
        builder.add_articulation(joints)
        builder.joint_qd[:] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, angular_damping=0.0)
        state_0, state_1, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        for _ in range(2):
            solver.step(state_0, state_1, control, None, 0.01)
            state_0, state_1 = state_1, state_0
        results[damping] = state_0.body_qd.numpy()

    test.assertTrue(np.isfinite(results[1.0e10]).all())
    for damping in (1.0e29, 1.0e35):
        with test.subTest(damping=damping):
            np.testing.assert_allclose(results[damping], results[1.0e10], atol=1.0e-4)


def test_xpbd_tiny_neighbor_damping_is_continuous(test: TestJointDamping, device):
    """Raising a neighboring joint's damping from zero to a tiny value barely changes a damped hinge."""

    def simulate(neighbor_damping, joint_f, dt, steps, iterations):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
        inertia = wp.mat33(np.eye(3) * 0.05)
        body = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        other = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        joints = [
            builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z, damping=3.0),
            builder.add_joint_revolute(parent=body, child=other, axis=newton.Axis.X, damping=neighbor_damping),
        ]
        builder.add_articulation(joints)
        builder.joint_qd[0] = 1.0
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, iterations=iterations, angular_damping=0.0)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        control.joint_f.assign(np.array([0.0, joint_f], dtype=np.float32))
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, control, steps, dt=dt)
        return state_0.body_qd.numpy()

    for joint_f, dt, steps, iterations in ((0.0, 1.0 / 60.0, 1, 32), (0.0, 0.001, 200, 2), (0.1, 1.0 / 60.0, 1, 32)):
        undamped = simulate(0.0, joint_f, dt, steps, iterations)
        for damping in (1.0e-12, 1.0e-8):
            with test.subTest(joint_f=joint_f, dt=dt, damping=damping):
                np.testing.assert_allclose(simulate(damping, joint_f, dt, steps, iterations), undamped, atol=1.0e-5)


def test_xpbd_zero_damping_keeps_gradient(test: TestJointDamping, device):
    """The undamped forward path skips the damping solve, but the gradient at zero damping stays -dt * qd / I."""
    for damping in (0.0, 1.0e-8):
        with test.subTest(damping=damping):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
            joint = builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z, damping=damping)
            builder.add_articulation([joint])
            builder.joint_qd[0] = 1.0
            model = builder.finalize(device=device, requires_grad=True)
            solver = _xpbd(model)
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            tape = wp.Tape()
            with tape:
                solver.step(state_0, state_1, control, None, 0.01)
            seed = np.zeros((1, 6), dtype=np.float32)
            seed[0, 5] = 1.0
            tape.backward(grads={state_1.body_qd: wp.array(seed, dtype=wp.spatial_vector, device=device)})
            np.testing.assert_allclose(model.joint_damping.grad.numpy(), [-0.01], rtol=1.0e-3)


def test_xpbd_damping_added_after_construction(test: TestJointDamping, device):
    """A solver built without damping applies it once it is notified, on the host or while a graph is captured."""

    def simulate(initial, notify_in_graph=False):
        model = _build_revolute_model(device, initial)
        solver = _xpbd(model)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        model.joint_damping.fill_(3.0)
        if notify_in_graph:
            with wp.ScopedCapture(device=device) as capture:
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
                solver.step(state_0, state_1, control, None, 0.01)
            wp.capture_launch(capture.graph)
        else:
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
            solver.step(state_0, state_1, control, None, 0.01)
        return state_1.body_qd.numpy()

    expected = simulate(3.0)
    np.testing.assert_allclose(expected[0, 5], 1.0 / 1.03, rtol=1.0e-4)  # from 1 rad/s
    np.testing.assert_allclose(simulate(0.0), expected, rtol=1.0e-6)
    if wp.get_device(device).is_cuda:
        np.testing.assert_allclose(simulate(0.0, notify_in_graph=True), expected, rtol=1.0e-6)


def test_xpbd_offset_joint_damping_matches_backward_euler(test: TestJointDamping, device):
    """Damping of a joint far from the body's COM accounts for the directions the joint locks.

    The joint keeps the slider's body from rotating and makes the hinge's and the ball's COM swing about the anchor,
    so the DOF's effective mass is ``m`` and ``I + m * r**2``, whatever the solver's iteration count.
    """
    inertia, dt, steps = 0.01 / 6.0, 1.0 / 60.0, 10

    def simulate(joint_type, offset, damping, iterations):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
        xform = wp.transform((0.0, offset, 0.0), wp.quat_identity())
        kwargs = {"parent": -1, "child": body, "parent_xform": xform, "child_xform": xform, "damping": damping}
        if joint_type == "slider":
            joint = builder.add_joint_prismatic(axis=newton.Axis.X, **kwargs)
        elif joint_type == "hinge":
            joint = builder.add_joint_revolute(axis=newton.Axis.Z, **kwargs)
        else:
            joint = builder.add_joint_ball(**kwargs)
        builder.add_articulation([joint])
        dof = 2 if joint_type == "ball" else 0
        builder.joint_qd[dof] = 1.0
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, iterations=iterations, angular_damping=0.0)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, model.control(), steps, dt)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        return state_0.joint_qd.numpy()[dof]

    for joint_type, damping in (("slider", 10.0), ("hinge", 0.1), ("ball", 0.1)):
        for offset in (0.0, 0.1):
            effective_mass = 1.0 if joint_type == "slider" else inertia + offset**2
            expected = (1.0 + dt * damping / effective_mass) ** -steps
            for iterations in (2, 32):
                with test.subTest(joint_type=joint_type, offset=offset, iterations=iterations):
                    np.testing.assert_allclose(simulate(joint_type, offset, damping, iterations), expected, rtol=1.0e-2)


def test_xpbd_damping_far_from_com_only_loses_energy(test: TestJointDamping, device):
    """Stiff damping of a body whose anchor is 1e4 radii of gyration from its COM does not add energy."""
    inertia = 1.0e-10
    for linear, angular in ((True, True), (True, False), (False, True)):
        with test.subTest(linear=linear, angular=angular):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
            xform = wp.transform((0.0, 0.1, 0.0), wp.quat_identity())
            dof = newton.ModelBuilder.JointDofConfig
            joint = builder.add_joint_d6(
                parent=-1,
                child=body,
                parent_xform=xform,
                child_xform=xform,
                linear_axes=[dof(axis=newton.Axis.X, damping=1.0e3, armature=0.0, friction=0.0)] if linear else [],
                angular_axes=[dof(axis=newton.Axis.Z, damping=1.0e3, armature=0.0, friction=0.0)] if angular else [],
            )
            builder.add_articulation([joint])
            builder.joint_qd[:] = [1.0] * (linear + angular)
            model = builder.finalize(device=device)
            solver = _xpbd(model)
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            energy = []
            for _ in range(6):
                qd = state_0.body_qd.numpy()[0].astype(np.float64)
                energy.append(0.5 * qd[:3] @ qd[:3] + 0.5 * inertia * qd[3:] @ qd[3:])
                state_0, state_1 = _step(model, solver, state_0, state_1, control, 1)
            test.assertTrue(np.all(np.isfinite(energy)))
            test.assertLess(max(energy[1:]), 0.05 * energy[0])


def test_xpbd_damping_ignores_motion_the_joint_removes(test: TestJointDamping, device):
    """Damping adds no energy to a body that starts out moving along the directions its joint locks.

    At an anchor away from the COM, a slider's locked spin looks like sliding. Damping that as DOF motion pushes the
    COM, while the joint's reaction leaves the spin unchanged.
    """
    inertia = 0.01 / 6.0
    for joint_type in ("slider", "hinge"):
        for compliance in (0.0, 1.0e-2, 1.0, 1.0e6):
            for damping in (1.0, 100.0):
                with test.subTest(joint_type=joint_type, compliance=compliance, damping=damping):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
                    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
                    xform = wp.transform((0.0, 1.0, 0.0), wp.quat_identity())
                    kwargs = {"parent": -1, "child": body, "parent_xform": xform, "child_xform": xform}
                    if joint_type == "slider":
                        joint = builder.add_joint_prismatic(axis=newton.Axis.X, damping=damping, **kwargs)
                        body_qd = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
                    else:
                        joint = builder.add_joint_revolute(axis=newton.Axis.Z, damping=damping, **kwargs)
                        body_qd = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    builder.add_articulation([joint])
                    model = builder.finalize(device=device)
                    solver = newton.solvers.SolverXPBD(
                        model,
                        iterations=2,
                        angular_damping=0.0,
                        joint_linear_compliance=compliance,
                        joint_angular_compliance=compliance,
                    )
                    state_0, state_1 = model.state(), model.state()
                    control = model.control()
                    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
                    state_0.body_qd.assign(np.array([body_qd], dtype=np.float32))
                    energy = []
                    for _ in range(10):
                        qd = state_0.body_qd.numpy()[0].astype(np.float64)
                        energy.append(0.5 * qd[:3] @ qd[:3] + 0.5 * inertia * qd[3:] @ qd[3:])
                        state_0, state_1 = _step(model, solver, state_0, state_1, control, 1, 1.0 / 60.0)
                    test.assertTrue(np.all(np.isfinite(energy)))
                    test.assertLessEqual(max(energy[1:]), 1.001 * energy[0])


def test_xpbd_offset_joint_damping_balances_joint_f(test: TestJointDamping, device):
    """Damped joints with anchors away from the COM settle at ``joint_f / damping``, alone and in a chain.

    The damping must cancel ``joint_f`` before the solver's relaxed iterations, or the balance depends on the relaxation
    factors.
    """
    inertia, dt, joint_f = 0.01 / 6.0, 1.0 / 60.0, 0.01

    def simulate(count, damping, relaxation, steps):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
        parent, joints = -1, []
        child_xform = wp.transform((0.0, 0.1, 0.0), wp.quat_identity())
        for _ in range(count):
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
            parent_xform = child_xform if parent < 0 else wp.transform((0.0, -0.1, 0.0), wp.quat_identity())
            joints.append(
                builder.add_joint_revolute(
                    parent=parent,
                    child=body,
                    axis=newton.Axis.Z,
                    parent_xform=parent_xform,
                    child_xform=child_xform,
                    damping=damping,
                )
            )
            parent = body
        builder.add_articulation(joints)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, angular_damping=0.0, joint_angular_relaxation=relaxation)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        control.joint_f.fill_(joint_f)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        state_0, _ = _step(model, solver, state_0, state_1, control, steps, dt)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        return state_0.joint_qd.numpy()

    # The reactions of neighboring joints reach each other over many steps.
    for count, damping, steps, rtol in ((1, 1.0, 30, 0.01), (1, 10.0, 30, 0.01), (2, 10.0, 200, 0.03)):
        # two such hinges at an angular relaxation of 1 gain energy without damping, too
        for relaxation in (0.4, 0.7, 1.0) if count == 1 else (0.4, 0.7):
            with test.subTest(count=count, damping=damping, relaxation=relaxation):
                qd = simulate(count, damping, relaxation, steps)
                np.testing.assert_allclose(qd, joint_f / damping, rtol=rtol)


def _build_vertical_sliders(device, count, damping, fixed_base=False, gravity=-9.81, target_ke=0.0, world_count=1):
    """Stack ``count`` vertical 1 kg sliders, optionally on a 1 kg body that a FIXED joint holds to the world."""
    inertia = wp.mat33(np.eye(3) * 0.01 / 6.0)
    stack = newton.ModelBuilder(gravity=(0.0, 0.0, gravity), up_axis=newton.Axis.Z)
    parent, joints = -1, []
    if fixed_base:
        parent = stack.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        joints.append(stack.add_joint_fixed(parent=-1, child=parent))
    for _ in range(count):
        body = stack.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
        joints.append(
            stack.add_joint_prismatic(
                parent=parent,
                child=body,
                axis=newton.Axis.Z,
                damping=damping,
                target_q=0.0,
                target_ke=target_ke,
                target_kd=0.0,
            )
        )
        parent = body
    stack.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity), up_axis=newton.Axis.Z)
    builder.replicate(stack, world_count)
    return builder.finalize(device=device)


def _simulate_sliders(model, joint_f, steps, dt=1.0 / 60.0):
    """Step from rest under ``joint_f`` and return ``joint_q`` and ``joint_qd``."""
    solver = _xpbd(model)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    control.joint_f.assign(np.asarray(joint_f, dtype=np.float32))
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    state_0, _ = _step(model, solver, state_0, state_1, control, steps, dt)
    newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
    return state_0.joint_q.numpy(), state_0.joint_qd.numpy()


def test_xpbd_damping_keeps_balanced_loads_at_rest(test: TestJointDamping, device):
    """Damped sliders whose ``joint_f`` carries their weight stay put, also when the load goes through a parent.

    Damping that predicts the motion from ``joint_f`` alone, or from ``joint_f`` and gravity but not the support of
    the parent, lets them fall.
    """
    weight = 9.81
    for count, fixed_base in ((1, False), (1, True), (2, False), (2, True)):
        for damping in (10.0, 1000.0):
            with test.subTest(count=count, fixed_base=fixed_base, damping=damping):
                model = _build_vertical_sliders(device, count, damping, fixed_base)
                joint_f = weight * np.arange(count, 0, -1)  # each slider also carries the ones above it
                q, qd = _simulate_sliders(model, joint_f, 120)
                np.testing.assert_allclose(q, 0.0, atol=2.0e-3)
                np.testing.assert_allclose(qd, 0.0, atol=1.0e-4)


def test_xpbd_damping_balances_gravity(test: TestJointDamping, device):
    """A damped slider falls at ``weight / damping``."""
    for damping in (100.0, 1000.0):
        with test.subTest(damping=damping):
            _, qd = _simulate_sliders(_build_vertical_sliders(device, 1, damping), [0.0], 60)
            np.testing.assert_allclose(qd, -9.81 / damping, rtol=0.01)


def test_xpbd_damping_keeps_drive_sag(test: TestJointDamping, device):
    """Damping does not change where a drive holds a load, from gravity or from ``joint_f``."""
    for gravity, joint_f in ((-9.81, 0.0), (0.0, -9.81)):
        sag = [
            _simulate_sliders(_build_vertical_sliders(device, 1, d, gravity=gravity, target_ke=2000.0), [joint_f], 600)
            for d in (0.0, 10.0, 1000.0)
        ]
        test.assertLess(sag[0][0][0], -1.0e-3)
        for damped in sag[1:]:
            with test.subTest(gravity=gravity, joint_f=joint_f):
                np.testing.assert_allclose(damped[0], sag[0][0], rtol=0.01)


def test_xpbd_stiff_drive_moves_damped_joint(test: TestJointDamping, device):
    """A stiff drive pulls a stiffly damped slider to its target at the rate ``target_ke / damping``."""
    model = _build_vertical_sliders(device, 1, 1.0e4, gravity=0.0, target_ke=1.0e5)
    model.joint_q.fill_(-1.0)
    q, _ = _simulate_sliders(model, [0.0], 12)
    test.assertAlmostEqual(float(q[0]), -np.exp(-10.0 * 12 / 60.0), delta=0.05)


def test_xpbd_damping_history_is_in_the_state(test: TestJointDamping, device):
    """The damping carried over between steps follows the state, and a reset clears it in the selected worlds only."""
    model = _build_vertical_sliders(device, 2, 100.0, gravity=0.0, world_count=2)
    solver = _xpbd(model)
    control = model.control()
    control.joint_f.fill_(1.0)
    state_0, state_1 = model.state(), model.state()
    state_0, state_1 = _step(model, solver, state_0, state_1, control, 20)
    start = model.state()
    start.assign(state_0)

    # the same state steps the same way, whatever the solver did in between
    expected, _ = _step(model, solver, state_0, state_1, control, 1)
    expected = expected.body_qd.numpy()
    other_0, other_1 = model.state(), model.state()
    _step(model, solver, other_0, other_1, control, 5)
    replay = model.state()
    replay.assign(start)
    replay, _ = _step(model, solver, replay, model.state(), control, 1)
    np.testing.assert_array_equal(replay.body_qd.numpy(), expected)

    test.assertTrue(np.all(np.any(start._joint_damping_f.numpy() != 0.0, axis=1)))
    solver.reset(start, wp.array([True, False, False], dtype=wp.bool, device=device))
    cleared = np.all(start._joint_damping_f.numpy() == 0.0, axis=1)
    np.testing.assert_array_equal(cleared, model.joint_world.numpy() == 0)
    solver.reset(start)
    np.testing.assert_array_equal(start._joint_damping_f.numpy(), 0.0)

    # a state without the array steps as from a reset
    bare_0, bare_1 = model.state(), model.state()
    bare_0.assign(start)
    bare_0._joint_damping_f = bare_1._joint_damping_f = None
    bare_0, _ = _step(model, solver, bare_0, bare_1, control, 1)
    start, _ = _step(model, solver, start, model.state(), control, 1)
    np.testing.assert_array_equal(bare_0.body_qd.numpy(), start.body_qd.numpy())


def test_xpbd_replayed_reset_keeps_damping(test: TestJointDamping, device):
    """A captured reset that sets the damping keeps it on when replayed after an eager notification without damping."""
    flag = newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
    model = _build_revolute_model(device, 0.0)
    solver = _xpbd(model)
    test.assertTrue(solver.is_notify_model_changed_graphable(flag))
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    with wp.ScopedCapture(device=device) as reset:
        model.joint_damping.fill_(3.0)
        solver.notify_model_changed(flag)
    model.joint_damping.zero_()
    solver.notify_model_changed(flag)
    wp.capture_launch(reset.graph)
    with wp.ScopedCapture(device=device) as step:
        solver.step(state_0, state_1, control, None, 0.01)
    wp.capture_launch(step.graph)
    np.testing.assert_allclose(state_1.body_qd.numpy()[0, 5], 1.0 / 1.03, rtol=1.0e-4)  # from 1 rad/s


def test_xpbd_stiff_damped_chain_only_loses_energy(test: TestJointDamping, device):
    """Joints with very different damping sharing bodies must not add energy together."""
    for dampings in ((1.0e4,) * 5, (1.0e4, 1.0e-3, 10.0, 1.0e-6, 1.0e2)):
        with test.subTest(dampings=dampings):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
            parent, joints = -1, []
            for damping in dampings:
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01), lock_inertia=True)
                joints.append(
                    builder.add_joint_revolute(parent=parent, child=body, axis=newton.Axis.Z, damping=damping)
                )
                parent = body
            builder.add_articulation(joints)
            builder.joint_qd[:] = [1.0, -2.0, 2.0, -2.0, 2.0]
            model = builder.finalize(device=device)
            solver = _xpbd(model)
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            energy = [float(np.sum(state_0.body_qd.numpy()[:, 5] ** 2))]
            for _ in range(20):
                state_0, state_1 = _step(model, solver, state_0, state_1, control, 1)
                energy.append(float(np.sum(state_0.body_qd.numpy()[:, 5] ** 2)))
            test.assertTrue(np.all(np.isfinite(energy)))
            test.assertTrue(np.all(np.diff(energy) <= 1.0e-5), energy)


def test_add_joint_ball_sets_passive_damping(test: TestJointDamping, device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    body = builder.add_link(
        mass=1.0,
        inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        lock_inertia=True,
    )
    joint = builder.add_joint_ball(parent=-1, child=body, damping=2.5)
    builder.add_articulation([joint])
    model = builder.finalize(device=device)

    np.testing.assert_allclose(model.joint_damping.numpy()[0:3], [2.5, 2.5, 2.5])


devices = get_test_devices()
solvers = {
    "featherstone": (lambda model: newton.solvers.SolverFeatherstone(model, angular_damping=0.0), False),
    "semi_implicit": (lambda model: newton.solvers.SolverSemiImplicit(model, angular_damping=0.0), True),
    "kamino": (newton.solvers.SolverKamino, False),
    "steel": (lambda model: newton.solvers.SolverSteel(model, enable_joint_limits=False), False),
    "xpbd": (lambda model: newton.solvers.SolverXPBD(model, angular_damping=0.0), True),
}

for device in devices:
    for solver_name, (solver_fn, sync_joint_qd) in solvers.items():
        add_function_test(
            TestJointDamping,
            f"test_revolute_joint_damping_decays_velocity_{solver_name}",
            test_revolute_joint_damping_decays_velocity,
            devices=[device],
            solver_fn=solver_fn,
            sync_joint_qd=sync_joint_qd,
        )

for device in devices:
    add_function_test(
        TestJointDamping,
        "test_semi_implicit_ball_joint_damping_decays_velocity",
        test_semi_implicit_ball_joint_damping_decays_velocity,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_featherstone_ball_joint_damping_decays_velocity",
        test_featherstone_ball_joint_damping_decays_velocity,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_steel_ball_joint_damping_matches_featherstone",
        test_steel_ball_joint_damping_matches_featherstone,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_ball_joint_damping_matches_featherstone",
        test_xpbd_ball_joint_damping_matches_featherstone,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_d6_joint_damping_matches_featherstone",
        test_xpbd_d6_joint_damping_matches_featherstone,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_joint_damping_ignores_common_rotation",
        test_xpbd_joint_damping_ignores_common_rotation,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_stiff_joint_damping_is_stable",
        test_xpbd_stiff_joint_damping_is_stable,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_stiff_ball_joint_damping_on_anisotropic_body",
        test_xpbd_stiff_ball_joint_damping_on_anisotropic_body,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_d6_linear_damping_ignores_common_rotation",
        test_xpbd_d6_linear_damping_ignores_common_rotation,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_stiff_joint_damping_holds_force_balance",
        test_xpbd_stiff_joint_damping_holds_force_balance,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_extreme_joint_damping_stops_a_tiny_body",
        test_xpbd_extreme_joint_damping_stops_a_tiny_body,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_extreme_hinge_damping_stops_a_tiny_body",
        test_xpbd_extreme_hinge_damping_stops_a_tiny_body,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_joint_f_and_damping_on_offset_slider",
        test_xpbd_joint_f_and_damping_on_offset_slider,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_disabled_joint_does_not_change_damping",
        test_xpbd_disabled_joint_does_not_change_damping,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_undamped_joint_does_not_change_damping",
        test_xpbd_undamped_joint_does_not_change_damping,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_tiny_neighbor_damping_is_continuous",
        test_xpbd_tiny_neighbor_damping_is_continuous,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_zero_damping_keeps_gradient",
        test_xpbd_zero_damping_keeps_gradient,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_added_after_construction",
        test_xpbd_damping_added_after_construction,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_stiff_damped_chain_only_loses_energy",
        test_xpbd_stiff_damped_chain_only_loses_energy,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_add_joint_ball_sets_passive_damping",
        test_add_joint_ball_sets_passive_damping,
        devices=[device],
    )

for device in devices:
    add_function_test(
        TestJointDamping,
        "test_xpbd_huge_joint_damping_stays_finite",
        test_xpbd_huge_joint_damping_stays_finite,
        devices=[device],
    )

for device in devices:
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_far_from_com_only_loses_energy",
        test_xpbd_damping_far_from_com_only_loses_energy,
        devices=[device],
    )

for device in devices:
    add_function_test(
        TestJointDamping,
        "test_xpbd_offset_joint_damping_matches_backward_euler",
        test_xpbd_offset_joint_damping_matches_backward_euler,
        devices=[device],
    )

for device in devices:
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_ignores_motion_the_joint_removes",
        test_xpbd_damping_ignores_motion_the_joint_removes,
        devices=[device],
    )

for device in devices:
    add_function_test(
        TestJointDamping,
        "test_xpbd_offset_joint_damping_balances_joint_f",
        test_xpbd_offset_joint_damping_balances_joint_f,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_keeps_balanced_loads_at_rest",
        test_xpbd_damping_keeps_balanced_loads_at_rest,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_balances_gravity",
        test_xpbd_damping_balances_gravity,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_keeps_drive_sag",
        test_xpbd_damping_keeps_drive_sag,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_stiff_drive_moves_damped_joint",
        test_xpbd_stiff_drive_moves_damped_joint,
        devices=[device],
    )
    add_function_test(
        TestJointDamping,
        "test_xpbd_damping_history_is_in_the_state",
        test_xpbd_damping_history_is_in_the_state,
        devices=[device],
    )

for device in get_cuda_test_devices():
    add_function_test(
        TestJointDamping,
        "test_xpbd_replayed_reset_keeps_damping",
        test_xpbd_replayed_reset_keeps_damping,
        devices=[device],
    )

for device in get_cuda_test_devices():
    add_function_test(
        TestJointDamping,
        "test_revolute_joint_damping_decays_velocity_mujoco_warp",
        test_revolute_joint_damping_decays_velocity,
        devices=[device],
        solver_fn=requires(*MUJOCO_MODULES)(
            lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False, disable_contacts=True)
        ),
        sync_joint_qd=False,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
