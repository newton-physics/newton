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
    "steel": (newton.solvers.SolverSteel, False),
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
        "test_add_joint_ball_sets_passive_damping",
        test_add_joint_ball_sets_passive_damping,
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
