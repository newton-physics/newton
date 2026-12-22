# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Tests for parent-force solver observables.

This module tests the `body_parent_f` attribute which stores incoming joint
wrenches (forces from the parent body through the joint) in world frame,
referenced to the body's center of mass.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices, requires


class TestParentForce(unittest.TestCase):
    pass


def _setup_pendulum(
    device,
    joint_axis: wp.vec3,
    child_offset: wp.vec3,
    parent_xform: wp.transform = None,
):
    if parent_xform is None:
        parent_xform = wp.transform_identity()

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link = builder.add_link()
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)

    joint = builder.add_joint_revolute(
        -1,
        link,
        parent_xform=parent_xform,
        child_xform=wp.transform(child_offset, wp.quat_identity()),
        axis=joint_axis,
    )
    builder.add_articulation([joint])

    return builder.finalize(device=device)


def test_parent_force_static_pendulum(test, device, solver_fn):
    """Test that parent force equals weight for a static pendulum with various transforms."""

    xforms = [
        wp.transform_identity(),
        wp.transform(wp.vec3(5, 3, -2), wp.quat_identity()),
        wp.transform(wp.vec3(1, 2, 3), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), wp.pi * 0.5)),
    ]

    dt = 5e-3

    for i, xform in enumerate(xforms):
        with test.subTest(xform_index=i):
            # Pendulum hanging down: joint 1 unit above COM, rotating about Y
            model = _setup_pendulum(
                device,
                joint_axis=wp.vec3(0, 1, 0),
                child_offset=wp.vec3(0, 0, 1),
                parent_xform=xform,
            )
            solver = solver_fn(model)
            observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
            state_0, state_1 = model.state(), model.state()

            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, None, None, dt, observables=observables)

            parent_f = observables.body_parent_f.numpy()[0]
            weight = model.body_mass.numpy()[0] * 9.81

            np.testing.assert_allclose(parent_f[:3], [0, 0, weight], rtol=1e-4)
            np.testing.assert_allclose(parent_f[3:6], [0, 0, 0], atol=1e-2)


def test_parent_force_solver_observables(test, device, solver_fn):
    """Populate parent force without allocating an extended State attribute."""
    model = _setup_pendulum(
        device,
        joint_axis=wp.vec3(0, 1, 0),
        child_offset=wp.vec3(0, 0, 1),
    )
    solver = solver_fn(model)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    observables.body_parent_f.fill_(wp.spatial_vector(-1.0))
    solver.step(state_0, state_1, None, None, 5e-3, observables=observables.select(set()))
    np.testing.assert_array_equal(observables.body_parent_f.numpy(), np.full((model.body_count, 6), -1.0))
    solver.step(state_0, state_1, None, None, 5e-3, observables=observables.select(observables.kinds))

    parent_f = observables.body_parent_f.numpy()[0]
    weight = model.body_mass.numpy()[0] * 9.81
    np.testing.assert_allclose(parent_f[:3], [0, 0, weight], rtol=1e-4)
    np.testing.assert_allclose(parent_f[3:6], [0, 0, 0], atol=1e-2)


def test_featherstone_parent_outside_articulation(test, device):
    """Verify the solver keeps clearing ``body_ft_s`` when a joint's parent is outside its articulation.

    ``eval_rigid_tau`` clears the accumulator of the children of its own joints only. The base
    body here is the parent of the articulation's joint but the child of none, so the wrench
    accumulated into its entry would pile up from step to step unless the solver clears the
    array itself. The check uses a third body that no kernel writes, because the solver reads
    per-body data that is never written for such a base and its values are not reproducible.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    base = builder.add_link()
    builder.add_shape_box(base, hx=0.1, hy=0.1, hz=0.1)
    link = builder.add_link()
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    spare = builder.add_link()
    builder.add_shape_box(spare, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_revolute(
        base, link, child_xform=wp.transform(wp.vec3(0, 0, 1), wp.quat_identity()), axis=wp.vec3(0, 1, 0)
    )
    builder.add_articulation([joint])
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverFeatherstone(model)
    test.assertTrue(solver._body_ft_s_needs_clear)
    tree_model = _setup_pendulum(device, joint_axis=wp.vec3(0, 1, 0), child_offset=wp.vec3(0, 0, 1))
    test.assertFalse(newton.solvers.SolverFeatherstone(tree_model)._body_ft_s_needs_clear)

    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    solver.step(state_0, state_1, None, None, 5e-3)
    solver.body_ft_s.fill_(wp.spatial_vector(7.0))
    solver.step(state_0, state_1, None, None, 5e-3)
    np.testing.assert_array_equal(solver.body_ft_s.numpy()[spare], np.zeros(6))


def test_parent_force_solver_observables_xpbd(test, device):
    """Write XPBD parent forces without allocating an extended State attribute."""
    model = _setup_pendulum(
        device,
        joint_axis=wp.vec3(0, 1, 0),
        child_offset=wp.vec3(0, 0, 1),
    )
    solver = newton.solvers.SolverXPBD(model, iterations=8)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_0, state_1 = model.state(), model.state()

    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    observables.body_parent_f.fill_(wp.spatial_vector(-1.0))
    solver.step(state_0, state_1, None, None, 5e-3, observables=observables.select(set()))
    np.testing.assert_array_equal(observables.body_parent_f.numpy(), np.full((model.body_count, 6), -1.0))
    solver.step(state_0, state_1, None, None, 5e-3, observables=observables.select(observables.kinds))
    parent_f = observables.body_parent_f.numpy()[0]
    test.assertTrue(np.all(np.isfinite(parent_f)))
    test.assertGreater(np.linalg.norm(parent_f), 0.0)


def test_parent_force_centrifugal(test, device, solver_fn):
    """Test centrifugal force contribution when pendulum is spinning about Z axis."""
    # Horizontal pendulum: joint at origin, COM at +X, rotating about Z
    dt = 5e-3
    r = 1.0
    model = _setup_pendulum(
        device,
        joint_axis=wp.vec3(0, 0, 1),
        child_offset=wp.vec3(-r, 0, 0),
    )
    solver = solver_fn(model)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_0, state_1 = model.state(), model.state()

    omega = 5.0
    state_0.joint_qd[:1].assign([omega])

    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, None, None, dt, observables=observables)

    parent_f = observables.body_parent_f.numpy()[0]
    mass = model.body_mass.numpy()[0]

    # Weight (m*g in +Z) + Centripetal (m*omega^2*r toward -X)
    expected_fx = -mass * omega**2 * r
    expected_fz = mass * 9.81

    np.testing.assert_allclose(parent_f[:3], [expected_fx, 0.0, expected_fz], rtol=1e-4)
    np.testing.assert_allclose(parent_f[3:6], [0, 0, 0], atol=1e-2)


def test_apply_body_f(test, device, solver_fn, atol=0.0):
    """Test that body_f correctly propagates to body_parent_f on a 2-link chain.

    Geometry (Z up, joints revolute about Y):
        - Joint0 at origin, Link0 COM at (0, 0, -1)
        - Joint1 at (0, 0, -2), Link1 COM at (0, 0, -3)

    Forces/torques are applied in non-compliant directions to verify constraint forces.
    """
    dt = 5e-3
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)

    link0 = builder.add_link()
    builder.add_shape_box(link0, hx=0.1, hy=0.1, hz=0.1)
    joint0 = builder.add_joint_revolute(
        -1,
        link0,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(0, 0, 1), wp.quat_identity()),
        axis=wp.vec3(0, 1, 0),
    )

    link1 = builder.add_link()
    builder.add_shape_box(link1, hx=0.1, hy=0.1, hz=0.1)
    joint1 = builder.add_joint_revolute(
        link0,
        link1,
        parent_xform=wp.transform(wp.vec3(0, 0, -1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0, 0, 1), wp.quat_identity()),
        axis=wp.vec3(0, 1, 0),
    )

    builder.add_articulation([joint0, joint1])
    model = builder.finalize(device=device)
    solver = solver_fn(model)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})

    masses = model.body_mass.numpy()
    total_weight = (masses[0] + masses[1]) * 9.81

    # Subtest: Apply linear force in Y to link1
    # Creates torque about X (non-compliant, since joint axis is Y)
    with test.subTest(case="linear_force"):
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        F_y = 10.0
        body_f = np.zeros((2, 6), dtype=np.float32)
        body_f[1, 1] = F_y
        state_0.body_f.assign(body_f.flatten())

        solver.step(state_0, state_1, None, None, dt, observables=observables)

        parent_f = observables.body_parent_f.numpy()[0]
        # Linear: joint counters external force (-F_y) and supports weight (+Z)
        np.testing.assert_allclose(parent_f[:3], [0, -F_y, total_weight], rtol=1e-4, atol=atol)
        # Torque about X from force at link1 (2 units below link0 COM)
        np.testing.assert_allclose(parent_f[3:6], [-2.0 * F_y, 0, 0], atol=1e-2)

    # Subtest: Apply torque about X to link1 (non-compliant direction)
    with test.subTest(case="torque"):
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        T_x = 5.0
        body_f = np.zeros((2, 6), dtype=np.float32)
        body_f[1, 3] = T_x
        state_0.body_f.assign(body_f.flatten())

        solver.step(state_0, state_1, None, None, dt, observables=observables)

        parent_f = observables.body_parent_f.numpy()[0]
        # Linear: just weight (no external linear force)
        np.testing.assert_allclose(parent_f[:3], [0, 0, total_weight], rtol=1e-4, atol=atol)
        # Torque: joint counters external torque
        np.testing.assert_allclose(parent_f[3:6], [-T_x, 0, 0], atol=1e-2)


devices = get_test_devices()

for device in devices:
    add_function_test(
        TestParentForce,
        "test_parent_force_static_pendulum_mjwarp",
        test_parent_force_static_pendulum,
        devices=[device],
        solver_fn=requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False)),
    )
    add_function_test(
        TestParentForce,
        "test_parent_force_centrifugal_mjwarp",
        test_parent_force_centrifugal,
        devices=[device],
        solver_fn=requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False)),
    )
    add_function_test(
        TestParentForce,
        "test_apply_body_f_mjwarp",
        test_apply_body_f,
        devices=[device],
        solver_fn=requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False)),
    )
    add_function_test(
        TestParentForce,
        "test_parent_force_solver_observables_mjwarp",
        test_parent_force_solver_observables,
        devices=[device],
        solver_fn=requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False)),
    )

    # Featherstone uses the same RNEA math under the hood, so the same
    # one-step assertions apply with the same tolerances.
    add_function_test(
        TestParentForce,
        "test_parent_force_static_pendulum_featherstone",
        test_parent_force_static_pendulum,
        devices=[device],
        solver_fn=newton.solvers.SolverFeatherstone,
    )
    add_function_test(
        TestParentForce,
        "test_parent_force_centrifugal_featherstone",
        test_parent_force_centrifugal,
        devices=[device],
        solver_fn=newton.solvers.SolverFeatherstone,
    )
    add_function_test(
        TestParentForce,
        "test_apply_body_f_featherstone",
        test_apply_body_f,
        devices=[device],
        solver_fn=newton.solvers.SolverFeatherstone,
    )
    add_function_test(
        TestParentForce,
        "test_parent_force_solver_observables_featherstone",
        test_parent_force_solver_observables,
        devices=[device],
        solver_fn=newton.solvers.SolverFeatherstone,
    )
    add_function_test(
        TestParentForce,
        "test_featherstone_parent_outside_articulation",
        test_featherstone_parent_outside_articulation,
        devices=[device],
    )
    add_function_test(
        TestParentForce,
        "test_parent_force_solver_observables_xpbd",
        test_parent_force_solver_observables_xpbd,
        devices=[device],
    )

    add_function_test(
        TestParentForce,
        "test_parent_force_solver_observables_kamino",
        test_parent_force_solver_observables,
        devices=[device],
        solver_fn=newton.solvers.SolverKamino,
    )
    add_function_test(
        TestParentForce,
        "test_apply_body_f_kamino",
        test_apply_body_f,
        devices=[device],
        solver_fn=newton.solvers.SolverKamino,
        atol=1.0e-3,
    )

    # Steel publishes the same COM-referenced incoming joint wrench on every device.
    for name, test_fn in (
        ("test_parent_force_static_pendulum", test_parent_force_static_pendulum),
        ("test_parent_force_centrifugal", test_parent_force_centrifugal),
        ("test_apply_body_f", test_apply_body_f),
        ("test_parent_force_solver_observables", test_parent_force_solver_observables),
    ):
        add_function_test(
            TestParentForce,
            f"{name}_steel",
            test_fn,
            devices=[device],
            solver_fn=newton.solvers.SolverSteel,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
