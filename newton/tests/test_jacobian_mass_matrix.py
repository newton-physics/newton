# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for eval_jacobian() and eval_mass_matrix() functions."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _build_translated_prismatic_chain(device):
    """Build a two-link revolute/prismatic chain with translated joint frames.

    Args:
        device: Device on which to finalize the model.

    Returns:
        Tuple containing the finalized model, base body index, and slider body index.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)

    base = builder.add_link(mass=1.5)
    slider = builder.add_link(mass=0.9)

    builder.add_shape_box(base, hx=0.2, hy=0.1, hz=0.1)
    builder.add_shape_box(slider, hx=0.15, hy=0.1, hz=0.08)

    builder.body_com[base] = wp.vec3(0.2, 0.0, 0.0)
    builder.body_com[slider] = wp.vec3(0.35, 0.0, -0.1)

    j0 = builder.add_joint_revolute(
        parent=-1,
        child=base,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    j1 = builder.add_joint_prismatic(
        parent=base,
        child=slider,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.4), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.2, 0.0, -0.15), wp.quat_identity()),
    )
    builder.add_articulation([j0, j1], label="translated_slider")

    return builder.finalize(device=device), base, slider


def _build_free_body_with_com(device):
    """Build a single free body with a nonzero center-of-mass offset.

    Args:
        device: Device on which to finalize the model.

    Returns:
        Tuple containing the finalized model and body index.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)

    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(1.0, -0.5, 2.0),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.35),
        ),
        mass=1.7,
    )
    builder.add_shape_box(body, hx=0.2, hy=0.1, hz=0.15)
    builder.body_com[body] = wp.vec3(0.4, -0.15, 0.2)

    return builder.finalize(device=device), body


def _build_descendant_free_with_rotated_parent(device):
    """Build a free child body under a rotated fixed parent.

    Args:
        device: Device on which to finalize the model.

    Returns:
        Tuple containing the finalized model, base body index, and child body index.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)

    base = builder.add_link(is_kinematic=True, mass=1.0)
    child = builder.add_link(mass=1.8)

    builder.add_shape_box(base, hx=0.1, hy=0.1, hz=0.1)
    builder.add_shape_box(child, hx=0.18, hy=0.12, hz=0.09)
    builder.body_com[child] = wp.vec3(0.25, -0.1, 0.2)

    j0 = builder.add_joint_fixed(
        parent=-1,
        child=base,
        parent_xform=wp.transform(
            wp.vec3(),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi * 0.5),
        ),
        child_xform=wp.transform_identity(),
    )
    j1 = builder.add_joint_free(
        parent=base,
        child=child,
        child_xform=wp.transform(
            wp.vec3(0.15, 0.0, -0.1),
            wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.35),
        ),
    )
    builder.add_articulation([j0, j1], label="descendant_free")

    return builder.finalize(device=device), base, child


def _build_d6_three_angular(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)

    cfg = newton.ModelBuilder.JointDofConfig.create_unlimited
    child = builder.add_link(mass=1.0)
    builder.add_shape_box(child, hx=0.2, hy=0.1, hz=0.15)
    builder.body_com[child] = wp.vec3(0.3, -0.1, 0.2)

    j = builder.add_joint_d6(
        parent=-1,
        child=child,
        angular_axes=[
            cfg(axis=newton.Axis.X),
            cfg(axis=newton.Axis.Y),
            cfg(axis=newton.Axis.Z),
        ],
    )
    builder.add_articulation([j], label="d6_three_angular")

    return builder.finalize(device=device), child


def _diagonal_inertia(ix, iy, iz):
    """Return a diagonal inertia tensor in the body COM frame."""
    return wp.matrix_from_rows(
        wp.vec3(ix, 0.0, 0.0),
        wp.vec3(0.0, iy, 0.0),
        wp.vec3(0.0, 0.0, iz),
    )


def _floating_base_pendulum_mass_matrix(base_mass, child_mass, length, base_inertia, child_inertia):
    """Analytical mass matrix for a free base with one revolute pendulum child.

    The configuration is evaluated at identity base pose and zero revolute angle.
    The generalized velocity order is the public Newton order:
    free translation, free angular velocity, then the revolute velocity.
    """
    child_twist_from_qd = np.zeros((6, 7), dtype=np.float64)

    # Child COM linear velocity from free-base translation.
    child_twist_from_qd[0, 0] = 1.0
    child_twist_from_qd[1, 1] = 1.0
    child_twist_from_qd[2, 2] = 1.0

    # Child COM linear velocity from angular velocity crossed with r=(length, 0, 0).
    child_twist_from_qd[2, 4] = -length
    child_twist_from_qd[1, 5] = length
    child_twist_from_qd[1, 6] = length

    # Child angular velocity is base angular velocity plus the revolute z velocity.
    child_twist_from_qd[3, 3] = 1.0
    child_twist_from_qd[4, 4] = 1.0
    child_twist_from_qd[5, 5] = 1.0
    child_twist_from_qd[5, 6] = 1.0

    child_spatial_inertia = np.diag([child_mass, child_mass, child_mass, *child_inertia])
    expected = child_twist_from_qd.T @ child_spatial_inertia @ child_twist_from_qd

    expected[0, 0] += base_mass
    expected[1, 1] += base_mass
    expected[2, 2] += base_mass
    expected[3, 3] += base_inertia[0]
    expected[4, 4] += base_inertia[1]
    expected[5, 5] += base_inertia[2]

    return expected


def _kinetic_energy_from_body_twists(model, state, bodies):
    """Compute total body kinetic energy from world-space twists.

    Args:
        model: Model providing body masses and inertia tensors.
        state: State providing body poses and velocities.
        bodies: Body indices to include in the energy sum.

    Returns:
        Total kinetic energy for the selected bodies.
    """
    body_q = state.body_q.numpy()
    body_qd = state.body_qd.numpy()
    body_inertia = model.body_inertia.numpy()
    body_mass = model.body_mass.numpy()

    kinetic = 0.0
    for body in bodies:
        quat = wp.quat(
            float(body_q[body, 3]),
            float(body_q[body, 4]),
            float(body_q[body, 5]),
            float(body_q[body, 6]),
        )
        R = np.array(wp.quat_to_matrix(quat), dtype=np.float64).reshape(3, 3)
        I_world = R @ body_inertia[body].astype(np.float64) @ R.T
        v_com = body_qd[body, :3].astype(np.float64)
        omega = body_qd[body, 3:6].astype(np.float64)
        kinetic += 0.5 * float(body_mass[body]) * float(v_com @ v_com)
        kinetic += 0.5 * float(omega @ (I_world @ omega))

    return kinetic


def test_jacobian_simple_pendulum(test, device):
    """Test Jacobian computation for a simple 2-link pendulum."""
    builder = newton.ModelBuilder()

    # Create a 2-link pendulum
    b1 = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
    )
    b2 = builder.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
    )

    j1 = builder.add_joint_revolute(
        parent=-1,
        child=b1,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    j2 = builder.add_joint_revolute(
        parent=b1,
        child=b2,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j1, j2], label="pendulum")

    model = builder.finalize(device=device)
    state = model.state()

    # Compute FK first
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute Jacobian (convenience pattern - let function allocate)
    J = newton.eval_jacobian(model, state)

    test.assertIsNotNone(J)
    test.assertEqual(J.shape[0], model.articulation_count)
    test.assertEqual(J.shape[1], model.max_joints_per_articulation * 6)
    test.assertEqual(J.shape[2], model.max_dofs_per_articulation)

    J_np = J.numpy()

    # For a revolute joint about Z-axis at identity:
    # Motion subspace should be [0, 0, 0, 0, 0, 1] (linear velocity from angular motion)
    # At identity configuration, first joint affects both links
    # Check that Jacobian has non-zero entries for angular velocity (index 5)
    test.assertNotEqual(J_np[0, 5, 0], 0.0)  # First link, angular z, first dof
    test.assertNotEqual(J_np[0, 11, 0], 0.0)  # Second link, angular z, first dof
    test.assertNotEqual(J_np[0, 11, 1], 0.0)  # Second link, angular z, second dof


def test_jacobian_loop_joint_ancestry(test, device):
    """Keep loop closures out of tree ancestry regardless of joint creation order."""
    for loop_first in (False, True):
        for loop_child in (0, 1):
            with test.subTest(loop_first=loop_first, loop_child=loop_child):
                builder = newton.ModelBuilder()
                bodies = [builder.add_link(mass=1.0) for _ in range(4)]
                for body in bodies:
                    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)

                if loop_first:
                    loop_joint = builder.add_joint_ball(parent=bodies[-1], child=bodies[loop_child])

                axes = (newton.Axis.X, newton.Axis.Y, newton.Axis.Z, newton.Axis.X)
                tree_joints = [
                    builder.add_joint_prismatic(parent=-1 if i == 0 else bodies[i - 1], child=body, axis=axes[i])
                    for i, body in enumerate(bodies)
                ]
                builder.add_articulation(tree_joints)

                if not loop_first:
                    loop_joint = builder.add_joint_ball(parent=bodies[-1], child=bodies[loop_child])

                model = builder.finalize(device=device)
                ancestors = np.full(model.joint_count, -1, dtype=np.int32)
                ancestors[tree_joints[1:]] = tree_joints[:-1]
                ancestors[loop_joint] = tree_joints[-1]
                # Check topology before launching a kernel that would hang on an ancestor cycle.
                np.testing.assert_array_equal(model.joint_ancestor.numpy(), ancestors)

                state = model.state()
                dofs = model.joint_qd_start.numpy()[tree_joints]
                qd = state.joint_qd.numpy()
                qd[:] = 9.0
                qd[dofs] = [0.3, -0.4, 0.5, -0.6]
                state.joint_qd.assign(qd)
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)

                expected = np.zeros((24, 4), dtype=np.float32)
                for link in range(4):
                    for joint in range(link + 1):
                        expected[6 * link + joint % 3, joint] = 1.0

                jacobian = newton.eval_jacobian(model, state).numpy()
                np.testing.assert_allclose(jacobian, expected[None], atol=1.0e-6)
                np.testing.assert_allclose(expected @ qd[dofs], state.body_qd.numpy().reshape(-1), atol=1.0e-6)


def test_jacobian_loop_joint_external_root(test, device):
    """Terminate articulated ancestry at an external root despite an incoming closure."""
    for loop_first in (False, True):
        with test.subTest(loop_first=loop_first):
            builder = newton.ModelBuilder()
            bodies = [builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3))) for _ in range(3)]
            if loop_first:
                loop_joint = builder.add_joint_ball(parent=bodies[2], child=bodies[0])
            tree_joints = [
                builder.add_joint_prismatic(parent=bodies[0], child=bodies[1], axis=newton.Axis.X),
                builder.add_joint_prismatic(parent=bodies[1], child=bodies[2], axis=newton.Axis.Y),
            ]
            builder.add_articulation(tree_joints)
            if not loop_first:
                loop_joint = builder.add_joint_ball(parent=bodies[2], child=bodies[0])

            model = builder.finalize(device=device)
            ancestors = np.full(model.joint_count, -1, dtype=np.int32)
            ancestors[tree_joints[1]] = tree_joints[0]
            ancestors[loop_joint] = tree_joints[1]
            # Reject cycles before launching the ancestry traversal kernel.
            np.testing.assert_array_equal(model.joint_ancestor.numpy(), ancestors)

            state = model.state()
            dofs = model.joint_qd_start.numpy()[tree_joints]
            qd = state.joint_qd.numpy()
            qd[:] = 9.0
            qd[dofs] = [0.3, -0.4]
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

            expected = np.zeros((12, 2), dtype=np.float32)
            expected[[0, 6], 0] = 1.0
            expected[7, 1] = 1.0
            jacobian = newton.eval_jacobian(model, state).numpy()
            np.testing.assert_allclose(jacobian, expected[None], atol=1.0e-6)
            np.testing.assert_allclose(
                jacobian[0] @ qd[dofs], state.body_qd.numpy()[bodies[1:]].reshape(-1), atol=1.0e-6
            )


def test_jacobian_numerical_verification(test, device):
    """Verify Jacobian shape and basic properties."""
    builder = newton.ModelBuilder()

    # Create a simple pendulum
    b1 = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
    )

    j1 = builder.add_joint_revolute(
        parent=-1,
        child=b1,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j1], label="pendulum")

    model = builder.finalize(device=device)
    state = model.state()

    # Set a non-zero joint angle
    joint_q = state.joint_q.numpy()
    joint_q[0] = 0.5
    state.joint_q.assign(joint_q)

    # Compute FK
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute Jacobian (convenience pattern)
    J = newton.eval_jacobian(model, state)
    J_np = J.numpy()

    # Verify shape
    test.assertEqual(J_np.shape[0], 1)  # One articulation
    test.assertEqual(J_np.shape[1], 6)  # One link * 6
    test.assertEqual(J_np.shape[2], 1)  # One DOF

    # For revolute joint about z-axis, the angular z component (index 5) should be 1.0
    test.assertAlmostEqual(J_np[0, 5, 0], 1.0, places=5)


def test_mass_matrix_symmetry(test, device):
    """Test that mass matrix is symmetric."""
    builder = newton.ModelBuilder()

    # Create a 2-link pendulum with different masses
    b1 = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
    )
    b2 = builder.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
        mass=2.0,
    )

    j1 = builder.add_joint_revolute(
        parent=-1,
        child=b1,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    j2 = builder.add_joint_revolute(
        parent=b1,
        child=b2,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j1, j2], label="pendulum")

    model = builder.finalize(device=device)
    state = model.state()

    # Set some joint angles
    joint_q = state.joint_q.numpy()
    joint_q[0] = 0.3
    joint_q[1] = 0.5
    state.joint_q.assign(joint_q)

    # Compute FK first
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute mass matrix (convenience pattern)
    H = newton.eval_mass_matrix(model, state)

    test.assertIsNotNone(H)
    test.assertEqual(H.shape[0], model.articulation_count)
    test.assertEqual(H.shape[1], model.max_dofs_per_articulation)
    test.assertEqual(H.shape[2], model.max_dofs_per_articulation)

    H_np = H.numpy()

    # Check symmetry for the valid portion of the matrix
    num_dofs = 2
    H_valid = H_np[0, :num_dofs, :num_dofs]

    np.testing.assert_allclose(H_valid, H_valid.T, rtol=1e-5, atol=1e-6)


def test_mass_matrix_positive_definite(test, device):
    """Test that mass matrix is positive definite."""
    builder = newton.ModelBuilder()

    # Create a pendulum with non-trivial inertia
    b1 = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
    )
    builder.add_shape_box(body=b1, hx=0.1, hy=0.1, hz=0.1)

    j1 = builder.add_joint_revolute(
        parent=-1,
        child=b1,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j1], label="pendulum")

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute mass matrix (convenience pattern)
    H = newton.eval_mass_matrix(model, state)
    H_np = H.numpy()

    # For a single DOF, the mass matrix should be a positive scalar
    test.assertGreater(H_np[0, 0, 0], 0.0)


def test_fixed_base_simple_pendulum_mass_matrix_matches_analytical(test, device):
    """Test a fixed-base simple pendulum mass matrix against the closed-form scalar inertia."""
    mass = 2.0
    length = 0.75
    inertia_zz = 0.2

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    body = builder.add_link(mass=mass, inertia=_diagonal_inertia(0.1, 0.15, inertia_zz))
    joint = builder.add_joint_revolute(
        parent=-1,
        child=body,
        axis=newton.Axis.Z,
        child_xform=wp.transform(wp.vec3(-length, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([joint], label="fixed_base_pendulum")

    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    H = newton.eval_mass_matrix(model, state).numpy()
    expected = inertia_zz + mass * length**2

    test.assertEqual(H.shape, (1, 1, 1))
    np.testing.assert_allclose(H[0, 0, 0], expected, rtol=1.0e-6, atol=1.0e-6)


def test_floating_base_simple_pendulum_mass_matrix_matches_analytical(test, device):
    """Test a free-base pendulum mass matrix against its closed-form 7-DOF inertia."""
    base_mass = 3.0
    child_mass = 2.0
    length = 0.6
    base_inertia = (0.4, 0.5, 0.6)
    child_inertia = (0.2, 0.25, 0.3)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    base = builder.add_link(mass=base_mass, inertia=_diagonal_inertia(*base_inertia))
    child = builder.add_link(mass=child_mass, inertia=_diagonal_inertia(*child_inertia))

    free_joint = builder.add_joint_free(child=base)
    revolute_joint = builder.add_joint_revolute(
        parent=base,
        child=child,
        axis=newton.Axis.Z,
        child_xform=wp.transform(wp.vec3(-length, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free_joint, revolute_joint], label="floating_base_pendulum")

    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    H = newton.eval_mass_matrix(model, state).numpy()[0, : model.joint_dof_count, : model.joint_dof_count]
    expected = _floating_base_pendulum_mass_matrix(base_mass, child_mass, length, base_inertia, child_inertia)

    test.assertEqual(H.shape, (7, 7))
    np.testing.assert_allclose(H, expected, rtol=1.0e-6, atol=1.0e-6)


def test_jacobian_multiple_articulations(test, device):
    """Test Jacobian computation with multiple articulations."""
    builder = newton.ModelBuilder()

    # Create 3 independent pendulums
    for i in range(3):
        b1 = builder.add_link(
            xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
        )

        j1 = builder.add_joint_revolute(
            parent=-1,
            child=b1,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([j1], label=f"pendulum_{i}")

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute Jacobian (convenience pattern)
    J = newton.eval_jacobian(model, state)

    test.assertEqual(J.shape[0], 3)  # 3 articulations
    test.assertEqual(model.articulation_count, 3)


def test_jacobian_with_mask(test, device):
    """Test Jacobian computation with articulation mask."""
    builder = newton.ModelBuilder()

    # Create 2 pendulums
    for i in range(2):
        b1 = builder.add_link(
            xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
        )

        j1 = builder.add_joint_revolute(
            parent=-1,
            child=b1,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([j1], label=f"pendulum_{i}")

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute with mask - only first articulation (performance pattern - pre-allocate)
    J = wp.zeros(
        (model.articulation_count, model.max_joints_per_articulation * 6, model.max_dofs_per_articulation),
        dtype=float,
        device=device,
    )
    mask = wp.array([True, False], dtype=bool, device=device)
    J_returned = newton.eval_jacobian(model, state, J, mask=mask)

    # Verify same array is returned
    test.assertIs(J_returned, J)

    J_np = J.numpy()

    # First articulation should have non-zero Jacobian
    test.assertNotEqual(np.abs(J_np[0]).max(), 0.0)

    # Second articulation should be zero (masked out)
    test.assertEqual(np.abs(J_np[1]).max(), 0.0)


def test_mass_matrix_with_mask(test, device):
    """Test mass matrix computation with articulation mask."""
    builder = newton.ModelBuilder()

    # Create 2 pendulums
    for i in range(2):
        b1 = builder.add_link(
            xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            mass=1.0 + i,  # Different masses
        )
        builder.add_shape_box(body=b1, hx=0.1, hy=0.1, hz=0.1)

        j1 = builder.add_joint_revolute(
            parent=-1,
            child=b1,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([j1], label=f"pendulum_{i}")

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute with mask - only second articulation (performance pattern - pre-allocate)
    H = wp.zeros(
        (model.articulation_count, model.max_dofs_per_articulation, model.max_dofs_per_articulation),
        dtype=float,
        device=device,
    )
    mask = wp.array([False, True], dtype=bool, device=device)
    H_returned = newton.eval_mass_matrix(model, state, H, mask=mask)

    # Verify same array is returned
    test.assertIs(H_returned, H)

    H_np = H.numpy()

    # First articulation should be zero (masked out)
    test.assertEqual(H_np[0, 0, 0], 0.0)

    # Second articulation should have non-zero mass matrix
    test.assertNotEqual(H_np[1, 0, 0], 0.0)


def test_prismatic_joint_jacobian(test, device):
    """Test Jacobian for prismatic joint."""
    builder = newton.ModelBuilder()

    b1 = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
    )

    j1 = builder.add_joint_prismatic(
        parent=-1,
        child=b1,
        axis=wp.vec3(1.0, 0.0, 0.0),  # Slide along X
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j1], label="slider")

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Compute Jacobian (convenience pattern)
    J = newton.eval_jacobian(model, state)
    J_np = J.numpy()

    # For prismatic joint along X, the Jacobian should have:
    # Linear velocity in X direction (index 0)
    test.assertNotEqual(J_np[0, 0, 0], 0.0)
    # Angular velocity should be zero
    test.assertEqual(J_np[0, 3, 0], 0.0)
    test.assertEqual(J_np[0, 4, 0], 0.0)
    test.assertEqual(J_np[0, 5, 0], 0.0)


def test_empty_model(test, device):
    """Test that functions handle empty model gracefully."""
    builder = newton.ModelBuilder()
    model = builder.finalize(device=device)
    state = model.state()

    J = newton.eval_jacobian(model, state)
    H = newton.eval_mass_matrix(model, state)

    test.assertIsNone(J)
    test.assertIsNone(H)


def test_articulation_view_api(test, device):
    """Test Jacobian and mass matrix via ArticulationView API."""
    builder = newton.ModelBuilder()

    # Create 2 pendulums with different keys
    for i, key in enumerate(["robot_a", "robot_b"]):
        b1 = builder.add_link(
            xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
        )
        builder.add_shape_box(body=b1, hx=0.1, hy=0.1, hz=0.1)

        j1 = builder.add_joint_revolute(
            parent=-1,
            child=b1,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(i * 2.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_articulation([j1], label=key)

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # Create ArticulationView for just robot_a
    view_a = newton.selection.ArticulationView(model, pattern="robot_a")

    # Test eval_jacobian via ArticulationView (convenience pattern)
    J = view_a.eval_jacobian(state)
    test.assertIsNotNone(J)
    test.assertEqual(J.shape[0], model.articulation_count)

    J_np = J.numpy()
    # robot_a (index 0) should have non-zero Jacobian
    test.assertNotEqual(np.abs(J_np[0]).max(), 0.0)
    # robot_b (index 1) should be zero (not in view)
    test.assertEqual(np.abs(J_np[1]).max(), 0.0)

    # Test eval_mass_matrix via ArticulationView (convenience pattern)
    H = view_a.eval_mass_matrix(state)
    test.assertIsNotNone(H)
    test.assertEqual(H.shape[0], model.articulation_count)

    H_np = H.numpy()
    # robot_a should have non-zero mass matrix
    test.assertNotEqual(H_np[0, 0, 0], 0.0)
    # robot_b should be zero
    test.assertEqual(H_np[1, 0, 0], 0.0)

    # Test with pre-allocated buffers (performance pattern)
    J2 = wp.zeros(
        (model.articulation_count, model.max_joints_per_articulation * 6, model.max_dofs_per_articulation),
        dtype=float,
        device=device,
    )
    H2 = wp.zeros(
        (model.articulation_count, model.max_dofs_per_articulation, model.max_dofs_per_articulation),
        dtype=float,
        device=device,
    )

    # Create view for robot_b
    view_b = newton.selection.ArticulationView(model, pattern="robot_b")

    J2_returned = view_b.eval_jacobian(state, J2)
    H2_returned = view_b.eval_mass_matrix(state, H2)

    test.assertIs(J2_returned, J2)
    test.assertIs(H2_returned, H2)

    J2_np = J2.numpy()
    H2_np = H2.numpy()

    # robot_a should be zero (not in view_b)
    test.assertEqual(np.abs(J2_np[0]).max(), 0.0)
    test.assertEqual(H2_np[0, 0, 0], 0.0)
    # robot_b should have values
    test.assertNotEqual(np.abs(J2_np[1]).max(), 0.0)
    test.assertNotEqual(H2_np[1, 0, 0], 0.0)


def _build_view_layout_model(device, *, requires_grad=False):
    """Build worlds with interleaved selected and unrelated heterogeneous chains."""
    scene = newton.ModelBuilder()
    orders = (
        (("robot_a", 2), ("plant", 8), ("robot_b", 3), ("small", 1)),
        (("plant", 8), ("robot_a", 2), ("small", 1), ("robot_b", 3)),
        (("robot_a", 2), ("robot_b", 3), ("plant", 8), ("small", 1)),
    )
    for order in orders:
        world = newton.ModelBuilder()
        for art, (label, count) in enumerate(order):
            joints = []
            parent = -1
            for i in range(count):
                body = world.add_link(mass=1.0 + i * 0.2, label=f"{label}/link_{i}")
                world.add_shape_box(body=body, hx=0.05, hy=0.04, hz=0.1)
                joints.append(
                    world.add_joint_revolute(
                        parent=parent,
                        child=body,
                        axis=(1.0, 0.0, 0.0) if i % 2 else (0.0, 1.0, 0.0),
                        parent_xform=wp.transform((float(art), 0.0, 0.0) if parent < 0 else (0.0, 0.0, 0.3)),
                        label=f"{label}/joint_{i}",
                    )
                )
                parent = body
            world.add_articulation(joints, label=label)
        scene.add_world(world)
    scene.joint_armature = [0.01 * (i + 1) for i in range(scene.joint_dof_count)]
    return scene.finalize(device=device, requires_grad=requires_grad)


def test_articulation_view_layout_excludes_unrelated_articulations(test, device):
    """Compare view-sized Jacobians and both mass-matrix paths with their model-wide rows."""
    for requires_grad in (False, True):
        with test.subTest(requires_grad=requires_grad):
            model = _build_view_layout_model(device, requires_grad=requires_grad)
            state = model.state()
            state.joint_q.assign(np.linspace(-0.4, 0.5, model.joint_coord_count, dtype=np.float32))
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            view = newton.selection.ArticulationView(model, "robot_*", homogeneous=False)
            ids = view.articulation_ids.numpy().ravel()

            test.assertEqual(view.view_jacobian_shape(), (6, 18, 3))
            test.assertEqual(view.view_mass_matrix_shape(), (6, 3, 3))
            J_model = newton.eval_jacobian(model, state)
            H_model = newton.eval_mass_matrix(model, state)
            H_model_jac = newton.eval_mass_matrix(model, state, J=J_model)
            expected_j = J_model.numpy()[ids, :18, :3]
            expected_h = H_model.numpy()[ids, :3, :3]
            expected_h_jac = H_model_jac.numpy()[ids, :3, :3]
            test.assertGreater(np.max(np.abs(expected_j)), 0.0)
            test.assertGreater(np.max(np.abs(expected_h)), 0.0)

            J = view.eval_jacobian(state, view_layout=True)
            H = view.eval_mass_matrix(state, view_layout=True)
            np.testing.assert_array_equal(J.numpy(), expected_j)
            np.testing.assert_allclose(H.numpy(), expected_h, rtol=1.0e-6, atol=1.0e-6)
            np.testing.assert_allclose(
                view.eval_mass_matrix(state, J=J, view_layout=True).numpy(), expected_h_jac, rtol=1.0e-6, atol=1.0e-6
            )

            # The default view layout remains model-wide, with unselected rows zero.
            legacy_j = view.eval_jacobian(state).numpy()
            legacy_h = view.eval_mass_matrix(state).numpy()
            test.assertEqual(legacy_j.shape, J_model.shape)
            test.assertEqual(legacy_h.shape, H_model.shape)
            np.testing.assert_array_equal(legacy_j[ids, :18, :3], expected_j)
            np.testing.assert_allclose(legacy_h[ids, :3, :3], expected_h, rtol=1.0e-6, atol=1.0e-6)
            others = np.setdiff1d(np.arange(model.articulation_count), ids)
            np.testing.assert_array_equal(legacy_j[others], 0.0)
            np.testing.assert_array_equal(legacy_h[others], 0.0)

            J_buf = wp.full(view.view_jacobian_shape(), 7.0, dtype=float, device=device)
            H_buf = wp.full(view.view_mass_matrix_shape(), 7.0, dtype=float, device=device)
            joint_s = wp.empty(model.joint_dof_count, dtype=wp.spatial_vector, device=device)
            body_i = wp.empty(model.body_count, dtype=wp.spatial_matrix, device=device)
            test.assertIs(view.eval_jacobian(state, J_buf, joint_S_s=joint_s, view_layout=True), J_buf)
            test.assertIs(
                view.eval_mass_matrix(state, H_buf, body_I_s=body_i, joint_S_s=joint_s, view_layout=True), H_buf
            )
            np.testing.assert_array_equal(J_buf.numpy(), expected_j)
            np.testing.assert_allclose(H_buf.numpy(), expected_h, rtol=1.0e-6, atol=1.0e-6)

            for mask, selection in (
                (wp.array([True, False, True], dtype=bool, device=device), [True, True, False, False, True, True]),
                (
                    wp.array([[True, False], [False, True], [False, False]], dtype=bool, device=device),
                    [True, False, False, True, False, False],
                ),
            ):
                selected = np.asarray(selection)
                expected_masked_j = expected_j.copy()
                expected_masked_h = expected_h.copy()
                expected_masked_h_jac = expected_h_jac.copy()
                expected_masked_j[~selected] = 0.0
                expected_masked_h[~selected] = 0.0
                expected_masked_h_jac[~selected] = 0.0
                test.assertIs(view.eval_jacobian(state, J_buf, mask=mask, view_layout=True), J_buf)
                np.testing.assert_array_equal(J_buf.numpy(), expected_masked_j)
                test.assertIs(view.eval_mass_matrix(state, H_buf, mask=mask, view_layout=True), H_buf)
                np.testing.assert_allclose(H_buf.numpy(), expected_masked_h, rtol=1.0e-6, atol=1.0e-6)
                test.assertIs(view.eval_mass_matrix(state, H_buf, J=J, mask=mask, view_layout=True), H_buf)
                np.testing.assert_allclose(H_buf.numpy(), expected_masked_h_jac, rtol=1.0e-6, atol=1.0e-6)

            # Matrix channels cover whole articulations, even when view accessors filter joints and links.
            filtered = newton.selection.ArticulationView(
                model, "robot_*", homogeneous=False, include_joints=[0], include_links=[0]
            )
            np.testing.assert_array_equal(filtered.eval_jacobian(state, view_layout=True).numpy(), expected_j)
            np.testing.assert_allclose(
                filtered.eval_mass_matrix(state, view_layout=True).numpy(), expected_h, rtol=1.0e-6, atol=1.0e-6
            )

            sparse = newton.selection.ArticulationView(model, [int(ids[0]), int(ids[-2])], homogeneous=False)
            test.assertTrue(sparse.is_sparse)
            test.assertEqual(sparse.view_jacobian_shape(), (2, 12, 2))
            sparse_j = sparse.eval_jacobian(state, mask=[False, True], view_layout=True).numpy()
            sparse_h = sparse.eval_mass_matrix(state, mask=[False, True], view_layout=True).numpy()
            np.testing.assert_array_equal(sparse_j[0], 0.0)
            np.testing.assert_array_equal(sparse_h[0], 0.0)
            np.testing.assert_array_equal(sparse_j[1], expected_j[-2, :12, :2])
            np.testing.assert_allclose(sparse_h[1], expected_h[-2, :2, :2], rtol=1.0e-6, atol=1.0e-6)

            with test.assertWarns(DeprecationWarning):
                H_rigid = newton.eval_mass_matrix(model, state, include_armature=False).numpy()
            with test.assertWarns(DeprecationWarning):
                view_rigid = view.eval_mass_matrix(state, include_armature=False, view_layout=True).numpy()
            np.testing.assert_allclose(view_rigid, H_rigid[ids, :3, :3], rtol=1.0e-6, atol=1.0e-6)

            # The model-level index API uses caller order, but its mask remains model-indexed.
            reversed_ids = wp.array(ids[::-1].copy(), dtype=int, device=device)
            raw_j = wp.empty(view.view_jacobian_shape(), dtype=float, device=device)
            raw_h = wp.empty(view.view_mass_matrix_shape(), dtype=float, device=device)
            model_mask = np.ones(model.articulation_count, dtype=bool)
            model_mask[ids[-1]] = False
            model_mask = wp.array(model_mask, dtype=bool, device=device)
            test.assertIs(newton.eval_jacobian(model, state, raw_j, mask=model_mask, indices=reversed_ids), raw_j)
            test.assertIs(
                newton.eval_mass_matrix(model, state, raw_h, J=raw_j, mask=model_mask, indices=reversed_ids),
                raw_h,
            )
            reversed_j = expected_j[::-1].copy()
            reversed_h = expected_h_jac[::-1].copy()
            reversed_j[0] = 0.0
            reversed_h[0] = 0.0
            np.testing.assert_array_equal(raw_j.numpy(), reversed_j)
            np.testing.assert_allclose(raw_h.numpy(), reversed_h, rtol=1.0e-6, atol=1.0e-6)

            with test.assertRaisesRegex(ValueError, "view-layout J"):
                view.eval_jacobian(state, wp.empty((6, 24, 3), dtype=float, device=device), view_layout=True)
            with test.assertRaisesRegex(ValueError, "view-layout H"):
                view.eval_mass_matrix(state, wp.empty((6, 4, 4), dtype=float, device=device), view_layout=True)
            with test.assertRaisesRegex(ValueError, "view-layout J"):
                view.eval_mass_matrix(state, J=J_model, view_layout=True)
            with test.assertRaisesRegex(ValueError, "indices requires a 3D J"):
                newton.eval_jacobian(model, state, indices=reversed_ids)
            with test.assertRaisesRegex(ValueError, "indices requires a 3D square H"):
                newton.eval_mass_matrix(model, state, indices=reversed_ids, J=raw_j)
            newton.eval_mass_matrix(model, state, H=raw_h, indices=reversed_ids, mask=model_mask)
            np.testing.assert_allclose(raw_h.numpy(), reversed_h, rtol=1.0e-6, atol=1.0e-6)
            for invalid_indices in (view.articulation_ids, wp.array(ids, dtype=wp.int64, device=device)):
                with test.assertRaisesRegex(ValueError, "indices must be a one-dimensional int32 array"):
                    newton.eval_jacobian(model, state, raw_j, indices=invalid_indices)
                with test.assertRaisesRegex(ValueError, "indices must be a one-dimensional int32 array"):
                    newton.eval_mass_matrix(model, state, raw_h, J=raw_j, indices=invalid_indices)


def test_indexed_matrix_buffers_are_bounded(test, device):
    """A changed device selection cannot make an undersized row access out of bounds."""
    model = _build_view_layout_model(device)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    indices = wp.array([0], dtype=int, device=device)
    J = wp.empty((1, 12, 2), dtype=float, device=device)
    H = wp.empty((1, 2, 2), dtype=float, device=device)

    newton.eval_jacobian(model, state, J, indices=indices)
    test.assertGreater(np.max(np.abs(J.numpy())), 0.0)
    newton.eval_mass_matrix(model, state, H=H, indices=indices)
    test.assertGreater(np.max(np.abs(H.numpy())), 0.0)

    indices.assign(np.array([1], dtype=np.int32))
    newton.eval_jacobian(model, state, J, indices=indices)
    np.testing.assert_array_equal(J.numpy(), 0.0)
    newton.eval_mass_matrix(model, state, H=H, indices=indices)
    np.testing.assert_array_equal(H.numpy(), 0.0)
    large_j = wp.empty((1, 48, 8), dtype=float, device=device)
    newton.eval_jacobian(model, state, large_j, indices=indices)
    newton.eval_mass_matrix(model, state, H=H, J=large_j, indices=indices)
    np.testing.assert_array_equal(H.numpy(), 0.0)


def test_view_mass_matrix_internally_computed_jacobian_gradient(test, device):
    """Differentiate a compact mass matrix through its internally computed Jacobian."""
    builder = newton.ModelBuilder()
    base = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    builder.body_com[child] = wp.vec3(0.5, 0.0, 0.0)
    joint0 = builder.add_joint_revolute(parent=-1, child=base, axis=newton.Axis.Z)
    joint1 = builder.add_joint_revolute(
        parent=base, child=child, axis=newton.Axis.Z, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity())
    )
    builder.add_articulation([joint0, joint1], label="arm")
    model = builder.finalize(device=device, requires_grad=True)
    state = model.state()
    state.joint_q.assign(np.array([0.0, 0.8], dtype=np.float32))
    view = newton.selection.ArticulationView(model, "arm")
    H = wp.zeros(view.view_mass_matrix_shape(), dtype=float, device=device, requires_grad=True)
    seed = np.zeros(H.shape, dtype=np.float32)
    seed[0, 0, 0] = 1.0

    with wp.Tape() as tape:
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        view.eval_mass_matrix(state, H=H, view_layout=True)
    tape.backward(grads={H: wp.array(seed, dtype=float, device=device)})
    np.testing.assert_allclose(state.joint_q.grad.numpy()[1], -np.sin(0.8), atol=1.0e-5, rtol=1.0e-5)


def test_articulation_view_layout_gradients(test, device):
    """Preserve Jacobian and mass-matrix adjoints when rows use the view layout."""
    model = _build_view_layout_model(device, requires_grad=True)
    state = model.state()
    state.joint_q.assign(np.linspace(-0.4, 0.5, model.joint_coord_count, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    view = newton.selection.ArticulationView(model, "robot_*", homogeneous=False)
    ids = view.articulation_ids.numpy().ravel()
    mask = wp.array([True, False, True], dtype=bool, device=device)
    full_shape = (model.articulation_count, 6 * model.max_joints_per_articulation, model.max_dofs_per_articulation)

    def jacobian_adjoint(compact):
        shape = view.view_jacobian_shape() if compact else full_shape
        output = wp.zeros(shape, dtype=float, device=device, requires_grad=True)
        joint_s = wp.zeros(model.joint_dof_count, dtype=wp.spatial_vector, device=device, requires_grad=True)
        with wp.Tape() as tape:
            view.eval_jacobian(state, J=output, joint_S_s=joint_s, mask=mask, view_layout=compact)
        tape.backward(grads={output: wp.ones_like(output)})
        result = state.body_q.grad.numpy().copy()
        tape.zero()
        return result

    full_grad = jacobian_adjoint(False)
    view_grad = jacobian_adjoint(True)
    test.assertGreater(np.max(np.abs(full_grad)), 0.0)
    np.testing.assert_allclose(view_grad, full_grad, rtol=1.0e-6, atol=1.0e-6)

    full_j = newton.eval_jacobian(model, state).numpy()

    def mass_adjoint(compact):
        data = full_j[ids, :18, :3].copy() if compact else full_j
        J = wp.array(data, dtype=float, device=device, requires_grad=True)
        shape = (
            view.view_mass_matrix_shape()
            if compact
            else (
                model.articulation_count,
                model.max_dofs_per_articulation,
                model.max_dofs_per_articulation,
            )
        )
        H = wp.zeros(shape, dtype=float, device=device, requires_grad=True)
        with wp.Tape() as tape:
            view.eval_mass_matrix(state, H=H, J=J, mask=mask, view_layout=compact)
        tape.backward(grads={H: wp.ones_like(H)})
        result = J.grad.numpy().copy()
        tape.zero()
        return result

    full_grad = mass_adjoint(False)[ids, :18, :3]
    view_grad = mass_adjoint(True)
    test.assertGreater(np.max(np.abs(full_grad)), 0.0)
    np.testing.assert_allclose(view_grad, full_grad, rtol=1.0e-6, atol=1.0e-6)


def test_floating_base_jacobian(test, device):
    """Test Jacobian for a floating base articulation (FREE joint at root)."""
    builder = newton.ModelBuilder()

    # Base link with FREE joint (6 DOFs)
    b_base = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=2.0,
    )
    builder.add_shape_box(body=b_base, hx=0.2, hy=0.2, hz=0.2)

    j_free = builder.add_joint_free(
        child=b_base,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )

    # Child link with revolute joint (1 DOF)
    b_child = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=1.0,
    )
    builder.add_shape_box(body=b_child, hx=0.1, hy=0.1, hz=0.1)

    j_rev = builder.add_joint_revolute(
        parent=b_base,
        child=b_child,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j_free, j_rev], label="floating_robot")

    model = builder.finalize(device=device)
    state = model.state()

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    # FREE joint has 6 DOFs, revolute has 1 -> total 7 DOFs, 2 links
    test.assertEqual(model.max_dofs_per_articulation, 7)
    test.assertEqual(model.max_joints_per_articulation, 2)

    J = newton.eval_jacobian(model, state)
    test.assertEqual(J.shape, (1, 12, 7))  # 1 articulation, 2*6 rows, 7 DOFs

    J_np = J.numpy()

    # Base link (rows 0-5): should be affected by the 6 FREE DOFs (columns 0-5)
    base_block = J_np[0, 0:6, 0:6]
    test.assertNotEqual(np.abs(base_block).max(), 0.0)

    # Base link should NOT be affected by the revolute DOF (column 6)
    test.assertEqual(J_np[0, 0, 6], 0.0)
    test.assertEqual(J_np[0, 1, 6], 0.0)
    test.assertEqual(J_np[0, 2, 6], 0.0)
    test.assertEqual(J_np[0, 3, 6], 0.0)
    test.assertEqual(J_np[0, 4, 6], 0.0)
    test.assertEqual(J_np[0, 5, 6], 0.0)

    # Child link (rows 6-11): should be affected by all 7 DOFs
    child_free_block = J_np[0, 6:12, 0:6]
    test.assertNotEqual(np.abs(child_free_block).max(), 0.0)
    # Revolute DOF should give angular z velocity on the child
    test.assertNotEqual(J_np[0, 11, 6], 0.0)

    # Mass matrix should be 7x7, symmetric, and positive definite
    H = newton.eval_mass_matrix(model, state)
    test.assertEqual(H.shape, (1, 7, 7))

    H_np = H.numpy()
    H_valid = H_np[0, :7, :7]
    np.testing.assert_allclose(H_valid, H_valid.T, rtol=1e-5, atol=1e-6)

    # Check positive definiteness via Cholesky
    np.linalg.cholesky(H_valid)


def test_jacobian_matches_body_qd_com(test, device):
    """`J @ joint_qd` should match COM-referenced `state.body_qd` per link."""
    model, base, slider = _build_translated_prismatic_chain(device)
    state = model.state()

    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    q[0] = 0.55
    q[1] = 0.8
    qd[0] = 1.1
    qd[1] = -0.35

    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    J = newton.eval_jacobian(model, state).numpy()
    body_qd = state.body_qd.numpy()

    base_block = J[0, 0:6, : model.joint_dof_count]
    slider_block = J[0, 6:12, : model.joint_dof_count]
    base_twist = base_block @ qd
    slider_twist = slider_block @ qd

    np.testing.assert_allclose(base_twist, body_qd[base], atol=1.0e-5, rtol=1.0e-6)
    np.testing.assert_allclose(slider_twist, body_qd[slider], atol=1.0e-5, rtol=1.0e-6)


def test_d6_three_angular_jacobian_matches_body_qd(test, device):
    """`J @ joint_qd` should match `state.body_qd` for a D6 joint with three
    angular DOFs at a non-identity configuration.

    The FK path transports each angular axis through the rotations applied by
    the preceding angular DOFs, so the Jacobian's angular columns must use the
    same transported axes rather than the raw joint axes.
    """
    model, child = _build_d6_three_angular(device)
    state = model.state()

    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    q[:3] = [0.5, -0.4, 0.7]
    qd[:3] = [0.9, -0.6, 0.3]
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    J = newton.eval_jacobian(model, state).numpy()[0, :6, : model.joint_dof_count]
    body_qd = state.body_qd.numpy()[child]

    np.testing.assert_allclose(J @ qd, body_qd, atol=1.0e-5, rtol=1.0e-6)


def test_d6_translated_angular_jacobian_matches_body_qd(test, device):
    """`J @ joint_qd` should match `state.body_qd` for a D6 joint whose angular axes ride on its linear DOFs."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = newton.ModelBuilder.JointDofConfig.create_unlimited
    child = builder.add_link(mass=1.0)
    builder.add_shape_box(child, hx=0.2, hy=0.1, hz=0.15)
    builder.body_com[child] = wp.vec3(0.3, -0.1, 0.2)
    j = builder.add_joint_d6(
        parent=-1,
        child=child,
        linear_axes=[cfg(axis=a) for a in newton.Axis],
        angular_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y)],
        parent_xform=wp.transform((0.2, -0.4, 0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.6)),
    )
    builder.add_articulation([j])
    model = builder.finalize(device=device)
    state = model.state()
    q = np.array([0.8, -0.5, 0.3, 0.5, -0.4], dtype=np.float32)
    qd = np.array([0.2, -0.3, 0.4, 0.9, -0.6], dtype=np.float32)
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    J = newton.eval_jacobian(model, state).numpy()[0, :6, : model.joint_dof_count]
    np.testing.assert_allclose(J @ qd, state.body_qd.numpy()[child], atol=1.0e-5, rtol=1.0e-6)


def test_mass_matrix_matches_com_kinetic_energy(test, device):
    """`0.5 * qd^T H qd` should equal kinetic energy from COM twists."""
    model, base, slider = _build_translated_prismatic_chain(device)
    state = model.state()

    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    q[0] = 0.4
    q[1] = 0.6
    qd[0] = 0.9
    qd[1] = -0.25

    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    H = newton.eval_mass_matrix(model, state).numpy()[0, : model.joint_dof_count, : model.joint_dof_count]
    kinetic_from_h = 0.5 * float(qd @ H @ qd)
    kinetic_from_bodies = _kinetic_energy_from_body_twists(model, state, (base, slider))
    np.testing.assert_allclose(kinetic_from_h, kinetic_from_bodies, atol=1.0e-5, rtol=1.0e-6)


def test_floating_free_jacobian_matches_body_qd_com(test, device):
    """Floating-base Jacobian should match COM-referenced body twists."""
    model, body = _build_free_body_with_com(device)
    state = model.state()

    qd = state.joint_qd.numpy()
    qd[:] = np.array([0.35, -0.2, 0.15, 0.25, -0.4, 0.7], dtype=np.float32)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    J = newton.eval_jacobian(model, state).numpy()[0, :6, : model.joint_dof_count]
    body_qd = state.body_qd.numpy()[body]

    np.testing.assert_allclose(J @ qd, body_qd, atol=1.0e-5, rtol=1.0e-6)


def test_floating_free_mass_matrix_matches_com_kinetic_energy(test, device):
    """Floating-base mass matrix should match kinetic energy from COM twists."""
    model, body = _build_free_body_with_com(device)
    state = model.state()

    qd = state.joint_qd.numpy()
    qd[:] = np.array([0.3, -0.1, 0.2, 0.45, -0.25, 0.6], dtype=np.float32)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    H = newton.eval_mass_matrix(model, state).numpy()[0, : model.joint_dof_count, : model.joint_dof_count]
    kinetic_from_h = 0.5 * float(qd @ H @ qd)
    kinetic_from_body = _kinetic_energy_from_body_twists(model, state, (body,))
    np.testing.assert_allclose(kinetic_from_h, kinetic_from_body, atol=1.0e-5, rtol=1.0e-6)


def test_descendant_free_jacobian_matches_body_qd_com(test, device):
    """A rotated-parent descendant FREE chain should satisfy `J @ joint_qd == body_qd[child]` at the child COM."""
    model, _base, child = _build_descendant_free_with_rotated_parent(device)
    state = model.state()

    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    q[:] = np.array([0.35, -0.25, 0.45, *wp.quat_rpy(0.3, -0.2, 0.4)], dtype=np.float32)
    qd[:] = np.array([0.7, -0.15, 0.25, 0.35, -0.4, 0.5], dtype=np.float32)
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    J = newton.eval_jacobian(model, state).numpy()[0, 6:12, : model.joint_dof_count]
    body_qd = state.body_qd.numpy()[child]

    np.testing.assert_allclose(J @ qd, body_qd, atol=1.0e-5, rtol=1.0e-6)


def test_descendant_free_mass_matrix_matches_com_kinetic_energy(test, device):
    """A rotated-parent descendant FREE chain should match COM-based kinetic energy under the public body_qd contract."""
    model, _base, child = _build_descendant_free_with_rotated_parent(device)
    state = model.state()

    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    q[:] = np.array([-0.15, 0.4, 0.3, *wp.quat_rpy(-0.25, 0.15, 0.5)], dtype=np.float32)
    qd[:] = np.array([0.25, -0.45, 0.3, 0.55, -0.2, 0.35], dtype=np.float32)
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    H = newton.eval_mass_matrix(model, state).numpy()[0, : model.joint_dof_count, : model.joint_dof_count]
    kinetic_from_h = 0.5 * float(qd @ H @ qd)

    kinetic_from_body = _kinetic_energy_from_body_twists(model, state, (child,))
    np.testing.assert_allclose(kinetic_from_h, kinetic_from_body, atol=1.0e-5, rtol=1.0e-6)


def test_composite_mass_matrix_matches_jacobian_mass_matrix(test, device):
    """The composite rigid body path (no J passed) should match ``J^T M J`` on a branched tree of every joint type.

    Two calls must agree bit for bit.
    """
    builder = newton.ModelBuilder()
    inertia = wp.mat33(0.03, 0.002, -0.001, 0.002, 0.02, 0.003, -0.001, 0.003, 0.04)

    def link(i):
        return builder.add_link(mass=0.5 + 0.3 * i, com=wp.vec3(0.05 * i, -0.03, 0.02), inertia=inertia)

    def frame(i):
        return wp.transform(wp.vec3(0.1, 0.05 * i, -0.2), wp.quat_rpy(0.3 * i, -0.2, 0.1 * i))

    cfg = newton.ModelBuilder.JointDofConfig
    base = link(0)
    joints = [builder.add_joint_free(base, parent_xform=frame(1))]
    bodies = [link(i) for i in range(1, 8)]
    joints.append(builder.add_joint_revolute(base, bodies[0], axis=(0.0, 0.6, 0.8), parent_xform=frame(2)))
    joints.append(builder.add_joint_prismatic(bodies[0], bodies[1], axis=(1.0, 0.0, 0.0), parent_xform=frame(3)))
    joints.append(builder.add_joint_ball(base, bodies[2], parent_xform=frame(4), child_xform=frame(5)))
    joints.append(
        builder.add_joint_d6(
            bodies[2],
            bodies[3],
            angular_axes=[cfg(axis=(1.0, 0.0, 0.0)), cfg(axis=(0.0, 0.0, 1.0))],
            parent_xform=frame(6),
        )
    )
    joints.append(builder.add_joint_fixed(bodies[3], bodies[4], parent_xform=frame(7)))
    joints.append(builder.add_joint_free(bodies[5], parent=bodies[4], parent_xform=frame(8)))
    joints.append(builder.add_joint_revolute(bodies[2], bodies[6], axis=(0.0, 0.0, 1.0), parent_xform=frame(9)))
    builder.add_articulation(joints)
    builder.joint_armature = [0.01 * (i + 1) for i in range(builder.joint_dof_count)]
    model = builder.finalize(device=device)

    state = model.state()
    q = state.joint_q.numpy()
    q += np.linspace(-0.4, 0.5, len(q)).astype(np.float32)
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    H_composite = newton.eval_mass_matrix(model, state).numpy()
    H_again = newton.eval_mass_matrix(model, state).numpy()
    H_jacobian = newton.eval_mass_matrix(model, state, J=newton.eval_jacobian(model, state)).numpy()

    np.testing.assert_array_equal(H_composite, H_again)
    np.testing.assert_allclose(H_composite, H_jacobian, atol=1.0e-5, rtol=1.0e-5)


class TestJacobianMassMatrix(unittest.TestCase):
    pass


devices = get_test_devices()

add_function_test(
    TestJacobianMassMatrix, "test_jacobian_simple_pendulum", test_jacobian_simple_pendulum, devices=devices
)
add_function_test(
    TestJacobianMassMatrix, "test_jacobian_loop_joint_ancestry", test_jacobian_loop_joint_ancestry, devices=devices
)
add_function_test(
    TestJacobianMassMatrix,
    "test_jacobian_loop_joint_external_root",
    test_jacobian_loop_joint_external_root,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_jacobian_numerical_verification",
    test_jacobian_numerical_verification,
    devices=devices,
)
add_function_test(TestJacobianMassMatrix, "test_mass_matrix_symmetry", test_mass_matrix_symmetry, devices=devices)
add_function_test(
    TestJacobianMassMatrix, "test_mass_matrix_positive_definite", test_mass_matrix_positive_definite, devices=devices
)
add_function_test(
    TestJacobianMassMatrix,
    "test_fixed_base_simple_pendulum_mass_matrix_matches_analytical",
    test_fixed_base_simple_pendulum_mass_matrix_matches_analytical,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_floating_base_simple_pendulum_mass_matrix_matches_analytical",
    test_floating_base_simple_pendulum_mass_matrix_matches_analytical,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_jacobian_multiple_articulations",
    test_jacobian_multiple_articulations,
    devices=devices,
)
add_function_test(TestJacobianMassMatrix, "test_jacobian_with_mask", test_jacobian_with_mask, devices=devices)
add_function_test(TestJacobianMassMatrix, "test_mass_matrix_with_mask", test_mass_matrix_with_mask, devices=devices)
add_function_test(
    TestJacobianMassMatrix, "test_prismatic_joint_jacobian", test_prismatic_joint_jacobian, devices=devices
)
add_function_test(TestJacobianMassMatrix, "test_empty_model", test_empty_model, devices=devices)
add_function_test(TestJacobianMassMatrix, "test_articulation_view_api", test_articulation_view_api, devices=devices)
add_function_test(
    TestJacobianMassMatrix,
    "test_articulation_view_layout_excludes_unrelated_articulations",
    test_articulation_view_layout_excludes_unrelated_articulations,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_indexed_matrix_buffers_are_bounded",
    test_indexed_matrix_buffers_are_bounded,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_view_mass_matrix_internally_computed_jacobian_gradient",
    test_view_mass_matrix_internally_computed_jacobian_gradient,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_articulation_view_layout_gradients",
    test_articulation_view_layout_gradients,
    devices=devices,
)
add_function_test(TestJacobianMassMatrix, "test_floating_base_jacobian", test_floating_base_jacobian, devices=devices)
add_function_test(
    TestJacobianMassMatrix, "test_jacobian_matches_body_qd_com", test_jacobian_matches_body_qd_com, devices=devices
)
add_function_test(
    TestJacobianMassMatrix,
    "test_d6_three_angular_jacobian_matches_body_qd",
    test_d6_three_angular_jacobian_matches_body_qd,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_d6_translated_angular_jacobian_matches_body_qd",
    test_d6_translated_angular_jacobian_matches_body_qd,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_mass_matrix_matches_com_kinetic_energy",
    test_mass_matrix_matches_com_kinetic_energy,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_floating_free_jacobian_matches_body_qd_com",
    test_floating_free_jacobian_matches_body_qd_com,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_descendant_free_jacobian_matches_body_qd_com",
    test_descendant_free_jacobian_matches_body_qd_com,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_floating_free_mass_matrix_matches_com_kinetic_energy",
    test_floating_free_mass_matrix_matches_com_kinetic_energy,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_descendant_free_mass_matrix_matches_com_kinetic_energy",
    test_descendant_free_mass_matrix_matches_com_kinetic_energy,
    devices=devices,
)
add_function_test(
    TestJacobianMassMatrix,
    "test_composite_mass_matrix_matches_jacobian_mass_matrix",
    test_composite_mass_matrix_matches_jacobian_mass_matrix,
    devices=devices,
)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
