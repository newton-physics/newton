# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.sim.joint_mimic import eval_joint_mimic_coordinate, eval_joint_mimic_velocity
from newton._src.solvers.featherstone.kernels import reduce_mimic_forces, reduce_mimic_inertia
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _build_mimic_model(device, vectorized, *, kinematic_reference=False, small_mismatch=False):
    """Build an inconsistent scalar or vectorized mimic model."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    reference_body = builder.add_link()
    follower_body = builder.add_link()
    builder.add_shape_box(reference_body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_shape_box(follower_body, hx=0.1, hy=0.1, hz=0.1)
    if kinematic_reference:
        builder.body_flags[reference_body] = int(newton.BodyFlags.KINEMATIC)

    if vectorized:
        axis = newton.ModelBuilder.JointDofConfig.create_unlimited
        axes = [axis(newton.Axis.X), axis(newton.Axis.Y)]
        reference = builder.add_joint_d6(-1, reference_body, linear_axes=axes)
        follower = builder.add_joint_d6(-1, follower_body, linear_axes=axes)
        initial_q = [0.2, -0.1, -0.18, 0.23] if small_mismatch else [0.2, -0.1, 0.8, 0.5]
    else:
        reference = builder.add_joint_revolute(-1, reference_body, axis=newton.Axis.Z)
        follower = builder.add_joint_prismatic(-1, follower_body, axis=newton.Axis.X)
        initial_q = [0.35, -0.405] if small_mismatch else [0.35, 0.8]

    builder.add_articulation([reference, follower])
    offset = 0.1
    multiplier = -1.5
    builder.set_joint_mimic(follower, reference, coeffs=(offset, multiplier))
    builder.color()
    model = builder.finalize(device=device)
    model.joint_q.assign(np.asarray(initial_q, dtype=np.float32))
    model.joint_qd.zero_()

    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    return model, state_in, state_out, reference, follower, offset, multiplier


def _read_joint_q(model, state, generalized):
    """Return generalized positions from either reduced or maximal solver state."""
    if generalized:
        return state.joint_q.numpy()
    joint_q = wp.empty_like(model.joint_q)
    joint_qd = wp.empty_like(model.joint_qd)
    newton.eval_ik(model, state, joint_q, joint_qd)
    return joint_q.numpy()


def _assert_mimic_relation(model, joint_q, reference, follower, offset, multiplier):
    """Assert every follower coordinate satisfies its affine mimic relationship."""
    joint_q_start = model.joint_q_start.numpy()
    reference_slice = slice(joint_q_start[reference], joint_q_start[reference + 1])
    follower_slice = slice(joint_q_start[follower], joint_q_start[follower + 1])
    np.testing.assert_allclose(
        joint_q[follower_slice],
        offset + multiplier * joint_q[reference_slice],
        atol=2.0e-3,
    )


def _test_solver_mimic(test, device, solver_name):
    """Enforce scalar and vectorized mimic relationships with one solver."""
    for vectorized in (False, True):
        with test.subTest(vectorized=vectorized):
            # Keep the VBD initial pose within the local solve's convergence basin;
            # large authored inconsistencies should be resolved with eval_mimic()
            # followed by eval_fk() before simulation.
            model, state_in, state_out, reference, follower, offset, multiplier = _build_mimic_model(
                device,
                vectorized,
                small_mismatch=solver_name == "vbd",
            )
            if solver_name == "featherstone":
                solver = newton.solvers.SolverFeatherstone(model)
                generalized = True
            elif solver_name == "semi_implicit":
                if vectorized:
                    solver = newton.solvers.SolverSemiImplicit(
                        model,
                        joint_mimic_ke=1.0e4,
                        joint_mimic_kd=1.0e2,
                    )
                else:
                    solver = newton.solvers.SolverSemiImplicit(
                        model,
                        joint_mimic_ke=1.0e2,
                        joint_mimic_kd=3.0,
                    )
                generalized = False
            elif solver_name == "steel":
                solver = newton.solvers.SolverSteel(model)
                generalized = True
            elif solver_name == "vbd":
                solver = newton.solvers.SolverVBD(
                    model,
                    iterations=4,
                )
                generalized = False
            else:
                raise ValueError(f"Unknown solver {solver_name}")

            # Penalty and Baumgarte-stabilized mimics converge over many steps.
            step_count = 240 if solver_name in ("semi_implicit", "steel") else 1
            dt = 1.0 / 240.0 if solver_name in ("semi_implicit", "steel") else 1.0 / 60.0
            for _ in range(step_count):
                solver.step(state_in, state_out, None, None, dt)
                state_in, state_out = state_out, state_in
            joint_q = _read_joint_q(model, state_in, generalized)
            _assert_mimic_relation(model, joint_q, reference, follower, offset, multiplier)
            if not generalized and not vectorized:
                reference_q = float(joint_q[model.joint_q_start.numpy()[reference]])
                test.assertNotAlmostEqual(reference_q, 0.35, places=4)


def _test_featherstone_force_transfer(test, device):
    """Transfer a follower force into the Featherstone reference coordinate."""
    model, state_in, state_out, reference, follower, _, _ = _build_mimic_model(device, False)
    control = model.control()
    follower_dof = int(model.joint_qd_start.numpy()[follower])
    reference_dof = int(model.joint_qd_start.numpy()[reference])
    control.joint_f[follower_dof : follower_dof + 1].fill_(1.0)

    solver = newton.solvers.SolverFeatherstone(model)
    solver.step(state_in, state_out, control, None, 1.0 / 60.0)

    reference_velocity = float(state_out.joint_qd.numpy()[reference_dof])
    test.assertGreater(abs(reference_velocity), 1.0e-4)


def test_featherstone_mimic(test, device):
    """Enforce scalar and vectorized mimic relationships in Featherstone."""
    _test_solver_mimic(test, device, "featherstone")
    _test_featherstone_force_transfer(test, device)


def test_featherstone_mimic_reduction(test, device):
    """Match dense inertia and force reductions for interleaved articulation sizes."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for articulation, axes in enumerate(((newton.Axis.X,), (newton.Axis.X, newton.Axis.Y)) * 2):
        if articulation == 2:
            # Leave a DOF gap between articulations to guard flat row indexing.
            builder.add_joint_revolute(-1, builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3))))
        joints = []
        parent = -1
        for _ in range(3):
            link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joints.append(
                builder.add_joint_d6(
                    parent,
                    link,
                    linear_axes=[newton.ModelBuilder.JointDofConfig.create_unlimited(axis) for axis in axes],
                )
            )
            parent = link
        builder.add_articulation(joints)
        if articulation < 3:
            builder.set_joint_mimic(joints[1], joints[0], coeffs=(0.1, -0.5))
            builder.set_joint_mimic(joints[2], joints[0], coeffs=(0.0, 2.0))
    builder.joint_armature = np.linspace(0.1, 0.3, builder.joint_dof_count).tolist()
    model = builder.finalize(device=device, skip_validation_joints=True)
    state_in, state_out = model.state(), model.state()
    newton.eval_mimic(model, state_in)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    control = model.control()
    control.joint_f.assign(np.linspace(-1.0, 1.0, model.joint_dof_count, dtype=np.float32))
    solver = newton.solvers.SolverFeatherstone(model)
    # Initialize the lazily allocated buffer, then verify the next step overwrites it.
    solver.step(state_in, state_out, control, None, 1.0e-3)
    solver.joint_tau_mimic.fill_(1.0)
    solver.step(state_in, state_out, control, None, 1.0e-3)
    test.assertTrue(np.isfinite(state_out.joint_qd.numpy()).all())

    qd_start = model.joint_qd_start.numpy()
    references = model.joint_mimic_joint.numpy()
    coefficients = model.joint_mimic_coeffs.numpy()
    h, reduced_h = solver.H.numpy(), solver.H_mimic.numpy()
    tau, reduced_tau = solver.joint_tau.numpy(), solver.joint_tau_mimic.numpy()
    armature = solver.joint_armature_effective.numpy()
    h_starts = solver.articulation_H_start.numpy()
    starts = model.articulation_start.numpy()[: model.articulation_count]
    for art, (begin, end) in enumerate(zip(starts, model.articulation_end.numpy(), strict=True)):
        first, last = qd_start[begin], qd_start[end]
        count = last - first
        transform, padding = np.zeros((count, count)), np.zeros((count, count))
        for joint in range(begin, end):
            follower = references[joint] >= 0
            reference = references[joint] if follower else joint
            for axis in range(qd_start[joint + 1] - qd_start[joint]):
                row = qd_start[joint] + axis - first
                column = qd_start[reference] + axis - first
                transform[row, column] = coefficients[joint, 1] if follower else 1.0
                padding[row, row] = float(follower)
        matrix_slice = slice(h_starts[art], h_starts[art] + count * count)
        matrix = h[matrix_slice].reshape(count, count) + np.diag(armature[first:last])
        np.testing.assert_allclose(
            reduced_h[matrix_slice].reshape(count, count), transform.T @ matrix @ transform + padding, atol=1.0e-6
        )
        np.testing.assert_allclose(reduced_tau[first:last], transform.T @ tau[first:last], atol=1.0e-6)
    unassigned = np.repeat(model.joint_articulation.numpy() < 0, np.diff(qd_start))
    np.testing.assert_array_equal(reduced_tau[unassigned], 0.0)


def test_featherstone_mimic_reduction_gradients(test, device):
    """Preserve inertia, force, armature, and coefficient gradients in vectorized mimic reduction."""
    builder = newton.ModelBuilder()
    axes = [newton.ModelBuilder.JointDofConfig.create_unlimited(axis) for axis in (newton.Axis.X, newton.Axis.Y)]
    joints = [
        builder.add_joint_d6(-1, builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3))), linear_axes=axes)
        for _ in range(3)
    ]
    builder.add_articulation(joints)
    builder.set_joint_mimic(joints[1], joints[0], coeffs=(0.1, -1.5))
    # The unrelated third joint also exercises the direct-copy fast path.
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverFeatherstone(model, deterministic=wp.DeterministicMode.NOT_GUARANTEED)
    rng = np.random.default_rng(42)
    h_np = rng.standard_normal((6, 6)).astype(np.float32)
    armature_np = np.linspace(0.1, 0.6, 6, dtype=np.float32)
    seed_np = rng.standard_normal((6, 6)).astype(np.float32)
    h = wp.array(h_np.ravel(), device=device, requires_grad=True)
    armature = wp.array(armature_np, device=device, requires_grad=True)
    coeffs = wp.array(model.joint_mimic_coeffs.numpy(), dtype=wp.vec2, device=device, requires_grad=True)
    output = wp.empty(36, device=device, requires_grad=True)
    tau_np = rng.standard_normal(6).astype(np.float32)
    tau_seed = rng.standard_normal(6).astype(np.float32)
    tau = wp.array(tau_np, device=device, requires_grad=True)
    reduced_tau = wp.empty(6, device=device, requires_grad=True)
    # Probe the reduction kernels in isolation: both gathering and follower
    # padding must use the cached topology, not the model's live array.
    # Changing topology for a full solver step still requires rebuilding it.
    model.joint_mimic_joint.fill_(-1)
    with wp.Tape() as tape:
        wp.launch(
            reduce_mimic_inertia,
            dim=model.joint_dof_count,
            inputs=[
                model.joint_articulation,
                solver.articulation_H_start,
                solver.articulation_H_rows,
                solver.articulation_dof_start,
                model.joint_qd_start,
                coeffs,
                solver._mimic_source_start,
                solver._mimic_source_joint,
                solver._mimic_dof_joint,
                armature,
                h,
            ],
            outputs=[output],
            device=device,
        )
        wp.launch(
            reduce_mimic_forces,
            dim=model.joint_dof_count,
            inputs=[
                model.joint_articulation,
                model.joint_qd_start,
                coeffs,
                solver._mimic_source_start,
                solver._mimic_source_joint,
                solver._mimic_dof_joint,
                tau,
            ],
            outputs=[reduced_tau],
            device=device,
        )
    tape.backward(
        grads={output: wp.array(seed_np.ravel(), device=device), reduced_tau: wp.array(tau_seed, device=device)}
    )
    transform = np.eye(6)
    transform[2:4, 2:4] = 0.0
    transform[2:4, :2] = -1.5 * np.eye(2)
    expected_grad = transform @ seed_np @ transform.T
    np.testing.assert_allclose(h.grad.numpy().reshape(6, 6), expected_grad, atol=1.0e-6)
    np.testing.assert_allclose(armature.grad.numpy(), np.diag(expected_grad), atol=1.0e-6)
    np.testing.assert_allclose(reduced_tau.numpy(), transform.T @ tau_np, atol=1.0e-6)
    np.testing.assert_allclose(tau.grad.numpy(), transform @ tau_seed, atol=1.0e-6)
    derivative = np.zeros((6, 6))
    derivative[2:4, :2] = np.eye(2)
    matrix = h_np + np.diag(armature_np)
    padding = np.diag([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(output.numpy().reshape(6, 6), transform.T @ matrix @ transform + padding, atol=1.0e-6)
    multiplier_grad = np.sum(seed_np * (derivative.T @ matrix @ transform + transform.T @ matrix @ derivative))
    multiplier_grad += tau_seed @ derivative.T @ tau_np
    expected_coeffs = np.zeros((3, 2))
    expected_coeffs[1, 1] = multiplier_grad
    np.testing.assert_allclose(coeffs.grad.numpy(), expected_coeffs, atol=2.0e-6)


def test_semi_implicit_mimic(test, device):
    """Enforce scalar and vectorized mimic relationships in SemiImplicit."""
    _test_solver_mimic(test, device, "semi_implicit")


def test_semi_implicit_mimic_preserves_kinematic_reference(test, device):
    """Keep a prescribed kinematic reference fixed while its follower responds."""
    model, state_in, state_out, reference, follower, offset, multiplier = _build_mimic_model(
        device,
        False,
        kinematic_reference=True,
    )
    reference_body = int(model.joint_child.numpy()[reference])
    reference_pose = state_in.body_q.numpy()[reference_body].copy()
    reference_velocity = state_in.body_qd.numpy()[reference_body].copy()
    solver = newton.solvers.SolverSemiImplicit(
        model,
        joint_mimic_ke=1.0e3,
        joint_mimic_kd=1.5e2,
    )

    for _ in range(480):
        solver.step(state_in, state_out, None, None, 1.0 / 240.0)
        state_in, state_out = state_out, state_in

    np.testing.assert_allclose(state_in.body_q.numpy()[reference_body], reference_pose, atol=1.0e-7)
    np.testing.assert_allclose(state_in.body_qd.numpy()[reference_body], reference_velocity, atol=1.0e-7)
    joint_q = _read_joint_q(model, state_in, False)
    _assert_mimic_relation(model, joint_q, reference, follower, offset, multiplier)


def test_semi_implicit_mimic_validates_gains(test, device):
    """Reject negative or non-finite global mimic penalty gains."""
    model, *_ = _build_mimic_model(device, False)
    for name in ("joint_mimic_ke", "joint_mimic_kd"):
        for value in (-1.0, float("nan"), float("inf")):
            with test.subTest(name=name, value=value):
                with test.assertRaisesRegex(ValueError, f"{name} must be finite and non-negative"):
                    newton.solvers.SolverSemiImplicit(model, **{name: value})


def test_steel_mimic(test, device):
    """Enforce scalar and vectorized mimic relationships in Steel."""
    _test_solver_mimic(test, device, "steel")


def test_vbd_mimic(test, device):
    """Enforce scalar and vectorized mimic relationships in VBD."""
    _test_solver_mimic(test, device, "vbd")


def test_vbd_mimic_preserves_kinematic_reference(test, device):
    """Keep a prescribed reference pose fixed while solving its follower implicitly."""
    model, state_in, state_out, reference, follower, offset, multiplier = _build_mimic_model(
        device, False, kinematic_reference=True, small_mismatch=True
    )
    reference_body = int(model.joint_child.numpy()[reference])
    reference_pose = state_in.body_q.numpy()[reference_body].copy()
    reference_velocity = state_in.body_qd.numpy()[reference_body].copy()
    solver = newton.solvers.SolverVBD(model, iterations=5)
    for _ in range(96):
        solver.step(state_in, state_out, None, None, 1.0 / 960.0)
        state_in, state_out = state_out, state_in
    np.testing.assert_allclose(state_in.body_q.numpy()[reference_body], reference_pose, atol=1.0e-7)
    # VBD reconstructs angular velocity from poses, including float32 quaternion roundoff.
    np.testing.assert_allclose(state_in.body_qd.numpy()[reference_body], reference_velocity, atol=1.0e-5)
    _assert_mimic_relation(model, _read_joint_q(model, state_in, False), reference, follower, offset, multiplier)


def test_vbd_mimic_shared_reference(test, device):
    """Keep shared-reference mimic motion bounded and transfer momentum to every follower."""
    for joint_type in (newton.JointType.PRISMATIC, newton.JointType.REVOLUTE, newton.JointType.D6):
        for follower_count in (1, 2, 3, 5):
            with test.subTest(joint_type=joint_type, followers=follower_count):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                joints = []
                for _ in range(follower_count + 1):
                    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                    if joint_type == newton.JointType.PRISMATIC:
                        joint = builder.add_joint_prismatic(-1, body, axis=newton.Axis.Z)
                    elif joint_type == newton.JointType.REVOLUTE:
                        joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Z)
                    else:
                        axis = newton.ModelBuilder.JointDofConfig.create_unlimited
                        joint = builder.add_joint_d6(
                            -1, body, linear_axes=[axis(newton.Axis.X)], angular_axes=[axis(newton.Axis.Z)]
                        )
                    joints.append(joint)
                builder.add_articulation(joints)
                for follower in joints[1:]:
                    builder.set_joint_mimic(follower, joints[0])
                builder.color()
                model = builder.finalize(device=device)
                state_in, state_out = model.state(), model.state()
                # A small leader-only velocity excites the constraint from a consistent pose.
                dof_count = 2 if joint_type == newton.JointType.D6 else 1
                state_in.joint_qd[:dof_count].fill_(0.01)
                newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
                model.body_q.assign(state_in.body_q)
                solver = newton.solvers.SolverVBD(model, iterations=5)

                initial_energy = float(np.sum(state_in.body_qd.numpy() ** 2))
                for _ in range(96):
                    solver.step(state_in, state_out, None, None, 1.0 / 960.0)
                    state_in, state_out = state_out, state_in
                    # All bodies have unit mass and inertia, so this is twice kinetic energy.
                    energy = float(np.sum(state_in.body_qd.numpy() ** 2))
                    test.assertLessEqual(energy, initial_energy * 1.001)

                newton.eval_ik(model, state_in, state_in.joint_q, state_in.joint_qd)
                q = state_in.joint_q.numpy().reshape(-1, dof_count)
                qd = state_in.joint_qd.numpy().reshape(-1, dof_count)
                np.testing.assert_allclose(q[1:] - q[0], 0.0, atol=1.0e-6)
                np.testing.assert_allclose(qd, 0.01 / (follower_count + 1), atol=1.0e-5)

                if follower_count == 5 and joint_type == newton.JointType.PRISMATIC:
                    if device.is_cuda:
                        # Capture before modifying the model so replay must read the new relationships.
                        with wp.ScopedCapture(device=device) as capture:
                            solver.step(state_in, state_out, None, None, 1.0 / 960.0)
                            solver.step(state_out, state_in, None, None, 1.0 / 960.0)

                    # Disabled relationships must stop contributing to the body solve.
                    enabled = model.joint_enabled.numpy()
                    enabled[2:] = False
                    model.joint_enabled.assign(enabled)
                    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)

                    for remove_references in (False, True):
                        if remove_references:
                            # Re-enable the joints, then remove their mimic references instead.
                            model.joint_enabled.fill_(True)
                            solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                            references = model.joint_mimic_joint.numpy()
                            references[2:] = -1
                            model.joint_mimic_joint.assign(references)
                            solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                        for _ in range(3):
                            velocities = state_in.body_qd.numpy().copy()
                            velocities[0, 2] += 0.01
                            state_in.body_qd.assign(velocities)
                            expected = (velocities[0, 2] + velocities[1, 2]) * 0.5
                            # VBD's finite-stiffness mimic rows settle the new
                            # velocity mismatch over time, like structural rows.
                            for _ in range(48):
                                if device.is_cuda:
                                    wp.capture_launch(capture.graph)
                                else:
                                    solver.step(state_in, state_out, None, None, 1.0 / 960.0)
                                    solver.step(state_out, state_in, None, None, 1.0 / 960.0)
                            updated = state_in.body_qd.numpy()
                            np.testing.assert_allclose(updated[:2, 2], expected, atol=2.0e-5)
                            np.testing.assert_allclose(updated[2:], velocities[2:], atol=1.0e-6)


def test_vbd_mimic_shared_parent(test, device):
    """Keep mimic motion bounded when several pairs share a light parent."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent = builder.add_link(mass=0.01, inertia=wp.mat33(np.eye(3) * 0.01))
    root = builder.add_joint_prismatic(-1, parent, axis=newton.Axis.X)
    joints = [root]
    pairs = []
    for i in range(5):
        reference_body = builder.add_link(mass=1.0 + i, inertia=wp.mat33(np.eye(3)))
        follower_body = builder.add_link(mass=0.5 + i, inertia=wp.mat33(np.eye(3)))
        reference = builder.add_joint_prismatic(parent, reference_body, axis=newton.Axis.X)
        follower = builder.add_joint_prismatic(parent, follower_body, axis=newton.Axis.X)
        multiplier = 1.5 if i % 2 else -1.0
        builder.set_joint_mimic(follower, reference, coeffs=(0.0, multiplier))
        joints.extend((reference, follower))
        pairs.append((reference, follower, multiplier))
    builder.add_articulation(joints)
    builder.color()
    model = builder.finalize(device=device)
    state = model.state()
    dt = 1.0 / 960.0
    qd = model.joint_qd.numpy()
    qd[root] = 0.01
    for reference, follower, _ in pairs:
        qd[reference] = -0.01
        qd[follower] = -0.01
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    model.body_q.assign(state.body_q)
    other = model.state()
    solver = newton.solvers.SolverVBD(model, iterations=5)
    masses = model.body_mass.numpy()
    velocities = state.body_qd.numpy()[:, 0]
    energy = float(np.dot(masses, velocities**2))
    momentum = float(np.dot(masses, velocities))
    for _ in range(96):
        solver.step(state, other, None, None, dt)
        state, other = other, state
        velocities = state.body_qd.numpy()[:, 0]
        updated_energy = float(np.dot(masses, velocities**2))
        test.assertLessEqual(updated_energy, energy * 1.001 + 1.0e-12)
    test.assertAlmostEqual(float(np.dot(masses, velocities)), momentum, delta=1.0e-5)
    q = _read_joint_q(model, state, False)
    for reference, follower, multiplier in pairs:
        test.assertAlmostEqual(float(q[follower] - multiplier * q[reference]), 0.0, delta=1.0e-6)


@wp.kernel
def _eval_mimic_coordinates(
    joint: int,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_axis: wp.array[wp.vec3],
    coordinates: wp.array[float],
    velocities: wp.array[float],
):
    k = wp.tid()
    q, gradient_p, gradient_c = eval_joint_mimic_coordinate(
        joint,
        k,
        body_q,
        body_com,
        joint_type,
        joint_parent,
        joint_child,
        joint_X_p,
        joint_X_c,
        joint_qd_start,
        joint_dof_dim,
        joint_axis,
    )
    coordinates[k] = q
    velocities[k] = eval_joint_mimic_velocity(joint_parent[joint], joint_child[joint], gradient_p, gradient_c, body_qd)


def test_mimic_compound_d6_coordinate_gradients(test, device):
    """Mimic gradients of multi-angular D6 coordinates must map body velocities to eval_fk joint velocities."""
    q = np.array([0.5, -0.4, 0.7], dtype=np.float32)
    qd = np.array([0.9, -0.6, 0.3], dtype=np.float32)
    # non-XYZ axis orders, as in the nv_humanoid.xml hips
    for axes in ((newton.Axis.X, newton.Axis.Z, newton.Axis.Y), (newton.Axis.X, newton.Axis.Z)):
        with test.subTest(axis_count=len(axes)):
            n = len(axes)
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joint = builder.add_joint_d6(
                -1, body, angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in axes]
            )
            builder.add_articulation([joint])
            model = builder.finalize(device=device)
            state = model.state()
            state.joint_q.assign(q[:n])
            state.joint_qd.assign(qd[:n])
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

            coordinates = wp.zeros(n, dtype=float, device=device)
            velocities = wp.zeros(n, dtype=float, device=device)
            wp.launch(
                _eval_mimic_coordinates,
                dim=n,
                inputs=[
                    joint,
                    state.body_q,
                    state.body_qd,
                    model.body_com,
                    model.joint_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_axis,
                ],
                outputs=[coordinates, velocities],
                device=device,
            )
            np.testing.assert_allclose(coordinates.numpy(), q[:n], atol=1.0e-5)
            np.testing.assert_allclose(velocities.numpy(), qd[:n], atol=1.0e-5)


def test_mimic_linear_d6_coordinate_gradients_rotating_parent(test, device):
    """Mimic gradients of linear D6 coordinates must include the parent rotation acting on the joint offset."""
    q = np.array([0.3, 0.5, 0.8], dtype=np.float32)
    qd = np.array([2.0, 0.1, -0.2], dtype=np.float32)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent = builder.add_link(mass=1.0, com=wp.vec3(0.1, -0.2, 0.05), inertia=wp.mat33(np.eye(3)))
    child = builder.add_link(mass=1.0, com=wp.vec3(-0.05, 0.1, 0.0), inertia=wp.mat33(np.eye(3)))
    root = builder.add_joint_revolute(-1, parent, axis=newton.Axis.Z)
    joint = builder.add_joint_d6(
        parent,
        child,
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y)],
        parent_xform=wp.transform((0.2, 0.1, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([root, joint])
    model = builder.finalize(device=device)
    state = model.state()
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    coordinates = wp.zeros(2, dtype=float, device=device)
    velocities = wp.zeros(2, dtype=float, device=device)
    wp.launch(
        _eval_mimic_coordinates,
        dim=2,
        inputs=[
            joint,
            state.body_q,
            state.body_qd,
            model.body_com,
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_X_p,
            model.joint_X_c,
            model.joint_qd_start,
            model.joint_dof_dim,
            model.joint_axis,
        ],
        outputs=[coordinates, velocities],
        device=device,
    )
    np.testing.assert_allclose(coordinates.numpy(), q[1:], atol=1.0e-5)
    np.testing.assert_allclose(velocities.numpy(), qd[1:], atol=1.0e-5)


def test_eval_mimic_selection(test, device):
    """Select articulations without overwriting unselected output coordinates."""
    builder = newton.ModelBuilder()
    for _ in range(2):
        reference_body, follower_body = builder.add_link(), builder.add_link()
        reference = builder.add_joint_revolute(-1, reference_body)
        follower = builder.add_joint_revolute(reference_body, follower_body)
        builder.add_articulation([reference, follower])
        builder.set_joint_mimic(follower, reference, coeffs=(0.5, -2.0))
    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    q, qd = [1.0, 9.0, 2.0, 9.0], [3.0, 9.0, 4.0, 9.0]
    mask = wp.array([False, True], dtype=bool, device=device)
    indices = wp.array([-1, 1, 2], dtype=int, device=device)
    cases = (
        ({"mask": mask}, True),
        ({"indices": indices}, True),
        ({"mask": wp.zeros(2, dtype=bool, device=device)}, False),
        ({"indices": wp.empty(0, dtype=int, device=device)}, False),
    )
    for selection, selected in cases:
        for in_place in (False, True):
            with test.subTest(selection=selection, in_place=in_place):
                state_in.joint_q.assign(q)
                state_in.joint_qd.assign(qd)
                state_out.joint_q.fill_(-17.0)
                state_out.joint_qd.fill_(-19.0)
                result = state_in if in_place else state_out
                expected_q, expected_qd = result.joint_q.numpy().copy(), result.joint_qd.numpy().copy()
                if selected:
                    expected_q[2:] = [2.0, -3.5]
                    expected_qd[2:] = [4.0, -8.0]
                newton.eval_mimic(model, state_in, None if in_place else state_out, **selection)
                np.testing.assert_array_equal(result.joint_q.numpy(), expected_q)
                np.testing.assert_array_equal(result.joint_qd.numpy(), expected_qd)
                if not in_place:
                    np.testing.assert_array_equal(state_in.joint_q.numpy(), q)
                    np.testing.assert_array_equal(state_in.joint_qd.numpy(), qd)

    with test.assertRaisesRegex(ValueError, "both mask and indices"):
        newton.eval_mimic(model, state_in, mask=mask, indices=indices)

    if device.is_cuda:
        state_in.joint_q.assign(q)
        state_in.joint_qd.assign(qd)
        mask.zero_()
        with wp.ScopedCapture(device=device) as capture:
            newton.eval_mimic(model, state_in, mask=mask)
        mask.assign([False, True])
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(state_in.joint_q.numpy(), [1.0, 9.0, 2.0, -3.5])
        np.testing.assert_array_equal(state_in.joint_qd.numpy(), [3.0, 9.0, 4.0, -8.0])


class TestSolverMimic(unittest.TestCase):
    def test_featherstone_parallel_mimic_axes(self):
        """Allow dependent follower axes when the reduced inertia is nonsingular."""
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.JointDofConfig.create_unlimited
        parent = -1
        joints = []
        for axis in ((0, 1, 0), (-1, 0, 0)):
            child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joints.append(builder.add_joint_d6(parent, child, angular_axes=[cfg(newton.Axis.X), cfg(axis)]))
            parent = child
        builder.add_articulation(joints)
        builder.set_joint_mimic(joints[1], joints[0], coeffs=(0.0, 1.0))
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverFeatherstone(model)
        state = model.state()
        solver.step(state, model.state(), model.control(), None, 1.0e-3)
        np.testing.assert_allclose(solver.H_mimic.numpy().reshape(4, 4)[:2, :2], [[5, -2], [-2, 3]])

        # The follower supplies the missing direction until its multiplier becomes zero.
        model.joint_axis.assign([[1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]])
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        model.joint_mimic_coeffs.zero_()
        with self.assertRaisesRegex(ValueError, "parallel angular axes"):
            solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)

    def test_featherstone_mimic_requires_shared_articulation(self):
        """Reject unsafe mimic ownership before Featherstone allocates articulation matrices."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_link() for _ in range(4)]
        joints = [builder.add_joint_revolute(-1, body) for body in bodies]
        builder.add_articulation(joints[:2])
        builder.set_joint_mimic(joints[1], joints[0])
        reference, follower = joints[2:]
        builder.set_joint_mimic(follower, reference)

        def assert_rejected(follower, reference, **kwargs):
            """Finalize a model and check the constructor's ownership diagnostic."""
            # These cases deliberately leave mimic joints outside articulations.
            kwargs.setdefault("skip_validation_joints", True)
            model = builder.finalize(device="cpu", **kwargs)
            with self.assertRaisesRegex(ValueError, "same articulation") as caught:
                newton.solvers.SolverFeatherstone(model)
            self.assertIn(
                f"Follower joint {follower} belongs to articulation {builder.joint_articulation[follower]}",
                str(caught.exception),
            )
            self.assertIn(
                f"reference joint {reference} belongs to articulation {builder.joint_articulation[reference]}",
                str(caught.exception),
            )

        with self.subTest(membership="neither"):
            assert_rejected(follower, reference)
        builder.add_articulation([reference])
        with self.subTest(membership="reference"):
            assert_rejected(follower, reference)
        builder.set_joint_mimic(follower, None)
        builder.set_joint_mimic(reference, follower)
        with self.subTest(membership="follower"):
            assert_rejected(reference, follower)
        builder.set_joint_mimic(reference, None)
        builder.set_joint_mimic(follower, reference)
        builder.add_articulation([follower])
        for kwargs in ({"skip_validation_joints": True}, {"skip_all_validations": True}):
            with self.subTest(**kwargs):
                assert_rejected(follower, reference, **kwargs)

        builder.set_joint_mimic(follower, None)
        fixed_reference = builder.add_joint_fixed(-1, builder.add_link())
        fixed_follower = builder.add_joint_fixed(-1, builder.add_link())
        # Once any supported mimic activates reduction, its kernels visit all
        # metadata, including unsupported pairs supplied directly by callers.
        builder.joint_mimic_joint[fixed_follower] = fixed_reference
        with self.subTest(membership="supported_and_unsupported"):
            with self.assertWarnsRegex(UserWarning, "unsupported follower joint indices"):
                assert_rejected(fixed_follower, fixed_reference)
        builder.set_joint_mimic(joints[1], None)
        with self.subTest(membership="unsupported_only"):
            model = builder.finalize(device="cpu", skip_validation_joints=True)
            with self.assertWarnsRegex(UserWarning, "unsupported follower joint indices"):
                newton.solvers.SolverFeatherstone(model)


devices = get_test_devices()
add_function_test(TestSolverMimic, "test_eval_mimic_selection", test_eval_mimic_selection, devices=devices)
add_function_test(
    TestSolverMimic,
    "test_mimic_linear_d6_coordinate_gradients_rotating_parent",
    test_mimic_linear_d6_coordinate_gradients_rotating_parent,
    devices=devices,
)
add_function_test(TestSolverMimic, "test_featherstone_mimic", test_featherstone_mimic, devices=devices)
add_function_test(
    TestSolverMimic, "test_featherstone_mimic_reduction", test_featherstone_mimic_reduction, devices=devices
)
add_function_test(
    TestSolverMimic,
    "test_featherstone_mimic_reduction_gradients",
    test_featherstone_mimic_reduction_gradients,
    devices=devices,
)
add_function_test(TestSolverMimic, "test_semi_implicit_mimic", test_semi_implicit_mimic, devices=devices)
add_function_test(
    TestSolverMimic,
    "test_semi_implicit_mimic_preserves_kinematic_reference",
    test_semi_implicit_mimic_preserves_kinematic_reference,
    devices=devices,
)
add_function_test(
    TestSolverMimic,
    "test_semi_implicit_mimic_validates_gains",
    test_semi_implicit_mimic_validates_gains,
    devices=devices,
)
add_function_test(TestSolverMimic, "test_vbd_mimic", test_vbd_mimic, devices=devices)
add_function_test(
    TestSolverMimic,
    "test_vbd_mimic_preserves_kinematic_reference",
    test_vbd_mimic_preserves_kinematic_reference,
    devices=devices,
)
add_function_test(TestSolverMimic, "test_vbd_mimic_shared_reference", test_vbd_mimic_shared_reference, devices=devices)
add_function_test(TestSolverMimic, "test_vbd_mimic_shared_parent", test_vbd_mimic_shared_parent, devices=devices)
add_function_test(
    TestSolverMimic,
    "test_mimic_compound_d6_coordinate_gradients",
    test_mimic_compound_d6_coordinate_gradients,
    devices=devices,
)
add_function_test(TestSolverMimic, "test_steel_mimic", test_steel_mimic, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
