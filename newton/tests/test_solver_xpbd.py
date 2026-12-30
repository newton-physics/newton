# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the XPBD solver.

Includes tests for particle-particle friction using relative velocity correctly.
"""

import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.examples
from newton._src.solvers.xpbd import kernels as xpbd_kernels
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices, requires


def test_particle_particle_friction_uses_relative_velocity(test, device):
    """
    Test that particle-particle friction correctly uses relative velocity.

    This test verifies the fix for the bug where friction was computed using
    absolute velocity instead of relative velocity:
        WRONG: vt = v - n * vn        (uses absolute velocity v)
        RIGHT: vt = vrel - n * vn     (uses relative velocity vrel)

    Setup:
    - Two particles in contact (overlapping slightly)
    - Both particles moving with the same tangential velocity
    - With friction coefficient > 0

    Expected behavior:
    - Since relative tangential velocity is zero, friction should not
      affect their relative motion
    - Both particles should continue moving together at the same velocity
      (modulo normal contact forces)

    If the bug existed (using absolute velocity), the friction would
    incorrectly compute a non-zero tangential component and try to
    slow down both particles differently.
    """
    builder = newton.ModelBuilder(up_axis="Y")

    # Two particles that are slightly overlapping (in contact)
    # Positioned along X axis, both at y=0, z=0
    particle_radius = 0.5
    overlap = 0.1  # small overlap to ensure contact
    separation = 2.0 * particle_radius - overlap

    pos = [
        wp.vec3(0.0, 0.0, 0.0),
        wp.vec3(separation, 0.0, 0.0),
    ]

    # Both particles moving with the same tangential velocity (along Z axis)
    # The contact normal will be along X axis, so Z velocity is tangential
    tangential_velocity = 10.0
    vel = [
        wp.vec3(0.0, 0.0, tangential_velocity),
        wp.vec3(0.0, 0.0, tangential_velocity),
    ]

    mass = [1.0, 1.0]
    radius = [particle_radius, particle_radius]

    builder.add_particles(pos=pos, vel=vel, mass=mass, radius=radius)

    model = builder.finalize(device=device)

    # Disable gravity so we only see friction effects
    model.set_gravity((0.0, 0.0, 0.0))

    # Set particle-particle friction coefficient (XPBD particle-particle contact uses model.particle_mu)
    model.particle_mu = 1.0  # high friction
    model.particle_cohesion = 0.0

    # Use XPBD solver which uses the solve_particle_particle_contacts kernel
    solver = newton.solvers.SolverXPBD(
        model=model,
        iterations=20,
    )

    state0 = model.state()
    state1 = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    # Apply equal and opposite forces to keep the particles in sustained contact.
    # Without this, the initial overlap may be resolved in ~1 iteration and friction becomes hard to observe,
    # making the test flaky across devices/precision.
    press_force = 50.0
    assert state0.particle_f is not None
    state0.particle_f.assign(
        wp.array(
            [
                wp.vec3(wp.float32(press_force), wp.float32(0.0), wp.float32(0.0)),
                wp.vec3(wp.float32(-press_force), wp.float32(0.0), wp.float32(0.0)),
            ],
            dtype=wp.vec3,
            device=device,
        )
    )

    dt = 1.0 / 60.0
    num_steps = 60

    # Store initial relative velocity
    initial_vel = state0.particle_qd.numpy().copy()
    initial_relative_z_vel = initial_vel[0, 2] - initial_vel[1, 2]

    # Run simulation
    for _ in range(num_steps):
        collision_pipeline.collide(state0, contacts)
        control = model.control()
        solver.step(state0, state1, control, contacts, dt)
        state0, state1 = state1, state0

    # Get final velocities
    final_vel = state0.particle_qd.numpy()
    final_relative_z_vel = final_vel[0, 2] - final_vel[1, 2]

    # The key assertion: relative tangential velocity should remain near zero
    # since both particles started with the same tangential velocity
    test.assertAlmostEqual(
        initial_relative_z_vel,
        0.0,
        places=5,
        msg="Initial relative tangential velocity should be zero",
    )
    test.assertAlmostEqual(
        final_relative_z_vel,
        0.0,
        places=3,
        msg="Final relative tangential velocity should remain near zero "
        "(friction should not affect particles moving together)",
    )

    # Also verify both particles still have similar Z velocities
    # (they should move together, not be affected differently by friction)
    test.assertAlmostEqual(
        final_vel[0, 2],
        final_vel[1, 2],
        places=3,
        msg="Both particles should have the same tangential velocity after simulation",
    )


def test_distance_joint_limits(test, device):
    """Enforce distance-joint bounds from separated and coincident anchors."""

    def solve(initial_distance, min_distance, max_distance):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(
            xform=wp.transform(wp.vec3(initial_distance, 0.0, 0.0), wp.quat_identity()),
        )
        builder.add_shape_sphere(body, radius=0.1)
        joint = builder.add_joint_distance(
            -1,
            body,
            parent_xform=wp.transform(
                wp.vec3(0.0),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi * 0.5),
            ),
            min_distance=min_distance,
            max_distance=max_distance,
        )
        builder.add_articulation([joint])

        model = builder.finalize(device=device)
        state_in = model.state()
        state_out = model.state()
        solver = newton.solvers.SolverXPBD(model, iterations=10)
        solver.step(state_in, state_out, None, None, 1.0 / 60.0)
        return state_out.body_q.numpy()[body, :3]

    test.assertGreaterEqual(np.linalg.norm(solve(0.25, 1.0, -1.0)), 0.99)
    np.testing.assert_allclose(solve(0.0, 1.0, -1.0), (0.0, 1.0, 0.0), atol=0.01)
    test.assertLessEqual(np.linalg.norm(solve(2.0, -1.0, 1.0)), 1.01)


def test_ball_joint_recovers_from_large_anchor_separation(test, device):
    """Recover a ball joint from a large off-axis anchor separation."""
    capsule_radius = 0.0625
    capsule_half_height = 0.25
    capsule_half_extent = capsule_radius + capsule_half_height

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    shape_xform = wp.transform(
        wp.vec3(0.0),
        wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi),
    )

    parent = builder.add_link()
    builder.add_shape_capsule(
        parent,
        xform=shape_xform,
        radius=capsule_radius,
        half_height=capsule_half_height,
    )
    child = builder.add_link(xform=wp.transform(wp.vec3(2.0 * capsule_half_extent, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_capsule(
        child,
        xform=shape_xform,
        radius=capsule_radius,
        half_height=capsule_half_height,
    )

    root_joint = builder.add_joint_free(child=parent)
    ball_joint = builder.add_joint_ball(
        parent=parent,
        child=child,
        parent_xform=wp.transform(wp.vec3(capsule_half_extent, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-capsule_half_extent, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([root_joint, ball_joint])

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)

    body_q = state0.body_q.numpy()
    body_q[child, :3] += np.array((1.0, 1.0, 0.0), dtype=np.float32)
    state0.body_q.assign(body_q)

    solver = newton.solvers.SolverXPBD(model, iterations=2)
    solver.step(state0, state1, None, None, 1.0 / 240.0)

    body_q = state1.body_q.numpy()

    parent_anchor = wp.transform_point(
        wp.transform(*body_q[parent]),
        wp.vec3(capsule_half_extent, 0.0, 0.0),
    )
    child_anchor = wp.transform_point(
        wp.transform(*body_q[child]),
        wp.vec3(-capsule_half_extent, 0.0, 0.0),
    )
    anchor_gap = float(wp.length(child_anchor - parent_anchor))

    test.assertLess(
        anchor_gap,
        0.5,
        msg=f"Ball joint did not recover from a large anchor separation: gap={anchor_gap:.6g} m",
    )


def test_prismatic_joint_recovers_from_large_transverse_separation(test, device):
    """Recover transverse errors while retaining a valid prismatic coordinate."""
    capsule_radius = 0.0625
    capsule_half_height = 0.25

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    shape_xform = wp.transform(
        wp.vec3(0.0),
        wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi),
    )

    parent = builder.add_link()
    builder.add_shape_capsule(
        parent,
        xform=shape_xform,
        radius=capsule_radius,
        half_height=capsule_half_height,
    )
    child = builder.add_link()
    builder.add_shape_capsule(
        child,
        xform=shape_xform,
        radius=capsule_radius,
        half_height=capsule_half_height,
    )

    root_joint = builder.add_joint_free(child=parent)
    prismatic_joint = builder.add_joint_prismatic(
        parent=parent,
        child=child,
        axis=newton.Axis.X,
        limit_lower=-2.0,
        limit_upper=2.0,
    )
    builder.add_articulation([root_joint, prismatic_joint])

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)

    body_q = state0.body_q.numpy()
    body_q[child, :3] += np.array((0.5, 1.0, 1.0), dtype=np.float32)
    state0.body_q.assign(body_q)

    solver = newton.solvers.SolverXPBD(model, iterations=2)
    solver.step(state0, state1, None, None, 1.0 / 240.0)

    body_q = state1.body_q.numpy()
    relative_offset = wp.transform_point(
        wp.transform_inverse(wp.transform(*body_q[parent])),
        wp.vec3(*body_q[child, :3]),
    )
    joint_position = float(relative_offset[0])
    transverse_gap = float(np.hypot(relative_offset[1], relative_offset[2]))

    test.assertLess(
        transverse_gap,
        0.5,
        msg=f"Prismatic joint did not recover from transverse separation: gap={transverse_gap:.6g} m",
    )
    test.assertGreaterEqual(
        joint_position,
        -2.0,
        msg=f"Prismatic joint violated its lower limit: position={joint_position:.6g} m",
    )
    test.assertLessEqual(
        joint_position,
        2.0,
        msg=f"Prismatic joint violated its upper limit: position={joint_position:.6g} m",
    )


def test_prismatic_joint_retains_extension_in_parent_moment_arm(test, device):
    """Retain valid prismatic extension in the parent moment arm."""
    extension = 0.5
    transverse_error = 0.1

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent = builder.add_link()
    builder.add_shape_sphere(parent, radius=0.25)
    child = builder.add_link()
    builder.add_shape_sphere(child, radius=0.25)

    root_joint = builder.add_joint_free(child=parent)
    prismatic_joint = builder.add_joint_prismatic(
        parent=parent,
        child=child,
        axis=newton.Axis.X,
        limit_lower=-2.0,
        limit_upper=2.0,
        damping=0.0,
    )
    builder.add_articulation([root_joint, prismatic_joint])

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)

    body_q = state0.body_q.numpy()
    body_q[child, :2] += np.array((extension, transverse_error), dtype=np.float32)
    state0.body_q.assign(body_q)

    solver = newton.solvers.SolverXPBD(model, iterations=2, angular_damping=0.0)
    solver.step(state0, state1, None, None, 1.0 / 240.0)

    parent_rotation_z = abs(float(state1.body_q.numpy()[parent, 5]))
    test.assertGreater(
        parent_rotation_z,
        0.01,
        msg="Prismatic correction omitted torque from the valid joint extension",
    )


def test_revolute_joint_frame_axis_does_not_change_motion(test, device):
    """Drive the same two-link arm through joint frames with different hinge axes."""
    half_length = 0.1
    axes = {
        "X": (1.0, 0.0, 0.0),
        "-X": (-1.0, 0.0, 0.0),
        "Y": (0.0, 1.0, 0.0),
        "Z": (0.0, 0.0, 1.0),
        "oblique": (-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
    }

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for axis in axes.values():
        # every arm lies along world X and hinges about world Z
        frame = wp.quat_between_vectors(wp.vec3(*axis), wp.vec3(0.0, 0.0, 1.0))
        parent = -1
        parent_anchor = wp.vec3(0.0)
        joints = []
        for link, mass in enumerate((0.067, 1.0)):
            inertia = mass * half_length**2 / 3.0
            body = builder.add_link(
                xform=wp.transform(wp.vec3((2.0 * link + 1.0) * half_length, 0.0, 0.0)),
                mass=mass,
                inertia=wp.mat33(np.diag((0.01 * inertia, inertia, inertia))),
            )
            joints.append(
                builder.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(parent_anchor, frame),
                    child_xform=wp.transform(wp.vec3(-half_length, 0.0, 0.0), frame),
                    axis=axis,
                    target_ke=20.0,
                    target_kd=0.05,
                )
            )
            parent = body
            parent_anchor = wp.vec3(half_length, 0.0, 0.0)
        builder.add_articulation(joints)

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)
    control.joint_target_q.assign(np.tile(np.array((-0.8, 0.6), dtype=np.float32), len(axes)))

    solver = newton.solvers.SolverXPBD(model)
    body_q = []
    for step in range(100):
        solver.step(state0, state1, control, None, 0.002)
        state0, state1 = state1, state0
        if step in (0, 99):
            body_q.append(state0.body_q.numpy().reshape(len(axes), 2, 7).copy())

    for name, first_q, last_q in zip(axes, *body_q, strict=True):
        with test.subTest(axis=name):
            # the links start unrotated, so quaternion x and y hold the rotation out of the hinge plane
            test.assertLess(np.abs(first_q[:, 3:5]).max(), 1.0e-5, msg="Joint rows pushed the arm out of its plane")
            if name == "oblique":
                # the unconverged solve depends on how the frame is rolled about the hinge
                continue
            test.assertLess(np.abs(last_q[:, 3:5]).max(), 1.0e-4, msg="Arm left its hinge plane")
            np.testing.assert_allclose(last_q, body_q[1][0], atol=1.0e-4, err_msg="Arm moved unlike the X-axis arm")


def test_revolute_joint_holds_its_plane_under_load(test, device):
    """Hold a driven two-link arm in its hinge plane against gravity along the hinge axes."""
    half_length = 0.1
    mass = 0.1
    # box links with a 0.04 m square section turn most easily about their long axis
    side = 0.04
    inertia = mass * ((2.0 * half_length) ** 2 + side**2) / 12.0
    axes = {
        "X": (1.0, 0.0, 0.0),
        "-X": (-1.0, 0.0, 0.0),
        "Y": (0.0, 1.0, 0.0),
        "Z": (0.0, 0.0, 1.0),
        "oblique": (-1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
    }
    # the Z arm again with mass, inertia and gains scaled alike, so it moves the same on tiny and huge inertias
    arms = [(name, axis, 1.0) for name, axis in axes.items()]
    arms += [("tiny Z", axes["Z"], 1.0e-20), ("huge Z", axes["Z"], 1.0e20)]

    # the default gravity along world Z pulls along every hinge
    builder = newton.ModelBuilder()
    # let validation keep the tiny arm's inertias
    builder.inertia_absolute_tolerance = 1.0e-30
    for _, axis, scale in arms:
        # every arm lies along world X and hinges about world Z
        frame = wp.quat_between_vectors(wp.vec3(*axis), wp.vec3(0.0, 0.0, 1.0))
        parent = -1
        parent_anchor = wp.vec3(0.0)
        joints = []
        for link in range(2):
            body = builder.add_link(
                xform=wp.transform(wp.vec3((2.0 * link + 1.0) * half_length, 0.0, 0.0)),
                mass=scale * mass,
                inertia=wp.mat33(scale * np.diag((mass * side**2 / 6.0, inertia, inertia))),
            )
            joints.append(
                builder.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(parent_anchor, frame),
                    child_xform=wp.transform(wp.vec3(-half_length, 0.0, 0.0), frame),
                    axis=axis,
                    target_ke=scale * 20.0,
                    target_kd=scale * 0.05,
                )
            )
            parent = body
            parent_anchor = wp.vec3(half_length, 0.0, 0.0)
        builder.add_articulation(joints)

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)
    control.joint_target_q.assign(np.tile(np.array((-0.8, 0.6), dtype=np.float32), len(arms)))

    solver = newton.solvers.SolverXPBD(model)
    sag = np.zeros((len(arms), 2))
    for _ in range(100):
        solver.step(state0, state1, control, None, 0.002)
        state0, state1 = state1, state0
        body_q = state0.body_q.numpy().reshape(len(arms), 2, 7)
        qx, qy, qz, qw = (body_q[..., i] for i in range(3, 7))
        # height of each link's far end, which starts in the hinge plane z = 0
        sag = np.maximum(sag, np.abs(body_q[..., 2] + 2.0 * half_length * (qx * qz - qw * qy)))

    joint_q = wp.zeros_like(model.joint_q)
    joint_qd = wp.zeros_like(model.joint_qd)
    newton.eval_ik(model, state0, joint_q, joint_qd)
    for (name, _, _), link_sag, q in zip(arms, sag, joint_q.numpy().reshape(len(arms), 2), strict=True):
        with test.subTest(axis=name):
            test.assertLess(link_sag.max(), 0.01, msg="Arm sagged out of its hinge plane")
            np.testing.assert_allclose(q, (-0.8, 0.6), atol=0.1, err_msg="Arm did not turn to its targets")


def test_angular_rows_hold_a_slender_link(test, device):
    """Hold a slender link on welds, D6 joints and hinges, whose angular rows couple through its inertia."""
    half_length = 0.1
    mass = 0.1
    inertia = mass * (2.0 * half_length) ** 2 / 12.0
    # a link that turns easily about its long axis, which couples a joint's angular rows
    link_inertia = wp.mat33(np.diag((0.01 * inertia, inertia, inertia)))
    tip = wp.vec3(half_length, 0.0, 0.0)
    axis = newton.ModelBuilder.JointDofConfig

    builder = newton.ModelBuilder()
    # a weld whose joint frame is turned about the vertical, so its locked twist and swing rows mix
    frame = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.25 * np.pi)
    weld = builder.add_link(xform=wp.transform(tip), mass=mass, inertia=link_inertia)
    builder.add_articulation(
        [
            builder.add_joint_fixed(
                -1, weld, parent_xform=wp.transform(wp.vec3(0.0), frame), child_xform=wp.transform(-tip, frame)
            )
        ]
    )
    # D6 joints that yaw and pitch the link and lock its roll: as the third coordinate of two axes, and between
    # three axes by equal limits
    yaw = axis(axis=newton.Axis.Z, target_ke=20.0, target_kd=0.05)
    pitch = axis(axis=newton.Axis.Y, target_ke=20.0, target_kd=0.05)
    roll = axis(axis=newton.Axis.X, limit_lower=0.0, limit_upper=0.0)
    d6 = []
    for y, angular_axes in ((1.0, [yaw, pitch]), (3.0, [yaw, roll, pitch])):
        body = builder.add_link(xform=wp.transform(wp.vec3(half_length, y, 0.0)), mass=mass, inertia=link_inertia)
        builder.add_articulation(
            [
                builder.add_joint_d6(
                    -1,
                    body,
                    angular_axes=angular_axes,
                    parent_xform=wp.transform(wp.vec3(0.0, y, 0.0)),
                    child_xform=wp.transform(-tip),
                )
            ]
        )
        d6.append(body)
    # a hinge about the vertical whose link is lifted out of the hinge plane, so its drive couples with its swing rows
    lift = wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), 0.3)
    hinge = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 2.0, 0.0) + wp.quat_rotate(lift, tip), lift), mass=mass, inertia=link_inertia
    )
    # and one driven far round, whose drive corrections, made alone, spin the link out of the hinge plane
    far = builder.add_link(xform=wp.transform(wp.vec3(half_length, 4.0, 0.0)), mass=mass, inertia=link_inertia)
    for body, y, rotation in ((hinge, 2.0, wp.quat_inverse(lift)), (far, 4.0, wp.quat_identity())):
        builder.add_articulation(
            [
                builder.add_joint_revolute(
                    -1,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.0, y, 0.0)),
                    child_xform=wp.transform(-tip, rotation),
                    axis=newton.Axis.Z,
                    target_ke=20.0,
                )
            ]
        )

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)
    # two-axis D6, three-axis D6, lifted hinge, far hinge
    targets = np.array((-0.8, 0.4, -0.8, 0.0, 0.4, -0.8, 2.5), dtype=np.float32)
    control.joint_target_q.assign(targets)

    def far_end_height(body_q, body):
        return body_q[body][2] + wp.quat_rotate(wp.quat(*body_q[body][3:]), tip)[2]

    sagging = (weld, hinge, far)
    body_q = state0.body_q.numpy()
    rest = np.array([far_end_height(body_q, body) for body in sagging])
    solver = newton.solvers.SolverXPBD(model)
    sag = np.zeros(len(sagging))
    d6_roll = np.zeros(len(d6))
    for _ in range(100):
        solver.step(state0, state1, control, None, 0.002)
        state0, state1 = state1, state0
        body_q = state0.body_q.numpy()
        sag = np.maximum(sag, np.abs([far_end_height(body_q, body) for body in sagging] - rest))
        # yaw then pitch keeps the link's Y axis level: its height is the locked roll
        d6_roll = np.maximum(
            d6_roll, [abs(wp.quat_rotate(wp.quat(*body_q[body][3:]), wp.vec3(0.0, 1.0, 0.0))[2]) for body in d6]
        )

    joint_q = wp.zeros_like(model.joint_q)
    joint_qd = wp.zeros_like(model.joint_qd)
    newton.eval_ik(model, state0, joint_q, joint_qd)
    q = joint_q.numpy()
    with test.subTest(joint="fixed"):
        test.assertLess(sag[0], 0.002, msg="Weld sagged")
    for name, roll_max, coordinates in (
        ("D6 two axes", d6_roll[0], slice(0, 2)),
        ("D6 three axes", d6_roll[1], slice(2, 5)),
    ):
        with test.subTest(joint=name):
            test.assertLess(roll_max, 0.1, msg="D6 joint rolled about its locked axis")
            np.testing.assert_allclose(
                q[coordinates], targets[coordinates], atol=0.1, err_msg="D6 joint did not reach its targets"
            )
    with test.subTest(joint="lifted revolute"):
        test.assertLess(sag[1], 0.015, msg="Lifted hinge sagged out of its plane")
        np.testing.assert_allclose(q[5], targets[5], atol=0.1, err_msg="Hinge did not reach its target")
    with test.subTest(joint="far revolute"):
        test.assertLess(sag[2], 0.002, msg="Hinge driven far round left its plane")


def test_revolute_limit_lets_go_of_a_slender_link(test, device):
    """Let a hinge leave its lower limit when straightening its swing turns it into range."""
    half_length = 0.1
    mass = 0.1
    inertia = mass * (2.0 * half_length) ** 2 / 12.0
    tip = wp.vec3(half_length, 0.0, 0.0)
    # a slender link lifted out of the hinge plane, so straightening its swing also turns the hinge
    lift = wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), 0.3)
    builder = newton.ModelBuilder()
    body = builder.add_link(
        xform=wp.transform(wp.quat_rotate(lift, tip), lift),
        mass=mass,
        inertia=wp.mat33(np.diag((0.01 * inertia, inertia, inertia))),
    )
    builder.add_articulation(
        [
            builder.add_joint_revolute(
                -1,
                body,
                child_xform=wp.transform(-tip, wp.quat_inverse(lift)),
                axis=newton.Axis.Z,
                limit_lower=0.0,
                limit_upper=1.0,
            )
        ]
    )

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    # start just past the lower limit and swung about world X, which straightening turns into range
    pose = (
        wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.2)
        * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -1.0e-4)
        * lift
    )
    state0.body_q.assign(np.array([[*wp.quat_rotate(pose, tip), *pose]], dtype=np.float32))

    solver = newton.solvers.SolverXPBD(model)
    joint_q = wp.zeros_like(model.joint_q)
    joint_qd = wp.zeros_like(model.joint_qd)
    lowest = np.inf
    for _ in range(10):
        solver.step(state0, state1, None, None, 0.002)
        state0, state1 = state1, state0
        newton.eval_ik(model, state0, joint_q, joint_qd)
        lowest = np.minimum(lowest, joint_q.numpy()[0])
    test.assertGreater(lowest, 0.01, msg="Hinge stuck at its limit")


@wp.kernel
def _solve_angular_rows(
    rows: wp.mat33,
    inv_inertia: wp.mat33,
    rhs: wp.vec3,
    diag: wp.array[wp.vec3],
    limit: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
):
    tid = wp.tid()
    q = wp.quat_identity()
    # an unturned child on the world, so the rows' matrix is rows * inv_inertia * rows^T + diag
    torque[tid] = xpbd_kernels.solve_angular_rows(
        rows, rhs, diag[tid], limit[tid], True, q, q, wp.mat33(0.0), inv_inertia
    )


def test_angular_limits_let_go_only_of_rows_that_would_pull(test, device):
    """Hold two or three angular limits of one joint at once, letting go only of the limit rows that would pull."""
    # a link whose principal moments are 1 : 0.1 : 0.01, turned off the joint axes, under rows of different lengths
    turn = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 3.0, -2.0)), 0.6))
    turn = np.array(turn).reshape(3, 3)
    inv_inertia = turn @ np.diag((1.0, 10.0, 100.0)) @ turn.T
    rows = np.diag((1.0, 2.0, 1.0))
    # the first row is 0.05 rad past its upper limit and the second 0.02 rad past its lower one; the third is 0.1 rad
    # off and locked, past its upper limit, or driven so softly (target_ke = 1e-37) that its compliance term overflows
    rhs = np.array((-0.05, 0.02, -0.1))
    limits = np.array(((-1.0, 1.0, 0.0), (-1.0, 1.0, -1.0), (-1.0, 1.0, 0.0)))
    diags = np.array(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, np.inf)))
    k = rows @ inv_inertia @ rows.T
    # at 1e-30 and 1e22 times these errors the rows' energies, about rhs^2 / k, underflow and overflow float32: the pick
    # must not change
    for scale in (1.0e-30, 1.0, 1.0e22):
        torque = wp.zeros(len(limits), dtype=wp.vec3, device=device)
        wp.launch(
            _solve_angular_rows,
            dim=len(limits),
            inputs=[
                wp.mat33(*rows.flatten()),
                wp.mat33(*inv_inertia.flatten()),
                wp.vec3(*(scale * rhs)),
                wp.array(diags, dtype=wp.vec3, device=device),
                wp.array(limits, dtype=wp.vec3, device=device),
            ],
            outputs=[torque],
            device=device,
        )
        tolerance = 1.0e-4 * scale * np.abs(rhs).max()
        for limit, diag, joint_torque in zip(limits, diags, torque.numpy(), strict=True):
            with test.subTest(scale=scale, limits=int(np.abs(limit).sum()), soft_drive=bool(np.isinf(diag).any())):
                d_lambda = np.linalg.solve(rows.T, joint_torque)
                residual = k @ d_lambda - scale * rhs
                held = d_lambda != 0.0
                # a held limit row pushes, a let-go one ends within its range, and every other row is solved whatever
                # its multiplier, but the soft drive's, which drops out
                solved = held | ((limit == 0.0) & np.isfinite(diag))
                test.assertTrue(np.all(limit * d_lambda >= 0.0), msg="A limit row pulls")
                test.assertTrue(
                    np.all(limit[~held] * residual[~held] >= -tolerance), msg="A let-go limit row stays past its limit"
                )
                np.testing.assert_allclose(residual[solved], 0.0, atol=tolerance, err_msg="A row is not solved")


def test_angular_rows_stay_finite_on_ill_conditioned_inertia(test, device):
    """Keep a weld and a hinge finite on links whose principal moments of inertia differ by eight orders."""
    principal = wp.quat_to_matrix(wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, -0.5, 0.8)), 0.9))
    principal = np.array(principal).reshape(3, 3)
    # principal axes off the joint frames make the angular rows' effective mass nearly singular
    inertia = principal @ np.diag((1.0e-3, 1.0e5, 1.0e5)) @ principal.T
    builder = newton.ModelBuilder()
    # let validation keep the inertia
    builder.inertia_relative_tolerance = 0.0
    # each link starts turned 0.5 rad off its joint, which sits on the link's center of mass
    start = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.5)
    for y, add_joint in ((0.0, builder.add_joint_fixed), (1.0, builder.add_joint_revolute)):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, y, 1.0), start), mass=1.0, inertia=wp.mat33(*inertia.flatten())
        )
        builder.add_articulation([add_joint(-1, body, parent_xform=wp.transform(wp.vec3(0.0, y, 1.0)))])

    model = builder.finalize(device=device)
    state0 = model.state()
    state1 = model.state()
    solver = newton.solvers.SolverXPBD(model)
    for _ in range(30):
        solver.step(state0, state1, None, None, 0.002)
        state0, state1 = state1, state0
    test.assertTrue(np.all(np.isfinite(state0.body_q.numpy())), msg="Link pose blew up")
    # both links settle, each turning about the one axis its inertia lets it
    test.assertLess(np.abs(state0.body_qd.numpy()).max(), 1.0, msg="Link kept spinning")


def test_angular_rows_stay_finite_under_huge_damping(test, device):
    """Damp a D6 and a revolute drive whose damping term is near the top of float32's range."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    # target_ke = 1 and target_kd = 2e38: the damping term, compliance * damping * rate, is about 2e38
    drive = {"target_ke": 1.0, "target_kd": 2.0e38}
    for y in (0.0, 1.0):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, y, 1.0)), mass=10.0, inertia=wp.mat33(*(10.0 * np.eye(3)).flatten())
        )
        parent_xform = wp.transform(wp.vec3(0.0, y, 1.0))
        if y == 0.0:
            axes = [newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z, **drive)]
            axes.append(newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y))
            joint = builder.add_joint_d6(-1, body, angular_axes=axes, parent_xform=parent_xform)
        else:
            joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Z, parent_xform=parent_xform, **drive)
        builder.add_articulation([joint])

    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model)
    # at a 2 s step dt times the damping term overflows float32, and at 0.1 us dt over it underflows
    for dt in (2.0, 1.0e-7):
        state0 = model.state()
        state1 = model.state()
        # both links spin 1 rad/s about their drive axis
        state0.body_qd.assign(np.tile((0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (2, 1)))
        solver.step(state0, state1, None, None, dt)
        body_qd = state1.body_qd.numpy()
        with test.subTest(dt=dt):
            test.assertTrue(np.all(np.isfinite(body_qd)), msg="Link velocity blew up")
            # the damping takes effect: both links slow down
            test.assertTrue(np.all(np.abs(body_qd[:, 5]) < 1.0), msg="Damping did not take effect")


def test_hinge_angles_beyond_pi(test, device):
    """Measure hinge angles within the limit range instead of within (-pi, pi]."""
    # name: (joint type, axis, limits, initial angle, initial speed, drive target or None,
    #        range of the final angle, or travel of a driven hinge)
    y = (0.0, 1.0, 0.0)
    oblique = (1.0, 1.0, 0.0)
    unlimited = (-newton.MAXVAL, newton.MAXVAL)
    hinges = {
        # turning past pi into a limit beyond pi used to read as a 2 pi lower-limit violation and blow up
        "spun into limit": ("revolute", y, (-0.5, 3.4), 2.5, 3.0, None, (np.pi, 3.42)),
        "oblique axis spun into limit": ("revolute", oblique, (-0.5, 3.4), 2.5, 3.0, None, (np.pi, 3.42)),
        "d6 spun into limit": ("d6", (0.0, 0.0, 1.0), (-0.5, 3.4), 2.5, 3.0, None, (np.pi, 3.42)),
        "resting beyond pi": ("revolute", y, (-0.227, 3.421), 3.3, 0.0, None, (3.299, 3.301)),
        "oblique axis at rest": ("revolute", oblique, (-0.5, 1.5), 0.0, 0.0, None, (-0.001, 0.001)),
        "one-sided limit": ("revolute", y, (-1.0, newton.MAXVAL), -0.5, -3.0, None, (-1.02, -0.5)),
        # an unlimited drive turns the short way through pi, not 2 pi - 0.28 rad the other way
        "unlimited drive": ("revolute", y, unlimited, 3.0, 0.0, -3.0, 0.283),
        # limits wider than 2 pi: the drive keeps to the range, through zero, and no allowed angle reads as a violation
        "drive within +-185 deg": ("revolute", y, (-3.229, 3.229), -2.0, 0.0, 3.0, 5.0),
    }

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for joint_type, axis, (lower, upper), q0, qd0, target, _ in hinges.values():
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
        drive = {"target_ke": 100.0, "target_kd": 5.0, "target_q": target} if target is not None else {}
        if joint_type == "d6":
            dof = newton.ModelBuilder.JointDofConfig(axis=axis, limit_lower=lower, limit_upper=upper, **drive)
            joint = builder.add_joint_d6(-1, body, angular_axes=[dof])
        else:
            joint = builder.add_joint_revolute(-1, body, axis=axis, limit_lower=lower, limit_upper=upper, **drive)
        builder.add_articulation([joint])
        builder.joint_q[builder.joint_q_start[joint]] = q0
        builder.joint_qd[builder.joint_qd_start[joint]] = qd0
        joints.append(joint)

    model = builder.finalize(device=device)
    q_index = model.joint_q_start.numpy()[joints]
    state0, state1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)
    joint_q = wp.zeros_like(model.joint_q)
    joint_qd = wp.zeros_like(model.joint_qd)

    solver = newton.solvers.SolverXPBD(model, iterations=4, joint_linear_relaxation=0.4, joint_angular_relaxation=0.4)
    angles = []
    peak_speed = np.zeros(len(hinges))
    for step in range(400):
        solver.step(state0, state1, control, None, 1.25e-3)
        state0, state1 = state1, state0
        if step % 10 == 9:
            newton.eval_ik(model, state0, joint_q, joint_qd)
            angles.append(joint_q.numpy()[q_index])
            peak_speed = np.maximum(peak_speed, np.linalg.norm(state0.body_qd.numpy()[:, 3:], axis=1))
    angles = np.array(angles)

    for i, (name, (_, _, _, q0, qd0, target, expected)) in enumerate(hinges.items()):
        with test.subTest(hinge=name):
            if target is None:
                test.assertLessEqual(peak_speed[i], abs(qd0) * 1.01 + 1.0e-3, msg="Joint gained energy")
                test.assertGreaterEqual(angles[-1, i], expected[0])
                test.assertLessEqual(angles[-1, i], expected[1])
            else:
                travel = np.unwrap(np.concatenate(([q0], angles[:, i])))[1:] - q0
                test.assertGreater(travel.min(), -0.05, msg="Drive turned the wrong way")
                test.assertLess(travel.max(), expected + 0.3, msg="Drive overshot")
                test.assertAlmostEqual(travel[-1], expected, delta=0.05)

    # the same orientations on the other quaternion branch must report the same angles for limited joints
    limited = [i for i, hinge in enumerate(hinges.values()) if hinge[2][1] - hinge[2][0] < 2.0 * np.pi]
    body_q = state0.body_q.numpy()
    body_q[:, 3:] *= -1.0
    state0.body_q.assign(body_q)
    newton.eval_ik(model, state0, joint_q, joint_qd)
    np.testing.assert_allclose(joint_q.numpy()[q_index][limited], angles[-1, limited], atol=1.0e-4)


def test_optional_control_and_contacts(test, device):
    """Test that XPBD accepts omitted control and contact data.

    The ground-plane shape catches attempts to access a missing contact buffer,
    while the falling particle verifies that non-contact integration still runs.
    """
    builder = newton.ModelBuilder(up_axis="Y")
    builder.add_particle(pos=(0.0, 1.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.1)
    builder.add_ground_plane()

    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model)
    state_in = model.state()
    state_out = model.state()

    solver.step(state_in, state_out, control=None, contacts=None, dt=1.0 / 60.0)

    test.assertLess(float(state_out.particle_q.numpy()[0, 1]), 1.0)


def test_elastic_spring_compliance_is_iteration_independent(test, device):
    """Preserve analytical spring compliance and its gradient across iterations."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0, radius=0.0)
    builder.add_particle(pos=(1.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
    builder.add_spring(0, 1, ke=10.0, kd=0.0, control=0.0)

    model = builder.finalize(device=device, requires_grad=True)
    solver = newton.solvers.SolverXPBD(model, iterations=4)

    # Both buffer-lifetime paths must preserve x = 1 + 1 / (1 + ke * dt**2).
    for requires_grad in (False, True):
        with test.subTest(requires_grad=requires_grad):
            state_in = model.state(requires_grad=requires_grad)
            state_out = model.state(requires_grad=requires_grad)
            state_in.particle_q.assign([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
            if requires_grad:
                with mock.patch.object(wp.config, "verify_autograd_array_access", True):
                    with wp.Tape() as tape:
                        solver.step(state_in, state_out, control=None, contacts=None, dt=0.1)
                    output_grad = wp.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], dtype=wp.vec3, device=device)
                    tape.backward(grads={state_out.particle_q: output_grad})
                test.assertAlmostEqual(float(model.spring_stiffness.grad.numpy()[0]), -1.0 / 121.0, places=5)
            else:
                solver.step(state_in, state_out, control=None, contacts=None, dt=0.1)
            test.assertAlmostEqual(float(state_out.particle_q.numpy()[1, 0]), 21.0 / 11.0, places=5)


def test_elastic_bending_compliance_is_iteration_independent(test, device):
    """Verify converged bending constraints preserve finite compliance."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for position, mass in (
        ((0.0, 1.0, 0.0), 0.0),
        ((0.0, -1.0, 0.0), 1.0),
        ((0.0, 0.0, 0.0), 0.0),
        ((1.0, 0.0, 0.0), 0.0),
    ):
        builder.add_particle(pos=wp.vec3(*position), vel=wp.vec3(0.0), mass=mass, radius=0.0)
    builder.add_edge(0, 1, 2, 3, edge_ke=10.0, edge_kd=0.0)

    model = builder.finalize(device=device)
    state_in = model.state()
    state_out = model.state()
    solver = newton.solvers.SolverXPBD(model)

    def solve(iterations: int) -> float:
        state_in.particle_q.assign([(0.0, 1.0, 0.0), (0.0, -1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
        state_in.particle_qd.zero_()
        solver.iterations = iterations
        solver.step(state_in, state_out, control=None, contacts=None, dt=0.1)
        return float(state_out.particle_q.numpy()[1, 2])

    four_iterations = solve(iterations=4)
    eight_iterations = solve(iterations=8)

    for value in (four_iterations, eight_iterations):
        test.assertGreater(value, 0.0)
        test.assertLess(value, 1.0)
    test.assertAlmostEqual(
        eight_iterations,
        four_iterations,
        places=5,
        msg="Converged nonlinear iterations must not make a compliant bending edge artificially rigid.",
    )


def test_particle_particle_friction_with_relative_motion(test, device):
    """
    Test that friction DOES affect particles with different tangential velocities.

    This is the complementary test - when particles have different tangential
    velocities, friction should work to equalize them.

    Notes on test design:
    - Particle-particle friction in XPBD is applied during constraint projection while particles are in contact.
      If particles are not kept in sustained contact, you may only get a single contact correction and the
      effect of friction can be near-zero and noisy.
    - To make this robust, we apply equal-and-opposite forces along the contact normal so the particles stay
      pressed together while sliding tangentially, and we compare against a mu=0 baseline.
    """
    # Keep this test to a single time step with guaranteed initial penetration.
    # XPBD's particle-particle friction term is limited by the *incremental* normal correction (penetration error),
    # so once the overlap is resolved to touching, friction can become effectively zero. A long multi-step
    # "relative velocity must decrease" assertion is therefore inherently flaky.

    particle_radius = 0.5
    overlap = 0.1
    separation = 2.0 * particle_radius - overlap

    dt = 1.0 / 30.0  # larger dt to make frictional slip correction clearly measurable

    def run(mu: float) -> float:
        builder = newton.ModelBuilder(up_axis="Y")

        pos = [
            wp.vec3(0.0, 0.0, 0.0),
            wp.vec3(separation, 0.0, 0.0),
        ]

        # Different tangential velocities along Z (tangent to the X-axis contact normal).
        vel = [
            wp.vec3(0.0, 0.0, 10.0),
            wp.vec3(0.0, 0.0, 0.0),
        ]

        mass = [1.0, 1.0]
        radius = [particle_radius, particle_radius]

        builder.add_particles(pos=pos, vel=vel, mass=mass, radius=radius)

        model = builder.finalize(device=device)
        model.set_gravity((0.0, 0.0, 0.0))
        model.particle_mu = mu
        model.particle_cohesion = 0.0

        solver = newton.solvers.SolverXPBD(model=model, iterations=30)

        state0 = model.state()
        state1 = model.state()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()

        # One step: measure tangential slip (relative z displacement).
        collision_pipeline.collide(state0, contacts)
        control = model.control()
        solver.step(state0, state1, control, contacts, dt)

        q1 = state1.particle_q.numpy()
        return float(abs(q1[0, 2] - q1[1, 2]))

    slip_no_friction = run(mu=0.0)
    slip_with_friction = run(mu=1.0)

    # With mu=0, slip should be close to v_rel * dt (~10 * dt).
    test.assertGreater(
        slip_no_friction,
        0.2,
        msg="With mu=0, relative tangential slip over one step should be significant",
    )
    test.assertLess(
        slip_with_friction,
        slip_no_friction * 0.95,
        msg="With mu>0, particle-particle friction should reduce tangential slip over one step vs mu=0 baseline",
    )


def test_xpbd_particle_particle_contact_nan_guard(test, device):
    builder = newton.ModelBuilder(up_axis="Y")

    particle_radius = 0.5
    builder.add_particles(
        pos=[wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)],
        vel=[wp.vec3(0.0), wp.vec3(0.0)],
        mass=[1.0, 1.0],
        radius=[particle_radius, particle_radius],
    )

    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))
    model.particle_mu = 1.0
    model.particle_cohesion = 0.0

    solver = newton.solvers.SolverXPBD(model=model, iterations=1)
    state0 = model.state()
    state1 = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    solver.step(state0, state1, model.control(), contacts, 1.0 / 60.0)

    test.assertTrue(
        np.all(np.isfinite(state1.particle_q.numpy())),
        msg="Exact-overlap particle contact must not write non-finite particle positions.",
    )
    test.assertTrue(
        np.all(np.isfinite(state1.particle_qd.numpy())),
        msg="Exact-overlap particle contact must not write non-finite particle velocities.",
    )


def test_xpbd_particle_particle_tiny_separation_contact_remains_active(test, device):
    builder = newton.ModelBuilder(up_axis="Y")

    particle_radius = 0.5
    separation = 5.0e-9
    builder.add_particles(
        pos=[wp.vec3(0.0, 0.0, 0.0), wp.vec3(separation, 0.0, 0.0)],
        vel=[wp.vec3(0.0), wp.vec3(0.0)],
        mass=[1.0, 1.0],
        radius=[particle_radius, particle_radius],
    )

    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))
    model.particle_mu = 1.0
    model.particle_cohesion = 0.0

    solver = newton.solvers.SolverXPBD(model=model, iterations=1)
    state0 = model.state()
    state1 = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    solver.step(state0, state1, model.control(), contacts, 1.0 / 60.0)

    particle_q = state1.particle_q.numpy()
    final_separation = float(np.linalg.norm(particle_q[1] - particle_q[0]))

    test.assertTrue(
        np.all(np.isfinite(particle_q)),
        msg="Tiny nonzero-separation particle contact must not write non-finite particle positions.",
    )
    test.assertTrue(
        np.all(np.isfinite(state1.particle_qd.numpy())),
        msg="Tiny nonzero-separation particle contact must not write non-finite particle velocities.",
    )
    test.assertGreater(
        final_separation,
        0.1,
        msg="Tiny but nonzero particle separation has a valid normal and should keep the contact active.",
    )


def test_particle_shape_restitution_correct_particle(test, device):
    """
    Regression test for the bug where apply_particle_shape_restitution wrote
    restitution velocity to particle_v_out[tid] (contact index) instead of
    particle_v_out[particle_index].

    Setup:
    - Particle 0 ("decoy"): high above the ground (y=10), zero velocity, no contact.
    - Particle 1 ("bouncer"): at the ground surface with downward velocity, will contact.
    - The first contact has tid=0 but contact_particle[0] = 1.
    - With the old bug, restitution dv was written to particle 0 (the decoy).
    - After fix, restitution dv is written to particle 1 (the bouncer).

    Assert: particle 1's y-velocity should be positive (bouncing up) and
    particle 0's y-velocity should remain near zero.
    """
    builder = newton.ModelBuilder(up_axis="Y")

    particle_radius = 0.1

    # Particle 0: decoy, far above the ground — should never contact
    builder.add_particle(pos=(0.0, 10.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=particle_radius)

    # Particle 1: at ground level with downward velocity — will contact
    builder.add_particle(pos=(0.0, particle_radius, 0.0), vel=(0.0, -5.0, 0.0), mass=1.0, radius=particle_radius)

    # Add a ground plane so particle 1 can bounce
    builder.add_ground_plane()

    model = builder.finalize(device=device)

    # Disable gravity so decoy particle stays at rest
    model.set_gravity((0.0, 0.0, 0.0))

    # Enable restitution
    model.soft_contact_restitution = 1.0

    solver = newton.solvers.SolverXPBD(
        model=model,
        iterations=10,
        enable_restitution=True,
    )

    state0 = model.state()
    state1 = model.state()

    dt = 1.0 / 60.0

    # Run a single step — enough for the contact + restitution pass
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state0, contacts)
    control = model.control()
    solver.step(state0, state1, control, contacts, dt)

    vel = state1.particle_qd.numpy()

    # Particle 0 (decoy, no contact): y-velocity should be ~0
    test.assertAlmostEqual(
        float(vel[0, 1]),
        0.0,
        places=2,
        msg="Decoy particle (no contact) should have zero y-velocity; restitution was incorrectly applied to it",
    )

    # Particle 1 (bouncer): y-velocity should be positive (bouncing up)
    test.assertGreater(
        float(vel[1, 1]),
        0.0,
        msg="Bouncing particle should have positive y-velocity after restitution",
    )


def test_particle_shape_restitution_accounts_for_body_velocity(test, device):
    """
    Regression test for the bug where apply_particle_shape_restitution
    did not account for the rigid body velocity at the contact point when
    computing relative velocity for restitution (#1273).

    Setup:
    - A rigid box moving upward at 5 m/s.
    - A stationary particle sitting just above the top face of the box.
    - Restitution = 1.0, gravity disabled.

    Without the fix, the kernel computes relative velocity from the
    particle velocity alone (ignoring the approaching body), so the
    approaching normal velocity appears zero and no restitution impulse
    is applied — the particle stays nearly at rest.

    With the fix, the kernel correctly subtracts the body velocity at
    the contact point, detects the closing velocity, and applies a
    restitution impulse that launches the particle upward.
    """
    builder = newton.ModelBuilder(up_axis="Y")

    # Add a dynamic rigid box centered at origin
    body_id = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_shape_box(body=body_id, hx=1.0, hy=0.5, hz=1.0)

    # Add a stationary particle just above the box's top face (y=0.5)
    particle_radius = 0.1
    builder.add_particle(
        pos=(0.0, 0.5 + particle_radius, 0.0),
        vel=(0.0, 0.0, 0.0),
        mass=1.0,
        radius=particle_radius,
    )

    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))
    model.soft_contact_restitution = 1.0

    solver = newton.solvers.SolverXPBD(
        model=model,
        iterations=10,
        enable_restitution=True,
    )

    state0 = model.state()
    state1 = model.state()

    # Give the rigid body an upward velocity so it approaches the particle
    body_vel = np.array([[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    state0.body_qd.assign(wp.array(body_vel, dtype=wp.spatial_vector, device=device))

    dt = 1.0 / 60.0
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state0, contacts)
    control = model.control()
    solver.step(state0, state1, control, contacts, dt)

    vel = state1.particle_qd.numpy()

    # Without the fix, the position solver alone gives the particle ~5 m/s.
    # With the fix, restitution adds another ~5 m/s on top (elastic bounce
    # against a body moving at 5 m/s), yielding ~10 m/s total.
    test.assertGreater(
        float(vel[0, 1]),
        7.0,
        msg=f"Particle should receive restitution impulse from the moving body (expected ~10 m/s, got {float(vel[0, 1]):.2f})",
    )


def test_particle_shape_restitution_does_not_launch_resting_particle(test, device):
    """Ignore gravity-scale closing velocity for a particle already resting on a shape."""
    radius = 0.1
    builder = newton.ModelBuilder(up_axis="Y")
    builder.add_particle(
        pos=(0.0, radius, 0.0),
        vel=(0.0, 0.0, 0.0),
        mass=1.0,
        radius=radius,
    )
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    model.soft_contact_restitution = 1.0
    solver = newton.solvers.SolverXPBD(model, iterations=10, enable_restitution=True)
    state_in = model.state()
    state_out = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    state_in.clear_forces()
    collision_pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, 1.0 / 60.0)

    vy = float(state_out.particle_qd.numpy()[0, 1])
    test.assertAlmostEqual(vy, 0.0, delta=1.0e-6)


def test_slow_body_velocities_are_preserved(test, device):
    """Keep slow free and jointed rigid-body velocities instead of zeroing them.

    Without gravity, contacts, or drives, a free body and a hinge spinning about
    an axis through its center of mass must keep their initial velocities.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    free_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(free_body, hx=0.2, hy=0.1, hz=0.05)
    hinge_body = builder.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_box(hinge_body, hx=0.2, hy=0.1, hz=0.05)
    hinge = builder.add_joint_revolute(
        parent=-1,
        child=hinge_body,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()),
    )
    builder.add_articulation([hinge])
    model = builder.finalize(device=device)

    # Speeds below 1e-4 m/s and 1e-4 rad/s, e.g. slow drift in zero gravity.
    speed = 5.0e-5
    qd = np.zeros((model.body_count, 6), dtype=np.float32)
    qd[free_body] = (speed, 0.0, 0.0, 0.0, 0.0, speed)
    qd[hinge_body] = (0.0, 0.0, 0.0, 0.0, 0.0, speed)

    state_0 = model.state()
    state_1 = model.state()
    state_0.body_qd.assign(qd)
    solver = newton.solvers.SolverXPBD(model, angular_damping=0.0)

    for _ in range(10):
        state_0.clear_forces()
        solver.step(state_0, state_1, None, None, 1.0e-2)
        state_0, state_1 = state_1, state_0

    body_qd = state_0.body_qd.numpy()
    np.testing.assert_allclose(body_qd[free_body], qd[free_body], rtol=0.0, atol=1.0e-3 * speed)
    # joint frames turned onto the hinge axis round by a few 1e-8 rad per step on CUDA
    np.testing.assert_allclose(body_qd[hinge_body], qd[hinge_body], rtol=0.0, atol=0.2 * speed)


def test_restitution_flag_does_not_change_body_integration(test, device):
    """Keep rigid-body integration independent of the restitution flag."""
    builder = newton.ModelBuilder(gravity=(0.0, -10.0, 0.0), up_axis=newton.Axis.Y)
    link = builder.add_link()
    cfg = newton.ModelBuilder.ShapeConfig(restitution=1.0)
    builder.add_shape_sphere(link, radius=0.01, cfg=cfg)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=newton.Axis.Z,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([joint])
    model = builder.finalize(device=device)

    q = model.joint_q.numpy()
    q[model.joint_q_start.numpy()[0]] = 0.05
    model.joint_q.assign(q)

    states_disabled = [model.state(), model.state()]
    states_enabled = [model.state(), model.state()]
    for state in (states_disabled[0], states_enabled[0]):
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    solver_disabled = newton.solvers.SolverXPBD(model, enable_restitution=False)
    solver_enabled = newton.solvers.SolverXPBD(model, enable_restitution=True)

    for _ in range(200):
        states_disabled[0].clear_forces()
        states_enabled[0].clear_forces()
        solver_disabled.step(states_disabled[0], states_disabled[1], None, None, 1.0e-3)
        solver_enabled.step(states_enabled[0], states_enabled[1], None, None, 1.0e-3)
        states_disabled.reverse()
        states_enabled.reverse()

    np.testing.assert_array_equal(states_enabled[0].body_q.numpy(), states_disabled[0].body_q.numpy())
    np.testing.assert_array_equal(states_enabled[0].body_qd.numpy(), states_disabled[0].body_qd.numpy())


def test_rigid_restitution_uses_integrated_velocity(test, device):
    """Use velocity after external forces are integrated for rigid restitution."""
    radius = 0.05
    cfg = newton.ModelBuilder.ShapeConfig(restitution=1.0, mu=0.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius, cfg=cfg)
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(ValueError, "rigid_contact_restitution_iterations must be at least 1"):
        newton.solvers.SolverXPBD(model, rigid_contact_restitution_iterations=0, enable_restitution=True)
    solver = newton.solvers.SolverXPBD(model, enable_restitution=True)

    state_in = model.state()
    state_out = model.state()
    mass = float(model.body_mass.numpy()[body])
    body_f = np.zeros((model.body_count, 6), dtype=np.float32)
    body_f[body, 2] = -10.0 * mass
    state_in.body_f.assign(wp.array(body_f, dtype=wp.spatial_vector, device=device))

    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, 1.0 / 60.0)

    vz = float(state_out.body_qd.numpy()[body, 2])
    test.assertGreater(vz, 0.1, f"Restitution should reflect the force-integrated impact velocity, got {vz:.4f} m/s")


def test_rigid_restitution_can_be_enabled_after_construction(test, device):
    """Honor the public restitution flag when it is enabled after construction."""
    radius = 0.05
    cfg = newton.ModelBuilder.ShapeConfig(restitution=1.0, mu=0.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius, cfg=cfg)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, enable_restitution=False)
    solver.enable_restitution = True

    state_in = model.state()
    state_out = model.state()
    mass = float(model.body_mass.numpy()[body])
    body_f = np.zeros((model.body_count, 6), dtype=np.float32)
    body_f[body, 2] = -10.0 * mass
    state_in.body_f.assign(wp.array(body_f, dtype=wp.spatial_vector, device=device))

    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, 1.0 / 60.0)

    vz = float(state_out.body_qd.numpy()[body, 2])
    test.assertGreater(vz, 0.1, f"Restitution enabled after construction should reflect the impact, got {vz:.4f} m/s")


def test_rigid_restitution_zero_settles(test, device):
    """Settle an inelastic sphere while rebounding an elastic sphere."""
    radius = 0.05
    drop_z = 0.3
    fps, substeps = 60, 16
    dt = 1.0 / fps / substeps
    n_frames = 25

    def simulate(restitution):
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.restitution = restitution
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, drop_z), wp.quat_identity()))
        cfg = newton.ModelBuilder.ShapeConfig(density=500.0, restitution=restitution, mu=0.0)
        builder.add_shape_sphere(body=body, radius=radius, cfg=cfg)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, enable_restitution=True)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        zs = []
        for _ in range(n_frames):
            for _ in range(substeps):
                state_0.clear_forces()
                collision_pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0
            zs.append(float(state_0.body_q.numpy()[0][2]))
        return zs

    zs_inelastic = simulate(restitution=0.0)
    zs_elastic = simulate(restitution=1.0)

    # Inelastic run anchors contact_frame; min(post_impact) finds the true bottom
    # since the frame sample may catch the sphere mid-descent at 2*radius.
    contact_frame = next((i for i, z in enumerate(zs_inelastic) if z < 2.0 * radius), None)
    test.assertIsNotNone(contact_frame, "Sphere never reached the ground in the simulation.")

    post_impact_inelastic = zs_inelastic[contact_frame:]
    post_impact_elastic = zs_elastic[contact_frame:]

    # restitution=0.0: sphere must not rise above its post-impact minimum.
    z_min_inelastic = min(post_impact_inelastic)
    z_min_idx = post_impact_inelastic.index(z_min_inelastic)
    bounced_up = any(z > z_min_inelastic + 0.001 for z in post_impact_inelastic[z_min_idx + 1 :])
    test.assertFalse(
        bounced_up,
        msg=(
            f"With restitution=0.0, sphere should not rise above its impact minimum "
            f"(z_min={z_min_inelastic:.4f} m). Post-impact z values: {post_impact_inelastic}."
        ),
    )

    # restitution=1.0: sphere must rise above its post-impact minimum.
    z_min_elastic = min(post_impact_elastic)
    z_min_idx_elastic = post_impact_elastic.index(z_min_elastic)
    did_bounce = any(z > z_min_elastic + 0.005 for z in post_impact_elastic[z_min_idx_elastic + 1 :])
    test.assertTrue(
        did_bounce,
        msg=(
            f"With restitution=1.0, sphere should bounce back up after impact minimum "
            f"(z_min={z_min_elastic:.4f} m). Post-impact z values: {post_impact_elastic}."
        ),
    )

    # Elastic peak must be meaningfully higher than inelastic.
    peak_inelastic = max(post_impact_inelastic)
    peak_elastic = max(post_impact_elastic)
    test.assertGreater(
        peak_elastic,
        peak_inelastic + 0.02,
        msg=(
            f"Elastic peak ({peak_elastic:.4f} m) should be > inelastic peak ({peak_inelastic:.4f} m) by at least 2 cm."
        ),
    )


def test_rigid_restitution_preserves_separating_velocity(test, device):
    """Preserve an existing separating velocity for a zero-restitution contact."""
    radius = 0.1
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(restitution=0.0, mu=0.0)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius - 0.01), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius, cfg=cfg)
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=10, enable_restitution=True)
    state_in = model.state()
    state_out = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    qd = state_in.body_qd.numpy()
    qd[body, 2] = 1.0
    state_in.body_qd.assign(qd)

    state_in.clear_forces()
    collision_pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, 1.0e-3)

    vz = float(state_out.body_qd.numpy()[body, 2])
    test.assertAlmostEqual(vz, 1.0, delta=1.0e-4)


def test_rigid_restitution_elastic_no_explosion(test, device):
    """Rebound an elastic cylinder without gaining energy."""
    hz = 0.05
    drop_z = 0.3

    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, restitution=1.0, mu=0.0)
    builder.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0.0, 0.0, -hz), wp.quat_identity()),
        hx=0.5,
        hy=0.5,
        hz=hz,
        cfg=cfg,
    )
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, drop_z), wp.quat_identity()))
    builder.add_shape_cylinder(body=body, radius=0.1, half_height=hz, cfg=cfg)
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, enable_restitution=True)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    fps, substeps = 60, 16
    dt = 1.0 / fps / substeps

    z_history = []
    for _ in range(60):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
        z_history.append(float(state_0.body_q.numpy()[0][2]))

    for i, z in enumerate(z_history):
        test.assertTrue(
            np.isfinite(z),
            msg=f"Body Z is not finite at frame {i}: {z}. The bug caused explosion to ~1e29 m.",
        )

    max_z = max(z_history)
    test.assertLess(
        max_z,
        1.05 * drop_z,
        msg=(
            f"With restitution=1.0, peak height should not exceed the {drop_z:.2f} m release height "
            f"by more than 5%; got {max_z:.4f} m."
        ),
    )

    # Positive rebound: guards against a fix that silently suppresses restitution —
    # the finite/bound checks above would pass even if the cylinder just settled at z≈hz.
    contact_idx = next((i for i, z in enumerate(z_history) if z < hz * 1.5), None)
    test.assertIsNotNone(contact_idx, "Cylinder never contacted the ground — check simulation length.")
    post_impact = z_history[contact_idx:]
    z_min_body = min(post_impact)
    z_min_body_idx = post_impact.index(z_min_body)
    peak_after_impact = max(post_impact[z_min_body_idx:])
    test.assertGreater(
        peak_after_impact,
        0.8 * drop_z,
        msg=(
            f"With restitution=1.0, the cylinder should recover at least 80% of its release height "
            f"(z_min={z_min_body:.4f} m, peak after={peak_after_impact:.4f} m)."
        ),
    )


def test_rigid_restitution_runs_with_requires_grad(test, device):
    """Rebound without exploding on grad and non-grad paths."""
    radius = 0.05
    drop_z = 0.3
    fps, substeps = 60, 16
    dt = 1.0 / fps / substeps
    n_frames = 50

    def simulate(requires_grad):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, drop_z), wp.quat_identity()))
        cfg = newton.ModelBuilder.ShapeConfig(density=500.0, restitution=1.0, mu=0.0)
        builder.add_shape_sphere(body=body, radius=radius, cfg=cfg)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverXPBD(model, enable_restitution=True)
        state_0 = model.state(requires_grad=requires_grad)
        state_1 = model.state(requires_grad=requires_grad)
        control = model.control()
        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        zs = []
        for _ in range(n_frames):
            for _ in range(substeps):
                state_0.clear_forces()
                collision_pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0
            zs.append(float(state_0.body_q.numpy()[0][2]))
        return zs

    zs_grad = simulate(requires_grad=True)
    zs_no_grad = simulate(requires_grad=False)

    # Anchor to the grad trajectory: the settling sphere reliably frames below 2*radius.
    # The elastic no-grad sphere bounces within each frame and may never sample below
    # 2*radius, so per-trajectory contact detection would fail to find a contact_frame.
    contact_frame = next((i for i, z in enumerate(zs_grad) if z < 2.0 * radius), None)
    test.assertIsNotNone(contact_frame, "Sphere never reached the ground in the simulation.")

    post_impact_grad = zs_grad[contact_frame:]
    post_impact_no_grad = zs_no_grad[contact_frame:]

    def assert_rebounds(name, zs):
        z_min = zs[0]
        for z in zs[1:]:
            if z > z_min + 0.001:
                return
            z_min = min(z_min, z)
        test.fail(
            f"With {name}, sphere should rise after an impact minimum "
            f"(latest z_min={z_min:.4f} m). Post-impact z values: {zs}."
        )

    assert_rebounds("requires_grad=True", post_impact_grad)
    assert_rebounds("requires_grad=False", post_impact_no_grad)

    peak_grad = max(post_impact_grad)
    peak_no_grad = max(post_impact_no_grad)
    test.assertLess(
        peak_grad,
        2.0 * drop_z,
        msg=(
            f"With requires_grad=True, restitution should not explode above {2.0 * drop_z:.2f} m; "
            f"peak was {peak_grad:.4f} m. Post-impact z values: {post_impact_grad}."
        ),
    )
    test.assertLess(
        peak_no_grad,
        2.0 * drop_z,
        msg=(
            f"With requires_grad=False, restitution should not explode above {2.0 * drop_z:.2f} m; "
            f"peak was {peak_no_grad:.4f} m. Post-impact z values: {post_impact_no_grad}."
        ),
    )


@wp.kernel
def _scale_restitution_grad_input(
    x: wp.array[float],
    scale: float,
    out: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    out[tid] = wp.spatial_vector(scale * x[tid], 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def _sum_restitution_linear_x(qd: wp.array[wp.spatial_vector], loss: wp.array[float]):
    tid = wp.tid()
    wp.atomic_add(loss, 0, qd[tid][0])


def test_rigid_restitution_grad_keeps_iteration_counts(test, device):
    """Keep each recorded restitution iteration's manifold counts alive through backward."""
    radius = 0.1
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(restitution=1.0, mu=0.0)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius, cfg=cfg)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, rigid_contact_restitution_iterations=2, enable_restitution=True)
    state_in = model.state(requires_grad=True)
    state_out = model.state(requires_grad=True)
    qd = state_in.body_qd.numpy()
    qd[body, 2] = -1.0
    state_in.body_qd.assign(qd)
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    collision_pipeline.collide(state_in, contacts)

    iteration_counts = []
    original_launch = wp.launch

    def record_iteration_counts(*args, **kwargs):
        result = original_launch(*args, **kwargs)
        kernel = kwargs.get("kernel", args[0] if args else None)
        if kernel is xpbd_kernels.apply_body_delta_velocities:
            inputs = kwargs.get("inputs", args[2] if len(args) > 2 else None)
            iteration_counts.append(inputs[1])
        return result

    with mock.patch.object(wp, "launch", side_effect=record_iteration_counts):
        state_in.clear_forces()
        solver.step(state_in, state_out, None, contacts, 1.0e-3)

    test.assertEqual(len(iteration_counts), 2)
    test.assertIsNot(iteration_counts[0], iteration_counts[1])

    x = wp.array([2.0, 3.0], dtype=float, device=device, requires_grad=True)
    q0 = wp.zeros(2, dtype=wp.spatial_vector, device=device, requires_grad=True)
    q1 = wp.zeros_like(q0)
    q2 = wp.zeros_like(q0)
    delta0 = wp.zeros_like(q0)
    delta1 = wp.zeros_like(q0)
    count0 = wp.array([2.0, 2.0], dtype=float, device=device)
    count1 = wp.array([1.0, 1.0], dtype=float, device=device)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    with wp.Tape() as tape:
        wp.launch(_scale_restitution_grad_input, dim=2, inputs=[x, 1.0], outputs=[q0], device=device)
        wp.launch(_scale_restitution_grad_input, dim=2, inputs=[x, 2.0], outputs=[delta0], device=device)
        wp.copy(q1, q0)
        wp.launch(xpbd_kernels.apply_body_delta_velocities, dim=2, inputs=[delta0, count0], outputs=[q1], device=device)
        wp.launch(_scale_restitution_grad_input, dim=2, inputs=[x, 1.0], outputs=[delta1], device=device)
        wp.copy(q2, q1)
        wp.launch(xpbd_kernels.apply_body_delta_velocities, dim=2, inputs=[delta1, count1], outputs=[q2], device=device)
        wp.launch(_sum_restitution_linear_x, dim=2, inputs=[q2], outputs=[loss], device=device)

    tape.backward(loss)
    np.testing.assert_allclose(q2.numpy()[:, 0], [6.0, 9.0])
    np.testing.assert_allclose(tape.gradients[x].numpy(), [3.0, 3.0])


def test_particle_shape_restitution_runs_with_requires_grad(test, device):
    """Apply finite particle-shape restitution on grad and non-grad paths."""
    builder = newton.ModelBuilder(up_axis="Y")

    body_id = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_box(body=body_id, hx=1.0, hy=0.5, hz=1.0)

    particle_radius = 0.1
    builder.add_particle(
        pos=(0.0, 0.5 + particle_radius, 0.0),
        vel=(0.0, 0.0, 0.0),
        mass=1.0,
        radius=particle_radius,
    )

    for requires_grad in [False, True]:
        model = builder.finalize(device=device, requires_grad=requires_grad)
        model.set_gravity((0.0, 0.0, 0.0))
        model.soft_contact_restitution = 1.0

        solver = newton.solvers.SolverXPBD(model, iterations=10, enable_restitution=True)

        state0 = model.state(requires_grad=requires_grad)
        state1 = model.state(requires_grad=requires_grad)

        body_vel = np.array([[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        state0.body_qd.assign(wp.array(body_vel, dtype=wp.spatial_vector, device=device))

        collision_pipeline = newton.CollisionPipeline(model)
        contacts = collision_pipeline.contacts()
        collision_pipeline.collide(state0, contacts)
        control = model.control()
        solver.step(state0, state1, control, contacts, 1.0 / 60.0)

        vel = state1.particle_qd.numpy()

        label = f"requires_grad={requires_grad}"
        test.assertTrue(
            np.all(np.isfinite(vel)),
            msg=f"[{label}] Particle velocity is not finite after restitution: {vel}",
        )
        test.assertGreater(
            float(vel[0, 1]),
            7.0,
            msg=f"[{label}] Particle should receive restitution impulse (expected ~10 m/s, got {float(vel[0, 1]):.2f})",
        )


def test_rigid_restitution_elastic_box_on_plane(test, device):
    """Rebound an elastic box manifold within energy bounds."""
    hz = 0.05
    drop_z = 0.3

    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, restitution=1.0, mu=0.0)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, drop_z), wp.quat_identity()))
    builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=hz, cfg=cfg)
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, enable_restitution=True)
    state_0 = model.state()
    state_1 = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    fps, substeps = 60, 16
    dt = 1.0 / fps / substeps
    n_frames = 50

    z_history = []
    for _ in range(n_frames):
        for _ in range(substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, dt)
            state_0, state_1 = state_1, state_0
        z = float(state_0.body_q.numpy()[body, 2])
        test.assertTrue(np.isfinite(z), f"Body Z is not finite: {z}")
        z_history.append(z)

    max_z = max(z_history)
    test.assertLess(max_z, 1.05 * drop_z, f"Elastic box gained energy: peak {max_z:.4f} m")

    contact_idx = next((i for i, z in enumerate(z_history) if z < hz * 1.5), None)
    test.assertIsNotNone(contact_idx, "Box never contacted the ground.")
    post_impact = z_history[contact_idx:]
    z_min = min(post_impact)
    peak_after = max(post_impact[post_impact.index(z_min) :])
    test.assertGreater(
        peak_after,
        0.8 * drop_z,
        f"Box should recover >=80% of release height (z_min={z_min:.4f}, peak={peak_after:.4f}).",
    )


def test_rigid_restitution_multi_manifold_energy(test, device):
    """Conserve energy when an elastic body impacts two manifolds."""
    radius = 0.35

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    # heavy support / light support / falling body: strongly asymmetric masses
    # maximize the cross-manifold coupling through the shared middle body
    cfg_a = newton.ModelBuilder.ShapeConfig(restitution=1.0, mu=0.0, density=191.0)
    body_a = builder.add_body(xform=wp.transform(wp.vec3(-0.4, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_sphere(body_a, radius=radius, cfg=cfg_a)
    cfg_b = newton.ModelBuilder.ShapeConfig(restitution=1.0, mu=0.0, density=0.0191)
    body_b = builder.add_body(xform=wp.transform(wp.vec3(0.4, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_sphere(body_b, radius=radius, cfg=cfg_b)
    # touching both supports with a 2 mm overlap
    drop_y = float(np.sqrt((2.0 * radius) ** 2 - 0.4**2)) - 0.002
    cfg_m = newton.ModelBuilder.ShapeConfig(restitution=1.0, mu=0.0, density=1.91)
    body_m = builder.add_body(xform=wp.transform(wp.vec3(0.0, drop_y, 0.0), wp.quat_identity()))
    builder.add_shape_sphere(body_m, radius=radius, cfg=cfg_m)
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=10, angular_damping=0.0, enable_restitution=True)
    state_0 = model.state()
    state_1 = model.state()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    qd = state_0.body_qd.numpy()
    qd[body_m, :3] = [0.0, -2.0, 0.0]
    state_0.body_qd.assign(qd)

    masses = model.body_mass.numpy()
    inertia = 0.4 * masses * radius * radius  # solid spheres

    def kinetic_energy(state):
        qd = state.body_qd.numpy()
        v2 = np.sum(qd[:, :3] ** 2, axis=1)
        w2 = np.sum(qd[:, 3:] ** 2, axis=1)
        return float(np.sum(0.5 * masses * v2) + np.sum(0.5 * inertia * w2))

    ke_before = kinetic_energy(state_0)
    state_0.clear_forces()
    collision_pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
    ke_after = kinetic_energy(state_1)

    ratio = ke_after / ke_before
    test.assertGreater(
        ratio,
        0.9,
        msg=(
            f"Elastic two-support impact lost kinetic energy: KE ratio {ratio:.4f} "
            f"(before {ke_before:.4f}, after {ke_after:.4f})."
        ),
    )
    test.assertLess(
        ratio,
        1.1,
        msg=(
            f"Elastic two-support impact gained kinetic energy: KE ratio {ratio:.4f} "
            f"(before {ke_before:.4f}, after {ke_after:.4f})."
        ),
    )


def test_articulation_contact_drift(test, device):
    """
    Regression test for articulated bodies drifting laterally on the ground (#2030).

    When joints are solved before contacts in the XPBD iteration loop, joint
    corrections displace bodies laterally and contact friction can't fully
    counteract the displacement. Over many steps, the residual accumulates
    into visible sliding.

    Setup:
    - Load a quadruped URDF on its side on the ground plane.
    - Let it settle for 2 seconds, then simulate for 3 more seconds.
    - Check that the root body hasn't drifted laterally.
    """
    builder = newton.ModelBuilder()
    builder.default_joint_cfg.armature = 0.01
    builder.default_joint_cfg.target_ke = 2000.0
    builder.default_joint_cfg.target_kd = 1.0
    builder.default_shape_cfg.ke = 1.0e4
    builder.default_shape_cfg.kd = 1.0e2
    builder.default_shape_cfg.kf = 1.0e2
    builder.default_shape_cfg.mu = 1.0

    # Place the quadruped on its side (rotated 90 degrees around X axis)
    rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.PI * 0.5)
    builder.add_urdf(
        newton.examples.get_asset("quadruped.urdf"),
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), rot),
        floating=True,
        enable_self_collisions=False,
        ignore_inertial_definitions=True,
        joint_damping_mode="passive",
    )
    armature_inertia = wp.mat33(np.eye(3, dtype=np.float32)) * 0.01
    for i in range(builder.body_count):
        builder.body_inertia[i] = builder.body_inertia[i] + armature_inertia

    builder.joint_q[-12:] = [0.2, 0.4, -0.6, -0.2, -0.4, 0.6, -0.2, 0.4, -0.6, 0.2, -0.4, 0.6]
    builder.joint_target_q[-12:] = builder.joint_q[-12:]
    builder.add_ground_plane()

    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model)

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()

    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    fps = 100
    frame_dt = 1.0 / fps
    sim_substeps = 10
    sim_dt = frame_dt / sim_substeps

    # Let the quadruped settle after drop (2 seconds)
    for _ in range(200):
        for _ in range(sim_substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

    body_q = state_0.body_q.numpy()
    initial_x = float(body_q[0][0])
    initial_y = float(body_q[0][1])

    # Simulate for 3 more seconds
    for _ in range(300):
        for _ in range(sim_substeps):
            state_0.clear_forces()
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

    body_q = state_0.body_q.numpy()
    final_x = float(body_q[0][0])
    final_y = float(body_q[0][1])

    drift_x = abs(final_x - initial_x)
    drift_y = abs(final_y - initial_y)
    drift_xy = float(np.hypot(drift_x, drift_y))

    # The root body should not drift more than 1 cm laterally over 3 seconds
    # (Z is up, so X and Y are the lateral axes)
    # Without the fix, Y drifts ~5.9 mm/s → ~1.8 cm over 3 seconds.
    max_drift = 0.01
    test.assertLess(
        drift_xy,
        max_drift,
        msg=(
            f"Root body drifted {drift_xy:.4f} m laterally over 3 seconds "
            f"(dx={drift_x:.4f}, dy={drift_y:.4f}, max allowed: {max_drift})"
        ),
    )


def test_xpbd_contact_force_static_equilibrium(test, device):
    """Steady-state contact-force regression suite for XPBD.

    Four scenarios run together in a single model so they share one settle phase
    and one averaging window. Each scenario is placed far apart on the X axis so
    contact pairs never mix between scenarios:

    - small sphere on plane (Fz = -mg)
    - heavy sphere on plane (Fz = -mg, mass-independent)
    - box on plane (4 corner contacts; summed Fz = -mg, regression for the
      ``rigid_contact_con_weighting`` N*mg inflation bug)
    - mini pyramid (two bottom cubes + one top cube; total ground reaction
      across the bottom cubes = 3*mg)
    """
    gravity = 9.81

    sphere_radius = 0.25
    sphere_density = 1000.0
    sphere_mass = sphere_density * (4.0 / 3.0) * np.pi * sphere_radius**3

    heavy_radius = 0.5
    heavy_density = 2000.0
    heavy_mass = heavy_density * (4.0 / 3.0) * np.pi * heavy_radius**3

    box_h = 0.5
    box_density = 1000.0
    box_mass = box_density * (2.0 * box_h) ** 3

    cube_h = 0.5
    cube_density = 1000.0
    cube_mass = cube_density * (2.0 * cube_h) ** 3
    cube_mg = cube_mass * gravity

    builder = newton.ModelBuilder()
    # This regression targets normal support forces. Disable friction so that
    # contact-order roundoff cannot grow into unrelated lateral or rolling
    # transients while the combined scene settles.
    builder.default_shape_cfg.mu = 0.0
    builder.default_shape_cfg.mu_torsional = 0.0
    builder.default_shape_cfg.mu_rolling = 0.0
    ground_shape = builder.add_ground_plane()

    builder.default_shape_cfg.density = sphere_density
    sphere_body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, sphere_radius), wp.quat_identity()))
    builder.add_shape_sphere(body=sphere_body, radius=sphere_radius)

    builder.default_shape_cfg.density = heavy_density
    heavy_body = builder.add_body(xform=wp.transform(wp.vec3(10.0, 0.0, heavy_radius), wp.quat_identity()))
    builder.add_shape_sphere(body=heavy_body, radius=heavy_radius)

    builder.default_shape_cfg.density = box_density
    box_body = builder.add_body(xform=wp.transform(wp.vec3(20.0, 0.0, box_h), wp.quat_identity()))
    builder.add_shape_box(body=box_body, hx=box_h, hy=box_h, hz=box_h)

    builder.default_shape_cfg.density = cube_density
    pyramid_x = 30.0
    cube_left_body = builder.add_body(xform=wp.transform(wp.vec3(pyramid_x - cube_h, 0.0, cube_h), wp.quat_identity()))
    builder.add_shape_box(body=cube_left_body, hx=cube_h, hy=cube_h, hz=cube_h)
    cube_right_body = builder.add_body(xform=wp.transform(wp.vec3(pyramid_x + cube_h, 0.0, cube_h), wp.quat_identity()))
    builder.add_shape_box(body=cube_right_body, hx=cube_h, hy=cube_h, hz=cube_h)
    cube_top_body = builder.add_body(xform=wp.transform(wp.vec3(pyramid_x, 0.0, 3.0 * cube_h), wp.quat_identity()))
    builder.add_shape_box(body=cube_top_body, hx=cube_h, hy=cube_h, hz=cube_h)

    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=32, rigid_contact_con_weighting=True)
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    observables = solver.observables(contacts=contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F})
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    dt = 1.0 / 60.0
    num_substeps = 8
    sub_dt = dt / num_substeps
    settle_steps = 200  # max needed across scenarios (pyramid stack)
    avg_steps = 60

    for _ in range(settle_steps):
        for _ in range(num_substeps):
            state_in.clear_forces()
            collision_pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in

    shape_body_np = model.shape_body.numpy()

    sphere_force = np.zeros(3)
    heavy_force = np.zeros(3)
    box_force = np.zeros(3)
    cube_left_fz_on_body = 0.0
    cube_right_fz_on_body = 0.0
    box_contact_count = 0

    for _ in range(avg_steps):
        for _ in range(num_substeps):
            state_in.clear_forces()
            collision_pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in

        nc = int(contacts.rigid_contact_count.numpy()[0])
        if nc == 0:
            continue
        forces = observables.contact_f.numpy()[:nc, :3]
        s0 = contacts.rigid_contact_shape0.numpy()[:nc]
        s1 = contacts.rigid_contact_shape1.numpy()[:nc]

        for ci in range(nc):
            # ``observables.contact_f`` is force on body0 by body1. Sum into a "force-on-ground"
            # bucket regardless of which side ground was recorded as: flip sign when
            # ground is shape1 so the final values consistently match -mg downward.
            if s0[ci] == ground_shape:
                other_shape = s1[ci]
                f = forces[ci]
            elif s1[ci] == ground_shape:
                other_shape = s0[ci]
                f = -forces[ci]
            else:
                continue  # body-body contact (top cube against bottom cubes); not asserted
            if other_shape < 0:
                continue
            other_body = shape_body_np[other_shape]
            if other_body == sphere_body:
                sphere_force += f
            elif other_body == heavy_body:
                heavy_force += f
            elif other_body == box_body:
                box_force += f
                box_contact_count += 1
            elif other_body == cube_left_body:
                cube_left_fz_on_body += -f[2]
            elif other_body == cube_right_body:
                cube_right_fz_on_body += -f[2]

    sphere_force /= avg_steps
    heavy_force /= avg_steps
    box_force /= avg_steps
    cube_left_fz_on_body /= avg_steps
    cube_right_fz_on_body /= avg_steps

    # Contact ordering can produce an occasional edge-contact frame after the
    # bodies have settled. Validate that multiple box contacts contribute over
    # the same averaging window used for the force assertions.
    test.assertGreater(
        box_contact_count,
        avg_steps,
        "Box should average more than one ground contact point per step",
    )

    # With friction disabled and a vertical plane normal, the reported linear
    # contact forces should not contain horizontal components.
    horizontal_force_atol = 1.0e-6

    np.testing.assert_allclose(
        sphere_force[2],
        -sphere_mass * gravity,
        rtol=0.05,
        err_msg="Sphere on plane: vertical contact force should match -mg",
    )
    np.testing.assert_allclose(
        sphere_force[:2],
        0.0,
        atol=horizontal_force_atol,
        err_msg="Sphere on plane: horizontal contact force should be zero",
    )

    np.testing.assert_allclose(
        heavy_force[2],
        -heavy_mass * gravity,
        rtol=0.05,
        err_msg="Heavy sphere on plane: vertical contact force should match -mg",
    )
    np.testing.assert_allclose(
        heavy_force[:2],
        0.0,
        atol=horizontal_force_atol,
        err_msg="Heavy sphere on plane: horizontal contact force should be zero",
    )

    np.testing.assert_allclose(
        box_force[2],
        -box_mass * gravity,
        rtol=0.10,
        err_msg="Box on plane: total vertical contact force over multiple contacts should match -mg, not N*mg",
    )
    np.testing.assert_allclose(
        box_force[:2],
        0.0,
        atol=horizontal_force_atol,
        err_msg="Box on plane: horizontal contact force should be zero",
    )

    # The exact split is sensitive to contact ordering, but the total reaction
    # must support all three cubes regardless of which bottom cube carries it.
    cube_ground_reaction = cube_left_fz_on_body + cube_right_fz_on_body
    np.testing.assert_allclose(
        cube_ground_reaction,
        3.0 * cube_mg,
        rtol=0.15,
        err_msg=f"Pyramid: total ground reaction should be ~3*mg={3.0 * cube_mg:.0f}, got {cube_ground_reaction:.0f}",
    )


def test_xpbd_contact_force_zero_when_no_contact(test, device):
    """A sphere in free-fall (no ground) should produce zero contact force."""
    radius = 0.25

    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 5.0), wp.quat_identity()))
    builder.add_shape_sphere(body=body, radius=radius)
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=2)
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    observables = solver.observables(contacts=contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F})
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    dt = 1.0 / 60.0
    state_in.clear_forces()
    collision_pipeline.collide(state_in, contacts)
    # Seed the buffer so the step has to clear it
    observables.contact_f.fill_(wp.spatial_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    solver.step(state_in, state_out, control, contacts, dt, observables=observables)

    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
    np.testing.assert_allclose(
        observables.contact_f.numpy(), 0.0, atol=1e-6, err_msg="No contact force expected in free-fall"
    )


def test_xpbd_contact_force_zero_when_not_touching(test, device):
    """A sphere near a ground plane with a large gap: contact pair exists but force is zero."""
    radius = 0.25
    gap = 1.0
    # Place sphere so it's within the gap (contact pair generated) but not penetrating.
    # Ground is at z=0, sphere center at z = radius + 0.5*gap (well above surface).
    z = radius + 0.5 * gap

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.gap = gap
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
    builder.add_shape_sphere(body=body, radius=radius)
    model = builder.finalize(device=device)
    model.set_gravity(wp.vec3(0.0, 0.0, 0.0))

    solver = newton.solvers.SolverXPBD(model, iterations=2)
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    observables = solver.observables(contacts=contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F})
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    state_in.clear_forces()
    collision_pipeline.collide(state_in, contacts)

    ncontacts = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(ncontacts, 0, "Gap should cause a contact pair to be generated")

    solver.step(state_in, state_out, control, contacts, 1.0 / 60.0, observables=observables)

    forces = observables.contact_f.numpy()[:ncontacts, :3]
    np.testing.assert_allclose(
        forces,
        0.0,
        atol=1e-6,
        err_msg="Contact pair within gap but not touching should report zero force",
    )


def _build_single_body_pendulum(joint_kind: str, parent_kinematic: bool, gravity: float):
    """Build a single dynamic body suspended from world (or a kinematic body).

    Returns ``(model, child_body_index)``.  The child body is offset 1 m below
    the joint anchor along -Z, so steady-state requires the joint to support
    its weight along +Z.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity), up_axis=newton.Axis.Z)

    articulation_joints = []
    if parent_kinematic:
        parent_link = builder.add_link(xform=wp.transform_identity(), is_kinematic=True)
        builder.add_shape_box(parent_link, hx=0.05, hy=0.05, hz=0.05)
        articulation_joints.append(builder.add_joint_free(child=parent_link))
    else:
        parent_link = -1

    child_link = builder.add_link()
    builder.add_shape_box(child_link, hx=0.1, hy=0.1, hz=0.1)

    parent_xform = wp.transform_identity()
    child_xform = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())

    if joint_kind == "revolute":
        joint = builder.add_joint_revolute(
            parent_link,
            child_link,
            parent_xform=parent_xform,
            child_xform=child_xform,
            axis=wp.vec3(0.0, 1.0, 0.0),
        )
    elif joint_kind == "ball":
        joint = builder.add_joint_ball(
            parent_link,
            child_link,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
    elif joint_kind == "fixed":
        joint = builder.add_joint_fixed(
            parent_link,
            child_link,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
    else:
        raise ValueError(f"Unsupported joint kind: {joint_kind}")

    articulation_joints.append(joint)
    builder.add_articulation(articulation_joints)
    return builder, child_link


def _run_single_body_steady_state(test, device, joint_kind: str, parent_kinematic: bool):
    """Settle a single-body pendulum and return the time-averaged parent force."""
    gravity = 9.81
    builder, child_link = _build_single_body_pendulum(joint_kind, parent_kinematic, gravity)
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=8)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    test.assertIsNotNone(observables.body_parent_f)

    dt = 1.0 / 60.0
    num_substeps = 8
    sub_dt = dt / num_substeps
    settle_steps = 60
    avg_steps = 30

    for _ in range(settle_steps):
        for _ in range(num_substeps):
            solver.step(state_in, state_out, None, None, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in

    parent_f_avg = np.zeros(6)
    for _ in range(avg_steps):
        for _ in range(num_substeps):
            solver.step(state_in, state_out, None, None, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in
        parent_f_avg += observables.body_parent_f.numpy()[child_link]
    parent_f_avg /= avg_steps

    weight = float(model.body_mass.numpy()[child_link]) * gravity
    return parent_f_avg, weight


def _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, label):
    """Tight assertions for the simple decoupled single-body case.

    With one dynamic body and a kinematic / world parent, XPBD's joint solve
    is fully decoupled and converges essentially exactly.  Only a small
    first-order integration bias remains (~0.05% of ``m*g``).  We assert a
    1% tolerance on the vertical reaction and small absolute tolerances on
    the orthogonal components.
    """
    np.testing.assert_allclose(
        parent_f_avg[2],
        weight,
        rtol=0.01,
        err_msg=f"{label}: vertical parent force should match m*g",
    )
    np.testing.assert_allclose(
        parent_f_avg[:2], 0.0, atol=0.1, err_msg=f"{label}: horizontal parent force should be ~0"
    )
    np.testing.assert_allclose(
        parent_f_avg[3:6], 0.0, atol=0.1, err_msg=f"{label}: parent torque about COM should be ~0"
    )


def test_xpbd_parent_force_revolute_to_world(test, device):
    """Single body on a revolute joint to world should give ~exact m*g reaction."""
    parent_f_avg, weight = _run_single_body_steady_state(test, device, joint_kind="revolute", parent_kinematic=False)
    _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, "revolute-to-world")


def test_xpbd_parent_force_revolute_to_kinematic(test, device):
    """Single body on a revolute joint to a kinematic parent should give ~exact m*g reaction."""
    parent_f_avg, weight = _run_single_body_steady_state(test, device, joint_kind="revolute", parent_kinematic=True)
    _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, "revolute-to-kinematic")


def test_xpbd_parent_force_ball_to_world(test, device):
    """Single body on a ball joint to world should give ~exact m*g reaction."""
    parent_f_avg, weight = _run_single_body_steady_state(test, device, joint_kind="ball", parent_kinematic=False)
    _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, "ball-to-world")


def test_xpbd_parent_force_ball_to_kinematic(test, device):
    """Single body on a ball joint to a kinematic parent should give ~exact m*g reaction."""
    parent_f_avg, weight = _run_single_body_steady_state(test, device, joint_kind="ball", parent_kinematic=True)
    _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, "ball-to-kinematic")


def test_xpbd_parent_force_fixed_to_world(test, device):
    """Single body on a fixed joint to world should give ~exact m*g reaction."""
    parent_f_avg, weight = _run_single_body_steady_state(test, device, joint_kind="fixed", parent_kinematic=False)
    _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, "fixed-to-world")


def test_xpbd_parent_force_fixed_to_kinematic(test, device):
    """Single body on a fixed joint to a kinematic parent should give ~exact m*g reaction."""
    parent_f_avg, weight = _run_single_body_steady_state(test, device, joint_kind="fixed", parent_kinematic=True)
    _assert_simple_decoupled_pendulum(test, parent_f_avg, weight, "fixed-to-kinematic")


def test_xpbd_parent_force_chain_weight_propagation(test, device):
    """Steady-state parent-force test on a 2-link chain.

    Two links hang from a revolute joint to ground, with a second revolute
    joint between them.  After settling, the upper joint must support the
    weight of *both* links, while the lower joint must support only the
    second link.  This verifies that joint reactions propagate correctly up
    the kinematic chain.
    """
    gravity = 9.81

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity), up_axis=newton.Axis.Z)

    link0 = builder.add_link()
    builder.add_shape_box(link0, hx=0.1, hy=0.1, hz=0.1)
    joint0 = builder.add_joint_revolute(
        -1,
        link0,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    link1 = builder.add_link()
    builder.add_shape_box(link1, hx=0.1, hy=0.1, hz=0.1)
    joint1 = builder.add_joint_revolute(
        link0,
        link1,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    builder.add_articulation([joint0, joint1])
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=32)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    masses = model.body_mass.numpy()
    weight_total = float(masses[0] + masses[1]) * gravity
    weight_link1 = float(masses[1]) * gravity

    dt = 1.0 / 60.0
    num_substeps = 8
    sub_dt = dt / num_substeps
    settle_steps = 120
    avg_steps = 60

    for _ in range(settle_steps):
        for _ in range(num_substeps):
            solver.step(state_in, state_out, None, None, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in

    parent_f_avg = np.zeros((2, 6))
    for _ in range(avg_steps):
        for _ in range(num_substeps):
            solver.step(state_in, state_out, None, None, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in
        parent_f_avg += observables.body_parent_f.numpy()
    parent_f_avg /= avg_steps

    np.testing.assert_allclose(
        parent_f_avg[0, 2],
        weight_total,
        rtol=0.10,
        err_msg="Chain: upper joint should support total weight of both links",
    )
    np.testing.assert_allclose(
        parent_f_avg[1, 2],
        weight_link1,
        rtol=0.10,
        err_msg="Chain: lower joint should support only the second link's weight",
    )


def test_xpbd_parent_force_not_allocated(test, device):
    """``body_parent_f`` is None when not requested, and ``step`` runs without it."""
    builder = newton.ModelBuilder()
    link = builder.add_link()
    builder.add_shape_sphere(link, radius=0.1)
    joint = builder.add_joint_revolute(
        -1,
        link,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    builder.add_articulation([joint])
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=2)
    observables = solver.observables(kinds=set())
    state_in = model.state()
    state_out = model.state()

    test.assertIsNone(observables.body_parent_f)

    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    solver.step(state_in, state_out, None, None, 1.0 / 60.0, observables=observables)

    test.assertIsNone(observables.body_parent_f)


def test_xpbd_parent_force_zero_for_free_body(test, device):
    """A body with only a free joint should report zero parent force.

    ``solve_body_joints`` returns early for ``JointType.FREE``, so no
    constraint impulse accumulates and ``body_parent_f`` should remain at
    its zero-init value for the free body.
    """
    builder = newton.ModelBuilder()
    link = builder.add_link()
    builder.add_shape_sphere(link, radius=0.1)
    joint = builder.add_joint_free(child=link)
    builder.add_articulation([joint])
    model = builder.finalize(device=device)

    solver = newton.solvers.SolverXPBD(model, iterations=2)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    solver.step(state_in, state_out, None, None, 1.0 / 60.0, observables=observables)

    parent_f = observables.body_parent_f.numpy()[0]
    np.testing.assert_allclose(
        parent_f,
        0.0,
        atol=1e-6,
        err_msg="Free-joint body should have zero parent force",
    )


def test_xpbd_parent_f_centripetal_zero_g(test, device):
    """Two free bodies on a hinge, zero gravity, in steady-state rotation.

    Initial state: both bodies are in rigid-body rotation about the hinge
    axis (which coincides with the system COM since masses are equal),
    so the only wrench the hinge needs to transmit per body is the
    centripetal force:

        |F_body| == m * omega^2 * r_perp     (toward the rotation axis)

    Unlike single-body solvers that report inverse-dynamics reactions in
    one step, XPBD is position-based: in one substep the constraint sees
    only the O(dt^2) curvature deviation, so the reported per-step
    reaction is dt-suppressed.  We therefore run for many sub-steps and
    take a time-average of ``body_parent_f`` over a full rotation -- the
    average converges to the analytical centripetal magnitude because
    angular momentum (and ω) are conserved.
    """
    omega = 5.0  # rad/s about Y

    # add_link (NOT add_body) so we control the joint topology and avoid
    # the implicit free joints that ``add_body`` would create.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)

    body_1 = builder.add_link()
    builder.add_shape_box(body_1, hx=0.25, hy=0.05, hz=0.05)
    body_2 = builder.add_link()
    builder.add_shape_box(body_2, hx=0.25, hy=0.05, hz=0.05)

    joint_free = builder.add_joint_free(child=body_1)
    joint_rev = builder.add_joint_revolute(
        body_1,
        body_2,
        parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    builder.add_articulation([joint_free, joint_rev])

    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(
        model,
        iterations=16,
        joint_linear_relaxation=1.0,
        joint_angular_relaxation=1.0,
        joint_linear_compliance=0.0,
        joint_angular_compliance=0.0,
        angular_damping=0.0,
        enable_restitution=False,
    )
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})

    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    # For rigid-body rotation about Y axis through (0.5, 0, 0):
    #   body_1 COM @ (0,0,0):  v = omega x r = (0, 0,  0.5*omega)
    #   body_2 COM @ (1,0,0):  v = omega x r = (0, 0, -0.5*omega)
    qd = state_in.body_qd.numpy()
    qd[body_1, :3] = (0.0, 0.0, 0.5 * omega)
    qd[body_1, 3:6] = (0.0, omega, 0.0)
    qd[body_2, :3] = (0.0, 0.0, -0.5 * omega)
    qd[body_2, 3:6] = (0.0, omega, 0.0)
    state_in.body_qd.assign(qd)

    # Run for a fraction of a revolution and average the *magnitude* of
    # the reported wrench (the vector rotates with the body in world
    # frame, so a direct vector-average would cancel to zero).
    dt = 1.0 / 240.0
    num_steps = 240  # ~one revolution at omega=5 rad/s
    num_substeps = 4
    sub_dt = dt / num_substeps

    f_lin_mags = []
    f_tau_mags = []
    for _ in range(num_steps):
        for _ in range(num_substeps):
            solver.step(state_in, state_out, None, None, sub_dt, observables=observables)
            state_in, state_out = state_out, state_in
        pf2 = observables.body_parent_f.numpy()[body_2]
        f_lin_mags.append(float(np.linalg.norm(pf2[:3])))
        f_tau_mags.append(float(np.linalg.norm(pf2[3:6])))

    f_lin_mag_avg = float(np.mean(f_lin_mags))
    f_tau_mag_avg = float(np.mean(f_tau_mags))

    m_body2 = float(model.body_mass.numpy()[body_2])
    r_perp = 0.5  # body_2 COM offset from hinge axis
    expected_force = m_body2 * omega * omega * r_perp  # m * omega^2 * r

    # Centripetal magnitude: time-averaged |F| should match m*omega^2*r.
    np.testing.assert_allclose(
        f_lin_mag_avg,
        expected_force,
        rtol=0.10,
        err_msg=(
            f"body_2 time-avg |F| should match m*omega^2*r = {expected_force:.3f} N; got |F|={f_lin_mag_avg:.3f} N"
        ),
    )

    # A pure centripetal force passes through the body's COM trajectory,
    # so the constraint exerts negligible torque about the COM.
    test.assertLess(
        f_tau_mag_avg,
        0.10 * expected_force * r_perp,
        msg=f"body_2 time-avg |tau| about COM should be ~0; got |tau|={f_tau_mag_avg:.3f}",
    )


@requires(*MUJOCO_MODULES)
def test_xpbd_parent_f_consistent_across_solvers(test, device):
    """XPBD's ``body_parent_f`` must match MuJoCo / Featherstone for a static pendulum.

    Identical scene, identical initial state, one step.  The three solvers
    use different integration schemes but report wrenches in the same
    documented frame (world frame, at child COM).  Disagreement larger
    than a few percent on the dominant component indicates a convention
    or accumulation bug rather than legitimate per-solver discretization
    difference (which is bounded for a static configuration).
    """

    def _build():
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_revolute(
            -1,
            link,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
            axis=wp.vec3(0.0, 1.0, 0.0),
        )
        builder.add_articulation([joint])
        return builder.finalize(device=device)

    dt = 5e-3
    parent_forces = {}
    for name, make_solver in [
        ("xpbd", lambda m: newton.solvers.SolverXPBD(m, iterations=8)),
        ("mujoco", lambda m: newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=False)),
        ("featherstone", newton.solvers.SolverFeatherstone),
    ]:
        model = _build()
        solver = make_solver(model)
        observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        solver.step(state_0, state_1, None, None, dt, observables=observables)
        parent_forces[name] = observables.body_parent_f.numpy()[0]

    mg = float(model.body_mass.numpy()[0]) * 9.81
    for name, parent_f in parent_forces.items():
        np.testing.assert_allclose(parent_f[2], mg, rtol=0.05, err_msg=f"{name}: |F_z| should be ~m*g")

    # Cross-solver agreement: XPBD must be within 10% of MuJoCo on every
    # spatial component (5% would be tight for the off-axis components
    # given the different integration orders).
    np.testing.assert_allclose(
        parent_forces["xpbd"],
        parent_forces["mujoco"],
        atol=0.5,
        rtol=0.10,
        err_msg=(
            "XPBD and MuJoCo disagree on body_parent_f for a static pendulum:\n"
            f"  xpbd   = {parent_forces['xpbd']}\n"
            f"  mujoco = {parent_forces['mujoco']}"
        ),
    )


def _build_two_body_one_joint(joint_kind: str, device):
    """Two free-floating bodies connected by a single joint, gravity=0.

    The parent is attached to the world by a FREE joint; the child by the
    inner joint under test.  With gravity off and no contacts, the only
    impulse exchanged is at the inner joint, so Newton's 2nd law on the
    child becomes an exact algebraic identity against ``body_parent_f``.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    parent = builder.add_link()
    builder.add_shape_box(parent, hx=0.2, hy=0.1, hz=0.1)
    child = builder.add_link()
    builder.add_shape_box(child, hx=0.2, hy=0.1, hz=0.1)
    j_free = builder.add_joint_free(child=parent)
    parent_xform = wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity())
    child_xform = wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity())
    if joint_kind == "revolute":
        j_inner = builder.add_joint_revolute(
            parent, child, parent_xform=parent_xform, child_xform=child_xform, axis=wp.vec3(0.0, 0.0, 1.0)
        )
    elif joint_kind == "ball":
        j_inner = builder.add_joint_ball(parent, child, parent_xform=parent_xform, child_xform=child_xform)
    elif joint_kind == "fixed":
        j_inner = builder.add_joint_fixed(parent, child, parent_xform=parent_xform, child_xform=child_xform)
    elif joint_kind == "prismatic":
        j_inner = builder.add_joint_prismatic(
            parent, child, parent_xform=parent_xform, child_xform=child_xform, axis=wp.vec3(0.0, 0.0, 1.0)
        )
    else:
        raise ValueError(joint_kind)
    builder.add_articulation([j_free, j_inner])
    return builder.finalize(device=device), parent, child


def _quat_to_R(q):
    x, y, z, w = q
    xx, yy, zz, xy, xz, yz, wx, wy, wz = x * x, y * y, z * z, x * y, x * z, y * z, w * x, w * y, w * z
    return np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ]
    )


def _newton_second_law_on_child(joint_kind, ic, *, dt, iters, device):
    """Run one step with gravity=0, return (F_reported, F_expected, tau_reported, tau_expected, dP_total).

    F_expected = m_c * (v_after - v_before) / dt  --  the actual linear force XPBD applied to the child.
    tau_expected = (R*I*R^T * w_after - R*I*R^T * w_before) / dt  --  rate of change of angular momentum
    about the child's COM, world frame.
    """
    model, parent, child = _build_two_body_one_joint(joint_kind, device)
    solver = newton.solvers.SolverXPBD(
        model,
        iterations=iters,
        joint_linear_relaxation=1.0,
        joint_angular_relaxation=1.0,
        joint_linear_compliance=0.0,
        joint_angular_compliance=0.0,
        angular_damping=0.0,
        enable_restitution=False,
    )
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    qd = state_in.body_qd.numpy()
    if "v_parent" in ic:
        qd[parent, :3] = ic["v_parent"]
    if "w_parent" in ic:
        qd[parent, 3:6] = ic["w_parent"]
    if "v_child" in ic:
        qd[child, :3] = ic["v_child"]
    if "w_child" in ic:
        qd[child, 3:6] = ic["w_child"]
    state_in.body_qd.assign(qd)

    # XPBD writes back to state_in (body_q/body_qd are updated in place inside
    # ``_apply_body_deltas``), so snapshot before the step.
    body_q_before = state_in.body_q.numpy().copy()
    body_qd_before = state_in.body_qd.numpy().copy()

    solver.step(state_in, state_out, None, None, dt, observables=observables)

    qd_out = state_out.body_qd.numpy()
    q_out = state_out.body_q.numpy()

    mass = model.body_mass.numpy()
    I_body = model.body_inertia.numpy()

    v_in, w_in = body_qd_before[child, :3], body_qd_before[child, 3:6]
    v_out, w_out = qd_out[child, :3], qd_out[child, 3:6]
    R_in = _quat_to_R(body_q_before[child, 3:7])
    R_out = _quat_to_R(q_out[child, 3:7])

    F_expected = mass[child] * (v_out - v_in) / dt
    L_in = (R_in @ I_body[child] @ R_in.T) @ w_in
    L_out = (R_out @ I_body[child] @ R_out.T) @ w_out
    tau_expected = (L_out - L_in) / dt

    parent_f = observables.body_parent_f.numpy()[child]
    F_reported, tau_reported = parent_f[:3], parent_f[3:6]

    # System linear momentum drift (independent check on the solver, not the diagnostic).
    dP = np.zeros(3)
    for i in range(model.body_count):
        if mass[i] == 0.0:
            continue
        dP += mass[i] * (qd_out[i, :3] - body_qd_before[i, :3])

    return F_reported, F_expected, tau_reported, tau_expected, dP


def test_xpbd_parent_f_newton_second_law_zero_g(test, device):
    """Gold-standard self-consistency for ``body_parent_f`` under XPBD.

    Setup: two free-floating bodies, one joint between them, gravity=0,
    no contacts, no ``joint_f``.  The only impulse on the child comes from
    the joint, so Newton's second law gives an exact algebraic identity:

        body_parent_f[child].linear  * dt  ==  m_c * (v_after - v_before)
        body_parent_f[child].angular * dt  ==  R*I*R^T * w_after - R*I*R^T * w_before

    This test bypasses every approximation that complicates other verifications:
    no reference solver is invoked, no closed-form physics is assumed, no
    convergence is needed for the identity to hold.  ``body_parent_f`` is the
    *applied* constraint reaction; if it does not match the actual change in
    child momentum, the reporting is broken by construction.

    System linear momentum is also checked — gravity=0 + no contacts means
    the joint applies equal-and-opposite impulses, so total ``Δp = 0``.
    """
    cases = [
        # (joint_kind, initial conditions) -- chosen to exercise different
        # constraint axes (linear vs angular, single-DOF vs multi-DOF locked).
        ("revolute", {"v_child": (0.0, 1.0, 0.0)}),  # linear mismatch at joint
        ("revolute", {"w_child": (0.0, 0.0, 2.0)}),  # spin about joint axis -- free, no force
        ("revolute", {"w_parent": (0.0, 0.0, 2.0), "w_child": (0.0, 0.0, 2.0)}),  # rigid-body spin
        ("ball", {"v_child": (0.0, 1.0, 0.0)}),
        ("ball", {"w_child": (0.5, 0.5, 0.5)}),
        ("fixed", {"v_child": (0.0, 1.0, 0.0)}),
        ("fixed", {"w_parent": (0.0, 0.0, 1.0), "w_child": (0.0, 0.0, 1.0)}),
        ("prismatic", {"v_child": (0.0, 1.0, 0.0)}),  # perpendicular to joint axis -> force
    ]

    dt = 1e-3
    iters = 32

    for joint_kind, ic in cases:
        with test.subTest(joint_kind=joint_kind, ic=tuple(ic.keys())):
            F_rep, F_exp, tau_rep, tau_exp, dP = _newton_second_law_on_child(
                joint_kind, ic, dt=dt, iters=iters, device=device
            )

            # Linear law: holds to floating-point precision because both
            # sides are direct readouts of the same XPBD impulse (no
            # integration, no quaternion coupling).
            np.testing.assert_allclose(
                F_rep,
                F_exp,
                rtol=1e-4,
                atol=1.0,
                err_msg=(
                    f"{joint_kind} ic={list(ic.keys())}: "
                    f"body_parent_f[child].linear must equal m_c * dv_c / dt.\n"
                    f"  reported = {F_rep}\n"
                    f"  expected = {F_exp}"
                ),
            )

            # Angular law: same identity in principle, but the orientation
            # rotates over dt so I_world is taken at slightly different
            # frames at the two endpoints.  Allow 1% slack on the dominant
            # component plus a small absolute floor.
            np.testing.assert_allclose(
                tau_rep,
                tau_exp,
                rtol=0.01,
                atol=1.0,
                err_msg=(
                    f"{joint_kind} ic={list(ic.keys())}: "
                    f"body_parent_f[child].angular must equal dL_c / dt at child COM.\n"
                    f"  reported = {tau_rep}\n"
                    f"  expected = {tau_exp}"
                ),
            )

            # System linear momentum conservation -- the joint exerts
            # equal-and-opposite linear forces on the two bodies.  Holds
            # at machine precision for the underlying solver, independent
            # of the body_parent_f reporting.
            np.testing.assert_allclose(
                dP,
                0.0,
                atol=1e-5,
                err_msg=f"{joint_kind} ic={list(ic.keys())}: system linear momentum must be conserved",
            )


def test_xpbd_aligned_box_stack_remains_stable(test, device):
    """Keep an aligned five-box stack upright through the reported collapse window.

    Exact face alignment accumulates solver-scale quaternion drift. MPR must
    retain four-point face manifolds as that drift crosses zero, or the stack
    loses support and collapses.
    """
    builder = newton.ModelBuilder(up_axis="Y")
    builder.add_ground_plane()
    box_count = 5
    half_extent = 0.5
    for box_index in range(box_count):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, half_extent + box_index, 0.0), wp.quat_identity()))
        builder.add_shape_box(body=body, hx=half_extent, hy=half_extent, hz=half_extent)

    model = builder.finalize(device=device)
    # This regression isolates positional manifold stability from the
    # separately tested restitution velocity pass.
    solver = newton.solvers.SolverXPBD(model, iterations=4)
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = collision_pipeline.contacts()

    frame_dt = 1.0 / 60.0
    substep_count = 4
    substep_dt = frame_dt / substep_count
    for _ in range(180):
        for _ in range(substep_count):
            state_in.clear_forces()
            collision_pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, substep_dt)
            state_in, state_out = state_out, state_in

    body_transforms = state_in.body_q.numpy()
    positions = body_transforms[:, :3]
    orientations = body_transforms[:, 3:]
    expected_heights = half_extent + np.arange(box_count)

    test.assertTrue(np.all(np.isfinite(body_transforms)), "Stack state must remain finite")
    np.testing.assert_allclose(positions[:, 1], expected_heights, atol=2.0e-2)
    test.assertLess(
        float(np.max(np.linalg.norm(positions[:, (0, 2)], axis=1))),
        1.0e-2,
        "Stack boxes must not slide laterally out of alignment",
    )
    test.assertLess(
        float(np.max(np.linalg.norm(orientations[:, (0, 2)], axis=1))),
        1.0e-3,
        "Stack boxes must remain upright",
    )


def _run_xpbd_mimic(model, initial_q):
    """Run a zero-gravity mimic solve and return reconstructed joint coordinates."""
    model.joint_q.assign(np.asarray(initial_q, dtype=np.float32))
    model.joint_qd.zero_()
    state_in = model.state()
    state_out = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    solver = newton.solvers.SolverXPBD(
        model,
        iterations=128,
        joint_linear_relaxation=1.0,
        joint_angular_relaxation=1.0,
        angular_damping=0.0,
    )
    solver.step(state_in, state_out, None, None, 1.0 / 60.0)

    joint_q = wp.empty_like(model.joint_q)
    joint_qd = wp.empty_like(model.joint_qd)
    newton.eval_ik(model, state_out, joint_q, joint_qd)
    return joint_q.numpy()


def test_xpbd_mimic_couples_compatible_scalar_joint_types(test, device):
    """Enforce a mimic relationship between compatible scalar joint types."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body_0 = builder.add_link()
    body_1 = builder.add_link()
    builder.add_shape_box(body_0, hx=0.1, hy=0.1, hz=0.1)
    builder.add_shape_box(body_1, hx=0.1, hy=0.1, hz=0.1)
    reference = builder.add_joint_revolute(-1, body_0, axis=newton.Axis.Z)
    follower = builder.add_joint_prismatic(body_0, body_1, axis=newton.Axis.X)
    builder.add_articulation([reference, follower])
    offset = 0.1
    multiplier = -1.5
    builder.set_joint_mimic(follower, reference, coeffs=(offset, multiplier))
    model = builder.finalize(device=device)

    initial_reference = 0.35
    joint_q = _run_xpbd_mimic(model, [initial_reference, 0.8])

    test.assertNotAlmostEqual(float(joint_q[reference]), initial_reference, places=4)
    test.assertAlmostEqual(float(joint_q[follower]), offset + multiplier * float(joint_q[reference]), delta=2.0e-3)


def test_xpbd_mimic_applies_to_each_d6_coordinate(test, device):
    """Enforce a multi-DOF D6 mimic relationship componentwise."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body_0 = builder.add_link()
    body_1 = builder.add_link()
    builder.add_shape_box(body_0, hx=0.1, hy=0.1, hz=0.1)
    builder.add_shape_box(body_1, hx=0.1, hy=0.1, hz=0.1)
    axis = newton.ModelBuilder.JointDofConfig.create_unlimited
    reference = builder.add_joint_d6(
        -1,
        body_0,
        linear_axes=[axis(newton.Axis.X)],
        angular_axes=[axis(newton.Axis.Z)],
    )
    follower = builder.add_joint_d6(
        body_0,
        body_1,
        linear_axes=[axis(newton.Axis.X)],
        angular_axes=[axis(newton.Axis.Z)],
    )
    builder.add_articulation([reference, follower])
    offset = -0.1
    multiplier = 1.5
    builder.set_joint_mimic(follower, reference, coeffs=(offset, multiplier))
    model = builder.finalize(device=device)

    joint_q = _run_xpbd_mimic(model, [0.2, 0.3, 0.8, -0.6])
    reference_slice = slice(model.joint_q_start.numpy()[reference], model.joint_q_start.numpy()[reference + 1])
    follower_slice = slice(model.joint_q_start.numpy()[follower], model.joint_q_start.numpy()[follower + 1])
    np.testing.assert_allclose(joint_q[follower_slice], offset + multiplier * joint_q[reference_slice], atol=2.0e-3)


def test_xpbd_mimic_applies_to_compound_d6_rotations(test, device):
    """Enforce mimic relationships for two- and three-axis D6 rotations."""
    for axes in ((newton.Axis.X, newton.Axis.Y), (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)):
        with test.subTest(axis_count=len(axes)):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body_0 = builder.add_link()
            body_1 = builder.add_link()
            builder.add_shape_box(body_0, hx=0.1, hy=0.1, hz=0.1)
            builder.add_shape_box(body_1, hx=0.1, hy=0.1, hz=0.1)
            axis = newton.ModelBuilder.JointDofConfig.create_unlimited
            reference = builder.add_joint_d6(-1, body_0, angular_axes=[axis(value) for value in axes])
            follower = builder.add_joint_d6(body_0, body_1, angular_axes=[axis(value) for value in axes])
            builder.add_articulation([reference, follower])
            offset = 0.05
            multiplier = -0.8
            builder.set_joint_mimic(follower, reference, coeffs=(offset, multiplier))
            model = builder.finalize(device=device)

            axis_count = len(axes)
            initial_q = [0.2, -0.15, 0.1][:axis_count] + [-0.5, 0.35, -0.25][:axis_count]
            joint_q = _run_xpbd_mimic(model, initial_q)
            joint_q_start = model.joint_q_start.numpy()
            reference_slice = slice(joint_q_start[reference], joint_q_start[reference + 1])
            follower_slice = slice(joint_q_start[follower], joint_q_start[follower + 1])
            np.testing.assert_allclose(
                joint_q[follower_slice], offset + multiplier * joint_q[reference_slice], atol=2.0e-3
            )


def test_xpbd_mimic_warns_for_unsupported_joint_types(test, device):
    """Cap XPBD's defensive warning for unsupported mimic metadata."""
    builder = newton.ModelBuilder()
    joints = []
    followers = []
    for _ in range(12):
        body_0 = builder.add_link()
        body_1 = builder.add_link()
        builder.add_shape_box(body_0, hx=0.1, hy=0.1, hz=0.1)
        builder.add_shape_box(body_1, hx=0.1, hy=0.1, hz=0.1)
        reference = builder.add_joint_fixed(-1, body_0)
        follower = builder.add_joint_fixed(body_0, body_1)
        # Bypass the authoring guard to exercise defensive solver handling of
        # unsupported metadata supplied directly by callers.
        builder.joint_mimic_joint[follower] = reference
        joints.extend((reference, follower))
        followers.append(follower)
    builder.add_articulation(joints)
    model = builder.finalize(device=device)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        newton.solvers.SolverXPBD(model)

    message = next(
        str(warning.message) for warning in caught if "unsupported follower joint indices" in str(warning.message)
    )
    test.assertIn(f"unsupported follower joint indices: {followers[:10]}; 2 additional indices omitted.", message)


devices = get_test_devices()


def test_xpbd_body_pair_reduction_on_curved_support(test, device):
    """Settle a compound sole on curved support without losing post-prediction contact coverage."""
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(density=0.0, mu=0.6, gap=0.02)
    body = builder.add_body(
        xform=wp.transform((0.0, 0.0, 0.014), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(np.eye(3) * 0.001),
    )
    for i in range(9):
        for j in range(9):
            builder.add_shape_sphere(
                body,
                xform=wp.transform(((i - 4) * 0.012, (j - 4) * 0.012, 0.0), wp.quat_identity()),
                radius=0.01,
                cfg=cfg,
            )
    ground = builder.add_shape_sphere(-1, xform=wp.transform((0.0, 0.0, -0.3), wp.quat_identity()), radius=0.3, cfg=cfg)
    model = builder.finalize(device=device)
    pairs = wp.array([(ground, i) for i in range(ground)], dtype=wp.vec2i, device=device)
    outcomes = []
    for reduced in (False, True):
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            shape_pairs_filtered=pairs,
            body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig() if reduced else None,
        )
        contacts = pipeline.contacts()
        state, out = model.state(), model.state()
        control = model.control()
        solver = newton.solvers.SolverXPBD(model, iterations=8)
        angular_tail = wp.empty(60, dtype=wp.spatial_vector, device=device)
        for step in range(240):
            state.clear_forces()
            pipeline.collide(state, contacts)
            solver.step(state, out, control, contacts, 1.0 / 240)
            state, out = out, state
            if step >= 180:
                wp.copy(angular_tail, state.body_qd, dest_offset=step - 180, src_offset=body, count=1)
        angular_speeds = np.linalg.norm(angular_tail.numpy()[:, 3:], axis=1)
        outcomes.append((float(state.body_q.numpy()[body, 2]), float(np.mean(angular_speeds, dtype=np.float64))))
    test.assertLess(abs(outcomes[1][0] - outcomes[0][0]), 1e-5)
    test.assertLess(outcomes[1][1], max(2 * outcomes[0][1], 0.01))


def test_xpbd_material_pair_friction(test, device):
    """Match explicit pair friction to the equivalent per-shape friction in a sliding contact."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    floor = builder.add_material("floor")
    surface = builder.add_material("surface")
    frictionless = builder.add_material("frictionless")
    missing = builder.add_material("missing")
    builder.set_material_pair(surface, floor, mu=0.25)
    builder.set_material_pair(floor, frictionless, mu=0.0)
    floor_shape = builder.add_ground_plane(cfg=builder.ShapeConfig(material_id=floor, mu=0.5))

    cases = ((surface, 0.5), (None, 0.0), (frictionless, 0.5), (missing, 0.5), (None, 0.5), (missing, 0.25))
    for i, (material, mu) in enumerate(cases):
        body = builder.add_body(xform=wp.transform((2.0 * i, 0.0, 0.24), wp.quat_identity()))
        shape = builder.add_shape_sphere(body, radius=0.25, cfg=builder.ShapeConfig(material_id=material, mu=mu))

    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    initial_velocity = np.zeros((model.body_count, 6), dtype=np.float32)
    initial_velocity[:, 0] = 2.0
    state_in.body_qd.assign(initial_velocity)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_in, contacts)
    # An external contact can use -1 for a world endpoint without a shape.
    shape0 = contacts.rigid_contact_shape0.numpy()
    shape1 = contacts.rigid_contact_shape1.numpy()
    shape0[(shape0 == floor_shape) & (shape1 == shape)] = -1
    shape1[(shape1 == floor_shape) & (shape0 == shape)] = -1
    contacts.rigid_contact_shape0.assign(shape0)
    contacts.rigid_contact_shape1.assign(shape1)
    for mode in (wp.DeterministicMode.NOT_GUARANTEED, wp.DeterministicMode.RUN_TO_RUN):
        with test.subTest(deterministic=mode):
            solver = newton.solvers.SolverXPBD(model, iterations=2, deterministic=mode)
            solver.step(state_in, state_out, None, contacts, 0.01)

            velocity = state_out.body_qd.numpy()
            test.assertLess(float(velocity[3, 0]), float(velocity[0, 0]))
            test.assertLess(float(velocity[0, 0]), float(velocity[2, 0]))
            test.assertAlmostEqual(float(velocity[2, 0]), 2.0, delta=1.0e-4)
            np.testing.assert_allclose(velocity[0], velocity[1], atol=2.0e-4, rtol=0.0)
            np.testing.assert_allclose(velocity[3], velocity[4], atol=2.0e-4, rtol=0.0)
            np.testing.assert_allclose(velocity[1], velocity[5], atol=2.0e-4, rtol=0.0)


def test_xpbd_material_pairs_per_world(test, device):
    """Apply independently assigned per-world restitution to a shared floor."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    floor = builder.add_material("floor")
    sphere = builder.add_material("sphere")
    with test.assertRaisesRegex(ValueError, "mu_static must be at least mu"):
        builder.set_material_pair(floor, sphere, mu=1.0, mu_static=0.0)
    builder.set_material_pair(floor, sphere, mu=0.0, restitution=0.0)
    builder.set_material_pair(floor, floor, restitution=0.25)
    builder.add_ground_plane(cfg=builder.ShapeConfig(material_id=floor))
    radius = 0.05
    for _ in range(2):
        builder.begin_world()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, radius), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=radius, cfg=builder.ShapeConfig(material_id=sphere))
        builder.end_world()

    model = builder.finalize(device=device, material_pairs_per_world=True)
    test.assertEqual(model.material_pair_values.shape, (2, 2))
    test.assertEqual(model.get_material_pair_index(sphere, sphere + (1 << 32)), -1)
    test.assertEqual(model.get_material_pair_index(sphere, floor + 0.25), -1)
    column = model.get_material_pair_index(sphere, floor)
    floor_column = model.get_material_pair_index(floor, floor)
    solver = newton.solvers.SolverXPBD(model, enable_restitution=True)
    values = model.material_pair_values.numpy()
    sampled_restitution = np.array([0.3, 0.7], dtype=np.float32)
    values["restitution"][:, column] = sampled_restitution
    model.material_pair_values.assign(values)
    np.testing.assert_array_equal(model.material_pair_values.numpy()["restitution"][:, floor_column], 0.25)
    np.testing.assert_array_equal(model.material_pair_values.numpy()["mu"][:, column], 0.0)

    state_in, state_out = model.state(), model.state()
    forces = np.zeros((2, 6), dtype=np.float32)
    forces[:, 2] = -10.0 * model.body_mass.numpy()
    state_in.body_f.assign(forces)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, 1.0 / 60.0)

    vz = state_out.body_qd.numpy()[:, 2]
    np.testing.assert_allclose(vz, sampled_restitution / 6.0, atol=5.0e-4)


def test_xpbd_material_pair_angular_and_static_friction(test, device):
    """Apply each angular override to its own axis and let static friction hold a slowly sliding sphere."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    floor = builder.add_material("floor")
    cfg = builder.ShapeConfig(
        material_id=floor,
        mu=0.0,
        mu_torsional=0.0,
        mu_rolling=0.0,
        friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING,
    )
    builder.add_ground_plane(cfg=cfg)
    cases = ({}, {"mu_torsional": 0.5}, {"mu_rolling": 0.5}, {"mu_static": 10.0})
    for i, overrides in enumerate(cases):
        surface = builder.add_material(f"sphere_{i}")
        builder.set_material_pair(floor, surface, mu=0.0, **overrides)
        cfg.material_id = surface
        body = builder.add_body(xform=wp.transform((2.0 * i, 0.0, 0.24), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.25, cfg=cfg)

    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, iterations=2)
    state_in, state_out = model.state(), model.state()
    velocity = np.tile([0.2, 0.0, 0.0, 0.0, 2.0, 2.0], (len(cases), 1)).astype(np.float32)
    velocity[3, 4:] = 0.0
    state_in.body_qd.assign(velocity)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, None, contacts, 0.01)

    result = state_out.body_qd.numpy()
    np.testing.assert_allclose(result[0, 4:], [2.0, 2.0], atol=1.0e-5)
    test.assertAlmostEqual(float(result[1, 4]), 2.0, delta=1.0e-5)
    test.assertLess(abs(float(result[1, 5])), 0.2)
    test.assertLess(abs(float(result[2, 4])), 0.2)
    test.assertAlmostEqual(float(result[2, 5]), 2.0, delta=1.0e-5)
    test.assertLess(float(result[3, 0]), float(result[0, 0]) - 0.05)


class TestSolverXPBD(unittest.TestCase):
    def test_restitution_is_disabled_by_default(self):
        """Keep restitution disabled by default without a deprecation warning."""
        model = newton.ModelBuilder().finalize()

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            solver = newton.solvers.SolverXPBD(model)

        self.assertFalse(solver.enable_restitution)

    def test_rejects_rod_joints(self):
        """Raise at construction instead of silently skipping Rod joints in the constraint kernels."""
        builder = newton.ModelBuilder()
        builder.add_rod(rod=newton.Rod([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)], radius=0.1))
        with self.assertRaisesRegex(ValueError, "JointType.ROD"):
            newton.solvers.SolverXPBD(builder.finalize(device="cpu"))


add_function_test(TestSolverXPBD, "test_xpbd_material_pair_friction", test_xpbd_material_pair_friction, devices=devices)
add_function_test(
    TestSolverXPBD, "test_xpbd_material_pairs_per_world", test_xpbd_material_pairs_per_world, devices=devices
)
add_function_test(
    TestSolverXPBD,
    "test_xpbd_material_pair_angular_and_static_friction",
    test_xpbd_material_pair_angular_and_static_friction,
    devices=devices,
)

add_function_test(
    TestSolverXPBD,
    "test_particle_particle_friction_uses_relative_velocity",
    test_particle_particle_friction_uses_relative_velocity,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_distance_joint_limits",
    test_distance_joint_limits,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_ball_joint_recovers_from_large_anchor_separation",
    test_ball_joint_recovers_from_large_anchor_separation,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_prismatic_joint_recovers_from_large_transverse_separation",
    test_prismatic_joint_recovers_from_large_transverse_separation,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_prismatic_joint_retains_extension_in_parent_moment_arm",
    test_prismatic_joint_retains_extension_in_parent_moment_arm,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_revolute_joint_frame_axis_does_not_change_motion",
    test_revolute_joint_frame_axis_does_not_change_motion,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestSolverXPBD,
    "test_hinge_angles_beyond_pi",
    test_hinge_angles_beyond_pi,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_revolute_joint_holds_its_plane_under_load",
    test_revolute_joint_holds_its_plane_under_load,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_angular_rows_hold_a_slender_link",
    test_angular_rows_hold_a_slender_link,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_revolute_limit_lets_go_of_a_slender_link",
    test_revolute_limit_lets_go_of_a_slender_link,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_angular_limits_let_go_only_of_rows_that_would_pull",
    test_angular_limits_let_go_only_of_rows_that_would_pull,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_angular_rows_stay_finite_on_ill_conditioned_inertia",
    test_angular_rows_stay_finite_on_ill_conditioned_inertia,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_angular_rows_stay_finite_under_huge_damping",
    test_angular_rows_stay_finite_under_huge_damping,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_optional_control_and_contacts",
    test_optional_control_and_contacts,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_elastic_spring_compliance_is_iteration_independent",
    test_elastic_spring_compliance_is_iteration_independent,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_elastic_bending_compliance_is_iteration_independent",
    test_elastic_bending_compliance_is_iteration_independent,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_particle_particle_friction_with_relative_motion",
    test_particle_particle_friction_with_relative_motion,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_particle_particle_contact_nan_guard",
    test_xpbd_particle_particle_contact_nan_guard,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_particle_particle_tiny_separation_contact_remains_active",
    test_xpbd_particle_particle_tiny_separation_contact_remains_active,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_can_be_enabled_after_construction",
    test_rigid_restitution_can_be_enabled_after_construction,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_particle_shape_restitution_correct_particle",
    test_particle_shape_restitution_correct_particle,
    devices=devices,
    check_output=False,
)


add_function_test(
    TestSolverXPBD,
    "test_particle_shape_restitution_accounts_for_body_velocity",
    test_particle_shape_restitution_accounts_for_body_velocity,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_particle_shape_restitution_does_not_launch_resting_particle",
    test_particle_shape_restitution_does_not_launch_resting_particle,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_slow_body_velocities_are_preserved",
    test_slow_body_velocities_are_preserved,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_restitution_flag_does_not_change_body_integration",
    test_restitution_flag_does_not_change_body_integration,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_uses_integrated_velocity",
    test_rigid_restitution_uses_integrated_velocity,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_elastic_box_on_plane",
    test_rigid_restitution_elastic_box_on_plane,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_multi_manifold_energy",
    test_rigid_restitution_multi_manifold_energy,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_grad_keeps_iteration_counts",
    test_rigid_restitution_grad_keeps_iteration_counts,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_zero_settles",
    test_rigid_restitution_zero_settles,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_preserves_separating_velocity",
    test_rigid_restitution_preserves_separating_velocity,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_elastic_no_explosion",
    test_rigid_restitution_elastic_no_explosion,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_rigid_restitution_runs_with_requires_grad",
    test_rigid_restitution_runs_with_requires_grad,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_particle_shape_restitution_runs_with_requires_grad",
    test_particle_shape_restitution_runs_with_requires_grad,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_articulation_contact_drift",
    test_articulation_contact_drift,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_contact_force_static_equilibrium",
    test_xpbd_contact_force_static_equilibrium,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_contact_force_zero_when_no_contact",
    test_xpbd_contact_force_zero_when_no_contact,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_contact_force_zero_when_not_touching",
    test_xpbd_contact_force_zero_when_not_touching,
    devices=devices,
    check_output=False,
)

for _joint_kind in ("revolute", "ball", "fixed"):
    for _parent in ("world", "kinematic"):
        _name = f"test_xpbd_parent_force_{_joint_kind}_to_{_parent}"
        add_function_test(
            TestSolverXPBD,
            _name,
            globals()[_name],
            devices=devices,
            check_output=False,
        )

add_function_test(
    TestSolverXPBD,
    "test_xpbd_parent_force_chain_weight_propagation",
    test_xpbd_parent_force_chain_weight_propagation,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_parent_force_not_allocated",
    test_xpbd_parent_force_not_allocated,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_parent_force_zero_for_free_body",
    test_xpbd_parent_force_zero_for_free_body,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_parent_f_centripetal_zero_g",
    test_xpbd_parent_f_centripetal_zero_g,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_parent_f_consistent_across_solvers",
    test_xpbd_parent_f_consistent_across_solvers,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_parent_f_newton_second_law_zero_g",
    test_xpbd_parent_f_newton_second_law_zero_g,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_aligned_box_stack_remains_stable",
    test_xpbd_aligned_box_stack_remains_stable,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_mimic_couples_compatible_scalar_joint_types",
    test_xpbd_mimic_couples_compatible_scalar_joint_types,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_mimic_applies_to_each_d6_coordinate",
    test_xpbd_mimic_applies_to_each_d6_coordinate,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_mimic_applies_to_compound_d6_rotations",
    test_xpbd_mimic_applies_to_compound_d6_rotations,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_mimic_warns_for_unsupported_joint_types",
    test_xpbd_mimic_warns_for_unsupported_joint_types,
    devices=devices,
    check_output=False,
)


add_function_test(
    TestSolverXPBD,
    "test_xpbd_body_pair_reduction_on_curved_support",
    test_xpbd_body_pair_reduction_on_curved_support,
    devices=devices,
    check_output=False,
)


def _build_anisotropic_chain(joint_kind: str, device):
    inertias = [
        [0.029744, -0.000214, -0.002658, -0.000214, 0.029822, -0.002217, -0.002658, -0.002217, 0.002435],
        [0.005233, -0.0078, 0.004385, -0.0078, 0.027543, 0.001381, 0.004385, 0.001381, 0.029224],
        [0.021488, 0.008684, 0.009512, 0.008684, 0.021141, -0.009704, 0.009512, -0.009704, 0.019371],
    ]
    coms = [(-0.0633, -0.0312, -0.1479), (0.0683, -0.0333, -0.1324), (0.027, 0.0107, -0.1322)]
    axes = [newton.Axis.X, newton.Axis.Y, newton.Axis.X]

    builder = newton.ModelBuilder()
    parent = -1
    joints = []
    for k in range(3):
        inertia = np.array(inertias[k], dtype=np.float32).reshape(3, 3)
        body = builder.add_link(
            mass=1.0,
            inertia=wp.mat33(*inertia.flatten()),
            com=wp.vec3(*coms[k]),
            lock_inertia=True,
        )
        parent_pos = (0.0, 0.0, 2.0) if parent < 0 else (0.0, 0.0, -0.3)
        parent_xform = wp.transform(parent_pos, wp.quat_identity())
        if joint_kind == "revolute":
            joints.append(
                builder.add_joint_revolute(parent=parent, child=body, axis=axes[k], parent_xform=parent_xform)
            )
        elif joint_kind == "ball":
            joints.append(builder.add_joint_ball(parent=parent, child=body, parent_xform=parent_xform))
        else:
            raise ValueError(f"Unsupported joint_kind: {joint_kind}")
        parent = body

    builder.add_articulation(joints)
    if joint_kind == "revolute":
        builder.joint_q[0:3] = [0.8, -0.6, 0.8]
    return builder.finalize(device=device)


def _total_mechanical_energy(model: newton.Model, state: newton.State) -> float:
    q = state.body_q.numpy()
    qd = state.body_qd.numpy()
    mass = model.body_mass.numpy()
    com = model.body_com.numpy()
    inertia = model.body_inertia.numpy()
    gravity_z = float(-model.gravity.numpy()[0, 2])

    total = 0.0
    for i in range(model.body_count):
        rot = np.array(wp.quat_to_matrix(wp.quat(*q[i, 3:7]))).reshape(3, 3)
        vel = qd[i, :3]
        omega = qd[i, 3:6]
        total += (
            0.5 * mass[i] * float(vel @ vel)
            + 0.5 * float(omega @ rot @ inertia[i] @ rot.T @ omega)
            + mass[i] * gravity_z * float((q[i, :3] + rot @ com[i])[2])
        )
    return total


def test_xpbd_anisotropic_revolute_chain_energy_stability(test: TestSolverXPBD, device):
    model = _build_anisotropic_chain("revolute", device)
    solver = newton.solvers.SolverXPBD(model, iterations=20)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    e0 = _total_mechanical_energy(model, state_0)
    dt = 1.0 / 960.0
    # main exceeds the 0.1 J threshold at ~0.98 s (+8.8 J at 1 s), so 1.05 s is enough to catch the regression.
    for _ in range(1008):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0

    q = state_0.body_q.numpy()
    qd = state_0.body_qd.numpy()
    test.assertTrue(np.all(np.isfinite(q)))
    test.assertTrue(np.all(np.isfinite(qd)))

    e_final = _total_mechanical_energy(model, state_0)
    test.assertLessEqual(e_final - e0, 0.1)

    joint_X_p = model.joint_X_p.numpy()
    joint_X_c = model.joint_X_c.numpy()
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    for j in range(model.joint_count):
        xp = wp.transform(*joint_X_p[j])
        if joint_parent[j] >= 0:
            xp = wp.transform(*q[joint_parent[j]]) * xp
        xc = wp.transform(*q[joint_child[j]]) * wp.transform(*joint_X_c[j])
        err = np.linalg.norm(np.array(wp.transform_get_translation(xc)) - np.array(wp.transform_get_translation(xp)))
        test.assertLess(err, 1e-3)


def test_xpbd_anisotropic_ball_chain_energy_stability(test: TestSolverXPBD, device):
    model = _build_anisotropic_chain("ball", device)
    solver = newton.solvers.SolverXPBD(model, iterations=1)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    e0 = _total_mechanical_energy(model, state_0)
    dt = 1.0 / 960.0
    # main exceeds the 0.1 J threshold within ~0.04 s (+5 J at 0.05 s), so 0.1 s is enough to catch the regression.
    for _ in range(96):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0

    q = state_0.body_q.numpy()
    qd = state_0.body_qd.numpy()
    test.assertTrue(np.all(np.isfinite(q)))
    test.assertTrue(np.all(np.isfinite(qd)))

    e_final = _total_mechanical_energy(model, state_0)
    test.assertLessEqual(e_final - e0, 0.1)


def test_xpbd_anchor_block_solve_with_linear_compliance(test: TestSolverXPBD, device):
    model = _build_anisotropic_chain("ball", device)
    solver = newton.solvers.SolverXPBD(model, iterations=1, joint_linear_compliance=1e-8)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    e0 = _total_mechanical_energy(model, state_0)
    dt = 1.0 / 960.0
    # with 1e-8 compliance main exceeds the 0.1 J threshold within ~0.05 s; 1e-5 compliance does not diverge on main.
    for _ in range(96):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0

    test.assertTrue(np.all(np.isfinite(state_0.body_q.numpy())))
    test.assertTrue(np.all(np.isfinite(state_0.body_qd.numpy())))
    test.assertLessEqual(_total_mechanical_energy(model, state_0) - e0, 0.1)


@wp.kernel
def _regularized_anchor_correction(inverse_inertia: wp.mat33, out: wp.array[wp.vec3]):
    out[0] = xpbd_kernels.compute_anchor_block_correction(
        wp.vec3(1.0, 1.0, 1.0),
        wp.transform_identity(),
        wp.transform_identity(),
        1.0,
        0.0,
        inverse_inertia,
        wp.mat33(0.0),
        wp.vec3(1.0, -1.0, 0.0),
        wp.vec3(0.0),
        0.0,
        0.01,
    )


def test_xpbd_regularized_anchor_residual(test: TestSolverXPBD, device):
    a = np.array([1.0, 1.0, -2.0])
    lever = np.array([1.0, -1.0, 0.0])
    inverse_inertia = (np.eye(3) + 1.0e7 * np.outer(a, a)).astype(np.float32)
    dt = 0.01
    error = np.ones(3)
    out = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _regularized_anchor_correction,
        dim=1,
        inputs=[wp.mat33(*inverse_inertia.flatten())],
        outputs=[out],
        device=device,
    )
    impulse = out.numpy()[0].astype(np.float64)
    test.assertTrue(np.all(np.isfinite(impulse)))

    skew = np.array([[0.0, -lever[2], lever[1]], [lever[2], 0.0, -lever[0]], [-lever[1], lever[0], 0.0]])
    K = np.eye(3) - skew @ inverse_inertia.astype(np.float64) @ skew
    test.assertLessEqual(np.linalg.det(K / np.trace(K)), 1.0e-12)

    regularization = 1.0e-6 * np.trace(K) * np.eye(3)
    expected = -np.linalg.solve(K + regularization, error) / dt
    np.testing.assert_allclose(impulse, expected, rtol=0.02, atol=1.0e-10)

    residual = error + dt * K @ impulse
    regularized_residual = residual + dt * regularization @ impulse
    test.assertLess(np.linalg.norm(regularized_residual), 1.0e-3)
    test.assertLess(np.linalg.norm(residual), 0.01)


add_function_test(
    TestSolverXPBD,
    "test_xpbd_anisotropic_revolute_chain_energy_stability",
    test_xpbd_anisotropic_revolute_chain_energy_stability,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_anisotropic_ball_chain_energy_stability",
    test_xpbd_anisotropic_ball_chain_energy_stability,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestSolverXPBD,
    "test_xpbd_anchor_block_solve_with_linear_compliance",
    test_xpbd_anchor_block_solve_with_linear_compliance,
    devices=devices,
    check_output=False,
)


add_function_test(
    TestSolverXPBD,
    "test_xpbd_regularized_anchor_residual",
    test_xpbd_regularized_anchor_residual,
    devices=devices,
    check_output=False,
)


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
