# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for per-body gravity scales (:attr:`newton.Model.body_gravity_scale`)."""

import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton.solvers import (
    SolverFeatherstone,
    SolverKamino,
    SolverMuJoCo,
    SolverSemiImplicit,
    SolverSteel,
    SolverStyle3D,
    SolverVBD,
    SolverXPBD,
)
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM, SolverCoupledProxy
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices

SCALES = (1.0, 0.5, 0.0, -1.0)
INERTIA = wp.mat33(np.eye(3) * 0.01)
DT = 0.01
ARM_MASSES = (0.72, 0.64, 0.73, 0.6, 1.36)


class TestBodyGravityScale(unittest.TestCase):
    def test_builder_rejects_nonfinite_scale(self):
        """Reject non-finite gravity scales in the builder and at finalize."""
        builder = newton.ModelBuilder()
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "gravity_scale must be finite"):
                builder.add_body(mass=1.0, gravity_scale=value)
        builder.add_body(mass=1.0, gravity_scale=0.5)
        self.assertEqual(builder.body_gravity_scale, [0.5])
        builder.body_gravity_scale[0] = float("-inf")
        with self.assertRaisesRegex(ValueError, "body_gravity_scale of body 0 must be finite"):
            builder.finalize(device="cpu")

    def test_replicate_and_selection_keep_scale(self):
        """Carry scales through replicate and add_builder, and read and write them through a view."""
        template = newton.ModelBuilder()
        root = template.add_link(mass=1.0, inertia=INERTIA, label="root", gravity_scale=0.0)
        tip = template.add_link(mass=1.0, inertia=INERTIA, label="tip", gravity_scale=0.5)
        joints = [
            template.add_joint_revolute(-1, root, axis=(0.0, 1.0, 0.0)),
            template.add_joint_revolute(root, tip, axis=(0.0, 1.0, 0.0)),
        ]
        template.add_articulation(joints, label="arm")

        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=INERTIA, gravity_scale=-1.0)
        builder.replicate(template, 3)
        builder.add_world(template)
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.body_gravity_scale.numpy(), [-1.0, *([0.0, 0.5] * 4)])

        view = newton.selection.ArticulationView(model, "arm")
        scales = view.get_attribute("body_gravity_scale", model).numpy()
        np.testing.assert_array_equal(scales.reshape(-1, 2), [[0.0, 0.5]] * 4)
        view.set_attribute("body_gravity_scale", model, np.full(scales.shape, 2.0, dtype=np.float32))
        np.testing.assert_array_equal(model.body_gravity_scale.numpy(), [-1.0, *([2.0] * 8)])

    def test_notify_flags(self):
        """Report MODEL_PROPERTIES, the gravity flag, as the flag for scale edits."""
        builder = newton.ModelBuilder()
        builder.add_body(mass=1.0, inertia=INERTIA)
        model = builder.finalize(device="cpu")
        self.assertEqual(model.get_attribute_notify_flags("body_gravity_scale"), newton.ModelFlags.MODEL_PROPERTIES)

    def test_collapse_keeps_joints_between_different_scales(self):
        """Merge fixed joints between equal scales and keep them between different ones."""
        builder = newton.ModelBuilder()
        base = builder.add_link(mass=1.0, inertia=INERTIA)
        same = builder.add_link(mass=1.0, inertia=INERTIA)
        off = builder.add_link(mass=1.0, inertia=INERTIA, gravity_scale=0.0)
        welded = builder.add_link(mass=1.0, inertia=INERTIA, gravity_scale=0.0)
        joints = [
            builder.add_joint_revolute(-1, base, axis=(0.0, 1.0, 0.0)),
            builder.add_joint_fixed(base, same),
            builder.add_joint_fixed(same, off),
            builder.add_joint_fixed(off, welded),
        ]
        builder.add_articulation(joints)
        builder.collapse_fixed_joints()
        self.assertEqual(builder.body_count, 2)
        self.assertEqual(builder.body_gravity_scale, [1.0, 0.0])
        np.testing.assert_allclose(builder.body_mass, [2.0, 2.0])
        self.assertEqual(builder.joint_type, [newton.JointType.REVOLUTE, newton.JointType.FIXED])


def _free_body_model(device, *, worlds: tuple, global_scales: tuple, mujoco: bool):
    """Free bodies with every scale in :data:`SCALES` in each world of gravity ``worlds`` (or in the implicit
    world if ``worlds`` is empty), plus global bodies with ``global_scales`` under the global gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -2.0))
    if mujoco:
        SolverMuJoCo.register_custom_attributes(builder)

    def add_bodies(scales):
        for i, scale in enumerate(scales):
            builder.add_body(
                xform=wp.transform((2.0 * i, 0.0, 0.0), wp.quat_identity()),
                mass=1.0,
                inertia=INERTIA,
                gravity_scale=scale,
            )

    add_bodies(global_scales)
    if not worlds:
        add_bodies(SCALES)
    for gravity in worlds:
        builder.begin_world(gravity=gravity)
        add_bodies(SCALES)
        builder.end_world()
    return builder.finalize(device=device)


def _expected_gravity(model):
    gravity = model.gravity.numpy()
    return model.body_gravity_scale.numpy()[:, None] * gravity[model.body_world.numpy()]


def _advance(solver, model, states, control, steps):
    for _ in range(steps):
        states[0].clear_forces()
        solver.step(states[0], states[1], control, None, DT)
        states.reverse()


def test_free_fall(test, device, solver_fn, scene, mujoco):
    """Accelerate each free body from rest at its scaled world gravity, and report it through the coupling hook."""
    model = _free_body_model(device, **scene, mujoco=mujoco)
    solver = solver_fn(model)
    states = [model.state(), model.state()]
    _advance(solver, model, states, model.control(), 10)
    np.testing.assert_allclose(states[0].body_qd.numpy()[:, :3], _expected_gravity(model) * 10 * DT, atol=1.0e-4)

    acceleration = wp.empty(model.body_count, dtype=wp.vec3, device=device)
    solver.coupling_eval_gravity_acceleration(acceleration, None)
    np.testing.assert_allclose(acceleration.numpy(), _expected_gravity(model), atol=1.0e-6)


def test_style3d_affine_free_fall(test, device):
    """Accelerate each affine body from rest at its scaled world gravity."""
    model = _free_body_model(device, worlds=two_worlds, global_scales=(), mujoco=False)
    solver = SolverStyle3D(model, dynamics=SolverStyle3D.Dynamics.AFFINE_BODY)
    states = [model.state(), model.state()]
    _advance(solver, model, states, model.control(), 10)
    np.testing.assert_allclose(states[0].body_qd.numpy()[:, :3], _expected_gravity(model) * 10 * DT, atol=1.0e-3)


def _chain_model(device, *, mujoco: bool):
    """Two horizontal links on Y-axis revolute joints; the outer link has no gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    if mujoco:
        SolverMuJoCo.register_custom_attributes(builder)
    inner = builder.add_link(mass=2.0, com=(0.5, 0.0, 0.0), inertia=INERTIA)
    outer = builder.add_link(
        xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()),
        mass=3.0,
        com=(0.5, 0.0, 0.0),
        inertia=INERTIA,
        gravity_scale=0.0,
    )
    joints = [
        builder.add_joint_revolute(-1, inner, axis=(0.0, 1.0, 0.0)),
        builder.add_joint_revolute(
            inner, outer, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), axis=(0.0, 1.0, 0.0)
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def test_chain_hold(test, device, solver_fn, mujoco):
    """Hold a chain with inverse-dynamics gravity torques; the joint reactions leave out the removed weight."""
    model = _chain_model(device, mujoco=mujoco)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    # U = sum(s m |g| z) and z = -x sin(q) about +Y; only the inner link (m = 2, x = 0.5) has gravity.
    gravity_force = wp.zeros(model.joint_dof_count, dtype=float, device=device)
    newton.eval_inverse_dynamics_passive(model, state_0, gravity_force=gravity_force)
    np.testing.assert_allclose(gravity_force.numpy(), [-10.0, 0.0], atol=1.0e-4)

    solver = solver_fn(model)
    kinds = {newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F}
    if mujoco:
        kinds.add(SolverMuJoCo.ObservableKind.QFRC_BIAS)
    observables = solver.observables(kinds=kinds)
    control = model.control()
    wp.copy(control.joint_f, gravity_force)
    solver.step(state_0, state_1, control, None, 1.0e-3, observables=observables)

    np.testing.assert_allclose(state_1.joint_qd.numpy(), [0.0, 0.0], atol=1.0e-4)
    parent_f = observables.body_parent_f.numpy()
    np.testing.assert_allclose(parent_f[0], [0.0, 0.0, 20.0, 0.0, 0.0, 0.0], atol=1.0e-3)
    np.testing.assert_allclose(parent_f[1], np.zeros(6), atol=1.0e-3)
    if mujoco:
        # The scale reaches MuJoCo as an applied force, so its bias forces keep the unscaled weights of 20 N at
        # x = 0.5 and 30 N at x = 1.5.
        np.testing.assert_allclose(observables.qfrc_bias.numpy(), [-55.0, -15.0], atol=1.0e-3)


def _arm_model(device, *, scale: float, mujoco: bool):
    """A fixed torso with a five-link horizontal arm of 4.05 kg, roughly a humanoid arm; the arm links have
    gravity scale ``scale``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    if mujoco:
        SolverMuJoCo.register_custom_attributes(builder)
    torso = builder.add_link(mass=5.0, com=(0.0, 0.0, 0.2), inertia=INERTIA)
    joints = [builder.add_joint_fixed(-1, torso)]
    parent, parent_xform = torso, wp.transform((0.0, 0.15, 0.4), wp.quat_identity())
    # Shoulder pitch, roll and yaw, elbow and wrist roll.
    axes = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    for i, (mass, axis) in enumerate(zip(ARM_MASSES, axes, strict=True)):
        link = builder.add_link(
            xform=wp.transform((0.1 * i, 0.15, 0.4), wp.quat_identity()),
            mass=mass,
            com=(0.05, 0.0, 0.01 * i),
            inertia=INERTIA,
            gravity_scale=scale,
        )
        joints.append(builder.add_joint_revolute(parent, link, parent_xform=parent_xform, axis=axis))
        parent, parent_xform = link, wp.transform((0.1, 0.0, 0.0), wp.quat_identity())
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def test_arm_joint_forces_scale(test, device, solver_fn, mujoco):
    """Hold a humanoid-like arm with inverse-dynamics gravity torques; the shoulder carries the scaled arm weight."""
    for scale in (0.0, 0.5, 1.0, 2.0):
        with test.subTest(scale=scale):
            model = _arm_model(device, scale=scale, mujoco=mujoco)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            control = model.control()
            newton.eval_inverse_dynamics_passive(model, state_0, gravity_force=control.joint_f)
            solver = solver_fn(model)
            observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F})
            solver.step(state_0, state_1, control, None, 1.0e-3, observables=observables)
            np.testing.assert_allclose(state_1.joint_qd.numpy(), np.zeros(model.joint_dof_count), atol=1.0e-4)

            # Static reactions at each COM: the weight of the subtree and its moment about that COM. Every link
            # has the identity orientation.
            com = state_0.body_q.numpy()[:, :3] + model.body_com.numpy()
            weight = np.zeros((model.body_count, 3))
            weight[:, 2] = 9.81 * model.body_mass.numpy() * model.body_gravity_scale.numpy()
            expected = np.zeros((model.body_count, 6))
            for body in range(model.body_count):
                expected[body, :3] = weight[body:].sum(axis=0)
                expected[body, 3:] = np.cross(com[body:] - com[body], weight[body:]).sum(axis=0)
            parent_f = observables.body_parent_f.numpy()
            np.testing.assert_allclose(parent_f, expected, atol=2.0e-3)
            np.testing.assert_allclose(parent_f[1, 2], scale * sum(ARM_MASSES) * 9.81, atol=2.0e-3)


def test_graph_replay_after_notify(test, device, solver_fn, mujoco):
    """Apply an in-place scale change to a graph captured with every scale at 1."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    if mujoco:
        SolverMuJoCo.register_custom_attributes(builder)
    builder.add_body(mass=1.0, inertia=INERTIA)
    model = builder.finalize(device=device)
    solver = solver_fn(model)
    states = [model.state(), model.state()]
    control = model.control()
    _advance(solver, model, states, control, 2)
    with wp.ScopedCapture(device=device) as capture:
        _advance(solver, model, states, control, 2)

    def replay(scale):
        model.body_gravity_scale.fill_(scale)
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        before = states[0].body_qd.numpy()[0, 2]
        wp.capture_launch(capture.graph)
        return states[0].body_qd.numpy()[0, 2] - before

    np.testing.assert_allclose(replay(1.0), -10.0 * 2 * DT, atol=1.0e-4)
    np.testing.assert_allclose(replay(0.0), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(replay(-0.5), 5.0 * 2 * DT, atol=1.0e-4)


def test_notify_rejects_nonfinite_scale(test, device, solver_fn, mujoco):
    """Reject a non-finite scale written into the model on the next eager notification."""
    builder = newton.ModelBuilder()
    if mujoco:
        SolverMuJoCo.register_custom_attributes(builder)
    builder.add_body(mass=1.0, inertia=INERTIA)
    model = builder.finalize(device=device)
    solver = solver_fn(model)
    model.body_gravity_scale.fill_(float("nan"))
    with test.assertRaisesRegex(ValueError, "body_gravity_scale of body 0 must be finite"):
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)


def test_scale_checked_only_on_gravity_notify(test, device, solver_fn, mujoco):
    """Check scales on MODEL_PROPERTIES notifications only, in solvers that apply them."""
    builder = newton.ModelBuilder()
    if mujoco:
        SolverMuJoCo.register_custom_attributes(builder)
    builder.add_body(mass=1.0, inertia=INERTIA, gravity_scale=0.5)
    model = builder.finalize(device=device)
    solver = solver_fn(model)
    model.body_gravity_scale.fill_(float("nan"))
    with mock.patch.object(wp.array, "numpy", autospec=True, side_effect=wp.array.numpy) as body_notify_reads:
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    with mock.patch.object(wp.array, "numpy", autospec=True, side_effect=wp.array.numpy) as gravity_notify_reads:
        with test.assertRaisesRegex(ValueError, "body_gravity_scale of body 0 must be finite"):
            solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)

    summary = solver._body_gravity_scale_summary
    test.assertIsNotNone(summary)
    test.assertEqual(sum(call.args[0] is summary for call in body_notify_reads.call_args_list), 0)
    test.assertEqual(sum(call.args[0] is summary for call in gravity_notify_reads.call_args_list), 1)


def test_unsupported_solver_raises(test, device, solver_fn):
    """Raise for scaled dynamic bodies at construction and on notification, including a kinematic body made
    dynamic, and accept massless or kinematic ones."""
    builder = newton.ModelBuilder()
    body = builder.add_body(mass=1.0, inertia=INERTIA)
    builder.add_shape_sphere(body, radius=0.1)
    builder.add_body(mass=1.0, inertia=INERTIA, is_kinematic=True, gravity_scale=0.0)
    builder.add_body(mass=0.0, gravity_scale=0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = solver_fn(model)

    flags = model.body_flags.numpy()
    model.body_flags.fill_(int(newton.BodyFlags.DYNAMIC))
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    model.body_flags.assign(flags)

    model.body_gravity_scale.assign([0.5, 0.0, 0.0])
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        solver_fn(model)


def test_unsupported_solver_notify_host_reads(test, device, solver_fn):
    """Read the model on body and body inertial notifications only when they can make a scaled body dynamic."""
    builder = newton.ModelBuilder()
    body = builder.add_body(mass=1.0, inertia=INERTIA)
    builder.add_shape_sphere(body, radius=0.1)
    builder.add_body(mass=1.0, inertia=INERTIA, is_kinematic=True)
    builder.add_body(mass=0.0)
    builder.color()
    model = builder.finalize(device=device)
    solver = solver_fn(model)
    no_host_read = mock.patch.object(wp.array, "numpy", side_effect=AssertionError("host read"))
    with no_host_read:
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

    # A massless scaled body can only become dynamic through an inertial change.
    model.body_gravity_scale.assign([1.0, 1.0, 0.0])
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    with no_host_read:
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    model.body_inv_mass.assign([1.0, 1.0, 1.0])
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    model.body_inv_mass.assign([1.0, 1.0, 0.0])

    # A kinematic scaled body with mass can become dynamic through its flags.
    model.body_gravity_scale.assign([1.0, 0.0, 0.0])
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    model.body_flags.fill_(int(newton.BodyFlags.DYNAMIC))
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)


def test_vbd_external_rigid_solver_accepts_scale(test, device):
    """Accept scaled bodies in SolverVBD when another solver integrates them, and still reject non-finite scales."""
    builder = newton.ModelBuilder()
    link = builder.add_link(mass=1.0, inertia=INERTIA, gravity_scale=0.0)
    builder.add_articulation([builder.add_joint_revolute(-1, link, axis=(0.0, 1.0, 0.0))])
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 1.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=2,
        dim_y=2,
        cell_x=0.1,
        cell_y=0.1,
        mass=0.1,
    )
    builder.color()
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        SolverVBD(model)

    solver = SolverVBD(model, integrate_with_external_rigid_solver=True)
    flags = newton.ModelFlags.BODY_PROPERTIES | newton.ModelFlags.MODEL_PROPERTIES
    model.body_gravity_scale.fill_(0.5)
    solver.notify_model_changed(flags)
    model.body_gravity_scale.fill_(float("nan"))
    with test.assertRaisesRegex(ValueError, "body_gravity_scale of body 0 must be finite"):
        solver.notify_model_changed(flags)


def test_coupled_proxy(test, device, destination_fn):
    """Proxy scaled bodies owned by Featherstone into a solver that rejects scales, and fall at the owner's gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    bodies = [
        builder.add_body(
            xform=wp.transform((2.0 * i, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=INERTIA,
            gravity_scale=scale,
        )
        for i, scale in enumerate(SCALES)
    ]
    builder.color()
    model = builder.finalize(device=device)
    coupled = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupled.Entry(name="owner", solver=SolverFeatherstone, bodies=bodies),
            SolverCoupled.Entry(name="proxy", solver=destination_fn),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="owner", destination="proxy", bodies=bodies)]
        ),
    )
    states = [model.state(), model.state()]
    _advance(coupled, model, states, model.control(), 10)
    np.testing.assert_allclose(states[0].body_qd.numpy()[:, :3], _expected_gravity(model) * 10 * DT, atol=1.0e-4)

    # The destination view keeps proxy scales at 1 after a scale change.
    model.body_gravity_scale.assign(SCALES[::-1])
    coupled.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
    before = states[0].body_qd.numpy()[:, :3].copy()
    _advance(coupled, model, states, model.control(), 10)
    np.testing.assert_allclose(
        states[0].body_qd.numpy()[:, :3] - before, _expected_gravity(model) * 10 * DT, atol=1.0e-4
    )


def test_coupled_admm_joint_proxy_raises(test, device, destination_fn):
    """Raise when a solver that rejects scales would apply its own gravity to a scaled ADMM joint proxy."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    parent = builder.add_link(mass=1.0, inertia=INERTIA, gravity_scale=0.0)
    child = builder.add_link(xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=INERTIA)
    joints = [
        builder.add_joint_revolute(-1, parent, axis=(0.0, 1.0, 0.0)),
        builder.add_joint_ball(parent, child, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity())),
    ]
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(NotImplementedError, "body_gravity_scale"):
        SolverCoupledADMM(
            model=model,
            entries=[
                SolverCoupled.Entry(name="parent", solver=SolverFeatherstone, bodies=[parent], joints=joints[:1]),
                SolverCoupled.Entry(name="child", solver=destination_fn, bodies=[child]),
            ],
            coupling=SolverCoupledADMM.Config(),
        )


class TestBodyGravityScaleSolvers(unittest.TestCase):
    pass


class TestBodyGravityScaleUnsupported(unittest.TestCase):
    pass


class TestBodyGravityScaleCoupled(unittest.TestCase):
    pass


supported_solvers = {
    "featherstone": (SolverFeatherstone, False),
    "steel": (SolverSteel, False),
    "mujoco_warp": (lambda model: SolverMuJoCo(model, use_mujoco_cpu=False), True),
    # One MuJoCo world holding the bodies of world 0 and the global world.
    "mujoco_warp_shared": (lambda model: SolverMuJoCo(model, use_mujoco_cpu=False), True),
    "mujoco_cpu": (lambda model: SolverMuJoCo(model, use_mujoco_cpu=True), True),
}
# Separate MuJoCo worlds cannot hold global bodies, a shared MuJoCo world holds one Newton world and native
# MuJoCo holds one world. A MuJoCo world has one gravity, so the shared world's local gravity is the global one.
two_worlds = ((0.0, 0.0, -5.0), (1.0, 0.0, -3.0))
free_body_scenes = {
    "featherstone": {"worlds": two_worlds, "global_scales": SCALES},
    "steel": {"worlds": two_worlds, "global_scales": SCALES},
    "mujoco_warp": {"worlds": two_worlds, "global_scales": ()},
    "mujoco_warp_shared": {"worlds": ((0.0, 0.0, -2.0),), "global_scales": SCALES},
    "mujoco_cpu": {"worlds": (), "global_scales": ()},
}

style3d_solvers = {
    "style3d_affine": lambda model: SolverStyle3D(model, dynamics=SolverStyle3D.Dynamics.AFFINE_BODY),
    "style3d_deformable": SolverStyle3D,
}

unsupported_solvers = {
    "semi_implicit": SolverSemiImplicit,
    "xpbd": SolverXPBD,
    "vbd": SolverVBD,
    "kamino": SolverKamino,
}

for device in get_test_devices():
    for name, (solver_fn, mujoco) in supported_solvers.items():
        if name == "mujoco_cpu" and device.is_cuda:
            continue
        requires = MUJOCO_MODULES if mujoco else ()
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_free_fall_{name}",
            test_free_fall,
            devices=[device],
            solver_fn=solver_fn,
            scene=free_body_scenes[name],
            mujoco=mujoco,
            requires=requires,
        )
        if name == "mujoco_warp_shared":
            continue
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_arm_joint_forces_scale_{name}",
            test_arm_joint_forces_scale,
            devices=[device],
            solver_fn=solver_fn,
            mujoco=mujoco,
            requires=requires,
        )
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_chain_hold_{name}",
            test_chain_hold,
            devices=[device],
            solver_fn=solver_fn,
            mujoco=mujoco,
            requires=requires,
        )
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_notify_rejects_nonfinite_scale_{name}",
            test_notify_rejects_nonfinite_scale,
            devices=[device],
            solver_fn=solver_fn,
            mujoco=mujoco,
            requires=requires,
        )
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_scale_checked_only_on_gravity_notify_{name}",
            test_scale_checked_only_on_gravity_notify,
            devices=[device],
            solver_fn=solver_fn,
            mujoco=mujoco,
            requires=requires,
        )
        if device.is_cuda and name in ("featherstone", "steel", "mujoco_warp"):
            add_function_test(
                TestBodyGravityScaleSolvers,
                f"test_graph_replay_after_notify_{name}",
                test_graph_replay_after_notify,
                devices=[device],
                solver_fn=solver_fn,
                mujoco=mujoco,
                requires=requires,
            )
    add_function_test(
        TestBodyGravityScaleSolvers,
        "test_style3d_affine_free_fall",
        test_style3d_affine_free_fall,
        devices=[device],
        check_output=False,
    )
    for name, solver_fn in style3d_solvers.items():
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_notify_rejects_nonfinite_scale_{name}",
            test_notify_rejects_nonfinite_scale,
            devices=[device],
            solver_fn=solver_fn,
            mujoco=False,
            check_output=False,
        )
        add_function_test(
            TestBodyGravityScaleSolvers,
            f"test_scale_checked_only_on_gravity_notify_{name}",
            test_scale_checked_only_on_gravity_notify,
            devices=[device],
            solver_fn=solver_fn,
            mujoco=False,
            check_output=False,
        )
    for name, solver_fn in unsupported_solvers.items():
        add_function_test(
            TestBodyGravityScaleUnsupported,
            f"test_unsupported_solver_raises_{name}",
            test_unsupported_solver_raises,
            devices=[device],
            solver_fn=solver_fn,
        )
        # Kamino's own body checks read the model on the host.
        if name != "kamino":
            add_function_test(
                TestBodyGravityScaleUnsupported,
                f"test_unsupported_solver_notify_host_reads_{name}",
                test_unsupported_solver_notify_host_reads,
                devices=[device],
                solver_fn=solver_fn,
            )
    add_function_test(
        TestBodyGravityScaleUnsupported,
        "test_vbd_external_rigid_solver_accepts_scale",
        test_vbd_external_rigid_solver_accepts_scale,
        devices=[device],
    )
    for name in ("semi_implicit", "xpbd", "vbd"):
        add_function_test(
            TestBodyGravityScaleCoupled,
            f"test_coupled_proxy_{name}",
            test_coupled_proxy,
            devices=[device],
            destination_fn=unsupported_solvers[name],
        )
    add_function_test(
        TestBodyGravityScaleCoupled,
        "test_coupled_admm_joint_proxy_raises",
        test_coupled_admm_joint_proxy_raises,
        devices=[device],
        destination_fn=SolverXPBD,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
