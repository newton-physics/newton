# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise D6 layouts and row assembly through the Kamino backends."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.joints import (
    JointCorrectionMode,
    JointDoFType,
    JointPhysicalDoFType,
    pack_d6_layout,
)
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.kinematics.joints import d6_angular_coordinates, write_d6_joint_motion
from newton._src.solvers.kamino._src.solvers.fk import ForwardKinematicsSolver
from newton._src.solvers.kamino._src.solvers.fk.types import FKJointDoFType
from newton.solvers import SolverKamino
from newton.tests.kamino import setup_tests, test_context
from newton.tests.kamino.utils.extract import extract_cts_jacobians, extract_dofs_jacobians
from newton.tests.unittest_utils import requires

_LINEAR = np.array(((1, 0, 0), (0, 1, 0), (0, 0, 1)), dtype=np.float32)
_ANGULAR = _LINEAR[[2, 1, 0]]
_INERTIA = wp.mat33f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.kernel
def _measure_angular_derivatives(analytic: wp.array[wp.vec3f], finite_difference: wp.array[wp.vec3f]):
    count = wp.tid()
    layout = pack_d6_layout(0, count, True, wp.identity(3, dtype=wp.float32))
    orientation = wp.quat_from_axis_angle(wp.normalize(wp.vec3f(1.0, -2.0, 3.0)), 0.8)
    direction = wp.normalize(wp.vec3f(-3.0, 1.0, 2.0))
    epsilon = 1.0e-3
    minus = wp.quat_from_axis_angle(direction, -epsilon) * orientation
    plus = wp.quat_from_axis_angle(direction, epsilon) * orientation
    reference = wp.vec3f(0.0)
    _angles, covectors = d6_angular_coordinates(layout, orientation, reference, False)
    values_minus, _covectors_minus = d6_angular_coordinates(layout, minus, reference, False)
    values_plus, _covectors_plus = d6_angular_coordinates(layout, plus, reference, False)
    analytic[count] = wp.transpose(covectors) @ direction
    finite_difference[count] = (values_plus - values_minus) / (2.0 * epsilon)


@wp.kernel
def _measure_wrapped_angles(
    correction: int, reference: wp.array[float], result: wp.array[float], rates: wp.array[float]
):
    layout = pack_d6_layout(1, 3, False, wp.identity(3, dtype=wp.float32))
    write_d6_joint_motion(
        layout,
        correction,
        0,
        0,
        wp.vec3f(0.0),
        wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), 0.1),
        wp.spatial_vectorf(0.0),
        reference,
        result,
        rates,
    )


@wp.kernel
def _antiparallel_locked_rates(
    reference: wp.array[float], coords: wp.array[float], rates: wp.array[float], result: wp.array[wp.vec2f]
):
    layout = pack_d6_layout(0, 1, False, wp.identity(3, dtype=wp.float32))
    omega = wp.vec3f(1.0, 0.5, 0.25)
    # Hinge axes start antiparallel, so the twist angle is frozen at the reference.
    _values, writer_rates = write_d6_joint_motion(
        layout,
        int(JointCorrectionMode.TWOPI),
        0,
        0,
        wp.vec3f(0.0),
        wp.quatf(0.0, 1.0, 0.0, 0.0),
        wp.spatial_vectorf(0.0, 0.0, 0.0, omega[0], omega[1], omega[2]),
        reference,
        coords,
        rates,
    )
    # The Jacobian evaluates the same pose from the wrapped coordinate the writer stored.
    _angles, covectors = d6_angular_coordinates(
        layout, wp.quatf(0.0, 1.0, 0.0, 0.0), wp.vec3f(coords[0], 0.0, 0.0), True
    )
    result[0] = wp.vec2f(writer_rates[5], wp.dot(wp.vec3f(covectors[:, 2]), omega))


class TestKaminoD6(unittest.TestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.device = wp.get_device(test_context.device)

    def test_fk_general_d6_pose_and_twist(self):
        """Match Newton FK for driven D6 joints with different angular layouts."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder, fk_actuation_flags={0: 1, 1: 1, 2: 1})
        cfg = builder.JointDofConfig
        for angular_axes in (
            ((1, 0, 0), (0, 1, 0)),
            ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ):
            builder.begin_world()
            child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            joint = builder.add_joint_d6(
                -1,
                child,
                linear_axes=[cfg(axis=(0, 0, -1))],
                angular_axes=[cfg(axis=axis) for axis in angular_axes],
                parent_xform=wp.transform(wp.vec3(0.1, -0.2, 0.3), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.3)),
                child_xform=wp.transform(wp.vec3(-0.1, 0.0, 0.2), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -0.2)),
            )
            builder.add_articulation([joint])
            builder.end_world()
        model = builder.finalize(device=self.device)
        # The second joint uses a left-handed chart outside its principal branch.
        # The third joint is at gimbal lock, where only the sum of its outer angles is
        # determined by the pose, but the outer angles still set the angular velocity.
        q = np.array([0.13, 0.4, -0.3, -0.08, 0.2, 1.9, -0.4, 0.05, 0.7, np.pi / 2, -0.7], dtype=np.float32)
        qd = np.array([0.27, -0.43, 0.39, -0.2, 0.1, 0.6, -0.4, 0.1, 0.0, 1.0, 0.0], dtype=np.float32)
        q = wp.array(q, dtype=wp.float32, device=self.device)
        qd = wp.array(qd, dtype=wp.float32, device=self.device)
        expected = model.state()
        newton.eval_fk(model, q, qd, expected)
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                solver = SolverKamino(
                    model,
                    SolverKamino.Config(use_fk_solver=True, fk=ForwardKinematicsSolver.Config(use_sparsity=sparse)),
                )
                state = model.state()
                success = wp.zeros(model.world_count, dtype=wp.bool, device=self.device)
                reset = SolverKamino.ResetConfig(
                    body_poses=SolverKamino.ResetConfig.FromActuatorQ(q),
                    body_velocities=SolverKamino.ResetConfig.FromActuatorU(qd),
                )
                solver.reset(state, config=reset, success_mask=success)
                self.assertTrue(success.numpy().all())
                actual_q, expected_q = state.body_q.numpy(), expected.body_q.numpy()
                np.testing.assert_allclose(actual_q[:, :3], expected_q[:, :3], atol=2.0e-5, rtol=0.0)
                alignment = np.sum(actual_q[:, 3:] * expected_q[:, 3:], axis=1)
                np.testing.assert_allclose(np.abs(alignment), 1.0, atol=2.0e-6, rtol=0.0)
                np.testing.assert_allclose(state.body_qd.numpy(), expected.body_qd.numpy(), atol=2.0e-5, rtol=0.0)

                # Recover joint motion from the locked body pose with a different chart reference.
                state.joint_q.zero_()
                solver.reset(
                    state,
                    config=SolverKamino.ResetConfig(
                        body_poses=SolverKamino.ResetConfig.Preserve(),
                        body_velocities=SolverKamino.ResetConfig.Preserve(),
                    ),
                )
                round_trip = model.state()
                newton.eval_fk(model, state.joint_q, state.joint_qd, round_trip)
                np.testing.assert_allclose(round_trip.body_qd.numpy(), expected.body_qd.numpy(), atol=2.0e-5, rtol=0.0)

                for velocity_source in (SolverKamino.ResetConfig.FromJointU, SolverKamino.ResetConfig.FromActuatorU):
                    with self.subTest(velocity_source=velocity_source.__name__):
                        state.joint_q.assign(q)
                        state.body_qd.zero_()
                        solver.reset(
                            state,
                            config=SolverKamino.ResetConfig(
                                body_poses=SolverKamino.ResetConfig.Preserve(),
                                body_velocities=velocity_source(qd),
                            ),
                        )
                        np.testing.assert_array_equal(state.body_q.numpy(), actual_q)
                        np.testing.assert_allclose(
                            state.body_qd.numpy(), expected.body_qd.numpy(), atol=2.0e-5, rtol=0.0
                        )
                        np.testing.assert_allclose(state.joint_q.numpy()[-3:], q.numpy()[-3:], atol=2.0e-5, rtol=0.0)
                        np.testing.assert_allclose(state.joint_qd.numpy()[-3:], qd.numpy()[-3:], atol=2.0e-5, rtol=0.0)

                if sparse:
                    axes = model.joint_axis.numpy()
                    axes[0] *= -1.0
                    model.joint_axis.assign(axes)
                    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
                    newton.eval_fk(model, q, qd, expected)
                    solver.reset(state, config=reset, success_mask=success)
                    self.assertTrue(success.numpy().all())
                    np.testing.assert_allclose(state.body_q.numpy()[:, :3], expected.body_q.numpy()[:, :3], atol=2.0e-5)
                    np.testing.assert_allclose(state.body_qd.numpy(), expected.body_qd.numpy(), atol=2.0e-5)

    def test_fk_reset_uses_body_pose_coordinate_reference(self):
        """Select angle branches and quaternion signs from the body-pose source in mixed FK packing."""
        builder = newton.ModelBuilder()
        fk_flags = {}
        cfg = builder.JointDofConfig
        layouts = (
            ((0,), (0,), (0.1, 4.0)),
            ((), (0, 1), (4.1, -4.2)),
            ((0, 1), (2,), (0.1, -0.1, 4.3)),
            ((2,), (0, 1), (0.1, -4.4, 4.5)),
            ((), (0, 1, 2), (2.5, 2.0, 2.5)),
            ((2,), (0, 1, 2), (0.1, 2.5, 2.0, 2.5)),
        )
        coords = []
        actuator_ids = []
        passive_ids = []
        for _ in range(2):
            builder.begin_world()
            base = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            joints = [builder.add_joint_free(base)]
            coords.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0))
            child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            ball = builder.add_joint_ball(base, child)
            actuator_ids.extend(range(len(coords), len(coords) + 4))
            coords.extend((0.0, 0.0, 0.0, -1.0))
            fk_flags[ball] = 1
            joints.append(ball)
            for driven in (False, True):
                child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
                joint = builder.add_joint_revolute(base, child, axis=(1, 0, 0))
                joint_ids = actuator_ids if driven else passive_ids
                joint_ids.append(len(coords))
                coords.append(4.0 if driven else 2.0 * np.pi)
                fk_flags[joint] = int(driven)
                joints.append(joint)
            for linear, angular, target in layouts:
                child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
                joint = builder.add_joint_d6(
                    base,
                    child,
                    linear_axes=[cfg(axis=_LINEAR[i]) for i in linear],
                    angular_axes=[cfg(axis=_LINEAR[i]) for i in angular],
                )
                actuator_ids.extend(range(len(coords), len(coords) + len(target)))
                coords.extend(target)
                fk_flags[joint] = 1
                joints.append(joint)
            builder.add_articulation(joints)
            builder.end_world()
        SolverKamino.register_custom_attributes(builder, fk_actuation_flags=fk_flags)
        model = builder.finalize(device=self.device)
        # The passive revolute joint leaves an unconstrained rotation in FK.
        fk = ForwardKinematicsSolver.Config(
            use_regularization=True, regularization_weight=2.0e-6, tolerance=1.0e-5, use_incremental_solve=False
        )
        solver = SolverKamino(model, SolverKamino.Config(use_fk_solver=True, fk=fk, rotation_correction="continuous"))
        state, expected = model.state(), model.state()
        cfg = SolverKamino.ResetConfig
        target_q = np.array(coords, dtype=np.float32)
        packed_q = wp.array(target_q[actuator_ids], dtype=wp.float32, device=self.device)
        base_q = wp.clone(model.joint_q)
        base_q[0:1].fill_(0.25)
        q_per_world = len(target_q) // 2
        bodies_per_world = model.body_count // 2
        mask = wp.array([True, False, False], dtype=wp.bool, device=self.device)
        success = wp.zeros(2, dtype=wp.bool, device=self.device)

        for source in (cfg.FromActuatorQ(packed_q), cfg.FromJointQ(), cfg.Preserve()):
            with self.subTest(source=type(source).__name__):
                solver.reset(state)
                original_q = state.joint_q.numpy()
                source_q = target_q.copy()
                source_q[q_per_world:] = original_q[q_per_world:]
                if isinstance(source, cfg.FromActuatorQ):
                    source_q[3:7] = original_q[3:7]
                    source_q[passive_ids[0]] = original_q[passive_ids[0]]
                state.joint_q.assign(original_q if isinstance(source, cfg.FromActuatorQ) else source_q)
                wanted_q = source_q.copy()
                if isinstance(source, cfg.Preserve):
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                    original_body_q = state.body_q.numpy()
                    reset = cfg(body_poses=source, body_velocities=cfg.Preserve())
                else:
                    original_body_q = state.body_q.numpy()
                    wanted_q[0] = 0.25
                    reset = cfg(body_poses=source, base_pose=cfg.FromJointQ(base_q))
                solver.reset(state, config=reset, world_mask=mask, success_mask=success)
                self.assertTrue(success.numpy()[0])
                np.testing.assert_allclose(state.joint_q.numpy(), wanted_q, atol=3.0e-5, rtol=0.0)
                newton.eval_fk(model, wp.array(wanted_q, device=self.device), model.joint_qd, expected)
                body_q = state.body_q.numpy()
                expected_q = expected.body_q.numpy()
                np.testing.assert_array_equal(body_q[bodies_per_world:], original_body_q[bodies_per_world:])
                np.testing.assert_allclose(body_q[:, :3], expected_q[:, :3], atol=3.0e-5, rtol=0.0)
                alignment = np.sum(body_q[:, 3:] * expected_q[:, 3:], axis=1)
                np.testing.assert_allclose(np.abs(alignment), 1.0, atol=2.0e-6, rtol=0.0)
                np.testing.assert_allclose(state.body_qd.numpy(), expected.body_qd.numpy(), atol=1.0e-6, rtol=0.0)

        solver.reset(state)
        np.testing.assert_allclose(state.joint_q.numpy(), model.joint_q.numpy(), atol=1.0e-6, rtol=0.0)

    def test_angular_jacobians_differentiate_coordinates(self):
        """Match angular velocity covectors to finite differences away from the chart singularities."""
        analytic = wp.empty(4, dtype=wp.vec3f, device=self.device)
        finite_difference = wp.empty_like(analytic)
        wp.launch(_measure_angular_derivatives, dim=4, outputs=[analytic, finite_difference], device=self.device)
        np.testing.assert_allclose(analytic.numpy(), finite_difference.numpy(), atol=8.0e-5, rtol=0.0)

    def test_axis_validation_on_construction_and_notification(self):
        """Validate D6 axes and report whether axis updates support graph capture."""
        error = "1 linear and 1 angular DoFs.*same orthonormal frame"
        for angular in ((1, 0, 0), (0, 0, 1)):
            with self.subTest(angular=angular):
                builder = newton.ModelBuilder()
                body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
                joint = builder.add_joint_d6(
                    -1,
                    body,
                    linear_axes=[builder.JointDofConfig(axis=(1, 0, 0))],
                    angular_axes=[builder.JointDofConfig(axis=angular)],
                )
                builder.add_articulation([joint])
                model = builder.finalize(device=self.device)
                solver = SolverKamino(model)
                physical = solver._model_kamino.joints.physical_dof_type
                expected = JointPhysicalDoFType.CYLINDRICAL if angular[0] else JointPhysicalDoFType.PIN_IN_SLOT
                self.assertEqual(int(physical.numpy()[0]), expected)
                self.assertFalse(solver.is_notify_model_changed_graphable(newton.ModelFlags.JOINT_PROPERTIES))
                model.joint_X_p.assign(np.array([[0.1, 0, 0, 0, 0, 0, 1]], dtype=np.float32))
                model.joint_axis.assign(np.array([(1, 0, 0), (-1, 0, 0)], dtype=np.float32))
                solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                self.assertEqual(int(physical.numpy()[0]), JointPhysicalDoFType.CYLINDRICAL)
                model.joint_axis.assign(np.array([(1, 0, 0), (0, 1, 0)], dtype=np.float32))
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
                self.assertEqual(int(physical.numpy()[0]), JointPhysicalDoFType.PIN_IN_SLOT)
                model.joint_axis.assign(np.array([(1, 0, 0), (0.6, 0.0, 0.8)], dtype=np.float32))
                for flag in (newton.ModelFlags.JOINT_PROPERTIES, newton.ModelFlags.JOINT_DOF_PROPERTIES):
                    with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, error):
                        solver.notify_model_changed(flag)
                with self.assertRaisesRegex(ValueError, error):
                    SolverKamino(model)

    def test_physical_dof_types(self):
        """Distinguish physical layouts that share a solver type or axis counts."""
        kind = JointPhysicalDoFType
        x, y, z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        layouts = (
            ((), (), kind.FIXED),
            ((), (x,), kind.REVOLUTE),
            ((), (x, y), kind.UNIVERSAL),
            ((), (x, y, z), kind.GIMBAL),
            ((x,), (), kind.PRISMATIC),
            ((x,), (x,), kind.CYLINDRICAL),
            ((y,), (x,), kind.PIN_IN_SLOT),
            ((x,), (x, y), kind.CR_CHAIN),
            ((y,), (x, y), kind.PU_CHAIN),
            ((x,), (x, y, z), kind.SPHERE_IN_CYLINDER),
            ((y, x), (), kind.CARTESIAN_2D),
            ((y, x), (z,), kind.PLANAR),
            ((y, x), (x,), kind.PC_CHAIN),
            ((y, x), (z, y), kind.CYLINDER_ON_PLANE),
            ((y, x), (x, z), kind.PCR_CHAIN),
            ((y, x), (x, y, z), kind.BALL_ON_PLANE),
            ((x, y, z), (), kind.CARTESIAN),
            ((x, y, z), (x,), kind.SCHOENFLIES),
            ((x, y, z), (x, y), kind.PPPU_CHAIN),
            ((x, y, z), (x, y, z), kind.FREE_EULER),
        )
        builder = newton.ModelBuilder()
        for linear, angular, _ in layouts:
            body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            joint = builder.add_joint_d6(
                -1,
                body,
                linear_axes=[builder.JointDofConfig(axis=axis) for axis in linear],
                angular_axes=[builder.JointDofConfig(axis=axis) for axis in angular],
            )
            builder.add_articulation([joint])
        for add_joint in (builder.add_joint_ball, builder.add_joint_free, builder.add_joint_rod):
            body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            joint = add_joint(parent=-1, child=body)
            builder.add_articulation([joint])
        joints = ModelKamino.from_newton(builder.finalize(device=self.device)).joints
        expected = [layout[2] for layout in layouts] + [kind.SPHERICAL, kind.FREE, kind.ROD]
        np.testing.assert_array_equal(joints.physical_dof_type.numpy(), expected)

    def test_failed_joint_reset_preserves_body_origin(self):
        """Preserve the body origin frame when a joint-coordinate reset raises."""
        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0, inertia=_INERTIA, com=(0.25, 0, 0), lock_inertia=True)
        joint = builder.add_joint_d6(
            -1,
            body,
            linear_axes=[builder.JointDofConfig(axis=(1, 0, 0))],
            angular_axes=[builder.JointDofConfig(axis=(0, 0, 1))],
        )
        builder.add_articulation([joint])
        model = builder.finalize(device=self.device)
        solver = SolverKamino(model)
        state = model.state()
        original_pose = state.body_q.numpy().copy()
        with self.assertRaisesRegex(RuntimeError, "FK solver must be enabled"):
            solver.reset(state, config=SolverKamino.ResetConfig.from_joints())
        np.testing.assert_array_equal(state.body_q.numpy(), original_pose)

    def test_layouts_project_body_wrench(self):
        """Project wrenches through every D6 layout and the dedicated builders on all backends."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        layouts = [(None, linear, angular) for linear, angular in itertools.product(range(4), repeat=2)]
        layouts.extend(
            ((newton.JointType.FIXED, 0, 0), (newton.JointType.PRISMATIC, 1, 0), (newton.JointType.REVOLUTE, 0, 1))
        )
        wrench = np.array((1.0, 2.0, 3.0, -2.0, 1.0, 3.0), dtype=np.float32)
        dt = 0.01
        expected_twists = []
        expected_rates = []
        rotation = np.array(wp.quat_to_matrix(wp.quat_rpy(0.27, -0.62, 0.39)), dtype=np.float32).reshape(3, 3)
        linear_basis = _LINEAR[[1, 0, 2]] @ rotation.T
        for joint_type, linear_count, angular_count in layouts:
            builder.begin_world()
            body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            linear = linear_basis[:linear_count]
            angular = (_ANGULAR @ rotation.T)[:angular_count]
            if joint_type == newton.JointType.FIXED:
                joint = builder.add_joint_fixed(-1, body)
            elif joint_type == newton.JointType.PRISMATIC:
                joint = builder.add_joint_prismatic(-1, body, axis=linear[0], armature=0.0)
            elif joint_type == newton.JointType.REVOLUTE:
                joint = builder.add_joint_revolute(-1, body, axis=angular[0], armature=0.0)
            else:
                joint = builder.add_joint_d6(
                    -1,
                    body,
                    linear_axes=[builder.JointDofConfig(axis=axis, armature=0.0) for axis in linear],
                    angular_axes=[builder.JointDofConfig(axis=axis, armature=0.0) for axis in angular],
                )
            builder.add_articulation([joint])
            builder.end_world()
            linear_rates = linear @ wrench[:3] * dt
            angular_rates = angular @ wrench[3:] * dt
            expected_rates.extend((*linear_rates, *angular_rates))
            expected_twists.append(np.concatenate((linear.T @ linear_rates, angular.T @ angular_rates)))

        model = builder.finalize(device=self.device)
        control = model.control()
        for backend in ("scc", "lox", "padmm"):
            with self.subTest(backend=backend):
                solver = SolverKamino(model, SolverKamino.Config(dynamics_solver=backend))
                joints = solver._model_kamino.joints
                np.testing.assert_array_equal(joints.dof_type.numpy(), JointDoFType.D6)
                packed = joints.d6_layout.numpy()
                self.assertEqual(packed.nbytes, 4 * len(layouts))
                self.assertTrue(np.all((0 <= packed) & (packed < 2**11)))
                state, result = model.state(), model.state()
                state.body_f.assign(np.tile(wrench, (len(layouts), 1)))
                solver.step(state, result, control, contacts=None, dt=dt)
                np.testing.assert_allclose(result.body_qd.numpy(), expected_twists, atol=4.0e-4, rtol=0.0)
                np.testing.assert_allclose(result.joint_qd.numpy(), expected_rates, atol=4.0e-4, rtol=0.0)

    def test_rotation_correction_matches_reset_and_step(self):
        """Honor the configured angular chart during reset and bound all TWOPI coordinates."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        joint = builder.add_joint_d6(
            -1,
            body,
            linear_axes=[builder.JointDofConfig(axis=(1, 0, 0))],
            angular_axes=[builder.JointDofConfig(axis=(0, 0, 1))],
        )
        builder.add_articulation([joint])
        builder.joint_q[1] = 3.2
        model = builder.finalize(device=self.device)
        for mode, expected in (("none", 3.2 - 2 * np.pi), ("continuous", 3.2), ("twopi", 3.2)):
            with self.subTest(mode=mode):
                solver = SolverKamino(model, SolverKamino.Config(rotation_correction=mode))
                state = model.state()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                solver.reset(state, config=SolverKamino.ResetConfig.preserve())
                self.assertAlmostEqual(state.joint_q.numpy()[1], expected, delta=2.0e-6)
                result = model.state()
                solver.step(state, result, model.control(), contacts=None, dt=0.01)
                self.assertAlmostEqual(result.joint_q.numpy()[1], expected, delta=2.0e-6)

        # A D6 with translation still applies the configured angular wrap.
        reference = wp.array((0.0, 2 * np.pi - 0.1, 0.0, 0.0), dtype=float, device=self.device)
        result = wp.empty_like(reference)
        rates = wp.empty_like(reference)
        for mode, expected in ((JointCorrectionMode.TWOPI, 0.1), (JointCorrectionMode.CONTINUOUS, 2 * np.pi + 0.1)):
            wp.launch(
                _measure_wrapped_angles, dim=1, inputs=[mode, reference], outputs=[result, rates], device=self.device
            )
            self.assertAlmostEqual(result.numpy()[1], expected, delta=2.0e-6)

    def test_antiparallel_locked_rate_matches_wrapped_chart(self):
        """Report the locked-axis rate in the chart the Jacobian reads after wrapping."""
        reference = wp.array([2.0 * np.pi], dtype=float, device=self.device)
        coords = wp.zeros(1, dtype=float, device=self.device)
        rates = wp.zeros(1, dtype=float, device=self.device)
        result = wp.zeros(1, dtype=wp.vec2f, device=self.device)
        wp.launch(
            _antiparallel_locked_rates, dim=1, inputs=[reference], outputs=[coords, rates, result], device=self.device
        )
        writer_rate, jacobian_rate = result.numpy()[0]
        self.assertGreater(abs(jacobian_rate), 0.1)
        self.assertAlmostEqual(writer_rate, jacobian_rate, delta=1.0e-5)

    def test_antiparallel_hinge_axes_recover(self):
        """Recover from a 180-degree swing independently of quaternion sign."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for mixed, _ in itertools.product((False, True), (1.0, -1.0)):
            builder.begin_world()
            body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            if mixed:
                joint = builder.add_joint_d6(
                    -1,
                    body,
                    linear_axes=[builder.JointDofConfig(axis=(1, 0, 0))],
                    angular_axes=[builder.JointDofConfig(axis=(0, 0, 1))],
                )
            else:
                joint = builder.add_joint_revolute(-1, body, axis=(0, 0, 1))
            builder.add_articulation([joint])
            builder.end_world()
        model = builder.finalize(device=self.device)
        dt = 0.01
        for backend in ("scc", "lox", "padmm"):
            with self.subTest(backend=backend):
                config = SolverKamino.Config(dynamics_solver=backend)
                if backend == "lox":
                    # Make the expected separation from antiparallel visible in one step.
                    config.lox.joint_max_correction = 0.05
                solver = SolverKamino(model, config)
                state, result = model.state(), model.state()
                pose = np.zeros((4, 7), dtype=np.float32)
                pose[:, 3] = (1.0, -1.0, 1.0, -1.0)
                state.body_q.assign(pose)
                solver.step(state, result, model.control(), contacts=None, dt=dt)
                rates = result.body_qd.numpy()
                np.testing.assert_allclose(rates[::2], rates[1::2], atol=1.0e-6, rtol=0.0)
                angular_speed = np.linalg.norm(rates[:, 3:], axis=1)
                self.assertTrue(np.all(angular_speed * dt < np.pi))
                for quat in result.body_q.numpy()[:, 3:]:
                    follower_axis = wp.quat_rotate(wp.quatf(*quat), wp.vec3f(0, 0, 1))
                    self.assertGreater(follower_axis[2], -0.9999)

    def test_fk_tie_rod_axis_requires_passive_nonfree_ends(self):
        """Constrain eligible passive tie rods around their initial twist."""
        builder = newton.ModelBuilder()
        cfg = builder.JointDofConfig
        fk_flags = {}
        rotation = wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), 0.3)
        for linear_count, driven, ball_driven in (
            (1, False, False),
            (1, True, False),
            (3, False, False),
            (1, False, True),
        ):
            builder.begin_world()
            rod = builder.add_link(
                xform=wp.transform(wp.vec3f(0.0), rotation), mass=1.0, inertia=_INERTIA, lock_inertia=True
            )
            end = wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity())
            support = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
            ball = builder.add_joint_ball(-1, rod)
            d6 = builder.add_joint_d6(
                rod,
                support,
                parent_xform=end,
                child_xform=end,
                linear_axes=[cfg(axis=axis) for axis in _LINEAR[:linear_count]],
                angular_axes=[cfg(axis=axis) for axis in _LINEAR],
            )
            builder.add_articulation([ball, d6])
            fk_flags[ball] = int(ball_driven)
            fk_flags[d6] = int(driven)
            builder.end_world()
        SolverKamino.register_custom_attributes(builder, fk_actuation_flags=fk_flags)
        model = builder.finalize(device=self.device)
        kamino = ModelKamino.from_newton(model)
        fk = ForwardKinematicsSolver(kamino, config=ForwardKinematicsSolver.Config(add_axis_joints=True))
        axis_ids = np.flatnonzero(fk.data.joints.dof_type.numpy() == FKJointDoFType.AXIS)
        self.assertEqual(len(axis_ids), 1)
        np.testing.assert_array_equal(fk.data.joints.axis_body_id.numpy(), [0])
        frame = fk.data.joints.X_Bj.numpy()[axis_ids[0]]
        follower_frame = fk.data.joints.X_Fj.numpy()[axis_ids[0]]
        world_rotation = np.array(wp.quat_to_matrix(rotation)).reshape(3, 3)
        np.testing.assert_allclose(frame[:, 0], (1.0, 0.0, 0.0), atol=1.0e-6, rtol=0.0)
        np.testing.assert_allclose(world_rotation @ follower_frame, frame, atol=1.0e-6, rtol=0.0)

    def test_fk_passive_two_axis_d6_jacobian(self):
        """Evaluate the locked angular row of a passive D6 joint at a rotated pose."""
        builder = newton.ModelBuilder()
        child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        cfg = builder.JointDofConfig
        joint = builder.add_joint_d6(
            -1,
            child,
            linear_axes=[cfg(axis=(0, 1, 0))],
            angular_axes=[cfg(axis=(1, 0, 0)), cfg(axis=(0, 0, 1))],
        )
        builder.add_articulation([joint])
        model = builder.finalize(device=self.device)
        state = model.state()
        state.joint_q.assign(np.array((0.1, 0.7, 0.8), dtype=np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        kamino = ModelKamino.from_newton(model)
        fk = ForwardKinematicsSolver(kamino, config=ForwardKinematicsSolver.Config(use_sparsity=True))
        actuator_q = wp.zeros(0, dtype=wp.float32, device=self.device)
        target = fk.eval_target_relative_transforms(actuator_q, None)
        np.testing.assert_allclose(fk.eval_kinematic_constraints(state.body_q, target).numpy(), 0.0, atol=1.0e-6)

        dense = fk.eval_kinematic_constraints_jacobian(state.body_q, target).numpy()[0]
        fk.assemble_sparse_jacobian(state.body_q, target)
        rows, cols = fk.data.problem.sparse_jacobian.dims.numpy()[0]
        sparse = fk.data.problem.sparse_jacobian.numpy()[0]
        np.testing.assert_allclose(dense[:rows, :cols], sparse, atol=1.0e-6, rtol=0.0)
        # The angular constraint must respond to motion out of the allowed rotation manifold.
        self.assertGreater(np.linalg.norm(dense[rows - 1, 3:cols]), 1.0)

    def test_d6_closes_a_kinematic_loop(self):
        """Couple two world sliders through a D6 loop and constrain only the locked motion."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverKamino.register_custom_attributes(builder, fk_actuation_flags={1: 1})
        parent = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        builder.add_articulation([builder.add_joint_prismatic(-1, parent, axis=(1, 0, 0))])
        builder.add_articulation([builder.add_joint_prismatic(-1, child, axis=(0, 1, 0))])
        builder.add_joint_d6(
            parent,
            child,
            linear_axes=[builder.JointDofConfig(axis=axis) for axis in _LINEAR[1:]],
            angular_axes=[builder.JointDofConfig(axis=axis) for axis in _ANGULAR],
        )
        model = builder.finalize(device=self.device, skip_validation_joints=True)
        # The driven slider fixes y while the passive D6 closes the loop in x.
        fk = ForwardKinematicsSolver(ModelKamino.from_newton(model))
        state = model.state()
        position = wp.array([0.15], dtype=wp.float32, device=self.device)
        rate = wp.array([-0.17], dtype=wp.float32, device=self.device)
        fk.solve_fk(position, state.body_q, actuator_u=rate, body_u=state.body_qd)
        np.testing.assert_allclose(state.body_q.numpy()[:, :3], ((0, 0, 0), (0, 0.15, 0)), atol=2.0e-5, rtol=0.0)
        np.testing.assert_allclose(
            state.body_qd.numpy(), ((0, 0, 0, 0, 0, 0), (0, -0.17, 0, 0, 0, 0)), atol=2.0e-5, rtol=0.0
        )
        wrench = np.array(((3, 0, 0, 0, 0, 0), (0, 2, 0, 0, 0, 0)), dtype=np.float32)
        expected = ((0, 0, 0, 0, 0, 0), (0, 0.02, 0, 0, 0, 0))
        for backend in ("scc", "lox", "padmm"):
            with self.subTest(backend=backend):
                solver = SolverKamino(model, SolverKamino.Config(dynamics_solver=backend))
                state, result = model.state(), model.state()
                state.body_f.assign(wrench)
                solver.step(state, result, model.control(), contacts=None, dt=0.01)
                np.testing.assert_allclose(result.body_qd.numpy(), expected, atol=4.0e-4, rtol=0.0)

    def test_lox_proximal_preserves_translation_recovery_bounds(self):
        """Respect recovery caps and dead zones when feeding back exact D6 anchor errors."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        joint = builder.add_joint_d6(
            -1,
            body,
            linear_axes=[builder.JointDofConfig(axis=(1, 0, 0))],
            angular_axes=[builder.JointDofConfig(axis=(0, 0, 1))],
        )
        builder.add_articulation([joint])
        model = builder.finalize(device=self.device)
        for displacement, cap, dead_zone, correction in (
            (0.1, 0.01, 0.0, 0.01),
            (0.0005, 0.01, 0.001, 0.0),
            (0.1, 1.0, 0.0, 0.1),
        ):
            with self.subTest(displacement=displacement, cap=cap, dead_zone=dead_zone):
                config = SolverKamino.Config(dynamics_solver="lox")
                config.lox.joint_proximal_relaxation = 0.5
                config.lox.joint_max_correction = cap
                config.lox.position_tolerance = max(dead_zone, 1.0e-7)
                solver = SolverKamino(model, config)
                state, result = model.state(), model.state()
                pose = state.body_q.numpy()
                pose[body, 1] = displacement
                state.body_q.assign(pose)
                solver.step(state, result, model.control(), contacts=None, dt=0.01)
                self.assertAlmostEqual(result.body_q.numpy()[body, 1], displacement - correction, delta=3.0e-6)

    def test_reset_recovers_rates_from_moving_anchors(self):
        """Recover authored rates and match them to both Jacobians at separated anchors."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        parent = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        root = builder.add_joint_free(parent)
        joint = builder.add_joint_d6(
            parent,
            child,
            parent_xform=wp.transformf(wp.vec3f(0.2, -0.1, 0.3), wp.quat_identity()),
            child_xform=wp.transformf(wp.vec3f(-0.4, 0.2, 0.1), wp.quat_identity()),
            linear_axes=[builder.JointDofConfig(axis=axis) for axis in _LINEAR[:2]],
            angular_axes=[builder.JointDofConfig(axis=(0.0, 0.0, 1.0))],
        )
        builder.add_articulation([root, joint])
        model = builder.finalize(device=self.device)
        state = model.state()
        coord_start = int(model.joint_q_start.numpy()[joint])
        dof_start = int(model.joint_qd_start.numpy()[joint])
        q = state.joint_q.numpy().copy()
        qd = state.joint_qd.numpy().copy()
        q[coord_start:] = (0.7, -0.4, 0.5)
        qd[:6] = (0.5, 0.1, 0.2, -0.4, 0.3, 0.8)
        qd[dof_start:] = (0.8, -0.3, 0.4)
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        for sparse_jacobian in (False, True):
            with self.subTest(sparse_jacobian=sparse_jacobian):
                solver = SolverKamino(
                    model,
                    SolverKamino.Config(sparse_jacobian=sparse_jacobian),
                )
                state.joint_q.zero_()
                state.joint_qd.zero_()
                solver.reset(state, config=SolverKamino.ResetConfig.preserve())
                np.testing.assert_allclose(state.joint_q.numpy()[coord_start:], q[coord_start:], atol=2.0e-6)
                np.testing.assert_allclose(state.joint_qd.numpy()[dof_start:], qd[dof_start:], atol=2.0e-6)

                impl = solver._solver_kamino
                impl._data.bodies.q_i.assign(state.body_q)
                impl._data.bodies.u_i.assign(state.body_qd)
                impl._update_joints_data(q_j_p=state.joint_q)
                impl._update_jacobians()
                body_twists = state.body_qd.numpy().reshape(-1)
                j_dofs = extract_dofs_jacobians(solver._model_kamino, impl._jacobians)[0]
                j_cts = extract_cts_jacobians(solver._model_kamino, None, None, impl._jacobians)[0]
                np.testing.assert_allclose(j_dofs[dof_start:] @ body_twists, qd[dof_start:], atol=2.0e-6)
                np.testing.assert_allclose(j_cts @ body_twists, 0.0, atol=2.0e-6)

        newton.eval_ik(model, state, state.joint_q, state.joint_qd)
        np.testing.assert_allclose(state.joint_q.numpy()[coord_start:], q[coord_start:], atol=2.0e-6)
        np.testing.assert_allclose(state.joint_qd.numpy()[dof_start:], qd[dof_start:], atol=2.0e-6)

    def test_effort_cap_and_position_limit(self):
        """Cap a linear drive and independently enforce an angular stop on every backend."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        drive = builder.JointDofConfig(axis=(1.0, 0.0, 0.0), target_q=0.5, target_ke=100.0, effort_limit=2.0)
        stop = builder.JointDofConfig(axis=(0.0, 0.0, 1.0), limit_lower=-0.5, limit_upper=0.05)
        joint = builder.add_joint_d6(-1, body, linear_axes=[drive], angular_axes=[stop])
        builder.add_articulation([joint])
        model = builder.finalize(device=self.device)
        dt = 0.01
        for backend in ("scc", "lox", "padmm"):
            with self.subTest(backend=backend):
                solver = SolverKamino(model, SolverKamino.Config(dynamics_solver=backend))
                state, result = model.state(), model.state()
                state.joint_q.assign(np.array((0.0, 0.15), dtype=np.float32))
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                solver.step(state, result, model.control(), contacts=None, dt=dt)
                rates = result.joint_qd.numpy()
                self.assertAlmostEqual(float(rates[0]), 2.0 * dt, delta=3.0e-4)
                self.assertLess(float(rates[1]), -0.01)

    @requires("pxr.Usd")
    def test_usd_planar_joint_matches_builder(self):
        """Simulate the same planar joint when authored through USD and the builder."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        body = UsdGeom.Xform.Define(stage, "/Body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(1.0)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0))
        joint = UsdPhysics.Joint.Define(stage, "/Planar")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        # USD D6 axes without a limit are free, so lock the out-of-plane axes (low > high).
        limits = {"transX": (-1.0, 1.0), "transY": (-1.0, 1.0), "rotZ": (-90.0, 90.0)}
        limits |= dict.fromkeys(("transZ", "rotX", "rotY"), (1.0, -1.0))
        for axis, (low, high) in limits.items():
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            limit.CreateLowAttr(low)
            limit.CreateHighAttr(high)
        usd_builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        usd_builder.add_usd(stage)
        self.assertEqual(usd_builder.joint_type, [newton.JointType.D6])

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        child = builder.add_link(mass=1.0, inertia=_INERTIA, lock_inertia=True)
        joint_id = builder.add_joint_d6(
            -1,
            child,
            linear_axes=[builder.JointDofConfig(axis=axis, limit_lower=-1.0, limit_upper=1.0) for axis in _LINEAR[:2]],
            angular_axes=[
                builder.JointDofConfig(axis=(0.0, 0.0, 1.0), limit_lower=-np.pi / 2.0, limit_upper=np.pi / 2.0)
            ],
        )
        builder.add_articulation([joint_id])

        velocities = []
        for source in (usd_builder, builder):
            model = source.finalize(device=self.device)
            solver = SolverKamino(model, SolverKamino.Config(dynamics_solver="scc"))
            control, state, result = model.control(), model.state(), model.state()
            control.joint_f.assign(np.array((2.0, -3.0, 1.0), dtype=np.float32))
            solver.step(state, result, control, contacts=None, dt=0.01)
            velocities.append(result.joint_qd.numpy())
        np.testing.assert_allclose(velocities[0], velocities[1], atol=2.0e-6)
        np.testing.assert_allclose(velocities[0], (0.02, -0.03, 0.01), atol=2.0e-6)
