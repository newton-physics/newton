# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for SolverKamino runtime model-property propagation."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.materials import DEFAULT_FRICTION, DEFAULT_RESTITUTION
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.unittest_utils import NewtonTestCase


def _build_revolute(
    *,
    dynamic: bool = False,
    limited: bool = False,
    friction: float | None = None,
    actuator_mode: newton.JointTargetMode = newton.JointTargetMode.NONE,
    effort_limit: float = math.inf,
    target_ke: float = 1.0,
    target_kd: float = 1.0,
    body_com: wp.vec3f | None = None,
    shape_materials: tuple[tuple[float, float], ...] | None = None,
    has_shape_collision: bool = True,
    fk_actuation_flag: int | None = None,
) -> newton.Model:
    """Build a tiny world-to-body revolute model for notify tests."""
    builder = newton.ModelBuilder()
    fk_actuation_flags = None if fk_actuation_flag is None else {0: fk_actuation_flag}
    SolverKamino.register_custom_attributes(builder, fk_actuation_flags=fk_actuation_flags)

    builder.begin_world()
    bid = builder.add_link(
        label="link",
        mass=1.0,
        inertia=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
        com=body_com,
        lock_inertia=True,
    )
    if shape_materials is None:
        builder.add_shape_box(
            label="box",
            body=bid,
            hx=0.1,
            hy=0.1,
            hz=0.1,
            cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=has_shape_collision),
        )
    else:
        for shape, (mu, restitution) in enumerate(shape_materials):
            builder.add_shape_box(
                label=f"box_{shape}",
                body=bid,
                xform=wp.transformf(
                    wp.vec3f(0.3 * shape, 0.0, 0.0),
                    wp.quat_identity(dtype=wp.float32),
                ),
                hx=0.1,
                hy=0.1,
                hz=0.1,
                cfg=newton.ModelBuilder.ShapeConfig(
                    mu=mu,
                    restitution=restitution,
                    has_shape_collision=has_shape_collision,
                ),
            )

    jid = builder.add_joint_revolute(
        label="world_to_link",
        parent=-1,
        child=bid,
        axis=newton.Axis.Y,
        # None falls back to the builder default (unlimited) for the non-limited case.
        limit_lower=-1.0 if limited else None,
        limit_upper=1.0 if limited else None,
        armature=1.0 if dynamic else 0.0,
        friction=friction,
        damping=0.0,
        effort_limit=effort_limit,
        target_ke=target_ke,
        target_kd=target_kd,
        actuator_mode=actuator_mode,
    )
    builder.add_articulation([jid])
    builder.end_world()

    return builder.finalize()


def _build_gimbal(
    angular_axes: list[newton.ModelBuilder.JointDofConfig] | None = None,
) -> tuple[newton.Model, int]:
    """Build a minimal articulated three-axis D6 model for notify tests."""
    builder = newton.ModelBuilder()
    parent = builder.add_link(mass=1.0, inertia=wp.mat33f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    child = builder.add_link(mass=1.0, inertia=wp.mat33f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    root = builder.add_joint_fixed(-1, parent)
    gimbal = builder.add_joint_d6(
        parent,
        child,
        angular_axes=angular_axes
        or [newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)],
    )
    builder.add_articulation([root, gimbal])
    return builder.finalize(device="cpu"), gimbal


def _build_free_body() -> newton.Model:
    """Build one free body so FK creates a synthetic base joint."""
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    builder.begin_world()
    bid = builder.add_link(
        label="base",
        mass=1.0,
        inertia=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
        lock_inertia=True,
    )
    builder.add_shape_box(body=bid, hx=0.1, hy=0.1, hz=0.1)
    builder.end_world()
    return builder.finalize()


def _build_free_root(*, fk_actuation_flag: int = -1) -> newton.Model:
    """Build one body attached to the world by an explicit free root joint."""
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder, fk_actuation_flags={0: fk_actuation_flag})
    builder.begin_world()
    bid = builder.add_link(
        label="base",
        mass=1.0,
        inertia=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
        lock_inertia=True,
    )
    builder.add_shape_box(body=bid, hx=0.1, hy=0.1, hz=0.1)
    jid = builder.add_joint_free(parent=-1, child=bid)
    builder.add_articulation([jid])
    builder.end_world()
    return builder.finalize()


def _snapshot_model_arrays(model: newton.Model) -> dict[str, np.ndarray]:
    """Copy every allocated top-level Warp array on a model."""
    return {name: value.numpy().copy() for name, value in vars(model).items() if isinstance(value, wp.array)}


def _assert_model_arrays_unchanged(
    model: newton.Model,
    snapshot: dict[str, np.ndarray],
) -> None:
    """Assert that model arrays still match a previous snapshot."""
    for name, before in snapshot.items():
        after = getattr(model, name).numpy()
        np.testing.assert_array_equal(after, before, err_msg=f"notify_model_changed mutated model.{name}")


class TestKaminoNotifyModelChanged(NewtonTestCase):
    def test_joint_transforms_remain_capture_safe_without_host_validation(self):
        """Publish joint transforms eagerly and during capture without host structural checks."""
        if not wp.get_cuda_device_count():
            self.skipTest("CUDA capture requires a CUDA device")
        with wp.ScopedDevice("cuda:0"):
            model = _build_revolute()
            solver = SolverKamino(model)
            body_com = model.body_com.numpy()[0]
            model.joint_X_c.assign([wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity())])
            with mock.patch.object(
                solver._kamino, "validate_model_structural_updates", side_effect=AssertionError("host validation")
            ):
                solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                np.testing.assert_allclose(
                    solver._model_kamino.joints.F_r_Fj.numpy()[0], [0.2, 0.0, 0.0] - body_com, atol=1e-6
                )
                with wp.ScopedCapture() as capture:
                    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                model.joint_X_c.assign([wp.transform(wp.vec3(0.4, 0.0, 0.0), wp.quat_identity())])
                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(
                    solver._model_kamino.joints.F_r_Fj.numpy()[0], [0.4, 0.0, 0.0] - body_com, atol=1e-6
                )

    def setUp(self):
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.device = wp.get_device(test_context.device)

    def test_noop_flags_are_silent_and_do_not_mutate_newton_arrays(self):
        """No-op notifications are silent and leave Newton arrays untouched."""
        model = _build_revolute(limited=True)
        solver = SolverKamino(model)
        snapshot = _snapshot_model_arrays(model)
        noop_flags = (
            newton.ModelFlags.MODEL_PROPERTIES,
            newton.ModelFlags.BODY_PROPERTIES,
            newton.ModelFlags.BODY_INERTIAL_PROPERTIES,
            newton.ModelFlags.SHAPE_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES,
            newton.ModelFlags.ACTUATOR_PROPERTIES,
            newton.ModelFlags.CONSTRAINT_PROPERTIES,
            newton.ModelFlags.TENDON_PROPERTIES,
            newton.ModelFlags.PARTICLE_PROPERTIES,
        )

        for flag in noop_flags:
            with self.subTest(flag=flag.name):
                with self.assertNoLogs("newton", level="WARNING"):
                    solver.notify_model_changed(flag)
                _assert_model_arrays_unchanged(model, snapshot)

    def test_unknown_flags_warn_without_raising(self):
        """Unknown flags warn while leaving Newton arrays untouched."""
        model = _build_revolute(limited=True)
        solver = SolverKamino(model)
        snapshot = _snapshot_model_arrays(model)
        custom_flag = 1 << 20
        warning_message = f"SolverKamino.notify_model_changed: flags 0x{custom_flag:x} not yet supported"

        with self.assertLogs("newton", level="WARNING") as logs:
            solver.notify_model_changed(custom_flag)
            solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES | custom_flag)

        self.assertEqual([record.getMessage() for record in logs.records], [warning_message, warning_message])
        _assert_model_arrays_unchanged(model, snapshot)

    def test_lox_negative_joint_effort_limit_raises(self):
        """Reject negative effort limits when LOX validates model updates."""
        model = _build_revolute(
            dynamic=True,
            effort_limit=5.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        solver = SolverKamino(model, config=SolverKamino.Config(dynamics_solver="lox"))

        model.joint_effort_limit.fill_(-1.0)
        with self.assertRaisesRegex(ValueError, "Joint effort limits"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_aliased_properties_reference_newton(self):
        """Every aliased Newton array shares storage with Kamino, so in-place edits need no notify."""
        model = _build_revolute(limited=True)
        solver = SolverKamino(model)
        bodies = solver._model_kamino.bodies
        joints = solver._model_kamino.joints
        geoms = solver._model_kamino.geoms

        # (Newton model attribute, Kamino container, Kamino attribute) for each direct alias.
        # ``body_inv_mass`` and ``body_inv_inertia`` are intentionally excluded:
        # Kamino owns masked copies so it can zero KINEMATIC rows without
        # mutating the underlying Newton model.
        aliased_properties = [
            ("gravity", solver._model_kamino, "gravity"),
            ("body_mass", bodies, "m_i"),
            ("body_com", bodies, "i_r_com_i"),
            ("body_inertia", bodies, "i_I_i"),
            ("body_qd", bodies, "u_i_0"),
            ("joint_q", joints, "q_j_0"),
            ("joint_qd", joints, "dq_j_0"),
            ("joint_limit_lower", joints, "q_j_min"),
            ("joint_limit_upper", joints, "q_j_max"),
            ("joint_velocity_limit", joints, "dq_j_max"),
            ("joint_effort_limit", joints, "tau_j_max"),
            ("joint_armature", joints, "a_j"),
            ("joint_damping", joints, "b_j"),
            ("joint_target_ke", joints, "k_p_j"),
            ("joint_target_kd", joints, "k_d_j"),
            ("shape_scale", geoms, "params"),
            ("shape_collision_radius", geoms, "collision_radius"),
            ("shape_gap", geoms, "gap"),
            ("shape_margin", geoms, "margin"),
        ]

        for newton_name, container, kamino_name in aliased_properties:
            with self.subTest(property=newton_name):
                newton_array = getattr(model, newton_name)
                kamino_array = getattr(container, kamino_name)

                # Kamino references the exact same storage as Newton's array.
                self.assertEqual(kamino_array.ptr, newton_array.ptr)

                # In-place Newton edits are visible on the Kamino side without any notify call.
                perturbed = newton_array.numpy() + np.float32(1.0)
                newton_array.assign(perturbed)
                np.testing.assert_array_equal(kamino_array.numpy(), perturbed)

    def test_joint_transform_update(self):
        """Joint-property notifications recompute Kamino's parent and child frames."""
        model = _build_revolute(limited=True)
        solver = SolverKamino(model)
        joints = solver._model_kamino.joints

        parent_position = np.array([0.2, -0.1, 0.3], dtype=np.float32)
        child_position = np.array([-0.4, 0.5, 0.6], dtype=np.float32)
        parent_rotation = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), 0.4)
        child_rotation = wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), -0.35)
        model.joint_X_p.assign([wp.transformf(wp.vec3f(*parent_position), parent_rotation)])
        model.joint_X_c.assign([wp.transformf(wp.vec3f(*child_position), child_rotation)])

        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)

        body_com = model.body_com.numpy()[0]
        dof_start = model.joint_qd_start.numpy()[0]
        axis = model.joint_axis.numpy()[dof_start].astype(np.float32)
        R_parent = np.array(wp.quat_to_matrix(parent_rotation)).reshape(3, 3)
        R_child = np.array(wp.quat_to_matrix(child_rotation)).reshape(3, 3)
        X_Bj = joints.X_Bj.numpy()[0]
        X_Fj = joints.X_Fj.numpy()[0]
        hinge_axis = joints.d6_axes.numpy()["angular"][0].reshape(3, 3)[:, 0]

        np.testing.assert_allclose(joints.B_r_Bj.numpy()[0], parent_position, atol=1e-6)
        np.testing.assert_allclose(joints.F_r_Fj.numpy()[0], child_position - body_com, atol=1e-6)
        np.testing.assert_allclose(
            X_Bj @ hinge_axis,
            R_parent @ axis,
            atol=1e-6,
            err_msg="Parent-side hinge axis must equal R(q_pj) * joint axis",
        )
        np.testing.assert_allclose(
            X_Fj @ hinge_axis,
            R_child @ axis,
            atol=1e-6,
            err_msg="Child-side hinge axis must equal R(q_cj) * joint axis",
        )

    def test_joint_transform_update_redetects_redundant_kinematics(self):
        """Joint-property notifications detect again the redundant kinematic joint rows detected once."""
        builder = newton.ModelBuilder()
        builder.begin_world()
        bid = builder.add_link(label="link", mass=1.0, inertia=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        builder.add_joint_ball(parent=-1, child=bid, label="ball_0")
        anchor = wp.transformf(wp.vec3f(0.5, 0.0, 0.0), wp.quat_identity(dtype=wp.float32))
        with self.assertWarnsRegex(newton.NewtonWarning, "another joint already connects these bodies"):
            builder.add_joint_ball(parent=-1, child=bid, parent_xform=anchor, child_xform=anchor, label="ball_1")
        builder.end_world()

        for dynamics_solver, sparse in (("padmm", False), ("scc", False), ("scc", True)):
            with self.subTest(dynamics_solver=dynamics_solver, sparse=sparse):
                model = builder.finalize(device=self.device, skip_validation_joints=True)
                config = SolverKamino.Config(
                    dynamics_solver=dynamics_solver, sparse_dynamics=sparse, sparse_jacobian=sparse
                )
                config.scc.detect_redundant_kinematics = True
                config.padmm.redundant_kinematics_update = "once"
                solver = SolverKamino(model, config=config)
                solver_fd = solver._solver_kamino.solver_fd

                def shifted_rows(solver_fd=solver_fd, padmm=dynamics_solver == "padmm"):
                    if padmm:
                        return np.flatnonzero(solver_fd._redundant_joints.shifted.numpy()[0])
                    return np.flatnonzero(solver_fd.data.state.redundant_shifts.numpy()[0])

                # Anchors along X duplicate the X rows of the two ball joints
                np.testing.assert_array_equal(shifted_rows() % 3, [0])

                # Check that the detection again makes joint-property notifications not graphable
                self.assertFalse(solver.is_notify_model_changed_graphable(newton.ModelFlags.JOINT_PROPERTIES))

                # Step with joint efforts, which the solver aliases and the detection must keep
                state_in, state_out, control = model.state(), model.state(), model.control()
                control.joint_f.fill_(1.0)
                solver.step(state_in, state_out, control, contacts=None, dt=1e-3)

                # Anchors along Y duplicate their Y rows instead, while both X rows prevent rotations about Z
                anchor = wp.transformf(wp.vec3f(0.0, 0.5, 0.0), wp.quat_identity(dtype=wp.float32))
                model.joint_X_p.assign([model.joint_X_p.numpy()[0], anchor])
                model.joint_X_c.assign([model.joint_X_c.numpy()[0], anchor])
                solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                np.testing.assert_array_equal(shifted_rows() % 3, [1])
                np.testing.assert_array_equal(control.joint_f.numpy(), 1.0)

    def test_shape_transform_propagates(self):
        """Shape-property notifications refresh CoM-relative geometry offsets."""
        model = _build_revolute(body_com=wp.vec3f(0.1, -0.2, 0.3))
        solver = SolverKamino(model)
        geoms = solver._model_kamino.geoms
        shape_position = np.array([0.6, 0.4, -0.2], dtype=np.float32)
        shape_rotation = wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), 0.35)
        model.shape_transform.assign([wp.transformf(wp.vec3f(*shape_position), shape_rotation)])

        expected_offset = np.concatenate((shape_position - model.body_com.numpy()[0], np.array(shape_rotation)))

        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        np.testing.assert_allclose(geoms.offset.numpy()[0], expected_offset, atol=1e-6)

    def test_body_initial_state_propagates(self):
        """Body-property notifications refresh reset defaults without changing existing states."""
        model = _build_revolute(body_com=wp.vec3f(0.2, -0.1, 0.3))
        solver = SolverKamino(model)
        bodies = solver._model_kamino.bodies
        state = model.state()
        body_position = np.array([1.2, -0.4, 0.8], dtype=np.float32)
        body_rotation = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), 0.5)
        body_velocity = np.array([[1.0, 2.0, 3.0, -0.5, 0.25, 0.75]], dtype=np.float32)
        model.body_q.assign([wp.transformf(wp.vec3f(*body_position), body_rotation)])
        model.body_qd.assign(body_velocity)

        expected_com_position = body_position + np.array(
            wp.quat_rotate(body_rotation, wp.vec3f(*model.body_com.numpy()[0]))
        )
        expected_com_pose = np.concatenate((expected_com_position, np.array(body_rotation)))

        # Check Kamino's internal initial CoM states are updated.
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        np.testing.assert_allclose(bodies.q_i_0.numpy()[0], expected_com_pose, atol=1e-6)
        np.testing.assert_array_equal(bodies.u_i_0.numpy(), body_velocity)

        # Check that reset uses the new initial CoM pose.
        solver.reset(state)
        np.testing.assert_allclose(state.body_q.numpy(), model.body_q.numpy(), atol=1e-6)
        # We do not test body velocities here because they are currently reset to zero by the solver.

    def test_body_com_refreshes_derived_quantities(self):
        """Inertial-property notifications refresh all CoM-derived data."""
        model = _build_revolute(body_com=wp.vec3f(0.1, 0.2, -0.1))
        solver = SolverKamino(model)
        bodies = solver._model_kamino.bodies
        joints = solver._model_kamino.joints
        geoms = solver._model_kamino.geoms
        state = model.state()
        new_com = np.array([0.4, -0.3, 0.25], dtype=np.float32)
        model.body_com.assign([new_com])

        body_pose = model.body_q.numpy()[0]
        expected_com_position = body_pose[:3] + new_com
        expected_child_frame = model.joint_X_c.numpy()[0, :3] - new_com
        expected_geom_offset = model.shape_transform.numpy()[0, :3] - new_com

        # Check Kamino's internal initial CoM derived quantities are updated.
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        np.testing.assert_allclose(bodies.q_i_0.numpy()[0, :3], expected_com_position, atol=1e-6)
        # The parent frame is the world frame, so there is no position update
        np.testing.assert_allclose(joints.B_r_Bj.numpy()[0], model.joint_X_p.numpy()[0, :3], atol=1e-6)
        np.testing.assert_allclose(joints.F_r_Fj.numpy()[0], expected_child_frame, atol=1e-6)
        np.testing.assert_allclose(
            geoms.offset.numpy()[0, :3],
            expected_geom_offset,
            atol=1e-6,
        )

        # Reset goes through a body pose -> com pose -> body pose conversion. Check that the conversion is correct.
        solver.reset(state)
        np.testing.assert_allclose(state.body_q.numpy(), model.body_q.numpy(), atol=1e-6)

    def test_making_body_massless_raises(self):
        """Reject changing an initially massive body's inverse mass to zero.

        Zeroing both inverse mass and inertia crosses Kamino's immovability
        boundary at runtime, which would silently corrupt the baked masking
        and joint-culling layouts. The unified structural check surfaces this
        via :attr:`StructuralUpdateViolation.IMMOVABILITY_FLIP`.
        """
        model = _build_revolute()
        solver = SolverKamino(model)
        model.body_inv_mass.assign([0.0])
        model.body_inv_inertia.assign([wp.mat33f(0.0)])

        with self.assertRaisesRegex(RuntimeError, "immovability.*recreate SolverKamino"):
            solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

    def test_restoring_mass_on_massless_body_raises(self):
        """Reject giving a built-massless body finite inertia at runtime.

        The reverse of :meth:`test_making_body_massless_raises`: a body Kamino
        baked as immovable via zero inertia cannot recover finite inertia at
        runtime without recreating the solver, because its constraint rows
        and masked ``inv_m_i`` / ``inv_i_I_i`` entries were culled or zeroed
        at construction. Use a single body attached to world by a fixed joint
        so SolverKamino accepts the massless build (which it otherwise rejects
        for movable neighbors).
        """
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.begin_world()
        bid = builder.add_link(label="massless_root", mass=0.0, inertia=wp.mat33f(0.0))
        jid = builder.add_joint_fixed(parent=-1, child=bid)
        builder.add_articulation([jid])
        builder.end_world()
        model = builder.finalize()
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=False))

        inv_mass = model.body_inv_mass.numpy().copy()
        inv_inertia = model.body_inv_inertia.numpy().copy()
        inv_mass[bid] = 1.0
        inv_inertia[bid] = np.eye(3, dtype=np.float32)
        model.body_inv_mass.assign(inv_mass)
        model.body_inv_inertia.assign(inv_inertia)

        with self.assertRaisesRegex(RuntimeError, "immovability.*recreate SolverKamino"):
            solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

    def test_setting_kinematic_flag_raises(self):
        """Reject toggling KINEMATIC on a body that was dynamic at build."""
        model = _build_revolute()
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=False))
        flags = model.body_flags.numpy().copy()
        flags[0] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)

        with self.assertRaisesRegex(RuntimeError, "immovability.*recreate SolverKamino"):
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    def test_clearing_kinematic_flag_raises(self):
        """Reject clearing KINEMATIC on a body that was immovable at build.

        Root bodies are the only ones ``ModelBuilder`` lets us build as
        KINEMATIC directly, so use a single-body world attached to the world
        via a fixed joint.
        """
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.begin_world()
        bid = builder.add_link(
            label="kinematic_root",
            mass=1.0,
            inertia=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            is_kinematic=True,
        )
        jid = builder.add_joint_fixed(parent=-1, child=bid)
        builder.add_articulation([jid])
        builder.end_world()
        model = builder.finalize()
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=False))

        flags = model.body_flags.numpy().copy()
        flags[bid] &= ~int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)

        with self.assertRaisesRegex(RuntimeError, "immovability.*recreate SolverKamino"):
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    def test_massless_body_inertial_edit_allowed_below_threshold(self):
        """Non-topology-changing inertial edits are allowed and refresh Kamino's masked copies."""
        model = _build_revolute()
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=False))
        new_inv_mass = np.array([0.5], dtype=np.float32)
        new_inv_inertia = np.array([np.diag([2.0, 3.0, 4.0])], dtype=np.float32)
        model.body_inv_mass.assign(new_inv_mass)
        model.body_inv_inertia.assign(new_inv_inertia)

        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

        np.testing.assert_allclose(solver._model_kamino.bodies.inv_m_i.numpy(), new_inv_mass)
        np.testing.assert_allclose(solver._model_kamino.bodies.inv_i_I_i.numpy(), new_inv_inertia)

    def test_material_value_update_propagates(self):
        """Two shapes sharing one material can update it together and keep sharing it."""
        model = _build_revolute(shape_materials=((0.2, 0.1), (0.2, 0.1)))
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=True))
        materials = solver._model_kamino.materials
        material_pairs = solver._model_kamino.material_pairs
        arrays = (
            materials.restitution,
            materials.static_friction,
            materials.dynamic_friction,
            material_pairs.restitution,
            material_pairs.static_friction,
            material_pairs.dynamic_friction,
        )
        pointers = tuple(array.ptr for array in arrays)
        pair_values = tuple(array.numpy().copy() for array in arrays[3:])

        # mu_static holds its own value after finalize, so a single-coefficient update edits the pair.
        model.shape_material_mu.assign(np.array([0.4, 0.4], dtype=np.float32))
        model.shape_material_mu_static.assign(np.array([0.4, 0.4], dtype=np.float32))
        model.shape_material_restitution.assign(np.array([0.3, 0.3], dtype=np.float32))
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        self.assertEqual(tuple(array.ptr for array in arrays), pointers)
        np.testing.assert_allclose(materials.static_friction.numpy(), [DEFAULT_FRICTION, 0.4])
        np.testing.assert_allclose(materials.dynamic_friction.numpy(), [DEFAULT_FRICTION, 0.4])
        np.testing.assert_allclose(materials.restitution.numpy(), [DEFAULT_RESTITUTION, 0.3])
        for actual, expected in zip(arrays[3:], pair_values, strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected)

    def test_static_friction_update_propagates_on_its_own(self):
        """mu_static resolves to mu at finalize and is then updated independently of it."""
        model = _build_revolute(shape_materials=((0.2, 0.1), (0.2, 0.1)))
        np.testing.assert_allclose(model.shape_material_mu_static.numpy(), [0.2, 0.2])
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=True))
        materials = solver._model_kamino.materials
        self.assertEqual(len(set(solver._model_kamino.geoms.material.numpy().tolist())), 1)
        np.testing.assert_allclose(materials.static_friction.numpy(), [DEFAULT_FRICTION, 0.2])

        model.shape_material_mu_static.assign(np.array([0.5, 0.5], dtype=np.float32))
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        np.testing.assert_allclose(materials.static_friction.numpy(), [DEFAULT_FRICTION, 0.5])
        np.testing.assert_allclose(materials.dynamic_friction.numpy(), [DEFAULT_FRICTION, 0.2])

        model.shape_material_mu_static.assign(np.array([0.5, 0.6], dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, "different friction or restitution values"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    def test_default_material_update_propagates_to_default_pair(self):
        """Updating material zero keeps its explicit self-pair synchronized."""
        model = _build_revolute(shape_materials=((DEFAULT_FRICTION, DEFAULT_RESTITUTION),))
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=True))
        materials = solver._model_kamino.materials
        material_pairs = solver._model_kamino.material_pairs
        np.testing.assert_array_equal(solver._model_kamino.geoms.material.numpy(), [0])

        model.shape_material_mu.assign([0.4])
        model.shape_material_mu_static.assign([0.4])
        model.shape_material_restitution.assign([0.3])
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        np.testing.assert_allclose(materials.static_friction.numpy(), [0.4])
        np.testing.assert_allclose(materials.dynamic_friction.numpy(), [0.4])
        np.testing.assert_allclose(materials.restitution.numpy(), [0.3])
        np.testing.assert_allclose(material_pairs.static_friction.numpy(), [0.4])
        np.testing.assert_allclose(material_pairs.dynamic_friction.numpy(), [0.4])
        np.testing.assert_allclose(material_pairs.restitution.numpy(), [0.3])

    def test_material_ids_can_converge_to_same_values(self):
        """Distinct material IDs remain valid when their coefficients become equal."""
        model = _build_revolute(shape_materials=((0.2, 0.1), (0.6, 0.5)))
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=True))
        materials = solver._model_kamino.materials
        geoms = solver._model_kamino.geoms
        material_mapping = geoms.material.numpy().copy()

        model.shape_material_mu.assign(np.array([0.4, 0.4], dtype=np.float32))
        model.shape_material_mu_static.assign(np.array([0.4, 0.4], dtype=np.float32))
        model.shape_material_restitution.assign(np.array([0.3, 0.3], dtype=np.float32))
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        np.testing.assert_array_equal(geoms.material.numpy(), material_mapping)
        np.testing.assert_allclose(materials.static_friction.numpy(), [DEFAULT_FRICTION, 0.4, 0.4])
        np.testing.assert_allclose(materials.dynamic_friction.numpy(), [DEFAULT_FRICTION, 0.4, 0.4])
        np.testing.assert_allclose(materials.restitution.numpy(), [DEFAULT_RESTITUTION, 0.3, 0.3])

    def test_shape_without_material_is_ignored(self):
        """Shapes without a Kamino material mapping do not modify material tables."""
        model = _build_revolute(shape_materials=((0.2, 0.1),), has_shape_collision=False)
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=True))
        materials = solver._model_kamino.materials
        before = (
            materials.restitution.numpy().copy(),
            materials.static_friction.numpy().copy(),
            materials.dynamic_friction.numpy().copy(),
        )
        # Non-collidable shapes use -1 to indicate that they need no contact material.
        np.testing.assert_array_equal(solver._model_kamino.geoms.material.numpy(), [-1])
        model.shape_material_mu.assign([0.7])
        model.shape_material_restitution.assign([0.8])

        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        for actual, expected in zip(
            (materials.restitution, materials.static_friction, materials.dynamic_friction),
            before,
            strict=True,
        ):
            np.testing.assert_array_equal(actual.numpy(), expected)

    def test_material_structural_change_raises(self):
        """Two shapes sharing one material cannot update it to different values."""
        model = _build_revolute(shape_materials=((0.2, 0.1), (0.2, 0.1)))
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=True))
        materials = solver._model_kamino.materials
        before = (
            materials.restitution.numpy().copy(),
            materials.static_friction.numpy().copy(),
            materials.dynamic_friction.numpy().copy(),
        )
        model.shape_material_mu.assign(np.array([0.2, 0.4], dtype=np.float32))

        with self.assertRaisesRegex(RuntimeError, "recreate"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        for actual, expected in zip(
            (materials.restitution, materials.static_friction, materials.dynamic_friction),
            before,
            strict=True,
        ):
            np.testing.assert_array_equal(actual.numpy(), expected)

    def test_external_collisions_allow_material_structural_change(self):
        """Allow per-shape material changes when using external Newton collisions."""
        model = _build_revolute(shape_materials=((0.2, 0.1), (0.2, 0.1)))
        solver = SolverKamino(model, SolverKamino.Config(use_collision_detector=False))
        materials = solver._model_kamino.materials
        before = (
            materials.restitution.numpy().copy(),
            materials.static_friction.numpy().copy(),
            materials.dynamic_friction.numpy().copy(),
        )
        updated_friction = np.array([0.2, 0.4], dtype=np.float32)
        updated_restitution = np.array([0.1, 0.3], dtype=np.float32)
        model.shape_material_mu.assign(updated_friction)
        model.shape_material_restitution.assign(updated_restitution)

        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        np.testing.assert_array_equal(model.shape_material_mu.numpy(), updated_friction)
        np.testing.assert_array_equal(model.shape_material_restitution.numpy(), updated_restitution)
        for actual, expected in zip(
            (materials.restitution, materials.static_friction, materials.dynamic_friction),
            before,
            strict=True,
        ):
            np.testing.assert_array_equal(actual.numpy(), expected)

    def test_dynamic_constraint_toggle_raises(self):
        """Adding or removing a joint's dynamic constraints requires solver recreation."""
        for built_dynamic in (False, True):
            with self.subTest(built_dynamic=built_dynamic):
                model = _build_revolute(dynamic=built_dynamic)
                solver = SolverKamino(model)
                built = solver._model_kamino.joints.num_dynamic_cts.numpy()[0] > 0
                self.assertEqual(built, built_dynamic)

                value = np.float32(0.0 if built_dynamic else 1.0)
                model.joint_armature.assign([value])
                model.joint_damping.assign([value])
                model.joint_target_ke.assign([value])
                model.joint_target_kd.assign([value])

                for flag in (newton.ModelFlags.JOINT_DOF_PROPERTIES, newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES):
                    with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, "recreate"):
                        solver.notify_model_changed(flag)

    def test_dynamic_coefficient_edit_is_allowed(self):
        """Dynamic coefficient edits are allowed while the dynamic predicate stays true."""
        model = _build_revolute(dynamic=True)
        solver = SolverKamino(model)
        model.joint_target_ke.assign([np.float32(2.0)])

        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_effort_limit_value_edit_is_allowed(self):
        """Allow finite effort-limit edits that preserve implicit-PD row topology."""
        model = _build_revolute(
            actuator_mode=newton.JointTargetMode.POSITION,
            effort_limit=1.0,
            target_ke=100.0,
        )
        solver = SolverKamino(model)
        model.joint_effort_limit.assign([0.25])

        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_effort_limit_finiteness_change_raises(self):
        """Reject effort-limit edits that change implicit-PD row topology."""
        for initial_limit, updated_limit in ((1.0, math.inf), (math.inf, 1.0)):
            with self.subTest(initial_limit=initial_limit, updated_limit=updated_limit):
                model = _build_revolute(
                    actuator_mode=newton.JointTargetMode.POSITION,
                    effort_limit=initial_limit,
                    target_ke=100.0,
                )
                solver = SolverKamino(model)
                model.joint_effort_limit.assign([updated_limit])

                with self.assertRaisesRegex(RuntimeError, "joint dynamics allocation"):
                    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_zero_gains_remove_effort_row_raises(self):
        """Reject gain edits that remove an implicit-PD effort row."""
        for initial_gain, updated_gain in ((100.0, 0.0),):
            with self.subTest(initial_gain=initial_gain, updated_gain=updated_gain):
                model = _build_revolute(
                    actuator_mode=newton.JointTargetMode.POSITION,
                    effort_limit=1.0,
                    target_ke=initial_gain,
                )
                solver = SolverKamino(model)
                model.joint_target_ke.assign([updated_gain])
                model.joint_target_kd.assign([0.0])

                with self.assertRaisesRegex(RuntimeError, "effort-limit allocation"):
                    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_effort_row_removal_via_actuator_mode_raises(self):
        """Reject actuator-mode edits that add or remove an effort row."""
        modes = (
            (newton.JointTargetMode.POSITION, newton.JointTargetMode.EFFORT),
            (newton.JointTargetMode.EFFORT, newton.JointTargetMode.POSITION),
        )
        for initial_mode, updated_mode in modes:
            with self.subTest(initial_mode=initial_mode, updated_mode=updated_mode):
                model = _build_revolute(
                    actuator_mode=initial_mode,
                    effort_limit=1.0,
                    target_ke=100.0,
                )
                solver = SolverKamino(model)
                model.joint_target_mode.assign([updated_mode])

                with self.assertRaisesRegex(RuntimeError, "effort-limit allocation"):
                    solver.notify_model_changed(newton.ModelFlags.ACTUATOR_PROPERTIES)

    def test_moving_dynamic_row_between_dofs_raises(self):
        """Reject moving a dynamic row between axes without changing its count."""
        model, gimbal = _build_gimbal(
            [
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, armature=1.0),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z),
            ]
        )
        solver = SolverKamino(model)
        dof_start = model.joint_qd_start.numpy()[gimbal]
        armature = model.joint_armature.numpy()
        armature[dof_start : dof_start + 3] = [0.0, 1.0, 0.0]
        model.joint_armature.assign(armature)

        with self.assertRaisesRegex(RuntimeError, "joint dynamics allocation"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_unbounded_implicit_pd_coefficient_edit_is_allowed(self):
        """Allow an unbounded implicit-PD gain edit that preserves its dynamic row."""
        model, gimbal = _build_gimbal(
            [
                newton.ModelBuilder.JointDofConfig(
                    axis=newton.Axis.X,
                    effort_limit=math.inf,
                    target_ke=10.0,
                    actuator_mode=newton.JointTargetMode.POSITION,
                ),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z),
            ]
        )
        solver = SolverKamino(model)
        dof_start = model.joint_qd_start.numpy()[gimbal]
        target_ke = model.joint_target_ke.numpy()
        target_ke[dof_start] = 20.0
        model.joint_target_ke.assign(target_ke)

        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_joint_friction_value_edit_is_allowed(self):
        """Allow friction edits when bounded rows were allocated at construction."""
        model = _build_revolute(friction=1.0)
        solver = SolverKamino(model, SolverKamino.Config(dynamics_solver="padmm"))
        model.joint_friction.assign([2.0])
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        self.assertEqual(float(solver._model_kamino.joints.f_j.numpy()[0]), 2.0)

        model.joint_friction.assign([0.0])
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        self.assertEqual(float(solver._model_kamino.joints.f_j.numpy()[0]), 0.0)

    def test_enabling_joint_friction_raises(self):
        """Reject enabling friction when no bounded rows were allocated."""
        model = _build_revolute(friction=0.0)
        solver = SolverKamino(model, SolverKamino.Config(dynamics_solver="padmm"))
        model.joint_friction.assign([1.0])

        for flag in (
            newton.ModelFlags.JOINT_DOF_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, "joint friction allocation"):
                solver.notify_model_changed(flag)

    def test_force_flag_checks_damping_allocation(self):
        """Reject damping edits that require new dynamic constraint rows with the narrow flag."""
        model = _build_revolute()
        solver = SolverKamino(model)
        model.joint_damping.fill_(1.0)
        with self.assertRaisesRegex(RuntimeError, "joint dynamics allocation"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    def test_enabling_friction_on_unallocated_axis_raises(self):
        """Reject friction enabled on an axis without a preallocated row."""
        model, gimbal = _build_gimbal(
            [
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, friction=1.0),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z),
            ]
        )
        solver = SolverKamino(model, SolverKamino.Config(dynamics_solver="padmm"))
        dof_start = model.joint_qd_start.numpy()[gimbal]
        friction = model.joint_friction.numpy()
        friction[dof_start + 1] = 1.0
        model.joint_friction.assign(friction)

        with self.assertRaisesRegex(RuntimeError, "joint friction allocation"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_limit_finiteness_change_raises(self):
        """Limit capacity changes require solver recreation."""
        for built_limited in (False, True):
            with self.subTest(built_limited=built_limited):
                model = _build_revolute(limited=built_limited)
                solver = SolverKamino(model)
                if built_limited:
                    model.joint_limit_lower.assign([solver._kamino.JOINT_QMIN])
                    model.joint_limit_upper.assign([solver._kamino.JOINT_QMAX])
                else:
                    model.joint_limit_lower.assign([np.float32(-1.0)])

                with self.assertRaisesRegex(RuntimeError, "recreate"):
                    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_limit_value_edit_is_allowed(self):
        """Finite limit value edits are allowed while limit capacity stays unchanged."""
        model = _build_revolute(limited=True)
        solver = SolverKamino(model)
        model.joint_limit_lower.assign([np.float32(-0.5)])

        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_nonorthogonal_gimbal_axes_raise(self):
        """Reject nonorthogonal gimbal axes when DoF properties are updated."""
        model, gimbal = _build_gimbal()
        solver = SolverKamino(model)
        qd_start = model.joint_qd_start.numpy()[gimbal]
        axes = model.joint_axis.numpy()
        axes[qd_start + 1] = [1.0, 0.0, 0.0]
        model.joint_axis.assign(axes)

        with self.assertRaisesRegex(ValueError, "D6 axes must be unit length and orthogonal"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_gimbal_handedness_change_updates_basis(self):
        """Refresh D6 basis metadata when an orthonormal angular basis flips handedness."""
        model, gimbal = _build_gimbal()
        solver = SolverKamino(model)
        qd_start = model.joint_qd_start.numpy()[gimbal]
        axes = model.joint_axis.numpy()
        axes[qd_start + 2] = -axes[qd_start + 2]
        model.joint_axis.assign(axes)

        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        self.assertEqual(solver._model_kamino.joints.d6_axes.numpy()["third_axis_sign"][gimbal], -1.0)

    def test_actuation_mode_change_raises(self):
        """Actuation type changes between active and passive raise under either relevant model flag."""
        modes = (
            (newton.JointTargetMode.NONE, newton.JointTargetMode.POSITION),
            (newton.JointTargetMode.POSITION, newton.JointTargetMode.NONE),
        )
        flags = (
            newton.ModelFlags.ACTUATOR_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_PROPERTIES,
        )
        for built_mode, changed_mode in modes:
            for flag in flags:
                with self.subTest(built_mode=built_mode, changed_mode=changed_mode, flag=flag.name):
                    model = _build_revolute(actuator_mode=built_mode)
                    solver = SolverKamino(model)
                    model.joint_target_mode.assign([int(changed_mode)])

                    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
                    with self.assertRaisesRegex(RuntimeError, "recreate"):
                        solver.notify_model_changed(flag)

    def test_active_actuation_mode_change_is_allowed(self):
        """Active mode changes propagate when the actuation partition is unchanged."""
        modes = (
            (newton.JointTargetMode.POSITION, newton.JointTargetMode.VELOCITY),
            (newton.JointTargetMode.VELOCITY, newton.JointTargetMode.POSITION),
        )
        flags = (
            newton.ModelFlags.ACTUATOR_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_PROPERTIES,
        )
        for built_mode, changed_mode in modes:
            for flag in flags:
                with self.subTest(built_mode=built_mode, changed_mode=changed_mode, flag=flag.name):
                    model = _build_revolute(dynamic=True, actuator_mode=built_mode)
                    solver = SolverKamino(model)
                    model.joint_target_mode.assign([int(changed_mode)])

                    solver.notify_model_changed(flag)

                    expected = solver._kamino.JointActuationType.from_newton(changed_mode)
                    self.assertEqual(solver._model_kamino.joints.act_type.numpy()[0], expected)

    def test_per_dof_active_mode_changes_refresh_kamino_modes(self):
        """Refresh each DoF actuation mode while retaining an active joint partition."""
        model, gimbal = _build_gimbal()
        dof_start = model.joint_qd_start.numpy()[gimbal]
        target_modes = model.joint_target_mode.numpy()
        target_modes[dof_start : dof_start + 3] = [
            newton.JointTargetMode.POSITION,
            newton.JointTargetMode.VELOCITY,
            newton.JointTargetMode.EFFORT,
        ]
        model.joint_target_mode.assign(target_modes)
        gains = np.ones(3, dtype=np.float32)
        model.joint_target_ke.assign(gains)
        model.joint_target_kd.assign(gains)
        solver = SolverKamino(model)

        target_modes[dof_start : dof_start + 3] = [
            newton.JointTargetMode.VELOCITY,
            newton.JointTargetMode.POSITION,
            newton.JointTargetMode.EFFORT,
        ]
        model.joint_target_mode.assign(target_modes)
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

        np.testing.assert_array_equal(
            solver._model_kamino.joints.dof_act_types.numpy()[dof_start : dof_start + 3],
            [
                solver._kamino.JointActuationType.VELOCITY,
                solver._kamino.JointActuationType.POSITION,
                solver._kamino.JointActuationType.FORCE,
            ],
        )
        self.assertEqual(
            solver._model_kamino.joints.act_type.numpy()[gimbal],
            solver._kamino.JointActuationType.VELOCITY,
        )

    def test_fk_joint_frame_changes_propagate(self):
        """Joint and CoM notifications propagate to FK-owned frames."""
        model = _build_revolute(actuator_mode=newton.JointTargetMode.POSITION)
        solver = SolverKamino(
            model,
            SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
        )
        fk = solver._solver_kamino.solver_fk

        model.joint_X_p.assign(
            [wp.transformf(wp.vec3f(0.2, -0.1, 0.3), wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), 0.4))]
        )
        model.joint_X_c.assign(
            [wp.transformf(wp.vec3f(-0.4, 0.5, 0.6), wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), -0.35))]
        )
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)

        model.body_com.assign([wp.vec3f(0.1, -0.2, 0.15)])
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)

        fk_joint = int(np.flatnonzero(fk.data.joints.source_id.numpy() == 0)[0])
        joints = solver._model_kamino.joints
        for fk_values, model_values in (
            (fk.data.joints.B_r_Bj, joints.B_r_Bj),
            (fk.data.joints.F_r_Fj, joints.F_r_Fj),
            (fk.data.joints.X_Bj, joints.X_Bj),
            (fk.data.joints.X_Fj, joints.X_Fj),
        ):
            np.testing.assert_allclose(fk_values.numpy()[fk_joint], model_values.numpy()[0], atol=1e-6)

    def test_fk_base_pose_changes_propagate(self):
        """Body-pose notifications propagate to the default synthetic FK base pose."""
        model = _build_free_body()
        solver = SolverKamino(
            model,
            SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
        )
        fk = solver._solver_kamino.solver_fk
        new_pose = wp.transformf(
            wp.vec3f(0.3, -0.4, 1.5),
            wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), 0.25),
        )
        model.body_q.assign([new_pose])

        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

        np.testing.assert_allclose(
            fk.data.problem.base_q_default.numpy()[0],
            solver._model_kamino.bodies.q_i_0.numpy()[0],
            atol=1e-6,
        )

    def test_fk_explicit_base_pose_changes_propagate(self):
        """Joint-property notifications refresh an explicit FK base pose."""
        model = _build_free_root()
        solver = SolverKamino(
            model,
            SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
        )
        fk = solver._solver_kamino.solver_fk
        new_pose = wp.transformf(
            wp.vec3f(0.3, -0.4, 1.5),
            wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), 0.25),
        )
        model.joint_q.assign(np.asarray(new_pose))

        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)

        np.testing.assert_allclose(
            fk.data.problem.base_q_default.numpy()[0],
            np.asarray(new_pose),
            atol=1e-6,
        )

    def test_fk_actuation_partition_change_raises(self):
        """Runtime FK override edits cannot change the FK buffer layout."""
        for flag in (newton.ModelFlags.ACTUATOR_PROPERTIES, newton.ModelFlags.JOINT_DOF_PROPERTIES):
            with self.subTest(flag=flag.name):
                model = _build_revolute(
                    actuator_mode=newton.JointTargetMode.POSITION,
                    fk_actuation_flag=1,
                )
                solver = SolverKamino(
                    model,
                    SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
                )
                model.fk_actuation_flag.assign([0])

                with self.assertRaisesRegex(RuntimeError, "actuated vs passive status.*recreate"):
                    solver.notify_model_changed(flag)

    def test_fk_base_joint_override_change_is_allowed(self):
        """FK overrides do not affect explicit base joints replaced by free joints."""
        for flag in (newton.ModelFlags.ACTUATOR_PROPERTIES, newton.ModelFlags.JOINT_DOF_PROPERTIES):
            with self.subTest(flag=flag.name):
                model = _build_free_root(fk_actuation_flag=0)
                solver = SolverKamino(
                    model,
                    SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
                )
                fk = solver._solver_kamino.solver_fk
                model.fk_actuation_flag.assign([1])

                solver.notify_model_changed(flag)

                self.assertEqual(fk.data.joints.act_type.numpy()[0], solver._kamino.JointActuationType.FORCE)

    def test_equivalent_fk_actuation_override_change_is_allowed(self):
        """Raw FK override changes are allowed when effective actuation is unchanged."""
        model = _build_revolute(
            actuator_mode=newton.JointTargetMode.POSITION,
            fk_actuation_flag=1,
        )
        solver = SolverKamino(
            model,
            SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
        )
        fk = solver._solver_kamino.solver_fk
        model.fk_actuation_flag.assign([-1])

        solver.notify_model_changed(newton.ModelFlags.ACTUATOR_PROPERTIES)

        fk_joint = int(np.flatnonzero(fk.data.joints.source_id.numpy() == 0)[0])
        self.assertNotEqual(
            fk.data.joints.act_type.numpy()[fk_joint],
            solver._kamino.JointActuationType.PASSIVE,
        )

    def test_invalid_fk_actuation_override_raises(self):
        """Runtime FK overrides accept only the documented -1, 0, and 1 values."""
        models = (
            _build_revolute(
                actuator_mode=newton.JointTargetMode.POSITION,
                fk_actuation_flag=1,
            ),
            _build_free_root(fk_actuation_flag=0),
        )
        for model in models:
            with self.subTest(joint_type=newton.JointType(model.joint_type.numpy()[0]).name):
                solver = SolverKamino(
                    model,
                    SolverKamino.Config(use_fk_solver=True, use_collision_detector=False),
                )
                model.fk_actuation_flag.assign([2])

                with self.assertRaisesRegex(ValueError, "Invalid FK actuation flag"):
                    solver.notify_model_changed(newton.ModelFlags.ACTUATOR_PROPERTIES)

    def test_fk_reset_matches_fresh_solver_after_joint_update(self):
        """An FK reset after notify matches a solver built from the updated model."""
        model = _build_revolute(actuator_mode=newton.JointTargetMode.POSITION)
        config = SolverKamino.Config(use_fk_solver=True, use_collision_detector=False)
        solver = SolverKamino(model, config)
        model.joint_X_c.assign(
            [wp.transformf(wp.vec3f(0.2, 0.1, -0.15), wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), 0.2))]
        )
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        reference = SolverKamino(model, SolverKamino.Config(use_fk_solver=True, use_collision_detector=False))
        actuator_q = wp.array([0.35], dtype=wp.float32, device=model.device)
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromActuatorQ(actuator_q),
        )
        state = model.state()
        reference_state = model.state()

        solver.reset(state, config=reset_config)
        reference.reset(reference_state, config=reset_config)

        np.testing.assert_allclose(state.body_q.numpy(), reference_state.body_q.numpy(), atol=1e-5)

    def test_invalid_actuation_mode_raises_before_update(self):
        """Invalid target modes do not mutate Kamino's actuation table."""
        model = _build_revolute(actuator_mode=newton.JointTargetMode.POSITION)
        solver = SolverKamino(model)
        before = solver._model_kamino.joints.act_type.numpy().copy()
        model.joint_target_mode.assign([99])

        with self.assertRaisesRegex(ValueError, "Unsupported joint target mode"):
            solver.notify_model_changed(newton.ModelFlags.ACTUATOR_PROPERTIES)

        np.testing.assert_array_equal(solver._model_kamino.joints.act_type.numpy(), before)

    def test_missing_implicit_pd_gain_raises(self):
        """Reject implicit-PD target modes without an effective gain at construction."""
        cases = (
            (newton.JointTargetMode.POSITION, 0.0, 0.0),
            (newton.JointTargetMode.VELOCITY, 1.0, 0.0),
        )
        for mode, ke, kd in cases:
            with self.subTest(mode=mode.name):
                model = _build_revolute(actuator_mode=mode, target_ke=ke, target_kd=kd)
                with self.assertRaisesRegex(ValueError, rf"{mode.name} requires a non-zero gain \(DoF=0\)"):
                    SolverKamino(model)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main()
