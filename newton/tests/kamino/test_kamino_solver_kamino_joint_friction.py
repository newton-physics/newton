# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for Coulomb joint friction in SolverKamino."""

import unittest
from itertools import product
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton._src.solvers.kamino.config as kamino_config
from newton._src.solvers.kamino._src.linalg.factorize.llt_blocked_rcm import make_llt_blocked_rcm_solve_kernel
from newton._src.solvers.kamino._src.solvers.scc.response import make_response_kernel
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.solver_configs import (
    KAMINO_CONFIGS,
    PADMM_CONFIG_NAMES,
    make_padmm_dense_config,
    make_padmm_sparse_config,
    make_padmm_sparse_fused_config,
    make_scc_sparse_config,
    make_single_iteration_config,
    solve_variants,
)
from newton.tests.unittest_utils import NewtonTestCase

_BODY_MASS = 1.0
_BODY_PRINCIPAL_INERTIA = 1.0
_BODY_COM_X = 0.5
_EFFECTIVE_JOINT_INERTIA = _BODY_PRINCIPAL_INERTIA + _BODY_MASS * _BODY_COM_X**2
DT = 0.01


def _build_revolute(friction: float | None, **kwargs) -> newton.Model:
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    _add_revolute(builder, friction, **kwargs)
    return builder.finalize()


def _add_revolute(
    builder: newton.ModelBuilder,
    friction: float | None,
    *,
    armature: float = 0.0,
    limit: tuple[float, float] | None = None,
    target_ke: float = 0.0,
    target_kd: float = 0.0,
):
    builder.begin_world()
    body = builder.add_link(
        mass=_BODY_MASS,
        inertia=[
            _BODY_PRINCIPAL_INERTIA,
            0.0,
            0.0,
            0.0,
            _BODY_PRINCIPAL_INERTIA,
            0.0,
            0.0,
            0.0,
            _BODY_PRINCIPAL_INERTIA,
        ],
        com=wp.vec3f(_BODY_COM_X, 0.0, 0.0),
        lock_inertia=True,
    )
    joint = builder.add_joint_revolute(
        -1,
        body,
        axis=newton.Axis.Y,
        friction=friction,
        armature=armature,
        limit_lower=limit[0] if limit else None,
        limit_upper=limit[1] if limit else None,
        target_ke=target_ke,
        target_kd=target_kd,
        actuator_mode=newton.JointTargetMode.POSITION if target_ke > 0.0 else newton.JointTargetMode.NONE,
    )
    builder.add_articulation([joint])
    builder.end_world()


def _initialize_state(model: newton.Model, q: float | np.ndarray = 0.0, qd: float | np.ndarray = 0.0) -> newton.State:
    """Initialize generalized and maximal state consistently."""
    model.joint_q.assign(np.broadcast_to(q, model.joint_coord_count).copy())
    model.joint_qd.assign(np.broadcast_to(qd, model.joint_dof_count).copy())
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return state


@wp.kernel
def _record_joint_friction(
    q: wp.array[wp.float32],
    qd: wp.array[wp.float32],
    friction: wp.array[wp.float32],
    step: int,
    trajectory: wp.array2d[wp.vec3],
):
    joint = wp.tid()
    trajectory[step, joint] = wp.vec3(q[joint], qd[joint], friction[joint])


def _rollout(
    solver: SolverKamino,
    model: newton.Model,
    state_in: newton.State,
    *,
    steps: int,
    dt: float,
    control: newton.Control | None = None,
    joint_force: float | None = None,
    wrench_step: int | None = None,
    wrench_rtol: float = 2.0e-3,
    wrench_atol: float = 5.0e-4,
) -> tuple[newton.State, np.ndarray, np.ndarray, np.ndarray]:
    """Advance a model and record its revolute coordinate, velocity, and friction torque.

    The parent wrench of step ``wrench_step``, by default the last, is checked against the
    change in angular momentum over that step. The bodies must have isotropic inertia.
    """
    wrench_step = steps - 1 if wrench_step is None else wrench_step
    state_out = model.state()
    if joint_force is not None:
        control = model.control() if control is None else control
        control.joint_f.assign([joint_force])
    observables = solver.observables({SolverKamino.ObservableKind.BODY_PARENT_F})
    trajectory = wp.empty((steps, model.joint_count), dtype=wp.vec3, device=model.device)
    for step in range(steps):
        solver.step(
            state_in,
            state_out,
            control=control,
            contacts=None,
            dt=dt,
            observables=observables if step == wrench_step else None,
        )
        if step == wrench_step:
            # The joint is the only source of torque about the center of mass.
            inertia = model.body_inertia.numpy()[:, 0, 0]
            acceleration = (state_out.body_qd.numpy()[:, 3:6] - state_in.body_qd.numpy()[:, 3:6]) / dt
            np.testing.assert_allclose(
                observables.body_parent_f.numpy()[:, 3:6],
                inertia[:, None] * acceleration,
                rtol=wrench_rtol,
                atol=wrench_atol,
            )
        state_in, state_out = state_out, state_in
        wp.launch(
            _record_joint_friction,
            dim=model.joint_count,
            inputs=[state_in.joint_q, state_in.joint_qd, solver._solver_kamino.data.joints.lambda_f_j, step],
            outputs=[trajectory],
            device=model.device,
        )
    values = trajectory.numpy()
    return state_in, values[:, :, 0], values[:, :, 1], values[:, :, 2]


def _run_spin_down_test(
    test_case: unittest.TestCase,
    config_name: str,
    config: SolverKamino.Config,
) -> None:
    """Verify spin-down behavior for a Kamino configuration."""
    friction = 2.0
    cases = [(armature, direction) for armature in (0.0, 1.0) for direction in (-1.0, 1.0)]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverKamino.register_custom_attributes(builder)
    for armature, _ in cases:
        _add_revolute(builder, friction, armature=armature)
    model = builder.finalize()
    solver = SolverKamino(model, config)
    decrements = np.array([DT * friction / (_EFFECTIVE_JOINT_INERTIA + armature) for armature, _ in cases])
    initial_velocities = np.array(
        [direction * 20 * decrement for (_, direction), decrement in zip(cases, decrements, strict=True)]
    )
    spin_down_steps = np.ceil(np.abs(initial_velocities) / decrements).astype(int)
    state = _initialize_state(model, qd=initial_velocities)
    _, coordinates, velocities, _ = _rollout(solver, model, state, steps=int(max(spin_down_steps)) + 20, dt=DT)

    for world, ((armature, direction), decrement, steps) in enumerate(
        zip(cases, decrements, spin_down_steps, strict=True)
    ):
        with test_case.subTest(
            config=config_name,
            armature=armature,
            use_acceleration=config.padmm.use_acceleration,
            direction=direction,
        ):
            expected = direction * np.maximum(abs(initial_velocities[world]) - decrement * np.arange(1, steps + 1), 0.0)
            np.testing.assert_allclose(velocities[:steps, world], expected, atol=3.0e-4, rtol=0.0)
            # Velocity very close to sticking at final spin down step, and sticking after that.
            np.testing.assert_allclose(velocities[steps - 1, world], 0.0, atol=2.0e-5)
            np.testing.assert_allclose(velocities[steps : steps + 20, world], 0.0, atol=1.0e-6)
            np.testing.assert_allclose(
                coordinates[steps : steps + 20, world], coordinates[steps - 1, world], atol=1.0e-6
            )


def _run_hold_and_breakaway_test(
    test_case: unittest.TestCase,
    config_name: str,
    config: SolverKamino.Config,
) -> None:
    """Verify static friction holding and breakaway."""
    friction = 2.0
    cases = [
        (armature, direction, control_type)
        for armature in (0.0, 1.0)
        for direction in (-1.0, 1.0)
        for control_type in ("feedforward", "PD")
    ]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverKamino.register_custom_attributes(builder)
    for armature, _, control_type in cases:
        _add_revolute(
            builder,
            friction,
            armature=armature,
            target_ke=10.0 if control_type == "PD" else 0.0,
            target_kd=1.0 if control_type == "PD" else 0.0,
        )
    model = builder.finalize()
    solver = SolverKamino(model, config)
    state = _initialize_state(model)
    control = model.control()
    directions = np.array([direction for _, direction, _ in cases])
    is_pd = np.array([control_type == "PD" for _, _, control_type in cases])
    for torque, steps in ((0.5, 1), (1.0, 1), (1.5, 1), (friction + 10.0, 10)):
        applied_torques = directions * torque
        control.joint_f.assign(np.where(is_pd, 0.0, applied_torques))
        control.joint_target_q.assign(np.where(is_pd, applied_torques / 10.0, 0.0))
        state, _, velocities, friction_torques = _rollout(solver, model, state, steps=steps, dt=DT, control=control)
        for world, (armature, direction, control_type) in enumerate(cases):
            with test_case.subTest(
                config=config_name,
                armature=armature,
                use_acceleration=config.padmm.use_acceleration,
                direction=direction,
                control_type=control_type,
                torque=torque,
            ):
                if torque < friction:
                    test_case.assertAlmostEqual(friction_torques[-1, world], -applied_torques[world], delta=1.0e-3)
                    test_case.assertAlmostEqual(velocities[-1, world], 0.0, delta=1e-6)
                else:
                    np.testing.assert_allclose(friction_torques[:, world], -direction * friction, atol=2.0e-4, rtol=0.0)
                    test_case.assertTrue(np.all(direction * velocities[1:, world] > 0.0))


class TestSolverKaminoJointFriction(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_convert_newton_joint_friction(self):
        """Map positive friction to a bounded row and no friction to none."""
        for friction, num_friction_cts in ((2.0, 1), (0.0, 0), (None, 0)):
            with self.subTest(friction=friction):
                model = _build_revolute(friction)
                solver = SolverKamino(model, make_padmm_dense_config())
                kamino = solver._model_kamino
                self.assertIs(kamino.joints.f_j, model.joint_friction)
                self.assertEqual(kamino.size.sum_of_num_dynamic_joint_cts, 0)
                self.assertEqual(kamino.size.sum_of_num_friction_joint_cts, num_friction_cts)
                self.assertEqual(kamino.size.sum_of_num_bounded_joint_cts, num_friction_cts)
                np.testing.assert_array_equal(kamino.info.num_joint_friction_cts.numpy(), [num_friction_cts])
                np.testing.assert_array_equal(kamino.info.num_joint_bounded_cts.numpy(), [num_friction_cts])
                if num_friction_cts:
                    self.assertEqual(
                        int(kamino.info.joint_friction_cts_group_offset.numpy()[0]),
                        int(kamino.info.num_joint_bilateral_cts.numpy()[0]),
                    )
                    np.testing.assert_array_equal(
                        kamino.info.joint_friction_cts_offset.numpy(),
                        kamino.info.joint_bounded_cts_offset.numpy(),
                    )
                    np.testing.assert_array_equal(
                        kamino.info.joint_friction_cts_group_offset.numpy(),
                        kamino.info.joint_bounded_cts_group_offset.numpy(),
                    )

    def test_ignore_free_joint_friction(self):
        """Ignore friction values attached to a free joint."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.begin_world()
        body = builder.add_link()
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        builder.end_world()
        model = builder.finalize()
        model.joint_friction.fill_(1.0)
        with self.assertLogs("root", level="WARNING") as logs:
            solver = SolverKamino(model, make_padmm_dense_config())
        self.assertTrue(any("Ignoring joint friction on FREE joint" in record.getMessage() for record in logs.records))
        self.assertEqual(solver._model_kamino.size.sum_of_num_friction_joint_cts, 0)
        self.assertEqual(solver._model_kamino.size.sum_of_num_bounded_joint_cts, 0)

    @mock.patch(
        "newton._src.solvers.kamino._src.solvers.scc.sparse.make_response_kernel",
        wraps=make_response_kernel,
    )
    def test_compact_schur_friction_spin_down(self, response_kernel):
        """Preserve analytical friction through compact Schur spin-down and reversals."""
        self._check_compact_schur_friction(response_kernel, omega=1.0, max_iterations=8)

    @mock.patch(
        "newton._src.solvers.kamino._src.solvers.scc.sparse.make_response_kernel",
        wraps=make_response_kernel,
    )
    def test_compact_schur_friction_stationarity(self, response_kernel):
        """Stop relaxed sticking solves at tolerance without weakening friction."""
        self._check_compact_schur_friction(response_kernel, omega=0.5, max_iterations=32)

    @mock.patch(
        "newton._src.solvers.kamino._src.solvers.scc.sparse.make_llt_blocked_rcm_solve_kernel",
        wraps=make_llt_blocked_rcm_solve_kernel,
    )
    @mock.patch(
        "newton._src.solvers.kamino._src.solvers.scc.sparse.make_response_kernel",
        wraps=make_response_kernel,
    )
    def test_compact_schur_reuse_forward(self, response_kernel, solve_kernel):
        """Preserve analytical friction when reusing a forward-solved RHS."""
        self._check_compact_schur_friction(response_kernel, omega=1.0, max_iterations=8, joint_counts=(137,))
        if wp.get_device(test_context.device).is_cuda:
            self.assertIn(mock.call(32, False), solve_kernel.call_args_list)
            self.assertIn(mock.call(32, True, False), solve_kernel.call_args_list)

    def _check_compact_schur_friction(self, response_kernel, omega, max_iterations, joint_counts=(137, 9)):
        """Preserve spin-down, sticking, and reversals across ragged friction strengths."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        joint_count = sum(joint_counts)
        frictions = np.resize(np.array([0.02, 0.2, 2.0, 20.0]), joint_count)
        joint_index = 0
        for count in joint_counts:
            builder.begin_world()
            for _ in range(count):
                body = builder.add_link(
                    mass=_BODY_MASS,
                    inertia=np.eye(3).ravel().tolist(),
                    com=wp.vec3f(_BODY_COM_X, 0.0, 0.0),
                    lock_inertia=True,
                )
                joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Y, friction=float(frictions[joint_index]))
                joint_index += 1
                builder.add_articulation([joint])
            builder.end_world()
        model = builder.finalize(device=test_context.device)
        if len(joint_counts) == 1:
            model.rigid_contact_max = 1
        model.set_gravity((0.0, 0.0, 0.0))
        config = SolverKamino.Config(
            dynamics_solver="scc",
            sparse_dynamics=True,
            sparse_jacobian=True,
            use_fk_solver=False,
            scc=kamino_config.SCCSolverConfig(
                tolerance=1.0e-6 if omega < 1.0 else 1.0e-5,
                use_schur_complement=True,
                bilateral_solver_type="LLTBRCM",
                max_alternating_iterations=max_iterations,
                bilateral_solve_interval=max_iterations,
                inequality_sweeps_per_iteration=2,
                omega=omega,
            ),
        )
        solver = SolverKamino(model, config)
        initial = np.resize(np.array([-0.04, 0.008, 0.0, -0.008, 0.04], dtype=np.float32), joint_count)
        initial *= frictions / 2.0
        model.joint_qd.assign(initial)
        state, next_state = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        decrement = DT * frictions / _EFFECTIVE_JOINT_INERTIA
        for step in range(1, 6):
            solver.step(state, next_state, control=None, contacts=None, dt=DT)
            state, next_state = next_state, state
            expected = np.sign(initial) * np.maximum(np.abs(initial) - step * decrement, 0.0)
            np.testing.assert_allclose(state.joint_qd.numpy(), expected, atol=3.0e-5, rtol=0.0)
        np.testing.assert_allclose(state.joint_qd.numpy(), 0.0, atol=1.0e-6)

        control = model.control()
        expected = np.zeros(joint_count)
        force_ratios = np.resize(np.array([0.5, 0.9999, 1.0001, 1.5, -1.5]), joint_count)
        for direction in (1.0, 1.0, -1.0, -1.0, 0.0, 0.0):
            forces = direction * force_ratios * frictions
            control.joint_f.assign(forces.astype(np.float32))
            free_velocity = expected + DT * forces / _EFFECTIVE_JOINT_INERTIA
            expected = np.sign(free_velocity) * np.maximum(np.abs(free_velocity) - decrement, 0.0)
            solver.step(state, next_state, control=control, contacts=None, dt=DT)
            state, next_state = next_state, state
            np.testing.assert_allclose(state.joint_qd.numpy(), expected, atol=3.0e-5, rtol=0.0)
            torque = (expected - free_velocity) * _EFFECTIVE_JOINT_INERTIA / DT
            np.testing.assert_allclose(
                solver._solver_kamino.data.joints.lambda_f_j.numpy(), torque, atol=1.0e-3, rtol=0.0
            )

        if wp.get_device(test_context.device).is_cuda:
            self.assertTrue(response_kernel.called, "Analytical friction checks must exercise tiled responses")
            iterations = solver._solver_kamino.solver_status.numpy()["iterations"]
            self.assertTrue(np.all(iterations > 0))
            self.assertTrue(np.all(iterations < (24 if omega < 1.0 else 16)), msg=str(iterations))

        # Tiny friction bounds must still produce their full sliding torque.
        model.joint_friction.fill_(1.0e-5)
        model.joint_qd.fill_(1.0e-3)
        state, next_state = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        control.joint_f.zero_()
        for step in range(1, 21):
            solver.step(state, next_state, control=control, contacts=None, dt=DT)
            state, next_state = next_state, state
            expected_velocity = 1.0e-3 - step * DT * 1.0e-5 / _EFFECTIVE_JOINT_INERTIA
            np.testing.assert_allclose(state.joint_qd.numpy(), expected_velocity, atol=2.0e-8, rtol=0.0)
            np.testing.assert_allclose(
                solver._solver_kamino.data.joints.lambda_f_j.numpy(), -1.0e-5, atol=1.0e-8, rtol=0.0
            )

    def test_multiworld_sparse_friction_offsets(self):
        """Place sparse friction rows in their owning world's bounded group."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        for _ in range(2):
            builder.begin_world()
            body = builder.add_link(
                mass=_BODY_MASS,
                inertia=[
                    _BODY_PRINCIPAL_INERTIA,
                    0.0,
                    0.0,
                    0.0,
                    _BODY_PRINCIPAL_INERTIA,
                    0.0,
                    0.0,
                    0.0,
                    _BODY_PRINCIPAL_INERTIA,
                ],
            )
            joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Y, friction=1.0)
            builder.add_articulation([joint])
            builder.end_world()
        model = builder.finalize()
        solver = SolverKamino(model, make_padmm_sparse_config())
        kamino = solver._model_kamino

        friction_prefix = kamino.info.joint_friction_cts_offset.numpy()
        friction_group = kamino.info.joint_friction_cts_group_offset.numpy()
        total_prefix = kamino.info.total_cts_offset.numpy()
        friction_offset = kamino.joints.friction_cts_offset.numpy()
        friction_total_offset = kamino.joints.friction_cts_offset_total_cts.numpy()
        joint_world = kamino.joints.wid.numpy()
        self.assertListEqual(friction_prefix.tolist(), [0, 1])
        for jid, wid in enumerate(joint_world):
            self.assertEqual(
                friction_total_offset[jid],
                total_prefix[wid] + friction_group[wid] + friction_offset[jid] - friction_prefix[wid],
            )

        sparse_jacobians = solver._solver_kamino._jacobians
        expected_rows = kamino.info.num_joint_bilateral_cts.numpy() + kamino.info.num_joint_bounded_cts.numpy()
        self.assertTrue(np.all(sparse_jacobians._J_cts.bsm.max_dims.numpy()[:, 0] >= expected_rows))
        world_max_inequalities = (
            kamino.info.num_joint_bounded_cts.numpy()
            + kamino.info.max_limits.numpy()
            + kamino.info.max_contacts.numpy()
        )
        self.assertEqual(kamino.size.sum_of_max_inequalities, int(np.sum(world_max_inequalities)))
        self.assertEqual(kamino.size.max_of_max_inequalities, int(np.max(world_max_inequalities)))
        np.testing.assert_array_equal(
            kamino.info.inequalities_offset.numpy(),
            np.cumsum(np.concatenate(([0], world_max_inequalities[:-1]))),
        )

        state_in = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        solver.step(state_in, model.state(), control=None, contacts=None, dt=DT)
        np.testing.assert_array_equal(sparse_jacobians._J_cts.bsm.dims.numpy()[:, 0], expected_rows)


class TestSolverKaminoJointFrictionWarmstart(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_container_warmstart_reduces_friction_residual(self):
        """Reduce one-iteration residuals using cached joint friction."""
        for config_name, config_factory in KAMINO_CONFIGS:
            use_acceleration_options = (True, False) if config_name in PADMM_CONFIG_NAMES else (False,)
            for use_acceleration in use_acceleration_options:
                config = config_factory()
                if config.padmm is not None:
                    config.padmm.use_acceleration = use_acceleration
                for direction in (-1.0, 1.0):
                    with self.subTest(
                        config=config_name,
                        use_acceleration=use_acceleration,
                        direction=direction,
                    ):
                        model = _build_revolute(friction=2.0, armature=1.0)
                        model.set_gravity((0.0, 0.0, 0.0))
                        solver = SolverKamino(model, config)
                        state_in = _initialize_state(model, qd=direction)
                        state_1 = model.state()
                        solver.step(state_in, state_1, control=None, contacts=None, dt=DT)
                        cached_friction = float(state_1.joint_lambdas_f.numpy()[0])
                        self.assertNotAlmostEqual(cached_friction, 0.0, delta=1.0e-6)

                        cold_solver = SolverKamino(
                            model,
                            make_single_iteration_config(
                                config_factory,
                                warmstart_mode="none",
                                use_acceleration=use_acceleration,
                            ),
                        )
                        warm_solver = SolverKamino(
                            model,
                            make_single_iteration_config(
                                config_factory,
                                warmstart_mode="containers",
                                use_acceleration=use_acceleration,
                            ),
                        )
                        cold_solver.step(state_1, model.state(), control=None, contacts=None, dt=DT)
                        warm_solver.step(state_1, model.state(), control=None, contacts=None, dt=DT)

                        cold_residual = float(cold_solver._solver_kamino.metrics.data.r_vi_natmap.numpy()[0])
                        warm_residual = float(warm_solver._solver_kamino.metrics.data.r_vi_natmap.numpy()[0])
                        if not (cold_residual < 1.0e-6 and warm_residual < 1.0e-6):
                            self.assertLess(warm_residual, cold_residual)


class TestSolverKaminoJointFrictionHoldAndBreakaway(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_hold_and_breakaway(self):
        """Hold below the friction limit and break away above it.

        Test both PD and feedforward control.
        Test covers with and without armatures to cover combination with dynamic joint constraint.
        The accelerated / non-accelerated PADMM since their implementation use their own specialized kernels.
        """
        for config_name, config_factory in KAMINO_CONFIGS:
            use_acceleration_options = (True, False) if config_name in PADMM_CONFIG_NAMES else (False,)
            for use_acceleration in use_acceleration_options:
                config = config_factory()
                if config.padmm is not None:
                    config.padmm.use_acceleration = use_acceleration
                    # Converge well below the velocity tolerance of the sticking checks
                    config.padmm.dual_tolerance = 1.0e-7
                _run_hold_and_breakaway_test(self, config_name, config)


class TestSolverKaminoJointFrictionLimitStopsMotion(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_limit_stops_motion_with_bounded_friction(self):
        """Test that friction is well behaved when interacting with limits.

        Drive the joint into a limit with initial velocity and feedforward
        torque, and verify that friction remains within its bounds. Runs
        against every Kamino dynamics-solver configuration, with rigid and
        compliant limits. The recovery time matches legacy ``beta=0.1`` at
        the rollout timestep. The compliant case checks the spring-damper
        trajectory, including rebound, against scalar backward Euler.
        """
        limit = 0.1
        friction = 0.5
        feedforward_torque = 1.0
        initial_velocity = 2.0
        dt = 0.001
        for (config_name, config_factory), compliant in product(KAMINO_CONFIGS, (False, True)):
            with self.subTest(config=config_name, compliant=compliant):
                limit_constraints = kamino_config.ConstraintStabilizationConfig(
                    limit_recovery_time=dt * (1.0 / 0.1 - 1.0), limit_compliance=compliant
                )
                model = _build_revolute(friction, limit=(-limit, limit))
                model.set_gravity((0.0, 0.0, 0.0))
                solver = SolverKamino(
                    model,
                    config_factory(constraints=limit_constraints),
                )
                state = _initialize_state(model, qd=initial_velocity)
                _, coordinates, velocities, friction_torques = _rollout(
                    solver,
                    model,
                    state,
                    steps=300,
                    dt=dt,
                    joint_force=feedforward_torque,
                )
                if compliant:
                    # Solve I*v_next + h*f_friction + h*f_limit = I*v + h*torque.
                    # The implicit spring uses q_next=q+h*v_next and c=k*tau;
                    # unilateral limits cannot pull the joint toward the stop.
                    stiffness = float(model.joint_limit_ke.numpy()[0])
                    time = limit_constraints.limit_recovery_time
                    q, v = 0.0, initial_velocity
                    reference = []
                    for _ in range(coordinates.shape[0]):
                        momentum = _EFFECTIVE_JOINT_INERTIA * v + dt * feedforward_torque
                        next_v = np.sign(momentum) * max(abs(momentum) - dt * friction, 0.0) / _EFFECTIVE_JOINT_INERTIA
                        if abs(q) > limit:
                            side = np.sign(q)
                            violation = q - side * limit
                            candidate = momentum - dt * stiffness * violation
                            candidate = (
                                np.sign(candidate)
                                * max(abs(candidate) - dt * friction, 0.0)
                                / (_EFFECTIVE_JOINT_INERTIA + dt * stiffness * (dt + time))
                            )
                            if side * (violation + (dt + time) * candidate) >= 0.0:
                                next_v = candidate
                        v = next_v
                        q += dt * v
                        reference.append((q, v))
                    reference = np.asarray(reference)
                    np.testing.assert_allclose(coordinates[:, 0], reference[:, 0], atol=5.0e-5, rtol=0.0)
                    np.testing.assert_allclose(velocities[:, 0], reference[:, 1], atol=5.0e-4, rtol=0.0)
                else:
                    self.assertLessEqual(np.max(coordinates), limit + 1e-2)
                    self.assertAlmostEqual(coordinates[-1, 0], limit, delta=1.0e-4)
                    self.assertAlmostEqual(velocities[-1, 0], 0.0, delta=1e-4)
                np.testing.assert_array_less(
                    np.abs(friction_torques),
                    friction + 1.0e-4,
                )


class TestSolverKaminoJointFrictionSpinDown(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_spin_down(self):
        """Match linear spin-down and settle without creep absent a dynamic row.

        Sets a revolute joint with zero gravity to an initial velocity and verifies that it spins down linearly.
        Test covers armatures with and without a dynamic joint constraint.
        The accelerated / non-accelerated PADMM since their implementation use their own specialized kernels.
        """
        for config_name, config_factory in KAMINO_CONFIGS:
            use_acceleration_options = (True, False) if config_name in PADMM_CONFIG_NAMES else (False,)
            for use_acceleration in use_acceleration_options:
                config = config_factory()
                if config.padmm is not None:
                    config.padmm.use_acceleration = use_acceleration
                    # Converge well below the velocity tolerance of the sticking checks
                    config.padmm.dual_tolerance = 1.0e-7
                _run_spin_down_test(self, config_name, config)


class TestSolverKaminoJointFrictionDominantArmature(NewtonTestCase):
    """
    Friction and armature act on the same joint DoF. With ``armature / I = 1e5`` the body-space
    friction and armature impulses nearly cancel, so a small relative error in either produces a
    large velocity error.
    """

    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_spin_down_with_dominant_armature(self):
        """Spin down without adding energy when the armature dwarfs the body inertia."""
        self._check_spin_down(KAMINO_CONFIGS)

    def test_spin_down_with_dominant_armature_fused_cr(self):
        """Spin down with the fused conjugate residual solver, see the test above."""
        if not wp.get_device(test_context.device).is_cuda:
            self.skipTest("The fused conjugate residual solver requires CUDA.")
        self._check_spin_down((("sparse_fused", make_padmm_sparse_fused_config),))

    def _check_spin_down(self, configs):
        inertia, armature, friction, w0, dt = 1.0e-6, 0.1, 0.01, 0.01, 0.005
        decrement = friction * dt / (inertia + armature)
        stop_steps = int(round(w0 / decrement))
        steps = stop_steps + 10
        for config_name, config_factory in configs:
            for variant, config in solve_variants(config_factory):
                with self.subTest(config=config_name, **variant):
                    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    body = builder.add_link(mass=0.01, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
                    joint = builder.add_joint_revolute(
                        -1, body, axis=newton.Axis.Z, friction=friction, armature=armature
                    )
                    builder.add_articulation([joint])
                    model = builder.finalize(device=test_context.device)
                    solver = SolverKamino(model, config)
                    state = _initialize_state(model, qd=w0)
                    # Check the parent wrench while the joint is still moving. The tolerance must resolve
                    # the cancellation error of summing the friction and armature impulses.
                    _, _, velocities, _ = _rollout(
                        solver,
                        model,
                        state,
                        steps=steps,
                        dt=dt,
                        wrench_step=stop_steps // 2,
                        wrench_rtol=1.0e-4,
                        wrench_atol=0.0,
                    )
                    velocities = np.concatenate(([w0], velocities[:, 0]))
                    np.testing.assert_array_less(np.diff(np.abs(velocities)), 1.0e-2 * decrement)
                    np.testing.assert_allclose(-np.diff(velocities[:stop_steps]), decrement, rtol=3.0e-2, atol=0.0)
                    np.testing.assert_allclose(velocities[stop_steps + 1 :], 0.0, atol=1.0e-2 * decrement)


def _add_loaded_pin(
    builder: newton.ModelBuilder,
    friction: float,
    *,
    axis: newton.Axis = newton.Axis.Y,
    mass: float = _BODY_MASS,
    revolute: bool = True,
    kinematic: bool = False,
) -> None:
    """Add a world with a body pinned to the world at its center of mass, carrying its weight."""
    builder.begin_world()
    body = builder.add_link(
        mass=mass,
        inertia=[
            _BODY_PRINCIPAL_INERTIA,
            0.0,
            0.0,
            0.0,
            _BODY_PRINCIPAL_INERTIA,
            0.0,
            0.0,
            0.0,
            _BODY_PRINCIPAL_INERTIA,
        ],
        lock_inertia=True,
        is_kinematic=kinematic,
    )
    add_joint = builder.add_joint_revolute if revolute else builder.add_joint_prismatic
    joint = add_joint(-1, body, axis=axis, friction=friction)
    builder.add_articulation([joint])
    builder.end_world()


def _build_loaded_pin(
    friction: float,
    friction_load: float,
    *,
    radial_force_limit: float = float("inf"),
    revolute: bool = True,
    kinematic: bool = False,
) -> newton.Model:
    """Create a radially loaded horizontal pin, or a slider for joint-type validation."""
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    _add_loaded_pin(builder, friction, revolute=revolute, kinematic=kinematic)
    model = builder.finalize(device=test_context.device)
    model.joint_friction_load.assign([friction_load])
    model.joint_friction_radial_force_limit.assign([radial_force_limit])
    return model


class TestSolverKaminoJointFrictionLoad(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_radial_load_raises_the_friction_bound(self):
        """Raise the breakaway torque by the coefficient times the revolute joint's radial force."""
        friction, friction_load = 0.1, 0.1
        bound = friction + friction_load * _BODY_MASS * 9.81
        held_torque = 0.5 * (friction + bound)
        for config_factory in (make_padmm_dense_config, make_scc_sparse_config):
            with self.subTest(solver=config_factory.__name__):
                model = _build_loaded_pin(friction, friction_load)
                solver = SolverKamino(model, config_factory())
                state = _initialize_state(model)
                # The first step establishes the radial force for the next step's friction bound.
                state, *_ = _rollout(solver, model, state, steps=5, dt=DT, joint_force=0.0)
                state, _, velocities, friction_torques = _rollout(
                    solver, model, state, steps=5, dt=DT, joint_force=held_torque
                )
                np.testing.assert_allclose(velocities, 0.0, atol=1.0e-6)
                self.assertAlmostEqual(friction_torques[-1, 0], -held_torque, delta=1.0e-3)
                _, _, velocities, friction_torques = _rollout(
                    solver, model, state, steps=5, dt=DT, joint_force=bound + 1.0
                )
                self.assertTrue(np.all(velocities > 0.0))
                np.testing.assert_allclose(friction_torques[:, 0], -bound, atol=1.0e-2, rtol=0.0)

    def test_radial_force_limit_caps_the_friction_bound(self):
        """Cap the friction contribution of the radial force at the configured limit."""
        friction, friction_load, radial_force_limit = 0.1, 0.1, 2.0
        bound = friction + friction_load * radial_force_limit
        model = _build_loaded_pin(friction, friction_load, radial_force_limit=radial_force_limit)
        solver = SolverKamino(model, make_scc_sparse_config())
        state = _initialize_state(model)
        state, *_ = _rollout(solver, model, state, steps=5, dt=DT, joint_force=0.0)
        _, _, velocities, friction_torques = _rollout(solver, model, state, steps=5, dt=DT, joint_force=bound + 0.2)
        self.assertTrue(np.all(velocities > 0.0))
        np.testing.assert_allclose(friction_torques[:, 0], -bound, atol=1.0e-2, rtol=0.0)

    def test_friction_load_alone_creates_the_friction_constraint(self):
        """A load coefficient without base friction bounds the torque by the load term alone."""
        friction_load = 0.1
        bound = friction_load * _BODY_MASS * 9.81
        model = _build_loaded_pin(0.0, friction_load)
        solver = SolverKamino(model, make_padmm_dense_config())
        state = _initialize_state(model)
        state, *_ = _rollout(solver, model, state, steps=5, dt=DT, joint_force=0.0)
        state, _, velocities, _ = _rollout(solver, model, state, steps=5, dt=DT, joint_force=0.5 * bound)
        np.testing.assert_allclose(velocities, 0.0, atol=1.0e-6)
        _, _, velocities, friction_torques = _rollout(solver, model, state, steps=5, dt=DT, joint_force=bound + 0.2)
        self.assertTrue(np.all(velocities > 0.0))
        np.testing.assert_allclose(friction_torques[:, 0], -bound, atol=1.0e-2, rtol=0.0)

    def test_friction_load_rejects_negative_and_nonfinite_coefficients(self):
        """Only finite, non-negative coefficients can contribute to the torque bound."""
        for coefficient in (-0.1, float("nan"), float("inf")):
            with self.subTest(coefficient=coefficient):
                model = _build_loaded_pin(0.1, coefficient)
                with self.assertRaisesRegex(ValueError, r"joint_friction_load.*finite and non-negative"):
                    SolverKamino(model, make_padmm_dense_config())

    def test_friction_load_rejects_a_prismatic_joint(self):
        """Base friction on a slider cannot be scaled by the revolute pin model."""
        model = _build_loaded_pin(0.1, 0.1, revolute=False)
        with self.assertRaisesRegex(ValueError, r"joint_friction_load.*only revolute"):
            SolverKamino(model, make_padmm_dense_config())

    def test_friction_load_rejects_a_nonpositive_force_limit(self):
        """A loaded pin cannot use a zero or negative radial force cap."""
        model = _build_loaded_pin(0.1, 0.1, radial_force_limit=0.0)
        with self.assertRaisesRegex(ValueError, r"joint_friction_radial_force_limit.*not positive"):
            SolverKamino(model, make_padmm_dense_config())

    def test_lox_rejects_nonzero_friction_load(self):
        """LOX accepts the default zero coefficient but must not ignore a requested load."""
        config = SolverKamino.Config(dynamics_solver="lox")
        SolverKamino(_build_loaded_pin(0.1, 0.0), config)
        with self.assertRaisesRegex(ValueError, r"LOX.*joint_friction_load"):
            SolverKamino(_build_loaded_pin(0.1, 0.1), config)

    def test_runtime_friction_load_edits_are_validated(self):
        """notify_model_changed refuses invalid values and a load on a DoF built without a friction row."""
        model = _build_loaded_pin(0.1, 0.1)
        solver = SolverKamino(model, make_padmm_dense_config())
        model.joint_friction_load.assign([-0.1])
        with self.assertRaisesRegex(ValueError, r"joint_friction_load.*finite and non-negative"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

        model = _build_loaded_pin(0.0, 0.0)
        solver = SolverKamino(model, make_padmm_dense_config())
        model.joint_friction_load.assign([0.1])
        with self.assertRaises(RuntimeError):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    def test_mjcf_import_reads_the_friction_load_attributes(self):
        """Registered attributes are read from MJCF joint elements like other custom attributes."""
        mjcf = """<mujoco><worldbody><body pos="0 0 1">
            <joint type="hinge" axis="0 1 0" joint_friction_load="0.2" joint_friction_radial_force_limit="5"/>
            <geom type="sphere" size="0.1" mass="1"/>
        </body></worldbody></mujoco>"""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.add_mjcf(mjcf)
        model = builder.finalize(device=test_context.device)
        np.testing.assert_allclose(model.joint_friction_load.numpy(), [0.2])
        np.testing.assert_allclose(model.joint_friction_radial_force_limit.numpy(), [5.0])

    def test_only_the_radial_force_of_each_world_raises_its_bound(self):
        """An axial load leaves the bound at the base friction, and each world reads its own joint reaction."""
        friction, friction_load, heavy_mass = 0.1, 0.1, 3.0
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        # Gravity pulls along the first pin's axis and across the second's.
        _add_loaded_pin(builder, friction, axis=newton.Axis.Z)
        _add_loaded_pin(builder, friction, axis=newton.Axis.Y, mass=heavy_mass)
        model = builder.finalize(device=test_context.device)
        model.joint_friction_load.fill_(friction_load)
        bounds = np.array([friction, friction + friction_load * heavy_mass * 9.81])
        solver = SolverKamino(model, make_padmm_dense_config())
        state = _initialize_state(model)
        state, *_ = _rollout(solver, model, state, steps=2, dt=DT)
        control = model.control()
        control.joint_f.assign(bounds + 1.0)
        _, _, velocities, friction_torques = _rollout(solver, model, state, steps=3, dt=DT, control=control)
        self.assertTrue(np.all(velocities > 0.0))
        np.testing.assert_allclose(friction_torques, np.broadcast_to(-bounds, (3, 2)), atol=1.0e-2, rtol=0.0)

    def test_negative_base_friction_adds_nothing_to_the_loaded_bound(self):
        """A negative ``joint_friction`` counts as zero, as it does on a DoF without a load coefficient."""
        friction_load = 0.1
        bound = friction_load * _BODY_MASS * 9.81
        model = _build_loaded_pin(-0.1, friction_load)
        solver = SolverKamino(model, make_padmm_dense_config())
        state = _initialize_state(model)
        # No radial force is known in the first step, so the joint is frictionless and follows the torque.
        state, _, velocities, friction_torques = _rollout(solver, model, state, steps=1, dt=DT, joint_force=0.05)
        self.assertGreater(velocities[0, 0], 0.0)
        self.assertAlmostEqual(friction_torques[0, 0], 0.0, delta=1.0e-6)
        _, _, velocities, friction_torques = _rollout(solver, model, state, steps=3, dt=DT, joint_force=bound + 0.2)
        self.assertTrue(np.all(velocities > 0.0))
        np.testing.assert_allclose(friction_torques[:, 0], -bound, atol=1.0e-2, rtol=0.0)

    def test_friction_load_attributes_declare_their_notify_flag(self):
        """Edits of either attribute are announced with the flag that covers ``joint_friction``."""
        model = _build_loaded_pin(0.1, 0.1)
        for name in ("joint_friction_load", "joint_friction_radial_force_limit"):
            with self.subTest(attribute=name):
                self.assertEqual(model.get_attribute_notify_flags(name), newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

    def test_runtime_update_accepts_friction_on_an_immovable_joint(self):
        """A joint without a dynamic body has no rows, so friction on it needs no row at runtime either."""
        for friction, friction_load in ((0.1, 0.0), (0.0, 0.1)):
            with self.subTest(friction=friction, friction_load=friction_load):
                model = _build_loaded_pin(friction, friction_load, kinematic=True)
                solver = SolverKamino(model, make_padmm_dense_config())
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main(verbosity=2)
