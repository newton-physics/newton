# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bound on the compliance of joint dynamic and effort rows in SolverKamino.

The dual problem bounds the compliance ``1 / m`` of these rows by ``d / JOINT_MIN_RELATIVE_INERTIA``,
where ``1 / d`` is the inertia of the bodies along the row. Joint inertias far below the body
inertia must neither damp the joint nor lose the body inertia in float32.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.joints import JOINT_MIN_RELATIVE_INERTIA
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.solver_configs import KAMINO_CONFIGS
from newton.tests.unittest_utils import NewtonTestCase

DT = 0.01
STEPS = 10
KAPPA = float(JOINT_MIN_RELATIVE_INERTIA)


def _add_link(builder: newton.ModelBuilder, mass: float, inertia: float) -> int:
    return builder.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)


def _build_model(joint: str, mass: float, inertia: float, **joint_kwargs) -> newton.Model:
    """Build one body attached to the world by a single joint, without gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverKamino.register_custom_attributes(builder)
    body = _add_link(builder, mass, inertia)
    if joint == "revolute":
        jid = builder.add_joint_revolute(-1, body, axis=newton.Axis.Z, **joint_kwargs)
    elif joint == "prismatic":
        jid = builder.add_joint_prismatic(-1, body, axis=newton.Axis.X, **joint_kwargs)
    elif joint == "ball":
        jid = builder.add_joint_ball(-1, body, **joint_kwargs)
    elif joint == "d6":
        armature = joint_kwargs.pop("armature")
        axes = [newton.ModelBuilder.JointDofConfig(axis=axis, armature=armature) for axis in newton.Axis]
        jid = builder.add_joint_d6(-1, body, angular_axes=axes, **joint_kwargs)
    else:
        raise ValueError(joint)
    builder.add_articulation([jid])
    return builder.finalize(device=test_context.device)


def _rollout(
    model: newton.Model,
    config: SolverKamino.Config,
    qd: np.ndarray,
    joint_f: np.ndarray | None = None,
    body_velocity: bool = False,
) -> np.ndarray:
    """Step the model from the joint velocity ``qd`` and return the joint velocity of each step.

    With ``body_velocity``, return the initial and stepped body twists instead.
    """
    solver = SolverKamino(model, config)
    model.joint_qd.assign(qd.astype(np.float32))
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    control = model.control()
    if joint_f is not None:
        control.joint_f.assign(joint_f.astype(np.float32))
    velocities = [state_in.body_qd.numpy().copy()] if body_velocity else []
    for _ in range(STEPS):
        solver.step(state_in, state_out, control=control, contacts=None, dt=DT)
        state_in, state_out = state_out, state_in
        velocities.append((state_in.body_qd if body_velocity else state_in.joint_qd).numpy().copy())
    return np.asarray(velocities)


class TestSolverKaminoJointComplianceBound(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_tiny_armature_does_not_damp(self):
        """A joint inertia far below the body inertia keeps a free body at constant velocity."""
        cases = (
            ("revolute", 1.0e-3, 1.0e-8, np.array([1.0])),
            ("prismatic", 1.0e-8, 1.0e-3, np.array([1.0])),
            ("ball", 1.0e-3, 1.0e-8, np.array([1.0, -0.5, 0.25])),
            ("d6", 1.0e-3, 1.0e-8, np.array([1.0, -0.5, 0.25])),
        )
        for (config_name, config_factory), (joint, mass, inertia, qd) in (
            (config, case) for config in KAMINO_CONFIGS for case in cases
        ):
            with self.subTest(config=config_name, joint=joint):
                model = _build_model(joint, mass, inertia, armature=1.0e-14)
                twists = _rollout(model, config_factory(), qd, body_velocity=True)
                np.testing.assert_allclose(twists[1:], np.broadcast_to(twists[0], twists[1:].shape), rtol=0, atol=1e-4)
                self.assertGreater(np.abs(twists[0]).max(), 0.2)

    def test_tiny_armature_with_torque(self):
        """A joint torque accelerates the body with its own inertia, up to the bounded joint inertia."""
        torque = 1.0
        for config_name, config_factory in KAMINO_CONFIGS:
            for inertia in (1.0e-8, 1.0, 1.0e4):
                with self.subTest(config=config_name, inertia=inertia):
                    model = _build_model("revolute", 1.0, inertia, armature=1.0e-15)
                    velocities = _rollout(model, config_factory(), np.zeros(1), joint_f=np.array([torque]))
                    expected = DT * torque / inertia * np.arange(1, STEPS + 1)
                    np.testing.assert_allclose(velocities[:, 0], expected, rtol=2.0 * KAPPA, atol=0.0)

    def test_tiny_effort_drive_does_not_damp(self):
        """An effort-limited velocity drive with a tiny gain keeps a light joint at its velocity."""
        for config_name, config_factory in KAMINO_CONFIGS:
            with self.subTest(config=config_name):
                model = _build_model(
                    "revolute",
                    1.0e-3,
                    1.0e-8,
                    target_kd=1.0e-14,
                    effort_limit=1.0,
                    actuator_mode=newton.JointTargetMode.VELOCITY,
                )
                self.assertEqual(
                    SolverKamino(model, config_factory())._model_kamino.size.sum_of_num_effort_joint_cts, 1
                )
                velocities = _rollout(model, config_factory(), np.ones(1))
                np.testing.assert_allclose(velocities[:, 0], 1.0, rtol=1.0e-4, atol=0.0)

    def test_lox_with_solution_metrics(self):
        """LOX keeps the unbounded joint inertia, and its dual metrics account for the bounded compliance."""
        inertia, torque = 1.0e-8, 1.0e-8
        for joint_kwargs in (
            {"armature": 1.0e-14},
            {"target_kd": 1.0e-14, "effort_limit": 1.0, "actuator_mode": newton.JointTargetMode.VELOCITY},
        ):
            with self.subTest(**{key: str(value) for key, value in joint_kwargs.items()}):
                model = _build_model("revolute", 1.0e-3, inertia, **joint_kwargs)
                config = SolverKamino.Config(
                    dynamics_solver="lox", use_collision_detector=False, compute_solution_metrics=True
                )
                velocities = _rollout(model, config, np.ones(1), joint_f=np.array([torque]))
                expected = 1.0 + DT * torque / inertia * np.arange(1, STEPS + 1)
                np.testing.assert_allclose(velocities[:, 0], expected, rtol=1.0e-5, atol=0.0)

                solver = SolverKamino(model, config)
                state_in, state_out = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
                control = model.control()
                control.joint_f.assign([torque])
                solver.step(state_in, state_out, control=control, contacts=None, dt=DT)
                metrics = solver._solver_kamino.metrics.data
                self.assertLess(float(metrics.r_ncp_dual.numpy()[0]), 1.0e-5)
                self.assertLess(float(metrics.r_vi_natmap.numpy()[0]), 1.0e-5)

    def test_hold_and_breakaway_with_tiny_armature(self):
        """Joint friction holds and breaks away on a heavy body with a tiny armature."""
        friction, inertia = 2.0, 100.0
        for config_name, config_factory in KAMINO_CONFIGS:
            with self.subTest(config=config_name):
                model = _build_model("revolute", 1.0, inertia, armature=1.0e-9, friction=friction)
                config = config_factory()
                if config.padmm is not None:
                    config.padmm.dual_tolerance = 1.0e-7
                hold = _rollout(model, config, np.zeros(1), joint_f=np.array([0.5 * friction]))
                np.testing.assert_allclose(hold[:, 0], 0.0, atol=1.0e-6)
                torque = 2.0 * friction
                breakaway = _rollout(model, config, np.zeros(1), joint_f=np.array([torque]))
                expected = DT * (torque - friction) / inertia * np.arange(1, STEPS + 1)
                np.testing.assert_allclose(breakaway[:, 0], expected, rtol=1.0e-3, atol=1.0e-7)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main(verbosity=2)
