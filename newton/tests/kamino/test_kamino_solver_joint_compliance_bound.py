# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bound on the compliance of joint dynamic and effort rows in SolverKamino.

The dual problem bounds the compliance ``1 / m`` of these rows by ``d / JOINT_MIN_RELATIVE_INERTIA``,
where ``1 / d`` is the inertia of the bodies along the row. Joint inertias far below the body
inertia must neither damp the joint nor lose the body inertia in float32.
"""

import unittest
from typing import Any

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.joints import JOINT_MIN_RELATIVE_INERTIA
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.solver_configs import KAMINO_CONFIGS, solve_variants
from newton.tests.unittest_utils import NewtonTestCase

DT = 0.01
STEPS = 10
KAPPA = float(JOINT_MIN_RELATIVE_INERTIA)


def _make_sparse_jacobian_dense_dynamics_config(**kwargs: Any) -> SolverKamino.Config:
    """Create a PADMM configuration that builds the dense Delassus matrix from sparse Jacobians."""
    return SolverKamino.Config(
        dynamics_solver="padmm",
        use_fk_solver=False,
        sparse_jacobian=True,
        sparse_dynamics=False,
        use_collision_detector=False,
        **kwargs,
    )


def _build_model(cases: list[tuple[str, float, float, dict[str, Any]]]) -> newton.Model:
    """Build one world per ``(joint, mass, inertia, joint_kwargs)`` case, each with one body
    attached to the world by a single joint, without gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverKamino.register_custom_attributes(builder)
    for joint, mass, inertia, case_kwargs in cases:
        joint_kwargs = dict(case_kwargs)
        builder.begin_world()
        body = builder.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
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
        elif joint == "rod":
            # Anchor the rod away from the center of mass of the body
            anchor = wp.transformf(wp.vec3f(-0.25, 0.0, 0.0), wp.quat_identity(dtype=wp.float32))
            jid = builder.add_joint_rod(-1, body, parent_xform=anchor, child_xform=anchor, **joint_kwargs)
        else:
            raise ValueError(joint)
        builder.add_articulation([jid])
        builder.end_world()
    return builder.finalize(device=test_context.device)


def _rollout(
    model: newton.Model,
    solver: SolverKamino,
    qd: np.ndarray,
    joint_f: np.ndarray | None = None,
    body_velocity: bool = False,
) -> np.ndarray:
    """Step the model from the joint velocity ``qd`` and return the joint velocity of each step.

    With ``body_velocity``, return the initial and stepped body twists instead.
    """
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

    def assert_constant_twists(self, twists: np.ndarray, atol: float = 1.0e-4):
        """Check that the body twists of every step match the initial ones."""
        np.testing.assert_allclose(twists[1:], np.broadcast_to(twists[0], twists[1:].shape), rtol=0, atol=atol)
        self.assertTrue(np.all(np.abs(twists[0]).max(axis=-1) > 0.2))

    def test_tiny_armature_does_not_damp(self):
        """A joint inertia far below the body inertia keeps a free body at constant velocity."""
        cases = [
            ("revolute", 1.0e-3, 1.0e-8, {"armature": 1.0e-14}),
            ("prismatic", 1.0e-8, 1.0e-3, {"armature": 1.0e-14}),
            ("ball", 1.0e-3, 1.0e-8, {"armature": 1.0e-14}),
            ("d6", 1.0e-3, 1.0e-8, {"armature": 1.0e-14}),
        ]
        qd = np.array([1.0, 1.0, 1.0, -0.5, 0.25, 1.0, -0.5, 0.25])
        model = _build_model(cases)
        for config_name, config_factory in KAMINO_CONFIGS:
            with self.subTest(config=config_name):
                self.assert_constant_twists(
                    _rollout(model, SolverKamino(model, config_factory()), qd, body_velocity=True)
                )

    def test_tiny_rod_damping_does_not_damp(self):
        """A rod with a tiny stiffness and damping keeps a free body spinning about its center of mass,
        away from the rod anchor."""
        coefficients = {
            f"{mode}_{coefficient}": 1.0e-12
            for mode in ("stretch", "shear", "bend", "twist")
            for coefficient in ("stiffness", "damping")
        }
        model = _build_model([("rod", 1.0, 1.0, coefficients)])
        qd = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        configs = (*KAMINO_CONFIGS, ("sparse_jacobian_dense", _make_sparse_jacobian_dense_dynamics_config))
        for config_name, config_factory in configs:
            with self.subTest(config=config_name):
                twists = _rollout(model, SolverKamino(model, config_factory()), qd, body_velocity=True)
                self.assert_constant_twists(twists, atol=1.0e-6)

    def test_tiny_armature_with_torque(self):
        """A joint torque accelerates the body with its own inertia, up to the bounded joint inertia."""
        torque = 1.0
        inertias = np.array([1.0e-8, 1.0, 1.0e4])
        model = _build_model([("revolute", 1.0, inertia, {"armature": 1.0e-15}) for inertia in inertias])
        joint_f = np.full(len(inertias), torque)
        expected = DT * torque / inertias * np.arange(1, STEPS + 1)[:, None]
        for config_name, config_factory in KAMINO_CONFIGS:
            with self.subTest(config=config_name):
                solver = SolverKamino(model, config_factory())
                velocities = _rollout(model, solver, np.zeros(len(inertias)), joint_f=joint_f)
                np.testing.assert_allclose(velocities, expected, rtol=2.0 * KAPPA, atol=0.0)

    def test_tiny_effort_drive_does_not_damp(self):
        """An effort-limited velocity drive with a tiny gain keeps a light joint at its velocity,
        with and without a tiny armature that decouples the effort row from the joint dynamics row."""
        drive = {"target_kd": 1.0e-14, "effort_limit": 1.0, "actuator_mode": newton.JointTargetMode.VELOCITY}
        model = _build_model(
            [("revolute", 1.0e-3, 1.0e-8, drive), ("revolute", 1.0e-3, 1.0e-8, {**drive, "armature": 1.0e-14})]
        )
        for config_name, config_factory in KAMINO_CONFIGS:
            with self.subTest(config=config_name):
                solver = SolverKamino(model, config_factory())
                self.assertEqual(solver._model_kamino.size.sum_of_num_effort_joint_cts, 2)
                velocities = _rollout(model, solver, np.ones(2))
                np.testing.assert_allclose(velocities, 1.0, rtol=1.0e-4, atol=0.0)

    def test_lox_with_solution_metrics(self):
        """LOX keeps the unbounded joint inertia, and its dual metrics account for the bounded compliance."""
        inertia, torque = 1.0e-8, 1.0e-8
        drive = {"target_kd": 1.0e-14, "effort_limit": 1.0, "actuator_mode": newton.JointTargetMode.VELOCITY}
        model = _build_model(
            [("revolute", 1.0e-3, inertia, {"armature": 1.0e-14}), ("revolute", 1.0e-3, inertia, drive)]
        )
        config = SolverKamino.Config(dynamics_solver="lox", use_collision_detector=False, compute_solution_metrics=True)
        solver = SolverKamino(model, config)
        velocities = _rollout(model, solver, np.ones(2), joint_f=np.full(2, torque))
        expected = 1.0 + DT * torque / inertia * np.arange(1, STEPS + 1)[:, None]
        np.testing.assert_allclose(velocities, np.broadcast_to(expected, velocities.shape), rtol=1.0e-5, atol=0.0)

        # Check the metrics of the last step
        metrics = solver._solver_kamino.metrics.data
        np.testing.assert_array_less(metrics.r_ncp_dual.numpy(), 1.0e-5)
        np.testing.assert_array_less(metrics.r_vi_natmap.numpy(), 1.0e-5)

    def test_hold_and_breakaway_with_tiny_armature(self):
        """Joint friction holds and breaks away on a heavy body with a tiny armature, with the friction
        row decoupled from the joint dynamics row in each way the solvers iterate."""
        friction, inertia = 2.0, 100.0
        joint = ("revolute", 1.0, inertia, {"armature": 1.0e-9, "friction": friction})
        model = _build_model([joint, joint])
        torques = np.array([0.5 * friction, 2.0 * friction])
        for config_name, (variant, config) in (
            (name, variant) for name, factory in KAMINO_CONFIGS for variant in solve_variants(factory)
        ):
            with self.subTest(config=config_name, **variant):
                if config.padmm is not None:
                    config.padmm.dual_tolerance = 1.0e-7
                velocities = _rollout(model, SolverKamino(model, config), np.zeros(2), joint_f=torques)
                np.testing.assert_allclose(velocities[:, 0], 0.0, atol=1.0e-6)
                expected = DT * (torques[1] - friction) / inertia * np.arange(1, STEPS + 1)
                np.testing.assert_allclose(velocities[:, 1], expected, rtol=1.0e-3, atol=1.0e-7)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main(verbosity=2)
