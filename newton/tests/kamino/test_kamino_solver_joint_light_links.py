# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for Kamino joint dynamics on links much lighter than typical robot links."""

import unittest

import newton
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.solver_configs import KAMINO_CONFIGS
from newton.tests.unittest_utils import NewtonTestCase

_BODY_MASS = 1.0e-3
_BODY_INERTIA = 1.0e-8
DT = 0.01


def _build_light_revolute(
    cases: list[dict[str, float]],
    *,
    effort_limit: float | None = None,
) -> newton.Model:
    """Build one light link on a world-attached revolute joint per world."""
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    for case in cases:
        target_ke = case.get("target_ke", 0.0)
        target_kd = case.get("target_kd", 0.0)
        if target_ke > 0.0:
            mode = newton.JointTargetMode.POSITION
        elif target_kd > 0.0:
            mode = newton.JointTargetMode.VELOCITY
        else:
            mode = newton.JointTargetMode.NONE
        limit = {} if effort_limit is None else {"effort_limit": effort_limit}
        builder.begin_world()
        # The COM is on the joint axis, so the joint sees only the body inertia.
        body = builder.add_link(
            mass=_BODY_MASS,
            inertia=[_BODY_INERTIA, 0.0, 0.0, 0.0, _BODY_INERTIA, 0.0, 0.0, 0.0, _BODY_INERTIA],
            lock_inertia=True,
        )
        joint = builder.add_joint_revolute(
            -1,
            body,
            axis=newton.Axis.Z,
            target_ke=target_ke,
            target_kd=target_kd,
            armature=case.get("armature", 0.0),
            damping=case.get("damping", 0.0),
            actuator_mode=mode,
            **limit,
        )
        builder.add_articulation([joint])
        builder.end_world()
    model = builder.finalize()
    model.set_gravity((0.0, 0.0, 0.0))
    return model


def _implicit_speed(case: dict[str, float]) -> float:
    """Speed [rad/s] after one backward Euler step from 1 rad/s with zero targets and zero position error."""
    inertia = _BODY_INERTIA + case.get("armature", 0.0)
    damping = case.get("damping", 0.0) + case.get("target_kd", 0.0)
    return inertia / (inertia + DT * damping + DT * DT * case.get("target_ke", 0.0))


class TestSolverKaminoJointLightLinks(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def _check(self, cases: list[dict[str, float]], effort_limit: float | None = None):
        for config_name, config_factory in KAMINO_CONFIGS:
            model = _build_light_revolute(cases, effort_limit=effort_limit)
            model.joint_qd.fill_(1.0)
            solver = SolverKamino(model, config_factory())
            state_in = model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
            state_out = model.state()
            solver.step(state_in, state_out, control=model.control(), contacts=None, dt=DT)
            velocities = state_out.joint_qd.numpy()
            for world, case in enumerate(cases):
                with self.subTest(config=config_name, effort_limit=effort_limit, **case):
                    self.assertAlmostEqual(float(velocities[world]), _implicit_speed(case), delta=1.0e-3)

    def test_small_joint_dynamics_keep_momentum(self):
        """Use the armature, damping and gains of a dynamic row even when they are far below 1e-6."""
        self._check(
            [
                # dt**2 * k_p = 1e-10: the drive barely slows the link in one step.
                {"target_ke": 1.0e-6},
                # The armature is 10x the body inertia and adds no damping.
                {"armature": 1.0e-7},
                {"armature": 1.0e-12},
                # dt * b = 1e-8 equals the body inertia, so the speed halves.
                {"damping": 1.0e-6},
                {"target_kd": 1.0e-6},
                {"armature": 1.0e-9, "damping": 1.0e-7, "target_ke": 1.0e-5},
            ]
        )

    def test_small_bounded_drive_keeps_momentum(self):
        """Use the gains of an effort-limited drive row even when dt * k_d + dt**2 * k_p is far below 1e-6."""
        self._check(
            [
                {"target_ke": 1.0e-6},
                {"target_kd": 1.0e-6},
                {"target_ke": 1.0e-6, "armature": 1.0e-9},
            ],
            effort_limit=1.0,
        )

    def test_regular_joint_dynamics_unchanged(self):
        """Keep rows whose effective inertia is above the old 1e-6 floor as they were."""
        self._check(
            [
                {"armature": 1.0e-3},
                {"damping": 1.0e-2},
                {"target_ke": 1.0e2},
                {"target_ke": 1.0e2, "target_kd": 1.0, "armature": 1.0e-4},
            ]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
