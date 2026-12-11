# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the joint velocity convention of free joints in SolverKamino.

Newton stores a free joint's ``joint_qd`` as the twist of the child center of mass relative to
the parent, in the parent joint frame. These tests use bodies whose center of mass is offset from
the joint anchor, so that the anchor velocity and the center-of-mass velocity differ.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.unittest_utils import NewtonTestCase

_TIME_STEP = 0.01
_COM_OFFSET = (0.1, -0.05, 0.2)
_UNIT_INERTIA = wp.mat33f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def _rotated_frame(position, axis, angle) -> wp.transformf:
    return wp.transformf(wp.vec3f(*position), wp.quat_from_axis_angle(wp.normalize(wp.vec3f(*axis)), angle))


def _build_free_joint_model(device: wp.DeviceLike) -> newton.Model:
    """Build two gravity-free worlds with off-center free joints.

    World 0 holds one floating body whose root joint has a rotated parent frame. World 1 adds a
    second body attached to the floating body by a free joint, so that the parent body moves.
    Unit inertia keeps the angular velocity of each free body constant without forces.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverKamino.register_custom_attributes(builder)
    for binary in (False, True):
        builder.begin_world()
        base = builder.add_link(com=_COM_OFFSET, mass=1.0, inertia=_UNIT_INERTIA, lock_inertia=True)
        joints = [
            builder.add_joint_free(
                base,
                parent_xform=_rotated_frame((0.3, -0.2, 0.5), (1.0, 2.0, -0.5), 0.7),
                child_xform=_rotated_frame((0.05, 0.0, -0.1), (0.0, 0.0, 1.0), 0.3),
            )
        ]
        if binary:
            child = builder.add_link(com=(-0.15, 0.1, 0.05), mass=1.0, inertia=_UNIT_INERTIA, lock_inertia=True)
            joints.append(
                builder.add_joint_free(
                    child,
                    parent=base,
                    parent_xform=_rotated_frame((0.4, 0.1, 0.0), (0.0, 1.0, 1.0), -0.4),
                    child_xform=_rotated_frame((0.0, 0.2, 0.0), (1.0, 0.0, 0.0), 0.2),
                )
            )
        builder.add_articulation(joints)
        builder.end_world()
    return builder.finalize(device=device)


def _sample_joint_state(model: newton.Model) -> tuple[np.ndarray, np.ndarray]:
    """Return joint coordinates with non-identity poses and joint velocities with linear and angular parts."""
    rng = np.random.default_rng(7)
    joint_q = model.joint_q.numpy()
    joint_qd = rng.uniform(-1.0, 1.0, size=model.joint_dof_count).astype(np.float32)
    for joint in range(model.joint_count):
        start = model.joint_q_start.numpy()[joint]
        joint_q[start : start + 3] = rng.uniform(-0.5, 0.5, size=3)
        joint_q[start + 3 : start + 7] = np.asarray(
            wp.quat_from_axis_angle(
                wp.normalize(wp.vec3f(*rng.uniform(-1.0, 1.0, size=3))), float(rng.uniform(0.3, 2.0))
            )
        )
    return joint_q, joint_qd


class TestSolverKaminoFreeJoints(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        setup_test_output(self)

    def _eval_ik_qd(self, model: newton.Model, state: newton.State) -> np.ndarray:
        joint_q = wp.zeros_like(model.joint_q)
        joint_qd = wp.zeros_like(model.joint_qd)
        newton.eval_ik(model, state, joint_q, joint_qd)
        return joint_qd.numpy()

    def test_spinning_offset_com_reports_zero_linear_joint_velocity(self):
        """A body spinning about its center of mass has no linear free-joint velocity."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverKamino.register_custom_attributes(builder)
        builder.begin_world()
        body = builder.add_link(com=(0.1, 0.0, 0.0), mass=1.0, inertia=_UNIT_INERTIA, lock_inertia=True)
        builder.add_articulation([builder.add_joint_free(body)])
        builder.end_world()
        model = builder.finalize(device=self.default_device)

        state = model.state()
        state.joint_qd.assign([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = SolverKamino(model)
        solver.reset(state, config=SolverKamino.ResetConfig.preserve())
        np.testing.assert_allclose(state.joint_qd.numpy(), [0.0, 0.0, 0.0, 0.0, 0.0, 2.0], atol=1.0e-6)

        state_next = model.state()
        solver.step(state, state_next, model.control(), contacts=None, dt=_TIME_STEP)
        np.testing.assert_allclose(state_next.body_qd.numpy()[0], [0.0, 0.0, 0.0, 0.0, 0.0, 2.0], atol=1.0e-5)
        np.testing.assert_allclose(state_next.joint_qd.numpy(), [0.0, 0.0, 0.0, 0.0, 0.0, 2.0], atol=1.0e-5)

    def test_free_joint_velocities_match_eval_ik(self):
        """Report free joint velocities as eval_ik does, after a step and after a reset that preserves bodies."""
        model = _build_free_joint_model(self.default_device)
        rng = np.random.default_rng(3)
        state = model.state()
        joint_q, _ = _sample_joint_state(model)
        state.joint_q.assign(joint_q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        state.body_qd.assign(rng.uniform(-1.0, 1.0, size=(model.body_count, 6)).astype(np.float32))

        solver = SolverKamino(model)
        solver.reset(state, config=SolverKamino.ResetConfig.preserve())
        np.testing.assert_allclose(state.joint_qd.numpy(), self._eval_ik_qd(model, state), atol=1.0e-5)

        state_next = model.state()
        solver.step(state, state_next, model.control(), contacts=None, dt=_TIME_STEP)
        np.testing.assert_allclose(state_next.joint_qd.numpy(), self._eval_ik_qd(model, state_next), atol=1.0e-5)

    def test_free_joint_velocity_round_trip(self):
        """Joint velocities survive eval_fk, a reset from joint velocities, and a force-free step."""
        model = _build_free_joint_model(self.default_device)
        joint_q, joint_qd = _sample_joint_state(model)
        reference = model.state()
        reference.joint_q.assign(joint_q)
        reference.joint_qd.assign(joint_qd)
        newton.eval_fk(model, reference.joint_q, reference.joint_qd, reference)

        # The root joints have the world as parent, so their joint velocities stay constant without forces.
        root_joints = np.flatnonzero(model.joint_parent.numpy() < 0)
        root_bodies = model.joint_child.numpy()[root_joints]
        root_dofs = np.concatenate(
            [np.arange(model.joint_qd_start.numpy()[j], model.joint_qd_start.numpy()[j] + 6) for j in root_joints]
        )

        # The floating-base reset moves only the base bodies, so only those are checked. The forward
        # kinematics solve cannot determine a body behind a passive free joint, so it skips world 1.
        configs = {
            "floating_base": (
                SolverKamino.ResetConfig(
                    body_poses=SolverKamino.ResetConfig.Preserve(),
                    body_velocities=SolverKamino.ResetConfig.Preserve(),
                    base_pose=SolverKamino.ResetConfig.FromJointQ(),
                    base_velocity=SolverKamino.ResetConfig.FromJointU(),
                ),
                None,
                root_bodies,
                root_dofs,
            ),
            "forward_kinematics": (
                SolverKamino.ResetConfig.from_joints(),
                wp.array([True, False, False], dtype=wp.bool, device=model.device),
                root_bodies[:1],
                root_dofs[:6],
            ),
        }
        for name, (config, world_mask, bodies, dofs) in configs.items():
            with self.subTest(reset=name):
                solver = SolverKamino(model, config=SolverKamino.Config(use_fk_solver=True))
                state = model.state()
                state.joint_q.assign(joint_q)
                state.joint_qd.assign(joint_qd)
                solver.reset(state, world_mask=world_mask, config=config)
                np.testing.assert_allclose(
                    state.body_qd.numpy()[bodies], reference.body_qd.numpy()[bodies], atol=1.0e-5
                )
                np.testing.assert_allclose(state.joint_qd.numpy()[dofs], joint_qd[dofs], atol=1.0e-5)

                state_next = model.state()
                solver.step(state, state_next, model.control(), contacts=None, dt=_TIME_STEP)
                np.testing.assert_allclose(state_next.joint_qd.numpy()[dofs], joint_qd[dofs], atol=1.0e-4)


if __name__ == "__main__":
    wp.init()
    unittest.main(verbosity=2)
