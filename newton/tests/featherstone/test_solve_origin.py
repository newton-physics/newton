# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices

MASS = 0.1
LENGTH = 0.1
GRAVITY = 9.81


def _build_arm(device, position) -> newton.Model:
    """Build two level links hinged to each other and to the world at ``position``."""
    inertia = wp.mat33(MASS * LENGTH**2 * np.diag([0.001, 1.0 / 12.0, 1.0 / 12.0]))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
    links = [builder.add_link(mass=MASS, com=(LENGTH / 2.0, 0.0, 0.0), inertia=inertia) for _ in range(2)]
    joints = [
        builder.add_joint_revolute(
            -1, links[0], axis=(0.0, 1.0, 0.0), parent_xform=wp.transform(position, wp.quat_identity())
        ),
        builder.add_joint_revolute(
            links[0],
            links[1],
            axis=(0.0, 1.0, 0.0),
            parent_xform=wp.transform((LENGTH, 0.0, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def test_fixed_base_acceleration_far_from_origin(test, device, use_tile_gemm):
    """The motion of an arm released from rest must not depend on where the arm stands."""
    # uniform rods: mass matrix and gravity torques about the two hinges
    mass_matrix = MASS * LENGTH**2 * np.array([[8.0 / 3.0, 5.0 / 6.0], [5.0 / 6.0, 1.0 / 3.0]])
    gravity_torque = MASS * GRAVITY * LENGTH * np.array([2.0, 0.5])
    expected = np.linalg.solve(mass_matrix, gravity_torque)
    dt = 1.0e-3

    for position in ((0.0, 0.0, 1.0), (100.0, 0.0, 1.0), (60.0, -80.0, 1.0)):
        with test.subTest(position=position):
            model = _build_arm(device, position)
            state_in, state_out = model.state(), model.state()
            newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
            solver = newton.solvers.SolverFeatherstone(model, use_tile_gemm=use_tile_gemm)
            solver.step(state_in, state_out, model.control(), None, dt)
            np.testing.assert_allclose(state_out.joint_qd.numpy() / dt, expected, rtol=1.0e-3)


class TestFeatherstoneSolveOrigin(unittest.TestCase):
    pass


for use_tile_gemm in (False, True):
    add_function_test(
        TestFeatherstoneSolveOrigin,
        f"test_fixed_base_acceleration_far_from_origin_{'tile' if use_tile_gemm else 'dense'}",
        test_fixed_base_acceleration_far_from_origin,
        devices=get_test_devices(),
        use_tile_gemm=use_tile_gemm,
    )

if __name__ == "__main__":
    unittest.main(verbosity=2)
