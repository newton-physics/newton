# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _add_double_pendulum(builder: newton.ModelBuilder, child_link_first: bool = False) -> list[int]:
    """Add a double pendulum whose links differ in mass, with its joints in parent-first order."""

    def add_link(mass):
        return builder.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * 0.1 * mass))

    if child_link_first:
        child, root = add_link(5.0), add_link(1.0)
    else:
        root, child = add_link(1.0), add_link(5.0)

    child_xform = wp.transform((-0.5, 0.0, 0.0), wp.quat_identity())
    parent_xform = wp.transform((0.5, 0.0, 0.0), wp.quat_identity())
    joints = [
        builder.add_joint_revolute(-1, root, axis=(0.0, 1.0, 0.0), child_xform=child_xform),
        builder.add_joint_revolute(
            root, child, axis=(0.0, 1.0, 0.0), parent_xform=parent_xform, child_xform=child_xform
        ),
    ]
    builder.add_articulation(joints)
    return joints


def _add_mechanism_with_loop_joint(builder: newton.ModelBuilder):
    """Add an articulation with a loop-closing joint, so that later joints and bodies have different indices."""
    joints = _add_double_pendulum(builder)
    builder.add_joint_ball(
        -1, builder.joint_child[joints[-1]], parent_xform=wp.transform((2.0, 0.0, 0.0), wp.quat_identity())
    )


def _simulate(device, before=None, child_link_first=False, **solver_kwargs) -> np.ndarray:
    """Return the joint velocities of a swinging double pendulum after a few steps."""
    builder = newton.ModelBuilder()
    if before is not None:
        before(builder)
    joints = _add_double_pendulum(builder, child_link_first)
    dofs = [builder.joint_qd_start[joint] for joint in joints]
    for dof, velocity in zip(dofs, (2.0, 5.0), strict=True):
        builder.joint_qd[dof] = velocity
    model = builder.finalize(device=device)
    state_in, state_out = model.state(), model.state()
    control = model.control()
    solver = newton.solvers.SolverFeatherstone(model, **solver_kwargs)
    for _ in range(20):
        state_in.clear_forces()
        solver.step(state_in, state_out, control, None, 2.0e-3)
        state_in, state_out = state_out, state_in
    return state_in.joint_qd.numpy()[dofs]


def test_mass_matrix_uses_child_bodies(test, device):
    """Use the inertia of each joint's child body, whose index can differ from the joint's.

    The indices differ when the links are not created in the order of the joints, or when an
    earlier part of the model has a different number of joints and bodies.
    """
    cases = {
        "child link first": {"child_link_first": True},
        "jointless link before": {"before": lambda builder: builder.add_link(mass=50.0, inertia=wp.mat33(np.eye(3)))},
        "loop joint before": {"before": _add_mechanism_with_loop_joint},
    }
    for use_tile_gemm in (False, True):
        expected = _simulate(device, use_tile_gemm=use_tile_gemm)
        # The pendulum swings, so that the velocities depend on the mass matrix
        test.assertGreater(np.abs(expected - (2.0, 5.0)).min(), 0.1)
        for name, kwargs in cases.items():
            with test.subTest(case=name, use_tile_gemm=use_tile_gemm):
                actual = _simulate(device, use_tile_gemm=use_tile_gemm, **kwargs)
                np.testing.assert_allclose(actual, expected, rtol=1e-5)


class TestFeatherstoneBodyOrder(unittest.TestCase):
    pass


add_function_test(
    TestFeatherstoneBodyOrder,
    "test_mass_matrix_uses_child_bodies",
    test_mass_matrix_uses_child_bodies,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
