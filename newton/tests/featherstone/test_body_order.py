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


def _build_chain(device, joint_types: tuple[str, ...], child_first: bool) -> tuple[newton.Model, list[int]]:
    """Build a serial chain, and return its joints from the root to the tip whatever order they are created in."""
    builder = newton.ModelBuilder()
    links = [builder.add_link(mass=m, inertia=wp.mat33(np.eye(3) * 0.1 * m)) for m in range(1, len(joint_types) + 1)]
    joints = [-1] * len(links)
    order = range(len(links))
    for i in reversed(order) if child_first else order:
        parent = links[i - 1] if i else -1
        parent_xform = wp.transform((0.5, 0.0, 0.0), wp.quat_identity())
        child_xform = wp.transform((-0.5, 0.0, 0.0), wp.quat_identity())
        if joint_types[i] == "free":
            joints[i] = builder.add_joint_free(links[i], parent=parent, parent_xform=parent_xform)
        else:
            axis = (0.0, 1.0, 0.0) if i % 2 else (0.0, 0.0, 1.0)
            joints[i] = builder.add_joint_revolute(
                parent, links[i], axis=axis, parent_xform=parent_xform, child_xform=child_xform
            )
    builder.add_articulation(sorted(joints))
    rng = np.random.default_rng(42)
    for joint_type, joint in zip(joint_types, joints, strict=True):
        dof = builder.joint_qd_start[joint]
        dof_count = 6 if joint_type == "free" else 1
        builder.joint_qd[dof : dof + dof_count] = rng.uniform(-2.0, 2.0, dof_count).tolist()
        if joint_type == "revolute":
            builder.joint_q[builder.joint_q_start[joint]] = rng.uniform(-0.5, 0.5)
    return builder.finalize(device=device), joints


def _by_joint(values: wp.array, model: newton.Model, joints: list[int]) -> np.ndarray:
    """Return per-DOF values from the root to the tip of a chain."""
    starts = model.joint_qd_start.numpy()
    return np.concatenate([values.numpy()[starts[joint] : starts[joint + 1]] for joint in joints])


JOINT_CHAINS = (
    ("revolute", "revolute", "revolute"),
    ("free", "revolute", "revolute"),
    # The solver updates the poses again from the first free joint that has a parent
    ("revolute", "free", "revolute", "revolute", "revolute"),
)


def test_step_is_independent_of_joint_order(test, device):
    """Give the same motion when a child's joint is listed before its parent's."""
    for joint_types in JOINT_CHAINS:
        with test.subTest(joint_types=joint_types):
            results = []
            for child_first in (False, True):
                model, joints = _build_chain(device, joint_types, child_first)
                state_in, state_out = model.state(), model.state()
                control = model.control()
                solver = newton.solvers.SolverFeatherstone(model)
                for _ in range(20):
                    state_in.clear_forces()
                    solver.step(state_in, state_out, control, None, 1.0e-2)
                    state_in, state_out = state_out, state_in
                results.append(
                    (_by_joint(state_in.joint_qd, model, joints), state_in.body_q.numpy(), state_in.body_qd.numpy())
                )
            for actual, expected in zip(results[1], results[0], strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_inverse_dynamics_is_independent_of_joint_order(test, device):
    """Give the same gravity and Coriolis forces when a child's joint is listed before its parent's."""
    for joint_types in JOINT_CHAINS:
        with test.subTest(joint_types=joint_types):
            results = []
            for child_first in (False, True):
                model, joints = _build_chain(device, joint_types, child_first)
                state = model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                forces = [wp.zeros(model.joint_dof_count, dtype=float, device=device) for _ in range(2)]
                newton.eval_inverse_dynamics_passive(model, state, gravity_force=forces[0], coriolis_force=forces[1])
                results.append([_by_joint(force, model, joints) for force in forces])
            for actual, expected in zip(results[1], results[0], strict=True):
                test.assertGreater(np.abs(expected).max(), 0.1)
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


class TestFeatherstoneBodyOrder(unittest.TestCase):
    pass


for _test in (
    test_mass_matrix_uses_child_bodies,
    test_step_is_independent_of_joint_order,
    test_inverse_dynamics_is_independent_of_joint_order,
):
    add_function_test(TestFeatherstoneBodyOrder, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
