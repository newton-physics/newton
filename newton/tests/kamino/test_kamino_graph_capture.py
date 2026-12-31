# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph capture of :meth:`SolverKamino.step` on never-stepped solvers and states."""

import gc
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino import config as kamino_config
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.solver_configs import (
    make_padmm_dense_config,
    make_padmm_sparse_config,
    make_scc_dense_config,
    make_scc_sparse_config,
)
from newton.tests.unittest_utils import NewtonTestCase

DT = 0.002
_TARGETS = (0.2, -0.2, 2.0, -2.0)


def _build_model(register_attributes: bool = True) -> newton.Model:
    """Build one revolute joint per world with dynamic, friction, and effort-limit rows."""
    builder = newton.ModelBuilder()
    if register_attributes:
        SolverKamino.register_custom_attributes(builder)
    for _ in _TARGETS:
        builder.begin_world()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-4), lock_inertia=True)
        joint = builder.add_joint_revolute(
            -1,
            body,
            axis=newton.Axis.Y,
            armature=0.011,
            friction=0.01,
            effort_limit=0.5,
            target_ke=10.0,
            target_kd=2.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        builder.add_articulation([joint])
        builder.end_world()
    model = builder.finalize()
    model.set_gravity((0.0, 0.0, 0.0))
    return model


def _build_chain() -> newton.Model:
    """Build two worlds, each a 64-link revolute chain swinging under gravity.

    Each link adds five kinematic and one dynamic row, so a world has the 384
    bilateral rows that select SCC's persistent joint-block solver.
    """
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    for _ in range(2):
        builder.begin_world()
        parent, joints = -1, []
        for _ in range(64):
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-2), lock_inertia=True)
            joints.append(
                builder.add_joint_revolute(
                    parent,
                    body,
                    axis=newton.Axis.Y,
                    parent_xform=wp.transform((0.2 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                    armature=0.01,
                    effort_limit=0.5,
                    target_ke=10.0,
                    target_kd=1.0,
                    actuator_mode=newton.JointTargetMode.POSITION,
                )
            )
            parent = body
        builder.add_articulation(joints)
        builder.end_world()
    return builder.finalize()


def _build_large_batch() -> newton.Model:
    """Build 2048 worlds, each an 8-link effort-limited revolute chain swinging under gravity.

    Each world has 48 bilateral and 8 effort-limit rows, which selects SCC's
    nonpersistent joint-block solver with packed coupling and effort-limit condensation.
    """
    chain = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(chain)
    parent, joints = -1, []
    for _ in range(8):
        body = chain.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-2), lock_inertia=True)
        joints.append(
            chain.add_joint_revolute(
                parent,
                body,
                axis=newton.Axis.Y,
                parent_xform=wp.transform((0.2 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                armature=0.01,
                effort_limit=0.5,
                target_ke=10.0,
                target_kd=1.0,
                actuator_mode=newton.JointTargetMode.POSITION,
            )
        )
        parent = body
    chain.add_articulation(joints)
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    builder.replicate(chain, 2048)
    return builder.finalize()


def _make_lox_config(**kwargs) -> SolverKamino.Config:
    return SolverKamino.Config(dynamics_solver="lox", use_fk_solver=False, **kwargs)


def _make_scc_joint_block_config() -> SolverKamino.Config:
    return make_scc_sparse_config(scc=kamino_config.SCCSolverConfig(use_schur_complement=True))


# SCC joint-block components a captured step must select. The selection is silent, so
# without these checks a row could fall back to the ordinary solve and still pass.
_PERSISTENT_JOINT_BLOCKS = {
    "joint_blocks": "persistent",
    "packed_coupling": False,
    "effort_limit_condensation": False,
}
_LARGE_BATCH_JOINT_BLOCKS = {
    "joint_blocks": "nonpersistent",
    "packed_coupling": True,
    "effort_limit_condensation": True,
}


def _joint_block_components(solver: SolverKamino) -> dict:
    """Report which SCC joint-block components the solver selected."""
    path = solver._solver_kamino._solver_fd._sparse_path
    blocks = path.joint_block_solver
    return {
        "joint_blocks": None if blocks is None else ("persistent" if blocks._persistent else "nonpersistent"),
        "packed_coupling": path.packed_coupling is not None,
        "effort_limit_condensation": path.effort_limit_condensation is not None,
    }


def _make_simulation(model: newton.Model, config: SolverKamino.Config, targets=None):
    """Create a never-stepped solver with fresh ping-pong states."""
    solver = SolverKamino(model, config)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    if targets is not None:
        control.joint_target_q.assign(targets)
    return solver, state_0, state_1, control


def _step_twice(solver, state_0, state_1, control):
    solver.step(state_0, state_1, control, None, DT)
    solver.step(state_1, state_0, control, None, DT)


class TestKaminoGraphCapture(NewtonTestCase):
    def setUp(self):
        """Initialize the shared public Kamino test context."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

    def test_first_use_capture_and_replay(self):
        """Capture the first-ever steps of a solver and replay them against eager stepping."""
        if not wp.get_device().is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        if not wp.is_conditional_graph_supported():
            self.skipTest("The captured solver loops require conditional CUDA graphs")
        model, chain, large_batch = _build_model(), _build_chain(), _build_large_batch()
        # Each row allocates or branches differently on its first captured step.
        rows = {
            "padmm_dense": (model, make_padmm_dense_config, None),
            "padmm_sparse": (model, make_padmm_sparse_config, None),
            "padmm_sparse_solver_info": (model, lambda: make_padmm_sparse_config(collect_solver_info=True), None),
            "padmm_sparse_metrics": (model, lambda: make_padmm_sparse_config(compute_solution_metrics=True), None),
            "scc_dense": (model, make_scc_dense_config, None),
            "scc_sparse": (model, make_scc_sparse_config, None),
            "lox": (model, _make_lox_config, None),
            # Test configs for path that is only taken while capturing, so eager
            # stepping is the reference for its optimized solve; the Jacobian
            # changes on every replayed step.
            "scc_sparse_joint_blocks": (chain, _make_scc_joint_block_config, _PERSISTENT_JOINT_BLOCKS),
            "scc_sparse_joint_blocks_large_batch": (
                large_batch,
                _make_scc_joint_block_config,
                _LARGE_BATCH_JOINT_BLOCKS,
            ),
        }
        for name, (row_model, config_factory, joint_block_components) in rows.items():
            with self.subTest(config=name):
                targets = _TARGETS if row_model is model else None
                solver, state_0, state_1, control = _make_simulation(row_model, config_factory(), targets)
                for _ in range(2):
                    _step_twice(solver, state_0, state_1, control)
                expected_qd = state_0.joint_qd.numpy()
                self.assertGreater(np.abs(expected_qd).max(), 1.0e-3)

                solver, state_0, state_1, control = _make_simulation(row_model, config_factory(), targets)
                with wp.ScopedCapture() as capture:
                    _step_twice(solver, state_0, state_1, control)
                if joint_block_components is not None:
                    self.assertEqual(_joint_block_components(solver), joint_block_components)
                for _ in range(2):
                    wp.capture_launch(capture.graph)
                np.testing.assert_allclose(state_0.joint_qd.numpy(), expected_qd, rtol=1.0e-4, atol=1.0e-6)

    def test_graph_replacement_on_fresh_states(self):
        """Replay a recaptured graph after the first, never-launched capture is destroyed."""
        if not wp.get_device().is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        if not wp.is_conditional_graph_supported():
            self.skipTest("The captured solver loops require conditional CUDA graphs")
        model = _build_model()

        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config(), _TARGETS)
        for _ in range(2):
            _step_twice(solver, state_0, state_1, control)
        expected_qd = state_0.joint_qd.numpy()
        expected_effort = state_0.joint_lambdas_tau.numpy()
        self.assertTrue(np.all(np.abs(expected_qd) > 1.0e-3))

        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config(), _TARGETS)
        with wp.ScopedCapture() as discarded:
            _step_twice(solver, state_0, state_1, control)
        with wp.ScopedCapture() as capture:
            _step_twice(solver, state_0, state_1, control)
        # Destroy the first graph: nothing the solver or the states keep may be owned by it.
        del discarded
        gc.collect()
        wp.synchronize()
        for _ in range(2):
            wp.capture_launch(capture.graph)
        np.testing.assert_allclose(state_0.joint_qd.numpy(), expected_qd, rtol=1.0e-4, atol=1.0e-6)
        np.testing.assert_allclose(state_0.joint_lambdas_tau.numpy(), expected_effort, rtol=1.0e-4, atol=1.0e-6)

        # Release everything inside the test so invalid frees are reported here.
        del capture, solver, state_0, state_1, control
        gc.collect()
        wp.synchronize()

    def test_capture_with_immovable_joint(self):
        """Keep the registered ``joint_lambdas`` when a joint between immovable bodies has no constraint rows."""
        if not wp.get_device().is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        if not wp.is_conditional_graph_supported():
            self.skipTest("The captured solver loops require conditional CUDA graphs")
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        inertia = wp.mat33(np.eye(3) * 1.0e-2)
        for _ in range(2):
            builder.begin_world()
            base = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True, is_kinematic=True)
            link = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
            fixed = builder.add_joint_fixed(-1, base)
            hinge = builder.add_joint_revolute(
                base, link, axis=newton.Axis.Y, child_xform=wp.transform((-0.2, 0.0, 0.0), wp.quat_identity())
            )
            builder.add_articulation([fixed, hinge])
            builder.end_world()
        model = builder.finalize()

        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config())
        for _ in range(2):
            _step_twice(solver, state_0, state_1, control)
        expected_qd = state_0.joint_qd.numpy()
        expected_lambdas = state_0.joint_lambdas.numpy()
        # Per world, 6 entries for the fixed joint without rows, then 5 for the hinge.
        per_world = expected_lambdas.reshape(2, 11)
        np.testing.assert_array_equal(per_world[:, :6], 0.0)
        self.assertTrue(np.all(np.abs(per_world[:, 6:]).max(axis=1) > 1.0))

        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config())
        with wp.ScopedCapture() as capture:
            _step_twice(solver, state_0, state_1, control)
        for _ in range(2):
            wp.capture_launch(capture.graph)
        np.testing.assert_allclose(state_0.joint_qd.numpy(), expected_qd, rtol=1.0e-4, atol=1.0e-6)
        np.testing.assert_allclose(state_0.joint_lambdas.numpy(), expected_lambdas, rtol=1.0e-4, atol=1.0e-4)

        # A replay must not clear the warm start of its input state.
        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config())
        with wp.ScopedCapture() as capture:
            solver.step(state_0, state_1, control, None, DT)
        state_0.joint_lambdas.assign(expected_lambdas)
        for _ in range(2):
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(state_0.joint_lambdas.numpy(), expected_lambdas)

    def test_capture_requires_state_attributes(self):
        """Reject captures that would allocate state attributes, which every replay would clear."""
        if not wp.get_device().is_cuda:
            self.skipTest("CUDA graph capture requires a CUDA device")
        if not wp.is_conditional_graph_supported():
            self.skipTest("The captured solver loops require conditional CUDA graphs")
        model = _build_model(register_attributes=False)

        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config(), _TARGETS)
        with self.assertRaisesRegex(RuntimeError, "register_custom_attributes"), wp.ScopedCapture():
            _step_twice(solver, state_0, state_1, control)
        with self.assertRaisesRegex(RuntimeError, "register_custom_attributes"), wp.ScopedCapture():
            solver.reset(state_0)

        # Uncaptured steps allocate the attributes, and replays then keep the warm start.
        for _ in range(3):
            _step_twice(solver, state_0, state_1, control)
        expected_qd = state_0.joint_qd.numpy()
        expected_effort = state_0.joint_lambdas_tau.numpy()

        solver, state_0, state_1, control = _make_simulation(model, make_padmm_dense_config(), _TARGETS)
        _step_twice(solver, state_0, state_1, control)
        with wp.ScopedCapture() as capture:
            _step_twice(solver, state_0, state_1, control)
        for _ in range(2):
            wp.capture_launch(capture.graph)
        np.testing.assert_allclose(state_0.joint_qd.numpy(), expected_qd, rtol=1.0e-4, atol=1.0e-6)
        np.testing.assert_allclose(state_0.joint_lambdas_tau.numpy(), expected_effort, rtol=1.0e-4, atol=1.0e-6)


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main(verbosity=2)
