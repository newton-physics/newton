# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the decoupling of joint friction and effort rows from joint dynamics rows."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.dynamics.delassus import _set_decoupled_coupled_rows
from newton._src.solvers.kamino._src.dynamics.dual import DualProblem
from newton._src.solvers.kamino._src.dynamics.joint_decoupling import DecoupledJointDof, DynamicJointDecoupling
from newton._src.solvers.kamino._src.linalg import LLTBlockedSolver
from newton._src.solvers.kamino._src.solvers.padmm import PADMMSolver, PADMMWarmStartMode
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.make import make_containers, update_containers
from newton.tests.unittest_utils import NewtonTestCase


def _build_decoupled_model(num_joints: int = 3, friction: float = 0.5, effort_limit: float = 2.0) -> ModelKamino:
    """Build one world with revolute joints that each have a joint dynamics, friction and effort row.

    A zero ``friction`` and an unbounded ``effort_limit`` give the joints a joint dynamics row only.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverKamino.register_custom_attributes(builder)
    parent = -1
    joints = []
    for _ in range(num_joints):
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                axis=newton.Axis.Z,
                armature=0.1,
                friction=friction,
                target_ke=10.0,
                target_kd=1.0,
                effort_limit=effort_limit,
                actuator_mode=newton.JointTargetMode.POSITION,
            )
        )
        parent = body
    builder.add_articulation(joints)
    return ModelKamino.from_newton(builder.finalize(device=test_context.device))


def _make_dual_problem(model: ModelKamino) -> tuple[DualProblem, ModelKamino]:
    """Build the dense dual problem of a model with joint decoupling, as PADMM uses it."""
    model, data, state, limits, _, jacobians = make_containers(model=model, sparse=False)
    update_containers(model=model, data=data, state=state, limits=limits, jacobians=jacobians)
    problem = DualProblem(
        model=model,
        data=data,
        limits=limits,
        jacobians=jacobians,
        solver=LLTBlockedSolver,
        sparse=False,
        decouple_joint_dynamics=True,
    )
    problem.build(model=model, data=data, limits=limits, jacobians=jacobians)
    return problem, model


class TestDynamicJointDecoupling(NewtonTestCase):
    """The change of variables of :class:`DynamicJointDecoupling` and its uses."""

    def setUp(self):
        """Initialize the shared public Kamino test context."""
        if not test_context.setup_done:
            setup_tests(clear_cache=False)

        setup_test_output(self)

        # Constructs the constraint offsets of the model
        self.model, *_ = make_containers(model=_build_decoupled_model())
        self.decoupling = DynamicJointDecoupling(self.model)
        self.table = self.decoupling.dofs.numpy()
        self.num_rows = self.model.size.sum_of_max_total_cts
        self.rng = np.random.default_rng(3)

    def _shares(self, low: float, high: float) -> np.ndarray:
        return self.rng.uniform(low, high, self.decoupling.num_dofs).astype(np.float32)

    def test_dof_table(self):
        """Each joint DoF pairs its joint dynamics row with its friction and effort rows."""
        self.assertEqual(self.decoupling.num_dofs, 3)
        rows = np.concatenate([self.table["dynamic_row"], self.table["friction_row"], self.table["effort_row"]])
        self.assertTrue(np.all(rows >= 0))
        self.assertEqual(np.unique(rows).size, rows.size)

    def test_decouple_solution(self):
        """Decoupling a preconditioned solution of the original rows applies the change of variables."""
        device = self.model.device
        c = self._shares(0.1, 0.9) - 1.0
        self.decoupling.coupling_coef.assign(c)
        P = self.rng.uniform(0.5, 2.0, self.num_rows).astype(np.float32)
        # Preconditioned impulses x = lambda / P and velocities z = P v of the original rows
        x = self.rng.standard_normal(self.num_rows).astype(np.float32)
        z = self.rng.standard_normal(self.num_rows).astype(np.float32)
        x_wp = wp.array(x, dtype=wp.float32, device=device)
        z_wp = wp.array(z, dtype=wp.float32, device=device)

        self.decoupling.decouple_solution(wp.array(P, dtype=wp.float32, device=device), x_wp, z_wp)

        lambdas, v_plus = P * x, z / P
        decoupled_lambdas, decoupled_v_plus = P * x_wp.numpy(), z_wp.numpy() / P
        q, f, e = self.table["dynamic_row"], self.table["friction_row"], self.table["effort_row"]
        # lambda_q' = lambda_q - c (lambda_f + lambda_e), and v_f' = v_f + c v_q
        np.testing.assert_allclose(
            decoupled_lambdas[q], lambdas[q] - c * (lambdas[f] + lambdas[e]), rtol=1e-5, atol=1e-6
        )
        for row in (f, e):
            np.testing.assert_allclose(decoupled_v_plus[row], v_plus[row] + c * v_plus[q], rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(x_wp.numpy()[row], x[row])
        np.testing.assert_array_equal(z_wp.numpy()[q], z[q])

    def _rebase(self, c_old: np.ndarray, c_new: np.ndarray, lambdas: np.ndarray, v_plus: np.ndarray):
        """Rebase a solution from the coupling coefficients ``c_old`` to ``c_new``."""
        device = self.model.device
        self.decoupling.solution_coupling_coef.assign(c_old)
        self.decoupling.coupling_coef.assign(c_new)
        lambdas_wp = wp.array(lambdas, dtype=wp.float32, device=device)
        v_plus_wp = wp.array(v_plus, dtype=wp.float32, device=device)
        self.decoupling.rebase_solution(lambdas_wp, v_plus_wp)
        return lambdas_wp.numpy(), v_plus_wp.numpy()

    def _dense_coupling_coef(self, d: float, r: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute the body shares and coupling coefficients from a dense Delassus matrix with
        the body-space term ``d`` and the joint compliance ``r`` for every DoF."""
        device = self.model.device
        n = self.model.size.max_of_max_total_cts
        D = wp.full((1, n * n), d, dtype=wp.float32, device=device)
        dim = wp.array([n], dtype=wp.int32, device=device)
        vio = wp.zeros(1, dtype=wp.int32, device=device)
        inv_m_j = wp.full(self.model.size.sum_of_num_dynamic_joint_cts, r, dtype=wp.float32, device=device)
        self.decoupling.compute_body_share_dense(inv_m_j, dim, vio, D)
        return self.decoupling.body_share.numpy().copy(), self.decoupling.coupling_coef.numpy().copy()

    def test_rebase_solution_preserves_original_variables(self):
        """Rebasing a solution to a new coupling coefficient leaves the original impulses and velocities unchanged."""
        c_old = self._shares(0.1, 0.9) - 1.0
        c_new = self._shares(0.1, 0.9) - 1.0
        lambdas = self.rng.standard_normal(self.num_rows).astype(np.float32)
        v_plus = self.rng.standard_normal(self.num_rows).astype(np.float32)

        rebased_lambdas, rebased_v_plus = self._rebase(c_old, c_new, lambdas, v_plus)

        q, f, e = self.table["dynamic_row"], self.table["friction_row"], self.table["effort_row"]
        # Original impulses lambda_q = lambda_q' + c (lambda_f + lambda_e), and velocities v_f = v_f' - c v_q
        np.testing.assert_allclose(
            rebased_lambdas[q] + c_new * (rebased_lambdas[f] + rebased_lambdas[e]),
            lambdas[q] + c_old * (lambdas[f] + lambdas[e]),
            rtol=1e-5,
            atol=1e-6,
        )
        for row in (f, e):
            np.testing.assert_allclose(
                rebased_v_plus[row] - c_new * rebased_v_plus[q], v_plus[row] - c_old * v_plus[q], rtol=1e-5, atol=1e-6
            )
        # The friction and effort impulses, the joint dynamics velocities, and all other rows are unchanged
        unchanged = np.ones(self.num_rows, dtype=bool)
        unchanged[q] = False
        np.testing.assert_array_equal(rebased_lambdas[unchanged], lambdas[unchanged])
        unchanged = np.ones(self.num_rows, dtype=bool)
        unchanged[f] = False
        unchanged[e] = False
        np.testing.assert_array_equal(rebased_v_plus[unchanged], v_plus[unchanged])
        # The solution is now in the variables of the current coupling coefficient
        np.testing.assert_array_equal(self.decoupling.solution_coupling_coef.numpy(), c_new)

    def test_rebase_solution_with_body_share_close_to_one(self):
        """Rebasing keeps a change of the coupling coefficient that the body share cannot resolve in float32."""
        d, r_old, r_new = 1.0, 1.0e4, 9.999e3
        s_old, c_old = self._dense_coupling_coef(d, r_old)
        s_new, c_new = self._dense_coupling_coef(d, r_new)
        np.testing.assert_array_equal(s_old, s_new)
        np.testing.assert_allclose(c_old, -d / (d + r_old), rtol=1e-6)
        np.testing.assert_allclose(c_new, -d / (d + r_new), rtol=1e-6)
        q, f, e = self.table["dynamic_row"], self.table["friction_row"], self.table["effort_row"]
        lambdas = np.zeros(self.num_rows, dtype=np.float32)
        lambdas[q], lambdas[f], lambdas[e] = 1.0, 1.0e4, 0.0

        rebased_lambdas, _ = self._rebase(c_old, c_new, lambdas, np.zeros(self.num_rows, dtype=np.float32))

        # The original joint dynamics impulse is about 1e-4, which a zero shift would lose entirely
        original = lambdas[q].astype(np.float64) + c_old.astype(np.float64) * lambdas[f]
        rebased = rebased_lambdas[q].astype(np.float64) + c_new.astype(np.float64) * rebased_lambdas[f]
        np.testing.assert_allclose(rebased, original, rtol=0.0, atol=1e-5)
        self.assertTrue(np.all(original > 5e-5))

    def test_scale_rows_dense(self):
        """Scaling the decoupled rows and columns of a dense matrix gives ``S D S``."""
        device = self.model.device
        n = self.model.size.max_of_max_total_cts
        D = self.rng.standard_normal((n, n)).astype(np.float32)
        s = self._shares(0.1, 0.9)
        self.decoupling.body_share.assign(s)
        D_wp = wp.array(D.reshape(1, -1), dtype=wp.float32, device=device)
        dim = wp.array([n], dtype=wp.int32, device=device)
        offset = wp.zeros(1, dtype=wp.int32, device=device)

        self.decoupling.scale_rows_dense(dim, offset, n, D_wp)

        scale = np.ones(n, dtype=np.float32)
        scale[self.table["friction_row"]] = s
        scale[self.table["effort_row"]] = s
        np.testing.assert_allclose(D_wp.numpy().reshape(n, n), scale[:, None] * D * scale[None, :], rtol=1e-6)

    def test_dense_decoupling_world_rows(self):
        """Decouple independent world rows with different sizes and padding."""
        device = self.model.device
        table = np.zeros(2, dtype=DecoupledJointDof.numpy_dtype())
        table[0] = (0, 0, 0, 0, 1, 2)
        table[1] = (1, 1, -1, 3, 4, -1)
        self.decoupling.dofs = wp.array(table, dtype=DecoupledJointDof, device=device)
        self.decoupling.body_share = wp.zeros(2, dtype=wp.float32, device=device)
        self.decoupling.coupling_coef = wp.zeros(2, dtype=wp.float32, device=device)

        blocks = [np.array([[2.0, 0.2, 0.2], [0.2, 3.0, 0.4], [0.2, 0.4, 4.0]]), np.array([[3.0, 0.3], [0.3, 2.0]])]
        sizes, vector_offsets = [3, 2], [0, 3]
        storage = np.full((2, 16), -7.0, dtype=np.float32)
        for i, block in enumerate(blocks):
            storage[i, : block.size] = block.ravel()
        D = wp.array(storage, dtype=wp.float32, device=device)
        dims = wp.array(sizes, dtype=wp.int32, device=device)
        vio = wp.array(vector_offsets, dtype=wp.int32, device=device)
        inv_m_j = wp.array([0.5, 0.75], dtype=wp.float32, device=device)
        inv_m_a = wp.array([0.4], dtype=wp.float32, device=device)

        self.decoupling.compute_body_share_dense(inv_m_j, dims, vio, D)
        shares = np.array([0.5 / 0.7, 0.75 / 1.05])
        np.testing.assert_allclose(self.decoupling.body_share.numpy(), shares, rtol=1e-6)
        np.testing.assert_allclose(self.decoupling.coupling_coef.numpy(), [-0.2 / 0.7, -0.3 / 1.05], rtol=1e-6)
        self.decoupling.scale_rows_dense(dims, vio, max(sizes), D)
        self.decoupling.add_joint_terms_dense(inv_m_j, inv_m_a, dims, vio, D)

        for i, block in enumerate(blocks):
            s = shares[i]
            c = (s - 1.0) ** 2 * [0.5, 0.75][i]
            scale = np.array([1.0] + [s] * (sizes[i] - 1))
            expected = scale[:, None] * block * scale[None, :]
            expected[0, 1:] = 0.0
            expected[1:, 0] = 0.0
            expected[1:, 1:] += c
            if i == 0:
                expected[2, 2] += (1.0 - s * s) * 0.4
            storage[i, : block.size] = expected.ravel()
        np.testing.assert_allclose(D.numpy(), storage, rtol=1e-6, atol=1e-6)

    def test_coupled_rows_with_zero_body_share(self):
        """A zero body share, from a zero joint compliance, gives finite zero couplings."""
        device = self.model.device
        self.decoupling.body_share.zero_()
        self.decoupling.coupling_coef.fill_(-1.0)
        inv_m_j = wp.zeros(self.model.size.sum_of_num_dynamic_joint_cts, dtype=wp.float32, device=device)
        coupled_row = wp.full((self.num_rows, 2), -1, dtype=wp.int32, device=device)
        coupled_coef = wp.full((self.num_rows, 2), 1.0, dtype=wp.float32, device=device)
        wp.launch(
            _set_decoupled_coupled_rows,
            dim=self.decoupling.num_dofs,
            inputs=[
                self.decoupling.dofs,
                self.decoupling.body_share,
                self.decoupling.coupling_coef,
                inv_m_j,
                wp.zeros(1, dtype=wp.int32, device=device),
                None,
            ],
            outputs=[coupled_row, coupled_coef],
            device=device,
        )
        rows = np.concatenate([self.table["dynamic_row"], self.table["friction_row"], self.table["effort_row"]])
        np.testing.assert_array_equal(coupled_coef.numpy()[rows], 0.0)

    def test_solve_records_solution_coupling_coef(self):
        """A cold-started PADMM solve records the coupling coefficient its solution is expressed in."""
        problem, model = _make_dual_problem(_build_decoupled_model())
        decoupling = problem.joint_decoupling
        coupling_coef = decoupling.coupling_coef.numpy()
        self.assertTrue(np.all((coupling_coef > -1.0) & (coupling_coef < 0.0)))
        solver = PADMMSolver(model=model, problem=problem, warmstart=PADMMWarmStartMode.INTERNAL)
        solver.reset()
        solver.coldstart()
        solver.solve(problem=problem)
        # An internal warm-start of the next solve rebases from this coupling coefficient
        np.testing.assert_array_equal(decoupling.solution_coupling_coef.numpy(), coupling_coef)

    def test_finalize_drops_decoupling_of_previous_model(self):
        """Finalizing a dual problem for a model without decoupled DoFs drops the previous decoupling."""
        problem, _ = _make_dual_problem(_build_decoupled_model())
        self.assertIsNotNone(problem.joint_decoupling)
        model, data, _, limits, _, jacobians = make_containers(
            model=_build_decoupled_model(friction=0.0, effort_limit=float("inf")), sparse=False
        )
        problem.finalize(model=model, jacobians=jacobians, data=data, limits=limits)
        self.assertIsNone(problem.joint_decoupling)


if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # Run all tests
    unittest.main(verbosity=2)
