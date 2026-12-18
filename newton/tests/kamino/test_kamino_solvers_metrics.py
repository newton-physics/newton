# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for `solvers/metrics.py`."""

import logging
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.dynamics.dual import DualProblem
from newton._src.solvers.kamino._src.integrators.euler import integrate_euler_semi_implicit
from newton._src.solvers.kamino._src.kinematics.jacobians import SparseSystemJacobians
from newton._src.solvers.kamino._src.solvers.metrics import SolutionMetrics
from newton._src.solvers.kamino._src.solvers.padmm import PADMMSolver
from newton._src.solvers.kamino._src.solvers.padmm.types import PADMMData
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.test_kamino_solvers_padmm import TestSetup
from newton.tests.kamino.utils.extract import (
    extract_cts_jacobians,
    extract_delassus,
    extract_info_vectors,
    extract_problem_vector,
)
from newton.tests.kamino.utils.make import make_containers, update_containers
from newton.tests.unittest_utils import NewtonTestCase
from newton.tests.utils.basics import build_box_on_plane, build_boxes_hinged
from newton.tests.utils.testing import build_free_joint_test, build_unary_revolute_joint_test

logger = logging.getLogger(__name__)

###
# Helpers
###


def compute_metrics_numpy(problem: DualProblem, solver_data: PADMMData) -> dict[np.ndarray]:
    """Compute the solver metrics with numpy, using float64."""
    output = {}
    output["r_v_plus"] = []
    output["s"] = []
    output["f_ccp"] = []
    output["f_ncp"] = []
    output["v_aug"] = []
    output["r_ncp_p"] = []
    output["r_ncp_d"] = []
    output["r_ncp_c"] = []
    output["r_vi_natmap"] = []

    D = extract_delassus(problem.delassus, only_active_dims=True)
    num_matrices = len(D)

    lambdas = extract_problem_vector(problem.delassus, solver_data.solution.lambdas.numpy().astype(np.float64), True)
    v_plus_est = extract_problem_vector(problem.delassus, solver_data.solution.v_plus.numpy().astype(np.float64), True)
    v_f = extract_problem_vector(problem.delassus, problem.data.v_f.numpy().astype(np.float64), True)
    P = extract_problem_vector(problem.delassus, problem.data.P.numpy().astype(np.float64), True)
    sigma = solver_data.state.sigma.numpy().astype(np.float64)

    mu = extract_info_vectors(
        problem.data.cio.numpy(), problem.data.mu.numpy().astype(np.float64), problem.delassus.info.dim.numpy()
    )

    num_bilateral_joint_cts = problem.data.njc.numpy()
    num_bounded_joint_cts = problem.data.nbc.numpy()
    num_contacts = problem.data.nc.numpy()
    num_limits = problem.data.nl.numpy()
    bounded_cts_offset = problem.data.bcio.numpy()
    joint_bounded_cts_group_offset = problem.data.bcgo.numpy()
    contact_group_offset = problem.data.ccgo.numpy()
    limit_group_offset = problem.data.lcgo.numpy()
    bound_lower = problem.data.bound_lower.numpy().astype(np.float64)
    bound_upper = problem.data.bound_upper.numpy().astype(np.float64)

    for mat_id in range(num_matrices):
        D_i = D[mat_id]
        lambdas_i = lambdas[mat_id]
        v_plus_est_i = v_plus_est[mat_id]
        v_f_i = v_f[mat_id]
        mu_i = mu[mat_id]
        P_inv_i = np.reciprocal(P[mat_id])
        sigma_i = sigma[mat_id, 0]

        # Compute the post-event constraint-space velocity from the current solution: v_plus = v_f + D @ lambda
        v_plus_true_i = np.diag(P_inv_i) @ (
            v_f_i + ((D_i - sigma_i * np.identity(len(P_inv_i))) @ (np.diag(P_inv_i) @ lambdas_i))
        )
        # Compute the post-event constraint-space velocity error as: r_v_plus = || v_plus_est - v_plus_true ||_inf
        r_v_plus_i = np.max(np.abs(v_plus_est_i - v_plus_true_i))
        output["r_v_plus"].append(r_v_plus_i)

        # Compute the De Saxce correction for each contact as: s = G(v_plus)
        s_i = np.zeros_like(v_plus_true_i)
        for contact_id in range(num_contacts[mat_id]):
            v_idx = contact_group_offset[mat_id] + 3 * contact_id
            s_i[v_idx + 2] = mu_i[contact_id] * np.linalg.norm(v_plus_true_i[v_idx : v_idx + 2])
        output["s"].append(s_i)

        # Compute the CCP optimization objective as: f_ccp = 0.5 * lambda.dot(v_plus + v_f)
        f_ccp_i = 0.5 * lambdas_i.dot(v_f_i + v_plus_true_i)
        output["f_ccp"].append(f_ccp_i)

        # Compute the NCP optimization objective as:  f_ncp = f_ccp + lambda.dot(s)
        f_ncp_i = f_ccp_i + lambdas_i.dot(s_i)
        output["f_ncp"].append(f_ncp_i)

        # Compute the augmented post-event constraint-space velocity as: v_aug = v_plus + s
        v_aug_i = v_plus_true_i + s_i
        output["v_aug"].append(v_aug_i)

        # Compute the NCP primal residual as: r_p := || lambda - proj_C(lambda) ||_inf
        r_ncp_p_i = 0.0
        for bounded_id in range(num_bounded_joint_cts[mat_id]):
            bound_idx = bounded_cts_offset[mat_id] + bounded_id
            vector_idx = joint_bounded_cts_group_offset[mat_id] + bounded_id
            lower = P[mat_id][vector_idx] * bound_lower[bound_idx]
            upper = P[mat_id][vector_idx] * bound_upper[bound_idx]
            lambda_b = lambdas_i[vector_idx]
            r_b = np.abs(lambda_b - np.clip(lambda_b, lower, upper))
            r_ncp_p_i = max(r_ncp_p_i, r_b)

        for limit_id in range(num_limits[mat_id]):
            lcio = limit_group_offset[mat_id] + limit_id
            r_ncp_p_i = max(r_ncp_p_i, np.abs(lambdas_i[lcio] - max(0.0, lambdas_i[lcio])))

        def project_to_coulomb_cone(x, mu):
            xt_norm = np.linalg.norm(x[:2])
            if mu * xt_norm > -x[2]:
                if xt_norm <= mu * x[2]:
                    return x
                else:
                    ys = (mu * xt_norm + x[2]) / (mu * mu + 1.0)
                    yts = mu * ys / xt_norm
                    return np.array([yts * x[0], yts * x[1], ys])
            return np.zeros(3)

        for contact_id in range(num_contacts[mat_id]):
            ccio = contact_group_offset[mat_id] + 3 * contact_id
            lambda_c = lambdas_i[ccio : ccio + 3] - project_to_coulomb_cone(
                lambdas_i[ccio : ccio + 3], mu_i[contact_id]
            )
            r_ncp_p_i = np.max([r_ncp_p_i, np.max(np.abs(lambda_c))])

        output["r_ncp_p"].append(r_ncp_p_i)

        # Compute the NCP dual residual as: r_d := || v_plus + s - proj_dual_K(v_plus + s)  ||_inf
        r_ncp_d_i = 0.0
        for jid in range(num_bilateral_joint_cts[mat_id]):
            v_j = v_aug_i[jid]
            r_j = np.abs(v_j)
            r_ncp_d_i = max(r_ncp_d_i, r_j)

        for lid in range(num_limits[mat_id]):
            v_l = float(v_aug_i[limit_group_offset[mat_id] + lid])
            v_l -= max(0.0, v_l)
            r_l = np.abs(v_l)
            r_ncp_d_i = max(r_ncp_d_i, r_l)

        def project_to_coulomb_dual_cone(x: np.ndarray, mu: float) -> np.ndarray:
            xn = x[2]
            xt_norm = np.linalg.norm(x[:2])
            y = np.zeros(3)
            if xt_norm > -mu * xn:
                if mu * xt_norm <= xn:
                    y = x
                else:
                    ys = (xt_norm + mu * xn) / (mu * mu + 1.0)
                    yts = ys / xt_norm
                    y[0] = yts * x[0]
                    y[1] = yts * x[1]
                    y[2] = mu * ys
            return y

        for cid in range(num_contacts[mat_id]):
            ccio_c = contact_group_offset[mat_id] + 3 * cid
            mu_c = mu_i[cid]
            v_c = v_aug_i[ccio_c : ccio_c + 3].copy()
            v_c -= project_to_coulomb_dual_cone(v_c, mu_c)
            r_c = np.max(np.abs(v_c))
            r_ncp_d_i = max(r_ncp_d_i, r_c)

        output["r_ncp_d"].append(r_ncp_d_i)

        # Compute generalized complementarity for boxes, limits, and contacts.
        r_ncp_c_i = 0.0
        for bounded_id in range(num_bounded_joint_cts[mat_id]):
            bound_idx = bounded_cts_offset[mat_id] + bounded_id
            vector_idx = joint_bounded_cts_group_offset[mat_id] + bounded_id
            lower = P[mat_id][vector_idx] * bound_lower[bound_idx]
            upper = P[mat_id][vector_idx] * bound_upper[bound_idx]
            velocity = v_aug_i[vector_idx]
            lambda_value = lambdas_i[vector_idx]
            r_b = (lambda_value - lower) * max(velocity, 0.0)
            r_b += (upper - lambda_value) * max(-velocity, 0.0)
            r_ncp_c_i = max(r_ncp_c_i, np.abs(r_b))

        for lid in range(num_limits[mat_id]):
            lcio = limit_group_offset[mat_id] + lid
            v_l = v_aug_i[lcio]
            lambda_l = lambdas_i[lcio]
            r_l = np.abs(v_l * lambda_l)
            r_ncp_c_i = max(r_ncp_c_i, r_l)

        for cid in range(num_contacts[mat_id]):
            ccio = contact_group_offset[mat_id] + 3 * cid
            v_c = v_aug_i[ccio : ccio + 3]
            lambda_c = lambdas_i[ccio : ccio + 3]
            r_c = np.abs(np.dot(v_c, lambda_c))
            r_ncp_c_i = max(r_ncp_c_i, r_c)
        output["r_ncp_c"].append(r_ncp_c_i)

        # Compute the natural-map residuals as: r_natmap = || lambda - proj_C(lambda - (v + s)) ||_inf
        r_vi_natmap_i = 0.0
        for jid in range(num_bilateral_joint_cts[mat_id]):
            r_vi_natmap_i = max(r_vi_natmap_i, np.abs(v_aug_i[jid]))
        for bounded_id in range(num_bounded_joint_cts[mat_id]):
            bound_idx = bounded_cts_offset[mat_id] + bounded_id
            vector_idx = joint_bounded_cts_group_offset[mat_id] + bounded_id
            lower = P[mat_id][vector_idx] * bound_lower[bound_idx]
            upper = P[mat_id][vector_idx] * bound_upper[bound_idx]
            lambda_b = lambdas_i[vector_idx]
            r_b = np.abs(lambda_b - np.clip(lambda_b - v_aug_i[vector_idx], lower, upper))
            r_vi_natmap_i = max(r_vi_natmap_i, r_b)

        for lid in range(num_limits[mat_id]):
            lcio = limit_group_offset[mat_id] + lid
            v_l = v_aug_i[lcio]
            lambda_l = lambdas_i[lcio]
            lambda_l -= np.maximum(0.0, lambda_l - v_l)
            lambda_l = np.abs(lambda_l)
            r_vi_natmap_i = max(r_vi_natmap_i, lambda_l)

        for cid in range(num_contacts[mat_id]):
            ccio = contact_group_offset[mat_id] + 3 * cid
            mu_c = mu_i[cid]
            v_c = v_aug_i[ccio : ccio + 3]
            lambda_c = lambdas_i[ccio : ccio + 3]
            lambda_c -= project_to_coulomb_cone(lambda_c - v_c, mu_c)
            lambda_c = np.abs(lambda_c)
            lambda_c_max = np.max(lambda_c)
            r_vi_natmap_i = max(r_vi_natmap_i, lambda_c_max)

        output["r_vi_natmap"].append(r_vi_natmap_i)

    return output


###
# Tests
###


class TestSolverMetrics(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True for detailed output

        setup_test_output(self, verbose=self.verbose)

        self.seed = 42

    def _evaluate_contact_residuals(
        self, contacts: list[tuple[int, int, float]], max_world_contacts: int = 4
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate contact residuals from explicitly supplied signed distances."""

        def build_two_boxes_on_planes():
            builder = build_box_on_plane()
            return build_box_on_plane(builder=builder)

        # The metric reads no dual problem, which would allocate dense matrices for every contact slot.
        model = ModelKamino.from_newton(build_two_boxes_on_planes().finalize(device=self.default_device))
        model, data, state, limits, detector, _ = make_containers(model, max_world_contacts=max_world_contacts)
        update_containers(model, data, state, limits, detector)
        test_contacts = detector.contacts

        num_contacts = len(contacts)
        wid = test_contacts.wid.numpy()
        cid = test_contacts.cid.numpy()
        gapfunc = test_contacts.gapfunc.numpy()
        wid[:num_contacts] = [contact[0] for contact in contacts]
        cid[:num_contacts] = [contact[1] for contact in contacts]
        gapfunc[:num_contacts] = [(0.0, 0.0, 1.0, contact[2]) for contact in contacts]

        test_contacts.model_active_contacts.assign(np.array([num_contacts], dtype=np.int32))
        test_contacts.world_active_contacts.assign(
            np.bincount([contact[0] for contact in contacts], minlength=2).astype(np.int32)
        )
        test_contacts.wid.assign(wid)
        test_contacts.cid.assign(cid)
        test_contacts.gapfunc.assign(gapfunc)

        metrics = SolutionMetrics(model=model)
        metrics.reset()
        metrics._evaluate_constraint_violations_perf(
            model=model,
            data=data,
            contacts=test_contacts,
        )
        wp.synchronize()
        return metrics.data.r_cts_contacts.numpy(), metrics.data.r_cts_contacts_argmax.numpy()

    def test_00_make_default(self):
        """
        Test creating a SolutionMetrics instance with default initialization.
        """
        # Creating a default solver metrics evaluator without any model
        # should result in an instance without any memory allocation.
        metrics = SolutionMetrics()
        self.assertIsNone(metrics._device)
        self.assertIsNone(metrics._data)
        self.assertIsNone(metrics._buffer_s)
        self.assertIsNone(metrics._buffer_v)

        # Requesting the solver data container when the
        # solver has not been finalized should raise an
        # error since no allocations have been made.
        self.assertRaises(RuntimeError, lambda: metrics.data)

    def test_01_finalize_default(self):
        """
        Test creating a SolutionMetrics instance with default initialization and then finalizing all memory allocations.
        """
        # Create a test setup
        test = TestSetup(builder_fn=build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Creating a default solver metrics evaluator without any model
        # should result in an instance without any memory allocation.
        metrics = SolutionMetrics()

        # Finalize the solver with a model
        metrics.finalize(test.model)

        # Check that the solver has been properly allocated
        self.assertIsNotNone(metrics._data)
        self.assertIsNotNone(metrics._device)
        self.assertIs(metrics._device, test.model.device)
        self.assertIsNotNone(metrics._buffer_s)
        self.assertIsNotNone(metrics._buffer_v)

        # Check allocation sizes
        logger.debug("num_worlds: %s", test.model.size.num_worlds)
        logger.debug("sum_of_max_total_cts: %s", test.model.size.sum_of_max_total_cts)
        logger.debug("buffer_s size: %s", metrics._buffer_s.size)
        logger.debug("buffer_v size: %s", metrics._buffer_v.size)
        self.assertEqual(metrics._buffer_s.size, test.model.size.sum_of_max_total_cts)
        self.assertEqual(metrics._buffer_v.size, test.model.size.sum_of_max_total_cts)
        self.assertEqual(metrics.data.r_eom.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_eom_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_kinematics.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_kinematics_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_cts_joints.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_cts_joints_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_cts_limits.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_cts_limits_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_cts_contacts.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_cts_contacts_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_v_plus.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_v_plus_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_ncp_primal.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_ncp_primal_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_ncp_dual.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_ncp_dual_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_ncp_compl.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_ncp_compl_argmax.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_vi_natmap.size, test.model.size.num_worlds)
        self.assertEqual(metrics.data.r_vi_natmap_argmax.size, test.model.size.num_worlds)

    def test_02_evaluate_trivial_solution(self):
        """
        Tests evaluating metrics on an all-zeros trivial solution.
        """
        # Create the test problem
        test = TestSetup(
            builder_fn=build_box_on_plane,
            max_world_contacts=4,
            gravity=False,
            perturb=False,
            device=self.default_device,
        )

        # Creating a default solver metrics evaluator from the test model
        metrics = SolutionMetrics(model=test.model)

        # Define a trivial solution (all zeros)
        with wp.ScopedDevice(test.model.device):
            sigma = wp.zeros(test.model.size.num_worlds, dtype=wp.vec2f)
            lambdas = wp.zeros(test.model.size.sum_of_max_total_cts, dtype=wp.float32)
            v_plus = wp.zeros(test.model.size.sum_of_max_total_cts, dtype=wp.float32)

        # Build the test problem and integrate the state over a single time-step
        test.build()
        integrate_euler_semi_implicit(model=test.model, data=test.data)

        nl = test.limits.model_active_limits.numpy()[0] if test.limits.model_max_limits_host > 0 else 0
        nc = test.contacts.model_active_contacts.numpy()[0] if test.contacts.model_max_contacts_host > 0 else 0
        logger.debug("num active limits: %s", nl)
        logger.debug("num active contacts: %s\n", nc)
        self.assertEqual(nl, 0)
        self.assertEqual(nc, 4)

        # Compute the metrics on the trivial solution
        metrics.reset()
        metrics.evaluate(
            sigma=sigma,
            lambdas=lambdas,
            v_plus=v_plus,
            model=test.model,
            data=test.data,
            state_p=test.state_p,
            problem=test.problem,
            jacobians=test.jacobians,
            limits=test.limits,
            contacts=test.contacts,
        )

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("metrics.r_eom: %s", metrics.data.r_eom)
            logger.debug("metrics.r_kinematics: %s", metrics.data.r_kinematics)
            logger.debug("metrics.r_cts_joints: %s", metrics.data.r_cts_joints)
            logger.debug("metrics.r_cts_limits: %s", metrics.data.r_cts_limits)
            logger.debug("metrics.r_cts_contacts: %s", metrics.data.r_cts_contacts)
            logger.debug("metrics.r_v_plus: %s", metrics.data.r_v_plus)
            logger.debug("metrics.r_ncp_primal: %s", metrics.data.r_ncp_primal)
            logger.debug("metrics.r_ncp_dual: %s", metrics.data.r_ncp_dual)
            logger.debug("metrics.r_ncp_compl: %s", metrics.data.r_ncp_compl)
            logger.debug("metrics.r_vi_natmap: %s\n", metrics.data.r_vi_natmap)

        # Extract the maximum unilateral penetration depth, max(0, -d).
        nc = test.contacts.model_active_contacts.numpy()[0]
        signed_distances = test.contacts.gapfunc.numpy()[:nc, 3]
        contact_residuals = np.maximum(0.0, -signed_distances)
        max_contact_penetration = np.max(contact_residuals, initial=0.0)
        max_contact_argmax = -1
        for cid, residual in enumerate(contact_residuals):
            if residual > 0.0 and residual >= max_contact_penetration:
                max_contact_argmax = cid

        # Check that all metrics are zero
        np.testing.assert_allclose(metrics.data.r_eom.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_kinematics.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_cts_joints.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_cts_limits.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_cts_contacts.numpy()[0], max_contact_penetration)
        np.testing.assert_allclose(metrics.data.r_ncp_primal.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_ncp_dual.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_ncp_compl.numpy()[0], 0.0)
        np.testing.assert_allclose(metrics.data.r_vi_natmap.numpy()[0], 0.0)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("metrics.r_eom_argmax: %s", metrics.data.r_eom_argmax)
            logger.debug("metrics.r_kinematics_argmax: %s", metrics.data.r_kinematics_argmax)
            logger.debug("metrics.r_cts_joints_argmax: %s", metrics.data.r_cts_joints_argmax)
            logger.debug("metrics.r_cts_limits_argmax: %s", metrics.data.r_cts_limits_argmax)
            logger.debug("metrics.r_cts_contacts_argmax: %s", metrics.data.r_cts_contacts_argmax)
            logger.debug("metrics.r_v_plus_argmax: %s", metrics.data.r_v_plus_argmax)
            logger.debug("metrics.r_ncp_primal_argmax: %s", metrics.data.r_ncp_primal_argmax)
            logger.debug("metrics.r_ncp_dual_argmax: %s", metrics.data.r_ncp_dual_argmax)
            logger.debug("metrics.r_ncp_compl_argmax: %s", metrics.data.r_ncp_compl_argmax)
            logger.debug("metrics.r_vi_natmap_argmax: %s\n", metrics.data.r_vi_natmap_argmax)

        # Check that all argmax indices are correct
        np.testing.assert_allclose(metrics.data.r_eom_argmax.numpy()[0], 0)  # only one body
        np.testing.assert_allclose(metrics.data.r_kinematics_argmax.numpy()[0], -1)  # no joints
        np.testing.assert_allclose(metrics.data.r_cts_joints_argmax.numpy()[0], -1)  # no joints
        np.testing.assert_allclose(metrics.data.r_cts_limits_argmax.numpy()[0], -1)  # no limits
        # NOTE: all contacts will have the same residual,
        # so the argmax will evaluate to the last constraint
        np.testing.assert_allclose(metrics.data.r_v_plus_argmax.numpy()[0], 11)
        np.testing.assert_allclose(metrics.data.r_cts_contacts_argmax.numpy()[0], max_contact_argmax)
        np.testing.assert_allclose(metrics.data.r_ncp_primal_argmax.numpy()[0], 3)
        np.testing.assert_allclose(metrics.data.r_ncp_dual_argmax.numpy()[0], 3)
        np.testing.assert_allclose(metrics.data.r_ncp_compl_argmax.numpy()[0], 3)
        np.testing.assert_allclose(metrics.data.r_vi_natmap_argmax.numpy()[0], 3)

    def test_03_evaluate_padmm_solution_box_on_plane(self):
        """
        Tests evaluating metrics on a solution computed with the Proximal-ADMM (PADMM) solver.
        """
        # Create the test problem
        test = TestSetup(
            builder_fn=build_box_on_plane,
            max_world_contacts=4,
            gravity=True,
            perturb=True,
            device=self.default_device,
        )

        # Create the PADMM solver
        solver = PADMMSolver(model=test.model, problem=test.problem, use_acceleration=False, collect_info=True)

        # Creating a default solver metrics evaluator from the test model
        metrics = SolutionMetrics(model=test.model)

        # Solve the test problem
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        integrate_euler_semi_implicit(model=test.model, data=test.data)

        # Compute the metrics on the trivial solution
        metrics.reset()
        metrics.evaluate(
            sigma=solver.data.state.sigma,
            lambdas=solver.data.solution.lambdas,
            v_plus=solver.data.solution.v_plus,
            model=test.model,
            data=test.data,
            state_p=test.state_p,
            problem=test.problem,
            jacobians=test.jacobians,
            limits=test.limits,
            contacts=test.contacts,
        )

        nl = test.limits.model_active_limits.numpy()[0] if test.limits.model_max_limits_host > 0 else 0
        nc = test.contacts.model_active_contacts.numpy()[0] if test.contacts.model_max_contacts_host > 0 else 0
        logger.debug("num active limits: %s", nl)
        logger.debug("num active contacts: %s\n", nc)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("metrics.r_eom: %s", metrics.data.r_eom)
            logger.debug("metrics.r_kinematics: %s", metrics.data.r_kinematics)
            logger.debug("metrics.r_cts_joints: %s", metrics.data.r_cts_joints)
            logger.debug("metrics.r_cts_limits: %s", metrics.data.r_cts_limits)
            logger.debug("metrics.r_cts_contacts: %s", metrics.data.r_cts_contacts)
            logger.debug("metrics.r_v_plus: %s", metrics.data.r_v_plus)
            logger.debug("metrics.r_ncp_primal: %s", metrics.data.r_ncp_primal)
            logger.debug("metrics.r_ncp_dual: %s", metrics.data.r_ncp_dual)
            logger.debug("metrics.r_ncp_compl: %s", metrics.data.r_ncp_compl)
            logger.debug("metrics.r_vi_natmap: %s\n", metrics.data.r_vi_natmap)

        # Extract the maximum unilateral penetration depth, max(0, -d).
        nc = test.contacts.model_active_contacts.numpy()[0]
        signed_distances = test.contacts.gapfunc.numpy()[:nc, 3]
        max_contact_penetration = np.max(np.maximum(0.0, -signed_distances), initial=0.0)

        # Check that all metrics are zero
        accuracy = 5  # number of decimal places for accuracy
        self.assertAlmostEqual(metrics.data.r_eom.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_kinematics.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_cts_joints.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_cts_limits.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_cts_contacts.numpy()[0], max_contact_penetration, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_ncp_primal.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_ncp_dual.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_ncp_compl.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_vi_natmap.numpy()[0], 0.0, places=accuracy)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("metrics.r_eom_argmax: %s", metrics.data.r_eom_argmax)
            logger.debug("metrics.r_kinematics_argmax: %s", metrics.data.r_kinematics_argmax)
            logger.debug("metrics.r_cts_joints_argmax: %s", metrics.data.r_cts_joints_argmax)
            logger.debug("metrics.r_cts_limits_argmax: %s", metrics.data.r_cts_limits_argmax)
            logger.debug("metrics.r_cts_contacts_argmax: %s", metrics.data.r_cts_contacts_argmax)
            logger.debug("metrics.r_v_plus_argmax: %s", metrics.data.r_v_plus_argmax)
            logger.debug("metrics.r_ncp_primal_argmax: %s", metrics.data.r_ncp_primal_argmax)
            logger.debug("metrics.r_ncp_dual_argmax: %s", metrics.data.r_ncp_dual_argmax)
            logger.debug("metrics.r_ncp_compl_argmax: %s", metrics.data.r_ncp_compl_argmax)
            logger.debug("metrics.r_vi_natmap_argmax: %s\n", metrics.data.r_vi_natmap_argmax)

    def test_04_evaluate_padmm_solution_boxes_hinged(self):
        """
        Tests evaluating metrics on a solution computed with the Proximal-ADMM (PADMM) solver.
        """
        # Create the test problem
        test = TestSetup(
            builder_fn=build_boxes_hinged,
            max_world_contacts=8,
            gravity=True,
            perturb=True,
            device=self.default_device,
        )

        # Create the PADMM solver
        solver = PADMMSolver(model=test.model, problem=test.problem, use_acceleration=False, collect_info=True)

        # Creating a default solver metrics evaluator from the test model
        metrics = SolutionMetrics(model=test.model)

        # Solve the test problem
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        integrate_euler_semi_implicit(model=test.model, data=test.data)

        # Compute the metrics on the trivial solution
        metrics.evaluate(
            sigma=solver.data.state.sigma,
            lambdas=solver.data.solution.lambdas,
            v_plus=solver.data.solution.v_plus,
            model=test.model,
            data=test.data,
            state_p=test.state_p,
            problem=test.problem,
            jacobians=test.jacobians,
            limits=test.limits,
            contacts=test.contacts,
        )

        nl = test.limits.model_active_limits.numpy()[0] if test.limits.model_max_limits_host > 0 else 0
        nc = test.contacts.model_active_contacts.numpy()[0] if test.contacts.model_max_contacts_host > 0 else 0
        logger.debug("num active limits: %s", nl)
        logger.debug("num active contacts: %s\n", nc)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("metrics.r_eom: %s", metrics.data.r_eom)
            logger.debug("metrics.r_kinematics: %s", metrics.data.r_kinematics)
            logger.debug("metrics.r_cts_joints: %s", metrics.data.r_cts_joints)
            logger.debug("metrics.r_cts_limits: %s", metrics.data.r_cts_limits)
            logger.debug("metrics.r_cts_contacts: %s", metrics.data.r_cts_contacts)
            logger.debug("metrics.r_v_plus: %s", metrics.data.r_v_plus)
            logger.debug("metrics.r_ncp_primal: %s", metrics.data.r_ncp_primal)
            logger.debug("metrics.r_ncp_dual: %s", metrics.data.r_ncp_dual)
            logger.debug("metrics.r_ncp_compl: %s", metrics.data.r_ncp_compl)
            logger.debug("metrics.r_vi_natmap: %s\n", metrics.data.r_vi_natmap)

        # Extract the maximum unilateral penetration depth, max(0, -d).
        signed_distances = test.contacts.gapfunc.numpy()[:nc, 3]
        max_contact_penetration = np.max(np.maximum(0.0, -signed_distances), initial=0.0)

        # Check that all metrics are zero
        accuracy = 5  # number of decimal places for accuracy
        self.assertAlmostEqual(metrics.data.r_eom.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_kinematics.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_cts_joints.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_cts_limits.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_cts_contacts.numpy()[0], max_contact_penetration, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_ncp_primal.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_ncp_dual.numpy()[0], 0.0, places=4)  # less accurate, but still correct
        self.assertAlmostEqual(metrics.data.r_ncp_compl.numpy()[0], 0.0, places=accuracy)
        self.assertAlmostEqual(metrics.data.r_vi_natmap.numpy()[0], 0.0, places=accuracy)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("metrics.r_eom_argmax: %s", metrics.data.r_eom_argmax)
            logger.debug("metrics.r_kinematics_argmax: %s", metrics.data.r_kinematics_argmax)
            logger.debug("metrics.r_cts_joints_argmax: %s", metrics.data.r_cts_joints_argmax)
            logger.debug("metrics.r_cts_limits_argmax: %s", metrics.data.r_cts_limits_argmax)
            logger.debug("metrics.r_cts_contacts_argmax: %s", metrics.data.r_cts_contacts_argmax)
            logger.debug("metrics.r_v_plus_argmax: %s", metrics.data.r_v_plus_argmax)
            logger.debug("metrics.r_ncp_primal_argmax: %s", metrics.data.r_ncp_primal_argmax)
            logger.debug("metrics.r_ncp_dual_argmax: %s", metrics.data.r_ncp_dual_argmax)
            logger.debug("metrics.r_ncp_compl_argmax: %s", metrics.data.r_ncp_compl_argmax)
            logger.debug("metrics.r_vi_natmap_argmax: %s\n", metrics.data.r_vi_natmap_argmax)

    def test_05_validate_metrics_boxes_hinged(self):
        """
        Compares metrics from `SolutionMetrics` with metrics computed by a
        reference routine using float64 numpy arrays, on a perturbed PADMM solution.
        """
        # Create the test problem
        test = TestSetup(
            builder_fn=build_boxes_hinged,
            max_world_contacts=8,
            gravity=True,
            perturb=True,
            device=self.default_device,
            sparse=False,
        )

        # Create the PADMM solver
        solver = PADMMSolver(model=test.model, problem=test.problem, use_acceleration=False, collect_info=True)

        # Creating a default solver metrics evaluator from the test model
        metrics = SolutionMetrics(model=test.model)

        # Solve the test problem
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        integrate_euler_semi_implicit(model=test.model, data=test.data)

        # Perturb solution to have non-trivial metrics
        rng = np.random.default_rng(seed=self.seed)

        def perturb_array(arr: wp.array[wp.float32]):
            arr_np = arr.numpy()
            arr_np += 0.1 * rng.standard_normal(arr_np.shape, dtype=np.float32)
            arr.assign(arr_np)

        perturb_array(solver.data.solution.lambdas)
        perturb_array(solver.data.solution.v_plus)

        # Compute the metrics on the solution
        metrics.evaluate(
            sigma=solver.data.state.sigma,
            lambdas=solver.data.solution.lambdas,
            v_plus=solver.data.solution.v_plus,
            model=test.model,
            data=test.data,
            state_p=test.state_p,
            problem=test.problem,
            jacobians=test.jacobians,
            limits=test.limits,
            contacts=test.contacts,
        )

        rtol = 1e-6
        atol = 1e-6

        # Compute numpy solution to metrics
        metrics_np = compute_metrics_numpy(test.problem, solver.data)
        if logger.isEnabledFor(logging.DEBUG):
            for key, value in metrics_np.items():
                logger.debug("%s: %s", key, value)
        np.testing.assert_allclose(metrics_np["r_v_plus"], metrics.data.r_v_plus.numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(metrics_np["f_ccp"], metrics.data.f_ccp.numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(metrics_np["f_ncp"], metrics.data.f_ncp.numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(metrics_np["r_ncp_p"], metrics.data.r_ncp_primal.numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(metrics_np["r_ncp_d"], metrics.data.r_ncp_dual.numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(metrics_np["r_ncp_c"], metrics.data.r_ncp_compl.numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(metrics_np["r_vi_natmap"], metrics.data.r_vi_natmap.numpy(), rtol=rtol, atol=atol)

        # Somewhat hacky way to check `v_aug` computed in the metrics kernel, stored in `buffer_v`,
        # and `s`, stored in `buffer_s`
        s = extract_problem_vector(test.problem.delassus, metrics._buffer_s.numpy(), True)
        v_aug = extract_problem_vector(test.problem.delassus, metrics._buffer_v.numpy(), True)
        for world_id in range(test.model.size.num_worlds):
            np.testing.assert_allclose(metrics_np["s"][world_id], s[world_id], rtol=rtol, atol=atol)
            np.testing.assert_allclose(metrics_np["v_aug"][world_id], v_aug[world_id], rtol=rtol, atol=atol)

    def test_06_compare_dense_sparse_boxes_hinged(self):
        """
        Compares metrics evaluated on dense and sparse problems on a perturbed
        PADMM solution.
        """
        # Create the test problem
        test = TestSetup(
            builder_fn=build_boxes_hinged,
            max_world_contacts=8,
            gravity=True,
            perturb=True,
            device=self.default_device,
            sparse=False,
        )

        # Create the PADMM solver
        solver = PADMMSolver(model=test.model, problem=test.problem, use_acceleration=False, collect_info=True)

        # Creating a default solver metrics evaluator from the test model
        metrics_dense = SolutionMetrics(model=test.model)
        metrics_sparse = SolutionMetrics(model=test.model)

        # Create sparse version of the Jacobians
        jacobians_sparse = SparseSystemJacobians(
            model=test.model,
            limits=test.limits,
            contacts=test.detector.contacts,
        )
        jacobians_sparse.build(
            model=test.model,
            data=test.data,
            limits=test.limits.data,
            contacts=test.detector.contacts.data,
        )

        # Create sparse version of the dual problem
        problem_sparse = DualProblem(
            model=test.model,
            data=test.data,
            limits=test.limits,
            contacts=test.contacts,
            jacobians=jacobians_sparse,
            sparse=True,
        )
        problem_sparse.build(
            model=test.model,
            data=test.data,
            jacobians=jacobians_sparse,
            limits=test.limits,
            contacts=test.detector.contacts,
        )

        # Solve the test problem
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        integrate_euler_semi_implicit(model=test.model, data=test.data)

        # Match the uniform regularization of the dense Delassus matrix after the solve
        solver._initialize()
        solver.data.state.rho_scale.fill_(1.0)
        solver._update_sparse_regularization(problem_sparse)
        problem_sparse.delassus.update()

        # Perturb problem to have non-trivial metrics
        rng = np.random.default_rng(seed=self.seed)

        def perturb_array(arr: wp.array[wp.float32]):
            arr_np = arr.numpy()
            arr_np += rng.standard_normal(arr_np.shape, dtype=np.float32)
            arr.assign(arr_np)

        perturb_array(solver.data.solution.lambdas)
        perturb_array(solver.data.solution.v_plus)

        # Compute the metrics on the solution
        metrics_dense.evaluate(
            sigma=solver.data.state.sigma,
            lambdas=solver.data.solution.lambdas,
            v_plus=solver.data.solution.v_plus,
            model=test.model,
            data=test.data,
            state_p=test.state_p,
            problem=test.problem,
            jacobians=test.jacobians,
            limits=test.limits,
            contacts=test.contacts,
        )
        metrics_sparse.evaluate(
            sigma=solver.data.state.sigma,
            lambdas=solver.data.solution.lambdas,
            v_plus=solver.data.solution.v_plus,
            model=test.model,
            data=test.data,
            state_p=test.state_p,
            problem=problem_sparse,
            jacobians=jacobians_sparse,
            limits=test.limits,
            contacts=test.contacts,
        )

        rtol = 1e-5
        atol = 1e-5

        # Compare Jacobians
        J_cts_dense_np = extract_cts_jacobians(
            model=test.model,
            limits=test.limits,
            contacts=test.contacts,
            jacobians=test.jacobians,
            only_active_cts=True,
        )
        J_cts_sparse_np = jacobians_sparse._J_cts.bsm.numpy()
        for J_cts_dense_np_i, J_cts_sparse_np_i in zip(J_cts_dense_np, J_cts_sparse_np, strict=True):
            np.testing.assert_allclose(J_cts_dense_np_i, J_cts_sparse_np_i, rtol=rtol, atol=atol)

        # Compare Delassus matrix
        D_dense_np = extract_delassus(delassus=test.problem.delassus, only_active_dims=True)
        D_sparse_np = extract_delassus(delassus=problem_sparse.delassus, only_active_dims=True)
        for D_dense_np_i, D_sparse_np_i in zip(D_dense_np, D_sparse_np, strict=True):
            np.testing.assert_allclose(D_dense_np_i, D_sparse_np_i, rtol=rtol, atol=atol)

        # Somewhat hacky way to check `v_aug` computed in the metrics kernel, stored in `buffer_v`
        np.testing.assert_allclose(
            metrics_dense._buffer_v.numpy(),
            metrics_sparse._buffer_v.numpy(),
            rtol=rtol,
            atol=atol,
        )
        # Somewhat hacky way to check `s` computed in the metrics kernel, stored in `buffer_s`
        np.testing.assert_allclose(
            metrics_dense._buffer_s.numpy(), metrics_sparse._buffer_s.numpy(), rtol=rtol, atol=atol
        )

        np.testing.assert_allclose(
            metrics_dense.data.f_ncp.numpy(), metrics_sparse.data.f_ncp.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.f_ccp.numpy(), metrics_sparse.data.f_ccp.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_v_plus.numpy(), metrics_sparse.data.r_v_plus.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_eom.numpy(), metrics_sparse.data.r_eom.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_kinematics.numpy(), metrics_sparse.data.r_kinematics.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_cts_joints.numpy(), metrics_sparse.data.r_cts_joints.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_cts_limits.numpy(), metrics_sparse.data.r_cts_limits.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_cts_contacts.numpy(), metrics_sparse.data.r_cts_contacts.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_ncp_primal.numpy(), metrics_sparse.data.r_ncp_primal.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_ncp_dual.numpy(), metrics_sparse.data.r_ncp_dual.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_ncp_compl.numpy(), metrics_sparse.data.r_ncp_compl.numpy(), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            metrics_dense.data.r_vi_natmap.numpy(), metrics_sparse.data.r_vi_natmap.numpy(), rtol=rtol, atol=atol
        )

    def test_07_contact_residual_positive_gaps(self):
        residual, argmax = self._evaluate_contact_residuals(
            [
                (0, 0, 0.0),
                (0, 1, 0.1),
                (1, 0, 0.2),
            ]
        )

        np.testing.assert_allclose(residual, [0.0, 0.0])
        np.testing.assert_array_equal(argmax, [-1, -1])

    def test_08_contact_residual_mixed_signed_distances(self):
        """Report the largest penetration per world."""
        residual, argmax = self._evaluate_contact_residuals(
            [
                (0, 0, 0.5),
                (0, 1, -0.1),
                (1, 0, -0.2),
                (1, 1, 0.3),
                (1, 2, -0.4),
            ]
        )

        np.testing.assert_allclose(residual, [0.1, 0.4])
        np.testing.assert_array_equal(argmax, [1, 2])

    def test_09_contact_residual_nan(self):
        """Propagate a NaN contact gap into the contact metric."""
        residual, argmax = self._evaluate_contact_residuals([(0, 0, np.nan), (1, 0, -0.2)])

        self.assertTrue(np.isnan(residual[0]))
        self.assertAlmostEqual(residual[1], 0.2)
        np.testing.assert_array_equal(argmax, [-1, 0])

    def test_09b_contact_residual_argmax_is_thread_order_independent(self):
        """Report the largest index among equal largest penetrations, and the index that matches the maximum."""
        count = 4096
        tied = [(0, cid, -0.1) for cid in range(count)]
        # The largest penetration sits first, where a late write of a smaller one could replace its index.
        single = [(1, cid, -0.5 if cid == 0 else -0.1) for cid in range(count)]
        for _ in range(5):
            residual, argmax = self._evaluate_contact_residuals(tied + single, max_world_contacts=count)
            np.testing.assert_allclose(residual, [0.1, 0.5])
            np.testing.assert_array_equal(argmax, [count - 1, 0])

    def test_10_joint_residual_nan(self):
        """Propagate a NaN joint residual into the joint constraint metric."""
        test = TestSetup(
            builder_fn=build_boxes_hinged,
            max_world_contacts=8,
            gravity=False,
            perturb=False,
            device=self.default_device,
        )
        test.build()
        metrics = SolutionMetrics(model=test.model)
        residuals = test.data.joints.r_j.numpy()
        joint_offset = test.model.joints.kinematic_cts_offset.numpy()[0]
        residuals[joint_offset] = np.nan
        test.data.joints.r_j.assign(residuals)
        metrics.reset()
        metrics._evaluate_constraint_violations_perf(test.model, test.data)
        self.assertTrue(np.isnan(metrics.data.r_cts_joints.numpy()[0]))

    def test_11_limit_residual_nan(self):
        """Propagate a NaN limit residual into the limit constraint metric."""
        test = TestSetup(
            builder_fn=build_unary_revolute_joint_test,
            max_world_contacts=1,
            gravity=False,
            perturb=False,
            device=self.default_device,
        )
        test.build()
        metrics = SolutionMetrics(model=test.model)
        residuals = test.limits.data.r_q.numpy()
        residuals[0] = np.nan
        wids = test.limits.data.wid.numpy()
        lids = test.limits.data.lid.numpy()
        dofs = test.limits.data.dof.numpy()
        wids[0] = 0
        lids[0] = 0
        dofs[0] = 0
        test.limits.data.model_active_limits.assign(np.array([1], dtype=np.int32))
        test.limits.data.r_q.assign(residuals)
        test.limits.data.wid.assign(wids)
        test.limits.data.lid.assign(lids)
        test.limits.data.dof.assign(dofs)
        metrics.reset()
        metrics._evaluate_constraint_violations_perf(test.model, test.data, limits=test.limits)
        self.assertTrue(np.isnan(metrics.data.r_cts_limits.numpy()[0]))

    def test_12_primal_residual_nan_dense_and_sparse(self):
        """Propagate a NaN body velocity into dense and sparse primal metrics."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                test = TestSetup(
                    builder_fn=build_boxes_hinged,
                    max_world_contacts=8,
                    gravity=False,
                    perturb=False,
                    device=self.default_device,
                    sparse=sparse,
                )
                test.build()
                metrics = SolutionMetrics(model=test.model)
                velocities = test.data.bodies.u_i.numpy()
                bid_follower = test.model.joints.bid_F.numpy()[0]
                velocities[bid_follower, 0] = np.nan
                test.data.bodies.u_i.assign(velocities)
                metrics.reset()
                metrics._evaluate_primal_problem_perf(test.model, test.data, test.state_p, test.jacobians)

                self.assertTrue(np.isnan(metrics.data.r_eom.numpy()[0]))
                self.assertTrue(np.isnan(metrics.data.r_kinematics.numpy()[0]))

    def test_13_free_joint_kinematics_residual_dense_and_sparse(self):
        """Leave kinematics metrics unset for a FREE joint."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                test = TestSetup(
                    builder_fn=build_free_joint_test,
                    max_world_contacts=1,
                    gravity=False,
                    perturb=False,
                    device=self.default_device,
                    sparse=sparse,
                )
                test.build()
                metrics = SolutionMetrics(model=test.model)

                metrics.reset()
                metrics._evaluate_primal_problem_perf(test.model, test.data, test.state_p, test.jacobians)

                np.testing.assert_array_equal(metrics.data.r_kinematics.numpy(), [0.0])
                np.testing.assert_array_equal(metrics.data.r_kinematics_argmax.numpy(), [-1])

    def test_14_dual_residual_nan_dense_and_sparse(self):
        """Propagate a NaN solution multiplier into dual analysis metrics."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                test = TestSetup(
                    builder_fn=build_box_on_plane,
                    max_world_contacts=4,
                    gravity=False,
                    perturb=False,
                    device=self.default_device,
                    sparse=sparse,
                )
                test.build()
                metrics = SolutionMetrics(model=test.model)
                with wp.ScopedDevice(test.model.device):
                    sigma = wp.zeros(test.model.size.num_worlds, dtype=wp.vec2f)
                    lambdas = wp.zeros(test.model.size.sum_of_max_total_cts, dtype=wp.float32)
                    v_plus = wp.zeros(test.model.size.sum_of_max_total_cts, dtype=wp.float32)
                lambda_values = lambdas.numpy()
                vio = test.problem.data.vio.numpy()[0]
                lambda_values[vio + test.problem.data.ccgo.numpy()[0]] = np.nan
                lambdas.assign(lambda_values)

                metrics.reset()
                metrics._evaluate_dual_problem_perf(sigma, lambdas, v_plus, test.problem)

                for metric_name in (
                    "r_v_plus",
                    "r_ncp_primal",
                    "r_ncp_dual",
                    "r_ncp_compl",
                    "r_vi_natmap",
                    "f_ncp",
                    "f_ccp",
                ):
                    self.assertTrue(
                        np.isnan(getattr(metrics.data, metric_name).numpy()[0]),
                        msg=f"{metric_name} did not propagate NaN",
                    )

    def test_15_dual_metric_input_nan(self):
        """Propagate NaN dual inputs through their affected analysis metrics."""
        for sparse in (False, True):
            for input_name in ("v_plus", "v_f", "mu"):
                with self.subTest(sparse=sparse, input_name=input_name):
                    test = TestSetup(
                        builder_fn=build_box_on_plane,
                        max_world_contacts=4,
                        gravity=False,
                        perturb=False,
                        device=self.default_device,
                        sparse=sparse,
                    )
                    test.build()
                    metrics = SolutionMetrics(model=test.model)
                    with wp.ScopedDevice(test.model.device):
                        sigma = wp.zeros(test.model.size.num_worlds, dtype=wp.vec2f)
                        lambdas = wp.zeros(test.model.size.sum_of_max_total_cts, dtype=wp.float32)
                        v_plus = wp.zeros(test.model.size.sum_of_max_total_cts, dtype=wp.float32)
                    vio = test.problem.data.vio.numpy()[0]
                    contact_offset = test.problem.data.ccgo.numpy()[0]

                    if input_name == "v_plus":
                        values = v_plus.numpy()
                        values[vio + contact_offset] = np.nan
                        v_plus.assign(values)
                    elif input_name == "v_f":
                        values = test.problem.data.v_f.numpy()
                        values[vio + contact_offset] = np.nan
                        test.problem.data.v_f.assign(values)
                    else:
                        values = test.problem.data.mu.numpy()
                        values[test.problem.data.cio.numpy()[0]] = np.nan
                        test.problem.data.mu.assign(values)

                    metrics.reset()
                    metrics._evaluate_dual_problem_perf(sigma, lambdas, v_plus, test.problem)
                    if input_name == "mu":
                        self.assertTrue(np.isfinite(metrics.data.r_v_plus.numpy()[0]))
                    else:
                        self.assertTrue(np.isnan(metrics.data.r_v_plus.numpy()[0]))

                    if input_name != "v_plus":
                        for metric_name in ("r_ncp_primal", "r_ncp_dual", "r_ncp_compl", "r_vi_natmap"):
                            self.assertTrue(
                                np.isnan(getattr(metrics.data, metric_name).numpy()[0]),
                                msg=f"{metric_name} did not propagate {input_name} NaN",
                            )

                    if input_name == "v_f":
                        for metric_name in ("f_ncp", "f_ccp"):
                            self.assertTrue(
                                np.isnan(getattr(metrics.data, metric_name).numpy()[0]),
                                msg=f"{metric_name} did not propagate v_f NaN",
                            )

    def test_16_metrics_reset_clears_nan(self):
        """Clear a reported NaN before evaluating a finite joint residual."""
        test = TestSetup(
            builder_fn=build_boxes_hinged,
            max_world_contacts=8,
            gravity=False,
            perturb=False,
            device=self.default_device,
        )
        test.build()
        metrics = SolutionMetrics(model=test.model)
        residuals = test.data.joints.r_j.numpy()
        residuals[test.model.joints.kinematic_cts_offset.numpy()[0]] = np.nan
        test.data.joints.r_j.assign(residuals)
        metrics.reset()
        metrics._evaluate_constraint_violations_perf(test.model, test.data)
        self.assertTrue(np.isnan(metrics.data.r_cts_joints.numpy()[0]))

        residuals.fill(0.0)
        test.data.joints.r_j.assign(residuals)
        metrics.reset()
        metrics._evaluate_constraint_violations_perf(test.model, test.data)
        self.assertTrue(np.isfinite(metrics.data.r_cts_joints.numpy()[0]))


###
# Test execution
###

if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # Run all tests
    unittest.main(verbosity=2)
