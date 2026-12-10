# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for `dynamics/wrenches.py`.
"""

import logging
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.kamino._src.core.data import DataKamino
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.dynamics.wrenches import (
    compute_constraint_body_wrenches_dense,
    compute_constraint_body_wrenches_sparse,
    compute_joint_dof_body_wrenches_dense,
    compute_joint_dof_body_wrenches_sparse,
)
from newton._src.solvers.kamino._src.geometry.contacts import ContactsKamino
from newton._src.solvers.kamino._src.kinematics.jacobians import DenseSystemJacobians, SparseSystemJacobians
from newton._src.solvers.kamino._src.kinematics.limits import LimitsKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.extract import (
    extract_active_constraint_vectors,
    extract_actuation_forces,
    extract_cts_jacobians,
    extract_dofs_jacobians,
)
from newton.tests.kamino.utils.make import (
    make_constraint_multiplier_arrays,
    make_containers,
    make_test_problem_fourbar,
    make_test_problem_heterogeneous,
    update_containers,
)
from newton.tests.unittest_utils import NewtonTestCase
from newton.tests.utils.testing import build_unary_revolute_joint_test

logger = logging.getLogger(__name__)

###
# Constants
###

test_jacobian_rtol = 1e-7
test_jacobian_atol = 1e-7

# TODO: FIX THIS: sparse-dense differences are larger than expected,
# likely due to the sparse implementation not fully matching the dense
test_wrench_rtol = 1e-4  # TODO: Should be 1e-6
test_wrench_atol = 1e-4  # TODO: Should be 1e-6


###
# Helper Functions
###


def compute_and_compare_dense_sparse_jacobian_wrenches(
    model: ModelKamino,
    data: DataKamino,
    limits: LimitsKamino,
    contacts: ContactsKamino,
):
    # Create the Jacobians container
    jacobians_dense = DenseSystemJacobians(model=model, limits=limits, contacts=contacts)
    jacobians_sparse = SparseSystemJacobians(model=model, limits=limits, contacts=contacts)
    wp.synchronize()

    # Build the system Jacobians
    jacobians_dense.build(model=model, data=data, limits=limits.data, contacts=contacts.data)
    jacobians_sparse.build(model=model, data=data, limits=limits.data, contacts=contacts.data)
    wp.synchronize()

    # Create arrays for the constraint multipliers and initialize them
    lambdas_start, lambdas = make_constraint_multiplier_arrays(model)
    lambdas.fill_(1.0)

    # Initialize the generalized joint actuation forces
    data.joints.tau_j.fill_(1.0)

    # Compute the wrenches using the dense Jacobians
    compute_joint_dof_body_wrenches_dense(
        model=model,
        data=data,
        jacobians=jacobians_dense,
        reset_to_zero=True,
    )
    compute_constraint_body_wrenches_dense(
        model=model,
        data=data,
        jacobians=jacobians_dense,
        lambdas_offsets=lambdas_start,
        lambdas_data=lambdas,
        limits=limits.data,
        contacts=contacts.data,
        reset_to_zero=True,
    )
    wp.synchronize()
    w_a_i_dense_np = data.bodies.w_a_i.numpy().copy()
    w_j_i_dense_np = data.bodies.w_j_i.numpy().copy()
    w_f_i_dense_np = data.bodies.w_f_i.numpy().copy()
    w_l_i_dense_np = data.bodies.w_l_i.numpy().copy()
    w_c_i_dense_np = data.bodies.w_c_i.numpy().copy()

    # Compute the wrenches using the sparse Jacobians
    compute_joint_dof_body_wrenches_sparse(
        model=model,
        data=data,
        jacobians=jacobians_sparse,
        reset_to_zero=True,
    )
    compute_constraint_body_wrenches_sparse(
        model=model,
        data=data,
        jacobians=jacobians_sparse,
        lambdas_offsets=lambdas_start,
        lambdas_data=lambdas,
        reset_to_zero=True,
    )
    wp.synchronize()
    w_a_i_sparse_np = data.bodies.w_a_i.numpy().copy()
    w_j_i_sparse_np = data.bodies.w_j_i.numpy().copy()
    w_f_i_sparse_np = data.bodies.w_f_i.numpy().copy()
    w_l_i_sparse_np = data.bodies.w_l_i.numpy().copy()
    w_c_i_sparse_np = data.bodies.w_c_i.numpy().copy()

    # Extract the number of bodies and constraints for each world
    num_bodies_np = model.info.num_bodies.numpy().astype(int).tolist()
    num_bilateral_joint_cts_np = model.info.num_joint_bilateral_cts.numpy().astype(int).tolist()
    num_friction_joint_cts_np = model.info.num_joint_friction_cts.numpy().astype(int).tolist()
    num_effort_joint_cts_np = model.info.num_joint_effort_cts.numpy().astype(int).tolist()
    num_limit_cts_np = data.info.num_limit_cts.numpy().astype(int).tolist()
    num_contact_cts_np = data.info.num_contact_cts.numpy().astype(int).tolist()
    num_total_cts_np = data.info.num_total_cts.numpy().astype(int).tolist()
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("num_bodies_np: %s", num_bodies_np)
        logger.debug("num_bilateral_joint_cts_np: %s", num_bilateral_joint_cts_np)
        logger.debug("num_friction_joint_cts_np: %s", num_friction_joint_cts_np)
        logger.debug("num_effort_joint_cts_np: %s", num_effort_joint_cts_np)
        logger.debug("num_limit_cts_np: %s", num_limit_cts_np)
        logger.debug("num_contact_cts_np: %s", num_contact_cts_np)
        logger.debug("num_total_cts_np: %s\n", num_total_cts_np)

    # Extract the Jacobians and constraint multipliers as lists of numpy arrays (i.e. per world)
    J_cts_dense = extract_cts_jacobians(model, limits, contacts, jacobians_dense, only_active_cts=True)
    J_dofs_dense = extract_dofs_jacobians(model, jacobians_dense)
    J_cts_sparse = jacobians_sparse._J_cts.bsm.numpy()
    J_dofs_sparse = jacobians_sparse._J_dofs.bsm.numpy()
    lambdas_np = extract_active_constraint_vectors(model, data, lambdas)
    tau_j_np = extract_actuation_forces(model, data)
    if logger.isEnabledFor(logging.DEBUG):
        for w in range(model.size.num_worlds):
            logger.debug("[world='%d']: J_cts_dense:\n%s", w, J_cts_dense[w])
            logger.debug("[world='%d']: J_cts_sparse:\n%s\n", w, J_cts_sparse[w])
            logger.debug("[world='%d']: lambdas_np:\n%s\n\n", w, lambdas_np[w])
            logger.debug("[world='%d']: J_dofs_dense:\n%s", w, J_dofs_dense[w])
            logger.debug("[world='%d']: J_dofs_sparse:\n%s\n", w, J_dofs_sparse[w])
            logger.debug("[world='%d']: tau_j_np:\n%s\n", w, tau_j_np[w])

    # Compute the wrenches manually using the extracted Jacobians and multipliers/forces for additional verification
    inv_dt_np = model.time.inv_dt.numpy().tolist()
    w_a_i_ref_np = [np.zeros((num_bodies_np[w], 6), dtype=np.float32) for w in range(model.size.num_worlds)]
    w_j_i_ref_np = [np.zeros((num_bodies_np[w], 6), dtype=np.float32) for w in range(model.size.num_worlds)]
    joint_wrench_magnitudes = []
    w_f_i_ref_np = [np.zeros((num_bodies_np[w], 6), dtype=np.float32) for w in range(model.size.num_worlds)]
    w_l_i_ref_np = [np.zeros((num_bodies_np[w], 6), dtype=np.float32) for w in range(model.size.num_worlds)]
    w_c_i_ref_np = [np.zeros((num_bodies_np[w], 6), dtype=np.float32) for w in range(model.size.num_worlds)]
    for w in range(model.size.num_worlds):
        joint_bilateral_cts_start_w = 0
        joint_bilateral_cts_end_w = num_bilateral_joint_cts_np[w]
        friction_cts_start_w = joint_bilateral_cts_end_w
        friction_cts_end_w = friction_cts_start_w + num_friction_joint_cts_np[w]
        effort_cts_start_w = friction_cts_end_w
        effort_cts_end_w = effort_cts_start_w + num_effort_joint_cts_np[w]
        limit_cts_start_w = effort_cts_end_w
        limit_cts_end_w = limit_cts_start_w + num_limit_cts_np[w]
        contact_cts_start_w = limit_cts_end_w
        contact_cts_end_w = contact_cts_start_w + num_contact_cts_np[w]
        J_cts_j = J_cts_dense[w][joint_bilateral_cts_start_w:joint_bilateral_cts_end_w, :]
        J_cts_f = J_cts_dense[w][friction_cts_start_w:friction_cts_end_w, :]
        J_cts_l = J_cts_dense[w][limit_cts_start_w:limit_cts_end_w, :]
        J_cts_c = J_cts_dense[w][contact_cts_start_w:contact_cts_end_w, :]
        lambdas_j = lambdas_np[w][joint_bilateral_cts_start_w:joint_bilateral_cts_end_w]
        lambdas_f = lambdas_np[w][friction_cts_start_w:friction_cts_end_w]
        lambdas_e = lambdas_np[w][effort_cts_start_w:effort_cts_end_w]
        lambdas_l = lambdas_np[w][limit_cts_start_w:limit_cts_end_w]
        lambdas_c = lambdas_np[w][contact_cts_start_w:contact_cts_end_w]
        w_a_i_ref_np[w][:, :] = (J_dofs_dense[w].T @ tau_j_np[w]).reshape(num_bodies_np[w], 6)
        if num_effort_joint_cts_np[w] > 0:
            J_cts_e = J_cts_dense[w][effort_cts_start_w:effort_cts_end_w, :]
            w_a_i_ref_np[w][:, :] += inv_dt_np[w] * (J_cts_e.T @ lambdas_e).reshape(num_bodies_np[w], 6)
        w_j_i_ref_np[w][:, :] = inv_dt_np[w] * (J_cts_j.T @ lambdas_j).reshape(num_bodies_np[w], 6)
        # Two float32 reductions of the same n products differ by at most about n * eps
        # times the sum of their magnitudes; two more roundings cover the inv_dt scaling.
        rows_per_component = np.count_nonzero(J_cts_j, axis=0) + 2
        joint_wrench_magnitudes.append(
            inv_dt_np[w] * (rows_per_component * (np.abs(J_cts_j).T @ np.abs(lambdas_j))).reshape(num_bodies_np[w], 6)
        )
        w_f_i_ref_np[w][:, :] = inv_dt_np[w] * (J_cts_f.T @ lambdas_f).reshape(num_bodies_np[w], 6)
        w_l_i_ref_np[w][:, :] = inv_dt_np[w] * (J_cts_l.T @ lambdas_l).reshape(num_bodies_np[w], 6)
        w_c_i_ref_np[w][:, :] = inv_dt_np[w] * (J_cts_c.T @ lambdas_c).reshape(num_bodies_np[w], 6)
    w_a_i_ref_np = wp.array(np.concatenate(w_a_i_ref_np, axis=0), device="cpu")
    w_j_i_ref_np = np.concatenate(w_j_i_ref_np, axis=0)
    # Dense, sparse and NumPy reductions can round differently when large contributions cancel.
    joint_wrench_roundoff = np.finfo(np.float32).eps * np.concatenate(joint_wrench_magnitudes, axis=0)
    w_f_i_ref_np = wp.array(np.concatenate(w_f_i_ref_np, axis=0), device="cpu")
    w_l_i_ref_np = wp.array(np.concatenate(w_l_i_ref_np, axis=0), device="cpu")
    w_c_i_ref_np = wp.array(np.concatenate(w_c_i_ref_np, axis=0), device="cpu")

    # Debug output
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("w_a_i_ref_np:\n%s", w_a_i_ref_np)
        logger.debug("w_a_i_dense_np:\n%s", w_a_i_dense_np)
        logger.debug("w_a_i_sparse_np:\n%s\n", w_a_i_sparse_np)
        logger.debug("w_j_i_ref_np:\n%s", w_j_i_ref_np)
        logger.debug("w_j_i_dense_np:\n%s", w_j_i_dense_np)
        logger.debug("w_j_i_sparse_np:\n%s\n", w_j_i_sparse_np)
        logger.debug("w_f_i_ref_np:\n%s", w_f_i_ref_np)
        logger.debug("w_f_i_dense_np:\n%s", w_f_i_dense_np)
        logger.debug("w_f_i_sparse_np:\n%s\n", w_f_i_sparse_np)
        logger.debug("w_l_i_ref_np:\n%s", w_l_i_ref_np)
        logger.debug("w_l_i_dense_np:\n%s", w_l_i_dense_np)
        logger.debug("w_l_i_sparse_np:\n%s\n", w_l_i_sparse_np)
        logger.debug("w_c_i_ref_np:\n%s", w_c_i_ref_np)
        logger.debug("w_c_i_dense_np:\n%s", w_c_i_dense_np)
        logger.debug("w_c_i_sparse_np:\n%s\n\n", w_c_i_sparse_np)

    # Check that the Jacobians computed using the dense and sparse implementations are close
    for w in range(model.size.num_worlds):
        np.testing.assert_allclose(J_cts_sparse[w], J_cts_dense[w], rtol=test_jacobian_rtol, atol=test_jacobian_atol)
        np.testing.assert_allclose(J_dofs_sparse[w], J_dofs_dense[w], rtol=test_jacobian_rtol, atol=test_jacobian_atol)

    # Check that the wrenches computed using the dense Jacobians match the reference wrenches
    np.testing.assert_allclose(w_a_i_dense_np, w_a_i_ref_np, rtol=test_wrench_rtol, atol=test_wrench_atol)
    np.testing.assert_array_less(
        np.abs(w_j_i_dense_np - w_j_i_ref_np),
        test_wrench_atol + test_wrench_rtol * np.abs(w_j_i_ref_np) + joint_wrench_roundoff,
    )
    np.testing.assert_allclose(w_f_i_dense_np, w_f_i_ref_np, rtol=test_wrench_rtol, atol=test_wrench_atol)
    np.testing.assert_allclose(w_l_i_dense_np, w_l_i_ref_np, rtol=test_wrench_rtol, atol=test_wrench_atol)
    np.testing.assert_allclose(w_c_i_dense_np, w_c_i_ref_np, rtol=test_wrench_rtol, atol=test_wrench_atol)

    # Check that the wrenches computed using the dense and sparse Jacobians are close
    np.testing.assert_allclose(w_a_i_sparse_np, w_a_i_dense_np, rtol=test_wrench_rtol, atol=test_wrench_atol)
    np.testing.assert_array_less(
        np.abs(w_j_i_sparse_np - w_j_i_dense_np),
        test_wrench_atol + test_wrench_rtol * np.abs(w_j_i_dense_np) + joint_wrench_roundoff,
    )
    np.testing.assert_allclose(w_f_i_sparse_np, w_f_i_dense_np, rtol=test_wrench_rtol, atol=test_wrench_atol)
    np.testing.assert_allclose(w_l_i_sparse_np, w_l_i_dense_np, rtol=test_wrench_rtol, atol=test_wrench_atol)
    np.testing.assert_allclose(w_c_i_sparse_np, w_c_i_dense_np, rtol=test_wrench_rtol, atol=test_wrench_atol)


###
# Tests
###


class TestDynamicsWrenches(NewtonTestCase):
    def setUp(self):
        # Configs
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True for verbose output

        setup_test_output(self, verbose=self.verbose)

    def test_01_compute_wrenches_for_single_fourbar_with_limits_and_contacts(self):
        # Construct the test problem
        model, data, _state, limits, contacts = make_test_problem_fourbar(
            device=self.default_device,
            max_world_contacts=12,
            num_worlds=1,
            with_limits=True,
            with_contacts=True,
            with_implicit_joints=False,
        )

        # Compute and compare the wrenches using the dense and sparse Jacobians
        compute_and_compare_dense_sparse_jacobian_wrenches(
            model=model,
            data=data,
            limits=limits,
            contacts=contacts,
        )

    def test_02_compute_wrenches_for_multiple_fourbars_with_limits_and_contacts(self):
        # Construct the test problem
        model, data, _state, limits, contacts = make_test_problem_fourbar(
            device=self.default_device,
            max_world_contacts=12,
            num_worlds=3,
            with_limits=True,
            with_contacts=True,
            with_implicit_joints=False,
        )

        # Compute and compare the wrenches using the dense and sparse Jacobians
        compute_and_compare_dense_sparse_jacobian_wrenches(
            model=model,
            data=data,
            limits=limits,
            contacts=contacts,
        )

    def test_03_compute_wrenches_heterogeneous_model_with_limits_and_contacts(self):
        # Construct the test problem
        model, data, _state, limits, contacts = make_test_problem_heterogeneous(
            device=self.default_device,
            max_world_contacts=12,
            with_limits=True,
            with_contacts=True,
            with_implicit_joints=False,
        )

        # Compute and compare the wrenches using the dense and sparse Jacobians
        compute_and_compare_dense_sparse_jacobian_wrenches(
            model=model,
            data=data,
            limits=limits,
            contacts=contacts,
        )

    def test_04_actuation_wrenches_skipped_for_dynamic_joints(self):
        # Check that actuation wrenches are routed through joint dynamics if present.

        for sparse in [False, True]:
            # Build model and containers
            builder = build_unary_revolute_joint_test(
                dynamic=True,
                implicit_pd=True,
                ground=False,
            )
            model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
            model, data, state, limits, _detector, jacobians = make_containers(model=model, sparse=sparse)
            self.assertGreater(int(model.joints.num_dynamic_cts.numpy().sum()), 0)
            update_containers(model, data, state, limits, detector=None, jacobians=jacobians)
            data.joints.tau_j.fill_(1.0)

            # Check that actuation body wrenches are zero
            if sparse:
                compute_joint_dof_body_wrenches_sparse(
                    model=model,
                    data=data,
                    jacobians=jacobians,
                    reset_to_zero=True,
                )
            else:
                compute_joint_dof_body_wrenches_dense(
                    model=model,
                    data=data,
                    jacobians=jacobians,
                    reset_to_zero=True,
                )
            w_a_i_np = data.bodies.w_a_i.numpy().copy()
            np.testing.assert_allclose(w_a_i_np, 0.0, atol=1e-6)


###
# Test execution
###

if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # Run all tests
    unittest.main(verbosity=2)
