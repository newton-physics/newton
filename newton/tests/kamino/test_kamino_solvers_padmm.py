# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Proximal-ADMM Solver."""

import itertools
import logging
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

import newton
from newton import ModelBuilder
from newton._src.sim import BodyFlags
from newton._src.solvers.coupled.model_view import ModelView
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.dynamics.dual import DualProblem
from newton._src.solvers.kamino._src.kinematics.constraints import unpack_constraint_solutions
from newton._src.solvers.kamino._src.linalg import (
    ConjugateResidualSolver,
    ConjugateResidualSolverFused,
    LDLBlockSparseSolver,
    LLTBlockedRCMSolver,
    LLTBlockedSolver,
    LLTSequentialSolver,
)
from newton._src.solvers.kamino._src.linalg.utils.matrix import SquareSymmetricMatrixProperties
from newton._src.solvers.kamino._src.linalg.utils.range import in_range_via_gaussian_elimination
from newton._src.solvers.kamino._src.solvers.common import check_uniform_redundancy_config
from newton._src.solvers.kamino._src.solvers.padmm import PADMMSolver, PADMMWarmStartMode
from newton._src.solvers.kamino._src.solvers.padmm.math import (
    project_to_coulomb_cone,
    project_to_coulomb_dual_cone,
)
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.extract import (
    extract_delassus,
    extract_info_vectors,
    extract_problem_vector,
)
from newton.tests.kamino.utils.make import make_containers, update_containers
from newton.tests.unittest_utils import NewtonTestCase
from newton.tests.utils import basics

logger = logging.getLogger(__name__)

###
# Helper functions
###


class TestSetup:
    def __init__(
        self,
        builder_fn,
        max_world_contacts: int = 32,
        perturb: bool = True,
        gravity: bool = True,
        device: wp.DeviceLike = None,
        sparse: bool = False,
        linear_solver=None,
        linear_solver_kwargs=None,
        **kwargs,
    ):
        # Cache the max contacts allocated for the test problem
        """Build a PADMM problem with the requested topology, device, and linear solver."""
        self.max_world_contacts = max_world_contacts

        # Construct the model description using model builders for different systems
        self.builder: ModelBuilder = builder_fn(**kwargs)

        # Set ad-hoc configurations
        if not gravity:
            for i in range(len(self.builder.world_gravity)):
                self.builder.world_gravity[i] = wp.vec3(0.0, 0.0, 0.0)
        if perturb:
            u_0 = wp.spatial_vectorf(10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for i in range(len(self.builder.body_qd)):
                self.builder.body_qd[i] = u_0

        # Create the model and containers from the builder
        model = ModelKamino.from_newton(self.builder.finalize(device=device))
        self.model, self.data, self.state, self.limits, self.detector, self.jacobians = make_containers(
            model=model, max_world_contacts=max_world_contacts, sparse=sparse
        )
        self.contacts = self.detector.contacts
        self.state_p = self.model.state()

        # Create the DualProblem to be solved
        self.problem = DualProblem(
            model=self.model,
            data=self.data,
            limits=self.limits,
            contacts=self.contacts,
            jacobians=self.jacobians,
            solver=linear_solver or (ConjugateResidualSolver if sparse else LLTBlockedSolver),
            solver_kwargs=linear_solver_kwargs,
            sparse=sparse,
        )

        # Update the sim data containers
        update_containers(
            model=self.model,
            data=self.data,
            state=self.state,
            limits=self.limits,
            detector=self.detector,
            jacobians=self.jacobians,
        )

    def build(self):
        # Build the dual problem
        self.problem.build(
            model=self.model,
            data=self.data,
            limits=self.limits,
            contacts=self.contacts,
            jacobians=self.jacobians,
        )

    def cache(self, solver: PADMMSolver):
        # Unpack the computed constraint multipliers to the respective joint-limit
        # and contact data for post-processing and optional solver warm-starting
        unpack_constraint_solutions(
            lambdas=solver.data.solution.lambdas,
            v_plus=solver.data.solution.v_plus,
            model=self.model,
            data=self.data,
            limits=self.limits,
            contacts=self.contacts,
        )


def print_dual_problem_summary(D: np.ndarray, v_f: np.ndarray, notes: str = ""):
    if not logger.isEnabledFor(logging.DEBUG):
        return
    D_props = SquareSymmetricMatrixProperties(D)
    v_f_is_in_range, *_ = in_range_via_gaussian_elimination(D, v_f)
    logger.debug("Delassus Properties %s:\n%s\n", notes, D_props)
    logger.debug("v_f is in range of D %s: %s\n", notes, v_f_is_in_range)


def check_padmm_solution(test: unittest.TestCase, model: ModelKamino, problem: DualProblem, solver: PADMMSolver):
    # Extract numpy arrays from the solver state and solution
    only_active_dims = True
    D_wp_np = extract_delassus(problem.delassus, only_active_dims=only_active_dims)
    v_f_wp_np = extract_problem_vector(problem.delassus, problem.data.v_f.numpy(), only_active_dims=only_active_dims)
    P_wp_np = extract_problem_vector(problem.delassus, problem.data.P.numpy(), only_active_dims=only_active_dims)
    v_plus_wp_np = extract_problem_vector(
        problem.delassus, solver.data.solution.v_plus.numpy(), only_active_dims=only_active_dims
    )
    lambdas_wp_np = extract_problem_vector(
        problem.delassus, solver.data.solution.lambdas.numpy(), only_active_dims=only_active_dims
    )
    x_wp_np = extract_problem_vector(problem.delassus, solver.data.state.x.numpy(), only_active_dims=only_active_dims)
    y_wp_np = extract_problem_vector(problem.delassus, solver.data.state.y.numpy(), only_active_dims=only_active_dims)

    # Check solution
    status = solver.data.status.numpy()
    for w in range(model.size.num_worlds):
        # Recover the original (preconditioned) Delassua matrix from the in-place regularized storage
        dtype = D_wp_np[w].dtype
        ncts = D_wp_np[w].shape[0]
        I_np = dtype.type(solver.config[0].eta + solver.config[0].rho_0) * np.eye(D_wp_np[w].shape[0], dtype=dtype)
        D = D_wp_np[w] - I_np

        # Recover original Delassus matrix and v_f from preconditioned versions
        D_true = np.diag(np.reciprocal(P_wp_np[w])) @ D @ np.diag(np.reciprocal(P_wp_np[w]))
        v_f_true = np.diag(np.reciprocal(P_wp_np[w])) @ v_f_wp_np[w]

        # Compute the true dual solution and error
        v_plus_true = np.matmul(D_true, lambdas_wp_np[w]) + v_f_true
        error_dual_abs_l2 = np.linalg.norm(v_plus_true - v_plus_wp_np[w]) / float(ncts)
        error_dual_abs_inf = np.linalg.norm(v_plus_true - v_plus_wp_np[w], ord=np.inf)

        # Extract solver status
        converged = bool(status[w]["converged"])
        iterations = status[w]["iterations"]
        r_p = status[w]["r_p"]
        r_d = status[w]["r_d"]

        # Optionally print relevant solver data
        if logger.isEnabledFor(logging.DEBUG):
            print_dual_problem_summary(D, v_f_wp_np[w], "(preconditioned)")
            print_dual_problem_summary(D_true, v_f_true)
            logger.debug(
                "\n---------"
                "\nconverged: %s"
                "\niterations: %s"
                "\n---------"
                "\nr_p: %s"
                "\nr_d: %s"
                "\n---------"
                "\nerror_dual_abs_l2: %s"
                "\nerror_dual_abs_inf: %s"
                "\n---------"
                "\nsolution: lambda: %s"
                "\nsolution: v_plus: %s"
                "\n---------\n",
                converged,
                iterations,
                r_p,
                r_d,
                error_dual_abs_l2,
                error_dual_abs_inf,
                lambdas_wp_np[w],
                v_plus_wp_np[w],
            )

        # Check results
        test.assertTrue(converged)
        test.assertLessEqual(iterations, solver.config[w].max_iterations)
        test.assertLessEqual(r_p, solver.config[w].primal_tolerance)
        test.assertLessEqual(r_d, solver.config[w].dual_tolerance)
        # Using expanded tolerance for true dual error due to potential numerical inaccuracies
        # between in-solver residual and true residual. The impulses come from the projected
        # iterate and the velocities from the unprojected one, which differ by the primal residual.
        primal_gap = np.max(np.abs(P_wp_np[w] * (x_wp_np[w] - y_wp_np[w])), initial=0.0)
        error_dual_tolerance = solver.config[w].dual_tolerance * 4.0 + np.linalg.norm(D_true, ord=np.inf) * primal_gap
        test.assertLessEqual(error_dual_abs_l2, error_dual_tolerance)
        test.assertLessEqual(error_dual_abs_inf, error_dual_tolerance)


def solve_apadmm_bilateral_reference(
    D: np.ndarray,
    v_f: np.ndarray,
    P: np.ndarray,
    config: PADMMSolver.Config,
) -> dict[str, Any]:
    """Solve a bilateral APADMM problem with a NumPy iteration reference.

    This mirrors the accelerated PADMM state transitions for one dense,
    preconditioned bilateral problem. The bilateral feasible set is all of
    :math:`R^n`, so the production solver's projection is the identity:
    ``y = x - z_hat / rho``. It consequently does not model unilateral limit
    or contact projection, De Saxce corrections, or complementarity residuals.

    The reference also omits production features that are irrelevant to this
    fixed-iteration regression: multiple worlds, sparse/iterative linear
    solves, adaptive penalty updates, and convergence-based early termination.
    It instead solves the fixed dense system with NumPy and executes exactly
    ``max_iterations`` iterations, recording the state-derived quantities
    exposed through ``PADMMInfo`` for comparison.
    """
    dtype = D.dtype
    eta = dtype.type(config.eta)
    rho = dtype.type(config.rho_0)
    restart_tolerance = dtype.type(config.restart_tolerance)
    a_0 = dtype.type(config.a_0)
    lhs = D + (eta + rho) * np.eye(D.shape[0], dtype=dtype)

    x = np.zeros_like(v_f)
    y = np.zeros_like(v_f)
    z = np.zeros_like(v_f)
    x_p = np.zeros_like(v_f)
    y_p = np.zeros_like(v_f)
    z_p = np.zeros_like(v_f)
    y_hat = np.zeros_like(v_f)
    z_hat = np.zeros_like(v_f)
    a_p = a_0
    r_a_p = dtype.type(np.finfo(dtype).max)
    restart = 0
    num_restarts = 0
    history = {
        "a": [],
        "norm_x": [],
        "norm_y": [],
        "norm_z": [],
        "r_dx": [],
        "r_dy": [],
        "r_dz": [],
        "r_comb": [],
        "r_comb_ratio": [],
        "num_restarts": [],
    }

    for _ in range(config.max_iterations):
        x_candidate = np.linalg.solve(lhs, -v_f + eta * x_p + rho * y_hat + z_hat)
        y_candidate = x_candidate - z_hat / rho
        z_candidate = z_hat + rho * (y_candidate - x_candidate)

        dx = P * (x_candidate - x_p)
        dy = P * (y_candidate - y_hat)
        dz = (z_candidate - z_hat) / P
        r_a = rho * np.dot(dy, dy) + np.dot(dz, dz) / rho

        if r_a < restart_tolerance * r_a_p:
            restart = 0
            a = dtype.type((1.0 + np.sqrt(1.0 + 4.0 * a_p * a_p)) / 2.0)
            factor = dtype.type((a_p - 1.0) / a)
            x = x_candidate
            y = y_candidate
            z = z_candidate
            y_hat = y + factor * (y - y_p)
            z_hat = z + factor * (z - z_p)
            x_p = x.copy()
            y_p = y.copy()
            z_p = z.copy()
        else:
            # A restart drops the momentum but keeps the current iterate.
            restart = 1
            num_restarts += 1
            r_a = r_a_p / restart_tolerance
            a = a_0
            y_hat = y_p.copy()
            z_hat = z_p.copy()
            x = x_candidate
            y = y_candidate
            z = z_candidate
            x_p = x.copy()
            y_p = y.copy()
            z_p = z.copy()

        a_p = a
        r_a_pp = r_a_p
        r_a_p = dtype.type(r_a)

        history["a"].append(a)
        history["norm_x"].append(np.linalg.norm(x))
        history["norm_y"].append(np.linalg.norm(y))
        history["norm_z"].append(np.linalg.norm(z))
        history["r_dx"].append(np.linalg.norm(dx))
        history["r_dy"].append(np.linalg.norm(dy))
        history["r_dz"].append(np.linalg.norm(dz))
        history["r_comb"].append(r_a)
        history["r_comb_ratio"].append(r_a / r_a_pp)
        history["num_restarts"].append(num_restarts)

    return {
        "x": x,
        "y": y,
        "z": z,
        "x_p": x_p,
        "y_p": y_p,
        "z_p": z_p,
        "y_hat": y_hat,
        "z_hat": z_hat,
        "restart": restart,
        "num_restarts": num_restarts,
        "history": {key: np.asarray(values, dtype=dtype) for key, values in history.items()},
    }


def save_solver_info(solver: PADMMSolver, path: str | None = None):
    # Attempt to import matplotlib for plotting
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return  # matplotlib is not available so we skip plotting

    solver_has_acceleration = solver._use_acceleration

    nw = solver.size.num_worlds
    status = solver.data.status.numpy()
    iterations = [status[w]["iterations"] for w in range(nw)]
    offsets_np = solver.data.info.offsets.numpy()
    num_rho_updates_np = extract_info_vectors(offsets_np, solver.data.info.num_rho_updates.numpy(), iterations)
    norm_s_np = extract_info_vectors(offsets_np, solver.data.info.norm_s.numpy(), iterations)
    norm_x_np = extract_info_vectors(offsets_np, solver.data.info.norm_x.numpy(), iterations)
    norm_y_np = extract_info_vectors(offsets_np, solver.data.info.norm_y.numpy(), iterations)
    norm_z_np = extract_info_vectors(offsets_np, solver.data.info.norm_z.numpy(), iterations)
    f_ccp_np = extract_info_vectors(offsets_np, solver.data.info.f_ccp.numpy(), iterations)
    f_ncp_np = extract_info_vectors(offsets_np, solver.data.info.f_ncp.numpy(), iterations)
    r_dx_np = extract_info_vectors(offsets_np, solver.data.info.r_dx.numpy(), iterations)
    r_dy_np = extract_info_vectors(offsets_np, solver.data.info.r_dy.numpy(), iterations)
    r_dz_np = extract_info_vectors(offsets_np, solver.data.info.r_dz.numpy(), iterations)
    r_primal_np = extract_info_vectors(offsets_np, solver.data.info.r_primal.numpy(), iterations)
    r_dual_np = extract_info_vectors(offsets_np, solver.data.info.r_dual.numpy(), iterations)
    r_pd_np = extract_info_vectors(offsets_np, solver.data.info.r_pd.numpy(), iterations)
    r_dp_np = extract_info_vectors(offsets_np, solver.data.info.r_dp.numpy(), iterations)
    r_ncp_primal_np = extract_info_vectors(offsets_np, solver.data.info.r_ncp_primal.numpy(), iterations)
    r_ncp_dual_np = extract_info_vectors(offsets_np, solver.data.info.r_ncp_dual.numpy(), iterations)
    r_ncp_compl_np = extract_info_vectors(offsets_np, solver.data.info.r_ncp_compl.numpy(), iterations)
    r_ncp_natmap_np = extract_info_vectors(offsets_np, solver.data.info.r_ncp_natmap.numpy(), iterations)

    if solver_has_acceleration:
        num_restarts_np = extract_info_vectors(offsets_np, solver.data.info.num_restarts.numpy(), iterations)
        a_np = extract_info_vectors(offsets_np, solver.data.info.a.numpy(), iterations)
        r_comb_np = extract_info_vectors(offsets_np, solver.data.info.r_comb.numpy(), iterations)
        r_comb_ratio_np = extract_info_vectors(offsets_np, solver.data.info.r_comb_ratio.numpy(), iterations)

    # Optional verbose output
    if logger.isEnabledFor(logging.DEBUG):
        for w in range(nw):
            logger.debug("[World %s] =======================================================================", w)
            logger.debug("solver.info.num_rho_updates: %s", num_rho_updates_np[w])
            logger.debug("solver.info.norm_s: %s", norm_s_np[w])
            logger.debug("solver.info.norm_x: %s", norm_x_np[w])
            logger.debug("solver.info.norm_y: %s", norm_y_np[w])
            logger.debug("solver.info.norm_z: %s", norm_z_np[w])
            logger.debug("solver.info.f_ccp: %s", f_ccp_np[w])
            logger.debug("solver.info.f_ncp: %s", f_ncp_np[w])
            logger.debug("solver.info.r_dx: %s", r_dx_np[w])
            logger.debug("solver.info.r_dy: %s", r_dy_np[w])
            logger.debug("solver.info.r_dz: %s", r_dz_np[w])
            logger.debug("solver.info.r_primal: %s", r_primal_np[w])
            logger.debug("solver.info.r_dual: %s", r_dual_np[w])
            logger.debug("solver.info.r_pd: %s", r_pd_np[w])
            logger.debug("solver.info.r_dp: %s", r_dp_np[w])
            logger.debug("solver.info.r_ncp_primal: %s", r_ncp_primal_np[w])
            logger.debug("solver.info.r_ncp_dual: %s", r_ncp_dual_np[w])
            logger.debug("solver.info.r_ncp_compl: %s", r_ncp_compl_np[w])
            logger.debug("solver.info.r_ncp_natmap: %s", r_ncp_natmap_np[w])
            if solver_has_acceleration:
                logger.debug("solver.info.num_restarts: %s", num_restarts_np[w])
                logger.debug("solver.info.a: %s", a_np[w])
                logger.debug("solver.info.r_comb: %s", r_comb_np[w])
                logger.debug("solver.info.r_comb_ratio: %s", r_comb_ratio_np[w])

    # List of (label, data) for plotting
    info_list = [
        ("num_rho_updates", num_rho_updates_np),
        ("norm_s", norm_s_np),
        ("norm_x", norm_x_np),
        ("norm_y", norm_y_np),
        ("norm_z", norm_z_np),
        ("f_ccp", f_ccp_np),
        ("f_ncp", f_ncp_np),
        ("r_dx", r_dx_np),
        ("r_dy", r_dy_np),
        ("r_dz", r_dz_np),
        ("r_primal", r_primal_np),
        ("r_dual", r_dual_np),
        ("r_pd", r_pd_np),
        ("r_dp", r_dp_np),
        ("r_ncp_primal", r_ncp_primal_np),
        ("r_ncp_dual", r_ncp_dual_np),
        ("r_ncp_compl", r_ncp_compl_np),
        ("r_ncp_natmap", r_ncp_natmap_np),
    ]
    if solver_has_acceleration:
        info_list.extend(
            [
                ("num_restarts", num_restarts_np),
                ("a", a_np),
                ("r_comb", r_comb_np),
                ("r_comb_ratio", r_comb_ratio_np),
            ]
        )

    # Plot all info as subplots: rows=info_list, cols=worlds
    n_rows = len(info_list)
    n_cols = nw
    _fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.5 * n_rows), squeeze=False)
    for row, (label, arr) in enumerate(info_list):
        for col in range(nw):
            ax = axes[row, col]
            ax.plot(arr[col], label=f"{label}")
            ax.set_xlabel("Iteration")
            ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"World {col}")
            if col == 0:
                ax.set_ylabel(label)
            else:
                ax.set_ylabel("")
            ax.grid(True)
    plt.tight_layout()
    if path is not None:
        plt.savefig(path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close()


###
# Tests
###


class TestPADMMSolver(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.verbose = test_context.verbose  # Set to True for detailed output

        setup_test_output(self, verbose=self.verbose)

        self.savefig = test_context.verbose  # Set to True to generate solver info plots
        self.default_device = wp.get_device(test_context.device)
        self.output_path = Path(__file__).parent / "output" / "test_solvers_padmm"

        # Create output directory if saving figures
        if self.savefig:
            self.output_path.mkdir(parents=True, exist_ok=True)

    def test_00_make_padmm_default(self):
        """
        Test creating a PADMMSolver with default initialization.
        """
        # Creating a default PADMMSolver without any model or config
        # should result in a solver without any memory allocation.
        solver = PADMMSolver()
        self.assertIsNone(solver._size)
        self.assertIsNone(solver._data)
        self.assertIsNone(solver._device)
        self.assertEqual(solver.config, [])

        # Requesting the solver data container when the
        # solver has not been finalized should raise an
        # error since no allocations have been made.
        self.assertRaises(RuntimeError, lambda: solver.data)

    def test_01_finalize_padmm_default(self):
        """
        Test creating a PADMMSolver with default initialization and then finalizing all memory allocations.
        """
        # Create a test setup
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Creating a default PADMMSolver without any model or config
        # should result in a solver without any memory allocation.
        solver = PADMMSolver()

        # Finalize the solver with a model and a problem, which is required
        self.assertRaises(ValueError, solver.finalize, test.model)
        solver.finalize(test.model, test.problem)

        # Check that the solver has been properly allocated
        self.assertIsNotNone(solver._size)
        self.assertIsNotNone(solver._data)
        self.assertIsNotNone(solver._device)
        self.assertEqual(len(solver.config), test.model.size.num_worlds)
        self.assertIs(solver._device, test.model.device)
        self.assertIs(solver.size, test.model.size)

    def test_02_padmm_solve(self):
        """
        Tests the Proximal-ADMM (PADMM) solver with default config on the reference problem.
        """
        for linear_solver, ordering in (
            (LLTBlockedSolver, None),
            (LDLBlockSparseSolver, "meca"),
            (LDLBlockSparseSolver, "rcm"),
        ):
            with self.subTest(linear_solver=linear_solver.__name__, ordering=ordering):
                # Create the test problem
                test = TestSetup(
                    builder_fn=basics.build_box_on_plane,
                    max_world_contacts=8,
                    device=self.default_device,
                    linear_solver=linear_solver,
                    linear_solver_kwargs={"ordering": ordering} if ordering else {},
                )
                if ordering:
                    self.assertEqual(test.problem.delassus.solver.ordering, ordering)

                # Define solver config
                # NOTE: These are all equal to their default values
                # but are defined here explicitly for the purposes
                # of experimentation and testing.
                config = PADMMSolver.Config()
                config.primal_tolerance = 1e-6
                config.dual_tolerance = 1e-6
                config.eta = 1e-5
                config.rho_0 = 1.0
                config.max_iterations = 200

                # Create the PADMM solver
                solver = PADMMSolver(
                    model=test.model,
                    problem=test.problem,
                    config=config,
                    warmstart=PADMMWarmStartMode.NONE,
                    use_acceleration=False,
                    collect_info=self.savefig,
                )

                # Solve the test problem
                test.build()
                solver.reset()
                solver.coldstart()
                solver.solve(problem=test.problem)
                # check_padmm_solution(self, test.model, test.problem, solver)

                # Extract solver info
                if self.savefig:
                    logger.info("Generating solver info plots...")
                    path = self.output_path / "test_02_padmm_solve.pdf"
                    save_solver_info(solver=solver, path=str(path))

                # Check solution
                check_padmm_solution(self, test.model, test.problem, solver)

    def test_03_padmm_solve_with_acceleration(self):
        """
        Tests the Accelerated Proximal-ADMM (APADMM) solver on the reference problem with Nesterov acceleration.
        """
        # Create the test problem
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Define solver config
        # NOTE: These are all equal to their default values
        # but are defined here explicitly for the purposes
        # of experimentation and testing.
        config = PADMMSolver.Config()
        config.primal_tolerance = 1e-6
        config.dual_tolerance = 1e-6
        config.restart_tolerance = 0.999
        config.eta = 1e-5
        config.rho_0 = 1.0
        config.max_iterations = 200

        # Create the PADMM solver
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.NONE,
            use_acceleration=True,
            collect_info=self.savefig,
        )

        # Solve the test problem
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        # check_padmm_solution(self, test.model, test.problem, solver)

        # Extract solver info
        if self.savefig:
            logger.info("Generating solver info plots...")
            path = self.output_path / "test_03_padmm_solve_with_acceleration.pdf"
            save_solver_info(solver=solver, path=str(path))

        # Check solution
        check_padmm_solution(self, test.model, test.problem, solver)

    def test_03b_padmm_solve_with_contact_primal_relative_tolerance(self):
        """
        Tests that the relative contact primal tolerance lets PADMM converge below the
        float32 floor of the absolute primal residual, with and without acceleration.
        """
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        for use_acceleration in (False, True):
            for relative_tolerance in (0.0, 3e-7):
                with self.subTest(use_acceleration=use_acceleration, relative_tolerance=relative_tolerance):
                    # Solve each configuration from a freshly assembled problem
                    test.build()

                    # Use an absolute primal tolerance below the float32 resolution of the contact impulses
                    config = PADMMSolver.Config()
                    config.primal_tolerance = 1e-12
                    config.dual_tolerance = 1e-5
                    config.contact_primal_relative_tolerance = relative_tolerance
                    config.max_iterations = 500
                    solver = PADMMSolver(
                        model=test.model,
                        problem=test.problem,
                        config=config,
                        warmstart=PADMMWarmStartMode.NONE,
                        use_acceleration=use_acceleration,
                    )
                    solver.reset()
                    solver.coldstart()
                    solver.solve(problem=test.problem)

                    # Only the relative tolerance accounts for the float32 floor of the contact rows
                    status = solver.data.status.numpy()[0]
                    self.assertEqual(bool(status["converged"]), relative_tolerance > 0.0, str(status))
                    if relative_tolerance > 0.0:
                        self.assertLess(int(status["iterations"]), config.max_iterations)

    def test_04_padmm_solve_with_internal_warmstart(self):
        """
        Tests the Proximal-ADMM (PADMM) solver on the reference problem with internal warmstarting.
        """
        # Create the test problem
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Define solver config
        # NOTE: These are all equal to their default values
        # but are defined here explicitly for the purposes
        # of experimentation and testing.
        config = PADMMSolver.Config()
        config.primal_tolerance = 1e-6
        config.dual_tolerance = 1e-6
        config.eta = 1e-5
        config.rho_0 = 1.0
        config.max_iterations = 200

        # Create the ADMM solver
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.INTERNAL,
            use_acceleration=False,
            collect_info=self.savefig,
        )

        # Initial cold-started solve
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Second solve with warm-starting from previous solution
        test.build()
        solver.warmstart(test.problem, test.model, test.data)
        expected_forces = solver.data.solution.lambdas.numpy() * config.warmstart_scale
        np.testing.assert_allclose(solver.data.state.x_p.numpy(), expected_forces)
        np.testing.assert_allclose(solver.data.state.y_p.numpy(), expected_forces)
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Extract solver info
        if self.savefig:
            logger.info("Generating solver info plots...")
            path = self.output_path / "test_04_padmm_solve_with_internal_warmstart.pdf"
            save_solver_info(solver=solver, path=str(path))

    def test_05_padmm_solve_with_container_warmstart(self):
        """
        Tests the Proximal-ADMM (PADMM) solver on the reference problem with container-based warmstarting.
        """
        # Create the test problem
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Define solver config
        # NOTE: These are all equal to their default values
        # but are defined here explicitly for the purposes
        # of experimentation and testing.
        config = PADMMSolver.Config()
        config.primal_tolerance = 1e-6
        config.dual_tolerance = 1e-6
        config.eta = 1e-5
        config.rho_0 = 1.0
        config.max_iterations = 200

        # Create the ADMM solver
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.CONTAINERS,
            use_acceleration=False,
            collect_info=self.savefig,
        )

        # Initial cold-started solve
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Second solve with warm-starting from previous solution
        test.cache(solver=solver)
        test.build()
        solver.warmstart(test.problem, test.model, test.data, test.limits, test.contacts)
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Extract solver info
        if self.savefig:
            logger.info("Generating solver info plots...")
            path = self.output_path / "test_05_padmm_solve_with_container_warmstart.pdf"
            save_solver_info(solver=solver, path=str(path))

    def test_06_padmm_solve_with_acceleration_and_internal_warmstart(self):
        """
        Tests the Proximal-ADMM (PADMM) solver on the reference problem with container-based warmstarting.
        """
        # Create the test problem
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Define solver config
        # NOTE: These are all equal to their default values
        # but are defined here explicitly for the purposes
        # of experimentation and testing.
        config = PADMMSolver.Config()
        config.primal_tolerance = 1e-5
        config.dual_tolerance = 1e-5
        config.restart_tolerance = 0.999
        config.eta = 1e-5
        config.rho_0 = 1.0
        config.max_iterations = 200

        # Create the ADMM solver
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.INTERNAL,
            use_acceleration=True,
            collect_info=self.savefig,
        )

        # Initial cold-started solve
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Second solve with warm-starting from previous solution
        test.build()
        solver.warmstart(test.problem, test.model, test.data)
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Extract solver info
        if self.savefig:
            logger.info("Generating solver info plots...")
            path = self.output_path / "test_06_padmm_solve_with_acceleration_and_internal_warmstart.pdf"
            save_solver_info(solver=solver, path=str(path))

    def test_07_padmm_solve_with_acceleration_and_container_warmstart(self):
        """
        Tests the Proximal-ADMM (PADMM) solver on the reference problem with container-based warmstarting.
        """
        # Create the test problem
        test = TestSetup(builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device)

        # Define solver config
        # NOTE: These are all equal to their default values
        # but are defined here explicitly for the purposes
        # of experimentation and testing.
        config = PADMMSolver.Config()
        config.primal_tolerance = 1e-5
        config.dual_tolerance = 1e-5
        config.restart_tolerance = 0.999
        config.eta = 1e-5
        config.rho_0 = 1.0
        config.max_iterations = 200

        # Create the ADMM solver
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.CONTAINERS,
            use_acceleration=True,
            collect_info=self.savefig,
        )

        # Initial cold-started solve
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Second solve with warm-starting from previous solution
        test.cache(solver=solver)
        test.build()
        solver.warmstart(test.problem, test.model, test.data, test.limits, test.contacts)
        solver.solve(problem=test.problem)
        check_padmm_solution(self, test.model, test.problem, solver)

        # Extract solver info
        if self.savefig:
            logger.info("Generating solver info plots...")
            path = self.output_path / "test_07_padmm_solve_with_acceleration_and_container_warmstart.pdf"
            save_solver_info(solver=solver, path=str(path))

    def test_08_padmm_solve_single_contact(self):
        """
        Tests the Proximal-ADMM (PADMM) solver with default config on the sphere-on-plane problem
        (no constraints and limits) with a single contact.
        """
        # Create the test problem
        test = TestSetup(builder_fn=basics.build_sphere_on_plane, max_world_contacts=1, device=self.default_device)

        # Create the PADMM solver
        solver = PADMMSolver(model=test.model, problem=test.problem, collect_info=self.savefig)

        # Solve the test problem
        test.build()
        solver.reset()
        solver.coldstart()
        solver.solve(problem=test.problem)

        # Extract solver info
        if self.savefig and solver.data.info is not None:
            logger.info("Generating solver info plots...")
            path = self.output_path / "test_08_padmm_solve.pdf"
            save_solver_info(solver=solver, path=str(path))

        # Check solution
        check_padmm_solution(self, test.model, test.problem, solver)

    def test_08a_padmm_collect_info_matches_solution(self):
        """Record consistent diagnostics for dense and sparse PADMM problems."""
        info_vectors = {}
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                test = TestSetup(
                    builder_fn=basics.build_box_on_plane,
                    device=self.default_device,
                    sparse=sparse,
                )
                solver = PADMMSolver(
                    model=test.model,
                    problem=test.problem,
                    config=PADMMSolver.Config(
                        primal_tolerance=1.0e3,
                        dual_tolerance=1.0e3,
                        max_iterations=8,
                    ),
                    warmstart=PADMMWarmStartMode.NONE,
                    use_acceleration=False,
                    use_graph_conditionals=False,
                    collect_info=True,
                )

                test.build()
                solver.reset()
                solver.coldstart()
                solver.solve(problem=test.problem)

                info = solver.data.info
                status = solver.data.status
                solution = solver.data.solution
                iterations = int(status.numpy()[0]["iterations"])

                # History was written
                self.assertTrue((info.norm_x.numpy()[:iterations] != 0.0).all())
                np.testing.assert_array_equal(info.norm_x.numpy()[iterations:], 0.0)

                # Solution is consistent with info
                np.testing.assert_allclose(info.lambdas.numpy(), solution.lambdas.numpy())
                np.testing.assert_allclose(info.v_aug.numpy(), info.v_plus.numpy() + info.s.numpy())

                # Store info for dense-sparse comparison
                info_vectors[sparse] = (info.v_plus.numpy(), info.v_aug.numpy(), info.s.numpy())

        # Dense and sparse solves/reductions accumulate float32 roundoff
        # differently. Allow absolute error in near-zero components of these
        # O(10) velocities, which can shift with one-ULP changes in model inputs.
        # Keep the tighter bound for the correction s.
        for dense_values, sparse_values, atol in zip(
            info_vectors[False], info_vectors[True], (1e-5, 1e-5, 1e-6), strict=True
        ):
            np.testing.assert_allclose(dense_values, sparse_values, rtol=1e-5, atol=atol)

    def test_09_apadmm_restart_matches_bilateral_reference(self):
        """Match a NumPy reference across an APADMM solve whose final iteration restarts.

        The restart tolerance is tight enough to reject every step, so this pins the
        combined-residual formula, the restart bookkeeping, and the rule that a restart
        rewinds only the extrapolation while keeping the current iterate.
        """
        for linear_solver, ordering in (
            (LLTBlockedSolver, None),
            (LDLBlockSparseSolver, "meca"),
            (LDLBlockSparseSolver, "rcm"),
        ):
            with self.subTest(linear_solver=linear_solver.__name__, ordering=ordering):
                self._check_apadmm_restart_reference(linear_solver, ordering)

    def _check_apadmm_restart_reference(self, linear_solver, ordering):
        """Compare accelerated PADMM restart state against the reference with the selected factorization."""
        test = TestSetup(
            builder_fn=basics.build_box_pendulum,
            max_world_contacts=1,
            device=self.default_device,
            ground=False,
            linear_solver=linear_solver,
            linear_solver_kwargs={"ordering": ordering} if ordering else {},
        )
        if ordering:
            self.assertEqual(test.problem.delassus.solver.ordering, ordering)
        config = PADMMSolver.Config(
            primal_tolerance=0.0,
            dual_tolerance=0.0,
            restart_tolerance=1.0e-6,
            max_iterations=6,
            unpenalized_bilateral_rows=False,
        )

        test.build()
        D = extract_delassus(test.problem.delassus, only_active_dims=True)[0]
        v_f = extract_problem_vector(
            test.problem.delassus,
            test.problem.data.v_f.numpy(),
            only_active_dims=True,
        )[0]
        P = extract_problem_vector(
            test.problem.delassus,
            test.problem.data.P.numpy(),
            only_active_dims=True,
        )[0]
        reference = solve_apadmm_bilateral_reference(D, v_f, P, config)

        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.NONE,
            use_acceleration=True,
            use_graph_conditionals=False,
            collect_info=True,
        )
        solver.coldstart()
        solver.solve(problem=test.problem)

        status = solver.data.status.numpy()[0]
        self.assertEqual(int(status["restart"]), reference["restart"])
        self.assertEqual(int(status["num_restarts"]), reference["num_restarts"])

        # The tight restart tolerance makes the solve alternate between accepted and
        # restarted steps, so both writeback branches run and the run ends on a restart.
        self.assertEqual(reference["restart"], 1)
        self.assertEqual(reference["num_restarts"], 3)

        iterations = int(status["iterations"])
        reference_history = reference["history"]
        solver_history = {
            "a": solver.data.info.a.numpy()[:iterations],
            "norm_x": solver.data.info.norm_x.numpy()[:iterations],
            "norm_y": solver.data.info.norm_y.numpy()[:iterations],
            "norm_z": solver.data.info.norm_z.numpy()[:iterations],
            "r_dx": solver.data.info.r_dx.numpy()[:iterations],
            "r_dy": solver.data.info.r_dy.numpy()[:iterations],
            "r_dz": solver.data.info.r_dz.numpy()[:iterations],
            "r_comb": solver.data.info.r_comb.numpy()[:iterations],
            "r_comb_ratio": solver.data.info.r_comb_ratio.numpy()[:iterations],
            "num_restarts": solver.data.info.num_restarts.numpy()[:iterations],
        }
        for name, values in solver_history.items():
            # Subtracting nearly identical float32 iterates exposes a few ulps
            # of backend-dependent solve roundoff in the tiny x increment.
            atol = 3e-6 if name == "r_dx" else 1e-6
            np.testing.assert_allclose(values, reference_history[name], rtol=1e-5, atol=atol, err_msg=name)

        ncts = D.shape[0]
        np.testing.assert_allclose(solver.data.state.x_p.numpy()[:ncts], reference["x_p"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(solver.data.state.y_p.numpy()[:ncts], reference["y_p"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(solver.data.state.z_p.numpy()[:ncts], reference["z_p"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(solver.data.state.y_hat.numpy()[:ncts], reference["y_hat"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(solver.data.state.z_hat.numpy()[:ncts], reference["z_hat"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            solver.data.solution.lambdas.numpy()[:ncts],
            P * reference["y"],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            solver.data.solution.v_plus.numpy()[:ncts],
            reference["z"] / P,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_10_apadmm_converged_iteration_does_not_restart(self):
        """Suppress the acceleration restart on the iteration that converges.

        The restart tolerance is tight enough that every iteration past the first fails the
        combined-residual test, while the convergence tolerances are loose enough that the
        solve converges on that same iteration. The restart must then be suppressed, so that
        a solve reported as converged never also reports a restart it never acted on.
        """
        test = TestSetup(
            builder_fn=basics.build_box_pendulum,
            max_world_contacts=1,
            device=self.default_device,
            ground=False,
        )
        config = PADMMSolver.Config(
            primal_tolerance=1.0e3,
            dual_tolerance=1.0e3,
            restart_tolerance=1.0e-6,
            max_iterations=8,
        )

        test.build()
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.NONE,
            use_acceleration=True,
            use_graph_conditionals=False,
        )
        solver.coldstart()
        solver.solve(problem=test.problem)

        status = solver.data.status.numpy()[0]
        self.assertEqual(int(status["converged"]), 1)
        # Convergence is gated on having completed more than one iteration.
        self.assertEqual(int(status["iterations"]), 2)
        self.assertEqual(int(status["restart"]), 0)
        self.assertEqual(int(status["num_restarts"]), 0)

    def test_11_padmm_honors_per_world_iteration_budgets(self):
        """Give each world exactly its own iteration budget when the budgets differ.

        A world that exhausts its budget must stop advancing rather than keep stepping on
        the shared loop, and must release the shared completion counter only once, so that
        a world with a larger budget is not terminated early alongside it.
        """
        budgets = [3, 8]
        modes = [False, True] if self.default_device.is_cuda else [False]

        for use_acceleration, use_graph_conditionals in itertools.product((False, True), modes):
            with self.subTest(use_acceleration=use_acceleration, use_graph_conditionals=use_graph_conditionals):

                def builder_fn():
                    builder = ModelBuilder()
                    builder.replicate(basics.build_box_pendulum(ground=False), copy_count=len(budgets))
                    return builder

                test = TestSetup(
                    builder_fn=builder_fn,
                    max_world_contacts=1,
                    device=self.default_device,
                )
                configs = [
                    PADMMSolver.Config(
                        primal_tolerance=0.0,
                        dual_tolerance=0.0,
                        max_iterations=budget,
                        unpenalized_bilateral_rows=False,
                    )
                    for budget in budgets
                ]

                test.build()
                solver = PADMMSolver(
                    model=test.model,
                    problem=test.problem,
                    config=configs,
                    warmstart=PADMMWarmStartMode.NONE,
                    use_acceleration=use_acceleration,
                    use_graph_conditionals=use_graph_conditionals,
                )
                solver.coldstart()
                solver.solve(problem=test.problem)

                status = solver.data.status.numpy()
                self.assertEqual([int(status[w][1]) for w in range(len(budgets))], budgets)

    def test_11b_padmm_stops_linear_solves_of_converged_worlds(self):
        """Run the direct linear solves of a world until it converges, while the other worlds continue."""
        budget = 40  # the unrolled loop runs past the convergence of both worlds

        def builder_fn():
            builder = ModelBuilder()
            builder.replicate(basics.build_box_pendulum(ground=False), copy_count=2)
            return builder

        for use_acceleration in (False, True):
            with self.subTest(use_acceleration=use_acceleration):
                test = TestSetup(builder_fn=builder_fn, max_world_contacts=1, device=self.default_device)
                test.build()
                # The first world converges before the second one
                options = {"max_iterations": budget, "unpenalized_bilateral_rows": False}
                configs = [PADMMSolver.Config(primal_tolerance=t, dual_tolerance=t, **options) for t in (1e-3, 0.0)]
                solver = PADMMSolver(
                    model=test.model,
                    problem=test.problem,
                    config=configs,
                    use_acceleration=use_acceleration,
                    use_graph_conditionals=False,
                )

                # Count the linear solves that each world takes part in
                linear_solver = test.problem.delassus.solver
                solves = np.zeros(2, dtype=np.int64)

                def counting_solve(b, x, active_dim, solve=linear_solver.solve, solves=solves):
                    solves[:] += active_dim.numpy() > 0
                    solve(b=b, x=x, active_dim=active_dim)

                linear_solver.solve = counting_solve
                solver.coldstart()
                solver.solve(problem=test.problem)

                iterations = solver.data.status.numpy()["iterations"].tolist()
                self.assertLess(iterations[0], iterations[1])
                self.assertLess(iterations[1], budget)
                self.assertEqual(solves.tolist(), iterations)

    def assert_coulomb_cone_projection(self, cone: str, case: str, mu: float, x: list[float], expected: list[float]):
        """Assert one primal or dual Coulomb cone projection."""
        is_primal = cone == "primal"

        @wp.kernel(module="unique")
        def project(x: wp.array[wp.vec3f], mu: wp.array[wp.float32], y: wp.array[wp.vec3f]):
            if wp.static(is_primal):
                y[0] = project_to_coulomb_cone(x[0], mu[0])
            else:
                y[0] = project_to_coulomb_dual_cone(x[0], mu[0])

        x_arg = wp.array(np.array([x], dtype=np.float32), dtype=wp.vec3f, device=self.default_device)
        mu_arg = wp.array(np.array([mu], dtype=np.float32), dtype=wp.float32, device=self.default_device)
        y = wp.zeros(1, dtype=wp.vec3f, device=self.default_device)
        wp.launch(kernel=project, dim=1, inputs=[x_arg, mu_arg], outputs=[y], device=self.default_device)
        with self.subTest(mu=mu, cone=cone, case=case):
            np.testing.assert_allclose(y.numpy()[0], expected, rtol=1.0e-6, atol=1.0e-6)

    def test_12_coulomb_cone_projections_handle_zero_friction(self):
        """Handle the ray and half-space projections at zero friction."""
        mu = 0.0

        cone = "primal"
        self.assert_coulomb_cone_projection(cone, "positive ray", mu, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
        self.assert_coulomb_cone_projection(cone, "polar", mu, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0])
        self.assert_coulomb_cone_projection(cone, "projection", mu, [1.0, 0.0, 1.0], [0.0, 0.0, 1.0])

        cone = "dual"
        self.assert_coulomb_cone_projection(cone, "pos. half-space", mu, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
        self.assert_coulomb_cone_projection(cone, "polar", mu, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0])
        self.assert_coulomb_cone_projection(cone, "projection", mu, [1.0, 0.0, -1.0], [1.0, 0.0, 0.0])

    def test_13_coulomb_cone_projections_handle_all_branches(self):
        """Handle interior, polar, and general projections at positive friction."""
        for mu in (1.0e-6, 1.0, 1e6):
            den = 1.0 + mu * mu

            cone = "primal"
            self.assert_coulomb_cone_projection(cone, "interior", mu, [0.5 * mu, 0.0, 1.0], [0.5 * mu, 0.0, 1.0])
            self.assert_coulomb_cone_projection(cone, "polar", mu, [1.0, 0.0, -2.0 * mu], [0.0, 0.0, 0.0])
            self.assert_coulomb_cone_projection(cone, "projection", mu, [1.0, 0.0, 0.0], [mu * mu / den, 0.0, mu / den])

            cone = "dual"
            self.assert_coulomb_cone_projection(cone, "interior", mu, [1.0, 0.0, 2.0 * mu], [1.0, 0.0, 2.0 * mu])
            self.assert_coulomb_cone_projection(cone, "polar", mu, [1.0, 0.0, -2.0 / mu], [0.0, 0.0, 0.0])
            self.assert_coulomb_cone_projection(cone, "projection", mu, [1.0, 0.0, 0.0], [1.0 / den, 0.0, mu / den])


def make_redundant_fourbar(device: wp.DeviceLike, sparse: bool, linear_solver: type | None = None) -> TestSetup:
    """Creates a fixed-base four-bar linkage, whose closed loop makes the bilateral constraints redundant."""
    return TestSetup(
        builder_fn=basics.build_boxes_fourbar,
        max_world_contacts=8,
        device=device,
        sparse=sparse,
        linear_solver=linear_solver,
        fixedbase=True,
        limits=False,
        ground=False,
    )


def fourbar_dual_tolerance(sparse: bool) -> float:
    """Returns the dual tolerance that the PADMM solves of the four-bar linkage reliably reach."""
    # NOTE: The float32 iterative linear solves of the sparse problems, warm-started from the previous
    # iterate, change the Delassus product by up to about 1e-5 between iterations
    return 1e-5 if sparse else 1e-6


def delassus_null_bases(problem: DualProblem, rel_tol: float = 1e-6) -> list[np.ndarray]:
    """Returns orthonormal bases of the numerical null spaces of the per-world (preconditioned) Delassus matrices."""
    bases = []
    for D in extract_delassus(problem.delassus, only_active_dims=True):
        eigvals, eigvecs = np.linalg.eigh(D.astype(np.float64))
        bases.append(eigvecs[:, eigvals < rel_tol * eigvals.max()])
    return bases


def add_null_components(
    problem: DualProblem, vector: wp.array[wp.float32], bases: list[np.ndarray], scale: float
) -> np.ndarray:
    """Adds null-space components of norm ``scale`` to each world block of ``vector`` and returns the result."""
    rng = np.random.default_rng(0)
    vector_np = vector.numpy()
    vio = problem.data.vio.numpy()
    for w, basis in enumerate(bases):
        coeffs = rng.standard_normal(basis.shape[1])
        vector_np[vio[w] : vio[w] + basis.shape[0]] += scale * basis @ (coeffs / np.linalg.norm(coeffs))
    vector.assign(vector_np)
    return vector_np


class TestPADMMNullspaceRobustness(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

        setup_test_output(self)

        # Test the handling of redundant constraints with iterative linear solvers too
        patcher = unittest.mock.patch.object(PADMMSolver, "_redundancy_handling_with_iterative_solvers", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_00_delassus_dual_residual(self):
        """
        Check that the Delassus-weighted dual residual matches `P^{-1} D (x - x_p)` between consecutive iterates,
        with zeros on the dropped redundant rows.
        """
        builders = {
            "fourbar": lambda sparse: make_redundant_fourbar(self.default_device, sparse),
            "box_on_plane": lambda sparse: TestSetup(
                builder_fn=basics.build_box_on_plane, max_world_contacts=8, device=self.default_device, sparse=sparse
            ),
        }
        # NOTE: The unpenalized four-bar converges in three iterations, so only its first change of iterates is
        # compared, and only with the deterministic dense solves
        cases = [
            (name, sparse, use_acceleration, penalty, unpenalized, False, 2 if unpenalized else 5)
            for name in builders
            for sparse in (False, True)
            for use_acceleration in (False, True)
            for penalty in ("fixed", "balanced")
            for unpenalized in ((False, True) if name == "fourbar" and not sparse else (False,))
        ]

        # Drop the redundant rows, which the residual excludes, and whose product would otherwise dominate the
        # maximum after several accelerated iterations
        cases += [("fourbar", sparse, False, "fixed", False, True, 5) for sparse in (False, True)]
        cases += [("fourbar", False, True, "fixed", False, True, 30)]

        setups = {}
        for name, sparse, use_acceleration, penalty, unpenalized, detect, num_iterations in cases:
            # Build each model once, with the bare Delassus matrices that the solves regularize
            if (name, sparse) not in setups:
                test = builders[name](sparse)
                test.build()
                D = [D.astype(np.float64) for D in extract_delassus(test.problem.delassus, only_active_dims=True)]
                P = extract_problem_vector(test.problem.delassus, test.problem.data.P.numpy(), only_active_dims=True)
                setups[name, sparse] = (test, D, P, delassus_null_bases(test.problem))
            test, D, P, bases = setups[name, sparse]
            with self.subTest(
                model=name,
                sparse=sparse,
                use_acceleration=use_acceleration,
                penalty=penalty,
                unpenalized=unpenalized,
                detect=detect,
            ):
                # Run the solver for two consecutive iteration counts from the same cold start
                x, r_d, r_dual = [], [], []
                for max_iterations in (num_iterations - 1, num_iterations):
                    config = PADMMSolver.Config(
                        dual_residual_mode="delassus",
                        detect_redundant_kinematics=detect,
                        unpenalized_bilateral_rows=unpenalized,
                        max_iterations=max_iterations,
                        penalty_update_method=penalty,
                        penalty_update_freq=1,
                    )
                    solver = PADMMSolver(
                        model=test.model, problem=test.problem, config=config, use_acceleration=use_acceleration
                    )
                    test.build()

                    # Load the dropped rows with impulses by a null-space bias
                    if detect:
                        add_null_components(test.problem, test.problem.data.v_f, bases, 1e-2)
                    solver.coldstart()
                    solver.solve(problem=test.problem)
                    np.testing.assert_array_equal(solver.data.status.numpy()["iterations"], max_iterations)
                    dropped = [np.zeros(len(D_w), dtype=bool) for D_w in D]
                    if detect:
                        shifted = solver._redundant_joints.shifted.numpy().astype(bool)
                        offsets = solver._kinematic_cts_offset.numpy()
                        counts = solver._num_kinematic_cts.numpy()
                        for w in range(len(D)):
                            dropped[w][offsets[w] : offsets[w] + counts[w]] = shifted[w, : counts[w]]
                        self.assertGreater(sum(int(mask.sum()) for mask in dropped), 0)
                    x.append(
                        extract_problem_vector(
                            test.problem.delassus, solver.data.state.x.numpy(), only_active_dims=True
                        )
                    )
                    r_d.append(solver.data.status.numpy()["r_d"])
                    r_dual.append(
                        extract_problem_vector(
                            test.problem.delassus, solver.data.residuals.r_dual.numpy(), only_active_dims=True
                        )
                    )

                # Compare with the explicit Delassus product of the last change of preconditioned iterates
                # NOTE: The product is recovered from the linear system with the float32 rounding of `D x`
                for w in range(len(D)):
                    dx = (x[1][w].astype(np.float64) - x[0][w]) / P[w]
                    r_dual_ref = np.where(dropped[w], 0.0, (D[w] @ dx) / P[w])
                    atol = max(1e-6, 4e-6 * np.abs(D[w] @ (x[1][w] / P[w]) / P[w]).max())
                    np.testing.assert_allclose(r_d[1][w], np.abs(r_dual_ref).max(), rtol=1e-2, atol=atol)

                    # Compare each row, which the non-accelerated solve stores, with zeros on the dropped rows
                    if detect and not use_acceleration:
                        np.testing.assert_array_equal(r_dual[1][w][dropped[w]], 0.0)
                        atol = 1e-4 * np.abs(r_dual_ref).max()
                        np.testing.assert_allclose(r_dual[1][w], r_dual_ref, rtol=1e-2, atol=atol)

    def test_00_standard_dual_residual_of_dropped_rows(self):
        """Check that the standard dual residual keeps its ADMM definition on the dropped redundant rows."""
        test = make_redundant_fourbar(self.default_device, False)
        test.build()
        config = PADMMSolver.Config(dual_residual_mode="standard", max_iterations=5, penalty_update_method="fixed")
        solver = PADMMSolver(model=test.model, problem=test.problem, config=config, use_acceleration=False)
        test.build()

        # Load the dropped rows with impulses by a null-space bias
        add_null_components(test.problem, test.problem.data.v_f, delassus_null_bases(test.problem), 1e-2)
        solver.coldstart()
        solver.solve(problem=test.problem)

        # Check that the dropped rows report a non-zero residual
        shifted = solver._redundant_joints.shifted.numpy()[0].astype(bool)
        self.assertGreater(int(shifted.sum()), 0)
        offset = int(solver._kinematic_cts_offset.numpy()[0])
        count = int(solver._num_kinematic_cts.numpy()[0])
        r_dual = extract_problem_vector(
            test.problem.delassus, solver.data.residuals.r_dual.numpy(), only_active_dims=True
        )[0]
        dropped = r_dual[offset : offset + count][shifted[:count]]
        self.assertTrue(np.all(np.abs(dropped) > 0.0))

    def test_01_delassus_dual_residual_converges_with_null_leakage(self):
        """Check that the Delassus-weighted dual residual converges with a free velocity leaking into the null space."""
        for sparse in (False, True):
            for use_acceleration in (False, True):
                with self.subTest(sparse=sparse, use_acceleration=use_acceleration):
                    status = {}
                    for mode in ("standard", "delassus"):
                        test = make_redundant_fourbar(self.default_device, sparse)
                        config = PADMMSolver.Config(
                            dual_residual_mode=mode,
                            detect_redundant_kinematics=False,
                            unpenalized_bilateral_rows=False,
                            max_iterations=500,
                            dual_tolerance=fourbar_dual_tolerance(sparse),
                        )
                        solver = PADMMSolver(
                            model=test.model, problem=test.problem, config=config, use_acceleration=use_acceleration
                        )
                        test.build()
                        bases = delassus_null_bases(test.problem)
                        add_null_components(test.problem, test.problem.data.v_f, bases, 1e-4)
                        solver.coldstart()
                        solver.solve(problem=test.problem)
                        status[mode] = solver.data.status.numpy()[0]
                    self.assertTrue(bool(status["delassus"]["converged"]))
                    if not sparse:
                        self.assertFalse(bool(status["standard"]["converged"]))

    def test_02_redundant_joint_shift(self):
        """Check that dropping the redundant joint rows leaves no impulse on them and keeps the solution velocities."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                v_plus, lambdas = [], []
                for detect in (False, True):
                    test = make_redundant_fourbar(self.default_device, sparse)
                    config = PADMMSolver.Config(
                        detect_redundant_kinematics=detect,
                        unpenalized_bilateral_rows=False,
                        max_iterations=500,
                        dual_tolerance=fourbar_dual_tolerance(sparse),
                    )
                    solver = PADMMSolver(model=test.model, problem=test.problem, config=config)

                    # Remove the null-space components of the free velocity
                    test.build()
                    bases = delassus_null_bases(test.problem)
                    v_f = test.problem.data.v_f.numpy()
                    vio = test.problem.data.vio.numpy()
                    for w, basis in enumerate(bases):
                        block = v_f[vio[w] : vio[w] + basis.shape[0]]
                        block -= basis @ (basis.T @ block)
                    test.problem.data.v_f.assign(v_f)

                    solver.coldstart()
                    solver.solve(problem=test.problem)
                    self.assertTrue(bool(solver.data.status.numpy()[0]["converged"]))
                    v_plus.append(solver.data.solution.v_plus.numpy())
                    lambdas.append(solver.data.solution.lambdas.numpy())

                # Check that exactly the redundant rows are shifted and carry no impulse
                shifted = solver._redundant_joints.shifted.numpy()
                offset = test.model.info.joint_kinematic_cts_group_offset.numpy()
                for w, basis in enumerate(bases):
                    rows = vio[w] + offset[w] + np.flatnonzero(shifted[w])
                    self.assertEqual(len(rows), basis.shape[1])
                    np.testing.assert_allclose(lambdas[1][rows], 0.0, atol=1e-4 * np.abs(lambdas[1]).max())
                np.testing.assert_allclose(v_plus[1], v_plus[0], rtol=0.0, atol=1e-3 * np.abs(v_plus[0]).max())

    def test_03_redundant_joint_sparse_block(self):
        """Check that the kinematic joint block assembled from the sparse Jacobian matches the dense Delassus matrix."""
        blocks, shifts = [], []
        for sparse in (False, True):
            test = make_redundant_fourbar(self.default_device, sparse)
            config = PADMMSolver.Config(max_iterations=1)
            solver = PADMMSolver(model=test.model, problem=test.problem, config=config)
            test.build()
            D = [D.copy() for D in extract_delassus(test.problem.delassus, only_active_dims=True)]
            solver.coldstart()
            solver.solve(problem=test.problem)
            detection = solver._redundant_joints
            offset = test.model.info.joint_kinematic_cts_group_offset.numpy()
            num_rows = test.model.info.num_joint_kinematic_cts.numpy()
            rows = detection.max_rows
            for w in range(len(D)):
                kinematic = slice(offset[w], offset[w] + num_rows[w])
                if sparse:
                    block = detection._block.numpy()[w].reshape(rows, rows)
                    blocks.append(np.tril(block[: num_rows[w], : num_rows[w]]))
                else:
                    blocks.append(np.tril(D[w][kinematic, kinematic]))
            shifts.append(detection.shifts.numpy())
        # Check that both blocks match, and that both shift as many rows, keeping a basis of the rows
        # NOTE: The rows of the symmetric linkage are tied, so the roundoff may shift different ones
        num_worlds = len(blocks) // 2
        for w in range(num_worlds):
            dense, assembled = blocks[w], blocks[num_worlds + w]
            np.testing.assert_allclose(assembled, dense, rtol=1e-5, atol=1e-6 * np.abs(dense).max())
            B = (dense + np.tril(dense, -1).T).astype(np.float64)
            rank = np.linalg.matrix_rank(B, tol=1e-6 * np.abs(B).max())
            for shift in shifts:
                kept = shift[w, : len(B)] == 0
                self.assertEqual(int(kept.sum()), rank)
                self.assertEqual(np.linalg.matrix_rank(B[np.ix_(kept, kept)], tol=1e-6 * np.abs(B).max()), rank)

    def test_04_unpenalized_bilateral_rows(self):
        """Check that removing the penalty of the bilateral joint rows keeps the solution and speeds up convergence."""
        for use_acceleration in (False, True):
            with self.subTest(use_acceleration=use_acceleration):
                status, v_plus, lambdas = {}, {}, {}
                for unpenalized in (False, True):
                    test = make_redundant_fourbar(self.default_device, sparse=False)
                    config = PADMMSolver.Config(unpenalized_bilateral_rows=unpenalized, max_iterations=500)
                    solver = PADMMSolver(
                        model=test.model, problem=test.problem, config=config, use_acceleration=use_acceleration
                    )
                    test.build()
                    solver.coldstart()
                    solver.solve(problem=test.problem)
                    status[unpenalized] = solver.data.status.numpy()[0]
                    v_plus[unpenalized] = solver.data.solution.v_plus.numpy()
                    lambdas[unpenalized] = solver.data.solution.lambdas.numpy()

                # Check that both converge to the same solution, the unpenalized one in fewer iterations
                self.assertTrue(bool(status[False]["converged"]))
                self.assertTrue(bool(status[True]["converged"]))
                self.assertLess(status[True]["iterations"], status[False]["iterations"])
                np.testing.assert_allclose(
                    v_plus[True], v_plus[False], rtol=0.0, atol=1e-3 * np.abs(v_plus[False]).max()
                )
                np.testing.assert_allclose(
                    lambdas[True], lambdas[False], rtol=0.0, atol=1e-3 * np.abs(lambdas[False]).max()
                )

    def test_05_redundant_kinematics_update(self):
        """Check that reusing the dropped rows gives the solution of the detection at every step."""
        for sparse, linear_solver in (
            (False, LLTBlockedSolver),
            (False, LLTBlockedRCMSolver),
            (False, LLTSequentialSolver),
            (False, LDLBlockSparseSolver),
            (False, ConjugateResidualSolver),
            (True, ConjugateResidualSolver),
            (True, ConjugateResidualSolverFused),
        ):
            if linear_solver is ConjugateResidualSolverFused and not self.default_device.is_cuda:
                continue
            with self.subTest(sparse=sparse, linear_solver=linear_solver.__name__):
                status, v_plus, lambdas, shifted = {}, {}, {}, {}
                for update in ("always", "checked", "once"):
                    test = make_redundant_fourbar(self.default_device, sparse, linear_solver=linear_solver)
                    config = PADMMSolver.Config(
                        redundant_kinematics_update=update,
                        max_iterations=500,
                        dual_tolerance=fourbar_dual_tolerance(sparse),
                    )
                    solver = PADMMSolver(model=test.model, problem=test.problem, config=config)
                    detection = solver._redundant_joints

                    # Check that the checks use the buffers of a blocked Cholesky Delassus factorization
                    if update == "checked" and not sparse:
                        delassus = test.problem.delassus.solver
                        shares_factor = linear_solver in (LLTBlockedSolver, LLTBlockedRCMSolver)
                        shares_block = linear_solver is LLTBlockedRCMSolver
                        self.assertEqual(detection._factor is getattr(delassus, "L", None), shares_factor)
                        self.assertEqual(detection._ordered_block is getattr(delassus, "A_hat", None), shares_block)

                    # Detect the redundant rows before or at the first solve, and reuse them at the second one
                    if update == "once":
                        test.build()
                        D = test.problem.data.D.numpy().copy() if not sparse else None
                        num_dropped = solver.detect_redundant_kinematics(test.problem)
                        np.testing.assert_array_equal(num_dropped, detection.shifted.numpy().sum(axis=1))

                        # Check that the detection leaves a dense Delassus matrix unshifted for the next solve
                        if not sparse:
                            np.testing.assert_array_equal(test.problem.data.D.numpy(), D)
                    for _ in range(2):
                        test.build()
                        solver.coldstart()
                        solver.solve(problem=test.problem)
                    status[update] = solver.data.status.numpy()[0].copy()
                    v_plus[update] = solver.data.solution.v_plus.numpy().copy()
                    lambdas[update] = solver.data.solution.lambdas.numpy().copy()
                    shifted[update] = detection.shifted.numpy().copy()
                    if update == "checked":
                        self.assertEqual(int(detection.pivot_rows.numpy().sum()), 0)

                    # Check that a reset detects the redundant rows again, unless they are detected once
                    if update != "always":
                        detection.pivot_rows.zero_()
                        solver.reset()
                        test.build()
                        solver.coldstart()
                        solver.solve(problem=test.problem)
                        detected = int(detection.pivot_rows.numpy().sum()) > 0
                        self.assertEqual(detected, update == "checked")
                        np.testing.assert_array_equal(detection.shifted.numpy(), shifted[update])

                # Check that all detect the same rows and converge to the same solution
                self.assertGreater(int(shifted["always"].sum()), 0)
                for update in ("always", "checked", "once"):
                    self.assertTrue(bool(status[update]["converged"]))
                    np.testing.assert_array_equal(shifted[update], shifted["always"])
                    np.testing.assert_allclose(
                        v_plus[update], v_plus["always"], rtol=0.0, atol=1e-4 * np.abs(v_plus["always"]).max()
                    )
                    np.testing.assert_allclose(
                        lambdas[update], lambdas["always"], rtol=0.0, atol=1e-4 * np.abs(lambdas["always"]).max()
                    )

    def test_05a_redundant_kinematics_config_is_uniform(self):
        """Check that the redundant kinematics settings must be the same in all worlds."""
        uniform = [PADMMSolver.Config(), PADMMSolver.Config()]
        check_uniform_redundancy_config(uniform, "PADMM")
        for name, value in (
            ("detect_redundant_kinematics", False),
            ("redundant_kinematics_pivot_threshold", 1e-4),
            ("redundant_kinematics_update", "once"),
        ):
            with self.subTest(option=name), self.assertRaises(ValueError):
                check_uniform_redundancy_config([PADMMSolver.Config(), PADMMSolver.Config(**{name: value})], "PADMM")

    def test_06_redundant_kinematics_detection_requires_loops(self):
        """Check that the redundant kinematics detection is only allocated for models with closed loops."""
        for name, builder_fn, kwargs, has_loops in (
            ("fourbar_fixed", basics.build_boxes_fourbar, {"fixedbase": True, "limits": False}, True),
            ("fourbar_floating", basics.build_boxes_fourbar, {"fixedbase": False, "limits": False}, True),
            ("nunchaku", basics.build_boxes_nunchaku, {}, False),
            ("cartpole", basics.build_cartpole, {"limits": False}, False),
        ):
            with self.subTest(model=name):
                test = TestSetup(
                    builder_fn=builder_fn, max_world_contacts=8, device=self.default_device, ground=False, **kwargs
                )
                solver = PADMMSolver(model=test.model, problem=test.problem, config=PADMMSolver.Config())
                self.assertEqual(solver._redundant_joints is not None, has_loops)

        # A chain between two immovable bodies closes a loop through the world
        with self.subTest(model="anchored_chain"):
            builder = ModelBuilder(up_axis=newton.Axis.Z)
            SolverKamino.register_custom_attributes(builder)
            bodies = []
            for z in (2.0, 1.6, 1.2):
                body = builder.add_link(xform=wp.transformf(wp.vec3f(0.0, 0.0, z), wp.quat_identity(dtype=wp.float32)))
                builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.2)
                bodies.append(body)
            joints = [
                builder.add_joint_revolute(
                    parent=parent,
                    child=child,
                    axis=newton.Axis.X,
                    parent_xform=wp.transformf(wp.vec3f(0.0, 0.0, -0.2), wp.quat_identity(dtype=wp.float32)),
                    child_xform=wp.transformf(wp.vec3f(0.0, 0.0, 0.2), wp.quat_identity(dtype=wp.float32)),
                )
                for parent, child in itertools.pairwise(bodies)
            ]
            builder.add_articulation(joints)
            model = builder.finalize(device=self.default_device)

            # Flag both ends as kinematic, which the builder only allows on roots
            view = ModelView(model, "anchored_chain")
            flags = model.body_flags.numpy().copy()
            flags[[bodies[0], bodies[-1]]] = int(BodyFlags.KINEMATIC)
            view.body_flags = wp.array(flags, dtype=wp.int32, device=model.device)

            # The two parallel hinges of the middle body have 10 rows of rank 6
            solver = SolverKamino(view, config=SolverKamino.Config(use_collision_detector=False))
            detection = solver._solver_kamino.solver_fd._redundant_joints
            self.assertIsNotNone(detection)
            state_in, state_out = view.state(), view.state()
            newton.eval_fk(view, view.joint_q, view.joint_qd, state_in)
            solver.step(state_in, state_out, control=None, contacts=None, dt=1.0e-3)
            self.assertEqual(int(detection.shifted.numpy().sum()), 4)
            self.assertTrue(np.all(np.isfinite(state_out.body_q.numpy())))

    def test_07_dense_metrics_exclude_redundant_row_shifts(self):
        """Check that the dense Delassus matrix after the solve, and the solver info, exclude the dropped row shifts."""
        test = make_redundant_fourbar(self.default_device, sparse=False)
        config = PADMMSolver.Config(max_iterations=50)
        solver = PADMMSolver(model=test.model, problem=test.problem, config=config, collect_info=True)
        test.build()

        # Add a null-space bias, which loads the dropped rows with impulses
        add_null_components(test.problem, test.problem.data.v_f, delassus_null_bases(test.problem), 1e-2)
        D = [D.astype(np.float64) for D in extract_delassus(test.problem.delassus, only_active_dims=True)]
        solver.coldstart()
        solver.solve(problem=test.problem)
        self.assertGreater(int(solver._redundant_joints.shifted.numpy().sum()), 0)

        # Compare with the bare matrix plus the uniform regularization
        D_solved = extract_delassus(test.problem.delassus, only_active_dims=True)
        sigma = solver.data.state.sigma.numpy()[:, 0]
        P = extract_problem_vector(test.problem.delassus, test.problem.data.P.numpy(), only_active_dims=True)
        v_f = extract_problem_vector(test.problem.delassus, test.problem.data.v_f.numpy(), only_active_dims=True)
        lambdas = extract_problem_vector(test.problem.delassus, solver.data.info.lambdas.numpy(), only_active_dims=True)
        v_plus = extract_problem_vector(test.problem.delassus, solver.data.info.v_plus.numpy(), only_active_dims=True)
        for w in range(len(D)):
            expected = D[w] + sigma[w] * np.eye(len(D[w]))
            np.testing.assert_allclose(D_solved[w], expected, rtol=1e-5, atol=1e-5 * np.abs(expected).max())
            v_plus_ref = (D[w] @ (lambdas[w] / P[w]) + v_f[w]) / P[w]
            self.assertTrue(np.all(np.isfinite(lambdas[w])) and np.all(np.isfinite(v_plus[w])))
            np.testing.assert_allclose(v_plus[w], v_plus_ref, rtol=0.0, atol=1e-4 * np.abs(v_plus_ref).max())

    def test_08_iterative_solvers_keep_standard_handling(self):
        """Check that iterative linear solvers turn off the handling of redundant constraints."""
        cases = (
            (False, LLTBlockedSolver, False),
            (False, ConjugateResidualSolver, True),
            (True, ConjugateResidualSolver, True),
        )
        with unittest.mock.patch.object(PADMMSolver, "_redundancy_handling_with_iterative_solvers", False):
            for sparse, linear_solver, iterative in cases:
                with self.subTest(sparse=sparse, linear_solver=linear_solver.__name__):
                    test = make_redundant_fourbar(self.default_device, sparse, linear_solver=linear_solver)
                    config = PADMMSolver.Config()
                    solver = PADMMSolver(model=test.model, problem=test.problem, config=config)
                    self.assertEqual(solver._redundant_joints is None, iterative)
                    self.assertEqual(solver._scale_joint_rho, not iterative)
                    self.assertEqual(solver._config[0].dual_residual_mode, "standard" if iterative else "delassus")
                    self.assertEqual(config.dual_residual_mode, "delassus")


###
# Test execution
###

if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # Run all tests
    unittest.main(verbosity=2)
