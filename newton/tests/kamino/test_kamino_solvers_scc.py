# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Kamino SCC solver."""

from __future__ import annotations

import unittest
from itertools import product
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton._src.solvers.kamino.config as kamino_config
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.core.types import vec6f
from newton._src.solvers.kamino._src.dynamics.dual import DualProblem
from newton._src.solvers.kamino._src.geometry.keying import KeySorter
from newton._src.solvers.kamino._src.integrators.euler import integrate_euler_semi_implicit
from newton._src.solvers.kamino._src.kinematics.constraints import unpack_constraint_solutions, update_constraints_info
from newton._src.solvers.kamino._src.kinematics.jacobians import DenseSystemJacobians
from newton._src.solvers.kamino._src.linalg import (
    DenseLinearOperatorData,
    DenseSquareMultiLinearInfo,
    LDLBlockSparseSolver,
    LLTBlockedRCMSolver,
    LLTBlockedSolver,
)
from newton._src.solvers.kamino._src.solvers.common import WarmStartMode
from newton._src.solvers.kamino._src.solvers.metrics import SolutionMetrics
from newton._src.solvers.kamino._src.solvers.scc import SCCSolver, sparse_factor
from newton._src.solvers.kamino._src.solvers.scc.decoupling import SparseDecoupledRows
from newton._src.solvers.kamino._src.solvers.scc.effort_limit_condensation import EffortLimitCondensation
from newton._src.solvers.kamino._src.solvers.scc.kernels import (
    BILATERAL_DIAGONAL_FLOOR,
    BILATERAL_FAILED_PIVOT_SHIFT,
    _find_bilateral_factor_row_start,
    _initialize_scc_status,
    _solve_bilateral_unilateral_response,
    _solve_bilateral_unilateral_response_cooperative,
    _solve_scc_inequalities_colored_pgs,
    bilateral_diagonal_shift,
)
from newton._src.solvers.kamino._src.solvers.scc.projections import (
    contact_friction_normal_load as _contact_friction_normal_load,
)
from newton._src.solvers.kamino._src.solvers.scc.projections import (
    project_contact_tangent_update as _project_contact_tangent_update,
)
from newton._src.solvers.kamino._src.solvers.scc.sparse import (
    _can_use_cooperative_articulation,
    _sparse_bilateral_matvec,
)
from newton._src.solvers.kamino._src.solvers.scc.sparse_kernels import (
    _assemble_compact_unilateral_schur_blocked,
    _assemble_compact_unilateral_schur_tiled,
    _color_compact_contact_groups,
    _color_mapped_scc_inequalities,
    _compact_contact_group_starts,
    _compact_unilateral_correction,
    _compare_compact_contact_topology,
    _expand_colored_contact_groups,
    _group_mapped_scc_inequalities,
    _map_active_contacts,
    _map_bounded_constraints,
    _map_ordered_active_contacts,
    _mark_contact_group_boundaries,
    _prefix_active_contacts_by_world,
    _prepare_colored_contact_group_sizes,
    _prepare_contact_pair_sort,
    _prepare_contact_world_sort,
    _reconstruct_fused_bilateral_solution,
    _solve_scc_sparse_contacts_pgs,
    _solve_scc_sparse_inequalities_pgs,
)
from newton._src.solvers.kamino._src.solvers.scc.types import SCCConfigStruct, SCCState, convert_config_to_struct
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import expect_contact_capacity_warning, setup_test_output, setup_tests, test_context
from newton.tests.kamino.test_kamino_solvers_padmm import (
    TestSetup,
    add_null_components,
    delassus_null_bases,
    make_redundant_fourbar,
)
from newton.tests.kamino.utils.extract import extract_delassus, extract_problem_vector, get_matrix_block
from newton.tests.kamino.utils.make import (
    make_containers,
    make_row_storage,
    make_test_problem_fourbar,
    update_containers,
)
from newton.tests.kamino.utils.solver_configs import make_scc_dense_config, make_scc_sparse_config
from newton.tests.unittest_utils import NewtonTestCase, requires
from newton.tests.utils import basics, testing


@wp.kernel
def _compact_unilateral_correction_for_test(
    compact_q: wp.array[wp.float32],
    result: wp.array[wp.vec2f],
):
    result[0] = _compact_unilateral_correction(
        compact_q, wp.int32(0), wp.int32(0), wp.int32(0), wp.int32(1), wp.int32(0)
    )
    result[1] = _compact_unilateral_correction(
        compact_q, wp.int32(0), wp.int32(0), wp.int32(1), wp.int32(1), wp.int32(0)
    )
    result[2] = _compact_unilateral_correction(
        compact_q, wp.int32(0), wp.int32(0), wp.int32(1), wp.int32(1), wp.int32(1)
    )


@wp.kernel
def _contact_friction_normal_load_for_test(
    lambda_n: wp.float32,
    bias_n: wp.float32,
    preconditioner_n: wp.float32,
    diagonal_n: wp.float32,
    result: wp.array[wp.float32],
):
    """Evaluate the unbiased SCC friction load in a test kernel."""
    result[0] = _contact_friction_normal_load(
        lambda_n,
        bias_n,
        preconditioner_n,
        diagonal_n,
        wp.float32(0.0),
        wp.float32(1.0),
    )


@wp.kernel
def _project_contact_tangent_for_test(
    lambda_old: wp.vec2f,
    velocity: wp.vec2f,
    diagonal: wp.vec2f,
    off_diagonal: wp.float32,
    lambda_max: wp.float32,
    result: wp.array[wp.vec2f],
):
    """Evaluate the shared SCC tangential projection in a test kernel."""
    result[0] = _project_contact_tangent_update(
        lambda_old,
        velocity,
        diagonal,
        off_diagonal,
        wp.float32(0.0),
        wp.float32(1.0),
        lambda_max,
    )


def _build_five_box_stack() -> newton.ModelBuilder:
    """Build a vertical stack with four-point contacts at every interface."""
    from newton._src.geometry import inertia  # noqa: PLC0415

    builder = newton.ModelBuilder()
    shape_cfg = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0)
    hx = hy = hz = 0.1
    mass = 1.0
    i_I_i = inertia.compute_inertia_box_from_mass(mass=mass, hx=hx, hy=hy, hz=hz)
    for box_index in range(5):
        body = builder.add_body(
            label=f"box_{box_index}",
            xform=wp.transformf(0.0, 0.0, 0.1 + 0.2 * box_index, 0.0, 0.0, 0.0, 1.0),
            mass=mass,
            inertia=i_I_i,
            lock_inertia=True,
        )
        builder.add_shape_box(label=f"box_{box_index}_geom", body=body, hx=hx, hy=hy, hz=hz, cfg=shape_cfg)
    builder.add_shape_box(
        label="ground",
        body=-1,
        hx=10.0,
        hy=10.0,
        hz=0.5,
        xform=wp.transformf(0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.0),
        cfg=shape_cfg,
    )
    return builder


def _build_high_mass_ratio_sphere_stack() -> newton.ModelBuilder:
    """Build a two-sphere stack with a 100:1 mass ratio."""
    from newton._src.geometry import inertia  # noqa: PLC0415

    builder = newton.ModelBuilder()
    shape_cfg = newton.ModelBuilder.ShapeConfig(margin=0.0, gap=0.0)
    radius = 0.1
    for body_index, mass in enumerate((1.0, 100.0)):
        i_I_i = inertia.compute_inertia_sphere_from_mass(mass=mass, radius=radius)
        body = builder.add_body(
            label=f"sphere_{body_index}",
            xform=wp.transformf(0.0, 0.0, 0.1 + 0.2 * body_index, 0.0, 0.0, 0.0, 1.0),
            mass=mass,
            inertia=i_I_i,
            lock_inertia=True,
        )
        builder.add_shape_sphere(label=f"sphere_{body_index}_geom", body=body, radius=radius, cfg=shape_cfg)
    builder.add_shape_box(
        label="ground",
        body=-1,
        hx=10.0,
        hy=10.0,
        hz=0.5,
        xform=wp.transformf(0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 1.0),
        cfg=shape_cfg,
    )
    return builder


def _build_reduced_kapla_tower(layer_count: int = 6) -> tuple[newton.ModelBuilder, list[int], np.ndarray]:
    """Build a compact pinwheel tower for dynamic contact regressions."""
    plank_length = 0.30
    plank_thickness = 0.02
    plank_height = 0.06
    half_side = 0.5 * (plank_length + plank_thickness)
    local_specs = (
        ((0.5 * plank_length, 0.5 * plank_thickness), 0.0),
        ((plank_length + 0.5 * plank_thickness, 0.5 * plank_length), 0.5 * np.pi),
        ((0.5 * plank_length + plank_thickness, plank_length + 0.5 * plank_thickness), np.pi),
        ((0.5 * plank_thickness, 0.5 * plank_length + plank_thickness), -0.5 * np.pi),
    )

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverKamino.register_custom_attributes(builder)
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5, gap=0.0, margin=0.0)
    bodies = []
    initial_positions = []
    for layer in range(layer_count):
        layer_yaw = 0.25 * np.pi if layer % 2 else 0.0
        cos_layer = float(np.cos(layer_yaw))
        sin_layer = float(np.sin(layer_yaw))
        z = 0.5 * plank_height + layer * plank_height
        for (local_x, local_y), local_yaw in local_specs:
            centered_x = local_x - half_side
            centered_y = local_y - half_side
            x = cos_layer * centered_x - sin_layer * centered_y
            y = sin_layer * centered_x + cos_layer * centered_y
            yaw = float(layer_yaw + local_yaw)
            body = builder.add_body(
                xform=wp.transformf(
                    (x, y, z),
                    wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw),
                ),
            )
            builder.add_shape_box(
                body=body,
                hx=0.5 * plank_length,
                hy=0.5 * plank_thickness,
                hz=0.5 * plank_height,
                cfg=shape_cfg,
            )
            bodies.append(body)
            initial_positions.append((x, y, z))
    builder.add_ground_plane(cfg=shape_cfg)
    return builder, bodies, np.asarray(initial_positions, dtype=np.float32)


def _reduce_solver_status(status: np.ndarray) -> dict[str, object]:
    """Reduce per-world status while requiring every world to converge."""
    return {
        name: bool(np.all(status[name])) if name == "converged" else np.max(status[name]).item()
        for name in status.dtype.names
    }


def _check_solution_matches_dual_problem(testcase: unittest.TestCase, problem: DualProblem, solver: SCCSolver):
    """Check that final physical solution vectors match ``D lambda + v_f``."""
    D_np = extract_delassus(problem.delassus, only_active_dims=True)
    v_f_np = extract_problem_vector(problem.delassus, problem.data.v_f.numpy(), only_active_dims=True)
    P_np = extract_problem_vector(problem.delassus, problem.data.P.numpy(), only_active_dims=True)
    lambdas_np = extract_problem_vector(problem.delassus, solver.data.solution.lambdas.numpy(), only_active_dims=True)
    v_plus_np = extract_problem_vector(problem.delassus, solver.data.solution.v_plus.numpy(), only_active_dims=True)

    status = solver.data.status.numpy()
    for wid in range(problem.data.num_worlds):
        P_inv = np.diag(np.reciprocal(P_np[wid]))
        D_true = P_inv @ D_np[wid] @ P_inv
        v_f_true = P_inv @ v_f_np[wid]
        v_plus_true = D_true @ lambdas_np[wid] + v_f_true
        np.testing.assert_allclose(v_plus_np[wid], v_plus_true, rtol=1e-4, atol=1e-4)

        testcase.assertEqual(int(status[wid]["converged"]), 1, msg=str(status[wid]))
        testcase.assertLessEqual(int(status[wid]["iterations"]), _status_iteration_budget(solver, wid))
        testcase.assertLessEqual(float(status[wid]["r_p"]), solver.config[wid].tolerance)
        testcase.assertLessEqual(float(status[wid]["r_d"]), solver.config[wid].tolerance)
        testcase.assertLessEqual(float(status[wid]["r_c"]), solver.config[wid].tolerance)
        testcase.assertLessEqual(float(status[wid]["r_b"]), solver.config[wid].tolerance)


def _make_dense_dual_problem(model, data, limits, contacts, jacobians) -> DualProblem:
    problem = DualProblem(
        model=model,
        data=data,
        limits=limits,
        contacts=contacts,
        jacobians=jacobians,
        solver=LLTBlockedSolver,
        sparse=False,
    )
    problem.build(model=model, data=data, limits=limits, contacts=contacts, jacobians=jacobians)
    return problem


def _make_sparse_dual_problem(model, data, limits, contacts, jacobians) -> DualProblem:
    problem = DualProblem(
        model=model,
        data=data,
        limits=limits,
        contacts=contacts,
        jacobians=jacobians,
        sparse=True,
    )
    problem.build(model=model, data=data, limits=limits, contacts=contacts, jacobians=jacobians)
    return problem


def _solve_scc(
    model,
    problem,
    warmstart: WarmStartMode = WarmStartMode.NONE,
    config: kamino_config.SCCSolverConfig | None = None,
    setup: TestSetup | None = None,
) -> SCCSolver:
    solver = SCCSolver(
        model=model,
        data=setup.data if setup is not None else None,
        limits=setup.limits if setup is not None else None,
        contacts=setup.contacts if setup is not None else None,
        jacobians=setup.jacobians if setup is not None else None,
        config=config
        or kamino_config.SCCSolverConfig(
            max_alternating_iterations=300,
            inequality_sweeps_per_iteration=1,
            tolerance=1e-4,
            regularization=1e-5,
        ),
        warmstart=warmstart,
    )
    solver.reset()
    solver.coldstart()
    solver.solve(problem)
    return solver


def _status_iteration_budget(solver: SCCSolver, wid: int) -> int:
    """Bound the backend's reported projected steps across unilateral phases."""
    config = solver.config[wid]
    if config.unilateral_solver == "apgd":
        phases = (
            1 if solver._use_schur_complement or solver._bilateral_solver is None else config.max_alternating_iterations
        )
        return phases * config.apgd.max_nonlinear_corrections * config.apgd.max_iterations
    return config.max_alternating_iterations * config.inequality_sweeps_per_iteration


def _assert_solver_status_converged(testcase: unittest.TestCase, solver: SCCSolver):
    status = solver.data.status.numpy()
    for wid in range(solver.size.num_worlds):
        testcase.assertEqual(int(status[wid]["converged"]), 1, msg=str(status[wid]))
        testcase.assertLessEqual(int(status[wid]["iterations"]), _status_iteration_budget(solver, wid))
        testcase.assertLessEqual(float(status[wid]["r_p"]), solver.config[wid].tolerance)
        testcase.assertLessEqual(float(status[wid]["r_d"]), solver.config[wid].tolerance)
        testcase.assertLessEqual(float(status[wid]["r_c"]), solver.config[wid].tolerance)
        testcase.assertLessEqual(float(status[wid]["r_b"]), solver.config[wid].tolerance)


def _assert_solution_finite(testcase: unittest.TestCase, solver: SCCSolver):
    testcase.assertTrue(np.all(np.isfinite(solver.data.solution.lambdas.numpy())))
    testcase.assertTrue(np.all(np.isfinite(solver.data.solution.v_plus.numpy())))


def _evaluate_solution_metrics(test: TestSetup, solver: SCCSolver) -> dict[str, float]:
    integrate_euler_semi_implicit(model=test.model, data=test.data)
    metrics = SolutionMetrics(model=test.model)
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
    return {
        name: float(np.max(getattr(metrics.data, name).numpy()))
        for name in (
            "r_eom",
            "r_kinematics",
            "r_cts_joints",
            "r_cts_limits",
            "r_cts_contacts",
            "r_v_plus",
            "r_ncp_primal",
            "r_ncp_dual",
            "r_ncp_compl",
            "r_vi_natmap",
        )
    }


class TestSCCSolver(NewtonTestCase):
    def setUp(self):
        """Initialize the device and permit asset-download messages in the cold-cache DR Legs regression."""
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.device = wp.get_device(test_context.device)
        setup_test_output(self)

    def test_00_sparse_projection_is_allocated_only_for_schur(self):
        """Allocate the large sparse response workspace only for Schur solves."""
        state = SCCState()
        size = SimpleNamespace(sum_of_max_inequalities=1, num_worlds=1, sum_of_max_total_cts=1)

        state.allocate_sparse_projection(
            size=size,
            joint_rows=[46341],
            unilateral_strides=[46341],
            bilateral_vector_size=1,
            use_schur_complement=False,
        )
        self.assertEqual(state.bilateral_coupling.size, 1)

        with self.assertRaisesRegex(ValueError, "Sparse SCC projection exceeds"):
            state.allocate_sparse_projection(
                size=size,
                joint_rows=[46341],
                unilateral_strides=[46341],
                bilateral_vector_size=1,
                use_schur_complement=True,
            )

    def test_00_cooperative_articulation_supports_bounded_rows(self):
        """Keep bounded joint rows on the cooperative articulated CUDA path."""
        path = SimpleNamespace(
            device=self.device,
            bilateral_solver=object(),
            use_schur_complement=True,
            size=SimpleNamespace(
                max_of_num_bilateral_joint_cts=32,
                max_of_num_bounded_joint_cts=43,
            ),
        )
        self.assertEqual(_can_use_cooperative_articulation(path), self.device.is_cuda)
        path.use_schur_complement = False
        self.assertFalse(_can_use_cooperative_articulation(path))

    def test_00_config_selection(self):
        """Verify default, dense, PADMM, and explicit SCC configuration selection."""
        default_config = SolverKamino.Config(dynamics_solver="scc")
        self.assertFalse(default_config.sparse_dynamics)
        self.assertTrue(default_config.sparse_jacobian)
        self.assertEqual(default_config.integrator, "euler")
        self.assertEqual(default_config.dynamics.linear_solver_type, "LLTBRCM")
        self.assertEqual(default_config.dynamics.linear_solver_kwargs, {})
        self.assertEqual(default_config.scc.omega, 1.0)
        self.assertEqual(default_config.scc.max_alternating_iterations, 24)
        self.assertEqual(default_config.scc.inequality_sweeps_per_iteration, 2)
        self.assertIsNone(default_config.scc.use_schur_complement)
        self.assertEqual(default_config.scc.tangential_warmstart_scale, 0.97)
        self.assertEqual(default_config.scc.bilateral_solve_interval, 1)
        self.assertEqual(default_config.scc.bilateral_solver_type, "LLTBRCM")
        self.assertEqual(default_config.scc.bilateral_solver_kwargs, {})

        dense_config = SolverKamino.Config(
            dynamics_solver="scc",
            sparse_dynamics=False,
            sparse_jacobian=False,
        )
        self.assertFalse(dense_config.sparse_dynamics)
        self.assertFalse(dense_config.sparse_jacobian)
        self.assertEqual(dense_config.integrator, "euler")
        self.assertEqual(dense_config.dynamics.linear_solver_type, "LLTBRCM")
        self.assertEqual(dense_config.scc.max_alternating_iterations, 24)

        padmm_config = SolverKamino.Config()
        self.assertFalse(padmm_config.sparse_dynamics)
        self.assertFalse(padmm_config.sparse_jacobian)
        self.assertEqual(padmm_config.integrator, "euler")

        config = SolverKamino.Config(
            dynamics_solver="scc",
            scc=kamino_config.SCCSolverConfig(max_alternating_iterations=32, tolerance=1e-4),
        )
        self.assertEqual(config.dynamics_solver, "scc")
        self.assertEqual(config.scc.max_alternating_iterations, 32)
        self.assertEqual(config.scc.inequality_sweeps_per_iteration, 2)
        self.assertEqual(config.scc.bilateral_solve_interval, 1)
        self.assertEqual(
            config.scc.contact_warmstart_method,
            "key_and_position_with_tangential_net_force",
        )
        self.assertFalse(config.dynamics.preconditioning)

        sparse_config = SolverKamino.Config(dynamics_solver="scc", sparse_dynamics=True, sparse_jacobian=True)
        self.assertTrue(sparse_config.sparse_dynamics)
        self.assertTrue(sparse_config.sparse_jacobian)
        self.assertEqual(sparse_config.scc.omega, 1.0)
        self.assertEqual(sparse_config.dynamics.linear_solver_type, "CR")
        self.assertEqual(sparse_config.dynamics.linear_solver_kwargs, {"maxiter": 9})
        with self.assertRaises(ValueError):
            SolverKamino.Config(
                dynamics_solver="scc",
                dynamics=kamino_config.ConstrainedDynamicsConfig(preconditioning=True),
            )
        invalid_scc_configs = (
            {"tolerance": -1.0},
            {"regularization": 0.0},
            {"omega": 0.0},
            {"omega": 2.1},
            {"max_alternating_iterations": 0},
            {"inequality_sweeps_per_iteration": 0},
            {"bilateral_solve_interval": 0},
            {"tangential_warmstart_scale": -0.1},
            {"tangential_warmstart_scale": 1.1},
            {"bilateral_solver_type": "invalid"},
            {"warmstart_mode": "invalid"},
        )
        for kwargs in invalid_scc_configs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                kamino_config.SCCSolverConfig(**kwargs)
        for method in (
            "key_and_position",
            "geom_pair_net_force",
            "key_and_position_with_net_force_backup",
            "key_and_position_with_tangential_net_force",
            "key_and_position_with_net_force_backup_and_tangential_net_force",
        ):
            self.assertEqual(
                kamino_config.SCCSolverConfig(contact_warmstart_method=method).contact_warmstart_method, method
            )
        for method in ("reaction", "geom_pair_net_wrench"):
            with self.assertRaises(ValueError):
                kamino_config.SCCSolverConfig(contact_warmstart_method=method)

        model_with_attrs = SimpleNamespace(
            kamino=SimpleNamespace(max_solver_iterations=wp.array([37], dtype=wp.int32, device=self.device))
        )
        self.assertEqual(kamino_config.SCCSolverConfig.from_model(model_with_attrs).max_alternating_iterations, 37)

        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                with self.assertWarnsRegex(newton.NewtonDeprecationWarning, 'dynamics_solver="scc"') as warning:
                    legacy_config = SolverKamino.Config(dynamics_solver="dvi", sparse_dynamics=sparse)
                self.assertEqual(warning.filename, __file__)
                canonical_config = SolverKamino.Config(dynamics_solver="scc", sparse_dynamics=sparse)
                self.assertEqual(legacy_config, canonical_config)
                with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "config.scc") as warning:
                    legacy_settings = legacy_config.dvi
                self.assertEqual(warning.filename, __file__)
                self.assertIs(legacy_settings, legacy_config.scc)
                legacy_settings.max_alternating_iterations = 31
                self.assertEqual(legacy_config.scc.max_alternating_iterations, 31)
                replacement = kamino_config.SCCSolverConfig(max_alternating_iterations=17)
                with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "config.scc"):
                    legacy_config.dvi = replacement
                self.assertIs(legacy_config.scc, replacement)

        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        model = builder.finalize(device=self.device)
        replacement = kamino_config.SCCSolverConfig(max_alternating_iterations=17)
        with self.assertWarns(newton.NewtonDeprecationWarning):
            imported_config = SolverKamino.Config.from_model(model, dynamics_solver="dvi", scc=replacement)
        self.assertEqual(imported_config.dynamics_solver, "scc")
        self.assertEqual(imported_config.scc.max_alternating_iterations, 17)
        self.assertFalse(imported_config.dynamics.preconditioning)

    def test_00_schur_ignores_bilateral_solve_interval(self):
        """Do not fall back to bilateral alternation after Schur elimination."""
        configs = [
            kamino_config.SCCSolverConfig(max_alternating_iterations=4, bilateral_solve_interval=interval)
            for interval in (1, 2)
        ]
        solver = SimpleNamespace(_use_schur_complement=True, _max_alternating_iterations=4)

        schedule = SCCSolver._make_bilateral_solve_schedule(solver, configs)

        self.assertEqual(schedule, (False, False, False))
        solver._use_schur_complement = False
        self.assertEqual(SCCSolver._make_bilateral_solve_schedule(solver, configs), (True, True, True))

    def test_00a_scc_contact_capacity_uses_geometry_heuristic(self):
        """Limit SCC contact allocation while honoring explicit overrides."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for box_index in range(16):
            body = builder.add_body(xform=wp.transform(wp.vec3(float(box_index), 0.0, 0.5), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5)
        model = builder.finalize(device=self.device)

        config = SolverKamino.Config(
            dynamics_solver="scc",
            sparse_jacobian=False,
            use_collision_detector=True,
        )
        solver = SolverKamino(model, config)
        self.assertEqual(solver._contacts_kamino.world_max_contacts_host, [1000])
        self.assertLess(
            solver._contacts_kamino.model_max_contacts_host,
            solver._model_kamino.geoms.model_minimum_contacts,
        )
        override_config = SolverKamino.Config(
            dynamics_solver="scc",
            sparse_jacobian=False,
            use_collision_detector=True,
            collision_detector=kamino_config.CollisionDetectorConfig(max_contacts_per_world=37),
        )
        override_solver = SolverKamino(model, override_config)
        self.assertEqual(override_solver._contacts_kamino.world_max_contacts_host, [37])

    def test_00a2_scc_contact_capacity_reports_per_world_overflow(self):
        """Report contacts dropped when one world exhausts its capacity."""
        expect_contact_capacity_warning(self)
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for world_index in range(50):
            builder.begin_world()
            if world_index == 0:
                for box_index in range(10):
                    body = builder.add_body(xform=wp.transform(wp.vec3(float(box_index), 0.0, 0.5), wp.quat_identity()))
                    builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5)
            else:
                builder.add_body(is_kinematic=True)
            builder.end_world()
        model = builder.finalize(device=self.device)

        config = SolverKamino.Config(
            dynamics_solver="scc",
            sparse_jacobian=False,
            use_collision_detector=True,
            collision_detector=kamino_config.CollisionDetectorConfig(max_contacts_per_world=1),
        )
        solver = SolverKamino(model, config)
        state_0 = model.state()
        state_1 = model.state()
        solver.step(state_0, state_1, control=None, contacts=None, dt=1.0e-3)
        self.assertGreater(
            int(solver._collision_detector_kamino._unified_pipeline.dropped_contact_count.numpy()[0]),
            0,
        )
        self.assertEqual(
            int(solver._collision_detector_kamino._unified_pipeline._contact_overflow_warning_emitted.numpy()[0]),
            1,
        )

    def test_00b_bilateral_solver_selection(self):
        """Verify SCC constructs and validates the configured bilateral solver."""

        def make_model(dimensions):
            return SimpleNamespace(
                size=SimpleNamespace(num_worlds=len(dimensions), sum_of_num_bilateral_joint_cts=sum(dimensions)),
                info=SimpleNamespace(
                    num_joint_bilateral_cts=wp.array(dimensions, dtype=wp.int32, device=self.device),
                    joint_bilateral_cts_offset=wp.array(
                        np.cumsum([0, *dimensions[:-1]]), dtype=wp.int32, device=self.device
                    ),
                ),
            )

        config = kamino_config.SCCSolverConfig(
            bilateral_solver_type="LLTBRCM",
            bilateral_solver_kwargs={"block_size": 16, "reuse_permutation": True},
        )
        solver = SCCSolver()
        solver._config = [config]
        solver._data = SimpleNamespace(bilateral_operator=None, state=SimpleNamespace())
        solver._device = self.device
        solver._allocate_bilateral_solver(make_model([3]))

        self.assertIsInstance(solver._bilateral_solver, LLTBlockedRCMSolver)
        self.assertEqual(solver._bilateral_solver._block_size, 16)
        self.assertTrue(solver._bilateral_solver._reuse_permutation)
        self.assertEqual(solver._bilateral_solver._failed_pivot_shift, BILATERAL_FAILED_PIVOT_SHIFT)

        # Both bilateral solvers retry failed pivots by default, and an explicit shift still wins.
        for kwargs, expected_shift in (({}, BILATERAL_FAILED_PIVOT_SHIFT), ({"failed_pivot_shift": 0.0}, 0.0)):
            with self.subTest(kwargs=kwargs):
                solver._config = [
                    kamino_config.SCCSolverConfig(bilateral_solver_type="LLTB", bilateral_solver_kwargs=kwargs)
                ]
                solver._allocate_bilateral_solver(make_model([3]))
                self.assertIsInstance(solver._bilateral_solver, LLTBlockedSolver)
                self.assertEqual(solver._bilateral_solver._failed_pivot_shift, expected_shift)

        solver._config = [
            kamino_config.SCCSolverConfig(bilateral_solver_type="LLTB"),
            kamino_config.SCCSolverConfig(bilateral_solver_type="LLTBRCM"),
        ]
        with self.assertRaisesRegex(ValueError, "All worlds must use the same"):
            solver._allocate_bilateral_solver(make_model([3, 3]))

    def test_00a_multiworld_status_reduction_requires_all_worlds_converged(self):
        """Require every world to converge when reducing SCC status."""
        status = np.array(
            [(True, 2, 1.0e-5), (False, 7, 2.0e-3)],
            dtype=[("converged", np.bool_), ("iterations", np.int32), ("r_d", np.float32)],
        )

        reduced = _reduce_solver_status(status)

        self.assertFalse(reduced["converged"])
        self.assertEqual(reduced["iterations"], 7)
        self.assertAlmostEqual(reduced["r_d"], 2.0e-3)

    def test_01_scc_solve_dense_dual_problem(self):
        builder = basics.build_boxes_fourbar()
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=0,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=None,
            jacobians=jacobians,
        )

        dynamics_config = kamino_config.ConstrainedDynamicsConfig(preconditioning=True)
        problem = DualProblem(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=DualProblem.Config(dynamics=dynamics_config),
            solver=LLTBlockedSolver,
            sparse=False,
        )
        problem.build(model=model, data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians)

        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                max_alternating_iterations=1000,
                inequality_sweeps_per_iteration=1,
                tolerance=1e-5,
                omega=1.0,
            ),
            warmstart=WarmStartMode.NONE,
            collect_info=True,
        )
        solver.reset()
        scratch = solver.data.state
        for array in (
            scratch.v_aug,
            scratch.s,
            scratch.scratch,
            scratch.bilateral_rhs,
            scratch.bilateral_solution,
            scratch.bilateral_preconditioner,
        ):
            array.fill_(float("nan"))
        scratch.bilateral_active_dim.fill_(-1)
        scratch.inequality_colors.fill_(-1)
        scratch.inequality_num_colors.fill_(-1)
        solver.coldstart()
        solver.solve(problem)
        _check_solution_matches_dual_problem(self, problem, solver)
        np.testing.assert_array_equal(solver.data.info.status.numpy(), solver.data.status.numpy())

    def test_01a_scc_requires_contact_topology_at_allocation(self):
        """Reject missing contact topology when the model allocates contacts.

        Graph-colored inequality solves consume the contact container, so the
        omission must surface at allocation rather than inside a solve that may
        already be recorded into a captured graph.
        """
        model = ModelKamino.from_newton(basics.build_box_on_plane().finalize(device=self.device))
        model, data, _state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=4,
            sparse=False,
        )
        self.assertGreater(model.size.max_of_max_contacts, 0)

        with self.assertRaises(ValueError):
            SCCSolver(model=model, data=data, limits=limits, jacobians=jacobians)

        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
        )
        self.assertIsNotNone(solver.data)

    def test_02_public_solver_step_with_scc(self):
        """Verify the public SCC solver steps with opt-in LDL and finite state and diagnostics."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.default_shape_cfg.margin = 0.0
        builder.default_shape_cfg.gap = 0.0
        builder.begin_world()
        body = builder.add_link(
            label="link",
            mass=1.0,
            xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
        )
        builder.add_shape_box(label="box", body=body, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_revolute(
            label="hinge",
            parent=-1,
            child=body,
            axis=newton.Axis.Y,
            parent_xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
            child_xform=wp.transformf(wp.vec3f(0.0, 0.0, 0.0), wp.quat_identity(dtype=wp.float32)),
        )
        builder.add_articulation([joint])
        builder.end_world()
        model = builder.finalize(device=self.device)

        with self.assertWarns(newton.NewtonDeprecationWarning):
            config = SolverKamino.Config(dynamics_solver="dvi", collect_solver_info=True)
        with self.assertWarns(newton.NewtonDeprecationWarning):
            config.dvi = kamino_config.SCCSolverConfig(
                max_alternating_iterations=500,
                inequality_sweeps_per_iteration=1,
                tolerance=1e-5,
                bilateral_solver_type="LDL",
            )
        solver = SolverKamino(model, config=config)
        state_in = model.state()
        state_out = model.state()
        solver.step(state_in, state_out, control=None, contacts=None, dt=1e-3)
        self.assertTrue(np.all(np.isfinite(state_out.body_q.numpy())))
        self.assertTrue(np.all(np.isfinite(state_out.body_qd.numpy())))
        self.assertIsInstance(solver._solver_kamino.solver_fd, SCCSolver)
        self.assertIsInstance(solver._solver_kamino.solver_fd._bilateral_solver, LDLBlockSparseSolver)
        self.assertIsNone(solver._solver_kamino.solver_fd.data.bilateral_operator.mat)
        self.assertFalse(solver._solver_kamino.config.dynamics.preconditioning)
        self.assertIsNotNone(solver._solver_kamino.solver_fd.data.info)

        for sparse, metrics in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(sparse=sparse, metrics=metrics):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(
                        max_alternating_iterations=500,
                        inequality_sweeps_per_iteration=1,
                        tolerance=1e-5,
                    ),
                    collect_solver_info=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    compute_solution_metrics=metrics,
                )
                solver = SolverKamino(model, config=config)
                state_in = model.state()
                state_out = model.state()
                solver.step(state_in, state_out, control=None, contacts=None, dt=1e-3)
                body_q = state_out.body_q.numpy()
                body_qd = state_out.body_qd.numpy()
                self.assertTrue(np.all(np.isfinite(body_q)))
                self.assertTrue(np.all(np.isfinite(body_qd)))
                self.assertIsInstance(solver._solver_kamino.solver_fd, SCCSolver)
                self.assertFalse(solver._solver_kamino.config.dynamics.preconditioning)
                self.assertIsNotNone(solver._solver_kamino.solver_fd.data.info)

                if not sparse:
                    self.assertIsNone(solver._solver_kamino.problem_fd.delassus._solver)
                self.assertIsNotNone(solver._solver_kamino.solver_fd._bilateral_solver)
                if metrics:
                    values = solver._solver_kamino.metrics.data
                    for name in ("r_eom", "r_v_plus", "r_ncp_primal", "r_ncp_dual", "r_ncp_compl", "r_vi_natmap"):
                        self.assertTrue(np.isfinite(getattr(values, name).numpy()).all(), name)

    def test_02a_public_solver_reset_accepts_global_mask_slot(self):
        """Accept a global reset slot as a no-op for Kamino state."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.begin_world()
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])
        builder.end_world()
        model = builder.finalize(device=self.device)
        solver = SolverKamino(model)
        state = model.state()

        body_q = state.body_q.numpy().copy()
        body_q[:, 0] += 1.0
        state.body_q.assign(body_q)
        solver.reset(
            state,
            world_mask=wp.array((False, True), dtype=wp.bool, device=self.device),
            flags=0,
        )

        np.testing.assert_array_equal(state.body_q.numpy(), body_q)

    def test_03_scc_solve_single_contact(self):
        builder = basics.build_sphere_on_plane()
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=1,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        self.assertGreater(int(detector.contacts.model_active_contacts.numpy()[0]), 0)

        problem = DualProblem(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            solver=LLTBlockedSolver,
            sparse=False,
        )
        problem.build(model=model, data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians)

        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                max_alternating_iterations=200,
                inequality_sweeps_per_iteration=1,
                tolerance=1e-4,
            ),
            warmstart=WarmStartMode.NONE,
        )
        solver.reset()
        solver.coldstart()
        solver.solve(problem)
        status = solver.data.status.numpy()[0]
        self.assertEqual(int(status["converged"]), 1)
        self.assertLessEqual(int(status["iterations"]), _status_iteration_budget(solver, 0))
        self.assertTrue(np.all(np.isfinite(solver.data.solution.lambdas.numpy())))
        self.assertTrue(np.all(np.isfinite(solver.data.solution.v_plus.numpy())))

    def test_03l_sparse_scc_skips_inequalities_without_mapped_topology(self):
        """Skip a sparse inequality whose row has no mapped Jacobian topology.

        The sweep reads per-entity Jacobian offsets through the mapped index,
        so an unmapped row must be skipped rather than dereferenced through a
        negative index.
        """

        def solve_single_inequality(
            limit_index: int, bounded: bool = False, initial_lambda: float = 0.0, column_major: bool = False
        ) -> tuple[float, np.ndarray]:
            int32_array = lambda values: wp.array(values, dtype=wp.int32, device=self.device)  # noqa: E731
            float_array = lambda values: wp.array(values, dtype=wp.float32, device=self.device)  # noqa: E731
            jacobian_block = wp.array([vec6f(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)], dtype=vec6f, device=self.device)
            lambdas = float_array([initial_lambda, *([0.0] * 5 if column_major else [])])
            config = wp.array(
                [
                    convert_config_to_struct(
                        kamino_config.SCCSolverConfig(
                            max_alternating_iterations=1,
                            inequality_sweeps_per_iteration=1,
                            tolerance=0.0,
                            regularization=1e-6,
                            omega=1.0,
                        )
                    )
                ],
                dtype=SCCConfigStruct,
                device=self.device,
            )
            threads_per_world = 64 if self.device.is_cuda else 1
            body_space = wp.full(6, float("nan"), dtype=wp.float32, device=self.device)
            wp.launch(
                kernel=_solve_scc_sparse_inequalities_pgs,
                dim=threads_per_world,
                inputs=[
                    int32_array([1]),  # bsm_num_nzb
                    int32_array([0]),  # bsm_nzb_start
                    wp.array([[0, 0]], dtype=wp.int32, device=self.device),  # bsm_nzb_coords
                    jacobian_block,  # bsm_nzb_values
                    jacobian_block,  # jacobian_nzb_values
                    int32_array([0]),  # bsm_row_start
                    int32_array([0]),  # bsm_col_start
                    wp.array(
                        [wp.vec2i(0, -1) if bounded else wp.vec2i(-1, -1)],
                        dtype=wp.vec2i,
                        device=self.device,
                    ),  # bounded_nzb_offsets
                    int32_array([0]),  # limit_nzb_offsets
                    int32_array([0]),  # contact_nzb_offsets
                    int32_array([-1 if bounded else limit_index]),  # limit_indices
                    int32_array([-1]),  # contact_indices
                    int32_array([1 if bounded else 0]),  # problem_nbc
                    int32_array([0 if bounded else 1]),  # problem_nl
                    int32_array([0]),  # problem_nc
                    int32_array([0]),  # problem_bcio
                    int32_array([0]),  # problem_lio
                    int32_array([0]),  # problem_cio
                    int32_array([0]),  # problem_uio
                    int32_array([0]),  # problem_bcgo
                    int32_array([0]),  # problem_lcgo
                    int32_array([1]),  # problem_ccgo
                    int32_array([0]),  # problem_vio
                    float_array([0.0]),  # problem_mu
                    float_array([0.0]),  # problem_bound_lower
                    float_array([0.25 if bounded else 0.0]),  # problem_bound_upper
                    float_array([1.0]),  # problem_P
                    float_array([-1.0]),  # problem_v_f
                    float_array([0.0]),  # problem_v_b
                    float_array([1.0]),  # problem_diag
                    float_array([1.0]),  # projected_diag
                    float_array([0.0]),  # eta
                    int32_array([0]),  # problem_njc
                    int32_array([0]),  # bilateral_vio
                    int32_array([0]),  # bilateral_response_mio
                    int32_array([1]),  # bilateral_response_stride
                    float_array([0.0]),  # bilateral_coupling
                    float_array([0.0]),  # bilateral_response
                    float_array([0.0]),  # bilateral_delta
                    False,  # enable_bilateral_response
                    int32_array([1]),  # inequality_num_colors
                    int32_array([0]),  # inequality_ids_by_color
                    int32_array([0, 1]),  # inequality_color_starts
                    int32_array([0, 1]),  # inequality_group_starts
                    float_array([0.0]),  # inequality_tangent_cross
                    -1,  # block_iteration
                    config,
                    body_space,
                    lambdas,
                    int32_array([1]),  # transpose_num_nzb
                    int32_array([0]),  # transpose_nzb_start
                    wp.array([[0, 0]], dtype=wp.int32, device=self.device),
                    jacobian_block,
                    int32_array([0]),  # transpose_row_start
                    int32_array([0]),  # transpose_col_start
                    int32_array([6]),  # transpose_max_cols
                    column_major,  # transpose_column_major
                    0,  # world_start
                    # No decoupled joint rows
                    *SparseDecoupledRows(self.device).disabled_inputs(float_array([1.0])),
                ],
                device=self.device,
                block_dim=threads_per_world,
            )
            return float(lambdas.numpy()[0]), body_space.numpy()

        # A mapped row resolves its violated limit velocity into a positive impulse.
        self.assertAlmostEqual(solve_single_inequality(0)[0], 1.0, places=4)
        # An unmapped row keeps its impulse and touches no Jacobian offsets.
        self.assertEqual(solve_single_inequality(-1)[0], 0.0)
        # A bounded row projects into its box and propagates its impulse through its topology.
        lambda_bounded, body_space = solve_single_inequality(-1, bounded=True)
        self.assertAlmostEqual(lambda_bounded, 0.25, places=4)
        self.assertAlmostEqual(body_space[0], 0.25, places=4)
        # Both layouts reconstruct the initial product, then propagate the
        # projected impulse delta. Stale NaNs must not enter either product.
        for column_major in (False, True):
            impulse, body = solve_single_inequality(0, initial_lambda=0.2, column_major=column_major)
            self.assertAlmostEqual(impulse, 1.0, places=4)
            np.testing.assert_allclose(body, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1.0e-5)

    def _make_box_on_plane_setup(self, max_world_contacts: int = 4, sparse: bool = False):
        """Build an inequality-only box-on-plane problem and its containers."""
        model = ModelKamino.from_newton(basics.build_box_on_plane().finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=max_world_contacts,
            sparse=sparse,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        make_problem = _make_sparse_dual_problem if sparse else _make_dense_dual_problem
        problem = make_problem(model, data, limits, detector.contacts, jacobians)
        setup = SimpleNamespace(data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians)
        return model, problem, setup

    def test_03i_scc_stationary_contact_patch_avoids_tangent_self_stress(self):
        """Avoid tangential self-stress while supporting a stationary contact patch."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                model, problem, setup = self._make_box_on_plane_setup(sparse=sparse)
                solver = _solve_scc(
                    model,
                    problem,
                    config=kamino_config.SCCSolverConfig(
                        max_alternating_iterations=32,
                        inequality_sweeps_per_iteration=1,
                        tolerance=0.0,
                        regularization=1.0e-6,
                    ),
                    setup=setup,
                )

                offset = int(problem.data.vio.numpy()[0] + problem.data.ccgo.numpy()[0])
                contact_count = int(problem.data.nc.numpy()[0])
                impulses = solver.data.solution.lambdas.numpy()[offset : offset + 3 * contact_count].reshape(-1, 3)

                self.assertGreater(float(np.sum(impulses[:, 2])), 0.0)
                self.assertLess(float(np.max(np.linalg.norm(impulses[:, :2], axis=1))), 1.0e-6)

    def test_03ib_scc_balances_sticking_friction_across_contact_patch(self):
        """Balance sticking friction across a symmetric contact patch."""
        friction = 0.5
        applied_force = 2.0
        dt = 2.5e-3

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=friction, gap=0.0, margin=0.0)
        body = builder.add_link(
            xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33f(0.006666667, 0.0, 0.0, 0.0, 0.006666667, 0.0, 0.0, 0.0, 0.006666667),
            lock_inertia=True,
        )
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)
        body_force = np.zeros((model.body_count, 6), dtype=np.float32)
        body_force[body, 0] = applied_force

        for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
            with self.subTest(sparse=sparse, unilateral_solver=unilateral_solver):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16,
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                config.scc.max_alternating_iterations = 200
                config.scc.tolerance = 1.0e-4
                config.scc.warmstart_mode = "none"
                # Resolve sticking below the 1e-6 m/s rest-speed assertion.
                config.scc.apgd.tolerance = 1.0e-7
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                control = model.control()
                control.body_f.assign(body_force)
                for _ in range(100):
                    solver.step(state_0, state_1, control=control, contacts=None, dt=dt)
                    state_0, state_1 = state_1, state_0

                solver_kamino = solver._solver_kamino
                problem = solver_kamino._problem_fd
                contacts = solver._contacts_kamino
                contact_count = int(contacts.world_active_contacts.numpy()[0])
                constraint_offset = int(problem.data.vio.numpy()[0] + problem.data.ccgo.numpy()[0])
                contact_lambdas = solver_kamino.solver_fd.data.solution.lambdas.numpy()[
                    constraint_offset : constraint_offset + 3 * contact_count
                ].reshape((-1, 3))
                contact_positions = 0.5 * (
                    contacts.position_A.numpy()[:contact_count] + contacts.position_B.numpy()[:contact_count]
                )
                front_tangent = float(np.sum(contact_lambdas[contact_positions[:, 0] > 0.05, 0]))
                back_tangent = float(np.sum(contact_lambdas[contact_positions[:, 0] < -0.05, 0]))

                self.assertEqual(contact_count, 4)
                self.assertAlmostEqual(
                    abs(front_tangent + back_tangent),
                    applied_force * dt,
                    delta=1.0e-6,
                )
                self.assertLess(abs(front_tangent - back_tangent), 5.0e-4)
                self.assertLess(abs(float(state_0.body_qd.numpy()[body, 0])), 1.0e-6)

    def test_03ia_scc_decays_tangential_but_not_normal_warmstarts(self):
        """Decay copied tangential warmstarts without mutating cached reactions."""
        model, problem, setup = self._make_box_on_plane_setup()
        contact_count = int(setup.contacts.model_active_contacts.numpy()[0])
        reactions = setup.contacts.reaction.numpy().copy()
        reactions[:contact_count] = np.array([2.0, -4.0, 3.0], dtype=np.float32)
        setup.contacts.reaction.assign(reactions)

        solver = SCCSolver(
            model=model,
            data=setup.data,
            limits=setup.limits,
            contacts=setup.contacts,
            config=kamino_config.SCCSolverConfig(
                max_alternating_iterations=1,
                inequality_sweeps_per_iteration=1,
                tangential_warmstart_scale=0.5,
            ),
            warmstart=WarmStartMode.CONTAINERS,
        )
        solver.warmstart(
            problem=problem,
            model=model,
            data=setup.data,
            limits=setup.limits,
            contacts=setup.contacts,
        )

        contact_wids = setup.contacts.wid.numpy()[:contact_count]
        contact_cids = setup.contacts.cid.numpy()[:contact_count]
        total_cts_offsets = model.info.total_cts_offset.numpy()
        contact_cts_group_offsets = setup.data.info.contact_cts_group_offset.numpy()
        contact_offsets = total_cts_offsets[contact_wids] + contact_cts_group_offsets[contact_wids] + 3 * contact_cids
        preconditioners = problem.data.P.numpy()[contact_offsets]
        time_steps = model.time.dt.numpy()[contact_wids]
        expected_lambdas = reactions[:contact_count] * (time_steps / preconditioners)[:, np.newaxis]
        expected_lambdas[:, :2] *= 0.5
        solution_lambdas = solver.data.solution.lambdas.numpy()
        actual_lambdas = np.stack([solution_lambdas[offset : offset + 3] for offset in contact_offsets])
        np.testing.assert_allclose(
            actual_lambdas,
            expected_lambdas,
            atol=1.0e-7,
            rtol=1.0e-6,
        )
        np.testing.assert_allclose(
            setup.contacts.reaction.numpy()[:contact_count],
            reactions[:contact_count],
            atol=0.0,
            rtol=0.0,
        )

        solver.warmstart(
            problem=problem,
            model=model,
            data=setup.data,
            limits=setup.limits,
            contacts=setup.contacts,
        )
        repeated_lambdas = solver.data.solution.lambdas.numpy()
        actual_repeated_lambdas = np.stack([repeated_lambdas[offset : offset + 3] for offset in contact_offsets])
        np.testing.assert_allclose(actual_repeated_lambdas, expected_lambdas, atol=1.0e-7, rtol=1.0e-6)

    def test_03j_scc_omega_scales_projected_updates_without_moving_the_solution(self):
        """Relax projected updates by `omega` while preserving the fixed point.

        `omega` scales the step of every projected update, so a single sweep
        must move less for a smaller value, while additional sweeps must still
        reach the same cone-complementarity solution.
        """
        model, problem, setup = self._make_box_on_plane_setup()

        def solve_normal_impulse(omega: float, sweep_count: int) -> float:
            solver = _solve_scc(
                model,
                problem,
                config=kamino_config.SCCSolverConfig(
                    max_alternating_iterations=sweep_count,
                    inequality_sweeps_per_iteration=1,
                    tolerance=0.0,
                    regularization=1e-6,
                    omega=omega,
                ),
                setup=setup,
            )
            lambdas = solver.data.solution.lambdas.numpy()
            offset = int(problem.data.vio.numpy()[0] + problem.data.ccgo.numpy()[0])
            count = int(problem.data.nc.numpy()[0])
            return float(np.sum(lambdas[offset + 2 : offset + 3 * count : 3]))

        single_sweep_slow = solve_normal_impulse(0.25, sweep_count=1)
        single_sweep_fast = solve_normal_impulse(1.0, sweep_count=1)
        self.assertGreater(single_sweep_slow, 0.0)
        self.assertGreater(single_sweep_fast, 2.0 * single_sweep_slow)

        converged_slow = solve_normal_impulse(0.25, sweep_count=400)
        converged_fast = solve_normal_impulse(1.0, sweep_count=400)
        self.assertAlmostEqual(converged_slow, converged_fast, delta=1.0e-4 * converged_fast)

    def test_03j1_scc_tangent_block_update_preserves_sliding(self):
        """Couple sticking updates without changing sliding Coulomb friction."""
        velocity = np.array([-1.0, -0.2], dtype=np.float32)
        diagonal = np.array([2.0, 4.0], dtype=np.float32)
        off_diagonal = 0.75

        def project(lambda_max: float) -> np.ndarray:
            result = wp.empty(1, dtype=wp.vec2f, device=self.device)
            wp.launch(
                kernel=_project_contact_tangent_for_test,
                dim=1,
                inputs=[
                    wp.vec2f(0.0),
                    wp.vec2f(*velocity),
                    wp.vec2f(*diagonal),
                    off_diagonal,
                    lambda_max,
                    result,
                ],
                device=self.device,
            )
            return result.numpy()[0]

        sticking = project(lambda_max=10.0)
        effective_mass = np.array([[diagonal[0], off_diagonal], [off_diagonal, diagonal[1]]], dtype=np.float32)
        np.testing.assert_allclose(effective_mass @ sticking + velocity, 0.0, atol=1.0e-6, rtol=0.0)

        sliding = project(lambda_max=0.1)
        scalar_candidate = -velocity / np.max(diagonal)
        expected_sliding = 0.1 * scalar_candidate / np.linalg.norm(scalar_candidate)
        np.testing.assert_allclose(sliding, expected_sliding, atol=1.0e-6, rtol=0.0)

    def test_03k_scc_inequality_only_status_reports_the_sweep_budget(self):
        """Fuse inequality-only sweeps while reporting their full budget."""
        max_alternating_iterations = 17
        inequality_sweeps_per_iteration = 3
        for sparse, inequality_kernel in (
            (False, _solve_scc_inequalities_colored_pgs),
            (True, _solve_scc_sparse_contacts_pgs),
        ):
            with self.subTest(sparse=sparse):
                model, problem, setup = self._make_box_on_plane_setup(sparse=sparse)
                launch_count = 0
                original_launch = wp.launch

                def tracked_launch(*args, _kernel=inequality_kernel, _launch=original_launch, **kwargs):
                    nonlocal launch_count
                    kernel = kwargs.get("kernel", args[0] if args else None)
                    if kernel is _kernel:
                        launch_count += 1
                    return _launch(*args, **kwargs)

                with mock.patch.object(wp, "launch", side_effect=tracked_launch):
                    solver = _solve_scc(
                        model,
                        problem,
                        config=kamino_config.SCCSolverConfig(
                            max_alternating_iterations=max_alternating_iterations,
                            tolerance=1e-4,
                            regularization=1e-6,
                            inequality_sweeps_per_iteration=inequality_sweeps_per_iteration,
                        ),
                        setup=setup,
                    )

                self.assertEqual(launch_count, 1)
                self.assertEqual(
                    int(solver.data.status.numpy()[0]["iterations"]),
                    max_alternating_iterations * inequality_sweeps_per_iteration,
                )

    def test_03d_scc_direct_block_honors_per_world_iteration_counts(self):
        """Honor each world's projected and bilateral iteration schedule."""
        builder = newton.ModelBuilder()
        builder.replicate(builder=basics.build_boxes_hinged(), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=8,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        self.assertTrue(np.all(detector.contacts.world_active_contacts.numpy() > 0))

        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        configs = [
            kamino_config.SCCSolverConfig(
                tolerance=0.0,
                regularization=1e-5,
                max_alternating_iterations=1,
                inequality_sweeps_per_iteration=1,
            ),
            kamino_config.SCCSolverConfig(
                tolerance=0.0,
                regularization=1e-5,
                max_alternating_iterations=3,
                inequality_sweeps_per_iteration=1,
                bilateral_solve_interval=2,
            ),
            kamino_config.SCCSolverConfig(
                tolerance=0.0,
                regularization=1e-5,
                max_alternating_iterations=1,
                inequality_sweeps_per_iteration=3,
            ),
        ]

        def solve_normal_sums() -> list[float]:
            solver = SCCSolver(
                model=model,
                data=data,
                limits=limits,
                contacts=detector.contacts,
                jacobians=jacobians,
                config=configs,
                warmstart=WarmStartMode.NONE,
            )
            self.assertEqual(solver._bilateral_solve_after_block, (False, True))
            zero_dims = np.zeros(3, dtype=np.int32)
            joint_dims = problem.data.njc.numpy()
            solver._set_bilateral_active_dim(problem, 0)
            np.testing.assert_array_equal(solver.data.state.bilateral_active_dim.numpy(), zero_dims)
            solver._set_bilateral_active_dim(problem, 1)
            np.testing.assert_array_equal(
                solver.data.state.bilateral_active_dim.numpy(),
                np.array([0, joint_dims[1], 0], dtype=np.int32),
            )
            solver._set_bilateral_active_dim(problem, -1)
            np.testing.assert_array_equal(solver.data.state.bilateral_active_dim.numpy(), joint_dims)
            active_dim_updates = []
            set_bilateral_active_dim = solver._set_bilateral_active_dim

            def record_bilateral_active_dim(problem: DualProblem, block_iteration: int) -> None:
                set_bilateral_active_dim(problem, block_iteration)
                active_dim_updates.append((block_iteration, solver.data.state.bilateral_active_dim.numpy().copy()))

            solver._set_bilateral_active_dim = record_bilateral_active_dim
            solver.reset()
            solver.coldstart()
            solver.solve(problem)
            self.assertEqual([block_iteration for block_iteration, _ in active_dim_updates], [1, -1])
            np.testing.assert_array_equal(
                active_dim_updates[0][1],
                np.array([0, joint_dims[1], 0], dtype=np.int32),
            )
            np.testing.assert_array_equal(active_dim_updates[1][1], joint_dims)
            status = solver.data.status.numpy()
            self.assertEqual([int(status[wid]["iterations"]) for wid in range(3)], [1, 3, 3])
            self.assertTrue(np.all(solver.data.state.inequality_num_colors.numpy() > 0))
            np.testing.assert_array_equal(
                solver.data.state.bilateral_active_dim.numpy(),
                problem.data.njc.numpy(),
            )

            lambdas = extract_problem_vector(
                problem.delassus, solver.data.solution.lambdas.numpy(), only_active_dims=True
            )
            ccgo = problem.data.ccgo.numpy().astype(int)
            nc = problem.data.nc.numpy().astype(int)
            return [float(np.sum(lambdas[wid][ccgo[wid] + 2 : ccgo[wid] + 3 * nc[wid] : 3])) for wid in range(3)]

        normal_sums = solve_normal_sums()
        # Over-relaxed projected sweeps need not change reactions monotonically.
        self.assertGreater(abs(normal_sums[1] - normal_sums[0]), 1e-6)
        self.assertGreater(abs(normal_sums[2] - normal_sums[0]), 1e-6)

    def test_03d1_sparse_scc_honors_per_world_bilateral_intervals(self):
        """Restrict sparse bilateral re-solves to each world's configured interval."""
        for backend, ordering in (("LLTB", None), ("LDL", "meca"), ("LDL", "rcm")):
            with self.subTest(backend=backend, ordering=ordering):
                self._check_sparse_bilateral_intervals(backend, ordering)

    def _check_sparse_bilateral_intervals(self, backend, ordering):
        """Compare batched bilateral solve intervals against independent worlds for the selected backend."""
        builder = newton.ModelBuilder()
        builder.replicate(builder=basics.build_boxes_hinged(), copy_count=2)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=8,
            sparse=True,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        problem = _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
        configs = [
            kamino_config.SCCSolverConfig(
                max_alternating_iterations=3,
                bilateral_solve_interval=1,
                bilateral_solver_type=backend,
                bilateral_solver_kwargs={"ordering": ordering} if ordering else {},
            ),
            kamino_config.SCCSolverConfig(
                max_alternating_iterations=3,
                bilateral_solve_interval=99,
                bilateral_solver_type=backend,
                bilateral_solver_kwargs={"ordering": ordering} if ordering else {},
            ),
        ]
        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            problem=problem,
            config=configs,
            warmstart=WarmStartMode.NONE,
        )
        self.assertIsInstance(solver._bilateral_solver, LDLBlockSparseSolver if backend == "LDL" else LLTBlockedSolver)
        if ordering is not None:
            self.assertEqual(solver._bilateral_solver.ordering, ordering)
        active_dim_updates = []
        set_bilateral_active_dim = solver._sparse_path.set_bilateral_active_dim

        def record_bilateral_active_dim(problem: DualProblem, block_iteration: int) -> None:
            set_bilateral_active_dim(problem, block_iteration)
            active_dim_updates.append((block_iteration, solver.data.state.bilateral_active_dim.numpy().copy()))

        solver._sparse_path.set_bilateral_active_dim = record_bilateral_active_dim
        solver.coldstart()
        with (
            mock.patch.object(
                problem.delassus, "apply_jacobian_transpose", wraps=problem.delassus.apply_jacobian_transpose
            ) as body_products,
            mock.patch.object(
                solver._bilateral_solver, "solve", wraps=solver._bilateral_solver.solve
            ) as separate_bilateral_solves,
        ):
            solver.solve(problem)
        # Sweeps stay fused; only the final solution matvec applies J^T separately.
        self.assertEqual(body_products.call_count, 1)
        self.assertIs(body_products.call_args.args[1], problem.delassus._vec_temp_body_space)
        # LLTB fuses the CUDA solve; LDL uses its level-scheduled triangular solves.
        self.assertEqual(separate_bilateral_solves.call_count, 0 if self.device.is_cuda and backend == "LLTB" else 4)

        joint_dims = problem.data.njc.numpy()
        self.assertEqual([block_iteration for block_iteration, _ in active_dim_updates], [0, 1, -1])
        np.testing.assert_array_equal(
            active_dim_updates[0][1],
            np.array([joint_dims[0], 0], dtype=np.int32),
        )
        np.testing.assert_array_equal(active_dim_updates[1][1], active_dim_updates[0][1])
        np.testing.assert_array_equal(active_dim_updates[2][1], joint_dims)

        # Force the budget fallback on the same problem and heterogeneous
        # intervals, without allocating a contact-capacity-sized buffer.
        expected = solver.data.solution.lambdas.numpy().copy()
        with mock.patch("newton._src.solvers.kamino._src.solvers.scc.solver._MAX_CACHED_BILATERAL_COUPLING_ENTRIES", 0):
            fallback = SCCSolver(
                model=model,
                data=data,
                limits=limits,
                contacts=detector.contacts,
                jacobians=jacobians,
                problem=problem,
                config=configs,
                warmstart=WarmStartMode.NONE,
            )
            fallback.coldstart()
            launch = wp.launch

            def launch_one_warp(kernel, *args, **kwargs):
                # Exercise the large-batch schedule on this heterogeneous reference problem.
                if self.device.is_cuda and kernel is _solve_scc_sparse_inequalities_pgs:
                    worlds = kwargs["dim"] // kwargs["block_dim"]
                    kwargs["dim"] = worlds * 32
                    kwargs["block_dim"] = 32
                return launch(kernel, *args, **kwargs)

            with (
                mock.patch.object(
                    problem.delassus, "apply_jacobian_transpose", wraps=problem.delassus.apply_jacobian_transpose
                ) as body_products,
                mock.patch.object(wp, "launch", side_effect=launch_one_warp),
            ):
                fallback.solve(problem)
        self.assertEqual(fallback.data.state.bilateral_coupling.size, 1)
        # The LLTB CUDA inverse fuses RHS construction; other paths add four products.
        self.assertEqual(body_products.call_count, 1 if self.device.is_cuda and backend == "LLTB" else 5)
        self.assertIs(body_products.call_args.args[1], problem.delassus._vec_temp_body_space)
        np.testing.assert_array_equal(fallback.data.state.bilateral_active_dim.numpy(), joint_dims)
        np.testing.assert_allclose(fallback.data.solution.lambdas.numpy(), expected, atol=2e-5, rtol=2e-5)

    def test_03d1b_sparse_scc_rcm_honors_per_world_bilateral_intervals(self):
        """Restrict bilateral re-solves to each world's interval with the default RCM solver."""
        builder = newton.ModelBuilder()
        builder.replicate(builder=basics.build_boxes_hinged(), copy_count=2)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=8,
            sparse=True,
        )
        update_containers(model=model, data=data, state=state, limits=limits, detector=detector, jacobians=jacobians)
        problem = _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
        configs = [
            kamino_config.SCCSolverConfig(max_alternating_iterations=3, bilateral_solve_interval=1),
            kamino_config.SCCSolverConfig(max_alternating_iterations=3, bilateral_solve_interval=99),
        ]
        self.assertEqual(configs[0].bilateral_solver_type, "LLTBRCM")
        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            problem=problem,
            config=configs,
            warmstart=WarmStartMode.NONE,
        )
        self.assertIsInstance(solver._bilateral_solver, LLTBlockedRCMSolver)
        active_dim_updates = []
        set_bilateral_active_dim = solver._sparse_path.set_bilateral_active_dim

        def record_bilateral_active_dim(problem: DualProblem, block_iteration: int) -> None:
            set_bilateral_active_dim(problem, block_iteration)
            active_dim_updates.append((block_iteration, solver.data.state.bilateral_active_dim.numpy().copy()))

        solver._sparse_path.set_bilateral_active_dim = record_bilateral_active_dim
        solver.coldstart()
        solver.solve(problem)
        joint_dims = problem.data.njc.numpy()
        self.assertEqual([block_iteration for block_iteration, _ in active_dim_updates], [0, 1, -1])
        np.testing.assert_array_equal(active_dim_updates[0][1], np.array([joint_dims[0], 0], dtype=np.int32))
        np.testing.assert_array_equal(active_dim_updates[1][1], active_dim_updates[0][1])
        np.testing.assert_array_equal(active_dim_updates[2][1], joint_dims)
        self.assertTrue(np.all(np.isfinite(solver.data.solution.lambdas.numpy())))

    def test_03d2_scc_direct_block_finishes_with_bilateral_solve(self):
        """Recover a consistent bilateral solution after fused inequality iterations."""
        builder = basics.build_boxes_hinged()
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=8,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        self.assertGreater(int(detector.contacts.world_active_contacts.numpy()[0]), 0)

        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                tolerance=0.0,
                regularization=1e-5,
                max_alternating_iterations=3,
                inequality_sweeps_per_iteration=1,
                use_schur_complement=True,
            ),
            warmstart=WarmStartMode.NONE,
        )
        solver.reset()
        solver.coldstart()
        solver.solve(problem)
        v_plus = extract_problem_vector(problem.delassus, solver.data.solution.v_plus.numpy(), only_active_dims=True)[0]
        njc = int(problem.data.njc.numpy()[0])
        status = solver.data.status.numpy()[0]

        self.assertGreater(njc, 0)
        self.assertLess(float(np.max(np.abs(v_plus[:njc]))), 1e-6)
        self.assertLess(float(status["r_b"]), 1e-6)

        ncts = int(problem.data.dim.numpy()[0])
        original = get_matrix_block(0, problem.data.D.numpy(), [ncts])
        projected = get_matrix_block(0, solver.data.state.projected_D.numpy(), [ncts])
        self.assertGreater(float(np.max(np.abs(projected[njc:, njc:] - original[njc:, njc:]))), 1e-6)

    @unittest.skipUnless(wp.get_cuda_device_count(), "requires CUDA device")
    def test_03d3_scc_direct_block_reports_backend_iteration_contract(self):
        """Verify CPU budget reporting and CUDA adaptive iteration reporting."""
        config_kwargs = {
            "tolerance": 1.0e-4,
            "regularization": 1.0e-5,
            "max_alternating_iterations": 64,
            "inequality_sweeps_per_iteration": 1,
            "bilateral_solve_interval": 64,
            "use_schur_complement": True,
        }
        iterations = {}

        for device in (wp.get_device("cpu"), wp.get_cuda_devices()[0]):
            with self.subTest(device=str(device)):
                model = ModelKamino.from_newton(basics.build_boxes_hinged().finalize(device=device))
                model, data, state, limits, detector, jacobians = make_containers(
                    model=model,
                    max_world_contacts=8,
                    sparse=False,
                )
                update_containers(
                    model=model,
                    data=data,
                    state=state,
                    limits=limits,
                    detector=detector,
                    jacobians=jacobians,
                )
                problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
                solver = SCCSolver(
                    model=model,
                    data=data,
                    limits=limits,
                    contacts=detector.contacts,
                    jacobians=jacobians,
                    config=kamino_config.SCCSolverConfig(**config_kwargs),
                    warmstart=WarmStartMode.NONE,
                )
                # Dense coloring must not depend on the sparse execution helper.
                solver._sparse_path = None
                solver.reset()
                solver.coldstart()
                solver.solve(problem)
                status = solver.data.status.numpy()[0]
                self.assertEqual(int(status["converged"]), 1, msg=str(status))
                for residual in ("r_p", "r_d", "r_c", "r_b"):
                    self.assertLessEqual(float(status[residual]), config_kwargs["tolerance"])
                iterations["cuda" if device.is_cuda else "cpu"] = int(status["iterations"])

        iteration_budget = config_kwargs["max_alternating_iterations"]
        self.assertEqual(iterations["cpu"], iteration_budget)
        self.assertGreater(iterations["cuda"], 0)
        self.assertLess(iterations["cuda"], iteration_budget)

    def test_03e_scc_direct_block_no_unilateral_rows_reports_single_iteration(self):
        builder = basics.build_box_pendulum(ground=False)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=4,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )

        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        self.assertGreater(int(model.info.num_joint_bilateral_cts.numpy()[0]), 0)
        self.assertEqual(int(problem.data.nl.numpy()[0]), 0)
        self.assertEqual(int(problem.data.nc.numpy()[0]), 0)

        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                tolerance=1e-4,
                regularization=1e-5,
                max_alternating_iterations=7,
                inequality_sweeps_per_iteration=3,
            ),
            warmstart=WarmStartMode.NONE,
        )
        solver.reset()
        solver.coldstart()
        solver.solve(problem)
        status = solver.data.status.numpy()[0]
        self.assertEqual(int(status["converged"]), 1)
        self.assertEqual(int(status["iterations"]), 1)
        self.assertEqual(int(solver.data.state.bilateral_active_dim.numpy()[0]), 0)
        _check_solution_matches_dual_problem(self, problem, solver)

    def test_03f_scc_bilateral_only_solve_resets_stale_status(self):
        builder = basics.build_box_pendulum(ground=False)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=0,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=None,
            jacobians=jacobians,
        )

        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        self.assertGreater(int(model.info.num_joint_bilateral_cts.numpy()[0]), 0)
        self.assertEqual(int(problem.data.nl.numpy()[0]), 0)
        self.assertEqual(int(problem.data.nc.numpy()[0]), 0)

        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                tolerance=1e-4,
                regularization=1e-5,
                inequality_sweeps_per_iteration=5,
            ),
            warmstart=WarmStartMode.NONE,
        )
        solver.reset()
        solver.coldstart()
        wp.launch(
            kernel=_initialize_scc_status,
            dim=solver.size.num_worlds,
            inputs=[
                solver.data.config,
                solver.data.status,
            ],
            device=self.device,
        )
        self.assertEqual(int(solver.data.status.numpy()[0]["iterations"]), 5)

        solver.solve(problem)
        status = solver.data.status.numpy()[0]
        self.assertEqual(int(status["converged"]), 1)
        self.assertEqual(int(status["iterations"]), 1)
        _check_solution_matches_dual_problem(self, problem, solver)

    def test_03g_scc_inequality_coloring_separates_dynamic_conflicts(self):
        """Separate conflicting inequality endpoints while sharing safe colors."""
        problem_nbc = wp.array([0], dtype=wp.int32, device=self.device)
        problem_nl = wp.array([1], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([4], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        contact_bid_ab = wp.array(
            [
                wp.vec2i(0, -1),
                wp.vec2i(0, 1),
                wp.vec2i(2, -1),
                wp.vec2i(-1, -1),
                wp.vec2i(1, -1),
            ],
            dtype=wp.vec2i,
            device=self.device,
        )
        body_color_masks = wp.zeros(shape=3, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(shape=5, value=-1, dtype=wp.int32, device=self.device)
        inequality_num_colors = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(shape=5, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=6, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_color_mapped_scc_inequalities,
            dim=1,
            inputs=[
                problem_nbc,
                problem_nl,
                problem_nc,
                problem_uio,
                contact_bid_ab,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
            ],
            device=self.device,
        )
        colors = inequality_colors.numpy()
        num_colors = int(inequality_num_colors.numpy()[0])
        self.assertGreaterEqual(num_colors, 2)
        self.assertTrue(np.all(colors >= 0))
        self.assertNotEqual(colors[0], colors[1])
        self.assertNotEqual(colors[1], colors[4])
        self.assertLess(colors[3], num_colors)
        ids_by_color = inequality_ids_by_color.numpy()
        color_starts = inequality_color_starts.numpy()
        np.testing.assert_array_equal(np.sort(ids_by_color), np.arange(5))
        for color in range(num_colors):
            scheduled = ids_by_color[color_starts[color] : color_starts[color + 1]]
            self.assertTrue(np.all(colors[scheduled] == color))

    def test_03g1_scc_inequality_coloring_keeps_worlds_independent(self):
        """Color independent worlds concurrently without sharing body masks."""
        problem_nbc = wp.array([0, 0], dtype=wp.int32, device=self.device)
        problem_nl = wp.array([0, 0], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([2, 2], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0, 2], dtype=wp.int32, device=self.device)
        inequality_bodies = wp.array(
            [wp.vec2i(0, -1), wp.vec2i(0, -1), wp.vec2i(1, -1), wp.vec2i(1, -1)],
            dtype=wp.vec2i,
            device=self.device,
        )
        body_color_masks = wp.zeros(shape=2, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(shape=4, value=-1, dtype=wp.int32, device=self.device)
        inequality_num_colors = wp.zeros(shape=2, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(shape=4, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=6, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_color_mapped_scc_inequalities,
            dim=2,
            inputs=[
                problem_nbc,
                problem_nl,
                problem_nc,
                problem_uio,
                inequality_bodies,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(inequality_colors.numpy(), [0, 1, 0, 1])
        np.testing.assert_array_equal(inequality_num_colors.numpy(), [2, 2])
        np.testing.assert_array_equal(inequality_ids_by_color.numpy(), [0, 1, 0, 1])
        np.testing.assert_array_equal(inequality_color_starts.numpy(), [0, 1, 2, 0, 1, 2])

    def test_03g2_scc_inequality_coloring_handles_more_than_64_colors(self):
        """Preserve valid coloring when one body requires more than 64 colors."""
        num_inequalities = 66
        problem_nbc = wp.array([0], dtype=wp.int32, device=self.device)
        problem_nl = wp.array([0], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([num_inequalities], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        inequality_bodies = wp.array(
            [wp.vec2i(0, -1)] * num_inequalities,
            dtype=wp.vec2i,
            device=self.device,
        )
        body_color_masks = wp.zeros(shape=1, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(
            shape=num_inequalities,
            value=-1,
            dtype=wp.int32,
            device=self.device,
        )
        inequality_num_colors = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(shape=num_inequalities, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=num_inequalities + 1, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_color_mapped_scc_inequalities,
            dim=1,
            inputs=[
                problem_nbc,
                problem_nl,
                problem_nc,
                problem_uio,
                inequality_bodies,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(inequality_colors.numpy(), np.arange(num_inequalities))
        self.assertEqual(int(inequality_num_colors.numpy()[0]), num_inequalities)

        np.testing.assert_array_equal(inequality_ids_by_color.numpy(), np.arange(num_inequalities))
        np.testing.assert_array_equal(inequality_color_starts.numpy(), np.arange(num_inequalities + 1))

    def test_03g3_scc_ordered_contacts_follow_bounded_rows_and_limits(self):
        """Keep ordered contacts after bounded rows and joint limits."""
        contacts_model_active = wp.array([2], dtype=wp.int32, device=self.device)
        contacts_wid = wp.array([0, 0], dtype=wp.int32, device=self.device)
        contacts_cid = wp.array([0, 1], dtype=wp.int32, device=self.device)
        contacts_bid_ab = wp.array([wp.vec2i(0, -1), wp.vec2i(1, -1)], dtype=wp.vec2i, device=self.device)
        sorted_to_unsorted_map = wp.array([0, 1], dtype=wp.int32, device=self.device)
        contact_world_starts = wp.array([0, 2], dtype=wp.int32, device=self.device)
        body_inv_mass = wp.ones(shape=2, dtype=wp.float32, device=self.device)
        problem_nbc = wp.array([1], dtype=wp.int32, device=self.device)
        problem_nl = wp.array([1], dtype=wp.int32, device=self.device)
        problem_cio = wp.array([0], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        contact_indices = wp.full(shape=2, value=-1, dtype=wp.int32, device=self.device)
        inequality_bodies = wp.full(shape=4, value=wp.vec2i(-2, -2), dtype=wp.vec2i, device=self.device)
        inequality_order = wp.full(shape=5, value=-1, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_map_ordered_active_contacts,
            dim=2,
            inputs=[
                contacts_model_active,
                contacts_wid,
                contacts_cid,
                contacts_bid_ab,
                sorted_to_unsorted_map,
                contact_world_starts,
                body_inv_mass,
                problem_nbc,
                problem_nl,
                problem_cio,
                problem_uio,
                contact_indices,
                inequality_bodies,
                inequality_order,
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(contact_indices.numpy(), [0, 1])
        np.testing.assert_array_equal(inequality_bodies.numpy()[2:], [[0, -1], [1, -1]])
        np.testing.assert_array_equal(inequality_order.numpy()[2:4], [2, 3])

    def test_03g4_scc_coloring_separates_bounded_from_limit_conflicts(self):
        """Separate bounded and limit rows that share a dynamic body."""
        problem_nbc = wp.array([1], dtype=wp.int32, device=self.device)
        problem_nl = wp.array([2], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([0], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        inequality_bodies = wp.array(
            [wp.vec2i(0, -1), wp.vec2i(0, -1), wp.vec2i(5, -1)], dtype=wp.vec2i, device=self.device
        )
        body_color_masks = wp.zeros(shape=6, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(shape=3, value=-1, dtype=wp.int32, device=self.device)
        inequality_num_colors = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(shape=3, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=4, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_color_mapped_scc_inequalities,
            dim=1,
            inputs=[
                problem_nbc,
                problem_nl,
                problem_nc,
                problem_uio,
                inequality_bodies,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
            ],
            device=self.device,
        )

        colors = inequality_colors.numpy()
        self.assertNotEqual(colors[0], colors[1])
        self.assertEqual(colors[2], colors[0])
        np.testing.assert_array_equal(np.sort(inequality_ids_by_color.numpy()), np.arange(3))

    def test_03g5_scc_map_bounded_constraints_writes_joint_body_pairs(self):
        """Map mixed friction and effort rows in constraint order across worlds."""

        def ints(values):
            return wp.array(values, dtype=wp.int32, device=self.device)

        inequality_bodies = wp.full(shape=14, value=wp.vec2i(-5, -5), dtype=wp.vec2i, device=self.device)

        wp.launch(
            kernel=_map_bounded_constraints,
            dim=4,
            inputs=[
                ints([0, 0, 1, 1]),
                ints([-1, 0, -1, 2]),
                ints([0, 1, 2, 3]),
                ints([1, 1, 2, 0]),
                ints([1, 1, 0, 1]),
                ints([15, 16, 107, 109]),
                ints([17, 18, 109, 109]),
                ints([10, 100]),
                ints([5, 7]),
                ints([2, 9]),
                inequality_bodies,
            ],
            device=self.device,
        )

        expected = np.full((14, 2), -5, dtype=np.int32)
        expected[2:6] = [[-1, 0], [0, 1], [-1, 0], [0, 1]]
        expected[9:12] = [[-1, 2], [-1, 2], [2, 3]]
        np.testing.assert_array_equal(inequality_bodies.numpy(), expected)

    def test_03i_scc_coldstart_is_repeatable(self):
        """Repeat cold starts without clearing overwritten Schur workspace."""
        for sparse, schur in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(sparse=sparse, schur=schur):
                test = TestSetup(
                    builder_fn=basics.build_boxes_hinged,
                    max_world_contacts=8,
                    gravity=True,
                    perturb=True,
                    device=self.device,
                    sparse=sparse,
                )
                test.build()
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                ).scc
                config.use_schur_complement = schur
                solver = _solve_scc(test.model, test.problem, config=config, setup=test)
                first_lambdas = solver.data.solution.lambdas.numpy().copy()
                first_v_plus = solver.data.solution.v_plus.numpy().copy()
                first_status = solver.data.status.numpy().copy()

                test.build()
                response_arrays = ()
                before_reset = ()
                if schur:
                    state = solver.data.state
                    response_arrays = (
                        (state.bilateral_coupling, state.bilateral_response_factor, state.bilateral_response)
                        if sparse
                        else (state.projected_D,)
                    )
                    before_reset = tuple(array.numpy().copy() for array in response_arrays)
                solver.reset()
                # `reset()` only clears the persistent solution cache, and some workspace
                # arrays will not be reset by `coldstart()`. Poison these arrays to prove
                # that nothing downstream reads it before overwriting it.
                for array, before in zip(response_arrays, before_reset, strict=True):
                    np.testing.assert_array_equal(array.numpy(), before)
                    array.fill_(float("nan"))
                solver.coldstart()
                for array in response_arrays:
                    self.assertTrue(np.isnan(array.numpy()).all())
                solver.solve(test.problem)

                np.testing.assert_allclose(solver.data.solution.lambdas.numpy(), first_lambdas, rtol=0.0, atol=1e-6)
                # Dense CUDA matrix-vector accumulation can vary by a few float32 ULPs with
                # thread scheduling. Keep this tight enough to catch solver-state leakage while
                # allowing the two-ULP variation observed around velocities of magnitude 10.
                np.testing.assert_allclose(solver.data.solution.v_plus.numpy(), first_v_plus, rtol=0.0, atol=3e-6)
                status = solver.data.status.numpy()
                np.testing.assert_array_equal(status["converged"], first_status["converged"])
                np.testing.assert_array_equal(status["iterations"], first_status["iterations"])
                for residual in ("r_p", "r_d", "r_c", "r_b"):
                    np.testing.assert_allclose(status[residual], first_status[residual], rtol=1e-5, atol=1e-8)

    def test_03i2_dense_ldl_response_solves_only_coupling_columns(self):
        """Solve only the bilateral-unilateral coupling columns read by the dense projected operator."""
        test = TestSetup(
            builder_fn=basics.build_boxes_hinged,
            max_world_contacts=8,
            gravity=True,
            perturb=True,
            device=self.device,
            sparse=False,
        )
        test.build()
        calls = []
        solve_matrix = LDLBlockSparseSolver.solve_matrix

        def record(solver, b, x, **layout):
            calls.append(
                (b, {key: value.numpy().copy() for key, value in layout.items() if isinstance(value, wp.array)})
            )
            solve_matrix(solver, b, x, **layout)

        config = kamino_config.SCCSolverConfig(
            max_alternating_iterations=4, bilateral_solver_type="LDL", use_schur_complement=True
        )
        with mock.patch.object(LDLBlockSparseSolver, "solve_matrix", autospec=True, side_effect=record):
            solver = _solve_scc(test.model, test.problem, config=config, setup=test)

        state = solver.data.state
        response_calls = [layout for b, layout in calls if b is state.projected_D]
        self.assertEqual(len(response_calls), 1)
        layout = response_calls[0]
        dim, njc = test.problem.data.dim.numpy(), test.problem.data.njc.numpy()
        self.assertTrue(np.any((njc > 0) & (dim > njc)))
        np.testing.assert_array_equal(layout["offsets"], njc)
        np.testing.assert_array_equal(layout["strides"], dim)
        np.testing.assert_array_equal(layout["columns"], dim - njc)

    def test_03i3_sparse_ldl_response_skips_discarded_passes(self):
        """Match mixed compact/full LDL responses to dense references, including reuse and graph replay."""
        rng = np.random.default_rng(4925)
        basis = rng.normal(size=(8, 8))
        matrices = [
            (basis @ basis.T + 2.0 * np.eye(8)).astype(np.float32),
            np.array([[3.0, 0.7], [0.7, 2.5]], dtype=np.float32),
        ]
        right_hand_sides = [[rng.normal(size=shape).astype(np.float32) for shape in ((8, 2), (2, 4))] for _ in range(2)]
        # World 0 fits compact Schur; the coupled two-row world 1 must use a
        # full response. World 2 is inactive, with a reserved sentinel entry.
        njc, nu, capacity = [8, 2, 0], [2, 4, 0], [3, 4, 1]
        offsets = [0, 24, 32]
        block_rows = [[[0, 2, 5], [1, 3], [4, 6, 7]], [[0], [1]], [[0]]]
        block_edges = [[(0, 1), (1, 2), (0, 2)], [(0, 1)], []]
        for device in (wp.get_device("cpu"), *wp.get_cuda_devices()[:1]):

            def i32(values, device=device):
                """Copy the response layout to the selected device."""
                return wp.array(values, dtype=wp.int32, device=device)

            info = DenseSquareMultiLinearInfo()
            info.finalize([8, 2, 1], dtype=wp.float32, device=device)
            info.dim.assign(njc)
            scale = np.linspace(0.5, 1.6, info.total_vec_size).astype(np.float32)
            normalized = [
                a * scale[o : o + n, None] * scale[None, o : o + n]
                for a, o, n in zip(matrices, (0, 8), njc[:2], strict=True)
            ]
            matrix_rows = np.zeros(info.matrix_shape, dtype=np.float32)
            for world, a in enumerate(normalized):
                matrix_rows[world, : a.size] = a.ravel()
            matrix = wp.array(matrix_rows, device=device)
            state = SCCState()
            state.bilateral_response_mio = i32(offsets)
            state.bilateral_response_stride = i32(capacity)
            state.bilateral_preconditioner = wp.array(scale, device=device)
            state.bilateral_coupling = wp.zeros(33, device=device)
            state.bilateral_response_factor = wp.zeros(33, device=device)
            state.bilateral_response = wp.zeros(33, device=device)
            sparse_factor.allocate_response(state, 3, device)
            problem = SimpleNamespace(data=SimpleNamespace(dim=i32([10, 6, 0]), njc=i32(njc)))
            for ordering in ("meca", "rcm"):
                solver = LDLBlockSparseSolver(
                    operator=DenseLinearOperatorData(info=info, mat=matrix),
                    block_rows=block_rows,
                    block_edges=block_edges,
                    ordering=ordering,
                )
                solver.compute(matrix)
                path = SimpleNamespace(
                    bilateral_solver=solver,
                    data=SimpleNamespace(state=state),
                    size=SimpleNamespace(num_worlds=3, max_of_num_bilateral_joint_cts=max(njc)),
                    unilateral_strides_host=capacity,
                    device=device,
                )
                # Observe pass selection while every call performs the real solve.
                with (
                    mock.patch.object(solver, "solve_triangular", wraps=solver.solve_triangular) as triangular,
                    mock.patch.object(solver, "solve_diagonal", wraps=solver.solve_diagonal) as diagonal,
                ):
                    for compact in (False, True):
                        graph = None
                        triangular.reset_mock()
                        diagonal.reset_mock()
                        full_columns = [0 if compact else 2, 4, 0]
                        whitened_columns = [2 if compact else 0, 0, 0]
                        for rhs_index, rhs in enumerate(right_hand_sides):
                            with self.subTest(device=device, ordering=ordering, compact=compact, rhs=rhs_index):
                                strides = [2 if compact else capacity[0], capacity[1]]
                                coupling = np.full(33, -123.0, dtype=np.float32)
                                written = np.zeros(33, dtype=bool)
                                for b, offset, stride in zip(rhs, offsets[:2], strides, strict=True):
                                    rows, columns = b.shape
                                    coupling[offset : offset + rows * stride].reshape(rows, stride)[:, :columns] = b
                                    written[offset : offset + rows * stride].reshape(rows, stride)[:, :columns] = True
                                state.bilateral_coupling.assign(coupling)
                                state.bilateral_response.fill_(-321.0)
                                if graph is not None:
                                    wp.capture_launch(graph)
                                else:
                                    sparse_factor.response_sparse(path, problem, compact)
                                if device.is_cuda and graph is None:
                                    with wp.ScopedCapture(device=device) as capture:
                                        sparse_factor.response_sparse(path, problem, compact)
                                    graph = capture.graph
                                    wp.capture_launch(graph)
                                response = state.bilateral_response.numpy()
                                for world, (a, b, offset, stride) in enumerate(
                                    zip(matrices, rhs, offsets[:2], strides, strict=True)
                                ):
                                    actual = response[offset : offset + len(a) * stride].reshape(len(a), stride)[
                                        :, : b.shape[1]
                                    ]
                                    expected = np.linalg.solve(a.astype(np.float64), b)
                                    if compact and world == 0:
                                        actual, expected = actual.T @ actual, b.T @ expected
                                    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
                                np.testing.assert_array_equal(response[~written], -321.0)
                                np.testing.assert_array_equal(state.bilateral_response_columns.numpy(), nu)
                                np.testing.assert_array_equal(
                                    state.bilateral_response_full_columns.numpy(), full_columns
                                )
                                np.testing.assert_array_equal(
                                    state.bilateral_response_whitened_columns.numpy(), whitened_columns
                                )
                                for call in triangular.call_args_list:
                                    expected_columns = nu if call.kwargs["forward"] else full_columns
                                    np.testing.assert_array_equal(call.kwargs["columns"].numpy(), expected_columns)
                                for call in diagonal.call_args_list:
                                    expected_columns = (
                                        whitened_columns if call.kwargs.get("inverse_sqrt") else full_columns
                                    )
                                    np.testing.assert_array_equal(call.kwargs["columns"].numpy(), expected_columns)

    def test_04_scc_solve_active_joint_limit(self):
        """Resolve an active joint limit through the inequality solver."""
        builder = testing.build_unary_revolute_joint_test(limits=True, ground=False)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=0,
            sparse=False,
        )
        update_containers(model=model, data=data, state=state, limits=limits, detector=None, jacobians=None)

        q_j = data.joints.q_j.numpy()
        q_j[:] = 1.0
        data.joints.q_j.assign(q_j)
        limits.detect(q_j=data.joints.q_j)
        update_constraints_info(model=model, data=data)
        jacobians.build(model=model, data=data, limits=limits.data, contacts=None)
        self.assertGreater(int(limits.model_active_limits.numpy()[0]), 0)

        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        solver = _solve_scc(
            model,
            problem,
            config=kamino_config.SCCSolverConfig(
                max_alternating_iterations=32,
                inequality_sweeps_per_iteration=4,
                tolerance=1e-4,
                regularization=1e-5,
            ),
            setup=SimpleNamespace(data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians),
        )

        _assert_solver_status_converged(self, solver)
        iterations = int(solver.data.status.numpy()[0]["iterations"])
        self.assertEqual(
            iterations, solver.config[0].max_alternating_iterations * solver.config[0].inequality_sweeps_per_iteration
        )
        self.assertEqual(iterations, 128)
        _check_solution_matches_dual_problem(self, problem, solver)
        limit_offset = int(problem.data.lcgo.numpy()[0])
        limit_impulse = float(solver.data.solution.lambdas.numpy()[limit_offset])
        limit_velocity = float(solver.data.solution.v_plus.numpy()[limit_offset])
        self.assertGreater(limit_impulse, 1.0e-4)
        self.assertGreaterEqual(limit_velocity, -solver.config[0].tolerance)
        self.assertLessEqual(abs(limit_impulse * limit_velocity), solver.config[0].tolerance)

    def test_07_scc_singular_limit_rows_remain_finite(self):
        model, data, _state, limits, contacts = make_test_problem_fourbar(
            device=self.device,
            max_world_contacts=0,
            with_limits=True,
            with_contacts=False,
        )
        jacobians = DenseSystemJacobians(model=model, limits=limits, contacts=contacts)
        jacobians.build(model=model, data=data, limits=limits.data, contacts=None)
        self.assertGreater(int(limits.model_active_limits.numpy()[0]), 0)

        problem = _make_dense_dual_problem(model, data, limits, contacts, jacobians)
        solver = _solve_scc(
            model,
            problem,
            setup=SimpleNamespace(data=data, limits=limits, contacts=contacts, jacobians=jacobians),
        )

        status = solver.data.status.numpy()[0]
        self.assertEqual(int(status["converged"]), 0)
        _assert_solution_finite(self, solver)
        lambdas_np = extract_problem_vector(
            problem.delassus, solver.data.solution.lambdas.numpy(), only_active_dims=True
        )[0]
        limit_start = int(problem.data.lcgo.numpy()[0])
        limit_count = int(problem.data.nl.numpy()[0])
        limit_lambdas = lambdas_np[limit_start : limit_start + limit_count]
        self.assertLess(float(np.max(np.abs(limit_lambdas))), 1.0)

    def test_08_public_solver_short_rollout_with_scc(self):
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.default_shape_cfg.margin = 0.0
        builder.default_shape_cfg.gap = 0.0
        builder.begin_world()
        body = builder.add_link(
            label="link",
            mass=1.0,
            xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
        )
        builder.add_shape_box(label="box", body=body, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_revolute(
            label="hinge",
            parent=-1,
            child=body,
            axis=newton.Axis.Y,
            parent_xform=wp.transformf(wp.vec3f(0.0, 0.0, 1.0), wp.quat_identity(dtype=wp.float32)),
            child_xform=wp.transformf(wp.vec3f(0.0, 0.0, 0.0), wp.quat_identity(dtype=wp.float32)),
        )
        builder.add_articulation([joint])
        builder.end_world()
        model = builder.finalize(device=self.device)

        config = SolverKamino.Config(
            dynamics_solver="scc",
            scc=kamino_config.SCCSolverConfig(
                max_alternating_iterations=300,
                inequality_sweeps_per_iteration=1,
                tolerance=1e-4,
            ),
        )
        solver = SolverKamino(model, config=config)
        state_in = model.state()
        state_out = model.state()
        for _ in range(8):
            solver.step(state_in, state_out, control=None, contacts=None, dt=1e-3)
            state_in, state_out = state_out, state_in
        self.assertTrue(np.all(np.isfinite(state_in.body_q.numpy())))
        self.assertTrue(np.all(np.isfinite(state_in.body_qd.numpy())))
        self.assertIsInstance(solver._solver_kamino.solver_fd, SCCSolver)

    def test_08a_public_solver_heterogeneous_contact_rollout_with_scc(self):
        """Exercise bilateral backends in heterogeneous dense and sparse SCC rollouts."""
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        basics.make_basics_heterogeneous_builder(builder=builder, ground=True)
        model = builder.finalize(device=self.device, skip_validation_joints=True)

        for sparse, (bilateral_solver_type, ordering) in product(
            (False, True), (("LLTB", None), ("LLTBRCM", None), ("LDL", "meca"), ("LDL", "rcm"))
        ):
            with self.subTest(sparse=sparse, bilateral_solver_type=bilateral_solver_type, ordering=ordering):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(
                        bilateral_solver_type=bilateral_solver_type,
                        bilateral_solver_kwargs={"ordering": ordering} if ordering else {},
                    ),
                    sparse_dynamics=sparse,
                    sparse_jacobian=True,
                    use_collision_detector=True,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=64 * model.world_count,
                        max_contacts_per_world=64,
                        max_contacts_per_pair=16,
                    ),
                )
                solver = SolverKamino(model, config=config)
                state_in = model.state()
                state_out = model.state()
                control = model.control()

                contact_seen = False
                for _ in range(24):
                    solver.step(state_in, state_out, control=control, contacts=None, dt=1.0e-3)
                    state_in, state_out = state_out, state_in
                    contact_seen = contact_seen or bool(
                        np.any(solver._contacts_kamino.world_active_contacts.numpy() > 0)
                    )

                scc_solver = solver._solver_kamino.solver_fd
                status = scc_solver.data.status.numpy()
                self.assertTrue(contact_seen)
                self.assertTrue(np.all(np.isfinite(state_in.body_q.numpy())))
                self.assertTrue(np.all(np.isfinite(state_in.body_qd.numpy())))
                self.assertTrue(np.all(np.isfinite(status["r_p"])))
                self.assertTrue(np.all(np.isfinite(status["r_d"])))
                self.assertLess(float(np.max(np.abs(state_in.body_qd.numpy()))), 100.0)
                self.assertIsInstance(scc_solver, SCCSolver)
                backend_type = {
                    "LLTB": LLTBlockedSolver,
                    "LLTBRCM": LLTBlockedRCMSolver,
                    "LDL": LDLBlockSparseSolver,
                }[bilateral_solver_type]
                self.assertIsInstance(scc_solver._bilateral_solver, backend_type)
                if ordering is not None:
                    self.assertEqual(scc_solver._bilateral_solver.ordering, ordering)
                joint_dims = solver._solver_kamino._model.info.num_joint_bilateral_cts.numpy()
                self.assertTrue(np.any(joint_dims == 0))
                self.assertTrue(np.any(joint_dims > 0))
                if bilateral_solver_type != "LLTBRCM":
                    # LLTB pads joint-free worlds to one row; LLTBRCM uses a shared capacity stride.
                    np.testing.assert_array_equal(
                        scc_solver.data.bilateral_operator.info.dimensions,
                        np.maximum(joint_dims, 1),
                    )
                self.assertEqual(config.sparse_dynamics, sparse)
                self.assertTrue(config.sparse_jacobian)

    def test_03a_sparse_scc_bilateral_matvec_matches_full_rows(self):
        """Match nonempty bilateral rows and leave contact rows zero."""
        builder = basics.build_boxes_hinged()
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=8,
            sparse=True,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        self.assertGreater(int(detector.contacts.model_active_contacts.numpy()[0]), 0)

        problem = _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
        solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                tolerance=0.0,
                regularization=1e-5,
                max_alternating_iterations=1,
                inequality_sweeps_per_iteration=1,
            ),
            warmstart=WarmStartMode.NONE,
        )
        solver.reset()

        lambdas = np.linspace(-0.25, 0.5, problem.data.v_f.shape[0], dtype=np.float32)
        solver.data.solution.lambdas.assign(lambdas)

        full = wp.zeros_like(problem.data.v_f)
        problem.delassus.matvec(solver.data.solution.lambdas, full, solver.all_worlds_mask)
        full_np = full.numpy()

        _sparse_bilateral_matvec(solver._sparse_path, problem)
        joint_np = solver.data.state.v_aug.numpy()

        dim = int(problem.data.dim.numpy()[0])
        njc = int(problem.data.njc.numpy()[0])
        self.assertGreater(njc, 0)
        self.assertGreater(dim, njc)
        np.testing.assert_allclose(joint_np[:njc], full_np[:njc], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(joint_np[njc:dim], 0.0)

    def test_05_scc_solve_multi_world_contacts(self):
        builder = newton.ModelBuilder()
        builder.replicate(builder=basics.build_box_on_plane(ground=True), copy_count=4)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=4,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        self.assertTrue(np.all(detector.contacts.world_active_contacts.numpy() > 0))

        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        solver = _solve_scc(
            model,
            problem,
            setup=SimpleNamespace(data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians),
        )

        _assert_solver_status_converged(self, solver)
        _check_solution_matches_dual_problem(self, problem, solver)

    def test_05a_scc_maps_packed_multiworld_contacts(self):
        """Verify dense and sparse SCC map packed contacts to raw topology."""
        for sparse in (False, True):
            builder = newton.ModelBuilder()
            builder.replicate(builder=basics.build_box_on_plane(ground=True), copy_count=8)
            model = ModelKamino.from_newton(builder.finalize(device=self.device))
            model, data, state, limits, detector, jacobians = make_containers(
                model=model,
                max_world_contacts=4,
                sparse=sparse,
            )
            update_containers(
                model=model,
                data=data,
                state=state,
                limits=limits,
                detector=detector,
                jacobians=jacobians,
            )
            problem = (
                _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
                if sparse
                else _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
            )
            solver = SCCSolver(
                model=model,
                data=data,
                limits=limits,
                contacts=detector.contacts,
                jacobians=jacobians,
                config=kamino_config.SCCSolverConfig(
                    max_alternating_iterations=100,
                    inequality_sweeps_per_iteration=1,
                    tolerance=1e-5,
                ),
                warmstart=WarmStartMode.NONE,
            )
            solver.coldstart()
            solver.solve(problem)

            contact_indices = solver.data.state.contact_indices.numpy()
            contact_wid = detector.contacts.wid.numpy()
            contact_cid = detector.contacts.cid.numpy()
            problem_nc = problem.data.nc.numpy()
            problem_cio = problem.data.cio.numpy()
            for wid, nc in enumerate(problem_nc):
                for cid in range(int(nc)):
                    raw_contact = int(contact_indices[int(problem_cio[wid]) + cid])
                    self.assertGreaterEqual(raw_contact, 0)
                    self.assertEqual(int(contact_wid[raw_contact]), wid)
                    self.assertEqual(int(contact_cid[raw_contact]), cid)

            _assert_solver_status_converged(self, solver)

    def test_05b_scc_five_box_stack_converges_within_budget(self):
        """Converge a coupled five-box stack in dense and sparse modes."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                builder = newton.ModelBuilder()
                builder.replicate(builder=_build_five_box_stack(), copy_count=4)
                model = ModelKamino.from_newton(builder.finalize(device=self.device))
                model, data, state, limits, detector, jacobians = make_containers(
                    model=model,
                    max_world_contacts=64,
                    sparse=sparse,
                    dt=1.0e-3,
                )
                update_containers(model, data, state, limits, detector, jacobians)
                # The unified collision pipeline reduces each coincident box-box face
                # interface to its 4 corner contacts (5 interfaces x 4 = 20).
                self.assertTrue(np.all(detector.contacts.world_active_contacts.numpy() == 20))

                problem = (
                    _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
                    if sparse
                    else _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
                )
                low_budget_solver = _solve_scc(
                    model,
                    problem,
                    config=kamino_config.SCCSolverConfig(
                        max_alternating_iterations=20,
                        inequality_sweeps_per_iteration=1,
                        tolerance=0.0,
                        regularization=1.0e-6,
                    ),
                    setup=SimpleNamespace(
                        data=data,
                        limits=limits,
                        contacts=detector.contacts,
                        jacobians=jacobians,
                    ),
                )
                low_budget_dual_residual = float(low_budget_solver.data.status.numpy()[0]["r_d"])
                self.assertLess(low_budget_dual_residual, 7.0e-4)

                default_solver = _solve_scc(
                    model,
                    problem,
                    config=kamino_config.SCCSolverConfig(
                        tolerance=0.0,
                        regularization=1.0e-6,
                    ),
                    setup=SimpleNamespace(
                        data=data,
                        limits=limits,
                        contacts=detector.contacts,
                        jacobians=jacobians,
                    ),
                )
                default_dual_residual = float(default_solver.data.status.numpy()[0]["r_d"])
                self.assertLess(default_dual_residual, 0.6 * low_budget_dual_residual)

                solver = _solve_scc(
                    model,
                    problem,
                    config=kamino_config.SCCSolverConfig(
                        max_alternating_iterations=100,
                        inequality_sweeps_per_iteration=1,
                        tolerance=1.0e-5,
                        regularization=1.0e-6,
                    ),
                    setup=SimpleNamespace(
                        data=data,
                        limits=limits,
                        contacts=detector.contacts,
                        jacobians=jacobians,
                    ),
                )

                _assert_solver_status_converged(self, solver)
                _check_solution_matches_dual_problem(self, problem, solver)

                contact_indices = solver.data.state.contact_indices.numpy()
                contact_bodies = detector.contacts.bid_AB.numpy()
                lambdas = solver.data.solution.lambdas.numpy()
                problem_nc = problem.data.nc.numpy()
                problem_cio = problem.data.cio.numpy()
                problem_ccgo = problem.data.ccgo.numpy()
                problem_vio = problem.data.vio.numpy()
                expected_ground_impulse = 5.0 * 9.81e-3
                expected_total_impulse = 15.0 * 9.81e-3
                for world, contact_count in enumerate(problem_nc):
                    count = int(contact_count)
                    contact_offset = int(problem_cio[world])
                    constraint_offset = int(problem_vio[world] + problem_ccgo[world])
                    raw_contacts = contact_indices[contact_offset : contact_offset + count]
                    bodies = contact_bodies[raw_contacts]
                    normal_impulses = lambdas[constraint_offset + 2 : constraint_offset + 3 * count : 3]
                    ground_contacts = np.any(bodies == -1, axis=1)
                    self.assertAlmostEqual(
                        float(np.sum(normal_impulses[ground_contacts])),
                        expected_ground_impulse,
                        delta=0.02 * expected_ground_impulse,
                    )
                    self.assertAlmostEqual(
                        float(np.sum(normal_impulses)),
                        expected_total_impulse,
                        delta=0.02 * expected_total_impulse,
                    )

    def test_05b2_scc_reduced_kapla_tower_remains_stable(self):
        """Keep a six-layer plank tower stable in dense and sparse modes."""
        builder, bodies, initial_positions = _build_reduced_kapla_tower()
        model = builder.finalize(device=self.device)
        dt = 1.0e-3
        steps = 50
        final_positions = []

        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=512,
                        max_contacts_per_world=512,
                        max_contacts_per_pair=8,
                    ),
                )
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                if self.device.is_cuda and wp.is_mempool_enabled(self.device):
                    with wp.ScopedCapture(self.device) as capture:
                        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                        solver.step(state_1, state_0, control=None, contacts=None, dt=dt)
                    for _ in range((steps - 2) // 2):
                        wp.capture_launch(capture.graph)
                else:
                    for _ in range(steps):
                        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                        state_0, state_1 = state_1, state_0

                _assert_solver_status_converged(self, solver._solver_kamino.solver_fd)
                positions = state_0.body_q.numpy()[bodies, :3]
                velocities = state_0.body_qd.numpy()[bodies]
                drop = initial_positions[:, 2] - positions[:, 2]
                horizontal_drift = np.linalg.norm(positions[:, :2] - initial_positions[:, :2], axis=1)

                contact_count = int(solver._contacts_kamino.world_active_contacts.numpy()[0])
                self.assertGreater(contact_count, len(bodies))
                self.assertLess(contact_count, 512)
                self.assertTrue(np.all(np.isfinite(positions)))
                self.assertTrue(np.all(np.isfinite(velocities)))
                self.assertLess(float(np.max(drop)), 0.015)
                self.assertLess(float(np.max(horizontal_drift)), 0.01)
                final_positions.append(positions)

        if len(final_positions) == 2:
            np.testing.assert_allclose(final_positions[0], final_positions[1], rtol=0.0, atol=2.0e-3)

    def test_05c_scc_high_mass_ratio_stack_supports_weight(self):
        """Support a 100:1 sphere stack accurately in dense and sparse modes."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                model = ModelKamino.from_newton(_build_high_mass_ratio_sphere_stack().finalize(device=self.device))
                model, data, state, limits, detector, jacobians = make_containers(
                    model=model,
                    max_world_contacts=4,
                    sparse=sparse,
                    dt=1.0e-3,
                )
                update_containers(model, data, state, limits, detector, jacobians)
                self.assertEqual(int(detector.contacts.world_active_contacts.numpy()[0]), 2)

                problem = (
                    _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
                    if sparse
                    else _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
                )
                solver = _solve_scc(
                    model,
                    problem,
                    config=kamino_config.SCCSolverConfig(
                        max_alternating_iterations=500,
                        inequality_sweeps_per_iteration=1,
                        tolerance=1.0e-4,
                        regularization=1.0e-6,
                    ),
                    setup=SimpleNamespace(
                        data=data,
                        limits=limits,
                        contacts=detector.contacts,
                        jacobians=jacobians,
                    ),
                )
                _assert_solver_status_converged(self, solver)

                contact_indices = solver.data.state.contact_indices.numpy()
                contact_bodies = detector.contacts.bid_AB.numpy()[contact_indices[:2]]
                normal_impulses = solver.data.solution.lambdas.numpy()[2:6:3]
                ground_contact = np.any(contact_bodies == -1, axis=1)
                expected_ground_impulse = 101.0 * 9.81e-3
                expected_pair_impulse = 100.0 * 9.81e-3
                self.assertAlmostEqual(
                    float(normal_impulses[ground_contact][0]),
                    expected_ground_impulse,
                    delta=0.02 * expected_ground_impulse,
                )
                self.assertAlmostEqual(
                    float(normal_impulses[~ground_contact][0]),
                    expected_pair_impulse,
                    delta=0.02 * expected_pair_impulse,
                )

    def test_05d_scc_colors_contacts_with_joint_limits(self):
        """Solve contacts and joint limits through one colored inequality path."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                builder = _build_five_box_stack()
                testing.build_unary_revolute_joint_test(
                    builder=builder,
                    z_offset=5.0,
                    new_world=False,
                    limits=True,
                    ground=False,
                )
                model = ModelKamino.from_newton(builder.finalize(device=self.device))
                model, data, state, limits, detector, jacobians = make_containers(
                    model=model,
                    max_world_contacts=64,
                    sparse=sparse,
                    dt=1.0e-3,
                )
                update_containers(
                    model=model,
                    data=data,
                    state=state,
                    limits=limits,
                    detector=detector,
                    jacobians=jacobians,
                )
                joint_q = data.joints.q_j.numpy()
                # Revolute joint is the *last* joint of the model; locate its
                # coordinate via `coords_offset`.
                revolute_q_offset = int(model.joints.coords_offset.numpy()[-2])
                joint_q[revolute_q_offset] = 1.0
                data.joints.q_j.assign(joint_q)
                limits.detect(q_j=data.joints.q_j)
                update_constraints_info(model=model, data=data)
                jacobians.build(model=model, data=data, limits=limits.data, contacts=detector.contacts)
                if sparse:
                    problem = _make_sparse_dual_problem(model, data, limits, detector.contacts, jacobians)
                else:
                    problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
                solver = _solve_scc(
                    model,
                    problem,
                    config=kamino_config.SCCSolverConfig(
                        max_alternating_iterations=64,
                        inequality_sweeps_per_iteration=1,
                        tolerance=1.0e-5,
                        regularization=1.0e-6,
                    ),
                    setup=SimpleNamespace(data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians),
                )

                max_limits = model.info.max_limits.numpy()
                max_contacts = model.info.max_contacts.numpy()
                expected_unilateral_rows = int(np.max(max_limits + 3 * max_contacts))
                self.assertGreater(expected_unilateral_rows, 64)
                self.assertEqual(solver._max_unilateral_rows, expected_unilateral_rows)
                self.assertEqual(int(limits.model_active_limits.numpy()[0]), 1)
                self.assertEqual(int(detector.contacts.world_active_contacts.numpy()[0]), 20)
                self.assertGreater(int(solver.data.state.inequality_num_colors.numpy()[0]), 0)

                count = int(problem.data.nc.numpy()[0])
                raw_contacts = solver.data.state.contact_indices.numpy()[:count]
                contact_bodies = detector.contacts.bid_AB.numpy()[raw_contacts]
                constraint_offset = int(problem.data.vio.numpy()[0] + problem.data.ccgo.numpy()[0])
                normal_impulses = solver.data.solution.lambdas.numpy()[
                    constraint_offset + 2 : constraint_offset + 3 * count : 3
                ]
                ground_contacts = np.any(contact_bodies == -1, axis=1)
                self.assertAlmostEqual(float(np.sum(normal_impulses[ground_contacts])), 5.0 * 9.81e-3, delta=1.0e-3)
                self.assertAlmostEqual(float(np.sum(normal_impulses)), 15.0 * 9.81e-3, delta=3.0e-3)
                limit_offset = int(problem.data.lcgo.numpy()[0])
                limit_impulse = float(solver.data.solution.lambdas.numpy()[limit_offset])
                limit_velocity = float(solver.data.solution.v_plus.numpy()[limit_offset])
                self.assertGreater(limit_impulse, 1.0e-4)
                self.assertGreaterEqual(limit_velocity, -solver.config[0].tolerance)
                self.assertLessEqual(abs(limit_impulse * limit_velocity), solver.config[0].tolerance)

    def test_06_scc_warmstart_modes(self):
        builder = basics.build_box_on_plane()
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=4,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)

        internal_solver = _solve_scc(
            model,
            problem,
            warmstart=WarmStartMode.INTERNAL,
            setup=SimpleNamespace(data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians),
        )
        cold_iterations = int(internal_solver.data.status.numpy()[0]["iterations"])
        _assert_solver_status_converged(self, internal_solver)

        problem.build(model=model, data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians)
        internal_solver.warmstart(problem, model, data, limits, detector.contacts)
        internal_solver.solve(problem)
        _assert_solver_status_converged(self, internal_solver)
        self.assertLessEqual(int(internal_solver.data.status.numpy()[0]["iterations"]), cold_iterations)

        unpack_constraint_solutions(
            lambdas=internal_solver.data.solution.lambdas,
            v_plus=internal_solver.data.solution.v_plus,
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
        )
        container_solver = SCCSolver(
            model=model,
            data=data,
            limits=limits,
            contacts=detector.contacts,
            jacobians=jacobians,
            config=kamino_config.SCCSolverConfig(
                max_alternating_iterations=300,
                inequality_sweeps_per_iteration=1,
                tolerance=1e-4,
                regularization=1e-5,
            ),
            warmstart=WarmStartMode.CONTAINERS,
        )
        problem.build(model=model, data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians)
        container_solver.warmstart(problem, model, data, limits, detector.contacts)
        container_solver.solve(problem)
        _assert_solver_status_converged(self, container_solver)
        _check_solution_matches_dual_problem(self, problem, container_solver)

    def test_06a_scc_masked_reset_preserves_unselected_worlds(self):
        builder = newton.ModelBuilder()
        builder.replicate(basics.build_box_on_plane(ground=True), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.device))
        model, data, state, limits, detector, jacobians = make_containers(
            model=model,
            max_world_contacts=4,
            sparse=False,
        )
        update_containers(
            model=model,
            data=data,
            state=state,
            limits=limits,
            detector=detector,
            jacobians=jacobians,
        )
        problem = _make_dense_dual_problem(model, data, limits, detector.contacts, jacobians)
        solver = _solve_scc(
            model,
            problem,
            setup=SimpleNamespace(data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians),
        )
        lambdas_before = solver.data.solution.lambdas.numpy().copy()
        v_plus_before = solver.data.solution.v_plus.numpy().copy()

        world_mask = wp.array([False, True, False], dtype=wp.bool, device=self.device)
        solver.reset(problem=problem, world_mask=world_mask)

        lambdas_after = extract_problem_vector(
            problem.delassus, solver.data.solution.lambdas.numpy(), only_active_dims=False
        )
        v_plus_after = extract_problem_vector(
            problem.delassus, solver.data.solution.v_plus.numpy(), only_active_dims=False
        )
        lambdas_before = extract_problem_vector(problem.delassus, lambdas_before, only_active_dims=False)
        v_plus_before = extract_problem_vector(problem.delassus, v_plus_before, only_active_dims=False)
        np.testing.assert_array_equal(lambdas_after[0], lambdas_before[0])
        np.testing.assert_array_equal(lambdas_after[2], lambdas_before[2])
        np.testing.assert_array_equal(v_plus_after[0], v_plus_before[0])
        np.testing.assert_array_equal(v_plus_after[2], v_plus_before[2])
        np.testing.assert_array_equal(lambdas_after[1], np.zeros_like(lambdas_after[1]))
        np.testing.assert_array_equal(v_plus_after[1], np.zeros_like(v_plus_after[1]))

    def test_12_scc_opening_contact_releases_warmstarted_force(self):
        radius = 0.1
        separation = 0.005
        gap = 0.03
        z = radius + separation

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(gap=gap, margin=0.0)
        body = builder.add_link(
            xform=wp.transform(p=wp.vec3(0.0, 0.0, z), q=wp.quat_identity()),
            mass=1.0,
        )
        builder.add_shape_sphere(body=body, radius=radius, cfg=shape_cfg)
        joint = builder.add_joint_prismatic(
            parent=-1,
            child=body,
            axis=newton.Axis.Z,
            parent_xform=wp.transform(p=wp.vec3(0.0, 0.0, z), q=wp.quat_identity()),
            child_xform=wp.transform_identity(),
            limit_lower=-10.0,
            limit_upper=10.0,
        )
        builder.add_articulation([joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)

        joint_qd = model.joint_qd.numpy()
        joint_qd[:] = 1.0
        model.joint_qd.assign(joint_qd)

        state_0 = model.state()
        state_1 = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        config = SolverKamino.Config(
            use_collision_detector=True,
            collision_detector=kamino_config.CollisionDetectorConfig(
                max_contacts_per_world=8,
                max_contacts_per_pair=8,
                default_gap=gap,
            ),
            dynamics_solver="scc",
            scc=kamino_config.SCCSolverConfig(
                tolerance=1e-5,
                regularization=1e-5,
                max_alternating_iterations=32,
                inequality_sweeps_per_iteration=4,
            ),
        )
        solver = SolverKamino(model, config=config)

        solver.step(state_0, state_1, control=None, contacts=None, dt=1e-3)
        self.assertEqual(int(solver._contacts_kamino.model_active_contacts.numpy()[0]), 1)

        cache = solver._solver_kamino._ws_contacts.cache
        self.assertIsNotNone(cache)
        reaction = cache.reaction.numpy()
        reaction[:, :] = 0.0
        reaction[0, 2] = 10000.0
        cache.reaction.assign(reaction)
        velocity = cache.velocity.numpy()
        velocity[:, :] = 0.0
        cache.velocity.assign(velocity)

        solver.step(state_1, state_0, control=None, contacts=None, dt=1e-3)

        contact_count = int(solver._contacts_kamino.model_active_contacts.numpy()[0])
        gaps = solver._contacts_kamino.gapfunc.numpy()[:contact_count, 3]
        contact_velocity = solver._contacts_kamino.velocity.numpy()[:contact_count, 2]
        contact_reaction = solver._contacts_kamino.reaction.numpy()[:contact_count, 2]
        opening = (gaps > 0.0) & (contact_velocity > 0.0)

        self.assertTrue(np.any(opening))
        self.assertLess(float(np.max(np.abs(contact_reaction[opening]))), 1e-3)
        self.assertLess(float(abs(state_0.body_qd.numpy()[0, 2])), 2.0)
        self.assertEqual(int(solver.status.numpy()[0]["converged"]), 1)

    def test_03h_scc_canonical_contact_solution_metrics(self):
        for builder_fn, max_world_contacts in (
            (basics.build_box_on_plane, 4),
            (basics.build_boxes_hinged, 8),
        ):
            for sparse in (False, True):
                with self.subTest(builder=builder_fn.__name__, sparse=sparse):
                    test = TestSetup(
                        builder_fn=builder_fn,
                        max_world_contacts=max_world_contacts,
                        gravity=True,
                        perturb=True,
                        device=self.device,
                        sparse=sparse,
                    )
                    test.build()
                    config = SolverKamino.Config(
                        dynamics_solver="scc",
                        sparse_dynamics=sparse,
                        sparse_jacobian=sparse,
                    ).scc
                    solver = _solve_scc(test.model, test.problem, config=config, setup=test)
                    solution_metrics = _evaluate_solution_metrics(test, solver)

                    _assert_solution_finite(self, solver)
                    for name, value in solution_metrics.items():
                        self.assertTrue(np.isfinite(value), msg=f"{name}={value}")

                    # SCC trades some contact accuracy for throughput, but its
                    # solution must still satisfy dynamics and cone feasibility.
                    self.assertLess(solution_metrics["r_eom"], 1.0e-4, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_kinematics"], 1.0e-4, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_cts_joints"], 1.0e-4, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_cts_contacts"], 1.0e-4, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_v_plus"], 1.0e-4, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_ncp_primal"], 1.0e-4, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_ncp_dual"], 1.0e-2, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_ncp_compl"], 1.0e-2, msg=str(solution_metrics))
                    self.assertLess(solution_metrics["r_vi_natmap"], 1.0e-2, msg=str(solution_metrics))

    def test_08c_scc_zero_friction_preserves_tangent_momentum(self):
        """Preserve horizontal momentum exactly when Coulomb friction is zero."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, gap=0.0, margin=0.0)
        body = builder.add_link(
            xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
            mass=1.0,
        )
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)

        initial_speed = 3.0
        for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
            with self.subTest(sparse=sparse, unilateral_solver=unilateral_solver):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16,
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                joint_qd = state_0.joint_qd.numpy()
                joint_qd[0] = initial_speed
                state_0.joint_qd.assign(joint_qd)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                velocities = []
                max_tangent_impulse = 0.0
                contact_seen = False
                for _ in range(50):
                    solver.step(state_0, state_1, control=None, contacts=None, dt=1.0e-3)
                    state_0, state_1 = state_1, state_0
                    velocities.append(float(state_0.body_qd.numpy()[body, 0]))

                    solver_kamino = solver._solver_kamino
                    problem = solver_kamino._problem_fd
                    solver_scc = solver_kamino.solver_fd
                    contact_count = int(solver._contacts_kamino.world_active_contacts.numpy()[0])
                    contact_seen = contact_seen or contact_count > 0
                    constraint_offset = int(problem.data.vio.numpy()[0] + problem.data.ccgo.numpy()[0])
                    contact_lambdas = solver_scc.data.solution.lambdas.numpy()[
                        constraint_offset : constraint_offset + 3 * contact_count
                    ].reshape((-1, 3))
                    if contact_count > 0:
                        max_tangent_impulse = max(
                            max_tangent_impulse,
                            float(np.max(np.abs(contact_lambdas[:, :2]))),
                        )

                self.assertTrue(contact_seen)
                if unilateral_solver == "pgs":
                    self.assertGreater(int(solver_scc.data.state.inequality_num_colors.numpy()[0]), 0)
                np.testing.assert_allclose(velocities, initial_speed, rtol=0.0, atol=1.0e-6)
                self.assertLessEqual(max_tangent_impulse, 1.0e-8)

    def test_08d_scc_kinetic_friction_matches_coulomb_deceleration(self):
        """Match analytic Coulomb deceleration for a sliding box."""
        friction = 0.5
        initial_speed = 3.0
        dt = 2.0e-3
        steps = 50

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=friction, gap=0.0, margin=0.0)
        body = builder.add_link(
            xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
            mass=1.0,
        )
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)

        expected_speeds = initial_speed - friction * 9.81 * dt * np.arange(1, steps + 1)
        for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
            with self.subTest(sparse=sparse, unilateral_solver=unilateral_solver):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16,
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                # Resolve the correction for the analytical velocity/distance checks.
                config.scc.apgd.max_nonlinear_corrections = 8
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                joint_qd = state_0.joint_qd.numpy()
                joint_qd[0] = initial_speed
                state_0.joint_qd.assign(joint_qd)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                measured_speeds = []
                for _ in range(steps):
                    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                    state_0, state_1 = state_1, state_0
                    measured_speeds.append(float(state_0.body_qd.numpy()[body, 0]))

                self.assertGreater(int(solver._contacts_kamino.world_active_contacts.numpy()[0]), 0)
                np.testing.assert_allclose(measured_speeds, expected_speeds, rtol=0.0, atol=1.0e-4)

    def test_08d2_scc_friction_sweep_matches_speed_and_distance(self):
        """Match analytic sliding speed and distance across friction values."""
        initial_speed = 3.0
        dt = 2.0e-3
        steps = 50
        frictions = (0.1, 0.3, 0.8)

        # One world per friction value, so each solver configuration steps the whole sweep once.
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        bodies = []
        for friction in frictions:
            world = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverKamino.register_custom_attributes(world)
            shape_cfg = newton.ModelBuilder.ShapeConfig(mu=friction, gap=0.0, margin=0.0)
            body = world.add_link(
                xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
                mass=1.0,
            )
            world.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg, label=f"box_mu_{friction}")
            joint = world.add_joint_free(parent=-1, child=body)
            world.add_articulation([joint])
            world.add_ground_plane(cfg=shape_cfg)
            bodies.append(builder.body_count)
            builder.add_world(world)
        model = builder.finalize(device=self.device)

        for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
            with self.subTest(sparse=sparse, unilateral_solver=unilateral_solver):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16 * len(frictions),
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                # Resolve the correction for the analytical velocity/distance checks.
                config.scc.apgd.max_nonlinear_corrections = 8
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                joint_qd = state_0.joint_qd.numpy().reshape(len(frictions), -1).copy()
                joint_qd[:, 0] = initial_speed
                state_0.joint_qd.assign(joint_qd.reshape(-1))
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                for _ in range(steps):
                    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                    state_0, state_1 = state_1, state_0

                active_contacts = solver._contacts_kamino.world_active_contacts.numpy()
                positions = state_0.body_q.numpy()
                velocities = state_0.body_qd.numpy()
                for world_index, (friction, body) in enumerate(zip(frictions, bodies, strict=True)):
                    with self.subTest(friction=friction):
                        expected_speed = initial_speed - friction * 9.81 * dt * steps
                        expected_distance = (
                            initial_speed * dt * steps - friction * 9.81 * dt * dt * steps * (steps + 1) / 2.0
                        )
                        self.assertGreater(int(active_contacts[world_index]), 0)
                        self.assertAlmostEqual(float(velocities[body, 0]), expected_speed, delta=1.0e-4)
                        self.assertAlmostEqual(float(positions[body, 0]), expected_distance, delta=1.0e-5)

    def test_material_pair_friction_overrides_all_contact_paths(self):
        """Apply material-pair friction to sliding contacts and restitution through every collision path."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        expected_friction = np.array([0.0, 0.125, 0.25, 0.75, 0.625], dtype=np.float32)
        for case, (mu, self_pair, unassigned, copies) in enumerate(
            (
                (0.0, False, False, 2),
                (0.25, True, False, 1),
                (None, True, False, 1),
                (0.0, False, True, 1),
            )
        ):
            world = newton.ModelBuilder(up_axis=newton.Axis.Z)
            box_material = world.add_material(f"box_{case}")
            ground_material = box_material if self_pair else world.add_material(f"ground_{case}")
            if mu is not None:
                world.set_material_pair(box_material, ground_material, mu=0.125)
                world.set_material_pair(
                    ground_material, box_material, mu=mu, restitution=0.25, mu_torsional=0.125, mu_rolling=0.25
                )

            shape_cfg = world.ShapeConfig(mu=0.5, gap=0.0, margin=0.0, material_id=box_material)
            body = world.add_link(xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()), mass=1.0)
            world.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
            joint = world.add_joint_free(parent=-1, child=body)
            world.add_articulation([joint])
            ground_cfg = shape_cfg.copy()
            ground_cfg.material_id = None if unassigned else ground_material
            ground_pose = wp.transformf((0.0, 0.0, -0.1), wp.quat_identity())
            world.add_shape_box(-1, xform=ground_pose, hx=1.0, hy=1.0, hz=0.1, cfg=ground_cfg)
            builder.replicate(world, copy_count=copies)

        model = builder.finalize(device=self.device, material_pairs_per_world=True)
        pair_column = model.get_material_pair_index(1, 0)
        self.assertEqual(pair_column, 0)
        self.assertEqual(model.shape_material_id.numpy()[model.body_shapes[0][0]], 0)
        self.assertEqual(model.shape_material_id.numpy()[model.body_shapes[1][0]], 0)
        dt = 2.0e-3
        steps = 10
        initial_speed = 3.0
        baseline_pairs = model.material_pair_values.numpy().copy()
        updated_pairs = baseline_pairs.copy()
        updated_pairs["mu"][1, pair_column] = 0.125
        for pipeline in (None, "primitive", "unified"):
            with self.subTest(pipeline=pipeline):
                model.material_pair_values.assign(baseline_pairs)
                model.shape_material_mu.fill_(0.5)
                model.shape_material_mu_static.fill_(0.5)
                config = SolverKamino.Config(dynamics_solver="scc", use_collision_detector=pipeline is not None)
                if pipeline is not None:
                    config.collision_detector = kamino_config.CollisionDetectorConfig(
                        pipeline=pipeline, max_contacts_per_world=16, max_contacts_per_pair=8
                    )
                solver = SolverKamino(model, config=config)
                model.material_pair_values.assign(updated_pairs)
                updated = np.full(model.shape_count, 0.625, dtype=np.float32)
                # Shapes sharing a named material can still have distinct fallback values.
                updated[model.body_shapes[3][0]] = 0.875
                model.shape_material_mu.assign(updated)
                model.shape_material_mu_static.assign(updated)
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

                state_in, state_out = model.state(), model.state()
                qd = state_in.joint_qd.numpy().reshape(-1, 6)
                qd[:, 0] = initial_speed
                state_in.joint_qd.assign(qd.reshape(-1))
                newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
                collision = newton.CollisionPipeline(model) if pipeline is None else None
                contacts = collision.contacts() if collision is not None else None
                for _ in range(steps):
                    if collision is not None:
                        collision.collide(state_in, contacts)
                    solver.step(state_in, state_out, control=None, contacts=contacts, dt=dt)
                    state_in, state_out = state_out, state_in

                resolved = solver._contacts_kamino
                self.assertTrue(np.all(resolved.world_active_contacts.numpy() > 0))
                count = int(resolved.model_active_contacts.numpy()[0])
                np.testing.assert_array_equal(
                    resolved.material.numpy()[:count, 0], expected_friction[resolved.wid.numpy()[:count]]
                )
                worlds = resolved.wid.numpy()[:count]
                overridden = worlds < 3
                np.testing.assert_array_equal(resolved.material.numpy()[:count, 1][overridden], 0.25)
                angular = resolved.angular_friction.numpy()[:count][overridden]
                np.testing.assert_array_equal(angular, np.tile([0.125, 0.25], (len(angular), 1)))
                expected_speed = initial_speed - expected_friction * 9.81 * dt * steps
                np.testing.assert_allclose(state_in.body_qd.numpy()[:, 0], expected_speed, rtol=0.0, atol=1.5e-3)

    def test_material_pair_without_assigned_shapes_uses_shape_friction(self):
        """Fall back to shape friction when pairs are configured but no shape uses a material."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        material = builder.add_material("unused")
        builder.set_material_pair(material, material, mu=0.0)
        shape_cfg = builder.ShapeConfig(mu=0.5, gap=0.0, margin=0.0)
        body = builder.add_link(xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        ground_pose = wp.transformf((0.0, 0.0, -0.1), wp.quat_identity())
        builder.add_shape_box(-1, xform=ground_pose, hx=1.0, hy=1.0, hz=0.1, cfg=shape_cfg)
        model = builder.finalize(device=self.device)

        for pipeline in ("primitive", "unified"):
            with self.subTest(pipeline=pipeline):
                config = SolverKamino.Config(dynamics_solver="scc", use_collision_detector=True)
                config.collision_detector = kamino_config.CollisionDetectorConfig(
                    pipeline=pipeline, max_contacts_per_world=16, max_contacts_per_pair=8
                )
                solver = SolverKamino(model, config=config)
                state_in, state_out = model.state(), model.state()
                solver.step(state_in, state_out, control=None, contacts=None, dt=2.0e-3)

                resolved = solver._contacts_kamino
                count = int(resolved.model_active_contacts.numpy()[0])
                self.assertGreater(count, 0)
                np.testing.assert_array_equal(resolved.material.numpy()[:count, 0], 0.5)

    def test_08d3_scc_friction_propagates_through_fixed_joint(self):
        """Converge articulated contact friction at a 2 kHz step rate."""
        friction = 0.2
        initial_speed = 3.0
        dt = 5.0e-4
        steps = 50

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=friction, gap=0.0, margin=0.0)
        contact_body = builder.add_link(
            xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
            mass=1.0,
        )
        carried_body = builder.add_link(
            xform=wp.transformf((0.0, 0.0, 0.2), wp.quat_identity()),
            mass=9.0,
            inertia=wp.mat33(np.eye(3) * 0.06),
        )
        builder.add_shape_box(body=contact_body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
        root_joint = builder.add_joint_free(parent=-1, child=contact_body)
        fixed_joint = builder.add_joint_fixed(
            parent=contact_body,
            child=carried_body,
            parent_xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
            child_xform=wp.transform_identity(),
        )
        builder.add_articulation([root_joint, fixed_joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)

        expected_speed = initial_speed - friction * 9.81 * dt * steps
        expected_distance = initial_speed * dt * steps - friction * 9.81 * dt * dt * steps * (steps + 1) / 2.0
        for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
            with self.subTest(sparse=sparse, unilateral_solver=unilateral_solver):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16,
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                joint_qd = state_0.joint_qd.numpy()
                joint_qd[0] = initial_speed
                state_0.joint_qd.assign(joint_qd)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                state_0, state_1 = state_1, state_0
                scc_solver = solver._solver_kamino.solver_fd
                first_sweeps = int(scc_solver.data.status.numpy()[0]["iterations"])
                _assert_solver_status_converged(self, scc_solver)
                for _ in range(1, steps):
                    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                    state_0, state_1 = state_1, state_0

                _assert_solver_status_converged(self, scc_solver)
                self.assertGreater(first_sweeps, 1)
                positions = state_0.body_q.numpy()
                velocities = state_0.body_qd.numpy()
                self.assertGreater(int(solver._contacts_kamino.world_active_contacts.numpy()[0]), 0)
                np.testing.assert_allclose(
                    velocities[[contact_body, carried_body], 0],
                    expected_speed,
                    rtol=0.0,
                    atol=5.0e-5,
                )
                np.testing.assert_allclose(
                    positions[[contact_body, carried_body], 0],
                    expected_distance,
                    rtol=0.0,
                    atol=1.25e-6,
                )
                self.assertAlmostEqual(
                    float(positions[carried_body, 2] - positions[contact_body, 2]),
                    0.1,
                    delta=2.5e-6,
                )
                self.assertLess(
                    float(np.linalg.norm(velocities[carried_body] - velocities[contact_body])),
                    2.5e-5,
                )

    def test_08d3a_dense_schur_matches_alternation_on_articulated_contacts(self):
        """Match converged alternation when friction acts on Schur-coupled contacts.

        Each sphere link touches the ground on its own, so its friction load must
        come from the Delassus normal diagonal, not from the Schur complement's.
        """
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverKamino.register_custom_attributes(builder)
        builder.add_ground_plane(cfg=shape_cfg)
        parent = builder.add_link(
            mass=0.1,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.018), wp.quat_identity()),
            inertia=wp.mat33(np.eye(3) * 1.0e-3),
            lock_inertia=True,
        )
        builder.add_shape_sphere(parent, radius=0.02, cfg=shape_cfg)
        joints = [builder.add_joint_free(parent)]
        for index in range(6):
            body = builder.add_link(
                mass=0.01, com=wp.vec3(0.05, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * 1.0e-3), lock_inertia=True
            )
            builder.add_shape_sphere(
                body, xform=wp.transform(wp.vec3(0.05, 0.0, 0.0), wp.quat_identity()), radius=0.02, cfg=shape_cfg
            )
            joints.append(
                builder.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                    axis=(newton.Axis.Z, newton.Axis.Y, newton.Axis.X)[index % 3],
                    armature=0.1,
                    friction=0.05,
                    effort_limit=1.0,
                    target_ke=100.0,
                    target_kd=10.0,
                    actuator_mode=newton.JointTargetMode.POSITION,
                )
            )
            parent = body
        builder.add_articulation(joints)
        model = builder.finalize(device=self.device)
        rng = np.random.default_rng(0)
        targets = rng.uniform(-0.3, 0.3, model.joint_coord_count)
        initial_qd = rng.uniform(-0.5, 0.5, model.joint_dof_count)

        def step(use_schur_complement: bool, max_alternating_iterations: int) -> np.ndarray:
            config = SolverKamino.Config(
                dynamics_solver="scc",
                use_fk_solver=False,
                sparse_jacobian=False,
                sparse_dynamics=False,
                use_collision_detector=True,
                scc=kamino_config.SCCSolverConfig(
                    use_schur_complement=use_schur_complement,
                    max_alternating_iterations=max_alternating_iterations,
                    tolerance=0.0,
                ),
            )
            solver = SolverKamino(model, config=config)
            state_in, state_out = model.state(), model.state()
            state_in.joint_qd.assign(initial_qd)
            newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
            control = model.control()
            control.joint_target_q.assign(targets)
            solver.step(state_in, state_out, control=control, contacts=None, dt=0.005)
            self.assertGreater(int(solver._contacts_kamino.world_active_contacts.numpy()[0]), 0)
            return state_out.joint_qd.numpy()

        reference = step(use_schur_complement=False, max_alternating_iterations=1000)
        schur = step(use_schur_complement=True, max_alternating_iterations=30)
        scale = np.max(np.abs(reference))
        np.testing.assert_allclose(schur / scale, reference / scale, rtol=0.0, atol=1.0e-3)

    def _step_articulated_bar_on_ground(
        self, use_schur_complement: bool, max_alternating_iterations: int, sparse: bool = False
    ) -> tuple[np.ndarray, np.ndarray, dict[int, list[int]]]:
        """Step a falling 4-sphere revolute bar and a free sphere once.

        Every bar contact carries the whole bar through the eliminated joint
        rows, although no two contacts share a body. Returns the joint
        velocities, the SCC body coloring nodes, and the dense contact colors
        keyed by body.
        """
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverKamino.register_custom_attributes(builder)
        builder.add_ground_plane(cfg=shape_cfg)
        parent = -1
        joints = []
        for index in range(4):
            body = builder.add_link(
                mass=0.1,
                xform=wp.transform(wp.vec3(0.1 * index, 0.0, 0.018), wp.quat_identity()),
                inertia=wp.mat33(np.eye(3) * 1.0e-3),
                lock_inertia=True,
            )
            builder.add_shape_sphere(body, radius=0.02, cfg=shape_cfg)
            if parent < 0:
                joints.append(builder.add_joint_free(body))
            else:
                joints.append(
                    builder.add_joint_revolute(
                        parent,
                        body,
                        parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                        axis=newton.Axis.Z,
                        effort_limit=1.0,
                    )
                )
            parent = body
        builder.add_articulation(joints)
        free_body = builder.add_body(
            mass=0.1,
            xform=wp.transform(wp.vec3(0.0, 1.0, 0.018), wp.quat_identity()),
            inertia=wp.mat33(np.eye(3) * 1.0e-3),
            lock_inertia=True,
        )
        builder.add_shape_sphere(free_body, radius=0.02, cfg=shape_cfg)
        model = builder.finalize(device=self.device)
        initial_qd = np.zeros(model.joint_dof_count)
        initial_qd[2] = -0.5
        initial_qd[model.joint_qd_start.numpy()[model.joint_count - 1] + 2] = -0.5

        config = SolverKamino.Config(
            dynamics_solver="scc",
            use_fk_solver=False,
            sparse_jacobian=sparse,
            sparse_dynamics=sparse,
            use_collision_detector=True,
            scc=kamino_config.SCCSolverConfig(
                use_schur_complement=use_schur_complement,
                max_alternating_iterations=max_alternating_iterations,
                tolerance=0.0,
            ),
        )
        solver = SolverKamino(model, config=config)
        state_in, state_out = model.state(), model.state()
        state_in.joint_qd.assign(initial_qd)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        solver.step(state_in, state_out, control=model.control(), contacts=None, dt=0.005)
        self.assertGreaterEqual(int(solver._contacts_kamino.world_active_contacts.numpy()[0]), 5)
        scc = solver._solver_kamino.solver_fd
        contact_colors: dict[int, list[int]] = {}
        if not sparse:
            # Ground contacts pair one body with the world (-1).
            colors = scc._data.state.inequality_colors.numpy()
            for (body_a, body_b), color in zip(scc._data.state.inequality_bodies.numpy(), colors, strict=True):
                if color >= 0 and min(body_a, body_b) < 0 <= max(body_a, body_b):
                    contact_colors.setdefault(int(max(body_a, body_b)), []).append(int(color))
        return state_out.joint_qd.numpy(), scc._body_color_nodes.numpy(), contact_colors

    def test_08d3b_dense_schur_colors_articulations_as_one_node(self):
        """Stop a falling articulated bar whose contacts share no body.

        Body coloring would place the bar contacts in one color and update
        them against stale velocities. Coloring each articulation as one node
        keeps them apart, while the free sphere may still share a color.
        """
        reference, body_nodes, _ = self._step_articulated_bar_on_ground(False, 300)
        schur, schur_nodes, contact_colors = self._step_articulated_bar_on_ground(True, 30)
        np.testing.assert_allclose(schur, reference, rtol=0.0, atol=1.0e-4)
        np.testing.assert_array_equal(body_nodes, np.arange(5))
        np.testing.assert_array_equal(schur_nodes, [0, 0, 0, 0, 4])
        bar_colors = [color for body in range(4) for color in contact_colors[body]]
        self.assertEqual(len(bar_colors), len(set(bar_colors)))
        self.assertTrue(set(contact_colors[4]) & set(bar_colors))

    def test_08d3c_sparse_schur_colors_articulations_as_one_node(self):
        """Stop the articulated bar with sparse Schur sweeps.

        Sparse PGS updates the contact groups of one color in parallel, so its
        coloring must also treat each articulation as one node.
        """
        reference, _, _ = self._step_articulated_bar_on_ground(False, 300)
        schur, _, _ = self._step_articulated_bar_on_ground(True, 30, sparse=True)
        np.testing.assert_allclose(schur, reference, rtol=0.0, atol=1.0e-4)

    def test_08d3d_dense_schur_keeps_arms_on_kinematic_base_apart(self):
        """Color two arms on one kinematic base as separate nodes.

        The base is immovable, so the Schur complement does not couple the arms
        through it and their contacts may share colors.
        """
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverKamino.register_custom_attributes(builder)
        builder.add_ground_plane(cfg=shape_cfg)
        base = builder.add_link(
            mass=1.0,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
            inertia=wp.mat33(np.eye(3) * 1.0e-2),
            is_kinematic=True,
        )
        joints = [builder.add_joint_free(base)]
        for side in (1.0, -1.0):
            parent = base
            for index in range(2):
                body = builder.add_link(
                    mass=0.1,
                    xform=wp.transform(wp.vec3(0.1 * (index + 1), 0.1 * side, 0.018), wp.quat_identity()),
                    inertia=wp.mat33(np.eye(3) * 1.0e-3),
                    lock_inertia=True,
                )
                builder.add_shape_sphere(body, radius=0.02, cfg=shape_cfg)
                offset = (0.1, 0.1 * side, -0.082) if index == 0 else (0.1, 0.0, 0.0)
                joints.append(
                    builder.add_joint_revolute(
                        parent,
                        body,
                        parent_xform=wp.transform(wp.vec3(*offset), wp.quat_identity()),
                        axis=newton.Axis.Z,
                    )
                )
                parent = body
        builder.add_articulation(joints)
        model = builder.finalize(device=self.device)

        config = SolverKamino.Config(
            dynamics_solver="scc",
            use_fk_solver=False,
            sparse_jacobian=False,
            sparse_dynamics=False,
            use_collision_detector=True,
            scc=kamino_config.SCCSolverConfig(use_schur_complement=True, max_alternating_iterations=1),
        )
        solver = SolverKamino(model, config=config)
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        solver.step(state_in, state_out, control=model.control(), contacts=None, dt=0.005)
        self.assertGreaterEqual(int(solver._contacts_kamino.world_active_contacts.numpy()[0]), 4)
        scc = solver._solver_kamino.solver_fd
        np.testing.assert_array_equal(scc._body_color_nodes.numpy(), [0, 1, 1, 3, 3])

        # Ground contacts pair one body with the world (-1).
        contact_colors: dict[int, list[int]] = {}
        colors = scc._data.state.inequality_colors.numpy()
        for (body_a, body_b), color in zip(scc._data.state.inequality_bodies.numpy(), colors, strict=True):
            if color >= 0 and min(body_a, body_b) < 0 <= max(body_a, body_b):
                contact_colors.setdefault(int(max(body_a, body_b)), []).append(int(color))
        arm_colors = [contact_colors[1] + contact_colors[2], contact_colors[3] + contact_colors[4]]
        for arm in arm_colors:
            self.assertEqual(len(arm), len(set(arm)))
        self.assertTrue(set(arm_colors[0]) & set(arm_colors[1]))

    def test_08d4_scc_incline_friction_threshold(self):
        """Hold or slide according to the Coulomb incline threshold."""
        dt = 2.0e-3
        steps = 100
        cases = (
            (25.0, 0.7, False),
            (35.0, 0.3, True),
        )

        for angle_degrees, friction, should_slide in cases:
            angle = float(np.deg2rad(angle_degrees))
            gravity = (9.81 * np.sin(angle), 0.0, -9.81 * np.cos(angle))
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=gravity)
            SolverKamino.register_custom_attributes(builder)
            shape_cfg = newton.ModelBuilder.ShapeConfig(mu=friction, gap=0.0, margin=0.0)
            body = builder.add_link(
                xform=wp.transformf((0.0, 0.0, 0.1), wp.quat_identity()),
                mass=1.0,
            )
            builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1, cfg=shape_cfg)
            joint = builder.add_joint_free(parent=-1, child=body)
            builder.add_articulation([joint])
            builder.add_ground_plane(cfg=shape_cfg)
            model = builder.finalize(device=self.device)

            for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
                with self.subTest(
                    angle=angle_degrees, friction=friction, sparse=sparse, unilateral_solver=unilateral_solver
                ):
                    config = SolverKamino.Config(
                        dynamics_solver="scc",
                        scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                        use_collision_detector=True,
                        sparse_dynamics=sparse,
                        sparse_jacobian=sparse,
                        collision_detector=kamino_config.CollisionDetectorConfig(
                            max_contacts=16,
                            max_contacts_per_world=16,
                            max_contacts_per_pair=8,
                        ),
                    )
                    solver = SolverKamino(model, config=config)
                    state_0 = model.state()
                    state_1 = model.state()
                    for _ in range(steps):
                        solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                        state_0, state_1 = state_1, state_0

                    position_x = float(state_0.body_q.numpy()[body, 0])
                    velocity_x = float(state_0.body_qd.numpy()[body, 0])
                    if should_slide:
                        acceleration = 9.81 * (np.sin(angle) - friction * np.cos(angle))
                        expected_velocity = acceleration * dt * steps
                        expected_distance = acceleration * dt * dt * steps * (steps + 1) / 2.0
                        self.assertAlmostEqual(velocity_x, expected_velocity, delta=2.0e-3)
                        self.assertAlmostEqual(position_x, expected_distance, delta=2.0e-4)
                    else:
                        self.assertLess(abs(velocity_x), 1.0e-4)
                        self.assertLess(abs(position_x), 1.0e-5)

    def test_08e_scc_sliding_sphere_settles_into_analytic_rolling(self):
        """Match the analytic sliding-to-rolling transition of a sphere.

        A sphere contacts the ground through a lever arm, so its tangential
        Delassus diagonal exceeds its normal diagonal. Preconditioning the
        tangential rows by the smaller normal diagonal over-relaxes them, which
        makes the friction impulse oscillate instead of settling: the sphere
        keeps a residual slip and its speed stops decreasing monotonically.
        """
        friction = 0.5
        initial_speed = 2.0
        radius = 0.1
        dt = 1.0e-3
        # Pure sliding reaches rolling at t = 2 * v0 / (7 * mu * g) for a solid
        # sphere; twice that leaves margin for the discrete friction impulse.
        steps = int(2.0 * (2.0 * initial_speed / (7.0 * friction * 9.81)) / dt)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=friction, gap=0.0, margin=0.0)
        body = builder.add_link(xform=wp.transformf((0.0, 0.0, radius), wp.quat_identity()), mass=1.0)
        builder.add_shape_sphere(body=body, radius=radius, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)

        # Rolling without slip conserves v0 = J * (1 / m + r^2 / I), so the
        # terminal speed follows from the finalized mass distribution.
        mass = float(model.body_mass.numpy()[body])
        inertia_yy = float(model.body_inertia.numpy()[body][1, 1])
        expected_rolling_speed = initial_speed / (1.0 + inertia_yy / (mass * radius * radius))

        for sparse, unilateral_solver in product((False, True), ("pgs", "apgd")):
            with self.subTest(sparse=sparse, unilateral_solver=unilateral_solver):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    scc=kamino_config.SCCSolverConfig(unilateral_solver=unilateral_solver),
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16,
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                joint_qd = state_0.joint_qd.numpy()
                joint_qd[0] = initial_speed
                state_0.joint_qd.assign(joint_qd)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

                speeds = []
                spins = []
                for _ in range(steps):
                    solver.step(state_0, state_1, control=None, contacts=None, dt=dt)
                    state_0, state_1 = state_1, state_0
                    body_qd = state_0.body_qd.numpy()[body]
                    speeds.append(float(body_qd[0]))
                    spins.append(float(body_qd[4]))

                speeds = np.array(speeds)
                slip = speeds - radius * np.array(spins)
                self.assertAlmostEqual(float(speeds[-1]), expected_rolling_speed, delta=1.0e-4)
                self.assertLessEqual(float(np.abs(slip[-1])), 1.0e-5)
                # Coulomb friction only opposes sliding, so the speed never rises.
                self.assertLessEqual(float(np.max(np.diff(speeds))), 1.0e-5)

    @requires("git", "pxr.Usd")
    def test_08b_dr_legs_contact_capacity_scales_with_world_count(self):
        """Scale DR Legs contact capacity with the replicated world count."""
        if not self.device.is_cuda:
            self.skipTest("Dr Legs multi-world capacity regression uses the CUDA graph path")

        from types import SimpleNamespace  # noqa: PLC0415

        from newton.examples.kamino.example_kamino_robot_dr_legs import Example  # noqa: PLC0415
        from newton.viewer import ViewerNull  # noqa: PLC0415

        world_count = 3
        args = SimpleNamespace(
            world_count=world_count,
            use_kamino_contacts=False,
            dynamics_solver="scc",
        )
        example = Example(ViewerNull(num_frames=1), args)

        expected_capacity = 72 * world_count
        self.assertEqual(example.model.rigid_contact_max, expected_capacity)
        self.assertEqual(example.contacts.rigid_contact_max, expected_capacity)
        self.assertEqual(example.collision_pipeline.rigid_contact_max, expected_capacity)

    @requires("git", "pxr.Usd")
    def test_09_dr_legs_scc_first_contact_remains_finite(self):
        """Verify DR Legs remains finite at first contact with LLTBRCM and both LDL orderings."""
        if not self.device.is_cuda:
            self.skipTest("Dr Legs SCC first-contact regression uses the CUDA graph path")
        for backend, ordering in (("LLTBRCM", None), ("LDL", "meca"), ("LDL", "rcm")):
            with self.subTest(backend=backend, ordering=ordering):
                self._check_dr_legs_first_contact(backend, ordering)

    def _check_dr_legs_first_contact(self, backend, ordering):
        """Exercise the first DR Legs contact with the requested bilateral backend and ordering."""
        from types import SimpleNamespace  # noqa: PLC0415

        from newton.examples.kamino.example_kamino_robot_dr_legs import Example  # noqa: PLC0415
        from newton.viewer import ViewerNull  # noqa: PLC0415

        args = SimpleNamespace(
            world_count=1,
            use_kamino_contacts=True,
            dynamics_solver="scc",
            bilateral_solver_type=backend,
            ldl_ordering=ordering,
        )
        example = Example(ViewerNull(num_frames=1), args)

        contact_seen = False
        color_checked = False
        for _ in range(12):
            example.step()
            body_q = example.state_0.body_q.numpy()
            body_qd = example.state_0.body_qd.numpy()
            lambdas = example.solver._solver_kamino.solver_fd.data.solution.lambdas.numpy()
            kamino_contacts = example.solver._contacts_kamino
            contact_count = int(kamino_contacts.world_active_contacts.numpy()[0])
            contact_seen = contact_seen or contact_count > 0
            if contact_count > 0 and not example.config.sparse_dynamics:
                solver_fd = example.solver._solver_kamino.solver_fd
                color_count = int(solver_fd.data.state.inequality_num_colors.numpy()[0])
                colors = solver_fd.data.state.inequality_colors.numpy()
                bid_ab = kamino_contacts.bid_AB.numpy()
                self.assertGreater(color_count, 0)
                self.assertTrue(np.all(colors[:contact_count] >= 0))
                for ci in range(contact_count):
                    bodies_i = {int(bid_ab[ci][0]), int(bid_ab[ci][1])} - {-1}
                    for cj in range(ci):
                        if colors[ci] == colors[cj]:
                            bodies_j = {int(bid_ab[cj][0]), int(bid_ab[cj][1])} - {-1}
                            self.assertFalse(bodies_i & bodies_j)
                color_checked = True
            elif contact_count > 0:
                color_checked = True

            self.assertTrue(np.all(np.isfinite(body_q)))
            self.assertTrue(np.all(np.isfinite(body_qd)))
            self.assertTrue(np.all(np.isfinite(lambdas)))
            self.assertLess(float(np.max(np.abs(body_qd))), 100.0)
            self.assertLess(float(np.max(np.abs(lambdas))), 100.0)

        self.assertTrue(contact_seen)
        self.assertTrue(color_checked)

    @requires("git", "pxr.Usd")
    def test_10_dr_legs_scc_tipped_contact_does_not_creep(self):
        """Keep tipped contacts stable and release the reset example's graph safely."""
        if not self.device.is_cuda:
            self.skipTest("Dr Legs SCC tipped-contact regression uses the CUDA graph path")

        from types import SimpleNamespace  # noqa: PLC0415

        from newton.examples.kamino.example_kamino_robot_dr_legs import Example  # noqa: PLC0415
        from newton.viewer import ViewerNull  # noqa: PLC0415

        args = SimpleNamespace(
            world_count=1,
            use_kamino_contacts=True,
            dynamics_solver="scc",
        )
        example = Example(ViewerNull(num_frames=1), args)

        q_tip = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.pi * 0.5))
        example.base_q.assign([wp.transformf((0.0, 0.0, 0.25), q_tip)])
        reset_config = SolverKamino.ResetConfig(base_pose=SolverKamino.ResetConfig.FromBaseQ(example.base_q))
        example.solver.reset(state=example.state_0, config=reset_config)
        example.solver.reset(state=example.state_1, config=reset_config)
        # Reset updates the captured buffers in place; keep their owning graph alive.

        base_start = example.state_0.body_q.numpy()[0, :3].copy()
        contact_seen = False
        post_settle_penetration = []
        post_settle_xy = []
        for step_idx in range(400):
            example.step()
            contact_seen = contact_seen or int(example.contacts.rigid_contact_count.numpy()[0]) > 0
            contacts_kamino = example.solver._contacts_kamino
            contact_count = int(contacts_kamino.world_active_contacts.numpy()[0])
            if step_idx >= 40 and contact_count > 0:
                gaps = contacts_kamino.gapfunc.numpy()[:contact_count, 3]
                post_settle_penetration.append(float(max(0.0, -np.min(gaps))))
            if step_idx >= 200:
                post_settle_xy.append(example.state_0.body_q.numpy()[0, :2].copy())

        body_q = example.state_0.body_q.numpy()
        body_qd = example.state_0.body_qd.numpy()
        base_delta_xy = body_q[0, :2] - base_start[:2]

        self.assertTrue(contact_seen)
        self.assertTrue(np.all(np.isfinite(body_q)))
        self.assertTrue(np.all(np.isfinite(body_qd)))
        self.assertLess(float(np.linalg.norm(base_delta_xy)), 0.008)
        self.assertGreater(len(post_settle_penetration), 0)
        self.assertLess(float(np.percentile(post_settle_penetration, 95)), 0.0035)
        self.assertLess(float(np.linalg.norm(post_settle_xy[-1] - post_settle_xy[0])), 2.0e-4)

        # Force graph teardown here so deferred CUDA errors cannot poison later tests.
        import gc  # noqa: PLC0415

        del example
        gc.collect()
        values = wp.array([[1.0, 2.0], [3.0, 4.0]], dtype=wp.float32, device=self.device)
        np.testing.assert_array_equal(wp.clone(values[:, 0]).numpy(), [1.0, 3.0])

    @requires("git", "pxr.Usd")
    def test_11_dr_legs_scc_contact_force_balances_weight(self):
        if not self.device.is_cuda:
            self.skipTest("Dr Legs SCC contact-force regression uses the CUDA graph path")

        from types import SimpleNamespace  # noqa: PLC0415

        from newton._src.solvers.kamino._src.geometry.aggregation import ContactAggregation  # noqa: PLC0415
        from newton.examples.kamino.example_kamino_robot_dr_legs import Example  # noqa: PLC0415
        from newton.viewer import ViewerNull  # noqa: PLC0415

        args = SimpleNamespace(
            world_count=1,
            use_kamino_contacts=True,
            dynamics_solver="scc",
        )
        example = Example(ViewerNull(num_frames=1), args)

        base_z = []
        for _ in range(180):
            example.step()
            base_z.append(float(example.state_0.body_q.numpy()[0, 2]))

        contacts_kamino = example.solver._contacts_kamino
        aggregation = ContactAggregation(model=example.solver._model_kamino, contacts=contacts_kamino)
        aggregation.compute()

        contact_count = int(contacts_kamino.world_active_contacts.numpy()[0])
        total_contact_force = aggregation.body_net_force.numpy()[0].sum(axis=0)
        weight = float(example.model.body_mass.numpy().sum() * 9.81)
        force_ratio = float(total_contact_force[2] / weight)

        self.assertGreater(contact_count, 0)
        self.assertTrue(np.all(np.isfinite(total_contact_force)))
        self.assertGreater(force_ratio, 0.95)
        self.assertLess(force_ratio, 1.05)
        z = np.array(base_z[60:], dtype=np.float64)
        x = np.arange(z.size, dtype=np.float64)
        residual = z - np.polyval(np.polyfit(x, z, 1), x)
        self.assertLess(float(np.max(residual) - np.min(residual)), 0.001)

    def test_00c_sparse_projection_uses_padded_bilateral_vector_size(self):
        """Allocate sparse response state for padded zero-constraint worlds."""
        size = SimpleNamespace(
            num_worlds=2,
            max_of_num_joint_cts=3,
            max_of_max_limits=0,
            max_of_max_contacts=1,
            sum_of_max_unilaterals=6,
            sum_of_max_inequalities=6,
            sum_of_max_total_cts=10,
        )
        solver = SCCSolver()
        solver._device = self.device
        solver._size = size
        solver._use_schur_complement = True
        solver._data = SimpleNamespace(
            state=SCCState(),
            bilateral_operator=SimpleNamespace(info=SimpleNamespace(total_vec_size=4)),
        )
        solver._joint_rows_host = [1, 3]
        solver._unilateral_strides_host = [3, 3]

        problem = SimpleNamespace(
            sparse=True,
            data=SimpleNamespace(
                njc=wp.array([1, 3], dtype=wp.int32, device=self.device),
                maxdim=wp.array([4, 6], dtype=wp.int32, device=self.device),
            ),
        )
        solver._allocate_projection_workspace(problem)

        self.assertEqual(solver.data.state.bilateral_delta.shape[0], 4)
        self.assertEqual(solver.data.state.bilateral_response_mio.numpy().tolist(), [0, 3])
        self.assertEqual(solver.data.state.bilateral_response_stride.numpy().tolist(), [3, 3])
        self.assertEqual(solver.data.state.bilateral_coupling.shape[0], 12)
        self.assertEqual(solver.data.state.bilateral_response_factor.shape[0], 12)
        self.assertEqual(solver.data.state.bilateral_response.shape[0], 12)

    def test_03ic_scc_excludes_penetration_recovery_from_friction_load(self):
        """Exclude penetration-recovery impulses from the Coulomb friction load."""
        result = wp.empty(1, dtype=wp.float32, device=self.device)

        def evaluate(bias: float) -> float:
            wp.launch(
                kernel=_contact_friction_normal_load_for_test,
                dim=1,
                inputs=[
                    wp.float32(3.0),
                    wp.float32(bias),
                    wp.float32(0.5),
                    wp.float32(2.0),
                    result,
                ],
                device=self.device,
            )
            return float(result.numpy()[0])

        self.assertAlmostEqual(evaluate(-2.0), 2.5)
        self.assertAlmostEqual(evaluate(2.0), 3.0)
        self.assertAlmostEqual(evaluate(-20.0), 0.0)

    def test_sparse_contacts_with_mixed_static_and_kinematic_supports(self):
        """Keep grouped contact impulses independent of unused Jacobian storage."""

        def i32(values):
            return wp.array(values, dtype=wp.int32, device=self.device)

        def f32(values):
            return wp.array(values, dtype=wp.float32, device=self.device)

        # Both supports map to the same immovable body for coloring. The
        # kinematic support still has three extra (zero inverse-mass) blocks.
        rows = np.eye(3, 6, dtype=np.float32)
        for kinematic_first in (True, False):
            with self.subTest(kinematic_first=kinematic_first):
                supports = [0, -1] if kinematic_first else [-1, 0]
                offsets = []
                jacobian = []
                weighted = []
                for support in supports:
                    offsets.append(len(jacobian))
                    jacobian.extend(rows)
                    weighted.extend(rows)
                    if support >= 0:
                        jacobian.extend(-rows)
                        weighted.extend(np.zeros_like(rows))
                # Unused capacity must never affect a contact's three rows.
                jacobian.extend(np.full((3, 6), np.nan, dtype=np.float32))
                weighted.extend(np.full((3, 6), np.nan, dtype=np.float32))
                body_space = wp.zeros(12, dtype=wp.float32, device=self.device)
                impulses = wp.zeros(6, dtype=wp.float32, device=self.device)
                config = convert_config_to_struct(kamino_config.SCCSolverConfig(max_alternating_iterations=1))
                wp.launch(
                    _solve_scc_sparse_contacts_pgs,
                    dim=1,
                    inputs=[
                        wp.array(weighted, dtype=vec6f, device=self.device),
                        wp.array(jacobian, dtype=vec6f, device=self.device),
                        i32([0]),
                        i32([0]),
                        i32(offsets),
                        i32([0, 1]),
                        wp.array([(support, 1) for support in supports], dtype=wp.vec2i, device=self.device),
                        i32([0]),
                        i32([2]),
                        i32([0]),
                        i32([0]),
                        i32([0]),
                        i32([0]),
                        f32([0, 0]),
                        f32([1] * 6),
                        f32([0, 0, -1] * 2),
                        f32([0] * 6),
                        f32([1] * 6),
                        f32([0] * 6),
                        i32([1]),
                        i32([0, 1]),
                        i32([0, 1]),
                        i32([0, 2]),
                        f32([0, 0]),
                        i32([0]),
                        False,
                        -1,
                        -1,
                        1,
                        1,
                        -1,
                        wp.array([config], dtype=SCCConfigStruct, device=self.device),
                        body_space,
                        impulses,
                    ],
                    device=self.device,
                    block_dim=1,
                )
                result = impulses.numpy().reshape(2, 3)
                self.assertTrue(np.all(np.isfinite(result)), result)
                self.assertAlmostEqual(float(result[:, 2].sum()), 1.0, places=5)
                np.testing.assert_allclose(body_space.numpy()[6:], [0, 0, 1, 0, 0, 0], atol=1.0e-5)

    def test_03j2_sparse_scc_refreshes_tangent_cross_cache(self):
        """Refresh tangent coupling before the fused friction phase."""
        model, problem, setup = self._make_box_on_plane_setup(sparse=True)
        solver = SCCSolver(
            model=model,
            data=setup.data,
            limits=setup.limits,
            contacts=setup.contacts,
            jacobians=setup.jacobians,
            config=kamino_config.SCCSolverConfig(
                max_alternating_iterations=4,
                inequality_sweeps_per_iteration=1,
                tolerance=0.0,
                regularization=1.0e-6,
                use_schur_complement=True,
            ),
            problem=problem,
        )
        solver.reset()
        solver.coldstart()
        solver.data.state.inequality_tangent_cross.fill_(float("nan"))
        solver.solve(problem)

        uio = int(problem.data.iio.numpy()[0])
        limit_count = int(problem.data.nl.numpy()[0])
        contact_count = int(problem.data.nc.numpy()[0])
        contact_cross = solver.data.state.inequality_tangent_cross.numpy()[
            uio + limit_count : uio + limit_count + contact_count
        ]
        self.assertGreater(contact_count, 0)
        self.assertTrue(np.all(np.isfinite(contact_cross)))

    def test_03g3_scc_inequality_coloring_groups_contact_pairs(self):
        """Group consecutive contacts while preserving independent parallel groups."""
        problem_nl = wp.array([1], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([5], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        inequality_bodies = wp.array(
            [
                wp.vec2i(0, -1),
                wp.vec2i(1, -1),
                wp.vec2i(1, -1),
                wp.vec2i(2, -1),
                wp.vec2i(3, -1),
                wp.vec2i(3, -1),
            ],
            dtype=wp.vec2i,
            device=self.device,
        )
        body_color_masks = wp.zeros(shape=4, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(shape=6, value=-1, dtype=wp.int32, device=self.device)
        inequality_num_colors = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(shape=6, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=7, dtype=wp.int32, device=self.device)
        inequality_group_starts = wp.zeros(shape=7, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_group_mapped_scc_inequalities,
            dim=1,
            inputs=[
                wp.zeros(1, dtype=wp.int32, device=self.device),
                problem_nl,
                problem_nc,
                problem_uio,
                inequality_bodies,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
                inequality_group_starts,
                inequality_group_starts,
                wp.bool(False),
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(inequality_colors.numpy(), np.zeros(6, dtype=np.int32))
        self.assertEqual(int(inequality_num_colors.numpy()[0]), 1)
        np.testing.assert_array_equal(inequality_ids_by_color.numpy(), np.arange(6))
        np.testing.assert_array_equal(inequality_color_starts.numpy()[:2], [0, 4])
        np.testing.assert_array_equal(inequality_group_starts.numpy()[:5], [0, 1, 3, 4, 6])

    def test_03g3a_scc_compact_correction_selects_component(self):
        """Select bounded, normal, and paired tangent corrections from compact rows."""
        component_q = wp.array([11.0, 22.0, 33.0], dtype=wp.float32, device=self.device)
        component_corrections = wp.empty(3, dtype=wp.vec2f, device=self.device)
        wp.launch(
            kernel=_compact_unilateral_correction_for_test,
            dim=1,
            inputs=[component_q, component_corrections],
            device=self.device,
        )
        np.testing.assert_array_equal(
            component_corrections.numpy(),
            [[11.0, 0.0], [33.0, 0.0], [11.0, 22.0]],
        )

    def test_03g3ac_scc_reconstructs_fused_bilateral_solution(self):
        """Match a fresh direct solve with warm starts, scaling, and permutation."""
        bilateral = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float32)
        coupling = np.array([[0.75, -0.2], [0.35, 0.6]], dtype=np.float32)
        free = np.array([0.7, -0.4], dtype=np.float32)
        initial_u = np.array([0.3, -0.2], dtype=np.float32)
        final_u = np.array([-0.1, 0.5], dtype=np.float32)
        initial_b = np.linalg.solve(bilateral, -free - coupling @ initial_u)
        expected_b = np.linalg.solve(bilateral, -free - coupling @ final_u)
        scaling = np.array([0.5, 1.25], dtype=np.float32)
        permutation = np.array([1, 0], dtype=np.int32)
        scaled = scaling[:, None] * bilateral * scaling[None, :]
        factor = np.linalg.cholesky(scaled[np.ix_(permutation, permutation)]).astype(np.float32)

        def i32(values):
            return wp.array(values, dtype=wp.int32, device=self.device)

        response = wp.zeros(4, dtype=wp.float32, device=self.device)
        wp.launch(
            _solve_bilateral_unilateral_response,
            dim=1,
            inputs=[
                i32([4]),
                i32([2]),
                i32([2]),
                i32([0]),
                wp.array(scaling, dtype=wp.float32, device=self.device),
                wp.array(factor.reshape(1, -1), dtype=wp.float32, device=self.device),
                i32(permutation),
                True,
                i32([0]),
                i32([2]),
                wp.array(coupling.ravel(), dtype=wp.float32, device=self.device),
                wp.zeros(4, dtype=wp.float32, device=self.device),
                response,
            ],
            device=self.device,
            block_dim=1,
        )
        response_np = response.numpy().reshape(2, 2)
        np.testing.assert_allclose(response_np, np.linalg.solve(bilateral, coupling), rtol=2.0e-6, atol=2.0e-6)

        def reconstruct(compact):
            lambdas = wp.array(np.r_[initial_b, final_u], dtype=wp.float32, device=self.device)
            initial = wp.array(np.r_[np.zeros(2), initial_u], dtype=wp.float32, device=self.device)
            delta = -(response_np @ (final_u - initial_u))
            wp.launch(
                _reconstruct_fused_bilateral_solution,
                dim=(1, 2),
                inputs=[
                    i32([4]),
                    i32([2]),
                    i32([0]),
                    i32([0]),
                    i32([0]),
                    i32([2]),
                    response,
                    initial,
                    wp.array(delta, dtype=wp.float32, device=self.device),
                    wp.bool(compact),
                    lambdas,
                ],
                device=self.device,
            )
            return lambdas.numpy()[:2]

        np.testing.assert_allclose(reconstruct(True), expected_b, rtol=3.0e-6, atol=3.0e-6)
        np.testing.assert_allclose(reconstruct(False), expected_b, rtol=3.0e-6, atol=3.0e-6)

    def test_03g3b_scc_groups_contacts_in_private_pair_order(self):
        """Group geometry-pair contacts without changing their constraint indices."""
        problem_nl = wp.array([1], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([4], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        inequality_bodies = wp.array(
            [wp.vec2i(0, -1), wp.vec2i(1, -1), wp.vec2i(2, -1), wp.vec2i(1, -1), wp.vec2i(2, -1)],
            dtype=wp.vec2i,
            device=self.device,
        )
        body_color_masks = wp.zeros(shape=3, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(shape=5, value=-1, dtype=wp.int32, device=self.device)
        inequality_num_colors = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(shape=5, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=6, dtype=wp.int32, device=self.device)
        inequality_group_starts = wp.array([0, 1, 3, 2, 4, -1], dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_group_mapped_scc_inequalities,
            dim=1,
            inputs=[
                wp.zeros(1, dtype=wp.int32, device=self.device),
                problem_nl,
                problem_nc,
                problem_uio,
                inequality_bodies,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
                inequality_group_starts,
                inequality_group_starts,
                wp.bool(True),
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(inequality_ids_by_color.numpy(), [0, 1, 3, 2, 4])
        np.testing.assert_array_equal(inequality_group_starts.numpy()[:4], [0, 1, 3, 5])
        np.testing.assert_array_equal(inequality_bodies.numpy(), [[0, -1], [1, -1], [2, -1], [1, -1], [2, -1]])

    def test_03g3c_scc_contact_pair_order_is_world_major(self):
        """Sort interleaved contacts by world and geometry pair without moving contact data."""
        contact_count = 6
        contacts_model_active = wp.array([contact_count], dtype=wp.int32, device=self.device)
        contacts_wid = wp.array([1, 0, 1, 0, 0, 1], dtype=wp.int32, device=self.device)
        contacts_cid = wp.array([0, 1, 2, 0, 2, 1], dtype=wp.int32, device=self.device)
        contacts_bid_ab = wp.array(
            [wp.vec2i(-1, 3), wp.vec2i(-1, 2), wp.vec2i(-1, 4), wp.vec2i(-1, 1), wp.vec2i(-1, 2), wp.vec2i(-1, 3)],
            dtype=wp.vec2i,
            device=self.device,
        )
        contacts_gid_ab = wp.array(
            [wp.vec2i(0, 1), wp.vec2i(0, 2), wp.vec2i(0, 2), wp.vec2i(0, 1), wp.vec2i(0, 2), wp.vec2i(0, 1)],
            dtype=wp.vec2i,
            device=self.device,
        )
        sorter = KeySorter(max_num_keys=contact_count, device=self.device)
        wp.launch(
            kernel=_prepare_contact_pair_sort,
            dim=contact_count,
            inputs=[contacts_model_active, contacts_gid_ab, sorter.sorted_keys, sorter.sorted_to_unsorted_map],
            device=self.device,
        )
        wp.utils.radix_sort_pairs(sorter.sorted_keys_int64, sorter.sorted_to_unsorted_map, contact_count)
        wp.launch(
            kernel=_prepare_contact_world_sort,
            dim=contact_count,
            inputs=[contacts_model_active, contacts_wid, sorter.sorted_to_unsorted_map, sorter.sorted_keys],
            device=self.device,
        )
        wp.utils.radix_sort_pairs(sorter.sorted_keys_int64, sorter.sorted_to_unsorted_map, contact_count)

        problem_nc = wp.array([3, 3], dtype=wp.int32, device=self.device)
        world_starts = wp.zeros(3, dtype=wp.int32, device=self.device)
        wp.launch(
            kernel=_prefix_active_contacts_by_world,
            dim=1,
            inputs=[2, problem_nc, world_starts],
            device=self.device,
        )
        contact_indices = wp.full(contact_count, -1, dtype=wp.int32, device=self.device)
        inequality_bodies = wp.full(contact_count, wp.vec2i(-1, -1), dtype=wp.vec2i, device=self.device)
        inequality_order = wp.full(contact_count + 2, -1, dtype=wp.int32, device=self.device)
        wp.launch(
            kernel=_map_ordered_active_contacts,
            dim=contact_count,
            inputs=[
                contacts_model_active,
                contacts_wid,
                contacts_cid,
                contacts_bid_ab,
                sorter.sorted_to_unsorted_map,
                world_starts,
                wp.ones(5, dtype=wp.float32, device=self.device),
                wp.zeros(2, dtype=wp.int32, device=self.device),
                wp.zeros(2, dtype=wp.int32, device=self.device),
                wp.array([0, 3], dtype=wp.int32, device=self.device),
                wp.array([0, 3], dtype=wp.int32, device=self.device),
                contact_indices,
                inequality_bodies,
                inequality_order,
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(sorter.sorted_to_unsorted_map.numpy()[:contact_count], [3, 1, 4, 0, 5, 2])
        np.testing.assert_array_equal(contact_indices.numpy(), [3, 1, 4, 0, 5, 2])
        np.testing.assert_array_equal(inequality_order.numpy(), [0, 1, 2, -1, 0, 1, 2, -1])
        np.testing.assert_array_equal(contacts_wid.numpy(), [1, 0, 1, 0, 0, 1])

    def test_03g3d_scc_compact_contact_scheduler_matches_pair_order(self):
        """Expand compact colored manifolds in stable geometry-pair order."""
        contact_count = 6
        active = wp.array([contact_count], dtype=wp.int32, device=self.device)
        gids = wp.array(
            [wp.vec2i(0, 1), wp.vec2i(0, 2), wp.vec2i(0, 1), wp.vec2i(0, 3), wp.vec2i(0, 2), wp.vec2i(0, 3)],
            dtype=wp.vec2i,
            device=self.device,
        )
        cids = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=self.device)
        sorter = KeySorter(max_num_keys=contact_count, device=self.device)
        wp.launch(
            kernel=_prepare_contact_pair_sort,
            dim=contact_count,
            inputs=[active, gids, sorter.sorted_keys, sorter.sorted_to_unsorted_map],
            device=self.device,
        )
        wp.utils.radix_sort_pairs(sorter.sorted_keys_int64, sorter.sorted_to_unsorted_map, contact_count)

        uio = wp.array([0], dtype=wp.int32, device=self.device)
        bodies = wp.array(
            [wp.vec2i(1, -1), wp.vec2i(2, -1), wp.vec2i(1, -1), wp.vec2i(1, -1), wp.vec2i(2, -1), wp.vec2i(1, -1)],
            dtype=wp.vec2i,
            device=self.device,
        )
        flags = wp.zeros(contact_count, dtype=wp.int32, device=self.device)
        scratch = wp.zeros(contact_count, dtype=wp.int32, device=self.device)
        group_starts = wp.zeros(contact_count, dtype=wp.int32, device=self.device)
        groups_by_color = wp.zeros(contact_count, dtype=wp.int32, device=self.device)
        wp.launch(
            kernel=_mark_contact_group_boundaries,
            dim=contact_count,
            inputs=[active, sorter.sorted_to_unsorted_map, cids, uio, bodies, flags],
            device=self.device,
        )
        wp.utils.array_scan(flags, scratch, inclusive=True)
        wp.launch(
            kernel=_compact_contact_group_starts,
            dim=contact_count,
            inputs=[active, flags, scratch, group_starts],
            device=self.device,
        )

        num_colors = wp.zeros(1, dtype=wp.int32, device=self.device)
        group_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        color_starts = wp.zeros(contact_count + 1, dtype=wp.int32, device=self.device)
        wp.launch(
            kernel=_color_compact_contact_groups,
            dim=1,
            inputs=[
                active,
                scratch,
                uio,
                sorter.sorted_to_unsorted_map,
                cids,
                bodies,
                wp.array(np.arange(3, dtype=np.int32), device=self.device),
                wp.zeros(3, dtype=wp.uint64, device=self.device),
                group_starts,
                scratch,
                num_colors,
                group_count,
                color_starts,
                groups_by_color,
                wp.empty(contact_count, dtype=wp.vec2i, device=self.device),
                wp.zeros(1, dtype=wp.int32, device=self.device),
                wp.zeros(1, dtype=wp.int32, device=self.device),
                wp.empty(contact_count + 1, dtype=wp.int32, device=self.device),
                wp.zeros(1, dtype=wp.int32, device=self.device),
                wp.zeros(1, dtype=wp.int32, device=self.device),
            ],
            device=self.device,
        )
        scratch.zero_()
        wp.launch(
            kernel=_prepare_colored_contact_group_sizes,
            dim=contact_count + 1,
            inputs=[active, group_count, group_starts, groups_by_color, scratch],
            device=self.device,
        )
        wp.utils.array_scan(scratch, scratch, inclusive=True)
        ids_by_color = wp.full(contact_count, -1, dtype=wp.int32, device=self.device)
        final_group_starts = wp.zeros(contact_count + 1, dtype=wp.int32, device=self.device)
        wp.launch(
            kernel=_expand_colored_contact_groups,
            dim=contact_count + 1,
            inputs=[
                active,
                group_count,
                uio,
                sorter.sorted_to_unsorted_map,
                cids,
                group_starts,
                groups_by_color,
                scratch,
                ids_by_color,
                final_group_starts,
            ],
            device=self.device,
        )

        self.assertEqual(int(group_count.numpy()[0]), 3)
        self.assertEqual(int(num_colors.numpy()[0]), 2)
        np.testing.assert_array_equal(color_starts.numpy()[:3], [0, 2, 3])
        np.testing.assert_array_equal(ids_by_color.numpy(), [0, 2, 1, 4, 3, 5])
        np.testing.assert_array_equal(final_group_starts.numpy()[:4], [0, 2, 4, 6])

    def test_03g3e_scc_compact_contact_topology_cache(self):
        """Reuse only exact effective-body topology while rebuilding manifold expansion."""
        capacity = 6
        active = wp.array([4], dtype=wp.int32, device=self.device)
        group_prefix = wp.array([1, 1, 2, 3, 0, 0], dtype=wp.int32, device=self.device)
        group_starts = wp.array([0, 2, 3, 0, 0, 0], dtype=wp.int32, device=self.device)
        sorter = KeySorter(max_num_keys=capacity, device=self.device)
        sorter.sorted_to_unsorted_map.assign([0, 1, 2, 3, 4, 5])
        cids = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32, device=self.device)
        bodies = wp.array(
            [wp.vec2i(0, 1), wp.vec2i(0, 1), wp.vec2i(1, 2), wp.vec2i(3, -1), wp.vec2i(3, -1), wp.vec2i(0, 1)],
            dtype=wp.vec2i,
            device=self.device,
        )
        uio = wp.zeros(1, dtype=wp.int32, device=self.device)
        body_masks = wp.zeros(5, dtype=wp.uint64, device=self.device)
        group_colors = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        num_colors = wp.zeros(1, dtype=wp.int32, device=self.device)
        group_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        color_starts = wp.zeros(capacity + 1, dtype=wp.int32, device=self.device)
        groups_by_color = wp.empty(capacity, dtype=wp.int32, device=self.device)
        cached_pairs = wp.empty(capacity, dtype=wp.vec2i, device=self.device)
        cached_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        cached_num_colors = wp.zeros(1, dtype=wp.int32, device=self.device)
        cached_color_starts = wp.empty(capacity + 1, dtype=wp.int32, device=self.device)
        valid = wp.zeros(1, dtype=wp.int32, device=self.device)
        changed = wp.zeros(1, dtype=wp.int32, device=self.device)

        def compare():
            changed.zero_()
            wp.launch(
                _compare_compact_contact_topology,
                dim=capacity,
                inputs=[
                    active,
                    group_prefix,
                    uio,
                    sorter.sorted_to_unsorted_map,
                    cids,
                    bodies,
                    group_starts,
                    cached_pairs,
                    cached_count,
                    valid,
                    changed,
                ],
                device=self.device,
            )

        def color():
            body_masks.zero_()
            wp.launch(
                _color_compact_contact_groups,
                dim=1,
                inputs=[
                    active,
                    group_prefix,
                    uio,
                    sorter.sorted_to_unsorted_map,
                    cids,
                    bodies,
                    wp.array(np.arange(body_masks.shape[0], dtype=np.int32), device=self.device),
                    body_masks,
                    group_starts,
                    group_colors,
                    num_colors,
                    group_count,
                    color_starts,
                    groups_by_color,
                    cached_pairs,
                    cached_count,
                    cached_num_colors,
                    cached_color_starts,
                    valid,
                    changed,
                ],
                device=self.device,
            )

        compare()
        self.assertEqual(int(changed.numpy()[0]), 1)
        color()
        self.assertEqual(int(valid.numpy()[0]), 1)
        self.assertEqual(int(cached_count.numpy()[0]), 3)
        np.testing.assert_array_equal(groups_by_color.numpy()[:3], [0, 2, 1])

        # The first manifold grows, but its ordered effective-body groups do not change.
        active.assign([5])
        group_prefix.assign([1, 1, 1, 2, 3, 0])
        group_starts.assign([0, 3, 4, 0, 0, 0])
        sorter.sorted_keys.fill_(12345)
        cids.assign([5, 0, 1, 2, 4, 3])
        compare()
        self.assertEqual(int(changed.numpy()[0]), 0)
        groups_before = groups_by_color.numpy().copy()
        color()
        np.testing.assert_array_equal(groups_by_color.numpy(), groups_before)
        sizes = wp.zeros(capacity + 1, dtype=wp.int32, device=self.device)
        wp.launch(
            _prepare_colored_contact_group_sizes,
            dim=capacity + 1,
            inputs=[active, group_count, group_starts, groups_by_color, sizes],
            device=self.device,
        )
        wp.utils.array_scan(sizes, sizes, inclusive=True)
        ids = wp.full(capacity, -1, dtype=wp.int32, device=self.device)
        expanded_starts = wp.zeros(capacity + 1, dtype=wp.int32, device=self.device)
        wp.launch(
            _expand_colored_contact_groups,
            dim=capacity + 1,
            inputs=[
                active,
                group_count,
                uio,
                sorter.sorted_to_unsorted_map,
                cids,
                group_starts,
                groups_by_color,
                sizes,
                ids,
                expanded_starts,
            ],
            device=self.device,
        )
        np.testing.assert_array_equal(ids.numpy()[:5], [5, 0, 1, 4, 2])
        np.testing.assert_array_equal(expanded_starts.numpy()[:4], [0, 3, 4, 5])

        # A changed effective pair must rebuild the exact greedy schedule.
        bodies.assign(
            [wp.vec2i(0, 1), wp.vec2i(0, 1), wp.vec2i(4, 2), wp.vec2i(3, -1), wp.vec2i(3, -1), wp.vec2i(0, 1)]
        )
        compare()
        self.assertEqual(int(changed.numpy()[0]), 1)
        color()
        self.assertEqual(int(cached_count.numpy()[0]), 3)
        np.testing.assert_array_equal(groups_by_color.numpy()[:3], [0, 1, 2])

        active.assign([0])
        compare()
        self.assertEqual(int(changed.numpy()[0]), 1)
        color()
        self.assertEqual(int(cached_count.numpy()[0]), 0)
        active.assign([5])
        compare()
        self.assertEqual(int(changed.numpy()[0]), 1)

        self.assertNotEqual(
            groups_by_color.ptr, sorter.sorted_keys.ptr + capacity * wp.types.type_size_in_bytes(wp.int32)
        )

    def test_03g4_scc_inequality_coloring_ignores_immovable_bodies(self):
        """Color contacts sharing an immovable body in parallel."""
        contact_count = 3
        contacts_model_active = wp.array([contact_count], dtype=wp.int32, device=self.device)
        contacts_wid = wp.zeros(contact_count, dtype=wp.int32, device=self.device)
        contacts_cid = wp.array([0, 1, 2], dtype=wp.int32, device=self.device)
        contacts_bid_ab = wp.array(
            [wp.vec2i(0, 1), wp.vec2i(0, 2), wp.vec2i(0, 3)],
            dtype=wp.vec2i,
            device=self.device,
        )
        body_inv_mass = wp.array([0.0, 1.0, 1.0, 1.0], dtype=wp.float32, device=self.device)
        problem_nl = wp.array([0], dtype=wp.int32, device=self.device)
        problem_nc = wp.array([contact_count], dtype=wp.int32, device=self.device)
        problem_cio = wp.array([0], dtype=wp.int32, device=self.device)
        problem_uio = wp.array([0], dtype=wp.int32, device=self.device)
        contact_indices = wp.full(contact_count, value=-1, dtype=wp.int32, device=self.device)
        inequality_bodies = wp.full(contact_count, value=wp.vec2i(-1, -1), dtype=wp.vec2i, device=self.device)

        wp.launch(
            kernel=_map_active_contacts,
            dim=contact_count,
            inputs=[
                contacts_model_active,
                contacts_wid,
                contacts_cid,
                contacts_bid_ab,
                body_inv_mass,
                wp.zeros(1, dtype=wp.int32, device=self.device),
                problem_nl,
                problem_cio,
                problem_uio,
                contact_indices,
                inequality_bodies,
            ],
            device=self.device,
        )

        body_color_masks = wp.zeros(shape=4, dtype=wp.uint64, device=self.device)
        inequality_colors = wp.full(contact_count, value=-1, dtype=wp.int32, device=self.device)
        inequality_num_colors = wp.zeros(shape=1, dtype=wp.int32, device=self.device)
        inequality_ids_by_color = wp.full(contact_count, value=-1, dtype=wp.int32, device=self.device)
        inequality_color_starts = wp.zeros(shape=contact_count + 1, dtype=wp.int32, device=self.device)
        inequality_group_starts = wp.zeros(shape=contact_count + 1, dtype=wp.int32, device=self.device)

        wp.launch(
            kernel=_group_mapped_scc_inequalities,
            dim=1,
            inputs=[
                wp.zeros(1, dtype=wp.int32, device=self.device),
                problem_nl,
                problem_nc,
                problem_uio,
                inequality_bodies,
                wp.array(np.arange(body_color_masks.shape[0], dtype=np.int32), device=self.device),
                body_color_masks,
                inequality_colors,
                inequality_num_colors,
                inequality_ids_by_color,
                inequality_color_starts,
                inequality_group_starts,
                inequality_group_starts,
                wp.bool(False),
            ],
            device=self.device,
        )

        np.testing.assert_array_equal(
            inequality_bodies.numpy(),
            [wp.vec2i(-1, 1), wp.vec2i(-1, 2), wp.vec2i(-1, 3)],
        )
        np.testing.assert_array_equal(inequality_colors.numpy(), [0, 0, 0])
        self.assertEqual(int(inequality_num_colors.numpy()[0]), 1)

    def test_11_scc_detects_contacts_at_moreau_midpoint(self):
        """Detect fast impacts at the pose used to assemble the SCC problem."""
        sphere_radius = 1.0
        box_half = 0.5
        time_step = 0.01

        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        builder.gravity = (0.0, 0.0, 0.0)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, gap=0.0, margin=0.0)
        sphere_body = builder.add_body(
            xform=wp.transform(p=wp.vec3(-3.05, 0.0, 0.0), q=wp.quat_identity()),
        )
        sphere_cfg = newton.ModelBuilder.ShapeConfig(
            density=10000.0,
            mu=0.0,
            gap=0.0,
            margin=0.0,
        )
        builder.add_shape_sphere(sphere_body, radius=sphere_radius, cfg=sphere_cfg)
        builder.add_shape_box(
            body=-1,
            hx=box_half,
            hy=box_half,
            hz=box_half,
            cfg=shape_cfg,
        )
        model = builder.finalize(device=self.device)

        config = SolverKamino.Config(
            dynamics_solver="scc",
            sparse_dynamics=True,
            sparse_jacobian=True,
            use_collision_detector=True,
            integrator="moreau",
            constraints=kamino_config.ConstraintStabilizationConfig(
                contact_recovery_time=time_step * (1.0 / 0.01 - 1.0), delta=0.0
            ),
            scc=kamino_config.SCCSolverConfig(
                max_alternating_iterations=8,
                bilateral_solve_interval=1,
            ),
        )
        solver = SolverKamino(model, config=config)
        state_0 = model.state()
        state_1 = model.state()
        body_qd = state_0.body_qd.numpy()
        body_qd[sphere_body, 0] = 11.0
        state_0.body_qd.assign(body_qd)

        max_overlap = 0.0
        for _ in range(30):
            solver.step(state_0, state_1, control=None, contacts=None, dt=time_step)
            state_0, state_1 = state_1, state_0
            position = state_0.body_q.numpy()[sphere_body, :3]
            outside = np.maximum(np.abs(position) - box_half, 0.0)
            overlap = sphere_radius - float(np.linalg.norm(outside))
            max_overlap = max(max_overlap, overlap)

        self.assertLess(max_overlap, 0.08)

    def test_08ca_scc_penetration_recovery_does_not_lock_tangent_motion(self):
        """Keep penetration recovery from creating artificial static friction."""
        friction = 0.5
        dt = 1.0e-3
        applied_force = 300.0

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=friction, gap=0.0, margin=0.0)
        body = builder.add_link(
            xform=wp.transformf((0.0, 0.0, 0.05), wp.quat_identity()),
            mass=1.0,
        )
        builder.add_shape_sphere(body=body, radius=0.1, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.add_ground_plane(cfg=shape_cfg)
        model = builder.finalize(device=self.device)
        body_force = np.zeros((model.body_count, 6), dtype=np.float32)
        body_force[body, 0] = applied_force

        slips = []
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                config = SolverKamino.Config(
                    dynamics_solver="scc",
                    use_collision_detector=True,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse,
                    collision_detector=kamino_config.CollisionDetectorConfig(
                        max_contacts=16,
                        max_contacts_per_world=16,
                        max_contacts_per_pair=8,
                    ),
                )
                solver = SolverKamino(model, config=config)
                state_0 = model.state()
                state_1 = model.state()
                control = model.control()
                control.body_f.assign(body_force)
                solver.step(state_0, state_1, control=control, contacts=None, dt=dt)

                self.assertEqual(int(solver._contacts_kamino.world_active_contacts.numpy()[0]), 1)
                body_qd = state_1.body_qd.numpy()[body]
                slip = float(body_qd[0] - 0.1 * body_qd[4])
                slips.append(slip)
                self.assertGreater(slip, 0.02)

        self.assertAlmostEqual(slips[0], slips[1], delta=1.0e-6)

    def test_compact_schur_preserves_padded_capacity(self):
        """Pack both Gram implementations densely without overwriting padded capacity."""
        if not self.device.is_cuda:
            self.skipTest("Tiled Schur construction requires CUDA")
        njc, nu, stride, offset = 3, 2, 4, 3
        coupling = np.arange(1, njc * nu + 1, dtype=np.float32).reshape(njc, nu)
        lower = np.diag(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        white = np.linalg.solve(lower, coupling)
        full = np.linalg.solve(lower.T, white)
        capacity = offset + njc * stride + 2

        def i32(values):
            return wp.array(values, dtype=wp.int32, device=self.device)

        response = np.full(capacity, np.nan, dtype=np.float32)
        response[offset : offset + njc * nu] = white.ravel()
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                schur = wp.full(capacity, -123.0, dtype=wp.float32, device=self.device)
                correction = wp.full(njc + nu, 99.0, dtype=wp.float32, device=self.device)
                inputs = [
                    i32([njc + nu]),
                    i32([njc]),
                    i32([0]),
                    i32([offset]),
                    i32([stride]),
                    wp.array(response, dtype=wp.float32, device=self.device),
                    schur,
                    correction,
                ]
                wp.launch(
                    _assemble_compact_unilateral_schur_blocked if blocked else _assemble_compact_unilateral_schur_tiled,
                    dim=(1, 256) if blocked else (1, 16, 128),
                    inputs=inputs if blocked else [*inputs, 16, 0],
                    block_dim=256 if blocked else 128,
                    device=self.device,
                )
                expected = np.full(capacity, -123.0, dtype=np.float32)
                expected[offset : offset + nu * nu] = (coupling.T @ full).T.ravel()
                np.testing.assert_allclose(schur.numpy(), expected, atol=1.0e-6, rtol=1.0e-6)
                np.testing.assert_array_equal(correction.numpy(), [99.0] * njc + [0.0] * nu)

    def test_compact_schur_uses_response_capacity(self):
        """Pack Schur matrices into spare response capacity without crossing world bounds."""
        if not self.device.is_cuda:
            self.skipTest("Tiled Schur construction requires CUDA")

        def i32(values):
            return wp.array(values, dtype=wp.int32, device=self.device)

        white = np.arange(6, dtype=np.float32).reshape(3, 2) * 0.1
        response = wp.array(np.pad(white.T.copy().ravel(), (0, 14)), dtype=wp.float32, device=self.device)
        schur = wp.full(20, -123.0, dtype=wp.float32, device=self.device)
        correction = wp.full(11, 99.0, dtype=wp.float32, device=self.device)
        wp.launch(
            _assemble_compact_unilateral_schur_tiled,
            dim=(3, 16, 128),
            inputs=[
                i32([5, 6, 0]),
                i32([2, 2, 0]),
                i32([0, 5, 11]),
                i32([0, 10, 20]),
                i32([5, 5, 0]),
                response,
                schur,
                correction,
                16,
                0,
            ],
            block_dim=128,
            device=self.device,
        )
        expected = np.full(20, -123.0, dtype=np.float32)
        expected[:9] = (white @ white.T).ravel()
        np.testing.assert_allclose(schur.numpy(), expected, atol=1.0e-7, rtol=1.0e-6)
        expected_correction = np.full(11, 99.0, dtype=np.float32)
        expected_correction[2:5] = 0.0
        np.testing.assert_array_equal(correction.numpy(), expected_correction)

    def test_forward_schur_matches_direct_elimination(self):
        """Match direct elimination with ragged worlds, scaling, and permutation."""
        if not self.device.is_cuda:
            self.skipTest("Cooperative response construction requires CUDA")
        rng = np.random.default_rng(42)
        joint_counts = [33, 0, 97, 2, 5]
        unilateral_counts = [5, 0, 35, 3, 7]
        response_strides = [5, 0, 35, 3, 10]
        totals = np.array(joint_counts) + unilateral_counts
        problem_offsets = np.cumsum(np.concatenate(([0], totals[:-1])))
        matrix_offsets, vector_offsets, response_offsets = [], [], []
        factors, scaling, permutations, couplings = [], [], [], []
        expected = []
        for n, nu, stride in zip(joint_counts, unilateral_counts, response_strides, strict=True):
            matrix_offsets.append(len(factors))
            vector_offsets.append(len(scaling))
            response_offsets.append(len(couplings))
            lower = np.tril(rng.normal(0.0, 0.05, (n, n))) + np.eye(n)
            lower[np.tril_indices(n, -12)] = 0.0
            scale = rng.uniform(0.5, 1.5, n)
            permutation = rng.permutation(n)
            coupling = rng.normal(size=(n, nu))
            coupling[permutation[: n // 2]] = 0.0
            if nu:
                coupling[:, -1] = 0.0
            # Compare the exact float32 inputs against float64 reference solves.
            lower, scale, coupling = [a.astype(np.float32) for a in (lower, scale, coupling)]
            white = np.linalg.solve(lower.astype(np.float64), (scale[:, None] * coupling)[permutation])
            response = np.empty_like(white)
            response[permutation] = np.linalg.solve(lower.T.astype(np.float64), white)
            response *= scale[:, None]
            expected.append((white, coupling.T @ response, response))
            factors.extend(lower.ravel())
            scaling.extend(scale)
            permutations.extend(permutation)
            if nu * nu <= n * stride:
                # Compact worlds store the coupling densely with row stride nu.
                couplings.extend(np.pad(coupling.ravel(), (0, n * (stride - nu))))
            else:
                couplings.extend(np.pad(coupling, ((0, 0), (0, stride - nu))).ravel())

        def i32(values):
            return wp.array(values, dtype=wp.int32, device=self.device)

        def f32(values):
            return wp.array(values, dtype=wp.float32, device=self.device)

        dims = i32(np.array(joint_counts) + unilateral_counts)
        joints = i32(joint_counts)
        offsets = i32(response_offsets)
        strides = i32(response_strides)
        coupling = f32(couplings)
        workspace = wp.zeros(len(couplings), dtype=wp.float32, device=self.device)
        response = wp.zeros_like(workspace)
        row_start = wp.zeros(len(scaling), dtype=wp.int32, device=self.device)
        factor_rows = f32(make_row_storage(np.asarray(factors), matrix_offsets, np.square(joint_counts)))
        wp.launch(
            _find_bilateral_factor_row_start,
            dim=(5, max(joint_counts)),
            inputs=[joints, joints, i32(vector_offsets), factor_rows, row_start],
            device=self.device,
        )
        expected_starts = []
        for n, offset in zip(joint_counts, matrix_offsets, strict=True):
            lower = np.array(factors[offset : offset + n * n]).reshape(n, n)
            expected_starts.extend(int(np.flatnonzero(lower[row])[0]) // 16 * 16 for row in range(n))
        np.testing.assert_array_equal(row_start.numpy(), expected_starts)
        solve_response = wp.launch(
            _solve_bilateral_unilateral_response_cooperative,
            dim=5 * 18 * 32,
            inputs=[
                dims,
                joints,
                joints,
                i32(vector_offsets),
                f32(scaling),
                factor_rows,
                i32(permutations),
                True,
                offsets,
                strides,
                coupling,
                workspace,
                response,
                0,
                18,
                True,
                row_start,
                False,
            ],
            block_dim=128,
            device=self.device,
            record_cmd=True,
        )
        solve_response.launch()
        actual_response = response.numpy()
        row_start.zero_()
        solve_response.launch()
        np.testing.assert_array_equal(response.numpy(), actual_response)
        wp.launch(
            _assemble_compact_unilateral_schur_blocked,
            dim=(5, 256),
            inputs=[
                dims,
                joints,
                i32(problem_offsets),
                offsets,
                strides,
                response,
                workspace,
                wp.zeros(int(totals.sum()), dtype=wp.float32, device=self.device),
            ],
            block_dim=256,
            device=self.device,
        )
        actual_schur = workspace.numpy()
        workspace.fill_(float("nan"))
        wp.launch(
            _assemble_compact_unilateral_schur_tiled,
            dim=(5, 16, 128),
            inputs=[
                dims,
                joints,
                i32(problem_offsets),
                offsets,
                strides,
                response,
                workspace,
                wp.zeros(int(totals.sum()), dtype=wp.float32, device=self.device),
                16,
                0,
            ],
            block_dim=128,
            device=self.device,
        )
        tiled_schur = workspace.numpy()
        for n, nu, stride, offset, reference in zip(
            joint_counts, unilateral_counts, response_strides, response_offsets, expected, strict=True
        ):
            white, schur, full = reference
            if nu * nu <= n * stride:
                np.testing.assert_allclose(
                    actual_response[offset : offset + n * nu].reshape(n, nu), white, atol=2.0e-6, rtol=2.0e-6
                )
                np.testing.assert_allclose(
                    actual_schur[offset : offset + nu * nu].reshape(nu, nu), schur.T, atol=5.0e-6, rtol=5.0e-6
                )
                np.testing.assert_allclose(
                    tiled_schur[offset : offset + nu * nu].reshape(nu, nu), schur.T, atol=5.0e-6, rtol=5.0e-6
                )
            else:
                np.testing.assert_allclose(
                    actual_response[offset : offset + n * stride].reshape(n, stride)[:, :nu],
                    full,
                    atol=2.0e-6,
                    rtol=2.0e-6,
                )


@wp.kernel
def _eval_bilateral_diagonal_shift(
    kinematic_cts_offset: wp.array[wp.int32], shifts: wp.array2d[wp.float32], out: wp.array2d[wp.float32]
):
    wid, row = wp.tid()
    out[wid, row] = bilateral_diagonal_shift(wid, row, kinematic_cts_offset, shifts)


class TestSCCRedundantKinematics(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.device = wp.get_device(test_context.device)
        setup_test_output(self)

    def _make_solver(self, test: TestSetup, sparse: bool, **kwargs) -> SCCSolver:
        """Create an SCC solver of the bilateral four-bar problem."""
        config = kamino_config.SCCSolverConfig(
            max_alternating_iterations=300, inequality_sweeps_per_iteration=1, tolerance=1e-5, **kwargs
        )
        return SCCSolver(
            model=test.model,
            data=test.data,
            limits=test.limits,
            contacts=test.contacts,
            jacobians=test.jacobians if sparse else None,
            problem=test.problem,
            config=config,
        )

    def _solve(self, test: TestSetup, solver: SCCSolver):
        test.build()
        solver.coldstart()
        solver.solve(test.problem)

    def test_00_redundant_rows_bound_internal_stress(self):
        """Check that dropping the redundant joint rows bounds the internal stress of a free velocity leaking into
        the null space, and keeps the solution velocities."""
        for sparse, solver_type in product((False, True), ("LLTB", "LLTBRCM", "LDL")):
            with self.subTest(sparse=sparse, bilateral_solver_type=solver_type):
                lambdas, v_plus = {}, {}
                for detect, leak in product((False, True), (0.0, 1e-3)):
                    test = make_redundant_fourbar(self.device, sparse)
                    solver = self._make_solver(
                        test, sparse, bilateral_solver_type=solver_type, detect_redundant_kinematics=detect
                    )
                    test.build()
                    v_free = np.abs(test.problem.data.v_f.numpy()).max()
                    bases = delassus_null_bases(test.problem)
                    add_null_components(test.problem, test.problem.data.v_f, bases, leak)
                    if detect:
                        solver.detect_redundant_kinematics(test.problem)
                    solver.coldstart()
                    solver.solve(test.problem)
                    _assert_solution_finite(self, solver)
                    lambdas[detect, leak] = solver.data.solution.lambdas.numpy()
                    v_plus[detect, leak] = solver.data.solution.v_plus.numpy()

                # Check that exactly the redundant rows are shifted and carry no impulse
                shifted = solver.data.state.redundant_shifts.numpy() > 0.0
                vio = test.problem.data.vio.numpy()
                offset = test.model.info.joint_kinematic_cts_group_offset.numpy()
                scale = np.abs(lambdas[True, 0.0]).max()
                for w, basis in enumerate(bases):
                    rows = vio[w] + offset[w] + np.flatnonzero(shifted[w])
                    self.assertEqual(len(rows), basis.shape[1])
                    np.testing.assert_allclose(lambdas[True, 1e-3][rows], 0.0, atol=1e-3 * scale)

                # Check that the leak changes the impulses much less with the shifts
                stress = {
                    detect: np.abs(lambdas[detect, 1e-3] - lambdas[detect, 0.0]).max() for detect in (False, True)
                }
                self.assertGreater(stress[False], 100.0 * stress[True])

                # Check that the shifts keep the velocities, up to the diagonal floor that they replace
                np.testing.assert_allclose(v_plus[True, 0.0], v_plus[False, 0.0], rtol=0.0, atol=1e-4 * v_free)

    def test_01_redundant_kinematics_update(self):
        """Check that the update modes keep the dropped rows of the detection, also across resets if detected once."""
        for sparse in (False, True):
            with self.subTest(sparse=sparse):
                lambdas, shifted = {}, {}
                for update in ("always", "checked", "once"):
                    test = make_redundant_fourbar(self.device, sparse)
                    solver = self._make_solver(
                        test, sparse, detect_redundant_kinematics=True, redundant_kinematics_update=update
                    )
                    shifts = solver.data.state.redundant_shifts
                    self.assertEqual(solver.detects_redundant_kinematics_once, update == "once")

                    # Check that only the detection of the `"once"` mode releases its scratch memory
                    self.assertEqual(solver._redundant_joints is None, update == "once")
                    if update == "once":
                        test.build()
                        num_dropped = solver.detect_redundant_kinematics(test.problem)
                        np.testing.assert_array_equal(num_dropped, (shifts.numpy() > 0.0).sum(axis=1))
                    else:
                        with self.assertRaises(RuntimeError):
                            solver.detect_redundant_kinematics(test.problem)
                    for _ in range(2):
                        self._solve(test, solver)
                    shifted[update] = shifts.numpy() > 0.0
                    lambdas[update] = solver.data.solution.lambdas.numpy().copy()

                    # Check that a reset clears the dropped rows, unless they are detected once
                    solver.reset()
                    self.assertEqual(bool(np.any(shifts.numpy() > 0.0)), update == "once")
                    self._solve(test, solver)
                    np.testing.assert_array_equal(shifts.numpy() > 0.0, shifted[update])

                # Check that all detect the same rows and give the same solution
                self.assertGreater(int(shifted["always"].sum()), 0)
                for update in ("checked", "once"):
                    np.testing.assert_array_equal(shifted[update], shifted["always"])
                    np.testing.assert_allclose(
                        lambdas[update], lambdas["always"], rtol=0.0, atol=1e-4 * np.abs(lambdas["always"]).max()
                    )

    def test_01a_kinematic_rows_skip_floor_with_detection(self):
        """Check that only the kinematic rows covered by the shifts skip the bilateral floor."""
        floor = np.float32(BILATERAL_DIAGONAL_FLOOR)
        offset = wp.array([1, 2], dtype=wp.int32, device=self.device)
        for shifts, expected in (
            (np.zeros((2, 0)), [[floor] * 4, [floor] * 4]),
            (np.array([[0.0, 1.0], [1.0, 0.0]]), [[floor, 0.0, 1.0, floor], [floor, floor, 1.0, 0.0]]),
        ):
            with self.subTest(covered_rows=shifts.shape[1]):
                out = wp.zeros((2, 4), dtype=wp.float32, device=self.device)
                wp.launch(
                    _eval_bilateral_diagonal_shift,
                    dim=out.shape,
                    inputs=[offset, wp.array(shifts, dtype=wp.float32, device=self.device), out],
                    device=self.device,
                )
                np.testing.assert_array_equal(out.numpy(), np.array(expected, dtype=np.float32))

    def test_02_public_solver_detects_once_at_creation(self):
        """Check that the public solver detects the redundant rows of models with loops at creation, not in steps,
        if enabled."""
        self.assertFalse(kamino_config.SCCSolverConfig().detect_redundant_kinematics)
        self.assertEqual(kamino_config.SCCSolverConfig().redundant_kinematics_update, "once")
        for sparse in (False, True):
            for name, builder_fn, detect, has_loops in (
                ("fourbar", basics.build_boxes_fourbar, True, True),
                ("fourbar_default", basics.build_boxes_fourbar, False, True),
                ("nunchaku", basics.build_boxes_nunchaku, True, False),
            ):
                with self.subTest(sparse=sparse, model=name):
                    model = builder_fn(ground=False).finalize(device=self.device)
                    config = SolverKamino.Config(dynamics_solver="scc", sparse_dynamics=sparse, sparse_jacobian=sparse)
                    config.scc.detect_redundant_kinematics = detect
                    solver = SolverKamino(model, config=config)
                    solver_fd = solver._solver_kamino.solver_fd
                    self.assertEqual(solver_fd.detects_redundant_kinematics_once, detect and has_loops)
                    shifts = solver_fd.data.state.redundant_shifts
                    self.assertEqual(int(np.count_nonzero(shifts.numpy())) > 0, detect and has_loops)

                    # Check that the shifts cover the kinematic rows, which then skip the floor, if enabled
                    self.assertEqual(shifts.shape[1] > 0, detect)

                    # Check that the steps do not detect the redundant rows
                    state_in, state_out = model.state(), model.state()
                    with mock.patch.object(solver_fd, "_detect_redundant_rows") as detect_rows:
                        solver.step(state_in, state_out, control=None, contacts=None, dt=1e-3)
                    detect_rows.assert_not_called()
                    self.assertTrue(np.all(np.isfinite(state_out.body_q.numpy())))


class TestSCCSparseDecoupledJointRows(NewtonTestCase):
    """Sparse SCC applies the change of variables of decoupled joint rows like dense SCC.

    A chain with 36 joint rows takes the cooperative and compact Schur sparse paths on CUDA, which
    form row products and matrix entries from the Jacobian blocks themselves.
    """

    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        setup_test_output(self)

    @staticmethod
    def _build_armature_dominant_chain(num_worlds: int = 1, effort_limit: float = 1.0, ground: bool = False):
        """Build a 6-joint chain with friction and effort-limited PD on every joint, armature 100x body inertia.

        Args:
            num_worlds: Number of worlds, each with a copy of the chain.
            effort_limit: Effort limit of every joint.
            ground: Whether to rest a sphere on each link on a ground plane, which adds contacts.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        SolverKamino.register_custom_attributes(builder)
        shape_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, gap=0.0, margin=0.0)
        radius = 0.02
        parent, joints = -1, []
        for k in range(6):
            # The body inertia about each axis is 1e-3, and the armature 0.1
            body = builder.add_link(
                mass=0.01, com=wp.vec3(0.05, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * 1.0e-3), lock_inertia=True
            )
            if ground:
                builder.add_shape_sphere(
                    body=body, xform=wp.transform(wp.vec3(0.05, 0.0, 0.0)), radius=radius, cfg=shape_cfg
                )
            joints.append(
                builder.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.1 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                    axis=(newton.Axis.Z, newton.Axis.Y, newton.Axis.X)[k % 3],
                    armature=0.1,
                    friction=0.05,
                    target_ke=100.0,
                    target_kd=10.0,
                    effort_limit=effort_limit,
                    actuator_mode=newton.JointTargetMode.POSITION,
                )
            )
            parent = body
        builder.add_articulation(joints)
        if ground:
            builder.add_ground_plane(height=-radius, cfg=shape_cfg)
        if num_worlds > 1:
            scene = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            SolverKamino.register_custom_attributes(scene)
            scene.replicate(builder, num_worlds)
            builder = scene
        return builder.finalize(device=test_context.device)

    @staticmethod
    def _rollout_armature_dominant_chain(
        model, config, num_worlds: int = 1, steps: int = 3, capture: bool = False, seeds: tuple[int, ...] = (0,)
    ) -> tuple[SolverKamino, np.ndarray]:
        """Step the chain from fixed velocities and targets, and return the joint velocities after each step.

        With ``capture``, the steps run in a CUDA graph of two steps, which the joint block solver
        requires, and the velocities are returned after every second step. A first step on separate
        states allocates the solver outside the capture.

        Args:
            seeds: Seeds of the random velocities and targets; world ``w`` uses ``seeds[w % len(seeds)]``.
        """
        patterns = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            targets = rng.uniform(-0.3, 0.3, model.joint_coord_count // num_worlds)
            patterns.append((targets, rng.uniform(-0.5, 0.5, model.joint_dof_count // num_worlds)))
        worlds = [patterns[w % len(patterns)] for w in range(num_worlds)]
        solver = SolverKamino(model, config)
        model.joint_q.zero_()
        model.joint_qd.assign(np.concatenate([velocities for _, velocities in worlds]))
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        control = model.control()
        control.joint_target_q.assign(np.concatenate([targets for targets, _ in worlds]))
        velocities = []
        if capture:
            warmup_in, warmup_out = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, warmup_in)
            solver.step(warmup_in, warmup_out, control=control, contacts=None, dt=0.005)
            with wp.ScopedCapture() as graph:
                solver.step(state_in, state_out, control=control, contacts=None, dt=0.005)
                solver.step(state_out, state_in, control=control, contacts=None, dt=0.005)
            for _ in range(steps // 2):
                wp.capture_launch(graph.graph)
                velocities.append(state_in.joint_qd.numpy().reshape(num_worlds, -1))
            return solver, np.array(velocities)
        for _ in range(steps):
            solver.step(state_in, state_out, control=control, contacts=None, dt=0.005)
            state_in, state_out = state_out, state_in
            velocities.append(state_in.joint_qd.numpy().reshape(num_worlds, -1))
        return solver, np.array(velocities)

    def test_sparse_matches_dense_on_armature_dominant_chain(self):
        """Match dense SCC with friction and effort-limited PD on every joint of an armature-dominant chain."""
        model = self._build_armature_dominant_chain()

        def rollout(config):
            return self._rollout_armature_dominant_chain(model, config)

        for use_schur_complement, unilateral_solver in product((True, False), ("pgs", "apgd")):
            configs = []
            for factory in (make_scc_dense_config, make_scc_sparse_config):
                config = factory()
                config.scc.use_schur_complement = use_schur_complement
                config.scc.unilateral_solver = unilateral_solver
                configs.append(config)
            with self.subTest(use_schur_complement=use_schur_complement, unilateral_solver=unilateral_solver):
                (_, dense), (solver, sparse) = rollout(configs[0]), rollout(configs[1])
                np.testing.assert_allclose(sparse, dense, rtol=0.0, atol=1.0e-4 * np.max(np.abs(dense)))
                if use_schur_complement and wp.get_device(test_context.device).is_cuda:
                    # The chain must keep taking the paths that form row products and matrix
                    # entries from the Jacobian blocks themselves.
                    path = solver._solver_kamino._solver_fd._sparse_path
                    self.assertTrue(_can_use_cooperative_articulation(path))
                    self.assertGreaterEqual(path.size.max_of_num_bilateral_joint_cts, 32)
                    self.assertGreaterEqual(path.max_alternating_iterations, 4)

    def test_effort_limit_condensation_with_decoupled_rows(self):
        """Match dense SCC when the compact PGS solve condenses the decoupled effort rows of the chain.

        The condensation requires contacts and certifies only interior effort rows, so the links
        rest on the ground and the effort limit stays above the PD effort.
        """
        if not wp.get_device(test_context.device).is_cuda:
            self.skipTest("The effort-limit condensation runs only on CUDA.")
        model = self._build_armature_dominant_chain(effort_limit=100.0, ground=True)
        configs = []
        for factory in (make_scc_dense_config, make_scc_sparse_config):
            config = factory(
                collision_detector=kamino_config.CollisionDetectorConfig(
                    max_contacts=16, max_contacts_per_world=16, max_contacts_per_pair=8
                )
            )
            config.use_collision_detector = True
            config.scc.use_schur_complement = True
            config.scc.unilateral_solver = "pgs"
            configs.append(config)
        certified = []

        def publish(condensation, compact_inputs, original=EffortLimitCondensation.publish):
            # Count the worlds whose condensed candidate passed certification and gets published
            eligible, failure = condensation.eligible.numpy(), condensation.failure.numpy()
            certified.append(int(np.count_nonzero((eligible != 0) & (failure == 0))))
            return original(condensation, compact_inputs)

        _, dense = self._rollout_armature_dominant_chain(model, configs[0])
        with mock.patch.object(EffortLimitCondensation, "publish", autospec=True, side_effect=publish):
            solver, sparse = self._rollout_armature_dominant_chain(model, configs[1])
        path = solver._solver_kamino._solver_fd._sparse_path
        self.assertIsNotNone(solver._solver_kamino._problem_fd.joint_decoupling)
        self.assertIsNotNone(path.effort_limit_condensation)
        # With contacts, dense and sparse SCC differ by about 1e-4 of the velocity scale, also with tight
        # tolerances
        np.testing.assert_allclose(sparse, dense, rtol=0.0, atol=1.0e-3 * np.max(np.abs(dense)))
        # Every step publishes the certified candidate, not the ordinary PGS fallback
        self.assertEqual(certified, [1, 1, 1])

    def test_large_batch_matches_single_world_dense(self):
        """Match dense SCC in every world of a captured 2048-world batch of armature-dominant chains.

        Captured large batches solve with the joint block solver and the packed bilateral-unilateral
        coupling, which applies the body share and couplings of decoupled joint rows itself.
        """
        if not wp.get_device(test_context.device).is_cuda or not wp.is_conditional_graph_supported():
            self.skipTest("The joint block solver requires CUDA conditional graphs.")
        num_worlds, seeds = 2048, (0, 1, 2)
        config = make_scc_dense_config()
        config.scc.use_schur_complement = True
        model = self._build_armature_dominant_chain()
        # A dense single-world reference for each pattern of velocities and targets, which alternate
        # across the batch so that results read from the wrong world don't match.
        references = [
            self._rollout_armature_dominant_chain(model, config, steps=4, seeds=(seed,))[1][1::2, 0] for seed in seeds
        ]
        dense = np.stack([references[w % len(seeds)] for w in range(num_worlds)], axis=1)
        config = make_scc_sparse_config()
        config.scc.use_schur_complement = True
        model = self._build_armature_dominant_chain(num_worlds)
        solver, sparse = self._rollout_armature_dominant_chain(
            model, config, num_worlds, steps=4, capture=True, seeds=seeds
        )
        self.assertIsNotNone(solver._solver_kamino._problem_fd.joint_decoupling)
        path = solver._solver_kamino._solver_fd._sparse_path
        self.assertIsNotNone(path.joint_block_solver)
        self.assertIsNotNone(path.packed_coupling)
        np.testing.assert_allclose(sparse, dense, rtol=0.0, atol=1.0e-4 * np.max(np.abs(dense)))

    def test_raw_jacobian_transpose_matches_column_major_with_decoupled_rows(self):
        """Apply the body Jacobian of decoupled joint rows in the raw transpose product used by large batches."""
        model = self._build_armature_dominant_chain()
        config = make_scc_sparse_config()
        config.scc.use_schur_complement = True
        solver = SolverKamino(model, config)
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        solver.step(state_in, state_out, control=model.control(), contacts=None, dt=0.005)

        problem = solver._solver_kamino._problem_fd
        self.assertIsNotNone(problem.joint_decoupling)
        delassus = problem.delassus
        rng = np.random.default_rng(1)
        impulses = wp.array(rng.uniform(-1.0, 1.0, problem.data.P.shape[0]).astype(np.float32), device=delassus.device)
        mask = wp.ones(delassus.constraint_jacobian.num_matrices, dtype=wp.bool, device=delassus.device)
        products = []
        for raw in (False, True):
            delassus._set_raw_transpose_enabled(raw)
            delassus.update()
            product = wp.zeros_like(delassus._vec_temp_body_space)
            delassus.apply_jacobian_transpose(impulses, product, mask)
            products.append(product.numpy())
        column_major, raw = products
        np.testing.assert_allclose(raw, column_major, rtol=0.0, atol=1.0e-6 * np.max(np.abs(column_major)))


if __name__ == "__main__":
    newton.utils.setup_console_logging()
    setup_tests()
    unittest.main()
