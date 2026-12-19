# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the :class:`SolverKaminoImpl` class"""

import dataclasses
import logging
import time
import unittest
import warnings
from itertools import product
from types import SimpleNamespace
from typing import Literal
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton._src.solvers.kamino.config as kamino_config
from newton._src.geometry.types import GeoType
from newton._src.sim.shape_contact_pairs import _ShapeContactPairs
from newton._src.solvers.kamino._src.core.control import ControlKamino
from newton._src.solvers.kamino._src.core.data import DataKamino
from newton._src.solvers.kamino._src.core.joints import JointActuationType
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.core.state import StateKamino
from newton._src.solvers.kamino._src.dynamics import DualProblem
from newton._src.solvers.kamino._src.geometry.contacts import ContactsKamino
from newton._src.solvers.kamino._src.integrators import ContactDetector, IntegratorMoreauJean
from newton._src.solvers.kamino._src.kinematics.jacobians import DenseSystemJacobians, SparseSystemJacobians
from newton._src.solvers.kamino._src.kinematics.joints import JointCorrectionMode, compute_joints_data
from newton._src.solvers.kamino._src.kinematics.limits import LimitsKamino
from newton._src.solvers.kamino._src.linalg import LDLBlockSparseSolver, LLTBlockedSolver
from newton._src.solvers.kamino._src.solver_kamino_impl import SolverKaminoImpl
from newton._src.solvers.kamino._src.solvers import PADMMSolver
from newton._src.solvers.kamino._src.solvers.common import tolerance_scaled_residual
from newton._src.solvers.kamino._src.utils.sim.simulator import Simulator
from newton._src.solvers.kamino.examples import print_progress_bar
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import expect_contact_capacity_warning, setup_test_output, setup_tests, test_context
from newton.tests.kamino.utils.make import NewtonContactDetector
from newton.tests.kamino.utils.sampling import sample_world_mask
from newton.tests.unittest_utils import NewtonTestCase
from newton.tests.utils import basics
from newton.tests.utils.basics import build_boxes_fourbar
from newton.tests.utils.testing import build_binary_revolute_joint_test, build_shape_pairs_test

logger = logging.getLogger(__name__)

###
# Module configs
###

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

BASE_HEIGHT = 0.5
SIM_DT = 1.0 / 60.0
UNIT_INERTIA = wp.mat33(0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1)

###
# Kernels
###


@wp.kernel
def _test_control_callback(
    model_dt: wp.array[wp.float32],
    data_time: wp.array[wp.float32],
    control_tau_j: wp.array[wp.float32],
):
    """
    An example control callback kernel.
    """
    # Retrieve the world index from the thread ID
    wid = wp.tid()

    # Get the fixed time-step and current time
    dt = model_dt[wid]
    t = data_time[wid]

    # Define the time window for the active external force profile
    t_start = wp.float32(0.0)
    t_end = 10.0 * dt

    # Compute the first actuated joint index for the current world
    aid = wid * 2 + 0

    # Apply a time-dependent external force
    if t > t_start and t < t_end:
        control_tau_j[aid] = 0.1
    else:
        control_tau_j[aid] = 0.0


###
# Launchers
###


def test_prestep_callback(
    solver: SolverKaminoImpl,
    state_in: StateKamino,
    state_out: StateKamino,
    control: ControlKamino,
    contacts: ContactsKamino,
):
    """
    A control callback function
    """
    wp.launch(
        _test_control_callback,
        dim=solver._model.size.num_worlds,
        inputs=[
            solver._model.time.dt,
            solver._data.time.time,
            control.tau_j,
        ],
        device=solver.device,
    )


###
# Utils
###

rtol = 1e-7
atol = 1e-6


def assert_solver_config(testcase: unittest.TestCase, config: SolverKaminoImpl.Config):
    testcase.assertIsInstance(config, SolverKaminoImpl.Config)
    testcase.assertIsInstance(config.constraints, kamino_config.ConstraintStabilizationConfig)
    testcase.assertIsInstance(config.dynamics, kamino_config.ConstrainedDynamicsConfig)
    testcase.assertIsInstance(config.padmm, kamino_config.PADMMSolverConfig)
    testcase.assertIsInstance(config.lox, kamino_config.LOXSolverConfig)
    testcase.assertIsInstance(config.rotation_correction, str)


def assert_solver_components(testcase: unittest.TestCase, solver: SolverKaminoImpl):
    testcase.assertIsInstance(solver, SolverKaminoImpl)
    testcase.assertIsInstance(solver.config, SolverKaminoImpl.Config)
    testcase.assertIsInstance(solver._model, ModelKamino)
    testcase.assertIsInstance(solver._data, DataKamino)
    testcase.assertIsInstance(solver._limits, LimitsKamino)
    if solver._problem_fd.sparse:
        testcase.assertIsInstance(solver._jacobians, SparseSystemJacobians)
    else:
        testcase.assertIsInstance(solver._jacobians, DenseSystemJacobians)
    testcase.assertIsInstance(solver._problem_fd, DualProblem)
    testcase.assertIsInstance(solver._solver_fd, PADMMSolver)


def assert_states_equal(testcase: unittest.TestCase, state_0: StateKamino, state_1: StateKamino):
    testcase.assertIsInstance(state_0, StateKamino)
    testcase.assertIsInstance(state_1, StateKamino)
    np.testing.assert_array_equal(state_0.q_i.numpy(), state_1.q_i.numpy())
    np.testing.assert_array_equal(state_0.u_i.numpy(), state_1.u_i.numpy())
    np.testing.assert_array_equal(state_0.w_i.numpy(), state_1.w_i.numpy())
    np.testing.assert_array_equal(state_0.q_j.numpy(), state_1.q_j.numpy())
    np.testing.assert_array_equal(state_0.q_j_p.numpy(), state_1.q_j_p.numpy())
    np.testing.assert_array_equal(state_0.dq_j.numpy(), state_1.dq_j.numpy())
    np.testing.assert_array_equal(state_0.lambda_kin_j.numpy(), state_1.lambda_kin_j.numpy())
    np.testing.assert_array_equal(state_0.lambda_dyn_j.numpy(), state_1.lambda_dyn_j.numpy())
    np.testing.assert_array_equal(state_0.lambda_f_j.numpy(), state_1.lambda_f_j.numpy())
    np.testing.assert_array_equal(state_0.lambda_tau_j.numpy(), state_1.lambda_tau_j.numpy())


def assert_states_close(testcase: unittest.TestCase, state_0: StateKamino, state_1: StateKamino):
    testcase.assertIsInstance(state_0, StateKamino)
    testcase.assertIsInstance(state_1, StateKamino)
    np.testing.assert_allclose(state_0.q_i.numpy(), state_1.q_i.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.u_i.numpy(), state_1.u_i.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.w_i.numpy(), state_1.w_i.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.q_j.numpy(), state_1.q_j.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.q_j_p.numpy(), state_1.q_j_p.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.dq_j.numpy(), state_1.dq_j.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.lambda_kin_j.numpy(), state_1.lambda_kin_j.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.lambda_dyn_j.numpy(), state_1.lambda_dyn_j.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.lambda_f_j.numpy(), state_1.lambda_f_j.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(state_0.lambda_tau_j.numpy(), state_1.lambda_tau_j.numpy(), rtol=rtol, atol=atol)


def assert_states_close_masked(
    model: ModelKamino,
    state: StateKamino,
    state_true: StateKamino | None,
    state_false: StateKamino | None,
    world_mask: wp.array[wp.bool],
    positions: bool = True,
    velocities: bool = True,
    forces: bool = True,
    match_q_j_p_with_q_j: bool = False,
):
    """
    Check that state attributes match one of two reference states, based on the world mask.

    Args:
        model: Kamino model.
        state: Kamino state to compare to reference states.
        state_true: Kamino reference state for worlds in which the mask is True.
        state_false: Kamino reference state for worlds in which the mask is False.
        world_mask: Per-world boolean mask.
        positions: Whether to compare position attributes, i.e. q_i, q_j, q_j_p (skipped if False).
        velocities: Whether to compare velocity attributes, i.e. u_i, dq_j (skipped if False).
        forces: Whether to compare force attributes, i.e. w_i, w_i_e, lambda_kin_j, lambda_dyn_j, lambda_f_j, lambda_tau_j (skipped if False).
        match_q_j_p_with_q_j: Whether to compare q_j_p against q_j in the reference (instead of q_j_p).
    """
    bodies_offset = model.info.bodies_offset.numpy()
    coords_offset = np.array([*model.info.joint_coords_offset.numpy(), model.size.sum_of_num_joint_coords])
    dofs_offset = np.array([*model.info.joint_dofs_offset.numpy(), model.size.sum_of_num_joint_dofs])
    kin_cts_offset = np.array(
        [*model.info.joint_kinematic_cts_offset.numpy(), model.size.sum_of_num_kinematic_joint_cts]
    )
    world_mask_np = world_mask.numpy()

    # List state attributes to compare
    body_attributes = []
    coord_attributes = []
    dof_attributes = []
    cts_attributes = []
    if positions:
        body_attributes.append("q_i")
        coord_attributes.append("q_j")
        if not match_q_j_p_with_q_j:
            coord_attributes.append("q_j_p")
    if velocities:
        body_attributes.append("u_i")
        dof_attributes.append("dq_j")
    if forces:
        body_attributes.extend(["w_i", "w_i_e"])
        dof_attributes.extend(["lambda_dyn_j", "lambda_f_j", "lambda_tau_j"])
        cts_attributes.append(("lambda_kin_j", kin_cts_offset))

    for wid in range(model.size.num_worlds):
        # Select reference state based on world mask
        state_ref = state_true if world_mask_np[wid] else state_false
        if state_ref is None:
            continue

        # Check state attributes for the current world
        for attr in body_attributes:
            np.testing.assert_allclose(
                getattr(state, attr).numpy()[bodies_offset[wid] : bodies_offset[wid + 1]],
                getattr(state_ref, attr).numpy()[bodies_offset[wid] : bodies_offset[wid + 1]],
                rtol=rtol,
                atol=atol,
                err_msg=f"\nWorld wid={wid}: attribute `{attr}` mismatch:\n",
            )
        for attr in coord_attributes:
            np.testing.assert_allclose(
                getattr(state, attr).numpy()[coords_offset[wid] : coords_offset[wid + 1]],
                getattr(state_ref, attr).numpy()[coords_offset[wid] : coords_offset[wid + 1]],
                rtol=rtol,
                atol=atol,
                err_msg=f"\nWorld wid={wid}: attribute `{attr}` mismatch:\n",
            )
        for attr in dof_attributes:
            np.testing.assert_allclose(
                getattr(state, attr).numpy()[dofs_offset[wid] : dofs_offset[wid + 1]],
                getattr(state_ref, attr).numpy()[dofs_offset[wid] : dofs_offset[wid + 1]],
                rtol=rtol,
                atol=atol,
                err_msg=f"\nWorld wid={wid}: attribute `{attr}` mismatch:\n",
            )
        for attr, offset in cts_attributes:
            np.testing.assert_allclose(
                getattr(state, attr).numpy()[offset[wid] : offset[wid + 1]],
                getattr(state_ref, attr).numpy()[offset[wid] : offset[wid + 1]],
                rtol=rtol,
                atol=atol,
                err_msg=f"\nWorld wid={wid}: attribute `{attr}` mismatch:\n",
            )
        if positions and match_q_j_p_with_q_j:
            np.testing.assert_allclose(
                state.q_j_p.numpy()[coords_offset[wid] : coords_offset[wid + 1]],
                state_ref.q_j.numpy()[coords_offset[wid] : coords_offset[wid + 1]],
                rtol=rtol,
                atol=atol,
                err_msg=f"\nWorld wid={wid}: attribute `q_j_p` mismatch:\n",
            )


def check_body_and_joint_state_consistency(
    model: ModelKamino,
    body_q: wp.array[wp.transformf],
    body_u: wp.array[wp.spatial_vectorf],
    joint_q: wp.array[wp.float32],
    joint_u: wp.array[wp.float32],
):
    """Check that provided joint/body positions and velocities are consistent for a given model."""
    # Check dimensions
    np.testing.assert_equal(body_q.shape[0], model.size.sum_of_num_bodies)
    np.testing.assert_equal(body_u.shape[0], model.size.sum_of_num_bodies)
    np.testing.assert_equal(joint_q.shape[0], model.size.sum_of_num_joint_coords)
    np.testing.assert_equal(joint_u.shape[0], model.size.sum_of_num_joint_dofs)

    # Create a model data, and evaluate joint data given provided body states
    data = model.data(device=model.device)
    wp.copy(data.bodies.q_i, body_q)
    wp.copy(data.bodies.u_i, body_u)
    compute_joints_data(model=model, data=data, q_j_p=joint_q, correction=JointCorrectionMode.CONTINUOUS)

    # Check that recovered joint coordinates/velocities match provided ones
    joint_q_np = joint_q.numpy()
    joint_u_np = joint_u.numpy()
    joint_q_check_np = data.joints.q_j.numpy()
    joint_u_check_np = data.joints.dq_j.numpy()
    coords_offset = np.array([*model.info.joint_coords_offset.numpy(), model.size.sum_of_num_joint_coords])
    dofs_offset = np.array([*model.info.joint_dofs_offset.numpy(), model.size.sum_of_num_joint_dofs])
    for wid in range(model.size.num_worlds):
        np.testing.assert_allclose(
            joint_q_np[coords_offset[wid] : coords_offset[wid + 1]],
            joint_q_check_np[coords_offset[wid] : coords_offset[wid + 1]],
            rtol=rtol,
            atol=atol,
            err_msg=f"\nWorld wid={wid}: joint_q mismatch:\n",
        )
        np.testing.assert_allclose(
            joint_u_np[dofs_offset[wid] : dofs_offset[wid + 1]],
            joint_u_check_np[dofs_offset[wid] : dofs_offset[wid + 1]],
            rtol=rtol,
            atol=atol,
            err_msg=f"\nWorld wid={wid}: joint u_mismatch:\n",
        )

    # Check that position- and velocity-level joint constraint residuals are below tolerance
    np.testing.assert_allclose(data.joints.r_j.numpy(), 0.0, rtol=0, atol=atol)
    np.testing.assert_allclose(data.joints.dr_j.numpy(), 0.0, rtol=0, atol=atol)


def check_post_reset_state_consistency(model: ModelKamino, state: StateKamino):
    """
    Check that provided state is a valid post-reset state (consistent states for bodies
    and joints, current and previous joint states matching)
    """
    check_body_and_joint_state_consistency(
        model=model,
        body_q=state.q_i,
        body_u=state.u_i,
        joint_q=state.q_j,
        joint_u=state.dq_j,
    )
    np.testing.assert_allclose(state.q_j.numpy(), state.q_j_p.numpy(), rtol=rtol, atol=atol)


def step_solver(
    num_steps: int,
    solver: SolverKaminoImpl,
    state_p: StateKamino,
    state_n: StateKamino,
    control: ControlKamino,
    contacts: ContactsKamino | None = None,
    detector: ContactDetector | None = None,
    dt: float = 0.001,
    show_progress: bool = False,
):
    start_time = time.time()
    for step in range(num_steps):
        solver.step(state_in=state_p, state_out=state_n, control=control, contacts=contacts, detector=detector, dt=dt)
        state_p.copy_from(state_n)
        if show_progress:
            wp.synchronize()
            print_progress_bar(step + 1, num_steps, start_time, prefix="Progress", suffix="")


###
# Tests
###


class TestSolverKaminoConfig(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True to enable verbose output

        setup_test_output(self, verbose=self.verbose)

    def test_00_make_default(self):
        """Construct the default solver configuration."""
        config = SolverKaminoImpl.Config()
        assert_solver_config(self, config)
        self.assertEqual(config.rotation_correction, "twopi")
        self.assertEqual(config.dynamics.linear_solver_type, "LLTB")
        self.assertEqual(config.scc.bilateral_solver_type, "LLTBRCM")
        self.assertEqual(config.padmm.warmstart_mode, "containers")
        self.assertEqual(config.padmm.warmstart_scale, 0.9)

    def test_01_make_explicit(self):
        """Construct an explicit solver configuration with requested overrides."""
        config = SolverKaminoImpl.Config(
            dynamics=kamino_config.ConstrainedDynamicsConfig(linear_solver_type="CR"),
            padmm=kamino_config.PADMMSolverConfig(warmstart_mode="internal", warmstart_scale=0.5),
            rotation_correction="continuous",
        )
        assert_solver_config(self, config)
        self.assertEqual(config.rotation_correction, "continuous")
        self.assertEqual(config.dynamics.linear_solver_type, "CR")
        self.assertEqual(config.padmm.warmstart_mode, "internal")
        self.assertEqual(config.padmm.warmstart_scale, 0.5)

    def test_02_validate_warmstart_scale(self):
        """Reject PADMM warmstart scales outside the supported range."""
        for scale in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                kamino_config.PADMMSolverConfig(warmstart_scale=scale)

    def test_02_validate_angular_velocity_damping(self):
        """Accept any finite non-negative angular velocity damping rate and reject the rest."""
        for damping in (0.0, 1.1, 1000.0):
            self.assertEqual(SolverKamino.Config(angular_velocity_damping=damping).angular_velocity_damping, damping)
        for damping in (-0.1, float("nan"), float("inf")):
            with self.subTest(damping=damping), self.assertRaisesRegex(ValueError, "angular velocity damping"):
                SolverKamino.Config(angular_velocity_damping=damping)

    def test_02_reject_dense_adaptive_padmm_penalty(self):
        """Reject adaptive PADMM penalties with dense dynamics."""
        with self.assertRaisesRegex(ValueError, "Adaptive PADMM penalty updates require `sparse_dynamics=True`"):
            SolverKamino.Config(
                sparse_dynamics=False,
                padmm=kamino_config.PADMMSolverConfig(penalty_update_method="balanced"),
            )

    def test_ldl_supported_dynamics(self):
        """Reject sparse PADMM LDL while accepting dense PADMM and sparse SCC LDL."""
        with self.assertRaisesRegex(ValueError, "Sparse PADMM.*LDL"):
            SolverKamino.Config(
                dynamics_solver="padmm",
                sparse_dynamics=True,
                sparse_jacobian=True,
                dynamics=kamino_config.ConstrainedDynamicsConfig(linear_solver_type="LDL"),
            )
        SolverKamino.Config(
            dynamics_solver="padmm",
            sparse_dynamics=False,
            dynamics=kamino_config.ConstrainedDynamicsConfig(linear_solver_type="LDL"),
        )
        SolverKamino.Config(
            dynamics_solver="scc",
            sparse_dynamics=True,
            scc=kamino_config.SCCSolverConfig(bilateral_solver_type="LDL"),
        )

    def test_ldl_example_options(self):
        """Opt in through either LDL flag, preserving explicit backends and solver kwargs."""
        from newton.examples.kamino.example_kamino_robot_dr_legs import Example as DRLegs  # noqa: PLC0415
        from newton.examples.kamino.utils.ldl import configure_ldl  # noqa: PLC0415
        from newton.examples.robot.example_robot_g1 import Example as G1  # noqa: PLC0415
        from newton.examples.robot.example_robot_h1 import Example as H1  # noqa: PLC0415

        for example, mode, selector, default in (
            (G1, "scc", "bilateral", "LLTBRCM"),
            (H1, "scc", "bilateral", "LLTBRCM"),
            (DRLegs, "padmm", "linear", "LLTB"),
            (DRLegs, "scc", "bilateral", "LLTBRCM"),
        ):
            parser = example.create_parser()
            base_flags = ["--dynamics-solver", mode] if example is DRLegs else ["--solver", "kamino"]
            for flags, backend, ordering in (
                ([], default, None),
                (["--ldl"], "LDL", "meca"),
                (["--ldl-ordering", "rcm"], "LDL", "rcm"),
                (["--ldl-ordering", "meca"], "LDL", "meca"),
                ([f"--{selector}-solver-type", "LDL"], "LDL", "meca"),
            ):
                with self.subTest(example=example.__module__, flags=flags):
                    args = parser.parse_args([*base_flags, *flags])
                    config = SolverKamino.Config(dynamics_solver=mode)
                    subconfig = config.scc if mode == "scc" else config.dynamics
                    selected = getattr(args, f"{selector}_solver_type") or default
                    setattr(subconfig, f"{selector}_solver_type", selected)
                    configure_ldl(config, args)
                    self.assertEqual(getattr(subconfig, f"{selector}_solver_type"), backend)
                    if ordering is not None:
                        self.assertEqual(getattr(subconfig, f"{selector}_solver_kwargs")["ordering"], ordering)

            for flags in (["--ldl"], ["--ldl-ordering", "rcm"]):
                with self.subTest(example=example.__module__, conflict=flags):
                    args = parser.parse_args([*base_flags, f"--{selector}-solver-type", "LLTBRCM", *flags])
                    config = SolverKamino.Config(dynamics_solver=mode)
                    with self.assertRaisesRegex(ValueError, "conflict"):
                        configure_ldl(config, args)

        config = SolverKamino.Config(
            dynamics_solver="scc",
            scc=kamino_config.SCCSolverConfig(
                bilateral_solver_type="LDL", bilateral_solver_kwargs={"ordering": "rcm", "failed_pivot_shift": 1.0e-5}
            ),
        )
        configure_ldl(config, G1.create_parser().parse_args(["--ldl"]))
        self.assertEqual(config.scc.bilateral_solver_kwargs, {"ordering": "rcm", "failed_pivot_shift": 1.0e-5})
        with self.assertRaisesRegex(ValueError, "dense PADMM"):
            configure_ldl(
                SolverKamino.Config(dynamics_solver="padmm", sparse_dynamics=True, sparse_jacobian=True),
                DRLegs.create_parser().parse_args(["--ldl-ordering", "rcm"]),
            )

    def test_ldl_requires_kamino_example(self):
        """Reject LDL options before loading a model with another physics solver."""
        from newton.examples.robot.example_robot_g1 import Example  # noqa: PLC0415

        for flags in (["--ldl"], ["--ldl-ordering", "rcm"], ["--bilateral-solver-type", "LDL"]):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "Kamino"):
                Example(None, Example.create_parser().parse_args(["--solver", "mujoco", *flags]))

    def test_example_rejects_options_ignored_by_dynamics(self):
        """Reject explicit example options that the selected Kamino dynamics solver never reads."""
        from newton.examples.kamino.example_kamino_robot_dr_legs import Example as DRLegs  # noqa: PLC0415
        from newton.examples.kamino.utils.ldl import configure_ldl  # noqa: PLC0415

        parser = DRLegs.create_parser()
        for mode in ("padmm", "lox"):
            with self.subTest(mode=mode, option="bilateral"):
                args = parser.parse_args(["--dynamics-solver", mode, "--bilateral-solver-type", "LDL"])
                with self.assertRaisesRegex(ValueError, "--bilateral-solver-type"):
                    configure_ldl(SolverKamino.Config(dynamics_solver=mode), args)
        # DR Legs replaces the dynamics linear solver with CR for SCC; LOX uses none.
        for mode, linear_solver in (("scc", "CR"), ("lox", "LLTB")):
            with self.subTest(mode=mode, option="linear"):
                args = parser.parse_args(["--dynamics-solver", mode, "--linear-solver-type", "LLTB"])
                config = SolverKamino.Config(dynamics_solver=mode)
                config.dynamics.linear_solver_type = linear_solver
                with self.assertRaisesRegex(ValueError, "--linear-solver-type"):
                    configure_ldl(config, args)

        for mode, flags, message in (
            ("padmm", ["--unilateral-solver", "apgd"], "--unilateral-solver"),
            ("lox", ["--use-schur-complement"], "use-schur-complement"),
            ("padmm", ["--no-use-schur-complement"], "use-schur-complement"),
            ("scc", ["--no-graph-conditionals"], "--no-graph-conditionals"),
        ):
            with self.subTest(mode=mode, flags=flags), self.assertRaisesRegex(ValueError, message):
                DRLegs(None, parser.parse_args(["--dynamics-solver", mode, *flags]))

    def test_02_lox_config_validation(self):
        """Accept supported LOX settings and reject one invalid value of each validated kind."""
        with self.assertRaises(TypeError):
            kamino_config.LOXSolverConfig(10)

        config = SolverKaminoImpl.Config(dynamics_solver="lox")
        self.assertEqual(config.dynamics_solver, "lox")
        # Only LOX defaults to sparse Jacobians, which it requires
        self.assertTrue(config.sparse_jacobian)
        self.assertFalse(SolverKaminoImpl.Config().sparse_jacobian)
        with self.assertRaisesRegex(ValueError, "requires `sparse_jacobian=True`"):
            SolverKaminoImpl.Config(dynamics_solver="lox", sparse_jacobian=False)
        SolverKaminoImpl.Config(dynamics_solver="lox", sparse_jacobian=True, sparse_dynamics=True)
        self.assertEqual(SolverKaminoImpl.Config(dynamics_solver="lox", integrator="moreau").integrator, "moreau")
        kamino_config.LOXSolverConfig(gauss_seidel_max_colors=4, projection_acceleration="anderson")
        kamino_config.LOXSolverConfig(gauss_seidel_max_colors=4, projection_acceleration="nesterov")
        kamino_config.LOXSolverConfig(
            contact_compliance=True, contact_implicit_restitution=True, contact_spatial_friction=True
        )

        invalid_values = (
            ({"contact_warmstart_method": "geom_pair_net_wrench"}, "contact warmstart method is not implemented"),
            ({"projection_acceleration": "invalid"}, "projection_acceleration"),
            ({"gauss_seidel_max_colors": True}, "gauss_seidel_max_colors"),
            ({"max_iterations": 0}, "max_iterations"),
            ({"use_graph_conditionals": 1}, "use_graph_conditionals"),
            ({"contact_compliance": 1.0e-3}, "contact_compliance"),
            ({"position_tolerance": 0.0}, "position_tolerance"),
            ({"consensus_fraction": 1.1}, "consensus_fraction"),
            ({"projected_twist_fraction": float("nan")}, "projected_twist_fraction"),
            ({"weight_beta": 0.5}, "weight_beta"),
            ({"max_joint_penalty_ratio": 50.0}, "max_joint_penalty_ratio"),
            ({"contact_proximal_regularization": -0.01}, "contact_proximal_regularization"),
            ({"contact_proximal_warmstart_scale": 1.5}, "contact_proximal_warmstart_scale"),
            ({"contact_proximal_warmstart_window": float("nan")}, "contact_proximal_warmstart_window"),
        )
        for kwargs, message in invalid_values:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                kamino_config.LOXSolverConfig(**kwargs)


class TestCollisionCapacityInitialization(NewtonTestCase):
    def setUp(self):
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

    def _make_three_world_model(self, z_offset: float = 0.5) -> newton.Model:
        source_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(source_builder)
        basics.build_sphere_on_plane(builder=source_builder, z_offset=z_offset)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        builder.replicate(source_builder, copy_count=3)
        return builder.finalize(device=self.default_device, skip_validation_joints=True)

    def test_construction_skips_pair_tables(self):
        """Construct and step on Newton contacts without enumerating shape contact pairs."""
        model = self._make_three_world_model()
        self.assertIsNone(model._shape_contact_pairs)
        with mock.patch.object(
            _ShapeContactPairs, "build_pairs", autospec=True, side_effect=AssertionError("Enumerated pairs")
        ):
            solver = SolverKamino(model)
            collision_pipeline = newton.CollisionPipeline(model, broad_phase="sap", shape_pairs_max=64)
            contacts = collision_pipeline.contacts()
            state = model.state()
            collision_pipeline.collide(state, contacts)
            solver.step(state, model.state(), None, contacts, 0.001)
        self.assertIsNone(model._shape_contact_pairs)

    def _make_heterogeneous_model(self) -> newton.Model:
        """Two worlds on a shared ground plane: four boxes, and one box with a box mesh."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        builder.add_ground_plane()
        for box_count, with_mesh in ((4, False), (1, True)):
            builder.begin_world()
            for i in range(box_count):
                body = builder.add_body(xform=wp.transform((0.3 * i, 0.0, 0.2), wp.quat_identity()))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            if with_mesh:
                body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
                builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.1))
            builder.end_world()
        return builder.finalize(device=self.default_device)

    def test_capacity_is_independent_of_pipeline_allocation_order(self):
        """Size each world from the estimate whether the pipeline is allocated before or after Kamino."""
        for pipeline_first in (False, True):
            with self.subTest(pipeline_first=pipeline_first):
                model = self._make_three_world_model()
                pipeline = newton.CollisionPipeline(model) if pipeline_first else None
                solver = SolverKamino(model, config=SolverKamino.Config())
                if pipeline is None:
                    pipeline = newton.CollisionPipeline(model)
                # One sphere-plane pair per world
                self.assertEqual(solver.world_contact_capacity, [5, 5, 5])
                self.assertLessEqual(solver._model_kamino.size.sum_of_max_contacts, pipeline.rigid_contact_max)

    def test_capacity_settings(self):
        """Resolve each capacity setting per world, capped by the pipeline capacity."""
        model = self._make_heterogeneous_model()
        rigid_contact_max = newton.CollisionPipeline(model).rigid_contact_max
        capacities = {}
        for setting in ("estimate", "upper_bound", 7, [3, 9], 10**9, 2**80, [2**80, 7]):
            with self.subTest(setting=setting):
                solver = SolverKamino(model, config=SolverKamino.Config(max_contacts_per_world=setting))
                capacities[str(setting)] = solver.world_contact_capacity
                self.assertEqual(solver._model_kamino.size.sum_of_max_contacts, sum(solver.world_contact_capacity))

        # World 0 has 10 convex pairs; world 1 has a box-plane pair and two mesh pairs
        self.assertEqual(capacities["estimate"], [50, 5 + 2 * 40])
        self.assertEqual(capacities["upper_bound"][0], 50)
        self.assertGreater(capacities["upper_bound"][1], capacities["estimate"][1])
        self.assertLessEqual(sum(capacities["upper_bound"]), rigid_contact_max)
        self.assertEqual(capacities["7"], [7, 7])
        self.assertEqual(capacities["[3, 9]"], [3, 9])
        self.assertEqual(capacities[str(10**9)], [rigid_contact_max] * 2)
        self.assertEqual(capacities[str(2**80)], [rigid_contact_max] * 2)
        self.assertEqual(capacities[str([2**80, 7])], [rigid_contact_max, 7])

        # Reject invalid settings
        for setting in ("bound", -1, [1, -1], False, [True, 1], {0: 8, 1: 16}, {8, 16}):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                SolverKamino.Config(max_contacts_per_world=setting)
        with self.assertRaisesRegex(ValueError, "3 entries"):
            SolverKamino(model, config=SolverKamino.Config(max_contacts_per_world=[1, 2, 3]))
        fields = {f.name: f for f in dataclasses.fields(SolverKamino.Config)}
        self.assertTrue(fields["max_contacts_per_world"].kw_only)

    def test_capacity_increase_warning(self):
        """Warn if the estimated capacities exceed the even split of a lowered pipeline capacity."""
        model = self._make_three_world_model()

        # The automatic pipeline capacity bounds the estimate
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            newton.CollisionPipeline(model)
            SolverKamino(model, config=SolverKamino.Config())

        # A lowered capacity warns for the estimate only
        model.rigid_contact_max = 6
        with self.assertWarnsRegex(newton.NewtonWarning, r"reserves 15 contacts in 3 worlds"):
            solver = SolverKamino(model, config=SolverKamino.Config())
        self.assertEqual(solver.world_contact_capacity, [5, 5, 5])
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            for setting in ("upper_bound", 5):
                SolverKamino(model, config=SolverKamino.Config(max_contacts_per_world=setting))

    def test_capacity_increase_warning_with_global_mesh(self):
        """Do not warn for the automatic pipeline capacity when a global mesh counts toward every world."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        builder.add_shape_mesh(-1, mesh=newton.Mesh.create_box(2.0, 2.0, 0.1))
        for _ in range(4):
            builder.begin_world()
            for i in range(20):
                body = builder.add_body(xform=wp.transform((0.3 * i, 0.0, 0.3), wp.quat_identity()))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            builder.end_world()
        model = builder.finalize(device=self.default_device)

        # The estimates exceed the split of the automatic capacity in every broad phase
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            for broad_phase in ("nxn", "sap", "explicit"):
                with self.subTest(broad_phase=broad_phase):
                    pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase)
                    solver = SolverKamino(model, collision_pipeline=pipeline)
                    self.assertGreater(sum(solver.world_contact_capacity), pipeline.rigid_contact_max)

        # The same capacity published to the model does not warn either, unlike a lowered one
        model.rigid_contact_max = pipeline.rigid_contact_max
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            SolverKamino(model)
        model.rigid_contact_max -= 1
        with self.assertWarnsRegex(newton.NewtonWarning, r"lowered from"):
            SolverKamino(model)

    def test_capacity_follows_pipeline_pairs(self):
        """Size each world from the pairs that the collision pipeline emits."""
        estimate = [50, 5 + 2 * 40]

        # An explicit pipeline emits its own pairs
        model = self._make_heterogeneous_model()
        pairs = model.shape_contact_pairs.numpy()
        world1_pairs = pairs[model.shape_world.numpy()[pairs].max(axis=1) == 1]
        pipeline = newton.CollisionPipeline(
            model, shape_pairs_filtered=wp.array(world1_pairs, dtype=wp.vec2i, device=self.default_device)
        )
        solver = SolverKamino(model, collision_pipeline=pipeline)
        self.assertEqual(solver.world_contact_capacity, [0, estimate[1]])

        # Without building the model's default pairs
        model = self._make_heterogeneous_model()
        pipeline = newton.CollisionPipeline(
            model, shape_pairs_filtered=wp.array(world1_pairs, dtype=wp.vec2i, device=self.default_device)
        )
        solver = SolverKamino(model, collision_pipeline=pipeline)
        self.assertEqual(solver.world_contact_capacity, [0, estimate[1]])
        self.assertIsNone(model._shape_contact_pairs)

        # SAP enumerates the model topology without the assigned pairs
        model = self._make_heterogeneous_model()
        model.shape_contact_pairs = None
        pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=16)
        with self.assertWarns(newton.NewtonWarning):
            solver = SolverKamino(model, collision_pipeline=pipeline)
        self.assertEqual(solver.world_contact_capacity, [16, 16])

        # External contacts fall back to the topology without assigned pairs
        model = self._make_heterogeneous_model()
        model.shape_contact_pairs = None
        solver = SolverKamino(model)
        self.assertEqual(solver.world_contact_capacity, estimate)

    def test_explicit_capacity_skips_pair_enumeration(self):
        """Resolve explicit capacities without enumerating the pairs that the collision pipeline emits."""
        model = self._make_heterogeneous_model()
        model.shape_contact_pairs = None
        pipeline = newton.CollisionPipeline(model, broad_phase="sap", rigid_contact_max=16)
        config = SolverKamino.Config(max_contacts_per_world=8)
        with mock.patch.object(
            _ShapeContactPairs, "build_pairs", autospec=True, side_effect=AssertionError("Enumerated pairs")
        ):
            solver = SolverKamino(model, config=config, collision_pipeline=pipeline)
        self.assertEqual(solver.world_contact_capacity, [8, 8])

    def test_cross_world_pairs_are_skipped(self):
        """Skip the contacts of an explicit pair between two worlds, which no world can solve."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverKamino.register_custom_attributes(builder)
        for _ in range(2):
            builder.begin_world()
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=0.1)
            builder.end_world()
        model = builder.finalize(device=self.default_device)

        # The pair lists the world-0 sphere first, but sizing credits it to world 1
        pairs = wp.array([[0, 1]], dtype=wp.vec2i, device=self.default_device)
        solver = SolverKamino(model, collision_pipeline=newton.CollisionPipeline(model, shape_pairs_filtered=pairs))
        self.assertEqual(solver.world_contact_capacity[0], 0)
        state_in, state_out = model.state(), model.state()
        solver.step(state_in, state_out, None, None, SIM_DT)
        self.assertGreater(int(solver.contacts.rigid_contact_count.numpy()[0]), 0)
        np.testing.assert_array_equal(solver._contacts_kamino.world_active_contacts.numpy(), [0, 0])
        np.testing.assert_array_equal(solver.contacts_dropped.numpy(), [0, 0])

    def test_zero_capacity_world(self):
        """Step worlds without any constraint next to worlds with contacts."""
        self.allowOutputRegex(r"[^\n]*Sparse dynamics requires an iterative solver[^\n]*\n", stream="stderr")
        expect_contact_capacity_warning(self)
        model = self._make_three_world_model(z_offset=-0.01)
        for dynamics_solver, sparse in (("padmm", False), ("padmm", True), ("scc", True), ("lox", False)):
            with self.subTest(dynamics_solver=dynamics_solver, sparse=sparse):
                config = SolverKamino.Config(
                    dynamics_solver=dynamics_solver,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse or dynamics_solver == "lox",
                    max_contacts_per_world=[0, 5, 0],
                )
                solver = SolverKamino(model, config=config)
                self.assertEqual(solver.world_contact_capacity, [0, 5, 0])
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                state_in, state_out = model.state(), model.state()
                for _ in range(3):
                    pipeline.collide(state_in, contacts)
                    solver.step(state_in, state_out, None, contacts, SIM_DT)
                    state_in, state_out = state_out, state_in
                self.assertTrue(np.isfinite(state_in.body_q.numpy()).all())

                # Only the world with a capacity solves its contacts; the others drop them
                active = solver._contacts_kamino.world_active_contacts.numpy()
                self.assertGreater(active[1], 0)
                self.assertEqual(active[[0, 2]].tolist(), [0, 0])
                dropped = solver.contacts_dropped.numpy()
                self.assertEqual(dropped[1], 0)
                self.assertTrue(np.all(dropped[[0, 2]] > 0))

    def _make_two_box_model(self) -> newton.Model:
        """Two worlds, each with a box touching a shared ground plane."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        builder.add_ground_plane()
        for _ in range(2):
            builder.begin_world()
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.099), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            builder.end_world()
        return builder.finalize(device=self.default_device)

    def test_dropped_contacts_are_counted_and_reported(self):
        """Latch the contacts dropped by full worlds, report them on the host, and clear them on reset."""
        expect_contact_capacity_warning(self)
        model = self._make_two_box_model()
        solver = SolverKamino(model, config=SolverKamino.Config(max_contacts_per_world=[1, 8]))
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_in, state_out = model.state(), model.state()

        # Step from the same input so that every step drops the same contacts
        def simulate():
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, None, contacts, SIM_DT)

        # Count the contacts beyond the capacity of world 0, including in graph replays
        solver.check_contact_capacity()
        simulate()
        dropped = solver.contacts_dropped.numpy()
        self.assertGreater(dropped[0], 0)
        self.assertEqual(dropped[1], 0)
        if self.default_device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture(device=self.default_device) as capture:
                simulate()
            wp.capture_launch(capture.graph)
            wp.capture_launch(capture.graph)
            self.assertEqual(solver.contacts_dropped.numpy()[0], 3 * dropped[0])
        with self.assertRaisesRegex(RuntimeError, r"world 0: \d+ dropped, capacity 1"):
            solver.check_contact_capacity()

        # Keep the counters when the reset is rejected
        reset_config = SolverKamino.ResetConfig(body_poses=SolverKamino.ResetConfig.FromJointQ(model.joint_q[:1]))
        with self.assertRaises(ValueError):
            solver.reset(state_in, config=reset_config)
        self.assertGreater(solver.contacts_dropped.numpy()[0], 0)

        # Clear the counters of the reset worlds only
        solver.reset(state_in, world_mask=wp.array([False, True, False], dtype=wp.bool, device=self.default_device))
        self.assertGreater(solver.contacts_dropped.numpy()[0], 0)
        solver.reset(state_in, world_mask=wp.array([True, False, False], dtype=wp.bool, device=self.default_device))
        np.testing.assert_array_equal(solver.contacts_dropped.numpy(), [0, 0])
        solver.check_contact_capacity()

    def test_dropped_contacts_are_counted_without_capacity(self):
        """Count the dropped contacts when no world has a contact capacity."""
        expect_contact_capacity_warning(self)
        model = self._make_two_box_model()
        solver = SolverKamino(model, config=SolverKamino.Config(max_contacts_per_world=0))
        self.assertIsNone(solver._contacts_kamino)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_in, state_out = model.state(), model.state()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, SIM_DT)
        self.assertTrue(np.all(solver.contacts_dropped.numpy() > 0))
        with self.assertRaisesRegex(RuntimeError, "capacity 0"):
            solver.check_contact_capacity()
        solver.reset(state_in)
        solver.check_contact_capacity()

    def test_simulator_reset_clears_dropped_contacts(self):
        """Clear the dropped-contact counters of the worlds that the Simulator resets."""
        expect_contact_capacity_warning(self)
        model = self._make_two_box_model()
        config = Simulator.Config(dt=SIM_DT, solver=SolverKamino.Config(max_contacts_per_world=[1, 8]))
        sim = Simulator(model, config=config)
        np.testing.assert_array_equal(sim.contacts.world_max_contacts_host, [1, 8])
        sim.step()
        dropped = sim.contacts.world_contacts_dropped.numpy()
        self.assertGreater(dropped[0], 0)
        self.assertEqual(dropped[1], 0)

        # Clear the counters of the reset worlds only
        sim.reset(world_mask=wp.array([False, True], dtype=wp.bool, device=self.default_device))
        self.assertGreater(sim.contacts.world_contacts_dropped.numpy()[0], 0)
        sim.reset(world_mask=wp.array([True, False], dtype=wp.bool, device=self.default_device))
        np.testing.assert_array_equal(sim.contacts.world_contacts_dropped.numpy(), [0, 0])

    def test_contact_observables_bind_at_allocation(self):
        """Allocate from the supplied contacts and populate them with Kamino geometry."""
        model = self._make_three_world_model()
        solver = SolverKamino(model)
        flags = {newton.solvers.SolverBase.ObservableKind.CONTACT_F}
        with self.assertRaisesRegex(ValueError, "Contacts"):
            solver.observables(solver.supported_observables)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        observables = solver.observables(solver.supported_observables, contacts=contacts)
        self.assertEqual(observables.kinds, solver.supported_observables)
        self.assertEqual(observables.body_qdd.shape, (model.body_count,))
        self.assertEqual(observables.contact_f.shape, (pipeline.rigid_contact_max + pipeline.soft_contact_max,))
        self.assertIs(observables.contacts, contacts)
        pointer = observables.contact_f.ptr
        solver.step(model.state(), model.state(), model.control(), contacts, SIM_DT, observables=observables)
        self.assertIs(observables.contacts, contacts)
        self.assertEqual(observables.contact_f.ptr, pointer)
        self.assertTrue(np.all(np.isfinite(observables.contact_f.numpy())))

        if self.default_device.is_cuda and not wp.config.verify_cuda:
            state_in, state_out = model.state(), model.state()
            selected = observables.select(flags)
            control = model.control()
            with wp.ScopedCapture() as capture:
                solver.step(state_in, state_out, control, contacts, SIM_DT, observables=selected)
            poses = state_in.body_q.numpy()
            poses[:, 0] += 0.1
            state_in.body_q.assign(poses)
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(solver._contact_observable_state.body_q.numpy(), poses)
            self.assertEqual(observables.contact_f.ptr, pointer)

    def test_moreau_detects_midpoint_contact(self):
        """Verify Moreau-Jean detects contacts created at the midpoint."""
        # Start the sphere surface 0.3 m above the zero-gap ground plane.
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        basics.build_sphere_on_plane(builder=builder, z_offset=0.3)
        model = builder.finalize(device=self.default_device, skip_validation_joints=True)

        pipeline = newton.CollisionPipeline(model)
        solver = SolverKamino(model, config=SolverKamino.Config(integrator="moreau"), collision_pipeline=pipeline)
        self.assertIsInstance(solver._solver_kamino._integrator, IntegratorMoreauJean)

        state_in = model.state()
        state_out = model.state()
        assert state_in.body_qd is not None

        # Establish that the step-start configuration has no contacts.
        pipeline.collide(state_in, solver.contacts)
        self.assertEqual(int(solver.contacts.rigid_contact_count.numpy()[0]), 0)

        # Over the first half-step, the sphere moves 0.35 m down and penetrates the plane.
        state_in.body_qd.assign(np.array([[0.0, 0.0, -7.0, 0.0, 0.0, 0.0]], dtype=np.float32))

        solver.step(state_in, state_out, control=None, contacts=None, dt=0.1)

        # This contact exists only if detection uses the midpoint rather than state_in.
        self.assertGreater(int(solver._contacts_kamino.model_active_contacts.numpy()[0]), 0)

    def test_moreau_speculative_horizon_covers_next_half_step(self):
        """Verify midpoint speculative contacts stop a ball that crosses a plate within a half-step."""
        radius, plate_hz, speed, dt = 0.05, 0.01, 60.0, 0.005
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        builder.rigid_gap = 1e-3
        builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=plate_hz)
        ball = builder.add_body(xform=wp.transform((0.0, 0.0, 0.4), wp.quat_identity()))
        builder.add_shape_sphere(ball, radius=radius)
        model = builder.finalize(device=self.default_device)

        # Out of speculative range at one midpoint, through the plate before the next one.
        config = SolverKamino.Config(integrator="moreau")
        pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=1.0)
        solver = SolverKamino(model, config=config, collision_pipeline=pipeline)
        state_in, state_out = model.state(), model.state()
        assert state_in.body_qd is not None
        state_in.body_qd.assign(np.array([[0.0, 0.0, -speed, 0.0, 0.0, 0.0]], dtype=np.float32))
        for _ in range(10):
            solver.step(state_in, state_out, control=None, contacts=None, dt=dt)
            state_in, state_out = state_out, state_in

        self.assertAlmostEqual(float(state_in.body_q.numpy()[0, 2]), plate_hz + radius, delta=1e-3)

    def test_contact_observables_use_input_pose(self):
        """Export wrenches and local geometry in the input frame, even for in-place steps."""
        expected_state_out = None
        for in_place in (False, True):
            with self.subTest(in_place=in_place):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
                SolverKamino.register_custom_attributes(builder)
                for x in (-0.095, 0.095):
                    body = builder.add_body(
                        xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                        mass=1.0,
                        com=wp.vec3(0.01, 0.0, 0.0),
                        inertia=UNIT_INERTIA,
                        lock_inertia=True,
                    )
                    builder.add_shape_sphere(body, radius=0.1)
                model = builder.finalize(device=self.default_device, skip_validation_joints=True)
                solver = SolverKamino(model, config=SolverKamino.Config(integrator="euler"))
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                observables = solver.observables(
                    contacts=contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F}
                )
                state_in = model.state()
                state_in.body_qd.assign(
                    np.array([[1.0, 0.0, -0.2, 0.0, 3.0, 0.0], [-1.0, 0.0, 0.2, 0.0, -3.0, 0.0]], dtype=np.float32)
                )
                reference_state = model.state()
                wp.copy(reference_state.body_q, state_in.body_q)
                state_out = state_in if in_place else model.state()
                pipeline.collide(state_in, contacts)
                solver.step(state_in, state_out, None, contacts, 0.02, observables=observables)
                count = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(count, 0)
                actual_forces = observables.contact_f.numpy().copy()
                actual_points = contacts.rigid_contact_point0.numpy()[:count].copy()
                actual_points1 = contacts.rigid_contact_point1.numpy()[:count].copy()
                self.assertGreater(np.linalg.norm(actual_forces[:count, :3]), 0.0)
                self.assertFalse(np.allclose(state_out.body_q.numpy(), reference_state.body_q.numpy()))
                if in_place:
                    np.testing.assert_allclose(state_out.body_q.numpy(), expected_state_out, atol=1e-6)
                else:
                    expected_state_out = state_out.body_q.numpy().copy()
                    np.testing.assert_allclose(state_in.body_q.numpy(), reference_state.body_q.numpy(), atol=1e-6)
                expected_forces = wp.zeros_like(observables.contact_f)
                solver._populate_contact_observables(contacts, reference_state, expected_forces)
                np.testing.assert_allclose(actual_forces, expected_forces.numpy(), atol=1e-5)
                np.testing.assert_allclose(actual_points, contacts.rigid_contact_point0.numpy()[:count], atol=1e-5)
                np.testing.assert_allclose(actual_points1, contacts.rigid_contact_point1.numpy()[:count], atol=1e-5)

    def test_moreau_requires_owned_pipeline(self):
        """Reject the Moreau-Jean integrator without a solver-owned collision pipeline."""
        model = self._make_three_world_model()
        with self.assertRaisesRegex(ValueError, "collision_pipeline=newton.CollisionPipeline"):
            SolverKamino(model, config=SolverKamino.Config(integrator="moreau"))

    def test_external_collisions_preserve_explicit_rigid_contact_max(self):
        """Cap each world by an explicit contact capacity without changing it."""
        model = self._make_three_world_model()
        for rigid_contact_max, capacity in ((0, [0, 0, 0]), (1000, [5, 5, 5]), (2, [2, 2, 2])):
            with self.subTest(rigid_contact_max=rigid_contact_max):
                model.rigid_contact_max = rigid_contact_max
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", newton.NewtonWarning)
                    solver = SolverKamino(model, config=SolverKamino.Config())
                self.assertEqual(model.rigid_contact_max, rigid_contact_max)
                self.assertEqual(solver.world_contact_capacity, capacity)

        contacts = newton.CollisionPipeline(model).contacts()
        with warnings.catch_warnings(), self.assertNoLogs(level="WARNING"):
            warnings.simplefilter("error", DeprecationWarning)
            solver.update_contacts(contacts, model.state())

    def test_update_contacts_leaves_newton_contacts_unchanged(self):
        """Leave the solved Newton contacts unchanged, without a deprecation warning."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        basics.build_sphere_on_plane(builder=builder, z_offset=-0.01)
        model = builder.finalize(device=self.default_device, skip_validation_joints=True)
        solver = SolverKamino(model, config=SolverKamino.Config(integrator="euler"))
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_in, state_out = model.state(), model.state()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, SIM_DT)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        fields = ("rigid_contact_count", "rigid_contact_shape0", "rigid_contact_point0", "rigid_contact_normal")
        before = {name: getattr(contacts, name).numpy().copy() for name in fields}

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            solver.update_contacts(contacts, state_out)

        for name in fields:
            np.testing.assert_array_equal(getattr(contacts, name).numpy(), before[name], err_msg=name)

    def test_step_with_zero_max_contacts(self):
        """Verify SolverKamino.step() succeeds when the model admits no possible contacts."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        build_binary_revolute_joint_test(builder=builder, ground=False)
        model = builder.finalize(device=self.default_device)

        solver = SolverKamino(model)

        state_in = model.state()
        state_out = model.state()
        solver.step(state_in, state_out, None, None, dt=1.0 / 60.0)

        # An owned pipeline without capacity reserves no contact constraints
        for integrator, integrator_class in (("euler", "IntegratorEuler"), ("moreau", "IntegratorMoreauJean")):
            with self.subTest(integrator=integrator):
                pipeline = newton.CollisionPipeline(model, rigid_contact_max=0)
                config = SolverKamino.Config(integrator=integrator)
                solver = SolverKamino(model, config=config, collision_pipeline=pipeline)
                self.assertIsNone(solver._contacts_kamino)
                self.assertEqual(solver._model_kamino.size.sum_of_max_contacts, 0)
                self.assertEqual(type(solver._solver_kamino._integrator).__name__, integrator_class)
                kinds = {SolverKamino.ObservableKind.CONTACT_F}
                observables = solver.observables(kinds=kinds, contacts=solver.contacts)
                solver.step(state_in, state_out, None, None, dt=1.0 / 60.0, observables=observables)

    def test_moreau_detects_without_kamino_capacity(self):
        """Keep the mid-point detection of an owned pipeline when no world has a contact capacity."""
        expect_contact_capacity_warning(self)
        # Start the sphere surface 0.3 m above the zero-gap ground plane.
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        basics.build_sphere_on_plane(builder=builder, z_offset=0.3)
        model = builder.finalize(device=self.default_device, skip_validation_joints=True)
        config = SolverKamino.Config(integrator="moreau", max_contacts_per_world=0)
        pipeline = newton.CollisionPipeline(model)
        solver = SolverKamino(model, config=config, collision_pipeline=pipeline)
        self.assertIsNone(solver._contacts_kamino)
        self.assertEqual(type(solver._solver_kamino._integrator).__name__, "IntegratorMoreauJean")
        state_in, state_out = model.state(), model.state()
        assert state_in.body_qd is not None
        pipeline.collide(state_in, solver.contacts)
        self.assertEqual(int(solver.contacts.rigid_contact_count.numpy()[0]), 0)

        # Detect the Newton contacts at the mid-point, count them as dropped, and report zero forces
        observables = solver.observables(kinds={SolverKamino.ObservableKind.CONTACT_F}, contacts=solver.contacts)
        observables.contact_f.fill_(1.0)
        state_in.body_qd.assign(np.array([[0.0, 0.0, -7.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        solver.step(state_in, state_out, None, None, dt=0.1, observables=observables)
        self.assertGreater(int(solver.contacts.rigid_contact_count.numpy()[0]), 0)
        np.testing.assert_array_equal(observables.contact_f.numpy(), 0.0)
        with self.assertRaisesRegex(RuntimeError, r"world 0: \d+ dropped, capacity 0"):
            solver.check_contact_capacity()

        # Mid-point detection cannot be skipped
        solver_base = newton.solvers.SolverBase
        solver.set_collision_frequency(
            collision_frequency_type={solver_base.CollisionSlot.RIGID: solver_base.CollisionFrequencyType.NONE}
        )
        with self.assertRaisesRegex(NotImplementedError, "collision_frequency_type NONE"):
            solver.step(state_in, state_out, None, None, SIM_DT)

    def test_step_without_constraints(self):
        """Free-fall bodies of a model without any constraint, on every dynamics backend."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        no_collision = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
        for _ in range(2):
            builder.begin_world()
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=0.1, cfg=no_collision)
            builder.end_world()
        model = builder.finalize(device=self.default_device)

        num_steps, dt = 10, 0.01
        backends = (
            ("padmm", False, "LLTB"),
            ("padmm", False, "LLTBRCM"),
            ("padmm", True, "CR"),
            ("padmm", True, "CRF"),
            ("scc", False, None),
            ("scc", True, None),
            ("lox", False, None),
        )
        for dynamics_solver, sparse, linear_solver_type in backends:
            with self.subTest(dynamics_solver=dynamics_solver, sparse=sparse, linear_solver=linear_solver_type):
                dynamics = None
                if linear_solver_type is not None:
                    dynamics = kamino_config.ConstrainedDynamicsConfig(linear_solver_type=linear_solver_type)
                config = SolverKamino.Config(
                    dynamics_solver=dynamics_solver,
                    sparse_dynamics=sparse,
                    sparse_jacobian=sparse or dynamics_solver == "lox",
                    dynamics=dynamics,
                )
                solver = SolverKamino(model, config=config)
                self.assertIsNone(solver._contacts_kamino)
                self.assertEqual(solver._model_kamino.size.sum_of_max_total_cts, 0)
                state_in, state_out = model.state(), model.state()
                for _ in range(num_steps):
                    solver.step(state_in, state_out, None, None, dt)
                    state_in, state_out = state_out, state_in
                speed = np.linalg.norm(state_in.body_qd.numpy(), axis=1)
                np.testing.assert_allclose(speed, 9.81 * num_steps * dt, rtol=1e-4)


def _tolerance_scaled(residual: np.ndarray, tolerance: np.ndarray) -> np.ndarray:
    """Divide by tolerance; a zero tolerance maps zero residuals to zero and others to infinity.

    Non-finite residuals map to infinity.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(tolerance > 0.0, residual / tolerance, np.where(residual > 0.0, np.inf, 0.0))
    return np.where(np.isfinite(residual), scaled, np.inf)


@wp.kernel
def _eval_tolerance_scaled_residual(
    residual: wp.array[wp.float32], tolerance: wp.array[wp.float32], out: wp.array[wp.float32]
):
    i = wp.tid()
    out[i] = tolerance_scaled_residual(residual[i], tolerance[i])


class TestSolverKaminoOwnedPipeline(NewtonTestCase):
    def setUp(self):
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

    def _make_model(self) -> newton.Model:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.rigid_gap = 1e-2
        builder.begin_world()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.1)
        body = builder.add_body(xform=wp.transform((0.3, 0.0, 0.25), wp.quat_rpy(0.3, 0.2, 0.1)))
        builder.add_shape_box(body, hx=0.1, hy=0.05, hz=0.05)
        builder.end_world()
        builder.add_ground_plane()
        return builder.finalize(device=self.default_device)

    def _make_solver(self, model, integrator, pipeline=None) -> SolverKamino:
        config = SolverKamino.Config(integrator=integrator)
        return SolverKamino(model, config=config, collision_pipeline=pipeline)

    def test_euler_matches_external_pipeline(self):
        """Match external detection when Euler owns the pipeline."""
        trajectories = []
        for owned in (False, True):
            model = self._make_model()
            pipeline = newton.CollisionPipeline(model)
            solver = self._make_solver(model, "euler", pipeline if owned else None)
            contacts = None if owned else pipeline.contacts()
            state_in, state_out = model.state(), model.state()
            for _ in range(60):
                if not owned:
                    pipeline.collide(state_in, contacts)
                solver.step(state_in, state_out, None, contacts, 0.005)
                state_in, state_out = state_out, state_in
            trajectories.append(state_in.body_q.numpy())
        np.testing.assert_allclose(trajectories[1], trajectories[0], atol=1e-5)

    def test_moreau_settles_with_owned_pipeline(self):
        """Settle the sphere on the ground when Moreau-Jean owns the pipeline."""
        model = self._make_model()
        solver = self._make_solver(model, "moreau", newton.CollisionPipeline(model, contact_matching="latest"))
        self.assertIsInstance(solver._solver_kamino._integrator, IntegratorMoreauJean)
        state_in, state_out = model.state(), model.state()
        for _ in range(200):
            solver.step(state_in, state_out, None, None, 0.005)
            state_in, state_out = state_out, state_in
        self.assertAlmostEqual(float(state_in.body_q.numpy()[0, 2]), 0.1, delta=1e-4)
        contacts = solver._contacts_kamino
        count = int(contacts.model_active_contacts.numpy()[0])
        self.assertTrue(np.any(contacts.data.matched_slots.numpy()[:count] >= 0))

    def test_collision_schedules(self):
        """Support user-driven detection and reject unsupported schedules and inputs."""
        Frequency = newton.solvers.SolverBase.CollisionFrequencyType
        rigid = newton.solvers.SolverBase.CollisionSlot.RIGID
        for integrator in ("euler", "moreau"):
            with self.subTest(integrator=integrator):
                model = self._make_model()
                pipeline = newton.CollisionPipeline(model, contact_matching="latest")
                solver = self._make_solver(model, integrator, pipeline)
                state_in, state_out = model.state(), model.state()

                # Detect into the solver's buffer from outside the step; Moreau-Jean must detect at the mid-point.
                solver.set_collision_frequency(collision_frequency_type={rigid: Frequency.NONE})
                if integrator == "euler":
                    for _ in range(200):
                        pipeline.collide(state_in, solver.contacts)
                        solver.step(state_in, state_out, None, None, 0.005)
                        state_in, state_out = state_out, state_in
                    self.assertAlmostEqual(float(state_in.body_q.numpy()[0, 2]), 0.1, delta=1e-4)
                else:
                    with self.assertRaisesRegex(NotImplementedError, "PRE_INIT"):
                        solver.step(state_in, state_out, None, None, 0.005)

                solver.set_collision_frequency(collision_frequency_type={rigid: Frequency.PRE_INIT})
                with self.assertRaisesRegex(ValueError, "must be None"):
                    solver.step(state_in, state_out, None, solver.contacts, 0.005)
                for ftype in (Frequency.PRE_POST_INIT, Frequency.ITERATIONS):
                    solver.set_collision_frequency(collision_frequency_type={rigid: ftype})
                    with self.assertRaises(NotImplementedError):
                        solver.step(state_in, state_out, None, None, 0.005)

    def test_graph_capture_with_toggled_detection(self):
        """Match uncaptured steps when replaying graphs, alternating ones that do and do not detect under Euler."""
        if not self.default_device.is_cuda or wp.config.verify_cuda:
            self.skipTest("Requires CUDA graph capture")
        Frequency = newton.solvers.SolverBase.CollisionFrequencyType
        rigid = newton.solvers.SolverBase.CollisionSlot.RIGID
        for integrator, schedule in (
            ("euler", (Frequency.PRE_INIT, Frequency.NONE)),
            ("moreau", (Frequency.PRE_INIT,)),
        ):
            results = {}
            for captured in (False, True):
                model = self._make_model()
                solver = self._make_solver(model, integrator, newton.CollisionPipeline(model))
                state_in, state_out = model.state(), model.state()

                def step(ftype, solver=solver, state_in=state_in, state_out=state_out):
                    solver.set_collision_frequency(collision_frequency_type={rigid: ftype})
                    solver.step(state_in, state_out, None, None, 0.005)
                    wp.copy(state_in.body_q, state_out.body_q)
                    wp.copy(state_in.body_qd, state_out.body_qd)

                # Load kernels with one step per schedule, then restart from the initial poses.
                q0, qd0 = state_in.body_q.numpy(), state_in.body_qd.numpy()
                graphs = {}
                for ftype in schedule:
                    step(ftype)
                    if captured:
                        with wp.ScopedCapture() as capture:
                            step(ftype)
                        graphs[ftype] = capture.graph
                state_in.body_q.assign(q0)
                state_in.body_qd.assign(qd0)
                for i in range(100):
                    ftype = schedule[i % len(schedule)]
                    if captured:
                        wp.capture_launch(graphs[ftype])
                    else:
                        step(ftype)
                results[captured] = state_in.body_q.numpy()
            with self.subTest(integrator=integrator):
                np.testing.assert_allclose(results[True], results[False], atol=1e-6)

    def test_contact_observables(self):
        """Report contact forces that match the momentum change when the solver owns the pipeline."""
        for integrator in ("euler", "moreau"):
            with self.subTest(integrator=integrator):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
                for x in (-0.095, 0.095):
                    body = builder.add_body(
                        xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                        mass=1.0,
                        inertia=UNIT_INERTIA,
                        lock_inertia=True,
                    )
                    builder.add_shape_sphere(body, radius=0.1)
                model = builder.finalize(device=self.default_device, skip_validation_joints=True)
                solver = self._make_solver(model, integrator, newton.CollisionPipeline(model))
                observables = solver.observables(
                    contacts=solver.contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F}
                )
                state_in, state_out = model.state(), model.state()
                qd_in = np.array([[1.0, 0.0, -0.2, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.2, 0.0, 0.0, 0.0]], dtype=np.float32)
                state_in.body_qd.assign(qd_in)
                solver.step(state_in, state_out, None, None, 0.02, observables=observables)

                # Sum the forces on body 0, which may be either shape of a contact.
                count = int(solver.contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(count, 0)
                shape_body = model.shape_body.numpy()
                shape0 = solver.contacts.rigid_contact_shape0.numpy()[:count]
                forces = observables.contact_f.numpy()[:count, :3]
                force = sum(f if shape_body[s] == 0 else -f for s, f in zip(shape0, forces, strict=True))
                expected = (state_out.body_qd.numpy()[0, :3] - qd_in[0, :3]) / 0.02
                self.assertGreater(np.linalg.norm(expected), 1.0)
                np.testing.assert_allclose(force, expected, atol=1e-3)

    def test_moreau_contact_export_uses_input_frames(self):
        """Export midpoint contacts of rotating bodies on their surfaces in the input frames."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverKamino.register_custom_attributes(builder)
        for x in (-0.095, 0.095):
            body = builder.add_body(
                xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                mass=1.0,
                com=wp.vec3(0.01, 0.0, 0.0),
                inertia=UNIT_INERTIA,
                lock_inertia=True,
            )
            builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device=self.default_device, skip_validation_joints=True)
        solver = self._make_solver(model, "moreau", newton.CollisionPipeline(model))
        contacts = solver.contacts
        observables = solver.observables(contacts=contacts, kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F})
        state_in, state_out = model.state(), model.state()
        state_in.body_qd.assign(
            np.array([[1.0, 0.0, -0.2, 0.0, 30.0, 0.0], [-1.0, 0.0, 0.2, 0.0, -30.0, 0.0]], dtype=np.float32)
        )
        solver.step(state_in, state_out, None, None, 0.02, observables=observables)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(count, 1)
        actual = observables.contact_f.numpy()
        self.assertGreater(np.linalg.norm(actual[0][3:]), 0.1)

        # Detect independently at the midpoint poses
        state_mid = model.state()
        wp.copy(state_mid.body_q, solver._pipeline_detector._state.body_q)
        self.assertFalse(np.allclose(state_mid.body_q.numpy(), state_in.body_q.numpy(), atol=1e-3))
        pipeline = newton.CollisionPipeline(model)
        contacts_mid = pipeline.contacts()
        pipeline.collide(state_mid, contacts_mid)
        self.assertEqual(int(contacts_mid.rigid_contact_count.numpy()[0]), 1)

        # Compare the world-space witnesses of the exported and midpoint contacts
        def world_witnesses(contacts, body_q):
            shape_body = model.shape_body.numpy()
            points = []
            for shape, point in (
                (contacts.rigid_contact_shape0, contacts.rigid_contact_point0),
                (contacts.rigid_contact_shape1, contacts.rigid_contact_point1),
            ):
                q = body_q[shape_body[int(shape.numpy()[0])]]
                pose = wp.transform(wp.vec3(*q[:3]), wp.quat(*q[3:]))
                points.append(np.array(wp.transform_point(pose, wp.vec3(*point.numpy()[0]))))
            return np.array(points)

        np.testing.assert_allclose(
            world_witnesses(contacts, state_in.body_q.numpy()),
            world_witnesses(contacts_mid, state_mid.body_q.numpy()),
            atol=1e-6,
        )

    def test_failed_midpoint_detection_preserves_input_poses(self):
        """Restore the input body-frame poses when the owned pipeline raises during a Moreau-Jean step."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = builder.add_body(
            xform=wp.transform((0.0, 0.0, 0.3), wp.quat_rpy(0.3, 0.2, 0.1)),
            mass=1.0,
            com=wp.vec3(0.02, 0.01, 0.0),
            inertia=UNIT_INERTIA,
            lock_inertia=True,
        )
        builder.add_shape_sphere(body, radius=0.1)
        builder.add_ground_plane()
        model = builder.finalize(device=self.default_device)
        self.assertGreater(np.linalg.norm(model.body_com.numpy()), 0.0)
        solver = self._make_solver(model, "moreau", newton.CollisionPipeline(model))
        state_in, state_out = model.state(), model.state()
        body_q = state_in.body_q.numpy()

        def fail(*args, **kwargs):
            raise RuntimeError("detection failed")

        solver._run_rigid_collision = fail
        with self.assertRaisesRegex(RuntimeError, "detection failed"):
            solver.step(state_in, state_out, None, None, 0.005)
        np.testing.assert_allclose(state_in.body_q.numpy(), body_q, atol=1e-6)

    def test_contact_capacity_follows_owned_pipeline(self):
        """Size Kamino's contacts from an owned pipeline that does not publish its capacity."""
        model = self._make_model()
        model.rigid_contact_max = 1
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, publish_capacity=False)
        config = SolverKamino.Config(integrator="moreau", max_contacts_per_world=100)
        solver = SolverKamino(model, config=config, collision_pipeline=pipeline)
        self.assertEqual(model.rigid_contact_max, 1)
        self.assertEqual(solver.world_contact_capacity, [64])


class TestSolverKaminoStatus(NewtonTestCase):
    def setUp(self):
        """Configure the default Warp device for status tests."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

    def _make_three_world_model(self) -> newton.Model:
        """Build a three-world model for status contract checks."""
        source_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverKamino.register_custom_attributes(source_builder)
        basics.build_sphere_on_plane(builder=source_builder, z_offset=0.5)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverKamino.register_custom_attributes(builder)
        builder.replicate(source_builder, copy_count=3)
        return builder.finalize(device=self.default_device, skip_validation_joints=True)

    def _step_and_assert_status_contract(
        self,
        solver: newton.solvers.SolverKamino,
        model: newton.Model,
    ) -> None:
        """Advance one step and verify the public terminal-status and residual contracts."""
        observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL})
        solver.step(model.state(), model.state(), control=None, contacts=None, dt=SIM_DT, observables=observables)
        self._assert_residual_matches_status(solver, observables)
        status = solver.status
        common_fields = ("converged", "iterations", "r_p", "r_d")

        self.assertIsInstance(status, wp.array)
        self.assertIs(status, solver._solver_kamino.solver_fd.data.status)
        self.assertEqual(status.shape, (3,))
        self.assertEqual(status.device, self.default_device)
        self.assertTrue(set(common_fields).issubset(status.dtype.vars))

        status_host = status.numpy()
        for field in common_fields:
            self.assertEqual(status_host[field].shape, (3,))
        self.assertTrue(np.all((status_host["converged"] == 0) | (status_host["converged"] == 1)))
        self.assertTrue(np.all(status_host["iterations"] > 0))
        for field in ("r_p", "r_d"):
            self.assertTrue(np.all(np.isfinite(status_host[field])))
            self.assertTrue(np.all(status_host[field] >= 0.0))

    def _assert_residual_matches_status(
        self,
        solver: newton.solvers.SolverKamino,
        observables: newton.solvers.SolverBase.Observables,
    ) -> None:
        """Check the residual observable against the terminal status and stopping tolerances."""
        solver_fd = solver._solver_kamino.solver_fd
        status = solver.status.numpy()
        world_count = solver.model.world_count
        residual = observables.solver_residual.numpy()
        self.assertEqual(residual.shape, (world_count + 1,))
        # Kamino does not simulate global world -1.
        self.assertEqual(residual[world_count], 0.0)
        residual = residual[:world_count]
        self.assertTrue(np.all(residual >= 0.0))
        if isinstance(solver_fd, PADMMSolver):
            config = solver_fd.data.config.numpy()
            expected = np.maximum.reduce(
                [
                    _tolerance_scaled(status["r_p"], config["primal_tolerance"]),
                    _tolerance_scaled(status["r_d"], config["dual_tolerance"]),
                ]
            )
            np.testing.assert_allclose(residual, expected, rtol=1e-6)
            # PADMM additionally requires more than one iteration before it converges.
            self.assertTrue(np.all(residual[status["converged"] == 1] <= 1.0))
            return
        if "failed" in status.dtype.names:
            self.assertTrue(np.all(np.isinf(residual[status["failed"] == 1])))
        else:
            config = solver_fd.data.config.numpy()
            expected = _tolerance_scaled(
                np.maximum.reduce([status["r_p"], status["r_d"], status["r_c"]]), config["tolerance"]
            )
            expected[status["apgd_line_search_failed"] != 0] = np.inf
            np.testing.assert_allclose(residual, expected, rtol=1e-6)
        np.testing.assert_array_equal(residual <= 1.0, status["converged"] == 1)

    def test_tolerance_scaled_residual_edge_cases(self):
        """Scale residuals by tolerance, keep zero tolerances finite, and never return NaN."""
        residual = np.array([0.5, 0.0, 2.0, np.nan, np.nan, np.inf], dtype=np.float32)
        tolerance = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        out = wp.zeros(residual.shape[0], dtype=wp.float32, device=self.default_device)
        wp.launch(
            _eval_tolerance_scaled_residual,
            dim=residual.shape[0],
            inputs=[
                wp.array(residual, dtype=wp.float32, device=self.default_device),
                wp.array(tolerance, dtype=wp.float32, device=self.default_device),
            ],
            outputs=[out],
            device=self.default_device,
        )
        np.testing.assert_array_equal(out.numpy(), [0.5, 0.0, np.inf, np.inf, np.inf, np.inf])

    def test_solver_residual_reports_unconverged_worlds(self):
        """Report residuals above one for worlds that exhaust their iteration budget.

        The contact-free status fixture converges trivially, so this uses a jointed
        four-bar that starts in ground contact.
        """
        source_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverKamino.register_custom_attributes(source_builder)
        build_boxes_fourbar(builder=source_builder)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverKamino.register_custom_attributes(builder)
        builder.replicate(source_builder, copy_count=2)
        model = builder.finalize(device=self.default_device, skip_validation_joints=True)

        budgets = {
            "padmm": {"padmm": kamino_config.PADMMSolverConfig(max_iterations=3)},
            "scc": {"scc": kamino_config.SCCSolverConfig(max_alternating_iterations=1)},
            "lox": {"lox": kamino_config.LOXSolverConfig(max_iterations=2)},
        }
        for dynamics_solver, budget in budgets.items():
            with self.subTest(dynamics_solver=dynamics_solver):
                solver = newton.solvers.SolverKamino(
                    model,
                    config=newton.solvers.SolverKamino.Config(dynamics_solver=dynamics_solver, **budget),
                    collision_pipeline=newton.CollisionPipeline(model),
                )
                observables = solver.observables({solver.ObservableKind.SOLVER_RESIDUAL})
                solver.step(model.state(), model.state(), None, None, SIM_DT, observables=observables)
                self._assert_residual_matches_status(solver, observables)
                residual = observables.solver_residual.numpy()[: model.world_count]
                self.assertTrue(np.all(np.isfinite(residual)))
                self.assertTrue(np.all(residual > 1.0))

    def test_deprecated_contact_options_warn(self):
        """Warn when accessing the deprecated complementarity tolerance and speculative contact cull options."""
        padmm = kamino_config.PADMMSolverConfig()
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "compl_tolerance") as warning:
            padmm.compl_tolerance = 1.0e-6
        self.assertEqual(warning.filename, __file__)
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "compl_tolerance"):
            self.assertEqual(padmm.compl_tolerance, float("inf"))

        # The USD complementarity tolerance is ignored without a warning
        authored = SimpleNamespace(
            kamino=SimpleNamespace(
                padmm_complementarity_tolerance=wp.array([1.0e-4], dtype=wp.float32, device=self.default_device)
            )
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonDeprecationWarning)
            kamino_config.PADMMSolverConfig.from_model(authored)

        dynamics = kamino_config.ConstrainedDynamicsConfig()
        self.assertTrue(dynamics.cull_unreachable_contacts)
        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, "cull_unreachable_contacts") as warning:
            dynamics.cull_speculative_contacts = True
        self.assertEqual(warning.filename, __file__)
        self.assertTrue(dynamics.cull_unreachable_contacts)

    def test_padmm_status_is_always_available(self):
        """Verify PADMM terminal status is available regardless of detailed collection."""
        model = self._make_three_world_model()

        for (backend, ordering), collect_solver_info in product(
            (("LLTB", None), ("LDL", "meca"), ("LDL", "rcm")), (False, True)
        ):
            # Zero tolerances with the exactly converged contact-free worlds also check that 0/0 reports zero.
            padmm = (
                kamino_config.PADMMSolverConfig(primal_tolerance=0.0, dual_tolerance=0.0)
                if collect_solver_info
                else None
            )
            with self.subTest(backend=backend, ordering=ordering, collect_solver_info=collect_solver_info):
                solver = newton.solvers.SolverKamino(
                    model,
                    config=newton.solvers.SolverKamino.Config(
                        dynamics_solver="padmm",
                        dynamics=kamino_config.ConstrainedDynamicsConfig(
                            linear_solver_type=backend, linear_solver_kwargs={"ordering": ordering} if ordering else {}
                        ),
                        collect_solver_info=collect_solver_info,
                        padmm=padmm,
                    ),
                )
                self.assertIsInstance(
                    solver._solver_kamino.problem_fd.delassus.solver,
                    LDLBlockSparseSolver if backend == "LDL" else LLTBlockedSolver,
                )
                if ordering:
                    self.assertEqual(solver._solver_kamino.problem_fd.delassus.solver.ordering, ordering)
                self._step_and_assert_status_contract(solver, model)

    def test_scc_status_is_always_available(self):
        """Verify SCC terminal status is available regardless of detailed collection."""
        model = self._make_three_world_model()

        for collect_solver_info in (False, True):
            # A zero tolerance with the exactly converged contact-free worlds also checks that 0/0 reports zero.
            scc = kamino_config.SCCSolverConfig(tolerance=0.0) if collect_solver_info else None
            with self.subTest(collect_solver_info=collect_solver_info):
                solver = newton.solvers.SolverKamino(
                    model,
                    config=newton.solvers.SolverKamino.Config(
                        dynamics_solver="scc",
                        collect_solver_info=collect_solver_info,
                        scc=scc,
                    ),
                )
                self._step_and_assert_status_contract(solver, model)

    def test_lox_status_is_always_available(self):
        """Verify LOX terminal status is available with or without solution metrics."""
        model = self._make_three_world_model()

        for compute_solution_metrics in (False, True):
            with self.subTest(compute_solution_metrics=compute_solution_metrics):
                config = newton.solvers.SolverKamino.Config(
                    dynamics_solver="lox",
                    compute_solution_metrics=compute_solution_metrics,
                )
                solver = newton.solvers.SolverKamino(model, config=config)
                self._step_and_assert_status_contract(solver, model)

                status_host = solver.status.numpy()
                np.testing.assert_array_equal(status_host["failed"], 0)
                self.assertTrue(np.all(status_host["iterations"] <= config.lox.max_iterations))


class TestSolverKaminoScratchStateReset(NewtonTestCase):
    """Check the assumption that every solver iteration reinitializes the scratch state."""

    def setUp(self):
        """Configure the default Warp device for scratch-state tests."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

    def _assert_step_resets_scratch_state(
        self,
        dynamics_solver: Literal["padmm", "scc"],
        warmstart_mode: Literal["none", "internal", "containers"],
    ) -> None:
        """Assert that a single step resets the dynamics solver scratch state before solving."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverKamino.register_custom_attributes(builder)
        basics.build_sphere_on_plane(builder=builder, z_offset=BASE_HEIGHT)
        model = builder.finalize(device=self.default_device, skip_validation_joints=True)

        config = SolverKamino.Config(dynamics_solver=dynamics_solver)
        if dynamics_solver == "padmm":
            config.padmm.warmstart_mode = warmstart_mode
        else:
            config.scc.warmstart_mode = warmstart_mode
        solver = SolverKamino(model, config=config)

        solver_fd = solver._solver_kamino.solver_fd
        state = solver_fd.data.state
        recorder = mock.Mock()
        with (
            mock.patch.object(state, "reset", wraps=state.reset) as reset_spy,
            mock.patch.object(solver_fd, "solve", wraps=solver_fd.solve) as solve_spy,
        ):
            recorder.attach_mock(reset_spy, "reset")
            recorder.attach_mock(solve_spy, "solve")
            solver.step(model.state(), model.state(), control=None, contacts=None, dt=SIM_DT)

        # Require the calls to pair up as (reset, solve), so that a reset that goes missing or
        # drifts after the solve is caught regardless of how many solves a step performs.
        call_order = [name for name, _, _ in recorder.mock_calls]
        self.assertTrue(call_order, "the step performed no dynamics solve")
        self.assertEqual(call_order, ["reset", "solve"] * (len(call_order) // 2))

    def test_padmm_step_resets_scratch_state(self):
        """Verify PADMM reinitializes its scratch state on both the cold- and warm-start paths."""
        for warmstart_mode in ("none", "internal"):
            with self.subTest(warmstart_mode=warmstart_mode):
                self._assert_step_resets_scratch_state("padmm", warmstart_mode)

    def test_scc_step_resets_scratch_state(self):
        """Verify SCC reinitializes its scratch state on both the cold- and warm-start paths."""
        for warmstart_mode in ("none", "internal"):
            with self.subTest(warmstart_mode=warmstart_mode):
                self._assert_step_resets_scratch_state("scc", warmstart_mode)


class TestSolverKaminoStepCallbacks(NewtonTestCase):
    """Check that joint forces written by the step callbacks are applied and exported consistently."""

    def setUp(self):
        """Configure the default Warp device for step-callback tests."""
        setup_test_output(self)
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

    def _step_with_callback(
        self, stage: Literal["pre", "post"] | None, armature: float, tau_control: float, tau_callback: float = 0.0
    ) -> tuple[float, float]:
        """Step a unit-inertia body on a revolute joint once, with an optional callback overwriting the joint force.

        Returns the angular acceleration of the body and the exported torque of its parent joint.
        """
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Y, armature=armature)
        builder.add_articulation([joint])
        model = builder.finalize(device=self.default_device)
        solver = SolverKamino(model)

        def callback(solver_impl, state_in, state_out, control, contacts):
            control.tau_j.fill_(tau_callback)

        if stage is not None:
            getattr(solver._solver_kamino, f"set_{stage}_step_callback")(callback)

        state_in, state_out, control = model.state(), model.state(), model.control()
        control.joint_f.fill_(tau_control)
        observables = solver.observables({SolverKamino.ObservableKind.BODY_PARENT_F})
        solver.step(state_in, state_out, control, None, SIM_DT, observables=observables)

        alpha = (state_out.body_qd.numpy()[0, 4] - state_in.body_qd.numpy()[0, 4]) / SIM_DT
        return alpha, observables.body_parent_f.numpy()[0, 4]

    def test_step_without_callback_applies_joint_force(self):
        """Verify that a joint force drives the step and its export when the joint dynamics are not deferred."""
        for armature in (0.0, 1.0):
            with self.subTest(armature=armature):
                with mock.patch.object(SolverKaminoImpl, "_update_joint_dynamics") as deferred_dynamics:
                    alpha, torque = self._step_with_callback(None, armature, tau_control=1.0)
                deferred_dynamics.assert_not_called()
                self.assertAlmostEqual(alpha, 1.0 / (1.0 + armature), places=4)
                self.assertAlmostEqual(torque, alpha, places=4)

    def test_prestep_callback_applies_joint_force_in_same_step(self):
        """Verify that a joint force written by the pre-step callback drives the same step and its export."""
        for armature in (0.0, 1.0):
            with self.subTest(armature=armature):
                alpha, torque = self._step_with_callback("pre", armature, tau_control=0.0, tau_callback=1.0)
                self.assertAlmostEqual(alpha, 1.0 / (1.0 + armature), places=4)
                self.assertAlmostEqual(torque, alpha, places=4)

    def test_poststep_callback_does_not_alter_exported_parent_wrench(self):
        """Verify that a joint force written by the post-step callback is not mixed into the export."""
        for armature in (0.0, 1.0):
            with self.subTest(armature=armature):
                alpha, torque = self._step_with_callback("post", armature, tau_control=1.0, tau_callback=2.0)
                self.assertAlmostEqual(alpha, 1.0 / (1.0 + armature), places=4)
                self.assertAlmostEqual(torque, alpha, places=4)


class TestSolverKaminoImpl(NewtonTestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        self.verbose = test_context.verbose  # Set to True to enable verbose output

        setup_test_output(self, verbose=self.verbose)

        self.progress = test_context.verbose  # Set to True to show progress bars during long tests
        self.seed = 42

    ###
    # Test Solver Construction
    ###

    def test_00_make_default_invalid(self):
        """
        Test that creating a default Kamino solver without a model raises an error.
        """
        self.assertRaises(TypeError, SolverKaminoImpl)

    def test_01_make_default_valid_with_limits_and_without_contacts(self):
        """
        Test creating a default Kamino solver without support for contacts.
        """
        builder = build_boxes_fourbar()
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        solver = SolverKaminoImpl(model=model)
        self.assertIsInstance(solver, SolverKaminoImpl)
        assert_solver_components(self, solver)

    def test_02_make_default_valid_with_limits_and_with_contacts(self):
        """
        Test creating a default Kamino solver with support for contacts.
        """
        builder = build_boxes_fourbar()
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        contacts = ContactsKamino(capacity=[64] * model.size.num_worlds, device=model.device)
        solver = SolverKaminoImpl(model=model, contacts=contacts)
        self.assertIsInstance(solver, SolverKaminoImpl)
        assert_solver_components(self, solver)

    def test_03_make_default_valid_without_limits_and_without_contacts(self):
        """
        Test creating a default Kamino solver without support for contacts.
        """
        builder = build_boxes_fourbar(limits=False)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        solver = SolverKaminoImpl(model=model)
        self.assertIsInstance(solver, SolverKaminoImpl)
        assert_solver_components(self, solver)
        self.assertIsNone(solver._limits.data.wid)

    def test_04_make_default_valid_without_limits_and_with_contacts(self):
        """
        Test creating a default Kamino solver with support for contacts.
        """
        builder = build_boxes_fourbar(limits=False)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        contacts = ContactsKamino(capacity=[64] * model.size.num_worlds, device=model.device)
        solver = SolverKaminoImpl(model=model, contacts=contacts)
        self.assertIsInstance(solver, SolverKaminoImpl)
        assert_solver_components(self, solver)
        self.assertIsNone(solver._limits.data.wid)

    ###
    # Test Reset Operations
    ###

    def test_05_reset_to_default_state(self):
        """
        Test resetting multiple world solvers to default state defined in the model.
        """
        builder = newton.ModelBuilder()
        builder.replicate(builder=build_boxes_fourbar(limits=False), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        solver = SolverKaminoImpl(model=model)

        # Set a pre-step control callback to apply external forces
        # that will sufficiently perturb the system state
        solver.set_pre_step_callback(test_prestep_callback)

        # Create a state container to hold the output of the reset
        # and a world_mask array to specify which worlds to reset
        state_0 = model.state()
        state_p = model.state()
        state_n = model.state()
        control = model.control()
        world_mask = wp.array([False, True, False], dtype=wp.bool, device=self.default_device)

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the initial state
        solver.reset(state=state_n)

        # Check that all worlds were reset
        assert_states_equal(self, state_n, state_0)

        # Step the solver a few times to change the state
        solver._reset()
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Create a copy of the current state before reset
        state_n_ref = model.state()
        state_n_ref.copy_from(state_n)

        # Reset only the specified worlds to the initial state
        solver.reset(state=state_n, world_mask=world_mask)

        # Check that only the specified worlds were reset
        assert_states_close_masked(model, state_n, state_0, state_n_ref, world_mask)

    def test_06_reset_but_preserve_state(self):
        """
        Test resetting multiple world solvers while preserving the state.
        """
        builder = newton.ModelBuilder()
        builder.replicate(builder=build_boxes_fourbar(limits=False), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        solver = SolverKaminoImpl(model=model)

        # Set a pre-step control callback to apply external forces
        # that will sufficiently perturb the system state
        solver.set_pre_step_callback(test_prestep_callback)

        # Create a state container to hold the output of the reset
        # and a world_mask array to specify which worlds to reset
        state_0 = model.state()
        state_p = model.state()
        state_n = model.state()
        control = model.control()
        world_mask = wp.array([False, True, False], dtype=wp.bool, device=self.default_device)

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Create a copy of the current state before reset
        state_n_ref = model.state()
        state_n_ref.copy_from(state_n)

        # Reset select worlds, while preserving the state
        solver.reset(state=state_n, world_mask=world_mask, config=SolverKamino.ResetConfig.preserve())

        # Check that masked out worlds are fully preserved
        assert_states_close_masked(model, state_n, None, state_n_ref, world_mask=world_mask)

        # Check that positions/velocities are preserved in reset worlds
        # (except q_j_p, reset to match q_j)
        assert_states_close_masked(
            model,
            state_n,
            state_n_ref,
            None,
            world_mask=world_mask,
            positions=True,
            velocities=True,
            forces=False,
            match_q_j_p_with_q_j=True,
        )

        # Check that wrenches and multipliers are reset in reset worlds
        assert_states_close_masked(
            model,
            state_n,
            state_0,
            None,
            world_mask=world_mask,
            positions=False,
            velocities=False,
            forces=True,
        )

    def test_07_reset_to_base_state(self):
        """
        Test resetting multiple world solvers to specified floating base states.
        """
        builder = newton.ModelBuilder()
        builder.replicate(builder=build_boxes_fourbar(limits=False), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        solver = SolverKaminoImpl(model=model)

        # Set a pre-step control callback to apply external forces
        # that will sufficiently perturb the system state
        solver.set_pre_step_callback(test_prestep_callback)

        # Create a state container to hold the output of the reset
        # and a world_mask array to specify which worlds to reset
        state_p = model.state()
        state_n = model.state()
        control = model.control()
        world_mask = wp.array([True, True, False], dtype=wp.bool, device=self.default_device)

        # Define the reset base pose
        base_q_0_np = [0.1, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]
        base_q_0_np = np.tile(base_q_0_np, reps=model.size.num_worlds).astype(np.float32)
        base_q_0_np = base_q_0_np.reshape(model.size.num_worlds, 7)
        base_q_0: wp.array[wp.transformf] = wp.array(base_q_0_np, dtype=wp.transformf, device=self.default_device)

        # Define the reset base twist
        base_u_0_np = [0.0, 1.5, 0.0, 0.0, 0.0, 0.0]
        base_u_0_np = np.tile(base_u_0_np, reps=model.size.num_worlds).astype(np.float32)
        base_u_0_np = base_u_0_np.reshape(model.size.num_worlds, 6)
        base_u_0: wp.array[wp.spatial_vectorf] = wp.array(
            base_u_0_np, dtype=wp.spatial_vectorf, device=self.default_device
        )

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the specified base pose
        reset_config = SolverKamino.ResetConfig(base_pose=SolverKamino.ResetConfig.FromBaseQ(base_q_0))
        solver.reset(state=state_n, config=reset_config)

        # Check consistency of state after reset
        check_post_reset_state_consistency(model=model, state=state_n)

        # Check if the assigned base body was correctly reset
        base_body_idx = model.info.base_body_index.numpy().copy()
        for wid in range(model.size.num_worlds):
            base_idx = base_body_idx[wid]
            if base_idx >= 0:
                np.testing.assert_allclose(
                    state_n.q_i.numpy()[base_idx],
                    base_q_0_np[wid],
                    rtol=rtol,
                    atol=atol,
                )

        # Step the solver a few times to change the state
        solver._reset()
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the specified base pose + velocity
        reset_config = SolverKamino.ResetConfig(
            base_pose=SolverKamino.ResetConfig.FromBaseQ(base_q_0),
            base_velocity=SolverKamino.ResetConfig.FromBaseU(base_u_0),
        )
        solver.reset(state=state_n, config=reset_config)

        # Check consistency of state after reset
        check_post_reset_state_consistency(model=model, state=state_n)

        # Check if the assigned base body was correctly reset
        for wid in range(model.size.num_worlds):
            base_idx = base_body_idx[wid]
            np.testing.assert_allclose(
                state_n.q_i.numpy()[base_idx],
                base_q_0_np[wid],
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                state_n.u_i.numpy()[base_idx],
                base_u_0_np[wid],
                rtol=rtol,
                atol=atol,
            )

        # Create a copy of the state after reset in all worlds
        state_n_reset_ref = model.state()
        state_n_reset_ref.copy_from(state_n)

        # Step the solver a few times to change the state
        solver._reset()
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Create a copy of the current state after stepping the solver
        state_n_stepped_ref = model.state()
        state_n_stepped_ref.copy_from(state_n)

        # Reset selected worlds to the specified base pose + velocity
        reset_config = SolverKamino.ResetConfig(
            base_pose=SolverKamino.ResetConfig.FromBaseQ(base_q_0),
            base_velocity=SolverKamino.ResetConfig.FromBaseU(base_u_0),
        )
        solver.reset(state=state_n, world_mask=world_mask, config=reset_config)

        # Check that state was correctly preserved or reset based on mask
        assert_states_close_masked(model, state_n, state_n_reset_ref, state_n_stepped_ref, world_mask)

    def test_08_reset_to_joint_state(self):
        """
        Test resetting multiple world solvers to specified joint states.
        """
        builder = newton.ModelBuilder()
        builder.replicate(builder=build_boxes_fourbar(limits=False), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        config = SolverKaminoImpl.Config(use_fk_solver=True)
        solver = SolverKaminoImpl(model=model, config=config)

        # Set a pre-step control callback to apply external forces
        # that will sufficiently perturb the system state
        solver.set_pre_step_callback(test_prestep_callback)

        # Create a state container to hold the output of the reset
        # and a world_mask array to specify which worlds to reset
        state_p = model.state()
        state_n = model.state()
        control = model.control()
        world_mask = wp.array([True, False, True], dtype=wp.bool, device=self.default_device)

        # Set default reset joint coordinates
        joint_q_0_np = [0.1, 0.1, 0.1, 0.1]
        joint_q_0_np = np.tile(joint_q_0_np, reps=model.size.num_worlds).astype(np.float32)
        joint_q_0: wp.array[wp.float32] = wp.array(joint_q_0_np, dtype=wp.float32, device=self.default_device)

        # Set default reset joint velocities
        joint_u_0_np = [0.1, 0.1, 0.1, 0.1]
        joint_u_0_np = np.tile(joint_u_0_np, reps=model.size.num_worlds).astype(np.float32)
        joint_u_0: wp.array[wp.float32] = wp.array(joint_u_0_np, dtype=wp.float32, device=self.default_device)

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the specified joint coords
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromJointQ(joint_q_0),
        )
        solver.reset(state=state_n, config=reset_config)

        # Check consistency of state after reset
        check_post_reset_state_consistency(model=model, state=state_n)

        # Check that joint_q matches prescribed values for actuators
        joint_q_np = state_n.q_j.numpy()
        coords_offset = model.joints.coords_offset.numpy()
        is_actuator = model.joints.act_type.numpy() != JointActuationType.PASSIVE
        for jid in range(model.size.sum_of_num_joints):
            if not is_actuator[jid]:
                continue
            np.testing.assert_allclose(
                joint_q_np[coords_offset[jid] : coords_offset[jid + 1]],
                joint_q_0_np[coords_offset[jid] : coords_offset[jid + 1]],
                rtol=rtol,
                atol=atol,
            )

        # Step the solver a few times to change the state
        solver._reset()
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the specified joint coords + velocities
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromJointQ(joint_q_0),
            body_velocities=SolverKamino.ResetConfig.FromJointU(joint_u_0),
        )
        solver.reset(state=state_n, config=reset_config)

        # Check consistency of state after reset
        check_post_reset_state_consistency(model=model, state=state_n)

        # Check that joint_q, joint_u matches prescribed values for actuators
        joint_q_np = state_n.q_j.numpy()
        joint_u_np = state_n.dq_j.numpy()
        coords_offset = model.joints.coords_offset.numpy()
        dofs_offset = model.joints.dofs_offset.numpy()
        is_actuator = model.joints.act_type.numpy() != JointActuationType.PASSIVE
        for jid in range(model.size.sum_of_num_joints):
            if not is_actuator[jid]:
                continue
            np.testing.assert_allclose(
                joint_q_np[coords_offset[jid] : coords_offset[jid + 1]],
                joint_q_0_np[coords_offset[jid] : coords_offset[jid + 1]],
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                joint_u_np[dofs_offset[jid] : dofs_offset[jid + 1]],
                joint_u_0_np[dofs_offset[jid] : dofs_offset[jid + 1]],
                rtol=rtol,
                atol=atol,
            )

        # Create a copy of the state after reset in all worlds
        state_n_reset_ref = model.state()
        state_n_reset_ref.copy_from(state_n)

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Create a copy of the current state after stepping the solver
        state_n_stepped_ref = model.state()
        state_n_stepped_ref.copy_from(state_n)

        # Reset selected worlds to the specified joint coords + velocities
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromJointQ(joint_q_0),
            body_velocities=SolverKamino.ResetConfig.FromJointU(joint_u_0),
        )
        solver.reset(state=state_n, world_mask=world_mask, config=reset_config)

        # Check that state was correctly preserved or reset based on mask
        assert_states_close_masked(model, state_n, state_n_reset_ref, state_n_stepped_ref, world_mask)

    def test_09_reset_to_actuator_state(self):
        """
        Test resetting multiple world solvers to specified actuator states.
        """
        builder = newton.ModelBuilder()
        builder.replicate(builder=build_boxes_fourbar(limits=False), copy_count=3)
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))
        config = SolverKaminoImpl.Config(use_fk_solver=True)
        solver = SolverKaminoImpl(model=model, config=config)

        # Set a pre-step control callback to apply external forces
        # that will sufficiently perturb the system state
        solver.set_pre_step_callback(test_prestep_callback)

        # Create a state container to hold the output of the reset
        # and a world_mask array to specify which worlds to reset
        state_p = model.state()
        state_n = model.state()
        control = model.control()
        world_mask = wp.array([True, False, True], dtype=wp.bool, device=self.default_device)

        # Set default reset joint coordinates
        actuator_q_0_np = [0.25, 0.25]
        actuator_q_0_np = np.tile(actuator_q_0_np, reps=model.size.num_worlds)
        actuator_q_0: wp.array[wp.float32] = wp.array(actuator_q_0_np, dtype=wp.float32, device=self.default_device)

        # Set default reset joint velocities
        actuator_u_0_np = [-1.0, -1.0]
        actuator_u_0_np = np.tile(actuator_u_0_np, reps=model.size.num_worlds)
        actuator_u_0: wp.array[wp.float32] = wp.array(actuator_u_0_np, dtype=wp.float32, device=self.default_device)

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the specified actuator coords
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromActuatorQ(actuator_q_0),
        )
        solver.reset(state=state_n, config=reset_config)

        # Check consistency of state after reset
        check_post_reset_state_consistency(model=model, state=state_n)

        # Check that joint_q matches prescribed values for actuators
        joint_q_np = state_n.q_j.numpy()
        coords_offset = model.joints.coords_offset.numpy()
        act_coords_offset = model.joints.actuated_coords_offset.numpy()
        is_actuator = model.joints.act_type.numpy() != JointActuationType.PASSIVE
        for jid in range(model.size.sum_of_num_joints):
            if not is_actuator[jid]:
                continue
            np.testing.assert_allclose(
                joint_q_np[coords_offset[jid] : coords_offset[jid + 1]],
                actuator_q_0_np[act_coords_offset[jid] : act_coords_offset[jid + 1]],
                rtol=rtol,
                atol=atol,
            )

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Reset all worlds to the specified actuator coords and velocities
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromActuatorQ(actuator_q_0),
            body_velocities=SolverKamino.ResetConfig.FromActuatorU(actuator_u_0),
        )
        solver.reset(state=state_n, config=reset_config)

        # Check consistency of state after reset
        check_post_reset_state_consistency(model=model, state=state_n)

        # Check that joint_q, joint_u matches prescribed values for actuators
        joint_q_np = state_n.q_j.numpy()
        joint_u_np = state_n.dq_j.numpy()
        coords_offset = model.joints.coords_offset.numpy()
        act_coords_offset = model.joints.actuated_coords_offset.numpy()
        dofs_offset = model.joints.dofs_offset.numpy()
        act_dofs_offset = model.joints.actuated_dofs_offset.numpy()
        is_actuator = model.joints.act_type.numpy() != JointActuationType.PASSIVE
        for jid in range(model.size.sum_of_num_joints):
            if not is_actuator[jid]:
                continue
            np.testing.assert_allclose(
                joint_q_np[coords_offset[jid] : coords_offset[jid + 1]],
                actuator_q_0_np[act_coords_offset[jid] : act_coords_offset[jid + 1]],
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                joint_u_np[dofs_offset[jid] : dofs_offset[jid + 1]],
                actuator_u_0_np[act_dofs_offset[jid] : act_dofs_offset[jid + 1]],
                rtol=rtol,
                atol=atol,
            )

        # Create a copy of the state after reset in all worlds
        state_n_reset_ref = model.state()
        state_n_reset_ref.copy_from(state_n)

        # Step the solver a few times to change the state
        step_solver(
            num_steps=11,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            show_progress=self.progress or self.verbose,
        )

        # Create a copy of the current state after stepping the solver
        state_n_stepped_ref = model.state()
        state_n_stepped_ref.copy_from(state_n)

        # Reset selected worlds to the specified actuator coords + velocities
        reset_config = SolverKamino.ResetConfig(
            body_poses=SolverKamino.ResetConfig.FromActuatorQ(actuator_q_0),
            body_velocities=SolverKamino.ResetConfig.FromActuatorU(actuator_u_0),
        )
        solver.reset(state=state_n, world_mask=world_mask, config=reset_config)

        # Check that state was correctly preserved or reset based on mask
        assert_states_close_masked(model, state_n, state_n_reset_ref, state_n_stepped_ref, world_mask)

    def test_pipeline_matching_dispatch(self):
        """Use pipeline misses only for positional container warm starts that opt in."""
        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.1)
        builder.add_ground_plane()
        model = builder.finalize(device=self.default_device)
        for mode, method, use_matching, pipeline_mode, expect_map in (
            ("containers", "key_and_position", True, "latest", True),
            ("containers", "key_and_position", False, "latest", False),
            ("containers", "key_and_position", True, "disabled", False),
            ("containers", "geom_pair_net_force", True, "latest", False),
            ("internal", "key_and_position", True, "latest", False),
            ("none", "key_and_position", True, "latest", False),
        ):
            with self.subTest(mode=mode, method=method, use_matching=use_matching, pipeline_mode=pipeline_mode):
                config = SolverKamino.Config()
                config.padmm.warmstart_mode = mode
                config.padmm.contact_warmstart_method = method
                solver = SolverKamino(model, config=config, use_pipeline_contact_matching=use_matching)
                pipeline = newton.CollisionPipeline(model, contact_matching=pipeline_mode)
                contacts = pipeline.contacts()
                state_in, state_out = model.state(), model.state()
                pipeline.collide(state_in, contacts)
                solver.step(state_in, state_out, None, contacts, 1e-3)
                self.assertEqual(solver._contacts_kamino.data.matched_slots is not None, expect_map)
                if mode != "containers":
                    continue

                # Keep the point stationary so Kamino's position search succeeds even on a pipeline miss.
                pipeline.collide(state_in, contacts)
                if contacts.rigid_contact_match_index is not None:
                    contacts.rigid_contact_match_index.fill_(-1)
                native = solver._contacts_kamino
                solver._convert_newton_contacts(state_in, contacts, native, 1e-3)
                impl = solver._solver_kamino
                impl._ws_contacts.warmstart(impl._model, impl._data, native)
                reaction = native.reaction.numpy()[0, 2]
                if expect_map:
                    self.assertEqual(reaction, 0.0)
                else:
                    self.assertGreater(reaction, 0.0)

    def test_pipeline_match_history(self):
        """Preserve pipeline match history across selective resets and invalidate skipped or failed solves."""
        single = newton.ModelBuilder()
        body = single.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.09), wp.quat_identity()))
        single.add_shape_sphere(body, radius=0.1)
        single.add_ground_plane()
        builder = newton.ModelBuilder()
        builder.replicate(single, 2)
        model = builder.finalize(device=self.default_device)
        pipeline = newton.CollisionPipeline(model, contact_matching="latest")
        contacts = pipeline.contacts()
        solver = SolverKamino(model)
        state_in, state_out = model.state(), model.state()

        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, 1e-3)
        solver.reset(
            state_out,
            # The final mask entry selects the global world, which Kamino ignores.
            world_mask=wp.array([True] + [False] * model.world_count, dtype=wp.bool, device=model.device),
            config=SolverKamino.ResetConfig.preserve(),
        )

        # Check the warm start itself using the collision generation already solved by Kamino.
        # Only the reset world's cached reaction should be invalidated.
        native = solver._contacts_kamino
        self.assertEqual(int(native.model_active_contacts.numpy()[0]), 2)
        solver._contact_match_map.resolve(contacts, native)
        impl = solver._solver_kamino
        impl._ws_contacts.warmstart(impl._model, impl._data, native)
        world = native.wid.numpy()[:2]
        reaction = native.reaction.numpy()[:2, 2]
        self.assertEqual(float(reaction[world == 0].item()), 0.0)
        self.assertGreater(float(reaction[world == 1].item()), 0.0)

        # Matches from a collision pass that Kamino skipped cannot index its solved reactions.
        pipeline.collide(state_out, contacts)
        pipeline.collide(state_out, contacts)
        solver.step(state_out, state_in, None, contacts, 1e-3)
        count = int(native.model_active_contacts.numpy()[0])
        self.assertGreater(count, 0)
        np.testing.assert_array_equal(native.data.matched_slots.numpy()[:count], -1)

        def collide_after_solve(_solver, _state_in, _state_out, _control, _contacts):
            # The first collision pass is skipped by the solver.
            pipeline.collide(state_out, contacts)
            pipeline.collide(state_out, contacts)

        with mock.patch.object(solver._solver_kamino, "_post_step_cb", collide_after_solve):
            solver.step(state_in, state_out, None, contacts, 1e-3)
        solver.step(state_out, state_in, None, contacts, 1e-3)
        count = int(native.model_active_contacts.numpy()[0])
        self.assertGreater(count, 0)
        np.testing.assert_array_equal(native.data.matched_slots.numpy()[:count], -1)

        def fail_after_solve(*_args):
            raise RuntimeError("post-step callback failed")

        with (
            mock.patch.object(solver._solver_kamino, "_post_step_cb", fail_after_solve),
            self.assertRaisesRegex(RuntimeError, "post-step callback failed"),
        ):
            solver.step(state_in, state_out, None, contacts, 1e-3)
        # Retry with fresh input and the same contacts, whose old slot map is no longer usable.
        solver.step(model.state(), state_out, None, contacts, 1e-3)
        count = int(native.model_active_contacts.numpy()[0])
        self.assertGreater(count, 0)
        np.testing.assert_array_equal(native.data.matched_slots.numpy()[:count], -1)

    def test_10_reset_warmstarting_for_select_worlds(self):
        """Test resetting the contacts warmstarting cache for select worlds."""
        # Create a heterogenous, contact-rich model
        shape_types = [GeoType.SPHERE, GeoType.CAPSULE, GeoType.CYLINDER, GeoType.BOX, GeoType.CONE]
        shape_types = [type_.name.lower() for type_ in shape_types]
        shape_pairs = [(type1, type2) for type1 in shape_types for type2 in shape_types]
        builder = build_shape_pairs_test(
            shape_pairs=shape_pairs,
            distance=0.0,
            ground_box=True,
            ground_z=-1.0,  # Ensures non-zero contact reactions after just a few steps
        )
        model = ModelKamino.from_newton(builder.finalize(device=self.default_device))

        # Initialize the solver and step it a few times
        detector = NewtonContactDetector(model)
        contacts = detector.contacts
        config = SolverKamino.Config()
        config.padmm.warmstart_mode = "containers"
        solver = SolverKaminoImpl(model=model, contacts=contacts, config=config)
        state_p = model.state()
        state_n = model.state()
        control = model.control()
        step_solver(
            num_steps=10,
            solver=solver,
            state_p=state_p,
            state_n=state_n,
            control=control,
            contacts=contacts,
            detector=detector,
        )

        # Check that all worlds have contacts, and that most reactions / velocities are non-trivial
        self.assertTrue(np.all(contacts.world_active_contacts.numpy() > 0))
        num_active = contacts.model_active_contacts.numpy()[0]
        reaction_norms = np.linalg.norm(contacts.reaction.numpy()[:num_active], axis=1)
        velocity_norms = np.linalg.norm(contacts.velocity.numpy()[:num_active], axis=1)
        self.assertTrue(np.count_nonzero(reaction_norms + velocity_norms) > 0.8 * num_active)

        # Reset the solver internals (including warmstarting) with a non-trivial mask
        rng = np.random.default_rng(self.seed)
        world_mask_np = sample_world_mask(model.size.num_worlds, rng, target_inactive_rate=0.5)[0]
        world_mask = wp.array(world_mask_np, dtype=wp.bool, device=self.default_device)
        solver.reset(state=state_n, world_mask=world_mask, config=SolverKamino.ResetConfig.preserve())

        # Run contact warmstarting, and check that contacts in reset worlds get cold-started
        solver._ws_contacts.warmstart(model=model, data=solver.data, contacts=contacts)
        reaction_norms = np.linalg.norm(contacts.reaction.numpy()[:num_active], axis=1)
        velocity_norms = np.linalg.norm(contacts.velocity.numpy()[:num_active], axis=1)
        contact_wid = contacts.wid.numpy()[:num_active]
        contact_reset_mask = world_mask_np[contact_wid]
        np.testing.assert_equal(reaction_norms[contact_reset_mask], 0.0)
        np.testing.assert_equal(velocity_norms[contact_reset_mask], 0.0)

        # Sanity check that not everything got cold-started
        self.assertTrue(max(reaction_norms) + max(velocity_norms) > 0.0)

    ###
    # Test Step Operations
    ###

    def test_11_step_multiple_worlds_from_initial_state_without_contacts(self):
        """
        Test stepping multiple worlds solvers initialized
        uniformly from the default initial state multiple times.
        """
        # Create a single-instance system
        single_builder = build_boxes_fourbar(ground=False)
        for i, (q_i_0, u_i_0) in enumerate(zip(single_builder.body_q, single_builder.body_qd, strict=True)):
            logger.debug("[single]: [builder]: body %s: q_i: %s", i, q_i_0)
            logger.debug("[single]: [builder]: body %s: u_i: %s", i, u_i_0)

        # Create a model and states from the builder
        single_model = ModelKamino.from_newton(single_builder.finalize(device=self.default_device))
        single_state_p = single_model.state()
        single_state_n = single_model.state()
        single_control = single_model.control()
        self.assertEqual(single_model.size.sum_of_num_bodies, 4)
        self.assertEqual(single_model.size.sum_of_num_joints, 4)
        for i, (q_i_0, u_i_0) in enumerate(zip(single_builder.body_q, single_builder.body_qd, strict=True)):
            np.testing.assert_allclose(single_model.bodies.q_i_0.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_model.bodies.u_i_0.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_p.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_p.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_n.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_n.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[single]: [init]: model.size:\n%s\n\n", single_model.size)
            logger.debug("[single]: [init]: single_state_p.q_i:\n%s\n\n", single_state_p.q_i)
            logger.debug("[single]: [init]: single_state_p.u_i:\n%s\n\n", single_state_p.u_i)
            logger.debug("[single]: [init]: single_state_p.w_i:\n%s\n\n", single_state_p.w_i)
            logger.debug("[single]: [init]: single_state_p.q_j:\n%s\n\n", single_state_p.q_j)
            logger.debug("[single]: [init]: single_state_p.dq_j:\n%s\n\n", single_state_p.dq_j)
            logger.debug("[single]: [init]: single_state_p.lambda_kin_j:\n%s\n\n", single_state_p.lambda_kin_j)
            logger.debug("[single]: [init]: single_state_p.lambda_dyn_j:\n%s\n\n", single_state_p.lambda_dyn_j)
            logger.debug("[single]: [init]: single_state_p.lambda_f_j:\n%s\n\n", single_state_p.lambda_f_j)
            logger.debug("[single]: [init]: single_state_p.lambda_tau_j:\n%s\n\n", single_state_p.lambda_tau_j)

        # Create simulator and check if the initial state is consistent with the contents of the builder
        single_solver = SolverKaminoImpl(model=single_model)
        self.assertIsInstance(single_solver, SolverKaminoImpl)
        assert_solver_components(self, single_solver)
        self.assertIs(single_solver._model, single_model)

        # Define the total number of sample steps to collect, and the
        # total number of execution steps from which to collect them
        num_worlds = 42
        num_steps = 1000

        # Collect the initial states
        initial_q_i = single_state_p.q_i.numpy().copy()
        initial_u_i = single_state_p.u_i.numpy().copy()
        initial_q_j = single_state_p.q_j.numpy().copy()
        initial_dq_j = single_state_p.dq_j.numpy().copy()
        initial_lambda_kin_j = single_state_p.lambda_kin_j.numpy().copy()
        initial_lambda_dyn_j = single_state_p.lambda_dyn_j.numpy().copy()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[samples]: [single]: [init]: q_i (shape=%s):\n%s\n", initial_q_i.shape, initial_q_i)
            logger.debug("[samples]: [single]: [init]: u_i (shape=%s):\n%s\n", initial_u_i.shape, initial_u_i)
            logger.debug("[samples]: [single]: [init]: w_i (shape=%s):\n%s\n", initial_u_i.shape, initial_u_i)
            logger.debug("[samples]: [single]: [init]: q_j (shape=%s):\n%s\n", initial_q_j.shape, initial_q_j)
            logger.debug("[samples]: [single]: [init]: dq_j (shape=%s):\n%s\n", initial_dq_j.shape, initial_dq_j)
            logger.debug(
                "[samples]: [single]: [init]: lambda_kin_j (shape=%s):\n%s\n",
                initial_lambda_kin_j.shape,
                initial_lambda_kin_j,
            )
            logger.debug(
                "[samples]: [single]: [init]: lambda_dyn_j (shape=%s):\n%s\n",
                initial_lambda_dyn_j.shape,
                initial_lambda_dyn_j,
            )

        # Set a simple control callback that applies control inputs
        # NOTE: We use this to disturb the system from its initial state
        single_solver.set_pre_step_callback(test_prestep_callback)

        # Run the simulation for the specified number of steps
        logger.debug("[single]: Executing %s single-world steps", num_steps)
        start_time = time.time()
        for step in range(num_steps):
            # Execute a single simulation step
            single_solver.step(state_in=single_state_p, state_out=single_state_n, control=single_control, dt=0.001)
            if self.verbose or self.progress:
                wp.synchronize()
                print_progress_bar(step + 1, num_steps, start_time, prefix="Progress", suffix="")

        # Collect the initial and final states
        final_q_i = single_state_n.q_i.numpy().copy()
        final_u_i = single_state_n.u_i.numpy().copy()
        final_w_i = single_state_n.w_i.numpy().copy()
        final_q_j = single_state_n.q_j.numpy().copy()
        final_dq_j = single_state_n.dq_j.numpy().copy()
        final_lambda_kin_j = single_state_n.lambda_kin_j.numpy().copy()
        final_lambda_dyn_j = single_state_n.lambda_dyn_j.numpy().copy()
        final_lambda_f_j = single_state_n.lambda_f_j.numpy().copy()
        final_lambda_tau_j = single_state_n.lambda_tau_j.numpy().copy()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[samples]: [single]: [final]: q_i (shape=%s):\n%s\n", final_q_i.shape, final_q_i)
            logger.debug("[samples]: [single]: [final]: u_i (shape=%s):\n%s\n", final_u_i.shape, final_u_i)
            logger.debug("[samples]: [single]: [final]: w_i (shape=%s):\n%s\n", final_w_i.shape, final_w_i)
            logger.debug("[samples]: [single]: [final]: q_j (shape=%s):\n%s\n", final_q_j.shape, final_q_j)
            logger.debug("[samples]: [single]: [final]: dq_j (shape=%s):\n%s\n", final_dq_j.shape, final_dq_j)
            logger.debug(
                "[samples]: [single]: [final]: lambda_kin_j (shape=%s):\n%s\n",
                final_lambda_kin_j.shape,
                final_lambda_kin_j,
            )
            logger.debug(
                "[samples]: [single]: [final]: lambda_dyn_j (shape=%s):\n%s\n",
                final_lambda_dyn_j.shape,
                final_lambda_dyn_j,
            )
            logger.debug(
                "[samples]: [single]: [final]: lambda_f_j (shape=%s):\n%s\n", final_lambda_f_j.shape, final_lambda_f_j
            )
            logger.debug(
                "[samples]: [single]: [final]: lambda_tau_j (shape=%s):\n%s\n",
                final_lambda_tau_j.shape,
                final_lambda_tau_j,
            )

        # Tile the collected states for comparison against the multi-instance simulator
        multi_init_q_i = np.tile(initial_q_i, (num_worlds, 1))
        multi_init_u_i = np.tile(initial_u_i, (num_worlds, 1))
        multi_init_q_j = np.tile(initial_q_j, (num_worlds, 1)).reshape(-1)
        multi_init_dq_j = np.tile(initial_dq_j, (num_worlds, 1)).reshape(-1)
        multi_final_q_i = np.tile(final_q_i, (num_worlds, 1))
        multi_final_u_i = np.tile(final_u_i, (num_worlds, 1))
        multi_final_q_j = np.tile(final_q_j, (num_worlds, 1)).reshape(-1)
        multi_final_dq_j = np.tile(final_dq_j, (num_worlds, 1)).reshape(-1)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[samples]: [multi] [init]: q_i (shape=%s):\n%s\n", multi_init_q_i.shape, multi_init_q_i)
            logger.debug("[samples]: [multi] [init]: u_i (shape=%s):\n%s\n", multi_init_u_i.shape, multi_init_u_i)
            logger.debug("[samples]: [multi] [init]: q_j (shape=%s):\n%s\n", multi_init_q_j.shape, multi_init_q_j)
            logger.debug("[samples]: [multi] [init]: dq_j (shape=%s):\n%s\n", multi_init_dq_j.shape, multi_init_dq_j)
            logger.debug("[samples]: [multi] [final]: q_i (shape=%s):\n%s\n", multi_final_q_i.shape, multi_final_q_i)
            logger.debug("[samples]: [multi] [final]: u_i (shape=%s):\n%s\n", multi_final_u_i.shape, multi_final_u_i)
            logger.debug("[samples]: [multi] [final]: q_j (shape=%s):\n%s\n", multi_final_q_j.shape, multi_final_q_j)
            logger.debug("[samples]: [multi] [final]: dq_j (shape=%s):\n%s\n", multi_final_dq_j.shape, multi_final_dq_j)

        # Create a multi-instance system by replicating the single-instance builder
        multi_builder = newton.ModelBuilder()
        multi_builder.replicate(builder=build_boxes_fourbar(ground=False), copy_count=num_worlds)
        if logger.isEnabledFor(logging.DEBUG):
            for i, (q_i_0, u_i_0) in enumerate(zip(multi_builder.body_q, multi_builder.body_qd, strict=True)):
                logger.debug("[multi]: [builder]: body %s: bid: %s", i, i)
                logger.debug("[multi]: [builder]: body %s: q_i: %s", i, q_i_0)
                logger.debug("[multi]: [builder]: body %s: u_i: %s", i, u_i_0)

        # Create a model and states from the builder
        multi_model = ModelKamino.from_newton(multi_builder.finalize(device=self.default_device))
        multi_state_p = multi_model.state()
        multi_state_n = multi_model.state()
        multi_control = multi_model.control()

        # Create simulator and check if the initial state is consistent with the contents of the builder
        multi_solver = SolverKaminoImpl(model=multi_model)
        self.assertEqual(multi_model.size.sum_of_num_bodies, single_model.size.sum_of_num_bodies * num_worlds)
        self.assertEqual(multi_model.size.sum_of_num_joints, single_model.size.sum_of_num_joints * num_worlds)
        for i, (q_i_0, u_i_0) in enumerate(zip(multi_builder.body_q, multi_builder.body_qd, strict=True)):
            np.testing.assert_allclose(multi_model.bodies.q_i_0.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_model.bodies.u_i_0.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_p.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_p.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_n.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_n.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[multi]: [init]: sim.model.size:\n%s\n\n", multi_model.size)
            logger.debug("[multi]: [init]: sim.model.state_previous.q_i:\n%s\n\n", multi_state_p.q_i)
            logger.debug("[multi]: [init]: sim.model.state_previous.u_i:\n%s\n\n", multi_state_p.u_i)
            logger.debug("[multi]: [init]: sim.model.state_previous.q_j:\n%s\n\n", multi_state_p.q_j)
            logger.debug("[multi]: [init]: sim.model.state_previous.dq_j:\n%s\n\n", multi_state_p.dq_j)
            logger.debug("[multi]: [init]: sim.model.state.q_i:\n%s\n\n", multi_state_n.q_i)
            logger.debug("[multi]: [init]: sim.model.state.u_i:\n%s\n\n", multi_state_n.u_i)
            logger.debug("[multi]: [init]: sim.model.state.q_j:\n%s\n\n", multi_state_n.q_j)
            logger.debug("[multi]: [init]: sim.model.state.dq_j:\n%s\n\n", multi_state_n.dq_j)
            logger.debug("[multi]: [init]: sim.model.control.tau_j:\n%s\n\n", multi_control.tau_j)

        # Check if the multi-instance simulator has initial states matching the tiled samples
        np.testing.assert_allclose(multi_state_p.q_i.numpy(), multi_init_q_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_p.u_i.numpy(), multi_init_u_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.q_i.numpy(), multi_init_q_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.u_i.numpy(), multi_init_u_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_p.q_j.numpy(), multi_init_q_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_p.dq_j.numpy(), multi_init_dq_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.q_j.numpy(), multi_init_q_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.dq_j.numpy(), multi_init_dq_j, rtol=rtol, atol=atol)

        # Set a simple control callback that applies control inputs
        # NOTE: We use this to disturb the system from its initial state
        multi_solver.set_pre_step_callback(test_prestep_callback)

        # Step the multi-instance simulator for the same number of steps
        logger.debug("[multi]: Executing %s multi-world steps", num_steps)
        start_time = time.time()
        for step in range(num_steps):
            # Execute a single simulation step
            multi_solver.step(state_in=multi_state_p, state_out=multi_state_n, control=multi_control, dt=0.001)
            if self.verbose or self.progress:
                wp.synchronize()
                print_progress_bar(step + 1, num_steps, start_time, prefix="Progress", suffix="")

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[multi]: [final]: multi_state_n.q_i:\n%s\n\n", multi_state_n.q_i)
            logger.debug("[multi]: [final]: multi_state_n.u_i:\n%s\n\n", multi_state_n.u_i)
            logger.debug("[multi]: [final]: multi_state_n.q_j:\n%s\n\n", multi_state_n.q_j)
            logger.debug("[multi]: [final]: multi_state_n.dq_j:\n%s\n\n", multi_state_n.dq_j)

        # Check that the next states match the collected samples
        np.testing.assert_allclose(multi_state_n.q_i.numpy(), multi_final_q_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.u_i.numpy(), multi_final_u_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.q_j.numpy(), multi_final_q_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.dq_j.numpy(), multi_final_dq_j, rtol=rtol, atol=atol)

    def test_12_step_multiple_worlds_from_initial_state_with_contacts(self):
        """
        Test stepping multiple world solvers initialized
        uniformly from the default initial state multiple times.
        """
        # Create a single-instance system
        single_builder = build_boxes_fourbar(ground=True)
        if logger.isEnabledFor(logging.DEBUG):
            for i, (q_i_0, u_i_0) in enumerate(zip(single_builder.body_q, single_builder.body_qd, strict=True)):
                logger.debug("[single]: [builder]: body %s: q_i: %s", i, q_i_0)
                logger.debug("[single]: [builder]: body %s: u_i: %s", i, u_i_0)

        # Create a model and states from the builder
        single_model = ModelKamino.from_newton(single_builder.finalize(device=self.default_device))
        single_state_p = single_model.state()
        single_state_n = single_model.state()
        single_control = single_model.control()
        self.assertEqual(single_model.size.sum_of_num_bodies, 4)
        self.assertEqual(single_model.size.sum_of_num_joints, 4)
        for i, (q_i_0, u_i_0) in enumerate(zip(single_builder.body_q, single_builder.body_qd, strict=True)):
            np.testing.assert_allclose(single_model.bodies.q_i_0.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_model.bodies.u_i_0.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_p.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_p.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_n.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(single_state_n.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[single]: [init]: model.size:\n%s\n\n", single_model.size)
            logger.debug("[single]: [init]: single_state_p.q_i:\n%s\n\n", single_state_p.q_i)
            logger.debug("[single]: [init]: single_state_p.u_i:\n%s\n\n", single_state_p.u_i)
            logger.debug("[single]: [init]: single_state_p.w_i:\n%s\n\n", single_state_p.w_i)
            logger.debug("[single]: [init]: single_state_p.q_j:\n%s\n\n", single_state_p.q_j)
            logger.debug("[single]: [init]: single_state_p.dq_j:\n%s\n\n", single_state_p.dq_j)
            logger.debug("[single]: [init]: single_state_p.lambda_kin_j:\n%s\n\n", single_state_p.lambda_kin_j)
            logger.debug("[single]: [init]: single_state_p.lambda_dyn_j:\n%s\n\n", single_state_p.lambda_dyn_j)
            logger.debug("[single]: [init]: single_state_p.lambda_f_j:\n%s\n\n", single_state_p.lambda_f_j)
            logger.debug("[single]: [init]: single_state_p.lambda_tau_j:\n%s\n\n", single_state_p.lambda_tau_j)
        # Create a contacts container for the single-instance system
        single_contacts = ContactsKamino(capacity=[64] * single_model.size.num_worlds, device=single_model.device)

        # Create simulator and check if the initial state is consistent with the contents of the builder
        single_solver = SolverKaminoImpl(model=single_model, contacts=single_contacts)
        self.assertIsInstance(single_solver, SolverKaminoImpl)
        assert_solver_components(self, single_solver)
        self.assertIs(single_solver._model, single_model)

        # Define the total number of sample steps to collect, and the
        # total number of execution steps from which to collect them
        num_worlds = 42
        num_steps = 1000

        # Collect the initial states
        initial_q_i = single_state_p.q_i.numpy().copy()
        initial_u_i = single_state_p.u_i.numpy().copy()
        initial_q_j = single_state_p.q_j.numpy().copy()
        initial_dq_j = single_state_p.dq_j.numpy().copy()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[samples]: [single]: [init]: q_i (shape=%s):\n%s\n", initial_q_i.shape, initial_q_i)
            logger.debug("[samples]: [single]: [init]: u_i (shape=%s):\n%s\n", initial_u_i.shape, initial_u_i)
            logger.debug("[samples]: [single]: [init]: w_i (shape=%s):\n%s\n", initial_u_i.shape, initial_u_i)
            logger.debug("[samples]: [single]: [init]: q_j (shape=%s):\n%s\n", initial_q_j.shape, initial_q_j)
            logger.debug("[samples]: [single]: [init]: dq_j (shape=%s):\n%s\n", initial_dq_j.shape, initial_dq_j)
            logger.debug(
                "[samples]: [single]: [init]: lambda_kin_j (shape=%s):\n%s\n", initial_dq_j.shape, initial_dq_j
            )

        # Set a simple control callback that applies control inputs
        # NOTE: We use this to disturb the system from its initial state
        single_solver.set_pre_step_callback(test_prestep_callback)

        # Run the simulation for the specified number of steps
        logger.debug("[single]: Executing %s single-world steps", num_steps)
        start_time = time.time()
        for step in range(num_steps):
            # Execute a single simulation step
            single_solver.step(single_state_p, single_state_n, single_control, contacts=single_contacts, dt=0.001)
            if self.verbose or self.progress:
                wp.synchronize()
                print_progress_bar(step + 1, num_steps, start_time, prefix="Progress", suffix="")

        # Collect the initial and final states
        final_q_i = single_state_n.q_i.numpy().copy()
        final_u_i = single_state_n.u_i.numpy().copy()
        final_w_i = single_state_n.w_i.numpy().copy()
        final_q_j = single_state_n.q_j.numpy().copy()
        final_dq_j = single_state_n.dq_j.numpy().copy()
        final_lambda_kin_j = single_state_n.lambda_kin_j.numpy().copy()
        final_lambda_dyn_j = single_state_n.lambda_dyn_j.numpy().copy()
        final_lambda_f_j = single_state_n.lambda_f_j.numpy().copy()
        final_lambda_tau_j = single_state_n.lambda_tau_j.numpy().copy()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[samples]: [single]: [final]: q_i (shape=%s):\n%s\n", final_q_i.shape, final_q_i)
            logger.debug("[samples]: [single]: [final]: u_i (shape=%s):\n%s\n", final_u_i.shape, final_u_i)
            logger.debug("[samples]: [single]: [final]: w_i (shape=%s):\n%s\n", final_w_i.shape, final_w_i)
            logger.debug("[samples]: [single]: [final]: q_j (shape=%s):\n%s\n", final_q_j.shape, final_q_j)
            logger.debug("[samples]: [single]: [final]: dq_j (shape=%s):\n%s\n", final_dq_j.shape, final_dq_j)
            logger.debug(
                "[samples]: [single]: [final]: lambda_kin_j (shape=%s):\n%s\n",
                final_lambda_kin_j.shape,
                final_lambda_kin_j,
            )
            logger.debug(
                "[samples]: [single]: [final]: lambda_dyn_j (shape=%s):\n%s\n",
                final_lambda_dyn_j.shape,
                final_lambda_dyn_j,
            )
            logger.debug(
                "[samples]: [single]: [final]: lambda_f_j (shape=%s):\n%s\n", final_lambda_f_j.shape, final_lambda_f_j
            )
            logger.debug(
                "[samples]: [single]: [final]: lambda_tau_j (shape=%s):\n%s\n",
                final_lambda_tau_j.shape,
                final_lambda_tau_j,
            )

        # Tile the collected states for comparison against the multi-instance simulator
        multi_init_q_i = np.tile(initial_q_i, (num_worlds, 1))
        multi_init_u_i = np.tile(initial_u_i, (num_worlds, 1))
        multi_init_q_j = np.tile(initial_q_j, (num_worlds, 1)).reshape(-1)
        multi_init_dq_j = np.tile(initial_dq_j, (num_worlds, 1)).reshape(-1)
        multi_final_q_i = np.tile(final_q_i, (num_worlds, 1))
        multi_final_u_i = np.tile(final_u_i, (num_worlds, 1))
        multi_final_q_j = np.tile(final_q_j, (num_worlds, 1)).reshape(-1)
        multi_final_dq_j = np.tile(final_dq_j, (num_worlds, 1)).reshape(-1)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[samples]: [multi] [init]: q_i (shape=%s):\n%s\n", multi_init_q_i.shape, multi_init_q_i)
            logger.debug("[samples]: [multi] [init]: u_i (shape=%s):\n%s\n", multi_init_u_i.shape, multi_init_u_i)
            logger.debug("[samples]: [multi] [init]: q_j (shape=%s):\n%s\n", multi_init_q_j.shape, multi_init_q_j)
            logger.debug("[samples]: [multi] [init]: dq_j (shape=%s):\n%s\n", multi_init_dq_j.shape, multi_init_dq_j)
            logger.debug("[samples]: [multi] [final]: q_i (shape=%s):\n%s\n", multi_final_q_i.shape, multi_final_q_i)
            logger.debug("[samples]: [multi] [final]: u_i (shape=%s):\n%s\n", multi_final_u_i.shape, multi_final_u_i)
            logger.debug("[samples]: [multi] [final]: q_j (shape=%s):\n%s\n", multi_final_q_j.shape, multi_final_q_j)
            logger.debug("[samples]: [multi] [final]: dq_j (shape=%s):\n%s\n", multi_final_dq_j.shape, multi_final_dq_j)

        # Create a multi-instance system by replicating the single-instance builder
        multi_builder = newton.ModelBuilder()
        multi_builder.replicate(builder=build_boxes_fourbar(ground=False), copy_count=num_worlds)
        if logger.isEnabledFor(logging.DEBUG):
            for i, (q_i_0, u_i_0) in enumerate(zip(multi_builder.body_q, multi_builder.body_qd, strict=True)):
                logger.debug("[multi]: [builder]: body %s: bid: %s", i, i)
                logger.debug("[multi]: [builder]: body %s: q_i: %s", i, q_i_0)
                logger.debug("[multi]: [builder]: body %s: u_i: %s", i, u_i_0)

        # Create a model and states from the builder
        multi_model = ModelKamino.from_newton(multi_builder.finalize(device=self.default_device))
        multi_state_p = multi_model.state()
        multi_state_n = multi_model.state()
        multi_control = multi_model.control()

        # Create a contacts container for the multi-instance system
        multi_contacts = ContactsKamino(capacity=[64] * multi_model.size.num_worlds, device=multi_model.device)

        # Create simulator and check if the initial state is consistent with the contents of the builder
        multi_solver = SolverKaminoImpl(model=multi_model, contacts=multi_contacts)
        self.assertEqual(multi_model.size.sum_of_num_bodies, single_model.size.sum_of_num_bodies * num_worlds)
        self.assertEqual(multi_model.size.sum_of_num_joints, single_model.size.sum_of_num_joints * num_worlds)
        for i, (q_i_0, u_i_0) in enumerate(zip(multi_builder.body_q, multi_builder.body_qd, strict=True)):
            np.testing.assert_allclose(multi_model.bodies.q_i_0.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_model.bodies.u_i_0.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_p.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_p.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_n.q_i.numpy()[i], q_i_0, rtol=rtol, atol=atol)
            np.testing.assert_allclose(multi_state_n.u_i.numpy()[i], u_i_0, rtol=rtol, atol=atol)

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[multi]: [init]: sim.model.size:\n%s\n\n", multi_model.size)
            logger.debug("[multi]: [init]: sim.model.state_previous.q_i:\n%s\n\n", multi_state_p.q_i)
            logger.debug("[multi]: [init]: sim.model.state_previous.u_i:\n%s\n\n", multi_state_p.u_i)
            logger.debug("[multi]: [init]: sim.model.state_previous.q_j:\n%s\n\n", multi_state_p.q_j)
            logger.debug("[multi]: [init]: sim.model.state_previous.dq_j:\n%s\n\n", multi_state_p.dq_j)
            logger.debug("[multi]: [init]: sim.model.state.q_i:\n%s\n\n", multi_state_n.q_i)
            logger.debug("[multi]: [init]: sim.model.state.u_i:\n%s\n\n", multi_state_n.u_i)
            logger.debug("[multi]: [init]: sim.model.state.q_j:\n%s\n\n", multi_state_n.q_j)
            logger.debug("[multi]: [init]: sim.model.state.dq_j:\n%s\n\n", multi_state_n.dq_j)
            logger.debug("[multi]: [init]: sim.model.control.tau_j:\n%s\n\n", multi_control.tau_j)

        # Check if the multi-instance simulator has initial states matching the tiled samples
        np.testing.assert_allclose(multi_state_p.q_i.numpy(), multi_init_q_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_p.u_i.numpy(), multi_init_u_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.q_i.numpy(), multi_init_q_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.u_i.numpy(), multi_init_u_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_p.q_j.numpy(), multi_init_q_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_p.dq_j.numpy(), multi_init_dq_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.q_j.numpy(), multi_init_q_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.dq_j.numpy(), multi_init_dq_j, rtol=rtol, atol=atol)

        # Set a simple control callback that applies control inputs
        # NOTE: We use this to disturb the system from its initial state
        multi_solver.set_pre_step_callback(test_prestep_callback)

        # Step the multi-instance simulator for the same number of steps
        logger.debug("[multi]: Executing %s multi-world steps", num_steps)
        start_time = time.time()
        for step in range(num_steps):
            # Execute a single simulation step
            multi_solver.step(multi_state_p, multi_state_n, multi_control, contacts=multi_contacts, dt=0.001)
            if self.verbose or self.progress:
                wp.synchronize()
                print_progress_bar(step + 1, num_steps, start_time, prefix="Progress", suffix="")

        # Optional verbose output
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[multi]: [final]: multi_state_n.q_i:\n%s\n\n", multi_state_n.q_i)
            logger.debug("[multi]: [final]: multi_state_n.u_i:\n%s\n\n", multi_state_n.u_i)
            logger.debug("[multi]: [final]: multi_state_n.q_j:\n%s\n\n", multi_state_n.q_j)
            logger.debug("[multi]: [final]: multi_state_n.dq_j:\n%s\n\n", multi_state_n.dq_j)

        # Check that the next states match the collected samples
        np.testing.assert_allclose(multi_state_n.q_i.numpy(), multi_final_q_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.u_i.numpy(), multi_final_u_i, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.q_j.numpy(), multi_final_q_j, rtol=rtol, atol=atol)
        np.testing.assert_allclose(multi_state_n.dq_j.numpy(), multi_final_dq_j, rtol=rtol, atol=atol)


class TestSolverKaminoAngularVelocityDamping(NewtonTestCase):
    """Angular velocity damping scales body spin in every integrator."""

    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)
        setup_test_output(self)

    def test_angular_velocity_damping_scales_spin_each_step(self):
        """Verify torque-free spin of an isotropic body decays by ``max(1 - damping * dt, 0)`` per step."""
        # At damping 0.5 each step changes the spin by 0.5%, far above the tolerance; a second step checks that
        # damping repeats. At damping 150, ``damping * dt = 1.5``, so an unclamped factor would reverse the spin.
        omega0, dt, num_steps = 5.0, 0.01, 2
        for integrator, damping in (("euler", 0.5), ("moreau", 0.5), ("euler", 150.0)):
            with self.subTest(integrator=integrator, damping=damping):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
                SolverKamino.register_custom_attributes(builder)
                body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 10.0)), mass=1.0)
                builder.add_shape_sphere(body, radius=0.1)
                builder.add_ground_plane()
                model = builder.finalize(device=self.default_device)
                config = SolverKamino.Config(integrator=integrator, angular_velocity_damping=damping)
                # Moreau-Jean requires a solver-owned pipeline to detect contacts at the mid-point.
                pipeline = newton.CollisionPipeline(model) if integrator == "moreau" else None
                solver = SolverKamino(model, config=config, collision_pipeline=pipeline)

                state_0, state_1, control = model.state(), model.state(), model.control()
                state_0.body_qd.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, omega0]], dtype=np.float32))
                for _ in range(num_steps):
                    solver.step(state_0, state_1, control, None, dt)
                    state_0, state_1 = state_1, state_0

                expected = omega0 * max(1.0 - damping * dt, 0.0) ** num_steps
                np.testing.assert_allclose(state_0.body_qd.numpy()[0, 3:], [0.0, 0.0, expected], rtol=1e-4, atol=1e-6)


class TestSolverKaminoMasslessBodies(NewtonTestCase):
    """Massless bodies are supported when fixed or prescribed and rejected otherwise."""

    def setUp(self):
        setup_test_output(self)

    def test_massless_body_welded_to_world_stays_at_rest(self):
        """Verify a massless body welded to the world stays at rest, along with its welded child.

        This is the ``world -> fixed -> base -> fixed -> link0`` topology produced by importing a
        fixed-base URDF whose root link carries no inertial properties.
        """
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        base_xform = wp.transform(wp.vec3(0.0, 0.0, BASE_HEIGHT), wp.quat_identity())
        base = builder.add_link(xform=base_xform, mass=0.0, label="base")
        link0 = builder.add_link(xform=base_xform, mass=2.0, inertia=UNIT_INERTIA, label="link0")
        joint_base = builder.add_joint_fixed(parent=-1, child=base, parent_xform=base_xform)
        joint_link0 = builder.add_joint_fixed(parent=base, child=link0)
        builder.add_articulation([joint_base, joint_link0])
        model = builder.finalize()

        inv_mass = model.body_inv_mass.numpy()
        self.assertEqual(inv_mass[base], 0.0)
        self.assertGreater(inv_mass[link0], 0.0)

        solver = SolverKamino(model)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

        # A spurious velocity on the massless base is unrecoverable, so it must be caught per step
        # rather than only at the end, where it would have grown far beyond the tolerance.
        for step in range(30):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, contacts=None, dt=SIM_DT)
            state_0, state_1 = state_1, state_0
            np.testing.assert_allclose(
                state_0.body_qd.numpy()[[base, link0]],
                0.0,
                atol=1.0e-5,
                err_msg=f"welded chain gained velocity at step {step}",
            )

        np.testing.assert_allclose(state_0.body_q.numpy()[[base, link0]][:, 2], BASE_HEIGHT, atol=1.0e-5)

    def test_massless_tip_behind_revolute_joint_is_rejected(self):
        """Verify a massless tip that is not welded to the world is rejected at construction.

        Kamino cannot simulate this model.

        The tip reaches the world only through a revolute joint, so it is free to move yet cannot be
        accelerated by every constraint reaction. Its missing response would propagate through the
        weld and prevent physically meaningful motion of the massive link carrying it, so the model
        must be rejected rather than simulated.
        """
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        link_xform = wp.transform(wp.vec3(0.0, 0.0, BASE_HEIGHT), wp.quat_identity())
        link0 = builder.add_link(xform=link_xform, mass=2.0, inertia=UNIT_INERTIA, label="link0")
        tip = builder.add_link(xform=link_xform, mass=0.0, label="tip")
        joint_link0 = builder.add_joint_revolute(parent=-1, child=link0, axis=newton.Axis.Y)
        joint_tip = builder.add_joint_fixed(parent=link0, child=tip)
        builder.add_articulation([joint_link0, joint_tip])
        model = builder.finalize()

        with self.assertRaises(ValueError) as ctx:
            SolverKamino(model)

        message = str(ctx.exception)
        self.assertIn("singular inertial properties", message)
        self.assertIn("'tip'", message)
        self.assertNotIn("'link0'", message)

    def test_partially_singular_tip_behind_revolute_joint_is_rejected(self):
        """Verify a partially singular tip is rejected at construction."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        link_xform = wp.transform(wp.vec3(0.0, 0.0, BASE_HEIGHT), wp.quat_identity())
        link0 = builder.add_link(xform=link_xform, mass=2.0, inertia=UNIT_INERTIA, label="link0")
        tip = builder.add_link(xform=link_xform, mass=2.0, inertia=UNIT_INERTIA, label="tip")
        joint_link0 = builder.add_joint_revolute(parent=-1, child=link0, axis=newton.Axis.Y)
        joint_tip = builder.add_joint_fixed(parent=link0, child=tip)
        builder.add_articulation([joint_link0, joint_tip])
        model = builder.finalize()

        inv_inertia = model.body_inv_inertia.numpy()
        inv_inertia[tip] = np.diag(np.array([0.0, 1.0, 1.0], dtype=np.float32))
        model.body_inv_inertia.assign(inv_inertia)

        with self.assertRaises(ValueError) as ctx:
            SolverKamino(model)

        message = str(ctx.exception)
        self.assertIn("singular inverse inertia", message)
        self.assertIn("'tip'", message)


###
# Test execution
###

if __name__ == "__main__":
    # Test setup
    newton.utils.setup_console_logging()
    setup_tests()

    # Run all tests
    unittest.main(verbosity=2)
