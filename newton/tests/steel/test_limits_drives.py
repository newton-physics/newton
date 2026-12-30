# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Joint limits, velocity limits, joint friction and joint drives of SolverSteel."""

import inspect
import itertools
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.core.types import MAXVAL
from newton._src.sim.enums import BodyFlags, JointType
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_JOINT_TARGET,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    ROW_SLOTS_ATOMIC,
    ROW_SLOTS_COUNT,
    ROW_SLOTS_WRITE,
    allocate_joint_velocity_limit_slots,
    allocate_physx_drive_slots,
    allocate_rigid_velocity_limit_slots,
    build_joint_limit_rows,
    prescale_joint_velocity_limits,
)
from newton._src.solvers.steel.solver_steel import _get_joint_limit_warp_kernel, _use_resident_mfgs_metadata
from newton.solvers import SolverBase, SolverSteel
from newton.solvers.experimental.coupled import SolverCoupled
from newton.tests.steel._fixtures import IGNORED_JOINT_LIMITS_WARNING, _build_four_bar, _trajectory, _tree
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)


def _built_rows(device, q: float, *, gap: float, lower: float = -1.0, upper: float = 1.0, scalar_builder=False):
    """Build the joint-limit rows of one single-DOF articulation and return ``(J, phi)``.

    ``scalar_builder`` selects the one-thread-per-articulation Warp builder of the CPU path
    instead of the one-warp-per-articulation CUDA builder.
    """
    max_constraints = 8
    world_slot_counter = wp.zeros((1,), dtype=wp.int32, device=device)
    J_group = wp.zeros((1, max_constraints, 1), dtype=wp.float32, device=device)
    world_phi = wp.zeros((1, max_constraints), dtype=wp.float32, device=device)
    index = wp.array([0], dtype=wp.int32, device=device)
    inputs = [
        index,
        index,
        index,
        index,
        wp.array([lower], dtype=wp.float32, device=device),
        wp.array([upper], dtype=wp.float32, device=device),
        wp.array([q], dtype=wp.float32, device=device),
        gap,
        max_constraints,
    ]
    outputs = [
        world_slot_counter,
        J_group,
        wp.zeros((1, max_constraints), dtype=wp.int32, device=device),
        wp.zeros((1, max_constraints), dtype=wp.int32, device=device),
        wp.zeros((1, max_constraints), dtype=wp.float32, device=device),
        world_phi,
        wp.zeros((1, max_constraints), dtype=wp.float32, device=device),
    ]
    if scalar_builder:
        wp.launch(
            build_joint_limit_rows,
            dim=1,
            inputs=[*inputs, 1],
            outputs=[*outputs, ROW_SLOTS_ATOMIC, wp.zeros(1, dtype=wp.int32, device=device)],
            device=device,
        )
    else:
        kernel = _get_joint_limit_warp_kernel(1, wp.get_device(device).arch, 1)
        wp.launch_tiled(
            kernel,
            dim=[1],
            inputs=[1, *inputs, None],
            outputs=[*outputs, ROW_SLOTS_ATOMIC, wp.zeros(1, dtype=wp.int32, device=device), None, None, None],
            block_dim=32,
            device=device,
        )
    count = int(world_slot_counter.numpy()[0])
    return J_group.numpy()[0, :count, 0].tolist(), world_phi.numpy()[0, :count].tolist()


def _make_layout_scene(device, *, enable_joint_velocity_limits=True, response="immediate", iterations=0, **options):
    """Build a scene that produces every row family: limits, velocity limits and contacts."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverSteel.register_custom_attributes(builder)
    builder.default_shape_cfg.density = 1000.0
    builder.default_shape_cfg.mu = 0.5
    builder.default_shape_cfg.margin = 0.0
    builder.default_shape_cfg.gap = 0.0

    link = builder.add_link()
    builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(-1.0, 0.0, 0.05), wp.quat_identity()),
        limit_lower=-0.1,
        limit_upper=0.1,
    )
    builder.add_articulation([joint])
    builder.joint_q[0] = 0.2

    free_body = builder.add_body(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.05), wp.quat_identity()),
        custom_attributes={
            "steel:rigid_body_max_linear_velocity": 1.0,
            "steel:rigid_body_max_angular_velocity": 1.0,
        },
    )
    builder.add_shape_box(free_body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_ground_plane()

    model = builder.finalize(device=device)
    velocity_limits = np.full(model.joint_dof_count, np.inf, dtype=np.float32)
    velocity_limits[0] = 0.25
    model.joint_velocity_limit.assign(velocity_limits)
    solver = SolverSteel(
        model,
        enable_joint_limits=True,
        enable_joint_velocity_limits=enable_joint_velocity_limits,
        velocity_limit_activation_fraction=0.5,
        articulation_constraint_max=64,
        free_body_constraint_max=64,
        iterations=iterations,
        articulated_contact_response=response,
        **options,
    )
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0] = 0.5
    free_dof = int(model.joint_qd_start.numpy()[1])
    joint_qd[free_dof] = 1.5
    joint_qd[free_dof + 3] = 1.5
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    return model, solver, state_0, state_1, pipeline


def _make_layout_run(device, *, enable_joint_velocity_limits=True):
    """Build the layout scene and its rows for one step."""
    model, solver, state_0, state_1, pipeline = _make_layout_scene(
        device, enable_joint_velocity_limits=enable_joint_velocity_limits
    )
    contacts = pipeline.contacts()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, model.control(), contacts, 1.0 / 60.0)
    return solver


def test_combined_row_families_follow_the_documented_layout(test, device):
    """Lay out dense rows as limits, velocity limits, contacts; free-body rows as contacts, velocity limits."""
    solver = _make_layout_run(device)
    dense_count = int(solver._constraint_count.numpy()[0])
    dense_types = solver._row_type.numpy()[0, :dense_count]
    limit_rows = np.flatnonzero(dense_types == PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
    velocity_limit_rows = np.flatnonzero(dense_types == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)
    contact_rows = np.flatnonzero(
        (dense_types == PGS_CONSTRAINT_TYPE_CONTACT) | (dense_types == PGS_CONSTRAINT_TYPE_FRICTION)
    )
    test.assertGreater(limit_rows.size, 0)
    test.assertGreater(velocity_limit_rows.size, 0)
    test.assertGreater(contact_rows.size, 0)
    test.assertLess(limit_rows.max(), velocity_limit_rows.min())
    test.assertLess(velocity_limit_rows.max(), contact_rows.min())

    mf_count = int(solver._mf_constraint_count.numpy()[0])
    mf_types = solver._mf_row_type.numpy()[0, :mf_count]
    mf_contact_end = int(solver._mf_contact_rows_end.numpy()[0])
    mf_contacts = np.flatnonzero((mf_types == PGS_CONSTRAINT_TYPE_CONTACT) | (mf_types == PGS_CONSTRAINT_TYPE_FRICTION))
    mf_velocity_limits = np.flatnonzero(mf_types == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)
    test.assertGreater(mf_contacts.size, 0)
    test.assertGreater(mf_velocity_limits.size, 0)
    test.assertTrue(np.all(mf_contacts < mf_contact_end))
    test.assertTrue(np.all(mf_velocity_limits >= mf_contact_end))


def test_dense_row_families_respect_phase_bounds(test, device):
    """Without joint velocity limits, lay out dense rows as limits, contacts; free-body rows as contacts, velocity limits."""
    solver = _make_layout_run(device, enable_joint_velocity_limits=False)
    dense_count = int(solver._constraint_count.numpy()[0])
    dense_types = solver._row_type.numpy()[0, :dense_count]
    limit_rows = np.flatnonzero(dense_types == PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
    contact_rows = np.flatnonzero(
        (dense_types == PGS_CONSTRAINT_TYPE_CONTACT) | (dense_types == PGS_CONSTRAINT_TYPE_FRICTION)
    )
    test.assertGreater(limit_rows.size, 0)
    test.assertGreater(contact_rows.size, 0)
    test.assertEqual(int(np.sum(dense_types == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)), 0)
    test.assertLess(limit_rows.max(), contact_rows.min())

    mf_count = int(solver._mf_constraint_count.numpy()[0])
    mf_types = solver._mf_row_type.numpy()[0, :mf_count]
    mf_contact_end = int(solver._mf_contact_rows_end.numpy()[0])
    mf_contacts = np.flatnonzero((mf_types == PGS_CONSTRAINT_TYPE_CONTACT) | (mf_types == PGS_CONSTRAINT_TYPE_FRICTION))
    mf_velocity_limits = np.flatnonzero(mf_types == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)
    test.assertGreater(mf_contacts.size, 0)
    test.assertGreater(mf_velocity_limits.size, 0)
    test.assertTrue(np.all(mf_contacts < mf_contact_end))
    test.assertTrue(np.all(mf_velocity_limits >= mf_contact_end))


def test_velocity_limit_rows_require_the_option(test, device):
    """Build no joint velocity-limit rows unless velocity limits are enabled."""
    solver = _make_layout_run(device, enable_joint_velocity_limits=False)
    dense_count = int(solver._constraint_count.numpy()[0])
    dense_types = solver._row_type.numpy()[0, :dense_count]
    test.assertEqual(int(np.sum(dense_types == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)), 0)
    test.assertGreater(int(np.sum(dense_types == PGS_CONSTRAINT_TYPE_JOINT_LIMIT)), 0)


def test_finite_gap_builds_only_near_limit_rows(test, device, scalar_builder=False):
    """Create a limit row only within the activation gap of that limit."""
    test.assertEqual(_built_rows(device, 0.0, gap=0.2, scalar_builder=scalar_builder), ([], []))
    jacobian, phi = _built_rows(device, -0.85, gap=0.2, scalar_builder=scalar_builder)
    test.assertEqual(jacobian, [1.0])
    test.assertAlmostEqual(phi[0], 0.15, places=6)
    jacobian, phi = _built_rows(device, 0.85, gap=0.2, scalar_builder=scalar_builder)
    test.assertEqual(jacobian, [-1.0])
    test.assertAlmostEqual(phi[0], 0.15, places=6)


def test_finite_gap_does_not_activate_unlimited_sentinel_limits(test, device, scalar_builder=False):
    """Treat the builder's unlimited sentinel as no limit."""
    test.assertEqual(
        _built_rows(device, 0.0, gap=0.2, lower=-MAXVAL, upper=MAXVAL, scalar_builder=scalar_builder), ([], [])
    )


def test_infinite_gap_allocates_every_finite_limit(test, device, scalar_builder=False):
    """Create both rows of every finite limit with the default infinite gap."""
    jacobian, phi = _built_rows(device, 0.0, gap=float("inf"), scalar_builder=scalar_builder)
    test.assertEqual(jacobian, [1.0, -1.0])
    test.assertEqual(phi, [1.0, 1.0])


def _driven_limited_joint_position(device, **solver_kwargs) -> float:
    """Drive a revolute joint limited to ``[-0.3, 0.3]`` toward 1 rad and return its final position."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    joint = builder.add_joint_revolute(
        -1, link, axis=newton.Axis.Z, limit_lower=-0.3, limit_upper=0.3, target_ke=500.0, target_kd=10.0
    )
    builder.add_articulation([joint])
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=8, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    control.joint_target_q.fill_(1.0)
    for _ in range(240):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    return float(state_0.joint_q.numpy()[0])


def test_limit_holds_a_driven_joint(test, device):
    """Hold a joint driven past its upper limit at the limit when joint limits are enabled."""
    position = _driven_limited_joint_position(device, enable_joint_limits=True)
    test.assertAlmostEqual(position, 0.3, delta=2.0e-3)


def test_disabled_joint_limits_are_not_enforced(test, device):
    """Leave finite joint limits unenforced by default, so the drive reaches its target."""
    with test.assertWarnsRegex(newton.NewtonWarning, IGNORED_JOINT_LIMITS_WARNING):
        test.assertAlmostEqual(_driven_limited_joint_position(device), 1.0, delta=2.0e-3)
    position = _driven_limited_joint_position(device, enable_joint_limits=False)
    test.assertAlmostEqual(position, 1.0, delta=2.0e-3)


def test_disabled_finite_joint_limits_warn_at_construction(test, device):
    """Warn once per default construction, counting each tree DOF with a finite bound; explicit options are silent."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent, joints = -1, []
    for kind, lower, upper in (
        ("revolute", -0.5, 0.5),
        ("revolute", -MAXVAL, 0.5),
        ("revolute", -MAXVAL, MAXVAL),
        ("revolute", -float("inf"), float("inf")),
        ("prismatic", 0.0, 0.04),
    ):
        link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
        add = builder.add_joint_revolute if kind == "revolute" else builder.add_joint_prismatic
        joints.append(add(parent, link, axis=newton.Axis.Z, limit_lower=lower, limit_upper=upper))
        parent = link
    link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    joints.append(
        builder.add_joint_d6(
            parent,
            link,
            angular_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, limit_lower=-1.0, limit_upper=1.0),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
            ],
        )
    )
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    test.assertEqual(model.joint_dof_count, 7)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = SolverSteel(model)
    ignored = [w for w in caught if IGNORED_JOINT_LIMITS_WARNING in str(w.message)]
    test.assertEqual(len(ignored), 1, [str(w.message) for w in caught])
    test.assertIs(ignored[0].category, newton.NewtonWarning)
    test.assertIn("of 4 joint DOF(s)", str(ignored[0].message))
    test.assertIn("enable_joint_limits=True", str(ignored[0].message))
    test.assertIn("enable_joint_limits=False", str(ignored[0].message))
    test.assertEqual(ignored[0].filename, __file__)
    test.assertIs(solver.enable_joint_limits, False)

    for options in ({"enable_joint_limits": False}, {"enable_joint_limits": True}):
        with test.subTest(**options), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            solver = SolverSteel(model, **options)
        test.assertFalse([w for w in caught if IGNORED_JOINT_LIMITS_WARNING in str(w.message)])
        test.assertIs(solver.enable_joint_limits, options["enable_joint_limits"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SolverSteel(_build_default_limit_chain(device, 3))
    test.assertFalse([w for w in caught if IGNORED_JOINT_LIMITS_WARNING in str(w.message)])


def test_ignored_limits_warning_skips_kinematic_dofs(test, device):
    """Leave the DOFs of kinematic bodies out of the ignored-limits warning."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    free = builder.add_joint_free(root)
    hinge = builder.add_joint_revolute(root, child, axis=newton.Axis.Z, limit_lower=-0.1, limit_upper=0.1)
    builder.add_articulation([free, hinge])
    kinematic = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), is_kinematic=True)
    pin = builder.add_joint_revolute(-1, kinematic, axis=newton.Axis.Z, limit_lower=-0.1, limit_upper=0.1)
    builder.add_articulation([pin])
    model = builder.finalize(device=device)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SolverSteel(model)
    ignored = [str(w.message) for w in caught if IGNORED_JOINT_LIMITS_WARNING in str(w.message)]
    test.assertEqual(len(ignored), 1, ignored)
    test.assertIn("of 1 joint DOF(s)", ignored[0])


def _build_default_limit_chain(device, count: int):
    """Build ``count`` independent revolute links with the builder's default (+/-1e10) limits."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for _ in range(count):
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        joints.append(builder.add_joint_revolute(-1, link, axis=newton.Axis.Z))
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def test_default_finite_limits_keep_rows_and_warn_at_capacity(test, device):
    """Keep the rows of the builder's large finite default limits and warn when they exceed the capacity."""
    for count, expect_warning in ((16, False), (17, True)):
        with test.subTest(dofs=count):
            model = _build_default_limit_chain(device, count)
            test.assertEqual(float(model.joint_limit_upper.numpy()[0]), MAXVAL)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                solver = SolverSteel(
                    model, enable_joint_limits=True, articulation_constraint_max=32, warn_constraint_overflow=False
                )
            messages = [str(w.message) for w in caught if "joint position limits" in str(w.message)]
            test.assertEqual(len(messages), int(expect_warning), messages)
            if expect_warning:
                test.assertIn("at least 34 dense rows", messages[0])
                test.assertIn("articulation_constraint_max=32", messages[0])
            solver.step(model.state(), model.state(), model.control(), None, 0.01)
            # Large finite bounds are not reclassified as unlimited: two rows per DOF, up to
            # the capacity.
            test.assertEqual(int(solver._constraint_count.numpy()[0]), min(2 * count, 32))
            test.assertEqual(bool(solver.constraint_overflow.numpy()[0]), expect_warning)

    model = _build_default_limit_chain(device, 17)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SolverSteel(model, enable_joint_limits=True, articulation_constraint_max=34)
        gap_solver = SolverSteel(model, enable_joint_limits=True, joint_limit_activation_gap=0.5)
    test.assertFalse([w for w in caught if "joint position limits" in str(w.message)])
    gap_solver.step(model.state(), model.state(), model.control(), None, 0.01)
    test.assertEqual(int(gap_solver._constraint_count.numpy()[0]), 0)
    test.assertFalse(bool(gap_solver.constraint_overflow.numpy()[0]))


def test_disabled_joint_limits_build_no_rows(test, device, **mode_kwargs):
    """Build no limit rows and use no capacity for finite limits when joint limits are disabled."""
    model = _build_default_limit_chain(device, 17)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solvers = (
            SolverSteel(model, **mode_kwargs),
            SolverSteel(model, enable_joint_limits=False, **mode_kwargs),
        )
    # The 34 rows of the +/-1e10 defaults would exceed the default capacity of 32 if limits were enabled.
    test.assertFalse([w for w in caught if "joint position limits" in str(w.message)])
    test.assertEqual(len([w for w in caught if IGNORED_JOINT_LIMITS_WARNING in str(w.message)]), 0)
    for solver in solvers:
        test.assertFalse(solver.enable_joint_limits)
        solver.step(model.state(), model.state(), model.control(), None, 0.01)
        test.assertEqual(int(solver._constraint_count.numpy()[0]), 0)
        test.assertFalse(bool(solver.constraint_overflow.numpy()[0]))

    # A joint outside its limit gets no row either, whatever the activation gap.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    joint = builder.add_joint_revolute(-1, link, axis=newton.Axis.Z, limit_lower=-0.1, limit_upper=0.1)
    builder.add_articulation([joint])
    builder.joint_q[0] = 0.2
    model = builder.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=False, joint_limit_activation_gap=0.5, **mode_kwargs)
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, 0.01)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 0)
    test.assertAlmostEqual(float(state_1.joint_q.numpy()[0]), 0.2, places=6)


def _run_layout_trajectory(device, solve_mode, iterations):
    """Step the propagation layout scene four times; record each step's row families, impulses and joint state."""
    model, solver, state_0, state_1, pipeline = _make_layout_scene(
        device, response="propagation", solve_mode=solve_mode, iterations=iterations
    )
    contacts = pipeline.contacts()
    control = model.control()
    samples = []
    for _ in range(4):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        dense_count = int(solver._constraint_count.numpy()[0])
        mf_count = int(solver._mf_constraint_count.numpy()[0])
        propagation_count = int(solver._propagation_constraint_count.numpy()[0])
        samples.append(
            {
                "dense_count": dense_count,
                "row_type": solver._row_type.numpy()[0, :dense_count].copy(),
                "impulses": solver._impulses.numpy()[0, :dense_count].copy(),
                "mf_row_type": solver._mf_row_type.numpy()[0, :mf_count].copy(),
                "mf_impulses": solver._mf_impulses.numpy()[0, :mf_count].copy(),
                "propagation_count": propagation_count,
                "propagation_impulses": solver._propagation_impulses.numpy()[0, :propagation_count].copy(),
                "joint_q": state_1.joint_q.numpy().copy(),
                "joint_qd": state_1.joint_qd.numpy().copy(),
            }
        )
        state_0, state_1 = state_1, state_0
    return samples


def test_propagation_solves_every_row_family(test, device):
    """Solve every row family in the propagation schedule and route every contact to propagation rows.

    Each propagation iteration solves the dense joint-limit rows, the contact rows, the
    propagation rows and their tree propagation, then the velocity-limit rows. The scene's
    articulated link sits on its limit against the ground and its free body has velocity limits.
    """
    for solve_mode in ("serial", "colored"):
        for iterations in (1, 8):
            with test.subTest(solve_mode=solve_mode, iterations=iterations):
                samples = _run_layout_trajectory(device, solve_mode, iterations)
                for step, sample in enumerate(samples):
                    types = sample["row_type"]
                    # Dense rows hold only the joint rows; every contact touching the link is a propagation row.
                    test.assertGreater(int(np.sum(types == PGS_CONSTRAINT_TYPE_JOINT_LIMIT)), 0, f"step {step}")
                    test.assertTrue(
                        np.all(
                            (types == PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
                            | (types == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)
                        )
                    )
                    test.assertGreater(sample["propagation_count"], 0)
                    test.assertGreater(
                        int(np.sum(sample["mf_row_type"] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)), 0
                    )
                    # The free body's contacts are propagation rows too.
                    test.assertEqual(int(np.sum(sample["mf_row_type"] == PGS_CONSTRAINT_TYPE_CONTACT)), 0)
                limit_rows = np.flatnonzero(samples[0]["row_type"] == PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
                test.assertGreater(float(np.max(np.abs(samples[0]["impulses"][limit_rows]))), 0.0)
                # The propagation and velocity-limit solves apply impulses too.
                test.assertGreater(max(float(np.max(np.abs(s["propagation_impulses"]))) for s in samples), 0.0)
                velocity_limit_impulses = [
                    s["mf_impulses"][s["mf_row_type"] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT] for s in samples
                ]
                test.assertGreater(max(float(np.max(np.abs(i))) for i in velocity_limit_impulses), 0.0)


class TestSteelJointLimitActivationGap(unittest.TestCase):
    pass


devices = get_cuda_test_devices()


for _name, _func in (
    (
        "test_combined_row_families_follow_the_documented_layout",
        test_combined_row_families_follow_the_documented_layout,
    ),
    ("test_velocity_limit_rows_require_the_option", test_velocity_limit_rows_require_the_option),
    ("test_finite_gap_builds_only_near_limit_rows", test_finite_gap_builds_only_near_limit_rows),
    (
        "test_finite_gap_does_not_activate_unlimited_sentinel_limits",
        test_finite_gap_does_not_activate_unlimited_sentinel_limits,
    ),
    ("test_infinite_gap_allocates_every_finite_limit", test_infinite_gap_allocates_every_finite_limit),
    (
        "test_default_finite_limits_keep_rows_and_warn_at_capacity",
        test_default_finite_limits_keep_rows_and_warn_at_capacity,
    ),
    ("test_propagation_solves_every_row_family", test_propagation_solves_every_row_family),
):
    add_function_test(TestSteelJointLimitActivationGap, _name, _func, devices=devices)


all_devices = get_test_devices()


add_function_test(
    TestSteelJointLimitActivationGap,
    "test_dense_row_families_respect_phase_bounds",
    test_dense_row_families_respect_phase_bounds,
    devices=all_devices,
)


for _name, _func in (
    ("test_limit_holds_a_driven_joint", test_limit_holds_a_driven_joint),
    ("test_disabled_joint_limits_are_not_enforced", test_disabled_joint_limits_are_not_enforced),
    ("test_disabled_joint_limits_build_no_rows", test_disabled_joint_limits_build_no_rows),
    ("test_disabled_finite_joint_limits_warn_at_construction", test_disabled_finite_joint_limits_warn_at_construction),
    ("test_ignored_limits_warning_skips_kinematic_dofs", test_ignored_limits_warning_skips_kinematic_dofs),
):
    add_function_test(TestSteelJointLimitActivationGap, _name, _func, devices=all_devices)


for _name, _func in (
    ("test_finite_gap_builds_only_near_limit_rows", test_finite_gap_builds_only_near_limit_rows),
    (
        "test_finite_gap_does_not_activate_unlimited_sentinel_limits",
        test_finite_gap_does_not_activate_unlimited_sentinel_limits,
    ),
    ("test_infinite_gap_allocates_every_finite_limit", test_infinite_gap_allocates_every_finite_limit),
):
    add_function_test(
        TestSteelJointLimitActivationGap,
        f"{_name}_scalar_builder",
        _func,
        devices=all_devices,
        scalar_builder=True,
    )


def test_warp_builder_matches_reference_row_order_and_values(test, device, scalar_builder=False):
    """Emit active limit rows in DOF order with the lower row before the upper row of each DOF.

    ``scalar_builder`` checks the one-thread-per-articulation builder of the CPU path instead.
    """
    articulation_count = 257
    size = 6
    max_constraints = 2 * size
    dof_count = articulation_count * size
    gap = 0.25
    rng = np.random.default_rng(42)
    q = rng.uniform(-1.2, 1.2, dof_count).astype(np.float32)
    lower = np.full(dof_count, -1.0, dtype=np.float32)
    upper = np.full(dof_count, 1.0, dtype=np.float32)

    outputs = (
        wp.zeros(articulation_count, dtype=wp.int32, device=device),
        wp.zeros((articulation_count, max_constraints, size), dtype=wp.float32, device=device),
        wp.zeros((articulation_count, max_constraints), dtype=wp.int32, device=device),
        wp.zeros((articulation_count, max_constraints), dtype=wp.int32, device=device),
        wp.zeros((articulation_count, max_constraints), dtype=wp.float32, device=device),
        wp.zeros((articulation_count, max_constraints), dtype=wp.float32, device=device),
        wp.zeros((articulation_count, max_constraints), dtype=wp.float32, device=device),
    )
    inputs = [
        wp.array(np.arange(articulation_count) * size, dtype=wp.int32, device=device),
        wp.array(np.arange(articulation_count), dtype=wp.int32, device=device),
        wp.array(np.arange(articulation_count), dtype=wp.int32, device=device),
        wp.array(np.arange(dof_count), dtype=wp.int32, device=device),
        wp.array(lower, dtype=wp.float32, device=device),
        wp.array(upper, dtype=wp.float32, device=device),
        wp.array(q, dtype=wp.float32, device=device),
        gap,
        max_constraints,
    ]
    if scalar_builder:
        wp.launch(
            build_joint_limit_rows,
            dim=articulation_count,
            inputs=[*inputs, size],
            outputs=[*outputs, ROW_SLOTS_ATOMIC, wp.zeros(1, dtype=wp.int32, device=device)],
            device=device,
        )
    else:
        warps_per_block = 4
        kernel = _get_joint_limit_warp_kernel(size, wp.get_device(device).arch, warps_per_block)
        wp.launch_tiled(
            kernel,
            dim=[(articulation_count + warps_per_block - 1) // warps_per_block],
            inputs=[articulation_count, *inputs, None],
            outputs=[*outputs, ROW_SLOTS_ATOMIC, wp.zeros(1, dtype=wp.int32, device=device), None, None, None],
            block_dim=32 * warps_per_block,
            device=device,
        )
    counter, J_group, row_type, row_parent, row_mu, phi, target = (array.numpy() for array in outputs)

    for art in range(articulation_count):
        expected_J = np.zeros((max_constraints, size), dtype=np.float32)
        expected_phi = []
        for local in range(size):
            dof = art * size + local
            for sign, value, active in (
                (1.0, q[dof] - lower[dof], q[dof] <= lower[dof] + gap),
                (-1.0, upper[dof] - q[dof], q[dof] >= upper[dof] - gap),
            ):
                if active:
                    expected_J[len(expected_phi), local] = sign
                    expected_phi.append(value)
        count = len(expected_phi)
        test.assertEqual(int(counter[art]), count)
        np.testing.assert_array_equal(J_group[art], expected_J)
        np.testing.assert_array_equal(row_type[art, :count], PGS_CONSTRAINT_TYPE_JOINT_LIMIT)
        np.testing.assert_array_equal(row_parent[art, :count], -1)
        np.testing.assert_array_equal(row_mu[art, :count], 0.0)
        np.testing.assert_array_equal(target[art, :count], 0.0)
        np.testing.assert_allclose(phi[art, :count], np.asarray(expected_phi, dtype=np.float32), rtol=0.0, atol=1.0e-7)


class TestSteelJointLimitWarp(unittest.TestCase):
    pass


add_function_test(
    TestSteelJointLimitWarp,
    "test_warp_builder_matches_reference_row_order_and_values",
    test_warp_builder_matches_reference_row_order_and_values,
    devices=get_cuda_test_devices(),
)


add_function_test(
    TestSteelJointLimitWarp,
    "test_scalar_builder_matches_reference_row_order_and_values",
    test_warp_builder_matches_reference_row_order_and_values,
    devices=get_test_devices(),
    scalar_builder=True,
)


QDOT_MAX = 0.5


# Slack on the limit for an under-converged sweep; the final pass leaves the DOF at the limit.
LIMIT_TOL = 1.05


def _allocated_joint_velocity_slots(device, qd: float, *, fraction: float, qdot_max: float = 1.0):
    velocity_limit_slot = wp.full((2,), -1, dtype=wp.int32, device=device)
    velocity_limit_sign = wp.zeros((2,), dtype=wp.float32, device=device)
    world_slot_counter = wp.zeros((1,), dtype=wp.int32, device=device)
    wp.launch(
        allocate_joint_velocity_limit_slots,
        dim=1,
        inputs=[
            wp.array([0, 1], dtype=wp.int32, device=device),
            wp.array([1], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([1], dtype=wp.int32, device=device),
            wp.array([int(JointType.REVOLUTE)], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([[0, 1]], dtype=wp.int32, device=device),
            wp.array([qdot_max], dtype=wp.float32, device=device),
            wp.array([qd], dtype=wp.float32, device=device),
            fraction,
            wp.array([-1], dtype=wp.int32, device=device),
            0,
            wp.array([0], dtype=wp.int32, device=device),
            8,
            wp.ones(1, dtype=wp.int32, device=device),
        ],
        outputs=[
            velocity_limit_slot,
            velocity_limit_sign,
            world_slot_counter,
            ROW_SLOTS_ATOMIC,
            wp.zeros(1, dtype=wp.int32, device=device),
        ],
        device=device,
    )
    return (
        velocity_limit_slot.numpy().tolist(),
        velocity_limit_sign.numpy().tolist(),
        int(world_slot_counter.numpy()[0]),
    )


def _allocated_rigid_velocity_slots(device, qd6, *, fraction: float, lin_limit: float = 1.0, ang_limit: float = 1.0):
    rigid_velocity_limit_slot = wp.full((12,), -1, dtype=wp.int32, device=device)
    rigid_velocity_limit_sign = wp.zeros((12,), dtype=wp.float32, device=device)
    mf_slot_counter = wp.zeros((1,), dtype=wp.int32, device=device)
    wp.launch(
        allocate_rigid_velocity_limit_slots,
        dim=1,
        inputs=[
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array([1], dtype=wp.int32, device=device),
            wp.array([int(BodyFlags.DYNAMIC)], dtype=wp.int32, device=device),
            wp.array([lin_limit], dtype=wp.float32, device=device),
            wp.array([ang_limit], dtype=wp.float32, device=device),
            wp.array([0], dtype=wp.int32, device=device),
            wp.array(list(qd6), dtype=wp.float32, device=device),
            wp.array([wp.quat_identity()], dtype=wp.quat, device=device),
            fraction,
            64,
            wp.ones(1, dtype=wp.int32, device=device),
        ],
        outputs=[
            rigid_velocity_limit_slot,
            rigid_velocity_limit_sign,
            mf_slot_counter,
            ROW_SLOTS_ATOMIC,
            wp.zeros(1, dtype=wp.int32, device=device),
        ],
        device=device,
    )
    return (
        rigid_velocity_limit_slot.numpy().tolist(),
        rigid_velocity_limit_sign.numpy().tolist(),
        int(mf_slot_counter.numpy()[0]),
    )


def _build_arm_and_box_model(device) -> newton.Model:
    """A driven revolute arm plus a heavy free box overlapping its tip, without gravity or friction."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.density = 1000.0
    builder.default_shape_cfg.mu = 0.0
    builder.default_shape_cfg.margin = 0.0
    builder.default_shape_cfg.gap = 0.0

    # Arm spanning x in [0, 0.8] at z = 0.5, hinged at its left end about y.
    arm = builder.add_link()
    builder.add_shape_box(arm, hx=0.4, hy=0.05, hz=0.02)
    j_arm = builder.add_joint_revolute(
        parent=-1,
        child=arm,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.4, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([j_arm])
    # Heavy box, bottom face slightly penetrating the arm top near the tip.
    box = builder.add_link(xform=wp.transform(wp.vec3(0.7, 0.0, 0.5695), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=box)])
    return builder.finalize(device=device)


def _max_arm_speed_over_impact(device, *, enable_joint_velocity_limits: bool) -> float:
    model = _build_arm_and_box_model(device)
    n = model.joint_dof_count
    target_ke = np.zeros(n, dtype=np.float32)
    target_kd = np.zeros(n, dtype=np.float32)
    vel_limit = np.full(n, np.inf, dtype=np.float32)
    target_ke[0] = 200.0
    target_kd[0] = 5.0
    vel_limit[0] = QDOT_MAX
    model.joint_target_ke.assign(target_ke)
    model.joint_target_kd.assign(target_kd)
    model.joint_velocity_limit.assign(vel_limit)
    # Deliberately under-converged: the velocity limit must still have the last word.
    solver = SolverSteel(
        model,
        enable_joint_velocity_limits=enable_joint_velocity_limits,
        iterations=8,
        articulation_constraint_max=32,
        free_body_constraint_max=32,
    )
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[3] = -3.0  # box linear z: slam into the arm tip
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    max_arm_speed = 0.0
    for _ in range(20):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        max_arm_speed = max(max_arm_speed, float(abs(state_0.joint_qd.numpy()[0])))
    return max_arm_speed


def test_dedicated_rows_hold_limit_through_impact(test, device):
    """Hold a driven joint's velocity limit through an impact that would exceed it several times over."""
    unlimited = _max_arm_speed_over_impact(device, enable_joint_velocity_limits=False)
    limited = _max_arm_speed_over_impact(device, enable_joint_velocity_limits=True)
    test.assertGreater(unlimited, 2.0 * QDOT_MAX, "the impact must exceed the limit when it is not enforced")
    test.assertLessEqual(limited, QDOT_MAX * LIMIT_TOL)


def test_fraction_zero_allocates_every_joint_row(test, device):
    """Allocate both rows only for finitely limited DOFs when the activation fraction is zero."""
    for qd in (0.0, 0.5, -2.0):
        with test.subTest(qd=qd):
            slots, signs, count = _allocated_joint_velocity_slots(device, qd, fraction=0.0)
            test.assertEqual(slots, [0, 1])
            test.assertEqual(signs, [1.0, -1.0])
            test.assertEqual(count, 2)

    for limit in (np.inf, np.nan):
        with test.subTest(limit=limit):
            slots, signs, count = _allocated_joint_velocity_slots(device, 0.5, fraction=0.0, qdot_max=limit)
            test.assertEqual(slots, [-1, -1])
            test.assertEqual(signs, [0.0, 0.0])
            test.assertEqual(count, 0)


def test_fraction_gates_static_joint_dof_to_zero_rows(test, device):
    """Allocate no rows for a DOF below the activation fraction of its limit."""
    slots, signs, count = _allocated_joint_velocity_slots(device, 0.0, fraction=0.9)
    test.assertEqual(slots, [-1, -1])
    test.assertEqual(signs, [0.0, 0.0])
    test.assertEqual(count, 0)
    slots, signs, count = _allocated_joint_velocity_slots(device, 0.85, fraction=0.9)
    test.assertEqual(slots, [-1, -1])
    test.assertEqual(count, 0)


def test_joint_dof_past_threshold_allocates_rows_same_step(test, device):
    """Allocate the row pair in the same step a DOF crosses the activation fraction."""
    for qd in (0.95, -0.95, 1.5):
        with test.subTest(qd=qd):
            slots, signs, count = _allocated_joint_velocity_slots(device, qd, fraction=0.9)
            test.assertEqual(slots, [0, 1])
            test.assertEqual(signs, [1.0, -1.0])
            test.assertEqual(count, 2)


def test_fraction_zero_allocates_every_rigid_row(test, device):
    """Allocate all twelve free-body velocity-limit rows when the fraction is zero."""
    slots, signs, count = _allocated_rigid_velocity_slots(device, [0.0] * 6, fraction=0.0)
    test.assertEqual(slots, list(range(12)))
    test.assertEqual(signs, [1.0, -1.0] * 6)
    test.assertEqual(count, 12)


def test_fraction_gates_static_rigid_body_to_zero_rows(test, device):
    """Allocate no free-body rows for a body below the activation fraction."""
    slots, signs, count = _allocated_rigid_velocity_slots(device, [0.0] * 6, fraction=0.9)
    test.assertEqual(slots, [-1] * 12)
    test.assertEqual(signs, [0.0] * 12)
    test.assertEqual(count, 0)


def test_rigid_axis_past_threshold_allocates_rows_same_step(test, device):
    """Allocate only the row pair of the free-body axis past the activation fraction."""
    slots, signs, count = _allocated_rigid_velocity_slots(device, [0.0, 0.0, 0.95, 0.0, 0.0, 0.0], fraction=0.9)
    expected_slots = [-1] * 12
    expected_slots[4] = 0
    expected_slots[5] = 1
    expected_signs = [0.0] * 12
    expected_signs[4] = 1.0
    expected_signs[5] = -1.0
    test.assertEqual(slots, expected_slots)
    test.assertEqual(signs, expected_signs)
    test.assertEqual(count, 2)


def test_free_body_velocity_limits_hold(test, device):
    """Hold a free body's authored linear and angular speed limits."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    SolverSteel.register_custom_attributes(builder)
    body = builder.add_body(
        custom_attributes={
            "steel:rigid_body_max_linear_velocity": 0.5,
            "steel:rigid_body_max_angular_velocity": 1.0,
        }
    )
    builder.add_shape_box(body, hx=0.1, hy=0.2, hz=0.3)
    model = builder.finalize(device=device)
    solver = SolverSteel(model)
    state_0, state_1 = model.state(), model.state()
    qd = state_0.joint_qd.numpy()
    qd[3:6] = (5.0, 0.0, 0.0)
    state_0.joint_qd.assign(qd)
    for _ in range(60):
        solver.step(state_0, state_1, model.control(), None, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
    final = state_0.joint_qd.numpy()
    test.assertLessEqual(float(np.max(np.abs(final[0:3]))), 0.5 * LIMIT_TOL)
    test.assertLessEqual(float(np.max(np.abs(final[3:6]))), 1.0 * LIMIT_TOL)


def _free_boxes(device, limits, *, register=True):
    """Free boxes without gravity, one per ``(max linear, max angular)`` pair, all moving at 5 m/s and 5 rad/s."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    if register:
        SolverSteel.register_custom_attributes(builder)
    for i, (linear, angular) in enumerate(limits):
        attributes = {}
        if linear is not None:
            attributes = {
                "steel:rigid_body_max_linear_velocity": linear,
                "steel:rigid_body_max_angular_velocity": angular,
            }
        body = builder.add_body(
            xform=wp.transform(wp.vec3(float(i), 0.0, 1.0), wp.quat_identity()), custom_attributes=attributes
        )
        builder.add_shape_box(body, hx=0.1, hy=0.2, hz=0.3)
    return builder.finalize(device=device)


def _step_free_boxes(model, solver, steps):
    """Return the joint velocities after ``steps`` steps from 5 m/s along x and 5 rad/s about z."""
    state_0, state_1 = model.state(), model.state()
    qd = state_0.joint_qd.numpy().reshape(-1, 6)
    qd[:, 0] = 5.0
    qd[:, 5] = 5.0
    state_0.joint_qd.assign(qd.reshape(-1))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    for _ in range(steps):
        solver.step(state_0, state_1, model.control(), None, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
    return state_0.joint_q.numpy(), state_0.joint_qd.numpy().reshape(-1, 6)


def test_unbounded_rigid_velocity_limits_add_no_rows(test, device):
    """Registered limits left at their unbounded default add no rows and step like an unregistered model."""
    model = _free_boxes(device, [(None, None), (np.inf, np.inf)])
    solver = SolverSteel(model)
    test.assertFalse(solver._has_rigid_body_velocity_limits)
    test.assertIsNone(solver._rigid_velocity_limit_slot)
    test.assertFalse(solver._internal_row_phases()[1])
    q, qd = _step_free_boxes(model, solver, 5)
    plain = _free_boxes(device, [(None, None), (None, None)], register=False)
    q_plain, qd_plain = _step_free_boxes(plain, SolverSteel(plain), 5)
    np.testing.assert_array_equal(q, q_plain)
    np.testing.assert_array_equal(qd, qd_plain)


def test_one_finite_rigid_velocity_limit_adds_rows(test, device):
    """Bound the one box with a finite limit and leave the unbounded box at its speed."""
    model = _free_boxes(device, [(np.inf, np.inf), (0.5, 1.0)])
    solver = SolverSteel(model)
    test.assertTrue(solver._has_rigid_body_velocity_limits)
    _, qd = _step_free_boxes(model, solver, 10)
    # The unbounded box keeps its speed under the default angular damping of 0.05.
    np.testing.assert_allclose(qd[0, [0, 5]], [5.0, 5.0 * (1.0 - 0.05 / 60.0) ** 10], rtol=1.0e-5)
    test.assertLessEqual(float(np.max(np.abs(qd[1, 0:3]))), 0.5 * LIMIT_TOL)
    test.assertLessEqual(float(np.max(np.abs(qd[1, 3:6]))), 1.0 * LIMIT_TOL)


def test_rigid_velocity_limit_edits_follow_body_notifications(test, device):
    """Apply a notified edit of finite limits and reject a first finite limit on a solver built without one."""
    model = _free_boxes(device, [(0.5, 1.0)])
    for name in ("steel:rigid_body_max_linear_velocity", "steel:rigid_body_max_angular_velocity"):
        test.assertEqual(model.get_attribute_notify_flags(name), newton.ModelFlags.BODY_PROPERTIES)
    solver = SolverSteel(model)
    model.steel.rigid_body_max_linear_velocity.fill_(2.0)
    model.steel.rigid_body_max_angular_velocity.fill_(3.0)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    _, qd = _step_free_boxes(model, solver, 10)
    test.assertGreater(float(qd[0, 0]), 1.0)
    test.assertLessEqual(float(np.max(np.abs(qd[0, 0:3]))), 2.0 * LIMIT_TOL)
    test.assertLessEqual(float(np.max(np.abs(qd[0, 3:6]))), 3.0 * LIMIT_TOL)

    unbounded = _free_boxes(device, [(np.inf, np.inf)])
    solver = SolverSteel(unbounded)
    unbounded.steel.rigid_body_max_linear_velocity.fill_(0.5)
    with test.assertRaisesRegex(ValueError, "velocity limits"):
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    # An infinite activation fraction turns the limits off, so a later finite limit is accepted and not enforced.
    unbounded = _free_boxes(device, [(np.inf, np.inf)])
    solver = SolverSteel(unbounded, velocity_limit_activation_fraction=float("inf"))
    unbounded.steel.rigid_body_max_linear_velocity.fill_(0.5)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    _, qd = _step_free_boxes(unbounded, solver, 10)
    np.testing.assert_allclose(qd[0, 0], 5.0, rtol=1.0e-5)


def test_unnotified_finite_rigid_velocity_limit_flags_status_check(test, device):
    """Writing a first finite velocity limit without notification latches check_constraint_capacity() until reset."""
    unbounded = _free_boxes(device, [(np.inf, np.inf), (np.inf, np.inf)])
    solver = SolverSteel(unbounded)
    state_0, state_1 = unbounded.state(), unbounded.state()
    ctrl = unbounded.control()
    newton.eval_fk(unbounded, state_0.joint_q, state_0.joint_qd, state_0)

    # Clean eager step leaves status clear.
    solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
    solver.check_constraint_capacity()

    # Unnotified finite linear limits across multiple bodies latch until reset, even after a later clean step.
    unbounded.steel.rigid_body_max_linear_velocity.fill_(0.5)
    solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
    with test.assertRaisesRegex(RuntimeError, "velocity limits"):
        solver.check_constraint_capacity()
    unbounded.steel.rigid_body_max_linear_velocity.fill_(np.inf)
    solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
    with test.assertRaisesRegex(RuntimeError, "velocity limits"):
        solver.check_constraint_capacity()
    solver.reset(state_0)
    solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
    solver.check_constraint_capacity()

    # Unnotified finite angular limit is also reported through snapshot_constraint_status().
    unbounded.steel.rigid_body_max_angular_velocity.fill_(1.0)
    solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
    solver.snapshot_constraint_status()
    with test.assertRaisesRegex(RuntimeError, "velocity limits"):
        solver.check_constraint_capacity(snapshot=True)
    unbounded.steel.rigid_body_max_angular_velocity.fill_(np.inf)
    solver.reset(state_0)
    solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
    solver.snapshot_constraint_status()
    solver.check_constraint_capacity(snapshot=True)

    # Captured CUDA graph replay latches both direct and snapshot status checks until reset.
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as cap:
            solver.step(state_0, state_1, ctrl, None, 1.0 / 60.0)
        wp.capture_launch(cap.graph)
        solver.check_constraint_capacity()
        unbounded.steel.rigid_body_max_linear_velocity.fill_(0.5)
        wp.capture_launch(cap.graph)
        solver.snapshot_constraint_status()
        with test.assertRaisesRegex(RuntimeError, "velocity limits"):
            solver.check_constraint_capacity(snapshot=True)
        with test.assertRaisesRegex(RuntimeError, "velocity limits"):
            solver.check_constraint_capacity()
        unbounded.steel.rigid_body_max_linear_velocity.fill_(np.inf)
        solver.reset(state_0)
        wp.capture_launch(cap.graph)
        solver.check_constraint_capacity()

    # Any reset clears the solver-wide flag, whatever its mask; a limit that is still there latches it again.
    masked = _free_boxes(device, [(np.inf, np.inf)])
    solver = SolverSteel(masked)
    state_0, state_1 = masked.state(), masked.state()
    masked.steel.rigid_body_max_linear_velocity.fill_(0.5)
    solver.step(state_0, state_1, masked.control(), None, 1.0 / 60.0)
    no_world = wp.zeros(masked.world_count + 1, dtype=wp.bool, device=device)
    solver.reset(state_0, world_mask=no_world)
    solver.check_constraint_capacity()
    solver.step(state_0, state_1, masked.control(), None, 1.0 / 60.0)
    with test.assertRaisesRegex(RuntimeError, "velocity limits"):
        solver.check_constraint_capacity()

    # An infinite activation fraction turns the limits off, so an unnotified finite limit is not flagged.
    off = _free_boxes(device, [(np.inf, np.inf)])
    solver = SolverSteel(off, velocity_limit_activation_fraction=float("inf"))
    off.steel.rigid_body_max_linear_velocity.fill_(0.5)
    state_0, state_1 = off.state(), off.state()
    solver.step(state_0, state_1, off.control(), None, 1.0 / 60.0)
    solver.check_constraint_capacity()


def _kinematic_box_worlds(device, companion, *, second_world):
    """A kinematic free box with unbounded limits, optionally with a ``"dynamic"`` or ``"link"`` companion."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverSteel.register_custom_attributes(template)
    unbounded = {
        "steel:rigid_body_max_linear_velocity": np.inf,
        "steel:rigid_body_max_angular_velocity": np.inf,
    }
    box = template.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True, custom_attributes=unbounded
    )
    template.add_shape_box(box, hx=0.1, hy=0.2, hz=0.3)
    if companion == "dynamic":
        other = template.add_body(
            xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()), custom_attributes=unbounded
        )
        template.add_shape_box(other, hx=0.1, hy=0.1, hz=0.1)
    elif companion == "link":
        link = template.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()))
        template.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        template.add_articulation([template.add_joint_revolute(-1, link, axis=(0.0, 0.0, 1.0))])
    if not second_world:
        return template.finalize(device=device), box
    first = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverSteel.register_custom_attributes(first)
    body = first.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), custom_attributes=unbounded)
    first.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverSteel.register_custom_attributes(builder)
    builder.add_world(first)
    builder.add_world(template)
    return builder.finalize(device=device), first.body_count + box


def test_kinematic_body_velocity_limit_edits_are_accepted(test, device):
    """Accept a finite limit written on a kinematic free body, which has no velocity-limit rows."""
    for companion, second_world in ((None, False), (None, True), ("dynamic", False), ("link", False)):
        with test.subTest(companion=companion, second_world=second_world):
            model, box = _kinematic_box_worlds(device, companion, second_world=second_world)
            solver = SolverSteel(model)
            test.assertFalse(solver._has_rigid_body_velocity_limits)
            limits = model.steel.rigid_body_max_linear_velocity.numpy()
            limits[box] = 0.5
            model.steel.rigid_body_max_linear_velocity.assign(limits)
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
            state_0, state_1 = model.state(), model.state()
            solver.step(state_0, state_1, model.control(), None, 1.0 / 60.0)
            solver.check_constraint_capacity()


def test_negative_infinite_activation_fraction_raises(test, device):
    """Reject a negative infinite velocity_limit_activation_fraction; only positive inf turns the limits off."""
    model = _free_boxes(device, [(0.5, 1.0)])
    with test.assertRaisesRegex(ValueError, "velocity_limit_activation_fraction"):
        SolverSteel(model, velocity_limit_activation_fraction=-np.inf)


class TestSteelVelocityLimitActivationFraction(unittest.TestCase):
    pass


for _name, _func in (
    ("test_dedicated_rows_hold_limit_through_impact", test_dedicated_rows_hold_limit_through_impact),
    ("test_fraction_zero_allocates_every_joint_row", test_fraction_zero_allocates_every_joint_row),
    ("test_fraction_gates_static_joint_dof_to_zero_rows", test_fraction_gates_static_joint_dof_to_zero_rows),
    ("test_joint_dof_past_threshold_allocates_rows_same_step", test_joint_dof_past_threshold_allocates_rows_same_step),
    ("test_fraction_zero_allocates_every_rigid_row", test_fraction_zero_allocates_every_rigid_row),
    ("test_fraction_gates_static_rigid_body_to_zero_rows", test_fraction_gates_static_rigid_body_to_zero_rows),
    (
        "test_rigid_axis_past_threshold_allocates_rows_same_step",
        test_rigid_axis_past_threshold_allocates_rows_same_step,
    ),
):
    add_function_test(TestSteelVelocityLimitActivationFraction, _name, _func, devices=devices)


# The allocators are device-independent kernels.
for _name, _func in (
    ("test_fraction_zero_allocates_every_joint_row", test_fraction_zero_allocates_every_joint_row),
    ("test_fraction_gates_static_joint_dof_to_zero_rows", test_fraction_gates_static_joint_dof_to_zero_rows),
    ("test_joint_dof_past_threshold_allocates_rows_same_step", test_joint_dof_past_threshold_allocates_rows_same_step),
    ("test_fraction_zero_allocates_every_rigid_row", test_fraction_zero_allocates_every_rigid_row),
    ("test_fraction_gates_static_rigid_body_to_zero_rows", test_fraction_gates_static_rigid_body_to_zero_rows),
    (
        "test_rigid_axis_past_threshold_allocates_rows_same_step",
        test_rigid_axis_past_threshold_allocates_rows_same_step,
    ),
):
    add_function_test(
        TestSteelVelocityLimitActivationFraction, _name, _func, devices=[d for d in get_test_devices() if d.is_cpu]
    )


for _func in (
    test_free_body_velocity_limits_hold,
    test_unbounded_rigid_velocity_limits_add_no_rows,
    test_one_finite_rigid_velocity_limit_adds_rows,
    test_rigid_velocity_limit_edits_follow_body_notifications,
    test_unnotified_finite_rigid_velocity_limit_flags_status_check,
    test_kinematic_body_velocity_limit_edits_are_accepted,
    test_negative_infinite_activation_fraction_raises,
):
    add_function_test(TestSteelVelocityLimitActivationFraction, _func.__name__, _func, devices=get_test_devices())


def _max_arm_speed_and_fused_over_impact(
    device, *, enable_joint_velocity_limits: bool, fuse: bool
) -> tuple[float, int]:
    model = _build_arm_and_box_model(device)
    n = model.joint_dof_count
    target_ke = np.zeros(n, dtype=np.float32)
    target_kd = np.zeros(n, dtype=np.float32)
    vel_limit = np.full(n, np.inf, dtype=np.float32)
    target_ke[0] = 200.0
    target_kd[0] = 5.0
    vel_limit[0] = QDOT_MAX
    model.joint_target_ke.assign(target_ke)
    model.joint_target_kd.assign(target_kd)
    model.joint_velocity_limit.assign(vel_limit)
    # Deliberately under-converged: ordering only matters when the sweep does not converge.
    # A clamp inside the drive-row visit lets this impact reach about 1.5x the limit at 8
    # iterations; dedicated rows and the end-of-iteration clamp hold it.
    solver = SolverSteel(
        model,
        drive_mode="rows",
        enable_joint_velocity_limits=enable_joint_velocity_limits,
        fuse_joint_velocity_limits=fuse,
        iterations=8,
        articulation_constraint_max=32,
        free_body_constraint_max=32,
    )
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[3] = -3.0  # box linear z: slam into the arm tip
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    max_arm_speed = 0.0
    for _ in range(20):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        max_arm_speed = max(max_arm_speed, float(abs(state_0.joint_qd.numpy()[0])))
    return max_arm_speed, int(solver.velocity_limits_fused)


def test_dedicated_rows_hold_pgs_drive_limit_through_impact(test, device):
    """Hold a PGS-driven joint's velocity limit through the impact with dedicated velocity-limit rows."""
    unlimited, _ = _max_arm_speed_and_fused_over_impact(device, enable_joint_velocity_limits=False, fuse=False)
    limited, fused = _max_arm_speed_and_fused_over_impact(device, enable_joint_velocity_limits=True, fuse=False)
    test.assertFalse(fused)
    test.assertGreater(unlimited, 2.0 * QDOT_MAX, "the impact must exceed the limit when it is not enforced")
    test.assertLessEqual(limited, QDOT_MAX * LIMIT_TOL)


def test_fused_clamp_holds_limit_through_impact(test, device):
    """Hold the same limit with the fused end-of-iteration clamp that replaces the rows."""
    speed, fused = _max_arm_speed_and_fused_over_impact(device, enable_joint_velocity_limits=True, fuse=True)
    test.assertTrue(fused)
    test.assertLessEqual(speed, QDOT_MAX * LIMIT_TOL)


class TestSteelFusedVelocityLimitOrdering(unittest.TestCase):
    pass


for _name, _func in (
    ("test_dedicated_rows_hold_limit_through_impact", test_dedicated_rows_hold_pgs_drive_limit_through_impact),
    ("test_fused_clamp_holds_limit_through_impact", test_fused_clamp_holds_limit_through_impact),
):
    add_function_test(TestSteelFusedVelocityLimitOrdering, _name, _func, devices=devices)


# A slider pushing a row of boxes: masses [kg] of the slider, two light boxes and the heavy box.
PUSHED_MASSES = (1.0, 0.5, 0.5, 3.0)


def _pushed_boxes_model(device, limited: str):
    """A prismatic slider behind three free boxes 1 mm apart along +x, frictionless and weightless.

    ``limited="joint"`` limits the slider's joint speed to 1 m/s; ``limited="free_body"`` limits the first box's
    linear speed to 1 m/s instead.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverSteel.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.0, margin=0.0, gap=0.01)
    half = 0.1
    slider = builder.add_link(mass=PUSHED_MASSES[0], inertia=wp.mat33(np.eye(3) * 0.01))
    builder.add_shape_box(slider, hx=half, hy=half, hz=half, cfg=cfg)
    joint = builder.add_joint_prismatic(
        -1, slider, axis=(1.0, 0.0, 0.0), armature=0.0, velocity_limit=1.0 if limited == "joint" else None
    )
    builder.add_articulation([joint])
    for k, mass in enumerate(PUSHED_MASSES[1:]):
        attributes = {"steel:rigid_body_max_linear_velocity": 1.0} if limited == "free_body" and k == 0 else {}
        body = builder.add_body(
            xform=wp.transform(((k + 1) * (2.0 * half + 1.0e-3), 0.0, 0.0), wp.quat_identity()),
            mass=mass,
            inertia=wp.mat33(np.eye(3) * 0.01),
            custom_attributes=attributes,
        )
        builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
    return builder.finalize(device=device)


def _push_boxes(device, limited: str, v_hat: float, **options):
    """Step once from rest with the force that gives the slider ``v_hat`` [m/s] before the solve.

    Returns the x velocities [m/s] of the slider and the boxes and the net x impulse [N s] of the velocity-limit rows
    as the solver stores it.
    """
    model = _pushed_boxes_model(device, limited)
    # A separated contact keeps its approach bound; the speculative bias would let the 1 mm gap close for free.
    solver = SolverSteel(
        model,
        enable_joint_velocity_limits=limited == "joint",
        contact_speculative_scale=0.0,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        **options,
    )
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    dt = 1.0 / 60.0
    force = control.joint_f.numpy()
    force[0] = v_hat * PUSHED_MASSES[0] / dt
    control.joint_f.assign(force)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, control, contacts, dt)
    velocity = np.array([state_1.joint_qd.numpy()[0], *state_1.body_qd.numpy()[1:, 0]], dtype=np.float64)
    if limited == "joint":
        slots, signs = solver._velocity_limit_slot.numpy()[:2], solver._velocity_limit_sign.numpy()[:2]
        impulses = solver._impulses.numpy()[0]
    else:
        # The first box is the first free body; its linear x rows are the first two of its twelve.
        slots = solver._rigid_velocity_limit_slot.numpy()[:2]
        signs = solver._rigid_velocity_limit_sign.numpy()[:2]
        impulses = solver._mf_impulses.numpy()[0]
    limit_impulse = sum(float(signs[k]) * float(impulses[slots[k]]) for k in range(2) if slots[k] >= 0)
    return velocity, limit_impulse


_PUSH_ROUTES = {
    "gauss_seidel": {},
    "nesterov": {"nesterov_momentum": True},
    "colored_propagation": {"solve_mode": "colored", "articulated_contact_response": "propagation"},
    "phased": {"row_schedule": "phased"},
}


def _push_routes(device):
    return {"cpu": {}} if device.is_cpu else _PUSH_ROUTES


def test_velocity_limit_is_released_when_contacts_slow_the_dof(test, device):
    """Release a velocity-limit impulse once contacts slow the limited DOF below its limit.

    The slider's predicted speed is 4 m/s. The first sweep stops it against the first box only (4 / 1.5 m/s), and that
    box against the second (4 / 2 m/s), so the slider and the first box are still past the 1 m/s limit when the limit
    row (on either) acts, before the heavy box takes its share. The step's solution is every body leaving together at
    4 / 5 = 0.8 m/s with an idle limit (momentum is conserved). A limit that keeps its early correction instead
    removes that momentum for good, on every route.
    """
    for limited in ("joint", "free_body"):
        for route, options in _push_routes(device).items():
            with test.subTest(limited=limited, route=route):
                velocity, limit_impulse = _push_boxes(device, limited, 4.0, iterations=256, **options)
                np.testing.assert_allclose(velocity, 0.8, atol=1.0e-4)
                test.assertAlmostEqual(limit_impulse, 0.0, delta=1.0e-5)


def test_velocity_limit_impulse_balances_the_step(test, device):
    """Account for the step's momentum change with the velocity-limit impulse the solver stores.

    With a predicted slider speed of 8 m/s every body leaves together at the 1 m/s limit, and the limit carries
    ``8 - 5 * 1 = 3`` N s: ``sum m v = m_slider v_hat + J^T lambda``, the only external impulse along x. A row that
    stores only its last correction reported no impulse here.
    """
    masses = np.array(PUSHED_MASSES)
    for limited in ("joint", "free_body"):
        for route, options in _push_routes(device).items():
            with test.subTest(limited=limited, route=route):
                velocity, limit_impulse = _push_boxes(device, limited, 8.0, iterations=256, **options)
                np.testing.assert_allclose(velocity, 1.0, atol=1.0e-4)
                test.assertAlmostEqual(limit_impulse, -3.0, delta=1.0e-3)
                # Nesterov's float32 velocity extrapolation drifts from the impulses by ~1e-4 N s here.
                test.assertAlmostEqual(float(masses @ velocity), 8.0 + limit_impulse, delta=1.0e-3)


def test_velocity_limits_converge_to_the_constrained_step_of_a_four_bar(test, device):
    """Converge the velocity limits of a closed four-bar in the air to its velocity-bounded step.

    The crank drive pulls the four-bar hard enough that every hinge reaches its 1 rad/s limit, but the first sweep's
    unconverged loop closure moves the hinges at other rates, so each limit row acts on a transient. The step's own
    rows certify its solution after any iteration count: the closure rows hold, every limit holds with a nonnegative
    impulse that is zero unless its limit is reached, and ``v - v_hat = H^-1 J^T lambda`` over all rows (KKT of the
    convex step). Limits that keep only their last correction end the hinges at the limit, but leave about 7 rad/s of
    velocity change that no stored impulse accounts for, at 8 through 256 iterations.
    """
    for iterations in (8, 32, 256):
        with test.subTest(iterations=iterations):
            model = _build_four_bar().finalize(device=device)
            qd_start = model.joint_qd_start.numpy()
            hinges = [int(qd_start[j]) for j in np.flatnonzero(model.joint_type.numpy() == int(JointType.REVOLUTE))]
            limits = model.joint_velocity_limit.numpy()
            limits[hinges] = 1.0
            model.joint_velocity_limit.assign(limits)
            solver = SolverSteel(
                model,
                iterations=iterations,
                enable_joint_velocity_limits=True,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            control = model.control()
            target = control.joint_target_q.numpy()
            target[0] = 1.5
            control.joint_target_q.assign(target)
            solver.step(state_0, state_1, control, None, 1.0 / 120.0)
            np.testing.assert_allclose(np.abs(state_1.joint_qd.numpy()[hinges]), 1.0, atol=1.0e-5)
            count = int(solver._constraint_count.numpy()[0])
            kinds = solver._row_type.numpy()[0, :count]
            impulses = solver._impulses.numpy()[0, :count].astype(np.float64)
            dofs = solver._world_dof_indices.numpy()[0]
            dofs = dofs[dofs >= 0]
            J = solver._J_world.numpy()[0, :count, : dofs.size].astype(np.float64)
            Y = solver._Y_world.numpy()[0, :count, : dofs.size].astype(np.float64)
            v = solver._v_out.numpy()[dofs].astype(np.float64)
            v_hat = solver._v_hat.numpy()[dofs].astype(np.float64)
            residual = J @ v + solver._rhs.numpy()[0, :count]
            limit = kinds == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
            test.assertEqual(int(limit.sum()), 6)
            test.assertLess(float(np.abs(residual[~limit]).max()), 1.0e-5)
            test.assertGreater(float(residual[limit].min()), -1.0e-5)
            test.assertGreaterEqual(float(impulses[limit].min()), 0.0)
            test.assertLess(float(np.abs(impulses[limit] * residual[limit]).max()), 1.0e-6)
            np.testing.assert_allclose(v - v_hat, Y.T @ impulses, atol=1.0e-4 * float(np.abs(v - v_hat).max()))


class TestSteelReleasableVelocityLimits(unittest.TestCase):
    pass


for _func in (
    test_velocity_limit_is_released_when_contacts_slow_the_dof,
    test_velocity_limit_impulse_balances_the_step,
):
    add_function_test(TestSteelReleasableVelocityLimits, _func.__name__, _func, devices=get_test_devices())
add_function_test(
    TestSteelReleasableVelocityLimits,
    test_velocity_limits_converge_to_the_constrained_step_of_a_four_bar.__name__,
    test_velocity_limits_converge_to_the_constrained_step_of_a_four_bar,
    devices=devices,
)


DT = 1.0 / 120.0


MASS = 2.0


ARMATURE = 0.1


KE = 400.0


KD = 15.0


TARGET_POS = 0.3


TARGET_VEL = 0.2


def _build_slider(device, *, effort_limit=1.0e6):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=MASS, inertia=wp.mat33(np.eye(3)))
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=newton.Axis.X,
        target_ke=KE,
        target_kd=KD,
        target_q=TARGET_POS,
        target_qd=TARGET_VEL,
        armature=ARMATURE,
        effort_limit=effort_limit,
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _backward_euler_trajectory(steps):
    """Implicit PD drive: ``(m + a + dt kd + dt^2 ke) qdd = -(ke (q - q_t + dt qd) + kd (qd - qd_t))``."""
    q = 0.0
    qd = 0.0
    history = []
    effective_mass = MASS + ARMATURE + DT * KD + DT * DT * KE
    for _ in range(steps):
        u0 = -(KE * (q - TARGET_POS + DT * qd) + KD * (qd - TARGET_VEL))
        qd = qd + DT * u0 / effective_mass
        q = q + DT * qd
        history.append((q, qd))
    return np.asarray(history)


def _slider_trajectory(model, steps, **kwargs):
    solver = SolverSteel(model, drive_mode="rows", **kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    history = []
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        history.append((float(state_0.joint_q.numpy()[0]), float(state_0.joint_qd.numpy()[0])))
    return np.asarray(history)


def _build_driven_chain(device, num_links=3, num_worlds=2):
    chain = newton.ModelBuilder()
    joints = []
    parent = -1
    for i in range(num_links):
        link = chain.add_link()
        chain.add_shape_box(link, hx=0.2, hy=0.05, hz=0.05)
        joints.append(
            chain.add_joint_revolute(
                parent=parent,
                child=link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0 if i == 0 else 0.25, 0.0, 2.0 if i == 0 else 0.0)),
                child_xform=wp.transform(wp.vec3(-0.25, 0.0, 0.0)),
                target_ke=100.0,
                target_kd=5.0,
                limit_lower=-1.0,
                limit_upper=1.0,
            )
        )
        parent = link
    chain.add_articulation(joints)
    builder = newton.ModelBuilder()
    builder.replicate(chain, num_worlds, spacing=(2.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _build_arm_and_box_model_pgs_drives(device) -> newton.Model:
    """A driven, velocity-limited revolute arm and a free box hitting its tip, without gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.density = 1000.0
    builder.default_shape_cfg.mu = 0.5
    builder.default_shape_cfg.margin = 0.0
    builder.default_shape_cfg.gap = 0.0
    arm = builder.add_link()
    builder.add_shape_box(arm, hx=0.4, hy=0.05, hz=0.02)
    j_arm = builder.add_joint_revolute(
        parent=-1,
        child=arm,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.4, 0.0, 0.0), wp.quat_identity()),
        target_ke=200.0,
        target_kd=5.0,
    )
    builder.add_articulation([j_arm])
    box = builder.add_link(xform=wp.transform(wp.vec3(0.7, 0.0, 0.5695), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=box)])
    model = builder.finalize(device=device)
    limits = np.full(model.joint_dof_count, np.inf, dtype=np.float32)
    limits[0] = 0.5
    model.joint_velocity_limit.assign(limits)
    return model


def _run_arm_and_box(model, solver, steps, *, capture=False):
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[3] = -3.0
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()

    def substeps():
        # An even number of substeps keeps the state roles fixed for replay.
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        pipeline.collide(state_1, contacts)
        solver.step(state_1, state_0, control, contacts, 1.0 / 240.0)

    if capture:
        with wp.ScopedCapture(device=model.device) as graph:
            substeps()
    history = []
    for _ in range(steps // 2):
        if capture:
            wp.capture_launch(graph.graph)
        else:
            substeps()
        history.append(state_0.joint_q.numpy().copy())
    return np.asarray(history)


def test_pgs_drive_matches_backward_euler_reference(test, device):
    """Reach the implicit PD drive solution below the effort limit: the force-drive row converges to backward Euler."""
    np.testing.assert_allclose(
        _slider_trajectory(_build_slider(device), 120), _backward_euler_trajectory(120), rtol=1.0e-4, atol=1.0e-5
    )


def test_pgs_drive_impulse_is_clamped_to_the_effort_limit(test, device):
    """Clamp the drive row's impulse to ``joint_effort_limit * dt``."""
    effort_limit = 5.0
    history = _slider_trajectory(_build_slider(device, effort_limit=effort_limit), 60)
    qd = np.concatenate(([0.0], history[:, 1]))
    drive_force = (MASS + ARMATURE) * np.diff(qd) / DT
    test.assertLessEqual(float(np.max(np.abs(drive_force))), effort_limit * (1.0 + 1.0e-3))
    # The drive saturates early in the step response.
    test.assertGreater(float(np.max(np.abs(drive_force))), 0.99 * effort_limit)


def test_count_pass_assigns_no_drive_slot_above_the_sentinel(test, device):
    """Leave a drive slot unassigned on the COUNT pass even when the row capacity exceeds the pass's sentinel."""
    max_constraints = (1 << 30) + 1

    def ints(values):
        return wp.array(values, dtype=wp.int32, device=device)

    # (drive_slot, world_slot_counter, element_row_cursor) after one driven prismatic DOF.
    expected = {
        int(ROW_SLOTS_ATOMIC): ([0], [1], [0]),
        int(ROW_SLOTS_COUNT): ([-1], [0], [1]),
        int(ROW_SLOTS_WRITE): ([0], [0], [1]),
    }
    for mode, result in expected.items():
        drive_slot, world_slot_counter, element_row_cursor = ints([-7]), ints([0]), ints([0])
        wp.launch(
            allocate_physx_drive_slots,
            dim=1,
            inputs=[
                ints([0, 1]),
                ints([1]),
                ints([0]),
                ints([1]),
                ints([int(JointType.PRISMATIC)]),
                ints([0]),
                wp.array([[1, 0]], dtype=wp.int32, device=device),
                wp.array([1.0], dtype=wp.float32, device=device),
                wp.array([0.0], dtype=wp.float32, device=device),
                ints([0]),
                ints([1]),
                max_constraints,
            ],
            outputs=[drive_slot, world_slot_counter, mode, element_row_cursor],
            device=device,
        )
        with test.subTest(mode=mode):
            test.assertEqual(
                (drive_slot.numpy().tolist(), world_slot_counter.numpy().tolist(), element_row_cursor.numpy().tolist()),
                result,
            )


def test_saturated_pgs_drive_differs_from_the_augmented_drive(test, device):
    """Differ from the implicit drive when the effort limit saturates, at any iteration count.

    The augmented drive clamps the explicit drive force before the implicit solve, so the
    clamped force is divided by the drive-augmented mass. The drive row clamps its
    accumulated impulse at ``joint_effort_limit * dt``, which acts on the plain mass.
    """
    effort_limit = 5.0
    model = _build_slider(device, effort_limit=effort_limit)
    with test.assertRaisesRegex(ValueError, "update_mass_matrix_interval"):
        SolverSteel(model, drive_mode="scaled", update_mass_matrix_interval=2)
    qd = {}
    for drive_mode in ("augmented", "scaled", "rows"):
        solver = SolverSteel(model, drive_mode=drive_mode, iterations=100)
        state_0, state_1 = model.state(), model.state()
        solver.step(state_0, state_1, model.control(), None, DT)
        qd[drive_mode] = float(state_1.joint_qd.numpy()[0])
    augmented_mass = MASS + ARMATURE + DT * KD + DT * DT * KE
    test.assertAlmostEqual(qd["augmented"], DT * effort_limit / augmented_mass, delta=1.0e-6)
    scale = effort_limit / (KE * TARGET_POS + KD * TARGET_VEL)
    scaled_mass = MASS + ARMATURE + scale * (DT * KD + DT * DT * KE)
    test.assertAlmostEqual(qd["scaled"], DT * effort_limit / scaled_mass, delta=1.0e-6)
    test.assertAlmostEqual(qd["rows"], DT * effort_limit / (MASS + ARMATURE), delta=1.0e-6)
    test.assertGreater(qd["rows"] - qd["augmented"], 1.0e-3)


def test_pgs_drive_bounds_complete_reaction_under_external_load(test, device):
    """Bound the complete drive reaction by ``joint_effort_limit`` under a large external load.

    The augmented drive clamps only its explicit force, so its implicit reaction is unbounded in this scene.
    """
    dt = 0.01
    for effort_limit in (1.0, 2.0):
        for force in (-10000.0, 10000.0):
            with test.subTest(effort_limit=effort_limit, force=force):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                joint = builder.add_joint_prismatic(
                    -1,
                    body,
                    axis=newton.Axis.X,
                    target_ke=10000.0,
                    target_kd=0.0,
                    target_q=0.0,
                    damping=0.0,
                    armature=0.0,
                    effort_limit=effort_limit,
                )
                builder.add_articulation([joint])
                model = builder.finalize(device=device)
                solver = SolverSteel(model, drive_mode="rows")
                state_0, state_1 = model.state(), model.state()
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
                state_0.body_f.assign(np.array([[force, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
                solver.step(state_0, state_1, model.control(), None, dt)
                reaction = float(state_1.joint_qd.numpy()[0]) / dt - force
                test.assertLessEqual(abs(reaction), 1.05 * effort_limit)
                test.assertAlmostEqual(reaction, -np.sign(force) * effort_limit, delta=0.05)


def test_drive_rows_precede_limit_rows_and_count_against_capacity(test, device):
    """Allocate drive rows first in each world and flag the world when they do not fit."""
    model = _build_driven_chain(device, num_links=3, num_worlds=2)
    solver = SolverSteel(model, drive_mode="rows", enable_joint_limits=True, warn_constraint_overflow=False)
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, DT)
    counts = solver._constraint_count.numpy()
    row_type = solver._row_type.numpy()
    np.testing.assert_array_equal(counts, [9, 9])  # 3 drive rows + 2 position-limit rows per DOF
    for world in range(2):
        test.assertTrue(np.all(row_type[world, :3] == PGS_CONSTRAINT_TYPE_JOINT_TARGET))
        test.assertTrue(np.all(row_type[world, 3:9] == PGS_CONSTRAINT_TYPE_JOINT_LIMIT))
    test.assertFalse(np.any(solver.constraint_overflow.numpy()))

    with test.assertWarnsRegex(
        newton.NewtonWarning, r"need at least 6 dense rows .* articulation_constraint_max=2"
    ) as caught:
        small = SolverSteel(
            model,
            drive_mode="rows",
            enable_joint_limits=True,
            articulation_constraint_max=2,
            warn_constraint_overflow=False,
        )
    test.assertNotIn("friction", str(caught.warning))
    small.step(model.state(), model.state(), model.control(), None, DT)
    np.testing.assert_array_equal(small._constraint_count.numpy(), [2, 2])
    test.assertTrue(np.all(small._row_type.numpy()[:, :2] == PGS_CONSTRAINT_TYPE_JOINT_TARGET))
    np.testing.assert_array_equal(small.constraint_overflow.numpy(), [True, True, False])
    with test.assertRaisesRegex(RuntimeError, "overflow|capacity"):
        small.check_constraint_capacity()


def test_undriven_dofs_get_no_drive_rows(test, device):
    """Create no drive rows for DOFs with zero target stiffness and damping."""
    model = _build_driven_chain(device, num_links=3, num_worlds=1)
    ke = model.joint_target_ke.numpy()
    kd = model.joint_target_kd.numpy()
    ke[1] = 0.0
    kd[1] = 0.0
    model.joint_target_ke.assign(ke)
    model.joint_target_kd.assign(kd)
    solver = SolverSteel(model, enable_joint_limits=False, drive_mode="rows", joint_limit_activation_gap=0.0)
    solver.step(model.state(), model.state(), model.control(), None, DT)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 2)
    np.testing.assert_array_equal(solver._drive_slot.numpy(), [0, -1, 1])


def test_prescale_skips_fused_driven_dofs(test, device):
    """Exclude driven DOFs from the pre-solve velocity scaling only when the fused clamp limits them."""

    def prescaled(skip_driven):
        joint_qd = wp.array([5.0, 0.5], dtype=wp.float32, device=device)
        wp.launch(
            prescale_joint_velocity_limits,
            dim=1,
            inputs=[
                wp.array([0, 2], dtype=wp.int32, device=device),
                wp.array([2], dtype=wp.int32, device=device),
                wp.array([int(JointType.REVOLUTE)] * 2, dtype=wp.int32, device=device),
                wp.array([0, 1], dtype=wp.int32, device=device),
                wp.array([0, 1], dtype=wp.int32, device=device),
                wp.array([[0, 1], [0, 1]], dtype=wp.int32, device=device),
                wp.array([1.0, 1.0], dtype=wp.float32, device=device),
                wp.array([int(BodyFlags.DYNAMIC)] * 2, dtype=wp.int32, device=device),
                wp.array([0, -1], dtype=wp.int32, device=device),
                skip_driven,
                wp.ones(1, dtype=wp.int32, device=device),
            ],
            outputs=[joint_qd],
            device=device,
        )
        return joint_qd.numpy()

    # Without fusion the driven DOF's overshoot scales the whole articulation.
    np.testing.assert_allclose(prescaled(0), [1.0, 0.1], rtol=1.0e-6)
    # With fusion the driven DOF is clamped in the solve and nothing is scaled.
    np.testing.assert_allclose(prescaled(1), [5.0, 0.5], rtol=1.0e-6)


def test_drive_rows_use_the_exact_unit_response(test, device):
    """Leave CFM out of drive rows: the drive and the fused clamp divide by the exact response."""
    model = _build_driven_chain(device, num_links=3, num_worlds=1)
    diags = {}
    for cfm in (0.0, 0.5):
        solver = SolverSteel(model, drive_mode="rows", enable_joint_limits=True, cfm=cfm)
        solver.step(model.state(), model.state(), model.control(), None, DT)
        diags[cfm] = solver._diag.numpy()[0, : int(solver._constraint_count.numpy()[0])]
    test.assertEqual(diags[0.0].size, 9)  # 3 drive rows + 2 position-limit rows per DOF
    np.testing.assert_array_equal(diags[0.5][:3], diags[0.0][:3])  # drive rows
    np.testing.assert_allclose(diags[0.5][3:] - diags[0.0][3:], 0.5, rtol=1.0e-5)  # limit rows
    # With a large CFM the PGS drive still reaches the backward-Euler reference.
    np.testing.assert_allclose(
        _slider_trajectory(_build_slider(device), 120, cfm=0.5),
        _backward_euler_trajectory(120),
        rtol=1.0e-4,
        atol=1.0e-5,
    )


def test_fused_clamp_lands_on_the_limit_with_large_cfm(test, device):
    """Return a driven DOF exactly to its limit regardless of cfm."""
    model = _build_arm_and_box_model_pgs_drives(device)
    solver = SolverSteel(
        model,
        drive_mode="rows",
        enable_joint_velocity_limits=True,
        cfm=0.5,
        iterations=8,
    )
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[3] = -3.0
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, model.control(), contacts, 1.0 / 240.0)
    # The impact drives the arm past its 0.5 rad/s limit; the clamp leaves it at the limit.
    test.assertAlmostEqual(float(abs(state_1.joint_qd.numpy()[0])), 0.5, delta=1.0e-6)


def test_captured_drive_rows_match_eager_steps(test, device):
    """Replay a captured graph of drive, velocity-limit and contact rows identically to eager steps."""
    model = _build_arm_and_box_model_pgs_drives(device)
    kwargs = {"drive_mode": "rows", "enable_joint_velocity_limits": True, "iterations": 8}
    eager = _run_arm_and_box(model, SolverSteel(model, **kwargs), 20)
    captured = _run_arm_and_box(model, SolverSteel(model, **kwargs), 20, capture=True)
    np.testing.assert_allclose(captured, eager, atol=2.0e-6)


def test_streamed_drive_metadata_matches_resident(test, device):
    """Produce the same trajectory whether the drive-row metadata is resident or streamed."""
    model = _build_arm_and_box_model_pgs_drives(device)
    max_shared = int(getattr(model.device, "max_shared_memory_per_block", 0))
    resident_rows, streamed_rows = 32, 160
    for rows, resident in ((resident_rows, True), (streamed_rows, False)):
        test.assertEqual(
            _use_resident_mfgs_metadata(rows, 32, 7, max_shared, has_drive_rows=True, fuse_vel_limits=True), resident
        )
    kwargs = {"drive_mode": "rows", "enable_joint_velocity_limits": True, "iterations": 8}
    reference = _run_arm_and_box(
        model,
        SolverSteel(model, articulation_constraint_max=resident_rows, **kwargs),
        20,
    )
    streamed = _run_arm_and_box(
        model,
        SolverSteel(model, articulation_constraint_max=streamed_rows, **kwargs),
        20,
    )
    np.testing.assert_allclose(streamed, reference, atol=1.0e-6)


class TestSteelPGSDrives(unittest.TestCase):
    pass


for _name, _func in (
    ("test_pgs_drive_matches_backward_euler_reference", test_pgs_drive_matches_backward_euler_reference),
    ("test_pgs_drive_impulse_is_clamped_to_the_effort_limit", test_pgs_drive_impulse_is_clamped_to_the_effort_limit),
    (
        "test_saturated_pgs_drive_differs_from_the_augmented_drive",
        test_saturated_pgs_drive_differs_from_the_augmented_drive,
    ),
    (
        "test_pgs_drive_bounds_complete_reaction_under_external_load",
        test_pgs_drive_bounds_complete_reaction_under_external_load,
    ),
    (
        "test_drive_rows_precede_limit_rows_and_count_against_capacity",
        test_drive_rows_precede_limit_rows_and_count_against_capacity,
    ),
    ("test_undriven_dofs_get_no_drive_rows", test_undriven_dofs_get_no_drive_rows),
    ("test_prescale_skips_fused_driven_dofs", test_prescale_skips_fused_driven_dofs),
    ("test_drive_rows_use_the_exact_unit_response", test_drive_rows_use_the_exact_unit_response),
    ("test_fused_clamp_lands_on_the_limit_with_large_cfm", test_fused_clamp_lands_on_the_limit_with_large_cfm),
    ("test_captured_drive_rows_match_eager_steps", test_captured_drive_rows_match_eager_steps),
    ("test_streamed_drive_metadata_matches_resident", test_streamed_drive_metadata_matches_resident),
):
    add_function_test(TestSteelPGSDrives, _name, _func, devices=devices)
add_function_test(
    TestSteelPGSDrives,
    "test_count_pass_assigns_no_drive_slot_above_the_sentinel",
    test_count_pass_assigns_no_drive_slot_above_the_sentinel,
    devices=all_devices,
)


_HAS_DRIVE_ROWS = "drive_mode" in inspect.signature(SolverSteel.__init__).parameters


_DT = 1.0 / 120.0


def _driven_lever_on_ground(device):
    """A horizontal lever held by a stiff revolute drive whose 1 kg foot rests 1 mm deep in the ground.

    Drive and contact share the weight. The contact's position bias pushes the foot out
    during the position solve; the velocity-only iterations drop that bias, so the contact
    impulse changes there and an active drive row reacts to it.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    link = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.049), wp.quat_identity()))
    # A foot at the far end of the lever touches the ground; the hinge itself has no shape.
    builder.add_shape_box(
        link,
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
        hx=0.05,
        hy=0.05,
        hz=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0),
    )
    joint = builder.add_joint_revolute(
        -1,
        link,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.049), wp.quat_identity()),
        target_ke=1000.0,
        target_kd=50.0,
        target_q=0.0,
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _one_step(device, **solver_kwargs):
    model = _driven_lever_on_ground(device)
    solver = SolverSteel(model, drive_mode="rows", iterations=4, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, model.control(), contacts, _DT)
    drive_slot = int(solver._drive_slot.numpy()[0])
    count = int(solver._constraint_count.numpy()[0])
    row_type = solver._row_type.numpy()[0, :count]
    impulses = solver._impulses.numpy()[0, :count]
    contact_impulse = float(impulses[row_type == PGS_CONSTRAINT_TYPE_CONTACT].sum())
    return float(impulses[drive_slot]), contact_impulse


@unittest.skipUnless(_HAS_DRIVE_ROWS, "PGS joint-drive rows (drive_mode='rows') are not available")
def test_frozen_drive_rows_keep_the_position_solve_impulse(test, device):
    """Keep the position solve's drive impulse under ``"freeze"`` and keep solving the drive rows under ``"active"``."""
    position_drive, position_contact = _one_step(device, velocity_iterations=0)
    frozen_drive, frozen_contact = _one_step(device, velocity_iterations=8, velocity_drive_mode="freeze")
    active_drive, _active_contact = _one_step(device, velocity_iterations=8, velocity_drive_mode="active")

    # The velocity-only iterations change the contact impulse (its position bias is dropped).
    test.assertGreater(abs(frozen_contact - position_contact), 1.0e-4 * abs(position_contact))
    # A frozen drive row keeps exactly its position-solve impulse; an active one reacts.
    test.assertEqual(frozen_drive, position_drive)
    test.assertGreater(abs(active_drive - position_drive), 1.0e-4 * abs(position_drive))


class TestSteelVelocityDriveMode(unittest.TestCase):
    pass


add_function_test(
    TestSteelVelocityDriveMode,
    "test_frozen_drive_rows_keep_the_position_solve_impulse",
    test_frozen_drive_rows_keep_the_position_solve_impulse,
    devices=get_cuda_test_devices(),
)


def _build_slider_augmented_drives(device, *, effort_limit=1.0e6, damping=0.0, kd=KD, target_vel=TARGET_VEL):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=MASS, inertia=wp.mat33(np.eye(3)))
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=newton.Axis.X,
        target_ke=KE,
        target_kd=kd,
        target_q=TARGET_POS,
        target_qd=target_vel,
        armature=ARMATURE,
        effort_limit=effort_limit,
        damping=damping,
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _reference_trajectory(steps, *, effort_limit=1.0e6, damping=0.0, theta=1.0):
    """Theta-weighted drive stiffness, implicit damping: ``(m + a + dt (kd + c) + theta dt^2 ke) qdd = clamp(u0) - c qd``.

    ``u0 = -(ke (q - q* + theta dt qd) + kd (qd - qd*))``; ``theta = 1`` is backward Euler.
    """
    q = 0.0
    qd = 0.0
    history = []
    effective_mass = MASS + ARMATURE + DT * (KD + damping) + theta * DT * DT * KE
    for _ in range(steps):
        u0 = -(KE * (q - TARGET_POS + theta * DT * qd) + KD * (qd - TARGET_VEL))
        u0 = float(np.clip(u0, -effort_limit, effort_limit))
        qdd = (u0 - damping * qd) / effective_mass
        qd = qd + DT * qdd
        q = q + DT * qd
        history.append((q, qd))
    return np.asarray(history)


def _solver_trajectory(model, steps, **solver_options):
    solver = SolverSteel(model, **solver_options)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    history = []
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        history.append((float(state_0.joint_q.numpy()[0]), float(state_0.joint_qd.numpy()[0])))
    return np.asarray(history)


def test_implicit_drive_matches_backward_euler_reference(test, device):
    """Integrate the PD drive implicitly through the augmented mass matrix."""
    np.testing.assert_allclose(
        _solver_trajectory(_build_slider_augmented_drives(device), 120),
        _reference_trajectory(120),
        rtol=1.0e-4,
        atol=1.0e-5,
    )


def test_drive_force_is_clamped_to_the_effort_limit(test, device):
    """Clamp the explicit drive force to the joint effort limit before the implicit solve."""
    reference = _reference_trajectory(120, effort_limit=5.0)
    np.testing.assert_allclose(
        _solver_trajectory(_build_slider_augmented_drives(device, effort_limit=5.0), 120),
        reference,
        rtol=1.0e-4,
        atol=1.0e-5,
    )
    test.assertGreater(float(np.abs(reference - _reference_trajectory(120)).max()), 1.0e-2, "the clamp must be active")


def test_passive_joint_damping_is_applied(test, device):
    """Apply Model.joint_damping as a passive joint force; an explicit ``drive_stiffness_theta=1`` is bit-identical."""
    model = _build_slider_augmented_drives(device, damping=3.0)
    default = _solver_trajectory(model, 120)
    np.testing.assert_allclose(default, _reference_trajectory(120, damping=3.0), rtol=1.0e-4, atol=1.0e-5)
    np.testing.assert_array_equal(default, _solver_trajectory(model, 120, drive_stiffness_theta=1.0))


def test_drive_stiffness_theta_matches_theta_reference(test, device):
    """Weight only the drive stiffness by theta; drive and passive damping stay implicit."""
    for theta in (0.0, 0.5):
        with test.subTest(theta=theta):
            np.testing.assert_allclose(
                _solver_trajectory(
                    _build_slider_augmented_drives(device, damping=3.0), 120, drive_stiffness_theta=theta
                ),
                _reference_trajectory(120, damping=3.0, theta=theta),
                rtol=1.0e-4,
                atol=1.0e-5,
            )


def test_drive_stiffness_theta_in_the_parallel_tree(test, device):
    """Weight the drive stiffness by theta in the parallel tree's drive pass bit for bit with the serial pass."""
    model = _tree(device, 7, branched=True)
    target_kd = model.joint_target_kd.numpy()
    for theta in (0.0, 0.5, 1.0):
        # Without drive damping a theta of 0 leaves a drive row with a zero diagonal, which stays in the row list.
        for undamped in (False, True):
            with test.subTest(theta=theta, undamped=undamped):
                model.joint_target_kd.assign(np.zeros_like(target_kd) if undamped else target_kd)
                solver, q, qd = _trajectory(model, drive_stiffness_theta=theta, parallel_tree=True)
                test.assertIsNotNone(solver._tree_plan)
                _, q_serial, qd_serial = _trajectory(model, drive_stiffness_theta=theta)
                np.testing.assert_array_equal(q, q_serial)
                np.testing.assert_array_equal(qd, qd_serial)


def test_undamped_drive_matches_closed_form_discrete_response(test, device):
    """Follow the closed-form response of an undamped PD drive for every theta.

    With ``x = q - q*``, ``w^2 = ke / (m + a)`` and ``c = 1 + theta (w dt)^2``, one step maps
    ``(x, v)`` by a matrix of determinant ``1 / c`` and trace ``(2 + (theta - 1) (w dt)^2) / c``, so
    ``x_n = r^n (x_0 cos(n phi) + b sin(n phi))`` with ``r = c^(-1/2)`` and ``cos(phi) = trace / (2 r)``:
    the amplitude decays by ``c^(-1/2)`` per step (backward Euler at ``theta = 1``) and stays constant
    (symplectic Euler) at ``theta = 0``. The eigenvalues are complex here: ``w dt < 2 / (1 - theta)``.
    """
    steps = 360  # 3 s, 6.6 periods
    x0 = -TARGET_POS  # the slider starts at rest at q = 0
    w2dt2 = KE / (MASS + ARMATURE) * DT * DT
    n = np.arange(1, steps + 1)
    model = _build_slider_augmented_drives(device, kd=0.0, target_vel=0.0)
    for theta in (1.0, 0.5, 0.0):
        with test.subTest(theta=theta):
            c = 1.0 + theta * w2dt2
            r = c**-0.5
            phi = np.arccos((2.0 + (theta - 1.0) * w2dt2) / c / (2.0 * r))
            x1 = x0 * (1.0 - w2dt2 / c)
            b = (x1 / r - x0 * np.cos(phi)) / np.sin(phi)
            expected = TARGET_POS + r**n * (x0 * np.cos(n * phi) + b * np.sin(n * phi))
            q = _solver_trajectory(model, steps, drive_stiffness_theta=theta)[:, 0]
            np.testing.assert_allclose(q, expected, rtol=0.0, atol=2.0e-5)
    test.assertLess((1.0 + w2dt2) ** (-steps / 2), 0.1, "backward Euler must visibly decay over the window")


def test_passive_damping_with_changing_timestep(test, device, solve_mode="serial"):
    """Match backward Euler for scalar and BALL damping with cached mass factors."""
    for joint_type in ("prismatic", "revolute", "ball"):
        with test.subTest(joint_type=joint_type):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
            joint = getattr(builder, f"add_joint_{joint_type}")(-1, body, armature=0.0)
            builder.add_articulation([joint])
            builder.joint_damping[:] = [100.0] * len(builder.joint_damping)
            model = builder.finalize(device=device)
            solver = SolverSteel(model, solve_mode=solve_mode, update_mass_matrix_interval=100)
            state, output = model.state(), model.state()
            velocity = np.zeros(model.joint_dof_count, dtype=np.float32)
            velocity[0] = 1.0
            state.joint_qd.assign(velocity)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            control = model.control()
            model.joint_target_kd.fill_(-100.0)
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
            for dt in (0.01, 0.01, 0.02, 0.005):
                solver.step(state, output, control, None, dt)
                state, output = output, state
                velocity /= 1.0 + dt * 100.0
                np.testing.assert_allclose(state.joint_qd.numpy(), velocity, atol=1.0e-6)

            # A one-ULP jitter must reuse the factor, including with a long refresh interval.
            factor_dt = solver._mass_factor_dt.numpy().copy()
            jitter_dt = float(np.nextafter(np.float32(0.005), np.float32(1.0)))
            for dt in (jitter_dt, 0.005, jitter_dt):
                solver.step(state, output, control, None, dt)
                state, output = output, state
                velocity /= 1.0 + dt * 100.0
                np.testing.assert_allclose(state.joint_qd.numpy(), velocity, atol=1.0e-6)
                np.testing.assert_array_equal(solver._mass_update_mask.numpy(), [0])
                np.testing.assert_array_equal(solver._mass_factor_dt.numpy(), factor_dt)

            model.joint_damping.fill_(1.0e8)
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
            for dt in (1.0e-8, 1.5e-8, 1.5e-8):
                solver.step(state, output, control, None, dt)
                state, output = output, state
                velocity /= 1.0 + dt * 1.0e8
                np.testing.assert_allclose(state.joint_qd.numpy(), velocity, atol=1.0e-6)


def test_passive_damping_after_velocity_prescaling(test, device):
    """Damp the prescaled velocity without reversing an over-limit joint."""
    for joint_type in ("prismatic", "revolute", "d6"):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        if joint_type == "d6":
            joint = builder.add_joint_d6(
                -1, body, linear_axes=[newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X, armature=0.0)]
            )
        else:
            joint = getattr(builder, f"add_joint_{joint_type}")(-1, body, armature=0.0)
        builder.add_articulation([joint])
        builder.joint_damping[:] = [10000.0] * len(builder.joint_damping)
        builder.joint_velocity_limit[:] = [1.0] * len(builder.joint_velocity_limit)
        model = builder.finalize(device=device)
        for drive_mode in ("augmented", "rows"):
            with test.subTest(joint_type=joint_type, drive_mode=drive_mode):
                solver = SolverSteel(model, drive_mode=drive_mode, enable_joint_velocity_limits=True)
                state, output = model.state(), model.state()
                control = model.control()
                for sign in (-1.0, 1.0):
                    velocity = np.zeros(model.joint_dof_count, dtype=np.float32)
                    velocity[0] = sign * 10.0
                    state.joint_qd.assign(velocity)
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                    solver.step(state, output, control, None, 0.01)
                    velocity[0] = sign / 101.0
                    np.testing.assert_allclose(output.joint_qd.numpy(), velocity, atol=1.0e-6)


def test_near_singular_passive_damping(test, device, solve_mode="serial"):
    """Dissipate velocity in a near-singular D6 without an actuator or contacts."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
    axes = [
        newton.ModelBuilder.JointDofConfig(axis=axis, damping=0.5, armature=0.001, effort_limit=0.01)
        for axis in (newton.Axis.X, newton.Axis.Z, newton.Axis.Y)
    ]
    joint = builder.add_joint_d6(-1, body, angular_axes=axes)
    builder.add_articulation([joint])
    builder.joint_q[:] = [0.0, np.deg2rad(89.9), 0.0]
    builder.joint_qd[:] = [1.0, 0.0, 1.0]
    model = builder.finalize(device=device)
    for drive_mode in ("augmented", "rows"):
        with test.subTest(drive_mode=drive_mode):
            solver = SolverSteel(model, solve_mode=solve_mode, drive_mode=drive_mode)
            state, output = model.state(), model.state()
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            control = model.control()
            previous = np.linalg.norm(state.joint_qd.numpy())
            for _ in range(10):
                state.clear_forces()
                solver.step(state, output, control, None, 0.005)
                state, output = output, state
                speed = np.linalg.norm(state.joint_qd.numpy())
                test.assertLess(speed, previous)
                previous = speed
            test.assertLess(previous, 1.0e-4)


def test_passive_damping_replay_after_timestep_change(test, device):
    """Refresh cached damping factors when eager steps and graphs use different dt."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = builder.add_joint_prismatic(-1, body, armature=0.0, damping=100.0)
    builder.add_articulation([joint])
    model = builder.finalize(device=device)
    for drive_mode in ("augmented", "rows"):
        with test.subTest(drive_mode=drive_mode):
            solver = SolverSteel(model, drive_mode=drive_mode, update_mass_matrix_interval=100)
            state, output = model.state(), model.state()
            state.joint_qd.fill_(1.0)
            control = model.control()
            graphs = []
            for dt in (0.01, 0.02):
                solver.step(state, output, control, None, dt)
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state, output, control, None, dt)
                graphs.append(capture.graph)
            for _ in range(2):
                for graph, dt in zip(graphs, (0.01, 0.02), strict=True):
                    wp.capture_launch(graph)
                    np.testing.assert_allclose(output.joint_qd.numpy(), [1.0 / (1.0 + dt * 100.0)], atol=1.0e-6)
                solver.step(state, output, control, None, 0.005)
                np.testing.assert_allclose(output.joint_qd.numpy(), [2.0 / 3.0], atol=1.0e-6)

            # Replay a near-identical timestep without rebuilding the cached factor.
            factor_dt = solver._mass_factor_dt.numpy().copy()
            jitter_dt = float(np.nextafter(np.float32(0.005), np.float32(1.0)))
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state, output, control, None, jitter_dt)
            for _ in range(2):
                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(output.joint_qd.numpy(), [2.0 / 3.0], atol=1.0e-6)
                np.testing.assert_array_equal(solver._mass_update_mask.numpy(), [0])
                np.testing.assert_array_equal(solver._mass_factor_dt.numpy(), factor_dt)


class TestSteelAugmentedDrives(unittest.TestCase):
    pass


for _name, _func in (
    ("test_implicit_drive_matches_backward_euler_reference", test_implicit_drive_matches_backward_euler_reference),
    ("test_drive_force_is_clamped_to_the_effort_limit", test_drive_force_is_clamped_to_the_effort_limit),
    ("test_passive_joint_damping_is_applied", test_passive_joint_damping_is_applied),
    ("test_drive_stiffness_theta_matches_theta_reference", test_drive_stiffness_theta_matches_theta_reference),
    (
        "test_undamped_drive_matches_closed_form_discrete_response",
        test_undamped_drive_matches_closed_form_discrete_response,
    ),
    ("test_near_singular_passive_damping", test_near_singular_passive_damping),
    ("test_passive_damping_with_changing_timestep", test_passive_damping_with_changing_timestep),
):
    add_function_test(TestSteelAugmentedDrives, _name, _func, devices=all_devices)


add_function_test(
    TestSteelAugmentedDrives,
    "test_drive_stiffness_theta_in_the_parallel_tree",
    test_drive_stiffness_theta_in_the_parallel_tree,
    devices=devices,
)


add_function_test(
    TestSteelAugmentedDrives,
    "test_passive_damping_after_velocity_prescaling",
    test_passive_damping_after_velocity_prescaling,
    devices=devices,
)


add_function_test(
    TestSteelAugmentedDrives,
    "test_passive_damping_replay_after_timestep_change",
    test_passive_damping_replay_after_timestep_change,
    devices=devices,
)


DT_JOINT_FRICTION = 0.01


INERTIA = 0.5


FRICTION = 1.0


@unittest.skipUnless(wp.is_cuda_available(), "matrix-free joint friction requires CUDA")
class TestSteelJointFriction(unittest.TestCase):
    def test_sticks_below_breakaway_in_both_directions(self):
        """Hold hinge and slider DOFs at rest while the applied effort is below the friction."""
        efforts = (0.6 * FRICTION, -0.6 * FRICTION, 0.999 * FRICTION)
        for joint in ("revolute", "prismatic"):
            with self.subTest(joint=joint):
                qd = _run_friction(_worlds_model(joint, len(efforts)), effort=efforts, steps=50, dofs=len(efforts))
                np.testing.assert_allclose(qd, 0.0, atol=1.0e-6)

    def test_breakaway_accelerates_by_net_effort(self):
        """Accelerate at (effort - friction) / inertia once the effort exceeds the friction."""
        for joint, inertia in (("revolute", INERTIA), ("prismatic", 1.0)):
            with self.subTest(joint=joint):
                qd = _run_friction(_worlds_model(joint, 2), effort=(2.5, -2.5), steps=20, dofs=2)
                ramp = (2.5 - FRICTION) / inertia * DT_JOINT_FRICTION * np.arange(1, 21)
                np.testing.assert_allclose(qd, np.stack((ramp, -ramp), axis=1), rtol=1.0e-5, atol=1.0e-6)

    def test_sliding_decelerates_and_stops_without_chatter(self):
        """Decelerate at friction / inertia, stop at the predicted step and stay at rest."""
        qd = _run_friction(_worlds_model("revolute", 2), qd0=(1.0, -1.0), steps=80, dofs=2)
        stop_step = round(INERTIA / FRICTION / DT_JOINT_FRICTION)
        speed = np.maximum(1.0 - FRICTION / INERTIA * DT_JOINT_FRICTION * np.arange(1, 81), 0.0)
        np.testing.assert_allclose(qd, np.stack((speed, -speed), axis=1), atol=1.0e-5)
        np.testing.assert_allclose(qd[stop_step:], 0.0, atol=1.0e-6)
        for world, sign in ((0, 1.0), (1, -1.0)):
            moving = qd[:, world][np.abs(qd[:, world]) > 1.0e-6]
            self.assertTrue(np.all(np.sign(moving) == sign))

    def test_pendulum_dissipates_the_friction_work(self):
        """Lose mechanical energy at the rate of the friction torque times the swept angle."""
        mass, offset, inertia, friction, dt = 1.0, 0.3, 0.01, 0.1, 0.002
        losses = {}
        for enabled in (False, True):
            model = _pendulum_model(friction=friction, mass=mass, offset=offset, inertia=inertia)
            solver = _friction_solver(model, enable_joint_friction=enabled)
            states, control = [model.state(), model.state()], model.control()
            states[0].joint_q.assign([1.0])
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            q, qd = _advance_friction(solver, states, control, 300, dt)
            q = np.concatenate(([1.0], q))
            qd = np.concatenate(([0.0], qd))
            # Height of the center of mass below the pivot for a hinge about +y with the COM on +x.
            energy = 0.5 * (inertia + mass * offset**2) * qd**2 - mass * 9.81 * offset * np.sin(q)
            self.assertGreater(float(np.ptp(q)), 1.0)
            losses[enabled] = (float(energy[0] - energy[-1]), friction * float(np.sum(np.abs(np.diff(q)))))
        self.assertLess(abs(losses[False][0]), 0.01 * losses[True][1])
        np.testing.assert_allclose(losses[True][0], losses[True][1], rtol=0.05)

    def test_substeps_preserve_physical_result(self):
        """Scale the impulse bound with dt so substepping keeps the same physical trajectory."""
        model = _worlds_model("revolute", 2)
        for substeps in (1, 4):
            with self.subTest(substeps=substeps):
                dt = DT_JOINT_FRICTION / substeps
                # World 0 breaks away under effort, world 1 slides to rest.
                qd = _run_friction(model, effort=(2.5, 0.0), qd0=(0.0, 1.0), steps=60 * substeps, dt=dt, dofs=2)
                self.assertAlmostEqual(float(qd[20 * substeps - 1, 0]), 1.5 / INERTIA * 0.2, delta=1.0e-5)
                stop = int(np.argmax(np.abs(qd[:, 1]) < 1.0e-6)) + 1
                self.assertAlmostEqual(stop * dt, 0.5, delta=0.5 * dt)

    def test_d6_axes_are_independent_boxes(self):
        """Apply a separate box to each D6 axis, as MuJoCo does per DOF."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * INERTIA))
        cfg = newton.ModelBuilder.JointDofConfig
        joint = builder.add_joint_d6(
            -1,
            body,
            linear_axes=[cfg(axis=(1.0, 0.0, 0.0), friction=FRICTION, armature=0.0)],
            angular_axes=[cfg(axis=(0.0, 0.0, 1.0), friction=2.0 * FRICTION, armature=0.0)],
        )
        builder.add_articulation([joint])
        model = builder.finalize()
        qd = _run_friction(model, effort=(1.5, 1.5), steps=10, dofs=2)
        np.testing.assert_allclose(qd[-1], [0.5 * DT_JOINT_FRICTION * 10, 0.0], atol=1.0e-5)

    @requires(*MUJOCO_MODULES)
    def test_ball_axes_match_mujoco_frictionloss(self):
        """Box each BALL DOF separately, matching analytic sticking and SolverMuJoCo's frictionloss when sliding."""
        efforts = np.array([[0.6, -0.5, 0.9], [2.5, 0.0, 0.0], [0.0, -2.5, 0.3], [2.0, 1.8, 0.0]], dtype=np.float32)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in efforts:
            builder.add_world(_root_joint_builder("ball", friction=FRICTION))
        model = builder.finalize()
        qd = _run_friction(model, effort=efforts.ravel(), steps=20, dofs=efforts.size).reshape(20, -1, 3)
        sliding = np.abs(efforts) > FRICTION
        np.testing.assert_allclose(qd[:, ~sliding], 0.0, atol=1.0e-6)
        ramp = (2.5 - FRICTION) / INERTIA * DT_JOINT_FRICTION * np.arange(1, 21)
        np.testing.assert_allclose(qd[:, 1, 0], ramp, atol=1.0e-5)
        reference = newton.solvers.SolverMuJoCo(model, iterations=100, ls_iterations=50, cone="pyramidal")
        states, control = [model.state(), model.state()], model.control()
        control.joint_f.assign(efforts.ravel())
        qd_mujoco = _advance_friction(reference, states, control, 20)[1].reshape(20, -1, 3)
        # MuJoCo's soft friction creeps below breakaway, so compare the sliding DOFs only.
        np.testing.assert_allclose(qd[:, sliding], qd_mujoco[:, sliding], atol=1.0e-4)

    def test_locked_child_moves_with_composite_inertia(self):
        """Lock a stiff-friction child joint so the chain accelerates with its composite inertia."""
        length, mass = 0.4, 2.0
        model = _two_link_model(length=length, mass=mass, friction=(FRICTION, 50.0))
        qd = _run_friction(model, effort=(3.0, 0.0), steps=10, dofs=2)
        composite = 2.0 * INERTIA + mass * length**2
        np.testing.assert_allclose(
            qd[:, 0], (3.0 - FRICTION) / composite * DT_JOINT_FRICTION * np.arange(1, 11), rtol=1.0e-4
        )
        np.testing.assert_allclose(qd[:, 1], 0.0, atol=1.0e-5)

    def test_drive_settles_inside_friction_deadband(self):
        """Stop a PD-driven hinge where the drive effort falls inside the friction box."""
        ke, kd, target = 10.0, 2.0, 1.0
        for drive_mode in ("augmented", "rows"):
            with self.subTest(drive_mode=drive_mode):
                model = _single_dof_model("revolute", ke=ke, kd=kd)
                solver = _friction_solver(model, drive_mode=drive_mode, iterations=32)
                states, control = [model.state(), model.state()], model.control()
                control.joint_target_q.assign([target])
                q, qd = _advance_friction(solver, states, control, 400)
                self.assertLess(abs(float(qd[-1])), 1.0e-5)
                self.assertLessEqual(abs(float(q[-1]) - target), FRICTION / ke + 1.0e-3)
                self.assertGreater(abs(float(q[-1]) - target), 1.0e-2)
                reference = _friction_solver(model, drive_mode=drive_mode, iterations=32, enable_joint_friction=False)
                states = [model.state(), model.state()]
                q_free, _ = _advance_friction(reference, states, control, 400)
                self.assertAlmostEqual(float(q_free[-1]), target, delta=1.0e-3)

    def test_slider_stops_at_position_limit(self):
        """Combine friction deceleration with a position limit without violating the limit."""
        model = _single_dof_model("prismatic", limit=(-1.0, 0.1))
        solver = _friction_solver(model, enable_joint_limits=True)
        states, control = [model.state(), model.state()], model.control()
        states[0].joint_qd.assign([2.0])
        q, qd = _advance_friction(solver, states, control, 60)
        self.assertLess(float(np.max(q)), 0.1 + 1.0e-3)
        np.testing.assert_allclose(qd[-10:], 0.0, atol=1.0e-5)

    def test_velocity_limit_keeps_last_word(self):
        """Saturate breakaway acceleration at the joint velocity limit."""
        model = _single_dof_model("revolute", velocity_limit=1.0)
        for schedule in ("interleaved", "phased"):
            with self.subTest(schedule=schedule):
                solver = _friction_solver(model, enable_joint_velocity_limits=True, row_schedule=schedule)
                states, control = [model.state(), model.state()], model.control()
                control.joint_f.assign([10.0])
                _, qd = _advance_friction(solver, states, control, 20)
                self.assertLessEqual(float(np.max(qd)), 1.0 + 1.0e-5)
                self.assertAlmostEqual(float(qd[-1]), 1.0, delta=1.0e-5)

    def test_friction_and_ground_contact(self):
        """Hold a vertical slider against gravity, or let it fall onto the ground and rest, on both contact routes."""
        for response, (friction, falls) in itertools.product(("immediate", "colored"), ((15.0, False), (5.0, True))):
            with self.subTest(response=response, friction=friction):
                model = _vertical_slider_model(mass=1.0, half=0.1, friction=friction)
                pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
                contacts = pipeline.contacts()
                route = (
                    {"solve_mode": "colored", "articulated_contact_response": "propagation"}
                    if response == "colored"
                    else {"articulated_contact_response": response}
                )
                solver = _friction_solver(model, friction_anchor_beta=0.0, iterations=24, **route)
                states, control = [model.state(), model.state()], model.control()
                newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
                for _ in range(150):
                    pipeline.collide(states[0], contacts)
                    solver.step(states[0], states[1], control, contacts, DT_JOINT_FRICTION)
                    states.reverse()
                z = float(states[0].joint_q.numpy()[0])
                if falls:
                    self.assertAlmostEqual(z, -0.4, delta=5.0e-3)
                    count = int(contacts.rigid_contact_count.numpy()[0])
                    self.assertGreater(count, 0)
                    # Dense rows (0) on the immediate route, propagation rows (2) on the colored route.
                    expected_path = 0 if response == "immediate" else 2
                    np.testing.assert_array_equal(solver._contact_path.numpy()[:count], expected_path)
                else:
                    self.assertAlmostEqual(z, 0.0, delta=1.0e-5)
                self.assertLess(abs(float(states[0].joint_qd.numpy()[0])), 1.0e-3)

    def test_heterogeneous_worlds_match_isolated_worlds(self):
        """Solve per-world friction rows in worlds with different DOF counts and coefficients."""
        single = _single_dof_model("revolute")
        chain = _two_link_model(length=0.4, mass=2.0, friction=(FRICTION, 0.2))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(_single_dof_builder("revolute"))
        builder.add_world(_two_link_builder(length=0.4, mass=2.0, friction=(FRICTION, 0.2)))
        mixed = builder.finalize()
        effort = (2.5, 3.0, 0.1)
        qd_mixed = _run_friction(mixed, effort=effort, steps=20, dofs=3)
        np.testing.assert_allclose(qd_mixed[:, 0], _run_friction(single, effort=effort[0], steps=20), atol=1.0e-6)
        np.testing.assert_allclose(
            qd_mixed[:, 1:], _run_friction(chain, effort=effort[1:], steps=20, dofs=2), atol=1.0e-6
        )

    def test_zero_or_disabled_friction_matches_disabled_bitwise(self):
        """Keep zero coefficients, and disabled friction with nonzero coefficients, bit-identical to no friction."""
        trajectories = []
        for friction, enabled in (((0.0, 0.0), False), ((0.0, 0.0), True), ((FRICTION, FRICTION), False)):
            model = _two_link_model(length=0.4, mass=2.0, friction=friction, ke=20.0, kd=1.0)
            solver = _friction_solver(model, enable_joint_friction=enabled, enable_joint_limits=True)
            states, control = [model.state(), model.state()], model.control()
            states[0].joint_qd.assign([1.0, -2.0])
            control.joint_target_q.assign([0.3, -0.2])
            trajectories.append(_advance_friction(solver, states, control, 30))
        for trajectory in trajectories[1:]:
            np.testing.assert_array_equal(trajectory[0], trajectories[0][0])
            np.testing.assert_array_equal(trajectory[1], trajectories[0][1])

    def test_runtime_edits_take_effect(self):
        """Apply in-place edits and array replacement after notification."""
        model = _single_dof_model("revolute", friction=0.0)
        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        control.joint_f.assign([0.5])
        _, qd = _advance_friction(solver, states, control, 10)
        self.assertAlmostEqual(float(qd[-1]), 0.5 / INERTIA * 0.1, delta=1.0e-5)

        model.joint_friction.assign([FRICTION])
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        _, qd = _advance_friction(solver, states, control, 20)
        np.testing.assert_allclose(qd[-5:], 0.0, atol=1.0e-6)

        control.joint_f.assign([1.5])
        model.joint_friction = wp.array([2.0], dtype=wp.float32, device=model.device)
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        _, qd = _advance_friction(solver, states, control, 5)
        np.testing.assert_allclose(qd, 0.0, atol=1.0e-6)

    def test_strided_coefficients_are_read_by_stride(self):
        """Read strided coefficient views at construction and after notified replacement."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(2):
            builder.add_world(_single_dof_builder("revolute", friction=0.0))
        expected = np.array([1.5 / INERTIA * DT_JOINT_FRICTION, 0.5 / INERTIA * DT_JOINT_FRICTION], dtype=np.float32)
        for strided in (False, True):
            for when in ("construction", "replacement"):
                with self.subTest(strided=strided, when=when):
                    model = builder.finalize()
                    storage = wp.array([1.0, 99.0, 2.0, 99.0], dtype=wp.float32, device=model.device)
                    coefficients = (
                        storage[::2] if strided else wp.array([1.0, 2.0], dtype=wp.float32, device=model.device)
                    )
                    if when == "construction":
                        model.joint_friction = coefficients
                    solver = _friction_solver(model)
                    if when == "replacement":
                        model.joint_friction = coefficients
                        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
                    states, control = [model.state(), model.state()], model.control()
                    control.joint_f.fill_(2.5)
                    _, qd = _advance_friction(solver, states, control, 1)
                    np.testing.assert_allclose(qd, expected, atol=1.0e-6)

    def test_graph_replay_matches_eager_and_reads_edits(self):
        """Replay captured steps bit-identically and read in-place coefficient edits."""
        model = _single_dof_model("revolute")
        eager = _run_friction(model, effort=2.5, steps=16)

        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        # Friction holds the hinge exactly at rest while warming up kernels outside capture.
        _advance_friction(solver, states, control, 2)
        control.joint_f.assign([2.5])
        with wp.ScopedCapture(device=model.device) as capture:
            for _ in range(2):
                solver.step(states[0], states[1], control, None, DT_JOINT_FRICTION)
                solver.step(states[1], states[0], control, None, DT_JOINT_FRICTION)
        replayed = []
        for _ in range(4):
            wp.capture_launch(capture.graph)
            replayed.append(states[0].joint_qd.numpy()[0])
        np.testing.assert_array_equal(np.array(replayed, dtype=np.float32), eager[3::4])

        model.joint_friction.assign([3.0])
        before = float(states[0].joint_qd.numpy()[0])
        wp.capture_launch(capture.graph)
        self.assertAlmostEqual(
            float(states[0].joint_qd.numpy()[0]), before - 0.5 / INERTIA * 4 * DT_JOINT_FRICTION, delta=1.0e-5
        )

    def test_invalid_coefficients_build_no_rows(self):
        """Step an invalid coefficient written without a notification as frictionless and report it."""
        frictionless = _run_friction(_single_dof_model("revolute", friction=0.0), effort=2.5, steps=5)
        for value in (float("inf"), float("nan"), -1.0):
            with self.subTest(value=value):
                model = _single_dof_model("revolute", friction=0.0)
                solver = _friction_solver(model)
                states, control = [model.state(), model.state()], model.control()
                control.joint_f.assign([2.5])
                model.joint_friction.assign([value])
                _, qd = _advance_friction(solver, states, control, 5)
                np.testing.assert_array_equal(qd, frictionless)
                with self.assertRaisesRegex(RuntimeError, r"joint_friction was invalid at a step in worlds \[-1\]"):
                    solver.check_constraint_capacity()

    def test_finite_coefficient_with_unrepresentable_bound_still_sticks(self):
        """Keep the row of a finite coefficient whose impulse bound overflows to infinity."""
        model = _single_dof_model("revolute", friction=float(np.finfo(np.float32).max))
        np.testing.assert_array_equal(_run_friction(model, effort=2.5, steps=3, dt=2.0), 0.0)

    def test_captured_notify_replay_matches_eager(self):
        """Replay per-world friction writes, notify and steps bit-identically to the eager sequence."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(2):
            builder.add_world(_single_dof_builder("revolute", friction=0.0))
        rng = np.random.default_rng(4)
        coefficients = rng.uniform(0.0, 3.0, (4, 2)).astype(np.float32)
        runs = []
        for captured in (False, True):
            model = builder.finalize()
            solver = _friction_solver(model)
            states, control = [model.state(), model.state()], model.control()
            control.joint_f.assign([2.0, -2.0])
            states[0].joint_qd.assign([0.5, -0.5])
            _advance_friction(solver, states, control, 2)

            def episode(solver=solver, states=states, control=control):
                solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
                for _ in range(2):
                    solver.step(states[0], states[1], control, None, DT_JOINT_FRICTION)
                    solver.step(states[1], states[0], control, None, DT_JOINT_FRICTION)

            if captured:
                with wp.ScopedCapture(device=model.device) as capture:
                    episode()
            qd = []
            for row in coefficients:
                model.joint_friction.assign(row)
                if captured:
                    wp.capture_launch(capture.graph)
                else:
                    episode()
                qd.append(states[0].joint_qd.numpy().copy())
            solver.check_constraint_capacity()
            runs.append(np.array(qd))
        np.testing.assert_array_equal(runs[1], runs[0])

    def test_reset_starts_from_cold_rows(self):
        """Reproduce a fresh trajectory after a full or masked reset and state rewrite."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(2):
            builder.add_world(_single_dof_builder("revolute"))
        model = builder.finalize()
        fresh = _run_friction(model, qd0=(1.0, -1.0), effort=(0.2, -0.2), steps=20, dofs=2)
        for mask in (None, [True, True, False]):
            with self.subTest(mask=mask):
                solver = _friction_solver(model)
                states, control = [model.state(), model.state()], model.control()
                control.joint_f.assign([0.2, -0.2])
                states[0].joint_qd.assign([0.3, 0.7])
                _advance_friction(solver, states, control, 7)
                states[0].joint_q.zero_()
                states[0].joint_qd.assign([1.0, -1.0])
                world_mask = None if mask is None else wp.array(mask, dtype=wp.bool, device=model.device)
                solver.reset(states[0], world_mask=world_mask)
                _, qd = _advance_friction(solver, states, control, 20)
                np.testing.assert_array_equal(qd, fresh)

    def test_dense_row_overflow_is_reported(self):
        """Warn at construction when friction rows exceed the capacity in every step, and flag the worlds."""
        model = _two_link_model(length=0.4, mass=2.0, friction=(FRICTION, FRICTION))
        with self.assertWarnsRegex(newton.NewtonWarning, r"need at least 2 dense rows .* friction") as caught:
            solver = _friction_solver(model, articulation_constraint_max=1, warn_constraint_overflow=False)
        self.assertNotIn("limit", str(caught.warning))
        # Limit and friction rows together name both causes and both remedies.
        limited = _single_dof_model("revolute", limit=(-1.0, 1.0))
        with self.assertWarnsRegex(
            newton.NewtonWarning,
            r"3 dense rows .* position limits and positive joint friction .* joint_limit_activation_gap"
            r".* set joint_friction to zero",
        ):
            _friction_solver(
                limited, enable_joint_limits=True, articulation_constraint_max=2, warn_constraint_overflow=False
            )
        states, control = [model.state(), model.state()], model.control()
        _advance_friction(solver, states, control, 1)
        self.assertTrue(bool(solver.constraint_overflow.numpy()[0]))
        with self.assertRaisesRegex(RuntimeError, "dropped contacts or constraint rows"):
            solver.check_constraint_capacity()

    def test_sleeping_island_wakes_on_friction_edit(self):
        """Sleep a friction-held pendulum and wake it when its friction is lowered."""
        model = _pendulum_model(friction=5.0, fixed_base=True)
        solver = _friction_solver(model, enable_sleeping=True, sleep_quiet_time=0.05)
        states, control = [model.state(), model.state()], model.control()
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        _advance_friction(solver, states, control, 30)
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), [0, 0])
        model.joint_friction.assign([0.0])
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        _, qd = _advance_friction(solver, states, control, 3)
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), [1, 1])
        self.assertGreater(abs(float(qd[-1])), 1.0e-2)

    def test_schedules_routes_and_velocity_pass_agree(self):
        """Give the same analytic result on every supported schedule and contact route."""
        model = _single_dof_model("revolute")
        expected = (2.5 - FRICTION) / INERTIA * DT_JOINT_FRICTION * 10
        options = (
            {"row_schedule": "contact_then_internal"},
            {"row_schedule": "phased"},
            {"velocity_iterations": 2},
            {"contact_warmstart": True},
            {"drive_mode": "rows"},
            {"articulated_contact_response": "propagation"},
            {"solve_mode": "colored", "articulated_contact_response": "propagation"},
        )
        for kwargs in options:
            with self.subTest(**kwargs):
                solver = _friction_solver(model, **kwargs)
                if kwargs.get("solve_mode") == "colored":
                    self.assertTrue(solver._propagation_colored)
                states, control = [model.state(), model.state()], model.control()
                control.joint_f.assign([0.5])
                _, stick = _advance_friction(solver, states, control, 10)
                np.testing.assert_allclose(stick, 0.0, atol=1.0e-6)
                # Sticking leaves the hinge at rest, so the slide starts from the same state as a fresh run.
                control.joint_f.assign([2.5])
                _, slide = _advance_friction(solver, states, control, 10)
                self.assertAlmostEqual(float(slide[-1]), expected, delta=1.0e-5)

    def test_local_internal_fast_path_is_not_selected(self):
        """Keep enabled friction off the articulation-local solves.

        The selection tests of the paired factor-coordinate, sparse-diagonal and sparse-factor solves cover the others.
        """
        model = _arm_and_box_model()
        self.assertTrue(_friction_solver(model, enable_joint_friction=False)._local_internal_fast_path)
        self.assertFalse(_friction_solver(model)._local_internal_fast_path)

    def test_rejects_unsupported_configurations(self):
        """Raise for joint types, values and solver options the friction rows do not support."""
        # Point friction keeps contact_compliance from warning about friction patches first.
        for option, extra in (
            ("enable_bilateral_preelimination", {}),
            ("contact_compliance", {"friction_anchor_beta": 0.0}),
        ):
            with self.subTest(option=option), self.assertRaisesRegex(NotImplementedError, option):
                _friction_solver(_single_dof_model("revolute"), **{option: True}, **extra)
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite and non-negative"):
                _friction_solver(_single_dof_model("revolute", friction=value))
        with self.assertRaisesRegex(ValueError, r"joint_friction is nonzero on joint 0 \(FREE\)"):
            _friction_solver(_root_joint_model("free", friction=FRICTION))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        links = [builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * INERTIA)) for _ in range(2)]
        builder.add_articulation([builder.add_joint_revolute(-1, link, axis=newton.Axis.Z) for link in links])
        builder.add_joint_revolute(links[0], links[1], axis=newton.Axis.Z, friction=FRICTION)
        with self.assertRaisesRegex(ValueError, r"joint_friction is nonzero on joint 2 \(loop-closing joint\)"):
            _friction_solver(builder.finalize())
        # Joint-friction rows take a fourth row-type bit: at most 2**27 - 1 rows, rejected before allocation.
        with self.assertRaisesRegex(ValueError, "articulation_constraint_max must be at most 134217727"):
            _friction_solver(_single_dof_model("revolute"), articulation_constraint_max=134_217_728)

    def test_eager_notify_raises_after_applying_updates(self):
        """Raise from an eager notify after the other updates, and accept the next valid notify."""
        model = _root_joint_model("free", friction=0.0)
        solver = _friction_solver(model)
        model.joint_armature.fill_(0.3)
        model.joint_friction.fill_(FRICTION)
        with self.assertRaisesRegex(ValueError, "FREE"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        self.assertTrue(np.all(solver._joint_armature_device.numpy() == np.float32(0.3)))
        model.joint_friction.zero_()
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def test_captured_steps_flag_invalid_coefficients_until_repaired_and_reset(self):
        """Flag each invalid coefficient's world on replay, re-flag it after a reset until repaired, and reset per world."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_world(_single_dof_builder("revolute", friction=0.0))
        builder.add_world(_root_joint_builder("free", friction=0.0))
        builder.add_world(_single_dof_builder("revolute", friction=0.0))
        model = builder.finalize()
        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        _advance_friction(solver, states, control, 1)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.step(states[0], states[1], control, None, DT_JOINT_FRICTION)
        solver.check_constraint_capacity()
        # DOF 0 is world 0's hinge, DOFs 1-6 world 1's free joint and DOF 7 world 2's hinge.
        for dof, value, world in ((0, -1.0, 0), (7, float("nan"), 2), (1, 0.5, 1), (4, float("inf"), 1)):
            with self.subTest(dof=dof, value=value):
                friction = np.zeros(model.joint_dof_count, dtype=np.float32)
                friction[dof] = value
                model.joint_friction.assign(friction)
                wp.capture_launch(capture.graph)
                message = rf"joint_friction was invalid at a step in worlds \[{world}\]"
                with self.assertRaisesRegex(RuntimeError, message):
                    solver.check_constraint_capacity()
                # A reset clears the flag, and the next step flags the unrepaired coefficient again.
                solver.reset(states[0])
                solver.check_constraint_capacity()
                wp.capture_launch(capture.graph)
                with self.assertRaisesRegex(RuntimeError, message):
                    solver.check_constraint_capacity()
                model.joint_friction.zero_()
                wp.capture_launch(capture.graph)
                other = wp.array(np.arange(4) == (world + 1) % 3, dtype=wp.bool, device=model.device)
                solver.reset(states[0], world_mask=other)
                with self.assertRaisesRegex(RuntimeError, message):
                    solver.check_constraint_capacity()
                solver.reset(states[0])
                solver.check_constraint_capacity()
        with self.assertRaises(AttributeError):
            solver.enable_joint_friction = False

    def test_invalid_friction_flags_the_owning_world(self):
        """Attribute loop-closing and global DOFs to their entry of the status layout."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for link_count in (3, 0, 2):
            builder.begin_world()
            if link_count == 0:
                builder.add_shape_box(-1, hx=0.1, hy=0.1, hz=0.1)
            else:
                links = [builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3))) for _ in range(link_count)]
                joints = [builder.add_joint_revolute(-1, link, axis=newton.Axis.Y) for link in links]
                builder.add_articulation(joints)
                loop = builder.add_joint_ball(links[0], links[-1])
            builder.end_world()
        global_link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        builder.add_articulation([builder.add_joint_revolute(-1, global_link, axis=newton.Axis.Y)])
        model = builder.finalize()
        joint_qd_start = model.joint_qd_start.numpy()
        dofs = {name: int(joint_qd_start[joint]) for name, joint in (("loop", loop), ("chain", joints[1]))}
        dofs["global"] = int(joint_qd_start[model.joint_count - 1])
        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        for name, value, world in (("loop", 0.5, 2), ("chain", -1.0, 2), ("global", -1.0, -1)):
            with self.subTest(dof=name):
                friction = np.zeros(model.joint_dof_count, dtype=np.float32)
                friction[dofs[name]] = value
                model.joint_friction.assign(friction)
                _advance_friction(solver, states, control, 1)
                with self.assertRaisesRegex(RuntimeError, rf"worlds \[{world}\]"):
                    solver.check_constraint_capacity()
                model.joint_friction.zero_()
                solver.reset(states[0])


LOAD_COEFFICIENT = 0.1


INERTIA_LOAD = 0.01


INVALID_LOAD_FRICTION = (
    r"Model\.joint_friction or steel:joint_friction_load_coefficient was invalid at a step in worlds \[-1\]"
)


ARM_LENGTH = 0.3


GRAVITY = 9.81


@unittest.skipUnless(wp.is_cuda_available(), "matrix-free joint friction requires CUDA")
class TestSteelJointFrictionLoad(unittest.TestCase):
    def test_sticks_and_slides_by_transmitted_load(self):
        """Hold while tau <= c (m g + tau) and slide against that bound, as PhysX's coefficient law does."""
        mass = 1.0
        for ratio in (0.5, 1.0, 1.5, 4.0):
            with self.subTest(ratio=ratio):
                effort = ratio * LOAD_COEFFICIENT * mass * GRAVITY
                friction = _hinge_friction(_lateral_hinge_model(mass), effort)
                expected = min(effort, LOAD_COEFFICIENT * (mass * GRAVITY + effort))
                self.assertAlmostEqual(friction, expected, delta=1.0e-3 * expected)

    def test_load_is_taken_about_the_child_com(self):
        """Leave out the moment of the reaction about the joint anchor: a COM offset along the axis changes nothing."""
        effort = 2.0 * LOAD_COEFFICIENT * GRAVITY
        centered = _hinge_friction(_lateral_hinge_model(1.0), effort)
        offset = _hinge_friction(_lateral_hinge_model(1.0, axial_offset=0.3), effort)
        self.assertAlmostEqual(offset, centered, delta=1.0e-4)

    def test_joint_effort_loads_its_own_friction(self):
        """Without gravity, the bound is the coefficient times the joint's own applied effort."""
        model = _lateral_hinge_model(1.0, gravity=0.0)
        for effort in (0.5, 2.0):
            with self.subTest(effort=effort):
                self.assertAlmostEqual(_hinge_friction(model, effort), LOAD_COEFFICIENT * effort, delta=1.0e-4)

    def test_load_includes_the_child_subtree(self):
        """Carry the weight and moment of bodies welded below the child."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
        SolverSteel.register_custom_attributes(builder)
        link = builder.add_link(mass=0.4, inertia=wp.mat33(np.eye(3) * INERTIA_LOAD))
        tip = builder.add_link(mass=0.6, inertia=wp.mat33(np.eye(3) * INERTIA_LOAD))
        hinge = builder.add_joint_revolute(
            -1, link, axis=(0.0, 1.0, 0.0), parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity())
        )
        weld = builder.add_joint_fixed(link, tip, parent_xform=wp.transform((0.0, 0.2, 0.0), wp.quat_identity()))
        builder.add_articulation([hinge, weld])
        model = builder.finalize()
        _load_coefficient(model).fill_(LOAD_COEFFICIENT)
        solver = _friction_solver(model)
        _advance_hinge(solver, model, 0.0, 1)
        # The tip's weight adds to F and, through its 0.2 m offset, a moment about the link COM to T.
        expected = LOAD_COEFFICIENT * ((0.4 + 0.6) * GRAVITY + 0.6 * GRAVITY * 0.2)
        self.assertAlmostEqual(float(solver._joint_friction_total.numpy()[0]), expected, delta=1.0e-4)

    def test_ball_axes_use_the_shared_load(self):
        """Give each BALL axis the bound of the joint's load: stick below it and slide above it."""
        coefficient = LOAD_COEFFICIENT
        weight = GRAVITY
        for scale, sticks in ((0.5, True), (3.0, False)):
            with self.subTest(scale=scale):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
                SolverSteel.register_custom_attributes(builder)
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * INERTIA_LOAD))
                builder.add_articulation([builder.add_joint_ball(-1, body)])
                model = builder.finalize()
                _load_coefficient(model).fill_(coefficient)
                solver = _friction_solver(model)
                effort = scale * coefficient * weight
                _, qd = _advance_hinge(solver, model, effort, 5, dofs=3)
                # The bound c (m g + |tau|) holds tau = 0.5 c m g per axis and lets 3 c m g slide.
                if sticks:
                    np.testing.assert_allclose(qd, 0.0, atol=1.0e-6)
                else:
                    bound = coefficient * (weight + np.sqrt(3.0) * effort)
                    expected = (effort - bound) / INERTIA_LOAD * DT_JOINT_FRICTION * 5
                    np.testing.assert_allclose(qd[-1], expected, rtol=1.0e-3)

    def test_moving_joint_with_a_weak_drive_is_stopped(self):
        """Decelerate a spinning hinge by c m g / I in one step, however weak its drive, as PhysX does."""
        for ke in (0.0, 1.0e-6):
            with self.subTest(ke=ke):
                model = _lateral_hinge_model(1.0, ke=ke)
                solver = _friction_solver(model, drive_mode="rows")
                states, control = [model.state(), model.state()], model.control()
                states[0].joint_qd.fill_(1.0)
                _, qd = _advance_friction(solver, states, control, 2)
                expected = 1.0 - LOAD_COEFFICIENT * GRAVITY / INERTIA_LOAD * DT_JOINT_FRICTION
                self.assertAlmostEqual(float(qd[0]), expected, delta=1.0e-4)
                self.assertAlmostEqual(float(qd[1]), 0.0, delta=1.0e-4)

    def test_zero_coefficients_match_unregistered_bitwise(self):
        """Keep a model with registered zero coefficients bit-identical to one without the attribute."""
        runs = []
        for registered in (False, True):
            model = _payload_hinge_model(2.0, coefficient=0.0 if registered else None, ground=True, boxes=3)
            solver = _friction_solver(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
            self.assertFalse(solver._joint_friction_load_active)
            observables = solver.observables({SolverBase.ObservableKind.BODY_PARENT_F})
            pipeline = newton.CollisionPipeline(
                model, deterministic=wp.DeterministicMode.RUN_TO_RUN, rigid_contact_max=64
            )
            runs.append(
                (*_advance_hinge(solver, model, 0.2, 30, observables, pipeline), observables.body_parent_f.numpy())
            )
        for unregistered, registered in zip(*runs, strict=True):
            np.testing.assert_array_equal(unregistered, registered)

    def test_deterministic_runs_are_bitwise_identical(self):
        """Reproduce a contact-loaded hinge bit for bit under deterministic=True."""
        runs = []
        for _ in range(2):
            model = _payload_hinge_model(2.0, ground=True, boxes=6)
            solver = _friction_solver(
                model, deterministic=wp.DeterministicMode.RUN_TO_RUN, articulation_constraint_max=64
            )
            pipeline = newton.CollisionPipeline(
                model, deterministic=wp.DeterministicMode.RUN_TO_RUN, rigid_contact_max=256
            )
            q, qd = _advance_hinge(solver, model, 0.5, 40, None, pipeline)
            runs.append((q, qd, solver._joint_friction_total.numpy()))
        self.assertGreater(float(runs[0][2][0]), 0.0)
        for first, second in zip(*runs, strict=True):
            np.testing.assert_array_equal(first, second)

    def test_graph_replay_matches_eager(self):
        """Replay captured steps bit-identically to eager stepping, also after an in-place coefficient edit."""
        model = _lateral_hinge_model(1.0)
        effort = 2.0 * LOAD_COEFFICIENT * GRAVITY
        flags = newton.ModelFlags.JOINT_DOF_PROPERTIES
        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        control.joint_f.fill_(effort)
        _, eager = _advance_friction(solver, states, control, 10)
        # The larger coefficient makes the sliding hinge stick, so a replay that missed the edit diverges.
        _load_coefficient(model).fill_(4.0 * LOAD_COEFFICIENT)
        solver.notify_model_changed(flags)
        _, eager_edited = _advance_friction(solver, states, control, 2)
        _load_coefficient(model).fill_(LOAD_COEFFICIENT)
        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        control.joint_f.fill_(effort)
        _advance_friction(solver, states, control, 2)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.step(states[0], states[1], control, None, DT_JOINT_FRICTION)
            solver.step(states[1], states[0], control, None, DT_JOINT_FRICTION)
        replayed = []
        for _ in range(4):
            wp.capture_launch(capture.graph)
            replayed.append(states[0].joint_qd.numpy()[0])
        _load_coefficient(model).fill_(4.0 * LOAD_COEFFICIENT)
        solver.notify_model_changed(flags)
        wp.capture_launch(capture.graph)
        replayed.append(states[0].joint_qd.numpy()[0])
        self.assertLess(abs(float(eager_edited[1])), abs(float(eager[-1])))
        np.testing.assert_array_equal(np.array(replayed, dtype=np.float32), [*eager[3::2], eager_edited[1]])

    def test_coefficient_edits_apply_at_the_next_step(self):
        """Use the coefficient current at the step."""
        model = _lateral_hinge_model(1.0)
        solver = _friction_solver(model)
        states, control = [model.state(), model.state()], model.control()
        effort = 0.5 * LOAD_COEFFICIENT * GRAVITY
        control.joint_f.fill_(effort)
        _, qd = _advance_friction(solver, states, control, 3)
        np.testing.assert_allclose(qd, 0.0, atol=1.0e-6)
        _load_coefficient(model).zero_()
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        _, qd = _advance_friction(solver, states, control, 1)
        self.assertAlmostEqual(float(qd), effort / INERTIA_LOAD * DT_JOINT_FRICTION, delta=1.0e-5)

    def test_rejects_invalid_coefficients(self):
        """Raise for invalid coefficients, unsupported joints and enabling the mode after construction."""
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite and non-negative"):
                _friction_solver(_lateral_hinge_model(1.0, coefficient=value))
        model = _lateral_hinge_model(1.0, coefficient=0.0)
        solver = _friction_solver(model)
        _load_coefficient(model).fill_(LOAD_COEFFICIENT)
        with self.assertRaisesRegex(ValueError, "zero at construction"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        builder = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(builder)
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * INERTIA))
        builder.add_articulation([builder.add_joint_free(body)])
        free = builder.finalize()
        _load_coefficient(free).fill_(LOAD_COEFFICIENT)
        with self.assertRaisesRegex(
            ValueError, r"steel:joint_friction_load_coefficient is nonzero on joint 0 \(FREE\)"
        ):
            _friction_solver(free)

    def test_invalid_coefficient_edits_flag_the_world(self):
        """Flag a step that reads an invalid coefficient, also when the mode was off at construction."""
        for coefficient, edit in (
            (LOAD_COEFFICIENT, float("nan")),
            (LOAD_COEFFICIENT, float("inf")),
            (0.0, LOAD_COEFFICIENT),
        ):
            with self.subTest(coefficient=coefficient, edit=edit):
                model = _lateral_hinge_model(1.0, coefficient=coefficient)
                solver = _friction_solver(model)
                states, control = [model.state(), model.state()], model.control()
                _advance_friction(solver, states, control, 1)
                solver.check_constraint_capacity()
                _load_coefficient(model).fill_(edit)
                _advance_friction(solver, states, control, 1)
                with self.assertRaisesRegex(RuntimeError, INVALID_LOAD_FRICTION):
                    solver.check_constraint_capacity()

    def test_overflowing_load_term_keeps_the_row(self):
        """Saturate a finite coefficient whose load term overflows float32 instead of dropping its row."""
        model = _lateral_hinge_model(1.0, coefficient=1.0e38)
        solver = _friction_solver(model)
        _, qd = _advance_hinge(solver, model, 1.0, 3)
        np.testing.assert_allclose(qd, 0.0, atol=1.0e-6)
        self.assertTrue(np.isfinite(solver._joint_friction_total.numpy()[0]))
        solver.check_constraint_capacity()

    def test_invalid_coefficient_leaves_the_constant_friction(self):
        """Keep the constant friction row of a DOF whose load coefficient was edited to an invalid value."""
        builder = _lateral_hinge_builder(1.0)
        builder.joint_friction = [0.5 * GRAVITY * LOAD_COEFFICIENT]
        model = builder.finalize()
        _load_coefficient(model).fill_(LOAD_COEFFICIENT)
        solver = _friction_solver(model)
        effort = 0.3 * LOAD_COEFFICIENT * GRAVITY
        for value in (float("inf"), float("nan"), -1.0):
            with self.subTest(value=value):
                _load_coefficient(model).fill_(value)
                _, qd = _advance_hinge(solver, model, effort, 3)
                np.testing.assert_allclose(qd, 0.0, atol=1.0e-6)

    def test_invalid_friction_keeps_no_row_with_a_load_coefficient(self):
        """Build no row for an infinite joint_friction even when a load coefficient applies."""
        model = _lateral_hinge_model(1.0)
        solver = _friction_solver(model)
        model.joint_friction.fill_(float("inf"))
        effort = 0.5 * LOAD_COEFFICIENT * GRAVITY
        _, qd = _advance_hinge(solver, model, effort, 1)
        self.assertAlmostEqual(float(qd), effort / INERTIA_LOAD * DT_JOINT_FRICTION, delta=1.0e-5)
        self.assertEqual(float(solver._joint_friction_total.numpy()[0]), float("inf"))
        with self.assertRaisesRegex(RuntimeError, INVALID_LOAD_FRICTION):
            solver.check_constraint_capacity()

    def test_rejects_wrong_shape_replacement(self):
        """Raise before any launch when a coefficient array is replaced with a wrong shape."""
        flags = newton.ModelFlags.JOINT_DOF_PROPERTIES
        for name, count, at_step in (
            ("joint_friction", 0, False),
            ("joint_friction", 2, True),
            ("joint_friction_load_coefficient", 2, False),
            ("joint_friction_load_coefficient", 0, True),
        ):
            label = name if name == "joint_friction" else f"steel:{name}"
            with self.subTest(name=name, count=count, at_step=at_step):
                model = _lateral_hinge_model(1.0)
                solver = _friction_solver(model)
                owner = model if name == "joint_friction" else model.steel
                setattr(owner, name, wp.full(count, 0.5, dtype=wp.float32, device=model.device))
                with self.assertRaisesRegex(ValueError, rf"{label} has shape \({count},\), expected \(1,\)"):
                    if at_step:
                        states, control = [model.state(), model.state()], model.control()
                        _advance_friction(solver, states, control, 1)
                    else:
                        solver.notify_model_changed(flags)

    def test_unregistered_coefficient_notifies_and_steps(self):
        """Notify eagerly and under capture, and step, without the coefficient attribute."""
        model = _payload_hinge_model(2.0, coefficient=None)
        solver = _friction_solver(model)
        flags = newton.ModelFlags.JOINT_DOF_PROPERTIES
        solver.notify_model_changed(flags)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.notify_model_changed(flags)
        wp.capture_launch(capture.graph)
        _advance_hinge(solver, model, 0.2, 2)
        solver.check_constraint_capacity()

    @requires("pxr.Usd")
    def test_usd_reads_only_the_steel_coefficient(self):
        """Import the authored Steel coefficient and leave physxJoint:jointFriction unmapped."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.Scene.Define(stage, "/physicsScene")
        authored = (
            ("steel", "newton:steel:jointFrictionLoadCoefficient", 0.3),
            ("physx", "physxJoint:jointFriction", 0.5),
        )
        for i, (name, attribute, value) in enumerate(authored):
            body = UsdGeom.Cube.Define(stage, f"/World/{name}")
            body.AddTranslateOp().Set((2.0 * i, 0.0, 1.0))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(1.0)
            mass.CreateDiagonalInertiaAttr((0.1, 0.1, 0.1))
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/{name}_hinge")
            joint.CreateBody1Rel().SetTargets([body.GetPath()])
            joint.CreateAxisAttr("Y")
            joint.CreateLocalPos0Attr((2.0 * i, 0.0, 1.0))
            joint.GetPrim().CreateAttribute(attribute, Sdf.ValueTypeNames.Float).Set(value)
        builder = newton.ModelBuilder()
        SolverSteel.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()
        coefficients = dict(zip(model.joint_label, _load_coefficient(model).numpy().tolist(), strict=True))
        self.assertAlmostEqual(coefficients["/World/steel_hinge"], 0.3, places=6)
        self.assertEqual(coefficients["/World/physx_hinge"], 0.0)

    def test_disabled_friction_ignores_coefficients(self):
        """Leave the coefficients unused when enable_joint_friction is off."""
        model = _lateral_hinge_model(1.0)
        effort = 0.5 * LOAD_COEFFICIENT * GRAVITY
        _, qd = _advance_hinge(_friction_solver(model, enable_joint_friction=False), model, effort, 5)
        np.testing.assert_allclose(qd, effort / INERTIA_LOAD * DT_JOINT_FRICTION * np.arange(1, 6), rtol=1.0e-4)


def _friction_solver(model, **overrides):
    options = {"enable_joint_limits": False, "enable_joint_friction": True, "iterations": 16}
    options.update(overrides)
    solver = SolverSteel(model, **options)
    solver._rigid_body_angular_damping.zero_()
    return solver


def _advance_friction(solver, states, control, steps, dt=DT_JOINT_FRICTION):
    q, qd = [], []
    for _ in range(steps):
        states[0].clear_forces()
        solver.step(states[0], states[1], control, None, dt)
        states.reverse()
        q.append(states[0].joint_q.numpy().copy())
        qd.append(states[0].joint_qd.numpy().copy())
    return np.squeeze(np.array(q)), np.squeeze(np.array(qd))


def _run_friction(model, *, effort=0.0, qd0=0.0, steps, dt=DT_JOINT_FRICTION, dofs=1, **overrides):
    solver = _friction_solver(model, **overrides)
    states, control = [model.state(), model.state()], model.control()
    states[0].joint_qd.assign(np.broadcast_to(np.asarray(qd0, dtype=np.float32), (dofs,)).copy())
    control.joint_f.assign(np.broadcast_to(np.asarray(effort, dtype=np.float32), (dofs,)).copy())
    return _advance_friction(solver, states, control, steps, dt)[1]


def _single_dof_builder(joint, *, friction=FRICTION, ke=0.0, kd=0.0, limit=None, velocity_limit=None):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * INERTIA))
    kwargs = {"friction": friction, "armature": 0.0, "target_ke": ke, "target_kd": kd}
    if limit is not None:
        kwargs.update(limit_lower=limit[0], limit_upper=limit[1])
    if velocity_limit is not None:
        kwargs["velocity_limit"] = velocity_limit
    if joint == "revolute":
        index = builder.add_joint_revolute(-1, body, axis=(0.0, 0.0, 1.0), **kwargs)
    else:
        index = builder.add_joint_prismatic(-1, body, axis=(1.0, 0.0, 0.0), **kwargs)
    builder.add_articulation([index])
    return builder


def _single_dof_model(joint, **kwargs):
    return _single_dof_builder(joint, **kwargs).finalize()


def _worlds_model(joint, world_count, **kwargs):
    """Replicate the single-DOF fixture so independent cases share one solver."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(world_count):
        builder.add_world(_single_dof_builder(joint, **kwargs))
    return builder.finalize()


def _two_link_builder(*, length, mass, friction, ke=0.0, kd=0.0):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.eye(3) * INERTIA)
    first = builder.add_link(mass=mass, inertia=inertia)
    second = builder.add_link(mass=mass, inertia=inertia)
    common = {"axis": (0.0, 0.0, 1.0), "armature": 0.0, "target_ke": ke, "target_kd": kd}
    j0 = builder.add_joint_revolute(-1, first, friction=friction[0], limit_lower=-2.0, limit_upper=2.0, **common)
    j1 = builder.add_joint_revolute(
        first,
        second,
        parent_xform=wp.transform((length, 0.0, 0.0), wp.quat_identity()),
        friction=friction[1],
        limit_lower=-2.0,
        limit_upper=2.0,
        **common,
    )
    builder.add_articulation([j0, j1])
    return builder


def _two_link_model(**kwargs):
    return _two_link_builder(**kwargs).finalize()


def _vertical_slider_model(*, mass, half, friction):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * 0.01))
    builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=(0.0, 0.0, 1.0),
        parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
        friction=friction,
        armature=0.0,
    )
    builder.add_articulation([joint])
    return builder.finalize()


def _pendulum_model(*, friction, mass=1.0, offset=0.3, inertia=0.01, fixed_base=False):
    """Hinge about +y with the center of mass on the link's +x axis, optionally below a fixed base link."""
    builder = newton.ModelBuilder()
    pivot = wp.transform((0.0, 0.0, 1.0), wp.quat_identity())
    joints = []
    parent = -1
    if fixed_base:
        # A fixed root anchors the island so it may sleep.
        parent = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        joints.append(builder.add_joint_fixed(-1, parent, parent_xform=pivot))
        pivot = wp.transform_identity()
    body = builder.add_link(mass=mass, com=wp.vec3(offset, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * inertia))
    joints.append(
        builder.add_joint_revolute(
            parent, body, parent_xform=pivot, axis=(0.0, 1.0, 0.0), friction=friction, armature=0.0
        )
    )
    builder.add_articulation(joints)
    return builder.finalize()


def _root_joint_builder(joint, *, friction):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * INERTIA))
    index = builder.add_joint_ball(-1, body) if joint == "ball" else builder.add_joint_free(body)
    builder.add_articulation([index])
    builder.joint_friction = [friction] * len(builder.joint_friction)
    return builder


def _root_joint_model(joint, *, friction):
    return _root_joint_builder(joint, friction=friction).finalize()


def _lateral_hinge_builder(mass, *, axial_offset=0.0, inertia=INERTIA_LOAD, gravity=GRAVITY, ke=0.0, kd=0.0):
    """Horizontal hinge about y with its COM on the axis, so gravity loads it without a torque about the axis."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
    SolverSteel.register_custom_attributes(builder)
    body = builder.add_link(mass=mass, com=wp.vec3(0.0, axial_offset, 0.0), inertia=wp.mat33(np.eye(3) * inertia))
    joint = builder.add_joint_revolute(
        -1,
        body,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
        friction=0.0,
        armature=0.0,
        target_ke=ke,
        target_kd=kd,
        effort_limit=1.0 if ke or kd else 1.0e6,
    )
    builder.add_articulation([joint])
    return builder


def _lateral_hinge_model(mass, *, coefficient=LOAD_COEFFICIENT, **kwargs):
    model = _lateral_hinge_builder(mass, **kwargs).finalize()
    _load_coefficient(model).fill_(coefficient)
    return model


def _hinge_friction(model, effort, steps=20):
    """Return tau - I * alpha of a single hinge driven by a constant effort, from its late-step acceleration."""
    _, qd = _advance_hinge(_friction_solver(model), model, effort, steps)
    axis_inertia = float(model.body_inertia.numpy()[0][1][1])
    return effort - axis_inertia * float(qd[-1] - qd[-11]) / (10 * DT_JOINT_FRICTION)


def _payload_hinge_builder(mass, *, ground=False, boxes=0, register=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
    if register:
        SolverSteel.register_custom_attributes(builder)
    body = builder.add_link(mass=mass, com=wp.vec3(ARM_LENGTH, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * 0.01))
    joint = builder.add_joint_revolute(
        -1,
        body,
        axis=(0.0, 0.0, 1.0),
        parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
        friction=0.0,
        armature=0.0,
    )
    builder.add_articulation([joint])
    if ground:
        # A massless plate under the payload carries the boxes resting on it.
        plate = newton.ModelBuilder.ShapeConfig(density=0.0)
        builder.add_shape_box(
            body, xform=wp.transform((ARM_LENGTH, 0.0, -0.02), wp.quat_identity()), hx=0.15, hy=0.15, hz=0.02, cfg=plate
        )
        for i in range(boxes):
            box = builder.add_body(
                xform=wp.transform((ARM_LENGTH + 0.08 * (i % 3 - 1), 0.08 * (i // 3) - 0.04, 0.53), wp.quat_identity())
            )
            builder.add_shape_box(box, hx=0.03, hy=0.03, hz=0.03)
    return builder


def _payload_hinge_model(mass, *, coefficient=LOAD_COEFFICIENT, ground=False, boxes=0):
    if coefficient is None:
        return _payload_hinge_builder(mass, ground=ground, boxes=boxes, register=False).finalize()
    model = _payload_hinge_builder(mass, ground=ground, boxes=boxes).finalize()
    _load_coefficient(model)[:1].fill_(coefficient)
    return model


def _load_coefficient(model):
    return model.steel.joint_friction_load_coefficient


def _advance_hinge(solver, model, effort, steps, observables=None, pipeline=None, dofs=1):
    states, control = [model.state(), model.state()], model.control()
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control.joint_f.fill_(effort)
    contacts = None if pipeline is None else pipeline.contacts()
    q, qd = [], []
    for _ in range(steps):
        states[0].clear_forces()
        if pipeline is not None:
            pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, DT_JOINT_FRICTION, observables=observables)
        states.reverse()
        q.append(states[0].joint_q.numpy().copy())
        qd.append(states[0].joint_qd.numpy().copy())
    return np.squeeze(np.array(q)[:, :dofs]), np.squeeze(np.array(qd)[:, :dofs])


def _arm_and_box_model():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    link = builder.add_link(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(link, hx=0.2, hy=0.05, hz=0.05)
    joint = builder.add_joint_revolute(
        -1, link, axis=(0.0, 1.0, 0.0), parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()), friction=0.1
    )
    builder.add_articulation([joint])
    box = builder.add_body(xform=wp.transform((0.6, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    return builder.finalize()


_TETHER_ANCHOR = np.array((0.0, 0.0, 1.0))
# Solver options of each articulated solve; the colored row solve is CUDA-only.
_TETHER_MODES = {
    "immediate": {"articulated_contact_response": "immediate"},
    "propagation": {"articulated_contact_response": "propagation"},
    "colored": {"solve_mode": "colored", "articulated_contact_response": "propagation"},
}
# The anchor distance curves within a step; a short step keeps the Baumgarte lag of the row small.
_TETHER_DT = 1.0 / 480.0


def _build_tether(device, *, start, lower=-1.0, upper=-1.0, velocity=(0.0, 0.0, 0.0), gravity=True):
    """Build a 1 kg weight on a root DISTANCE joint anchored at ``_TETHER_ANCHOR``; return ``(model, body)``."""
    builder = _tether_builder(start=start, lower=lower, upper=upper, velocity=velocity, gravity=gravity)
    return builder.finalize(device=device), 0


def _tether_builder(*, start, lower=-1.0, upper=-1.0, velocity=(0.0, 0.0, 0.0), gravity=True):
    """Return a builder holding a 1 kg weight on a root DISTANCE joint anchored at ``_TETHER_ANCHOR``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81 if gravity else 0.0))
    weight = builder.add_link(
        xform=wp.transform(wp.vec3(*start), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3)
    )
    joint = builder.add_joint_distance(
        -1,
        weight,
        parent_xform=wp.transform(wp.vec3(*_TETHER_ANCHOR), wp.quat_identity()),
        min_distance=lower,
        max_distance=upper,
    )
    builder.add_articulation([joint])
    # The builder starts a DISTANCE joint at the anchor; place the weight at ``start``.
    builder.joint_q[0:3] = list(np.array(start) - _TETHER_ANCHOR)
    builder.joint_qd[0:3] = list(velocity)
    return builder


def _tether_distances(model, body, steps, *, capture=False, **solver_kwargs):
    """Step ``model`` and return the weight's distance from the anchor after every step, or every second captured step."""
    solver = SolverSteel(model, **solver_kwargs)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    graph = None
    if capture:
        # Two steps per graph return the result to state_0.
        with wp.ScopedCapture(device=model.device) as tape:
            solver.step(state_0, state_1, control, None, _TETHER_DT)
            solver.step(state_1, state_0, control, None, _TETHER_DT)
        graph = tape.graph
    distances = []
    for _ in range(steps // 2 if capture else steps):
        if graph is not None:
            wp.capture_launch(graph)
        else:
            solver.step(state_0, state_1, control, None, _TETHER_DT)
            state_0, state_1 = state_1, state_0
        distances.append(float(np.linalg.norm(state_0.body_q.numpy()[body, :3] - _TETHER_ANCHOR)))
    return np.array(distances)


def test_distance_joint_max_holds_a_falling_weight(test, device):
    """Hold a slack tether's weight within ``max_distance`` once it falls taut, and leave it free without limits."""
    model, body = _build_tether(device, start=(0.3, 0.0, 0.9), upper=0.4)
    # The colored row solve is CUDA-only.
    modes = ("immediate", "propagation", "colored") if wp.get_device(device).is_cuda else ("immediate", "propagation")
    for mode in modes:
        with test.subTest(mode=mode):
            distances = _tether_distances(model, body, 240, enable_joint_limits=True, **_TETHER_MODES[mode])
            test.assertLess(distances.max(), 0.4 + 1.0e-3)
            test.assertGreater(distances.max(), 0.4 - 1.0e-3)
    # Joint limits are opt-in for DISTANCE joints as for every other joint.
    with test.assertWarnsRegex(newton.NewtonWarning, IGNORED_JOINT_LIMITS_WARNING):
        test.assertGreater(_tether_distances(model, body, 240)[-1], 1.0)


def test_ignored_limits_warning_counts_root_distance_bounds(test, device):
    """Count a root DISTANCE joint whose bounds ``enable_joint_limits=True`` enforces in the ignored-limits warning."""
    for lower, upper, kinematic, count in (
        (0.1, 1.0, False, 1),
        (-1.0, 0.0, False, 1),
        (0.1, -1.0, False, 1),
        (-1.0, -1.0, False, 0),
        (0.0, MAXVAL, False, 0),
        (0.1, 1.0, True, 0),
    ):
        with test.subTest(lower=lower, upper=upper, kinematic=kinematic):
            builder = _tether_builder(start=(0.3, 0.0, 1.0), lower=lower, upper=upper, gravity=False)
            if kinematic:
                builder.body_flags[0] = int(BodyFlags.KINEMATIC)
            model = builder.finalize(device=device)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                SolverSteel(model)
            ignored = [str(w.message) for w in caught if IGNORED_JOINT_LIMITS_WARNING in str(w.message)]
            test.assertEqual(len(ignored), min(count, 1), ignored)
            if count:
                test.assertIn(f"of {count} joint DOF(s)", ignored[0])


def test_distance_joint_min_holds_an_approaching_weight(test, device):
    """Stop a weight moving toward the anchor at ``min_distance``."""
    model, body = _build_tether(device, start=(0.3, 0.0, 1.0), lower=0.2, velocity=(-1.0, 0.0, 0.0), gravity=False)
    distances = _tether_distances(model, body, 120, enable_joint_limits=True)
    test.assertGreater(distances.min(), 0.2 - 1.0e-3)


def test_taut_distance_joint_swings_like_a_pendulum(test, device):
    """Swing a taut tether released horizontally to the bottom at the speed ``sqrt(2 g L)`` of a pendulum."""
    length = 0.4
    model, body = _build_tether(device, start=(length, 0.0, 1.0), upper=length)
    solver = SolverSteel(model, enable_joint_limits=True)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    lowest_z, bottom_speed, max_length_error = np.inf, 0.0, 0.0
    # A quarter period of a 0.4 m pendulum released at 90 degrees is about 0.37 s.
    for _ in range(240):
        solver.step(state_0, state_1, control, None, _TETHER_DT)
        state_0, state_1 = state_1, state_0
        position = state_0.body_q.numpy()[body, :3]
        max_length_error = max(max_length_error, abs(float(np.linalg.norm(position - _TETHER_ANCHOR)) - length))
        if position[2] < lowest_z:
            lowest_z = float(position[2])
            bottom_speed = float(np.linalg.norm(state_0.body_qd.numpy()[body, :3]))
    test.assertLess(max_length_error, 1.0e-3)
    test.assertAlmostEqual(lowest_z, 1.0 - length, delta=1.0e-3)
    test.assertAlmostEqual(bottom_speed, np.sqrt(2.0 * 9.81 * length), delta=0.03 * np.sqrt(2.0 * 9.81 * length))


def test_distance_joint_below_a_link_is_rejected(test, device):
    """Reject DISTANCE limits on a joint below another link, and build the model without limits."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    arm = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    weight = builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-4))
    joints = [
        builder.add_joint_revolute(-1, arm, axis=newton.Axis.Z),
        builder.add_joint_distance(arm, weight, max_distance=0.1),
    ]
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(NotImplementedError, "DISTANCE joint limits only on a joint from the world"):
        SolverSteel(model, enable_joint_limits=True)
    SolverSteel(model)

    # A jointless parent is a fixed frame, but its DISTANCE joint is still a joint below a body.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    anchor = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    weight = builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-4))
    builder.add_articulation([builder.add_joint_distance(anchor, weight, max_distance=0.1)])
    model = builder.finalize(device=device)
    with test.assertRaisesRegex(NotImplementedError, "DISTANCE joint limits only on a joint from the world"):
        SolverSteel(model, enable_joint_limits=True)
    SolverSteel(model)


def test_distance_joint_bounds_are_read_every_step(test, device):
    """Build no rows for negative bounds, and enforce a bound set in place after construction."""
    model, body = _build_tether(device, start=(0.3, 0.0, 0.9))
    solver = SolverSteel(model, enable_joint_limits=True, joint_limit_activation_gap=float("inf"))
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, control, None, _TETHER_DT)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 0)
    upper = model.joint_limit_upper.numpy()
    upper[0] = 0.4
    model.joint_limit_upper.assign(upper)
    state_0, state_1 = state_1, state_0
    distances = []
    for _ in range(120):
        solver.step(state_0, state_1, control, None, _TETHER_DT)
        state_0, state_1 = state_1, state_0
        distances.append(float(np.linalg.norm(state_0.body_q.numpy()[body, :3] - _TETHER_ANCHOR)))
    test.assertLess(max(distances), 0.4 + 1.0e-3)


def test_distance_row_is_the_anchor_distance_rate(test, device):
    """Give both bound rows ``J qd`` the anchor's rate along the predicted end-of-step separation, from forward
    kinematics with offset frames."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    child = builder.add_link(mass=0.7, com=wp.vec3(-0.1, 0.05, 0.03), inertia=wp.mat33(np.eye(3) * 0.1))
    parent_xform = wp.transform((0.4, -0.1, 1.2), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.6))
    child_xform = wp.transform((0.12, 0.08, -0.04), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.4))
    joint = builder.add_joint_distance(
        -1, child, parent_xform=parent_xform, child_xform=child_xform, min_distance=0.1, max_distance=0.2
    )
    builder.add_articulation([joint])
    builder.joint_q[0:3] = [0.3, -0.2, 0.1]
    builder.joint_q[3:7] = list(wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, -1.0)), 0.7))
    builder.joint_qd[:] = [0.5, -0.4, 0.3, 0.7, -0.2, 0.6]
    model = builder.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=True, joint_limit_activation_gap=float("inf"))
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    body_q, body_qd = state_0.body_q.numpy()[child], state_0.body_qd.numpy()[child]
    pose = wp.transform(wp.vec3(*body_q[:3]), wp.quat(*body_q[3:]))
    p_a = np.array(wp.transform_get_translation(parent_xform))
    p_c = np.array(wp.transform_point(pose, wp.transform_get_translation(child_xform)))
    center = np.array(wp.transform_point(pose, wp.vec3(*model.body_com.numpy()[child])))
    v_c = body_qd[:3] + np.cross(body_qd[3:], p_c - center)
    dt = 0.01
    n = (p_c - p_a) / np.linalg.norm(p_c - p_a)
    n_end = (p_c - p_a + dt * v_c) / np.linalg.norm(p_c - p_a + dt * v_c)
    solver.step(state_0, state_1, model.control(), None, dt)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 2)
    J = solver._J_by_size[6].numpy()[0, :2]
    qd = state_0.joint_qd.numpy()
    test.assertAlmostEqual(float(J[0] @ qd), float(n_end @ v_c), delta=1.0e-5)
    test.assertAlmostEqual(float(J[1] @ qd), -float(n_end @ v_c), delta=1.0e-5)
    test.assertGreater(float(np.linalg.norm(n_end - n)), 1.0e-3)


def test_captured_distance_joint_limit_matches_eager_steps(test, device):
    """Replay a captured graph of DISTANCE limit rows like eager steps, through the fall onto the cap."""
    model, body = _build_tether(device, start=(0.3, 0.0, 0.9), upper=0.4)
    # The weight falls taut after about 0.18 s.
    eager = _tether_distances(model, body, 240, enable_joint_limits=True)
    captured = _tether_distances(model, body, 240, capture=True, enable_joint_limits=True)
    test.assertLess(captured.max(), 0.4 + 1.0e-3)
    test.assertGreater(captured.max(), 0.4 - 1.0e-3)
    np.testing.assert_allclose(captured, eager[1::2], atol=1.0e-6)


def test_zero_min_distance_is_no_bound(test, device):
    """Let a weight pass through the anchor with ``min_distance=0``, as with no lower bound."""
    distances = {}
    for lower in (0.0, -1.0):
        model, body = _build_tether(
            device, start=(0.1, 0.0, 1.0), lower=lower, velocity=(-1.0, 0.0, 0.0), gravity=False
        )
        distances[lower] = _tether_distances(model, body, 120, enable_joint_limits=True)
    np.testing.assert_array_equal(distances[0.0], distances[-1.0])
    test.assertAlmostEqual(distances[0.0][-1], 120 * _TETHER_DT - 0.1, delta=1.0e-4)


def test_zero_max_distance_holds_the_anchors_together(test, device):
    """Hold coincident anchors together under gravity and a transverse push with ``max_distance=0``."""
    model, body = _build_tether(device, start=tuple(_TETHER_ANCHOR), upper=0.0, velocity=(0.0, 0.5, 0.2))
    modes = ("immediate", "propagation", "colored") if wp.get_device(device).is_cuda else ("immediate", "propagation")
    for mode in modes:
        with test.subTest(mode=mode):
            distances = _tether_distances(model, body, 120, enable_joint_limits=True, **_TETHER_MODES[mode])
            test.assertLess(distances.max(), 1.0e-5)
    # A zero maximum overrides a positive minimum, so coincident anchors stay together.
    model, body = _build_tether(device, start=tuple(_TETHER_ANCHOR), lower=0.005, upper=0.0, gravity=False)
    test.assertLess(_tether_distances(model, body, 10, enable_joint_limits=True).max(), 1.0e-6)


def test_positive_max_distance_caps_any_push_from_coincident_anchors(test, device):
    """Stop a weight pushed from coincident anchors at a 5 mm ``max_distance`` along every axis and a diagonal."""
    cap, speed = 0.005, 4.0
    directions = [np.eye(3)[axis] * sign for axis in range(3) for sign in (1.0, -1.0)]
    directions.append(np.ones(3) / np.sqrt(3.0))
    for direction in directions:
        with test.subTest(direction=direction.tolist()):
            model, body = _build_tether(
                device, start=tuple(_TETHER_ANCHOR), upper=cap, velocity=tuple(speed * direction), gravity=False
            )
            distances = _tether_distances(model, body, 10, enable_joint_limits=True)
            test.assertLess(distances.max(), cap + 1.0e-5)


def test_distance_bounds_hold_a_push_through_or_across_the_anchor(test, device):
    """Hold 5 mm bounds when one step carries the weight through the parent anchor or across the bound."""
    cap = 0.005
    # Crossing within the first step, head-on and oblique; a tangential push at the cap, alone and with a lower
    # bound active in the same step; an inward oblique push with equal bounds; and a lower bound that stops a
    # crossing on the near side.
    cases = [
        ((0.001, 0.0, 0.0), (-4.0, 0.0, 0.0), -1.0, cap),
        ((0.001, 0.0, 0.0), (-4.0, 1.0, 0.0), -1.0, cap),
        ((cap, 0.0, 0.0), (0.0, 4.0, 0.0), -1.0, cap),
        ((cap, 0.0, 0.0), (0.0, 4.0, 0.0), 0.0049, cap),
        ((cap, 0.0, 0.0), (0.0, 4.0, 0.0), cap, cap),
        ((cap, 0.0, 0.0), (-1.732, 1.0, 0.0), cap, cap),
        ((0.003, 0.0, 0.0), (-4.0, 0.0, 0.0), 0.002, -1.0),
    ]
    for offset, velocity, lower, upper in cases:
        with test.subTest(offset=offset, velocity=velocity, lower=lower, upper=upper):
            model, body = _build_tether(
                device, start=tuple(_TETHER_ANCHOR + offset), lower=lower, upper=upper, velocity=velocity, gravity=False
            )
            distances = _tether_distances(model, body, 10, enable_joint_limits=True)
            if upper >= 0.0:
                test.assertLess(distances.max(), upper + 1.0e-5)
            if lower > 0.0:
                test.assertGreater(distances.min(), lower - 1.0e-5)
    # The lower bound stops the crossing on the near side of the anchor, at +2 mm along x.
    model, _ = _build_tether(
        device,
        start=tuple(_TETHER_ANCHOR + np.array((0.003, 0.0, 0.0))),
        lower=0.002,
        velocity=(-4.0, 0.0, 0.0),
        gravity=False,
    )
    solver = SolverSteel(model, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, model.control(), None, _TETHER_DT)
    np.testing.assert_allclose(state_1.joint_q.numpy()[0:3], (0.002, 0.0, 0.0), atol=1.0e-6)


def test_equal_distance_bounds_on_a_step_through_the_anchor(test, device):
    """Hold equal 5 mm bounds when one step would carry the weight through the parent anchor."""
    cap = 0.005
    model, body = _build_tether(
        device,
        start=tuple(_TETHER_ANCHOR + np.array((cap, 0.0, 0.0))),
        lower=cap,
        upper=cap,
        velocity=(-4.0, 4.0, 0.0),
        gravity=False,
    )
    distances = _tether_distances(model, body, 10, enable_joint_limits=True)
    # The rows alone end the first step 8.92 mm from the anchor.
    np.testing.assert_allclose(distances, cap, atol=1.0e-6)


def _struck_tether_distances(device, *, com, inertia, striker_velocity, steps=12):
    """Strike a 1 kg weight resting on a 5 mm cap with a frictionless 1 kg sphere; return its anchor distances."""
    cap, radius = 0.005, 0.01
    direction = np.array(striker_velocity) / np.linalg.norm(striker_velocity)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    weight = builder.add_link(
        xform=wp.transform(wp.vec3(cap, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        com=wp.vec3(*com),
        inertia=wp.mat33(np.eye(3) * inertia),
    )
    builder.add_articulation([builder.add_joint_distance(-1, weight, max_distance=cap)])
    builder.joint_q[0:3] = [cap, 0.0, 0.0]
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.0)
    builder.add_shape_sphere(weight, radius=radius, cfg=cfg)
    start = np.array((cap, 0.0, 0.0)) - direction * (2.0 * radius + 1.0e-4)
    striker = builder.add_body(
        xform=wp.transform(wp.vec3(*start), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3) * 4.0e-5)
    )
    builder.add_shape_sphere(striker, radius=radius, cfg=cfg)
    # The striker's free joint is the last one; its linear velocity comes first.
    builder.joint_qd[builder.joint_qd_start[-1] : builder.joint_qd_start[-1] + 3] = list(striker_velocity)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=True)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    distances, rates = [], []
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, _TETHER_DT)
        state_0, state_1 = state_1, state_0
        distances.append(float(np.linalg.norm(state_0.joint_q.numpy()[0:3])))
        rates.append(float(state_0.joint_qd.numpy()[1]))
    return np.array(distances), np.array(rates)


def test_contact_push_holds_max_distance(test, device):
    """Hold a 5 mm cap against a same-step contact push, sideways, inward through the anchor, and on an offset COM."""
    cap = 0.005
    # Without the end-of-step projection these end the first step at 6.48, 11.6 and 9.77 mm.
    cases = {
        "sideways": ((0.0, 0.0, 0.0), 1.0e-3, (0.0, 4.0, 0.0)),
        "inward": ((0.0, 0.0, 0.0), 1.0e-3, (-16.0, 0.0, 0.0)),
        "offset_com": ((0.1, 0.0, 0.0), 4.0e-5, (0.0, 4.0, 0.0)),
    }
    for name, (com, inertia, striker_velocity) in cases.items():
        with test.subTest(case=name):
            distances, sideways = _struck_tether_distances(
                device, com=com, inertia=inertia, striker_velocity=striker_velocity
            )
            test.assertLess(distances.max(), cap + 1.0e-6)
            if name == "sideways":
                test.assertGreater(sideways[0], 1.0)


def test_offset_com_holds_distance_bounds(test, device):
    """Hold a zero and a 5 mm ``max_distance`` for a body whose COM is 0.1 m from the anchor."""
    for cap in (0.0, 0.005):
        with test.subTest(cap=cap):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(mass=1.0, com=wp.vec3(0.1, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * 1.0e-3))
            builder.add_articulation([builder.add_joint_distance(-1, body, max_distance=cap)])
            builder.joint_qd[0:3] = list(4.0 * np.ones(3) / np.sqrt(3.0))
            model = builder.finalize(device=device)
            solver = SolverSteel(model, enable_joint_limits=True)
            state_0, state_1, control = model.state(), model.state(), model.control()
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            distances = []
            for _ in range(120):
                solver.step(state_0, state_1, control, None, _TETHER_DT)
                state_0, state_1 = state_1, state_0
                distances.append(float(np.linalg.norm(state_0.joint_q.numpy()[0:3])))
            test.assertTrue(np.isfinite(distances).all())
            # The rows alone reach 0.95 mm from the zero cap and 12.9 mm from the 5 mm one.
            test.assertLess(max(distances), cap + 1.0e-6)
    # An anchor that starts 1.4 m out, spinning about an anisotropic inertia, ends the first step on the cap.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, com=wp.vec3(0.1, 0.0, 0.0), inertia=wp.mat33(np.diag([1.0e-4, 1.0e-3, 1.0e-3])))
    builder.add_articulation([builder.add_joint_distance(-1, body, max_distance=0.005)])
    builder.joint_q[0:3] = [1.0, 1.0, 0.0]
    builder.joint_qd[3:6] = [10.0, 0.0, 0.0]
    model = builder.finalize(device=device)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    SolverSteel(model, enable_joint_limits=True).step(state_0, state_1, model.control(), None, _TETHER_DT)
    test.assertAlmostEqual(float(np.linalg.norm(state_1.joint_q.numpy()[0:3])), 0.005, delta=1.0e-6)


def test_distance_bounds_hold_a_tree_without_energy_gain(test, device):
    """Hold a 5 mm cap on a spinning offset-COM root with a spinning hinged child, without adding kinetic energy."""
    cap = 0.005
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(mass=1.0, com=wp.vec3(0.1, 0.0, 0.0), inertia=wp.mat33(np.diag([5.0e-4, 1.0e-3, 1.4e-3])))
    child = builder.add_link(mass=0.5, com=wp.vec3(0.1, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * 1.0e-3))
    joints = [
        builder.add_joint_distance(-1, root, max_distance=cap),
        builder.add_joint_revolute(root, child, axis=newton.Axis.Z),
    ]
    builder.add_articulation(joints)
    builder.joint_qd[0:6] = [0.0, 4.0, 1.0, 10.0, 0.0, 3.0]
    builder.joint_qd[6] = 20.0
    model = builder.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=True)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy()

    def kinetic_energy(state):
        energy = 0.0
        for body, (pose, twist) in enumerate(zip(state.body_q.numpy(), state.body_qd.numpy(), strict=True)):
            rotation = np.array(wp.quat_to_matrix(wp.quat(*pose[3:]))).reshape(3, 3)
            world_inertia = rotation @ inertia[body] @ rotation.T
            energy += 0.5 * mass[body] * twist[:3] @ twist[:3] + 0.5 * twist[3:] @ world_inertia @ twist[3:]
        return energy

    initial_energy, distances, energies = kinetic_energy(state_0), [], []
    for _ in range(240):
        solver.step(state_0, state_1, control, None, _TETHER_DT)
        state_0, state_1 = state_1, state_0
        distances.append(float(np.linalg.norm(state_0.joint_q.numpy()[0:3])))
        energies.append(kinetic_energy(state_0))
    test.assertTrue(np.isfinite(distances).all() and np.isfinite(energies).all())
    # The rows alone reach 1.77 mm past the cap.
    test.assertLess(max(distances), cap + 1.0e-6)
    test.assertLess(max(energies), initial_energy * (1.0 + 1.0e-4))


def test_coincident_anchors_keep_the_start_direction_in_place(test, device):
    """Restore a minimum distance along the start-of-step direction, also when the input and output states alias."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    joint = builder.add_joint_distance(-1, body, min_distance=0.0625, max_distance=-1.0)
    builder.add_articulation([joint])
    # With no activation gap the row stays off, and one step carries the anchor exactly onto the parent anchor.
    builder.joint_q[0:3] = [0.0, 0.125, 0.0]
    builder.joint_qd[0:3] = [0.0, -16.0, 0.0]
    model = builder.finalize(device=device)

    def steel(view):
        return SolverSteel(view, enable_joint_limits=True, joint_limit_activation_gap=0.0)

    for layout in ("separate", "aliased", "coupled", "coupled_in_place"):
        with test.subTest(layout=layout):
            state_0 = model.state()
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            state_1 = state_0 if layout == "aliased" else model.state()
            if layout.startswith("coupled"):
                entry = SolverCoupled.Entry(
                    "steel", steel, bodies=[body], joints=[joint], in_place=layout == "coupled_in_place"
                )
                solver = SolverCoupled(model, [entry])
            else:
                solver = steel(model)
            solver.step(state_0, state_1, model.control(), None, 1.0 / 128.0)
            np.testing.assert_allclose(state_1.joint_q.numpy()[0:3], (0.0, 0.0625, 0.0), atol=1.0e-6)


def _distance_root_with_closure(device, *, kinematic_parent, enabled):
    """A body 20 mm past a 5 mm DISTANCE cap, closed by a BALL joint to the world or a kinematic body."""
    start = 0.02
    child_anchor = np.array([0.0, 0.0, -0.2])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent = -1
    if kinematic_parent:
        parent = builder.add_body(is_kinematic=True)
        builder.add_shape_box(parent, hx=0.03, hy=0.03, hz=0.03)
    body = builder.add_link(mass=1.0, com=wp.vec3(0.05, 0.0, -0.1), inertia=wp.mat33(np.eye(3) * 1.0e-3))
    root = builder.add_joint_distance(-1, body, max_distance=0.005)
    builder.add_articulation([root])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
        closure = builder.add_joint_ball(
            parent,
            body,
            parent_xform=wp.transform(wp.vec3(*(child_anchor + np.array([0.0, start, 0.0]))), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*child_anchor), wp.quat_identity()),
            enabled=enabled,
        )
    q = builder.joint_q_start[root]
    builder.joint_q[q : q + 3] = [0.0, start, 0.0]
    model = builder.finalize(device=device)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    return model, closure, slice(q, q + 3), state_0, state_1


def _set_closure_enabled(model, closure, enabled):
    flags = model.joint_enabled.numpy()
    flags[closure] = enabled
    model.joint_enabled.assign(flags)


def test_disabled_prescribed_closure_leaves_the_distance_root_projected(test, device):
    """Project a DISTANCE root onto its cap only while its closure to the world or a kinematic body is disabled."""
    cap = 0.005
    for kinematic_parent, enabled_at_build in itertools.product((False, True), (False, True)):
        with test.subTest(kinematic_parent=kinematic_parent, enabled_at_build=enabled_at_build):
            model, closure, q, state_0, state_1 = _distance_root_with_closure(
                device, kinematic_parent=kinematic_parent, enabled=enabled_at_build
            )
            solver = SolverSteel(model, enable_joint_limits=True)
            # Every step starts from the same state, 20 mm out; the rows alone end it 17 mm out.
            for enabled in (enabled_at_build, not enabled_at_build, enabled_at_build):
                _set_closure_enabled(model, closure, enabled)
                solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
                solver.step(state_0, state_1, model.control(), None, _TETHER_DT)
                distance = float(np.linalg.norm(state_1.joint_q.numpy()[q]))
                if enabled:
                    test.assertGreater(distance, 0.015)
                else:
                    test.assertAlmostEqual(distance, cap, delta=1.0e-6)


def test_captured_closure_release_leaves_the_distance_root_projected(test, device):
    """Follow in-place edits of a closure's enabled flag between replays of one captured step."""
    model, closure, q, state_0, state_1 = _distance_root_with_closure(device, kinematic_parent=False, enabled=True)
    solver = SolverSteel(model, enable_joint_limits=True)
    control = model.control()
    solver.step(state_0, state_1, control, None, _TETHER_DT)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_0, state_1, control, None, _TETHER_DT)
    for enabled in (False, True, False):
        _set_closure_enabled(model, closure, enabled)
        wp.capture_launch(capture.graph)
        distance = float(np.linalg.norm(state_1.joint_q.numpy()[q]))
        if enabled:
            test.assertGreater(distance, 0.015)
        else:
            test.assertAlmostEqual(distance, 0.005, delta=1.0e-6)


def test_kinematic_distance_root_gets_no_limit_rows(test, device):
    """Leave a kinematic DISTANCE root's dynamic child untouched, and bound the root once it turns dynamic."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(is_kinematic=True, mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    child = builder.add_link(mass=0.5, com=wp.vec3(0.1, 0.0, 0.0), inertia=wp.mat33(np.eye(3) * 1.0e-3))
    joints = [
        builder.add_joint_distance(-1, root, max_distance=0.005),
        builder.add_joint_revolute(root, child, axis=newton.Axis.Z),
    ]
    builder.add_articulation(joints)
    # The root sits on the cap and its prescribed velocity is tangent to it.
    builder.joint_q[0:3] = [0.005, 0.0, 0.0]
    builder.joint_qd[0:3] = [0.0, 4.0, 0.0]
    model = builder.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=True)
    observables = solver.observables({SolverBase.ObservableKind.BODY_PARENT_F})
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    def distance_row_count():
        # The hinge's default limits are 1e10 away; only the DISTANCE row has a millimeter gap.
        phi = solver._phi.numpy()[0, : int(solver._constraint_count.numpy()[0])]
        return int(np.count_nonzero(np.abs(phi) < 1.0))

    solver.step(state_0, state_1, control, None, _TETHER_DT, observables=observables)
    test.assertEqual(distance_row_count(), 0)
    test.assertEqual(float(state_1.joint_qd.numpy()[6]), 0.0)
    np.testing.assert_array_equal(observables.body_parent_f.numpy()[child], 0.0)
    # A kinematic root placed past the cap stays where it is put.
    joint_q = state_0.joint_q.numpy()
    joint_q[0:3] = [0.01, 0.0, 0.0]
    state_0.joint_q.assign(joint_q)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, control, None, _TETHER_DT)
    np.testing.assert_allclose(state_1.joint_q.numpy()[0:3], (0.01, 0.0, 0.0), atol=1.0e-7)
    # The kinematic mask is read every step, so a root made dynamic gets its limit row.
    flags = model.body_flags.numpy()
    flags[root] = int(BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    solver.step(state_0, state_1, control, None, _TETHER_DT)
    test.assertEqual(distance_row_count(), 1)
    test.assertAlmostEqual(float(np.linalg.norm(state_1.joint_q.numpy()[0:3])), 0.005, delta=1.0e-6)


def test_distance_rows_count_toward_the_capacity_warning(test, device):
    """Warn at construction when a bounded DISTANCE joint's rows alone exceed ``articulation_constraint_max``, and
    not for a kinematic root, which gets no rows."""
    model, _ = _build_tether(device, start=(0.3, 0.0, 1.0), lower=0.1, upper=0.5)
    with test.assertWarnsRegex(newton.NewtonWarning, r"need at least 2 dense rows"):
        SolverSteel(
            model, enable_joint_limits=True, joint_limit_activation_gap=float("inf"), articulation_constraint_max=1
        )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(is_kinematic=True, mass=1.0, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    child = builder.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 1.0e-3))
    joints = [
        builder.add_joint_distance(-1, root, max_distance=0.0),
        builder.add_joint_revolute(root, child, axis=newton.Axis.Z),
    ]
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        # A finite gap leaves only the zero cap's six rows, which a kinematic root never builds.
        SolverSteel(model, enable_joint_limits=True, joint_limit_activation_gap=0.1, articulation_constraint_max=1)


def test_multi_world_distance_limits_match_single_worlds(test, device):
    """Match each world of a mixed batch to its own single-world run, bitwise across two ``RUN_TO_RUN`` runs."""
    worlds = [
        {"start": (0.3, 0.0, 0.9), "upper": 0.4},
        {"start": (0.3, 0.0, 1.0), "lower": 0.2, "velocity": (-1.0, 0.0, 0.0)},
        {"start": (0.4, 0.0, 1.0), "lower": 0.4, "upper": 0.4},
        {"start": (0.3, 0.0, 0.9)},
    ]
    options = {"enable_joint_limits": True, "deterministic": wp.DeterministicMode.RUN_TO_RUN}
    scene = newton.ModelBuilder()
    for world in worlds:
        scene.add_world(_tether_builder(**world))
    model = scene.finalize(device=device)

    def run():
        solver = SolverSteel(model, **options)
        state_0, state_1, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        distances = []
        for _ in range(120):
            solver.step(state_0, state_1, control, None, _TETHER_DT)
            state_0, state_1 = state_1, state_0
            distances.append(np.linalg.norm(state_0.body_q.numpy()[:, :3] - _TETHER_ANCHOR, axis=1))
        return state_0.body_q.numpy(), np.array(distances)

    batched, distances = run()
    rerun, rerun_distances = run()
    np.testing.assert_array_equal(rerun, batched)
    np.testing.assert_array_equal(rerun_distances, distances)
    # Each bounded world holds its bounds over the whole run; the unbounded one falls past the other worlds' cap.
    test.assertLess(distances[:, 0].max(), 0.4 + 1.0e-3)
    test.assertGreater(distances[:, 1].min(), 0.2 - 1.0e-3)
    np.testing.assert_allclose(distances[:, 2], 0.4, atol=1.0e-3)
    test.assertGreater(distances[-1, 3], 0.4 + 0.05)
    for i, world in enumerate(worlds):
        with test.subTest(world=i):
            single, body = _build_tether(device, **world)
            expected = _tether_distances(single, body, 120, **options)[-1]
            test.assertAlmostEqual(float(distances[-1, i]), expected, delta=1.0e-6)


class TestSteelDistanceJointLimits(unittest.TestCase):
    """DISTANCE joint ``min_distance`` / ``max_distance`` as joint-limit rows on the anchor distance."""


for _name, _func in (
    ("test_distance_joint_max_holds_a_falling_weight", test_distance_joint_max_holds_a_falling_weight),
    (
        "test_ignored_limits_warning_counts_root_distance_bounds",
        test_ignored_limits_warning_counts_root_distance_bounds,
    ),
    ("test_distance_joint_min_holds_an_approaching_weight", test_distance_joint_min_holds_an_approaching_weight),
    ("test_taut_distance_joint_swings_like_a_pendulum", test_taut_distance_joint_swings_like_a_pendulum),
    ("test_distance_joint_below_a_link_is_rejected", test_distance_joint_below_a_link_is_rejected),
    ("test_distance_joint_bounds_are_read_every_step", test_distance_joint_bounds_are_read_every_step),
    ("test_distance_row_is_the_anchor_distance_rate", test_distance_row_is_the_anchor_distance_rate),
    ("test_zero_min_distance_is_no_bound", test_zero_min_distance_is_no_bound),
    ("test_zero_max_distance_holds_the_anchors_together", test_zero_max_distance_holds_the_anchors_together),
    (
        "test_positive_max_distance_caps_any_push_from_coincident_anchors",
        test_positive_max_distance_caps_any_push_from_coincident_anchors,
    ),
    (
        "test_distance_bounds_hold_a_push_through_or_across_the_anchor",
        test_distance_bounds_hold_a_push_through_or_across_the_anchor,
    ),
    (
        "test_equal_distance_bounds_on_a_step_through_the_anchor",
        test_equal_distance_bounds_on_a_step_through_the_anchor,
    ),
    ("test_contact_push_holds_max_distance", test_contact_push_holds_max_distance),
    ("test_offset_com_holds_distance_bounds", test_offset_com_holds_distance_bounds),
    ("test_distance_bounds_hold_a_tree_without_energy_gain", test_distance_bounds_hold_a_tree_without_energy_gain),
    (
        "test_coincident_anchors_keep_the_start_direction_in_place",
        test_coincident_anchors_keep_the_start_direction_in_place,
    ),
    (
        "test_disabled_prescribed_closure_leaves_the_distance_root_projected",
        test_disabled_prescribed_closure_leaves_the_distance_root_projected,
    ),
    ("test_kinematic_distance_root_gets_no_limit_rows", test_kinematic_distance_root_gets_no_limit_rows),
    ("test_distance_rows_count_toward_the_capacity_warning", test_distance_rows_count_toward_the_capacity_warning),
    ("test_multi_world_distance_limits_match_single_worlds", test_multi_world_distance_limits_match_single_worlds),
):
    add_function_test(TestSteelDistanceJointLimits, _name, _func, devices=get_test_devices())
for _name, _func in (
    ("test_captured_distance_joint_limit_matches_eager_steps", test_captured_distance_joint_limit_matches_eager_steps),
    (
        "test_captured_closure_release_leaves_the_distance_root_projected",
        test_captured_closure_release_leaves_the_distance_root_projected,
    ),
):
    add_function_test(TestSteelDistanceJointLimits, _name, _func, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main()
