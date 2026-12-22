# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Loop closures, mimic joints, pre-elimination, springs, free roots and resets of SolverSteel."""

import contextlib
import functools
import inspect
import itertools
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.core.types import MAXVAL
from newton._src.solvers.steel import kernels as steel_kernels
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.kernels import (
    CONNECT_MAX_ROWS,
    CONNECT_ROW_REL_TOL,
    PGS_CONSTRAINT_TYPE_CONNECT,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    integrate_generalized_joints,
    rebasis_connect_rows_for_size,
    remove_free_root_transport_from_qdd,
    update_qdd_from_velocity,
)
from newton.solvers import SolverFeatherstone, SolverSteel
from newton.tests.steel._fixtures import (
    _CHILD_ANCHORS,
    _REL_P,
    _build_carried_load,
    _build_four_bar,
    _build_two_revolute_chain,
    _loop_anchor_gap,
    _tree,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _run(device, steps: int = 720, crank_target: float = 0.6, **solver_kwargs):
    builder = _build_four_bar()
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.1, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = crank_target
    control.joint_target_q.assign(targets)
    dt = 1.0 / 240.0
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    return solver, model, state_0


def _build_interleaved_four_bar():
    """Four-bar tree, then a free-jointed object articulation, then the closure BALL joint.

    Importers that parse equalities after the scene tree append loop joints last, so the
    closure falls into a later articulation's joint range.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    z0 = 0.6
    crank = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(crank, hx=0.02, hy=0.02, hz=0.1)
    j_crank = b.add_joint_revolute(
        parent=-1,
        child=crank,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
    )
    coupler = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0 - 0.2), wp.quat_identity()))
    b.add_shape_box(coupler, hx=0.2, hy=0.02, hz=0.02)
    j_coupler = b.add_joint_revolute(
        parent=crank,
        child=coupler,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    rocker = b.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(rocker, hx=0.02, hy=0.02, hz=0.1)
    j_rocker = b.add_joint_revolute(
        parent=-1,
        child=rocker,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.4, 0.0, z0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
    )
    b.add_articulation([j_crank, j_coupler, j_rocker], label="four_bar")

    body = b.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    b.add_shape_sphere(body, radius=0.05)
    j_free = b.add_joint_free(child=body)
    b.add_articulation([j_free], label="free_object")

    b.add_joint_ball(
        parent=coupler,
        child=rocker,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    b.joint_target_ke[0] = 50.0
    b.joint_target_kd[0] = 5.0
    b.joint_target_mode[0] = int(newton.JointTargetMode.POSITION)
    return b


def _build_standalone_world_root():
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    articulated = b.add_link()
    b.add_shape_box(articulated, hx=0.05, hy=0.05, hz=0.1)
    tree_joint = b.add_joint_revolute(parent=-1, child=articulated, axis=newton.Axis.Y)
    b.add_articulation([tree_joint], label="articulated")
    standalone = b.add_link()
    b.add_shape_box(standalone, hx=0.05, hy=0.05, hz=0.1)
    standalone_joint = b.add_joint_fixed(parent=-1, child=standalone)
    return b, standalone_joint


def test_loop_joint_presence_is_stable(test, device):
    """Keep a trailing BALL loop joint out of the tree solve without destabilizing it."""
    _, _, state = _run(device, steps=120, crank_target=0.0)
    test.assertTrue(np.isfinite(state.body_q.numpy()).all())
    test.assertTrue(np.isfinite(state.joint_qd.numpy()).all())


def test_loop_closure_is_enforced(test, device):
    """Hold the four-bar's loop anchors together with the connect rows under drive."""
    _, model, state = _run(device, steps=720, crank_target=0.6)
    test.assertTrue(np.isfinite(state.body_q.numpy()).all())
    gap = _loop_anchor_gap(model, state)
    test.assertLess(gap, 2.0e-3, f"loop anchor gap {gap * 1e3:.2f} mm: four-bar not closed")


def test_open_closure_at_a_singular_pose_closes(test, device):
    """Close a loop authored 1.9 m open along the axis of a straight chain, which the tree cannot move to first order."""
    model = _tree(device, 7, loop=True)
    for preelimination in (False, True):
        with test.subTest(enable_bilateral_preelimination=preelimination):
            solver = SolverSteel(model, enable_bilateral_preelimination=preelimination)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            control = model.control()
            peak = 0.0
            for _ in range(120):
                solver.step(state_0, state_1, control, None, DT)
                state_0, state_1 = state_1, state_0
                peak = max(peak, float(np.abs(state_0.body_qd.numpy()).max()))
            test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
            test.assertTrue(np.isfinite(state_0.body_qd.numpy()).all())
            test.assertLess(peak, 100.0)
            test.assertLess(_loop_anchor_gap(model, state_0), 1.0e-3)


def test_far_open_hinge_closure_closes(test, device):
    """Close a REVOLUTE loop authored 1.9 m open, whose point and hinge rows saturate by different amounts."""
    model = _tree(device, 7, loop=True, loop_hinge=True, loop_anchor=(0.1656, 0.0, -0.0928))
    for preelimination in (False, True):
        with test.subTest(enable_bilateral_preelimination=preelimination):
            solver = SolverSteel(model, enable_bilateral_preelimination=preelimination, baumgarte=0.2)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            control = model.control()
            for _ in range(240):
                solver.step(state_0, state_1, control, None, 1.0 / 60.0)
                state_0, state_1 = state_1, state_0
            test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
            test.assertLess(_loop_anchor_gap(model, state_0, newton.JointType.REVOLUTE), 1.0e-3)


def _two_link_pendulum_with_world_closure(device, closure, parent_xform, child_xform):
    """Two revolute links hanging from the world, with a BALL or REVOLUTE closure from the world to the second."""
    b = newton.ModelBuilder()
    links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01)) for _ in range(2)]
    joints = [
        b.add_joint_revolute(
            -1 if i == 0 else links[0],
            link,
            axis=(0.0, 1.0, 0.0) if i == 0 else (1.0, 0.0, 0.0),
            parent_xform=wp.transform((0.0, 0.0, 1.5) if i == 0 else (0.0, 0.0, -0.1), wp.quat_identity()),
            child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
        )
        for i, link in enumerate(links)
    ]
    b.add_articulation(joints)
    if closure == "ball":
        b.add_joint_ball(-1, links[1], parent_xform=parent_xform, child_xform=child_xform)
    else:
        b.add_joint_revolute(-1, links[1], axis=(0.0, 0.0, 1.0), parent_xform=parent_xform, child_xform=child_xform)
    return b.finalize(device=device)


def test_nan_world_anchor_reaches_the_state(test, device):
    """Carry a NaN in a world-parent closure anchor into the state, where finiteness checks see it.

    A BALL closure's NaN anchor position reaches its point rows; a REVOLUTE closure's NaN child anchor rotation reaches
    only its hinge rows.
    """
    nan = float("nan")
    ident = wp.quat_identity()
    anchors = {
        "ball": (wp.transform((nan, 0.0, 1.2), ident), wp.transform((0.0, 0.0, -0.1), ident)),
        "revolute": (wp.transform((0.0, 0.0, 1.2), ident), wp.transform((0.0, 0.0, -0.1), wp.quat(nan, 0.0, 0.0, 1.0))),
    }
    for closure, (parent_xform, child_xform) in anchors.items():
        with test.subTest(closure=closure):
            model = _two_link_pendulum_with_world_closure(device, closure, parent_xform, child_xform)
            solver = SolverSteel(model)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, DT)
            test.assertFalse(np.isfinite(state_1.body_qd.numpy()).all())


def test_nan_closure_jacobian_leaves_the_row_inert(test, device):
    """Leave a world-parent closure row inert when a NaN anchor makes its Jacobian non-finite, as a degenerate row.

    A NaN child anchor position (BALL) reaches the point rows' lever arms, and a NaN parent anchor rotation (REVOLUTE)
    the hinge rows' directions; both rows are dropped, so the state stays finite.
    """
    nan = float("nan")
    ident = wp.quat_identity()
    anchors = {
        "ball": (wp.transform((0.0, 0.0, 1.2), ident), wp.transform((nan, 0.0, -0.1), ident)),
        "revolute": (wp.transform((0.0, 0.0, 1.2), wp.quat(nan, 0.0, 0.0, 1.0)), wp.transform((0.0, 0.0, -0.1), ident)),
    }
    for closure, (parent_xform, child_xform) in anchors.items():
        with test.subTest(closure=closure):
            model = _two_link_pendulum_with_world_closure(device, closure, parent_xform, child_xform)
            solver = SolverSteel(model)
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, DT)
            test.assertTrue(np.isfinite(state_1.body_qd.numpy()).all())


def test_rocker_follows_crank(test, device):
    """Move the undriven rocker coherently with the driven crank through the loop."""
    _, _, state = _run(device, steps=720, crank_target=0.6)
    q = state.joint_q.numpy()
    # Parallel four-bar (equal crank and rocker lengths): the rocker angle tracks the crank angle.
    test.assertAlmostEqual(q[2], q[0], delta=0.08)
    test.assertGreater(abs(q[2]), 0.3, "rocker did not move: loop not transmitting")


def test_four_bar_capture_matches_eager(test, device):
    """Replay the eager four-bar trajectory from a captured step."""
    model = _build_four_bar().finalize(device=device)
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    eager = SolverSteel(model, iterations=16, baumgarte=0.1)
    captured = SolverSteel(model, iterations=16, baumgarte=0.1)
    e0, e1 = model.state(), model.state()
    c0, c1 = model.state(), model.state()

    def step_pair(solver, s0, s1):
        solver.step(s0, s1, control, None, 1.0 / 240.0)
        solver.step(s1, s0, control, None, 1.0 / 240.0)

    step_pair(captured, c0, c1)
    step_pair(eager, e0, e1)
    # Capturing records the launches without running them.
    with wp.ScopedCapture(device=device) as capture:
        step_pair(captured, c0, c1)
    for _ in range(60):
        wp.capture_launch(capture.graph)
        step_pair(eager, e0, e1)
    np.testing.assert_allclose(c0.joint_q.numpy(), e0.joint_q.numpy(), atol=2.0e-5)
    test.assertLess(_loop_anchor_gap(model, c0), 2.0e-3)


def test_connect_ownership_survives_interleaved_articulation(test, device):
    """Keep a deferred closure with its child body's articulation."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    left = b.add_link()
    b.add_shape_box(left, hx=0.05, hy=0.05, hz=0.1)
    j_left = b.add_joint_revolute(parent=-1, child=left, axis=newton.Axis.Y)
    right = b.add_link()
    b.add_shape_box(right, hx=0.05, hy=0.05, hz=0.1)
    j_right = b.add_joint_revolute(parent=-1, child=right, axis=newton.Axis.Y)
    b.add_articulation([j_left, j_right], label="closed_linkage")

    foreign = b.add_link()
    b.add_shape_sphere(foreign, radius=0.05)
    j_foreign = b.add_joint_free(child=foreign)
    b.add_articulation([j_foreign], label="foreign")

    loop_joint = b.add_joint_ball(parent=left, child=right)
    model = b.finalize(device=device)
    solver = SolverSteel(model)

    test.assertEqual(int(model.joint_articulation.numpy()[loop_joint]), -1)
    np.testing.assert_array_equal(solver._model_plan.loop_joint_articulation, np.array([-1, -1, -1, 0], dtype=np.int32))
    np.testing.assert_array_equal(solver._model_plan.articulation_joint_end, np.array([2, 3], dtype=np.int32))
    np.testing.assert_array_equal(solver._connect_art.numpy(), np.array([0], dtype=np.int32))


def check_standalone_world_root_is_not_loop_joint(test, device, **solver_kwargs):
    """An unrelated unowned world-root joint is not a closure."""
    b, standalone_joint = _build_standalone_world_root()
    model = b.finalize(device=device, skip_validation_joints=True)
    test.assertEqual(model.joint_articulation.numpy().tolist(), [0, -1])
    test.assertEqual(standalone_joint, 1)
    solver = SolverSteel(model, **solver_kwargs)
    test.assertEqual(solver._connect_count, 0)
    np.testing.assert_array_equal(solver._model_plan.loop_joint_articulation, np.array([-1, -1], dtype=np.int32))


def test_standalone_world_root_is_not_loop_joint(test, device):
    """Do not treat an unowned world-root joint as a closure on the default path."""
    check_standalone_world_root_is_not_loop_joint(test, device)


def test_propagation_standalone_world_root_is_not_loop_joint(test, device):
    """Do not treat an unowned world-root joint as a closure with propagation responses."""
    check_standalone_world_root_is_not_loop_joint(test, device, articulated_contact_response="propagation")


def test_connect_survives_foreign_joint_between_tree_and_loop(test, device):
    """Attribute a loop joint by body ownership when another articulation's joint precedes it.

    Index-range attribution would assign the closure to the free object's articulation
    and leave the four-bar open.
    """
    model = _build_interleaved_four_bar().finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.1)
    test.assertEqual(solver._connect_count, 1, "closure row lost: loop joint attributed to the wrong articulation")

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    gap_max = 0.0
    for _ in range(360):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        gap_max = max(gap_max, _loop_anchor_gap(model, state_0))
    test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
    test.assertLess(gap_max, 2.0e-3, f"loop closure not enforced (anchor gap {gap_max:.4f} m)")


def test_unsupported_loop_joints_are_rejected(test, device):
    """Reject loop joints other than BALL, REVOLUTE and FIXED, and closures between two dynamic articulations."""
    b = _build_four_bar()
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_prismatic(parent=1, child=2),
    )
    with test.assertRaisesRegex(NotImplementedError, "only BALL, REVOLUTE and FIXED loop-closing joints"):
        SolverSteel(b.finalize(device=device))

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    first = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    second = b.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 1.0), wp.quat_identity()))
    for body in (first, second):
        b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b.add_joint_ball(parent=first, child=second)
    with test.assertRaisesRegex(NotImplementedError, "connects articulations"):
        SolverSteel(b.finalize(device=device))


def test_closure_row_overflow_is_reported(test, device):
    """Drop a closure that does not fit whole, and flag the overflow."""
    model = _build_four_bar().finalize(device=device)
    solver = SolverSteel(
        model,
        solve_mode="serial",
        articulation_constraint_max=2,
        joint_limit_activation_gap=0.0,
        warn_constraint_overflow=False,
    )
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
    test.assertEqual(int(solver._connect_slot.numpy()[0]), -1)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 0)
    test.assertTrue(bool(solver.constraint_overflow.numpy()[0]))


def _anchor_gaps(model, state, joints):
    """World-space parent/child anchor distances [m] of the model's loop joint frames."""
    bq = state.body_q.numpy().astype(np.float64)
    jp = model.joint_parent.numpy()
    jc = model.joint_child.numpy()
    xp = model.joint_X_p.numpy()
    xc = model.joint_X_c.numpy()

    def anchor(body, local):
        if body < 0:
            return np.asarray(local, dtype=np.float64)
        t = wp.transform(wp.vec3(*bq[body, :3]), wp.quat(*bq[body, 3:]))
        w = wp.transform_point(t, wp.vec3(*local))
        return np.array([w[0], w[1], w[2]])

    return [float(np.linalg.norm(anchor(int(jp[j]), xp[j][:3]) - anchor(int(jc[j]), xc[j][:3]))) for j in joints]


def _set_joint_enabled(model, joints, enabled):
    """Write ``Model.joint_enabled`` in place, without a notification."""
    flags = model.joint_enabled.numpy()
    flags[np.asarray(joints, dtype=np.int64)] = enabled
    model.joint_enabled.assign(flags)


def _prescribe_carrier(model, state, articulation, t, v, omega):
    """Write the carrier's free-joint pose/velocity for time ``t`` and refresh its FK."""
    q = state.joint_q.numpy()
    qd = state.joint_qd.numpy()
    angle = float(np.linalg.norm(omega)) * t
    axis = np.asarray(omega, dtype=np.float64) / max(float(np.linalg.norm(omega)), 1.0e-12)
    rot = wp.quat_from_axis_angle(wp.vec3(*axis), angle)
    q[0:3] = np.array([0.0, 0.0, 1.0]) + np.asarray(v) * t
    q[3:7] = [rot[0], rot[1], rot[2], rot[3]]
    qd[0:3] = v
    qd[3:6] = omega
    state.joint_q.assign(q)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state, indices=articulation)


def test_kinematic_parent_closure_carries_load(test, device):
    """Carry a load pinned to a moving kinematic carrier along with it.

    The three point closures hold the load at its relative pose while the carrier
    translates and spins; the closure target carries the carrier's anchor velocity.
    """
    b, carrier, load, joints = _build_carried_load()
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    articulation = wp.array([int(solver._body_to_articulation.numpy()[carrier])], dtype=wp.int32, device=device)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    dt = 1.0 / 240.0
    v = np.array([0.3, 0.0, 0.1])
    omega = np.array([0.0, 0.0, 1.5])
    for i in range(240):
        _prescribe_carrier(model, state_0, articulation, i * dt, v, omega)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    _prescribe_carrier(model, state_0, articulation, 240 * dt, v, omega)

    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertTrue(np.isfinite(bq).all())
    carrier_t = wp.transform(wp.vec3(*bq[carrier, :3]), wp.quat(*bq[carrier, 3:]))
    expected = wp.transform_point(carrier_t, wp.vec3(*_REL_P))
    error = np.linalg.norm(bq[load, :3] - np.array([expected[0], expected[1], expected[2]]))
    test.assertLess(error, 3.0e-3, f"load lagged the carrier by {error:.4f} m")
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)
    # The carrier actually moved, so the closure tracked a nonzero target velocity.
    test.assertGreater(np.linalg.norm(bq[carrier, :3] - np.array([0.0, 0.0, 1.0])), 0.25)


def test_world_parent_closure_holds_hanging_load(test, device):
    """Hold a load hanging from world anchors through three point closures."""
    b, _, load, joints = _build_carried_load(world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(240):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertTrue(np.isfinite(bq).all())
    test.assertLess(np.linalg.norm(bq[load, :3] - (np.array([0.0, 0.0, 1.0]) + _REL_P)), 3.0e-3)
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)


def test_world_parent_closure_holds_distance_root(test, device):
    """Keep a world closure shut while a root DISTANCE joint pulls its anchor back from past its bound."""
    cap, start = 0.005, 0.02
    child_anchor = np.array([0.0, 0.0, -0.2])
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = b.add_link(mass=1.0, com=wp.vec3(0.05, 0.0, -0.1), inertia=wp.mat33(np.eye(3) * 1.0e-3))
    b.add_articulation([b.add_joint_distance(-1, body, max_distance=cap)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
        closure = b.add_joint_ball(
            -1,
            body,
            parent_xform=wp.transform(wp.vec3(*(child_anchor + np.array([0.0, start, 0.0]))), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*child_anchor), wp.quat_identity()),
        )
    # The anchor starts past the bound with the closure shut.
    b.joint_q[0:3] = [0.0, start, 0.0]
    model = b.finalize(device=device)
    solver = SolverSteel(model, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    gaps = []
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 480.0)
        state_0, state_1 = state_1, state_0
        gaps.extend(_anchor_gaps(model, state_0, [closure]))
    test.assertTrue(np.isfinite(gaps).all())
    test.assertLess(max(gaps), 3.0e-3)
    test.assertAlmostEqual(float(np.linalg.norm(state_0.joint_q.numpy()[0:3])), cap, delta=1.0e-4)


def test_model_edits_release_and_reanchor_closures(test, device):
    """Release closures through Model.joint_enabled, re-anchor them through joint_X_p and engage them again."""
    b, carrier, load, joints = _build_carried_load()
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    dt = 1.0 / 240.0

    def run(steps):
        nonlocal state_0, state_1
        for _ in range(steps):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0

    _set_joint_enabled(model, joints, False)
    z0 = float(state_0.body_q.numpy()[load, 2])
    run(48)
    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertGreater(z0 - float(bq[load, 2]), 0.15, "released load should free-fall")

    carrier_t = wp.transform(wp.vec3(*bq[carrier, :3]), wp.quat(*bq[carrier, 3:]))
    load_t = wp.transform(wp.vec3(*bq[load, :3]), wp.quat(*bq[load, 3:]))
    rel = wp.transform_multiply(wp.transform_inverse(carrier_t), load_t)
    joint_X_p = model.joint_X_p.numpy()
    for j, c in zip(joints, _CHILD_ANCHORS, strict=True):
        p = wp.transform_point(rel, wp.vec3(*c))
        joint_X_p[j][:3] = (p[0], p[1], p[2])
    model.joint_X_p.assign(joint_X_p)
    _set_joint_enabled(model, joints, True)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    held_z = float(bq[load, 2])
    run(120)
    bq = state_0.body_q.numpy().astype(np.float64)
    test.assertTrue(np.isfinite(bq).all())
    test.assertLess(abs(float(bq[load, 2]) - held_z), 3.0e-3, "re-engaged closure should hold the load")
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)

    _set_joint_enabled(model, joints, False)
    run(48)
    test.assertGreater(held_z - float(state_0.body_q.numpy()[load, 2]), 0.1, "released again: must fall")


def test_disabled_loop_joint_starts_released(test, device):
    """Start a loop joint disabled in Model.joint_enabled released, and engage it by enabling it."""
    b, _, load, joints = _build_carried_load(enabled=False, world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    z0 = float(state_0.body_q.numpy()[load, 2])
    for _ in range(48):
        solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    test.assertGreater(z0 - float(state_0.body_q.numpy()[load, 2]), 0.15)
    test.assertEqual(solver._connect_slot.numpy().tolist(), [-1, -1, -1])

    _set_joint_enabled(model, joints, True)
    solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
    test.assertTrue(np.all(solver._connect_slot.numpy() >= 0))


def test_kinematic_parent_turning_dynamic_is_rejected(test, device):
    """Reject a body-flag change that would turn a prescribed-parent closure into a dynamic one.

    The carrier is a kinematic body of a partially dynamic articulation and the closure
    connects it to another articulation's free body. Clearing the carrier's kinematic flag
    would leave a one-way closure between two dynamic articulations, which construction
    rejects, so the notification raises too.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    carrier = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), is_kinematic=True)
    b.add_articulation([b.add_joint_revolute(-1, root), b.add_joint_prismatic(-1, carrier, axis=newton.Axis.X)])
    load = b.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    loop_joint = b.add_joint_ball(carrier, load)
    model = b.finalize(device=device)
    solver = SolverSteel(model, joint_limit_activation_gap=0.0)
    test.assertEqual(solver._connect_parent_prescribed.numpy().tolist(), [1])
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, 0.01)

    # Unrelated flag changes and an unchanged carrier are accepted.
    flags = model.body_flags.numpy()
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    flags[root] = int(newton.BodyFlags.KINEMATIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    flags[root] = int(newton.BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    flags[carrier] = int(newton.BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    with test.assertRaisesRegex(NotImplementedError, f"loop-closing joint {loop_joint} .* no longer kinematic"):
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    with test.assertRaisesRegex(NotImplementedError, "connects articulations 0 and 1"):
        SolverSteel(model, joint_limit_activation_gap=0.0)


def test_imported_connect_equality_is_enforced(test, device):
    """Enforce an imported MuJoCo CONNECT through its converted loop joint; reject it unconverted."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="link" pos="0 0 1">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><connect body1="link" anchor="0.6 0 0"/></equality>
    </mujoco>
    """
    for convert in (True, False):
        b = newton.ModelBuilder()
        if convert:
            # The converted CONNECT becomes a BALL loop joint parallel to the hinge.
            _expect_one_warning(
                test,
                newton.NewtonWarning,
                "another joint already connects these bodies",
                functools.partial(b.add_mjcf, mjcf, convert_mjc_equality_constraints=True),
            )
        else:
            b.add_mjcf(mjcf, convert_mjc_equality_constraints=False)
        model = b.finalize(device=device)
        test.assertEqual(model.mujoco.equality_constraint_count, 1)
        if not convert:
            with test.assertRaisesRegex(NotImplementedError, "equality"):
                SolverSteel(model)
            continue
        solver = SolverSteel(model, iterations=16)
        test.assertEqual(solver._connect_count, 1)
        state_0, state_1 = model.state(), model.state()
        for _ in range(120):
            solver.step(state_0, state_1, model.control(), None, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        # The closure at the free end holds the hinge against gravity.
        test.assertLess(abs(float(state_0.joint_q.numpy()[0])), 1.0e-2)


_LOOP_JOINT = 3  # The four-bar's BALL loop joint.


def _four_bar_setup(device, world_count=1, **solver_kwargs):
    """Return a driven four-bar model (``world_count`` worlds), its solver, states and control."""
    four_bar = _build_four_bar()
    if world_count == 1:
        builder = four_bar
    else:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(four_bar, world_count)
    model = builder.finalize(device=device)
    options = {"solve_mode": "serial", "iterations": 16, "baumgarte": 0.1, **solver_kwargs}
    solver = SolverSteel(model, **options)
    control = model.control()
    targets = model.joint_target_q.numpy().reshape(world_count, -1)
    targets[:, 0] = 0.6
    control.joint_target_q.assign(targets.reshape(-1))
    return model, solver, model.state(), model.state(), control


def _step_four_bar(solver, state_0, state_1, control, steps):
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    return state_0, state_1


def _four_bar_gaps(model, state, world_count):
    """Loop anchor gap of every world's four-bar [m]."""
    joints_per_world = model.joint_count // world_count
    return np.array(_anchor_gaps(model, state, [w * joints_per_world + _LOOP_JOINT for w in range(world_count)]))


def check_in_place_release(test, device, **solver_kwargs):
    """Close the four-bar, then release its closure through an in-place Model.joint_enabled edit."""
    model, solver, state_0, state_1, control = _four_bar_setup(device, **solver_kwargs)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 240)
    test.assertLess(_four_bar_gaps(model, state_0, 1)[0], 2.0e-3)
    _set_joint_enabled(model, [_LOOP_JOINT], False)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 120)
    test.assertEqual(int(solver._connect_slot.numpy()[0]), -1)
    test.assertGreater(_four_bar_gaps(model, state_0, 1)[0], 1.0e-2, "released closure still enforced")
    _set_joint_enabled(model, [_LOOP_JOINT], True)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 480)
    test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
    test.assertLess(_four_bar_gaps(model, state_0, 1)[0], 2.0e-3, "re-enabled closure did not close")


def test_in_place_release(test, device):
    """Release and re-engage a four-bar closure by editing Model.joint_enabled in place."""
    check_in_place_release(test, device)


def test_in_place_release_with_preelimination(test, device):
    """Release and re-engage a pre-eliminated four-bar closure through Model.joint_enabled."""
    check_in_place_release(test, device, enable_bilateral_preelimination=True)


def test_world_parent_release(test, device):
    """Drop a load hung from world anchors once its closures are disabled in the model."""
    b, _, load, joints = _build_carried_load(world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, model.control(), 60)
    z_held = float(state_0.body_q.numpy()[load, 2])
    _set_joint_enabled(model, joints, False)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, model.control(), 48)
    test.assertGreater(z_held - float(state_0.body_q.numpy()[load, 2]), 0.15)


def test_reanchor_world_parent_closure(test, device):
    """Move a world-parent closure's anchors through joint_X_p and notify_model_changed."""
    b, _, load, joints = _build_carried_load(world_parent=True)
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    shift = np.array([0.05, 0.0, 0.0])
    joint_X_p = model.joint_X_p.numpy()
    joint_X_p[joints, :3] += shift
    model.joint_X_p.assign(joint_X_p)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, model.control(), 360)
    expected = np.array([0.0, 0.0, 1.0]) + _REL_P + shift
    test.assertLess(np.linalg.norm(state_0.body_q.numpy()[load, :3] - expected), 3.0e-3)
    for gap in _anchor_gaps(model, state_0, joints):
        test.assertLess(gap, 3.0e-3)


@wp.kernel
def _release_even_worlds(loop_joint: int, joints_per_world: int, joint_enabled: wp.array[bool]):
    world = wp.tid()
    joint_enabled[world * joints_per_world + loop_joint] = world % 2 != 0


def test_captured_device_release(test, device):
    """Release half of 64 worlds' closures from a kernel between replays of one captured graph."""
    world_count = 64
    model, solver, state_0, state_1, control = _four_bar_setup(device, world_count=world_count)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 2)
    with wp.ScopedCapture(device=device) as capture:
        _step_four_bar(solver, state_0, state_1, control, 2)
    for _ in range(120):
        wp.capture_launch(capture.graph)
    test.assertLess(float(_four_bar_gaps(model, state_0, world_count).max()), 2.0e-3)
    wp.launch(
        _release_even_worlds,
        dim=world_count,
        inputs=[_LOOP_JOINT, model.joint_count // world_count],
        outputs=[model.joint_enabled],
        device=device,
    )
    for _ in range(60):
        wp.capture_launch(capture.graph)
    gaps = _four_bar_gaps(model, state_0, world_count)
    test.assertGreater(float(gaps[0::2].min()), 1.0e-2, "released worlds stayed closed")
    test.assertLess(float(gaps[1::2].max()), 2.0e-3, "enforced worlds opened")
    slots = solver._connect_slot.numpy()
    test.assertTrue(np.all(slots[0::2] == -1))
    test.assertTrue(np.all(slots[1::2] >= 0))


def test_replaced_joint_enabled_array(test, device):
    """Read a replaced Model.joint_enabled array eagerly, and after recapturing a graph."""
    model, solver, state_0, state_1, control = _four_bar_setup(device)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 240)
    released = model.joint_enabled.numpy()
    released[_LOOP_JOINT] = False
    model.joint_enabled = wp.array(released, dtype=bool, device=device)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 120)
    test.assertGreater(_four_bar_gaps(model, state_0, 1)[0], 1.0e-2)

    # A graph records the array it was captured with; recapture after replacing it.
    model.joint_enabled = wp.array(np.ones(model.joint_count, dtype=bool), dtype=bool, device=device)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    with wp.ScopedCapture(device=device) as capture:
        _step_four_bar(solver, state_0, state_1, control, 2)
    for _ in range(240):
        wp.capture_launch(capture.graph)
    test.assertLess(_four_bar_gaps(model, state_0, 1)[0], 2.0e-3)


def test_release_matches_xpbd(test, device):
    """Release world-anchored closures like SolverXPBD: both hold the load, then let it fall alike."""
    dt = 1.0 / 240.0
    trajectories = {}
    for name in ("steel", "xpbd"):
        b, _, load, joints = _build_carried_load(world_parent=True)
        model = b.finalize(device=device)
        if name == "steel":
            solver = SolverSteel(model, iterations=16, baumgarte=0.2)
        else:
            solver = newton.solvers.SolverXPBD(model, iterations=8)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 60)
        z = [float(state_0.body_q.numpy()[load, 2])]
        _set_joint_enabled(model, joints, False)
        for _ in range(24):
            solver.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0
            z.append(float(state_0.body_q.numpy()[load, 2]))
        trajectories[name] = np.asarray(z)
    held = 1.0 + _REL_P[2]
    for name, z in trajectories.items():
        test.assertAlmostEqual(z[0], held, delta=3.0e-3, msg=name)
        test.assertGreater(z[0] - z[-1], 0.02, f"{name}: released load did not fall")
    np.testing.assert_allclose(trajectories["steel"], trajectories["xpbd"], atol=3.0e-3)


def test_closure_owner_stays_awake_and_releases(test, device):
    """Keep a closure's articulation awake under sleeping, so a released closure takes effect."""
    b = _build_four_bar()
    b.add_ground_plane()
    box = b.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.1), wp.quat_identity()))
    b.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    model = b.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    solver = SolverSteel(
        model,
        solve_mode="serial",
        iterations=16,
        baumgarte=0.1,
        enable_sleeping=True,
        sleep_quiet_time=0.05,
        friction_anchor_beta=0.0,
    )
    control = model.control()
    targets = model.joint_target_q.numpy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    states = [model.state(), model.state()]

    def advance(steps):
        for _ in range(steps):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, 1.0 / 240.0)
            states.reverse()

    advance(480)
    # The box sleeps; the four-bar owns closure rows and stays awake.
    test.assertEqual(solver._sleeping.art_awake.numpy().tolist(), [1, 0])
    test.assertLess(_four_bar_gaps(model, states[0], 1)[0], 2.0e-3)
    _set_joint_enabled(model, [_LOOP_JOINT], False)
    advance(120)
    test.assertGreater(_four_bar_gaps(model, states[0], 1)[0], 1.0e-2)


def test_propagation_rejects_closures(test, device):
    """Reject loop closures with propagation contact responses, enabled or released."""
    for enabled in (True, False):
        model = _build_four_bar().finalize(device=device)
        _set_joint_enabled(model, [_LOOP_JOINT], enabled)
        with test.assertRaisesRegex(NotImplementedError, "Loop-closing joints are not supported"):
            SolverSteel(model, articulated_contact_response="propagation")


def test_disabled_tree_joint_is_reported(test, device):
    """Report a tree joint disabled after construction, eagerly and under capture, until reset."""
    world_count = 4
    model, solver, state_0, state_1, control = _four_bar_setup(device, world_count=world_count)
    joints_per_world = model.joint_count // world_count
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 2)
    solver.check_constraint_capacity()
    _set_joint_enabled(model, [2 * joints_per_world + 1], False)
    state_0, state_1 = _step_four_bar(solver, state_0, state_1, control, 1)
    with test.assertRaisesRegex(RuntimeError, r"tree joint in worlds \[2\]"):
        solver.check_constraint_capacity()
    _set_joint_enabled(model, [2 * joints_per_world + 1], True)
    mask = wp.array([False, False, True, False, False], dtype=wp.bool, device=device)
    solver.reset(state_0, world_mask=mask)
    solver.check_constraint_capacity()

    with wp.ScopedCapture(device=device) as capture:
        _step_four_bar(solver, state_0, state_1, control, 2)
    wp.capture_launch(capture.graph)
    solver.check_constraint_capacity()
    _set_joint_enabled(model, [joints_per_world], False)
    wp.capture_launch(capture.graph)
    with test.assertRaisesRegex(RuntimeError, r"tree joint in worlds \[1\]"):
        solver.check_constraint_capacity()

    with test.assertRaisesRegex(NotImplementedError, "disabled joints in an articulation tree"):
        SolverSteel(model)


def test_imported_weld_equality_holds_the_authored_pose(test, device):
    """Hold a tilted body where an imported MuJoCo WELD authors it instead of snapping it to the world axes."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="paddle" pos="0 0 1" euler="0 45 0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><weld body1="paddle"/></equality>
    </mujoco>
    """
    b = newton.ModelBuilder()
    # The converted WELD becomes a FIXED loop joint parallel to the hinge.
    _expect_one_warning(
        test, newton.NewtonWarning, "another joint already connects these bodies", lambda: b.add_mjcf(mjcf)
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16)
    test.assertEqual(solver._connect_count, 1)
    state_0, state_1, control = model.state(), model.state(), model.control()
    q_start = state_0.body_q.numpy()[0, 3:].copy()
    for _ in range(30):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
    test.assertLess(abs(float(state_0.joint_q.numpy()[0])), 1.0e-3)
    test.assertGreater(abs(float(state_0.body_q.numpy()[0, 3:] @ q_start)), 1.0 - 1.0e-6)


def test_imported_weld_with_zero_torquescale_leaves_rotation_free(test, device):
    """Pin only the anchor of a MuJoCo weld with torquescale 0, so a paddle welded at its hinge swings freely."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="paddle" pos="0 0 1" euler="0 45 0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><weld body1="paddle" anchor="0 0 1" torquescale="0"/></equality>
    </mujoco>
    """
    b = newton.ModelBuilder()
    # The BALL loop joint parallels the hinge.
    with test.assertLogs("newton", level="WARNING") as logs:
        _expect_one_warning(test, newton.NewtonWarning, "another joint already connects", lambda: b.add_mjcf(mjcf))
    test.assertTrue(any("torquescale=0" in line for line in logs.output))
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16)
    test.assertEqual(solver._connect_count, 1)
    test.assertEqual(int(solver._connect_rows_np[0]), 3)

    # Reference: a compound pendulum about the hinge, theta'' = m g r_x(theta) / I_pivot, integrated with RK4.
    dt, steps = 1.0 / 240.0, 30
    m = float(model.body_mass.numpy()[0])
    q0 = wp.quat(*model.body_q.numpy()[0, 3:])
    r0 = np.array(wp.quat_rotate(q0, wp.vec3(*model.body_com.numpy()[0])))
    i_pivot = float(model.body_inertia.numpy()[0][1, 1]) + m * (r0[0] ** 2 + r0[2] ** 2)

    def accel(th):
        return m * 9.81 * (np.cos(th) * r0[0] + np.sin(th) * r0[2]) / i_pivot

    th, w, h = 0.0, 0.0, dt / 20
    for _ in range(20 * steps):
        k1 = (w, accel(th))
        k2 = (w + 0.5 * h * k1[1], accel(th + 0.5 * h * k1[0]))
        k3 = (w + 0.5 * h * k2[1], accel(th + 0.5 * h * k2[0]))
        k4 = (w + h * k3[1], accel(th + h * k3[0]))
        th += h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
        w += h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6

    state_0, state_1, control = model.state(), model.state(), model.control()
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    swing = float(state_0.joint_q.numpy()[0])
    test.assertGreater(abs(th), 0.1)
    # Semi-implicit Euler leads the exact swing by about one step, (N + 1) / N = 3.3 % for N = 30.
    test.assertAlmostEqual(swing, th, delta=0.05 * abs(th))


def test_imported_weld_with_unnormalized_relpose_holds_the_same_pose(test, device):
    """Normalize an imported weld's relpose quaternion, so a scaled one gives the same frames and held pose."""
    mjcf = """
    <mujoco>
      <worldbody>
        <body name="paddle" pos="0 0 1" euler="0 45 0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="box" pos="0.3 0 0" size="0.3 0.05 0.05"/>
        </body>
      </worldbody>
      <equality><weld body1="paddle" anchor="0 0 1" relpose="0 0 0 {quat}"/></equality>
    </mujoco>
    """
    held = {}
    for label, quat in (("unit", "0.9238795 0 -0.3826834 0"), ("scaled", "1.847759 0 -0.7653668 0")):
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        # The FIXED loop joint parallels the hinge.
        _expect_one_warning(
            test,
            newton.NewtonWarning,
            "another joint already connects",
            lambda b=b, quat=quat: b.add_mjcf(mjcf.format(quat=quat)),
        )
        model = b.finalize(device=device)
        solver = SolverSteel(model, iterations=16)
        state_0, state_1, control = model.state(), model.state(), model.control()
        for _ in range(30):
            solver.step(state_0, state_1, control, None, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        held[label] = (
            model.joint_X_p.numpy()[1],
            model.joint_X_c.numpy()[1],
            model.mujoco.equality_constraint_relpose.numpy()[0],
            state_0.body_q.numpy()[0],
        )
    for unit, scaled in zip(held["unit"], held["scaled"], strict=True):
        np.testing.assert_allclose(scaled, unit, atol=1.0e-6)
    # The relpose is the authored pose, so the weld holds the paddle against gravity at its 45 degree tilt.
    test.assertGreater(abs(float(held["unit"][3][3:] @ model.body_q.numpy()[0, 3:])), 1.0 - 1.0e-6)


def _expect_one_warning(test, category, pattern, call):
    """Return ``call()``, requiring it to emit exactly one warning, of ``category`` and matching ``pattern``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    test.assertEqual(len(caught), 1, [f"{w.category.__name__}: {w.message}" for w in caught])
    test.assertIs(caught[0].category, category)
    test.assertRegex(str(caught[0].message), pattern)
    return result


def _build_floating_four_bar():
    """Build a free-floating planar four-bar, without gravity, whose crank is driven against a locked rocker."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    z0 = 0.6
    base = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0), wp.quat_identity()))
    b.add_shape_box(base, hx=0.25, hy=0.02, hz=0.02)
    j_free = b.add_joint_free(child=base)
    crank = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(crank, hx=0.02, hy=0.02, hz=0.1)
    j_crank = b.add_joint_revolute(
        parent=base,
        child=crank,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
    )
    coupler = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0 - 0.2), wp.quat_identity()))
    b.add_shape_box(coupler, hx=0.2, hy=0.02, hz=0.02)
    j_coupler = b.add_joint_revolute(
        parent=crank,
        child=coupler,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    rocker = b.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(rocker, hx=0.02, hy=0.02, hz=0.1)
    j_rocker = b.add_joint_revolute(
        parent=base,
        child=rocker,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
        limit_lower=0.0,
        limit_upper=0.0,
    )
    b.add_articulation([j_free, j_crank, j_coupler, j_rocker])
    b.add_joint_ball(
        parent=coupler,
        child=rocker,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    )
    crank_dof, crank_coord = 6, 7
    b.joint_target_ke[crank_dof] = 50.0
    b.joint_target_kd[crank_dof] = 1.0
    b.joint_target_mode[crank_dof] = int(newton.JointTargetMode.POSITION)
    b.joint_target_q[crank_coord] = 0.8
    return b


def _angular_momentum(model, state) -> np.ndarray:
    """Return the system's angular momentum about the world origin [kg m^2/s]."""
    mass, com, inertia = model.body_mass.numpy(), model.body_com.numpy(), model.body_inertia.numpy()
    body_q, body_qd = state.body_q.numpy(), state.body_qd.numpy()
    total = np.zeros(3)
    for b in range(model.body_count):
        rotation = np.array(wp.quat_to_matrix(wp.quat(*body_q[b, 3:]))).reshape(3, 3)
        x_com = body_q[b, :3] + rotation @ com[b]
        total += np.cross(x_com, mass[b] * body_qd[b, :3]) + rotation @ inertia[b] @ rotation.T @ body_qd[b, 3:]
    return total


def test_open_closure_on_floating_base_conserves_angular_momentum(test, device):
    """Keep a free-floating mechanism's angular momentum while its loop closure is loaded open."""
    model = _build_floating_four_bar().finalize(device=device)
    solver = SolverSteel(model, iterations=2, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    for _ in range(300):
        solver.step(state_0, state_1, control, None, 1.0 / 500.0)
        state_0, state_1 = state_1, state_0
    test.assertGreater(_loop_anchor_gap(model, state_0), 5.0e-3, "the closure should be loaded open")
    test.assertLess(np.linalg.norm(_angular_momentum(model, state_0)), 1.0e-3)


def test_open_world_closure_pulls_at_child_anchor(test, device):
    """Pull a free load toward an offset world anchor through its center of mass without spinning it."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    load = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    # The child anchor is the load's center of mass; the world anchor sits 5 cm to the side.
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_ball(
            parent=-1, child=load, parent_xform=wp.transform(wp.vec3(0.05, 0.0, 1.0), wp.quat_identity())
        ),
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    spin = 0.0
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        spin = max(spin, float(np.linalg.norm(state_0.body_qd.numpy()[load, 3:])))
    test.assertLess(np.linalg.norm(state_0.body_q.numpy()[load, :3] - np.array([0.05, 0.0, 1.0])), 3.0e-3)
    test.assertLess(spin, 1.0e-3)


def test_open_closure_from_fixed_root_pulls_at_child_anchor(test, device):
    """Pull a pendulum load toward an anchor on its fixed root through its center of mass without spinning it."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root_xform = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    root = b.add_link(xform=root_xform)
    b.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
    load = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    b.add_articulation(
        [
            b.add_joint_fixed(parent=-1, child=root, parent_xform=root_xform),
            b.add_joint_ball(
                parent=root, child=load, child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
            ),
        ]
    )
    # The child anchor is the load's center of mass; the root anchor is 5 cm away and out of the rod's reach.
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_ball(
            parent=root, child=load, parent_xform=wp.transform(wp.vec3(0.03, 0.04, -0.2), wp.quat_identity())
        ),
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    spin = 0.0
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        body_q, body_qd = state_0.body_q.numpy(), state_0.body_qd.numpy()
        rod_axis = np.array(wp.quat_to_matrix(wp.quat(*body_q[load, 3:]))).reshape(3, 3)[:, 2]
        spin = max(spin, abs(float(rod_axis @ body_qd[load, 3:])))
    test.assertGreater(_loop_anchor_gap(model, state_0), 5.0e-3, "the closure should stay open")
    test.assertLess(spin, 1.0e-3)


def test_open_closure_from_kinematic_root_pulls_at_child_anchor(test, device):
    """Pull a pendulum load toward an anchor on its kinematic free root through its center of mass without spinning it."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True)
    b.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
    load = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    b.add_articulation(
        [
            b.add_joint_free(child=root),
            b.add_joint_ball(
                parent=root, child=load, child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
            ),
        ]
    )
    # The root's free joint keeps response DOFs, but they are kinematic, so only the load takes the impulse.
    _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        lambda: b.add_joint_ball(
            parent=root, child=load, parent_xform=wp.transform(wp.vec3(0.03, 0.04, -0.2), wp.quat_identity())
        ),
    )
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.2)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    spin = 0.0
    for _ in range(120):
        solver.step(state_0, state_1, control, None, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        body_q, body_qd = state_0.body_q.numpy(), state_0.body_qd.numpy()
        rod_axis = np.array(wp.quat_to_matrix(wp.quat(*body_q[load, 3:]))).reshape(3, 3)[:, 2]
        spin = max(spin, abs(float(rod_axis @ body_qd[load, 3:])))
    test.assertGreater(_loop_anchor_gap(model, state_0), 5.0e-3, "the closure should stay open")
    test.assertLess(spin, 1.0e-3)


class TestSteelConnect(unittest.TestCase):
    pass


class TestSteelPrescribedParentConnect(unittest.TestCase):
    pass


class TestSteelConnectPropagation(unittest.TestCase):
    pass


class TestSteelConnectModelEdits(unittest.TestCase):
    pass


cuda_devices = get_cuda_test_devices()


for _name in (
    "test_loop_joint_presence_is_stable",
    "test_loop_closure_is_enforced",
    "test_rocker_follows_crank",
    "test_four_bar_capture_matches_eager",
    "test_connect_ownership_survives_interleaved_articulation",
    "test_standalone_world_root_is_not_loop_joint",
    "test_connect_survives_foreign_joint_between_tree_and_loop",
    "test_unsupported_loop_joints_are_rejected",
    "test_closure_row_overflow_is_reported",
    "test_imported_connect_equality_is_enforced",
    "test_imported_weld_equality_holds_the_authored_pose",
    "test_imported_weld_with_zero_torquescale_leaves_rotation_free",
    "test_imported_weld_with_unnormalized_relpose_holds_the_same_pose",
    "test_open_closure_on_floating_base_conserves_angular_momentum",
    "test_open_world_closure_pulls_at_child_anchor",
    "test_open_closure_from_fixed_root_pulls_at_child_anchor",
    "test_open_closure_from_kinematic_root_pulls_at_child_anchor",
):
    add_function_test(TestSteelConnect, _name, globals()[_name], devices=cuda_devices)


for _name in (
    "test_open_closure_at_a_singular_pose_closes",
    "test_far_open_hinge_closure_closes",
    "test_nan_world_anchor_reaches_the_state",
    "test_nan_closure_jacobian_leaves_the_row_inert",
):
    add_function_test(TestSteelConnect, _name, globals()[_name], devices=get_test_devices())


for _name in (
    "test_kinematic_parent_closure_carries_load",
    "test_world_parent_closure_holds_hanging_load",
    "test_world_parent_closure_holds_distance_root",
    "test_model_edits_release_and_reanchor_closures",
    "test_disabled_loop_joint_starts_released",
    "test_kinematic_parent_turning_dynamic_is_rejected",
):
    add_function_test(TestSteelPrescribedParentConnect, _name, globals()[_name], devices=cuda_devices)


for _name in (
    "test_in_place_release",
    "test_in_place_release_with_preelimination",
    "test_world_parent_release",
    "test_reanchor_world_parent_closure",
    "test_captured_device_release",
    "test_replaced_joint_enabled_array",
    "test_release_matches_xpbd",
    "test_closure_owner_stays_awake_and_releases",
    "test_propagation_rejects_closures",
    "test_disabled_tree_joint_is_reported",
):
    add_function_test(TestSteelConnectModelEdits, _name, globals()[_name], devices=cuda_devices)


add_function_test(
    TestSteelConnectPropagation,
    "test_propagation_standalone_world_root_is_not_loop_joint",
    test_propagation_standalone_world_root_is_not_loop_joint,
    devices=cuda_devices,
)


DT = 1.0 / 240.0


class TestPreeliminationSignature(unittest.TestCase):
    def test_options_are_keyword_only(self):
        """Expose the pre-elimination options as keyword-only, with the switch off by default."""
        parameters = inspect.signature(SolverSteel).parameters
        for name, default in (
            ("enable_bilateral_preelimination", False),
            ("bilateral_preelimination_include_mimics", True),
        ):
            with self.subTest(option=name):
                self.assertEqual(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIs(parameters[name].default, default)


class TestPreeliminationKernels(unittest.TestCase):
    """Kernel-level contracts of the connect rows and the regularized elimination, on CPU."""

    def test_connect_rows_are_normalized(self):
        """Scale each connect row to a unit Jacobian so a short lever arm does not weaken it."""
        device = "cpu"

        def arr(values, dtype=int):
            return wp.array(values, dtype=dtype, device=device)

        J = wp.zeros((1, 3, 1), dtype=float, device=device)
        phi = wp.zeros((1, 3), dtype=float, device=device)
        target = wp.zeros((1, 3), dtype=float, device=device)
        inv_norm = wp.zeros((1, 3), dtype=float, device=device)
        # A world anchor and one rotational child DOF with a 2 mm lever arm.
        wp.launch(
            steel_kernels.populate_connect_J_for_size,
            dim=steel_kernels.CONNECT_MAX_ROWS,
            inputs=[
                arr([0]),
                arr([0]),
                arr([0]),
                arr([0]),
                1,
                arr([0]),
                arr([0]),
                arr([0]),
                arr([-1]),
                arr([0]),
                arr([3]),
                wp.zeros(1, dtype=wp.vec3, device=device),
                arr([[0.002, 0.001, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.transform),
                arr([[0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.transform),
                arr([1]),
                arr([0]),
                arr([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.transform),
                wp.zeros(1, dtype=wp.spatial_vector, device=device),
                wp.zeros(1, dtype=wp.vec3, device=device),
                arr([0]),
                arr([-1]),
                arr([0, 1]),
                arr([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], wp.spatial_vector),
                wp.zeros(2, dtype=wp.vec3, device=device),  # body_rel_t: body_q sits at the origin
                wp.zeros(1, dtype=wp.vec3, device=device),  # articulation_ref_t
                wp.zeros(1, dtype=wp.vec3, device=device),  # joint pivot: the hinge at the origin
                arr([int(newton.JointType.REVOLUTE)]),  # joint_type
                arr([0]),  # articulation_start
                arr([0]),  # joint_child
                arr([0]),  # body_to_articulation
                0,  # defer
            ],
            outputs=[
                J,
                wp.zeros((1, 3), dtype=int, device=device),
                wp.zeros((1, 3), dtype=int, device=device),
                wp.zeros((1, 3), dtype=float, device=device),
                phi,
                target,
                inv_norm,
                wp.zeros(1, dtype=int, device=device),
                wp.zeros((1, 6), dtype=wp.vec3, device=device),
                wp.zeros((1, 2), dtype=wp.vec3, device=device),
            ],
            device=device,
        )
        # Unnormalized, the row would be J = -0.002 with phi = 0.001.
        self.assertAlmostEqual(float(J.numpy()[0, 1, 0]), -1.0, places=5)
        self.assertAlmostEqual(float(phi.numpy()[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(inv_norm.numpy()[0, 1]), 500.0, delta=1.0e-2)

    def test_regularized_projection_leaves_documented_residual(self):
        """Leave the residual ``R (S + R)^-1 (J_B v + b_B)`` of the regularized block factor.

        With ``H = I``, a bilateral row ``J_B = [1, -1]`` (``S = 2``) and a second row
        ``[1, 0]``, the projection of ``v = [1, 0]`` and the corrected response of the second
        row both keep the factor ``R / (S + R)`` of their bilateral violation, with
        ``R = 1e-3 S + 1e-7``. The elimination is not exact.
        """
        device = "cpu"

        def arr(values, dtype=int):
            return wp.array(values, dtype=dtype, device=device)

        J = arr([[[1.0, -1.0], [1.0, 0.0]]], float)
        Y = arr(J.numpy(), float)
        slots = wp.full(8, -1, dtype=int, device=device)
        nB = wp.zeros(1, dtype=int, device=device)
        S = wp.zeros(64, dtype=float, device=device)
        reg = wp.zeros(8, dtype=float, device=device)
        LS = wp.zeros(64, dtype=float, device=device)
        reg_rel, reg_floor = 1.0e-3, 1.0e-7
        wp.launch(
            steel_kernels.preelim_setup_for_size,
            dim=1,
            inputs=[
                arr([0]),
                arr([0]),
                arr([0]),
                arr([0, 1]),
                arr([0]),
                1,
                arr([-1]),
                arr([-1]),
                arr([3]),
                0,
                J,
                Y,
                2,
                reg_rel,
                reg_floor,
            ],
            outputs=[slots, nB, S, reg, LS],
            device=device,
        )
        v = arr([1.0, 0.0], float)
        wp.launch(
            steel_kernels.preelim_project_velocity_for_size,
            dim=1,
            inputs=[
                arr([0]),
                arr([0]),
                arr([0]),
                arr([0]),
                slots,
                nB,
                LS,
                J,
                Y,
                wp.zeros((1, 2), dtype=float, device=device),
                2,
            ],
            outputs=[v],
            device=device,
        )
        wp.launch(
            steel_kernels.preelim_correct_Y_for_size,
            dim=2,
            inputs=[arr([0]), arr([0]), arr([0]), arr([2]), slots, nB, LS, J, 2, 2, 1],
            outputs=[Y],
            device=device,
        )
        s_block = 2.0
        regularizer = reg_rel * s_block + reg_floor
        self.assertAlmostEqual(float(reg.numpy()[0]), regularizer, places=7)
        expected = regularizer / (s_block + regularizer)
        residual = float(v.numpy()[0] - v.numpy()[1])
        leak = float(J.numpy()[0, 0] @ Y.numpy()[0, 1])
        np.testing.assert_allclose([residual, leak], [expected, expected], rtol=1.0e-3)
        self.assertGreater(residual, 0.0)


def _run_four_bar(device, steps: int = 720, crank_target: float = 0.6, iterations: int = 2, **solver_kwargs):
    """Drive the four-bar and track the worst loop-anchor gap.

    Runs at a low iteration count on purpose: with iterative connect rows the anchor gap
    is limited by convergence (about 0.5 mm at 2 iterations), while pre-elimination
    keeps it small at the same budget.
    """
    model = _build_four_bar().finalize(device=device)
    solver = SolverSteel(model, iterations=iterations, baumgarte=0.1, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = crank_target
    control.joint_target_q.assign(targets)
    gap_max = 0.0
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        gap_max = max(gap_max, _loop_anchor_gap(model, state_0))
    return solver, model, state_0, gap_max


def _build_overcapacity_mixed_bilateral_model(device):
    """Build one articulation with three connect rows and six mimic rows."""
    builder = _build_four_bar()
    # Six rows on one follower need joint equalities; joint-owned mimics allow one per joint.
    for _ in range(6):
        newton.solvers.mujoco.add_equality_joint(builder, 1, 0)
    return builder.finalize(device=device)


def test_default_preserves_all_bilateral_trajectory(test, device):
    """Match explicit elimination of every bilateral row with the implicit default."""
    builder = _build_four_bar()
    builder.set_joint_mimic(1, 0)
    model = builder.finalize(device=device)
    solvers = [
        SolverSteel(model, iterations=8, enable_bilateral_preelimination=True, **options)
        for options in ({}, {"bilateral_preelimination_include_mimics": True})
    ]
    states = [(model.state(), model.state()) for _ in solvers]
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    for _ in range(32):
        for index, solver in enumerate(solvers):
            state_in, state_out = states[index]
            state_in.clear_forces()
            solver.step(state_in, state_out, control, None, DT)
            states[index] = (state_out, state_in)
        for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
            a, b = [getattr(pair[0], attribute).numpy() for pair in states]
            test.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, b)
    for solver in solvers:
        test.assertTrue(solver.bilateral_preelimination_include_mimics)
        test.assertTrue(solver._preelim_active)
        count = int(solver._preelim_nB.numpy()[0])
        slots = solver._preelim_slots.numpy()[:count]
        selected_types = solver._row_type.numpy()[0, slots]
        test.assertEqual(int(np.count_nonzero(selected_types == PGS_CONSTRAINT_TYPE_MIMIC)), 1)
        test.assertGreater(int(np.count_nonzero(selected_types == PGS_CONSTRAINT_TYPE_CONNECT)), 0)


def test_mimics_can_remain_iterative_when_total_rows_exceed_capacity(test, device):
    """Eliminate the connect rows while excess mimic rows stay iterative."""
    model = _build_overcapacity_mixed_bilateral_model(device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver_all = SolverSteel(model, enable_bilateral_preelimination=True)
    test.assertFalse(solver_all._preelim_active)
    test.assertTrue(any("9 bilateral rows" in str(w.message) for w in caught))

    solver = SolverSteel(
        model,
        solve_mode="serial",
        iterations=8,
        enable_bilateral_preelimination=True,
        bilateral_preelimination_include_mimics=False,
    )
    test.assertTrue(solver._preelim_active)
    test.assertEqual(solver._preelim_count, 1)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(16):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0

    test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
    count = int(solver._preelim_nB.numpy()[0])
    test.assertGreater(count, 0)
    test.assertLessEqual(count, 3)
    selected_types = solver._row_type.numpy()[0, solver._preelim_slots.numpy()[:count]]
    np.testing.assert_array_equal(selected_types, np.full(count, PGS_CONSTRAINT_TYPE_CONNECT))
    counts = solver._constraint_count.numpy()
    rows = solver._row_type.numpy()
    seen = {int(row) for world in range(rows.shape[0]) for row in rows[world, : counts[world]]}
    test.assertIn(int(PGS_CONSTRAINT_TYPE_CONNECT), seen)
    test.assertIn(int(PGS_CONSTRAINT_TYPE_MIMIC), seen)


def test_closure_held_at_low_iterations(test, device):
    """Hold the loop closure tight at a low iteration count with pre-elimination.

    At 2 iterations the iterative connect rows cannot converge (the anchor gap stays
    near half a millimetre); the regularized elimination holds the closure 100x tighter
    through the same driven stroke.
    """
    solver_off, _, _, gap_off = _run_four_bar(device)
    test.assertFalse(solver_off._preelim_active)
    solver_on, _, state_on, gap_on = _run_four_bar(device, enable_bilateral_preelimination=True)
    test.assertTrue(solver_on._preelim_active)
    test.assertEqual(solver_on._preelim_count, 1)

    test.assertTrue(np.isfinite(state_on.body_q.numpy()).all())
    test.assertGreater(gap_off, 1.0e-4, "iterative baseline unexpectedly tight; the comparison is meaningless")
    test.assertLess(gap_on, 2.0e-5, f"pre-eliminated closure gap {gap_on:.2e} m too loose")
    test.assertLess(gap_on, 0.01 * gap_off, f"expected >100x tightening, got {gap_off / max(gap_on, 1e-12):.1f}x")


def test_mimic_held_at_low_iterations(test, device):
    """Hold an eliminated mimic row coupled to a closure at one iteration.

    In the parallel four-bar the coupler joint angle is minus the crank angle; a mimic row
    stating the same relationship competes with the connect rows in an iterative sweep. The eliminated error is float32
    rounding of the joint angles (about 6e-8 rad per ulp at 0.6 rad): within 16 ulp with world-axis closure rows, and
    within 64 ulp with eigenbasis rows, whose in-plane directions the elimination regularizes differently.
    """
    for basis, bound in (("world", 1.0e-6), ("eig", 4.0e-6)):
        errors = []
        for enabled in (False, True):
            builder = _build_four_bar()
            builder.set_joint_mimic(1, 0, coeffs=(0.0, -1.0))
            model = builder.finalize(device=device)
            solver = SolverSteel(
                model,
                solve_mode="serial",
                iterations=1,
                baumgarte=0.1,
                enable_bilateral_preelimination=enabled,
                closure_row_basis=basis,
            )
            test.assertEqual(solver._preelim_active, enabled)
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            targets = model.joint_target_q.numpy().copy()
            targets[0] = 0.6
            control.joint_target_q.assign(targets)
            worst = 0.0
            for step in range(480):
                solver.step(state_0, state_1, control, None, DT)
                state_0, state_1 = state_1, state_0
                q = state_0.joint_q.numpy()
                residual = abs(float(q[1] + q[0]))
                test.assertTrue(np.isfinite(residual), f"{basis}, elimination {enabled}, step {step}: {residual}")
                worst = max(worst, residual)
            test.assertGreater(abs(float(q[0])), 0.5)
            errors.append(worst)
        with test.subTest(closure_row_basis=basis):
            test.assertGreater(
                errors[0], 1.0e-5, "iterative baseline unexpectedly tight; the comparison is meaningless"
            )
            test.assertLess(errors[1], bound)
            test.assertLess(errors[1], 0.01 * errors[0], f"iterative {errors[0]:.2e} vs eliminated {errors[1]:.2e}")


def test_preelimination_with_free_body_in_world(test, device):
    """Leave an eliminated, contacting four-bar unchanged by a free body elsewhere in its world.

    The four-bar's coupler rests on the ground, so its contact rows are corrected by the
    elimination. Adding a separate free box gives the world two size groups and the
    gathered (not aliased) world response; the correction must reach it.
    """
    trajectories = []
    for with_box in (False, True):
        builder = _build_four_bar()
        # The coupler's underside is at 0.38 m and starts in contact.
        builder.add_ground_plane(height=0.385)
        if with_box:
            box = builder.add_body(xform=wp.transform(wp.vec3(0.8, 0.0, 0.585), wp.quat_rpy(0.2, 0.1, 0.3)))
            builder.add_shape_box(box, hx=0.08, hy=0.08, hz=0.06)
        model = builder.finalize(device=device)
        solver = SolverSteel(
            model,
            solve_mode="serial",
            iterations=2,
            baumgarte=0.1,
            articulation_constraint_max=64,
            enable_bilateral_preelimination=True,
        )
        test.assertTrue(solver._preelim_active)
        test.assertEqual(solver._jy_world_aliased, not with_box)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        targets = model.joint_target_q.numpy().copy()
        targets[0] = 0.6
        control.joint_target_q.assign(targets)
        trajectory = []
        for _ in range(120):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            state_0, state_1 = state_1, state_0
            trajectory.append(state_0.joint_q.numpy()[:3].copy())
        test.assertTrue(np.isfinite(state_0.body_q.numpy()).all())
        test.assertFalse(bool(solver.constraint_overflow.numpy().any()))
        trajectories.append(np.asarray(trajectory))
    np.testing.assert_allclose(trajectories[1], trajectories[0], atol=1.0e-4)


def test_mechanism_behavior_preserved(test, device):
    """Keep the rocker tracking the crank through the closed loop (parallel four-bar)."""
    _, _, state, _ = _run_four_bar(device, enable_bilateral_preelimination=True, iterations=16)
    q = state.joint_q.numpy()
    test.assertAlmostEqual(q[2], q[0], delta=0.08)
    test.assertGreater(abs(q[2]), 0.3, "rocker did not move: loop not transmitting")


def test_rows_remain_allocated(test, device):
    """Keep eliminated rows in their dense slots and in the sweep."""
    solver, _, _, _ = _run_four_bar(device, steps=60, enable_bilateral_preelimination=True)
    counts = solver._constraint_count.numpy()
    rows = solver._row_type.numpy()
    seen = set()
    for w in range(rows.shape[0]):
        seen.update(rows[w, : counts[w]].tolist())
    test.assertIn(int(PGS_CONSTRAINT_TYPE_CONNECT), seen)


def test_prescribed_parent_closure_warns_and_falls_back(test, device):
    """Disable elimination for the whole solver when a closure has a kinematic or world parent."""
    b, _, _, _ = _build_carried_load()
    with test.assertWarnsRegex(newton.NewtonWarning, "kinematic or world parent.*whole solver"):
        solver = SolverSteel(b.finalize(device=device), enable_bilateral_preelimination=True)
    test.assertFalse(solver._preelim_active)
    test.assertEqual(solver._connect_count, 3)

    # An eligible four-bar is eliminated alone, but not next to a world-parent closure.
    eligible = SolverSteel(
        _build_four_bar().finalize(device=device), solve_mode="serial", enable_bilateral_preelimination=True
    )
    test.assertTrue(eligible._preelim_active)
    b = _build_four_bar()
    load = b.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
        b.add_joint_ball(-1, load, parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()))
    with test.assertWarnsRegex(newton.NewtonWarning, "whole solver"):
        mixed = SolverSteel(b.finalize(device=device), enable_bilateral_preelimination=True)
    test.assertFalse(mixed._preelim_active)
    test.assertEqual(mixed._preelim_count, 0)
    test.assertEqual(mixed._connect_count, 2)


def test_preelimination_capture_matches_eager(test, device):
    """Replay the pre-eliminated four-bar's eager trajectory from a CUDA graph."""
    model = _build_four_bar().finalize(device=device)
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)
    options = {"iterations": 2, "baumgarte": 0.1, "enable_bilateral_preelimination": True}
    eager, captured = (
        SolverSteel(model, **options),
        SolverSteel(model, **options),
    )
    e0, e1 = model.state(), model.state()
    c0, c1 = model.state(), model.state()

    def step_pair(solver, s0, s1):
        solver.step(s0, s1, control, None, DT)
        solver.step(s1, s0, control, None, DT)

    step_pair(captured, c0, c1)
    step_pair(eager, e0, e1)
    # Capturing records the launches without running them.
    with wp.ScopedCapture(device=device) as capture:
        step_pair(captured, c0, c1)
    for _ in range(60):
        wp.capture_launch(capture.graph)
        step_pair(eager, e0, e1)
    np.testing.assert_allclose(c0.joint_q.numpy(), e0.joint_q.numpy(), atol=2.0e-5)
    test.assertLess(_loop_anchor_gap(model, c0), 2.0e-5)


def _run_loaded_four_bar(device, contact_warmstart):
    """Rest a 1 kg box on an eliminated four-bar's coupler; return the solver, worst gap and carried impulse."""
    builder = _build_four_bar()
    box = builder.add_body(xform=wp.transform(wp.vec3(0.2, 0.0, 0.4705), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model,
        solve_mode="serial",
        iterations=1,
        baumgarte=0.1,
        articulation_constraint_max=64,
        friction_anchor_beta=0.0,
        enable_bilateral_preelimination=True,
        contact_warmstart=contact_warmstart,
    )
    pipeline = newton.CollisionPipeline(model, contact_matching="latest")
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    gap_max = carried = 0.0
    for step in range(240):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        if step >= 20:
            gap_max = max(gap_max, _loop_anchor_gap(model, state_0))
        if contact_warmstart:
            history = solver._ws_prev_impulses.numpy()[0]
            contact_rows = solver._ws_prev_row_type.numpy()[0] == PGS_CONSTRAINT_TYPE_CONTACT
            carried = max(carried, float(np.abs(history[contact_rows]).max(initial=0.0)))
    return solver, model, state_0, box, gap_max, carried


def test_warmstart_with_preelimination_holds_a_loaded_closure(test, device):
    """Warm start a contact that loads an eliminated closure; the closure stays tight and the box rests.

    The carried contact impulse is installed into the velocity before the bilateral projection,
    so it cannot reopen the closure.
    """
    solver, model, state, box, gap_warm, carried = _run_loaded_four_bar(device, contact_warmstart=True)
    _, _, _, _, gap_cold, _ = _run_loaded_four_bar(device, contact_warmstart=False)
    test.assertTrue(solver._preelim_active)
    # The carried contact history is the box's weight impulse, m g dt.
    weight_impulse = float(model.body_mass.numpy()[box]) * 9.81 * DT
    test.assertAlmostEqual(carried, weight_impulse, delta=0.2 * weight_impulse)
    test.assertLess(gap_warm, 1.0e-6)
    test.assertLessEqual(gap_warm, gap_cold)
    test.assertAlmostEqual(float(state.body_q.numpy()[box, 2]), 0.47, delta=1.0e-3)


def test_propagation_keeps_iterative_mimic_rows(test, device):
    """Keep iterative mimic rows with the propagation responses; pre-elimination falls back with a warning."""
    builder, _, _ = _build_two_revolute_chain(0.0, 1.0)
    model = builder.finalize(device=device)
    for solve_mode in ("serial", "colored"):
        with test.subTest(solve_mode=solve_mode):
            with test.assertWarnsRegex(newton.NewtonWarning, "propagation"):
                solver = SolverSteel(
                    model,
                    solve_mode=solve_mode,
                    articulated_contact_response="propagation",
                    enable_bilateral_preelimination=True,
                )
            test.assertFalse(solver._preelim_active)
            test.assertGreater(solver._mimic_count, 0)


def test_propagation_rejects_loop_joints(test, device):
    """Reject loop-closing joints with the propagation responses."""
    model = _build_four_bar().finalize(device=device)
    for solve_mode in ("serial", "colored"):
        with test.subTest(solve_mode=solve_mode):
            with test.assertRaisesRegex(NotImplementedError, "Loop-closing joints.*articulated_contact_response"):
                SolverSteel(model, solve_mode=solve_mode, articulated_contact_response="propagation")


class TestSteelPreelimination(unittest.TestCase):
    pass


class TestSteelPreeliminationPropagation(unittest.TestCase):
    pass


for _name in (
    "test_default_preserves_all_bilateral_trajectory",
    "test_mimics_can_remain_iterative_when_total_rows_exceed_capacity",
    "test_closure_held_at_low_iterations",
    "test_mimic_held_at_low_iterations",
    "test_preelimination_with_free_body_in_world",
    "test_mechanism_behavior_preserved",
    "test_rows_remain_allocated",
    "test_prescribed_parent_closure_warns_and_falls_back",
    "test_preelimination_capture_matches_eager",
    "test_warmstart_with_preelimination_holds_a_loaded_closure",
):
    add_function_test(TestSteelPreelimination, _name, globals()[_name], devices=cuda_devices)


add_function_test(
    TestSteelPreeliminationPropagation,
    "test_propagation_keeps_iterative_mimic_rows",
    test_propagation_keeps_iterative_mimic_rows,
    devices=cuda_devices,
)


add_function_test(
    TestSteelPreeliminationPropagation,
    "test_propagation_rejects_loop_joints",
    test_propagation_rejects_loop_joints,
    devices=cuda_devices,
)


def _build_mimic_layout(joint_type):
    """Build a joint-owned mimic pair after a free base in one articulation."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joints = [builder.add_joint_free(child=base)]
    parent = base
    for _ in range(2):
        child = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        linear = []
        angular = []
        if joint_type == newton.JointType.PRISMATIC:
            linear = [newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X)]
        elif joint_type == newton.JointType.REVOLUTE:
            angular = [newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)]
        elif joint_type == newton.JointType.D6:
            linear = [
                newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
            ]
            angular = [
                newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
            ]
        if joint_type == newton.JointType.BALL:
            joint = builder.add_joint_ball(parent=parent, child=child)
        elif joint_type == newton.JointType.FREE:
            joint = builder.add_joint_free(parent=parent, child=child)
        elif joint_type == newton.JointType.DISTANCE:
            joint = builder.add_joint_distance(parent=parent, child=child)
        else:
            joint = builder.add_joint(joint_type, parent=parent, child=child, linear_axes=linear, angular_axes=angular)
        joints.append(joint)
        parent = child
    builder.add_articulation(joints)
    if joint_type in (newton.JointType.BALL, newton.JointType.FREE, newton.JointType.DISTANCE):
        # Bypass the authoring guard to exercise defensive solver handling of
        # unsupported metadata supplied directly by callers.
        builder.joint_mimic_joint[joints[2]] = joints[1]
        builder.joint_mimic_coeffs[joints[2]] = (0.1, -0.5)
    else:
        builder.set_joint_mimic(joints[2], joints[1], coeffs=(0.1, -0.5))
    return builder, joints[1], joints[2]


def _run_model(model, leader_target: float, steps: int, **solver_kwargs):
    solver = SolverSteel(model, iterations=16, baumgarte=0.1, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = leader_target
    control.joint_target_q.assign(targets)
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    return solver, state_0.joint_q.numpy()


def _run_chain(device, coef0: float, coef1: float, leader_target: float, steps: int = 600, equality: bool = False):
    builder, _, _ = _build_two_revolute_chain(coef0, coef1, equality=equality)
    return _run_model(builder.finalize(device=device), leader_target, steps)


def check_reject_quaternion_mimics_at_construction(test, device, **solver_kwargs):
    """Reject joint-owned mimics whose position and velocity layouts differ."""
    for joint_type in (newton.JointType.BALL, newton.JointType.FREE, newton.JointType.DISTANCE):
        with test.subTest(joint_type=joint_type):
            builder, _, follower = _build_mimic_layout(joint_type)
            model = builder.finalize(device=device)
            q_start = model.joint_q_start.numpy()
            qd_start = model.joint_qd_start.numpy()
            test.assertNotEqual(q_start[follower + 1] - q_start[follower], qd_start[follower + 1] - qd_start[follower])
            with test.assertRaisesRegex(NotImplementedError, "mimic joint .* position and velocity"):
                SolverSteel(model, **solver_kwargs)


def check_scalar_and_d6_mimic_coordinate_maps(test, device, **solver_kwargs):
    """Preserve componentwise mimic maps after a quaternion-layout free base."""
    for joint_type, dimensions in (
        (newton.JointType.REVOLUTE, 1),
        (newton.JointType.PRISMATIC, 1),
        (newton.JointType.D6, 6),
    ):
        with test.subTest(joint_type=joint_type):
            builder, leader, follower = _build_mimic_layout(joint_type)
            model = builder.finalize(device=device)
            solver = SolverSteel(model, **solver_kwargs)
            test.assertEqual(solver._mimic_count, dimensions)
            for suffix, start, joint in (
                ("q0", model.joint_q_start, follower),
                ("q1", model.joint_q_start, leader),
                ("dof0", model.joint_qd_start, follower),
                ("dof1", model.joint_qd_start, leader),
            ):
                expected = np.arange(int(start.numpy()[joint]), int(start.numpy()[joint]) + dimensions)
                np.testing.assert_array_equal(getattr(solver, f"_mimic_{suffix}").numpy(), expected)
            np.testing.assert_array_equal(solver._mimic_equality.numpy(), np.full(dimensions, -1))


def test_reject_quaternion_mimics_at_construction(test, device):
    """Reject mimics of BALL, FREE and DISTANCE joints at construction."""
    check_reject_quaternion_mimics_at_construction(test, device, solve_mode="serial")


def test_scalar_and_d6_mimic_coordinate_maps(test, device):
    """Map scalar and D6 mimic followers to their coordinate rows."""
    check_scalar_and_d6_mimic_coordinate_maps(test, device, solve_mode="serial")


def test_cross_articulation_mimic_is_rejected(test, device):
    """Reject a joint equality between two articulations instead of ignoring it."""
    template, j_leader, j_follower = _build_two_revolute_chain(0.0, 1.0)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_builder(template)
    builder.add_builder(template)
    # The follower of the second copy follows the leader of the first copy.
    newton.solvers.mujoco.add_equality_joint(builder, j_follower + 2, j_leader)
    with test.assertRaisesRegex(NotImplementedError, "of one articulation"):
        SolverSteel(builder.finalize(device=device))


def test_identity_mimic_tracks_leader(test, device):
    """Track the driven leader with the undriven follower joint under a 1:1 mimic."""
    _, q = _run_chain(device, coef0=0.0, coef1=1.0, leader_target=0.5)
    test.assertAlmostEqual(q[0], 0.5, delta=0.05)
    test.assertAlmostEqual(q[1], q[0], delta=0.02)


def test_joint_equality_tracks_leader(test, device):
    """Couple the follower through a MuJoCo joint equality row."""
    _, q = _run_chain(device, coef0=0.1, coef1=-0.5, leader_target=0.6, equality=True)
    test.assertAlmostEqual(q[1], 0.1 - 0.5 * q[0], delta=0.02)


def _has_mimic_row(solver) -> bool:
    row_types = solver._row_type.numpy()
    counts = solver._constraint_count.numpy()
    return any(PGS_CONSTRAINT_TYPE_MIMIC in row_types[w, : counts[w]] for w in range(row_types.shape[0]))


def _check_runtime_coefficient_change(test, device, equality: bool):
    builder, _, follower = _build_two_revolute_chain(0.0, 1.0, equality=equality)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=16, baumgarte=0.1)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = 0.6
    control.joint_target_q.assign(targets)

    def simulate():
        for _ in range(2):
            solver.step(state_0, state_1, control, None, DT)
            solver.step(state_1, state_0, control, None, DT)

    simulate()
    with wp.ScopedCapture(device=device) as capture:
        simulate()
    for _ in range(150):
        wp.capture_launch(capture.graph)
    q = state_0.joint_q.numpy()
    test.assertAlmostEqual(q[1], q[0], delta=0.02)

    if equality:
        coeffs = model.mujoco.equality_constraint_polycoef.numpy()
        coeffs[0, :2] = (0.1, -0.5)
        model.mujoco.equality_constraint_polycoef.assign(coeffs)
    else:
        coeffs = model.joint_mimic_coeffs.numpy()
        coeffs[follower] = (0.1, -0.5)
        model.joint_mimic_coeffs.assign(coeffs)
    for _ in range(150):
        wp.capture_launch(capture.graph)
    q = state_0.joint_q.numpy()
    test.assertTrue(np.isfinite(q).all())
    test.assertAlmostEqual(q[1], 0.1 - 0.5 * q[0], delta=0.02)
    if not equality:
        return

    model.mujoco.equality_constraint_enabled.fill_(False)
    wp.capture_launch(capture.graph)
    test.assertFalse(_has_mimic_row(solver))

    # A replaced array takes effect with an eager notification.
    model.mujoco.equality_constraint_enabled = wp.ones(1, dtype=wp.bool, device=device)
    solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
    solver.step(state_0, state_1, control, None, DT)
    test.assertTrue(_has_mimic_row(solver))


def test_runtime_coefficient_change(test, device):
    """Read mimic coefficients and equality enabled flags every step, also from a captured graph."""
    for equality in (False, True):
        with test.subTest(equality=equality):
            _check_runtime_coefficient_change(test, device, equality)


def test_mimic_row_is_assembled(test, device):
    """Assemble a mimic row that carries the coupling."""
    solver, _ = _run_chain(device, coef0=0.0, coef1=1.0, leader_target=0.5, steps=10)
    test.assertTrue(_has_mimic_row(solver))


def test_replicated_mimics_have_articulation_local_ranges(test, device):
    """Use one compact lookup range per articulation for replicated mimic rows."""
    template, _, _ = _build_two_revolute_chain(coef0=0.0, coef1=1.0)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(template, copy_count=4)
    solver = SolverSteel(builder.finalize(device=device))
    test.assertEqual(solver._mimic_art_start.numpy().tolist(), [0, 1, 2, 3, 4])
    test.assertEqual(solver._mimic_art_list.numpy().tolist(), [0, 1, 2, 3])


def test_disabled_mimic_is_ignored(test, device):
    """Leave the follower joint uncoupled under a disabled joint equality row."""
    builder, _, _ = _build_two_revolute_chain(0.0, 1.0, equality=True, enabled=False)
    _, q = _run_model(builder.finalize(device=device), leader_target=0.5, steps=600)
    test.assertAlmostEqual(q[0], 0.5, delta=0.05)
    # The undriven follower swings freely; it must not sit at the leader angle.
    test.assertNotAlmostEqual(q[1], q[0], delta=0.02)


def test_mimic_row_overflow_is_reported(test, device):
    """Drop and flag a mimic row beyond articulation_constraint_max rather than keep part of it."""
    builder, _, _ = _build_two_revolute_chain(0.0, 1.0)
    model = builder.finalize(device=device)
    # A zero activation gap keeps the (far) joint-limit rows out of the single row slot.
    options = {"articulation_constraint_max": 1, "joint_limit_activation_gap": 0.0, "warn_constraint_overflow": False}
    solver = SolverSteel(model, **options)
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, DT)
    test.assertEqual(int(solver._mimic_slot.numpy()[0]), 0)
    test.assertFalse(bool(solver.constraint_overflow.numpy()[0]))

    # A second, consistent row on the other joint (identity coupling in both directions).
    newton.solvers.mujoco.add_equality_joint(builder, 0, 1)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, **options)
    state_0, state_1 = model.state(), model.state()
    solver.step(state_0, state_1, model.control(), None, DT)
    test.assertEqual(int(solver._constraint_count.numpy()[0]), 1)
    test.assertTrue(bool(solver.constraint_overflow.numpy()[0]))
    with test.assertRaises(RuntimeError):
        solver.check_constraint_capacity()


class TestSteelMimicLayout(unittest.TestCase):
    pass


class TestSteelMimic(unittest.TestCase):
    pass


for _name in (
    "test_reject_quaternion_mimics_at_construction",
    "test_scalar_and_d6_mimic_coordinate_maps",
    "test_cross_articulation_mimic_is_rejected",
):
    add_function_test(TestSteelMimicLayout, _name, globals()[_name], devices=cuda_devices)


for _name in (
    "test_identity_mimic_tracks_leader",
    "test_joint_equality_tracks_leader",
    "test_runtime_coefficient_change",
    "test_mimic_row_is_assembled",
    "test_replicated_mimics_have_articulation_local_ranges",
    "test_disabled_mimic_is_ignored",
    "test_mimic_row_overflow_is_reported",
):
    add_function_test(TestSteelMimic, _name, globals()[_name], devices=cuda_devices)


SPRING_KEYS = ("mujoco:dof_passive_stiffness", "mujoco:dof_springref", "mujoco:dof_ref")


def _hinge_model(device, *, damping: float, spring_k: float | None = None, spring_ref: float = 0.5, **joint_kwargs):
    """A fixed-base link on a revolute Z joint, so gravity exerts no torque about the axis.

    ``spring_k`` sets the core passive spring stiffness.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    link = builder.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(link, hx=0.1, hy=0.02, hz=0.02)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        damping=damping,
        stiffness=spring_k,
        rest_q=spring_ref,
        **joint_kwargs,
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _run_springs(model, solver, steps: int, qd0: float = 0.0):
    state_0, state_1 = model.state(), model.state()
    if qd0 != 0.0:
        qd = state_0.joint_qd.numpy()
        qd[0] = qd0
        state_0.joint_qd.assign(qd)
    control = model.control()
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    return state_0


def _construct(test, model, *, solve_mode="serial", **solver_kwargs):
    """Construct silently, including when the model has passive spring properties."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = SolverSteel(model, solve_mode=solve_mode, iterations=8, **solver_kwargs)
    test.assertEqual(caught, [], [str(w.message) for w in caught])
    return solver


def test_passive_damping_decays_velocity(test, device, solve_mode="serial"):
    """Decay joint velocity through passive damping; without damping the joint keeps coasting."""
    damped_model = _hinge_model(device, damping=0.02)
    undamped_model = _hinge_model(device, damping=0.0)
    damped = _run_springs(damped_model, _construct(test, damped_model, solve_mode=solve_mode), 480, qd0=5.0)
    undamped = _run_springs(undamped_model, _construct(test, undamped_model, solve_mode=solve_mode), 480, qd0=5.0)
    qd_damped = abs(float(damped.joint_qd.numpy()[0]))
    qd_undamped = abs(float(undamped.joint_qd.numpy()[0]))
    test.assertGreater(qd_undamped, 4.0, "undamped joint should keep coasting")
    test.assertLess(qd_damped, 0.2 * qd_undamped)


SPRING_MASS = 1.0


SPRING_ARMATURE = 0.1


# (stiffness, rest_q, initial q) of the prismatic, revolute, D6 linear and D6 angular spring DOFs.
SPRING_DOFS = ((40.0, 0.2, -0.1), (25.0, -0.4, 0.3), (60.0, 0.05, 0.25), (30.0, 0.6, 0.0))


# The free body ahead of the spring joints holds coordinates 0-6 and DOFs 0-5.
SPRING_COORDS = slice(7, 11)


def _spring_scene(device, *, stiffness: tuple[float, ...] | None = None, rest_q: tuple[float, ...] | None = None):
    """A free body, a prismatic joint, and a welded root branching into a revolute and a two-axis D6 joint.

    Gravity is off and every center of mass lies on its joint axes, so each spring DOF is an independent
    oscillator of mass ``SPRING_MASS + SPRING_ARMATURE``. The free body's quaternion offsets the spring
    joints' coordinate indices from their DOF indices, and the branch gives ``parallel_tree`` a tree plan.
    """
    stiffness = tuple(k for k, _, _ in SPRING_DOFS) if stiffness is None else stiffness
    rest_q = tuple(r for _, r, _ in SPRING_DOFS) if rest_q is None else rest_q
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.eye(3) * SPRING_MASS)
    builder.add_body(xform=wp.transform(wp.vec3(0.0, 2.0, 0.0), wp.quat_identity()), mass=SPRING_MASS, inertia=inertia)

    def link(x):
        return builder.add_link(
            xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), mass=SPRING_MASS, inertia=inertia
        )

    def parent_xform(x):
        return wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())

    def axis(index, direction):
        return newton.ModelBuilder.JointDofConfig(
            axis=direction, stiffness=stiffness[index], rest_q=rest_q[index], armature=SPRING_ARMATURE
        )

    slider = builder.add_joint_prismatic(
        -1,
        link(0.0),
        axis=newton.Axis.X,
        stiffness=stiffness[0],
        rest_q=rest_q[0],
        armature=SPRING_ARMATURE,
        parent_xform=parent_xform(0.0),
    )
    builder.add_articulation([slider])
    root = link(1.0)
    branch = [
        builder.add_joint_fixed(-1, root, parent_xform=parent_xform(1.0)),
        builder.add_joint_revolute(
            root,
            link(1.0),
            axis=newton.Axis.Z,
            stiffness=stiffness[1],
            rest_q=rest_q[1],
            armature=SPRING_ARMATURE,
        ),
        builder.add_joint_d6(
            root,
            link(2.0),
            linear_axes=[axis(2, newton.Axis.X)],
            angular_axes=[axis(3, newton.Axis.Z)],
            parent_xform=parent_xform(1.0),
        ),
    ]
    builder.add_articulation(branch)
    model = builder.finalize(device=device)
    q = model.joint_q.numpy()
    q[SPRING_COORDS] = [q0 for _, _, q0 in SPRING_DOFS]
    model.joint_q.assign(q)
    return model


def _spring_reference(steps: int, *, damping: float = 0.0):
    """Explicit spring force with Steel's symplectic Euler update, one independent oscillator per DOF."""
    k = np.array([entry[0] for entry in SPRING_DOFS])
    rest = np.array([entry[1] for entry in SPRING_DOFS])
    q = np.array([entry[2] for entry in SPRING_DOFS])
    qd = np.zeros_like(q)
    history = []
    for _ in range(steps):
        qd = qd + DT * (k * (rest - q) - damping * qd) / (SPRING_MASS + SPRING_ARMATURE)
        q = q + DT * qd
        history.append(q.copy())
    return np.asarray(history)


def _spring_trajectory(model, solver, steps: int, *, qd0: float = 0.0):
    state_0, state_1 = model.state(), model.state()
    if qd0 != 0.0:
        qd = state_0.joint_qd.numpy()
        qd[6:10] = qd0
        state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    history = []
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        history.append(state_0.joint_q.numpy().copy())
    return np.asarray(history)


SPRING_STEPS = 240


def test_springs_match_explicit_reference(test, device, solve_mode="serial", **solver_kwargs):
    """Oscillate PRISMATIC, REVOLUTE and D6 springs about their rest coordinates as the explicit reference does."""
    model = _spring_scene(device)
    solver = _construct(test, model, solve_mode=solve_mode, **solver_kwargs)
    test.assertEqual(solver._tree_plan is not None, solver_kwargs.get("parallel_tree", False))
    history = _spring_trajectory(model, solver, SPRING_STEPS)
    reference = _spring_reference(SPRING_STEPS)
    np.testing.assert_allclose(history[:, SPRING_COORDS], reference, rtol=0.0, atol=1.0e-5)
    # The discrete oscillator stays within the time-discretization error of the analytic one.
    stiffness, rest, q0 = (np.array(column) for column in zip(*SPRING_DOFS, strict=True))
    omega = np.sqrt(stiffness / (SPRING_MASS + SPRING_ARMATURE))
    time = DT * np.arange(1, SPRING_STEPS + 1)
    analytic = rest + (q0 - rest) * np.cos(np.outer(time, omega))
    np.testing.assert_allclose(history[:, SPRING_COORDS], analytic, rtol=0.0, atol=1.0e-2)
    # The run spans more than half of every period, so each DOF swings through its rest coordinate.
    test.assertTrue(np.all(np.min(history[:, SPRING_COORDS] - rest, axis=0) < -0.05))
    test.assertTrue(np.all(np.max(history[:, SPRING_COORDS] - rest, axis=0) > 0.05))
    # The free body carries no spring and stays put.
    np.testing.assert_array_equal(history[:, :7], np.broadcast_to(model.joint_q.numpy()[:7], (SPRING_STEPS, 7)))


def test_zero_stiffness_ignores_rest_coordinates(test, device, solve_mode="serial", **solver_kwargs):
    """Step bitwise like a scene with default rest coordinates when every spring stiffness is zero."""
    zeros = (0.0,) * len(SPRING_DOFS)
    trajectories = []
    for rest_q in (None, zeros):
        model = _spring_scene(device, stiffness=zeros, rest_q=rest_q)
        solver = _construct(test, model, solve_mode=solve_mode, **solver_kwargs)
        trajectories.append(_spring_trajectory(model, solver, 60, qd0=0.5))
    np.testing.assert_array_equal(trajectories[0], trajectories[1])
    # Without a spring each DOF coasts at its initial velocity.
    q0 = np.array([q for _, _, q in SPRING_DOFS])
    np.testing.assert_allclose(trajectories[0][-1, SPRING_COORDS], q0 + 60 * DT * 0.5, atol=1.0e-5)


def test_damped_spring_settles_at_rest_coordinate(test, device, solve_mode="serial", **solver_kwargs):
    """Settle an undriven, damped hinge at its passive spring's rest coordinate."""
    model = _hinge_model(device, damping=0.05, spring_k=0.5, spring_ref=0.5)
    state = _run_springs(model, _construct(test, model, solve_mode=solve_mode, **solver_kwargs), 1200)
    np.testing.assert_allclose(state.joint_q.numpy(), [0.5], atol=0.02)


def test_rest_coordinate_beyond_the_limit_preloads_the_joint(test, device, solve_mode="serial"):
    """Press a joint against its upper limit with a rest coordinate it cannot reach."""
    model = _hinge_model(device, damping=0.05, spring_k=0.5, spring_ref=2.62, limit_lower=-10.0, limit_upper=0.3)
    solver = _construct(test, model, solve_mode=solve_mode, enable_joint_limits=True)
    state = _run_springs(model, solver, 1200)
    np.testing.assert_allclose(state.joint_q.numpy(), [0.3], atol=0.03)


def _first_step_tau(model, solver):
    state_0, state_1 = model.state(), model.state()
    state_0.joint_qd.fill_(1.0)
    solver.step(state_0, state_1, model.control(), None, DT)
    return solver._joint_tau.numpy().copy()


def test_spring_edits_follow_their_notifications(test, device, solve_mode="serial"):
    """Re-read stiffness on DOF force notifications and rest coordinates on reference-pose notifications."""
    model = _hinge_model(device, damping=0.0, spring_k=0.0, spring_ref=0.5)
    solver = _construct(test, model, solve_mode=solve_mode)
    model.joint_stiffness.assign([4.0])
    model.joint_damping.assign([3.0])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    # 4 * (0.5 - 0) spring torque against 3 * 1 damping torque.
    np.testing.assert_allclose(_first_step_tau(model, solver), [-1.0], atol=1.0e-6)
    model.joint_rest_q.assign([0.25])
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    np.testing.assert_allclose(_first_step_tau(model, solver), [-1.0], atol=1.0e-6)
    solver.notify_model_changed(newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
    np.testing.assert_allclose(_first_step_tau(model, solver), [-2.0], atol=1.0e-6)
    # A replaced array is re-read too.
    model.joint_stiffness = wp.array([12.0], dtype=wp.float32, device=device)
    model.joint_rest_q = wp.array([0.5], dtype=wp.float32, device=device)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    np.testing.assert_allclose(_first_step_tau(model, solver), [3.0], atol=1.0e-6)


def test_captured_spring_notifications_apply_in_place_edits(test, device):
    """Replay captured DOF force and reference-pose notifications after in-place spring edits."""
    model = _hinge_model(device, damping=3.0, spring_k=4.0, spring_ref=0.5)
    solver = _construct(test, model)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    flags = newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES | newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
    solver.notify_model_changed(flags)
    solver.step(state_0, state_1, control, None, DT)
    with wp.ScopedCapture(device) as capture:
        solver.notify_model_changed(flags)
        solver.step(state_0, state_1, control, None, DT)
    taus = []
    for stiffness, rest_q in ((4.0, 0.5), (2.0, -0.5)):
        model.joint_stiffness.assign([stiffness])
        model.joint_rest_q.assign([rest_q])
        state_0.joint_q.zero_()
        state_0.joint_qd.fill_(1.0)
        wp.capture_launch(capture.graph)
        taus.append(float(solver._joint_tau.numpy()[0]))
    np.testing.assert_allclose(taus, [4.0 * 0.5 - 3.0, 2.0 * -0.5 - 3.0], atol=1.0e-6)


def test_springs_skip_unsupported_joint_types(test, device, solve_mode="serial"):
    """Keep stiffness only on tree PRISMATIC, REVOLUTE and D6 DOFs and warn about the rest, across construction and notifications."""
    builder, loop_joint = _build_square_loop("revolute")
    inertia = wp.mat33(np.eye(3) * 0.01)
    links = [
        builder.add_link(
            xform=wp.transform(wp.vec3(3.0 + 0.3 * i, 0.0, 1.0), wp.quat_identity()), mass=0.5, inertia=inertia
        )
        for i in range(3)
    ]
    hinge = wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity())
    joints = [
        builder.add_joint_free(child=links[0]),
        builder.add_joint_ball(parent=links[0], child=links[1], parent_xform=hinge),
        builder.add_joint_revolute(parent=links[1], child=links[2], parent_xform=hinge, axis=newton.Axis.Z),
    ]
    builder.add_articulation(joints)
    # A REVOLUTE joint in no articulation, whose child is in none either, is not simulated.
    unowned_link = builder.add_link(
        xform=wp.transform(wp.vec3(5.0, 0.0, 1.0), wp.quat_identity()), mass=0.5, inertia=inertia
    )
    builder.add_joint_revolute(parent=-1, child=unowned_link, axis=newton.Axis.Z)
    builder.joint_stiffness = [5.0] * builder.joint_dof_count
    model = builder.finalize(device=device, skip_validation_joints=True)
    # The square's four tree hinges and the finger hinge carry springs; the loop, FREE, BALL and unowned joints do not.
    qd_start = model.joint_qd_start.numpy()
    sprung = np.zeros(model.joint_dof_count, dtype=bool)
    sprung[qd_start[joints[2]]] = True
    sprung[: qd_start[loop_joint]] = True

    def warnings_of(call, *patterns):
        """Run ``call`` and assert it emits exactly one NewtonWarning per pattern, in order."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call()
        test.assertEqual([w.category for w in caught], [newton.NewtonWarning] * len(patterns), caught)
        for w, pattern in zip(caught, patterns, strict=True):
            test.assertRegex(str(w.message), pattern)
        return result

    # The REVOLUTE loop warns about its own inputs; the FREE, BALL and unowned joints' 10 DOFs warn here.
    expected = ("loop-closing REVOLUTE joint .* spring stiffness", "stiffness on 10 DOF")
    solver = warnings_of(lambda: SolverSteel(model, solve_mode=solve_mode), *expected)
    np.testing.assert_array_equal(solver._passive_spring_stiffness.numpy(), np.where(sprung, 5.0, 0.0))
    model.joint_stiffness.fill_(7.0)
    warnings_of(lambda: solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES), *expected)
    np.testing.assert_array_equal(solver._passive_spring_stiffness.numpy(), np.where(sprung, 7.0, 0.0))

    builder, _ = _build_square_loop("ball")
    builder.joint_stiffness = [5.0] * builder.joint_dof_count
    model = builder.finalize(device=device)
    warnings_of(lambda: SolverSteel(model, solve_mode=solve_mode), "stiffness on 3 DOF")


def test_registration_adds_no_spring_attributes(test, device):
    """Register only Steel's own body attributes, not the MuJoCo spring attributes."""
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    test.assertFalse(any(key in builder.custom_attributes for key in SPRING_KEYS))


class TestSteelSprings(unittest.TestCase):
    pass


add_function_test(
    TestSteelSprings,
    "test_passive_damping_decays_velocity",
    test_passive_damping_decays_velocity,
    devices=get_test_devices(),
)


# Each route launches a different kernel for the inverse-dynamics pass that applies the springs.
SPRING_ROUTES = {
    "_drive_rows": {"drive_mode": "rows"},
    "_parallel_tree": {"parallel_tree": True},
}


add_function_test(
    TestSteelSprings,
    "test_springs_match_explicit_reference",
    test_springs_match_explicit_reference,
    devices=get_test_devices(),
)
for _suffix, _kwargs in SPRING_ROUTES.items():
    add_function_test(
        TestSteelSprings,
        f"test_springs_match_explicit_reference{_suffix}",
        test_springs_match_explicit_reference,
        devices=get_cuda_test_devices(),
        **_kwargs,
    )
for _name, _func in (
    ("test_zero_stiffness_ignores_rest_coordinates", test_zero_stiffness_ignores_rest_coordinates),
    ("test_damped_spring_settles_at_rest_coordinate", test_damped_spring_settles_at_rest_coordinate),
    (
        "test_rest_coordinate_beyond_the_limit_preloads_the_joint",
        test_rest_coordinate_beyond_the_limit_preloads_the_joint,
    ),
    ("test_spring_edits_follow_their_notifications", test_spring_edits_follow_their_notifications),
):
    add_function_test(TestSteelSprings, _name, _func, devices=get_test_devices())
add_function_test(
    TestSteelSprings,
    "test_captured_spring_notifications_apply_in_place_edits",
    test_captured_spring_notifications_apply_in_place_edits,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelSprings,
    "test_springs_skip_unsupported_joint_types",
    test_springs_skip_unsupported_joint_types,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelSprings,
    "test_registration_adds_no_spring_attributes",
    test_registration_adds_no_spring_attributes,
    devices=None,
)


DT_free_base_momentum = 1.0 / 200.0


STEPS = 60


# Spin about x, transverse to the stack axis, so the composite COM offset is swept through the
# rotation. A spin parallel to the offset cannot excite the term at all.
OMEGA = (20.0, 0.0, 0.0)


LINK_MASS = 1.0


LINK_HALF = 0.10  # half the stack spacing; the composite COM sits this far above the root COM


def _link_inertia(mass, radius=0.05, height=0.20):
    """Solid-cylinder inertia tensor about the link's own centre of mass."""
    i_xy = mass * (3.0 * radius**2 + height**2) / 12.0
    i_z = 0.5 * mass * radius**2
    return wp.mat33(i_xy, 0.0, 0.0, 0.0, i_xy, 0.0, 0.0, 0.0, i_z)


def _build_welded_pair(device, root_com_z=0.0):
    """Two links welded by a fixed joint: composite COM sits ``LINK_HALF`` above the root COM.

    ``root_com_z`` offsets the root link's own centre of mass from its origin, which is the case
    every real robot link has and no bare primitive does.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, root_com_z),
        inertia=_link_inertia(LINK_MASS),
    )
    upper = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=_link_inertia(LINK_MASS),
    )
    free = builder.add_joint_free(parent=-1, child=root)
    weld = builder.add_joint_fixed(
        parent=root,
        child=upper,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free, weld])
    return builder.finalize(device=device)


def _build_equivalent_single(device):
    """One link carrying the welded pair's composite mass properties.

    Same total mass, same centre-of-mass offset from the body origin and same inertia about that
    centre of mass as :func:`_build_welded_pair`, so the two models are the same physical object.
    """
    total = 2.0 * LINK_MASS
    single = _link_inertia(LINK_MASS)
    i_xy = 2.0 * (single[0, 0] + LINK_MASS * LINK_HALF**2)
    i_z = 2.0 * single[2, 2]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=total,
        com=wp.vec3(0.0, 0.0, LINK_HALF),
        inertia=wp.mat33(i_xy, 0.0, 0.0, 0.0, i_xy, 0.0, 0.0, 0.0, i_z),
    )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _build_serial_chain(device, depth=2):
    """Free root followed by ``depth`` revolute links in series, axes transverse to the spin."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    prev = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=_link_inertia(LINK_MASS),
    )
    joints = [builder.add_joint_free(parent=-1, child=prev)]
    for level in range(depth):
        link = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF * (level + 1)), wp.quat_identity()),
            mass=LINK_MASS,
            com=wp.vec3(0.0, 0.0, 0.0),
            inertia=_link_inertia(LINK_MASS),
        )
        joints.append(
            builder.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            )
        )
        prev = link
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _build_single_offset_com_tumbling(device):
    """One free link with a triaxial inertia and a centre of mass offset from its origin.

    Distinct principal moments let a non-principal spin tumble, so the angular velocity changes
    within every step. The public-to-internal shift's residual is ``(w_out - w_in) x com_offset``
    per step: it needs both the tumble and the offset to be nonzero, which is why bodies spun about
    a principal axis (and every zero-offset primitive) cannot see it. The offset magnitude matches
    a humanoid pelvis.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=2.0 * LINK_MASS,
        com=wp.vec3(0.0, 0.0, -0.076),
        inertia=wp.mat33(0.04, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.06),
    )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _com_velocity(model, state):
    """Centre-of-mass velocity of the whole articulation [m/s]."""
    mass = model.body_mass.numpy().astype(np.float64)
    body_qd = state.body_qd.numpy().astype(np.float64).reshape(-1, 6)
    return (mass[:, None] * body_qd[:, :3]).sum(axis=0) / mass.sum()


def _spin_free_articulation(model, omega=OMEGA, solve_mode="serial"):
    """Spin the articulation with its composite centre of mass at rest, then step.

    Returns the largest centre-of-mass velocity drift [m/s] seen over the run.
    """
    state_0, state_1 = model.state(), model.state()

    # The free joint's linear coordinate is the ROOT body's COM velocity, which for a multi-link
    # articulation is not the composite COM. Give it the orbital velocity that leaves the composite
    # COM at rest, so both models start from the same physical state.
    body_q = state_0.body_q.numpy().astype(np.float64).reshape(-1, 7)
    mass = model.body_mass.numpy().astype(np.float64)
    com_local = model.body_com.numpy().astype(np.float64).reshape(-1, 3)
    com_world = body_q[:, :3] + com_local  # identity orientation at build time
    composite = (mass[:, None] * com_world).sum(axis=0) / mass.sum()
    root_com = com_world[0]

    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = np.cross(np.array(omega), root_com - composite)
    joint_qd[3:6] = omega
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    solver = SolverSteel(model, solve_mode=solve_mode)
    solver._rigid_body_angular_damping.zero_()
    control = model.control()
    reference = _com_velocity(model, state_0)
    worst = 0.0
    for _ in range(STEPS):
        solver.step(state_0, state_1, control, None, DT_free_base_momentum)
        state_0, state_1 = state_1, state_0
        worst = max(worst, float(np.linalg.norm(_com_velocity(model, state_0) - reference)))
    return worst


def test_single_link_conserves_com_velocity(test, device, solve_mode="serial"):
    """Hold the center-of-mass velocity of a lone rotating free body in free fall.

    With no gravity the public-to-internal shift cancels step to step, so this case passes even
    on the defective formulation; it pins the baseline, not the fix. The gravity variant below
    is the discriminating single-body case.
    """
    model = _build_equivalent_single(device)
    test.assertLess(_spin_free_articulation(model, solve_mode=solve_mode), 1e-6)


def test_single_link_offset_com_tumbling(test, device, solve_mode="serial"):
    """Conserve the COM velocity of a lone tumbling free body with an offset center of mass.

    Tumbling changes the angular velocity within each step, so the public-to-internal shift's
    reference-point error stops cancelling step to step: on the defective formulation this body
    drifts at ~0.5 m/s within the run, versus ~1e-7 here, in every ``solve_mode`` and
    ``articulated_contact_response``. This is the single-body case the fix corrects — every
    real robot root link has an offset centre of mass; it fails without the fix.
    """
    model = _build_single_offset_com_tumbling(device)
    test.assertLess(_spin_free_articulation(model, omega=(20.0, 0.5, 0.0), solve_mode=solve_mode), 1e-3)


def test_welded_pair_conserves_com_velocity(test, device, solve_mode="serial"):
    """Hold the COM velocity of a welded two-link articulation to the integrator's own accuracy.

    The pair is the same physical object as the single link above -- same mass, centre of mass
    and inertia -- but its composite centre of mass sits away from the frame origin, so it
    exercises the reference-point bias. Drift over this run is ~0.20 m/s with the per-link
    frame correction and ~1.64 m/s without it; the bound sits between the two.
    """
    model = _build_welded_pair(device)
    test.assertLess(_spin_free_articulation(model, solve_mode=solve_mode), 0.5)


def test_welded_pair_drift_converges_with_timestep(test, device, solve_mode="serial"):
    """Show the residual drift is first-order in dt, not a fixed formulation error.

    Halving the step must roughly halve the drift. A formulation error would sit flat instead,
    which is what distinguished this defect from ordinary truncation error.
    """
    global DT_free_base_momentum  # noqa: PLW0603 - the step size is the quantity under test
    original = DT_free_base_momentum
    try:
        DT_free_base_momentum = 1.0 / 200.0
        coarse = _spin_free_articulation(_build_welded_pair(device), solve_mode=solve_mode)
        DT_free_base_momentum = 1.0 / 400.0
        fine = _spin_free_articulation(_build_welded_pair(device), solve_mode=solve_mode)
    finally:
        DT_free_base_momentum = original
    test.assertGreater(coarse, 0.0)
    test.assertLess(fine, 0.65 * coarse)


def test_offset_root_com_conserves_com_velocity(test, device, solve_mode="serial"):
    """Conserve momentum for a root link whose own COM is offset from its origin.

    This exercises the public-to-internal free-base shift, which is an identity only when the
    frame origin and the coordinate refer to the same point. It is a no-op for a bare primitive
    and the dominant error term for a real robot link.
    """
    model = _build_welded_pair(device, root_com_z=-0.076)
    test.assertLess(_spin_free_articulation(model, solve_mode=solve_mode), 0.5)


def test_matches_featherstone_reference(test, device, solve_mode="serial"):
    """Track SolverFeatherstone on chains deep enough to expose the free base.

    Featherstone solves the same dynamics without Steel's frame re-centring machinery, so
    it is an independent reference. A depth-2 serial chain is the shallowest case that
    distinguishes a correct free-base bias from one that merely looks right on a welded pair.
    """
    model = _build_serial_chain(device, depth=2)
    trajectories = []
    for solver_cls in (SolverFeatherstone, SolverSteel):
        state_0, state_1 = model.state(), model.state()
        joint_qd = state_0.joint_qd.numpy()
        joint_qd[3:6] = OMEGA
        state_0.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        if solver_cls is SolverFeatherstone:
            solver = solver_cls(model, angular_damping=0.0)
        else:
            solver = solver_cls(model, solve_mode=solve_mode)
            solver._default_angular_damping.zero_()
        control = model.control()
        for _ in range(20):
            solver.step(state_0, state_1, control, None, DT_free_base_momentum)
            state_0, state_1 = state_1, state_0
        trajectories.append(state_0.body_qd.numpy().astype(np.float64).copy())
    test.assertLess(float(np.abs(trajectories[0] - trajectories[1]).max()), 1e-4)


class TestSteelFreeBaseMomentum(unittest.TestCase):
    pass


devices = get_cuda_test_devices()


for _name in (
    "test_single_link_conserves_com_velocity",
    "test_single_link_offset_com_tumbling",
    "test_welded_pair_conserves_com_velocity",
    "test_welded_pair_drift_converges_with_timestep",
    "test_offset_root_com_conserves_com_velocity",
    "test_matches_featherstone_reference",
):
    add_function_test(TestSteelFreeBaseMomentum, _name, globals()[_name], devices=get_test_devices())


DT_free_root_predictor = 1.0 / 200.0


STEPS_free_root_predictor = 80


RADIUS = 0.1


# Spin transverse to the slide so omega x v points along +/-z, straight into the contact normal.
OMEGA_Y = 20.0


SLIDE_VX = 2.0


@wp.kernel
def _record_slider_step(
    body_q: wp.array[wp.transform],
    rigid_contact_count: wp.array[int],
    step: int,
    # outputs
    heights: wp.array[float],
    peak_contacts: wp.array[int],
):
    """Record one slider sample without a per-step device synchronization."""
    heights[step] = wp.transform_get_translation(body_q[0])[2]
    peak_contacts[0] = wp.max(peak_contacts[0], rigid_contact_count[0])


def _undamped(model):
    """Disable the per-body angular damping, so the free root keeps its spin."""
    model.steel.rigid_body_angular_damping.zero_()
    return model


def _new_builder(**kwargs):
    builder = newton.ModelBuilder(**kwargs)
    SolverSteel.register_custom_attributes(builder)
    return builder


def _build_slider(device):
    """A frictionless sphere resting on a frictionless ground plane."""
    builder = _new_builder(gravity=(0.0, 0.0, -9.81))
    builder.default_shape_cfg.mu = 0.0
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, RADIUS), wp.quat_identity()),
        mass=1.0,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=wp.mat33(0.004, 0.0, 0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.004),
    )
    builder.add_shape_sphere(body, radius=RADIUS)
    builder.add_articulation([builder.add_joint_free(body)])
    builder.add_ground_plane()
    return _undamped(builder.finalize(device=device))


def _slide_heights(model, omega_y, solve_mode="serial", response="immediate"):
    """Slide the sphere at ``SLIDE_VX`` while spinning at ``omega_y``; return heights and peak contacts."""
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = (SLIDE_VX, 0.0, 0.0)
    joint_qd[3:6] = (0.0, omega_y, 0.0)
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    solver = SolverSteel(model, solve_mode=solve_mode, articulated_contact_response=response)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    control = model.control()
    heights = wp.empty(STEPS_free_root_predictor, dtype=wp.float32, device=model.device)
    peak_contacts = wp.zeros(1, dtype=wp.int32, device=model.device)
    for step in range(STEPS_free_root_predictor):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT_free_root_predictor)
        state_0, state_1 = state_1, state_0
        wp.launch(
            _record_slider_step,
            dim=1,
            inputs=[state_0.body_q, contacts.rigid_contact_count, step],
            outputs=[heights, peak_contacts],
            device=model.device,
        )
    return heights.numpy(), int(peak_contacts.numpy()[0])


def _world_com(model, state):
    """World position of the root body's center of mass [m]."""
    com_local = model.body_com.numpy().astype(np.float64).reshape(-1, 3)[0]
    q = state.body_q.numpy().astype(np.float64).reshape(-1, 7)[0]
    rot = wp.quat(*(float(c) for c in q[3:7]))
    return np.asarray(q[0:3]) + np.asarray(wp.quat_rotate(rot, wp.vec3(*com_local)))


def test_frictionless_slide_is_spin_invariant(test, device, solve_mode="serial", response="immediate"):
    """Keep a frictionless sliding sphere's height trajectory independent of its spin.

    Without friction the spin exerts no force. A predictor missing the ``omega x v`` term feeds
    the normal rows a phantom vertical velocity of ``dt * omega_y * vx`` (0.2 m/s here) and the
    heights diverge by millimetres within the run.
    """
    still, contacts_still = _slide_heights(_build_slider(device), 0.0, solve_mode, response)
    spinning, contacts_spin = _slide_heights(_build_slider(device), OMEGA_Y, solve_mode, response)
    test.assertGreater(min(contacts_still, contacts_spin), 0, "no contacts were generated")
    for label, heights in (("still", still), ("spinning", spinning)):
        test.assertLess(float(np.abs(heights - RADIUS).max()), 2e-3, f"{label} run left the ground support band")
    divergence = float(np.abs(spinning - still).max())
    test.assertLess(divergence, 1e-4, f"spin changed a frictionless slide by {divergence} m")


def test_anchored_spinner_com_stays_put(test, device, solve_mode="serial"):
    """Keep the center of mass of a force-free spinner with an offset joint anchor in place.

    The free joint's coordinate tracks the child anchor frame, offset from the center of mass by
    ``child_xform``; the anchor must orbit the stationary center of mass.
    """
    configs = (
        ("plain-offset", wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()), wp.vec3(0.0, 0.0, 0.0)),
        (
            "rotated-anchor-offset-com",
            wp.transform(wp.vec3(0.1, 0.02, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.7)),
            wp.vec3(0.03, -0.05, 0.02),
        ),
    )
    for label, child_xform, com in configs:
        with test.subTest(config=label):
            builder = _new_builder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(
                mass=1.0, com=com, inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.012, 0.0, 0.0, 0.0, 0.014)
            )
            builder.add_articulation([builder.add_joint_free(body, child_xform=child_xform)])
            model = _undamped(builder.finalize(device=device))
            state_0, state_1 = model.state(), model.state()
            joint_qd = state_0.joint_qd.numpy()
            joint_qd[3:6] = (0.0, 0.0, 10.0)
            state_0.joint_qd.assign(joint_qd)
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            start = _world_com(model, state_0)
            solver = SolverSteel(model, solve_mode=solve_mode)
            drift = 0.0
            for _ in range(STEPS_free_root_predictor):
                solver.step(state_0, state_1, model.control(), None, DT_free_root_predictor)
                state_0, state_1 = state_1, state_0
                drift = max(drift, float(np.linalg.norm(_world_com(model, state_0) - start)))
            test.assertLess(drift, 1e-4, f"COM of a force-free spinner drifted {drift} m")


def test_integrator_transport_identities(test, device):
    """Add ``omega x v * dt`` to a root free joint's linear coordinate and pass a descendant's through."""
    builder = _new_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01)
    parent = builder.add_link(mass=1.0, inertia=inertia)
    child = builder.add_link(xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia)
    root = builder.add_joint_free(parent)
    nested = builder.add_joint_free(child, parent=parent)
    builder.add_articulation([root, nested])
    model = builder.finalize(device=device)

    state = model.state()
    joint_qd = state.joint_qd.numpy()
    joint_qd[0:3] = (0.4, 0.0, 0.0)
    joint_qd[3:6] = (0.0, 0.0, 3.0)
    joint_qd[6:9] = (0.4, 0.0, 0.0)
    joint_qd[9:12] = (0.0, 0.0, 3.0)
    state.joint_qd.assign(joint_qd)
    q_new = wp.zeros_like(state.joint_q)
    qd_new = wp.zeros_like(state.joint_qd)
    wp.launch(
        integrate_generalized_joints,
        dim=model.joint_count,
        inputs=[
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            wp.zeros(model.joint_count, dtype=wp.int32, device=device),
            model.joint_dof_dim,
            model.body_com,
            model.joint_X_c,
            state.joint_q,
            state.joint_qd,
            wp.zeros_like(state.joint_qd),
            DT_free_root_predictor,
            wp.zeros(model.body_count, dtype=wp.float32, device=device),
            wp.zeros(model.body_count, dtype=wp.float32, device=device),
            wp.ones(model.joint_count, dtype=wp.int32, device=device),
        ],
        outputs=[q_new, qd_new],
        device=device,
    )
    out = qd_new.numpy()
    transport = np.cross((0.0, 0.0, 3.0), (0.4, 0.0, 0.0)) * DT_free_root_predictor
    np.testing.assert_allclose(out[0:3], np.array((0.4, 0.0, 0.0)) + transport, rtol=1e-6)
    np.testing.assert_allclose(out[3:6], (0.0, 0.0, 3.0), atol=1e-7)
    np.testing.assert_allclose(out[6:9], (0.4, 0.0, 0.0), atol=1e-7, err_msg="descendant gained transport")
    np.testing.assert_allclose(out[9:12], (0.0, 0.0, 3.0), atol=1e-7)


def test_predictor_and_qdd_transport_identities(test, device, solve_mode="serial"):
    """Apply the transport term in the predictor and remove it in the solved-velocity conversion."""
    model = _build_slider(device)
    solver = SolverSteel(model, solve_mode=solve_mode)
    test.assertEqual(solver._free_root_joint_count, 1)
    state_in, state_out = model.state(), model.state()
    state_aug = solver._prepare_augmented_state(state_in)

    qd_np = np.array((2.0, 0.0, 0.0, 0.0, 20.0, 0.0), dtype=np.float32)
    qdd_np = np.array((0.3, -0.4, 0.5, 0.1, -0.2, 0.25), dtype=np.float32)
    state_in.joint_qd.assign(qd_np)
    solver._qd_work.assign(qd_np)
    state_aug._joint_qdd.assign(qdd_np)
    solver._stage3_compute_v_hat(state_in, state_aug, DT_free_root_predictor, solver._qd_work)
    transport = np.cross(qd_np[3:6], qd_np[0:3])
    expected_v_hat = qd_np + qdd_np * DT_free_root_predictor
    expected_v_hat[0:3] += transport * DT_free_root_predictor
    np.testing.assert_allclose(solver._v_hat.numpy(), expected_v_hat, rtol=1e-6, atol=1e-7)

    v_out_np = np.array((1.8, 0.1, -0.15, 0.05, 19.5, 0.25), dtype=np.float32)
    solver._v_out.assign(v_out_np)
    wp.launch(
        update_qdd_from_velocity,
        dim=model.joint_dof_count,
        inputs=[
            state_in.joint_qd,
            solver._kinematic_dof_mask,
            1.0 / DT_free_root_predictor,
            solver._dynamics_dof_active,
        ],
        outputs=[solver._v_out, state_aug._joint_qdd],
        device=device,
    )
    wp.launch(
        remove_free_root_transport_from_qdd,
        dim=solver._free_root_joint_count,
        inputs=[
            solver._free_root_joint_indices,
            model.joint_qd_start,
            solver._kinematic_joint_mask,
            state_in.joint_qd,
            solver._dynamics_joint_active,
        ],
        outputs=[state_aug._joint_qdd],
        device=device,
    )
    expected_qdd = (v_out_np - qd_np) / DT_free_root_predictor
    expected_qdd[0:3] -= transport
    np.testing.assert_allclose(state_aug._joint_qdd.numpy(), expected_qdd, rtol=1e-6, atol=1e-5)
    wp.launch(
        integrate_generalized_joints,
        dim=model.joint_count,
        inputs=[
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            solver._kinematic_joint_mask,
            model.joint_dof_dim,
            model.body_com,
            model.joint_X_c,
            state_in.joint_q,
            state_in.joint_qd,
            state_aug._joint_qdd,
            DT_free_root_predictor,
            solver._rigid_body_angular_damping,
            solver._rigid_body_linear_damping,
            solver._dynamics_joint_active,
        ],
        outputs=[state_out.joint_q, state_out.joint_qd],
        device=device,
    )
    np.testing.assert_allclose(state_out.joint_qd.numpy(), v_out_np, rtol=1e-6, atol=1e-6)


def test_compact_root_metadata_includes_standalone_joint(test, device, solve_mode="serial"):
    """Keep every world-rooted free joint, but no descendant, in the compact root launch."""
    builder = _new_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01)
    root_a = builder.add_link(mass=1.0, inertia=inertia)
    child = builder.add_link(mass=1.0, inertia=inertia)
    root_b = builder.add_link(mass=1.0, inertia=inertia)
    joint_a = builder.add_joint_free(root_a)
    nested = builder.add_joint_free(child, parent=root_a)
    joint_b = builder.add_joint_free(root_b)
    builder.add_articulation([joint_a, nested])
    # joint_b is deliberately outside every articulation.
    solver = SolverSteel(builder.finalize(device=device, skip_validation_joints=True), solve_mode=solve_mode)
    np.testing.assert_array_equal(solver._free_root_joint_indices.numpy(), (joint_a, joint_b))


def test_captured_step_matches_uncaptured(test, device, solve_mode="serial"):
    """Reproduce the eager trajectory by replaying a captured collide-and-step graph."""
    heights_ref, _ = _slide_heights(_build_slider(device), OMEGA_Y, solve_mode)

    model = _build_slider(device)
    state_0, state_1 = model.state(), model.state()
    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = (SLIDE_VX, 0.0, 0.0)
    joint_qd[3:6] = (0.0, OMEGA_Y, 0.0)
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver = SolverSteel(model, solve_mode=solve_mode)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    control = model.control()

    def one_step():
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT_free_root_predictor)
        # Copy back instead of swapping so the captured pointers stay valid.
        wp.copy(state_0.body_q, state_1.body_q)
        wp.copy(state_0.body_qd, state_1.body_qd)
        wp.copy(state_0.joint_q, state_1.joint_q)
        wp.copy(state_0.joint_qd, state_1.joint_qd)

    one_step()  # warm-up, matches the reference run's first step
    with wp.ScopedCapture(device) as capture:
        one_step()  # capture records this step without executing it
    heights = []
    for _ in range(STEPS_free_root_predictor - 1):
        wp.capture_launch(capture.graph)
        heights.append(float(state_0.body_q.numpy().reshape(-1, 7)[0, 2]))
    np.testing.assert_allclose(heights, heights_ref[1:], atol=1e-6)


class TestSteelFreeRootPredictor(unittest.TestCase):
    pass


for _name, _func in (
    ("test_frictionless_slide_is_spin_invariant", test_frictionless_slide_is_spin_invariant),
    ("test_anchored_spinner_com_stays_put", test_anchored_spinner_com_stays_put),
    ("test_integrator_transport_identities", test_integrator_transport_identities),
    ("test_predictor_and_qdd_transport_identities", test_predictor_and_qdd_transport_identities),
    ("test_compact_root_metadata_includes_standalone_joint", test_compact_root_metadata_includes_standalone_joint),
    ("test_captured_step_matches_uncaptured", test_captured_step_matches_uncaptured),
):
    # Graph capture needs CUDA; the other checks also run on CPU.
    _devices = devices if _func is test_captured_step_matches_uncaptured else get_test_devices()
    add_function_test(TestSteelFreeRootPredictor, _name, _func, devices=_devices)


# The propagation response solves the free sphere's contact as a body-space row.
add_function_test(
    TestSteelFreeRootPredictor,
    "test_frictionless_slide_is_spin_invariant_propagation",
    test_frictionless_slide_is_spin_invariant,
    devices=devices,
    response="propagation",
)


def _body_omega(state, body=0):
    q = wp.quat(*state.body_q.numpy()[body, 3:])
    omega = wp.vec3(*state.body_qd.numpy()[body, 3:])
    return np.asarray(wp.quat_rotate_inv(q, omega), dtype=np.float64)


def _undamped_builder():
    """Return a builder whose free bodies have no angular damping."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    return builder


def _finalize_undamped(builder, device):
    model = builder.finalize(device=device)
    model.steel.rigid_body_angular_damping.zero_()
    return model


def _model(device, inertia, omega, *, armature=0.0, mass=1.0):
    builder = _undamped_builder()
    builder.add_body(mass=mass, inertia=wp.mat33(inertia), com=wp.vec3(0.03, -0.02, 0.01))
    model = _finalize_undamped(builder, device)
    model.joint_armature.fill_(armature)
    state, output = model.state(), model.state()
    state.joint_qd.assign(np.array([0.1, 0.2, 0.3, *omega], dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state, output


def test_free_spin_energy(test, device):
    """Conserve kinetic energy and angular momentum of a torque-free asymmetric spinning body."""
    inertia = np.diag([0.001, 0.02, 0.0205])
    model, state, output = _model(device, inertia, (100.0, 20.0, 50.0))
    solver = newton.solvers.SolverSteel(model)
    control = model.control()
    omega = _body_omega(state)
    energy = 0.5 * omega @ inertia @ omega
    momentum = np.linalg.norm(inertia @ omega)
    for step in range(1000):
        solver.step(state, output, control, None, 1.0 / 240.0)
        state, output = output, state
        omega = _body_omega(state)
        observed = 0.5 * omega @ inertia @ omega
        test.assertTrue(np.isfinite(observed), f"nonfinite energy at step {step}")
        test.assertAlmostEqual(observed / energy, 1.0, delta=1.0e-3, msg=f"step {step}")
    test.assertAlmostEqual(np.linalg.norm(inertia @ omega) / momentum, 1.0, delta=1.0e-3)
    np.testing.assert_allclose(state.body_qd.numpy()[0, :3], [0.1, 0.2, 0.3], atol=2.0e-4)


def test_principal_axis_torque(test, device):
    """Accelerate a body about a principal axis by torque over inertia plus armature."""
    inertia = np.diag([0.04, 0.02, 0.05])
    for armature in (0.0, 0.03):
        model, state, output = _model(device, inertia, (0.0, 0.0, 2.0), armature=armature)
        solver = newton.solvers.SolverSteel(model)
        control = model.control()
        torque = 0.1
        dt = 1.0 / 240.0
        for _ in range(120):
            state.body_f.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, torque]], dtype=np.float32))
            solver.step(state, output, control, None, dt)
            state, output = output, state
        expected = 2.0 + 120 * dt * torque / (inertia[2, 2] + armature)
        test.assertAlmostEqual(float(state.body_qd.numpy()[0, 5]), expected, delta=1.0e-4)


def test_rotated_inertia_and_armature(test, device):
    """Conserve rotational energy with a rotated inertia and armature across mass scales."""
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
    basis = np.asarray(wp.quat_to_matrix(rotation), dtype=np.float64).reshape(3, 3)
    local_basis = np.asarray(wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4))).reshape(3, 3)
    for scale, armature in ((1.0e-5, 0.0), (1.0, 0.003), (1.0e5, 0.0)):
        inertia = scale * local_basis @ np.diag([0.001, 0.02, 0.0205]) @ local_basis.T
        omega = basis @ local_basis @ np.array([20.0, 4.0, 10.0])
        model, state, output = _model(device, inertia, omega, mass=scale)
        rotor = armature * np.array([1.0, 2.0, 3.0])
        model.joint_armature.assign(np.array([0.0, 0.0, 0.0, *rotor], dtype=np.float32))
        q = state.joint_q.numpy()
        q[3:7] = np.asarray(rotation)
        state.joint_q.assign(q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverSteel(model)
        control = model.control()
        w = _body_omega(state)
        initial = w @ inertia @ w + np.dot(rotor, omega * omega)
        for _ in range(200):
            solver.step(state, output, control, None, 1.0 / 240.0)
            state, output = output, state
        w = _body_omega(state)
        omega = state.body_qd.numpy()[0, 3:].astype(np.float64)
        final = w @ inertia @ w + np.dot(rotor, omega * omega)
        test.assertAlmostEqual(final / initial, 1.0, delta=1.0e-3, msg=f"scale={scale}, armature={armature}")


def test_gyro_precession_converges(test, device):
    """Match a double-precision Euler-equation reference for gyroscopic precession."""
    inertia = np.diag([0.001, 0.02, 0.0205])
    inverse = np.linalg.inv(inertia)
    initial = np.array([20.0, 4.0, 10.0])
    duration = 0.2

    def derivative(omega):
        return inverse @ np.cross(inertia @ omega, omega)

    # Independent double-precision Euler-equation reference in the body frame.
    reference = initial.copy()
    h = duration / 4096
    for _ in range(4096):
        k1 = derivative(reference)
        k2 = derivative(reference + 0.5 * h * k1)
        k3 = derivative(reference + 0.5 * h * k2)
        k4 = derivative(reference + h * k3)
        reference += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    errors = []
    for steps in (48, 96):
        model, state, output = _model(device, inertia, initial)
        solver = newton.solvers.SolverSteel(model)
        control = model.control()
        for _ in range(steps):
            solver.step(state, output, control, None, duration / steps)
            state, output = output, state
        errors.append(np.linalg.norm(_body_omega(state) - reference))
    test.assertLess(errors[0], 0.1)
    test.assertLess(errors[1], 0.35 * errors[0])


def _mixed_scene(device, *, arm, totes):
    """Build two worlds with free bodies on both sides of a 19-DOF articulation."""
    template = _undamped_builder()
    if totes:
        template.add_body(
            xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.diag([0.001, 0.02, 0.0205])),
            com=wp.vec3(0.03, -0.02, 0.01),
        )
    if arm:
        joints = []
        parent = -1
        for _ in range(19):
            body = template.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 0.02))
            joints.append(
                template.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                    axis=newton.Axis.Z,
                    target_ke=40.0,
                    target_kd=4.0,
                    armature=0.01,
                )
            )
            parent = body
        template.add_articulation(joints)
    if totes:
        template.add_body(
            xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
            mass=2.0,
            inertia=wp.mat33(np.diag([0.04, 0.002, 0.041])),
            com=wp.vec3(-0.02, 0.01, 0.04),
        )
    builder = _undamped_builder()
    builder.replicate(template, 2, spacing=(3.0, 0.0, 0.0))
    model = _finalize_undamped(builder, device)
    state, output = model.state(), model.state()
    velocity = state.joint_qd.numpy()
    free_joints = np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE)
    for i, joint in enumerate(free_joints):
        start = int(model.joint_qd_start.numpy()[joint])
        velocity[start + 3 : start + 6] = (100.0, 20.0, 50.0) if i % 2 == 0 else (20.0, 100.0, 50.0)
    state.joint_qd.assign(velocity)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    control.joint_target_q.fill_(0.1)
    # The 19 revolute joints keep two finite position-limit rows each.
    solver = newton.solvers.SolverSteel(model, articulation_constraint_max=64)
    return model, solver, control, [state, output]


def test_mixed_arm_and_spinning_bodies(test, device):
    """Preserve isolated arm and rotor dynamics with mixed response sizes and graph replay."""
    for execution in ("eager", "graph"):
        with test.subTest(execution=execution):
            scenes = [
                _mixed_scene(device, arm=True, totes=True),
                _mixed_scene(device, arm=True, totes=False),
                _mixed_scene(device, arm=False, totes=True),
            ]
            model, solver, _, states = scenes[0]
            free_bodies = (0, 20, 21, 41)
            inertias = model.body_inertia.numpy().astype(np.float64)

            def energies(state, free_bodies=free_bodies, inertias=inertias):
                """Measure each free body's rotational energy in its inertia frame."""
                values = []
                for body in free_bodies:
                    omega = _body_omega(state, body)
                    values.append(omega @ inertias[body] @ omega)
                return np.asarray(values)

            initial_energy = energies(states[0])
            test.assertIn(6, solver._L_by_size)
            test.assertIn(19, solver._L_by_size)

            def step(scenes=scenes):
                """Advance the mixed scene and its independent controls together."""
                for _, scene_solver, control, pair in scenes:
                    scene_solver.step(pair[0], pair[1], control, None, 1.0 / 240.0)
                    pair[0], pair[1] = pair[1], pair[0]

            # Compile and initialize the same layouts before capture.
            step()
            graph = None
            if execution == "graph":
                with wp.ScopedCapture(device=device) as capture:
                    step()
                    step()
                graph = capture.graph
            for _ in range(100):
                if graph is None:
                    step()
                    step()
                else:
                    wp.capture_launch(graph)
                current = scenes[0][3][0]
                np.testing.assert_allclose(energies(current) / initial_energy, 1.0, atol=1.0e-3, rtol=0.0)
                for field in ("body_q", "body_qd"):
                    width = 7 if field == "body_q" else 6
                    mixed = getattr(current, field).numpy().reshape(2, 21, width)
                    arm = getattr(scenes[1][3][0], field).numpy().reshape(2, 19, width)
                    totes = getattr(scenes[2][3][0], field).numpy().reshape(2, 2, width)
                    np.testing.assert_allclose(mixed[:, 1:20], arm, atol=3.0e-5, rtol=1.0e-6)
                    np.testing.assert_allclose(mixed[:, [0, 20]], totes, atol=3.0e-5, rtol=1.0e-6)
            test.assertGreater(float(np.abs(scenes[1][3][0].joint_q.numpy()).max()), 0.01)


class TestSteelGyroscopic(unittest.TestCase):
    pass


for _device in get_cuda_test_devices():
    add_function_test(
        TestSteelGyroscopic,
        "test_mixed_arm_and_spinning_bodies",
        test_mixed_arm_and_spinning_bodies,
        devices=[_device],
    )
    add_function_test(TestSteelGyroscopic, "test_free_spin_energy", test_free_spin_energy, devices=[_device])
    add_function_test(TestSteelGyroscopic, "test_principal_axis_torque", test_principal_axis_torque, devices=[_device])
    add_function_test(
        TestSteelGyroscopic,
        "test_rotated_inertia_and_armature",
        test_rotated_inertia_and_armature,
        devices=[_device],
    )
    add_function_test(
        TestSteelGyroscopic, "test_gyro_precession_converges", test_gyro_precession_converges, devices=[_device]
    )


# Off-origin center of mass, so the tests distinguish the body COM from the body origin.
COM_LOCAL = (0.05, -0.03, 0.02)


OMEGA_joint_qd_convention = (0.0, 0.0, 3.0)


V_COM = (0.1, -0.2, 0.05)


ORIGINS = ((0.0, 0.0, 0.6), (5.0, 0.0, 0.6), (20.0, 0.0, 0.6))


def _build_free_body(origin, device):
    """Build a single gravity-free, contact-free free-root body placed at ``origin``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(*origin), wp.quat_identity()),
        mass=1.0,
        com=wp.vec3(*COM_LOCAL),
        inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04),
    )
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    return builder.finalize(device=device)


def _step_once(model, solver):
    """Step ``solver`` once from the seeded public free-joint twist."""
    state_in, state_out = model.state(), model.state()
    joint_qd = state_in.joint_qd.numpy()
    joint_qd[0:3] = V_COM
    joint_qd[3:6] = OMEGA_joint_qd_convention
    state_in.joint_qd.assign(joint_qd)
    solver.step(state_in, state_out, model.control(), None, DT)
    return state_out


def test_public_eval_fk_round_trips_solver_body_qd(test, device, solve_mode="serial"):
    """Reproduce the solver's published body_qd with eval_fk on its joint state, far from the origin."""
    for origin in ORIGINS:
        with test.subTest(origin=origin):
            model = _build_free_body(origin, device)
            state_out = _step_once(model, SolverSteel(model, solve_mode=solve_mode))

            probe = model.state()
            probe.joint_q.assign(state_out.joint_q)
            probe.joint_qd.assign(state_out.joint_qd)
            newton.eval_fk(model, probe.joint_q, probe.joint_qd, probe)
            np.testing.assert_allclose(probe.body_qd.numpy(), state_out.body_qd.numpy(), rtol=1e-6, atol=1e-6)
            # body_qd's linear part is the COM velocity, independent of the distance from the origin.
            np.testing.assert_allclose(state_out.body_qd.numpy()[0][0:3], V_COM, rtol=0.0, atol=1e-3)


def test_joint_qd_matches_featherstone_far_from_origin(test, device, solve_mode="serial"):
    """Match SolverFeatherstone's joint_qd and body_qd from the same public twist, far from the origin."""
    for origin in ORIGINS:
        with test.subTest(origin=origin):
            model = _build_free_body(origin, device)
            reference = _step_once(model, SolverFeatherstone(model))
            state_out = _step_once(model, SolverSteel(model, solve_mode=solve_mode))
            # A convention mismatch would differ by omega x x_com_world, about 60 m/s at 20 m.
            np.testing.assert_allclose(state_out.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=1e-3)
            np.testing.assert_allclose(state_out.body_qd.numpy(), reference.body_qd.numpy(), rtol=0.0, atol=1e-3)


class TestSteelJointQdConvention(unittest.TestCase):
    pass


for _name, _func in (
    ("test_public_eval_fk_round_trips_solver_body_qd", test_public_eval_fk_round_trips_solver_body_qd),
    ("test_joint_qd_matches_featherstone_far_from_origin", test_joint_qd_matches_featherstone_far_from_origin),
):
    add_function_test(TestSteelJointQdConvention, _name, _func, devices=get_test_devices())


def _build_branched_d6(device):
    """Revolute root with a three-angular and a two-angular D6 child, all with off-origin COMs."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    axis = newton.ModelBuilder.JointDofConfig.create_unlimited
    inertia = wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04)
    root = builder.add_link(mass=1.0, com=wp.vec3(*COM_LOCAL), inertia=inertia)
    ball_like = builder.add_link(mass=0.7, com=wp.vec3(0.1, 0.04, -0.05), inertia=inertia)
    universal = builder.add_link(mass=0.5, com=wp.vec3(-0.02, 0.08, 0.03), inertia=inertia)
    joints = [
        builder.add_joint_revolute(
            -1, root, axis=newton.Axis.Z, parent_xform=wp.transform((0.3, 0.1, 0.5), wp.quat_identity())
        ),
        builder.add_joint_d6(
            root,
            ball_like,
            angular_axes=[axis(axis=newton.Axis.X), axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((0.2, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)),
        ),
        builder.add_joint_d6(
            root,
            universal,
            angular_axes=[axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((-0.2, 0.1, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _fk_state(model, joint_q, joint_qd):
    state = model.state()
    state.joint_q.assign(np.asarray(joint_q, dtype=np.float32))
    state.joint_qd.assign(np.asarray(joint_qd, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state


def _spatial_velocity_at(model, state, point):
    """Body twists from eval_fk, referenced at the world point ``point``."""
    body_q = state.body_q.numpy().astype(np.float64)
    body_qd = state.body_qd.numpy().astype(np.float64)
    twists = []
    for pose, twist, com in zip(body_q, body_qd, model.body_com.numpy(), strict=True):
        com_world = np.array(wp.transform_point(wp.transform(*pose[:3], *pose[3:]), wp.vec3(*com)))
        twists.append(np.concatenate([twist[:3] + np.cross(twist[3:], point - com_world), twist[3:]]))
    return np.array(twists)


def _stage1_motion(solver, model, state):
    """Run the stage-1 forward pass; return the solve origin and each body's spatial velocity and bias."""
    solver._prepare_augmented_state(state)
    solver._stage1_fk_id(state, solver, model.state())
    origin = solver._articulation_origin.numpy()[0].astype(np.float64)
    return origin, solver._body_v_s.numpy(), solver._body_a_s.numpy(), solver._joint_S_s.numpy()


def test_multi_angular_d6_motion_matches_fk(test, device, **solver_kwargs):
    """Match eval_fk's body velocity and its time derivative through multi-angular D6 joints."""
    q = np.array((0.25, 0.4, -0.5, 0.6, 0.7, -0.35))
    qd = np.array((0.9, 1.1, -0.9, 1.3, 1.4, -1.2))
    _check_motion_matches_fk(test, _build_branched_d6(device), q, qd, **solver_kwargs)


def test_translated_d6_motion_matches_fk(test, device, **solver_kwargs):
    """Rotate D6 angular axes about the joint origin as translated by the D6's own linear DOFs."""
    q = np.array((0.8, -0.3, 0.4, 0.6, 0.5, 0.3, -0.4, 0.7, -0.2, 0.35, 0.5, -0.6))
    qd = np.array((0.7, -0.5, 0.3, 1.2, -0.6, 0.9, 1.1, -0.8, 0.4, -0.7, 1.3, 0.6))
    _check_motion_matches_fk(test, _build_translated_d6(device), q, qd, **solver_kwargs)


def test_translated_d6_spin_holds_position(test, device, solver_cls=SolverSteel, **solver_kwargs):
    """Spin a D6-rooted box in place one meter from its joint anchor without drifting or gaining energy."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    axis = newton.ModelBuilder.JointDofConfig
    body = builder.add_link()
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    joint = builder.add_joint_d6(
        -1,
        body,
        linear_axes=[axis(axis=a) for a in newton.Axis],
        angular_axes=[axis(axis=newton.Axis.Y)],
        parent_xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()),
    )
    builder.add_articulation([joint])
    builder.joint_q[0] = 1.0
    builder.joint_qd[3] = 6.0
    model = builder.finalize(device=device)
    solver = solver_cls(model, **solver_kwargs)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    substeps = 20 if solver_cls is SolverFeatherstone else 1
    for _ in range(60 * substeps):
        solver.step(state_0, state_1, control, None, 1.0 / (240.0 * substeps))
        state_0, state_1 = state_1, state_0
    body_q = state_0.body_q.numpy()[body]
    np.testing.assert_allclose(body_q[:3], (1.0, 0.0, 0.5), rtol=0.0, atol=1e-3)
    # 0.25 s at 6 rad/s turns the box 1.5 rad about y.
    np.testing.assert_allclose(body_q[3:], (0.0, np.sin(0.75), 0.0, np.cos(0.75)), rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(state_0.body_qd.numpy()[body], (0.0, 0.0, 0.0, 0.0, 6.0, 0.0), rtol=0.0, atol=1e-2)


def _check_motion_matches_fk(test, model, q, qd, **solver_kwargs):
    solver = SolverSteel(model, **solver_kwargs)
    test.assertEqual(solver._tree_plan is not None, solver_kwargs.get("parallel_tree", False))
    origin, v_s, a_s, _ = _stage1_motion(solver, model, _fk_state(model, q, qd))
    np.testing.assert_allclose(v_s, _spatial_velocity_at(model, _fk_state(model, q, qd), origin), rtol=0.0, atol=1e-5)
    # With zero joint accelerations the bias is the derivative of the twist along q + t qd.
    h = 1e-3
    forward = _spatial_velocity_at(model, _fk_state(model, q + h * qd, qd), origin)
    backward = _spatial_velocity_at(model, _fk_state(model, q - h * qd, qd), origin)
    np.testing.assert_allclose(a_s, (forward - backward) / (2.0 * h), rtol=0.0, atol=2e-3)


def _build_translated_d6(device):
    """Floating D6 root (XYZ + pitch) carrying D6 children that mix linear and one to three angular axes."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    axis = newton.ModelBuilder.JointDofConfig.create_unlimited
    inertia = wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04)
    root = builder.add_link(mass=1.0, com=wp.vec3(*COM_LOCAL), inertia=inertia)
    gimbal = builder.add_link(mass=0.7, com=wp.vec3(0.1, 0.04, -0.05), inertia=inertia)
    slider = builder.add_link(mass=0.5, com=wp.vec3(-0.02, 0.08, 0.03), inertia=inertia)
    joints = [
        builder.add_joint_d6(
            -1,
            root,
            linear_axes=[axis(axis=a) for a in newton.Axis],
            angular_axes=[axis(axis=newton.Axis.Y)],
            parent_xform=wp.transform((0.3, 0.1, 0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3)),
        ),
        builder.add_joint_d6(
            root,
            gimbal,
            linear_axes=[axis(axis=newton.Axis.X)],
            angular_axes=[axis(axis=newton.Axis.X), axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((0.2, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)),
        ),
        builder.add_joint_d6(
            root,
            slider,
            linear_axes=[axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            angular_axes=[axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)],
            parent_xform=wp.transform((-0.2, 0.1, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def test_free_and_distance_roots_use_com_twists(test, device, **solver_kwargs):
    """Reference FREE and DISTANCE root twists at the root COM, with an off-origin COM far from the world origin."""
    for kind in ("free", "distance"):
        with test.subTest(kind=kind):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            body = builder.add_link(
                xform=wp.transform(wp.vec3(*ORIGINS[-1]), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.7)),
                mass=1.0,
                com=wp.vec3(*COM_LOCAL),
                inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04),
            )
            builder.add_articulation([getattr(builder, f"add_joint_{kind}")(parent=-1, child=body)])
            model = builder.finalize(device=device)
            joint_qd = np.array((*V_COM, 0.4, -0.6, 1.1))
            state = _fk_state(model, model.joint_q.numpy(), joint_qd)
            solver = SolverSteel(model, enable_joint_limits=False, **solver_kwargs)
            origin, v_s, a_s, motion = _stage1_motion(solver, model, state)

            com_world = wp.transform_point(wp.transform(*state.body_q.numpy()[0]), wp.vec3(*COM_LOCAL))
            np.testing.assert_allclose(origin, com_world, rtol=0.0, atol=1e-5)
            np.testing.assert_allclose(motion, np.eye(6), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(v_s[0], joint_qd, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(a_s[0], 0.0, rtol=0.0, atol=1e-6)


# Torque-free spin about a non-principal axis plus a drift, for the FREE joints that are not their articulation's root.
OMEGA_non_root_free = (3.0, 2.0, 1.0)


V_non_root_free = (0.5, -0.2, 0.1)


INERTIA_non_root_free = np.diag((0.1, 0.2, 0.3))


def _build_non_root_free(device, layout, kind="free"):
    """One articulation whose last joint is a FREE (or ``kind``) joint other than its first; return the model and its body.

    ``layout`` places that joint after a FIXED root (``"after_fixed_root"``), as a second free root after a
    spinning one (``"second_free_root"``), or below a revolute link of a spinning free root (``"below_moving_link"``),
    whose second revolute link branches the tree. Every layout is branched, so ``parallel_tree`` gets a tree plan.
    The other bodies move, the joint's body sits 1.5 m from the articulation origin with an off-origin COM, and its
    world twist is ``(V_non_root_free, OMEGA_non_root_free)``.
    """
    builder = _new_builder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(*INERTIA_non_root_free.flatten())

    def link(x, y):
        return builder.add_link(
            xform=wp.transform((x, y, 1.0), wp.quat_identity()), mass=1.3, com=wp.vec3(*COM_LOCAL), inertia=inertia
        )

    root = link(1.5, 0.0)
    if layout == "after_fixed_root":
        joints = [builder.add_joint_fixed(-1, root, parent_xform=wp.transform((1.5, 0.0, 1.0), wp.quat_identity()))]
    else:
        joints = [builder.add_joint_free(root)]
    parent, anchor = -1, wp.transform_identity()
    if layout == "below_moving_link":
        parent = link(1.5, 0.5)
        tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        joints.append(
            builder.add_joint_revolute(
                root, parent, axis=newton.Axis.Z, parent_xform=wp.transform((0.0, 0.5, 0.0), tilt)
            )
        )
        branch = link(1.5, -0.5)
        joints.append(
            builder.add_joint_revolute(
                root, branch, axis=newton.Axis.X, parent_xform=wp.transform((0.0, -0.5, 0.0), wp.quat_identity())
            )
        )
        anchor = wp.transform((-1.5, -0.5, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4))
    body = link(0.0, 0.0)
    joints.append(getattr(builder, f"add_joint_{kind}")(parent=parent, child=body, parent_xform=anchor))
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    model.steel.rigid_body_angular_damping.zero_()
    model.steel.rigid_body_linear_damping.zero_()

    joint_qd = model.joint_qd.numpy()
    if layout != "after_fixed_root":
        joint_qd[0:6] = (0.3, 0.1, -0.2, -1.0, 2.5, 0.7)
    if layout == "below_moving_link":
        joint_qd[6:8] = (1.5, -0.8)
    model.joint_qd.assign(joint_qd)
    # Set the FREE body's world twist and let eval_ik express it in its joint's (possibly moving) parent frame.
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_qd = state.body_qd.numpy()
    body_qd[body] = (*V_non_root_free, *OMEGA_non_root_free)
    state.body_qd.assign(body_qd)
    newton.eval_ik(model, state, model.joint_q, model.joint_qd)
    return model, body


def _rigid_body_invariants(model, state, body):
    """COM position, COM velocity, angular momentum about the COM and kinetic energy of ``body``, in world."""
    pose = wp.transform(*state.body_q.numpy()[body])
    rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose)), dtype=np.float64).reshape(3, 3)
    com = np.asarray(wp.transform_point(pose, wp.vec3(*model.body_com.numpy()[body])), dtype=np.float64)
    twist = state.body_qd.numpy()[body].astype(np.float64)
    inertia = rotation @ model.body_inertia.numpy()[body].astype(np.float64) @ rotation.T
    mass = float(model.body_mass.numpy()[body])
    momentum = inertia @ twist[3:]
    energy = 0.5 * mass * twist[:3] @ twist[:3] + 0.5 * twist[3:] @ momentum
    return com, twist[:3], momentum, energy


def test_non_root_free_joints_use_com_twists(test, device, **solver_kwargs):
    """Reference every FREE and DISTANCE joint's twist at its child COM, not only the articulation root's.

    The forward pass must reproduce eval_fk's body twists at the solve origin, and each such joint's motion
    subspace, moved to its child COM, must be the parent anchor's axes.
    """
    for kind, layout in itertools.product(
        ("free", "distance"), ("after_fixed_root", "second_free_root", "below_moving_link")
    ):
        with test.subTest(kind=kind, layout=layout):
            model, body = _build_non_root_free(device, layout, kind)
            state = _fk_state(model, model.joint_q.numpy(), model.joint_qd.numpy())
            origin, v_s, _, motion = _stage1_motion(SolverSteel(model, **solver_kwargs), model, state)
            np.testing.assert_allclose(v_s, _spatial_velocity_at(model, state, origin), rtol=0.0, atol=1e-5)

            joint = int(np.flatnonzero(model.joint_child.numpy() == body)[0])
            parent = int(model.joint_parent.numpy()[joint])
            anchor = wp.transform(*model.joint_X_p.numpy()[joint])
            if parent >= 0:
                anchor = wp.transform(*state.body_q.numpy()[parent]) * anchor
            rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(anchor))).reshape(3, 3)
            com = _rigid_body_invariants(model, state, body)[0]
            start = int(model.joint_qd_start.numpy()[joint])
            columns = motion[start : start + 6].astype(np.float64)
            at_com = columns.copy()
            at_com[:, :3] += np.cross(columns[:, 3:], com - origin)
            expected = np.zeros((6, 6))
            expected[:3, :3] = rotation.T
            expected[3:, 3:] = rotation.T
            np.testing.assert_allclose(at_com, expected, rtol=0.0, atol=1e-5)


def _non_root_free_drift(test, device, layout, dt, duration, **solver_kwargs):
    """Step a torque-free non-root FREE body; return its relative drift from the exact rigid-body motion.

    Without gravity or contacts the body's COM moves in a straight line at its initial velocity and its angular
    momentum and kinetic energy stay constant, whatever its articulation's other bodies do. The drifts are the
    COM velocity, COM position, angular momentum and energy errors, each relative to its own initial scale.
    """
    model, body = _build_non_root_free(device, layout)
    solver = SolverSteel(model, **solver_kwargs)
    test.assertEqual(solver._tree_plan is not None, solver_kwargs.get("parallel_tree", False))
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    com_0, velocity_0, momentum_0, energy_0 = _rigid_body_invariants(model, state_0, body)
    steps = round(duration / dt)
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    com, velocity, momentum, energy = _rigid_body_invariants(model, state_0, body)
    speed = np.linalg.norm(velocity_0)
    return np.array(
        (
            np.linalg.norm(velocity - velocity_0) / speed,
            np.linalg.norm(com - com_0 - velocity_0 * steps * dt) / (speed * steps * dt),
            np.linalg.norm(momentum - momentum_0) / np.linalg.norm(momentum_0),
            abs(energy / energy_0 - 1.0),
        )
    )


def test_non_root_free_joint_conserves_momentum(test, device, **solver_kwargs):
    """Converge a torque-free body on a non-root FREE joint to its exact rigid-body motion as the step shrinks.

    The integrator is first order, so quartering the step must cut every drift about fourfold (or leave it at
    float32 roundoff). A twist read at the articulation origin instead adds a step-independent acceleration,
    ``-(alpha x r + omega x (omega x r))`` for the lever ``r`` from that origin to the body's COM.
    """
    for layout in ("after_fixed_root", "second_free_root", "below_moving_link"):
        with test.subTest(layout=layout):
            coarse = _non_root_free_drift(test, device, layout, 1.0 / 240.0, 0.5, **solver_kwargs)
            fine = _non_root_free_drift(test, device, layout, 1.0 / 960.0, 0.5, **solver_kwargs)
            np.testing.assert_array_less(fine, np.maximum(0.35 * coarse, 1.0e-4), err_msg=f"coarse drift {coarse}")


def _build_jointless_parent_loop(device, world_parent=False, worlds=2):
    """Build a hanging parallelogram whose second pivot is a massless link without a joint; return the model.

    The root link hangs from the world and carries the coupler and a side branch; the follower hangs from the
    jointless link, whose body index lies inside the articulation's bodies, and a BALL closure joins the coupler
    to it. With ``world_parent`` the follower hangs from the world at the link's pose instead, and the link is
    left out. Each world is a copy spaced 2 m along x.
    """
    template = newton.ModelBuilder()
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.03)
    pivot_xform = wp.transform(wp.vec3(0.4, 0.0, 1.0), wp.quat_identity())
    root = template.add_link(mass=1.0, inertia=inertia, com=wp.vec3(0.0, 0.0, -0.2))
    pivot = -1 if world_parent else template.add_link(mass=0.0, xform=pivot_xform)
    coupler = template.add_link(mass=0.5, inertia=inertia, com=wp.vec3(0.2, 0.0, 0.0))
    branch = template.add_link(mass=0.3, inertia=inertia, com=wp.vec3(0.0, 0.0, -0.1))
    follower = template.add_link(mass=1.0, inertia=inertia, com=wp.vec3(0.0, 0.0, -0.2))

    def revolute(parent, child, parent_xform):
        return template.add_joint_revolute(parent, child, axis=newton.Axis.Y, parent_xform=parent_xform)

    def offset(x, z):
        return wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity())

    template.add_articulation(
        [
            revolute(-1, root, offset(0.0, 1.0)),
            revolute(root, coupler, offset(0.0, -0.4)),
            revolute(root, branch, offset(0.0, -0.1)),
            revolute(pivot, follower, pivot_xform if world_parent else wp.transform_identity()),
        ]
    )
    template.add_joint_ball(coupler, follower, parent_xform=offset(0.4, 0.0), child_xform=offset(0.0, -0.4))
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds, spacing=(2.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    model.joint_q.assign(np.linspace(-0.2, 0.3, model.joint_coord_count, dtype=np.float32))
    return model


@contextlib.contextmanager
def _nan_filled_empty_arrays():
    """Fill every float array that ``wp.empty`` and ``wp.empty_like`` return with NaN, so unwritten entries show."""
    empty, empty_like = wp.empty, wp.empty_like

    def poison(array):
        if getattr(array.dtype, "_wp_scalar_type_", array.dtype) in (wp.float16, wp.float32, wp.float64):
            array.fill_(float("nan"))
        return array

    with (
        mock.patch.object(wp, "empty", lambda *args, **kwargs: poison(empty(*args, **kwargs))),
        mock.patch.object(wp, "empty_like", lambda *args, **kwargs: poison(empty_like(*args, **kwargs))),
    ):
        yield


def test_jointless_parent_is_a_world_fixed_frame(test, device, capture=False, **solver_kwargs):
    """Step a link hanging from a link without a joint like the same link hanging from the world at its pose.

    No articulation joint places the jointless link, so the solver must not read uninitialized memory for its
    velocity or acceleration: the solver allocates its buffers while ``wp.empty`` returns NaN-filled arrays.
    The jointless link is given a nonzero input velocity, which no child may inherit. The trajectories match
    exactly (bodies to roundoff on the parallel tree), and the jointless link keeps its pose and input velocity.
    """
    steps = 50
    results = []
    for world_parent in (False, True):
        model = _build_jointless_parent_loop(device, world_parent=world_parent)
        with _nan_filled_empty_arrays():
            solver = SolverSteel(model, iterations=8, **solver_kwargs)
        test.assertTrue(solver._connect_count)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        if not world_parent:
            link_qd = np.array([1.0, 0.0, 0.5, 0.3, -0.2, 0.4], dtype=np.float32)
            body_qd = state_0.body_qd.numpy().reshape(2, -1, 6)
            body_qd[:, 1] = link_qd
            for state in (state_0, state_1):
                state.body_qd.assign(body_qd.reshape(-1, 6))
        control = model.control()

        def step(solver=solver, state_0=state_0, state_1=state_1, control=control):
            solver.step(state_0, state_1, control, None, 1.0 / 240.0)
            # Copy back instead of swapping so a captured graph's pointers stay valid.
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))

        if capture:
            # The capture records the first step without running it; every replay reads the solver's buffers.
            with wp.ScopedCapture(device) as recorded:
                step()
            for _ in range(steps):
                wp.capture_launch(recorded.graph)
        else:
            for _ in range(steps):
                step()
        body_q, body_qd = state_0.body_q.numpy().reshape(2, -1, 7), state_0.body_qd.numpy().reshape(2, -1, 6)
        if not world_parent:
            initial = model.body_q.numpy().reshape(2, -1, 7)
            np.testing.assert_array_equal(body_q[:, 1], initial[:, 1])
            np.testing.assert_array_equal(body_qd[:, 1], np.broadcast_to(link_qd, body_qd[:, 1].shape))
            # Drop the jointless link, so both models list the same moving bodies.
            body_q, body_qd = np.delete(body_q, 1, axis=1), np.delete(body_qd, 1, axis=1)
        results.append((state_0.joint_q.numpy(), state_0.joint_qd.numpy(), body_q, body_qd))
    # The parallel tree may plan only one of the two models, which reorders its body pose and velocity sums.
    body_atol = 1e-6 if solver_kwargs.get("parallel_tree") else 0.0
    for name, jointless, world in zip(("joint_q", "joint_qd", "body_q", "body_qd"), *results, strict=True):
        test.assertTrue(np.all(np.isfinite(jointless)), name)
        atol = body_atol if name.startswith("body") else 0.0
        np.testing.assert_allclose(jointless, world, rtol=0.0, atol=atol, err_msg=name)


class TestSteelJointMotion(unittest.TestCase):
    pass


for _name, _func in (
    ("test_multi_angular_d6_motion_matches_fk", test_multi_angular_d6_motion_matches_fk),
    ("test_translated_d6_motion_matches_fk", test_translated_d6_motion_matches_fk),
    ("test_translated_d6_spin_holds_position", test_translated_d6_spin_holds_position),
    ("test_free_and_distance_roots_use_com_twists", test_free_and_distance_roots_use_com_twists),
    ("test_non_root_free_joints_use_com_twists", test_non_root_free_joints_use_com_twists),
    ("test_non_root_free_joint_conserves_momentum", test_non_root_free_joint_conserves_momentum),
):
    add_function_test(TestSteelJointMotion, _name, _func, devices=get_test_devices(), solve_mode="serial")
add_function_test(
    TestSteelJointMotion,
    "test_non_root_free_joint_conserves_momentum_parallel_tree",
    test_non_root_free_joint_conserves_momentum,
    devices=get_cuda_test_devices(),
    parallel_tree=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_test_devices(),
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame_parallel_tree",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_cuda_test_devices(),
    parallel_tree=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame_captured",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_cuda_test_devices(),
    capture=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_jointless_parent_is_a_world_fixed_frame_reuse_kinematics",
    test_jointless_parent_is_a_world_fixed_frame,
    devices=get_cuda_test_devices(),
    reuse_kinematics=True,
)
add_function_test(
    TestSteelJointMotion,
    "test_translated_d6_spin_holds_position_propagation",
    test_translated_d6_spin_holds_position,
    devices=get_cuda_test_devices(),
    solve_mode="serial",
    articulated_contact_response="propagation",
)
add_function_test(
    TestSteelJointMotion,
    "test_translated_d6_spin_holds_position_featherstone",
    test_translated_d6_spin_holds_position,
    devices=get_test_devices(),
    solver_cls=SolverFeatherstone,
)
add_function_test(
    TestSteelJointMotion,
    "test_multi_angular_d6_motion_matches_fk_parallel_tree",
    test_multi_angular_d6_motion_matches_fk,
    devices=get_cuda_test_devices(),
    solve_mode="serial",
    parallel_tree=True,
)


def _build_two_worlds_with_global_body(device):
    """Two worlds with one driven slider each, plus one global (world -1) free body."""
    template = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = template.add_joint_prismatic(-1, body, axis=newton.Axis.X, target_ke=100.0, target_kd=1.0)
    template.add_articulation([joint])

    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.add_world(template)
    builder.add_world(template)
    builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.articulation_world.numpy(), [0, 1, -1])
    return model


def _mask(values, device):
    return wp.array(values, dtype=wp.bool, device=device)


def test_reset_validates_mask_length(test, device, solve_mode="serial"):
    """Accept ``(world_count + 1,)`` masks and reject every other length, including the legacy ``(world_count,)``."""
    model = _build_two_worlds_with_global_body(device)
    solver = SolverSteel(model, solve_mode=solve_mode)
    state = model.state()
    solver._impulses.fill_(17.0)
    before = solver._impulses.numpy().copy()

    # Two worlds: the valid mask has three entries, the last one selecting global entities.
    solver.reset(state, _mask([True, False, True], device))
    for length in (1, 2, 4):
        with test.subTest(length=length):
            with test.assertRaisesRegex(ValueError, r"model\.world_count \+ 1 \(3\)"):
                solver.reset(state, wp.ones(length, dtype=wp.bool, device=device))
    with test.assertRaisesRegex(TypeError, "dtype bool"):
        solver.reset(state, wp.ones(3, dtype=wp.int32, device=device))
    # The solver keeps no impulse history, so a reset never touches the impulse scratch.
    np.testing.assert_array_equal(solver._impulses.numpy(), before)


def test_reset_isolates_global_slot(test, device, solve_mode="serial"):
    """Select local worlds and global entities independently through the final mask entry."""
    model = _build_two_worlds_with_global_body(device)
    solver = SolverSteel(model, solve_mode=solve_mode, update_mass_matrix_interval=100)
    state, output = model.state(), model.state()
    control = model.control()
    solver.step(state, output, control, None, 0.01)

    # The status has the mask's layout, so every entry is cleared only by its own mask entry.
    cases = (
        ([False, False, True], [0, 0, 1], [True, True, False]),
        ([True, False, False], [1, 0, 0], [False, True, True]),
        ([False, True, False], [0, 1, 0], [True, False, True]),
        (None, [1, 1, 1], [False, False, False]),
    )
    for mask, expected_refresh, expected_overflow in cases:
        with test.subTest(mask=mask):
            solver.constraint_overflow.fill_(True)
            solver.reset(state, None if mask is None else _mask(mask, device))
            np.testing.assert_array_equal(solver.constraint_overflow.numpy(), expected_overflow)
            solver.step(state, output, control, None, 0.01)
            np.testing.assert_array_equal(solver._mass_update_mask.numpy(), expected_refresh)
            # The request is consumed by the first step after the reset.
            solver.step(state, output, control, None, 0.01)
            np.testing.assert_array_equal(solver._mass_update_mask.numpy(), [0, 0, 0])


class TestSteelReset(unittest.TestCase):
    pass


for _name, _func in (
    ("test_reset_validates_mask_length", test_reset_validates_mask_length),
    ("test_reset_isolates_global_slot", test_reset_isolates_global_slot),
):
    add_function_test(TestSteelReset, _name, _func, devices=get_test_devices())


PLATFORM_TOP = 0.5


BOX_HALF = 0.1


def _stack_on_platform(device, num_worlds=2):
    """Two free boxes stacked on a position-driven platform slider, without a ground plane.

    The lower box couples the platform's dense rows to the box-box free-body rows, so the
    stack only rests if the two row families see each other's impulses.
    """
    world = newton.ModelBuilder()
    world.default_shape_cfg.mu = 0.5
    platform = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, PLATFORM_TOP - 0.05), wp.quat_identity()))
    world.add_shape_box(platform, hx=0.4, hy=0.4, hz=0.05)
    slider = world.add_joint_prismatic(
        -1,
        platform,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, PLATFORM_TOP - 0.05), wp.quat_identity()),
        target_ke=5.0e4,
        target_kd=5.0e2,
    )
    world.add_articulation([slider])
    for level in range(2):
        z = PLATFORM_TOP + BOX_HALF * (2 * level + 1)
        body = world.add_body(xform=wp.transform(wp.vec3(0.02 * level, 0.0, z), wp.quat_identity()))
        world.add_shape_box(body, hx=BOX_HALF, hy=BOX_HALF, hz=BOX_HALF)
    builder = newton.ModelBuilder()
    builder.replicate(world, num_worlds, spacing=(2.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _run_stack(model, solver, steps):
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    return state_0


def test_mixed_world_stack_rests(test, device):
    """Rest a box stack on an articulated platform: dense and free-body rows exchange impulses every sweep."""
    model = _stack_on_platform(device)
    solver = SolverSteel(model, iterations=16)
    state = _run_stack(model, solver, 240)
    solver.check_constraint_capacity()
    test.assertGreater(int(solver._constraint_count.numpy()[0]), 0)
    test.assertGreater(int(solver._mf_constraint_count.numpy()[0]), 0)
    # The drive spring sags under the load; the boxes rest on the platform and on each other.
    body_q = state.body_q.numpy().reshape(model.world_count, 3, 7)
    platform_top = body_q[:, 0, 2] + 0.05
    for level in range(2):
        expected = platform_top + BOX_HALF * (2 * level + 1)
        np.testing.assert_allclose(body_q[:, level + 1, 2], expected, atol=2.0e-3, err_msg=f"box {level}")
    test.assertLess(float(np.abs(state.body_qd.numpy()).max()), 2.0e-2)


def test_captured_mixed_step_matches_eager(test, device):
    """Replay a captured collide and step on a mixed scene like eager stepping."""
    trajectories = []
    for capture in (False, True):
        model = _stack_on_platform(device)
        solver = SolverSteel(model)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        control = model.control()

        def substep(
            solver=solver, pipeline=pipeline, contacts=contacts, state_0=state_0, state_1=state_1, control=control
        ):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))

        substep()
        if capture:
            with wp.ScopedCapture(device=device) as graph:
                substep()
            for _ in range(59):
                wp.capture_launch(graph.graph)
        else:
            for _ in range(59):
                substep()
        trajectories.append(state_0.body_q.numpy())
    # The right-hand side accumulates the contributions of several articulations with atomics,
    # so two runs agree only to accumulated round-off (about 1e-5 here).
    np.testing.assert_allclose(trajectories[1][:, :3], trajectories[0][:, :3], rtol=0.0, atol=1.0e-4)
    np.testing.assert_allclose(trajectories[1][:, 3:], trajectories[0][:, 3:], rtol=0.0, atol=5.0e-4)


class TestSteelMixedWorld(unittest.TestCase):
    pass


for _name, _func, _devices in (
    ("test_mixed_world_stack_rests", test_mixed_world_stack_rests, get_test_devices()),
    ("test_captured_mixed_step_matches_eager", test_captured_mixed_step_matches_eager, get_cuda_test_devices()),
):
    add_function_test(TestSteelMixedWorld, _name, _func, devices=_devices)


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by the xyzw quaternion ``q``."""
    u, w = q[:3], q[3]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _closure_frames(model, joint):
    """Return a loop-closing joint's parent, child, anchor transforms and hinge axis, read once from the model."""
    parent, child = int(model.joint_parent.numpy()[joint]), int(model.joint_child.numpy()[joint])
    x_p = model.joint_X_p.numpy()[joint].astype(np.float64)
    x_c = model.joint_X_c.numpy()[joint].astype(np.float64)
    axis = np.array([1.0, 0.0, 0.0])
    if int(model.joint_type.numpy()[joint]) == int(newton.JointType.REVOLUTE):
        axis = model.joint_axis.numpy()[int(model.joint_qd_start.numpy()[joint])].astype(np.float64)
    return parent, child, x_p, x_c, axis


def _closure_metrics(frames, body_q) -> tuple[float, float]:
    """Return a loop-closing joint's anchor gap [m] and hinge-axis misalignment [deg] for host body poses."""
    parent, child, x_p, x_c, axis = frames
    a_p, p_a = _rotate(x_p[3:], axis), x_p[:3]
    if parent >= 0:
        a_p = _rotate(body_q[parent, 3:], a_p)
        p_a = body_q[parent, :3] + _rotate(body_q[parent, 3:], x_p[:3])
    a_c = _rotate(body_q[child, 3:], _rotate(x_c[3:], axis))
    p_b = body_q[child, :3] + _rotate(body_q[child, 3:], x_c[:3])
    misalignment = np.degrees(np.arccos(np.clip(np.dot(a_p, a_c), -1.0, 1.0)))
    return float(np.linalg.norm(p_a - p_b)), float(misalignment)


def _build_world_hinged_swing(test, closure, start_angle=0.6):
    """Hang a body from the world by a hinge about x, with its center of mass offset along the axis.

    ``closure`` is ``"revolute"`` or ``"ball"`` for a loop joint beside a free joint, or ``"tree"``
    for the same hinge as an articulation joint. Gravity twists the body about the hinge's
    perpendicular, which only a REVOLUTE closure's hinge rows resist.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    start = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), start_angle)
    body = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), start),
        mass=1.0,
        com=wp.vec3(0.15, 0.0, -0.3),
        inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.01),
    )
    x_p = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    x_c = wp.transform_identity()
    if closure == "tree":
        joint = b.add_joint_revolute(
            parent=-1, child=body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=x_p, child_xform=x_c
        )
        b.joint_q[-1] = start_angle
        b.add_articulation([joint])
        return b, joint
    b.add_articulation([b.add_joint_free(child=body)])
    if closure == "revolute":
        add_loop_joint = functools.partial(
            b.add_joint_revolute, parent=-1, child=body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=x_p, child_xform=x_c
        )
    else:
        add_loop_joint = functools.partial(b.add_joint_ball, parent=-1, child=body, parent_xform=x_p, child_xform=x_c)
    joint = _expect_one_warning(
        test, newton.NewtonWarning, "another joint already connects these bodies", add_loop_joint
    )
    return b, joint


def _build_square_loop(closure):
    """Build four revolute links around a horizontal unit square (axes z, x, y, z), closed at the base.

    The loop is spatial, so a BALL cut frees a rotation that gravity excites; a REVOLUTE cut about x
    keeps the square rigid.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    inertia = wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01)
    base = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), mass=0.5, inertia=inertia)
    joints = [
        b.add_joint_fixed(parent=-1, child=base, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    ]
    corners = np.array([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)])
    centers = np.array([(0.5, 0.0, 1.0), (1.0, 0.5, 1.0), (0.5, 1.0, 1.0), (0.0, 0.5, 1.0)])
    axes = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    links, prev, prev_center = [], base, np.array((0.0, 0.0, 1.0))
    for corner, center, axis in zip(corners, centers, axes, strict=True):
        child = b.add_link(xform=wp.transform(wp.vec3(*center), wp.quat_identity()), mass=0.5, inertia=inertia)
        joints.append(
            b.add_joint_revolute(
                parent=prev,
                child=child,
                axis=wp.vec3(*axis),
                parent_xform=wp.transform(wp.vec3(*(corner - prev_center)), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(corner - center)), wp.quat_identity()),
            )
        )
        links.append(child)
        prev, prev_center = child, center
    b.add_articulation(joints)
    x_p = wp.transform_identity()
    x_c = wp.transform(wp.vec3(*(corners[0] - centers[3])), wp.quat_identity())
    if closure == "revolute":
        joint = b.add_joint_revolute(
            parent=base, child=links[3], axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=x_p, child_xform=x_c
        )
    else:
        joint = b.add_joint_ball(parent=base, child=links[3], parent_xform=x_p, child_xform=x_c)
    return b, joint


def _run_closure(builder, joint, device, steps=500, **solver_options):
    """Step a model; return its worst closure gap [m], worst misalignment [deg], body poses per step and the solver."""
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=8, enable_joint_limits=True, **solver_options)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    poses = []
    for _ in range(steps):
        solver.step(state_0, state_1, control, None, 1.0 / 500.0)
        state_0, state_1 = state_1, state_0
        poses.append(state_0.body_q.numpy().astype(np.float64))
    worst_gap, worst_misalignment = 0.0, 0.0
    if joint is not None:
        frames = _closure_frames(model, joint)
        for body_q in poses:
            gap, misalignment = _closure_metrics(frames, body_q)
            # np.max carries a NaN gap or misalignment through to the caller's bounds.
            worst_gap, worst_misalignment = np.max((worst_gap, gap)), np.max((worst_misalignment, misalignment))
    return worst_gap, worst_misalignment, np.array(poses), solver


def test_revolute_loop_world_hinge_holds_its_axis(test, device):
    """Swing a body hung from the world by a REVOLUTE loop joint like the same tree hinge; a BALL closure tumbles."""
    gap, misalignment, loop, _ = _run_closure(*_build_world_hinged_swing(test, "revolute"), device)
    test.assertLess(gap, 5.0e-4)
    test.assertLess(misalignment, 0.05)
    builder, _ = _build_world_hinged_swing(test, "tree")
    tree = _run_closure(builder, None, device)[2]
    loop, tree = loop[:, 0], tree[:, 0]
    swing = np.degrees(2.0 * np.arccos(np.clip(np.abs(tree[:, 6]), 0.0, 1.0)))
    test.assertGreater(swing.max() - swing.min(), 20.0, "the tree reference should swing")
    dots = np.clip(np.abs(np.sum(loop[:, 3:] * tree[:, 3:], axis=1)), 0.0, 1.0)
    test.assertLess(np.degrees(2.0 * np.arccos(dots)).max(), 1.0, "the loop hinge must swing like the tree hinge")
    test.assertLess(np.linalg.norm(loop[:, :3] - tree[:, :3], axis=1).max(), 2.0e-3)
    ball_misalignment = _run_closure(*_build_world_hinged_swing(test, "ball"), device)[1]
    test.assertGreater(ball_misalignment, 10.0, "a BALL closure should let the body tumble")


def test_revolute_loop_spatial_loop_stays_rigid(test, device):
    """Keep a spatial four-link loop closed by a REVOLUTE joint rigid under gravity; a BALL closure frees it."""
    gap, misalignment, _, _ = _run_closure(*_build_square_loop("revolute"), device)
    test.assertLess(gap, 5.0e-4)
    test.assertLess(misalignment, 0.05)
    test.assertGreater(_run_closure(*_build_square_loop("ball"), device)[1], 10.0)


def test_revolute_loop_pre_eliminates_five_rows(test, device):
    """Pre-eliminate every live row of a REVOLUTE closure.

    No hinge of the square moves the closure's anchor along y, so that point row is null: eigenbasis rows drop it and
    pre-eliminate the other four, both hinge rows included. The default world-axis rows keep a weak y row once the
    square sags and pre-eliminate all five.
    """
    for basis, live in (("default", 5), ("eig", 4)):
        with test.subTest(basis=basis):
            kwargs = {} if basis == "default" else {"closure_row_basis": basis}
            gap, misalignment, _, solver = _run_closure(
                *_build_square_loop("revolute"), device, enable_bilateral_preelimination=True, **kwargs
            )
            test.assertTrue(solver._preelim_active)
            test.assertEqual(int(solver._preelim_nB.numpy()[0]), live)
            test.assertTrue(np.all(solver._connect_row_inv_norm.numpy()[0, 3:5] > 0.0), "both hinge rows are live")
            test.assertLess(gap, 1.0e-4)
            test.assertLess(misalignment, 0.01)


def _check_revolute_loop_axis_edit(test, device, captured):
    """Hold a loop hinge about x against a pull about y, then edit ``Model.joint_axis`` in place to y."""
    builder, joint = _build_world_hinged_swing(test, "revolute", start_angle=0.0)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=8, enable_joint_limits=True)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()
    start = state_0.body_q.numpy()[0, 3:].astype(np.float64)

    def step_pair():
        nonlocal state_0, state_1
        for _ in range(2):
            solver.step(state_0, state_1, control, None, 1.0 / 500.0)
            state_0, state_1 = state_1, state_0

    run = step_pair
    if captured:
        # Two steps per graph leave state_0 holding the newest state after every replay.
        step_pair()
        with wp.ScopedCapture(device=device) as capture:
            step_pair()

        def run():
            wp.capture_launch(capture.graph)

    def rotation_since_start():
        """Return the body's rotation vector [deg] relative to its start orientation."""
        x1, y1, z1, w1 = state_0.body_q.numpy()[0, 3:].astype(np.float64)
        x0, y0, z0, w0 = -start[0], -start[1], -start[2], start[3]
        rel = np.array(
            [
                w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0,
                w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0,
                w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0,
                w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0,
            ]
        )
        if rel[3] < 0.0:
            rel = -rel
        sin_half = np.linalg.norm(rel[:3])
        if sin_half == 0.0:
            return np.zeros(3)
        return np.degrees(rel[:3] / sin_half * 2.0 * np.arctan2(sin_half, rel[3]))

    # The center of mass is offset along x below the pivot, so gravity pulls about y.
    for _ in range(100):
        run()
    test.assertLess(np.linalg.norm(rotation_since_start()), 0.05, "a hinge about x must hold against a pull about y")
    axis = model.joint_axis.numpy()
    axis[int(model.joint_qd_start.numpy()[joint])] = (0.0, 1.0, 0.0)
    model.joint_axis.assign(axis)
    if not captured:
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    for _ in range(100):
        run()
    rotation = rotation_since_start()
    test.assertGreater(abs(rotation[1]), 5.0, "after the edit the body must swing about y")
    test.assertLess(np.hypot(rotation[0], rotation[2]), 0.05, "and only about y")
    gap, misalignment = _closure_metrics(_closure_frames(model, joint), state_0.body_q.numpy().astype(np.float64))
    test.assertLess(gap, 5.0e-4)
    test.assertLess(misalignment, 0.05)


def test_revolute_loop_axis_edit_applies_at_runtime(test, device):
    """Re-aim a loop hinge by editing ``Model.joint_axis`` and notifying ``JOINT_PROPERTIES``."""
    _check_revolute_loop_axis_edit(test, device, captured=False)


def test_revolute_loop_axis_edit_applies_between_replays(test, device):
    """Re-aim a loop hinge by editing ``Model.joint_axis`` in place between replays of one captured graph."""
    _check_revolute_loop_axis_edit(test, device, captured=True)


def test_revolute_loop_overflow_drops_all_five_rows(test, device):
    """Keep a REVOLUTE closure whole when its five rows fit, and drop it whole when one row is missing."""
    model = _build_world_hinged_swing(test, "revolute")[0].finalize(device=device)

    def row_count(capacity):
        solver = SolverSteel(
            model, solve_mode="serial", articulation_constraint_max=capacity, warn_constraint_overflow=False
        )
        state_0, state_1 = model.state(), model.state()
        solver.step(state_0, state_1, model.control(), None, 1.0 / 500.0)
        slot = int(solver._connect_slot.numpy()[0])
        return int(solver._constraint_count.numpy()[0]), slot, bool(solver.constraint_overflow.numpy()[0])

    rows, slot, overflow = row_count(32)
    test.assertGreaterEqual(rows, 5)
    test.assertGreaterEqual(slot, 0)
    test.assertFalse(overflow)
    test.assertEqual(row_count(rows), (rows, slot, False))
    test.assertEqual(row_count(rows - 1), (rows - 5, -1, True))


def test_revolute_loop_warns_about_ignored_limits_and_drives(test, device):
    """Warn at construction about limits, drive gains, damping, armature or a zero axis on a loop-closing REVOLUTE joint."""
    for lower, upper in ((-0.5, 0.5), (-2.0 * MAXVAL, MAXVAL)):
        builder, joint = _build_world_hinged_swing(test, "revolute")
        dof = builder.joint_qd_start[joint]
        builder.joint_limit_lower[dof], builder.joint_limit_upper[dof] = lower, upper
        with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* limits"):
            SolverSteel(builder.finalize(device=device))
    builder, joint = _build_world_hinged_swing(test, "revolute")
    builder.joint_target_ke[builder.joint_qd_start[joint]] = 10.0
    with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* drive gains"):
        SolverSteel(builder.finalize(device=device))
    for name, attribute, value in (
        ("damping", "joint_damping", 100.0),
        ("spring stiffness", "joint_stiffness", 5.0),
        ("armature", "joint_armature", 0.1),
    ):
        builder, joint = _build_world_hinged_swing(test, "revolute")
        getattr(builder, attribute)[builder.joint_qd_start[joint]] = value
        with test.assertWarnsRegex(newton.NewtonWarning, f"loop-closing REVOLUTE joint .* {name}"):
            SolverSteel(builder.finalize(device=device))
    builder, joint = _build_world_hinged_swing(test, "revolute")
    builder.joint_axis[builder.joint_qd_start[joint]] = (0.0, 0.0, 0.0)
    with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* zero or non-finite axis"):
        SolverSteel(builder.finalize(device=device))
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        SolverSteel(_build_world_hinged_swing(test, "revolute")[0].finalize(device=device))


def test_revolute_loop_warns_about_edits_it_ignores(test, device):
    """Warn on an eager notification after an edit to a zero or NaN axis or to damping of a loop-closing REVOLUTE joint."""
    model = _build_world_hinged_swing(test, "revolute")[0].finalize(device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        solver = SolverSteel(model)
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES | newton.ModelFlags.JOINT_DOF_PROPERTIES)
    dof = int(model.joint_qd_start.numpy()[1])
    axis = model.joint_axis.numpy()
    for bad_axis in ((0.0, 0.0, 0.0), (np.nan, 0.0, 0.0)):
        axis[dof] = bad_axis
        model.joint_axis.assign(axis)
        with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint 1 has a zero or non-finite axis"):
            solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    damping = model.joint_damping.numpy()
    damping[dof] = 100.0
    model.joint_damping.assign(damping)
    with test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint 1 has damping"):
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)


def test_revolute_loop_dof_gets_no_drive_or_velocity_limit_rows(test, device):
    """Give a loop-closing REVOLUTE joint's DOF no drive or velocity-limit row; the steps match a run without them."""

    def run(gain=False, **solver_options):
        builder, joint = _build_square_loop("revolute")
        loop_dof = builder.joint_qd_start[joint]
        # Moving tree hinges and a loop DOF far over its velocity limit, which a per-articulation
        # velocity prescale would apply to the whole tree.
        for tree_joint in range(1, joint):
            builder.joint_qd[builder.joint_qd_start[tree_joint]] = 0.5
        builder.joint_qd[loop_dof] = 2.0
        builder.joint_velocity_limit[loop_dof] = 0.1
        if gain:
            builder.joint_target_ke[loop_dof] = 50.0
            builder.joint_target_kd[loop_dof] = 1.0
            builder.joint_target_q[builder.joint_q_start[joint]] = 0.3
            context = test.assertWarnsRegex(newton.NewtonWarning, "loop-closing REVOLUTE joint .* drive gains")
        else:
            context = warnings.catch_warnings()
        with context:
            if not gain:
                warnings.simplefilter("error", newton.NewtonWarning)
            _, _, poses, solver = _run_closure(builder, joint, device, steps=100, solve_mode="serial", **solver_options)
        return poses, int(solver._constraint_count.numpy()[0])

    reference, reference_rows = run(drive_mode="rows")
    with test.subTest("drive rows"):
        poses, rows = run(gain=True, drive_mode="rows")
        test.assertEqual(rows, reference_rows)
        np.testing.assert_array_equal(poses, reference)
    with test.subTest("velocity-limit rows"):
        poses, rows = run(enable_joint_velocity_limits=True)
        # The four tree hinges take two rows each, the loop hinge none.
        test.assertEqual(rows, reference_rows + 8)
        np.testing.assert_array_equal(poses, reference)


def test_revolute_loop_realigns_to_the_nearer_axis_direction(test, device):
    """Realign a REVOLUTE closure that starts 179 degrees off along the short way to the hinge line."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.01),
    )
    b.add_articulation([b.add_joint_free(child=body)])
    flipped = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.radians(179.0)))
    joint = _expect_one_warning(
        test,
        newton.NewtonWarning,
        "another joint already connects these bodies",
        functools.partial(
            b.add_joint_revolute,
            parent=-1,
            child=body,
            axis=wp.vec3(1.0, 0.0, 0.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(), flipped),
        ),
    )
    _, _, poses, solver = _run_closure(b, joint, device, steps=200)
    frames = _closure_frames(solver.model, joint)
    line_error = [min(m, 180.0 - m) for m in (_closure_metrics(frames, body_q)[1] for body_q in poses)]
    test.assertLess(max(line_error), 1.01)
    test.assertLess(line_error[-1], 0.05)


def test_revolute_loop_from_fixed_root_matches_world_parent(test, device):
    """Step an open REVOLUTE closure to a fixed articulation root like the same closure to the world."""

    def run(parent):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root_xform = wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
        root = b.add_link(xform=root_xform)
        b.add_shape_box(root, hx=0.05, hy=0.05, hz=0.05)
        load = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()))
        b.add_shape_box(load, hx=0.04, hy=0.04, hz=0.04)
        b.add_articulation(
            [
                b.add_joint_fixed(parent=-1, child=root, parent_xform=root_xform),
                b.add_joint_ball(
                    parent=root, child=load, child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
                ),
            ]
        )
        # The child anchor is the load's center of mass; the parent anchor is 5 cm away and out of the rod's reach.
        anchor = wp.vec3(0.03, 0.04, -0.2) if parent == root else wp.vec3(0.03, 0.04, 0.8)
        add_loop_joint = functools.partial(
            b.add_joint_revolute,
            parent=parent,
            child=load,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=wp.transform(anchor, wp.quat_identity()),
        )
        if parent == root:
            joint = _expect_one_warning(
                test, newton.NewtonWarning, "another joint already connects these bodies", add_loop_joint
            )
        else:
            joint = add_loop_joint()
        return _run_closure(b, joint, device, steps=50, solve_mode="serial")[2]

    # Both closures measure their gap from the articulation's reference point (the fixed root's joint_X_p).
    np.testing.assert_allclose(run(parent=0), run(parent=-1), atol=1.0e-6)


def _build_closure_ladder(device, offsets, units=4, world_closure=False):
    """A hinged spine whose links each carry two two-link leaf chains, closed tip to tip by loop joints.

    Each unit's tips are closed to each other (REVOLUTE on even units, BALL on odd ones), and the left tips of
    neighbouring units by BALL closures. One fixed-base copy per entry of ``offsets`` [m]. The planar layout leaves
    several closure rows nearly degenerate (``|J|`` around ``1e-4`` before normalization). ``world_closure`` also
    pins the last unit's right tip to the world with a BALL closure, at an anchor that ``offsets`` move exactly.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    tips = _add_closure_ladder(template, units)
    if world_closure:
        # The right tip of the last unit rests at (-0.2, 0, 1.9 - 0.3 * (units - 1)); its anchor 0.2 m along x sits on
        # the spine axis, at a point float32 holds exactly after any of the test offsets.
        tip_z = 1.9 - 0.3 * (units - 1)
        template.add_joint_ball(
            -1,
            tips[-1][1],
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, round(tip_z * 64.0) / 64.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        )
    builder = newton.ModelBuilder()
    builder.replicate(template, len(offsets), xforms=[wp.transform(wp.vec3(*o), wp.quat_identity()) for o in offsets])
    return builder.finalize(device=device)


def _add_closure_ladder(template, units):
    """Add one closure ladder (see :func:`_build_closure_ladder`) to ``template``; return each unit's two tip bodies."""
    joints, tips, parent = [], [], -1
    for u in range(units):
        spine = template.add_link(mass=1.0 + 0.1 * u, inertia=wp.mat33(np.eye(3) * 0.01))
        offset = wp.vec3(0.0, 0.0, 2.0) if u == 0 else wp.vec3(0.0, 0.0, -0.3)
        joints.append(
            template.add_joint_revolute(
                parent,
                spine,
                axis=wp.vec3(1.0, 0.0, 0.0),
                parent_xform=wp.transform(offset, wp.quat_identity()),
                target_ke=20.0,
                target_kd=1.0,
                armature=0.002,
            )
        )
        pair = []
        for side in (1.0, -1.0):
            prev = spine
            for i in range(2):
                link = template.add_link(mass=0.3 + 0.05 * i, inertia=wp.mat33(np.eye(3) * 0.003))
                joints.append(
                    template.add_joint_revolute(
                        prev,
                        link,
                        axis=wp.vec3(0.0, 1.0, 0.0) if i else wp.vec3(0.0, 0.0, 1.0),
                        parent_xform=wp.transform(wp.vec3(0.1 * side, 0.0, -0.05), wp.quat_identity()),
                        target_ke=5.0,
                        target_kd=0.2,
                        armature=0.001,
                    )
                )
                prev = link
            pair.append(prev)
        tips.append(pair)
        parent = spine
    template.add_articulation(joints)
    # Anchors that coincide in the rest pose: the tips sit 0.2 m either side of 0.1 m below their spine link.
    xa = wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity())
    xb = wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity())
    xn = wp.transform(wp.vec3(-0.2, 0.0, 0.3), wp.quat_identity())
    for u, (left, right) in enumerate(tips):
        if u % 2:
            template.add_joint_ball(left, right, parent_xform=xa, child_xform=xb)
        else:
            template.add_joint_revolute(left, right, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=xa, child_xform=xb)
        if u + 1 < units:
            template.add_joint_ball(left, tips[u + 1][0], parent_xform=xa, child_xform=xn)
    return tips


def _float64_closure_gaps(model, joint_q):
    """Every loop joint's anchor gap [m] from float64 forward kinematics of revolute trees."""

    def tf(x):
        m = np.eye(4)
        m[:3, :3] = np.asarray(wp.quat_to_matrix(wp.quat(*x[3:])), dtype=np.float64).reshape(3, 3)
        m[:3, 3] = x[:3]
        return m

    def rot(axis, angle):
        a = axis / np.linalg.norm(axis)
        k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        m = np.eye(4)
        m[:3, :3] = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k
        return m

    X_p = model.joint_X_p.numpy().astype(np.float64)
    X_c = model.joint_X_c.numpy().astype(np.float64)
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    art, jtype = model.joint_articulation.numpy(), model.joint_type.numpy()
    q_start, qd_start, axis = model.joint_q_start.numpy(), model.joint_qd_start.numpy(), model.joint_axis.numpy()
    q = np.asarray(joint_q, dtype=np.float64)
    body = {}
    for j in range(model.joint_count):
        if art[j] < 0:
            continue
        assert jtype[j] == newton.JointType.REVOLUTE
        X_wp = body[parent[j]] if parent[j] >= 0 else np.eye(4)
        jt = rot(axis[qd_start[j]].astype(np.float64), q[q_start[j]])
        body[child[j]] = X_wp @ tf(X_p[j]) @ jt @ np.linalg.inv(tf(X_c[j]))
    gaps = []
    body[-1] = np.eye(4)
    for j in range(model.joint_count):
        if art[j] < 0:
            a = (body[parent[j]] @ tf(X_p[j]))[:3, 3]
            b = (body[child[j]] @ tf(X_c[j]))[:3, 3]
            gaps.append(np.linalg.norm(a - b))
    return np.array(gaps)


def test_closure_rows_are_translation_invariant(test, device):
    """The closure ladder steps alike at the origin and 256 m away: closure gaps, row gaps and velocities.

    World 1 is world 0 translated, and every step both start from world 0's state. The rows take the closure gap and
    lever arms from root-relative body poses. From world poses, world 1's gaps carried about 1e-5 m of float32 rounding,
    which the ladder's nearly degenerate (normalized) rows amplified: normalized gaps then differed by up to 0.14,
    velocities by several times their size and closure gaps by about 0.15 mm.
    """
    model = _build_closure_ladder(device, offsets=[(0.0, 0.0, 0.0), (256.0, 256.0, 0.0)])
    solver = SolverSteel(
        model, iterations=8, update_mass_matrix_interval=1, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )
    state, out = model.state(), model.state()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    qd = np.random.default_rng(3).uniform(-0.5, 0.5, n_dofs).astype(np.float32)
    state.joint_qd.assign(np.concatenate([qd, qd]))
    control = model.control()
    for _ in range(6):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], v[n_dofs:] = (
            q[:n_coords],
            v[:n_dofs],
        )  # fixed-base trees: the joint coordinates do not see the translation
        state.joint_q.assign(q)
        state.joint_qd.assign(v)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, out, control, None, 1.0 / 120.0)
        rows = int(solver._constraint_count.numpy()[0])
        closure = solver._row_type.numpy()[0, :rows] == PGS_CONSTRAINT_TYPE_CONNECT
        phi = solver._phi.numpy()[:, :rows]
        np.testing.assert_allclose(phi[1][closure], phi[0][closure], rtol=0.0, atol=2.0e-3)
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        test.assertTrue(np.all(np.isfinite(gaps)))
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=1.0e-6)
        state.assign(out)


def test_world_parent_closure_rows_are_translation_invariant(test, device):
    """A closure to the world steps alike at the origin and far from it.

    The ladder's last tip is pinned to a world anchor that the world offset moves exactly. Its rows measure the gap
    and lever arms from the articulation's reference point, the fixed root's ``joint_X_p``, so the world anchor and
    the tip both lose the offset before any rounding. From world poses, the tip's position 256 m out carried up to
    3e-5 m of float32 rounding (one ulp of 256 m) into the closure gap, several times the gap the closure holds.
    """
    offset = (256.0, 256.0, 0.0)
    model = _build_closure_ladder(device, offsets=[(0.0, 0.0, 0.0), offset], world_closure=True)
    solver = SolverSteel(
        model, iterations=8, update_mass_matrix_interval=1, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )
    state, out = model.state(), model.state()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    qd = np.random.default_rng(5).uniform(-0.5, 0.5, n_dofs).astype(np.float32)
    state.joint_qd.assign(np.concatenate([qd, qd]))
    control = model.control()
    world_closures = np.flatnonzero(solver._connect_body_p_np < 0)
    test.assertEqual(len(world_closures), 2)
    largest_gap = 0.0
    for _ in range(6):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], v[n_dofs:] = q[:n_coords], v[:n_dofs]
        state.joint_q.assign(q)
        state.joint_qd.assign(v)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, out, control, None, 1.0 / 120.0)
        slots = solver._connect_slot.numpy()[world_closures]
        inv_norm = solver._connect_row_inv_norm.numpy()[world_closures, :3]
        phi = solver._phi.numpy()
        # The rows store the gap divided by |J|; |J| itself carries the world position's rounding, so compare the gap.
        # An inert row stores phi = inv_norm = 0; it must be inert in both copies, and only active rows are compared.
        active = inv_norm[0] > 0.0
        np.testing.assert_array_equal(inv_norm[1] > 0.0, active)
        gap = [phi[w, slots[w] : slots[w] + 3][active] / inv_norm[w][active] for w in range(2)]
        largest_gap = max(largest_gap, float(np.abs(gap[0]).max()))
        np.testing.assert_allclose(gap[1], gap[0], rtol=0.0, atol=1.0e-6)
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        test.assertTrue(np.all(np.isfinite(gaps)))
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=1.0e-6)
        state.assign(out)
    test.assertGreater(largest_gap, 1.0e-6)  # the closure opened, so the rows compared real gaps


def test_second_root_closure_rows_are_translation_invariant(test, device):
    """A closure between the subtrees of two world roots of one articulation steps alike far from the origin.

    The articulation has two hinged roots, each carrying one link, and a BALL closure joins the two links. The second
    root's subtree is measured from the articulation's reference point through its exact ``joint_X_p``, as the first
    is, so the far copy's closure rows match the near copy's to rounding of the small offsets. Measured from the first
    root body's FK position instead, which rounds the 256 m offset, the far copy's closure gap was off by up to 8e-6 m
    within the six steps.
    """
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    joints, tips = [], []
    for side, tip_axis in ((-1.0, wp.vec3(0.0, 1.0, 0.0)), (1.0, wp.vec3(0.0, 0.0, 1.0))):
        # Each root link's origin sits 0.3 m below its hinge, so its FK position rounds the world offset. The hinges
        # sit where float32 holds the offset copy exactly, so the far copy is an exact translation.
        root = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        joints.append(
            template.add_joint_revolute(
                -1,
                root,
                axis=wp.vec3(1.0, 0.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.25 * side, 2.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()),
                target_ke=20.0,
                target_kd=1.0,
                armature=0.002,
            )
        )
        tip = template.add_link(mass=0.3, inertia=wp.mat33(np.eye(3) * 0.003))
        joints.append(
            template.add_joint_revolute(
                root,
                tip,
                axis=tip_axis,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.3), wp.quat_identity()),
                target_ke=5.0,
                target_kd=0.2,
                armature=0.001,
            )
        )
        tips.append(tip)
    template.add_articulation(joints)
    # Both anchors sit at (0, 0, 1.3) in the rest pose.
    template.add_joint_ball(
        tips[0],
        tips[1],
        parent_xform=wp.transform(wp.vec3(0.0, 0.25, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, -0.25, -0.1), wp.quat_identity()),
    )
    builder = newton.ModelBuilder()
    offsets = [(0.0, 0.0, 0.0), (256.0, 256.0, 0.0)]
    builder.replicate(template, len(offsets), xforms=[wp.transform(wp.vec3(*o), wp.quat_identity()) for o in offsets])
    model = builder.finalize(device=device)
    test.assertEqual(int(model.joint_parent.numpy()[2]), -1)  # the second root joint
    test.assertEqual(int(model.joint_articulation.numpy()[2]), int(model.joint_articulation.numpy()[0]))

    solver = SolverSteel(model, iterations=8, update_mass_matrix_interval=1)
    state, out = model.state(), model.state()
    n_coords, n_dofs = model.joint_coord_count // 2, model.joint_dof_count // 2
    qd = np.random.default_rng(7).uniform(-2.0, 2.0, n_dofs).astype(np.float32)
    state.joint_qd.assign(np.concatenate([qd, qd]))
    control = model.control()
    largest_gap = 0.0
    for _ in range(6):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        q[n_coords:], v[n_dofs:] = q[:n_coords], v[:n_dofs]
        state.joint_q.assign(q)
        state.joint_qd.assign(v)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, out, control, None, 1.0 / 120.0)
        slots = solver._connect_slot.numpy()
        inv_norm = solver._connect_row_inv_norm.numpy()[:, :3]
        phi = solver._phi.numpy()
        active = inv_norm[0] > 0.0
        np.testing.assert_array_equal(inv_norm[1] > 0.0, active)
        gap = [phi[w, slots[w] : slots[w] + 3][active] / inv_norm[w][active] for w in range(2)]
        largest_gap = max(largest_gap, float(np.abs(gap[0]).max()))
        np.testing.assert_allclose(gap[1], gap[0], rtol=0.0, atol=2.0e-7)
        qd_out = out.joint_qd.numpy()
        np.testing.assert_allclose(
            qd_out[n_dofs:], qd_out[:n_dofs], rtol=0.0, atol=2.0e-2 * np.abs(qd_out[:n_dofs]).max()
        )
        gaps = _float64_closure_gaps(model, out.joint_q.numpy()).reshape(2, -1)
        test.assertTrue(np.all(np.isfinite(gaps)))
        np.testing.assert_allclose(gaps[1], gaps[0], rtol=0.0, atol=1.0e-6)
        state.assign(out)
    test.assertGreater(largest_gap, 1.0e-6)  # the closure opened, so the rows compared real gaps


def test_closure_rows_do_not_depend_on_the_launch_shape(test, device):
    """Two closure ladders of different sizes step bitwise alike with every serial launch block size.

    The connect rows are built by one thread per row, and the serial kernels (forward kinematics, loop Cholesky and
    triangular solves, row builders) size their blocks from the thread and SM counts. A thread's arithmetic does not
    depend on either, so BALL, REVOLUTE and FIXED closures in two articulation size groups give the same trajectory for
    every block size.
    """
    model = _two_ladders_with_a_weld(device)

    def run(block_dim):
        with kernel_overrides({} if block_dim is None else {"serial_kernel_block_dim": block_dim}):
            solver = SolverSteel(
                model,
                iterations=8,
                update_mass_matrix_interval=1,
                articulation_constraint_max=64,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
        test.assertEqual(sorted(solver._connect_rows.numpy().tolist()).count(6), 3)
        test.assertEqual(len(solver._connect_sizes), 2)
        result = _step_ladders(model, solver)
        # Every closure of both size groups, the welds' six rows included, wrote its rows. A correctly built row may
        # be inert, so check the row types rather than the Jacobians.
        slots, worlds = solver._connect_slot.numpy(), solver._connect_world.numpy()
        row_type = solver._row_type.numpy()
        for k, rows in enumerate(solver._connect_rows.numpy()):
            test.assertGreaterEqual(slots[k], 0)
            np.testing.assert_array_equal(row_type[worlds[k], slots[k] : slots[k] + rows], PGS_CONSTRAINT_TYPE_CONNECT)
        return result

    reference = run(None)
    test.assertTrue(np.all(np.isfinite(reference[1])))
    for block_dim in (8, 64, 256):
        with test.subTest(block_dim=block_dim):
            _assert_same_bits(run(block_dim), reference)


def _two_ladders_with_a_weld(device):
    """Three copies of a 3-unit and a 2-unit closure ladder, the small one welded between its tips (BALL, REVOLUTE and
    FIXED closures in two articulation size groups)."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    _add_closure_ladder(template, units=3)
    tips = _add_closure_ladder(template, units=2)
    template.add_joint_fixed(
        tips[0][1],
        tips[1][1],
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, -0.3), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
    )
    builder = newton.ModelBuilder()
    builder.replicate(template, 3, spacing=(1.0, 0.0, 0.0))
    return builder.finalize(device=device)


def _assert_same_bits(arrays, reference):
    """Assert that float32 arrays match ``reference`` bit for bit (``-0.0`` differs from ``0.0``)."""
    for a, b in zip(arrays, reference, strict=True):
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def _step_ladders(model, solver, steps=6):
    """Step ``model`` from a seeded random velocity; return the final ``joint_q`` and ``joint_qd``."""
    state, out = model.state(), model.state()
    state.joint_qd.assign(np.random.default_rng(5).uniform(-0.5, 0.5, model.joint_dof_count).astype(np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    for _ in range(steps):
        solver.step(state, out, control, None, 1.0 / 120.0)
        state, out = out, state
    return state.joint_q.numpy(), state.joint_qd.numpy()


def test_closure_rebasis_on_the_support_matches_the_full_walk(test, device):
    """The eigenbasis rebasis of the dense closure rows on each closure's support DOFs steps bitwise like a pass over
    every DOF of the articulation.

    Off the support every row entry is zero, and so is a DOF's entry on both ancestor walks when both take the
    anchors' midpoint; skipping them adds the same nonzero terms in the same order.
    """
    model = _two_ladders_with_a_weld(device)

    def make():
        return SolverSteel(
            model,
            iterations=8,
            update_mass_matrix_interval=1,
            articulation_constraint_max=64,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            closure_row_basis="eig",
        )

    support = make()
    reference = _step_ladders(model, support)
    test.assertTrue(np.all(np.isfinite(reference[1])))
    sup_len = support._connect_sup_len.numpy()
    shared = support._connect_sup_dof.numpy() & 1
    test.assertTrue(np.all(support._connect_at_midpoint.numpy() == 1))
    test.assertGreater(int(shared.sum()), 0, "the closures must have DOFs on both ancestor walks")

    # Every DOF of the closure's articulation, none marked shared: the full walk.
    full = make()
    n_dofs = np.asarray(full._model_plan.articulation_dof_count)[full._connect_art.numpy()]
    test.assertTrue(np.all(sup_len < n_dofs), "the support must be smaller than the articulation")
    full._connect_sup_off = wp.array(np.cumsum(n_dofs) - n_dofs, dtype=wp.int32, device=device)
    full._connect_sup_len = wp.array(n_dofs, dtype=wp.int32, device=device)
    full._connect_sup_dof = wp.array(np.concatenate([2 * np.arange(n) for n in n_dofs]), dtype=wp.int32, device=device)
    _assert_same_bits(_step_ladders(model, full), reference)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of two xyzw quaternions."""
    return np.concatenate([a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]), [a[3] * b[3] - a[:3] @ b[:3]]])


def _rotation_vector(q: np.ndarray) -> np.ndarray:
    """Rotation vector [rad] of the xyzw quaternion ``q``."""
    q = -q if q[3] < 0.0 else q
    s = np.linalg.norm(q[:3])
    return q[:3] * (2.0 * np.arctan2(s, q[3]) / s) if s > 1.0e-12 else 2.0 * q[:3]


def _build_planar_linkage(closure, orientation, offset=0.0, twist=0.0):
    """A planar linkage in its local xy plane (hinges about local z) on a free base turned by ``orientation``, no gravity.

    A crank and a rocker hang 0.2 m from base pivots 0.4 m apart. ``closure`` ``"ball"`` or ``"revolute"`` (about
    local z) joins a 0.4 m coupler on the crank to the rocker: a four-bar. ``"fixed"`` splits the coupler into two
    hinged links and welds the second to the rocker: a five-bar with one DOF. The closure's child anchor is moved
    ``offset`` [m] along the plane normal and, for a weld, turned ``twist`` [rad] about local x. The linkage can only
    move in its plane, so the tree reaches neither error.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.eye(3) * 0.01)

    def link(p):
        return b.add_link(
            xform=wp.transform(wp.quat_rotate(orientation, wp.vec3(*p)), orientation), mass=1.0, inertia=inertia
        )

    def hinge(parent, child, p):
        return b.add_joint_revolute(
            parent, child, axis=wp.vec3(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(*p), wp.quat_identity())
        )

    base = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), orientation), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05)
    )
    joints = [b.add_joint_free(child=base)]
    crank = link((0.0, 0.0, 0.0))
    joints.append(hinge(base, crank, (0.0, 0.0, 0.0)))
    tip_body, tip = link((0.0, -0.2, 0.0)), (0.4, 0.0, 0.0)
    joints.append(hinge(crank, tip_body, (0.0, -0.2, 0.0)))
    if closure == "fixed":
        second = link((0.2, -0.3, 0.0))
        joints.append(hinge(tip_body, second, (0.2, -0.1, 0.0)))
        tip_body, tip = second, (0.2, 0.1, 0.0)
    rocker = link((0.4, 0.0, 0.0))
    joints.append(hinge(base, rocker, (0.4, 0.0, 0.0)))
    b.add_articulation(joints)
    x_p = wp.transform(wp.vec3(*tip), wp.quat_identity())
    x_c = wp.transform(wp.vec3(0.0, -0.2, offset), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), twist))
    if closure == "ball":
        loop = b.add_joint_ball(tip_body, rocker, parent_xform=x_p, child_xform=x_c)
    elif closure == "revolute":
        loop = b.add_joint_revolute(tip_body, rocker, axis=wp.vec3(0.0, 0.0, 1.0), parent_xform=x_p, child_xform=x_c)
    else:
        loop = b.add_joint_fixed(tip_body, rocker, parent_xform=x_p, child_xform=x_c)
    return b, loop


def _closure_step_misses(model, solver, loop, state_0, state_1, dt, static=None):
    """Step once; return the closure's Baumgarte misses ``dt * (v_child - v_parent) + beta * gap`` [m] and
    ``dt * (omega_parent - omega_child) + beta * r`` [rad] (``r`` the weld rotation), with the solved velocities at
    the start pose and both anchors' point velocities taken at their midpoint, as the closure rows take them.
    ``static`` is :func:`_closure_static` of the model, read once by callers that step many times."""
    beta = solver.baumgarte
    q_0 = wp.clone(state_0.joint_q)
    body_q = state_0.body_q.numpy().astype(np.float64)
    solver.step(state_0, state_1, model.control(), None, dt)
    moved = model.state()
    newton.eval_fk(model, q_0, state_1.joint_qd, moved)
    body_qd = moved.body_qd.numpy().astype(np.float64)
    com, (parent, child, x_p, x_c, _axis) = static if static is not None else _closure_static(model, loop)
    p_a = body_q[parent, :3] + _rotate(body_q[parent, 3:], x_p[:3])
    p_b = body_q[child, :3] + _rotate(body_q[child, 3:], x_c[:3])
    mid = 0.5 * (p_a + p_b)

    def point_velocity(body):
        return body_qd[body, :3] + np.cross(
            body_qd[body, 3:], mid - body_q[body, :3] - _rotate(body_q[body, 3:], com[body])
        )

    point = dt * (point_velocity(child) - point_velocity(parent)) + beta * (p_b - p_a)
    q_a = _quat_mul(body_q[parent, 3:], x_p[3:])
    q_b = _quat_mul(body_q[child, 3:], x_c[3:])
    weld = _rotation_vector(_quat_mul(q_a, np.concatenate([-q_b[:3], q_b[3:]])))
    angular = dt * (body_qd[parent, 3:] - body_qd[child, 3:]) + beta * weld
    return point, angular


def _closure_static(model, loop):
    """Return the model's body COMs and the closure's :func:`_closure_frames`, which no step changes."""
    return model.body_com.numpy().astype(np.float64), _closure_frames(model, loop)


def _split(v, normal):
    """Return the component of ``v`` along the unit ``normal`` and the norm of the rest."""
    along = float(v @ normal)
    return along, float(np.linalg.norm(v - along * normal))


_TILTS = (1.0e-3, 1.0e-2, 1.0e-1)
_BETA = 0.2
_DT = 1.0 / 240.0


def _tilted_linkage_misses(device, closure, orientation, offset=0.0, twist=0.0, **solver_kwargs):
    """One step from rest of :func:`_build_planar_linkage`; return the point and angular misses and the plane normal."""
    builder, loop = _build_planar_linkage(closure, orientation, offset, twist)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    point, angular = _closure_step_misses(model, solver, loop, state_0, state_1, _DT)
    return point, angular, np.array(wp.quat_rotate(orientation, wp.vec3(0.0, 0.0, 1.0)), dtype=np.float64)


def check_tilted_closure_point_rows(test, device, closure):
    """A planar linkage tilted by a small angle out of a world-axis plane, with an out-of-plane anchor error ``dn``.

    The tree cannot reach ``dn``, so each step leaves ``beta * dn`` of it (the miss along the plane normal), and the
    in-plane miss is zero. World-axis rows give the plane normal's dominant world axis a row of norm about
    ``tilt * |J|`` that normalization turns into a copy of an in-plane row with the target ``dn / tan(tilt)``: the
    serial sweep, which ends on that row, misses by about ``beta * dn / tan(tilt)`` in plane. The eigenbasis drops
    the null row at every tilt. ``"world"`` is the default, so the test passes no basis for it.
    """
    dn = 1.0e-4
    for tilt in _TILTS:
        orientation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt)
        for basis in ("eig", "world"):
            with test.subTest(tilt=tilt, basis=basis):
                kwargs = {"closure_row_basis": "eig"} if basis == "eig" else {}
                point, _, normal = _tilted_linkage_misses(device, closure, orientation, offset=dn, **kwargs)
                along, in_plane = _split(point, normal)
                if basis == "world":
                    test.assertGreater(in_plane, 0.4 * _BETA * dn / np.tan(tilt))
                else:
                    test.assertLess(in_plane, 1.0e-2 * _BETA * dn)
                    test.assertAlmostEqual(along, _BETA * dn, delta=1.0e-2 * _BETA * dn)


def test_tilted_ball_closure_keeps_out_of_plane_error_out_of_plane(test, device):
    """A tilted planar four-bar with a BALL closure turns no out-of-plane anchor error into an in-plane miss."""
    check_tilted_closure_point_rows(test, device, "ball")


def test_tilted_weld_closure_keeps_out_of_plane_error_out_of_plane(test, device):
    """A tilted planar five-bar welded shut turns no out-of-plane anchor or rotation error into an in-plane miss.

    The point rows behave like a BALL closure's (see :func:`check_tilted_closure_point_rows`). For the rotation rows
    the plane normal sits ``tilt`` off world x, so the weak world-axis rotation row (about world z) is the last of its
    group, and its target is a rotation error ``dr`` about an in-plane axis divided by ``tan(tilt)``. The tree can
    only turn the weld about the plane normal: each step leaves ``beta * dr`` about the in-plane axis and should leave
    nothing about the normal.
    """
    check_tilted_closure_point_rows(test, device, "fixed")
    dr = 1.0e-4
    for tilt in _TILTS:
        # Local z (the plane normal) to (cos(tilt), 0, sin(tilt)); local x to (sin(tilt), 0, -cos(tilt)).
        orientation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi - tilt)
        for basis in ("eig", "world"):
            with test.subTest(tilt=tilt, basis=basis, rows="rotation"):
                kwargs = {"closure_row_basis": "eig"} if basis == "eig" else {}
                _, angular, normal = _tilted_linkage_misses(device, "fixed", orientation, twist=dr, **kwargs)
                about_normal, in_plane = _split(angular, normal)
                if basis == "world":
                    test.assertGreater(abs(about_normal), 0.4 * _BETA * dr / np.tan(tilt))
                else:
                    test.assertLess(abs(about_normal), 1.0e-2 * _BETA * dr)
                    test.assertAlmostEqual(in_plane, _BETA * dr, delta=1.0e-2 * _BETA * dr)


def test_tumbling_revolute_closure_keeps_out_of_plane_error_out_of_plane(test, device):
    """A free planar four-bar closed by a REVOLUTE joint tumbles through every tilt; its in-plane rows stay solved.

    The closure's anchors are ``dn`` apart along the hinge axis, which the tree cannot reach. With eigenbasis rows the
    in-plane miss of every step is what the same tumble shows without ``dn``, the convergence of the sweep; world-axis
    rows turn ``dn`` into in-plane misses of up to ``0.5 * beta * dn / tan(tilt)`` at the small tilts the tumble passes
    through.
    """
    dn = 1.0e-4

    def worst_in_plane(offset, **kwargs):
        builder, loop = _build_planar_linkage("revolute", wp.quat_identity(), offset)
        model = builder.finalize(device=device)
        solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **kwargs)
        state_0, state_1 = model.state(), model.state()
        qd = model.joint_qd.numpy()
        qd[3:6] = (2.0, 0.6, 0.0)  # the free base's angular velocity [rad/s]: about 1 rad of tumble
        state_0.joint_qd.assign(qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        static = _closure_static(model, loop)
        worst = 0.0
        for step in range(120):
            normal = _rotate(state_0.body_q.numpy()[0, 3:].astype(np.float64), np.array([0.0, 0.0, 1.0]))
            point, _ = _closure_step_misses(model, solver, loop, state_0, state_1, _DT, static)
            miss = _split(point, normal)[1]
            test.assertTrue(np.isfinite(miss), f"non-finite in-plane miss at step {step}")
            worst = max(worst, miss)
            state_0, state_1 = state_1, state_0
        return worst

    reference = worst_in_plane(0.0, closure_row_basis="eig")
    test.assertLess(worst_in_plane(dn, closure_row_basis="eig"), reference + 1.0e-3 * _BETA * dn)
    test.assertGreater(worst_in_plane(dn), 10.0 * _BETA * dn)


def test_revolute_closure_keeps_an_unreachable_hinge_error_out_of_its_live_hinge_row(test, device):
    """A REVOLUTE closure whose loop turns only one hinge normal leaves an authored misalignment about the other alone.

    A fixed root carries the closure's parent on a hinge about y and, on a second hinge about y, a link that turns
    the child about x; the REVOLUTE closure joins parent and child about y, and every joint axis and both anchors
    pass through the origin. The loop can turn the child about y and about ``x' = Ry(psi) x``, ``psi`` the second
    hinge's angle, but not about ``z' = Ry(psi) z``: a Sarrus linkage's cut hinge sees the same. The child's
    anchor frame is turned ``dr`` about its z axis, a hinge misalignment about ``z'`` that the tree cannot correct.

    The parent frame's two hinge normals (x and z) both read the one live rate about ``x'``, with weights ``cos psi``
    and ``sin psi``; normalized, they are two copies of one row whose targets are ``-dr * tan(psi)`` and
    ``dr / tan(psi)``, and their compromise turns the child about ``x'`` by up to ``beta * dr / tan(psi)`` per step.
    In the hinge rows' eigenbasis the ``z'`` row is null and inert, and the ``x'`` row has no error, so the child does
    not turn about ``x'``.
    """
    dr = 1.0e-4
    for psi in (0.05, 0.3):
        for basis in ("eig", "world"):
            with test.subTest(psi=psi, basis=basis):
                b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                inertia = wp.mat33(np.eye(3) * 0.01)
                y_axis = wp.vec3(0.0, 1.0, 0.0)
                root = b.add_link(mass=1.0, inertia=inertia)
                parent = b.add_link(mass=1.0, inertia=inertia)
                link = b.add_link(mass=1.0, inertia=inertia)
                child = b.add_link(mass=1.0, inertia=inertia)
                joints = [
                    b.add_joint_fixed(-1, root),
                    b.add_joint_revolute(root, parent, axis=y_axis),
                    b.add_joint_revolute(root, link, axis=y_axis),
                    b.add_joint_revolute(link, child, axis=wp.vec3(1.0, 0.0, 0.0)),
                ]
                b.add_articulation(joints)
                b.add_joint_revolute(
                    parent,
                    child,
                    axis=y_axis,
                    child_xform=wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), dr)),
                )
                b.joint_q[1] = psi
                model = b.finalize(device=device)
                kwargs = {"closure_row_basis": "eig"} if basis == "eig" else {}
                solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **kwargs)
                state_0, state_1 = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
                solver.step(state_0, state_1, model.control(), None, _DT)
                turn = abs(float(state_1.joint_qd.numpy()[2])) * _DT  # about x' this step [rad]
                if basis == "world":
                    test.assertGreater(turn, 0.4 * _BETA * dr / np.tan(psi))
                else:
                    test.assertLess(turn, 1.0e-2 * _BETA * dr)


def _flat_parallelogram_coupler_rate(device, closure, **solver_kwargs):
    """One step from rest of a nearly flat unit parallelogram four-bar; return the coupler's angular speed [rad/s]
    and the number of the closure's point rows that are live.

    A base fixed to the world and turned 0.7 rad about (1, 1, 1) carries a 1 m crank and a 1 m rocker on hinges 1 m
    apart, both at 0.001 rad from the base line, and a 1 m coupler hinged on the crank and closed to the rocker's tip
    by ``closure`` (``"ball"`` or ``"revolute"``), whose child anchor sits 1e-4 m off along the plane normal. The
    closure's point rows then have singular values of about 2.449, 7.07e-4 and 0 (the plane normal). No gravity, and
    the anchors meet in plane, so nothing should move the coupler.
    """
    crank_angle, offset = 1.0e-3, 1.0e-4
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    inertia = wp.mat33(np.diag([0.01, 0.09, 0.09]))
    z_axis = wp.vec3(0.0, 0.0, 1.0)
    turn = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 1.0)), 0.7)
    base = b.add_link(mass=1.0, inertia=inertia)
    crank = b.add_link(mass=1.0, inertia=inertia)
    coupler = b.add_link(mass=1.0, inertia=inertia)
    rocker = b.add_link(mass=1.0, inertia=inertia)
    tip = wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity())
    joints = [
        b.add_joint_fixed(-1, base, parent_xform=wp.transform(wp.vec3(0.0), turn)),
        b.add_joint_revolute(base, crank, axis=z_axis),
        b.add_joint_revolute(crank, coupler, axis=z_axis, parent_xform=tip),
        b.add_joint_revolute(base, rocker, axis=z_axis, parent_xform=tip),
    ]
    b.add_articulation(joints)
    x_c = wp.transform(wp.vec3(1.0, 0.0, offset), wp.quat_identity())
    if closure == "ball":
        b.add_joint_ball(coupler, rocker, parent_xform=tip, child_xform=x_c)
    else:
        b.add_joint_revolute(coupler, rocker, axis=z_axis, parent_xform=tip, child_xform=x_c)
    b.joint_q[0:3] = [crank_angle, -crank_angle, crank_angle]
    model = b.finalize(device=device)
    solver = SolverSteel(model, iterations=32, baumgarte=_BETA, **solver_kwargs)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    solver.step(state_0, state_1, model.control(), None, _DT)
    live = int((solver._connect_row_inv_norm.numpy()[0, :3] > 0.0).sum())
    return float(np.linalg.norm(state_1.body_qd.numpy()[coupler, 3:])), live


def test_flat_parallelogram_closure_keeps_its_weak_live_row(test, device):
    """A weak live closure row is kept and the null row next to it dropped, in a rotated, nearly flat four-bar.

    The closure's point rows (see :func:`_flat_parallelogram_coupler_rate`) have a live direction at about 3e-4 of
    the largest and a null one. A float32 Gram matrix rounds at about 1e-7 of its largest eigenvalue, more than the
    weak direction's 5e-7, so its eigenbasis mixes the two: the null row comes out at about 1.2e-5 of the largest,
    above the 1e-5 relative floor, and is normalized into a third live row carrying the out-of-plane offset. That
    turned the coupler at 0.1 to 0.7 rad/s, depending on the closure path and the build's rounding. A Jacobi rotation
    of the two smaller rows, from their sums once turned into the eigenbasis, puts the null row near float32 rounding
    of the largest, where it is inert.
    """
    for closure in ("ball", "revolute"):
        with test.subTest(closure=closure):
            rate, live = _flat_parallelogram_coupler_rate(device, closure, closure_row_basis="eig")
            test.assertLess(rate, 1.0e-2)
            test.assertEqual(live, 2)


def test_weak_closure_row_next_to_a_kinematic_column_stays_live(test, device):
    """A weak live closure row stays live when a large kinematic column lies along the weak row next to it.

    Four hinges carry a world BALL closure's anchor; in the closure's frame their columns at the anchor are 100 x
    (responding), 0.01 y (responding), 0.003 z (responding) and 100 y (the first hinge, on a kinematic body). All three
    point rows are live: the responding parts are 100, 0.01 and 0.003. Both weak rows sit below float32 rounding of the
    Gram matrix, so its eigenbasis mixes them and the second rotation separates them, which moves the kinematic
    column's large share from both turned rows into the y row. Rotating sums that hold that share, rather than summing
    the final rows, cancelled the z row's 1e-5 squared norm under the absolute 1e-8 floor in some orientations.
    """
    origins = [np.array(v) for v in ((-100.0, 0.0, 0.0), (0.0, 0.0, -100.0), (-0.01, 0.0, 0.0), (0.0, -0.003, 0.0))]
    axes = [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]
    anchor = wp.vec3(0.3, -0.2, 1.0)
    turns = (
        ((0.48, -0.24, 0.96), 1.02),
        ((0.02, 1.55, 0.55), 1.08),
        ((-0.24, 1.0, -0.89), 2.05),
        ((-2.83, 1.02, -0.96), 2.52),
        ((0.23, -2.49, 0.69), 0.7),
        ((-2.03, -0.91, 0.71), 2.9),
        ((1.59, -1.19, 0.35), 0.8),
    )
    for turn_axis, turn_angle in turns:
        with test.subTest(turn_axis=turn_axis, turn_angle=turn_angle):
            b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            turn = wp.quat_from_axis_angle(wp.normalize(wp.vec3(*turn_axis)), turn_angle)
            links = [b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1), is_kinematic=i == 0) for i in range(4)]
            joints = [
                b.add_joint_revolute(
                    -1,
                    links[0],
                    axis=wp.vec3(*axes[0]),
                    parent_xform=wp.transform(wp.quat_rotate(turn, wp.vec3(*origins[0])) + anchor, turn),
                )
            ]
            for i in range(1, 4):
                joints.append(
                    b.add_joint_revolute(
                        links[i - 1],
                        links[i],
                        axis=wp.vec3(*axes[i]),
                        parent_xform=wp.transform(wp.vec3(*(origins[i] - origins[i - 1])), wp.quat_identity()),
                    )
                )
            b.add_articulation(joints)
            b.add_joint_ball(
                -1,
                links[3],
                parent_xform=wp.transform(anchor, wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(-origins[3])), wp.quat_identity()),
            )
            model = b.finalize(device=device)
            solver = SolverSteel(model, iterations=8, baumgarte=_BETA, closure_row_basis="eig")
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            solver.step(state_0, state_1, model.control(), None, _DT)
            test.assertEqual(int((solver._connect_row_inv_norm.numpy()[0, :3] > 0.0).sum()), 3)


def test_closure_row_below_the_relative_floor_is_inert(test, device):
    """An eigenbasis row above the absolute floor but below ``CONNECT_ROW_REL_TOL`` of its group's largest is inert.

    Point rows, FIXED rotation rows and REVOLUTE hinge rows of norms 100 and 5e-4 along rotated directions: the weak
    row is above the absolute ``1e-4`` floor and below the relative ``1e-5``, so only the relative floor drops it. With
    every row live, each unnormalized row is its stored direction applied to the input rows, to within 5% of its norm,
    so a stored direction matches the row the kernel wrote.
    """
    rng = np.random.default_rng(7)
    u, v, w = (np.linalg.qr(rng.standard_normal((3, 3)))[0] for _ in range(3))
    turn = np.array([[np.cos(0.4), -np.sin(0.4)], [np.sin(0.4), np.cos(0.4)]])
    # Input directions: point and FIXED rotation rows along the world axes, hinge rows along two normals of a turned
    # hinge.
    world_dirs = np.zeros((CONNECT_MAX_ROWS, 3))
    world_dirs[:6] = np.vstack((np.eye(3), np.eye(3)))
    hinge_dirs = world_dirs.copy()
    hinge_dirs[3:5] = u.T[:2]
    cases = {
        "ball": (u @ np.diag([100.0, 1.0, 5.0e-4]) @ v.T, 3, [2], world_dirs),
        "revolute": (np.vstack((u @ v.T, turn @ np.diag([100.0, 5.0e-4]) @ v.T[:2])), 5, [4], hinge_dirs),
        "fixed": (np.vstack((u @ v.T, w @ np.diag([100.0, 1.0, 5.0e-4]) @ v.T)), 6, [5], world_dirs),
    }

    def ints(values):
        return wp.array(values, dtype=int, device=device)

    for name, (rows_J, rows, weak, dirs_in) in cases.items():
        # Launched with the solver's floor the weak row is inert; without a relative floor it stays live.
        for rel_tol, weak_live in ((CONNECT_ROW_REL_TOL, False), (0.0, True)):
            with test.subTest(closure=name, rel_tol=rel_tol):
                J = wp.array(rows_J[None].astype(np.float32), dtype=float, device=device)
                inv_norm = wp.zeros((1, CONNECT_MAX_ROWS), dtype=float, device=device)
                dirs = wp.array(dirs_in[None].astype(np.float32), dtype=wp.vec3, device=device)
                wp.launch(
                    rebasis_connect_rows_for_size,
                    dim=1,
                    # One closure of one articulation over three responding DOFs: dof start, world, group
                    # (both ways), support offset, length and DOFs, midpoint, kinematic mask, slot, articulation.
                    inputs=[
                        ints([0]),
                        ints([0]),
                        ints([0]),
                        ints([0]),
                        ints([0]),
                        ints([3]),
                        ints([0, 2, 4]),
                        ints([0]),
                        ints([0, 0, 0]),
                        ints([0]),
                        ints([0]),
                        ints([rows]),
                        rel_tol,
                    ],
                    outputs=[
                        J,
                        wp.zeros((1, rows), dtype=float, device=device),
                        wp.zeros((1, rows), dtype=float, device=device),
                        inv_norm,
                        dirs,
                    ],
                    device=device,
                )
                live = inv_norm.numpy()[0, :rows] > 0.0
                test.assertEqual(live[weak].tolist(), [weak_live])
                test.assertEqual(int(live.sum()), rows - (not weak_live))
                np.testing.assert_allclose(np.linalg.norm(J.numpy()[0][live], axis=1), 1.0, rtol=1.0e-4)
                test.assertFalse(np.any(J.numpy()[0][~live]))
                if weak_live:
                    unnormalized = J.numpy()[0].astype(np.float64) / inv_norm.numpy()[0, :rows, None]
                    dirs_out = dirs.numpy()[0, :rows].astype(np.float64)
                    for group in ((0, 3), (3, rows)):
                        rows_in = slice(*group)
                        # Each row is its stored direction applied to the input rows, to a tolerance of its own norm,
                        # so a reversed direction fails even on the weak row.
                        expected = dirs_out[rows_in] @ (dirs_in[rows_in].T @ rows_J[rows_in])
                        error = np.linalg.norm(unnormalized[rows_in] - expected, axis=1)
                        test.assertTrue(np.all(error <= 0.05 * np.linalg.norm(expected, axis=1)), error)


def test_closure_row_basis_rejects_unknown_values(test, device):
    """Construction rejects a closure row basis other than "eig" and "world"."""
    model = _build_four_bar().finalize(device=device)
    test.assertEqual(SolverSteel(model).closure_row_basis, "world")
    for value in ("auto", "hinge"):
        with test.assertRaisesRegex(ValueError, "closure_row_basis"):
            SolverSteel(model, closure_row_basis=value)


def _first_step_closure_gaps(model, joint_q=None):
    """Step once; return each closure's three point-row gaps [m] (zero for an inert row) and their ``inv_norm``.

    A closure whose largest normalized error exceeds ``CONNECT_PHI_MAX`` returns its saturated gaps.
    """
    return _first_step_closure_rows(model, joint_q)[:2]


def _first_step_closure_rows(model, joint_q=None):
    """Step once; return :func:`_first_step_closure_gaps` and each closure's three normalized point rows of ``J``."""
    solver = SolverSteel(model, iterations=1)
    state, out = model.state(), model.state()
    if joint_q is not None:
        state.joint_q.assign(np.asarray(joint_q, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.step(state, out, model.control(), None, 1.0 / 240.0)
    slots, worlds = solver._connect_slot.numpy(), solver._connect_world.numpy()
    inv_norm = solver._connect_row_inv_norm.numpy()[:, :3]
    phi = np.stack([solver._phi.numpy()[worlds[k], slots[k] : slots[k] + 3] for k in range(len(slots))])
    gaps = np.divide(phi, inv_norm, out=np.zeros_like(phi), where=inv_norm > 0.0)
    group_idx = solver._art_group_idx.numpy()
    rows = []
    for k, art in enumerate(solver._connect_art.numpy()):
        size = next(size for size, arts in solver._group_to_art.items() if art in arts.numpy())
        rows.append(solver._J_by_size[size].numpy()[group_idx[art], slots[k] : slots[k] + 3, :size])
    return gaps, inv_norm, np.stack(rows)


def test_closure_rows_keep_sub_ulp_offsets_far_from_the_origin(test, device):
    """Closure rows keep offsets below float32 spacing at the articulation's world position.

    Each mechanism is built at the origin and far out, where its small offset is below the float32 spacing of the
    world position, and its closure anchors coincide, so every row must report zero gap, and a row that cannot move
    the anchors must be inert, in both placements:

    - a PRISMATIC root to the world translated by ``q = 1e-5`` m at x = 256 m: the root's reference point rounds
      ``256 + q``, which the rows must keep;
    - two root hinges under a link without a joint at x = 4096 m, the second 0.2 mm along x: composing that offset
      with the link's world position rounds it away;
    - a hinge 0.2 mm from a fixed root at x = 4096 m with the closure's child anchor on its axis: the hinge's motion
      subspace sits at the rounded world position, so the rows take its pivot from the relative poses;
    - a FREE child 2**-13 m from a fixed root at x = 4096 m, closed at its COM: its rotation columns must turn the
      anchor about the COM from the relative poses, so the rows match the origin placement;
    - a kinematic parent of another articulation, both roots PRISMATIC at x = 4096 m translated by 2**-13 m: the
      parent's anchor takes its own articulation's relative pose.

    Every mechanism's point rows must also match between the two placements.
    """
    inertia = wp.mat33(np.eye(3) * 0.01)

    def prismatic_root(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = builder.add_link(mass=1.0, inertia=inertia)
        link = builder.add_link(mass=1.0, inertia=inertia)
        joints = [
            builder.add_joint_prismatic(
                -1, root, axis=(1.0, 0.0, 0.0), parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())
            ),
            builder.add_joint_fixed(root, link),
        ]
        builder.add_articulation(joints)
        builder.add_joint_ball(
            -1,
            link,
            parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform((-1.0e-5, 0.0, 0.0), wp.quat_identity()),
        )
        return builder.finalize(device=device), [1.0e-5]

    def roots_under_a_jointless_link(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        carrier = builder.add_link(mass=0.0, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
        joints, links = [], []
        for offset in (0.0, 2.0e-4):
            links.append(builder.add_link(mass=1.0, inertia=inertia))
            joints.append(
                builder.add_joint_revolute(
                    carrier,
                    links[-1],
                    axis=(0.0, 1.0, 0.0),
                    parent_xform=wp.transform((offset, 0.0, 0.0), wp.quat_identity()),
                )
            )
        builder.add_articulation(joints)
        builder.add_joint_ball(
            links[0],
            links[1],
            parent_xform=wp.transform((2.0e-4, 0.0, 0.1), wp.quat_identity()),
            child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
        )
        return builder.finalize(device=device), None

    def anchor_on_a_hinge_axis(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = builder.add_link(mass=1.0, inertia=inertia)
        link = builder.add_link(mass=1.0, inertia=inertia)
        joints = [
            builder.add_joint_fixed(-1, root, parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())),
            builder.add_joint_revolute(
                root, link, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform((2.0e-4, 0.0, 0.0), wp.quat_identity())
            ),
        ]
        builder.add_articulation(joints)
        # The world anchor sits 1 mm off the hinge axis along y, which turning the hinge cannot close.
        builder.add_joint_ball(-1, link, parent_xform=wp.transform((x + 2.0e-4, 1.0e-3, 0.0), wp.quat_identity()))
        return builder.finalize(device=device), None

    def closure_at_a_free_child_com(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = builder.add_link(mass=1.0, inertia=inertia)
        child = builder.add_link(mass=1.0, inertia=inertia)
        offset = wp.transform((2.0**-13, 0.0, 0.0), wp.quat_identity())
        joints = [
            builder.add_joint_fixed(-1, root, parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())),
            builder.add_joint_free(child, parent=root, parent_xform=offset),
        ]
        builder.add_articulation(joints)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
            builder.add_joint_ball(root, child, parent_xform=offset)
        return builder.finalize(device=device), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    def kinematic_parent_of_another_articulation(x):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        bodies = []
        for kinematic in (True, False):
            bodies.append(builder.add_link(mass=1.0, inertia=inertia, is_kinematic=kinematic))
            joint = builder.add_joint_prismatic(
                -1, bodies[-1], axis=(1.0, 0.0, 0.0), parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())
            )
            builder.add_articulation([joint])
        builder.add_joint_ball(bodies[0], bodies[1])
        return builder.finalize(device=device), [2.0**-13, 2.0**-13]

    for name, build, far in (
        ("prismatic root", prismatic_root, 256.0),
        ("roots under a jointless link", roots_under_a_jointless_link, 4096.0),
        ("anchor on a hinge axis", anchor_on_a_hinge_axis, 4096.0),
        ("closure at a FREE child's COM", closure_at_a_free_child_com, 4096.0),
        ("kinematic parent of another articulation", kinematic_parent_of_another_articulation, 4096.0),
    ):
        active, rows = [], []
        for x in (0.0, far):
            gaps, inv_norm, J = _first_step_closure_rows(*build(x))
            active.append(inv_norm > 0.0)
            rows.append(J)
            with test.subTest(mechanism=name, x=x):
                if name == "anchor on a hinge axis":
                    np.testing.assert_array_equal(inv_norm, 0.0)
                else:
                    # The mechanism moves its anchors along x, so that row stays live.
                    test.assertTrue(np.all(inv_norm[:, 0] > 0.0))
                    np.testing.assert_allclose(gaps, 0.0, rtol=0.0, atol=1.0e-9)
        with test.subTest(mechanism=name):
            np.testing.assert_array_equal(active[1], active[0])
            np.testing.assert_allclose(rows[1], rows[0], rtol=0.0, atol=1.0e-6)


def test_closure_rows_follow_a_joint_listed_before_its_parent(test, device):
    """A joint listed before the joint that places its parent still gets its parent's root-relative pose.

    The leaf's prismatic joint comes before the fixed joint that places its parent 1 m along x, and a world closure
    holds the leaf where forward kinematics puts it, so the first step must see no gap and leave the leaf at rest.
    """
    inertia = wp.mat33(np.eye(3) * 0.01)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(mass=1.0, inertia=inertia)
    parent = builder.add_link(mass=1.0, inertia=inertia)
    leaf = builder.add_link(xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), mass=1.0, inertia=inertia)
    joints = [
        builder.add_joint_fixed(-1, root),
        builder.add_joint_prismatic(parent, leaf, axis=(1.0, 0.0, 0.0)),
        builder.add_joint_fixed(root, parent, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity())),
    ]
    builder.add_articulation(joints)
    builder.add_joint_ball(-1, leaf, parent_xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()))
    model = builder.finalize(device=device)
    gaps, inv_norm = _first_step_closure_gaps(model)
    test.assertTrue(np.all(inv_norm[:, 0] > 0.0))
    np.testing.assert_allclose(gaps, 0.0, rtol=0.0, atol=1.0e-6)
    solver = SolverSteel(model, iterations=16)
    state, out = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.step(state, out, model.control(), None, 1.0 / 240.0)
    np.testing.assert_allclose(out.joint_qd.numpy(), 0.0, atol=1.0e-5)


def test_closure_rows_follow_a_root_joint_listed_after_its_child(test, device):
    """An articulation whose first stored joint is not its root still composes its relative poses from the root.

    The stored order is B -> C (x-prismatic), world -> A at x, then A -> B 0.25 m along x; a ball closes B's anchor
    0.25 m along x to C's origin, where forward kinematics puts it. The rows must see no gap at the origin or at
    2**24 m.
    """
    inertia = wp.mat33(np.eye(3) * 0.01)
    offset = wp.transform((0.25, 0.0, 0.0), wp.quat_identity())
    for x in (0.0, 2.0**24):
        with test.subTest(x=x):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            a = builder.add_link(mass=1.0, inertia=inertia)
            b = builder.add_link(mass=1.0, inertia=inertia)
            c = builder.add_link(mass=1.0, inertia=inertia)
            joints = [
                builder.add_joint_prismatic(b, c, axis=(1.0, 0.0, 0.0), parent_xform=offset),
                builder.add_joint_fixed(-1, a, parent_xform=wp.transform((x, 0.0, 0.0), wp.quat_identity())),
                builder.add_joint_fixed(a, b, parent_xform=offset),
            ]
            builder.add_articulation(joints)
            # The closure intentionally parallels the prismatic joint.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=r".*another joint already connects these bodies")
                builder.add_joint_ball(b, c, parent_xform=offset)
            model = builder.finalize(device=device)
            gaps, inv_norm = _first_step_closure_gaps(model)
            test.assertTrue(np.all(inv_norm[:, 0] > 0.0))
            np.testing.assert_allclose(gaps, 0.0, rtol=0.0, atol=1.0e-6)


class TestSteelRevoluteLoop(unittest.TestCase):
    pass


for _name in (
    "test_revolute_loop_world_hinge_holds_its_axis",
    "test_revolute_loop_spatial_loop_stays_rigid",
    "test_revolute_loop_pre_eliminates_five_rows",
    "test_revolute_loop_axis_edit_applies_at_runtime",
    "test_revolute_loop_axis_edit_applies_between_replays",
    "test_revolute_loop_overflow_drops_all_five_rows",
    "test_revolute_loop_warns_about_ignored_limits_and_drives",
    "test_revolute_loop_warns_about_edits_it_ignores",
    "test_revolute_loop_dof_gets_no_drive_or_velocity_limit_rows",
    "test_revolute_loop_realigns_to_the_nearer_axis_direction",
    "test_revolute_loop_from_fixed_root_matches_world_parent",
    "test_closure_rows_are_translation_invariant",
    "test_world_parent_closure_rows_are_translation_invariant",
    "test_second_root_closure_rows_are_translation_invariant",
    "test_closure_rows_do_not_depend_on_the_launch_shape",
    "test_closure_rows_follow_a_joint_listed_before_its_parent",
    "test_closure_rows_follow_a_root_joint_listed_after_its_child",
    "test_closure_rows_keep_sub_ulp_offsets_far_from_the_origin",
):
    add_function_test(TestSteelRevoluteLoop, _name, globals()[_name], devices=get_cuda_test_devices())


class TestSteelClosureRowBasis(unittest.TestCase):
    pass


for _name in (
    "test_tilted_ball_closure_keeps_out_of_plane_error_out_of_plane",
    "test_tilted_weld_closure_keeps_out_of_plane_error_out_of_plane",
    "test_tumbling_revolute_closure_keeps_out_of_plane_error_out_of_plane",
    "test_revolute_closure_keeps_an_unreachable_hinge_error_out_of_its_live_hinge_row",
    "test_flat_parallelogram_closure_keeps_its_weak_live_row",
    "test_weak_closure_row_next_to_a_kinematic_column_stays_live",
    "test_closure_row_below_the_relative_floor_is_inert",
    "test_closure_row_basis_rejects_unknown_values",
):
    add_function_test(TestSteelClosureRowBasis, _name, globals()[_name], devices=get_test_devices())
add_function_test(
    TestSteelClosureRowBasis,
    "test_closure_rebasis_on_the_support_matches_the_full_walk",
    test_closure_rebasis_on_the_support_matches_the_full_walk,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
