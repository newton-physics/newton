# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material-sweep regressions independent of rigid-body convergence."""

import math
import sys
import unittest
from itertools import product

import numpy as np
import warp as wp

import newton
from newton._src.sim.tendon import TendonGuideType
from newton._src.solvers.tendon_kernels import TendonElasticity, _material_sweep_contact_error, solve_tendon_material
from newton.tests.test_tendon_capstan import build_explicit_inactive_dynamic_route, build_kinematic_rolling_transport
from newton.tests.unittest_utils import StdOutCapture, add_function_test, get_test_devices


def solve_material_case(
    device,
    tensions,
    ratios,
    rolling_left=None,
    rolling_right=None,
    sweeps=256,
    tol=1.0e-6,
    atol=1.0e-6,
    length_rates=None,
    solver_floor=0.01,
    segment_lengths=None,
    capture=True,
    start_extension=None,
    internal_anchor=None,
    tendon_material=None,
):
    """Check material projection and stored-force precision while holding geometry fixed."""
    count = len(tensions)
    length = (
        np.ones(count, dtype=np.float32) if segment_lengths is None else np.asarray(segment_lengths, dtype=np.float32)
    )
    rates = np.zeros(count, dtype=np.float32) if length_rates is None else np.asarray(length_rates, dtype=np.float32)
    initial = np.asarray(tensions, dtype=np.float32)
    law = TendonElasticity()
    if tendon_material is None:
        # Exercise the undamped inextensible path with a uniform solver floor.
        floor = solver_floor
        c, damping_coefficient = 0.0, 0.0
        compliance = np.full(count, floor, dtype=np.float32)
        coefficients = np.zeros(count, dtype=np.float32)
        rest = length - compliance * initial
    else:
        floor = 0.0
        c, damping_coefficient = tendon_material
        # Here tensions are initial signed elastic tensions; a negative value specifies slack.
        rest = length / (1.0 + c * initial)
        compliance = c * rest
        coefficients = damping_coefficient / rest
    law.compliance = wp.array([c], dtype=float, device=device)
    law.damping = wp.array([damping_coefficient], dtype=float, device=device)
    law.segment_tendon = wp.zeros(count, dtype=int, device=device)
    start = np.maximum(length - rest - rates / 60.0, 0.0)
    if tendon_material is not None:
        start /= rest
    active = wp.ones(count, dtype=int, device=device)
    length_gpu = wp.array(length, device=device)
    rest_gpu = wp.array(rest, device=device)
    stretch = wp.zeros(count, device=device)
    damping = wp.zeros(count, device=device)
    positions = np.concatenate(([0.0], np.cumsum(length)))
    points_l = wp.array([[x, 0, 0] for x in positions[:-1]], dtype=wp.vec3, device=device)
    points_r = wp.array([[x, 0, 0] for x in positions[1:]], dtype=wp.vec3, device=device)
    poses = wp.array([wp.transform_identity()] * (count + 1), dtype=wp.transform, device=device)
    guide_active = wp.ones(count + 1, dtype=bool, device=device)
    sweep_count = wp.zeros(1, dtype=int, device=device)
    # Identity poses and unit +x span directions make each length rate the
    # difference of adjacent x velocities.
    velocities = np.zeros((count + 1, 6), dtype=np.float32)
    velocities[1:, 0] = np.cumsum(rates)
    guide_types = [TendonGuideType.ANCHOR] + [TendonGuideType.ROLLER] * (count - 1) + [TendonGuideType.ANCHOR]
    if internal_anchor is not None:
        guide_types[internal_anchor] = TendonGuideType.ANCHOR
    inputs = [
        poses,
        wp.array(velocities, dtype=wp.spatial_vector, device=device),
        poses,
        wp.zeros(count + 1, dtype=wp.vec3, device=device),
        wp.array([0, count + 1], dtype=int, device=device),
        wp.array(np.arange(count + 1), dtype=int, device=device),
        wp.array(guide_types, dtype=int, device=device),
        wp.ones(count + 1, device=device),
        wp.zeros(count + 1, dtype=float, device=device),
        wp.zeros(count + 1, dtype=wp.vec3, device=device),
        wp.array([[0, 0, 1]] * (count + 1), dtype=wp.vec3, device=device),
        rest_gpu,
        wp.array(rest, device=device),
        wp.array(rest, device=device),
        stretch,
        wp.array(
            start if start_extension is None else np.asarray(start_extension, dtype=np.float32),
            device=device,
        ),
        wp.zeros(count, dtype=wp.vec2, device=device),
        damping,
        active,
        wp.array(np.arange(count), dtype=int, device=device),
        wp.array(np.arange(1, count + 1), dtype=int, device=device),
        wp.array(coefficients, device=device),
        guide_active,
        guide_active,
        points_l,
        points_r,
        length_gpu,
        points_l,
        points_r,
        wp.array(np.zeros(count) if rolling_left is None else rolling_left, dtype=float, device=device),
        wp.array(np.zeros(count) if rolling_right is None else rolling_right, dtype=float, device=device),
        wp.array([-1, *range(count - 1), -1], dtype=int, device=device),
        wp.array([-1, *range(1, count), -1], dtype=int, device=device),
        wp.array([1.0, *ratios, 1.0], dtype=float, device=device),
        sweep_count,
        0,
        1.0 / 60.0,
        1,
        1,
        1,
        sweeps,
        tol,
        atol,
        1,
        wp.zeros(count + 1, device=device),
        wp.full(1, wp.vec2i(0, -1), dtype=wp.vec2i, device=device),
    ]
    inputs.extend([law, floor, None])
    wp.launch(solve_tendon_material, dim=1, inputs=inputs, device=device)
    if capture and wp.get_device(device).is_cuda:
        eager_stretch, eager_rest = stretch.numpy(), rest_gpu.numpy()
        with wp.ScopedCapture(device=device) as capture:
            wp.launch(solve_tendon_material, dim=1, inputs=inputs, device=device)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(stretch.numpy(), eager_stretch)
        np.testing.assert_array_equal(rest_gpu.numpy(), eager_rest)
    stretch_np = stretch.numpy()
    if tendon_material is not None:
        compliance = tendon_material[0] * rest_gpu.numpy()
    result = np.maximum(stretch_np / compliance + damping.numpy(), 0.0)
    stored_rest = rest_gpu.numpy()
    stored_force = np.maximum((length - stored_rest) / compliance + damping.numpy(), 0.0)
    # Hold damping fixed to isolate elastic force error from float32 rest-length writeback.
    force_resolution = (np.abs(np.spacing(length)) + np.abs(np.spacing(stored_rest))) / compliance
    force_resolution += 2.0 * np.abs(np.spacing(result))
    np.testing.assert_array_less(np.abs(stored_force - result), force_resolution)
    return result, stored_rest, rest, int(sweep_count.numpy()[0])


def _sliding_tensions(scale, initial_rest, compliance, lengths=1.0):
    """Recover the capstan-bound tensions from conservation of total material."""
    scale = np.asarray(scale, dtype=np.float64)
    target = np.sum(initial_rest, dtype=np.float64)
    lo, hi = 0.0, 1.0
    while np.sum(lengths / (1.0 + compliance * scale * hi)) > target:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.sum(lengths / (1.0 + compliance * scale * mid)) > target:
            lo = mid
        else:
            hi = mid
    return scale * (0.5 * (lo + hi))


def test_rolling_material_exhaustion_diagnostic(test, device):
    """Report an exhausted wrap budget once, at the accepted pose, including graph replay."""
    for exhausted in (False, True):
        with test.subTest(exhausted=exhausted):
            capture = StdOutCapture()
            capture.begin()
            try:
                _run_material_exhaustion_cases(test, device, exhausted)
            finally:
                diagnostic = capture.end()
            # Windows cannot reliably capture native CPU/CUDA printf. Numerical
            # conservation and exhaustion assertions still run on every device.
            if sys.platform != "win32":
                expected = (8 if device.is_cuda else 4) if exhausted else 0
                test.assertEqual(diagnostic.count("ERROR: Tendon 0 material rest-length floor"), expected, diagnostic)
                test.assertNotIn("supported wrap range", diagnostic)


def _run_material_exhaustion_cases(test, device, exhausted):
    """Exercise changing wraps and dynamic activation with valid and exhausted budgets."""
    for dynamic in (False, True):
        with wp.ScopedDevice(device):
            if dynamic:
                model, candidate = build_explicit_inactive_dynamic_route(device, wrap_split_count=0)
                moved_body = int(model.tendon_guide_body.numpy()[candidate])
            else:
                model, _ = build_kinematic_rolling_transport(mu=0.2, wrap_split_count=0)
                moved_body = int(model.tendon_guide_body.numpy()[2])
        model.body_color_groups = [wp.array([i], dtype=int, device=device) for i in range(model.body_count)]
        model.tendon_compliance.fill_(0.1)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            solver = solver_type(model, iterations=4)
            state, output, control = model.state(), model.state(), model.control()
            solver.reset(state)
            solver.step(state, output, control, None, 1.0 / 60.0)
            state.assign(output)
            baseline = model.state()
            baseline.assign(state)
            initial_arc = float(0.0)
            if not dynamic:
                radial_l = solver.tendon_segment_attachment_r.numpy()[0]
                radial_r = solver.tendon_segment_attachment_l.numpy()[1]
                initial_arc = 0.1 * abs(math.atan2(np.cross(radial_l, radial_r)[2], np.dot(radial_l, radial_r)))
            graph = None
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state, output, control, None, 1.0 / 60.0)
                graph = capture.graph

            # The first trial needs material from the other span, but has enough
            # overall. The second exceeds the entire budget. The third releases
            # material from the arc. All three use supported positive wraps.
            cases = ((0.001, 0.02),) if exhausted else ((0.003, 0.02), (0.001, -0.02))
            if dynamic:
                cases = ((0.001 if exhausted else 1.0, 0.0),)
            for free_rest, angle in cases:
                for use_graph in (False, True) if graph is not None else (False,):
                    with test.subTest(solver=solver_type.__name__, dynamic=dynamic, rest=free_rest, graph=use_graph):
                        solver.reset(state, flags=0)
                        state.assign(baseline)
                        state.tendon_segment_material_length.assign(
                            [free_rest, 0.0] if dynamic else [free_rest / 2.0] * 2
                        )
                        poses = state.body_q.numpy()
                        poses[moved_body, :3] = (
                            (0.0, 0.0, 0.0) if dynamic else (0.4 * math.cos(angle), 0.4 * math.sin(angle), 0.0)
                        )
                        state.body_q.assign(poses)
                        if use_graph:
                            wp.capture_launch(graph)
                        else:
                            solver.step(state, output, control, None, 1.0 / 60.0)
                        if dynamic:
                            test.assertTrue(bool(output.tendon_guide_active.numpy()[candidate]))
                        arc = initial_arc + 0.1 * angle
                        if dynamic:
                            radial_l = solver.tendon_segment_attachment_r.numpy()[0]
                            radial_r = solver.tendon_segment_attachment_l.numpy()[1]
                            arc = 0.1 * abs(math.atan2(np.cross(radial_l, radial_r)[1], np.dot(radial_l, radial_r)))
                        total_material = float(output.tendon_segment_material_length.numpy().sum()) + arc
                        if exhausted:
                            test.assertGreater(total_material - (free_rest + initial_arc), 1.0e-4)
                            with test.assertRaisesRegex(RuntimeError, r"BOUND_INCOMPATIBLE.*tendon 0"):
                                solver.check_tendon_material(output)
                            solver.check_tendon_material(state)
                        else:
                            test.assertAlmostEqual(total_material, free_rest + initial_arc, delta=2.0e-7)
                            solver.check_tendon_material(output)
    wp.synchronize_device(device)


def test_provisional_wrap_exhaustion(test, device):
    """Verify that exhaustion at a trial pose leaves a feasible accepted pose valid."""
    with wp.ScopedDevice(device):
        model, _ = build_kinematic_rolling_transport(wrap_split_count=0)
    solver = newton.solvers.SolverXPBD(model)
    state, trial = model.state(), model.state()
    solver.tendon_segment_material_length.fill_(0.0005)
    solver._snapshot_tendon_step_state()
    solver._prepare_tendon_route(model)

    poses = trial.body_q.numpy()
    poses[model.tendon_guide_body.numpy()[2], :3] = (0.4 * math.cos(0.02), 0.4 * math.sin(0.02), 0.0)
    trial.body_q.assign(poses)
    for pose, accepted in ((trial, False), (state, True)):
        solver._update_tendon_attachments(model, pose.body_q, 1)
        solver._update_tendon_cone_rows(model, pose.body_q, accepted)
        solver._solve_tendon_material(
            pose.body_q, pose.body_qd, state.body_q, 1.0 / 60.0, damping_from_pose_delta=False, accepted_pose=accepted
        )
        if not accepted:
            # The trial winds 2 mm onto the roller, more than the 1 mm of free material.
            test.assertAlmostEqual(float(solver.tendon_segment_material_length.numpy()[1]), 1.0e-6, delta=5.0e-8)
    solver._save_tendon_history(state)
    test.assertAlmostEqual(float(state.tendon_segment_material_length.numpy().sum()), 0.001, delta=1.0e-7)
    solver.check_tendon_material(state)


def test_adaptive_sweeps_exhausted_span(test, device):
    """Accept a material-bound optimum, not an impossible capstan equality."""
    for reverse in (False, True):
        for capture in (False, True) if device.is_cuda else (False,):
            lengths, tensions = [1.0, 0.001], [5.0, 0.0]
            if reverse:
                lengths, tensions = lengths[::-1], tensions[::-1]
            with test.subTest(reverse=reverse, capture=capture):
                force, rest, initial, count = solve_material_case(
                    device, tensions, [2.0], segment_lengths=lengths, capture=capture
                )
                donor = 0 if reverse else 1
                receiver = 1 - donor
                expected_rest = initial.copy()
                expected_rest[receiver] += expected_rest[donor] - 1.0e-6
                expected_rest[donor] = 1.0e-6
                np.testing.assert_allclose(rest, expected_rest, atol=1.0e-7, rtol=0)
                test.assertGreater(force[receiver], 2.0 * force[donor])
                test.assertLessEqual(count, 2, "The donor bound already prevents any further transfer")
                full, full_rest, _, full_count = solve_material_case(
                    device, tensions, [2.0], segment_lengths=lengths, tol=0.0, atol=100.0
                )
                test.assertEqual(full_count, 256, "Zero relative tolerance disables early-out, including atol")
                np.testing.assert_array_equal(force, full)
                np.testing.assert_array_equal(rest, full_rest)


def test_adaptive_sweeps_replenished_donor(test, device):
    """Recheck a depleted middle span after its other neighbor replenishes it."""
    for reverse in (False, True):
        lengths, tensions, ratios = [1.0, 0.1, 1.0], [50.0, 0.0, -25.0], [1.2, 1.4]
        expected = 25.0 * np.array([1.68, 1.4, 1.0]) / 4.08
        if reverse:
            lengths, tensions, ratios, expected = lengths[::-1], tensions[::-1], ratios[::-1], expected[::-1]
        with test.subTest(reverse=reverse):
            force, rest, initial, count = solve_material_case(
                device, tensions, ratios, segment_lengths=lengths, tol=1.0e-6
            )
            test.assertGreater(count, 1)
            test.assertLess(count, 256)
            np.testing.assert_allclose(force, expected, atol=3.0e-5, rtol=0)
            np.testing.assert_allclose(rest.sum(), initial.sum(), atol=2.0e-7, rtol=0)
            test.assertGreater(rest[1], 1.0e-6)

    # Short segments of the same tendon are stiffer: a tiny transfer still changes their tension.
    for reverse in (False, True):
        order = slice(None, None, -1 if reverse else 1)
        lengths = np.array([0.001, 1.0, 0.001])
        force, rest, initial, count = solve_material_case(
            device,
            np.array([40.0, 19.99, 0.0])[order],
            [1.2, 1.2],
            segment_lengths=lengths,
            tendon_material=(1.0e-4, 0.0),
            tol=1.0e-4,
        )
        expected = _sliding_tensions(np.array([1.2, 1.0, 1.0 / 1.2])[order], initial, 1.0e-4, lengths)
        np.testing.assert_allclose(force, expected, atol=2e-3, rtol=1e-4)
        np.testing.assert_allclose(rest.sum(), initial.sum(), atol=2e-7, rtol=0)
        test.assertLess(count, 256)


def test_adaptive_sweeps_rest_floor_roundoff(test, device):
    """Accept depleted-span convergence without a false material-exhaustion error."""
    cases = [
        {
            "tensions": [15.58, 2.69, 10.72, 10.28, -0.266, 9.26, 7.70, 12.79],
            "ratios": [1.148, 1.483, 1.423, 1.240, 1.374, 1.373, 1.334],
            "segment_lengths": [1, 1, 1, 1, 0.002, 1, 1, 1],
            "solver_floor": 0.001,
            "rolling_left": [0, -0.00723, 0.01114, -0.01219, 0.02693, 0.02498, -0.00115, -0.01030],
            "rolling_right": [0.00723, -0.01114, 0.01219, -0.02693, -0.02498, 0.00115, 0.01030, 0],
        },
        {
            # Retain these float32-sensitive inputs: draining the 2 mm slack
            # span used to overshoot its floor enough to print an ERROR.
            "tensions": [14.751089715672919, 19.9, -0.00589664940819655, -0.9815034265618756, -3.573101602159288],
            "ratios": [1.4849929919374645, 1.9556574016447539, 1.4258567912671964, 1.3688375035007576],
            "segment_lengths": [1, 1, 0.002, 1, 1],
            "solver_floor": 0.01,
        },
    ]
    for case in cases:
        with test.subTest(spans=len(case["tensions"])):
            tension, rest, initial, count = solve_material_case(device, **case, tol=1.0e-3)
            reference, _, _, _ = solve_material_case(device, **case, tol=0.0, sweeps=4096, capture=False)
            test.assertLess(count, 256, "A depleted span must not force the full sweep budget")
            np.testing.assert_allclose(tension, reference, atol=1.0e-6, rtol=2.0e-3)
            np.testing.assert_allclose(rest.sum(), initial.sum(), atol=8.0e-7, rtol=0)
            donor = len(tension) // 2
            compliance = np.broadcast_to(np.float32(case["solver_floor"]), tension.shape)
            # Recover the unclamped rest from the reported stretch tension.
            # It must respect the floor before reconstruction clamps it.
            raw_rest = float(np.float32(0.002)) - float(tension[donor]) * float(compliance[donor])
            test.assertAlmostEqual(raw_rest, 1.0e-6, delta=8.0e-10)


def test_adaptive_sweeps_coincident_pinholes(test, device):
    """Certify shared spans after all coincident-pinhole rows have updated them."""
    # The zero-length span makes three cone rows share the next span. Checking
    # only the immediately preceding row can miss the last row's final residual.
    points = [(-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    friction = [0.0, 0.1, 0.2, 0.01, 0.0]
    rest = [0.91, 1.0e-6, 0.99, 0.91]
    rho = np.exp(0.01 * np.pi / 2.0)
    # The two slipping interfaces fix ratios to the middle taut segment.
    ratios = np.array([np.exp(0.2 * np.pi), 0.0, 1.0, rho])
    for reverse in (False, True):
        positions = points[::-1] if reverse else points
        coefficients = friction[::-1] if reverse else friction
        rest_lengths = rest[::-1] if reverse else rest
        builder = newton.ModelBuilder()
        guides = [newton.TendonGuide(body=-1, offset=positions[0])]
        for i in range(1, len(positions)):
            guides.append(
                newton.TendonGuide(
                    body=-1,
                    offset=positions[i],
                    guide_type=newton.TendonGuideType.ANCHOR if i == 4 else newton.TendonGuideType.PINHOLE,
                    mu=coefficients[i],
                    material_length=rest_lengths[i - 1],
                )
            )
        builder.add_tendon(guides, compliance=0.01)
        model = builder.finalize(device=device)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(reverse=reverse, solver=solver_type.__name__):
                solver = solver_type(model, iterations=1, tendon_settle_tol=1.0e-6)
                state, output, control = model.state(), model.state(), model.control()
                solver.step(state, output, control, None, 0.01)
                tension = solver.tendon_segment_material_tension.numpy()
                ordered = tension[::-1] if reverse else tension
                test.assertGreater(ordered[2], 0.0)
                np.testing.assert_allclose(ordered / ordered[2], ratios, atol=2e-5, rtol=0)
                test.assertAlmostEqual(output.tendon_segment_material_length.numpy().sum(), sum(rest), delta=1e-6)
                test.assertLess(int(solver.tendon_cone_sweep_count.numpy()[0]), 256)
                if device.is_cuda:
                    with wp.ScopedCapture(device=device) as captured:
                        solver.step(state, output, control, None, 0.01)
                    solver.tendon_segment_material_tension.zero_()
                    wp.capture_launch(captured.graph)
                    np.testing.assert_array_equal(solver.tendon_segment_material_tension.numpy(), tension)


def test_material_convergence_bound_directions(test, device):
    """An exhausted donor can stop transfer, but cannot prevent release from its bound."""
    rows = [
        [3.0, 1.0, 2.0, 0.1, 1.0, 0.0],  # upper bound, force drives into it
        [1.0, 3.0, 2.0, -0.1, 0.0, 1.0],  # lower bound, force drives into it
        [1.5, 1.0, 2.0, 0.1, 1.0, 0.0],  # upper bound must release
        [1.0, 1.5, 2.0, -0.1, 0.0, 1.0],  # lower bound must release
        [3.0, 1.0, 2.0, 0.0, 1.0, 0.0],  # no slip, upper bound
        [1.0, 3.0, 2.0, 0.0, 1.0, 0.0],  # no slip, can move away
        [3.0, 1.0, 2.0, 0.1, 1.0, 1.0],  # neighbor replenished donor
        [1.0, 3.0, 2.0, -0.1, 1.0, 1.0],
    ]
    errors = wp.empty(len(rows), dtype=float, device=device)
    wp.launch(
        _evaluate_contact_error,
        dim=len(rows),
        inputs=[wp.array(rows, dtype=float, device=device)],
        outputs=[errors],
        device=device,
    )
    np.testing.assert_allclose(errors.numpy(), [0.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 1.0], atol=1e-7, rtol=0)


def test_adaptive_sweeps_check_final_force_scale(test, device):
    """Resolve small final tensions after a much larger transient material load."""
    for reverse in (False, True):
        initial = [-40.0, 40.0, 0.03]
        ratios = [1.2, 1.4]
        if reverse:
            initial = initial[::-1]
            ratios = ratios[::-1]
        with test.subTest(reverse=reverse):
            tension, rest, initial_rest, count = solve_material_case(device, initial, ratios, tol=1.0e-3)
            full, _, _, _ = solve_material_case(device, initial, ratios, tol=0.0)
            for left, right, rho in zip(tension[:-1], tension[1:], ratios, strict=True):
                error = max(left - rho * right, right - rho * left, 0.0)
                test.assertLessEqual(error, 1.0e-6 + 1.0e-3 * max(left, right))
            np.testing.assert_allclose(tension, full, atol=3.0e-6, rtol=5.0e-3)
            np.testing.assert_allclose(rest.sum(), initial_rest.sum(), atol=3.0e-7, rtol=0)
            test.assertLess(count, 256)


def test_adaptive_sweeps_preserve_small_corrections(test, device):
    """Resolve small force corrections after transferring much more material."""
    for reverse in (False, True):
        initial = [-1.0e5, 1.0e5, 100.0]
        ratios = [1.2, 1.4]
        if reverse:
            initial = initial[::-1]
            ratios = ratios[::-1]
        with test.subTest(reverse=reverse):
            tension, rest, initial_rest, count = solve_material_case(
                device, initial, ratios, tol=1.0e-6, solver_floor=1.0e-8
            )
            for left, right, rho in zip(tension[:-1], tension[1:], ratios, strict=True):
                error = max(left - rho * right, right - rho * left, 0.0)
                test.assertLessEqual(error, 1.0e-6 + 1.0e-6 * max(left, right))
            test.assertLess(count, 256)
            np.testing.assert_allclose(rest.sum(), initial_rest.sum(), atol=3.0e-7, rtol=0)
            # Spending the full sweep budget cannot recover precision lost on writeback.
            _, full_rest, _, full_count = solve_material_case(
                device, initial, ratios, tol=0.0, solver_floor=1.0e-8, capture=False
            )
            test.assertEqual(full_count, 256)
            np.testing.assert_array_equal(rest, full_rest)


def test_adaptive_sweeps_stop_at_satisfied_projection(test, device):
    """Stop once the final friction law is satisfied, even after a large update."""
    for reverse in (False, True):
        initial = [30.0, 0.0] if not reverse else [0.0, 30.0]
        with test.subTest(reverse=reverse):
            tension, rest, initial_rest, count = solve_material_case(
                device, initial, [2.0], tol=1.0e-3, tendon_material=(0.01, 0.0)
            )
            expected = _sliding_tensions([1.0, 2.0] if reverse else [2.0, 1.0], initial_rest, 0.01)
            np.testing.assert_allclose(tension, expected, atol=1.0e-5, rtol=0)
            np.testing.assert_allclose(rest.sum(), initial_rest.sum(), atol=3.0e-7, rtol=0)
            test.assertEqual(count, 1, "A satisfied two-span projection needs no further sweep")


def test_adaptive_sweeps_absolute_tolerance(test, device):
    """Stop an unloading cable without chasing a shrinking relative force scale."""
    tension, rest, initial, count = solve_material_case(
        device, [-40.0, 40.0, -0.01], [1.2, 1.4], tol=1.0e-3, atol=1.0e-6
    )
    test.assertLessEqual(float(tension.max()), 2.0e-6)
    test.assertLess(count, 128)
    np.testing.assert_allclose(rest.sum(), initial.sum(), atol=3.0e-7, rtol=0)


@wp.kernel
def _evaluate_contact_error(values: wp.array2d[float], result: wp.array[float]):
    """Evaluate force residuals for independently specified contact states."""
    i = wp.tid()
    result[i] = _material_sweep_contact_error(
        values[i, 0], values[i, 1], values[i, 2], values[i, 3], values[i, 4] != 0.0, values[i, 5] != 0.0
    )


def test_material_convergence_requires_slip_boundary(test, device):
    """Reject excess net slip even when its tension lies inside the friction band."""
    rows = [
        [1.5, 1.0, 2.0, 0.0],
        [1.5, 1.0, 2.0, 0.1],
        [1.0, 1.5, 2.0, -0.1],
        [2.0, 1.0, 2.0, 0.1],
        [1.0, 2.0, 2.0, -0.1],
        [3.0, 1.0, 2.0, 0.0],
        [0.0, 0.0, 2.0, 0.1],
    ]
    rows = [[*row, 1.0, 1.0] for row in rows]
    errors = wp.empty(len(rows), dtype=float, device=device)
    wp.launch(
        _evaluate_contact_error,
        dim=len(rows),
        inputs=[wp.array(rows, dtype=float, device=device)],
        outputs=[errors],
        device=device,
    )
    np.testing.assert_allclose(errors.numpy(), [0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0], atol=1e-7, rtol=0)


def test_material_sweep_tolerances_are_validated(test, device):
    """Reject invalid sweep controls consistently in both solvers."""
    model = newton.ModelBuilder().finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for name in ("tendon_settle_tol", "tendon_settle_atol"):
            for value in (-1.0, float("nan"), float("inf")):
                with test.subTest(solver=solver_type.__name__, parameter=name, value=value):
                    with test.assertRaisesRegex(ValueError, name):
                        solver_type(model, **{name: value})
        test.assertEqual(solver_type(model, tendon_max_sweeps=4096).tendon_max_sweeps, 4096)
        solver = solver_type(model)
        test.assertIsNone(solver.tendon_max_sweeps)
        solver.tendon_max_sweeps = solver.tendon_max_sweeps
        test.assertIsNone(solver._tendon_sweep_limit)
        for value in (0, -1, 1.5, 2**31):
            with test.subTest(solver=solver_type.__name__, budget=value):
                with test.assertRaisesRegex(ValueError, "tendon_max_sweeps"):
                    solver_type(model, tendon_max_sweeps=value)


def test_solver_entry_points_honor_sweep_budget(test, device):
    """Execute the requested budget through both solvers, including CUDA graph replay."""
    builder = newton.ModelBuilder()
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-1.0, 0.0, 0.0)),
            newton.TendonGuide(body=-1, guide_type=newton.TendonGuideType.PINHOLE),
            newton.TendonGuide(body=-1, offset=(0.0, 1.0, 0.0)),
        ],
        compliance=0.01,
    )
    model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=1, tendon_max_sweeps=512, tendon_settle_tol=0.0)
            state, output, control = model.state(), model.state(), model.control()
            solver.step(state, output, control, None, 0.01)
            np.testing.assert_array_equal(solver.tendon_cone_sweep_count.numpy(), [512])
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as captured:
                    solver.step(state, output, control, None, 0.01)
                wp.capture_launch(captured.graph)
                np.testing.assert_array_equal(solver.tendon_cone_sweep_count.numpy(), [512])


def test_adaptive_sweeps_honor_large_budget(test, device):
    """Resolve a finite-friction chain beyond the former 256-sweep cap."""
    span_count, rho = 32, 1.01
    tension, rest, initial_rest, count = solve_material_case(
        device,
        [10.0] + [0.0] * (span_count - 1),
        [rho] * (span_count - 1),
        sweeps=4096,
        tendon_material=(0.01, 0.0),
        tol=1.0e-5,
        atol=1.0e-7,
    )
    scale = np.power(rho, -np.arange(span_count))
    expected = _sliding_tensions(scale, initial_rest, 0.01)
    test.assertGreater(count, 256)
    test.assertLess(count, 4096)
    np.testing.assert_allclose(tension, expected, atol=2.0e-4, rtol=0.0)
    np.testing.assert_allclose(rest.sum(), initial_rest.sum(), atol=4.0e-6, rtol=0.0)
    _, _, _, count = solve_material_case(device, [1.0, 1.0], [rho], sweeps=512, tol=0.0)
    test.assertEqual(count, 512, "Disabling early-out must execute the requested budget")


def test_net_slip_reaches_capstan_boundary(test, device):
    """Neighbor updates must retract excess slip instead of stopping inside the cone."""
    rho = np.array([1.4, 1.0004])
    for reverse in (False, True):
        ratios = rho[::-1] if reverse else rho
        for tol in (0.0, 1.0e-6):
            with test.subTest(reverse=reverse, tol=tol):
                tension, rest, initial, _ = solve_material_case(
                    device, [9, 1, 9], ratios, tol=tol, tendon_material=(0.01, 0.0)
                )
                # Both end spans feed the middle. Thus both contacts must finish
                # on their slipping boundaries, not merely somewhere in the cone.
                expected = _sliding_tensions([ratios[0], 1.0, ratios[1]], initial, 0.01)
                np.testing.assert_allclose(tension, expected, atol=3.0e-5, rtol=1.0e-5)
                np.testing.assert_allclose(rest.sum(), initial.sum(), atol=3.0e-7, rtol=0)


def test_rolling_trial_precedes_friction_projection(test, device):
    """A sticking roller must preserve each endpoint's full material displacement."""
    for reverse in (False, True):
        left = [0.0, 0.002] if not reverse else [0.0, 0.0]
        right = [0.0, 0.0] if not reverse else [0.002, 0.0]
        for sweeps in (1, 4, 256):
            with test.subTest(reverse=reverse, sweeps=sweeps):
                tension, rest, initial, _ = solve_material_case(
                    device, [4, 4], [2], left, right, sweeps=sweeps, tol=0.0, tendon_material=(0.01, 0.0)
                )
                expected_rest = initial + np.array([right[0], left[1]])
                expected_tension = (1.0 - expected_rest) / (0.01 * expected_rest)
                np.testing.assert_allclose(rest, expected_rest, atol=1.0e-7, rtol=0)
                np.testing.assert_allclose(tension, expected_tension, atol=1.0e-5, rtol=0)


def test_damped_net_slip(test, device):
    """Project net slip using total tension, including the damping term."""
    rho = np.array([1.4, 1.0004])
    undamped, _, _, _ = solve_material_case(device, [9, 1, 9], rho, tendon_material=(0.01, 0.0))
    for speeds in (np.array([-0.5, 0.2, -0.3]), np.array([0.5, -0.2, 0.3])):
        with test.subTest(speeds=speeds):
            tension, rest, initial, _ = solve_material_case(
                device, [9, 1, 9], rho, length_rates=speeds, tendon_material=(0.01, 1.0)
            )
            np.testing.assert_allclose(tension[[0, 2]], rho * tension[1], atol=2e-5)
            test.assertGreater(np.max(np.abs(tension - undamped)), 0.01)
            test.assertTrue(np.all(rest[[0, 2]] > initial[[0, 2]]))
            np.testing.assert_allclose(rest.sum(), initial.sum(), atol=3e-7, rtol=0)


def test_pull_through_segment_damping(test, device):
    """An end pull can stretch a damped neighbor through a guide with or without friction."""
    dt = 1.0 / 60.0
    for reverse in (False, True):
        order = slice(None, None, -1 if reverse else 1)
        # Equal material lengths and preload; one endpoint moves one timestep at 1 m/s.
        length = np.array([1.05, 1.05 + dt])
        tension, rest, initial, _ = solve_material_case(
            device,
            (100 * (length - 1))[order],
            [1.0],
            segment_lengths=length[order],
            length_rates=[0.0, 1.0][order],
            start_extension=[0.05, 0.05],
            tendon_material=(0.01, 1.0),
        )
        # Equal tension means equal strain; each segment gains half the stroke.
        np.testing.assert_allclose(tension, 5.0 + 50.0 * dt + 0.5, atol=2e-5)
        np.testing.assert_allclose(tension - 100 * (length[order] / rest - 1), 0.5, atol=2e-5)
        test.assertAlmostEqual(float(rest.sum()), float(initial.sum()), places=6)


def test_internal_anchor_isolates_damping(test, device):
    """Pulling beyond an anchor cannot damp static material rebalancing on the other side."""
    for speed in (-1.0, 1.0):
        for reverse in (False, True):
            order = slice(None, None, -1 if reverse else 1)
            tension, rest, initial, _ = solve_material_case(
                device,
                [1, 5, 5 + speed][order],
                [1, 1],
                length_rates=[0, 0, speed][order],
                internal_anchor=1 if reverse else 2,
                tendon_material=(0.01, 1.0),
            )
            shared = 100.0 * (2.0 / initial[order][:2].astype(float).sum() - 1.0)
            np.testing.assert_allclose(tension[order][:2], shared, atol=2.0e-5)
            np.testing.assert_allclose(rest[order][:2].sum(), initial[order][:2].sum(), atol=2.0e-7)


def test_slack_takeup_at_guide(test, device):
    """Redistribution must use the taut part of the stroke at the final material split."""
    # At the final split, 1% left strain gives 1 N elastic + 0.6 N viscous;
    # 2.4% right strain gives 2.4 N. The sliding guide has a 1.5:1 ratio.
    final_rest = 1.0 / (1.0 + np.array([0.01, 0.024]))
    initial_rest = final_rest + np.array([0.015, -0.015])
    initial_elastic = (1.0 / initial_rest - 1.0) / 0.01
    for order in (slice(None), slice(None, None, -1)):
        tension, rest, _, _ = solve_material_case(
            device, initial_elastic[order], [1.5], length_rates=[1.0, 0.0][order], tendon_material=(0.01, 1.0)
        )
        np.testing.assert_allclose(tension[order], [1.6, 2.4], atol=3.0e-5, rtol=0)
        np.testing.assert_allclose(rest[order], final_rest, atol=2.0e-7, rtol=0)

    # The pair translates through the guide without stretching either segment.
    tension, rest, initial, _ = solve_material_case(
        device, [1.0, 1.0], [1.0], length_rates=[1.0, -1.0], start_extension=[0.01, 0.01], tendon_material=(0.01, 1.0)
    )
    np.testing.assert_allclose(tension, 1.0, atol=1.0e-5)
    np.testing.assert_allclose(rest, initial, atol=1.0e-7, rtol=0)

    # Unequal opening speeds cannot drive a transfer when both segments remain slack.
    tension, rest, initial, _ = solve_material_case(
        device, [-1.5, -2.0], [1.0], length_rates=[2.0, 0.0], tendon_material=(0.01, 1.0)
    )
    np.testing.assert_array_equal(tension, 0.0)
    np.testing.assert_array_equal(rest, initial)


def test_slack_span_and_sticking_contact(test, device):
    """Preserve slack material and sticking contacts while taking up slack before tension."""
    for initial, rho, expected in (
        ([-4, 0, 9], [1, 1], [5 / 3] * 3),
        ([-4, -2, -1], [1.2, 1.5], [0, 0, 0]),
        ([3, 4, 3], [1.5, 1.5], [3, 4, 3]),
    ):
        tension, rest, old_rest, _ = solve_material_case(device, initial, rho)
        np.testing.assert_allclose(tension, expected, atol=2.0e-5, rtol=0)
        np.testing.assert_allclose(rest.sum(), old_rest.sum(), atol=3.0e-7, rtol=0)
        if min(initial) >= 0 or max(initial) <= 0:
            np.testing.assert_allclose(rest, old_rest, atol=1.0e-7, rtol=0)


def test_rolling_grip_requires_tension(test, device):
    """Grip a loaded cable, but cancel rolling transport without tension or friction."""
    for initial, rho, grip in (([4, 4], 2.0, True), ([0, 0], 2.0, False), ([4, 4], 1.0, False)):
        with test.subTest(initial=initial, rho=rho):
            tension, rest, before, _ = solve_material_case(
                device, initial, [rho], rolling_left=[0, 0.002], rolling_right=[-0.002, 0], tendon_material=(0.01, 0.0)
            )
            transport = np.array([-0.002, 0.002]) if grip else np.zeros(2)
            np.testing.assert_allclose(rest, before + transport, atol=1.0e-7, rtol=0)
            np.testing.assert_allclose(tension, (1.0 - before - transport) / (0.01 * rest), atol=2.0e-5, rtol=0)


def test_rolling_trial_respects_rest_floor(test, device):
    """Project an exhausted no-slip trial as a pair without creating material."""
    tension, rest, before, _ = solve_material_case(
        device, [5.0e7, 3], [1.0e8], rolling_left=[0, 0.01], rolling_right=[-0.01, 0], tendon_material=(0.01, 0.0)
    )
    test.assertTrue(np.isfinite(tension).all())
    np.testing.assert_allclose(rest[0], 1.0e-6, atol=3.0e-8, rtol=0)
    np.testing.assert_allclose(rest.astype(float).sum(), before.astype(float).sum(), atol=1.0e-7, rtol=0)


class TestTendonMaterialSweeps(unittest.TestCase):
    pass


devices = get_test_devices()


def test_short_segments_transmit_slip(test, device):
    """A chain of short loaded segments must balance friction within the default sweep budget."""
    lengths = np.array([0.15, *([0.0026] * 6), 0.15])
    c, ratio = 0.001, 1.05
    target = 12.0 * ratio ** np.arange(len(lengths))
    initial = lengths / (1.0 + c * target)
    initial[0] += 0.005
    initial[-1] -= 0.005
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for reverse in (False, True):
        builder.begin_world()
        route = [newton.TendonGuide(body=-1)]
        point = np.zeros(3)
        order = slice(None, None, -1 if reverse else 1)
        for i, (length, rest) in enumerate(zip(lengths[order], initial[order], strict=True)):
            point[i % 2] += length
            kind = newton.TendonGuideType.ANCHOR if i == len(lengths) - 1 else newton.TendonGuideType.PINHOLE
            route.append(
                newton.TendonGuide(
                    body=-1, guide_type=kind, offset=tuple(point), material_length=rest, mu=np.log(ratio) / (np.pi / 2)
                )
            )
        builder.add_tendon(route, compliance=c)
        builder.end_world()
    model = builder.finalize(device=device)
    for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=solver_type.__name__):
            solver = solver_type(model, iterations=1, tendon_settle_tol=1.0e-5)
            solver.step(model.state(), model.state(), model.control(), None, 0.01)
            tensions = solver.tendon_segment_material_tension.numpy().reshape(2, -1)
            np.testing.assert_allclose(tensions, [target, target[::-1]], rtol=1.0e-4, atol=2.0e-4)
            total = solver.tendon_segment_material_length.numpy().reshape(2, -1).sum(axis=1)
            np.testing.assert_allclose(total, initial.sum(), rtol=0.0, atol=1.0e-7)
            test.assertTrue(np.all(solver.tendon_cone_sweep_count.numpy() < solver._tendon_sweep_budget))


add_function_test(
    TestTendonMaterialSweeps, "test_short_segments_transmit_slip", test_short_segments_transmit_slip, devices=devices
)


def test_tendon_axial_rigidity(test, device):
    """Recover the analytical rest split and capstan tensions after material moves."""
    with wp.ScopedDevice(device):
        # Prescribe the equilibrium, then shift material across the pinhole so it must slide back.
        for rest_l, rest_r, slip, compliance, tensions in (
            (0.75, 1.25, 0.25, 0.01, (20.0, 20.0)),
            (0.75, 1.25, 0.25, 0.01, (20.0, 10.0)),
            (0.51, 1.00, 0.10, 0.002, (100.0, 50.0)),
        ):
            ratio = tensions[0] / tensions[1]
            length_l = rest_l * (1.0 + compliance * tensions[0])
            length_r = rest_r * (1.0 + compliance * tensions[1])
            b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            end = b.add_body(xform=wp.transform(p=(length_l, length_r, 0.0)), mass=0.0, is_kinematic=True)
            guides = [
                newton.TendonGuide(body=-1),
                newton.TendonGuide(
                    body=-1,
                    guide_type=TendonGuideType.PINHOLE,
                    offset=(length_l, 0, 0),
                    mu=math.log(ratio) / (math.pi / 2.0),
                    material_length=rest_l - slip,
                ),
                newton.TendonGuide(body=end, material_length=rest_r + slip),
            ]
            b.add_tendon(guides, compliance=compliance)
            b.color()
            model = b.finalize(device=device)
            for solver_type, direct in product((newton.solvers.SolverXPBD, newton.solvers.SolverVBD), (False, True)):
                with test.subTest(solver=solver_type.__name__, tensions=tensions, direct=direct):
                    # With relative settling disabled, an unnecessary retry costs the full sweep budget.
                    options = {"tendon_material_direct": True, "tendon_settle_tol": 0.0} if direct else {}
                    solver = solver_type(model, iterations=2, **options)
                    a, z = model.state(), model.state()
                    solver.step(a, z, model.control(), None, 1.0 / 60.0)
                    if direct:
                        solver.check_tendon_material(z)
                        test.assertEqual(solver.tendon_cone_sweep_count.numpy()[0], 0)
                    np.testing.assert_allclose(z.tendon_segment_material_length.numpy(), [rest_l, rest_r], atol=2e-6)
                    np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), tensions, atol=5e-4)


add_function_test(TestTendonMaterialSweeps, "test_tendon_axial_rigidity", test_tendon_axial_rigidity, devices=devices)


def test_axial_rigidity_body_response(test, device):
    """Check the first implicit step of two lengths of the same tendon material."""
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        rests = np.array([0.9, 1.8])
        for i, rest in enumerate(rests):
            body = b.add_body(xform=wp.transform(p=(rest / 0.9, i, 0)), mass=1.0, inertia=wp.mat33(np.eye(3)))
            b.add_tendon(
                [newton.TendonGuide(body=-1, offset=(0, i, 0)), newton.TendonGuide(body=body, material_length=rest)],
                compliance=1 / 90.0,
            )
        b.color()
        model = b.finalize(device=device)
        dt = 0.01
        expected = -dt * 10.0 / (1.0 + dt * dt * 90.0 / rests)
        for solver_type in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
            with test.subTest(solver=solver_type.__name__):
                solver = solver_type(model, iterations=12)
                a, z = model.state(), model.state()
                solver.step(a, z, model.control(), None, dt)
                np.testing.assert_allclose(z.body_qd.numpy()[:, 0], expected, atol=3e-5)


add_function_test(
    TestTendonMaterialSweeps, "test_axial_rigidity_body_response", test_axial_rigidity_body_response, devices=devices
)
add_function_test(
    TestTendonMaterialSweeps, "test_provisional_wrap_exhaustion", test_provisional_wrap_exhaustion, devices=devices
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_solver_entry_points_honor_sweep_budget",
    test_solver_entry_points_honor_sweep_budget,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_exhausted_span",
    test_adaptive_sweeps_exhausted_span,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_rolling_material_exhaustion_diagnostic",
    test_rolling_material_exhaustion_diagnostic,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_replenished_donor",
    test_adaptive_sweeps_replenished_donor,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_rest_floor_roundoff",
    test_adaptive_sweeps_rest_floor_roundoff,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_coincident_pinholes",
    test_adaptive_sweeps_coincident_pinholes,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_material_convergence_bound_directions",
    test_material_convergence_bound_directions,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_absolute_tolerance",
    test_adaptive_sweeps_absolute_tolerance,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_material_convergence_requires_slip_boundary",
    test_material_convergence_requires_slip_boundary,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_material_sweep_tolerances_are_validated",
    test_material_sweep_tolerances_are_validated,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_check_final_force_scale",
    test_adaptive_sweeps_check_final_force_scale,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_preserve_small_corrections",
    test_adaptive_sweeps_preserve_small_corrections,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_stop_at_satisfied_projection",
    test_adaptive_sweeps_stop_at_satisfied_projection,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_adaptive_sweeps_honor_large_budget",
    test_adaptive_sweeps_honor_large_budget,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps, "test_rolling_grip_requires_tension", test_rolling_grip_requires_tension, devices=devices
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_rolling_trial_respects_rest_floor",
    test_rolling_trial_respects_rest_floor,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_net_slip_reaches_capstan_boundary",
    test_net_slip_reaches_capstan_boundary,
    devices=devices,
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_rolling_trial_precedes_friction_projection",
    test_rolling_trial_precedes_friction_projection,
    devices=devices,
)
add_function_test(TestTendonMaterialSweeps, "test_slack_takeup_at_guide", test_slack_takeup_at_guide, devices=devices)
add_function_test(
    TestTendonMaterialSweeps, "test_pull_through_segment_damping", test_pull_through_segment_damping, devices=devices
)
add_function_test(
    TestTendonMaterialSweeps,
    "test_internal_anchor_isolates_damping",
    test_internal_anchor_isolates_damping,
    devices=devices,
)
add_function_test(TestTendonMaterialSweeps, "test_damped_net_slip", test_damped_net_slip, devices=devices)
add_function_test(
    TestTendonMaterialSweeps,
    "test_slack_span_and_sticking_contact",
    test_slack_span_and_sticking_contact,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main()
