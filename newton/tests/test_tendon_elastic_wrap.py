# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.tendon_material import TendonMaterialStatus
from newton._src.solvers.tendon_material_parallel import _direct_parallel_ids
from newton._src.solvers.tendon_wrap_material import (
    _accept_parallel,
    _Mesh,
    _rolling_boundary_material,
    _trial_sticks,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


@wp.kernel
def _advect(
    prefix: wp.array[wp.float64],
    shift: wp.array[wp.vec2d],
    count: int,
    previous_arc: wp.float64,
    densities: wp.vec2d,
    out: wp.array2d[wp.float64],
):
    row, i = wp.tid()
    out[row, i] = _rolling_boundary_material(
        prefix, 1, count, i, previous_arc, shift[row][0], shift[row][1], densities[0], densities[1]
    )


def test_rolling_transport(test, device):
    """Conserve material across several sticking cells through rolling, reversal, winding and release."""
    # A different density in each free leg and cell makes exchanging the wrong side visible.
    materials = np.array([0.8, 0.4, 0.6, 0.9])
    boundaries = np.r_[0.0, np.cumsum(materials)]
    extents = np.arange(5)
    motions = np.array([(0, 0), (1.4, 1.4), (-1.4, -1.4), (2, 3), (1, -3), (6, 6), (-6, -6)])
    # The prefix is offset in a packed array shared with another roller.
    prefix = wp.array(np.r_[19.0, boundaries + 2.0, 42.0], dtype=wp.float64, device=device)
    shifts = wp.array(motions, dtype=wp.vec2d, device=device)
    out = wp.empty((len(motions), 5), dtype=wp.float64, device=device)
    wp.launch(_advect, dim=out.shape, inputs=[prefix, shifts, 4, 4.0, wp.vec2d(0.7, 0.5)], outputs=[out], device=device)
    for (left, right), actual in zip(motions, out.numpy(), strict=True):
        positions = np.linspace(left, 4.0 + right, 5)
        expect = (
            np.interp(positions, extents, boundaries)
            + 0.7 * np.minimum(positions, 0)
            + 0.5 * np.maximum(positions - 4, 0)
        )
        np.testing.assert_allclose(actual, expect, atol=1e-12, rtol=0)
        # The material gained by both straight segments and all four cells sums to zero.
        gains = [actual[0], *np.diff(actual), boundaries[-1] - actual[-1]]
        test.assertAlmostEqual(sum(gains), boundaries[-1], delta=1e-12)


def test_rolling_uniform_preload(test, device):
    """Transfer unstretched length, not swept geometric length, across a loaded roller."""
    arc = np.pi / 8
    density = 1 / 1.02
    prefix = wp.array(np.r_[0, np.linspace(0, arc * density, 5)], dtype=wp.float64, device=device)
    shifts = wp.array([(0.2, 0.2), (-0.2, -0.2)], dtype=wp.vec2d, device=device)
    out = wp.empty((2, 5), dtype=wp.float64, device=device)
    wp.launch(
        _advect,
        dim=out.shape,
        inputs=[prefix, shifts, 4, arc, wp.vec2d(density, density)],
        outputs=[out],
        device=device,
    )
    for travel, boundary in zip((0.2, -0.2), out.numpy(), strict=True):
        length = np.array([0.35 + travel, 0.35 - travel])
        material = np.array([0.35 * density + boundary[0], 0.35 * density + arc * density - boundary[-1]])
        np.testing.assert_allclose(100.0 * (length / material - 1), [2, 2], rtol=0, atol=1e-12)


def test_packed_wrap_state(test, device):
    """Reset and copy per-roller material independently across worlds."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    for cells, turns in ((3, 0), (7, 2)):
        builder.begin_world()
        body = builder.add_body(mass=0.0)
        builder.add_tendon(
            [
                newton.TendonGuide(body=body, offset=(-0.4, 0.0, 0.1)),
                newton.TendonGuide(
                    body=body,
                    guide_type=newton.TendonGuideType.ROLLER,
                    radius=0.1,
                    axis=(0.0, 1.0, 0.0),
                    mu=0.2,
                    initial_turns=turns,
                    material_length=0.4 / 1.02,
                    wrap_split_count=cells,
                ),
                newton.TendonGuide(body=body, offset=(0.1, 0.0, -0.4), material_length=0.4 / 1.02),
            ],
            compliance=0.01,
        )
        builder.end_world()
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=cls.__name__):
            solver = cls(model, iterations=1)
            old, saved = model.state(), model.state()
            solver.reset(old, flags=0)
            expected = np.r_[
                np.linspace(0, 0.1 * np.pi / 2 / 1.02, 4),
                np.linspace(0, 0.1 * (4 * np.pi + np.pi / 2) / 1.02, 8),
            ]
            history = old._tendon_wrap_material_prefix
            np.testing.assert_allclose(history.numpy(), expected, atol=2e-7, rtol=0)
            perturbed = expected.copy()
            perturbed[[1, 5]] += 0.001
            history.assign(perturbed)
            saved.assign(old)
            mask = wp.array([True, False, False], dtype=bool, device=device)
            solver.reset(old, flags=0, world_mask=mask)
            np.testing.assert_allclose(history.numpy(), np.r_[expected[:4], perturbed[4:]], atol=2e-7, rtol=0)
            np.testing.assert_array_equal(saved._tendon_wrap_material_prefix.numpy(), perturbed)
            # Loading a different State must replace all retained solver scratch.
            solver._load_tendon_history(saved)
            np.testing.assert_array_equal(solver._wrap_material.start.numpy(), perturbed)

    model.tendon_compliance.assign(np.array([0.01, 0.0], dtype=np.float32))
    mixed = newton.solvers.SolverXPBD(model)
    state = model.state()
    test.assertEqual(state._tendon_wrap_material_prefix.size, 4)
    np.testing.assert_array_equal(mixed._wrap_material.mesh.cells.numpy()[[1, 4]], [3, 0])
    test.assertEqual(mixed._wrap_material.mesh.length.size, model.tendon_segment_count + 3)
    mixed.step(state, model.state(), None, None, 1 / 120)


def test_wrap_state_layout(test, device):
    def state(counts):
        builder = newton.ModelBuilder()
        guides = [newton.TendonGuide(body=-1, offset=(-1, 0, 0))]
        for i, n in enumerate(counts):
            guides.append(
                newton.TendonGuide(
                    body=-1,
                    offset=(i, 0, 0),
                    guide_type=newton.TendonGuideType.ROLLER,
                    radius=0.1,
                    axis=(0, 1, 0),
                    wrap_split_count=n,
                )
            )
        guides.append(newton.TendonGuide(body=-1, offset=(2, 0, 0)))
        builder.add_tendon(guides, compliance=0.01)
        return builder.finalize(device=device).state()

    src = state((1, 3))
    src._tendon_wrap_material_prefix.fill_(7.0)
    twin = state((1, 3))
    twin.assign(src)
    np.testing.assert_array_equal(twin._tendon_wrap_material_prefix.numpy(), 7.0)
    other = state((3, 1))
    with test.assertRaisesRegex(ValueError, "different elastic wrap layouts"):
        other.assign(src)
    np.testing.assert_array_equal(other._tendon_wrap_material_prefix.numpy(), 0.0)

    adaptive = state((None, 3))
    capacity = adaptive._tendon_wrap_material_prefix.size - 5
    fixed = state((capacity, 3))
    test.assertEqual(fixed._tendon_wrap_material_prefix.size, adaptive._tendon_wrap_material_prefix.size)
    with test.assertRaisesRegex(ValueError, "different elastic wrap layouts"):
        fixed.assign(adaptive)


def _loaded_wrap_model(device, pieces, mu, damping=0.0):
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    end = b.add_body(xform=wp.transform(p=(0.1, 0.0, -0.4)), is_kinematic=True)
    b.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.4, 0.0, 0.1)),
            newton.TendonGuide(
                body=-1,
                guide_type=newton.TendonGuideType.ROLLER,
                axis=(0, 1, 0),
                radius=0.1,
                mu=mu,
                wrap_split_count=pieces,
                material_length=0.4 / 1.1,
            ),
            newton.TendonGuide(body=end, material_length=0.4 / 1.1),
        ],
        compliance=0.01,
        damping=damping,
    )
    b.color()
    return b.finalize(device=device)


def test_wrap_provisional_sweep_budget(test, device):
    model = _loaded_wrap_model(device, 16, 0.1)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for limit, tolerance in ((None, 1e-7), (19, 1e-7), (256, 1e-7), (None, 0.0)):
            with test.subTest(solver=cls.__name__, limit=limit, tolerance=tolerance):
                options = {} if limit is None else {"tendon_max_sweeps": limit}
                s = cls(model, iterations=1, tendon_settle_tol=tolerance, tendon_settle_atol=0.0, **options)
                counts = []
                solve = s._wrap_material.solve

                def record(solver, q, qd, q_prev, dt, pose_delta, accepted, *, solve=solve, counts=counts):
                    solve(solver, q, qd, q_prev, dt, pose_delta, accepted)
                    counts.append((accepted, int(solver.tendon_cone_sweep_count.numpy()[0])))

                s._wrap_material.solve = record
                state = model.state()
                pose = state.body_q.numpy()
                pose[0, 2] -= 0.12  # The resulting tension imbalance needs more than eight sweeps.
                state.body_q.assign(pose)
                s.step(state, model.state(), None, None, 1 / 120)
                provisional = [n for accepted, n in counts if not accepted]
                final = [n for accepted, n in counts if accepted]
                test.assertTrue(provisional)
                test.assertEqual(len(final), 1)
                if limit is None and tolerance > 0:
                    test.assertEqual(max(provisional), 8)
                    test.assertGreater(final[0], 8)
                elif tolerance == 0:
                    test.assertEqual(set(provisional + final), {256})
                else:
                    test.assertGreater(max(provisional), 8)
                    test.assertLessEqual(max(provisional + final), limit)


@wp.kernel
def _check_wrap_trial(mesh: _Mesh, result: wp.array[int]):
    result[0] = int(_trial_sticks(mesh, 0, mesh.start[0], mesh.end[0], 1.0 / 120.0, 100.0, 0.3, 0.0, 1e-6))


def test_wrap_sticking_trial_guards(test, device):
    model = _loaded_wrap_model(device, 32, 0.35, damping=0.3)
    s = newton.solvers.SolverXPBD(model, iterations=1, tendon_material_direct=True)
    s._wrap_material.parallel = False
    s.step(model.state(), model.state(), None, None, 1 / 120)
    mesh = s._wrap_material.mesh
    result = wp.empty(1, dtype=int, device=device)

    def sticks():
        wp.launch(_check_wrap_trial, dim=1, inputs=[mesh], outputs=[result], device=device)
        return bool(result.numpy()[0])

    test.assertTrue(sticks())
    original = mesh.stretch.numpy()
    # Elastic tensions remain equal. Only the last segment is extending from zero strain.
    previous = mesh.previous_strain.numpy()
    previous[-1] = 0.0
    mesh.previous_strain.assign(previous)
    viscous = mesh.damping_force.numpy()
    viscous[-1] = 20.0
    mesh.damping_force.assign(viscous)
    test.assertFalse(sticks())
    np.testing.assert_array_equal(mesh.stretch.numpy(), original)
    mesh.damping_force.zero_()
    test.assertTrue(sticks())
    # On a frictionless interface even a small imbalance inside the usual sweep tolerance needs projection.
    ratios = mesh.ratio.numpy()
    equal_tension = ratios.copy()
    equal_tension[-2] = 1.0
    mesh.ratio.assign(equal_tension)
    viscous[-1] = 0.002
    mesh.damping_force.assign(viscous)
    test.assertFalse(sticks())
    mesh.ratio.assign(ratios)
    mesh.damping_force.zero_()
    # A disconnected guide must go through component discovery even when tensions match.
    active = mesh.on.numpy()
    active[len(active) // 2] = False
    mesh.on.assign(active)
    test.assertFalse(sticks())
    active[len(active) // 2] = True
    mesh.on.assign(active)
    # Near slack, a force below the absolute tolerance must not trigger a whole-chain projection.
    near_slack = np.zeros_like(original)
    near_slack[-1] = 1e-12 * mesh.length.numpy()[-1]
    mesh.stretch.assign(near_slack)
    mesh.previous_strain.zero_()
    test.assertTrue(sticks())


def test_direct_wrap_sticking_trial(test, device):
    # Use the long-chain scalar path selected for large batches without building thousands of worlds.
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=cls.__name__):
            model = _loaded_wrap_model(device, 32, 0.35, damping=0.3)
            solver = cls(model, iterations=1, tendon_material_direct=True)
            wrap = solver._wrap_material
            wrap.parallel = False
            state = model.state()
            out = model.state()
            solver.step(state, out, None, None, 1 / 120)
            solver.check_tendon_material(out)
            test.assertEqual(wrap.workspace.status.numpy()[0], TendonMaterialStatus.STICK_UNCHANGED)
            np.testing.assert_array_equal(wrap.mesh.transfer.numpy(), 0.0)
            np.testing.assert_allclose(solver.tendon_segment_material_tension.numpy(), 10.0, atol=8e-5)
            np.testing.assert_allclose(solver.tendon_segment_damping_tension.numpy(), 0.0, atol=8e-5)
            before = out.tendon_segment_material_length.numpy()
            prefix = out._tendon_wrap_material_prefix.numpy()
            total = before.sum(dtype=float) + prefix[-1]

            # Pull one end past the capstan bound. Keeping the initial distribution would produce
            # a large tension jump at the last guide, even though the rest of the arc still sticks.
            pose = out.body_q.numpy()
            pose[0, 2] -= 0.08
            out.body_q.assign(pose)
            solver.step(out, state, None, None, 1 / 120)
            solver.check_tendon_material(state)
            test.assertNotEqual(wrap.workspace.status.numpy()[0], TendonMaterialStatus.STICK_UNCHANGED)
            after = state.tendon_segment_material_length.numpy()
            test.assertGreater(after[1] - before[1], 1e-3)
            test.assertAlmostEqual(
                after.sum(dtype=float) + state._tendon_wrap_material_prefix.numpy()[-1], total, delta=2e-6
            )
            tension = solver.tendon_segment_material_tension.numpy() + solver.tendon_segment_damping_tension.numpy()
            test.assertGreater(tension[1], tension[0])
            test.assertLessEqual(tension[1], np.exp(0.35 * np.pi / 2) * tension[0] + 0.02)


def test_wrap_material_budget(test, device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-4, 0, 0.1)),
            newton.TendonGuide(
                body=-1, guide_type=newton.TendonGuideType.ROLLER, radius=0.1, axis=(0, 1, 0), wrap_split_count=1
            ),
            newton.TendonGuide(body=-1, offset=(0.1, 0, -4)),
        ],
        compliance=0.01,
    )
    model = builder.finalize(device=device)
    for direct in (False, True):
        solver = newton.solvers.SolverXPBD(model, iterations=1, tendon_material_direct=direct)
        old, new = model.state(), model.state()
        solver.step(new, old, None, None, 1 / 60)
        old.tendon_segment_material_length.zero_()
        old._tendon_wrap_material_prefix.zero_()
        solver.step(old, new, None, None, 1 / 60)
        with test.assertRaisesRegex(RuntimeError, "BOUND_INCOMPATIBLE"):
            solver.check_tendon_material(new)
        np.testing.assert_array_equal(new.tendon_segment_material_length.numpy(), 0)
        np.testing.assert_array_equal(new._tendon_wrap_material_prefix.numpy(), 0)


def test_wrap_extension_in_series(test, device):
    """Stretch is shared by both free segments and the material on the quarter-circle."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    end = builder.add_body(mass=0.0)
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.4, 0.0, 0.1)),
            newton.TendonGuide(
                body=-1,
                guide_type=newton.TendonGuideType.ROLLER,
                radius=0.1,
                axis=(0.0, 1.0, 0.0),
                wrap_split_count=4,
            ),
            newton.TendonGuide(body=end, offset=(0.1, 0.0, -0.4)),
        ],
        compliance=0.01,
    )
    builder.color()
    model = builder.finalize(device=device)
    arc = 0.1 * np.pi / 2
    total = 0.8 + arc
    strain = 0.1 / total
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                solver = cls(model, iterations=2, tendon_material_direct=direct, tendon_settle_tol=1.0e-6)
                state, output = model.state(), model.state()
                poses = state.body_q.numpy()
                poses[end, 2] -= 0.1
                state.body_q.assign(poses)
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                if wp.get_device(device).is_cuda:
                    with wp.ScopedCapture(device=device) as capture:
                        solver.step(state, output, None, None, 1.0 / 240.0, observables=obs)
                    wp.capture_launch(capture.graph)
                else:
                    solver.step(state, output, None, None, 1.0 / 240.0, observables=obs)
                solver.check_tendon_material(output)
                free_material = output.tendon_segment_material_length.numpy()
                arc_material = output._tendon_wrap_material_prefix.numpy()
                np.testing.assert_allclose(np.diff(arc_material), arc / (4 * (1 + strain)), atol=2.0e-6)
                np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), 100 * strain, atol=3.0e-4)
                test.assertAlmostEqual(float(free_material.sum() + arc_material[-1]), total, delta=3.0e-7)


def test_mixed_wrap_activation_budget(test, device):
    """A rigid roller cannot borrow material from an elastic wrap past an anchor."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    pulley = builder.add_body(xform=wp.transform(p=(0.25, 0, 0)), is_kinematic=True)
    roller = newton.TendonGuideType.ROLLER
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(0, 0, -0.5)),
            newton.TendonGuide(
                body=pulley, guide_type=roller, radius=0.1, axis=(0, 1, 0), dynamic=True, wrap_split_count=0
            ),
            newton.TendonGuide(body=-1, offset=(0, 0, 0.5)),
            newton.TendonGuide(
                body=-1, offset=(1, 0, 0.4), guide_type=roller, radius=0.1, axis=(0, 1, 0), wrap_split_count=4
            ),
            newton.TendonGuide(body=-1, offset=(1.1, 0, -0.6)),
        ],
        compliance=0.1,
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                solver = cls(model, iterations=2, tendon_material_direct=direct)
                a, b = model.state(), model.state()
                solver.step(a, b, None, None, 1 / 60)
                solver.check_tendon_material(b)
                test.assertFalse(b.tendon_guide_active.numpy()[1])
                stock = b.tendon_segment_material_length.numpy()
                stock[0] = 0.001  # The engaging roller alone needs about 40 mm.
                b.tendon_segment_material_length.assign(stock)
                poses = b.body_q.numpy()
                poses[pulley, 0] = 0.0
                b.body_q.assign(poses)
                if wp.get_device(device).is_cuda:
                    with wp.ScopedCapture(device=device) as capture:
                        solver.step(b, a, None, None, 1 / 60)
                    wp.capture_launch(capture.graph)
                else:
                    solver.step(b, a, None, None, 1 / 60)
                test.assertTrue(a.tendon_guide_active.numpy()[1])
                with test.assertRaisesRegex(RuntimeError, "BOUND_INCOMPATIBLE"):
                    solver.check_tendon_material(a)
                np.testing.assert_array_equal(a.tendon_segment_material_length.numpy(), stock)
                np.testing.assert_array_equal(
                    a._tendon_wrap_material_prefix.numpy(), b._tendon_wrap_material_prefix.numpy()
                )

                # Reuse the engaged route for two trial angles with a known bypass inventory.
                stock[0] = 4.0
                solver.tendon_segment_material_length_step.assign(stock)
                angles = solver.tendon_guide_wrap_angle.numpy().copy()
                for angle, exhausted in ((4.0 / float(np.float32(0.1)), True), (-0.2, False)):
                    angles[1] = angle
                    solver.tendon_guide_wrap_angle.assign(angles)
                    solver._tendon_material_failure.zero_()
                    solver._wrap_material.solve(solver, b.body_q, b.body_qd, b.body_q, 1 / 60, False, True)
                    test.assertEqual(bool(solver._tendon_material_failure.numpy()[0, 0]), exhausted)
                    shares = solver.tendon_segment_material_length.numpy()
                    if exhausted:
                        np.testing.assert_array_equal(shares, stock)
                    else:
                        test.assertAlmostEqual(shares[:2].sum() + angle * 0.1, stock[0], delta=1e-6)


def test_small_threaded_roller(test, device):
    """A small but resolvable circle carries its full capstan angle."""
    radius = 5e-9
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    body = builder.add_body(is_kinematic=True)
    builder.add_tendon(
        [
            newton.TendonGuide(body=body, offset=(-0.1, 0, radius)),
            newton.TendonGuide(
                body=body,
                guide_type=newton.TendonGuideType.ROLLER,
                axis=(0, 1, 0),
                radius=radius,
                mu=0.1,
                initial_turns=1,
                wrap_split_count=0,
            ),
            newton.TendonGuide(body=body, offset=(radius, 0, -0.1)),
        ],
        compliance=0.01,
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = cls(model, iterations=2)
        state = model.state()
        solver.step(model.state(), state, None, None, 1 / 60)
        theta = state.tendon_guide_wrap_angle.numpy()[1]
        test.assertGreaterEqual(theta, 2 * np.pi)
        test.assertAlmostEqual(solver.tendon_guide_cap_ratio.numpy()[1], np.exp(0.1 * theta), places=5)


def test_rounded_wrap_force(test, device):
    """A slider must feel the reported tension even when its material length rounds to its geometric length."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    bob = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
    builder.add_articulation([builder.add_joint_prismatic(-1, bob, axis=(0, 0, 1))])
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-1, 0, 0.125)),
            newton.TendonGuide(
                body=-1, guide_type=newton.TendonGuideType.ROLLER, axis=(0, 1, 0), radius=0.125, wrap_split_count=4
            ),
            newton.TendonGuide(body=bob, offset=(0.125, 0, -1)),
        ],
        compliance=1e-8,
    )
    builder.color()
    model = builder.finalize(device=device)
    dt = 1e-5
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        with test.subTest(solver=cls.__name__):
            kwargs = {"joint_linear_relaxation": 1.0} if cls is newton.solvers.SolverXPBD else {}
            solver = cls(model, iterations=1, tendon_material_direct=True, **kwargs)
            state, out = model.state(), model.state()
            q = state.body_q.numpy()
            q[bob, 2] -= 2**-23
            state.body_q.assign(q)
            obs = solver.observables(
                {solver.ObservableKind.TENDON_SEGMENT_TENSION, solver.ObservableKind.TENDON_SEGMENT_ELONGATION}
            )
            solver.step(state, out, None, None, dt, observables=obs)
            solver.check_tendon_material(out)
            tension = obs.tendon_segment_tension.numpy()[-1]
            test.assertGreater(tension, 4.0)
            test.assertAlmostEqual(float(obs.tendon_segment_elongation.numpy()[-1]) * 1e8, float(tension), delta=1e-5)
            # m = 1 kg; the implicit body correction changes the impulse by about 1% at this dt.
            test.assertAlmostEqual(float(out.body_qd.numpy()[bob, 2]) / dt, float(tension), delta=0.04 * tension)


def test_stiff_wrap_refinement(test, device):
    """Refining an arc must not insert additional VBD body compliance in series."""
    arc = 0.05 * np.pi
    displacement = 0.001
    for ea in (3.0e6, 1.0e8):
        for cells in (1, 8, 40):
            builder = newton.ModelBuilder(gravity=(0, 0, 0))
            end = builder.add_body(mass=0.0)
            builder.add_tendon(
                [
                    newton.TendonGuide(body=-1, offset=(-0.4, 0, 0.1)),
                    newton.TendonGuide(
                        body=-1,
                        guide_type=newton.TendonGuideType.ROLLER,
                        radius=0.1,
                        axis=(0, 1, 0),
                        wrap_split_count=cells,
                    ),
                    newton.TendonGuide(body=end, offset=(0.1, 0, -0.4)),
                ],
                compliance=1.0 / ea,
            )
            builder.color()
            model = builder.finalize(device=device)
            for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                expected = ea * displacement / (0.8 + arc)
                if cls is newton.solvers.SolverVBD and 0.4 / ea < 1.0e-8:
                    # Two floor-limited free segments each extend by T*c; the fixed arc extends by L*T/(EA+T).
                    c = 1.0e-8
                    b = 2 * c * ea + arc - displacement
                    expected = 2 * ea * displacement / (b + np.sqrt(b**2 + 8 * c * ea * displacement))
                for direct in (True, False):
                    with test.subTest(solver=cls.__name__, direct=direct, ea=ea, cells=cells):
                        solver = cls(
                            model,
                            iterations=1,
                            tendon_material_direct=direct,
                            tendon_settle_tol=1e-6,
                            tendon_max_sweeps=8192,
                        )
                        a, out = model.state(), model.state()
                        pose = a.body_q.numpy()
                        pose[end, 2] -= displacement
                        a.body_q.assign(pose)
                        obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                        solver.step(a, out, None, None, 1 / 240, observables=obs)
                        solver.check_tendon_material(out)
                        np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), expected, rtol=5e-4)
                        test.assertLess(solver.tendon_cone_sweep_count.numpy()[0], solver.tendon_max_sweeps)


def test_spin_then_slow_loading(test, device):
    """An initially unloaded rotor spins freely, then transmits a small accumulated end displacement."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    rotor = builder.add_body(mass=0.0)
    end = builder.add_body(mass=0.0)
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.4, 0.0, 0.1)),
            newton.TendonGuide(
                body=rotor,
                guide_type=newton.TendonGuideType.ROLLER,
                radius=0.1,
                axis=(0, 1, 0),
                mu=0.3,
                wrap_split_count=8,
            ),
            newton.TendonGuide(body=end, offset=(0.1, 0.0, -0.4)),
        ],
        compliance=1.0e-5,
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                s = cls(model, iterations=1, tendon_material_direct=direct, tendon_settle_tol=1e-6)
                a, b = model.state(), model.state()
                obs = s.observables({s.ObservableKind.TENDON_SEGMENT_TENSION})
                for step in range(1, 45):
                    pose = a.body_q.numpy()
                    half_angle = 0.008 * step
                    pose[rotor, 3:] = [0.0, np.sin(half_angle), 0.0, np.cos(half_angle)]
                    pose[end, 2] = -max(step - 12, 0) * 2e-7
                    a.body_q.assign(pose)
                    s.step(a, b, None, None, 1 / 240, observables=obs)
                    a, b = b, a
                    if step == 12:
                        np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), 0.0, atol=1e-3)
                s.check_tendon_material(a)
                tension = obs.tendon_segment_tension.numpy()
                # Mean tension follows total strain; finite capstan friction bounds the end values.
                mean = (32 * 2e-7) / ((0.8 + 0.05 * np.pi) * 1e-5)
                ratio = np.exp(0.3 * np.pi / 2)
                test.assertGreater(tension.min(), 0.95 * mean / ratio)
                test.assertLess(tension.max(), 1.05 * mean * ratio)


def test_long_wrap_taut_and_slack(test, device):
    """A long component respects both anchor tensions and retains its slack material."""
    for move in (0.05, -0.05):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        end = builder.add_body(mass=0.0)
        radius = 0.1
        cells = 36
        turns = 2
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(-0.4, 0.0, radius)),
                newton.TendonGuide(
                    body=-1,
                    guide_type=newton.TendonGuideType.ROLLER,
                    axis=(0, 1, 0),
                    radius=radius,
                    initial_turns=turns,
                    wrap_split_count=cells,
                    material_length=0.4,
                ),
                newton.TendonGuide(body=end, offset=(radius, 0, -0.4), material_length=0.4),
            ],
            compliance=0.01,
        )
        builder.color()
        model = builder.finalize(device=device)
        total = 0.8 + radius * (2 * turns * np.pi + np.pi / 2)
        with test.subTest(move=move):
            for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
                solver = cls(model, iterations=1, tendon_material_direct=True, tendon_settle_tol=1.0e-6)
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                state, out = model.state(), model.state()
                q = state.body_q.numpy()
                q[end, 2] -= move
                state.body_q.assign(q)
                solver.step(state, out, None, None, 1 / 240, observables=obs)
                solver.check_tendon_material(out)
                np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), 100 * max(move / total, 0.0), atol=3e-4)
                test.assertEqual(solver.tendon_cone_sweep_count.numpy()[0], 0)
                test.assertAlmostEqual(
                    float(
                        out.tendon_segment_material_length.numpy().sum() + out._tendon_wrap_material_prefix.numpy()[-1]
                    ),
                    total,
                    delta=3.0e-7,
                )


def test_partial_slip_loading_cycle(test, device):
    """A sticking region isolates the far end; payout follows different loading and unloading curves."""
    radius, mu, ea, preload = 0.25, 0.8, 10000.0, 10.0
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    end = builder.add_body(xform=wp.transform(p=(0.5, 0, radius)), is_kinematic=True)
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-radius, 0, -0.35)),
            newton.TendonGuide(
                body=-1,
                axis=(0, 1, 0),
                radius=radius,
                guide_type=newton.TendonGuideType.ROLLER,
                mu=mu,
                material_length=0.35 / (1 + preload / ea),
                wrap_split_count=24,
            ),
            newton.TendonGuide(body=end, material_length=0.5 / (1 + preload / ea)),
        ],
        compliance=1 / ea,
    )
    builder.color()
    model = builder.finalize(device=device)
    loading = np.linspace(0.0, 0.00065, 9)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                solver = cls(model, iterations=1, tendon_material_direct=direct, tendon_settle_tol=1e-5)
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                state, out = model.state(), model.state()
                pose = state.body_q.numpy()
                tensions, material = [], []
                for displacement in np.r_[loading, loading[-2::-1]]:
                    pose[end, 0] = 0.5 + displacement
                    state.body_q.assign(pose)
                    solver.step(state, out, None, None, 1 / 120, observables=obs)
                    tensions.append(obs.tendon_segment_tension.numpy().copy())
                    material.append(out.tendon_segment_material_length.numpy()[-1])
                    state, out = out, state
                solver.check_tendon_material(state)
                fixed, driven = np.asarray(tensions, dtype=np.float64).T
                np.testing.assert_allclose(fixed, preload, atol=0.003, rtol=0)
                peak = len(loading) - 1
                ratio = driven / preload
                test.assertGreater(ratio[peak], 2.0)
                test.assertLess(ratio[peak], np.exp(mu * np.pi / 2))
                # Snow, ch. 2, eqs. 2-48 and 2-79: tendon payout as the slip front advances and retreats.
                # https://hdl.handle.net/1721.1/36477
                expected = ratio - 1 - np.log(ratio)
                falling = ratio[peak + 1 :]
                expected[peak + 1 :] = 2 * np.sqrt(ratio[peak] * falling) - falling - 1 - np.log(ratio[peak])
                expected *= radius * preload / (ea * mu)
                payout = (np.asarray(material, dtype=np.float64) - material[0]) * (1 + driven / ea)
                np.testing.assert_allclose(payout, expected, atol=1e-6, rtol=0)


def test_elastic_dynamic_release(test, device):
    """Unwinding a preloaded, damped wrap returns its material to the bypass."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    axis = wp.vec3(0, 1, 0)
    roller = builder.add_body(mass=0)
    end = builder.add_body(
        mass=0, xform=wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, float(np.deg2rad(-170))))
    )
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.1, 0, -2.0)),
            newton.TendonGuide(
                body=roller,
                guide_type=newton.TendonGuideType.ROLLER,
                axis=axis,
                radius=0.1,
                mu=0.1,
                dynamic=True,
                initial_turns=1,
                wrap_split_count=5,
                material_length=2.0 / 1.02,
            ),
            newton.TendonGuide(body=end, offset=(0.1, 0, -2.0), material_length=2.0 / 1.02),
        ],
        compliance=0.01,
        damping=0.03,
    )
    builder.color()
    model = builder.finalize(device=device)
    total = (4.0 + 0.1 * np.deg2rad(370.0)) / 1.02
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                solver = cls(model, iterations=2, tendon_material_direct=direct)
                state, out, released = model.state(), model.state(), model.state()
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})

                def advance(degrees, state=state, out=out, solver=solver, obs=obs):
                    q = state.body_q.numpy()
                    q[end, 3:] = wp.quat_from_axis_angle(axis, float(np.deg2rad(degrees - 180)))
                    state.body_q.assign(q)
                    solver.step(state, out, None, None, 1 / 240, observables=obs)
                    solver.check_tendon_material(out)
                    f = out.tendon_segment_material_length.numpy()
                    ar = out._tendon_wrap_material_prefix.numpy()
                    is_on = out.tendon_guide_active.numpy()[1]
                    test.assertEqual(bool(is_on), degrees > 0)
                    test.assertAlmostEqual(float(f[0] + (f[1] if is_on else 0.0) + ar[-1]), total, delta=5.0e-5)
                    if not is_on:
                        np.testing.assert_array_equal(ar, np.zeros_like(ar))
                    state.assign(out)
                    return np.r_[f, ar, obs.tendon_segment_tension.numpy()]

                for angle in (370, 290, 210, 140, 70, 10, -2, -2):
                    advance(angle)
                released.assign(state)
                first = [advance(a) for a in (20, 60, 100)]
                state.assign(released)
                for angle, expected in zip((20, 60, 100), first, strict=True):
                    np.testing.assert_allclose(advance(angle), expected, rtol=0, atol=2.0e-6)


def test_mixed_roller_resolutions(test, device):
    """A tendon stretches over its free segments and only the rollers authored as elastic."""
    pairs = [(0, 0), (2, 0), (0, 8), (0, 2), (8, 4)]
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    for i, (first, second) in enumerate(pairs):
        y = float(i)
        end = builder.add_body(xform=wp.transform(p=(0.75, y, -0.35)), is_kinematic=True)
        guides = [newton.TendonGuide(body=-1, offset=(-0.25, y, -0.35))]
        for x, cells in ((0.0, first), (0.5, second)):
            guides.append(
                newton.TendonGuide(
                    body=-1,
                    offset=(x, y, 0),
                    guide_type=newton.TendonGuideType.ROLLER,
                    axis=(0, 1, 0),
                    radius=0.25,
                    wrap_split_count=cells,
                )
            )
        builder.add_tendon([*guides, newton.TendonGuide(body=end)], compliance=0.01)
    builder.color()
    model = builder.finalize(device=device)
    extension = 0.012
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                solver = cls(model, iterations=2, tendon_material_direct=direct, tendon_settle_tol=1.0e-6)
                state, out = model.state(), model.state()
                poses = state.body_q.numpy()
                poses[:, 2] -= extension
                state.body_q.assign(poses)
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                solver.step(state, out, None, None, 1 / 240, observables=obs)
                solver.check_tendon_material(out)
                tensions = obs.tendon_segment_tension.numpy().reshape(-1, 3)
                for i, counts in enumerate(pairs):
                    elastic_length = 1.2 + sum(n > 0 for n in counts) * 0.25 * np.pi / 2
                    np.testing.assert_allclose(tensions[i], 100 * extension / elastic_length, atol=2e-4, rtol=0)


def test_inextensible_wrap_resolution(test, device):
    """Requesting elastic cells on an inextensible tendon must leave its response unchanged."""

    def simulate(cls, direct, cells, ratio=None):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        bob = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
        builder.add_articulation([builder.add_joint_prismatic(-1, bob, axis=wp.vec3(0, 0, 1))])
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(-0.4, 0, 0.1)),
                newton.TendonGuide(
                    body=-1,
                    guide_type=newton.TendonGuideType.ROLLER,
                    radius=0.1,
                    axis=(0, 1, 0),
                    mu=0.3,
                    wrap_split_count=cells,
                    wrap_split_ratio=ratio,
                ),
                newton.TendonGuide(body=bob, offset=(0.1, 0, -0.4)),
            ],
            compliance=0.0,
        )
        builder.color()
        model = builder.finalize(device=device)
        solver = cls(model, iterations=8, tendon_material_direct=direct)
        test.assertIsNone(solver._wrap_material)
        state, out = model.state(), model.state()
        test.assertIsNone(state._tendon_wrap_material_prefix)
        obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
        load = np.array([[0, 0, -10, 0, 0, 0]], dtype=np.float32)
        for _ in range(16):
            state.body_f.assign(load)
            solver.step(state, out, None, None, 1 / 240, observables=obs)
            state, out = out, state
        solver.check_tendon_material(state)
        result = np.r_[
            state.body_q.numpy().ravel(), obs.tendon_segment_tension.numpy(), solver.tendon_cone_sweep_count.numpy()
        ]
        if cells != 0:
            model.tendon_compliance.fill_(0.01)
            with test.assertRaisesRegex(ValueError, "reconstructing the solver"):
                solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
            rebuilt = cls(model, iterations=2, tendon_material_direct=direct)
            test.assertEqual(rebuilt._wrap_material.count, 1)
            with test.assertRaisesRegex(ValueError, "Reconstruct the solver"):
                solver.reset(model.state())
            expected = cells if cells is not None else (2 if ratio is None else 4)
            test.assertEqual(int(rebuilt._wrap_material.mesh.cells.numpy()[1]), expected)
            with test.assertRaisesRegex(ValueError, "Reset both tendon states"):
                rebuilt.step(state, out, None, None, 1 / 240)
            rebuilt.reset(state)
            rebuilt.reset(out)
            rebuilt.step(state, out, None, None, 1 / 240)
            rebuilt.step(model.state(), model.state(), None, None, 1 / 240)
            model.tendon_compliance.fill_(0.0)
            with test.assertRaisesRegex(ValueError, "reconstructing the solver"):
                rebuilt.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
        return result

    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                rigid = simulate(cls, direct, 0)
                for count, ratio in ((8, None), (None, None), (None, 1.2)):
                    np.testing.assert_array_equal(simulate(cls, direct, count, ratio), rigid)


def test_hanging_load_travel(test, device):
    """A known hanging load stretches the entire tendon, including its wrapped quarter turn."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -10.0))
    weight = builder.add_body(
        xform=wp.transform(p=(0.1, 0.0, -0.4)), mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True
    )
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.4, 0.0, 0.1)),
            newton.TendonGuide(body=-1, guide_type=newton.TendonGuideType.ROLLER, axis=(0, 1, 0), radius=0.1),
            newton.TendonGuide(body=weight),
        ],
        compliance=0.01,
        damping=20.0,
    )
    builder.color()
    model = builder.finalize(device=device)
    total = 0.8 + 0.1 * np.pi / 2
    travel = 10.0 * 0.01 * total
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                kwargs = {"joint_linear_relaxation": 1.0} if cls is newton.solvers.SolverXPBD else {}
                solver = cls(model, iterations=8, tendon_material_direct=direct, tendon_settle_tol=1.0e-5, **kwargs)
                state, out = model.state(), model.state()
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})

                def pair(solver=solver, state=state, out=out, obs=obs):
                    solver.step(state, out, None, None, 1 / 120, observables=obs)
                    solver.step(out, state, None, None, 1 / 120, observables=obs)

                if wp.get_device(device).is_cuda:
                    with wp.ScopedCapture(device=device) as capture:
                        pair()
                    for _ in range(60):
                        wp.capture_launch(capture.graph)
                else:
                    for _ in range(60):
                        pair()
                solver.check_tendon_material(state)
                test.assertAlmostEqual(-state.body_q.numpy()[weight, 2] - 0.4, travel, delta=8e-4)
                np.testing.assert_allclose(obs.tendon_segment_tension.numpy(), 10, atol=0.05, rtol=0)
                test.assertLess(abs(state.body_qd.numpy()[weight, 2]), 0.003)
                prefix = state._tendon_wrap_material_prefix.numpy()
                actual = state.tendon_segment_material_length.numpy().sum(dtype=np.float64) + prefix[-1]
                test.assertAlmostEqual(actual, total, delta=8e-6)


def test_loaded_roller_angular_impulse(test, device):
    """Check both the sign and magnitude of the frictional torque on a freely rotating roller."""
    for sliding in (False, True):
        with test.subTest(sliding=sliding):
            _check_loaded_roller_angular_impulse(test, device, sliding)


def _check_loaded_roller_angular_impulse(test, device, sliding):
    radius = 0.1
    inertia = 0.1
    dt = 1 / 240
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    rotor = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3) * inertia), lock_inertia=True)
    end = builder.add_body(xform=wp.transform(p=(-radius, 0, -1.0)), is_kinematic=True)
    mu = 0.08 if sliding else 2.0
    builder.add_tendon(
        [
            newton.TendonGuide(body=end),
            newton.TendonGuide(
                body=rotor,
                guide_type=newton.TendonGuideType.ROLLER,
                radius=radius,
                axis=(0, 1, 0),
                mu=mu,
                material_length=1 / 1.10,
                wrap_split_count=8,
            ),
            newton.TendonGuide(body=-1, offset=(radius, 0, -1.0), material_length=1 / 1.04),
        ],
        compliance=0.01,
        damping=0.2,
    )
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                kwargs = (
                    {"joint_linear_relaxation": 1.0, "joint_angular_relaxation": 1.0}
                    if cls is newton.solvers.SolverXPBD
                    else {}
                )
                solver = cls(model, iterations=16, tendon_material_direct=direct, tendon_settle_tol=1e-6, **kwargs)
                state, out = model.state(), model.state()
                omega = 2.0 if sliding else 0.0
                if sliding:
                    vel = state.body_qd.numpy().copy()
                    vel[rotor, 4] = omega
                    vel[end, 2] = -1.0
                    state.body_qd.assign(vel)
                obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
                solver.step(state, out, None, None, dt, observables=obs)
                solver.check_tendon_material(out)
                left, right = obs.tendon_segment_tension.numpy()
                expected = radius * (right - left)
                if sliding:
                    theta = out.tendon_guide_wrap_angle.numpy()[1]
                    test.assertGreater(abs(solver.tendon_segment_rolling_delta_r.numpy()[0]), 0.0008)
                    np.testing.assert_allclose(left, right * np.exp(mu * theta), rtol=3e-6)
                else:
                    test.assertLess(expected, -0.4)
                angular_impulse = inertia * (out.body_qd.numpy()[rotor, 4] - omega)
                test.assertAlmostEqual(angular_impulse / dt, expected, delta=0.001 if sliding else 0.012)


def test_independent_routes_keep_material_policy(test, device):
    """Adding an elastic roller in a different tendon cannot change an ordinary route's solver."""

    def run(cls, direct, mixed):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        guides = [
            newton.TendonGuide(
                body=-1,
                offset=(0.1 * i, 0, 0),
                material_length=(0.096 if i else -1.0),
                guide_type=newton.TendonGuideType.ANCHOR if i in (0, 35) else newton.TendonGuideType.PINHOLE,
            )
            for i in range(36)
        ]
        builder.add_tendon(guides, compliance=0.01, damping=0.05)
        if mixed:
            builder.add_tendon(
                [
                    newton.TendonGuide(body=-1, offset=(-0.4, 2, 0.1)),
                    newton.TendonGuide(
                        body=-1,
                        offset=(0, 2, 0),
                        guide_type=newton.TendonGuideType.ROLLER,
                        radius=0.1,
                        axis=(0, 1, 0),
                        mu=0.8,
                        wrap_split_count=5,
                    ),
                    newton.TendonGuide(body=-1, offset=(0.1, 2, -0.4)),
                ],
                compliance=0.02,
            )
        # Give VBD a rigid system to step, even with world-attached guides.
        builder.add_body(mass=0.0)
        builder.color()
        model = builder.finalize(device=device)
        solver = cls(model, iterations=2, tendon_material_direct=direct)
        state, out = model.state(), model.state()
        obs = solver.observables({solver.ObservableKind.TENDON_SEGMENT_TENSION})
        solver.step(state, out, None, None, 1 / 240, observables=obs)
        solver.check_tendon_material(out)
        return (
            obs.tendon_segment_tension.numpy()[:35],
            out.tendon_segment_material_length.numpy()[:35],
            solver.tendon_cone_sweep_count.numpy()[0],
        )

    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for mode in (False, True):
            with test.subTest(solver=cls.__name__, direct=mode):
                alone = run(cls, mode, False)
                mixed = run(cls, mode, True)
                np.testing.assert_allclose(mixed[0], alone[0], atol=3e-5, rtol=0)
                np.testing.assert_array_equal(mixed[1], alone[1])
                test.assertEqual(mixed[2], alone[2])


@wp.kernel(enable_backward=False)
def _try_wrap_candidate(mesh: _Mesh, trial: wp.array[float], accepted: wp.array[int]):
    lane = wp.tid()
    ok = _accept_parallel(mesh, trial, 0, 1.0 / 240.0, 0.0, 0.0, 1.0e-6, lane, 32)
    if lane == 0:
        accepted[0] = int(ok)


def test_rejected_wrap_candidate(test, device):
    """Leave slip and sub-ulp stretch untouched for a retry after a rejected CUDA projection."""
    builder = newton.ModelBuilder()
    builder.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.4, 0.0, 0.1)),
            newton.TendonGuide(
                body=-1, guide_type=newton.TendonGuideType.ROLLER, radius=0.1, axis=(0, 1, 0), wrap_split_count=6
            ),
            newton.TendonGuide(body=-1, offset=(0.1, 0.0, -0.4)),
        ],
        compliance=1.0e-8,
    )
    solver = newton.solvers.SolverXPBD(builder.finalize(device=device), iterations=1, tendon_material_direct=True)
    wrap = solver._wrap_material
    mesh = wrap.mesh
    solver.step(solver.model.state(), solver.model.state(), None, None, 1.0 / 240.0)
    # The lengths round to the same float32; the extension itself is representable.
    mesh.length.fill_(0.005)
    mesh.rest.fill_(float(np.float32(0.005)) - 1.0e-10)
    mesh.stretch.fill_(1.0e-10)
    mesh.transfer.zero_()
    original = mesh.stretch.numpy()
    for slip in (0.006, 0.0):
        with test.subTest(slip=slip):
            mesh.flow.assign([slip, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            wp.launch(
                _try_wrap_candidate, dim=32, block_dim=32, inputs=[mesh, wrap.workspace.output, mesh.ok], device=device
            )
            test.assertEqual(mesh.ok.numpy()[0], int(slip == 0.0))
            np.testing.assert_array_equal(mesh.transfer.numpy(), 0.0)
            np.testing.assert_array_equal(mesh.stretch.numpy(), original)


def test_cooperative_material_batch(test, device):
    """Count eligible tendons, including multiple tendons in the same world."""
    for eligible in (256, 257):
        b = newton.ModelBuilder(gravity=(0, 0, 0))
        end = b.add_body(xform=wp.transform(p=(0.5, 0, 0.1)), is_kinematic=True)
        for i in range(eligible + 1):
            b.add_tendon(
                [
                    newton.TendonGuide(body=-1, offset=(-0.1, 0, -0.35)),
                    newton.TendonGuide(
                        body=-1,
                        guide_type=newton.TendonGuideType.ROLLER,
                        axis=(0, 1, 0),
                        radius=0.1,
                        mu=0.35,
                        wrap_split_count=5 if i < eligible else 0,
                        material_length=0.34,
                    ),
                    newton.TendonGuide(body=end, material_length=0.48),
                ],
                compliance=0.01,
            )
        model = b.finalize(device=device)
        for direct in (False, True):
            with test.subTest(eligible=eligible, direct=direct):
                solver = newton.solvers.SolverXPBD(model, tendon_material_direct=direct)
                if direct:
                    expected = eligible if eligible <= 11 * model.device.sm_count else 0
                else:
                    expected = eligible if eligible == 256 else 0
                test.assertEqual(solver._wrap_material.parallel_count, expected)


def test_warp_material_projection(test, device):
    """Ordered sweeps and the direct stick/slip predictor agree with the serial route on reversal."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    end = b.add_body(xform=wp.transform(p=(0.5, 0, 0.1)), is_kinematic=True)
    # Mix a rigid wrap with both short and warp-sized elastic routes.
    for cells in (0, 30, 2, 5):
        b.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(-0.1, 0, -0.35)),
                newton.TendonGuide(
                    body=-1,
                    axis=(0, 1, 0),
                    radius=0.1,
                    mu=0.35,
                    wrap_split_count=cells,
                    guide_type=newton.TendonGuideType.ROLLER,
                    material_length=0.34,
                ),
                newton.TendonGuide(body=end, material_length=0.48),
            ],
            compliance=0.01,
            damping=0.3,
        )
    # The rollers share a free segment, and the first arc needs a second pass through the warp.
    first, gap, last = (length / 1.1 for length in (0.35, 0.5, 0.35))
    b.add_tendon(
        [
            newton.TendonGuide(body=-1, offset=(-0.25, 2.0, -0.35)),
            newton.TendonGuide(
                body=-1,
                offset=(0.0, 2.0, 0.0),
                axis=(0, 1, 0),
                radius=0.25,
                mu=1.5,
                guide_type=newton.TendonGuideType.ROLLER,
                wrap_split_count=33,
                material_length=first,
            ),
            newton.TendonGuide(
                body=-1,
                offset=(0.5, 2.0, 0.0),
                axis=(0, 1, 0),
                radius=0.25,
                mu=0.12,
                guide_type=newton.TendonGuideType.ROLLER,
                wrap_split_count=2,
                material_length=gap,
            ),
            newton.TendonGuide(body=end, offset=(0.25, 2.0, -0.45), material_length=last),
        ],
        compliance=0.01,
        damping=2.0,
    )
    b.color()
    model = b.finalize(device=device)
    dt = 1 / 120

    def run(cls, direct, parallel):
        s = cls(
            model,
            iterations=2,
            tendon_material_direct=direct,
            tendon_settle_tol=1e-5 if direct else 0,
            tendon_max_sweeps=8,
        )
        test.assertTrue(s._wrap_material.parallel)
        s._wrap_material.parallel = parallel
        obs = s.observables({s.ObservableKind.TENDON_SEGMENT_TENSION})
        state, out = model.state(), model.state()
        pose, velocity = state.body_q.numpy().copy(), state.body_qd.numpy().copy()
        forces, prefix, counts = [], [], []
        last = 0.0
        for move in (0.0, 0.025, 0.012, -0.008, 0.0):
            pose[end, 0] = 0.5 + move
            velocity[end, 0] = (move - last) / dt
            state.body_q.assign(pose)
            state.body_qd.assign(velocity)
            s.step(state, out, None, None, dt, observables=obs)
            s.check_tendon_material(out)
            if parallel:
                # The first route is rigid; the last exceeds the cooperative sweep limit.
                np.testing.assert_array_equal(s._wrap_material.mesh.ok.numpy(), [0, 1, 0, 1, int(direct)])
            forces.append(obs.tendon_segment_tension.numpy().copy())
            prefix.append(out._tendon_wrap_material_prefix.numpy().copy())
            counts.append(s.tendon_cone_sweep_count.numpy()[1])
            state, out = out, state
            last = move
        return np.asarray(forces), np.asarray(prefix), np.asarray(counts)

    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        for direct in (False, True):
            with test.subTest(solver=cls.__name__, direct=direct):
                force, material, count = run(cls, direct, True)
                ref_force, ref_material, ref_count = run(cls, direct, False)
                if direct:
                    np.testing.assert_allclose(force, ref_force, atol=2e-4, rtol=0)
                    np.testing.assert_allclose(material, ref_material, atol=2e-7, rtol=0)
                else:
                    # Cooperative and serial CUDA arithmetic can differ by a few float32 ULPs.
                    np.testing.assert_allclose(force, ref_force, rtol=4 * np.finfo(np.float32).eps, atol=0)
                    np.testing.assert_allclose(material, ref_material, rtol=4 * np.finfo(np.float32).eps, atol=0)
                    np.testing.assert_array_equal(count, ref_count)
                    np.testing.assert_array_equal(count, 8)


def test_automatic_wrap_resolution(test, device):
    """Size wraps in the authored pose, including extra turns, before either solver is constructed."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    roller = builder.add_body(is_kinematic=True)
    expected = []
    for deg, mu, turns, explicit, count in (
        (10, 0.8, None, None, 2),
        (30, 0.8, None, None, 2),
        (45, 1.5, None, None, 4),
        (90, 0.8, None, None, 4),
        (270, 0.8, 0, None, 9),
        (270, 1.5, 0, None, 16),
        (90, 0.001, None, None, 2),
        (90, 0.12, None, None, 2),
        (90, 1.5, None, None, 6),
        (90, 0.01, 1000, None, 32),
        (90, 0.0, 1000, None, 1),
        (270, 1.5, 0, 0, 0),
        (10, 0.8, 0, 41, 41),
    ):
        angle = np.deg2rad(deg)
        end = (-0.25 * np.cos(angle) + 0.5 * np.sin(angle), 0, 0.25 * np.sin(angle) + 0.5 * np.cos(angle))
        builder.add_tendon(
            [
                newton.TendonGuide(body=-1, offset=(-0.25, 0, -0.35)),
                newton.TendonGuide(
                    body=roller,
                    guide_type=newton.TendonGuideType.ROLLER,
                    radius=0.25,
                    axis=(0, 1, 0),
                    mu=mu,
                    initial_turns=turns,
                    wrap_split_count=explicit,
                ),
                newton.TendonGuide(body=-1, offset=end),
            ],
            compliance=0.01,
        )
        expected.extend((0, count, 0))
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.tendon_guide_wrap_split_count.numpy(), expected)
    np.testing.assert_array_equal(model.state()._tendon_wrap_split_count.numpy(), expected)


def test_automatic_wrap_bypass(test, device):
    """Size a fixed roller from the active route, skipping its initially detached neighbor."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    body = builder.add_body(is_kinematic=True)
    anchor = newton.TendonGuide(body=-1, offset=(-0.25, 0, -0.6))
    roller = newton.TendonGuide(
        body=body, guide_type=newton.TendonGuideType.ROLLER, radius=0.25, axis=(0, 1, 0), mu=0.8
    )
    bypass = newton.TendonGuide(
        body=-1,
        offset=(0.25, 0, -0.3),
        guide_type=newton.TendonGuideType.ROLLER,
        radius=0.05,
        axis=(0, 1, 0),
        mu=0.8,
        dynamic=True,
    )
    angle = np.deg2rad(30)
    end = newton.TendonGuide(
        body=-1, offset=(-0.25 * np.cos(angle) + 0.5 * np.sin(angle), 0, 0.25 * np.sin(angle) + 0.5 * np.cos(angle))
    )
    builder.add_tendon([anchor, roller, end], compliance=0.01)
    builder.add_tendon([anchor, bypass, roller, end], compliance=0.01)
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.tendon_guide_wrap_split_count.numpy(), [0, 2, 0, 0, 4, 2, 0])
    solver = newton.solvers.SolverXPBD(model)
    test.assertFalse(solver.tendon_guide_active.numpy()[4])
    np.testing.assert_allclose(np.rad2deg(solver.tendon_guide_wrap_angle.numpy()[[1, 5]]), 30, atol=1.0e-4)


def test_resizing_loaded_reversal(test, device):
    """Changing grid under load conserves material and introduces no sizeable tension or torque impulse."""
    radius, dt = 0.25, 1.0 / 120
    phase = 2 * np.pi * np.arange(480) / 480
    angle = np.deg2rad(30 + 120 * (1 - np.cos(phase)))
    left = 0.7 + 0.025 * np.sin(2 * phase) + 0.009 * np.sin(5 * phase)
    right = 1.6 - radius * (angle - angle[0])
    x = -radius * np.cos(angle) + right * np.sin(angle)
    z = radius * np.sin(angle) + right * np.cos(angle)
    spin = -0.4 * (angle - angle[0]) + 0.16 * np.sin(2 * phase)
    rates = (np.stack((left, x, z, spin)) - np.roll(np.stack((left, x, z, spin)), 1, axis=1)) / dt

    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    a = builder.add_body(xform=wp.transform(p=(-radius, 0, -left[0])), is_kinematic=True)
    rotor = builder.add_body(is_kinematic=True)
    b = builder.add_body(xform=wp.transform(p=(x[0], 0, z[0])), is_kinematic=True)
    builder.add_tendon(
        [
            newton.TendonGuide(body=a),
            newton.TendonGuide(
                body=rotor,
                guide_type=newton.TendonGuideType.ROLLER,
                radius=radius,
                axis=(0, 1, 0),
                mu=0.8,
                initial_turns=0,
                material_length=left[0] / 1.1,
            ),
            newton.TendonGuide(body=b, material_length=right[0] / 1.1),
        ],
        compliance=0.01,
        damping=2.0,
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, iterations=4, tendon_material_direct=True)
    control = newton.solvers.SolverXPBD(model, iterations=4, tendon_material_direct=True)
    # The control starts from the same accepted state but keeps its input count for this one step.
    control._wrap_material.auto = wp.zeros_like(control._wrap_material.auto)
    src, dst, twin = model.state(), model.state(), model.state()
    inventory = (left[0] + right[0] + radius * angle[0]) / 1.1
    prior = model.tendon_guide_wrap_split_count.numpy()[1]
    changes = []
    for i, phi in enumerate(spin):
        src.body_q.assign(
            np.array(
                [
                    [-radius, 0, -left[i], 0, 0, 0, 1],
                    [0, 0, 0, 0, np.sin(phi / 2), 0, np.cos(phi / 2)],
                    [x[i], 0, z[i], 0, 0, 0, 1],
                ],
                dtype=np.float32,
            )
        )
        dl, dx, dz, omega = rates[:, i]
        src.body_qd.assign(
            np.array([[0, 0, -dl, 0, 0, 0], [0, 0, 0, 0, omega, 0], [dx, 0, dz, 0, 0, 0]], dtype=np.float32)
        )
        solver.step(src, dst, None, None, dt)
        if i in (20, 120, 240):
            mesh = solver._wrap_material.mesh
            free = mesh.free.numpy()
            # Material projection and body forces must use the same damping bounds.
            np.testing.assert_allclose(mesh.damping.numpy()[free], solver.tendon_segment_active_damping.numpy())
        n = dst._tendon_wrap_split_count.numpy()[1]
        prefix = dst._tendon_wrap_material_prefix.numpy()
        material = dst.tendon_segment_material_length.numpy().sum(dtype=np.float64) + prefix[n] - prefix[0]
        test.assertAlmostEqual(material, inventory, delta=5.0e-6)
        if n != prior:
            control.step(src, twin, None, None, dt)
            control.check_tendon_material(twin)
            test.assertEqual(twin._tendon_wrap_split_count.numpy()[1], prior)
            tensions = [
                s.tendon_segment_material_tension.numpy() + s.tendon_segment_damping_tension.numpy()
                for s in (solver, control)
            ]
            difference = tensions[0] - tensions[1]
            np.testing.assert_allclose(difference, 0, rtol=0, atol=0.1)
            test.assertLess(abs(radius * (difference[1] - difference[0])), 0.025)
            changes.append(int(n - prior))
        prior = n
        src, dst = dst, src
    solver.check_tendon_material(src)
    test.assertTrue(any(d > 0 for d in changes) and any(d < 0 for d in changes))


def test_resized_wrap_history(test, device):
    """Independent trajectories, fixed neighbors, and partial resets preserve the live wrap grid."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    for fixed, ratio in ((None, 1.2), (5, None), (None, None)):
        builder.begin_world()
        body = builder.add_body(is_kinematic=True)
        builder.add_tendon(
            [
                newton.TendonGuide(body=body, offset=(-0.4, 0, 0.1)),
                newton.TendonGuide(
                    body=body,
                    guide_type=newton.TendonGuideType.ROLLER,
                    axis=(0, 1, 0),
                    radius=0.1,
                    mu=0.8,
                    wrap_split_count=fixed,
                    wrap_split_ratio=ratio,
                ),
                newton.TendonGuide(body=body, offset=(0.1, 0, -0.4)),
            ],
            compliance=0.01,
            damping=2.0,
        )
        builder.end_world()
    builder.color()
    model = builder.finalize(device=device)
    rollers = [1, 4, 7]
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = cls(model, iterations=2, tendon_material_direct=True)
        state, dst, saved = model.state(), model.state(), model.state()
        solver.step(state, dst, None, None, 1 / 120)
        solver.check_tendon_material(dst)
        saved.assign(dst)
        wrap = solver._wrap_material
        initial = saved._tendon_wrap_split_count.numpy()[rollers]
        np.testing.assert_array_equal(initial, [8, 5, 4])
        first = wrap.first.numpy()[rollers]
        old = saved._tendon_wrap_material_prefix.numpy()
        angles = dst.tendon_guide_wrap_angle.numpy()
        angles[rollers] = np.deg2rad([265, 265, 30])
        dst.tendon_guide_wrap_angle.assign(angles)
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                solver._load_tendon_history(dst)
            wp.capture_launch(capture.graph)
        else:
            solver._load_tendon_history(dst)
        n = wrap.mesh.cells.numpy()[rollers]
        # At 265 degrees the 1.2 ratio targets 22 pieces; split each of the original eight in three.
        test.assertEqual(n[0], 24)
        test.assertEqual(n[1], 5)
        test.assertLess(n[2], initial[2])
        # The first roller grew, so the following two chains moved in scratch.
        sizes = 3 + n
        np.testing.assert_array_equal(wrap.mesh.start.numpy()[:3], np.cumsum(sizes) - sizes)
        owners = wrap.mesh.law.segment_tendon.numpy()[: sum(sizes - 1)]
        np.testing.assert_array_equal(owners, np.repeat(np.arange(3), sizes - 1))
        np.testing.assert_array_equal(wrap.start.numpy()[first + n], old[first + initial])
        solver._save_tendon_history(state)
        mask = wp.array([True, False, False, False], dtype=bool, device=device)
        solver.reset(state, flags=0, world_mask=mask)
        np.testing.assert_array_equal(state._tendon_wrap_split_count.numpy()[rollers], [initial[0], 5, n[2]])
        np.testing.assert_array_equal(wrap.mesh.cells.numpy(), state._tendon_wrap_split_count.numpy())
        dst.assign(saved)
        if wp.get_device(device).is_cuda:
            wp.capture_launch(capture.graph)
        else:
            solver._load_tendon_history(dst)
        np.testing.assert_array_equal(wrap.mesh.cells.numpy()[rollers], initial)
        sizes = 3 + initial
        np.testing.assert_array_equal(wrap.mesh.end.numpy(), np.cumsum(sizes))
        np.testing.assert_array_equal(wrap.start.numpy()[first + initial], old[first + initial])


def test_refinement_at_capacity_preserves_stuck_strain(test, device):
    """Preserve a local tension peak when the wrap reaches its maximum resolution."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    body = builder.add_body(is_kinematic=True)
    builder.add_tendon(
        [
            newton.TendonGuide(body=body, offset=(-0.4, 0, 0.1)),
            newton.TendonGuide(
                body=body, guide_type=newton.TendonGuideType.ROLLER, axis=(0, 1, 0), radius=0.1, mu=7.17
            ),
            newton.TendonGuide(body=body, offset=(0.1, 0, -0.4)),
        ],
        compliance=0.01,
    )
    builder.color()
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverXPBD(model, iterations=1)
    state, dst = model.state(), model.state()
    solver.step(state, dst, None, None, 1 / 240)
    mesh = solver._wrap_material.mesh
    n = int(mesh.cells.numpy()[1])
    test.assertEqual(n, 24)
    arc = float(dst.tendon_guide_wrap_angle.numpy()[1]) * float(model.tendon_guide_radius.numpy()[1])
    model.tendon_guide_mu.assign([0, 12, 0])
    solver.notify_model_changed(newton.ModelFlags.TENDON_PROPERTIES)
    for peak in (30.0, 20.0):
        tensions = np.full(n, 20.0)
        tensions[1] = peak
        prefix = dst._tendon_wrap_material_prefix.numpy()
        prefix[0] = 0
        prefix[1 : n + 1] = np.cumsum((arc / n) / (1 + tensions / 100))
        dst._tendon_wrap_material_prefix.assign(prefix)
        solver._load_tendon_history(dst)
        actual_n = int(mesh.cells.numpy()[1])
        result = mesh.previous.numpy()[: actual_n + 1]
        test.assertEqual(result[-1], prefix[n])
        actual = 100 * (arc / (actual_n * np.diff(result)) - 1)
        test.assertAlmostEqual(float(max(actual)), peak, delta=1e-6)
        if peak == 20:
            test.assertEqual(actual_n, 32)


def test_pinhole_parallel_transfer(test, device):
    """Publish slip through every pinhole, including when a neighbouring slack route falls back."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    body = builder.add_body(is_kinematic=True)
    authored = [0.076, 0.088, 0.082, 0.094, 0.09]
    for row, material in enumerate((authored, [0.12] * 5, [0.1] * 5)):
        guides = [
            newton.TendonGuide(
                body=body,
                offset=(0.1 * i, float(row), 0),
                material_length=material[i - 1] if i else -1.0,
                guide_type=newton.TendonGuideType.ANCHOR if i in (0, 5) else newton.TendonGuideType.PINHOLE,
            )
            for i in range(6)
        ]
        builder.add_tendon(guides, compliance=0.01 if row < 2 else 0.0, damping=0.1 if row < 2 else 0.0)
    builder.color()
    model = builder.finalize(device=device)
    for cls in (newton.solvers.SolverXPBD, newton.solvers.SolverVBD):
        solver = cls(model, iterations=1, tendon_material_direct=True)
        a, z = model.state(), model.state()
        solver.step(a, z, model.control(), None, 1.0 / 120)
        solver.check_tendon_material(z)
        np.testing.assert_array_equal(solver._native_kan_ids.numpy(), [0, 1])
        lengths = z.tendon_segment_material_length.numpy().reshape(3, 5)
        np.testing.assert_allclose(lengths[0], np.mean(authored), atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.cumsum(lengths[0] - authored)[:-1],
            solver._tendon_guide_material_transfer.numpy()[1:5],
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(lengths[1], 0.12, atol=1e-6, rtol=0)
        test.assertEqual(int(solver._tendon_material_workspace.kan_ok.numpy()[0]), 1)


class TestElasticWrap(unittest.TestCase):
    def test_direct_batch_selection(self):
        """Keep sparse long routes cooperative in a crowded batch of short routes."""
        sizes = np.full(40, 7)
        sizes[[3, 38]] = 64
        ids = np.arange(1, 40)
        np.testing.assert_array_equal(_direct_parallel_ids(ids, sizes, 1), [3, 38])
        np.testing.assert_array_equal(_direct_parallel_ids(ids, sizes, 4), ids)


class TestHangingWrap(unittest.TestCase):
    pass


class TestResizingWrap(unittest.TestCase):
    pass


for function in (
    test_mixed_wrap_activation_budget,
    test_small_threaded_roller,
    test_rounded_wrap_force,
    test_refinement_at_capacity_preserves_stuck_strain,
    test_automatic_wrap_resolution,
    test_automatic_wrap_bypass,
    test_resized_wrap_history,
    test_rolling_transport,
    test_rolling_uniform_preload,
    test_packed_wrap_state,
    test_wrap_state_layout,
    test_wrap_material_budget,
    test_wrap_provisional_sweep_budget,
    test_direct_wrap_sticking_trial,
    test_wrap_sticking_trial_guards,
    test_wrap_extension_in_series,
    test_stiff_wrap_refinement,
    test_spin_then_slow_loading,
    test_long_wrap_taut_and_slack,
    test_partial_slip_loading_cycle,
    test_elastic_dynamic_release,
    test_mixed_roller_resolutions,
    test_inextensible_wrap_resolution,
    test_loaded_roller_angular_impulse,
    test_independent_routes_keep_material_policy,
):
    add_function_test(TestElasticWrap, function.__name__, function, devices=get_test_devices())


add_function_test(TestHangingWrap, "test_hanging_load_travel", test_hanging_load_travel, devices=get_test_devices())
add_function_test(
    TestResizingWrap, "test_resizing_loaded_reversal", test_resizing_loaded_reversal, devices=get_test_devices()
)


add_function_test(
    TestElasticWrap, "test_pinhole_parallel_transfer", test_pinhole_parallel_transfer, devices=get_cuda_test_devices()
)
add_function_test(
    TestElasticWrap, "test_cooperative_material_batch", test_cooperative_material_batch, devices=get_cuda_test_devices()
)
add_function_test(
    TestElasticWrap, "test_warp_material_projection", test_warp_material_projection, devices=get_cuda_test_devices()
)
add_function_test(
    TestElasticWrap, "test_rejected_wrap_candidate", test_rejected_wrap_candidate, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
