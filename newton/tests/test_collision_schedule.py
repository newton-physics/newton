# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for collision prediction horizon deadlines."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverXPBD
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


@wp.kernel
def _record_horizon(tick: wp.array[int], horizons: wp.array[float], horizon: float):
    horizons[tick[0]] = horizon


@wp.kernel
def _increment_tick(tick: wp.array[int]):
    tick[0] += 1


@wp.kernel
def _advance_velocity(tick: wp.array[int], velocities: wp.array[float], body_qd: wp.array[wp.spatial_vector]):
    tick[0] += 1
    speed = velocities[tick[0] % velocities.shape[0]]
    body_qd[0] = wp.spatial_vector(speed, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def _measure_sphere_separation(body_q: wp.array[wp.transform], minimum: wp.array[float]):
    separation = wp.transform_get_translation(body_q[0])[0] - wp.transform_get_translation(body_q[1])[0]
    minimum[0] = wp.min(minimum[0], separation)


def test_collision_schedule_horizon_deadline(test, device, external_capture=False):
    """Honor prediction deadlines despite rounded intervals and changing velocities."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    for substeps in (10, 12, 20):
        for profile in (
            "constant",
            "stationary",
            "fast",
            "slowing",
            "accelerating",
            "reversing",
            "varying",
            "overflow_then_rest",
            "accumulated_overflow",
        ):
            with test.subTest(substeps=substeps, profile=profile):
                speeds = np.full(substeps, 2.0, dtype=np.float32)
                if profile == "stationary":
                    speeds[:] = 0.0
                elif profile == "fast":
                    speeds[:] = 20.0
                elif profile == "slowing":
                    speeds[1:] = 0.02
                elif profile == "accelerating":
                    speeds[0] = 0.02
                elif profile == "reversing":
                    speeds[1::2] = -2.0
                elif profile == "varying":
                    speeds = np.random.default_rng(42).uniform(-5.0, 5.0, 2 * substeps).astype(np.float32)
                elif profile == "overflow_then_rest":
                    speeds = np.zeros(2 * substeps, dtype=np.float32)
                    speeds[0] = 20.0
                elif profile == "accumulated_overflow":
                    speeds = np.ones(substeps, dtype=np.float32)
                    speeds[4] = 8.0

                builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
                body = builder.add_body()
                builder.add_shape_sphere(body, radius=0.008)
                builder.body_qd[body] = (float(speeds[0]), 0.0, 0.0, 0.0, 0.0, 0.0)
                model = builder.finalize(device=device)
                states = (model.state(), model.state())
                pipeline = newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=0.03)
                tick = wp.zeros(1, dtype=int, device=device)
                horizons = wp.zeros(2 * substeps, dtype=float, device=device)
                velocities = wp.array(speeds, dtype=float, device=device)
                # Match device precision when travel lies on an interval boundary.
                dt = np.float32(1.0 / 60.0 / substeps)

                def collide(state, horizon, *, tick=tick, horizons=horizons):
                    del state
                    wp.launch(_record_horizon, 1, inputs=[tick, horizons, horizon], device=device)

                def step(state_in, state_out, dt, *, tick=tick, velocities=velocities):
                    del dt
                    # Isolate scheduling from solver/contact behavior using prescribed velocities.
                    wp.copy(state_out.body_q, state_in.body_q)
                    wp.launch(_advance_velocity, 1, inputs=[tick, velocities, state_out.body_qd], device=device)

                scheduler = newton.CollisionSubstepScheduler(
                    pipeline,
                    states,
                    collision_callback=collide,
                    substep_callback=step,
                    frame_dt=1.0 / 60.0,
                    substeps=substeps,
                )
                if external_capture:
                    with wp.ScopedCapture(device=device) as capture:
                        scheduler.step()
                    for _ in range(2):
                        wp.capture_launch(capture.graph)
                else:
                    for _ in range(2):
                        scheduler.step()

                test.assertEqual(int(tick.numpy()[0]), 2 * substeps)
                recorded = horizons.numpy()
                # A scalar reference locks down refresh timing and horizon selection,
                # including frame resets and switching between short/long intervals.
                expected = np.zeros_like(recorded)
                intervals = range(1, substeps + 1)
                expected_overflow = False
                for frame in range(2):
                    travel, previous_speed, deadline = 0.0, 0.0, 0
                    expected_overflow = False
                    for i in range(substeps):
                        index = frame * substeps + i
                        speed = abs(float(speeds[index % len(speeds)]))
                        relative_travel = 2.0 * speed * dt
                        if i > 0 and speed > previous_speed:
                            travel += 2.0 * (speed - previous_speed) * dt
                        accumulated_overflow = travel > 0.03
                        changed = i > 0 and speeds[index % len(speeds)] != speeds[(index - 1) % len(speeds)]
                        if i == 0 or i >= deadline or changed or travel + relative_travel > 0.03:
                            interval = max((j for j in intervals if j * relative_travel <= 0.03), default=1)
                            if changed:
                                interval = 1
                            interval = min(interval, substeps - i)
                            expected[index] = interval * dt
                            deadline = i + interval
                            travel = 0.0
                        expected_overflow |= relative_travel > 0.03 or accumulated_overflow
                        travel += relative_travel
                        previous_speed = speed
                    final_speed = abs(float(speeds[((frame + 1) * substeps) % len(speeds)]))
                    if final_speed > previous_speed:
                        travel += 2.0 * (final_speed - previous_speed) * dt
                    expected_overflow |= travel > 0.03
                np.testing.assert_allclose(recorded, expected, rtol=1e-6, atol=0.0)
                events = np.flatnonzero(recorded)
                test.assertIn(0, events)
                test.assertIn(substeps, events)
                test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), int(expected_overflow))
                for start, end in zip(events, np.append(events[1:], 2 * substeps), strict=True):
                    planned_steps = round(float(recorded[start]) / dt)
                    test.assertLessEqual(int(end - start), planned_steps, f"Expired horizon at substep {start}")
                    test.assertLessEqual(planned_steps, substeps - int(start) % substeps)
                if profile == "accumulated_overflow" and substeps == 10:
                    # Individual steps fit, but correcting prior travel exceeds the budget.
                    test.assertLess(2.0 * float(np.max(speeds)) * dt, 0.03)
                    test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 1)
                if profile == "accelerating":
                    test.assertLess(int(events[1]), substeps, "Retain travel-triggered early refreshes")
                if profile == "constant" and substeps == 10:
                    np.testing.assert_array_equal(events, [0, 4, 8, 10, 14, 18])
                elif profile == "fast":
                    np.testing.assert_array_equal(events, np.arange(2 * substeps))
                    np.testing.assert_allclose(recorded, dt, rtol=1e-6)
                elif profile == "stationary":
                    np.testing.assert_array_equal(events, [0, substeps])


def test_collision_schedule_refreshes_for_shape_acceleration(test, device):
    """Refresh for an accelerating shape even when the global maximum speed is unchanged."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    slow_body = builder.add_body()
    builder.add_shape_sphere(slow_body, radius=0.1)
    fast_body = builder.add_body()
    builder.add_shape_sphere(fast_body, radius=0.1)
    builder.body_qd[fast_body] = (10.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    model = builder.finalize(device=device)
    states = (model.state(), model.state())
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=10.0)
    tick = wp.zeros(1, dtype=int, device=device)
    horizons = wp.zeros(4, dtype=float, device=device)
    velocities = wp.array([0.0, 1.0, 1.0, 1.0], dtype=float, device=device)

    def collide(state, horizon):
        del state
        wp.launch(_record_horizon, 1, inputs=[tick, horizons, horizon], device=device)

    def step(state_in, state_out, dt):
        del dt
        wp.copy(state_out.body_q, state_in.body_q)
        wp.launch(_advance_velocity, 1, inputs=[tick, velocities, state_out.body_qd], device=device)

    scheduler = newton.CollisionSubstepScheduler(
        pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=0.04, substeps=4
    )
    scheduler.step()
    np.testing.assert_array_equal(np.flatnonzero(horizons.numpy()), [0, 1, 2])
    test.assertAlmostEqual(float(horizons.numpy()[1]), 0.01)


def test_collision_schedule_refreshes_for_velocity_changes(test, device, external_capture=False):
    """Invalidate directional predictions after slowing, reversing, or turning."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    for velocity in ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        with test.subTest(velocity=velocity):
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            body = builder.add_body()
            builder.add_shape_sphere(body, radius=0.02)
            builder.body_qd[body] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            model = builder.finalize(device=device)
            states = (model.state(), model.state())
            changed_velocity = wp.array([(*velocity, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector, device=device)
            pipeline = newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=1.0)
            tick = wp.zeros(1, dtype=int, device=device)
            horizons = wp.zeros(4, dtype=float, device=device)

            def collide(state, horizon, *, tick=tick, horizons=horizons):
                wp.launch(_record_horizon, 1, inputs=[tick, horizons, horizon], device=device)

            def step(state_in, state_out, dt, *, changed_velocity=changed_velocity, tick=tick):
                wp.copy(state_out.body_q, state_in.body_q)
                wp.copy(state_out.body_qd, changed_velocity)
                wp.launch(_increment_tick, 1, inputs=[tick], device=device)

            scheduler = newton.CollisionSubstepScheduler(
                pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=0.04, substeps=4
            )
            if external_capture:
                with wp.ScopedCapture(device=device) as capture:
                    scheduler.step()
                wp.capture_launch(capture.graph)
            else:
                scheduler.step()
            np.testing.assert_array_equal(np.flatnonzero(horizons.numpy()), [0, 1, 2])
            test.assertAlmostEqual(float(horizons.numpy()[1]), 0.01)
            test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 0)


def test_collision_schedule_ignores_visual_shapes(test, device, external_capture=False):
    """Ignore visual-only motion when selecting refreshes and reporting overflow."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    stationary = builder.add_body()
    builder.add_shape_sphere(stationary, radius=0.02)
    moving = builder.add_body()
    builder.add_shape_sphere(moving, radius=1.0, cfg=builder.ShapeConfig(has_shape_collision=False))
    builder.body_qd[moving] = (10.0, 0.0, 0.0, 0.0, 0.0, 10.0)
    model = builder.finalize(device=device)
    states = (model.state(), model.state())
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.01)
    calls = wp.zeros(1, dtype=int, device=device)

    def collide(state, horizon):
        wp.launch(_increment_tick, 1, inputs=[calls], device=device)

    def step(state_in, state_out, dt):
        wp.copy(state_out.body_q, state_in.body_q)
        wp.copy(state_out.body_qd, state_in.body_qd)

    scheduler = newton.CollisionSubstepScheduler(
        pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=0.04, substeps=10
    )
    if external_capture:
        with wp.ScopedCapture(device=device) as capture:
            scheduler.step()
        wp.capture_launch(capture.graph)
    else:
        scheduler.step()
    test.assertEqual(int(calls.numpy()[0]), 1)
    test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 0)


def test_collision_schedule_stopping_leader(test, device, external_capture=False):
    """Keep following spheres separated when the leading sphere stops at a wall."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    for substeps in (20, 100):
        with test.subTest(substeps=substeps):
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            cfg = builder.ShapeConfig(gap=0.001, margin=0.0, mu=0.0, restitution=0.0)
            builder.add_shape_box(-1, hx=0.01, hy=0.1, hz=0.1, cfg=cfg)
            for x in (-0.035, -0.085):
                body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0)))
                builder.add_shape_sphere(body, radius=0.02, cfg=cfg)
                builder.body_qd[body] = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            model = builder.finalize(device=device)
            states = (model.state(), model.state())
            solver = SolverXPBD(model, iterations=10)
            pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
            contacts = pipeline.contacts()
            minimum = wp.full(1, 1.0, dtype=float, device=device)

            def collide(state, horizon, *, pipeline=pipeline, contacts=contacts):
                pipeline.collide(state, contacts, dt=horizon)

            def step(state_in, state_out, dt, *, solver=solver, contacts=contacts, minimum=minimum):
                state_in.clear_forces()
                solver.step(state_in, state_out, None, contacts, dt)
                wp.launch(_measure_sphere_separation, 1, inputs=[state_out.body_q, minimum], device=device)

            scheduler = newton.CollisionSubstepScheduler(
                pipeline,
                states,
                collision_callback=collide,
                substep_callback=step,
                frame_dt=1.0 / 60.0,
                substeps=substeps,
            )
            # Allocate collision storage and compile kernels before capture.
            collide(states[0], 1.0 / 60.0)
            if external_capture:
                with wp.ScopedCapture(device=device) as capture:
                    scheduler.step()
                for _ in range(4):
                    wp.capture_launch(capture.graph)
            else:
                for _ in range(4):
                    scheduler.step()
            positions = states[0].body_q.numpy()[:, 0]
            test.assertGreater(float(positions[0] - positions[1]), 0.039)
            test.assertGreater(float(minimum.numpy()[0]), 0.039)
            test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 0)


def test_collision_schedule_checks_final_substep_overflow(test, device):
    """Report overflow caused by acceleration in the last solver substep."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.1)
    model = builder.finalize(device=device)
    states = (model.state(), model.state())
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=0.5)
    tick = wp.zeros(1, dtype=int, device=device)
    velocities = wp.array([0.0, 0.0, 0.6], dtype=float, device=device)

    def collide(state, horizon):
        del state, horizon

    def step(state_in, state_out, dt):
        del dt
        wp.copy(state_out.body_q, state_in.body_q)
        wp.launch(_advance_velocity, 1, inputs=[tick, velocities, state_out.body_qd], device=device)

    scheduler = newton.CollisionSubstepScheduler(
        pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=1.0, substeps=2
    )
    for speed in (0.1, 0.6):
        # Check both sides of the travel cap, including a last-substep impulse.
        velocities.assign(np.array([0.0, 0.0, speed], dtype=np.float32))
        tick.zero_()
        for state in states:
            state.body_qd.zero_()
        scheduler.step()
        test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), int(speed > 0.5))


def test_collision_schedule_preserves_integer_time_limits(test, device):
    """Accept time limits that round just below a whole substep count."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.1)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=1.0)

    for frame_dt, substeps, limit, expected_calls in (
        (3.0, 30, 0.3, 10),
        (1.0 / 60.0, 10, 1.0 / 600.0, 10),
    ):
        with test.subTest(frame_dt=frame_dt, limit=limit):
            tick = wp.zeros(1, dtype=int, device=device)

            def collide(state, horizon, *, tick=tick):
                del state, horizon
                wp.launch(_increment_tick, 1, inputs=[tick], device=device)

            def step(state_in, state_out, dt):
                del state_in, state_out, dt

            scheduler = newton.CollisionSubstepScheduler(
                pipeline,
                (model.state(), model.state()),
                collision_callback=collide,
                substep_callback=step,
                frame_dt=frame_dt,
                substeps=substeps,
                collision_dt_max=limit,
            )
            scheduler.step()
            test.assertEqual(int(tick.numpy()[0]), expected_calls)


def test_collision_schedule_nondivisor_intervals(test, device, external_capture=False):
    """Use nondivisor caps and travel horizons, truncating at frame boundaries."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    substeps = 14
    for speed, limit in ((0.0, 6.5), (0.1, None), (0.0, 28.0)):
        with test.subTest(speed=speed, limit=limit):
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            body = builder.add_body()
            builder.add_shape_sphere(body, radius=0.1)
            builder.body_qd[body] = (speed, 0.0, 0.0, 0.0, 0.0, 0.0)
            model = builder.finalize(device=device)
            states = (model.state(), model.state())
            pipeline = newton.CollisionPipeline(model, broad_phase="nxn", speculative_contact_gap_max=1.3)
            tick = wp.zeros(1, dtype=int, device=device)
            horizons = wp.zeros(2 * substeps, dtype=float, device=device)

            def collide(state, horizon, *, tick=tick, horizons=horizons):
                del state
                wp.launch(_record_horizon, 1, inputs=[tick, horizons, horizon], device=device)

            def step(state_in, state_out, dt, *, tick=tick):
                del dt
                wp.copy(state_out.body_q, state_in.body_q)
                wp.copy(state_out.body_qd, state_in.body_qd)
                wp.launch(_increment_tick, 1, inputs=[tick], device=device)

            scheduler = newton.CollisionSubstepScheduler(
                pipeline,
                states,
                collision_callback=collide,
                substep_callback=step,
                frame_dt=float(substeps),
                substeps=substeps,
                collision_dt_max=limit,
            )
            if external_capture:
                with wp.ScopedCapture(device=device) as capture:
                    scheduler.step()
                for _ in range(2):
                    wp.capture_launch(capture.graph)
            else:
                for _ in range(2):
                    scheduler.step()

            expected = np.zeros(2 * substeps, dtype=np.float32)
            if limit == 28.0:
                expected[::substeps] = substeps
            else:
                expected[[0, 6, 12, 14, 20, 26]] = [6.0, 6.0, 2.0, 6.0, 6.0, 2.0]
            np.testing.assert_array_equal(horizons.numpy(), expected)
            test.assertEqual(int(tick.numpy()[0]), 2 * substeps)
            test.assertEqual(int(scheduler.interval_overflow.numpy()[0]), 0)


@wp.kernel
def _measure_fingertip_penetration(body_q: wp.array[wp.transform], peak: wp.array[float]):
    center = wp.transform_point(body_q[0], wp.vec3(0.0, 0.08, 0.0))
    separation = wp.max(-center[0], center[0] - 0.001)
    peak[0] = wp.max(peak[0], 0.008 - separation)


def test_collision_schedule_rotating_fingertip(test, device):
    """Limit rotating fingertip overlap with a thin wall to solver-scale error."""
    for substeps, speed in ((10, 20.0), (20, 60.0)):
        with test.subTest(substeps=substeps, speed=speed):
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            cfg = builder.ShapeConfig(gap=0.001, margin=0.0, mu=0.0)
            finger = builder.add_link()
            builder.add_shape_sphere(finger, radius=0.008, xform=wp.transform(wp.vec3(0.0, 0.08, 0.0)), cfg=cfg)
            joint = builder.add_joint_revolute(
                -1,
                finger,
                axis=wp.vec3(0.0, 0.0, 1.0),
                parent_xform=wp.transform(wp.vec3(-0.04, -0.05, 0.0)),
                target_ke=0.0,
                target_kd=0.0,
                actuator_mode=newton.JointTargetMode.NONE,
                limit_lower=-10.0,
                limit_upper=10.0,
            )
            builder.add_articulation([joint])
            builder.joint_qd[0] = -speed
            builder.add_shape_box(
                -1, hx=0.0005, hy=0.15, hz=0.15, xform=wp.transform(wp.vec3(0.0005, 0.0, 0.0)), cfg=cfg
            )
            model = builder.finalize(device=device)
            newton.eval_fk(model, model.joint_q, model.joint_qd, model)
            states = (model.state(), model.state())
            pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.03)
            contacts = pipeline.contacts()
            solver = newton.solvers.SolverXPBD(model, iterations=30, rigid_contact_relaxation=0.8)
            peak = wp.zeros(1, dtype=float, device=device)

            def collide(state, horizon, *, pipeline=pipeline, contacts=contacts):
                pipeline.collide(state, contacts, dt=horizon)

            def step(state_in, state_out, dt, *, solver=solver, contacts=contacts, peak=peak):
                state_in.clear_forces()
                solver.step(state_in, state_out, None, contacts, dt)
                wp.launch(_measure_fingertip_penetration, 1, inputs=[state_out.body_q, peak], device=device)

            scheduler = newton.CollisionSubstepScheduler(
                pipeline,
                states,
                collision_callback=collide,
                substep_callback=step,
                frame_dt=1.0 / 60.0,
                substeps=substeps,
            )
            for _ in range(3):
                scheduler.step()
            test.assertLess(float(peak.numpy()[0]), 0.0001)


class TestCollisionSchedule(unittest.TestCase):
    """Test collision deadlines and their effect on thin-wall contact."""


@wp.kernel
def _advance_prescribed_motion(
    body_q_in: wp.array[wp.transform],
    body_qd_in: wp.array[wp.spatial_vector],
    body_q_out: wp.array[wp.transform],
    body_qd_out: wp.array[wp.spatial_vector],
    dt: float,
    rotating: bool,
):
    pose = body_q_in[0]
    velocity = body_qd_in[0]
    position = wp.transform_get_translation(pose) + wp.spatial_top(velocity) * dt
    rotation = wp.transform_get_rotation(pose)
    if rotating:
        rotation = wp.mul(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), dt), rotation)
    else:
        velocity = wp.spatial_vector(0.0, 0.0, -1.0, 0.0, 0.0, 0.0)
    body_q_out[0] = wp.transform(position, rotation)
    body_qd_out[0] = velocity


def test_collision_schedule_explicit_motion(test, device, external_capture=False):
    """Track disabled explicit-pair participants and ignore unlisted moving shapes."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    cfg = builder.ShapeConfig(gap=0.0, margin=0.0, has_shape_collision=False)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.15)))
    sphere = builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.body_qd[body] = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    unlisted = builder.add_body(xform=wp.transform(wp.vec3(10.0, 0.0, 0.0)))
    builder.add_shape_sphere(unlisted, radius=0.1)
    builder.body_qd[unlisted] = (1000.0, 0.0, 0.0, 0.0, 0.0, 1000.0)
    ground = builder.add_ground_plane(cfg=builder.ShapeConfig(gap=0.0, margin=0.0))
    model = builder.finalize(device=device)
    states = model.state(), model.state()
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        shape_pairs_filtered=wp.array([(sphere, ground)], dtype=wp.vec2i, device=device),
        speculative_contact_gap_max=0.2,
    )
    contacts = pipeline.contacts()
    calls = wp.zeros(1, dtype=int, device=device)

    def collide(state, horizon):
        pipeline.collide(state, contacts, dt=horizon)
        wp.launch(_increment_tick, 1, inputs=[calls], device=device)

    def step(state_in, state_out, dt):
        wp.copy(state_out.body_q, state_in.body_q)
        wp.copy(state_out.body_qd, state_in.body_qd)
        wp.launch(
            _advance_prescribed_motion,
            1,
            inputs=[state_in.body_q, state_in.body_qd, state_out.body_q, state_out.body_qd, dt, False],
            device=device,
        )

    schedule = newton.CollisionSubstepScheduler(
        pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=0.1, substeps=8
    )
    if external_capture:
        with wp.ScopedCapture(device=device) as capture:
            schedule.step()
        wp.capture_launch(capture.graph)
    else:
        schedule.step()
    test.assertEqual(int(schedule.interval_overflow.numpy()[0]), 0)
    test.assertGreater(int(calls.numpy()[0]), 1)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_collision_schedule_empty_variants(test, device, external_capture=False):
    """Ignore empty variant rows and track them again after live selection."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    empty = newton.ModelBuilder()
    empty.add_body()
    sphere = newton.ModelBuilder()
    sphere.add_shape_sphere(sphere.add_body(), radius=0.1)
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    body = builder.add_body()
    builder.add_body_variants(body, [empty, sphere])
    builder.body_qd[body] = (100.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    states = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", speculative_contact_gap_max=0.01)
    contacts = pipeline.contacts()
    calls = wp.zeros(1, dtype=int, device=device)

    def collide(state, horizon):
        pipeline.collide(state, contacts, dt=horizon)
        wp.launch(_increment_tick, 1, inputs=[calls], device=device)

    def step(state_in, state_out, dt):
        wp.copy(state_out.body_q, state_in.body_q)
        wp.copy(state_out.body_qd, state_in.body_qd)

    schedule = newton.CollisionSubstepScheduler(
        pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=0.04, substeps=4
    )
    if external_capture:
        with wp.ScopedCapture(device=device) as capture:
            schedule.step()
    for choice in (0, 1, 0):
        model.select_body_variants(wp.array([choice], dtype=wp.int32, device=device))
        calls.zero_()
        if external_capture:
            wp.capture_launch(capture.graph)
        else:
            schedule.step()
        test.assertEqual(int(calls.numpy()[0]), 4 if choice else 1)
        test.assertEqual(int(schedule.interval_overflow.numpy()[0]), choice)
        test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]) > 0, bool(choice))


def test_collision_schedule_constant_rotation(test, device, external_capture=False):
    """Retain a mesh's newly approaching vertices under a constant angular velocity."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    cfg = builder.ShapeConfig(gap=0.0, margin=0.0)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.001)))
    builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.05, 0.05, 1.0), cfg=cfg)
    builder.body_qd[body] = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device)
    states = model.state(), model.state()
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", reduce_contacts=False, speculative_contact_gap_max=10.0
    )
    contacts = pipeline.contacts()
    tick = wp.zeros(1, dtype=int, device=device)
    horizons = wp.zeros(8, dtype=float, device=device)

    def collide(state, horizon):
        pipeline.collide(state, contacts, dt=horizon)
        wp.launch(_record_horizon, 1, inputs=[tick, horizons, horizon], device=device)

    def step(state_in, state_out, dt):
        wp.launch(
            _advance_prescribed_motion,
            1,
            inputs=[state_in.body_q, state_in.body_qd, state_out.body_q, state_out.body_qd, dt, True],
            device=device,
        )
        wp.launch(_increment_tick, 1, inputs=[tick], device=device)

    schedule = newton.CollisionSubstepScheduler(
        pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=float(np.pi - 0.05), substeps=8
    )
    if external_capture:
        with wp.ScopedCapture(device=device) as capture:
            schedule.step()
        wp.capture_launch(capture.graph)
    else:
        schedule.step()
    np.testing.assert_allclose(horizons.numpy(), float(np.pi - 0.05) / 8, rtol=1e-6)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    pose = states[0].body_q.numpy()[0]
    transform = wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:]))
    shape_body = model.shape_body.numpy()
    heights = []
    for side in (0, 1):
        shapes = getattr(contacts, f"rigid_contact_shape{side}").numpy()[:count]
        points = getattr(contacts, f"rigid_contact_point{side}").numpy()[:count]
        heights.extend(
            float(wp.transform_point(transform, wp.vec3(point))[2])
            for shape, point in zip(shapes, points, strict=True)
            if shape_body[shape] == body
        )
    test.assertLess(min(heights), 0.0, "Cached witnesses missed the mesh's new contacting vertices")
    test.assertEqual(int(schedule.interval_overflow.numpy()[0]), 0)


for name, function in (
    ("empty_variants", test_collision_schedule_empty_variants),
    ("explicit_motion", test_collision_schedule_explicit_motion),
    ("constant_rotation", test_collision_schedule_constant_rotation),
    ("velocity_changes", test_collision_schedule_refreshes_for_velocity_changes),
    ("visual_shapes", test_collision_schedule_ignores_visual_shapes),
    ("stopping_leader", test_collision_schedule_stopping_leader),
):
    add_function_test(TestCollisionSchedule, f"test_collision_schedule_{name}", function, devices=get_test_devices())
    add_function_test(
        TestCollisionSchedule,
        f"test_collision_schedule_{name}_capture",
        function,
        devices=get_cuda_test_devices(),
        external_capture=True,
    )


add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_horizon_deadline",
    test_collision_schedule_horizon_deadline,
    devices=get_test_devices(),
)
add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_horizon_deadline_capture",
    test_collision_schedule_horizon_deadline,
    devices=get_cuda_test_devices(),
    external_capture=True,
)


add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_rotating_fingertip",
    test_collision_schedule_rotating_fingertip,
    devices=get_test_devices(),
)
add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_refreshes_for_shape_acceleration",
    test_collision_schedule_refreshes_for_shape_acceleration,
    devices=get_test_devices(),
)
add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_checks_final_substep_overflow",
    test_collision_schedule_checks_final_substep_overflow,
    devices=get_test_devices(),
)
add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_preserves_integer_time_limits",
    test_collision_schedule_preserves_integer_time_limits,
    devices=get_test_devices(),
)

add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_nondivisor_intervals",
    test_collision_schedule_nondivisor_intervals,
    devices=get_test_devices(),
)
add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_nondivisor_intervals_capture",
    test_collision_schedule_nondivisor_intervals,
    devices=get_cuda_test_devices(),
    external_capture=True,
)


def test_collision_schedule_gravity_reserve(test, device, external_capture=False):
    """Keep resting and falling bodies supported when gravity invalidates predictions."""
    if external_capture and not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    for height, speed in ((0.105, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, 50.0)):
        with test.subTest(height=height, speed=speed):
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, -9.81))
            builder.rigid_gap = 0.0
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height)))
            builder.add_shape_sphere(body, radius=0.1)
            builder.add_ground_plane()
            builder.body_qd[body] = (speed, 0.0, 0.0, 0.0, 0.0, 0.0)
            model = builder.finalize(device=device)
            states = (model.state(), model.state())
            pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
            contacts = pipeline.contacts()
            solver = SolverXPBD(model, iterations=5)
            calls = wp.zeros(1, dtype=int, device=device)

            def collide(state, horizon, *, calls=calls, pipeline=pipeline, contacts=contacts):
                wp.launch(_increment_tick, 1, inputs=[calls], device=device)
                pipeline.collide(state, contacts, dt=horizon)

            def step(state_in, state_out, dt, *, solver=solver, contacts=contacts):
                state_in.clear_forces()
                solver.step(state_in, state_out, None, contacts, dt)

            schedule = newton.CollisionSubstepScheduler(
                pipeline,
                states,
                collision_callback=collide,
                substep_callback=step,
                frame_dt=1.0 / 60.0,
                substeps=20,
            )
            pipeline.collide(states[0], contacts, dt=1.0 / 60.0)
            graph = None
            if external_capture:
                with wp.ScopedCapture(device=device) as capture:
                    schedule.step()
                graph = capture.graph
            for _ in range(5):
                if graph is None:
                    schedule.step()
                else:
                    wp.capture_launch(graph)
                test.assertEqual(int(schedule.interval_overflow.numpy()[0]), 0)
                test.assertGreaterEqual(float(states[0].body_q.numpy()[0, 2]), 0.099)
            count = int(calls.numpy()[0])
            test.assertGreater(count, 5)
            test.assertLessEqual(count, 100)


add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_gravity_reserve",
    test_collision_schedule_gravity_reserve,
    devices=get_test_devices(),
)
add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_gravity_reserve_capture",
    test_collision_schedule_gravity_reserve,
    devices=get_cuda_test_devices(),
    external_capture=True,
)


def test_collision_schedule_reserve_scope(test, device, mesh_ground=False):
    """Keep ordinary velocity admission for approaching and coherently moving shapes."""
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.rigid_gap = 0.0
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.101)))
    builder.add_shape_sphere(body, radius=0.1)
    builder.body_qd[body] = (0.1, 0.0, -0.1, 0.0, 0.0, 0.0)
    for x in (0.5, 0.701):
        parallel_body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.101)))
        builder.add_shape_sphere(parallel_body, radius=0.1)
        builder.body_qd[parallel_body] = (0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
    if mesh_ground:
        mesh = newton.Mesh(
            vertices=np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32),
            indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
        )
        builder.add_shape_mesh(-1, mesh=mesh)
    else:
        builder.add_ground_plane()
    model = builder.finalize(device=device)
    states = (model.state(), model.state())
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
    contacts = pipeline.contacts()
    solver = SolverXPBD(model, iterations=1)

    def pairs():
        count = int(contacts.rigid_contact_count.numpy()[0])
        return set(
            zip(
                contacts.rigid_contact_shape0.numpy()[:count],
                contacts.rigid_contact_shape1.numpy()[:count],
                strict=True,
            )
        )

    pipeline.collide(states[0], contacts, dt=1.0 / 60.0)
    expected_pairs = pairs()
    test.assertTrue(expected_pairs)

    def collide(state, horizon):
        pipeline.collide(state, contacts, dt=horizon)

    def step(state_in, state_out, dt):
        solver.step(state_in, state_out, None, contacts, dt)

    schedule = newton.CollisionSubstepScheduler(
        pipeline,
        states,
        collision_callback=collide,
        substep_callback=step,
        frame_dt=1.0 / 60.0,
        substeps=2,
    )
    schedule.step()
    test.assertEqual(pairs(), expected_pairs)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shapes = np.concatenate(
        (contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count])
    )
    test.assertNotIn(1, shapes, "Parallel motion must not consume scheduled contact rows")
    test.assertNotIn(2, shapes, "Coherently moving neighbors must not consume scheduled contact rows")
    np.testing.assert_array_equal(model.shape_gap.numpy(), 0.0)
    test.assertGreaterEqual(float(states[0].body_q.numpy()[0, 2]), 0.099)


add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_reserve_scope",
    test_collision_schedule_reserve_scope,
    devices=get_test_devices(),
)


add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_reserve_mesh",
    test_collision_schedule_reserve_scope,
    devices=get_test_devices(),
    mesh_ground=True,
)


def _box_mesh(half: float, device) -> newton.Mesh:
    corners = np.array(
        [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], dtype=np.float32
    )
    faces = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ],
        dtype=np.int32,
    )
    mesh = newton.Mesh(corners, faces.flatten())
    mesh.build_sdf(max_resolution=32, narrow_band_range=(-0.02, 0.05), margin=0.01, device=device)
    return mesh


def test_collision_schedule_captures_mesh_mesh_sdf(test, device):
    """Record a schedule whose collision pass runs mesh-mesh SDF contacts in a conditional body.

    Conditional graph bodies cannot allocate memory, so the mesh-mesh block-offset scans must use
    preallocated scratch. The recorded frame must find the same contacts as an eager one.
    """
    if not wp.is_conditional_graph_supported():
        test.skipTest("CUDA graph capture requires conditional graph support")
    mesh = _box_mesh(0.05, device)
    counts = []
    for capture in (False, True):
        builder = newton.ModelBuilder(gravity=wp.vec3(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.002)
        builder.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.05)), mesh=mesh, cfg=cfg)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.151)))
        builder.add_shape_mesh(body, mesh=mesh, cfg=cfg)
        model = builder.finalize(device=device)
        states = (model.state(), model.state())
        pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.05)
        contacts = pipeline.contacts()
        solver = SolverXPBD(model, iterations=4)

        def collide(state, horizon, pipeline=pipeline, contacts=contacts):
            pipeline.collide(state, contacts, dt=horizon)

        def step(state_in, state_out, dt, solver=solver, contacts=contacts):
            state_in.clear_forces()
            solver.step(state_in, state_out, None, contacts, dt)

        schedule = newton.CollisionSubstepScheduler(
            pipeline, states, collision_callback=collide, substep_callback=step, frame_dt=1.0 / 60.0, substeps=2
        )
        if capture:
            with wp.ScopedCapture(device=device) as recording:
                schedule.step()
            wp.capture_launch(recording.graph)
        else:
            schedule.step()
        counts.append(int(contacts.rigid_contact_count.numpy()[0]))
    test.assertGreater(counts[0], 0)
    test.assertEqual(counts[1], counts[0])


add_function_test(
    TestCollisionSchedule,
    "test_collision_schedule_captures_mesh_mesh_sdf",
    test_collision_schedule_captures_mesh_mesh_sdf,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
