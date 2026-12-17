# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction patches, anchors, directions and friction modes of SolverSteel."""

import itertools
import math
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.friction import FRICTION_PAIR_CUDA, coupled_contact_cuda
from newton._src.solvers.steel.friction_patches import (
    _pose_motion,
    finish_patch_impulses,
    link_patch_rows,
    seed_patch_impulses,
)
from newton._src.solvers.steel.kernels import (
    MF_META_ROW_TYPE_BITS,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    compute_mf_effective_mass_and_rhs,
    compute_mf_velocity_rhs,
    compute_world_contact_bias,
    compute_world_contact_velocity_bias,
)
from newton._src.solvers.steel.solver_steel import (
    _colored_staging_supported,
    _get_pgs_solve_mf_gs_kernel,
)
from newton.solvers import SolverSteel
from newton.tests.steel._fixtures import (
    _DEVICE,
    _SQUEEZE_SOLVER,
    COLORED_VARIANTS,
    _build_v_jaws,
    _patch_fixture,
    fixture,
    select_colored_variant,
    set_torsion_radius,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _response_options(response):
    """Return the solver options of a contact response; ``"colored"`` is the colored sweep of ``"propagation"``."""
    if response == "colored":
        return {"solve_mode": "colored", "articulated_contact_response": "propagation"}
    return {"articulated_contact_response": response}


def _run_squeeze(tilt_deg, steps, dt=0.005, matching="latest", substeps=1, device=None, **solver_kwargs):
    """Return the object's z drift relative to the jaws [m] (positive = up), the solver and the state."""
    model, jaws, box = _build_v_jaws(tilt_deg, device=device)
    kwargs = dict(_SQUEEZE_SOLVER)
    kwargs.update(solver_kwargs)
    solver = newton.solvers.SolverSteel(model, **kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn", contact_matching=matching)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    rel = []
    for _ in range(steps):
        pipeline.collide(s0, contacts)
        for _sub in range(substeps):
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, dt / substeps)
            s0, s1 = s1, s0
        bq = s0.body_q.numpy()
        rel.append(bq[box][2] - bq[jaws[0]][2])
    rel = np.asarray(rel)
    settle = int(0.5 / dt)
    return rel[-1] - rel[settle], solver, s0


def _build_incline(theta_deg: float, mu: float):
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.rigid_gap = 0.005
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.radians(theta_deg)))
    # A static slab on the world body is the incline.
    b.add_shape_box(
        -1,
        hx=2.0,
        hy=0.5,
        hz=0.05,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), rot),
        cfg=newton.ModelBuilder.ShapeConfig(mu=mu),
    )
    n = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    box = b.add_body(xform=wp.transform(n * (0.05 + 0.0002), rot), label="box")
    b.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=mu))
    model = b.finalize()
    return model, box, rot


def _run_incline(steps: int, dt: float, **solver_kwargs):
    theta, mu = 30.0, 0.3
    model, box, _rot = _build_incline(theta, mu)
    solver = newton.solvers.SolverSteel(model, iterations=32, baumgarte=0.05, **solver_kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, broad_phase="nxn", contact_matching="latest")
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    for _ in range(steps):
        pipeline.collide(s0, contacts)
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
    v = s0.body_qd.numpy()[box][:3]
    down_slope = np.array([np.cos(np.radians(theta)), 0.0, -np.sin(np.radians(theta))])
    return float(np.dot(v, down_slope)), float(np.linalg.norm(v - np.dot(v, down_slope) * down_slope)), solver, contacts


def _mesh_incline_model(mus):
    """Boxes released on 15-degree static mesh slabs, one world per friction coefficient.

    Each slab's top face is two triangles whose shared diagonal runs under the box, so the box's footprint
    gets redundant contacts. Returns the model and the down-slope direction.
    """
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), float(np.radians(15.0)))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    for mu in mus:
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        world.add_shape_mesh(
            -1,
            mesh=newton.Mesh.create_box(1.0, 0.1, 0.025, compute_inertia=False),
            xform=wp.transform(wp.vec3(0.0), rot),
            cfg=newton.ModelBuilder.ShapeConfig(mu=mu, restitution=0.0),
        )
        start = wp.quat_rotate(rot, wp.vec3(-0.3, 0.0, 0.025 + 0.04 + 0.0005))
        box = world.add_body(xform=wp.transform(start, rot))
        world.add_shape_box(box, hx=0.05, hy=0.05, hz=0.04, cfg=newton.ModelBuilder.ShapeConfig(mu=mu, density=500.0))
        builder.add_world(world)
    return builder.finalize(), -np.array(wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0)))


def _run_mesh_incline(model, seconds: float, dt: float, iterations: int):
    """Step the inclines with friction patches; return per-step body poses and velocities, and the solver."""
    solver = newton.solvers.SolverSteel(model, iterations=iterations, friction_anchor_beta=0.2)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    steps, bodies = round(seconds / dt), model.body_count
    poses = wp.empty(steps * bodies, dtype=wp.transform)
    velocities = wp.empty(steps * bodies, dtype=wp.spatial_vector)
    for step in range(steps):
        pipeline.collide(s0, contacts)
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
        wp.copy(poses, s0.body_q, dest_offset=step * bodies, count=bodies)
        wp.copy(velocities, s0.body_qd, dest_offset=step * bodies, count=bodies)
    return poses.numpy().reshape(steps, bodies, 7), velocities.numpy().reshape(steps, bodies, 6), solver


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionAnchors(unittest.TestCase):
    def test_explicit_opt_out_keeps_friction_rows_velocity_only(self):
        """Preserve velocity-only rows and omit anchor state with ``friction_anchor_beta=0``."""
        model, _jaws, _box = _build_v_jaws(5.0)
        solver = newton.solvers.SolverSteel(model, **_SQUEEZE_SOLVER, friction_anchor_beta=0.0)
        self.assertFalse(solver._friction_anchors_enabled)
        self.assertFalse(hasattr(solver._friction_patches, "fixed_normal"))
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn")
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        for _ in range(40):
            pipeline.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, 0.005)
            s0, s1 = s1, s0
        self.assertEqual(float(np.abs(solver._friction_patches.view.phi.numpy()).max()), 0.0)
        row_type = solver._row_type.numpy()
        friction = row_type == PGS_CONSTRAINT_TYPE_FRICTION
        self.assertGreater(int(friction.sum()), 0)
        self.assertEqual(float(np.abs(solver._phi.numpy()[friction]).max()), 0.0)

    def test_anchors_do_not_require_contact_matching(self):
        """Keep patch history owned by the solver, independently of collision matching."""
        model, _jaws, _box = _build_v_jaws(5.0)
        solver = newton.solvers.SolverSteel(model, **_SQUEEZE_SOLVER, friction_anchor_beta=0.2)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=256)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        solver.step(state, model.state(), model.control(), contacts, 0.005)

    def test_anchors_stop_tangential_drift_of_a_held_box(self):
        """Bound tangential drift in a tilted pinch while leaving flat-jaw behavior unaffected."""
        steps = int(3.0 / 0.005)
        drift_off, _, _ = _run_squeeze(5.0, steps, friction_anchor_beta=0.0)
        drift_on, solver_on, _ = _run_squeeze(5.0, steps, friction_anchor_beta=0.05)
        drift_on_02, _, _ = _run_squeeze(5.0, steps, friction_anchor_beta=0.2)
        self.assertGreater(
            abs(drift_off), 5.0e-4, f"tilted pinch should leak drift without anchors, got {drift_off:.2e} m"
        )
        self.assertLess(
            abs(drift_on),
            0.03 * abs(drift_off),
            f"anchored pinch (beta 0.05) drifted {drift_on:.2e} m vs {drift_off:.2e} m",
        )
        self.assertLess(abs(drift_on_02), 2.0e-5, f"anchored pinch (beta 0.2) drifted {drift_on_02:.2e} m")
        # The held contacts are anchored (not sliding) at the end of the hold.
        valid = solver_on._friction_patches.current.valid.numpy()
        self.assertGreater(int(valid.sum()), 0)
        # Sticky matching replays body-local witness points; anchors must still hold.
        drift_sticky, _, _ = _run_squeeze(5.0, steps, matching="sticky", friction_anchor_beta=0.2)
        self.assertLess(abs(drift_sticky), 2.0e-5, f"anchored pinch (sticky matching) drifted {drift_sticky:.2e} m")
        # Two solver substeps per collision pass: anchors map one to one on the reused
        # contact buffer instead of through its stale match index.
        drift_sub, _, _ = _run_squeeze(5.0, steps, substeps=2, friction_anchor_beta=0.2)
        self.assertLess(abs(drift_sub), 2.0e-5, f"anchored pinch with 2 substeps per collide drifted {drift_sub:.2e} m")
        flat_off, _, _ = _run_squeeze(0.0, steps, friction_anchor_beta=0.0)
        flat_on, _, _ = _run_squeeze(0.0, steps, friction_anchor_beta=0.05)
        self.assertLess(
            abs(flat_on), 0.03 * abs(drift_off), f"anchored flat pinch drifted {flat_on:.2e} m vs {drift_off:.2e} m"
        )
        self.assertLess(abs(flat_on), 5.0e-5, f"anchored flat pinch drifted {flat_on:.2e} m")
        self.assertLess(abs(flat_off), 0.25 * abs(drift_off))

    def test_anchors_hold_a_pinched_box_at_a_coarse_timestep(self):
        """Hold the tilted pinch at 60 Hz without re-anchoring below the Baumgarte equilibrium separation."""
        dt = 1.0 / 60.0
        drift, solver, _ = _run_squeeze(5.0, int(3.0 / dt), dt=dt, friction_anchor_beta=0.05)
        self.assertLess(abs(drift), 1.0e-3, f"anchored pinch at 60 Hz drifted {drift:.2e} m")
        sources = solver._friction_patches.current.source.numpy()
        self.assertGreater(int((sources >= 0).sum()), 0, "anchors were re-created instead of carried")

    def test_anchors_do_not_oppose_genuine_sliding(self):
        """Release saturated anchors on a 30-degree incline and preserve sliding acceleration."""
        dt, steps = 0.005, 200
        v_off, _lat_off, _, _ = _run_incline(steps, dt, friction_anchor_beta=0.0)
        v_on, lat_on, solver, contacts = _run_incline(steps, dt, friction_anchor_beta=0.2)
        g, th, mu = 9.81, np.radians(30.0), 0.3
        v_ref = g * (np.sin(th) - mu * np.cos(th)) * steps * dt
        self.assertGreater(v_off, 0.5 * v_ref)
        self.assertAlmostEqual(v_on, v_off, delta=0.05 * v_ref)
        self.assertLess(lat_on, 1.0e-3)
        # Every loaded contact slid this step, so its anchor was dropped.
        n = int(contacts.rigid_contact_count.numpy()[0])
        if n > 0:
            self.assertEqual(int(solver._friction_patches.current.valid.numpy()[:n].sum()), 0)

    def test_anchors_release_on_a_sliding_mesh_footprint(self):
        """Slide down a mesh incline at the Coulomb acceleration when the footprint has redundant contacts."""
        dt, mu = 1.0 / 120.0, 0.25
        model, down_slope = _mesh_incline_model([mu])
        _, velocities, _ = _run_mesh_incline(model, 2.0, dt, iterations=32)
        speed = velocities[:, 0, :3] @ down_slope
        t = dt * np.arange(1, len(speed) + 1)
        window = t > 0.5
        accel = np.polyfit(t[window], speed[window], 1)[0]
        theta = np.radians(15.0)
        expected = 9.81 * (np.sin(theta) - mu * np.cos(theta))
        self.assertAlmostEqual(accel, expected, delta=0.01 * expected)

    def test_anchors_hold_near_the_cone_on_a_mesh_incline(self):
        """Hold boxes that need 95 to 99% of their Coulomb budget on a mesh incline, within bounded creep.

        At 8 and 12 iterations and 240 Hz the boxes hold and carry their anchors. A coarser step can release a
        near-cone anchor during the landing; the accepted creep there is bounded.
        """
        demands = (0.95, 0.97, 0.99)
        model, down_slope = _mesh_incline_model([np.tan(np.radians(15.0)) / demand for demand in demands])
        # (iterations, rate [Hz], measured window after 0.5 s [s], creep bound [m])
        for iterations, rate, window, bound in (
            (8, 240, 0.5, 1.0e-5),
            (12, 240, 0.5, 1.0e-5),
            (8, 120, 1.0, 6.0e-4),
        ):
            dt = 1.0 / rate
            poses, _, solver = _run_mesh_incline(model, 0.5 + window, dt, iterations)
            creep = (poses[-1, :, :3] - poses[round(0.5 / dt) - 1, :, :3]) @ down_slope
            for demand, distance in zip(demands, creep, strict=True):
                with self.subTest(iterations=iterations, rate=rate, demand=demand):
                    self.assertLess(abs(distance), bound)
            if bound > 1.0e-5:
                continue
            anchors = solver._friction_patches.view.weight.numpy() > 0.0
            boxes = solver._friction_patches.current.body_a.numpy()
            sources = solver._friction_patches.current.source.numpy()
            valid = solver._friction_patches.current.valid.numpy()
            for box, demand in enumerate(demands):
                with self.subTest(iterations=iterations, rate=rate, demand=demand):
                    held = anchors & (boxes == box)
                    self.assertTrue(held.any())
                    self.assertTrue((sources[held] >= 0).all())
                    self.assertTrue((valid[held] != 0).all())

    def test_row_builders_store_anchor_separation_per_route(self):
        """Store raw separation in dense rows and gain-scaled separation in free-body rows."""
        beta = 0.3

        def check(model, solver_kwargs, steps=120):
            solver = newton.solvers.SolverSteel(model, friction_anchor_beta=beta, **solver_kwargs)
            self.assertEqual(solver.friction_anchor_beta, beta)
            pipeline = newton.CollisionPipeline(
                model, rigid_contact_max=256, broad_phase="nxn", contact_matching="latest"
            )
            contacts = pipeline.contacts()
            s0, s1 = model.state(), model.state()
            control = model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(steps):
                pipeline.collide(s0, contacts)
                s0.clear_forces()
                solver.step(s0, s1, control, contacts, 0.005)
                s0, s1 = s1, s0
            n = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(n, 0)
            fa = solver._friction_patches.view.phi.numpy()[:n]
            slot = solver._contact_slot.numpy()[:n]
            path = solver._contact_path.numpy()[:n]
            checked = {0: 0, 1: 0}
            for c in range(n):
                if slot[c] < 0 or path[c] < 0:
                    continue
                if path[c] == 0:
                    rt, ph = solver._row_type.numpy()[0], solver._phi.numpy()[0]
                    if rt[slot[c] + 1] != PGS_CONSTRAINT_TYPE_FRICTION:
                        continue
                    np.testing.assert_allclose(ph[slot[c] + 1 : slot[c] + 3], fa[c], rtol=1.0e-6, atol=1.0e-9)
                else:
                    ph, rt = solver._mf_phi.numpy()[0], solver._mf_row_type.numpy()[0]
                    if rt[slot[c] + 1] != PGS_CONSTRAINT_TYPE_FRICTION:
                        continue
                    np.testing.assert_allclose(ph[slot[c] + 1 : slot[c] + 3], beta * fa[c], rtol=1.0e-5, atol=1.0e-9)
                checked[int(path[c])] += 1
            return checked

        # Dense rows: articulated jaws against a free box.
        model, _, _ = _build_v_jaws(5.0)
        self.assertGreater(check(model, _SQUEEZE_SOLVER)[0], 0)
        # Free-body rows: a free box resting on a static slab.
        model, _, _ = _build_incline(0.0, 0.5)
        self.assertGreater(check(model, {"iterations": 16, "baumgarte": 0.05})[1], 0)

    def test_graph_capture_replays(self):
        """Capture and replay two steps with device-side anchor history under a CUDA graph."""
        model, jaws, box = _build_v_jaws(5.0)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.05, **_SQUEEZE_SOLVER)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn", contact_matching="latest")
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)

        def step():
            nonlocal s0, s1
            pipeline.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, 0.005)
            s0, s1 = s1, s0

        for _ in range(4):
            step()
        with wp.ScopedCapture(device=model.device) as capture:
            step()
            step()
        for _ in range(200):
            wp.capture_launch(capture.graph)
        bq = s0.body_q.numpy()
        self.assertTrue(np.all(np.isfinite(bq)))
        self.assertLess(abs(bq[box][2] - bq[jaws[0]][2]), 0.01)


def _position_rhs(family: str, *, phi, baumgarte, friction_anchor_beta, dt, device):
    """Position-solve RHS of one world with rows ``[CONTACT, FRICTION, FRICTION]``.

    ``phi`` holds what the row builders store: raw separation for dense rows, and
    gain-premultiplied separation for free-body rows.
    """
    count = wp.array([3], dtype=wp.int32, device=device)
    row_type = wp.array(
        [[PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]],
        dtype=wp.int32,
        device=device,
    )
    phi_arr = wp.array([list(phi)], dtype=wp.float32, device=device)

    def zeros3():
        return wp.zeros((1, 3), dtype=wp.float32, device=device)

    def zero_jacobian():
        return wp.zeros((1, 3, 6), dtype=wp.float32, device=device)

    neg1 = wp.full((1, 3), -1, dtype=wp.int32, device=device)
    rhs = zeros3()
    if family == "dense":
        wp.launch(
            compute_world_contact_bias,
            dim=1,
            inputs=[count, phi_arr, row_type, zeros3(), baumgarte, friction_anchor_beta, 1.0, 1.0, dt],
            outputs=[rhs, zeros3()],
            device=device,
        )
    else:
        wp.launch(
            compute_mf_effective_mass_and_rhs,
            dim=3,
            inputs=[
                count,
                neg1,
                neg1,
                zero_jacobian(),
                zero_jacobian(),
                wp.zeros((1,), dtype=wp.spatial_matrix, device=device),
                phi_arr,
                row_type,
                zeros3(),
                zeros3(),
                0,
                wp.array([-1], dtype=wp.int32, device=device),
                wp.array([0], dtype=wp.int32, device=device),
                wp.zeros((1,), dtype=wp.float32, device=device),
                wp.full((1, 3), wp.inf, dtype=wp.float32, device=device),
                1.0e-6,
                baumgarte,
                1.0,
                dt,
                1.0,
                3,
            ],
            outputs=[zeros3(), zero_jacobian(), zero_jacobian(), rhs, zeros3()],
            device=device,
        )
    return rhs.numpy()[0], count, row_type, phi_arr


def _build_two_world_free_model(device):
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = template.add_joint_free(parent=-1, child=body)
    template.add_articulation([joint])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(template, 2)
    return builder.finalize(device=device)


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionAnchorKernels(unittest.TestCase):
    """Kernel-level checks of the anchor bookkeeping."""

    def test_rhs_bias_matches_on_every_row_family_and_vanishes_in_velocity_pass(self):
        """Apply equal positional bias on all row families and drop it in velocity-only passes."""
        device = "cuda:0"
        baumgarte, fa_beta, dt = 0.05, 0.3, 0.005
        phi_n, e0, e1 = -2.0e-3, 1.0e-4, -2.5e-4
        expect_pos = np.array([baumgarte * phi_n / dt, fa_beta * e0 / dt, fa_beta * e1 / dt], dtype=np.float32)
        dense, count, row_type, phi_dense = _position_rhs(
            "dense", phi=[phi_n, e0, e1], baumgarte=baumgarte, friction_anchor_beta=fa_beta, dt=dt, device=device
        )
        np.testing.assert_allclose(dense, expect_pos, rtol=1.0e-5)
        free, _, _, phi_free = _position_rhs(
            "free",
            phi=[phi_n, fa_beta * e0, fa_beta * e1],
            baumgarte=baumgarte,
            friction_anchor_beta=fa_beta,
            dt=dt,
            device=device,
        )
        np.testing.assert_allclose(free, expect_pos, rtol=1.0e-5)

        # The velocity-only iterations drop every position bias, including the anchors'.
        zeros3 = wp.zeros((1, 3), dtype=wp.float32, device=device)
        velocity = wp.zeros((1,), dtype=wp.float32, device=device)
        rhs = wp.zeros((1, 3), dtype=wp.float32, device=device)
        wp.launch(
            compute_world_contact_velocity_bias,
            dim=3,
            inputs=[
                count,
                3,
                wp.zeros((1,), dtype=wp.int32, device=device),
                phi_dense,
                row_type,
                zeros3,
                zeros3,
                velocity,
                velocity,
                wp.zeros((1, 1), dtype=wp.int32, device=device),
                wp.zeros((1, 3, 1), dtype=wp.float32, device=device),
                dt,
            ],
            outputs=[rhs],
            device=device,
        )
        np.testing.assert_allclose(rhs.numpy()[0], 0.0, atol=1.0e-9)
        neg1 = wp.full((1, 3), -1, dtype=wp.int32, device=device)
        rhs.fill_(1.0)
        wp.launch(
            compute_mf_velocity_rhs,
            dim=3,
            inputs=[
                count,
                neg1,
                neg1,
                wp.zeros((1, 3, 6), dtype=wp.float32, device=device),
                wp.zeros((1, 3, 6), dtype=wp.float32, device=device),
                wp.zeros((1, 1), dtype=wp.int32, device=device),
                phi_free,
                row_type,
                zeros3,
                zeros3,
                0,
                dt,
                velocity,
                velocity,
                3,
            ],
            outputs=[rhs],
            device=device,
        )
        np.testing.assert_allclose(rhs.numpy()[0], 0.0, atol=1.0e-9)

    def test_reset_clears_anchor_history_full_and_masked(self):
        """Drop carried anchors of selected worlds on reset, including without warm starting."""
        device = "cuda:0"
        model = _build_two_world_free_model(device)
        solver = newton.solvers.SolverSteel(
            model,
            friction_anchor_beta=0.2,
            articulation_constraint_max=4,
            free_body_constraint_max=4,
        )
        self.assertFalse(solver.contact_warmstart)
        previous = solver._friction_patches.previous
        n = previous.valid.shape[0]
        body_world = model.body_world.numpy()
        bodies = np.arange(n, dtype=np.int32) % model.body_count
        worlds = body_world[bodies]
        previous.body_a.assign(bodies)
        previous.body_b.fill_(-1)
        for mask, expect_cleared in (
            (None, (True, True)),
            ((True, False, False), (True, False)),
            ((False, True, False), (False, True)),
            ((False, False, True), (False, False)),
        ):
            previous.valid.fill_(1)
            wm = None if mask is None else wp.array(mask, dtype=wp.bool, device=device)
            solver.reset(model.state(), wm)
            valid = previous.valid.numpy()
            for world, cleared in enumerate(expect_cleared):
                sel = valid[worlds == world]
                np.testing.assert_array_equal(sel, 0 if cleared else 1, err_msg=f"mask={mask} world={world}")


def _slide(
    device, beta, mesh, angle, articulated=False, *, locked_tangent=False, response="immediate", mode="fixed_normal"
):
    """Slide a symmetric, explicitly massed box under a force above the friction limit.

    Returns the final planar velocity, the push direction and the capacity status.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, gap=0.0, restitution=0.0)
    builder.add_shape_box(-1, hx=2.0, hy=2.0, hz=0.05, xform=wp.transform((0, 0, -0.05)), cfg=cfg)
    inertia = np.diag([(0.2**2 + 0.05**2) / 12] * 2 + [2 * 0.2**2 / 12]).astype(np.float32)
    add_body = builder.add_link if articulated else builder.add_body
    body = add_body(xform=wp.transform((0, 0, 0.025)), mass=1.0, inertia=wp.mat33(inertia), lock_inertia=True)
    if articulated:
        joint = builder.add_joint_d6(
            parent=-1,
            child=body,
            parent_xform=wp.transform((0, 0, 0.025)),
            linear_axes=[
                newton.ModelBuilder.JointDofConfig(axis=axis)
                for axis in ((newton.Axis.X, newton.Axis.Z) if locked_tangent else newton.Axis)
            ],
        )
        builder.add_articulation([joint])
    if mesh:
        builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.1, 0.1, 0.025), cfg=cfg)
    else:
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.025, cfg=cfg)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(
        model,
        friction_anchor_beta=beta,
        iterations=64,
        cfm=0.0 if locked_tangent else 1.0e-6,
        free_body_constraint_max=128,
        articulation_constraint_max=32,
        **_response_options(response),
        friction_mode=mode,
    )
    solver._rigid_body_angular_damping.zero_()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=128, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state, next_state = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    direction = np.array([np.cos(angle), np.sin(angle)])
    force = np.zeros((1, 6), dtype=np.float32)
    force[0, :2] = direction * 1.2 * 0.3 * 9.81
    hz = 240
    for step in range(hz // 5 + hz // 2):
        state.clear_forces()
        if step >= hz // 5:
            state.body_f.assign(force)
        pipeline.collide(state, contacts)
        solver.step(state, next_state, control, contacts, 1.0 / hz)
        state, next_state = next_state, state
    return state.body_qd.numpy()[0, :2], direction, solver.constraint_overflow.numpy()


def test_articulated_sliding_direction(test, device):
    """Preserve the sliding direction of an articulated box on the dense rows."""
    velocity, direction, overflow = _slide(device, 0.2, False, np.pi / 4, articulated=True)
    np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
    test.assertFalse(overflow.any())


def test_locked_tangent_preserves_other_friction_direction(test, device):
    """Retain friction along a slider when its first tangent has zero response."""
    for beta in (0.0, 0.2):
        with test.subTest(beta=beta):
            velocity, direction, overflow = _slide(device, beta, False, 0.0, articulated=True, locked_tangent=True)
            np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
            test.assertFalse(overflow.any())


def _solve_contact_block(device, tangent_mass, rhs, initial, capacity=32):
    """Sweep one contact's normal and two tangent rows once through the fused matrix-free kernel.

    The world has three DOFs whose rows are the unit Jacobians ``J = I`` with responses
    ``Y = M`` (``M[0, 0] = 1``, tangent block ``tangent_mass``), so the rows see the
    Delassus matrix ``M``. The starting velocity ``M @ initial`` is consistent with the
    initial impulses, as after a warm start.
    """
    matrix = np.eye(3, dtype=np.float32)
    matrix[1:3, 1:3] = tangent_mass
    J = np.zeros((1, capacity, 3), dtype=np.float32)
    Y = np.zeros((1, capacity, 3), dtype=np.float32)
    J[0, :3] = np.eye(3)
    Y[0, :3] = matrix
    row_type = np.full((1, capacity), -1, dtype=np.int32)
    row_type[0, :3] = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    parents = np.full((1, capacity), -1, dtype=np.int32)
    parents[0, 1:3] = 0
    rhs_rows = np.zeros((1, capacity), dtype=np.float32)
    rhs_rows[0, :3] = rhs
    diag = np.zeros((1, capacity), dtype=np.float32)
    diag[0, :3] = np.diag(matrix)
    impulses_np = np.zeros((1, capacity), dtype=np.float32)
    impulses_np[0, :3] = initial
    impulses = wp.array(impulses_np, dtype=float, device=device)
    v_out = wp.array((matrix @ np.asarray(initial, dtype=np.float32)).astype(np.float32), dtype=float, device=device)
    kernel = _get_pgs_solve_mf_gs_kernel(
        capacity, 1, 3, wp.get_device(device).arch, has_dense_velocity_limit_rows=False, shared_metadata=True
    )
    wp.launch_tiled(
        kernel,
        dim=[1],
        inputs=[
            wp.array([3], dtype=int, device=device),
            wp.array([[0, 1, 2]], dtype=int, device=device),
            wp.array(rhs_rows, dtype=float, device=device),
            wp.array(diag, dtype=float, device=device),
            impulses,
            wp.array(J, dtype=float, device=device),
            wp.array(Y, dtype=float, device=device),
            wp.array(row_type, dtype=int, device=device),
            wp.array(parents, dtype=int, device=device),
            wp.full((1, capacity), 0.3, dtype=float, device=device),
            # Drive-row parameters: no drive rows.
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(5)),
            wp.zeros((1,), dtype=int, device=device),
            wp.zeros((1,), dtype=int, device=device),
            wp.zeros((1, 4), dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            # Compliance coefficients: no compliant rows.
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            # Nesterov momentum history: off.
            wp.zeros((1, 1), dtype=float, device=device),
            1,
            1.0,
            0,
            0,
            0,
            0,
            0,
        ],
        outputs=[v_out],
        block_dim=32,
        device=device,
    )
    return impulses.numpy()[0, :3]


def test_unequal_tangent_masses(test, device):
    """Solve sticking and sliding blocks with rotated, unequal tangent masses in one sweep."""
    for angle, small_eigenvalue in (
        (0.0, 1.0),
        (0.37, 1.0),
        (1.1, 1.0),
        (0.37, 0.0),
        (0.0, 0.0),
        (0.0, 1.0e-4),
        (0.0, 1.0e-6),
        (0.0, 1.0e-8),
    ):
        for regime in ("sticking", "sliding", "fixed", "weak_sliding", "sliding_fixed"):
            if regime == "weak_sliding" and small_eigenvalue == 0.0:
                continue
            sliding = regime in ("sliding", "weak_sliding", "sliding_fixed")
            with test.subTest(angle=angle, small_eigenvalue=small_eigenvalue, regime=regime):
                rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                tangent_mass = (rotation @ np.diag([small_eigenvalue, 7.0]) @ rotation.T).astype(np.float32)
                direction = np.array([0.6, 0.8])
                expected = -(0.3 if sliding else 0.1) * direction
                if regime == "fixed":
                    expected = np.array([0.125, 0.0])
                velocity = 2.0 * direction if sliding else np.zeros(2)
                if regime == "weak_sliding":
                    # A tiny positive KKT multiplier still requires a boundary impulse.
                    velocity = small_eigenvalue * direction
                rhs = np.array([-1.0, *(velocity - tangent_mass @ expected)], dtype=np.float32)
                initial = np.zeros(3, dtype=np.float32)
                if regime in ("fixed", "sliding_fixed"):
                    # The installed velocity M @ initial carries these impulses.
                    initial[:] = [1.0, *expected]
                if regime == "fixed":
                    # Power-of-two impulses make the row residual exactly zero.
                    rhs[1:3] = -(tangent_mass @ expected)
                actual = _solve_contact_block(device, tangent_mass, rhs, initial)
                if regime in ("fixed", "sliding_fixed"):
                    np.testing.assert_allclose(actual, initial, rtol=0.0, atol=1.0e-6)
                elif small_eigenvalue == 0.0 and not sliding:
                    # A singular sticking block has multiple impulse solutions.
                    np.testing.assert_allclose(tangent_mass @ actual[1:] + rhs[1:3], 0.0, atol=1.0e-6)
                    test.assertLessEqual(float(np.linalg.norm(actual[1:])), 0.300001)
                else:
                    np.testing.assert_allclose(actual, [1.0, *expected], atol=1.0e-6)


def test_sliding_direction(test, device):
    """Oppose sliding in every direction for analytic and mesh boxes, with and without patches."""
    for beta in (0.0, 0.2):
        for mesh in (False, True):
            for angle in (0.0, np.pi / 6, np.pi / 4, 2 * np.pi / 3):
                with test.subTest(beta=beta, mesh=mesh, angle=angle):
                    velocity, direction, overflow = _slide(device, beta, mesh, angle)
                    np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
                    test.assertFalse(overflow.any())


class TestSteelFrictionDirection(unittest.TestCase):
    pass


devices = get_cuda_test_devices()


for _fn in (
    test_articulated_sliding_direction,
    test_locked_tangent_preserves_other_friction_direction,
    test_unequal_tangent_masses,
    test_sliding_direction,
):
    add_function_test(TestSteelFrictionDirection, _fn.__name__, _fn, devices=devices)


MODES = ("fixed_normal", "bisection", "bisection_desaxce", "coulomb_newton")


DT = 1.0 / 240.0


G = 9.81


def _box_on_slope(device, slope_angle, mu, articulated, half_extents=(0.1, 0.1, 0.1), rotating=False):
    """A box on the ground under gravity tilted by ``slope_angle``, free or on a D6 joint.

    The D6 joint has three prismatic axes, and three revolute axes as well when ``rotating``.
    """
    builder = newton.ModelBuilder(gravity=(G * np.sin(slope_angle), 0.0, -G * np.cos(slope_angle)))
    builder.default_shape_cfg.mu = mu
    hx, hy, hz = half_extents
    xform = wp.transform(wp.vec3(0.0, 0.0, hz), wp.quat_identity())
    if articulated:
        link = builder.add_link(xform=xform)
        builder.add_shape_box(link, hx=hx, hy=hy, hz=hz)
        axis = newton.ModelBuilder.JointDofConfig
        axes = [axis(axis=newton.Axis.X), axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)]
        joint = builder.add_joint_d6(
            -1, link, linear_axes=axes, angular_axes=list(axes) if rotating else [], parent_xform=xform
        )
        builder.add_articulation([joint])
    else:
        body = builder.add_body(xform=xform)
        builder.add_shape_box(body, hx=hx, hy=hy, hz=hz)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def _slide_friction_mode(device, mode, slope_angle, mu, articulated, steps=120):
    """Return the box's final body velocity and height."""
    model = _box_on_slope(device, slope_angle, mu, articulated)
    solver = SolverSteel(model, iterations=32, friction_mode=mode, friction_anchor_beta=0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    return state_0.body_qd.numpy()[0], float(state_0.body_q.numpy()[0, 2])


def test_every_mode_holds_inside_the_cone(test, device):
    """Hold a free and an articulated box at rest inside the friction cone in every mode."""
    for articulated in (False, True):
        for mode in MODES:
            with test.subTest(articulated=articulated, mode=mode):
                velocity, height = _slide_friction_mode(device, mode, slope_angle=0.3, mu=0.5, articulated=articulated)
                test.assertLess(float(np.abs(velocity).max()), 1.0e-3)
                test.assertAlmostEqual(height, 0.1, delta=1.0e-3)


def test_coupled_modes_hold_near_the_cone_boundary(test, device):
    """Hold a slab at 97% of its friction limit, free and on a six-axis D6 joint.

    A contact off the center of mass has an anisotropic tangent block; each bisection probe must minimize the
    tangent quadratic on the friction disk, since scaling the sticking impulse onto it lets the slab slide away.
    """
    mu, ratio, steps = 0.5, 0.97, 240
    for articulated in (False, True):
        for mode in MODES:
            with test.subTest(articulated=articulated, mode=mode):
                model = _box_on_slope(
                    device, math.atan(ratio * mu), mu, articulated, half_extents=(0.12, 0.08, 0.06), rotating=True
                )
                solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                state_0, state_1 = model.state(), model.state()
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
                start = state_0.body_q.numpy()[0, :3].copy()
                control = model.control()
                for _ in range(steps):
                    pipeline.collide(state_0, contacts)
                    solver.step(state_0, state_1, control, contacts, DT)
                    state_0, state_1 = state_1, state_0
                slip = float(np.linalg.norm(state_0.body_q.numpy()[0, :3] - start))
                test.assertLess(slip, 1.0e-3)


def test_sliding_follows_each_modes_coulomb_update(test, device):
    """Slide outside the friction cone at ``g (sin a - mu cos a)``, the exact sliding acceleration, in every mode.

    The de Saxce bias also lifts a sliding free body off the ground.
    """
    slope_angle, mu, steps = 0.6, 0.3, 120
    expected = G * (np.sin(slope_angle) - mu * np.cos(slope_angle)) * steps * DT
    results = {}
    for articulated in (False, True):
        for mode in MODES:
            results[(articulated, mode)] = _slide_friction_mode(device, mode, slope_angle, mu, articulated, steps)
    for articulated in (False, True):
        for mode in MODES:
            with test.subTest(articulated=articulated, mode=mode):
                velocity, height = results[(articulated, mode)]
                test.assertAlmostEqual(float(velocity[0]), expected, delta=0.005 * expected)
                if articulated or mode != "bisection_desaxce":
                    test.assertAlmostEqual(height, 0.1, delta=1.0e-3)
    # The de Saxce bias raises the normal target velocity of a sliding free-body contact.
    test.assertAlmostEqual(results[(False, "bisection")][1], 0.1, delta=1.0e-4)
    test.assertGreater(results[(False, "bisection_desaxce")][1], 0.1 + 1.0e-3)
    test.assertGreater(float(results[(False, "bisection_desaxce")][0][2]), 1.0e-3)


def test_modes_select_distinct_kernels(test, device):
    """Build one matrix-free kernel per mode and keep the default kernel's name."""
    model = _box_on_slope(device, 0.3, 0.5, articulated=False)
    names = set()
    for mode in MODES:
        solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
        name = solver._pgs_solve_mf_gs_kernel.key
        test.assertEqual(mode == "fixed_normal", not name.endswith(mode), name)
        names.add(name)
    test.assertEqual(len(names), len(MODES))


def test_unsupported_combinations_raise(test, device):
    """Reject the options the non-default modes do not implement."""
    model = _box_on_slope(device, 0.3, 0.5, articulated=True)
    with test.assertRaisesRegex(ValueError, "friction_mode"):
        SolverSteel(model, friction_mode="bad")
    for mode in MODES[1:]:
        with test.subTest(mode=mode):
            # An omitted friction_anchor_beta selects point friction, with a warning.
            with test.assertWarnsRegex(newton.NewtonWarning, "point friction"):
                solver = SolverSteel(model, friction_mode=mode)
            test.assertEqual(solver.friction_anchor_beta, 0.0)
            with test.assertRaisesRegex(ValueError, "friction_mode='fixed_normal'"):
                SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.2)
            set_torsion_radius(model, 0.01)
            with test.assertRaisesRegex(ValueError, "friction_mode='fixed_normal'"):
                SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
            set_torsion_radius(model, 0.0)
            with test.assertRaisesRegex(ValueError, "friction_mode"):
                SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, contact_compliance=True)
            with test.assertRaisesRegex(NotImplementedError, "friction_mode"):
                SolverSteel(model, friction_mode=mode, articulated_contact_response="propagation")
            if mode != "coulomb_newton":
                with test.assertRaisesRegex(ValueError, "contact_warmstart"):
                    SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, contact_warmstart=True)


def test_sparse_factors_require_the_current_mode(test, device):
    """Select sparse mass factors only for the default friction update."""
    builder = newton.ModelBuilder()
    root = builder.add_link()
    builder.add_shape_box(root, hx=0.1, hy=0.1, hz=0.1)
    joints = [builder.add_joint_revolute(-1, root, axis=newton.Axis.Z)]
    for side in (-1.0, 1.0):
        leg = builder.add_link()
        builder.add_shape_box(leg, hx=0.05, hy=0.05, hz=0.05)
        joints.append(
            builder.add_joint_revolute(
                root, leg, axis=newton.Axis.Y, parent_xform=wp.transform(wp.vec3(side * 0.2, 0, 0), wp.quat_identity())
            )
        )
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    test.assertIsNotNone(SolverSteel(model, friction_anchor_beta=0.0)._sparse_mass_matrix_size)
    for mode in MODES[1:]:
        with test.subTest(mode=mode):
            solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
            test.assertIsNone(solver._sparse_mass_matrix_size)


# Coulomb Newton blocks whose finite root search ends below zero load; each exact root is a small positive
# normal impulse. Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_ZERO_LOAD_BLOCKS = {
    # Accepted by the tolerance test; the exact normal impulse is 4.3e-7.
    "accepted": (
        *(-1.7825292e-06, -2.6880344e-04, -4.4534505e-04),
        *(1.0999996, 3.4405608, 4.0508217, 26.797076, 23.640803, 28.558773),
        0.58055231,
    ),
    # Fast sliding against a tiny approach: the root lies past the bracket; the exact normal impulse is 6.7e-11.
    "unbracketed": (-1.0e-10, -1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 1.0),
}


_COLORED_BLOCK_SOLVE = """
    const float* b = block.data;
    float n, t1, t2;
    contact_block_solve(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], 0.0f, b[9], b[10], b[11], b[12], n, t1, t2);
    out.data[0] = n;
    out.data[1] = t1;
    out.data[2] = t2;
#endif
"""


@wp.func_native(
    "#if defined(__CUDA_ARCH__)\n" + FRICTION_PAIR_CUDA + coupled_contact_cuda("coulomb_newton") + _COLORED_BLOCK_SOLVE
)
def _coulomb_newton_block_native(block: wp.array[float], out: wp.array[float]): ...


@wp.func_native(
    "#if defined(__CUDA_ARCH__)\n" + FRICTION_PAIR_CUDA + coupled_contact_cuda("bisection") + _COLORED_BLOCK_SOLVE
)
def _bisection_block_native(block: wp.array[float], out: wp.array[float]): ...


@wp.func_native(
    "#if defined(__CUDA_ARCH__)\n"
    + FRICTION_PAIR_CUDA
    + coupled_contact_cuda("bisection_desaxce")
    + _COLORED_BLOCK_SOLVE
)
def _bisection_desaxce_block_native(block: wp.array[float], out: wp.array[float]): ...


@wp.kernel
def _coulomb_newton_block_kernel(block: wp.array[float], out: wp.array[float]):
    _coulomb_newton_block_native(block, out)


@wp.kernel
def _bisection_block_kernel(block: wp.array[float], out: wp.array[float]):
    _bisection_block_native(block, out)


@wp.kernel
def _bisection_desaxce_block_kernel(block: wp.array[float], out: wp.array[float]):
    _bisection_desaxce_block_native(block, out)


_COLORED_BLOCK_KERNELS = {
    "coulomb_newton": _coulomb_newton_block_kernel,
    "bisection": _bisection_block_kernel,
    "bisection_desaxce": _bisection_desaxce_block_kernel,
}


def _colored_block(device, block, friction_mode="coulomb_newton"):
    """Solve one block with the colored sweep's ``contact_block_solve``; omitted old impulses are zero."""
    out = wp.zeros(3, dtype=float, device=device)
    padded = np.zeros(13, dtype=np.float32)
    padded[: len(block)] = block
    wp.launch(
        _COLORED_BLOCK_KERNELS[friction_mode],
        dim=1,
        inputs=[wp.array(padded, dtype=float, device=device), out],
        device=device,
    )
    return out.numpy()


def _mf_block(device, block, friction_mode="coulomb_newton"):
    """Solve one free-body contact block with the matrix-free kernel's coupled update; omitted old impulses are zero.

    Unit Jacobians ``J = e_i`` with responses ``M^-1 J^T = G e_i`` give the rows the Delassus block ``G``, and the
    body's velocity is ``u``. The contact row has no diagonal, so only the coupled update moves it.
    """
    u, (g_nn, g_nt1, g_nt2, g_11, g_12, g_22), mu = block[:3], block[3:9], block[9]
    delassus = np.array([[g_nn, g_nt1, g_nt2], [g_nt1, g_11, g_12], [g_nt2, g_12, g_22]], dtype=np.float32)
    J = np.zeros((1, 4, 6), dtype=np.float32)
    J[0, :3, :3] = np.eye(3)
    response = np.zeros((1, 4, 6), dtype=np.float32)
    response[0, :3, :3] = delassus
    meta = np.zeros((1, 4, 4), dtype=np.int32)
    meta[0, :3, 0] = 0xFFFF  # dof_a 0, no body b
    meta[0, :3, 1] = np.array([0.0, 1.0, 1.0], dtype=np.float32).view(np.int32)
    row_types = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    meta[0, :3, 3] = np.array(row_types, dtype=np.int64) | (
        np.array([-1, 0, 0], dtype=np.int64) << MF_META_ROW_TYPE_BITS
    )
    old = np.zeros(4, dtype=np.float32)
    old[: len(block) - 10] = block[10:13]
    impulses = wp.array([old], dtype=float, device=device)
    velocity = np.zeros(6, dtype=np.float32)
    velocity[:3] = u
    kernel = _get_pgs_solve_mf_gs_kernel(
        1,
        4,
        6,
        wp.get_device(device).arch,
        has_dense_velocity_limit_rows=False,
        shared_metadata=True,
        friction_mode=friction_mode,
    )
    wp.launch_tiled(
        kernel,
        dim=[1],
        inputs=[
            wp.zeros((1,), dtype=int, device=device),
            wp.array([np.arange(6)], dtype=int, device=device),
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(3)),
            *(wp.zeros((1, 1, 6), dtype=float, device=device) for _ in range(2)),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(6)),
            wp.array([3], dtype=int, device=device),
            wp.array([3], dtype=int, device=device),
            wp.array(meta.reshape(1, 16), dtype=int, device=device),
            impulses,
            wp.array(J, dtype=float, device=device),
            wp.zeros((1, 4, 6), dtype=float, device=device),
            wp.array(response, dtype=float, device=device),
            wp.zeros((1, 4, 6), dtype=float, device=device),
            wp.full((1, 4), mu, dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.ones((1, 4), dtype=float, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 4), dtype=float, device=device),
            # Nesterov momentum history: off.
            wp.zeros((1, 1), dtype=float, device=device),
            1,
            1.0,
            0,
            0,
            0,
            0,
            0,
        ],
        outputs=[wp.array(velocity, dtype=float, device=device)],
        block_dim=32,
        device=device,
    )
    return impulses.numpy()[0, :3]


def test_coulomb_newton_normal_impulse_stays_nonnegative(test, device):
    """Keep the coupled Coulomb Newton normal impulse at or above zero where the root search ends below zero load."""
    for name, block in _ZERO_LOAD_BLOCKS.items():
        for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
            with test.subTest(block=name, route=route):
                normal, *tangent = solve(device, np.array(block, dtype=np.float32))
                test.assertGreaterEqual(normal, 0.0)
                test.assertLessEqual(float(np.linalg.norm(tangent)), block[9] * normal * (1.0 + 1.0e-6))


# Contact blocks whose sticking impulse leaves the friction disk along an anisotropic tangent block.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_SLIDING_BLOCKS = {
    "decoupled": (-0.5, 1.0, 0.3, 1.0, 0.0, 0.0, 1.0, 0.6, 0.5, 0.5),
    "coupled": (-0.5, 0.8, -0.4, 1.2, 0.3, -0.2, 0.9, -0.5, 0.6, 0.6),
}


def _disk_minimizer(tangent_block, velocity, radius):
    """Minimize ``0.5 x^T A x + velocity^T x`` over ``|x| <= radius`` in float64."""
    eigenvalues, basis = np.linalg.eigh(tangent_block)
    rotated = -basis.T @ velocity
    # A singular block skips the direct solve; the shifted search below also reaches its interior minimizer.
    if eigenvalues.min() > 0.0 and np.linalg.norm(rotated / eigenvalues) <= radius:
        return basis @ (rotated / eigenvalues)
    lo, hi = 0.0, np.linalg.norm(rotated) / radius
    for _ in range(200):
        alpha = 0.5 * (lo + hi)
        lo, hi = (alpha, hi) if np.linalg.norm(rotated / (eigenvalues + alpha)) > radius else (lo, alpha)
    return basis @ (rotated / (eigenvalues + hi))


def _bisection_reference(block, desaxce, bias_slip=None):
    """The normal impulse whose disk-minimizing tangent pair zeroes the normal velocity, in float64.

    The de Saxce bias takes the slip the solve starts from, ``bias_slip``, by default the slip at zero impulse.
    """
    u_n, u_t, (g_nn, *g_nt), (g_11, g_12, g_22), mu = block[0], np.array(block[1:3]), block[3:6], block[6:9], block[9]
    g_nt, tangent_block = np.array(g_nt), np.array([[g_11, g_12], [g_12, g_22]])
    target = mu * np.linalg.norm(u_t if bias_slip is None else bias_slip) if desaxce else 0.0

    def solve(normal):
        tangent = _disk_minimizer(tangent_block, u_t + g_nt * normal, mu * normal)
        return u_n + g_nn * normal + g_nt @ tangent - target, tangent

    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if solve(mid)[0] < 0.0 else (lo, mid)
    return np.array([hi, *solve(hi)[1]])


def _first_load_reference(block, desaxce):
    """The frictionless load and its disk-minimizing tangent pair, which a jammed search without a root keeps."""
    u_n, u_t, (g_nn, *g_nt), (g_11, g_12, g_22), mu = block[0], np.array(block[1:3]), block[3:6], block[6:9], block[9]
    normal = ((mu * np.linalg.norm(u_t) if desaxce else 0.0) - u_n) / g_nn
    tangent = _disk_minimizer(np.array([[g_11, g_12], [g_12, g_22]]), u_t + np.array(g_nt) * normal, mu * normal)
    return np.array([normal, *tangent])


def _singular_tangent_block(block):
    """Whether the colored sweep treats ``block``'s tangent block as singular and keeps its contact row's load."""
    return block[6] * block[8] - block[7] ** 2 <= 1.0e-6 * (block[6] + block[8]) ** 2


def _with_normal_impulse(block, normal):
    """``block`` with the normal impulse ``normal`` already applied, as the colored sweep's contact row leaves it."""
    return _with_impulses(block, normal, 0.0, 0.0)


def _with_impulses(block, normal, tangent1, tangent2):
    """``block`` with the impulses ``(normal, tangent1, tangent2)`` already applied."""
    g_nn, g_nt1, g_nt2, g_11, g_12, g_22 = block[3:9]
    delassus = np.array([[g_nn, g_nt1, g_nt2], [g_nt1, g_11, g_12], [g_nt2, g_12, g_22]], dtype=np.float64)
    velocity = np.array(block[:3], dtype=np.float64) + delassus @ np.array([normal, tangent1, tangent2])
    return (*velocity, *block[3:10], normal, tangent1, tangent2)


def _after_contact_row(block, tangent1, tangent2):
    """``block`` with the tangent impulses applied and the unbiased load the colored sweep's contact row solves."""
    normal = max(-(block[0] + block[4] * tangent1 + block[5] * tangent2) / block[3], 0.0)
    return _with_impulses(block, normal, tangent1, tangent2)


def test_bisection_solves_the_tangent_pair_on_the_disk(test, device):
    """Match the bisection modes' coupled update to the disk minimizer at the root normal impulse."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _SLIDING_BLOCKS.items():
            expected = _bisection_reference(block, mode == "bisection_desaxce")
            for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
                with test.subTest(mode=mode, block=name, route=route):
                    result = solve(device, np.array(block, dtype=np.float32), mode)
                    np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# An ill-conditioned block whose coupled sticking solution lies well inside the cone, reached from nonzero impulses.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu, old impulses (normal, tangent 1, tangent 2).
_ILL_CONDITIONED_STICKING_BLOCK = (
    *(25.8318977356, -25.1314468384, 32.4639778137),
    *(28.9735565186, -27.5162124634, 35.8052368164, 26.2391510010, -34.0760879517, 44.3519554138),
    1.08889448643,
    *(0.362457841635, -0.0915545076132, 0.380765765905),
)


def test_bisection_leaves_an_ill_conditioned_sticking_contact_at_rest(test, device):
    """Reach the sticking solution of an ill-conditioned block: the contact's velocity ends at zero."""
    block = np.array(_ILL_CONDITIONED_STICKING_BLOCK, dtype=np.float32)
    g_nn, g_nt1, g_nt2, g_11, g_12, g_22 = block[3:9].astype(np.float64)
    delassus = np.array([[g_nn, g_nt1, g_nt2], [g_nt1, g_11, g_12], [g_nt2, g_12, g_22]])
    for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
        with test.subTest(route=route):
            result = solve(device, block, "bisection").astype(np.float64)
            velocity = block[:3].astype(np.float64) + delassus @ (result - block[10:13].astype(np.float64))
            test.assertLess(float(np.abs(velocity).max()), 1.0e-3)


# Blocks whose tangent impulse cancels the normal one and sticks at every load, so no load zeroes u_n.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_JAMMED_BLOCKS = {
    "singular": (-0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.2),
    "near_singular": (-0.5, 0.0, 0.0, 1.0000005, 1.0, 0.0, 1.0, 0.0, 1.0, 1.2),
    # Sticking pairs exactly on the cone, with a regular and a rank-one tangent block.
    "on_the_cone": (-1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0),
    "rank_one_on_the_cone": (-1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
    # A rank-one jam that also slips off its axis: the disk solve has no root at any load.
    "rank_one_slipping_off_axis": (-1.0, 0.0, 0.1, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # The same jam slipping just slower than its limit: the residual tends to -1.85e-5 and never reaches zero.
    "rank_one_slipping_under_its_limit": (-0.001, 0.0, 0.0017, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # The residual tends to -1.04e-3 of the gap, below float32 rounding of its terms past 1e4 times the first load.
    "rank_one_slipping_near_its_limit": (-1.0, 0.0, 1.7303188, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # Near rank one, the second tangent eigenvalue bounds the off-axis impulse: the residual peaks below zero.
    "near_rank_one_slipping": (-0.001, 0.0, 0.001733, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-6, 2.0),
    # Regular near-singular blocks: the probe sticks again only at a load near 1e4 times the frictionless one.
    "stiff_slipping_off_axis": (-1.0, 0.0, 0.1, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-5, 2.0),
    "stiffer_slipping_off_axis": (-1.0, 0.0, 0.1, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-4, 2.0),
    "stiff_slipping_under_its_limit": (-0.001, 0.0, 0.0017, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-5, 2.0),
    "stiffer_slipping_under_its_limit": (-0.001, 0.0, 0.0017, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-4, 2.0),
    # Exactly rank two: the first row is the sum of the others, so the Schur complement is zero, but float32
    # cofactors leave it slightly positive, and any root taken from it is false.
    "rank_two_sticking": (-1.0, -0.49995, -0.49995, 4712.0, 1548.0, 3164.0, 1275.0, 273.0, 2891.0, 4.0),
    "rank_two_sticking_b": (-1.0, -0.49995, -0.49995, 7973.0, 3543.0, 4430.0, 3726.0, -183.0, 4613.0, 4.0),
    "rank_two_sticking_c": (-1.0, -0.49995, -0.49995, 3325.0, 1123.0, 2202.0, 943.0, 180.0, 2022.0, 4.0),
}


def test_bisection_keeps_a_jammed_contact_near_the_frictionless_load(test, device):
    """Keep the frictionless load and its disk pair on a block that has no root.

    On a singular tangent block the colored route keeps the load its contact row solved, which carries no de Saxce
    bias, so that route starts from the unbiased frictionless load and expects that load's disk pair.
    """
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _JAMMED_BLOCKS.items():
            expected = _first_load_reference(block, mode == "bisection_desaxce")
            singular = _singular_tangent_block(block)
            colored = _first_load_reference(block, False) if singular else expected
            for route, solve, start, reference in (
                ("colored", _colored_block, _with_normal_impulse(block, colored[0]) if singular else block, colored),
                ("serial", _mf_block, block, expected),
            ):
                with test.subTest(mode=mode, block=name, route=route):
                    result = solve(device, np.array(start, dtype=np.float32), mode)
                    np.testing.assert_allclose(result, reference, rtol=1.0e-4, atol=1.0e-5 * reference[0])


# The slipping jam with a positive normal complement s has a root near 0.95 / s times its first load. Roots up to
# 2^15 times that load are solved, unless the residual at the cap is within rounding; past it the search keeps the
# first load. Values as in _JAMMED_BLOCKS.
_ROOT_WITHIN_CAP_BLOCKS = {
    "complement_9e-5": (-1.0, 0.0, 0.1, 1.00009, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    "complement_3.5e-5": (-1.0, 0.0, 0.1, 1.000035, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
}
_ROOT_PAST_CAP_BLOCKS = {
    "complement_2.5e-5": (-1.0, 0.0, 0.1, 1.000025, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    "complement_2^-20": (-1.0, 0.0, 0.1, 1.0 + 2.0**-20, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # A sticking jam whose linear residual reaches zero near 2.1e5 times the first load.
    "sticking_complement_2^-21": (-1.0, -0.9, 0.0, 1.0 + 2.0**-21, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0),
}


def test_bisection_solves_a_jammed_root_within_the_cap(test, device):
    """Solve the far root of a nearly jammed block when it lies within 2^15 times the first load."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _ROOT_WITHIN_CAP_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                normal, tangent1, tangent2 = (float(v) for v in _mf_block(device, np.array(block, np.float32), mode))
                bias = block[9] * float(np.linalg.norm(block[1:3])) if mode == "bisection_desaxce" else 0.0
                residual = block[0] + block[3] * normal + block[4] * tangent1 + block[5] * tangent2 - bias
                test.assertGreater(normal, 1.0e3)
                test.assertLessEqual(abs(residual), 1.0e-6 * normal)
                slip = np.array(block[1:3]) + np.array(block[4:6]) * normal
                pair = _disk_minimizer(np.array([[block[6], block[7]], [block[7], block[8]]]), slip, block[9] * normal)
                np.testing.assert_allclose((tangent1, tangent2), pair, rtol=1.0e-4, atol=1.0e-5 * normal)


def test_bisection_keeps_the_first_load_past_the_root_cap(test, device):
    """Keep the frictionless load and its disk pair on a nearly jammed block whose root lies beyond 2^15 times it."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _ROOT_PAST_CAP_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                expected = _first_load_reference(block, mode == "bisection_desaxce")
                result = _mf_block(device, np.array(block, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# Jams that stick at the first probe with a small positive complement, regular and rank one. Their sticking residual,
# u_n - u_t1 + (G_nn - 1) n, has a root at 209.75, but a complement this small is at float32 rounding on a jammed block,
# so the search keeps the first load.
_STICKING_COMPLEMENT_BLOCKS = {
    "regular": (-1.0, -0.9999, 0.0, 1.0 + 2.0**-21, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0),
    "rank_one": (-1.0, -0.9999, 0.0, 1.0 + 2.0**-21, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
}


def test_bisection_keeps_the_first_load_of_a_sticking_jam(test, device):
    """Keep the first load and its disk pair on a jam that sticks there, even with a slightly positive complement."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _STICKING_COMPLEMENT_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                expected = _first_load_reference(block, mode == "bisection_desaxce")
                result = _mf_block(device, np.array(block, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# A jam whose sliding direction turns with the load: its residual starts flat but has a root, 0.232005 at rank one
# (from tan(theta) = 1.74378288 and mu = 2). The second tangent eigenvalue shifts it slightly.
_TURNING_SLIP_BLOCKS = {
    eps: (-0.001, 1.0, 1.74378288, 1.0, 1.0, 0.0, 1.0, 0.0, eps, 2.0) for eps in (0.0, 1.0e-5, 1.0e-4)
}


def test_bisection_finds_the_root_of_a_jam_whose_slip_turns(test, device):
    """Reach the root of a jam whose residual is flat at the first probe but rises as the slip turns."""
    for eps, block in _TURNING_SLIP_BLOCKS.items():
        with test.subTest(eps=eps):
            normal, tangent1, _ = (float(v) for v in _mf_block(device, np.array(block, np.float32), "bisection"))
            expected = 0.232005 if eps == 0.0 else _bisection_reference(block, False)[0]
            test.assertAlmostEqual(normal, expected, delta=1.0e-4 * expected)
            test.assertLessEqual(abs(block[0] + normal + tangent1), 1.0e-5 * normal)


# Blocks whose second tangent direction barely responds but slips, at 1 m/s or through its coupling to the normal
# load: friction must still oppose that slip, alone and alongside slip on the first direction.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_STIFF_SLIPPING_BLOCKS = {
    "along_the_stiff_direction": (-1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0e-7, 0.5),
    "oblique": (-1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0e-7, 0.5),
    "slipping_with_the_load": (-1.0, 0.0, 0.0, 1.0, 0.0, 2.0**-15, 1.0, 0.0, 2.0**-22, 0.5),
}


def test_bisection_keeps_friction_on_a_stiff_slipping_direction(test, device):
    """Oppose real slip along a tangent direction with a rounding-level response, as the disk minimizer does."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _STIFF_SLIPPING_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                expected = _bisection_reference(block, mode == "bisection_desaxce")
                result = _mf_block(device, np.array(block, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# Blocks whose residual has a root the search must reach. Values as in _JAMMED_BLOCKS.
_SEARCHED_ROOT_BLOCKS = {
    # Sliding at mu = 1/G_nt1 cancels all but 1e-5 of the normal response: the root is 1e5 times the frictionless load.
    "nearly_cancelled_slope": (-1.0e-5, 3.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 1.99998),
    # A rank-one jam whose normal complement, 2^-14, is far above float32 rounding: its sticking residual has a root
    # near 16384 times the first load.
    "rank_one_sticking_complement_2^-14": (-(2.0**-16), 0.0, 0.0, 1.0 + 2.0**-14, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # A rank-one jam whose first probe of the doubling sees a positive residual within rounding.
    "rank_one_rounding_residual_below_the_root": (
        *(-0.00022939014888834208, 0.0, 0.0003245621337555349),
        *(1.0000028610229492, 0.9999995231628418, 0.0, 1.0, 0.0, 0.0),
        1.7983139753341675,
    ),
}


def test_bisection_reaches_the_root_of_a_slowly_rising_residual(test, device):
    """Reach the root where the normal residual rises slowly or a probe within rounding precedes the root.

    The reference solves the float32 block; float32 rounding of the residual bounds the load's accuracy where its
    slope is small.
    """
    for name, values in _SEARCHED_ROOT_BLOCKS.items():
        with test.subTest(block=name):
            block = tuple(float(v) for v in np.array(values, dtype=np.float32))
            expected = _bisection_reference(block, False)
            result = _mf_block(device, np.array(block, dtype=np.float32), "bisection")
            test.assertAlmostEqual(float(result[0]), expected[0], delta=1.0e-2 * expected[0])
            tangent_block = np.array([[block[6], block[7]], [block[7], block[8]]])
            slip = np.array(block[1:3]) + np.array(block[4:6]) * float(result[0])
            pair = _disk_minimizer(tangent_block, slip, block[9] * float(result[0]))
            np.testing.assert_allclose(result[1:], pair, rtol=1.0e-4, atol=1.0e-5 * float(result[0]))


def test_bisection_bounds_the_load_of_a_block_without_a_root(test, device):
    """Keep the first load of a block with no root within the search bound.

    One block's normal moves with a weak tangent, so no load zeroes u_n. Another's root, near 54300, lies between
    the bound, 2^15 times its slip load of 1.4, and the next doubling of its first load. The last has no root, and
    its first load is so far below its slip load of 0.5 that its probes run out before the bound.
    """
    weak = 2.0**-22
    blocks = {
        "normal_moves_with_a_weak_tangent": (-weak, 0.0, 2.0**-10, weak, 0.0, weak, 1.0, 0.0, weak, 2.0),
        "root_past_the_bound": (-1.0, 2.8, 0.0, 1.00007, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
        "probes_run_out_below_the_bound": (-(2.0**-55), 1.0, 0.001, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    }
    for name, values in blocks.items():
        with test.subTest(block=name):
            block = tuple(float(v) for v in np.array(values, dtype=np.float32))
            result = _mf_block(device, np.array(block, dtype=np.float32), "bisection")
            reference = _first_load_reference(block, False)
            np.testing.assert_allclose(result, reference, rtol=1.0e-4, atol=1.0e-5 * reference[0])


# Blocks whose tangent directions barely respond but slip well above rounding: a heavy or nearly locked link pressed
# on a moving surface. Friction must oppose the slip on both routes. Values as in _STIFF_SLIPPING_BLOCKS.
_WEAK_TANGENT_BLOCKS = {
    "both_directions_weak": (-1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0e-7, 0.0, 1.0e-7, 0.5),
    "both_directions_at_float32_rounding": (-1.0, 0.0, 0.01, 1.0, 0.0, 0.0, 2.0**-22, 0.0, 2.0**-22, 1.0),
    "one_direction_at_float32_rounding": (-1.0, 0.0, 2.0**-15, 1.0, 0.0, 0.0, 1.0, 0.0, 2.0**-22, 1.0),
    "one_locked_one_weak": (-1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.5e-7, 0.0, 0.0, 0.5),
    # No slip before the load, which brings a slip of 2^-11 through the normal-tangent coupling.
    "slip_from_the_load": (-1.0, 0.0, 0.0, 1.0, 2.0**-11, 0.0, 2.0**-21, 0.0, 2.0**-21, 0.5),
    # Slip just above rounding, which the friction it carries takes below rounding.
    "slip_just_above_rounding": (-1.0, 1.0e-5 + 2.0**-23, 0.0, 1.0, 0.0, 0.0, 2.0**-21, 0.0, 2.0**-21, 0.5),
}


def test_bisection_keeps_friction_on_weak_tangent_slip(test, device):
    """Oppose slip above rounding however weakly the tangent directions respond, on both routes and on every sweep.

    The colored route starts from the unbiased load its contact row solves, and its de Saxce bias from the slip that
    load leaves. On a singular tangent block it keeps that load and takes that load's disk pair. A later "bisection"
    sweep starts from the result, which it must keep; a later "bisection_desaxce" sweep can move it, since the bias
    follows the slip the impulses leave.
    """
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _WEAK_TANGENT_BLOCKS.items():
            desaxce = mode == "bisection_desaxce"
            expected = _bisection_reference(block, desaxce)
            row_seeded = _after_contact_row(block, 0.0, 0.0)
            colored = (
                _bisection_reference(block, False)
                if _singular_tangent_block(block)
                else _bisection_reference(block, desaxce, bias_slip=row_seeded[1:3])
            )
            routes = [
                ("serial", _mf_block, block, expected),
                ("colored", _colored_block, row_seeded, colored),
            ]
            if mode == "bisection":
                routes += [
                    ("serial, later sweep", _mf_block, _with_impulses(block, *expected), expected),
                    ("colored, later sweep", _colored_block, _after_contact_row(block, *colored[1:]), colored),
                ]
            for route, solve, seeded, reference in routes:
                with test.subTest(mode=mode, block=name, route=route):
                    result = solve(device, np.array(seeded, dtype=np.float32), mode)
                    np.testing.assert_allclose(result, reference, rtol=1.0e-4, atol=1.0e-5)


def test_bisection_gives_a_locked_tangent_block_the_fixed_normal_pair(test, device):
    """Give a slipping contact whose tangent block is zero the fixed_normal pair, which is zero, on both routes.

    The axis clamp of a rank-one block divides by its tangent response, which here would set friction along the slip.
    """
    block = (-1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5)
    for mode in ("bisection", "bisection_desaxce"):
        load = 1.5 if mode == "bisection_desaxce" else 1.0
        for route, solve, start, expected in (
            ("serial", _mf_block, block, (load, 0.0, 0.0)),
            ("colored", _colored_block, _with_normal_impulse(block, 1.0), (1.0, 0.0, 0.0)),
        ):
            with test.subTest(mode=mode, route=route):
                result = solve(device, np.array(start, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-5, atol=1.0e-6)


def test_coulomb_newton_keeps_friction_on_weak_tangent_slip(test, device):
    """Leave the colored coulomb_newton update on a weakly responding contact to the fixed_normal pair."""
    block = _WEAK_TANGENT_BLOCKS["one_locked_one_weak"]
    seeded = _with_normal_impulse(block, 1.0)
    result = _colored_block(device, np.array(seeded, dtype=np.float32), "coulomb_newton")
    np.testing.assert_allclose(result, (1.0, -0.5, 0.0), rtol=1.0e-5, atol=1.0e-6)


def _one_dof_contact_force(model, mode, joint_f=None, steps=120, **solver_kwargs):
    """Step ``model`` and return the reported contact force on body 0 [N], averaged over the last quarter of the steps."""
    solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, **solver_kwargs)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    if joint_f is not None:
        control.joint_f.fill_(joint_f)
    forces = []
    for step in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT, observables=observables)
        state_0, state_1 = state_1, state_0
        if step >= steps - steps // 4:
            forces.append(_force_on_body(model, contacts, observables.contact_f, 0))
    return np.mean(forces, axis=0)


def _force_on_body(model, contacts, contact_f, body):
    """Sum the reported contact forces on ``body`` [N]; ``CONTACT_F`` holds the force on each contact's shape 0."""
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    sign = np.where(model.shape_body.numpy()[shape0] == body, 1.0, -1.0)
    return (sign[:, None] * contact_f.numpy()[:count, :3]).sum(axis=0)


def _hinged_rod(device, mu, interference, yaw):
    """A link on a revolute joint, pivot 0.3 m up, whose sphere tip touches the ground 0.1 m ahead.

    The joint axis is +Y yawed by ``yaw`` about +Z. Statics give ``0.1 N + 0.3 T = 0.1 m g``, so friction locks
    the rod for ``mu >= 1/3``.
    """
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = mu
    builder.add_ground_plane()
    pivot = wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw))
    link = builder.add_link(xform=pivot)
    radius = 0.02
    tip = wp.transform(wp.vec3(0.1, 0.0, radius - 0.3 - interference), wp.quat_identity())
    builder.add_shape_sphere(link, xform=tip, radius=radius)
    builder.add_articulation([builder.add_joint_revolute(-1, link, axis=newton.Axis.Y, parent_xform=pivot)])
    return builder.finalize(device=device)


def test_bisection_bounds_the_normal_force_on_a_hinged_rod(test, device):
    """Keep the reported forces of a one-DoF link near its frictionless load where friction locks it.

    The rod's tangent block has rank one, and its coupled sticking solution leaves the contact approaching at
    every load: the search must not raise the load toward the stop tolerance, and the reported friction must
    balance the rod's statics. A self-locked load grows with every sweep in each mode, so it is compared on plain
    sweeps. Torque balance about the pivot gives the rod a friction force of (W - N) / 3 along its heading.
    """
    plain = {"nesterov_momentum": False}
    for yaw in (0.0, 1.0):
        heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        locked = _hinged_rod(device, mu=1.0, interference=0.002, yaw=yaw)
        weight = float(locked.body_mass.numpy()[0]) * G
        reference = _one_dof_contact_force(locked, "fixed_normal", **plain)[2] / weight
        test.assertGreater(reference, 100.0)
        resting = _hinged_rod(device, mu=0.5, interference=0.0, yaw=yaw)
        for mode in ("bisection", "bisection_desaxce"):
            for case, model in (("locked with interference", locked), ("resting", resting)):
                with test.subTest(yaw=yaw, mode=mode, case=case):
                    force = _one_dof_contact_force(model, mode, **(plain if model is locked else {})) / weight
                    normal, friction = float(force[2]), float(np.linalg.norm(force[:2]))
                    if model is locked:
                        test.assertAlmostEqual(normal, reference, delta=0.05 * reference)
                    else:
                        test.assertAlmostEqual(normal, 1.0, delta=0.05)
                    test.assertAlmostEqual(float(force @ heading), (1.0 - normal) / 3.0, delta=0.01 * normal)
                    test.assertAlmostEqual(friction, abs(normal - 1.0) / 3.0, delta=0.01 * normal)


def test_bisection_holds_a_hinged_rod_on_the_immediate_response(test, device):
    """Hold a hinged rod at rest on the immediate response, resting or locked, at any heading.

    Its one-DoF link gives each contact a rank-one tangent block, whose rounding-level determinant the pair solve
    must not invert.
    """
    for mode in ("bisection", "bisection_desaxce"):
        for yaw in (0.0, 0.5, 1.0):
            for mu, interference in ((0.5, 0.0), (1.0, 0.002)):
                with test.subTest(mode=mode, yaw=yaw, mu=mu):
                    model = _hinged_rod(device, mu=mu, interference=interference, yaw=yaw)
                    weight = float(model.body_mass.numpy()[0]) * G
                    solver = SolverSteel(
                        model, friction_mode=mode, friction_anchor_beta=0.0, articulated_contact_response="immediate"
                    )
                    pipeline = newton.CollisionPipeline(model)
                    contacts = pipeline.contacts()
                    observables = solver.observables(
                        {newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts
                    )
                    state_0, state_1, control = model.state(), model.state(), model.control()
                    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
                    normals = []
                    for step in range(60):
                        pipeline.collide(state_0, contacts)
                        solver.step(state_0, state_1, control, contacts, DT, observables=observables)
                        state_0, state_1 = state_1, state_0
                        if step >= 45:
                            count = int(contacts.rigid_contact_count.numpy()[0])
                            normals.append(abs(float(observables.contact_f.numpy()[:count, 2].sum())))
                    test.assertLess(abs(float(state_0.joint_q.numpy()[0])), 1.0e-3)
                    if interference == 0.0:
                        # Friction is zero at rest, so the contact carries the whole weight.
                        test.assertAlmostEqual(float(np.mean(normals)) / weight, 1.0, delta=0.05)


def test_bisection_reports_no_friction_without_tangential_mobility(test, device):
    """Report no friction on a slider pressed square onto a wall, on the dense rows and the colored sweep.

    The slider's axis is yawed off the world axes so that rounding leaves its tangent block a tiny response.
    """
    yaw = 0.3
    normal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.mu = 0.5
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
    radius, half_thickness = 0.05, 0.05
    wall = (radius + half_thickness) * normal + np.array([0.0, 0.0, 0.3])
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(*wall), rotation), hx=half_thickness, hy=0.5, hz=0.5)
    frame = wp.transform(wp.vec3(0.0, 0.0, 0.3), rotation)
    link = builder.add_link(xform=frame)
    builder.add_shape_sphere(link, radius=radius)
    builder.add_articulation([builder.add_joint_prismatic(-1, link, axis=newton.Axis.X, parent_xform=frame)])
    model = builder.finalize(device=device)
    for response in ("immediate", "colored"):
        with test.subTest(response=response):
            force = _one_dof_contact_force(model, "bisection", joint_f=1.0, **_response_options(response))
            pressed = float(force @ normal)
            test.assertAlmostEqual(pressed, -1.0, delta=1.0e-3)
            test.assertLess(float(np.linalg.norm(force - pressed * normal)), 1.0e-3)


def test_coupled_modes_report_friction_from_a_sliding_wall(test, device):
    """Report sliding friction on a slider pressed into a wall that slides past it, its axis nearly along the normal.

    The slider barely moves along the wall, but the wall slides at 1 m/s along +y, so friction drags the slider along
    +y at mu times the load.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.mu = 0.5
    radius, half_thickness = 0.05, 0.05
    wall = builder.add_body(xform=wp.transform(wp.vec3(radius + half_thickness, 0.0, 0.3), wp.quat_identity()))
    builder.add_shape_box(wall, hx=half_thickness, hy=2.0, hz=0.5)
    builder.body_flags[wall] = int(newton.BodyFlags.KINEMATIC)
    axis = wp.normalize(wp.vec3(1.0, 0.0005, 0.0))
    frame = wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_between_vectors(wp.vec3(1.0, 0.0, 0.0), axis))
    link = builder.add_link(xform=frame)
    builder.add_shape_sphere(link, radius=radius)
    builder.add_articulation([builder.add_joint_prismatic(-1, link, axis=newton.Axis.X, parent_xform=frame)])
    model = builder.finalize(device=device)
    # The wall's free joint comes first; its second coordinate is the velocity along y.
    joint_qd = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_qd[1] = 1.0
    joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_f[-1] = 1.0
    for response in ("immediate", "colored"):
        for mode in ("fixed_normal", "coulomb_newton", "bisection", "bisection_desaxce"):
            with test.subTest(response=response, mode=mode):
                solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, **_response_options(response))
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                observables = solver.observables(
                    {newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts
                )
                state_0, state_1, control = model.state(), model.state(), model.control()
                state_0.joint_qd.assign(joint_qd)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
                control.joint_f.assign(joint_f)
                forces = []
                for step in range(120):
                    pipeline.collide(state_0, contacts)
                    solver.step(state_0, state_1, control, contacts, DT, observables=observables)
                    state_0, state_1 = state_1, state_0
                    if step >= 90:
                        forces.append(_force_on_body(model, contacts, observables.contact_f, link))
                force = np.mean(forces, axis=0)
                test.assertAlmostEqual(float(force[0]), -1.0, delta=1.0e-2)
                test.assertAlmostEqual(float(force[1]), 0.5, delta=1.0e-2)
                test.assertAlmostEqual(float(np.linalg.norm(force[1:])), 0.5, delta=1.0e-2)


class TestSteelFrictionMode(unittest.TestCase):
    pass


cuda_devices = get_cuda_test_devices()


for _fn in (
    test_every_mode_holds_inside_the_cone,
    test_sliding_follows_each_modes_coulomb_update,
    test_modes_select_distinct_kernels,
    test_unsupported_combinations_raise,
    test_sparse_factors_require_the_current_mode,
    test_coulomb_newton_normal_impulse_stays_nonnegative,
    test_coupled_modes_hold_near_the_cone_boundary,
    test_bisection_solves_the_tangent_pair_on_the_disk,
    test_bisection_leaves_an_ill_conditioned_sticking_contact_at_rest,
    test_bisection_keeps_a_jammed_contact_near_the_frictionless_load,
    test_bisection_keeps_friction_on_a_stiff_slipping_direction,
    test_bisection_keeps_friction_on_weak_tangent_slip,
    test_bisection_gives_a_locked_tangent_block_the_fixed_normal_pair,
    test_coulomb_newton_keeps_friction_on_weak_tangent_slip,
    test_bisection_reaches_the_root_of_a_slowly_rising_residual,
    test_bisection_bounds_the_load_of_a_block_without_a_root,
    test_bisection_solves_a_jammed_root_within_the_cap,
    test_bisection_keeps_the_first_load_past_the_root_cap,
    test_bisection_keeps_the_first_load_of_a_sticking_jam,
    test_bisection_finds_the_root_of_a_jam_whose_slip_turns,
    test_bisection_bounds_the_normal_force_on_a_hinged_rod,
    test_bisection_holds_a_hinged_rod_on_the_immediate_response,
    test_bisection_reports_no_friction_without_tangential_mobility,
    test_coupled_modes_report_friction_from_a_sliding_wall,
):
    add_function_test(TestSteelFrictionMode, _fn.__name__, _fn, devices=cuda_devices)


def _box_on_support(device, mode, articulated, support_speed, steps=60, window=30, response="immediate"):
    """Step a box placed flat on a support moving at ``support_speed`` along x, with zero contact gap.

    A zero speed makes the support a static shape, otherwise a kinematic body. Returns the box's mean x
    velocity over the last ``window`` steps, its largest angular speed, the fewest contacts generated in a
    step and the matrix-free row count.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0, restitution=0.0, density=500.0)
    support_pose = wp.transform((0.0, 0.0, -0.05), wp.quat_identity())
    if support_speed == 0.0:
        builder.add_shape_box(-1, xform=support_pose, hx=2.0, hy=2.0, hz=0.05, cfg=cfg)
    else:
        belt = builder.add_body(xform=support_pose)
        builder.add_shape_box(belt, hx=2.0, hy=2.0, hz=0.05, cfg=cfg)
        builder.body_flags[belt] = int(newton.BodyFlags.KINEMATIC)
    pose = wp.transform((0.0, 0.0, 0.05), wp.quat_identity())
    box = (builder.add_link if articulated else builder.add_body)(xform=pose)
    if articulated:
        joint = builder.add_joint_d6(
            parent=-1,
            child=box,
            parent_xform=pose,
            linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
            angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
        )
        builder.add_articulation([joint])
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model,
        **_response_options(response),
        friction_mode=mode,
        friction_anchor_beta=0.0,
        iterations=32,
        free_body_constraint_max=64,
        articulation_constraint_max=64,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state, next_state, control = model.state(), model.state(), model.control()
    if support_speed != 0.0:
        # The belt's free joint comes first.
        joint_qd = state.joint_qd.numpy()
        joint_qd[0] = support_speed
        state.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # Per-step history stays on the device until the end of the run.
    n = model.body_count
    body_q = wp.empty(steps * n, dtype=wp.transform, device=device)
    body_qd = wp.empty(steps * n, dtype=wp.spatial_vector, device=device)
    contact_count = wp.empty(steps, dtype=wp.int32, device=device)
    for step in range(steps):
        state.clear_forces()
        pipeline.collide(state, contacts)
        wp.copy(contact_count, contacts.rigid_contact_count, dest_offset=step, count=1)
        solver.step(state, next_state, control, contacts, DT)
        state, next_state = next_state, state
        wp.copy(body_q, state.body_q, dest_offset=step * n, count=n)
        wp.copy(body_qd, state.body_qd, dest_offset=step * n, count=n)
    box_x = body_q.numpy().reshape(steps, n, 7)[:, box, 0]
    mean_vx = (box_x[-1] - box_x[-1 - window]) / (window * DT)
    max_spin = float(np.linalg.norm(body_qd.numpy().reshape(steps, n, 6)[:, box, 3:], axis=1).max())
    return mean_vx, max_spin, int(contact_count.numpy().min()), int(solver._mf_constraint_count.numpy().sum())


def test_kinematic_belt_drags_the_box(test, device):
    """Verify that a box on a kinematic belt reaches the belt speed in the coupled modes, free and articulated.

    Covers the subtests that fail when the sliding rows' rhs is ignored; immediate's articulated
    ``coulomb_newton`` uses the fixed-normal pair and ``fixed_normal`` adds the rhs itself. The colored sweep
    folds the support's velocity into the sliding rows' rhs, which its coupled update reads.
    """
    cases = [("immediate", False, mode) for mode in MODES[1:]]
    cases += [("immediate", True, mode) for mode in ("bisection", "bisection_desaxce")]
    cases += [("colored", articulated, mode) for articulated in (False, True) for mode in MODES[1:]]
    for response, articulated, mode in cases:
        with test.subTest(response=response, articulated=articulated, mode=mode):
            mean_vx, _, _, mf_rows = _box_on_support(device, mode, articulated, 0.5, response=response)
            # Only immediate's free box has a matrix-free contact row.
            test.assertEqual(mf_rows == 0, articulated or response != "immediate")
            test.assertAlmostEqual(mean_vx, 0.5, delta=5.0e-3)


class TestSteelKinematicBeltFriction(unittest.TestCase):
    pass


add_function_test(
    TestSteelKinematicBeltFriction,
    "test_kinematic_belt_drags_the_box",
    test_kinematic_belt_drags_the_box,
    devices=cuda_devices,
)


def _surface_belt(device, *, articulated=False, box_z=0.05, gap=0.0, restitution=0.0, **solver_kwargs):
    """Place a box on a static mesh belt with surface velocity; return the belt mesh and a stepping closure.

    The closure steps ``count`` times at ``dt`` and returns the state after the last step.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=gap, restitution=restitution, density=500.0)
    belt = newton.Mesh.create_box(2.0, 2.0, 0.05, compute_inertia=False)
    belt.enable_surface_velocity = True
    builder.add_shape_mesh(-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), mesh=belt, cfg=cfg)
    pose = wp.transform((0.0, 0.0, box_z), wp.quat_identity())
    box = (builder.add_link if articulated else builder.add_body)(xform=pose)
    if articulated:
        joint = builder.add_joint_d6(
            parent=-1,
            child=box,
            parent_xform=pose,
            linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
            angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
        )
        builder.add_articulation([joint])
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model,
        iterations=32,
        free_body_constraint_max=64,
        articulation_constraint_max=64,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        **solver_kwargs,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()

    def step(count, dt=DT, box_qd=None):
        for i in range(count):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, dt)
            states.reverse()
            if box_qd is not None:
                wp.copy(box_qd, states[0].body_qd, dest_offset=i, src_offset=box, count=1)
        return states[0]

    return belt, solver, box, step


def test_surface_velocity_belt_drags_the_box(test, device):
    """Verify that a box on a mesh belt with surface velocity reaches the surface speed.

    One case per row builder that adds the surface target: matrix-free (free box) with point friction and with
    persistent anchors, a coupled friction mode, dense (articulated immediate) with anchors, and both
    propagation routes.
    """
    for articulated, response, mode, anchor_beta in (
        (False, "immediate", "fixed_normal", 0.0),
        (False, "immediate", "fixed_normal", 0.2),
        (False, "immediate", "coulomb_newton", 0.0),
        (True, "immediate", "fixed_normal", 0.2),
        (True, "propagation", "fixed_normal", 0.2),
        (True, "colored", "fixed_normal", 0.0),
    ):
        with test.subTest(articulated=articulated, response=response, mode=mode, anchor_beta=anchor_beta):
            belt, _, box, step = _surface_belt(
                device,
                articulated=articulated,
                **_response_options(response),
                friction_mode=mode,
                friction_anchor_beta=anchor_beta,
            )
            belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
            x_start = step(30).body_q.numpy()[box, 0]
            mean_vx = (step(30).body_q.numpy()[box, 0] - x_start) / (30 * DT)
            test.assertAlmostEqual(mean_vx, 0.5, delta=5.0e-3)


def test_surface_velocity_anchor_history_follows_a_timestep_change(test, device):
    """Verify that a box riding a mesh belt with persistent anchors keeps no anchor error when the timestep changes."""
    belt, solver, box, step = _surface_belt(device, friction_anchor_beta=0.2)
    belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    step(120)
    x_start = step(1, dt=1.0 / 60.0).body_q.numpy()[box, 0]
    test.assertLess(float(np.abs(solver._friction_patches.view.phi.numpy()).max()), 1.0e-5)
    vx = (step(59, dt=1.0 / 60.0).body_q.numpy()[box, 0] - x_start) * 60.0 / 59
    test.assertAlmostEqual(vx, 0.5, delta=5.0e-3)


def test_surface_velocity_wakes_a_sleeping_box(test, device):
    """Verify that a box asleep on a still mesh belt wakes and rides when the belt starts moving."""
    belt, solver, box, step = _surface_belt(device, enable_sleeping=True, sleep_quiet_time=0.1)
    step(240)
    test.assertEqual(int(solver._sleeping.body_awake.numpy()[box]), 0)
    belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    state = step(120)
    test.assertEqual(int(solver._sleeping.body_awake.numpy()[box]), 1)
    test.assertAlmostEqual(float(state.body_qd.numpy()[box, 0]), 0.5, delta=5.0e-3)


def test_surface_velocity_leaves_the_normal_response_alone(test, device):
    """Verify that a box dropped with restitution rebounds the same off a moving belt, even one with a normal velocity."""
    results = []
    for velocity in ((0.0, 0.0, 0.0), (0.5, 0.0, 1.0)):
        belt, _, _, step = _surface_belt(device, box_z=0.1, gap=None, restitution=0.5)
        belt.mesh.velocities.fill_(wp.vec3(*velocity))
        box_qd = wp.empty(240, dtype=wp.spatial_vector, device=device)
        step(240, box_qd=box_qd)
        qd = box_qd.numpy()
        results.append((float(qd[:, 2].max()), float(qd[-1, 0])))
    (rebound_static, _), (rebound, vx) = results
    test.assertGreater(rebound_static, 0.2)
    test.assertAlmostEqual(rebound, rebound_static, delta=1.0e-3)
    test.assertAlmostEqual(vx, 0.5, delta=5.0e-3)


def test_surface_velocity_of_a_body_variant_mesh_drives_the_body(test, device):
    """Verify that a free box whose surface-velocity mesh is selected as a body variant after construction drives itself."""
    meshes = [newton.Mesh.create_box(0.1, 0.1, 0.05, compute_inertia=False) for _ in range(2)]
    meshes[1].enable_surface_velocity = True
    variants = []
    for mesh in meshes:
        variant = newton.ModelBuilder()
        variant.add_shape_mesh(variant.add_body(), mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0))
        variants.append(variant)
    builder = newton.ModelBuilder()
    box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_body_variants(box, variants)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0))
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=32, friction_anchor_beta=0.2)
    solver.notify_model_changed(model.select_body_variants(wp.array([1], dtype=wp.int32, device=device)))
    meshes[1].mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    x = []
    for _ in range(2):
        for _ in range(30):
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, DT)
            states.reverse()
        x.append(float(states[0].body_q.numpy()[box, 0]))
    # The mesh's bottom face moves along +x against the ground, so the box moves along -x.
    test.assertAlmostEqual((x[1] - x[0]) / (30 * DT), -0.5, delta=5.0e-3)
    test.assertLess(float(np.abs(solver._friction_patches.view.phi.numpy()).max()), 1.0e-5)


class TestSteelSurfaceVelocity(unittest.TestCase):
    pass


for _fn in (
    test_surface_velocity_belt_drags_the_box,
    test_surface_velocity_anchor_history_follows_a_timestep_change,
    test_surface_velocity_wakes_a_sleeping_box,
    test_surface_velocity_leaves_the_normal_response_alone,
    test_surface_velocity_of_a_body_variant_mesh_drives_the_body,
):
    add_function_test(TestSteelSurfaceVelocity, _fn.__name__, _fn, devices=cuda_devices)


def test_resting_box_keeps_its_contacts(test, device):
    """Verify that a box resting on four zero-gap contacts stays still in the bisection modes, free and articulated.

    A box lifted by one float32 ulp loses its zero-gap contacts on the next step and falls, so this checks
    that the coupled normal solve reaches the support load as exactly as fixed_normal does.
    """
    for mode in ("bisection", "bisection_desaxce"):
        for articulated in (False, True):
            with test.subTest(mode=mode, articulated=articulated):
                _, max_spin, min_contacts, _ = _box_on_support(device, mode, articulated, support_speed=0.0)
                test.assertGreaterEqual(min_contacts, 4)
                test.assertLess(max_spin, 1.0e-6)


class TestSteelCoupledFrictionRest(unittest.TestCase):
    pass


add_function_test(
    TestSteelCoupledFrictionRest,
    "test_resting_box_keeps_its_contacts",
    test_resting_box_keeps_its_contacts,
    devices=cuda_devices,
)


@wp.kernel(enable_backward=False)
def _pose_motion_probe(
    before: wp.array[wp.transform],
    after: wp.array[wp.transform],
    point: wp.array[wp.vec3],
    result: wp.array[wp.vec3],
):
    i = wp.tid()
    result[i] = _pose_motion(after, before, i, point[i])


def _ground_box(device, **solver_kwargs):
    """Return a resting 1 kg box on the ground with patch friction enabled."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=125, mu=0.5))
    model = builder.finalize(device=device)
    kwargs = {"iterations": 32}
    kwargs.update(solver_kwargs)
    solver = newton.solvers.SolverSteel(model, **kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()

    def step(observables=None):
        s0, s1 = states
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 0.005, observables=observables)
        states.reverse()

    return model, solver, contacts, step


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestFrictionPatchHistory(unittest.TestCase):
    def test_surface_motion_transports_with_relocated_anchors(self):
        """Keep zero anchor error on a co-rotating surface when the anchor points move inward."""
        theta, dt = 0.01, 1.0 / 240.0
        rot = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
        points = np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float32)
        moved = 0.8 * points
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                # Reversing the contact order swaps the points and negates the normal and the surface velocity.
                sign = -1.0 if reverse else 1.0
                model, state, contacts, patches = _patch_fixture(
                    points.tolist(),
                    shape0=[1, 1] if reverse else None,
                    normals=[[0.0, 0.0, -sign]] * 2,
                )
                if reverse:
                    contacts.rigid_contact_shape1.zero_()
                # The surface of the body-1 shape rotates about z; body 0 follows it exactly over the step.
                contacts.rigid_contact_surface_velocity = wp.array(
                    sign * (points @ rot.T - points) / dt, dtype=wp.vec3, device=_DEVICE
                )
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                patches.store(state)
                q = state.body_q.numpy()
                q[0, 3:] = (0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2))
                state.body_q.assign(q)
                on_body0, on_body1 = moved, (moved @ rot.T).astype(np.float32)
                contacts.rigid_contact_point0.assign(on_body1 if reverse else on_body0)
                contacts.rigid_contact_point1.assign(on_body0 if reverse else on_body1)
                contacts.rigid_contact_surface_velocity.assign((sign * (moved @ rot.T - moved) / dt).astype(np.float32))
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                np.testing.assert_array_equal(patches.current.source.numpy()[:2] >= 0, True)
                self.assertLess(float(np.abs(patches.view.phi.numpy()).max()), 5.0e-6)

    def test_surface_motion_keeps_only_its_tangential_part_when_the_normal_turns(self):
        """Carry a surface step's tangential displacement at full length, and none of its normal part, across a turned normal."""
        dt, tilt = 1.0 / 60.0, 0.08
        for velocity, expected in (
            ((0.0, 0.0, 1.0), 0.0),
            ((0.0, 0.0, 0.0), 0.0),
            ((1.0, 0.0, 0.0), dt),
            ((0.0, 1.0, 0.0), dt),
        ):
            with self.subTest(velocity=velocity):
                model, state, contacts, patches = _patch_fixture([[0.0, 0.0, 0.0]])
                contacts.rigid_contact_surface_velocity = wp.array([velocity], dtype=wp.vec3, device=_DEVICE)
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                patches.store(state)
                contacts.rigid_contact_surface_velocity.zero_()
                contacts.rigid_contact_normal.assign([[-np.sin(tilt), 0.0, -np.cos(tilt)]])
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                self.assertEqual(patches.current.source.numpy()[0], 0)
                phi = float(np.linalg.norm(patches.view.phi.numpy()[0]))
                if expected == 0.0:
                    self.assertEqual(phi, 0.0)
                else:
                    self.assertAlmostEqual(phi, expected, delta=1.0e-6 * expected)

    def test_support_edge_centers_ignore_contact_order(self):
        """Keep the same edge centers when contact ordering changes at rest."""
        device = _DEVICE
        points = np.array(
            [[x, y, 0.0] for x in np.linspace(-0.001, 0.001, 128) for y in (-0.05, 0.05)], dtype=np.float32
        )
        expected = np.array([[0.0, -0.05, 0.0], [0.0, 0.05, 0.0]], dtype=np.float32)
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                order = np.random.default_rng(seed).permutation(len(points))
                _, _, _, patches = _patch_fixture(points[order], device=device)
                locations = patches.view.point_a.numpy()[patches.view.weight.numpy() > 0.0]
                locations = locations[np.argsort(locations[:, 1])]
                # Summation order perturbs the principal axis only by roundoff.
                np.testing.assert_allclose(locations, expected, rtol=0.0, atol=1.0e-12)

    def test_narrow_patch_preserves_footprint_reflection_symmetry(self):
        """Avoid a diagonal friction couple on a symmetric narrow contact footprint."""
        device = _DEVICE
        for angle in (0.0, 0.37, 1.1):
            axis = np.array([np.sin(angle), np.cos(angle), 0.0])
            across = np.array([np.cos(angle), -np.sin(angle), 0.0])
            points = [x * across + y * axis for x in (-0.001, 0.001) for y in (-0.025, 0.025)]
            with self.subTest(angle=angle):
                _, _, _, patches = _patch_fixture(points, device=device)
                active = patches.view.weight.numpy() > 0.0
                locations = patches.view.point_a.numpy()[active]
                self.assertEqual(len(locations), 2)
                np.testing.assert_allclose(locations @ across, 0.0, atol=1.0e-7)
                np.testing.assert_allclose(np.sort(locations @ axis), [-0.025, 0.025], atol=1.0e-7)

    def test_sheared_narrow_patch_keeps_anchors_at_its_support_edges(self):
        """Keep both anchors near the support-edge centers when a slight shear tilts the principal axis."""
        device = _DEVICE
        # A faceted wheel's line contact: three points across each cap edge, one cap
        # offset slightly along the edges. The principal axis then deviates from the
        # caps' normal, and keeping only each edge's extreme point anchors opposite
        # corners, a diagonal couple that steers a symmetric wheel. Anchors on the
        # principal line through the centroid move only in proportion to the shear.
        across_offsets = (-0.0145, 0.0, 0.0145)
        for angle in (0.0, 0.37):
            axis = np.array([np.sin(angle), np.cos(angle), 0.0])
            across = np.array([np.cos(angle), -np.sin(angle), 0.0])
            for shear in (1.0e-6, 1.0e-5, -1.0e-4, 1.0e-3):
                points = [x * across - 0.025 * axis for x in across_offsets]
                points += [(x + shear) * across + 0.025 * axis for x in across_offsets]
                with self.subTest(angle=angle, shear=shear):
                    _, _, _, patches = _patch_fixture(points, device=device)
                    active = patches.view.weight.numpy() > 0.0
                    locations = patches.view.point_a.numpy()[active]
                    self.assertEqual(len(locations), 2)
                    locations = locations[np.argsort(locations @ axis)]
                    tolerance = abs(shear) + 1.0e-7
                    np.testing.assert_allclose(locations @ axis, [-0.025, 0.025], rtol=0.0, atol=tolerance)
                    np.testing.assert_allclose(locations @ across, [0.0, shear], rtol=0.0, atol=tolerance)

    def test_aligned_narrow_patch_anchors_span_the_full_footprint(self):
        """Anchor aligned narrow footprints at their axial extremes, including near-extreme samples."""
        device = _DEVICE
        theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        footprints = {
            # Edge samples just inside each end must not pull the anchors inward.
            "intermediate_edge_samples": [[x, y, 0.0] for x in (-0.001, 0.001) for y in (-0.025, -0.023, 0.023, 0.025)],
            "sampled_ellipse": np.stack([0.019 * np.cos(theta), 0.025 * np.sin(theta), np.zeros_like(theta)], axis=1),
        }
        for name, points in footprints.items():
            with self.subTest(footprint=name):
                _, _, _, patches = _patch_fixture(np.asarray(points, dtype=np.float32), device=device)
                active = patches.view.weight.numpy() > 0.0
                locations = patches.view.point_a.numpy()[active]
                self.assertEqual(len(locations), 2)
                locations = locations[np.argsort(locations[:, 1])]
                np.testing.assert_allclose(locations[:, 0], 0.0, atol=1.0e-7)
                np.testing.assert_allclose(locations[:, 1], [-0.025, 0.025], rtol=0.0, atol=1.0e-6)

    def test_narrow_patch_anchors_keep_each_end_height(self):
        """Anchor each end of a narrow footprint at the height of its own support edge."""
        device = _DEVICE
        # A faceted wheel bouncing on one cap touches at different heights at the
        # two ends. Level anchors there see opposite slip at the ends of a rolling
        # wheel, and the friction answers with a yaw kick.
        footprints = {
            "two_levels": ([[x, -0.025, 0.0] for x in (-0.0145, 0.0, 0.0145)] + [[0.0, 0.025, 0.001]], [0.0, 0.001]),
            "three_levels": ([[-0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.003]], [0.0, 0.003]),
        }
        for name, (members, heights) in footprints.items():
            with self.subTest(footprint=name):
                points = np.asarray(members, dtype=np.float32)
                _, _, _, patches = _patch_fixture(points, device=device)
                locations = patches.view.point_a.numpy()[patches.view.weight.numpy() > 0.0]
                self.assertEqual(len(locations), 2)
                axis = points[-1] - points[0]
                locations = locations[np.argsort(locations @ axis)]
                np.testing.assert_allclose(locations[:, 2], heights, rtol=0.0, atol=1.0e-7)

    def test_thin_triangle_anchor_span_varies_continuously(self):
        """Keep the anchor span continuous as a triangle thins into a collinear footprint."""
        device = _DEVICE
        spans = []
        for height in np.linspace(1.0e-6, 4.0e-6, 41):
            points = np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, height, 0.0]], dtype=np.float32)
            _, _, _, patches = _patch_fixture(points, device=device)
            locations = patches.view.point_a.numpy()[patches.view.weight.numpy() > 0.0]
            self.assertEqual(len(locations), 2)
            spans.append(np.ptp(locations[:, 0]))
        # A switch between two anchor constructions near collinearity would jump by tens of mm.
        self.assertLess(np.abs(np.diff(spans)).max(), 2.0e-3)

    def test_pose_increment_preserves_fixed_pivots_and_no_slip_rolling(self):
        """Distinguish rigid rotation from slip without querying the collision shape."""
        device = _DEVICE
        pivot = wp.vec3(0.3, -0.2, 0.5)
        origin = wp.vec3(-0.1, 0.2, 0.3)
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.7)
        before = [wp.transform(origin, wp.quat_identity()), wp.transform_identity()]
        after = [
            wp.transform(pivot + wp.quat_rotate(rotation, origin - pivot), rotation),
            wp.transform(wp.vec3(0.002, 0, 0), wp.quat_identity()),
        ]
        points = [pivot, wp.vec3(0)]
        for rate in (60, 120, 240):
            advance = 1.0 / rate
            # The rigid integrator advances translation and normalizes its
            # first-order quaternion update. Its no-slip rolling pair has
            # this relative rotation; a material chord falsely reports slip.
            angle = float(2.0 * np.arctan(0.5 * 20.0 / rate))
            before.append(wp.transform(wp.vec3(0, 0, 0.05), wp.quat_identity()))
            after.append(wp.transform(wp.vec3(advance, 0, 0.05), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)))
            points.append(wp.vec3(advance, 0, 0))
        result = wp.zeros(len(points), dtype=wp.vec3, device=device)
        wp.launch(
            _pose_motion_probe,
            dim=len(points),
            inputs=[
                wp.array(before, dtype=wp.transform, device=device),
                wp.array(after, dtype=wp.transform, device=device),
                wp.array(points, dtype=wp.vec3, device=device),
                result,
            ],
            device=device,
        )
        values = result.numpy()
        np.testing.assert_allclose(values[0], 0.0, atol=1.0e-7)
        np.testing.assert_allclose(values[1], [0.002, 0, 0], atol=1.0e-7)
        np.testing.assert_allclose(values[2:, :2], 0.0, atol=1.0e-7)

    def test_supported_normal_turn_preserves_friction_history(self):
        """Retain supported history during small relative rotations on either body."""
        for body in (0, 1):
            for axis, retained in ((wp.vec3(0, 1, 0), True), (wp.vec3(0, 0, 1), True)):
                with self.subTest(body=body, axis=axis):
                    model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
                    types = model.shape_type.numpy()
                    types[body] = int(newton.GeoType.SPHERE)
                    model.shape_type.assign(types)
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    patches.store(state)
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
                    transforms = [wp.transform_identity(), wp.transform_identity()]
                    transforms[body] = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(axis, 0.01))
                    state.body_q.assign(transforms)
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    self.assertEqual(int(patches.current.source.numpy()[0]) >= 0, retained)

    def test_normal_turn_transports_tangent_error_without_decay(self):
        """Preserve spring length during supported rocking without additional slip."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        patches.store(state)
        pivot = wp.vec3(0.0005, 0, 0)
        local_point = wp.vec3(-0.0005, 0, 0)
        state.body_q.assign([wp.transform(wp.vec3(0.001, 0, 0), wp.quat_identity()), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([local_point])
        contacts.rigid_contact_point1.assign([pivot])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        for step in range(100):
            patches.store(state)
            rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.025 if step % 2 else -0.025)
            state.body_q.assign(
                [wp.transform(pivot - wp.quat_rotate(rotation, local_point), rotation), wp.transform_identity()]
            )
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
            self.assertAlmostEqual(float(np.linalg.norm(patches.view.phi.numpy()[0])), 0.001, delta=1.0e-7)

    def test_shared_pad_randomization_preserves_material_regions(self):
        """Pool one sampled pad material while keeping genuinely different coefficients separate."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]], shape0=[0, 2])
        for coefficient in np.random.default_rng(42).uniform(0.1, 1.0, 3):
            model.shape_material_mu.assign([coefficient, 0.5, coefficient])
            patches.update_geometry(model)
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
            np.testing.assert_allclose(patches.view.weight.numpy()[:2], [0.5, 0.5])
            patches.store(state)
        model.shape_material_mu.assign([0.2, 0.5, 0.8])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
        np.testing.assert_allclose(patches.view.weight.numpy()[:2], [1, 1])

    def test_pose_history_covers_bodies_beyond_contact_capacity(self):
        """Capture every body pose even when the contact buffer is smaller."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]], shape_bodies=(9, 10, 9))
        transforms = state.body_q.numpy()
        transforms[10, 0] = 0.002
        state.body_q.assign(transforms)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        patches.store(state)
        transforms[10, 0] = 0.003
        state.body_q.assign(transforms)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
        self.assertAlmostEqual(float(np.linalg.norm(patches.view.phi.numpy()[0])), 0.001, delta=1.0e-7)

    def test_rocking_face_retires_the_lifted_anchor(self):
        """Keep the supported edge's history and replace the opposite anchor after rocking."""
        points = [[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]]
        model, state, contacts, patches = _patch_fixture(points)
        patches.store(state)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 60.0)
        pivot = wp.vec3(-0.1, 0, 0)
        state.body_q.assign([wp.transform(pivot - wp.quat_rotate(rotation, pivot), rotation), wp.transform_identity()])
        contacts.rigid_contact_count.assign([2])
        edge = [points[0], points[2], points[0], points[2]]
        contacts.rigid_contact_point0.assign(edge)
        contacts.rigid_contact_point1.assign(edge)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        active = patches.current.valid.numpy() != 0
        self.assertEqual(np.count_nonzero(active), 2)
        np.testing.assert_allclose(patches.current.anchor_a.numpy()[active, 0], -0.1, atol=1.0e-7)
        self.assertEqual(np.count_nonzero(patches.current.source.numpy()[active] >= 0), 1)

    def test_unloading_penetration_keeps_supported_anchors(self):
        """Retain history while decompression leaves the actual surfaces in contact."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_point0.assign([[-0.1, 0, -0.005], [0.1, 0, -0.005]])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        patches.store(state)
        state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.003), wp.quat_identity()), wp.transform_identity()])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 2)

    def test_support_witnesses_use_existing_contact_gap_limits(self):
        """Keep supported history within the contact envelope and respect tighter solver gates."""
        for limits, carried in (
            ({}, True),
            ({"contact_gap_limit": 0.0001}, False),
            ({"friction_gap_limit": 0.0001}, True),
        ):
            with self.subTest(limits=limits):
                model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
                model.shape_gap.fill_(0.0005)
                patches.store(state)
                state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.0002), wp.quat_identity()), wp.transform_identity()])
                contacts.rigid_contact_point0.assign([[-0.1, 0, -0.0004], [0.1, 0, -0.0004]])
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, **limits)
                self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 2 if carried else 0)
                # A fresh sample on the supported region cannot retain history
                # whose old footprint has lifted beyond the shape gap envelope.
                state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.0012), wp.quat_identity()), wp.transform_identity()])
                contacts.rigid_contact_point0.assign([[-0.1, 0, -0.0014], [0.1, 0, -0.0014]])
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, **limits)
                self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 0)

    def test_geometry_edits_retire_only_affected_history(self):
        """Invalidate edited surfaces across carrier seams while preserving unrelated patches."""
        for field in ("shape_transform", "shape_scale", "shape_margin", "shape_source_ptr"):
            for static in (False, True):
                with self.subTest(field=field, static=static):
                    model, state, contacts, patches = _patch_fixture(
                        [[0, 0, 0], [0, 0, 0]],
                        shape0=[0, 3],
                        shape_bodies=(0, -1 if static else 1, 0, 2, 3),
                        materials=(0.5,) * 5,
                    )
                    contacts.rigid_contact_shape1.assign([1, 4])
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    patches.store(state)
                    np.testing.assert_array_equal(patches.previous.valid.numpy()[:2], [1, 1])
                    # Static geometry is identified by shape. A dynamic edit on
                    # shape 2 must also retire shape 0's anchor on the same body.
                    edited = 1 if static else 2
                    values = getattr(model, field).numpy()
                    if field == "shape_transform":
                        values[edited, 0] += 1
                    else:
                        values[edited] += 1
                    getattr(model, field).assign(values)
                    patches.update_geometry(model)
                    np.testing.assert_array_equal(patches.previous.valid.numpy()[:2], [0, 1])

    def test_geometry_updates_allow_contacts_without_a_shape(self):
        """Preserve implicit static contacts when an unrelated shape changes."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]], shape_bodies=(0, 1, 1))
        contacts.rigid_contact_shape1.assign([-1])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        patches.store(state)
        self.assertEqual(int(patches.previous.valid.numpy()[0]), 1)
        # Editing the last shape must not alias the contact's -1 sentinel.
        transforms = model.shape_transform.numpy()
        transforms[-1, 0] = 1.0
        model.shape_transform.assign(transforms)
        patches.update_geometry(model)
        self.assertEqual(int(patches.previous.valid.numpy()[0]), 1)

    def test_reused_contacts_keep_anchors_across_substeps(self):
        """Accumulate slip across substeps regardless of stale collision match indices."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_match_index = wp.array([1, 0], dtype=int, device=model.device)
        active = patches.current.valid.numpy() != 0
        patches.store(state)
        for substep in range(1, 4):
            displacement = substep * 0.001
            state.body_q.assign(
                [wp.transform(wp.vec3(displacement, 0, 0), wp.quat_identity()), wp.transform_identity()]
            )
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            active = patches.current.valid.numpy() != 0
            np.testing.assert_allclose(
                np.linalg.norm(patches.view.phi.numpy()[active], axis=1), displacement, atol=1.0e-7
            )
            self.assertTrue(np.all(patches.current.source.numpy()[active] >= 0))
            patches.store(state)

    def test_connected_convex_chain_forms_one_region(self):
        """Join a chain into one friction region even when the two end shapes do not overlap."""
        model, state, contacts, patches = _patch_fixture(
            [[-0.15, 0, 0], [0.15, 0, 0], [-0.05, 0, 0], [0.05, 0, 0]],
            shape0=[0, 4, 2, 3],
            shape_bodies=(0, 1, 0, 0, 0),
            materials=(0.5,) * 5,
        )
        model.shape_transform.assign(
            [wp.transform(wp.vec3(x, 0, 0), wp.quat_identity()) for x in (-0.15, 0, -0.05, 0.05, 0.15)]
        )
        model.shape_collision_radius.assign([0.06, 0.3, 0.06, 0.06, 0.06])
        patches.update_geometry(model)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:4])), 1)
        np.testing.assert_allclose(patches.view.weight.numpy()[:4], [0.5, 0.5, 0, 0])

    def test_disconnected_convex_shapes_form_separate_regions(self):
        """Keep two separated pads on one body from pooling friction through empty space."""
        model, state, contacts, patches = _patch_fixture([[-0.15, 0, 0], [0.15, 0, 0]], shape0=[0, 2])
        model.shape_transform.assign(
            [
                wp.transform(wp.vec3(-0.15, 0, 0), wp.quat_identity()),
                wp.transform_identity(),
                wp.transform(wp.vec3(0.15, 0, 0), wp.quat_identity()),
            ]
        )
        model.shape_collision_radius.assign([0.03, 0.2, 0.03])
        patches.update_geometry(model)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
        np.testing.assert_allclose(patches.view.weight.numpy()[:2], [1, 1])

    def test_incomplete_frame_cannot_create_anchor_history(self):
        """Reject an overflowing contact frame before selecting or carrying anchors."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_count.assign([3])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(np.count_nonzero(patches.current.valid.numpy()), 0)
        self.assertEqual(np.count_nonzero(patches.view.weight.numpy()), 0)

    def test_reversed_contact_orientation_uses_same_patch(self):
        """Give a body pair one identity regardless of collision shape ordering."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_shape0.assign([0, 1])
        contacts.rigid_contact_shape1.assign([1, 0])
        contacts.rigid_contact_normal.assign([[0, 0, -1], [0, 0, 1]])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
        np.testing.assert_allclose(patches.view.weight.numpy()[:2], [0.5, 0.5])

    def test_saturation_only_releases_an_anchor_with_sliding_motion(self):
        """Keep history under impending slip; release it under motion against friction at or just inside the cone."""
        _, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        zeros = wp.zeros(1, dtype=int, device=_DEVICE)
        lengths = wp.array([3], dtype=int, device=_DEVICE)
        parents = wp.array([[0, 0, 0]], dtype=int, device=_DEVICE)
        mu = wp.array([[0.5, 0.5, 0.5]], dtype=float, device=_DEVICE)
        impulses = wp.array([[2, 1, 0]], dtype=float, device=_DEVICE)
        velocity = wp.zeros(2, dtype=wp.spatial_vector, device=_DEVICE)
        articulation = wp.zeros(2, dtype=int, device=_DEVICE)
        args = [
            contacts.rigid_contact_count,
            patches.current,
            state.body_q,
            state.body_q,
            velocity,
            wp.zeros(2, dtype=wp.vec3, device=_DEVICE),
            articulation,
            None,
            zeros,
            zeros,
            zeros,
            lengths,
            0,
            parents,
            mu,
            impulses,
            0.005,
        ]
        impulses.zero_()
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 0, "unloaded speculative contacts must not accrue stiction")
        patches.current.valid.fill_(1)
        impulses.assign([[2, 1, 0]])
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 1)
        velocity.assign([[0, -0.1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 0)
        # Normal impulse 2 and mu 0.5 give a radius of 1. A slipping anchor a few percent inside it is
        # released; one well inside it keeps its history.
        for tangent, retained in ((0.97, 0), (0.5, 1)):
            with self.subTest(tangent=tangent):
                patches.current.valid.fill_(1)
                impulses.assign([[2, tangent, 0]])
                wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
                self.assertEqual(patches.current.valid.numpy()[0], retained)
        # Contact rows see a body outside every articulation at rest, so its passed-through velocity is not sliding.
        patches.current.valid.fill_(1)
        impulses.assign([[2, 1, 0]])
        articulation.fill_(-1)
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 1)

    def test_convex_shapes_share_one_body_patch(self):
        """Pool friction load across adjacent convex pieces with compatible materials."""
        _, _, _, patches = _patch_fixture(
            [[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], shape0=[0, 2, 0, 2]
        )
        self.assertEqual(np.count_nonzero(patches.view.weight.numpy()), 2)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:4])), 1)
        self.assertAlmostEqual(float(patches.view.weight.numpy().sum()), 1.0)

    def test_material_normal_and_disconnected_regions_stay_separate(self):
        """Keep friction from pooling across incompatible or spatially separate regions.

        A speculative region keeps its friction while another region of the same body pair touches.
        """
        cases = (
            {"points": [[0, 0, 0], [0.01, 0, 0]], "shape0": [0, 2], "materials": (0.5, 0.5, 0.8)},
            {"points": [[0, 0, 0], [0.01, 0, 0]], "normals": [[0, 0, -1], [0, -1, 0]]},
            {"points": [[0, 0, 0], [0, 0, 0.05]]},
            {"points": [[0, 0, 0], [1, 0, 0]]},
        )
        # The 3 mm gap exceeds the touching tolerance of these bodies (1% of their 0.2 m radius).
        for case, gaps in itertools.product(cases, ([0, 0], [0, 0.003])):
            with self.subTest(case=case, gaps=gaps):
                _, _, _, patches = _patch_fixture(**case, gaps=gaps)
                self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
                np.testing.assert_array_equal(patches.view.weight.numpy()[:2], [1, 1])

    def test_warp_flood_gates_separated_members_like_the_serial_flood(self):
        """Gate a large pair's separated members on the warp flood exactly as the serial flood does."""
        floor = [[x, 0, 0] for x in np.linspace(-0.1, 0.1, 41)]
        wall = [[0.15, 0, 0.05], [0.15, 0, 0.1]]
        # The floor's end contacts lie 10 mm above the shared ground plane (> 0.04 * r), exercising the witness-plane rule in _FLOOD_CUDA; the wall region is speculative.
        gaps = [0.010] + [0] * 39 + [0.010] + [0.003] * 2
        normals = [[0, 0, -1]] * 41 + [[-1, 0, 0]] * 2
        model, state, contacts, patches = _patch_fixture(floor + wall, normals=normals, gaps=gaps)
        results = []
        for device_flood in (True, False):
            patches.device_flood = device_flood
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            results.append([patches.view.weight.numpy(), patches.view.point_a.numpy(), patches.current.owner.numpy()])
            if device_flood:
                self.assertEqual(int(patches._flood_pair_count.numpy()[0]), 1)
        expected = np.zeros(len(results[0][0]))
        expected[[1, 39, 41, 42]] = 0.5
        np.testing.assert_array_equal(results[0][0], expected)
        for flooded, serial in zip(*results, strict=True):
            np.testing.assert_array_equal(flooded, serial)

    def test_separated_carry_region_ignores_nearer_partner_history(self):
        """Carry a separated region's own anchor history without interpolating a nearer partner anchor's."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        self.assertEqual(int(patches.current.owner.numpy()[0]), int(patches.current.owner.numpy()[1]))
        patches.store(state)
        displacement = patches.previous.displacement.numpy()
        displacement[:2] = [[1.0e-3, 0, 0], [-1.0e-3, 0, 0]]
        patches.previous.displacement.assign(displacement)
        # Tilt the body and step the lifted contact onto a 5 mm ledge (> 0.02 * r) on rebuild so it forms a separate region while retaining the shared two-anchor history.
        angle = math.asin(0.05)
        pivot = wp.vec3(0.1, 0, 0)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)
        lifted = wp.quat_rotate(rotation, wp.vec3(-0.2, 0, 0.006)) + pivot
        state.body_q.assign([wp.transform(pivot - wp.quat_rotate(rotation, pivot), rotation), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([[-0.1, 0, 0.006], [0.1, 0, 0]])
        contacts.rigid_contact_point1.assign([[lifted[0], 0, 0.005], [0.1, 0, 0]])
        for friction_gap_limit in (math.inf, 0.005):
            with self.subTest(friction_gap_limit=friction_gap_limit):
                displacements = []
                for partner_valid in (1, 0):
                    valid = patches.previous.valid.numpy()
                    valid[1] = partner_valid
                    patches.previous.valid.assign(valid)
                    patches.build(
                        model,
                        state,
                        contacts,
                        shape_material_mu=model.shape_material_mu,
                        friction_gap_limit=friction_gap_limit,
                    )
                    owner = patches.current.owner.numpy()
                    self.assertNotEqual(int(owner[0]), int(owner[1]))
                    self.assertEqual(int(patches.current.source.numpy()[0]), 0)
                    displacements.append(patches.current.displacement.numpy()[0])
                np.testing.assert_allclose(displacements[0], displacements[1], atol=1.0e-9)

    def test_contact_churn_preserves_error_at_current_points(self):
        """Preserve a sticking region's history even when every contact sample changes."""
        points = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], dtype=np.float32)
        model, state, contacts, patches = _patch_fixture(points)
        patches.store(state)
        points = points[[3, 1, 0, 2]] * 0.98
        contacts.rigid_contact_point0.assign(points)
        contacts.rigid_contact_point1.assign(points)
        state.body_q.assign([wp.transform(wp.vec3(0.001, 0, 0), wp.quat_identity()), wp.transform_identity()])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        active = patches.current.valid.numpy() != 0
        np.testing.assert_allclose(patches.view.point_a.numpy()[active], patches.current.center.numpy()[active])
        np.testing.assert_allclose(patches.view.point_b.numpy()[active], patches.current.center.numpy()[active])
        np.testing.assert_allclose(np.linalg.norm(patches.view.phi.numpy()[active], axis=1), 0.001, atol=1.0e-7)
        self.assertTrue(np.all(patches.current.source.numpy()[active] >= 0))

    def test_contact_migration_transports_twist_to_new_lever_arms(self):
        """Preserve a region's twist rather than copying error from old lever arms."""
        points = np.array([[-0.1, 0, 0], [0.1, 0, 0]], dtype=np.float32)
        model, state, contacts, patches = _patch_fixture(points)
        patches.store(state)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.01)
        state.body_q.assign([wp.transform(wp.vec3(0), rotation), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([wp.quat_rotate(wp.quat_inverse(rotation), wp.vec3(*p)) for p in points])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        before = patches.view.phi.numpy()[:2].copy()
        self.assertGreater(np.linalg.norm(before), 0.001)
        patches.store(state)
        points *= 0.8
        contacts.rigid_contact_point0.assign([wp.quat_rotate(wp.quat_inverse(rotation), wp.vec3(*p)) for p in points])
        contacts.rigid_contact_point1.assign(points)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        np.testing.assert_allclose(patches.view.phi.numpy()[:2], 0.8 * before, atol=1.0e-7)
        self.assertTrue((patches.current.source.numpy()[:2] >= 0).all())

    def test_coincident_contacts_use_one_anchor(self):
        """Reject duplicate witnesses that would create two coincident friction constraints."""
        _, _, _, patches = _patch_fixture([[0, 0, 0]] * 4)
        self.assertEqual(np.count_nonzero(patches.view.weight.numpy()), 1)
        self.assertEqual(float(patches.view.weight.numpy().sum()), 1.0)

    def test_warmstart_uses_patch_load_when_anchor_normal_is_unloaded(self):
        """Keep a cached tangent supported when other normals carry the load."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0, 0, 0], [0.1, 0, 0]])
        patches.current.tangent_impulse.assign([[0.8, 0, 0], [0, 0, 0], [0.8, 0, 0]] + [[0, 0, 0]] * 5)
        patches.store(state)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        slots = wp.array([0, 3, 4], dtype=int, device=_DEVICE)
        worlds = wp.zeros(3, dtype=int, device=_DEVICE)
        paths = wp.zeros(3, dtype=int, device=_DEVICE)
        lengths = wp.array([3, 1, 3], dtype=int, device=_DEVICE)
        parents = wp.array([[-1, 0, 0, -1, -1, 4, 4]], dtype=int, device=_DEVICE)
        mu = wp.array([[0.5] * 7], dtype=float, device=_DEVICE)
        impulses = wp.array([[0, 0, 0, 4, 0, 0, 0]], dtype=float, device=_DEVICE)
        wp.launch(
            link_patch_rows,
            dim=3,
            inputs=[contacts.rigid_contact_count, patches.view, worlds, slots, paths, lengths, 0, parents, mu],
            device=_DEVICE,
        )
        wp.launch(
            seed_patch_impulses,
            dim=3,
            inputs=[
                contacts.rigid_contact_count,
                patches.current,
                patches.previous,
                state.body_q,
                worlds,
                slots,
                paths,
                lengths,
                0,
                parents,
                mu,
                impulses,
                1.0,
                1.0,
                wp.zeros(1, dtype=float, device=_DEVICE),
            ],
            device=_DEVICE,
        )
        result = impulses.numpy()[0]
        self.assertAlmostEqual(float(np.linalg.norm(result[1:3])), 0.8)
        self.assertAlmostEqual(float(np.linalg.norm(result[5:7])), 0.8)

    def test_seed_bounds_matched_warmstart_without_patch_history(self):
        """Keep a contact-matched friction seed inside the pooled patch cone on an anchor without patch history."""
        _model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        self.assertEqual(int(patches.current.source.numpy()[0]), -1)
        slots = wp.zeros(1, dtype=int, device=_DEVICE)
        lengths = wp.array([3], dtype=int, device=_DEVICE)
        mu = wp.array([[0.5, 0.25, 0.25] + [0.0] * 5], dtype=float, device=_DEVICE)
        # Cone radius is 0.25 times the region load: 1.0 or 0.0 on the anchor alone, or 0.5 on a linked row 3.
        unlinked = [-1] * 8
        linked = [3, -1, -1, 0] + [-1] * 4
        cases = (
            (unlinked, 1.0, 0.0, (0.15, -0.1), (0.15, -0.1)),
            (unlinked, 1.0, 0.0, (0.3, -0.2), (0.2080, -0.1387)),
            (linked, 0.0, 0.5, (0.3, -0.2), (0.1040, -0.0693)),
            (unlinked, 0.0, 0.0, (0.3, -0.2), (0.0, 0.0)),
        )
        for row_parents, anchor_normal, linked_normal, seeded_tangent, expected_tangent in cases:
            with self.subTest(anchor_normal=anchor_normal, linked_normal=linked_normal, seed=seeded_tangent):
                parents = wp.array([row_parents], dtype=int, device=_DEVICE)
                seeded = [anchor_normal, *seeded_tangent, linked_normal] + [0.0] * 4
                impulses = wp.array([seeded], dtype=float, device=_DEVICE)
                wp.launch(
                    seed_patch_impulses,
                    dim=1,
                    inputs=[
                        contacts.rigid_contact_count,
                        patches.current,
                        patches.previous,
                        state.body_q,
                        slots,
                        slots,
                        slots,
                        lengths,
                        0,
                        parents,
                        mu,
                        impulses,
                        1.0,
                        1.0,
                        wp.zeros(1, dtype=float, device=_DEVICE),
                    ],
                    device=_DEVICE,
                )
                result = impulses.numpy()[0]
                np.testing.assert_allclose(result[1:3], expected_tangent, atol=1.0e-4)
                np.testing.assert_array_equal(np.delete(result, [1, 2]), np.delete(np.float32(seeded), [1, 2]))

    def test_anchors_without_rows_keep_history(self):
        """Keep a valid anchor and its cached impulse when its region gets no friction rows this step."""
        _model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        cached = [[0.1, 0.2, 0.0]] + [[0.0, 0.0, 0.0]] * 7
        zeros = wp.zeros(1, dtype=int, device=_DEVICE)
        parents = wp.array([[-1] * 8], dtype=int, device=_DEVICE)
        mu = wp.zeros((1, 8), dtype=float, device=_DEVICE)
        impulses = wp.zeros((1, 8), dtype=float, device=_DEVICE)
        qd = wp.zeros(2, dtype=wp.spatial_vector, device=_DEVICE)
        com = wp.zeros(2, dtype=wp.vec3, device=_DEVICE)
        for slot, length, load, retained in ((-1, 3, 0.0, 1), (0, 1, 2.0, 1), (0, 1, 0.0, 0)):
            with self.subTest(slot=slot, slots_needed=length):
                impulses.assign([[load] + [0.0] * 7])
                patches.current.valid.assign([1] + [0] * 7)
                patches.current.tangent_impulse.assign(cached)
                wp.launch(
                    finish_patch_impulses,
                    dim=1,
                    inputs=[
                        contacts.rigid_contact_count,
                        patches.current,
                        state.body_q,
                        state.body_q,
                        qd,
                        com,
                        wp.zeros(2, dtype=int, device=_DEVICE),
                        None,
                        zeros,
                        wp.array([slot], dtype=int, device=_DEVICE),
                        zeros,
                        wp.array([length], dtype=int, device=_DEVICE),
                        0,
                        parents,
                        mu,
                        impulses,
                        0.005,
                    ],
                    device=_DEVICE,
                )
                self.assertEqual(int(patches.current.valid.numpy()[0]), retained)
                np.testing.assert_array_equal(
                    patches.current.tangent_impulse.numpy()[0], np.asarray(cached[0], dtype=np.float32)
                )

    def test_stationary_history_does_not_accumulate_roundoff(self):
        """Avoid accumulating world round-trip error while a transformed contact remains stationary."""
        model, state, contacts, patches = _patch_fixture([[0.02, -0.03, 0.0]])
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.5, 0.8)), 1.1)
        state.body_q.assign([wp.transform(wp.vec3(1.3, -0.7, 2.1), rotation), wp.transform_identity()])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        for _ in range(100):
            patches.store(state)
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
            # Each step's world round trip may round in float32 on the device, but the
            # carried displacement must not grow with the number of stationary steps.
            np.testing.assert_allclose(patches.view.phi.numpy()[0], [0.0, 0.0], atol=1.0e-7)

    def test_filtered_members_carry_history_without_starting_it(self):
        """Carry existing anchors through a friction-filtered step with zero weight, and never create new ones."""
        model, state, contacts, patches = _patch_fixture([[-0.05, 0, 0], [0.05, 0, 0]])
        patches.store(state)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, friction_gap_limit=-1.0)
        self.assertEqual(int(patches.current.valid.numpy().sum()), 2)
        self.assertTrue((patches.current.source.numpy()[:2] >= 0).all())
        self.assertEqual(float(patches.view.weight.numpy().max()), 0.0)
        patches.previous.valid.zero_()
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, friction_gap_limit=-1.0)
        self.assertEqual(int(patches.current.valid.numpy().sum()), 0)
        self.assertEqual(float(patches.view.weight.numpy().max()), 0.0)


def _run_rolling(
    geometry, device, launches=((0.0, 1, None),), *, friction_anchor_beta=None, segments=64, hz=240, deterministic=False
):
    """Roll one generated wheel per world for one second and average each world's speed over its final quarter.

    Each launch is a ``(phase, direction, mu)`` world: ``phase`` turns the wheel about its axle [rad] before launch,
    which selects the facet it first lands on, and ``mu`` overrides the default friction coefficient unless ``None``.
    Returns ``(pose, velocity, mean_velocity)`` per launch.
    """
    builder = newton.ModelBuilder()
    mesh = newton.Mesh.create_cylinder(radius=0.05, half_height=0.025, segments=segments)
    for phase, _direction, mu in launches:
        shape_kwargs = {} if mu is None else {"cfg": newton.ModelBuilder.ShapeConfig(mu=mu)}
        builder.begin_world()
        builder.add_ground_plane(**shape_kwargs)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(phase))
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.05), rotation))
        if geometry == "sphere":
            builder.add_shape_sphere(body, radius=0.05, **shape_kwargs)
        elif geometry in ("mesh", "convex_hull"):
            getattr(builder, "add_shape_" + geometry)(body, mesh=mesh, **shape_kwargs)
        else:
            rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
            add_shape = getattr(builder, "add_shape_" + geometry)
            add_shape(body, radius=0.05, half_height=0.025, xform=wp.transform(wp.vec3(0), rotation), **shape_kwargs)
        builder.end_world()
    model = builder.finalize(device=device)
    kwargs = {} if friction_anchor_beta is None else {"friction_anchor_beta": friction_anchor_beta}
    solver = newton.solvers.SolverSteel(model, **kwargs)
    pipeline = newton.CollisionPipeline(
        model, deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
    )
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    s0.joint_qd.assign(np.ravel([[direction, 0, 0, 0, 20 * direction, 0] for _phase, direction, _mu in launches]))
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    control = model.control()
    final_velocity = []
    for step in range(hz):
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 1.0 / hz)
        s0, s1 = s1, s0
        if step >= 3 * hz // 4:
            # CPU arrays expose their buffer; copy before the states swap.
            final_velocity.append(s0.body_qd.numpy().copy())
    poses, velocities, mean_velocities = s0.body_q.numpy(), s0.body_qd.numpy(), np.mean(final_velocity, axis=0)
    return [(poses[i], velocities[i], mean_velocities[i]) for i in range(len(launches))]


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionRolling(unittest.TestCase):
    """Rolling, resting and twisting bodies under default patch friction."""

    def test_default_friction_preserves_free_rolling(self):
        """Match velocity-only free rolling without adding a persistent rearward friction force."""
        device = _DEVICE
        for geometry in ("sphere", "capsule", "cylinder", "mesh", "convex_hull"):
            results = []
            # Isolate displacement persistence from row reduction on faceted
            # wheels: a negligible positive gain keeps the same patch rows with
            # effectively no positional correction. The separate tessellation
            # matrix compares default patches against full point friction.
            reference_beta = 1.0e-8 if geometry in ("mesh", "convex_hull") else 0.0
            # At 240 Hz the 64-facet wheel advances almost one facet per step.
            # Resolve facet crossings for this strict persistence comparison;
            # the tessellation matrix below retains the coarse-timestep cases.
            hz = 1920 if geometry in ("mesh", "convex_hull") else 240
            for kwargs in ({"friction_anchor_beta": reference_beta}, {}):
                (result,) = _run_rolling(geometry, device, hz=hz, deterministic=True, **kwargs)
                self.assertTrue(all(np.isfinite(value).all() for value in result))
                results.append(result)
            with self.subTest(geometry=geometry):
                reference, actual = results
                self.assertAlmostEqual(float(actual[0][0]), float(reference[0][0]), delta=0.01)
                # Patch rows on a faceted wheel wobble laterally (the point-friction wheel stays within
                # 0.3 mm); keep the lateral error inside the tessellation matrix's 3% travel bound.
                lateral_bound = 0.02 if geometry in ("mesh", "convex_hull") else 0.01
                self.assertLess(abs(float(actual[0][1] - reference[0][1])), lateral_bound)
                # Facet impacts lose energy even without positional correction;
                # compare averaged speed rather than individual impact phases.
                self.assertAlmostEqual(float(actual[2][0]), float(reference[2][0]), delta=0.02)
                self.assertAlmostEqual(float(actual[2][4]), float(reference[2][4]), delta=0.4)
                self.assertLess(abs(float(actual[2][1])), 0.01)
                if geometry not in ("mesh", "convex_hull"):
                    self.assertAlmostEqual(float(actual[1][0]), float(reference[1][0]), delta=0.01)
                    self.assertAlmostEqual(float(actual[1][4]), float(reference[1][4]), delta=0.2)
                    self.assertGreater(float(actual[1][0]), 0.9)
                    self.assertLess(abs(float(actual[1][0] - 0.05 * actual[1][4])), 0.01)

    def test_faceted_rolling_across_tessellation_direction_and_timestep(self):
        """Bound patch approximation error across coarse and fine faceted wheels."""
        device = _DEVICE
        # A coarse-timestep wheel bounces from facet to facet, so one trajectory is
        # chaotic: the starting facet, or a round-off change in contact order, moves
        # its one-second travel by centimetres, for point friction as much as for
        # patches. Fix the contact order and compare the means over evenly spaced
        # starting facet phases, so each case checks the approximation rather than
        # one draw of that spread. Phases and directions run as worlds of one model.
        phase_count = 4
        directions = (-1, 1)
        for geometry in ("mesh", "convex_hull"):
            for segments in (32, 64, 128):
                phases = [2.0 * np.pi / segments * k / phase_count for k in range(phase_count)]
                launches = [(phase, direction, None) for direction in directions for phase in phases]
                # Frictionless wheels launched forward must fail the same travel bound.
                controls = [(phase, 1, 0.0) for phase in phases]
                for hz in (120, 240):
                    case = {"segments": segments, "hz": hz, "deterministic": True}
                    references = _run_rolling(geometry, device, launches, friction_anchor_beta=0.0, **case)
                    actuals = _run_rolling(geometry, device, launches + controls, **case)
                    for i, direction in enumerate(directions):
                        runs = slice(i * phase_count, (i + 1) * phase_count)
                        reference = [np.mean([r[k] for r in references[runs]], axis=0) for k in range(3)]
                        actual = [np.mean([a[k] for a in actuals[runs]], axis=0) for k in range(3)]
                        with self.subTest(geometry=geometry, segments=segments, hz=hz, direction=direction):
                            for result in actuals[runs]:
                                self.assertTrue(all(np.isfinite(value).all() for value in result))
                            # A two-location friction wrench approximates the
                            # per-contact reference. Bound its one-second travel
                            # error to 3% and mean speed error to 6% of launch speed;
                            # include lateral motion so steering errors cannot hide.
                            self.assertLess(np.max(np.abs(actual[0][:2] - reference[0][:2])), 0.03)
                            self.assertLess(abs(float(actual[2][0] - reference[2][0])), 0.06)
                            # Facet rocking can change the phase of lateral
                            # oscillations; bound their absolute speed as well
                            # as the lateral displacement checked above.
                            self.assertLess(abs(float(actual[2][1])), 0.05)
                            # Same 6% margin on the 20 rad/s launch spin.
                            self.assertLess(abs(float(actual[2][4] - reference[2][4])), 1.2)
                        if direction == 1:
                            control = np.mean([a[0] for a in actuals[-phase_count:]], axis=0)
                            with self.subTest(geometry=geometry, segments=segments, hz=hz, control="frictionless"):
                                self.assertGreater(np.max(np.abs(control[:2] - reference[0][:2])), 0.03)

    def test_default_friction_keeps_a_box_stack_at_rest(self):
        """Settle an ordinary stack without grasp-specific settings or anchor opt-in."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for height in (0.05, 0.151, 0.252):
            body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, height), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        for _ in range(240):
            s0.clear_forces()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, 1.0 / 240.0)
            s0, s1 = s1, s0
        poses, velocities = s0.body_q.numpy(), s0.body_qd.numpy()
        self.assertTrue(np.isfinite(poses).all() and np.isfinite(velocities).all())
        np.testing.assert_allclose(poses[:, 2], [0.05, 0.15, 0.25], atol=0.005)
        self.assertLess(float(np.max(np.abs(poses[:, :2]))), 0.005)
        self.assertLess(float(np.max(np.linalg.norm(velocities[:, :3], axis=1))), 0.05)
        self.assertGreater(np.count_nonzero(solver._friction_patches.previous.valid.numpy()), 0)

    def test_patch_resists_twist_and_releases_above_its_limit(self):
        """Resist a static yaw torque with separated anchors, but permit a larger torque to spin."""
        device = _DEVICE
        for torque in (0.2, 1.0):
            with self.subTest(torque=torque), wp.ScopedDevice(device):
                builder = newton.ModelBuilder()
                builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
                body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
                builder.add_shape_box(
                    body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=125, mu=0.5)
                )
                model = builder.finalize()
                solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, iterations=64)
                pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
                contacts = pipeline.contacts()
                s0, s1 = model.state(), model.state()
                control = model.control()
                for _ in range(100):
                    s0.body_f.assign([[0, 0, 0, 0, 0, torque]])
                    pipeline.collide(s0, contacts)
                    solver.step(s0, s1, control, contacts, 0.005)
                    s0, s1 = s1, s0
                angular_speed = abs(float(s0.body_qd.numpy()[0, 5]))
                self.assertTrue(np.isfinite(s0.body_q.numpy()).all())
                if torque == 0.2:
                    self.assertLess(angular_speed, 0.01)
                    self.assertLess(abs(float(s0.body_q.numpy()[0, 5])), 0.01)
                else:
                    self.assertGreater(angular_speed, 1.0)


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionGraspHistory(unittest.TestCase):
    """Patch history through grasps, geometry edits, resets and friction notifications."""

    def test_curved_grasp_preserves_history_under_small_disturbances(self):
        """Bound held sphere/capsule drift despite repeated small relative rotations."""
        device = _DEVICE
        with wp.ScopedDevice(device):
            for geometry in ("sphere", "capsule"):
                drifts = []
                for enabled in (False, True):
                    model, jaws, obj = _build_v_jaws(5.0, geometry)
                    # Four iterations leave point friction under-converged on curved contacts.
                    kwargs = dict(_SQUEEZE_SOLVER, iterations=4)
                    if not enabled:
                        kwargs["friction_anchor_beta"] = 0.0
                    solver = newton.solvers.SolverSteel(model, **kwargs)
                    pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn")
                    contacts = pipeline.contacts()
                    s0, s1 = model.state(), model.state()
                    control = model.control()
                    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
                    relative_height = []
                    retained = []
                    for step in range(600):
                        if step >= 100:
                            # External pose disturbances exercise history through
                            # normal changes, even when stiction resists the torque.
                            q = s0.joint_q.numpy()
                            angle = 2.0e-4 * (np.sin(step * 0.07) - np.sin((step - 1) * 0.07))
                            q[-4:] = np.asarray(
                                wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(angle)) * wp.quat(*q[-4:])
                            )
                            s0.joint_q.assign(q)
                            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
                        pipeline.collide(s0, contacts)
                        s0.clear_forces()
                        force = s0.body_f.numpy()
                        force[obj, 4] = 2.0e-4 * np.sin(step * 0.07)
                        s0.body_f.assign(force)
                        solver.step(s0, s1, control, contacts, 0.005)
                        s0, s1 = s1, s0
                        pose = s0.body_q.numpy()
                        self.assertTrue(np.isfinite(pose).all())
                        relative_height.append(pose[obj, 2] - pose[jaws[0], 2])
                        if enabled and step >= 100:
                            retained.append(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0) >= 2)
                    drifts.append(float(np.ptp(relative_height[100:])))
                    if enabled:
                        with self.subTest(geometry=geometry):
                            self.assertGreater(np.mean(retained), 0.8)
                            self.assertLess(drifts[-1], 1.0e-4)
                with self.subTest(geometry=geometry):
                    # Anchoring must at least halve the anchor-free drift.
                    self.assertGreater(drifts[0], 2 * drifts[1])

    def test_default_patch_friction_and_explicit_opt_out(self):
        """Build persistent patches by default while retaining an explicit velocity-only opt-out."""
        device = _DEVICE
        for kwargs, enabled in (({}, True), ({"friction_anchor_beta": 0.0}, False)):
            with self.subTest(enabled=enabled):
                _, solver, _, step = _ground_box(device, **kwargs)
                for _ in range(3):
                    step()
                self.assertEqual(solver._friction_anchors_enabled, enabled)
                if enabled:
                    self.assertAlmostEqual(solver.friction_anchor_beta, 0.2)
                    self.assertEqual(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0), 2)
                else:
                    self.assertFalse(hasattr(solver._friction_patches, "fixed_normal"))

    def test_rocking_cube_assigns_friction_only_to_supported_edge(self):
        """Retire the lifted face anchor before building rows for a cube resting on one edge."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        builder.rigid_gap = 1.0e-4
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_gap_gate=1.0e-4)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 0.005)
        self.assertEqual(np.count_nonzero(solver._friction_patches.previous.valid.numpy()), 2)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 60.0)
        translation = wp.vec3(-0.1, 0, 0) - wp.quat_rotate(rotation, wp.vec3(-0.1, 0, -0.1))
        transform = np.array([*translation, *rotation], dtype=np.float32)
        s1.joint_q.assign(transform)
        newton.eval_fk(model, s1.joint_q, s1.joint_qd, s1)
        pipeline.collide(s1, contacts)
        solver.step(s1, s0, model.control(), contacts, 0.005)
        patches = solver._friction_patches
        active = patches.view.weight.numpy() > 0
        self.assertEqual(np.count_nonzero(active), 2)
        np.testing.assert_allclose(patches.current.anchor_a.numpy()[active, 0], -0.1, atol=1.0e-6)

    def test_shape_translation_retires_anchors_outside_new_geometry(self):
        """Retire the old contact footprint after changing a shape's local transform."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 0.005)
        patches = solver._friction_patches
        self.assertGreater(np.count_nonzero(patches.previous.valid.numpy()), 0)

        transforms = model.shape_transform.numpy()
        transforms[box, 0] = 1.0
        model.shape_transform.assign(transforms)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        pipeline.collide(s1, contacts)
        patches.build(model, s1, contacts, shape_material_mu=model.shape_material_mu)
        active = patches.current.valid.numpy() != 0
        self.assertEqual(np.count_nonzero(active), 2)
        np.testing.assert_array_equal(patches.current.source.numpy()[active], [-1, -1])
        local_x = patches.current.anchor_a.numpy()[active, 0]
        self.assertTrue(np.all(local_x >= 0.89), "friction still acts on the removed x=-0.1..0.1 footprint")

    def test_rejected_contact_history_keeps_correct_reset_world(self):
        """Keep world ownership valid when contact order changes and normal gates reject rows."""
        device = _DEVICE
        template = newton.ModelBuilder()
        template.add_ground_plane()
        body = template.add_body()
        template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_gap_gate=0.001)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=2).contacts()
        shape_body = model.shape_body.numpy()
        boxes = np.flatnonzero(shape_body >= 0)
        grounds = np.flatnonzero(shape_body < 0)
        contacts.rigid_contact_count.assign([2])
        contacts.rigid_contact_shape0.assign(boxes)
        contacts.rigid_contact_shape1.assign(grounds)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 2)
        contacts.rigid_contact_point0.zero_()
        contacts.rigid_contact_point1.zero_()
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, model.control(), contacts, 0.005)
        patches = solver._friction_patches
        self.assertEqual(int(patches.previous.valid.numpy().sum()), 2)

        contacts.rigid_contact_shape0.assign(boxes[::-1].copy())
        contacts.rigid_contact_shape1.assign(grounds[::-1].copy())
        lifted = s1.joint_q.numpy().reshape(2, 7)
        lifted[:, 2] += 0.002
        s1.joint_q.assign(lifted.ravel())
        newton.eval_fk(model, s1.joint_q, s1.joint_qd, s1)
        solver.step(s1, s0, model.control(), contacts, 0.005)
        self.assertTrue((solver._contact_slot.numpy()[:2] == -1).all())
        bodies = patches.previous.body_a.numpy()[:2]
        worlds = model.body_world.numpy()[bodies]
        np.testing.assert_array_equal(np.sort(worlds), [0, 1])
        solver.reset(s0, wp.array([True, False, False], dtype=bool, device=device))
        valid = patches.previous.valid.numpy()[:2]
        np.testing.assert_array_equal(valid, (worlds != 0).astype(np.int32))

    def test_shape_updates_refresh_geometry_and_keep_history(self):
        """Refresh broadphase bounds without discarding anchors on unchanged geometry."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=_DEVICE)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
        patches = solver._friction_patches
        radius = patches.body_radius.numpy().copy()
        patches.previous.valid.fill_(1)
        model.shape_collision_radius.assign(model.shape_collision_radius.numpy() * 2)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        np.testing.assert_allclose(patches.body_radius.numpy(), 2 * radius)
        self.assertEqual(np.count_nonzero(patches.previous.valid.numpy()), patches.previous.valid.shape[0])

    def test_gap_filtered_step_keeps_anchor_history(self):
        """Carry a region's anchors through a step in which the gap filter removes every friction row."""
        device = _DEVICE
        with wp.ScopedDevice(device):
            _model, solver, _contacts, step = _ground_box(device, contact_friction_gap_max=0.001)
            patches = solver._friction_patches
            for _ in range(40):
                step()
            self.assertGreater(int((patches.current.source.numpy() >= 0).sum()), 0)
            solver.contact_friction_gap_max = -1.0
            step()
            self.assertEqual(float(patches.view.weight.numpy().max()), 0.0)
            self.assertGreater(int(patches.previous.valid.numpy().sum()), 0)
            solver.contact_friction_gap_max = 0.001
            step()
            weights = patches.view.weight.numpy()
            sources = patches.current.source.numpy()
            self.assertGreater(int(((weights > 0) & (sources >= 0)).sum()), 0)

    def test_notified_friction_edits_reach_the_patch_builder(self):
        """Build patches from notified friction edits, in place or replaced, in eager and captured steps."""
        for replace in (False, True):
            for capture in (False, True):
                with self.subTest(replace=replace, capture=capture), wp.ScopedDevice(_DEVICE):
                    _check_notified_friction_edit(self, _DEVICE, replace, capture)


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionAnchorSelection(unittest.TestCase):
    """Anchor selection, friction rows and reported contact forces of patch friction."""

    def test_anchor_selection_respects_contact_gap_filters(self):
        """Keep filtered extreme points from removing friction from a loaded middle contact."""
        for gate in ("contact_friction_gap_max", "contact_gap_gate"):
            with self.subTest(gate=gate), wp.ScopedDevice(_DEVICE):
                builder = newton.ModelBuilder()
                ground = builder.add_ground_plane()
                body = builder.add_body()
                box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
                model = builder.finalize()
                solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, **{gate: 0.001})
                contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
                contacts.rigid_contact_count.assign([3])
                contacts.rigid_contact_shape0.assign([box] * 3)
                contacts.rigid_contact_shape1.assign([ground] * 3)
                contacts.rigid_contact_point0.assign([[-0.08, 0, 0.002], [0, 0, 0], [0.08, 0, 0.002]])
                contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
                contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
                solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
                rows = solver._mf_row_type.numpy()[0, : solver._mf_constraint_count.numpy()[0]]
                self.assertEqual(np.count_nonzero(rows == PGS_CONSTRAINT_TYPE_FRICTION), 2)
                np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0, 1, 0])

    def test_cuda_planar_patch_reduces_friction_rows(self):
        """Retain a box face's four normals while using only two friction anchors."""
        with wp.ScopedDevice(_DEVICE):
            builder = newton.ModelBuilder()
            builder.add_ground_plane()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            model = builder.finalize()
            solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, articulation_constraint_max=64)
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, contact_matching="latest")
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            solver.step(state, model.state(), model.control(), contacts, 0.005)
            rows = np.concatenate(
                [
                    solver._row_type.numpy()[0, : solver._constraint_count.numpy()[0]],
                    solver._mf_row_type.numpy()[0, : solver._mf_constraint_count.numpy()[0]],
                ]
            )
            normals = int(np.count_nonzero(rows == PGS_CONSTRAINT_TYPE_CONTACT))
            friction = int(np.count_nonzero(rows == PGS_CONSTRAINT_TYPE_FRICTION))
            self.assertEqual(normals, 4)
            self.assertEqual(friction, 4)

    def test_contact_churn_reports_linear_force_but_not_a_wrench(self):
        """Compare the linear export with solved rows under an off-centre load after churn."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, iterations=64)
        # A pipeline publishes the contact capacity; the contacts are written by hand and never collided.
        contacts = newton.CollisionPipeline(model, rigid_contact_max=4, soft_contact_max=0).contacts()
        contacts.rigid_contact_count.assign([4])
        contacts.rigid_contact_shape0.assign([box] * 4)
        contacts.rigid_contact_shape1.assign([ground] * 4)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 4)
        points = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], dtype=np.float32)
        contacts.rigid_contact_point0.assign(points + np.array([0, 0, -0.1], dtype=np.float32))
        contacts.rigid_contact_point1.assign(points)
        s0, s1 = model.state(), model.state()
        dt = 0.005
        solver.step(s0, s1, model.control(), contacts, dt)
        points[:, :2] *= 0.8
        contacts.rigid_contact_point0.assign(points + np.array([0, 0, -0.1], dtype=np.float32))
        contacts.rigid_contact_point1.assign(points)
        # The x force and z torque correspond to an off-centre tangential load.
        s1.body_f.assign([[1, 0, 0, 0, 0, 0.05]])
        observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
        solver.step(s1, s0, model.control(), contacts, dt, observables=observables)
        self.assertGreater(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0), 0)
        count = int(solver._mf_constraint_count.numpy()[0])
        self.assertTrue(np.all(solver._contact_path.numpy()[:4] == 1))
        solved = np.einsum("ij,i->j", solver._mf_J_a.numpy()[0, :count], solver._mf_impulses.numpy()[0, :count]) / dt
        self.assertGreater(np.linalg.norm(solved[3:]), 0.01, "fixture must exercise a nonzero contact moment")
        reported = observables.contact_f.numpy().sum(axis=0)
        np.testing.assert_allclose(reported[:3], solved[:3], atol=1.0e-4)
        # Torque is explicitly unsupported by this export, including on the base
        # branch. Preserve that limitation visibly instead of asserting a wrench.
        np.testing.assert_array_equal(reported[3:], [0, 0, 0])

    def test_contact_forces_report_per_row_normal_load(self):
        """Report each contact's own normal force so a resting box's contact forces sum to its weight."""
        device = _DEVICE
        with wp.ScopedDevice(device):
            model, solver, contacts, step = _ground_box(device)
            observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
            for _ in range(100):
                step(observables)
            count = int(contacts.rigid_contact_count.numpy()[0])
            forces = observables.contact_f.numpy()[:count, :3]
        weight = float(model.body_mass.numpy()[0]) * 9.81
        self.assertGreaterEqual(count, 3)
        self.assertAlmostEqual(float(abs(forces[:, 2].sum())), weight, delta=0.05 * weight)
        self.assertLess(float(np.abs(forces[:, 2]).max()), weight)


def test_separated_contacts_of_a_touching_pair_hold_no_anchors(test, device):
    """Place friction only on the touching contact when its neighbours are separated inside the gap limit."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body()
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_friction_gap_max=0.005)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
        contacts.rigid_contact_count.assign([3])
        contacts.rigid_contact_shape0.assign([box] * 3)
        contacts.rigid_contact_shape1.assign([ground] * 3)
        contacts.rigid_contact_point0.assign([[-0.08, 0, 0.004], [0, 0, 0], [0.08, 0, 0.004]])
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
        solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
        np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0, 1, 0])


def test_lifted_contacts_on_same_witness_plane_hold_no_anchors(test, device):
    """Keep contacts sharing a flat witness surface in one region even when separation exceeds the midpoint band."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body()
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
        contacts.rigid_contact_count.assign([3])
        contacts.rigid_contact_shape0.assign([box] * 3)
        contacts.rigid_contact_shape1.assign([ground] * 3)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
        # Ends lifted 8 mm (> 0.04 * r) share the z=0 ground witness plane with the touching center contact.
        contacts.rigid_contact_point0.assign([[-0.08, 0, 0.008], [0, 0, 0], [0.08, 0, 0.008]])
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
        solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
        np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0, 1, 0])

        # Contacts on a genuinely stepped witness plane (z=0.02) remain a separate region.
        contacts.rigid_contact_point0.assign([[-0.08, 0, 0.02], [0, 0, 0], [0.08, 0, 0.02]])
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0.02], [0, 0, 0], [0.08, 0, 0.02]])
        solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
        np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0.5, 1.0, 0.5])


def test_band_boundary_contacts_group_alike_on_every_device(test, device):
    """Split two contacts a rounding step from the coplanarity band edge alike on every device and flood path."""
    f = np.float32
    n = np.array([0.6, 0, 0.8], dtype=f)
    m0 = np.zeros(3, dtype=f)
    m1 = np.nextafter(f(0.014), f(np.inf)) * n - f(0.05) * np.array([0.8, 0, -0.6], dtype=f)
    pa = np.stack([m0 + f(0.005) * n, m1 + f(0.015) * n])
    pb = np.stack([m0 - f(0.005) * n, m1 - f(0.015) * n])
    # Far, mutually separate fillers push the pair past the warp flood's contact threshold.
    for fillers in (0, 31):
        far = np.array([[10.0 + i, 0, 0] for i in range(fillers)], dtype=f).reshape(-1, 3)
        points0 = np.concatenate([pa, far + f(0.001) * n])
        points1 = np.concatenate([pb, far - f(0.001) * n])
        normals = np.tile(-n, (len(points1), 1))
        model, state, contacts, patches = _patch_fixture(points1, normals=normals, device=device)
        contacts.rigid_contact_point0.assign(points0)
        for device_flood in (True, False):
            with test.subTest(fillers=fillers, device_flood=device_flood):
                patches.device_flood = device_flood
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                np.testing.assert_array_equal(patches.current.owner.numpy()[:2], [0, 1])
                np.testing.assert_array_equal(patches.view.weight.numpy()[:2], [1, 1])


def test_separated_contacts_without_touch_keep_nearest_anchors(test, device):
    """Keep friction on the nearest contacts of a region that is only speculatively in contact."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body()
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_friction_gap_max=0.005)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
        contacts.rigid_contact_count.assign([3])
        contacts.rigid_contact_shape0.assign([box] * 3)
        contacts.rigid_contact_shape1.assign([ground] * 3)
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
        # The touching tolerance of this box is about 1.7 mm: the nearest contacts lie beyond
        # it and keep friction, and contacts beyond it from the nearest lose it.
        for gaps, weights in (([0.0003, 0.004, 0.0003], [0.5, 0, 0.5]), ([0.0049, 0.003, 0.0049], [0, 1, 0])):
            with test.subTest(gaps=gaps):
                contacts.rigid_contact_point0.assign([[-0.08, 0, gaps[0]], [0, 0, gaps[1]], [0.08, 0, gaps[2]]])
                solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
                np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], weights)


def test_separated_region_leaves_touching_anchor_history(test, device):
    """Carry a touching anchor's displacement past a separated region of the same pair that is seeded first."""
    builder = newton.ModelBuilder()
    ground = builder.add_ground_plane()
    body = builder.add_body()
    box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
    contacts = newton.CollisionPipeline(model, rigid_contact_max=2).contacts()
    contacts.rigid_contact_shape0.assign([box] * 2)
    contacts.rigid_contact_shape1.assign([ground] * 2)
    contacts.rigid_contact_normal.assign([[0, 0, -1]] * 2)
    contacts.rigid_contact_count.assign([1])
    contacts.rigid_contact_point0.zero_()
    contacts.rigid_contact_point1.zero_()
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, model.control(), contacts, 0.005)
    patches = solver._friction_patches
    anchor = int(np.flatnonzero(patches.previous.valid.numpy())[0])
    displacement = patches.previous.displacement.numpy()
    displacement[anchor] = [1.0e-3, 0.0, 0.0]
    patches.previous.displacement.assign(displacement)

    # Contact 0 is 10 mm off the ground: a region of its own, seeded before the touching contact 1,
    # with friction rows inside the friction gap limit and without them beyond it.
    contacts.rigid_contact_count.assign([2])
    contacts.rigid_contact_point0.assign([[0.05, 0, 0.01], [0, 0, 0]])
    contacts.rigid_contact_point1.assign([[0.05, 0, 0], [0, 0, 0]])
    for friction_gap_limit in (math.inf, 0.005):
        with test.subTest(friction_gap_limit=friction_gap_limit):
            patches.build(
                model,
                s1,
                contacts,
                shape_material_mu=model.shape_material_mu,
                friction_gap_limit=friction_gap_limit,
            )
            np.testing.assert_array_equal(patches.current.source.numpy()[:2], [-1, anchor])
            np.testing.assert_allclose(patches.current.displacement.numpy()[1, :2], [1.0e-3, 0.0], atol=1.0e-6)


class TestSteelFrictionAnchorGaps(unittest.TestCase):
    pass


for _fn in (
    test_separated_contacts_of_a_touching_pair_hold_no_anchors,
    test_lifted_contacts_on_same_witness_plane_hold_no_anchors,
    test_band_boundary_contacts_group_alike_on_every_device,
    test_separated_contacts_without_touch_keep_nearest_anchors,
    test_separated_region_leaves_touching_anchor_history,
):
    add_function_test(TestSteelFrictionAnchorGaps, _fn.__name__, _fn, devices=get_test_devices())


def _check_notified_friction_edit(test, device, replace, capture):
    """Edit friction after the anchors formed, notify, and require the next patch build to read it."""
    # A box held on a 0.3 rad incline by static friction carries patch anchors.
    builder = newton.ModelBuilder(gravity=(9.81 * np.sin(0.3), 0.0, -9.81 * np.cos(0.3)))
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, iterations=32)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()

    def advance():
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 0.005)
        state_0.assign(state_1)

    def patch_mu():
        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(count, 0)
        return solver._friction_patches.current.mu.numpy()[:count]

    for _ in range(20):
        advance()
    test.assertGreater(int(solver._friction_patches.previous.valid.numpy().sum()), 0)
    np.testing.assert_array_equal(patch_mu(), np.float32(0.5))
    if capture:
        with wp.ScopedCapture(device=device) as graph:
            advance()

    def run():
        if capture:
            wp.capture_launch(graph.graph)
        else:
            advance()

    mu = np.full(model.shape_count, 0.8, dtype=np.float32)
    if replace:
        model.shape_material_mu = wp.array(mu, dtype=wp.float32, device=device)
    else:
        model.shape_material_mu.assign(mu)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    run()
    np.testing.assert_array_equal(patch_mu(), np.float32(0.8))
    # Like the contact rows, the builder sees friction edits only through a notification.
    model.shape_material_mu.fill_(0.3)
    run()
    np.testing.assert_array_equal(patch_mu(), np.float32(0.8))


def test_disabled_material_options_keep_default_patches(test, device):
    """Keep ordinary patch defaults when the experimental material law is not enabled."""
    builder = newton.ModelBuilder()
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.05)
    model = builder.finalize(device=device)
    solver = SolverSteel(model)
    test.assertEqual(solver.friction_anchor_beta, 0.2)
    test.assertTrue(solver._friction_anchors_enabled)
    test.assertFalse(solver._contact_torsion_enabled)


def test_torsion_opt_in_keeps_default_patches(test, device):
    """Resolve omitted patch gain to default patch friction alongside torsion, without a warning."""
    options = {"device": device, "center_only": True}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual, solver, *_ = fixture(0.01, friction_anchor_beta=None, **options)
    test.assertEqual([str(w.message) for w in caught if "friction" in str(w.message)], [])
    reference, explicit, *_ = fixture(0.01, friction_anchor_beta=0.2, **options)
    test.assertTrue(solver._friction_anchors_enabled)
    test.assertTrue(explicit._friction_anchors_enabled)
    test.assertAlmostEqual(solver.friction_anchor_beta, 0.2)
    test.assertGreater(solver._torsion_stats["rows"], 0)
    for name in reference:
        np.testing.assert_array_equal(actual[name], reference[name], err_msg=name)


class TestPatchMaterialCompatibility(unittest.TestCase):
    pass


for _fn in (test_disabled_material_options_keep_default_patches, test_torsion_opt_in_keeps_default_patches):
    add_function_test(TestPatchMaterialCompatibility, _fn.__name__, _fn, devices=get_cuda_test_devices())


_COUPLED_MODES = MODES[1:]
_MODE_MU = 0.5
_MODE_SLIP = math.atan(_MODE_MU)
_MODE_TOLERANCE = 1.0e-4


class _ModeScene:
    """One box on an incline or one sliding sphere per world, stepped in place so steps can be captured."""

    def __init__(
        self,
        test,
        device,
        response,
        mode,
        *,
        scene="incline",
        angle=0.0,
        articulated=False,
        worlds=1,
        variant=None,
        mu=_MODE_MU,
        **solver_kwargs,
    ):
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        cfg = newton.ModelBuilder.ShapeConfig(mu=mu, gap=0.0, restitution=0.0, density=500.0)
        tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(angle))
        world.add_shape_box(-1, hx=2.0, hy=2.0, hz=0.05, xform=wp.transform((0.0, 0.0, -0.05), tilt), cfg=cfg)
        if scene == "incline":
            pose = wp.transform(wp.quat_rotate(tilt, wp.vec3(0.0, 0.0, 0.05)), tilt)
        else:
            pose = wp.transform((0.0, 0.0, 0.05), wp.quat_identity())
        body = (world.add_link if articulated else world.add_body)(xform=pose)
        if articulated:
            joint = world.add_joint_d6(
                parent=-1,
                child=body,
                parent_xform=pose,
                linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
                angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
            )
            world.add_articulation([joint])
        if scene == "incline":
            world.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
        else:
            world.add_shape_sphere(body, radius=0.05, cfg=cfg)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, worlds)
        self.model = builder.finalize(device=device)
        args = {
            **_response_options(response),
            "friction_mode": mode,
            "friction_anchor_beta": 0.0,
            "iterations": 32,
            "free_body_constraint_max": 64,
            "articulation_constraint_max": 64,
            "row_watermark": True,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        }
        args.update(solver_kwargs)
        overrides = COLORED_VARIANTS[variant][0] if variant else {}
        with kernel_overrides(overrides):
            self.solver = SolverSteel(self.model, **args)
        if variant:
            select_colored_variant(test, self.solver, variant)
        self.pipeline = newton.CollisionPipeline(
            self.model, rigid_contact_max=16 * worlds, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        self.contacts = self.pipeline.contacts()
        self.state_in, self.state_out = self.model.state(), self.model.state()
        self.control = self.model.control()
        if scene == "sphere":
            # Sliding along x without spin.
            qd = self.state_in.joint_qd.numpy().reshape(worlds, 6)
            qd[:, 0] = 2.0
            self.state_in.joint_qd.assign(qd.reshape(-1))
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)

    def step(self, steps=1):
        for _ in range(steps):
            self.state_in.clear_forces()
            self.pipeline.collide(self.state_in, self.contacts)
            self.solver.step(self.state_in, self.state_out, self.control, self.contacts, DT)
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(self.state_in, name), getattr(self.state_out, name))

    def velocity(self):
        return self.state_in.body_qd.numpy().astype(np.float64)

    def run(self, steps):
        trace = []
        for _ in range(steps):
            self.step()
            trace.append(self.velocity())
        return np.asarray(trace)


def _mode_trace(test, device, response, mode, steps, **kwargs):
    return _ModeScene(test, device, response, mode, **kwargs).run(steps)


def test_colored_incline_tracks_immediate(test, device):
    """Follow immediate's coupled update of each mode on a box near the slip angle, free and on a six-DOF joint.

    The mode's gap to fixed_normal on immediate must exceed ten times the tolerance, so colored solving the box
    with fixed_normal would miss by that much. At 4 iterations every mode is still short of the converged
    solution, where coulomb_newton and fixed_normal agree. Colored solves the articulated box with the same
    coupled update as the free one. Immediate's articulated contacts run bisection without the de Saxce bias
    and fixed_normal for coulomb_newton, so they match only in bisection. The de Saxce bias lifts the sliding
    box off the incline at step 7, which grows the joint's float32 rounding gap past the tolerance, so the
    articulated box is compared for 6 steps in that mode and 12 in the others.
    """
    for angle in (_MODE_SLIP - 0.05, _MODE_SLIP + 0.05):
        fixed = _mode_trace(test, device, "immediate", "fixed_normal", 20, angle=angle, iterations=4)
        for mode in _COUPLED_MODES:
            with test.subTest(angle=angle, mode=mode):
                kwargs = {"angle": angle, "iterations": 4}
                immediate = _mode_trace(test, device, "immediate", mode, 20, **kwargs)
                scene = _ModeScene(test, device, "colored", mode, **kwargs)
                colored = scene.run(20)
                for key, value in scene.solver.constraint_row_watermarks().items():
                    if "overflow" in key or "dropped" in key:
                        test.assertEqual(value, 0, key)
                np.testing.assert_allclose(colored, immediate, atol=_MODE_TOLERANCE, rtol=0.0)
                test.assertGreater(np.abs(immediate - fixed).max(), 10.0 * _MODE_TOLERANCE)
                steps = 6 if mode == "bisection_desaxce" else 12
                articulated = _mode_trace(test, device, "colored", mode, steps, articulated=True, **kwargs)
                np.testing.assert_allclose(articulated, colored[:steps], atol=_MODE_TOLERANCE, rtol=0.0)
                if mode == "bisection":
                    dense = _mode_trace(test, device, "immediate", mode, steps, articulated=True, **kwargs)
                    np.testing.assert_allclose(articulated, dense, atol=_MODE_TOLERANCE, rtol=0.0)


def test_colored_locked_tangent_keeps_friction(test, device):
    """Retain friction along a slider whose other tangent has no mobility, on the fixed-normal pair."""
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            velocity, direction, overflow = _slide(
                device, 0.0, False, 0.0, True, locked_tangent=True, response="colored", mode=mode
            )
            np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
            test.assertFalse(overflow.any())


def test_colored_sliding_sphere_rolls_as_on_immediate(test, device):
    """Slide a sphere launched without spin until it rolls at 5/7 of its speed, as on immediate."""
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            immediate = _mode_trace(test, device, "immediate", mode, 60, scene="sphere")
            colored = _mode_trace(test, device, "colored", mode, 60, scene="sphere")
            np.testing.assert_allclose(colored, immediate, atol=_MODE_TOLERANCE, rtol=0.0)
            speed, spin = colored[-1, 0, 0], colored[-1, 0, 4]
            test.assertAlmostEqual(speed, 2.0 * 5.0 / 7.0, delta=0.02)
            test.assertAlmostEqual(spin * 0.05, speed, delta=1.0e-3)


def test_coulomb_newton_keeps_frictionless_contacts_frictionless(test, device):
    """Slide a sphere on a frictionless plane without spinning it up, free and on a six-DOF joint."""
    for response in ("immediate", "colored"):
        for articulated in (False, True):
            with test.subTest(response=response, articulated=articulated):
                trace = _mode_trace(
                    test, device, response, "coulomb_newton", 60, scene="sphere", articulated=articulated, mu=0.0
                )
                np.testing.assert_allclose(trace[:, 0, :3], np.tile([2.0, 0.0, 0.0], (60, 1)), atol=1.0e-6, rtol=0.0)
                test.assertLess(np.abs(trace[:, 0, 3:]).max(), 1.0e-9)


def test_every_colored_variant_agrees(test, device):
    """Run the coupled update in every colored sweep, agreeing within float32 summation order.

    Every sweep calls the same coupled update, so bisection_desaxce covers them; coulomb_newton also builds
    the block sweeps, which the other tests never select.
    """
    for mode, variants in (
        ("bisection_desaxce", tuple(COLORED_VARIANTS)),
        ("coulomb_newton", ("packed", "block", "block global")),
    ):
        reference = None
        for variant in variants:
            with test.subTest(mode=mode, variant=variant):
                if variant == "staged" and not _colored_staging_supported(device.arch, 1, 2):
                    continue
                kwargs = {"angle": _MODE_SLIP + 0.05, "iterations": 4, "variant": variant}
                # The staged sweep packs one world per block.
                trace = _mode_trace(test, device, "colored", mode, 20, worlds=2, **kwargs)
                if reference is None:
                    reference = trace
                # A bisection or a slip flip turns float32 summation-order differences into larger steps.
                np.testing.assert_allclose(trace[0], reference[0], atol=1.0e-5, rtol=0.0)
                np.testing.assert_allclose(trace, reference, atol=_MODE_TOLERANCE, rtol=0.0)


def test_colored_modes_repeat_bitwise_and_replay(test, device):
    """Repeat three deterministic worlds bitwise in a second scene whose last 10 steps replay a captured step."""
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            kwargs = {"angle": _MODE_SLIP + 0.05, "worlds": 3}
            expected = _mode_trace(test, device, "colored", mode, 12, **kwargs)
            captured = _ModeScene(test, device, "colored", mode, **kwargs)
            trace = list(captured.run(2))
            with wp.ScopedCapture(device=device) as capture:
                captured.step()
            for _ in range(10):
                wp.capture_launch(capture.graph)
                trace.append(captured.velocity())
            np.testing.assert_array_equal(np.asarray(trace), expected)


def test_colored_modes_keep_the_coupled_restrictions(test, device):
    """Keep the coupled modes' restrictions on colored, select point friction by default, and reject plain propagation."""
    model = _ModeScene(test, device, "immediate", "fixed_normal").model
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            colored = {**_response_options("colored"), "friction_mode": mode}
            with test.assertWarnsRegex(newton.NewtonWarning, "point friction"):
                solver = SolverSteel(model, **colored)
            test.assertEqual(solver.friction_anchor_beta, 0.0)
            test.assertIn(f"_{mode}", solver._pgs_solve_propagation_colored_warp_kernel.key)
            with test.assertRaisesRegex(ValueError, "friction_mode='fixed_normal'"):
                SolverSteel(model, **colored, friction_anchor_beta=0.2)
            with test.assertRaisesRegex(ValueError, "friction_mode"):
                SolverSteel(model, **colored, friction_anchor_beta=0.0, contact_compliance=True)
            for response in ("immediate", "colored"):
                with test.assertRaisesRegex(ValueError, "contact_regularization"):
                    SolverSteel(
                        model,
                        **_response_options(response),
                        friction_mode=mode,
                        friction_anchor_beta=0.0,
                        contact_regularization=1.0,
                    )
            with test.assertRaisesRegex(NotImplementedError, "friction_mode"):
                SolverSteel(
                    model, articulated_contact_response="propagation", friction_mode=mode, friction_anchor_beta=0.0
                )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = SolverSteel(model, **_response_options("colored"))
    test.assertFalse(default._pgs_solve_propagation_colored_warp_kernel.key.endswith(_COUPLED_MODES))


class TestSteelColoredFrictionMode(unittest.TestCase):
    pass


for _fn in (
    test_colored_incline_tracks_immediate,
    test_colored_locked_tangent_keeps_friction,
    test_colored_sliding_sphere_rolls_as_on_immediate,
    test_coulomb_newton_keeps_frictionless_contacts_frictionless,
    test_every_colored_variant_agrees,
    test_colored_modes_repeat_bitwise_and_replay,
    test_colored_modes_keep_the_coupled_restrictions,
):
    add_function_test(TestSteelColoredFrictionMode, _fn.__name__, _fn, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main()
