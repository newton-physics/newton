# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental rolling and spin friction rows on SolverSteel free-body contacts (``ShapeFrictionMode``)."""

import itertools
import math
import unittest
import unittest.mock

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.solvers.steel.friction_patches import FrictionPatches, free_rigid_angular_friction_coefficients
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    build_mf_contact_rows,
)
from newton.solvers import SolverBase, SolverSteel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires

_DT = 1.0 / 480.0
_RUN_TO_RUN = wp.DeterministicMode.RUN_TO_RUN
_RADIUS = 0.03
_MASS = 0.1
_GRAVITY = 9.81
_ROLLING = {"linear": (0.0, -0.3, 0.0), "angular": (10.0, 0.0, 0.0)}
# Principal moments 0.6, 1 and 1.4 with an x-z product: a physically valid anisotropic inertia.
_ANISOTROPIC = np.array([[1.0, 0.0, 0.4], [0.0, 1.0, 0.0], [0.4, 0.0, 1.0]])
_SLIDING = newton.ShapeFrictionMode.SLIDING
_TORSIONAL = newton.ShapeFrictionMode.SLIDING_TORSIONAL
_ROLLING_ONLY = newton.ShapeFrictionMode.SLIDING_ROLLING
_ROLLING_MODE = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING


def _rows(rolling: float = 0.0, torsional: float = 0.0) -> dict:
    """Return ``_simulate`` options that give every shape the rolling mode with these coefficients [m]."""
    return {"friction_mode": _ROLLING_MODE, "rolling_material": rolling, "torsional_material": torsional}


def _coulomb_stopping_distance(speed: float, rolling: float) -> float:
    """Return a solid sphere's rolling distance [m]: v^2 (1 + I / (m r^2)) = 2 d rolling g / r."""
    return speed**2 * 1.4 / (2.0 * rolling * _GRAVITY / _RADIUS)


def _scene(body: str, tilt_deg: float = 0.0, inertia=None, count: int = 1, anchor_deg=None):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(table, hx=2.0, hy=2.0, hz=0.05)
    rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(tilt_deg))
    bodies = []
    massless = newton.ModelBuilder.ShapeConfig(density=0.0)
    for index in range(count):
        x = 0.2 * index
        if body == "sphere":
            moments = np.eye(3) * 0.4 * _MASS * _RADIUS**2 if inertia is None else np.asarray(inertia)
            z = _RADIUS
        else:
            moments = np.eye(3) * _MASS * (2.0 * _RADIUS) ** 2 / 6.0
            tilt = math.radians(tilt_deg)
            z = _RADIUS * (math.cos(tilt) + math.sin(tilt)) + 1.0e-4
        inertia_matrix = wp.mat33(*np.asarray(moments, dtype=np.float32).ravel())
        pose = wp.transform((x, 0.0, z), rotation)
        if anchor_deg is None:
            obj = builder.add_body(xform=pose, mass=_MASS, inertia=inertia_matrix, lock_inertia=True)
        else:
            # A FREE root whose parent anchor is rotated: joint_qd is expressed in that rotated frame.
            obj = builder.add_link(xform=pose, mass=_MASS, inertia=inertia_matrix, lock_inertia=True)
            anchor = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(anchor_deg))
            joint = builder.add_joint_free(obj, parent_xform=wp.transform((0.0, 0.0, 0.0), anchor))
            builder.add_articulation([joint])
        if body == "sphere":
            builder.add_shape_sphere(obj, radius=_RADIUS, cfg=massless)
        else:
            builder.add_shape_box(obj, hx=_RADIUS, hy=_RADIUS, hz=_RADIUS, cfg=massless)
        bodies.append(obj)
    return builder.finalize(), bodies


def _simulate(
    body,
    seconds,
    *,
    tilt_deg=0.0,
    linear=(0.0, 0.0, 0.0),
    angular=(0.0, 0.0, 0.0),
    graph=False,
    torsion_radius=0.0,
    contact_matching="disabled",
    inertia=None,
    steps=None,
    rolling_material=None,
    torsional_material=None,
    sliding_material=None,
    friction_mode=None,
    count=1,
    support_angular=None,
    observe=None,
    contact_f=False,
    parent_f=False,
    anchor_deg=None,
    on_solver=None,
    **solver_kwargs,
):
    model, bodies = _scene(body, tilt_deg, inertia, count, anchor_deg)
    if torsion_radius:
        set_torsion_radius(model, torsion_radius)
    if rolling_material is not None:
        model.shape_material_mu_rolling.fill_(rolling_material)
    if torsional_material is not None:
        model.shape_material_mu_torsional.fill_(torsional_material)
    if sliding_material is not None:
        model.shape_material_mu.fill_(sliding_material)
    if friction_mode is not None:
        # One mode for every shape, or one per shape (table first).
        modes = np.broadcast_to(np.asarray(friction_mode, dtype=np.int32), (model.shape_count,))
        model.shape_material_friction_mode.assign(np.ascontiguousarray(modes))
    options = {"iterations": 32, "deterministic": _RUN_TO_RUN, **solver_kwargs}
    solver = SolverSteel(model, **options)
    if on_solver is not None:
        on_solver(solver)
    pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN, contact_matching=contact_matching)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    qd = state_0.joint_qd.numpy()
    for obj in bodies:
        joint = int(np.flatnonzero(model.joint_child.numpy() == obj)[0])
        dof = int(model.joint_qd_start.numpy()[joint])
        qd[dof : dof + 3] = linear
        qd[dof + 3 : dof + 6] = angular
    if support_angular is not None:
        joint = int(np.flatnonzero(model.joint_child.numpy() == 0)[0])
        dof = int(model.joint_qd_start.numpy()[joint])
        qd[dof + 3 : dof + 6] = support_angular
    state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    if anchor_deg is not None:
        # Initial velocities are world-frame twists; recover the joint coordinates of the rotated anchor.
        body_qd = state_0.body_qd.numpy()
        for obj in bodies:
            body_qd[obj] = (*linear, *angular)
        state_0.body_qd.assign(body_qd)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    obj = bodies[0]
    start = state_0.body_q.numpy()[obj][:3].copy()

    kinds = {SolverBase.ObservableKind.CONTACT_F} if contact_f else set()
    if parent_f:
        kinds.add(SolverBase.ObservableKind.BODY_PARENT_F)
    observables = solver.observables(kinds, contacts=contacts) if kinds else None

    def step(state_in, state_out):
        state_in.clear_forces()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, control, contacts, _DT, observables=observables)

    if steps is not None:
        for _ in range(steps):
            step(state_0, state_1)
            state_0, state_1 = state_1, state_0
    elif graph:
        with wp.ScopedCapture(device=model.device) as capture:
            step(state_0, state_1)
            step(state_1, state_0)
        for _ in range(int(seconds / _DT) // 2):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(int(seconds / _DT) // 2):
            step(state_0, state_1)
            step(state_1, state_0)
    if observe is not None:
        observe(solver, contacts, observables)
    pose, twist = state_0.body_q.numpy()[obj], state_0.body_qd.numpy()[obj]
    return pose, twist, float(np.linalg.norm(pose[:2] - start[:2]))


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFriction(unittest.TestCase):
    def test_rolling_sphere_stops_at_the_coulomb_distance(self):
        """Stop a rolling sphere within 5% of the analytic Coulomb distance; keep it rolling with sliding friction."""
        _, twist_free, travel_free = _simulate("sphere", 0.5, rolling_material=0.004, **_ROLLING)
        self.assertGreater(np.linalg.norm(twist_free[3:6]), 9.0)
        self.assertGreater(travel_free, 0.12)
        for rolling in (0.002, 0.004):
            with self.subTest(rolling=rolling):
                _, twist, travel = _simulate("sphere", 0.8, **_rows(rolling=rolling), **_ROLLING)
                self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
                expected = _coulomb_stopping_distance(0.3, rolling)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_friction_mode_selects_the_rows(self):
        """Add a spin row for torsional friction and a rolling pair for rolling friction, from the default coefficients."""
        for mode, expected in ((_SLIDING, 3), (_TORSIONAL, 4), (_ROLLING_ONLY, 5), (_ROLLING_MODE, 6)):
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                seen["slots"] = int(solver._contact_slots_needed.numpy()[0])

            with self.subTest(mode=mode.name):
                _simulate("sphere", 0.0, steps=1, friction_mode=mode, observe=observe)
                self.assertEqual(seen["slots"], expected)

    def test_rows_exchange_equal_and_opposite_angular_impulse_between_free_bodies(self):
        """Share a spinning and rolling sphere's angular momentum with a free sphere pressed against it.

        Without gravity, sliding friction or angular damping only the angular rows couple the two equal spheres, so
        their summed angular velocity is conserved and each ends at half the initial one.
        """
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverSteel.register_custom_attributes(builder)
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=0.0, mu_torsional=5.0e-4, mu_rolling=1.0e-3, friction_mode=_ROLLING_MODE
        )
        for x in (-_RADIUS, _RADIUS):
            body = builder.add_body(
                xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()), mass=_MASS, inertia=inertia, lock_inertia=True
            )
            builder.add_shape_sphere(body, radius=_RADIUS, cfg=cfg)
        model = builder.finalize()
        model.steel.rigid_body_angular_damping.fill_(0.0)
        solver = SolverSteel(model, iterations=32, deterministic=_RUN_TO_RUN)
        pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN)
        contacts = pipeline.contacts()
        state_0, state_1, control = model.state(), model.state(), model.control()
        omega = np.array([6.0, 4.0, 0.0], dtype=np.float32)
        body_qd = np.zeros((2, 6), dtype=np.float32)
        body_qd[0, 3:] = omega
        state_0.body_qd.assign(body_qd)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        push = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        for _ in range(144):
            state_0.clear_forces()
            state_0.body_f.assign(push)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, _DT)
            state_0, state_1 = state_1, state_0
        angular = state_0.body_qd.numpy()[:, 3:]
        np.testing.assert_allclose(angular.sum(axis=0), omega, atol=1.0e-3)
        np.testing.assert_allclose(angular, [0.5 * omega, 0.5 * omega], atol=0.05)

    def test_spin_row_stops_a_spinning_sphere_at_the_coulomb_rate(self):
        """Decelerate a sphere spinning on its contact point at mu_s m g / I, and stop it."""
        torsional = 5.0e-4
        _, free, _ = _simulate("sphere", 0.2, angular=(0.0, 0.0, 6.0))
        self.assertGreater(free[5], 5.9)
        rate = torsional * _MASS * _GRAVITY / (0.4 * _MASS * _RADIUS**2)
        for mode in (_TORSIONAL, _ROLLING_MODE):
            with self.subTest(mode=mode.name):
                options = {"friction_mode": mode, "torsional_material": torsional, "rolling_material": 0.0}
                _, twist, _ = _simulate("sphere", 0.2, angular=(0.0, 0.0, 6.0), **options)
                self.assertAlmostEqual(twist[5], 6.0 - rate * 0.2, delta=0.1)
                _, twist, _ = _simulate("sphere", 0.6, angular=(0.0, 0.0, 6.0), **options)
                self.assertLess(abs(twist[5]), 1.0e-3)

    def test_rolling_only_sphere_on_a_default_table_keeps_its_spin(self):
        """Give a rolling-only sphere on a default table the rolling pair and no spin row, so it keeps spinning.

        The table stays SLIDING with the builder's default mu_torsional; with torsional friction on the sphere too,
        the same spin stops.
        """
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            seen["slots"] = int(solver._contact_slots_needed.numpy()[0])
            seen["types"] = solver._mf_row_type.numpy()[0][slot + 3 : slot + seen["slots"]].tolist()

        spin = (0.0, 0.0, 6.0)
        _, twist, _ = _simulate("sphere", 0.3, angular=spin, friction_mode=(_SLIDING, _ROLLING_ONLY), observe=observe)
        self.assertEqual(seen["slots"], 5)
        self.assertEqual(seen["types"], [PGS_CONSTRAINT_TYPE_CONTACT_ROLLING] * 2)
        self.assertGreater(twist[5], 5.9)
        _, twist, _ = _simulate("sphere", 0.3, angular=spin, friction_mode=(_SLIDING, _ROLLING_MODE))
        self.assertLess(abs(twist[5]), 1.0e-3)

    def test_patch_spin_row_takes_the_pooled_load(self):
        """Decelerate a spinning cube at mu_s m g / I with one patch spin row, as with a spin row per contact.

        Sliding friction is off so that only the spin rows resist the spin.
        """
        torsional = 5.0e-4
        rate = torsional * _MASS * _GRAVITY / (_MASS * (2.0 * _RADIUS) ** 2 / 6.0)
        options = {
            "angular": (0.0, 0.0, 6.0),
            "friction_mode": _TORSIONAL,
            "torsional_material": torsional,
            "sliding_material": 0.0,
        }
        for beta in (0.0, 0.2):
            with self.subTest(friction_anchor_beta=beta):
                _, twist, _ = _simulate("box", 0.2, friction_anchor_beta=beta, **options)
                self.assertAlmostEqual(twist[5], 6.0 - rate * 0.2, delta=0.1 * rate * 0.2)

    def test_rows_never_add_energy(self):
        """End a contact step with no more kinetic energy than it started with, for anisotropic inertias.

        The angular rows carry an impulse and leave less energy than sliding friction alone.
        """
        rng = np.random.default_rng(3)
        cases = [(_ANISOTROPIC * 4.0e-5, (1.0, 0.0, -3.0), rolling) for rolling in (1.0, 1.0e-3, 1.0e-4)]
        for _ in range(6):
            axes, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            moments = np.sort(rng.uniform(0.2, 1.0, 3))
            moments[2] = min(moments[2], moments[0] + moments[1] - 1.0e-3)
            cases.append((axes @ np.diag(moments) @ axes.T * 4.0e-5, tuple(rng.normal(size=3) * 3.0), 1.0e-3))

        for index, (inertia, omega, rolling) in enumerate(cases):

            def energy(twist, inertia=inertia):
                return 0.5 * _MASS * float(twist[:3] @ twist[:3]) + 0.5 * float(twist[3:6] @ inertia @ twist[3:6])

            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                count = int(solver._mf_constraint_count.numpy()[0])
                row_type = solver._mf_row_type.numpy()[0, :count]
                angular = (row_type == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING) | (
                    row_type == PGS_CONSTRAINT_TYPE_CONTACT_SPIN
                )
                seen["angular"] = solver._mf_impulses.numpy()[0, :count][angular]

            with self.subTest(case=index, rolling=rolling):
                kwargs = {"angular": omega, "inertia": inertia, "steps": 1}
                _, twist_free, _ = _simulate("sphere", 0.0, **kwargs)
                _, twist, _ = _simulate(
                    "sphere", 0.0, observe=observe, **_rows(rolling=rolling, torsional=rolling), **kwargs
                )
                self.assertEqual(seen["angular"].size, 3)
                self.assertTrue(np.any(seen["angular"] != 0.0))
                self.assertLess(energy(twist), energy(twist_free))
                start = 0.5 * float(np.asarray(omega) @ inertia @ np.asarray(omega))
                # Gravity does at most m g |v_z| dt of work in one step.
                self.assertLessEqual(energy(twist), start + _MASS * _GRAVITY * 1.0e-3 * _DT)
                self.assertLessEqual(energy(twist), energy(twist_free) * (1.0 + 1.0e-4))

    def test_spin_is_relative_to_a_turning_support(self):
        """Spin a resting sphere up to a kinematic turntable's rate at mu_s m g / I; leave it still when sliding."""
        torsional = 5.0e-4
        table = (0.0, 0.0, 2.0)
        _, free, _ = _simulate("sphere", 0.5, support_angular=table, torsional_material=torsional)
        self.assertLess(abs(free[5]), 1.0e-3)
        rate = torsional * _GRAVITY / (0.4 * _RADIUS**2)
        _, twist, _ = _simulate("sphere", 0.1, support_angular=table, **_rows(torsional=torsional))
        self.assertAlmostEqual(twist[5], rate * 0.1, delta=0.05)
        _, twist, _ = _simulate("sphere", 0.5, support_angular=table, **_rows(torsional=torsional))
        self.assertAlmostEqual(twist[5], 2.0, delta=1.0e-3)

    def test_rows_act_in_world_frame_under_a_rotated_free_root_anchor(self):
        """Match the identity-anchor result with a FREE root parent anchor rotated by 45 degrees about y.

        Under rolling rows a rolling sphere that also spins about the contact normal stops rolling and keeps its spin,
        a rolling sphere stops at the Coulomb distance, and the spin row slows a spin at the Coulomb rate; the spin row
        also in a captured graph.
        """
        rate = 5.0e-4 * _GRAVITY / (0.4 * _RADIUS**2)
        cases = {
            "normal spin, rolling rows": {
                "seconds": 0.25,
                "linear": (0.0, -0.3, 0.0),
                "angular": (10.0, 0.0, 6.0),
                **_rows(rolling=0.01),
            },
            "rolling stop": {"seconds": 0.8, **_rows(rolling=0.004), **_ROLLING},
            "spin row": {"seconds": 0.2, "angular": (0.0, 0.0, 6.0), **_rows(torsional=5.0e-4)},
        }
        for name, kwargs in cases.items():
            _, reference, travel = _simulate("sphere", anchor_deg=0.0, **kwargs)
            # The rows act on the identity-anchor reference before the rotated runs are compared with it.
            with self.subTest(case=name, anchor_deg=0.0):
                if name == "normal spin, rolling rows":
                    expected_spin = 6.0 * (1.0 - 0.05 * _DT) ** 120
                    np.testing.assert_allclose(reference[3:6], (0.0, 0.0, expected_spin), atol=1.0e-3)
                elif name == "rolling stop":
                    self.assertLess(np.linalg.norm(reference[3:6]), 1.0e-3)
                    expected = _coulomb_stopping_distance(0.3, 0.004)
                    self.assertAlmostEqual(travel, expected, delta=0.05 * expected)
                else:
                    self.assertAlmostEqual(reference[5], 6.0 - rate * 0.2, delta=0.1)
            for graph in (False, True) if name == "spin row" else (False,):
                with self.subTest(case=name, graph=graph):
                    _, twist, rotated_travel = _simulate("sphere", anchor_deg=45.0, graph=graph, **kwargs)
                    np.testing.assert_allclose(twist, reference, atol=2.0e-4)
                    self.assertAlmostEqual(rotated_travel, travel, delta=1.0e-4)

    def test_patch_angular_rows_do_not_depend_on_contact_order(self):
        """Keep each material's angular rows when two shapes of one body with different modes rest side by side,
        whichever shape's contacts come first."""
        results = []
        for order in ((_SLIDING, _ROLLING_MODE), (_ROLLING_MODE, _SLIDING)):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(builder)
            table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
            builder.add_shape_box(table, hx=1.0, hy=1.0, hz=0.05)
            inertia = wp.mat33(*(np.eye(3) * 1.0e-4).astype(np.float32).ravel())
            body = builder.add_body(
                xform=wp.transform((0.0, 0.0, 0.0201), wp.quat_identity()),
                mass=_MASS,
                inertia=inertia,
                lock_inertia=True,
            )
            shapes = {}
            for mode in order:
                x = -0.02 if mode == _SLIDING else 0.02
                shapes[mode] = builder.add_shape_box(
                    body,
                    xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                    hx=0.02,
                    hy=0.02,
                    hz=0.02,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0, mu_torsional=0.01, mu_rolling=0.002, friction_mode=mode
                    ),
                )
            model = builder.finalize()
            solver = SolverSteel(model, iterations=32, friction_anchor_beta=0.2)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            state_0, state_1, control = model.state(), model.state(), model.control()
            for _ in range(3):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, _DT)
                state_0, state_1 = state_1, state_0
            count = int(contacts.rigid_contact_count.numpy()[0])
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            shape1 = contacts.rigid_contact_shape1.numpy()[:count]
            slots = solver._contact_slots_needed.numpy()[:count]
            angular = {}
            for mode, shape in shapes.items():
                mask = (shape0 == shape) | (shape1 == shape)
                angular[mode] = int(np.count_nonzero(slots[mask] == 6))
            results.append(angular)
        for angular in results:
            self.assertEqual(angular[_SLIDING], 0)
            self.assertEqual(angular[_ROLLING_MODE], 1)

    def test_articulated_contacts_group_patches_regardless_of_friction_mode(self):
        """Group an articulated body's patches as without angular rows: mixed modes match the sliding control."""
        seen = {}
        for mixed in (False, True):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(builder)
            table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
            builder.add_shape_box(table, hx=1.0, hy=1.0, hz=0.05)
            # A free sphere elsewhere keeps the free-body route, and with it the angular rows, in use.
            sphere_inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
            free = builder.add_body(
                xform=wp.transform((0.5, 0.5, _RADIUS), wp.quat_identity()),
                mass=_MASS,
                inertia=sphere_inertia,
                lock_inertia=True,
            )
            builder.add_shape_sphere(
                free,
                radius=_RADIUS,
                cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=_ROLLING_MODE if mixed else _SLIDING),
            )
            inertia = wp.mat33(*(np.eye(3) * 1.0e-4).astype(np.float32).ravel())
            link = builder.add_link(mass=_MASS, inertia=inertia, lock_inertia=True)
            joint = builder.add_joint_prismatic(
                -1, link, parent_xform=wp.transform((0.0, 0.0, 0.0201), wp.quat_identity()), axis=newton.Axis.X
            )
            builder.add_articulation([joint])
            for x, mode in ((-0.02, _SLIDING), (0.02, _ROLLING_MODE if mixed else _SLIDING)):
                builder.add_shape_box(
                    link,
                    xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                    hx=0.02,
                    hy=0.02,
                    hz=0.02,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0, mu_torsional=0.01, mu_rolling=0.002, friction_mode=mode
                    ),
                )
            model = builder.finalize()
            options = {"iterations": 32, "friction_anchor_beta": 0.2}
            if mixed:
                # The link's rolling shape has no torsion radius, which leaves its contacts with sliding friction.
                with self.assertWarnsRegex(NewtonWarning, "articulated contacts"):
                    solver = SolverSteel(model, **options)
            else:
                solver = SolverSteel(model, **options)
            self.assertEqual(solver._free_rigid_angular_rows, mixed)
            pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN)
            contacts = pipeline.contacts()
            state_0, state_1, control = model.state(), model.state(), model.control()
            for _ in range(3):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, _DT)
                state_0, state_1 = state_1, state_0
            count = int(contacts.rigid_contact_count.numpy()[0])
            dense = solver._contact_path.numpy()[:count] == 0
            seen[mixed] = (
                solver._contact_slots_needed.numpy()[:count][dense].tolist(),
                solver._friction_patches.view.weight.numpy()[:count][dense].tolist(),
                solver._constraint_count.numpy().tolist(),
            )
        self.assertTrue(len(seen[False][0]) > 0)
        self.assertEqual(seen[True], seen[False])

    def test_toppling_and_sliding_cube_are_unchanged(self):
        """Leave a toppling or sliding cube within 2 mm of the sliding-mode pose; the spinning cube slows at most.

        The cube's contacts carry the rolling pair throughout.
        """
        for kwargs in ({"tilt_deg": 40.0}, {"linear": (0.5, 0.0, 0.0)}, {"angular": (0.0, 0.0, 6.0)}):
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                count = int(solver._mf_constraint_count.numpy()[0])
                seen["rolling"] = int(
                    np.count_nonzero(solver._mf_row_type.numpy()[0, :count] == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                )

            with self.subTest(**kwargs):
                pose_free, twist_free, _ = _simulate("box", 0.5, **kwargs)
                pose, twist, _ = _simulate("box", 0.5, observe=observe, **_rows(rolling=0.002), **kwargs)
                self.assertGreater(seen["rolling"], 0)
                np.testing.assert_allclose(pose[:3], pose_free[:3], atol=2.0e-3)
                self.assertGreater(abs(float(np.dot(pose[3:7], pose_free[3:7]))), 0.999)
                self.assertLessEqual(abs(twist[5]), abs(twist_free[5]) + 1.0e-4)

    def test_composes_with_sleeping_anchors_torsion_warm_start_and_velocity_iterations(self):
        """Keep the Coulomb stopping distance with each option that touches contact rows."""
        expected = _coulomb_stopping_distance(0.3, 0.004)
        for options in (
            {"enable_sleeping": True, "friction_anchor_beta": 0.2, "torsion_radius": 0.01},
            {"contact_warmstart": True, "contact_matching": "sticky"},
            {"velocity_iterations": 1},
        ):
            with self.subTest(**options):
                _, twist, travel = _simulate("sphere", 0.8, **_rows(rolling=0.004), **_ROLLING, **options)
                self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_patch_carries_one_set_of_angular_rows(self):
        """Give a friction patch's first anchor the angular rows with the whole coefficient; the other keeps sliding only."""
        seen = {}

        def observe(solver, contacts, observables):
            count = int(contacts.rigid_contact_count.numpy()[0])
            slots = solver._contact_slots_needed.numpy()[:count]
            slot = solver._contact_slot.numpy()[:count]
            types = solver._mf_row_type.numpy()[0]
            mu = solver._mf_row_mu.numpy()[0]
            anchors = [int(s) for s, n in zip(slot, slots, strict=True) if n >= 3]
            angular = [int(s) for s, n in zip(slot, slots, strict=True) if n == 6]
            seen["anchors"], seen["angular"] = len(anchors), len(angular)
            for s in angular:
                self.assertEqual(types[s], PGS_CONSTRAINT_TYPE_CONTACT)
                self.assertEqual(types[s + 1], PGS_CONSTRAINT_TYPE_FRICTION)
                self.assertEqual(types[s + 3], PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                self.assertEqual(types[s + 4], PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                self.assertEqual(types[s + 5], PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
                self.assertAlmostEqual(mu[s + 3], 0.002, places=7)
                self.assertAlmostEqual(mu[s + 5], 0.001, places=7)
                self.assertAlmostEqual(mu[s + 1] * len(anchors), 1.0, places=6)

        _simulate(
            "box", 0.0, steps=3, friction_anchor_beta=0.2, **_rows(rolling=0.002, torsional=0.001), observe=observe
        )
        self.assertEqual((seen["anchors"], seen["angular"]), (2, 1))

    def test_repeated_and_captured_runs_are_bitwise_identical(self):
        """Match two eager runs and a CUDA-graph replay bit for bit, with several bodies."""
        kwargs = {
            "friction_anchor_beta": 0.2,
            "enable_sleeping": True,
            "count": 3,
            **_rows(rolling=0.001, torsional=0.001),
            **_ROLLING,
        }
        first, first_twist, _ = _simulate("sphere", 0.3, **kwargs)
        # The rolling pair slows the roll from 10 to about 7.7 rad/s in 0.3 s.
        deceleration = 0.3**2 / (2.0 * _coulomb_stopping_distance(0.3, 0.001))
        self.assertAlmostEqual(first_twist[3], (0.3 - deceleration * 0.3) / _RADIUS, delta=0.3)
        second, second_twist, _ = _simulate("sphere", 0.3, **kwargs)
        captured, captured_twist, _ = _simulate("sphere", 0.3, graph=True, **kwargs)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_twist, second_twist)
        np.testing.assert_array_equal(first, captured)
        np.testing.assert_array_equal(first_twist, captured_twist)

    def test_rows_take_the_larger_coefficient_of_the_pair(self):
        """Average sliding friction as before while the angular rows take the larger coefficient of the two shapes."""
        mu = np.array([0.5, 0.8], dtype=np.float32)
        torsional = np.array([0.002, 0.004], dtype=np.float32)
        rolling = np.array([0.003, 0.001], dtype=np.float32)
        seen = {}

        def on_solver(solver):
            solver.model.shape_material_mu.assign(mu)
            solver.model.shape_material_mu_torsional.assign(torsional)
            solver.model.shape_material_mu_rolling.assign(rolling)
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        def observe(solver, contacts, observables):
            count = int(contacts.rigid_contact_count.numpy()[0])
            needed = solver._contact_slots_needed.numpy()[:count]
            slots = solver._contact_slot.numpy()[:count]
            row = int(slots[int(np.flatnonzero(needed == 6)[0])])
            seen["mu"] = solver._mf_row_mu.numpy()[0][[row + 1, row + 3, row + 5]]

        _simulate("sphere", 0.0, steps=1, friction_mode=_ROLLING_MODE, on_solver=on_solver, observe=observe)
        np.testing.assert_array_equal(seen["mu"], [(mu[0] + mu[1]) / np.float32(2.0), rolling.max(), torsional.max()])

    def test_shape_notify_inside_graph_capture_refreshes_coefficients(self):
        """Capture a shape-property notify that changes mu_rolling, and replay it into the rows' bound."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        model.shape_material_mu_rolling.fill_(0.001)
        solver = SolverSteel(model)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        model.shape_material_mu_rolling.fill_(0.003)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(solver._free_rigid_mu_rolling.numpy()[: model.shape_count], 0.003)

    def test_sliding_mode_and_zero_coefficients_match_the_base(self):
        """Match the default bit for bit with sliding friction, and add no rows for zero rolling-mode coefficients."""
        default, _, _ = _simulate("sphere", 0.3, **_ROLLING)
        sliding, _, _ = _simulate("sphere", 0.3, friction_mode=_SLIDING, **_ROLLING)
        zero, _, _ = _simulate("sphere", 0.3, **_rows(), **_ROLLING)
        np.testing.assert_array_equal(default, sliding)
        np.testing.assert_array_equal(default, zero)

    def test_inactive_friction_zeroes_both_rows_of_each_pair(self):
        """Hold both rows of a sliding and a rolling pair at zero until friction activates, then solve both."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        model.shape_material_mu_rolling.fill_(0.002)
        model.shape_material_mu_torsional.fill_(0.0)
        solver = SolverSteel(model, iterations=32, deterministic=_RUN_TO_RUN, contact_warmstart=True)
        pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN, contact_matching="sticky")
        contacts = pipeline.contacts()
        states = [model.state(), model.state()]
        qd = states[0].joint_qd.numpy()
        qd[:3] = (0.4, 0.25, 0.0)
        states[0].joint_qd.assign(qd)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()

        def pair_impulses():
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, _DT)
            states.reverse()
            count = int(solver._mf_constraint_count.numpy()[0])
            row_type = solver._mf_row_type.numpy()[0, :count]
            impulses = solver._mf_impulses.numpy()[0, :count]
            return impulses[row_type == PGS_CONSTRAINT_TYPE_FRICTION], impulses[
                row_type == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING
            ]

        for _ in range(4):
            sliding, rolling = pair_impulses()
        self.assertEqual((sliding.size, rolling.size), (2, 2))
        self.assertTrue(np.all(sliding != 0.0))
        # The constructor rejects delayed friction with warm starting; set it directly so the second tangent row
        # starts the solve with a carried impulse that only the zeroing of inactive pairs clears.
        solver._contact_friction_position_iterations = 0
        sliding, rolling = pair_impulses()
        np.testing.assert_array_equal(sliding, 0.0)
        np.testing.assert_array_equal(rolling, 0.0)
        solver._contact_friction_position_iterations = 8
        sliding, rolling = pair_impulses()
        self.assertTrue(np.all(sliding != 0.0))
        self.assertTrue(np.all(rolling != 0.0))

    def test_contact_force_keeps_the_sliding_friction_of_contacts_with_angular_rows(self):
        """Report the sliding friction of a contact whose sliding pair is followed by angular rows."""
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            self.assertEqual(int(solver._contact_slots_needed.numpy()[0]), 6)
            row_type = solver._mf_row_type.numpy()[0]
            self.assertEqual(row_type[slot + 1], PGS_CONSTRAINT_TYPE_FRICTION)
            impulses = solver._mf_impulses.numpy()[0, slot : slot + 3]
            seen["sliding"] = float(np.linalg.norm(impulses[1:3])) / _DT
            seen["reported"] = observables.contact_f.numpy()[0, :3]

        _simulate(
            "sphere",
            0.0,
            steps=3,
            linear=(0.5, 0.0, 0.0),
            contact_f=True,
            observe=observe,
            **_rows(rolling=0.002, torsional=0.001),
        )
        self.assertGreater(seen["sliding"], 0.1)
        reported_tangent = float(np.linalg.norm(seen["reported"][:2]))
        self.assertAlmostEqual(reported_tangent, seen["sliding"], delta=1.0e-4 + 1.0e-4 * seen["sliding"])

    def test_contact_force_reports_the_torque_of_the_angular_rows(self):
        """Report the spin and rolling torque of a contact in the torque part of its CONTACT_F row.

        The torque is the rows' solved impulses over the step, about the contact normal for the spin row and
        about the tangents for the rolling pair; without angular rows the torque part stays zero.
        """
        cases = (
            (_rows(torsional=0.001), {"angular": (0.0, 0.0, 60.0)}, 2),
            (_rows(rolling=0.002), {"linear": (0.5, 0.0, 0.0)}, 0),
        )
        for rows, motion, zero_axis in cases:
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                slot = int(solver._contact_slot.numpy()[0])
                needed = int(solver._contact_slots_needed.numpy()[0])
                seen["angular"] = solver._mf_impulses.numpy()[0, slot + 3 : slot + needed] / _DT
                seen["reported"] = observables.contact_f.numpy()[0, 3:].copy()
                shape0 = int(contacts.rigid_contact_shape0.numpy()[0])
                seen["on_table"] = int(solver.model.shape_body.numpy()[shape0]) == 0

            with self.subTest(rows=rows):
                _simulate("sphere", 0.0, steps=3, contact_f=True, observe=observe, **motion, **rows)
                solved = float(np.linalg.norm(seen["angular"]))
                self.assertGreater(solved, 1.0e-5)
                self.assertAlmostEqual(float(np.linalg.norm(seen["reported"])), solved, delta=1.0e-6 + 1.0e-4 * solved)
                if zero_axis == 2:  # the spin row acts about the plane's normal only
                    np.testing.assert_allclose(seen["reported"][:2], 0.0, atol=1.0e-6)
                    # The row resists the sphere's spin about +z, and turns the table with it.
                    on_sphere = -seen["reported"][2] if seen["on_table"] else seen["reported"][2]
                    self.assertLess(float(on_sphere), 0.0)
                else:  # the rolling pair acts about the tangents only
                    self.assertAlmostEqual(float(seen["reported"][2]), 0.0, delta=1.0e-6)

        seen = {}

        def observe_base(solver, contacts, observables):
            seen["reported"] = observables.contact_f.numpy()[0, 3:].copy()

        _simulate("sphere", 0.0, steps=3, angular=(0.0, 0.0, 60.0), contact_f=True, observe=observe_base)
        np.testing.assert_array_equal(seen["reported"], 0.0)

    def test_free_joint_parent_wrench_balances_the_angular_rows(self):
        """Report a zero BODY_PARENT_F on a free joint while its spin or rolling rows slow the sphere.

        Rotated FREE root anchors put the rows' Jacobians in the anchor frame; the reported wrench stays world-frame.
        """
        cases = [
            (m, a, d)
            for m, a in ((_TORSIONAL, (0.0, 0.0, 60.0)), (_ROLLING_MODE, (100.0, 0.0, 0.0)))
            for d in (None, 90.0, 30.0)
        ]
        for mode, angular, anchor_deg in cases:
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                seen["parent_f"] = observables.body_parent_f.numpy()[1]

            with self.subTest(mode=mode.name, anchor_deg=anchor_deg):
                _, twist, _ = _simulate(
                    "sphere",
                    0.0,
                    steps=2,
                    angular=angular,
                    friction_mode=mode,
                    rolling_material=0.01,
                    torsional_material=0.01,
                    parent_f=True,
                    anchor_deg=anchor_deg,
                    observe=observe,
                )
                self.assertLess(np.linalg.norm(twist[3:6]), 0.99 * np.linalg.norm(angular))
                np.testing.assert_allclose(seen["parent_f"], 0.0, atol=1.0e-5)

    def test_pair_takes_either_shapes_components_and_the_larger_coefficient(self):
        """Enable a row when either shape's mode enables it, and bound it by the larger coefficient of both shapes.

        The sliding table's coefficients count once the sphere's mode enables a row, a rolling table gives a
        sliding sphere the rows too, and a rolling-only sphere on a torsional table gets both.
        """
        torsional = np.array([0.004, 0.002], dtype=np.float32)
        rolling = np.array([0.003, 0.001], dtype=np.float32)
        for modes, expected in (
            ((_SLIDING, _ROLLING_MODE), 6),
            ((_ROLLING_MODE, _SLIDING), 6),
            ((_SLIDING, _TORSIONAL), 4),
            ((_SLIDING, _ROLLING_ONLY), 5),
            ((_TORSIONAL, _ROLLING_ONLY), 6),
        ):
            seen = {}

            def on_solver(solver):
                solver.model.shape_material_mu_torsional.assign(torsional)
                solver.model.shape_material_mu_rolling.assign(rolling)
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

            def observe(solver, contacts, observables, seen=seen):
                slot = int(solver._contact_slot.numpy()[0])
                seen["slots"] = int(solver._contact_slots_needed.numpy()[0])
                seen["mu"] = solver._mf_row_mu.numpy()[0][slot + 3 : slot + seen["slots"]]

            with self.subTest(table=modes[0].name, sphere=modes[1].name):
                _simulate("sphere", 0.0, steps=1, friction_mode=modes, on_solver=on_solver, observe=observe)
                self.assertEqual(seen["slots"], expected)
                want = {
                    6: [rolling.max(), rolling.max(), torsional.max()],
                    5: [rolling.max()] * 2,
                    4: [torsional.max()],
                }
                np.testing.assert_array_equal(seen["mu"], want[expected])

    def test_rows_need_a_free_body_route_shape_above_sliding(self):
        """Build no rows for torsional shapes only on articulated bodies, and for a model without free bodies."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane()
        link = builder.add_link(mass=_MASS, inertia=wp.mat33(*(np.eye(3) * 1.0e-4).ravel()), lock_inertia=True)
        joint = builder.add_joint_prismatic(
            -1, link, parent_xform=wp.transform((0.0, 0.0, 0.0201), wp.quat_identity()), axis=newton.Axis.X
        )
        builder.add_articulation([joint])
        builder.add_shape_box(
            link,
            hx=0.02,
            hy=0.02,
            hz=0.02,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=_ROLLING_MODE),
        )
        free = builder.add_body(
            xform=wp.transform((0.5, 0.0, _RADIUS), wp.quat_identity()),
            mass=_MASS,
            inertia=wp.mat33(*(np.eye(3) * 1.0e-4).ravel()),
            lock_inertia=True,
        )
        builder.add_shape_sphere(free, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        model = builder.finalize()
        with self.assertWarns(NewtonWarning):
            solver = SolverSteel(model)
        self.assertFalse(solver._free_rigid_angular_rows)
        # A rolling ground reaches the free sphere's contacts; the link's contacts still have no torsion radius.
        modes = model.shape_material_friction_mode.numpy()
        modes[0] = int(_ROLLING_MODE)
        model.shape_material_friction_mode.assign(modes)
        with self.assertWarnsRegex(NewtonWarning, "articulated contacts"):
            solver = SolverSteel(model)
        self.assertTrue(solver._free_rigid_angular_rows)

    def test_invalid_values_raise_and_unsupported_options_warn(self):
        """Reject invalid modes and coefficients; leave the rows off, warning for rolling friction, for unsupported options."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        for options, option in (
            # Point friction: bisection with persistent patches would warn about the patches as well.
            ({"friction_mode": "bisection", "friction_anchor_beta": 0.0}, "friction_mode='bisection'"),
            ({"articulated_contact_response": "propagation"}, "articulated_contact_response='propagation'"),
        ):
            with self.subTest(option=option):
                with self.assertWarnsRegex(NewtonWarning, "does not support rolling friction"):
                    solver = SolverSteel(model, **options)
                self.assertFalse(solver._free_rigid_angular_rows)
        # The CPU solve has no angular rows.
        cpu_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        rolling_cfg = newton.ModelBuilder.ShapeConfig(friction_mode=_ROLLING_MODE)
        cpu_builder.add_shape_sphere(cpu_builder.add_body(), radius=_RADIUS, cfg=rolling_cfg)
        cpu_builder.add_ground_plane(cfg=rolling_cfg)
        with self.subTest(option="cpu"), self.assertWarnsRegex(NewtonWarning, "does not support rolling friction"):
            solver = SolverSteel(cpu_builder.finalize(device="cpu"))
        self.assertFalse(solver._free_rigid_angular_rows)
        for mode in (-1, 4):
            model.shape_material_friction_mode.fill_(mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "ShapeFrictionMode value"):
                SolverSteel(model)
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        solver = SolverSteel(model)
        model.shape_material_friction_mode.fill_(4)
        spatial_inertia = solver._body_I_m.numpy()
        model.body_mass.assign(2.0 * model.body_mass.numpy())
        flags = newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        with self.assertRaisesRegex(ValueError, "ShapeFrictionMode value"):
            solver.notify_model_changed(flags)
        # The check raises after the notification's other updates are applied.
        self.assertFalse(np.array_equal(solver._body_I_m.numpy(), spatial_inertia))
        # Reject an invalid coefficient that a mode enables, at construction and at notify.
        for name, mode in (("shape_material_mu_torsional", _TORSIONAL), ("shape_material_mu_rolling", _ROLLING_MODE)):
            array = getattr(model, name)
            original = array.numpy()
            for value in (-1.0e-3, np.nan):
                model.shape_material_friction_mode.fill_(int(mode))
                array.fill_(value)
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    SolverSteel(model)
                array.assign(original)
                solver = SolverSteel(model)
                array.fill_(value)
                with self.subTest(name=name, value=value, notify=True), self.assertRaisesRegex(ValueError, name):
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                array.assign(original)
        # A coefficient that no mode enables is not read.
        model.shape_material_friction_mode.fill_(int(_TORSIONAL))
        model.shape_material_mu_rolling.fill_(-1.0)
        SolverSteel(model)
        model.shape_material_mu_rolling.fill_(0.0)
        # A solver built without the rows ignores later mode edits.
        model.shape_material_friction_mode.fill_(int(_SLIDING))
        solver = SolverSteel(model)
        for mode in (4, int(_ROLLING_MODE)):
            model.shape_material_friction_mode.fill_(mode)
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        self.assertFalse(solver._free_rigid_angular_rows)

    def test_contact_friction_scale_scales_both_angular_coefficients(self):
        """Scale both angular coefficients by contact_friction_scale, at construction and after a shape notify.

        The spin row slows a spinning sphere at the scaled Coulomb rate, and a zero scale leaves the spin.
        """
        torsional, rolling = 5.0e-4, 2.0e-3
        rate = torsional * _GRAVITY / (0.4 * _RADIUS**2)
        free_spin = 6.0 * (1.0 - 0.05 * _DT) ** 96
        for scale in (0.0, 0.5, 1.0, 2.0):
            for notify in (False, True):
                seen = {}

                def on_solver(solver, notify=notify):
                    if notify:
                        solver.model.shape_material_mu_torsional.fill_(torsional)
                        solver.model.shape_material_mu_rolling.fill_(rolling)
                        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

                def observe(solver, contacts, observables, seen=seen):
                    count = solver.model.shape_count
                    seen["torsional"] = solver._free_rigid_mu_torsional.numpy()[:count]
                    seen["rolling"] = solver._free_rigid_mu_rolling.numpy()[:count]

                # The notify case builds the solver with other coefficients and notifies the tested ones.
                built = 3.0 if notify else 1.0
                with self.subTest(scale=scale, notify=notify):
                    _, twist, _ = _simulate(
                        "sphere",
                        0.2,
                        angular=(0.0, 0.0, 6.0),
                        friction_mode=_ROLLING_MODE,
                        torsional_material=built * torsional,
                        rolling_material=built * rolling,
                        contact_friction_scale=scale,
                        on_solver=on_solver,
                        observe=observe,
                    )
                    np.testing.assert_array_equal(seen["torsional"], np.float32(torsional) * np.float32(scale))
                    np.testing.assert_array_equal(seen["rolling"], np.float32(rolling) * np.float32(scale))
                    self.assertAlmostEqual(twist[5], free_spin - scale * rate * 0.2, delta=0.1)

    def test_scaled_angular_coefficient_outside_float32_raises(self):
        """Reject an enabled angular coefficient whose product with contact_friction_scale overflows float32."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        for name in ("shape_material_mu_torsional", "shape_material_mu_rolling"):
            array = getattr(model, name)
            array.fill_(1.0e30)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"{name} \\* contact_friction_scale"):
                SolverSteel(model, contact_friction_scale=1.0e10)
            array.fill_(1.0e-3)
            solver = SolverSteel(model, contact_friction_scale=1.0e10)
            array.fill_(1.0e30)
            with self.subTest(name=name, notify=True), self.assertRaisesRegex(ValueError, name):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            array.fill_(1.0e-3)
        # The unscaled coefficient is in range.
        model.shape_material_mu_rolling.fill_(1.0e30)
        SolverSteel(model)

    def test_eager_shape_notify_reads_one_status_on_the_host(self):
        """Check an eager shape notification's friction inputs on the device and read back one small status."""
        model, _ = _scene("sphere", count=64)
        numpy = wp.array.numpy
        for mode, rows in ((_ROLLING_MODE, True), (_SLIDING, False)):
            model.shape_material_friction_mode.fill_(int(mode))
            model.shape_material_mu_torsional.fill_(1.0e-3)
            model.shape_material_mu_rolling.fill_(1.0e-3)
            solver = SolverSteel(model)
            self.assertEqual(solver._free_rigid_angular_rows, rows)
            sizes = []

            def counting_numpy(array, *args, sizes=sizes, **kwargs):
                sizes.append(int(array.size))
                return numpy(array, *args, **kwargs)

            with self.subTest(mode=mode.name), unittest.mock.patch.object(wp.array, "numpy", counting_numpy):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            # The angular rows add the mode and coefficient checks to the status; neither copies a shape array.
            self.assertEqual(sizes, [2] if rows else [1])

    def test_articulated_rolling_warns_whatever_the_free_body_shapes(self):
        """Warn about rolling friction on an articulated sphere's contact, which keeps three rows, with or without a free sphere.

        Rolling comes from the sphere or from the ground. A torsional free sphere elsewhere turns the free-body rows on;
        the articulated sphere's contact stays sliding.
        """
        rolling_cfg = {"mu_rolling": 0.002, "friction_mode": _ROLLING_ONLY}
        for rolling_shape, free_sphere in itertools.product(("sphere", "ground"), (False, True)):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            ground_cfg = newton.ModelBuilder.ShapeConfig(**rolling_cfg) if rolling_shape == "ground" else None
            builder.add_ground_plane(cfg=ground_cfg)
            inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
            root = builder.add_link(
                xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()),
                mass=_MASS,
                inertia=inertia,
                lock_inertia=True,
            )
            child = builder.add_link(
                xform=wp.transform((0.0, 0.0, 2.0 * _RADIUS), wp.quat_identity()),
                mass=_MASS,
                inertia=inertia,
                lock_inertia=True,
            )
            joints = [
                builder.add_joint_free(root),
                builder.add_joint_fixed(
                    root, child, parent_xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
                ),
            ]
            builder.add_articulation(joints)
            articulated_sphere = builder.add_shape_sphere(
                root,
                radius=_RADIUS,
                cfg=newton.ModelBuilder.ShapeConfig(density=0.0, **(rolling_cfg if rolling_shape == "sphere" else {})),
            )
            if free_sphere:
                free = builder.add_body(
                    xform=wp.transform((0.5, 0.0, _RADIUS), wp.quat_identity()),
                    mass=_MASS,
                    inertia=inertia,
                    lock_inertia=True,
                )
                builder.add_shape_sphere(
                    free,
                    radius=_RADIUS,
                    cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu_torsional=5.0e-4, friction_mode=_TORSIONAL),
                )
            model = builder.finalize()
            with self.subTest(rolling_shape=rolling_shape, free_sphere=free_sphere):
                with self.assertWarnsRegex(NewtonWarning, "does not support rolling friction on articulated contacts"):
                    solver = SolverSteel(model)
                self.assertEqual(solver._free_rigid_angular_rows, free_sphere)
                pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN)
                contacts = pipeline.contacts()
                state_0, state_1 = model.state(), model.state()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, model.control(), contacts, _DT)
                count = int(contacts.rigid_contact_count.numpy()[0])
                on_sphere = (contacts.rigid_contact_shape0.numpy()[:count] == articulated_sphere) | (
                    contacts.rigid_contact_shape1.numpy()[:count] == articulated_sphere
                )
                slots = solver._contact_slots_needed.numpy()[:count]
                self.assertTrue(np.any(on_sphere))
                np.testing.assert_array_equal(slots[on_sphere], 3)


def test_linear_row_builder_leaves_the_angular_rows(test, device):
    """Write only the normal and sliding rows of a six-row free-body contact; rows 3-5 belong to the angular builder."""
    sentinel = 123.0
    patches = FrictionPatches()
    patches.enabled = 0
    patches.weight = wp.zeros(0, dtype=float, device=device)
    patches.next_contact = wp.zeros(0, dtype=int, device=device)
    patches.point_a = wp.zeros(0, dtype=wp.vec3, device=device)
    patches.point_b = wp.zeros(0, dtype=wp.vec3, device=device)
    patches.phi = wp.array([wp.vec2(0.2, 0.3)], dtype=wp.vec2, device=device)

    def ints(value, shape=(1,)):
        return wp.full(shape, value, dtype=int, device=device)

    def floats(value, shape=(1,), dtype=float):
        return wp.full(shape, value, dtype=dtype, device=device)

    outputs = [
        ints(int(sentinel), (1, 6)),
        ints(int(sentinel), (1, 6)),
        floats(sentinel, (1, 6, 6)),
        floats(sentinel, (1, 6, 6)),
        ints(int(sentinel), (1, 6)),
        ints(int(sentinel), (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
    ]
    wp.launch(
        build_mf_contact_rows,
        dim=1,
        inputs=[
            ints(1),
            1,
            floats(0.0, dtype=wp.vec3),
            floats(0.0, dtype=wp.vec3),
            wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device),
            ints(-1),
            ints(-1),
            floats(0.0),
            floats(0.0),
            ints(0),
            ints(0),
            ints(1),
            ints(-1),
            ints(-1),
            ints(0),
            floats(0.0, dtype=wp.vec3),
            ints(-1),
            floats(0.0, dtype=wp.transform),
            floats(0.0, dtype=wp.spatial_vector),
            None,
            ints(0),
            0,
            floats(0.5),
            wp.full((1,), int(_SLIDING), dtype=wp.int32, device=device),
            ints(6),
            floats(0.0),
            patches,
            1.0,
            0,
            0,
            0.0,
            None,
            floats(float("inf")),
        ],
        outputs=outputs,
        device=device,
    )
    row_type, row_phi = outputs[4].numpy()[0], outputs[7].numpy()[0]
    np.testing.assert_array_equal(
        row_type[:3], [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    )
    np.testing.assert_allclose(row_phi[1:3], (0.2, 0.3), rtol=1.0e-6)
    for output in outputs:
        np.testing.assert_array_equal(output.numpy()[0, 3:], sentinel)


@wp.kernel(enable_backward=False)
def _pair_coefficients_kernel(
    modes: wp.array[wp.int32],
    mu_torsional: wp.array[float],
    mu_rolling: wp.array[float],
    shape_b: wp.array[int],
    out: wp.array[wp.vec2],
):
    i = wp.tid()
    torsional, rolling = free_rigid_angular_friction_coefficients(0, shape_b[i], modes, mu_torsional, mu_rolling)
    out[i] = wp.vec2(torsional, rolling)


def test_rolling_only_shape_takes_no_torsion_from_a_default_ground(test, device):
    """Give a rolling-only peg on a default ground rolling friction and no torsion, whatever the ground stores.

    Shape 0 is a default ground (SLIDING, the builder's default mu_torsional). Torsion needs one of the two shapes to
    enable it; the coefficient is then the larger of the two.
    """
    defaults = newton.ModelBuilder.ShapeConfig()
    ground = (int(_SLIDING), defaults.mu_torsional, defaults.mu_rolling)
    pegs = ((int(_ROLLING_ONLY), 0.0, 1.0e-3), (int(_ROLLING_MODE), 0.0, 1.0e-3), (int(_TORSIONAL), 2.0e-3, 1.0e-3))
    shapes = (ground, *pegs)
    out = wp.zeros(len(pegs), dtype=wp.vec2, device=device)
    wp.launch(
        _pair_coefficients_kernel,
        dim=len(pegs),
        inputs=[
            wp.array([s[0] for s in shapes], dtype=wp.int32, device=device),
            wp.array([s[1] for s in shapes], dtype=float, device=device),
            wp.array([s[2] for s in shapes], dtype=float, device=device),
            wp.array(np.arange(1, len(shapes)), dtype=int, device=device),
        ],
        outputs=[out],
        device=device,
    )
    expected = [
        (0.0, max(1.0e-3, defaults.mu_rolling)),
        (max(0.0, defaults.mu_torsional), max(1.0e-3, defaults.mu_rolling)),
        (max(2.0e-3, defaults.mu_torsional), 0.0),
    ]
    np.testing.assert_allclose(out.numpy(), expected, rtol=1.0e-6)


class TestFreeRigidAngularRowBuilder(unittest.TestCase):
    pass


add_function_test(
    TestFreeRigidAngularRowBuilder,
    "test_linear_row_builder_leaves_the_angular_rows",
    test_linear_row_builder_leaves_the_angular_rows,
    devices=get_test_devices(),
)
add_function_test(
    TestFreeRigidAngularRowBuilder,
    "test_rolling_only_shape_takes_no_torsion_from_a_default_ground",
    test_rolling_only_shape_takes_no_torsion_from_a_default_ground,
    devices=get_test_devices(),
)


# Slots per contact of a free sphere on a sliding ground, by the sphere's MuJoCo condim.
_CONDIM_SLOTS = {1: 3, 3: 3, 4: 4, 6: 6}


def _first_contact_slots(builder: newton.ModelBuilder) -> tuple[int, bool]:
    """Step an imported scene once; return the first contact's row slots and whether the rows are on."""
    model = builder.finalize()
    solver = SolverSteel(model)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, model.control(), contacts, _DT)
    return int(solver._contact_slots_needed.numpy()[0]), solver._free_rigid_angular_rows


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFrictionImport(unittest.TestCase):
    def test_mjcf_condim_selects_the_rows(self):
        """Give an MJCF sphere the rows its condim selects, direct or inherited from a default."""
        cases = [(condim, False) for condim in _CONDIM_SLOTS] + [(6, True)]
        for condim, inherited in cases:
            with self.subTest(condim=condim, inherited=inherited):
                default = f'<default><geom condim="{condim}"/></default>' if inherited else ""
                geom = "" if inherited else f' condim="{condim}"'
                mjcf = (
                    f"<mujoco>{default}<worldbody>"
                    '<geom type="plane" size="1 1 0.1" condim="3"/>'
                    f'<body pos="0 0 0.0299"><freejoint/><geom type="sphere" size="0.03"{geom}/></body>'
                    "</worldbody></mujoco>"
                )
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                builder.add_mjcf(mjcf)
                slots, rows = _first_contact_slots(builder)
                self.assertEqual(slots, _CONDIM_SLOTS[condim])
                self.assertEqual(rows, condim > 3)

    @requires("pxr.Usd")
    def test_usd_mjc_condim_selects_the_rows(self):
        """Give a USD sphere the rows its ``mjc:condim`` selects."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        for condim, expected in _CONDIM_SLOTS.items():
            with self.subTest(condim=condim):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")
                ground = UsdGeom.Cube.Define(stage, "/World/Ground")
                ground.AddTranslateOp().Set((0.0, 0.0, -1.0))
                UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
                body = UsdGeom.Xform.Define(stage, "/World/Ball")
                body.AddTranslateOp().Set((0.0, 0.0, 0.0299))
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                sphere = UsdGeom.Sphere.Define(stage, "/World/Ball/Collider")
                sphere.GetRadiusAttr().Set(0.03)
                UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
                sphere.GetPrim().CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(condim)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                builder.add_usd(stage, schema_resolvers=[SchemaResolverNewton(), SchemaResolverMjc()])
                slots, rows = _first_contact_slots(builder)
                self.assertEqual(slots, expected)
                self.assertEqual(rows, condim > 3)


if __name__ == "__main__":
    unittest.main()
