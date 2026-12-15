# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import BodyFlags, ModelBuilder
from newton.tests.unittest_utils import MUJOCO_MODULES, add_function_test, get_test_devices, requires


class TestKinematicLinks(unittest.TestCase):
    """Tests for kinematic body flag handling."""

    def test_body_flags_persist_through_finalize(self):
        """body_flags array on the finalized Model has correct length and values."""
        builder = ModelBuilder()
        builder.add_body(mass=1.0)
        builder.add_body(mass=0.0, is_kinematic=True)
        builder.add_body(mass=2.0)

        model = builder.finalize()
        flags = model.body_flags.numpy()

        self.assertEqual(len(flags), 3)
        self.assertEqual(flags[0], BodyFlags.DYNAMIC)
        self.assertTrue(flags[1] & BodyFlags.KINEMATIC)
        self.assertEqual(flags[2], BodyFlags.DYNAMIC)

    def test_invalid_body_flag_raises_during_finalize(self):
        """finalize() rejects stored body flags that are not a single body state."""
        builder = ModelBuilder()
        builder.add_body(mass=1.0, label="invalid_body")
        builder.body_flags[0] = int(BodyFlags.ALL)

        with self.assertRaises(ValueError) as exc_info:
            builder.finalize()

        self.assertIn("invalid_body", str(exc_info.exception))
        self.assertIn("BodyFlags.DYNAMIC", str(exc_info.exception))
        self.assertIn("BodyFlags.KINEMATIC", str(exc_info.exception))

    def test_body_flags_survive_collapse_fixed_joints(self):
        """Kinematic flags remain attached to retained bodies after collapse."""
        builder = ModelBuilder()
        root = builder.add_link(mass=1.0, is_kinematic=True, label="kinematic_root")
        child = builder.add_link(mass=2.0, label="fixed_child")

        j0 = builder.add_joint_free(parent=-1, child=root)
        j1 = builder.add_joint_fixed(parent=root, child=child)
        builder.add_articulation([j0, j1])

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_count, 1)
        self.assertEqual(builder.body_flags[0], BodyFlags.KINEMATIC)

        model = builder.finalize()
        np.testing.assert_array_equal(model.body_flags.numpy(), np.array([BodyFlags.KINEMATIC], dtype=np.int32))

    def test_kinematic_root_link_in_articulation(self):
        """A kinematic root link with dynamic children should be valid."""
        builder = ModelBuilder()
        root = builder.add_link(mass=0.0, is_kinematic=True, label="root")
        child = builder.add_link(mass=1.0, label="child")

        j0 = builder.add_joint_fixed(parent=-1, child=root)
        j1 = builder.add_joint_revolute(
            parent=root,
            child=child,
            axis=(0.0, 0.0, 1.0),
        )
        builder.add_articulation([j0, j1])

        model = builder.finalize()
        flags = model.body_flags.numpy()
        self.assertTrue(flags[root] & BodyFlags.KINEMATIC)
        self.assertEqual(flags[child], BodyFlags.DYNAMIC)

    def test_kinematic_non_root_link_raises(self):
        """A kinematic link attached to a non-world parent must raise ValueError."""
        builder = ModelBuilder()
        root = builder.add_link(mass=1.0, label="root")
        child = builder.add_link(mass=0.0, is_kinematic=True, label="child")

        j0 = builder.add_joint_free(parent=-1, child=root)
        j1 = builder.add_joint_revolute(
            parent=root,
            child=child,
            axis=(0.0, 0.0, 1.0),
        )

        with self.assertRaises(ValueError, msg="Only root bodies"):
            builder.add_articulation([j0, j1])

    def test_kinematic_middle_link_raises(self):
        """A kinematic link in the middle of a chain must raise ValueError."""
        builder = ModelBuilder()
        b0 = builder.add_link(mass=1.0, label="b0")
        b1 = builder.add_link(mass=1.0, is_kinematic=True, label="b1")
        b2 = builder.add_link(mass=1.0, label="b2")

        j0 = builder.add_joint_free(parent=-1, child=b0)
        j1 = builder.add_joint_revolute(parent=b0, child=b1, axis=(0.0, 0.0, 1.0))
        j2 = builder.add_joint_revolute(parent=b1, child=b2, axis=(0.0, 0.0, 1.0))

        with self.assertRaises(ValueError, msg="Only root bodies"):
            builder.add_articulation([j0, j1, j2])

    def test_imported_kinematic_root_attached_to_parent_raises(self):
        """Sequential articulation composition preserves the root-only kinematic rule."""
        builder = ModelBuilder()
        parent = builder.add_body(mass=1.0, label="parent")
        imported_root = builder.add_link(mass=1.0, is_kinematic=True, label="imported_root")
        imported_joint = builder.add_joint_fixed(parent=parent, child=imported_root)

        with self.assertRaises(ValueError, msg="Only root bodies"):
            builder._finalize_imported_articulation([imported_joint], parent_body=parent)

    def test_featherstone_rebuilds_mass_matrix_after_kinematic_toggle(self):
        """notify_model_changed() should force a Featherstone mass-matrix rebuild."""
        sim_dt = 1.0 / 60.0
        applied_wrench = np.array([200.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            is_kinematic=True,
            label="toggle_body",
        )
        builder.add_shape_sphere(body, radius=0.1)

        model = builder.finalize(requires_grad=False)
        solver = newton.solvers.SolverFeatherstone(
            model,
            angular_damping=0.0,
            update_mass_matrix_interval=100,
        )

        state_0, state_1 = model.state(), model.state()
        control = model.control()
        solver.step(state_0, state_1, control, None, sim_dt)
        state_0, state_1 = state_1, state_0

        flags = model.body_flags.numpy()
        flags[body] = int(BodyFlags.DYNAMIC)
        model.body_flags.assign(flags)
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

        _set_body_wrench(control, body, applied_wrench)
        solver.step(state_0, state_1, control, None, sim_dt)

        pos_after_toggle = state_1.body_q.numpy()[body, :3]
        self.assertGreater(
            pos_after_toggle[0],
            1.0e-2,
            "Dynamic body should move on the first step after a kinematic toggle.",
        )

    def test_featherstone_refreshes_joint_inertia_separately_from_forces(self):
        """Refresh a cached mass matrix for armature changes but retain it for force edits."""
        builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
        body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_revolute(-1, body, armature=0.1)
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverFeatherstone(model, update_mass_matrix_interval=100)
        state_in, state_out = model.state(), model.state()
        control = model.control()
        control.joint_f.fill_(1.0)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        solver.step(state_in, state_out, control, None, 0.01)
        initial_velocity = state_out.joint_qd.numpy().copy()
        model.joint_damping.fill_(0.2)
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
        self.assertFalse(solver._mass_matrix_dirty)
        model.joint_armature.fill_(2.0)
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES)
        solver.step(state_in, state_out, control, None, 0.01)
        reference = newton.solvers.SolverFeatherstone(model)
        reference_out = model.state()
        reference.step(state_in, reference_out, control, None, 0.01)
        np.testing.assert_allclose(state_out.joint_qd.numpy(), reference_out.joint_qd.numpy())
        self.assertLess(float(state_out.joint_qd.numpy()[0]), float(initial_velocity[0]))

    def test_immovable_contact_pair_filtering(self):
        """Filter static-static pairs while making other immovable pairs configurable."""
        for shape_a, shape_b in [
            ("kinematic", "kinematic"),
            ("static", "kinematic"),
            ("kinematic", "static"),
            ("static", "static"),
        ]:
            model = _build_contact_pair(shape_a, shape_b)
            with self.subTest(shape_a=shape_a, shape_b=shape_b, model_pair_superset=True):
                expected_pair_count = 0 if shape_a == "static" and shape_b == "static" else 1
                self.assertEqual(model.shape_contact_pair_count, expected_pair_count)
            for broad_phase in ("explicit", "nxn", "sap"):
                with self.subTest(
                    shape_a=shape_a,
                    shape_b=shape_b,
                    broad_phase=broad_phase,
                    include_static_kinematic_pairs=False,
                ):
                    count = _rigid_contact_count(
                        model,
                        broad_phase=broad_phase,
                        include_static_kinematic_pairs=False,
                    )
                    self.assertEqual(count, 0)

                with self.subTest(
                    shape_a=shape_a,
                    shape_b=shape_b,
                    broad_phase=broad_phase,
                    include_static_kinematic_pairs=True,
                ):
                    count = _rigid_contact_count(
                        model,
                        broad_phase=broad_phase,
                        include_static_kinematic_pairs=True,
                    )
                    if shape_a == "static" and shape_b == "static":
                        self.assertEqual(count, 0)
                    else:
                        self.assertGreater(count, 0)

                with self.subTest(shape_a=shape_a, shape_b=shape_b, broad_phase=broad_phase, omitted=True):
                    if shape_a == "static" and shape_b == "static":
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", newton.NewtonDeprecationWarning)
                            self.assertEqual(_rigid_contact_count(model, broad_phase=broad_phase), 0)
                    else:
                        with self.assertWarnsRegex(newton.NewtonDeprecationWarning, r"\(1 in this model\)") as caught:
                            self.assertGreater(_rigid_contact_count(model, broad_phase=broad_phase), 0)
                        self.assertEqual(caught.filename, __file__)

    def test_immovable_pair_warning_follows_groups_edited_after_finalize(self):
        for groups, warns in (((1, 1), True), ((1, 2), False)):
            for broad_phase in ("nxn", "sap"):
                with self.subTest(groups=groups, broad_phase=broad_phase):
                    # Finalize with the opposite outcome, then edit the groups.
                    model = _build_contact_pair("kinematic", "kinematic", groups=(1, 2) if warns else (1, 1))
                    model.shape_collision_group.assign(groups)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", newton.NewtonDeprecationWarning)
                        count = _rigid_contact_count(model, broad_phase=broad_phase)
                    self.assertEqual(len(caught), int(warns))
                    self.assertEqual(count > 0, warns)

    def test_immovable_pair_warning_follows_supplied_broad_phase(self):
        model = _build_contact_pair("static", "kinematic")
        colliding = model.shape_flags.numpy().copy()
        kinematic_off = colliding.copy()
        kinematic_off[1] = 0
        # The broad phase's shapes decide, not the model's flags; without flags it tests every shape.
        for model_flags, broad_phase_flags, warns in ((colliding, kinematic_off, False), (kinematic_off, None, True)):
            model.shape_flags.assign(model_flags)
            for broad_phase_type in (newton.geometry.BroadPhaseAllPairs, newton.geometry.BroadPhaseSAP):
                with self.subTest(broad_phase=broad_phase_type.__name__, warns=warns):
                    narrow_phase = newton.geometry.NarrowPhase(
                        max_candidate_pairs=4,
                        device=model.device,
                        shape_aabb_lower=wp.zeros(model.shape_count, dtype=wp.vec3, device=model.device),
                        shape_aabb_upper=wp.zeros(model.shape_count, dtype=wp.vec3, device=model.device),
                    )
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", newton.NewtonDeprecationWarning)
                        newton.CollisionPipeline(
                            model,
                            broad_phase=broad_phase_type(model.shape_world, broad_phase_flags, device=model.device),
                            narrow_phase=narrow_phase,
                        )
                    self.assertEqual(len(caught), int(warns))

    def test_immovable_filter_does_not_remove_dynamic_pairs(self):
        for shape_a, shape_b in [
            ("dynamic", "static"),
            ("static", "dynamic"),
            ("dynamic", "kinematic"),
            ("kinematic", "dynamic"),
        ]:
            model = _build_contact_pair(shape_a, shape_b)
            for broad_phase in ("explicit", "nxn", "sap"):
                with self.subTest(shape_a=shape_a, shape_b=shape_b, broad_phase=broad_phase):
                    count = _rigid_contact_count(
                        model,
                        broad_phase=broad_phase,
                        include_static_kinematic_pairs=False,
                    )
                    self.assertGreater(count, 0)
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", newton.NewtonDeprecationWarning)
                        self.assertGreater(_rigid_contact_count(model, broad_phase=broad_phase), 0)


class TestKinematicLinksCanonical(unittest.TestCase):
    pass


KINEMATIC_TEST_WRENCH = np.array([20.0, -15.0, 10.0, 0.5, -0.4, 0.3], dtype=np.float32)


def _uses_maximal_coordinates(solver) -> bool:
    return isinstance(
        solver,
        newton.solvers.SolverKamino
        | newton.solvers.SolverXPBD
        | newton.solvers.SolverSemiImplicit
        | newton.solvers.SolverVBD,
    )


def _create_contacts(model: newton.Model, solver):
    if isinstance(solver, newton.solvers.SolverMuJoCo):
        return None, None
    collision_pipeline = newton.CollisionPipeline(model)
    return collision_pipeline, collision_pipeline.contacts()


def _find_joint_for_child(model: newton.Model, child: int) -> int:
    joint_child = model.joint_child.numpy()
    indices = np.where(joint_child == child)[0]
    if len(indices) != 1:
        raise AssertionError(f"Expected exactly one joint for child body {child}, found {len(indices)}")
    return int(indices[0])


def _set_body_wrench(control: newton.Control, body_index: int, wrench: np.ndarray) -> None:
    body_f = control.body_f.numpy()
    body_f[body_index] = wrench
    control.body_f.assign(body_f)


def _assert_quat_close(test: unittest.TestCase, qa: np.ndarray, qb: np.ndarray, min_dot: float = 0.999) -> None:
    dot = abs(float(np.dot(qa, qb)))
    test.assertGreater(dot, min_dot, f"Quaternion mismatch: |dot|={dot:.6f} <= {min_dot}")


def _configure_contact_defaults(builder: ModelBuilder) -> None:
    builder.default_shape_cfg.ke = 1.0e4
    builder.default_shape_cfg.kd = 500.0
    builder.default_shape_cfg.kf = 0.5


def _build_contact_pair(shape_a: str, shape_b: str, groups: tuple[int, int] = (1, 1)) -> newton.Model:
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _configure_contact_defaults(builder)

    def add_sphere(kind: str, x: float, group: int) -> None:
        xform = wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())
        cfg = builder.default_shape_cfg.copy()
        cfg.collision_group = group
        if kind == "static":
            builder.add_shape_sphere(-1, xform=xform, radius=0.5, cfg=cfg)
        elif kind == "kinematic":
            body = builder.add_body(xform=xform, mass=1.0, is_kinematic=True)
            builder.add_shape_sphere(body, radius=0.5, cfg=cfg)
        elif kind == "dynamic":
            body = builder.add_body(xform=xform, mass=1.0)
            builder.add_shape_sphere(body, radius=0.5, cfg=cfg)
        else:
            raise ValueError(f"Unsupported shape kind: {kind}")

    add_sphere(shape_a, -0.25, groups[0])
    add_sphere(shape_b, 0.25, groups[1])
    return builder.finalize(requires_grad=False)


def _rigid_contact_count(
    model: newton.Model,
    *,
    broad_phase: str = "explicit",
    include_static_kinematic_pairs: bool | None = None,
) -> int:
    # None omits the argument, so the tests see the constructor's default.
    kwargs = (
        {}
        if include_static_kinematic_pairs is None
        else {"include_static_kinematic_pairs": include_static_kinematic_pairs}
    )
    pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase, **kwargs)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    return int(contacts.rigid_contact_count.numpy()[0])


def _build_free_root_scene(device):
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _configure_contact_defaults(builder)

    kinematic_body = builder.add_body(
        xform=wp.transform(wp.vec3(-0.3, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        is_kinematic=True,
        label="kinematic_free",
    )
    builder.add_shape_box(kinematic_body, hx=0.25, hy=0.15, hz=0.15)

    probe_body = builder.add_body(
        xform=wp.transform(wp.vec3(0.45, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        label="probe",
    )
    builder.add_shape_sphere(probe_body, radius=0.1)

    builder.color()
    model = builder.finalize(device=device)
    kinematic_joint = _find_joint_for_child(model, kinematic_body)
    return model, kinematic_body, probe_body, kinematic_joint


def _build_free_root_to_prismatic_scene(device):
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _configure_contact_defaults(builder)

    kinematic_body = builder.add_body(
        xform=wp.transform(wp.vec3(-0.1, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        is_kinematic=True,
        label="kinematic_free",
    )
    builder.add_shape_box(kinematic_body, hx=0.25, hy=0.15, hz=0.15)

    probe_body = builder.add_link(mass=1.0, label="prismatic_probe")
    builder.add_shape_sphere(probe_body, radius=0.1)
    probe_joint = builder.add_joint_prismatic(
        parent=-1,
        child=probe_body,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(0.45, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([probe_joint])

    builder.color()
    model = builder.finalize(device=device)
    return model, kinematic_body, probe_body, _find_joint_for_child(model, kinematic_body), probe_joint


def _build_revolute_root_pendulum_scene(device):
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _configure_contact_defaults(builder)

    root = builder.add_link(mass=1.0, is_kinematic=True, label="kinematic_root")
    pendulum = builder.add_link(mass=1.0, label="pendulum")

    root_joint = builder.add_joint_revolute(parent=-1, child=root, axis=newton.Axis.Y, label="kinematic_root_joint")
    pendulum_joint = builder.add_joint_revolute(
        parent=root,
        child=pendulum,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.45, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        label="pendulum_joint",
    )
    builder.add_articulation([root_joint, pendulum_joint])

    # Offset kinematic geometry creates a sweeping contact path during root rotation.
    builder.add_shape_box(
        root,
        xform=wp.transform(wp.vec3(0.6, 0.0, 0.0), wp.quat_identity()),
        hx=0.15,
        hy=0.08,
        hz=0.08,
    )
    builder.add_shape_sphere(
        pendulum,
        xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
        radius=0.1,
    )

    probe_body = builder.add_body(
        xform=wp.transform(wp.vec3(0.72, 0.0, 0.0), wp.quat_identity()),
        mass=0.6,
        label="probe",
    )
    builder.add_shape_sphere(probe_body, radius=0.1)

    builder.color()
    model = builder.finalize(device=device)
    return model, root, pendulum, probe_body, root_joint


def _build_fixed_root_scene(device):
    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _configure_contact_defaults(builder)

    static_body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        is_kinematic=True,
        label="static_root",
    )
    static_joint = builder.add_joint_fixed(parent=-1, child=static_body, label="static_root_joint")
    builder.add_articulation([static_joint])
    builder.add_shape_box(static_body, hx=0.25, hy=0.25, hz=0.25)

    probe_body = builder.add_body(
        xform=wp.transform(wp.vec3(-1.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        label="probe",
    )
    builder.add_shape_sphere(probe_body, radius=0.12)

    builder.color()
    model = builder.finalize(device=device)
    probe_joint = _find_joint_for_child(model, probe_body)
    return model, static_body, probe_body, probe_joint


def test_kinematic_free_base_prescribed_motion(
    test: TestKinematicLinksCanonical,
    device,
    solver_fn,
):
    sim_dt = 1.0 / 240.0
    steps = 100
    x0 = -0.3
    vx = 1.0

    def run_once(apply_force: bool):
        model, kinematic_body, probe_body, kinematic_joint = _build_free_root_scene(device)
        solver = solver_fn(model)
        collision_pipeline, contacts = _create_contacts(model, solver)
        state_0, state_1 = model.state(), model.state()
        control = model.control()

        q_start = int(model.joint_q_start.numpy()[kinematic_joint])
        qd_start = int(model.joint_qd_start.numpy()[kinematic_joint])

        max_probe_speed = 0.0
        initial_probe_pos = state_0.body_q.numpy()[probe_body, :3].copy()

        for step_idx in range(steps):
            t = step_idx * sim_dt

            joint_q = state_0.joint_q.numpy()
            joint_qd = state_0.joint_qd.numpy()
            joint_q[q_start : q_start + 7] = np.array([x0 + vx * t, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            joint_qd[qd_start : qd_start + 6] = np.array([vx, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            state_0.joint_q.assign(joint_q)
            state_0.joint_qd.assign(joint_qd)
            newton.eval_fk(
                model, state_0.joint_q, state_0.joint_qd, state_0, body_flag_filter=newton.BodyFlags.KINEMATIC
            )

            control.body_f.zero_()
            if apply_force:
                _set_body_wrench(control, kinematic_body, KINEMATIC_TEST_WRENCH)

            if contacts is not None:
                collision_pipeline.collide(state_0, contacts)

            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

            probe_speed = float(np.linalg.norm(state_0.body_qd.numpy()[probe_body, :3]))
            max_probe_speed = max(max_probe_speed, probe_speed)

        body_q = state_0.body_q.numpy()
        body_qd = state_0.body_qd.numpy()
        return {
            "kin_pos": body_q[kinematic_body, :3].copy(),
            "kin_quat": body_q[kinematic_body, 3:].copy(),
            "kin_qd": body_qd[kinematic_body].copy(),
            "probe_pos": body_q[probe_body, :3].copy(),
            "probe_qd": body_qd[probe_body].copy(),
            "probe_max_speed": max_probe_speed,
            "probe_displacement": float(np.linalg.norm(body_q[probe_body, :3] - initial_probe_pos)),
        }

    no_force = run_once(apply_force=False)
    with_force = run_once(apply_force=True)

    expected_final_x = x0 + vx * (steps - 1) * sim_dt

    # Prescribed motion should drive the kinematic body along +x.
    test.assertAlmostEqual(no_force["kin_pos"][0], expected_final_x, delta=4e-2)
    test.assertLess(abs(float(no_force["kin_pos"][1])), 2e-2)
    test.assertLess(abs(float(no_force["kin_pos"][2])), 2e-2)
    test.assertGreater(float(no_force["kin_qd"][0]), 2e-1)

    # Applied forces should have no/almost no effect on prescribed motion.
    np.testing.assert_allclose(with_force["kin_pos"], no_force["kin_pos"], atol=8e-3)
    _assert_quat_close(test, with_force["kin_quat"], no_force["kin_quat"], min_dot=0.9995)
    test.assertLess(np.linalg.norm(with_force["kin_qd"] - no_force["kin_qd"]), 4e-1)

    # Collision with dynamic body should happen and update velocity.
    test.assertGreater(no_force["probe_max_speed"], 3e-2)
    test.assertTrue(
        float(np.linalg.norm(no_force["probe_qd"][:3])) > 5e-3 or no_force["probe_displacement"] > 1e-3,
        "Probe should show collision-driven velocity/displacement update",
    )


def test_kinematic_free_base_drives_dense_articulation(
    test: TestKinematicLinksCanonical,
    device,
    solver_fn,
):
    """Check that a prescribed kinematic free base pushes a dense articulation's probe without sinking into it."""
    model, kinematic_body, probe_body, kinematic_joint, probe_joint = _build_free_root_to_prismatic_scene(device)
    solver = solver_fn(model)
    collision_pipeline, contacts = _create_contacts(model, solver)
    state_0, state_1 = model.state(), model.state()
    q_start = int(model.joint_q_start.numpy()[kinematic_joint])
    qd_start = int(model.joint_qd_start.numpy()[kinematic_joint])
    probe_qd_start = int(model.joint_qd_start.numpy()[probe_joint])
    sim_dt = 1.0 / 240.0
    speed = 1.0

    # The 0.2 m start gap closes at step 48, so the last 12 steps push the probe.
    for step in range(60):
        joint_q = state_0.joint_q.numpy()
        joint_qd = state_0.joint_qd.numpy()
        joint_q[q_start : q_start + 7] = np.array(
            [-0.1 + step * speed * sim_dt, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32
        )
        joint_qd[qd_start : qd_start + 6] = np.array([speed, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        state_0.joint_q.assign(joint_q)
        state_0.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0, body_flag_filter=newton.BodyFlags.KINEMATIC)
        state_0.clear_forces()
        collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, None, contacts, sim_dt)
        state_0, state_1 = state_1, state_0

    # The probe keeps pace with the box (half-width 0.25 m) without the box entering the sphere (radius 0.1 m).
    body_q = state_0.body_q.numpy()
    gap = float(body_q[probe_body, 0] - 0.1 - (body_q[kinematic_body, 0] + 0.25))
    test.assertGreater(gap, -1.0e-3)
    test.assertAlmostEqual(float(state_0.joint_qd.numpy()[probe_qd_start]), speed, delta=0.05)


def test_kinematic_revolute_root_pendulum_prescribed_motion(
    test: TestKinematicLinksCanonical,
    device,
    solver_fn,
):
    sim_dt = 1.0 / 240.0
    steps = 120
    theta0 = -1.0
    omega = 2.0

    def run_once(apply_force: bool):
        model, root_body, pendulum_body, probe_body, root_joint = _build_revolute_root_pendulum_scene(device)
        solver = solver_fn(model)
        collision_pipeline, contacts = _create_contacts(model, solver)
        state_0, state_1 = model.state(), model.state()
        control = model.control()

        root_q_start = int(model.joint_q_start.numpy()[root_joint])
        root_qd_start = int(model.joint_qd_start.numpy()[root_joint])

        max_probe_speed = 0.0
        max_pendulum_speed = 0.0
        initial_probe_pos = state_0.body_q.numpy()[probe_body, :3].copy()

        for step_idx in range(steps):
            theta = theta0 + omega * step_idx * sim_dt

            if _uses_maximal_coordinates(solver):
                body_q = state_0.body_q.numpy()
                body_qd = state_0.body_qd.numpy()
                body_q[root_body, :3] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                body_q[root_body, 3:] = np.array(
                    wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(theta)),
                    dtype=np.float32,
                )
                body_qd[root_body] = np.array([0.0, 0.0, 0.0, 0.0, omega, 0.0], dtype=np.float32)
                state_0.body_q.assign(body_q)
                state_0.body_qd.assign(body_qd)
            else:
                joint_q = state_0.joint_q.numpy()
                joint_qd = state_0.joint_qd.numpy()
                joint_q[root_q_start] = theta
                joint_qd[root_qd_start] = omega
                state_0.joint_q.assign(joint_q)
                state_0.joint_qd.assign(joint_qd)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

            control.body_f.zero_()
            if apply_force:
                _set_body_wrench(control, root_body, KINEMATIC_TEST_WRENCH)

            if contacts is not None:
                collision_pipeline.collide(state_0, contacts)

            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

            body_qd = state_0.body_qd.numpy()
            max_probe_speed = max(max_probe_speed, float(np.linalg.norm(body_qd[probe_body, :3])))
            max_pendulum_speed = max(max_pendulum_speed, float(np.linalg.norm(body_qd[pendulum_body])))

        body_q = state_0.body_q.numpy()
        body_qd = state_0.body_qd.numpy()
        return {
            "root_pos": body_q[root_body, :3].copy(),
            "root_quat": body_q[root_body, 3:].copy(),
            "root_qd": body_qd[root_body].copy(),
            "probe_max_speed": max_probe_speed,
            "pendulum_max_speed": max_pendulum_speed,
            "probe_displacement": np.linalg.norm(body_q[probe_body, :3] - initial_probe_pos),
        }

    no_force = run_once(apply_force=False)
    with_force = run_once(apply_force=True)

    expected_final_quat = np.array(
        wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(theta0 + omega * (steps - 1) * sim_dt)),
        dtype=np.float32,
    )

    # Prescribed root motion should be reflected in root orientation and angular velocity.
    _assert_quat_close(test, no_force["root_quat"], expected_final_quat, min_dot=0.99)
    test.assertGreater(np.linalg.norm(no_force["root_qd"][3:]), 5e-1)

    # Applied forces should not perturb prescribed root motion.
    np.testing.assert_allclose(with_force["root_pos"], no_force["root_pos"], atol=1.5e-2)
    _assert_quat_close(test, with_force["root_quat"], no_force["root_quat"], min_dot=0.995)
    test.assertLess(np.linalg.norm(with_force["root_qd"] - no_force["root_qd"]), 8e-1)

    # Contact response should exist and dynamic pendulum velocity should update.
    test.assertGreater(no_force["probe_max_speed"], 2e-2)
    test.assertGreater(float(no_force["probe_displacement"]), 1e-2)
    test.assertGreater(no_force["pendulum_max_speed"], 2e-2)


def test_kinematic_fixed_root_static_force_immune(
    test: TestKinematicLinksCanonical,
    device,
    solver_fn,
):
    sim_dt = 1.0 / 240.0
    steps = 140
    probe_vx = 3.0

    def run_once(apply_force: bool):
        model, static_body, probe_body, probe_joint = _build_fixed_root_scene(device)
        solver = solver_fn(model)
        collision_pipeline, contacts = _create_contacts(model, solver)
        state_0, state_1 = model.state(), model.state()
        control = model.control()

        probe_qd_start = int(model.joint_qd_start.numpy()[probe_joint])
        joint_qd = state_0.joint_qd.numpy()
        joint_qd[probe_qd_start : probe_qd_start + 6] = np.array([probe_vx, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        state_0.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

        initial_static_q = state_0.body_q.numpy()[static_body].copy()

        for _ in range(steps):
            control.body_f.zero_()
            if apply_force:
                _set_body_wrench(control, static_body, KINEMATIC_TEST_WRENCH)

            if contacts is not None:
                collision_pipeline.collide(state_0, contacts)

            solver.step(state_0, state_1, control, contacts, sim_dt)
            state_0, state_1 = state_1, state_0

        body_q = state_0.body_q.numpy()
        body_qd = state_0.body_qd.numpy()
        return {
            "initial_static_q": initial_static_q,
            "static_pos": body_q[static_body, :3].copy(),
            "static_quat": body_q[static_body, 3:].copy(),
            "static_qd": body_qd[static_body].copy(),
            "probe_pos": body_q[probe_body, :3].copy(),
            "probe_qd": body_qd[probe_body].copy(),
        }

    no_force = run_once(apply_force=False)
    with_force = run_once(apply_force=True)

    # Fixed-root kinematic body remains static.
    np.testing.assert_allclose(no_force["static_pos"], no_force["initial_static_q"][:3], atol=2e-3)
    _assert_quat_close(test, no_force["static_quat"], no_force["initial_static_q"][3:], min_dot=0.9999)
    test.assertLess(np.linalg.norm(no_force["static_qd"]), 4e-1)

    # Applied forces should have no/almost no effect on static kinematic body state.
    np.testing.assert_allclose(with_force["static_pos"], no_force["static_pos"], atol=2e-3)
    _assert_quat_close(test, with_force["static_quat"], no_force["static_quat"], min_dot=0.9999)
    test.assertLess(np.linalg.norm(with_force["static_qd"] - no_force["static_qd"]), 6e-2)

    # Collision should occur and probe velocity should be updated from its initial +x launch.
    test.assertLess(no_force["probe_pos"][0], 0.25)
    test.assertGreater(abs(no_force["probe_qd"][0] - probe_vx), 2.5e-1)


def test_kinematic_runtime_toggle(
    test: TestKinematicLinksCanonical,
    device,
    solver_fn,
):
    """Toggle a body between kinematic and dynamic at runtime via notify_model_changed."""
    sim_dt = 1.0 / 240.0
    phase_steps = 60

    builder = ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        is_kinematic=True,
        label="toggle_body",
    )
    builder.add_shape_sphere(body, radius=0.1)
    builder.color()
    model = builder.finalize(device=device)
    solver = solver_fn(model)
    collision_pipeline, contacts = _create_contacts(model, solver)

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    applied_wrench = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Phase 1: body is kinematic — should not move under applied force.
    for _ in range(phase_steps):
        control.body_f.zero_()
        _set_body_wrench(control, body, applied_wrench)
        if contacts is not None:
            collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, sim_dt)
        state_0, state_1 = state_1, state_0

    pos_after_kinematic = state_0.body_q.numpy()[body, :3].copy()
    test.assertLess(np.linalg.norm(pos_after_kinematic), 1e-3, "Kinematic body should not move")

    # Toggle to dynamic.
    flags = model.body_flags.numpy()
    flags[body] = int(BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    # Phase 2: body is now dynamic — should move under applied force.
    for _ in range(phase_steps):
        control.body_f.zero_()
        _set_body_wrench(control, body, applied_wrench)
        if contacts is not None:
            collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, sim_dt)
        state_0, state_1 = state_1, state_0

    pos_after_dynamic = state_0.body_q.numpy()[body, :3].copy()
    test.assertGreater(pos_after_dynamic[0], 0.05, "Dynamic body should move under applied force")

    # Toggle back to kinematic.
    flags = model.body_flags.numpy()
    flags[body] = int(BodyFlags.KINEMATIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    pos_before_rekinematic = state_0.body_q.numpy()[body, :3].copy()

    # Phase 3: body is kinematic again — should not move further.
    for _ in range(phase_steps):
        control.body_f.zero_()
        _set_body_wrench(control, body, applied_wrench)
        if contacts is not None:
            collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, sim_dt)
        state_0, state_1 = state_1, state_0

    pos_after_rekinematic = state_0.body_q.numpy()[body, :3].copy()
    displacement = np.linalg.norm(pos_after_rekinematic - pos_before_rekinematic)
    test.assertLess(displacement, 1e-3, "Re-kinematic body should not move further")


def test_kinematic_prescribed_response_lifetime(
    test: TestKinematicLinksCanonical,
    device,
    solver_fn,
):
    """Drop a newly kinematic free body from the response and reject a kinematic body turning dynamic."""
    model, kinematic_body, probe_body, _kinematic_joint = _build_free_root_scene(device)
    solver = solver_fn(model)
    body_to_articulation = solver._body_to_articulation.numpy()
    kinematic_articulation = int(body_to_articulation[kinematic_body])
    probe_articulation = int(body_to_articulation[probe_body])
    test.assertEqual(int(solver._articulation_response_dof_count.numpy()[kinematic_articulation]), 0)

    flags = model.body_flags.numpy()
    flags[probe_body] = int(BodyFlags.KINEMATIC)
    model.body_flags.assign(flags)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    test.assertEqual(int(solver._articulation_response_dof_count.numpy()[probe_articulation]), 6)

    flags = model.body_flags.numpy()
    flags[kinematic_body] = int(BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    with test.assertRaisesRegex(RuntimeError, "reconstruct the solver"):
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)


devices = get_test_devices()
solvers = {
    "featherstone": lambda model: newton.solvers.SolverFeatherstone(model, angular_damping=0.0),
    "steel_serial": newton.solvers.SolverSteel,
    "steel_propagation": lambda model: newton.solvers.SolverSteel(model, articulated_contact_response="propagation"),
    "steel_colored": lambda model: newton.solvers.SolverSteel(
        model, solve_mode="colored", articulated_contact_response="propagation"
    ),
    "mujoco_cpu": requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)),
    "mujoco_warp": requires(*MUJOCO_MODULES)(lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False)),
    "mujoco_warp_mocap": requires(*MUJOCO_MODULES)(
        lambda model: newton.solvers.SolverMuJoCo(model, kinematic_root_mode="mocap")
    ),
    "xpbd": lambda model: newton.solvers.SolverXPBD(model, iterations=5, angular_damping=0.0),
    "semi_implicit": lambda model: newton.solvers.SolverSemiImplicit(model, angular_damping=0.0),
    "vbd": newton.solvers.SolverVBD,
    "lox": lambda model: newton.solvers.SolverKamino(
        model,
        config=newton.solvers.SolverKamino.Config.from_model(model, dynamics_solver="lox"),
    ),
}
for device in devices:
    for solver_name, solver_fn in solvers.items():
        if device.is_cuda and solver_name == "mujoco_cpu":
            continue
        if device.is_cpu and solver_name in ("mujoco_warp", "mujoco_warp_mocap", "steel_colored"):
            # On CPU the colored mode runs the serial propagation sweep.
            continue

        add_function_test(
            TestKinematicLinksCanonical,
            f"test_kinematic_free_base_prescribed_motion_{solver_name}",
            test_kinematic_free_base_prescribed_motion,
            devices=[device],
            solver_fn=solver_fn,
        )
        if solver_name == "mujoco_warp_mocap":
            # No other scene has a root that this mode exports differently.
            continue
        if solver_name.startswith("steel"):
            add_function_test(
                TestKinematicLinksCanonical,
                f"test_kinematic_prescribed_response_lifetime_{solver_name}",
                test_kinematic_prescribed_response_lifetime,
                devices=[device],
                solver_fn=solver_fn,
            )
        if solver_name == "steel_serial":
            add_function_test(
                TestKinematicLinksCanonical,
                "test_kinematic_free_base_drives_dense_articulation_steel_serial",
                test_kinematic_free_base_drives_dense_articulation,
                devices=[device],
                solver_fn=solver_fn,
            )
        add_function_test(
            TestKinematicLinksCanonical,
            f"test_kinematic_revolute_root_pendulum_prescribed_motion_{solver_name}",
            test_kinematic_revolute_root_pendulum_prescribed_motion,
            devices=[device],
            solver_fn=solver_fn,
        )
        add_function_test(
            TestKinematicLinksCanonical,
            f"test_kinematic_fixed_root_static_force_immune_{solver_name}",
            test_kinematic_fixed_root_static_force_immune,
            devices=[device],
            solver_fn=solver_fn,
        )
        # Kamino freezes body immovability when constructing the solver.
        if solver_name != "lox":
            add_function_test(
                TestKinematicLinksCanonical,
                f"test_kinematic_runtime_toggle_{solver_name}",
                test_kinematic_runtime_toggle,
                devices=[device],
                solver_fn=solver_fn,
            )


if __name__ == "__main__":
    unittest.main()
