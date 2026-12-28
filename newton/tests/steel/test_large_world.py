# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise large-world Steel contact and standalone joint paths."""

import unittest
import warnings
from itertools import pairwise
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry.sdf_planar_recovery import allocate_mesh_recovery
from newton._src.solvers.steel._testing import kernel_overrides
from newton.solvers import SolverSteel
from newton.solvers.experimental import slots
from newton.tests.steel._fixtures import split_platforms


@wp.kernel(enable_backward=False)
def _toggle(pool: slots.SlotPool, saved: wp.array[slots.SlotHandle], requested: wp.array[bool]):
    if requested[0]:
        if not slots.is_live(pool, saved[0]):
            saved[0] = slots.acquire(pool)
    else:
        slots.release(pool, saved[0])


def _loaded_welds(on_first_link=False):
    """Return a fixed-root revolute chain carrying a 50 kg weld below each moving link, and each weld's spread endpoints.

    With ``on_first_link`` every weld is authored on the first moving link instead.
    """
    b = newton.ModelBuilder()
    joints, links = [], []
    for i in range(7):
        pose = wp.transform(wp.vec3(0.3 * i, 0.0, 1.0), wp.quat_identity())
        link = b.add_link(xform=pose, mass=1.0, inertia=wp.diag(wp.vec3(0.01, 0.01, 0.01)))
        if i == 0:
            joints.append(b.add_joint_fixed(-1, link, parent_xform=pose))
        else:
            joints.append(
                b.add_joint_revolute(
                    links[-1],
                    link,
                    axis=(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
                    target_ke=200.0,
                    target_kd=5.0,
                )
            )
        links.append(link)
    b.add_articulation(joints)
    offset = wp.transform(wp.vec3(0.0, 0.0, -0.15), wp.quat_identity())
    targets = {}
    for link in links[1:]:
        payload = b.add_body(xform=b.body_q[link] * offset, mass=50.0, inertia=wp.diag(wp.vec3(0.5, 0.5, 0.5)))
        parent = links[1] if on_first_link else link
        joint = b.add_joint_d6(parent, payload, parent_xform=offset, collision_filter_parent=False)
        targets[joint] = (link, payload)
    return b.finalize(device="cpu"), targets


def _articulated_stacks():
    """Box stacks on 128 two-link articulations with free roots, on the ground."""
    b = newton.ModelBuilder()
    b.add_ground_plane()
    for i in range(128):
        x, y = 0.5 * (i % 16), 0.5 * (i // 16)
        root = b.add_link(xform=wp.transform(wp.vec3(x, y, 0.098), wp.quat_identity()))
        child = b.add_link(xform=wp.transform(wp.vec3(x, y, 0.297), wp.quat_identity()))
        for link in (root, child):
            b.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        hinge = wp.transform(wp.vec3(0.0, 0.0, 0.199), wp.quat_identity())
        joints = [
            b.add_joint_free(root),
            b.add_joint_revolute(root, child, axis=(1.0, 0.0, 0.0), parent_xform=hinge),
        ]
        b.add_articulation(joints)
        # Offset boxes give every stack points with and without tangent pairs.
        for k in range(6):
            pose = wp.transform(wp.vec3(x + 0.01 * (k % 2), y, 0.496 + 0.199 * k), wp.quat_identity())
            b.add_shape_box(b.add_body(xform=pose), hx=0.1, hy=0.1, hz=0.1)
    return b.finalize(device="cuda:0")


class TestSteelLargeWorldSleeping(unittest.TestCase):
    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_substep_sleep(self):
        """Sleeping coordinates come from the input even when intermediate states are stale."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.add_ground_plane()
        body = b.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.1), wp.quat_identity()))
        b.add_shape_sphere(body, radius=0.1)
        m = b.finalize(device="cuda:0")
        s = SolverSteel(
            m,
            substeps=2,
            solve_mode="colored",
            articulated_contact_response="propagation",
            enable_sleeping=True,
            sleep_quiet_time=0.01,
            friction_anchor_beta=0.0,
        )
        pipe = newton.CollisionPipeline(m)
        contacts = pipe.contacts()
        a, z = m.state(), m.state()
        for _ in range(4):
            pipe.collide(a, contacts)
            s.step(a, z, None, contacts, 0.01)
            a, z = z, a
        self.assertEqual(s._sleeping.body_awake.numpy()[0], 0)
        s._substep_state.joint_q.zero_()
        s._substep_state.body_q.zero_()
        pipe.collide(a, contacts)
        s.step(a, z, None, contacts, 0.01)
        np.testing.assert_array_equal(z.joint_q.numpy(), a.joint_q.numpy())
        np.testing.assert_array_equal(z.body_q.numpy(), a.body_q.numpy())

    def test_warmstarted_stack_sleeps(self):
        """Settle four warm-started boxes as one island within the displacement threshold."""
        b = newton.ModelBuilder()
        b.add_ground_plane()
        for level in range(4):
            pose = wp.transform(wp.vec3(0.0, 0.0, 0.1 + 0.2 * level), wp.quat_identity())
            b.add_shape_box(b.add_body(xform=pose), hx=0.1, hy=0.1, hz=0.1)
        m = b.finalize(device="cpu")
        pipe = newton.CollisionPipeline(m, contact_matching="sticky", rigid_contact_max=64)
        contacts = pipe.contacts()
        solver = SolverSteel(
            m,
            iterations=10,
            contact_hertz=120.0,
            contact_warmstart=True,
            enable_sleeping=True,
            sleep_motion_threshold=0.0002,
            sleep_quiet_time=0.15,
        )
        obs = solver.observables({SolverSteel.ObservableKind.BODY_AWAKE})
        a, z = m.state(), m.state()
        for frame in range(40):
            pipe.collide(a, contacts)
            solver.step(a, z, None, contacts, 1.0 / 120, observables=obs)
            if frame == 16:
                np.testing.assert_array_equal(obs.body_awake.numpy(), True)
            a, z = z, a
        np.testing.assert_array_equal(obs.body_awake.numpy(), False)
        np.testing.assert_allclose(a.body_q.numpy()[:, 2], [0.1, 0.3, 0.5, 0.7], atol=0.002)


class TestSteelSubsteps(unittest.TestCase):
    @unittest.skipUnless(
        wp.get_cuda_device_count()
        and wp.is_conditional_graph_supported()
        and hasattr(wp.utils, "array_scan_temp_storage_size"),
        "Requires conditional graphs with scan scratch storage",
    )
    def test_coupled_history_replay(self):
        """The row-reuse branch must save the incoming patch history for coupling restarts."""
        m = split_platforms(0.199)
        m.rigid_contact_max = 32768
        pipe = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=m.rigid_contact_max)
        contacts = pipe.contacts()
        a, z = m.state(), m.state()
        pipe.collide(a, contacts)
        # An empty recovery table selects the second captured branch on replay.
        contacts._mesh_recovery_contacts = allocate_mesh_recovery(2, m.device)
        solver = SolverSteel(
            m,
            articulated_contact_response="propagation",
            solve_mode="colored",
            propagation_color_order="compact",
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            propagation_constraint_max=131072,
            propagation_grouped_pairs=True,
            articulation_constraint_max=32,
            propagation_cached_response=False,
            substeps=2,
            iterations=2,
            friction_anchor_beta=0.04,
        )
        solver.coupling_notify_iteration_restarts(True)
        with wp.ScopedCapture(device=m.device) as capture:
            solver.coupling_notify_input_state_update(a, newton.StateFlags.BODY_Q)
            solver.step(a, z, None, contacts, 1.0 / 240)
        patches = solver._friction_patches
        patches.previous_q.assign(a.body_q)
        saved_q = patches._history_snapshot[1]
        saved_q.zero_()
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(saved_q.numpy(), a.body_q.numpy())

    def test_substep_patch_history(self):
        """Reordering two independent contacts must not exchange their friction impulses."""
        for device in ("cpu", "cuda:0") if wp.get_cuda_device_count() else ("cpu",):
            with self.subTest(device=device):
                builder = newton.ModelBuilder()
                builder.add_ground_plane()
                for x in (0.0, 1.0):
                    pose = wp.transform(wp.vec3(x, 0.0, 0.1), wp.quat_identity())
                    builder.add_shape_sphere(builder.add_body(xform=pose), radius=0.1)
                m = builder.finalize(device=device)
                pipe = newton.CollisionPipeline(m, contact_matching="latest")
                contacts = pipe.contacts()
                solver = SolverSteel(
                    m,
                    articulated_contact_response="propagation",
                    contact_warmstart=True,
                    substeps=3,
                    iterations=1,
                    relaxation=0.5,
                )
                a, z = m.state(), m.state()
                forces = a.body_f.numpy()
                forces[0, 0] = m.body_mass.numpy()[0]
                a.body_f.assign(forces)
                pipe.collide(a, contacts)
                # Surface travel accrues over the full sample even when the rows are reused.
                contacts.rigid_contact_surface_velocity = wp.full(
                    contacts.rigid_contact_max, wp.vec3(0.0, 0.001, 0.0), device=device
                )
                solver.step(a, z, None, contacts, 0.01)
                travel = solver._friction_patches.previous.displacement.numpy()[:2, 1]
                np.testing.assert_allclose(np.abs(travel), 1.0e-5, rtol=1.0e-6)
                contacts.rigid_contact_surface_velocity = None
                pipe.collide(z, contacts)
                self.assertEqual(contacts.rigid_contact_count.numpy()[0], 2)
                # Force the reverse of the first sample even if collision order varies.
                order = np.argsort(contacts.rigid_contact_match_index.numpy()[:2])[::-1]
                for name in ("shape0", "shape1", "point0", "point1", "normal", "margin0", "margin1", "match_index"):
                    array = getattr(contacts, "rigid_contact_" + name)
                    data = array.numpy()
                    data[:2] = data[order]
                    array.assign(data)
                solver.step(z, a, None, contacts, 0.01)
                self.assertGreater(abs(a.body_qd.numpy()[0, 0]), 0.0)
                self.assertEqual(a.body_qd.numpy()[1, 0], 0.0)
                np.testing.assert_array_equal(solver._friction_patches.previous_q.numpy(), z.body_q.numpy())

    def test_substep_patch_layout(self):
        """Reuse the normal links and divided friction budget of a four-point patch."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = builder.finalize(device=device)
                a, z = m.state(), m.state()
                pipe = newton.CollisionPipeline(m)
                contacts = pipe.contacts()
                pipe.collide(a, contacts)
                layouts = []
                for steps in (1, 4):
                    solver = SolverSteel(m, articulated_contact_response="propagation", substeps=steps)
                    solver.step(a, z, None, contacts, steps / 480)
                    count = int(solver._propagation_constraint_count.numpy()[0])
                    self.assertGreater(count, 4)
                    layouts.append(
                        (
                            solver._propagation_row_parent.numpy()[0, :count],
                            solver._propagation_row_mu.numpy()[0, :count],
                        )
                    )
                np.testing.assert_array_equal(layouts[0], layouts[1])
                self.assertEqual([route for route, *_ in solver._patch_row_arrays()], [2])

    def test_substeps(self):
        """Prepared rows must follow separation and each substep must see the input forces."""
        for device in ("cpu", "cuda:0") if wp.get_cuda_device_count() else ("cpu",):
            with self.subTest(device=device):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                builder.add_ground_plane()
                for i in range(64):
                    pose = wp.transform(wp.vec3(float(i), 0.0, 0.099), wp.quat_identity())
                    builder.add_shape_sphere(builder.add_body(xform=pose), radius=0.1)
                m = builder.finalize(device=device)
                pipe = newton.CollisionPipeline(m, broad_phase="tree", contact_matching="latest")
                contacts = pipe.contacts()
                a, z = m.state(), m.state()
                forces = a.body_f.numpy()
                forces[0, 2] = 10.0 * m.body_mass.numpy()[0]
                a.body_f.assign(forces)
                options = {
                    "articulated_contact_response": "propagation",
                    "contact_hertz": 80.0,
                    "contact_warmstart": True,
                    "friction_anchor_beta": 0.0,
                    "iterations": 4,
                }
                solver = SolverSteel(m, substeps=4, **options)
                pipe.collide(a, contacts)
                with patch.object(solver, "_propagation_clear_rows", wraps=solver._propagation_clear_rows) as prepare:
                    solver.step(a, z, None, contacts, 0.01)
                    prepare.assert_called_once()
                with self.assertRaisesRegex(ValueError, "distinct"):
                    solver.step(a, a, None, contacts, 0.01)
                ref = SolverSteel(m, **options)
                x, y = m.state(), m.state()
                for _ in range(4):
                    x.body_f.assign(forces)
                    ref.step(x, y, None, contacts, 0.0025)
                    x, y = y, x
                np.testing.assert_allclose(z.body_q.numpy(), x.body_q.numpy(), atol=2e-6)
                np.testing.assert_allclose(z.body_qd.numpy(), x.body_qd.numpy(), atol=2e-5)
                np.testing.assert_array_equal(z.body_f.numpy(), 0.0)
                np.testing.assert_array_equal(a.body_f.numpy(), forces)
                cached = SolverSteel(m, substeps=4, update_mass_matrix_interval=4, **options)
                with patch.object(cached, "_stage1_crba", wraps=cached._stage1_crba) as assemble:
                    cached.step(a, z, None, contacts, 0.01)
                    assemble.assert_called_once()
                np.testing.assert_allclose(z.body_q.numpy(), x.body_q.numpy(), atol=2e-6)
                np.testing.assert_allclose(z.body_qd.numpy(), x.body_qd.numpy(), atol=2e-5)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_compact_velocity_limits(self):
        """Match signed rows on an asymmetric box with a rotated parent anchor."""

        def run(count, schedule, fraction):
            b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            SolverSteel.register_custom_attributes(b)
            for i in range(count):
                pose = wp.transform(wp.vec3(float(i), 0.0, 0.24 + i), wp.quat_identity())
                body = b.add_link(
                    xform=pose,
                    custom_attributes={
                        "steel:rigid_body_max_linear_velocity": 0.5,
                        "steel:rigid_body_max_angular_velocity": 0.7,
                    },
                )
                b.add_shape_box(body, hx=0.1, hy=0.15, hz=0.25)
                anchor = wp.transform(wp.vec3(float(i), 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.6))
                b.add_articulation([b.add_joint_free(child=body, parent_xform=anchor)])
            b.add_ground_plane()
            m = b.finalize(device="cuda:0")
            m.joint_qd.assign(np.tile(np.array([4.0, -1.0, -0.2, 1.0, -2.0, 3.0], dtype=np.float32), count))
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                solve_mode="colored",
                free_body_constraint_max=32,
                articulation_constraint_max=32,
                propagation_constraint_max=512,
                iterations=4,
                velocity_iterations=2,
                row_schedule=schedule,
                velocity_limit_activation_fraction=fraction,
            )
            a, z = m.state(), m.state()
            newton.eval_fk(m, a.joint_q, a.joint_qd, a)
            pipeline = newton.CollisionPipeline(m)
            contacts = pipeline.contacts()
            pipeline.collide(a, contacts)
            self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 4)
            solver.step(a, z, None, contacts, 0.001)
            with wp.ScopedCapture(device=m.device) as capture:
                solver.step(a, z, None, contacts, 0.001)
            wp.capture_launch(capture.graph)
            solver.check_constraint_capacity()
            if count >= 64:
                self.assertLess(solver._max_world_dofs, 6)
            return z.body_qd.numpy()

        for schedule, fraction in (("interleaved", 0.0), ("contact_then_internal", 0.5)):
            reference = run(2, schedule, fraction)
            expected = np.repeat(reference, [1, 63], axis=0)
            np.testing.assert_allclose(run(64, schedule, fraction), expected, atol=5e-5)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_compact_propagation(self):
        """Keep a driven hinge's dense response independent of the free population."""
        b = newton.ModelBuilder()
        link = b.add_link()
        b.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        b.add_articulation([b.add_joint_revolute(-1, link, target_ke=50.0, target_kd=2.0)])
        for i in range(64):
            b.add_shape_sphere(
                b.add_body(xform=wp.transform(wp.vec3(i + 1.0, 0.0, 1.0), wp.quat_identity())), radius=0.1
            )
        m = b.finalize(device="cuda:0")
        solver = SolverSteel(
            m, solve_mode="colored", articulated_contact_response="propagation", articulation_constraint_max=32
        )
        self.assertEqual(solver._max_world_dofs, 1)
        self.assertEqual(solver._propagation_body_response.ptr, solver._mf_body_Hinv.ptr)
        self.assertEqual(solver._propagation_tree_Ia.ptr, solver._propagation_body_response.ptr)
        self.assertIsNone(getattr(solver, "_propagation_tree_pA", None))
        self.assertNotEqual(solver._propagation_body_response_split.ptr, solver._propagation_body_response.ptr)
        a, z = m.state(), m.state()
        solver.step(a, z, None, None, 0.01)
        np.testing.assert_allclose(z.body_qd.numpy()[1:, 2], -0.0981, atol=1e-5)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_compact_limit_sweeps(self):
        """Each world's tree ranges follow the current rows across replays."""
        scene = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(128):
            body = scene.add_link()
            scene.add_shape_sphere(body, radius=0.1)
            scene.add_articulation(
                [scene.add_joint_prismatic(-1, body, axis=newton.Axis.X, limit_lower=-0.1, limit_upper=0.1)]
            )
        for _ in range(64):
            scene.add_shape_sphere(scene.add_body(), radius=0.1)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.replicate(scene, 2)
        m = builder.finalize(device="cuda:0")
        solver = SolverSteel(
            m,
            solve_mode="colored",
            articulated_contact_response="propagation",
            articulation_constraint_max=128,
            enable_joint_limits=True,
            joint_limit_activation_gap=0.01,
            cfm=0.0,
        )
        self.assertIsNotNone(solver._limit_ends)
        # A limit touches one tree even when all trees occupy the same world.
        self.assertEqual(solver._Y_world.shape, (2, 128, 1))
        self.assertEqual(solver._Y_by_size[1].size, 1)
        a, z = m.state(), m.state()
        q = a.joint_q.numpy()
        qd = a.joint_qd.numpy()
        rows = np.flatnonzero(m.joint_type.numpy() == int(newton.JointType.PRISMATIC))
        pos = m.joint_q_start.numpy()[rows]
        vel = m.joint_qd_start.numpy()[rows]
        solver.step(a, z, None, None, 0.01)
        with wp.ScopedCapture() as cap:
            solver.step(a, z, None, None, 0.01)
        for shift in (0, 1, 2):
            sign = (np.arange(len(rows)) + shift) % 3 - 1
            q[pos] = 0.1 * sign
            qd[vel] = np.where(sign == 0, 0.25, sign)
            a.joint_q.assign(q)
            a.joint_qd.assign(qd)
            wp.capture_launch(cap.graph)
            solver.check_constraint_capacity()
            np.testing.assert_allclose(z.joint_qd.numpy()[vel], np.where(sign == 0, 0.25, 0.0), atol=2e-5)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_coupled_limit_response(self):
        """An active stop redistributes motion along a coupled chain."""
        for width in (2, 4, 32, 64):
            with self.subTest(width=width):
                self._check_coupled_limits(width)

    def _check_coupled_limits(self, width):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        trees = 128 // width
        for _ in range(trees):
            parent = -1
            joints = []
            for _ in range(width):
                child = b.add_link()
                b.add_shape_sphere(child, radius=0.1)
                joints.append(
                    b.add_joint_prismatic(parent, child, axis=newton.Axis.X, limit_lower=-0.1, limit_upper=0.1)
                )
                parent = child
            b.add_articulation(joints)
        for _ in range(64):
            b.add_shape_sphere(b.add_body(), radius=0.1)
        m = b.finalize(device="cuda:0")
        a, z = m.state(), m.state()
        q, qd = a.joint_q.numpy(), a.joint_qd.numpy()
        q[:128:width] = 0.1
        qd[:128:width] = 1.0
        if width == 4:
            # The first impulse drives the initially stationary second joint
            # into its stop. The same sweep must pass that motion to joint 3.
            q[1:128:width] = 0.1
        if width >= 32:
            # The second stop lands in a later ballot when building the limit rows.
            q[width // 2 : 128 : width] = -0.1
            qd[width // 2 : 128 : width] = -1.0
        a.joint_q.assign(q)
        a.joint_qd.assign(qd)
        results = []
        for propagate in (False, True):
            solver = SolverSteel(
                m,
                solve_mode="colored",
                articulated_contact_response="propagation",
                propagation_same_articulation_rows=propagate,
                articulation_constraint_max=256,
                iterations=1,
                enable_joint_limits=True,
                joint_limit_activation_gap=float("inf") if width == 64 else 0.01,
                contact_warmstart=True,
                cfm=0.0,
            )
            self.assertEqual(solver._Y_world.shape[2], width if propagate else 128)
            if propagate:
                self.assertEqual(len(solver._articulation_world_index.elements), trees)
                if width == 32:
                    self.assertIsNotNone(solver._split_angular_inertia)
                    self.assertIn(width, solver._predict_groups)
                    self.assertFalse(solver._separate_limit_sizes)
            solver.step(a, z, None, None, 0.01)
            results.append(z.joint_qd.numpy()[:128].copy())
        np.testing.assert_allclose(results[1], results[0], atol=2e-5)
        if width == 4:
            # The second stop equalizes the first two links' speeds.
            np.testing.assert_allclose(results[1].reshape(-1, 4), np.tile([0.5, 0.0, 0.5, 0.0], (trees, 1)), atol=2e-5)
        else:
            np.testing.assert_allclose(results[1][1::width], 1.0, atol=2e-5)

    def test_temporal_rigid_tree_classification(self):
        """Move a free root's fixed links with it only when they hang from the root."""
        for detached in (False, True):
            with self.subTest(detached=detached):
                b = newton.ModelBuilder()
                root = b.add_link(mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
                # A massless link without a joint of its own does not ride on the root.
                hub = b.add_link()
                tip = b.add_link(mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
                b.add_articulation([b.add_joint_free(root), b.add_joint_fixed(hub if detached else root, tip)])
                solver = SolverSteel(
                    b.finalize(device="cpu"),
                    articulated_contact_response="propagation",
                    propagation_same_articulation_rows=True,
                    temporal_iterations=True,
                    contact_hertz=20.0,
                )
                expected = [] if detached else [root, tip]
                np.testing.assert_array_equal(solver._temporal_load_bodies.numpy(), expected)

    def test_temporal_iterations(self):
        """Compare a spring and free fall to four implicit steps and check the net impulse."""
        b = newton.ModelBuilder()
        b.add_ground_plane()
        for x, height in enumerate((0.099, 1.0)):
            body = b.add_body(xform=wp.transform(wp.vec3(float(x), 0.0, height), wp.quat_identity()))
            b.add_shape_sphere(body, radius=0.1)
        # A rigid assembly with a rotated root anchor must follow the same
        # trajectory, including when the contact acts on the fixed child.
        anchor = wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.7))
        for x, height in enumerate((0.099, 1.0), start=2):
            pose = wp.transform(wp.vec3(float(x), 0.0, height), wp.quat_identity())
            root = b.add_link(xform=pose, mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
            tip = b.add_link(xform=pose)
            b.add_shape_sphere(tip, radius=0.1)
            b.add_articulation([b.add_joint_free(root, parent_xform=anchor), b.add_joint_fixed(root, tip)])
        dt = 1 / 120
        count = 4
        h = dt / count
        omega = 2 * np.pi * 20
        gap, speed = -0.001, 0.0
        for _ in range(count):
            speed = (speed - h * (9.81 + omega**2 * gap)) / (1 + h * omega) ** 2
            gap += speed * h
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                a, z = m.state(), m.state()
                newton.eval_fk(m, m.joint_q, m.joint_qd, a)
                pipe = newton.CollisionPipeline(m, contact_matching="sticky")
                contacts = pipe.contacts()
                pipe.collide(a, contacts)
                solver = SolverSteel(
                    m,
                    articulated_contact_response="propagation",
                    solve_mode="colored" if device.is_cuda else "serial",
                    temporal_iterations=True,
                    propagation_same_articulation_rows=True,
                    contact_hertz=20.0,
                    iterations=count,
                    cfm=0.0,
                )
                obs = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
                solver.step(a, z, None, contacts, dt, observables=obs)
                pairs = [0, 1, 0, 0, 1, 1]
                np.testing.assert_allclose(z.body_qd.numpy()[:, 2], np.array([speed, -9.81 * dt])[pairs], atol=2e-6)
                free_height = 1.0 - 9.81 * h**2 * count * (count + 1) / 2
                np.testing.assert_allclose(z.body_q.numpy()[:, 2], np.array([0.1 + gap, free_height])[pairs], atol=1e-7)
                # The two supported spheres have different masses and may appear in either order.
                force = np.sort(np.abs(obs.contact_f.numpy()[:2, 2]))
                mass = m.body_mass.numpy()
                expected = np.sort([mass[0], mass[2] + mass[3]]) * (speed / dt + 9.81)
                np.testing.assert_allclose(force, expected, atol=0.001)

    def test_temporal_impact(self):
        """A speculative contact bounces only on the sweep that reaches the plane."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = b.ShapeConfig(restitution=0.5, gap=0.01)
        b.add_ground_plane(cfg=cfg)
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.105), wp.quat_identity()))
        b.add_shape_sphere(body, radius=0.1, cfg=cfg)
        dt = 1 / 120
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                a, z = m.state(), m.state()
                a.joint_qd.assign([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
                newton.eval_fk(m, a.joint_q, a.joint_qd, a)
                pipe = newton.CollisionPipeline(m, contact_matching="sticky")
                contacts = pipe.contacts()
                pipe.collide(a, contacts)
                self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
                solver = SolverSteel(
                    m,
                    articulated_contact_response="propagation",
                    solve_mode="colored" if device.is_cuda else "serial",
                    temporal_iterations=True,
                    contact_hertz=20.0,
                    iterations=4,
                    velocity_iterations=1,
                    contact_warmstart=True,
                    cfm=0.0,
                )
                obs = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
                solver.step(a, z, None, contacts, dt, observables=obs)
                self.assertAlmostEqual(abs(obs.contact_f.numpy()[0, 2]) * dt / m.body_mass.numpy()[0], 1.5, delta=2e-6)
                self.assertAlmostEqual(z.body_qd.numpy()[0, 2], 0.5, delta=2e-6)
                self.assertAlmostEqual(z.body_q.numpy()[0, 2], 0.105 - dt / 4, delta=1e-6)

                # Both loads reach the plane on sweep two. The full predictor would bounce
                # early at 240 m/s², and the preceding speed would bounce late at 80 m/s².
                for acceleration in (240.0, 80.0):
                    with self.subTest(acceleration=acceleration):
                        load = a.body_f.numpy().copy()
                        load[body, 2] = -acceleration * m.body_mass.numpy()[body]
                        a.body_f.assign(load)
                        solver.reset(a)
                        solver.step(a, z, None, contacts, dt)
                        dv = acceleration * dt / 4
                        self.assertAlmostEqual(z.body_qd.numpy()[body, 2], 0.5 - 2 * dv, delta=2e-6)
                        self.assertAlmostEqual(z.body_q.numpy()[body, 2], 0.105 + (0.5 - 4 * dv) * dt / 4, delta=1e-6)

    def test_substep_contact_gates(self):
        """Admit a reported sphere as it approaches the plane between collision samples."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.add_ground_plane()
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.125), wp.quat_identity()))
        b.add_shape_sphere(body, radius=0.1, cfg=b.ShapeConfig(gap=0.04))
        m = b.finalize(device="cpu")
        a, z = m.state(), m.state()
        a.joint_qd.assign([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        pipe = newton.CollisionPipeline(m)
        contacts = pipe.contacts()
        pipe.collide(a, contacts)
        self.assertEqual(contacts.rigid_contact_count.numpy()[0], 1)
        for gate in ("contact_gap_gate", "contact_friction_gap_max"):
            with self.subTest(gate=gate):
                solver = SolverSteel(m, articulated_contact_response="propagation", substeps=4, **{gate: 0.012})
                solver.step(a, z, None, contacts, 0.04)
                self.assertGreaterEqual(z.body_q.numpy()[0, 2], 0.09999)
                self.assertEqual(solver._propagation_constraint_count.numpy()[0], 3)

    def test_frequency_response(self):
        """Match the unsplit frequency law across different masses and timesteps."""
        b = newton.ModelBuilder()
        b.add_ground_plane()
        for x, density in enumerate((100.0, 10000.0)):
            body = b.add_body(xform=wp.transform(wp.vec3(float(x), 0.0, 0.099), wp.quat_identity()))
            b.add_shape_sphere(body, radius=0.1, cfg=b.ShapeConfig(density=density))
        m = b.finalize(device="cpu")
        a, z = m.state(), m.state()
        pipe = newton.CollisionPipeline(m)
        contacts = pipe.contacts()
        pipe.collide(a, contacts)
        for ratio in (-0.1, np.inf, np.nan, 1e308):
            with self.assertRaisesRegex(ValueError, "contact_damping_ratio"):
                SolverSteel(m, contact_hertz=20.0, contact_damping_ratio=ratio)
        with self.assertRaisesRegex(ValueError, "contact_hertz"):
            SolverSteel(m, contact_damping_ratio=0.5)
        for response in ("immediate", "propagation"):
            for ratio in (0.0, 0.5, 1.0, 2.0):
                options = {} if ratio == 1.0 else {"contact_damping_ratio": ratio}
                solver = SolverSteel(m, contact_hertz=20.0, articulated_contact_response=response, cfm=0.0, **options)
                for dt in (1 / 120, 1 / 240):
                    solver.step(a, z, None, contacts, dt)
                    omega = 2 * np.pi * 20
                    expected = dt * (omega**2 * 0.001 - 9.81) / (1 + 2 * ratio * omega * dt + (omega * dt) ** 2)
                    np.testing.assert_allclose(z.body_qd.numpy()[:, 2], expected, atol=2e-6)

        # For a single biased sweep without relaxation the stability bound
        # reduces to omega * dt <= 1, independent of the damping ratio.
        dt = 1 / 120
        solver = SolverSteel(m, contact_hertz=1000.0, contact_damping_ratio=2.0, iterations=1, cfm=0.0)
        solver.step(a, z, None, contacts, dt)
        expected = (0.001 / dt - 9.81 * dt) / 6
        np.testing.assert_allclose(z.body_qd.numpy()[:, 2], expected, atol=2e-6)

        # A final velocity pass does not relax the intermediate temporal sweeps.
        heights = []
        for relax in (0, 1):
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                contact_hertz=1000.0,
                temporal_iterations=True,
                iterations=4,
                velocity_iterations=relax,
                cfm=0.0,
            )
            solver.step(a, z, None, contacts, dt)
            heights.append(z.body_q.numpy()[:, 2].copy())
        np.testing.assert_array_equal(*heights)

        # Twelve substeps still share one contact sample. Frequencies above
        # twice the sample rate should give the same motion as the cap.
        velocities = []
        for hertz in (240.0, 1000.0):
            solver = SolverSteel(m, contact_hertz=hertz, substeps=12, cfm=0.0)
            solver.step(a, z, None, contacts, dt)
            velocities.append(z.body_qd.numpy().copy())
        np.testing.assert_allclose(*velocities, atol=1e-6)


class TestSteelLocalD6(unittest.TestCase):
    def test_local_joint(self):
        """Transfer a load through a standalone D6 hinge without changing free-body ownership."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a = b.add_body()
        c = b.add_body()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        b.add_joint_d6(a, c, angular_axes=[b.JointDofConfig(axis=(0.0, 0.0, 1.0))])
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
        state, out = m.state(), m.state()
        forces = np.zeros((2, 6), np.float32)
        forces[1, 0] = float(m.body_mass.numpy()[1])
        forces[1, 5] = 0.01
        state.body_f.assign(forces)
        solver.step(state, out, None, None, 0.01)
        velocities = out.body_qd.numpy()
        np.testing.assert_allclose(velocities[:, 0], 0.005, atol=1e-6)
        self.assertGreater(velocities[1, 5], 0.0)
        self.assertAlmostEqual(velocities[0, 5], 0.0)

        # The cross product vanishes at a half turn about a locked axis.
        state = m.state()
        q = state.joint_q.numpy().copy()
        q[10:14] = (1.0, 0.0, 0.0, 0.0)
        state.joint_q.assign(q)
        solver.step(state, out, None, None, 0.01)
        z = wp.vec3(0.0, 0.0, 1.0)
        poses = out.body_q.numpy()
        axes = [wp.quat_rotate(wp.quat(*poses[i, 3:]), z) for i in (a, c)]
        self.assertGreater(wp.dot(*axes), -0.999)
        # Two unit angular Jacobians give a combined row norm of sqrt(2).
        angular = out.body_qd.numpy()[:, 3:]
        self.assertLessEqual(np.linalg.norm(angular[c] - angular[a]), 0.5 * np.sqrt(2.0) * 0.2 / 0.01)

        for field in ("joint_target_q", "joint_target_qd", "joint_f"):
            control = m.control()
            setattr(control, field, None)
            with self.assertRaisesRegex(ValueError, field):
                solver.step(state, out, control, None, 0.01)

    def test_local_joint_spring(self):
        """Apply a standalone hinge's passive spring without a warning, and take a new rest pose on notify."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a, c = b.add_body(), b.add_body()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        joint = b.add_joint_d6(a, c, angular_axes=[b.JointDofConfig(axis=(0.0, 0.0, 1.0))])
        m = b.finalize(device="cpu")
        dof, coord = int(m.joint_qd_start.numpy()[joint]), int(m.joint_q_start.numpy()[joint])
        stiffness, rest = m.joint_stiffness.numpy(), m.joint_rest_q.numpy()
        stiffness[dof], rest[coord] = 10.0, 0.5
        m.joint_stiffness.assign(stiffness)
        m.joint_rest_q.assign(rest)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")

        def spin():
            state, out = m.state(), m.state()
            solver.step(state, out, None, None, 0.01)
            qd = out.body_qd.numpy()
            return float(qd[c, 5] - qd[a, 5])

        self.assertGreater(spin(), 0.1)
        # Like tree springs, local rows read the solver's copy, which a notify refreshes.
        rest[coord] = -0.5
        m.joint_rest_q.assign(rest)
        self.assertGreater(spin(), 0.1)
        solver.notify_model_changed(newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
        self.assertLess(spin(), -0.1)

    def test_local_joint_rejects_static_endpoints(self):
        """Fixed and kinematic links have no response, so local joints cannot attach to them."""
        options = {"articulated_contact_response": "propagation", "local_d6": "ordered"}
        for kind in ("fixed", "kinematic"):
            with self.subTest(kind=kind):
                b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                if kind == "fixed":
                    parent = b.add_link()
                    b.add_articulation([b.add_joint_fixed(-1, parent)])
                else:
                    parent = b.add_body(is_kinematic=True)
                child = b.add_body()
                b.add_joint_d6(parent, child)
                with self.assertRaisesRegex(ValueError, "dynamic endpoints"):
                    SolverSteel(b.finalize(device="cpu"), **options)

        # A retarget onto a kinematic free body detaches the joint instead.
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a, c = b.add_body(), b.add_body()
        carrier = b.add_body(is_kinematic=True)
        joint = b.add_joint_d6(a, c)
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, **options)
        state = m.state()
        endpoints = wp.array([(a, carrier)] * m.joint_count, dtype=wp.vec2i, device=m.device)
        self.assertFalse(solver.set_local_joint_endpoints(state, endpoints).numpy()[joint])
        endpoints = wp.array([(a, c)] * m.joint_count, dtype=wp.vec2i, device=m.device)
        self.assertTrue(solver.set_local_joint_endpoints(state, endpoints).numpy()[joint])

    def test_local_joint_islands(self):
        """Joints sharing a link see prior impulses even when the tree walk is deferred."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        # A closure on a separate floating tree can share the hub's first
        # propagation pass. Its load must not be deferred past the sweep.
        base, mid, tip = b.add_link(), b.add_link(), b.add_link()
        for link in (base, mid, tip):
            b.add_shape_sphere(link, radius=0.1)
        b.add_articulation(
            [
                b.add_joint_free(base),
                b.add_joint_revolute(base, mid, axis="X"),
                b.add_joint_revolute(mid, tip, axis="Z"),
            ]
        )
        hub = b.add_link()
        b.add_shape_sphere(hub, radius=0.1)
        b.add_articulation([b.add_joint_revolute(-1, hub, axis=(0.0, 0.0, 1.0))])
        loads = [b.add_body() for _ in range(4)]
        for body in loads:
            b.add_shape_sphere(body, radius=0.1)
        b.add_joint_d6(base, tip)
        for body in loads:
            b.add_joint_d6(hub, body)
        for device in wp.get_devices():
            with self.subTest(device=device):
                model = b.finalize(device=device)
                state, out = model.state(), model.state()
                force = np.zeros((model.body_count, 6), np.float32)
                force[tip, 5] = 0.02
                force[loads[1], 5] = 0.1
                state.body_f.assign(force)
                results = []
                for mode in ("ordered", "islands"):
                    solver = SolverSteel(model, articulated_contact_response="propagation", local_d6=mode, iterations=2)
                    solver.step(state, out, None, None, 0.01)
                    results.append(out.body_qd.numpy().copy())
                    schedule = solver._local_joints.schedule
                    self.assertEqual(len(schedule), 4 if mode == "ordered" else 3)
                    if mode == "islands" and device.is_cuda:
                        self.assertFalse(schedule[0][2])
                        self.assertEqual(len(schedule[1][2][-1]), 2)
                self.assertGreater(results[0][loads[-1], 5], 0.0)
                np.testing.assert_allclose(*results, atol=1.0e-6)

                # Rebuild runs when two attachments exchange their load.
                pairs = np.column_stack((model.joint_parent.numpy(), model.joint_child.numpy()))
                pairs[[-1, -2], 1] = pairs[[-2, -1], 1]
                accepted = solver.set_local_joint_endpoints(state, wp.array(pairs, dtype=wp.vec2i, device=device))
                self.assertTrue(accepted.numpy()[-4:].all())
                solver.step(state, out, None, None, 0.01)
                expected = results[-1].copy()
                expected[[-1, -2]] = expected[[-2, -1]]
                np.testing.assert_allclose(out.body_qd.numpy(), expected, atol=1.0e-6)

    def test_local_joint_parent_wrench(self):
        """An off-center standalone reaction is external to both owning FREE joints."""

        def check(device):
            b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            a = b.add_body()
            c = b.add_body(xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()))
            for body in (a, c):
                b.add_shape_sphere(body, radius=0.1)
            joint = b.add_joint_d6(
                a,
                c,
                parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
                angular_axes=[b.JointDofConfig(axis=(0.0, 0.0, 1.0), target_ke=2.0, effort_limit=0.1)],
            )
            m = b.finalize(device=device)
            solver = SolverSteel(
                m, articulated_contact_response="propagation", local_d6="ordered", velocity_iterations=2
            )
            state, out, control = m.state(), m.state(), m.control()
            newton.eval_fk(m, state.joint_q, state.joint_qd, state)
            forces = np.zeros((2, 6), np.float32)
            forces[1, 1] = 10.0
            state.body_f.assign(forces)
            target = control.joint_target_q.numpy().copy()
            target[-1] = 1.0
            control.joint_target_q.assign(target)
            obs = solver.observables({SolverSteel.ObservableKind.BODY_PARENT_F})

            def step():
                solver.step(state, out, control, None, 0.01, observables=obs)

            step()
            if m.device.is_cuda:
                with wp.ScopedCapture(device=m.device) as capture:
                    step()
            for enabled in (True, False, True):
                flags = m.joint_enabled.numpy().copy()
                flags[joint] = enabled
                m.joint_enabled.assign(flags)
                if m.device.is_cuda:
                    wp.capture_launch(capture.graph)
                else:
                    step()
                np.testing.assert_allclose(obs.body_parent_f.numpy(), 0.0, atol=2.0e-5)
                if enabled:
                    self.assertGreater(abs(out.body_qd.numpy()[a, 5]), 0.01)
                else:
                    np.testing.assert_allclose(out.body_qd.numpy()[a], 0.0, atol=1.0e-7)

        for device in ["cpu", "cuda:0"] if wp.get_cuda_device_count() else ["cpu"]:
            with self.subTest(device=device):
                check(device)

    def test_local_weld_support_load(self):
        """The tree's support carries the offset load of an attached payload."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        link = b.add_link()
        b.add_shape_sphere(link, radius=0.1)
        b.add_articulation([b.add_joint_revolute(-1, link, axis=(0.0, 0.0, 1.0))])
        offset = wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity())
        payload = b.add_body(xform=offset)
        b.add_shape_sphere(payload, radius=0.1)
        b.add_joint_d6(link, payload, parent_xform=offset)
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
        state = m.state()
        newton.eval_fk(m, state.joint_q, state.joint_qd, state)
        forces = np.zeros((2, 6), np.float32)
        forces[payload, 2] = -10.0
        state.body_f.assign(forces)
        obs = solver.observables({SolverSteel.ObservableKind.BODY_PARENT_F})
        solver.step(state, m.state(), None, None, 0.01, observables=obs)
        np.testing.assert_allclose(obs.body_parent_f.numpy()[link], [0, 0, 10, 0, -3, 0], atol=2.0e-5)
        np.testing.assert_allclose(obs.body_parent_f.numpy()[payload], 0.0, atol=2.0e-5)

    def test_loaded_island_welds(self):
        """Heavy welds on different links of one tree split its mass in the island batch and track ordered solves."""
        m, _ = _loaded_welds()

        def run(mode):
            solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=mode, substeps=4, iterations=8)
            a, z = m.state(), m.state()
            newton.eval_fk(m, m.joint_q, m.joint_qd, a)
            for _ in range(20):
                solver.step(a, z, None, None, 1.0 / 60.0)
                a, z = z, a
            return solver._local_joints.split, a.body_q.numpy()

        split, islands = run("islands")
        # Five welds after the first color share the tree through five links.
        np.testing.assert_array_equal(split.numpy().max(axis=0), [5.0, 1.0])
        np.testing.assert_allclose(islands, run("ordered")[1], atol=0.03)

    def test_retargeted_island_welds(self):
        """Welds moved between links of one tree split its mass like welds authored there."""

        def run(on_first_link, edits=()):
            m, targets = _loaded_welds(on_first_link)
            solver = SolverSteel(
                m, articulated_contact_response="propagation", local_d6="islands", substeps=4, iterations=8
            )
            a, z = m.state(), m.state()
            newton.eval_fk(m, m.joint_q, m.joint_qd, a)
            for edit in edits:
                endpoints = np.stack([m.joint_parent.numpy(), m.joint_child.numpy()], axis=1)
                for joint, (link, payload) in targets.items():
                    endpoints[joint] = {"spread": (link, payload), "gather": (targets[min(targets)][0], payload)}.get(
                        edit, (payload, payload)
                    )
                accepted = solver.set_local_joint_endpoints(a, wp.array(endpoints, dtype=wp.vec2i, device="cpu"))
                self.assertEqual(int(accepted.numpy().sum()), 0 if edit == "detach" else 6)
            split = solver._local_joints.split.numpy().max(axis=0)
            for _ in range(20):
                solver.step(a, z, None, None, 1.0 / 60.0)
                a, z = z, a
            return split, a.body_q.numpy()

        spread_split, spread = run(False)
        gathered_split, gathered = run(True)
        np.testing.assert_array_equal(spread_split, [5.0, 1.0])
        np.testing.assert_array_equal(gathered_split, [1.0, 1.0])
        for on_first_link, edits, split, expected in (
            (True, ("spread",), spread_split, spread),
            (False, ("gather",), gathered_split, gathered),
            (False, ("detach", "spread"), spread_split, spread),
        ):
            with self.subTest(edits=edits):
                result = run(on_first_link, edits)
                np.testing.assert_array_equal(result[0], split)
                self.assertTrue(np.isfinite(result[1]).all())
                np.testing.assert_allclose(result[1], expected, atol=1.0e-4)

    def test_driven_attachment(self):
        """Limit the torque of a driven attachment and release it when disabled."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        link = b.add_link()
        b.add_shape_sphere(link, radius=0.1)
        b.add_articulation([b.add_joint_revolute(-1, link, axis=(0.0, 0.0, 1.0))])
        body = b.add_body()
        b.add_shape_sphere(body, radius=0.1)
        joint = b.add_joint_d6(
            link, body, angular_axes=[b.JointDofConfig(axis=(0.0, 0.0, 1.0), target_ke=10.0, effort_limit=0.01)]
        )
        m = b.finalize(device="cpu")
        s = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
        ctrl = m.control()
        target = ctrl.joint_target_q.numpy().copy()
        target[-1] = 1.0
        ctrl.joint_target_q.assign(target)
        a, z = m.state(), m.state()
        s.step(a, z, ctrl, None, 0.01)
        speed = 0.0001 / m.body_inertia.numpy()[body, 2, 2]
        np.testing.assert_allclose(z.body_qd.numpy()[:, 5], [-speed, speed * (1 - 0.05 * 0.01)], rtol=1e-4)
        enabled = m.joint_enabled.numpy().copy()
        enabled[joint] = False
        m.joint_enabled.assign(enabled)
        s.step(a, z, ctrl, None, 0.01)
        np.testing.assert_allclose(z.body_qd.numpy(), 0.0, atol=1e-7)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_retarget_sleeping(self):
        """Attaching wakes both current endpoints. Detached bodies may sleep again."""
        b = newton.ModelBuilder()
        b.add_ground_plane()
        for i in range(3):
            body = b.add_body(xform=wp.transform(wp.vec3(float(i), 0.0, 0.1), wp.quat_identity()))
            b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        b.add_joint_d6(
            0,
            1,
            parent_xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()),
            enabled=False,
            collision_filter_parent=False,
        )
        m = b.finalize(device="cuda:0")
        solver = SolverSteel(
            m,
            articulated_contact_response="propagation",
            solve_mode="colored",
            local_d6="ordered",
            enable_sleeping=True,
            sleep_quiet_time=0.02,
            friction_anchor_beta=0.0,
        )
        a, z = m.state(), m.state()
        pipe = newton.CollisionPipeline(m, broad_phase="tree", rigid_contact_max=64)
        contacts = pipe.contacts()
        ctrl = m.control()

        def pair():
            for x, y in ((a, z), (z, a)):
                pipe.collide(x, contacts, body_active=body_active)
                solver.step(x, y, ctrl, contacts, 0.005)

        active = wp.ones(m.articulation_count, dtype=bool, device=m.device)
        body_active = solver.set_articulation_activity(a, active)
        pair()
        with wp.ScopedCapture() as capture:
            pair()
        for _ in range(15):
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), 0)
        endpoints = np.zeros((m.joint_count, 2), np.int32)
        endpoints[-1] = [0, 2]
        m.joint_enabled.fill_(True)
        status = solver.set_local_joint_endpoints(a, wp.array(endpoints, dtype=wp.vec2i, device=m.device))
        self.assertTrue(status.numpy()[-1])
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), [1, 0, 1])
        group = m.shape_collision_group.numpy()[-1]
        active.assign(np.array([True, True, False]))
        solver.set_articulation_activity(a, active)
        self.assertTrue(m.joint_enabled.numpy()[-1])
        self.assertFalse(status.numpy()[-1])
        saved = a.body_q.numpy()[2].copy()
        for _ in range(8):
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(a.body_q.numpy()[2], saved)
        self.assertEqual(m.shape_collision_group.numpy()[-1], group)
        self.assertFalse(
            solver.set_local_joint_endpoints(a, wp.array(endpoints, dtype=wp.vec2i, device=m.device)).numpy()[-1]
        )
        active.fill_(True)
        solver.set_articulation_activity(a, active)
        self.assertEqual(m.shape_collision_group.numpy()[-1], group)
        wp.capture_launch(capture.graph)
        self.assertTrue(solver._sleeping.body_awake.numpy()[2])
        for _ in range(20):
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), 0)

    def test_local_warmstart(self):
        """Two sweeps on a hanging weld chain should approach the cold four-sweep error."""

        def run(m, contacts, iterations, decay):
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                local_d6="ordered",
                local_d6_warmstart_decay=decay,
                contact_warmstart=True,
                substeps=4,
                iterations=iterations,
                solve_mode="colored" if m.device.is_cuda else "serial",
            )
            a, z = m.state(), m.state()
            ctrl = m.control()
            solver.step(a, z, ctrl, contacts, 1.0 / 120.0)
            first = z.body_qd.numpy().copy()
            for _ in range(11):
                a, z = z, a
                solver.step(a, z, ctrl, contacts, 1.0 / 120.0)
            drift = np.max(np.abs(z.body_q.numpy()[:, 2]))
            a = m.state()
            mask = wp.ones(m.world_count + 1, dtype=wp.bool, device=m.device)
            solver.reset(a, world_mask=mask)
            solver.step(a, z, ctrl, contacts, 1.0 / 120.0)
            np.testing.assert_allclose(z.body_qd.numpy(), first, atol=1.0e-6)
            return drift

        for device in wp.get_devices():
            with self.subTest(device=device):
                b = newton.ModelBuilder()
                # The first local weld suspends an independent free root from the world.
                b.add_shape_sphere(b.add_body(), radius=0.1)
                with self.assertWarnsRegex(newton.NewtonWarning, "FREE joint parallel"):
                    b.add_joint_d6(-1, 0, collision_filter_parent=False)
                for i in range(1, 8):
                    b.add_shape_sphere(b.add_body(), radius=0.1)
                    b.add_joint_d6(i - 1, i, collision_filter_parent=False)
                m = b.finalize(device=device)
                contacts = newton.CollisionPipeline(m, rigid_contact_max=32, contact_matching="latest").contacts()

                self.assertLess(run(m, contacts, 2, 0.5), 1.2 * run(m, contacts, 4, 0.0))

    def test_retarget(self):
        """Rewire independent welds into a chain. Only the linked bodies should share the applied force."""
        for device in wp.get_devices():
            with self.subTest(device=device):
                self._check_retarget(device)

    def _check_retarget(self, device):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(6):
            b.add_shape_sphere(b.add_body(), radius=0.1)
        for i in (0, 2, 4):
            b.add_joint_d6(i, i + 1, linear_axes=[], angular_axes=[], collision_filter_parent=False)
        m = b.finalize(device=device)
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered", iterations=32)
        state, out = m.state(), m.state()
        f = np.zeros((6, 6), np.float32)
        f[0, 0] = m.body_mass.numpy()[0]
        state.body_f.assign(f)
        pairs = wp.zeros(m.joint_count, dtype=wp.vec2i, device=device)
        control = m.control()
        data = np.zeros((m.joint_count, 2), dtype=np.int32)
        data[-3:] = [[0, 1], [2, 3], [4, 5]]
        pairs.assign(data)

        def step():
            status = solver.set_local_joint_endpoints(state, pairs)
            solver.step(state, out, control, None, 0.01)
            return status

        result = step()
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as graph:
                result = step()
        for chain in (True, False, True):
            data[-3:] = [[0, 1], [2, 3], [1, 2]] if chain else [[0, 1], [2, 3], [4, 5]]
            pairs.assign(data)
            if device.is_cuda:
                wp.capture_launch(graph.graph)
            else:
                result = step()
            np.testing.assert_array_equal(result.numpy()[-3:], True)
            count = 4 if chain else 2
            expected = np.zeros(6)
            expected[:count] = 0.01 / count
            np.testing.assert_allclose(out.body_qd.numpy()[:, 0], expected, atol=2e-6)
        data[-3:] = [[1, 1], [2, 6], [-1, 3]]
        pairs.assign(data)
        result = step()
        np.testing.assert_array_equal(result.numpy()[-3:], False)
        np.testing.assert_allclose(out.body_qd.numpy()[:, 0], [0.01, 0, 0, 0, 0, 0], atol=2e-6)
        np.testing.assert_array_equal(m.joint_enabled.numpy()[-3:], True)
        # A valid request reattaches the rejected joints.
        data[-3:] = [[0, 1], [2, 3], [1, 2]]
        pairs.assign(data)
        np.testing.assert_array_equal(step().numpy()[-3:], True)
        np.testing.assert_allclose(out.body_qd.numpy()[:, 0], [0.0025] * 4 + [0, 0], atol=2e-6)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_local_hinge_fan(self):
        """Keep a light hub and eleven offset loads together through a pendulum swing."""
        b = newton.ModelBuilder()
        frames = [wp.transform(wp.vec3(0.1 * i, 0.0, 0.0), wp.quat_identity()) for i in range(12)]
        for frame in frames:
            b.add_body(xform=frame, mass=0.4, inertia=wp.mat33(np.eye(3) * 0.001))
        axis = b.JointDofConfig(axis=(0.0, 1.0, 0.0))
        # The unowned world hinge constrains the hub's independent free root.
        with self.assertWarnsRegex(newton.NewtonWarning, "FREE joint parallel"):
            b.add_joint_d6(-1, 0, angular_axes=[axis])
        for i, frame in enumerate(frames[1:], 1):
            b.add_joint_d6(0, i, parent_xform=frame, angular_axes=[axis])
        m = b.finalize(device="cuda:0")
        solver = SolverSteel(
            m, local_d6="ordered", articulated_contact_response="propagation", solve_mode="colored", iterations=12
        )
        a, z = m.state(), m.state()
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        control = m.control()

        def pair():
            solver.step(a, z, control, None, 1.0 / 480.0)
            solver.step(z, a, control, None, 1.0 / 480.0)

        pair()
        with wp.ScopedCapture(device=m.device) as capture:
            pair()
        for _ in range(119):
            wp.capture_launch(capture.graph)
        poses = a.body_q.numpy()
        hub = wp.transform(wp.vec3(*poses[0, :3]), wp.quat(*poses[0, 3:]))
        anchors = np.array([wp.transform_point(hub, frame.p) for frame in frames])
        self.assertLess(np.linalg.norm(poses[0, :3]), 0.001)
        self.assertLess(np.max(np.linalg.norm(poses[:, :3] - anchors, axis=1)), 0.01)
        self.assertLess(poses[-1, 2], -0.9)

    def test_local_joint_island_sweeps(self):
        """Compare unequal welded fans with the per-color schedule used after endpoint edits."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(10):
            b.add_shape_sphere(b.add_body(), radius=0.1)
        for root, end in ((0, 4), (4, 10)):
            for child in range(root + 1, end):
                b.add_joint_d6(root, child, collision_filter_parent=False)
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                solver = SolverSteel(m, local_d6="ordered", articulated_contact_response="propagation", iterations=6)
                state, fused, reference = m.state(), m.state(), m.state()
                forces = np.zeros((10, 6), np.float32)
                forces[:, 0] = np.arange(10)
                state.body_f.assign(forces)
                self.assertTrue(solver._local_joints.fused)
                solver.step(state, fused, None, None, 0.01)
                pairs = np.column_stack((m.joint_parent.numpy(), m.joint_child.numpy()))
                solver.set_local_joint_endpoints(state, wp.array(pairs, dtype=wp.vec2i, device=device))
                self.assertIsNone(solver._local_joints.fused)
                solver.step(state, reference, None, None, 0.01)
                np.testing.assert_array_equal(fused.body_qd.numpy(), reference.body_qd.numpy())
                np.testing.assert_array_equal(fused.body_q.numpy(), reference.body_q.numpy())

    def test_retarget_carton(self):
        """Two grippers can exchange articulated payloads and share one under graph replay."""
        for device in wp.get_devices():
            with self.subTest(device=device):
                self._check_retarget_carton(device)

    def _check_retarget_carton(self, device):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(5):
            link = b.add_link()
            b.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
            b.add_articulation([b.add_joint_revolute(-1, link, axis=(0.0, 0.0, 1.0))])
        j = b.add_joint_d6(0, 2, collision_filter_parent=False)
        k = b.add_joint_d6(1, 3, collision_filter_parent=False)
        m = b.finalize(device=device)
        opts = {"local_d6": "ordered", "articulated_contact_response": "propagation"}
        for invalid in ({0: [2]}, {j: [0]}, {j: [-1]}, {k: [m.articulation_count]}):
            with self.assertRaisesRegex(ValueError, "local_d6_child_trees"):
                SolverSteel(m, local_d6_child_trees=invalid, **opts)
        solver = SolverSteel(m, local_d6_child_trees={j: [3], k: [2]}, iterations=16, **opts)
        state, out = m.state(), m.state()
        control = m.control()
        forces = np.zeros((5, 6), np.float32)
        forces[0, 5] = m.body_inertia.numpy()[0, 2, 2]
        state.body_f.assign(forces)
        pairs = np.zeros((m.joint_count, 2), np.int32)
        pairs[[j, k]] = [[0, 2], [1, 3]]
        targets = wp.array(pairs, dtype=wp.vec2i, device=device)

        def step():
            status = solver.set_local_joint_endpoints(state, targets)
            solver.step(state, out, control, None, 0.01)
            return status

        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                status = step()
            # The authored endpoints must still work before the first replay.
            solver.step(state, out, control, None, 0.01)
            self.assertGreater(out.joint_qd.numpy()[2], 0.0)
        for left, right in ((3, 2), (3, 3), (2, 3), (4, 2)):
            pairs[[j, k], 1] = [left, right]
            targets.assign(pairs)
            if device.is_cuda:
                wp.capture_launch(capture.graph)
            else:
                status = step()
            np.testing.assert_array_equal(status.numpy()[[j, k]], [left != 4, True])
            if device.is_cuda and wp.is_conditional_graph_supported():
                # The same graph batches disjoint payloads but preserves color
                # order when both grippers reach into a single articulation.
                self.assertEqual(int(solver._local_joints.conflict.numpy()[0]), int(left == right))
            group = [0] if left == 4 else [0, left, 1] if left == right else [0, left]
            expected = np.zeros(5)
            expected[group] = 0.01 / len(group)
            np.testing.assert_allclose(out.body_qd.numpy()[:, 5], expected, atol=2e-6)

        # Even a reserved destination must be live before accepting its load.
        active = wp.array([True, True, True, False, True], dtype=bool, device=device)
        solver.set_articulation_activity(state, active)
        pairs[j, 1] = 3
        targets.assign(pairs)
        self.assertFalse(solver.set_local_joint_endpoints(state, targets).numpy()[j])

    def test_retarget_gripper(self):
        """Reattach a robot to another product and discard hinge turns when the product is recycled."""
        for device in wp.get_devices():
            with self.subTest(device=device):
                b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                link = b.add_link()
                b.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
                b.add_articulation([b.add_joint_revolute(-1, link, axis=(0.0, 0.0, 1.0))])
                for _ in range(2):
                    b.add_shape_sphere(b.add_body(), radius=0.1)
                j = b.add_joint_d6(
                    link, 1, angular_axes=[b.JointDofConfig(axis=(1.0, 0.0, 0.0))], collision_filter_parent=False
                )
                m = b.finalize(device=device)
                solver = SolverSteel(m, local_d6="ordered", articulated_contact_response="propagation")
                state, out = m.state(), m.state()
                forces = np.zeros((3, 6), np.float32)
                forces[2, 5] = 1.0
                state.body_f.assign(forces)
                targets = wp.full(m.joint_count, wp.vec2i(link, 2), dtype=wp.vec2i, device=device)
                status = solver.set_local_joint_endpoints(state, targets)
                self.assertTrue(status.numpy()[j])
                self.assertEqual(m.joint_child.numpy()[j], 1)
                solver.step(state, out, None, None, 0.01)
                speed = 0.01 / m.body_inertia.numpy()[[link, 2], 2, 2].sum()
                np.testing.assert_allclose(out.body_qd.numpy()[:, 5], [speed, 0.0, speed], rtol=1e-3)
                angle = state.joint_q.numpy().copy()
                angle[-1] = 4.0 * np.pi
                state.joint_q.assign(angle)
                mask = wp.array([True, True, False], dtype=bool, device=device)
                solver.set_articulation_activity(state, mask)
                self.assertTrue(m.joint_enabled.numpy()[j])
                self.assertEqual(state.joint_q.numpy()[-1], 0.0)
                self.assertFalse(solver.set_local_joint_endpoints(state, targets).numpy()[j])
                targets.fill_(wp.vec2i(1, 2))
                mask.fill_(True)
                solver.set_articulation_activity(state, mask)
                self.assertFalse(solver.set_local_joint_endpoints(state, targets).numpy()[j])
                self.assertEqual(m.joint_parent.numpy()[j], link)

    def test_hinge_turns(self):
        """A full revolution at the drive target should produce no restoring torque."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        parent, child = b.add_body(), b.add_body()
        for body in (parent, child):
            b.add_shape_sphere(body, radius=0.1)
        b.add_joint_d6(parent, child, angular_axes=[b.JointDofConfig(axis=(0.0, 0.0, 1.0), target_ke=10.0)])
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
        for turns in (-2, 1):
            state, out = m.state(), m.state()
            control = m.control()
            angle = turns * 2.0 * np.pi
            for array in (state.joint_q, control.joint_target_q):
                values = array.numpy().copy()
                values[-1] = angle
                array.assign(values)
            solver.step(state, out, control, None, 0.01)
            np.testing.assert_allclose(out.body_qd.numpy(), 0.0, atol=1e-5)
            self.assertAlmostEqual(out.joint_q.numpy()[-1], angle, places=5)

    def test_spinning_hinge(self):
        """A freely rotating joint should track the same branch across successive steps."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        parent, child = b.add_body(), b.add_body()
        for body in (parent, child):
            b.add_shape_sphere(body, radius=0.1)
        b.add_joint_revolute(parent, child, axis=(0.0, 0.0, 1.0))
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
        state, out = m.state(), m.state()
        qd = state.joint_qd.numpy().copy()
        qd[11] = 20.0
        state.joint_qd.assign(qd)
        previous = 0.0
        for _ in range(70):
            solver.step(state, out, None, None, 0.01)
            angle = float(out.joint_q.numpy()[-1])
            self.assertAlmostEqual(angle - previous, 0.2, delta=0.01)
            previous = angle
            state, out = out, state
        self.assertGreater(previous, 4.0 * np.pi)


class TestSteelRuntimeMembership(unittest.TestCase):
    def test_removed_joint_rows(self):
        """Reserve the only row for the active drive or limit, including after reinsertion."""
        for device in ("cpu", "cuda:0") if wp.get_cuda_device_count() else ("cpu",):
            for drive, sleep in ((False, False), (False, True), (True, False)):
                with self.subTest(device=device, drive=drive, sleep=sleep):
                    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                    for _ in range(2):
                        body = b.add_link()
                        b.add_shape_sphere(body, radius=0.1)
                        joint = b.add_joint_prismatic(
                            -1, body, axis=newton.Axis.X, limit_lower=0.0, target_ke=1000.0 if drive else 0.0
                        )
                        b.add_articulation([joint])
                    m = b.finalize(device=device)
                    solver = SolverSteel(
                        m,
                        drive_mode="rows",
                        enable_sleeping=sleep,
                        enable_joint_limits=not drive,
                        joint_limit_activation_gap=0.0,
                        articulation_constraint_max=1,
                        warn_constraint_overflow=False,
                    )
                    a, z, control = m.state(), m.state(), m.control()
                    control.joint_target_q.fill_(1.0)
                    a.joint_qd.fill_(-0.1)
                    if device == "cuda:0" and not drive and not sleep:
                        mask = wp.ones(2, dtype=bool, device=device)
                        with wp.ScopedCapture(device=device) as capture:
                            solver.set_articulation_activity(a, mask)
                        # Both limits are active before replay. Only one fits.
                        solver.step(a, z, control, None, 0.01)
                        with self.assertRaisesRegex(RuntimeError, "articulation_constraint_max"):
                            solver.check_constraint_capacity()
                        solver.reset(a)
                        wp.capture_launch(capture.graph)
                    for index in (1, 0):
                        active = wp.array([index == 0, index == 1], dtype=bool, device=device)
                        solver.set_articulation_activity(a, active)
                        # The edit keeps the approach speed, so only the row can stop the joint.
                        self.assertAlmostEqual(a.joint_qd.numpy()[index], -0.1, delta=1.0e-7)
                        solver.step(a, z, control, None, 0.01)
                        solver.check_constraint_capacity()
                        velocity = z.joint_qd.numpy()[index]
                        if drive:
                            self.assertGreater(velocity, 0.0)
                        else:
                            self.assertAlmostEqual(velocity, 0.0, delta=1.0e-5)

    def test_removed_prescribed_body(self):
        """A prescribed support is normally awake, but removal must still mask it."""
        b = newton.ModelBuilder()
        support = b.add_link()
        b.add_articulation([b.add_joint_fixed(-1, support)])
        b.add_shape_box(support, hx=0.1, hy=0.1, hz=0.1)
        for z in (0.2, 0.4):
            box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
            b.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, enable_sleeping=True, sleep_quiet_time=0.02)
        a, z = m.state(), m.state()
        active = wp.ones(3, dtype=bool, device=m.device)
        body_active = solver.set_articulation_activity(a, active)
        pipeline = newton.CollisionPipeline(m, broad_phase="tree")
        contacts = pipeline.contacts()
        for _ in range(20):
            pipeline.collide(a, contacts, body_active=body_active)
            solver.step(a, z, None, contacts, 0.005)
            a, z = z, a
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy()[1:], 0)
        active.assign(np.array([False, True, True]))
        body_active = solver.set_articulation_activity(a, active)
        pipeline.collide(a, contacts, body_active=body_active)
        solver.step(a, z, None, contacts, 0.005)
        np.testing.assert_array_equal(solver._sleeping.body_awake.numpy()[1:], 1)
        np.testing.assert_array_less(z.body_qd.numpy()[1:, 2], -0.04)
        self.assertEqual(solver._dynamics_body_active.numpy()[support], 0)
        self.assertEqual(solver._dynamics_joint_active.numpy()[0], 0)

    def test_runtime_membership(self):
        """Isolate membership from other solvers and refresh the pose on reinsertion."""
        for broad_phase in ("explicit", "sap"):
            with self.subTest(broad_phase=broad_phase):
                self._check_runtime_membership(broad_phase)

    def _check_runtime_membership(self, broad_phase):
        b = newton.ModelBuilder()
        b.default_shape_cfg.gap = 0.005
        for height in (0.1, 0.279):
            body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()))
            b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        b.add_ground_plane()
        m = b.finalize(device="cpu")
        s = SolverSteel(m, articulated_contact_response="propagation")
        a, z = m.state(), m.state()
        pipe = newton.CollisionPipeline(m, broad_phase=broad_phase)
        contacts = pipe.contacts()
        pipe.collide(a, contacts)
        self.assertGreater(contacts.rigid_contact_count.numpy()[0], 0)
        s.step(a, z, None, contacts, 0.01)
        active = wp.array([False, True], dtype=bool, device=m.device)
        groups = m.shape_collision_group.numpy().copy()
        mask = s.set_articulation_activity(a, active)
        np.testing.assert_array_equal(m.shape_collision_group.numpy(), groups)
        other = SolverSteel(m, collision_pipeline=newton.CollisionPipeline(m, broad_phase=broad_phase))
        other.step(a, z, None, None, 0.01)
        self.assertGreater(other.contacts.rigid_contact_count.numpy()[0], 0)
        other.set_articulation_activity(a, wp.array([True, False], dtype=bool, device=m.device))
        other.step(a, z, None, None, 0.01)
        self.assertGreater(other.contacts.rigid_contact_count.numpy()[0], 0)
        np.testing.assert_array_equal(z.body_qd.numpy()[1], 0.0)
        pipe.collide(a, contacts, body_active=mask)
        self.assertEqual(contacts.rigid_contact_count.numpy()[0], 0)
        s.step(a, z, None, contacts, 0.01)
        np.testing.assert_allclose(z.body_qd.numpy()[:, 2], [0.0, -0.0981], atol=1e-5)
        pose = a.joint_q.numpy().copy()
        pose[0] = 10.0
        a.joint_q.assign(pose)
        active.fill_(True)
        s.set_articulation_activity(a, active)
        pipe.collide(a, contacts, body_active=mask)
        self.assertAlmostEqual(a.body_q.numpy()[0, 0], 10.0)
        self.assertGreater(contacts.rigid_contact_count.numpy()[0], 0)
        s.step(a, z, None, contacts, 0.01)
        self.assertAlmostEqual(z.body_qd.numpy()[1, 2], -0.0981, places=5)

    def test_slot_history(self):
        """Recycling one box leaves the other box's warm start and patch anchors alive."""
        for device in wp.get_devices():
            with self.subTest(device=device):
                b = newton.ModelBuilder()
                for x in (0.0, 1.0):
                    body = b.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.099), wp.quat_identity()))
                    b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
                b.add_ground_plane()
                m = b.finalize(device=device)
                pipe = newton.CollisionPipeline(m, broad_phase="sap", contact_matching="latest")
                contacts = pipe.contacts()
                solver = SolverSteel(
                    m, articulated_contact_response="propagation", contact_warmstart=True, friction_anchor_beta=0.2
                )
                state, out = m.state(), m.state()
                pipe.collide(state, contacts)
                solver.step(state, out, None, contacts, 0.01)
                slots_before = solver._ws_prev_propagation_slot.numpy().copy()
                patch = solver._friction_patches.previous
                anchors = patch.valid.numpy().copy()
                retained = (solver._contact_art_a.numpy() == 1) | (solver._contact_art_b.numpy() == 1)
                self.assertTrue(np.any(slots_before[retained] >= 0))
                self.assertTrue(np.any(slots_before[~retained] >= 0))
                self.assertTrue(np.any(anchors[retained]))
                self.assertTrue(np.any(anchors[~retained]))
                solver._mass_update_requested.zero_()
                active = wp.array([False, True], dtype=bool, device=device)
                solver.set_articulation_activity(out, active)
                active.fill_(True)
                solver.set_articulation_activity(out, active)
                np.testing.assert_array_equal(solver._mass_update_requested.numpy(), [1, 0])
                np.testing.assert_array_equal(
                    solver._ws_prev_propagation_slot.numpy(), np.where(retained, slots_before, -1)
                )
                np.testing.assert_array_equal(patch.valid.numpy(), np.where(retained, anchors, 0))
                self.assertEqual(float(solver._ws_history_dt.numpy()[0]), np.float32(0.01))

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_captured_membership(self):
        """Capture the first edit and repeatedly reuse slots without losing the collision group."""
        for mode in ("explicit", "sap", "tree"):
            with self.subTest(broad_phase=mode):
                self._check_captured_membership(mode)
        self._check_captured_membership("sap", sleeping=True)

    def _check_captured_membership(self, mode, sleeping=False):
        b = newton.ModelBuilder()
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
        b.add_shape_sphere(body, radius=0.1, cfg=b.ShapeConfig(collision_group=7))
        b.add_ground_plane(cfg=b.ShapeConfig(collision_group=7))
        m = b.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(m, broad_phase=mode, contact_matching="latest")
        contacts = pipe.contacts()
        solver = SolverSteel(
            m,
            articulated_contact_response="propagation",
            solve_mode="colored",
            contact_warmstart=True,
            enable_sleeping=sleeping,
        )
        state, out = m.state(), m.state()
        ctrl = m.control()
        active = wp.ones(1, dtype=bool, device=m.device)
        pool = slots.TemplatePool(0, 1, m.device)
        saved = wp.zeros(1, dtype=slots.SlotHandle, device=m.device)
        requested = wp.zeros_like(active)
        pipe.collide(state, contacts)
        self.assertEqual(contacts.rigid_contact_count.numpy()[0], 1)
        solver.step(state, out, ctrl, contacts, 0.01)
        with wp.ScopedCapture(device=m.device) as capture:
            wp.launch(_toggle, dim=1, inputs=[pool.data, saved, requested], device=m.device)
            pool.commit(active)
            body_active = solver.set_articulation_activity(state, active)
            pipe.collide(state, contacts, body_active=body_active)
            solver.step(state, out, ctrl, contacts, 0.01)
        for present in (False, False, True, True, False, True):
            requested.fill_(present)
            wp.capture_launch(capture.graph)
            self.assertEqual(active.numpy()[0], present)
            self.assertEqual(m.shape_collision_group.numpy()[0], 7)
            self.assertEqual(contacts.rigid_contact_count.numpy()[0], int(present))
            if not present:
                np.testing.assert_array_equal(out.body_qd.numpy(), state.body_qd.numpy())


class TestSteelAttachments(unittest.TestCase):
    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_capture_grasp(self):
        """Toggle a grasp between replays of the same CUDA graph."""
        b = newton.ModelBuilder()
        body = b.add_body()
        b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        with self.assertWarnsRegex(newton.NewtonWarning, "FREE joint parallel"):
            b.add_joint_d6(-1, body, linear_axes=[], angular_axes=[])
        m = b.finalize(device="cuda:0")
        solver = SolverSteel(m, local_d6="ordered", articulated_contact_response="propagation", solve_mode="colored")
        a, z = m.state(), m.state()
        ctrl = m.control()
        solver.step(a, z, ctrl, None, 0.01)
        with wp.ScopedCapture(device=m.device) as capture:
            solver.step(a, z, ctrl, None, 0.01)
        for live in (True, False, True):
            m.joint_enabled.assign(np.array([True, live]))
            wp.capture_launch(capture.graph)
            self.assertAlmostEqual(z.body_qd.numpy()[0, 2], 0.0 if live else -0.0981, places=5)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_mixed_six_dof_group(self):
        """Separate six-joint chain dynamics from free bodies with matching DOF counts."""
        b = newton.ModelBuilder()
        parent = -1
        joints = []
        for _ in range(6):
            child = b.add_link()
            b.add_shape_box(child, hx=0.1, hy=0.1, hz=0.1)
            joints.append(b.add_joint_revolute(parent, child, target_ke=20.0, target_kd=1.0))
            parent = child
        b.add_articulation(joints)
        for _ in range(64):
            b.add_shape_sphere(b.add_body(), radius=0.1)
        m = b.finalize(device="cuda:0")
        solver = SolverSteel(
            m, solve_mode="colored", articulated_contact_response="propagation", articulation_constraint_max=32
        )
        self.assertEqual(solver._max_world_dofs, 6)
        a, z = m.state(), m.state()
        solver.step(a, z, None, None, 0.01)
        np.testing.assert_allclose(z.body_qd.numpy()[6:, 2], -0.0981, atol=1e-5)
        np.testing.assert_allclose(z.body_qd.numpy()[:6], 0.0, atol=1e-6)

    def test_local_slider_stops(self):
        """Check local velocity and position stop activation, then release the slider."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a = b.add_body()
        c = b.add_body()
        for body in (a, c):
            b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        axis = b.JointDofConfig(axis=(1.0, 0.0, 0.0), limit_lower=-0.002, limit_upper=0.002, velocity_limit=0.15)
        slider = b.add_joint_d6(a, c, linear_axes=[axis])
        m = b.finalize(device="cpu")
        options = {
            "local_d6": "ordered",
            "articulated_contact_response": "propagation",
            "enable_joint_velocity_limits": True,
            "enable_joint_limits": True,
        }
        ctrl = m.control()
        ctrl.joint_f.numpy()[-1] = 50.0
        first, second = m.state(), m.state()
        # Starting at rest excludes the speed stop even if the motor crosses its threshold.
        # At zero gap the position stop is also inactive until the slider reaches it.
        for fraction, gap, expected in ((0.5, np.inf, 0.002), (np.inf, 0.0, 0.01)):
            with self.subTest(fraction=fraction, gap=gap):
                gated = SolverSteel(
                    m, velocity_limit_activation_fraction=fraction, joint_limit_activation_gap=gap, **options
                )
                gated.step(first, second, ctrl, None, 0.01)
                self.assertAlmostEqual(second.joint_q.numpy()[-1], expected, places=6)
        solver = SolverSteel(m, **options)
        for expected in (0.0015, 0.002, 0.002):
            solver.step(first, second, ctrl, None, 0.01)
            self.assertAlmostEqual(second.joint_q.numpy()[-1], expected, places=6)
            self.assertAlmostEqual(second.body_q.numpy()[:, 0].sum(), 0.0, places=6)
            first, second = second, first
        # Release at the upper stop with the actuator still commanded. Only the
        # external force should accelerate the child, even past the speed limit.
        m.joint_enabled.numpy()[slider] = False
        first.body_f.numpy()[c, 0] = 30.0 * m.body_mass.numpy()[c]
        solver.step(first, second, ctrl, None, 0.01)
        np.testing.assert_allclose(second.body_qd.numpy()[:, 0] - first.body_qd.numpy()[:, 0], [0.0, 0.3], atol=1e-6)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_multiaxis_attachment(self):
        """Propagate attachment impulses through the floating parent shared by both branches."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        root = b.add_link()
        b.add_shape_box(root, hx=0.2, hy=0.1, hz=0.1)
        links = []
        joints = [b.add_joint_free(root)]
        for x in (-0.3, 0.3):
            link = b.add_link()
            b.add_shape_sphere(link, radius=0.08)
            joints.append(
                b.add_joint_ball(root, link, parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()))
            )
            links.append(link)
        b.add_articulation(joints)
        # A separate hinge shares the first color with the floating tree.
        hinge = b.add_link()
        b.add_shape_sphere(hinge, radius=0.08)
        b.add_articulation([b.add_joint_revolute(-1, hinge, axis="Z")])
        base = b.add_link()
        tip = b.add_link()
        for link in (base, tip):
            b.add_shape_sphere(link, radius=0.08)
        b.add_articulation([b.add_joint_revolute(-1, base, axis="Y"), b.add_joint_revolute(base, tip, axis="X")])
        # Include the floating-root specialization in the same color.
        base = b.add_link()
        wrist = b.add_link()
        for link in (base, wrist):
            b.add_shape_sphere(link, radius=0.08)
        b.add_articulation([b.add_joint_free(base), b.add_joint_revolute(base, wrist, axis="Z")])
        b.add_joint_d6(-1, wrist)
        with self.assertWarnsRegex(newton.NewtonWarning, "Parallel joints"):
            b.add_joint_d6(-1, hinge)
        b.add_joint_d6(-1, tip)
        for link, x in zip(links, (-0.3, 0.3), strict=True):
            b.add_joint_d6(-1, link, parent_xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()))
        m = b.finalize(device="cuda:0")
        results = []
        for kind in ("generic", "auto"):
            with kernel_overrides({"propagation_tree_kernel": kind}):
                solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
            self.assertEqual(12 in solver._propagation_propagate_kernels, kind == "auto")
            # One native batch each for scalar and floating-root trees, regardless of DOF count.
            for kernels in (solver._propagation_factor_kernels, solver._propagation_response_kernels):
                self.assertEqual(len(kernels), 2 if kind == "auto" else 0)
            a, z = m.state(), m.state()
            newton.eval_fk(m, a.joint_q, a.joint_qd, a)
            first_color = solver._local_joints.schedule[0][2]
            self.assertEqual(list(map(len, first_color.values())), [4])
            if kind == "auto":
                self.assertEqual(sorted(first_color[-1].numpy()[:, 1]), [0, 0, 1, 2])
            load = np.zeros((m.body_count, 6), dtype=np.float32)
            load[wrist, 1] = 2.0
            load[tip, 3] = 0.2
            load[hinge, 5] = 0.2
            load[0, 1:] = (12.0, 5.0, 1.0, 0.2, -0.1)
            a.body_f.assign(load)
            solver.step(a, z, None, None, 0.01)
            self.assertAlmostEqual(float(z.body_qd.numpy()[wrist, 1]), 0.0, places=5)
            self.assertAlmostEqual(float(z.body_qd.numpy()[hinge, 5]), 0.0, places=5)
            self.assertAlmostEqual(float(z.body_qd.numpy()[tip, 3]), 0.0, places=5)
            results.append(np.concatenate((z.joint_qd.numpy(), z.body_qd.numpy().ravel())))
            if kind == "auto":
                # The full contact sweep should also issue one launch for all four trees.
                with patch.object(wp, "launch_tiled", wraps=wp.launch_tiled) as launch:
                    solver._propagation_propagate_impulses()
                self.assertEqual(launch.call_count, 1)
                # Scalar and floating trees share a refresh kernel, with multi-axis trees handled separately.
                with patch.object(wp, "launch_tiled", wraps=wp.launch_tiled) as refresh:
                    solver._propagation_refresh_twists(force=True)
                self.assertEqual(refresh.call_count, 1)
        self.assertGreater(np.linalg.norm(results[0]), 1e-5)
        np.testing.assert_allclose(results[1], results[0], rtol=1e-4, atol=1e-5)

    def test_redundant_hinge(self):
        """Keep a duplicate hinge at rest despite a small frame mismatch."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a, c = b.add_link(), b.add_link()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        b.add_articulation(
            [b.add_joint_revolute(-1, a, axis=newton.Axis.Z), b.add_joint_revolute(a, c, axis=newton.Axis.Z)]
        )
        tilt = wp.transform(wp.vec3(), wp.quat(1.0e-7, 1.0e-7, 0.0, 1.0))
        with self.assertWarnsRegex(newton.NewtonWarning, "Parallel joints"):
            b.add_joint_revolute(a, c, axis=newton.Axis.Z, parent_xform=tilt)
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
                first, second = m.state(), m.state()
                solver.step(first, second, None, None, 1 / 480)
                np.testing.assert_allclose(second.body_qd.numpy(), 0.0, atol=1.0e-5)

    def test_batched_tree_closures(self):
        """Preserve ordered reactions through shared ancestors, including a disabled closure."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        # Unrelated bodies should not consume closure workspaces.
        for _ in range(24):
            b.add_shape_sphere(b.add_body(), radius=0.1)
        closures = []
        for _ in range(2):
            links = [b.add_link() for _ in range(6)]
            for link in links:
                b.add_shape_sphere(link, radius=0.1)
            joints = [b.add_joint_free(child=links[0])]
            for parent, child in pairwise(links):
                joints.append(b.add_joint_revolute(parent, child, axis=(0.0, 0.0, 1.0)))
                if child != links[1]:
                    closures.append((links[0], child))
            b.add_articulation(joints)
        for i, (a, c) in enumerate(closures):
            axes = [b.JointDofConfig(axis=(0.0, 0.0, 1.0), target_kd=0.5)] if i == 2 else []
            b.add_joint_d6(a, c, angular_axes=axes, enabled=i != 1)
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="islands", iterations=2)
                first, batched, serial = m.state(), m.state(), m.state()
                load = np.zeros((m.body_count, 6), dtype=np.float32)
                load[:, 5] = np.arange(m.body_count)
                first.body_f.assign(load)
                solver.step(first, batched, None, None, 1 / 480)
                local = solver._local_joints
                self.assertEqual(local.loop_count, len(closures))
                self.assertEqual(local.scratch.shape[1], 6 * len(closures))
                self.assertEqual(local.projected.shape[1], 11 * len(closures))
                self.assertEqual(len(local.schedule), 1)
                start, width, trees, colors = local.schedule[0]
                self.assertEqual((width, colors), (2, 4))
                # Propagate each color separately as the numerical reference.
                reference = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered", iterations=2)
                self.assertEqual(reference._local_joints.loop_count, 2)
                reference._local_joints.schedule = [(start + i * width, width, trees, 1) for i in range(colors)]
                reference.step(first, serial, None, None, 1 / 480)
                for field in ("body_q", "body_qd", "joint_q", "joint_qd"):
                    np.testing.assert_allclose(
                        getattr(batched, field).numpy(), getattr(serial, field).numpy(), atol=2e-6, rtol=1e-5
                    )

    def test_tree_closure(self):
        """Conserve angular momentum when a closure locks a two-link chain."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a = b.add_link()
        c = b.add_link()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        b.add_articulation(
            [b.add_joint_revolute(-1, a, axis=(0.0, 0.0, 1.0)), b.add_joint_revolute(a, c, axis=(0.0, 0.0, 1.0))]
        )
        with self.assertWarnsRegex(newton.NewtonWarning, "Parallel joints"):
            b.add_joint_d6(a, c, linear_axes=[], angular_axes=[])
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                solver = SolverSteel(m, articulated_contact_response="propagation", local_d6="ordered")
                first, second = m.state(), m.state()
                load = np.zeros((2, 6), dtype=np.float32)
                load[1, 5] = 1.0
                first.body_f.assign(load)
                solver.step(first, second, None, None, 0.01)
                expected = 0.01 / m.body_inertia.numpy()[:, 2, 2].sum()
                np.testing.assert_allclose(second.body_qd.numpy()[:, 5], expected, rtol=1e-4)


class TestSteelLargeWorld(unittest.TestCase):
    def test_schedule_fallback(self):
        """Report explicitly requested schedules that a small CPU model cannot use."""
        b = newton.ModelBuilder()
        b.add_shape_box(b.add_body(), hx=0.1, hy=0.1, hz=0.1)
        model = b.finalize(device="cpu")
        options = {"articulated_contact_response": "propagation", "solve_mode": "colored"}
        for extra in (
            {"propagation_grouped_pairs": True},
            {"propagation_color_order": "split"},
            {"propagation_color_order": "compact"},
            {"parallel_contact_rows": True, "contact_hertz": 60.0, "friction_anchor_beta": 0.2},
        ):
            with self.subTest(extra=extra), self.assertWarnsRegex(newton.NewtonWarning, "1024 bodies"):
                SolverSteel(model, **options, **extra)
        with self.assertRaisesRegex(ValueError, "local_d6"):
            SolverSteel(model, local_d6="unknown")

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_grouped_manifolds(self):
        """Independent sliding boxes must give the same impulses when their contacts share a lane."""
        b = newton.ModelBuilder()
        for i in range(1024):
            pose = wp.transform(wp.vec3(0.5 * (i % 32), 0.5 * (i // 32), 0.099), wp.quat_identity())
            b.add_shape_box(b.add_body(xform=pose), hx=0.1, hy=0.1, hz=0.1)
        b.add_ground_plane()
        m = b.finalize(device="cuda:0")
        m.rigid_contact_max = 32768
        pipeline = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=m.rigid_contact_max)
        a = m.state()
        qd = a.joint_qd.numpy().reshape(-1, 6)
        qd[:, 0] = 1.0
        a.joint_qd.assign(qd.ravel())
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        contacts = pipeline.contacts()
        pipeline.collide(a, contacts)
        self.assertGreater(contacts.rigid_contact_count.numpy()[0], 2 * m.body_count)

        def run(rows, order="contact", anchor_beta=None, **options):
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_constraint_max=rows,
                propagation_grouped_pairs=rows == 131072,
                propagation_color_order=order,
                friction_anchor_beta=anchor_beta,
                articulation_constraint_max=32,
                iterations=4,
                **options,
            )
            out = m.state()
            solver.step(a, out, None, contacts, 1.0 / 240)
            solver.check_constraint_capacity()
            if order == "split":
                self.assertIsNotNone(solver._color_unit_friction_setup)
                if "contact_friction_gap_max" in options:
                    self.assertEqual(solver._propagation_constraint_count.numpy()[0], 8 * m.body_count)
            if rows == 131072:
                self.assertEqual(solver._color_world_offsets.numpy()[-1], m.body_count)
            return out.body_qd.numpy()

        with self.assertWarnsRegex(newton.NewtonWarning, "compact ordering"):
            deterministic = SolverSteel(
                m,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_constraint_max=131072,
                propagation_grouped_pairs=True,
                propagation_color_order="split",
                articulation_constraint_max=32,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
        deterministic.step(a, m.state(), None, contacts, 1.0 / 240)
        self.assertIsNotNone(deterministic._compact_color_limit)
        self.assertIsNone(deterministic._split_tail)
        self.assertIsNone(deterministic._propagation_world_bodies)

        # Replay the solved impulses as a warm start. Disjoint pairs can run
        # together, but each body's contributions must retain their row order.
        def seed():
            velocity = deterministic._propagation_body_qd
            impulses = deterministic._propagation_body_impulses
            velocity.zero_()
            impulses.zero_()
            with patch.object(deterministic, "_propagation_propagate_impulses"):
                deterministic._apply_propagation_warmstart_velocity()
            return np.stack((velocity.numpy(), impulses.numpy()))

        with patch.object(wp, "launch", wraps=wp.launch) as launch:
            parallel = seed()
            self.assertGreater(launch.call_count, 1)
        self.assertTrue(np.any(parallel))
        with patch.object(deterministic, "_grid_coloring", None):
            np.testing.assert_array_equal(seed(), parallel)
        del deterministic

        # Grouping is opt-in: the same budgets keep the ordinary schedule by default.
        default = SolverSteel(
            m, articulated_contact_response="propagation", solve_mode="colored", propagation_constraint_max=131072
        )
        self.assertFalse(default._grid_coloring.group_pairs)
        del default

        reference = run(32768)
        self.assertLess(reference[:, 0].max(), 1.0)
        np.testing.assert_allclose(reference, run(131072), atol=2e-5, rtol=1e-5)

        # Half the contacts unload while the others slide. Compaction must
        # preserve the point-friction response of these independent pairs.
        qd[::2, 2] = 1.0
        a.joint_qd.assign(qd.ravel())
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        ordered = run(131072, anchor_beta=0.0)
        compact = run(131072, order="compact", anchor_beta=0.0)
        # One pair per body leaves no split tail. Reusing the tangent
        # setup across sweeps must preserve the point-friction result.
        split = run(131072, order="split", anchor_beta=0.0, deterministic=wp.DeterministicMode.NOT_GUARANTEED)
        np.testing.assert_array_equal(split, ordered)
        np.testing.assert_array_equal(compact, ordered)
        np.testing.assert_array_equal(compact[::2, 0], 1.0)
        self.assertLess(compact[1::2, 0].max(), 1.0)

        # Delayed friction clears both tangents. A finite gap limit can
        # omit them altogether and must keep the variable row stride.
        for options in (
            {"anchor_beta": 0.0, "contact_friction_position_iterations": 2},
            {"anchor_beta": 0.0, "contact_friction_gap_max": -1.0},
            {"anchor_beta": 0.04, "contact_friction_position_iterations": 2},
        ):
            with self.subTest(**options):
                ordered = run(131072, **options)
                compact = run(131072, order="compact", **options)
                np.testing.assert_array_equal(compact, ordered)

        # Tilt each box so a single pair mixes normal-only and friction rows.
        q = a.joint_q.numpy().reshape(-1, 7)
        q[:, 3:] = (0.0, np.sin(0.02), 0.0, np.cos(0.02))
        a.joint_q.assign(q.ravel())
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        pipeline.collide(a, contacts)
        options = {"anchor_beta": 0.0, "contact_friction_gap_max": 0.002}
        ordered = run(131072, **options)
        split = run(131072, order="split", deterministic=wp.DeterministicMode.NOT_GUARANTEED, **options)
        np.testing.assert_array_equal(split, ordered)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_split_free_motion(self):
        """Compare the shared inverse and Cholesky predictors for spinning, driven free bodies."""
        m = split_platforms(0.3)
        m.joint_armature.fill_(0.01)
        a, ref, out = m.state(), m.state(), m.state()
        a.joint_qd.assign(np.tile(np.array([0.2, -0.3, 0.1, 4.0, 2.0, -8.0], dtype=np.float32), m.body_count))
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        a.body_f.fill_(wp.spatial_vector(0.1, -0.2, 0.3, 0.4, -0.5, 0.6))
        for order, state in (("compact", ref), ("split", out)):
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_color_order=order,
                deterministic=wp.DeterministicMode.NOT_GUARANTEED,
                propagation_constraint_max=131072,
                propagation_grouped_pairs=True,
                articulation_constraint_max=32,
            )
            with patch.object(solver, "_factor_mass", wraps=solver._factor_mass) as factor:
                solver.step(a, state, None, None, 1.0 / 120)
            self.assertEqual(factor.call_count, int(order == "compact"))
            self.assertEqual(solver._propagation_body_qd.ptr == solver._v_out.ptr, order == "split")
        np.testing.assert_allclose(out.body_q.numpy(), ref.body_q.numpy(), atol=2e-6)
        np.testing.assert_allclose(out.body_qd.numpy(), ref.body_qd.numpy(), atol=2e-5)

    @unittest.skipUnless(
        wp.get_cuda_device_count() and wp.is_conditional_graph_supported(), "Requires conditional graphs"
    )
    def test_split_substep_replay(self):
        """A closing speculative pair needs its spring again. Rotation forces a full rebuild for this step only."""
        m = split_platforms(0.2001)
        pipe = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=32768, contact_matching="sticky")
        contacts = pipe.contacts()
        a, z, ref = m.state(), m.state(), m.state()
        solver = SolverSteel(
            m,
            articulated_contact_response="propagation",
            solve_mode="colored",
            propagation_color_order="split",
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
            propagation_constraint_max=131072,
            propagation_grouped_pairs=True,
            articulation_constraint_max=32,
            substeps=4,
            iterations=10,
            velocity_iterations=1,
            contact_hertz=240.0,
            contact_warmstart=True,
            friction_anchor_beta=0.04,
        )
        pipe.collide(a, contacts)
        with wp.ScopedCapture(device=m.device) as capture:
            solver.step(a, z, None, contacts, 1.0 / 120)
        velocity = a.joint_qd.numpy().reshape(-1, 17, 6)
        velocity[:, 1:, 2] = -0.1
        for spin in (0.0, 12.0, 0.0):
            velocity[:, 1:, 5] = spin
            a.joint_qd.assign(velocity.ravel())
            newton.eval_fk(m, a.joint_q, a.joint_qd, a)
            solver.reset(a)
            solver.step(a, ref, None, contacts, 1.0 / 120)
            solver.reset(a)
            solver._split_rebuild.fill_(int(spin == 0.0))
            wp.capture_launch(capture.graph)
            solver.check_constraint_capacity()
            self.assertEqual(solver._split_rebuild.numpy()[0], int(spin != 0.0))
            self.assertLess(z.body_qd.numpy()[0, 2], -0.001)
            np.testing.assert_allclose(z.body_q.numpy(), ref.body_q.numpy(), atol=2e-6)
            # Scale angular error to a linear speed at one box half-extent.
            delta = z.body_qd.numpy() - ref.body_qd.numpy()
            delta[:, 3:] *= 0.1
            # Atomic accumulation can change the last few bits of an impact.
            self.assertLess(np.linalg.norm(delta), 5e-4 * np.linalg.norm(ref.body_qd.numpy()[:, :3]))
            np.testing.assert_allclose(delta, 0.0, atol=1e-4)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_split_contact_pairs(self):
        """Several contacts per box share one mass split on the moving platform."""
        m = split_platforms(0.199, fixed=True)

        def check(anchor_beta):
            pipe = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=32768, contact_matching="sticky")
            contacts = pipe.contacts()
            a, z = m.state(), m.state()
            pipe.collide(a, contacts)
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_color_order="split",
                deterministic=wp.DeterministicMode.NOT_GUARANTEED,
                propagation_constraint_max=131072,
                propagation_grouped_pairs=True,
                articulation_constraint_max=32,
                iterations=16,
                velocity_iterations=0,
                contact_hertz=240.0,
                contact_warmstart=True,
                friction_anchor_beta=anchor_beta,
            )
            solver.step(a, z, None, contacts, 1.0 / 120)
            pipe.collide(a, contacts)
            with wp.ScopedCapture(device=m.device) as capture:
                solver.step(a, z, None, contacts, 1.0 / 120)
            wp.capture_launch(capture.graph)
            solver.check_constraint_capacity()
            # The parallel tail occupies one overflow segment, even when
            # more matching rounds could assign distinct colors.
            offsets = solver._color_world_offsets.numpy()
            np.testing.assert_array_equal(offsets[solver._split_tail.first : -1], offsets[-2])
            counts = solver._split_tail.degree.numpy()[1:].reshape(-1, 17)
            np.testing.assert_array_equal(counts[:, 0], 7)
            np.testing.assert_array_equal(counts[:, 1:].sum(axis=1), 7)
            v = z.body_qd.numpy()[1:, :3].reshape(-1, 17, 3)
            self.assertLess(v[:, 0, 2].max(), 0.0)
            self.assertGreater(v[:, 1:, 2].min(), 0.0)
            momentum = v.astype(np.float64) * m.body_mass.numpy()[1:].reshape(-1, 17, 1)
            # Point friction accumulates individual rows atomically. Compare the
            # two sides before cancellation so rounding scales with the load.
            rtol = 2e-6 if anchor_beta == 0.0 else 0.0
            np.testing.assert_allclose(momentum[:, 0], -momentum[:, 1:].sum(axis=1), rtol=rtol, atol=2e-5)
            # Starting from rest, the full impulse (including the warm start) accounts for each body's momentum.
            n = int(solver._propagation_constraint_count.numpy()[0])
            impulses = solver._propagation_impulses.numpy()[0, :n, None].astype(np.float64)
            expected = np.zeros((m.body_count, 3))
            for bodies, jacobian in (
                (solver._propagation_body_a, solver._propagation_J_a),
                (solver._propagation_body_b, solver._propagation_J_b),
            ):
                np.add.at(expected, bodies.numpy()[0, :n], impulses * jacobian.numpy()[0, :n, :3])
            np.testing.assert_allclose(momentum.reshape(-1, 3), expected[1:], rtol=rtol, atol=2e-5)
            # Omitting the buffer skips the row build. No previous pair may still act.
            solver.step(a, z, None, None, 1.0 / 120)
            np.testing.assert_array_equal(z.body_qd.numpy(), 0.0)

        for beta in (0.04, 0.0):
            with self.subTest(friction_anchor_beta=beta):
                check(beta)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_contact_island_replay(self):
        """An inactive standalone joint changes the schedule but leaves all stack responses identical."""
        b = newton.ModelBuilder()
        b.add_ground_plane()
        for i in range(1024):
            pose = wp.transform(wp.vec3(float(i // 8), 0.0, 0.098 + 0.199 * (i % 8)), wp.quat_identity())
            b.add_shape_box(b.add_body(xform=pose), hx=0.1, hy=0.1, hz=0.1)

        def run(local, order):
            m = b.finalize(device="cuda:0")
            pipe = newton.CollisionPipeline(
                m, broad_phase="sap", rigid_contact_max=32768, deterministic=wp.DeterministicMode.RUN_TO_RUN
            )
            contacts = pipe.contacts()
            solver = SolverSteel(
                m,
                substeps=2,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_color_order=order,
                local_d6="ordered" if local else "off",
                iterations=4,
                articulation_constraint_max=32,
                propagation_constraint_max=131072,
                propagation_grouped_pairs=True,
            )
            a, z, ctrl = m.state(), m.state(), m.control()
            pipe.collide(a, contacts)
            solver.step(a, z, ctrl, contacts, 1.0 / 120)
            with wp.ScopedCapture(device=m.device) as capture:
                solver.step(a, z, ctrl, contacts, 1.0 / 120)
            wp.capture_launch(capture.graph)
            if order == "compact":
                # Compare occupied colors with the matching rounds on this same input.
                widths = np.diff(solver._color_world_offsets.numpy().ravel())
                rounds = np.count_nonzero(solver._grid_coloring.counts.numpy())
                self.assertLess(np.count_nonzero(widths), rounds)
            if local:
                self.assertGreater(solver._grid_coloring.islands.starts.numpy()[0], 1)
            return z.body_qd.numpy(), solver._propagation_impulses.numpy()

        orders = ("contact", "compact")
        reference = {order: run(False, order) for order in orders}
        b.add_joint_d6(0, 1, enabled=False, collision_filter_parent=False)
        for order in orders:
            for original, scheduled in zip(reference[order], run(True, order), strict=True):
                np.testing.assert_array_equal(original, scheduled)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_contact_island_tail(self):
        """Stacks on articulated bases solve their compact tail per island exactly as in the global tail."""
        if not wp.is_conditional_graph_supported():
            self.skipTest("Requires CUDA conditional graphs")
        m = _articulated_stacks()

        def run(island_limit):
            pipe = newton.CollisionPipeline(
                m, broad_phase="sap", rigid_contact_max=32768, deterministic=wp.DeterministicMode.RUN_TO_RUN
            )
            contacts = pipe.contacts()
            solver = SolverSteel(
                m,
                substeps=2,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_color_order="compact",
                iterations=4,
                propagation_constraint_max=131072,
                propagation_grouped_pairs=True,
            )
            self.assertIsNotNone(solver._island_pass)
            if island_limit is not None:
                solver._grid_coloring.island_limit = island_limit
            a, z, ctrl = m.state(), m.state(), m.control()
            pipe.collide(a, contacts)
            solver.step(a, z, ctrl, contacts, 1.0 / 120)
            with wp.ScopedCapture(device=m.device) as capture:
                for s0, s1 in ((a, z), (z, a)):
                    pipe.collide(s0, contacts)
                    solver.step(s0, s1, ctrl, contacts, 1.0 / 120)
            for _ in range(6):
                wp.capture_launch(capture.graph)
            # The last build selected the island tail unless a single job exceeds the limit.
            self.assertEqual(solver._grid_coloring.large_island.numpy()[0], int(island_limit is not None))
            return a.body_qd.numpy(), solver._propagation_impulses.numpy()

        for islands, whole in zip(run(None), run(1), strict=True):
            np.testing.assert_array_equal(islands, whole)

    def test_contact_free_island_step(self):
        """A step without contacts after island-tail steps matches the same step on a fresh solver."""
        if not wp.is_conditional_graph_supported():
            self.skipTest("Requires CUDA conditional graphs")
        m = _articulated_stacks()
        pipe = newton.CollisionPipeline(
            m, broad_phase="sap", rigid_contact_max=32768, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        contacts = pipe.contacts()
        options = {
            "substeps": 2,
            "articulated_contact_response": "propagation",
            "solve_mode": "colored",
            "propagation_color_order": "compact",
            "propagation_grouped_pairs": True,
            "iterations": 4,
            "propagation_constraint_max": 131072,
        }
        ctrl = m.control()

        def free_step(solver, state_in):
            state_out = m.state()
            with wp.ScopedCapture(device=m.device) as capture:
                solver.step(state_in, state_out, ctrl, None, 1.0 / 120)
            wp.capture_launch(capture.graph)
            return state_out

        solver = SolverSteel(m, **options)
        a, z = m.state(), m.state()
        with wp.ScopedCapture(device=m.device) as capture:
            pipe.collide(a, contacts)
            solver.step(a, z, ctrl, contacts, 1.0 / 120)
            wp.copy(a.body_q, z.body_q)
            wp.copy(a.body_qd, z.body_qd)
            wp.copy(a.joint_q, z.joint_q)
            wp.copy(a.joint_qd, z.joint_qd)
        for _ in range(4):
            wp.capture_launch(capture.graph)
        # The contact steps solved their tail per island.
        self.assertIsNot(solver._island_pass[3], solver._grid_coloring.islands)
        self.assertEqual(solver._grid_coloring.large_island.numpy()[0], 0)
        self.assertGreater(solver._grid_coloring.islands.starts.numpy()[0], 0)
        replayed = free_step(solver, z)
        fresh = free_step(SolverSteel(m, **options), z)
        np.testing.assert_array_equal(replayed.body_qd.numpy(), fresh.body_qd.numpy())

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_friction_patch_extent(self):
        """Patch frames cleared up to the last contact count step like frames cleared across capacity."""
        b = newton.ModelBuilder()
        b.add_ground_plane()
        for i in range(64):
            body = b.add_body(xform=wp.transform(wp.vec3(0.5 * (i % 8), 0.5 * (i // 8), 0.1), wp.quat_identity()))
            b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        m = b.finalize(device="cuda:0")

        def run(full):
            pipe = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=4096, contact_matching="sticky")
            contacts = pipe.contacts()
            solver = SolverSteel(
                m,
                substeps=2,
                solve_mode="colored",
                articulated_contact_response="propagation",
                contact_warmstart=True,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
            patches = solver._friction_patches
            self.assertTrue(patches.view.enabled)
            a, z, ctrl = m.state(), m.state(), m.control()
            # Every other box leaves the ground and lands again, so the contact count shrinks and grows.
            qd = a.joint_qd.numpy().reshape(-1, 6)
            qd[::2, 2] = 3.0
            a.joint_qd.assign(qd.ravel())
            with wp.ScopedCapture(device=m.device) as capture:
                for s0, s1 in ((a, z), (z, a)):
                    if full:
                        patches._current_extent.fill_(patches.capacity)
                        patches._previous_extent.fill_(patches.capacity)
                    pipe.collide(s0, contacts)
                    solver.step(s0, s1, ctrl, contacts, 1.0 / 60)
            counts = []
            for _ in range(32):
                wp.capture_launch(capture.graph)
                counts.append(int(contacts.rigid_contact_count.numpy()[0]))
            self.assertLess(min(counts[4:]), counts[0])
            self.assertGreater(counts[-1], min(counts))
            return a.body_q.numpy(), a.body_qd.numpy(), patches.previous.keys.numpy(), patches.current.indices.numpy()

        for bounded, full in zip(run(False), run(True), strict=True):
            np.testing.assert_array_equal(bounded, full)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_propagation_row_lanes(self):
        """Per-row propagation kernels give the same step when each thread walks many rows."""
        m = _articulated_stacks()

        def run(lanes):
            pipe = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=32768, contact_matching="sticky")
            contacts = pipe.contacts()
            solver = SolverSteel(
                m,
                substeps=2,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_color_order="compact",
                iterations=4,
                velocity_iterations=1,
                contact_warmstart=True,
                propagation_constraint_max=131072,
                propagation_grouped_pairs=True,
                deterministic=wp.DeterministicMode.RUN_TO_RUN,
            )
            if lanes is not None:
                solver._propagation_row_lanes = lanes
            a, z, ctrl = m.state(), m.state(), m.control()
            for s0, s1 in ((a, z), (z, a)) * 3:
                pipe.collide(s0, contacts)
                solver.step(s0, s1, ctrl, contacts, 1.0 / 120)
            # Each of the 32 lanes walks dozens of rows.
            self.assertGreater(solver._propagation_constraint_count.numpy()[0], 32 * 32)
            # Only the two joints of each tree get re-referenced subspaces, not the free boxes.
            self.assertEqual(len(solver._propagation_tree_joints), 2 * 128)
            return a.body_qd.numpy(), solver._propagation_impulses.numpy()

        for default, narrow in zip(run(None), run(32), strict=True):
            np.testing.assert_array_equal(default, narrow)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_parallel_contact_rows(self):
        """A sliding load exchanges momentum with its own support in every island."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.rigid_gap = 0.01
        b.default_shape_cfg.density = 100.0
        for island in range(32):
            x = 16.0 * island
            pose = wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())
            b.add_shape_box(b.add_body(xform=pose), hx=6.75, hy=0.3, hz=0.1)
            # After the two global colors, islands 2 and 4 straddle the 16-pair cutoff.
            touching = {2: 18, 4: 17}.get(island, 35 if island % 2 else 7)
            for j in range(-17, 18):
                height = 0.199 if j + 17 < touching else 1.0
                pose = wp.transform(wp.vec3(x + 0.375 * j, 0.0, height), wp.quat_identity())
                body = b.add_body(xform=pose)
                # A long pair in the first color of the first short island.
                feet = np.linspace(-0.24, 0.24, 18) if island == 0 and j == -17 else (-0.1, 0.1)
                for y in feet:
                    foot = wp.transform(wp.vec3(0.0, y, 0.0), wp.quat_identity())
                    b.add_shape_box(body, xform=foot, hx=0.125, hy=0.012 if len(feet) > 2 else 0.0625, hz=0.1)
        m = b.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=32768)
        contacts = pipe.contacts()
        options = {
            "solve_mode": "colored",
            "articulated_contact_response": "propagation",
            "contact_hertz": 80.0,
            "propagation_constraint_max": 131072,
            "propagation_grouped_pairs": True,
            "articulation_constraint_max": 32,
            "iterations": 3,
        }
        solver = SolverSteel(m, parallel_contact_rows=True, **options)
        a, z, ctrl = m.state(), m.state(), m.control()
        velocities = a.body_qd.numpy().reshape(32, 36, 6)
        velocities[:, 1:, 0] = 0.1
        velocities[:, 1:, 2] = -0.2
        a.body_qd.assign(velocities.reshape(-1, 6))
        newton.eval_ik(m, a, a.joint_q, a.joint_qd)
        pipe.collide(a, contacts)
        # One manifold can list the same two bodies in both orders.
        count = int(contacts.rigid_contact_count.numpy()[0])
        bodies = m.shape_body.numpy()
        left = bodies[contacts.rigid_contact_shape0.numpy()[:count]]
        right = bodies[contacts.rigid_contact_shape1.numpy()[:count]]
        pair_count = len(set(zip(np.minimum(left, right), np.maximum(left, right), strict=True)))
        idx = np.flatnonzero((np.minimum(left, right) == 36) & (np.maximum(left, right) == 37))[0]
        for attr in ("shape", "point", "margin"):
            a0, a1 = (getattr(contacts, f"rigid_contact_{attr}{side}") for side in range(2))
            x, y = a0.numpy(), a1.numpy()
            x[idx], y[idx] = y[idx].copy(), x[idx].copy()
            a0.assign(x)
            a1.assign(y)
        normals = contacts.rigid_contact_normal.numpy()
        normals[idx] *= -1.0
        contacts.rigid_contact_normal.assign(normals)
        solver.step(a, z, ctrl, contacts, 1.0 / 240)
        with wp.ScopedCapture(device=m.device) as capture:
            solver.step(a, z, ctrl, contacts, 1.0 / 240)
        wp.capture_launch(capture.graph)
        solver.check_constraint_capacity()
        self.assertEqual(solver._grid_coloring.islands.starts.numpy()[0], 32)
        self.assertEqual(solver._grid_coloring.groups.numpy()[0], pair_count)
        delta = z.body_qd.numpy().reshape(32, 36, 6) - velocities
        self.assertTrue(np.all(delta[1::2, 1:, 2] > 0.0))
        self.assertTrue(np.all(delta[1::2, 1:, 0] < 0.0))
        impulse = m.body_mass.numpy().reshape(32, 36, 1) * delta[:, :, :3]
        # Each island conserves momentum up to float32 rounding, which grows
        # with the 36 bodies summed and with the island's total impulse.
        total = np.abs(impulse).sum(axis=(1, 2))[:, None]
        bound = np.broadcast_to(36 * np.finfo(np.float32).eps * total, (32, 3))
        imbalance = np.abs(impulse.sum(axis=1))
        np.testing.assert_array_less(imbalance, bound)

        reference = m.state()
        SolverSteel(m, **options).step(a, reference, ctrl, contacts, 1.0 / 240)
        expected = reference.body_qd.numpy().reshape(32, 36, 6)
        actual = z.body_qd.numpy().reshape(32, 36, 6)
        np.testing.assert_allclose(actual[4::2], expected[4::2], atol=1.0e-6)
        self.assertGreater(np.max(np.abs(actual[2] - expected[2])), 1.0e-5)
        self.assertGreater(np.max(np.abs(actual[0] - expected[0])), 1.0e-5)
        self.assertGreater(delta[0, 1, 2], 0.0)
        self.assertLess(delta[0, 1, 0], 0.0)
        self.assertGreater(np.max(np.abs(actual[1::2] - expected[1::2])), 1.0e-5)

        # Islands above the job limit fall back to the global colors for every island.
        solver = SolverSteel(m, parallel_contact_rows=True, **options)
        solver._grid_coloring.island_limit = 1
        fallback = m.state()
        solver.step(a, fallback, ctrl, contacts, 1.0 / 240)
        with wp.ScopedCapture(device=m.device) as capture:
            solver.step(a, fallback, ctrl, contacts, 1.0 / 240)
        wp.capture_launch(capture.graph)
        self.assertEqual(solver._grid_coloring.large_island.numpy()[0], 1)
        # The global passes still split the long pair of island 0, which shares its block with island 1.
        actual = fallback.body_qd.numpy().reshape(32, 36, 6)
        np.testing.assert_allclose(actual[2:], expected[2:], atol=1.0e-6)
        self.assertTrue(np.all(np.isfinite(actual)))

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_sparse_grid_replay(self):
        """Replay a fixed grid as the active contact set changes."""
        b = newton.ModelBuilder()
        b.default_shape_cfg.gap = 0.002
        for i in range(1024):
            pose = wp.transform(wp.vec3(0.5 * (i % 32), 0.5 * (i // 32), 0.1), wp.quat_identity())
            b.add_shape_sphere(b.add_body(xform=pose), radius=0.1)
        b.add_ground_plane()
        m = b.finalize(device="cuda:0")
        pipeline = newton.CollisionPipeline(m, broad_phase="sap", rigid_contact_max=32768)
        m.rigid_contact_max = 32768
        s = SolverSteel(
            m,
            articulated_contact_response="propagation",
            solve_mode="colored",
            propagation_constraint_max=131072,
            propagation_grouped_pairs=True,
            articulation_constraint_max=32,
            iterations=2,
            contact_hertz=20.0,
        )
        # Grid sweeps read rows directly and collect at most one unit per contact.
        self.assertIsNone(getattr(s, "_color_unit_payload", None))
        self.assertIsNone(getattr(s, "_color_unit_meta", None))
        self.assertEqual(s._color_world_row_order.size, m.rigid_contact_max)
        self.assertEqual(s._propagation_body_response.ptr, s._mf_body_Hinv.ptr)
        self.assertEqual(s._propagation_body_response_split.ptr, s._mf_body_Hinv.ptr)
        self.assertIsNone(getattr(s, "_propagation_tree_U", None))
        a, z = m.state(), m.state()
        ctrl = m.control()
        contacts = pipeline.contacts()

        def step():
            pipeline.collide(a, contacts)
            s.step(a, z, ctrl, contacts, 1.0 / 240)

        step()
        with wp.ScopedCapture(device=m.device) as capture:
            step()
        for height in (0.1, 1.0, 0.1):
            xyz = a.body_q.numpy()
            xyz[::2, 2] = height
            a.body_q.assign(xyz)
            q = a.joint_q.numpy().reshape(-1, 7)
            q[::2, 2] = height
            a.joint_q.assign(q.ravel())
            wp.capture_launch(capture.graph)
            s.check_constraint_capacity()
            vz = z.body_qd.numpy()[:, 2]
            np.testing.assert_allclose(vz[1::2], -9.81 / 240 / (1 + 2 * np.pi * 20 / 240) ** 2, atol=2e-6)
            if height > 0.1:
                np.testing.assert_allclose(vz[::2], -9.81 / 240, atol=2e-6)
            else:
                np.testing.assert_array_equal(vz[::2], vz[1::2])
