# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise large-world Steel contact and standalone joint paths."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.constraint_schedule import (
    color_constraints,
    constraint_islands,
    get_constraint_coloring_kernel,
)
from newton._src.solvers.grid_coloring import GridColoring
from newton._src.solvers.islands import IslandRuns
from newton.solvers import SolverSteel
from newton.solvers.experimental import slots


@wp.kernel(enable_backward=False)
def _claim(pool: slots.SlotPool, rows: wp.array[slots.SlotHandle]):
    i = wp.tid()
    rows[i] = slots.acquire(pool)


@wp.kernel(enable_backward=False)
def _remove(pool: slots.SlotPool, handles: wp.array[slots.SlotHandle], result: wp.array[bool]):
    for i in range(3):
        if handles[i].row == 1:
            result[0] = slots.release(pool, handles[i])
            result[1] = slots.release(pool, handles[i])
            result[2] = slots.is_live(pool, handles[i])


@wp.kernel(enable_backward=False)
def _claim_pairs(pool: slots.SlotPool, handles: wp.array[slots.SlotHandle], ok: wp.array[bool]):
    i = wp.tid()
    ok[i] = slots.acquire_many(pool, 2, handles, 2 * i)


@wp.kernel(enable_backward=False)
def _toggle(pool: slots.SlotPool, saved: wp.array[slots.SlotHandle], requested: wp.array[bool]):
    if requested[0]:
        if not slots.is_live(pool, saved[0]):
            saved[0] = slots.acquire(pool)
    else:
        slots.release(pool, saved[0])


class TestSteelLargeWorld(unittest.TestCase):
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
        a, z = m.state(), m.state()
        solver.step(a, z, None, None, 0.01)
        np.testing.assert_allclose(z.body_qd.numpy()[1:, 2], -0.0981, atol=1e-5)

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
        for ratio in (-0.1, np.inf, np.nan):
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

    def test_local_joint(self):
        """Transfer a load through a standalone D6 hinge without changing free-body ownership."""
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a = b.add_body()
        c = b.add_body()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        b.add_joint_d6(a, c, angular_axes=[b.JointDofConfig(axis=(0.0, 0.0, 1.0))])
        m = b.finalize(device="cpu")
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=True)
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

    def test_driven_attachment(self):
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
        s = SolverSteel(m, articulated_contact_response="propagation", local_d6=True)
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

    def test_endpoint_islands(self):
        """Components must remain deterministic and separate across color boundaries."""
        rng = np.random.default_rng(365)
        sizes = (1536, 1024, 512)
        count = sum(sizes)
        nodes = 2048
        ids = rng.permutation(count).astype(np.int32)
        edges = rng.integers(0, nodes, (count, 2), dtype=np.int32)
        edges[::4, 0] = -1
        edges[1::5, 0] = 0
        batches = []
        expected = []
        start = 0
        for n in sizes:
            batches.append((start, n))
            pairs = edges[ids[start : start + n]]
            roots = constraint_islands(pairs)
            groups = {}
            for i, (_, right) in enumerate(pairs, start):
                groups.setdefault(roots[right], []).append(i)
            expected.extend((group[0], job) for group in groups.values() for job in group)
            start += n
        for device in wp.get_devices():
            with self.subTest(device=device):
                schedule = IslandRuns(count, nodes, device)
                inputs = [wp.array(a, dtype=int, device=device) for a in (ids, edges[:, 0], edges[:, 1])]
                schedule.build(*inputs, batches)
                keys = schedule.keys.numpy()[:count]
                order = schedule.order.numpy()[:count]
                np.testing.assert_array_equal(np.column_stack((keys >> 32, order)), expected)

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
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=True, iterations=32)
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
        np.testing.assert_array_equal(m.joint_enabled.numpy()[-3:], False)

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
                solver = SolverSteel(m, local_d6=True, articulated_contact_response="propagation")
                state, out = m.state(), m.state()
                forces = np.zeros((3, 6), np.float32)
                forces[2, 5] = 1.0
                state.body_f.assign(forces)
                targets = wp.full(m.joint_count, wp.vec2i(link, 2), dtype=wp.vec2i, device=device)
                status = solver.set_local_joint_endpoints(state, targets)
                self.assertTrue(status.numpy()[j])
                solver.step(state, out, None, None, 0.01)
                speed = 0.01 / m.body_inertia.numpy()[[link, 2], 2, 2].sum()
                np.testing.assert_allclose(out.body_qd.numpy()[:, 5], [speed, 0.0, speed], rtol=1e-3)
                angle = state.joint_q.numpy().copy()
                angle[-1] = 4.0 * np.pi
                state.joint_q.assign(angle)
                mask = wp.array([True, True, False], dtype=bool, device=device)
                solver.set_articulation_activity(state, mask)
                self.assertFalse(m.joint_enabled.numpy()[j])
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
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=True)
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
        solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=True)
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

    def test_runtime_membership(self):
        b = newton.ModelBuilder()
        b.default_shape_cfg.gap = 0.005
        for height in (0.1, 0.299):
            body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity()))
            b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        b.add_ground_plane()
        m = b.finalize(device="cpu")
        s = SolverSteel(m, articulated_contact_response="propagation")
        a, z = m.state(), m.state()
        pipe = newton.CollisionPipeline(m, broad_phase="sap")
        contacts = pipe.contacts()
        pipe.collide(a, contacts)
        self.assertGreater(contacts.rigid_contact_count.numpy()[0], 0)
        s.step(a, z, None, contacts, 0.01)
        active = wp.array([False, True], dtype=bool, device=m.device)
        s.set_articulation_activity(a, active)
        pipe.collide(a, contacts)
        self.assertEqual(contacts.rigid_contact_count.numpy()[0], 0)
        s.step(a, z, None, contacts, 0.01)
        np.testing.assert_allclose(z.body_qd.numpy()[:, 2], [0.0, -0.0981], atol=1e-5)
        a.joint_q.numpy()[0] = 10.0
        active.fill_(True)
        s.set_articulation_activity(a, active)
        pipe.collide(a, contacts)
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
        b = newton.ModelBuilder()
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
        b.add_shape_sphere(body, radius=0.1, cfg=b.ShapeConfig(collision_group=7))
        b.add_ground_plane(cfg=b.ShapeConfig(collision_group=7))
        m = b.finalize(device="cuda:0")
        pipe = newton.CollisionPipeline(m, broad_phase="sap", contact_matching="latest")
        contacts = pipe.contacts()
        solver = SolverSteel(
            m, articulated_contact_response="propagation", solve_mode="colored", contact_warmstart=True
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
            solver.set_articulation_activity(state, active)
            pipe.collide(state, contacts)
            solver.step(state, out, ctrl, contacts, 0.01)
        for present in (False, False, True, True, False, True):
            requested.fill_(present)
            wp.capture_launch(capture.graph)
            self.assertEqual(active.numpy()[0], present)
            self.assertEqual(m.shape_collision_group.numpy()[0], 7 if present else 0)
            self.assertEqual(contacts.rigid_contact_count.numpy()[0], int(present))
            if not present:
                np.testing.assert_array_equal(out.body_qd.numpy(), state.body_qd.numpy())

    def test_pool(self):
        for device in wp.get_devices():
            with self.subTest(device=device):
                pool = slots.TemplatePool(1, 2, device)
                active = wp.ones(3, dtype=bool, device=device)
                rows = wp.empty(3, dtype=slots.SlotHandle, device=device)
                next_row = wp.empty(1, dtype=slots.SlotHandle, device=device)
                result = wp.empty(3, dtype=bool, device=device)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), [True, False, False])
                wp.launch(_claim, dim=3, inputs=[pool.data, rows], device=device)
                np.testing.assert_array_equal(np.sort(rows.numpy()["row"]), [-1, 1, 2])
                wp.launch(_remove, dim=1, inputs=[pool.data, rows, result], device=device)
                np.testing.assert_array_equal(result.numpy(), [True, False, False])
                wp.launch(_claim, dim=1, inputs=[pool.data, next_row], device=device)
                self.assertEqual(next_row.numpy()["row"][0], -1)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), [True, False, True])
                wp.launch(_claim, dim=1, inputs=[pool.data, next_row], device=device)
                self.assertEqual(next_row.numpy()["row"][0], 1)
                # Neither a duplicate release nor a stale handle may remove the new occupant.
                wp.launch(_remove, dim=1, inputs=[pool.data, rows, result], device=device)
                np.testing.assert_array_equal(result.numpy(), False)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), True)

    def test_atomic_reservations(self):
        """An oversubscribed batch cannot take the last slot away from a smaller request."""
        for device in wp.get_devices():
            with self.subTest(device=device):
                pool = slots.TemplatePool(0, 17, device)
                handles = wp.zeros(32, dtype=slots.SlotHandle, device=device)
                ok = wp.empty(16, dtype=bool, device=device)
                wp.launch(_claim_pairs, dim=16, inputs=[pool.data, handles, ok], device=device)
                accepted = ok.numpy()
                self.assertEqual(accepted.sum(), 8)
                allocated = handles.numpy()["row"].reshape(-1, 2)[accepted]
                np.testing.assert_array_equal(np.sort(allocated.ravel()), np.arange(16))
                wp.launch(_claim, dim=1, inputs=[pool.data, handles], device=device)
                self.assertEqual(handles.numpy()["row"][0], 16)
                active = wp.empty(17, dtype=bool, device=device)
                pool.commit(active)
                np.testing.assert_array_equal(active.numpy(), True)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_capture_grasp(self):
        b = newton.ModelBuilder()
        body = b.add_body()
        b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        b.add_joint_d6(-1, body, linear_axes=[], angular_axes=[])
        m = b.finalize(device="cuda:0")
        solver = SolverSteel(m, local_d6=True, articulated_contact_response="propagation", solve_mode="colored")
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

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_dynamic_coloring(self):
        device = wp.get_device("cuda:0")
        n = 1536
        stride = 2048
        entries = 514
        kernel = get_constraint_coloring_kernel(stride, entries, 256, stride, device.arch)

        def ints(size):
            return wp.zeros(size, dtype=int, device=device)

        count = wp.array([n], dtype=int, device=device)
        order, colors, slots, rows, offsets, sorted_ids = [
            ints(size) for size in (stride, stride, stride, stride, entries, stride)
        ]
        previous = wp.zeros(stride + 1, dtype=wp.vec4i, device=device)
        masks = ints(16 * stride)
        rng = np.random.default_rng(42)
        for shift in (0, 0, 1, 1, 2, 2):
            ids = np.arange(n, dtype=np.int32)
            a = ids % 512
            b = 512 + (ids + shift * (ids // 512)) % 512
            if shift == 2:
                b[:600] = 1024
            perm = rng.permutation(n)
            inputs = [wp.array(arr[perm], dtype=int, device=device) for arr in (ids, a, b, np.ones(n, dtype=np.int32))]
            wp.launch_tiled(
                kernel,
                dim=[1],
                inputs=[1, count, *inputs, masks, order, colors, slots, rows, offsets, sorted_ids, previous],
                block_dim=256,
                device=device,
            )
            expected = color_constraints(zip(a.tolist(), b.tolist(), strict=True))
            reference = np.empty(n, dtype=int)
            for color, group in enumerate(expected):
                reference[group] = min(color, entries - 2)
            np.testing.assert_array_equal(colors.numpy()[:n], reference[perm])
            np.testing.assert_array_equal(sorted_ids.numpy()[:n], np.argsort(reference, kind="stable"))
            np.testing.assert_array_equal(np.diff(offsets.numpy()), np.bincount(reference, minlength=entries - 1))
            np.testing.assert_array_equal(slots.numpy()[sorted_ids.numpy()[:n]], ids)

    def test_local_slider_stops(self):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a = b.add_body()
        c = b.add_body()
        for body in (a, c):
            b.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        axis = b.JointDofConfig(axis=(1.0, 0.0, 0.0), limit_lower=-0.002, limit_upper=0.002, velocity_limit=0.15)
        b.add_joint_d6(a, c, linear_axes=[axis])
        m = b.finalize(device="cpu")
        solver = SolverSteel(
            m,
            local_d6=True,
            articulated_contact_response="propagation",
            enable_joint_velocity_limits=True,
            enable_joint_limits=True,
        )
        ctrl = m.control()
        ctrl.joint_f.numpy()[-1] = 50.0
        first, second = m.state(), m.state()
        for expected in (0.0015, 0.002, 0.002):
            solver.step(first, second, ctrl, None, 0.01)
            self.assertAlmostEqual(second.joint_q.numpy()[-1], expected, places=6)
            self.assertAlmostEqual(second.body_q.numpy()[:, 0].sum(), 0.0, places=6)
            first, second = second, first

    def test_redundant_hinge(self):
        # A float32 frame mismatch must not turn a duplicate planar hinge into a motor.
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a, c = b.add_link(), b.add_link()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        b.add_articulation(
            [b.add_joint_revolute(-1, a, axis=newton.Axis.Z), b.add_joint_revolute(a, c, axis=newton.Axis.Z)]
        )
        tilt = wp.transform(wp.vec3(), wp.quat(1.0e-7, 1.0e-7, 0.0, 1.0))
        b.add_joint_revolute(a, c, axis=newton.Axis.Z, parent_xform=tilt)
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=True)
                first, second = m.state(), m.state()
                solver.step(first, second, None, None, 1 / 480)
                np.testing.assert_allclose(second.body_qd.numpy(), 0.0, atol=1.0e-5)

    def test_tree_closure(self):
        # Lock the inner rotation in a two-link chain. The joint reaction cannot
        # change the combined angular momentum about the common center.
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        a = b.add_link()
        c = b.add_link()
        for body in (a, c):
            b.add_shape_sphere(body, radius=0.1)
        b.add_articulation(
            [b.add_joint_revolute(-1, a, axis=(0.0, 0.0, 1.0)), b.add_joint_revolute(a, c, axis=(0.0, 0.0, 1.0))]
        )
        b.add_joint_d6(a, c, linear_axes=[], angular_axes=[])
        for device in wp.get_devices():
            with self.subTest(device=device):
                m = b.finalize(device=device)
                solver = SolverSteel(m, articulated_contact_response="propagation", local_d6=True)
                first, second = m.state(), m.state()
                load = np.zeros((2, 6), dtype=np.float32)
                load[1, 5] = 1.0
                first.body_f.assign(load)
                solver.step(first, second, None, None, 0.01)
                expected = 0.01 / m.body_inertia.numpy()[:, 2, 2].sum()
                np.testing.assert_allclose(second.body_qd.numpy()[:, 5], expected, rtol=1e-4)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_grid_schedule(self):
        device = wp.get_device("cuda:0")
        capacity = 4096
        # Exercise both branches of the captured 64-round cutoff.
        cap = 96
        rng = np.random.default_rng(713)
        ids = np.arange(capacity, dtype=np.int32)
        a = rng.integers(0, 512, capacity, dtype=np.int32)
        b = rng.integers(512, 1024, capacity, dtype=np.int32)
        b[::3] = -1
        a[:100] = 42
        widths = rng.integers(1, 7, capacity, dtype=np.int32)
        g = GridColoring(capacity, 1024, cap, device, longest_first=True)
        arrays = [wp.array(arr, dtype=int, device=device) for arr in ([capacity], ids, a, b, widths)]
        outputs = [wp.zeros(n, dtype=int, device=device) for n in [capacity, capacity, capacity, cap + 2, capacity]]
        g.build(*arrays, *outputs)
        original = outputs[-1].numpy().copy()
        with wp.ScopedCapture(device=device) as capture:
            g.build(*arrays, *outputs)
        for n in (capacity, 0, 119, capacity):
            perm = rng.permutation(capacity)
            arrays[0].fill_(n)
            for buf, arr in zip(arrays[1:], (ids, a, b, widths), strict=True):
                buf.assign(arr[perm])
            wp.capture_launch(capture.graph)
            colors, slots, starts, offsets, order = [buf.numpy() for buf in outputs]
            self.assertEqual(offsets[0], 0)
            self.assertEqual(offsets[-1], n)
            if n == capacity:
                np.testing.assert_array_equal(order, original)
                self.assertGreater(n - offsets[-2], 0)
            indices = perm[:n]
            np.testing.assert_array_equal(order[:n], indices[np.lexsort((indices, -widths[indices], colors[:n]))])
            np.testing.assert_array_equal(starts[:n], np.cumsum(widths[order[:n]]) - widths[order[:n]])
            np.testing.assert_array_equal(slots[order[:n]], starts[:n])
            for start, end in itertools.pairwise(offsets[: cap + 1]):
                group = order[start:end]
                nodes = np.concatenate((a[group], b[group]))
                writable = nodes[nodes >= 0]
                self.assertEqual(len(np.unique(writable)), len(writable))

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_grouped_schedule(self):
        """Check variable widths, reversed pairs, read-only endpoints, replay and serial overflow."""
        device = wp.get_device("cuda:0")
        cap = 2
        pairs = [(0, 1), (-1, 0), (1, 0), (2, 0), (1, 2), (-1, 0), (0, 1), (0, 1)]
        ids = np.arange(len(pairs), dtype=np.int32)
        left, right = np.array(pairs, dtype=np.int32).T
        widths = np.array([1, 3, 1, 1, 3, 1, 3, 1], dtype=np.int32)
        g = GridColoring(len(ids), 3, cap, device, group_pairs=True)
        n = wp.zeros(1, dtype=int, device=device)
        inputs = [wp.zeros(len(ids), dtype=int, device=device) for _ in range(4)]
        outputs = [wp.zeros(k, dtype=int, device=device) for k in (8, 8, 8, cap + 2, 8)]
        g.build(n, *inputs, *outputs)
        with wp.ScopedCapture(device=device) as capture:
            g.build(n, *inputs, *outputs)
        for perm in (ids, ids[:0], ids[::2], ids[::-1]):
            n.fill_(len(perm))
            for buf, arr in zip(inputs, (ids, left, right, widths), strict=True):
                buf.assign(np.resize(arr[perm], len(ids)))
            wp.capture_launch(capture.graph)
            _, slots, starts, offsets, order = [a.numpy() for a in outputs]
            members = g.members.numpy()
            unique = sorted({pairs[i] for i in perm})
            self.assertEqual(offsets[-1], len(unique))
            if len(perm) == len(ids):
                self.assertGreater(offsets[-1], offsets[-2])
            row = 0
            seen = set()
            for k in range(len(unique)):
                self.assertEqual(starts[k], row)
                pair = pairs[members[order[k]]]
                self.assertNotIn(pair, seen)
                seen.add(pair)
                for item in sorted(i for i in perm if pairs[i] == pair):
                    self.assertEqual(slots[item], row)
                    row += widths[item]
            self.assertEqual(seen, set(unique))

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
        results = []
        for rows in (32768, 131072):
            solver = SolverSteel(
                m,
                articulated_contact_response="propagation",
                solve_mode="colored",
                propagation_constraint_max=rows,
                articulation_constraint_max=32,
                iterations=4,
            )
            out = m.state()
            solver.step(a, out, None, contacts, 1.0 / 240)
            solver.check_constraint_capacity()
            results.append(out.body_qd.numpy())
        self.assertLess(results[0][:, 0].max(), 1.0)
        np.testing.assert_allclose(results[0], results[1], atol=2e-5, rtol=1e-5)
        self.assertEqual(solver._color_world_offsets.numpy()[-1], m.body_count)

    @unittest.skipUnless(wp.get_cuda_device_count(), "Requires CUDA")
    def test_sparse_grid_replay(self):
        # Reserve room for bursts, then change contact membership at fixed graph size.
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
            articulation_constraint_max=32,
            iterations=2,
            contact_hertz=20.0,
        )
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
