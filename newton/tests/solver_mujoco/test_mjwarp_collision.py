# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo Warp collision regressions adapted to Newton-generated contacts.

Upstream MuJoCo Warp revision d3c196cf5ca7d3a6c0eb7549b8c733319f982c5a.
The fixture file identifies the source test for each imported MJCF scene.
"""

import unittest
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, requires

_FIXTURES = Path(__file__).resolve().parents[1] / "assets" / "mjwarp_collision.xml"


def _has_distinct_matches(matches):
    """Find a distinct reference contact for every Newton contact."""
    assigned = {}

    def assign(contact, visited):
        for reference in np.flatnonzero(matches[contact]):
            if reference in visited:
                continue
            visited.add(reference)
            if reference not in assigned or assign(assigned[reference], visited):
                assigned[reference] = contact
                return True
        return False

    return all(assign(contact, set()) for contact in range(len(matches)))


def _builder(xml=None):
    builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
    builder.default_shape_cfg.gap = 0.0
    if xml is not None:
        builder.add_mjcf(xml)
    return builder


@unittest.skipUnless(wp.is_cuda_available(), "Requires CUDA")
@requires(*MUJOCO_MODULES)
class TestMuJoCoWarpCollision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = ET.parse(_FIXTURES).getroot()

    def _step(
        self, builder, *, broad_phase="explicit", velocities=None, speculative=False, reduce_contacts=True, dt=0.001
    ):
        model = builder.finalize(device="cuda:0")
        solver = SolverMuJoCo(
            model,
            use_mujoco_contacts=False,
            use_speculative_contacts=speculative,
            integrator="euler",
            nconmax=64,
            njmax=256,
        )
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase=broad_phase,
            reduce_contacts=reduce_contacts,
            speculative_contact_gap_max=0.6 if speculative else 0.0,
        )
        state, next_state = model.state(), model.state()
        if velocities is not None:
            state.joint_qd.assign(np.asarray(velocities, dtype=np.float32).ravel())
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts, dt=dt)
        solver.step(state, next_state, model.control(), contacts, dt)

        data = solver.mjw_data
        count = int(data.nacon.numpy()[0])
        self.assertEqual(count, int(contacts.rigid_contact_count.numpy()[0]))
        self.assertLess(count, data.naconmax)
        self.assertTrue(np.isfinite(next_state.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(next_state.joint_qd.numpy()).all())
        dist = data.contact.dist.numpy()[:count]
        pos = data.contact.pos.numpy()[:count]
        normals = data.contact.frame.numpy()[:count, 0]
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=2e-5)
        self.assertTrue(np.isfinite(dist).all())
        self.assertTrue(np.isfinite(pos).all())
        return solver, next_state, dist, pos, normals

    def _reference(self, xml):
        import mujoco

        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        return data

    def _check_fixture_group(self, group):
        cases = self.fixtures.findall(f"./suite[@name='{group}']/case")
        self.assertTrue(cases, f"No collision fixtures in {group}")
        batches = defaultdict(list)
        for case in cases:
            with self.subTest(case=case.attrib["name"]):
                xml = ET.tostring(case.find("mujoco"), encoding="unicode")
                world = _builder(xml)
                if case.get("hull") == "true":
                    world.approximate_meshes(raise_on_failure=True)
                # MuJoCo Warp can share a solver across these poses when the topology matches.
                layout = (
                    world.body_count,
                    tuple(zip(world.joint_type, world.joint_parent, world.joint_child, strict=True)),
                    tuple(zip(world.shape_body, world.shape_type, strict=True)),
                )
                batches[layout].append((case, xml, world))

        for fixtures in batches.values():
            with self.subTest(batch=fixtures[0][0].attrib["name"]):
                builder = _builder()
                for _, _, world in fixtures:
                    builder.add_world(world)
                solver, _, dist, pos, normals = self._step(builder)
                worlds = solver.mjw_data.contact.worldid.numpy()[: len(dist)]
                for world, (case, xml, _) in enumerate(fixtures):
                    with self.subTest(case=case.attrib["name"]):
                        select = worlds == world
                        self._check_fixture(case, self._reference(xml), dist[select], pos[select], normals[select])

    def _check_fixture(self, case, ref, dist, pos, normals):
        if "count" in case.attrib:
            self.assertEqual(len(dist), int(case.attrib["count"]))
        self.assertEqual(bool(len(dist)), bool(ref.ncon))
        if len(dist) == 0:
            return
        atol = float(case.get("atol", "5e-5"))
        np.testing.assert_allclose(dist.min(), ref.contact.dist.min(), atol=atol, rtol=0)
        check = case.get("check")
        if check == "depth":
            return

        # Compare normals independently of collider and geom ordering.
        ref_normals = ref.contact.frame[:, :3]
        agreement = np.abs(normals @ ref_normals.T)
        np.testing.assert_allclose(agreement.max(axis=1), 1.0, atol=2e-3, rtol=0)
        if check == "side_witness":
            self._check_cylinder_box_side_witnesses(case, dist, pos, normals, atol)
        if check in ("manifold", "manifold_subset"):
            if check == "manifold":
                self.assertEqual(len(dist), ref.ncon)
            # Some box-margin fixtures have more reference contacts than Newton emits.
            distance_error = np.abs(dist[:, None] - ref.contact.dist)
            position_error = np.linalg.norm(pos[:, None] - ref.contact.pos, axis=2)
            matches = (distance_error <= atol) & (position_error <= 4 * atol) & (agreement >= 0.998)
            self.assertTrue(_has_distinct_matches(matches), f"No one-to-one contact pairing:\n{matches}")

    def _check_cylinder_box_side_witnesses(self, case, dist, pos, normals, atol):
        cylinder = case.find("./mujoco/worldbody/geom")
        box = case.find("./mujoco/worldbody/body/geom")
        radius, half_height = np.fromstring(cylinder.attrib["size"], sep=" ")
        box_center = np.fromstring(box.attrib["pos"], sep=" ")
        box_half_size = np.fromstring(box.attrib["size"], sep=" ")

        # Orient the normals from the box's +X face toward the cylinder.
        half_delta = 0.5 * dist[:, None] * normals * np.sign(normals[:, :1])
        box_witnesses = pos - half_delta - box_center
        cylinder_witnesses = pos + half_delta
        np.testing.assert_allclose(box_witnesses[:, 0], box_half_size[0], atol=atol, rtol=0)
        self.assertTrue((np.abs(box_witnesses[:, 1:]) <= box_half_size[1:] + atol).all())
        np.testing.assert_allclose(np.linalg.norm(cylinder_witnesses[:, :2], axis=1), radius, atol=atol, rtol=0)
        overlap = (
            max(-half_height, box_center[2] - box_half_size[2]),
            min(half_height, box_center[2] + box_half_size[2]),
        )
        np.testing.assert_allclose(np.sort(cylinder_witnesses[:, 2]), overlap, atol=atol, rtol=0)

    @requires("scipy")
    def test_collision_driver_fixtures(self):
        """Check primitive, convex, plane, and heightfield contacts from the upstream driver suite."""
        self._check_fixture_group("driver")

    @requires("scipy")
    def test_gjk_fixtures(self):
        """Check convex witnesses and symmetric triangle-mesh depth using upstream GJK poses."""
        self._check_fixture_group("gjk")

    def test_box_box_poses(self):
        """Check hand-authored box contact poses, including shallow contacts and near-parallel axes."""
        self._check_fixture_group("box_box")

    def test_broadphase_margin(self):
        """Admit a separated sphere pair only when its two contact envelopes reach."""
        # MuJoCo Warp broadphase_test.py::BroadphaseTest.test_broadphase_margin.
        for broad_phase in ("nxn", "sap", "explicit"):
            for gap0, gap1, expected in (
                (0.0, 0.0, 0),
                (0.0, 0.011, 1),
                (0.011, 0.0, 1),
                (0.00999, 0.0, 0),
                (0.0, 0.00999, 0),
                (0.00999, 0.00999, 1),
            ):
                with self.subTest(broad_phase=broad_phase, gaps=(gap0, gap1)):
                    builder = _builder()
                    for x, gap in ((0.0, gap0), (0.21, gap1)):
                        body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0)))
                        builder.add_shape_sphere(body, radius=0.1, cfg=builder.ShapeConfig(margin=0.0, gap=gap))
                    _, _, dist, pos, normals = self._step(builder, broad_phase=broad_phase)
                    self.assertEqual(len(dist), expected)
                    if expected:
                        np.testing.assert_allclose(dist, [0.01], atol=1e-7)
                        np.testing.assert_allclose(pos, [[0.105, 0.0, 0.0]], atol=1e-7)
                        np.testing.assert_allclose(np.abs(normals), [[1, 0, 0]], atol=1e-7)

    def test_contact_exclude(self):
        """Carry the two unfiltered pairs of a three-body overlap into MuJoCo Warp."""
        # MuJoCo Warp collision_driver_test.py::CollisionTest.test_contact_exclude.
        xml = """
        <mujoco>
          <worldbody>
            <body name="body1"><freejoint/><geom type="sphere" size=".1"/></body>
            <body name="body2"><freejoint/><geom type="sphere" size=".1"/></body>
            <body name="body3"><freejoint/><geom type="sphere" size=".1"/></body>
          </worldbody>
          <contact><exclude body1="body1" body2="body2"/></contact>
        </mujoco>
        """
        builder = _builder(xml)
        solver, _, dist, _, _ = self._step(builder)
        self.assertEqual(len(dist), 2)
        pairs = np.sort(solver.mjw_data.contact.geom.numpy()[: len(dist)], axis=1)
        mapping = solver.newton_shape_to_mjc_geom.numpy()
        self.assertEqual({tuple(pair) for pair in pairs}, {tuple(sorted(mapping[[i, 2]])) for i in (0, 1)})
        np.testing.assert_allclose(dist, [-0.2, -0.2], atol=1e-7)

    def _check_sphere_capsule_scale(self, scale, *, missing_contacts=()):
        for x, y in ((0, 0.15), (1, 0.15), (1.1, 0.1), (0, 0.3)):
            with self.subTest(scale=scale, center=(x, y)):
                builder = _builder()
                cfg = builder.ShapeConfig(margin=0.0, gap=0.0)
                builder.add_shape_capsule(
                    -1,
                    xform=wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2)),
                    radius=0.1 * scale,
                    half_height=scale,
                    cfg=cfg,
                )
                body = builder.add_body(
                    xform=wp.transform(wp.vec3(x * scale, y * scale, 0.0)),
                    mass=1.0,
                    inertia=wp.mat33(1, 0, 0, 0, 1, 0, 0, 0, 1),
                )
                builder.add_shape_sphere(body, radius=0.1 * scale, cfg=cfg)
                _, _, dist, pos, normals = self._step(builder)
                axis_point = np.array([min(x, 1), 0.0, 0.0])
                center = np.array([x, y, 0.0])
                delta = center - axis_point
                length = np.linalg.norm(delta)
                if (x, y) in missing_contacts:
                    self.assertEqual(len(dist), 0, "Millimeter-scale contact recovered; remove the known-defect check")
                    continue
                self.assertEqual(len(dist), int(length < 0.2))
                if len(dist):
                    np.testing.assert_allclose(dist, [(length - 0.2) * scale], atol=2e-6 * scale)
                    np.testing.assert_allclose(pos, [0.5 * (center + axis_point) * scale], atol=2e-6 * scale)
                    np.testing.assert_allclose(np.abs(normals), [np.abs(delta / length)], atol=2e-5)

    def test_sphere_capsule_scale(self):
        """Check analytic sphere-capsule distances and witnesses at the upstream unit scale."""
        # MuJoCo Warp collision_driver_test.py::CollisionTest.test_sphere_capsule_scale.
        self._check_sphere_capsule_scale(1.0)

    def test_sphere_capsule_millimeter_scale(self):
        """Track the missing sphere-capsule contacts at millimeter scale."""
        # MuJoCo Warp collision_driver_test.py::CollisionTest.test_sphere_capsule_scale.
        # The segment-projection epsilon drops contacts at these overlapping poses.
        self._check_sphere_capsule_scale(0.001, missing_contacts=((0, 0.15), (1, 0.15), (1.1, 0.1)))

    def _parallel_capsule_contacts(self, *, long_first):
        # MuJoCo Warp collision_primitive_core_test.py::CapsuleCapsuleTest.test_parallel_overhang.
        builder = _builder()
        cfg = builder.ShapeConfig(margin=0.0, gap=0.04)
        order = ((0.0, 0.05, 0.5), (0.2, 0.08, 0.25))
        for x, radius, half_height in order if long_first else reversed(order):
            body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0)))
            builder.add_shape_capsule(body, radius=radius, half_height=half_height, cfg=cfg)
        _, _, dist, pos, normals = self._step(builder)
        return dist, pos, normals

    def test_parallel_capsule_short_first(self):
        """Find two parallel witnesses at the ends of the first, shorter capsule."""
        dist, pos, normals = self._parallel_capsule_contacts(long_first=False)
        np.testing.assert_allclose(dist, [0.07, 0.07], atol=1e-6)
        np.testing.assert_allclose(pos[np.argsort(pos[:, 2])], [[0.085, 0, -0.25], [0.085, 0, 0.25]], atol=1e-6)
        np.testing.assert_allclose(np.abs(normals), [[1, 0, 0], [1, 0, 0]], atol=1e-6)

    def test_parallel_capsule_overhang(self):
        """Track the missing overhang contacts when the longer capsule is first."""
        dist, _, _ = self._parallel_capsule_contacts(long_first=True)
        # The first capsule's endpoints lie outside the overlap.
        self.assertEqual(len(dist), 0, "Overhang contact recovered; remove the known-defect check")

    def test_sphere_triangle_features(self):
        """Resolve face, edge, and vertex witnesses and reject out-of-gap candidates."""
        # MuJoCo Warp collision_primitive_core_test.py::SphereTriangleTest.
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
        mesh = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False)
        for center, closest, gap in (
            ((0.5, 0.33, 0.5), (0.5, 0.33, 0.0), 0.35),
            ((0.5, 0.33, 0.1), (0.5, 0.33, 0.0), 0.0),
            ((0.5, -0.3, 0.3), (0.5, 0.0, 0.0), 0.25),
            ((-0.3, -0.3, 0.0), (0.0, 0.0, 0.0), 0.25),
            ((0.5, 0.33, 5e-8), (0.5, 0.33, 0.0), 0.0),
            ((0.5, 0.33, 0.5), (0.5, 0.33, 0.0), 0.01),
            ((0.5, -0.5, 0.0), (0.5, 0.0, 0.0), 0.01),
        ):
            with self.subTest(center=center, gap=gap):
                builder = _builder()
                cfg = builder.ShapeConfig(margin=0.0, gap=gap)
                builder.add_shape_mesh(-1, mesh=mesh, cfg=cfg)
                body = builder.add_body(xform=wp.transform(wp.vec3(*center)))
                builder.add_shape_sphere(body, radius=0.2, cfg=cfg)
                _, _, dist, pos, normals = self._step(builder)
                delta = np.subtract(center, closest)
                length = np.linalg.norm(delta)
                self.assertEqual(len(dist), int(length - 0.2 < 2 * gap))
                if len(dist):
                    normal = delta / length
                    sphere_witness = center - 0.2 * normal
                    np.testing.assert_allclose(dist, [length - 0.2], atol=1e-6)
                    # A near-zero projection uses Newton's fallback normal.
                    if length > 1e-7:
                        np.testing.assert_allclose(pos, [0.5 * (sphere_witness + closest)], atol=1e-6)
                        np.testing.assert_allclose(normals, [normal], atol=1e-6)

    def test_heightfield_sparse_subgrid_worlds(self):
        """Keep contacts on the narrow diagonal of a heightfield in the overlapping world."""
        # MuJoCo Warp collision_driver_test.py::CollisionTest.test_hfield_sparse_subgrid_{contacts,no_overflow}.
        for resolution in (9, 40):
            with self.subTest(resolution=resolution):
                template = _builder(f"""
                    <mujoco>
                      <asset><hfield name="terrain" nrow="{resolution}" ncol="{resolution}" size="1 1 .1 .1"/></asset>
                      <worldbody>
                        <body pos="0 0 .095" euler="0 0 45">
                          <freejoint/><geom type="box" size=".9 .02 .1"/>
                        </body>
                        <geom type="hfield" hfield="terrain"/>
                      </worldbody>
                    </mujoco>
                    """)
                raised = wp.transform(wp.vec3(0.0, 0.0, 1.0))
                builder = _builder()
                builder.add_world(template)
                template.joint_q[:3] = (0.0, 0.0, 1.095)
                template.body_q[0] = raised * template.body_q[0]
                builder.add_world(template)
                with self.assertWarnsRegex(newton.NewtonWarning, "Heightfield-vs-heightfield"):
                    solver, _, dist, pos, normals = self._step(builder)
                self.assertGreaterEqual(len(dist), 4)
                np.testing.assert_array_equal(solver.mjw_data.contact.worldid.numpy()[: len(dist)], 0)
                np.testing.assert_allclose(dist.min(), -0.005, atol=1e-6)
                np.testing.assert_allclose(np.abs(normals[:, 2]), 1.0, atol=1e-6)
                self.assertLess(pos[:, 0].min(), -0.5)
                self.assertGreater(pos[:, 0].max(), 0.5)

    @requires("scipy")
    def test_fast_convex_geoms(self):
        """Arrest six fast convex shapes at a thin support with Newton speculative contacts."""
        # MuJoCo Warp collision_speculative_test.py::CollisionSpeculativeTest.test_high_speed_convex_geoms_no_tunnel.
        xml = """
        <mujoco>
          <option gravity="0 0 0"/>
          <asset><mesh name="octa" vertex=".04 0 0 -.04 0 0 0 .04 0 0 -.04 0 0 0 .04 0 0 -.04"/></asset>
          <worldbody>
            <geom name="wall" type="box" size="3 1 .02"/>
            <body pos="-1.5 0 .25"><freejoint/><geom type="sphere" size=".04" mass="1"/></body>
            <body pos="-.9 0 .25"><freejoint/><geom type="box" size=".04 .04 .04" mass="1"/></body>
            <body pos="-.3 0 .25"><freejoint/><geom type="capsule" size=".03 .02" mass="1"/></body>
            <body pos=".3 0 .25"><freejoint/><geom type="cylinder" size=".04 .04" mass="1"/></body>
            <body pos=".9 0 .25"><freejoint/><geom type="ellipsoid" size=".04 .03 .04" mass="1"/></body>
            <body pos="1.5 0 .25"><freejoint/><geom type="mesh" mesh="octa" mass="1"/></body>
          </worldbody>
        </mujoco>
        """
        builder = _builder(xml)
        velocities = [(0.0, 0.0, -50.0, 0.0, 0.0, 0.0)] * 6
        _, state, dist, _, _ = self._step(builder, velocities=velocities, dt=0.01)
        self.assertEqual(len(dist), 0)
        np.testing.assert_allclose(state.body_q.numpy()[:, 2], -0.25, atol=1e-6)

        solver, state, dist, _, normals = self._step(builder, velocities=velocities, speculative=True, dt=0.01)
        self.assertGreaterEqual(len(dist), 6)
        self.assertTrue((dist > 0).all())
        self.assertTrue((state.body_q.numpy()[:, 2] > 0.02).all())
        self.assertTrue((state.body_q.numpy()[:, 2] < 0.25).all())
        np.testing.assert_allclose(np.abs(normals[:, 2]), 1.0, atol=2e-3)
        np.testing.assert_array_equal(solver.mjw_data.contact.dim.numpy()[: len(dist)], 1)

    def test_broadphase_filterparent(self):
        """Honor parent-child filtering for overlapping bodies with independent slide joints."""
        # MuJoCo Warp broadphase_test.py::BroadphaseTest.test_broadphase_filterparent.
        for filter_parent, expected in (("enable", 0), ("disable", 1)):
            with self.subTest(filter_parent=filter_parent):
                builder = _builder(f"""
                    <mujoco>
                      <option><flag filterparent="{filter_parent}"/></option>
                      <worldbody>
                        <body name="parent">
                          <joint type="slide"/><geom size=".1"/>
                          <body name="child"><joint type="slide"/><geom size=".1"/></body>
                        </body>
                      </worldbody>
                    </mujoco>
                    """)
                _, _, dist, _, _ = self._step(builder, broad_phase="sap")
                self.assertEqual(len(dist), expected)
                np.testing.assert_allclose(dist, [-0.2] * expected, atol=1e-7)

    def test_speculative_moving_box_pair(self):
        """Preserve the contact patch and keep two moving boxes from crossing."""
        # MuJoCo Warp collision_speculative_test.py::CollisionSpeculativeTest.test_moving_pair_and_rotational_sweep.
        builder = _builder("""
            <mujoco>
              <option gravity="0 0 0"/>
              <worldbody>
                <body pos="2 0 .5"><freejoint/><geom type="box" size=".05 .05 .05" mass="100"/></body>
                <body pos="2 0 .8"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
              </worldbody>
            </mujoco>
            """)
        velocities = [(0, 0, -10, 0, 0, 0), (0, 0, -60, 0, 0, 0)]
        _, state, dist, pos, normals = self._step(builder, velocities=velocities, speculative=True, dt=0.01)
        self.assertEqual(len(dist), 4)
        np.testing.assert_allclose(dist, 0.2, atol=1e-6)
        np.testing.assert_allclose(pos[:, 2], 0.65, atol=1e-6)
        np.testing.assert_allclose(np.abs(normals), [[0, 0, 1]] * 4, atol=1e-6)
        height = state.body_q.numpy()[:, 2]
        self.assertGreaterEqual(height[1] - height[0], 0.095)

    def test_speculative_large_world_offset(self):
        """Preserve thin-card collision geometry after translating both boxes by 200 m."""
        # MuJoCo Warp collision_speculative_test.py::CollisionSpeculativeTest.test_large_world_offset_invariance.
        samples = []
        for offset in (0, 200):
            builder = _builder(f"""
                <mujoco>
                  <option gravity="0 0 0"/>
                  <worldbody>
                    <geom type="box" pos="{offset} {offset} {offset}" size=".026 .014 .0032"/>
                    <body pos="{offset} {offset} {offset + 0.00385}" euler=".2 .1 0">
                      <freejoint/><geom type="box" size=".032 .047 .00035" mass=".002"/>
                    </body>
                  </worldbody>
                </mujoco>
                """)
            _, _, dist, pos, normals = self._step(builder, velocities=[(0, 0, -2, 0, 0, 0)], speculative=True, dt=0.008)
            self.assertTrue((dist > 0).all())
            local_pos = pos - offset
            # A refined witness can coincide with a clipped corner.
            corners, indices = np.unique(np.sign(local_pos[:, :2]), axis=0, return_index=True)
            np.testing.assert_array_equal(corners, [[-1, -1], [-1, 1], [1, -1], [1, 1]])
            samples.append((dist[indices], local_pos[indices], normals[indices]))
        (near_dist, near_pos, near_normals), (far_dist, far_pos, far_normals) = samples
        np.testing.assert_allclose(far_dist, near_dist, atol=3e-5)
        np.testing.assert_allclose(far_pos, near_pos, atol=3e-5)
        np.testing.assert_allclose(far_normals, near_normals, atol=1e-5)

    def test_randomized_box_pairs(self):
        """Classify separated, single-contact, and face-contact box poses in independent worlds."""
        # MuJoCo Warp collision_driver_test.py::BoxBoxTest.test_box_box_random.
        rng = np.random.default_rng(12345)
        builder = _builder()
        reference_counts = []
        for world in range(32):
            half_sizes = rng.uniform(0.04, 0.12, size=(2, 3))
            rot0 = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(rng.uniform(-np.pi, np.pi)))
            if world % 2:
                axis = wp.normalize(wp.vec3(*rng.normal(size=3)))
                rot1 = wp.quat_from_axis_angle(axis, float(rng.uniform(-np.pi, np.pi)))
            else:
                rot1 = rot0
            vertical = wp.vec3(0, 0, 1)
            support = sum(
                np.dot(size, np.abs(wp.quat_rotate_inv(rot, vertical)))
                for size, rot in zip(half_sizes, (rot0, rot1), strict=True)
            )
            origin = rng.uniform(-0.2, 0.2, size=3)
            separation = -0.004 if world % 4 < 2 else 0.006
            positions = (origin, origin + np.array([0.0, 0.0, support + separation]))
            bodies = []
            for size, pos, rot in zip(half_sizes, positions, (rot0, rot1), strict=True):
                quaternion = (rot[3], rot[0], rot[1], rot[2])
                bodies.append(
                    f'<body pos="{" ".join(map(str, pos))}" quat="{" ".join(map(str, quaternion))}">'
                    f'<freejoint/><geom type="box" size="{" ".join(map(str, size))}"/></body>'
                )
            if world % 8 >= 4:
                bodies.reverse()
            xml = "<mujoco><worldbody>" + "".join(bodies) + "</worldbody></mujoco>"
            reference_counts.append(self._reference(xml).ncon)
            builder.add_world(_builder(xml))

        solver, _, dist, _, _ = self._step(builder)
        worlds = solver.mjw_data.contact.worldid.numpy()[: len(dist)]
        counts = np.bincount(worlds, minlength=len(reference_counts))
        np.testing.assert_array_equal(counts > 0, np.asarray(reference_counts) > 0)
        for world, count in enumerate(counts):
            if count:
                with self.subTest(world=world):
                    self.assertLessEqual(dist[worlds == world].min(), 0.0)
                    if world % 2 == 0:
                        self.assertEqual(count, 4)
                        np.testing.assert_allclose(dist[worlds == world], -0.004, atol=1e-5)
        self.assertTrue((counts == 0).any())
        self.assertTrue((counts == 1).any())
        self.assertTrue((counts == 4).any())

    def test_box_triangle_symmetry(self):
        """Preserve contact depth and corner witnesses under box symmetry rotations."""
        # MuJoCo Warp collision_primitive_core_test.py::BoxTriangleTest.test_box_contacts_invariant_to_box_symmetry.
        triangle = newton.Mesh([[-1, -1, 0], [1, -1, 0], [0, 1.5, 0]], [0, 1, 2], compute_inertia=False)
        reference_corners = None
        # Use exact half-turn quaternions so the coplanar face stays level.
        for rotation in (wp.quat_identity(), wp.quat(1, 0, 0, 0), wp.quat(0, 0, 1, 0)):
            with self.subTest(rotation=rotation):
                builder = _builder()
                cfg = builder.ShapeConfig(margin=0.0, gap=0.001)
                builder.add_shape_mesh(-1, mesh=triangle, cfg=cfg)
                body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1005), rotation))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
                # Equally deep corners can tie during mesh contact reduction.
                _, _, dist, pos, normals = self._step(builder, reduce_contacts=False)
                self.assertEqual(len(dist), 4)
                np.testing.assert_allclose(dist, 0.0005, atol=1e-6)
                np.testing.assert_allclose(np.abs(pos[:, :2]), 0.1, atol=1e-6)
                corners = {tuple(signs) for signs in np.sign(pos[:, :2])}
                self.assertEqual(len(corners), len(pos), "Duplicate contact corners")
                if reference_corners is None:
                    reference_corners = corners
                else:
                    self.assertSetEqual(corners, reference_corners)
                np.testing.assert_allclose(pos[:, 2], 0.00025, atol=1e-6)
                np.testing.assert_allclose(normals, [[0, 0, 1]] * len(dist), atol=1e-6)

    def test_capsule_triangle_face(self):
        """Measure capsule tip and barrel clearances against a triangle face."""
        # MuJoCo Warp collision_primitive_core_test.py::CapsuleTriangleTest.
        triangle = newton.Mesh([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]], [0, 1, 2], compute_inertia=False)
        for z, half_height, horizontal, gap, expected in (
            (0.5, 0.2, False, 0.22, 0.2),
            (0.2, 0.15, False, 0.0, -0.05),
            (0.2, 0.3, True, 0.12, 0.1),
            (0.5, 0.2, False, 0.01, None),
        ):
            with self.subTest(z=z, horizontal=horizontal, gap=gap):
                builder = _builder()
                cfg = builder.ShapeConfig(margin=0.0, gap=gap)
                builder.add_shape_mesh(-1, mesh=triangle, cfg=cfg)
                angle = np.pi / 2 if horizontal else 0.0
                rot = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)
                body = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.33, z), rot))
                builder.add_shape_capsule(body, radius=0.1, half_height=half_height, cfg=cfg)
                _, _, dist, pos, normals = self._step(builder)
                if expected is None:
                    self.assertEqual(len(dist), 0)
                else:
                    self.assertGreater(len(dist), 0)
                    self.assertAlmostEqual(float(dist.min()), expected, delta=1e-5)
                    deepest = np.argmin(dist)
                    np.testing.assert_allclose(normals[deepest], [0, 0, 1], atol=1e-5)
                    np.testing.assert_allclose(pos[deepest, 2], 0.5 * expected, atol=1e-5)

    def test_speculative_sphere_approach_and_miss(self):
        """Brake on a direct approach and preserve free motion away from or past the wall."""
        # MuJoCo Warp collision_speculative_test.py, direct impact and grazing (line 267).
        dt = 0.01
        for center, velocity, hit in (
            ((0, 0, 0.27), (0, 0, -50), True),
            ((0, 0, 0.27), (0, 0, 50), False),
            ((-0.8, 0, 0.08), (50, 0, 0), False),
        ):
            with self.subTest(center=center, velocity=velocity):
                builder = _builder()
                builder.add_shape_box(-1, hx=0.5, hy=0.5, hz=0.02)
                body = builder.add_body(xform=wp.transform(wp.vec3(*center)))
                builder.add_shape_sphere(body, radius=0.05)
                solver, state, dist, pos, normals = self._step(
                    builder, velocities=[(*velocity, 0, 0, 0)], speculative=True, dt=dt
                )
                result = state.body_q.numpy()[body, :3]
                active = int(solver.mjw_data.nefc.numpy()[0])
                if hit:
                    self.assertEqual(len(dist), 1)
                    self.assertGreater(active, 0)
                    np.testing.assert_allclose(dist, [0.2], atol=1e-6)
                    np.testing.assert_allclose(pos, [[0, 0, 0.12]], atol=1e-6)
                    np.testing.assert_allclose(np.abs(normals), [[0, 0, 1]], atol=1e-6)
                    self.assertGreater(float(result[2]), 0.05)
                else:
                    self.assertEqual(active, 0)
                    np.testing.assert_allclose(result, center + dt * np.asarray(velocity), atol=1e-6)

    def test_speculative_rotating_capsule(self):
        """Keep a capsule above a plane when only angular velocity drives the impact."""
        # MuJoCo Warp collision_speculative_test.py::CollisionSpeculativeTest.test_moving_pair_and_rotational_sweep.
        builder = _builder("""
            <mujoco>
              <option gravity="0 0 0"/>
              <worldbody>
                <geom type="plane" pos="0 0 -1" size="0 0 .01"/>
                <body pos="-2 0 -.90">
                  <freejoint/>
                  <geom type="capsule" size=".02 .2" quat=".70710678 0 .70710678 0"/>
                </body>
              </worldbody>
            </mujoco>
            """)
        dt = 0.01
        velocities = [(0, 0, 0, 0, 100, 0)]
        for speculative in (False, True):
            with self.subTest(speculative=speculative):
                solver, state, dist, _, normals = self._step(
                    builder, velocities=velocities, speculative=speculative, dt=dt
                )
                pose = state.body_q.numpy()[0]
                capsule_axis = wp.quat_rotate(wp.quat(*pose[3:]), wp.vec3(1, 0, 0))
                lowest_z = float(pose[2]) - 0.2 * abs(capsule_axis[2]) - 0.02
                if speculative:
                    np.testing.assert_allclose(dist, [0.08], atol=1e-6)
                    np.testing.assert_allclose(np.abs(normals), [[0, 0, 1]], atol=1e-6)
                    self.assertEqual(int(solver.mjw_data.nefc.numpy()[0]), 1)
                    self.assertGreater(lowest_z, -1.0)
                else:
                    self.assertEqual(len(dist), 0)
                    self.assertLess(lowest_z, -1.05)

    @requires("scipy")
    def test_tuned_convex_mesh_separation(self):
        """Reject the tuned-direction pair at positive clearances down to one micrometer."""
        # MuJoCo Warp collision_driver_test.py::CollisionTest.test_mesh_mesh_gjk_tuned_direction.
        case = self.fixtures.find(".//case[@name='mesh_mesh_gjk_tuned_direction_overlap']/mujoco")
        xml = ET.fromstring(ET.tostring(case))
        body = xml.find("./worldbody/body")
        start = np.fromstring(body.attrib["pos"], sep=" ")
        reference = self._reference(ET.tostring(xml, encoding="unicode"))
        self.assertGreater(reference.ncon, 0)
        deepest = np.argmin(reference.contact.dist)
        normal = reference.contact.frame[deepest, :3]
        builder = _builder()
        for gap in (1e-6, 1e-5, 1e-3):
            position = start + (gap - reference.contact.dist[deepest]) * normal
            body.set("pos", " ".join(map(str, position)))
            world = _builder(ET.tostring(xml, encoding="unicode"))
            world.approximate_meshes(raise_on_failure=True)
            builder.add_world(world)
        _, _, dist, _, _ = self._step(builder)
        self.assertEqual(len(dist), 0)

    def test_capsule_triangle_shaft_features(self):
        """Resolve shaft contact with a triangle edge, a vertex, and a coplanar face."""
        # MuJoCo Warp collision_primitive_core_test.py::CapsuleTriangleTest.
        for label, center, angle, vertices, half_height, expected_dist, expected_pos, expected_normal in (
            (
                "edge",
                (0.5, -0.03, 0),
                0.0,
                [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                0.5,
                [-0.02],
                [[0.5, 0.01, 0]],
                [[0, -1, 0]],
            ),
            (
                "vertex",
                (0, 0, 0.1),
                np.pi / 2,
                [[0, 0, 0.06], [-0.05, 0, -0.2], [0.05, 0, -0.2]],
                0.5,
                [-0.01],
                [[0, 0, 0.055]],
                [[0, 0, 1]],
            ),
            (
                "coplanar",
                (0.5, 0.3, 0),
                np.pi / 2,
                [[0, 0, 0], [1, 0, 0], [0.5, 1, 0]],
                0.15,
                [-0.05, -0.05],
                [[0.35, 0.3, -0.025], [0.65, 0.3, -0.025]],
                [[0, 0, 1]] * 2,
            ),
        ):
            with self.subTest(feature=label):
                builder = _builder()
                cfg = builder.ShapeConfig(margin=0.0, gap=0.005)
                triangle = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False)
                builder.add_shape_mesh(-1, mesh=triangle, cfg=cfg)
                rot = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)
                body = builder.add_body(xform=wp.transform(wp.vec3(*center), rot))
                builder.add_shape_capsule(body, radius=0.05, half_height=half_height, cfg=cfg)
                _, _, dist, pos, normals = self._step(builder)
                order = np.argsort(pos[:, 0])
                np.testing.assert_allclose(dist[order], expected_dist, atol=1e-6)
                np.testing.assert_allclose(pos[order], expected_pos, atol=1e-6)
                np.testing.assert_allclose(normals[order], expected_normal, atol=1e-6)

    def test_clipped_convex_contact_witnesses(self):
        """Keep each clipped near-contact witness on its own cube surface."""
        # MuJoCo Warp collision_driver_test.py::CollisionTest.test_clipped_contact_distance.
        half = 0.01
        mesh = newton.Mesh.create_box(half, half, half, duplicate_vertices=False)
        corners = [wp.vec3(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
        builder = _builder()
        poses = []
        for tilt, axis, gap, x, y in (
            (4.49, 5.676, 0.000885, 0.00213, 0.00364),
            (4.43, 4.010, 0.000881, 0.00353, -0.00031),
            (2.5, 3 * np.pi / 4 + 0.05, 0.0001, 0.001, -0.002),
        ):
            rotation = wp.quat_from_axis_angle(wp.vec3(np.cos(axis), np.sin(axis), 0), float(np.deg2rad(tilt)))
            bottom = min(wp.quat_rotate(rotation, corner)[2] for corner in corners)
            position = np.array([x, y, half - bottom + gap])
            world = _builder()
            cfg = world.ShapeConfig(margin=0.0005, gap=0.0)
            world.add_shape_convex_hull(-1, mesh=mesh, cfg=cfg)
            body = world.add_body(xform=wp.transform(wp.vec3(*position), rotation))
            world.add_shape_convex_hull(body, mesh=mesh, cfg=cfg)
            builder.add_world(world)
            poses.append((position, rotation, gap))

        solver, _, dist, midpoint, normals = self._step(builder)
        worlds = solver.mjw_data.contact.worldid.numpy()[: len(dist)]
        counts = np.bincount(worlds, minlength=len(poses))
        np.testing.assert_array_equal(counts[:2], [1, 1])
        self.assertGreaterEqual(counts[2], 2)
        for world, (position, rotation, gap) in enumerate(poses):
            with self.subTest(world=world):
                select = worlds == world
                distances = dist[select]
                self.assertGreaterEqual(float(distances.min()), gap - 5e-7)
                if len(distances) == 1:
                    self.assertAlmostEqual(float(distances[0]), gap, delta=5e-7)
                else:
                    self.assertGreater(float(np.ptp(distances)), 1e-6)
                self.assertTrue(np.all(distances < 0.001))
                normals_up = normals[select] * np.sign(normals[select, 2:])
                half_delta = 0.5 * distances[:, None] * normals_up
                lower = midpoint[select] - half_delta
                upper = midpoint[select] + half_delta
                upper_local = np.array([wp.quat_rotate_inv(rotation, wp.vec3(*(p - position))) for p in upper])
                np.testing.assert_allclose(lower[:, 2], half, atol=1e-7)
                np.testing.assert_allclose(upper_local[:, 2], -half, atol=1e-7)
                self.assertTrue(np.all(np.abs(lower[:, :2]) <= half + 1e-7))
                self.assertTrue(np.all(np.abs(upper_local[:, :2]) <= half + 1e-7))
