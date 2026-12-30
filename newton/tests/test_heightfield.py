# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import Heightfield
from newton._src.utils import is_graph_capture_allocation_enabled
from newton.solvers import SolverMuJoCo
from newton.tests.unittest_utils import MUJOCO_MODULES, assert_np_equal, requires

_cuda_available = wp.is_cuda_available()


class TestHeightfield(unittest.TestCase):
    """Test suite for heightfield support."""

    def test_heightfield_creation(self):
        """Test creating a Heightfield with auto-normalization."""
        nrow, ncol = 10, 10
        raw_data = np.random.default_rng(42).random((nrow, ncol)).astype(np.float32) * 5.0  # 0-5 meters

        hfield = Heightfield(data=raw_data, nrow=nrow, ncol=ncol, hx=5.0, hy=5.0)

        self.assertEqual(hfield.nrow, nrow)
        self.assertEqual(hfield.ncol, ncol)
        self.assertEqual(hfield.hx, 5.0)
        self.assertEqual(hfield.hy, 5.0)
        self.assertEqual(hfield.data.dtype, np.float32)
        self.assertEqual(hfield.data.shape, (nrow, ncol))

        # Data should be normalized to [0, 1]
        self.assertAlmostEqual(float(hfield.data.min()), 0.0, places=5)
        self.assertAlmostEqual(float(hfield.data.max()), 1.0, places=5)

        # min_z/max_z should be auto-derived from raw data
        self.assertAlmostEqual(hfield.min_z, float(raw_data.min()), places=5)
        self.assertAlmostEqual(hfield.max_z, float(raw_data.max()), places=5)

    def test_heightfield_explicit_z_range(self):
        """Test creating a Heightfield with explicit min_z/max_z."""
        nrow, ncol = 5, 5
        data = np.random.default_rng(42).random((nrow, ncol)).astype(np.float32)

        hfield = Heightfield(data=data, nrow=nrow, ncol=ncol, hx=3.0, hy=3.0, min_z=-1.0, max_z=4.0)

        self.assertEqual(hfield.min_z, -1.0)
        self.assertEqual(hfield.max_z, 4.0)
        # Data still normalized
        self.assertAlmostEqual(float(hfield.data.min()), 0.0, places=5)
        self.assertAlmostEqual(float(hfield.data.max()), 1.0, places=5)

    def test_heightfield_flat(self):
        """Test that flat (constant) data produces zeros."""
        nrow, ncol = 5, 5
        flat_data = np.full((nrow, ncol), 3.0, dtype=np.float32)

        hfield = Heightfield(data=flat_data, nrow=nrow, ncol=ncol, hx=1.0, hy=1.0)

        assert_np_equal(hfield.data, np.zeros((nrow, ncol)), tol=1e-6)
        self.assertAlmostEqual(hfield.min_z, 3.0, places=5)
        self.assertAlmostEqual(hfield.max_z, 3.0, places=5)

    def test_heightfield_hash(self):
        """Test that heightfield hashing works for deduplication."""
        nrow, ncol = 5, 5
        data_a = np.array([[i + j for j in range(ncol)] for i in range(nrow)], dtype=np.float32)
        data_b = np.array([[i + j for j in range(ncol)] for i in range(nrow)], dtype=np.float32)
        data_c = np.array([[i * j for j in range(ncol)] for i in range(nrow)], dtype=np.float32)

        hfield1 = Heightfield(data=data_a, nrow=nrow, ncol=ncol, hx=1.0, hy=1.0)
        hfield2 = Heightfield(data=data_b, nrow=nrow, ncol=ncol, hx=1.0, hy=1.0)
        hfield3 = Heightfield(data=data_c, nrow=nrow, ncol=ncol, hx=1.0, hy=1.0)

        # Same data should produce same hash
        self.assertEqual(hash(hfield1), hash(hfield2))

        # Different data should produce different hash
        self.assertNotEqual(hash(hfield1), hash(hfield3))

    def test_add_shape_heightfield(self):
        """Test adding a heightfield shape via ModelBuilder."""
        builder = newton.ModelBuilder()

        nrow, ncol = 8, 8
        elevation_data = np.random.default_rng(42).random((nrow, ncol)).astype(np.float32)
        hfield = Heightfield(data=elevation_data, nrow=nrow, ncol=ncol, hx=4.0, hy=4.0)

        shape_id = builder.add_shape_heightfield(heightfield=hfield)

        self.assertGreaterEqual(shape_id, 0)
        self.assertEqual(builder.shape_count, 1)
        self.assertEqual(builder.shape_type[shape_id], newton.GeoType.HFIELD)
        self.assertIs(builder.shape_source[shape_id], hfield)

    def test_model_heightfield_count_and_deprecated_alias(self):
        """Model exposes heightfield_count and warns for the legacy boolean."""
        builder = newton.ModelBuilder()
        hfield = Heightfield(data=np.zeros((3, 3), dtype=np.float32), nrow=3, ncol=3, hx=1.0, hy=1.0)
        builder.add_shape_heightfield(heightfield=hfield)

        model = builder.finalize(device="cpu")

        self.assertEqual(model.heightfield_count, 1)

        empty_model = newton.Model(device="cpu")
        self.assertEqual(empty_model.heightfield_count, 0)

    def test_mjcf_hfield_parsing(self):
        """Test parsing MJCF file with hfield asset."""
        mjcf = """
        <mujoco model="test_heightfield">
          <compiler autolimits="true"/>
          <asset>
            <hfield name="terrain" nrow="10" ncol="10"
                    size="5 5 1 0.1"/>
          </asset>
          <worldbody>
            <geom type="hfield" hfield="terrain"/>
            <body pos="0 0 2">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_meshes=True)

        hfield_shapes = [i for i in range(builder.shape_count) if builder.shape_type[i] == newton.GeoType.HFIELD]
        self.assertEqual(len(hfield_shapes), 1)

        hfield = builder.shape_source[hfield_shapes[0]]
        self.assertIsInstance(hfield, Heightfield)
        self.assertEqual(hfield.nrow, 10)
        self.assertEqual(hfield.ncol, 10)
        # MuJoCo size (5, 5, 1, 0.1) → hx=5, hy=5, min_z=0, max_z=1
        self.assertAlmostEqual(hfield.hx, 5.0)
        self.assertAlmostEqual(hfield.hy, 5.0)
        self.assertAlmostEqual(hfield.min_z, 0.0)
        self.assertAlmostEqual(hfield.max_z, 1.0)

        # Data should be all zeros (no file, no elevation → flat)
        assert_np_equal(hfield.data, np.zeros((10, 10)), tol=1e-6)

    def test_mjcf_hfield_binary_file(self):
        """Test parsing MJCF with binary heightfield file."""
        nrow, ncol = 4, 6
        rng = np.random.default_rng(42)
        elevation = rng.random((nrow, ncol)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            tmp_path = f.name
            np.array([nrow, ncol], dtype=np.int32).tofile(f)
            elevation.tofile(f)

        def resolver(_base_dir, _file_path):
            return tmp_path

        mjcf = """
        <mujoco>
          <asset>
            <hfield name="terrain" nrow="4" ncol="6"
                    size="3 2 1 0.1" file="terrain.bin"/>
          </asset>
          <worldbody>
            <geom type="hfield" hfield="terrain"/>
          </worldbody>
        </mujoco>
        """

        try:
            builder = newton.ModelBuilder()
            builder.add_mjcf(mjcf, parse_meshes=True, path_resolver=resolver)

            hfield_shapes = [i for i in range(builder.shape_count) if builder.shape_type[i] == newton.GeoType.HFIELD]
            self.assertEqual(len(hfield_shapes), 1)

            hfield = builder.shape_source[hfield_shapes[0]]
            self.assertEqual(hfield.nrow, nrow)
            self.assertEqual(hfield.ncol, ncol)
            self.assertAlmostEqual(hfield.hx, 3.0)
            self.assertAlmostEqual(hfield.hy, 2.0)
            # Data is normalized — check shape and range
            self.assertAlmostEqual(float(hfield.data.min()), 0.0, places=4)
            self.assertAlmostEqual(float(hfield.data.max()), 1.0, places=4)
        finally:
            os.unlink(tmp_path)

    def test_mjcf_hfield_inline_elevation(self):
        """Test parsing MJCF with inline elevation attribute."""
        mjcf = """
        <mujoco>
          <asset>
            <hfield name="terrain" nrow="3" ncol="3"
                    size="2 2 1 0.1"
                    elevation="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9"/>
          </asset>
          <worldbody>
            <geom type="hfield" hfield="terrain"/>
          </worldbody>
        </mujoco>
        """

        builder = newton.ModelBuilder()
        builder.add_mjcf(mjcf, parse_meshes=True)

        hfield_shapes = [i for i in range(builder.shape_count) if builder.shape_type[i] == newton.GeoType.HFIELD]
        self.assertEqual(len(hfield_shapes), 1)

        hfield = builder.shape_source[hfield_shapes[0]]
        self.assertEqual(hfield.nrow, 3)
        self.assertEqual(hfield.ncol, 3)
        # Data is normalized from [0.1, 0.9] to [0, 1]
        self.assertAlmostEqual(float(hfield.data.min()), 0.0, places=5)
        self.assertAlmostEqual(float(hfield.data.max()), 1.0, places=5)
        self.assertAlmostEqual(hfield.min_z, 0.0)  # The base does not shift the surface.
        self.assertAlmostEqual(hfield.max_z, 1.0)  # size_z=1 → max_z=1

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield(self):
        """Test converting Newton model with heightfield to MuJoCo."""
        builder = newton.ModelBuilder()

        nrow, ncol = 5, 5
        elevation_data = np.zeros((nrow, ncol), dtype=np.float32)
        hfield = Heightfield(data=elevation_data, nrow=nrow, ncol=ncol, hx=2.0, hy=2.0, min_z=0.0, max_z=0.5)

        builder.add_shape_heightfield(heightfield=hfield)

        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)

        model = builder.finalize()

        try:
            newton.solvers.SolverMuJoCo(model)
        except Exception as e:
            self.fail(f"Failed to create MuJoCo solver with heightfield: {e}")

    @requires(*MUJOCO_MODULES)
    def test_heightfield_collision(self):
        """Test that a sphere doesn't fall through a heightfield."""
        builder = newton.ModelBuilder()

        nrow, ncol = 10, 10
        elevation = np.zeros((nrow, ncol), dtype=np.float32)
        hfield = Heightfield(data=elevation, nrow=nrow, ncol=ncol, hx=5.0, hy=5.0, min_z=0.0, max_z=1.0)
        builder.add_shape_heightfield(heightfield=hfield)

        sphere_radius = 0.1
        start_z = 0.5
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, start_z), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=sphere_radius)

        model = builder.finalize()
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()

        state_in = model.state()
        state_out = model.state()
        control = model.control()
        sim_dt = 1.0 / 240.0

        def step(state_in, state_out):
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, sim_dt)

        device = model.device
        use_graph = is_graph_capture_allocation_enabled(device)
        if use_graph:
            # warmup (2 steps for full ping-pong cycle)
            step(state_in, state_out)
            step(state_out, state_in)
            with wp.ScopedCapture(device) as capture:
                step(state_in, state_out)
                step(state_out, state_in)
            graph = capture.graph

        remaining = 500 - (4 if use_graph else 0)
        for _ in range(remaining // 2 if use_graph else remaining):
            if use_graph:
                wp.capture_launch(graph)
            else:
                step(state_in, state_out)
                state_in, state_out = state_out, state_in
        if use_graph and remaining % 2 == 1:
            step(state_in, state_out)
            state_in, state_out = state_out, state_in

        final_z = float(state_in.body_q.numpy()[sphere_body, 2])

        self.assertGreater(
            final_z,
            -sphere_radius,
            f"Sphere fell through heightfield: z={final_z:.4f}",
        )

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield_pose_and_size_honor_min_z_and_scale(self):
        """Place the MuJoCo heightfield at the scaled min_z, at compile time and after every geom sync.

        MuJoCo elevations start at the geom origin, so the geom must be
        shifted by min_z along the heightfield's own z axis, and the shape's
        scale applies to hx, hy, min_z, and max_z. The heightfield is rotated
        so a shift along world z instead would be caught.
        """
        import mujoco

        builder = newton.ModelBuilder()
        elevation = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float32)
        hfield = Heightfield(data=elevation, nrow=2, ncol=3, hx=1.0, hy=0.5, min_z=-0.4, max_z=0.6)
        rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        xform = wp.transform(wp.vec3(0.2, -0.1, 1.0), rotation)
        scale = (2.0, 3.0, 0.5)
        builder.add_shape_heightfield(xform=xform, heightfield=hfield, scale=scale)
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 3.0), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)
        model = builder.finalize()

        solver = SolverMuJoCo(model)

        mj_model = solver.mj_model
        geom = next(i for i in range(mj_model.ngeom) if mj_model.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD)
        hfield_id = mj_model.geom_dataid[geom]
        np.testing.assert_allclose(mj_model.hfield_size[hfield_id][:3], [2.0, 1.5, 0.5], rtol=1e-6)

        expected_pos = np.array(wp.transform_point(xform, wp.vec3(0.0, 0.0, -0.4 * scale[2])))
        np.testing.assert_allclose(mj_model.geom_pos[geom], expected_pos, atol=1e-6)
        runtime_pos = solver.mjw_model.geom_pos.numpy().reshape(-1, mj_model.ngeom, 3)[0, geom]
        np.testing.assert_allclose(runtime_pos, expected_pos, atol=1e-6)

        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        runtime_pos = solver.mjw_model.geom_pos.numpy().reshape(-1, mj_model.ngeom, 3)[0, geom]
        np.testing.assert_allclose(runtime_pos, expected_pos, atol=1e-6)

    @unittest.skipUnless(_cuda_available, "graph capture requires CUDA")
    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield_shape_update_is_graph_capturable(self):
        """Capture a SHAPE_PROPERTIES notification for a scene with an offset heightfield."""
        builder = newton.ModelBuilder()
        elevation = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        builder.add_shape_heightfield(
            heightfield=Heightfield(data=elevation, nrow=2, ncol=2, hx=1.0, hy=1.0, min_z=-0.5, max_z=0.5)
        )
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)
        model = builder.finalize(device="cuda:0")
        solver = SolverMuJoCo(model)

        with wp.ScopedCapture(device="cuda:0") as capture:
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        wp.capture_launch(capture.graph)

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield_rescale_after_construction_keeps_compiled_geometry(self):
        """Keep the heightfield offset at its construction-time scale, matching MuJoCo's compiled hfield_size."""
        import mujoco

        builder = newton.ModelBuilder()
        elevation = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        hfield_shape = builder.add_shape_heightfield(
            xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()),
            heightfield=Heightfield(data=elevation, nrow=2, ncol=2, hx=1.0, hy=1.0, min_z=-0.5, max_z=0.5),
        )
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 3.0), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)
        model = builder.finalize()
        solver = SolverMuJoCo(model)

        mj_model = solver.mj_model
        geom = next(i for i in range(mj_model.ngeom) if mj_model.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD)
        compiled_pos = np.array(mj_model.geom_pos[geom])

        scales = model.shape_scale.numpy()
        scales[hfield_shape] = (1.0, 1.0, 2.0)
        model.shape_scale.assign(scales)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        runtime_pos = solver.mjw_model.geom_pos.numpy().reshape(-1, mj_model.ngeom, 3)[0, geom]
        np.testing.assert_allclose(runtime_pos, compiled_pos, atol=1e-6)
        np.testing.assert_allclose(compiled_pos, [0.0, 0.0, 0.5], atol=1e-6)

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_sphere_settles_at_negative_min_z(self):
        """Settle a sphere at the bottom of a bowl whose lowest point is below the heightfield origin."""
        builder = newton.ModelBuilder()
        # A bowl from z = -0.3 at its center up to z = 0.3 at its rim.
        n = 21
        xs = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        xx, yy = np.meshgrid(xs, xs)
        bowl = -0.3 + 0.6 * np.minimum(xx**2 + yy**2, 1.0)
        builder.add_shape_heightfield(heightfield=Heightfield(data=bowl, nrow=n, ncol=n, hx=1.0, hy=1.0))
        sphere_radius = 0.1
        sphere_body = builder.add_body(xform=wp.transform((0.05, -0.05, 0.2), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=sphere_radius)
        model = builder.finalize()

        solver = SolverMuJoCo(model, use_mujoco_contacts=True)
        state_in, state_out, control = model.state(), model.state(), model.control()
        for _ in range(600):
            solver.step(state_in, state_out, control, None, 1.0 / 240.0)
            state_in, state_out = state_out, state_in

        # The bowl is shallow at its center, so the sphere's center rests
        # only slightly more than one radius above the bowl's lowest point.
        final_z = float(state_in.body_q.numpy()[sphere_body, 2])
        self.assertGreater(final_z, -0.3 + sphere_radius - 0.01)
        self.assertLess(final_z, -0.3 + sphere_radius + 0.03)

    @staticmethod
    def _per_world_hfield_model(heightfields, sphere_starts):
        """Build one world per heightfield, each dropping a sphere of radius 0.05 above a ground plane at z = -1."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane(height=-1.0)
        for heightfield, start in zip(heightfields, sphere_starts, strict=True):
            world = newton.ModelBuilder()
            world.add_shape_heightfield(heightfield=heightfield)
            body = world.add_body(xform=wp.transform(start, wp.quat_identity()))
            world.add_shape_sphere(body, radius=0.05)
            builder.add_world(world)
        # Heightfields in different worlds never collide, but finalize() warns
        # about any model that holds more than one.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Heightfield-vs-heightfield collision is not supported")
            return builder.finalize()

    @staticmethod
    def _sphere_heights(model, steps):
        """Return each body's final height after stepping with native MuJoCo contacts."""
        solver = SolverMuJoCo(model, use_mujoco_contacts=True)
        state_in, state_out, control = model.state(), model.state(), model.control()
        for _ in range(steps):
            solver.step(state_in, state_out, control, None, 0.002)
            state_in, state_out = state_out, state_in
        return state_in.body_q.numpy()[:, 2]

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield_per_world_bounds(self):
        """Bound each world's heightfield geom by that world's terrain, so the broadphase keeps its contacts."""
        mujoco, _ = SolverMuJoCo.import_mujoco()

        # Flat terrains 1 m and 4 m wide. A sphere dropped 1.5 m off center misses
        # world 0's terrain and lands on world 1's.
        heightfields = [
            Heightfield(data=np.zeros((5, 5), dtype=np.float32), nrow=5, ncol=5, hx=hx, hy=hx, min_z=0.0, max_z=0.2)
            for hx in (0.5, 2.0)
        ]
        start = (1.5, 0.0, 0.1)
        model = self._per_world_hfield_model(heightfields, [start, start])

        solver = SolverMuJoCo(model)
        geom = np.flatnonzero(solver.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD)[0]
        aabb = solver.mjw_model.geom_aabb.numpy()
        rbound = solver.mjw_model.geom_rbound.numpy()
        for world, heightfield in enumerate(heightfields):
            # The bounds MuJoCo compiles for this world's terrain on its own.
            reference = SolverMuJoCo(self._per_world_hfield_model([heightfield], [start])).mj_model
            reference_geom = np.flatnonzero(reference.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD)[0]
            # MuJoCo Warp reads world w's entry from row w % rows of a model field.
            np.testing.assert_allclose(
                aabb[world % aabb.shape[0], geom], reference.geom_aabb[reference_geom].reshape(2, 3), rtol=1e-6
            )
            np.testing.assert_allclose(
                rbound[world % rbound.shape[0], geom], reference.geom_rbound[reference_geom], rtol=1e-6
            )

        heights = self._sphere_heights(model, steps=300)
        self.assertLess(heights[0], -0.5)
        self.assertAlmostEqual(float(heights[1]), 0.05, delta=0.01)

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield_identical_worlds_share_asset(self):
        """Keep one MuJoCo heightfield and a shared ``geom_dataid`` when every world has the same terrain."""
        elevation = np.random.default_rng(0).random((6, 6)).astype(np.float32)
        # Equal terrains in distinct objects, as when each world builds its own.
        heightfields = [Heightfield(data=elevation, nrow=6, ncol=6, hx=1.0, hy=1.0) for _ in range(3)]
        model = self._per_world_hfield_model(heightfields, [(0.0, 0.0, 1.5)] * 3)

        solver = SolverMuJoCo(model)
        self.assertEqual(solver.mj_model.nhfield, 1)
        self.assertEqual(solver.mjw_model.geom_dataid.shape[0], 1)

    @requires(*MUJOCO_MODULES)
    def test_solver_mujoco_hfield_per_world_after_in_place_edit(self):
        """Collide each world against its heightfield's current data after an in-place edit keeps its cached hash."""
        heightfields = [
            Heightfield(data=np.zeros((5, 5), dtype=np.float32), nrow=5, ncol=5, hx=0.5, hy=0.5, min_z=0.0, max_z=0.3)
            for _ in range(2)
        ]
        starts = [(0.0, 0.0, 0.42)] * 2
        # finalize() caches each heightfield's hash while both terrains are flat.
        self._per_world_hfield_model(heightfields, starts)
        # Raise world 0's center to 0.3 m in place, which keeps the cached hash.
        heightfields[0].data[1:-1, 1:-1] = 1.0
        model = self._per_world_hfield_model(heightfields, starts)

        np.testing.assert_allclose(self._sphere_heights(model, steps=400), [0.35, 0.05], atol=0.01)

    def test_heightfield_always_static(self):
        """Test that heightfields are always static (zero mass, zero inertia)."""
        nrow, ncol = 10, 10
        elevation_data = np.random.default_rng(42).random((nrow, ncol)).astype(np.float32)

        hfield = Heightfield(data=elevation_data, nrow=nrow, ncol=ncol, hx=5.0, hy=5.0)

        self.assertEqual(hfield.mass, 0.0)
        self.assertFalse(hfield.has_inertia)

    def test_heightfield_radius_computation(self):
        """Test bounding sphere radius computation for heightfield."""
        from newton._src.geometry.utils import compute_shape_radius  # noqa: PLC0415

        nrow, ncol = 10, 10
        elevation_data = np.zeros((nrow, ncol), dtype=np.float32)

        hfield = Heightfield(data=elevation_data, nrow=nrow, ncol=ncol, hx=4.0, hy=3.0, min_z=0.0, max_z=2.0)

        scale = (1.0, 1.0, 1.0)
        radius = compute_shape_radius(newton.GeoType.HFIELD, scale, hfield)

        # Expected: sqrt(hx^2 + hy^2 + max(|min_z|, |max_z|)^2)
        expected_radius = np.sqrt(4.0**2 + 3.0**2 + max(abs(0.0), abs(2.0)) ** 2)
        self.assertAlmostEqual(radius, expected_radius, places=5)

    def test_heightfield_native_collision_flat(self):
        """Test native CollisionPipeline detects contact between sphere and flat heightfield."""
        builder = newton.ModelBuilder()

        # Flat heightfield at z=0
        nrow, ncol = 10, 10
        elevation = np.zeros((nrow, ncol), dtype=np.float32)
        hfield = Heightfield(data=elevation, nrow=nrow, ncol=ncol, hx=5.0, hy=5.0, min_z=0.0, max_z=1.0)
        builder.add_shape_heightfield(heightfield=hfield)

        # Sphere slightly above the heightfield surface
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)

        model = builder.finalize()
        state = model.state()

        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        # Should detect at least one contact (sphere is within contact margin of heightfield)
        contact_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(contact_count, 0, "No contacts detected between sphere and heightfield")

    def test_heightfield_midphase_culls_cells_below_shape(self):
        """Do not send locally unreachable heightfield cells to the narrow phase."""
        elevation = np.zeros((5, 5), dtype=np.float32)
        elevation[2, 2] = 1.0

        builder = newton.ModelBuilder()
        heightfield = Heightfield(
            data=elevation,
            nrow=5,
            ncol=5,
            hx=2.0,
            hy=2.0,
            min_z=0.0,
            max_z=1.0,
        )
        builder.add_shape_heightfield(heightfield=heightfield)
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.45), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=1.1)

        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, max_triangle_pairs=32)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        triangle_count = int(pipeline.narrow_phase.triangle_pairs_count.numpy()[0])
        self.assertEqual(triangle_count, 8)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_heightfield_midphase_culls_cells_with_decreasing_height_range(self):
        """Cull cells correctly when normalized height maps to a decreasing range."""
        elevation = np.ones((5, 5), dtype=np.float32)
        elevation[2, 2] = 0.0

        builder = newton.ModelBuilder()
        heightfield = Heightfield(
            data=elevation,
            nrow=5,
            ncol=5,
            hx=2.0,
            hy=2.0,
            min_z=1.0,
            max_z=0.0,
        )
        builder.add_shape_heightfield(heightfield=heightfield)
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.45), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=1.1)

        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, max_triangle_pairs=32)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts)

        triangle_count = int(pipeline.narrow_phase.triangle_pairs_count.numpy()[0])
        self.assertEqual(triangle_count, 8)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def _get_contact_kinematics(self, model, state, *, reduce_contacts=True, requires_grad=False):
        """Return contact distances, normals, and heightfield points for a model state."""
        pipeline = newton.CollisionPipeline(
            model,
            reduce_contacts=reduce_contacts,
            requires_grad=requires_grad,
        )
        contacts = pipeline.contacts()
        distance = wp.empty(contacts.rigid_contact_max, dtype=float, device=model.device)
        point0 = wp.empty(contacts.rigid_contact_max, dtype=wp.vec3, device=model.device)

        pipeline.collide(state, contacts)
        newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance, out_point0_world=point0)

        count = int(contacts.rigid_contact_count.numpy()[0])
        return (
            distance.numpy()[:count],
            contacts.rigid_contact_normal.numpy()[:count],
            point0.numpy()[:count],
        )

    @staticmethod
    def _add_flat_heightfield(builder, *, xform=None):
        """Add a flat unit heightfield to a model builder."""
        heightfield = Heightfield(
            data=np.zeros((21, 21), dtype=np.float32),
            nrow=21,
            ncol=21,
            hx=1.0,
            hy=1.0,
            min_z=0.0,
            max_z=1.0,
        )
        builder.add_shape_heightfield(xform=xform, heightfield=heightfield)

    def test_heightfield_box_penetration_uses_surface(self):
        """Verify box penetration is resolved through the heightfield surface."""
        half_z = 0.02
        for depth in (0.005, 0.019, 0.021, 0.05):
            with self.subTest(depth=depth):
                builder = newton.ModelBuilder()
                self._add_flat_heightfield(builder)

                body = builder.add_body(xform=wp.transform((0.0, 0.0, half_z - depth), wp.quat_identity()))
                builder.add_shape_box(body=body, hx=0.2, hy=0.065, hz=half_z)

                model = builder.finalize()
                distance, normal, point0 = self._get_contact_kinematics(
                    model,
                    model.state(),
                    requires_grad=True,
                )

                self.assertGreater(len(distance), 0, "no contacts between box and heightfield")
                deepest = int(np.argmin(distance))
                self.assertAlmostEqual(float(distance[deepest]), -depth, places=4)
                self.assertGreater(float(normal[deepest][2]), 0.999)
                self.assertAlmostEqual(float(point0[deepest][2]), 0.0, places=5)

    def test_heightfield_no_contact_reaches_the_prism_interior(self):
        """No contact may resolve against the volume a heightfield cell is extruded into.

        ``support_map`` extrudes each cell triangle ``TRIANGLE_PRISM_EXTRUSION`` metres along -Z
        so that GJK/MPR have a closed shape to work with. Only the top face is a real surface;
        the skirt and the bottom cap are inside the terrain and cannot carry a contact. MPR
        reports the face its ray from the Minkowski seed to the origin exits through, so seeding
        a prism on its own top face lets that ray reverse as soon as the partner's center crosses
        the surface -- from there the portal settles on the bottom cap and reports about a metre
        of penetration with a normal pointing into the ground.

        The collider here is a humanoid foot on terrain sampled at 0.1 m, so it spans several
        cells at once and most of them do not own its deepest point. Depths on both sides of its
        half-thickness are covered because that is where a seed on the surface changes behaviour.
        Every contact is checked, not just the deepest one: a single contact reporting the prism
        interior is enough to blow the solver up.
        """
        half = (0.2, 0.065, 0.0185)
        for reduce_contacts in (False, True):
            for depth in (0.005, 0.015, 0.019, 0.03, 0.05):
                with self.subTest(reduce_contacts=reduce_contacts, depth=depth):
                    builder = newton.ModelBuilder()
                    self._add_flat_heightfield(builder)

                    body = builder.add_body(xform=wp.transform((0.0, 0.0, half[2] - depth), wp.quat_identity()))
                    builder.add_shape_box(body=body, hx=half[0], hy=half[1], hz=half[2])

                    model = builder.finalize()
                    distance, normal, _point0 = self._get_contact_kinematics(
                        model, model.state(), reduce_contacts=reduce_contacts
                    )

                    self.assertGreater(len(distance), 0, "no contacts between box and heightfield")
                    # The box cannot overlap the surface by more than its own extent, whatever
                    # pose it is in, so anything deeper came from the extrusion.
                    self.assertGreater(
                        float(np.min(distance)),
                        -max(half),
                        f"a contact resolved against the prism interior: {np.min(distance)}",
                    )
                    self.assertGreater(
                        float(np.min(normal[:, 2])),
                        -0.5,
                        f"a contact normal points into the terrain: {normal[int(np.argmin(normal[:, 2]))]}",
                    )

                    deepest = int(np.argmin(distance))
                    self.assertAlmostEqual(float(distance[deepest]), -depth, places=4)
                    self.assertGreater(float(normal[deepest][2]), 0.999)

    def test_heightfield_sphere_penetration_uses_surface(self):
        """Verify sphere penetration remains surface-normal below its center."""
        radius = 0.02
        for reduce_contacts in (False, True):
            for depth in (0.005, 0.019, 0.021, 0.05):
                with self.subTest(reduce_contacts=reduce_contacts, depth=depth):
                    builder = newton.ModelBuilder()
                    self._add_flat_heightfield(builder)

                    body = builder.add_body(xform=wp.transform((0.0, 0.0, radius - depth), wp.quat_identity()))
                    builder.add_shape_sphere(body=body, radius=radius)

                    model = builder.finalize()
                    distance, normal, point0 = self._get_contact_kinematics(
                        model, model.state(), reduce_contacts=reduce_contacts
                    )

                    self.assertGreater(len(distance), 0, "no contacts between sphere and heightfield")
                    deepest = int(np.argmin(distance))
                    self.assertAlmostEqual(float(distance[deepest]), -depth, places=3)
                    self.assertGreater(float(normal[deepest][2]), 0.999)
                    self.assertAlmostEqual(float(point0[deepest][2]), 0.0, places=5)

    def test_heightfield_sunken_sphere_has_no_skirt_contact(self):
        """Verify a sphere sunk past its radius does not collide with the neighboring cells' extruded walls.

        Once the sphere's center is below the surface it lies inside one cell's prism but beside its
        neighbors', within a radius of their extruded side walls. Those walls are inside the terrain;
        a contact on one has a horizontal normal that pushes the sphere sideways instead of up.
        """
        radius = 0.034
        for reduce_contacts in (False, True):
            for x, y in ((0.0, 0.0), (0.037, 0.012), (0.051, 0.049), (0.013, 0.081)):
                for depth in (0.04, 0.06, 0.1):
                    with self.subTest(reduce_contacts=reduce_contacts, x=x, y=y, depth=depth):
                        builder = newton.ModelBuilder()
                        self._add_flat_heightfield(builder)

                        body = builder.add_body(xform=wp.transform((x, y, radius - depth), wp.quat_identity()))
                        builder.add_shape_sphere(body=body, radius=radius)

                        model = builder.finalize()
                        distance, normal, _point0 = self._get_contact_kinematics(
                            model, model.state(), reduce_contacts=reduce_contacts
                        )

                        penetrating = distance < 0.0
                        self.assertTrue(np.any(penetrating), "no penetrating contact between sphere and heightfield")
                        self.assertGreater(
                            float(np.min(normal[penetrating, 2])),
                            0.999,
                            f"a penetrating contact is not along the surface normal: {normal[penetrating]}",
                        )
                        self.assertAlmostEqual(float(np.min(distance)), -depth, places=3)

    def test_heightfield_sloped_penetration_uses_surface(self):
        """Verify penetration follows a sloped heightfield face normal."""
        slope = 0.25
        radius = 0.05
        depth = 0.08
        x = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
        elevation = np.broadcast_to(slope * x, (21, 21)).copy()
        expected_normal = np.array((-slope, 0.0, 1.0), dtype=np.float32)
        expected_normal /= np.linalg.norm(expected_normal)

        builder = newton.ModelBuilder()
        heightfield = Heightfield(data=elevation, nrow=21, ncol=21, hx=1.0, hy=1.0)
        builder.add_shape_heightfield(heightfield=heightfield)

        center = expected_normal * (radius - depth)
        body = builder.add_body(xform=wp.transform(wp.vec3(*center), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=radius)

        model = builder.finalize()
        distance, normal, point0 = self._get_contact_kinematics(model, model.state())

        self.assertGreater(len(distance), 0, "no contacts between sphere and sloped heightfield")
        deepest = int(np.argmin(distance))
        self.assertAlmostEqual(float(distance[deepest]), -depth, places=3)
        self.assertGreater(float(np.dot(normal[deepest], expected_normal)), 0.999)
        self.assertAlmostEqual(float(point0[deepest][2] - slope * point0[deepest][0]), 0.0, places=5)

    def test_heightfield_coplanar_seams_keep_face_normal(self):
        """Verify edges between coplanar heightfield triangles do not push a shape sideways."""
        radius = 0.022
        depth = 0.006
        # Both sides of a column edge, a row edge and a cell diagonal.
        points = ((-0.003, 0.033), (0.003, 0.033), (0.067, -0.003), (0.067, 0.003), (0.052, 0.048), (0.048, 0.052))
        grid = np.linspace(-0.2, 0.2, 5, dtype=np.float32)
        samples = np.random.default_rng(0).random((5, 5), dtype=np.float32)
        zero_range = Heightfield(samples, 5, 5, hx=0.2, hy=0.2, min_z=0.0, max_z=0.0)
        for slope_x, slope_y, given in ((0.0, 0.0, None), (0.3, 0.2, None), (0.0, 0.0, zero_range)):
            elevation = slope_x * grid[None, :] + slope_y * grid[:, None]
            heightfield = given or Heightfield(elevation, 5, 5, hx=0.2, hy=0.2)
            face_normal = np.array((-slope_x, -slope_y, 1.0)) / np.sqrt(slope_x**2 + slope_y**2 + 1.0)
            for x, y in points:
                for half_height in (0.0, 0.001):
                    with self.subTest(slope=(slope_x, slope_y), max_z=heightfield.max_z, point=(x, y), h=half_height):
                        builder = newton.ModelBuilder()
                        builder.add_shape_heightfield(heightfield=heightfield)
                        center = np.array((x, y, slope_x * x + slope_y * y)) + (radius - depth) * face_normal
                        body = builder.add_body(xform=wp.transform(wp.vec3(*center), wp.quat_identity()))
                        if half_height:
                            builder.add_shape_capsule(body, radius=radius, half_height=half_height)
                        else:
                            builder.add_shape_sphere(body, radius=radius)
                        model = builder.finalize()
                        distance, normal, _ = self._get_contact_kinematics(model, model.state())
                        normals = normal[distance < 0.0]
                        self.assertGreater(len(normals), 0)
                        np.testing.assert_allclose(normals, np.tile(face_normal, (len(normals), 1)), atol=1.0e-3)

    def test_heightfield_ridge_keeps_edge_normal(self):
        """Verify a crease between two cells still supports a sphere from its edge."""
        radius = 0.022
        depth = 0.006
        elevation = np.tile(-np.abs(np.linspace(-0.2, 0.2, 5, dtype=np.float32)), (5, 1))
        for far_corner in (elevation[-1, -1], 1.0e6):
            with self.subTest(far_corner=far_corner):
                elevation[-1, -1] = far_corner
                builder = newton.ModelBuilder()
                builder.add_shape_heightfield(heightfield=Heightfield(elevation, 5, 5, hx=0.2, hy=0.2))
                body = builder.add_body(xform=wp.transform((0.0, 0.033, radius - depth), wp.quat_identity()))
                builder.add_shape_sphere(body, radius=radius)
                model = builder.finalize()

                distance, normal, _ = self._get_contact_kinematics(model, model.state())

                self.assertAlmostEqual(float(np.min(distance)), -depth, places=4)
                np.testing.assert_allclose(
                    normal[distance < 0.0], np.tile((0.0, 0.0, 1.0), (np.sum(distance < 0.0), 1)), atol=1e-3
                )

    def test_heightfield_recovers_buried_sphere(self):
        """Recover from deep burial along the face normal on planar terrain and vertically in a steep valley."""
        radius = 0.034
        grid = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
        for slope, depth, valley in ((0.0, 1.1, False), (40.0, 0.95, False), (40.0, 1.1, False), (40.0, 0.06, True)):
            with self.subTest(slope=slope, depth=depth, valley=valley):
                builder = newton.ModelBuilder()
                builder.rigid_gap = 0.002
                heightfield = Heightfield(np.tile(slope * (np.abs(grid) if valley else grid), (21, 1)), 21, 21)
                builder.add_shape_heightfield(heightfield=heightfield)
                x = 0.0 if valley or slope == 0.0 else 0.037
                y = 0.0 if slope == 0.0 else 0.012
                body = builder.add_body(xform=wp.transform((x, y, slope * x - depth), wp.quat_identity()))
                builder.add_shape_sphere(body=body, radius=radius)
                model = builder.finalize()
                state = model.state()
                if valley:
                    # The opposing faces of the valley leave only the vertical way out.
                    escape = np.array((0.0, 0.0, 1.0))
                    expected_lift = depth + radius * np.hypot(slope, 1.0)
                else:
                    escape = np.array((-slope, 0.0, 1.0)) / np.hypot(slope, 1.0)
                    expected_lift = depth / np.hypot(slope, 1.0) + radius
                center = np.array((x, y, slope * x - depth))
                for reduce_contacts in (False, True):
                    distance, normal, point0 = self._get_contact_kinematics(
                        model, state, reduce_contacts=reduce_contacts
                    )
                    self.assertGreater(len(distance), 0)
                    deepest = int(np.argmin(distance))
                    self.assertAlmostEqual(float(distance[deepest]), -expected_lift, places=3)
                    np.testing.assert_allclose(normal[deepest], escape, atol=1.0e-5)
                    # The push acts on the sphere point opposite the escape direction.
                    np.testing.assert_allclose(point0[deepest], center + (expected_lift - radius) * escape, atol=2.0e-4)

    def test_heightfield_buried_escape_stays_on_grid(self):
        """Verify a buried sphere leaves along +Z when the face-normal path would carry it off the grid."""
        radius = 0.05
        depth = 1.0
        grid = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
        face_normal = np.array((-1.0, 0.0, 1.0)) / np.sqrt(2.0)
        # The face normal points toward -X, so the path from x = -0.9 leaves the grid.
        for x, escape, expected_lift in (
            (0.5, face_normal, depth / np.sqrt(2.0) + radius),
            (-0.9, np.array((0.0, 0.0, 1.0)), depth + radius * np.sqrt(2.0)),
        ):
            with self.subTest(x=x):
                builder = newton.ModelBuilder()
                builder.add_shape_heightfield(heightfield=Heightfield(np.tile(grid, (21, 1)), 21, 21))
                body = builder.add_body(xform=wp.transform((x, 0.012, x - depth), wp.quat_identity()))
                builder.add_shape_sphere(body=body, radius=radius)
                model = builder.finalize()
                distance, normal, _point0 = self._get_contact_kinematics(model, model.state(), reduce_contacts=False)
                self.assertGreater(len(distance), 0)
                deepest = int(np.argmin(distance))
                self.assertAlmostEqual(float(distance[deepest]), -expected_lift, places=3)
                np.testing.assert_allclose(normal[deepest], escape, atol=1.0e-5)

    def test_heightfield_buried_escape_bounds_whole_sweep(self):
        """Verify a neighboring face whose lift carries the shape off the grid also forces a +Z escape."""
        # The face under the sphere alone would keep the tilted path on the grid.
        data = np.tile(np.array((0.2, 0.0, 2.0, 4.0, 6.0), dtype=np.float32), (5, 1))
        builder = newton.ModelBuilder()
        builder.add_shape_heightfield(heightfield=Heightfield(data, 5, 5, hx=2.0, hy=1.0))
        body = builder.add_body(xform=wp.transform((-0.85, 0.25, -1.35), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=0.3)
        model = builder.finalize()
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                distance, normal, _point0 = self._get_contact_kinematics(
                    model, model.state(), reduce_contacts=reduce_contacts
                )
                self.assertGreater(len(distance), 0)
                np.testing.assert_allclose(normal, np.tile((0.0, 0.0, 1.0), (len(normal), 1)), atol=1.0e-6)

    def test_heightfield_recovered_capsule_contact_acts_on_axis(self):
        """Verify capsule recovery contacts act on the capsule axis."""
        radius = 0.034
        half_height = 0.1
        slope = 40.0
        x = 0.037
        grid = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
        builder = newton.ModelBuilder()
        builder.add_shape_heightfield(heightfield=Heightfield(np.tile(slope * grid, (21, 1)), 21, 21))
        body = builder.add_body(xform=wp.transform((x, 0.012, slope * x - 1.1), wp.quat_identity()))
        builder.add_shape_capsule(body=body, radius=radius, half_height=half_height)
        model = builder.finalize()
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                pipeline = newton.CollisionPipeline(model, reduce_contacts=reduce_contacts)
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(count, 0)
                # The capsule axis is its local Z; an anchor off it would spin the capsule.
                point1 = contacts.rigid_contact_point1.numpy()[:count]
                np.testing.assert_allclose(point1[:, :2], 0.0, atol=1.0e-5)
                self.assertTrue(np.all(np.abs(point1[:, 2]) <= half_height + 1.0e-5))

    def test_heightfield_recovers_buried_tilted_box(self):
        """Recover a thin box buried parallel to a steep slope whose top rises above the surface over its center."""
        slope = 2.0
        half_extents = (2.0, 0.1, 0.02)
        depth = 1.2
        grid = np.linspace(-2.0, 2.0, 41, dtype=np.float32)
        # Align the box's long axis with the slope direction (1, 0, slope).
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), float(np.arctan(slope)))
        face_normal = np.array((-slope, 0.0, 1.0)) / np.hypot(slope, 1.0)
        expected_lift = depth / np.hypot(slope, 1.0) + half_extents[2]
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                builder = newton.ModelBuilder()
                builder.add_shape_heightfield(
                    heightfield=Heightfield(np.tile(slope * grid, (41, 1)), 41, 41, hx=2.0, hy=2.0)
                )
                body = builder.add_body(xform=wp.transform((0.0, 0.0, -depth), rotation))
                builder.add_shape_box(body=body, hx=half_extents[0], hy=half_extents[1], hz=half_extents[2])
                model = builder.finalize()
                distance, normal, _point0 = self._get_contact_kinematics(
                    model, model.state(), reduce_contacts=reduce_contacts
                )
                self.assertGreater(len(distance), 0, "buried box has no contact")
                self.assertAlmostEqual(float(np.min(distance)), -expected_lift, places=3)
                np.testing.assert_allclose(normal, np.tile(face_normal, (len(normal), 1)), atol=1.0e-5)

    def test_heightfield_recovered_sphere_contact_acts_through_center(self):
        """Verify sphere recovery contacts act through the center and stay valid when the sphere rotates."""
        radius = 0.034
        slope = 40.0
        depth = 1.1
        x, y = 0.037, 0.012
        grid = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
        expected_lift = depth / np.hypot(slope, 1.0) + radius
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                builder = newton.ModelBuilder()
                builder.rigid_gap = 0.002
                builder.add_shape_heightfield(heightfield=Heightfield(np.tile(slope * grid, (21, 1)), 21, 21))
                body = builder.add_body(xform=wp.transform((x, y, slope * x - depth), wp.quat_identity()))
                builder.add_shape_sphere(body=body, radius=radius)
                model = builder.finalize()
                state = model.state()

                pipeline = newton.CollisionPipeline(model, reduce_contacts=reduce_contacts)
                contacts = pipeline.contacts()
                distance = wp.empty(contacts.rigid_contact_max, dtype=float, device=model.device)
                pipeline.collide(state, contacts)
                newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
                count = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(count, 0)
                before = distance.numpy()[:count]
                deepest = int(np.argmin(before))
                self.assertAlmostEqual(float(before[deepest]), -expected_lift, places=3)
                # A push off the line through the center would spin the sphere.
                point1 = contacts.rigid_contact_point1.numpy()[deepest]
                np.testing.assert_allclose(point1, 0.0, atol=1.0e-5)

                # Rotating a sphere in place must not change its contact distances.
                rotated = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
                state.body_q.assign(
                    np.array(((x, y, slope * x - depth, *rotated),), dtype=np.float32),
                )
                newton.eval_rigid_contact_kinematics(model, state, contacts, out_distance=distance)
                np.testing.assert_allclose(distance.numpy()[:count], before, atol=1.0e-4)

    def test_heightfield_recovers_sphere_touching_top_edge(self):
        """Recover a sphere that intersects the real rim and ignore a sphere below it."""
        builder = newton.ModelBuilder()
        self._add_flat_heightfield(builder)
        radius = 0.034
        body = builder.add_body(xform=wp.transform((1.01, 0.025, -0.01), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=radius)
        model = builder.finalize()
        state = model.state()
        distance, normal, point0 = self._get_contact_kinematics(model, state)
        self.assertGreater(len(distance), 0)
        deepest = int(np.argmin(distance))
        self.assertAlmostEqual(float(distance[deepest]), -0.01 - np.sqrt(radius**2 - 0.01**2), places=3)
        np.testing.assert_allclose(normal[deepest], (0.0, 0.0, 1.0), atol=1.0e-6)
        np.testing.assert_allclose(point0[deepest, :2], (1.01, 0.025), atol=1.0e-5)

        state.body_q.assign(np.array(((1.01, 0.025, -0.06, 0.0, 0.0, 0.0, 1.0),), dtype=np.float32))
        distance, _, _ = self._get_contact_kinematics(model, state)
        self.assertTrue(np.all(distance >= 0.0))

    def test_heightfield_xpbd_limits_push_out_speed(self):
        """Lift a buried sphere without launching it in a single step."""
        self._check_heightfield_push_out_speed(newton.solvers.SolverXPBD)

    def test_heightfield_recovery_refreshes_shape_pairs(self):
        """Refresh recovery eligibility independently for multiple terrain pairs."""
        builder = newton.ModelBuilder()
        bodies = []
        for x in (-2.0, 2.0):
            self._add_flat_heightfield(builder, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
            body = builder.add_body(xform=wp.transform((x, 0.0, -0.2), wp.quat_identity()))
            builder.add_shape_sphere(body=body, radius=0.05)
            bodies.append(body)
        # Both terrains are static, so they never collide, but finalize()
        # warns about any model that holds more than one heightfield.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Heightfield-vs-heightfield collision is not supported")
            model = builder.finalize()
        state = model.state()
        for reduced in (False, True):
            pipeline = newton.CollisionPipeline(model, reduce_contacts=reduced)
            contacts = pipeline.contacts()
            for buried in (0, 1, 0):
                with self.subTest(reduced=reduced, buried=buried):
                    poses = state.body_q.numpy()
                    poses[bodies[buried], 2] = -0.2
                    poses[bodies[1 - buried], 2] = 0.5
                    state.body_q.assign(poses)
                    pipeline.collide(state, contacts)
                    count = int(contacts.rigid_contact_count.numpy()[0])
                    self.assertGreater(count, 0)
                    shapes = contacts.rigid_contact_shape1.numpy()[:count]
                    np.testing.assert_array_equal(model.shape_body.numpy()[shapes], bodies[buried])
                    np.testing.assert_allclose(
                        contacts.rigid_contact_normal.numpy()[:count],
                        np.tile((0.0, 0.0, 1.0), (count, 1)),
                        atol=1.0e-6,
                    )

    def test_heightfield_kamino_limits_push_out_speed(self):
        """Bound heightfield penetration recovery in every Kamino backend."""
        for backend in ("scc", "padmm", "lox"):
            with self.subTest(backend=backend):
                self._check_heightfield_push_out_speed(
                    newton.solvers.SolverKamino,
                    config=newton.solvers.SolverKamino.Config(dynamics_solver=backend),
                )

    @requires(*MUJOCO_MODULES)
    def test_heightfield_mujoco_limits_push_out_speed(self):
        """Bound MuJoCo recovery from Newton heightfield contacts across substeps."""
        self._check_heightfield_push_out_speed(SolverMuJoCo, use_mujoco_contacts=False)

    @requires(*MUJOCO_MODULES)
    def test_heightfield_mujoco_reused_contact_restores_stiffness(self):
        """Limit a reused MuJoCo contact from its material stiffness at the current depth."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        self._add_flat_heightfield(builder)
        radius = 0.034
        body = builder.add_body(xform=wp.transform((0.037, 0.012, -1.1), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=radius)
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, reduce_contacts=False)
        contacts = pipeline.contacts()

        def converted_solref(solver, state):
            solver.step(state, model.state(), None, contacts, 1.0 / 240.0)
            count = int(solver.mjw_data.nacon.numpy()[0])
            self.assertGreater(count, 0)
            # Copy: on CPU, numpy() aliases the buffer that the next step overwrites.
            return solver.mjw_data.contact.solref.numpy()[:count].copy()

        deep = model.state()
        pipeline.collide(deep, contacts)
        shallow = model.state()
        poses = shallow.body_q.numpy()
        poses[body, 2] = radius - 0.005
        shallow.body_q.assign(poses)

        # Without a new collide() call, the solver reuses the deep contacts.
        solver = SolverMuJoCo(model, use_mujoco_contacts=False)
        deep_solref = converted_solref(solver, deep)
        reused_solref = converted_solref(solver, shallow)
        # A new solver fully converts the same contacts at the shallow pose.
        full_solref = converted_solref(SolverMuJoCo(model, use_mujoco_contacts=False), shallow)

        self.assertFalse(np.allclose(deep_solref, full_solref))
        np.testing.assert_allclose(reused_solref, full_solref, rtol=1.0e-5)

    def _check_heightfield_push_out_speed(self, solver_type, **kwargs):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        self._add_flat_heightfield(builder)
        depth = 1.1
        body = builder.add_body(xform=wp.transform((0.037, 0.012, -depth), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=0.034)
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, reduce_contacts=False)
        contacts = pipeline.contacts()
        solver = solver_type(model, **kwargs)
        state_0, state_1 = model.state(), model.state()
        dt = 1.0 / 240.0

        pipeline.collide(state_0, contacts)
        for _ in range(2):
            start_z = float(state_0.body_q.numpy()[body, 2])
            solver.step(state_0, state_1, None, contacts, dt)
            lift = float(state_1.body_q.numpy()[body, 2]) - start_z
            self.assertGreater(lift, 0.0)
            self.assertLessEqual(lift / dt, 1.001)
            state_0, state_1 = state_1, state_0

    def test_heightfield_rotated_penetration_uses_surface(self):
        """Verify penetration follows a transformed heightfield surface normal."""
        radius = 0.05
        depth = 0.08
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4)
        expected_normal = np.asarray(wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, 1.0)), dtype=np.float32)

        builder = newton.ModelBuilder()
        self._add_flat_heightfield(builder, xform=wp.transform(wp.vec3(0.0), rotation))

        center = expected_normal * (radius - depth)
        body = builder.add_body(xform=wp.transform(wp.vec3(*center), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=radius)

        model = builder.finalize()
        distance, normal, point0 = self._get_contact_kinematics(model, model.state())

        self.assertGreater(len(distance), 0, "no contacts between sphere and rotated heightfield")
        deepest = int(np.argmin(distance))
        self.assertAlmostEqual(float(distance[deepest]), -depth, places=3)
        self.assertGreater(float(np.dot(normal[deepest], expected_normal)), 0.999)
        self.assertAlmostEqual(float(np.dot(point0[deepest], expected_normal)), 0.0, places=5)

    def test_heightfield_boundary_has_no_skirt_contact(self):
        """Verify the heightfield boundary does not expose the prism skirt."""
        radius = 0.02
        builder = newton.ModelBuilder()
        self._add_flat_heightfield(builder)

        body = builder.add_body(xform=wp.transform((1.0 + radius + 0.01, 0.0, -0.05), wp.quat_identity()))
        builder.add_shape_sphere(body=body, radius=radius)

        model = builder.finalize()
        distance, _normal, _point0 = self._get_contact_kinematics(model, model.state())

        self.assertTrue(np.all(distance >= 0.0), f"penetrating boundary contacts: {distance}")

    def test_heightfield_boundary_ignores_external_lowest_point(self):
        """Ignore a penetrating support point outside the heightfield footprint."""
        builder = newton.ModelBuilder()
        self._add_flat_heightfield(builder)

        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.25 * wp.pi)
        body = builder.add_body(xform=wp.transform((0.95, 0.0, 0.11), rotation))
        builder.add_shape_box(body=body, hx=0.2, hy=0.05, hz=0.05)

        model = builder.finalize()
        for reduce_contacts in (False, True):
            with self.subTest(reduce_contacts=reduce_contacts):
                distance, normal, point0 = self._get_contact_kinematics(
                    model, model.state(), reduce_contacts=reduce_contacts
                )

                self.assertGreater(len(distance), 0, "no contacts between box and heightfield boundary")
                deepest = int(np.argmin(distance))
                self.assertLess(float(distance[deepest]), -0.001)
                self.assertGreater(float(distance[deepest]), -0.015, f"overestimated penetration: {distance}")
                self.assertGreater(float(normal[deepest][2]), 0.999)
                self.assertLessEqual(float(point0[deepest][0]), 1.0 + 1.0e-5)
                self.assertAlmostEqual(float(point0[deepest][2]), 0.0, places=5)

    def test_heightfield_native_collision_scaled(self):
        """Per-instance ``scale`` on ``add_shape_heightfield`` is honored by narrow-phase.

        The sphere sits at XY=(1.5, 0) -- inside the scaled extent ``[-2, 2]`` but
        outside the unscaled asset extent ``[-1, 1]``. A pre-fix build (narrow-phase
        ignoring ``scale``) would treat the sphere as outside the heightfield
        footprint and generate no contacts.
        """
        builder = newton.ModelBuilder()

        nrow, ncol = 10, 10
        elevation = np.zeros((nrow, ncol), dtype=np.float32)
        # Small heightfield (hx=hy=1) scaled 2x in XY; baked extent becomes [-2, 2].
        hfield = Heightfield(data=elevation, nrow=nrow, ncol=ncol, hx=1.0, hy=1.0, min_z=0.0, max_z=1.0)
        builder.add_shape_heightfield(heightfield=hfield, scale=(2.0, 2.0, 1.0))

        # Sphere straddling the scaled surface at XY=(1.5, 0).
        sphere_body = builder.add_body(xform=wp.transform((1.5, 0.0, 0.05), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)

        model = builder.finalize()
        state = model.state()

        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        contact_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(contact_count, 0, "No contacts detected between sphere and scaled heightfield")

    def test_heightfield_native_collision_no_contact(self):
        """Test that no contacts are generated when sphere is far above heightfield."""
        builder = newton.ModelBuilder()

        nrow, ncol = 10, 10
        elevation = np.zeros((nrow, ncol), dtype=np.float32)
        hfield = Heightfield(data=elevation, nrow=nrow, ncol=ncol, hx=5.0, hy=5.0, min_z=0.0, max_z=1.0)
        builder.add_shape_heightfield(heightfield=hfield)

        # Sphere far above the heightfield
        sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 5.0), wp.quat_identity()))
        builder.add_shape_sphere(body=sphere_body, radius=0.1)

        model = builder.finalize()
        state = model.state()

        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        contact_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(contact_count, 0, f"Unexpected contacts detected: {contact_count}")

    @staticmethod
    def _create_non_convex_mesh() -> newton.Mesh:
        """Create a non-convex spike mesh from a tetrahedron base (no SDF)."""
        base_vertices = np.array(
            [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]],
            dtype=np.float32,
        )
        base_vertices /= np.linalg.norm(base_vertices, axis=1, keepdims=True)
        base_vertices *= 0.3

        faces = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
        vertices: list[np.ndarray] = []
        indices: list[int] = []
        for face in faces:
            a, b, c = (base_vertices[i] for i in face)
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal)
            centroid = (a + b + c) / 3.0
            if np.dot(normal, centroid) < 0.0:
                b, c = c, b
                normal = -normal
            apex = (a + b + c) / 3.0 + normal * 0.4
            idx = len(vertices)
            vertices.extend([a, b, c, apex])
            indices.extend(
                [idx, idx + 1, idx + 2, idx, idx + 1, idx + 3, idx + 1, idx + 2, idx + 3, idx + 2, idx, idx + 3]
            )
        return newton.Mesh(
            vertices=np.asarray(vertices, dtype=np.float32),
            indices=np.asarray(indices, dtype=np.int32),
        )

    def _build_mesh_vs_heightfield(
        self,
        mesh: newton.Mesh,
        mesh_z: float = 0.15,
        mesh_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ):
        """Build a model with a non-convex mesh above a flat heightfield."""
        builder = newton.ModelBuilder()
        nrow, ncol = 10, 10
        elevation = np.zeros((nrow, ncol), dtype=np.float32)
        hfield = Heightfield(data=elevation, nrow=nrow, ncol=ncol, hx=5.0, hy=5.0, min_z=0.0, max_z=1.0)
        builder.add_shape_heightfield(heightfield=hfield)
        mesh_body = builder.add_body(xform=wp.transform((0.0, 0.0, mesh_z), wp.quat_identity()))
        builder.add_shape_mesh(body=mesh_body, mesh=mesh, scale=mesh_scale)
        return builder.finalize(), mesh_body

    @unittest.skipUnless(_cuda_available, "mesh-heightfield collision requires CUDA")
    def test_non_convex_mesh_vs_heightfield(self):
        """Test non-convex mesh (no SDF) generates contacts against a flat heightfield."""
        mesh = self._create_non_convex_mesh()
        model, _mesh_body = self._build_mesh_vs_heightfield(mesh)
        state = model.state()

        pipeline = newton.CollisionPipeline(model)
        self.assertFalse(pipeline.narrow_phase.mesh_sdf_texture_only)
        self.assertFalse(pipeline.narrow_phase.mesh_sdf_identity_scale_only)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        contact_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(contact_count, 0, "No contacts between non-convex mesh and heightfield")

    @unittest.skipUnless(_cuda_available, "build_sdf requires CUDA")
    def test_non_convex_mesh_with_sdf_vs_heightfield(self):
        """Test non-convex mesh (with SDF) generates contacts against a flat heightfield."""
        mesh = self._create_non_convex_mesh()
        mesh.build_sdf(max_resolution=16)
        model, _mesh_body = self._build_mesh_vs_heightfield(mesh)
        state = model.state()

        pipeline = newton.CollisionPipeline(model)
        self.assertTrue(pipeline.narrow_phase.mesh_sdf_texture_only)
        self.assertTrue(pipeline.narrow_phase.mesh_sdf_identity_scale_only)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        contact_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertGreater(contact_count, 0, "No contacts between SDF mesh and heightfield")
        normals = contacts.rigid_contact_normal.numpy()[:contact_count]
        self.assertTrue(np.isfinite(normals).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=0.0, atol=1.0e-6)
        self.assertGreater(np.min(normals[:, 2]), 0.99)

    @unittest.skipUnless(_cuda_available, "build_sdf requires CUDA")
    def test_scaled_mesh_sdf_identity_scale_specialization(self):
        """Select identity SDF scaling only for unit-scale or scale-baked meshes."""
        mesh = self._create_non_convex_mesh()
        mesh.build_sdf(max_resolution=16)

        scaled_model, _mesh_body = self._build_mesh_vs_heightfield(
            mesh,
            mesh_z=0.2,
            mesh_scale=(1.25, 1.0, 1.0),
        )
        scaled_pipeline = newton.CollisionPipeline(scaled_model)
        self.assertTrue(scaled_pipeline.narrow_phase.mesh_sdf_texture_only)
        self.assertFalse(scaled_pipeline.narrow_phase.mesh_sdf_identity_scale_only)
        scaled_contacts = scaled_pipeline.contacts()
        scaled_pipeline.collide(scaled_model.state(), scaled_contacts)
        self.assertGreater(int(scaled_contacts.rigid_contact_count.numpy()[0]), 0)

        baked_mesh = self._create_non_convex_mesh()
        baked_mesh.build_sdf(max_resolution=16, scale=(1.25, 1.0, 1.0))
        baked_model, _mesh_body = self._build_mesh_vs_heightfield(
            baked_mesh,
            mesh_z=0.2,
            mesh_scale=(1.25, 1.0, 1.0),
        )
        baked_pipeline = newton.CollisionPipeline(baked_model)
        self.assertTrue(baked_pipeline.narrow_phase.mesh_sdf_texture_only)
        self.assertTrue(baked_pipeline.narrow_phase.mesh_sdf_identity_scale_only)
        baked_contacts = baked_pipeline.contacts()
        baked_pipeline.collide(baked_model.state(), baked_contacts)
        self.assertGreater(int(baked_contacts.rigid_contact_count.numpy()[0]), 0)
        baked_normals = baked_contacts.rigid_contact_normal.numpy()[
            : int(baked_contacts.rigid_contact_count.numpy()[0])
        ]
        self.assertTrue(np.isfinite(baked_normals).all())

    @unittest.skipUnless(_cuda_available, "mesh-heightfield collision requires CUDA")
    def test_non_convex_mesh_vs_heightfield_no_contact(self):
        """Test no contacts when non-convex mesh is far above heightfield."""
        mesh = self._create_non_convex_mesh()
        model, _mesh_body = self._build_mesh_vs_heightfield(mesh, mesh_z=5.0)
        state = model.state()

        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        contact_count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(contact_count, 0, f"Unexpected contacts: {contact_count}")

    def test_particle_heightfield_soft_contacts(self):
        """Test that particles generate soft contacts against heightfield via on-the-fly SDF."""
        builder = newton.ModelBuilder()
        hfield = Heightfield(
            data=np.zeros((8, 8), dtype=np.float32),
            nrow=8,
            ncol=8,
            hx=2.0,
            hy=2.0,
            min_z=0.0,
            max_z=1.0,
        )
        hfield_shape = builder.add_shape_heightfield(heightfield=hfield)
        builder.add_particle(pos=(0.0, 0.0, 0.02), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.05)

        model = builder.finalize()
        state = model.state()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)

        soft_count = int(contacts.soft_contact_count.numpy()[0])
        self.assertGreater(soft_count, 0)
        self.assertEqual(int(contacts.soft_contact_shape.numpy()[0]), hfield_shape)

    def test_create_from_mesh_sloped_plane(self):
        """Rasterize a sloped plane mesh and verify sampled heights and placement."""
        # A single-valued surface z = 0.5*x + 0.25*y over [0, 4] x [0, 8].
        xs = np.linspace(0.0, 4.0, 9, dtype=np.float32)
        ys = np.linspace(0.0, 8.0, 17, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        gz = 0.5 * gx + 0.25 * gy
        verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)

        rows, cols = gx.shape
        faces = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                v00 = r * cols + c
                v10 = v00 + 1
                v01 = v00 + cols
                v11 = v01 + 1
                faces += [v00, v10, v11, v00, v11, v01]
        mesh = wp.Mesh(
            points=wp.array(verts, dtype=wp.vec3),
            indices=wp.array(np.array(faces, dtype=np.int32), dtype=wp.int32),
        )

        hfield, xform = newton.Heightfield.create_from_mesh(mesh, resolution=0.5)

        # Grid dimensions: col -> x (extent 4), row -> y (extent 8) at 0.5 m spacing.
        self.assertEqual(hfield.ncol, 9)
        self.assertEqual(hfield.nrow, 17)
        self.assertAlmostEqual(hfield.hx, 2.0, places=5)
        self.assertAlmostEqual(hfield.hy, 4.0, places=5)

        # Placement centers the origin-centered grid on the mesh XY center.
        origin = wp.transform_get_translation(xform)
        self.assertAlmostEqual(origin[0], 2.0, places=4)
        self.assertAlmostEqual(origin[1], 4.0, places=4)

        # World heights (denormalized) must match the analytic plane at every sample.
        world = hfield.min_z + hfield.data * (hfield.max_z - hfield.min_z)
        expected = 0.5 * gx + 0.25 * gy
        assert_np_equal(world, expected.astype(np.float32), tol=1e-3)

    def test_rasterize_mesh_rejects_small_max_cells_per_axis(self):
        """Reject a maximum grid dimension smaller than two."""
        mesh = wp.Mesh(
            points=wp.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=wp.vec3,
            ),
            indices=wp.array([0, 1, 2], dtype=wp.int32),
        )

        with self.assertRaisesRegex(ValueError, "max_cells_per_axis must be at least 2"):
            newton.utils.rasterize_mesh_to_heightfield(mesh, resolution=0.5, max_cells_per_axis=1)

    def test_rasterize_mesh_missed_rays_use_floor(self):
        """Rasterize a mesh with a hole and verify missed rays fall back to min Z."""
        # A flat quad at z = 1 covering only the +x half (x in [1, 2]) of the bounds,
        # plus a lone low vertex at the origin so the mesh minimum Z is 0.
        verts = np.array(
            [[1.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 2.0, 1.0], [1.0, 2.0, 1.0], [0.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        faces = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
        mesh = wp.Mesh(points=wp.array(verts, dtype=wp.vec3), indices=wp.array(faces, dtype=wp.int32))

        heights, bounds = newton.utils.rasterize_mesh_to_heightfield(mesh, resolution=0.5)
        self.assertEqual(bounds, (0.0, 0.0, 2.0, 2.0))

        # Columns over the covered half (x >= 1) hit the quad at z = 1; columns over
        # the uncovered half (x < 1) miss and fall back to the mesh minimum Z (0).
        # Grid columns sample x = [0, 0.5, 1.0, 1.5, 2.0].
        expected = np.tile([0.0, 0.0, 1.0, 1.0, 1.0], (heights.shape[0], 1)).astype(np.float32)
        assert_np_equal(heights, expected, tol=1e-4)

    def test_heightfield_uniform_data_normalization_contract(self):
        """Rest spheres on uniform heightfields and verify the normalization contract.

        Uniform data has no range of its own and normalizes to zeros, so with
        an explicit ``min_z``/``max_z`` the surface sits at ``min_z`` — the
        same convention MuJoCo compiles for constant elevation, keeping
        ``SolverMuJoCo`` and the native pipeline in agreement. With the range
        auto-derived, ``min_z == max_z == value`` places the flat field at its
        value. Also guards the regression from issue #3897, where heightfield
        contact generation ignored elevation entirely.
        """

        def rest_z(hfield):
            builder = newton.ModelBuilder()
            builder.add_shape_heightfield(heightfield=hfield)
            sphere_body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), mass=1.0)
            builder.add_shape_sphere(body=sphere_body, radius=0.1)
            builder.gravity = wp.vec3(0.0, 0.0, -9.81)

            model = builder.finalize()
            solver = newton.solvers.SolverXPBD(model, iterations=10)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            control = model.control()
            dt = 0.002
            for _ in range(int(2.0 / dt)):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0
            return float(state_0.body_q.numpy()[sphere_body, 2])

        data = np.full((9, 9), 0.5, dtype=np.float32)
        # Explicit range: uniform data normalizes to zeros -> surface at min_z.
        z_explicit = rest_z(Heightfield(data=data, nrow=9, ncol=9, hx=4.0, hy=4.0, min_z=0.0, max_z=0.8))
        self.assertAlmostEqual(z_explicit, 0.1, delta=0.02)
        # Auto-derived range: min_z == max_z == 0.5 -> flat field at its value.
        z_auto = rest_z(Heightfield(data=data, nrow=9, ncol=9, hx=4.0, hy=4.0))
        self.assertAlmostEqual(z_auto, 0.6, delta=0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
