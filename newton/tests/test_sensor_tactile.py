# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the hydroelastic tactile sensor on generic box pads."""

import math
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.sensors import SensorTactile
from newton.tests.unittest_utils import get_selected_cuda_test_devices

PAD_HALF = (0.01, 0.01, 0.005)
PAD_KH = 1.0e8
OBJECT_KH = 4.0e8
# Linear pressure law: kh_pad * d_pad = kh_object * d_object with d_pad + d_object = overlap.
PAD_SHARE = OBJECT_KH / (PAD_KH + OBJECT_KH)
TOLERANCE = 1.0e-5  # SensorTactile default
# Reported depths lie in [true - tolerance, true]; allow float32 rounding on top.
ROUNDING = 1.0e-6


def _assert_depth(depth, expected):
    """Check readings against the sensor's one-sided accuracy bound."""
    depth = np.asarray(depth)
    np.testing.assert_array_less(depth, expected + ROUNDING)
    np.testing.assert_array_less(expected - TOLERANCE - ROUNDING, depth)


def _box_mesh(lower, upper):
    """Closed, outward-wound triangle mesh of an axis-aligned box."""
    (x0, y0, z0), (x1, y1, z1) = lower, upper
    vertices = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )  # fmt: skip
    return vertices, faces


def _rotation_z(angle):
    return wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle)


def _taxel_grid(spacing=0.003, count=5):
    """Taxels on the pad's top face with outward +z normals, row-major in x then y."""
    coords = (np.arange(count) - count // 2) * spacing
    xs, ys = np.meshgrid(coords, coords, indexing="ij")
    points = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, PAD_HALF[2])])
    normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    return points, normals


def _pad_cfg(margin=0.0, hydro=True):
    return newton.ModelBuilder.ShapeConfig(
        is_hydroelastic=hydro,
        kh=PAD_KH,
        gap=0.0,
        margin=margin,
        sdf_target_voxel_size=0.0005,
        sdf_narrow_band_range=(-0.006, 0.006),
    )


def _object_cfg(voxel=0.0005, band=0.004):
    return newton.ModelBuilder.ShapeConfig(
        is_hydroelastic=True,
        kh=OBJECT_KH,
        gap=0.0,
        margin=0.0,
        sdf_target_voxel_size=voxel,
        sdf_narrow_band_range=(-band, band),
    )


def _mesh_cfg(kh):
    """Shape config for meshes, which carry their own SDF."""
    return newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, kh=kh, gap=0.0, margin=0.0)


def _scene(object_half=(0.004, 0.004, 0.004), object_voxel=0.0005, margin=0.0, pad_hydro=True, object_band=0.004):
    builder = newton.ModelBuilder()
    pad = builder.add_body(label="pad_body")
    builder.add_shape_box(
        pad, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(margin, pad_hydro), label="pad"
    )
    obj = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05)), label="object_body")
    builder.add_shape_box(
        obj,
        hx=object_half[0],
        hy=object_half[1],
        hz=object_half[2],
        cfg=_object_cfg(object_voxel, object_band),
        label="object",
    )
    return builder


def _object_height(overlap, object_half_z):
    """Object body height that presses its bottom face ``overlap`` into the pad."""
    return PAD_HALF[2] + object_half_z - overlap


def _set_object_heights(model, state, heights):
    """Set the object body's z position in each world; bodies alternate pad, object."""
    body_q = state.body_q.numpy()
    for world, height in enumerate(heights):
        body_q[2 * world + 1, 2] = height
    state.body_q.assign(body_q)


class TestSensorTactile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        devices = get_selected_cuda_test_devices()
        if not devices:
            raise unittest.SkipTest("Hydroelastic fields require CUDA")
        cls.device = devices[0]
        cls.points, cls.normals = _taxel_grid()
        coords = cls.points[:, :2]
        cls.inside = np.all(np.abs(coords) < 0.0035, axis=1)  # under a 4 mm half-width object
        cls.model = _scene().finalize(device=cls.device)
        cls.pipeline = newton.CollisionPipeline(cls.model)

    def test_flat_press_and_release(self):
        """Read the pad's share of the overlap under a pressed box and zero elsewhere."""
        sensor = SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals)
        self.assertEqual(sensor.sensing_indices, [0])
        self.assertEqual(sensor.counterpart_indices, [[1]])
        np.testing.assert_allclose(sensor._reference_offset.numpy(), 0.0, atol=1.0e-6)

        state = self.model.state()
        overlap = 0.001
        _set_object_heights(self.model, state, [_object_height(overlap, 0.004)])
        sensor.update(state)
        depth = sensor.deformation.numpy()[0]
        status = sensor.status.numpy()[0]
        np.testing.assert_array_equal(status[self.inside], SensorTactile.Status.HIT)
        _assert_depth(depth[self.inside], overlap * PAD_SHARE)
        np.testing.assert_array_equal(status[~self.inside], 0)
        np.testing.assert_array_equal(depth[~self.inside], 0.0)

        _set_object_heights(self.model, state, [0.05])
        sensor.update(state)
        np.testing.assert_array_equal(sensor.status.numpy(), 0)
        np.testing.assert_array_equal(sensor.deformation.numpy(), 0.0)

    def test_worlds_are_independent(self):
        """Read only the sensor's own world and share one reference projection across worlds."""
        builder = newton.ModelBuilder()
        builder.replicate(_scene(), copy_count=3)
        model = builder.finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model)
        sensor = SensorTactile(model, pipeline, "*pad", self.points, self.normals)
        self.assertEqual(sensor.sensor_count, 3)
        self.assertEqual(sensor._reference_points.shape[0], 1)
        self.assertEqual(sensor.counterpart_indices, [[shape + 1] for shape in sensor.sensing_indices])

        overlaps = [0.0005, 0.0, 0.0012]
        state = model.state()
        heights = [_object_height(o, 0.004) if o > 0 else 0.05 for o in overlaps]
        _set_object_heights(model, state, heights)
        sensor.update(state)
        depth = sensor.deformation.numpy()
        status = sensor.status.numpy()
        for world, overlap in enumerate(overlaps):
            with self.subTest(world=world):
                if overlap > 0:
                    _assert_depth(depth[world, self.inside], overlap * PAD_SHARE)
                else:
                    np.testing.assert_array_equal(depth[world], 0.0)
                np.testing.assert_array_equal(status[world, ~self.inside], 0)

    def test_thin_object_narrower_than_search_interval(self):
        """Read a plate thinner than the initial search interval the same at a coarse and a fine one."""
        half_z = 0.0002
        model = _scene(object_half=(0.004, 0.004, half_z), object_voxel=0.00005).finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model)
        state = model.state()
        overlap = 0.0003
        _set_object_heights(model, state, [_object_height(overlap, half_z)])
        # Along the inward ray, the object depth is limited by its far face.
        # kh_pad * t = kh_object * (overlap - t) gives the same pad share.
        expected = overlap * PAD_SHARE
        readings = []
        # A search starts with at most 4096 intervals, so max_depth sets their width: 1 mm, then the default.
        for max_depth in (4.096, None):
            sensor = SensorTactile(model, pipeline, "pad", self.points, self.normals, max_depth=max_depth)
            sensor.update(state)
            np.testing.assert_array_equal(sensor.status.numpy()[0, self.inside], SensorTactile.Status.HIT)
            readings.append(sensor.deformation.numpy()[0])
        _assert_depth(readings[0][self.inside], expected)
        np.testing.assert_allclose(readings[0], readings[1], atol=TOLERANCE)

    def test_hidden_crossing_within_one_search_interval(self):
        """Find a pressure balance between two same-sign interval endpoints.

        The object has two plates. Along the inward ray, measured from the pad
        surface, plate 1 spans t in [-0.1, 0.3] mm and plate 2 spans [0.5, 1.1] mm.
        The balance (pad pressure minus object pressure) changes sign:
        * t = 0: -0.4e5 Pa (plate 1 is 0.1 mm deep).
        * t = 0.24 mm: zero, the first crossing.
        * t = 0.8 mm: -0.4e5 Pa again (inside plate 2).
        A search that checks only the 0.8 mm interval endpoints sees the same
        sign at both ends. It continues to plate 2's balance at 0.88 mm.
        """
        half = 0.004
        top = PAD_HALF[2]
        v1, f1 = _box_mesh((-half, -half, -0.0003), (half, half, 0.0001))
        v2, f2 = _box_mesh((-half, -half, -0.0011), (half, half, -0.0005))
        mesh = newton.Mesh(np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)]).ravel())
        mesh.build_sdf(device=self.device, target_voxel_size=0.00005, narrow_band_range=(-0.001, 0.001), margin=0.001)
        builder = newton.ModelBuilder()
        pad = builder.add_body(label="pad_body")
        builder.add_shape_box(pad, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(), label="pad")
        obj = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, top)), label="object_body")
        builder.add_shape_mesh(obj, mesh=mesh, cfg=_mesh_cfg(OBJECT_KH), label="object")
        model = builder.finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model)
        # 4096 intervals of 0.8 mm.
        sensor = SensorTactile(model, pipeline, "pad", self.points, self.normals, max_depth=0.0008 * 4096)
        sensor.update(model.state())
        np.testing.assert_array_equal(sensor.status.numpy()[0, self.inside], SensorTactile.Status.HIT)
        _assert_depth(sensor.deformation.numpy()[0, self.inside], 0.0003 * PAD_SHARE)

    def test_geometric_miss(self):
        """Report a geometric miss when an object is pushed through the whole pad.

        The pad is 10 mm thick, so its pressure peaks at kh * 5 mm. The object
        reaches 10.5 mm deep and is at least 2.5 mm deep sideways under the
        inner taxels. Its pressure stays higher along the whole ray, which
        ends where it leaves the pad's SDF domain on the far face.
        """
        model = _scene(object_half=(0.0055, 0.0055, 0.008), object_band=0.006).finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model)
        state = model.state()
        _set_object_heights(model, state, [_object_height(0.0105, 0.008)])
        sensor = SensorTactile(model, pipeline, "pad", self.points, self.normals)
        sensor.update(state)
        status = sensor.status.numpy()
        S = SensorTactile.Status
        # The miss is reported alone, so the caller decides whether it is valid.
        np.testing.assert_array_equal(status[0, self.inside], S.GEOMETRIC_MISS)
        np.testing.assert_array_equal(status[0, ~self.inside], 0)
        # The reading is the depth at which the ray leaves the pad.
        depth = sensor.deformation.numpy()[0]
        _assert_depth(depth[self.inside], 2.0 * PAD_HALF[2])
        np.testing.assert_array_equal(depth[~self.inside], 0.0)
        valid = (status & (S.NO_REFERENCE | S.UNRESOLVED | S.DEPTH_LIMIT)) == 0
        self.assertTrue(valid.all())
        np.testing.assert_array_equal((valid & ((status & S.GEOMETRIC_MISS) == 0))[0], ~self.inside)

    def test_sdf_domain_ends_on_surface(self):
        """Search a 1 um overlap only up to the face of the object's SDF domain."""
        sensor = SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals)
        state = self.model.state()
        overlap = 1.0e-6
        _set_object_heights(self.model, state, [_object_height(overlap, 0.004)])
        sensor.update(state)
        self.assertFalse(np.any(sensor.status.numpy() & SensorTactile.Status.UNRESOLVED))
        np.testing.assert_array_less(sensor.deformation.numpy(), overlap * PAD_SHARE + ROUNDING)

    def test_depth_limit(self):
        """Read max_depth with DEPTH_LIMIT, not no contact, for a balance beyond max_depth."""
        sensor = SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals, max_depth=0.0005)
        state = self.model.state()
        _set_object_heights(self.model, state, [_object_height(0.001, 0.004)])  # balance at 0.8 mm
        sensor.update(state)
        np.testing.assert_array_equal(sensor.status.numpy()[0, self.inside], SensorTactile.Status.DEPTH_LIMIT)
        depth = sensor.deformation.numpy()[0]
        np.testing.assert_array_equal(depth[self.inside], np.float32(0.0005))
        np.testing.assert_array_equal(depth[~self.inside], 0.0)

    def test_rotated_frames(self):
        """Read a tilted pad pressed by an object turned about the pad normal."""
        tilt = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 1.0, 0.0)), 0.4)
        pad_pose = wp.transform(wp.vec3(0.01, -0.02, 0.03), tilt)
        overlap = 0.0007
        relative = wp.transform(wp.vec3(0.0, 0.0, _object_height(overlap, 0.004)), _rotation_z(math.pi / 4))
        builder = newton.ModelBuilder()
        pad = builder.add_body(xform=pad_pose, label="pad_body")
        builder.add_shape_box(pad, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(), label="pad")
        obj = builder.add_body(xform=wp.transform_multiply(pad_pose, relative), label="object_body")
        builder.add_shape_box(obj, hx=0.004, hy=0.004, hz=0.004, cfg=_object_cfg(), label="object")
        model = builder.finalize(device=self.device)
        sensor = SensorTactile(model, newton.CollisionPipeline(model), "pad", self.points, self.normals)
        sensor.update(model.state())
        # Taxels in the object's frame: corners (3, 3) mm land 0.24 mm outside its side faces.
        c = math.cos(-math.pi / 4)
        s = math.sin(-math.pi / 4)
        x, y = self.points[:, 0], self.points[:, 1]
        inside = (np.abs(c * x - s * y) < 0.004) & (np.abs(s * x + c * y) < 0.004)
        self.assertEqual(int(inside.sum()), 5)
        np.testing.assert_array_equal(sensor.status.numpy()[0, inside], SensorTactile.Status.HIT)
        np.testing.assert_array_equal(sensor.status.numpy()[0, ~inside], 0)
        _assert_depth(sensor.deformation.numpy()[0, inside], overlap * PAD_SHARE)

    def test_deepest_object_wins(self):
        """Report the larger deformation when two objects touch one taxel."""
        builder = _scene()
        # Give the 2 mm box explicit mass properties; its own would fall below Newton's inertia floor.
        small = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.05)),
            mass=0.01,
            inertia=wp.mat33(np.eye(3) * 1.0e-6),
            lock_inertia=True,
            label="small_body",
        )
        small_cfg = _object_cfg()
        small_cfg.density = 0.0
        builder.add_shape_box(small, hx=0.001, hy=0.001, hz=0.001, cfg=small_cfg, label="small")
        model = builder.finalize(device=self.device)
        sensor = SensorTactile(model, newton.CollisionPipeline(model), "pad", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[1, 2]])
        state = model.state()
        body_q = state.body_q.numpy()
        body_q[1, 2] = _object_height(0.0005, 0.004)
        body_q[2, 2] = _object_height(0.0010, 0.001)
        state.body_q.assign(body_q)
        sensor.update(state)
        center = np.all(self.points[:, :2] == 0.0, axis=1)
        depth = sensor.deformation.numpy()[0]
        np.testing.assert_array_equal(sensor.status.numpy()[0, self.inside], SensorTactile.Status.HIT)
        _assert_depth(depth[center], 0.0010 * PAD_SHARE)
        _assert_depth(depth[self.inside & ~center], 0.0005 * PAD_SHARE)

    def test_sensors_read_each_other(self):
        """Read two pads pressed face to face, each with half the overlap at equal stiffness."""
        overlap = 0.0006
        builder = newton.ModelBuilder()
        lower = builder.add_body(label="lower_body")
        builder.add_shape_box(lower, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(), label="pad_lower")
        flipped = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi)
        upper = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * PAD_HALF[2] - overlap), flipped), label="upper_body"
        )
        builder.add_shape_box(upper, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(), label="pad_upper")
        model = builder.finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model)
        state = model.state()

        sensor = SensorTactile(model, pipeline, "pad_*", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[1], [0]])
        sensor.update(state)
        np.testing.assert_array_equal(sensor.status.numpy(), SensorTactile.Status.HIT)
        _assert_depth(sensor.deformation.numpy(), 0.5 * overlap)

    def test_missing_reference(self):
        """Warn and report NO_REFERENCE for taxels with no surface in range; raise for a pad with none."""
        points = np.vstack([self.points, [[0.0, 0.0, 0.03]]])
        normals = np.vstack([self.normals, [[0.0, 0.0, 1.0]]])
        with self.assertRaisesRegex(ValueError, "no undeformed sensor surface"):
            SensorTactile(self.model, self.pipeline, "pad", points[-1:], normals[-1:])
        with self.assertWarnsRegex(newton.NewtonWarning, "no undeformed sensor surface"):
            sensor = SensorTactile(self.model, self.pipeline, "pad", points, normals)
        state = self.model.state()
        _set_object_heights(self.model, state, [_object_height(0.001, 0.004)])
        sensor.update(state)
        self.assertEqual(sensor.status.numpy()[0, -1], SensorTactile.Status.NO_REFERENCE)
        self.assertEqual(sensor.deformation.numpy()[0, -1], 0.0)

    def test_object_filter(self):
        """Leave no counterparts when the object pattern excludes the touching shape."""
        sensor = SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals, counterpart_shapes="pad")
        self.assertEqual(sensor.counterpart_indices, [[]])
        state = self.model.state()
        _set_object_heights(self.model, state, [_object_height(0.001, 0.004)])
        sensor.update(state)
        np.testing.assert_array_equal(sensor.status.numpy(), 0)

    def test_reads_only_pipeline_hydroelastic_pairs(self):
        """Give no reading for a pair the pipeline does not route to hydroelastic contact."""
        builder = _scene()
        far = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.0)), label="far_body")
        builder.add_shape_box(far, hx=0.004, hy=0.004, hz=0.004, cfg=_object_cfg(), label="far")
        model = builder.finalize(device=self.device)
        state = model.state()
        _set_object_heights(model, state, [_object_height(0.001, 0.004)])
        explicit = newton.CollisionPipeline(
            model, broad_phase="explicit", shape_pairs_filtered=wp.array([[0, 2]], dtype=wp.vec2i, device=self.device)
        )
        sensor = SensorTactile(model, explicit, "pad", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[2]])
        sensor.update(state)
        np.testing.assert_array_equal(sensor.status.numpy(), 0)
        np.testing.assert_array_equal(sensor.deformation.numpy(), 0.0)
        sensor = SensorTactile(model, newton.CollisionPipeline(model), "pad", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[1, 2]])
        sensor.update(state)
        _assert_depth(sensor.deformation.numpy()[0, self.inside], 0.001 * PAD_SHARE)
        # SAP and NxN do not read an assigned pair array, so neither does the sensor.
        model.shape_contact_pairs = wp.array([[0, 2]], dtype=wp.vec2i, device=self.device)
        pipeline = newton.CollisionPipeline(model, broad_phase="sap")
        sensor = SensorTactile(model, pipeline, "pad", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[1, 2]])

    def test_reads_kinematic_pairs_the_pipeline_drops(self):
        """Read objects the pipeline excludes as immovable pairs on pose-driven kinematic pads."""
        builder = newton.ModelBuilder()
        pad = builder.add_body(is_kinematic=True, label="pad_body")
        builder.add_shape_box(pad, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(), label="pad")
        obj = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05)), is_kinematic=True, label="object_body")
        builder.add_shape_box(obj, hx=0.004, hy=0.004, hz=0.004, cfg=_object_cfg(), label="object")
        model = builder.finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model, include_static_kinematic_pairs=False)
        sensor = SensorTactile(model, pipeline, "pad", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[1]])
        state = model.state()
        _set_object_heights(model, state, [_object_height(0.001, 0.004)])
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
        sensor.update(state)
        _assert_depth(sensor.deformation.numpy()[0, self.inside], 0.001 * PAD_SHARE)

    def test_reference_on_coarse_domain_face(self):
        """Project onto faces where a coarse zero-margin SDF domain ends at the surface."""
        cfg = newton.ModelBuilder.ShapeConfig(
            is_hydroelastic=True,
            kh=PAD_KH,
            gap=0.0,
            margin=0.0,
            sdf_target_voxel_size=0.004,
            sdf_narrow_band_range=(-0.01, 0.01),
        )
        builder = newton.ModelBuilder()
        builder.add_shape_box(builder.add_body(), hx=0.01, hy=0.01, hz=0.01, cfg=cfg, label="pad")
        overlap = 0.005
        obj = builder.add_body(xform=wp.transform(wp.vec3(0.02 - overlap, 0.0, 0.0)))
        builder.add_shape_box(obj, hx=0.01, hy=0.01, hz=0.01, cfg=cfg, label="object")
        model = builder.finalize(device=self.device)
        normals = np.vstack([np.eye(3), -np.eye(3)])
        points = 0.01 * normals
        sensor = SensorTactile(model, newton.CollisionPipeline(model), "pad", points, normals)
        np.testing.assert_allclose(sensor._reference_offset.numpy(), 0.0, atol=1.0e-6)
        sensor.update(model.state())
        self.assertEqual(sensor.status.numpy()[0, 0], SensorTactile.Status.HIT)
        # Equal stiffness splits the overlap evenly.
        _assert_depth(sensor.deformation.numpy()[0, :1], 0.5 * overlap)

    def test_global_sensor_reads_world_objects(self):
        """Read an object that lives in a world from a pad in the global world."""
        builder = newton.ModelBuilder()
        pad = builder.add_body(label="pad_body")
        builder.add_shape_box(pad, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2], cfg=_pad_cfg(), label="pad")
        builder.begin_world()
        obj = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05)), label="object_body")
        builder.add_shape_box(obj, hx=0.004, hy=0.004, hz=0.004, cfg=_object_cfg(), label="object")
        builder.end_world()
        model = builder.finalize(device=self.device)
        self.assertEqual(model.shape_world.numpy().tolist(), [-1, 0])
        sensor = SensorTactile(model, newton.CollisionPipeline(model), "pad", self.points, self.normals)
        self.assertEqual(sensor.counterpart_indices, [[1]])
        state = model.state()
        _set_object_heights(model, state, [_object_height(0.001, 0.004)])
        sensor.update(state)
        _assert_depth(sensor.deformation.numpy()[0, self.inside], 0.001 * PAD_SHARE)

    def test_invalid_configuration(self):
        """Reject unsupported shapes, pipelines and parameters at construction."""
        with self.assertRaisesRegex(ValueError, "No sensing shapes matched"):
            SensorTactile(self.model, self.pipeline, "missing", self.points, self.normals)
        for shapes in ([2], [-1]):
            with self.assertRaisesRegex(ValueError, "sensing_shapes indices"):
                SensorTactile(self.model, self.pipeline, shapes, self.points, self.normals)
        for shapes in ([2], [2**100]):
            with self.assertRaisesRegex(ValueError, "counterpart_shapes indices"):
                SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals, counterpart_shapes=shapes)
        with self.assertRaisesRegex(ValueError, "max_depth must be finite and positive"):
            SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals, max_depth=1.0e-50)
        for kwargs in ({"reference_search": 1.0e308}, {"reference_search": 2.0e38}, {"max_depth": 1.0e308}):
            with self.assertRaisesRegex(ValueError, "must be finite and positive"):
                SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals, **kwargs)
        with self.assertRaisesRegex(ValueError, "tolerance must be finite and positive"):
            SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals, tolerance=1.0e-320)
        for normals, message in (
            (self.normals * 1.0e20, "finite length"),
            (self.normals.astype(np.float64) * 1.0e200, "must be finite"),
        ):
            with warnings.catch_warnings(), self.assertRaisesRegex(ValueError, message):
                warnings.simplefilter("error")
                SensorTactile(self.model, self.pipeline, "pad", self.points, normals)
        with self.assertRaisesRegex(ValueError, "taxel_normals"):
            SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals[:-1])

        model = _scene(margin=0.0005).finalize(device=self.device)
        with self.assertRaisesRegex(ValueError, "zero shape margin"):
            SensorTactile(model, newton.CollisionPipeline(model), "pad", self.points, self.normals)

        model = _scene(pad_hydro=False).finalize(device=self.device)
        pipeline = newton.CollisionPipeline(model)
        with self.assertRaisesRegex(ValueError, "hydroelastic"):
            SensorTactile(model, pipeline, "pad", self.points, self.normals)

    def test_cuda_graph_capture(self):
        """Follow pose changes when a captured update is replayed."""
        if wp.config.verify_cuda:
            self.skipTest("Graph capture is unavailable with CUDA error verification")
        sensor = SensorTactile(self.model, self.pipeline, "pad", self.points, self.normals)
        state = self.model.state()
        _set_object_heights(self.model, state, [0.05])
        sensor.update(state)
        with wp.ScopedCapture(device=self.device) as capture:
            sensor.update(state)
        overlap = 0.0008
        _set_object_heights(self.model, state, [_object_height(overlap, 0.004)])
        wp.capture_launch(capture.graph)
        _assert_depth(sensor.deformation.numpy()[0, self.inside], overlap * PAD_SHARE)


CUBE_HALF = 0.01  # Rigid-readout pads are 20 mm mesh cubes.
RIGID_TOLERANCE = 2.0e-6


def _bottom_taxels(spacing=0.002, count=9):
    """Taxels on a cube pad's bottom face with outward -z normals, row-major in x then y."""
    coords = (np.arange(count) - count // 2) * spacing
    xs, ys = np.meshgrid(coords, coords, indexing="ij")
    points = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, -CUBE_HALF)])
    normals = np.tile([0.0, 0.0, -1.0], (len(points), 1))
    return points, normals


def _rigid_cfg():
    return newton.ModelBuilder.ShapeConfig(
        is_hydroelastic=True, hydroelastic_rigid=True, kh=OBJECT_KH, gap=0.0, margin=0.0
    )


class TestSensorTactileRigid(unittest.TestCase):
    """Rigid hydroelastic objects are read by ray casting their mesh along each taxel's inward ray."""

    @classmethod
    def setUpClass(cls):
        devices = get_selected_cuda_test_devices()
        if not devices:
            raise unittest.SkipTest("Hydroelastic fields require CUDA")
        cls.device = devices[0]
        vertices, faces = _box_mesh(-np.full(3, CUBE_HALF), np.full(3, CUBE_HALF))
        cls.cube = newton.Mesh(vertices, faces.ravel(), compute_inertia=False)
        cls.cube.build_sdf(device=cls.device, target_voxel_size=0.0005, narrow_band_range=(-0.012, 0.012), margin=0.005)

    def _model(self, objects, pad_pose, pad_mesh=None, scales=None):
        """Pad body at ``pad_pose`` and object bodies ``(vertices, faces, pose, rigid)`` with optional shape scales."""
        builder = newton.ModelBuilder()
        pad = builder.add_body(xform=pad_pose, label="pad_body")
        builder.add_shape_mesh(pad, mesh=pad_mesh or self.cube, cfg=_mesh_cfg(PAD_KH), label="pad")
        for index, (vertices, faces, pose, rigid) in enumerate(objects):
            mesh = newton.Mesh(vertices, faces.ravel(), compute_inertia=False)
            if rigid:
                cfg = _rigid_cfg()
            else:
                mesh.build_sdf(device=self.device, target_voxel_size=0.0002, margin=0.002)
                cfg = _mesh_cfg(OBJECT_KH)
            body = builder.add_body(xform=pose, mass=0.01, inertia=wp.mat33(np.eye(3) * 1.0e-6), label=f"body{index}")
            scale = scales[index] if scales is not None else None
            builder.add_shape_mesh(body, mesh=mesh, scale=scale, cfg=cfg, label=f"object{index}")
        return builder.finalize(device=self.device)

    def _read(self, model, points, normals, **kwargs):
        sensor = SensorTactile(model, newton.CollisionPipeline(model), "pad", points, normals, **kwargs)
        sensor.update(model.state())
        return sensor, sensor.deformation.numpy()[0], sensor.status.numpy()[0]

    @staticmethod
    def _pressed_pose(q, top, tilt=0.0):
        """Cube pose whose bottom-face centre sits ``q`` below height ``top``, tilted about x."""
        rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt)
        bottom = wp.quat_rotate(rotation, wp.vec3(0.0, 0.0, -CUBE_HALF))
        return wp.transform(wp.vec3(0.0, 0.0, top - q) - bottom, rotation)

    def test_reads_front_face_after_passing_thin_wall(self):
        """Read a thin wall's near face from reference points beyond its far face."""
        q, half_t = 0.003, 0.0006
        slab = (*_box_mesh((-0.016, -0.016, -half_t), (0.016, 0.016, half_t)), wp.transform_identity(), True)
        points, normals = _bottom_taxels()
        model = self._model([slab], self._pressed_pose(q, half_t))
        _, depth, status = self._read(model, points, normals)
        np.testing.assert_array_equal(status, SensorTactile.Status.HIT)
        np.testing.assert_allclose(depth, q, rtol=0.0, atol=RIGID_TOLERANCE)

    def test_two_rigid_objects_on_one_ray_read_the_deeper(self):
        """Report the larger of two rigid objects' readings on one ray, whatever their order.

        Each object contributes its nearest accepted crossing: the slab's top face 0.5 mm in, and
        the top face of a plate embedded 1.5 mm in. With ``max_depth`` short of the plate only the
        slab is read.
        """
        q = 0.5e-3
        slab = (*_box_mesh((-0.012, -0.012, -0.0012), (0.012, 0.012, 0.0)), wp.transform_identity(), True)
        plate = (*_box_mesh((-0.01, -0.01, 0.0008), (0.01, 0.01, 0.001)), wp.transform_identity(), True)
        points, normals = _bottom_taxels()
        for order in ((slab, plate), (plate, slab)):
            model = self._model(list(order), self._pressed_pose(q, 0.0))
            for max_depth, expected in ((0.006, q + 0.001), (0.0012, q)):
                with self.subTest(slab_first=order[0] is slab, max_depth=max_depth):
                    _, depth, status = self._read(model, points, normals, max_depth=max_depth)
                    np.testing.assert_array_equal(status, SensorTactile.Status.HIT)
                    np.testing.assert_allclose(depth, expected, rtol=0.0, atol=RIGID_TOLERANCE)

    def test_thin_plate_far_off_the_ray_axis(self):
        """Read a 10 um plate whose mesh is stored 50 m off the ray's axis, without stepping over it."""
        q, half_t, offset = 2.0e-3, 5.0e-6, 50.0
        vertices, faces = _box_mesh((-0.016, -0.016, -half_t), (0.016, 0.016, half_t))
        shift = np.array([offset, 0.0, 0.0], dtype=np.float32)
        builder = newton.ModelBuilder()
        pad = builder.add_body(xform=self._pressed_pose(q, half_t), label="pad_body")
        builder.add_shape_mesh(pad, mesh=self.cube, cfg=_mesh_cfg(PAD_KH), label="pad")
        builder.add_shape_mesh(
            -1,
            xform=wp.transform(wp.vec3(-offset, 0.0, 0.0)),
            mesh=newton.Mesh(vertices + shift, faces.ravel(), compute_inertia=False),
            cfg=_rigid_cfg(),
            label="far_plate",
        )
        model = builder.finalize(device=self.device)
        points, normals = _bottom_taxels()
        _, depth, status = self._read(model, points, normals, max_depth=0.005)
        np.testing.assert_array_equal(status, SensorTactile.Status.HIT)
        np.testing.assert_allclose(depth, q, rtol=0.0, atol=RIGID_TOLERANCE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
