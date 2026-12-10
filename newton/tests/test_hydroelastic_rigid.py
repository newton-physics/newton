# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for rigid-versus-compliant hydroelastic contact."""

import unittest

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning, ShapeFlags
from newton._src.geometry.hydroelastic_rigid import (
    RigidSurfaceSamples,
    build_rigid_surface_samples,
    rigid_sample_count,
    validate_rigid_mesh,
)
from newton._src.geometry.sdf_hydroelastic import _MAX_FACE_FINGERPRINT
from newton.tests.unittest_utils import StdOutCapture, get_selected_cuda_test_devices


def _box_mesh(*, drop_triangle=False, flip=False):
    mesh = newton.Mesh.create_box(0.05, 0.04, 0.03, compute_normals=False, compute_uvs=False, compute_inertia=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    indices = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
    if drop_triangle:
        indices = indices[1:]
    if flip:
        indices = indices[:, ::-1]
    return newton.Mesh(vertices, np.ascontiguousarray(indices).ravel(), compute_inertia=False)


def _mesh_area(vertices, indices, scale=(1.0, 1.0, 1.0)):
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3) * np.asarray(scale, dtype=np.float64)
    t = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    return 0.5 * float(np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum())


def _box_arrays(hx=0.01, hy=0.01, hz=0.01):
    mesh = newton.Mesh.create_box(hx, hy, hz, compute_normals=False, compute_uvs=False, compute_inertia=False)
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)


def _icosphere(radius=0.01, subdivisions=1):
    t = (1.0 + 5.0**0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t)]
    verts += [(t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2)]
    faces += [(10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5)]
    faces += [(2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    cache = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = verts[a] + verts[b]
            verts.append(m / np.linalg.norm(m))
            cache[key] = len(verts) - 1
        return cache[key]

    for _ in range(subdivisions):
        faces = [
            f
            for a, b, c in faces
            for f in (
                (a, mid(a, b), mid(a, c)),
                (b, mid(b, c), mid(b, a)),
                (c, mid(c, a), mid(c, b)),
                (mid(a, b), mid(b, c), mid(c, a)),
            )
        ]
    return (np.asarray(verts) * radius).astype(np.float32), np.asarray(faces, dtype=np.int32)


class TestRigidSamples(unittest.TestCase):
    def test_area_is_conserved(self):
        """Keep the summed sample area equal to the mesh area at two spacings."""
        box = _box_arrays()
        sphere = _icosphere()
        for name, (v, idx) in (("box", box), ("icosphere", sphere)):
            expected = _mesh_area(v, idx)
            for spacing in (1.0e-3, 2.5e-4):
                with self.subTest(mesh=name, spacing=spacing):
                    s = build_rigid_surface_samples(v, idx, (1.0, 1.0, 1.0), spacing)
                    self.assertIsInstance(s, RigidSurfaceSamples)
                    self.assertAlmostEqual(float(s.areas.sum(dtype=np.float64)) / expected, 1.0, delta=1.0e-5)

    def test_mirrored_scale_keeps_normals_outward(self):
        """Sample a mirrored mesh like the same geometry stored unmirrored, normals outward."""
        # An asymmetric closed mesh: a box stretched, shifted and with one corner pulled out.
        v, idx = _box_arrays()
        v = v * np.array([1.0, 1.5, 0.7], dtype=np.float32) + np.array([0.004, -0.002, 0.001], dtype=np.float32)
        # create_box duplicates vertices per face; move every copy so the mesh stays closed.
        v[np.all(v == v[0], axis=1)] += np.array([-0.004, -0.003, -0.002], dtype=np.float32)
        validate_rigid_mesh(v, idx, "fixture")
        for scale in ((-1.0, 1.0, 1.0), (-1.0, -1.0, -1.0), (-1.0, -1.0, 1.0), (2.0, -0.5, 1.0)):
            with self.subTest(scale=scale):
                s = build_rigid_surface_samples(v, idx, scale, 1.0e-3)
                # The same geometry stored unmirrored: scaled vertices, outward winding.
                mirrored = float(np.prod(scale)) < 0.0
                eq_idx = idx[:, ::-1] if mirrored else idx
                eq = build_rigid_surface_samples(v * np.asarray(scale, dtype=np.float32), eq_idx, (1, 1, 1), 1.0e-3)
                self.assertAlmostEqual(float(s.areas.sum(dtype=np.float64)), float(eq.areas.sum(dtype=np.float64)))

                def rows(samples):
                    real = samples.areas > 0.0
                    r = np.round(np.column_stack((samples.points[real], samples.normals[real])).astype(np.float64), 6)
                    return r[np.lexsort(r[:, ::-1].T)]

                np.testing.assert_allclose(rows(s), rows(eq), atol=2.0e-6)
                # Outward: the sum of n * area over a closed surface is zero, n . x * area sums to 3 V > 0.
                real = s.areas > 0.0
                flux = float(np.einsum("ij,ij,i->", s.normals[real], s.points[real], s.areas[real].astype(np.float64)))
                self.assertGreater(flux, 0.0)

    def test_tiny_spacing_count_stays_finite(self):
        """Count samples for a spacing far too small without overflowing, so the limit error can report it."""
        v, idx = _box_arrays()
        self.assertGreater(rigid_sample_count(v, idx, (1.0, 1.0, 1.0), 1.0e-160), 2**21)


class TestRigidFlag(unittest.TestCase):
    def test_flag_round_trips(self):
        """Round-trip the rigid flag through ShapeConfig.flags."""
        cfg = newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, hydroelastic_rigid=True)
        flags = int(cfg.flags)
        self.assertTrue(flags & ShapeFlags.HYDROELASTIC)
        self.assertTrue(flags & ShapeFlags.HYDROELASTIC_RIGID)
        restored = newton.ModelBuilder.ShapeConfig()
        restored.flags = flags
        self.assertTrue(restored.hydroelastic_rigid)
        restored.flags = flags & ~int(ShapeFlags.HYDROELASTIC_RIGID)
        self.assertFalse(restored.hydroelastic_rigid)

    def test_rigid_requires_hydroelastic_and_mesh(self):
        """Reject the rigid flag without is_hydroelastic or on a non-mesh shape."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        with self.assertRaisesRegex(ValueError, "requires is_hydroelastic"):
            builder.add_shape_mesh(
                body, mesh=_box_mesh(), cfg=builder.ShapeConfig(is_hydroelastic=False, hydroelastic_rigid=True)
            )
        with self.assertRaisesRegex(ValueError, "only supported for mesh shapes"):
            builder.add_shape_box(
                body,
                hx=0.01,
                hy=0.01,
                hz=0.01,
                cfg=builder.ShapeConfig(is_hydroelastic=True, hydroelastic_rigid=True, sdf_max_resolution=32),
            )

    def test_open_and_inward_meshes_rejected(self):
        """Reject open and inward-wound rigid meshes in add_shape_mesh, naming the label."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        cfg = builder.ShapeConfig(is_hydroelastic=True, hydroelastic_rigid=True)
        for name, mesh in (("open_box", _box_mesh(drop_triangle=True)), ("inward_box", _box_mesh(flip=True))):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    builder.add_shape_mesh(body, mesh=mesh, cfg=cfg, label=name)
        builder.add_shape_mesh(body, mesh=_box_mesh(), cfg=cfg, label="good_box")

    def test_scale_is_checked_in_float32(self):
        """Reject a scale component that underflows to zero or overflows in the stored float32."""
        from newton._src.geometry.hydroelastic_rigid import check_rigid_scale  # noqa: PLC0415

        for bad in (1.0e-50, 1.0e39):
            with self.subTest(scale=bad), self.assertRaisesRegex(ValueError, "finite, non-zero"):
                check_rigid_scale((1.0, bad, 1.0), "wall")
        check_rigid_scale((-1.0, 2.0, 1.0e-30), "wall")


class TestRigidRouting(unittest.TestCase):
    """Rigid-compliant pairs get their own buffer; rigid-rigid pairs stay ordinary."""

    P, R1, R2, C, N = range(5)
    MODES = ("explicit", "nxn", "sap")

    @classmethod
    def setUpClass(cls):
        devices = get_selected_cuda_test_devices()
        if not devices:
            raise unittest.SkipTest("Hydroelastic fields require CUDA")
        cls.device = devices[0]

    def _model(self, *, with_box=True, with_object=True, rigid=True):
        builder = newton.ModelBuilder()
        compliant = builder.ShapeConfig(
            is_hydroelastic=True,
            kh=1.0e8,
            gap=0.0,
            margin=0.0,
            sdf_target_voxel_size=0.002,
            sdf_narrow_band_range=(-0.01, 0.01),
        )
        brick = builder.ShapeConfig(is_hydroelastic=True, hydroelastic_rigid=True, kh=1.0e8, gap=0.0, margin=0.0)
        # Every shape overlaps its intended partners by 1-2 mm; R1 and R2 overlap each other.
        pad = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0)), label="pad")
        builder.add_shape_box(pad, hx=0.01, hy=0.01, hz=0.01, cfg=compliant, label="pad")
        for name, y in (("r1", -0.005), ("r2", 0.005)):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.006, y, 0.012)), label=name)
            if rigid:
                mesh = newton.Mesh.create_box(
                    0.008, 0.006, 0.004, compute_normals=False, compute_uvs=False, compute_inertia=False
                )
                builder.add_shape_mesh(body, mesh=mesh, cfg=brick, label=name)
            else:
                builder.add_shape_box(body, hx=0.008, hy=0.006, hz=0.004, cfg=compliant, label=name)
        if with_object:
            obj = builder.add_body(xform=wp.transform(wp.vec3(0.012, 0.0, 0.0)), label="object")
            builder.add_shape_box(obj, hx=0.01, hy=0.01, hz=0.01, cfg=compliant, label="object")
        if with_box:
            box = builder.add_body(xform=wp.transform(wp.vec3(0.006, 0.0, -0.015)), label="box")
            builder.add_shape_box(box, hx=0.006, hy=0.006, hz=0.006, cfg=builder.ShapeConfig(gap=0.0), label="box")
        return builder.finalize(device=self.device)

    def _pipeline(self, model, mode, **kwargs):
        return newton.CollisionPipeline(
            model, broad_phase=mode, rigid_contact_max=4000, max_triangle_pairs=20000, **kwargs
        )

    @staticmethod
    def _routed(pipe):
        narrow = pipe.narrow_phase
        n = int(narrow.shape_pairs_rigid_hydro_count.numpy()[0])
        rigid = set(map(tuple, narrow.shape_pairs_rigid_hydro.numpy()[:n].tolist()))
        n = int(narrow.shape_pairs_sdf_sdf_count.numpy()[0])
        compliant = set(map(tuple, np.sort(narrow.shape_pairs_sdf_sdf.numpy()[:n], axis=1).tolist()))
        return rigid, compliant

    @staticmethod
    def _contact_pairs(contacts):
        n = int(contacts.rigid_contact_count.numpy()[0])
        pairs = np.column_stack((contacts.rigid_contact_shape0.numpy()[:n], contacts.rigid_contact_shape1.numpy()[:n]))
        return set(map(tuple, np.sort(pairs, axis=1).tolist()))

    def test_pair_classification(self):
        """Route rigid-compliant pairs to the rigid buffer and rigid-rigid pairs to ordinary contact."""
        P, R1, R2, C = self.P, self.R1, self.R2, self.C
        model = self._model()
        expected_rigid = {(R1, P), (R2, P), (R1, C), (R2, C)}
        for mode in self.MODES:
            with self.subTest(mode=mode):
                pipe = self._pipeline(model, mode)
                self.assertEqual(pipe.hydroelastic_sdf._rigid_pair_capacity, 4)
                self.assertEqual(pipe.hydroelastic_sdf.max_num_shape_pairs, 1)
                contacts = pipe.contacts()
                pipe.collide(model.state(), contacts)
                rigid, compliant = self._routed(pipe)
                self.assertEqual(int(pipe.narrow_phase.shape_pairs_rigid_hydro_count.numpy()[0]), len(expected_rigid))
                self.assertEqual(rigid, expected_rigid)
                self.assertEqual(compliant, {(P, C)})
                pairs = self._contact_pairs(contacts)
                self.assertIn((P, C), pairs)
                self.assertIn((R1, R2), pairs)
                # The rigid stage turns every routed rigid-compliant pair into contacts.
                self.assertLessEqual({tuple(sorted(p)) for p in expected_rigid}, pairs)

    def test_direct_hydroelastic_sdf_rejects_rigid_shapes(self):
        """Refuse a model with rigid shapes in a HydroelasticSDF built without rigid support."""
        from newton._src.sim.collide import write_contact  # noqa: PLC0415

        HydroelasticSDF = newton.geometry.HydroelasticSDF
        for rigid in (True, False):
            with self.subTest(rigid=rigid):
                model = self._model(rigid=rigid)
                pipe = self._pipeline(model, "explicit")
                built = pipe.hydroelastic_sdf
                # Same sizing as the pipeline's, but constructed directly: no rigid stage.
                direct = HydroelasticSDF(
                    num_shape_pairs=max(built.max_num_shape_pairs, 1),
                    total_num_tiles=built.total_num_tiles,
                    total_num_active_tiles=built.total_num_active_tiles,
                    shape_material_kh=model.shape_material_kh,
                    n_shapes=model.shape_count,
                    device=self.device,
                    writer_func=write_contact,
                )
                self.assertFalse(direct._rigid_support_checked)
                direct._prepare_shape_sdf_data(model._texture_sdf_data, model._shape_sdf_index)
                pipe.narrow_phase.hydroelastic_sdf = direct
                contacts = pipe.contacts()
                if rigid:
                    with self.assertRaisesRegex(ValueError, "without rigid-compliant support"):
                        pipe.collide(model.state(), contacts)
                else:
                    pipe.collide(model.state(), contacts)
                    self.assertTrue(direct._rigid_support_checked)

    def test_supplied_narrow_phase_needs_rigid_pair_capacity(self):
        """Reject a supplied narrow phase whose hydroelastic stage was built for other rigid-compliant pairs."""
        P, R1, R2, C = self.P, self.R1, self.R2, self.C

        def pairs(*rows):
            return wp.array(rows, dtype=wp.vec2i, device=self.device)

        model = self._model()
        built = newton.CollisionPipeline(model, broad_phase="explicit", shape_pairs_filtered=pairs((P, C), (R1, R2)))
        self.assertEqual(built.hydroelastic_sdf._rigid_pair_capacity, 0)
        with self.assertRaisesRegex(ValueError, "rigid-compliant hydroelastic pairs"):
            newton.CollisionPipeline(
                model,
                broad_phase=built.broad_phase,
                narrow_phase=built.narrow_phase,
                shape_pairs_filtered=pairs((P, C), (R1, P)),
            )
        # A list of the same length that swaps in a rigid shape the stage never sampled.
        built = newton.CollisionPipeline(model, broad_phase="explicit", shape_pairs_filtered=pairs((P, C), (R1, P)))
        with self.assertRaisesRegex(ValueError, "rigid-compliant hydroelastic pairs"):
            newton.CollisionPipeline(
                model,
                broad_phase=built.broad_phase,
                narrow_phase=built.narrow_phase,
                shape_pairs_filtered=pairs((P, C), (R2, P)),
            )

    def test_explicit_pair_needs_compliant_sdf(self):
        """Reject an explicit rigid-compliant pair whose compliant shape has collisions off and no SDF."""
        builder = newton.ModelBuilder()
        pad_cfg = builder.ShapeConfig(is_hydroelastic=True, has_shape_collision=False, gap=0.0)
        builder.add_shape_box(builder.add_body(), hx=0.01, hy=0.01, hz=0.01, cfg=pad_cfg)
        wall_cfg = builder.ShapeConfig(is_hydroelastic=True, hydroelastic_rigid=True, gap=0.0)
        wall = newton.Mesh.create_box(0.016, 0.016, 0.0006, compute_inertia=False)
        builder.add_shape_mesh(builder.add_body(), mesh=wall, cfg=wall_cfg)
        model = builder.finalize(device=self.device)
        self.assertLess(int(model._shape_sdf_index.numpy()[0]), 0)
        with self.assertRaisesRegex(ValueError, "requires SDF data"):
            newton.CollisionPipeline(
                model,
                broad_phase="explicit",
                shape_pairs_filtered=wp.array([[1, 0]], dtype=wp.vec2i, device=self.device),
            )

    def test_speculative_ignores_rigid_rigid_pairs(self):
        """Allow speculative contact for rigid-rigid pairs and refuse it with a rigid-compliant pair."""
        # Rigid-rigid pairs are ordinary contacts, so speculative contact accepts them.
        builder = newton.ModelBuilder()
        cfg = builder.ShapeConfig(is_hydroelastic=True, hydroelastic_rigid=True, gap=0.0, margin=0.0)
        for y in (-0.005, 0.005):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, y, 0.0)))
            mesh = newton.Mesh.create_box(0.008, 0.006, 0.004, compute_normals=False, compute_uvs=False)
            builder.add_shape_mesh(body, mesh=mesh, cfg=cfg)
        bricks = builder.finalize(device=self.device)
        with_pad = self._model(with_box=False, with_object=False)
        for mode in self.MODES:
            with self.subTest(mode=mode):
                pipe = self._pipeline(bricks, mode, speculative_contact_gap_max=0.01)
                self.assertIsNone(pipe.hydroelastic_sdf)
                contacts = pipe.contacts()
                pipe.collide(bricks.state(), contacts, dt=1.0e-3)
                self.assertEqual(self._contact_pairs(contacts), {(0, 1)})
                with self.assertRaises(NotImplementedError):
                    self._pipeline(with_pad, mode, speculative_contact_gap_max=0.01)

    def test_unsupported_options_raise(self):
        """Refuse reduce_contacts=False and output_contact_surface=True with rigid shapes."""
        model = self._model()
        for mode in self.MODES:
            for option, value in (("reduce_contacts", False), ("output_contact_surface", True)):
                with self.subTest(mode=mode, option=option):
                    config = newton.geometry.HydroelasticSDF.Config(**{option: value})
                    with self.assertRaisesRegex(ValueError, option):
                        self._pipeline(model, mode, sdf_hydroelastic_config=config)


def _shape_wrench(contacts, model, state, shape, origin=(0.0, 0.0, 0.0)):
    """Return the summed contact force [N] on ``shape`` and its torque [N·m] about ``origin``.

    Both are in world frame. Each force acts at the contact point on ``shape``'s side.
    """
    n = int(contacts.rigid_contact_count.numpy()[0])
    if n == 0:
        return np.zeros(3), np.zeros(3)
    shape0 = contacts.rigid_contact_shape0.numpy()[:n]
    shape1 = contacts.rigid_contact_shape1.numpy()[:n]
    normals = contacts.rigid_contact_normal.numpy()[:n].astype(np.float64)
    stiffness = contacts.rigid_contact_stiffness.numpy()[:n].astype(np.float64)
    shape_body = model.shape_body.numpy()
    body_q = state.body_q.numpy().astype(np.float64)

    def world(points, shapes):
        bodies = shape_body[shapes]
        q = body_q[np.maximum(bodies, 0)]
        pos, quat = q[:, :3], q[:, 3:]
        xyz, w = quat[:, :3], quat[:, 3:4]
        t = 2.0 * np.cross(xyz, points)
        rotated = points + w * t + np.cross(xyz, t)
        return np.where((bodies >= 0)[:, None], rotated + pos, points)

    p0 = world(contacts.rigid_contact_point0.numpy()[:n].astype(np.float64), shape0)
    p1 = world(contacts.rigid_contact_point1.numpy()[:n].astype(np.float64), shape1)
    penetration = -np.einsum("ij,ij->i", p1 - p0, normals)
    active = (penetration > 0.0) & ((shape0 == shape) | (shape1 == shape))
    sign = np.where(shape1 == shape, 1.0, -1.0)
    forces = (sign * stiffness * penetration * active)[:, None] * normals
    points = np.where((shape1 == shape)[:, None], p1, p0)
    torque = np.cross(points - np.asarray(origin, dtype=np.float64), forces).sum(axis=0)
    return forces.sum(axis=0), torque


def _pad_force(contacts, model, state, pad):
    """Return the summed contact force on shape ``pad`` [N] in world frame.

    Each exported contact applies ``stiffness * penetration`` along its normal, which points
    from ``shape0`` to ``shape1``; ``shape1`` is pushed along the normal.
    """
    return _shape_wrench(contacts, model, state, pad)[0]


class TestRigidForce(unittest.TestCase):
    """A compliant pad pressed on a rigid slab is resisted by the pad's own pressure field."""

    KH = 3.1641e8
    HALF = 0.01  # 20 mm pad cube
    VOXEL = 5.0e-4
    SLAB_HALF_T = 0.6e-3  # 1.2 mm slab
    SLAB_HALF = 0.016
    DEPTHS = (0.25e-3, 0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3, 3.0e-3)

    @classmethod
    def setUpClass(cls):
        devices = get_selected_cuda_test_devices()
        if not devices:
            raise unittest.SkipTest("Hydroelastic fields require CUDA")
        cls.device = devices[0]
        cls.pad_mesh = newton.Mesh.create_box(
            cls.HALF, cls.HALF, cls.HALF, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        cls.pad_mesh.build_sdf(device=cls.device, target_voxel_size=cls.VOXEL, margin=0.002)

    def _slab_mesh(self, hx, hy, *, compliant=False):
        mesh = newton.Mesh.create_box(
            hx, hy, self.SLAB_HALF_T, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        if compliant:
            mesh.build_sdf(device=self.device, target_voxel_size=2.0e-4, margin=0.002)
        return mesh

    def _scene(
        self,
        q,
        *,
        pads=((0.0, 0.0),),
        slabs=((0.0, 0.0, None, None),),
        slab_rigid=True,
        pad_kh=None,
        slab_kh=None,
        buffer_fraction=1.0,
        deterministic=False,
        sample_spacing=None,
        slab_mesh=None,
        slab_scale=None,
        slab_scales=None,
        pad_margin=0.0,
        slab_margin=0.0,
    ):
        """Pads at ``(x, y)`` pressed ``q`` into slabs ``(x, y, hx, hy)``; returns model, pipeline, pads, slabs.

        ``slab_mesh`` and ``slab_scale`` replace every slab's mesh and scale; ``slab_scales``
        gives one scale per slab instead.
        """
        builder = newton.ModelBuilder()
        pad_cfg = builder.ShapeConfig(is_hydroelastic=True, kh=pad_kh or self.KH, gap=0.0, margin=pad_margin)
        slab_cfg = builder.ShapeConfig(
            is_hydroelastic=True,
            hydroelastic_rigid=slab_rigid,
            kh=slab_kh or self.KH,
            gap=0.0,
            margin=slab_margin,
        )
        slab_shapes = []
        for index, (x, y, hx, hy) in enumerate(slabs):
            body = builder.add_body(xform=wp.transform(wp.vec3(x, y, 0.0)), label="slab")
            mesh = slab_mesh or self._slab_mesh(hx or self.SLAB_HALF, hy or self.SLAB_HALF, compliant=not slab_rigid)
            scale = slab_scales[index] if slab_scales is not None else slab_scale
            slab_shapes.append(builder.add_shape_mesh(body, mesh=mesh, scale=scale, cfg=slab_cfg))
        pad_shapes = []
        for x, y in pads:
            z = self.SLAB_HALF_T + self.HALF - q
            body = builder.add_body(xform=wp.transform(wp.vec3(x, y, z)), label="pad")
            pad_shapes.append(builder.add_shape_mesh(body, mesh=self.pad_mesh, cfg=pad_cfg))
        model = builder.finalize(device=self.device)
        config = newton.geometry.HydroelasticSDF.Config(
            rigid_buffer_fraction=buffer_fraction, rigid_sample_spacing=sample_spacing
        )
        pipeline = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            rigid_contact_max=20000,
            sdf_hydroelastic_config=config,
            deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED,
        )
        return model, pipeline, pad_shapes, slab_shapes

    def _set_depth(self, model, state, q, pad_shapes):
        body_q = state.body_q.numpy()
        for shape in pad_shapes:
            body_q[model.shape_body.numpy()[shape], 2] = self.SLAB_HALF_T + self.HALF - q
        state.body_q.assign(body_q)

    @staticmethod
    def _collide(model, pipeline, state=None):
        state = state or model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        return state, contacts

    def _field_integral(self, q):
        """Normal force of the pad's linear pressure field on a slab pressed ``q`` deep.

        The pad's field is ``kh`` times the distance to its boundary, so the slab's top face
        sees ``kh * min(q, s)`` with ``s`` the in-plane distance to the pad's sides, which is
        ``A * kh * q`` less a rim of width ``q``. Past the slab thickness ``t`` its bottom face
        is inside the pad too, at height ``h = q - t``: where ``s < h`` the field points
        sideways, the face is admissible (``c = 0``) and pushes the pad back with ``kh * s``.
        """
        side = 2.0 * self.HALF
        top = side * side * q - 2.0 * side * q * q + 4.0 / 3.0 * q**3
        h = max(q - 2.0 * self.SLAB_HALF_T, 0.0)
        bottom = 2.0 * side * h * h - 8.0 / 3.0 * h**3
        return self.KH * (top - bottom)

    def test_thin_wall_force_grows_with_indentation(self):
        """Match the pad field's integral over a thin rigid slab and keep growing past its thickness."""
        model, pipeline, (pad,), _ = self._scene(self.DEPTHS[0])
        stage = pipeline.hydroelastic_sdf._rigid_stage
        self.assertIsNotNone(stage)
        stage._sample_wrench = wp.zeros((stage.rigid_pair_capacity, 6), dtype=float, device=self.device)
        state = model.state()
        area = (2.0 * self.HALF) ** 2
        forces = []
        for q in self.DEPTHS:
            self._set_depth(model, state, q, [pad])
            _, contacts = self._collide(model, pipeline, state)
            force = _pad_force(contacts, model, state, pad)
            forces.append(force[2])
            expected = self._field_integral(q)
            with self.subTest(q=q):
                # Pushes the pad up, away from the slab, with no net sideways force.
                self.assertGreater(force[2], 0.0)
                self.assertLess(abs(force[0]) + abs(force[1]), 1.0e-3 * force[2])
                self.assertAlmostEqual(force[2] / expected, 1.0, delta=0.05)
                # The rim of width q, where the field is shallower, keeps it below A * kh * q.
                self.assertLess(force[2], area * self.KH * q)
                if q <= 0.25e-3:
                    self.assertAlmostEqual(force[2] / (area * self.KH * q), 1.0, delta=0.05)
                # The default work budget holds this patch.
                self.assertLessEqual(int(stage.block_item_count.numpy()[0]), stage.block_capacity)
                # The quadrature wrench before reduction carries the same force.
                wrench = stage._sample_wrench.numpy()[0]
                self.assertAlmostEqual(wrench[2] / force[2], 1.0, delta=1.0e-3)
        self.assertTrue(np.all(np.diff(forces) > 0.0), forces)

    def test_too_many_samples_raise_before_sampling(self):
        """Raise before sampling when the rigid samples would exceed the fingerprint limit."""
        # About 5.6 million samples on the 32 mm slab at 20 um, above the 2**21 limit.
        for deterministic in (False, True):
            with self.subTest(deterministic=deterministic):
                with self.assertRaisesRegex(ValueError, r"would need \d+ surface samples.*rigid_sample_spacing"):
                    self._scene(1.0e-3, sample_spacing=2.0e-5, deterministic=deterministic)
        # The same slab at the default spacing fits.
        _, pipeline, _, _ = self._scene(1.0e-3)
        self.assertLessEqual(pipeline.hydroelastic_sdf._rigid_stage.num_samples, _MAX_FACE_FINGERPRINT)

    def test_reserve_clamp_warns_in_deterministic_mode(self):
        """Warn at construction when the deterministic contact-id range clamps the rigid face reserves."""
        with self.assertWarns(NewtonWarning) as caught:
            _, pipeline, _, _ = self._scene(1.0e-3, sample_spacing=5.0e-5, buffer_fraction=2.0, deterministic=True)
        # Attributed to the caller's CollisionPipeline(...) call.
        self.assertTrue(caught.filename.endswith("test_hydroelastic_rigid.py"), caught.filename)
        hydro = pipeline.hydroelastic_sdf
        self.assertLess(hydro._rigid_face_scale, 0.9)
        self.assertEqual(hydro.max_num_face_contacts, (1 << 20) - 1)
        self.assertLessEqual(hydro._rigid_stage.face_capacity, hydro.max_num_face_contacts)
        # Marching cubes keeps its own budget; only the rigid reserves shrink.
        config = hydro.config
        marching_cubes = max(2 * config.buffer_mult_contact * hydro.max_num_iso_voxels, 64)
        self.assertGreaterEqual(hydro.max_num_face_contacts - hydro._rigid_stage.face_capacity, marching_cubes)
        # The message gives the factor, the faces each pair now holds, and where overflow is reported.
        message = str(caught.warning)
        self.assertIn(f"scaled by {hydro._rigid_face_scale:.3g}", message)
        self.assertIn(f"now holds {hydro._rigid_stage.face_capacity} faces", message)
        self.assertIn("reported at run time", message)

    def test_reserve_totals_are_reported(self):
        """Expose the summed rigid face reserve and its approximate device memory."""
        _, pipeline, _, _ = self._scene(1.0e-3, pads=((0.0, 0.0), (0.05, 0.0)), slabs=((0.0, 0.0, 0.016, 0.016),))
        hydro = pipeline.hydroelastic_sdf
        stage = hydro._rigid_stage
        self.assertEqual(hydro.rigid_face_reserve, stage.face_capacity)
        self.assertGreater(hydro.rigid_face_reserve, 0)
        # Each slot of the contact-reduction buffer holds tens of bytes of device memory.
        per_slot = hydro.rigid_face_reserve_bytes / hydro.rigid_face_reserve
        self.assertGreater(per_slot, 40.0)
        self.assertLess(per_slot, 400.0)
        # A compliant-only model reserves nothing.
        _, compliant, _, _ = self._scene(1.0e-3, slab_rigid=False, slabs=((0.0, 0.0, 0.012, 0.012),))
        self.assertEqual(compliant.hydroelastic_sdf.rigid_face_reserve, 0)
        self.assertEqual(compliant.hydroelastic_sdf.rigid_face_reserve_bytes, 0)

    @staticmethod
    def _snapshot(contacts):
        n = int(contacts.rigid_contact_count.numpy()[0])
        rows = np.column_stack(
            (
                contacts.rigid_contact_shape0.numpy()[:n],
                contacts.rigid_contact_shape1.numpy()[:n],
                contacts.rigid_contact_point0.numpy()[:n],
                contacts.rigid_contact_point1.numpy()[:n],
                contacts.rigid_contact_normal.numpy()[:n],
                contacts.rigid_contact_stiffness.numpy()[:n],
            )
        ).astype(np.float64)
        return rows[np.lexsort(rows[:, ::-1].T)]

    def test_graph_capture_replays(self):
        """Replay collide from a CUDA graph with the same contacts."""
        if wp.config.verify_cuda:
            self.skipTest("Graph capture is unavailable with CUDA error verification")
        for deterministic in (False, True):
            with self.subTest(deterministic=deterministic):
                model, pipeline, (pad,), _ = self._scene(1.0e-3, deterministic=deterministic)
                state = model.state()
                reference = pipeline.contacts()
                pipeline.collide(state, reference)
                captured = pipeline.contacts()
                pipeline.collide(state, captured)  # compile before capture
                with wp.ScopedCapture(device=self.device) as capture:
                    pipeline.collide(state, captured)
                captured.rigid_contact_count.zero_()  # the replay has to write the contacts
                wp.capture_launch(capture.graph)
                wp.synchronize_device(self.device)

                expected = _pad_force(reference, model, state, pad)
                self.assertGreater(expected[2], 0.0)
                np.testing.assert_allclose(_pad_force(captured, model, state, pad), expected, rtol=1.0e-4, atol=1.0e-4)
                if deterministic:
                    # Winners can tie-break differently between runs unless reduction is deterministic.
                    np.testing.assert_array_equal(self._snapshot(captured), self._snapshot(reference))

    def _collide_quietly(self, model, pipeline):
        """Collide once with the stage's quadrature wrench on; returns state, contacts, printed output."""
        stage = pipeline.hydroelastic_sdf._rigid_stage
        stage._sample_wrench = wp.zeros((stage.rigid_pair_capacity, 6), dtype=float, device=self.device)
        wp.synchronize_device(self.device)
        capture = StdOutCapture()
        capture.begin()
        try:
            state, contacts = self._collide(model, pipeline)
            wp.synchronize_device(self.device)
        finally:
            output = capture.end()
        return state, contacts, output

    def test_margins_of_both_shapes_add(self):
        """Inflate the contact by the sum of the rigid and compliant margins, whichever shape carries them."""
        q = 0.5e-3
        forces = {}
        for margins in ((0.0, 0.3e-3), (0.2e-3, 0.1e-3), (0.3e-3, 0.0), (0.0, 0.1e-3)):
            model, pipeline, _, _ = self._scene(q, slab_margin=margins[0], pad_margin=margins[1])
            stage = pipeline.hydroelastic_sdf._rigid_stage
            _, _, output = self._collide_quietly(model, pipeline)
            self.assertNotIn("overflow", output)
            forces[margins] = float(stage._sample_wrench.numpy()[0, 2])
        reference = forces[(0.0, 0.3e-3)]
        self.assertGreater(reference, 0.0)
        for margins in ((0.2e-3, 0.1e-3), (0.3e-3, 0.0)):
            with self.subTest(margins=margins):
                self.assertAlmostEqual(forces[margins] / reference, 1.0, delta=1.0e-5)
        # 0.3 mm more overlap on a 0.5 mm press: well above the compliant margin alone.
        self.assertGreater(reference, 1.3 * forces[(0.0, 0.1e-3)])

    def test_face_weight(self):
        """Apply the face rule as a hard threshold on the face cosine."""
        from newton._src.geometry.hydroelastic_rigid import RIGID_FACE_COS_MIN, face_weight  # noqa: PLC0415

        self.assertAlmostEqual(RIGID_FACE_COS_MIN, np.cos(5.0 * np.pi / 8.0))

        @wp.kernel
        def evaluate(normal: wp.array[wp.vec3], grad: wp.array[wp.vec3], out: wp.array[float]):
            i = wp.tid()
            out[i] = face_weight(normal[i], grad[i])

        # A hard threshold, as in the tactile readout: full weight just above the cut-off. With the
        # field's gradient along -z (inward direction +z), the face cosine is the normal's z.
        cut = np.float32(RIGID_FACE_COS_MIN)
        above = np.nextafter(cut, np.float32(1.0))
        c = np.array([-1.0, cut, above, 0.5 * RIGID_FACE_COS_MIN, 0.0, 1.0, 1.0], dtype=np.float32)
        normals = np.column_stack([np.sqrt(1.0 - c.astype(np.float64) ** 2), np.zeros_like(c), c]).astype(np.float32)
        normals[:, 2] = c
        grads = np.tile(np.array([0.0, 0.0, -2.0], dtype=np.float32), (len(c), 1))
        grads[-1] = (0.0, 0.0, -1.0e-7)  # a vanishing gradient gives no weight
        out = wp.zeros(len(c), dtype=float, device=self.device)
        wp.launch(
            evaluate,
            len(c),
            inputs=[
                wp.array(normals, dtype=wp.vec3, device=self.device),
                wp.array(grads, dtype=wp.vec3, device=self.device),
            ],
            outputs=[out],
            device=self.device,
        )
        np.testing.assert_array_equal(out.numpy(), [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
