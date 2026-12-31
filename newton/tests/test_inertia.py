# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.core import quat_between_axes
from newton._src.geometry.inertia import (
    compute_inertia_box,
    compute_inertia_capsule,
    compute_inertia_cone,
    compute_inertia_cylinder,
    compute_inertia_mesh,
    compute_inertia_shape,
    compute_inertia_sphere,
    transform_inertia,
)
from newton._src.geometry.types import GeoType
from newton.tests.unittest_utils import assert_np_equal


class TestInertia(unittest.TestCase):
    def test_compound_body_rotated_offset_inertia(self):
        """Accumulate asymmetric shapes about their shared center of mass."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        masses, centers, inertias = [], [], []
        shapes = (
            ((0.1, 0.2, 0.3), 200.0, (0.4, -0.2, 0.8), (0.3, -0.4, 0.7)),
            ((0.4, 0.1, 0.2), 700.0, (-0.3, 0.6, 0.1), (-0.8, 0.2, -0.5)),
            ((0.2, 0.3, 0.1), 1500.0, (0.7, 0.3, -0.2), (0.1, 0.9, 0.4)),
        )
        for half, density, center, angles in shapes:
            quat = wp.quat_rpy(*angles)
            builder.add_shape_box(
                body,
                xform=wp.transform(center, quat),
                hx=half[0],
                hy=half[1],
                hz=half[2],
                cfg=newton.ModelBuilder.ShapeConfig(density=density),
            )
            mass = 8.0 * np.prod(half) * density
            diagonal = mass / 3.0 * (np.sum(np.square(half)) - np.square(half))
            # Independent float64 quaternion rotation and parallel-axis oracle.
            x, y, z, w = np.asarray(quat, dtype=np.float64)
            rotation = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            masses.append(mass)
            centers.append(center)
            inertias.append(rotation @ np.diag(diagonal) @ rotation.T)
            total = sum(masses)
            com = np.average(centers, axis=0, weights=masses)
            expected = np.zeros((3, 3))
            for shape_mass, shape_com, shape_inertia in zip(masses, centers, inertias, strict=True):
                offset = np.asarray(shape_com) - com
                expected += shape_inertia + shape_mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
            self.assertAlmostEqual(builder.body_mass[body], total, delta=total * 1e-6)
            np.testing.assert_allclose(builder.body_com[body], com, atol=1e-7, rtol=1e-6)
            np.testing.assert_allclose(
                np.asarray(builder.body_inertia[body]).reshape(3, 3), expected, atol=1e-6, rtol=3e-6
            )
            np.testing.assert_allclose(
                np.asarray(builder.body_inv_inertia[body]).reshape(3, 3), np.linalg.inv(expected), atol=1e-6, rtol=3e-6
            )

    def test_compound_body_accumulation_matches_warp(self):
        """Compare host mass accumulation with the original Warp arithmetic."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        rng = np.random.default_rng(7)
        mass, com, inertia = 0.0, wp.vec3(0.0), wp.mat33(0.0)
        for _ in range(8):
            half = rng.uniform(0.05, 0.5, size=3)
            xform = wp.transform(wp.vec3(*rng.uniform(-1.0, 1.0, size=3)), wp.quat_rpy(*rng.uniform(-3.0, 3.0, size=3)))
            builder.add_shape_box(body, xform=xform, hx=half[0], hy=half[1], hz=half[2])
            # Reference: the accumulation through Warp's Python-scope builtins.
            shape_mass, shape_com, shape_inertia = compute_inertia_shape(
                GeoType.BOX, tuple(float(h) for h in wp.vec3(*half)), None, builder.default_shape_cfg.density
            )
            shape_com = wp.transform_point(xform, shape_com)
            new_mass = mass + shape_mass
            new_com = (com * mass + shape_com * shape_mass) / new_mass
            inertia = transform_inertia(mass, inertia, new_com - com, wp.quat_identity()) + transform_inertia(
                shape_mass, shape_inertia, new_com - shape_com, xform.q
            )
            mass, com = new_mass, new_com
            np.testing.assert_array_equal(builder.body_mass[body], mass)
            expected_inertia = np.asarray(inertia).reshape(3, 3)
            expected_inverse = np.linalg.inv(expected_inertia.astype(np.float64))
            for actual, expected in (
                (builder.body_com[body], np.asarray(com)),
                (builder.body_inertia[body], expected_inertia),
                (builder.body_inv_inertia[body], expected_inverse),
            ):
                # The float32 dot products and matrix products can round differently.
                # Scale the tolerance by the whole value to allow cancellation near zero.
                atol = 8 * np.finfo(np.float32).eps * np.max(np.abs(expected))
                np.testing.assert_allclose(np.asarray(actual).reshape(expected.shape), expected, rtol=0.0, atol=atol)

    def test_cube_mesh_inertia(self):
        # Unit cube
        vertices = [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
        indices = [
            [1, 2, 3],
            [7, 6, 5],
            [4, 5, 1],
            [5, 6, 2],
            [2, 6, 7],
            [0, 3, 7],
            [0, 1, 3],
            [4, 7, 5],
            [0, 4, 1],
            [1, 5, 2],
            [3, 2, 7],
            [4, 0, 7],
        ]

        mass_0, com_0, I_0, volume_0 = compute_inertia_mesh(
            density=1000, vertices=vertices, indices=indices, is_solid=True
        )

        # The tetrahedra are summed in float32, so mass is exact only to float32 resolution.
        self.assertAlmostEqual(mass_0, 1000.0, delta=1e-3)
        self.assertAlmostEqual(volume_0, 1.0, delta=1e-6)
        assert_np_equal(np.array(com_0), np.array([0.5, 0.5, 0.5]), tol=1e-6)

        # Check against analytical inertia (unit cube has half-extents 0.5)
        mass_box, com_box, I_box = compute_inertia_box(1000.0, 0.5, 0.5, 0.5)
        self.assertAlmostEqual(mass_box, mass_0, delta=1e-3)
        assert_np_equal(np.array(com_box), np.zeros(3), tol=1e-6)
        assert_np_equal(np.array(I_0), np.array(I_box), tol=1e-4)

        # Compute hollow box inertia
        mass_0_hollow, com_0_hollow, I_0_hollow, volume_0_hollow = compute_inertia_mesh(
            density=1000,
            vertices=vertices,
            indices=indices,
            is_solid=False,
            thickness=0.1,
        )
        assert_np_equal(np.array(com_0_hollow), np.array([0.5, 0.5, 0.5]), tol=1e-6)

        # Add vertex between [0.0, 0.0, 0.0] and [1.0, 0.0, 0.0]
        vertices.append([0.5, 0.0, 0.0])
        indices[5] = [0, 8, 7]
        indices.append([8, 3, 7])
        indices[6] = [0, 1, 8]
        indices.append([8, 1, 3])

        mass_1, com_1, I_1, volume_1 = compute_inertia_mesh(
            density=1000, vertices=vertices, indices=indices, is_solid=True
        )

        # Inertia values should be the same as before
        self.assertAlmostEqual(mass_1, mass_0, delta=1e-3)
        self.assertAlmostEqual(volume_1, volume_0, delta=1e-6)
        assert_np_equal(np.array(com_1), np.array([0.5, 0.5, 0.5]), tol=1e-6)
        assert_np_equal(np.array(I_1), np.array(I_0), tol=1e-4)

        # Compute hollow box inertia
        mass_1_hollow, com_1_hollow, I_1_hollow, volume_1_hollow = compute_inertia_mesh(
            density=1000,
            vertices=vertices,
            indices=indices,
            is_solid=False,
            thickness=0.1,
        )

        # Inertia values should be the same as before
        self.assertAlmostEqual(mass_1_hollow, mass_0_hollow, delta=2e-3)
        self.assertAlmostEqual(volume_1_hollow, volume_0_hollow, delta=1e-6)
        assert_np_equal(np.array(com_1_hollow), np.array([0.5, 0.5, 0.5]), tol=1e-6)
        assert_np_equal(np.array(I_1_hollow), np.array(I_0_hollow), tol=1e-4)

    def test_sphere_mesh_inertia(self):
        mesh = newton.Mesh.create_sphere(
            radius=2.5,
            num_latitudes=500,
            num_longitudes=500,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )

        offset = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        vertices = mesh.vertices + offset

        mass_mesh, com_mesh, I_mesh, vol_mesh = compute_inertia_mesh(
            density=1000,
            vertices=vertices,
            indices=mesh.indices,
            is_solid=True,
        )

        # Check against analytical inertia
        mass_sphere, _, I_sphere = compute_inertia_sphere(1000.0, 2.5)
        self.assertAlmostEqual(mass_mesh, mass_sphere, delta=1e2)
        assert_np_equal(np.array(com_mesh), np.array(offset), tol=2e-3)
        assert_np_equal(np.array(I_mesh), np.array(I_sphere), tol=4e2)
        # Check volume
        self.assertAlmostEqual(vol_mesh, 4.0 / 3.0 * np.pi * 2.5**3, delta=3e-2)

    def test_body_inertia(self):
        mesh = newton.Mesh.create_sphere(
            radius=2.5,
            num_latitudes=500,
            num_longitudes=500,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )

        offset = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        vertices = mesh.vertices + offset

        builder = newton.ModelBuilder()
        b = builder.add_body()
        tf = wp.transform(wp.vec3(4.0, 5.0, 6.0), wp.quat_rpy(0.5, -0.8, 1.3))
        builder.add_shape_mesh(
            b,
            xform=tf,
            mesh=newton.Mesh(vertices=vertices, indices=mesh.indices),
            cfg=newton.ModelBuilder.ShapeConfig(density=1000.0),
        )
        transformed_com = wp.transform_point(tf, wp.vec3(*offset))
        assert_np_equal(np.array(builder.body_com[0]), np.array(transformed_com), tol=3e-3)
        mass_sphere, _, I_sphere = compute_inertia_sphere(1000.0, 2.5)
        assert_np_equal(np.array(builder.body_inertia[0]), np.array(I_sphere), tol=4e2)
        self.assertAlmostEqual(builder.body_mass[0], mass_sphere, delta=1e2)

    def test_capsule_cylinder_cone_axis_inertia(self):
        """Test that capsules, cylinders, and cones have correct inertia for different axis orientations."""
        # Test parameters
        radius = 0.5
        half_height = 1.0
        density = 1000.0

        # Test capsule inertia for different axes
        # Z-axis capsule (default)
        builder_z = newton.ModelBuilder()
        body_z = builder_z.add_body()
        builder_z.add_shape_capsule(
            body=body_z,
            radius=radius,
            half_height=half_height,
            cfg=newton.ModelBuilder.ShapeConfig(density=density),
        )
        model_z = builder_z.finalize()
        I_z = model_z.body_inertia.numpy()[0]

        # For Z-axis aligned capsule, I_xx should equal I_yy, and I_zz should be different
        self.assertAlmostEqual(I_z[0, 0], I_z[1, 1], delta=1e-6, msg="I_xx should equal I_yy for Z-axis capsule")
        self.assertNotAlmostEqual(I_z[0, 0], I_z[2, 2], delta=1e-3, msg="I_xx should not equal I_zz for Z-axis capsule")

        # Y-axis capsule
        builder_y = newton.ModelBuilder()
        body_y = builder_y.add_body()
        # Apply Y-axis rotation
        xform = wp.transform(wp.vec3(), quat_between_axes(newton.Axis.Z, newton.Axis.Y))
        builder_y.add_shape_capsule(
            body=body_y,
            xform=xform,
            radius=radius,
            half_height=half_height,
            cfg=newton.ModelBuilder.ShapeConfig(density=density),
        )
        model_y = builder_y.finalize()
        I_y = model_y.body_inertia.numpy()[0]

        # For Y-axis aligned capsule, I_xx should equal I_zz, and I_yy should be different
        self.assertAlmostEqual(I_y[0, 0], I_y[2, 2], delta=1e-6, msg="I_xx should equal I_zz for Y-axis capsule")
        self.assertNotAlmostEqual(I_y[0, 0], I_y[1, 1], delta=1e-3, msg="I_xx should not equal I_yy for Y-axis capsule")

        # X-axis capsule
        builder_x = newton.ModelBuilder()
        body_x = builder_x.add_body()
        # Apply X-axis rotation
        xform = wp.transform(wp.vec3(), quat_between_axes(newton.Axis.Z, newton.Axis.X))
        builder_x.add_shape_capsule(
            body=body_x,
            xform=xform,
            radius=radius,
            half_height=half_height,
            cfg=newton.ModelBuilder.ShapeConfig(density=density),
        )
        model_x = builder_x.finalize()
        I_x = model_x.body_inertia.numpy()[0]

        # For X-axis aligned capsule, I_yy should equal I_zz, and I_xx should be different
        self.assertAlmostEqual(I_x[1, 1], I_x[2, 2], delta=1e-6, msg="I_yy should equal I_zz for X-axis capsule")
        self.assertNotAlmostEqual(I_x[0, 0], I_x[1, 1], delta=1e-3, msg="I_xx should not equal I_yy for X-axis capsule")

        # Test cylinder inertia for Z-axis
        builder_cyl = newton.ModelBuilder()
        body_cyl = builder_cyl.add_body()
        builder_cyl.add_shape_cylinder(
            body=body_cyl,
            radius=radius,
            half_height=half_height,
            cfg=newton.ModelBuilder.ShapeConfig(density=density),
        )
        model_cyl = builder_cyl.finalize()
        I_cyl = model_cyl.body_inertia.numpy()[0]

        self.assertAlmostEqual(I_cyl[0, 0], I_cyl[1, 1], delta=1e-6, msg="I_xx should equal I_yy for Z-axis cylinder")
        self.assertNotAlmostEqual(
            I_cyl[0, 0], I_cyl[2, 2], delta=1e-3, msg="I_xx should not equal I_zz for Z-axis cylinder"
        )

        # Test cone inertia for Z-axis
        builder_cone = newton.ModelBuilder()
        body_cone = builder_cone.add_body()
        builder_cone.add_shape_cone(
            body=body_cone,
            radius=radius,
            half_height=half_height,
            cfg=newton.ModelBuilder.ShapeConfig(density=density),
        )
        model_cone = builder_cone.finalize()
        I_cone = model_cone.body_inertia.numpy()[0]

        self.assertAlmostEqual(I_cone[0, 0], I_cone[1, 1], delta=1e-6, msg="I_xx should equal I_yy for Z-axis cone")
        self.assertNotAlmostEqual(
            I_cone[0, 0], I_cone[2, 2], delta=1e-3, msg="I_xx should not equal I_zz for Z-axis cone"
        )

    @staticmethod
    def _create_cone_mesh(radius, half_height, num_segments=500):
        """Create a cone mesh with apex at +half_height and base at -half_height."""
        vertices = [[0, 0, half_height], [0, 0, -half_height]]
        for i in range(num_segments):
            angle = 2 * np.pi * i / num_segments
            vertices.append([radius * np.cos(angle), radius * np.sin(angle), -half_height])
        indices = []
        for i in range(num_segments):
            ni = (i + 1) % num_segments
            indices.append([0, i + 2, ni + 2])
            indices.append([1, ni + 2, i + 2])
        return np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.int32)

    def test_mesh_inertia_is_deterministic(self):
        """Repeated mesh reductions should produce bitwise-identical results."""

        devices = [wp.get_device()]
        if wp.is_cuda_available() and not devices[0].is_cuda:
            devices.append(wp.get_device("cuda:0"))

        vertices, indices = self._create_cone_mesh(radius=1.25, half_height=1.75, num_segments=256)

        for device in devices:
            with self.subTest(device=device):
                with wp.ScopedDevice(device):
                    for is_solid, thickness in ((True, 0.001), (False, 0.025)):
                        reference = compute_inertia_mesh(
                            density=42.0,
                            vertices=vertices,
                            indices=indices,
                            is_solid=is_solid,
                            thickness=thickness,
                        )
                        for _ in range(5):
                            actual = compute_inertia_mesh(
                                density=42.0,
                                vertices=vertices,
                                indices=indices,
                                is_solid=is_solid,
                                thickness=thickness,
                            )
                            self.assertEqual(actual[0], reference[0])
                            self.assertTrue(np.array_equal(np.array(actual[1]), np.array(reference[1])))
                            self.assertTrue(np.array_equal(np.array(actual[2]), np.array(reference[2])))
                            self.assertEqual(actual[3], reference[3])

    def test_cone_mesh_inertia(self):
        """Test cone inertia by comparing analytical formula with mesh computation."""

        # Test parameters
        radius = 2.5
        half_height = 3.0
        density = 1000.0

        # Create high-resolution cone mesh
        vertices, indices = self._create_cone_mesh(radius, half_height, num_segments=500)

        # Compute mesh inertia
        mass_mesh, com_mesh, I_mesh, vol_mesh = compute_inertia_mesh(
            density=density,
            vertices=vertices,
            indices=indices,
            is_solid=True,
        )

        # Compute analytical inertia
        mass_cone, com_cone, I_cone = compute_inertia_cone(density, radius, half_height)

        # Check mass (within 0.1%)
        self.assertAlmostEqual(mass_mesh, mass_cone, delta=mass_cone * 0.001)

        # Check COM (cone COM is at -half_height/2 from center)
        assert_np_equal(np.array(com_mesh), np.array(com_cone), tol=1e-3)

        # Check inertia (within 0.1%)
        assert_np_equal(np.array(I_mesh), np.array(I_cone), tol=I_cone[0, 0] * 0.001)

        # Check volume
        vol_cone = np.pi * radius**2 * (2 * half_height) / 3
        self.assertAlmostEqual(vol_mesh, vol_cone, delta=vol_cone * 0.001)

    def test_barrel_cylinder_inertia_matches_mesh(self):
        """Verify barrel-cylinder mass properties against a fine triangle mesh."""
        density = 1000.0
        radius = 0.5
        half_height = 1.0
        barrel_radius = 2.0
        mesh = newton.Mesh.create_cylinder(
            radius,
            half_height,
            up_axis=newton.Axis.Z,
            segments=128,
            barrel_radius=barrel_radius,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )

        mass_mesh, com_mesh, inertia_mesh, _ = compute_inertia_mesh(
            density=density,
            vertices=mesh.vertices,
            indices=mesh.indices,
            is_solid=True,
        )
        mass, com, inertia = compute_inertia_cylinder(density, radius, half_height, barrel_radius)

        self.assertAlmostEqual(mass, mass_mesh, delta=mass * 1.0e-3)
        assert_np_equal(np.array(com), np.array(com_mesh), tol=1.0e-5)
        assert_np_equal(np.array(inertia), np.array(inertia_mesh), tol=float(inertia[0, 0]) * 2.0e-3)

    def test_barrel_cylinder_inertia_dispatcher(self):
        """Verify cylinder dispatch includes the barrel profile."""
        density = 1000.0
        scale = wp.vec3(0.5, 1.0, 2.0)
        mass, com, inertia = compute_inertia_shape(GeoType.CYLINDER, scale, None, density)
        mass_ref, com_ref, inertia_ref = compute_inertia_cylinder(density, scale[0], scale[1], scale[2])
        straight_mass, _, _ = compute_inertia_cylinder(density, scale[0], scale[1])

        self.assertGreater(mass, straight_mass)
        self.assertAlmostEqual(mass, mass_ref, delta=1.0e-6)
        assert_np_equal(np.array(com), np.array(com_ref), tol=1.0e-6)
        assert_np_equal(np.array(inertia), np.array(inertia_ref), tol=1.0e-6)

    def test_hollow_barrel_cylinder_inertia(self):
        """Verify hollow barrels subtract the parameter-shrunk inner profile."""
        density = 1000.0
        radius = 0.5
        half_height = 1.0
        barrel_radius = 2.0
        thickness = 0.1
        mass, com, inertia = compute_inertia_shape(
            GeoType.CYLINDER,
            wp.vec3(radius, half_height, barrel_radius),
            None,
            density,
            is_solid=False,
            thickness=thickness,
        )
        outer = compute_inertia_cylinder(density, radius, half_height, barrel_radius)
        inner = compute_inertia_cylinder(
            density,
            radius - thickness,
            half_height - thickness,
            barrel_radius - thickness,
        )

        self.assertAlmostEqual(mass, outer[0] - inner[0], delta=1.0e-6)
        assert_np_equal(np.array(com), np.zeros(3), tol=1.0e-6)
        assert_np_equal(np.array(inertia), np.array(outer[2] - inner[2]), tol=1.0e-5)

    def test_compute_inertia_shape_dispatcher(self):
        """Test compute_inertia_shape for primitive shapes against analytical formulas.

        Validates that the scale/half-extent conventions are consistently threaded
        through the dispatcher (e.g. no erroneous factor-of-2 doubling).
        """
        density = 1000.0

        # BOX: unit cube, half-extents = 0.5 → mass = 8 * 0.5^3 * 1000 = 1000 kg
        m, com, I = compute_inertia_shape(GeoType.BOX, wp.vec3(0.5, 0.5, 0.5), None, density)
        self.assertAlmostEqual(m, 1000.0, delta=1e-6)
        assert_np_equal(np.array(com), np.zeros(3), tol=1e-6)
        expected_I_box = 1.0 / 3.0 * 1000.0 * (0.25 + 0.25)  # 1/3 * m * (hy² + hz²) = 166.667
        self.assertAlmostEqual(float(I[0, 0]), expected_I_box, delta=1e-3)
        self.assertAlmostEqual(float(I[1, 1]), expected_I_box, delta=1e-3)
        self.assertAlmostEqual(float(I[2, 2]), expected_I_box, delta=1e-3)

        # SPHERE: radius = 1.0 → mass = 4/3 * pi * 1000 ≈ 4188.79 kg
        radius = 1.0
        m, com, I = compute_inertia_shape(GeoType.SPHERE, wp.vec3(radius, 0.0, 0.0), None, density)
        mass_ref, _, I_ref = compute_inertia_sphere(density, radius)
        self.assertAlmostEqual(m, mass_ref, delta=1e-6)
        assert_np_equal(np.array(I), np.array(I_ref), tol=1e-6)

        # CAPSULE: radius=0.5, half_height=1.0 → check axis symmetry and exact match
        m, com, I = compute_inertia_shape(GeoType.CAPSULE, wp.vec3(0.5, 1.0, 0.0), None, density)
        mass_ref, _, I_ref = compute_inertia_capsule(density, 0.5, 1.0)
        self.assertAlmostEqual(m, mass_ref, delta=1e-6)
        assert_np_equal(np.array(I), np.array(I_ref), tol=1e-6)

        # CYLINDER: radius=0.5, half_height=1.0
        m, com, I = compute_inertia_shape(GeoType.CYLINDER, wp.vec3(0.5, 1.0, 0.0), None, density)
        mass_ref, _, I_ref = compute_inertia_cylinder(density, 0.5, 1.0)
        self.assertAlmostEqual(m, mass_ref, delta=1e-6)
        assert_np_equal(np.array(I), np.array(I_ref), tol=1e-6)

        # CONE: radius=0.5, half_height=1.0
        m, com, I = compute_inertia_shape(GeoType.CONE, wp.vec3(0.5, 1.0, 0.0), None, density)
        mass_ref, com_ref, I_ref = compute_inertia_cone(density, 0.5, 1.0)
        self.assertAlmostEqual(m, mass_ref, delta=1e-6)
        assert_np_equal(np.array(com), np.array(com_ref), tol=1e-6)
        assert_np_equal(np.array(I), np.array(I_ref), tol=1e-6)

    def test_mesh_inertia_non_uniform_scale(self):
        """Cached mesh inertia must match the recomputed inertia under non-uniform scale."""
        density = 5.0
        scale = wp.vec3(2.0, 3.0, 4.0)
        cached = newton.Mesh.create_box(1.0, 2.0, 3.0)
        recomputed = newton.Mesh.create_box(1.0, 2.0, 3.0, compute_inertia=False)

        m, com, I = compute_inertia_shape(GeoType.MESH, scale, cached, density)
        m_ref, com_ref, I_ref = compute_inertia_shape(GeoType.MESH, scale, recomputed, density)
        _, _, I_box = compute_inertia_box(density, 2.0, 6.0, 12.0)

        self.assertAlmostEqual(m, m_ref, delta=1e-3)
        assert_np_equal(np.array(com), np.array(com_ref), tol=1e-6)
        assert_np_equal(np.array(I), np.array(I_ref), tol=1e-2)
        assert_np_equal(np.array(I), np.array(I_box), tol=1e-2)

    @staticmethod
    def _unit_density_body_mass_and_inertia(mesh):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_mesh(body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(density=1.0))
        model = builder.finalize(device="cpu")
        return model.body_mass.numpy()[body], np.diag(model.body_inertia.numpy()[body])

    def test_compute_mass_properties_after_vertex_assignment(self):
        """Assigning vertices keeps the cached mass properties until they are recomputed explicitly."""
        mesh = newton.Mesh.create_box(0.5, duplicate_vertices=False)
        mesh.vertices = mesh.vertices * 2.0
        self.assertAlmostEqual(mesh.mass, 1.0, places=4)

        mesh.compute_mass_properties()
        # a 2 m cube at unit density weighs 8 kg like a freshly built one
        mass, inertia = self._unit_density_body_mass_and_inertia(mesh)
        self.assertAlmostEqual(mass, 8.0, places=4)
        np.testing.assert_allclose(inertia, [16.0 / 3.0] * 3, rtol=1e-4)

    def test_compute_mass_properties_moves_center_of_mass(self):
        """Recomputing after translating the vertices moves the center of mass with them."""
        mesh = newton.Mesh.create_box(0.5, duplicate_vertices=False)
        offset = np.array([0.3, -0.2, 0.7], dtype=np.float32)
        mesh.vertices = mesh.vertices + offset
        np.testing.assert_allclose(np.array(mesh.com), [0.0, 0.0, 0.0], atol=1e-6)

        mesh.compute_mass_properties()
        np.testing.assert_allclose(np.array(mesh.com), offset, atol=1e-5)
        self.assertAlmostEqual(mesh.mass, 1.0, places=4)

    def test_compute_mass_properties_after_index_assignment(self):
        """Recomputing after assigning new indices matches a mesh built from the new geometry."""
        mesh = newton.Mesh.create_box(0.5, duplicate_vertices=False)
        mesh.indices = mesh.indices[: len(mesh.indices) // 2]
        mesh.compute_mass_properties()
        expected = newton.Mesh(mesh.vertices, mesh.indices)
        self.assertAlmostEqual(mesh.mass, expected.mass, places=6)
        np.testing.assert_allclose(np.array(mesh.com), np.array(expected.com), atol=1e-6)
        np.testing.assert_allclose(np.array(mesh.inertia), np.array(expected.inertia), rtol=1e-6)

    def test_compute_mass_properties_rejects_invalid_connectivity(self):
        """An in-place edit leaving an out-of-range index is rejected and keeps the cached values."""
        mesh = newton.Mesh.create_box(0.5, duplicate_vertices=False)
        mass = mesh.mass
        mesh.indices[-1] = len(mesh.vertices)
        with self.assertRaises(ValueError):
            mesh.compute_mass_properties()
        self.assertEqual(mesh.mass, mass)

    def test_compute_mass_properties_sets_has_inertia(self):
        """A mesh created without inertia gets it from compute_mass_properties."""
        mesh = newton.Mesh.create_box(1.0, duplicate_vertices=False, compute_inertia=False)
        self.assertFalse(mesh.has_inertia)
        mesh.compute_mass_properties()
        self.assertTrue(mesh.has_inertia)
        self.assertAlmostEqual(mesh.mass, 8.0, places=4)

    def test_hollow_mesh_inertia_uses_requested_thickness(self):
        """Verify hollow mesh inertia uses the requested shell thickness and scale, not the cached shell."""
        density = 5.0
        box = newton.Mesh.create_box(0.5, 0.75, 1.0, duplicate_vertices=False, compute_inertia=False)
        cached = newton.Mesh(box.vertices, box.indices, is_solid=False)
        recomputed = newton.Mesh(box.vertices, box.indices, compute_inertia=False, is_solid=False)

        for scale, thickness in ((wp.vec3(1.0), 0.05), (wp.vec3(2.0, 3.0, 4.0), 0.01)):
            with self.subTest(scale=scale, thickness=thickness):
                m, com, I = compute_inertia_shape(
                    GeoType.MESH, scale, cached, density, is_solid=False, thickness=thickness
                )
                m_ref, com_ref, I_ref = compute_inertia_shape(
                    GeoType.MESH, scale, recomputed, density, is_solid=False, thickness=thickness
                )
                self.assertAlmostEqual(m, m_ref, delta=1e-4 * m_ref)
                assert_np_equal(np.array(com), np.array(com_ref), tol=1e-6)
                assert_np_equal(np.array(I), np.array(I_ref), tol=1e-4 * np.abs(np.array(I_ref)).max())

    def test_hollow_mesh_thickness_is_validated(self):
        """Verify hollow meshes warn on zero thickness and reject negative or non-finite thickness."""
        box = newton.Mesh.create_box(0.5, 0.75, 1.0, duplicate_vertices=False, compute_inertia=False)
        hollow = newton.Mesh(box.vertices, box.indices, is_solid=False)

        with self.assertWarnsRegex(UserWarning, "zero mass and inertia"):
            m, _com, I = compute_inertia_shape(
                GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=0.0
            )
        self.assertEqual(m, 0.0)
        self.assertFalse(np.any(np.array(I)))

        for thickness in (-0.01, float("nan")):
            with self.subTest(thickness=thickness):
                with self.assertRaisesRegex(ValueError, "thickness"):
                    compute_inertia_shape(
                        GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=thickness
                    )

    def test_hollow_mesh_array_thickness_is_validated(self):
        """Verify 0-d and per-vertex hollow mesh thickness are honored or rejected, never read out of bounds."""
        box = newton.Mesh.create_box(0.5, 0.75, 1.0, duplicate_vertices=False, compute_inertia=False)
        hollow = newton.Mesh(box.vertices, box.indices, is_solid=False)
        num_vertices = len(hollow.vertices)

        m_ref, com_ref, I_ref = compute_inertia_shape(
            GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=0.01
        )
        for thickness in (np.array(0.01), [0.01] * num_vertices, np.full(num_vertices, 0.01, dtype=np.float32)):
            with self.subTest(thickness=type(thickness).__name__):
                m, com, I = compute_inertia_shape(
                    GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=thickness
                )
                self.assertAlmostEqual(m, m_ref, delta=1e-5 * m_ref)
                assert_np_equal(np.array(com), np.array(com_ref), tol=1e-6)
                assert_np_equal(np.array(I), np.array(I_ref), tol=1e-5 * np.abs(np.array(I_ref)).max())

        with self.assertWarnsRegex(UserWarning, "zero mass and inertia"):
            m, _com, _I = compute_inertia_shape(
                GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=[0.0] * num_vertices
            )
        self.assertEqual(m, 0.0)

        valid_prefix = [0.01] * (num_vertices - 1)
        for thickness, pattern in (
            ([0.01] * 3, "one value per vertex"),
            ([0.01] * (num_vertices + 1), "one value per vertex"),
            (np.full((num_vertices, 1), 0.01), "one value per vertex"),
            ([*valid_prefix, -0.01], ">= 0"),
            ([*valid_prefix, float("inf")], "finite"),
        ):
            with self.subTest(thickness=thickness):
                with self.assertRaisesRegex(ValueError, pattern):
                    compute_inertia_shape(
                        GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=thickness
                    )

    def test_hollow_mesh_zero_thickness_warning_points_to_caller(self):
        """Verify zero-thickness hollow mesh warnings are attributed to the calling code, not to Newton."""
        box = newton.Mesh.create_box(0.5, 0.75, 1.0, duplicate_vertices=False, compute_inertia=False)
        hollow = newton.Mesh(box.vertices, box.indices, is_solid=False)
        zero_thickness = (0.0, [0.0] * len(hollow.vertices))

        for thickness in zero_thickness:
            with self.subTest(call="compute_inertia_shape", thickness=type(thickness).__name__):
                with self.assertWarnsRegex(UserWarning, "zero mass and inertia") as caught:
                    compute_inertia_shape(
                        GeoType.MESH, wp.vec3(1.0), hollow, 1000.0, is_solid=False, thickness=thickness
                    )
                self.assertEqual(caught.filename, __file__)

        builder = newton.ModelBuilder()
        body = builder.add_body()
        with self.assertWarnsRegex(UserWarning, "zero mass and inertia") as caught:
            builder.add_shape_mesh(
                body, mesh=hollow, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, is_solid=False, margin=0.0)
            )
        self.assertEqual(caught.filename, __file__)

    def test_invalid_hollow_mesh_thickness_leaves_builder_unchanged(self):
        """Verify a rejected hollow mesh thickness does not leave a partially added shape in the builder."""
        box = newton.Mesh.create_box(0.5, 0.75, 1.0, duplicate_vertices=False, compute_inertia=False)
        hollow = newton.Mesh(box.vertices, box.indices, is_solid=False)
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0))
        shape_count, body_shapes = builder.shape_count, list(builder.body_shapes[body])
        mass, inertia = builder.body_mass[body], np.array(builder.body_inertia[body])

        with self.assertRaisesRegex(ValueError, ">= 0"):
            builder.add_shape_mesh(
                body, mesh=hollow, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, is_solid=False, margin=-0.01)
            )

        self.assertEqual(builder.shape_count, shape_count)
        self.assertEqual(builder.body_shapes[body], body_shapes)
        self.assertEqual(builder.body_mass[body], mass)
        assert_np_equal(np.array(builder.body_inertia[body]), inertia)
        builder.finalize(device="cpu")

    def test_hollow_primitive_thickness_must_fit_inside_shape(self):
        cases = [
            (GeoType.SPHERE, (0.5, 0.0, 0.0), 0.5, "sphere radius"),
            (GeoType.BOX, (0.5, 0.4, 0.3), 0.3, "box minimum half-extent"),
            (GeoType.CAPSULE, (0.5, 0.2, 0.0), 0.5, "capsule radius"),
            (GeoType.CYLINDER, (0.5, 0.2, 0.0), 0.2, "cylinder half-height"),
            (GeoType.CONE, (0.5, 0.2, 0.0), 0.18, "cone inradius"),
            (GeoType.ELLIPSOID, (0.5, 0.4, 0.3), 0.3, "ellipsoid minimum semi-axis"),
        ]

        for geo_type, scale, thickness, label in cases:
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "thickness"):
                    compute_inertia_shape(
                        geo_type,
                        scale,
                        None,
                        1000.0,
                        is_solid=False,
                        thickness=thickness,
                    )

    def test_hollow_primitive_zero_thickness_returns_zero_inertia(self):
        cases = [
            (GeoType.SPHERE, (0.5, 0.0, 0.0)),
            (GeoType.BOX, (0.5, 0.4, 0.3)),
            (GeoType.CAPSULE, (0.5, 0.2, 0.0)),
            (GeoType.CYLINDER, (0.5, 0.2, 0.0)),
            (GeoType.CONE, (0.5, 0.2, 0.0)),
            (GeoType.ELLIPSOID, (0.5, 0.4, 0.3)),
        ]

        for geo_type, scale in cases:
            with self.subTest(geo_type=geo_type):
                with self.assertWarnsRegex(UserWarning, "zero mass and inertia"):
                    mass, _, inertia = compute_inertia_shape(
                        geo_type,
                        scale,
                        None,
                        1000.0,
                        is_solid=False,
                        thickness=0.0,
                    )

                self.assertEqual(mass, 0.0)
                assert_np_equal(np.array(inertia), np.zeros(9), tol=0.0)

    def test_hollow_primitive_thickness_must_not_be_negative(self):
        with self.assertRaisesRegex(ValueError, "thickness must be >= 0"):
            compute_inertia_shape(
                GeoType.SPHERE,
                (0.5, 0.0, 0.0),
                None,
                1000.0,
                is_solid=False,
                thickness=-0.01,
            )

    def test_hollow_primitive_thickness_must_be_finite(self):
        for thickness in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(thickness=thickness):
                with self.assertRaisesRegex(ValueError, "thickness must be finite"):
                    compute_inertia_shape(
                        GeoType.SPHERE,
                        (0.5, 0.0, 0.0),
                        None,
                        1000.0,
                        is_solid=False,
                        thickness=thickness,
                    )

    def test_hollow_primitive_valid_thickness_returns_positive_mass(self):
        mass, com, inertia = compute_inertia_shape(
            GeoType.SPHERE,
            (0.5, 0.0, 0.0),
            None,
            1000.0,
            is_solid=False,
            thickness=0.05,
        )

        self.assertGreater(mass, 0.0)
        assert_np_equal(np.array(com), np.zeros(3), tol=1e-6)
        self.assertTrue(np.all(np.isfinite(np.array(inertia))))

    def test_hollow_capsule_has_uniform_shell_thickness(self):
        """Verify that a hollow capsule has the same wall thickness at the end caps as along the sides."""
        density = 1000.0
        radius = 0.5
        half_height = 1.0
        thickness = 0.1

        mass, com, _ = compute_inertia_shape(
            GeoType.CAPSULE, (radius, half_height, 0.0), None, density, is_solid=False, thickness=thickness
        )

        # Shell volume = capsule(radius, h) - capsule(radius - thickness, h): cylinder wall plus two hemispherical caps.
        inner_radius = radius - thickness
        volume = np.pi * 2.0 * half_height * (radius**2 - inner_radius**2) + 4.0 / 3.0 * np.pi * (
            radius**3 - inner_radius**3
        )
        self.assertAlmostEqual(mass, density * volume, delta=1.0e-6 * density * volume)
        assert_np_equal(np.array(com), np.zeros(3), tol=1.0e-6)

    def test_hollow_capsule_without_cylinder_matches_hollow_sphere(self):
        """Verify that a hollow capsule with zero half-height matches a hollow sphere."""
        density = 1000.0
        radius = 0.5
        thickness = 0.1

        m_cap, _, I_cap = compute_inertia_shape(
            GeoType.CAPSULE, (radius, 0.0, 0.0), None, density, is_solid=False, thickness=thickness
        )
        m_sph, _, I_sph = compute_inertia_shape(
            GeoType.SPHERE, (radius, 0.0, 0.0), None, density, is_solid=False, thickness=thickness
        )

        self.assertAlmostEqual(m_cap, m_sph, delta=1.0e-6 * m_sph)
        assert_np_equal(np.array(I_cap), np.array(I_sph), tol=1.0e-5)

    def test_hollow_capsule_inertia_matches_mesh_subtraction(self):
        """Verify hollow capsule inertia against outer minus inner capsule meshes."""
        density = 1000.0
        radius = 0.5
        half_height = 1.0
        thickness = 0.1

        m_an, _, I_an = compute_inertia_shape(
            GeoType.CAPSULE, (radius, half_height, 0.0), None, density, is_solid=False, thickness=thickness
        )

        # Both capsules are centered at the origin, so their inertia tensors subtract directly.
        def _mesh_inertia(r):
            mesh = newton.Mesh.create_capsule(
                r, half_height, up_axis=newton.Axis.Z, segments=256, compute_normals=False, compute_uvs=False
            )
            m, _, I, _ = compute_inertia_mesh(density, mesh.vertices, mesh.indices, is_solid=True)
            return m, np.array(I).reshape(3, 3)

        m_out, I_out = _mesh_inertia(radius)
        m_in, I_in = _mesh_inertia(radius - thickness)
        I_ref = I_out - I_in

        tol = 0.01  # 1% relative tolerance for the tessellated reference
        self.assertAlmostEqual(m_an, m_out - m_in, delta=tol * (m_out - m_in))
        I_an_np = np.array(I_an).reshape(3, 3)
        for i in range(3):
            self.assertAlmostEqual(I_an_np[i, i], I_ref[i, i], delta=tol * I_ref[i, i])

    def test_hollow_capsule_accepts_thickness_above_half_height(self):
        """Verify that a capsule shell thicker than its half-height is accepted when it fits the radius."""
        density = 1000.0
        radius = 0.5
        half_height = 0.2
        thickness = 0.3

        mass, _, _ = compute_inertia_shape(
            GeoType.CAPSULE, (radius, half_height, 0.0), None, density, is_solid=False, thickness=thickness
        )

        inner_radius = radius - thickness
        volume = np.pi * 2.0 * half_height * (radius**2 - inner_radius**2) + 4.0 / 3.0 * np.pi * (
            radius**3 - inner_radius**3
        )
        self.assertAlmostEqual(mass, density * volume, delta=1.0e-6 * density * volume)

    def test_hollow_cone_inertia(self):
        """Test hollow cone inertia via compute_inertia_shape against mesh subtraction.

        The hollow cone has a non-zero COM, so outer and inner cones have
        different COMs and the inertia tensors must be shifted (parallel-axis
        theorem) before subtraction.
        """

        density = 1000.0
        outer_radius = 1.0
        outer_half_height = 2.0
        thickness = 0.1

        # Analytical hollow cone via compute_inertia_shape
        scale = wp.vec3(outer_radius, outer_half_height, 0.0)
        m_an, com_an, I_an = compute_inertia_shape(
            GeoType.CONE, scale, None, density, is_solid=False, thickness=thickness
        )

        # Reference: mesh subtraction with proper parallel-axis shifts. The inner cone is bounded by
        # the base and the slanted side, each moved inward by the wall thickness.
        slant = np.hypot(outer_radius, 2.0 * outer_half_height)
        inner_base = -outer_half_height + thickness
        inner_apex = outer_half_height - thickness * slant / outer_radius
        inner_half_height = 0.5 * (inner_apex - inner_base)
        inner_radius = outer_radius * inner_half_height / outer_half_height
        v_out, i_out = self._create_cone_mesh(outer_radius, outer_half_height)
        v_in, i_in = self._create_cone_mesh(inner_radius, inner_half_height)
        v_in = np.array(v_in) + np.array([0.0, 0.0, 0.5 * (inner_base + inner_apex)])
        m_out, com_out, I_out, _ = compute_inertia_mesh(density, v_out, i_out, is_solid=True)
        m_in, com_in, I_in, _ = compute_inertia_mesh(density, v_in, i_in, is_solid=True)
        m_ref = m_out - m_in
        com_ref = (m_out * np.array(com_out) - m_in * np.array(com_in)) / m_ref

        def _shift(mass, I_mat, com_f, com_t):
            d = np.array(com_t) - np.array(com_f)
            return np.array(I_mat).reshape(3, 3) + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

        I_ref = _shift(m_out, I_out, com_out, com_ref) - _shift(m_in, I_in, com_in, com_ref)

        tol = 0.01  # 1% relative tolerance
        self.assertAlmostEqual(m_an, m_ref, delta=tol * abs(m_ref))
        assert_np_equal(np.array(com_an), com_ref, tol=1e-3)
        I_an_np = np.array(I_an).reshape(3, 3)
        # Check each diagonal with its own element-specific scale
        for i in range(3):
            self.assertAlmostEqual(I_an_np[i, i], I_ref[i, i], delta=tol * abs(I_ref[i, i]))

    def test_hollow_cone_has_uniform_shell_thickness(self):
        """Verify a hollow cone against integrating all points within the wall thickness of its surface."""
        density = 1000.0
        for radius, half_height, thickness in ((0.2, 0.4, 0.02), (0.5, 0.2, 0.05), (0.1, 0.6, 0.03)):
            with self.subTest(radius=radius, half_height=half_height, thickness=thickness):
                mass, com, inertia = compute_inertia_shape(
                    GeoType.CONE, (radius, half_height, 0.0), None, density, is_solid=False, thickness=thickness
                )

                # Midpoint rule over the (radial, axial) half-plane.
                n = 1500
                r = ((np.arange(n) + 0.5) * radius / n)[:, None]
                z = ((np.arange(n) + 0.5) * 2.0 * half_height / n - half_height)[None, :]
                slant = np.hypot(radius, 2.0 * half_height)
                side_distance = (radius * (half_height - z) - 2.0 * half_height * r) / slant
                base_distance = z + half_height
                in_wall = (side_distance >= 0.0) & (np.minimum(side_distance, base_distance) <= thickness)
                dm = density * in_wall * 2.0 * np.pi * r * (radius / n) * (2.0 * half_height / n)
                mass_ref = dm.sum()
                com_ref = (dm * z).sum() / mass_ref
                axial_ref = (dm * r**2).sum()
                radial_ref = 0.5 * axial_ref + (dm * (z - com_ref) ** 2).sum()

                self.assertAlmostEqual(mass, mass_ref, delta=5e-3 * mass_ref)
                assert_np_equal(np.array(com), np.array([0.0, 0.0, com_ref]), tol=5e-3 * half_height)
                inertia_ref = np.diag([radial_ref, radial_ref, axial_ref])
                assert_np_equal(np.array(inertia).reshape(3, 3), inertia_ref, tol=5e-3 * inertia_ref.max())

    def test_thin_hollow_cone_mass_matches_surface_area(self):
        """Verify the mass of a thin hollow cone approaches surface area times wall thickness."""
        density, radius, half_height, thickness = 1000.0, 0.2, 0.4, 1.0e-4
        mass, _, _ = compute_inertia_shape(
            GeoType.CONE, (radius, half_height, 0.0), None, density, is_solid=False, thickness=thickness
        )
        area = np.pi * radius * (radius + np.hypot(radius, 2.0 * half_height))
        self.assertAlmostEqual(mass, density * area * thickness, delta=2e-3 * density * area * thickness)

    def test_mesh_inertia_far_from_origin(self):
        """Mesh mass properties must not depend on where the vertices sit relative to the mesh origin."""
        density = 1000.0
        hx, hy, hz = 0.05, 0.03, 0.02
        box = newton.Mesh.create_box(hx, hy, hz, compute_inertia=False)
        vertices = np.array(box.vertices)
        indices = np.array(box.indices)

        m_ref, _, I_ref = compute_inertia_box(density, hx, hy, hz)
        I_ref = np.array(I_ref).reshape(3, 3)
        _, _, I_hollow_ref, vol_hollow_ref = compute_inertia_mesh(
            density, vertices, indices, is_solid=False, thickness=0.002
        )
        I_hollow_ref = np.array(I_hollow_ref).reshape(3, 3)

        offsets = np.array([[1.0, 0.0, 0.0], [5.0, -3.0, 2.0], [20.0, 20.0, 20.0], [-100.0, 50.0, 30.0]])
        for offset in offsets:
            with self.subTest(offset=offset):
                mass, com, inertia, _ = compute_inertia_mesh(density, vertices + offset, indices, is_solid=True)
                self.assertAlmostEqual(mass, m_ref, delta=1.0e-4 * m_ref)
                assert_np_equal(np.array(com), offset, tol=1.0e-5 * np.linalg.norm(offset))
                assert_np_equal(np.array(inertia).reshape(3, 3), I_ref, tol=1.0e-3 * np.max(I_ref))

                _, com, inertia, vol = compute_inertia_mesh(
                    density, vertices + offset, indices, is_solid=False, thickness=0.002
                )
                self.assertAlmostEqual(vol, vol_hollow_ref, delta=1.0e-4 * vol_hollow_ref)
                assert_np_equal(np.array(com), offset, tol=1.0e-5 * np.linalg.norm(offset))
                assert_np_equal(np.array(inertia).reshape(3, 3), I_hollow_ref, tol=1.0e-3 * np.max(I_hollow_ref))

        # An unreferenced vertex far away must not shift the reference point and collapse
        # the integrated geometry.
        offset = np.array([2.0, 2.0, 2.0])
        outlier = np.vstack([vertices + offset, [[1.0e8, 1.0e8, 1.0e8]]])
        mass, com, inertia, _ = compute_inertia_mesh(density, outlier, indices, is_solid=True)
        self.assertAlmostEqual(mass, m_ref, delta=1.0e-4 * m_ref)
        assert_np_equal(np.array(com), offset, tol=1.0e-5 * np.linalg.norm(offset))
        assert_np_equal(np.array(inertia).reshape(3, 3), I_ref, tol=1.0e-3 * np.max(I_ref))

        _, com, inertia, vol = compute_inertia_mesh(density, outlier, indices, is_solid=False, thickness=0.002)
        self.assertAlmostEqual(vol, vol_hollow_ref, delta=1.0e-4 * vol_hollow_ref)
        assert_np_equal(np.array(com), offset, tol=1.0e-5 * np.linalg.norm(offset))
        assert_np_equal(np.array(inertia).reshape(3, 3), I_hollow_ref, tol=1.0e-3 * np.max(I_hollow_ref))

        # A non-watertight mesh has no well-defined volume, but its result must still not
        # depend on where it sits, including across the point where its bounds reach the origin.
        open_indices = indices.reshape(-1, 3)[:-2].flatten()
        corner = -vertices.min(axis=0)
        m_open, _, I_open, _ = compute_inertia_mesh(density, vertices + corner, open_indices, is_solid=True)
        I_open = np.array(I_open).reshape(3, 3)
        for offset in (corner + np.array([0.0, 0.0, 1.0e-6]), corner + np.array([3.0, 0.0, 0.0]), np.zeros(3)):
            with self.subTest(open_offset=offset):
                mass, _, inertia, _ = compute_inertia_mesh(density, vertices + offset, open_indices, is_solid=True)
                self.assertAlmostEqual(mass, m_open, delta=1.0e-4 * abs(m_open))
                assert_np_equal(np.array(inertia).reshape(3, 3), I_open, tol=1.0e-3 * np.max(np.abs(I_open)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
