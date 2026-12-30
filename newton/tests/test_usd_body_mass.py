# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton.usd import (
    MassAPIValues,
    MassInputBody,
    MassInputCollider,
    resolve_mass_properties,
)

# Axial shapes are canonical along +Z; rotate them onto +X like an authored ``axis = "X"``.
_Z_TO_X = wp.transform((0.0, 0.0, 0.0), wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0)))


def _body_arrays(builder, body):
    return (
        builder.body_mass[body],
        np.array(builder.body_com[body], dtype=np.float64),
        np.array(builder.body_inertia[body], dtype=np.float64).reshape(3, 3),
    )


class TestUsdBodyMass(unittest.TestCase):
    """Resolve body mass from plain values, as both the pxr and OVStage readers supply them."""

    def test_matches_builder_shape_accumulation(self):
        """One resolution pass matches the builder's per-shape accumulation for every geometry type."""
        mesh = newton.Mesh.create_box(0.1, 0.2, 0.15)

        def add_shapes(builder, density):
            cfg = newton.ModelBuilder.ShapeConfig(density=density)
            hollow = newton.ModelBuilder.ShapeConfig(density=density, is_solid=False, margin=0.01)
            shapes = []
            for i in range(2):
                body = builder.add_body(xform=wp.transform((i, 0.0, 0.0), wp.quat_identity()))
                pose = wp.transform((0.1 * i, 0.2, -0.1), wp.quat_rpy(0.3, 0.2 * i, -0.4))
                shapes.append(builder.add_shape_box(body, xform=pose, hx=0.1, hy=0.2, hz=0.3, cfg=cfg))
                shapes.append(builder.add_shape_capsule(body, xform=_Z_TO_X, radius=0.05, half_height=0.2, cfg=cfg))
                shapes.append(builder.add_shape_cone(body, xform=pose, radius=0.1, half_height=0.15, cfg=cfg))
                shapes.append(builder.add_shape_sphere(body, radius=0.2, cfg=hollow))
                shapes.append(builder.add_shape_mesh(body, xform=pose, mesh=mesh, scale=(1.0, 2.0, 0.5), cfg=cfg))
            return shapes

        reference = newton.ModelBuilder()
        add_shapes(reference, 700.0)
        builder = newton.ModelBuilder()
        shapes = add_shapes(builder, 0.0)
        colliders = [MassInputCollider.from_shape(builder, s, label=f"/shape{s}", density=700.0) for s in shapes]
        bodies = [MassInputBody(body=b, label=f"/body{b}") for b in range(builder.body_count)]
        resolve_mass_properties(builder, bodies, colliders, default_density=1000.0)

        for body in range(builder.body_count):
            expected, actual = _body_arrays(reference, body), _body_arrays(builder, body)
            self.assertAlmostEqual(actual[0], expected[0], places=4)
            np.testing.assert_allclose(actual[1], expected[1], atol=1e-6)
            np.testing.assert_allclose(actual[2], expected[2], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(
                np.array(builder.body_inv_inertia[body]).reshape(3, 3),
                np.array(reference.body_inv_inertia[body]).reshape(3, 3),
                rtol=1e-4,
            )

    def test_mass_api_precedence(self):
        """Apply collider and body MassAPI values over the collider geometry."""
        builder = newton.ModelBuilder()
        zero = newton.ModelBuilder.ShapeConfig(density=0.0)
        colliders = []

        def add_two_cubes(body):
            # Collider mass and center of mass without inertia, rotated principal axes,
            # beside a collider with authored mass and inertia.
            first = builder.add_shape_box(
                body, xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5, cfg=zero
            )
            second = builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5, cfg=zero)
            colliders.append(
                MassInputCollider.from_shape(
                    builder,
                    first,
                    label="/first",
                    density=1000.0,
                    mass_api=MassAPIValues(
                        mass=2.0, center_of_mass=(0.25, 0.0, 0.0), principal_axes=(0.0, 0.0, 0.7071068, 0.7071068)
                    ),
                )
            )
            colliders.append(
                MassInputCollider.from_shape(
                    builder,
                    second,
                    label="/second",
                    density=1000.0,
                    mass_api=MassAPIValues(mass=3.0, diagonal_inertia=(1.0, 2.0, 3.0)),
                )
            )

        aggregate = builder.add_body()
        add_two_cubes(aggregate)
        scaled = builder.add_body()
        add_two_cubes(scaled)
        bare = builder.add_body()
        tensor = builder.add_body()
        axial = builder.add_body()
        # Authored collider values are in the prim frame, not the capsule's canonical +Z frame.
        capsule = builder.add_shape_capsule(axial, xform=_Z_TO_X, radius=0.05, half_height=0.1, cfg=zero)
        colliders.append(
            MassInputCollider.from_shape(
                builder,
                capsule,
                label="/capsule",
                density=1000.0,
                mass_api=MassAPIValues(mass=1.0, diagonal_inertia=(0.01, 0.02, 0.03), center_of_mass=(0.05, 0, 0)),
                prim_xform=wp.transform_identity(),
            )
        )

        # A collider with density and inertia but no mass, given as a direct record with a tuple transform.
        density_inertia = builder.add_body()
        colliders.append(
            MassInputCollider(
                body=density_inertia,
                label="/density_inertia",
                type=newton.GeoType.BOX,
                xform=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
                scale=(0.5, 0.5, 0.5),
                density=1000.0,
                mass_api=MassAPIValues(density=2.0, diagonal_inertia=(1.0, 2.0, 3.0)),
            )
        )
        # Collider newton:inertia, and a zero-thickness shell that keeps its authored values.
        collider_tensor = builder.add_body()
        colliders.append(
            MassInputCollider(
                body=collider_tensor,
                label="/collider_tensor",
                type=newton.GeoType.SPHERE,
                xform=wp.transform_identity(),
                scale=(0.2, 0.0, 0.0),
                density=1000.0,
                is_solid=False,
                thickness=0.0,
                mass_api=MassAPIValues(mass=1.0, diagonal_inertia=(5.0, 5.0, 5.0), inertia=(0.1, 0.2, 0.3, 0, 0, 0)),
            )
        )
        # A zero-thickness shell with an authored mass alone keeps that mass, with its thin-shell geometry.
        shell_mass = builder.add_body()
        colliders.append(
            MassInputCollider(
                body=shell_mass,
                label="/shell_mass",
                type=newton.GeoType.SPHERE,
                xform=wp.transform_identity(),
                scale=(0.2, 0.0, 0.0),
                density=1000.0,
                is_solid=False,
                thickness=0.0,
                mass_api=MassAPIValues(mass=1.0, center_of_mass=(0.25,)),
            )
        )
        # A hollow cone with authored mass and inertia keeps the center of mass of its shell.
        shell_cone = builder.add_body()
        cone_shell = MassInputCollider(
            body=shell_cone,
            label="/shell_cone",
            type=newton.GeoType.CONE,
            xform=wp.transform_identity(),
            scale=(1.0, 1.0, 0.0),
            density=1000.0,
            is_solid=False,
            thickness=0.1,
            mass_api=MassAPIValues(mass=1.0, diagonal_inertia=(1.0, 1.0, 1.0)),
        )
        colliders.append(cone_shell)
        shell_com = newton.geometry.compute_inertia_shape(newton.GeoType.CONE, (1.0, 1.0, 0.0), None, 1.0, False, 0.1)[
            1
        ]
        # Principal axes of any finite magnitude are normalized before use.
        axes_bodies = [builder.add_body() for _ in range(3)]
        # An authored body mass and center of mass: the collider inertia is expressed about that point.
        offset_com = builder.add_body()
        offset_cube = builder.add_shape_box(
            offset_com, xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5, cfg=zero
        )
        colliders.append(MassInputCollider.from_shape(builder, offset_cube, label="/offset_cube", density=2.0))

        bodies = [
            MassInputBody(body=aggregate, label="/aggregate", mass_api=MassAPIValues()),
            MassInputBody(body=scaled, label="/scaled", mass_api=MassAPIValues(mass=10.0)),
            MassInputBody(body=bare, label="/bare", mass_api=MassAPIValues(mass=2.0)),
            MassInputBody(
                body=tensor,
                label="/tensor",
                mass_api=MassAPIValues(mass=1.0, diagonal_inertia=(5.0, 5.0, 5.0), inertia=(1, 2, 3, 0.1, 0, 0)),
            ),
            MassInputBody(body=axial, label="/axial"),
            MassInputBody(body=density_inertia, label="/density_inertia"),
            MassInputBody(body=collider_tensor, label="/collider_tensor"),
            MassInputBody(body=shell_cone, label="/shell_cone"),
            MassInputBody(body=shell_mass, label="/shell_mass"),
            *(
                MassInputBody(
                    body=body,
                    label=f"/axes{body}",
                    mass_api=MassAPIValues(
                        mass=1.0, diagonal_inertia=(1.0, 2.0, 3.0), principal_axes=(0.0, 0.0, magnitude, magnitude)
                    ),
                )
                for body, magnitude in zip(axes_bodies, (1.0, 1e200, 1e-200), strict=True)
            ),
            MassInputBody(
                body=offset_com, label="/offset_com", mass_api=MassAPIValues(mass=4.0, center_of_mass=(0.0, 0.5, 0.0))
            ),
        ]
        with self.assertWarnsRegex(UserWarning, "centerOfMass must have 3 components, got 1"):
            resolve_mass_properties(builder, bodies, colliders, default_density=1000.0)

        # The malformed center of mass is unspecified, so the thin spherical shell limit (2/3 m r^2) applies.
        mass, com, inertia = _body_arrays(builder, shell_mass)
        self.assertAlmostEqual(mass, 1.0, places=6)
        np.testing.assert_allclose(com, [0.0, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(inertia, np.eye(3) * (2.0 / 3.0) * 0.2**2, rtol=1e-5)

        # The first cube's 1/3 geometric inertia moves to its authored center of mass at x = 1.25.
        expected = np.diag([4.0 / 3.0, 13.0 / 3.0, 16.0 / 3.0])
        for body, factor in ((aggregate, 1.0), (scaled, 2.0)):
            mass, com, inertia = _body_arrays(builder, body)
            self.assertAlmostEqual(mass, 5.0 * factor, places=5)
            np.testing.assert_allclose(com, [0.5, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(inertia, expected * factor, atol=1e-5)

        # Authored mass without a collider uses a solid sphere of radius 0.1 [m].
        np.testing.assert_allclose(_body_arrays(builder, bare)[2], np.eye(3) * 0.4 * 2.0 * 0.1**2, rtol=1e-6)
        # newton:inertia takes precedence over the diagonal inertia.
        np.testing.assert_allclose(
            _body_arrays(builder, tensor)[2], [[1.0, 0.1, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 3.0]], rtol=1e-6
        )
        mass, com, inertia = _body_arrays(builder, axial)
        np.testing.assert_allclose(com, [0.05, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(inertia, np.diag([0.01, 0.02, 0.03]), atol=1e-7)

        mass, com, inertia = _body_arrays(builder, density_inertia)
        self.assertAlmostEqual(mass, 2.0, places=6)
        np.testing.assert_allclose(inertia, np.diag([1.0, 2.0, 3.0]), atol=1e-6)
        mass, com, inertia = _body_arrays(builder, collider_tensor)
        self.assertAlmostEqual(mass, 1.0, places=6)
        np.testing.assert_allclose(inertia, np.diag([0.1, 0.2, 0.3]), atol=1e-6)

        np.testing.assert_allclose(_body_arrays(builder, shell_cone)[1], np.array(shell_com), atol=1e-6)
        self.assertLess(shell_com[2], -0.5)  # The solid cone's center of mass is at -half_height / 2.

        # A 90-degree rotation about z swaps the x and y principal moments.
        for body in axes_bodies:
            np.testing.assert_allclose(_body_arrays(builder, body)[2], np.diag([2.0, 1.0, 3.0]), atol=1e-6)

        # The 2 [kg] cube at x = 1 moves to (0, 0.5, 0), then scales to 4 [kg], as in OpenUSD.
        mass, com, inertia = _body_arrays(builder, offset_com)
        self.assertAlmostEqual(mass, 4.0, places=6)
        np.testing.assert_allclose(com, [0.0, 0.5, 0.0], atol=1e-7)
        expected = 2.0 * (np.eye(3) / 3.0 + 2.0 * (1.25 * np.eye(3) - np.outer([-1.0, 0.5, 0.0], [-1.0, 0.5, 0.0])))
        np.testing.assert_allclose(inertia, expected, atol=1e-5)

    def test_invalid_inputs_leave_builder_unchanged(self):
        """Reject invalid densities before writing any body."""
        builder = newton.ModelBuilder()
        first = builder.add_body()
        second = builder.add_body()
        builder.body_mass[second] = 1.0  # Mass without inertia needs the default density.
        cube = builder.add_shape_box(first, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        collider = MassInputCollider.from_shape(builder, cube, label="/cube", density=1000.0)
        bodies = [
            MassInputBody(body=first, label="/first"),
            MassInputBody(body=second, label="/second", mass_api=MassAPIValues()),
        ]
        with self.assertRaisesRegex(ValueError, "default_density must be finite and positive"):
            resolve_mass_properties(builder, bodies, [collider], default_density=0.0)
        self.assertEqual(builder.body_mass[first], 0.0)

        with self.assertRaisesRegex(ValueError, "appears more than once"):
            resolve_mass_properties(builder, [*bodies, bodies[0]], [collider], default_density=1000.0)
        with self.assertRaisesRegex(ValueError, "out of range"):
            resolve_mass_properties(builder, [MassInputBody(body=-1, label="/world")], [], default_density=1000.0)
        with self.assertRaisesRegex(ValueError, "out of range"):
            MassInputCollider.from_shape(builder, -1, label="/missing", density=1000.0)
        self.assertEqual(builder.body_mass[first], 0.0)

        negative_shell = MassInputCollider(
            body=first,
            label="/negative_shell",
            type=newton.GeoType.SPHERE,
            xform=wp.transform_identity(),
            scale=(0.2, 0.0, 0.0),
            density=1000.0,
            is_solid=False,
            thickness=-0.1,
            mass_api=MassAPIValues(mass=1.0),
        )
        with self.assertRaisesRegex(ValueError, "shell thickness must be finite"):
            resolve_mass_properties(builder, bodies, [negative_shell], default_density=1000.0)

        nan_collider = MassInputCollider.from_shape(builder, cube, label="/nan", density=float("nan"))
        with self.assertRaisesRegex(ValueError, "density must be finite"):
            resolve_mass_properties(builder, bodies, [nan_collider], default_density=1000.0)
        self.assertEqual(builder.body_mass[first], 0.0)

        bad_mode = MassInputCollider.from_shape(builder, cube, label="/bad_mode", density=1000.0, mesh_inertia="solid")
        with self.assertRaisesRegex(ValueError, "unsupported mesh_inertia"):
            resolve_mass_properties(builder, bodies, [bad_mode], default_density=1000.0)
        bad_hull = MassInputCollider.from_shape(
            builder, cube, label="/bad_hull", density=1000.0, mesh_inertia="convex", mesh_inertia_maxhullvert=-1
        )
        with self.assertRaisesRegex(ValueError, "mesh_inertia_maxhullvert must be >= 0"):
            resolve_mass_properties(builder, bodies, [bad_hull], default_density=1000.0)
        self.assertEqual(builder.body_mass[first], 0.0)

    def test_mesh_inertia_modes_without_pxr(self):
        """Resolve MuJoCo mesh_inertia modes directly through resolve_mass_properties without pxr."""
        square = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
        indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
        mesh = newton.Mesh(square, indices, compute_inertia=False)

        builder = newton.ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_mesh(
            body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, is_solid=False)
        )
        collider = MassInputCollider.from_shape(
            builder, shape, label="/square", density=2.0, thickness=0.0, mesh_inertia="shell"
        )
        resolve_mass_properties(builder, [MassInputBody(body=body, label="/body")], [collider], default_density=1000.0)
        mass, com, inertia = _body_arrays(builder, body)
        self.assertAlmostEqual(mass, 2.0, places=6)
        np.testing.assert_allclose(com, [0.5, 0.5, 1.0], atol=1e-6)
        np.testing.assert_allclose(inertia, np.diag([2.0 / 12.0, 2.0 / 12.0, 2.0 / 6.0]), atol=1e-6)

    def test_zero_thickness_shell_inertia_limit(self):
        """Zero-thickness shells with authored mass match the t -> 0+ hollow shell limit across all shapes."""
        box_mesh = newton.Mesh.create_box(0.2, 0.35, 0.5, duplicate_vertices=False, compute_inertia=False)
        open_quad = newton.Mesh(
            np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32),
            np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
            compute_inertia=False,
        )

        # Verify continuity against a thin finite-thickness shell for every supported GeoType.
        cases = [
            ("sphere", newton.GeoType.SPHERE, (0.3, 0.0, 0.0), None, 1e-4, 1e-3),
            ("box", newton.GeoType.BOX, (0.2, 0.35, 0.5), None, 1e-4, 1e-3),
            ("capsule", newton.GeoType.CAPSULE, (0.2, 0.45, 0.0), None, 1e-4, 1e-3),
            ("capsule_zero_h", newton.GeoType.CAPSULE, (0.25, 0.0, 0.0), None, 1e-4, 1e-3),
            ("cylinder", newton.GeoType.CYLINDER, (0.25, 0.6, 0.0), None, 1e-4, 1e-3),
            ("barrel_cylinder", newton.GeoType.CYLINDER, (0.25, 0.6, 1.5), None, 1e-4, 1e-3),
            ("cone", newton.GeoType.CONE, (0.3, 0.5, 0.0), None, 1e-4, 1e-3),
            ("ellipsoid", newton.GeoType.ELLIPSOID, (0.2, 0.35, 0.55), None, 1e-4, 1e-3),
            ("mesh", newton.GeoType.MESH, (1.0, 1.0, 1.0), box_mesh, 1e-3, 1e-3),
            ("convex_mesh", newton.GeoType.CONVEX_MESH, (1.5, 0.8, 1.2), box_mesh, 1e-3, 1e-3),
        ]
        authored_mass = 2.5

        for name, geo_type, scale, src, tiny_t, tol in cases:
            with self.subTest(shape=name):
                builder = newton.ModelBuilder()
                b_zero = builder.add_body()
                b_tiny = builder.add_body()
                b_body_mass = builder.add_body()
                b_solid = builder.add_body()
                colliders = [
                    MassInputCollider(
                        body=b_zero,
                        label=f"/{name}_zero",
                        type=geo_type,
                        xform=wp.transform_identity(),
                        scale=scale,
                        src=src,
                        density=1000.0,
                        is_solid=False,
                        thickness=0.0,
                        mass_api=MassAPIValues(mass=authored_mass),
                    ),
                    MassInputCollider(
                        body=b_tiny,
                        label=f"/{name}_tiny",
                        type=geo_type,
                        xform=wp.transform_identity(),
                        scale=scale,
                        src=src,
                        density=1000.0,
                        is_solid=False,
                        thickness=tiny_t,
                        mass_api=MassAPIValues(mass=authored_mass),
                    ),
                    MassInputCollider(
                        body=b_body_mass,
                        label=f"/{name}_body_mass",
                        type=geo_type,
                        xform=wp.transform_identity(),
                        scale=scale,
                        src=src,
                        density=1000.0,
                        is_solid=False,
                        thickness=0.0,
                    ),
                    MassInputCollider(
                        body=b_solid,
                        label=f"/{name}_solid",
                        type=geo_type,
                        xform=wp.transform_identity(),
                        scale=scale,
                        src=src,
                        density=1000.0,
                        is_solid=True,
                        thickness=0.0,
                        mass_api=MassAPIValues(mass=authored_mass),
                    ),
                ]
                bodies = [
                    MassInputBody(body=b_zero, label=f"/{name}_zero_body"),
                    MassInputBody(body=b_tiny, label=f"/{name}_tiny_body"),
                    MassInputBody(
                        body=b_body_mass,
                        label=f"/{name}_authored_body",
                        mass_api=MassAPIValues(mass=authored_mass),
                    ),
                    MassInputBody(body=b_solid, label=f"/{name}_solid_body"),
                ]
                resolve_mass_properties(builder, bodies, colliders, default_density=1000.0)

                m_zero, com_zero, I_zero = _body_arrays(builder, b_zero)
                _m_tiny, com_tiny, I_tiny = _body_arrays(builder, b_tiny)
                m_bm, com_bm, I_bm = _body_arrays(builder, b_body_mass)
                _, _, I_solid = _body_arrays(builder, b_solid)

                self.assertAlmostEqual(m_zero, authored_mass, places=6)
                self.assertAlmostEqual(m_bm, authored_mass, places=6)
                np.testing.assert_allclose(com_zero, com_tiny, atol=tol)
                np.testing.assert_allclose(I_zero, I_tiny, rtol=tol, atol=1e-6)
                np.testing.assert_allclose(com_bm, com_zero, atol=1e-6)
                np.testing.assert_allclose(I_bm, I_zero, rtol=1e-6, atol=1e-7)
                # Thin shell always has strictly larger rotational inertia trace than the same-mass solid.
                self.assertGreater(np.trace(I_zero), np.trace(I_solid))

        # Open (non-watertight) zero-thickness mesh shell with authored mass gets exact surface inertia.
        builder = newton.ModelBuilder()
        b_open = builder.add_body()
        b_no_mass = builder.add_body()
        b_mixed = builder.add_body()
        colliders = [
            MassInputCollider(
                body=b_open,
                label="/open_quad",
                type=newton.GeoType.MESH,
                xform=wp.transform_identity(),
                scale=(1.0, 1.0, 1.0),
                src=open_quad,
                density=1000.0,
                is_solid=False,
                thickness=0.0,
                mass_api=MassAPIValues(mass=3.0),
            ),
            # Without authored mass on collider or body, a zero-thickness shell still contributes zero mass.
            MassInputCollider(
                body=b_no_mass,
                label="/no_mass_shell",
                type=newton.GeoType.SPHERE,
                xform=wp.transform_identity(),
                scale=(0.2, 0.0, 0.0),
                density=1000.0,
                is_solid=False,
                thickness=0.0,
            ),
            # Mixed body with a solid collider and an un-massed zero-thickness shell keeps the solid mass limit.
            MassInputCollider(
                body=b_mixed,
                label="/mixed_solid",
                type=newton.GeoType.SPHERE,
                xform=wp.transform_identity(),
                scale=(0.2, 0.0, 0.0),
                density=1000.0,
                is_solid=True,
                thickness=0.0,
            ),
            MassInputCollider(
                body=b_mixed,
                label="/mixed_zero_shell",
                type=newton.GeoType.SPHERE,
                xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()),
                scale=(0.2, 0.0, 0.0),
                density=1000.0,
                is_solid=False,
                thickness=0.0,
            ),
        ]
        bodies = [
            MassInputBody(body=b_open, label="/open_body"),
            MassInputBody(body=b_no_mass, label="/no_mass_body"),
            MassInputBody(body=b_mixed, label="/mixed_body", mass_api=MassAPIValues(mass=2.0)),
        ]
        with self.assertWarnsRegex(UserWarning, "zero mass and inertia"):
            resolve_mass_properties(builder, bodies, colliders, default_density=1000.0)

        m_open, com_open, I_open = _body_arrays(builder, b_open)
        self.assertAlmostEqual(m_open, 3.0, places=6)
        np.testing.assert_allclose(com_open, [0.5, 0.5, 1.0], atol=1e-6)
        np.testing.assert_allclose(I_open, np.diag([3.0 / 12.0, 3.0 / 12.0, 3.0 / 6.0]), atol=1e-6)

        m_none, _, I_none = _body_arrays(builder, b_no_mass)
        self.assertEqual(m_none, 0.0)
        np.testing.assert_allclose(I_none, np.zeros((3, 3)), atol=0.0)

        m_mixed, com_mixed, I_mixed = _body_arrays(builder, b_mixed)
        self.assertAlmostEqual(m_mixed, 2.0, places=6)
        np.testing.assert_allclose(com_mixed, [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(I_mixed, np.eye(3) * 0.4 * 2.0 * 0.2**2, rtol=1e-5)

        # Multiple zero-thickness shells on one body with body-level authored mass converge to the uniform t -> 0+ limit.
        builder_multi = newton.ModelBuilder()
        b_multi_zero = builder_multi.add_body()
        b_multi_tiny = builder_multi.add_body()
        multi_colliders = []
        for body, t in ((b_multi_zero, 0.0), (b_multi_tiny, 1e-4)):
            multi_colliders.append(
                MassInputCollider(
                    body=body,
                    label=f"/multi_sphere_{t}",
                    type=newton.GeoType.SPHERE,
                    xform=wp.transform((-0.5, 0.0, 0.0), wp.quat_identity()),
                    scale=(0.2, 0.0, 0.0),
                    density=1000.0,
                    is_solid=False,
                    thickness=t,
                )
            )
            multi_colliders.append(
                MassInputCollider(
                    body=body,
                    label=f"/multi_box_{t}",
                    type=newton.GeoType.BOX,
                    xform=wp.transform((0.5, 0.0, 0.0), wp.quat_identity()),
                    scale=(0.2, 0.2, 0.2),
                    density=2000.0,
                    is_solid=False,
                    thickness=t,
                )
            )
        resolve_mass_properties(
            builder_multi,
            [
                MassInputBody(body=b_multi_zero, label="/multi_zero", mass_api=MassAPIValues(mass=5.0)),
                MassInputBody(body=b_multi_tiny, label="/multi_tiny", mass_api=MassAPIValues(mass=5.0)),
            ],
            multi_colliders,
            default_density=1000.0,
        )
        m_mz, com_mz, I_mz = _body_arrays(builder_multi, b_multi_zero)
        _m_mt, com_mt, I_mt = _body_arrays(builder_multi, b_multi_tiny)
        self.assertAlmostEqual(m_mz, 5.0, places=6)
        np.testing.assert_allclose(com_mz, com_mt, atol=1e-3)
        np.testing.assert_allclose(I_mz, I_mt, rtol=1e-3, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
