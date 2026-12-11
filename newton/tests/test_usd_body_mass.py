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
        ]
        resolve_mass_properties(builder, bodies, colliders, default_density=1000.0)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
