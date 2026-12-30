# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import tracemalloc
import unittest
import warnings
from dataclasses import replace

import numpy as np
import warp as wp

import newton
from newton._src.sim.collide import _variant_options
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)


def _variant(
    kind: str,
    mu: float = 1.0,
    mu_static: float | None = None,
    tag: int = 0,
    friction_mode: newton.ShapeFrictionMode = newton.ShapeFrictionMode.SLIDING,
) -> newton.ModelBuilder:
    """Build a single-body variant: a 125 kg cube, the same cube as a mesh, or two small offset spheres."""
    builder = newton.ModelBuilder()
    builder.rigid_gap = 0.01
    builder.add_custom_attribute(
        newton.ModelBuilder.CustomAttribute(
            name="tag", namespace="test", frequency=newton.Model.AttributeFrequency.SHAPE, dtype=wp.int32
        )
    )
    body = builder.add_body(label=kind)
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu, mu_static=mu_static, friction_mode=friction_mode)
    attributes = {"test:tag": tag}
    if kind == "cube":
        builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=cfg, custom_attributes=attributes)
    elif kind == "mesh":
        builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.25), cfg=cfg, custom_attributes=attributes)
    else:
        for z in (-0.05, 0.05):
            xform = wp.transform((0.0, 0.0, z), wp.quat_identity())
            builder.add_shape_sphere(body, xform=xform, radius=0.05, cfg=cfg, custom_attributes=attributes)
    return builder


def _scene(
    world_count: int, *, kinds=("cube", "spheres"), initial: int = 0, height: float = 0.2, box_ground: bool = False
):
    """Replicate one body with variants per world above a flat support."""
    env = newton.ModelBuilder()
    body = env.add_body(xform=wp.transform((0.0, 0.0, height), wp.quat_identity()), label="object")
    env.add_body_variants(body, [_variant(kind) for kind in kinds], initial=initial)
    scene = newton.ModelBuilder()
    scene.replicate(env, world_count)
    scene.rigid_gap = 0.01
    if box_ground:
        scene.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1, xform=wp.transform((0.0, 0.0, -0.1), wp.quat_identity()))
    else:
        scene.add_ground_plane()
    return scene


def _select(model, variants, bodies=None):
    return model.select_body_variants(
        wp.array(variants, dtype=wp.int32, device=model.device),
        bodies=None if bodies is None else wp.array(bodies, dtype=wp.int32, device=model.device),
    )


def _two_set_scene(world_count: int) -> newton.ModelBuilder:
    """Two variant bodies per world with different variant sets, row counts, and shape types."""
    hidden = newton.ModelBuilder()
    hidden.add_shape_box(
        hidden.add_body(), hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    )
    env = newton.ModelBuilder()
    first = env.add_body(xform=wp.transform((0.0, 0.0, 0.2), wp.quat_identity()), label="first")
    env.add_body_variants(first, [_variant("cube"), _variant("spheres"), _variant("mesh"), hidden], initial=1)
    second = env.add_body(xform=wp.transform((1.0, 0.0, 0.2), wp.quat_identity()), label="second")
    env.add_body_variants(second, [_variant("spheres"), _variant("cube")])
    scene = newton.ModelBuilder()
    scene.replicate(env, world_count)
    return scene


def _expanded_variant_pairs(model) -> tuple[np.ndarray, np.ndarray]:
    """Every (variant row, variant shape) pair a variant body can hold, one entry per body."""
    table = model._variant_row_shape.numpy()
    table_start = model._variant_row_shape_start.numpy()
    rows = model._body_variant_rows.numpy()
    first = model._body_variant_first.numpy()
    counts = model._body_variant_count.numpy()
    row_shapes, variant_shapes = [], []
    for body in np.flatnonzero(model._body_variant_set >= 0):
        entries = table[table_start[first[body]] : table_start[first[body] + counts[body]]]
        held = entries >= 0
        row_shapes.append(rows[body, 0] + (np.arange(len(entries)) % rows[body, 1])[held])
        variant_shapes.append(entries[held])
    return np.concatenate(row_shapes), np.concatenate(variant_shapes)


class TestBodyVariants(unittest.TestCase):
    def test_material_pair_ids_follow_replicated_variants(self):
        """Remap builder-local material IDs when adding and replicating variants."""
        cube = _variant("cube")
        cube_id = cube.add_material("cube")
        cube.shape_material_id[0] = cube_id
        cube.set_material_pair(cube_id, cube_id, mu=0.25)
        spheres = _variant("spheres")
        sphere_id = spheres.add_material("spheres")
        spheres.shape_material_id[:] = [sphere_id, sphere_id]
        spheres.set_material_pair(sphere_id, sphere_id, mu=0.5)
        env = newton.ModelBuilder()
        env.add_material("env")
        env.add_body_variants(env.add_body(), [cube, spheres])
        scene = newton.ModelBuilder()
        scene.add_material("spheres")
        scene.add_material("scene")
        scene.replicate(env, 2)
        model = scene.finalize(device="cpu")

        self.assertEqual(model.material_names, ("spheres", "scene", "env", "cube"))
        _select(model, [1, 0])
        np.testing.assert_array_equal(model.shape_material_id.numpy()[[0, 1, 2]], [0, 0, 3])
        self.assertEqual(model.get_material_pair_index(0, 0), 0)
        self.assertEqual(model.get_material_pair_index(3, 3), 1)
        np.testing.assert_array_equal(model.material_pair_values.numpy()["mu"], [[0.5, 0.25]])

        # Repeated merges share the registry, geometry, and variant rows.
        # The shared IDs still get translated through another merge.
        repeated = newton.ModelBuilder()
        repeated.add_material("scene")
        repeated.add_world(env)
        repeated.add_world(env)
        nested = newton.ModelBuilder()
        nested.add_material("outer")
        nested.add_world(repeated)
        model = nested.finalize(device=wp.get_device())
        self.assertEqual(model._variant_shape_count, 3)
        _select(model, [1, 0])
        np.testing.assert_array_equal(model.shape_material_id.numpy()[:3], [4, 4, 3])
        _select(model, [0, 1])
        np.testing.assert_array_equal(model.shape_material_id.numpy()[[0, 2, 3]], [3, 4, 4])
        if model.device.is_cuda:
            choices = wp.array([1, 0], dtype=wp.int32, device=model.device)
            with wp.ScopedCapture(device=model.device) as capture:
                model.select_body_variants(choices)
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(model.shape_material_id.numpy()[:3], [4, 4, 3])

        # Independently declared bodies share the named material and its self-pair.
        shared = newton.ModelBuilder()
        for _ in range(2):
            shared.add_body_variants(shared.add_body(), [cube, spheres])
        model = shared.finalize(device="cpu")
        _select(model, [0, 0])
        ids = model.shape_material_id.numpy()[[0, 2]]
        np.testing.assert_array_equal(ids, [0, 0])
        self.assertGreaterEqual(model.get_material_pair_index(*ids), 0)

        # A registered material does not require duplicating sets whose
        # shapes all use the default material sentinel.
        plain = newton.ModelBuilder()
        plain.add_material("unused")
        plain.add_body_variants(plain.add_body(), [_variant("cube")])
        repeated = newton.ModelBuilder()
        repeated.add_world(plain)
        repeated.add_world(plain)
        model = repeated.finalize(device="cpu")
        self.assertEqual(model._variant_shape_count, 1)
        self.assertIsNone(model.shape_material_id)
        self.assertIsNone(model._body_variant_material_start)

    def test_finalize_tables_and_initial_selection(self):
        cube, spheres = _variant("cube"), _variant("spheres")
        env = newton.ModelBuilder()
        body = env.add_body(mass=2.0, com=(0.0, 0.0, 1.0), inertia=wp.diag(wp.vec3(0.1)), label="object")
        env.add_shape_capsule(body, radius=0.01, half_height=0.01, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        env.add_body_variants(body, [cube, spheres], initial=1, labels=["a", "b"])
        scene = newton.ModelBuilder()
        scene.replicate(env, 2)
        model = scene.finalize(device="cpu")

        # Per world: the fixed capsule and two variant rows. The worlds share one copy of the variants.
        self.assertEqual(model.shape_count, 6)
        self.assertEqual(model._variant_shape_count, 3)
        self.assertEqual(model.body_variant_labels(1), ["a", "b"])
        np.testing.assert_array_equal(model.body_variant.numpy(), [1, 1])
        self.assertEqual(model.shape_label[1], "object/variant_collider_0")
        self.assertEqual(model.body_shapes[1], [3, 4, 5])

        # The fixed mass at z = 1 combines with the spheres' mass centered at the origin.
        sphere_mass = spheres.body_mass[0]
        mass = 2.0 + sphere_mass
        np.testing.assert_allclose(model.body_mass.numpy(), [mass, mass], rtol=1e-6)
        np.testing.assert_allclose(model.body_inv_mass.numpy(), [1.0 / mass] * 2, rtol=1e-6)
        np.testing.assert_allclose(model.body_com.numpy()[:, 2], [2.0 / mass] * 2, rtol=1e-6)
        offset_inertia = 2.0 * (1.0 - 2.0 / mass) ** 2 + sphere_mass * (2.0 / mass) ** 2
        expected_ixx = 0.1 + np.asarray(spheres.body_inertia[0]).reshape(3, 3)[0, 0] + offset_inertia
        np.testing.assert_allclose(model.body_inertia.numpy()[:, 0, 0], [expected_ixx] * 2, rtol=1e-5)

    def test_select_body_variants(self):
        env = newton.ModelBuilder()
        body = env.add_body(xform=wp.transform((0.0, 0.0, 0.2), wp.quat_identity()), label="object")
        rolling = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
        cube = _variant("cube", mu=0.9, tag=1, friction_mode=rolling)
        spheres = _variant("spheres", mu=0.2, mu_static=0.6, tag=2, friction_mode=rolling)
        spheres.shape_opacity[:] = [0.5, 0.5]
        # Variant rows hold the default of the deprecated mujoco:condim, which must not override their modes.
        for builder in (env, cube, spheres):
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        env.add_body_variants(body, [cube, spheres])
        scene = newton.ModelBuilder()
        scene.replicate(env, 3)
        model = scene.finalize(device="cpu")
        initial_mass = model.body_mass.numpy().copy()

        flags = _select(model, [1, 0, 5], bodies=[0, 1, 2])
        self.assertEqual(
            flags,
            newton.ModelFlags.SHAPE_TYPE_AND_SOURCE
            | newton.ModelFlags.SHAPE_PROPERTIES
            | newton.ModelFlags.BODY_INERTIAL_PROPERTIES,
        )
        # Body 2's index is out of range, so it keeps the cube.
        np.testing.assert_array_equal(model.body_variant.numpy(), [1, 0, 0])
        np.testing.assert_array_equal(model.shape_type.numpy()[:3], [newton.GeoType.SPHERE] * 2 + [newton.GeoType.BOX])
        # The cube leaves the second row empty: it neither collides nor renders.
        live = int(newton.ShapeFlags.VISIBLE | newton.ShapeFlags.COLLIDE_SHAPES)
        np.testing.assert_array_equal(model.shape_flags.numpy()[[1, 3, 5]] & live, [live, 0, 0])
        # Materials, opacity, and shape custom attributes follow the variant; the cube's unset
        # mu_static resolved to its mu.
        np.testing.assert_allclose(model.shape_material_mu.numpy()[:3], [0.2, 0.2, 0.9])
        np.testing.assert_allclose(model.shape_material_mu_static.numpy()[:3], [0.6, 0.6, 0.9])
        # Rows keep their friction mode, which solvers build their constraints from.
        np.testing.assert_array_equal(model.shape_material_friction_mode.numpy(), [rolling] * 6)
        np.testing.assert_allclose(model.shape_opacity.numpy()[:3], [0.5, 0.5, 1.0])
        np.testing.assert_array_equal(model.test.tag.numpy()[:3], [2, 2, 1])
        self.assertLess(model.body_mass.numpy()[0], initial_mass[0])
        np.testing.assert_allclose(model.body_mass.numpy()[1:], initial_mass[1:])

        # Ray casts follow the BVH refit: the ray passes above world 0's spheres but hits world 1's cube.
        model.bvh_refit_shapes(model.state())
        shape_id = wp.zeros(2, dtype=wp.int32, device="cpu")
        newton.intersect_ray(
            model,
            ray_origins=wp.array([(-2.0, 0.0, 0.4)] * 2, dtype=wp.vec3, device="cpu"),
            ray_directions=wp.array([(1.0, 0.0, 0.0)] * 2, dtype=wp.vec3, device="cpu"),
            ray_worlds=wp.array([0, 1], dtype=wp.int32, device="cpu"),
            out_shape_id=shape_id,
        )
        np.testing.assert_array_equal(shape_id.numpy(), [-1, 2])

        _select(model, [0, -1, 1])
        np.testing.assert_array_equal(model.body_variant.numpy(), [0, 0, 1])
        with self.assertRaisesRegex(ValueError, "one variant per body"):
            _select(model, [0])

    def test_variant_attribute_notify_flags(self):
        """Variants' declarations of a shape attribute merge their notify flags in any order."""
        shape_properties = newton.ModelFlags.SHAPE_PROPERTIES

        def flagged(notify_flags):
            variant = _variant("cube")
            tag = variant.custom_attributes["test:tag"]
            variant.custom_attributes["test:tag"] = replace(tag, notify_flags=notify_flags)
            return variant

        for order in ((None, shape_properties), (shape_properties, None)):
            with self.subTest(order=order):
                builder = newton.ModelBuilder()
                variants = [flagged(notify_flags) for notify_flags in order]
                builder.add_body_variants(builder.add_body(), variants)
                model = builder.finalize(device="cpu")
                self.assertEqual(model.get_attribute_notify_flags("test:tag"), shape_properties)
                # The variant without flags keeps its own declaration.
                self.assertIsNone(variants[order.index(None)].custom_attributes["test:tag"].notify_flags)

        # An undeclared first variant does not hide a conflict between later ones.
        builder = newton.ModelBuilder()
        variants = [flagged(None), flagged(shape_properties), flagged(newton.ModelFlags.BODY_PROPERTIES)]
        with self.assertRaisesRegex(ValueError, "declared differently"):
            builder.add_body_variants(builder.add_body(), variants)

        # The builder's own declaration without flags adopts a variant's flags.
        builder = newton.ModelBuilder()
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="tag", namespace="test", frequency=newton.Model.AttributeFrequency.SHAPE, dtype=wp.int32
            )
        )
        builder.add_body_variants(builder.add_body(), [flagged(shape_properties)])
        self.assertEqual(builder.custom_attributes["test:tag"].notify_flags, shape_properties)

    def test_variant_ids_follow_bodies(self):
        """Variant ids are positions in each body's list, whatever else the scene declares."""
        scene = newton.ModelBuilder()
        scene.add_body_variants(scene.add_body(label="first"), [_variant("spheres"), _variant("cube")])
        env = newton.ModelBuilder()
        env.add_body_variants(env.add_body(label="object"), [_variant("cube"), _variant("spheres")], initial=1)
        scene.replicate(env, 2)
        model = scene.finalize(device="cpu")

        _select(model, [0, 0], bodies=[1, 2])
        np.testing.assert_array_equal(model.shape_type.numpy()[[2, 4]], [newton.GeoType.BOX] * 2)
        self.assertEqual(model.body_variant_labels(1), ["cube", "spheres"])
        self.assertEqual(model.body_variant_labels(0), ["spheres", "cube"])
        with self.assertRaises(IndexError):
            model.body_variant_labels(-1)

    def test_add_body_variants_validation(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        two_bodies = newton.ModelBuilder()
        two_bodies.add_body()
        two_bodies.add_body()
        with self.assertRaisesRegex(ValueError, "exactly one body"):
            builder.add_body_variants(body, [two_bodies])
        static = _variant("cube")
        static.add_shape_box(-1, hx=0.1, hy=0.1, hz=0.1)
        with self.assertRaisesRegex(ValueError, "not attached"):
            builder.add_body_variants(body, [static])
        hydroelastic = newton.ModelBuilder()
        hydroelastic.add_shape_sphere(
            hydroelastic.add_body(),
            radius=0.1,
            cfg=newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, sdf_max_resolution=8),
        )
        with self.assertRaisesRegex(ValueError, "hydroelastic"):
            builder.add_body_variants(body, [hydroelastic])
        with self.assertRaises(IndexError):
            builder.add_body_variants(body, [_variant("cube")], initial=1)
        builder.add_body_variants(body, [_variant("cube")])
        with self.assertRaisesRegex(ValueError, "already has variants"):
            builder.add_body_variants(body, [_variant("cube")])
        grouped = _variant("cube")
        grouped.shape_collision_group[0] = 2
        with self.assertRaisesRegex(ValueError, "collision groups"):
            builder.add_body_variants(builder.add_body(), [_variant("cube"), grouped])
        # A row keeps its friction mode, so its colliders, including particle-only ones, must share it.
        for flags in (newton.ShapeFlags.COLLIDE_SHAPES, newton.ShapeFlags.COLLIDE_PARTICLES):
            cube, frictionless = _variant("cube"), _variant("cube", friction_mode=newton.ShapeFrictionMode.NONE)
            cube.shape_flags[0] = frictionless.shape_flags[0] = int(flags)
            with self.assertRaisesRegex(ValueError, "friction modes"):
                builder.add_body_variants(builder.add_body(), [cube, frictionless])
        # A visual shape has no say: the row takes the mode of the particle-only collider it can hold.
        cube.shape_flags[0] = int(newton.ShapeFlags.VISIBLE)
        mixed = newton.ModelBuilder()
        mixed.add_body_variants(mixed.add_body(), [cube, frictionless])
        self.assertEqual(mixed.shape_material_friction_mode, [newton.ShapeFrictionMode.NONE])
        retyped = _variant("cube")
        retyped.custom_attributes["test:tag"] = replace(retyped.custom_attributes["test:tag"], dtype=wp.float32)
        with self.assertRaisesRegex(ValueError, "declared differently"):
            builder.add_body_variants(builder.add_body(), [_variant("cube"), retyped])
        stateful = _variant("cube")
        stateful.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="heat",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                assignment=newton.Model.AttributeAssignment.STATE,
                dtype=wp.float32,
                values={0: 1.0},
            )
        )
        with self.assertRaisesRegex(ValueError, "STATE"):
            builder.add_body_variants(builder.add_body(), [stateful])
        worlds = newton.ModelBuilder()
        worlds.begin_world()
        first = worlds.add_body()
        worlds.end_world()
        worlds.begin_world()
        worlds.add_shape_sphere(worlds.add_body(), radius=0.1)
        worlds.end_world()
        with self.assertRaisesRegex(ValueError, "later worlds"):
            worlds.add_body_variants(first, [_variant("cube")])
        # Finalize validates every variant's shapes, not only the initial one.
        invalid = newton.ModelBuilder()
        invalid.add_body_variants(invalid.add_body(), [_variant("cube"), _variant("cube", mu=float("nan"))])
        with self.assertRaisesRegex(ValueError, "expected a finite value"):
            invalid.finalize(device="cpu")
        self.assertEqual(invalid.shape_count, 1)
        # A variant row keeps its friction mode, so the deprecated per-shape condim cannot set it.
        legacy, env = _variant("cube"), newton.ModelBuilder()
        for mujoco_builder in (legacy, env):
            newton.solvers.SolverMuJoCo.register_custom_attributes(mujoco_builder)
        legacy.custom_attributes["mujoco:condim"].values = {0: 6}
        env.add_body_variants(env.add_body(), [legacy])
        with self.assertRaisesRegex(ValueError, "body variant shapes"):
            env.finalize(device="cpu")
        # The rows were checked before any was appended.
        self.assertEqual(builder.shape_count, 1)
        with self.assertRaises(NotImplementedError):
            builder.collapse_fixed_joints()

    def test_rows_empty_at_construction(self):
        """Rows that start empty still count for world starts and broad-phase pair capacity."""
        one = newton.ModelBuilder()
        one.add_shape_sphere(one.add_body(), radius=0.05)
        two = newton.ModelBuilder()
        body = two.add_body()
        for x in (-0.1, 0.1):
            two.add_shape_sphere(body, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()), radius=0.05)
        builder = newton.ModelBuilder()
        builder.add_body_variants(
            builder.add_body(xform=wp.transform((0.0, 0.0, 0.04), wp.quat_identity())), [one, two]
        )
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.shape_world_start.numpy(), [3, 3, 3])

        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()
        _select(model, [1])
        pipeline.collide(model.state(), contacts)
        count = contacts.rigid_contact_count.numpy()[0]
        self.assertEqual(
            set(contacts.rigid_contact_shape0.numpy()[:count]) | set(contacts.rigid_contact_shape1.numpy()[:count]),
            {0, 1, 2},
        )

    def test_rows_hidden_at_construction(self):
        """Rows that start without a collider or transparent collide and occlude once they hold a shape that does."""

        def variant(kind: str, opacity: float = 1.0, **config) -> newton.ModelBuilder:
            builder = newton.ModelBuilder()
            body = builder.add_body()
            cfg = newton.ModelBuilder.ShapeConfig(**config)
            if kind == "box":
                builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=cfg)
            else:
                builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.25), cfg=cfg)
            builder.shape_opacity[-1] = opacity
            return builder

        def scene(variants: list[newton.ModelBuilder], world_count: int) -> newton.Model:
            env = newton.ModelBuilder()
            env.add_body_variants(env.add_body(xform=wp.transform((0.0, 0.0, 0.24), wp.quat_identity())), variants)
            builder = newton.ModelBuilder()
            builder.replicate(env, world_count)
            builder.add_ground_plane()
            return builder.finalize(device="cpu")

        # The world's only collider row is empty until the mesh is selected.
        model = scene([variant("box", has_shape_collision=False), variant("mesh")], 1)
        for mode in ("nxn", "sap", "tree"):
            with self.subTest(broad_phase=mode):
                _select(model, [0])
                pipeline = newton.CollisionPipeline(model, broad_phase=mode)
                contacts = pipeline.contacts()
                _select(model, [1])
                pipeline.collide(model.state(), contacts)
                self.assertGreater(contacts.rigid_contact_count.numpy()[0], 0)

        # A transparent box first holds the row of an opaque mesh; rays hit only the mesh.
        model = scene([variant("box", opacity=0.0), variant("mesh")], 2)
        _select(model, [1, 0])
        model.bvh_refit_shapes(model.state())
        shape_id = wp.zeros(2, dtype=wp.int32, device="cpu")
        newton.intersect_ray(
            model,
            ray_origins=wp.array([(-2.0, 0.0, 0.24)] * 2, dtype=wp.vec3, device="cpu"),
            ray_directions=wp.array([(1.0, 0.0, 0.0)] * 2, dtype=wp.vec3, device="cpu"),
            ray_worlds=wp.array([0, 1], dtype=wp.int32, device="cpu"),
            out_shape_id=shape_id,
        )
        np.testing.assert_array_equal(shape_id.numpy(), [0, -1])

    def test_pipeline_covers_variant_mesh_properties(self):
        """A row that starts as a box can take a surface-velocity mesh later."""
        conveyor = newton.ModelBuilder()
        mesh = newton.Mesh.create_box(0.25)
        mesh.enable_surface_velocity = True
        conveyor.add_shape_mesh(conveyor.add_body(), mesh=mesh)
        builder = newton.ModelBuilder()
        builder.add_body_variants(builder.add_body(), [_variant("cube"), conveyor])
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model)
        self.assertIsNotNone(pipeline.contacts().rigid_contact_surface_velocity)

    def test_variant_options_match_expanded_pairs(self):
        """The per-set variant options give what every (row, variant shape) pair spelled out gives."""
        model = _two_set_scene(world_count=5).finalize(device="cpu")
        options = _variant_options(model)
        row_shapes, variant_shapes = _expanded_variant_pairs(model)
        shape_count, variant_count = model.shape_count, model._variant_shape_count

        row_mask = np.zeros(shape_count, dtype=bool)
        row_mask[row_shapes] = True
        np.testing.assert_array_equal(options.row_mask, row_mask)
        rng = np.random.default_rng(0)
        for _ in range(16):
            variant_mask = rng.random(variant_count) < 0.4
            expected = np.zeros(shape_count, dtype=bool)
            expected[row_shapes[variant_mask[variant_shapes]]] = True
            np.testing.assert_array_equal(options.any(variant_mask), expected)
            shape_mask = rng.random(shape_count) < 0.2
            expected = np.zeros(variant_count, dtype=bool)
            expected[variant_shapes[shape_mask[row_shapes]]] = True
            np.testing.assert_array_equal(options.reachable(shape_mask), expected)
        bits = np.zeros(shape_count, dtype=np.int64)
        option_bits = np.where(
            options.variant_collides[variant_shapes],
            np.left_shift(1, options.variant_types[variant_shapes].astype(np.int64)),
            0,
        )
        np.bitwise_or.at(bits, row_shapes, option_bits)
        rows, row_bits = options.type_bits()
        np.testing.assert_array_equal(rows, np.flatnonzero(row_mask))
        np.testing.assert_array_equal(row_bits, bits[rows])
        self.assertGreaterEqual(len(np.unique(row_bits)), 3)

    def test_variant_options_memory_is_per_set(self):
        """Building the variant options allocates far less than one entry per (body, variant shape) pair."""
        env = newton.ModelBuilder()
        body = env.add_body(label="object")
        kinds = ("cube", "spheres", "mesh")
        env.add_body_variants(body, [_variant(kinds[k % 3]) for k in range(96)])
        scene = newton.ModelBuilder()
        scene.replicate(env, 256)
        model = scene.finalize(device="cpu")
        _variant_options(model)
        tracemalloc.start()
        try:
            options = _variant_options(model)
            options.type_bits()
            options.reachable(np.ones(model.shape_count, dtype=bool))
            options.any(np.ones(model._variant_shape_count, dtype=bool))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        pair_count = model.body_count * model._variant_shape_count
        self.assertLess(peak, pair_count * np.dtype(np.int64).itemsize // 4)

    def test_viewer_renders_selected_variant(self):
        model = _scene(2).finalize(device="cpu")
        viewer = newton.viewer.ViewerNull()
        viewer.set_model(model)

        def rendered_shapes():
            return sorted(int(s) for batch in viewer._shape_instances.values() for s in batch.model_shapes)

        # World 0 then world 1, each with two rows holding the cube and nothing, then the ground plane.
        self.assertEqual(rendered_shapes(), [0, 2, 4])
        viewer.notify_model_changed(_select(model, [1], bodies=[1]))
        self.assertEqual(rendered_shapes(), [0, 2, 3, 4])

    @requires("viser")
    def test_viser_follows_selection(self):
        """Batches that lose all their rows stay valid in ViewerViser."""
        model = _scene(2).finalize(device="cpu")
        viewer = newton.viewer.ViewerViser(port=0, verbose=False)
        self.addCleanup(viewer.close)
        viewer.set_model(model)
        # The sphere batch is created last and then emptied again.
        for variants, shapes in (([1, 1], [0, 1, 2, 3, 4]), ([0, 0], [0, 2, 4])):
            viewer.notify_model_changed(_select(model, variants))
            viewer.begin_frame(0.0)
            viewer.log_state(model.state())
            viewer.end_frame()
            rendered = sorted(int(s) for batch in viewer._shape_instances.values() for s in batch.model_shapes)
            self.assertEqual(rendered, shapes)

    def test_picking_skips_empty_rows(self):
        """An empty row keeps its last geometry, but viewer picking does not hit it."""
        from newton._src.viewer.picking import Picking  # noqa: PLC0415

        two = newton.ModelBuilder()
        body = two.add_body(label="two")
        two.add_shape_sphere(body, radius=0.1)
        two.add_shape_sphere(body, xform=wp.transform((2.0, 0.0, 0.0), wp.quat_identity()), radius=0.3)
        builder = newton.ModelBuilder()
        builder.add_body_variants(builder.add_body(), [two, _variant("cube")])
        model = builder.finalize(device="cpu")
        state = model.state()

        def picks_offset_sphere() -> bool:
            picking = Picking(model)
            picking.pick(state, wp.vec3f(2.0, 0.0, 5.0), wp.vec3f(0.0, 0.0, -1.0))
            return bool(picking.is_picking())

        self.assertTrue(picks_offset_sphere())
        _select(model, [1])
        self.assertFalse(picks_offset_sphere())


def test_contacts_follow_selection(test, device):
    """Only the selected variant collides, in every broad phase mode, including type changes after construction."""
    # The cube's bottom face penetrates the ground; the spheres hover above it.
    model = _scene(2, kinds=("cube", "spheres", "mesh"), height=0.24).finalize(device=device)
    for mode in ("explicit", "nxn", "sap", "tree"):
        with test.subTest(broad_phase=mode):
            _select(model, [0, 0])
            pipeline = newton.CollisionPipeline(model, broad_phase=mode)
            contacts = pipeline.contacts()
            # Two rows per world, then the ground plane (shape 4). World 0 switches to the mesh,
            # whose narrow-phase stages exist although no body held a mesh at construction.
            for variants, shapes in (([2, 1], {0, 4}), ([1, 0], {2, 4})):
                _select(model, variants)
                pipeline.collide(model.state(), contacts)
                count = contacts.rigid_contact_count.numpy()[0]
                touching = contacts.rigid_contact_shape0.numpy()[:count].tolist()
                touching += contacts.rigid_contact_shape1.numpy()[:count].tolist()
                test.assertEqual(set(touching), shapes)


def test_rows_keep_their_role(test, device):
    """A row holds shapes of one role, so a site in one variant never takes a collider's row in another."""
    with_site = newton.ModelBuilder()
    body = with_site.add_body(label="with_site")
    with_site.add_site(body, label="site")
    with_site.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    two_boxes = newton.ModelBuilder()
    body = two_boxes.add_body(label="two_boxes")
    for x in (-0.15, 0.15):
        two_boxes.add_shape_box(body, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()), hx=0.1, hy=0.1, hz=0.1)
    env = newton.ModelBuilder()
    body = env.add_body(xform=wp.transform((0.0, 0.0, 0.15), wp.quat_identity()), label="object")
    env.add_body_variants(body, [with_site, two_boxes])
    scene = newton.ModelBuilder()
    scene.replicate(env, 2)
    scene.add_ground_plane()
    model = scene.finalize(device=device)
    test.assertEqual(
        model.shape_label[:3], ["object/variant_collider_0", "object/variant_collider_1", "object/variant_site_0"]
    )

    # MuJoCo compiles its geoms while world 1's second collider row is still empty.
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False)
    test.assertTrue(np.all(solver.newton_shape_to_mjc_geom.numpy()[[0, 1, 3, 4]] >= 0))
    solver.notify_model_changed(_select(model, [0, 1]))
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    for _ in range(100):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 100.0)
        state_0, state_1 = state_1, state_0
    count = contacts.rigid_contact_count.numpy()[0]
    touching = set(contacts.rigid_contact_shape0.numpy()[:count]) | set(contacts.rigid_contact_shape1.numpy()[:count])
    test.assertEqual(touching, {0, 3, 4, 6})
    # Both bodies rest upright on their boxes.
    body_q = state_0.body_q.numpy()
    np.testing.assert_allclose(body_q[:, 2], [0.1, 0.1], atol=0.01)
    np.testing.assert_allclose(np.abs(body_q[:, 6]), [1.0, 1.0], atol=1e-3)


def test_mujoco_rest_height_follows_selection(test, device):
    """Settle on the selected geometry and transport retained contacts after a variant switch."""
    model = _scene(2, initial=1, height=0.5, box_ground=True).finalize(device=device)
    # Only the support is a box when MuJoCo and the collision pipeline choose their layouts.
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver.notify_model_changed(_select(model, [0, 1]))
    state_0, state_1, control = model.state(), model.state(), model.control()
    for _ in range(150):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 100.0)
        state_0, state_1 = state_1, state_0
    heights = state_0.body_q.numpy()[:, 2]
    # Cube half-extent 0.25; the lower sphere's bottom sits 0.1 below the body origin.
    np.testing.assert_allclose(heights, [0.25, 0.1], atol=0.02)

    # state_1 holds the last detection pose. The cube's contacts must slide
    # the full distance with its bottom face even without another collision pass.
    def cube_contact_x():
        data = solver.mjw_data
        count = int(data.nacon.numpy()[0])
        cube = data.contact.worldid.numpy()[:count] == 0
        test.assertTrue(cube.any())
        return np.sort(data.contact.pos.numpy()[:count, 0][cube])

    before = cube_contact_x()
    pose = state_1.body_q.numpy()
    pose[0, 0] += 0.1
    state_1.body_q.assign(pose)
    solver._convert_contacts_to_mjwarp(model, state_1, contacts)
    np.testing.assert_allclose(cube_contact_x(), before + 0.1, atol=1.0e-5)

    with test.assertRaises(NotImplementedError):
        newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=True)


def test_selection_replays_from_cuda_graph(test, device):
    """A selection and the solver notifications it needs record into a CUDA graph and replay."""
    scene = _scene(2, height=0.5)
    scene.add_particle(pos=wp.vec3(0.0, 0.0, 2.0), vel=wp.vec3(0.0), mass=0.1, radius=0.01)
    scene.color()
    model = scene.finalize(device=device)
    mujoco = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False)
    vbd = newton.solvers.SolverVBD(
        model, rigid_soft_enable_dat=True, collision_pipeline=newton.CollisionPipeline(model)
    )
    cube_radius = vbd._rigid_dat_body_bounding_radius.numpy()[0]

    variants = wp.zeros(2, dtype=wp.int32, device=device)
    with wp.ScopedCapture(device=device) as capture:
        flags = model.select_body_variants(variants)
        mujoco.notify_model_changed(flags)
        vbd.notify_model_changed(flags)
    for choice in ([1, 0], [0, 1]):
        variants.assign(choice)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(model.body_variant.numpy(), choice)
        expected = [newton.GeoType.SPHERE if c else newton.GeoType.BOX for c in choice]
        np.testing.assert_array_equal(model.shape_type.numpy()[[0, 2]], expected)
        np.testing.assert_allclose(mujoco.mjw_model.body_mass.numpy()[:, 1], model.body_mass.numpy(), rtol=1e-6)
        # The spheres reach less far from the center of mass than the cube's corners.
        radius = vbd._rigid_dat_body_bounding_radius.numpy()
        test.assertEqual([r < cube_radius for r in radius], [bool(c) for c in choice])


def test_steel_torsion_covers_variants(test, device):
    """SolverSteel checks the torsion radius of every variant shape and follows the selected shape types."""
    steel = newton.solvers.SolverSteel

    def variant(kind, radius, friction_mode):
        builder = newton.ModelBuilder()
        steel.register_custom_attributes(builder)
        body = builder.add_body(label=kind)
        cfg = newton.ModelBuilder.ShapeConfig(friction_mode=friction_mode)
        attributes = {"steel:min_torsional_patch_radius": radius}
        if kind == "mesh":
            builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.25), cfg=cfg, custom_attributes=attributes)
        else:
            builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, cfg=cfg, custom_attributes=attributes)
        return builder

    def model(mesh_radius, cube_radius, initial, friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL):
        env = newton.ModelBuilder()
        steel.register_custom_attributes(env)
        body = env.add_body(label="object")
        variants = [variant("mesh", mesh_radius, friction_mode), variant("cube", cube_radius, friction_mode)]
        env.add_body_variants(body, variants, initial=initial)
        return env.finalize(device=device)

    options = {"contact_warmstart": False, "contact_torsion_device": True}
    # A torsion radius needs a torsional friction mode, even on a variant that is not selected at construction.
    with test.assertRaisesRegex(ValueError, r"SLIDING_TORSIONAL_ROLLING on shapes \[0\]"):
        steel(model(0.0, 0.01, initial=0, friction_mode=newton.ShapeFrictionMode.SLIDING), **options)
    # Torsion does not support meshes, even ones that are not selected at construction.
    with test.assertRaisesRegex(ValueError, r"geometry of shapes \[0\]"):
        steel(model(0.01, 0.0, initial=1), **options)
    # A cube with a torsion radius enables torsion while the mesh is selected. The object is a free body, so its
    # free-body spin row covers the mesh without a radius and the radius warning does not apply.
    variants = model(0.0, 0.01, initial=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        solver = steel(variants, **options)
    test.assertTrue(solver._free_rigid_angular_rows)
    test.assertEqual(solver._device_torsion.supported.numpy().tolist(), [0])
    solver.notify_model_changed(_select(variants, [1]))
    test.assertEqual(solver._device_torsion.supported.numpy().tolist(), [1])


devices = get_test_devices()
add_function_test(TestBodyVariants, "test_contacts_follow_selection", test_contacts_follow_selection, devices=devices)
add_function_test(
    TestBodyVariants,
    "test_rows_keep_their_role",
    test_rows_keep_their_role,
    devices=devices,
    requires=MUJOCO_MODULES,
)
add_function_test(
    TestBodyVariants,
    "test_selection_replays_from_cuda_graph",
    test_selection_replays_from_cuda_graph,
    devices=get_cuda_test_devices(),
    requires=MUJOCO_MODULES,
)
add_function_test(
    TestBodyVariants,
    "test_mujoco_rest_height_follows_selection",
    test_mujoco_rest_height_follows_selection,
    devices=devices,
    requires=MUJOCO_MODULES,
)
add_function_test(
    TestBodyVariants,
    "test_steel_torsion_covers_variants",
    test_steel_torsion_covers_variants,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
