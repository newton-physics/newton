# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import ast
import hashlib
import inspect
import math
import os
import tempfile
import textwrap
import types
import unittest
import warnings
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton.utils
from newton import ModelBuilder, NewtonDeprecationWarning
from newton._src.geometry.utils import transform_points
from newton._src.sim.builder import _ARRAY_BACKED_ATTRIBUTE_DTYPES, _ARRAY_BACKED_ATTRIBUTES_BY_FREQUENCY
from newton._src.solvers.coupled.model_view import ModelView
from newton._src.solvers.mujoco.equality import _add_equality_constraint
from newton._src.viewer.viewer_file import depointer_as_key, pointer_as_key, transfer_to_model
from newton.tests.unittest_utils import assert_np_equal, patch_sys_module, requires


def _eq_set_value(builder, name, idx, value):
    """Inject ``value`` at ``idx`` into the equality-constraint custom-attr table (padding with None)."""
    attr = builder.custom_attributes[f"mujoco:{name}"]
    if attr.values is None:
        attr.values = []
    while len(attr.values) <= idx:
        attr.values.append(None)
    attr.values[idx] = value


class TestModelAttributeSpecs(unittest.TestCase):
    def test_collision_edge_aliases_preserve_reads_and_writes(self):
        """Warn on legacy edge-cache access while preserving array identity and writes."""
        builder = ModelBuilder()
        builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1))
        model = builder.finalize(device="cpu")
        for name in ("mesh_edge_indices", "mesh_edge_centers", "mesh_edge_halves", "shape_edge_range"):
            with self.subTest(attribute=name):
                with self.assertWarnsRegex(NewtonDeprecationWarning, rf"Model\.{name}.*Newton 1\.8") as warning:
                    original = getattr(model, name)
                self.assertEqual(warning.filename, __file__)
                self.assertIs(original, getattr(model, f"_{name}"))
                replacement = wp.clone(original)
                with self.assertWarnsRegex(NewtonDeprecationWarning, rf"Model\.{name}"):
                    setattr(model, name, replacement)
                self.assertIs(getattr(model, f"_{name}"), replacement)
                with self.assertWarnsRegex(NewtonDeprecationWarning, rf"Model\.{name}"):
                    getattr(model, name).zero_()
                np.testing.assert_array_equal(getattr(model, f"_{name}").numpy(), 0)
                with self.assertWarnsRegex(NewtonDeprecationWarning, rf"Model\.{name}"):
                    setattr(model, name, None)
                self.assertIsNone(getattr(model, f"_{name}"))

    def test_collision_edge_aliases_follow_model_view_overrides(self):
        """Resolve legacy edge-cache aliases through view-local canonical storage."""
        builder = ModelBuilder()
        builder.add_shape_mesh(body=-1, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1))
        model = builder.finalize(device="cpu")
        view = ModelView(model, "test")
        for name in ("mesh_edge_indices", "mesh_edge_centers", "mesh_edge_halves", "shape_edge_range"):
            with self.subTest(attribute=name):
                private_name = f"_{name}"
                original = getattr(model, private_name)
                replacement = wp.clone(original)
                with self.assertWarnsRegex(NewtonDeprecationWarning, rf"Model\.{name}") as warning:
                    setattr(view, name, replacement)
                self.assertEqual(warning.filename, __file__)
                self.assertIs(getattr(view, private_name), replacement)
                with self.assertWarnsRegex(NewtonDeprecationWarning, rf"Model\.{name}") as warning:
                    self.assertIs(getattr(view, name), replacement)
                self.assertEqual(warning.filename, __file__)
                self.assertIs(getattr(model, private_name), original)
                self.assertNotIn(name, dict(model._iter_attribute_specs()))
                self.assertIn(private_name, dict(model._iter_attribute_specs()))
                self.assertEqual(model.get_attribute_frequency(name), model.get_attribute_frequency(private_name))

    def test_collision_edge_internal_access_does_not_warn(self):
        """Finalize and collide with packed edges without triggering legacy aliases."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", NewtonDeprecationWarning)
            builder = ModelBuilder()
            builder.add_ground_plane()
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))
            builder.add_shape_mesh(body=body, mesh=newton.Mesh.create_box(0.1, 0.1, 0.1))
            model = builder.finalize(device="cpu")
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            pipeline.collide(model.state(), contacts)
            self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

    def test_attribute_namespace_deprecated_alias_api(self):
        """Retain deprecated namespace aliases through their compatibility window."""
        namespace = newton.Model.AttributeNamespace("test")
        target = wp.array([1.0], dtype=wp.float32, device="cpu")

        with self.assertWarnsRegex(DeprecationWarning, r"AttributeNamespace\.add_deprecated_alias"):
            namespace.add_deprecated_alias("legacy", lambda: target, "Use 'canonical' instead.")

        with self.assertWarnsRegex(DeprecationWarning, "Use 'canonical' instead"):
            self.assertIs(namespace.legacy, target)

        with self.assertWarnsRegex(DeprecationWarning, "Use 'canonical' instead"):
            namespace.legacy = [2.0]
        np.testing.assert_array_equal(target.numpy(), [2.0])

    def test_attribute_frequencies_have_count_metadata(self):
        """Resolve every indexed frequency through its declared count attribute."""
        model = newton.ModelBuilder().finalize(device="cpu")
        frequency = newton.Model.AttributeFrequency
        self.assertEqual(len(frequency.__members__), len(frequency), "Attribute frequencies must have distinct values.")
        expected_count_frequencies = set(frequency).difference({frequency.ONCE})
        actual_count_frequencies = set(model._ATTRIBUTE_FREQUENCY_COUNT_ATTRS)
        self.assertEqual(
            actual_count_frequencies,
            expected_count_frequencies,
            "Keep Model.AttributeFrequency and Model._ATTRIBUTE_FREQUENCY_COUNT_ATTRS in sync. "
            "Add a count-attribute mapping for each new frequency and remove mappings for deleted frequencies.",
        )

        newton.CollisionPipeline(model, rigid_contact_max=5, soft_contact_max=3)
        for attribute_frequency, count_attribute in model._ATTRIBUTE_FREQUENCY_COUNT_ATTRS.items():
            with self.subTest(frequency=attribute_frequency):
                self.assertTrue(
                    hasattr(model, count_attribute),
                    f"Model.AttributeFrequency.{attribute_frequency.name} maps to missing attribute "
                    f"Model.{count_attribute}. Add the count attribute or correct "
                    "Model._ATTRIBUTE_FREQUENCY_COUNT_ATTRS.",
                )
                # WORLD arrays end with an entry for global world -1.
                global_entry = int(attribute_frequency == frequency.WORLD)
                self.assertEqual(
                    model._attribute_frequency_count(attribute_frequency),
                    getattr(model, count_attribute) + global_entry,
                    f"Model._attribute_frequency_count() must resolve Model.AttributeFrequency."
                    f"{attribute_frequency.name} through Model.{count_attribute}.",
                )

    def test_attribute_notify_flags(self):
        """Report the notify flags of built-in, solver-registered, and user custom model attributes."""
        flags = newton.ModelFlags
        assignment = newton.Model.AttributeAssignment
        builder = ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        for name, attribute_assignment, notify_flags in (
            ("stiffness", assignment.MODEL, flags.SHAPE_PROPERTIES),
            ("label_id", assignment.MODEL, None),
            ("heat", assignment.STATE, None),
        ):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    dtype=wp.float32,
                    frequency=newton.Model.AttributeFrequency.SHAPE,
                    assignment=attribute_assignment,
                    namespace="user",
                    notify_flags=notify_flags,
                )
            )
        # A redeclaration must declare the same flags.
        with self.assertRaisesRegex(ValueError, "incompatible spec"):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="stiffness",
                    dtype=wp.float32,
                    frequency=newton.Model.AttributeFrequency.SHAPE,
                    namespace="user",
                    notify_flags=flags.NONE,
                )
            )
        # Only model attributes declare notify flags.
        with self.assertRaisesRegex(ValueError, "only model-assigned"):
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name="velocity",
                    dtype=wp.float32,
                    frequency=newton.Model.AttributeFrequency.SHAPE,
                    assignment=assignment.STATE,
                    namespace="user",
                    notify_flags=flags.NONE,
                )
            )
        builder.add_shape_sphere(builder.add_body(), radius=0.1)
        model = builder.finalize(device="cpu")

        for name, expected in (
            ("shape_material_mu", flags.SHAPE_PROPERTIES),
            ("joint_armature", flags.JOINT_DOF_INERTIAL_PROPERTIES),
            ("gravity", flags.MODEL_PROPERTIES),
            ("body_q", flags.BODY_PROPERTIES | flags.JOINT_REFERENCE_POSE_PROPERTIES),
            ("mujoco:solref", flags.SHAPE_PROPERTIES),
            ("mujoco:gravcomp", flags.BODY_INERTIAL_PROPERTIES),
            ("mujoco:eq_solref", flags.CONSTRAINT_PROPERTIES),
            ("user:stiffness", flags.SHAPE_PROPERTIES),
            # Read at every step: no flag needed.
            ("joint_target_q", flags.NONE),
            # Read only at construction: no flag refreshes them.
            ("shape_type", None),
            ("shape_material_friction_mode", None),
            ("user:label_id", None),
        ):
            with self.subTest(attribute=name):
                result = model.get_attribute_notify_flags(name)
                self.assertEqual(result, expected)
                if expected is not None:
                    self.assertIs(type(result), type(expected))
        # A deprecated alias reports its target's flags without warning.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(
                model.get_attribute_notify_flags("mujoco:dof_passive_stiffness"), flags.JOINT_DOF_FORCE_PROPERTIES
            )
        # State, control, and contacts attributes are not covered.
        for name in ("user:missing", "user:heat", "body_qdd", "rigid_contact_normal"):
            with self.subTest(missing=name):
                with self.assertRaises(KeyError):
                    model.get_attribute_notify_flags(name)

        # Built-in flags name model attributes.
        blank = newton.Model(device="cpu")
        specs = newton.Model._CORE_ATTRIBUTE_SPECS
        self.assertEqual(
            [name for name, spec in specs.items() if spec.notify_flags is not None and not hasattr(blank, name)], []
        )

    def test_redeclaration_without_notify_flags_keeps_declared_flags(self):
        """Accept a solver attribute redeclared without flags, in either order, and keep the solver's flags."""
        flags = newton.ModelFlags

        def plain_gravcomp():
            return ModelBuilder.CustomAttribute(
                name="gravcomp",
                namespace="mujoco",
                frequency=newton.Model.AttributeFrequency.BODY,
                assignment=newton.Model.AttributeAssignment.MODEL,
                dtype=wp.float32,
            )

        def finalized_flags(builder):
            builder.add_body()
            return builder.finalize(device="cpu").get_attribute_notify_flags("mujoco:gravcomp")

        for plain_first in (True, False):
            with self.subTest(plain_first=plain_first):
                builder = ModelBuilder()
                if plain_first:
                    builder.add_custom_attribute(plain_gravcomp())
                newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
                if not plain_first:
                    builder.add_custom_attribute(plain_gravcomp())
                self.assertEqual(finalized_flags(builder), flags.BODY_INERTIAL_PROPERTIES)

        # Replicating an asset that declares the attribute without flags.
        for plain_scene in (True, False):
            with self.subTest(plain_scene=plain_scene):
                plain, registered = ModelBuilder(), ModelBuilder()
                plain.add_custom_attribute(plain_gravcomp())
                plain.add_body()
                newton.solvers.SolverMuJoCo.register_custom_attributes(registered)
                scene, asset = (plain, registered) if plain_scene else (registered, plain)
                scene.replicate(asset, 2)
                self.assertEqual(finalized_flags(scene), flags.BODY_INERTIAL_PROPERTIES)

        # Two different declared flags still conflict.
        builder = ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        conflicting = plain_gravcomp()
        conflicting.notify_flags = flags.SHAPE_PROPERTIES
        with self.assertRaisesRegex(ValueError, "incompatible spec"):
            builder.add_custom_attribute(conflicting)

    def test_core_attribute_specs_cover_entity_indexed_storage(self):
        """Require metadata for entity-indexed storage, excluding lazy implementation details."""
        model = newton.Model(device="cpu")

        prefixes = tuple(
            count_attribute.removesuffix("count") for count_attribute in model._ATTRIBUTE_FREQUENCY_COUNT_ATTRS.values()
        )
        private_prefixes = tuple(f"_{prefix}" for prefix in prefixes)
        indexed_container_types = (wp.array, np.ndarray, list, dict, set, tuple)
        indexed_attributes = {
            name
            for name, value in model.__dict__.items()
            if name.startswith(prefixes + private_prefixes) and isinstance(value, indexed_container_types)
        }

        # Most Warp arrays are None until finalization, so runtime inspection alone cannot find them.
        init_source = textwrap.dedent(inspect.getsource(newton.Model.__init__))
        init_node = ast.parse(init_source).body[0]
        for node in ast.walk(init_node):
            if not (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id == "self"
            ):
                continue
            name = node.target.attr
            annotation = ast.unparse(node.annotation)
            is_indexed_container = any(
                container in annotation for container in ("wp.array", "np.ndarray", "list[", "dict[", "set[", "tuple[")
            )
            if name.startswith(prefixes + private_prefixes) and is_indexed_container:
                indexed_attributes.add(name)

        excluded_attributes = {
            "_shape_contact_pairs",  # Covered by the public shape_contact_pairs specification.
            "_shape_contact_pair_counts",  # Summary cache, not entity-indexed storage.
        }
        missing = sorted(indexed_attributes.difference(model.attribute_specs, excluded_attributes))
        self.assertEqual(
            missing,
            [],
            "Model attributes are missing AttributeSpec metadata. Add each listed attribute to "
            "Model._CORE_ATTRIBUTE_SPECS with the correct frequency, references, row width, and compaction policy.",
        )

        # The shared registry also describes built-in State and Control storage.
        frequency = newton.Model.AttributeFrequency
        for name, expected_frequency in (
            ("particle_q", frequency.PARTICLE),
            ("particle_qd", frequency.PARTICLE),
            ("particle_f", frequency.PARTICLE),
            ("body_f", frequency.BODY),
            ("joint_f", frequency.JOINT_DOF),
        ):
            with self.subTest(attribute=name):
                self.assertEqual(model.get_attribute_frequency(name), expected_frequency)

    def test_finalize_converts_array_backed_attributes(self):
        """Finalize array-backed attributes to their dtypes, with gradients only for differentiable ones."""
        builder = ModelBuilder()
        builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=2,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1,
            add_springs=True,
        )
        builder.add_soft_grid(
            pos=wp.vec3(1.0, 0.0, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=1,
            dim_y=1,
            dim_z=1,
            cell_x=0.1,
            cell_y=0.1,
            cell_z=0.1,
            density=100.0,
            k_mu=1.0e3,
            k_lambda=1.0e3,
            k_damp=0.0,
        )
        body = builder.add_link()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_revolute(-1, body, axis=(0.0, 1.0, 0.0))
        builder.add_articulation([joint])
        builder.add_rod_material()
        model = builder.finalize(device="cpu", requires_grad=True)

        conversions = {
            name: (dtype, differentiable)
            for entries in _ARRAY_BACKED_ATTRIBUTES_BY_FREQUENCY.values()
            for name, dtype, differentiable in entries
        }
        self.assertEqual(set(conversions), set(_ARRAY_BACKED_ATTRIBUTE_DTYPES))
        for name, (dtype, differentiable) in conversions.items():
            with self.subTest(attribute=name):
                array = getattr(model, name)
                self.assertIsNotNone(array)
                self.assertEqual(array.dtype, dtype)
                self.assertEqual(array.requires_grad, differentiable)
        # Display colors opt out of gradients.
        for name in ("shape_color", "tri_opacity"):
            self.assertFalse(getattr(model, name).requires_grad)
        self.assertTrue(model.body_q.requires_grad)
        self.assertFalse(model.joint_parent.requires_grad)


class TestMergeNegativeCollisionGroups(unittest.TestCase):
    @staticmethod
    def _negative_group_source(groups=(-1, -2, 1, 0), compiled=(True, True, True, True)) -> ModelBuilder:
        """Build one sphere per group, marking ``compiled`` shapes as compiled by ``add_mjcf``."""
        source = ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(source)
        for group, is_compiled in zip(groups, compiled, strict=True):
            source.add_shape_sphere(
                source.add_body(),
                radius=0.1,
                cfg=ModelBuilder.ShapeConfig(collision_group=group),
                custom_attributes={"mujoco:compiled_collision_group": group} if is_compiled else None,
            )
        return source

    def test_add_builder_keeps_negative_collision_groups_distinct(self):
        """Renumber negative groups of copies merged into one world so they stay distinct."""
        source = self._negative_group_source()

        builder = ModelBuilder()
        builder.add_shape_sphere(builder.add_body(), radius=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-1))
        builder.add_builder(source)
        builder.add_builder(source)
        self.assertEqual(builder.shape_collision_group, [-1, -3, -2, 1, 0, -4, -5, 1, 0])

        # Copies in one world get the same groups as repeated add_builder calls.
        replicated = ModelBuilder()
        replicated.add_shape_sphere(replicated.add_body(), radius=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-1))
        replicated.replicate(source, 2, separate_worlds=False)
        self.assertEqual(replicated.shape_collision_group, builder.shape_collision_group)

    def test_add_world_keeps_negative_collision_groups_per_world(self):
        """Keep negative groups of copies in separate worlds unless global shapes use them."""
        source = self._negative_group_source()

        # Copies in separate worlds cannot collide, so they keep the source groups.
        builder = ModelBuilder()
        builder.replicate(source, 2)
        builder.add_world(source)
        self.assertEqual(builder.shape_collision_group, [-1, -2, 1, 0] * 3)

        # Global shapes collide with every world, so world copies avoid their groups.
        builder = ModelBuilder()
        builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-1))
        builder.replicate(source, 2)
        self.assertEqual(builder.shape_collision_group, [-1, -3, -2, 1, 0, -3, -2, 1, 0])

        # A global copy avoids the groups of every world.
        builder.add_builder(source)
        self.assertEqual(builder.shape_collision_group[-4:], [-4, -5, 1, 0])

    def test_add_builder_renumbers_only_clashing_negative_collision_groups(self):
        """Move only clashing negative groups, to the smallest unused IDs."""
        source = self._negative_group_source((-1, -1000), (True, True))

        builder = ModelBuilder()
        builder.add_shape_sphere(builder.add_body(), radius=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-5))
        # Nothing in scope uses -1 or -1000 yet, so the first copy keeps them.
        builder.add_builder(source)
        # Clashing groups take the smallest unused IDs instead of growing with each copy.
        builder.add_builder(source)
        self.assertEqual(builder.shape_collision_group, [-5, -1, -1000, -2, -3])

        # Shapes added between merges count as used.
        builder.add_shape_sphere(builder.add_body(), radius=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-4))
        builder.add_builder(source)
        self.assertEqual(builder.shape_collision_group[-2:], [-6, -7])

        # Groups written in place count as used.
        builder.shape_collision_group[0] = -8
        builder.add_builder(source)
        self.assertEqual(builder.shape_collision_group[-2:], [-5, -9])

    def test_merge_keeps_hand_set_negative_collision_groups(self):
        """Keep negative groups assigned by hand and renumber only groups compiled by add_mjcf."""
        source = self._negative_group_source((-1, -2), (False, True))

        def destination():
            builder = ModelBuilder()
            builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-1))
            return builder

        builder = destination()
        builder.add_builder(source)
        builder.add_builder(source)
        # The hand-set -1 stays shared with the ground and between copies; the compiled -2 moves.
        self.assertEqual(builder.shape_collision_group, [-1, -1, -2, -1, -3])

        replicated = destination()
        replicated.replicate(source, 2, separate_worlds=False)
        self.assertEqual(replicated.shape_collision_group, builder.shape_collision_group)

        # A group that also contains a hand-set shape is treated as hand-set.
        mixed = self._negative_group_source((-1, -1, -2), (True, False, True))
        builder = ModelBuilder()
        builder.add_builder(mixed)
        builder.add_builder(mixed)
        self.assertEqual(builder.shape_collision_group, [-1, -1, -2, -1, -1, -3])

    def test_merge_keeps_negative_collision_groups_set_on_imported_shapes(self):
        """Keep a negative group assigned by hand to a shape imported with add_mjcf."""
        part = ModelBuilder()
        part.add_mjcf(
            """<mujoco><worldbody><body name="wheel" pos="0 0 0.1"><freejoint/>
            <geom name="wheel" type="sphere" size="0.1"/></body></worldbody></mujoco>"""
        )
        # The wheel shares the ground's group, so it must not touch the ground.
        part.shape_collision_group[0] = -1

        builder = ModelBuilder()
        builder.add_ground_plane(cfg=ModelBuilder.ShapeConfig(collision_group=-1))
        builder.replicate(part, 2)
        self.assertEqual(builder.shape_collision_group, [-1, -1, -1])
        model = builder.finalize(device="cpu")
        self.assertFalse(any(0 in (int(a), int(b)) for a, b in model.shape_contact_pairs.numpy()))

        # A group renumbered by a merge still counts as compiled when the result is merged again.
        source = self._negative_group_source((-1,), (True,))
        builder = ModelBuilder()
        builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1, cfg=ModelBuilder.ShapeConfig(collision_group=-1))
        builder.add_builder(source)
        self.assertEqual(builder.shape_collision_group, [-1, -2])
        twice = ModelBuilder()
        twice.add_builder(builder)
        twice.add_builder(builder)
        self.assertEqual(twice.shape_collision_group, [-1, -2, -1, -3])

    def test_add_builder_into_itself_renumbers_compiled_negative_collision_groups(self):
        """Read the source groups from before the merge when a builder is merged into itself."""
        builder = ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        for group, is_compiled in ((-1, True), (-2, False)):
            builder.add_shape_sphere(
                -1,
                radius=0.1,
                cfg=ModelBuilder.ShapeConfig(collision_group=group),
                custom_attributes={"mujoco:compiled_collision_group": group} if is_compiled else None,
            )
        builder.add_builder(builder)
        # The compiled -1 moves away from the original; the hand-set -2 stays shared.
        self.assertEqual(builder.shape_collision_group, [-1, -2, -3, -2])

    def test_merged_builders_keep_negative_collision_groups_distinct(self):
        """Assets merged with add_builder collide like assets imported into one builder."""
        chain = """<mujoco><worldbody><body name="base" pos="{x} 0 0.5"><freejoint/>
            <geom type="box" size="0.05 0.05 0.05" contype="{contype}" conaffinity="{conaffinity}"/>
            <body name="link" pos="0.2 0 0"><joint type="hinge" axis="0 0 1"/>
            <geom type="box" size="0.05 0.05 0.05" contype="{contype}" conaffinity="{conaffinity}"/>
            <body name="tip" pos="0.2 0 0"><joint type="hinge" axis="0 0 1"/>
            <geom type="box" size="0.05 0.05 0.05" contype="{contype}" conaffinity="{conaffinity}"/>
            </body></body></body></worldbody></mujoco>"""
        assets = (
            chain.format(x=0.0, contype=2, conaffinity=1),
            chain.format(x=1.0, contype=1, conaffinity=2),
        )

        def cross_asset_pairs(builder):
            model = builder.finalize(device="cpu")
            pairs = {(int(a), int(b)) for a, b in model.shape_contact_pairs.numpy() if (a < 3) != (b < 3)}
            return pairs, model.shape_collision_group.numpy().tolist()

        imported = newton.ModelBuilder()
        merged = newton.ModelBuilder()
        for asset in assets:
            imported.add_mjcf(asset)
            part = newton.ModelBuilder()
            part.add_mjcf(asset)
            merged.add_builder(part)

        imported_pairs, imported_groups = cross_asset_pairs(imported)
        merged_pairs, merged_groups = cross_asset_pairs(merged)
        self.assertEqual(imported_groups, [-1, -1, -1, -2, -2, -2])
        self.assertEqual(merged_groups, imported_groups)
        self.assertEqual(len(imported_pairs), 9)
        self.assertEqual(merged_pairs, imported_pairs)


class TestParallelJointWarning(unittest.TestCase):
    """Warn on parallel joints between the same pair of bodies."""

    def test_free_parallel_warns(self):
        """Warn when an explicit joint parallels an implicit FREE joint."""
        builder = ModelBuilder()
        body = builder.add_body(mass=1.0, label="Sun")

        expected_warning_line = inspect.currentframe().f_lineno + 2
        with self.assertWarnsRegex(UserWarning, r"Sun.*FREE.*inconsistent") as warning:
            builder.add_joint_revolute(parent=-1, child=body)
        self.assertEqual(warning.filename, __file__)
        self.assertEqual(warning.lineno, expected_warning_line)

    def test_non_free_parallel_warns_undefined(self):
        """Warn when two non-FREE joints connect the same bodies."""
        builder = ModelBuilder()
        link = builder.add_link(mass=1.0)
        builder.add_joint_revolute(parent=-1, child=link)

        expected_warning_line = inspect.currentframe().f_lineno + 2
        with self.assertWarnsRegex(UserWarning, "undefined semantics") as warning:
            builder.add_joint_prismatic(parent=-1, child=link)
        self.assertEqual(warning.filename, __file__)
        self.assertEqual(warning.lineno, expected_warning_line)

    def test_reversed_parent_child_warns_undefined(self):
        """Warn when reversed joints connect the same bodies."""
        builder = ModelBuilder()
        body_a = builder.add_link(mass=1.0, label="A")
        body_b = builder.add_link(mass=1.0, label="B")
        builder.add_joint_revolute(parent=body_a, child=body_b)

        with self.assertWarnsRegex(UserWarning, "undefined semantics"):
            builder.add_joint_prismatic(parent=body_b, child=body_a)


class TestModelBuilderBvhConstructor(unittest.TestCase):
    def test_model_builder_forwards_bvh_constructors(self):
        builder = ModelBuilder()
        builder.default_bvh_cfg.mesh_constructor = "cubql"
        builder.default_bvh_cfg.gaussian_constructor = "sah"
        builder.default_bvh_cfg.shape_constructor = "lbvh"
        builder.default_bvh_cfg.shape_flags = newton.ShapeFlags.VISIBLE | newton.ShapeFlags.COLLIDE_SHAPES

        # A closed mesh needs no open-edge sweep, which would query the mocked Warp mesh.
        mesh = newton.Mesh(
            vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            indices=np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2], dtype=np.int32),
            compute_inertia=False,
        )
        gaussian = newton.Gaussian(positions=np.zeros((1, 3), dtype=np.float32))
        builder.add_shape_mesh(body=-1, mesh=mesh)
        builder.add_shape_gaussian(body=-1, gaussian=gaussian)

        with (
            mock.patch("newton._src.geometry.types.wp.Mesh") as wp_mesh,
            mock.patch.object(
                newton.Gaussian, "finalize", autospec=True, return_value=newton.Gaussian.Data()
            ) as finalize,
            mock.patch.object(newton.Model, "bvh_build_shapes", autospec=True) as build_shapes,
            mock.patch.object(newton.Model, "bvh_build_particles", autospec=True),
        ):
            wp_mesh.return_value.id = 123
            model = builder.finalize(device="cpu")

        wp_mesh.assert_called_once()
        self.assertEqual(wp_mesh.call_args.kwargs["bvh_constructor"], "cubql")
        finalize.assert_called_once_with(gaussian, device="cpu", bvh_constructor="sah")
        build_shapes.assert_called_once_with(
            model,
            model,
            bvh_constructor="lbvh",
            shape_flags=newton.ShapeFlags.VISIBLE | newton.ShapeFlags.COLLIDE_SHAPES,
        )

    def test_gaussian_finalize_forwards_bvh_constructor_to_warp_bvh(self):
        gaussian = newton.Gaussian(
            positions=np.zeros((1, 3), dtype=np.float32),
            rotations=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            scales=np.ones((1, 3), dtype=np.float32),
            opacities=np.ones(1, dtype=np.float32),
            sh_coeffs=np.ones((1, 3), dtype=np.float32),
        )

        with (
            mock.patch("newton._src.geometry.types.wp.launch"),
            mock.patch("newton._src.geometry.types.wp.Bvh") as wp_bvh,
        ):
            wp_bvh.return_value.id = 456
            gaussian.finalize(device="cpu", bvh_constructor="sah")

        self.assertEqual(wp_bvh.call_args.kwargs["constructor"], "sah")


class TestGaussian(unittest.TestCase):
    def test_gaussian_sh_color_space_affects_identity(self):
        """Default to sRGB and include the SH color space in Gaussian equality and hash."""
        kwargs = {
            "positions": np.zeros((1, 3), dtype=np.float32),
            "sh_coeffs": np.zeros((1, 3), dtype=np.float32),
        }
        self.assertEqual(newton.Gaussian(**kwargs).sh_color_space, newton.utils.ColorSpace.SRGB)
        srgb = newton.Gaussian(**kwargs, sh_color_space=newton.utils.ColorSpace.SRGB)
        linear = newton.Gaussian(**kwargs, sh_color_space=newton.utils.ColorSpace.LINEAR)
        self.assertNotEqual(srgb, linear)
        self.assertNotEqual(hash(srgb), hash(linear))

    def test_gaussian_create_from_ply(self):
        """Read a 3DGS PLY: reorder wxyz rotations, exponentiate scales, squash opacities, keep the SH order."""
        names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *(f"f_rest_{i}" for i in range(9))]
        names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        data = np.random.default_rng(0).standard_normal((4, len(names))).astype(np.float32)

        def ply(count: int, fmt: str) -> bytes:
            header = f"ply\nformat {fmt} 1.0\nelement vertex {count}\n"
            header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
            if fmt == "ascii":
                return (
                    header.encode() + "".join(" ".join(map(repr, row)) + "\n" for row in data[:count].tolist()).encode()
                )
            return header.encode() + data[:count].astype(">f4" if fmt == "binary_big_endian" else "<f4").tobytes()

        with tempfile.TemporaryDirectory() as directory, patch_sys_module("open3d", None):
            path = os.path.join(directory, "splats.ply")
            for count, fmt in ((4, "binary_little_endian"), (4, "binary_big_endian"), (4, "ascii"), (1, "ascii")):
                with self.subTest(count=count, fmt=fmt):
                    with open(path, "wb") as file:
                        file.write(ply(count, fmt))
                    gaussian = newton.Gaussian.create_from_ply(path)
                    rows = data[:count]
                    xyzw = rows[:, [20, 21, 22, 19]]
                    assert_np_equal(gaussian.positions, rows[:, :3])
                    assert_np_equal(gaussian.sh_coeffs, rows[:, 3:15])
                    np.testing.assert_allclose(gaussian.opacities, 1.0 / (1.0 + np.exp(-rows[:, 15])), rtol=1e-6)
                    np.testing.assert_allclose(gaussian.scales, np.exp(rows[:, 16:19]), rtol=1e-6)
                    np.testing.assert_allclose(
                        gaussian.rotations, xyzw / np.linalg.norm(xyzw, axis=1, keepdims=True), rtol=1e-6
                    )
            complete = ply(4, "binary_little_endian")
            header, body = ply(4, "ascii").split(b"end_header\n")
            one_line = header + b"end_header\n" + body.replace(b"\n", b" ")
            for malformed in (complete[: complete.index(b"property")], complete[:-8], one_line):
                with open(path, "wb") as file:
                    file.write(malformed)
                with self.assertRaises(ValueError):
                    newton.Gaussian.create_from_ply(path)


class TestModelMesh(unittest.TestCase):
    def setUp(self):
        """Keep backend stubs isolated from persistent mesh caches."""
        cache_setting = mock.patch.object(newton.config, "cache_dir_meshes", None)
        cache_setting.start()
        self.addCleanup(cache_setting.stop)

    class _FakeDecompositionMesh:
        """Store mesh data passed to a fake decomposition backend."""

        def __init__(self, vertices, faces):
            self.vertices = vertices
            self.faces = faces

    @classmethod
    def _make_fake_decomposition_backend(cls, method, decompose):
        """Create a stub module and import name for a decomposition backend."""
        if method == "coacd":
            return "coacd", SimpleNamespace(Mesh=cls._FakeDecompositionMesh, run_coacd=decompose)
        return "trimesh", SimpleNamespace(
            Trimesh=cls._FakeDecompositionMesh,
            decomposition=SimpleNamespace(convex_decomposition=decompose),
        )

    def test_mesh_rejects_invalid_triangle_indices(self):
        """Reject malformed and out-of-range mesh triangle indices."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )

        for indices, message in (
            ([0, 1], "multiple of 3"),
            ([-1, 1, 2], "negative index -1"),
            ([0, 1, 3], "exceeds vertex count 3"),
        ):
            with self.subTest(indices=indices):
                with self.assertRaisesRegex(ValueError, message):
                    newton.Mesh(vertices, indices)

    def test_mesh_rejects_lossy_triangle_indices(self):
        """Reject triangle indices that cannot be represented losslessly."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )

        for indices in ([0, 1, 2.9], np.array([0, 1, 4294967298], dtype=np.int64)):
            with self.subTest(indices=indices):
                with self.assertRaisesRegex(ValueError, "integer indices"):
                    newton.Mesh(vertices, indices, compute_inertia=False)

    def test_mesh_accepts_empty_triangle_indices(self):
        """Accept an empty mesh without evaluating index bounds."""
        mesh = newton.Mesh(np.empty((0, 3), dtype=np.float32), [], compute_inertia=False)

        self.assertEqual(mesh.vertices.shape, (0, 3))
        self.assertEqual(mesh.indices.shape, (0,))

    def test_mesh_setters_preserve_valid_triangle_indices(self):
        """Preserve valid mesh connectivity when replacing vertices or indices."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        mesh = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False)

        with self.assertRaisesRegex(ValueError, "negative index -1"):
            mesh.indices = [0, 1, -1]
        np.testing.assert_array_equal(mesh.indices, [0, 1, 2])

        with self.assertRaisesRegex(ValueError, "exceeds vertex count 2"):
            mesh.vertices = vertices[:2]
        np.testing.assert_array_equal(mesh.vertices, vertices)

    def test_mesh_finalize_rejects_in_place_invalid_indices(self):
        """Reject in-place index corruption before native mesh creation."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        mesh = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False)
        mesh.indices[2] = len(vertices)
        mesh.invalidate_cache()

        with self.assertRaisesRegex(ValueError, "exceeds vertex count 3"):
            mesh.finalize(device="cpu")

    def test_compute_convex_hull_replaces_geometry_atomically(self):
        """Replace hull vertices and indices as one validated geometry update."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        mesh = newton.Mesh(vertices, [0, 1, 3], compute_inertia=False)
        hull_vertices = vertices[:3].copy()
        hull_indices = np.array([0, 1, 2], dtype=np.int32)

        with mock.patch(
            "newton._src.geometry.utils.remesh_convex_hull",
            return_value=(hull_vertices, hull_indices),
        ):
            result = mesh.compute_convex_hull(replace=True)

        self.assertIs(result, mesh)
        np.testing.assert_array_equal(mesh.vertices, hull_vertices)
        np.testing.assert_array_equal(mesh.indices, hull_indices)

    def test_empty_numeric_custom_attribute_uses_wp_full_default(self):
        attr = ModelBuilder.CustomAttribute(
            name="default_shape_attr",
            frequency=newton.Model.AttributeFrequency.SHAPE,
            dtype=wp.float32,
            default=3.5,
        )

        with mock.patch.object(wp, "full", wraps=wp.full) as full_mock:
            values = attr.build_array(4, device="cpu")

        full_mock.assert_called_once_with(
            4,
            3.5,
            dtype=wp.float32,
            requires_grad=False,
            device="cpu",
        )
        np.testing.assert_allclose(values.numpy(), np.full(4, 3.5, dtype=np.float32))

    def test_empty_vector_custom_attribute_uses_wp_full_default(self):
        attr = ModelBuilder.CustomAttribute(
            name="default_vector_shape_attr",
            frequency=newton.Model.AttributeFrequency.SHAPE,
            dtype=wp.vec2,
            default=wp.vec2(1.25, -2.5),
        )

        with mock.patch.object(wp, "full", wraps=wp.full) as full_mock:
            values = attr.build_array(3, device="cpu")

        full_mock.assert_called_once_with(
            3,
            wp.vec2(1.25, -2.5),
            dtype=wp.vec2,
            requires_grad=False,
            device="cpu",
        )
        np.testing.assert_allclose(values.numpy(), np.array([[1.25, -2.5]] * 3, dtype=np.float32))

    def test_empty_sequence_custom_attribute_materializes_default_values(self):
        """Preserve trailing dimensions for sequence defaults and authored rows."""
        attr = ModelBuilder.CustomAttribute(
            name="default_table_shape_attr",
            frequency=newton.Model.AttributeFrequency.SHAPE,
            dtype=wp.float32,
            default=[0.0, 1.0, 2.0],
        )

        with mock.patch.object(wp, "full", wraps=wp.full) as full_mock:
            values = attr.build_array(2, device="cpu")

        full_mock.assert_not_called()
        np.testing.assert_allclose(values.numpy(), np.array([[0.0, 1.0, 2.0]] * 2, dtype=np.float32))

        for frequency, storage in (
            ("table", [None, None, None]),
            (newton.Model.AttributeFrequency.SHAPE, {0: [0.0, 1.0, 2.0]}),
        ):
            with self.subTest(frequency=frequency):
                attr.frequency = frequency
                attr.values = storage
                values = attr.build_array(3, device="cpu", requires_grad=True)
                self.assertTrue(values.requires_grad)
                np.testing.assert_array_equal(values.numpy(), [[0.0, 1.0, 2.0]] * 3)

        attr.default = [0.0]
        attr.values = {0: [2.0], 1: [3.0]}
        np.testing.assert_array_equal(attr.build_array(2, device="cpu").numpy(), [[2.0], [3.0]])
        attr.default = 0.0
        np.testing.assert_array_equal(attr.build_array(2, device="cpu").numpy(), [[2.0], [3.0]])
        attr.frequency = newton.Model.AttributeFrequency.WORLD
        attr.values = {-1: [0.0, 1.0, 2.0]}
        np.testing.assert_array_equal(attr.build_array(3, device="cpu").numpy(), [[0.0, 1.0, 2.0]] * 3)

    def test_mesh_hash_uses_cached_sha_digest(self):
        mesh = newton.Mesh.create_box(
            1.0,
            0.5,
            0.25,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )

        with mock.patch("newton._src.geometry.types.hashlib.sha256", wraps=hashlib.sha256) as sha256_mock:
            first_hash = hash(mesh)
            second_hash = hash(mesh)

            self.assertEqual(first_hash, second_hash)
            sha256_mock.assert_called_once()

            mesh.vertices = mesh.vertices.copy()
            self.assertEqual(hash(mesh), first_hash)
            self.assertEqual(sha256_mock.call_count, 2)

    def test_finalize_deduplicates_equal_mesh_content(self):
        mesh_a = newton.Mesh.create_box(
            1.0,
            0.5,
            0.25,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        mesh_b = newton.Mesh.create_box(
            1.0,
            0.5,
            0.25,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        self.assertIsNot(mesh_a, mesh_b)
        self.assertEqual(hash(mesh_a), hash(mesh_b))

        builder = ModelBuilder()
        builder.add_shape_mesh(body=-1, mesh=mesh_a)
        builder.add_shape_mesh(body=-1, mesh=mesh_b)

        with (
            mock.patch.object(mesh_a, "finalize", wraps=mesh_a.finalize) as finalize_a,
            mock.patch.object(mesh_b, "finalize", wraps=mesh_b.finalize) as finalize_b,
        ):
            model = builder.finalize(device="cpu")

        finalize_a.assert_called_once()
        finalize_b.assert_not_called()
        shape_source_ptr = model.shape_source_ptr.numpy()
        self.assertEqual(shape_source_ptr[0], shape_source_ptr[1])

    def test_finalize_mesh_bounds_follow_scale_and_geometry_changes(self):
        """Preserve signed instance bounds after changing shared mesh geometry."""
        mesh = newton.Mesh.create_box(1.0, 0.5, 0.25, duplicate_vertices=False, compute_inertia=False)
        mesh.vertices = mesh.vertices + np.array([2.0, 3.0, 4.0], dtype=np.float32)
        builder = ModelBuilder()
        scales = ((1.0, 2.0, 3.0), (-2.0, 1.0, -0.5), (0.5, -3.0, 2.0))
        for add in (builder.add_shape_mesh, builder.add_shape_convex_hull):
            for scale in scales:
                add(body=-1, mesh=mesh, scale=scale)

        for change in ("initial", "replace", "in_place"):
            with self.subTest(change=change):
                if change == "replace":
                    mesh.vertices = mesh.vertices + np.array([0.5, -1.0, 2.0], dtype=np.float32)
                elif change == "in_place":
                    mesh.vertices[:] += np.array([-2.0, 0.25, 1.0], dtype=np.float32)
                    mesh.invalidate_cache()
                model = builder.finalize(device="cpu")
                lower, upper = [], []
                for scale in scales * 2:
                    vertices = mesh.vertices * np.asarray(scale)
                    lower.append(vertices.min(axis=0))
                    upper.append(vertices.max(axis=0))
                np.testing.assert_allclose(model.shape_collision_aabb_lower.numpy(), lower, atol=1e-6)
                np.testing.assert_allclose(model.shape_collision_aabb_upper.numpy(), upper, atol=1e-6)
                # Scaling a box preserves both its flat face diagonals and sharp edges.
                # All instances should reference a single triangle mask in device storage.
                offsets = model._shape_support_data.numpy()[: len(scales), 2]
                self.assertGreaterEqual(offsets[0], 0)
                np.testing.assert_array_equal(offsets, offsets[0])
                center = mesh.vertices.mean(axis=0)
                # The cache stores unscaled mesh-space centroids; the collision
                # pipeline applies the live shape scale when it prepares the
                # narrow-phase geometry, so rescaling a hull keeps the seed inside.
                np.testing.assert_allclose(
                    model._shape_interior_point.numpy()[len(scales) :],
                    [center] * len(scales),
                    atol=1e-6,
                )

    def test_finalize_deduplicates_convex_collision_vertices(self):
        """Deduplicate exact convex vertices in the finalized collision mesh."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        indices = np.arange(6, dtype=np.int32)
        mesh = newton.Mesh(vertices, indices, compute_inertia=False)
        mesh._build_collision_edges(
            lower_angle_threshold_rad=0.0,
            upper_angle_threshold_rad=np.pi,
            enable_box_absorption=False,
            edge_concave_filter=False,
            sign_method="normal",
            half_normal=0.0,
            half_lateral=0.0,
        )
        # Exercise defensive remapping of cached edges from duplicate source vertices.
        mesh._collision_edges = np.concatenate(
            (mesh._collision_edges, np.array([[3, 0], [3, 1]], dtype=np.int32)),
            axis=0,
        )

        builder = ModelBuilder()
        builder.add_shape_convex_hull(body=-1, mesh=mesh)
        model = builder.finalize(device="cpu")

        np.testing.assert_array_equal(mesh.vertices, vertices)
        self.assertIs(model.shape_source[0], mesh)
        self.assertEqual(len(model._mesh_keep_alive), 1)
        collision_mesh = model._mesh_keep_alive[0]
        np.testing.assert_array_equal(
            collision_mesh.points.numpy(),
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )
        np.testing.assert_array_equal(
            collision_mesh.indices.numpy(),
            np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
        )
        edge_start, edge_count = model._shape_edge_range.numpy()[0]
        collision_edges = model._mesh_edge_indices.numpy()[edge_start : edge_start + edge_count]
        np.testing.assert_array_equal(
            collision_edges,
            np.array([[0, 1], [1, 2], [0, 2], [2, 3], [0, 3]], dtype=np.int32),
        )
        self.assertTrue(np.all(collision_edges[:, 0] != collision_edges[:, 1]))
        self.assertEqual(len(np.unique(collision_edges, axis=0)), len(collision_edges))

    def test_finalize_does_not_deduplicate_different_mesh_layouts(self):
        vertices_a = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        indices_a = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)

        # Reinterpret one triangle as an additional vertex. The unframed byte
        # streams are identical even though the resulting meshes are different.
        vertices_b = np.concatenate((vertices_a, indices_a[:3].view(np.float32).reshape(1, 3)))
        indices_b = indices_a[3:]
        self.assertEqual(vertices_a.tobytes() + indices_a.tobytes(), vertices_b.tobytes() + indices_b.tobytes())

        mesh_a = newton.Mesh(vertices_a, indices_a, compute_inertia=False)
        mesh_b = newton.Mesh(vertices_b, indices_b, compute_inertia=False)
        self.assertNotEqual(hash(mesh_a), hash(mesh_b))

        builder = ModelBuilder()
        builder.add_shape_mesh(body=-1, mesh=mesh_a)
        builder.add_shape_mesh(body=-1, mesh=mesh_b)

        with (
            mock.patch.object(mesh_a, "finalize", wraps=mesh_a.finalize) as finalize_a,
            mock.patch.object(mesh_b, "finalize", wraps=mesh_b.finalize) as finalize_b,
        ):
            model = builder.finalize(device="cpu")

        finalize_a.assert_called_once()
        finalize_b.assert_called_once()
        shape_source_ptr = model.shape_source_ptr.numpy()
        self.assertNotEqual(shape_source_ptr[0], shape_source_ptr[1])

    def test_add_triangles(self):
        rng = np.random.default_rng(123)

        pts = np.array(
            [
                [-0.00585869, 0.34189449, -1.17415233],
                [-1.894547, 0.1788074, 0.9251329],
                [-1.26141048, 0.16140787, 0.08823282],
                [-0.08609255, -0.82722546, 0.65995427],
                [0.78827592, -1.77375711, -0.55582718],
            ]
        )
        tris = np.array([[0, 3, 4], [0, 2, 3], [2, 1, 3], [1, 4, 3]])

        builder1 = ModelBuilder()
        builder2 = ModelBuilder()
        for pt in pts:
            builder1.add_particle(wp.vec3(pt), wp.vec3(), 1.0)
            builder2.add_particle(wp.vec3(pt), wp.vec3(), 1.0)

        # test add_triangle(s) with default arguments:
        areas = builder2.add_triangles(tris[:, 0], tris[:, 1], tris[:, 2])
        for i, t in enumerate(tris):
            area = builder1.add_triangle(t[0], t[1], t[2])
            self.assertAlmostEqual(area, areas[i], places=6)

        # test add_triangle(s) with non default arguments:
        tri_ke = rng.standard_normal(size=pts.shape[0])
        tri_ka = rng.standard_normal(size=pts.shape[0])
        tri_kd = rng.standard_normal(size=pts.shape[0])
        tri_drag = rng.standard_normal(size=pts.shape[0])
        tri_lift = rng.standard_normal(size=pts.shape[0])
        for i, t in enumerate(tris):
            builder1.add_triangle(
                t[0],
                t[1],
                t[2],
                tri_ke=tri_ke[i],
                tri_ka=tri_ka[i],
                tri_kd=tri_kd[i],
                tri_drag=tri_drag[i],
                tri_lift=tri_lift[i],
            )
        builder2.add_triangles(
            tris[:, 0],
            tris[:, 1],
            tris[:, 2],
            tri_ke=tri_ke,
            tri_ka=tri_ka,
            tri_kd=tri_kd,
            tri_drag=tri_drag,
            tri_lift=tri_lift,
        )

        assert_np_equal(np.array(builder1.tri_indices), np.array(builder2.tri_indices))
        assert_np_equal(np.array(builder1.tri_poses), np.array(builder2.tri_poses), tol=1.0e-6)
        assert_np_equal(np.array(builder1.tri_activations), np.array(builder2.tri_activations))
        assert_np_equal(np.array(builder1.tri_materials), np.array(builder2.tri_materials))

    def test_add_triangles_filters_degenerate_metadata(self):
        builder = ModelBuilder()
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="triangle_id",
                frequency=newton.Model.AttributeFrequency.TRIANGLE,
                dtype=wp.int32,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="triangle_group",
                frequency=newton.Model.AttributeFrequency.TRIANGLE,
                dtype=wp.int32,
            )
        )
        for pos in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (0, 2, 0)):
            builder.add_particle(pos, (0, 0, 0), 1.0)

        with self.assertRaisesRegex(ValueError, "Expected 3 values, got 2"):
            builder.add_triangles(
                [0, 0, 0],
                [1, 1, 3],
                [2, 1, 4],
                custom_attributes={"triangle_id": [10, 20]},
            )
        self.assertEqual(builder.tri_indices, [])
        self.assertEqual(builder.tri_areas, [])

        areas = builder.add_triangles(
            [0, 0, 0],
            [1, 1, 3],
            [2, 1, 4],
            custom_attributes={"triangle_id": [10, 20, 30], "triangle_group": 7},
        )

        np.testing.assert_allclose(areas, [0.5, 0.0, 2.0])
        self.assertEqual(builder.tri_indices, [[0, 1, 2], [0, 3, 4]])
        np.testing.assert_allclose(builder.tri_areas, [0.5, 2.0])
        self.assertEqual(len(builder.tri_poses), 2)
        self.assertEqual(len(builder.tri_materials), 2)
        self.assertEqual(builder.custom_attributes["triangle_id"].values, {0: 10, 1: 30})
        self.assertEqual(builder.custom_attributes["triangle_group"].values, {0: 7, 1: 7})

        model = builder.finalize(device="cpu")
        self.assertEqual(model.tri_count, 2)
        self.assertEqual(model.tri_areas.shape, (2,))

    def test_add_edges(self):
        rng = np.random.default_rng(123)

        pts = np.array(
            [
                [-0.00585869, 0.34189449, -1.17415233],
                [-1.894547, 0.1788074, 0.9251329],
                [-1.26141048, 0.16140787, 0.08823282],
                [-0.08609255, -0.82722546, 0.65995427],
                [0.78827592, -1.77375711, -0.55582718],
            ]
        )
        edges = np.array([[0, 4, 3, 1], [3, 2, 4, 1]])

        builder1 = ModelBuilder()
        builder2 = ModelBuilder()
        for pt in pts:
            builder1.add_particle(wp.vec3(pt), wp.vec3(), 1.0)
            builder2.add_particle(wp.vec3(pt), wp.vec3(), 1.0)

        # test defaults:
        for i in range(2):
            builder1.add_edge(edges[i, 0], edges[i, 1], edges[i, 2], edges[i, 3])
        builder2.add_edges(edges[:, 0], edges[:, 1], edges[:, 2], edges[:, 3])

        # test non defaults:
        rest = rng.standard_normal(size=2)
        edge_ke = rng.standard_normal(size=2)
        edge_kd = rng.standard_normal(size=2)
        for i in range(2):
            builder1.add_edge(
                edges[i, 0],
                edges[i, 1],
                edges[i, 2],
                edges[i, 3],
                rest=rest[i],
                edge_ke=edge_ke[i],
                edge_kd=edge_kd[i],
            )
        builder2.add_edges(
            edges[:, 0],
            edges[:, 1],
            edges[:, 2],
            edges[:, 3],
            rest=rest,
            edge_ke=edge_ke,
            edge_kd=edge_kd,
        )

        assert_np_equal(np.array(builder1.edge_indices), np.array(builder2.edge_indices))
        assert_np_equal(np.array(builder1.edge_rest_angle), np.array(builder2.edge_rest_angle), tol=1.0e-4)
        assert_np_equal(np.array(builder1.edge_bending_properties), np.array(builder2.edge_bending_properties))

    def test_soft_mesh_adjacency_from_cloth_mesh(self):
        builder = ModelBuilder()
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=[
                wp.vec3(0.0, 0.0, 0.0),
                wp.vec3(1.0, 0.0, 0.0),
                wp.vec3(1.0, 1.0, 0.0),
                wp.vec3(0.0, 1.0, 0.0),
            ],
            indices=[0, 1, 2, 0, 2, 3],
            density=1.0,
        )

        # The adjacency is built in finalize() from the accumulated edges and triangles.
        model = builder.finalize(device="cpu")
        adjacency = model.soft_mesh_adjacency
        self.assertIsNotNone(adjacency)
        np.testing.assert_array_equal(
            adjacency.tri_edge_indices,
            np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            adjacency.edge_tri_indices,
            np.array([[0, -1], [0, -1], [0, 1], [1, -1], [1, -1]], dtype=np.int32),
        )
        # Vertex adjacency is now built eagerly in finalize (init_vertex_adjacency), so the shared
        # device copy is ready for every consumer.
        self.assertIsNotNone(adjacency.v_adj_tris)
        self.assertIsNotNone(adjacency.v_adj_edges_offsets)

    def test_manual_soft_mesh_adjacency_placeholders_finalize(self):
        builder = ModelBuilder()
        builder.add_particle(wp.vec3(0.0, 0.0, 0.0), wp.vec3(), 1.0)
        builder.add_particle(wp.vec3(1.0, 0.0, 0.0), wp.vec3(), 1.0)
        builder.add_particle(wp.vec3(0.0, 1.0, 0.0), wp.vec3(), 1.0)
        builder.add_triangle(0, 1, 2)
        builder.add_edge(-1, -1, 0, 1)

        # A bare triangle and a placeholder edge (o0 == o1 == -1) stay unlinked: the triangle's
        # opposite vertex matches neither stored opposite, so finalize leaves both map rows at -1.
        model = builder.finalize(device="cpu")
        adjacency = model.soft_mesh_adjacency
        self.assertIsNotNone(adjacency)
        np.testing.assert_array_equal(adjacency.tri_edge_indices, np.array([[-1, -1, -1]], dtype=np.int32))
        np.testing.assert_array_equal(adjacency.edge_tri_indices, np.array([[-1, -1]], dtype=np.int32))

    def test_add_builder_offsets_soft_mesh_adjacency(self):
        base = ModelBuilder()
        base.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=[
                wp.vec3(0.0, 0.0, 0.0),
                wp.vec3(1.0, 0.0, 0.0),
                wp.vec3(1.0, 1.0, 0.0),
                wp.vec3(0.0, 1.0, 0.0),
            ],
            indices=[0, 1, 2, 0, 2, 3],
            density=1.0,
        )

        combined = ModelBuilder()
        combined.add_builder(base)
        combined.add_builder(base)

        # add_builder concatenates the edge/triangle tables; finalize() rebuilds the maps, so the
        # second copy's rows are the first's with triangle ids +2 and edge ids +5.
        base_adj = base.finalize(device="cpu").soft_mesh_adjacency
        combined_adj = combined.finalize(device="cpu").soft_mesh_adjacency

        np.testing.assert_array_equal(combined_adj.tri_edge_indices[:2], base_adj.tri_edge_indices)
        np.testing.assert_array_equal(combined_adj.edge_tri_indices[:5], base_adj.edge_tri_indices)
        np.testing.assert_array_equal(combined_adj.tri_edge_indices[2:], base_adj.tri_edge_indices + 5)
        np.testing.assert_array_equal(
            combined_adj.edge_tri_indices[5:],
            np.array([[2, -1], [2, -1], [2, 3], [3, -1], [3, -1]], dtype=np.int32),
        )

    def test_soft_mesh_adjacency_mixes_cloth_and_bare_triangles(self):
        # A cloth mesh (with bending edges) plus a bare add_triangle (no edges) in one builder:
        # finalize() sizes tri_edge_indices to every triangle, leaves the bare triangle's row at -1,
        # keeps the cloth rows linked, and never synthesizes edges for the bare triangle.
        builder = ModelBuilder()
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=[
                wp.vec3(0.0, 0.0, 0.0),
                wp.vec3(1.0, 0.0, 0.0),
                wp.vec3(1.0, 1.0, 0.0),
                wp.vec3(0.0, 1.0, 0.0),
            ],
            indices=[0, 1, 2, 0, 2, 3],
            density=1.0,
        )
        p0 = builder.add_particle(wp.vec3(2.0, 0.0, 0.0), wp.vec3(), 1.0)
        p1 = builder.add_particle(wp.vec3(3.0, 0.0, 0.0), wp.vec3(), 1.0)
        p2 = builder.add_particle(wp.vec3(2.0, 1.0, 0.0), wp.vec3(), 1.0)
        builder.add_triangle(p0, p1, p2)

        adjacency = builder.finalize(device="cpu").soft_mesh_adjacency
        np.testing.assert_array_equal(
            adjacency.tri_edge_indices,
            np.array([[0, 1, 2], [2, 3, 4], [-1, -1, -1]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            adjacency.edge_tri_indices,
            np.array([[0, -1], [0, -1], [0, 1], [1, -1], [1, -1]], dtype=np.int32),
        )

    def test_mesh_adjacency_public(self):
        """Assert public construction is warning-free and eagerly builds the vectorized edge tables."""
        tris = [[0, 1, 2], [0, 2, 3]]
        # The supported ctor path must not warn (the deprecated aliases that warned here are gone).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            adj = newton.utils.MeshAdjacency(tris)
        self.assertEqual(adj.edge_indices.shape, (5, 4))
        self.assertEqual(adj.edge_tri_indices.shape, (5, 2))
        self.assertEqual(adj.tri_edge_indices.shape, (2, 3))
        # The shared edge (0, 2) maps to both triangles in edge_tri_indices.
        (shared,) = np.flatnonzero(
            (np.minimum(adj.edge_indices[:, 2], adj.edge_indices[:, 3]) == 0)
            & (np.maximum(adj.edge_indices[:, 2], adj.edge_indices[:, 3]) == 2)
        )
        self.assertEqual(set(adj.edge_tri_indices[shared].tolist()), {0, 1})

    def test_mesh_adjacency_coincident_faces(self):
        """Keep the first two incident triangles when pre-numbered edges have equal opposite vertices."""
        cases = {
            "same_winding": ([[0, 1, 2], [0, 1, 2], [3, 4, 5]], 0),
            "flipped_winding": ([[0, 1, 2], [0, 2, 1], [3, 4, 5]], 0),
            # A duplicated face on a non-manifold edge: traversal order decides which two faces win.
            "duplicate_then_third": ([[0, 1, 2], [0, 1, 2], [0, 1, 3]], 1),
            "duplicate_around_third": ([[0, 1, 2], [0, 1, 3], [0, 2, 1]], 1),
        }
        for case, (tris, non_manifold_edges) in cases.items():
            with self.subTest(case=case):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    derived = newton.utils.MeshAdjacency(tris)
                self.assertEqual(sum("non-manifold" in str(w.message) for w in caught), non_manifold_edges)
                # The first two faces in traversal order own the doubled edge (0, 1).
                doubled = next(i for i, e in enumerate(derived.edge_indices) if {int(e[2]), int(e[3])} == {0, 1})
                np.testing.assert_array_equal(derived.edge_tri_indices[doubled], [0, 1])
                # Interleave the edges and swap their endpoints to exercise caller-owned numbering.
                order = np.arange(len(derived.edge_indices))[::-1]
                edges = derived.edge_indices[order].copy()
                edges[:, 2:4] = edges[:, 2:4][:, ::-1]
                rebuilt = newton.utils.MeshAdjacency(tris, edge_indices=edges)
                np.testing.assert_array_equal(rebuilt.edge_indices, edges)
                np.testing.assert_array_equal(rebuilt.edge_tri_indices, derived.edge_tri_indices[order])
                # Pre-numbered edges link a slot by its opposite vertex, so only the slots whose
                # triangle holds one of the edge's two sides must agree with the derived maps.
                sides = derived.edge_tri_indices[derived.tri_edge_indices]
                owned = (derived.tri_edge_indices >= 0) & (sides == np.arange(len(tris))[:, None, None]).any(axis=2)
                np.testing.assert_array_equal(
                    rebuilt.tri_edge_indices[owned], np.argsort(order)[derived.tri_edge_indices[owned]]
                )

    def test_mesh_adjacency_to_without_vertex_adjacency_warns(self):
        # to() before init_vertex_adjacency: uploads the topology maps, leaves v_adj_* None + warns.
        adj = newton.utils.MeshAdjacency([[0, 1, 2], [0, 2, 3]])
        with self.assertWarns(UserWarning):
            data = adj.to("cpu")
        self.assertIsNotNone(data.edge_tri_indices)
        self.assertIsNotNone(data.tri_edge_indices)
        self.assertIsNone(data.v_adj_tris)
        self.assertIsNone(data.v_adj_edges_offsets)

    def test_mesh_adjacency_owns_index_copies(self):
        # The constructor stores owned int32 copies, detached from the input arrays/lists.
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        adj = newton.utils.MeshAdjacency(tris)
        tris[0, 0] = 99
        self.assertEqual(int(adj.indices[0, 0]), 0)

    def test_expand_edge_parameter(self):
        expand = newton.ModelBuilder._expand_edge_parameter
        # Scalars broadcast to one value per generated edge.
        self.assertEqual(expand(2.0, 3), [2.0, 2.0, 2.0])
        # A 0-D array is treated as a scalar, not iterated.
        self.assertEqual(expand(np.array(2.0), 3), [2.0, 2.0, 2.0])
        # A per-edge sequence of matching length passes through.
        self.assertEqual(expand([1.0, 2.0, 3.0], 3), [1.0, 2.0, 3.0])
        # None is preserved so add_edges() can substitute its default.
        self.assertIsNone(expand(None, 3))
        # A length mismatch is rejected instead of silently desyncing.
        with self.assertRaises(ValueError):
            expand([1.0, 2.0], 3)

    @requires("scipy")
    def test_mesh_approximation(self):
        def box_mesh(scale=(1.0, 1.0, 1.0), transform: wp.transform | None = None):
            mesh = newton.Mesh.create_box(
                scale[0],
                scale[1],
                scale[2],
                duplicate_vertices=False,
                compute_normals=False,
                compute_uvs=False,
                compute_inertia=False,
            )
            vertices, indices = mesh.vertices, mesh.indices
            if transform is not None:
                vertices = transform_points(vertices, transform)
            return newton.Mesh(vertices, indices)

        def npsorted(x):
            return np.array(sorted(x))

        builder = ModelBuilder()
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="approx_attr",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                dtype=wp.float32,
            )
        )
        tf = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_identity())
        scale = wp.vec3(1.0, 3.0, 0.2)
        mesh = box_mesh(scale=scale, transform=tf)
        mesh.maxhullvert = 5
        s0 = builder.add_shape_mesh(body=-1, mesh=mesh)
        s1 = builder.add_shape_mesh(body=-1, mesh=mesh)
        s2 = builder.add_shape_mesh(body=-1, mesh=mesh)
        builder.approximate_meshes(method="convex_hull", shape_indices=[s0])
        builder.approximate_meshes(method="bounding_box", shape_indices=[s1])
        builder.approximate_meshes(method="bounding_sphere", shape_indices=[s2])
        # convex hull
        self.assertEqual(len(builder.shape_source[s0].vertices), 5)
        self.assertEqual(builder.shape_type[s0], newton.GeoType.CONVEX_MESH)
        # the convex hull maintains the original transform
        assert_np_equal(np.array(builder.shape_transform[s0]), np.array(wp.transform_identity()), tol=1.0e-4)
        # bounding box
        self.assertIsNone(builder.shape_source[s1])
        self.assertEqual(builder.shape_type[s1], newton.GeoType.BOX)
        assert_np_equal(npsorted(builder.shape_scale[s1]), npsorted(scale), tol=1.0e-5)
        # only compare the position since the rotation is not guaranteed to be the same
        assert_np_equal(np.array(builder.shape_transform[s1].p), np.array(tf.p), tol=1.0e-4)
        # bounding sphere
        self.assertIsNone(builder.shape_source[s2])
        self.assertEqual(builder.shape_type[s2], newton.GeoType.SPHERE)
        self.assertAlmostEqual(builder.shape_scale[s2][0], wp.length(scale))
        assert_np_equal(np.array(builder.shape_transform[s2]), np.array(tf), tol=1.0e-4)

        # test keep_visual_shapes
        keep_visual_color = (0.1, 0.2, 0.3)
        keep_visual_attr = 1.25
        s3 = builder.add_shape_mesh(
            body=-1,
            mesh=mesh,
            color=keep_visual_color,
            label="mesh_keep_visual",
            custom_attributes={"approx_attr": keep_visual_attr},
        )
        builder.approximate_meshes(method="convex_hull", shape_indices=[s3], keep_visual_shapes=True)
        # approximation is created, but not visible
        self.assertEqual(len(builder.shape_source[s3].vertices), 5)
        self.assertEqual(builder.shape_type[s3], newton.GeoType.CONVEX_MESH)
        self.assertEqual(builder.shape_flags[s3] & newton.ShapeFlags.VISIBLE, 0)
        # a new visual shape is created
        visual_shape = s3 + 1
        self.assertIs(builder.shape_source[visual_shape], mesh)
        self.assertEqual(builder.shape_flags[visual_shape] & newton.ShapeFlags.VISIBLE, newton.ShapeFlags.VISIBLE)
        self.assertEqual(builder.shape_label[visual_shape], "mesh_keep_visual_visual")
        np.testing.assert_allclose(
            np.asarray(builder.shape_color[visual_shape], dtype=np.float32),
            keep_visual_color,
            atol=1e-6,
            rtol=1e-6,
        )

        # make sure the original mesh is not modified
        self.assertEqual(len(mesh.vertices), 8)
        self.assertEqual(len(mesh.indices), 36)

        model = builder.finalize(device="cpu")
        self.assertAlmostEqual(model.approx_attr.numpy()[visual_shape], keep_visual_attr, places=6)

    @requires("scipy")
    def test_mesh_approximation_shares_replacements_per_source_mesh(self):
        """Share one convex-hull replacement per source mesh and keep hull-vertex limits distinct."""
        sphere = newton.Mesh.create_sphere(1.0, num_latitudes=16, num_longitudes=16, compute_inertia=False)
        shared = sphere.copy()
        shared.maxhullvert = 64
        limited = sphere.copy()
        limited.maxhullvert = 8

        builder = newton.ModelBuilder()
        shapes = [
            builder.add_shape_mesh(body=-1, mesh=shared),
            builder.add_shape_mesh(body=-1, mesh=shared),
            builder.add_shape_mesh(body=-1, mesh=limited),
        ]
        builder.approximate_meshes(method="convex_hull", shape_indices=shapes)

        sources = [builder.shape_source[shape] for shape in shapes]
        for shape in shapes:
            self.assertEqual(builder.shape_type[shape], newton.GeoType.CONVEX_MESH)
        # Shapes sharing one source mesh share one replacement mesh.
        self.assertIs(sources[0], sources[1])
        self.assertIsNot(sources[0], shared)
        # Equal geometry with a different hull-vertex limit is remeshed separately.
        self.assertLessEqual(len(sources[2].vertices), 8)
        self.assertGreater(len(sources[0].vertices), 8)

    def test_mesh_approximation_coacd_uses_builder_default_cfg(self):
        builder = ModelBuilder()
        builder.default_mesh_approximation_cfg.coacd_threshold = 0.5
        box = newton.Mesh.create_box(
            1.0, 1.0, 1.0, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        shape = builder.add_shape_mesh(body=-1, mesh=box)

        captured = {}
        fake_coacd = types.ModuleType("coacd")
        fake_coacd.Mesh = lambda vertices, indices: (vertices, indices)

        def run_coacd(cmesh, **kwargs):
            captured.update(kwargs)
            return [cmesh]

        fake_coacd.run_coacd = run_coacd

        with patch_sys_module("coacd", fake_coacd):
            builder.approximate_meshes(method="coacd", shape_indices=[shape])
        self.assertEqual(captured["threshold"], 0.5)
        self.assertEqual(
            {key: captured[key] for key in ("mcts_nodes", "mcts_iterations", "mcts_max_depth", "merge")},
            {"mcts_nodes": 20, "mcts_iterations": 20, "mcts_max_depth": 2, "merge": False},
        )

        # explicit arguments override the builder and search defaults
        captured.clear()
        shape = builder.add_shape_mesh(body=-1, mesh=box)
        with patch_sys_module("coacd", fake_coacd):
            builder.approximate_meshes(method="coacd", shape_indices=[shape], threshold=0.2, mcts_max_depth=1)
        self.assertEqual(captured["threshold"], 0.2)
        self.assertEqual(captured["mcts_max_depth"], 1)

    @requires("scipy")
    def test_mesh_approximation_coacd_limits_hull_vertices(self):
        """Limit each CoACD part to the source mesh's maxhullvert."""

        sphere = newton.Mesh.create_sphere(compute_normals=False, compute_uvs=False, compute_inertia=False)
        faces = sphere.indices.reshape(-1, 3)
        parts = [(sphere.vertices, faces), (sphere.vertices + 3.0, faces)]
        fake_coacd = SimpleNamespace(Mesh=lambda vertices, indices: None, run_coacd=lambda _mesh, **_kwargs: parts)
        builder = ModelBuilder()
        # Identical geometry with different limits must not share a cached decomposition.
        for maxhullvert in (8, 16):
            mesh = newton.Mesh(sphere.vertices, sphere.indices, compute_inertia=False, maxhullvert=maxhullvert)
            builder.add_shape_mesh(body=-1, mesh=mesh)
        with patch_sys_module("coacd", fake_coacd):
            builder.approximate_meshes(method="coacd", raise_on_failure=True)

        self.assertEqual(builder.shape_count, 4)
        for shape in range(builder.shape_count):
            mesh = builder.shape_source[shape]
            self.assertEqual(len(mesh.vertices), mesh.maxhullvert)

    @requires("coacd", "scipy")
    def test_mesh_approximation_coacd_is_repeatable(self):
        """Decompose a torus with CoACD into few accurate hulls, identically across runs."""
        # A torus is nonconvex, so CoACD's parallel tree search has several cuts to choose from.
        rings, sides = 32, 12
        u, v = np.meshgrid(
            np.linspace(0.0, 2.0 * np.pi, rings, endpoint=False),
            np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False),
            indexing="ij",
        )
        radius = 0.05 + 0.015 * np.cos(v)
        vertices = np.stack((radius * np.cos(u), radius * np.sin(u), 0.015 * np.sin(v)), axis=-1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(rings), np.arange(sides), indexing="ij")
        a, b = i * sides + j, (i + 1) % rings * sides + j
        c, d = (i + 1) % rings * sides + (j + 1) % sides, i * sides + (j + 1) % sides
        indices = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1)
        torus = newton.Mesh(vertices, indices, compute_inertia=False)

        def decompose():
            builder = ModelBuilder()
            builder.add_shape_mesh(body=-1, mesh=torus)
            builder.approximate_meshes(method="coacd", raise_on_failure=True)
            return builder.shape_source

        first = decompose()
        for _ in range(2):
            again = decompose()
            self.assertEqual(len(again), len(first))
            for part, expected in zip(again, first, strict=True):
                np.testing.assert_array_equal(part.vertices, expected.vertices)
                np.testing.assert_array_equal(part.indices, expected.indices)

        # A one-level cut search needs 20 to 66 parts for this torus; a two-level search needs 10 to 12.
        self.assertLessEqual(len(first), 16)

        from scipy.spatial import ConvexHull

        planes = [ConvexHull(part.vertices).equations for part in first]

        def outside_distance(points):
            """Return each point's largest plane distance to its nearest part, which is negative inside a part."""
            return np.min([(points @ eq[:, :3].T + eq[:, 3]).max(axis=1) for eq in planes], axis=0)

        rng = np.random.default_rng(0)
        samples = rng.uniform((-0.07, -0.07, -0.02), (0.07, 0.07, 0.02), (100000, 3))
        in_torus = (np.hypot(samples[:, 0], samples[:, 1]) - 0.05) ** 2 + samples[:, 2] ** 2 < 0.015**2
        in_parts = outside_distance(samples) <= 0.0
        self.assertGreater(np.sum(in_torus & in_parts) / np.sum(in_torus | in_parts), 0.9)
        # The parts leave the hole open.
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        hole = np.stack((0.025 * np.cos(angles), 0.025 * np.sin(angles), np.zeros_like(angles)), axis=-1)
        self.assertTrue(np.all(outside_distance(hole) > 0.0))

    @requires("scipy")
    def test_mesh_approximation_coacd_unavailable_falls_back_to_convex_hull(self):
        builder = ModelBuilder()
        box = newton.Mesh.create_box(
            1.0, 1.0, 1.0, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        shape = builder.add_shape_mesh(body=-1, mesh=box)
        with patch_sys_module("coacd", None), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            builder.approximate_meshes(method="coacd", shape_indices=[shape], threshold=0.5)
        # the documented threshold migration must keep working without coacd installed
        self.assertEqual(builder.shape_type[shape], newton.GeoType.CONVEX_MESH)

    def test_mesh_approximation_empty_convex_decomposition_raises(self):
        """Raise when a convex decomposition backend returns no parts."""

        mesh = newton.Mesh.create_box(
            1.0,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        for method in ("coacd", "vhacd"):
            with self.subTest(method=method):
                builder = ModelBuilder()
                shape = builder.add_shape_mesh(body=-1, mesh=mesh)
                module_name, fake_backend = self._make_fake_decomposition_backend(method, lambda _mesh, **_kwargs: [])
                with (
                    patch_sys_module(module_name, fake_backend),
                    self.assertRaisesRegex(RuntimeError, rf"Remeshing with method '{method}' failed"),
                ):
                    builder.approximate_meshes(method=method, shape_indices=[shape], raise_on_failure=True)

                self.assertEqual(builder.shape_type[shape], newton.GeoType.MESH)

    def test_mesh_approximation_empty_convex_decomposition_falls_back_per_shape(self):
        """Fall back only empty-result shapes while preserving successful decompositions."""

        empty_mesh = newton.Mesh.create_box(
            1.0,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        successful_mesh = newton.Mesh.create_box(
            2.0,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        for method in ("coacd", "vhacd"):
            with self.subTest(method=method):
                builder = ModelBuilder()
                empty_shape = builder.add_shape_mesh(body=-1, mesh=empty_mesh)
                successful_shape = builder.add_shape_mesh(body=-1, mesh=successful_mesh)
                fallback_meshes = []

                def fake_decompose(backend_mesh, _method=method, **_kwargs):
                    vertices = np.asarray(backend_mesh.vertices)
                    if np.isclose(np.ptp(vertices[:, 0]), 2.0):
                        return []
                    faces = np.asarray(backend_mesh.faces)
                    if _method == "coacd":
                        return [(vertices.copy(), faces.copy())]
                    return [{"vertices": vertices.copy(), "faces": faces.copy()}]

                def fake_convex_hull(mesh, _fallback_meshes=fallback_meshes, **_kwargs):
                    _fallback_meshes.append(mesh)
                    return mesh.copy()

                module_name, fake_backend = self._make_fake_decomposition_backend(method, fake_decompose)
                with (
                    patch_sys_module(module_name, fake_backend),
                    mock.patch("newton._src.sim.builder.remesh_mesh", side_effect=fake_convex_hull),
                    self.assertWarnsRegex(
                        UserWarning,
                        rf"Remeshing with method '{method}' failed for shape {empty_shape}.*Falling back to convex_hull",
                    ),
                ):
                    remeshed = builder.approximate_meshes(
                        method=method,
                        shape_indices=[empty_shape, successful_shape],
                    )

                self.assertEqual(remeshed, {empty_shape, successful_shape})
                self.assertEqual(builder.shape_type[empty_shape], newton.GeoType.CONVEX_MESH)
                self.assertEqual(builder.shape_type[successful_shape], newton.GeoType.CONVEX_MESH)
                self.assertEqual(fallback_meshes, [empty_mesh])

    @requires("scipy")
    def test_mesh_approximation_empty_convex_decomposition_reaches_bounding_box_fallback(self):
        """Recover an oriented box when a failed remesh can still be bounded by an unrestricted hull."""

        box = newton.Mesh.create_box(
            1.0,
            2.0,
            3.0,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        pose = wp.transform(wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi / 4.0))
        mesh = newton.Mesh(transform_points(box.vertices, pose), box.indices, compute_inertia=False)
        for method in ("coacd", "vhacd"):
            with self.subTest(method=method):
                builder = ModelBuilder()
                shape = builder.add_shape_mesh(body=-1, mesh=mesh)
                module_name, fake_backend = self._make_fake_decomposition_backend(method, lambda _mesh, **_kwargs: [])
                with (
                    patch_sys_module(module_name, fake_backend),
                    mock.patch("newton._src.sim.builder.remesh_mesh", side_effect=RuntimeError("qhull failed")),
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.simplefilter("always")
                    remeshed = builder.approximate_meshes(method=method, shape_indices=[shape])

                self.assertEqual(len(caught), 2)
                self.assertRegex(str(caught[0].message), "the backend returned no convex parts")
                self.assertRegex(str(caught[1].message), "Falling back to bounding_box")
                self.assertEqual(remeshed, {shape})
                self.assertEqual(builder.shape_type[shape], newton.GeoType.BOX)
                self.assertIsNone(builder.shape_source[shape])
                np.testing.assert_allclose(np.sort(builder.shape_scale[shape]), [1.0, 2.0, 3.0], rtol=1e-5)

    @requires("scipy")
    def test_mesh_approximation_ignores_non_mesh_shapes(self):
        builder = ModelBuilder()
        box_prim = builder.add_shape_box(body=-1)
        mesh = newton.Mesh.create_box(
            1.0, 1.0, 1.0, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        mesh_shape = builder.add_shape_mesh(body=-1, mesh=mesh)
        remeshed = builder.approximate_meshes(method="convex_hull", shape_indices=[box_prim, mesh_shape])
        self.assertEqual(remeshed, {mesh_shape})
        self.assertEqual(builder.shape_type[box_prim], newton.GeoType.BOX)
        self.assertEqual(builder.shape_type[mesh_shape], newton.GeoType.CONVEX_MESH)
        self.assertEqual(
            builder.approximate_meshes(method="bounding_box", shape_indices=[box_prim, mesh_shape]), {mesh_shape}
        )
        self.assertEqual(builder.shape_type[box_prim], newton.GeoType.BOX)
        self.assertEqual(builder.shape_type[mesh_shape], newton.GeoType.BOX)

    @requires("scipy")
    def test_bounding_box_approximation_of_shared_meshes(self):
        """Shapes sharing a mesh get the same boxes as shapes approximated one at a time."""
        mesh = newton.Mesh.create_cylinder(0.2, 0.5, compute_inertia=False)
        scales = ((1.0, 1.0, 1.0), (1.0, 2.0, 0.5), (1.0, 1.0, 1.0), (1.0, 2.0, 0.5))
        xforms = [wp.transform(wp.vec3(float(i), 0.0, 0.0), wp.quat_rpy(0.1 * i, 0.2, 0.3)) for i in range(4)]

        def build():
            builder = ModelBuilder()
            return builder, [
                builder.add_shape_mesh(body=-1, mesh=mesh, xform=xform, scale=scale)
                for xform, scale in zip(xforms, scales, strict=True)
            ]

        shared, shapes = build()
        self.assertEqual(shared.approximate_meshes(method="bounding_box", shape_indices=shapes), set(shapes))
        separate, _ = build()
        for shape in shapes:
            separate.approximate_meshes(method="bounding_box", shape_indices=[shape])
        for shape in shapes:
            self.assertEqual(shared.shape_type[shape], newton.GeoType.BOX)
            np.testing.assert_array_equal(np.asarray(shared.shape_scale[shape]), separate.shape_scale[shape])
            np.testing.assert_array_equal(np.asarray(shared.shape_transform[shape]), separate.shape_transform[shape])
        self.assertIsNot(shared.shape_scale[0], shared.shape_scale[2])

    @requires("scipy")
    def test_mesh_approximation_convex_hull_failure_falls_back_to_bounding_box(self):
        """Fall back to a bounding box when convex hull construction fails."""
        builder = ModelBuilder()
        box = newton.Mesh.create_box(
            1.0, 1.0, 1.0, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        shape = builder.add_shape_mesh(body=-1, mesh=box)
        with (
            mock.patch("newton._src.sim.builder.remesh_mesh", side_effect=RuntimeError("qhull failed")),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            builder.approximate_meshes(method="convex_hull", shape_indices=[shape])
        self.assertEqual(builder.shape_type[shape], newton.GeoType.BOX)
        self.assertIsNone(builder.shape_source[shape])

    def test_mesh_approximation_falls_back_to_bounding_box_without_scipy(self):
        """Bound the scaled vertices when both remeshing and the oriented fit lack a backend."""
        box = newton.Mesh.create_box(
            1.0, 1.0, 1.0, duplicate_vertices=False, compute_normals=False, compute_uvs=False, compute_inertia=False
        )
        builder = ModelBuilder()
        with (
            patch_sys_module("scipy.spatial", None),
            patch_sys_module("fast_simplification", None),
            patch_sys_module("alphashape", None),
        ):
            shape = builder.add_shape_mesh(body=-1, mesh=box)
            with self.assertRaises(ModuleNotFoundError):
                builder.approximate_meshes("bounding_box", shape_indices=[shape])

            for method in ("convex_hull", "quadratic", "alphashape"):
                with self.subTest(method=method):
                    shape = builder.add_shape_mesh(body=-1, mesh=box, scale=(2.0, 3.0, 4.0))
                    with self.assertRaisesRegex(RuntimeError, method):
                        builder.approximate_meshes(method, shape_indices=[shape], raise_on_failure=True)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", newton.NewtonWarning)
                        remeshed = builder.approximate_meshes(method, shape_indices=[shape])
                    self.assertEqual([w.category for w in caught], [newton.NewtonWarning] * 2)
                    self.assertIn("Falling back to bounding_box", str(caught[0].message))
                    self.assertRegex(str(caught[1].message), r"convex hull.*scipy\.spatial.*axis-aligned box")
                    self.assertEqual(caught[1].filename, __file__)
                    self.assertEqual(remeshed, {shape})
                    self.assertEqual(builder.shape_type[shape], newton.GeoType.BOX)
                    self.assertIsNone(builder.shape_source[shape])
                    np.testing.assert_allclose(builder.shape_scale[shape], [2.0, 3.0, 4.0])
                    np.testing.assert_allclose(builder.shape_transform[shape], wp.transform_identity())

    def test_mesh_approximation_convex_decomposition_preserves_visual_properties(self):
        builder = ModelBuilder()
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="approx_attr",
                frequency=newton.Model.AttributeFrequency.SHAPE,
                dtype=wp.float32,
            )
        )
        mesh = newton.Mesh.create_box(
            1.0,
            1.0,
            1.0,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        shape_color = (0.7, 0.2, 0.9)
        shape_label = "mesh_decomp"
        shape_attr = 2.5
        shape = builder.add_shape_mesh(
            body=-1,
            mesh=mesh,
            color=shape_color,
            label=shape_label,
            custom_attributes={"approx_attr": shape_attr},
        )

        class FakeCoacdMesh:
            def __init__(self, vertices, faces):
                self.vertices = vertices
                self.faces = faces

        fake_coacd = SimpleNamespace(
            Mesh=FakeCoacdMesh,
            run_coacd=lambda _mesh, **_kwargs: [
                (mesh.vertices.copy(), mesh.indices.copy()),
                (mesh.vertices.copy(), mesh.indices.copy()),
            ],
        )

        with patch_sys_module("coacd", fake_coacd):
            builder.approximate_meshes(method="coacd", shape_indices=[shape], raise_on_failure=True)

        extra_shape = shape + 1
        self.assertEqual(builder.shape_type[extra_shape], newton.GeoType.CONVEX_MESH)
        self.assertEqual(builder.shape_label[extra_shape], f"{shape_label}_convex_1")
        np.testing.assert_allclose(
            np.asarray(builder.shape_color[extra_shape], dtype=np.float32),
            shape_color,
            atol=1e-6,
            rtol=1e-6,
        )

        model = builder.finalize(device="cpu")
        self.assertAlmostEqual(model.approx_attr.numpy()[extra_shape], shape_attr, places=6)

    def test_mesh_approximation_convex_decomposition_splits_disconnected_components(self):
        """Split disconnected components before convex decomposition."""

        def cube(offset=(0.0, 0.0, 0.0), start=0):
            vertices = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
                dtype=np.float32,
            )
            vertices += np.asarray(offset, dtype=np.float32)
            faces = np.array(
                [
                    [0, 1, 2],
                    [0, 2, 3],
                    [4, 6, 5],
                    [4, 7, 6],
                    [1, 5, 6],
                    [1, 6, 2],
                    [0, 3, 7],
                    [0, 7, 4],
                    [3, 2, 6],
                    [3, 6, 7],
                    [0, 4, 5],
                    [0, 5, 1],
                ],
                dtype=np.int32,
            )
            return vertices, faces + start

        vertices_a, faces_a = cube()
        vertices_b, faces_b = cube(offset=(3.0, 0.0, 0.0), start=len(vertices_a))
        vertices = np.concatenate((vertices_a, vertices_b), axis=0)
        mesh = newton.Mesh(
            vertices,
            np.concatenate((faces_a, faces_b), axis=0).flatten(),
            normals=np.ones_like(vertices),
            uvs=np.ones((len(vertices), 2), dtype=np.float32),
            compute_inertia=False,
        )

        class FakeBackendMesh:
            def __init__(self, vertices, faces):
                self.vertices = vertices
                self.faces = faces

        for method in ("coacd", "vhacd"):
            with self.subTest(method=method):
                builder = ModelBuilder()
                shape = builder.add_shape_mesh(body=-1, mesh=mesh, label="disconnected")
                calls = []

                def fake_decompose(backend_mesh, _backend_method=method, _calls=calls, **_kwargs):
                    _calls.append((len(backend_mesh.vertices), len(backend_mesh.faces)))
                    vertices = np.asarray(backend_mesh.vertices).copy()
                    faces = np.asarray(backend_mesh.faces).copy()
                    if _backend_method == "coacd":
                        return [(vertices, faces)]
                    return [{"vertices": vertices, "faces": faces}]

                if method == "coacd":
                    fake_backend = SimpleNamespace(Mesh=FakeBackendMesh, run_coacd=fake_decompose)
                else:
                    fake_backend = SimpleNamespace(
                        Trimesh=FakeBackendMesh,
                        decomposition=SimpleNamespace(convex_decomposition=fake_decompose),
                    )

                module_name = "coacd" if method == "coacd" else "trimesh"
                with patch_sys_module(module_name, fake_backend):
                    builder.approximate_meshes(method=method, shape_indices=[shape], raise_on_failure=True)

                self.assertEqual(calls, [(8, 12), (8, 12)])
                self.assertEqual(builder.shape_count, 2)
                self.assertEqual(builder.shape_type[0], newton.GeoType.CONVEX_MESH)
                self.assertEqual(builder.shape_type[1], newton.GeoType.CONVEX_MESH)
                centers_x = sorted(float(np.mean(source.vertices[:, 0])) for source in builder.shape_source)
                np.testing.assert_allclose(centers_x, [0.5, 3.5], atol=1e-6, rtol=1e-6)
                for source in builder.shape_source:
                    self.assertIsNone(source.normals)
                    self.assertIsNone(source.uvs)

    def test_mesh_approximation_convex_decomposition_keeps_coincident_vertices_connected(self):
        """Keep duplicated seam vertices in one decomposition component."""

        mesh = newton.Mesh.create_box(1.0)
        self.assertEqual(len(mesh.vertices), 24)

        class FakeBackendMesh:
            def __init__(self, vertices, faces):
                self.vertices = vertices
                self.faces = faces

        for method in ("coacd", "vhacd"):
            with self.subTest(method=method):
                builder = ModelBuilder()
                shape = builder.add_shape_mesh(body=-1, mesh=mesh)
                calls = []

                def fake_decompose(backend_mesh, _backend_method=method, _calls=calls, **_kwargs):
                    _calls.append((len(backend_mesh.vertices), len(backend_mesh.faces)))
                    vertices = np.asarray(backend_mesh.vertices).copy()
                    faces = np.asarray(backend_mesh.faces).copy()
                    if _backend_method == "coacd":
                        return [(vertices, faces)]
                    return [{"vertices": vertices, "faces": faces}]

                if method == "coacd":
                    fake_backend = SimpleNamespace(Mesh=FakeBackendMesh, run_coacd=fake_decompose)
                    module_name = "coacd"
                else:
                    fake_backend = SimpleNamespace(
                        Trimesh=FakeBackendMesh,
                        decomposition=SimpleNamespace(convex_decomposition=fake_decompose),
                    )
                    module_name = "trimesh"

                with patch_sys_module(module_name, fake_backend):
                    builder.approximate_meshes(method=method, shape_indices=[shape], raise_on_failure=True)

                self.assertEqual(calls, [(8, 12)])
                self.assertEqual(builder.shape_count, 1)

    def test_mesh_approximation_convex_decomposition_preserves_shape_settings(self):
        """Preserve source settings without adding mass to extra convex parts."""

        class FakeCoacdMesh:
            def __init__(self, vertices, faces):
                self.vertices = vertices
                self.faces = faces

        def fake_decompose(backend_mesh, **_kwargs):
            vertices = np.asarray(backend_mesh.vertices)
            faces = np.asarray(backend_mesh.faces)
            return [(vertices.copy(), faces.copy()), (vertices.copy(), faces.copy())]

        fake_coacd = SimpleNamespace(Mesh=FakeCoacdMesh, run_coacd=fake_decompose)
        mesh = newton.Mesh.create_box(
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
        )

        for collision_filter_parent in (False, True):
            with self.subTest(collision_filter_parent=collision_filter_parent):
                builder = ModelBuilder()
                parent = builder.add_link()
                child = builder.add_link()
                joint_free = builder.add_joint_free(parent=-1, child=parent)
                joint_child = builder.add_joint_revolute(parent=parent, child=child, axis=(0.0, 0.0, 1.0))
                builder.add_articulation([joint_free, joint_child])
                parent_shape = builder.add_shape_sphere(body=parent, radius=0.1)
                cfg = ModelBuilder.ShapeConfig(
                    density=4.0,
                    ke=321.0,
                    kd=32.0,
                    mu=0.4,
                    gap=0.123,
                    collision_group=7,
                    collision_filter_parent=collision_filter_parent,
                    force_sdf=True,
                )
                shape = builder.add_shape_mesh(body=child, mesh=mesh, cfg=cfg)
                body_mass = builder.body_mass[child]

                with patch_sys_module("coacd", fake_coacd):
                    builder.approximate_meshes(method="coacd", shape_indices=[shape], raise_on_failure=True)

                extra_shape = shape + 1
                self.assertAlmostEqual(builder.body_mass[child], body_mass)
                self.assertEqual(builder.shape_flags[extra_shape], builder.shape_flags[shape])
                self.assertEqual(builder.shape_gap[extra_shape], builder.shape_gap[shape])
                self.assertEqual(builder.shape_collision_group[extra_shape], builder.shape_collision_group[shape])
                self.assertEqual(builder.shape_material_ke[extra_shape], builder.shape_material_ke[shape])
                self.assertEqual(builder.shape_material_kd[extra_shape], builder.shape_material_kd[shape])
                self.assertEqual(builder.shape_material_mu[extra_shape], builder.shape_material_mu[shape])
                self.assertEqual(builder.shape_force_sdf[extra_shape], builder.shape_force_sdf[shape])
                self.assertNotIsInstance(builder._shape_collision_filter_pairs, list)  # pyright: ignore[reportPrivateUsage]

                filter_pairs = {tuple(sorted(pair)) for pair in builder.shape_collision_filter_pairs}
                self.assertNotIn(tuple(sorted((shape, extra_shape))), filter_pairs)
                parent_pair = tuple(sorted((parent_shape, extra_shape)))
                self.assertEqual(parent_pair in filter_pairs, collision_filter_parent)

    def test_mesh_approximation_convex_decomposition_preserves_filters_between_generated_parts(self):
        """Preserve source filters between every generated convex part."""

        class FakeCoacdMesh:
            def __init__(self, vertices, faces):
                self.vertices = vertices
                self.faces = faces

        def fake_decompose(backend_mesh, **_kwargs):
            vertices = np.asarray(backend_mesh.vertices)
            faces = np.asarray(backend_mesh.faces)
            return [(vertices.copy(), faces.copy()), (vertices.copy(), faces.copy())]

        fake_coacd = SimpleNamespace(Mesh=FakeCoacdMesh, run_coacd=fake_decompose)
        mesh = newton.Mesh.create_box(
            0.5,
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
        )
        builder = ModelBuilder()
        body_a = builder.add_body()
        body_b = builder.add_body()
        shape_a = builder.add_shape_mesh(body=body_a, mesh=mesh, label="mesh_a")
        shape_b = builder.add_shape_mesh(body=body_b, mesh=mesh, label="mesh_b")
        builder.add_shape_collision_filter_pair(shape_a, shape_b)

        with patch_sys_module("coacd", fake_coacd):
            builder.approximate_meshes(method="coacd", shape_indices=[shape_a, shape_b], raise_on_failure=True)

        parts_a = (shape_a, builder.shape_label.index("mesh_a_convex_1"))
        parts_b = (shape_b, builder.shape_label.index("mesh_b_convex_1"))
        filter_pairs = {tuple(sorted(pair)) for pair in builder.shape_collision_filter_pairs}
        for part_a in parts_a:
            for part_b in parts_b:
                self.assertIn(tuple(sorted((part_a, part_b))), filter_pairs)

    def test_approximate_meshes_collision_filter_child_bodies(self):
        def normalize_pair(a, b):
            return (min(a, b), max(a, b))

        def get_filter_set(builder):
            return {normalize_pair(a, b) for a, b in builder.shape_collision_filter_pairs}

        builder = ModelBuilder()

        # Create a chain of 3 bodies (like an articulation)
        body0 = builder.add_link()
        body1 = builder.add_link()
        body2 = builder.add_link()

        # Add initial shapes to each body (like mesh shapes before decomposition)
        shape0_initial = builder.add_shape_sphere(body=body0, radius=0.1)
        shape1_initial = builder.add_shape_sphere(body=body1, radius=0.1)
        shape2_initial = builder.add_shape_sphere(body=body2, radius=0.1)

        # Create joints (establishes parent->child relationships)
        # body0 is parent of body1, body1 is parent of body2
        joint_free = builder.add_joint_free(parent=-1, child=body0)
        joint0 = builder.add_joint_revolute(parent=body0, child=body1, axis=(0, 0, 1))
        joint1 = builder.add_joint_revolute(parent=body1, child=body2, axis=(0, 0, 1))
        builder.add_articulation(joints=[joint_free, joint0, joint1])

        # At this point, initial shapes should be filtered between adjacent bodies
        filter_set = get_filter_set(builder)
        self.assertIn(
            normalize_pair(shape0_initial, shape1_initial),
            filter_set,
            "Initial body0-body1 shapes should be filtered",
        )
        self.assertIn(
            normalize_pair(shape1_initial, shape2_initial),
            filter_set,
            "Initial body1-body2 shapes should be filtered",
        )

        # Now simulate what approximate_meshes() does: add additional shapes to bodies
        # after joints are already created (like convex decomposition adding multiple parts)
        shape0_extra1 = builder.add_shape_box(body=body0, hx=0.1, hy=0.1, hz=0.1)
        shape0_extra2 = builder.add_shape_capsule(body=body0, radius=0.05, half_height=0.1)
        shape1_extra1 = builder.add_shape_box(body=body1, hx=0.1, hy=0.1, hz=0.1)

        filter_set = get_filter_set(builder)

        # Verify: new body0 shapes should filter with ALL body1 shapes (including initial)
        for parent_shape in [shape0_extra1, shape0_extra2]:
            for child_shape in [shape1_initial, shape1_extra1]:
                expected_pair = normalize_pair(parent_shape, child_shape)
                self.assertIn(
                    expected_pair,
                    filter_set,
                    f"New parent body0 shape {parent_shape} should filter with body1 shape {child_shape}",
                )

        # Verify: new body1 shapes should filter with ALL body0 shapes (parent)
        for child_shape in [shape1_extra1]:
            for parent_shape in [shape0_initial, shape0_extra1, shape0_extra2]:
                expected_pair = normalize_pair(parent_shape, child_shape)
                self.assertIn(
                    expected_pair,
                    filter_set,
                    f"New body1 shape {child_shape} should filter with parent body0 shape {parent_shape}",
                )

        # Verify: new body1 shapes should filter with ALL body2 shapes (child)
        for parent_shape in [shape1_extra1]:
            expected_pair = normalize_pair(parent_shape, shape2_initial)
            self.assertIn(
                expected_pair,
                filter_set,
                f"New body1 shape {parent_shape} should filter with child body2 shape {shape2_initial}",
            )

    def test_shape_gap_negative_warning(self):
        """Test that a warning is raised when shape gap < 0."""
        builder = ModelBuilder()
        body = builder.add_body(mass=1.0)

        # Create a shape with negative gap (should trigger warning)
        cfg = ModelBuilder.ShapeConfig()
        cfg.margin = 0.01
        cfg.gap = -0.005  # Negative gap
        builder.add_shape_sphere(body=body, radius=0.5, cfg=cfg, label="bad_sphere")

        # Should warn about gap < 0
        with self.assertWarns(UserWarning) as cm:
            builder.finalize()

        warning_msg = str(cm.warning)
        self.assertIn("gap < 0", warning_msg)
        self.assertIn("bad_sphere", warning_msg)
        self.assertIn("missed collisions", warning_msg)

    def test_shape_gap_non_negative_no_warning(self):
        """Test that no warning is raised when shape gap >= 0."""
        builder = ModelBuilder()
        body = builder.add_body(mass=1.0)

        # Create a shape with non-negative gap (should not trigger warning)
        cfg = ModelBuilder.ShapeConfig()
        cfg.margin = 0.005
        cfg.gap = 0.01
        builder.add_shape_sphere(body=body, radius=0.5, cfg=cfg)

        # Should NOT warn
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            builder.finalize()
            gap_warnings = [warning for warning in w if "gap < 0" in str(warning.message)]
            self.assertEqual(len(gap_warnings), 0, "Unexpected warning about gap < 0")

    def test_shape_gap_warning_multiple_shapes(self):
        """Test that the warning correctly reports multiple shapes with gap < 0."""
        builder = ModelBuilder()
        body = builder.add_body(mass=1.0)

        # Create multiple shapes with negative gap
        cfg_bad = ModelBuilder.ShapeConfig()
        cfg_bad.margin = 0.02
        cfg_bad.gap = -0.01

        builder.add_shape_sphere(body=body, radius=0.5, cfg=cfg_bad, label="sphere1")
        builder.add_shape_box(body=body, hx=0.5, hy=0.5, hz=0.5, cfg=cfg_bad, label="box1")

        # One good shape that should not be in the warning
        cfg_good = ModelBuilder.ShapeConfig()
        cfg_good.margin = 0.005
        cfg_good.gap = 0.01
        builder.add_shape_capsule(body=body, radius=0.2, half_height=0.5, cfg=cfg_good, label="good_capsule")

        with self.assertWarns(UserWarning) as cm:
            builder.finalize()

        warning_msg = str(cm.warning)
        self.assertIn("2 shape(s)", warning_msg)
        self.assertIn("sphere1", warning_msg)
        self.assertIn("box1", warning_msg)
        self.assertNotIn("good_capsule", warning_msg)

    def test_collision_filter_pairs_canonical_order(self):
        """Test that collision filter pairs are stored in canonical order (s1 < s2)."""
        builder = ModelBuilder()

        # Create a body with multiple shapes
        body = builder.add_body()
        shape0 = builder.add_shape_sphere(body=body, radius=0.5)
        shape1 = builder.add_shape_box(body=body, hx=1.0, hy=1.0, hz=1.0)
        shape2 = builder.add_shape_capsule(body=body, radius=0.3, half_height=1.0)

        # Add collision filter pairs in non-canonical order to test normalization
        builder.shape_collision_filter_pairs.append((shape1, shape0))  # reversed order
        builder.shape_collision_filter_pairs.append((shape0, shape2))  # correct order
        builder.shape_collision_filter_pairs.append((shape2, shape1))  # reversed order

        # Finalize the model
        model = builder.finalize()

        # Verify all collision filter pairs are in canonical order (s1 < s2)
        for s1, s2 in model.shape_collision_filter_pairs:
            self.assertLess(s1, s2, f"Collision filter pair ({s1}, {s2}) is not in canonical order")

        # Verify we have the expected pairs (should be normalized to canonical order)
        self.assertIn((shape0, shape1), model.shape_collision_filter_pairs)
        self.assertIn((shape0, shape2), model.shape_collision_filter_pairs)
        self.assertIn((shape1, shape2), model.shape_collision_filter_pairs)

    def test_replicated_same_body_filters_are_inherent(self):
        """Keep replicated same-body collision filters out of explicit pair storage."""

        source = ModelBuilder()
        body = source.add_body()
        for _ in range(8):
            source.add_shape_box(body)

        builder = ModelBuilder()
        builder.replicate(source, 16)

        self.assertEqual(len(builder._shape_collision_filter_pairs), 0)  # pyright: ignore[reportPrivateUsage]

        model = builder.finalize(device="cpu")
        self.assertEqual(model.shape_collision_filter_pairs, set())
        self.assertEqual(model.shape_contact_pair_count, 0)

    def test_heterogeneous_world_contact_template_tracks_body_topology(self):
        """Keep cached world contact pairs isolated by body attachment topology."""

        same_body = ModelBuilder()
        body = same_body.add_body()
        same_body.add_shape_box(body=body)
        same_body.add_shape_box(body=body)

        different_bodies = ModelBuilder()
        body_a = different_bodies.add_body()
        body_b = different_bodies.add_body()
        different_bodies.add_shape_box(body=body_a)
        different_bodies.add_shape_box(body=body_b)

        for worlds, expected_pairs in (
            ((same_body, different_bodies), {(2, 3)}),
            ((different_bodies, same_body), {(0, 1)}),
        ):
            with self.subTest(worlds=worlds):
                builder = ModelBuilder()
                for world in worlds:
                    builder.add_world(world)

                model = builder.finalize(device="cpu")
                contact_pairs = {tuple(pair) for pair in model.shape_contact_pairs.numpy()}
                self.assertEqual(contact_pairs, expected_pairs)

    def test_world_contact_pairs_with_out_of_world_body_attachment(self):
        """Preserve contacts when a world's shape references a global body."""

        builder = ModelBuilder()
        global_body = builder.add_body()

        builder.begin_world()
        builder.add_shape_box(body=-1)
        builder.add_shape_box(body=-1)
        builder.end_world()

        builder.begin_world()
        shape_a = builder.add_shape_box(body=global_body)
        shape_b = builder.add_shape_box(body=-1)
        builder.end_world()

        model = builder.finalize(device="cpu")
        contact_pairs = {tuple(pair) for pair in model.shape_contact_pairs.numpy()}
        self.assertEqual(contact_pairs, {(shape_a, shape_b)})

    def test_large_replicated_collision_filter_pairs_are_read_only_and_preserve_contacts(self):
        """Keep large replicated filters compact and read-only while preserving contacts."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.shape_collision_filter_pairs.append((shape0, shape1))

        builder = ModelBuilder()
        ground = builder.add_ground_plane()
        builder.replicate(robot, 3)

        builder_filters = builder._shape_collision_filter_pairs  # pyright: ignore[reportPrivateUsage]
        self.assertNotIsInstance(builder_filters, list)
        self.assertEqual(list(builder_filters), [(1, 2), (3, 4), (5, 6)])

        model = builder.finalize()

        filters = model.shape_collision_filter_pairs
        self.assertIsInstance(filters, AbstractSet)
        self.assertNotIsInstance(filters, set)
        self.assertIn((1, 2), filters)
        self.assertIn((3, 4), filters)
        self.assertIn((5, 6), filters)
        expected_filters = {(1, 2), (3, 4), (5, 6)}
        self.assertEqual(filters, expected_filters)
        self.assertEqual(filters | {(ground, 1)}, expected_filters | {(ground, 1)})
        with self.assertRaises(AttributeError):
            filters.add((ground, 1))
        self.assertNotIn((ground, 1), model.shape_collision_filter_pairs)
        with self.assertRaises(AttributeError):
            model.shape_collision_filter_pairs = set()
        self.assertEqual(model.shape_collision_filter_pairs, expected_filters)

        shape_contact_pairs = model.shape_contact_pairs
        assert shape_contact_pairs is not None
        contact_pairs = {tuple(pair) for pair in shape_contact_pairs.numpy()}
        self.assertEqual(contact_pairs, {(ground, 1), (ground, 2), (ground, 3), (ground, 4), (ground, 5), (ground, 6)})

    def test_collision_filter_in_place_mutation_is_rejected(self):
        """Reject augmented assignment on finalized-model collision filters."""

        def union(model: newton.Model) -> None:
            model.shape_collision_filter_pairs |= {(0, 1)}

        def intersection(model: newton.Model) -> None:
            model.shape_collision_filter_pairs &= {(0, 1)}

        def difference(model: newton.Model) -> None:
            model.shape_collision_filter_pairs -= {(0, 1)}

        def symmetric_difference(model: newton.Model) -> None:
            model.shape_collision_filter_pairs ^= {(0, 1)}

        for mutation in (union, intersection, difference, symmetric_difference):
            with self.subTest(mutation=mutation.__name__):
                model = ModelBuilder().finalize(device="cpu")
                filters = model.shape_collision_filter_pairs
                with self.assertRaises(AttributeError):
                    mutation(model)

                self.assertIs(model.shape_collision_filter_pairs, filters)

    def test_builder_collision_filter_pairs_preserve_list_api(self):
        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.add_shape_collision_filter_pair(shape0, shape1)

        builder = ModelBuilder()
        builder.replicate(robot, 2)
        builder.add_shape_collision_filter_pair(0, 2)

        filters = builder.shape_collision_filter_pairs
        self.assertIsInstance(filters, list)
        self.assertEqual(filters, [(0, 1), (2, 3), (0, 2)])
        self.assertEqual(filters.copy(), filters)
        self.assertEqual(filters + [(1, 3)], [(0, 1), (2, 3), (0, 2), (1, 3)])  # noqa: RUF005

    def test_builder_collision_filter_pairs_accept_reassigned_lists(self):
        source = ModelBuilder()
        body0 = source.add_body()
        shape0 = source.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = source.add_body()
        shape1 = source.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        source_filters = [(shape0, shape1)]
        source.shape_collision_filter_pairs = source_filters
        self.assertIs(source.shape_collision_filter_pairs, source_filters)

        builder = ModelBuilder()
        destination_filters: list[tuple[int, int]] = []
        builder.shape_collision_filter_pairs = destination_filters
        builder.add_builder(source)
        self.assertIs(builder.shape_collision_filter_pairs, destination_filters)
        self.assertEqual(destination_filters, [(shape0, shape1)])

        model = builder.finalize()
        self.assertEqual(model.shape_collision_filter_pairs, {(shape0, shape1)})

    def test_add_builder_collision_filter_template_cache_tracks_mutations(self):
        """Source-builder filter cache should invalidate when pair contents change."""

        source = ModelBuilder()
        body0 = source.add_body()
        shape0 = source.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = source.add_body()
        shape1 = source.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        body2 = source.add_body()
        shape2 = source.add_shape_box(body=body2, hx=0.5, hy=0.5, hz=0.5)
        source.add_shape_collision_filter_pair(shape0, shape1)

        builder = ModelBuilder()
        builder.add_builder(source)
        source.add_shape_collision_filter_pair(shape0, shape2)
        builder.add_builder(source)

        self.assertIn((0, 1), builder.shape_collision_filter_pairs)
        self.assertIn((3, 4), builder.shape_collision_filter_pairs)
        self.assertIn((3, 5), builder.shape_collision_filter_pairs)

    def test_compact_replicated_collision_filters_allow_residual_filters(self):
        """Residual global filters should work with compact contact-pair generation."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.shape_collision_filter_pairs.append((shape0, shape1))

        builder = ModelBuilder()
        ground = builder.add_ground_plane()
        builder.replicate(robot, 3)

        # Match robot examples that add one non-block global/local filter per
        # replicated world. The compact block path should handle these residual
        # filters while generating contact pairs.
        builder.add_shape_collision_filter_pair(ground, 1)
        builder.add_shape_collision_filter_pair(ground, 3)
        builder.add_shape_collision_filter_pair(ground, 5)

        with mock.patch.object(
            builder,
            "_build_shape_collision_filter_packed",
            wraps=builder._build_shape_collision_filter_packed,  # pyright: ignore[reportPrivateUsage]
        ) as build_filters:
            model = builder.finalize()
        build_filters.assert_called_once()

        filters = model.shape_collision_filter_pairs
        self.assertIsInstance(filters, AbstractSet)
        self.assertNotIsInstance(filters, set)
        self.assertIn((1, 2), filters)
        self.assertIn((ground, 1), filters)

        shape_contact_pairs = model.shape_contact_pairs
        assert shape_contact_pairs is not None
        contact_pairs = {tuple(pair) for pair in shape_contact_pairs.numpy()}
        self.assertEqual(contact_pairs, {(ground, 2), (ground, 4), (ground, 6)})

        builder.shape_collision_filter_pairs.append((ground, 2))
        self.assertNotIn((ground, 2), filters)

    def test_compact_replicated_collision_filters_roundtrip_viewer_file(self):
        """Restore compact filters through the read-only public set view."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.shape_collision_filter_pairs.append((shape0, shape1))

        builder = ModelBuilder()
        ground = builder.add_ground_plane()
        builder.replicate(robot, 2)
        builder.add_shape_collision_filter_pair(ground, 1)

        model = builder.finalize(device="cpu")
        expected_filters = {(1, 2), (3, 4), (ground, 1)}

        serialized = cast(Mapping[str, Any], pointer_as_key({"model": model}, format_type="json"))
        deserialized = depointer_as_key(serialized, format_type="json")
        deserialized_model = cast(Mapping[str, Any], cast(Mapping[str, Any], deserialized)["model"])
        restored_model = newton.Model(device="cpu")
        transfer_to_model(deserialized_model, restored_model)

        self.assertIsInstance(restored_model.shape_collision_filter_pairs, AbstractSet)
        self.assertNotIsInstance(restored_model.shape_collision_filter_pairs, set)
        self.assertEqual(restored_model.shape_collision_filter_pairs, expected_filters)

    def test_collision_filter_array_queries_match_set(self):
        """Packed-array membership and broad-phase pairs must match the public set."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.add_shape_collision_filter_pair(shape0, shape1)

        builder = ModelBuilder()
        ground = builder.add_ground_plane()
        builder.replicate(robot, 4)
        builder.add_shape_collision_filter_pair(ground, 1)

        model = builder.finalize()

        broad_phase_pairs = model.shape_collision_filter_pairs_array()
        self.assertEqual(broad_phase_pairs.shape, (5, 2))
        pair_list = [tuple(pair) for pair in broad_phase_pairs.tolist()]
        self.assertEqual(pair_list, sorted(pair_list))

        self.assertTrue(model.shape_collision_filter_contains(1, 2))
        self.assertTrue(model.shape_collision_filter_contains(2, 1))
        self.assertTrue(model.shape_collision_filter_contains(ground, 1))
        self.assertFalse(model.shape_collision_filter_contains(ground, 2))
        # NumPy integer indices (e.g. from .numpy() arrays) must not overflow
        # the packed pair code.
        self.assertTrue(model.shape_collision_filter_contains(np.int32(1), np.int32(2)))
        self.assertTrue(model.shape_collision_filter_contains(1, np.int32(2)))
        with self.assertRaises(TypeError):
            model.shape_collision_filter_contains("1", 2)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            model.shape_collision_filter_contains(1.0, 2)  # pyright: ignore[reportArgumentType]

        # The canonical array aliases internal state and must be read-only.
        with self.assertRaises(ValueError):
            broad_phase_pairs[0, 0] = 5

        candidates = np.array([[1, 2], [2, 1], [ground, 1], [ground, 2], [3, 4]], dtype=np.int32)
        mask = model.shape_collision_filter_mask(candidates)
        self.assertEqual(mask.tolist(), [True, True, True, False, True])
        unsigned_mask = model.shape_collision_filter_mask(np.array([[1, 2], [ground, 2]], dtype=np.uint32))
        self.assertEqual(unsigned_mask.tolist(), [True, False])
        with self.assertRaises(TypeError):
            model.shape_collision_filter_mask(candidates.astype(np.float64))
        with self.assertRaises(TypeError):
            model.shape_collision_filter_mask(candidates.astype(str))

        self.assertEqual(set(pair_list), set(model.shape_collision_filter_pairs))

    def test_mixed_replicated_and_global_builder_filters_preserve_contacts(self):
        """Blocks without a world (global add_builder) must not disable the fast path."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.add_shape_collision_filter_pair(shape0, shape1)

        builder = ModelBuilder()
        builder.add_builder(robot)  # global world: filter block without world assignment
        builder.replicate(robot, 2)

        model = builder.finalize()

        self.assertEqual(set(model.shape_collision_filter_pairs), {(0, 1), (2, 3), (4, 5)})
        contact_pairs = {tuple(pair) for pair in model.shape_contact_pairs.numpy()}
        expected = {(g, s) for g in (0, 1) for s in (2, 3, 4, 5)}
        self.assertEqual(contact_pairs, expected)

    def test_collision_filter_pairs_reject_invalid_shape_indices(self):
        """Invalid filters should fail consistently before contact generation."""

        builder = ModelBuilder()
        body = builder.add_body()
        shape = builder.add_shape_box(body=body, hx=0.5, hy=0.5, hz=0.5)
        builder.shape_collision_filter_pairs.append((shape, builder.shape_count))

        with self.assertRaisesRegex(ValueError, "shape_collision_filter_pairs contains invalid pair"):
            builder.finalize()

    def test_compact_collision_filter_residuals_reject_invalid_shape_indices(self):
        """Compact residual filters should raise ValueError instead of raw IndexError."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.shape_collision_filter_pairs.append((shape0, shape1))

        builder = ModelBuilder()
        ground = builder.add_ground_plane()
        builder.replicate(robot, 3)
        builder.add_shape_collision_filter_pair(ground, builder.shape_count)

        with self.assertRaisesRegex(ValueError, "shape_collision_filter_pairs contains invalid pair"):
            builder.finalize()

    def test_compact_collision_filter_blocks_materialize_before_mutation(self):
        """Public list mutation should not retain stale compact block metadata."""

        robot = ModelBuilder()
        body0 = robot.add_body()
        shape0 = robot.add_shape_box(body=body0, hx=0.5, hy=0.5, hz=0.5)
        body1 = robot.add_body()
        shape1 = robot.add_shape_box(body=body1, hx=0.5, hy=0.5, hz=0.5)
        robot.shape_collision_filter_pairs.append((shape0, shape1))

        builder = ModelBuilder()
        builder.add_ground_plane()
        builder.replicate(robot, 3)
        builder.shape_collision_filter_pairs[0] = (1, 3)

        model = builder.finalize()

        self.assertIsInstance(model.shape_collision_filter_pairs, AbstractSet)
        self.assertNotIsInstance(model.shape_collision_filter_pairs, set)

        contact_pairs = {tuple(pair) for pair in model.shape_contact_pairs.numpy()}
        self.assertIn((1, 2), contact_pairs)
        self.assertEqual(len(contact_pairs), 7)

    def test_removed_parent_child_filter_pairs_stay_removed(self):
        """finalize() must not reinstate parent-child pairs removed from the public list.

        Only the pairs between bodies that no joint connects directly (across weld groups) are
        added in finalize(); the direct pairs are the list's, and the list is authoritative.
        """

        def build(weld: bool) -> tuple[ModelBuilder, int, int, int]:
            robot = ModelBuilder()
            root = robot.add_link()
            root_shape = robot.add_shape_sphere(root, radius=0.2)
            parent = root
            if weld:
                palm = robot.add_link()
                robot.add_shape_sphere(palm, radius=0.2)
                parent = palm
            finger = robot.add_link()
            finger_shape = robot.add_shape_sphere(finger, radius=0.2)
            joints = [robot.add_joint_free(root)]
            if weld:
                joints.append(robot.add_joint_fixed(root, palm))
            joints.append(robot.add_joint_revolute(parent, finger, axis=(0.0, 0.0, 1.0)))
            robot.add_articulation(joints)
            direct_pair = (robot.body_shapes[parent][0], finger_shape)
            return robot, root_shape, finger_shape, direct_pair

        for weld in (False, True):
            for replicated in (False, True):
                with self.subTest(weld=weld, replicated=replicated):
                    robot, root_shape, finger_shape, direct_pair = build(weld)
                    builder = robot
                    if replicated:
                        builder = ModelBuilder()
                        builder.replicate(robot, 2)
                    self.assertIn(direct_pair, builder.shape_collision_filter_pairs)
                    builder.shape_collision_filter_pairs = [
                        pair for pair in builder.shape_collision_filter_pairs if pair != direct_pair
                    ]

                    model = builder.finalize()

                    self.assertNotIn(direct_pair, model.shape_collision_filter_pairs)
                    # The root and the finger are joined through the weld group only.
                    self.assertEqual((root_shape, finger_shape) in model.shape_collision_filter_pairs, weld)

    def test_collision_filter_fixed_to_world(self):
        """Bodies fixed to world via add_joint_fixed(parent=-1) should auto-filter
        their shapes against world-static shapes regardless of construction order
        (issue #2201)."""

        def joint_first():
            b = ModelBuilder()
            body = b.add_link()
            b.add_joint_fixed(parent=-1, child=body)
            mesh_shape = b.add_shape_sphere(body=body, radius=0.5)
            ground_shape = b.add_ground_plane()
            return b, mesh_shape, ground_shape

        def world_shape_first():
            b = ModelBuilder()
            ground_shape = b.add_ground_plane()
            body = b.add_link()
            b.add_joint_fixed(parent=-1, child=body)
            mesh_shape = b.add_shape_sphere(body=body, radius=0.5)
            return b, mesh_shape, ground_shape

        def body_shape_first():
            b = ModelBuilder()
            body = b.add_link()
            mesh_shape = b.add_shape_sphere(body=body, radius=0.5)
            b.add_joint_fixed(parent=-1, child=body)
            ground_shape = b.add_ground_plane()
            return b, mesh_shape, ground_shape

        for case_name, build in (
            ("joint before shapes", joint_first),
            ("world shape before joint", world_shape_first),
            ("body shape before joint", body_shape_first),
        ):
            with self.subTest(case=case_name):
                builder, mesh_shape, ground_shape = build()
                pair = (min(mesh_shape, ground_shape), max(mesh_shape, ground_shape))
                self.assertEqual(builder.shape_collision_filter_pairs.count(pair), 1)

    def test_collision_filter_floating_base_not_filtered(self):
        """Floating-base bodies (FREE joint to world) must NOT be filtered against
        world shapes — they need to be able to land on the ground."""

        builder = ModelBuilder()
        body = builder.add_link()
        builder.add_joint_free(parent=-1, child=body)
        base_shape = builder.add_shape_sphere(body=body, radius=0.5)
        ground_shape = builder.add_ground_plane()
        pair = (min(base_shape, ground_shape), max(base_shape, ground_shape))
        self.assertNotIn(pair, builder.shape_collision_filter_pairs)

    def test_collision_filter_revolute_to_world_default(self):
        """A revolute (non-fixed) joint to world does NOT auto-filter child shapes
        against world shapes — the child needs to be able to collide with world
        geometry (e.g. a pendulum hitting the ground)."""

        builder = ModelBuilder()
        body = builder.add_link()
        builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z)
        body_shape = builder.add_shape_sphere(body=body, radius=0.5)
        ground_shape = builder.add_ground_plane()
        pair = (min(body_shape, ground_shape), max(body_shape, ground_shape))
        self.assertNotIn(pair, builder.shape_collision_filter_pairs)

    def test_collision_filter_revolute_to_world_explicit(self):
        """Explicit collision_filter_parent=True is honored even for a non-fixed
        joint to world (overrides the smart default) when shapes exist at
        joint-creation time."""

        builder = ModelBuilder()
        body = builder.add_link()
        body_shape = builder.add_shape_sphere(body=body, radius=0.5)
        ground_shape = builder.add_ground_plane()
        builder.add_joint_revolute(parent=-1, child=body, axis=newton.Axis.Z, collision_filter_parent=True)
        pair = (min(body_shape, ground_shape), max(body_shape, ground_shape))
        self.assertEqual(builder.shape_collision_filter_pairs.count(pair), 1)

    def test_collision_filter_free_with_real_parent_default_filtered(self):
        """A free joint between two real bodies auto-filters parent/child shape pairs by
        default, matching the legacy behavior for joints between real bodies."""

        builder = ModelBuilder()
        parent = builder.add_link()
        child = builder.add_link()
        parent_shape = builder.add_shape_sphere(body=parent, radius=0.5)
        child_shape = builder.add_shape_sphere(body=child, radius=0.5)
        builder.add_joint_free(parent=parent, child=child)
        pair = (min(parent_shape, child_shape), max(parent_shape, child_shape))
        self.assertEqual(builder.shape_collision_filter_pairs.count(pair), 1)

    def test_collision_filter_fixed_to_world_opt_out(self):
        """collision_filter_parent=False on the joint suppresses the auto-filter
        when shapes already exist on both sides at joint-creation time."""

        builder = ModelBuilder()
        body = builder.add_link()
        mesh_shape = builder.add_shape_sphere(body=body, radius=0.5)
        ground_shape = builder.add_ground_plane()
        builder.add_joint_fixed(parent=-1, child=body, collision_filter_parent=False)
        pair = (min(mesh_shape, ground_shape), max(mesh_shape, ground_shape))
        self.assertNotIn(pair, builder.shape_collision_filter_pairs)

    def test_collision_filter_collapsed_base_joint_to_world(self):
        """A joint moved onto the world by collapse_fixed_joints() does not filter its link against static shapes,
        whether they are added before or after the collapse, or before copying."""

        def robot(kept_fixed, plane=False):
            b = ModelBuilder()
            if plane:
                b.add_ground_plane()
            base = b.add_link()
            b.add_shape_box(base, hx=0.2, hy=0.2, hz=0.1)
            link = b.add_link()
            b.add_shape_sphere(link, radius=0.1)
            root = b.add_joint_fixed(-1, base)
            if kept_fixed:
                joint = b.add_joint_fixed(base, link, collision_filter_parent=True, label="keep")
            else:
                joint = b.add_joint_revolute(base, link, axis=newton.Axis.Y)
            b.add_articulation([root, joint])
            b.collapse_fixed_joints(joints_to_keep=["keep"])
            return b

        for kept_fixed in (False, True):
            plane_after = ModelBuilder()
            plane_after.add_builder(robot(kept_fixed))
            plane_after.add_ground_plane()
            plane_before = ModelBuilder()
            plane_before.add_ground_plane()
            plane_before.replicate(robot(kept_fixed), 2)
            cases = {
                "plane before collapse": robot(kept_fixed, plane=True),
                "plane after collapse": plane_after,
                "plane before replicate": plane_before,
            }
            for case, builder in cases.items():
                with self.subTest(kept_fixed=kept_fixed, case=case):
                    plane = builder.shape_type.index(newton.GeoType.PLANE)
                    for s, b in enumerate(builder.shape_body):
                        if b >= 0:
                            self.assertNotIn((min(s, plane), max(s, plane)), builder.shape_collision_filter_pairs)

    def test_body_collision_filter_pair(self):
        """Verify a body filter pair filters both bodies' shapes, including later ones, across copies and collapse."""

        def robot():
            b = ModelBuilder()
            body_a = b.add_link()
            b.add_shape_sphere(body_a, radius=0.1)  # shape 0
            body_b = b.add_link()
            b.add_body_collision_filter_pair(body_a, body_b)
            b.add_shape_sphere(body_b, radius=0.1)  # shape 1
            opt_out = ModelBuilder.ShapeConfig(collision_filter_parent=False)
            b.add_shape_box(body_b, hx=0.1, hy=0.1, hz=0.1, cfg=opt_out)  # shape 2
            b.add_shape_sphere(b.add_link(), radius=0.1)  # shape 3 on body C
            return b

        single = robot()
        single.add_shape_sphere(0, radius=0.1)
        self.assertEqual(set(single.shape_collision_filter_pairs), {(0, 1), (1, 4)})

        for method in ("add_builder", "add_world", "replicate"):
            with self.subTest(method=method):
                scene = ModelBuilder()
                if method == "replicate":
                    scene.replicate(robot(), 2)
                else:
                    for _ in range(2):
                        getattr(scene, method)(robot())
                scene.add_shape_sphere(3, radius=0.1)
                self.assertEqual(set(scene.shape_collision_filter_pairs), {(0, 1), (4, 5), (5, 8)})

        with self.subTest(collapse="C into B"):
            builder = robot()
            joints = [
                builder.add_joint_free(0),
                builder.add_joint_revolute(0, 1, collision_filter_parent=False),
                builder.add_joint_fixed(1, 2),
            ]
            builder.add_articulation(joints)
            builder.collapse_fixed_joints()
            builder.add_shape_sphere(0, radius=0.1)
            self.assertEqual(set(builder.shape_collision_filter_pairs), {(0, 1), (1, 3), (0, 3), (1, 4), (3, 4)})

        with self.subTest(collapse="A into world"):
            builder = robot()
            builder.add_articulation([builder.add_joint_fixed(-1, 0), builder.add_joint_free(1)])
            builder.add_articulation([builder.add_joint_free(2)])
            builder.collapse_fixed_joints()
            builder.add_shape_sphere(0, radius=0.1)
            self.assertEqual(set(builder.shape_collision_filter_pairs), {(0, 1)})

        for body_a, body_b in ((0, 0), (0, 3), (-1, 0)):
            with self.subTest(invalid=(body_a, body_b)), self.assertRaises(ValueError):
                robot().add_body_collision_filter_pair(body_a, body_b)

    def test_validate_structure_invalid_shape_body(self):
        """Test that _validate_structure catches invalid shape_body references."""
        builder = ModelBuilder()
        body = builder.add_body(mass=1.0)
        builder.add_shape_sphere(body=body, radius=0.5, label="test_shape")

        # Manually set invalid body reference
        builder.shape_body[0] = 999  # Invalid body index

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Invalid body reference", error_msg)
        self.assertIn("shape_body", error_msg)
        self.assertIn("test_shape", error_msg)
        self.assertIn("999", error_msg)

    def test_validate_structure_invalid_shape_material_id(self):
        """Reject shape_material_id entries that are neither -1 nor an ID returned by add_material()."""
        for material_count in (0, 1):
            for material_id in (material_count, -2):
                with self.subTest(material_count=material_count, material_id=material_id):
                    builder = ModelBuilder()
                    for i in range(material_count):
                        builder.add_material(f"material_{i}")
                    builder.add_shape_sphere(body=-1, radius=0.1, label="test_shape")
                    builder.shape_material_id[0] = material_id

                    with self.assertRaisesRegex(
                        ValueError, rf"shape_material_id: shape 0 \('test_shape'\) references material {material_id}"
                    ):
                        builder.finalize(device="cpu")

        builder = ModelBuilder()
        material = builder.add_material("material_0")
        builder.add_shape_sphere(body=-1, radius=0.1)
        builder.add_shape_sphere(body=-1, radius=0.1)
        builder.shape_material_id[:] = [material, -1]
        np.testing.assert_array_equal(builder.finalize(device="cpu").shape_material_id.numpy(), [material, -1])

    def test_validate_structure_rejects_invalid_particle_topology(self):
        """Reject out-of-range particle references in every topology array."""

        def add_particles(builder, count):
            for i in range(count):
                builder.add_particle(
                    wp.vec3(float(i == 1), float(i == 2), float(i == 3)),
                    wp.vec3(),
                    mass=1.0,
                )

        cases = []

        spring_builder = ModelBuilder()
        add_particles(spring_builder, 2)
        spring_builder.add_spring(0, 1, ke=1.0, kd=0.0, control=0.0)
        spring_builder.spring_indices[1] = 2
        cases.append(("spring_indices", spring_builder))

        tri_builder = ModelBuilder()
        add_particles(tri_builder, 3)
        tri_builder.add_triangle(0, 1, 2)
        tri_builder.tri_indices[0] = (0, 1, 3)
        cases.append(("tri_indices", tri_builder))

        edge_builder = ModelBuilder()
        add_particles(edge_builder, 2)
        edge_builder.add_edge(-1, -1, 0, 1, rest=0.0)
        edge_builder.edge_indices[0] = (-1, -1, 0, 2)
        cases.append(("edge_indices", edge_builder))

        tet_builder = ModelBuilder()
        add_particles(tet_builder, 4)
        tet_builder.add_tetrahedron(0, 1, 2, 3)
        tet_builder.tet_indices[0] = (0, 1, 2, 4)
        cases.append(("tet_indices", tet_builder))

        for name, builder in cases:
            with self.subTest(topology=name):
                with self.assertRaisesRegex(ValueError, rf"{name}.*particle count"):
                    builder.finalize(device="cpu")

    def test_validate_structure_rejects_lossy_particle_topology(self):
        """Reject particle references that cannot be represented losslessly."""
        for index in (2.9, 4294967298):
            with self.subTest(index=index):
                builder = ModelBuilder()
                for i in range(3):
                    builder.add_particle(wp.vec3(float(i == 1), float(i == 2), 0.0), wp.vec3(), mass=1.0)
                builder.add_triangle(0, 1, 2)
                builder.tri_indices[0] = (0, 1, index)

                with self.assertRaisesRegex(ValueError, "tri_indices.*integer indices"):
                    builder.finalize(device="cpu")

    def test_validate_structure_accepts_edge_boundary_sentinels(self):
        """Accept minus-one boundary sentinels for edge opposite vertices."""
        builder = ModelBuilder()
        builder.add_particle(wp.vec3(0.0, 0.0, 0.0), wp.vec3(), mass=1.0)
        builder.add_particle(wp.vec3(1.0, 0.0, 0.0), wp.vec3(), mass=1.0)
        builder.add_edge(-1, -1, 0, 1, rest=0.0)

        model = builder.finalize(device="cpu")

        np.testing.assert_array_equal(model.edge_indices.numpy(), [[-1, -1, 0, 1]])

    def test_validate_structure_rejects_invalid_edge_sentinel(self):
        """Reject edge opposite-vertex sentinels less than minus one."""
        builder = ModelBuilder()
        builder.add_particle(wp.vec3(0.0, 0.0, 0.0), wp.vec3(), mass=1.0)
        builder.add_particle(wp.vec3(1.0, 0.0, 0.0), wp.vec3(), mass=1.0)
        builder.add_edge(-1, -1, 0, 1, rest=0.0)
        builder.edge_indices[0] = (-2, -1, 0, 1)

        with self.assertRaisesRegex(ValueError, "edge_indices.*opposite vertex"):
            builder.finalize(device="cpu")

    def test_validate_structure_rejects_missing_topology_indices(self):
        """Reject empty connectivity when its element data is nonempty."""
        builder = ModelBuilder()
        builder.add_particle(wp.vec3(0.0, 0.0, 0.0), wp.vec3(), mass=1.0)
        builder.add_particle(wp.vec3(1.0, 0.0, 0.0), wp.vec3(), mass=1.0)
        builder.add_spring(0, 1, ke=1.0, kd=0.0, control=0.0)
        builder.spring_indices.clear()

        def zero_array(shape, dtype):
            return np.zeros(shape, dtype=dtype)

        # Make the former uninitialized path look valid to ensure shape is checked before bounds.
        with mock.patch("newton._src.sim.builder.np.empty", side_effect=zero_array):
            with self.assertRaisesRegex(ValueError, "Invalid spring_indices shape"):
                builder._validate_structure()


class TestShapePlaneEquation(unittest.TestCase):
    def _check_plane(self, plane):
        builder = newton.ModelBuilder()
        shape = builder.add_shape_plane(plane=plane)
        xform = builder.shape_transform[shape]
        normal = np.array(plane[:3], dtype=np.float64)
        norm = np.linalg.norm(normal)
        normal /= norm
        collision_normal = wp.quat_rotate(xform.q, wp.vec3(0.0, 0.0, 1.0))
        assert_np_equal(np.array(collision_normal), normal, tol=1.0e-5)
        assert_np_equal(np.array(xform.p), -plane[3] / norm * normal, tol=1.0e-5)

    def test_plane_equation_sets_collision_normal_and_offset(self):
        """The plane's local +Z is the equation normal and the plane passes through -d/|n| * n/|n|."""
        cases = [
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, -1.0, 0.0),
            (0.0, 0.0, -1.0, 2.0),
            (0.0, 0.0, -3.0, 6.0),
            (0.0, -1.0, 0.0, 1.0),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -0.05, -1.0, 0.0),
            (1.0e-4, 0.0, 1.0, 0.0),
        ]
        for plane in cases:
            with self.subTest(plane=plane):
                self._check_plane(plane)

    def test_plane_equation_accepts_integers(self):
        """A plane equation given as integers is accepted."""
        for plane in [(0, 0, 1, 0), (0, 0, -1, 2), (0, 1, 0, -1)]:
            with self.subTest(plane=plane):
                self._check_plane(plane)


class TestShapeConfigValidation(unittest.TestCase):
    def test_shape_config_rejects_invalid_friction_mode(self):
        """Reject friction modes outside ShapeFrictionMode."""
        for friction_mode in (-1, 2, 4):
            with self.subTest(friction_mode=friction_mode):
                cfg = newton.ModelBuilder.ShapeConfig(friction_mode=friction_mode)

                with self.assertRaisesRegex(ValueError, "friction_mode must be a ShapeFrictionMode value"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_friction_mode_propagates_to_model(self):
        """Carry shape friction modes through add_builder() and replicate() into the model."""
        mode = newton.ShapeFrictionMode
        self.assertEqual(newton.ModelBuilder.ShapeConfig().friction_mode, mode.SLIDING)

        source = newton.ModelBuilder()
        body = source.add_body()
        source.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(friction_mode=mode.NONE))
        source.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        source.add_shape_capsule(
            body, cfg=newton.ModelBuilder.ShapeConfig(friction_mode=mode.SLIDING_TORSIONAL_ROLLING)
        )

        builder = newton.ModelBuilder()
        builder.add_builder(source)
        builder.replicate(source, 2)
        model = builder.finalize(device="cpu")

        np.testing.assert_array_equal(model.shape_material_friction_mode.numpy(), [0, 1, 7] * 3)

    def test_shape_config_rejects_invalid_density(self):
        """Reject negative and non-finite density values."""
        for density in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(density=density):
                cfg = newton.ModelBuilder.ShapeConfig(density=density)

                with self.assertRaisesRegex(ValueError, "density must be finite and >= 0"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_config_rejects_invalid_mu_static(self):
        """Reject a negative or non-finite static friction coefficient."""
        for mu_static in (-0.5, float("nan"), float("inf")):
            with self.subTest(mu_static=mu_static):
                cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_static=mu_static)

                with self.assertRaisesRegex(ValueError, "mu_static must be finite and >= 0"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_config_rejects_mu_static_below_mu(self):
        """Reject a static coefficient below mu instead of correcting it quietly; an equal one is accepted."""
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_static=0.3)
        with self.assertRaisesRegex(ValueError, "mu_static must be >= mu"):
            cfg.validate(shape_type=newton.GeoType.SPHERE)

        builder = newton.ModelBuilder()
        body = builder.add_body(mass=1.0)
        with self.assertRaisesRegex(ValueError, "mu_static must be >= mu"):
            builder.add_shape_sphere(body, radius=0.1, cfg=cfg)

        newton.ModelBuilder.ShapeConfig(mu=0.5, mu_static=0.5).validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_material_mu_static_resolves_to_mu_when_unset(self):
        """An unset mu_static is stored as the shape's mu, so the model never carries an "unset" marker."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.4))
        builder.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.4, mu_static=0.9))
        scene = newton.ModelBuilder()
        scene.replicate(builder, copy_count=2)
        model = scene.finalize()

        np.testing.assert_allclose(model.shape_material_mu.numpy(), [0.4, 0.4, 0.4, 0.4])
        np.testing.assert_allclose(model.shape_material_mu_static.numpy(), [0.4, 0.9, 0.4, 0.9])

    def test_shape_material_mu_edited_in_the_builder_keeps_unset_mu_static_in_step(self):
        """mu_static is resolved in finalize: an unset value follows a direct edit of the builder's mu, an explicit
        value below the edited mu is rejected."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.0))
        builder.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.4, mu_static=0.9))
        builder.shape_material_mu[0] = 0.7
        builder.shape_material_mu[1] = 0.5
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.shape_material_mu.numpy(), [0.7, 0.5])
        np.testing.assert_allclose(model.shape_material_mu_static.numpy(), [0.7, 0.9])

        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_sphere(body, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.4, mu_static=0.9))
        builder.shape_material_mu[0] = 1.0
        with self.assertRaisesRegex(ValueError, "is below shape_material_mu"):
            builder.finalize(device="cpu")

    def test_shape_config_rejects_invalid_sdf_target_voxel_size(self):
        """Reject non-positive and non-finite target voxel sizes."""
        for target_voxel_size in (0.0, -0.01, float("nan"), float("inf"), float("-inf")):
            with self.subTest(target_voxel_size=target_voxel_size):
                cfg = newton.ModelBuilder.ShapeConfig(sdf_target_voxel_size=target_voxel_size)

                with self.assertRaisesRegex(ValueError, "sdf_target_voxel_size must be finite and > 0"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_config_rejects_invalid_sdf_padding(self):
        """Reject negative and non-finite SDF padding values."""
        for padding in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(padding=padding):
                cfg = newton.ModelBuilder.ShapeConfig(sdf_padding=padding)

                with self.assertRaisesRegex(ValueError, "sdf_padding must be finite and >= 0"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_config_rejects_invalid_sdf_narrow_band_range(self):
        """Reject malformed and non-finite SDF narrow-band ranges."""
        cases = [
            (0.1, 0.2),
            (-0.1, -0.01),
            (0.1, -0.1),
            (-0.1,),
            (float("nan"), 0.1),
            (-0.1, float("nan")),
            (float("-inf"), 0.1),
            (-0.1, float("inf")),
        ]

        for narrow_band_range in cases:
            with self.subTest(narrow_band_range=narrow_band_range):
                cfg = newton.ModelBuilder.ShapeConfig(sdf_narrow_band_range=narrow_band_range)

                with self.assertRaisesRegex(ValueError, "sdf_narrow_band_range"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_config_accepts_list_sdf_narrow_band_range(self):
        """Accept list-based SDF narrow-band ranges."""
        cfg = newton.ModelBuilder.ShapeConfig(sdf_narrow_band_range=[-0.1, 0.1])

        cfg.validate(shape_type=newton.GeoType.SPHERE)

    def test_shape_config_rejects_invalid_sdf_max_resolution(self):
        """Reject invalid SDF maximum resolutions."""
        cases = [0, -8, 10, 1 << 16]

        for max_resolution in cases:
            with self.subTest(max_resolution=max_resolution):
                cfg = newton.ModelBuilder.ShapeConfig(sdf_max_resolution=max_resolution)

                with self.assertRaisesRegex(ValueError, "sdf_max_resolution"):
                    cfg.validate(shape_type=newton.GeoType.SPHERE)


class TestModelJoints(unittest.TestCase):
    def test_add_builder_xform_updates_root_free_joint_coordinates(self):
        parent_xform = wp.transform(wp.vec3(0.4, -0.2, 0.1), wp.quat_rpy(0.3, -0.4, 0.2))
        child_xform = wp.transform(wp.vec3(-0.1, 0.3, 0.2), wp.quat_rpy(-0.2, 0.1, 0.4))
        body_xform = wp.transform(wp.vec3(1.0, -2.0, 0.5), wp.quat_rpy(0.1, 0.2, -0.3))
        offset = wp.transform(wp.vec3(-0.5, 0.7, 1.2), wp.quat_rpy(-0.3, 0.2, 0.1))

        source = ModelBuilder()
        body = source.add_link(xform=body_xform)
        joint = source.add_joint_free(
            child=body,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
        source.add_articulation([joint])

        builder = ModelBuilder()
        builder.add_builder(source, xform=offset)

        expected_body_xform = offset * body_xform
        expected_joint_q = wp.transform_inverse(parent_xform) * expected_body_xform * child_xform
        q_start = builder.joint_q_start[joint]
        assert_np_equal(np.array(builder.joint_X_p[joint]), np.array(parent_xform), tol=1.0e-6)
        assert_np_equal(
            np.array(builder.joint_q[q_start : q_start + 7]),
            np.array(expected_joint_q),
            tol=1.0e-6,
        )

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        assert_np_equal(state.body_q.numpy()[body], np.array(expected_body_xform), tol=1.0e-5)

    def test_add_builder_xform_preserves_parented_free_joint_coordinates(self):
        parent_body_xform = wp.transform(wp.vec3(0.5, -0.4, 0.2), wp.quat_rpy(0.2, -0.1, 0.3))
        child_body_xform = wp.transform(wp.vec3(-0.6, 0.8, 1.1), wp.quat_rpy(-0.3, 0.4, -0.2))
        root_parent_xform = wp.transform(wp.vec3(0.1, 0.2, -0.3), wp.quat_rpy(0.1, 0.3, -0.2))
        parent_xform = wp.transform(wp.vec3(-0.2, 0.5, 0.1), wp.quat_rpy(-0.2, 0.1, 0.4))
        child_xform = wp.transform(wp.vec3(0.3, -0.1, 0.2), wp.quat_rpy(0.3, -0.4, 0.1))
        offset = wp.transform(wp.vec3(1.0, -0.5, 0.7), wp.quat_rpy(0.4, 0.2, -0.3))

        source = ModelBuilder()
        parent = source.add_link(xform=parent_body_xform)
        child = source.add_link(xform=child_body_xform)
        root_joint = source.add_joint_free(child=parent, parent_xform=root_parent_xform)
        child_joint = source.add_joint_free(
            parent=parent,
            child=child,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
        source.add_articulation([root_joint, child_joint])

        q_start = source.joint_q_start[child_joint]
        expected_joint_q = np.array(source.joint_q[q_start : q_start + 7])

        builder = ModelBuilder()
        builder.add_builder(source, xform=offset)

        q_start = builder.joint_q_start[child_joint]
        assert_np_equal(np.array(builder.joint_X_p[child_joint]), np.array(parent_xform), tol=1.0e-6)
        assert_np_equal(np.array(builder.joint_q[q_start : q_start + 7]), expected_joint_q, tol=1.0e-6)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        assert_np_equal(state.body_q.numpy()[parent], np.array(offset * parent_body_xform), tol=1.0e-5)
        assert_np_equal(state.body_q.numpy()[child], np.array(offset * child_body_xform), tol=1.0e-5)

    def test_add_joint_free_initializes_relative_transform(self):
        parent_body_xform = wp.transform(wp.vec3(1.0, -2.0, 0.5), wp.quat_rpy(0.2, -0.3, 0.4))
        child_body_xform = wp.transform(wp.vec3(-0.5, 1.5, 2.0), wp.quat_rpy(-0.4, 0.1, 0.3))
        parent_xform = wp.transform(wp.vec3(0.3, -0.2, 0.1), wp.quat_rpy(0.1, 0.2, -0.1))
        child_xform = wp.transform(wp.vec3(-0.1, 0.4, 0.2), wp.quat_rpy(-0.2, 0.3, 0.1))

        builder = ModelBuilder()
        parent = builder.add_link(xform=parent_body_xform)
        child = builder.add_link(xform=child_body_xform)
        joint = builder.add_joint_free(
            parent=parent,
            child=child,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
        builder.add_articulation([joint])

        parent_anchor_world = parent_body_xform * parent_xform
        expected_joint_q = wp.transform_inverse(parent_anchor_world) * child_body_xform * child_xform
        q_start = builder.joint_q_start[joint]
        assert_np_equal(
            np.array(builder.joint_q[q_start : q_start + 7]),
            np.array(expected_joint_q),
            tol=1.0e-6,
        )
        assert_np_equal(np.array(builder.joint_target_q), np.array(builder.joint_q), tol=1.0e-6)

        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        assert_np_equal(state.body_q.numpy()[child], np.array(child_body_xform), tol=1.0e-5)
        assert_np_equal(model.control().joint_target_q.numpy(), model.joint_q.numpy(), tol=1.0e-6)

    def test_explicit_drive_targets_are_independent_of_joint_limits(self):
        """Preserve explicit position targets through joint construction and finalization."""
        builder = newton.ModelBuilder()
        expected = []
        for kind in ("revolute", "prismatic"):
            for target in (-0.08, 0.0, 0.2, 0.6):
                with self.subTest(kind=kind, target=target):
                    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                    joint = getattr(builder, f"add_joint_{kind}")(
                        parent=-1,
                        child=body,
                        limit_lower=0.0,
                        limit_upper=0.45,
                        target_q=target,
                        target_ke=10.0,
                    )
                    builder.add_articulation([joint])
                    expected.append(target)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.joint_target_q.numpy(), expected, atol=1e-7)
        np.testing.assert_array_equal(model.joint_q.numpy(), 0.0)
        np.testing.assert_array_equal(model.joint_limit_lower.numpy(), 0.0)
        np.testing.assert_allclose(model.joint_limit_upper.numpy(), 0.45)

    def test_drive_target_default_and_legacy_alias(self):
        """Distinguish omitted targets from explicit zero and deprecated aliases."""
        config = newton.ModelBuilder.JointDofConfig
        self.assertEqual(config(limit_lower=1.0, limit_upper=2.0).target_q, 1.5)
        self.assertEqual(config(limit_lower=-1.0, limit_upper=2.0).target_q, 0.0)
        self.assertEqual(config(limit_lower=1.0, limit_upper=2.0, target_q=0.0).target_q, 0.0)
        with self.assertWarns(newton.NewtonDeprecationWarning):
            legacy = config(limit_lower=0.0, limit_upper=0.45, target_pos=-0.08)
        self.assertEqual(legacy.target_q, -0.08)

        for kind in ("revolute", "prismatic"):
            for target in (0.0, -0.08):
                with self.subTest(kind=kind, omitted_with_out_of_range_default=target):
                    builder = newton.ModelBuilder()
                    builder.default_joint_cfg.target_q = target
                    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                    joint = getattr(builder, f"add_joint_{kind}")(
                        parent=-1,
                        child=body,
                        limit_lower=1.0,
                        limit_upper=2.0,
                    )
                    self.assertEqual(builder.joint_target_q[builder.joint_q_start[joint]], 1.5)

                with self.subTest(kind=kind, explicit_out_of_range_target=target):
                    builder = newton.ModelBuilder()
                    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                    joint = getattr(builder, f"add_joint_{kind}")(
                        parent=-1,
                        child=body,
                        limit_lower=1.0,
                        limit_upper=2.0,
                        target_q=target,
                    )
                    self.assertEqual(builder.joint_target_q[builder.joint_q_start[joint]], target)

            with self.subTest(kind=kind, omitted_with_in_range_default=1.25):
                builder = newton.ModelBuilder()
                builder.default_joint_cfg.target_q = 1.25
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
                joint = getattr(builder, f"add_joint_{kind}")(
                    parent=-1,
                    child=body,
                    limit_lower=1.0,
                    limit_upper=2.0,
                )
                self.assertEqual(builder.joint_target_q[builder.joint_q_start[joint]], 1.25)

    def test_nonfinite_drive_target_is_rejected(self):
        """Reject nonfinite position targets instead of substituting a midpoint."""
        for target in (math.nan, math.inf, -math.inf):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "target_q must be finite"):
                    newton.ModelBuilder.JointDofConfig(target_q=target)

    def test_joint_target_q_qd_shape_with_free_and_ball_joints(self):
        """Match position targets to coordinates and velocity targets to DOFs.

        Free and ball joints distinguish the coordinate and DOF counts;
        multiple articulations also exercise the per-articulation start arrays.
        """
        builder = ModelBuilder()
        # env 0: free + revolute (7 coords / 6 DOFs from free)
        b0 = builder.add_link(mass=1.0)
        j0_free = builder.add_joint_free(child=b0)
        b1 = builder.add_link(mass=1.0)
        j0_rev = builder.add_joint_revolute(parent=b0, child=b1, axis=newton.Axis.Z)
        builder.add_articulation([j0_free, j0_rev])
        # env 1: ball + revolute (4 coords / 3 DOFs from ball)
        b2 = builder.add_link(mass=1.0)
        j1_ball = builder.add_joint_ball(parent=-1, child=b2)
        b3 = builder.add_link(mass=1.0)
        j1_rev = builder.add_joint_revolute(parent=b2, child=b3, axis=newton.Axis.Z)
        builder.add_articulation([j1_ball, j1_rev])
        model = builder.finalize()

        self.assertEqual(model.joint_dof_count, 7 + 4)
        self.assertEqual(model.joint_coord_count, 8 + 5)

        self.assertEqual(model.joint_target_q.shape[0], model.joint_coord_count)
        self.assertEqual(model.joint_target_qd.shape[0], model.joint_dof_count)

        control = model.control()
        self.assertEqual(control.joint_target_q.shape[0], model.joint_coord_count)
        self.assertEqual(control.joint_target_qd.shape[0], model.joint_dof_count)

        np.testing.assert_array_equal(model.joint_target_q_start.numpy(), model.joint_q_start.numpy())

        target_q = model.joint_target_q.numpy()
        q_starts = model.joint_q_start.numpy()
        # env 0 free joint: w-component at offset 6 (3 lin + 3 quat-xyz)
        self.assertAlmostEqual(float(target_q[int(q_starts[0]) + 6]), 1.0)
        # env 1 ball joint: w-component at offset 3 (3 quat-xyz)
        self.assertAlmostEqual(float(target_q[int(q_starts[2]) + 3]), 1.0)

    def test_ball_free_per_axis_target_pos_preserved(self):
        """``JointDofConfig.target_q`` on BALL/FREE angular axes must flow
        into the ``joint_target_q`` coord slice: the 3 angular scalars are
        interpreted as extrinsic ZYX Euler angles and converted to a unit
        quaternion via :meth:`ModelBuilder._quat_from_axis_targets`.
        FREE linear targets fill the position
        slice verbatim."""
        ang_targets = (0.1, 0.2, -0.3)

        def _make_axes():
            return [
                ModelBuilder.JointDofConfig(axis=newton.Axis.X, target_q=ang_targets[0]),
                ModelBuilder.JointDofConfig(axis=newton.Axis.Y, target_q=ang_targets[1]),
                ModelBuilder.JointDofConfig(axis=newton.Axis.Z, target_q=ang_targets[2]),
            ]

        lin_targets = (1.5, -2.5, 3.5)

        def _make_linear_axes():
            return [
                ModelBuilder.JointDofConfig(axis=newton.Axis.X, target_q=lin_targets[0]),
                ModelBuilder.JointDofConfig(axis=newton.Axis.Y, target_q=lin_targets[1]),
                ModelBuilder.JointDofConfig(axis=newton.Axis.Z, target_q=lin_targets[2]),
            ]

        expected_quat = ModelBuilder._quat_from_axis_targets(*ang_targets)

        builder = ModelBuilder()
        # BALL via low-level add_joint with per-axis targets
        b_ball = builder.add_link(mass=1.0)
        j_ball = builder.add_joint(
            newton.JointType.BALL,
            parent=-1,
            child=b_ball,
            angular_axes=_make_axes(),
        )
        # FREE via low-level add_joint with per-axis linear+angular targets
        b_free = builder.add_link(mass=1.0)
        j_free = builder.add_joint(
            newton.JointType.FREE,
            parent=-1,
            child=b_free,
            linear_axes=_make_linear_axes(),
            angular_axes=_make_axes(),
        )
        builder.add_articulation([j_ball])
        builder.add_articulation([j_free])
        model = builder.finalize()

        target_q = model.joint_target_q.numpy()

        # BALL coord slice = (qx, qy, qz, qw) — full unit quaternion
        q_starts = model.joint_q_start.numpy()
        b = int(q_starts[j_ball])
        np.testing.assert_allclose(target_q[b : b + 4], expected_quat, rtol=0, atol=1e-6)
        # FREE coord slice = (px, py, pz, qx, qy, qz, qw)
        f = int(q_starts[j_free])
        np.testing.assert_allclose(target_q[f : f + 3], lin_targets, rtol=0, atol=1e-6)
        np.testing.assert_allclose(target_q[f + 3 : f + 7], expected_quat, rtol=0, atol=1e-6)
        # Verify unit norm (would only hold post-conversion)
        self.assertAlmostEqual(float(np.linalg.norm(target_q[b : b + 4])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(target_q[f + 3 : f + 7])), 1.0, places=5)

    def test_collapse_keeps_attachment_anchored_rod_joints(self):
        """collapse_fixed_joints must not delete non-fixed joints: a rod anchored
        mid-chain by a ball joint (the USD attachment pattern) keeps every cable
        joint even though the anchor makes the chain a loop."""
        builder = newton.ModelBuilder()
        pts = [wp.vec3(0.1 * i, 0.0, 1.0) for i in range(4)]
        rod = newton.Rod(pts, radius=0.02)
        bodies, _joints = builder.add_rod(rod=rod, label="cable", wrap_in_articulation=True)
        builder.add_joint_ball(parent=-1, child=bodies[1], label="att")
        labels_before = sorted(builder.joint_label)
        builder.collapse_fixed_joints()
        self.assertEqual(sorted(builder.joint_label), labels_before)
        # Topological joint ordering survives: every joint's parent index is below its child.
        for j in range(builder.joint_count):
            parent, child = builder.joint_parent[j], builder.joint_child[j]
            if parent >= 0:
                self.assertLess(parent, child, builder.joint_label[j])

    def test_collapse_keeps_parallel_joints(self):
        """Two joints between the same body pair (e.g. an attachment with two point
        sites) both survive collapse."""
        builder = newton.ModelBuilder()
        pts = [wp.vec3(0.1 * i, 0.0, 1.0) for i in range(4)]
        rod = newton.Rod(pts, radius=0.02)
        bodies, _joints = builder.add_rod(rod=rod, label="cable", wrap_in_articulation=True)
        builder.add_joint_ball(parent=-1, child=bodies[1], label="att_a")
        with self.assertWarnsRegex(UserWarning, "undefined semantics"):
            builder.add_joint_ball(parent=-1, child=bodies[1], label="att_b")
        count_before = builder.joint_count
        builder.collapse_fixed_joints()
        self.assertEqual(builder.joint_count, count_before)

    def test_collapse_parallel_joints_with_fixed_ordering(self):
        """Keep both parallel joints and distinct bodies in either insertion order."""
        for order in ("fixed_first", "fixed_second", "fixed_kept_first"):
            with self.subTest(order=order):
                builder = newton.ModelBuilder()
                p = builder.add_body(label="parent")
                c = builder.add_body(label="child")
                builder.add_shape_sphere(p, radius=0.1)
                builder.add_shape_sphere(c, radius=0.1)
                if order == "fixed_second":
                    builder.add_joint_ball(parent=p, child=c, label="ball")
                    with self.assertWarnsRegex(UserWarning, "undefined semantics"):
                        builder.add_joint_fixed(parent=p, child=c, label="fix")
                else:
                    builder.add_joint_fixed(parent=p, child=c, label="fix")
                    with self.assertWarnsRegex(UserWarning, "undefined semantics"):
                        builder.add_joint_ball(parent=p, child=c, label="ball")
                if order == "fixed_kept_first":
                    builder.collapse_fixed_joints(joints_to_keep=["fix"])
                else:
                    with self.assertWarnsRegex(newton.NewtonWarning, r"FIXED loop-closing joints \('fix'\)"):
                        builder.collapse_fixed_joints()
                model = builder.finalize(device="cpu")
                self.assertEqual(model.body_label, ["parent", "child"])
                for label in ("fix", "ball"):
                    joint = model.joint_label.index(label)
                    self.assertEqual(model.joint_parent.numpy()[joint], p)
                    self.assertEqual(model.joint_child.numpy()[joint], c)

    def test_collapse_reindexes_bodies_in_original_order(self):
        """Retained bodies keep their original relative order after collapse, so an
        anchor joint reaching a rod mid-chain cannot scramble recorded body ranges."""
        builder = newton.ModelBuilder()
        # A rigid pair joined by a fixed joint: something real to collapse.
        b0 = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), label="base")
        b1 = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="tool")
        builder.add_shape_sphere(b0, radius=0.1)
        builder.add_shape_sphere(b1, radius=0.1)
        builder.add_joint_free(b0)
        builder.add_joint_fixed(b0, b1)
        pts = [wp.vec3(0.1 * i, 0.0, 1.0) for i in range(4)]
        rod = newton.Rod(pts, radius=0.02)
        bodies, _ = builder.add_rod(rod=rod, label="cable", wrap_in_articulation=True)
        self.assertEqual(builder.curve_label, ["cable"])
        builder.add_joint_ball(parent=-1, child=bodies[-1], label="att")
        cable_labels_before = [builder.body_label[b] for b in bodies]
        builder.collapse_fixed_joints()
        # The fixed pair merged into one body; the cable bodies stay contiguous and ordered.
        start, end = builder._curve_body_start[0], builder._curve_body_end[0]
        self.assertEqual(end - start, len(bodies))
        self.assertEqual([builder.body_label[b] for b in range(start, end)], cable_labels_before)

    def test_collapse_fixed_joints(self):
        shape_cfg = ModelBuilder.ShapeConfig(density=1.0)

        def add_three_cubes(builder: ModelBuilder, parent_body=-1):
            unit_cube = {"hx": 0.5, "hy": 0.5, "hz": 0.5, "cfg": shape_cfg}
            b0 = builder.add_link()
            builder.add_shape_box(body=b0, **unit_cube)
            j0 = builder.add_joint_fixed(
                parent=parent_body, child=b0, parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.0))
            )
            b1 = builder.add_link()
            builder.add_shape_box(body=b1, **unit_cube)
            j1 = builder.add_joint_fixed(
                parent=parent_body, child=b1, parent_xform=wp.transform(wp.vec3(0.0, 1.0, 0.0))
            )
            b2 = builder.add_link()
            builder.add_shape_box(body=b2, **unit_cube)
            j2 = builder.add_joint_fixed(
                parent=parent_body, child=b2, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0))
            )
            return b2, [j0, j1, j2]

        builder = ModelBuilder()
        # only fixed joints
        last_body, joints = add_three_cubes(builder)
        builder.add_articulation(joints)
        assert builder.joint_count == 3
        assert builder.body_count == 3

        # fixed joints followed by a non-fixed joint
        last_body, joints = add_three_cubes(builder)
        assert builder.joint_count == 6
        assert builder.body_count == 6
        assert builder.articulation_count == 1  # Only one articulation created so far
        b3 = builder.add_link()
        builder.add_shape_box(
            body=b3, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg, xform=wp.transform(wp.vec3(1.0, 2.0, 3.0))
        )
        joints.append(builder.add_joint_revolute(parent=last_body, child=b3, axis=wp.vec3(0.0, 1.0, 0.0)))
        builder.add_articulation(joints)
        assert builder.articulation_count == 2  # Now we have two articulations

        # a non-fixed joint followed by fixed joints
        free_xform = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_rpy(0.4, 0.5, 0.6))
        free_parent_xform = wp.transform(wp.vec3(0.0, -1.0, 0.0))
        b4 = builder.add_link(xform=free_xform)
        builder.add_shape_box(body=b4, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)
        j_free = builder.add_joint_free(parent=-1, child=b4, parent_xform=free_parent_xform)
        assert_np_equal(builder.body_q[b4], np.array(free_xform))
        expected_joint_q = wp.transform_inverse(free_parent_xform) * free_xform
        assert_np_equal(builder.joint_q[-7:], np.array(expected_joint_q))
        assert builder.joint_count == 8
        assert builder.body_count == 8
        _last_body2, joints2 = add_three_cubes(builder, parent_body=b4)
        all_joints = [j_free, *joints2]
        builder.add_articulation(all_joints)
        assert builder.articulation_count == 3  # Three articulations total

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="articulation_name",
                dtype=str,
                frequency=newton.Model.AttributeFrequency.ARTICULATION,
                default="",
                values={0: "fixed", 1: "revolute", 2: "free"},
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="articulation_ref",
                dtype=wp.int32,
                frequency=newton.Model.AttributeFrequency.ONCE,
                references="articulation",
                default=-1,
                values={0: [1, (2, -1)]},
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="articulation_ref_wp",
                dtype=wp.int32,
                frequency=newton.Model.AttributeFrequency.ONCE,
                references="articulation",
                default=wp.int32(-1),
                values={0: [wp.int32(1), (wp.int32(2), wp.int32(-1))]},
            )
        )

        collapse_results = builder.collapse_fixed_joints()

        assert builder.joint_count == 2
        assert builder.articulation_count == 2
        assert collapse_results["articulation_remap"] == {1: 0, 2: 1}
        assert builder.articulation_start == [0, 1]
        assert builder.articulation_label == ["articulation_1", "articulation_2"]
        assert builder.articulation_world == [-1, -1]
        assert builder.joint_articulation == [0, 1]
        assert builder.custom_attributes["articulation_name"].values == {0: "revolute", 1: "free"}
        assert builder.custom_attributes["articulation_ref"].values == {0: [0, (1, -1)]}
        assert builder.custom_attributes["articulation_ref_wp"].values == {0: [0, (1, -1)]}
        assert builder.joint_type == [newton.JointType.REVOLUTE, newton.JointType.FREE]
        assert builder.shape_count == 11
        assert builder.shape_body == [-1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1]
        assert builder.body_count == 2
        assert builder.body_com[0] == wp.vec3(1.0, 2.0, 3.0)
        assert builder.body_com[1] == wp.vec3(0.25, 0.25, 0.25)
        assert builder.body_mass == [1.0, 4.0]
        assert builder.body_inv_mass == [1.0, 0.25]

        # create another builder, test add_builder function
        builder2 = ModelBuilder()
        builder2.add_builder(builder)
        assert builder2.articulation_count == builder.articulation_count
        assert builder2.joint_count == builder.joint_count
        assert builder2.body_count == builder.body_count
        assert builder2.shape_count == builder.shape_count
        assert builder2.articulation_start == builder.articulation_start
        # add the same builder again
        builder2.add_builder(builder)
        assert builder2.articulation_count == 2 * builder.articulation_count
        assert builder2.articulation_start == [0, 1, 2, 3]

    def test_collapse_fixed_joints_transports_body_velocity(self):
        for joint_type in (newton.JointType.FREE, newton.JointType.DISTANCE):
            with self.subTest(joint_type=joint_type):
                builder = ModelBuilder()
                root = builder.add_link(mass=1.0, inertia=wp.mat33(1.0))
                child = builder.add_link(mass=1.0, inertia=wp.mat33(1.0), com=wp.vec3(0.5, 0.0, 0.0))
                if joint_type == newton.JointType.FREE:
                    root_joint = builder.add_joint_free(parent=-1, child=root)
                else:
                    root_joint = builder.add_joint_distance(parent=-1, child=root)
                fixed_joint = builder.add_joint_fixed(
                    parent=root,
                    child=child,
                    parent_xform=wp.transform(wp.vec3(2.0, 0.0, 0.0)),
                )
                builder.add_articulation([root_joint, fixed_joint])
                builder.body_qd[root] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
                builder.body_qd[child] = wp.spatial_vector(0.0, 2.5, 0.0, 0.0, 0.0, 1.0)

                builder.collapse_fixed_joints()

                expected = np.asarray((0.0, 1.25, 0.0, 0.0, 0.0, 1.0))
                assert_np_equal(builder.body_com[0], np.asarray((1.25, 0.0, 0.0)))
                assert_np_equal(builder.body_qd[0], expected)
                assert_np_equal(builder.joint_qd, expected)

                model = builder.finalize()
                assert_np_equal(model.joint_qd.numpy(), expected)

                state = model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state)
                assert_np_equal(state.body_qd.numpy()[0], expected)

    def test_collapse_fixed_joints_remaps_custom_body_and_joint_references(self):
        # A custom attribute declaring references="body"/"joint" must have its indices remapped
        # when fixed joints are collapsed, just like the built-in arrays. This is the generic path
        # that also covers MuJoCo tendons and equality constraints (which reference joints/bodies).
        shape_cfg = ModelBuilder.ShapeConfig(density=1.0)
        builder = ModelBuilder()

        # b0 is fixed to the world -> collapsed away (its body and joint are removed).
        b0 = builder.add_link()
        builder.add_shape_box(body=b0, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)
        j_fixed = builder.add_joint_fixed(parent=-1, child=b0)

        # b1 has a revolute joint -> survives; its body and joint indices shift down by one.
        b1 = builder.add_link()
        builder.add_shape_box(body=b1, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)
        j_rev = builder.add_joint_revolute(parent=-1, child=b1, axis=wp.vec3(0.0, 1.0, 0.0))
        builder.add_articulation([j_fixed, j_rev])

        builder.add_custom_frequency(ModelBuilder.CustomFrequency(name="thing", namespace="test"))
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ref_body",
                dtype=wp.int32,
                frequency="test:thing",
                namespace="test",
                references="body",
                default=-1,
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="ref_joint",
                dtype=wp.int32,
                frequency="test:thing",
                namespace="test",
                references="joint",
                default=-1,
            )
        )
        # Row 0 references the survivors; row 1 references the collapsed-away body and joint.
        builder.add_custom_values(**{"test:ref_body": b1, "test:ref_joint": j_rev})
        builder.add_custom_values(**{"test:ref_body": b0, "test:ref_joint": j_fixed})

        builder.collapse_fixed_joints()

        # Survivors remap to their new indices; references to removed entities collapse to -1.
        self.assertEqual(builder.custom_attributes["test:ref_body"].values, [0, -1])
        self.assertEqual(builder.custom_attributes["test:ref_joint"].values, [0, -1])

    def test_collapse_fixed_joints_with_locked_inertia(self):
        builder = ModelBuilder()
        b0 = builder.add_link(mass=1.0, lock_inertia=True)
        j0 = builder.add_joint_free(b0)
        b1 = builder.add_link(mass=2.0, lock_inertia=True)
        j1 = builder.add_joint_fixed(parent=b0, child=b1)
        builder.add_articulation([j0, j1])

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_count, 1)
        self.assertAlmostEqual(builder.body_mass[0], 3.0)
        self.assertTrue(builder.body_lock_inertia[0])

    def test_collapse_fixed_joints_massless_chain(self):
        """Collapsing a chain of massless bodies into a positive-mass body must yield a finite center of mass."""
        for use_articulation in (True, False):
            with self.subTest(use_articulation=use_articulation):
                builder = ModelBuilder()
                root = builder.add_link(mass=0.0, label="massless_root")
                dummy = builder.add_link(mass=0.0, label="massless_dummy")
                mass_body = builder.add_link(mass=2.0, com=wp.vec3(1.0, 0.0, 0.0), label="mass_body")

                joints = [
                    builder.add_joint_free(parent=-1, child=root, label="floating_base"),
                    builder.add_joint_fixed(parent=root, child=dummy, label="root_to_dummy"),
                    builder.add_joint_fixed(parent=dummy, child=mass_body, label="dummy_to_mass_body"),
                ]

                if use_articulation:
                    builder.add_articulation(joints)
                builder.collapse_fixed_joints()

                self.assertEqual(builder.body_count, 1)
                self.assertAlmostEqual(builder.body_mass[0], 2.0)
                assert_np_equal(np.array(builder.body_com[0]), np.array([1.0, 0.0, 0.0]))

    def test_collapse_fixed_joints_with_groups(self):
        """Test that collapse_fixed_joints correctly preserves world groups."""
        # Optionally enable debug printing
        verbose = False  # Set to True to enable debug output

        # Create builder with multiple worlds and fixed joints
        builder = ModelBuilder()

        # World 0: Chain with fixed joints
        builder.begin_world()
        b0_0 = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        b0_1 = builder.add_link(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        b0_2 = builder.add_link(xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)

        # Connect to world so collapse_fixed_joints processes this chain
        j0_0 = builder.add_joint_revolute(
            parent=-1,
            child=b0_0,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            axis=(0.0, 0.0, 1.0),
        )

        # Add fixed joint (will be collapsed)
        j0_1 = builder.add_joint_fixed(
            parent=b0_0, child=b0_1, parent_xform=wp.transform_identity(), child_xform=wp.transform_identity()
        )

        # Add revolute joint (will be retained)
        j0_2 = builder.add_joint_revolute(
            parent=b0_1,
            child=b0_2,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            axis=(0.0, 1.0, 0.0),
        )
        # Create articulation for world 0
        builder.add_articulation([j0_0, j0_1, j0_2])

        builder.end_world()

        # World 1: Another chain
        builder.begin_world()
        b1_0 = builder.add_link(xform=wp.transform(wp.vec3(0.0, 2.0, 0.0), wp.quat_identity()), mass=1.0)
        b1_1 = builder.add_link(xform=wp.transform(wp.vec3(1.0, 2.0, 0.0), wp.quat_identity()), mass=1.0)

        # Connect to world
        j1_0 = builder.add_joint_revolute(
            parent=-1,
            child=b1_0,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            axis=(1.0, 0.0, 0.0),
        )

        # Add revolute joint
        j1_1 = builder.add_joint_revolute(
            parent=b1_0,
            child=b1_1,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
            axis=(0.0, 0.0, 1.0),
        )

        # Create articulation for world 1
        builder.add_articulation([j1_0, j1_1])

        builder.end_world()

        # Global body (connected to world via free joint)
        # Using add_body for a standalone body with free joint
        builder.add_body(xform=wp.transform(wp.vec3(0.0, -5.0, 0.0), wp.quat_identity()), mass=0.0)

        # Check worlds before collapse
        self.assertEqual(builder.body_world, [0, 0, 0, 1, 1, -1])
        self.assertEqual(builder.joint_world, [0, 0, 0, 1, 1, -1])  # 6 joints now (includes free joint from add_body)

        # Collapse fixed joints
        builder.collapse_fixed_joints(verbose=verbose)

        # After collapse:
        # - b0_0 and b0_1 are merged (b0_1 removed)
        # - Fixed joint is removed
        # - Remaining bodies: b0_0 (merged), b0_2, b1_0, b1_1, global_body
        # - Note: global_body is now retained because it's connected to world via free joint
        # - Remaining joints: world->b0_0, b0_0->b0_2, world->b1_0, b1_0->b1_1, world->global_body (free joint)

        self.assertEqual(builder.body_count, 5)  # One body removed (b0_1 merged)
        self.assertEqual(builder.joint_count, 5)  # One joint removed (fixed joint)

        # Check that groups are preserved correctly
        self.assertEqual(builder.body_world, [0, 0, 1, 1, -1])  # Groups preserved for retained bodies
        self.assertEqual(builder.joint_world, [0, 0, 1, 1, -1])  # Groups preserved for retained joints

        # Finalize and verify
        model = builder.finalize()
        body_groups = model.body_world.numpy()
        joint_worlds = model.joint_world.numpy()

        # Verify body groups
        self.assertEqual(body_groups[0], 0)  # Merged b0_0
        self.assertEqual(body_groups[1], 0)  # b0_2
        self.assertEqual(body_groups[2], 1)  # b1_0
        self.assertEqual(body_groups[3], 1)  # b1_1

        # Verify joint groups (world connections and body-to-body joints)
        self.assertEqual(joint_worlds[0], 0)  # world->b0_0 from world 0
        self.assertEqual(joint_worlds[1], 0)  # b0_0->b0_2 from world 0
        self.assertEqual(joint_worlds[2], 1)  # world->b1_0 from world 1
        self.assertEqual(joint_worlds[3], 1)  # b1_0->b1_1 from world 1

        # Verify world start indices
        particle_world_start = model.particle_world_start.numpy() if model.particle_world_start is not None else []
        body_world_start = model.body_world_start.numpy() if model.body_world_start is not None else []
        shape_world_start = model.shape_world_start.numpy() if model.shape_world_start is not None else []
        joint_world_start = model.joint_world_start.numpy() if model.joint_world_start is not None else []
        articulation_world_start = (
            model.articulation_world_start.numpy() if model.articulation_world_start is not None else []
        )
        joint_dof_world_start = model.joint_dof_world_start.numpy() if model.joint_dof_world_start is not None else []
        joint_coord_world_start = (
            model.joint_coord_world_start.numpy() if model.joint_coord_world_start is not None else []
        )
        joint_constraint_world_start = (
            model.joint_constraint_world_start.numpy() if model.joint_constraint_world_start is not None else []
        )

        # Optional console-output for debugging
        if verbose:
            print(f"particle_world_start: {particle_world_start}")
            print(f"body_world_start: {body_world_start}")
            print(f"shape_world_start: {shape_world_start}")
            print(f"joint_world_start: {joint_world_start}")
            print(f"articulation_world_start: {articulation_world_start}")
            print(f"joint_dof_world_start: {joint_dof_world_start}")
            print(f"joint_coord_world_start: {joint_coord_world_start}")
            print(f"joint_constraint_world_start: {joint_constraint_world_start}")

        # Verify total counts
        self.assertEqual(builder.particle_count, 0)
        self.assertEqual(builder.body_count, 5)
        self.assertEqual(builder.shape_count, 0)
        self.assertEqual(builder.joint_count, 5)
        self.assertEqual(builder.articulation_count, 3)
        self.assertEqual(builder.joint_dof_count, 10)
        self.assertEqual(builder.joint_coord_count, 11)
        self.assertEqual(builder.joint_constraint_count, 20)
        self.assertEqual(particle_world_start[-1], builder.particle_count)
        self.assertEqual(body_world_start[-1], builder.body_count)
        self.assertEqual(shape_world_start[-1], builder.shape_count)
        self.assertEqual(joint_world_start[-1], builder.joint_count)
        self.assertEqual(articulation_world_start[-1], builder.articulation_count)
        self.assertEqual(joint_dof_world_start[-1], builder.joint_dof_count)
        self.assertEqual(joint_coord_world_start[-1], builder.joint_coord_count)
        self.assertEqual(joint_constraint_world_start[-1], builder.joint_constraint_count)

        # Check that sizes match world_count + 2, i.e. conforms to spec
        self.assertEqual(particle_world_start.size, model.world_count + 2)
        self.assertEqual(body_world_start.size, model.world_count + 2)
        self.assertEqual(shape_world_start.size, model.world_count + 2)
        self.assertEqual(joint_world_start.size, model.world_count + 2)
        self.assertEqual(articulation_world_start.size, model.world_count + 2)
        self.assertEqual(joint_dof_world_start.size, model.world_count + 2)
        self.assertEqual(joint_coord_world_start.size, model.world_count + 2)
        self.assertEqual(joint_constraint_world_start.size, model.world_count + 2)

        # Check that the last elements match total counts
        self.assertEqual(particle_world_start[-1], model.particle_count)
        self.assertEqual(body_world_start[-1], model.body_count)
        self.assertEqual(shape_world_start[-1], model.shape_count)
        self.assertEqual(joint_world_start[-1], model.joint_count)
        self.assertEqual(articulation_world_start[-1], model.articulation_count)
        self.assertEqual(joint_dof_world_start[-1], model.joint_dof_count)
        self.assertEqual(joint_coord_world_start[-1], model.joint_coord_count)
        self.assertEqual(joint_constraint_world_start[-1], model.joint_constraint_count)

        # Check that world starts are non-decreasing
        for i in range(model.world_count + 1):
            self.assertLessEqual(particle_world_start[i], particle_world_start[i + 1])
            self.assertLessEqual(body_world_start[i], body_world_start[i + 1])
            self.assertLessEqual(shape_world_start[i], shape_world_start[i + 1])
            self.assertLessEqual(joint_world_start[i], joint_world_start[i + 1])
            self.assertLessEqual(articulation_world_start[i], articulation_world_start[i + 1])
            self.assertLessEqual(joint_dof_world_start[i], joint_dof_world_start[i + 1])
            self.assertLessEqual(joint_coord_world_start[i], joint_coord_world_start[i + 1])
            self.assertLessEqual(joint_constraint_world_start[i], joint_constraint_world_start[i + 1])

        # Check exact values of world starts for this specific case
        self.assertTrue(np.array_equal(particle_world_start, np.array([0, 0, 0, 0])))
        self.assertTrue(np.array_equal(body_world_start, np.array([0, 2, 4, 5])))
        self.assertTrue(np.array_equal(shape_world_start, np.array([0, 0, 0, 0])))
        self.assertTrue(np.array_equal(joint_world_start, np.array([0, 2, 4, 5])))
        self.assertTrue(np.array_equal(articulation_world_start, np.array([0, 1, 2, 3])))
        self.assertTrue(np.array_equal(joint_dof_world_start, np.array([0, 2, 4, 10])))
        self.assertTrue(np.array_equal(joint_coord_world_start, np.array([0, 2, 4, 11])))
        self.assertTrue(np.array_equal(joint_constraint_world_start, np.array([0, 10, 20, 20])))

    def test_collapse_fixed_joints_with_selective_fixed_joint_collapsing(self):
        """Test that joints listed in joints_to_keep are not collapsed."""

        def add_joints_and_links(builder: ModelBuilder):
            b0 = builder.add_link(label="body_1", mass=1.0)
            b1 = builder.add_link(label="body_2", mass=1.0)
            j1 = builder.add_joint_fixed(parent=b0, child=b1, label="fixed_1")
            b2 = builder.add_link(label="body_3", mass=1.0)
            j2 = builder.add_joint_revolute(parent=b1, child=b2, label="rev_1")
            b3 = builder.add_link(label="body_4", mass=1.0)
            j3 = builder.add_joint_fixed(parent=b2, child=b3, label="fixed_2")
            builder.add_articulation([j1, j2, j3])

        # Testing default behaviour when the list joints_to_keep is empty
        builder_1 = ModelBuilder()
        add_joints_and_links(builder_1)

        builder_1.collapse_fixed_joints(joints_to_keep=[])

        # After collapse:
        # - body_1 and body_2 are merged (fixed_1 removed)
        # - body_3 and body_4 are merged (fixed_2 removed)
        # - Remaining bodies : body_1 (merged) and body_3 (merged)
        # - Remaining joints : rev_1

        self.assertEqual(builder_1.body_count, 2)
        self.assertEqual(builder_1.joint_count, 1)
        self.assertAlmostEqual(builder_1.body_mass[0], 2.0)
        self.assertAlmostEqual(builder_1.body_mass[1], 2.0)

        # Testing behaviour when joints_to_keep contains a joint
        builder_2 = ModelBuilder()
        add_joints_and_links(builder_2)

        builder_2.collapse_fixed_joints(joints_to_keep=["fixed_1"])

        # After collapse:
        # - fixed_1 is retained
        # - body_3 and body_4 are merged (fixed_2 removed)
        # - Remaining bodies : body_1, body_2 and body_3 (merged)
        # - Remaining joints : fixed_1 , rev_1

        self.assertIn("fixed_1", builder_2.joint_label)
        self.assertEqual(builder_2.body_count, 3)
        self.assertEqual(builder_2.joint_count, 2)
        self.assertAlmostEqual(builder_2.body_mass[0], 1.0)
        self.assertAlmostEqual(builder_2.body_mass[1], 1.0)
        self.assertAlmostEqual(builder_2.body_mass[2], 2.0)

        # Testing behaviour when joints_to_keep contains a hierarchical joint
        builder_3 = ModelBuilder()
        add_joints_and_links(builder_3)

        # Adding a nested builder in builder_3 to test hierarchical joints
        builder_nested = ModelBuilder()
        add_joints_and_links(builder_nested)
        builder_3.add_builder(builder_nested, label_prefix="builder_nested")

        builder_3.collapse_fixed_joints(joints_to_keep=["fixed_2", "builder_nested/fixed_1"])

        # After collapse:
        # - builder_nested/fixed_1 is retained
        # - body_1 and body_2 are merged (fixed_1 removed)
        # - builder_nested/body_3 and builder_nested/body_4 are merged (builder_nested/fixed_2 removed)
        # - Remaining bodies : body_1 (merged), body_3, body_4, builder_nested/body_1, builder_nested/body_2, builder_nested/body_3 (merged)
        # - Remaining joints : rev_1, fixed_2, builder_nested/fixed_1, builder_nested/rev_1

        self.assertIn("fixed_2", builder_3.joint_label)
        self.assertIn("builder_nested/fixed_1", builder_3.joint_label)
        self.assertEqual(builder_3.body_count, 6)
        self.assertEqual(builder_3.joint_count, 4)
        self.assertAlmostEqual(builder_3.body_mass[0], 2.0)
        self.assertAlmostEqual(builder_3.body_mass[1], 1.0)
        self.assertAlmostEqual(builder_3.body_mass[2], 1.0)
        self.assertAlmostEqual(builder_3.body_mass[3], 1.0)
        self.assertAlmostEqual(builder_3.body_mass[4], 1.0)
        self.assertAlmostEqual(builder_3.body_mass[5], 2.0)

        # Testing the warning when joints_to_keep contains a joint whose child has zero or negative mass
        builder_4 = ModelBuilder()
        b0 = builder_4.add_link(label="body_1", mass=1.0)
        b1 = builder_4.add_link(label="body_2", mass=0.0)
        j1 = builder_4.add_joint_fixed(parent=b0, child=b1, label="fixed_1")
        builder_4.add_articulation([j1])

        with self.assertWarns(UserWarning) as cm:
            builder_4.collapse_fixed_joints(joints_to_keep=["fixed_1"])
        self.assertIn("Skipped joint fixed_1 has a child body_2 with zero or negative mass", str(cm.warning))

    def test_collapse_fixed_joints_preserves_loop_closure(self):
        """Test that collapse_fixed_joints retains loop-closing joints.

        Covers two symmetric cases:
        1. The merged-away body is the loop joint's *parent* (parent remapping).
        2. The merged-away body is the loop joint's *child* (child remapping).
        """

        # --- Case 1: merged body is the loop joint's parent ---
        # world --(free)--> b0 --(revolute)--> b1 --(fixed)--> b2 --(revolute, loop)--> b0
        # After collapse b2 merges into b1; loop joint parent must remap b2 -> b1
        builder = ModelBuilder()
        b0 = builder.add_link(label="b0", mass=1.0)
        j0 = builder.add_joint_free(parent=-1, child=b0)
        b1 = builder.add_link(label="b1", mass=1.0)
        j1 = builder.add_joint_revolute(parent=b0, child=b1, axis=wp.vec3(0, 0, 1))
        b2 = builder.add_link(label="b2", mass=1.0)
        j2 = builder.add_joint_fixed(parent=b1, child=b2)
        builder.add_joint_revolute(parent=b2, child=b0, axis=wp.vec3(0, 0, 1), label="loop_b2_b0")
        builder.add_articulation([j0, j1, j2])

        builder.collapse_fixed_joints()

        self.assertEqual(builder.body_count, 2)
        self.assertEqual(builder.joint_count, 3)
        self.assertIn("loop_b2_b0", builder.joint_label)
        loop_i = builder.joint_label.index("loop_b2_b0")
        self.assertEqual(
            builder.joint_parent[loop_i],
            builder.body_label.index("b1"),
            "Loop joint parent should be remapped from b2 to b1",
        )
        self.assertEqual(
            builder.joint_child[loop_i], builder.body_label.index("b0"), "Loop joint child (b0) should be unchanged"
        )

        # --- Case 2: merged body is the loop joint's child ---
        # world --(free)--> b0 --(fixed)--> b1
        # world --(free)--> b2 --(revolute, loop)--> b1
        # After collapse b1 merges into b0; loop joint child must remap b1 -> b0
        builder = ModelBuilder()
        b0 = builder.add_link(label="b0", mass=1.0)
        j0 = builder.add_joint_free(parent=-1, child=b0)
        b1 = builder.add_link(label="b1", mass=1.0)
        j_fixed = builder.add_joint_fixed(parent=b0, child=b1, label="fixed_b0_b1")
        b2 = builder.add_link(label="b2", mass=1.0)
        j2 = builder.add_joint_free(parent=-1, child=b2)
        builder.add_joint_revolute(parent=b2, child=b1, axis=wp.vec3(0, 0, 1), label="loop_b2_b1")
        builder.add_articulation([j0, j_fixed])
        builder.add_articulation([j2])

        builder.collapse_fixed_joints()

        # b1 is merged into b0 -> 2 bodies (b0, b2)
        self.assertEqual(builder.body_count, 2)
        # the loop joint survives and is remapped from b2 -> b1 to b2 -> b0
        self.assertIn("loop_b2_b1", builder.joint_label)
        loop_i = builder.joint_label.index("loop_b2_b1")
        self.assertEqual(builder.joint_parent[loop_i], builder.body_label.index("b2"))
        self.assertEqual(builder.joint_child[loop_i], builder.body_label.index("b0"))

    def test_collapse_preserves_world_fixed_loop_child(self):
        """Keep a loop's fixed support regardless of which articulation is visited first."""
        for labels in (["bar", "wrist"], ["wrist", "bar"]):
            with self.subTest(labels=labels):
                builder = ModelBuilder()
                inertia = wp.mat33(np.eye(3))
                bodies = {label: builder.add_link(label=label, mass=1.0, inertia=inertia) for label in labels}
                bar, wrist = bodies["bar"], bodies["wrist"]
                hand = builder.add_link(label="hand", mass=1.0, inertia=inertia)
                builder.add_articulation([builder.add_joint_fixed(-1, bar, label="support")])
                free = builder.add_joint_free(wrist)
                offset = wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity())
                fixed = builder.add_joint_fixed(wrist, hand, parent_xform=offset)
                builder.add_articulation([free, fixed])
                builder.add_joint_ball(hand, bar, label="grip", enabled=False)

                builder.collapse_fixed_joints()
                model = builder.finalize(device="cpu")

                self.assertEqual(model.body_label, labels)
                grip = model.joint_label.index("grip")
                self.assertEqual(model.joint_parent.numpy()[grip], wrist)
                self.assertEqual(model.joint_child.numpy()[grip], bar)
                self.assertFalse(model.joint_enabled.numpy()[grip])
                np.testing.assert_allclose(model.joint_X_p.numpy()[grip], np.asarray(offset), atol=1e-6)

    def test_collapse_kept_weld_preserves_world_mount(self):
        """Keep the support's world mount even when a retained weld reaches it first."""
        for labels in (["hand", "support"], ["support", "hand"]):
            with self.subTest(labels=labels):
                builder = ModelBuilder()
                inertia = wp.mat33(np.eye(3))
                bodies = {label: builder.add_link(label=label, mass=1.0, inertia=inertia) for label in labels}
                hand, support = bodies["hand"], bodies["support"]
                builder.add_articulation([builder.add_joint_free(hand, label="free")])
                builder.add_articulation([builder.add_joint_fixed(-1, support, label="mount")])
                builder.add_joint_fixed(hand, support, label="weld")

                builder.collapse_fixed_joints(joints_to_keep=["weld"])
                model = builder.finalize(device="cpu")

                self.assertEqual(model.body_label, labels)
                self.assertEqual(model.joint_label, ["free", "mount", "weld"])
                np.testing.assert_array_equal(model.joint_parent.numpy(), [-1, -1, hand])
                np.testing.assert_array_equal(model.joint_child.numpy(), [hand, support, support])

    def test_collapse_prefers_articulated_joint_over_earlier_weld(self):
        """Keep the articulated hinge in either creation order with a parallel loop weld."""
        for weld_first in (True, False):
            with self.subTest(weld_first=weld_first):
                builder = ModelBuilder()
                inertia = wp.mat33(np.eye(3))
                hand, base, link = (
                    builder.add_link(label=label, mass=1.0, inertia=inertia) for label in ("hand", "base", "link")
                )
                builder.add_articulation([builder.add_joint_free(hand, label="hand_free")])
                builder.add_joint_ball(hand, link, enabled=False, label="grip")
                with self.assertWarnsRegex(UserWarning, "undefined semantics"):
                    if weld_first:
                        builder.add_joint_fixed(base, link, label="weld")
                    free = builder.add_joint_free(base, label="free")
                    hinge = builder.add_joint_revolute(base, link, label="hinge")
                    if not weld_first:
                        builder.add_joint_fixed(base, link, label="weld")
                builder.add_articulation([free, hinge])

                with self.assertWarnsRegex(newton.NewtonWarning, r"FIXED loop-closing joints \('weld'\)"):
                    builder.collapse_fixed_joints()
                model = builder.finalize(device="cpu")

                self.assertEqual(model.body_label, ["hand", "base", "link"])
                self.assertEqual(model.joint_label, ["hand_free", "grip", "free", "hinge"])
                np.testing.assert_array_equal(model.joint_parent.numpy(), [-1, hand, -1, base])
                np.testing.assert_array_equal(model.joint_child.numpy(), [hand, link, base, link])
                self.assertFalse(model.joint_enabled.numpy()[1])

    def test_collapse_preserves_standalone_world_joint(self):
        """Enter the hinge chain through its standalone free joint before either closing weld."""
        for weld_to_world, keep in ((False, False), (True, False), (True, True)):
            for labels in (["root", "link", "tip"], ["tip", "link", "root"]):
                with self.subTest(weld_to_world=weld_to_world, keep=keep, labels=labels):
                    builder = ModelBuilder()
                    inertia = wp.mat33(np.eye(3))
                    bodies = {label: builder.add_link(label=label, mass=1.0, inertia=inertia) for label in labels}
                    root, link, tip = bodies["root"], bodies["link"], bodies["tip"]
                    builder.add_joint_free(root)
                    builder.add_articulation(
                        [builder.add_joint_revolute(root, link), builder.add_joint_revolute(link, tip)]
                    )
                    parent, child = (-1, tip) if weld_to_world else (tip, root)
                    weld = builder.add_joint_fixed(parent, child, label="weld")

                    if keep:
                        result = builder.collapse_fixed_joints(joints_to_keep=["weld"])
                        self.assertEqual(builder.joint_label[result["joint_remap"][weld]], "weld")
                    else:
                        with self.assertWarnsRegex(newton.NewtonWarning, r"FIXED loop-closing joints \('weld'\)"):
                            builder.collapse_fixed_joints()
                    model = builder.finalize(device="cpu")

                    self.assertEqual(model.body_label, labels)
                    expected = [(-1, root), (root, link), (link, tip)]
                    if keep:
                        expected.append((parent, child))
                    np.testing.assert_array_equal(
                        np.column_stack((model.joint_parent.numpy(), model.joint_child.numpy())), expected
                    )

    def test_collapse_enters_closed_chain_through_deferred_joint(self):
        """Enter a closed chain connected to the base only by a deferred ball joint."""
        for parent, child, keep in (("base", "root", False), ("root", "base", True), ("base", "link", False)):
            with self.subTest(parent=parent, child=child, keep=keep):
                builder = ModelBuilder()
                inertia = wp.mat33(np.eye(3))
                # Put the tip first so that body order alone cannot identify the root.
                labels = ["base", "tip", "link", "root"]
                bodies = {label: builder.add_link(label=label, mass=1.0, inertia=inertia) for label in labels}
                base, root, link, tip = bodies["base"], bodies["root"], bodies["link"], bodies["tip"]
                builder.add_articulation([builder.add_joint_free(base)])
                builder.add_articulation(
                    [builder.add_joint_revolute(root, link), builder.add_joint_revolute(link, tip)]
                )
                builder.add_joint_ball(bodies[parent], bodies[child])
                weld = builder.add_joint_fixed(tip, root, label="weld")

                result = builder.collapse_fixed_joints(joints_to_keep=[weld] if keep else [])
                model = builder.finalize(device="cpu")

                self.assertEqual(model.body_label, labels)
                self.assertEqual(weld in result["joint_remap"], keep)
                expected = [(-1, base), (root, link), (link, tip), (bodies[parent], bodies[child])]
                if keep:
                    expected.append((tip, root))
                np.testing.assert_array_equal(
                    np.column_stack((model.joint_parent.numpy(), model.joint_child.numpy())), expected
                )

    def test_collapse_preserves_loop_to_articulation_root(self):
        """Preserve a world-fixed loop child that serves only as an articulation parent."""
        for labels in (["support", "wrist"], ["wrist", "support"]):
            with self.subTest(labels=labels):
                builder = ModelBuilder()
                inertia = wp.mat33(np.eye(3))
                bodies = {label: builder.add_link(label=label, mass=1.0, inertia=inertia) for label in labels}
                support, wrist = bodies["support"], bodies["wrist"]
                link = builder.add_link(label="link", mass=1.0, inertia=inertia)
                builder.add_joint_fixed(-1, support)
                builder.add_articulation([builder.add_joint_revolute(support, link)])
                builder.add_articulation([builder.add_joint_free(wrist)])
                builder.add_joint_ball(wrist, support)

                builder.collapse_fixed_joints()
                model = builder.finalize(device="cpu")

                self.assertEqual(model.body_label, [*labels, "link"])
                np.testing.assert_array_equal(model.joint_parent.numpy(), [-1, support, -1, wrist])
                np.testing.assert_array_equal(model.joint_child.numpy(), [support, link, wrist, support])

    def test_collapse_keeps_loop_endpoints_distinct(self):
        """Collapse the intermediate link without turning a loop into a self-joint."""
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                builder = ModelBuilder()
                inertia = wp.mat33(np.eye(3))
                base, support, spacer, link = (
                    builder.add_link(label=label, mass=1.0, inertia=inertia)
                    for label in ("base", "support", "spacer", "link")
                )
                free = builder.add_joint_free(base)
                hinge = builder.add_joint_revolute(support, link)
                builder.add_articulation([free, hinge])
                builder.add_joint_fixed(base, spacer)
                builder.add_joint_fixed(spacer, support, label="mount")
                parent, child = (support, base) if reverse else (base, support)
                builder.add_joint_ball(parent, child, label="loop")

                builder.collapse_fixed_joints()
                model = builder.finalize(device="cpu")

                self.assertEqual(model.body_label, ["base", "support", "link"])
                mount = model.joint_label.index("mount")
                loop = model.joint_label.index("loop")
                np.testing.assert_array_equal(model.joint_parent.numpy()[[mount, loop]], [base, parent])
                np.testing.assert_array_equal(model.joint_child.numpy()[[mount, loop]], [support, child])

    def test_articulation_validation_contiguous(self):
        """Test that articulation requires contiguous joint indices"""
        builder = ModelBuilder()

        # Create links
        link1 = builder.add_link(mass=1.0)
        link2 = builder.add_link(mass=1.0)
        link3 = builder.add_link(mass=1.0)
        link4 = builder.add_link(mass=1.0)

        # Create joints
        joint1 = builder.add_joint_revolute(parent=-1, child=link1)
        joint2 = builder.add_joint_revolute(parent=link1, child=link2)
        joint3 = builder.add_joint_revolute(parent=link2, child=link3)
        joint4 = builder.add_joint_revolute(parent=link3, child=link4)

        # Test valid contiguous articulation
        builder.add_articulation([joint1, joint2, joint3, joint4])  # Should work

        # Test non-contiguous articulation should fail
        builder2 = ModelBuilder()
        link1 = builder2.add_link(mass=1.0)
        link2 = builder2.add_link(mass=1.0)
        link3 = builder2.add_link(mass=1.0)

        j1 = builder2.add_joint_revolute(parent=-1, child=link1)
        j2 = builder2.add_joint_revolute(parent=link1, child=link2)
        # Create a joint for another articulation to create a gap
        other_link = builder2.add_link(mass=1.0)
        _j_other = builder2.add_joint_revolute(parent=-1, child=other_link)
        j3 = builder2.add_joint_revolute(parent=link2, child=link3)

        # This should fail because [j1, j2, j3] are not contiguous (j_other is in between)
        with self.assertRaises(ValueError) as context:
            builder2.add_articulation([j1, j2, j3])
        self.assertIn("contiguous", str(context.exception))

    def test_articulation_validation_monotonic(self):
        """Test that articulation requires monotonically increasing joint indices"""
        builder = ModelBuilder()

        # Create links
        link1 = builder.add_link(mass=1.0)
        link2 = builder.add_link(mass=1.0)

        # Create joints
        joint1 = builder.add_joint_revolute(parent=-1, child=link1)
        joint2 = builder.add_joint_revolute(parent=link1, child=link2)

        # Test joints in wrong order (not monotonic)
        with self.assertRaises(ValueError) as context:
            builder.add_articulation([joint2, joint1])  # Wrong order
        self.assertIn("monotonically increasing", str(context.exception))

    def test_articulation_validation_empty(self):
        """Test that articulation requires at least one joint"""
        builder = ModelBuilder()

        # Test empty articulation should fail
        with self.assertRaises(ValueError) as context:
            builder.add_articulation([])
        self.assertIn("no joints", str(context.exception))

    def test_articulation_validation_world_mismatch(self):
        """Test that all joints in articulation must belong to same world"""
        builder = ModelBuilder()

        # Create joints in world 0
        builder.begin_world()
        link1 = builder.add_link(mass=1.0)
        joint1 = builder.add_joint_revolute(parent=-1, child=link1)
        builder.end_world()

        # Create joint in world 1
        builder.begin_world()
        link2 = builder.add_link(mass=1.0)
        joint2 = builder.add_joint_revolute(parent=-1, child=link2)

        # Try to create articulation from joints in different worlds (while still in world 1)
        with self.assertRaises(ValueError) as context:
            builder.add_articulation([joint1, joint2])
        self.assertIn("world", str(context.exception).lower())
        builder.end_world()

    def test_articulation_validation_tree_structure(self):
        """Test that articulation validates tree structure (no multiple parents)"""
        builder = ModelBuilder()

        # Create links
        link1 = builder.add_link(mass=1.0)
        link2 = builder.add_link(mass=1.0)
        link3 = builder.add_link(mass=1.0)

        # Create joints that would form invalid tree (link2 has two parents)
        joint1 = builder.add_joint_revolute(parent=-1, child=link1)
        joint2 = builder.add_joint_revolute(parent=link1, child=link2)
        joint3 = builder.add_joint_revolute(parent=link3, child=link2)  # link2 already has parent link1

        # This should fail because link2 has multiple parents
        with self.assertRaises(ValueError) as context:
            builder.add_articulation([joint1, joint2, joint3])
        self.assertIn("multiple parents", str(context.exception))

    def test_articulation_validation_duplicate_joint(self):
        """Test that adding a joint to multiple articulations raises an error"""
        builder = ModelBuilder()

        # Create links and joints
        link1 = builder.add_link(mass=1.0)
        link2 = builder.add_link(mass=1.0)

        joint1 = builder.add_joint_revolute(parent=-1, child=link1)
        joint2 = builder.add_joint_revolute(parent=link1, child=link2)

        # Add joints to first articulation
        builder.add_articulation([joint1, joint2])

        # Create another joint
        link3 = builder.add_link(mass=1.0)
        joint3 = builder.add_joint_revolute(parent=link2, child=link3)

        # Try to add joint2 (already in articulation) to a new articulation
        with self.assertRaises(ValueError) as context:
            builder.add_articulation([joint2, joint3])
        self.assertIn("already belongs to articulation", str(context.exception))
        self.assertIn("joint_2", str(context.exception))  # joint2's key

    def test_articulation_validation_rejects_cross_articulation_joint(self):
        """Reject joints that connect separate articulations during finalization."""
        builder = ModelBuilder()

        base = builder.add_link(label="base")
        base_joint = builder.add_joint_revolute(parent=-1, child=base, label="base_joint")
        builder.add_articulation([base_joint], label="base_articulation")

        pendulum = builder.add_link(label="pendulum")
        mount_joint = builder.add_joint_revolute(parent=base, child=pendulum, label="mount_joint")
        builder.add_articulation([mount_joint], label="pendulum_articulation")

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("pendulum_articulation", error_msg)
        self.assertIn("mount_joint", error_msg)
        self.assertIn("base", error_msg)
        self.assertIn("cannot be connected", error_msg)

    def test_articulation_validation_body_in_multiple_articulations(self):
        """Allow parent bodies shared with the joint's articulation and reject others."""
        builder = ModelBuilder()

        root_b = builder.add_link(label="root_b")
        shared = builder.add_link(label="shared")
        child_b = builder.add_link(label="child_b")
        joint_b_root = builder.add_joint_revolute(parent=-1, child=root_b, label="joint_b_root")
        joint_b_shared = builder.add_joint_revolute(parent=root_b, child=shared, label="joint_b_shared")
        joint_b_child = builder.add_joint_revolute(parent=shared, child=child_b, label="joint_b_child")
        builder.add_articulation([joint_b_root, joint_b_shared, joint_b_child], label="articulation_b")

        joint_a = builder.add_joint_revolute(parent=-1, child=shared, label="joint_a")
        builder.add_articulation([joint_a], label="articulation_a")

        # ``shared`` is a child in both articulations, so ``joint_b_child`` stays within articulation B.
        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.joint_ancestor.numpy(), [-1, joint_b_root, joint_b_shared, -1])

        child_c = builder.add_link(label="child_c")
        joint_c = builder.add_joint_revolute(parent=shared, child=child_c, label="joint_c")
        builder.add_articulation([joint_c], label="articulation_c")

        with self.assertRaises(ValueError) as context:
            builder.finalize(device="cpu")

        error_msg = str(context.exception)
        self.assertIn("joint_c", error_msg)
        self.assertIn("articulation_c", error_msg)
        self.assertIn("articulation_b", error_msg)

    def test_joint_world_validation(self):
        """Test that joints validate parent/child bodies belong to current world"""
        builder = ModelBuilder()

        # Create body in world 0
        builder.begin_world()
        link1 = builder.add_link(mass=1.0)
        builder.end_world()

        # Switch to world 1 and try to create joint with body from world 0
        builder.begin_world()
        link2 = builder.add_link(mass=1.0)

        # This should fail because link1 is in world 0 but we're in world 1
        with self.assertRaises(ValueError) as context:
            builder.add_joint_revolute(parent=link1, child=link2)
        self.assertIn("world", str(context.exception).lower())
        builder.end_world()

    def test_articulation_validation_orphan_joint(self):
        """Test that joints not belonging to an articulation raise an error on finalize."""
        builder = ModelBuilder()
        parent = builder.add_link()
        child = builder.add_link()

        builder.add_joint_revolute(parent=parent, child=child, label="orphan_joint")

        # finalize() should raise ValueError about orphan joints
        with self.assertRaises(ValueError) as context:
            builder.finalize()

        self.assertIn("not belonging to any articulation", str(context.exception))
        self.assertIn("orphan_joint", str(context.exception))

    def test_articulation_validation_rejects_standalone_world_root(self):
        """Test that a world-root joint outside any articulation is rejected."""
        builder = ModelBuilder()
        body = builder.add_link()
        builder.add_joint_fixed(parent=-1, child=body, label="standalone_root")

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        self.assertIn("not belonging to any articulation", str(context.exception))
        self.assertIn("standalone_root", str(context.exception))

    def test_articulation_validation_world_chain_rejected(self):
        """A two-link chain to world without an articulation is rejected."""
        builder = newton.ModelBuilder()
        link_a = builder.add_link()
        link_b = builder.add_link()
        builder.add_joint_revolute(parent=-1, child=link_a, label="root_joint")
        builder.add_joint_revolute(parent=link_a, child=link_b, label="elbow_joint")

        with self.assertRaises(ValueError) as context:
            builder.finalize()
        self.assertIn("not belonging to any articulation", str(context.exception))

    def test_articulation_validation_multiple_orphan_joints(self):
        """Test error message shows multiple orphan joints."""
        builder = ModelBuilder()
        body1 = builder.add_link()
        body2 = builder.add_link()
        body3 = builder.add_link()

        # Add multiple non-root joints without articulations.
        builder.add_joint_revolute(parent=body1, child=body2, label="first_joint")
        builder.add_joint_revolute(parent=body2, child=body3, label="second_joint")

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("2 joint(s)", error_msg)
        self.assertIn("first_joint", error_msg)
        self.assertIn("second_joint", error_msg)

    def test_validate_structure_invalid_joint_parent(self):
        """Test that _validate_structure catches invalid joint_parent references."""
        builder = ModelBuilder()
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_revolute(parent=-1, child=body, label="test_joint")
        builder.add_articulation([joint])

        # Manually set invalid parent body reference
        builder.joint_parent[0] = 999  # Invalid body index

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Invalid body reference", error_msg)
        self.assertIn("joint_parent", error_msg)
        self.assertIn("test_joint", error_msg)

    def test_validate_structure_invalid_joint_child(self):
        """Test that _validate_structure catches invalid joint_child references."""
        builder = ModelBuilder()
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_revolute(parent=-1, child=body, label="test_joint")
        builder.add_articulation([joint])

        # Manually set invalid child body reference (child cannot be -1)
        builder.joint_child[0] = -1  # Invalid: child cannot be world

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Invalid body reference", error_msg)
        self.assertIn("joint_child", error_msg)
        self.assertIn("Child cannot be the world", error_msg)

    def test_validate_structure_self_referential_joint(self):
        """Test that _validate_structure catches self-referential joints."""
        builder = ModelBuilder()
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_revolute(parent=-1, child=body, label="self_ref_joint")
        builder.add_articulation([joint])

        # Manually set parent == child (self-referential)
        builder.joint_parent[0] = body
        builder.joint_child[0] = body

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Self-referential joint", error_msg)
        self.assertIn("self_ref_joint", error_msg)

    def test_validate_joint_ordering_correct_order(self):
        """Test that validate_joint_ordering passes for correctly ordered joints."""
        builder = ModelBuilder()

        # Create a simple chain in DFS order
        body1 = builder.add_link(mass=1.0)
        body2 = builder.add_link(mass=1.0)
        body3 = builder.add_link(mass=1.0)

        joint1 = builder.add_joint_revolute(parent=-1, child=body1)
        joint2 = builder.add_joint_revolute(parent=body1, child=body2)
        joint3 = builder.add_joint_revolute(parent=body2, child=body3)
        builder.add_articulation([joint1, joint2, joint3])

        # Should not warn
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = builder.validate_joint_ordering()
            ordering_warnings = [warning for warning in w if "DFS topological order" in str(warning.message)]
            self.assertEqual(len(ordering_warnings), 0)

        self.assertTrue(result)

    def test_validate_joint_ordering_incorrect_order(self):
        """Test that validate_joint_ordering warns for incorrectly ordered joints."""
        builder = ModelBuilder()

        # Create a chain: world -> body1 -> body2 -> body3
        body1 = builder.add_link(mass=1.0)
        body2 = builder.add_link(mass=1.0)
        body3 = builder.add_link(mass=1.0)

        # Create joints in WRONG order: joint3 (body2->body3) comes BEFORE joint2 (body1->body2)
        # This is invalid because body2 hasn't been processed yet when we try to process joint3
        joint1 = builder.add_joint_revolute(parent=-1, child=body1)
        joint3 = builder.add_joint_revolute(parent=body2, child=body3)  # Out of order - parent not processed
        joint2 = builder.add_joint_revolute(parent=body1, child=body2)
        builder.add_articulation([joint1, joint3, joint2])  # Wrong order: should be [joint1, joint2, joint3]

        # Should warn about non-DFS order
        with self.assertWarns(UserWarning) as cm:
            result = builder.validate_joint_ordering()

        self.assertFalse(result)
        self.assertIn("DFS topological order", str(cm.warning))

    def test_skip_validation_joint_ordering_default(self):
        """Test that joint ordering validation is skipped by default."""
        builder = ModelBuilder()

        # Create a chain: world -> body1 -> body2 -> body3
        body1 = builder.add_link(mass=1.0)
        body2 = builder.add_link(mass=1.0)
        body3 = builder.add_link(mass=1.0)

        # Create joints in WRONG order for the chain
        joint1 = builder.add_joint_revolute(parent=-1, child=body1)
        joint3 = builder.add_joint_revolute(parent=body2, child=body3)  # Out of order
        joint2 = builder.add_joint_revolute(parent=body1, child=body2)
        builder.add_articulation([joint1, joint3, joint2])

        # By default (skip_validation_joint_ordering=True), should not warn
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            builder.finalize()
            ordering_warnings = [warning for warning in w if "DFS topological order" in str(warning.message)]
            self.assertEqual(len(ordering_warnings), 0)

    def test_enable_validation_joint_ordering(self):
        """Test that joint ordering validation can be enabled."""
        builder = ModelBuilder()

        # Create a chain: world -> body1 -> body2 -> body3
        body1 = builder.add_link(mass=1.0)
        body2 = builder.add_link(mass=1.0)
        body3 = builder.add_link(mass=1.0)

        # Create joints in WRONG order for the chain
        joint1 = builder.add_joint_revolute(parent=-1, child=body1)
        joint3 = builder.add_joint_revolute(parent=body2, child=body3)  # Out of order
        joint2 = builder.add_joint_revolute(parent=body1, child=body2)
        builder.add_articulation([joint1, joint3, joint2])

        # With skip_validation_joint_ordering=False, should warn
        with self.assertWarns(UserWarning) as cm:
            builder.finalize(skip_validation_joint_ordering=False)

        self.assertIn("DFS topological order", str(cm.warning))

    def test_joint_mimic_metadata_and_evaluation(self):
        """Verify joint-owned mimic metadata evaluates scalar coordinates."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_link() for _ in range(2)]
        reference = builder.add_joint_revolute(parent=-1, child=bodies[0], axis=newton.Axis.Z)
        follower = builder.add_joint_revolute(parent=bodies[0], child=bodies[1], axis=newton.Axis.Z)
        builder.set_joint_mimic(follower, reference, coeffs=(0.5, 2.0))
        builder.add_articulation([reference, follower])

        self.assertEqual(builder.joint_mimic_joint, [-1, reference])
        np.testing.assert_allclose(
            builder.joint_mimic_coeffs,
            [(0.0, 1.0), (0.5, 2.0)],
        )

        model = builder.finalize()

        np.testing.assert_array_equal(model.joint_mimic_joint.numpy(), [-1, reference])
        np.testing.assert_allclose(
            model.joint_mimic_coeffs.numpy(),
            [(0.0, 1.0), (0.5, 2.0)],
        )

        state_in = model.state()
        state_out = model.state()
        state_in.joint_q.assign([1.25, 99.0])
        state_in.joint_qd.assign([2.0, 99.0])

        newton.eval_mimic(model, state_in, state_out)

        np.testing.assert_allclose(state_in.joint_q.numpy(), [1.25, 99.0])
        np.testing.assert_allclose(state_in.joint_qd.numpy(), [2.0, 99.0])
        np.testing.assert_allclose(state_out.joint_q.numpy(), [1.25, 3.0])
        np.testing.assert_allclose(state_out.joint_qd.numpy(), [2.0, 4.0])

        newton.eval_mimic(model, state_in)
        np.testing.assert_allclose(state_in.joint_q.numpy(), [1.25, 3.0])
        np.testing.assert_allclose(state_in.joint_qd.numpy(), [2.0, 4.0])

    def test_joint_mimic_vectorized_evaluation(self):
        """Verify mimic coefficients apply componentwise to multi-DOF joints."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_link() for _ in range(2)]
        axis = newton.ModelBuilder.JointDofConfig.create_unlimited
        axes = [axis(newton.Axis.X), axis(newton.Axis.Y), axis(newton.Axis.Z)]
        reference = builder.add_joint_d6(parent=-1, child=bodies[0], linear_axes=axes)
        follower = builder.add_joint_d6(parent=bodies[0], child=bodies[1], linear_axes=axes)
        builder.add_articulation([reference, follower])
        builder.set_joint_mimic(follower, reference, coeffs=(-0.5, 2.0))

        model = builder.finalize()
        state = model.state()
        state.joint_q.assign([1.0, 2.0, 3.0, 99.0, 99.0, 99.0])
        state.joint_qd.assign([4.0, 5.0, 6.0, 99.0, 99.0, 99.0])

        newton.eval_mimic(model, state)

        np.testing.assert_allclose(state.joint_q.numpy(), [1.0, 2.0, 3.0, 1.5, 3.5, 5.5])
        np.testing.assert_allclose(state.joint_qd.numpy(), [4.0, 5.0, 6.0, 8.0, 10.0, 12.0])

    def test_joint_mimic_rejects_chains(self):
        """Verify mimic relationships cannot form chains in either authoring order."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_link() for _ in range(3)]
        joint0 = builder.add_joint_revolute(parent=-1, child=bodies[0])
        joint1 = builder.add_joint_revolute(parent=bodies[0], child=bodies[1])
        joint2 = builder.add_joint_revolute(parent=bodies[1], child=bodies[2])

        builder.set_joint_mimic(joint1, joint0)
        with self.assertRaisesRegex(ValueError, "Reference joint 1 is already a mimic joint"):
            builder.set_joint_mimic(joint2, joint1)
        with self.assertRaisesRegex(ValueError, "Follower joint 0 is already referenced"):
            builder.set_joint_mimic(joint0, joint2)

        builder.set_joint_mimic(joint1, None)
        self.assertEqual(builder.joint_mimic_joint[joint1], -1)
        self.assertEqual(builder.joint_mimic_coeffs[joint1], (0.0, 1.0))

    def test_joint_mimic_validates_final_articulations(self):
        """Reject deferred cross-articulation mimics unless validation is disabled."""
        for assigned_before_mimic in (None, "reference", "follower"):
            with self.subTest(assigned_before_mimic=assigned_before_mimic):
                builder = newton.ModelBuilder()
                bodies = [builder.add_link() for _ in range(2)]
                reference = builder.add_joint_revolute(parent=-1, child=bodies[0])
                follower = builder.add_joint_revolute(parent=-1, child=bodies[1])
                if assigned_before_mimic == "follower":
                    reference, follower = follower, reference
                if assigned_before_mimic == "reference":
                    builder.add_articulation([reference])
                elif assigned_before_mimic == "follower":
                    builder.add_articulation([follower])
                builder.set_joint_mimic(follower, reference)
                if assigned_before_mimic != "reference":
                    builder.add_articulation([reference])
                if assigned_before_mimic != "follower":
                    builder.add_articulation([follower])
                with self.assertRaisesRegex(ValueError, "Mimic joints must belong to the same articulation"):
                    builder.finalize(device="cpu")

        # Reuse the final rejected builder to exercise both validation opt-outs.
        for kwargs in ({"skip_validation_joints": True}, {"skip_all_validations": True}):
            with self.subTest(**kwargs):
                model = builder.finalize(device="cpu", **kwargs)
                self.assertEqual(model.joint_mimic_joint.numpy()[follower], reference)

    def test_joint_mimic_preserves_unassigned_articulations(self):
        """Finalize standalone or mixed mimic pairs without imposing Featherstone's restriction."""
        for membership in ("neither", "reference", "follower"):
            with self.subTest(membership=membership):
                builder = newton.ModelBuilder()
                bodies = [builder.add_link() for _ in range(2)]
                reference = builder.add_joint_revolute(parent=-1, child=bodies[0])
                follower = builder.add_joint_revolute(parent=-1, child=bodies[1])
                builder.set_joint_mimic(follower, reference)
                if membership == "reference":
                    builder.add_articulation([reference])
                if membership == "follower":
                    builder.add_articulation([follower])
                # Joints outside articulations are rejected by default; this test only
                # checks that mimic metadata survives finalize.
                model = builder.finalize(device="cpu", skip_validation_joints=True)
                np.testing.assert_array_equal(model.joint_mimic_joint.numpy(), [-1, reference])

    def test_joint_mimic_validates_dimensions(self):
        """Accept supported mimic types with matching dimensions and reject unsupported types."""
        builder = newton.ModelBuilder()
        bodies = [builder.add_link() for _ in range(3)]
        axis = newton.ModelBuilder.JointDofConfig.create_unlimited
        reference = builder.add_joint_revolute(parent=-1, child=bodies[0])
        d6_scalar = builder.add_joint_d6(
            parent=bodies[0],
            child=bodies[1],
            angular_axes=[axis(newton.Axis.Z)],
        )
        d6_vector = builder.add_joint_d6(
            parent=bodies[1],
            child=bodies[2],
            linear_axes=[axis(newton.Axis.X), axis(newton.Axis.Y)],
        )

        builder.set_joint_mimic(d6_scalar, reference)
        self.assertEqual(builder.joint_mimic_joint[d6_scalar], reference)
        with self.assertRaisesRegex(ValueError, "matching position and velocity dimensions"):
            builder.set_joint_mimic(d6_vector, reference)

        prismatic = builder.add_joint_prismatic(parent=-1, child=builder.add_link())
        builder.set_joint_mimic(prismatic, reference)
        self.assertEqual(builder.joint_mimic_joint[prismatic], reference)

        for constructor in (
            builder.add_joint_ball,
            builder.add_joint_free,
            builder.add_joint_distance,
            builder.add_joint_rod,
            builder.add_joint_fixed,
        ):
            joint0 = constructor(parent=-1, child=builder.add_link())
            joint1 = constructor(parent=-1, child=builder.add_link())
            for follower, leader in ((joint0, reference), (reference, joint0), (joint1, joint0)):
                with self.subTest(joint_type=builder.joint_type[joint0], follower=follower, reference=leader):
                    mimic_joints = list(builder.joint_mimic_joint)
                    mimic_coeffs = list(builder.joint_mimic_coeffs)
                    with self.assertRaisesRegex(ValueError, "only support") as caught:
                        builder.set_joint_mimic(follower, leader, coeffs=(0.0, 2.0))
                    self.assertIn(
                        f"Follower joint {follower} has type {builder.joint_type[follower].name}", str(caught.exception)
                    )
                    self.assertIn(
                        f"reference joint {leader} has type {builder.joint_type[leader].name}", str(caught.exception)
                    )
                    self.assertEqual(builder.joint_mimic_joint, mimic_joints)
                    self.assertEqual(builder.joint_mimic_coeffs, mimic_coeffs)
            builder.set_joint_mimic(joint0, None)
            self.assertEqual(builder.joint_mimic_joint[joint0], -1)
            self.assertEqual(builder.joint_mimic_coeffs[joint0], (0.0, 1.0))

    def test_add_base_joint_fixed_to_parent(self):
        """Test that add_base_joint with parent creates fixed joint."""
        builder = ModelBuilder()
        parent_body = builder.add_link(xform=wp.transform((0, 0, 0), wp.quat_identity()), mass=1.0)
        parent_joint = builder.add_joint_fixed(parent=-1, child=parent_body)
        builder.add_articulation([parent_joint])  # Register parent body into an articulation

        child_body = builder.add_link(xform=wp.transform((1, 0, 0), wp.quat_identity()), mass=0.5)
        joint_id = builder._add_base_joint(child_body, parent=parent_body, floating=False)

        self.assertEqual(builder.joint_type[joint_id], newton.JointType.FIXED)
        self.assertEqual(builder.joint_parent[joint_id], parent_body)

    def test_collapse_fixed_joints_preserves_com_inertia(self):
        """Preserve inertia about the merged COM with offset and rotated inertial frames."""
        builder = ModelBuilder()
        root = builder.add_link(mass=1.0, com=wp.vec3(0, 0, 0.5), inertia=wp.mat33(np.diag([0.1, 0.2, 0.3])))
        child = builder.add_link(mass=3.0, com=wp.vec3(1, 0, 0), inertia=wp.mat33(np.diag([0.4, 0.6, 0.8])))
        root_joint = builder.add_joint_free(root)
        fixed_joint = builder.add_joint_fixed(
            root, child, parent_xform=wp.transform((0, 0, 2), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), wp.pi / 2))
        )
        builder.add_articulation([root_joint, fixed_joint])
        builder.collapse_fixed_joints()
        self.assertEqual(builder.body_count, 1)
        self.assertAlmostEqual(builder.body_mass[0], 4.0)
        np.testing.assert_allclose(builder.body_com[0], [0, 0.75, 1.625], atol=1e-6)
        expected = np.array([[3.1375, 0, 0], [0, 2.2875, -1.125], [0, -1.125, 1.85]])
        np.testing.assert_allclose(np.asarray(builder.body_inertia[0]).reshape(3, 3), expected, atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(builder.body_inv_inertia[0]).reshape(3, 3), np.linalg.inv(expected), atol=1e-6
        )


class TestParticleInputTypes(unittest.TestCase):
    POSITIONS = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.2), (0.3, 0.4, 1.0))

    @staticmethod
    def _build(convert):
        builder = newton.ModelBuilder()
        for position in TestParticleInputTypes.POSITIONS:
            builder.add_particle(convert(position), convert((0.0, 0.0, 0.0)), 1.0)
        builder.add_triangle(0, 1, 2)
        builder.add_edge(0, 1, 2, 3)
        return builder

    def test_triangle_and_edge_after_cloth_grid(self):
        """Triangles and edges can be added on particles created by add_cloth_grid."""
        builder = newton.ModelBuilder()
        builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=2,
            dim_y=2,
            cell_x=1.0,
            cell_y=1.0,
            mass=1.0,
        )
        self.assertAlmostEqual(builder.add_triangle(0, 2, 6), 2.0)
        edge = builder.add_edge(0, 8, 2, 6)
        self.assertAlmostEqual(builder.edge_rest_length[edge], math.sqrt(8.0), places=6)

    def test_triangle_and_edge_accept_any_vec3_particle_positions(self):
        """Triangles and edges built on tuple, list, or NumPy particle positions match the wp.vec3 result."""
        reference = self._build(lambda v: wp.vec3(*v))
        converters = {
            "tuple": tuple,
            "list": list,
            "numpy float32": lambda v: np.array(v, dtype=np.float32),
            "numpy float64": lambda v: np.array(v, dtype=np.float64),
        }
        for name, convert in converters.items():
            with self.subTest(positions=name):
                builder = self._build(convert)
                assert_np_equal(np.array(builder.tri_poses), np.array(reference.tri_poses), tol=1.0e-6)
                assert_np_equal(np.array(builder.tri_areas), np.array(reference.tri_areas), tol=1.0e-6)
                assert_np_equal(np.array(builder.edge_rest_angle), np.array(reference.edge_rest_angle), tol=1.0e-6)
                assert_np_equal(np.array(builder.edge_rest_length), np.array(reference.edge_rest_length), tol=1.0e-6)

    def test_grid_and_mesh_helpers_accept_any_vec3_and_quat(self):
        """Particle grid and mesh helpers accept tuple, list, and NumPy pos/vel/rot and match the Warp-typed result."""
        rot = (0.0, 0.0, math.sin(0.3), math.cos(0.3))
        pos = (1.0, 2.0, 3.0)
        vel = (0.1, 0.2, 0.3)
        tet_vertices = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        tet_indices = [0, 1, 2, 3]

        def cloth_grid(b, pos, rot, vel):
            b.add_cloth_grid(pos=pos, rot=rot, vel=vel, dim_x=2, dim_y=2, cell_x=0.5, cell_y=0.5, mass=1.0)

        def cloth_mesh(b, pos, rot, vel):
            b.add_cloth_mesh(
                pos=pos, rot=rot, scale=2.0, vel=vel, vertices=tet_vertices[:3], indices=[0, 1, 2], density=1.0
            )

        def particle_grid(b, pos, rot, vel):
            b.add_particle_grid(
                pos=pos,
                rot=rot,
                vel=vel,
                dim_x=2,
                dim_y=2,
                dim_z=2,
                cell_x=0.5,
                cell_y=0.5,
                cell_z=0.5,
                mass=1.0,
                jitter=0.0,
            )

        def soft_grid(b, pos, rot, vel):
            b.add_soft_grid(
                pos=pos, rot=rot, vel=vel, dim_x=1, dim_y=1, dim_z=1, cell_x=0.5, cell_y=0.5, cell_z=0.5,
                density=1.0, k_mu=1.0, k_lambda=1.0, k_damp=0.0,
            )  # fmt: skip

        def soft_mesh(b, pos, rot, vel):
            b.add_soft_mesh(
                pos=pos, rot=rot, scale=2.0, vel=vel, vertices=tet_vertices, indices=tet_indices, density=1.0,
                k_mu=1.0, k_lambda=1.0, k_damp=0.0,
            )  # fmt: skip

        converters = {
            "tuple": tuple,
            "list": list,
            "numpy": lambda v: np.array(v, dtype=np.float64),
        }
        for helper in (cloth_grid, cloth_mesh, particle_grid, soft_grid, soft_mesh):
            reference = newton.ModelBuilder()
            helper(reference, wp.vec3(*pos), wp.quat(*rot), wp.vec3(*vel))
            for name, convert in converters.items():
                with self.subTest(helper=helper.__name__, inputs=name):
                    builder = newton.ModelBuilder()
                    helper(builder, convert(pos), convert(rot), convert(vel))
                    assert_np_equal(np.array(builder.particle_q), np.array(reference.particle_q), tol=1.0e-6)
                    assert_np_equal(np.array(builder.particle_qd), np.array(reference.particle_qd), tol=1.0e-6)


class TestModelWorld(unittest.TestCase):
    def test_material_ids_allocate_on_first_assignment(self):
        """Keep shape material IDs implicit until a shape acquires a material."""
        template = newton.ModelBuilder()
        template.add_shape_sphere(-1, radius=0.1)
        scene = newton.ModelBuilder()
        scene.replicate(template, copy_count=3)
        material = scene.add_material("surface")

        self.assertIsNone(template._shape_material_id)
        self.assertIsNone(scene._shape_material_id)
        self.assertIsNone(scene.finalize(device="cpu").shape_material_id)
        # Configured pairs allocate IDs so that solver pair lookups have an array to read.
        paired = newton.ModelBuilder()
        paired.add_builder(scene)
        paired.set_material_pair("surface", "surface", mu=0.1)
        np.testing.assert_array_equal(paired.finalize(device="cpu").shape_material_id.numpy(), [-1, -1, -1])

        scene.add_shape_sphere(-1, radius=0.1, cfg=scene.ShapeConfig(material_id=material))
        scene.add_shape_sphere(-1, radius=0.1)
        model = scene.finalize(device="cpu")
        np.testing.assert_array_equal(model.shape_material_id.numpy(), [-1, -1, -1, material, -1])
        self.assertIsNone(model.material_pair_values)

    def test_material_pair_registry_reused_across_builder_copies(self):
        """Resolve same-source pairs consistently across batched, sequential, and multi-world copies."""
        template = newton.ModelBuilder()
        material = template.add_material("surface")
        template.set_material_pair(material, material, mu=0.25)
        template.add_shape_sphere(-1, radius=0.1, cfg=template.ShapeConfig(material_id=material))

        for separate_worlds in (False, True):
            with self.subTest(separate_worlds=separate_worlds):
                sequential = newton.ModelBuilder()
                sequential.add_material("surface")
                for _ in range(4):
                    if separate_worlds:
                        fresh = newton.ModelBuilder()
                        fresh_id = fresh.add_material("surface")
                        fresh.set_material_pair(fresh_id, fresh_id, mu=0.25)
                        fresh.add_shape_sphere(-1, radius=0.1, cfg=fresh.ShapeConfig(material_id=fresh_id))
                        sequential.add_world(fresh)
                    else:
                        sequential.add_builder(template)
                batched = newton.ModelBuilder()
                batched.add_material("surface")
                batched.replicate(template, copy_count=4, separate_worlds=separate_worlds)
                actual = sequential.finalize(device="cpu", material_pairs_per_world=True)
                expected = batched.finalize(device="cpu", material_pairs_per_world=True)
                self.assertEqual(actual.material_names, ("surface",))
                np.testing.assert_array_equal(actual.shape_material_id.numpy(), [0, 0, 0, 0])
                first, second = actual.shape_material_id.numpy()[:2]
                self.assertEqual(actual.get_material_pair_index(first, second), 0)
                self.assertEqual(actual.get_material_pair_index(0, first), 0)
                self.assertEqual(actual.material_pair_values.shape, (4 if separate_worlds else 1, 1))
                np.testing.assert_array_equal(
                    actual.material_pair_values.numpy(), expected.material_pair_values.numpy()
                )

        scene = newton.ModelBuilder()
        scene.add_builder(template)
        template.set_material_pair(material, material, mu=0.75)
        # Different values for a merged named pair usually indicate a name clash.
        with self.assertWarnsRegex(newton.NewtonWarning, r"\('surface', 'surface'\)"):
            scene.add_builder(template)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            scene.add_builder(template)
        other = newton.ModelBuilder()
        other.add_material("unused")
        other_material = other.add_material("surface")
        other.set_material_pair("surface", "surface", mu=0.75)
        other.add_shape_sphere(-1, radius=0.1, cfg=other.ShapeConfig(material_id=other_material))
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            scene.add_builder(other)
        model = scene.finalize(device="cpu")
        np.testing.assert_array_equal(model.shape_material_id.numpy(), [0, 0, 0, 0])
        np.testing.assert_array_equal(model.material_pair_values.numpy()["mu"], [[0.75]])
        self.assertEqual(model.get_material_pair_index("surface", "surface"), 0)
        self.assertEqual(model.get_material_pair_index("surface", "unused"), -1)
        self.assertEqual(model.get_material_pair_index("unknown", "surface"), -1)
        self.assertEqual(scene.add_material("surface"), 0)

    def test_add_world_with_open_edges(self):
        builder = ModelBuilder()

        dim_x = 16
        dim_y = 16

        world_builder = ModelBuilder()
        world_builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 0.0),
            vel=wp.vec3(0.1, 0.1, 0.0),
            rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi * 0.25),
            dim_x=dim_x,
            dim_y=dim_y,
            cell_x=1.0 / dim_x,
            cell_y=1.0 / dim_y,
            mass=1.0,
        )

        world_count = 2
        world_offsets = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

        builder_open_edge_count = np.sum(np.array(builder.edge_indices) == -1)
        world_builder_open_edge_count = np.sum(np.array(world_builder.edge_indices) == -1)

        for i in range(world_count):
            xform = wp.transform(world_offsets[i], wp.quat_identity())
            builder.add_world(world_builder, xform)

        self.assertEqual(
            np.sum(np.array(builder.edge_indices) == -1),
            builder_open_edge_count + world_count * world_builder_open_edge_count,
            "builder does not have the expected number of open edges",
        )

    def test_add_particles_grouping(self):
        """Test that add_particles correctly assigns world groups."""
        builder = ModelBuilder()

        # Test with default group (-1)
        builder.add_particles(
            pos=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], vel=[(0.0, 0.0, 0.0)] * 3, mass=[1.0] * 3
        )

        # Change to world 0 and add more particles
        builder.begin_world()
        builder.add_particles(pos=[(3.0, 0.0, 0.0), (4.0, 0.0, 0.0)], vel=[(0.0, 0.0, 0.0)] * 2, mass=[1.0] * 2)
        builder.end_world()

        # Finalize and check groups
        model = builder.finalize()
        particle_groups = model.particle_world.numpy()

        # First 3 particles should be in group -1
        self.assertTrue(np.all(particle_groups[0:3] == -1))
        # Next 2 particles should be in group 0
        self.assertTrue(np.all(particle_groups[3:5] == 0))

    def test_world_grouping(self):
        """Test world grouping functionality for Model entities."""
        # Optionally enable debug printing
        verbose = False  # Set to True to enable debug output

        # Create builder with a mix of global and world-specific entities
        main_builder = ModelBuilder()

        # Create global entities (world -1)
        ground_body = main_builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()), mass=0.0)
        main_builder.add_shape_box(
            body=ground_body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=5.0, hy=5.0, hz=0.1
        )
        main_builder.add_particle((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), mass=1.0)

        # Create a simple builder for worlds
        def create_world_builder():
            world_builder = ModelBuilder()
            # Add particles
            p1 = world_builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), mass=1.0)
            p2 = world_builder.add_particle((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), mass=1.0)
            world_builder.add_spring(p1, p2, ke=100.0, kd=1.0, control=0.0)

            # Add articulated body
            b1 = world_builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), mass=10.0)
            b2 = world_builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), mass=5.0)
            b3 = world_builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), mass=2.5)
            j1 = world_builder.add_joint_revolute(parent=b1, child=b2, axis=(0, 1, 0))
            j2 = world_builder.add_joint_revolute(parent=b2, child=b3, axis=(0, 1, 0))
            world_builder.add_articulation([j1, j2])
            world_builder.add_shape_sphere(
                body=b1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), radius=0.1
            )
            world_builder.add_shape_sphere(
                body=b2, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), radius=0.05
            )
            world_builder.add_shape_sphere(
                body=b3, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), radius=0.025
            )

            return world_builder

        # Add world 0
        world0_builder = create_world_builder()
        main_builder.add_world(world0_builder, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()))

        # Add world 1
        world1_builder = create_world_builder()
        main_builder.add_world(world1_builder, xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()))

        # Add world 2
        world2_builder = create_world_builder()
        main_builder.add_world(world2_builder, xform=wp.transform(wp.vec3(3.0, 0.0, 0.0), wp.quat_identity()))

        # Add more global entities to end of the model
        floor_body = main_builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()), mass=0.0)
        main_builder.add_shape_box(
            body=floor_body, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), hx=5.0, hy=5.0, hz=0.1
        )
        ball_body = main_builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), mass=0.0)
        main_builder.add_shape_sphere(
            body=ball_body, xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()), radius=0.5
        )
        main_builder.add_particle((0.0, 0.0, 5.0), (0.0, 0.0, 0.0), mass=1.0)
        main_builder.add_particle((0.0, 0.0, 5.5), (0.0, 0.0, 0.0), mass=1.0)

        # Finalize the model
        model = main_builder.finalize()

        # Verify counts
        self.assertEqual(model.world_count, 3)
        self.assertEqual(model.particle_count, 9)  # 3 global + 2*3 = 9
        self.assertEqual(model.body_count, 12)  # 3 global + 3*3 = 12
        self.assertEqual(model.shape_count, 12)  # 3 global + 3*3 = 12
        self.assertEqual(model.joint_count, 9)  # 3 global + 2*3 = 9
        self.assertEqual(model.articulation_count, 6)  # 3 global + 1*3 = 6

        # Verify group assignments
        particle_world = model.particle_world.numpy() if model.particle_world is not None else []
        body_world = model.body_world.numpy() if model.body_world is not None else []
        shape_world = model.shape_world.numpy() if model.shape_world is not None else []
        joint_world = model.joint_world.numpy() if model.joint_world is not None else []
        articulation_world = model.articulation_world.numpy() if model.articulation_world is not None else []

        if len(particle_world) > 0:
            # Check global entities
            self.assertEqual(particle_world[0], -1)  # global particle at front
            self.assertEqual(particle_world[-2], -1)  # global particle at back
            self.assertEqual(particle_world[-1], -1)  # global particle at back

            # Check world 0 entities (indices for particles)
            self.assertTrue(np.all(particle_world[1:3] == 0))

            # Check world 1 entities (auto-assigned)
            self.assertTrue(np.all(particle_world[3:5] == 1))

            # Check world 2 entities (auto-assigned)
            self.assertTrue(np.all(particle_world[5:7] == 2))

        if len(body_world) > 0:
            self.assertEqual(body_world[0], -1)  # ground body
            self.assertTrue(np.all(body_world[1:4] == 0))
            self.assertTrue(np.all(body_world[4:7] == 1))
            self.assertTrue(np.all(body_world[7:10] == 2))
            self.assertEqual(body_world[10], -1)  # floor body
            self.assertEqual(body_world[11], -1)  # ball body

        if len(shape_world) > 0:
            self.assertEqual(shape_world[0], -1)  # ground shape
            self.assertTrue(np.all(shape_world[1:4] == 0))
            self.assertTrue(np.all(shape_world[4:7] == 1))
            self.assertTrue(np.all(shape_world[7:10] == 2))
            self.assertEqual(shape_world[10], -1)  # floor shape
            self.assertEqual(shape_world[11], -1)  # ball shape

        if len(joint_world) > 0:
            self.assertEqual(joint_world[0], -1)  # ground body's free joint
            self.assertEqual(joint_world[1], 0)
            self.assertEqual(joint_world[2], 0)
            self.assertEqual(joint_world[3], 1)
            self.assertEqual(joint_world[4], 1)
            self.assertEqual(joint_world[5], 2)
            self.assertEqual(joint_world[6], 2)
            self.assertEqual(joint_world[7], -1)  # floor body's free joint
            self.assertEqual(joint_world[8], -1)  # ball body's free joint

        if len(articulation_world) > 0:
            self.assertEqual(articulation_world[0], -1)  # ground body's articulation
            self.assertEqual(articulation_world[1], 0)
            self.assertEqual(articulation_world[2], 1)
            self.assertEqual(articulation_world[3], 2)
            self.assertEqual(articulation_world[4], -1)  # floor body's articulation
            self.assertEqual(articulation_world[5], -1)  # ball body's articulation

        # Verify world start indices
        particle_world_start = model.particle_world_start.numpy() if model.particle_world_start is not None else []
        body_world_start = model.body_world_start.numpy() if model.body_world_start is not None else []
        shape_world_start = model.shape_world_start.numpy() if model.shape_world_start is not None else []
        joint_world_start = model.joint_world_start.numpy() if model.joint_world_start is not None else []
        articulation_world_start = (
            model.articulation_world_start.numpy() if model.articulation_world_start is not None else []
        )
        joint_dof_world_start = model.joint_dof_world_start.numpy() if model.joint_dof_world_start is not None else []
        joint_coord_world_start = (
            model.joint_coord_world_start.numpy() if model.joint_coord_world_start is not None else []
        )
        joint_constraint_world_start = (
            model.joint_constraint_world_start.numpy() if model.joint_constraint_world_start is not None else []
        )

        # Optional console-output for debugging
        if verbose:
            print(f"particle_world_start: {particle_world_start}")
            print(f"body_world_start: {body_world_start}")
            print(f"shape_world_start: {shape_world_start}")
            print(f"joint_world_start: {joint_world_start}")
            print(f"articulation_world_start: {articulation_world_start}")
            print(f"joint_dof_world_start: {joint_dof_world_start}")
            print(f"joint_coord_world_start: {joint_coord_world_start}")
            print(f"joint_constraint_world_start: {joint_constraint_world_start}")

        # Check that sizes match world_count + 2, i.e. conforms to spec
        self.assertEqual(particle_world_start.size, model.world_count + 2)
        self.assertEqual(body_world_start.size, model.world_count + 2)
        self.assertEqual(shape_world_start.size, model.world_count + 2)
        self.assertEqual(joint_world_start.size, model.world_count + 2)
        self.assertEqual(articulation_world_start.size, model.world_count + 2)
        self.assertEqual(joint_dof_world_start.size, model.world_count + 2)
        self.assertEqual(joint_coord_world_start.size, model.world_count + 2)
        self.assertEqual(joint_constraint_world_start.size, model.world_count + 2)

        # Check that the last elements match total counts
        self.assertEqual(particle_world_start[-1], model.particle_count)
        self.assertEqual(body_world_start[-1], model.body_count)
        self.assertEqual(shape_world_start[-1], model.shape_count)
        self.assertEqual(joint_world_start[-1], model.joint_count)
        self.assertEqual(articulation_world_start[-1], model.articulation_count)
        self.assertEqual(joint_dof_world_start[-1], model.joint_dof_count)
        self.assertEqual(joint_coord_world_start[-1], model.joint_coord_count)
        self.assertEqual(joint_constraint_world_start[-1], model.joint_constraint_count)

        # Check that world starts are non-decreasing
        for i in range(model.world_count + 1):
            self.assertLessEqual(particle_world_start[i], particle_world_start[i + 1])
            self.assertLessEqual(body_world_start[i], body_world_start[i + 1])
            self.assertLessEqual(shape_world_start[i], shape_world_start[i + 1])
            self.assertLessEqual(joint_world_start[i], joint_world_start[i + 1])
            self.assertLessEqual(articulation_world_start[i], articulation_world_start[i + 1])
            self.assertLessEqual(joint_dof_world_start[i], joint_dof_world_start[i + 1])
            self.assertLessEqual(joint_coord_world_start[i], joint_coord_world_start[i + 1])
            self.assertLessEqual(joint_constraint_world_start[i], joint_constraint_world_start[i + 1])

        # Check exact values of world starts for this specific case
        self.assertTrue(np.array_equal(particle_world_start, np.array([1, 3, 5, 7, 9])))
        self.assertTrue(np.array_equal(body_world_start, np.array([1, 4, 7, 10, 12])))
        self.assertTrue(np.array_equal(shape_world_start, np.array([1, 4, 7, 10, 12])))
        self.assertTrue(np.array_equal(joint_world_start, np.array([1, 3, 5, 7, 9])))
        self.assertTrue(np.array_equal(articulation_world_start, np.array([1, 2, 3, 4, 6])))
        self.assertTrue(np.array_equal(joint_dof_world_start, np.array([6, 8, 10, 12, 24])))
        self.assertTrue(np.array_equal(joint_coord_world_start, np.array([7, 9, 11, 13, 27])))
        self.assertTrue(np.array_equal(joint_constraint_world_start, np.array([0, 10, 20, 30, 30])))

    def test_world_count_tracking(self):
        """Test that world_count is properly tracked when using add_world."""
        main_builder = ModelBuilder()

        # Create a simple sub-builder
        sub_builder = ModelBuilder()
        sub_builder.add_body(mass=1.0)

        # Test 1: Global entities should not increment world_count
        self.assertEqual(main_builder.world_count, 0)
        main_builder.add_builder(sub_builder)  # Adds to global world (-1)
        self.assertEqual(main_builder.world_count, 0)  # Should still be 0

        # Test 2: Using add_world() for automatic world management
        main_builder.add_world(sub_builder)
        self.assertEqual(main_builder.world_count, 1)

        main_builder.add_world(sub_builder)
        self.assertEqual(main_builder.world_count, 2)

        # Test 3: Using begin_world/end_world
        main_builder2 = ModelBuilder()

        # Add worlds in sequence
        main_builder2.begin_world()
        main_builder2.add_builder(sub_builder)
        main_builder2.end_world()
        self.assertEqual(main_builder2.world_count, 1)

        main_builder2.begin_world()
        main_builder2.add_builder(sub_builder)
        main_builder2.end_world()
        self.assertEqual(main_builder2.world_count, 2)

        # Test 4: Adding to same world using begin_world with existing index
        main_builder2.begin_world()
        main_builder2.add_builder(sub_builder)  # Adds to world 2
        main_builder2.add_builder(sub_builder)  # Also adds to world 2
        main_builder2.end_world()
        self.assertEqual(main_builder2.world_count, 3)  # Should now be 3

    def test_world_validation_errors(self):
        """Test that world validation catches non-contiguous and non-monotonic world indices."""
        # Test non-contiguous worlds
        builder1 = ModelBuilder()
        sub_builder = ModelBuilder()
        sub_builder.add_body(mass=1.0)

        # Create world 0 and world 2, skipping world 1
        # We need to manually manipulate world indices to create invalid cases
        builder1.add_world(sub_builder)  # Creates world 0
        # Manually skip world 1 by incrementing world_count
        builder1.world_count = 2
        builder1.begin_world()  # This will be world 2
        builder1.add_builder(sub_builder)
        builder1.end_world()

        # Should raise error about non-contiguous worlds
        with self.assertRaises(ValueError) as cm:
            builder1.finalize()
        self.assertIn("not contiguous", str(cm.exception))

        # Test non-monotonic worlds
        # This is harder to create with the new API since worlds are always added in order
        # We'll have to directly manipulate the world arrays
        builder2 = ModelBuilder()
        builder2.add_world(sub_builder)  # World 0
        builder2.add_world(sub_builder)  # World 1
        # Manually swap world indices to create non-monotonic ordering
        builder2.body_world[0], builder2.body_world[1] = builder2.body_world[1], builder2.body_world[0]

        # Should raise error about non-monotonic ordering
        with self.assertRaises(ValueError) as cm:
            builder2.finalize()
        self.assertIn("monotonic", str(cm.exception))

    def test_world_context_errors(self):
        """Test error handling for begin_world() and end_world()."""
        # Test calling begin_world() twice without end_world()
        builder1 = ModelBuilder()
        builder1.begin_world()
        with self.assertRaises(RuntimeError) as cm:
            builder1.begin_world()
        self.assertIn("Cannot begin a new world", str(cm.exception))
        self.assertIn("already in world context", str(cm.exception))

        # Test calling end_world() without begin_world()
        builder2 = ModelBuilder()
        with self.assertRaises(RuntimeError) as cm:
            builder2.end_world()
        self.assertIn("Cannot end world", str(cm.exception))
        self.assertIn("not currently in a world context", str(cm.exception))

        # Test that we can still use the builder correctly after proper usage
        builder3 = ModelBuilder()
        builder3.begin_world()
        builder3.add_body()
        builder3.end_world()
        model = builder3.finalize()
        self.assertEqual(model.world_count, 1)

        # Test world index out of range (above world_count-1)
        builder4 = ModelBuilder()
        builder4.begin_world()  # Creates world 0
        builder4.add_body()
        builder4.end_world()
        # Manually set world index above valid range
        builder4.body_world[0] = 5  # world_count=1, so valid range is -1 to 0
        with self.assertRaises(ValueError) as cm:
            builder4.finalize()
        self.assertIn("Invalid world index", str(cm.exception))

        # Test world index below -1 (invalid)
        builder5 = ModelBuilder()
        builder5.begin_world()
        builder5.add_body()
        builder5.end_world()
        # Manually set an invalid world index below -1
        builder5.body_world[0] = -2
        with self.assertRaises(ValueError) as cm:
            builder5.finalize()
        self.assertIn("Invalid world index", str(cm.exception))

    def test_add_world(self):
        orig_xform = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_rpy(0.5, 0.6, 0.7))
        offset_xform = wp.transform(wp.vec3(4.0, 5.0, 6.0), wp.quat_rpy(-0.7, 0.8, -0.9))

        fixed_base = ModelBuilder()
        b0 = fixed_base.add_link(xform=orig_xform)
        j0 = fixed_base.add_joint_revolute(parent=-1, child=b0, parent_xform=orig_xform)
        fixed_base.add_articulation([j0])
        fixed_base.add_shape_sphere(body=b0, xform=orig_xform)

        floating_base = ModelBuilder()
        b1 = floating_base.add_link(xform=orig_xform)
        j1 = floating_base.add_joint_free(parent=-1, child=b1)
        floating_base.add_articulation([j1])
        floating_base.add_shape_sphere(body=b1, xform=orig_xform)

        static_shape = ModelBuilder()
        static_shape.add_shape_sphere(body=-1, xform=orig_xform)

        builder = ModelBuilder()
        builder.add_world(fixed_base, xform=offset_xform)
        builder.add_world(floating_base, xform=offset_xform)
        builder.add_world(static_shape, xform=offset_xform)

        self.assertEqual(builder.body_count, 2)
        self.assertEqual(builder.joint_count, 2)
        self.assertEqual(builder.articulation_count, 2)
        self.assertEqual(builder.shape_count, 3)
        self.assertEqual(builder.body_world, [0, 1])
        self.assertEqual(builder.joint_world, [0, 1])
        self.assertEqual(builder.joint_type, [newton.JointType.REVOLUTE, newton.JointType.FREE])
        self.assertEqual(builder.joint_parent, [-1, -1])
        self.assertEqual(builder.joint_child, [0, 1])
        self.assertEqual(builder.joint_q_start, [0, 1])
        self.assertEqual(builder.joint_qd_start, [0, 1])
        self.assertEqual(builder.shape_world, [0, 1, 2])
        self.assertEqual(builder.shape_body, [0, 1, -1])
        self.assertEqual(builder.body_shapes, {0: [0], 1: [1], -1: [2]})
        self.assertEqual(builder.body_q[0], offset_xform * orig_xform)
        self.assertEqual(builder.body_q[1], offset_xform * orig_xform)
        # fixed base has updated parent transform
        assert_np_equal(np.array(builder.joint_X_p[0]), np.array(offset_xform * orig_xform), tol=1.0e-6)
        # floating base has updated joint coordinates
        assert_np_equal(np.array(builder.joint_q[1:]), np.array(offset_xform * orig_xform), tol=1.0e-6)
        # shapes with a parent body keep the original transform
        assert_np_equal(np.array(builder.shape_transform[0]), np.array(orig_xform), tol=1.0e-6)
        assert_np_equal(np.array(builder.shape_transform[1]), np.array(orig_xform), tol=1.0e-6)
        # static shape receives the offset transform
        assert_np_equal(np.array(builder.shape_transform[2]), np.array(offset_xform * orig_xform), tol=1.0e-6)


class TestModelValidation(unittest.TestCase):
    def test_finalize_rejects_nonfinite_contact_materials(self):
        """Reject non-finite material values on shape-only and particle-only colliders."""
        builder = ModelBuilder()
        builder.add_shape_sphere(body=-1, label="valid")
        for has_shape_collision in (True, False):
            cfg = ModelBuilder.ShapeConfig(
                has_shape_collision=has_shape_collision,
                has_particle_collision=not has_shape_collision,
            )
            builder.add_shape_sphere(body=-1, cfg=cfg, label=f"collider_{builder.shape_count}")

        material_names = ("ke", "kd", "kf", "ka", "mu", "restitution", "mu_torsional", "mu_rolling", "kh")
        for name in material_names:
            attribute = f"shape_material_{name}"
            values = getattr(builder, attribute)
            for shape in (1, 2):
                original = values[shape]
                for value in (float("nan"), float("inf"), float("-inf")):
                    with self.subTest(attribute=attribute, shape=shape, value=value):
                        values[shape] = value
                        with self.assertRaisesRegex(
                            ValueError, rf"{attribute}.*shape {shape}.*collider_{shape}.*finite"
                        ):
                            builder.finalize(device="cpu")
                values[shape] = original

        model = builder.finalize(device="cpu")
        np.testing.assert_array_equal(model.shape_material_mu.numpy(), builder.shape_material_mu)

        # Finiteness validation must not introduce positivity or unit-interval checks.
        for value in (0.0, -0.2):
            for name in material_names:
                getattr(builder, f"shape_material_{name}")[1:] = [value, value]
            model = builder.finalize(device="cpu")
            for name in material_names:
                with self.subTest(attribute=name, value=value):
                    np.testing.assert_array_equal(
                        getattr(model, f"shape_material_{name}").numpy()[1:], np.full(2, value, dtype=np.float32)
                    )

    def test_finalize_contact_material_validation_opt_out(self):
        """Preserve validation opt-outs and ignore unused visual-only contact materials."""
        self.assertEqual(ModelBuilder().finalize(device="cpu").shape_count, 0)
        for kwargs in ({}, {"skip_validation_shapes": True}, {"skip_all_validations": True}):
            with self.subTest(kwargs=kwargs):
                builder = ModelBuilder()
                cfg = ModelBuilder.ShapeConfig(
                    mu=float("nan"),
                    kh=float("nan"),
                    has_shape_collision=bool(kwargs),
                    has_particle_collision=False,
                )
                builder.add_shape_sphere(body=-1, cfg=cfg)
                model = builder.finalize(device="cpu", **kwargs)
                self.assertTrue(np.isnan(model.shape_material_mu.numpy()[0]))
                self.assertTrue(np.isnan(model.shape_material_kh.numpy()[0]))

    def test_finalize_contact_material_validation_replicated(self):
        """Validate replicated material arrays without materializing them as lists."""
        source = ModelBuilder()
        source.add_shape_sphere(body=-1, label="sphere")
        builder = ModelBuilder()
        builder.replicate(source, 3)
        for attribute, restored in (("shape_material_mu", 0.4), ("shape_material_kh", 1.0e5)):
            with self.subTest(attribute=attribute):
                with builder._raw_array_access():
                    values = getattr(builder, attribute)
                self.assertIsInstance(values, np.ndarray)
                values[2] = float("nan")
                with self.assertRaisesRegex(ValueError, rf"{attribute}.*shape 2.*sphere.*finite"):
                    builder.finalize(device="cpu")
                with builder._raw_array_access():
                    self.assertIs(getattr(builder, attribute), values)
            values[2] = restored
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.shape_material_mu.numpy(), [1.0, 1.0, 0.4])
        np.testing.assert_allclose(model.shape_material_kh.numpy(), [1.0e10, 1.0e10, 1.0e5])

    def test_add_particles_rejects_mismatched_lengths(self):
        valid = {
            "pos": [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
            "vel": [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
            "mass": [1.0, 1.0],
            "radius": [0.1, 0.1],
            "flags": [newton.ParticleFlags.ACTIVE, newton.ParticleFlags.ACTIVE],
        }

        for name in ("vel", "mass", "radius", "flags"):
            with self.subTest(name=name):
                builder = ModelBuilder()
                values = dict(valid)
                values[name] = values[name][:-1]

                with self.assertRaisesRegex(ValueError, rf"{name}.*2.*1"):
                    builder.add_particles(**values)

                self.assertEqual(builder.particle_q, [])
                self.assertEqual(builder.particle_qd, [])
                self.assertEqual(builder.particle_mass, [])
                self.assertEqual(builder.particle_radius, [])
                self.assertEqual(builder.particle_flags, [])
                self.assertEqual(builder.particle_world, [])

        for name in ("vel", "mass"):
            with self.subTest(name=name, value=None):
                builder = ModelBuilder()
                values = dict(valid)
                values[name] = None

                with self.assertRaisesRegex(ValueError, rf"{name}.*2.*None"):
                    builder.add_particles(**values)

                self.assertEqual(builder.particle_q, [])
                self.assertEqual(builder.particle_qd, [])
                self.assertEqual(builder.particle_mass, [])
                self.assertEqual(builder.particle_radius, [])
                self.assertEqual(builder.particle_flags, [])
                self.assertEqual(builder.particle_world, [])

        for name, value in (("vel", (0.0, 0.0, 0.0)), ("mass", 1.0)):
            with self.subTest(name=name, empty_pos=True):
                builder = ModelBuilder()
                values = {"pos": [], "vel": [], "mass": []}
                values[name] = [value]

                with self.assertRaisesRegex(ValueError, rf"{name}.*0.*1"):
                    builder.add_particles(**values)

                self.assertEqual(builder.particle_q, [])
                self.assertEqual(builder.particle_qd, [])
                self.assertEqual(builder.particle_mass, [])
                self.assertEqual(builder.particle_radius, [])
                self.assertEqual(builder.particle_flags, [])
                self.assertEqual(builder.particle_world, [])

        builder = ModelBuilder()
        builder.add_particle((2.0, 0.0, 0.0), (0.0, 0.0, 0.0), 2.0)
        expected_arrays = (
            list(builder.particle_q),
            list(builder.particle_qd),
            list(builder.particle_mass),
            list(builder.particle_radius),
            list(builder.particle_flags),
            list(builder.particle_world),
        )
        with self.assertRaisesRegex(ValueError, r"vel.*2.*1"):
            builder.add_particles(
                pos=valid["pos"],
                vel=valid["vel"][:-1],
                mass=valid["mass"],
            )
        actual_arrays = (
            builder.particle_q,
            builder.particle_qd,
            builder.particle_mass,
            builder.particle_radius,
            builder.particle_flags,
            builder.particle_world,
        )
        for actual, expected in zip(actual_arrays, expected_arrays, strict=True):
            self.assertEqual(actual, expected)

        builder.add_particles(pos=valid["pos"], vel=valid["vel"], mass=valid["mass"])
        self.assertEqual(len(builder.particle_radius), 3)
        self.assertEqual(len(builder.particle_flags), 3)

    def test_finalize_rejects_mismatched_particle_arrays(self):
        for name in ("particle_qd", "particle_mass", "particle_radius", "particle_flags", "particle_world"):
            with self.subTest(name=name):
                builder = ModelBuilder()
                builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
                getattr(builder, name).clear()

                with self.assertRaisesRegex(ValueError, rf"{name}.*particle_count"):
                    builder.finalize(device="cpu")

        builder = ModelBuilder()
        builder.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
        builder.particle_qd.clear()
        model = builder.finalize(device="cpu", skip_validation_structure=True)
        self.assertEqual(model.particle_count, 1)
        self.assertEqual(model.particle_qd.shape, (0,))

    def test_lock_inertia_on_shape_addition(self):
        builder = ModelBuilder()
        shape_cfg = ModelBuilder.ShapeConfig(density=1000.0)
        base_com = wp.vec3(0.1, 0.2, 0.3)
        base_inertia = wp.mat33(0.2, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.4)

        locked_body = builder.add_link(mass=2.0, com=base_com, inertia=base_inertia, lock_inertia=True)
        unlocked_body = builder.add_link(mass=2.0, com=base_com, inertia=base_inertia, lock_inertia=False)

        locked_mass = builder.body_mass[locked_body]
        locked_com = builder.body_com[locked_body]
        locked_inertia = builder.body_inertia[locked_body]

        unlocked_mass = builder.body_mass[unlocked_body]

        builder.add_shape_box(body=locked_body, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)
        builder.add_shape_box(body=unlocked_body, hx=0.5, hy=0.5, hz=0.5, cfg=shape_cfg)

        self.assertEqual(builder.body_mass[locked_body], locked_mass)
        assert_np_equal(np.array(builder.body_com[locked_body]), np.array(locked_com))
        assert_np_equal(np.array(builder.body_inertia[locked_body]), np.array(locked_inertia))
        self.assertNotEqual(builder.body_mass[unlocked_body], unlocked_mass)

    def test_validate_structure_invalid_equality_constraint_body(self):
        """Test that _validate_structure catches invalid equality constraint body references."""
        builder = ModelBuilder()
        body1 = builder.add_body(mass=1.0)
        body2 = builder.add_body(mass=1.0)
        _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.WELD,
            body1=body1,
            body2=body2,
            label="test_constraint",
        )

        # Manually set invalid body reference
        _eq_set_value(builder, "equality_constraint_body1", 0, 999)

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Invalid body reference", error_msg)
        self.assertIn("equality_constraint_body1", error_msg)
        self.assertIn("test_constraint", error_msg)

    def test_validate_structure_invalid_equality_constraint_joint(self):
        """Test that _validate_structure catches invalid equality constraint joint references."""
        builder = ModelBuilder()
        body1 = builder.add_link(mass=1.0)
        body2 = builder.add_link(mass=1.0)
        joint1 = builder.add_joint_revolute(parent=-1, child=body1)
        joint2 = builder.add_joint_revolute(parent=body1, child=body2)
        builder.add_articulation([joint1, joint2])

        # Add a joint equality constraint
        _add_equality_constraint(
            builder,
            constraint_type=newton.solvers.SolverMuJoCo.EqType.JOINT,
            joint1=joint1,
            joint2=joint2,
            label="joint_constraint",
        )

        # Manually set invalid joint reference
        _eq_set_value(builder, "equality_constraint_joint1", 0, 999)

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Invalid joint reference", error_msg)
        self.assertIn("equality_constraint_joint1", error_msg)
        self.assertIn("joint_constraint", error_msg)

    def test_validate_structure_array_length_mismatch(self):
        """Test that _validate_structure catches array length mismatches."""
        builder = ModelBuilder()
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_revolute(parent=-1, child=body)
        builder.add_articulation([joint])

        # Manually corrupt array length
        builder.joint_armature.append(0.0)  # Add extra element

        with self.assertRaises(ValueError) as context:
            builder.finalize()

        error_msg = str(context.exception)
        self.assertIn("Array length mismatch", error_msg)
        self.assertIn("joint_armature", error_msg)

    def test_skip_all_validations(self):
        """Test that skip_all_validations skips all validation checks."""
        builder = ModelBuilder()
        parent = builder.add_link(mass=1.0)
        child = builder.add_link(mass=1.0)
        builder.add_joint_revolute(parent=parent, child=child, label="orphan_joint")
        # Don't add articulation - this would normally fail _validate_joints

        # Without skip_all_validations, should raise ValueError about orphan joint
        with self.assertRaises(ValueError) as context:
            builder.finalize(skip_all_validations=False)
        self.assertIn("orphan_joint", str(context.exception))

        # With skip_all_validations=True, should NOT raise the validation error
        # Create a fresh builder for clean test
        builder2 = ModelBuilder()
        parent2 = builder2.add_link(mass=1.0)
        child2 = builder2.add_link(mass=1.0)
        builder2.add_joint_revolute(parent=parent2, child=child2, label="orphan_joint2")
        # This should succeed (validation skipped)
        model = builder2.finalize(skip_all_validations=True)
        self.assertIsNotNone(model)

    def test_skip_validation_structure(self):
        """Test that skip_validation_structure skips structural validation."""
        builder = ModelBuilder()
        body = builder.add_link(mass=1.0)
        joint = builder.add_joint_revolute(parent=-1, child=body)
        builder.add_articulation([joint])

        # Manually corrupt array length to trigger structure validation error
        builder.joint_armature.append(0.0)  # Add extra element

        # Without skip_validation_structure, should raise ValueError
        with self.assertRaises(ValueError) as context:
            builder.finalize(skip_validation_structure=False)
        self.assertIn("Array length mismatch", str(context.exception))

        # Create fresh builder with same corruption
        builder2 = ModelBuilder()
        body2 = builder2.add_link(mass=1.0)
        joint2 = builder2.add_joint_revolute(parent=-1, child=body2)
        builder2.add_articulation([joint2])
        builder2.joint_armature.append(0.0)

        # With skip_validation_structure=True, should skip the structure check
        # Model creation will likely fail, but not from structure validation
        try:
            builder2.finalize(skip_validation_structure=True)
        except ValueError as e:
            # If it raises ValueError, it should NOT be about array length mismatch
            self.assertNotIn("Array length mismatch", str(e))

    def test_control_clear(self):
        """Test that Control.clear() works without errors."""
        builder = newton.ModelBuilder()
        body = builder.add_link()
        joint = builder.add_joint_free(child=body)
        builder.add_articulation([joint])

        model = builder.finalize()
        control = model.control()
        try:
            control.clear()
        except Exception as e:
            self.fail(f"control.clear() raised {type(e).__name__}: {e}")


class TestParentCollisionFilterWeldGroups(unittest.TestCase):
    """Parent-child collision filters cover weld groups, whatever the build order."""

    @staticmethod
    def _link(builder, z, shape=True, cfg=None):
        body = builder.add_link(
            xform=wp.transform((0.0, 0.0, z), wp.quat_identity()), mass=1.0, inertia=wp.mat33(np.eye(3))
        )
        shape = builder.add_shape_sphere(body, radius=0.05, cfg=cfg) if shape else None
        return body, shape

    def _hand(self, builder, *, weld="fixed", filter_parent=True, order="bodies_first"):
        """hand -(weld)- shapeless palm -(hinge)- finger, with a thumb base welded to the palm.

        Returns the shapes of hand, finger and thumb. ``order`` builds the same model with the
        shapes before the joints, after them, or with the hinge added before the welds.
        """

        def add_weld(parent, child):
            if weld == "fixed":
                return builder.add_joint_fixed(parent, child)
            return builder.add_joint_d6(parent, child, linear_axes=[], angular_axes=[])

        with_shapes = order != "joints_first"
        hand, s_hand = self._link(builder, 1.0, with_shapes)
        palm, _ = self._link(builder, 1.05, False)
        finger, s_finger = self._link(builder, 1.1, with_shapes)
        thumb, s_thumb = self._link(builder, 1.0, with_shapes)
        joints = [builder.add_joint_free(hand)]
        if order == "hinge_first":
            joints.append(
                builder.add_joint_revolute(palm, finger, axis=newton.Axis.Z, collision_filter_parent=filter_parent)
            )
            joints += [add_weld(hand, palm), add_weld(palm, thumb)]
        else:
            joints.append(add_weld(hand, palm))
            joints.append(
                builder.add_joint_revolute(palm, finger, axis=newton.Axis.Z, collision_filter_parent=filter_parent)
            )
            joints.append(add_weld(palm, thumb))
        builder.add_articulation(joints)
        if not with_shapes:
            s_hand = builder.add_shape_sphere(hand, radius=0.05)
            s_finger = builder.add_shape_sphere(finger, radius=0.05)
            s_thumb = builder.add_shape_sphere(thumb, radius=0.05)
        return s_hand, s_finger, s_thumb

    @staticmethod
    def _pairs(model):
        return set(model.shape_collision_filter_pairs)

    def test_weld_groups_filter_as_one_body(self):
        """A joint filters its child's weld group against its parent's; a filtering weld filters its group."""
        for weld in ("fixed", "d6"):
            for filter_parent in (True, False):
                with self.subTest(weld=weld, collision_filter_parent=filter_parent):
                    builder = newton.ModelBuilder()
                    s_hand, s_finger, s_thumb = self._hand(builder, weld=weld, filter_parent=filter_parent)
                    pairs = self._pairs(builder.finalize(device="cpu"))
                    # the welds make hand, palm and thumb one group, filtered against itself
                    self.assertIn((s_hand, s_thumb), pairs)
                    # the hinge filters the finger against that whole group only when it filters
                    self.assertEqual((s_hand, s_finger) in pairs, filter_parent)
                    self.assertEqual((s_finger, s_thumb) in pairs, filter_parent)

    def test_weld_group_filters_ignore_build_order(self):
        """The same model yields the same filter pairs whether shapes or joints come first."""
        for order in ("bodies_first", "joints_first", "hinge_first"):
            with self.subTest(order=order):
                builder = newton.ModelBuilder()
                s_hand, s_finger, s_thumb = self._hand(builder, order=order)
                pairs = self._pairs(builder.finalize(device="cpu"))
                self.assertEqual(pairs, {(s_hand, s_finger), (s_hand, s_thumb), (s_finger, s_thumb)})

    def test_non_filtering_weld_splits_its_group(self):
        """A weld with ``collision_filter_parent=False`` keeps its parent and child in separate groups."""
        for weld in ("fixed", "d6"):
            with self.subTest(weld=weld):
                builder = newton.ModelBuilder()
                base, s_base = self._link(builder, 1.0)
                mount, s_mount = self._link(builder, 1.05)
                lid, s_lid = self._link(builder, 1.1)
                flap, s_flap = self._link(builder, 1.15)
                root = builder.add_joint_free(base)
                if weld == "fixed":
                    welds = [
                        builder.add_joint_fixed(base, mount),
                        builder.add_joint_fixed(mount, lid, collision_filter_parent=False),
                    ]
                else:
                    welds = [
                        builder.add_joint_d6(base, mount, linear_axes=[], angular_axes=[]),
                        builder.add_joint_d6(
                            mount, lid, linear_axes=[], angular_axes=[], collision_filter_parent=False
                        ),
                    ]
                hinge = builder.add_joint_revolute(lid, flap, axis=newton.Axis.Z)
                builder.add_articulation([root, *welds, hinge])
                pairs = self._pairs(builder.finalize(device="cpu"))
                # base and mount are one group; the lid is not part of it, so it collides with both
                # and the hinge filters the flap against the lid alone
                self.assertEqual(pairs, {(s_base, s_mount), (s_lid, s_flap)})

    def test_weld_cycle_is_rejected(self):
        """Fixed joints that close a ring of bodies make finalize() raise instead of loop."""
        for ring in (2, 3, 5):
            with self.subTest(ring=ring):
                builder = newton.ModelBuilder()
                bodies = [self._link(builder, 1.0 + 0.1 * i)[0] for i in range(ring)]
                with warnings.catch_warnings():
                    # A two-body ring is two parallel joints, which add_joint() warns about.
                    warnings.filterwarnings("ignore", "Adding a FIXED joint .* another joint already connects")
                    joints = [builder.add_joint_fixed(bodies[i - 1], bodies[i]) for i in range(ring)]
                builder.add_articulation(joints)
                with self.assertRaisesRegex(ValueError, "form a cycle"):
                    builder.finalize(device="cpu")

    def test_world_weld_is_not_a_group(self):
        """Bodies welded to the world filter only their direct joints, as in MuJoCo."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        table, s_table = self._link(builder, 0.5)
        bracket, s_bracket = self._link(builder, 0.6)
        drawer, s_drawer = self._link(builder, 0.55)
        to_world = builder.add_joint_fixed(-1, table)
        weld = builder.add_joint_fixed(table, bracket)
        hinge = builder.add_joint_revolute(table, drawer, axis=newton.Axis.Z)
        builder.add_articulation([to_world, weld, hinge])
        pairs = self._pairs(builder.finalize(device="cpu"))
        self.assertIn((s_table, s_drawer), pairs)  # the hinge's direct parent
        self.assertIn((s_table, s_bracket), pairs)  # the weld's direct pair
        self.assertNotIn((s_bracket, s_drawer), pairs)  # no world weld group to expand to

    def test_shape_opt_out_ignores_build_order(self):
        """``ShapeConfig.collision_filter_parent=False`` keeps a shape out of the filter in either order."""
        opt_out = newton.ModelBuilder.ShapeConfig(collision_filter_parent=False)
        for shapes_first in (True, False):
            with self.subTest(shapes_first=shapes_first):
                builder = newton.ModelBuilder()
                parent, s_parent = self._link(builder, 1.0, shapes_first)
                child, _ = self._link(builder, 1.1, False)
                if shapes_first:
                    s_free = builder.add_shape_sphere(child, radius=0.05, cfg=opt_out)
                    s_filtered = builder.add_shape_sphere(child, radius=0.05)
                root = builder.add_joint_free(parent)
                hinge = builder.add_joint_revolute(parent, child, axis=newton.Axis.Z)
                builder.add_articulation([root, hinge])
                if not shapes_first:
                    s_parent = builder.add_shape_sphere(parent, radius=0.05)
                    s_free = builder.add_shape_sphere(child, radius=0.05, cfg=opt_out)
                    s_filtered = builder.add_shape_sphere(child, radius=0.05)
                pairs = self._pairs(builder.finalize(device="cpu"))
                self.assertEqual(pairs, {(s_parent, s_filtered)})
                self.assertNotIn((s_parent, s_free), pairs)

    def test_loop_closure_welds_do_not_form_groups(self):
        """Fixed loop joints (MJCF equality welds) keep their direct pair but neither weld nor dissolve groups."""
        builder = newton.ModelBuilder()
        hand_a = self._hand(builder)
        hand_b = self._hand(builder)
        finger_a, finger_b = builder.shape_body[hand_a[1]], builder.shape_body[hand_b[1]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # parallel joint to the world next to the free joint
            builder.add_joint_fixed(finger_a, finger_b)  # loop weld between the hands
            builder.add_joint_fixed(-1, builder.shape_body[hand_a[0]])  # loop weld of hand A to the world
        pairs = self._pairs(builder.finalize(device="cpu"))
        expected = {(hand_a[1], hand_b[1])}  # the loop weld's own direct pair
        for s_hand, s_finger, s_thumb in (hand_a, hand_b):
            expected |= {(s_hand, s_finger), (s_hand, s_thumb), (s_finger, s_thumb)}
        self.assertEqual(pairs, expected)

    def test_replicated_worlds_keep_weld_group_filters(self):
        """Weld-group pairs are completed for every world added from a template builder."""
        template = newton.ModelBuilder()
        s_hand, s_finger, s_thumb = self._hand(template)
        builder = newton.ModelBuilder()
        for _ in range(3):
            builder.add_world(template)
        model = builder.finalize(device="cpu")
        expected = set()
        for world in range(3):
            offset = world * template.shape_count
            expected |= {
                (s_hand + offset, s_finger + offset),
                (s_hand + offset, s_thumb + offset),
                (s_finger + offset, s_thumb + offset),
            }
        self.assertEqual(self._pairs(model), expected)

    def test_decomposed_shapes_keep_parent_filters(self):
        """Convex parts from approximate_meshes() filter like their source shape, whichever comes first."""
        mesh = newton.Mesh.create_box(0.05, duplicate_vertices=False, compute_normals=False, compute_uvs=False)

        def split_in_three(backend_mesh, **_kwargs):
            vertices, faces = np.asarray(backend_mesh.vertices), np.asarray(backend_mesh.faces)
            return [(vertices.copy(), faces.copy()) for _ in range(3)]

        module_name, fake_coacd = TestModelMesh._make_fake_decomposition_backend("coacd", split_in_three)
        for decompose_first in (False, True):
            with self.subTest(decompose_first=decompose_first):
                builder = newton.ModelBuilder()
                hand, s_hand = self._link(builder, 1.0)
                palm, _ = self._link(builder, 1.05, False)
                finger, _ = self._link(builder, 1.1, False)
                s_finger = builder.add_shape_mesh(finger, mesh=mesh, label="finger")

                def decompose(builder=builder, s_finger=s_finger):
                    with patch_sys_module(module_name, fake_coacd):
                        builder.approximate_meshes(method="coacd", shape_indices=[s_finger], raise_on_failure=True)

                if decompose_first:
                    decompose()
                joints = [builder.add_joint_free(hand), builder.add_joint_fixed(hand, palm)]
                joints.append(builder.add_joint_revolute(palm, finger, axis=newton.Axis.Z))
                builder.add_articulation(joints)
                if not decompose_first:
                    decompose()
                parts = (s_finger, *(builder.shape_label.index(f"finger_convex_{i}") for i in (1, 2)))
                # every part of the finger is filtered against the hand through the shapeless weld
                self.assertEqual(self._pairs(builder.finalize(device="cpu")), {(s_hand, part) for part in parts})


if __name__ == "__main__":
    unittest.main(verbosity=2)
